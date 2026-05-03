"""ModelManager for MMM — mirrors FloodDiffusion's API so the Three.js UI
plugs in unchanged. Internally MMM is a batch generator: each text command
runs one full batch (~5–15 s on MPS), then frames are streamed out of the
FrameBuffer at the JS-side 20 FPS.
"""

import sys
import threading
import time
from collections import deque

import numpy as np
import torch


# --- pin checkpoints before importing generate (which parses sys.argv).
# Save and restore so app.py's own argparser still sees its --port etc.
_FIXED_ARGS = [
    "--resume-pth", "output/vq/2024-06-03-20-22-07_retrain/net_last.pth",
    "--resume-trans", "output/t2m/2024-06-04-09-29-20_trans_name_b128/net_last.pth",
    "--text", "placeholder",
    "--length", "156",
    "--num-local-layer", "2",
]
_original_argv = list(sys.argv)
sys.argv = [sys.argv[0]] + _FIXED_ARGS

import options.option_transformer as option_trans
from generate import MMM, DEVICE
from utils.motion_process import recover_from_ric

# Reparse the args while sys.argv is still the injected version, then restore.
_PARSED_ARGS = option_trans.get_args_parser()
_PARSED_ARGS.dataname = _PARSED_ARGS.dataset_name = "t2m"
sys.argv = _original_argv


class FrameBuffer:
    def __init__(self, target_buffer_size=4):
        self.buffer = deque(maxlen=400)
        self.target_size = target_buffer_size
        self.lock = threading.Lock()

    def add_frame(self, joints):
        with self.lock:
            self.buffer.append(joints)

    def get_frame(self):
        with self.lock:
            if len(self.buffer) > 0:
                return self.buffer.popleft()
            return None

    def size(self):
        with self.lock:
            return len(self.buffer)

    def clear(self):
        with self.lock:
            self.buffer.clear()


class _FakeModel:
    pass


class ModelManager:
    def __init__(self):
        print(f"[MMM] device: {DEVICE}")
        self._mmm = MMM(_PARSED_ARGS).to(DEVICE)
        self._mean = np.load("./exit/t2m-mean.npy")
        self._std = np.load("./exit/t2m-std.npy")

        # ---- shared state mirroring FloodDiffusion's ----------------------
        self.frame_buffer = FrameBuffer(target_buffer_size=4)
        self.broadcast_frames = deque(maxlen=400)
        self.broadcast_id = 0
        self.broadcast_lock = threading.Lock()

        self.smoothing_alpha = 1.0
        self.history_length = 30  # not meaningful for batch; kept for UI parity

        self.current_text = ""
        self._last_generated_text = None
        self.is_generating = False
        self.should_stop = False
        self.generation_thread = None
        self._gen_lock = threading.Lock()
        self._seed = 123
        # 196 = max-length sequence (~10 s at 20 fps). Matches the long
        # compound prompts shown on MMM's demo page; user can shorten via
        # the Config slider for shorter motions.
        self._motion_length = 196

        # MMM-relevant knobs surfaced via Config modal
        self.model = _FakeModel()
        self.model.length = int(self._motion_length)
        self.model.seed = int(self._seed)
        self._base_schedule_config = {"length": int(self._motion_length)}
        self._base_cfg_config = {"seed": int(self._seed)}

        # Performance telemetry (always recorded; export via /api/export_performance).
        self._perf_lock = threading.Lock()
        self._perf = {
            "model": "MMM",
            "device": str(DEVICE),
            "session_started_at": time.time(),
            "batches": [],
            "frames_pushed": 0,
            "frames_consumed": 0,
            "peak_buffer_size": 0,
            "ik_enabled": False,  # MMM has no IK refinement (paper-faithful)
        }

        print("[MMM] ModelManager initialized successfully")

    def _generate_joints(self, prompt: str) -> np.ndarray:
        """Run one full MMM batch and return (T, 22, 3) joint positions."""
        torch.manual_seed(int(self.model.seed))
        np.random.seed(int(self.model.seed))
        length = int(self.model.length)
        with torch.no_grad():
            pred_pose = self._mmm(
                [prompt],
                torch.tensor([length]).to(DEVICE),
                rand_pos=False,
            )
        # pred_pose: (1, 196, 263) on DEVICE — denormalize, slice, recover
        pose = pred_pose[0].detach().cpu().numpy()
        pose = pose * self._std + self._mean
        joints = recover_from_ric(torch.from_numpy(pose).float(), 22).numpy()
        return joints[:length]  # (T, 22, 3)

    # Highest the buffer is allowed to grow before the worker pauses pushing.
    # 200 frames @ 20 FPS == 10 s of lookahead.
    _BUFFER_HIGH_WATER = 200

    def _generation_loop(self):
        print("[MMM] generation loop started (continuous, no frame cap)")
        while not self.should_stop:
            text = self.current_text
            if not text:
                time.sleep(0.05); continue

            if self.frame_buffer.size() >= self._BUFFER_HIGH_WATER:
                time.sleep(0.05); continue

            print(f"[MMM] generating for: {text!r} (buf={self.frame_buffer.size()})")
            t_batch = time.time()
            try:
                joints = self._generate_joints(text)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"[MMM] generation error: {e}")
                time.sleep(0.5)
                continue
            batch_ms = (time.time() - t_batch) * 1000.0

            if self.should_stop or self.current_text != text:
                print("[MMM] interrupted mid-batch by text change")
                continue

            with self._perf_lock:
                self._perf["batches"].append({
                    "prompt": text,
                    "frames": int(len(joints)),
                    "batch_ms": batch_ms,
                    "ik_ms": 0.0,
                    "model_only_ms": batch_ms,
                    "ts": time.time(),
                })

            for frame in joints:
                if self.should_stop or self.current_text != text:
                    break
                while (self.frame_buffer.size() >= self._BUFFER_HIGH_WATER
                       and not self.should_stop
                       and self.current_text == text):
                    time.sleep(0.05)
                if self.should_stop or self.current_text != text:
                    break
                f = frame.copy()
                self.frame_buffer.add_frame(f)
                with self.broadcast_lock:
                    self.broadcast_id += 1
                    self.broadcast_frames.append((self.broadcast_id, f))
                with self._perf_lock:
                    self._perf["frames_pushed"] += 1
                    if self.frame_buffer.size() > self._perf["peak_buffer_size"]:
                        self._perf["peak_buffer_size"] = self.frame_buffer.size()
            print(f"[MMM] pushed {len(joints)} frames; buf now {self.frame_buffer.size()}")
        print("[MMM] generation loop stopped")

    # ---- public API mirroring FloodDiffusion's ModelManager ----------------
    def start_generation(self, text, history_length=None):
        with self._gen_lock:
            self.current_text = text
            self._last_generated_text = None
            if history_length is not None:
                self.history_length = history_length
            if not self.is_generating:
                self.frame_buffer.clear()
                self.should_stop = False
                self.generation_thread = threading.Thread(
                    target=self._generation_loop, daemon=True,
                )
                self.generation_thread.start()
                self.is_generating = True

    def update_text(self, text):
        if text == self.current_text:
            return
        self.current_text = text
        self._last_generated_text = None
        self.frame_buffer.clear()

    def pause_generation(self):
        self.should_stop = True
        if self.generation_thread:
            self.generation_thread.join(timeout=2.0)
        self.is_generating = False

    def resume_generation(self):
        if self.is_generating:
            return
        self.should_stop = False
        self._last_generated_text = None
        self.generation_thread = threading.Thread(
            target=self._generation_loop, daemon=True,
        )
        self.generation_thread.start()
        self.is_generating = True

    def reset(self, history_length=None, smoothing_alpha=None):
        if self.is_generating:
            self.pause_generation()
        self.frame_buffer.clear()
        self.current_text = ""
        self._last_generated_text = None
        if history_length is not None:
            self.history_length = history_length
        if smoothing_alpha is not None:
            self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
        self.model.length = int(self._base_schedule_config["length"])
        self.model.seed = int(self._base_cfg_config["seed"])

    def get_next_frame(self):
        f = self.frame_buffer.get_frame()
        if f is not None:
            with self._perf_lock:
                self._perf["frames_consumed"] += 1
        return f

    def export_performance(self, out_dir: str = "."):
        """Snapshot the current perf stats to a JSON file. Returns the path."""
        import json
        import os
        with self._perf_lock:
            snap = dict(self._perf)
            snap["batches"] = list(snap["batches"])
        batches = snap["batches"]
        n = len(batches)
        if n:
            batch_ms = sorted(b["batch_ms"] for b in batches)
            ik_ms = sorted(b["ik_ms"] for b in batches)
            model_ms = sorted(b["model_only_ms"] for b in batches)
            frames = sum(b["frames"] for b in batches)
            session_s = time.time() - snap["session_started_at"]
            def pct(arr, p):
                if not arr: return 0.0
                k = max(0, min(len(arr) - 1, int(round((p / 100.0) * (len(arr) - 1)))))
                return arr[k]
            snap["summary"] = {
                "batches": n,
                "total_frames_generated": frames,
                "frames_pushed": snap["frames_pushed"],
                "frames_consumed": snap["frames_consumed"],
                "peak_buffer_size": snap["peak_buffer_size"],
                "session_seconds": session_s,
                "achieved_consume_fps": snap["frames_consumed"] / session_s if session_s > 0 else 0.0,
                "batch_ms_p50": pct(batch_ms, 50),
                "batch_ms_p95": pct(batch_ms, 95),
                "batch_ms_mean": sum(batch_ms) / n,
                "ik_ms_mean": sum(ik_ms) / n,
                "model_only_ms_mean": sum(model_ms) / n,
                "ik_overhead_pct": (sum(ik_ms) / sum(batch_ms) * 100.0) if sum(batch_ms) > 0 else 0.0,
            }
        else:
            snap["summary"] = {"batches": 0, "note": "no batches generated yet"}
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime("%Y%m%dT%H%M%S")
        path = os.path.join(out_dir, f"perf_MMM_{ts}.json")
        with open(path, "w") as fp:
            json.dump(snap, fp, indent=2, default=str)
        return path

    def get_broadcast_frames(self, after_id, count=8):
        with self.broadcast_lock:
            frames = [
                (fid, joints) for fid, joints in self.broadcast_frames
                if fid > after_id
            ]
        return frames[:count]

    def get_buffer_status(self):
        return {
            "buffer_size": self.frame_buffer.size(),
            "target_size": self.frame_buffer.target_size,
            "is_generating": self.is_generating,
            "current_text": self.current_text,
            "smoothing_alpha": self.smoothing_alpha,
            "history_length": self.history_length,
            "schedule_config": dict(self._base_schedule_config),
            "cfg_config": dict(self._base_cfg_config),
        }


_model_manager = None


def get_model_manager():
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
