"""Standalone inference-delay benchmark for MMM (full).

Loads the MMM batch generator directly (no Flask), runs `--warmup` warmup
batches followed by `--iterations` measured batches per seed (default seeds=
1,2,3 → 30 measured iterations), writes a JSON snapshot to `--output-dir`.
No IK pass — MMM's paper doesn't include one.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import psutil
import torch


def _collect_system_info(device: str) -> dict:
    vm = psutil.virtual_memory()
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_device": device,
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch_matmul_precision": torch.get_float32_matmul_precision(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
    }
    if device.startswith("cuda"):
        try:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["cuda_memory_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2,
            )
        except Exception:
            pass
    return info


def _check_resource_pressure(label: str) -> dict:
    cpu_pct = psutil.cpu_percent(interval=1.0)
    vm = psutil.virtual_memory()
    ram_used_pct = vm.percent
    warnings = []
    if cpu_pct >= 50:
        warnings.append(f"high CPU pressure: {cpu_pct:.0f}% busy across cores")
    if ram_used_pct >= 80:
        warnings.append(f"high RAM pressure: {ram_used_pct:.0f}% used "
                        f"({vm.available / 1e9:.1f} GB free)")
    if vm.available < 2 * 1024**3:
        warnings.append(f"low free RAM: only {vm.available / 1e9:.2f} GB available")
    snapshot = {
        "cpu_percent_1s": cpu_pct,
        "ram_used_percent": ram_used_pct,
        "ram_available_gb": round(vm.available / 1e9, 2),
        "warnings": warnings,
    }
    print(f"[{label}] resource snapshot: CPU {cpu_pct:.0f}%, RAM {ram_used_pct:.0f}% used")
    for w in warnings:
        print(f"[{label}] WARNING — {w}; numbers will be noisier than usual")
    return snapshot


def _param_count(*models) -> int:
    total = 0
    for m in models:
        if m is None:
            continue
        total += sum(p.numel() for p in m.parameters())
    return total


def _mem_snapshot(device_str: str) -> dict:
    info = {"rss_mb": round(psutil.Process().memory_info().rss / 1e6, 2)}
    if device_str.startswith("mps"):
        try:
            info["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 2)
            info["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1e6, 2)
        except Exception:
            pass
    elif device_str.startswith("cuda"):
        try:
            info["cuda_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 2)
            info["cuda_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        except Exception:
            pass
    return info


def _motion_quality_humanml3d(joints: np.ndarray) -> dict:
    if joints is None or len(joints) < 2:
        return {}
    foot_idx = [3, 4, 7, 8]
    feet = joints[:, foot_idx, :]
    feet_y = feet[..., 1]
    threshold_y = float(np.percentile(feet_y, 10)) + 0.05
    contact = feet_y <= threshold_y
    horiz_vel = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=0), axis=-1)
    contact_pair = contact[:-1] & contact[1:]
    skate = float(horiz_vel[contact_pair].mean()) if contact_pair.any() else 0.0
    min_y = float(joints[..., 1].min())
    root_vel_xz = float(
        np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=-1).mean()
    )
    return {
        "foot_skate_m_per_frame": round(skate, 5),
        "min_joint_y_m": round(min_y, 4),
        "root_xz_velocity_m_per_frame": round(root_vel_xz, 5),
    }


_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# generate.py parses sys.argv at import — inject MMM-required flags here.
_FIXED = [
    "--resume-pth", "output/vq/2024-06-03-20-22-07_retrain/net_last.pth",
    "--resume-trans", "output/t2m/2024-06-04-09-29-20_trans_name_b128/net_last.pth",
    "--text", "placeholder",
    "--length", "196",
    "--num-local-layer", "2",
]
_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0]] + _FIXED

import options.option_transformer as option_trans
from generate import MMM, DEVICE
from utils.motion_process import recover_from_ric

_PARSED_MMM_ARGS = option_trans.get_args_parser()
_PARSED_MMM_ARGS.dataname = _PARSED_MMM_ARGS.dataset_name = "t2m"
sys.argv = _saved_argv


def _run_one_batch(mmm, mean, std, prompt: str, length: int, seed: int):
    """Returns (total_ms, frames, joints)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    with torch.no_grad():
        pred_pose = mmm(
            [prompt],
            torch.tensor([length]).to(DEVICE),
            rand_pos=False,
        )
    pose = pred_pose[0].detach().cpu().numpy()
    pose = pose * std + mean
    joints = recover_from_ric(torch.from_numpy(pose).float(), 22).numpy()
    joints = joints[:length]
    total_ms = (time.time() - t0) * 1000.0
    return total_ms, int(len(joints)), joints


def _aggregate_quality(qs: list) -> dict:
    if not qs:
        return {}
    keys = qs[0].keys()
    out = {}
    for k in keys:
        vals = [q[k] for q in qs if k in q]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 5)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=0)), 5)
    return out


def _summarize(name, device, prompt, seeds, warmup, measured, cold_start_ms,
               iters, peak_mem, param_counts, fps_playback,
               system=None, resources=None):
    warm_lat = sorted(it["latency_ms"] for it in iters)
    n = len(iters)

    def pct(arr, p):
        k = max(0, min(len(arr) - 1, int(round((p / 100.0) * (len(arr) - 1)))))
        return arr[k]

    mean_frames = sum(it["frames"] for it in iters) / max(n, 1)
    mean_total = sum(warm_lat) / max(n, 1)
    throughput = (mean_frames / mean_total) * 1000.0 if mean_total > 0 else 0.0

    ms_per_frame = (mean_total / mean_frames) if mean_frames > 0 else 0.0
    ms_per_sec_motion = ms_per_frame * fps_playback

    per_seed = {}
    for it in iters:
        per_seed.setdefault(it["seed"], []).append(it["latency_ms"])
    seed_means = {s: round(statistics.mean(v), 2) for s, v in per_seed.items()}
    cross_seed_std = (
        round(statistics.stdev(seed_means.values()), 2)
        if len(seed_means) > 1 else 0.0
    )

    qualities = [it["quality"] for it in iters if it.get("quality")]
    quality_summary = _aggregate_quality(qualities)

    summary = {
        "cold_start_ms": cold_start_ms,
        "warm_mean_ms": mean_total,
        "warm_p50_ms": pct(warm_lat, 50),
        "warm_p95_ms": pct(warm_lat, 95),
        "warm_p99_ms": pct(warm_lat, 99),
        "warm_min_ms": min(warm_lat) if warm_lat else 0.0,
        "warm_max_ms": max(warm_lat) if warm_lat else 0.0,
        "warm_stddev_ms": statistics.stdev(warm_lat) if n > 1 else 0.0,
        "warm_seed_means_ms": seed_means,
        "warm_cross_seed_stddev_ms": cross_seed_std,
        "mean_frames_per_iteration": mean_frames,
        "throughput_fps_warm": throughput,
        "ms_per_frame": round(ms_per_frame, 3),
        "ms_per_second_of_motion_at_20fps": round(ms_per_sec_motion, 2),
        "ik_overhead_pct": 0.0,
        "peak_memory": peak_mem,
        "param_counts": param_counts,
        "quality": quality_summary,
    }
    return {
        "model": name,
        "device": device,
        "prompt": prompt,
        "seeds": seeds,
        "warmup_iterations": warmup,
        "measured_iterations": measured,
        "system": system or {},
        "resources_at_start": resources or {},
        "iterations": iters,
        "summary": summary,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _peak_merge(peak: dict, snap: dict):
    for k, v in snap.items():
        peak[k] = max(peak.get(k, 0.0), v)


def main():
    parser = argparse.ArgumentParser(description="MMM inference benchmark (full)")
    parser.add_argument("--prompt", default="a person walks forward")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Measured iterations per seed (default: 10).")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seeds", default="1,2,3",
                        help="Comma-separated seeds. Total measured = "
                             "len(seeds) * iterations (default: 30).")
    parser.add_argument("--output-dir", default="/Users/anuraag/Developer/masters/ccn")
    parser.add_argument("--length", type=int, default=196)
    parser.add_argument("--no-quality", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"[MMM-bench] loading model... seeds={seeds}, iters/seed={args.iterations}")
    mmm = MMM(_PARSED_MMM_ARGS).to(DEVICE)
    mean = np.load(os.path.join(_HERE, "exit/t2m-mean.npy"))
    std = np.load(os.path.join(_HERE, "exit/t2m-std.npy"))
    device = str(DEVICE)
    print(f"[MMM-bench] device={device}, prompt={args.prompt!r}, length={args.length}")

    sys_info = _collect_system_info(device)
    print(f"[MMM-bench] system: {sys_info['platform']}, "
          f"{sys_info['cpu_count_physical']}p/{sys_info['cpu_count_logical']}l cores, "
          f"{sys_info['ram_total_gb']:.1f} GB RAM, "
          f"torch={sys_info['torch_version']}")
    resources = _check_resource_pressure("MMM-bench")

    param_counts = {"mmm_total": _param_count(mmm)}
    print(f"[MMM-bench] params: total={param_counts['mmm_total']:,}")

    peak_mem = {}
    cold_start_ms = None
    for w in range(max(args.warmup, 1)):
        seed = seeds[w % len(seeds)]
        total_ms, _, _ = _run_one_batch(mmm, mean, std, args.prompt, args.length, seed)
        if w == 0:
            cold_start_ms = total_ms
        _peak_merge(peak_mem, _mem_snapshot(device))
        print(f"[MMM-bench] warmup {w} (seed={seed}): {total_ms:.1f} ms")

    iters = []
    for seed in seeds:
        for i in range(args.iterations):
            total_ms, frames, joints = _run_one_batch(
                mmm, mean, std, args.prompt, args.length, seed,
            )
            quality = {} if args.no_quality else _motion_quality_humanml3d(joints)
            mem = _mem_snapshot(device)
            _peak_merge(peak_mem, mem)
            iters.append({
                "id": len(iters),
                "seed": seed,
                "iter_idx": i,
                "latency_ms": total_ms,
                "model_only_ms": total_ms,
                "ik_ms": 0.0,
                "frames": frames,
                "memory_after_mb": mem,
                "quality": quality,
            })
            print(f"[MMM-bench] seed={seed} iter={i}: {total_ms:.1f} ms, frames={frames}"
                  f"{', skate=' + format(quality.get('foot_skate_m_per_frame', 0), '.4f') if quality else ''}")

    snap = _summarize(
        "MMM", device, args.prompt, seeds, args.warmup, len(iters),
        cold_start_ms, iters, peak_mem, param_counts,
        fps_playback=20, system=sys_info, resources=resources,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, f"bench_MMM_{time.strftime('%Y%m%dT%H%M%S')}.json")
    with open(out, "w") as fp:
        json.dump(snap, fp, indent=2)
    print(f"[MMM-bench] wrote {out}")
    s = snap["summary"]
    print(f"[MMM-bench] warm mean: {s['warm_mean_ms']:.1f} ms,"
          f" p95: {s['warm_p95_ms']:.1f} ms,"
          f" cold: {s['cold_start_ms']:.1f} ms,"
          f" throughput: {s['throughput_fps_warm']:.1f} fps,"
          f" ms/frame: {s['ms_per_frame']:.2f},"
          f" cross-seed σ: {s['warm_cross_seed_stddev_ms']:.1f} ms")
    if peak_mem:
        print(f"[MMM-bench] peak memory: {peak_mem}")
    if s["quality"]:
        print(f"[MMM-bench] quality: {s['quality']}")


if __name__ == "__main__":
    main()
