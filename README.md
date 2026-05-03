Lightly modified fork of **MMM: Generative Masked Motion Model**
(CVPR 2024, Highlight).
All credit for the model,
training recipe, and pretrained checkpoints goes to the original authors.

- Paper: [arXiv 2312.03596](https://arxiv.org/abs/2312.03596)
- Project page: <https://exitudio.github.io/MMM-page/>
- Original code: <https://github.com/exitudio/MMM>

```bibtex
@inproceedings{pinyoanuntapong2024mmm,
  title     = {MMM: Generative Masked Motion Model},
  author    = {Pinyoanuntapong, Ekkasit and Wang, Pu and Lee, Minwoo and Chen, Chen},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
               Pattern Recognition (CVPR)},
  year      = {2024}
}
```

For full setup, training, evaluation, and the original CLI commands
(`generate.py`, `train_*.py`, `GPT_eval_multi.py`, `edit.ipynb`), see the
upstream README at the project page above.

## What changed in this fork

- Added Flask + Three.js GUI mirroring the FloodDiffusion live-viewer (port `7861`).
- Added macOS support via a CUDA → MPS → CPU device fallback (CLIP pinned to CPU since MPS fp16 paths are unreliable).
- Worker keeps regenerating new batches while the prompt is unchanged so playback never stops.
- `length` exposed as a slider in the UI's Config modal (same range as `--length`).
- Skipped MMM's standalone plotly visualisation — the UI sends raw 22-joint xyz to Three.js instead.
- Backend-only performance telemetry (no UI button): `--profile` flag + `POST /api/export_performance` writes `perf_MMM_<ts>.json` for offline comparison with BAMM.
- See the project root's `COMPARISON.md` for the full paper-vs-fork diff.

## How to run

One-time setup is described in the upstream README (conda env, pretrained
checkpoint downloads). After that, from this directory:

```bash
python app.py
# open http://127.0.0.1:7861
```

Optional flags:

```bash
python app.py --port 7861 --profile --perf-dir ./
```

To dump a performance snapshot during a session:

```bash
curl -X POST http://127.0.0.1:7861/api/export_performance
```

## License

Same as upstream — see `LICENSE-CC-BY-NC-ND-4.0.md` and the licenses of all
transitive dependencies (CLIP, SMPL, SMPL-X, PyTorch3D, T2M-GPT,
HumanML3D).
