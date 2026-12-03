# Mirror-aware monocular depth

**Status: work in progress.** This README is a placeholder filled in properly at the end of Phase 6 (see `PLAN.md`); it will then contain the problem statement, method, results tables, figures, limitations, data download steps, licenses, and credits.

## What this is

Our CS 543 project (`legacy/`, with [Yuqi Wen](#)) fixed mirror depth with a two-step pipeline: SAM segments the mirror, the mirror region is filled with the mean color of its boundary, and Depth Anything V2 runs on the filled image. This project removes SAM at inference time by fine-tuning the Depth Anything V2 encoder with LoRA adapters so it predicts the mirror *surface* depth directly from a plain RGB image, using mirror masks only as training-time guidance.

Builds on:
- Costanzino et al., "Learning Depth Estimation for Transparent and Mirror Surfaces" (Depth4ToM), ICCV 2023 — [arXiv:2307.15052](https://arxiv.org/abs/2307.15052)
- Zhang et al., "Towards Robust Monocular Depth Estimation in Non-Lambertian Surfaces", 2024 — [arXiv:2408.06083](https://arxiv.org/abs/2408.06083)
- Tan et al., "Mirror3D", CVPR 2021 — [arXiv:2106.06629](https://arxiv.org/abs/2106.06629)
- Yang et al., "Depth Anything V2", 2024 — [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)

## Setup

This project uses the conda environment `github_projects` (Python 3.11) rather than a `.venv`, by explicit request — see the Phase 0 commit message for that deviation from `PLAN.md` section 2 rule 6.

On this machine `~/CS444/.venv/bin` is ahead of conda on `PATH`, so `conda activate github_projects` alone is **not** enough — bare `python`/`pip` will silently hit the wrong environment. `~/.local` can also shadow the env's packages. Always call the env's interpreter by its full path with `PYTHONNOUSERSITE=1`:

```bash
PY=~/miniconda3/envs/github_projects/bin/python
export PYTHONNOUSERSITE=1
$PY -m pip install -r requirements.txt
$PY -m mirrordepth all --config configs/default.yaml
```

## License

Code is MIT-licensed (see `LICENSE`). Depth-Anything-V2-Small is Apache-2.0; the Base/Large checkpoints referenced for ablations are CC-BY-NC-4.0.
