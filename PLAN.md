# PLAN.md: Mirror-aware monocular depth (CS 543 project, advanced version)

You are Claude Code working in this repository. Read this whole file before doing anything. Follow the phases in order, and stop at every **STOP** marker to report to me before continuing.

## 1. Goal

Our CS 543 project (`legacy/main.py`) fixed mirror depth with a two-step pipeline. First, SAM 3 segments the mirror. Then the mirror region is filled with the mean color of its boundary, and Depth Anything V2 (DAv2) runs on the filled image.

The new goal is to **remove SAM at inference time**. We fine-tune the DAv2 encoder with LoRA adapters so that it predicts the depth of the mirror *surface* (a flat plane), not the reflected scene behind it, from a plain RGB image. Mirror masks are used only during training, as guidance.

The final deliverable is one command that downloads data, builds the baselines, trains, evaluates, and writes a results report, plus a clean public-ready repository.

Related work we are building on (cite it in the README; do not claim the idea as new):
- Depth4ToM: Costanzino et al., "Learning Depth Estimation for Transparent and Mirror Surfaces", ICCV 2023 (arXiv:2307.15052). Pseudo-labels are made by painting mirror regions with flat colors, and the network is fine-tuned on them.
- Zhang et al., "Towards Robust Monocular Depth Estimation in Non-Lambertian Surfaces", 2024 (arXiv:2408.06083). Fine-tunes DAv2 for mirrors and transparent surfaces.
- Mirror3D: Tan et al., CVPR 2021 (arXiv:2106.06629). Dataset with mirror masks and corrected mirror depth.
- Depth Anything V2: Yang et al., 2024 (arXiv:2406.09414).

## 2. House rules: one process, no mess

These rules are as important as the results. If one of them is hard to follow, stop and ask me; do not quietly break it.

1. **One entry point.** Everything runs through `python -m mirrordepth <stage> --config configs/default.yaml`, and `python -m mirrordepth all` runs every stage in order inside **one Python process**. No shell-script chains, no `nohup`, no background jobs, no second training process. DataLoader workers are allowed: they are children of the main process and exit with it.
2. **Resumable and idempotent.** Each stage writes a `DONE.json` stamp (config hash, timestamp, key numbers) to its output folder. When a stage is rerun with the same config, it skips if the stamp matches. Training saves `last.pt` every epoch and resumes from it automatically. `--force <stage>` reruns a stage.
3. **Everything stays inside the repository.** Set these at the very top of `mirrordepth/__main__.py`, before importing torch or transformers:
   `HF_HOME=./.cache/hf`, `TORCH_HOME=./.cache/torch`, `MPLCONFIGDIR=./.cache/mpl`, `TMPDIR=./.cache/tmp`.
   Nothing gets written to `~`, `/tmp`, or anywhere else outside the repository.
4. **Fixed folder layout.** Do not create top-level files or folders other than these:
   ```
   mirrordepth/        package: __main__.py, config.py, data.py, models.py, losses.py,
                       pseudolabel.py, train.py, evaluate.py, report.py, plots.py, utils.py
   notebooks/          figures.ipynb only (see section 7.1)
   configs/            default.yaml and one yaml per experiment
   legacy/             main.py from the original CS 543 project, unchanged
   tests/              small pytest checks (run on 4 images, CPU-friendly)
   data/               raw/ and processed/ (git-ignored)
   runs/<exp_name>/    checkpoints/, preds/, metrics.json, log.txt, DONE.json (git-ignored)
   results/            final tables (.csv, .md); results/figures/ holds README figures (committed)
   .cache/             all caches (git-ignored)
   README.md  PLAN.md  pyproject.toml  requirements.txt  .gitignore  LICENSE
   ```
5. **No leftovers.** No scratch scripts in the repository root, no `test2.py`, `debug.ipynb`, `final_v3`, or copies of files. If you need a quick experiment, write it in `tests/` or delete it before the phase ends. The only notebook allowed is `notebooks/figures.ipynb`. At the end of every phase, run `git status`; it must show only intentional changes.
6. **One environment.** Use a local `.venv` (`python -m venv .venv`), and install with `pip install -r requirements.txt` only. No global installs, no conda, no `sudo`.
7. **One log per run.** Use Python `logging` to write to both the console and `runs/<exp>/log.txt`. No `print` statements left in library code. Show progress with `tqdm`.
8. **Temporary files** go in `runs/<exp>/tmp/` and are deleted when the stage finishes. Intermediate pseudo-labels are stored once, as compressed `.npz` under `data/processed/`; there are no duplicate copies.
9. **Git.** Make one commit per finished phase, with a clear message. Never commit data, checkpoints, `.cache/`, or `runs/`. Do not push; I will push.
10. **Disk budget.** Keep the whole repository, including data, under 60 GB. Keep only `best.pt` and `last.pt` per experiment.

## 3. Hardware and software

- One NVIDIA RTX 4090 (24 GB), Linux, Python 3.10+.
- Use mixed precision (bf16 autocast). Seed everything from the config (default 42), and log the seed.
- Models: load DAv2 through Hugging Face `transformers` (`depth-anything/Depth-Anything-V2-Small-hf`, plus `-Base-hf` for one ablation). Use `peft` for LoRA. Do not vendor the original DAv2 repository.
- Licenses: DAv2-Small is Apache-2.0; Base and Large are CC-BY-NC-4.0, which is fine for a course project. Say this in the README.
- `requirements.txt`: torch, torchvision, transformers, peft, accelerate, numpy, scipy, opencv-python, pillow, h5py, pyyaml, tqdm, matplotlib, pandas, pytest, jupyter, nbconvert. Pin versions after the first working install.

## 4. Data

**Primary: Mirror3D, NYUv2 subset.** It has mirror instance masks and *refined* depth, in which mirror pixels hold the depth of the mirror plane.
- Read the official Mirror3D project page and GitHub repository (https://3dlg-hcvc.github.io/mirror3d/) to find the current download instructions for the NYUv2 annotations and the matching NYUv2 RGB/depth frames. Do not guess URLs. If a download needs registration, a license form, or a login, **STOP** and tell me exactly what to do.
- Use the official Mirror3D train/val/test split. Never tune anything on the test split.
- Skip the Matterport3D and ScanNet parts. They need signed terms of use, and NYUv2 is enough for this project.

**Held-out test: Booster** (Ramirez et al., CVPR 2022): indoor scenes with mirrors and glass, with dense ground truth and mirror/transparent masks.
- Find the official download. If the test-split labels are withheld, evaluate on the labeled split, use it for testing only, and say so in the README. If it needs registration, **STOP** and tell me.
- Evaluate only on pixels labeled as mirror/specular plus the rest of the image (report both separately). Downsample to a manageable size (longest side 1024) and document this.

**Optional, only if Phase 5 says so: MSD** (Mirror Segmentation Dataset, Yang et al., ICCV 2019). It has many mirror images with masks but no depth; we would use it only for extra pseudo-labeled training images.

`data.py` turns each dataset into the same format under `data/processed/<dataset>/<split>/`: `rgb/*.png`, `depth/*.npz` (metres, float32, 0 = invalid), and `mask/*.png` (255 = mirror). It also writes one `index.csv` per split. Write one `tests/test_data.py` that checks shapes, value ranges, and that the masks line up with the images on 4 samples, and saves one overlay figure to `runs/_checks/` for me to look at.

**STOP after Phase 1** (data ready). Report the image counts per split, the mirror pixel fraction, and the overlay figure.

## 5. Method

DAv2 predicts *relative inverse depth* (disparity up to scale and shift), so all training and evaluation work up to an unknown scale and shift.

### 5.1 Baselines (no training)
- **B0 — DAv2 zero-shot:** the plain model.
- **B1 — oracle-mask fill:** our old pipeline, but with ground-truth masks instead of SAM. Fill the mirror with the boundary mean color, then run DAv2. This is an upper bound for any mask-based method and replaces SAM, so we don't need SAM 3 installed.
- **B2 — legacy SAM pipeline (optional):** run `legacy/main.py` only if SAM 3 is already available on this machine. Otherwise skip it and say so. Do not spend more than 30 minutes setting it up.

### 5.2 Pseudo-labels (Depth4ToM-style, masks used offline only)
For each training image:
1. Make N = 5 copies of the image, each with the mirror region filled with a different random uniform color, plus one copy with mid-gray.
2. Run the frozen DAv2 teacher (same size as the student) on all copies.
3. Take the per-pixel median of the predictions. This is the "virtual" disparity, in which the mirror looks like an opaque flat surface.
4. Save it as `.npz` next to the processed data, with a config hash in the filename so it is regenerated only if the settings change.

### 5.3 Student model
- DAv2 encoder (ViT) with **LoRA** on the attention `query`/`value` projections. Default rank 16, alpha 16, dropout 0.05. The DPT decoder head is also trainable. All other weights are frozen.
- Optional auxiliary head (experiment E4): a small 2-layer conv head on encoder features that predicts the mirror mask. It is used only as a training signal and ignored at test time.

### 5.4 Losses
- **Scale- and shift-invariant (SSI) loss** in disparity space (MiDaS-style: solve for scale and shift by least squares per image, then L1), applied to the pseudo-label or ground truth.
- **Mirror weighting:** pixels inside the mirror get weight `w_mirror` (default 5.0); everything else gets 1.0.
- **Keep-what-works distillation:** outside the mirror, an L1 loss toward the frozen teacher's prediction on the *original* image (weight 0.5), so the model doesn't get worse on normal regions.
- **Gradient matching loss** (multi-scale, as in MiDaS) with weight 0.5, to keep edges sharp.
- E4 only: BCE + Dice for the mask head, with weight 0.2.

### 5.5 Training defaults
AdamW, learning rate 1e-4 for LoRA and head, weight decay 0.01, cosine schedule with 500 warm-up steps, 20 epochs, batch size 8, input 518×518 (random crop + horizontal flip + light color jitter; no color jitter inside the mirror). Pick the best checkpoint by mirror-region AbsRel on **val**. Log one row per epoch to `runs/<exp>/history.csv` (epoch, train loss and each loss term, val AbsRel and δ<1.05 on mirror and non-mirror pixels, learning rate, time), because the figures need it.

### 5.6 Experiments
| ID | Training signal | Notes |
|---|---|---|
| E1 | pseudo-labels (5.2) | the main mask-free model |
| E2 | Mirror3D refined ground-truth depth | supervised, with scale/shift-invariant loss |
| E3 | pseudo-labels + ground truth (sum of both losses) | |
| E4 | E3 + auxiliary mask head | does extra guidance help? |
| A1 | E1/E3 best with LoRA rank 4 / 8 / 32 | ablation |
| A2 | E1/E3 best with `w_mirror` = 1 / 10 | ablation |
| A3 | best config on DAv2-Base | only if time allows |

Run E1 first, then **STOP** and report its numbers against B0 and B1 before running the rest.

## 6. Evaluation

For each prediction:
1. Align it to ground truth with least-squares scale and shift **in disparity space**, using valid pixels of the whole image (not just the mirror, so the mirror can't cheat).
2. Convert to depth, and clip to the valid range of the dataset.
3. Compute these metrics on three pixel sets: **mirror**, **non-mirror**, and **all**:
   AbsRel, RMSE, δ < 1.25, and δ < 1.05 (the stricter threshold Booster uses).

Also compute a **planarity score** for mirrors: back-project mirror pixels to 3D with the camera intrinsics, fit a plane with RANSAC, and report the mean distance of points to the plane (lower means flatter).

Save per-image metrics to `runs/<exp>/metrics_per_image.csv` (including each image's mirror pixel fraction) and averages to `runs/<exp>/metrics.json`. Save test predictions as float16 `.npz` in `runs/<exp>/preds/` so figures never need the GPU. Report both datasets separately. Run on the test split once per experiment at the end, not repeatedly during development.

Write `tests/test_metrics.py` that checks: a perfect prediction gives AbsRel 0 and δ 1.0, and a prediction off by a known scale/shift is aligned back to 0 error.

## 7. Report

`python -m mirrordepth report` writes to `results/`:
- `main_table.md` and `.csv`: rows B0, B1, (B2), E1–E4; columns grouped by dataset and pixel set.
- `ablation_table.md`.
- every figure in section 7.1, under `results/figures/`, by calling the same `plots.py` functions as the notebook.

Then update `README.md`: what the problem is, why mirrors fool depth models, the method (with credit to Depth4ToM), the results tables, the figures from section 7.1, honest limitations, how to run, data download steps, licenses, and credits. The original CS 543 project was done with Yuqi Wen; credit her for `legacy/` and the original idea.

### 7.1 Figures notebook (`notebooks/figures.ipynb`)

This notebook builds every figure for the GitHub README and tells the project's story in order. It is committed **with its outputs**, so GitHub shows the figures when someone opens it.

**Rules**
- All plotting code lives in `mirrordepth/plots.py`. Both the notebook and `python -m mirrordepth report` call the same functions; there is no copy-pasted plotting code.
- The notebook only *reads* saved results (`runs/*/metrics*.json`, `metrics_per_image.csv`, `history.csv`, `preds/`, `data/processed/`). No training and no model inference, so it runs on a CPU.
- Its first cell sets the repository root with relative paths (`Path.cwd().parent` if run from `notebooks/`) and checks that the needed run folders exist, with a clear error message if not.
- Every figure is saved to `results/figures/` as PNG (200 dpi, about 1600 px wide, for the README) and PDF (for slides or a paper), and shown inline.
- Each figure gets a short markdown cell above it: what it shows and the one thing to notice.

**Consistent style** (set once in `plots.py`)
- One colorblind-safe palette, with the same color per method in every figure: B0 gray, B1 blue, B2 light blue, E1 orange, E2 green, E3 purple, E4 red.
- Depth maps use the `Spectral_r` colormap, with **one shared color range per row**, so methods can be compared fairly. Error maps use `magma` with a fixed range across all figures, plus a colorbar.
- Mirror boundaries are drawn as a thin white contour from the ground-truth mask on every image panel.
- Font size at least 11 pt, no chart titles inside figures that repeat the caption, axis labels with units, no gridline clutter, white background (it must also look fine in GitHub dark mode).

**Figures, in notebook order**
1. **Teaser** (`teaser.png`): 3 test images in columns. Rows: RGB, DAv2 zero-shot, our best model. This is the first image in the README and should make the problem obvious in two seconds.
2. **Method overview** (`method.png`): a clean diagram drawn with matplotlib boxes and arrows. Training: image + mask → color fills → frozen DAv2 → median → pseudo-label → LoRA student. Test: image → student → depth, with "no mask needed" written clearly. Also write the same diagram as a Mermaid block in the README, since GitHub renders Mermaid natively.
3. **Pseudo-label examples** (`pseudolabels.png`): 3 training images. Columns: RGB, 2 of the color-filled copies, teacher depth on the original image, the median virtual label.
4. **Qualitative comparison** (`qualitative.png`): 6 test images. Columns: RGB, ground truth, B0, B1, best model, error map of the best model.
5. **Top-down point cloud** (`birdseye.png`): for 2 images, back-project depth to 3D and plot a top-down view (x against depth). Mirror points in red, everything else in gray. B0 next to the best model. This shows directly whether the mirror sits *in* the wall or appears as a "room" behind it.
6. **Main results** (`main_results.png`): grouped bar chart of mirror-region AbsRel (left) and δ<1.05 (right) for every method, one panel group per dataset, with the values written on the bars.
7. **Trade-off** (`tradeoff.png`): mirror AbsRel against non-mirror AbsRel, one point per experiment, labeled. The best place is the bottom-left corner.
8. **Training curves** (`training_curves.png`): from `history.csv`, train loss and val mirror AbsRel per epoch for E1–E4, with the chosen checkpoint marked.
9. **Ablations** (`ablations.png`): mirror AbsRel against LoRA rank, and against `w_mirror`, each with the non-mirror AbsRel on the same axes so the cost is visible.
10. **Where it helps** (`by_mirror_size.png`): per-image improvement (B0 minus best, mirror AbsRel) against mirror pixel fraction, binned into small, medium and large mirrors, with the count per bin.
11. **Failure cases** (`failures.png`): the 3 test images where the best model improved least or got worse, in the same layout as figure 4, with a one-line note under each about what went wrong. Honest failures make the repository more credible.

Use only Mirror3D (NYUv2) images in figures with photos. Check Booster's license before using any Booster image; until then, Booster appears only in charts and tables.

The README embeds figures 1, 2 (Mermaid), 4, 5, 6 and 7, and links to the notebook for the rest.

## 8. Phases and checkpoints

| Phase | Work | Stop? |
|---|---|---|
| 0 | Set up the repository skeleton, `.venv`, requirements, `.gitignore`, config system, logging, and env-var cache redirects. Move the old `main.py` into `legacy/`. | no |
| 1 | Data download and preparation, data tests, overlay figure | **STOP** |
| 2 | Evaluation code and metric tests; run B0 and B1 (and B2 if possible) | **STOP**: report baseline numbers |
| 3 | Pseudo-label generation; show 4 examples (RGB, teacher on original, virtual label) | no |
| 4 | Training loop; run E1 | **STOP**: report E1 vs B0/B1 |
| 5 | E2–E4 and ablations | no |
| 6 | Report, figures notebook (section 7.1), README, final cleanup | **STOP**: final summary, with all figures attached |

At each STOP, send me: what was done, the key numbers in a small table, problems you hit, the time each stage took, and the disk usage of `data/` and `runs/`.

## 9. Final cleanup check (Phase 6)

All of these must be true before you say you're done:
- `git status` is clean after the final commit, and the root has only the files listed in section 2.
- `python -m mirrordepth all --config configs/default.yaml` runs end to end on a fresh clone, skipping finished stages via the stamps.
- `pytest -q` passes.
- `jupyter nbconvert --to notebook --execute --inplace notebooks/figures.ipynb` runs top to bottom with no errors, on CPU, in under 5 minutes.
- The notebook's saved outputs contain no absolute paths, usernames, or warnings, and the file is under 10 MB.
- No absolute paths (`/home/...`), usernames, tokens, or API keys anywhere in the repository (`grep -rn "/home/" .` returns nothing outside `.venv` and `.cache`).
- No data, checkpoints, or Booster images are committed.
- The README numbers match `results/main_table.csv` exactly.

## 10. What not to do

- Don't use SAM or any segmentation model at inference in E1–E4. The whole point is a mask-free model.
- Don't tune on the test split or pick checkpoints by test metrics.
- Don't report a number that doesn't come from a saved `metrics.json`.
- Don't change the evaluation protocol after seeing results without telling me.
- Don't download extra datasets or models not listed here without asking.
- If something fails twice in the same way, stop and explain; don't keep trying random fixes.
