# Mirror-aware monocular depth

> **Work in progress:** the results below are from v1 and are being redone (see PLAN.md).

Monocular depth models are reliably fooled by mirrors: a mirror is a flat surface, but a depth
model sees the reflection in it and predicts depth as if it were looking *through* the mirror into
the room beyond. Our [CS 543](legacy/) project (with Yuqi Wen) fixed this with a two-step pipeline:
SAM segments the mirror, the segmented region is filled with the mean color of its boundary, and
[Depth Anything V2](https://arxiv.org/abs/2406.09414) (DAv2) runs on the filled image. That works,
but it needs a segmentation model at test time, on every image.

This project removes SAM from inference. We fine-tune DAv2's encoder with LoRA adapters, using
mirror masks only as training-time guidance, so the trained model predicts flat mirror-surface
depth directly from a plain RGB image — no mask, no segmentation step, at test time.

The method is not new: it follows **Depth4ToM** (Costanzino et al., ICCV 2023), which makes
pseudo-labels by painting over mirror/transparent regions with flat colors and fine-tuning a depth
network on them. Also related: Zhang et al. (2024) fine-tune DAv2 the same way for mirrors and
transparent surfaces; **Mirror3D** (Tan et al., CVPR 2021) is the dataset this project trains and
validates on.

## Method

```mermaid
flowchart LR
    subgraph Training["Training (masks used offline only)"]
        A1["image + mask"] --> A2["5 random color fills<br/>+ 1 gray fill"]
        A2 --> A3["frozen DAv2 teacher"]
        A3 --> A4["per-pixel median"]
        A4 --> A5["pseudo-label<br/>(virtual disparity)"]
        A5 --> A6["LoRA student<br/>(trained)"]
    end
    subgraph Test["Test"]
        B1["image"] --> B2["LoRA student"]
        B2 --> B3["depth — no mask needed"]
    end
```

For each training image, the mirror region is filled with 5 random uniform colors plus one
mid-gray, the frozen DAv2 teacher runs on each, and the per-pixel median becomes a "virtual"
disparity label — the mirror reads as an opaque flat surface, same as Depth4ToM. A LoRA-adapted
copy of DAv2 (rank 16 on the attention `q_proj`/`v_proj` projections, with the DPT decoder also
trainable) is trained against that pseudo-label with a scale/shift-invariant loss, extra weight on
mirror pixels, a gradient-matching term for sharp edges, and a distillation term that keeps
non-mirror regions anchored to the frozen teacher's own prediction. At test time, only the trained
student runs, on the unmodified image.

![Teaser](results/figures/teaser.png)

## Results

**Mirror3D (NYUv2) test set, 55 images** — mirror-region metrics, aligned to ground truth in
disparity space (least squares over the *whole* image, so the mirror can't cheat):

| Method | needs a mask at test time? | mirror AbsRel ↓ | mirror δ<1.05 ↑ | mirror planarity (m) ↓ |
|---|---|---|---|---|
| B0 — DAv2 zero-shot | no | 1.050 | 0.133 | 0.057 |
| B1 — oracle-mask fill (upper bound) | **yes** | 0.713 | 0.100 | 0.011 |
| **E1 — pseudo-labels (ours, mask-free)** | no | 1.047 | 0.130 | 0.058 |
| **E2 — real ground truth (mask-free)** | no | **0.921** | **0.102** | **0.041** |
| E3 — pseudo-labels + ground truth | no | 1.037 | 0.128 | 0.065 |
| E4 — E3 + auxiliary mask head | no | 1.027 | 0.130 | 0.052 |

Full tables (every metric × pixel set × dataset, plus the ablations) are in
[`results/main_table.csv`](results/main_table.csv) / [`.md`](results/main_table.md) and
[`results/ablation_table.md`](results/ablation_table.md).

![Main results](results/figures/main_results.png)
![Trade-off](results/figures/tradeoff.png)

**The honest headline: the mask-free approach only clearly beats zero-shot when trained on real
ground truth (E2), not on its own pseudo-labels (E1).** E1's training loss decreases steadily for
all 20 epochs, but validation mirror AbsRel gets *worse* almost immediately and never recovers past
epoch 1 — the model is reliably fitting the pseudo-label signal, it just doesn't generalize past it.
E3 and E4 (which also incorporate the pseudo-label) land in the same place. We checked this wasn't
a bug: fixed a real alignment-weighting mismatch between training and validation along the way
(see the Phase 4 commit), and the pattern held after the fix, with training loss still visibly
falling throughout. The ablations confirm it's not a capacity or loss-weighting problem either —
LoRA rank 4/8/16/32 and mirror-loss-weight 1/5/10 all land within noise of B0, and a larger backbone
(DAv2-Base) doesn't rescue it. We believe the bottleneck is the training set: only 57 images with
pseudo-labels derived from the teacher's own (imperfect) judgment on 5 color fills, which is a
fairly weak and small signal to learn a correction from. See the training-curves figure below —
it makes this pattern directly visible.

![Qualitative comparison](results/figures/qualitative.png)
![Top-down point cloud](results/figures/birdseye.png)

The [figures notebook](notebooks/figures.ipynb) has the rest: pseudo-label examples, training
curves, ablations, where the mask-free model helps most by mirror size, and honest failure cases.

## Data

- **Mirror3D (NYUv2 subset)**, Tan et al., CVPR 2021. Mirror annotations and the matching NYUv2
  RGB-D frames both download without registration (verified against the project page and GitHub
  repo). The official split has **train (70 images) and test (55 images) only — no val**; we carve
  a seeded ~20%, visibility-stratified val set out of train (57/13/55), since the training loop
  needs one for checkpoint selection. `python -m mirrordepth data` downloads and converts it.
- **Booster** (Zama Ramirez et al.), used as a held-out test set. The dataset's own `test/` split
  withholds ground truth (it's a hidden online-benchmark set) and its "Mono" release ships no
  ground truth at all — we use the **labeled `train/balanced`** portion (38 scenes) purely for our
  own evaluation, never for training, exactly as PLAN.md anticipated for a withheld-test-label
  situation. The material-category legend for its mirror/specular mask isn't documented anywhere
  obvious; we tracked it down in the paper itself (class 3 = "mirrors and transparent glass").
  Downsampled to longest side 1024px.
- Both the Matterport3D and ScanNet portions of Mirror3D need separate signed data-use agreements
  and were skipped, as planned — NYUv2 alone is enough for this project.

## How to run

This project uses the conda environment `github_projects` (Python 3.11) rather than a `.venv`, by
explicit instruction for this machine's GPUs — see the Phase 0 commit for that deviation from
`PLAN.md` section 2 rule 6. On this machine `~/CS444/.venv/bin` sits ahead of conda on `PATH`, and
`~/.local` can also shadow the env's packages, so `conda activate` alone is not reliable here —
always call the environment's interpreter by its full path with `PYTHONNOUSERSITE=1` set:

```bash
PY=~/miniconda3/envs/github_projects/bin/python
export PYTHONNOUSERSITE=1
$PY -m pip install -r requirements.txt

# sanity check: the full pipeline for one config, end to end
$PY -m mirrordepth all --config configs/default.yaml

# the full study (each experiment trains in under a minute on an RTX 4090)
for cfg in e1 e2 e3 e4 a1_r4 a1_r8 a1_r32 a2_w1 a2_w10; do
  $PY -m mirrordepth train    --config configs/$cfg.yaml
  $PY -m mirrordepth evaluate --config configs/$cfg.yaml
done
$PY -m mirrordepth pseudolabel --config configs/a3_base.yaml   # A3 needs its own teacher size
$PY -m mirrordepth train       --config configs/a3_base.yaml
$PY -m mirrordepth evaluate    --config configs/a3_base.yaml
$PY -m mirrordepth report      --config configs/default.yaml

# figures notebook (reads saved results only, runs on CPU, ~40s)
jupyter nbconvert --to notebook --execute --inplace notebooks/figures.ipynb
```

Every stage is resumable and idempotent: rerunning the same config skips stages whose output
already matches that config's hash (`--force <stage>` to redo one anyway).

## Limitations

- **Tiny dataset.** Mirror3D's labeled NYUv2 subset is 125 images total. Every number here,
  especially the 13-image val split used for checkpoint selection, should be read as a trend on
  this specific course-project reproduction, not a precise estimate.
- **The core mask-free idea (pseudo-labels) didn't clearly beat zero-shot here.** See Results above
  — only the ground-truth-supervised variant (E2) did, and it did so at some cost to non-mirror
  accuracy and to Booster generalization (0.096 mirror AbsRel on Booster vs. B0's 0.070), consistent
  with overfitting to Mirror3D-NYU's specific scenes that training on this little data hasn't ironed out.
- **B2 (the original legacy SAM pipeline) isn't run.** `legacy/main.py` (unchanged, per the plan)
  has a SAM3 text prompt hardcoded to `"wet portion or waterfront on the cement cube surface"` from
  an unrelated earlier experiment, not mirrors — running it as-is wouldn't segment mirrors at all.
- **The invalid-depth rate inside mirror regions is non-trivial (~17-18%)**, a byproduct of
  Mirror3D's delta-depth correction occasionally overshooting past zero at boundary pixels (mapped
  to this project's `0 = invalid` convention rather than left as `uint16` wraparound garbage).
- **Evaluation depth range is capped at 10m** (standard NYU-style convention) and alignment is a
  single global scale/shift per image — both are conventional choices but still choices.

## Licenses and credits

- Code in this repository: no license granted; all rights reserved (not open source).
- Depth-Anything-V2-Small (used throughout): Apache-2.0. Depth-Anything-V2-Base (ablation A3):
  CC-BY-NC-4.0, fine for this non-commercial course project.
- Mirror3D annotations: no explicit license stated by the authors; NYUv2 itself carries no
  registration requirement. Booster: CC-BY-NC-4.0.
- The original two-step SAM + DAv2 pipeline (`legacy/`) was built with **Yuqi Wen** for CS 543;
  credit to her for that idea and implementation. This project's mask-free extension builds directly
  on **Depth4ToM** (Costanzino et al., ICCV 2023) — the pseudo-labeling idea is theirs, not new here.
