# Mirror-aware monocular depth

**TL;DR.** The question: can a model trained offline on mirror masks match the "give it the mask
at test time" fix, without needing a mask (or a segmentation model) at inference?
- **Confirmed:** yes, with a mask at test time — the simple oracle (B1) cuts mirror-region AbsRel
  by a bootstrap-confirmed 47% on Booster and 38% on Mirror3D-NYU.
- **Not confirmed:** no, not yet without one — mask-free fine-tuning (E1c/E1p/E2) shows no
  reliable gain over zero-shot DAv2 at this data scale (57 training images); almost every 95% CI
  vs. zero-shot includes 0.
- **A caveat that affects every NYU number above:** Mirror3D-NYU's own ground-truth depth has a
  documented annotation problem on ~10% of its images that inflates every method's reported NYU
  score by a similar amount — see Results.

Monocular depth models are reliably fooled by mirrors: a mirror is a flat surface, but a depth
model sees the reflection in it and predicts depth as if it were looking *through* the mirror into
the room beyond. Our [CS 543](legacy/) project (with Yuqi Wen) fixed this with a two-step pipeline:
SAM segments the mirror, the segmented region is filled with the mean color of its boundary, and
[Depth Anything V2](https://arxiv.org/abs/2406.09414) (DAv2) runs on the filled image. That works,
but it needs a segmentation model at test time, on every image.

This project tries to remove SAM from inference: fine-tune DAv2's encoder with LoRA adapters,
using mirror masks only as training-time guidance, so the trained model predicts flat
mirror-surface depth directly from a plain RGB image — no mask, no segmentation step, at test
time. **It doesn't clearly work yet** (see Results) — but the test-time oracle that inspired it,
and a ground-truth audit that explains why one of our two benchmarks can't be trusted at face
value, are both solid results in their own right.

**What changed since the first version.** A review of v1 found three problems: the trained models
had barely trained (under 200 optimizer steps on 57 images; two of four variants' "best" checkpoint
was literally step 0, i.e. untouched zero-shot DAv2); the color-fill pseudo-label systematically
mis-estimates *large* mirrors — exactly what Mirror3D-NYU's wall mirrors are — because a big
flat-colored region reads as a big close object; and `data.py`'s choice of depth field needed
checking against Mirror3D's own scripts, since the review wasn't sure it matched what Mirror3D's
corrections are defined against. **Phase 7 found `data.py` was already correct** (re-confirmed
independently in Phase 9c's ground-truth audit: our processed depth is bit-for-bit identical to
Mirror3D's own correction formula). This version verified and audited the ground truth (Phases 7,
9c), replaced color-fill labels with **plane-fit**
labels for the primary pseudo-label method (Phase 8), rewrote training around a fixed step budget
with a learning-sanity test (Phase 9), and reran everything with 3 seeds and bootstrap confidence
intervals (Phase 9b) instead of a single number. v1's numbers are not reported below (only kept,
unreported, in `runs/_v1/`) — they were measured before any of that and are not comparable.

The method is not new: it follows **Depth4ToM** (Costanzino et al., ICCV 2023), which makes
pseudo-labels by painting over mirror/transparent regions with flat colors and fine-tuning a depth
network on them. Also related: Zhang et al. (2024) fine-tune DAv2 the same way for mirrors and
transparent surfaces; **Mirror3D** (Tan et al., CVPR 2021) is the dataset this project trains and
validates on.

## Method

Pseudo-labels for the mirror region are built one of two ways. **Plane-fit** (primary, `E1p`):
for a flat surface, disparity is linear in pixel coordinates, and a mirror is usually coplanar
with the wall around it, so we fit `a·u + b·v + c` to the frozen DAv2 teacher's disparity in a
thin ring just outside the mirror (where the teacher is reliable) and extrapolate it inside;
instances where the fit doesn't pass quality checks get **zero loss weight** inside the mask
rather than a bad label. **Color-fill** (`E1c`, kept only as a comparison): the original
Depth4ToM-style idea — fill the mirror with 5 random colors + 1 gray, run the teacher on each,
take the per-pixel median — which is what v1 used throughout.

```mermaid
flowchart LR
    subgraph Training["Training (masks used offline only)"]
        A1["image + mask"] --> A2["pseudo-label:<br/>plane-fit (primary, E1p) or<br/>color-fill (comparison, E1c)"]
        A2 --> A5["pseudo-label<br/>(virtual disparity)"]
        A5 --> A6["LoRA student<br/>(trained)"]
    end
    subgraph Test["Test"]
        B1["image"] --> B2["LoRA student"]
        B2 --> B3["depth — no mask needed"]
    end
```

A LoRA-adapted copy of DAv2 (rank 16 on the attention `q_proj`/`v_proj` projections, with the DPT
decoder also trainable) is trained against the pseudo-label with a scale/shift-invariant loss,
extra weight on mirror pixels, a gradient-matching term for sharp edges, and a distillation term
that keeps non-mirror regions anchored to the frozen teacher's own prediction. At test time, only
the trained student runs, on the unmodified image.

![Teaser](results/figures/teaser.png)

*Reading this figure: the B1 row is the one with a confirmed, bootstrap-backed fix. The bottom
row (a trained, mask-free model) is included for comparison, not because it reliably repeats
B1's correction — on these specific images it mostly doesn't (see Results below for why).*

## Results

**Booster is the primary benchmark** (38 scenes total, mirrors *and* transparent glass — see
Limitations; only **24 of the 38** contain any mirror/glass pixels at all, so mirror-region
metrics below are averaged over those 24 — the other 14 have mirror_pixel_fraction=0 and
correctly contribute nothing to a mirror-only average). Mirror3D-NYU is reported second because,
as explained below, its mirror-region ground truth has a documented, non-trivial failure mode on
~13% of its test images. Every row below is a **seed mean over 3 seeds** for the trained
experiments (E1c/E1p/E2) and a single deterministic run for the baselines; mirror AbsRel is
aligned to ground truth in disparity space (RANSAC over the whole image, so the mirror can't
cheat and a single misbehaving region can't dominate the fit either — see Limitations). Full
metrics, per-dataset 95%-paired-bootstrap CIs vs. B0, and seed stds are in
[`results/main_table.csv`](results/main_table.csv) / [`.md`](results/main_table.md).

| Method | mask at test time? | Booster mirror AbsRel ↓ | Mirror3D-NYU mirror AbsRel ↓ |
|---|---|---|---|
| B0 — DAv2 zero-shot | no | 0.079 | 1.475 |
| B1 — oracle, color-fill | **yes** | **0.042** | **0.914** |
| B1p — oracle, plane-fit | **yes** | 0.061 | 1.469 |
| B1gt — oracle, plane fit to GT ring depth | **yes** | 0.079 | 1.430 |
| E1c — fine-tuned, color-fill labels | no | 0.066 ± 0.003 | 1.410 ± 0.010 |
| E1p — fine-tuned, plane-fit labels | no | 0.068 ± 0.002 | 1.484 ± 0.007 |
| E2 — fine-tuned, real ground-truth depth | no | 0.117 ± 0.005 | 1.481 ± 0.028 |

![Main results](results/figures/main_results.png)
![Trade-off](results/figures/tradeoff.png)
![Seed variance](results/figures/phase9b_seed_variance.png)

**What actually helps, confirmed:** giving the model a ground-truth mirror mask at test time and
filling it with the color-fill oracle (B1) — no fine-tuning at all — cuts mirror AbsRel by a
bootstrap-confirmed 47% on Booster (0.079→0.042) and 38% on Mirror3D-NYU (1.475→0.914); both
95% paired-bootstrap CIs vs. B0 exclude 0. This is the one result in the whole table with a clean
answer.

**What doesn't clearly help, despite how it looks:** the plane-fit oracle (B1p) was built
specifically to fix color-fill's known flaw on large mirrors (a big flat-colored region reads as a
big close object), but it does not show a confirmed improvement over B0 on either benchmark — it's
statistically indistinguishable from zero-shot on NYU, and its apparent 23% improvement on Booster
is a point estimate only (95% CI = [-0.054, +0.008], includes 0): of 24 Booster scenes, 4 improved
(one of them, a bedroom, alone accounts for most of the net improvement), 15 are identical to B0
(the fit was judged unreliable and fell back to zero-shot), and **5 are measurably worse** — the
-23% mean is a tug-of-war between a few wins and a few losses, not a broad effect. B1gt (same ring geometry as B1p, but the plane is
fit to ground-truth ring depth instead of the teacher's disparity, to isolate the idea from the
teacher's own error) lands within statistical noise of B0 on both datasets too (see
`results/phase9c_gt_audit.md` for a direct correction of an earlier, mistaken version of this
finding).

**The core mask-free idea doesn't work at this data scale.** Fine-tuning DAv2 end-to-end — on
plane-fit labels (E1p), color-fill labels (E1c), or real ground-truth depth (E2) — shows essentially
no reliable gain over zero-shot. On Mirror3D-NYU, none of the three CIs vs. B0 exclude 0. On
Booster, E2's point estimate is worse than B0 by about 40-48% (depending on exactly how it's
averaged), consistent with overfitting 57 NYU training images, but its 95% CI includes 0
([-0.010, +0.091]) so we can't call that *confirmed* worse, only "not better, and probably not
better"; E1c isn't clearly different from B0 either way; **E1p shows a real but tiny confirmed
improvement** (-1.7%, 95% CI [-0.028, -0.00002] — excludes 0, but only just). We don't read one
label type clearing the bar by a hair, while the other two don't clear it at all, as "plane-fit
labels work" — it's the kind of result that could easily flip with a
different seed or a slightly larger eval set. This was the explicit gate for adding more training
data (PMD/MSD, PLAN.md Phase 10: "only start if E1p moved clearly away from B0"); a marginal CI on
one dataset isn't "moved clearly away from B0" by that bar, so Phase 10 and the ablations that
depend on it (Phase 11) were not run.

**Why the Mirror3D-NYU numbers specifically can't be taken at face value.** We audited the dataset's
own ground-truth depth correction (`results/phase9c_gt_audit.md`) after noticing the worst-AbsRel
NYU images looked implausible. Our ground truth is bit-for-bit identical to Mirror3D's own
correction formula — this isn't a bug in this project's data processing — but **7 of 68 NYU
val+test images have a mask/ring depth ratio below 0.3** (the mirror interior reads 3-10x shallower
than the wall immediately around it), most consistent with an error in Mirror3D's upstream
mirror-plane annotation for those specific scenes. Removing just those 7 images moves every
method's NYU mirror AbsRel down substantially and fairly uniformly (B0 1.475→1.030, B1p 1.469→1.025,
E1p 1.484→1.044 — full table in
[`results/main_table_nyu_excl7.csv`](results/main_table_nyu_excl7.csv)), i.e. a large chunk of
every NYU number is driven by a small, specific, identifiable annotation problem rather than by
how any method actually performs on the other 48 images. Combined with AbsRel's instability at
near-zero ground-truth depths (also documented there), this is why we don't treat Mirror3D-NYU as
the primary benchmark.

**A methodology note that moved every number in this table.** The per-image depth alignment
(predicted disparity → metric depth) used to be a plain least-squares fit over the whole image.
On NYU test images with an unusually large mirror (29-37% of the frame), that fit broke down —
the mirror's own disparity values, being a large and differently-distributed block of pixels,
could pull the fit to a near-zero or even sign-flipped scale, producing a visually constant or
inverted zero-shot depth map (see the teaser above) and an implausibly good *non-mirror* AbsRel
along with it. We switched to a RANSAC fit (2-point minimal sample, refit by least squares on the
inlier set) that recovers the fit the non-mirror majority of each image actually supports, while
still fitting over the whole image blind to the mirror mask (so the mirror still "can't cheat").
This made every method's reported mirror AbsRel *worse* on average (the old alignment's errors
partly canceled against the mirror prediction's own errors) and every non-mirror AbsRel
*substantially better* (NYU non-mirror AbsRel: 0.13 → 0.07, now in line with DAv2's published
zero-shot numbers on ordinary indoor scenes) — i.e. the fix makes the "zero-shot is fooled by the
mirror" story *more* visible, not less. See `mirrordepth/evaluate.py`'s `align_least_squares`.

![Qualitative comparison](results/figures/qualitative.png)
![Top-down point cloud](results/figures/birdseye.png)
![Phase 9c worst images](results/figures/phase9c_worst6.png)

The [figures notebook](notebooks/figures.ipynb) has the rest: pseudo-label examples, training
curves, where the mask-free model helps most by mirror size, and honest failure cases.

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

```bash
python -m venv .venv
source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt

# data + baselines (B0, B1, B1p, B1gt) + a throwaway single-config training sanity check
python -m mirrordepth all --config configs/default.yaml

# E1c / E1p / E2: the original runs, then Phase 9b's fixed-step, no-val-peeking, 3-seed reruns
# (each experiment trains in under a minute on an RTX 4090)
python -m mirrordepth study --study configs/study.yaml

# Phase 9c: Mirror3D-NYU ground-truth audit (results/phase9c_*)
python -m mirrordepth gt_audit --config configs/default.yaml

# regenerate tables + figures now that every experiment above exists
python -m mirrordepth report --config configs/default.yaml

# figures notebook (reads saved results only, runs on CPU, ~40s)
jupyter nbconvert --to notebook --execute --inplace notebooks/figures.ipynb
```

Every stage is resumable and idempotent: rerunning the same config skips stages whose output
already matches that config's hash (`--force <stage>` to redo one anyway).

## Limitations

- **The core mask-free idea doesn't clearly work at this data scale.** See Results above: E2's
  point estimate is 40-48% worse than B0 on Booster but its CI includes 0, so that's a point
  estimate, not a confirmed effect; E1c isn't clearly different either way; and E1p's one
  technically-significant result (Booster, -1.7%) sits right at the edge of its own confidence
  interval — not the kind of result we'd call a validated effect. Phase 10 (more pseudo-labeled
  training data from PMD/MSD) was gated on E1p moving clearly away from B0 and never started,
  because a marginal CI on one of two datasets doesn't meet that bar.
- **Mirror3D-NYU's ground truth has a specific, documented failure mode.** 7 of 68 val+test images
  have a mask/ring depth ratio below 0.3, most consistent with an error in Mirror3D's own
  mirror-plane annotation (`results/phase9c_gt_audit.md`), and AbsRel is unstable at the
  near-floor depths several of the worst images contain regardless. Both inflate every method's
  NYU mirror AbsRel by a similar amount, which is why Booster, not NYU, is the primary benchmark
  here.
- **Tiny dataset.** Mirror3D's labeled NYUv2 subset is 125 images total (57 train / 13 val / 55
  test). Every number here should be read as a trend on this specific reproduction, not a precise
  estimate — this may be *why* the mask-free idea doesn't show a reliable gain, not evidence the
  idea is wrong in general.
- **B2 (the original legacy SAM pipeline) isn't run.** `legacy/main.py` (unchanged, per the plan)
  has a SAM3 text prompt hardcoded to `"wet portion or waterfront on the cement cube surface"` from
  an unrelated earlier experiment, not mirrors — running it as-is wouldn't segment mirrors at all.
- **Booster's mask class 3 covers both mirrors and transparent glass** (undocumented by the
  dataset itself; confirmed from the paper text), so every Booster "mirror" number above includes
  glass.
- **The invalid-depth rate inside mirror regions is non-trivial (~17-18%)**, a byproduct of
  Mirror3D's delta-depth correction occasionally overshooting past zero at boundary pixels (mapped
  to this project's `0 = invalid` convention rather than left as `uint16` wraparound garbage).
- **Evaluation depth range is capped at 10m** (standard NYU-style convention) and alignment is a
  single global scale/shift per image — both are conventional choices but still choices.

## Licenses and credits

- Code in this repository: no license granted; all rights reserved (not open source).
- Depth-Anything-V2-Small (used throughout): Apache-2.0. Depth-Anything-V2-Base (`configs/a3_base.yaml`,
  prepared for the Phase 11 backbone ablation, not yet run — see Results): CC-BY-NC-4.0, fine
  for this non-commercial course project.
- Mirror3D annotations: no explicit license stated by the authors; NYUv2 itself carries no
  registration requirement. Booster: CC-BY-NC-4.0.
- The original two-step SAM + DAv2 pipeline (`legacy/`) was built with **Yuqi Wen** for CS 543;
  credit to her for that idea and implementation. This project's mask-free extension builds directly
  on **Depth4ToM** (Costanzino et al., ICCV 2023) — the pseudo-labeling idea is theirs, not new here.
