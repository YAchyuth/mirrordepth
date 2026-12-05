# Phase 9c: Mirror3D-NYU ground-truth audit

Run via `python -m mirrordepth gt_audit --config configs/e1p.yaml` (see `mirrordepth/gt_audit.py`).
Raw outputs: `results/phase9c_ratio_check.csv`, `results/phase9c_worst6_audit.json`,
`results/figures/phase9c_worst6_*.png`.

## 1. Mask/ring depth ratio

`ratio = median(GT depth in mirror) / median(GT depth in the same 2-24px ring plane_fit uses)`,
for every NYU val+test instance (70 total, both splits).

- Distribution: mean 0.72, median 0.73, std 0.36, range [0.10, 2.42].
- **36/70 (51%) instances fall outside [0.7, 1.3].** Full list in
  `results/phase9c_ratio_check.csv`; almost all flagged instances are *below* 0.7 (33 of 36),
  i.e. the mirror interior reads shallower than its wall, not deeper.
- This is **not** mostly an artifact of invalid-pixel-biased medians: restricting to the 38
  instances with *zero* invalid GT pixels inside the mask, the median ratio is still 0.85 and
  14/38 (37%) are still flagged.
- A separate check (ring contamination: does an instance's own ring overlap pixels where
  Mirror3D's delta map is nonzero despite being outside every mirror's mask) found this is
  widespread (median 24% of ring pixels, 70% of instances >10%) but **does not correlate**
  with the ratio anomaly (flagged instances average *less* ring contamination than non-flagged
  ones) -- it's a real, separate annotation imprecision, not the driver of (1)'s finding.

## 2 + 3. Re-derivation and diff against the 6 worst B1gt images

Worst 6 by B1gt mirror AbsRel (NYU val/test): `1353, 723, 1294, 440, 678, 185` (all test split).

Re-derived refined depth exactly as `gen_refinedD_from_delta.py`'s "nyu" branch does:
`raw_sensorD + delta_depth` as a literal uint16 add (wraps mod 2**16, matching cv2's own
add-and-store-as-uint16, no mask gating), raw_sensorD exported the same way
`export_mat_image.py` does (same transpose/crop/mm-scale this project's `data.py` already uses).

- **Inside the mirror mask, our GT is bit-identical to the official formula for all 6 images**
  (0/N pixels differ, max |diff| ~1e-7 m -- float rounding only). This rules out "our GT
  computation is wrong" for the values the mirror-AbsRel metric actually uses.
- Fraction of each instance's own mask that Mirror3D's delta never touches at all (`delta==0`
  inside the mask) is negligible everywhere: median 0.1%, max 5% across all 70 instances, and
  ~0% for 723/1294/678/1353 specifically. So the anomaly below is not a partial-annotation-
  coverage gap inside the mask.
- Outside the mask, in the 2-24px ring specifically, official vs. ours *do* diverge for 4/6
  images (1294, 440, 678, 185): up to 1,555 mm difference on up to 48% of ring pixels (678).
  Cause: Mirror3D's raw delta map is nonzero up to ~27px past its own mask boundary (median
  12-17px) on images with 2-3 mirror instances -- i.e. Mirror3D's own annotation leaks
  correction values past its labeled mirror boundary. Real, but (see below) not what explains
  the worst-6 ranking.

## 4. Conclusion: (c), with a documented (b)-style exclusion for a handful of instances

**Our GT matches Mirror3D's GT bit-for-bit. The B1gt (and more broadly B0/B1p) outliers are
explained by two independent, identified mechanisms, neither of which is a bug in this
project's code:**

**(i) A small number of instances have an implausible Mirror3D correction.** `723` (ratio
0.096), `1353` (0.139), `742` (0.184, not in the worst-6 but same pattern), `1294` (0.267),
`678` inst1 (0.272) -- 5 instances across 5 images, all with ratio < 0.3 -- have Mirror3D's own
delta correction (applied to effectively the *entire* mask, not a coverage gap) producing a
depth 3-10x shallower than the immediately surrounding wall. This is most consistent with an
error in Mirror3D's upstream mirror-plane estimate for these specific scenes (the delta map is
a single fitted plane; a wrong plane produces exactly this "whole mask shifted/tilted the wrong
way" signature) -- a known limitation of an automatically-corrected depth dataset, not
something `data.py` can fix by reprocessing. **Proposed rule: exclude any image with at least
one mirror instance at ratio < 0.3 from ring-coplanarity-dependent methods (B1p, B1gt) and/or
report metrics with/without this set.** That's `{723, 742, 1294, 1353, 678}` today, computed
directly from `results/phase9c_ratio_check.csv`, 5 of 68 NYU val+test images (~7%) -- not the
full 36/70-instance list from item 1, which would be too aggressive (a straightforward <0.7
cut discards half the benchmark and includes many instances that are merely non-wall-flush
mirrors, not erroneous ones).

**(ii) AbsRel is unstable at the near-floor GT depths several of these same images contain
regardless of (i).** All 6 worst-B1gt images have GT depth down to exactly this project's
0.1 m validity floor inside the mask (not a clipping pile-up: <0.5% of near-floor pixels sit
exactly at 0.100, the rest are smoothly distributed 0.1-0.5 m, i.e. genuinely small corrected
values, not a processing artifact). Pixels with GT < 0.3 m are only 12-69% of each image's
mirror pixels but contribute **35-86% of that image's total AbsRel sum** (single-pixel AbsRel
up to 35.5, i.e. a modest absolute error turned into a 3,550% relative one by a tiny
denominator). This is GT-intrinsic, not B1gt-specific: **B0 -- which has no ring/plane logic
at all -- ranks these same 6 images among its own worst 10** (ranks 0, 1, 2, 3, 5, 9 of 68).

**Why B1gt specifically looks worse than B0/B1p on these images:** B1gt is consistently
34-55% higher AbsRel than B0 on 5/6 of them (1353: 5.8->8.8, 723: 4.5->6.7, 1294: 2.2->3.4,
678: 2.0->2.7; 185 is identical to B0, meaning its fit fell back/was unreliable there), while
B1p is identical or near-identical to B0 on the same 5 (its fit was unreliable and fell back to
B0's own prediction on precisely these images, consistent with B1p's much lower reliability
rate reported in Phase 9b). B1gt's higher reliability rate means it *does* commit to a
plane-extrapolated prediction on these images, and that prediction is anchored to the ring
(by construction) -- so exactly where GT diverges sharply from the ring (mechanism (i)),
B1gt's prediction diverges sharply from GT too. This is a direct, predictable consequence of
B1gt's modeling assumption (mirror is coplanar with its ring) being violated on this specific
subset, not an implementation bug.

**Net:** this reinforces Phase 9b's own recommendation to treat Booster as the primary
mirror-AbsRel benchmark (NYU's benchmark value is dominated by a handful of images with either
an erroneous upstream annotation or metric-denominator sensitivity, both concentrated in NYU's
relatively small, heterogeneous 68-image val+test set), and adds a concrete, reproducible
exclusion list for anyone still reporting NYU B1p/B1gt numbers.
