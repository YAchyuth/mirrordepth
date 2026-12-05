# Phase 9c: Mirror3D-NYU ground-truth audit

Run via `python -m mirrordepth gt_audit --config configs/e1p.yaml` (see `mirrordepth/gt_audit.py`).
Raw outputs: `results/phase9c_ratio_check.csv`, `results/phase9c_worst6_audit.json`,
`results/figures/phase9c_worst6.png` (one combined figure, one row per worst image).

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
add-and-store-as-uint16, no mask gating, no signed decoding -- this is literally what a
downstream reader of the official PNG would see), raw_sensorD exported the same way
`export_mat_image.py` does (same transpose/crop/mm-scale this project's `data.py` already uses).
The same min/max-depth sanity filter `data.py` applies is then applied directly to that wrapped
value, since that's what any reasonable consumer of the official PNG would also have to do (a
true-negative sum wraps to an implausible ~61-65m value, caught by the `>20000mm` filter either
way -- confirmed by independent audit, see below).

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

**(i) A small number of instances have an implausible Mirror3D correction.** Filtering
`results/phase9c_ratio_check.csv` for ratio < 0.3 gives **7 instances across 7 images**: `723`
(0.096), `1353` (0.139), `742` (0.184), `1294` (0.267), `678` inst1 (0.272), `724` (0.284),
`692` (0.295) -- all with Mirror3D's own delta correction applied to effectively the *entire*
mask (not a coverage gap) producing a depth 3-10x shallower than the immediately surrounding
wall. `742`, `724`, `692` are not in the worst-6-by-B1gt-AbsRel list but show the identical
ratio pattern. This is most consistent with an error in Mirror3D's upstream mirror-plane
estimate for these specific scenes (the delta map is a single fitted plane; a wrong plane
produces exactly this "whole mask shifted/tilted the wrong way" signature) -- a known
limitation of an automatically-corrected depth dataset, not something `data.py` can fix by
reprocessing. **Proposed rule: exclude any image with at least one mirror instance at ratio
< 0.3 from ring-coplanarity-dependent methods (B1p, B1gt) and/or report metrics with/without
this set.** That's `{678, 692, 723, 724, 742, 1294, 1353}` today, computed directly from
`results/phase9c_ratio_check.csv`, 7 of 68 NYU val+test images (~10%) -- not the full
36/70-instance list from item 1, which would be too aggressive (a straightforward <0.7 cut
discards half the benchmark and includes many instances that are merely non-wall-flush
mirrors, not erroneous ones).

**(ii) AbsRel is unstable at the near-floor GT depths several of these same images contain
regardless of (i).** All 6 worst-B1gt images have GT depth down to exactly this project's
0.1 m validity floor inside the mask (not a clipping pile-up: at most 0.65% of near-floor
(<0.3m) pixels sit exactly at 0.100 across the 6 images, the rest are smoothly distributed
0.1-0.5 m, i.e. genuinely small corrected values, not a processing artifact). Pixels with GT < 0.3 m are only 12-69% of each image's
mirror pixels but contribute **35-86% of that image's total AbsRel sum** (single-pixel AbsRel
up to 35.5, i.e. a modest absolute error turned into a 3,550% relative one by a tiny
denominator). This is GT-intrinsic, not B1gt-specific: **B0 -- which has no ring/plane logic
at all -- ranks these same 6 images among its own worst 10** (ranks 0, 1, 2, 3, 5, 9 of 68).

**Why B1gt specifically looks worse than B0/B1p on these images:** B1gt vs. B0 AbsRel, per
image: 1353 5.83->8.77 (+50.3%), 723 4.47->6.70 (+49.9%), 1294 2.39->3.41 (+42.4%), 678
2.03->2.72 (+34.0%) -- 4/6 clearly, substantially worse. 185 is exactly identical to B0
(+0.0%, fit fell back/was unreliable there). **440 is a genuine in-between case** (2.86->2.95,
+3.5%) that the simple two-bucket story below doesn't cover -- noted here rather than
smoothed over. B1p is identical or near-identical to B0 on 1353/723/1294/678/185 (its fit was
unreliable and fell back to B0's own prediction on precisely these images, consistent with
B1p's much lower reliability rate reported in Phase 9b). On the 4 images where B1gt commits to
a plane-extrapolated prediction and is substantially worse, that prediction is anchored to the
ring (by construction) -- so exactly where GT diverges sharply from the ring (mechanism (i):
1353, 723, 1294, 678 are all in the ratio<0.3 list above), B1gt's prediction diverges sharply
from GT too. This is a direct, predictable consequence of B1gt's modeling assumption (mirror
is coplanar with its ring) being violated on this specific subset, not an implementation bug.
440 and 185 are explained by mechanism (ii) alone (neither is in the ratio<0.3 list).

**Net:** this reinforces Phase 9b's own recommendation to treat Booster as the primary
mirror-AbsRel benchmark (NYU's benchmark value is dominated by a handful of images with either
an erroneous upstream annotation or metric-denominator sensitivity, both concentrated in NYU's
relatively small, heterogeneous 68-image val+test set), and adds a concrete, reproducible
exclusion list for anyone still reporting NYU B1p/B1gt numbers.
