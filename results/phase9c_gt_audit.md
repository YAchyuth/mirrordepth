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

> **Phase 12 correction (see below, item 4):** this worst-6 list and several numbers in this
> section were recomputed after Phase 12 item 2 found and fixed a real evaluation bug (a
> degenerate whole-image alignment on high-mirror-fraction images, `mirrordepth/evaluate.py`'s
> `align_least_squares`). The set below is the worst 6 *after* that fix; `678` (worst-6 under the
> old, buggy alignment) is no longer in it, replaced by `742`. The ratio check (item 1) and the
> bit-identical-GT-in-mask finding (below) are untouched by this, since neither depends on any
> model prediction or alignment -- but the "why B1gt specifically looks worse" causal claim
> originally in item 4 did depend on it, and has been rewritten.

## 2 + 3. Re-derivation and diff against the 6 worst B1gt images

Worst 6 by B1gt mirror AbsRel (NYU val/test, after the Phase 12 alignment fix): `1353, 723, 742,
1294, 440, 185` (all test split).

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
  images (742, 1294, 440, 185): up to ~1.15 m difference on up to 42% of ring pixels (742, 185).
  Cause: Mirror3D's raw delta map is nonzero up to thousands of pixels past its own mask
  boundary on images with 2-3 mirror instances -- i.e. Mirror3D's own annotation leaks
  correction values past its labeled mirror boundary. Real, but not what explains the worst-6
  ranking (see item 4ii).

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
regardless of (i).** All 6 worst images have GT depth down to exactly this project's 0.1 m
validity floor inside the mask (not a clipping pile-up: at most 0.65% of near-floor (<0.3m)
pixels sit exactly at 0.100 across the 6 images, the rest are smoothly distributed 0.1-0.5 m,
i.e. genuinely small corrected values, not a processing artifact). Pixels with GT < 0.3 m are
only 12-69% of each image's mirror pixels but contribute **35-86% of that image's total AbsRel
sum**. This is GT-intrinsic, not method-specific: **B0 -- which has no ring/plane logic at all
-- ranks these same 6 images as its own worst 6 of 68**, in the identical order. That alone
explains why these 6 are the worst-ranked images for B1gt (and for every other method): they'd
top any method's AbsRel ranking regardless of what the method predicts.

**Correction to this document's original conclusion -- "why B1gt specifically looks worse":**
an earlier version of this analysis, run before Phase 12 item 2 found and fixed a whole-image
alignment bug (see the note after this document's title), claimed B1gt was "34-55% worse than
B0" on 4 of these 6 images and attributed that to B1gt's ring-coplanarity assumption breaking on
the ratio<0.3 images. **That claim does not survive the alignment fix.** Recomputed B1gt vs. B0
AbsRel on the current worst-6 set: `1353` +7.6%, `723` -4.7%, `742` +0.0%, `1294` -3.1%, `440`
-12.6%, `185` -0.0% -- a small, mixed effect (sometimes better, sometimes worse, by single-digit
to low-teens percentages), not a consistent, large degradation. B1p is identical to B0 on all 6
(fit fell back/was judged unreliable on every one of these specific images). The likeliest
explanation for the original, larger effect is that the old whole-image OLS alignment (Phase 12
item 2) was itself unstable on several of these images, and that instability interacted with
B1gt's ground-truth-ring-anchored plane override in a way that amplified small differences
between B1gt and B0 into large ones -- i.e. the original "B1gt looks worse" finding was
substantially an artifact of the evaluation bug, not a real property of B1gt's modeling
assumption. Mechanism (ii) above is sufficient on its own to explain why these 6 images are
hard for every method; there isn't a separate B1gt-specific story left to tell here.

**Net:** this reinforces Phase 9b's own recommendation to treat Booster as the primary
mirror-AbsRel benchmark (NYU's benchmark value is dominated by a handful of images with either
an erroneous upstream annotation or metric-denominator sensitivity, both concentrated in NYU's
relatively small, heterogeneous 68-image val+test set), and adds a concrete, reproducible
exclusion list for anyone still reporting NYU B1p/B1gt numbers.
