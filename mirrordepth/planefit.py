"""Phase 8: plane-fit pseudo-labels (PLAN.md section 4).

For a flat mirror, disparity is linear in pixel coordinates even after DAv2's unknown affine
scale/shift: disp(u, v) = a*u + b*v + c. Fit that plane to the frozen teacher's disparity on a
ring just outside each mirror instance (real geometry, which DAv2 predicts well), then extend
it inside the instance. Falls back to the teacher's own (likely wrong, "see-through") disparity
with zero loss weight -- not a fabricated bad label -- when the fit is unreliable.

Used both to build training pseudo-labels (pseudolabel.py) and the B1p oracle-mask baseline at
test time (evaluate.py), so the per-instance splitting and plane-fit logic live here once.
"""
from __future__ import annotations

import cv2
import numpy as np


def instance_masks(mask: np.ndarray, instance_ids: np.ndarray | None, min_area_frac: float) -> list[np.ndarray]:
    """Splits a binary mirror mask into per-instance boolean masks. Uses Mirror3D's own
    instance IDs when given (several mirrors can share one binary mask but have distinct IDs);
    otherwise falls back to connected components (Booster has no instance IDs). Drops
    components under `min_area_frac` of the image area."""
    h, w = mask.shape
    min_area = min_area_frac * h * w
    if instance_ids is not None:
        out = []
        for inst_id in sorted(set(np.unique(instance_ids)) - {0}):
            inst_mask = instance_ids == inst_id
            if inst_mask.sum() >= min_area:
                out.append(inst_mask)
        if out:
            return out
        # every labeled instance was too small on its own: fall back to connected components.
    n, labels = cv2.connectedComponents(mask.astype(np.uint8))
    return [labels == label for label in range(1, n) if (labels == label).sum() >= min_area]


def _ring_for_instance(inst_mask: np.ndarray, other_mirrors_mask: np.ndarray, r_in: int, r_out: int) -> np.ndarray:
    """dilate(mask, r_out) - dilate(mask, r_in), with pixels belonging to other mirror
    instances removed. cv2.dilate pads with zeros at the image border, so a mirror cut off by
    the frame simply gets no ring pixels there -- caught below by the perimeter-coverage check,
    not by an explicit bounds test."""
    u8 = inst_mask.astype(np.uint8)
    k_in = np.ones((2 * r_in + 1, 2 * r_in + 1), np.uint8)
    k_out = np.ones((2 * r_out + 1, 2 * r_out + 1), np.uint8)
    dilated_in = cv2.dilate(u8, k_in) > 0
    dilated_out = cv2.dilate(u8, k_out) > 0
    ring = dilated_out & ~dilated_in
    return ring & ~other_mirrors_mask


def _perimeter_coverage(inst_mask: np.ndarray, ring: np.ndarray, n_sectors: int = 36) -> float:
    """Fraction of angular sectors around the instance's centroid where the ring has at least
    one pixel. Catches a mirror cut off by the image border or boxed in by other mirrors (ring
    missing on that side), which a pixel-count-only check would miss if the ring were merely
    thin rather than one-sided."""
    ys, xs = np.nonzero(inst_mask)
    if len(ys) == 0:
        return 0.0
    cy, cx = ys.mean(), xs.mean()
    ry, rx = np.nonzero(ring)
    if len(ry) == 0:
        return 0.0
    angles = np.arctan2(ry - cy, rx - cx)
    sectors = np.floor((angles + np.pi) / (2 * np.pi) * n_sectors).astype(int) % n_sectors
    return len(set(sectors.tolist())) / n_sectors


def fit_plane_weighted(disp: np.ndarray, inst_mask: np.ndarray, ring: np.ndarray, decay_px: float) -> dict:
    """Fits disp(u,v) = a*u + b*v + c on `ring` pixels via WEIGHTED least squares, weight
    exp(-dist_to_mask/decay_px), dist_to_mask = Euclidean distance transform from the instance
    mask. This is the method actually used by default (see module docstring note below for why);
    `fit_plane_ransac` is kept for comparison/ablation.

    Reliability check is the weighted-RMS residual relative to the weighted mean |disparity| on
    the ring, not RANSAC's inlier ratio -- empirically, on this project's data, RANSAC's binary
    inlier/outlier split either rejects almost everything (tight threshold) or accepts
    contaminated fits as "reliable" (loose threshold) with no threshold in between that improves
    accuracy (see PLAN.md Phase 8 STOP discussion). The distance-decayed weighting instead lets
    every ring pixel contribute, just less as it gets farther from the mirror (and more likely to
    have crossed onto a different, non-coplanar surface -- a countertop below a bathroom mirror,
    for instance), which empirically fits better even when the whole ring is heterogeneous.
    """
    ys, xs = np.nonzero(ring)
    n = len(ys)
    if n < 10:
        return {"ok": False, "n_ring": int(n)}
    dist = cv2.distanceTransform((~inst_mask).astype(np.uint8), cv2.DIST_L2, 5)
    w = np.exp(-dist[ys, xs] / decay_px)
    sw = np.sqrt(w)

    u, v = xs.astype(np.float64), ys.astype(np.float64)
    d = disp[ys, xs].astype(np.float64)
    A = np.stack([u, v, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)

    resid = A @ coef - d
    w_rms = float(np.sqrt(np.sum(w * resid ** 2) / np.sum(w)))
    w_mean_abs = float(np.sum(w * np.abs(d)) / np.sum(w))
    return {
        "ok": True, "a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]),
        "n_ring": int(n), "weighted_rms": w_rms,
        "relative_rms": w_rms / max(w_mean_abs, 1e-6),
    }


def fit_plane_ransac(disp: np.ndarray, ring: np.ndarray, inlier_frac: float, iters: int,
                      rng: np.random.RandomState) -> dict:
    """Fits disp(u,v) = a*u + b*v + c on `ring` pixels via RANSAC (3-point minimal sample,
    inlier threshold = inlier_frac * ring's median disparity), then refits by ordinary least
    squares on the winning inlier set. `ok=False` only means "couldn't fit at all" (fewer than
    3 ring pixels, or no valid minimal sample); the separate reliability checks in PLAN.md
    step 5 are applied by the caller on top of a successful fit."""
    ys, xs = np.nonzero(ring)
    n = len(ys)
    if n < 3:
        return {"ok": False, "n_ring": int(n)}
    d = disp[ys, xs].astype(np.float64)
    u, v = xs.astype(np.float64), ys.astype(np.float64)
    thresh = inlier_frac * float(np.median(np.abs(d)))
    thresh = max(thresh, 1e-8)

    idx_all = np.arange(n)
    best_inliers, best_count = None, -1
    for _ in range(iters):
        tri = rng.choice(idx_all, 3, replace=False)
        A = np.stack([u[tri], v[tri], np.ones(3)], axis=1)
        try:
            coef = np.linalg.solve(A, d[tri])
        except np.linalg.LinAlgError:
            continue
        pred = coef[0] * u + coef[1] * v + coef[2]
        inliers = np.abs(pred - d) < thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers

    if best_inliers is None or best_count < 3:
        return {"ok": False, "n_ring": int(n)}

    A = np.stack([u[best_inliers], v[best_inliers], np.ones(best_count)], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[best_inliers], rcond=None)
    residual = float(np.mean(np.abs(A @ coef - d[best_inliers])))
    return {
        "ok": True, "a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]),
        "n_ring": int(n), "n_inliers": best_count, "inlier_ratio": float(best_count / n),
        "residual": residual,
    }


def _fit_instances(source_disp: np.ndarray, source_valid: np.ndarray, mask: np.ndarray,
                    instance_ids: np.ndarray | None, pf_cfg, seed: int) -> list[dict]:
    """Shared per-instance ring-fit + reliability logic, used by both `make_plane_fit_label`
    (splices the fit into a shared disparity array) and `make_plane_fit_depth_override` (splices
    it into an already-aligned depth array) -- the fitting and reliability gating are identical
    either way; only what the caller does with a reliable fit differs."""
    rng = np.random.RandomState(seed)
    fit_method = getattr(pf_cfg, "fit_method", "weighted")
    instances = instance_masks(mask, instance_ids, pf_cfg.min_instance_area_frac)
    results = []
    for inst_idx, inst_mask in enumerate(instances):
        other = mask & ~inst_mask
        ring_geom = _ring_for_instance(inst_mask, other, pf_cfg.ring_r_in, pf_cfg.ring_r_out)
        # perimeter coverage is about the ring's SHAPE (cut off by the frame or another mirror),
        # not data availability, so it's measured on the geometric ring, before the source-validity
        # restriction below.
        perim_cov = _perimeter_coverage(inst_mask, ring_geom)
        ring = ring_geom & source_valid

        if fit_method == "weighted":
            fit = fit_plane_weighted(source_disp, inst_mask, ring, pf_cfg.weighted_decay_px)
            reliable, reason = fit.get("ok", False), None
            if not reliable:
                reason = "too_few_ring_px"
            elif fit["relative_rms"] > pf_cfg.max_relative_rms:
                reliable, reason = False, "high_relative_rms"
        elif fit_method == "ransac":
            fit = fit_plane_ransac(source_disp, ring, pf_cfg.ransac_inlier_frac, pf_cfg.ransac_iters, rng)
            reliable, reason = fit.get("ok", False), None
            if not reliable:
                reason = "ransac_failed"
            elif fit["n_inliers"] < pf_cfg.min_inliers:
                reliable, reason = False, "too_few_inliers"
            elif fit["inlier_ratio"] < pf_cfg.min_inlier_ratio:
                reliable, reason = False, "low_inlier_ratio"
            elif perim_cov < pf_cfg.min_perimeter_coverage:
                reliable, reason = False, "low_perimeter_coverage"
        else:
            raise ValueError(f"unknown pseudolabel.fit_method: {fit_method}")

        ys, xs = np.nonzero(inst_mask)
        if reliable:
            plane_vals = fit["a"] * xs + fit["b"] * ys + fit["c"]
            if np.any(plane_vals <= 0):
                reliable, reason = False, "nonpositive_disparity"

        results.append({"inst_idx": inst_idx, "inst_mask": inst_mask, "ys": ys, "xs": xs, "fit": fit,
                         "reliable": reliable, "reason": reason, "perim_cov": perim_cov,
                         "fit_method": fit_method})
    return results


def _fit_stats(r: dict) -> dict:
    fit = r["fit"]
    return {
        "instance_idx": r["inst_idx"], "n_pixels": int(r["inst_mask"].sum()), "fit_method": r["fit_method"],
        "n_ring": fit.get("n_ring", 0), "n_inliers": fit.get("n_inliers"),
        "inlier_ratio": fit.get("inlier_ratio"), "relative_rms": fit.get("relative_rms"),
        "perimeter_coverage": r["perim_cov"], "reliable": r["reliable"], "reason": r["reason"],
    }


def make_plane_fit_label(teacher_orig_disp: np.ndarray, mask: np.ndarray, instance_ids: np.ndarray | None,
                          pf_cfg, seed: int, ring_source_disp: np.ndarray | None = None,
                          ring_source_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Builds the plane-fit virtual disparity (teacher's own prediction outside all mirrors,
    fitted plane inside reliable instances) + a per-pixel reliability weight (1 = trust
    normally, 0 = unreliable instance: keep the pixel inside the loss's mirror region but give
    it zero weight rather than a fabricated bad label) + per-instance fit diagnostics.

    `pf_cfg.fit_method` selects the fitting method: "weighted" (default; see
    `fit_plane_weighted`'s docstring for why) or "ransac" (PLAN.md section 4's original spec,
    kept for comparison -- empirically worse on this project's data, see PLAN.md Phase 8 STOP).
    `pf_cfg` is `cfg.pseudolabel` (needs ring_r_in, ring_r_out, min_instance_area_frac, plus
    weighted_decay_px/max_relative_rms for "weighted" or ransac_inlier_frac/ransac_iters/
    min_inliers/min_inlier_ratio for "ransac"; min_perimeter_coverage is always computed and
    reported as a diagnostic for both methods, but only gates reliability for "ransac" --
    empirically it does not predict fit quality here, see PLAN.md Phase 8 STOP discussion).

    `ring_source_disp`/`ring_source_valid`: the disparity the RING is fit to, and where that
    disparity is defined. Default (None) is `teacher_orig_disp` everywhere, reproducing the
    original behavior exactly. IMPORTANT: this still splices the fitted plane into
    `teacher_orig_disp`'s own (possibly arbitrary, e.g. teacher-relative) scale -- only valid when
    `ring_source_disp` is ALREADY in that same scale. For a ring source in a genuinely different,
    metric scale (ground truth), use `make_plane_fit_depth_override` instead, or the spliced plane
    will be silently re-scaled by whatever affine alignment the rest of the image needs, which is
    wrong (caught in PLAN.md Phase 9b's B1gt baseline -- see that function's docstring).
    """
    virtual_disp = teacher_orig_disp.copy()
    reliability = np.ones(mask.shape, dtype=np.float32)
    source_disp = ring_source_disp if ring_source_disp is not None else teacher_orig_disp
    source_valid = ring_source_valid if ring_source_valid is not None else np.ones(mask.shape, dtype=bool)

    results = _fit_instances(source_disp, source_valid, mask, instance_ids, pf_cfg, seed)
    stats = []
    for r in results:
        if r["reliable"]:
            fit, ys, xs = r["fit"], r["ys"], r["xs"]
            virtual_disp[ys, xs] = fit["a"] * xs + fit["b"] * ys + fit["c"]
        else:
            reliability[r["inst_mask"]] = 0.0
        stats.append(_fit_stats(r))
    return virtual_disp, reliability, stats


def make_plane_fit_depth_override(aligned_depth: np.ndarray, mask: np.ndarray, instance_ids: np.ndarray | None,
                                   pf_cfg, seed: int, ring_source_disp: np.ndarray, ring_source_valid: np.ndarray,
                                   max_depth: float) -> tuple[np.ndarray, list[dict]]:
    """For an oracle baseline whose ring is fit in TRUE metric disparity (ground-truth depth,
    inverted) rather than the teacher's own arbitrary-scale disparity (PLAN.md Phase 9b's B1gt):
    the fitted plane is already in real units, so it must override the FINAL, already
    scale/shift-ALIGNED depth prediction directly (in meters, via 1/plane), not get spliced into a
    shared disparity array that's still headed into evaluate.py's single whole-image affine
    alignment -- that alignment is calibrated to the teacher's unrelated scale, and would silently
    and wrongly rescale an already-metric plane (this is what made an earlier version of B1gt look
    clearly worse than B0: the fit itself was better than B1p's by every fit-diagnostic, but its
    units were wrong by the time metrics were computed). Unreliable instances keep
    `aligned_depth`'s own value (the teacher's normally-aligned prediction) unchanged."""
    results = _fit_instances(ring_source_disp, ring_source_valid, mask, instance_ids, pf_cfg, seed)
    depth_out = aligned_depth.copy()
    stats = []
    for r in results:
        if r["reliable"]:
            fit, ys, xs = r["fit"], r["ys"], r["xs"]
            plane_disp = fit["a"] * xs + fit["b"] * ys + fit["c"]
            depth_out[ys, xs] = np.clip(1.0 / plane_disp, 0.0, max_depth)
        stats.append(_fit_stats(r))
    return depth_out, stats
