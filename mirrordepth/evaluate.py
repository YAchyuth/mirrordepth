"""Phase 2: alignment + metrics, and the B0/B1 (no-training) baselines."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from mirrordepth import planefit
from mirrordepth.config import REPO_ROOT, Config, seed_everything
from mirrordepth.models import infer_disparity, load_processor, load_teacher

logger = logging.getLogger("mirrordepth")

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RUNS_DIR = REPO_ROOT / "runs"

MAX_DEPTH_M = 10.0  # indoor room-scale cap (standard NYU-style eval convention)
PLANARITY_RANSAC_ITERS = 200
PLANARITY_INLIER_THRESH_M = 0.02
ALIGN_RANSAC_ITERS = 500
ALIGN_RANSAC_INLIER_FRAC = 0.05  # inlier threshold, as a fraction of valid pixels' median |gt_disp|
ALIGN_RANSAC_SCORE_SAMPLES = 5000  # score each hypothesis on a random subsample, not every pixel
                                     # (up to ~280k valid pixels/image otherwise -- standard
                                     # large-point-set RANSAC practice; the winning hypothesis'
                                     # final inlier set and refit still use every valid pixel)


def align_least_squares(pred_disp: np.ndarray, gt_depth: np.ndarray, valid: np.ndarray,
                         seed: int = 0) -> tuple[float, float]:
    """Scale+shift so pred_disp best matches 1/gt_depth (disparity space), over `valid` pixels.

    Fit via RANSAC (2-point minimal sample, refit by ordinary least squares on the winning
    inlier set), not plain OLS. PLAN.md Phase 12 item 2 found plain OLS over the *whole* image
    (the intended "the mirror can't cheat" protocol) breaks down on high-mirror-fraction images:
    on NYU test images 670/730/709 (29-37% mirror), the teacher's disparity correlates with
    ground-truth disparity at 0.87-0.98 over non-mirror pixels alone, but the whole-image
    correlation collapses to ~0 or goes negative once the large, differently-distributed mirror
    region is included in a single OLS fit -- producing a near-zero scale (670: a=0.004, a
    visually constant depth map) or a sign-flipped one (730: a=-0.049, so the farther something
    reads in disparity, the *closer* OLS places it in depth). RANSAC recovers the fit the
    non-mirror majority actually supports (confirmed: non-mirror AbsRel on these images drops
    from 0.25-0.37 under OLS to 0.04-0.13 under RANSAC, in line with this project's aggregate
    non-mirror AbsRel) while still fitting over the whole image, blind to the mirror mask --
    it just naturally treats the mirror's contiguous outlier cluster as RANSAC outliers rather
    than being dominated by it."""
    gt_disp = np.zeros_like(gt_depth, dtype=np.float64)
    gt_disp[valid] = 1.0 / gt_depth[valid]
    x = pred_disp[valid].astype(np.float64)
    y = gt_disp[valid]
    n = len(x)
    if n < 2:
        return 0.0, float(y[0]) if n else 0.0

    rng = np.random.RandomState(seed)
    thresh = max(ALIGN_RANSAC_INLIER_FRAC * float(np.median(np.abs(y))), 1e-8)
    idx_all = np.arange(n)
    if n <= ALIGN_RANSAC_SCORE_SAMPLES:
        x_score, y_score = x, y
    else:
        score_idx = rng.choice(idx_all, ALIGN_RANSAC_SCORE_SAMPLES, replace=False)
        x_score, y_score = x[score_idx], y[score_idx]

    best_a, best_b, best_count = None, None, -1
    for _ in range(ALIGN_RANSAC_ITERS):
        # rng.choice(..., replace=False) shuffles/partitions the whole population internally
        # even for a 2-item sample -- O(n) per call, dominant cost at n ~ 10^5. randint is O(1);
        # i==j is negligible odds at this n and just costs one skipped iteration when it happens.
        i, j = rng.randint(0, n, size=2)
        if x[i] == x[j]:
            continue
        a = (y[j] - y[i]) / (x[j] - x[i])
        b = y[i] - a * x[i]
        count = int((np.abs(a * x_score + b - y_score) < thresh).sum())
        if count > best_count:
            best_count, best_a, best_b = count, a, b

    if best_a is None:
        best_inliers = np.ones(n, dtype=bool)  # degenerate (e.g. all x identical): fall back to OLS on all
    else:
        best_inliers = np.abs(best_a * x + best_b - y) < thresh
        if best_inliers.sum() < 2:
            best_inliers = np.ones(n, dtype=bool)
    A = np.stack([x[best_inliers], np.ones(int(best_inliers.sum()))], axis=1)
    sol, *_ = np.linalg.lstsq(A, y[best_inliers], rcond=None)
    return float(sol[0]), float(sol[1])


def align_and_convert_to_depth(pred_disp: np.ndarray, gt_depth: np.ndarray, valid_all: np.ndarray,
                                max_depth: float = MAX_DEPTH_M, seed: int = 0) -> tuple[np.ndarray, float, float]:
    a, b = align_least_squares(pred_disp, gt_depth, valid_all, seed=seed)
    aligned_disp = a * pred_disp + b
    depth_pred = np.zeros_like(pred_disp, dtype=np.float32)
    pos = aligned_disp > 1e-6
    depth_pred[pos] = 1.0 / aligned_disp[pos]
    depth_pred = np.clip(depth_pred, 0.0, max_depth)
    return depth_pred, a, b


def compute_metrics(depth_pred: np.ndarray, gt_depth: np.ndarray, valid: np.ndarray) -> dict:
    n = int(valid.sum())
    if n == 0:
        return {"AbsRel": float("nan"), "RMSE": float("nan"), "delta125": float("nan"),
                "delta105": float("nan"), "n_valid": 0}
    p, g = depth_pred[valid], gt_depth[valid]
    ratio = np.maximum(p / g, g / p)
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta125": float(np.mean(ratio < 1.25)),
        "delta105": float(np.mean(ratio < 1.05)),
        "n_valid": n,
    }


def _backproject(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    z = depth
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


def _ransac_plane_mean_dist(points: np.ndarray, seed: int) -> float | None:
    """Fit a plane via RANSAC (robust to a few wild outliers), then return the MEDIAN distance
    of ALL region points to that plane -- not just the inlier subset used to fit it, which
    would trivially look flat regardless of how bumpy the rest of the prediction is."""
    rng = np.random.RandomState(seed)
    n = len(points)
    if n < 3:
        return None
    best_inliers, best_count = None, -1
    for _ in range(PLANARITY_RANSAC_ITERS):
        p1, p2, p3 = points[rng.choice(n, 3, replace=False)]
        normal = np.cross(p2 - p1, p3 - p1)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal = normal / norm
        dist = np.abs(points @ normal - normal @ p1)
        inliers = dist < PLANARITY_INLIER_THRESH_M
        if inliers.sum() > best_count:
            best_count, best_inliers = inliers.sum(), inliers
    if best_inliers is None or best_inliers.sum() < 3:
        return None
    pts = points[best_inliers]
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vt[-1]
    dist_all = np.abs(points @ normal - normal @ centroid)
    return float(np.median(dist_all))


def planarity_score(depth_pred: np.ndarray, mirror_mask: np.ndarray, fx: float, fy: float,
                     cx: float, cy: float, valid: np.ndarray, seed: int) -> float | None:
    region = mirror_mask & valid
    if region.sum() < 3:
        return None
    points = _backproject(depth_pred, fx, fy, cx, cy)[region]
    return _ransac_plane_mean_dist(points, seed)


def _boundary_mean_fill(rgb: np.ndarray, mirror_mask: np.ndarray, dilate_px: int = 7) -> np.ndarray:
    """B1: fill the mirror region with the mean color of its boundary (legacy pipeline's fill,
    using the ground-truth mask instead of SAM)."""
    mask_bin = (mirror_mask > 0).astype(np.uint8)
    if mask_bin.sum() == 0:
        return rgb
    kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
    dilated = cv2.dilate(mask_bin, kernel)
    boundary = (dilated > 0) & (mask_bin == 0)
    if not boundary.any():
        boundary = dilated > 0
    mean_color = rgb[boundary].reshape(-1, 3).mean(axis=0)
    filled = rgb.copy()
    filled[mask_bin > 0] = mean_color.astype(np.uint8)
    return filled


def _sid_seed(seed: int, sample_id: str) -> int:
    """sample_id is a plain integer for Mirror3D-NYU but an arbitrary scene name for Booster;
    this works for either."""
    import zlib
    return seed + zlib.crc32(sample_id.encode())


def _iter_split_samples(dataset: str, split: str):
    index_path = PROCESSED_DIR / dataset / split / "index.csv"
    with open(index_path) as f:
        for row in csv.DictReader(f):
            yield row


def _load_sample(dataset: str, split: str, sample_id: str):
    base = PROCESSED_DIR / dataset / split
    rgb = np.array(Image.open(base / "rgb" / f"{sample_id}.png").convert("RGB"))
    depth = np.load(base / "depth" / f"{sample_id}.npz")["depth"]
    mask = np.array(Image.open(base / "mask" / f"{sample_id}.png")) > 0
    instance_path = base / "instance" / f"{sample_id}.png"
    instance_ids = np.array(Image.open(instance_path)) if instance_path.exists() else None
    return rgb, depth, mask, instance_ids


def make_planefit_postprocess(cfg: Config):
    """B1p (PLAN.md Phase 8): the same plane-fit algorithm used for training pseudo-labels
    (mirrordepth/planefit.py), applied at test time with the ground-truth mirror mask instead
    of a predicted one -- the real oracle for mask-based methods, since B1's color fill can
    make a large mirror read as a near object (PLAN.md section 1, problem 2)."""
    def postprocess(pred_disp: np.ndarray, mirror_mask: np.ndarray, instance_ids, gt_depth: np.ndarray,
                     valid_all: np.ndarray, seed: int):
        virtual_disp, _reliability, stats = planefit.make_plane_fit_label(
            pred_disp.astype(np.float32), mirror_mask, instance_ids, cfg.pseudolabel, seed)
        return virtual_disp.astype(np.float64), stats
    return postprocess


def make_planefit_gt_postaligned(cfg: Config):
    """B1gt (PLAN.md Phase 9b): same ring geometry and weighting as B1p, but the plane is fit to
    the GROUND-TRUTH disparity on the ring instead of the teacher's predicted disparity --
    isolates how much of B1p's behavior is limited by the teacher's own disparity error near the
    mirror vs. the plane-fit idea itself.

    This is a POST-ALIGN function (runs after the whole image's single scale/shift alignment to
    ground truth, overriding the final depth directly -- see `_eval_dataset`'s `post_align_fn`),
    not a pre-align `postprocess_fn` like B1p: the GT-ring plane is already in true metric
    disparity, so splicing it into the teacher's own arbitrary-scale disparity array before that
    array's single whole-image affine alignment would silently rescale it by an affine calibrated
    to the teacher's unrelated scale -- see `planefit.make_plane_fit_depth_override`'s docstring
    for the concrete symptom this caused when B1gt first used the wrong hook."""
    def post_align(aligned_depth: np.ndarray, mirror_mask: np.ndarray, instance_ids, gt_depth: np.ndarray,
                    valid_all: np.ndarray, seed: int):
        gt_disp = np.zeros_like(gt_depth, dtype=np.float64)
        gt_disp[valid_all] = 1.0 / gt_depth[valid_all]
        depth_out, stats = planefit.make_plane_fit_depth_override(
            aligned_depth.astype(np.float64), mirror_mask, instance_ids, cfg.pseudolabel, seed,
            ring_source_disp=gt_disp.astype(np.float32), ring_source_valid=valid_all, max_depth=MAX_DEPTH_M)
        return depth_out, stats
    return post_align


def _eval_dataset(exp_name: str, dataset: str, split: str, model, processor, device: str,
                   fill_fn, seed: int, postprocess_fn=None, post_align_fn=None) -> tuple[list[dict], dict]:
    preds_dir = RUNS_DIR / exp_name / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    planefit_stats_rows = []

    rows = []
    for row in _iter_split_samples(dataset, split):
        sid = row["sample_id"]
        rgb, gt_depth, mirror_mask, instance_ids = _load_sample(dataset, split, sid)
        fx, fy, cx, cy = float(row["fx"]), float(row["fy"]), float(row["cx"]), float(row["cy"])

        valid_all = gt_depth > 0
        input_rgb = fill_fn(rgb, mirror_mask) if fill_fn is not None else rgb
        pred_disp_t = infer_disparity(model, processor, Image.fromarray(input_rgb), device)
        pred_disp = pred_disp_t.numpy().astype(np.float64)
        if postprocess_fn is not None:
            pred_disp, instance_stats = postprocess_fn(pred_disp, mirror_mask, instance_ids, gt_depth,
                                                         valid_all, _sid_seed(seed, sid))
            for s in instance_stats:
                planefit_stats_rows.append({"sample_id": sid, **s})

        depth_pred, a, b = align_and_convert_to_depth(pred_disp, gt_depth, valid_all, seed=_sid_seed(seed, sid))
        if post_align_fn is not None:
            depth_pred, instance_stats = post_align_fn(depth_pred, mirror_mask, instance_ids, gt_depth,
                                                         valid_all, _sid_seed(seed, sid))
            for s in instance_stats:
                planefit_stats_rows.append({"sample_id": sid, **s})

        m_mirror = compute_metrics(depth_pred, gt_depth, valid_all & mirror_mask)
        m_nonmirror = compute_metrics(depth_pred, gt_depth, valid_all & ~mirror_mask)
        m_all = compute_metrics(depth_pred, gt_depth, valid_all)
        planarity = planarity_score(depth_pred, mirror_mask, fx, fy, cx, cy, valid_all, seed)

        np.savez_compressed(preds_dir / f"{dataset}_{sid}.npz", depth=depth_pred.astype(np.float16))

        rows.append({
            "dataset": dataset, "sample_id": sid,
            "mirror_pixel_fraction": float(row["mirror_pixel_fraction"]),
            "scale_a": a, "shift_b": b, "planarity_m": planarity,
            **{f"{k}_mirror": v for k, v in m_mirror.items()},
            **{f"{k}_nonmirror": v for k, v in m_nonmirror.items()},
            **{f"{k}_all": v for k, v in m_all.items()},
        })

    def _agg(rows, prefix):
        keys = ["AbsRel", "RMSE", "delta125", "delta105"]
        out = {}
        for k in keys:
            vals = [r[f"{k}_{prefix}"] for r in rows if not np.isnan(r[f"{k}_{prefix}"])]
            out[k] = float(np.mean(vals)) if vals else None
        return out

    planarity_vals = [r["planarity_m"] for r in rows if r["planarity_m"] is not None]
    summary = {
        "n_images": len(rows),
        "mirror": _agg(rows, "mirror"),
        "non_mirror": _agg(rows, "nonmirror"),
        "all": _agg(rows, "all"),
        "planarity_mean_m": float(np.mean(planarity_vals)) if planarity_vals else None,
    }
    if planefit_stats_rows:
        n_reliable = sum(1 for s in planefit_stats_rows if s["reliable"])
        summary["planefit_reliable_instances"] = n_reliable
        summary["planefit_total_instances"] = len(planefit_stats_rows)
        stats_path = preds_dir.parent / f"planefit_stats_{dataset}_{split}.csv"
        with open(stats_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(planefit_stats_rows[0].keys()))
            writer.writeheader()
            writer.writerows(planefit_stats_rows)
    return rows, summary


def _run_experiment(exp_name: str, cfg: Config, model, processor, device: str, fill_fn, force: bool,
                     postprocess_fn=None, post_align_fn=None) -> dict:
    # Deliberately not using utils.is_stamped/write_stamp's DONE.json here: for a trained
    # experiment, train.py already writes runs/<exp>/DONE.json for ITS OWN stamp, and reusing
    # that file for evaluation's stamp too would make this step wrongly see training's stamp
    # and skip itself. The config hash is embedded in metrics.json instead.
    out_dir = RUNS_DIR / exp_name
    metrics_path = out_dir / "metrics.json"
    if not force and metrics_path.exists():
        with open(metrics_path) as f:
            cached = json.load(f)
        if cached.get("_config_hash") == cfg.hash():
            logger.info("%s already evaluated, skipping (use --force to rerun)", exp_name)
            return cached

    all_rows = []
    metrics = {}
    # Primary dataset (mirror3d_nyu) evaluates on val AND test (Phase 7: val lets us compare
    # before/after a data fix without touching test; "test" key stays as before for
    # backward compatibility with report.py/plots.py). test_dataset (booster) has no val split.
    datasets = [(cfg.data.datasets[0], "val"), (cfg.data.datasets[0], "test"), (cfg.data.test_dataset, "test")]
    for dataset, split in datasets:
        rows, summary = _eval_dataset(exp_name, dataset, split, model, processor, device, fill_fn, cfg.seed,
                                       postprocess_fn=postprocess_fn, post_align_fn=post_align_fn)
        for r in rows:
            r["split"] = split
        all_rows.extend(rows)
        key = dataset if split == "test" else f"{dataset}_{split}"
        metrics[key] = summary
        logger.info("%s / %s (%s): mirror AbsRel=%.4f delta105=%.4f | non-mirror AbsRel=%.4f | planarity=%s m",
                    exp_name, dataset, split, summary["mirror"]["AbsRel"] or float("nan"),
                    summary["mirror"]["delta105"] or float("nan"),
                    summary["non_mirror"]["AbsRel"] or float("nan"),
                    f"{summary['planarity_mean_m']:.4f}" if summary["planarity_mean_m"] else "n/a")

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys()) if all_rows else []
    with open(out_dir / "metrics_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    metrics["_config_hash"] = cfg.hash()
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def run_baselines(cfg: Config, force: bool = False) -> None:
    seed_everything(cfg.seed, logger)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(cfg.model.base)
    teacher = load_teacher(cfg.model.base, device)

    _run_experiment("B0", cfg, teacher, processor, device, fill_fn=None, force=force)
    _run_experiment("B1", cfg, teacher, processor, device, fill_fn=_boundary_mean_fill, force=force)
    _run_experiment("B1p", cfg, teacher, processor, device, fill_fn=None, force=force,
                    postprocess_fn=make_planefit_postprocess(cfg))
    # B1gt (PLAN.md Phase 9b): isolates ring-fit quality from teacher disparity error (see
    # make_planefit_gt_postaligned docstring).
    _run_experiment("B1gt", cfg, teacher, processor, device, fill_fn=None, force=force,
                    post_align_fn=make_planefit_gt_postaligned(cfg))


_BASELINE_MATCH_TOL = 0.003
_MIRROR_METRIC_KEYS = ["AbsRel", "RMSE", "delta125", "delta105"]


def _check_baseline_match(metrics: dict, exp_name: str) -> None:
    """PLAN.md Phase 9 guard: if every mirror metric is within 0.003 of B0 everywhere, this
    experiment's checkpoint didn't move from zero-shot -- mutates `metrics` in place with a
    "warning" key so no downstream table/figure/README can present it as a method result
    without that caveat."""
    b0_path = RUNS_DIR / "B0" / "metrics.json"
    if not b0_path.exists():
        return
    with open(b0_path) as f:
        b0 = json.load(f)

    all_within_tol, any_compared = True, False
    for key, summary in metrics.items():
        if key == "_config_hash" or key not in b0 or "mirror" not in summary:
            continue
        b0_mirror = b0[key].get("mirror", {})
        for mk in _MIRROR_METRIC_KEYS:
            v, b0_v = summary["mirror"].get(mk), b0_mirror.get(mk)
            if v is None or b0_v is None:
                continue
            any_compared = True
            if abs(v - b0_v) > _BASELINE_MATCH_TOL:
                all_within_tol = False

    if any_compared and all_within_tol:
        metrics["warning"] = "model output ~ B0"
        logger.warning("%s: every mirror metric is within %.3f of B0 -- model output ~ B0",
                        exp_name, _BASELINE_MATCH_TOL)


def run(cfg: Config, force: bool = False) -> None:
    """Evaluate the trained student checkpoint for this experiment (cfg.exp_name)."""
    from mirrordepth import models as models_mod

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(cfg.model.base)
    ckpt_dir = RUNS_DIR / cfg.exp_name / "checkpoints" / "best"
    model = models_mod.load_adapter(cfg, str(ckpt_dir), device)
    metrics = _run_experiment(cfg.exp_name, cfg, model, processor, device, fill_fn=None, force=force)
    if cfg.exp_name != "B0":
        _check_baseline_match(metrics, cfg.exp_name)
        metrics_path = RUNS_DIR / cfg.exp_name / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
