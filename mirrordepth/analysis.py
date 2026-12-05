"""PLAN.md Phase 9b: seed-aggregation, paired-bootstrap, and per-image-distribution analysis.

Kept here as real package code, not an ad hoc /tmp script -- ad hoc analysis was flagged twice
already (Phase 8, Phase 9) by experiment-auditor as a reproducibility gap. Not wired into any
pipeline stage: it's read-only reporting over files `evaluate.py`/`train.py` already write.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mirrordepth.evaluate import PROCESSED_DIR, RUNS_DIR, compute_metrics


def load_metrics_json(exp_name: str) -> dict:
    with open(RUNS_DIR / exp_name / "metrics.json") as f:
        return json.load(f)


# PLAN.md Phase 12 (reduced, 2026): which run directories back each main-table row. Single-dir
# rows (B0/B1/B1p/B1gt) are deterministic oracle/zero-shot baselines, no seed variance. The
# E1c/E1p/E2 rows are Phase 9b's fixed-step, no-val-peeking protocol (1000 steps, checkpoint_selection:
# fixed_final), 3 seeds each -- the only protocol for these that doesn't have look-ahead bias, so
# it's what the main table reports (not the original single-seed e1c/e1p/e2 val-best runs).
MAIN_EXP_GROUPS = {
    "B0": ["B0"], "B1": ["B1"], "B1p": ["B1p"], "B1gt": ["B1gt"],
    "E1c": ["e1c_s42", "e1c_s43", "e1c_s44"],
    "E1p": ["e1p_s42", "e1p_s43", "e1p_s44"],
    "E2": ["e2_s42", "e2_s43", "e2_s44"],
}

# Phase 9c (results/phase9c_gt_audit.md, section 4i): NYU test instances with mask/ring GT depth
# ratio < 0.3, most consistent with an error in Mirror3D's upstream mirror-plane annotation, not
# this project's processing. Reported as an explicit exclusion set, not folded into the default
# NYU numbers.
NYU_RATIO_LT_0_3_EXCLUDE = {"678", "692", "723", "724", "742", "1294", "1353"}


def seed_mean_std(exp_names: list[str], dataset_key: str, metric: str,
                   pixel_set: str = "mirror") -> tuple[float, float, list[float]]:
    """Mean/std of a dataset-level metric (e.g. "mirror3d_nyu_val", "AbsRel") across seed runs."""
    vals = []
    for e in exp_names:
        v = load_metrics_json(e).get(dataset_key, {}).get(pixel_set, {}).get(metric)
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)), float(np.std(vals)), vals


def per_image_mirror_values(exp_name: str, dataset: str, split: str, metric: str = "AbsRel") -> dict[str, float]:
    """sample_id -> per-image mirror metric, read from the already-written metrics_per_image.csv."""
    path = RUNS_DIR / exp_name / "metrics_per_image.csv"
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["dataset"] != dataset or row["split"] != split:
                continue
            v = row.get(f"{metric}_mirror", "")
            if v != "" and v.lower() != "nan":
                out[row["sample_id"]] = float(v)
    return out


def distribution_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
    }


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_resamples: int = 2000,
                      seed: int = 0) -> dict:
    """95% CI (2.5/97.5 percentiles) for mean(a) - mean(b) over the sample_ids common to both,
    resampled with replacement. Same methodology used for every other paired CI this project
    reports (Phase 8/9 STOP messages)."""
    common = sorted(set(a) & set(b))
    diffs = np.array([a[sid] - b[sid] for sid in common])
    rng = np.random.RandomState(seed)
    n = len(common)
    boot = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boot[i] = diffs[idx].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_common": n, "mean_diff": float(diffs.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "clear": bool(lo > 0 or hi < 0)}


def _load_depth_pred(exp_name: str, dataset: str, sample_id: str) -> np.ndarray:
    return np.load(RUNS_DIR / exp_name / "preds" / f"{dataset}_{sample_id}.npz")["depth"].astype(np.float64)


def seed_averaged_per_image(seed_exp_names: list[str], dataset: str, split: str) -> dict[str, dict]:
    """Averages the SAVED (already scale/shift-aligned) depth predictions across seeds for each
    image, then recomputes mirror metrics from that averaged depth -- a CI for the seed-averaged
    PREDICTION (PLAN.md Phase 9b step 3), not an average of three separate per-seed CIs."""
    base = PROCESSED_DIR / dataset / split
    with open(base / "index.csv") as f:
        rows = list(csv.DictReader(f))

    out = {}
    for row in rows:
        sid = row["sample_id"]
        try:
            depths = [_load_depth_pred(e, dataset, sid) for e in seed_exp_names]
        except FileNotFoundError:
            continue
        avg_depth = np.mean(depths, axis=0)
        gt_depth = np.load(base / "depth" / f"{sid}.npz")["depth"].astype(np.float32)
        mask = np.array(Image.open(base / "mask" / f"{sid}.png")) > 0
        valid = gt_depth > 0
        out[sid] = compute_metrics(avg_depth, gt_depth, valid & mask)
    return out
