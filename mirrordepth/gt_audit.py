"""Phase 9c: audit the Mirror3D-NYU ground truth (PLAN.md addendum, 2026).

Three checks, run against data/processed/mirror3d_nyu directly (not a trained model):

1. For every val/test mirror instance, ratio = median(GT depth in mask) / median(GT depth
   in the same 2-24px fitting ring used by plane_fit -- see planefit.py). A flat,
   wall-mounted mirror should read close to 1; this flags instances that don't.
2. Re-derive refined depth exactly as Mirror3D's gen_refinedD_from_delta.py does for the
   NYU ("non-mp3d") case: raw_sensorD + delta_depth as a literal uint16 add (wraps mod
   2**16, matching cv2's own behavior), with NO mask gating -- unlike this project's
   data.py, which only adds delta where the combined mirror mask is set. Diffing the two
   isolates (a) whether our GT is bit-identical to the official formula inside the mask
   (it is, for every instance checked) and (b) how far Mirror3D's own delta annotation
   leaks past its own mask boundary, which matters because that leakage can land inside
   the fitting ring.
3. One combined 5-panel-per-row figure (RGB / raw sensor depth / decoded signed delta / our
   refined GT / mask), one row per worst B1gt image by mirror AbsRel -- the images this
   audit was commissioned to explain -- plus printed min/median/max in both the mask and
   the ring (Phase 12: merged from 6 separate PNGs into results/figures/phase9c_worst6.png).

See results/phase9c_gt_audit.md for the conclusion this produced.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mirrordepth.config import REPO_ROOT, Config
from mirrordepth.data import _extract_nyu_rgb_depth
from mirrordepth.planefit import instance_masks, _ring_for_instance
from mirrordepth.plots import _setup_style

_setup_style()  # match the rest of the repo's figures (11pt font, white background) even when
                 # this module is imported standalone, e.g. `python -m mirrordepth gt_audit`

logger = logging.getLogger("mirrordepth")

RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
PROC = REPO_ROOT / "data" / "processed" / "mirror3d_nyu"
MAT_PATH = REPO_ROOT / "data" / "raw" / "nyu_depth_v2" / "nyu_depth_v2_labeled.mat"
DELTA_DIR = REPO_ROOT / "data" / "raw" / "mirror3d_nyu" / "unzipped" / "nyu" / "delta_depth_precise"
RING_R_IN, RING_R_OUT = 2, 24  # must match configs/*.yaml pseudolabel.ring_r_in/ring_r_out
MIN_AREA_FRAC = 0.005  # must match configs/*.yaml pseudolabel.min_instance_area_frac
RATIO_LO, RATIO_HI = 0.7, 1.3
N_WORST = 6


def _instance_rings(mask: np.ndarray, instance_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(inst_mask, ring), ...] using this project's own plane_fit ring definition."""
    out = []
    for inst_mask in instance_masks(mask, instance_ids, MIN_AREA_FRAC):
        other = mask & ~inst_mask
        out.append((inst_mask, _ring_for_instance(inst_mask, other, RING_R_IN, RING_R_OUT)))
    return out


def ratio_check() -> list[dict]:
    """Item 1: median(GT in mask) / median(GT in ring) for every NYU val/test instance."""
    rows = []
    for split in ("val", "test"):
        split_dir = PROC / split
        for row in csv.DictReader(open(split_dir / "index.csv")):
            sid = row["sample_id"]
            depth = np.load(split_dir / "depth" / f"{sid}.npz")["depth"]
            mask = np.array(Image.open(split_dir / "mask" / f"{sid}.png")) > 0
            instance_ids = np.array(Image.open(split_dir / "instance" / f"{sid}.png"))
            valid = depth > 0

            for inst_idx, (inst_mask, ring) in enumerate(_instance_rings(mask, instance_ids)):
                inst_valid, ring_valid = inst_mask & valid, ring & valid
                n_inst, n_ring = int(inst_valid.sum()), int(ring_valid.sum())
                med_inst = float(np.median(depth[inst_valid])) if n_inst >= 5 else None
                med_ring = float(np.median(depth[ring_valid])) if n_ring >= 5 else None
                ratio = med_inst / med_ring if med_inst is not None and med_ring not in (None, 0) else None
                rows.append({
                    "split": split, "sample_id": sid, "instance_idx": inst_idx,
                    "n_inst_valid": n_inst, "n_ring_valid": n_ring,
                    "med_inst_depth_m": med_inst, "med_ring_depth_m": med_ring, "ratio": ratio,
                })
    return rows


def _official_refined_mm(raw_mm: np.ndarray, delta_mm: np.ndarray) -> np.ndarray:
    """gen_refinedD_from_delta.py's "nyu" (non-mp3d) branch, literally: cv2.imread(...,
    IMREAD_ANYDEPTH) gives uint16 arrays; `raw + delta` in numpy, same dtype, wraps mod
    2**16 with no upcast -- identical to cv2's own add-and-store-as-uint16. No mask gating
    at this step (that only happens in the mp3d branch, not used for NYU)."""
    return raw_mm.astype(np.uint16) + delta_mm.astype(np.uint16)


def worst_b1gt_images(n: int = N_WORST) -> list[tuple[str, str]]:
    path = REPO_ROOT / "runs" / "B1gt" / "metrics_per_image.csv"
    rows = [r for r in csv.DictReader(open(path))
            if r["dataset"] == "mirror3d_nyu" and r["split"] in ("val", "test")]
    rows.sort(key=lambda r: -float(r["AbsRel_mirror"]))
    return [(r["sample_id"], r["split"]) for r in rows[:n]]


def audit_worst_images(worst: list[tuple[str, str]]) -> dict:
    """Items 2+3: re-derive refined depth exactly as Mirror3D's script does, diff against
    data/processed, and save one combined RGB/raw/delta/GT/mask figure (one row per image)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    fig, all_axes = plt.subplots(len(worst), 5, figsize=(22, 4.2 * len(worst)))
    all_axes = np.atleast_2d(all_axes)
    with h5py.File(MAT_PATH, "r") as h5:
        for row_idx, (sid, split) in enumerate(worst):
            rgb, raw_mm = _extract_nyu_rgb_depth(h5, int(sid))
            delta_mm = np.array(Image.open(DELTA_DIR / f"{sid}.png"))
            mask = np.array(Image.open(PROC / split / "mask" / f"{sid}.png")) > 0
            instance_ids = np.array(Image.open(PROC / split / "instance" / f"{sid}.png"))
            our_depth_m = np.load(PROC / split / "depth" / f"{sid}.npz")["depth"]

            assert raw_mm.shape == delta_mm.shape == mask.shape == our_depth_m.shape, (
                f"{sid}: shape mismatch raw={raw_mm.shape} delta={delta_mm.shape} "
                f"mask={mask.shape} depth={our_depth_m.shape}")

            delta_signed = np.where(delta_mm.astype(np.int32) >= 32768,
                                     delta_mm.astype(np.int32) - 65536, delta_mm.astype(np.int32))
            # The LITERAL thing gen_refinedD_from_delta.py writes to disk: a wrapped uint16
            # PNG, no mask gating, no signed decoding (a downstream reader of that PNG has no
            # way to know delta was two's-complement signed -- it just sees a final uint16 mm
            # value). Apply data.py's own min/max-depth sanity filter directly to THAT value,
            # which is what any reasonable consumer of the official PNG would also have to do
            # (a true-negative sum wraps to an implausible ~61-65m value, caught by >20000mm
            # either way).
            official_wrapped_mm = _official_refined_mm(raw_mm, delta_mm).astype(np.int32)
            official_m = np.where((official_wrapped_mm < 100) | (official_wrapped_mm > 20000),
                                   0.0, official_wrapped_mm / 1000.0)
            diff_m = official_m - our_depth_m.astype(np.float64)

            ring_all = np.zeros_like(mask)
            for inst_mask, ring in _instance_rings(mask, instance_ids):
                ring_all |= ring
            leak_outside_mask = int(((delta_signed != 0) & ~mask).sum())

            def stats(region: np.ndarray) -> dict:
                vals = our_depth_m[region & (our_depth_m > 0)]
                if vals.size == 0:
                    return {"n": 0}
                return {"n": int(vals.size), "min": float(vals.min()),
                        "median": float(np.median(vals)), "max": float(vals.max())}

            results[sid] = {
                "split": split,
                "gt_in_mask": stats(mask),
                "gt_in_ring": stats(ring_all),
                "delta_leak_outside_mask_px": leak_outside_mask,
                "diff_in_mask": {"n_px_differ": int((np.abs(diff_m[mask]) > 1e-6).sum()),
                                  "n_mask_px": int(mask.sum()),
                                  "max_abs_diff_m": float(np.abs(diff_m[mask]).max()) if mask.any() else 0.0},
                "diff_in_ring": {"n_px_differ": int((np.abs(diff_m[ring_all]) > 1e-6).sum()),
                                  "n_ring_px": int(ring_all.sum()),
                                  "max_abs_diff_m": float(np.abs(diff_m[ring_all]).max()) if ring_all.any() else 0.0},
            }

            vmax = float(np.percentile(our_depth_m[our_depth_m > 0], 99)) if (our_depth_m > 0).any() else 5.0
            axes = all_axes[row_idx]
            axes[0].imshow(rgb); axes[0].set_title("RGB")
            im1 = axes[1].imshow(raw_mm / 1000.0, cmap="viridis", vmin=0, vmax=vmax)
            axes[1].set_title("raw `depths` (sensor, m)"); plt.colorbar(im1, ax=axes[1], fraction=0.046)
            im2 = axes[2].imshow(delta_signed / 1000.0, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            axes[2].set_title("delta (decoded, signed, m)"); plt.colorbar(im2, ax=axes[2], fraction=0.046)
            im3 = axes[3].imshow(our_depth_m, cmap="viridis", vmin=0, vmax=vmax)
            axes[3].set_title("refined GT (ours, m)"); plt.colorbar(im3, ax=axes[3], fraction=0.046)
            axes[4].imshow(mask, cmap="gray"); axes[4].set_title("mirror mask")
            for ax in axes:
                ax.axis("off")
            axes[0].text(-0.08, 0.5, f"{split}/{sid}", transform=axes[0].transAxes, rotation=90,
                         va="center", ha="center", fontsize=11)
    fig.suptitle(f"Phase 9c -- the {len(worst)} worst B1gt mirror-AbsRel NYU images")
    fig.tight_layout(rect=(0, 0, 1, 0.97))  # reserve room so suptitle doesn't overlap row-0's colorbar
    fig.savefig(FIG_DIR / "phase9c_worst6.png", dpi=130)
    plt.close(fig)
    return results


def run(cfg: Config, force: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ratio_rows = ratio_check()
    with open(RESULTS_DIR / "phase9c_ratio_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ratio_rows[0].keys()))
        w.writeheader()
        w.writerows(ratio_rows)

    worst = worst_b1gt_images()
    worst_results = audit_worst_images(worst)
    with open(RESULTS_DIR / "phase9c_worst6_audit.json", "w") as f:
        json.dump(worst_results, f, indent=2)

    logger.info("gt_audit: wrote results/phase9c_ratio_check.csv, results/phase9c_worst6_audit.json, "
                 "results/figures/phase9c_worst6.png")
