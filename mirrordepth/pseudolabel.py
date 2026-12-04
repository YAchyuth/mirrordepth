"""Phase 3 / Phase 8: pseudo-labels for mirror pixels, two ways.

color_fill (Phase 3, Depth4ToM-style): fill the mirror with N random uniform colors + one
mid-gray, run the frozen teacher on each, take the per-pixel median.

plane_fit (Phase 8, PLAN.md section 4): run the teacher once on the *unmodified* image, fit
disp(u,v) = a*u + b*v + c to its disparity on a ring just outside each mirror instance, and
extend that plane inside the instance when the fit is reliable (mirrordepth/planefit.py).

Either way the result is a "virtual" disparity where the mirror reads as an opaque surface,
plus a per-pixel reliability weight (always 1 for color_fill; plane_fit zeroes it inside
instances whose fit didn't pass PLAN.md's reliability checks, so the loss ignores those pixels
instead of training against a fabricated label). Masks are used only here, offline; the student
never sees them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mirrordepth import planefit
from mirrordepth.config import REPO_ROOT, Config, seed_everything
from mirrordepth.models import infer_disparity, load_processor, load_teacher

logger = logging.getLogger("mirrordepth")

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CHECKS_DIR = REPO_ROOT / "runs" / "_checks"
COMPARE_SAMPLE_IDS = ["739", "664", "1269", "660"]  # fixed figure samples; 660 is a case where
# the plane fit actually comes back reliable, so the comparison figure shows both outcomes, not
# only large mirrors where the ring fit struggles (see Phase 8 STOP discussion).


def _pseudolabel_config_hash(cfg: Config) -> str:
    """Scoped to just what affects the pseudo-label, so unrelated config edits (e.g. LR)
    don't force regeneration."""
    blob = json.dumps({
        "seed": cfg.seed,
        "model_base": cfg.model.base,
        "pseudolabel": vars(cfg.pseudolabel),
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _fill(rgb: np.ndarray, mask: np.ndarray, color: np.ndarray) -> np.ndarray:
    filled = rgb.copy()
    filled[mask > 0] = color
    return filled


def _color_fill_label(teacher, processor, device: str, rgb: np.ndarray, mask: np.ndarray,
                       cfg: Config, sample_seed: int) -> np.ndarray:
    rng = np.random.RandomState(sample_seed)
    preds = []
    for _ in range(cfg.pseudolabel.num_random_fills):
        color = rng.randint(0, 256, size=3, dtype=np.uint8)
        filled = _fill(rgb, mask, color)
        preds.append(infer_disparity(teacher, processor, Image.fromarray(filled), device).numpy())
    if cfg.pseudolabel.include_gray_fill:
        filled = _fill(rgb, mask, np.array([128, 128, 128], dtype=np.uint8))
        preds.append(infer_disparity(teacher, processor, Image.fromarray(filled), device).numpy())
    return np.median(np.stack(preds, axis=0), axis=0).astype(np.float32)


def _load_instance_ids(base: Path, sid: str) -> np.ndarray | None:
    path = base / "instance" / f"{sid}.png"
    if not path.exists():
        return None
    return np.array(Image.open(path))


def run(cfg: Config, force: bool = False) -> None:
    seed_everything(cfg.seed, logger)
    config_hash = _pseudolabel_config_hash(cfg)
    base = PROCESSED_DIR / "mirror3d_nyu" / "train"
    out_dir = base / "pseudolabel"
    stamp_path = out_dir / f"DONE_{config_hash}.json"

    with open(base / "index.csv") as f:
        rows = list(csv.DictReader(f))

    if not force and stamp_path.exists():
        logger.info("pseudo-labels already generated for config hash %s, skipping", config_hash)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(cfg.model.base)
    teacher = load_teacher(cfg.model.base, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    method = cfg.pseudolabel.method

    stats_rows = []
    n_instances, n_reliable = 0, 0
    for row in rows:
        sid = row["sample_id"]
        rgb = np.array(Image.open(base / "rgb" / f"{sid}.png").convert("RGB"))
        mask = np.array(Image.open(base / "mask" / f"{sid}.png")) > 0
        sample_seed = cfg.seed + int(sid)

        teacher_orig_disp = infer_disparity(teacher, processor, Image.fromarray(rgb), device).numpy().astype(np.float32)

        if method == "plane_fit":
            instance_ids = _load_instance_ids(base, sid)
            virtual_disp, reliability, stats = planefit.make_plane_fit_label(
                teacher_orig_disp, mask, instance_ids, cfg.pseudolabel, sample_seed)
            for s in stats:
                stats_rows.append({"sample_id": sid, **s})
                n_instances += 1
                n_reliable += int(s["reliable"])
        elif method == "color_fill":
            virtual_disp = _color_fill_label(teacher, processor, device, rgb, mask, cfg, sample_seed)
            reliability = np.ones_like(mask, dtype=np.float32)
        else:
            raise ValueError(f"unknown pseudolabel.method: {method}")

        np.savez_compressed(out_dir / f"{sid}_{config_hash}.npz",
                             virtual_disp=virtual_disp, teacher_orig_disp=teacher_orig_disp,
                             reliability_weight=reliability)

    if stats_rows:
        with open(out_dir / f"stats_{config_hash}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stats_rows)
        logger.info("plane_fit: %d/%d mirror instances reliable (%.1f%%)",
                     n_reliable, n_instances, 100 * n_reliable / max(1, n_instances))

    stamp_path.write_text(json.dumps({"config_hash": config_hash, "n_images": len(rows),
                                       "method": method}, indent=2))
    logger.info("pseudo-labels (%s) written for %d train images (hash %s)", method, len(rows), config_hash)

    _save_compare_data(teacher, processor, device, cfg, rows)


def _save_compare_data(teacher, processor, device: str, cfg: Config, rows: list[dict]) -> None:
    """For the Phase 8 pseudolabels.png figure: regardless of which method is active in `cfg`,
    compute BOTH color_fill and plane_fit labels (plus the ring used by plane_fit) for a small
    fixed set of example images, and cache the result so plots.py can build the figure by
    reading saved files only (no live model), like every other figure."""
    by_id = {r["sample_id"]: r for r in rows}
    sample_ids = list(COMPARE_SAMPLE_IDS)
    for r in sorted(rows, key=lambda r: float(r["mirror_pixel_fraction"]), reverse=True):
        if len(sample_ids) >= 5:
            break
        if r["sample_id"] not in sample_ids:
            sample_ids.append(r["sample_id"])
    sample_ids = [sid for sid in sample_ids if sid in by_id][:5]

    base = PROCESSED_DIR / "mirror3d_nyu" / "train"
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = CHECKS_DIR / "pseudolabel_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*"):
        stale.unlink()  # this run's sample_ids may differ from a previous run's; never mix caches

    for sid in sample_ids:
        rgb = np.array(Image.open(base / "rgb" / f"{sid}.png").convert("RGB"))
        mask = np.array(Image.open(base / "mask" / f"{sid}.png")) > 0
        instance_ids = _load_instance_ids(base, sid)
        sample_seed = cfg.seed + int(sid)

        teacher_orig_disp = infer_disparity(teacher, processor, Image.fromarray(rgb), device).numpy().astype(np.float32)
        color_fill_disp = _color_fill_label(teacher, processor, device, rgb, mask, cfg, sample_seed)
        plane_fit_disp, reliability, stats = planefit.make_plane_fit_label(
            teacher_orig_disp, mask, instance_ids, cfg.pseudolabel, sample_seed)

        instances = planefit.instance_masks(mask, instance_ids, cfg.pseudolabel.min_instance_area_frac)
        ring_union = np.zeros_like(mask)
        for inst_mask in instances:
            other = mask & ~inst_mask
            ring_union |= planefit._ring_for_instance(inst_mask, other, cfg.pseudolabel.ring_r_in,
                                                       cfg.pseudolabel.ring_r_out)

        np.savez_compressed(out_dir / f"{sid}.npz", teacher_orig_disp=teacher_orig_disp,
                            color_fill_disp=color_fill_disp, plane_fit_disp=plane_fit_disp,
                            reliability=reliability, ring=ring_union)
        (out_dir / f"{sid}_stats.json").write_text(json.dumps(stats, indent=2))

    logger.info("pseudo-label comparison data (color_fill vs plane_fit) saved for %s", sample_ids)
