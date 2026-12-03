"""Phase 3: Depth4ToM-style pseudo-labels. For each training image, fill the mirror with
N random uniform colors + one mid-gray, run the frozen teacher on each, and take the
per-pixel median -- a "virtual" disparity where the mirror looks like an opaque flat surface.
Masks are used only here, offline; the student never sees them.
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

from mirrordepth.config import REPO_ROOT, Config, seed_everything
from mirrordepth.models import infer_disparity, load_processor, load_teacher

logger = logging.getLogger("mirrordepth")

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def _pseudolabel_config_hash(cfg: Config) -> str:
    """Scoped to just what affects the pseudo-label, so unrelated config edits (e.g. LR)
    don't force regeneration."""
    blob = json.dumps({
        "seed": cfg.seed,
        "model_base": cfg.model.base,
        "num_random_fills": cfg.pseudolabel.num_random_fills,
        "include_gray_fill": cfg.pseudolabel.include_gray_fill,
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _fill(rgb: np.ndarray, mask: np.ndarray, color: np.ndarray) -> np.ndarray:
    filled = rgb.copy()
    filled[mask > 0] = color
    return filled


def _make_pseudo_label(teacher, processor, device: str, rgb: np.ndarray, mask: np.ndarray,
                        cfg: Config, sample_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(sample_seed)
    preds = []
    for _ in range(cfg.pseudolabel.num_random_fills):
        color = rng.randint(0, 256, size=3, dtype=np.uint8)
        filled = _fill(rgb, mask, color)
        preds.append(infer_disparity(teacher, processor, Image.fromarray(filled), device).numpy())
    if cfg.pseudolabel.include_gray_fill:
        filled = _fill(rgb, mask, np.array([128, 128, 128], dtype=np.uint8))
        preds.append(infer_disparity(teacher, processor, Image.fromarray(filled), device).numpy())

    virtual_disp = np.median(np.stack(preds, axis=0), axis=0).astype(np.float32)
    # Also cache the teacher's prediction on the *original* image here: the distillation loss
    # (PLAN.md 5.4) needs it every epoch, and it's free to compute alongside the filled copies.
    teacher_orig_disp = infer_disparity(teacher, processor, Image.fromarray(rgb), device).numpy().astype(np.float32)
    return virtual_disp, teacher_orig_disp


def run(cfg: Config, force: bool = False) -> None:
    seed_everything(cfg.seed, logger)
    config_hash = _pseudolabel_config_hash(cfg)
    out_dir = PROCESSED_DIR / "mirror3d_nyu" / "train" / "pseudolabel"
    stamp_path = out_dir / f"DONE_{config_hash}.json"

    index_path = PROCESSED_DIR / "mirror3d_nyu" / "train" / "index.csv"
    with open(index_path) as f:
        rows = list(csv.DictReader(f))

    if not force and stamp_path.exists():
        logger.info("pseudo-labels already generated for config hash %s, skipping", config_hash)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = load_processor(cfg.model.base)
    teacher = load_teacher(cfg.model.base, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = []
    for row in rows:
        sid = row["sample_id"]
        rgb = np.array(Image.open(PROCESSED_DIR / "mirror3d_nyu" / "train" / "rgb" / f"{sid}.png").convert("RGB"))
        mask = np.array(Image.open(PROCESSED_DIR / "mirror3d_nyu" / "train" / "mask" / f"{sid}.png")) > 0

        virtual_disp, teacher_orig_disp = _make_pseudo_label(
            teacher, processor, device, rgb, mask, cfg, sample_seed=cfg.seed + int(sid))

        np.savez_compressed(out_dir / f"{sid}_{config_hash}.npz",
                             virtual_disp=virtual_disp, teacher_orig_disp=teacher_orig_disp)
        if len(examples) < 4:
            examples.append((sid, rgb, mask, teacher_orig_disp, virtual_disp))

    stamp_path.write_text(json.dumps({"config_hash": config_hash, "n_images": len(rows)}, indent=2))
    logger.info("pseudo-labels written for %d train images (hash %s)", len(rows), config_hash)
    _save_example_figure(examples)


def _save_example_figure(examples: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = REPO_ROOT / "runs" / "_checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)))
    if len(examples) == 1:
        axes = axes[None, :]
    for i, (sid, rgb, mask, teacher_orig_disp, virtual_disp) in enumerate(examples):
        axes[i, 0].imshow(rgb)
        axes[i, 0].contour(mask, levels=[0.5], colors="white", linewidths=1.2)
        axes[i, 0].set_title(f"{sid}: rgb", fontsize=9)
        axes[i, 1].imshow(teacher_orig_disp, cmap="Spectral_r")
        axes[i, 1].set_title("teacher on original", fontsize=9)
        axes[i, 2].imshow(virtual_disp, cmap="Spectral_r")
        axes[i, 2].set_title("virtual (median of fills)", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "pseudolabel_examples.png", dpi=150)
    plt.close(fig)
