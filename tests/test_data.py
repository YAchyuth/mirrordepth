"""Phase 1 data sanity checks: shapes, value ranges, rgb/depth/mask alignment, on 4 images.
CPU-friendly -- no model inference. Run `python -m mirrordepth data` first.
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = REPO_ROOT / "data" / "processed" / "mirror3d_nyu"
BOOSTER_PROCESSED = REPO_ROOT / "data" / "processed" / "booster"


def _four_samples(processed_dir=PROCESSED):
    samples = []
    for split in ("train", "val", "test"):
        index_path = processed_dir / split / "index.csv"
        if not index_path.exists():
            continue
        with open(index_path) as f:
            for row in csv.DictReader(f):
                samples.append((split, row["sample_id"]))
                if len(samples) == 4:
                    return samples
    return samples


def test_mirror3d_nyu_samples():
    samples = _four_samples()
    assert len(samples) == 4, "expected 4 processed mirror3d_nyu samples; run `python -m mirrordepth data` first"

    for split, sid in samples:
        rgb = np.array(Image.open(PROCESSED / split / "rgb" / f"{sid}.png"))
        mask = np.array(Image.open(PROCESSED / split / "mask" / f"{sid}.png"))
        depth = np.load(PROCESSED / split / "depth" / f"{sid}.npz")["depth"]

        assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
        assert mask.shape == rgb.shape[:2], "mask does not line up with rgb"
        assert depth.shape == rgb.shape[:2], "depth does not line up with rgb"
        assert depth.dtype == np.float32
        assert set(np.unique(mask).tolist()) <= {0, 255}
        assert (depth >= 0).all(), "0 = invalid; no negative depth"
        assert (depth[depth > 0] < 20.0).all(), "indoor NYUv2 scenes are never this far"


def test_booster_samples():
    samples = _four_samples(BOOSTER_PROCESSED)
    if not samples:
        import pytest
        pytest.skip("booster not processed yet; run `python -m mirrordepth data`")

    for split, sid in samples:
        rgb = np.array(Image.open(BOOSTER_PROCESSED / split / "rgb" / f"{sid}.png"))
        mask = np.array(Image.open(BOOSTER_PROCESSED / split / "mask" / f"{sid}.png"))
        depth = np.load(BOOSTER_PROCESSED / split / "depth" / f"{sid}.npz")["depth"]

        assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
        assert mask.shape == rgb.shape[:2], "mask does not line up with rgb"
        assert depth.shape == rgb.shape[:2], "depth does not line up with rgb"
        assert max(rgb.shape[:2]) <= 1024, "booster images must be downsampled to longest side 1024"
        assert set(np.unique(mask).tolist()) <= {0, 255}
        assert (depth >= 0).all(), "0 = invalid; no negative depth"
        assert (depth[depth > 0] < 30.0).all(), "indoor Booster scenes are never this far"


def test_overlay_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = _four_samples()
    out_dir = REPO_ROOT / "runs" / "_checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 4.5))
    for ax, (split, sid) in zip(axes, samples):
        rgb = np.array(Image.open(PROCESSED / split / "rgb" / f"{sid}.png"))
        mask = np.array(Image.open(PROCESSED / split / "mask" / f"{sid}.png"))
        ax.imshow(rgb)
        ax.contour(mask, levels=[127], colors="white", linewidths=1.5)
        ax.set_title(f"{split}/{sid}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    out_path = out_dir / "mirror3d_nyu_overlay.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    assert out_path.exists()


def test_booster_overlay_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = _four_samples(BOOSTER_PROCESSED)
    if not samples:
        import pytest
        pytest.skip("booster not processed yet; run `python -m mirrordepth data`")

    out_dir = REPO_ROOT / "runs" / "_checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 4.5))
    if len(samples) == 1:
        axes = [axes]
    for ax, (split, sid) in zip(axes, samples):
        rgb = np.array(Image.open(BOOSTER_PROCESSED / split / "rgb" / f"{sid}.png"))
        mask = np.array(Image.open(BOOSTER_PROCESSED / split / "mask" / f"{sid}.png"))
        ax.imshow(rgb)
        ax.contour(mask, levels=[127], colors="white", linewidths=1.5)
        ax.set_title(sid, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    out_path = out_dir / "booster_overlay.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    assert out_path.exists()
