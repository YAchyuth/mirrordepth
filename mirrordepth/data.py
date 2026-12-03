"""Phase 1: build data/processed/<dataset>/<split>/{rgb,depth,mask}/ + index.csv.

Mirror3D (NYUv2 subset): https://3dlg-hcvc.github.io/mirror3d/ (Tan et al., CVPR 2021).
Depth/mask formats and the delta-depth correction below mirror the reference
implementation (mirror3d/utils/export_mat_image.py, mirror3d/dataset/gen_refinedD_from_delta.py
at github.com/3dlg-hcvc/mirror3d), reimplemented here directly instead of vendoring that repo.

Mirror3D's official nyu.csv defines only train/test (70 / 55 images, 125 total) -- there is
no official val split. A val subset is carved deterministically out of train (see _split_train_val).
"""
from __future__ import annotations

import csv
import logging
import urllib.request
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from mirrordepth.config import REPO_ROOT, Config
from mirrordepth.utils import is_stamped, write_stamp

logger = logging.getLogger("mirrordepth")

MIRROR3D_NYU_ZIP_URL = "http://aspis.cmpt.sfu.ca/projects/mirrors/mirror3d_zip_release/nyu.zip"
MIRROR3D_NYU_CSV_URL = "https://raw.githubusercontent.com/3dlg-hcvc/mirror3d/main/docs/metadata/nyu.csv"
NYU_DEPTH_V2_MAT_URL = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Center crop shared by the Mirror3D annotations and export_mat_image.py.
NYU_ORI_W, NYU_ORI_H = 640, 480
NYU_NEW_W, NYU_NEW_H = 608, 456
NYU_W_BORDER = (NYU_ORI_W - NYU_NEW_W) // 2
NYU_H_BORDER = (NYU_ORI_H - NYU_NEW_H) // 2
NYU_VAL_FRACTION = 0.2

# Official NYU Depth V2 toolbox calibration (camera_params.m), for the original 640x480 frame;
# shifted for our center crop (focal length is unaffected by cropping, only the principal point).
NYU_FX, NYU_FY = 518.8579, 519.4696
NYU_CX, NYU_CY = 325.5824 - NYU_W_BORDER, 253.7362 - NYU_H_BORDER

INDEX_FIELDNAMES = ["sample_id", "mirror_pixel_fraction", "invalid_depth_in_mirror_fraction",
                    "mirror_visibility", "fx", "fy", "cx", "cy"]


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s -> %s", url, dest)
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def _center_crop(arr: np.ndarray) -> np.ndarray:
    return arr[NYU_H_BORDER:NYU_H_BORDER + NYU_NEW_H, NYU_W_BORDER:NYU_W_BORDER + NYU_NEW_W]


def _prepare_mirror3d_nyu_raw() -> tuple[Path, Path, Path]:
    nyu_dir = RAW_DIR / "mirror3d_nyu"
    zip_path = nyu_dir / "nyu.zip"
    _download(MIRROR3D_NYU_ZIP_URL, zip_path)
    unzip_dir = nyu_dir / "unzipped"
    if not (unzip_dir / "nyu").exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(unzip_dir)

    csv_path = nyu_dir / "nyu.csv"
    _download(MIRROR3D_NYU_CSV_URL, csv_path)

    mat_path = RAW_DIR / "nyu_depth_v2" / "nyu_depth_v2_labeled.mat"
    _download(NYU_DEPTH_V2_MAT_URL, mat_path)

    return unzip_dir / "nyu", csv_path, mat_path


def _read_nyu_split_csv(csv_path: Path) -> dict[str, dict]:
    """One row per unique sample_id: split + first-seen mirror_visibility (images are
    1-3 mirror instances each, but delta_depth/mirror_instance_mask files are per-image)."""
    images: dict[str, dict] = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"]
            images.setdefault(sid, {"split": row["split"], "mirror_visibility": row["mirror_visibility"]})
    return images


def _split_train_val(images: dict[str, dict], seed: int) -> dict[str, str]:
    """Carve a deterministic val subset out of Mirror3D's official train split (there is no
    official val). Stratified by mirror_visibility bucket where group size allows it."""
    rng = np.random.RandomState(seed)
    by_bucket: dict[str, list[str]] = {}
    for sid, info in images.items():
        if info["split"] != "train":
            continue
        by_bucket.setdefault(info["mirror_visibility"], []).append(sid)

    assignment: dict[str, str] = {sid: info["split"] for sid, info in images.items() if info["split"] != "train"}
    for bucket_ids in by_bucket.values():
        bucket_ids = sorted(bucket_ids)  # deterministic order before shuffling
        rng.shuffle(bucket_ids)
        n_val = max(1, round(len(bucket_ids) * NYU_VAL_FRACTION)) if len(bucket_ids) > 1 else 0
        for sid in bucket_ids[:n_val]:
            assignment[sid] = "val"
        for sid in bucket_ids[n_val:]:
            assignment[sid] = "train"
    return assignment


def _extract_nyu_rgb_depth(h5_file: h5py.File, sample_id: int) -> tuple[np.ndarray, np.ndarray]:
    """1-indexed, matching Mirror3D's sample_id. Returns (rgb uint8 HxWx3, raw_depth_mm uint16 HxW)."""
    img = np.array(h5_file["images"][sample_id - 1])  # (3, W, H)
    img = np.uint8(img).transpose((2, 1, 0))  # -> (H, W, 3)
    depth = np.array(h5_file["depths"][sample_id - 1])  # (W, H), metres
    depth_mm = np.uint16(depth * 1000).transpose((1, 0))  # -> (H, W), mm
    return _center_crop(img), _center_crop(depth_mm)


def _refined_depth_m(raw_mm: np.ndarray, delta_mm: np.ndarray, instance_mask: np.ndarray) -> np.ndarray:
    """Mirror pixels get raw_sensorD + delta_depth (meters), matching gen_refinedD_from_delta.py's
    formula; non-mirror pixels keep raw depth unchanged.

    delta_depth is stored as uint16 but is really signed int16 (a mirror's reflection reads
    *deeper* than the true flat surface, so real corrections are negative, encoded via two's
    complement). A handful of boundary pixels overshoot past zero once decoded signed -- those
    are invalid, not "very far", so they're mapped to 0 (this project's invalid-depth marker)
    rather than left to wrap into near-65535 garbage.
    """
    delta_signed = delta_mm.astype(np.int32)
    delta_signed = np.where(delta_signed >= 32768, delta_signed - 65536, delta_signed)
    refined_mm = np.where(instance_mask > 0, raw_mm.astype(np.int32) + delta_signed, raw_mm.astype(np.int32))
    refined_mm = np.where((refined_mm < 100) | (refined_mm > 20000), 0, refined_mm)
    return refined_mm.astype(np.float32) / 1000.0


def _write_sample(out_dir: Path, name: str, rgb: np.ndarray, depth_m: np.ndarray, mask: np.ndarray,
                   instance: np.ndarray | None = None) -> None:
    (out_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (out_dir / "depth").mkdir(parents=True, exist_ok=True)
    (out_dir / "mask").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / "rgb" / f"{name}.png")
    np.savez_compressed(out_dir / "depth" / f"{name}.npz", depth=depth_m.astype(np.float32))
    Image.fromarray(mask).save(out_dir / "mask" / f"{name}.png")
    if instance is not None:
        (out_dir / "instance").mkdir(parents=True, exist_ok=True)
        Image.fromarray(instance).save(out_dir / "instance" / f"{name}.png")


def _process_mirror3d_nyu(cfg: Config, force: bool) -> dict:
    out_root = PROCESSED_DIR / "mirror3d_nyu"
    if not force and is_stamped(out_root, cfg.hash()):
        logger.info("mirror3d_nyu already processed, skipping (use --force data to rerun)")
        return _read_index_stats(out_root)

    nyu_raw_dir, csv_path, mat_path = _prepare_mirror3d_nyu_raw()
    images = _read_nyu_split_csv(csv_path)
    split_assignment = _split_train_val(images, cfg.seed)

    rows_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    with h5py.File(mat_path, "r") as h5_file:
        for sid_str in sorted(images, key=int):
            sample_id = int(sid_str)
            split = split_assignment[sid_str]

            rgb, raw_depth_mm = _extract_nyu_rgb_depth(h5_file, sample_id)
            delta_path = nyu_raw_dir / "delta_depth_precise" / f"{sid_str}.png"
            mask_path = nyu_raw_dir / "mirror_instance_mask_precise" / f"{sid_str}.png"
            delta_mm = np.array(Image.open(delta_path))
            instance_mask = np.array(Image.open(mask_path))

            depth_m = _refined_depth_m(raw_depth_mm, delta_mm, instance_mask)
            mask_255 = (instance_mask > 0).astype(np.uint8) * 255

            # Phase 8: per-instance plane-fit labels need Mirror3D's own instance IDs (several
            # mirrors in one image get separate IDs here), not just the binary mask.
            _write_sample(out_root / split, sid_str, rgb, depth_m, mask_255,
                           instance=instance_mask.astype(np.uint16))

            mirror_px = mask_255 > 0
            mirror_frac = float(mirror_px.mean())
            invalid_in_mirror_frac = float((depth_m[mirror_px] == 0).mean()) if mirror_px.any() else 0.0
            rows_by_split[split].append({
                "sample_id": sid_str,
                "mirror_pixel_fraction": f"{mirror_frac:.6f}",
                "invalid_depth_in_mirror_fraction": f"{invalid_in_mirror_frac:.6f}",
                "mirror_visibility": images[sid_str]["mirror_visibility"],
                "fx": f"{NYU_FX:.4f}", "fy": f"{NYU_FY:.4f}", "cx": f"{NYU_CX:.4f}", "cy": f"{NYU_CY:.4f}",
            })

    stats = {}
    for split, rows in rows_by_split.items():
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        with open(split_dir / "index.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        fracs = [float(r["mirror_pixel_fraction"]) for r in rows]
        invalid_fracs = [float(r["invalid_depth_in_mirror_fraction"]) for r in rows]
        stats[split] = {
            "n_images": len(rows),
            "mean_mirror_pixel_fraction": sum(fracs) / len(fracs) if fracs else 0.0,
            "mean_invalid_depth_in_mirror_fraction": sum(invalid_fracs) / len(invalid_fracs) if invalid_fracs else 0.0,
        }

    write_stamp(out_root, cfg.hash(), extra={"stats": stats})
    return stats


BOOSTER_GT_ZIP_URL = "https://amsacta.unibo.it/id/eprint/6876/1/booster_gt.zip"
# Booster's mask_cat class legend isn't in its README; confirmed from the paper itself
# (Zama Ramirez et al., "Booster", TPAMI 2024, arXiv:2301.08245, Sec. III-I "Segmentation
# masks"): class 3 = "surfaces almost allowing regular reflection and/or transmission, as
# seen with mirrors and transparent glass" -- the plan's "mirror/specular" pixel set.
BOOSTER_MIRROR_CLASS = 3
BOOSTER_NEEDED_SUFFIXES = ("disp_00.npy", "mask_00.png", "mask_cat.png", "calib_00-02.xml")


def _prepare_booster_raw() -> Path:
    zip_path = RAW_DIR / "booster" / "booster_gt.zip"
    _download(BOOSTER_GT_ZIP_URL, zip_path)
    unzip_dir = RAW_DIR / "booster" / "unzipped"
    if not unzip_dir.exists():
        _selective_extract_booster(zip_path, unzip_dir)
    return unzip_dir


def _selective_extract_booster(zip_path: Path, unzip_dir: Path) -> None:
    """booster_gt.zip is ~19GB total (train+test, balanced+unbalanced, both cameras); we only
    need train/balanced (test's GT is withheld; unbalanced duplicates the same scenes at a
    different baseline). Extracting just those members keeps this well under the repo's
    disk budget."""
    with zipfile.ZipFile(zip_path) as zf:
        all_names = zf.namelist()
        members = [
            n for n in all_names
            if n.startswith("train/balanced/")
            and ("/camera_00/" in n or n.endswith(BOOSTER_NEEDED_SUFFIXES))
        ]
        logger.info("extracting %d of %d entries from booster_gt.zip", len(members), len(all_names))
        zf.extractall(unzip_dir, members=members)


def _find_booster_scenes(unzip_dir: Path) -> list[Path]:
    return sorted(p.parent for p in unzip_dir.rglob("disp_00.npy"))


def _parse_calib(calib_path: Path) -> dict:
    """calib_00-02.xml is OpenCV FileStorage format (standard stereo-rectification output):
    proj_matL's data is the row-major 3x4 [[fx,0,cx,0],[0,fy,cy,0],[0,0,1,0]]; baselineLR is
    already in mm -- verified against an extracted sample, not guessed."""
    import xml.etree.ElementTree as ET

    root = ET.parse(calib_path).getroot()
    proj_mat_data = root.findtext("proj_matL/data")
    if proj_mat_data is None:
        raise ValueError(f"no <proj_matL><data> in {calib_path}")
    vals = [float(v) for v in proj_mat_data.split()]
    return {
        "fx": vals[0], "cx": vals[2],
        "fy": vals[5], "cy": vals[6],
        "baseline_mm": float(root.findtext("baselineLR")),
    }


def _longest_side_scale(h: int, w: int, max_side: int) -> float:
    return min(1.0, max_side / max(h, w))


def _downsample_longest_side(arr: np.ndarray, max_side: int, is_mask: bool) -> np.ndarray:
    h, w = arr.shape[:2]
    scale = _longest_side_scale(h, w, max_side)
    if scale >= 1.0:
        return arr
    new_w, new_h = round(w * scale), round(h * scale)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(arr, (new_w, new_h), interpolation=interp)


def _process_booster(cfg: Config, force: bool) -> dict:
    out_root = PROCESSED_DIR / "booster"
    if not force and is_stamped(out_root, cfg.hash()):
        logger.info("booster already processed, skipping (use --force data to rerun)")
        return _read_index_stats(out_root)

    unzip_dir = _prepare_booster_raw()
    scenes = _find_booster_scenes(unzip_dir)
    max_side = cfg.data.booster_max_side

    rows = []
    for scene_dir in scenes:
        scene_name = scene_dir.name
        cam_dir = scene_dir / "camera_00"
        im_path = sorted(cam_dir.glob("im*.png"))[0]

        rgb = np.array(Image.open(im_path).convert("RGB"))
        disp = np.load(scene_dir / "disp_00.npy").astype(np.float32)
        occ_valid = np.array(Image.open(scene_dir / "mask_00.png")) > 0
        mask_cat = np.array(Image.open(scene_dir / "mask_cat.png"))

        calib = _parse_calib(scene_dir / "calib_00-02.xml")
        valid = occ_valid & (disp > 0)
        depth_mm = np.zeros_like(disp, dtype=np.float32)
        depth_mm[valid] = (calib["fx"] * calib["baseline_mm"]) / disp[valid]
        depth_m = depth_mm / 1000.0
        depth_m[~valid] = 0.0

        mirror_mask_255 = (mask_cat == BOOSTER_MIRROR_CLASS).astype(np.uint8) * 255

        scale = _longest_side_scale(*rgb.shape[:2], max_side)
        rgb_small = _downsample_longest_side(rgb, max_side, is_mask=False)
        depth_small = _downsample_longest_side(depth_m, max_side, is_mask=True)
        mask_small = _downsample_longest_side(mirror_mask_255, max_side, is_mask=True)

        name = scene_name
        _write_sample(out_root / "test", name, rgb_small, depth_small, mask_small)

        mirror_px = mask_small > 0
        mirror_frac = float(mirror_px.mean())
        invalid_in_mirror_frac = float((depth_small[mirror_px] == 0).mean()) if mirror_px.any() else 0.0
        rows.append({
            "sample_id": name,
            "mirror_pixel_fraction": f"{mirror_frac:.6f}",
            "invalid_depth_in_mirror_fraction": f"{invalid_in_mirror_frac:.6f}",
            "mirror_visibility": "",
            "fx": f"{calib['fx'] * scale:.4f}", "fy": f"{calib['fy'] * scale:.4f}",
            "cx": f"{calib['cx'] * scale:.4f}", "cy": f"{calib['cy'] * scale:.4f}",
        })

    split_dir = out_root / "test"
    split_dir.mkdir(parents=True, exist_ok=True)
    with open(split_dir / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    fracs = [float(r["mirror_pixel_fraction"]) for r in rows]
    invalid_fracs = [float(r["invalid_depth_in_mirror_fraction"]) for r in rows]
    stats = {"test": {
        "n_images": len(rows),
        "mean_mirror_pixel_fraction": sum(fracs) / len(fracs) if fracs else 0.0,
        "mean_invalid_depth_in_mirror_fraction": sum(invalid_fracs) / len(invalid_fracs) if invalid_fracs else 0.0,
    }}
    write_stamp(out_root, cfg.hash(), extra={"stats": stats})
    return stats


def _read_index_stats(out_root: Path) -> dict:
    stats = {}
    for split in ("train", "val", "test"):
        index_path = out_root / split / "index.csv"
        if not index_path.exists():
            continue
        with open(index_path) as f:
            rows = list(csv.DictReader(f))
        fracs = [float(r["mirror_pixel_fraction"]) for r in rows]
        invalid_fracs = [float(r["invalid_depth_in_mirror_fraction"]) for r in rows]
        stats[split] = {
            "n_images": len(rows),
            "mean_mirror_pixel_fraction": sum(fracs) / len(fracs) if fracs else 0.0,
            "mean_invalid_depth_in_mirror_fraction": sum(invalid_fracs) / len(invalid_fracs) if invalid_fracs else 0.0,
        }
    return stats


def run(cfg: Config, force: bool = False) -> None:
    stats = {}
    if "mirror3d_nyu" in cfg.data.datasets:
        stats["mirror3d_nyu"] = _process_mirror3d_nyu(cfg, force)
    if getattr(cfg.data, "test_dataset", None) == "booster":
        stats["booster"] = _process_booster(cfg, force)
    for dataset, split_stats in stats.items():
        for split, s in split_stats.items():
            logger.info("%s/%s: %d images, mean mirror pixel fraction %.4f, mean invalid-in-mirror fraction %.4f",
                        dataset, split, s["n_images"], s["mean_mirror_pixel_fraction"],
                        s["mean_invalid_depth_in_mirror_fraction"])
