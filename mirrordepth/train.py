"""Phase 4: the training loop (PLAN.md 5.3-5.6). One `run()` drives every experiment
(E1-E4, ablations) via cfg.train.signal and cfg.model.aux_mask_head."""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from mirrordepth import losses
from mirrordepth.config import REPO_ROOT, Config, seed_everything
from mirrordepth.models import MaskHead, attach_mask_head_hook, load_student, load_teacher, trainable_param_count
from mirrordepth.pseudolabel import _pseudolabel_config_hash
from mirrordepth.utils import run_dir

logger = logging.getLogger("mirrordepth")

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


class MirrorDepthDataset(Dataset):
    """signal: 'pseudo' (E1), 'gt' (E2), or 'both' (E3/E4). train split only ever needs
    pseudo-labels (val/test always have real Mirror3D ground truth)."""

    def __init__(self, split: str, cfg: Config, signal: str, augment: bool):
        self.cfg = cfg
        self.signal = signal
        self.augment = augment
        self.base = PROCESSED_DIR / "mirror3d_nyu" / split
        with open(self.base / "index.csv") as f:
            self.rows = list(csv.DictReader(f))
        self.pl_hash = _pseudolabel_config_hash(cfg) if (split == "train" and signal in ("pseudo", "both")) else None
        self.input_size = cfg.train.input_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        sid = row["sample_id"]
        rgb = np.array(Image.open(self.base / "rgb" / f"{sid}.png").convert("RGB"))
        mask = (np.array(Image.open(self.base / "mask" / f"{sid}.png")) > 0)
        gt_depth = np.load(self.base / "depth" / f"{sid}.npz")["depth"].astype(np.float32)
        gt_valid = gt_depth > 0
        gt_disp = np.zeros_like(gt_depth)
        gt_disp[gt_valid] = 1.0 / gt_depth[gt_valid]

        if self.pl_hash is not None:
            pl = np.load(self.base / "pseudolabel" / f"{sid}_{self.pl_hash}.npz")
            virtual_disp = pl["virtual_disp"]
            teacher_orig_disp = pl["teacher_orig_disp"]
        else:
            virtual_disp = np.zeros_like(gt_disp)
            teacher_orig_disp = np.zeros_like(gt_disp)

        sample = self._resize_and_crop(rgb, mask, gt_disp, gt_valid, virtual_disp, teacher_orig_disp)
        if self.augment:
            sample = self._augment(sample)
        return {
            "rgb": torch.from_numpy(sample["rgb"]).permute(2, 0, 1).float() / 255.0,
            "mask": torch.from_numpy(sample["mask"]).float(),
            "gt_disp": torch.from_numpy(sample["gt_disp"]).float(),
            "gt_valid": torch.from_numpy(sample["gt_valid"]).bool(),
            "virtual_disp": torch.from_numpy(sample["virtual_disp"]).float(),
            "teacher_orig_disp": torch.from_numpy(sample["teacher_orig_disp"]).float(),
            "sample_id": sid,
        }

    def _resize_and_crop(self, rgb, mask, gt_disp, gt_valid, virtual_disp, teacher_orig_disp):
        h, w = rgb.shape[:2]
        size = self.input_size
        scale = size / min(h, w)
        new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))

        def resize(arr, interp):
            return cv2_resize(arr, new_w, new_h, interp)

        rgb_r = resize(rgb, "area")
        mask_r = resize(mask.astype(np.uint8), "nearest") > 0
        gt_disp_r = resize(gt_disp, "nearest")
        gt_valid_r = resize(gt_valid.astype(np.uint8), "nearest") > 0
        virtual_disp_r = resize(virtual_disp, "nearest")
        teacher_orig_disp_r = resize(teacher_orig_disp, "nearest")

        if self.augment:
            top = np.random.randint(0, new_h - size + 1)
            left = np.random.randint(0, new_w - size + 1)
        else:
            top, left = (new_h - size) // 2, (new_w - size) // 2

        def crop(arr):
            return arr[top:top + size, left:left + size]

        return {
            "rgb": crop(rgb_r), "mask": crop(mask_r), "gt_disp": crop(gt_disp_r),
            "gt_valid": crop(gt_valid_r), "virtual_disp": crop(virtual_disp_r),
            "teacher_orig_disp": crop(teacher_orig_disp_r),
        }

    def _augment(self, sample):
        if np.random.rand() < 0.5:
            sample = {k: np.ascontiguousarray(v[:, ::-1]) for k, v in sample.items()}
        rgb = sample["rgb"].astype(np.float32)
        jitter = rgb * np.random.uniform(0.85, 1.15) + np.random.uniform(-10, 10)
        jitter = np.clip(jitter, 0, 255)
        mask = sample["mask"][..., None]
        sample["rgb"] = np.where(mask, rgb, jitter).astype(np.uint8)
        return sample


def cv2_resize(arr, new_w, new_h, interp):
    import cv2
    flag = cv2.INTER_AREA if interp == "area" else cv2.INTER_NEAREST
    return cv2.resize(arr, (new_w, new_h), interpolation=flag)


def _forward_student_disp(model, rgb: torch.Tensor) -> torch.Tensor:
    """rgb: (B,3,H,W) in [0,1]. Returns (B,H,W) disparity at input resolution."""
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    pixel_values = (rgb - mean) / std
    out = model(pixel_values=pixel_values)
    pred = out.predicted_depth
    if pred.shape[-2:] != rgb.shape[-2:]:
        pred = F.interpolate(pred.unsqueeze(1), size=rgb.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    return pred


def _compute_loss(cfg: Config, pred_disp, batch, device, mask_head=None, mask_head_captured=None) -> tuple[torch.Tensor, dict]:
    mask = batch["mask"].to(device)
    weight = losses.mirror_weight_map(mask, cfg.loss.w_mirror)
    terms = {}
    total = pred_disp.new_zeros(())

    use_pseudo = cfg.train.signal in ("pseudo", "both")
    use_gt = cfg.train.signal in ("gt", "both")

    if use_pseudo:
        target = batch["virtual_disp"].to(device)
        valid = torch.ones_like(mask, dtype=torch.bool)
        aligned = losses.align(pred_disp, target, valid)
        l_ssi = losses.weighted_l1(aligned, target, weight, valid)
        l_grad = losses.gradient_matching_loss(aligned, target, weight, valid)
        terms["ssi_pseudo"] = l_ssi.item()
        terms["grad_pseudo"] = l_grad.item()
        total = total + l_ssi + cfg.loss.w_grad_matching * l_grad

    if use_gt:
        target = batch["gt_disp"].to(device)
        valid = batch["gt_valid"].to(device)
        aligned = losses.align(pred_disp, target, valid)
        l_ssi = losses.weighted_l1(aligned, target, weight, valid)
        l_grad = losses.gradient_matching_loss(aligned, target, weight, valid)
        terms["ssi_gt"] = l_ssi.item()
        terms["grad_gt"] = l_grad.item()
        total = total + l_ssi + cfg.loss.w_grad_matching * l_grad

    # distillation: outside the mirror, pull back toward the teacher's prediction on the
    # original image, using whichever alignment we just computed (last `aligned` above).
    teacher_orig = batch["teacher_orig_disp"].to(device)
    non_mirror_valid = ~mask.bool()
    l_distill = losses.distillation_loss(aligned, teacher_orig, non_mirror_valid)
    terms["distill"] = l_distill.item()
    total = total + cfg.loss.w_distill * l_distill

    if mask_head is not None:
        feat = mask_head_captured["feat"]
        mask_logits = F.interpolate(mask_head(feat).unsqueeze(1), size=mask.shape[-2:],
                                     mode="bilinear", align_corners=False).squeeze(1)
        l_mask = losses.mask_head_loss(mask_logits, mask.float())
        terms["mask_head"] = l_mask.item()
        total = total + cfg.loss.w_mask_head * l_mask

    terms["total"] = total.item()
    return total, terms


@torch.no_grad()
def _validate(cfg: Config, model, val_loader, device) -> dict:
    model.eval()
    abs_rels_mirror, abs_rels_nonmirror, delta105_mirror = [], [], []
    for batch in val_loader:
        rgb = batch["rgb"].to(device)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                             enabled=(device == "cuda")):
            pred_disp = _forward_student_disp(model, rgb)
        pred_disp = pred_disp.float().cpu().numpy()
        gt_disp = batch["gt_disp"].numpy()
        gt_valid = batch["gt_valid"].numpy()
        mask = batch["mask"].numpy() > 0

        for i in range(pred_disp.shape[0]):
            valid = gt_valid[i]
            if valid.sum() == 0:
                continue
            x = pred_disp[i][valid].astype(np.float64)
            gt_d = np.zeros_like(gt_disp[i])
            gt_d[valid] = 1.0 / gt_disp[i][valid]
            A = np.stack([x, np.ones_like(x)], axis=1)
            sol, *_ = np.linalg.lstsq(A, 1.0 / gt_d[valid], rcond=None)
            a, b = sol
            aligned = a * pred_disp[i] + b
            depth_pred = np.zeros_like(aligned)
            pos = aligned > 1e-6
            depth_pred[pos] = 1.0 / aligned[pos]
            depth_pred = np.clip(depth_pred, 0, 10.0)

            m_mirror = valid & mask[i]
            m_non = valid & ~mask[i]
            if m_mirror.sum() > 0:
                p, g = depth_pred[m_mirror], gt_d[m_mirror]
                abs_rels_mirror.append(float(np.mean(np.abs(p - g) / g)))
                ratio = np.maximum(p / g, g / p)
                delta105_mirror.append(float(np.mean(ratio < 1.05)))
            if m_non.sum() > 0:
                p, g = depth_pred[m_non], gt_d[m_non]
                abs_rels_nonmirror.append(float(np.mean(np.abs(p - g) / g)))
    model.train()
    return {
        "val_mirror_absrel": float(np.mean(abs_rels_mirror)) if abs_rels_mirror else float("nan"),
        "val_mirror_delta105": float(np.mean(delta105_mirror)) if delta105_mirror else float("nan"),
        "val_nonmirror_absrel": float(np.mean(abs_rels_nonmirror)) if abs_rels_nonmirror else float("nan"),
    }


def run(cfg: Config, force: bool = False) -> None:
    seed_everything(cfg.seed, logger)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = run_dir(cfg)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.csv"

    if not force and (out_dir / "DONE.json").exists():
        import json
        stamp = json.loads((out_dir / "DONE.json").read_text())
        if stamp.get("config_hash") == cfg.hash():
            logger.info("%s already trained, skipping (use --force train to rerun)", cfg.exp_name)
            return

    train_ds = MirrorDepthDataset("train", cfg, cfg.train.signal, augment=True)
    val_ds = MirrorDepthDataset("val", cfg, cfg.train.signal, augment=False)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                               num_workers=4, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, num_workers=2)

    model = load_student(cfg, device)
    trainable, total = trainable_param_count(model)
    logger.info("%s: %.2fM / %.2fM trainable params (%.1f%%)", cfg.exp_name, trainable / 1e6,
                total / 1e6, 100 * trainable / total)

    mask_head, mask_head_captured = None, None
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if cfg.model.aux_mask_head:
        _hook_handle, mask_head_captured = attach_mask_head_hook(model)
        mask_head = MaskHead().to(device)
        trainable_params += list(mask_head.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * cfg.train.epochs
    warmup_steps = min(cfg.train.warmup_steps, total_steps // 2)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    best_val_absrel = float("inf")
    last_ckpt = ckpt_dir / "last.pt"
    if last_ckpt.exists() and not force:
        state = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if mask_head is not None and "mask_head" in state:
            mask_head.load_state_dict(state["mask_head"])
        start_epoch = state["epoch"] + 1
        best_val_absrel = state["best_val_absrel"]
        logger.info("resumed from last.pt at epoch %d", start_epoch)

    history_rows = []
    if history_path.exists() and start_epoch > 0:
        with open(history_path) as f:
            history_rows = list(csv.DictReader(f))

    for epoch in range(start_epoch, cfg.train.epochs):
        t0 = time.time()
        model.train()
        epoch_terms = {}
        for step, batch in enumerate(train_loader):
            rgb = batch["rgb"].to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                 enabled=(device == "cuda")):
                pred_disp = _forward_student_disp(model, rgb)
                loss, terms = _compute_loss(cfg, pred_disp.float(), batch, device, mask_head, mask_head_captured)
            loss.backward()
            optimizer.step()
            scheduler.step()
            for k, v in terms.items():
                epoch_terms.setdefault(k, []).append(v)

        val_metrics = _validate(cfg, model, val_loader, device)
        row = {"epoch": epoch, **{f"train_{k}": float(np.mean(v)) for k, v in epoch_terms.items()},
               **val_metrics, "lr": scheduler.get_last_lr()[0], "time_s": time.time() - t0}
        history_rows.append(row)
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        logger.info("[%s] epoch %d/%d train_loss=%.4f val_mirror_absrel=%.4f val_mirror_delta105=%.4f (%.1fs)",
                     cfg.exp_name, epoch + 1, cfg.train.epochs, row.get("train_total", float("nan")),
                     val_metrics["val_mirror_absrel"], val_metrics["val_mirror_delta105"], row["time_s"])

        ckpt_state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "epoch": epoch,
                      "best_val_absrel": best_val_absrel}
        if mask_head is not None:
            ckpt_state["mask_head"] = mask_head.state_dict()
        torch.save(ckpt_state, last_ckpt)

        if val_metrics["val_mirror_absrel"] < best_val_absrel:
            best_val_absrel = val_metrics["val_mirror_absrel"]
            model.save_pretrained(str(ckpt_dir / "best"))
            logger.info("new best (val_mirror_absrel=%.4f), saved checkpoints/best/", best_val_absrel)

    if not (ckpt_dir / "best").exists():
        # degenerate case: val_mirror_absrel was never finite (e.g. no mirror pixels in val)
        model.save_pretrained(str(ckpt_dir / "best"))
    from mirrordepth.utils import write_stamp
    write_stamp(out_dir, cfg.hash(), extra={"best_val_mirror_absrel": best_val_absrel})
