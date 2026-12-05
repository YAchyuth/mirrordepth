"""Phase 4 / Phase 9: the training loop (PLAN.md 5.3-5.6, rewritten in Phase 9 section 5 to
train by steps with proper checkpoint selection). One `run()` drives every experiment
(E1c/E1p/E2/E3/E4, ablations) via cfg.train.signal and cfg.model.aux_mask_head."""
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
from mirrordepth.models import (MaskHead, attach_mask_head_hook, load_processor, load_student,
                                 load_teacher, trainable_param_count)
from mirrordepth.pseudolabel import _pseudolabel_config_hash
from mirrordepth.utils import run_dir

logger = logging.getLogger("mirrordepth")

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


class MirrorDepthDataset(Dataset):
    """signal: 'pseudo' (E1c/E1p), 'gt' (E2), or 'both' (E3/E4). train split only ever needs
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
            reliability_weight = pl["reliability_weight"] if "reliability_weight" in pl else np.ones_like(gt_disp)
        else:
            virtual_disp = np.zeros_like(gt_disp)
            teacher_orig_disp = np.zeros_like(gt_disp)
            reliability_weight = np.ones_like(gt_disp)

        sample = self._resize_and_crop(rgb, mask, gt_disp, gt_valid, virtual_disp, teacher_orig_disp,
                                        reliability_weight)
        if self.augment:
            sample = self._augment(sample)
        return {
            "rgb": torch.from_numpy(sample["rgb"]).permute(2, 0, 1).float() / 255.0,
            "mask": torch.from_numpy(sample["mask"]).float(),
            "gt_disp": torch.from_numpy(sample["gt_disp"]).float(),
            "gt_valid": torch.from_numpy(sample["gt_valid"]).bool(),
            "virtual_disp": torch.from_numpy(sample["virtual_disp"]).float(),
            "teacher_orig_disp": torch.from_numpy(sample["teacher_orig_disp"]).float(),
            "reliability_weight": torch.from_numpy(sample["reliability_weight"]).float(),
            "sample_id": sid,
        }

    def _resize_and_crop(self, rgb, mask, gt_disp, gt_valid, virtual_disp, teacher_orig_disp, reliability_weight):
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
        reliability_weight_r = resize(reliability_weight, "nearest")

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
            "teacher_orig_disp": crop(teacher_orig_disp_r), "reliability_weight": crop(reliability_weight_r),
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


def _forward_disp(model, rgb: torch.Tensor) -> torch.Tensor:
    """rgb: (B,3,H,W) in [0,1]. Returns (B,H,W) disparity at input resolution. Works for the
    student (PEFT-wrapped) or the frozen teacher -- same preprocessing either way."""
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
    reliability = batch["reliability_weight"].to(device)
    terms = {}
    total = pred_disp.new_zeros(())

    use_pseudo = cfg.train.signal in ("pseudo", "both")
    use_gt = cfg.train.signal in ("gt", "both")

    if use_pseudo:
        target = batch["virtual_disp"].to(device)
        valid = torch.ones_like(mask, dtype=torch.bool)
        pseudo_weight = weight * reliability  # Phase 8: zero weight inside unreliable instances
        aligned = losses.align(pred_disp, target, valid)
        l_ssi = losses.weighted_l1(aligned, target, pseudo_weight, valid)
        l_grad = losses.gradient_matching_loss(aligned, target, pseudo_weight, valid)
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
    if cfg.loss.w_distill > 0:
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
def _validate(cfg: Config, model, val_rows: list[dict], processor, device, teacher=None) -> dict:
    """Full-resolution validation, matching evaluate.py's methodology exactly (aspect-preserving
    resize via infer_disparity, no crop, align+metrics the same way) -- NOT the training
    pipeline's resize-and-CENTER-CROP-to-518x518, which for several Mirror3D-NYU val images
    (608x456) crops the mirror mask out of frame entirely. Checkpoint selection must use the
    same metric that gets reported, or "best" doesn't mean what it claims to (caught by a
    subagent audit: the two disagreed by ~0.25-0.3 absolute AbsRel here)."""
    from mirrordepth.evaluate import align_and_convert_to_depth, compute_metrics, _sid_seed
    from mirrordepth.models import infer_disparity

    model.eval()
    base = PROCESSED_DIR / "mirror3d_nyu" / "val"
    abs_rels_mirror, abs_rels_nonmirror, delta105_mirror = [], [], []
    teacher_diffs = []
    for row in val_rows:
        sid = row["sample_id"]
        rgb = np.array(Image.open(base / "rgb" / f"{sid}.png").convert("RGB"))
        mask = np.array(Image.open(base / "mask" / f"{sid}.png")) > 0
        gt_depth = np.load(base / "depth" / f"{sid}.npz")["depth"].astype(np.float32)
        valid = gt_depth > 0
        if valid.sum() == 0:
            continue

        pil_rgb = Image.fromarray(rgb)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                             enabled=(device == "cuda")):
            pred_disp_t = infer_disparity(model, processor, pil_rgb, device)
            if teacher is not None:
                teacher_disp_t = infer_disparity(teacher, processor, pil_rgb, device)
        if teacher is not None:
            teacher_diffs.append((pred_disp_t.float() - teacher_disp_t.float()).abs().mean().item())
        pred_disp = pred_disp_t.numpy().astype(np.float64)

        depth_pred, _, _ = align_and_convert_to_depth(pred_disp, gt_depth, valid, seed=_sid_seed(cfg.seed, sid))
        m_mirror = compute_metrics(depth_pred, gt_depth, valid & mask)
        m_non = compute_metrics(depth_pred, gt_depth, valid & ~mask)
        if m_mirror["n_valid"] > 0:
            abs_rels_mirror.append(m_mirror["AbsRel"])
            delta105_mirror.append(m_mirror["delta105"])
        if m_non["n_valid"] > 0:
            abs_rels_nonmirror.append(m_non["AbsRel"])
    model.train()
    out = {
        "val_mirror_absrel": float(np.mean(abs_rels_mirror)) if abs_rels_mirror else float("nan"),
        "val_mirror_delta105": float(np.mean(delta105_mirror)) if delta105_mirror else float("nan"),
        "val_nonmirror_absrel": float(np.mean(abs_rels_nonmirror)) if abs_rels_nonmirror else float("nan"),
    }
    if teacher_diffs:
        out["val_student_vs_teacher_absdiff"] = float(np.mean(teacher_diffs))
    return out


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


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
    val_rows = MirrorDepthDataset("val", cfg, cfg.train.signal, augment=False).rows  # _validate
    # reads these images itself, full-resolution -- no cropped val DataLoader needed.
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                               num_workers=4, drop_last=True)
    train_iter = _cycle(train_loader)

    processor = load_processor(cfg.model.base)
    model = load_student(cfg, device)
    trainable, total = trainable_param_count(model)
    logger.info("%s: %.2fM / %.2fM trainable params (%.1f%%)", cfg.exp_name, trainable / 1e6,
                total / 1e6, 100 * trainable / total)
    teacher = load_teacher(cfg.model.base, device)  # for the first-validation sanity check only

    mask_head, mask_head_captured = None, None
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if cfg.model.aux_mask_head:
        _hook_handle, mask_head_captured = attach_mask_head_hook(model)
        mask_head = MaskHead().to(device)
        trainable_params += list(mask_head.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    total_steps = cfg.train.total_steps
    warmup_steps = min(cfg.train.warmup_steps, total_steps // 2)
    min_lr_frac = 0.1  # PLAN.md Phase 9: "cosine decay to 10% of peak"

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # PLAN.md Phase 9b: "checkpoint_selection: fixed_final" trains a fixed number of steps
    # (decided before seeing any result) and evaluates whatever checkpoint is at the end, instead
    # of picking the step with the best val metric -- val is still logged every val_every_steps for
    # the training-curve figure, just never used to choose a checkpoint. Default stays "val_best"
    # (PLAN.md Phase 9's original spec) so every other experiment's behavior is unchanged.
    checkpoint_selection = getattr(cfg.train, "checkpoint_selection", "val_best")

    start_step = 0
    best_val_absrel = float("inf")
    best_step = None
    last_ckpt = ckpt_dir / "last.pt"
    if last_ckpt.exists() and not force:
        state = torch.load(last_ckpt, map_location=device, weights_only=False)  # our own trusted checkpoint
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if mask_head is not None and "mask_head" in state:
            mask_head.load_state_dict(state["mask_head"])
        start_step = state["step"] + 1
        best_val_absrel = state["best_val_absrel"]
        best_step = state.get("best_step")
        logger.info("resumed from last.pt at step %d", start_step)

    history_rows = []
    if history_path.exists() and start_step > 0:
        with open(history_path) as f:
            history_rows = list(csv.DictReader(f))

    first_validation_done = start_step > 0  # a resumed run already logged the teacher-diff once
    epoch_terms: dict[str, list[float]] = {}
    t0 = time.time()
    for step in range(start_step, total_steps):
        model.train()
        batch = next(train_iter)
        rgb = batch["rgb"].to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                             enabled=(device == "cuda")):
            pred_disp = _forward_disp(model, rgb)
            loss, terms = _compute_loss(cfg, pred_disp.float(), batch, device, mask_head, mask_head_captured)
        loss.backward()
        optimizer.step()
        scheduler.step()
        for k, v in terms.items():
            epoch_terms.setdefault(k, []).append(v)

        validate_now = (step + 1) % cfg.train.val_every_steps == 0
        if validate_now:
            val_metrics = _validate(cfg, model, val_rows, processor, device,
                                     teacher=None if first_validation_done else teacher)
            first_validation_done = True
            if "val_student_vs_teacher_absdiff" in val_metrics:
                logger.info("%s: student vs. teacher mean |disparity diff| on val = %.6f "
                            "(sanity check: should be > 0)", cfg.exp_name,
                            val_metrics["val_student_vs_teacher_absdiff"])

            row = {"step": step + 1, **{f"train_{k}": float(np.mean(v)) for k, v in epoch_terms.items()},
                   **val_metrics, "lr": scheduler.get_last_lr()[0], "time_s": time.time() - t0}
            history_rows.append(row)
            # fieldnames = union of keys across all rows (e.g. the teacher-diff sanity check is
            # only logged at the first validation, so later rows are missing that one key).
            fieldnames, seen = [], set()
            for r in history_rows:
                for k in r.keys():
                    if k not in seen:
                        seen.add(k)
                        fieldnames.append(k)
            with open(history_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
                writer.writeheader()
                writer.writerows(history_rows)
            logger.info("[%s] step %d/%d train_loss=%.4f val_mirror_absrel=%.4f val_mirror_delta105=%.4f (%.1fs)",
                        cfg.exp_name, step + 1, total_steps, row.get("train_total", float("nan")),
                        val_metrics["val_mirror_absrel"], val_metrics["val_mirror_delta105"], row["time_s"])
            epoch_terms = {}
            t0 = time.time()

            # checkpoint selection explicitly excludes step 0 (PLAN.md Phase 9): the first
            # validate_now is already at step+1 >= val_every_steps >= 1, so this is automatic,
            # but the condition is kept explicit rather than relying on that alone.
            if (checkpoint_selection == "val_best" and step + 1 > 0
                    and val_metrics["val_mirror_absrel"] < best_val_absrel):
                best_val_absrel = val_metrics["val_mirror_absrel"]
                best_step = step + 1
                model.save_pretrained(str(ckpt_dir / "best"))
                logger.info("new best (val_mirror_absrel=%.4f at step %d), saved checkpoints/best/",
                            best_val_absrel, best_step)

            ckpt_state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "step": step,
                          "best_val_absrel": best_val_absrel, "best_step": best_step}
            if mask_head is not None:
                ckpt_state["mask_head"] = mask_head.state_dict()
            torch.save(ckpt_state, last_ckpt)

    if checkpoint_selection == "fixed_final":
        model.save_pretrained(str(ckpt_dir / "best"))  # "best" dir name kept so evaluate.py needs no change
        best_step = total_steps
        best_val_absrel = history_rows[-1]["val_mirror_absrel"] if history_rows else float("nan")
        logger.info("%s: checkpoint_selection=fixed_final, saved final checkpoint at step %d "
                     "(val_mirror_absrel=%s, not used to choose it)", cfg.exp_name, best_step, best_val_absrel)
    elif not (ckpt_dir / "best").exists():
        # degenerate case: val_mirror_absrel was never finite (e.g. no mirror pixels in val)
        model.save_pretrained(str(ckpt_dir / "best"))
        best_step = total_steps
    from mirrordepth.utils import write_stamp
    write_stamp(out_dir, cfg.hash(), extra={"best_val_mirror_absrel": best_val_absrel, "best_step": best_step,
                                             "total_steps": total_steps})
