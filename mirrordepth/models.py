"""DAv2 loading (teacher: frozen zero-shot; student: LoRA + trainable DPT neck/head)."""
from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from mirrordepth.config import Config

# DAv2-hf's backbone is DINOv2 (q_proj/k_proj/v_proj/o_proj), not generic ViT's query/value.
_LORA_TARGET_MODULES_DEFAULT = ["q_proj", "v_proj"]
_TRAINABLE_SUBMODULES = ["neck", "head"]  # the DPT decoder: everything outside the frozen backbone


def load_processor(model_name: str):
    return AutoImageProcessor.from_pretrained(model_name)


def load_teacher(model_name: str, device: str):
    """Frozen zero-shot DAv2 for B0, pseudo-labels, and distillation."""
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_student(cfg: Config, device: str):
    """DAv2 encoder with LoRA on attention q/v projections; DPT neck+head fully trainable."""
    base = AutoModelForDepthEstimation.from_pretrained(cfg.model.base)
    lora_cfg = LoraConfig(
        r=cfg.model.lora.r,
        lora_alpha=cfg.model.lora.alpha,
        lora_dropout=cfg.model.lora.dropout,
        target_modules=getattr(cfg.model.lora, "target_modules", _LORA_TARGET_MODULES_DEFAULT),
        modules_to_save=_TRAINABLE_SUBMODULES,
    )
    model = get_peft_model(base, lora_cfg)
    model.to(device)
    return model


def trainable_param_count(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter(model, path) -> None:
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.save_pretrained(str(path))


def load_adapter(cfg: Config, path: str, device: str):
    base = AutoModelForDepthEstimation.from_pretrained(cfg.model.base)
    model = PeftModel.from_pretrained(base, path)
    model.to(device).eval()
    return model


@torch.no_grad()
def infer_disparity(model, processor, pil_image, device: str) -> torch.Tensor:
    """Zero-shot / teacher inference at the processor's default (aspect-preserving) size.
    Returns a (H, W) tensor of relative inverse depth at the ORIGINAL image resolution."""
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    out = model(**inputs)
    pred = out.predicted_depth  # (1, h, w) at network input resolution
    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=pil_image.size[::-1], mode="bicubic", align_corners=False
    ).squeeze(1).squeeze(0)
    return pred.cpu()
