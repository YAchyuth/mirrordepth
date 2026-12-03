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
    model = AutoModelForDepthEstimation.from_pretrained(model_name, use_kernels=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_student(cfg: Config, device: str):
    """DAv2 encoder with LoRA on attention q/v projections; DPT neck+head fully trainable."""
    base = AutoModelForDepthEstimation.from_pretrained(cfg.model.base, use_kernels=False)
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


class MaskHead(torch.nn.Module):
    """E4 only: a small 2-layer conv head on the DPT neck's finest-scale feature map,
    predicting the mirror mask. Training signal only -- ignored at test time."""

    def __init__(self, in_channels: int = 64, hidden: int = 32):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(in_channels, hidden, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(hidden, 1, 3, padding=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(feat))
        return self.conv2(x).squeeze(1)  # (B, H', W') logits


def attach_mask_head_hook(model) -> tuple[torch.nn.Module, dict]:
    """Registers a forward hook on the (possibly PEFT-wrapped) DPT neck and returns
    (hook_handle_holder, captured_dict); captured['feat'] holds the finest-scale neck
    feature map after each forward pass, for MaskHead to consume."""
    neck_name = next(n for n, _ in model.named_modules() if n.split(".")[-1] == "neck")
    neck_module = dict(model.named_modules())[neck_name]
    captured: dict = {}

    def _hook(_module, _inp, out):
        captured["feat"] = out[-1]  # finest-scale (highest-res) feature map

    handle = neck_module.register_forward_hook(_hook)
    return handle, captured


def trainable_param_count(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter(model, path) -> None:
    unwrapped = model.module if hasattr(model, "module") else model
    unwrapped.save_pretrained(str(path))


def load_adapter(cfg: Config, path: str, device: str):
    base = AutoModelForDepthEstimation.from_pretrained(cfg.model.base, use_kernels=False)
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
