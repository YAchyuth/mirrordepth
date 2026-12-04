"""PLAN.md Phase 9, section 5 item 4: the learning sanity test. Train on 4 Mirror3D-NYU train
images for 300 steps with plane-fit pseudo-labels and no distillation; if training loss doesn't
drop by >=70% and the prediction doesn't move toward the label, the training loop itself is
broken and nothing else in Phase 9+ can be trusted. GPU-dependent and a real (if tiny) training
run, so marked `slow` and excluded from the default `pytest -q` (see pyproject.toml); run
explicitly with `pytest -m slow`.
"""
import numpy as np
import pytest
import torch

from mirrordepth import losses, train
from mirrordepth.config import REPO_ROOT, load_config, seed_everything
from mirrordepth.models import load_student
from mirrordepth.pseudolabel import _pseudolabel_config_hash

pytestmark = pytest.mark.slow


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_can_overfit_four_images():
    cfg = load_config("configs/e1p.yaml")
    cfg.loss.w_distill = 0.0  # PLAN.md: "no distillation" for this test
    seed_everything(cfg.seed)
    device = "cuda"

    pl_hash = _pseudolabel_config_hash(cfg)
    pl_dir = REPO_ROOT / "data" / "processed" / "mirror3d_nyu" / "train" / "pseudolabel"
    if not any(pl_dir.glob(f"*_{pl_hash}.npz")):
        pytest.skip(f"no cached plane-fit pseudo-labels for this config (hash {pl_hash}); "
                    f"run `python -m mirrordepth pseudolabel --config configs/e1p.yaml` first")

    ds = train.MirrorDepthDataset("train", cfg, cfg.train.signal, augment=False)
    ds.rows = ds.rows[:4]
    assert len(ds) == 4

    batch = torch.utils.data.default_collate([ds[i] for i in range(4)])
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    model = load_student(cfg, device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.train.lr)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred_before = train._forward_disp(model, batch["rgb"]).float()

    model.train()
    loss_history = []
    for _ in range(300):
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_disp = train._forward_disp(model, batch["rgb"])
            loss, _ = train._compute_loss(cfg, pred_disp.float(), batch, device)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred_after = train._forward_disp(model, batch["rgb"]).float()

    first_loss = float(np.mean(loss_history[:5]))
    last_loss = float(np.mean(loss_history[-5:]))
    assert last_loss <= 0.3 * first_loss, (
        f"training loss only dropped {first_loss:.4f} -> {last_loss:.4f} "
        f"(need >=70% drop) -- the training loop is broken"
    )

    # Did the prediction move toward the label, not just the loss number go down? Compare
    # error against the SAME target the loss actually optimizes (per-image aligned L1).
    valid = torch.ones_like(batch["mask"], dtype=torch.bool)
    target = batch["virtual_disp"]
    aligned_before = losses.align(pred_before, target, valid)
    aligned_after = losses.align(pred_after, target, valid)
    mask = batch["mask"].bool()
    err_before = (aligned_before - target).abs()[mask].mean().item()
    err_after = (aligned_after - target).abs()[mask].mean().item()
    assert err_after < err_before, (
        f"prediction did not move toward the pseudo-label in the mirror region: "
        f"aligned |error| {err_before:.4f} -> {err_after:.4f}"
    )
