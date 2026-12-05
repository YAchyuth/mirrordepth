"""PLAN.md section 7.1: every figure for the README and notebooks/figures.ipynb lives here.
Both the notebook and `python -m mirrordepth report` call these same functions.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrow, FancyBboxPatch
from PIL import Image

from mirrordepth.config import REPO_ROOT

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RUNS_DIR = REPO_ROOT / "runs"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

# One colorblind-safe color per method, consistent across every figure. Keys are uppercase;
# method_color() normalizes lookups, so callers can pass either casing ("B1p" or "B1P").
METHOD_COLORS = {
    "B0": "#7f7f7f", "B1": "#1f77b4", "B2": "#7ebeea", "B1P": "#0b3d91", "B1GT": "#17becf",
    "E1": "#ff7f0e", "E1C": "#ff7f0e", "E1P": "#8c564b", "E2": "#2ca02c", "E3": "#9467bd", "E4": "#d62728",
}
_FALLBACK_COLORS = ["#e377c2", "#bcbd22", "#aec7e8", "#ffbb78"]


def method_color(name: str) -> str:
    key = name.upper()
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    idx = abs(hash(key)) % len(_FALLBACK_COLORS)
    return _FALLBACK_COLORS[idx]


DEPTH_CMAP = "Spectral_r"
ERROR_CMAP = "magma"
ERROR_VMAX = 1.0  # fixed range across all error-map figures (AbsRel-like relative error)
FONT_SIZE = 11


def _setup_style():
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
    })


_setup_style()


def _save(fig, name: str):
    if not fig.get_constrained_layout():
        fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")


def _load_rgb(dataset: str, split: str, sid: str) -> np.ndarray:
    return np.array(Image.open(PROCESSED_DIR / dataset / split / "rgb" / f"{sid}.png").convert("RGB"))


def _load_mask(dataset: str, split: str, sid: str) -> np.ndarray:
    return np.array(Image.open(PROCESSED_DIR / dataset / split / "mask" / f"{sid}.png")) > 0


def _load_gt_depth(dataset: str, split: str, sid: str) -> np.ndarray:
    return np.load(PROCESSED_DIR / dataset / split / "depth" / f"{sid}.npz")["depth"]


def _load_pred_depth(exp: str, dataset: str, sid: str) -> np.ndarray | None:
    p = RUNS_DIR / exp / "preds" / f"{dataset}_{sid}.npz"
    if not p.exists():
        return None
    return np.load(p)["depth"].astype(np.float32)


def _contour_mask(ax, mask: np.ndarray):
    if mask.any():
        ax.contour(mask, levels=[0.5], colors="white", linewidths=1.2)


def load_metrics(exp: str) -> dict:
    with open(RUNS_DIR / exp / "metrics.json") as f:
        return json.load(f)


def load_metrics_per_image(exp: str) -> list[dict]:
    with open(RUNS_DIR / exp / "metrics_per_image.csv") as f:
        return list(csv.DictReader(f))


def load_history(exp: str) -> list[dict]:
    path = RUNS_DIR / exp / "history.csv"
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _pick_mirror3d_test_samples(n: int) -> list[str]:
    """Picks the n test-split images with the largest mirror_pixel_fraction (a transparent,
    non-cherry-picked-by-outcome criterion: clearer mirrors make clearer figures)."""
    rows = load_metrics_per_image("B0")
    rows = [r for r in rows if r["dataset"] == "mirror3d_nyu" and r["split"] == "test"]
    rows.sort(key=lambda r: float(r["mirror_pixel_fraction"]), reverse=True)
    return [r["sample_id"] for r in rows[:n]]


def _pick_b1_helps_samples(n: int) -> list[str]:
    """Picks the n NYU test images where B1 (oracle color-fill, the one confirmed result in this
    project) improves mirror AbsRel over B0 the most -- deliberately selected BY OUTCOME, unlike
    `_pick_mirror3d_test_samples`, because this figure's whole point is to show what the one
    thing that works looks like; the caption says so. Excludes
    `mirrordepth.analysis.NYU_RATIO_LT_0_3_EXCLUDE` (results/phase9c_gt_audit.md's flagged
    likely-annotation-error images): an experiment-auditor review found the raw top-ranked images
    overlapped heavily with that set, so the figure's dramatic numbers were partly a near-zero-GT
    denominator artifact rather than illustrating the mirror-reflection story honestly."""
    from mirrordepth import analysis as A
    b0 = {r["sample_id"]: r for r in load_metrics_per_image("B0") if r["dataset"] == "mirror3d_nyu" and r["split"] == "test"}
    b1 = {r["sample_id"]: r for r in load_metrics_per_image("B1") if r["dataset"] == "mirror3d_nyu" and r["split"] == "test"}
    deltas = []
    for sid, r0 in b0.items():
        if sid in A.NYU_RATIO_LT_0_3_EXCLUDE:
            continue
        r1 = b1.get(sid)
        if r1 is None or r0["AbsRel_mirror"] in ("", "nan") or r1["AbsRel_mirror"] in ("", "nan"):
            continue
        deltas.append((sid, float(r0["AbsRel_mirror"]) - float(r1["AbsRel_mirror"])))
    deltas.sort(key=lambda t: -t[1])
    return [sid for sid, _ in deltas[:n]]


def fig_teaser(best_exp: str = "e1p", n: int = 3):
    """1. Teaser: n test images x (rgb, ground truth, B0, B1, best_exp), one color scale shared
    across GT/B0/B1/best_exp per image (column) so methods are directly comparable on the same
    image. Images are picked where B1 -- the one bootstrap-confirmed result in this project --
    visibly helps most; the caption says so, since that's a selection by outcome."""
    sids = _pick_b1_helps_samples(n)
    row_specs = [("B0", "DAv2 zero-shot"), ("B1", "oracle color-fill (B1)"),
                 (best_exp, f"fine-tuned ({best_exp.upper()})")]
    fig, axes = plt.subplots(2 + len(row_specs), len(sids), figsize=(3.2 * len(sids), 3.2 * (2 + len(row_specs))),
                              constrained_layout=True)

    for col, sid in enumerate(sids):
        rgb = _load_rgb("mirror3d_nyu", "test", sid)
        mask = _load_mask("mirror3d_nyu", "test", sid)
        gt = _load_gt_depth("mirror3d_nyu", "test", sid)
        preds = {exp: _load_pred_depth(exp, "mirror3d_nyu", sid) for exp, _ in row_specs}
        valid_vals = np.concatenate([gt[gt > 0]] + [p[gt > 0] for p in preds.values()])
        vmin, vmax = float(valid_vals.min()), float(valid_vals.max())

        axes[0, col].imshow(rgb)
        _contour_mask(axes[0, col], mask)
        axes[0, col].set_title(sid, fontsize=FONT_SIZE)

        im = axes[1, col].imshow(gt, cmap=DEPTH_CMAP, vmin=vmin, vmax=vmax)
        _contour_mask(axes[1, col], mask)
        if col == 0:
            axes[1, col].set_ylabel("ground truth", fontsize=FONT_SIZE)

        for row, (exp, label) in enumerate(row_specs, start=2):
            im = axes[row, col].imshow(preds[exp], cmap=DEPTH_CMAP, vmin=vmin, vmax=vmax)
            _contour_mask(axes[row, col], mask)
            if col == 0:
                axes[row, col].set_ylabel(label, fontsize=FONT_SIZE)
        # One colorbar per column (all 4 depth rows share vmin/vmax); attached to a single axis
        # rather than spanning axes[1:, col] -- spanning non-contiguous-looking multi-row axes
        # under constrained_layout was inserting large, uneven vertical gaps between rows.
        fig.colorbar(im, ax=axes[-1, col], shrink=0.9, label="depth (m)", pad=0.01)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"The {len(sids)} NYU test images where B1 (oracle color-fill) helps most over "
                 "zero-shot, picked by that outcome -- not a random or typical sample")
    _save(fig, "teaser")
    return fig


def fig_method_overview():
    """2. Method overview: training (image+mask -> color fills -> frozen teacher -> median ->
    pseudo-label -> LoRA student) vs test (image -> student -> depth, no mask needed)."""
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color="#f0f0f0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                     linewidth=1.2, edgecolor="black", facecolor=color))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FONT_SIZE - 1, wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", lw=1.4, color="black"))

    ax.text(0.1, 5.6, "Training", fontsize=FONT_SIZE + 1, fontweight="bold")
    boxes_train = [
        (0.2, "image + mask"), (2.0, "N color fills\n+ 1 gray"), (3.8, "frozen\nDAv2 teacher"),
        (5.6, "per-pixel\nmedian"), (7.4, "pseudo-label\n(virtual disparity)"), (9.2, "LoRA student\n(trained)"),
    ]
    for x, text in boxes_train:
        box(x, 4.3, 1.5, 1.0, text)
    for (x0, _), (x1, _) in zip(boxes_train[:-1], boxes_train[1:]):
        arrow(x0 + 1.5, 4.8, x1, 4.8)

    ax.text(0.1, 2.6, "Test", fontsize=FONT_SIZE + 1, fontweight="bold")
    boxes_test = [(0.2, "image"), (3.0, "LoRA student"), (5.8, "depth")]
    for x, text in boxes_test:
        box(x, 1.3, 1.5, 1.0, text, color="#e8f4ea")
    for (x0, _), (x1, _) in zip(boxes_test[:-1], boxes_test[1:]):
        arrow(x0 + 1.5, 1.8, x1, 1.8)
    ax.text(7.6, 1.8, "no mask needed", fontsize=FONT_SIZE, color="#2ca02c", fontweight="bold", va="center")

    _save(fig, "method")
    return fig


def fig_pseudolabels():
    """3. Pseudo-label comparison (Phase 8): RGB+ring, teacher-on-original, color-fill label,
    plane-fit label, ground truth -- for the 5 images in runs/_checks/pseudolabel_compare/
    (written by pseudolabel.py's _save_compare_data, for both label methods regardless of
    which one is active in the training config). Unreliable plane-fit instances are hatched."""
    compare_dir = RUNS_DIR / "_checks" / "pseudolabel_compare"
    sids = sorted((p.stem for p in compare_dir.glob("*.npz")),
                  key=lambda sid: -float(sid) if sid.isdigit() else 0)
    # fixed order: the 3 originally-called-out samples first, then whatever else was saved.
    preferred = [s for s in ["739", "664", "1269"] if s in sids]
    sids = preferred + [s for s in sids if s not in preferred]

    fig, axes = plt.subplots(len(sids), 5, figsize=(17, 3.2 * len(sids)), constrained_layout=True)
    col_titles = ["rgb + ring", "teacher on original", "color-fill label", "plane-fit label", "ground truth"]

    for row, sid in enumerate(sids):
        rgb = _load_rgb("mirror3d_nyu", "train", sid)
        mask = _load_mask("mirror3d_nyu", "train", sid)
        gt = _load_gt_depth("mirror3d_nyu", "train", sid)
        cmp = np.load(compare_dir / f"{sid}.npz")
        stats = json.loads((compare_dir / f"{sid}_stats.json").read_text())
        teacher_orig, color_fill, plane_fit = cmp["teacher_orig_disp"], cmp["color_fill_disp"], cmp["plane_fit_disp"]
        reliability, ring = cmp["reliability"], cmp["ring"]

        disp_vmin = min(teacher_orig.min(), color_fill.min(), plane_fit.min())
        disp_vmax = max(teacher_orig.max(), color_fill.max(), plane_fit.max())

        ax = axes[row, 0]
        ax.imshow(rgb)
        _contour_mask(ax, mask)
        if ring.any():
            ax.contourf(ring, levels=[0.5, 1.5], colors=["#00ffff"], alpha=0.5)
        unreliable = any(not s["reliable"] for s in stats)

        for col, panel in [(1, teacher_orig), (2, color_fill), (3, plane_fit)]:
            ax = axes[row, col]
            ax.imshow(panel, cmap=DEPTH_CMAP, vmin=disp_vmin, vmax=disp_vmax)
            _contour_mask(ax, mask)
            if col == 3 and unreliable and (reliability < 0.5).any():
                ax.contourf(reliability < 0.5, levels=[0.5, 1.5], colors="none", hatches=["////"])

        ax = axes[row, 4]
        ax.imshow(gt, cmap=DEPTH_CMAP, vmin=0, vmax=max(float(gt.max()), 1e-6))
        _contour_mask(ax, mask)

        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[row, 0].set_ylabel(sid, fontsize=FONT_SIZE)
        if row == 0:
            for col, title in enumerate(col_titles):
                axes[row, col].set_title(title, fontsize=FONT_SIZE)

    _save(fig, "pseudolabels")
    return fig


def fig_qualitative(best_exp: str = "e1p", n: int = 6, sids: list[str] | None = None, name: str = "qualitative",
                     note_fn=None):
    """4. Qualitative comparison: n test images x (rgb, gt, B0, B1, best_exp, error-of-best_exp).
    `best_exp` defaults to E1p (not a claim it's confirmed better -- see README Results)."""
    sids = sids or _pick_mirror3d_test_samples(n)
    fig, axes = plt.subplots(len(sids), 6, figsize=(18, 3 * len(sids)), constrained_layout=True)
    if len(sids) == 1:
        axes = axes[None, :]
    col_titles = ["rgb", "ground truth", "B0", "B1", best_exp.upper(), f"error ({best_exp.upper()})"]

    for row, sid in enumerate(sids):
        rgb = _load_rgb("mirror3d_nyu", "test", sid)
        mask = _load_mask("mirror3d_nyu", "test", sid)
        gt = _load_gt_depth("mirror3d_nyu", "test", sid)
        b0 = _load_pred_depth("B0", "mirror3d_nyu", sid)
        b1 = _load_pred_depth("B1", "mirror3d_nyu", sid)
        best = _load_pred_depth(best_exp, "mirror3d_nyu", sid)

        depth_panels = [gt, b0, b1, best]
        valid_vals = np.concatenate([p[gt > 0] if p is not None else np.array([]) for p in depth_panels])
        vmin, vmax = (valid_vals.min(), valid_vals.max()) if len(valid_vals) else (0, 1)

        axes[row, 0].imshow(rgb)
        _contour_mask(axes[row, 0], mask)
        for col, panel in enumerate(depth_panels, start=1):
            ax = axes[row, col]
            im = ax.imshow(panel, cmap=DEPTH_CMAP, vmin=vmin, vmax=vmax)
            _contour_mask(ax, mask)
        err = np.where(gt > 0, np.abs(best - gt) / np.maximum(gt, 1e-6), 0)
        im_err = axes[row, 5].imshow(err, cmap=ERROR_CMAP, vmin=0, vmax=ERROR_VMAX)
        _contour_mask(axes[row, 5], mask)

        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[row, 0].set_ylabel(sid, fontsize=FONT_SIZE)
        if note_fn is not None:
            axes[row, 5].set_xlabel(note_fn(sid), fontsize=FONT_SIZE - 2)
        if row == 0:
            for col, title in enumerate(col_titles):
                axes[row, col].set_title(title, fontsize=FONT_SIZE)

    fig.colorbar(im, ax=axes[:, 1:5].ravel().tolist(), shrink=0.6, label="depth (m)", pad=0.01)
    fig.colorbar(im_err, ax=axes[:, 5].ravel().tolist(), shrink=0.6, label="|error| / gt", pad=0.01)
    _save(fig, name)
    return fig


def fig_birdseye(best_exp: str = "e1p", n: int = 2):
    """5. Top-down point cloud: n images x (B0, best_exp), x vs depth, mirror points red."""
    sids = _pick_mirror3d_test_samples(n)
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.2 * n))
    if n == 1:
        axes = axes[None, :]

    with open(PROCESSED_DIR / "mirror3d_nyu" / "test" / "index.csv") as f:
        index = {r["sample_id"]: r for r in csv.DictReader(f)}

    for row, sid in enumerate(sids):
        mask = _load_mask("mirror3d_nyu", "test", sid)
        gt = _load_gt_depth("mirror3d_nyu", "test", sid)
        valid_all = gt > 0
        cx = float(index[sid]["cx"])
        h, w = mask.shape
        xs = np.arange(w)[None, :].repeat(h, axis=0)

        for col, exp in enumerate(["B0", best_exp]):
            # _load_pred_depth already returns the saved, final aligned-and-clipped metric depth
            # (see _eval_dataset) -- re-running align_and_convert_to_depth on it would wrongly
            # treat already-aligned depth as raw disparity and refit a second, spurious scale/shift.
            depth = _load_pred_depth(exp, "mirror3d_nyu", sid).astype(np.float64)
            ax = axes[row, col]
            sel = valid_all & ~mask
            ax.scatter((xs[sel] - cx), depth[sel], s=1, c="#bbbbbb", alpha=0.3, label="non-mirror")
            sel_m = valid_all & mask
            if sel_m.any():
                ax.scatter((xs[sel_m] - cx), depth[sel_m], s=2, c="#d62728", alpha=0.6, label="mirror")
            ax.invert_yaxis()
            ax.set_xlabel("x (px, centered)")
            ax.set_ylabel("depth (m)")
            ax.set_title(f"{sid}: {exp.upper()}", fontsize=FONT_SIZE)
            if row == 0 and col == 0:
                ax.legend(fontsize=FONT_SIZE - 2, markerscale=4)

    _save(fig, "birdseye")
    return fig


def fig_main_results(exps: list[str] = ("B0", "B1", "B1p", "B1gt", "E1c", "E1p", "E2"),
                      datasets: list[str] = ("mirror3d_nyu", "booster")):
    """6. Main results: grouped bars, mirror AbsRel (left) and delta<1.05 (right), per dataset.
    Each label is seed-mean'd over mirrordepth.analysis.MAIN_EXP_GROUPS[label] (a single run for
    the deterministic baselines, 3 seeds for E1c/E1p/E2 -- Phase 9b's fixed-step protocol)."""
    from mirrordepth import analysis as A
    exps = [e for e in exps if e in A.MAIN_EXP_GROUPS]

    fig, (ax_absrel, ax_delta) = plt.subplots(1, 2, figsize=(14, 5))
    n_groups = len(datasets)
    width = 0.8 / max(1, len(exps))

    for i, label in enumerate(exps):
        dirnames = A.MAIN_EXP_GROUPS[label]
        absrels = [A.seed_mean_std(dirnames, d, "AbsRel")[0] for d in datasets]
        deltas = [A.seed_mean_std(dirnames, d, "delta105")[0] for d in datasets]
        xs = np.arange(n_groups) + i * width - 0.4 + width / 2
        bars1 = ax_absrel.bar(xs, absrels, width=width, color=method_color(label), label=label)
        bars2 = ax_delta.bar(xs, deltas, width=width, color=method_color(label), label=label)
        for b, v in zip(bars1, absrels):
            ax_absrel.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        for b, v in zip(bars2, deltas):
            ax_delta.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    for ax, ylabel in [(ax_absrel, "mirror-region AbsRel (lower better)"), (ax_delta, "mirror-region delta<1.05 (higher better)")]:
        ax.set_xticks(np.arange(n_groups))
        ax.set_xticklabels(datasets)
        ax.set_ylabel(ylabel)
    ax_absrel.legend(fontsize=FONT_SIZE - 2, ncol=2)
    _save(fig, "main_results")
    return fig


def fig_tradeoff(exps: list[str] = ("B0", "B1", "B1p", "B1gt", "E1c", "E1p", "E2"), dataset: str = "mirror3d_nyu"):
    """7. Trade-off: mirror AbsRel vs non-mirror AbsRel, one point per experiment, Mirror3D
    (seed-mean'd for E1c/E1p/E2, same groups as fig_main_results)."""
    from mirrordepth import analysis as A
    fig, ax = plt.subplots(figsize=(6.5, 6))
    # Several points (e.g. B0/B1p/E1p on Mirror3D) land almost on top of each other -- a legend
    # avoids the inline-text collisions that offset-tweaking can't reliably fix at this spacing.
    for label in exps:
        if label not in A.MAIN_EXP_GROUPS:
            continue
        dirnames = A.MAIN_EXP_GROUPS[label]
        x, _, xv = A.seed_mean_std(dirnames, dataset, "AbsRel", pixel_set="mirror")
        y, _, yv = A.seed_mean_std(dirnames, dataset, "AbsRel", pixel_set="non_mirror")
        if not xv or not yv:
            continue
        ax.scatter([x], [y], s=80, color=method_color(label), zorder=3, label=label)
    ax.set_xlabel(f"{dataset}: mirror-region AbsRel")
    ax.set_ylabel(f"{dataset}: non-mirror AbsRel")
    ax.annotate("better", xy=(0.02, 0.02), xycoords="axes fraction", fontsize=FONT_SIZE - 1, color="#2ca02c")
    ax.legend(fontsize=FONT_SIZE - 1, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save(fig, "tradeoff")
    return fig


def fig_training_curves(exps: list[str] = ("e1c", "e1p", "e2")):
    """8. Training curves: train loss + val mirror AbsRel per step (Phase 9: step-based
    training, not epochs), chosen checkpoint marked. Uses the original single 3000-step,
    val-best-checkpoint runs (longer curve, more informative shape) -- the main table's reported
    numbers instead use Phase 9b's fixed 1000-step, no-val-peeking, 3-seed protocol
    (mirrordepth.analysis.MAIN_EXP_GROUPS), which has no single curve to plot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    any_plotted = False
    for exp in exps:
        hist = load_history(exp)
        if not hist:
            continue
        any_plotted = True
        steps = [int(r["step"]) for r in hist]
        train_loss = [float(r["train_total"]) for r in hist]
        val_absrel = [float(r["val_mirror_absrel"]) for r in hist]
        color = method_color(exp.upper())
        axes[0].plot(steps, train_loss, color=color, label=exp.upper())
        axes[1].plot(steps, val_absrel, color=color, label=exp.upper())
        best_idx = int(np.argmin(val_absrel))
        axes[1].scatter([steps[best_idx]], [val_absrel[best_idx]], color=color, marker="*", s=150, zorder=3)
    axes[0].set_xlabel("step"); axes[0].set_ylabel("train loss (total)")
    axes[1].set_xlabel("step"); axes[1].set_ylabel("val mirror AbsRel")
    axes[0].legend(fontsize=FONT_SIZE - 2)
    if any_plotted:
        _save(fig, "training_curves")
    return fig


def fig_by_mirror_size(best_exp: str = "e1p"):
    """10. Where it helps: per-image improvement (B0 - best_exp, mirror AbsRel) vs mirror pixel
    fraction, binned small/medium/large, both datasets combined (no images are reproduced
    here, only aggregate numbers, so Booster's license caution doesn't apply). `best_exp`
    defaults to E1p, not a claim of a confirmed overall improvement (see README Results)."""
    b0_rows = {(r["dataset"], r["sample_id"]): r for r in load_metrics_per_image("B0")}
    best_rows = load_metrics_per_image(best_exp)

    fracs, deltas = [], []
    for r in best_rows:
        key = (r["dataset"], r["sample_id"])
        if key not in b0_rows:
            continue
        b0_absrel = float(b0_rows[key]["AbsRel_mirror"])
        best_absrel = float(r["AbsRel_mirror"])
        if np.isnan(b0_absrel) or np.isnan(best_absrel):
            continue
        fracs.append(float(r["mirror_pixel_fraction"]))
        deltas.append(b0_absrel - best_absrel)

    fracs, deltas = np.array(fracs), np.array(deltas)
    edges = np.quantile(fracs, [0, 1/3, 2/3, 1.0])
    labels = ["small", "medium", "large"]
    fig, ax = plt.subplots(figsize=(7, 5))
    means, counts = [], []
    for i in range(3):
        sel = (fracs >= edges[i]) & (fracs <= edges[i + 1] if i == 2 else fracs < edges[i + 1])
        means.append(deltas[sel].mean() if sel.any() else 0)
        counts.append(int(sel.sum()))
    bars = ax.bar(labels, means, color=method_color(best_exp.upper()))
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"n={c}", ha="center", va="bottom", fontsize=FONT_SIZE - 1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("improvement over B0 (mirror AbsRel, higher better)")
    ax.set_xlabel("mirror size (binned by pixel fraction)")
    _save(fig, "by_mirror_size")
    return fig


def fig_phase9b_seeds(seed_groups: dict | None = None,
                       datasets: list[tuple[str, str]] = (("mirror3d_nyu", "val"), ("mirror3d_nyu", "test"),
                                                            ("booster", "test"))):
    """Phase 9b: per-seed mirror AbsRel for E1c/E1p/E2 (3 seeds each, fixed 1000 steps, no
    val-based checkpoint selection) against B0. The diamond + error bar is a paired-bootstrap 95%
    CI for the SEED-AVERAGED prediction vs B0 (2000 resamples over images) -- not a CI of the
    three per-seed point estimates, which would be a different and much less informative
    quantity. The small dots are the 3 individual seeds, to show how much they actually spread."""
    from mirrordepth import analysis as A
    if seed_groups is None:
        seed_groups = {"E1c": ["e1c_s42", "e1c_s43", "e1c_s44"], "E1p": ["e1p_s42", "e1p_s43", "e1p_s44"],
                        "E2": ["e2_s42", "e2_s43", "e2_s44"]}
    labels = list(seed_groups.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 5))
    axes = np.atleast_1d(axes)
    for ax, (ds, split) in zip(axes, datasets):
        b0_key = ds if split == "test" else f"{ds}_{split}"
        b0_val = A.load_metrics_json("B0")[b0_key]["mirror"]["AbsRel"]
        ax.axhline(b0_val, color=method_color("B0"), linestyle="--", label="B0", zorder=1)
        for i, label in enumerate(labels):
            exps = seed_groups[label]
            _, _, vals = A.seed_mean_std(exps, b0_key, "AbsRel")
            color = method_color(label.upper())
            xs = np.full(len(vals), float(i)) + np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(xs, vals, color=color, alpha=0.5, s=40, zorder=2)

            seedavg = A.seed_averaged_per_image(exps, ds, split)
            a_vals = {sid: m["AbsRel"] for sid, m in seedavg.items() if m["n_valid"] > 0}
            b0_vals = A.per_image_mirror_values("B0", ds, split, "AbsRel")
            boot = A.paired_bootstrap(a_vals, b0_vals)
            mean_abs, lo_abs, hi_abs = b0_val + boot["mean_diff"], b0_val + boot["ci_lo"], b0_val + boot["ci_hi"]
            ax.errorbar([i], [mean_abs], yerr=[[mean_abs - lo_abs], [hi_abs - mean_abs]], fmt="D",
                        color=color, capsize=5, markersize=8, zorder=3, label=label)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(f"{ds} ({split})", fontsize=FONT_SIZE)
        ax.set_ylabel("mirror AbsRel (lower better)")
    axes[0].legend(fontsize=FONT_SIZE - 3, loc="upper left")
    _save(fig, "phase9b_seed_variance")
    return fig


def fig_phase9b_absrel_distribution(datasets: list[tuple[str, str]] = (("mirror3d_nyu", "val"),
                                                                        ("mirror3d_nyu", "test"),
                                                                        ("booster", "test")),
                                     exps: list[str] = ("B0", "B1p", "B1gt")):
    """Phase 9b item 5: per-image mirror AbsRel distribution (not just the mean) for B0/B1p/B1gt
    -- shows whether a few images dominate the mean (see the Phase 9b STOP message: NYU's mean
    sits well above its median because of a handful of outlier images; Booster's doesn't)."""
    from mirrordepth import analysis as A
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 5))
    axes = np.atleast_1d(axes)
    for ax, (ds, split) in zip(axes, datasets):
        data = [list(A.per_image_mirror_values(exp, ds, split, "AbsRel").values()) for exp in exps]
        colors = [method_color(exp) for exp in exps]
        bp = ax.boxplot(data, tick_labels=list(exps), showmeans=True, meanline=True,
                         patch_artist=True, widths=0.6)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.4)
        ax.set_title(f"{ds} ({split})", fontsize=FONT_SIZE)
        ax.set_ylabel("per-image mirror AbsRel")
    axes[0].text(0.02, 0.98, "box = IQR, solid = median, dashed = mean", transform=axes[0].transAxes,
                 fontsize=FONT_SIZE - 3, va="top")
    _save(fig, "phase9b_absrel_distribution")
    return fig


def fig_failures(best_exp: str = "e1p", n: int = 3):
    """11. Failure cases: the n test images where best_exp improved least or got worse, same
    layout as fig_qualitative, with a one-line note under each."""
    b0_rows = {r["sample_id"]: r for r in load_metrics_per_image("B0")
               if r["dataset"] == "mirror3d_nyu" and r["split"] == "test"}
    best_rows = {r["sample_id"]: r for r in load_metrics_per_image(best_exp)
                 if r["dataset"] == "mirror3d_nyu" and r["split"] == "test"}

    deltas = []
    for sid, r in best_rows.items():
        if sid not in b0_rows:
            continue
        b0_absrel = float(b0_rows[sid]["AbsRel_mirror"])
        best_absrel = float(r["AbsRel_mirror"])
        if np.isnan(b0_absrel) or np.isnan(best_absrel):
            continue
        deltas.append((sid, b0_absrel - best_absrel))
    deltas.sort(key=lambda t: t[1])
    worst = deltas[:n]
    sids = [sid for sid, _ in worst]
    notes = {sid: f"improvement over B0: {d:+.3f} AbsRel" for sid, d in worst}

    return fig_qualitative(best_exp=best_exp, sids=sids, name="failures", note_fn=lambda sid: notes[sid])
