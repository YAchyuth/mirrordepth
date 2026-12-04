"""Phase 6: results/main_table.{md,csv}, results/ablation_table.md, and every figure
in PLAN.md section 7.1 (via plots.py, the same functions the notebook calls)."""
from __future__ import annotations

import csv
import logging

import matplotlib.pyplot as plt

from mirrordepth import plots
from mirrordepth.config import REPO_ROOT, Config

logger = logging.getLogger("mirrordepth")
RESULTS_DIR = REPO_ROOT / "results"

DATASETS = ["mirror3d_nyu", "booster"]
PIXEL_SETS = ["mirror", "non_mirror", "all"]
METRICS = ["AbsRel", "RMSE", "delta125", "delta105"]

MAIN_ROWS = [("B0", "B0"), ("B1", "B1"), ("E1", "e1"), ("E2", "e2"), ("E3", "e3"), ("E4", "e4")]
ABLATION_ROWS = [
    ("A1 rank=4", "a1_r4"), ("A1 rank=8", "a1_r8"), ("E1 (rank=16)", "e1"), ("A1 rank=32", "a1_r32"),
    ("A2 w_mirror=1", "a2_w1"), ("E1 (w_mirror=5)", "e1"), ("A2 w_mirror=10", "a2_w10"),
    ("A3 DAv2-Base", "a3_base"),
]


def _row_values(dirname: str) -> dict:
    path = RESULTS_DIR.parent / "runs" / dirname / "metrics.json"
    if not path.exists():
        return {}
    import json
    with open(path) as f:
        m = json.load(f)
    out = {}
    for ds in DATASETS:
        for ps in PIXEL_SETS:
            for metric in METRICS:
                key = f"{ds}_{ps}_{metric}"
                val = m.get(ds, {}).get(ps, {}).get(metric)
                out[key] = round(val, 4) if val is not None else ""
        planarity = m.get(ds, {}).get("planarity_mean_m")
        out[f"{ds}_planarity_mean_m"] = round(planarity, 4) if planarity is not None else ""
    return out


def _write_table(rows: list[tuple[str, str]], out_name: str, note: str = "") -> None:
    fieldnames = ["method"] + [f"{ds}_{ps}_{metric}" for ds in DATASETS for ps in PIXEL_SETS for metric in METRICS]
    fieldnames += [f"{ds}_planarity_mean_m" for ds in DATASETS]
    table_rows = []
    for label, dirname in rows:
        row = {"method": label, **_row_values(dirname)}
        table_rows.append(row)

    with open(RESULTS_DIR / f"{out_name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    lines = [f"| {' | '.join(fieldnames)} |", f"|{'---|' * len(fieldnames)}"]
    for row in table_rows:
        lines.append(f"| {' | '.join(str(row.get(k, '')) for k in fieldnames)} |")
    md = (f"{note}\n\n" if note else "") + "\n".join(lines) + "\n"
    (RESULTS_DIR / f"{out_name}.md").write_text(md)


def run(cfg: Config, force: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _write_table(MAIN_ROWS, "main_table",
                 note="B2 (legacy SAM) is omitted: its vendored prompt doesn't target mirrors (see Phase 2).")
    _write_table(ABLATION_ROWS, "ablation_table")
    logger.info("wrote results/main_table.{md,csv} and results/ablation_table.md")

    for fn in [plots.fig_teaser, plots.fig_method_overview, plots.fig_pseudolabels,
               plots.fig_qualitative, plots.fig_birdseye, plots.fig_main_results, plots.fig_tradeoff,
               plots.fig_training_curves, plots.fig_ablations, plots.fig_by_mirror_size, plots.fig_failures,
               plots.fig_phase9b_seeds, plots.fig_phase9b_absrel_distribution]:
        plt.close(fn())
        logger.info("figure: %s", fn.__name__)

    logger.info("report complete: results/ and results/figures/")
