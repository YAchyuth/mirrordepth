"""Phase 6 (and Phase 12's reduced re-cut): results/main_table.{md,csv},
results/main_table_nyu_excl7.{md,csv}, and every figure in PLAN.md section 7.1 (via plots.py, the
same functions the notebook calls).

Phase 12 note: the v1 ablation table/figure and the v1-era main-table rows (E1/E3/E4, from before
the step-based training fix) are gone -- Phase 10/11 never ran (Phase 9b found E1p didn't move
clearly away from B0, so the Phase 10 gate wasn't met), so there is no current ablation data to
report. The main table now reports exactly the experiments that exist: B0, B1, B1p, B1gt (single
deterministic runs) and E1c/E1p/E2 (Phase 9b's fixed-step, 3-seed protocol -- see
mirrordepth.analysis.MAIN_EXP_GROUPS).
"""
from __future__ import annotations

import csv
import logging

import matplotlib.pyplot as plt

from mirrordepth import analysis as A
from mirrordepth import plots
from mirrordepth.config import REPO_ROOT, Config

logger = logging.getLogger("mirrordepth")
RESULTS_DIR = REPO_ROOT / "results"

DATASETS = ["mirror3d_nyu", "booster"]
PIXEL_SETS = ["mirror", "non_mirror", "all"]
METRICS = ["AbsRel", "RMSE", "delta125", "delta105"]


def _row_values(dirnames: list[str]) -> dict:
    """Seed-mean of every metric across `dirnames` (a single-element list for the deterministic
    baselines). Also attaches, per dataset, the mirror-AbsRel seed std and a paired-bootstrap 95%
    CI vs B0 (seed-averaged-prediction CI for multi-seed rows, exactly Phase 9b's methodology --
    see plots.fig_phase9b_seeds -- not an average of per-seed CIs)."""
    out = {}
    for ds in DATASETS:
        for ps in PIXEL_SETS:
            for metric in METRICS:
                mean, _, vals = A.seed_mean_std(dirnames, ds, metric, pixel_set=ps)
                out[f"{ds}_{ps}_{metric}"] = round(mean, 4) if vals else ""
        planarity_vals = [v for v in (A.load_metrics_json(d).get(ds, {}).get("planarity_mean_m")
                                       for d in dirnames) if v is not None]
        out[f"{ds}_planarity_mean_m"] = round(sum(planarity_vals) / len(planarity_vals), 4) if planarity_vals else ""

        _, std, _ = A.seed_mean_std(dirnames, ds, "AbsRel", pixel_set="mirror")
        out[f"{ds}_mirror_AbsRel_seed_std"] = round(std, 4) if dirnames != ["B0"] else ""
        if dirnames == ["B0"]:
            out[f"{ds}_mirror_AbsRel_ci_lo"] = out[f"{ds}_mirror_AbsRel_ci_hi"] = out[f"{ds}_mirror_AbsRel_ci_clear"] = ""
            continue
        b0_vals = A.per_image_mirror_values("B0", ds, "test", "AbsRel")
        row_vals = (A.seed_averaged_per_image(dirnames, ds, "test") if len(dirnames) > 1 else
                    {sid: {"AbsRel": v} for sid, v in A.per_image_mirror_values(dirnames[0], ds, "test", "AbsRel").items()})
        row_vals = {sid: m["AbsRel"] for sid, m in row_vals.items()}
        boot = A.paired_bootstrap(row_vals, b0_vals)
        out[f"{ds}_mirror_AbsRel_ci_lo"] = round(boot["ci_lo"], 4)
        out[f"{ds}_mirror_AbsRel_ci_hi"] = round(boot["ci_hi"], 4)
        out[f"{ds}_mirror_AbsRel_ci_clear"] = boot["clear"]
    return out


def _write_main_table() -> None:
    extra_fields = [f"{ds}_mirror_AbsRel_{suffix}" for ds in DATASETS
                     for suffix in ("seed_std", "ci_lo", "ci_hi", "ci_clear")]
    fieldnames = (["method"] + [f"{ds}_{ps}_{metric}" for ds in DATASETS for ps in PIXEL_SETS for metric in METRICS]
                  + [f"{ds}_planarity_mean_m" for ds in DATASETS] + extra_fields)
    table_rows = [{"method": label, **_row_values(dirnames)} for label, dirnames in A.MAIN_EXP_GROUPS.items()]

    with open(RESULTS_DIR / "main_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    note = ("B2 (legacy SAM) is omitted: its vendored prompt doesn't target mirrors (see Phase 2). "
            "E1c/E1p/E2 are seed means (3 seeds, fixed-step protocol, see mirrordepth.analysis.MAIN_EXP_GROUPS); "
            "`_ci_lo`/`_ci_hi` are a paired-bootstrap 95% CI for mirror AbsRel vs B0, `_ci_clear` is true "
            "only when that CI excludes 0. B0 has no CI vs itself. mirror3d_nyu columns are the **test** "
            "split, all 55 images -- see main_table_nyu_excl7.md for the same rows with Phase 9c's flagged "
            "subset removed.")
    lines = [f"| {' | '.join(fieldnames)} |", f"|{'---|' * len(fieldnames)}"]
    for row in table_rows:
        lines.append(f"| {' | '.join(str(row.get(k, '')) for k in fieldnames)} |")
    (RESULTS_DIR / "main_table.md").write_text(f"{note}\n\n" + "\n".join(lines) + "\n")


def _write_nyu_excl7_table() -> None:
    """Phase 9c (results/phase9c_gt_audit.md s4i): the same 7 experiments' NYU-test mirror metrics
    with the 7 ratio<0.3 flagged images removed, so the headline NYU number can be read both ways."""
    ds = "mirror3d_nyu"
    fieldnames = ["method", "n_images"] + [f"mirror_{metric}" for metric in METRICS]
    table_rows = []
    for label, dirnames in A.MAIN_EXP_GROUPS.items():
        row = {"method": label}
        for metric in METRICS:
            if len(dirnames) > 1:
                seedavg = A.seed_averaged_per_image(dirnames, ds, "test")
                vals = {sid: m[metric] for sid, m in seedavg.items() if m["n_valid"] > 0}
            else:
                vals = A.per_image_mirror_values(dirnames[0], ds, "test", metric)
            kept = [v for sid, v in vals.items() if sid not in A.NYU_RATIO_LT_0_3_EXCLUDE]
            row[f"mirror_{metric}"] = round(sum(kept) / len(kept), 4) if kept else ""
            row["n_images"] = len(kept)
        table_rows.append(row)

    with open(RESULTS_DIR / "main_table_nyu_excl7.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    excluded = ",".join(sorted(A.NYU_RATIO_LT_0_3_EXCLUDE))
    note = (f"mirror3d_nyu test, with the {len(A.NYU_RATIO_LT_0_3_EXCLUDE)} images flagged in "
            f"results/phase9c_gt_audit.md (mask/ring GT depth ratio < 0.3) removed -- {excluded}.")
    lines = [f"| {' | '.join(fieldnames)} |", f"|{'---|' * len(fieldnames)}"]
    for row in table_rows:
        lines.append(f"| {' | '.join(str(row.get(k, '')) for k in fieldnames)} |")
    (RESULTS_DIR / "main_table_nyu_excl7.md").write_text(f"{note}\n\n" + "\n".join(lines) + "\n")


def run(cfg: Config, force: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _write_main_table()
    _write_nyu_excl7_table()
    logger.info("wrote results/main_table.{md,csv} and results/main_table_nyu_excl7.{md,csv}")

    for fn in [plots.fig_teaser, plots.fig_method_overview, plots.fig_pseudolabels,
               plots.fig_qualitative, plots.fig_birdseye, plots.fig_main_results, plots.fig_tradeoff,
               plots.fig_training_curves, plots.fig_by_mirror_size, plots.fig_failures,
               plots.fig_phase9b_seeds, plots.fig_phase9b_absrel_distribution]:
        plt.close(fn())
        logger.info("figure: %s", fn.__name__)

    logger.info("report complete: results/ and results/figures/")
