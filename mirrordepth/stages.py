"""Single-source-of-truth stage dispatch, shared by `python -m mirrordepth <stage>`
(__main__.py) and the `study` stage (study.py), so both go through the exact same code path.
"""
from __future__ import annotations

from mirrordepth.config import Config

STAGES = ["data", "pseudolabel", "baselines", "train", "evaluate", "report", "gt_audit"]


def run_stage(stage: str, cfg: Config, force: bool) -> None:
    if stage == "data":
        from mirrordepth import data
        data.run(cfg, force=force)
    elif stage == "pseudolabel":
        from mirrordepth import pseudolabel
        pseudolabel.run(cfg, force=force)
    elif stage == "baselines":
        from mirrordepth import evaluate
        evaluate.run_baselines(cfg, force=force)
    elif stage == "train":
        from mirrordepth import train
        train.run(cfg, force=force)
    elif stage == "evaluate":
        from mirrordepth import evaluate
        evaluate.run(cfg, force=force)
    elif stage == "report":
        from mirrordepth import report
        report.run(cfg, force=force)
    elif stage == "gt_audit":
        from mirrordepth import gt_audit
        gt_audit.run(cfg, force=force)
    else:
        raise ValueError(f"unknown stage: {stage}")
