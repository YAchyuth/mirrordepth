"""House rule (PLAN.md v2 section 2.1): `python -m mirrordepth study --study configs/study.yaml`
runs every experiment listed in that file, in order, in one Python process -- no shell loops, no
background jobs. Each entry names a config and the stages to run for it (its own DONE.json
stamps make every stage individually skippable/resumable, same as running stages one at a time).
"""
from __future__ import annotations

import logging

import yaml

from mirrordepth.config import REPO_ROOT, load_config
from mirrordepth.stages import run_stage
from mirrordepth.utils import setup_logging

logger = logging.getLogger("mirrordepth")


def run(study_path: str, force_stages: list[str]) -> None:
    path = REPO_ROOT / study_path if not study_path.startswith("/") else study_path
    with open(path) as f:
        entries = yaml.safe_load(f)

    for entry in entries:
        cfg = load_config(entry["config"])
        for stage in entry["stages"]:
            study_logger = setup_logging(stage, cfg)
            study_logger.info("=== study: %s / stage: %s ===", cfg.exp_name, stage)
            run_stage(stage, cfg, force=stage in force_stages)
    logger.info("study complete: %d experiments", len(entries))
