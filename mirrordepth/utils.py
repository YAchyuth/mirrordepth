"""Logging setup and DONE.json stamping for resumable/idempotent stages."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from mirrordepth.config import REPO_ROOT, Config

_CONFIGURED_LOGGERS: set[str] = set()


def run_dir(cfg: Config) -> Path:
    d = REPO_ROOT / "runs" / cfg.exp_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(stage: str, cfg: Config) -> logging.Logger:
    logger = logging.getLogger("mirrordepth")
    if "mirrordepth" not in _CONFIGURED_LOGGERS:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(console)

        file_handler = logging.FileHandler(run_dir(cfg) / "log.txt")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

        _CONFIGURED_LOGGERS.add("mirrordepth")
    return logger


def stamp_path(stage_dir: Path) -> Path:
    return stage_dir / "DONE.json"


def is_stamped(stage_dir: Path, config_hash: str) -> bool:
    p = stamp_path(stage_dir)
    if not p.exists():
        return False
    try:
        stamp = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return stamp.get("config_hash") == config_hash


def write_stamp(stage_dir: Path, config_hash: str, extra: dict[str, Any] | None = None) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    stamp = {
        "config_hash": config_hash,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **(extra or {}),
    }
    stamp_path(stage_dir).write_text(json.dumps(stamp, indent=2))
