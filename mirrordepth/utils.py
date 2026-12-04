"""Logging setup and DONE.json stamping for resumable/idempotent stages."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from mirrordepth.config import REPO_ROOT, Config

_CONSOLE_CONFIGURED = False
_FILE_HANDLER: logging.FileHandler | None = None
_FILE_HANDLER_PATH: Path | None = None
_FMT = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")


def run_dir(cfg: Config) -> Path:
    d = REPO_ROOT / "runs" / cfg.exp_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(stage: str, cfg: Config) -> logging.Logger:
    """Console handler attached once per process. File handler points at the CURRENT
    experiment's runs/<exp>/log.txt and is swapped out (not just added to) whenever the target
    changes -- e.g. across experiments in a single `study` run -- so each experiment's log file
    actually only contains that experiment's lines, instead of every later experiment's output
    also landing in whichever experiment's log file was created first in the process."""
    global _CONSOLE_CONFIGURED, _FILE_HANDLER, _FILE_HANDLER_PATH
    logger = logging.getLogger("mirrordepth")
    logger.setLevel(logging.INFO)

    if not _CONSOLE_CONFIGURED:
        console = logging.StreamHandler()
        console.setFormatter(_FMT)
        logger.addHandler(console)
        _CONSOLE_CONFIGURED = True

    target = run_dir(cfg) / "log.txt"
    if target != _FILE_HANDLER_PATH:
        if _FILE_HANDLER is not None:
            logger.removeHandler(_FILE_HANDLER)
            _FILE_HANDLER.close()
        _FILE_HANDLER = logging.FileHandler(target)
        _FILE_HANDLER.setFormatter(_FMT)
        logger.addHandler(_FILE_HANDLER)
        _FILE_HANDLER_PATH = target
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
