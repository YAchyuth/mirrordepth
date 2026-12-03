"""YAML config loading, config hashing (for DONE.json stamps), and seeding."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _to_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def _to_dict(obj: Any) -> Any:
    if isinstance(obj, SimpleNamespace):
        return {k: _to_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, list):
        return [_to_dict(v) for v in obj]
    return obj


class Config(SimpleNamespace):
    """Attribute-style access to the parsed YAML, plus a stable hash."""

    def to_dict(self) -> dict:
        return _to_dict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = Config(**{k: _to_namespace(v) for k, v in raw.items()})
    if not hasattr(cfg, "exp_name"):
        cfg.exp_name = path.stem
    return cfg


def seed_everything(seed: int, logger=None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    if logger is not None:
        logger.info("seed set to %d", seed)
