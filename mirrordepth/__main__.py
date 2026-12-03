"""Entry point: python -m mirrordepth <stage> --config configs/default.yaml

Must be the very first thing that runs in the process: redirect every cache
directory into the repository before torch/transformers/matplotlib get a
chance to touch the user's home directory.
"""
import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_REPO_ROOT, ".cache", "hf"))
os.environ.setdefault("TORCH_HOME", os.path.join(_REPO_ROOT, ".cache", "torch"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_REPO_ROOT, ".cache", "mpl"))
os.environ.setdefault("TMPDIR", os.path.join(_REPO_ROOT, ".cache", "tmp"))
for _p in (os.environ["HF_HOME"], os.environ["TORCH_HOME"], os.environ["MPLCONFIGDIR"], os.environ["TMPDIR"]):
    os.makedirs(_p, exist_ok=True)

import argparse
import sys

from mirrordepth.utils import setup_logging

STAGES = ["data", "pseudolabel", "baselines", "train", "evaluate", "report"]


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m mirrordepth")
    parser.add_argument("stage", choices=STAGES + ["all"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="append", default=[], metavar="STAGE",
                         help="rerun STAGE even if its DONE.json stamp matches")
    args = parser.parse_args()

    from mirrordepth.config import load_config

    cfg = load_config(args.config)
    stages = STAGES if args.stage == "all" else [args.stage]

    for stage in stages:
        logger = setup_logging(stage, cfg)
        logger.info("=== stage: %s ===", stage)
        _run_stage(stage, cfg, force=stage in args.force)
    return 0


def _run_stage(stage: str, cfg, force: bool) -> None:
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
    else:
        raise ValueError(f"unknown stage: {stage}")


if __name__ == "__main__":
    sys.exit(main())
