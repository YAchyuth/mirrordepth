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

from mirrordepth.stages import STAGES, run_stage
from mirrordepth.utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m mirrordepth")
    parser.add_argument("stage", choices=STAGES + ["all", "study"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--study", default="configs/study.yaml",
                         help="for stage=study: yaml listing which experiments/stages to run")
    parser.add_argument("--force", action="append", default=[], metavar="STAGE",
                         help="rerun STAGE even if its DONE.json stamp matches")
    args = parser.parse_args()

    if args.stage == "study":
        from mirrordepth import study
        study.run(args.study, force_stages=args.force)
        return 0

    from mirrordepth.config import load_config

    cfg = load_config(args.config)
    stages = STAGES if args.stage == "all" else [args.stage]

    for stage in stages:
        logger = setup_logging(stage, cfg)
        logger.info("=== stage: %s ===", stage)
        run_stage(stage, cfg, force=stage in args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
