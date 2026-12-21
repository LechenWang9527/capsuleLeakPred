"""CLI entry point for the frozen CU308 six-method and cross-machine transfer benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.cu308_benchmark import (  # noqa: E402
    run_evaluate_stage,
    run_fit_stage,
)

LOGGER = logging.getLogger("run_cu308_benchmark")


def _configure_stdio_utf8() -> None:
    """Ensure UTF-8 console output on Windows without relying on external env prefixes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except OSError:
                pass


def main() -> None:
    """Run either the fit/freeze stage or the read-only evaluate stage."""
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the CU308 benchmark YAML configuration file.",
    )
    parser.add_argument(
        "--stage",
        choices=("fit", "evaluate"),
        required=True,
        help="Pipeline stage to execute: 'fit' (freeze on dev) or 'evaluate' (read-only replay).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if args.stage == "fit":
        result = run_fit_stage(cfg, PROJECT_ROOT)
        LOGGER.info("Completed fit stage: run_dir=%s", result["run_dir"])
    else:
        result = run_evaluate_stage(cfg, PROJECT_ROOT)
        LOGGER.info(
            "Completed evaluate stage: output_dir=%s qualified_primary=%s",
            result["output_dir"],
            result["primary_online_qualified_ranking"],
        )


if __name__ == "__main__":
    main()
