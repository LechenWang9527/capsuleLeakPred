"""CLI entry point for the dual-machine online P4A leak detection and regime study."""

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

from capsule_leak_pred.evaluation.online_p4a import run_online_p4a_experiment  # noqa: E402

LOGGER = logging.getLogger("run_online_p4a")


def _configure_stdio_utf8() -> None:
    """Configure UTF-8 console streams without relying on shell environment prefixes."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except OSError:
                pass


def main() -> None:
    """Load YAML configuration and execute the six-group online P4A evaluation."""
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/online_p4a.yaml"),
        help="Path to the online_p4a YAML configuration file.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    result = run_online_p4a_experiment(cfg, PROJECT_ROOT)
    LOGGER.info("Exported online_p4a artifacts to %s", result["output_dir"])


if __name__ == "__main__":
    main()
