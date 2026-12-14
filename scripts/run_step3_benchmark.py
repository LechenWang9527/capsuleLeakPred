"""CLI for the read-only CU412 shadow benchmark."""

import argparse
import logging
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.evaluation.step3_benchmark import run_benchmark  # noqa: E402


def main() -> None:
    """Run the configured comparison and report online timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = yaml.safe_load(parser.parse_args().config.read_text(encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, encoding="utf-8")
    result = run_benchmark(config, ROOT, head.strip())
    logging.getLogger("step3").info("max_abs_diff=%g online=%s",
                                    result["max_abs_diff"], result["online"])


if __name__ == "__main__":
    main()
