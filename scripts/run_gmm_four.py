"""Run the four offline anomaly detectors with a separate calibration period."""
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.evaluation.gmm_four import run  # noqa: E402


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = ROOT / "configs/gmm_four.yaml"
    run(ROOT, yaml.safe_load(config.read_text(encoding="utf-8")))
