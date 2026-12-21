"""Extract and plot the four-machine candidate cohort."""
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from capsule_leak_pred.evaluation import batch_candidates as batch

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = yaml.safe_load((ROOT / "configs/batch_candidates.yaml").read_text(encoding="utf-8"))
    batch.run(ROOT, cfg)
