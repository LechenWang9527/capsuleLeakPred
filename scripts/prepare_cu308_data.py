"""Standardize CU308 raw workbooks into clean interim Parquet channels and cycle index."""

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

from capsule_leak_pred.data.cu308_prep import prepare_cu308_interim  # noqa: E402

LOGGER = logging.getLogger("prepare_cu308_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/data_cu308.yaml",
        help="Path to the CU308 data configuration YAML.",
    )
    parser.add_argument(
        "--force-rebuild-cache",
        action="store_true",
        help="Rebuild the CU308 channel Parquet cache before exporting standardized tables.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    audit = prepare_cu308_interim(PROJECT_ROOT, cfg=cfg, force_rebuild_cache=args.force_rebuild_cache)
    LOGGER.info(
        "Prepared CU308 interim outputs: workcenter=%s cycles=%d fc60_matched=%d/%d missing=%s",
        audit["workcenter"],
        audit["cycle_detection"]["retained_cycles"],
        audit["labels"]["matched_in_complete_cycles"],
        audit["labels"]["fc60_total_rows"],
        ",".join(audit["schema_gap"]["missing_required_tags"]),
    )


if __name__ == "__main__":
    main()
