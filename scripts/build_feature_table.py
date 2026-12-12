"""Build the causal CU412 wide feature table and anonymized schema/audit files."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.data import load_dataset_inputs, load_segmentation_config  # noqa: E402
from capsule_leak_pred.features import assemble_feature_table  # noqa: E402

LOGGER = logging.getLogger("build_feature_table")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def build(force_rebuild_cache: bool = False) -> tuple[int, float, float]:
    """Run recursive ingestion, causal feature extraction, and artifact publication."""
    data_cfg = _load_yaml(PROJECT_ROOT / "configs" / "data.yaml")
    feature_cfg = _load_yaml(PROJECT_ROOT / "configs" / "features.yaml")
    segmentation_cfg = load_segmentation_config(PROJECT_ROOT / "configs" / "segmentation.yaml")

    started = perf_counter()
    ingestion_started = perf_counter()
    workcenter_channels, labels, ingestion_audit = load_dataset_inputs(
        PROJECT_ROOT / str(data_cfg["raw_dir"]),
        cfg=data_cfg,
        force_rebuild_cache=force_rebuild_cache,
    )
    ingestion_seconds = perf_counter() - ingestion_started

    feature_started = perf_counter()
    frame, schema, audit = assemble_feature_table(
        workcenter_channels,
        labels,
        segmentation_cfg=segmentation_cfg,
        feature_cfg=feature_cfg,
        ingestion_audit=ingestion_audit,
    )
    feature_seconds = perf_counter() - feature_started

    parquet_path = PROJECT_ROOT / str(feature_cfg["outputs"]["parquet"])
    schema_path = PROJECT_ROOT / str(feature_cfg["outputs"]["schema_json"])
    audit_path = PROJECT_ROOT / str(feature_cfg["outputs"]["audit_json"])
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(
        parquet_path,
        index=False,
        engine=str(feature_cfg["outputs"]["parquet_engine"]),
        compression=str(feature_cfg["outputs"]["compression"]),
    )
    _write_json(schema_path, schema)
    total_seconds = perf_counter() - started
    audit["timings_seconds"] = {
        "ingestion": ingestion_seconds,
        "feature_table": feature_seconds,
        "total_before_audit_write": total_seconds,
    }
    audit["cache_hit"] = bool(ingestion_audit["cache_hit"])
    _write_json(audit_path, audit)
    LOGGER.info(
        "Built rows=%d columns=%d cache_hit=%s ingestion_seconds=%.3f feature_seconds=%.3f total_seconds=%.3f",
        len(frame),
        len(frame.columns),
        bool(ingestion_audit["cache_hit"]),
        ingestion_seconds,
        feature_seconds,
        total_seconds,
    )
    return len(frame), ingestion_seconds, total_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-rebuild-cache",
        action="store_true",
        help="Rebuild the telemetry Parquet cache before generating features.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    build(force_rebuild_cache=args.force_rebuild_cache)


if __name__ == "__main__":
    main()
