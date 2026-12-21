"""Standardize CU308 raw Historian workbooks into interim Parquet tables and audit JSON."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.data.raw_io import (
    DEFAULT_PLANT_TIMEZONE,
    TAG_BARCODE,
    TAG_PRESSURE_SETPOINT,
    TAG_TEMP,
    TAG_VALVE,
    _sha256_file,
    load_fc60_labels,
    load_workcenter_channels,
)
from capsule_leak_pred.data.segmentation import (
    detect_complete_cycles,
    load_segmentation_config,
)


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _format_local_ms(t_sec: pd.Series, plant_timezone: str) -> pd.Series:
    dt = pd.to_datetime(t_sec.astype("float64"), unit="s", utc=True).dt.tz_convert(plant_timezone)
    return dt.dt.strftime("%Y-%m-%d %H:%M:%S.%f").str.slice(0, 23).astype("string")


def _verify_checksums(raw_dir: Path, chunk_bytes: int) -> dict[str, Any]:
    manifest = raw_dir / "CHECKSUMS.sha256"
    if not manifest.is_file():
        return {"present": False, "verified_files": 0, "all_matched": False}
    verified = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line in {manifest}: {stripped!r}")
        expected_sha, rel_name = parts[0].strip().lower(), parts[1].strip()
        target = raw_dir / rel_name
        if not target.is_file():
            raise FileNotFoundError(f"Checksum target missing: {rel_name}")
        actual_sha = _sha256_file(target, chunk_bytes).lower()
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}")
        verified += 1
    return {"present": True, "verified_files": verified, "all_matched": True}


def _channel_summary(
    frame: pd.DataFrame,
    *,
    tag: str,
    plant_timezone: str,
    gap_threshold_sec: float,
) -> dict[str, Any]:
    tz = ZoneInfo(plant_timezone)
    t_vals = frame["t_sec"].to_numpy(dtype=np.float64)
    diffs = np.diff(t_vals) if len(t_vals) > 1 else np.empty(0, dtype=np.float64)
    return {
        "rows": int(len(frame)),
        "t_start_local": datetime.fromtimestamp(float(t_vals[0]), tz=tz).strftime("%Y-%m-%d %H:%M:%S"),
        "t_end_local": datetime.fromtimestamp(float(t_vals[-1]), tz=tz).strftime("%Y-%m-%d %H:%M:%S"),
        "max_gap_sec": round(float(diffs.max()), 3) if diffs.size else 0.0,
        "gaps_gt_threshold": int((diffs > gap_threshold_sec).sum()) if diffs.size else 0,
        "val_dtype": str(frame["val"].dtype),
        "unique_nonempty_values": int(
            frame["val"].astype("string").str.strip().replace("", pd.NA).dropna().nunique()
        ) if tag == TAG_BARCODE else None,
    }


def _pulse_sample_stats(t_arr: np.ndarray, t_start: float, t_end: float) -> tuple[int, float]:
    lo = int(np.searchsorted(t_arr, t_start, side="left"))
    hi = int(np.searchsorted(t_arr, t_end, side="left"))
    count = max(0, hi - lo)
    if count <= 1:
        return count, float("nan")
    diffs = np.diff(t_arr[lo:hi])
    return count, round(float(diffs.max()), 3)


def prepare_cu308_interim(
    project_root: Path,
    *,
    cfg: Mapping[str, Any],
    force_rebuild_cache: bool = False,
) -> dict[str, Any]:
    """Verify CU308 workbooks, standardize channels to Parquet, index cycles, and audit FC60 matches."""
    workcenter = str(cfg.get("workcenter", "CU308")).strip().upper()
    raw_dir = _resolve(project_root, cfg["raw_dir"])
    cache_dir = _resolve(project_root, cfg["cache_dir"])
    output_dir = _resolve(project_root, cfg["output_dir"])
    labels_raw_dir = _resolve(project_root, cfg.get("labels_raw_dir", "data/raw"))
    labels_cfg = _load_yaml(_resolve(project_root, cfg.get("labels_config", "configs/data.yaml")))
    labels_cfg["cache_dir"] = str(_resolve(project_root, labels_cfg["cache_dir"]))
    seg_cfg = load_segmentation_config(_resolve(project_root, cfg.get("segmentation_config", "configs/segmentation.yaml")))

    chunk_bytes = int(cfg.get("hash_chunk_bytes", 1_048_576))
    plant_timezone = str(cfg.get("plant_timezone", DEFAULT_PLANT_TIMEZONE))
    engine = str(cfg.get("parquet_engine", "pyarrow"))
    compression = str(cfg.get("compression", "zstd"))
    boundary_tag = str(cfg.get("cycle_boundary_tag", TAG_PRESSURE_SETPOINT))
    missing_tags = list(cfg.get("missing_required_tags", []))

    checksum_info = _verify_checksums(raw_dir, chunk_bytes)
    ingestion_cfg = dict(cfg)
    ingestion_cfg["cache_dir"] = str(cache_dir)
    all_channels = load_workcenter_channels(raw_dir, cfg=ingestion_cfg, force_rebuild_cache=force_rebuild_cache)
    if workcenter not in all_channels:
        raise ValueError(f"Expected workcenter {workcenter!r} in telemetry, got {sorted(all_channels)}")
    channels = all_channels[workcenter]

    channels_out = output_dir / "channels"
    channels_out.mkdir(parents=True, exist_ok=True)
    channel_summaries: dict[str, Any] = {}
    gap_limit = float(seg_cfg["cycle_detection"]["max_recording_gap_in_pulse_sec"])
    for tag in cfg["target_tags"]:
        if tag not in channels:
            raise ValueError(f"Missing expected CU308 channel {tag!r}")
        df = channels[tag].copy()
        if not df["t_sec"].is_monotonic_increasing or df["t_sec"].duplicated().any():
            raise ValueError(f"Channel {tag!r} timestamps are not strictly monotonic unique")
        standardized = pd.DataFrame({
            "t_sec": df["t_sec"].astype("float64"),
            "dt_local": _format_local_ms(df["t_sec"], plant_timezone),
            "val": df["val"].astype("string") if tag == TAG_BARCODE else pd.to_numeric(df["val"], errors="raise").astype("float64"),
        })
        standardized.to_parquet(channels_out / f"{tag}.parquet", index=False, engine=engine, compression=compression)
        channel_summaries[tag] = _channel_summary(df, tag=tag, plant_timezone=plant_timezone, gap_threshold_sec=gap_limit)

    boundary_seg_cfg = copy.deepcopy(seg_cfg)
    boundary_seg_cfg["channels"]["pressure"] = boundary_tag
    if "boundary_max_gap_sec" in cfg:
        boundary_seg_cfg["cycle_detection"]["max_recording_gap_in_pulse_sec"] = float(cfg["boundary_max_gap_sec"])
    diagnostics: dict[str, int] = {}
    cycles = detect_complete_cycles(channels, boundary_seg_cfg, diagnostics=diagnostics)

    temp_t = channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    valve_t = channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    tz = ZoneInfo(plant_timezone)
    cycle_columns = [
        "meta_workcenter", "meta_barcode", "meta_cycle_idx",
        "meta_t_cure_start", "meta_t_cure_end", "meta_cycle_duration_sec", "meta_start_dt",
        "meta_prev_gap_sec", "meta_next_gap_sec",
        "meta_is_post_downtime", "meta_is_post_recording_break", "meta_has_next_tire",
        "temp_samples_in_pulse", "temp_max_gap_sec",
        "valve_samples_in_pulse", "valve_max_gap_sec",
        "cycle_boundary_source",
    ]
    cycle_rows = []
    for c in cycles:
        temp_n, temp_gap = _pulse_sample_stats(temp_t, c.t_cure_start, c.t_cure_end)
        valve_n, valve_gap = _pulse_sample_stats(valve_t, c.t_cure_start, c.t_cure_end)
        cycle_rows.append({
            "meta_workcenter": workcenter,
            "meta_barcode": str(c.barcode).strip(),
            "meta_cycle_idx": int(c.cycle_idx),
            "meta_t_cure_start": float(c.t_cure_start),
            "meta_t_cure_end": float(c.t_cure_end),
            "meta_cycle_duration_sec": float(c.cycle_duration_sec),
            "meta_start_dt": datetime.fromtimestamp(float(c.t_cure_start), tz=tz).strftime("%Y-%m-%d %H:%M:%S"),
            "meta_prev_gap_sec": c.prev_gap_sec,
            "meta_next_gap_sec": c.next_gap_sec,
            "meta_is_post_downtime": bool(c.is_post_downtime),
            "meta_is_post_recording_break": bool(c.is_post_recording_break),
            "meta_has_next_tire": bool(c.has_next_tire),
            "temp_samples_in_pulse": temp_n,
            "temp_max_gap_sec": temp_gap,
            "valve_samples_in_pulse": valve_n,
            "valve_max_gap_sec": valve_gap,
            "cycle_boundary_source": boundary_tag,
        })
    cycle_frame = pd.DataFrame(cycle_rows, columns=cycle_columns)
    cycle_frame["meta_workcenter"] = cycle_frame["meta_workcenter"].astype("string")
    cycle_frame["meta_barcode"] = cycle_frame["meta_barcode"].astype("string")
    cycle_frame["meta_start_dt"] = cycle_frame["meta_start_dt"].astype("string")
    cycle_frame["cycle_boundary_source"] = cycle_frame["cycle_boundary_source"].astype("string")

    all_labels = load_fc60_labels(labels_raw_dir, cfg=labels_cfg)
    wc_labels = all_labels.loc[all_labels["meta_workcenter"] == workcenter].copy()
    if wc_labels[["meta_workcenter", "meta_barcode"]].duplicated().any():
        raise ValueError("Duplicate CU308 keys in FC60 labels")

    cycle_merged = cycle_frame.merge(
        wc_labels[["meta_barcode", "fc60_class", "fc60_grade", "target_leak"]],
        on="meta_barcode",
        how="left",
        validate="one_to_one",
    )
    cycle_merged["meta_qc_class"] = cycle_merged["fc60_class"].fillna("UNMATCHED_NORMAL").astype("string")
    cycle_merged["meta_qc_grade"] = cycle_merged["fc60_grade"].astype("string")
    cycle_merged["target_leak"] = cycle_merged["target_leak"].fillna(0).astype("int8")
    cycle_merged = cycle_merged.drop(columns=["fc60_class", "fc60_grade"])
    cycle_merged.to_parquet(output_dir / "cu308_cycle_index.parquet", index=False, engine=engine, compression=compression)

    raw_bc_set = set(channels[TAG_BARCODE]["val"].astype("string").str.strip()) - {""}
    cycle_dt_map = dict(zip(cycle_merged["meta_barcode"], cycle_merged["meta_start_dt"], strict=True))
    wc_labels_out = wc_labels.copy()
    wc_labels_out["in_raw_barcode_stream"] = wc_labels_out["meta_barcode"].isin(raw_bc_set)
    wc_labels_out["in_complete_cycle_index"] = wc_labels_out["meta_barcode"].isin(cycle_dt_map)
    wc_labels_out["cycle_start_dt"] = wc_labels_out["meta_barcode"].map(cycle_dt_map).astype("string")
    wc_labels_out.to_parquet(output_dir / "cu308_fc60_labels.parquet", index=False, engine=engine, compression=compression)

    matched_events = wc_labels_out.loc[wc_labels_out["in_complete_cycle_index"], "cycle_start_dt"].sort_values().tolist()
    audit = {
        "workcenter": workcenter,
        "checksums": checksum_info,
        "schema_gap": {
            "missing_required_tags": missing_tags,
            "cycle_boundary_substitute": boundary_tag,
            "note": (
                "PressureInBladder_Setpoint is PLC target pressure, usable for cycle/stage timing only; "
                "do not alias as PressureInBladder_Actual or evaluate pressure-drop leak rules on Setpoint."
            ),
        },
        "channels": channel_summaries,
        "cycle_detection": {
            **{k: int(v) for k, v in diagnostics.items()},
            "retained_cycles": int(len(cycle_merged)),
            "zero_temp_cycles": int((cycle_merged["temp_samples_in_pulse"] == 0).sum()),
            "zero_valve_cycles": int((cycle_merged["valve_samples_in_pulse"] == 0).sum()),
            "min_temp_samples_in_pulse": int(cycle_merged["temp_samples_in_pulse"].min()) if not cycle_merged.empty else 0,
            "min_valve_samples_in_pulse": int(cycle_merged["valve_samples_in_pulse"].min()) if not cycle_merged.empty else 0,
        },
        "labels": {
            "fc60_total_rows": int(len(wc_labels_out)),
            "class_counts": {str(k): int(v) for k, v in wc_labels_out["fc60_class"].value_counts().sort_index().items()},
            "matched_in_raw_barcode_stream": int(wc_labels_out["in_raw_barcode_stream"].sum()),
            "matched_in_complete_cycles": int(wc_labels_out["in_complete_cycle_index"].sum()),
            "unmatched_count": int((~wc_labels_out["in_complete_cycle_index"]).sum()),
            "matched_cycle_start_dts": matched_events,
        },
    }
    audit_path = output_dir / "cu308_inventory_audit.json"
    with audit_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return audit
