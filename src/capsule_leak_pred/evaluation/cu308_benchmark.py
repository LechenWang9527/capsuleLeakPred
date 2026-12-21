"""End-to-end frozen benchmark pipeline, audits, and figures for CU308 leak detection."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import re
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow
import pymupdf
import yaml

from ..data.raw_io import (
    TAG_BARCODE,
    TAG_PRESSURE,
    TAG_PRESSURE_SETPOINT,
    TAG_TEMP,
    TAG_VALVE,
    _read_channel_cache,
)
from ..models.cu308_online import (
    CycleTelemetry,
    OnlineDecision,
    calibrate_order_stat_threshold,
    combine_with_a_valve,
    extract_cycle_telemetry,
    extract_setpoint_stage_features,
    fit_cu412_transfer_envelope,
    fit_gmm_4d,
    fit_method_c,
    fit_method_e,
    fit_online_envelope,
    group_positive_events,
    replay_method_c,
    score_cycle_e_and_f,
    score_gmm_4d,
    score_method_a,
    score_method_b,
    score_method_t,
    wilson_ci,
)
from .step2_figures import _render_svg_to_png, _svg_header

LOGGER = logging.getLogger(__name__)

METHOD_ROLES: dict[str, tuple[str, bool]] = {
    "A": ("primary_online", True),
    "B": ("primary_online", True),
    "C10": ("primary_online", True),
    "E": ("primary_online", True),
    "F": ("primary_online", True),
    "A_temp": ("temp_baseline", True),
    "B_temp": ("temp_baseline", True),
    "C5": ("sensitivity", True),
    "C20": ("sensitivity", True),
    "D": ("offline", False),
    "T": ("transfer", True),
    "C10_plus_A_valve": ("appendix_plus_valve", True),
    "E_plus_A_valve": ("appendix_plus_valve", True),
    "F_plus_A_valve": ("appendix_plus_valve", True),
}

METHOD_ORDER: tuple[str, ...] = tuple(METHOD_ROLES.keys())


def _resolve(root: Path, rel_or_abs: str | Path) -> Path:
    path = Path(rel_or_abs)
    return path if path.is_absolute() else root / path


def _sha256_file(path: Path, chunk_bytes: int = 1_048_576) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_git_head(root: Path) -> str:
    """Resolve current Git HEAD commit SHA directly from .git metadata without shelling out."""
    git_dir = root / ".git"
    head_path = git_dir / "HEAD"
    if not head_path.is_file():
        return "UNKNOWN"
    content = head_path.read_text(encoding="utf-8").strip()
    if not content.startswith("ref:"):
        return content
    ref_name = content.split(":", 1)[1].strip()
    ref_file = git_dir / ref_name
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("^"):
                continue
            parts = stripped.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip() == ref_name:
                return parts[0].strip()
    return "UNKNOWN"


def _hash_source_files(root: Path) -> dict[str, str]:
    """Hash repository source and config files for reproducibility tracking."""
    hashes: dict[str, str] = {}
    for folder in ("configs", "src", "scripts", "tests"):
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*"), key=lambda p: p.as_posix().casefold()):
            if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".yml"}:
                rel = path.relative_to(root).as_posix()
                hashes[rel] = _sha256_file(path)
    return hashes


def _read_active_cache_readonly(cache_dir: Path, workcenter: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load the active channel cache generation strictly read-only."""
    current_path = cache_dir / "CURRENT"
    if not current_path.is_file():
        raise FileNotFoundError(f"Missing cache CURRENT pointer: {current_path}")
    generation = current_path.read_text(encoding="utf-8").strip()
    manifest_path = cache_dir / generation / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cache manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded = _read_channel_cache(cache_dir, manifest["cache_key_sha256"])
    if loaded is None:
        raise RuntimeError(f"Failed read-only validation of channel cache at {cache_dir}")
    all_channels, verified_manifest = loaded
    if workcenter not in all_channels:
        raise KeyError(f"Workcenter {workcenter!r} not present in cache {cache_dir}")
    return all_channels[workcenter], verified_manifest


def compute_input_fingerprints(cfg: Mapping[str, Any], root: Path) -> dict[str, str]:
    """Compute SHA-256 fingerprints of all read-only input metadata and caches."""
    inp = cfg["inputs"]
    cu308_cache = _resolve(root, inp["cu308_channels_cache"])
    cu308_gen = (cu308_cache / "CURRENT").read_text(encoding="utf-8").strip()
    cu412_cache = _resolve(root, inp["cu412_channels_cache"])
    cu412_gen = (cu412_cache / "CURRENT").read_text(encoding="utf-8").strip()

    paths = {
        "cu308_data_config": _resolve(root, inp["cu308_data_config"]),
        "cu308_inventory_audit": _resolve(root, inp["cu308_inventory_audit"]),
        "cu308_cycle_index": _resolve(root, inp["cu308_cycle_index"]),
        "cu308_fc60_labels": _resolve(root, inp["cu308_fc60_labels"]),
        "cu308_cache_current": cu308_cache / "CURRENT",
        "cu308_cache_manifest": cu308_cache / cu308_gen / "manifest.json",
        "cu412_step3_config": _resolve(root, inp["cu412_step3_config"]),
        "cu412_features_parquet": _resolve(root, inp["cu412_features_parquet"]),
        "cu412_cache_current": cu412_cache / "CURRENT",
        "cu412_cache_manifest": cu412_cache / cu412_gen / "manifest.json",
    }
    fingerprints = {key: _sha256_file(path) for key, path in paths.items()}
    fingerprints["cu308_cache_generation"] = cu308_gen
    fingerprints["cu412_cache_generation"] = cu412_gen
    return fingerprints


def _numeric_summary(arr: np.ndarray) -> dict[str, float]:
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {"min": float("nan"), "p05": float("nan"), "median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "min": float(np.min(fin)),
        "p05": float(np.quantile(fin, 0.05)),
        "median": float(np.median(fin)),
        "p95": float(np.quantile(fin, 0.95)),
        "max": float(np.max(fin)),
    }


def _audit_channels(channels: Mapping[str, pd.DataFrame], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Check strict monotonicity, uniqueness, finite numeric values, ranges, and gaps."""
    max_hold = float(cfg["replay"]["max_hold_sec"])
    break_gap = float(cfg["replay"]["recording_break_gap_sec"])
    if TAG_PRESSURE in channels:
        raise ValueError("Unexpected PressureInBladder_Actual channel present in CU308 telemetry")
    out: dict[str, Any] = {}
    for tag in (TAG_TEMP, TAG_VALVE, TAG_PRESSURE_SETPOINT):
        if tag not in channels:
            raise ValueError(f"Missing required CU308 channel: {tag}")
        df = channels[tag]
        t_arr = df["t_sec"].to_numpy(dtype=np.float64)
        v_arr = df["val"].to_numpy(dtype=np.float64)
        if len(t_arr) < 2:
            raise ValueError(f"Channel {tag} has fewer than 2 observations")
        diffs = np.diff(t_arr)
        is_strictly_asc = bool(np.all(diffs > 0.0))
        dup_count = int(np.sum(diffs == 0.0))
        non_finite = int(np.sum(~np.isfinite(v_arr)))
        if not is_strictly_asc or non_finite > 0:
            raise ValueError(
                f"Channel integrity failure for {tag}: strictly_asc={is_strictly_asc}, "
                f"duplicates={dup_count}, non_finite={non_finite}"
            )
        out[tag] = {
            "rows": int(len(t_arr)),
            "strictly_ascending": is_strictly_asc,
            "duplicate_timestamps": dup_count,
            "non_finite_values": non_finite,
            "value_summary": _numeric_summary(v_arr),
            "dt_median_sec": float(np.median(diffs)),
            "dt_p95_sec": float(np.quantile(diffs, 0.95)),
            "dt_max_sec": float(np.max(diffs)),
            "gaps_gt_60s": int(np.sum(diffs > max_hold)),
            "gaps_gt_120s": int(np.sum(diffs > break_gap)),
        }
    return out


def _load_and_audit_cu308(
    cfg: Mapping[str, Any],
    root: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any], set[str]]:
    """Load CU308 cycle index, FC60 labels, inventory audit, and read-only channels."""
    inp = cfg["inputs"]
    exp = cfg["audit_expectations"]
    tz_name = str(cfg["split"]["plant_timezone"])
    tz = ZoneInfo(tz_name)

    inv_audit = json.loads(_resolve(root, inp["cu308_inventory_audit"]).read_text(encoding="utf-8"))
    if not inv_audit.get("checksums", {}).get("all_matched"):
        raise ValueError("CU308 raw checksum verification is not matched in inventory audit")
    if int(inv_audit["checksums"]["verified_files"]) != int(exp["checksum_verified_files"]):
        raise ValueError(
            f"Expected {exp['checksum_verified_files']} verified checksums, "
            f"got {inv_audit['checksums']['verified_files']}"
        )

    cycles_df = pd.read_parquet(_resolve(root, inp["cu308_cycle_index"])).copy()
    fc60_df = pd.read_parquet(_resolve(root, inp["cu308_fc60_labels"])).copy()
    channels, cache_manifest = _read_active_cache_readonly(
        _resolve(root, inp["cu308_channels_cache"]),
        str(inp["cu308_workcenter"]),
    )

    # Parse meta_start_dt strictly in Asia/Singapore and sort chronologically.
    cycles_df["_start_dt_tz"] = pd.to_datetime(cycles_df["meta_start_dt"], format="%Y-%m-%d %H:%M:%S").dt.tz_localize(tz)
    cycles_df = cycles_df.sort_values(
        ["_start_dt_tz", "meta_t_cure_start", "meta_cycle_idx"], kind="mergesort"
    ).reset_index(drop=True)

    # Verify timestamp monotonicity and consistency between meta_start_dt and meta_t_cure_start.
    if not cycles_df["meta_t_cure_start"].is_monotonic_increasing:
        raise ValueError("meta_t_cure_start is not monotonic after sorting by meta_start_dt")
    start_from_epoch = pd.to_datetime(cycles_df["meta_t_cure_start"], unit="s", utc=True).dt.tz_convert(tz)
    max_dt_diff_sec = float((start_from_epoch - cycles_df["_start_dt_tz"]).abs().dt.total_seconds().max())
    if max_dt_diff_sec >= 1.0:
        raise ValueError(f"meta_start_dt disagrees with meta_t_cure_start by {max_dt_diff_sec:.3f}s")

    # Verify counts and one-to-one barcode alignment (barcodes kept only for privacy verification).
    total_cycles = int(len(cycles_df))
    pos_mask = cycles_df["target_leak"].astype(int) == 1
    pos_count = int(pos_mask.sum())
    norm_count = int((~pos_mask).sum())
    x_class_count = int((cycles_df["meta_qc_class"].astype(str) == "X/").sum())
    if total_cycles != int(exp["retained_cycles"]) or norm_count != int(exp["normal_cycles"]) or pos_count != int(exp["positive_cycles"]):
        raise ValueError(
            f"Cycle counts mismatch: total={total_cycles}, normal={norm_count}, pos={pos_count}"
        )
    if x_class_count != pos_count:
        raise ValueError(f"X/ class count ({x_class_count}) != positive target_leak count ({pos_count})")

    barcodes_cycles = cycles_df["meta_barcode"].astype(str).str.strip()
    if barcodes_cycles.duplicated().any():
        raise ValueError("Duplicate meta_barcode found in cu308_cycle_index")
    barcodes_fc60 = fc60_df["meta_barcode"].astype(str).str.strip()
    if barcodes_fc60.duplicated().any():
        raise ValueError("Duplicate meta_barcode found in cu308_fc60_labels")

    matched_fc60 = fc60_df[fc60_df["in_complete_cycle_index"].astype(bool)]
    unmatched_fc60 = fc60_df[~fc60_df["in_complete_cycle_index"].astype(bool)]
    if (
        len(fc60_df) != int(exp["fc60_total_rows"])
        or len(matched_fc60) != int(exp["fc60_matched_rows"])
        or len(unmatched_fc60) != int(exp["fc60_unmatched_rows"])
    ):
        raise ValueError(
            f"FC60 counts mismatch: total={len(fc60_df)}, matched={len(matched_fc60)}, unmatched={len(unmatched_fc60)}"
        )
    if set(matched_fc60["meta_barcode"].astype(str).str.strip()) != set(barcodes_cycles[pos_mask]):
        raise ValueError("One-to-one barcode mismatch between cu308_cycle_index positives and FC60 matched rows")

    # Collect raw barcodes solely for post-export privacy assertions, then drop from working table.
    forbidden_barcodes = set(barcodes_cycles.tolist()) | set(barcodes_fc60.tolist())
    forbidden_barcodes.discard("")
    cycles_clean = cycles_df.drop(columns=["meta_barcode"]).copy()
    cycles_clean["anon_cycle_idx"] = cycles_clean["meta_cycle_idx"].astype(int)

    # Group positive cycles into events by > 6h inter-cycle gap.
    pos_indices = cycles_clean.index[pos_mask].tolist()
    pos_starts = cycles_clean.loc[pos_mask, "meta_t_cure_start"].to_numpy(dtype=np.float64)
    event_ids_list = group_positive_events(pos_starts.tolist(), max_gap_sec=float(exp["event_gap_sec"]))
    cycles_clean["event_id"] = 0
    for idx_row, eid in zip(pos_indices, event_ids_list, strict=True):
        cycles_clean.loc[idx_row, "event_id"] = int(eid)
    n_events = int(max(event_ids_list)) if event_ids_list else 0
    pos_gaps_hours = [
        round(float((pos_starts[i] - pos_starts[i - 1]) / 3600.0), 2)
        for i in range(1, len(pos_starts))
    ]

    channel_audit = _audit_channels(channels, cfg)

    audit = {
        "checksums_verified_files": int(inv_audit["checksums"]["verified_files"]),
        "checksums_all_matched": bool(inv_audit["checksums"]["all_matched"]),
        "cache_complete": bool(cache_manifest.get("complete")),
        "cache_parser_version": str(cache_manifest.get("parser_version", "")),
        "cache_plant_timezone": str(cache_manifest.get("plant_timezone", "")),
        "retained_cycles": total_cycles,
        "normal_cycles": norm_count,
        "positive_cycles": pos_count,
        "positive_events_6h_rule": n_events,
        "positive_inter_event_gaps_hours": pos_gaps_hours,
        "fc60_total_rows": int(len(fc60_df)),
        "fc60_matched_rows": int(len(matched_fc60)),
        "fc60_unmatched_rows": int(len(unmatched_fc60)),
        "fc60_unmatched_in_raw_stream": int(unmatched_fc60["in_raw_barcode_stream"].astype(bool).sum()),
        "fc60_columns": [str(c) for c in fc60_df.columns],
        "one_to_one_barcode_match_verified": True,
        "max_start_dt_vs_epoch_diff_sec": round(max_dt_diff_sec, 6),
        "cycle_boundary_sources": sorted(cycles_clean["cycle_boundary_source"].astype(str).unique().tolist()),
        "channels": channel_audit,
    }
    return cycles_clean, channels, audit, forbidden_barcodes


def split_cu308_cycles(
    cycles: pd.DataFrame,
    cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign fit / cal / eval splits by Asia/Singapore meta_start_dt and verify boundary integrity."""
    sp = cfg["split"]
    tz = ZoneInfo(str(sp["plant_timezone"]))
    start_ts = pd.Timestamp(str(sp["start_date"]), tz=tz)
    eval_ts = pd.Timestamp(str(sp["eval_start_date"]), tz=tz)
    end_ts = pd.Timestamp(str(sp["end_date"]), tz=tz)

    dt_col = cycles["_start_dt_tz"]
    if not ((dt_col >= start_ts) & (dt_col < end_ts)).all():
        raise ValueError("Cycles found outside configured left-closed right-open range")

    dev_mask = (dt_col >= start_ts) & (dt_col < eval_ts)
    eval_mask = (dt_col >= eval_ts) & (dt_col < end_ts)
    dev_indices = np.flatnonzero(dev_mask.to_numpy())
    eval_indices = np.flatnonzero(eval_mask.to_numpy())

    fit_n = int(sp["fit_count"])
    cal_n = int(sp["cal_count"])
    eval_n = int(sp["eval_count"])
    if len(dev_indices) != fit_n + cal_n or len(eval_indices) != eval_n:
        raise ValueError(
            f"Split count mismatch: dev={len(dev_indices)} (expected {fit_n + cal_n}), "
            f"eval={len(eval_indices)} (expected {eval_n})"
        )

    split_labels = np.full(len(cycles), "", dtype=object)
    split_labels[dev_indices[:fit_n]] = "fit"
    split_labels[dev_indices[fit_n:]] = "cal"
    split_labels[eval_indices] = "eval"
    out = cycles.copy()
    out["split"] = split_labels

    fit_df = out[out["split"] == "fit"]
    cal_df = out[out["split"] == "cal"]
    eval_df = out[out["split"] == "eval"]

    if int(fit_df["target_leak"].sum()) != 0 or int(cal_df["target_leak"].sum()) != 0:
        raise ValueError("Non-zero positive labels detected in fit or calibration period")

    eval_cutoff_epoch = float(eval_ts.timestamp())
    fit_max_end = float(fit_df["meta_t_cure_end"].max())
    cal_min_start = float(cal_df["meta_t_cure_start"].min())
    cal_max_end = float(cal_df["meta_t_cure_end"].max())
    eval_min_start = float(eval_df["meta_t_cure_start"].min())

    if fit_max_end > cal_min_start or fit_max_end >= eval_cutoff_epoch:
        raise ValueError(
            f"Fit cycle crosses split boundary: fit_max_end={fit_max_end}, "
            f"cal_min_start={cal_min_start}, eval_cutoff={eval_cutoff_epoch}"
        )
    if cal_max_end > eval_min_start:
        raise ValueError(
            f"Calibration cycle overlaps first evaluation cycle: cal_max_end={cal_max_end}, "
            f"eval_min_start={eval_min_start}"
        )
    cal_crosses_midnight = int((cal_df["meta_t_cure_end"] >= eval_cutoff_epoch).sum())

    split_info = {
        "fit_count": int(len(fit_df)),
        "cal_count": int(len(cal_df)),
        "eval_count": int(len(eval_df)),
        "eval_normal_count": int((eval_df["target_leak"] == 0).sum()),
        "eval_positive_cycles": int((eval_df["target_leak"] == 1).sum()),
        "eval_positive_events": int(eval_df.loc[eval_df["target_leak"] == 1, "event_id"].nunique()),
        "dev_positive_count": int(fit_df["target_leak"].sum() + cal_df["target_leak"].sum()),
        "fit_start_dt_min": str(fit_df["meta_start_dt"].iloc[0]),
        "fit_start_dt_max": str(fit_df["meta_start_dt"].iloc[-1]),
        "cal_start_dt_min": str(cal_df["meta_start_dt"].iloc[0]),
        "cal_start_dt_max": str(cal_df["meta_start_dt"].iloc[-1]),
        "eval_start_dt_min": str(eval_df["meta_start_dt"].iloc[0]),
        "eval_start_dt_max": str(eval_df["meta_start_dt"].iloc[-1]),
        "fit_max_end_before_cal_start_sec": round(cal_min_start - fit_max_end, 3),
        "cal_max_end_before_eval_start_sec": round(eval_min_start - cal_max_end, 3),
        "cal_cycles_ending_after_eval_midnight": cal_crosses_midnight,
    }
    return out, split_info


def _slice_channels_before(channels: Mapping[str, pd.DataFrame], max_t_sec: float) -> dict[str, pd.DataFrame]:
    """Slice all channel tables strictly to timestamps <= max_t_sec to prevent test leakage."""
    sliced: dict[str, pd.DataFrame] = {}
    for tag, df in channels.items():
        sliced[tag] = df.loc[df["t_sec"] <= float(max_t_sec)].reset_index(drop=True)
    return sliced


def _audit_cycle_start_and_comparability(
    fit_df: pd.DataFrame,
    fit_telemetry: Sequence[CycleTelemetry],
    cu308_dev_channels: Mapping[str, pd.DataFrame],
    cu412_transfer: Mapping[str, Any],
    cu412_nov_df: pd.DataFrame,
    cu412_channels: Mapping[str, pd.DataFrame],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit CU308 cure-start observability and CU412-vs-CU308 cross-machine comparability."""
    # 1. Check Setpoint value immediately before and at t_cure_start, plus barcode arrival offset.
    sp_t = cu308_dev_channels[TAG_PRESSURE_SETPOINT]["t_sec"].to_numpy(dtype=np.float64)
    sp_v = cu308_dev_channels[TAG_PRESSURE_SETPOINT]["val"].to_numpy(dtype=np.float64)
    bc_t = cu308_dev_channels[TAG_BARCODE]["t_sec"].to_numpy(dtype=np.float64) if TAG_BARCODE in cu308_dev_channels else np.empty(0)

    sp_before_list: list[float] = []
    sp_at_list: list[float] = []
    bc_offsets: list[float] = []
    for t_start in fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64):
        idx_at = int(np.searchsorted(sp_t, t_start, side="right")) - 1
        idx_prev = int(np.searchsorted(sp_t, t_start - 1e-6, side="right")) - 1
        if idx_at >= 0:
            sp_at_list.append(float(sp_v[idx_at]))
        if idx_prev >= 0:
            sp_before_list.append(float(sp_v[idx_prev]))
        if len(bc_t) > 0:
            lo = int(np.searchsorted(bc_t, t_start - 90.0, side="left"))
            hi = int(np.searchsorted(bc_t, t_start + 60.0, side="right"))
            if hi - lo == 1:
                bc_offsets.append(float(bc_t[lo] - t_start))

    bc_arr = np.asarray(bc_offsets, dtype=np.float64)
    start_audit = {
        "cu308_boundary_signal": TAG_PRESSURE_SETPOINT,
        "cu412_boundary_signal": TAG_PRESSURE,
        "sp_before_start_summary": _numeric_summary(np.asarray(sp_before_list, dtype=np.float64)),
        "sp_at_start_summary": _numeric_summary(np.asarray(sp_at_list, dtype=np.float64)),
        "barcode_offset_from_start_sec": _numeric_summary(bc_arr),
        "barcode_arrives_after_start_fraction": float(np.mean(bc_arr > 0.0)) if len(bc_arr) else float("nan"),
        "replay_status": (
            "conditional_replay_given_setpoint_rising_start; "
            "pulse completeness and barcode binding are confirmed post-start, "
            "so end-to-end field latency cannot be claimed as proven"
        ),
    }

    # 2. Cross-machine comparability: CU412 Nov normals vs CU308 Fit normals (zero test data!).
    horizon_s = int(cfg["replay"]["horizon_s"])
    cu308_temp_mat = np.full((len(fit_telemetry), horizon_s + 1), np.nan, dtype=np.float64)
    cu308_valve_mat = np.full((len(fit_telemetry), horizon_s + 1), np.nan, dtype=np.float64)
    cu308_sp_mat = np.full((len(fit_telemetry), horizon_s + 1), np.nan, dtype=np.float64)
    for i, cyc in enumerate(fit_telemetry):
        n = min(len(cyc.temp_val), horizon_s + 1)
        cu308_temp_mat[i, :n] = cyc.temp_val[:n]
        cu308_valve_mat[i, :n] = cyc.valve_val[:n]
        cu308_sp_mat[i, :n] = cyc.setpoint_val[:n]

    cu308_temp_med = np.nanmedian(cu308_temp_mat, axis=0)
    cu412_temp_med = np.asarray(cu412_transfer["typical"], dtype=np.float64)
    cu412_limit = np.asarray(cu412_transfer["heat_limit"], dtype=np.float64)
    cu308_dur = fit_df["meta_cycle_duration_sec"].to_numpy(dtype=np.float64)
    cu412_dur = (cu412_nov_df["meta_t_cure_end"] - cu412_nov_df["meta_t_cure_start"]).to_numpy(dtype=np.float64)

    check_secs = [0, 60, 120, 200, 300, 450, 600]
    median_temp_diff_by_sec = {}
    for s in check_secs:
        if s <= horizon_s and math.isfinite(float(cu308_temp_med[s])) and math.isfinite(float(cu412_temp_med[s])):
            median_temp_diff_by_sec[str(s)] = {
                "cu308_fit_median_c": round(float(cu308_temp_med[s]), 3),
                "cu412_nov_median_c": round(float(cu412_temp_med[s]), 3),
                "cu308_minus_cu412_c": round(float(cu308_temp_med[s] - cu412_temp_med[s]), 3),
                "cu412_upper_limit_c": round(float(cu412_limit[s]), 3),
            }

    cu412_p_vals = cu412_channels[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
    cu412_v_vals = cu412_channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    comparability = {
        "cu412_fit_period_overlap_note": (
            "CU412 November normal fit period (2026-11-01 to 2026-11-30) overlaps calendar dates "
            "with CU308 test period (2026-11-09 to 2026-11-30); evaluate strictly as cross-machine "
            "retrospective transfer, not contemporaneous online deployment."
        ),
        "cu308_fit_temp_summary": _numeric_summary(cu308_temp_mat),
        "cu412_nov_temp_summary": cu412_transfer["temp_quantiles"],
        "cu308_fit_valve_summary": _numeric_summary(cu308_valve_mat),
        "cu412_raw_valve_summary": _numeric_summary(cu412_v_vals),
        "cu308_fit_setpoint_summary": _numeric_summary(cu308_sp_mat),
        "cu412_raw_pressure_summary": _numeric_summary(cu412_p_vals),
        "cu308_fit_duration_sec": _numeric_summary(cu308_dur),
        "cu412_nov_duration_sec": _numeric_summary(cu412_dur),
        "median_temp_by_second": median_temp_diff_by_sec,
        "origin_difference": (
            "CU412 t_cure_start is defined by PressureInBladder_Actual crossing p_anchor; "
            "CU308 t_cure_start is defined by PressureInBladder_Setpoint crossing p_anchor."
        ),
    }
    return {"cycle_start_audit": start_audit, "cu412_comparability": comparability}


def _extract_telemetry_list(
    frame: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    cfg: Mapping[str, Any],
) -> list[CycleTelemetry]:
    """Extract causal CycleTelemetry objects for every cycle row in frame."""
    rep = cfg["replay"]
    temp_t = channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    temp_v = channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
    valve_t = channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    valve_v = channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    sp_t = channels[TAG_PRESSURE_SETPOINT]["t_sec"].to_numpy(dtype=np.float64)
    sp_v = channels[TAG_PRESSURE_SETPOINT]["val"].to_numpy(dtype=np.float64)

    out: list[CycleTelemetry] = []
    for row in frame.itertuples(index=False):
        out.append(
            extract_cycle_telemetry(
                int(row.anon_cycle_idx),
                float(row.meta_t_cure_start),
                float(row.meta_t_cure_end),
                temp_t,
                temp_v,
                valve_t,
                valve_v,
                sp_t,
                sp_v,
                horizon_s=int(rep["horizon_s"]),
                max_hold_sec=float(rep["max_hold_sec"]),
                setpoint_max_hold_sec=float(rep["setpoint_max_hold_sec"]),
                recording_break_gap_sec=float(rep["recording_break_gap_sec"]),
            )
        )
    return out


def _extract_d_features_batch(
    frame: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, float]]]:
    """Extract 4D offline stage features for every cycle row in frame."""
    temp_t = channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    temp_v = channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
    valve_t = channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    valve_v = channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    sp_t = channels[TAG_PRESSURE_SETPOINT]["t_sec"].to_numpy(dtype=np.float64)
    sp_v = channels[TAG_PRESSURE_SETPOINT]["val"].to_numpy(dtype=np.float64)

    n = len(frame)
    feats = np.full((n, 4), np.nan, dtype=np.float64)
    scorable = np.zeros(n, dtype=bool)
    reasons: list[str] = []
    stage_infos: list[dict[str, float]] = []

    for i, row in enumerate(frame.itertuples(index=False)):
        vec, ok, reason, info = extract_setpoint_stage_features(
            float(row.meta_t_cure_start),
            float(row.meta_t_cure_end),
            temp_t,
            temp_v,
            valve_t,
            valve_v,
            sp_t,
            sp_v,
            cfg,
        )
        feats[i] = vec
        scorable[i] = ok
        reasons.append(reason)
        stage_infos.append(info)
    return feats, scorable, reasons, stage_infos


def _compute_causal_run_strata(
    frame: pd.DataFrame,
    telemetries: Sequence[CycleTelemetry],
    cfg: Mapping[str, Any],
    *,
    initial_run_count: int = 0,
    initial_last_t_end: float | None = None,
) -> tuple[list[int], list[str], int, float | None]:
    """Compute causal cycles_in_run and disjoint strata (post_recording_break / cold_start / continuous)."""
    min_hist = int(cfg["method_c"]["min_history_cycles"])
    downtime_gap = float(cfg["replay"]["downtime_gap_sec"])
    break_gap = float(cfg["replay"]["recording_break_gap_sec"])

    run_count = int(initial_run_count)
    prev_t_end = float(initial_last_t_end) if initial_last_t_end is not None else None
    run_counts: list[int] = []
    strata: list[str] = []

    for row, cyc in zip(frame.itertuples(index=False), telemetries, strict=True):
        post_dt = bool(row.meta_is_post_downtime)
        post_brk = bool(row.meta_is_post_recording_break) or (cyc.temp_gap_before_start_sec > break_gap)
        gap_reset = prev_t_end is None or (cyc.t_start - prev_t_end) > downtime_gap
        if post_dt or post_brk or gap_reset:
            run_count = 0

        run_counts.append(run_count)
        if post_brk:
            strata.append("post_recording_break")
        elif run_count < min_hist:
            strata.append("cold_start")
        else:
            strata.append("continuous")

        run_count += 1
        prev_t_end = cyc.t_end

    return run_counts, strata, run_count, prev_t_end


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
    path.write_text(text + "\n", encoding="utf-8")


def _allocate_fit_run_dir(base_dir: Path) -> Path:
    """Return base_dir if fresh, or allocate a non-overwriting run_NNN subdir if already populated."""
    manifest_file = base_dir / "fit_manifest.json"
    if not manifest_file.exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir
    idx = 1
    while True:
        candidate = base_dir / f"run_{idx:03d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            (base_dir / "ACTIVE_RUN").write_text(candidate.name, encoding="utf-8")
            return candidate
        idx += 1


def _resolve_active_run_dir(base_dir: Path) -> Path:
    """Locate the latest frozen fit run directory under base_dir."""
    active_pointer = base_dir / "ACTIVE_RUN"
    if active_pointer.is_file():
        rel = active_pointer.read_text(encoding="utf-8").strip()
        if rel:
            return base_dir / rel
    return base_dir


def _configure_verify_logger(log_path: Path) -> logging.FileHandler:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    return handler


def run_fit_stage(cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Fit all models on fit (500), calibrate thresholds on cal (253), and freeze artifacts."""
    base_dir = _resolve(root, cfg["outputs"]["experiments_dir"])
    run_dir = _allocate_fit_run_dir(base_dir)
    fh = _configure_verify_logger(run_dir / "verify.log")
    try:
        LOGGER.info("Starting CU308 benchmark FIT stage in %s", run_dir)
        cycles_df, all_channels, data_audit, forbidden_barcodes = _load_and_audit_cu308(cfg, root)
        cycles_df, split_info = split_cu308_cycles(cycles_df, cfg)

        fit_df = cycles_df[cycles_df["split"] == "fit"].reset_index(drop=True)
        cal_df = cycles_df[cycles_df["split"] == "cal"].reset_index(drop=True)

        # Strictly isolate channels to <= cal_max_end so zero eval waveform data is visible in fit/cal.
        fit_max_end = float(fit_df["meta_t_cure_end"].max())
        cal_max_end = float(cal_df["meta_t_cure_end"].max())
        fit_channels = _slice_channels_before(all_channels, fit_max_end)
        dev_channels = _slice_channels_before(all_channels, cal_max_end)

        fit_telemetry = _extract_telemetry_list(fit_df, fit_channels, cfg)
        cal_telemetry = _extract_telemetry_list(cal_df, dev_channels, cfg)

        # 1. Fit Method A / B online envelope on fit (500).
        envelope = fit_online_envelope(fit_telemetry, cfg)

        # 2. Fit Method C (K = 5, 10, 20) on fit (500) and calibrate on cal (253).
        c_models: dict[str, dict[str, Any]] = {}
        c_cal_decisions: dict[str, list[OnlineDecision]] = {}
        for k_val in cfg["method_c"]["windows"]:
            k_int = int(k_val)
            m_key = f"C{k_int}"
            model_c = fit_method_c(
                fit_telemetry,
                fit_df["meta_is_post_downtime"].tolist(),
                fit_df["meta_is_post_recording_break"].tolist(),
                envelope,
                cfg,
                k_int,
            )
            cal_decs_raw, cal_tail, cal_last_end = replay_method_c(
                cal_telemetry,
                cal_df["meta_is_post_downtime"].tolist(),
                cal_df["meta_is_post_recording_break"].tolist(),
                model_c,
                cfg,
                threshold=None,
                initial_history=model_c["fit_tail_history"],
                initial_last_t_end=model_c["fit_last_t_end"],
            )
            cal_scores = [d.cycle_score for d in cal_decs_raw]
            thr, rank_1b, n_cal_sc = calibrate_order_stat_threshold(
                cal_scores, float(cfg["calibration"]["order_stat_quantile"])
            )
            cal_decs, _, _ = replay_method_c(
                cal_telemetry,
                cal_df["meta_is_post_downtime"].tolist(),
                cal_df["meta_is_post_recording_break"].tolist(),
                model_c,
                cfg,
                threshold=thr,
                initial_history=model_c["fit_tail_history"],
                initial_last_t_end=model_c["fit_last_t_end"],
            )
            model_c["threshold"] = thr
            model_c["cal_rank_1based"] = rank_1b
            model_c["cal_scorable_n"] = n_cal_sc
            model_c["cal_tail_history"] = cal_tail
            model_c["cal_last_t_end"] = cal_last_end
            c_models[m_key] = model_c
            c_cal_decisions[m_key] = cal_decs

        # 3. Fit Method D (4D Grouped Directional 2-Component GMM) on fit (500) and calibrate on cal (253).
        d_fit_x, d_fit_ok, d_fit_reasons, d_fit_infos = _extract_d_features_batch(fit_df, fit_channels, cfg)
        d_cal_x, d_cal_ok, d_cal_reasons, _ = _extract_d_features_batch(cal_df, dev_channels, cfg)
        if int(d_fit_ok.sum()) < 20:
            raise RuntimeError(
                f"Too few scorable fit cycles for Method D: {int(d_fit_ok.sum())}/{len(fit_df)}"
            )
        gmm_cfg = cfg["method_d"]["gmm"]
        model_d = fit_gmm_4d(
            d_fit_x[d_fit_ok],
            floor=float(gmm_cfg["floor"]),
            tol=float(gmm_cfg["tol"]),
            max_iter=int(gmm_cfg["max_iter"]),
        )
        d_cal_scores, d_cal_groups = score_gmm_4d(d_cal_x, model_d)
        thr_d, rank_d, n_cal_d = calibrate_order_stat_threshold(
            d_cal_scores[d_cal_ok], float(cfg["calibration"]["order_stat_quantile"])
        )
        model_d["threshold"] = thr_d
        model_d["cal_rank_1based"] = rank_d
        model_d["cal_scorable_n"] = n_cal_d
        model_d["fit_scorable_n"] = int(d_fit_ok.sum())
        model_d["fit_unscorable_n"] = int((~d_fit_ok).sum())
        model_d["fit_unscorable_reasons"] = _count_nonempty(d_fit_reasons)
        model_d["cal_unscorable_reasons"] = _count_nonempty(d_cal_reasons)

        # Learn nominal setpoint levels strictly from fit period for Method E causal stages.
        fit_p_highs = [info["p_high"] for info in d_fit_infos if "p_high" in info and math.isfinite(info["p_high"])]
        fit_p_mids = [info["p_mid_ratio"] for info in d_fit_infos if "p_mid_ratio" in info and math.isfinite(info["p_mid_ratio"])]
        if fit_p_highs:
            sp_high_nom = float(np.median(fit_p_highs))
        else:
            sp_all = fit_channels[TAG_PRESSURE_SETPOINT]["val"].to_numpy(dtype=np.float64)
            sp_high_nom = float(np.percentile(sp_all[sp_all > 0.0], 90.0))
        sp_mid_ratio_nom = (
            float(np.median(fit_p_mids))
            if fit_p_mids
            else float(cfg["method_e"]["causal_stage"]["default_mid_ratio"])
        )

        # 4. Fit Method E (Standardized Ridge) on fit (500) and calibrate E and F on cal (253).
        fit_valve_t = fit_channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        fit_valve_v = fit_channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        model_e = fit_method_e(
            fit_telemetry,
            fit_valve_t,
            fit_valve_v,
            envelope,
            sp_high_nom,
            sp_mid_ratio_nom,
            cfg,
        )
        dev_valve_t = dev_channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        dev_valve_v = dev_channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        fit_temp_med = np.asarray(envelope["fit_temp_median"], dtype=np.float64)

        cal_e_raw: list[OnlineDecision] = []
        cal_f_raw: list[OnlineDecision] = []
        for cyc in cal_telemetry:
            de, df_dec = score_cycle_e_and_f(cyc, dev_valve_t, dev_valve_v, fit_temp_med, model_e, cfg)
            cal_e_raw.append(de)
            cal_f_raw.append(df_dec)

        thr_e, rank_e, n_cal_e = calibrate_order_stat_threshold(
            [d.cycle_score for d in cal_e_raw], float(cfg["calibration"]["order_stat_quantile"])
        )
        thr_f, rank_f, n_cal_f = calibrate_order_stat_threshold(
            [d.cycle_score for d in cal_f_raw], float(cfg["calibration"]["order_stat_quantile"])
        )
        model_e["threshold"] = thr_e
        model_e["cal_rank_1based"] = rank_e
        model_e["cal_scorable_n"] = n_cal_e
        model_f = {
            "cusum_drift_k": float(cfg["method_f"]["cusum_drift_k"]),
            "threshold": thr_f,
            "cal_rank_1based": rank_f,
            "cal_scorable_n": n_cal_f,
            "note": "One-sided sample-level CUSUM (not an E-detector; no theoretical false-alarm guarantee).",
        }

        # Re-score cal with frozen thresholds for exact calibration summary.
        cal_e_decs: list[OnlineDecision] = []
        cal_f_decs: list[OnlineDecision] = []
        for cyc in cal_telemetry:
            de, df_dec = score_cycle_e_and_f(
                cyc, dev_valve_t, dev_valve_v, fit_temp_med, model_e, cfg,
                threshold_e=thr_e, threshold_f=thr_f,
            )
            cal_e_decs.append(de)
            cal_f_decs.append(df_dec)

        # 5. Reconstruct Method T (CU412 Step 3 temp envelope using zero CU308 data).
        cu412_cfg = yaml.safe_load(_resolve(root, cfg["inputs"]["cu412_step3_config"]).read_text(encoding="utf-8"))
        cu412_df = pd.read_parquet(
            _resolve(root, cfg["inputs"]["cu412_features_parquet"]),
            columns=["meta_cycle_idx", "meta_start_dt", "meta_t_cure_start", "meta_t_cure_end", "target_leak"],
        )
        cu412_nov = cu412_df[
            (pd.to_datetime(cu412_df["meta_start_dt"]) < str(cu412_cfg["split"]["december_cutoff"]))
            & (cu412_df["target_leak"] == 0)
        ].reset_index(drop=True)
        if int((cu412_nov["target_leak"] != 0).sum()) != 0 or len(cu412_nov) == 0:
            raise ValueError("Invalid CU412 November normal calibration subset")
        cu412_channels, _ = _read_active_cache_readonly(
            _resolve(root, cfg["inputs"]["cu412_channels_cache"]),
            str(cfg["inputs"]["cu412_workcenter"]),
        )
        model_t = fit_cu412_transfer_envelope(
            cu412_nov["meta_t_cure_start"].to_numpy(dtype=np.float64),
            cu412_channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64),
            cu412_channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64),
            horizon_s=int(cfg["replay"]["horizon_s"]),
            quantile=float(cfg["method_t"]["cu412_quantile"]),
            heat_buffer_c=float(cfg["method_t"]["cu412_heat_buffer_c"]),
        )

        # Audit cure-start observability & CU412-vs-CU308 comparability strictly on dev data.
        comparability_audits = _audit_cycle_start_and_comparability(
            fit_df, fit_telemetry, dev_channels, model_t, cu412_nov, cu412_channels, cfg
        )

        # Compute calibration-period decisions for rule-based methods A, A_temp, B, B_temp, T & appendix.
        cal_by_method: dict[str, list[OnlineDecision]] = {
            "A": [score_method_a(c, envelope, cfg, temp_only=False) for c in cal_telemetry],
            "A_temp": [score_method_a(c, envelope, cfg, temp_only=True) for c in cal_telemetry],
            "B": [score_method_b(c, envelope, cfg, temp_only=False) for c in cal_telemetry],
            "B_temp": [score_method_b(c, envelope, cfg, temp_only=True) for c in cal_telemetry],
            "C5": c_cal_decisions["C5"],
            "C10": c_cal_decisions["C10"],
            "C20": c_cal_decisions["C20"],
            "D": [
                OnlineDecision(
                    scorable=bool(ok),
                    alarm=bool(ok and math.isfinite(float(sc)) and float(sc) > thr_d),
                    first_alarm_sec=None,
                    trigger_signal=str(grp) if (ok and math.isfinite(float(sc)) and float(sc) > thr_d) else "none",
                    cycle_score=float(sc) if ok else float("nan"),
                    samples_until_alarm=None,
                    miss_or_unscorable_reason=str(rsn),
                )
                for ok, sc, grp, rsn in zip(d_cal_ok, d_cal_scores, d_cal_groups, d_cal_reasons, strict=True)
            ],
            "E": cal_e_decs,
            "F": cal_f_decs,
            "T": [score_method_t(c, model_t, cfg) for c in cal_telemetry],
        }
        cal_by_method["C10_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(cal_by_method["C10"], cal_telemetry, strict=True)
        ]
        cal_by_method["E_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(cal_by_method["E"], cal_telemetry, strict=True)
        ]
        cal_by_method["F_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(cal_by_method["F"], cal_telemetry, strict=True)
        ]

        # Track causal run count at end of cal so eval starts seamlessly with exact run state.
        _, _, fit_end_run_count, fit_end_t = _compute_causal_run_strata(fit_df, fit_telemetry, cfg)
        _, _, cal_end_run_count, cal_end_t = _compute_causal_run_strata(
            cal_df,
            cal_telemetry,
            cfg,
            initial_run_count=fit_end_run_count,
            initial_last_t_end=fit_end_t,
        )

        # Build calibration summary.
        cal_summary_methods: dict[str, Any] = {}
        thresholds_lookup: dict[str, float | None] = {
            "A": None,
            "A_temp": None,
            "B": None,
            "B_temp": None,
            "C5": c_models["C5"]["threshold"],
            "C10": c_models["C10"]["threshold"],
            "C20": c_models["C20"]["threshold"],
            "D": model_d["threshold"],
            "E": model_e["threshold"],
            "F": model_f["threshold"],
            "T": None,
            "C10_plus_A_valve": c_models["C10"]["threshold"],
            "E_plus_A_valve": model_e["threshold"],
            "F_plus_A_valve": model_f["threshold"],
        }
        for name in METHOD_ORDER:
            decs = cal_by_method[name]
            n_tot = len(decs)
            n_sc = sum(1 for d in decs if d.scorable)
            fp_n = sum(1 for d in decs if d.alarm)
            scores_fin = [d.cycle_score for d in decs if math.isfinite(d.cycle_score)]
            cal_summary_methods[name] = {
                "role": METHOD_ROLES[name][0],
                "cal_n": n_tot,
                "cal_scorable_n": n_sc,
                "cal_fp": fp_n,
                "cal_fa_per_1000": round(1000.0 * fp_n / n_tot, 4) if n_tot else float("nan"),
                "threshold": thresholds_lookup[name],
                "score_max": float(max(scores_fin)) if scores_fin else float("nan"),
                "score_q99": float(np.quantile(scores_fin, 0.99)) if scores_fin else float("nan"),
                "score_q995": float(np.quantile(scores_fin, 0.995)) if scores_fin else float("nan"),
                "fallback_insufficient_history": int(sum(d.fallback_insufficient_history for d in decs)),
                "fallback_valve_invalid": int(sum(d.fallback_valve_invalid for d in decs)),
                "fallback_missing_reference": int(sum(d.fallback_missing_reference for d in decs)),
            }

        calibration_summary = {
            "cal_n": int(len(cal_df)),
            "order_stat_quantile": float(cfg["calibration"]["order_stat_quantile"]),
            "methods": cal_summary_methods,
            "method_d_em": {
                "weights": model_d["weights"],
                "iterations": model_d["iterations"],
                "converged": model_d["converged"],
                "loglik": model_d["loglik"],
                "min_eigenvalue_full": model_d["min_eigenvalue_full"],
                "min_eigenvalue_blocks": model_d["min_eigenvalue_blocks"],
                "fit_scorable_n": model_d["fit_scorable_n"],
                "fit_unscorable_n": model_d["fit_unscorable_n"],
                "fit_unscorable_reasons": model_d["fit_unscorable_reasons"],
                "cal_unscorable_reasons": model_d["cal_unscorable_reasons"],
            },
            "method_e_fit": {
                "fit_train_rows": model_e["fit_train_rows"],
                "sp_high_nom": model_e["sp_high_nom"],
                "sp_mid_ratio_nom": model_e["sp_mid_ratio_nom"],
                "stage_fit_counts": model_e["stage_fit_counts"],
                "stage_res_median": model_e["stage_res_median"],
                "stage_res_scale": model_e["stage_res_scale"],
                "fit_fallback_insufficient_history": model_e["fit_fallback_insufficient_history"],
                "fit_fallback_valve_invalid": model_e["fit_fallback_valve_invalid"],
                "fit_fallback_missing_reference": model_e["fit_fallback_missing_reference"],
            },
        }

        config_sha = _canonical_json_sha256(cfg)
        fingerprints = compute_input_fingerprints(cfg, root)
        manifest = {
            "stage": "fit_frozen",
            "run_dir": str(run_dir.relative_to(root)).replace("\\", "/") if run_dir.is_relative_to(root) else str(run_dir),
            "git_head": _read_git_head(root),
            "config_sha256": config_sha,
            "uncommitted_source_hashes": _hash_source_files(root),
            "environment_versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pyarrow.__version__,
                "pyyaml": yaml.__version__,
                "pymupdf": pymupdf.__version__,
            },
            "input_fingerprints": fingerprints,
            "data_audit": data_audit,
            "split_counts": split_info,
            **comparability_audits,
        }

        frozen_model = {
            "config_sha256": config_sha,
            "envelope": envelope,
            "method_c": c_models,
            "method_d": model_d,
            "method_e": model_e,
            "method_f": model_f,
            "method_t": model_t,
            "cal_end_run_count": int(cal_end_run_count),
            "cal_end_t": float(cal_end_t) if cal_end_t is not None else None,
        }

        (run_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        _write_json(run_dir / "fit_manifest.json", manifest)
        _write_json(run_dir / "frozen_model.json", frozen_model)
        _write_json(run_dir / "calibration_summary.json", calibration_summary)

        _assert_no_barcodes_leaked(
            [
                run_dir / "config_snapshot.yaml",
                run_dir / "fit_manifest.json",
                run_dir / "frozen_model.json",
                run_dir / "calibration_summary.json",
            ],
            forbidden_barcodes,
        )

        LOGGER.info(
            "FIT frozen successfully: fit=%d cal=%d eval=%d D_converged=%s D_min_eig=%.5f "
            "thr(C10=%.4f, D=%.4f, E=%.4f, F=%.4f) cal_fp(A=%d, A_temp=%d, B=%d, T=%d)",
            split_info["fit_count"],
            split_info["cal_count"],
            split_info["eval_count"],
            model_d["converged"],
            model_d["min_eigenvalue_full"],
            c_models["C10"]["threshold"],
            model_d["threshold"],
            model_e["threshold"],
            model_f["threshold"],
            cal_summary_methods["A"]["cal_fp"],
            cal_summary_methods["A_temp"]["cal_fp"],
            cal_summary_methods["B"]["cal_fp"],
            cal_summary_methods["T"]["cal_fp"],
        )
        return {
            "run_dir": str(run_dir),
            "manifest": manifest,
            "calibration_summary": calibration_summary,
        }
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def _count_nonempty(items: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        if item:
            counts[item] = counts.get(item, 0) + 1
    return dict(sorted(counts.items()))


def _assert_no_barcodes_leaked(paths: Sequence[Path], forbidden_barcodes: set[str]) -> None:
    """Ensure zero raw barcode identifiers or raw xlsx paths appear in serialized outputs."""
    patterns = [
        (bc, re.compile(rf"(?<![0-9A-Za-z]){re.escape(bc)}(?![0-9A-Za-z])"))
        for bc in forbidden_barcodes
        if len(bc) >= 5
    ]
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if ".xlsx" in text.lower():
            raise RuntimeError(f"Privacy violation: raw workbook reference leaked into {path.name}")
        for bc, pat in patterns:
            if pat.search(text):
                raise RuntimeError(f"Privacy violation: raw barcode leaked into {path.name}")


def _diagnose_miss_reason(
    method: str,
    dec: OnlineDecision,
    threshold: float | None,
) -> str:
    if dec.alarm:
        return ""
    if not dec.scorable:
        return dec.miss_or_unscorable_reason or "unscorable_cycle"
    if method in ("A", "A_temp", "B", "B_temp", "T"):
        if not math.isfinite(dec.cycle_score) or dec.cycle_score <= 0.0:
            return "never_exceeded_upper_limit_in_active_window"
        return f"brief_exceedance_not_confirmed_max_excess={dec.cycle_score:.3f}"
    if threshold is not None and math.isfinite(dec.cycle_score):
        return f"score_below_threshold_{dec.cycle_score:.3f}_le_{threshold:.3f}"
    return "no_trigger"


def run_evaluate_stage(cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Evaluate strictly from frozen parameters after verifying config and input fingerprints."""
    base_dir = _resolve(root, cfg["outputs"]["experiments_dir"])
    run_dir = _resolve_active_run_dir(base_dir)
    manifest_path = run_dir / "fit_manifest.json"
    frozen_path = run_dir / "frozen_model.json"
    cal_path = run_dir / "calibration_summary.json"
    if not manifest_path.is_file() or not frozen_path.is_file() or not cal_path.is_file():
        raise FileNotFoundError(f"Frozen fit artifacts not found in {run_dir}; run --stage fit first")

    # Never overwrite existing evaluation outputs; allocate a fresh subdir if already evaluated.
    out_dir = run_dir
    if (run_dir / "comparison.csv").exists():
        idx = 1
        while (run_dir / f"eval_{idx:03d}").exists():
            idx += 1
        out_dir = run_dir / f"eval_{idx:03d}"
        out_dir.mkdir(parents=True, exist_ok=False)

    fh = _configure_verify_logger(out_dir / "verify.log")
    try:
        LOGGER.info("Starting CU308 benchmark EVALUATE stage reading frozen model from %s", run_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        cal_summary = json.loads(cal_path.read_text(encoding="utf-8"))

        # Strict verification of config hash and input fingerprints (zero retraining allowed).
        current_cfg_sha = _canonical_json_sha256(cfg)
        if current_cfg_sha != manifest["config_sha256"] or current_cfg_sha != frozen["config_sha256"]:
            raise ValueError("Config SHA-256 mismatch against frozen fit manifest; refusing to evaluate")
        current_fp = compute_input_fingerprints(cfg, root)
        if current_fp != manifest["input_fingerprints"]:
            changed = sorted(
                k for k in set(current_fp) | set(manifest["input_fingerprints"])
                if current_fp.get(k) != manifest["input_fingerprints"].get(k)
            )
            raise ValueError(f"Input fingerprint mismatch against frozen fit manifest: {changed}")

        cycles_df, all_channels, _, forbidden_barcodes = _load_and_audit_cu308(cfg, root)
        cycles_df, split_info = split_cu308_cycles(cycles_df, cfg)
        eval_df = cycles_df[cycles_df["split"] == "eval"].reset_index(drop=True)

        # Strip labels BEFORE running any model replay.
        unlabeled_eval = eval_df.drop(columns=["target_leak", "meta_qc_class", "meta_qc_grade", "event_id"]).copy()
        eval_telemetry = _extract_telemetry_list(unlabeled_eval, all_channels, cfg)
        run_counts, eval_strata, _, _ = _compute_causal_run_strata(
            unlabeled_eval,
            eval_telemetry,
            cfg,
            initial_run_count=int(frozen["cal_end_run_count"]),
            initial_last_t_end=frozen["cal_end_t"],
        )

        envelope = frozen["envelope"]
        fit_temp_med = np.asarray(envelope["fit_temp_median"], dtype=np.float64)
        valve_t = all_channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        valve_v = all_channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)

        decisions: dict[str, list[OnlineDecision]] = {}
        decisions["A"] = [score_method_a(c, envelope, cfg, temp_only=False) for c in eval_telemetry]
        decisions["A_temp"] = [score_method_a(c, envelope, cfg, temp_only=True) for c in eval_telemetry]
        decisions["B"] = [score_method_b(c, envelope, cfg, temp_only=False) for c in eval_telemetry]
        decisions["B_temp"] = [score_method_b(c, envelope, cfg, temp_only=True) for c in eval_telemetry]

        for k_val in cfg["method_c"]["windows"]:
            m_key = f"C{int(k_val)}"
            mc = frozen["method_c"][m_key]
            c_decs, _, _ = replay_method_c(
                eval_telemetry,
                unlabeled_eval["meta_is_post_downtime"].tolist(),
                unlabeled_eval["meta_is_post_recording_break"].tolist(),
                mc,
                cfg,
                threshold=float(mc["threshold"]),
                initial_history=mc["cal_tail_history"],
                initial_last_t_end=mc["cal_last_t_end"],
            )
            decisions[m_key] = c_decs

        model_d = frozen["method_d"]
        thr_d = float(model_d["threshold"])
        d_eval_x, d_eval_ok, d_eval_reasons, _ = _extract_d_features_batch(unlabeled_eval, all_channels, cfg)
        d_eval_scores, d_eval_groups = score_gmm_4d(d_eval_x, model_d)
        decisions["D"] = [
            OnlineDecision(
                scorable=bool(ok),
                alarm=bool(ok and math.isfinite(float(sc)) and float(sc) > thr_d),
                first_alarm_sec=None,
                trigger_signal=str(grp) if (ok and math.isfinite(float(sc)) and float(sc) > thr_d) else "none",
                cycle_score=float(sc) if ok else float("nan"),
                samples_until_alarm=None,
                miss_or_unscorable_reason=str(rsn),
            )
            for ok, sc, grp, rsn in zip(d_eval_ok, d_eval_scores, d_eval_groups, d_eval_reasons, strict=True)
        ]

        model_e = frozen["method_e"]
        model_f = frozen["method_f"]
        thr_e = float(model_e["threshold"])
        thr_f = float(model_f["threshold"])
        e_decs: list[OnlineDecision] = []
        f_decs: list[OnlineDecision] = []
        for cyc in eval_telemetry:
            de, df_dec = score_cycle_e_and_f(
                cyc, valve_t, valve_v, fit_temp_med, model_e, cfg,
                threshold_e=thr_e, threshold_f=thr_f,
            )
            e_decs.append(de)
            f_decs.append(df_dec)
        decisions["E"] = e_decs
        decisions["F"] = f_decs

        model_t = frozen["method_t"]
        decisions["T"] = [score_method_t(c, model_t, cfg) for c in eval_telemetry]

        # Pre-defined appendix valve combinations (never replace main temp-only results).
        decisions["C10_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(decisions["C10"], eval_telemetry, strict=True)
        ]
        decisions["E_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(decisions["E"], eval_telemetry, strict=True)
        ]
        decisions["F_plus_A_valve"] = [
            combine_with_a_valve(dec, cyc, envelope, cfg)
            for dec, cyc in zip(decisions["F"], eval_telemetry, strict=True)
        ]

        # 1. Save UNLABELED predictions FIRST before consulting any evaluation labels.
        unlabeled_rows: list[dict[str, Any]] = []
        for i, (row, cyc, run_cnt, stratum) in enumerate(
            zip(unlabeled_eval.itertuples(index=False), eval_telemetry, run_counts, eval_strata, strict=True)
        ):
            for method in METHOD_ORDER:
                dec = decisions[method][i]
                unlabeled_rows.append(
                    {
                        "anon_cycle_idx": int(row.anon_cycle_idx),
                        "start_dt": str(row.meta_start_dt),
                        "split": "eval",
                        "method": method,
                        "role": METHOD_ROLES[method][0],
                        "scorable": int(dec.scorable),
                        "alarm": int(dec.alarm),
                        "first_alarm_sec": dec.first_alarm_sec if dec.first_alarm_sec is not None else pd.NA,
                        "trigger_signal": dec.trigger_signal,
                        "cycle_score": round(dec.cycle_score, 6) if math.isfinite(dec.cycle_score) else pd.NA,
                        "cycles_in_run": int(run_cnt),
                        "stratum": stratum,
                        "temp_sparse_stale_sec": int(cyc.temp_sparse_stale_sec),
                        "temp_break_stale_sec": int(cyc.temp_break_stale_sec),
                        "valve_sparse_stale_sec": int(cyc.valve_sparse_stale_sec),
                        "valve_break_stale_sec": int(cyc.valve_break_stale_sec),
                        "real_temp_samples_in_horizon": int(len(cyc.temp_samples)),
                    }
                )
        unlabeled_path = out_dir / "unlabeled_predictions.csv"
        pd.DataFrame(unlabeled_rows).to_csv(unlabeled_path, index=False, encoding="utf-8")

        # 2. Now merge labels and build comparison.csv, events.csv, false_alarms.csv, coverage.csv.
        y_true = eval_df["target_leak"].to_numpy(dtype=int)
        event_ids = eval_df["event_id"].to_numpy(dtype=int)
        pos_positions = np.flatnonzero(y_true == 1)
        norm_positions = np.flatnonzero(y_true == 0)
        n_eval_total = int(len(eval_df))
        n_eval_normal = int(len(norm_positions))
        n_pos_cycles = int(len(pos_positions))
        unique_events = sorted(set(int(event_ids[p]) for p in pos_positions))
        n_pos_events = len(unique_events)
        wilson_z = float(cfg["calibration"]["wilson_z"])
        fp_budget = int(cfg["calibration"]["fp_budget_max"])

        thresholds_map: dict[str, float | None] = {
            name: cal_summary["methods"][name]["threshold"] for name in METHOD_ORDER
        }

        # Enforce mathematical invariant: B is a strict extension of A and cannot reduce A FPs.
        a_fp_set = {int(i) for i in norm_positions if decisions["A"][int(i)].alarm}
        b_fp_set = {int(i) for i in norm_positions if decisions["B"][int(i)].alarm}
        if not a_fp_set.issubset(b_fp_set):
            raise AssertionError(
                f"Invariant violation: Method B eliminated Method A false alarms: {sorted(a_fp_set - b_fp_set)}"
            )
        a_temp_fp_set = {int(i) for i in norm_positions if decisions["A_temp"][int(i)].alarm}
        b_temp_fp_set = {int(i) for i in norm_positions if decisions["B_temp"][int(i)].alarm}
        if not a_temp_fp_set.issubset(b_temp_fp_set):
            raise AssertionError("Invariant violation: Method B_temp eliminated A_temp false alarms")

        # Build comparison.csv, false_alarms.csv, coverage.csv.
        comparison_rows: list[dict[str, Any]] = []
        false_alarm_rows: list[dict[str, Any]] = []
        coverage_rows: list[dict[str, Any]] = []
        paired_details: dict[str, Any] = {}

        # Per-event earliest hit for A and A_temp for paired comparisons.
        a_event_hits = _event_first_hit_map(decisions["A"], pos_positions, event_ids)
        a_temp_event_hits = _event_first_hit_map(decisions["A_temp"], pos_positions, event_ids)

        for method in METHOD_ORDER:
            role, online_eligible = METHOD_ROLES[method]
            decs = decisions[method]
            scorable_n = sum(1 for d in decs if d.scorable)
            unscorable_n = n_eval_total - scorable_n
            coverage_rate = scorable_n / n_eval_total if n_eval_total else float("nan")

            # Cycle-level & event-level positive hits.
            cycle_hits = sum(1 for p in pos_positions if decs[int(p)].alarm)
            cycle_missed = n_pos_cycles - cycle_hits
            ev_hit_map = _event_first_hit_map(decs, pos_positions, event_ids)
            event_hits = sum(1 for eid in unique_events if ev_hit_map[eid]["hit"])

            ev_ci_lo, ev_ci_hi = wilson_ci(event_hits, n_pos_events, wilson_z)
            cy_ci_lo, cy_ci_hi = wilson_ci(cycle_hits, n_pos_cycles, wilson_z)

            # Normal false alarms & stratification.
            fp_positions = [int(i) for i in norm_positions if decs[int(i)].alarm]
            fp_n = len(fp_positions)
            fa_rate = fp_n / n_eval_normal if n_eval_normal else float("nan")
            fa_ci_lo, fa_ci_hi = wilson_ci(fp_n, n_eval_normal, wilson_z)

            fp_set = set(fp_positions)
            fp_added = len(fp_set - a_fp_set)
            fp_eliminated = len(a_fp_set - fp_set)
            fp_shared = len(fp_set & a_fp_set)
            fp_earlier_than_a = 0
            fp_strata_counts = {"cold_start": 0, "post_recording_break": 0, "continuous": 0}

            for pos in fp_positions:
                dec = decs[pos]
                st = eval_strata[pos]
                fp_strata_counts[st] += 1
                a_dec = decisions["A"][pos]
                if method == "A":
                    rel_a = "self_A"
                elif pos not in a_fp_set:
                    rel_a = "added_vs_A"
                elif dec.first_alarm_sec is None or a_dec.first_alarm_sec is None:
                    rel_a = "shared_offline_or_na"
                elif dec.first_alarm_sec < a_dec.first_alarm_sec:
                    rel_a = "shared_earlier_than_A"
                    fp_earlier_than_a += 1
                elif dec.first_alarm_sec > a_dec.first_alarm_sec:
                    rel_a = "shared_later_than_A"
                else:
                    rel_a = "shared_same_time_as_A"

                false_alarm_rows.append(
                    {
                        "anon_cycle_idx": int(eval_df.loc[pos, "anon_cycle_idx"]),
                        "start_dt": str(eval_df.loc[pos, "meta_start_dt"]),
                        "split": "eval",
                        "method": method,
                        "role": role,
                        "first_alarm_sec": dec.first_alarm_sec if dec.first_alarm_sec is not None else pd.NA,
                        "trigger_signal": dec.trigger_signal,
                        "cycle_score": round(dec.cycle_score, 6) if math.isfinite(dec.cycle_score) else pd.NA,
                        "cycles_in_run": int(run_counts[pos]),
                        "stratum": st,
                        "relation_to_A": rel_a,
                        "a_first_alarm_sec": a_dec.first_alarm_sec if a_dec.first_alarm_sec is not None else pd.NA,
                    }
                )

            # Timing metrics on positive hits (online methods only; NA if offline or zero hits).
            hit_times: list[int] = []
            remaining_secs: list[float] = []
            hits_before_120 = 0
            if online_eligible:
                for p in pos_positions:
                    dec = decs[int(p)]
                    if dec.alarm and dec.first_alarm_sec is not None:
                        hit_times.append(int(dec.first_alarm_sec))
                        remaining_secs.append(float(eval_telemetry[int(p)].duration_sec - dec.first_alarm_sec))
                        if dec.first_alarm_sec < 120:
                            hits_before_120 += 1

            med_first_alarm = float(np.median(hit_times)) if hit_times else float("nan")
            med_remaining = float(np.median(remaining_secs)) if remaining_secs else float("nan")

            # Paired common-hit comparison vs Method A (and T vs A_temp).
            paired_leads_a: list[float] = []
            paired_events_a: list[int] = []
            if online_eligible:
                for eid in unique_events:
                    if ev_hit_map[eid]["hit"] and a_event_hits[eid]["hit"]:
                        t_m = ev_hit_map[eid]["first_alarm_sec"]
                        t_a = a_event_hits[eid]["first_alarm_sec"]
                        if t_m is not None and t_a is not None:
                            paired_leads_a.append(float(t_a - t_m))
                            paired_events_a.append(eid)
            paired_med_lead = float(np.median(paired_leads_a)) if paired_leads_a else float("nan")
            paired_details[method] = {
                "common_events_with_A": paired_events_a,
                "leads_vs_A_sec": paired_leads_a,
                "median_lead_vs_A_sec": paired_med_lead if math.isfinite(paired_med_lead) else None,
            }
            if method == "T":
                leads_t_at = []
                common_t_at = []
                for eid in unique_events:
                    if ev_hit_map[eid]["hit"] and a_temp_event_hits[eid]["hit"]:
                        t_m = ev_hit_map[eid]["first_alarm_sec"]
                        t_at = a_temp_event_hits[eid]["first_alarm_sec"]
                        if t_m is not None and t_at is not None:
                            leads_t_at.append(float(t_at - t_m))
                            common_t_at.append(eid)
                paired_details["T_vs_A_temp"] = {
                    "common_events": common_t_at,
                    "leads_vs_A_temp_sec": leads_t_at,
                    "median_lead_vs_A_temp_sec": float(np.median(leads_t_at)) if leads_t_at else None,
                }

            cal_m = cal_summary["methods"][method]
            comparison_rows.append(
                {
                    "method": method,
                    "role": role,
                    "online_eligible": int(online_eligible),
                    "eval_total_cycles": n_eval_total,
                    "scorable_cycles": scorable_n,
                    "unscorable_cycles": unscorable_n,
                    "coverage_rate": round(coverage_rate, 6),
                    "event_hits": event_hits,
                    "event_total": n_pos_events,
                    "event_recall": round(event_hits / n_pos_events, 6) if n_pos_events else float("nan"),
                    "event_recall_ci_lo": round(ev_ci_lo, 6),
                    "event_recall_ci_hi": round(ev_ci_hi, 6),
                    "cycle_hits": cycle_hits,
                    "cycle_total": n_pos_cycles,
                    "cycle_missed": cycle_missed,
                    "cycle_recall": round(cycle_hits / n_pos_cycles, 6) if n_pos_cycles else float("nan"),
                    "cycle_recall_ci_lo": round(cy_ci_lo, 6),
                    "cycle_recall_ci_hi": round(cy_ci_hi, 6),
                    "eval_normal_n": n_eval_normal,
                    "eval_fp": fp_n,
                    "fa_per_1000": round(1000.0 * fa_rate, 4),
                    "fa_per_1000_ci_lo": round(1000.0 * fa_ci_lo, 4),
                    "fa_per_1000_ci_hi": round(1000.0 * fa_ci_hi, 4),
                    "meets_fp_budget_9_of_1939": int(online_eligible and fp_n <= fp_budget),
                    "cal_n": int(cal_m["cal_n"]),
                    "cal_fp": int(cal_m["cal_fp"]),
                    "cal_fa_per_1000": cal_m["cal_fa_per_1000"],
                    "threshold": round(float(thresholds_map[method]), 6) if thresholds_map[method] is not None else pd.NA,
                    "median_first_alarm_sec": round(med_first_alarm, 2) if math.isfinite(med_first_alarm) else pd.NA,
                    "median_remaining_sec": round(med_remaining, 2) if math.isfinite(med_remaining) else pd.NA,
                    "hits_before_120s": hits_before_120 if online_eligible else pd.NA,
                    "paired_common_with_A_n": len(paired_events_a) if online_eligible else pd.NA,
                    "paired_median_lead_vs_A_sec": round(paired_med_lead, 2) if (online_eligible and math.isfinite(paired_med_lead)) else pd.NA,
                    "fp_added_vs_A": fp_added,
                    "fp_eliminated_vs_A": fp_eliminated,
                    "fp_shared_with_A": fp_shared,
                    "fp_earlier_than_A_count": fp_earlier_than_a if online_eligible else pd.NA,
                    "fp_cold_start": fp_strata_counts["cold_start"],
                    "fp_post_recording_break": fp_strata_counts["post_recording_break"],
                    "fp_continuous": fp_strata_counts["continuous"],
                }
            )

            # Coverage & staleness diagnostics per method.
            unscorable_reasons = _count_nonempty([d.miss_or_unscorable_reason for d in decs if not d.scorable])
            coverage_rows.append(
                {
                    "method": method,
                    "role": role,
                    "eval_total_cycles": n_eval_total,
                    "scorable_cycles": scorable_n,
                    "unscorable_cycles": unscorable_n,
                    "coverage_rate": round(coverage_rate, 6),
                    "eval_pos_unscorable": sum(1 for p in pos_positions if not decs[int(p)].scorable),
                    "cold_start_cycles": sum(1 for s in eval_strata if s == "cold_start"),
                    "post_recording_break_cycles": sum(1 for s in eval_strata if s == "post_recording_break"),
                    "continuous_cycles": sum(1 for s in eval_strata if s == "continuous"),
                    "total_temp_sparse_stale_sec": int(sum(c.temp_sparse_stale_sec for c in eval_telemetry)),
                    "total_temp_break_stale_sec": int(sum(c.temp_break_stale_sec for c in eval_telemetry)),
                    "cycles_with_temp_sparse_stale": int(sum(1 for c in eval_telemetry if c.temp_sparse_stale_sec > 0)),
                    "cycles_with_temp_break_stale": int(sum(1 for c in eval_telemetry if c.temp_break_stale_sec > 0)),
                    "total_valve_sparse_stale_sec": int(sum(c.valve_sparse_stale_sec for c in eval_telemetry)),
                    "total_valve_break_stale_sec": int(sum(c.valve_break_stale_sec for c in eval_telemetry)),
                    "fallback_insufficient_history": int(sum(d.fallback_insufficient_history for d in decs)),
                    "fallback_valve_invalid": int(sum(d.fallback_valve_invalid for d in decs)),
                    "fallback_missing_reference": int(sum(d.fallback_missing_reference for d in decs)),
                    "total_samples_evaluated": int(sum(d.total_samples_evaluated for d in decs)),
                    "unscorable_reasons_json": json.dumps(unscorable_reasons, sort_keys=True),
                }
            )

        # Build events.csv (all 6 positive cycles x all methods).
        event_rows: list[dict[str, Any]] = []
        for pos in pos_positions:
            p = int(pos)
            cyc = eval_telemetry[p]
            a_dec = decisions["A"][p]
            n_samples_0_119 = sum(1 for s in cyc.temp_samples if s.arrival_sec <= 119)
            for method in METHOD_ORDER:
                role, online_eligible = METHOD_ROLES[method]
                dec = decisions[method][p]
                thr = thresholds_map[method]
                rem = (
                    round(cyc.duration_sec - dec.first_alarm_sec, 2)
                    if (online_eligible and dec.alarm and dec.first_alarm_sec is not None)
                    else pd.NA
                )
                delta_a = (
                    int(dec.first_alarm_sec - a_dec.first_alarm_sec)
                    if (online_eligible and dec.alarm and dec.first_alarm_sec is not None and a_dec.first_alarm_sec is not None)
                    else pd.NA
                )
                event_rows.append(
                    {
                        "event_id": int(eval_df.loc[p, "event_id"]),
                        "anon_cycle_idx": int(eval_df.loc[p, "anon_cycle_idx"]),
                        "start_dt": str(eval_df.loc[p, "meta_start_dt"]),
                        "cycle_duration_sec": round(cyc.duration_sec, 2),
                        "horizon_sec": int(cyc.horizon_end_s),
                        "stratum": eval_strata[p],
                        "cycles_in_run": int(run_counts[p]),
                        "real_temp_samples_in_horizon": int(len(cyc.temp_samples)),
                        "real_temp_samples_0_119": int(n_samples_0_119),
                        "method": method,
                        "role": role,
                        "scorable": int(dec.scorable),
                        "hit": int(dec.alarm),
                        "first_alarm_sec": dec.first_alarm_sec if (online_eligible and dec.first_alarm_sec is not None) else pd.NA,
                        "remaining_sec": rem,
                        "trigger_signal": dec.trigger_signal,
                        "cycle_score": round(dec.cycle_score, 6) if math.isfinite(dec.cycle_score) else pd.NA,
                        "threshold": round(float(thr), 6) if thr is not None else pd.NA,
                        "real_samples_until_alarm": dec.samples_until_alarm if (online_eligible and dec.samples_until_alarm is not None) else pd.NA,
                        "delta_sec_vs_A": delta_a,
                        "miss_reason": _diagnose_miss_reason(method, dec, thr),
                    }
                )

        comp_df = pd.DataFrame(comparison_rows)
        events_df = pd.DataFrame(event_rows)
        fa_df = pd.DataFrame(false_alarm_rows)
        cov_df = pd.DataFrame(coverage_rows)

        comp_path = out_dir / "comparison.csv"
        events_path = out_dir / "events.csv"
        fa_path = out_dir / "false_alarms.csv"
        cov_path = out_dir / "coverage.csv"

        comp_df.to_csv(comp_path, index=False, encoding="utf-8")
        events_df.to_csv(events_path, index=False, encoding="utf-8")
        fa_df.to_csv(fa_path, index=False, encoding="utf-8")
        cov_df.to_csv(cov_path, index=False, encoding="utf-8")

        # Online qualification ranking among primary online methods meeting <= 9/1939 budget.
        primary_df = comp_df[comp_df["role"] == "primary_online"].copy()
        qualified = primary_df[primary_df["meets_fp_budget_9_of_1939"] == 1].copy()
        if not qualified.empty:
            qualified = qualified.sort_values(
                by=["event_hits", "median_first_alarm_sec", "eval_fp"],
                ascending=[False, True, True],
                na_position="last",
            )
            online_ranking = qualified["method"].tolist()
        else:
            online_ranking = []

        # Render publication-grade comparison and per-event timeline figures.
        fig_sizes = render_benchmark_figures(
            comp_df,
            events_df,
            eval_df,
            eval_telemetry,
            pos_positions,
            envelope,
            cfg,
            root,
        )

        # Detailed B vs A and D vs online diagnostics.
        b_added_fp_cycles = sorted(int(eval_df.loc[i, "anon_cycle_idx"]) for i in (b_fp_set - a_fp_set))
        b_earlier_fp_cycles = sorted(
            int(eval_df.loc[i, "anon_cycle_idx"])
            for i in (b_fp_set & a_fp_set)
            if decisions["B"][i].first_alarm_sec is not None
            and decisions["A"][i].first_alarm_sec is not None
            and decisions["B"][i].first_alarm_sec < decisions["A"][i].first_alarm_sec
        )
        d_complement_of_a = [
            int(eval_df.loc[int(p), "event_id"])
            for p in pos_positions
            if decisions["D"][int(p)].alarm and not decisions["A"][int(p)].alarm
        ]
        d_complement_of_b = [
            int(eval_df.loc[int(p), "event_id"])
            for p in pos_positions
            if decisions["D"][int(p)].alarm and not decisions["B"][int(p)].alarm
        ]

        eval_summary = {
            "stage": "evaluate_complete",
            "source_fit_dir": str(run_dir.relative_to(root)).replace("\\", "/") if run_dir.is_relative_to(root) else str(run_dir),
            "output_dir": str(out_dir.relative_to(root)).replace("\\", "/") if out_dir.is_relative_to(root) else str(out_dir),
            "git_head": _read_git_head(root),
            "config_sha256": current_cfg_sha,
            "fingerprint_verified": True,
            "retraining_performed": False,
            "split_counts": split_info,
            "eval_strata_counts": {
                "cold_start": sum(1 for s in eval_strata if s == "cold_start"),
                "post_recording_break": sum(1 for s in eval_strata if s == "post_recording_break"),
                "continuous": sum(1 for s in eval_strata if s == "continuous"),
            },
            "eval_normal_strata_counts": {
                "cold_start": sum(1 for i in norm_positions if eval_strata[int(i)] == "cold_start"),
                "post_recording_break": sum(1 for i in norm_positions if eval_strata[int(i)] == "post_recording_break"),
                "continuous": sum(1 for i in norm_positions if eval_strata[int(i)] == "continuous"),
            },
            "online_fp_budget": fp_budget,
            "primary_online_qualified_ranking": online_ranking,
            "b_vs_a_audit": {
                "b_superset_of_a_fp_verified": True,
                "a_fp_count": len(a_fp_set),
                "b_fp_count": len(b_fp_set),
                "b_added_fp_cycles": b_added_fp_cycles,
                "b_earlier_already_fp_cycles": b_earlier_fp_cycles,
            },
            "d_offline_complement": {
                "events_hit_by_D_missed_by_A": d_complement_of_a,
                "events_hit_by_D_missed_by_B": d_complement_of_b,
            },
            "paired_common_hit_comparisons": paired_details,
            "figures": fig_sizes,
        }
        summary_path = out_dir / "evaluation_summary.json"
        _write_json(summary_path, eval_summary)

        _assert_no_barcodes_leaked(
            [unlabeled_path, comp_path, events_path, fa_path, cov_path, summary_path],
            forbidden_barcodes,
        )

        LOGGER.info(
            "EVALUATE complete: eval=%d (norm=%d, pos=%d, events=%d) qualified_primary=%s figures=%s",
            n_eval_total,
            n_eval_normal,
            n_pos_cycles,
            n_pos_events,
            online_ranking,
            fig_sizes,
        )
        for row in comparison_rows:
            LOGGER.info(
                "RESULT method=%-17s role=%-19s cov=%.4f ev=%d/%d fp=%d/%d (%.2f/1k) med_t=%s <120s=%s",
                row["method"],
                row["role"],
                row["coverage_rate"],
                row["event_hits"],
                row["event_total"],
                row["eval_fp"],
                row["eval_normal_n"],
                row["fa_per_1000"],
                row["median_first_alarm_sec"],
                row["hits_before_120s"],
            )
        return eval_summary
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def _event_first_hit_map(
    decs: Sequence[OnlineDecision],
    pos_positions: np.ndarray,
    event_ids: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Aggregate cycle decisions by event_id, recording earliest alarm time if hit."""
    out: dict[int, dict[str, Any]] = {}
    for p in pos_positions:
        idx = int(p)
        eid = int(event_ids[idx])
        dec = decs[idx]
        cur = out.setdefault(eid, {"hit": False, "first_alarm_sec": None})
        if dec.alarm:
            cur["hit"] = True
            if dec.first_alarm_sec is not None:
                if cur["first_alarm_sec"] is None or dec.first_alarm_sec < cur["first_alarm_sec"]:
                    cur["first_alarm_sec"] = int(dec.first_alarm_sec)
    return out


# ---------------------------------------------------------------------------
# Publication-Grade SVG -> PyMuPDF PNG Figures
# ---------------------------------------------------------------------------


def render_benchmark_figures(
    comp_df: pd.DataFrame,
    events_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    eval_telemetry: Sequence[CycleTelemetry],
    pos_positions: np.ndarray,
    envelope: Mapping[str, Any],
    cfg: Mapping[str, Any],
    root: Path,
) -> dict[str, tuple[int, int]]:
    """Render method comparison and per-event timeline PNG figures under reports/figures/."""
    plot_cfg = cfg["plot"]
    pal = plot_cfg["palette"]
    dpi = int(plot_cfg["dpi"])
    fig_dir = _resolve(root, cfg["outputs"]["figures_dir"])
    prefix = str(cfg["outputs"]["figure_prefix"])

    sizes: dict[str, tuple[int, int]] = {}
    fig1_path = fig_dir / f"{prefix}_fig1_method_comparison.png"
    svg1 = _build_comparison_svg(comp_df, plot_cfg, pal, int(cfg["calibration"]["fp_budget_max"]))
    sizes[fig1_path.name] = _render_svg_to_png(svg1, fig1_path, dpi)

    fig2_path = fig_dir / f"{prefix}_fig2_event_timelines.png"
    svg2 = _build_event_timelines_svg(
        events_df, eval_df, eval_telemetry, pos_positions, envelope, plot_cfg, pal
    )
    sizes[fig2_path.name] = _render_svg_to_png(svg2, fig2_path, dpi)
    return sizes


def _build_comparison_svg(
    comp_df: pd.DataFrame,
    plot_cfg: Mapping[str, Any],
    pal: Mapping[str, str],
    fp_budget: int,
) -> str:
    """Build two-panel method comparison SVG (FP/1000 & hits + online timing)."""
    display_methods = ["A", "B", "C10", "E", "F", "A_temp", "C5", "C20", "D", "T"]
    sub = comp_df.set_index("method").loc[[m for m in display_methods if m in comp_df["method"].values]]

    w, h = 1380, 660
    lines = _svg_header(w, h, str(plot_cfg["bg"]))
    lines.append(
        '<text x="44" y="40" class="title">CU308 Retrospective Out-of-Time Benchmark (Nov 9-30, N = 1,945; 6 Events)</text>'
    )
    lines.append(
        '<text x="44" y="62" class="subtitle">'
        'Primary online: A, B, C10, E, F | Sensitivity: C5, C20 | Temp baseline: A_temp | Offline: D | Transfer: T (CU412)'
        '</text>'
    )

    role_color = {
        "primary_online": pal["blue"],
        "temp_baseline": pal["sky"],
        "sensitivity": pal["green"],
        "offline": pal["purple"],
        "transfer": pal["vermilion"],
    }

    # Panel A: False Alarms per 1,000 normal cycles (with 95% Wilson CI) & Event Hits.
    ax0, ay0, aw, ah = 155, 130, 560, 440
    lines.append('<text x="44" y="102" class="panel-title">A. Normal False Alarms per 1,000 Cycles (95% Wilson CI) &amp; Event Hits</text>')

    eval_norm_n = int(sub["eval_normal_n"].iloc[0]) if len(sub) else 1939
    budget_per_1k = 1000.0 * fp_budget / max(1, eval_norm_n)
    max_ci = float(sub["fa_per_1000_ci_hi"].max()) if len(sub) else 10.0
    x_max = max(10.0, math.ceil(max(max_ci * 1.12, budget_per_1k * 1.5) / 5.0) * 5.0)

    for tick_i in range(6):
        val = x_max * tick_i / 5.0
        tx = ax0 + (val / x_max) * aw
        lines.append(f'<line x1="{tx:.1f}" y1="{ay0}" x2="{tx:.1f}" y2="{ay0 + ah}" stroke="{plot_cfg["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ay0 + ah + 18}" text-anchor="middle" class="tick">{val:.1f}</text>')

    bx = ax0 + (budget_per_1k / x_max) * aw
    lines.append(f'<line x1="{bx:.1f}" y1="{ay0}" x2="{bx:.1f}" y2="{ay0 + ah}" stroke="{pal["vermilion"]}" stroke-width="1.5" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{bx + 4:.1f}" y="{ay0 - 6}" class="tick" style="fill:{pal["vermilion"]}">Budget {fp_budget}/{eval_norm_n} ({budget_per_1k:.2f}/1k)</text>')
    lines.append(f'<line x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 42}" text-anchor="middle" class="axis-label">False Alarms per 1,000 Normal Cycles</text>')

    # Panel B: Median First Alarm Time (s) for online methods (D explicitly annotated as offline).
    bx0, by0, bw, bh = 865, 130, 440, 440
    lines.append('<text x="770" y="102" class="panel-title">B. Median First Alarm Time on Hit Events (s, Online Only)</text>')
    t_max = 600.0
    for tick_s in (0, 120, 240, 360, 480, 600):
        tx = bx0 + (tick_s / t_max) * bw
        lines.append(f'<line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh}" stroke="{plot_cfg["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{by0 + bh + 18}" text-anchor="middle" class="tick">{tick_s}</text>')
    x120 = bx0 + (120.0 / t_max) * bw
    lines.append(f'<line x1="{x120:.1f}" y1="{by0}" x2="{x120:.1f}" y2="{by0 + bh}" stroke="{pal["orange"]}" stroke-width="1.4" stroke-dasharray="4,4"/>')
    lines.append(f'<text x="{x120 + 4:.1f}" y="{by0 - 6}" class="tick" style="fill:{pal["orange"]}">120 s (A heat start)</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{by0 + bh + 42}" text-anchor="middle" class="axis-label">Median First Alarm Time from Cure Start (s)</text>')

    n_rows = len(sub)
    step_y = ah / max(1, n_rows)
    for idx, (m_name, row) in enumerate(sub.iterrows()):
        yc = ay0 + (idx + 0.5) * step_y
        col = role_color.get(str(row["role"]), pal["slate"])
        lines.append(f'<text x="{ax0 - 12}" y="{yc + 4:.1f}" text-anchor="end" class="axis-label">{escape(str(m_name))}</text>')

        fa = float(row["fa_per_1000"])
        ci_lo = float(row["fa_per_1000_ci_lo"])
        ci_hi = float(row["fa_per_1000_ci_hi"])
        bar_w = max(2.0, min(fa, x_max) / x_max * aw)
        lines.append(f'<rect x="{ax0}" y="{yc - 10:.1f}" width="{bar_w:.1f}" height="20" fill="{col}" fill-opacity="0.85" rx="2"/>')
        x_lo = ax0 + (min(ci_lo, x_max) / x_max) * aw
        x_hi = ax0 + (min(ci_hi, x_max) / x_max) * aw
        lines.append(f'<line x1="{x_lo:.1f}" y1="{yc:.1f}" x2="{x_hi:.1f}" y2="{yc:.1f}" stroke="{pal["slate"]}" stroke-width="1.4"/>')
        lines.append(f'<line x1="{x_lo:.1f}" y1="{yc - 4:.1f}" x2="{x_lo:.1f}" y2="{yc + 4:.1f}" stroke="{pal["slate"]}" stroke-width="1.4"/>')
        lines.append(f'<line x1="{x_hi:.1f}" y1="{yc - 4:.1f}" x2="{x_hi:.1f}" y2="{yc + 4:.1f}" stroke="{pal["slate"]}" stroke-width="1.4"/>')
        hit_txt = f'{fa:.2f}/1k | {int(row["event_hits"])}/{int(row["event_total"])} hits'
        lines.append(f'<text x="{x_hi + 6:.1f}" y="{yc + 4:.1f}" class="val">{escape(hit_txt)}</text>')

        # Panel B entry
        lines.append(f'<text x="{bx0 - 12}" y="{yc + 4:.1f}" text-anchor="end" class="axis-label">{escape(str(m_name))}</text>')
        if int(row["online_eligible"]) == 0:
            lines.append(f'<text x="{bx0 + 12}" y="{yc + 4:.1f}" class="tick" style="fill:{pal["purple"]}">Offline post-cycle review (excluded from speed ranking)</text>')
        elif pd.isna(row["median_first_alarm_sec"]):
            lines.append(f'<text x="{bx0 + 12}" y="{yc + 4:.1f}" class="tick">NA (0 hits)</text>')
        else:
            med_t = float(row["median_first_alarm_sec"])
            tb_w = max(2.0, min(med_t, t_max) / t_max * bw)
            lines.append(f'<rect x="{bx0}" y="{yc - 10:.1f}" width="{tb_w:.1f}" height="20" fill="{col}" fill-opacity="0.85" rx="2"/>')
            early_n = int(row["hits_before_120s"]) if pd.notna(row["hits_before_120s"]) else 0
            lines.append(f'<text x="{bx0 + tb_w + 6:.1f}" y="{yc + 4:.1f}" class="val">{med_t:.0f} s (&lt;120s: {early_n})</text>')

    # Legend at bottom
    leg_items = [
        ("Primary Online (A, B, C10, E, F)", pal["blue"]),
        ("Temp Baseline (A_temp)", pal["sky"]),
        ("Sensitivity (C5, C20)", pal["green"]),
        ("Offline (D)", pal["purple"]),
        ("CU412 Transfer (T)", pal["vermilion"]),
    ]
    lx = 44
    for lbl, col in leg_items:
        lines.append(f'<rect x="{lx}" y="628" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 18}" y="638" class="legend">{escape(lbl)}</text>')
        lx += 245

    lines.append("</svg>")
    return "\n".join(lines)


def _build_event_timelines_svg(
    events_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    eval_telemetry: Sequence[CycleTelemetry],
    pos_positions: np.ndarray,
    envelope: Mapping[str, Any],
    plot_cfg: Mapping[str, Any],
    pal: Mapping[str, str],
) -> str:
    """Build a 2x3 multi-panel timeline SVG for all candidate positive events (no barcodes)."""
    w, h = 1440, 860
    lines = _svg_header(w, h, str(plot_cfg["bg"]))
    lines.append(
        '<text x="44" y="38" class="title">CU308 Candidate Positive Events: Temperature Traces, Real Samples, and First-Alarm Timelines</text>'
    )
    lines.append(
        '<text x="44" y="60" class="subtitle">'
        'Blue line: held temp | Blue dots: real arrivals | Red dashed: local A limit | Gray dashed: fit median | Shaded: 0-119 s early window'
        '</text>'
    )

    heat_limit = np.asarray(envelope["heat_limit"], dtype=np.float64)
    fit_med = np.asarray(envelope["fit_temp_median"], dtype=np.float64)
    marker_methods = [
        ("A", pal["slate"]),
        ("B", pal["vermilion"]),
        ("C10", pal["green"]),
        ("E", pal["orange"]),
        ("F", pal["purple"]),
        ("T", pal["sky"]),
    ]

    # Legend strip for alarm vertical markers
    lx = 44
    for m_name, col in marker_methods:
        lines.append(f'<line x1="{lx}" y1="80" x2="{lx + 18}" y2="80" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 24}" y="84" class="legend">{m_name}</text>')
        lx += 95
    lines.append(f'<text x="{lx + 20}" y="84" class="legend">D (offline) status shown in panel header</text>')

    cols_n = 3
    pw, ph = 395, 250
    gx, gy = 70, 115
    x_origin, y_origin = 68, 128

    for panel_i, pos in enumerate(pos_positions[:6]):
        p = int(pos)
        cyc = eval_telemetry[p]
        eid = int(eval_df.loc[p, "event_id"])
        anon_idx = int(eval_df.loc[p, "anon_cycle_idx"])
        start_dt = str(eval_df.loc[p, "meta_start_dt"])

        r_idx = panel_i // cols_n
        c_idx = panel_i % cols_n
        px = x_origin + c_idx * (pw + gx)
        py = y_origin + r_idx * (ph + gy)

        ev_sub = events_df[events_df["anon_cycle_idx"] == anon_idx].set_index("method")
        d_hit = int(ev_sub.loc["D", "hit"]) if "D" in ev_sub.index else 0
        d_badge = "D:HIT" if d_hit else "D:MISS"

        lines.append(
            f'<text x="{px}" y="{py - 12}" class="panel-title">'
            f'Event {eid} (Cycle #{anon_idx}, {escape(start_dt)}) [{d_badge}]</text>'
        )

        x_max = max(60.0, float(cyc.horizon_end_s))
        t_ticks = np.arange(len(cyc.temp_val), dtype=np.float64)
        lim_slice = heat_limit[: len(cyc.temp_val)]
        med_slice = fit_med[: len(cyc.temp_val)]
        all_vals = np.concatenate([
            cyc.temp_val[np.isfinite(cyc.temp_val)],
            lim_slice[np.isfinite(lim_slice)],
            med_slice[np.isfinite(med_slice)],
        ])
        if len(all_vals) > 0:
            y_lo = math.floor(float(np.min(all_vals)) / 10.0) * 10.0
            y_hi = math.ceil(float(np.max(all_vals)) / 10.0) * 10.0
            if y_hi <= y_lo:
                y_hi = y_lo + 10.0
        else:
            y_lo, y_hi = 0.0, 100.0

        def map_x(sec: float) -> float:
            return px + (max(0.0, min(x_max, sec)) / x_max) * pw

        def map_y(val: float) -> float:
            return py + ph - (max(y_lo, min(y_hi, val)) - y_lo) / (y_hi - y_lo) * ph

        # Shaded 0-119s early window
        x_early_end = map_x(min(120.0, x_max))
        lines.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{x_early_end - px:.1f}" height="{ph:.1f}" fill="#F1F5F9"/>')

        # Grid & axes
        for yt in np.linspace(y_lo, y_hi, 5):
            yy = map_y(float(yt))
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{plot_cfg["grid"]}" stroke-width="1"/>')
            lines.append(f'<text x="{px - 6}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yt:.0f}</text>')
        for xt in (0, 120, 240, 360, 480, 600):
            if xt <= x_max:
                xx = map_x(float(xt))
                lines.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{plot_cfg["grid"]}" stroke-width="1"/>')
                lines.append(f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" class="tick">{xt}</text>')
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="{pal["slate"]}" stroke-width="1.1"/>')
        lines.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 32}" text-anchor="middle" class="tick">Elapsed time (s)</text>')
        if c_idx == 0:
            lines.append(f'<text x="{px - 40}" y="{py + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 {px - 40} {py + ph / 2:.1f})" class="tick">Temp (deg C)</text>')

        # Reference curves
        for arr, stroke_col, dash in ((med_slice, pal["gray"], "4,3"), (lim_slice, pal["vermilion"], "6,3")):
            pts = [f"{map_x(float(t_ticks[k])):.1f},{map_y(float(arr[k])):.1f}" for k in range(len(arr)) if math.isfinite(float(arr[k]))]
            if len(pts) >= 2:
                lines.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{stroke_col}" stroke-width="1.5" stroke-dasharray="{dash}"/>')

        # Observed held temperature curve
        pts_obs = [f"{map_x(float(t_ticks[k])):.1f},{map_y(float(cyc.temp_val[k])):.1f}" for k in range(len(cyc.temp_val)) if bool(cyc.temp_valid[k])]
        if len(pts_obs) >= 2:
            lines.append(f'<polyline points="{" ".join(pts_obs)}" fill="none" stroke="{pal["blue"]}" stroke-width="2.0"/>')

        # Actual sample arrival markers
        for sample in cyc.temp_samples:
            sx = map_x(sample.t_rel_sec)
            sy = map_y(sample.val)
            lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.2" fill="{pal["blue"]}"/>')

        # Vertical alarm lines & concise bottom summary line per panel
        summary_parts: list[str] = []
        used_slots: list[tuple[float, int]] = []
        for m_name, col in marker_methods:
            if m_name not in ev_sub.index:
                continue
            row_m = ev_sub.loc[m_name]
            if int(row_m["hit"]) == 1 and pd.notna(row_m["first_alarm_sec"]):
                sec_hit = int(row_m["first_alarm_sec"])
                xx = map_x(float(sec_hit))
                lines.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="{col}" stroke-width="1.6"/>')
                # Stagger vertical label placement if alarm lines are close.
                tier = sum(1 for prev_x, _ in used_slots if abs(prev_x - xx) < 28.0)
                used_slots.append((xx, tier))
                ly = py + 14 + (tier % 4) * 13
                lines.append(f'<text x="{xx + 3:.1f}" y="{ly:.1f}" class="val" style="fill:{col}">{m_name}:{sec_hit}s</text>')
                summary_parts.append(f"{m_name}={sec_hit}s")
            else:
                summary_parts.append(f"{m_name}=--")
        lines.append(
            f'<text x="{px}" y="{py + ph + 50}" class="tick">{escape(" | ".join(summary_parts))}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)
