"""Standalone frozen H0 blind replay entry for B02 (CU914 & CU920).

Strictly uses the verified frozen snapshot under ``experiments/b02_cu914_cu920_h0_v1/snapshot``
and feeds ONLY the 4 frozen H0 channels (barcode, temp, pressure, valve) into H0.
Diagnostic channels (IDRecipe, FAW, DM_*, Setpoint) are extracted into a separate
post-hoc context table and NEVER enter H0 fitting, calibration, or replay.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import yaml

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
SNAP_SRC = EXP_DIR / "snapshot" / "src"
if not (SNAP_SRC / "capsule_leak_pred").is_dir():
    raise FileNotFoundError(f"Verified H0 snapshot not found at {SNAP_SRC}")
if str(SNAP_SRC) not in sys.path:
    sys.path.insert(0, str(SNAP_SRC))

from capsule_leak_pred.evaluation.h_timely_v5 import (  # noqa: E402
    _h0_matrix_max,
    _score_df_to_matrices,
    validate_v5_timing_config,
)
from capsule_leak_pred.evaluation.transfer_v3 import (  # noqa: E402
    FPCAR20FallbackScorerV3,
    RealTimeRouteAModelV3,
    TargetHistorySeedV3,
    _rt_lightweight_input,
    build_transfer_input_v3,
    estimate_measurement_resolution,
    fit_transfer_reference_v3,
    split_telemetry_and_labels_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import (  # noqa: E402
    CycleDecisionV4,
    compute_config_hash_v4,
    run_reference_replay_v4,
    upgrade_transfer_input_v3_to_v4,
)
from capsule_leak_pred.features.stage_selection import (  # noqa: E402
    MachineTelemetry,
    _clean_temperature,
    _detect_causal_exhaust_anchor,
    _detect_value_change_fresh,
)
from capsule_leak_pred.models.reference_v4 import make_reference_policy_v4  # noqa: E402

LOGGER = logging.getLogger("b02_cu914_cu920_h0_v1")

SECONDS_PER_DAY = 86400
MAX_INT64_EXCLUSIVE_FLOAT = float(1 << 63)
REQUIRED_SNAPSHOT_YAMLS = (
    "joint_core.yaml",
    "transfer_v4.yaml",
    "h_timely_v5.yaml",
    "batch_candidates.yaml",
)

H0_TAG_SUFFIXES = {
    "INF_Barcode_Actual": "barcode",
    "INF_TemperatureLeakyBladder_Actual": "temp",
    "CU_PressureInBladder_Actual": "pressure",
    "CU_PercentageControlValveOpenPressureInBladder_Actual": "valve",
}

DIAG_TAG_SUFFIXES = {
    "INF_IDRecipe_Actual": "recipe",
    "FAW_FaultBladderLeakage_Actual": "faw",
    "DM_DeltaLeakyBladder_Actual": "dm_delta",
    "DM_MinMaxLeakyBladder_Actual": "dm_minmax",
    "DM_TemperatureAverageLeakyBladder_Actual": "dm_avg",
    "CU_PressureInBladder_Setpoint": "setpoint",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_clean_json(v) for v in obj.tolist()]
    return obj


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean_json(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _parse_epoch_timestamp(epoch_iso: str, timezone: str) -> pd.Timestamp:
    ts = pd.Timestamp(str(epoch_iso))
    return ts.tz_localize(timezone) if ts.tzinfo is None else ts.tz_convert(timezone)


def _sec_to_iso(epoch_ts: pd.Timestamp, sec: float | int) -> str:
    if isinstance(sec, (int, np.integer)):
        return (epoch_ts + pd.Timedelta(seconds=int(sec))).isoformat()
    fval = float(sec)
    if not math.isfinite(fval):
        return ""
    return (epoch_ts + pd.Timedelta(seconds=int(fval) if fval.is_integer() else fval)).isoformat()


def load_snapshot_configs(snap_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    cfg_dir = snap_dir / "configs"
    cfgs: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for fn in REQUIRED_SNAPSHOT_YAMLS:
        p = cfg_dir / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen config: {p}")
        cfgs[fn] = yaml.safe_load(p.read_text(encoding="utf-8"))
        hashes[fn] = _file_sha256(p)
    return cfgs, hashes


def read_machine_channels_from_zip(
    zip_path: Path,
    machine: str,
    slices: Sequence[str],
    expected_seconds: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Read 4 H0 channels and 6 diagnostic channels cleanly across contiguous slices inside zip.

    Non-Good or empty values become NaN (numeric) or "" (string) with zero imputation.
    Verifies strict 1-second monotonic timestamp continuity on the primary barcode stream
    across all slices (zero gaps, zero duplicates, zero backward jumps).
    """
    for sname in slices:
        if "probe_only" in sname:
            raise ValueError(f"Forbidden probe_only slice requested: {sname}")

    h0_map = {f"{machine}_CU_{sfx}": key for sfx, key in H0_TAG_SUFFIXES.items()}
    diag_map = {f"{machine}_CU_{sfx}": key for sfx, key in DIAG_TAG_SUFFIXES.items()}
    bc_tag = f"{machine}_CU_INF_Barcode_Actual"

    h0_pieces: dict[str, list[np.ndarray]] = {k: [] for k in h0_map.values()}
    diag_pieces: dict[str, list[np.ndarray]] = {k: [] for k in diag_map.values()}
    slice_audit: list[dict[str, Any]] = []
    prev_slice_last_sec: int | None = None

    read_opts = pacsv.ReadOptions(skip_rows=1, block_size=16 << 20)
    conv_opts = pacsv.ConvertOptions(
        include_columns=["Tag", "TimeStamp", "QualityState", "Value"],
        column_types={
            "Tag": pa.string(),
            "TimeStamp": pa.string(),
            "QualityState": pa.string(),
            "Value": pa.string(),
        },
    )

    with zipfile.ZipFile(zip_path, "r") as zf:
        for sname in slices:
            LOGGER.info("Streaming %s :: %s", machine, sname)
            slice_ts_pieces: list[np.ndarray] = []
            with zf.open(sname) as f:
                reader = pacsv.open_csv(f, read_options=read_opts, convert_options=conv_opts)
                for block in reader:
                    tag_col = block.column(0)
                    ts_col = block.column(1)
                    qual_col = block.column(2)
                    val_col = block.column(3)
                    for tag in tag_col.unique().to_pylist():
                        if tag in h0_map:
                            key = h0_map[tag]
                            mask = pc.equal(tag_col, tag)
                            q_sub = pc.filter(qual_col, mask)
                            v_sub = pc.filter(val_col, mask)
                            if tag == bc_tag:
                                ts_sub = pc.filter(ts_col, mask)
                                ts_sec = pc.strptime(
                                    pc.utf8_slice_codeunits(ts_sub, 0, 19),
                                    format="%m/%d/%Y %H:%M:%S",
                                    unit="s",
                                ).cast(pa.int64())
                                slice_ts_pieces.append(ts_sec.to_numpy(zero_copy_only=False))
                            valid = pc.and_(pc.equal(q_sub, "Good"), pc.not_equal(v_sub, ""))
                            clean = pc.if_else(valid, v_sub, None)
                            dtype = pa.float64() if key == "barcode" else pa.float32()
                            h0_pieces[key].append(pc.cast(clean, dtype).to_numpy(zero_copy_only=False))
                        elif tag in diag_map:
                            key = diag_map[tag]
                            mask = pc.equal(tag_col, tag)
                            q_sub = pc.filter(qual_col, mask)
                            v_sub = pc.filter(val_col, mask)
                            valid = pc.and_(pc.equal(q_sub, "Good"), pc.not_equal(v_sub, ""))
                            if key == "recipe":
                                clean = pc.if_else(valid, v_sub, "")
                                diag_pieces[key].append(np.asarray(clean.to_pylist(), dtype=object))
                            elif key == "faw":
                                is_true = pc.and_(
                                    valid,
                                    pc.is_in(v_sub, value_set=pa.array(["1", "True", "true", "1.0"])),
                                )
                                diag_pieces[key].append(
                                    np.asarray(is_true.to_pylist(), dtype=np.int8)
                                )
                            else:
                                clean = pc.if_else(valid, v_sub, None)
                                diag_pieces[key].append(
                                    pc.cast(clean, pa.float32()).to_numpy(zero_copy_only=False)
                                )

            if not slice_ts_pieces:
                raise ValueError(f"{machine}: slice {sname} missing {bc_tag}")
            s_ts = np.concatenate(slice_ts_pieces)
            diffs = np.diff(s_ts)
            if diffs.size > 0 and not bool(np.all(diffs == 1)):
                bad_pos = int(np.flatnonzero(diffs != 1)[0])
                raise ValueError(
                    f"{machine}: non-1s timestamp step in {sname} at idx={bad_pos}: "
                    f"delta={int(diffs[bad_pos])}s"
                )
            if prev_slice_last_sec is not None and int(s_ts[0]) != prev_slice_last_sec + 1:
                raise ValueError(
                    f"{machine}: slice stitch discontinuity before {sname}: "
                    f"gap={int(s_ts[0]) - prev_slice_last_sec}s (expected 1s)"
                )
            prev_slice_last_sec = int(s_ts[-1])
            slice_audit.append({
                "slice": sname,
                "seconds": int(len(s_ts)),
                "start_utc_naive": pd.Timestamp(int(s_ts[0]), unit="s").isoformat(),
                "end_utc_naive": pd.Timestamp(int(s_ts[-1]), unit="s").isoformat(),
                "strict_1s_monotonic": True,
            })

    h0_ch = {k: np.concatenate(v) for k, v in h0_pieces.items() if v}
    diag_ch = {k: np.concatenate(v) for k, v in diag_pieces.items() if v}

    for k in H0_TAG_SUFFIXES.values():
        if k not in h0_ch or len(h0_ch[k]) != expected_seconds:
            raise ValueError(
                f"{machine}: H0 channel {k} length {len(h0_ch.get(k, []))} != {expected_seconds}"
            )
    for k, arr in diag_ch.items():
        if len(arr) != expected_seconds:
            raise ValueError(f"{machine}: diag channel {k} length {len(arr)} != {expected_seconds}")
    return h0_ch, diag_ch, slice_audit


def build_cycles_from_barcode(barcode: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build chronological cycle start indices from first appearance of Good positive integer barcodes.

    Returns (starts, barcodes_int64_aligned_to_starts, stats).
    Barcodes are ONLY used for separate post-hoc diagnostic alignment and never enter H0.
    """
    bc_raw = np.asarray(barcode, dtype=np.float64)
    finite = np.isfinite(bc_raw)
    positive = finite & (bc_raw > 0.0)
    pos_int = positive & (bc_raw < MAX_INT64_EXCLUSIVE_FLOAT) & (np.floor(bc_raw) == bc_raw)

    bc = np.zeros(len(bc_raw), dtype=np.int64)
    bc[pos_int] = bc_raw[pos_int].astype(np.int64)
    uniq_vals, first_idx = np.unique(bc, return_index=True)
    keep = uniq_vals > 0
    order = np.argsort(first_idx[keep])
    starts = first_idx[keep][order].astype(np.int64)
    cycle_barcodes = uniq_vals[keep][order].astype(np.int64)
    stats = {
        "barcode_good_pos_int_seconds": int(np.sum(pos_int)),
        "barcode_bad_or_nonpos_seconds": int(np.sum(~positive)),
        "cycles_built": int(len(starts)),
    }
    return starts, cycle_barcodes, stats


def build_telemetry_from_h0_channels(
    machine: str,
    h0_ch: Mapping[str, np.ndarray],
    core_cfg: Mapping[str, Any],
    *,
    epoch_iso: str,
) -> tuple[MachineTelemetry, np.ndarray, dict[str, Any]]:
    """Construct frozen-contract MachineTelemetry strictly from the 4 H0 channels."""
    starts, cycle_barcodes, bc_stats = build_cycles_from_barcode(h0_ch["barcode"])
    seconds = len(h0_ch["pressure"])
    tz = str(core_cfg["timing"]["timezone"])
    epoch_ts = _parse_epoch_timestamp(epoch_iso, tz)
    epoch_sec = float(epoch_ts.timestamp())
    eps = float(core_cfg["stages"]["value_change_eps"])

    pressure = np.asarray(h0_ch["pressure"], dtype=np.float64)
    temp = _clean_temperature(np.asarray(h0_ch["temp"], dtype=np.float64), core_cfg)
    valve = np.asarray(h0_ch["valve"], dtype=np.float64)
    temp_is_fresh = _detect_value_change_fresh(temp, eps)

    cycle_idx = np.arange(len(starts), dtype=np.int64)
    y = np.zeros(len(starts), dtype=np.int64)
    days = np.floor(starts.astype(np.float64) / float(SECONDS_PER_DAY)).astype(np.int64)
    dates = np.array(
        [(epoch_ts + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%d") for s in starts],
        dtype=object,
    )
    tel = MachineTelemetry(
        machine=machine,
        starts=starts,
        cycle_idx=cycle_idx,
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=temp_is_fresh,
        valve=valve,
        valve_source="csv_valve",
        temp_source_type="held_1hz_export",
        epoch_sec=epoch_sec,
    )
    meta = {
        "seconds": int(seconds),
        "epoch_iso": epoch_iso,
        "timezone": tz,
        "temp_clean_finite_ratio": round(float(np.mean(np.isfinite(temp))), 6) if seconds else 0.0,
        "pressure_finite_ratio": round(float(np.mean(np.isfinite(pressure))), 6) if seconds else 0.0,
        "valve_finite_ratio": round(float(np.mean(np.isfinite(valve))), 6) if seconds else 0.0,
        "temp_fresh_count": int(np.sum(temp_is_fresh)),
        **bc_stats,
    }
    return tel, cycle_barcodes, meta


def _cycle_straddles_boundary(
    pressure: np.ndarray,
    starts: np.ndarray,
    cycle_pos: int,
    boundary_sec: int,
    seconds: int,
    core_cfg: Mapping[str, Any],
) -> tuple[bool, str]:
    s = int(starts[cycle_pos])
    if s >= boundary_sec:
        return False, ""
    next_s_opt = int(starts[cycle_pos + 1]) if cycle_pos + 1 < len(starts) else None
    next_s = next_s_opt if next_s_opt is not None else int(seconds)
    if next_s > boundary_sec:
        return True, "cycle_span_crosses_boundary"
    tcfg = core_cfg["timing"]
    post_span = max(int(tcfg["p4a_max_tau_s"]), int(tcfg["tail_margin_s"]))
    if (next_s - 1 + post_span) < boundary_sec:
        return False, ""
    eff_max_idx = min(boundary_sec - 1, len(pressure) - 1)
    if eff_max_idx < 1:
        return False, ""
    ok, mark, _, _ = _detect_causal_exhaust_anchor(
        pressure,
        s,
        next_s_opt,
        eff_max_idx,
        core_cfg,
        require_pre510=False,
        check_tail_margin=False,
    )
    if ok and mark is not None and (mark + post_span) >= boundary_sec:
        return True, "exhaust_window_crosses_boundary"
    return False, ""


def partition_fit_and_post_fit(
    pressure: np.ndarray,
    starts: np.ndarray,
    days: np.ndarray,
    fit_end_day: int,
    seconds: int,
    core_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    n = len(starts)
    boundary_sec = int(fit_end_day) * SECONDS_PER_DAY
    fit_m = np.zeros(n, dtype=bool)
    excl_fit_m = np.zeros(n, dtype=bool)
    post_m = days >= int(fit_end_day)
    reasons: Counter[str] = Counter()
    for i in np.flatnonzero(days < int(fit_end_day)):
        st, rsn = _cycle_straddles_boundary(pressure, starts, int(i), boundary_sec, seconds, core_cfg)
        if st:
            excl_fit_m[i] = True
            reasons[rsn] += 1
        else:
            fit_m[i] = True
    return fit_m, excl_fit_m, post_m, dict(reasons)


def select_calibration_split(
    pressure: np.ndarray,
    starts: np.ndarray,
    days: np.ndarray,
    post_cids: np.ndarray,
    post_h0_max: np.ndarray,
    initial_cal_end_day: int,
    seconds: int,
    core_cfg: Mapping[str, Any],
    min_cal_rank_n: int,
) -> dict[str, Any]:
    n_post = len(post_cids)
    post_days = days[post_cids]
    max_cand_end = max(int(initial_cal_end_day), int(np.max(days)) + 1)
    attempts = []
    for cand_end in range(int(initial_cal_end_day), max_cand_end + 1):
        boundary_sec = int(cand_end) * SECONDS_PER_DAY
        in_cal = post_days < cand_end
        straddle = np.zeros(n_post, dtype=bool)
        rsns: Counter[str] = Counter()
        for j in np.flatnonzero(in_cal):
            st, rsn = _cycle_straddles_boundary(pressure, starts, int(post_cids[j]), boundary_sec, seconds, core_cfg)
            if st:
                straddle[j] = True
                rsns[rsn] += 1
        cal_sub = in_cal & (~straddle)
        n_sc = int(np.sum(np.isfinite(post_h0_max[cal_sub])))
        attempts.append({
            "cal_end_day_exclusive": int(cand_end),
            "cal_cycles_total": int(np.sum(cal_sub)),
            "cal_cycles_scorable": n_sc,
            "cal_boundary_excluded_n": int(np.sum(straddle)),
        })
        if n_sc >= int(min_cal_rank_n):
            return {
                "cal_end_day_effective": int(cand_end),
                "eval_start_day_effective": int(cand_end),
                "cal_extended_days": int(cand_end - int(initial_cal_end_day)),
                "cal_rank_sufficient": True,
                "cal_n_scorable": n_sc,
                "cal_submask": cal_sub,
                "excl_cal_submask": straddle,
                "eval_submask": post_days >= cand_end,
                "excl_cal_reasons": dict(rsns),
                "attempts": attempts,
            }
    return {
        "cal_end_day_effective": None,
        "eval_start_day_effective": None,
        "cal_extended_days": int(max_cand_end - int(initial_cal_end_day)),
        "cal_rank_sufficient": False,
        "cal_n_scorable": attempts[-1]["cal_cycles_scorable"] if attempts else 0,
        "cal_submask": np.zeros(n_post, dtype=bool),
        "excl_cal_submask": np.zeros(n_post, dtype=bool),
        "eval_submask": np.zeros(n_post, dtype=bool),
        "excl_cal_reasons": {},
        "attempts": attempts,
    }


def extract_diagnostic_cycle_context(
    machine: str,
    starts: np.ndarray,
    cycle_barcodes: np.ndarray,
    diag_ch: Mapping[str, np.ndarray],
    epoch_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Extract per-cycle post-hoc context (barcode, recipe, FAW alarm, DM_*) outside H0."""
    n = len(starts)
    total_s = len(diag_ch["faw"])
    recipe_arr = diag_ch["recipe"]
    faw_arr = diag_ch["faw"]
    dm_del = diag_ch["dm_delta"]
    dm_mm = diag_ch["dm_minmax"]
    dm_avg = diag_ch["dm_avg"]
    sp_arr = diag_ch["setpoint"]

    # Detect FAW rising edges (0 -> 1) across stream
    faw_rise = np.zeros(total_s, dtype=bool)
    faw_rise[0] = bool(faw_arr[0] == 1)
    if total_s > 1:
        faw_rise[1:] = (faw_arr[1:] == 1) & (faw_arr[:-1] == 0)

    rows = []
    for i in range(n):
        s = int(starts[i])
        e = int(starts[i + 1]) if i + 1 < n else total_s
        rec_start = str(recipe_arr[s]) if s < total_s else ""
        # Check if recipe changed inside cycle
        seg_rec = recipe_arr[s:e]
        non_empty_rec = [r for r in set(seg_rec.tolist()) if r and r != "0"]
        rec_end = str(recipe_arr[e - 1]) if e > s else rec_start

        faw_rises_idx = np.flatnonzero(faw_rise[s:e])
        faw_any_on = bool(np.any(faw_arr[s:e] == 1))
        faw_first_rise_s = int(s + faw_rises_idx[0]) if len(faw_rises_idx) > 0 else -1

        # Pick DM values at FAW rising edge if alarmed, else last finite value in cycle
        probe_idx = faw_first_rise_s if faw_first_rise_s >= 0 else (e - 1)
        d_val = float(dm_del[probe_idx]) if 0 <= probe_idx < total_s and np.isfinite(dm_del[probe_idx]) else np.nan
        m_val = float(dm_mm[probe_idx]) if 0 <= probe_idx < total_s and np.isfinite(dm_mm[probe_idx]) else np.nan
        a_val = float(dm_avg[probe_idx]) if 0 <= probe_idx < total_s and np.isfinite(dm_avg[probe_idx]) else np.nan
        sp_seg = sp_arr[s:e]
        sp_fin = sp_seg[np.isfinite(sp_seg)]
        sp_max = float(np.max(sp_fin)) if sp_fin.size else np.nan

        rows.append({
            "machine": machine,
            "cycle_idx": int(i),
            "start_sec": s,
            "next_start_sec": e if i + 1 < n else -1,
            "cycle_start_time_iso": _sec_to_iso(epoch_ts, s),
            "barcode": f"{int(cycle_barcodes[i]):010d}",
            "recipe_at_start": rec_start,
            "recipe_at_end": rec_end,
            "recipe_unique_n": len(non_empty_rec),
            "faw_rise_count": int(len(faw_rises_idx)),
            "faw_any_on": faw_any_on,
            "faw_first_rise_sec": faw_first_rise_s,
            "faw_first_rise_iso": _sec_to_iso(epoch_ts, faw_first_rise_s) if faw_first_rise_s >= 0 else "",
            "dm_delta_at_probe": d_val,
            "dm_minmax_at_probe": m_val,
            "dm_avg_at_probe": a_val,
            "setpoint_max_bar": sp_max,
        })
    return pd.DataFrame(rows)


def _decisions_to_df(
    machine: str,
    anon_key: str,
    eval_cycles: pd.DataFrame,
    dec: CycleDecisionV4,
    *,
    epoch_ts: pd.Timestamp,
    total_cycles: int,
    seconds: int,
    orig_max_tau: int,
) -> pd.DataFrame:
    cids = dec.cycle_idx.astype(np.int64)
    starts = dec.start_sec.astype(np.int64)
    days = dec.day.astype(np.int64)
    dates = eval_cycles["date"].astype(str).to_numpy(dtype=object)
    anch_valid = eval_cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = eval_cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anch_reason = eval_cycles["anchor_reason"].fillna("").astype(str).tolist()
    alarm_mask = dec.alarm.astype(bool)
    alarm_ev_t = np.where(alarm_mask, dec.first_alarm_evidence_time_s.astype(np.float64), np.nan)
    alarm_rel_t = np.where(alarm_mask, dec.first_alarm_rel_t0_s.astype(np.float64), np.nan)

    df = pd.DataFrame({
        "machine": np.full(len(cids), machine, dtype=object),
        "anon_machine_key": np.full(len(cids), anon_key, dtype=object),
        "cycle_idx": cids,
        "start_sec": starts,
        "cycle_start_time_iso": [_sec_to_iso(epoch_ts, int(s)) for s in starts.tolist()],
        "day": days,
        "date": dates,
        "anchor_valid": anch_valid,
        "anchor_sec": anch_sec,
        "anchor_reason": np.asarray(anch_reason, dtype=object),
        "is_last_cycle": cids == (int(total_cycles) - 1),
        "scorable": dec.scorable.astype(bool),
        "scorable_status": dec.scorable_status.astype(str).astype(object),
        "unscorable_reason": dec.unscorable_reason.astype(str).astype(object),
        "ready": dec.ready.astype(bool),
        "alarm": alarm_mask,
        "decision_status": dec.decision_status.astype(str).astype(object),
        "max_score": dec.max_score.astype(np.float64),
        "threshold": dec.thresholds.astype(np.float64),
        "margin": dec.margin.astype(np.float64),
        "alarm_time_s": alarm_ev_t,
        "alarm_time_iso": [_sec_to_iso(epoch_ts, float(t)) for t in alarm_ev_t.tolist()],
        "alarm_rel_t0_s": alarm_rel_t,
        "first_alarm_stage": dec.first_alarm_stage.astype(str).astype(object),
        "first_alarm_branch": dec.first_alarm_branch.astype(str).astype(object),
        "trigger_source": dec.trigger_source.astype(str).astype(object),
        "fallback_used": dec.fallback_used.astype(bool),
        "ref_mode": dec.ref_modes.astype(str).astype(object),
        "ref_version": dec.ref_versions.astype(str).astype(object),
    })
    assert not any("barcode" in c.lower() for c in df.columns)
    assert not df[["machine", "cycle_idx", "start_sec"]].duplicated().any()
    return df.sort_values(["machine", "cycle_idx", "start_sec"]).reset_index(drop=True)


def run_frozen_h0_on_telemetry(
    *,
    machine: str,
    fold_id: int,
    tel: MachineTelemetry,
    fit_end_day: int,
    cal_end_day: int,
    epoch_iso: str,
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    v5_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run locked H0 (and same-split A_rt_r20 baseline) purely on MachineTelemetry."""
    t_wall = time.perf_counter()
    orig_max_tau, _, _ = validate_v5_timing_config(v5_cfg)
    seed = int(v5_cfg["seed"])
    anon_key = f"F{int(fold_id)}_TGT"
    seconds = len(tel.pressure)
    tz = str(core_cfg["timing"]["timezone"])
    epoch_ts = _parse_epoch_timestamp(epoch_iso, tz)
    res_floor = float(v5_cfg["calibration"]["resolution_min_floor"])
    base_config_id = str(v5_cfg["baseline"]["config_id"])
    base_policy_id = str(v5_cfg["baseline"]["policy_id"])
    min_cal_n = int(v5_cfg["calibration"]["min_cal_rank_n"])

    fpca_raw = FPCAR20FallbackScorerV3(core_cfg)
    fpca_cfg = next(c for c in fpca_raw.list_configs() if c.config_id == base_config_id)
    r20_raw = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
    r20_cfg = next(c for c in r20_raw.list_configs() if c.config_id == "A_rt_r20")
    policy_v4 = make_reference_policy_v4(transfer_cfg)
    spec_t2 = next(sp for sp in policy_v4.list_specs() if sp.policy_id == base_policy_id)

    blind_tel, _ = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
    fit_m, excl_fit_m, post_m, excl_fit_rsns = partition_fit_and_post_fit(
        blind_tel.pressure, blind_tel.starts, blind_tel.days, fit_end_day, seconds, core_cfg
    )
    fref = fit_transfer_reference_v3(blind_tel, fit_m, core_cfg, state_key=anon_key)
    h_fit_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=fit_m,
            split_role="fit", fold_id=fold_id, include_observations=False,
        )
    )
    fpca_fit = fpca_raw.fit(_rt_lightweight_input(h_fit_in), fpca_cfg, seed=seed)
    if not bool(fpca_fit.applicable):
        raise RuntimeError(f"{machine}: H0 FPCA fit not applicable: {fpca_fit.reason}")
    r20_fit = r20_raw.fit(_rt_lightweight_input(h_fit_in), r20_cfg, seed=seed)

    # Fit scores
    fit_cids = h_fit_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    fit_days = h_fit_in.cycles["day"].to_numpy(dtype=np.int64)
    fit_anch = h_fit_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    h0_fit_df = fpca_raw.score(_rt_lightweight_input(h_fit_in), fpca_fit)
    fit_sc_mat, fit_val_mat, _, _, _ = _score_df_to_matrices(h0_fit_df, fit_cids, fit_anch, max_tau=orig_max_tau)
    fit_h0_max = _h0_matrix_max(fit_sc_mat, fit_val_mat)
    fit_fin = np.isfinite(fit_h0_max)
    fit_res_floor = float(estimate_measurement_resolution(fit_h0_max, min_floor=res_floor))

    r20_fit_df = r20_raw.score(_rt_lightweight_input(h_fit_in), r20_fit)
    r20_fmat, r20_fval, _, _, _ = _score_df_to_matrices(r20_fit_df, fit_cids, fit_anch, max_tau=orig_max_tau)
    fit_r20_max = _h0_matrix_max(r20_fmat, r20_fval)
    fit_r20_fin = np.isfinite(fit_r20_max)
    fit_r20_res_floor = float(estimate_measurement_resolution(fit_r20_max, min_floor=res_floor))

    # Post-fit scores & calibration split
    h_post_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=post_m,
            split_role="post_fit", fold_id=fold_id, include_observations=False,
        )
    )
    h0_post_df = fpca_raw.score(_rt_lightweight_input(h_post_in), fpca_fit)
    post_cids = h_post_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    post_anch = h_post_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    post_sc_mat, post_val_mat, _, _, _ = _score_df_to_matrices(h0_post_df, post_cids, post_anch, max_tau=orig_max_tau)
    post_h0_max = _h0_matrix_max(post_sc_mat, post_val_mat)

    cal_sel = select_calibration_split(
        blind_tel.pressure, blind_tel.starts, blind_tel.days,
        post_cids, post_h0_max, cal_end_day, seconds, core_cfg, min_cal_n,
    )
    if not bool(cal_sel["cal_rank_sufficient"]):
        raise RuntimeError(f"{machine}: insufficient calibration scorable cycles: {cal_sel['cal_n_scorable']}")

    h_cal_in = h_post_in.subset(cal_sel["cal_submask"], split_role="cal", fold_id=fold_id)
    h_eval_in = h_post_in.subset(cal_sel["eval_submask"], split_role="eval", fold_id=fold_id)
    cal_cids = h_cal_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    cal_days = h_cal_in.cycles["day"].to_numpy(dtype=np.int64)
    cal_anch = h_cal_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    # H0 replay
    h0_cal_df = h0_post_df.loc[h0_post_df["cycle_idx"].isin(cal_cids)]
    cal_sc_mat, cal_val_mat, _, _, _ = _score_df_to_matrices(h0_cal_df, cal_cids, cal_anch, max_tau=orig_max_tau)
    cal_h0_max = _h0_matrix_max(cal_sc_mat, cal_val_mat)
    cal_fin = np.isfinite(cal_h0_max)

    t_hist_h0 = TargetHistorySeedV3(
        fit_scores=fit_h0_max[fit_fin],
        cal_scores=cal_h0_max[cal_fin],
        fit_days=fit_days[fit_fin],
        cal_days=cal_days[cal_fin],
        fit_resolution_floor=fit_res_floor,
    )
    rep_h0 = run_reference_replay_v4(
        _rt_lightweight_input(h_eval_in), fpca_raw, fpca_cfg, policy_v4, spec_t2,
        target_history=t_hist_h0, scenario="H", fit_result=fpca_fit, seed=seed,
    )
    pred_h0 = _decisions_to_df(
        machine, anon_key, h_eval_in.cycles, rep_h0.decisions,
        epoch_ts=epoch_ts, total_cycles=len(tel.starts), seconds=seconds, orig_max_tau=orig_max_tau,
    )

    # Same-split A_rt_r20 control replay
    r20_cal_df = r20_raw.score(_rt_lightweight_input(h_cal_in), r20_fit)
    r20_cmat, r20_cval, _, _, _ = _score_df_to_matrices(r20_cal_df, cal_cids, cal_anch, max_tau=orig_max_tau)
    cal_r20_max = _h0_matrix_max(r20_cmat, r20_cval)
    cal_r20_fin = np.isfinite(cal_r20_max)
    t_hist_r20 = TargetHistorySeedV3(
        fit_scores=fit_r20_max[fit_r20_fin],
        cal_scores=cal_r20_max[cal_r20_fin],
        fit_days=fit_days[fit_r20_fin],
        cal_days=cal_days[cal_r20_fin],
        fit_resolution_floor=fit_r20_res_floor,
    )
    rep_r20 = run_reference_replay_v4(
        _rt_lightweight_input(h_eval_in), r20_raw, r20_cfg, policy_v4, spec_t2,
        target_history=t_hist_r20, scenario="H", fit_result=r20_fit, seed=seed,
    )
    pred_r20 = _decisions_to_df(
        machine, anon_key, h_eval_in.cycles, rep_r20.decisions,
        epoch_ts=epoch_ts, total_cycles=len(tel.starts), seconds=seconds, orig_max_tau=orig_max_tau,
    )

    n_fit = int(np.sum(fit_m))
    n_excl_fit = int(np.sum(excl_fit_m))
    n_cal = int(np.sum(cal_sel["cal_submask"]))
    n_excl_cal = int(np.sum(cal_sel["excl_cal_submask"]))
    n_eval = int(np.sum(cal_sel["eval_submask"]))
    assert n_fit + n_excl_fit + n_cal + n_excl_cal + n_eval == len(tel.starts), "Cycle conservation failed!"

    sc_m = pred_h0["scorable"].to_numpy(dtype=bool)
    al_m = pred_h0["alarm"].to_numpy(dtype=bool)
    r20_sc_m = pred_r20["scorable"].to_numpy(dtype=bool)
    r20_al_m = pred_r20["alarm"].to_numpy(dtype=bool)

    summary = {
        "machine": machine,
        "anon_machine_key": anon_key,
        "status": "ok",
        "epoch_iso": epoch_iso,
        "seconds": int(seconds),
        "config_hash_h0": rep_h0.decisions.config_hash,
        "prediction_sha256_h0": rep_h0.prediction_sha256,
        "prediction_sha256_r20": rep_r20.prediction_sha256,
        "splits": {
            "fit_end_day": int(fit_end_day),
            "cal_end_day_configured": int(cal_end_day),
            "cal_end_day_effective": int(cal_sel["cal_end_day_effective"]),
            "cal_extended_days": int(cal_sel["cal_extended_days"]),
            "fit_boundary_excluded_reasons": excl_fit_rsns,
            "cal_boundary_excluded_reasons": cal_sel["excl_cal_reasons"],
        },
        "segment_counts": {
            "total_cycles": int(len(tel.starts)),
            "fit_cycles": n_fit,
            "fit_scorable_cycles": int(np.sum(fit_fin)),
            "fit_boundary_excluded_cycles": n_excl_fit,
            "cal_cycles": n_cal,
            "cal_scorable_cycles": int(np.sum(cal_fin)),
            "cal_boundary_excluded_cycles": n_excl_cal,
            "eval_cycles": n_eval,
            "segment_sum_matches_total": True,
        },
        "h0_eval": {
            "scorable_n": int(np.sum(sc_m)),
            "unscorable_n": int(np.sum(~sc_m)),
            "alarm_n": int(np.sum(al_m)),
            "alarm_rate_per_1000_scorable": round(1000.0 * float(np.sum(al_m)) / max(int(np.sum(sc_m)), 1), 4),
            "alarm_branches": dict(Counter(pred_h0.loc[al_m, "first_alarm_branch"].tolist())),
            "unscorable_reasons": dict(Counter(pred_h0.loc[~sc_m, "unscorable_reason"].tolist())),
            "threshold_min": float(np.nanmin(pred_h0["threshold"])),
            "threshold_median": float(np.nanmedian(pred_h0["threshold"])),
            "threshold_max": float(np.nanmax(pred_h0["threshold"])),
        },
        "r20_eval": {
            "scorable_n": int(np.sum(r20_sc_m)),
            "unscorable_n": int(np.sum(~r20_sc_m)),
            "alarm_n": int(np.sum(r20_al_m)),
            "alarm_rate_per_1000_scorable": round(1000.0 * float(np.sum(r20_al_m)) / max(int(np.sum(r20_sc_m)), 1), 4),
        },
        "runtime_s": round(time.perf_counter() - t_wall, 3),
    }
    return pred_h0, pred_r20, summary


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Run B02 blind frozen H0 replay on CU914 & CU920.")
    parser.add_argument("--settings", type=Path, default=EXP_DIR / "settings.json")
    args = parser.parse_args(argv)

    cfg = json.loads(args.settings.read_text(encoding="utf-8"))
    zip_path = PROJECT_ROOT / cfg["raw_zip"]
    snap_dir = PROJECT_ROOT / cfg["snapshot_dir"]
    out_dir = PROJECT_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    got_zip_sha = _file_sha256(zip_path)
    if got_zip_sha != cfg["raw_zip_sha256"]:
        raise ValueError(f"Raw ZIP SHA-256 mismatch: {got_zip_sha} != {cfg['raw_zip_sha256']}")

    cfgs, cfg_hashes = load_snapshot_configs(snap_dir)
    core_cfg = cfgs["joint_core.yaml"]
    transfer_cfg = cfgs["transfer_v4.yaml"]
    v5_cfg = cfgs["h_timely_v5.yaml"]
    tz = str(core_cfg["timing"]["timezone"])

    overall: dict[str, Any] = {
        "study": cfg["study"],
        "raw_zip": cfg["raw_zip"],
        "raw_zip_sha256": got_zip_sha,
        "snapshot_config_sha256": cfg_hashes,
        "machines": {},
    }
    pred_hashes: dict[str, str] = {}

    for fold_id, mcfg in enumerate(cfg["machines"], start=1):
        machine = mcfg["machine"]
        trim_s = int(mcfg["trim_start_days"]) * SECONDS_PER_DAY
        h0_full, diag_full, slice_audit = read_machine_channels_from_zip(
            zip_path, machine, mcfg["slices"], int(cfg["full_stream_seconds"])
        )
        # Verify full-stream cycle conservation across pre-registered front trim
        full_starts, full_bcs, _ = build_cycles_from_barcode(h0_full["barcode"])
        pre_trim_mask = full_starts < trim_s
        pre_trim_cycles = int(np.sum(pre_trim_mask))
        pre_trim_bc_set = set(full_bcs[pre_trim_mask].tolist())

        # Apply pre-registered trim (CU920 drops first 10 days with 9.46d Bad-No-Data).
        # Mask any post-midnight tail of a barcode that already started before trim_s
        # (strictly past-only check) so partial-tail cycles are not double-counted.
        h0_trim = {k: v[trim_s:].copy() if k == "barcode" else v[trim_s:] for k, v in h0_full.items()}
        trim_tail_masked_secs = 0
        if pre_trim_bc_set:
            bc_tail = h0_trim["barcode"]
            fin_tail = np.isfinite(bc_tail)
            in_pre = np.zeros(len(bc_tail), dtype=bool)
            if np.any(fin_tail):
                in_pre[fin_tail] = np.isin(bc_tail[fin_tail].astype(np.int64), list(pre_trim_bc_set))
            trim_tail_masked_secs = int(np.sum(in_pre))
            bc_tail[in_pre] = np.nan
        diag_trim = {k: v[trim_s:] for k, v in diag_full.items()}

        tel, cycle_barcodes, input_meta = build_telemetry_from_h0_channels(
            machine, h0_trim, core_cfg, epoch_iso=mcfg["epoch_iso"]
        )
        assert pre_trim_cycles + len(tel.starts) == len(full_starts), (
            f"{machine}: full-stream cycle conservation failed: "
            f"{pre_trim_cycles} + {len(tel.starts)} != {len(full_starts)}"
        )
        LOGGER.info(
            "%s telemetry built: seconds=%d full_cycles=%d pre_trim=%d post_trim=%d temp_fin=%.4f press_fin=%.4f valve_fin=%.4f",
            machine, input_meta["seconds"], len(full_starts), pre_trim_cycles, input_meta["cycles_built"],
            input_meta["temp_clean_finite_ratio"], input_meta["pressure_finite_ratio"], input_meta["valve_finite_ratio"],
        )

        # Strictly blind H0 + A_rt_r20 replay (no diagnostic channels, no barcodes, no labels)
        pred_h0, pred_r20, m_sum = run_frozen_h0_on_telemetry(
            machine=machine,
            fold_id=fold_id,
            tel=tel,
            fit_end_day=int(mcfg["fit_end_day"]),
            cal_end_day=int(mcfg["cal_end_day"]),
            epoch_iso=mcfg["epoch_iso"],
            core_cfg=core_cfg,
            transfer_cfg=transfer_cfg,
            v5_cfg=v5_cfg,
        )
        m_sum["input_meta"] = input_meta
        m_sum["slice_stitch_audit"] = slice_audit
        m_sum["trim_start_days"] = int(mcfg["trim_start_days"])
        m_sum["segment_counts"]["full_stream_total_cycles"] = int(len(full_starts))
        m_sum["segment_counts"]["pre_trim_excluded_cycles"] = pre_trim_cycles
        m_sum["segment_counts"]["trim_straddle_tail_masked_secs"] = trim_tail_masked_secs
        m_sum["segment_counts"]["full_stream_conservation_ok"] = bool(
            pre_trim_cycles + m_sum["segment_counts"]["total_cycles"] == int(len(full_starts))
        )

        p_h0_path = out_dir / f"{machine}_h0_predictions.csv"
        p_r20_path = out_dir / f"{machine}_r20_predictions.csv"
        pred_h0.to_csv(p_h0_path, index=False, encoding="utf-8")
        pred_r20.to_csv(p_r20_path, index=False, encoding="utf-8")
        pred_hashes[p_h0_path.name] = _file_sha256(p_h0_path)
        pred_hashes[p_r20_path.name] = _file_sha256(p_r20_path)

        # Separately extract post-hoc diagnostic context (outside H0) for evaluate.py
        epoch_ts = _parse_epoch_timestamp(mcfg["epoch_iso"], tz)
        diag_df = extract_diagnostic_cycle_context(machine, tel.starts, cycle_barcodes, diag_trim, epoch_ts)
        diag_path = out_dir / f"{machine}_cycle_context.csv"
        diag_df.to_csv(diag_path, index=False, encoding="utf-8")
        pred_hashes[diag_path.name] = _file_sha256(diag_path)

        overall["machines"][machine] = m_sum
        LOGGER.info(
            "%s DONE: eval=%d scorable=%d h0_alarms=%d (%.2f‰) r20_alarms=%d (%.2f‰)",
            machine,
            m_sum["segment_counts"]["eval_cycles"],
            m_sum["h0_eval"]["scorable_n"],
            m_sum["h0_eval"]["alarm_n"],
            m_sum["h0_eval"]["alarm_rate_per_1000_scorable"],
            m_sum["r20_eval"]["alarm_n"],
            m_sum["r20_eval"]["alarm_rate_per_1000_scorable"],
        )

    _write_json(out_dir / "replay_summary.json", overall)
    _write_json(out_dir / "prediction_hashes.json", pred_hashes)
    LOGGER.info("All B02 blind predictions locked and hashed in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
