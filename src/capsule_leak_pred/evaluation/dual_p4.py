"""Dual-machine (CU308 + CU412) P4 tail-phase audit, frozen benchmark, and anti-leakage verification."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import platform
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow
import yaml

from capsule_leak_pred.data.raw_io import (
    TAG_PRESSURE,
    TAG_TEMP,
    TAG_VALVE,
    _read_channel_cache,
)
from capsule_leak_pred.data.segmentation import (
    build_dynamic_grid,
    load_segmentation_config,
    segment_cycle_phases,
    zoh_resample_single,
)
from capsule_leak_pred.models.dual_p4 import (
    BranchDecision,
    DualCycleDecisions,
    fit_and_calibrate_machine,
    group_positive_events,
    replay_machine_eval,
    wilson_ci,
)

LOGGER = logging.getLogger(__name__)

BRANCH_ORDER: tuple[str, ...] = ("early_only", "tail_only", "combined")
DIAGNOSTIC_WINDOWS: tuple[str, ...] = (
    "early_cure",
    "pre_P4A",
    "P4A",
    "B_unload",
    "P4B",
    "full_tail",
)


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
    """Resolve current Git HEAD commit SHA directly from .git metadata."""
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


def _read_active_cache_readonly(
    cache_dir: Path,
    workcenter: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], str]:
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
        raise RuntimeError(f"Read-only channel cache verification failed at {cache_dir}")
    all_channels, verified_manifest = loaded
    if workcenter not in all_channels:
        raise KeyError(f"Workcenter {workcenter!r} not found in cache {cache_dir}")
    return all_channels[workcenter], verified_manifest, generation


def _slice_channels_strictly_before(
    channels: Mapping[str, pd.DataFrame],
    cutoff_t_sec: float,
) -> dict[str, pd.DataFrame]:
    """Return channel frames strictly satisfying t_sec < cutoff_t_sec."""
    return {
        tag: df.loc[df["t_sec"] < float(cutoff_t_sec)].reset_index(drop=True)
        for tag, df in channels.items()
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
    path.write_text(text + "\n", encoding="utf-8")


def _max_nested_diff(left: Any, right: Any) -> float:
    """Compute maximum absolute numeric difference between two frozen model dictionaries."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left.keys()) != set(right.keys()):
            return float("inf")
        diffs = [_max_nested_diff(left[k], right[k]) for k in left]
        return max(diffs) if diffs else 0.0
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return float("inf")
        diffs = [_max_nested_diff(a, b) for a, b in zip(left, right, strict=True)]
        return max(diffs) if diffs else 0.0
    if isinstance(left, (bool, str)) or left is None:
        return 0.0 if left == right else float("inf")
    a = float(left)
    b = float(right)
    if math.isnan(a) and math.isnan(b):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b)


def _format_local_dt(t_sec: float | None, tz_name: str) -> str:
    if t_sec is None or not math.isfinite(float(t_sec)):
        return ""
    return datetime.fromtimestamp(float(t_sec), tz=ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M:%S.%f")[:23]


def _audit_machine_channels(
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    *,
    expect_no_actual_pressure: bool,
    max_hold_sec: float,
    break_gap_sec: float,
) -> dict[str, Any]:
    """Verify channel monotonicity, uniqueness, finiteness, and gap counts."""
    if expect_no_actual_pressure and TAG_PRESSURE in channels:
        raise ValueError("Unexpected PressureInBladder_Actual channel present on setpoint-only machine")
    summary: dict[str, Any] = {}
    for tag in (TAG_TEMP, TAG_VALVE, proxy_tag):
        if tag not in channels:
            raise KeyError(f"Required channel missing: {tag}")
        df = channels[tag]
        t_arr = df["t_sec"].to_numpy(dtype=np.float64)
        v_arr = df["val"].to_numpy(dtype=np.float64)
        if len(t_arr) < 2:
            raise ValueError(f"Channel {tag} has fewer than 2 samples")
        diffs = np.diff(t_arr)
        if not bool(np.all(diffs > 0.0)):
            raise ValueError(f"Channel {tag} timestamps are not strictly ascending")
        if int(np.sum(~np.isfinite(v_arr))) > 0:
            raise ValueError(f"Channel {tag} contains non-finite values")
        summary[tag] = {
            "rows": int(len(t_arr)),
            "dt_median_sec": round(float(np.median(diffs)), 4),
            "dt_p95_sec": round(float(np.quantile(diffs, 0.95)), 4),
            "dt_max_sec": round(float(np.max(diffs)), 3),
            "gaps_gt_60s": int(np.sum(diffs > max_hold_sec)),
            "gaps_gt_120s": int(np.sum(diffs > break_gap_sec)),
        }
    return summary


def load_machine_dataset(
    machine_key: str,
    cfg: Mapping[str, Any],
    root: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any], set[str]]:
    """Load cycle metadata, read-only channel cache, splits, and privacy token set for one machine."""
    tz_name = str(cfg["splits"]["plant_timezone"])
    tz = ZoneInfo(tz_name)
    m_inp = cfg["inputs"][machine_key]
    m_split = cfg["splits"][machine_key]
    wc = str(m_inp["workcenter"]).strip().upper()
    proxy_tag = str(m_inp["proxy_pressure_tag"])
    proxy_is_sp = bool(m_inp["proxy_is_setpoint"])

    channels, cache_manifest, cache_gen = _read_active_cache_readonly(
        _resolve(root, m_inp["channels_cache"]), wc
    )
    ch_audit = _audit_machine_channels(
        channels,
        proxy_tag,
        expect_no_actual_pressure=proxy_is_sp,
        max_hold_sec=float(cfg["detector"]["max_hold_sec"]),
        break_gap_sec=float(cfg["detector"]["recording_break_gap_sec"]),
    )

    if machine_key == "cu308":
        table_path = _resolve(root, m_inp["cycle_index_parquet"])
        raw_df = pd.read_parquet(table_path).copy()
    else:
        table_path = _resolve(root, m_inp["features_parquet"])
        wanted_cols = [
            "meta_cycle_idx",
            "meta_barcode",
            "meta_start_dt",
            "meta_t_cure_start",
            "meta_t_cure_end",
            "meta_cycle_duration_sec",
            "meta_prev_gap_sec",
            "meta_next_gap_sec",
            "meta_is_post_downtime",
            "meta_is_post_recording_break",
            "meta_has_next_tire",
            "meta_has_unload_bump",
            "meta_vacuum_capped_by_stop",
            "meta_cycles_in_run",
            "meta_qc_class",
            "target_leak",
        ]
        avail_schema = pyarrow.parquet.read_schema(table_path).names
        read_cols = [c for c in wanted_cols if c in avail_schema]
        raw_df = pd.read_parquet(table_path, columns=read_cols).copy()

    forbidden_barcodes: set[str] = set()
    if "meta_barcode" in raw_df.columns:
        bcs = raw_df["meta_barcode"].astype(str).str.strip()
        forbidden_barcodes = {b for b in bcs.tolist() if b and b.lower() != "nan" and b != "<NA>"}
        raw_df = raw_df.drop(columns=["meta_barcode"])

    raw_df["start_dt_tz"] = pd.to_datetime(raw_df["meta_start_dt"], format="%Y-%m-%d %H:%M:%S").dt.tz_localize(tz)
    raw_df = raw_df.sort_values(
        ["start_dt_tz", "meta_t_cure_start", "meta_cycle_idx"], kind="mergesort"
    ).reset_index(drop=True)
    if not raw_df["meta_t_cure_start"].is_monotonic_increasing:
        raise ValueError(f"{wc}: meta_t_cure_start is not monotonic ascending")

    start_epoch = pd.to_datetime(raw_df["meta_t_cure_start"], unit="s", utc=True).dt.tz_convert(tz)
    max_dt_diff = float((start_epoch - raw_df["start_dt_tz"]).abs().dt.total_seconds().max())
    if max_dt_diff >= 1.5:
        raise ValueError(f"{wc}: meta_start_dt disagrees with meta_t_cure_start by {max_dt_diff:.3f}s")

    raw_df["target_leak"] = raw_df["target_leak"].astype(int)
    if not raw_df["target_leak"].isin([0, 1]).all():
        raise ValueError(f"{wc}: unexpected target_leak values outside {{0, 1}}")
    raw_df["anon_cycle_idx"] = raw_df["meta_cycle_idx"].astype(int)
    if "meta_cycle_duration_sec" not in raw_df.columns:
        raw_df["meta_cycle_duration_sec"] = (
            raw_df["meta_t_cure_end"].astype(float) - raw_df["meta_t_cure_start"].astype(float)
        )
    for bool_col in ("meta_is_post_downtime", "meta_is_post_recording_break", "meta_has_next_tire"):
        if bool_col not in raw_df.columns:
            raw_df[bool_col] = False
        raw_df[bool_col] = raw_df[bool_col].astype(bool)

    # Compute exact next retained cycle start for post-hoc next-tire intrusion audit only.
    starts_arr = raw_df["meta_t_cure_start"].to_numpy(dtype=np.float64)
    next_starts = np.empty(len(starts_arr), dtype=np.float64)
    if len(starts_arr) > 1:
        next_starts[:-1] = starts_arr[1:]
    if len(starts_arr) >= 1:
        next_starts[-1] = float("inf")
    raw_df["audit_next_cycle_start"] = next_starts

    # Assign fixed chronological splits.
    dt_col = raw_df["start_dt_tz"]
    start_ts = pd.Timestamp(str(m_split["start_date"]), tz=tz)
    eval_ts = pd.Timestamp(str(m_split["eval_start_date"]), tz=tz)
    end_ts = pd.Timestamp(str(m_split["end_date"]), tz=tz)
    if not ((dt_col >= start_ts) & (dt_col < end_ts)).all():
        raise ValueError(f"{wc}: cycles exist outside [{start_ts}, {end_ts})")

    split_arr = np.full(len(raw_df), "", dtype=object)
    if machine_key == "cu308":
        dev_idx = np.flatnonzero(((dt_col >= start_ts) & (dt_col < eval_ts)).to_numpy())
        eval_idx = np.flatnonzero(((dt_col >= eval_ts) & (dt_col < end_ts)).to_numpy())
        fit_n = int(m_split["fit_count"])
        cal_n = int(m_split["cal_count"])
        eval_n = int(m_split["eval_count"])
        if len(dev_idx) != fit_n + cal_n or len(eval_idx) != eval_n:
            raise ValueError(
                f"{wc}: split count mismatch dev={len(dev_idx)} (expected {fit_n + cal_n}), "
                f"eval={len(eval_idx)} (expected {eval_n})"
            )
        split_arr[dev_idx[:fit_n]] = "fit"
        split_arr[dev_idx[fit_n:]] = "cal"
        split_arr[eval_idx] = "eval"
    else:
        cal_ts = pd.Timestamp(str(m_split["cal_start_date"]), tz=tz)
        fit_mask = (dt_col >= start_ts) & (dt_col < cal_ts)
        cal_mask = (dt_col >= cal_ts) & (dt_col < eval_ts)
        eval_mask = (dt_col >= eval_ts) & (dt_col < end_ts)
        split_arr[fit_mask.to_numpy()] = "fit"
        split_arr[cal_mask.to_numpy()] = "cal"
        split_arr[eval_mask.to_numpy()] = "eval"

    raw_df["split"] = split_arr
    if (raw_df["split"] == "").any():
        raise ValueError(f"{wc}: unassigned cycles remain after split")

    # Assign 1-based positive event IDs via 6-hour grouping rule.
    raw_df["event_id"] = 0
    pos_mask = raw_df["target_leak"] == 1
    if pos_mask.any():
        pos_indices = raw_df.index[pos_mask].tolist()
        pos_starts = raw_df.loc[pos_mask, "meta_t_cure_start"].to_numpy(dtype=np.float64)
        eids = group_positive_events(pos_starts.tolist(), max_gap_sec=float(cfg["calibration"]["event_gap_sec"]))
        for r_idx, eid in zip(pos_indices, eids, strict=True):
            raw_df.loc[r_idx, "event_id"] = int(eid)

    fit_df = raw_df[raw_df["split"] == "fit"]
    cal_df = raw_df[raw_df["split"] == "cal"]
    eval_df = raw_df[raw_df["split"] == "eval"]
    if int(fit_df["target_leak"].sum()) != 0 or int(cal_df["target_leak"].sum()) != 0:
        raise ValueError(f"{wc}: positive label detected in fit or cal split")
    if float(fit_df["meta_t_cure_end"].max()) >= float(cal_df["meta_t_cure_start"].min()):
        raise ValueError(f"{wc}: fit cycle end overlaps cal cycle start")
    if float(cal_df["meta_t_cure_end"].max()) >= float(eval_df["meta_t_cure_start"].min()):
        raise ValueError(f"{wc}: cal cycle end overlaps eval cycle start")

    audit = {
        "workcenter": wc,
        "proxy_pressure_tag": proxy_tag,
        "proxy_is_setpoint": proxy_is_sp,
        "table_sha256": _sha256_file(table_path),
        "cache_generation": cache_gen,
        "cache_complete": bool(cache_manifest.get("complete")),
        "cache_parser_version": str(cache_manifest.get("parser_version", "")),
        "total_cycles": int(len(raw_df)),
        "fit_count": int(len(fit_df)),
        "cal_count": int(len(cal_df)),
        "eval_count": int(len(eval_df)),
        "fit_positive_count": int(fit_df["target_leak"].sum()),
        "cal_positive_count": int(cal_df["target_leak"].sum()),
        "eval_normal_count": int((eval_df["target_leak"] == 0).sum()),
        "eval_positive_cycles": int((eval_df["target_leak"] == 1).sum()),
        "eval_positive_events": int(eval_df.loc[eval_df["target_leak"] == 1, "event_id"].nunique()),
        "fit_start_dt_range": [str(fit_df["meta_start_dt"].iloc[0]), str(fit_df["meta_start_dt"].iloc[-1])],
        "cal_start_dt_range": [str(cal_df["meta_start_dt"].iloc[0]), str(cal_df["meta_start_dt"].iloc[-1])],
        "eval_start_dt_range": [str(eval_df["meta_start_dt"].iloc[0]), str(eval_df["meta_start_dt"].iloc[-1])],
        "fit_to_cal_gap_sec": round(
            float(cal_df["meta_t_cure_start"].min() - fit_df["meta_t_cure_end"].max()), 3
        ),
        "cal_to_eval_gap_sec": round(
            float(eval_df["meta_t_cure_start"].min() - cal_df["meta_t_cure_end"].max()), 3
        ),
        "channels": ch_audit,
    }
    return raw_df, channels, audit, forbidden_barcodes


def _offline_segment_cycle(
    row: Any,
    p_t: np.ndarray,
    p_v: np.ndarray,
    v_t: np.ndarray,
    v_v: np.ndarray,
    t_t: np.ndarray,
    t_v: np.ndarray,
    seg_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Run existing 9-phase offline segmentation for retrospective window localization only."""
    t_start = float(row.meta_t_cure_start)
    dur = float(row.meta_cycle_duration_sec)
    has_next = bool(row.meta_has_next_tire)
    grid = build_dynamic_grid(dur, dict(seg_cfg))
    p_1s = zoh_resample_single(t_start, p_t, p_v, grid)
    v_1s = zoh_resample_single(t_start, v_t, v_v, grid)
    t_1s = zoh_resample_single(t_start, t_t, t_v, grid)
    res = segment_cycle_phases(p_1s, v_1s, t_1s, grid, dur, has_next, dict(seg_cfg))
    if res is None:
        return {
            "offline_seg_ok": False,
            "t_exhaust_rel_s": float("nan"),
            "t_bump_rel_s": float("nan"),
            "t_vac_rel_s": float("nan"),
            "t_p4b_end_rel_s": float("nan"),
            "has_unload_bump": False,
            "vacuum_capped_by_stop": False,
        }
    pmap = {seg.short_code: seg for seg in res.phases}
    p4a = pmap["P4A"]
    b_seg = pmap["B"]
    p4b = pmap["P4B"]
    return {
        "offline_seg_ok": True,
        "t_exhaust_rel_s": float(p4a.start_s),
        "t_bump_rel_s": float(b_seg.start_s) if res.has_unload_bump else float("nan"),
        "t_vac_rel_s": float(p4b.start_s) if res.has_unload_bump else float("nan"),
        "t_p4b_end_rel_s": float(p4b.end_s) if res.has_unload_bump else float(p4a.end_s),
        "has_unload_bump": bool(res.has_unload_bump),
        "vacuum_capped_by_stop": bool(res.vacuum_capped_by_stop),
    }


def _window_stats_for_cycle(
    t_lo: float,
    t_hi: float,
    t_pre: float,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    *,
    right_inclusive: bool = False,
) -> dict[str, float]:
    """Compute exact fresh-sample temperature and valve statistics for [t_lo, t_hi]."""
    if not (math.isfinite(t_lo) and math.isfinite(t_hi) and t_hi > t_lo):
        return {
            "duration_s": float("nan"),
            "fresh_temp_n": 0.0,
            "temp_min_c": float("nan"),
            "temp_mean_c": float("nan"),
            "temp_max_c": float("nan"),
            "temp_rise_from_pre_c": float("nan"),
            "temp_drop_from_pre_c": float("nan"),
            "temp_window_delta_c": float("nan"),
            "max_temp_gap_s": float("nan"),
            "fresh_valve_n": 0.0,
            "valve_mean_pct": float("nan"),
            "valve_max_pct": float("nan"),
        }

    side = "right" if right_inclusive else "left"
    lo_t = int(np.searchsorted(temp_t, t_lo, side="left"))
    hi_t = int(np.searchsorted(temp_t, t_hi, side=side))
    tt = temp_t[lo_t:hi_t]
    tv = temp_v[lo_t:hi_t]
    fin_t = np.isfinite(tv)
    tt = tt[fin_t]
    tv = tv[fin_t]

    lo_v = int(np.searchsorted(valve_t, t_lo, side="left"))
    hi_v = int(np.searchsorted(valve_t, t_hi, side=side))
    vv = valve_v[lo_v:hi_v]
    vv = vv[np.isfinite(vv)]

    if len(tv) > 0:
        tmin = float(np.min(tv))
        tmean = float(np.mean(tv))
        tmax = float(np.max(tv))
        trise = float(tmax - t_pre) if math.isfinite(t_pre) else float("nan")
        tdrop = float(tmin - t_pre) if math.isfinite(t_pre) else float("nan")
        twdelta = float(tv[-1] - tv[0]) if len(tv) >= 2 else 0.0
        pts = np.concatenate(([t_lo], tt, [t_hi]))
        max_gap = float(np.max(np.diff(pts))) if len(pts) >= 2 else float(t_hi - t_lo)
    else:
        tmin = tmean = tmax = trise = tdrop = twdelta = float("nan")
        max_gap = float(t_hi - t_lo)

    return {
        "duration_s": float(t_hi - t_lo),
        "fresh_temp_n": float(len(tv)),
        "temp_min_c": tmin,
        "temp_mean_c": tmean,
        "temp_max_c": tmax,
        "temp_rise_from_pre_c": trise,
        "temp_drop_from_pre_c": tdrop,
        "temp_window_delta_c": twdelta,
        "max_temp_gap_s": max_gap,
        "fresh_valve_n": float(len(vv)),
        "valve_mean_pct": float(np.mean(vv)) if len(vv) else float("nan"),
        "valve_max_pct": float(np.max(vv)) if len(vv) else float("nan"),
    }


def _cycle_window_bounds(
    t_cure_start: float,
    off_seg: Mapping[str, Any],
    causal_trace: Any,
    next_cycle_start: float,
) -> dict[str, tuple[float, float, bool]]:
    """Build adjacent diagnostic windows (early_cure, pre_P4A, P4A, B_unload, P4B, full_tail)."""
    # Prefer offline segmentation boundaries when available for retrospective localization;
    # fall back to causal boundaries if offline segmentation returned None, and always cap < next_cycle_start.
    cap_end = float(next_cycle_start) - 1.0 if math.isfinite(next_cycle_start) else float("inf")
    if bool(off_seg["offline_seg_ok"]) and math.isfinite(float(off_seg["t_exhaust_rel_s"])):
        t_p4a_start = t_cure_start + float(off_seg["t_exhaust_rel_s"])
        has_bump = bool(off_seg["has_unload_bump"])
        t_bump = t_cure_start + float(off_seg["t_bump_rel_s"]) if has_bump else float("nan")
        t_vac = t_cure_start + float(off_seg["t_vac_rel_s"]) if has_bump else float("nan")
        t_p4b_end = min(t_cure_start + float(off_seg["t_p4b_end_rel_s"]), cap_end)
        p4a_end = min(t_bump if has_bump else t_p4b_end, cap_end)
        b_end = min(t_vac, cap_end) if has_bump else float("nan")
    elif causal_trace.depress_detected and causal_trace.t_depress_start is not None:
        t_p4a_start = float(causal_trace.t_depress_start)
        t_p4b_end = min(float(causal_trace.t_tail_end), cap_end)
        if causal_trace.t_bump_tau is not None:
            t_bump = t_p4a_start + float(causal_trace.t_bump_tau)
            p4a_end = min(t_bump, cap_end)
            if causal_trace.t_vac_tau is not None:
                t_vac = t_p4a_start + float(causal_trace.t_vac_tau)
                b_end = min(t_vac, cap_end)
            else:
                t_vac = float("nan")
                b_end = t_p4b_end
        else:
            t_bump = t_vac = b_end = float("nan")
            p4a_end = t_p4b_end
    else:
        return {w: (float("nan"), float("nan"), False) for w in DIAGNOSTIC_WINDOWS}

    return {
        "early_cure": (t_cure_start, t_p4a_start, False),
        "pre_P4A": (t_p4a_start - 30.0, t_p4a_start, False),
        "P4A": (t_p4a_start, p4a_end, False),
        "B_unload": (t_bump, b_end, False),
        "P4B": (t_vac, t_p4b_end, True),
        "full_tail": (t_p4a_start, t_p4b_end, True),
    }


def _compute_fit_window_quantiles(
    fit_df: pd.DataFrame,
    fit_channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    seg_cfg: Mapping[str, Any],
    fit_traces: Sequence[Any],
    pre_window_sec: float,
    max_hold_sec: float,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
    """Compute fit-period normal reference quantiles per diagnostic window and boundary offset stats."""
    t_t = fit_channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    t_v = fit_channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
    v_t = fit_channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    v_v = fit_channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    p_t = fit_channels[proxy_tag]["t_sec"].to_numpy(dtype=np.float64)
    p_v = fit_channels[proxy_tag]["val"].to_numpy(dtype=np.float64)

    metrics_by_win: dict[str, dict[str, list[float]]] = {
        w: {
            "temp_max_c": [],
            "temp_min_c": [],
            "temp_mean_c": [],
            "temp_rise_from_pre_c": [],
            "temp_drop_from_pre_c": [],
            "valve_max_pct": [],
            "fresh_temp_n": [],
        }
        for w in DIAGNOSTIC_WINDOWS
    }
    diff_causal_vs_off: list[float] = []
    diff_end_vs_causal: list[float] = []
    diff_bump_causal_vs_off: list[float] = []
    tail_durs: list[float] = []
    off_ok_count = 0

    for row, tr in zip(fit_df.itertuples(index=False), fit_traces, strict=True):
        off = _offline_segment_cycle(row, p_t, p_v, v_t, v_v, t_t, t_v, seg_cfg)
        if off["offline_seg_ok"]:
            off_ok_count += 1
        if tr.depress_detected and tr.depress_rel_s is not None:
            diff_end_vs_causal.append(float(row.meta_cycle_duration_sec) - float(tr.depress_rel_s))
            if tr.tail_end_tau is not None:
                tail_durs.append(float(tr.tail_end_tau))
            if off["offline_seg_ok"] and math.isfinite(float(off["t_exhaust_rel_s"])):
                diff_causal_vs_off.append(float(tr.depress_rel_s) - float(off["t_exhaust_rel_s"]))
            if (
                off["offline_seg_ok"]
                and tr.t_bump_tau is not None
                and math.isfinite(float(off["t_bump_rel_s"]))
            ):
                causal_bump_rel = float(tr.depress_rel_s) + float(tr.t_bump_tau)
                diff_bump_causal_vs_off.append(causal_bump_rel - float(off["t_bump_rel_s"]))

        bounds = _cycle_window_bounds(
            float(row.meta_t_cure_start), off, tr, float(row.audit_next_cycle_start)
        )
        t_dep_ref = bounds["P4A"][0]
        if math.isfinite(t_dep_ref):
            pre_lo = int(np.searchsorted(t_t, t_dep_ref - pre_window_sec, side="left"))
            pre_hi = int(np.searchsorted(t_t, t_dep_ref, side="right"))
            pv_arr = t_v[pre_lo:pre_hi]
            pv_fin = pv_arr[np.isfinite(pv_arr)]
            if len(pv_fin):
                t_pre = float(np.median(pv_fin))
            else:
                prev_i = int(np.searchsorted(t_t, t_dep_ref, side="right")) - 1
                t_pre = (
                    float(t_v[prev_i])
                    if prev_i >= 0 and (t_dep_ref - float(t_t[prev_i])) <= max_hold_sec
                    else float("nan")
                )
        else:
            t_pre = float("nan")

        for w in DIAGNOSTIC_WINDOWS:
            lo, hi, rinc = bounds[w]
            st = _window_stats_for_cycle(lo, hi, t_pre, t_t, t_v, v_t, v_v, right_inclusive=rinc)
            for k in metrics_by_win[w]:
                val = st[k]
                if math.isfinite(val):
                    metrics_by_win[w][k].append(float(val))

    ref_quantiles: dict[str, dict[str, dict[str, float]]] = {}
    for w in DIAGNOSTIC_WINDOWS:
        ref_quantiles[w] = {}
        for k, vals in metrics_by_win[w].items():
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                ref_quantiles[w][k] = {
                    "n": float(len(arr)),
                    "p05": float(np.quantile(arr, 0.05)),
                    "p50": float(np.quantile(arr, 0.50)),
                    "p95": float(np.quantile(arr, 0.95)),
                    "p99": float(np.quantile(arr, 0.99)),
                }
            else:
                ref_quantiles[w][k] = {
                    "n": 0.0,
                    "p05": float("nan"),
                    "p50": float("nan"),
                    "p95": float("nan"),
                    "p99": float("nan"),
                }

    def _dist_summary(vals: Sequence[float]) -> dict[str, float]:
        if not vals:
            return {"n": 0, "p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(a)),
            "p05": round(float(np.quantile(a, 0.05)), 3),
            "p50": round(float(np.quantile(a, 0.50)), 3),
            "p95": round(float(np.quantile(a, 0.95)), 3),
        }

    boundary_summary = {
        "fit_offline_seg_ok_count": int(off_ok_count),
        "fit_total_cycles": int(len(fit_df)),
        "causal_depress_minus_offline_exhaust_s": _dist_summary(diff_causal_vs_off),
        "cure_end_minus_causal_depress_s": _dist_summary(diff_end_vs_causal),
        "causal_bump_minus_offline_bump_s": _dist_summary(diff_bump_causal_vs_off),
        "causal_tail_duration_s": _dist_summary(tail_durs),
    }
    return ref_quantiles, boundary_summary


def _branch_decision_from_dual(dual: DualCycleDecisions, branch: str) -> BranchDecision:
    if branch == "early_only":
        return dual.early
    if branch == "tail_only":
        return dual.tail
    if branch == "combined":
        return dual.combined
    raise KeyError(f"Unknown branch: {branch}")


def _audit_next_tire_intrusions(
    df: pd.DataFrame,
    decisions: Sequence[DualCycleDecisions],
) -> tuple[int, float]:
    """Count cycles whose causal tail end reached or crossed the next retained cycle start."""
    intrusions = 0
    min_margin = float("inf")
    for row, dec in zip(df.itertuples(index=False), decisions, strict=True):
        nxt = float(row.audit_next_cycle_start)
        t_end = dec.trace.t_tail_end
        if t_end is not None and math.isfinite(nxt):
            margin = nxt - float(t_end)
            if margin < min_margin:
                min_margin = margin
            if float(t_end) >= nxt:
                intrusions += 1
    return intrusions, (min_margin if math.isfinite(min_margin) else float("nan"))


def _check_eval_invariance(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    frozen_model: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> float:
    """Perturb all eval waveforms and labels and verify fitted/calibrated parameters are identical."""
    eval_start_cut = float(eval_df["meta_t_cure_start"].min())
    fit_cut = float(cal_df["meta_t_cure_start"].min())
    perturbed_channels: dict[str, pd.DataFrame] = {}
    for tag, df in channels.items():
        cp = df.copy()
        if tag != "Barcode_Actual":
            mask = cp["t_sec"] >= eval_start_cut
            cp.loc[mask, "val"] = cp.loc[mask, "val"].to_numpy(dtype=np.float64) + 55.0
        perturbed_channels[tag] = cp

    fit_ch = _slice_channels_strictly_before(perturbed_channels, fit_cut)
    dev_ch = _slice_channels_strictly_before(perturbed_channels, eval_start_cut)
    re_model, _ = fit_and_calibrate_machine(
        fit_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
        fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
        fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
        fit_df["target_leak"].to_numpy(dtype=np.int64),
        cal_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
        cal_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
        cal_df["target_leak"].to_numpy(dtype=np.int64),
        fit_ch,
        dev_ch,
        proxy_tag,
        cfg,
    )
    return _max_nested_diff(frozen_model, re_model)


def _scan_output_privacy(out_dir: Path, forbidden_barcodes: set[str]) -> dict[str, int]:
    """Scan all generated text artifacts under out_dir for barcode or raw Excel filename leaks."""
    xlsx_re = re.compile(r"\.xlsx\b", re.IGNORECASE)
    bc_hits = 0
    xlsx_hits = 0
    # Only scan non-trivial barcode tokens (length >= 6) to avoid matching ordinary short numbers.
    long_bcs = [b for b in forbidden_barcodes if len(b) >= 6]
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if xlsx_re.search(text):
            xlsx_hits += 1
        for bc in long_bcs:
            if bc in text:
                bc_hits += 1
                break
    return {"barcode_file_hits": bc_hits, "xlsx_filename_file_hits": xlsx_hits}


def _configure_file_logger(log_path: Path) -> logging.FileHandler:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def run_dual_p4_experiment(cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Run complete dual-machine P4 investigation, frozen fit/cal/eval replay, and export artifacts."""
    out_dir = _resolve(root, cfg["outputs"]["experiments_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = _configure_file_logger(out_dir / "verify.log")
    try:
        LOGGER.info("Starting dual-machine (CU308 + CU412) unified P4 benchmark")
        tz_name = str(cfg["splits"]["plant_timezone"])
        seg_cfg = load_segmentation_config(_resolve(root, cfg["inputs"]["segmentation_config"]))
        wilson_z = float(cfg["calibration"]["wilson_z"])
        target_fa = float(cfg["calibration"]["target_fa_per_1000"])
        pre_win_s = float(cfg["detector"]["tail"]["pre_window_sec"])
        max_hold_s = float(cfg["detector"]["max_hold_sec"])

        comparison_rows: list[dict[str, Any]] = []
        event_rows: list[dict[str, Any]] = []
        event_window_rows: list[dict[str, Any]] = []
        false_alarm_rows: list[dict[str, Any]] = []
        all_forbidden_barcodes: set[str] = set()
        machine_metadata: dict[str, Any] = {}

        for machine_key in ("cu308", "cu412"):
            df, channels, data_audit, bcs = load_machine_dataset(machine_key, cfg, root)
            all_forbidden_barcodes.update(bcs)
            wc = str(data_audit["workcenter"])
            proxy_tag = str(data_audit["proxy_pressure_tag"])
            LOGGER.info(
                "Loaded %s: fit=%d cal=%d eval=%d (eval_pos=%d events=%d, proxy=%s)",
                wc,
                data_audit["fit_count"],
                data_audit["cal_count"],
                data_audit["eval_count"],
                data_audit["eval_positive_cycles"],
                data_audit["eval_positive_events"],
                proxy_tag,
            )

            fit_df = df[df["split"] == "fit"].reset_index(drop=True)
            cal_df = df[df["split"] == "cal"].reset_index(drop=True)
            eval_df = df[df["split"] == "eval"].reset_index(drop=True)

            # Strict temporal isolation of channels for fit and cal.
            fit_cut = float(cal_df["meta_t_cure_start"].min())
            dev_cut = float(eval_df["meta_t_cure_start"].min())
            fit_channels = _slice_channels_strictly_before(channels, fit_cut)
            dev_channels = _slice_channels_strictly_before(channels, dev_cut)

            frozen_model, cal_decisions = fit_and_calibrate_machine(
                fit_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
                fit_df["target_leak"].to_numpy(dtype=np.int64),
                cal_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                cal_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                cal_df["target_leak"].to_numpy(dtype=np.int64),
                fit_channels,
                dev_channels,
                proxy_tag,
                cfg,
            )

            invariance_diff = _check_eval_invariance(
                fit_df, cal_df, eval_df, channels, proxy_tag, frozen_model, cfg
            )
            if invariance_diff != 0.0:
                raise RuntimeError(
                    f"{wc}: anti-leakage eval perturbation invariance failed (max_abs_diff={invariance_diff})"
                )

            # Replay frozen model strictly on eval.
            eval_decisions = replay_machine_eval(
                eval_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                eval_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                channels,
                proxy_tag,
                frozen_model,
                cfg,
            )

            # Audit next-tire intrusion across both cal and eval.
            cal_intrusions, cal_min_margin = _audit_next_tire_intrusions(cal_df, cal_decisions)
            eval_intrusions, eval_min_margin = _audit_next_tire_intrusions(eval_df, eval_decisions)
            if cal_intrusions > 0 or eval_intrusions > 0:
                LOGGER.warning(
                    "%s: detected next-tire intrusions cal=%d eval=%d", wc, cal_intrusions, eval_intrusions
                )

            # Compute fit-period offline normal reference quantiles & boundary audit (using fit_channels only).
            m_seg_cfg = copy.deepcopy(seg_cfg)
            m_seg_cfg["channels"]["pressure"] = proxy_tag
            # Extract causal traces on fit for boundary alignment stats.
            from capsule_leak_pred.models.dual_p4 import (
                NominalTimingParams,
                _extract_channel_arrays,
                extract_causal_cycle_trace,
            )

            timing_obj = NominalTimingParams.from_dict(frozen_model["timing"])
            ft_t, ft_v, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_channels, proxy_tag)
            fit_traces_for_audit = [
                extract_causal_cycle_trace(
                    int(r.anon_cycle_idx),
                    float(r.meta_t_cure_start),
                    ft_t,
                    ft_v,
                    fv_t,
                    fv_v,
                    fp_t,
                    fp_v,
                    timing_obj,
                    cfg,
                )
                for r in fit_df.itertuples(index=False)
            ]
            fit_win_quantiles, fit_boundary_summary = _compute_fit_window_quantiles(
                fit_df,
                fit_channels,
                proxy_tag,
                m_seg_cfg,
                fit_traces_for_audit,
                pre_win_s,
                max_hold_s,
            )

            # Optional post-shift split mask for CU412 (diagnostic breakdown only).
            post_shift_cutoff = cfg["splits"][machine_key].get("post_shift_cutoff")
            if post_shift_cutoff:
                cut_ts = pd.Timestamp(str(post_shift_cutoff), tz=ZoneInfo(tz_name))
                is_post_shift = (eval_df["start_dt_tz"] >= cut_ts).to_numpy()
            else:
                is_post_shift = None

            eval_norm_mask = (eval_df["target_leak"] == 0).to_numpy()
            eval_pos_mask = (eval_df["target_leak"] == 1).to_numpy()
            eval_event_ids = eval_df["event_id"].to_numpy(dtype=np.int64)
            unique_events = sorted(int(e) for e in np.unique(eval_event_ids[eval_pos_mask]) if e > 0)

            thr_early = float(frozen_model["calibration"]["threshold_early"])
            thr_tail = float(frozen_model["calibration"]["threshold_tail"])

            for branch in BRANCH_ORDER:
                cal_b = [_branch_decision_from_dual(d, branch) for d in cal_decisions]
                eval_b = [_branch_decision_from_dual(d, branch) for d in eval_decisions]

                cal_scorable = np.array([d.scorable for d in cal_b], dtype=bool)
                cal_alarm = np.array([d.alarm for d in cal_b], dtype=bool)
                eval_scorable = np.array([d.scorable for d in eval_b], dtype=bool)
                eval_alarm = np.array([d.alarm for d in eval_b], dtype=bool)

                cal_fp = int(np.sum(cal_alarm))
                cal_n = len(cal_b)
                cal_fa_1000 = 1000.0 * cal_fp / cal_n if cal_n > 0 else float("nan")

                eval_n = len(eval_b)
                eval_sc_n = int(np.sum(eval_scorable))
                eval_cov = float(eval_sc_n / eval_n) if eval_n > 0 else float("nan")

                norm_n = int(np.sum(eval_norm_mask))
                norm_sc_n = int(np.sum(eval_scorable & eval_norm_mask))
                eval_fp = int(np.sum(eval_alarm & eval_norm_mask))
                eval_fa_1000 = 1000.0 * eval_fp / norm_n if norm_n > 0 else float("nan")
                ci_lo, ci_hi = wilson_ci(eval_fp, norm_n, z=wilson_z)

                # Event hits
                ev_hits = 0
                for eid in unique_events:
                    ev_mask = eval_event_ids == eid
                    if bool(np.any(eval_alarm & ev_mask)):
                        ev_hits += 1
                ev_total = len(unique_events)
                ev_misses = ev_total - ev_hits
                ev_recall = float(ev_hits / ev_total) if ev_total > 0 else float("nan")

                if is_post_shift is not None:
                    fp_pre = int(np.sum(eval_alarm & eval_norm_mask & (~is_post_shift)))
                    fp_post = int(np.sum(eval_alarm & eval_norm_mask & is_post_shift))
                    n_pre = int(np.sum(eval_norm_mask & (~is_post_shift)))
                    n_post = int(np.sum(eval_norm_mask & is_post_shift))
                else:
                    fp_pre = None
                    fp_post = None
                    n_pre = None
                    n_post = None

                comparison_rows.append(
                    {
                        "machine": wc,
                        "branch": branch,
                        "fit_n": int(len(fit_df)),
                        "cal_n": int(cal_n),
                        "cal_scorable_n": int(np.sum(cal_scorable)),
                        "cal_fp": cal_fp,
                        "cal_fa_per_1000": round(cal_fa_1000, 4),
                        "eval_total_n": eval_n,
                        "eval_scorable_n": eval_sc_n,
                        "eval_coverage": round(eval_cov, 6),
                        "eval_normal_n": norm_n,
                        "eval_normal_scorable_n": norm_sc_n,
                        "eval_fp": eval_fp,
                        "eval_fa_per_1000": round(eval_fa_1000, 4),
                        "eval_fa_ci95_lo_per_1000": round(1000.0 * ci_lo, 4),
                        "eval_fa_ci95_hi_per_1000": round(1000.0 * ci_hi, 4),
                        "eval_pos_cycles": int(np.sum(eval_pos_mask)),
                        "eval_pos_events": ev_total,
                        "event_hits": ev_hits,
                        "event_misses": ev_misses,
                        "event_recall": round(ev_recall, 6),
                        "threshold_early": round(thr_early, 6),
                        "threshold_tail": round(thr_tail, 6),
                        "target_le_5_per_1000": bool(eval_fa_1000 <= target_fa),
                        "eval_norm_pre_shift_n": n_pre,
                        "eval_fp_pre_shift": fp_pre,
                        "eval_norm_post_shift_n": n_post,
                        "eval_fp_post_shift": fp_post,
                        "next_tire_intrusions": int(eval_intrusions),
                    }
                )

                # Export anonymized eval normal false alarms.
                for idx_i in np.flatnonzero(eval_alarm & eval_norm_mask):
                    row_i = eval_df.iloc[int(idx_i)]
                    dec_i = eval_b[int(idx_i)]
                    false_alarm_rows.append(
                        {
                            "machine": wc,
                            "branch": branch,
                            "anon_cycle_idx": int(row_i["anon_cycle_idx"]),
                            "start_dt": str(row_i["meta_start_dt"]),
                            "trigger_phase": dec_i.trigger_phase,
                            "trigger_signal": dec_i.trigger_signal,
                            "first_alarm_rel_cure_s": (
                                round(float(dec_i.first_alarm_rel_cure_s), 3)
                                if dec_i.first_alarm_rel_cure_s is not None
                                else None
                            ),
                            "first_alarm_rel_dep_s": (
                                round(float(dec_i.first_alarm_rel_dep_s), 3)
                                if dec_i.first_alarm_rel_dep_s is not None
                                else None
                            ),
                            "actual_observable_dt": _format_local_dt(dec_i.first_alarm_t_sec, tz_name),
                            "cycle_score": round(float(dec_i.cycle_score), 6),
                            "threshold": (
                                round(float(dec_i.threshold), 6) if dec_i.threshold is not None else None
                            ),
                            "is_post_downtime": bool(row_i["meta_is_post_downtime"]),
                            "is_post_recording_break": bool(row_i["meta_is_post_recording_break"]),
                        }
                    )

            # Detailed per-event evaluation and multi-window offline/causal diagnostic audit.
            et_t, et_v, ev_t, ev_v, ep_t, ep_v = _extract_channel_arrays(channels, proxy_tag)
            pos_row_indices = np.flatnonzero(eval_pos_mask)
            for pos_i in pos_row_indices:
                row_p = eval_df.iloc[int(pos_i)]
                dual_p = eval_decisions[int(pos_i)]
                tr_p = dual_p.trace
                off_p = _offline_segment_cycle(row_p, ep_t, ep_v, ev_t, ev_v, et_t, et_v, m_seg_cfg)
                bounds_p = _cycle_window_bounds(
                    float(row_p["meta_t_cure_start"]),
                    off_p,
                    tr_p,
                    float(row_p["audit_next_cycle_start"]),
                )
                t_dep_off = bounds_p["P4A"][0]
                if math.isfinite(t_dep_off):
                    p_lo = int(np.searchsorted(et_t, t_dep_off - pre_win_s, side="left"))
                    p_hi = int(np.searchsorted(et_t, t_dep_off, side="right"))
                    pv_sub = et_v[p_lo:p_hi]
                    pv_fin = pv_sub[np.isfinite(pv_sub)]
                    if len(pv_fin):
                        t_pre_off = float(np.median(pv_fin))
                    else:
                        pi = int(np.searchsorted(et_t, t_dep_off, side="right")) - 1
                        t_pre_off = (
                            float(et_v[pi])
                            if pi >= 0 and (t_dep_off - float(et_t[pi])) <= max_hold_s
                            else float("nan")
                        )
                else:
                    t_pre_off = float("nan")

                next_start_p = float(row_p["audit_next_cycle_start"])
                margin_next = (
                    float(next_start_p - tr_p.t_tail_end)
                    if (tr_p.t_tail_end is not None and math.isfinite(next_start_p))
                    else float("nan")
                )
                causal_vs_off_diff = (
                    float(tr_p.depress_rel_s) - float(off_p["t_exhaust_rel_s"])
                    if (tr_p.depress_rel_s is not None and math.isfinite(float(off_p["t_exhaust_rel_s"])))
                    else float("nan")
                )
                end_vs_causal_diff = (
                    float(row_p["meta_cycle_duration_sec"]) - float(tr_p.depress_rel_s)
                    if tr_p.depress_rel_s is not None
                    else float("nan")
                )

                for w in DIAGNOSTIC_WINDOWS:
                    w_lo, w_hi, w_rinc = bounds_p[w]
                    wst = _window_stats_for_cycle(
                        w_lo, w_hi, t_pre_off, et_t, et_v, ev_t, ev_v, right_inclusive=w_rinc
                    )
                    rq = fit_win_quantiles[w]
                    event_window_rows.append(
                        {
                            "machine": wc,
                            "event_id": int(row_p["event_id"]),
                            "anon_cycle_idx": int(row_p["anon_cycle_idx"]),
                            "start_dt": str(row_p["meta_start_dt"]),
                            "proxy_is_setpoint": bool(data_audit["proxy_is_setpoint"]),
                            "window": w,
                            "window_start_rel_cure_s": (
                                round(w_lo - float(row_p["meta_t_cure_start"]), 2)
                                if math.isfinite(w_lo)
                                else None
                            ),
                            "window_end_rel_cure_s": (
                                round(w_hi - float(row_p["meta_t_cure_start"]), 2)
                                if math.isfinite(w_hi)
                                else None
                            ),
                            "duration_s": round(wst["duration_s"], 2) if math.isfinite(wst["duration_s"]) else None,
                            "fresh_temp_samples": int(wst["fresh_temp_n"]),
                            "t_pre_c": round(t_pre_off, 3) if math.isfinite(t_pre_off) else None,
                            "temp_min_c": round(wst["temp_min_c"], 3) if math.isfinite(wst["temp_min_c"]) else None,
                            "temp_mean_c": round(wst["temp_mean_c"], 3) if math.isfinite(wst["temp_mean_c"]) else None,
                            "temp_max_c": round(wst["temp_max_c"], 3) if math.isfinite(wst["temp_max_c"]) else None,
                            "temp_rise_from_pre_c": (
                                round(wst["temp_rise_from_pre_c"], 3)
                                if math.isfinite(wst["temp_rise_from_pre_c"])
                                else None
                            ),
                            "temp_drop_from_pre_c": (
                                round(wst["temp_drop_from_pre_c"], 3)
                                if math.isfinite(wst["temp_drop_from_pre_c"])
                                else None
                            ),
                            "temp_window_delta_c": (
                                round(wst["temp_window_delta_c"], 3)
                                if math.isfinite(wst["temp_window_delta_c"])
                                else None
                            ),
                            "valve_mean_pct": (
                                round(wst["valve_mean_pct"], 3) if math.isfinite(wst["valve_mean_pct"]) else None
                            ),
                            "valve_max_pct": (
                                round(wst["valve_max_pct"], 3) if math.isfinite(wst["valve_max_pct"]) else None
                            ),
                            "fresh_valve_samples": int(wst["fresh_valve_n"]),
                            "max_temp_gap_s": (
                                round(wst["max_temp_gap_s"], 3) if math.isfinite(wst["max_temp_gap_s"]) else None
                            ),
                            "norm_fit_temp_max_p50": round(rq["temp_max_c"]["p50"], 3)
                            if math.isfinite(rq["temp_max_c"]["p50"])
                            else None,
                            "norm_fit_temp_max_p95": round(rq["temp_max_c"]["p95"], 3)
                            if math.isfinite(rq["temp_max_c"]["p95"])
                            else None,
                            "norm_fit_temp_max_p99": round(rq["temp_max_c"]["p99"], 3)
                            if math.isfinite(rq["temp_max_c"]["p99"])
                            else None,
                            "norm_fit_temp_min_p05": round(rq["temp_min_c"]["p05"], 3)
                            if math.isfinite(rq["temp_min_c"]["p05"])
                            else None,
                            "norm_fit_temp_min_p50": round(rq["temp_min_c"]["p50"], 3)
                            if math.isfinite(rq["temp_min_c"]["p50"])
                            else None,
                            "norm_fit_rise_p50": round(rq["temp_rise_from_pre_c"]["p50"], 3)
                            if math.isfinite(rq["temp_rise_from_pre_c"]["p50"])
                            else None,
                            "norm_fit_rise_p95": round(rq["temp_rise_from_pre_c"]["p95"], 3)
                            if math.isfinite(rq["temp_rise_from_pre_c"]["p95"])
                            else None,
                            "norm_fit_rise_p99": round(rq["temp_rise_from_pre_c"]["p99"], 3)
                            if math.isfinite(rq["temp_rise_from_pre_c"]["p99"])
                            else None,
                            "norm_fit_drop_p05": round(rq["temp_drop_from_pre_c"]["p05"], 3)
                            if math.isfinite(rq["temp_drop_from_pre_c"]["p05"])
                            else None,
                            "norm_fit_valve_max_p95": round(rq["valve_max_pct"]["p95"], 3)
                            if math.isfinite(rq["valve_max_pct"]["p95"])
                            else None,
                            "norm_fit_fresh_temp_p50": round(rq["fresh_temp_n"]["p50"], 2)
                            if math.isfinite(rq["fresh_temp_n"]["p50"])
                            else None,
                            "offline_seg_ok": bool(off_p["offline_seg_ok"]),
                            "causal_minus_offline_dep_s": (
                                round(causal_vs_off_diff, 3) if math.isfinite(causal_vs_off_diff) else None
                            ),
                            "cure_end_minus_causal_dep_s": (
                                round(end_vs_causal_diff, 3) if math.isfinite(end_vs_causal_diff) else None
                            ),
                            "tail_stop_reason": tr_p.tail_stop_reason,
                            "margin_before_next_cure_s": (
                                round(margin_next, 2) if math.isfinite(margin_next) else None
                            ),
                        }
                    )

                for branch in BRANCH_ORDER:
                    dec_p = _branch_decision_from_dual(dual_p, branch)
                    event_rows.append(
                        {
                            "machine": wc,
                            "event_id": int(row_p["event_id"]),
                            "anon_cycle_idx": int(row_p["anon_cycle_idx"]),
                            "start_dt": str(row_p["meta_start_dt"]),
                            "cycle_duration_sec": round(float(row_p["meta_cycle_duration_sec"]), 3),
                            "depress_rel_s_causal": (
                                round(float(tr_p.depress_rel_s), 3) if tr_p.depress_rel_s is not None else None
                            ),
                            "depress_reason": tr_p.depress_reason,
                            "offline_exhaust_rel_s": (
                                round(float(off_p["t_exhaust_rel_s"]), 3)
                                if math.isfinite(float(off_p["t_exhaust_rel_s"]))
                                else None
                            ),
                            "causal_minus_offline_dep_s": (
                                round(causal_vs_off_diff, 3) if math.isfinite(causal_vs_off_diff) else None
                            ),
                            "cure_end_minus_causal_dep_s": (
                                round(end_vs_causal_diff, 3) if math.isfinite(end_vs_causal_diff) else None
                            ),
                            "bump_tau_causal": tr_p.t_bump_tau,
                            "vac_tau_causal": tr_p.t_vac_tau,
                            "tail_end_tau_causal": tr_p.tail_end_tau,
                            "tail_stop_reason": tr_p.tail_stop_reason,
                            "t_pre_temp_c": round(tr_p.t_pre_temp_c, 3)
                            if math.isfinite(tr_p.t_pre_temp_c)
                            else None,
                            "early_fresh_samples": len(tr_p.early_samples),
                            "tail_fresh_samples": len(tr_p.tail_samples),
                            "tail_max_gap_s": round(tr_p.tail_max_gap_s, 3)
                            if math.isfinite(tr_p.tail_max_gap_s)
                            else None,
                            "branch": branch,
                            "scorable": int(dec_p.scorable),
                            "hit": int(dec_p.alarm),
                            "trigger_phase": dec_p.trigger_phase,
                            "trigger_signal": dec_p.trigger_signal,
                            "first_alarm_rel_cure_s": (
                                round(float(dec_p.first_alarm_rel_cure_s), 3)
                                if dec_p.first_alarm_rel_cure_s is not None
                                else None
                            ),
                            "first_alarm_rel_dep_s": (
                                round(float(dec_p.first_alarm_rel_dep_s), 3)
                                if dec_p.first_alarm_rel_dep_s is not None
                                else None
                            ),
                            "actual_observable_dt": _format_local_dt(dec_p.first_alarm_t_sec, tz_name),
                            "fresh_samples_until_alarm": dec_p.fresh_samples_until_alarm,
                            "cycle_score": (
                                round(float(dec_p.cycle_score), 6) if math.isfinite(dec_p.cycle_score) else None
                            ),
                            "threshold": (
                                round(float(dec_p.threshold), 6) if dec_p.threshold is not None else None
                            ),
                            "miss_or_unscorable_reason": dec_p.miss_or_unscorable_reason,
                        }
                    )

            machine_metadata[wc] = {
                "data_audit": data_audit,
                "nominal_timing": frozen_model["timing"],
                "calibration": frozen_model["calibration"],
                "tail_normalizers": {
                    "norm_temp_q": frozen_model["tail_ref"]["norm_temp_q"],
                    "norm_delta_q": frozen_model["tail_ref"]["norm_delta_q"],
                    "max_supported_tau": frozen_model["tail_ref"]["max_supported_tau"],
                },
                "early_last_supported_s": frozen_model["early_ref"]["last_supported_s"],
                "anti_leakage": {
                    "fit_positive_count": 0,
                    "cal_positive_count": 0,
                    "eval_perturbation_max_abs_diff": float(invariance_diff),
                    "cal_next_tire_intrusions": int(cal_intrusions),
                    "cal_min_margin_before_next_s": round(cal_min_margin, 3)
                    if math.isfinite(cal_min_margin)
                    else None,
                    "eval_next_tire_intrusions": int(eval_intrusions),
                    "eval_min_margin_before_next_s": round(eval_min_margin, 3)
                    if math.isfinite(eval_min_margin)
                    else None,
                },
                "fit_boundary_summary": fit_boundary_summary,
                "fit_window_quantiles": fit_win_quantiles,
            }

        comp_df = pd.DataFrame(comparison_rows)
        events_df = pd.DataFrame(event_rows)
        win_diag_df = pd.DataFrame(event_window_rows)
        fa_df = pd.DataFrame(
            false_alarm_rows,
            columns=[
                "machine",
                "branch",
                "anon_cycle_idx",
                "start_dt",
                "trigger_phase",
                "trigger_signal",
                "first_alarm_rel_cure_s",
                "first_alarm_rel_dep_s",
                "actual_observable_dt",
                "cycle_score",
                "threshold",
                "is_post_downtime",
                "is_post_recording_break",
            ],
        )

        comp_df.to_csv(out_dir / "comparison.csv", index=False, encoding="utf-8")
        events_df.to_csv(out_dir / "events.csv", index=False, encoding="utf-8")
        win_diag_df.to_csv(out_dir / "event_window_diagnostics.csv", index=False, encoding="utf-8")
        fa_df.to_csv(out_dir / "false_alarms.csv", index=False, encoding="utf-8")
        (out_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

        metadata = {
            "experiment": "dual_p4_v1",
            "git_head": _read_git_head(root),
            "config_sha256": _canonical_json_sha256(cfg),
            "versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pyarrow.__version__,
                "pyyaml": yaml.__version__,
            },
            "machines": machine_metadata,
        }
        _write_json(out_dir / "run_metadata.json", metadata)

        privacy = _scan_output_privacy(out_dir, all_forbidden_barcodes)
        metadata["privacy_scan"] = privacy
        _write_json(out_dir / "run_metadata.json", metadata)
        if privacy["barcode_file_hits"] > 0 or privacy["xlsx_filename_file_hits"] > 0:
            raise RuntimeError(f"Privacy scan failed on exported artifacts: {privacy}")

        for row in comparison_rows:
            LOGGER.info(
                "%s %-10s cov=%.4f eval_fp=%d/%d (%.2f/1000) hits=%d/%d cal_fp=%d/%d",
                row["machine"],
                row["branch"],
                row["eval_coverage"],
                row["eval_fp"],
                row["eval_normal_n"],
                row["eval_fa_per_1000"],
                row["event_hits"],
                row["eval_pos_events"],
                row["cal_fp"],
                row["cal_n"],
            )
        LOGGER.info("Completed dual_p4 benchmark cleanly; privacy_scan=%s", privacy)
        return {
            "output_dir": str(out_dir),
            "comparison": comparison_rows,
            "events": event_rows,
            "metadata": metadata,
        }
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()
