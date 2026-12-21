"""Causal multi-stage telemetry loading, fit-only references, and feature extraction.

Implements strictly causal stage boundaries (P0, P1, P2A, P2B, P3A, P3B, P4A, B/P4B gating),
fit-fold-only normal trajectory and pressure-progress references, availability registries,
and sampling-density (decimation / held-value) sensitivity utilities.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import yaml

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureSpec:
    """Static metadata describing one stage candidate feature."""

    name: str
    stage: str
    physical_group: str
    unit: str
    direction: int  # +1: one-sided warming/up, 0: two-sided dev, -99: context only
    min_info: str
    nominal_order_s: float
    timing_label: str
    formula: str


STAGE_FEATURE_SPECS: dict[str, FeatureSpec] = {
    "p0_init_temp_c": FeatureSpec(
        "p0_init_temp_c",
        "P0",
        "context_init",
        "C",
        -99,
        ">=1 temp obs in [start-30, start]",
        -600.0,
        "context_only",
        "median(T[start-30:start+1])",
    ),
    "p0_restart_flag": FeatureSpec(
        "p0_restart_flag",
        "P0",
        "context_init",
        "0/1",
        -99,
        "previous cycle start available",
        -600.0,
        "context_only",
        "1 if (start_i - start_{i-1}) > restart_gap_s else 0",
    ),
    "p1_pressurize_dur_s": FeatureSpec(
        "p1_pressurize_dur_s",
        "P1",
        "context_press",
        "s",
        -99,
        "causal P1 steady confirmation",
        -520.0,
        "context_only",
        "t_p1_end - t_cure_on",
    ),
    "p1_plateau_pressure_bar": FeatureSpec(
        "p1_plateau_pressure_bar",
        "P1",
        "context_press",
        "bar",
        -99,
        "causal P1 steady confirmation",
        -520.0,
        "context_only",
        "median(P[t_p1_end-4:t_p1_end+1])",
    ),
    "p2a_temp_dev_med_c": FeatureSpec(
        "p2a_temp_dev_med_c",
        "P2A",
        "temp_p2",
        "C",
        1,
        ">=1 temp obs in P2A post-peak window",
        -420.0,
        "causal_online_pre_t0",
        "median(T(t) - mu_p2a(t - t_p1_end)) for dt in [30, 85]",
    ),
    "p2a_rebound_from_min_c": FeatureSpec(
        "p2a_rebound_from_min_c",
        "P2A",
        "temp_p2",
        "C",
        1,
        ">=2 fresh temp obs in P2A",
        -420.0,
        "causal_online_pre_t0",
        "max_{t in P2A}(T(t) - min_{u<=t} T(u))",
    ),
    "p2b_temp_resid_med_c": FeatureSpec(
        "p2b_temp_resid_med_c",
        "P2B",
        "temp_p2",
        "C",
        1,
        ">=1 temp obs in P2B",
        -250.0,
        "causal_online_pre_t0",
        "median(T(t) - mu_p2b(t - t_p1_end)) in P2B",
    ),
    "p2b_temp_resid_max_c": FeatureSpec(
        "p2b_temp_resid_max_c",
        "P2B",
        "temp_p2",
        "C",
        1,
        ">=1 temp obs in P2B",
        -250.0,
        "causal_online_pre_t0",
        "max(T(t) - mu_p2b(t - t_p1_end)) in P2B",
    ),
    "p2b_persist_high_s": FeatureSpec(
        "p2b_persist_high_s",
        "P2B",
        "temp_p2",
        "count",
        1,
        ">=1 fresh temp obs in P2B",
        -250.0,
        "causal_online_pre_t0",
        "count of distinct fresh obs in P2B exceeding fit P2B q95 residual",
    ),
    "p3a_temp_dev_at_p_c": FeatureSpec(
        "p3a_temp_dev_at_p_c",
        "P3A",
        "temp_p3",
        "C",
        1,
        "causal P3A ramp + >=1 temp obs",
        -150.0,
        "causal_online_pre_t0",
        "median(T(t) - mu_p3a_by_p(P(t))) in P3A",
    ),
    "p3a_press_drop_rate_bar_per_s": FeatureSpec(
        "p3a_press_drop_rate_bar_per_s",
        "P3A",
        "context_press",
        "bar/s",
        -99,
        "causal P3A ramp",
        -150.0,
        "context_only",
        "(P(t_p3a_start) - P(t_p3a_end)) / dur_p3a",
    ),
    "p3b_online_slope_c": FeatureSpec(
        "p3b_online_slope_c",
        "P3B",
        "temp_p3",
        "C",
        1,
        "causal pre-exhaust checkpoints with P >= 8 bar",
        -30.0,
        "causal_online_pre_t0",
        "max_{t in P3B_online}(med(T[t-30:t]) - med(T[t-120:t-90]))",
    ),
    "p3b_online_press_dev_bar": FeatureSpec(
        "p3b_online_press_dev_bar",
        "P3B",
        "press_p3",
        "bar",
        0,
        "causal P3B hold pressure available",
        -30.0,
        "causal_online_pre_t0",
        "abs(median(P_p3b_online) - fit_p3b_p_med)",
    ),
    "p3b_online_valve_comp_pct": FeatureSpec(
        "p3b_online_valve_comp_pct",
        "P3B",
        "valve_p3",
        "pct",
        0,
        "valve active in fit fold and P3B available",
        -30.0,
        "causal_online_pre_t0",
        "abs(mean(V_p3b_online) - fit_p3b_v_med)",
    ),
    "p3b_pre_slope_at_t0_c": FeatureSpec(
        "p3b_pre_slope_at_t0_c",
        "P3B_ref",
        "temp_p3",
        "C",
        1,
        "valid t0 anchor + ref + [-120,-90) temp",
        0.0,
        "retrospective_at_t0_anchor",
        "ref_t0 - median(T[t0-120:t0-90])",
    ),
    "p3b_pre_temp_at_t0_c": FeatureSpec(
        "p3b_pre_temp_at_t0_c",
        "P3B_ref",
        "context_init",
        "C",
        1,
        "valid t0 anchor + ref temp",
        0.0,
        "retrospective_at_t0_anchor",
        "median(T[t0-30:t0]) fallback [-60,0)",
    ),
    "p4a_r10_max_c": FeatureSpec(
        "p4a_r10_max_c",
        "P4A_early",
        "temp_p4a_early",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,10]",
        10.0,
        "causal_online_p4a",
        "max_{u in [0,10]}(T(t0+u) - ref)",
    ),
    "p4a_r20_max_c": FeatureSpec(
        "p4a_r20_max_c",
        "P4A_early",
        "temp_p4a_early",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,20]",
        20.0,
        "causal_online_p4a",
        "max_{u in [0,20]}(T(t0+u) - ref)",
    ),
    "p4a_r20_mean_c": FeatureSpec(
        "p4a_r20_mean_c",
        "P4A_early",
        "temp_p4a_early",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,20]",
        20.5,
        "causal_online_p4a",
        "mean_{u in [0,20]}(T(t0+u) - ref)",
    ),
    "p4a_r20_traj_dev_max_c": FeatureSpec(
        "p4a_r20_traj_dev_max_c",
        "P4A_early",
        "temp_p4a_early",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,20]",
        20.2,
        "causal_online_p4a",
        "max_{u in [0,20]}((T(t0+u) - ref) - mu_t(u))",
    ),
    "p4a_r30_max_c": FeatureSpec(
        "p4a_r30_max_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,30]",
        30.0,
        "causal_online_p4a",
        "max_{u in [0,30]}(T(t0+u) - ref)",
    ),
    "p4a_r30_mean_c": FeatureSpec(
        "p4a_r30_mean_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,30]",
        30.5,
        "causal_online_p4a",
        "mean_{u in [0,30]}(T(t0+u) - ref)",
    ),
    "p4a_r30_traj_dev_max_c": FeatureSpec(
        "p4a_r30_traj_dev_max_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [0,30]",
        30.2,
        "causal_online_p4a",
        "max_{u in [0,30]}((T(t0+u) - ref) - mu_t(u))",
    ),
    "p4a_late_traj_dev_max_c": FeatureSpec(
        "p4a_late_traj_dev_max_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp in [21,min(30,tau_stop))",
        30.3,
        "causal_online_p4a",
        "max_{u in [21,min(30,tau_stop))}((T(t0+u) - ref) - mu_t(u))",
    ),
    "p4a_r30_gated_max_c": FeatureSpec(
        "p4a_r30_gated_max_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp before B/P4B stop",
        28.0,
        "causal_online_p4a",
        "max_{u in [0,min(30,tau_stop))}(T(t0+u) - ref)",
    ),
    "p4a_r30_gated_traj_dev_max_c": FeatureSpec(
        "p4a_r30_gated_traj_dev_max_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + >=1 temp before B/P4B stop",
        28.2,
        "causal_online_p4a",
        "max_{u in [0,min(30,tau_stop))}((T(t0+u) - ref) - mu_t(u))",
    ),
    "p4a_late_cov_only_traj_c": FeatureSpec(
        "p4a_late_cov_only_traj_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "zero temp obs in [0,20] and >=1 obs in [21,min(30,tau_stop))",
        29.5,
        "causal_online_p4a",
        "late gated trajectory residual ONLY when [0,20] has zero temp obs",
    ),
    "p4a_local_peak_rise_c": FeatureSpec(
        "p4a_local_peak_rise_c",
        "P4A_late",
        "temp_p4a_late",
        "C",
        1,
        "causal rollback >=0.3 C after peak in [0,30]",
        35.0,
        "delayed_peak_confirm",
        "confirmed local peak rise; decision timestamp at rollback confirmation",
    ),
    "p4a_pprog_dev_max_20_c": FeatureSpec(
        "p4a_pprog_dev_max_20_c",
        "P4A_D",
        "temp_p4a_early",
        "C",
        1,
        "valid t0 + ref + P_pre + >=1 temp in [0,20]",
        20.4,
        "causal_online_p4a",
        "max_{u in [0,20]}((T(t0+u) - ref) - mu_phi(phi(u)))",
    ),
    "p4a_pprog_dev_max_30_c": FeatureSpec(
        "p4a_pprog_dev_max_30_c",
        "P4A_D",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + P_pre + >=1 temp in [0,30]",
        30.4,
        "causal_online_p4a",
        "max_{u in [0,30]}((T(t0+u) - ref) - mu_phi(phi(u)))",
    ),
    "p4a_pprog_dev_max_gated_c": FeatureSpec(
        "p4a_pprog_dev_max_gated_c",
        "P4A_D",
        "temp_p4a_late",
        "C",
        1,
        "valid t0 + ref + P_pre + >=1 temp before B/P4B stop",
        28.4,
        "causal_online_p4a",
        "max_{u in [0,min(30,tau_stop))}((T(t0+u) - ref) - mu_phi(phi(u)))",
    ),
    "p4a_press_weighted_rise_30_c": FeatureSpec(
        "p4a_press_weighted_rise_30_c",
        "P4A_D",
        "tp_timing",
        "C",
        1,
        "valid t0 + ref + P_pre + >=1 temp before stop",
        28.6,
        "causal_online_p4a",
        "max_{u < stop}(max(0, (T-ref)-mu_t(u)) * (0.2 + P(u)/P_pre))",
    ),
    "p4a_press_at_t_onset_ratio": FeatureSpec(
        "p4a_press_at_t_onset_ratio",
        "P4A_D",
        "tp_timing",
        "ratio",
        1,
        "valid t0 + temp rise >= theta_T in [0,30]",
        29.0,
        "causal_online_p4a",
        "P(tau_t_onset) / P_pre at first u with T-ref >= theta_T",
    ),
    "p4a_tp_lead_s": FeatureSpec(
        "p4a_tp_lead_s",
        "P4A_D",
        "tp_timing",
        "s",
        1,
        "valid t0 + both tau_t_onset and tau_p_low observed in [0,30]",
        34.0,
        "delayed_tp_confirm",
        "tau_p_low - tau_t_onset; confirmed at max(tau_p_low, tau_t_onset)",
    ),
    "p4a_press_resid_dev_bar": FeatureSpec(
        "p4a_press_resid_dev_bar",
        "P4A_D",
        "press_p4a",
        "bar",
        0,
        "valid t0 + >=1 pressure obs in [8,18)",
        17.0,
        "causal_online_p4a",
        "abs(median(P[t0+8:t0+18]) - fit_p4a_press_resid_med)",
    ),
    "p4a_valve_comp_resid_30_c": FeatureSpec(
        "p4a_valve_comp_resid_30_c",
        "P4A_D",
        "valve_p4a",
        "C",
        1,
        "valve active in fit fold + valid t0 + >=1 temp in [0,30]",
        30.6,
        "causal_online_p4a",
        "max_{u in [0,30]}((T-ref) - mu_t(u) - beta_v * max(0, V(u)-v_base))",
    ),
}


@dataclass
class MachineTelemetry:
    """Unified 1-second machine telemetry preserving every input cycle identity."""

    machine: str
    starts: np.ndarray
    cycle_idx: np.ndarray
    y: np.ndarray
    days: np.ndarray
    dates: np.ndarray
    pressure: np.ndarray
    temp: np.ndarray
    temp_is_fresh: np.ndarray
    valve: np.ndarray | None
    valve_source: str
    temp_source_type: str  # "held_1hz_export" or "event_timestamp_fresh"
    epoch_sec: float


@dataclass(frozen=True)
class FitStageReference:
    """Normal-cycle reference curves and scales fitted strictly on fit-fold rows."""

    machine: str
    fit_n: int
    p_high_ref: float
    p1_dur_q01: float
    p1_dur_q99: float
    p2a_temp_med: np.ndarray  # shape (p2a_dur + 1,)
    p2b_temp_med: np.ndarray  # shape (p2b_max_dur + 1,)
    p2b_resid_q95: float
    p3a_p_edges: np.ndarray
    p3a_temp_by_p_med: np.ndarray
    p3b_pressure_med: float
    p3b_valve_med: float
    p4a_delta_time_med: np.ndarray  # shape (31,)
    p4a_delta_pprog_med: np.ndarray  # shape (n_bins,)
    p4a_pprog_edges: np.ndarray
    p4a_press_resid_med: float
    p4a_theta_t_onset: float
    valve_active_p3b: bool
    valve_active_p4a: bool
    valve_p4a_base_pct: float
    valve_p4a_beta_c_per_pct: float
    p4a_conservative_cap_s: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine": self.machine,
            "fit_n": int(self.fit_n),
            "p_high_ref": float(self.p_high_ref),
            "p1_dur_q01": float(self.p1_dur_q01),
            "p1_dur_q99": float(self.p1_dur_q99),
            "p2b_resid_q95": float(self.p2b_resid_q95),
            "p3b_pressure_med": float(self.p3b_pressure_med),
            "p3b_valve_med": float(self.p3b_valve_med),
            "p4a_press_resid_med": float(self.p4a_press_resid_med),
            "p4a_theta_t_onset": float(self.p4a_theta_t_onset),
            "valve_active_p3b": bool(self.valve_active_p3b),
            "valve_active_p4a": bool(self.valve_active_p4a),
            "valve_p4a_base_pct": float(self.valve_p4a_base_pct),
            "valve_p4a_beta_c_per_pct": float(self.valve_p4a_beta_c_per_pct),
            "p4a_conservative_cap_s": int(self.p4a_conservative_cap_s),
        }


@dataclass
class ExtractedStageData:
    """Extracted cycle feature table plus aligned 31-second P4A causal traces."""

    machine: str
    frame: pd.DataFrame
    p4a_traces: dict[str, np.ndarray] = field(default_factory=dict)
    fit_ref: FitStageReference | None = None


def load_stage_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration for the stage feature selection study."""
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping config in {path}")
    return cfg


def assert_scope_allowed(machines: Sequence[str], cfg: Mapping[str, Any]) -> None:
    """Enforce frozen holdout scope: reject CU410 and CUG02/G02 strictly."""
    excluded = {str(m).strip().upper() for m in cfg["scope"]["excluded_frozen_machines"]}
    for mc in machines:
        norm = str(mc).strip().upper()
        if norm in excluded or "410" in norm or "G02" in norm:
            raise ValueError(f"Machine {mc!r} is strictly excluded from development scope")


def _clean_temperature(arr: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    tcfg = cfg["timing"]
    lo = float(tcfg["valid_temp_min_c"])
    hi = float(tcfg["valid_temp_max_c"])
    out = np.asarray(arr, dtype=np.float64).copy()
    bad = (~np.isfinite(out)) | (out <= lo) | (out >= hi)
    out[bad] = np.nan
    return out


def _detect_value_change_fresh(arr: np.ndarray, eps: float) -> np.ndarray:
    """Mark finite entries that represent first finite value or genuine numeric change."""
    n = len(arr)
    fresh = np.zeros(n, dtype=bool)
    if n == 0:
        return fresh
    fin = np.isfinite(arr)
    fresh[0] = bool(fin[0])
    if n > 1:
        changed = fin[1:] & ((~fin[:-1]) | (np.abs(arr[1:] - arr[:-1]) > eps))
        fresh[1:] = changed
    return fresh


def _load_cu308_actual_pressure(folder: Path, expected_len: int) -> np.ndarray:
    """Stream actual CU308 bladder pressure from batch_20261215 CSV."""
    candidates = sorted(folder.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No pressure CSV found in {folder}")
    path = candidates[0]
    reader = pa_csv.open_csv(
        path,
        read_options=pa_csv.ReadOptions(skip_rows=1, block_size=8 << 20),
        convert_options=pa_csv.ConvertOptions(
            include_columns=["QualityState", "Value"],
            column_types={"QualityState": pa.string(), "Value": pa.string()},
        ),
    )
    parts: list[np.ndarray] = []
    for batch in reader:
        vals = pc.if_else(pc.equal(batch[0], "Good"), batch[1], None)
        parts.append(vals.cast(pa.float64()).to_numpy(zero_copy_only=False))
    pressure = np.concatenate(parts)
    if expected_len > 0 and pressure.size != expected_len:
        raise ValueError(f"Expected CU308 pressure length {expected_len}, got {pressure.size}")
    return pressure


def _resolve_cache_dir(cache_root: Path) -> Path:
    current = (cache_root / "CURRENT").read_text(encoding="utf-8").strip()
    return cache_root / current


def _discover_valve_channel_id(cache_dir: Path, default_id: int) -> tuple[int | None, str]:
    """Check cache metadata for valve channel ID; fall back cautiously if file exists."""
    for meta_name in ("manifest.json", "metadata.json", "channels.json", "index.json"):
        meta_path = cache_dir / meta_name
        if not meta_path.exists():
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = payload.get("channels") if isinstance(payload, dict) else payload
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                text = json.dumps(entry, ensure_ascii=False).lower()
                if "valve" in text or "controlvalve" in text:
                    cid = entry.get("channel_id", entry.get("id", idx)) if isinstance(entry, dict) else idx
                    return int(cid), f"manifest:{meta_name}:ch{int(cid)}"
        elif isinstance(entries, dict):
            for k, v in entries.items():
                text = (str(k) + " " + json.dumps(v, ensure_ascii=False)).lower()
                if "valve" in text or "controlvalve" in text:
                    if isinstance(v, dict) and "channel_id" in v:
                        cid = int(v["channel_id"])
                    elif str(k).isdigit():
                        cid = int(k)
                    else:
                        cid = default_id
                    return cid, f"manifest:{meta_name}:ch{cid}"
    ch_path = cache_dir / "channels" / f"channel-{default_id:04d}.parquet"
    if ch_path.exists():
        return int(default_id), f"default_channel_{default_id:04d}"
    return None, "unavailable"


def _sample_cache_channel(
    cache_dir: Path,
    channel_id: int,
    times: np.ndarray,
    hold_sec: float,
    *,
    fresh: bool = False,
) -> np.ndarray:
    """Sample historian cache channel onto target epoch timestamps using ZOH or fresh-only."""
    path = cache_dir / "channels" / f"channel-{channel_id:04d}.parquet"
    ch = pd.read_parquet(path, columns=["t_sec", "val"])
    t = ch["t_sec"].to_numpy(dtype=np.float64)
    v = ch["val"].to_numpy(dtype=np.float64)
    ix = np.searchsorted(t, times, side="right") - 1
    valid = (ix >= 0) & (times - t[np.maximum(ix, 0)] <= hold_sec)
    if fresh:
        valid &= (times - t[np.maximum(ix, 0)]) < 1.0
    out = np.full(times.shape, np.nan, dtype=np.float64)
    out[valid] = v[ix[valid]]
    return out


def load_machine_telemetry(machine: str, root: Path, cfg: Mapping[str, Any]) -> MachineTelemetry:
    """Load local machine telemetry strictly within authorized development/shift scope."""
    mc = str(machine).strip().upper()
    assert_scope_allowed([mc], cfg)

    tcfg = cfg["timing"]
    epoch_ts = pd.Timestamp(tcfg["epoch_iso"], tz=tcfg["timezone"])
    epoch_sec = float(epoch_ts.timestamp())
    eps = float(cfg["stages"]["value_change_eps"])

    if mc in ("CU109", "CU119"):
        npz_path = root / cfg["inputs"]["batch_candidates_dir"] / f"{mc}.npz"
        with np.load(npz_path) as z:
            pressure = np.asarray(z["pressure"], dtype=np.float64)
            temp = _clean_temperature(np.asarray(z["temp"], dtype=np.float64), cfg)
            valve = np.asarray(z["valve"], dtype=np.float64) if "valve" in z.files else None
            starts = np.asarray(z["starts"], dtype=np.int64)
            y = np.asarray(z["y"], dtype=np.int64)
        temp_is_fresh = _detect_value_change_fresh(temp, eps)
        valve_source = "npz_valve" if valve is not None else "unavailable"
        temp_source_type = "held_1hz_export"
    elif mc in ("CU308", "CU412"):
        ch_cfg = cfg["inputs"]["channel_defaults"]
        if mc == "CU308":
            sheet_path = root / cfg["inputs"]["cu308"]["cycle_index_parquet"]
            cache_dir = _resolve_cache_dir(root / cfg["inputs"]["cu308"]["channels_cache"])
            pressure = _load_cu308_actual_pressure(
                root / cfg["inputs"]["cu308"]["actual_pressure_dir"],
                int(cfg["inputs"]["cu308"]["expected_pressure_len"]),
            )
        else:
            sheet_path = root / cfg["inputs"]["cu412"]["features_parquet"]
            cache_dir = _resolve_cache_dir(root / cfg["inputs"]["cu412"]["channels_cache"])
            pressure = np.empty(0, dtype=np.float64)

        d = pd.read_parquet(sheet_path, columns=["meta_t_cure_start", "target_leak", "meta_qc_class"])
        starts = np.floor(d["meta_t_cure_start"].to_numpy(dtype=np.float64) - epoch_sec).astype(np.int64)
        y = d["target_leak"].to_numpy(dtype=np.int64).copy()
        is_o = d["meta_qc_class"].fillna("").astype(str).str.startswith("O").to_numpy(dtype=bool)
        y[is_o] = -1

        grid_len = max(int(pressure.size), int(starts.max()) + 1000) if starts.size else int(pressure.size)
        grid_times = epoch_sec + np.arange(grid_len, dtype=np.float64) + 0.001
        if mc == "CU412":
            pressure = _sample_cache_channel(
                cache_dir,
                int(ch_cfg["pressure"]),
                grid_times,
                float(ch_cfg["pressure_hold_sec"]),
                fresh=False,
            )
        temp_raw = _sample_cache_channel(
            cache_dir,
            int(ch_cfg["temp"]),
            grid_times,
            float(ch_cfg["temp_hold_sec"]),
            fresh=True,
        )
        temp = _clean_temperature(temp_raw, cfg)
        temp_is_fresh = np.isfinite(temp)

        valve_cid, valve_source = _discover_valve_channel_id(cache_dir, int(ch_cfg["valve"]))
        if valve_cid is not None:
            valve = _sample_cache_channel(
                cache_dir,
                valve_cid,
                grid_times,
                float(ch_cfg["valve_hold_sec"]),
                fresh=False,
            )
        else:
            valve = None
        temp_source_type = "event_timestamp_fresh"
    else:
        raise ValueError(f"Unsupported machine: {mc!r}")

    cycle_idx = np.arange(len(starts), dtype=np.int64)
    days = np.floor(starts.astype(np.float64) / 86400.0).astype(np.int64)
    dates = np.array(
        [(epoch_ts + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%d") for s in starts],
        dtype=object,
    )
    LOGGER.info(
        "Loaded %s: cycles=%d len_s=%d valve_source=%s temp_source=%s",
        mc,
        len(starts),
        len(pressure),
        valve_source,
        temp_source_type,
    )
    return MachineTelemetry(
        machine=mc,
        starts=starts,
        cycle_idx=cycle_idx,
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=temp_is_fresh,
        valve=valve,
        valve_source=valve_source,
        temp_source_type=temp_source_type,
        epoch_sec=epoch_sec,
    )


def _finite_median(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.median(fin)) if fin.size else float("nan")


def _finite_mean(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size else float("nan")


def _finite_max(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.max(fin)) if fin.size else float("nan")


def _safe_slice(arr: np.ndarray, lo: int, hi: int, max_idx: int) -> np.ndarray:
    """Extract arr[lo:hi] clipped strictly to [0, max_idx] with NaN outside bounds."""
    if hi <= lo:
        return np.empty(0, dtype=np.float64)
    eff_hi = min(hi, max_idx + 1)
    if eff_hi <= lo:
        return np.full(hi - lo, np.nan, dtype=np.float64)
    out = np.full(hi - lo, np.nan, dtype=np.float64)
    src_lo = max(0, lo)
    src_hi = min(len(arr), eff_hi)
    if src_hi > src_lo:
        dst_lo = src_lo - lo
        dst_hi = dst_lo + (src_hi - src_lo)
        out[dst_lo:dst_hi] = arr[src_lo:src_hi]
    return out


def _safe_slice_bool(arr: np.ndarray, lo: int, hi: int, max_idx: int) -> np.ndarray:
    if hi <= lo:
        return np.empty(0, dtype=bool)
    eff_hi = min(hi, max_idx + 1)
    out = np.zeros(hi - lo, dtype=bool)
    src_lo = max(0, lo)
    src_hi = min(len(arr), eff_hi)
    if src_hi > src_lo:
        dst_lo = src_lo - lo
        dst_hi = dst_lo + (src_hi - src_lo)
        out[dst_lo:dst_hi] = arr[src_lo:src_hi]
    return out


def _detect_causal_p1_and_pre_stages(
    pressure: np.ndarray,
    start_s: int,
    max_idx: int,
    p_high_ref: float,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Causally detect P1, P2A, P2B, P3A, and P3B bounds strictly up to max_idx."""
    scfg = cfg["stages"]
    pre_s = int(scfg["p1_search_pre_s"])
    post_s = int(scfg["p1_search_post_s"])
    anchor_p = float(scfg["p1_anchor_ratio"]) * p_high_ref
    high_p = float(scfg["p1_high_ratio"]) * p_high_ref
    steady_min_p = float(scfg["p1_steady_min_ratio"]) * p_high_ref
    steady_win = int(scfg["p1_steady_window_s"])
    steady_ptp = float(scfg["p1_steady_ptp_ratio"]) * p_high_ref
    p1_max_dur = int(scfg["p1_max_dur_s"])

    # Locate causal curing pressure rise onset t_cure_on.
    t_cure_on: int | None = None
    if 0 <= start_s <= max_idx and np.isfinite(pressure[start_s]) and pressure[start_s] >= anchor_p:
        # Already pressurized at barcode timestamp; trace backward in past only.
        lo = max(0, start_s - pre_s)
        seg = pressure[lo : start_s + 1]
        below = np.flatnonzero((~np.isfinite(seg)) | (seg < anchor_p))
        if below.size:
            t_cure_on = int(lo + int(below[-1]) + 1)
        else:
            t_cure_on = int(lo)
    else:
        lo = max(0, start_s)
        hi = min(max_idx, start_s + post_s)
        if hi >= lo:
            seg = pressure[lo : hi + 1]
            hits = np.flatnonzero(np.isfinite(seg) & (seg >= anchor_p))
            if hits.size:
                t_cure_on = int(lo + int(hits[0]))

    if t_cure_on is None or t_cure_on > max_idx:
        return {
            "t_cure_on": None,
            "t_p1_end": None,
            "p1_dur_s": float("nan"),
            "p1_plateau_bar": float("nan"),
            "t_p2a_end": None,
            "t_p2b_end": None,
            "p2b_confirmed": False,
            "t_p3a_start": None,
            "t_p3a_end": None,
            "t_p3b_end": None,
        }

    # Causal P1 completion: steady_win-second steady window above steady_min_p and >= high_p.
    p1_hi = min(max_idx, t_cure_on + p1_max_dur)
    t_p1_end: int | None = None
    win_start = max(t_cure_on, 0)
    if p1_hi - win_start + 1 >= steady_win:
        p_win = pressure[win_start : p1_hi + 1]
        sw = np.lib.stride_tricks.sliding_window_view(p_win, steady_win)
        all_fin = np.all(np.isfinite(sw), axis=1)
        if np.any(all_fin):
            w_min = np.min(sw, axis=1)
            w_max = np.max(sw, axis=1)
            ok = all_fin & (w_min >= steady_min_p) & (sw[:, -1] >= high_p) & ((w_max - w_min) <= steady_ptp)
            hits = np.flatnonzero(ok)
            if hits.size:
                t_p1_end = int(win_start + int(hits[0]) + steady_win - 1)

    if t_p1_end is None:
        return {
            "t_cure_on": t_cure_on,
            "t_p1_end": None,
            "p1_dur_s": float("nan"),
            "p1_plateau_bar": float("nan"),
            "t_p2a_end": None,
            "t_p2b_end": None,
            "p2b_confirmed": False,
            "t_p3a_start": None,
            "t_p3a_end": None,
            "t_p3b_end": None,
        }

    p1_plateau = _finite_median(pressure[max(0, t_p1_end - steady_win + 1) : t_p1_end + 1])
    p2a_dur = int(scfg["p2a_duration_s"])
    t_p2a_end = min(max_idx, t_p1_end + p2a_dur)

    # Causal P2B end / P3A start detection.
    p2b_min = int(scfg["p2b_min_dur_s"])
    p2b_max = int(scfg["p2b_max_dur_s"])
    drop_ratio = float(scfg["p2b_drop_ratio"])
    drop_delta = float(scfg["p2b_drop_delta_bar"])
    confirm_s = int(scfg["p2b_confirm_s"])

    p2b_start = t_p1_end + p2a_dur
    t_p3a_start: int | None = None
    t_p2b_end: int | None = None
    if p2b_start <= max_idx:
        p_high_cur = _finite_median(
            pressure[p2b_start : min(max_idx + 1, p2b_start + p2b_min)]
        )
        if not math.isfinite(p_high_cur):
            p_high_cur = p1_plateau
        scan_lo = p2b_start + p2b_min
        scan_hi = min(max_idx, p2b_start + p2b_max)
        if scan_hi >= scan_lo:
            seg_p = pressure[scan_lo : scan_hi + 1]
            p_drop_cut = float(cfg["timing"]["pressure_drop_bar"])
            # Check for early drop below 6 bar or sustained drop below drop_ratio * p_high_cur.
            low6 = np.flatnonzero(np.isfinite(seg_p) & (seg_p < p_drop_cut))
            first_low6 = int(low6[0]) if low6.size else len(seg_p)
            sub_p = seg_p[:first_low6]
            if sub_p.size >= confirm_s:
                prev_idx = np.arange(scan_lo, scan_lo + sub_p.size) - 10
                p_prev = np.where(prev_idx >= 0, pressure[np.maximum(prev_idx, 0)], np.nan)
                cond = np.isfinite(sub_p) & (sub_p < drop_ratio * p_high_cur) & (
                    (~np.isfinite(p_prev)) | (sub_p <= p_prev - drop_delta)
                )
                if confirm_s == 1:
                    c_hits = np.flatnonzero(cond)
                else:
                    c_sw = np.lib.stride_tricks.sliding_window_view(cond, confirm_s)
                    c_hits = np.flatnonzero(np.all(c_sw, axis=1)) + (confirm_s - 1)
                if c_hits.size:
                    t_hit = int(scan_lo + int(c_hits[0]))
                    t_p3a_start = t_hit
                    t_p2b_end = t_hit
            if t_p2b_end is None and first_low6 < len(seg_p):
                t_p2b_end = int(scan_lo + first_low6 - 1)
        if t_p2b_end is None:
            t_p2b_end = int(min(max_idx, p2b_start + p2b_max))
            p2b_confirmed = (p2b_start + p2b_max) <= max_idx
        else:
            p2b_confirmed = True
    else:
        p2b_confirmed = False

    # Causal P3A end detection (settling into mid-pressure hold >= p3a_min_mid_bar).
    t_p3a_end: int | None = None
    if t_p3a_start is not None and t_p3a_start + int(scfg["p3a_min_dur_s"]) <= max_idx:
        p3a_lo = t_p3a_start + int(scfg["p3a_min_dur_s"])
        p3a_hi = min(max_idx, t_p3a_start + int(scfg["p3a_max_dur_s"]))
        settle_delta = float(scfg["p3a_settle_delta_bar"])
        min_mid = float(scfg["p3a_min_mid_bar"])
        seg_p = pressure[p3a_lo : p3a_hi + 1]
        low_mid = np.flatnonzero(np.isfinite(seg_p) & (seg_p < min_mid))
        lim = int(low_mid[0]) if low_mid.size else len(seg_p)
        if lim > 0:
            sub_p = seg_p[:lim]
            prev_idx = np.arange(p3a_lo, p3a_lo + lim) - 10
            p_prev = np.where(prev_idx >= 0, pressure[np.maximum(prev_idx, 0)], np.nan)
            ok_settle = np.isfinite(sub_p) & np.isfinite(p_prev) & (np.abs(sub_p - p_prev) <= settle_delta)
            s_hits = np.flatnonzero(ok_settle)
            if s_hits.size:
                t_p3a_end = int(p3a_lo + int(s_hits[0]))

    # Causal P3B online end: first pressure drop below p3b_online_min_pressure_bar.
    p3b_start = t_p3a_end if t_p3a_end is not None else (t_p1_end + int(scfg["p3b_online_min_offset_from_p1_s"]))
    t_p3b_end: int | None = None
    if p3b_start <= max_idx:
        min_p3b = float(scfg["p3b_online_min_pressure_bar"])
        seg = pressure[p3b_start : min(max_idx + 1, start_s + int(cfg["timing"]["cross_max_s"]) + 1)]
        low_hits = np.flatnonzero(np.isfinite(seg) & (seg < min_p3b))
        if low_hits.size:
            t_p3b_end = int(p3b_start + int(low_hits[0]) - 1)
        else:
            t_p3b_end = int(min(max_idx, start_s + int(cfg["timing"]["cross_max_s"])))

    return {
        "t_cure_on": t_cure_on,
        "t_p1_end": t_p1_end,
        "p1_dur_s": float(t_p1_end - t_cure_on),
        "p1_plateau_bar": float(p1_plateau),
        "t_p2a_end": t_p2a_end if t_p1_end + p2a_dur <= max_idx else None,
        "t_p2b_end": t_p2b_end,
        "p2b_confirmed": bool(p2b_confirmed),
        "t_p3a_start": t_p3a_start,
        "t_p3a_end": t_p3a_end,
        "t_p3b_start": p3b_start if p3b_start <= max_idx else None,
        "t_p3b_end": t_p3b_end,
    }


def _detect_causal_exhaust_anchor(
    pressure: np.ndarray,
    start_s: int,
    next_start_s: int | None,
    max_idx: int,
    cfg: Mapping[str, Any],
    *,
    require_pre510: bool = False,
    check_tail_margin: bool = True,
) -> tuple[bool, int | None, float, str]:
    """Causally detect exhaust zero-point t0 strictly using pressure <= max_idx."""
    tcfg = cfg["timing"]
    cross_min = int(tcfg["cross_min_s"])
    cross_max = int(tcfg["cross_max_s"])
    p_cut = float(tcfg["pressure_drop_bar"])
    plat_min = float(tcfg["plateau_min_bar"])
    plat_lo = int(tcfg["plateau_offset_start_s"])
    plat_hi = int(tcfg["plateau_offset_end_s"])
    tail_margin = int(tcfg["tail_margin_s"])

    search_lo = max(1, start_s + cross_min)
    search_hi = min(max_idx, start_s + cross_max)
    if next_start_s is not None:
        search_hi = min(search_hi, next_start_s - 1)
    if search_hi < search_lo:
        return False, None, float("nan"), "no_search_window"

    prev_p = pressure[search_lo - 1 : search_hi]
    curr_p = pressure[search_lo : search_hi + 1]
    cross = np.flatnonzero((prev_p >= p_cut) & (curr_p < p_cut))
    if cross.size == 0:
        return False, None, float("nan"), "no_6bar_crossing"

    mark = int(search_lo + int(cross[0]))
    if require_pre510 and mark < 510:
        return False, mark, float("nan"), "mark_before_510"
    if check_tail_margin and (mark + tail_margin >= len(pressure)):
        return False, mark, float("nan"), "tail_truncated"

    # Pre-exhaust plateau check in [mark - 30, mark - 10) strictly <= mark.
    p_plat = _safe_slice(pressure, mark + plat_lo, mark + plat_hi, max_idx)
    if p_plat.size == 0 or not np.all(np.isfinite(p_plat)) or float(np.min(p_plat)) <= plat_min:
        return False, mark, float("nan"), "plateau_below_8bar"

    p_pre_med = float(np.median(p_plat))
    return True, mark, p_pre_med, ""


def _detect_causal_b_p4b_stop(
    p_seq: np.ndarray,
    v_seq: np.ndarray | None,
    p_pre_med: float,
    valve_active_p4a: bool,
    cfg: Mapping[str, Any],
) -> tuple[int, str, bool]:
    """Causally determine first B/P4B unload stop offset tau_stop in [10, 31]."""
    scfg = cfg["stages"]
    min_tau = int(scfg["bump_min_tau_s"])
    low_p_abs = float(scfg["bump_low_pressure_bar"])
    low_p_ratio = float(scfg["bump_low_pressure_ratio"])
    rebound_delta = float(scfg["bump_rebound_delta_bar"])
    confirm_s = int(scfg["bump_rebound_confirm_s"])
    valve_lift = float(scfg["valve_lift_pct"])

    low_thresh = max(low_p_abs, low_p_ratio * p_pre_med) if math.isfinite(p_pre_med) else low_p_abs
    min_p_seen = float("inf")
    rebound_consec = 0
    n_seq = len(p_seq)

    for u in range(n_seq):
        pu = p_seq[u]
        if math.isfinite(pu) and pu < min_p_seen:
            min_p_seen = float(pu)
        if u < min_tau:
            continue
        if min_p_seen <= low_thresh:
            # Active-machine valve lift check (never forced when valve_active_p4a is False).
            if valve_active_p4a and v_seq is not None and u < len(v_seq):
                vu = v_seq[u]
                if math.isfinite(vu) and vu >= valve_lift:
                    return int(u), "valve_lift", False
            # Pressure rebound check (strictly causal confirmation at u, no retroactive cut).
            if math.isfinite(pu) and pu >= min_p_seen + rebound_delta:
                rebound_consec += 1
                if rebound_consec >= confirm_s:
                    return int(u), "pressure_rebound", False
            else:
                rebound_consec = 0
    return int(n_seq), "cap_30s", True


def fit_stage_reference(
    telemetry: MachineTelemetry,
    fit_mask: np.ndarray,
    cfg: Mapping[str, Any],
) -> FitStageReference:
    """Fit all normal reference curves and sensor-activity gates strictly on fit_mask rows."""
    fit_indices = np.flatnonzero(fit_mask)
    if fit_indices.size == 0:
        raise ValueError(f"Empty fit_mask for {telemetry.machine}")

    scfg = cfg["stages"]
    tcfg = cfg["timing"]
    max_tau = int(tcfg["p4a_max_tau_s"])
    p2a_dur = int(scfg["p2a_duration_s"])
    p2b_max = int(scfg["p2b_max_dur_s"])
    n_p3a_bins = int(scfg["p3a_pressure_bins"])
    n_prog_bins = int(scfg["p4a_pprog_bins"])
    min_bin = int(scfg["p4a_min_bin_samples"])
    require_pre510 = telemetry.machine in ("CU109", "CU119")

    # Estimate fit-only nominal high pressure P_high_ref.
    high_samples: list[float] = []
    for i in fit_indices:
        s = int(telemetry.starts[i])
        lo = max(0, s + 60)
        hi = min(len(telemetry.pressure), s + 350)
        if hi > lo:
            seg = telemetry.pressure[lo:hi]
            fin = seg[np.isfinite(seg)]
            if fin.size:
                high_samples.append(float(np.percentile(fin, 90.0)))
    p_high_ref = float(np.median(high_samples)) if high_samples else 16.0

    # Collect fit-only stage curves and statistics.
    p1_durs: list[float] = []
    p2a_rows: list[np.ndarray] = []
    p2b_rows: list[np.ndarray] = []
    p3a_p_list: list[np.ndarray] = []
    p3a_t_list: list[np.ndarray] = []
    p3b_p_meds: list[float] = []
    p3b_v_vals: list[float] = []
    p4a_delta_rows: list[np.ndarray] = []
    p4a_prog_vals: list[np.ndarray] = []
    p4a_prog_deltas: list[np.ndarray] = []
    p4a_press_resids: list[float] = []
    p4a_r15_vals: list[float] = []
    p4a_v_vals: list[np.ndarray] = []
    p4a_v_deltas: list[np.ndarray] = []
    p4a_v_taus: list[np.ndarray] = []
    bump_taus: list[int] = []

    p_res_lo = int(scfg["p4a_press_resid_start_s"])
    p_res_hi = int(scfg["p4a_press_resid_end_s"])
    ref_lo = int(tcfg["ref_window_start_s"])
    ref_hi = int(tcfg["ref_window_end_s"])
    fb_lo = int(tcfg["ref_fallback_start_s"])
    fb_hi = int(tcfg["ref_fallback_end_s"])

    for i in fit_indices:
        s = int(telemetry.starts[i])
        s_next = int(telemetry.starts[i + 1]) if i + 1 < len(telemetry.starts) else None
        max_idx = min(len(telemetry.pressure) - 1, (s_next - 1) if s_next is not None else len(telemetry.pressure) - 1)

        st = _detect_causal_p1_and_pre_stages(telemetry.pressure, s, max_idx, p_high_ref, cfg)
        if math.isfinite(st["p1_dur_s"]):
            p1_durs.append(float(st["p1_dur_s"]))
        if st["t_p1_end"] is not None:
            t1 = int(st["t_p1_end"])
            p2a_seg = _safe_slice(telemetry.temp, t1, t1 + p2a_dur + 1, max_idx)
            p2a_rows.append(p2a_seg)
            p2b_start = t1 + p2a_dur
            p2b_end = st["t_p2b_end"]
            if p2b_end is not None and p2b_end >= p2b_start:
                row = np.full(p2b_max + 1, np.nan, dtype=np.float64)
                span = min(p2b_max + 1, p2b_end - p2b_start + 1)
                row[:span] = _safe_slice(telemetry.temp, p2b_start, p2b_start + span, max_idx)
                p2b_rows.append(row)
        if st["t_p3a_start"] is not None and st["t_p3a_end"] is not None and st["t_p3a_end"] > st["t_p3a_start"]:
            a, b = int(st["t_p3a_start"]), int(st["t_p3a_end"])
            pp = telemetry.pressure[a : b + 1]
            tt = telemetry.temp[a : b + 1]
            ok = np.isfinite(pp) & np.isfinite(tt)
            if np.any(ok):
                p3a_p_list.append(pp[ok])
                p3a_t_list.append(tt[ok])

        valid_anchor, mark, p_pre_med, _ = _detect_causal_exhaust_anchor(
            telemetry.pressure,
            s,
            s_next,
            len(telemetry.pressure) - 1,
            cfg,
            require_pre510=require_pre510,
        )
        if not valid_anchor or mark is None:
            continue

        # P3B hold pressure & valve stats from fit normal cycles.
        p3b_p = _finite_median(_safe_slice(telemetry.pressure, mark - 70, mark - 10, mark))
        if math.isfinite(p3b_p):
            p3b_p_meds.append(p3b_p)
        if telemetry.valve is not None:
            v3b = _safe_slice(telemetry.valve, mark - 60, mark, mark)
            fin_v = v3b[np.isfinite(v3b)]
            if fin_v.size:
                p3b_v_vals.append(float(np.mean(fin_v)))

        # P4A temperature baseline and trajectories.
        ref = _finite_median(_safe_slice(telemetry.temp, mark + ref_lo, mark + ref_hi, mark))
        if not math.isfinite(ref):
            ref = _finite_median(_safe_slice(telemetry.temp, mark + fb_lo, mark + fb_hi, mark))

        p_res = _finite_median(_safe_slice(telemetry.pressure, mark + p_res_lo, mark + p_res_hi, len(telemetry.pressure) - 1))
        if math.isfinite(p_res):
            p4a_press_resids.append(p_res)

        p_seq = _safe_slice(telemetry.pressure, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
        v_seq = (
            _safe_slice(telemetry.valve, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
            if telemetry.valve is not None
            else None
        )
        t_seq = _safe_slice(telemetry.temp, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)

        if math.isfinite(ref):
            delta = t_seq - ref
            p4a_delta_rows.append(delta)
            r15 = _finite_max(delta[:16])
            if math.isfinite(r15):
                p4a_r15_vals.append(r15)
            if math.isfinite(p_pre_med) and p_pre_med > 1.0:
                phi = np.clip((p_pre_med - p_seq) / p_pre_med, 0.0, 1.0)
                ok = np.isfinite(phi) & np.isfinite(delta)
                if np.any(ok):
                    p4a_prog_vals.append(phi[ok])
                    p4a_prog_deltas.append(delta[ok])
            if v_seq is not None:
                ok_v = np.isfinite(v_seq) & np.isfinite(delta)
                if np.any(ok_v):
                    p4a_v_vals.append(v_seq[ok_v])
                    p4a_v_deltas.append(delta[ok_v])
                    p4a_v_taus.append(np.flatnonzero(ok_v).astype(np.int64))

        # Check raw pressure-rebound timing in fit fold for conservative cap.
        tau_stop_p, reason_p, _ = _detect_causal_b_p4b_stop(p_seq, None, p_pre_med, False, cfg)
        if reason_p != "cap_30s":
            bump_taus.append(int(tau_stop_p))

    def _col_median(rows: list[np.ndarray], length: int, fallback: float) -> np.ndarray:
        if not rows:
            return np.full(length, fallback, dtype=np.float64)
        mat = np.vstack(rows)
        out = np.full(length, np.nan, dtype=np.float64)
        for j in range(length):
            fin = mat[:, j]
            fin = fin[np.isfinite(fin)]
            if fin.size >= min(min_bin, max(1, len(rows) // 4)):
                out[j] = float(np.median(fin))
        valid_ix = np.flatnonzero(np.isfinite(out))
        if valid_ix.size == 0:
            out[:] = fallback
        elif valid_ix.size < length:
            grid = np.arange(length, dtype=np.float64)
            out = np.interp(grid, valid_ix.astype(np.float64), out[valid_ix])
        return out

    p1_q01 = float(np.quantile(p1_durs, 0.01)) if len(p1_durs) >= 5 else 0.0
    p1_q99 = float(np.quantile(p1_durs, 0.99)) if len(p1_durs) >= 5 else float(scfg["p1_max_dur_s"])
    p2a_med = _col_median(p2a_rows, p2a_dur + 1, float("nan"))
    p2b_med = _col_median(p2b_rows, p2b_max + 1, float("nan"))

    # Fit-only P2B residual q95 for persistence counting.
    p2b_resids: list[float] = []
    if p2b_rows and np.any(np.isfinite(p2b_med)):
        mat_p2b = np.vstack(p2b_rows) - p2b_med[None, :]
        fin = mat_p2b[np.isfinite(mat_p2b)]
        if fin.size >= 10:
            p2b_resids.append(float(np.quantile(fin, float(scfg["p2b_persist_quantile"]))))
    p2b_resid_q95 = p2b_resids[0] if p2b_resids else 2.0

    # Fit-only P3A pressure-binned normal temperature curve.
    p3a_edges = np.linspace(float(scfg["p3a_min_mid_bar"]), max(p_high_ref, 12.0), n_p3a_bins + 1)
    p3a_med = np.full(n_p3a_bins, np.nan, dtype=np.float64)
    if p3a_p_list:
        all_p = np.concatenate(p3a_p_list)
        all_t = np.concatenate(p3a_t_list)
        b_ix = np.clip(np.digitize(all_p, p3a_edges) - 1, 0, n_p3a_bins - 1)
        for b in range(n_p3a_bins):
            vals = all_t[b_ix == b]
            if vals.size >= 3:
                p3a_med[b] = float(np.median(vals))
        ok_b = np.flatnonzero(np.isfinite(p3a_med))
        if 0 < ok_b.size < n_p3a_bins:
            p3a_med = np.interp(np.arange(n_p3a_bins, dtype=np.float64), ok_b.astype(np.float64), p3a_med[ok_b])

    # Fit-only P4A time-aligned and pressure-progress-aligned delta trajectories.
    p4a_delta_time_med = _col_median(p4a_delta_rows, max_tau + 1, 0.0)
    pprog_edges = np.linspace(0.0, 1.0, n_prog_bins + 1)
    p4a_delta_pprog_med = np.full(n_prog_bins, np.nan, dtype=np.float64)
    if p4a_prog_vals:
        all_phi = np.concatenate(p4a_prog_vals)
        all_del = np.concatenate(p4a_prog_deltas)
        b_ix = np.clip(np.digitize(all_phi, pprog_edges) - 1, 0, n_prog_bins - 1)
        for b in range(n_prog_bins):
            vals = all_del[b_ix == b]
            if vals.size >= min(min_bin, max(3, len(all_del) // 50)):
                p4a_delta_pprog_med[b] = float(np.median(vals))
        ok_b = np.flatnonzero(np.isfinite(p4a_delta_pprog_med))
        if ok_b.size == 0:
            p4a_delta_pprog_med[:] = 0.0
        elif ok_b.size < n_prog_bins:
            p4a_delta_pprog_med = np.interp(
                np.arange(n_prog_bins, dtype=np.float64),
                ok_b.astype(np.float64),
                p4a_delta_pprog_med[ok_b],
            )
    else:
        p4a_delta_pprog_med[:] = 0.0

    # Fit-only valve activity gate and P4A valve compensation slope.
    min_v_std = float(scfg["valve_active_min_std"])
    min_v_p99 = float(scfg["valve_active_min_p99"])
    valve_active_p3b = False
    p3b_v_med = float("nan")
    if len(p3b_v_vals) >= 10:
        arr_v3 = np.asarray(p3b_v_vals, dtype=np.float64)
        p3b_v_med = float(np.median(arr_v3))
        if float(np.std(arr_v3)) >= min_v_std and float(np.percentile(arr_v3, 99.0)) >= min_v_p99:
            valve_active_p3b = True

    valve_active_p4a = False
    valve_p4a_base = 0.0
    valve_p4a_beta = 0.0
    if p4a_v_vals:
        all_v = np.concatenate(p4a_v_vals)
        all_d = np.concatenate(p4a_v_deltas)
        all_tau = np.concatenate(p4a_v_taus)
        if all_v.size >= 20:
            v_std = float(np.std(all_v))
            v_p99 = float(np.percentile(all_v, 99.0))
            if v_std >= min_v_std and v_p99 >= min_v_p99:
                valve_active_p4a = True
                valve_p4a_base = float(np.median(all_v))
                # Fit non-negative linear compensation of trajectory residual vs valve excess.
                excess_v = np.maximum(0.0, all_v - valve_p4a_base)
                resid_d = all_d - p4a_delta_time_med[all_tau]
                denom = float(np.sum(excess_v * excess_v))
                if denom > 1e-6:
                    beta = float(np.sum(excess_v * resid_d) / denom)
                    valve_p4a_beta = max(0.0, beta)

    p3b_p_med = float(np.median(p3b_p_meds)) if p3b_p_meds else float("nan")
    p4a_press_resid_med = float(np.median(p4a_press_resids)) if p4a_press_resids else float("nan")
    theta_t_onset = float(scfg["p4a_tp_onset_min_c"])
    if len(p4a_r15_vals) >= 10:
        q_r15 = float(np.quantile(p4a_r15_vals, float(scfg["p4a_tp_onset_fit_quantile"])))
        theta_t_onset = max(theta_t_onset, q_r15 + 1.0)
    cap_s = int(np.percentile(bump_taus, 5.0)) if len(bump_taus) >= 20 else max_tau
    cap_s = max(15, min(max_tau, cap_s))

    return FitStageReference(
        machine=telemetry.machine,
        fit_n=int(fit_indices.size),
        p_high_ref=float(p_high_ref),
        p1_dur_q01=p1_q01,
        p1_dur_q99=p1_q99,
        p2a_temp_med=p2a_med,
        p2b_temp_med=p2b_med,
        p2b_resid_q95=float(p2b_resid_q95),
        p3a_p_edges=p3a_edges,
        p3a_temp_by_p_med=p3a_med,
        p3b_pressure_med=p3b_p_med,
        p3b_valve_med=p3b_v_med,
        p4a_delta_time_med=p4a_delta_time_med,
        p4a_delta_pprog_med=p4a_delta_pprog_med,
        p4a_pprog_edges=pprog_edges,
        p4a_press_resid_med=p4a_press_resid_med,
        p4a_theta_t_onset=float(theta_t_onset),
        valve_active_p3b=bool(valve_active_p3b),
        valve_active_p4a=bool(valve_active_p4a),
        valve_p4a_base_pct=float(valve_p4a_base),
        valve_p4a_beta_c_per_pct=float(valve_p4a_beta),
        p4a_conservative_cap_s=int(cap_s),
    )


def _lookup_bin_curve(vals: np.ndarray, edges: np.ndarray, curve: np.ndarray) -> np.ndarray:
    n_bins = len(curve)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(vals)
    if not np.any(ok):
        return out
    ix = np.clip(np.digitize(vals[ok], edges) - 1, 0, n_bins - 1)
    out[ok] = curve[ix]
    return out


def extract_cycle_causal_features(
    telemetry: MachineTelemetry,
    cycle_pos: int,
    fit_ref: FitStageReference,
    cfg: Mapping[str, Any],
    *,
    t_cutoff: int | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Extract strictly causal stage features for one cycle using only data <= t_cutoff.

    When ``t_cutoff`` is provided, all samples with index > ``t_cutoff`` are unreachable,
    enforcing prefix-invariance for causality testing and online replay verification.
    """
    scfg = cfg["stages"]
    tcfg = cfg["timing"]
    max_tau = int(tcfg["p4a_max_tau_s"])
    p2a_dur = int(scfg["p2a_duration_s"])
    p2a_skip = int(scfg["p2a_skip_initial_peak_s"])
    p2b_max = int(scfg["p2b_max_dur_s"])

    start_s = int(telemetry.starts[cycle_pos])
    prev_start_s = int(telemetry.starts[cycle_pos - 1]) if cycle_pos > 0 else None
    next_start_s = int(telemetry.starts[cycle_pos + 1]) if cycle_pos + 1 < len(telemetry.starts) else None
    hard_end = len(telemetry.pressure) - 1
    if t_cutoff is not None:
        hard_end = min(hard_end, int(t_cutoff))
    cycle_end = hard_end if next_start_s is None else min(hard_end, next_start_s - 1)

    rec: dict[str, Any] = {
        "machine": telemetry.machine,
        "cycle_idx": int(telemetry.cycle_idx[cycle_pos]),
        "start_sec": start_s,
        "day": int(telemetry.days[cycle_pos]),
        "date": str(telemetry.dates[cycle_pos]),
        "y": int(telemetry.y[cycle_pos]),
    }
    for fname in STAGE_FEATURE_SPECS:
        rec[fname] = float("nan")

    # P0 context (known at start_s).
    p0_win = int(scfg["p0_init_window_s"])
    rec["p0_init_temp_c"] = _finite_median(_safe_slice(telemetry.temp, start_s - p0_win, start_s + 1, hard_end))
    gap_prev = float(start_s - prev_start_s) if prev_start_s is not None else float("nan")
    rec["p0_gap_since_prev_s"] = gap_prev
    rec["p0_restart_flag"] = float(
        1.0 if (math.isfinite(gap_prev) and gap_prev > float(scfg["p0_restart_start_gap_s"])) else 0.0
    )

    # Causal pre-exhaust stages P1, P2A, P2B, P3A, P3B_online (never look at t0!).
    st = _detect_causal_p1_and_pre_stages(telemetry.pressure, start_s, cycle_end, fit_ref.p_high_ref, cfg)
    rec["p1_pressurize_dur_s"] = st["p1_dur_s"]
    rec["p1_plateau_pressure_bar"] = st["p1_plateau_bar"]
    rec["p1_abnormal_dur_flag"] = float(
        1.0
        if (
            math.isfinite(st["p1_dur_s"])
            and (st["p1_dur_s"] < fit_ref.p1_dur_q01 or st["p1_dur_s"] > fit_ref.p1_dur_q99)
        )
        else 0.0
    )
    rec["t_p2a_end_s"] = float(st["t_p2a_end"]) if st["t_p2a_end"] is not None else float("nan")
    rec["t_p2b_end_s"] = float(st["t_p2b_end"]) if st["t_p2b_end"] is not None else float("nan")
    rec["t_p3b_online_end_s"] = float(st["t_p3b_end"]) if st["t_p3b_end"] is not None else float("nan")
    rec["p2b_confirm_abs_s"] = float("nan")
    rec["p3b_online_peak_abs_s"] = float("nan")

    if st["t_p1_end"] is not None:
        t1 = int(st["t_p1_end"])
        # P2A: causal cooling phase [t1, t1 + p2a_dur], finalized only once t1 + p2a_dur <= cycle_end.
        if st["t_p2a_end"] is not None:
            p2a_hi = int(st["t_p2a_end"])
            p2a_t = _safe_slice(telemetry.temp, t1, p2a_hi + 1, cycle_end)
            p2a_f = _safe_slice_bool(telemetry.temp_is_fresh, t1, p2a_hi + 1, cycle_end)
            p2a_ref = fit_ref.p2a_temp_med[: len(p2a_t)]
            if len(p2a_t) > p2a_skip:
                rec["p2a_temp_dev_med_c"] = _finite_median(p2a_t[p2a_skip:] - p2a_ref[p2a_skip:])
            # Causal rebound from running minimum over distinct fresh observations.
            fresh_vals = p2a_t[p2a_f & np.isfinite(p2a_t)]
            if fresh_vals.size >= 2:
                run_min = np.minimum.accumulate(fresh_vals)
                rec["p2a_rebound_from_min_c"] = float(np.max(fresh_vals - run_min))

        # P2B: causal high-pressure steady [t1 + p2a_dur, t_p2b_end], finalized when P2B ends.
        p2b_start = t1 + p2a_dur
        p2b_end = st["t_p2b_end"]
        if st.get("p2b_confirmed", False) and p2b_end is not None and p2b_end >= p2b_start:
            span = min(p2b_max + 1, p2b_end - p2b_start + 1)
            p2b_t = _safe_slice(telemetry.temp, p2b_start, p2b_start + span, cycle_end)
            p2b_f = _safe_slice_bool(telemetry.temp_is_fresh, p2b_start, p2b_start + span, cycle_end)
            p2b_res = p2b_t - fit_ref.p2b_temp_med[:span]
            rec["p2b_temp_resid_med_c"] = _finite_median(p2b_res)
            rec["p2b_temp_resid_max_c"] = _finite_max(p2b_res)
            fresh_ok = p2b_f & np.isfinite(p2b_res)
            if np.any(fresh_ok):
                rec["p2b_persist_high_s"] = float(np.sum(p2b_res[fresh_ok] > fit_ref.p2b_resid_q95))
            rec["p2b_confirm_abs_s"] = float(p2b_start + span - 1)

        # P3A: causal ramp-down temperature-vs-pressure deviation.
        if st["t_p3a_start"] is not None and st["t_p3a_end"] is not None and st["t_p3a_end"] > st["t_p3a_start"]:
            a, b = int(st["t_p3a_start"]), int(st["t_p3a_end"])
            p3a_p = _safe_slice(telemetry.pressure, a, b + 1, cycle_end)
            p3a_t = _safe_slice(telemetry.temp, a, b + 1, cycle_end)
            p3a_ref_t = _lookup_bin_curve(p3a_p, fit_ref.p3a_p_edges, fit_ref.p3a_temp_by_p_med)
            rec["p3a_temp_dev_at_p_c"] = _finite_median(p3a_t - p3a_ref_t)
            if math.isfinite(p3a_p[0]) and math.isfinite(p3a_p[-1]):
                rec["p3a_press_drop_rate_bar_per_s"] = float((p3a_p[0] - p3a_p[-1]) / max(1, b - a))

        # P3B online causal pre-exhaust slope & hold stats (strictly P >= 8 bar, before t0).
        p3b_s = st.get("t_p3b_start")
        p3b_e = st.get("t_p3b_end")
        if p3b_s is not None and p3b_e is not None and p3b_e >= p3b_s:
            step = int(scfg["p3b_online_step_s"])
            rec_w = int(scfg["p3b_online_recent_window_s"])
            b_lo = int(scfg["p3b_online_base_start_s"])
            b_hi = int(scfg["p3b_online_base_end_s"])
            best_slope = float("nan")
            best_t = float("nan")
            min_tc = t1 + int(scfg["p3b_online_min_offset_from_p1_s"])
            checkpoints = [tc for tc in range(int(p3b_s), int(p3b_e) + 1, step) if tc >= min_tc]
            if int(p3b_e) >= min_tc and (not checkpoints or checkpoints[-1] != int(p3b_e)):
                checkpoints.append(int(p3b_e))
            if checkpoints:
                tc_arr = np.asarray(checkpoints, dtype=np.int64)
                rec_offsets = np.arange(-rec_w, 0, dtype=np.int64)
                base_offsets = np.arange(b_lo, b_hi, dtype=np.int64)
                rec_idx = tc_arr[:, None] + rec_offsets[None, :]
                base_idx = tc_arr[:, None] + base_offsets[None, :]
                rec_ok = (rec_idx >= 0) & (rec_idx <= cycle_end)
                base_ok = (base_idx >= 0) & (base_idx <= cycle_end)
                rec_vals = np.where(rec_ok, telemetry.temp[np.clip(rec_idx, 0, len(telemetry.temp) - 1)], np.nan)
                base_vals = np.where(base_ok, telemetry.temp[np.clip(base_idx, 0, len(telemetry.temp) - 1)], np.nan)
                if np.all(np.isfinite(rec_vals)) and np.all(np.isfinite(base_vals)):
                    slopes = np.median(rec_vals, axis=1) - np.median(base_vals, axis=1)
                else:
                    slopes = np.full(len(tc_arr), np.nan, dtype=np.float64)
                    for k_c in range(len(tc_arr)):
                        mr = _finite_median(rec_vals[k_c])
                        mb = _finite_median(base_vals[k_c])
                        if math.isfinite(mr) and math.isfinite(mb):
                            slopes[k_c] = mr - mb
                fin_sl = np.flatnonzero(np.isfinite(slopes))
                if fin_sl.size:
                    best_ix = int(fin_sl[int(np.argmax(slopes[fin_sl]))])
                    best_slope = float(slopes[best_ix])
                    best_t = float(tc_arr[best_ix])
            rec["p3b_online_slope_c"] = best_slope
            rec["p3b_online_peak_abs_s"] = best_t

            hold_w = int(scfg["p3b_hold_window_s"])
            p_hold = _finite_median(_safe_slice(telemetry.pressure, p3b_e - hold_w, p3b_e + 1, cycle_end))
            if math.isfinite(p_hold) and math.isfinite(fit_ref.p3b_pressure_med):
                rec["p3b_online_press_dev_bar"] = float(abs(p_hold - fit_ref.p3b_pressure_med))
            if fit_ref.valve_active_p3b and telemetry.valve is not None and math.isfinite(fit_ref.p3b_valve_med):
                v_hold = _finite_mean(_safe_slice(telemetry.valve, p3b_e - hold_w, p3b_e + 1, cycle_end))
                if math.isfinite(v_hold):
                    rec["p3b_online_valve_comp_pct"] = float(abs(v_hold - fit_ref.p3b_valve_med))

    # Exhaust anchor t0 detection (strictly causal up to hard_end).
    require_pre510 = telemetry.machine in ("CU109", "CU119")
    valid_anchor, mark, p_pre_med, anchor_reason = _detect_causal_exhaust_anchor(
        telemetry.pressure,
        start_s,
        next_start_s,
        hard_end,
        cfg,
        require_pre510=require_pre510,
        check_tail_margin=(t_cutoff is None),
    )
    rec["anchor_valid"] = bool(valid_anchor)
    rec["anchor_sec"] = float(mark) if mark is not None else float("nan")
    rec["anchor_rel_start_s"] = float(mark - start_s) if mark is not None else float("nan")
    rec["anchor_reason"] = anchor_reason
    rec["p4a_p_pre_bar"] = float(p_pre_med)
    rec["p4a_tau_stop_s"] = float("nan")
    rec["p4a_stop_reason"] = "no_anchor"
    rec["p4a_boundary_uncertain"] = True
    rec["p4a_first_temp_tau_s"] = float("nan")
    rec["p4a_fresh_n_20"] = 0
    rec["p4a_fresh_n_30"] = 0
    rec["p4a_export_n_20"] = 0
    rec["p4a_export_n_30"] = 0
    rec["p4a_local_peak_confirm_tau_s"] = float("nan")
    rec["p4a_tp_onset_tau_s"] = float("nan")
    rec["p4a_tp_p_low_tau_s"] = float("nan")
    rec["p4a_tp_confirm_tau_s"] = float("nan")
    rec["p4a_valve_max_30_pct"] = float("nan")

    nan_trace = np.full(max_tau + 1, np.nan, dtype=np.float64)
    traces = {
        "temp_rise": nan_trace.copy(),
        "traj_dev": nan_trace.copy(),
        "pprog_dev": nan_trace.copy(),
        "press_weighted": nan_trace.copy(),
        "valve_comp": nan_trace.copy(),
        "pressure": nan_trace.copy(),
        "valve": nan_trace.copy(),
    }

    if not valid_anchor or mark is None:
        return rec, traces

    # At-t0 pre-exhaust reference (retrospective to t0, decision time = t0).
    ref_lo = int(tcfg["ref_window_start_s"])
    ref_hi = int(tcfg["ref_window_end_s"])
    fb_lo = int(tcfg["ref_fallback_start_s"])
    fb_hi = int(tcfg["ref_fallback_end_s"])
    ref = _finite_median(_safe_slice(telemetry.temp, mark + ref_lo, mark + ref_hi, hard_end))
    if not math.isfinite(ref):
        ref = _finite_median(_safe_slice(telemetry.temp, mark + fb_lo, mark + fb_hi, hard_end))
    rec["p3b_pre_temp_at_t0_c"] = float(ref)

    pre_base = _finite_median(_safe_slice(telemetry.temp, mark - 120, mark - 90, hard_end))
    if math.isfinite(ref) and math.isfinite(pre_base):
        rec["p3b_pre_slope_at_t0_c"] = float(ref - pre_base)

    # P4A 0..30 second window strictly bounded by hard_end (so t_cutoff truncates future!).
    p_seq = _safe_slice(telemetry.pressure, mark, mark + max_tau + 1, hard_end)
    t_seq = _safe_slice(telemetry.temp, mark, mark + max_tau + 1, hard_end)
    f_seq = _safe_slice_bool(telemetry.temp_is_fresh, mark, mark + max_tau + 1, hard_end)
    v_seq = (
        _safe_slice(telemetry.valve, mark, mark + max_tau + 1, hard_end)
        if telemetry.valve is not None
        else None
    )
    traces["pressure"] = p_seq
    if v_seq is not None:
        traces["valve"] = v_seq
        rec["p4a_valve_max_30_pct"] = _finite_max(v_seq)

    # Exhaust pressure residual [8, 18) available strictly once mark + 17 <= hard_end.
    p_res_lo = int(scfg["p4a_press_resid_start_s"])
    p_res_hi = int(scfg["p4a_press_resid_end_s"])
    if mark + p_res_hi - 1 <= hard_end:
        p_res = _finite_median(p_seq[p_res_lo:p_res_hi])
        if math.isfinite(p_res) and math.isfinite(fit_ref.p4a_press_resid_med):
            rec["p4a_press_resid_dev_bar"] = float(abs(p_res - fit_ref.p4a_press_resid_med))

    # Causal B/P4B unload boundary gating.
    tau_stop, stop_reason, uncertain = _detect_causal_b_p4b_stop(
        p_seq,
        v_seq,
        p_pre_med,
        fit_ref.valve_active_p4a,
        cfg,
    )
    rec["p4a_tau_stop_s"] = float(tau_stop)
    rec["p4a_stop_reason"] = stop_reason
    rec["p4a_boundary_uncertain"] = bool(uncertain)

    fin_t_ix = np.flatnonzero(np.isfinite(t_seq))
    if fin_t_ix.size:
        rec["p4a_first_temp_tau_s"] = float(fin_t_ix[0])
    rec["p4a_export_n_20"] = int(np.sum(np.isfinite(t_seq[:21])))
    rec["p4a_export_n_30"] = int(np.sum(np.isfinite(t_seq)))
    rec["p4a_fresh_n_20"] = int(np.sum(f_seq[:21] & np.isfinite(t_seq[:21])))
    rec["p4a_fresh_n_30"] = int(np.sum(f_seq & np.isfinite(t_seq)))

    if not math.isfinite(ref):
        return rec, traces

    delta_seq = t_seq - ref
    traj_dev_seq = delta_seq - fit_ref.p4a_delta_time_med
    traces["temp_rise"] = delta_seq
    traces["traj_dev"] = traj_dev_seq

    rec["p4a_r10_max_c"] = _finite_max(delta_seq[:11])
    rec["p4a_r20_max_c"] = _finite_max(delta_seq[:21])
    if mark + 20 <= hard_end:
        rec["p4a_r20_mean_c"] = _finite_mean(delta_seq[:21])
    rec["p4a_r20_traj_dev_max_c"] = _finite_max(traj_dev_seq[:21])
    rec["p4a_r30_max_c"] = _finite_max(delta_seq)
    if mark + max_tau <= hard_end:
        rec["p4a_r30_mean_c"] = _finite_mean(delta_seq)
    rec["p4a_r30_traj_dev_max_c"] = _finite_max(traj_dev_seq)

    stop_end = max(0, min(max_tau + 1, int(tau_stop)))
    if stop_end > 0:
        rec["p4a_r30_gated_max_c"] = _finite_max(delta_seq[:stop_end])
        rec["p4a_r30_gated_traj_dev_max_c"] = _finite_max(traj_dev_seq[:stop_end])
        if stop_end > 21:
            rec["p4a_late_traj_dev_max_c"] = _finite_max(traj_dev_seq[21:stop_end])
            if rec["p4a_export_n_20"] == 0:
                rec["p4a_late_cov_only_traj_c"] = _finite_max(traj_dev_seq[21:stop_end])

    # Pressure-progress alignment (strictly causal phi(u) at each second u).
    if math.isfinite(p_pre_med) and p_pre_med > 1.0:
        phi_seq = np.clip((p_pre_med - p_seq) / p_pre_med, 0.0, 1.0)
        mu_phi = _lookup_bin_curve(phi_seq, fit_ref.p4a_pprog_edges, fit_ref.p4a_delta_pprog_med)
        pprog_dev_seq = delta_seq - mu_phi
        traces["pprog_dev"] = pprog_dev_seq
        rec["p4a_pprog_dev_max_20_c"] = _finite_max(pprog_dev_seq[:21])
        rec["p4a_pprog_dev_max_30_c"] = _finite_max(pprog_dev_seq)
        if stop_end > 0:
            rec["p4a_pprog_dev_max_gated_c"] = _finite_max(pprog_dev_seq[:stop_end])

        # Continuous pressure-weighted positive residual before B/P4B stop.
        p_ratio = np.clip(p_seq / p_pre_med, 0.0, 1.5)
        w_floor = float(scfg["p4a_press_weight_floor"])
        pw_seq = np.where(
            np.isfinite(traj_dev_seq) & np.isfinite(p_ratio),
            np.maximum(0.0, traj_dev_seq) * (w_floor + p_ratio),
            np.nan,
        )
        traces["press_weighted"] = pw_seq
        if stop_end > 0:
            rec["p4a_press_weighted_rise_30_c"] = _finite_max(pw_seq[:stop_end])

        # Temp-pressure onset timing offset (strictly causal confirmation!).
        low_p_cut = float(scfg["p4a_tp_low_pressure_ratio"]) * p_pre_med
        t_onset_hits = np.flatnonzero(np.isfinite(delta_seq) & (delta_seq >= fit_ref.p4a_theta_t_onset))
        p_low_hits = np.flatnonzero(np.isfinite(p_seq) & (p_seq <= low_p_cut))
        if t_onset_hits.size:
            tau_t = int(t_onset_hits[0])
            rec["p4a_tp_onset_tau_s"] = float(tau_t)
            if math.isfinite(p_seq[tau_t]):
                rec["p4a_press_at_t_onset_ratio"] = float(p_seq[tau_t] / p_pre_med)
        if p_low_hits.size:
            rec["p4a_tp_p_low_tau_s"] = float(int(p_low_hits[0]))
        if t_onset_hits.size and p_low_hits.size:
            tau_t = int(t_onset_hits[0])
            tau_p = int(p_low_hits[0])
            rec["p4a_tp_lead_s"] = float(tau_p - tau_t)
            rec["p4a_tp_confirm_tau_s"] = float(max(tau_p, tau_t))

    # Valve compensation residual ONLY when valve is active in fit fold.
    if fit_ref.valve_active_p4a and v_seq is not None:
        v_excess = np.where(np.isfinite(v_seq), np.maximum(0.0, v_seq - fit_ref.valve_p4a_base_pct), np.nan)
        v_comp_seq = traj_dev_seq - fit_ref.valve_p4a_beta_c_per_pct * v_excess
        traces["valve_comp"] = v_comp_seq
        rec["p4a_valve_comp_resid_30_c"] = _finite_max(v_comp_seq)

    # Causal local peak confirmation: must wait for drop >= local_peak_drop_c after peak!
    drop_c = float(scfg["p4a_local_peak_drop_c"])
    run_peak = float("-inf")
    confirmed_peak = float("nan")
    confirm_tau = float("nan")
    for u in range(len(delta_seq)):
        du = delta_seq[u]
        if not math.isfinite(du):
            continue
        if du > run_peak:
            run_peak = float(du)
        elif run_peak > float("-inf") and (run_peak - float(du)) >= drop_c:
            if not math.isfinite(confirmed_peak) or run_peak > confirmed_peak:
                confirmed_peak = float(run_peak)
                if not math.isfinite(confirm_tau):
                    confirm_tau = float(u)
    rec["p4a_local_peak_rise_c"] = confirmed_peak
    rec["p4a_local_peak_confirm_tau_s"] = confirm_tau

    return rec, traces


def extract_machine_features(
    telemetry: MachineTelemetry,
    fit_ref: FitStageReference,
    cfg: Mapping[str, Any],
) -> ExtractedStageData:
    """Extract causal stage features and 31s P4A traces for EVERY input cycle."""
    n = len(telemetry.starts)
    max_tau = int(cfg["timing"]["p4a_max_tau_s"])
    rows: list[dict[str, Any]] = []
    trace_keys = ("temp_rise", "traj_dev", "pprog_dev", "press_weighted", "valve_comp", "pressure", "valve")
    trace_mats = {k: np.full((n, max_tau + 1), np.nan, dtype=np.float64) for k in trace_keys}

    for i in range(n):
        rec, tr = extract_cycle_causal_features(telemetry, i, fit_ref, cfg, t_cutoff=None)
        rows.append(rec)
        for k in trace_keys:
            trace_mats[k][i, :] = tr[k]

    frame = pd.DataFrame(rows)
    return ExtractedStageData(
        machine=telemetry.machine,
        frame=frame,
        p4a_traces=trace_mats,
        fit_ref=fit_ref,
    )


def build_feature_registry(
    extracted: ExtractedStageData,
    telemetry: MachineTelemetry,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Build per-machine stage feature availability, missingness, and refresh-rate registry."""
    df = extracted.frame
    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    fit_df = df[(df["day"] < fit_end) & (df["y"] == 0)]
    eval_df = df[df["day"] >= eval_start]
    fit_ref = extracted.fit_ref

    rows: list[dict[str, Any]] = []
    for fname, spec in STAGE_FEATURE_SPECS.items():
        s_fit = fit_df[fname].to_numpy(dtype=np.float64) if fname in fit_df else np.empty(0)
        s_eval = eval_df[fname].to_numpy(dtype=np.float64) if fname in eval_df else np.empty(0)
        fit_fin = s_fit[np.isfinite(s_fit)]
        eval_fin = s_eval[np.isfinite(s_eval)]
        fit_cov = float(fit_fin.size / len(s_fit)) if len(s_fit) else 0.0
        eval_cov = float(eval_fin.size / len(s_eval)) if len(s_eval) else 0.0
        fit_med = float(np.median(fit_fin)) if fit_fin.size else float("nan")
        fit_iqr = float(np.quantile(fit_fin, 0.75) - np.quantile(fit_fin, 0.25)) if fit_fin.size >= 4 else float("nan")
        fit_std = float(np.std(fit_fin, ddof=1)) if fit_fin.size >= 2 else float("nan")

        if eval_cov >= 0.999:
            miss_reason = "none"
        elif "valve" in fname and fit_ref is not None and not (
            fit_ref.valve_active_p4a if spec.stage.startswith("P4A") else fit_ref.valve_active_p3b
        ):
            miss_reason = f"valve_inactive_in_fit({telemetry.valve_source})"
        elif fname == "p4a_late_cov_only_traj_c":
            miss_reason = "gated_only_when_early_0_20_temp_absent"
        elif fname == "p4a_local_peak_rise_c":
            miss_reason = "no_rollback_confirmation_by_30s_or_no_anchor"
        elif fname in ("p4a_tp_lead_s", "p4a_press_at_t_onset_ratio"):
            miss_reason = "temp_below_onset_threshold_or_no_anchor"
        elif spec.stage in ("P2A", "P2B", "P3A", "P3B"):
            miss_reason = "stage_boundary_not_confirmed_or_sparse_temp"
        else:
            miss_reason = "no_valid_anchor_or_missing_temp_in_window"

        rows.append(
            {
                "machine": telemetry.machine,
                "feature": fname,
                "stage": spec.stage,
                "physical_group": spec.physical_group,
                "unit": spec.unit,
                "direction": spec.direction,
                "timing_label": spec.timing_label,
                "nominal_order_s": spec.nominal_order_s,
                "min_info": spec.min_info,
                "formula": spec.formula,
                "temp_source_type": telemetry.temp_source_type,
                "valve_source": telemetry.valve_source,
                "fit_n": int(len(s_fit)),
                "fit_coverage": round(fit_cov, 6),
                "eval_n": int(len(s_eval)),
                "eval_coverage": round(eval_cov, 6),
                "eval_missing_rate": round(1.0 - eval_cov, 6),
                "fit_median": round(fit_med, 6) if math.isfinite(fit_med) else float("nan"),
                "fit_iqr": round(fit_iqr, 6) if math.isfinite(fit_iqr) else float("nan"),
                "fit_std": round(fit_std, 6) if math.isfinite(fit_std) else float("nan"),
                "mean_export_n_20": round(float(eval_df["p4a_export_n_20"].mean()), 3) if len(eval_df) else 0.0,
                "mean_fresh_n_20": round(float(eval_df["p4a_fresh_n_20"].mean()), 3) if len(eval_df) else 0.0,
                "mean_export_n_30": round(float(eval_df["p4a_export_n_30"].mean()), 3) if len(eval_df) else 0.0,
                "mean_fresh_n_30": round(float(eval_df["p4a_fresh_n_30"].mean()), 3) if len(eval_df) else 0.0,
                "primary_missing_reason": miss_reason,
            }
        )
    return pd.DataFrame(rows)


def run_decimation_sensitivity(
    telemetry: MachineTelemetry,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Evaluate sensitivity of r20/r30_traj to held-value filtering and reduced sampling density."""
    if telemetry.temp_source_type != "held_1hz_export":
        return pd.DataFrame()

    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    alpha = float(cfg["calibration"]["alpha"])
    strides = [int(s) for s in cfg["selection"]["decimation_strides"]]
    max_tau = int(cfg["timing"]["p4a_max_tau_s"])
    require_pre510 = telemetry.machine in ("CU109", "CU119")

    # Pressure is unchanged across temperature sampling modes; detect anchors once.
    n = len(telemetry.starts)
    valid_anchor = np.zeros(n, dtype=bool)
    marks = np.zeros(n, dtype=np.int64)
    for i in range(n):
        s_next = int(telemetry.starts[i + 1]) if i + 1 < n else None
        ok, mk, _, _ = _detect_causal_exhaust_anchor(
            telemetry.pressure,
            int(telemetry.starts[i]),
            s_next,
            len(telemetry.pressure) - 1,
            cfg,
            require_pre510=require_pre510,
            check_tail_margin=True,
        )
        valid_anchor[i] = ok
        if mk is not None:
            marks[i] = mk

    modes: list[tuple[str, np.ndarray]] = [
        ("raw_1hz_export", telemetry.temp),
        (
            "value_change_only",
            np.where(telemetry.temp_is_fresh, telemetry.temp, np.nan),
        ),
    ]
    for stride in strides:
        mask = np.zeros(len(telemetry.temp), dtype=bool)
        mask[::stride] = True
        modes.append((f"decimate_{stride}s", np.where(mask, telemetry.temp, np.nan)))

    fit_mask = (telemetry.days < fit_end) & (telemetry.y == 0)
    cal_mask = (telemetry.days >= fit_end) & (telemetry.days < cal_end) & (telemetry.y == 0)
    eval_pos = (telemetry.days >= eval_start) & (telemetry.y == 1)
    eval_norm = (telemetry.days >= eval_start) & (telemetry.y == 0)
    offs = np.arange(-60, max_tau + 1, dtype=np.int64)
    val_ix = np.flatnonzero(valid_anchor)
    rows_idx = np.clip(marks[val_ix, None] + offs[None, :], 0, len(telemetry.temp) - 1)

    out_rows: list[dict[str, Any]] = []
    for mode_name, mod_temp in modes:
        t_win = mod_temp[rows_idx]  # shape (n_valid, 91); offset 0 at col 60
        ref30 = np.full(len(val_ix), np.nan, dtype=np.float64)
        ref60 = np.full(len(val_ix), np.nan, dtype=np.float64)
        for k_v in range(len(val_ix)):
            r3 = _finite_median(t_win[k_v, 30:60])
            ref30[k_v] = r3 if math.isfinite(r3) else _finite_median(t_win[k_v, 0:60])
        delta = t_win[:, 60:] - ref30[:, None]  # shape (n_valid, 31)

        # Fit-only median trajectory curve on valid fit rows.
        is_fit_v = fit_mask[val_ix]
        mu_t = np.zeros(max_tau + 1, dtype=np.float64)
        for u in range(max_tau + 1):
            col = delta[is_fit_v, u]
            fin = col[np.isfinite(col)]
            mu_t[u] = float(np.median(fin)) if fin.size else 0.0
        traj_dev = delta - mu_t[None, :]

        r20_all = np.full(n, np.nan, dtype=np.float64)
        r30_traj_all = np.full(n, np.nan, dtype=np.float64)
        for k_v, orig_i in enumerate(val_ix):
            r20_all[orig_i] = _finite_max(delta[k_v, :21])
            r30_traj_all[orig_i] = _finite_max(traj_dev[k_v, :])

        for feat, scores in (("p4a_r20_max_c", r20_all), ("p4a_r30_traj_dev_max_c", r30_traj_all)):
            cal_sc = scores[cal_mask & np.isfinite(scores)]
            k = int(math.ceil((1.0 - alpha) * (len(cal_sc) + 1)))
            if len(cal_sc) == 0 or k > len(cal_sc):
                thr = float("nan")
                det = 0
                fp = 0
            else:
                thr = float(np.sort(cal_sc)[k - 1])
                det = int(np.sum(eval_pos & np.isfinite(scores) & (scores > thr)))
                fp = int(np.sum(eval_norm & np.isfinite(scores) & (scores > thr)))
            scorable_norm = int(np.sum(eval_norm & np.isfinite(scores)))
            out_rows.append(
                {
                    "machine": telemetry.machine,
                    "sampling_mode": mode_name,
                    "feature": feat,
                    "cal_n_scorable": int(len(cal_sc)),
                    "threshold": round(thr, 6) if math.isfinite(thr) else float("nan"),
                    "eval_positive": int(np.sum(eval_pos)),
                    "eval_detected": det,
                    "eval_pos_scorable": int(np.sum(eval_pos & np.isfinite(scores))),
                    "eval_normal": int(np.sum(eval_norm)),
                    "eval_normal_scorable": scorable_norm,
                    "eval_fp": fp,
                    "eval_fp_per_1000": round(1000.0 * fp / scorable_norm, 4) if scorable_norm else float("nan"),
                }
            )
    return pd.DataFrame(out_rows)
