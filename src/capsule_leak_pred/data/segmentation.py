"""Dimensionless relative-scale 9-phase physical lifecycle segmentation for tire curing cycles."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.data.raw_io import TAG_BARCODE, TAG_PRESSURE

LOGGER = logging.getLogger(__name__)

PHASE_METADATA: Tuple[Tuple[str, str, str], ...] = (
    ("P0_Shaping", "Low-P Shaping", "P0"),
    ("P1_Pressurize", "Fast Pressurize", "P1"),
    ("P2A_HighP_Cool", "High-P Thermal Decay", "P2A"),
    ("P2B_HighP_Steady", "High-P Steady Hold", "P2B"),
    ("P3A_RampDown", "Controlled Ramp-Down", "P3A"),
    ("P3B_MidP_Hold", "Mid-P Steady Hold", "P3B"),
    ("P4A_Exhaust", "Primary Exhaust", "P4A"),
    ("Bump_Unload", "Unload Assist Bump", "B"),
    ("P4B_Vacuum", "Vacuum & Open Hold", "P4B"),
)


@dataclass
class CompleteCycle:
    """Single barcode-bound complete curing pulse with operational context flags."""

    cycle_idx: int
    barcode: str
    t_cure_start: float
    t_cure_end: float
    cycle_duration_sec: float
    prev_gap_sec: Optional[float]
    next_gap_sec: Optional[float]
    is_post_downtime: bool
    has_next_tire: bool
    start_dt_str: str
    is_post_recording_break: bool = False


@dataclass
class PhaseSegment:
    """One contiguous half-open `[start_s, end_s)` physical phase within a tire cycle."""

    code: str
    name: str
    short_code: str
    start_s: float
    end_s: float
    duration_s: float
    press_mean: float
    press_max: float
    press_norm_mean: float
    press_norm_max: float
    valve_mean: float
    valve_max: float
    temp_start: float
    temp_end: float
    temp_mean: float


@dataclass
class CycleSegmentationResult:
    """Complete 9-phase segmentation output and adaptive reference scales for one tire."""

    p_high: float
    p_mid_ratio: float
    v_shape: float
    vacuum_capped_by_stop: bool
    phases: List[PhaseSegment] = field(default_factory=list)
    has_unload_bump: bool = True

    def phase_map(self) -> Dict[str, PhaseSegment]:
        """Return mapping from phase code to PhaseSegment."""
        return {seg.code: seg for seg in self.phases}


def load_segmentation_config(path: Path | str = Path("configs/segmentation.yaml")) -> Dict[str, Any]:
    """Load dimensionless segmentation parameters from YAML config."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Segmentation config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML structure in {cfg_path}")
    return cfg


def build_dynamic_grid(cycle_dur_s: float, cfg: Dict[str, Any]) -> np.ndarray:
    """Construct 1-second uniform relative grid `[-grid_pre_sec, int(dur) + grid_post_sec]`."""
    res_cfg = cfg["resampling"]
    pre_sec = int(res_cfg["grid_pre_sec"])
    post_sec = int(res_cfg["grid_post_sec"])
    dt_sec = int(res_cfg.get("dt_sec", 1))
    end_sec = int(round(cycle_dur_s)) + post_sec
    return np.arange(-pre_sec, end_sec + 1, dt_sec, dtype=np.int32)


def zoh_resample_single(
    t_anchor: float,
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Resample an irregular channel onto `t_anchor + grid` via Zero-Order Hold."""
    query_t = t_anchor + grid.astype(np.float64)
    idx = np.searchsorted(t_arr, query_t, side="right") - 1
    idx = np.clip(idx, 0, len(v_arr) - 1)
    values = np.full(query_t.shape, np.nan, dtype=np.float64)
    observed = (query_t >= t_arr[0]) & (query_t <= t_arr[-1])
    values[observed] = v_arr[idx[observed]].astype(np.float64)
    return values


def _estimate_coarse_anchor_threshold(p_v: np.ndarray, det_cfg: Dict[str, Any]) -> float:
    """Estimate dataset-wide coarse pulse threshold `anchor_peak_ratio * P_peak_est` without fixed Y."""
    finite_p = p_v[np.isfinite(p_v)]
    if len(finite_p) == 0:
        raise ValueError("Pressure series contains no finite values.")
    max_p = float(np.max(finite_p))
    if max_p <= 0.0:
        raise ValueError("Pressure series has non-positive maximum.")
    upper = finite_p[finite_p >= 0.5 * max_p]
    pct = float(det_cfg.get("peak_estimate_percentile", 90.0))
    peak_est = float(np.percentile(upper if len(upper) > 0 else finite_p, pct))
    ratio = float(det_cfg.get("anchor_peak_ratio", 0.12))
    return ratio * peak_est


def detect_complete_cycles(
    channels: Dict[str, pd.DataFrame],
    cfg: Dict[str, Any],
    *,
    diagnostics: Optional[MutableMapping[str, int]] = None,
) -> List[CompleteCycle]:
    """Detect complete barcode-bound curing cycles using an adaptive relative pulse anchor.

    Truncated boundary pulses and pulses without one configured barcode in the binding window
    are excluded. Operational context fields (`prev_gap_sec`, `is_post_downtime`, `has_next_tire`)
    are populated for downstream guardrails.
    """
    ch_cfg = cfg.get("channels", {})
    det_cfg = cfg["cycle_detection"]

    press_tag = ch_cfg.get("pressure", TAG_PRESSURE)
    barcode_tag = ch_cfg.get("barcode", TAG_BARCODE)

    df_press = channels[press_tag]
    df_barcode = channels[barcode_tag]

    p_t = df_press["t_sec"].to_numpy(dtype=np.float64)
    p_v = df_press["val"].to_numpy(dtype=np.float64)
    if len(p_t) < 2:
        return []

    t_data_min = float(p_t[0])
    t_data_max = float(p_t[-1])

    p_anchor = _estimate_coarse_anchor_threshold(p_v, det_cfg)
    min_dur = float(det_cfg["min_cycle_duration_sec"])
    bc_pre = float(det_cfg["barcode_window_pre_sec"])
    bc_post = float(det_cfg["barcode_window_post_sec"])
    downtime_gap = float(det_cfg["downtime_gap_sec"])
    min_tail_margin = float(det_cfg.get("min_tail_margin_sec", 75.0))

    barcode_pattern = re.compile(str(det_cfg.get("barcode_pattern", r"\d+")))
    bc_values = df_barcode["val"].astype(str).str.strip()
    bc_valid = df_barcode[bc_values.map(lambda value: barcode_pattern.fullmatch(value) is not None)].copy()
    bc_valid["val"] = bc_valid["val"].astype(str).str.strip()
    bc_t = bc_valid["t_sec"].to_numpy(dtype=np.float64)
    bc_v = bc_valid["val"].astype(str).to_numpy()

    up_indices = np.where((p_v[:-1] < p_anchor) & (p_v[1:] >= p_anchor))[0] + 1
    down_indices = np.where((p_v[:-1] >= p_anchor) & (p_v[1:] < p_anchor))[0] + 1
    raw_up_times = p_t[up_indices]
    max_recording_gap = float(det_cfg.get("max_recording_gap_in_pulse_sec", np.inf))
    max_pulse_duration = float(det_cfg.get("max_pulse_duration_sec", np.inf))
    break_after = np.flatnonzero(np.diff(p_t) > max_recording_gap)
    break_starts = p_t[break_after]
    break_ends = p_t[break_after + 1]
    stats = {
        "paired_pulses": 0,
        "rejected_short_duration": 0,
        "rejected_long_duration": 0,
        "rejected_recording_gap": 0,
        "rejected_pre_margin": 0,
        "rejected_tail_margin": 0,
        "rejected_barcode_binding": 0,
        "rejected_unique": 0,
        "accepted_pulses": 0,
        "preserved_pre_break_neighbors": 0,
        "pressure_recording_breaks": int(len(break_after)),
        "post_recording_break_cycles": 0,
    }

    raw_pulses: List[Tuple[int, int, float, float, str]] = []
    raw_up_crosses_break = np.zeros(len(up_indices), dtype=bool)
    d_ptr = 0
    for raw_up_idx, u_idx in enumerate(up_indices):
        t_start = float(p_t[u_idx])
        while d_ptr < len(down_indices) and p_t[down_indices[d_ptr]] <= t_start:
            d_ptr += 1
        if d_ptr >= len(down_indices):
            break
        d_idx = down_indices[d_ptr]
        d_ptr += 1
        t_end = float(p_t[d_idx])
        dur = t_end - t_start
        stats["paired_pulses"] += 1
        too_short = dur < min_dur
        too_long = dur > max_pulse_duration
        break_pos = int(np.searchsorted(break_after, u_idx, side="left"))
        crosses_recording_break = break_pos < len(break_after) and break_after[break_pos] < d_idx
        raw_up_crosses_break[raw_up_idx] = crosses_recording_break
        lacks_pre_margin = (t_start - t_data_min) < float(cfg["resampling"]["grid_pre_sec"]) * 0.5
        lacks_tail_margin = (t_data_max - t_end) < min_tail_margin
        lo = int(np.searchsorted(bc_t, t_start - bc_pre, side="left"))
        hi = int(np.searchsorted(bc_t, t_start + bc_post, side="right"))
        has_unique_barcode = hi - lo == 1

        if too_short:
            stats["rejected_short_duration"] += 1
        if too_long:
            stats["rejected_long_duration"] += 1
        if crosses_recording_break:
            stats["rejected_recording_gap"] += 1
        if lacks_pre_margin:
            stats["rejected_pre_margin"] += 1
        if lacks_tail_margin:
            stats["rejected_tail_margin"] += 1
        if not has_unique_barcode:
            stats["rejected_barcode_binding"] += 1

        rejected = (
            too_short
            or too_long
            or crosses_recording_break
            or lacks_pre_margin
            or lacks_tail_margin
            or not has_unique_barcode
        )
        if rejected:
            stats["rejected_unique"] += 1
            continue
        raw_pulses.append((int(u_idx), int(d_idx), t_start, t_end, str(bc_v[lo])))

    cycles: List[CompleteCycle] = []
    for idx, (_, _, t_start, t_end, barcode) in enumerate(raw_pulses):
        prev_gap = (t_start - raw_pulses[idx - 1][3]) if idx > 0 else None
        next_pos = int(np.searchsorted(raw_up_times, t_end, side="right"))
        next_gap = float(raw_up_times[next_pos] - t_end) if next_pos < len(raw_up_times) else None
        has_next_tire = bool(next_gap is not None and next_gap <= downtime_gap)
        if has_next_tire and raw_up_crosses_break[next_pos]:
            stats["preserved_pre_break_neighbors"] += 1
        preceding_end = cycles[-1].t_cure_end if cycles else t_data_min
        break_pos = int(np.searchsorted(break_ends, preceding_end, side="left"))
        is_post_recording_break = bool(
            break_pos < len(break_ends) and break_starts[break_pos] < t_start
        )
        is_post_downtime = bool(
            is_post_recording_break or prev_gap is None or prev_gap > downtime_gap
        )
        dt_str = datetime.fromtimestamp(t_start).strftime("%Y-%m-%d %H:%M:%S")
        cycles.append(
            CompleteCycle(
                cycle_idx=idx,
                barcode=barcode,
                t_cure_start=t_start,
                t_cure_end=t_end,
                cycle_duration_sec=t_end - t_start,
                prev_gap_sec=prev_gap,
                next_gap_sec=next_gap,
                is_post_downtime=is_post_downtime,
                has_next_tire=has_next_tire,
                start_dt_str=dt_str,
                is_post_recording_break=is_post_recording_break,
            )
        )
    stats["accepted_pulses"] = len(cycles)
    stats["post_recording_break_cycles"] = sum(cycle.is_post_recording_break for cycle in cycles)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(stats)

    LOGGER.info(
        "Detected %d complete barcode-bound cycles (adaptive p_anchor=%.4f; rejected=%d).",
        len(cycles),
        p_anchor,
        stats["rejected_unique"],
    )
    return cycles


def segment_cycle_phases(
    p_1s: np.ndarray,
    v_1s: np.ndarray,
    t_1s: np.ndarray,
    grid: np.ndarray,
    cycle_dur_s: float,
    has_next_tire: bool,
    cfg: Dict[str, Any],
) -> Optional[CycleSegmentationResult]:
    """Segment one resampled tire cycle into 9 contiguous half-open physical phases.

    All pressure and valve thresholds are computed relative to per-tire adaptive scales
    (`p_high`, `p_mid_ratio`, `v_shape`) with zero hardcoded physical bar thresholds.
    """
    if len(p_1s) != len(grid) or len(v_1s) != len(grid) or len(t_1s) != len(grid):
        raise ValueError("p_1s, v_1s, t_1s, and grid must share identical length.")

    observed_indices = np.flatnonzero(np.isfinite(p_1s) & np.isfinite(v_1s))
    if len(observed_indices) == 0:
        return None
    observed_end_idx = int(observed_indices[-1])
    observed_support_end_s = float(grid[observed_end_idx])
    observed_valve_indices = np.flatnonzero(np.isfinite(v_1s))
    if len(observed_valve_indices) == 0:
        return None
    first_valve_idx = int(observed_valve_indices[0])

    g_min = int(grid[0])
    g_max = int(grid[-1])
    n_pts = len(grid)

    def idx_at(sec: int) -> int:
        return int(np.clip(sec - g_min, 0, n_pts - 1))

    ref_cfg = cfg["reference_scales"]
    ph_cfg = cfg["phases"]
    dur_int = int(round(cycle_dur_s))

    # 1. Per-tire adaptive reference scales
    front_end_sec = max(10, int(round(float(ref_cfg["high_p_front_fraction"]) * cycle_dur_s)))
    i_zero = idx_at(0)
    i_front = idx_at(front_end_sec)
    if i_front <= i_zero + 5:
        return None
    p_high_values = p_1s[i_zero:i_front]
    p_high_values = p_high_values[np.isfinite(p_high_values)]
    if len(p_high_values) < 6:
        return None
    p_high = float(
        np.percentile(p_high_values, float(ref_cfg["high_p_percentile"]))
    )
    if p_high <= float(ref_cfg.get("min_p_high", 1e-3)):
        return None
    p_norm = p_1s / p_high

    mid_lo = idx_at(dur_int + int(ref_cfg["mid_p_window_start_offset_sec"]))
    mid_hi = idx_at(dur_int + int(ref_cfg["mid_p_window_end_offset_sec"]))
    if mid_hi <= mid_lo + 3:
        return None
    p_mid_values = p_norm[mid_lo:mid_hi]
    p_mid_values = p_mid_values[np.isfinite(p_mid_values)]
    if len(p_mid_values) < 4:
        return None
    p_mid_ratio = float(np.median(p_mid_values))
    if p_mid_ratio <= 0.05 or p_mid_ratio >= 0.95:
        return None

    vs_lo = idx_at(int(ref_cfg["v_shape_window_start_sec"]))
    vs_hi = idx_at(int(ref_cfg["v_shape_window_end_sec"]))
    v_shape_values = v_1s[vs_lo : vs_hi + 1]
    v_shape_values = v_shape_values[np.isfinite(v_shape_values)]
    if len(v_shape_values) == 0:
        return None
    v_shape = float(
        np.percentile(v_shape_values, float(ref_cfg["v_shape_percentile"]))
    )
    v_shape = max(v_shape, float(ref_cfg.get("min_v_shape", 1.0)))

    # 2. P0_Shaping: [t_shape_start, 0.0)
    c_p0 = ph_cfg["p0_shaping"]
    w0_lo = max(idx_at(int(c_p0["search_start_sec"])), first_valve_idx)
    w0_hi = idx_at(int(c_p0["search_end_sec"]))
    if w0_hi < w0_lo:
        return None
    v_p0_thresh = float(c_p0["valve_ratio_thresh"]) * v_shape
    p0_values = v_1s[w0_lo : w0_hi + 1]
    hits_p0 = np.where(np.isfinite(p0_values) & (p0_values >= v_p0_thresh))[0]
    if len(hits_p0) > 0:
        t_shape_start = float(grid[w0_lo + int(hits_p0[0])])
    else:
        t_shape_start = float(c_p0["default_start_sec"])
        if float(grid[w0_lo]) > t_shape_start:
            return None
    if t_shape_start >= float(c_p0["max_start_sec"]):
        return None

    # 3. P1_Pressurize: [0.0, t_high_start)
    # First point where p_norm >= p_norm_thresh AND subsequent steady_window_sec rise < max_rise_ratio
    c_p1 = ph_cfg["p1_pressurize"]
    w1_lo = idx_at(0)
    w1_hi = idx_at(min(int(c_p1["search_end_sec"]), dur_int // 2))
    p1_thresh = float(c_p1["p_norm_thresh"])
    sw_p1 = int(c_p1["steady_window_sec"])
    max_rise = float(c_p1["max_rise_ratio"])
    t_high_start: Optional[float] = None
    for k in range(w1_lo, w1_hi + 1):
        if p_norm[k] >= p1_thresh and (k + sw_p1) < n_pts:
            if (p_norm[k + sw_p1] - p_norm[k]) < max_rise:
                t_high_start = float(grid[k])
                break
    if t_high_start is None:
        return None

    # 4. P2B_HighP_Steady end -> t_ramp_start:
    # First second after t_high_start + min_offset where a sustained negative slope window occurs:
    # (p_norm[k] - p_norm[k + slope_window_sec]) >= min_drop_ratio and p_norm[k] < max_p_norm
    c_p2b = ph_cfg["p2b_highp_steady"]
    ramp_lo = idx_at(int(round(t_high_start)) + int(c_p2b["min_offset_from_high_sec"]))
    ramp_hi = idx_at(min(dur_int - int(c_p2b["min_before_end_sec"]), g_max - 20))
    sw_ramp = int(c_p2b["slope_window_sec"])
    min_drop = float(c_p2b["min_drop_ratio"])
    max_p_ramp = float(c_p2b["max_p_norm"])
    t_ramp_start: Optional[float] = None
    for k in range(ramp_lo, ramp_hi + 1):
        if (k + sw_ramp) < n_pts and p_norm[k] < max_p_ramp:
            if (p_norm[k] - p_norm[k + sw_ramp]) >= min_drop:
                t_ramp_start = float(grid[k])
                break
    if t_ramp_start is None:
        return None

    # 5. P2A_HighP_Cool end -> t_high_steady:
    c_p2a = ph_cfg["p2a_highp_cool"]
    t_high_steady = min(
        t_high_start + float(c_p2a["nominal_duration_sec"]),
        t_ramp_start - float(c_p2a["min_gap_before_ramp_sec"]),
    )

    # 6. P3A_RampDown end -> t_mid_start:
    c_p3a = ph_cfg["p3a_ramp_down"]
    mid_s_lo = idx_at(int(round(t_ramp_start)) + int(c_p3a["min_offset_from_ramp_sec"]))
    mid_s_hi = idx_at(dur_int - int(c_p3a["min_before_end_sec"]))
    mid_upper = p_mid_ratio + float(c_p3a["mid_band_margin_ratio"])
    mid_lower = p_mid_ratio * float(c_p3a["min_mid_fraction_of_ref"])
    hw_mid = int(c_p3a["hold_check_window_sec"])
    max_hold_drop = float(c_p3a["max_hold_drop_ratio"])
    t_mid_start: Optional[float] = None
    for k in range(mid_s_lo, mid_s_hi + 1):
        if p_norm[k] <= mid_upper and (k + hw_mid) < n_pts:
            if (p_norm[k] - p_norm[k + hw_mid]) < max_hold_drop and p_norm[k + hw_mid] >= mid_lower:
                t_mid_start = float(grid[k])
                break
    if t_mid_start is None:
        return None

    # 7. P3B_MidP_Hold end -> t_exhaust_start:
    # Valve closed (<= valve_closed_pct) AND normalized pressure drops below mid_break_fraction * p_mid_ratio
    c_p3b = ph_cfg["p3b_midp_hold"]
    exh_lo = idx_at(dur_int - int(c_p3b["search_pre_end_sec"]))
    exh_hi = idx_at(min(dur_int + int(c_p3b["search_post_end_sec"]), g_max - 5))
    v_closed_exh = float(c_p3b["valve_closed_pct"])
    p_break_thresh = float(c_p3b["mid_break_fraction"]) * p_mid_ratio
    t_exhaust_start: Optional[float] = None
    for k in range(exh_lo, exh_hi + 1):
        if v_1s[k] <= v_closed_exh and p_norm[k] < p_break_thresh:
            t_exhaust_start = float(grid[k])
            break
    if t_exhaust_start is None:
        t_exhaust_start = float(round(cycle_dur_s - float(c_p3b["fallback_pre_end_sec"])))

    # 8. P4A_Exhaust end -> t_bump_start:
    # After pressure reaches zero floor (p_norm <= zero_floor_ratio), first valve lift >= valve_lift_pct
    # preceded by closed valve (<= valve_closed_pct); t_bump_start is that lift second (end of P4A).
    c_p4a = ph_cfg["p4a_exhaust"]
    exh_int = int(round(t_exhaust_start))
    p4a_lo = idx_at(exh_int + int(c_p4a["min_offset_from_exh_sec"]))
    p4a_hi = min(
        idx_at(min(exh_int + int(c_p4a["max_offset_from_exh_sec"]), g_max - 10)),
        observed_end_idx,
    )
    if p4a_hi < p4a_lo:
        return None
    zero_floor = float(c_p4a["zero_floor_ratio"])
    v_closed_p4a = float(c_p4a["valve_closed_pct"])
    v_lift = float(c_p4a["valve_lift_pct"])

    zero_hits = np.where(p_norm[p4a_lo : p4a_hi + 1] <= zero_floor)[0]
    if len(zero_hits) == 0:
        return None
    search_bump_lo = p4a_lo + int(zero_hits[0])

    t_bump_start: Optional[float] = None
    exhaust_state_lo = int(np.searchsorted(grid, t_exhaust_start, side="right"))
    closed_after_exhaust = False
    for k in range(exhaust_state_lo, p4a_hi + 1):
        if np.isfinite(v_1s[k]) and v_1s[k] <= v_closed_p4a:
            closed_after_exhaust = True
        if (
            k >= search_bump_lo
            and closed_after_exhaust
            and np.isfinite(v_1s[k])
            and v_1s[k] >= v_lift
        ):
            t_bump_start = float(grid[k])
            break
    no_unload_bump = False
    if t_bump_start is None:
        if has_next_tire:
            return None
        zero_s = float(grid[search_bump_lo])
        settle_s = float(c_p4a["no_unload_bump_post_zero_settle_sec"])
        end_s = min(zero_s + settle_s, float(grid[p4a_hi]), observed_support_end_s)
        if end_s <= t_exhaust_start:
            return None
        t_bump_start = end_s
        t_vacuum_start = end_s
        t_next_shape = end_s
        vacuum_capped_by_stop = False
        no_unload_bump = True
    else:
        # 9. Bump_Unload end -> t_vacuum_start:
        # Valve closes back <= valve_closed_pct and mini-bump pressure returns <= bump_zero_floor_ratio;
        # if no pressure bump exists, auto-close after valve closure.
        c_bump = ph_cfg["bump_unload"]
        bump_int = int(round(t_bump_start))
        b_search_hi = min(
            idx_at(min(bump_int + int(c_bump["max_bump_search_sec"]), g_max - 5)),
            observed_end_idx,
        )
        v_closed_bump = float(c_bump["valve_closed_pct"])
        bump_floor = float(c_bump["bump_zero_floor_ratio"])
        no_bump_offset = int(round(float(c_bump["no_bump_fallback_offset_sec"])))

        v_close_idx: Optional[int] = None
        for k in range(idx_at(bump_int) + 1, b_search_hi + 1):
            if v_1s[k] <= v_closed_bump:
                v_close_idx = k
                break
        if v_close_idx is None:
            v_close_idx = min(idx_at(bump_int + 3), b_search_hi)

        bump_window_peak = float(np.max(p_norm[idx_at(bump_int) : b_search_hi + 1]))
        t_vacuum_start: Optional[float] = None
        if bump_window_peak <= bump_floor:
            t_vacuum_start = float(grid[min(v_close_idx + no_bump_offset, g_max - g_min - 1)])
        else:
            pk_rel = int(np.argmax(p_norm[idx_at(bump_int) : b_search_hi + 1]))
            pk_idx = idx_at(bump_int) + pk_rel
            start_scan = max(v_close_idx, pk_idx + 1)
            for k in range(start_scan, b_search_hi + 1):
                if v_1s[k] <= v_closed_bump and p_norm[k] <= bump_floor:
                    t_vacuum_start = float(grid[k])
                    break
            if t_vacuum_start is None:
                t_vacuum_start = float(grid[min(v_close_idx + no_bump_offset, g_max - g_min - 1)])

        c_vac = ph_cfg["p4b_vacuum"]
        vac_int = int(round(t_vacuum_start))
        fallback_dur = float(c_vac["downtime_fallback_duration_sec"])
        vacuum_capped_by_stop = False
        t_next_shape: Optional[float] = None

        if has_next_tire:
            ns_lo = idx_at(vac_int + int(c_vac["min_offset_from_vac_sec"]))
            ns_hi = min(idx_at(min(vac_int + int(c_vac["max_offset_from_vac_sec"]), g_max)), observed_end_idx)
            v_next_thresh = float(c_vac["next_valve_ratio_thresh"]) * v_shape
            if ns_hi > ns_lo:
                hits_next = np.where(v_1s[ns_lo : ns_hi + 1] >= v_next_thresh)[0]
                if len(hits_next) > 0:
                    t_next_shape = float(grid[ns_lo + int(hits_next[0])] - 1)

        if t_next_shape is None:
            t_next_shape = min(t_vacuum_start + fallback_dur, observed_support_end_s)
            vacuum_capped_by_stop = True

    boundaries: List[Tuple[float, float]] = [
        (t_shape_start, 0.0),
        (0.0, t_high_start),
        (t_high_start, t_high_steady),
        (t_high_steady, t_ramp_start),
        (t_ramp_start, t_mid_start),
        (t_mid_start, t_exhaust_start),
        (t_exhaust_start, t_bump_start),
        (t_bump_start, t_vacuum_start),
        (t_vacuum_start, t_next_shape),
    ]
    phase_metadata = PHASE_METADATA
    if no_unload_bump:
        boundaries = boundaries[:7]
        phase_metadata = PHASE_METADATA[:7]

    for b_start, b_end in boundaries:
        if not (b_start < b_end):
            return None

    segments: List[PhaseSegment] = []
    for (code, name, short_code), (s_sec, e_sec) in zip(phase_metadata, boundaries):
        i0 = idx_at(int(round(s_sec)))
        i1 = idx_at(int(round(e_sec)))
        if i1 <= i0:
            i1 = min(i0 + 1, n_pts)
        sl = slice(i0, i1)
        p_seg = p_1s[sl]
        pn_seg = p_norm[sl]
        v_seg = v_1s[sl]
        t_seg = t_1s[sl]
        finite_p = p_seg[np.isfinite(p_seg)]
        finite_pn = pn_seg[np.isfinite(pn_seg)]
        finite_v = v_seg[np.isfinite(v_seg)]
        finite_t = t_seg[np.isfinite(t_seg)]
        segments.append(
            PhaseSegment(
                code=code,
                name=name,
                short_code=short_code,
                start_s=round(s_sec, 1),
                end_s=round(e_sec, 1),
                duration_s=round(e_sec - s_sec, 1),
                press_mean=(
                    round(float(np.mean(finite_p)), 6) if len(finite_p) else float("nan")
                ),
                press_max=(
                    round(float(np.max(finite_p)), 6) if len(finite_p) else float("nan")
                ),
                press_norm_mean=(
                    round(float(np.mean(finite_pn)), 6) if len(finite_pn) else float("nan")
                ),
                press_norm_max=(
                    round(float(np.max(finite_pn)), 6) if len(finite_pn) else float("nan")
                ),
                valve_mean=(
                    round(float(np.mean(finite_v)), 4) if len(finite_v) else float("nan")
                ),
                valve_max=(
                    round(float(np.max(finite_v)), 4) if len(finite_v) else float("nan")
                ),
                temp_start=(
                    round(float(finite_t[0]), 3) if len(finite_t) else float("nan")
                ),
                temp_end=(
                    round(float(finite_t[-1]), 3) if len(finite_t) else float("nan")
                ),
                temp_mean=(
                    round(float(np.mean(finite_t)), 3) if len(finite_t) else float("nan")
                ),
            )
        )

    if no_unload_bump:
        marker_start = round(t_bump_start, 1)
        for code, name, short_code in PHASE_METADATA[7:]:
            segments.append(
                PhaseSegment(
                    code=code,
                    name=name,
                    short_code=short_code,
                    start_s=marker_start,
                    end_s=marker_start,
                    duration_s=0.0,
                    press_mean=float("nan"),
                    press_max=float("nan"),
                    press_norm_mean=float("nan"),
                    press_norm_max=float("nan"),
                    valve_mean=float("nan"),
                    valve_max=float("nan"),
                    temp_start=float("nan"),
                    temp_end=float("nan"),
                    temp_mean=float("nan"),
                )
            )

    return CycleSegmentationResult(
        p_high=round(p_high, 6),
        p_mid_ratio=round(p_mid_ratio, 6),
        v_shape=round(v_shape, 4),
        vacuum_capped_by_stop=vacuum_capped_by_stop,
        phases=segments,
        has_unload_bump=not no_unload_bump,
    )
