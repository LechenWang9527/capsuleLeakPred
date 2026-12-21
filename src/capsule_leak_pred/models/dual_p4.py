"""Unified causal early-curing and depressurization-aligned tail leak detector.

Applies identical features, fresh-sample confirmation rules, causal tail alignment,
and order-statistic calibration to both CU308 (setpoint timing proxy) and CU412
(actual pressure timing proxy), fitted strictly on each machine's normal history.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from capsule_leak_pred.data.raw_io import TAG_TEMP, TAG_VALVE


@dataclass(frozen=True)
class FreshSample:
    """One distinct real temperature observation strictly inside an active window."""

    sample_idx: int
    t_sec: float
    rel_s: float
    val: float


@dataclass(frozen=True)
class NominalTimingParams:
    """Machine-specific nominal timing scales fitted strictly on fit-split cycles."""

    p_high_nom: float
    p_mid_nom: float
    p_anchor_nom: float
    v_shape_nom: float
    min_depress_elapsed_s: int
    median_fit_dur_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_high_nom": float(self.p_high_nom),
            "p_mid_nom": float(self.p_mid_nom),
            "p_anchor_nom": float(self.p_anchor_nom),
            "v_shape_nom": float(self.v_shape_nom),
            "min_depress_elapsed_s": int(self.min_depress_elapsed_s),
            "median_fit_dur_s": float(self.median_fit_dur_s),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NominalTimingParams:
        return cls(
            p_high_nom=float(payload["p_high_nom"]),
            p_mid_nom=float(payload["p_mid_nom"]),
            p_anchor_nom=float(payload["p_anchor_nom"]),
            v_shape_nom=float(payload["v_shape_nom"]),
            min_depress_elapsed_s=int(payload["min_depress_elapsed_s"]),
            median_fit_dur_s=float(payload["median_fit_dur_s"]),
        )


@dataclass
class CausalCycleTrace:
    """Strictly causal online trace for one curing cycle and its complete tail."""

    cycle_idx: int
    t_cure_start: float
    depress_detected: bool
    t_depress_start: float | None
    depress_rel_s: float | None
    depress_reason: str
    t_bump_tau: int | None
    t_vac_tau: int | None
    tail_end_tau: int | None
    t_tail_end: float | None
    tail_stop_reason: str
    t_pre_temp_c: float
    t_pre_age_s: float
    early_samples: tuple[FreshSample, ...]
    tail_samples: tuple[FreshSample, ...]
    early_interp_trace: np.ndarray
    tail_temp_interp: np.ndarray
    tail_delta_interp: np.ndarray
    early_max_gap_s: float
    tail_max_gap_s: float
    tail_phase_by_tau: tuple[str, ...]


@dataclass(frozen=True)
class BranchDecision:
    """Per-cycle decision emitted by early_only, tail_only, or combined detector."""

    scorable: bool
    alarm: bool
    first_alarm_t_sec: float | None
    first_alarm_rel_cure_s: float | None
    first_alarm_rel_dep_s: float | None
    trigger_phase: str
    trigger_signal: str
    cycle_score: float
    threshold: float | None
    fresh_samples_in_window: int
    fresh_samples_until_alarm: int | None
    miss_or_unscorable_reason: str = ""


@dataclass(frozen=True)
class DualCycleDecisions:
    """Joint early_only, tail_only, and combined outputs for one cycle."""

    early: BranchDecision
    tail: BranchDecision
    combined: BranchDecision
    trace: CausalCycleTrace


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute a two-sided Wilson score confidence interval."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total))
    return (max(0.0, center - margin), min(1.0, center + margin))


def calibrate_order_stat_threshold(
    scores: Sequence[float] | np.ndarray,
    quantile: float,
) -> tuple[float, int, int]:
    """Calibrate threshold using the ceil((n + 1) * q)-th ascending order statistic."""
    arr = np.asarray(scores, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = int(len(finite))
    if n <= 0:
        raise ValueError("Cannot calibrate order-statistic threshold with zero finite scores")
    sorted_vals = np.sort(finite)
    rank_1based = min(max(1, int(math.ceil((n + 1) * float(quantile)))), n)
    return float(sorted_vals[rank_1based - 1]), rank_1based, n


def group_positive_events(t_starts: Sequence[float], max_gap_sec: float = 21600.0) -> list[int]:
    """Assign 1-based event IDs to positive cycles separated by > max_gap_sec."""
    if not t_starts:
        return []
    order = np.argsort(np.asarray(t_starts, dtype=np.float64), kind="mergesort")
    event_ids = [0] * len(t_starts)
    current_event = 1
    prev_t = float(t_starts[int(order[0])])
    event_ids[int(order[0])] = current_event
    for pos in order[1:]:
        t_cur = float(t_starts[int(pos)])
        if (t_cur - prev_t) > float(max_gap_sec):
            current_event += 1
        event_ids[int(pos)] = current_event
        prev_t = t_cur
    return event_ids


def _zoh_with_ttl(
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    ticks: np.ndarray,
    max_hold_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample latest observation at or before each tick subject to max_hold_sec TTL."""
    n_ticks = len(ticks)
    if len(t_arr) == 0 or n_ticks == 0:
        return np.full(n_ticks, np.nan, dtype=np.float64), np.zeros(n_ticks, dtype=bool)
    idx = np.searchsorted(t_arr, ticks, side="right") - 1
    has_obs = idx >= 0
    clipped = np.clip(idx, 0, len(t_arr) - 1)
    sample_t = np.where(has_obs, t_arr[clipped], np.nan)
    age = np.where(has_obs, ticks - sample_t, np.inf)
    vals = v_arr[clipped]
    valid = has_obs & (age <= float(max_hold_sec)) & np.isfinite(vals)
    out = np.where(valid, vals, np.nan)
    return out, valid


def _bounded_linear_interp(
    t_raw: np.ndarray,
    v_raw: np.ndarray,
    query_t: np.ndarray,
    max_gap_sec: float,
) -> np.ndarray:
    """Interpolate strictly inside observed intervals with gap <= max_gap_sec (no extrapolation)."""
    out = np.full(len(query_t), np.nan, dtype=np.float64)
    if len(t_raw) == 0 or len(query_t) == 0:
        return out
    fin = np.isfinite(t_raw) & np.isfinite(v_raw)
    t_arr = t_raw[fin]
    v_arr = v_raw[fin]
    if len(t_arr) == 0:
        return out
    if len(t_arr) == 1:
        exact = np.isclose(query_t, t_arr[0], atol=1e-9)
        out[exact] = v_arr[0]
        return out

    hi = np.searchsorted(t_arr, query_t, side="left")
    # Exact matches at first sample
    first_exact = (hi == 0) & np.isclose(query_t, t_arr[0], atol=1e-9)
    out[first_exact] = v_arr[0]

    inside = (hi > 0) & (hi < len(t_arr))
    if np.any(inside):
        idx_hi = hi[inside]
        idx_lo = idx_hi - 1
        t_lo = t_arr[idx_lo]
        t_hi = t_arr[idx_hi]
        dt = t_hi - t_lo
        ok = (dt > 0.0) & (dt <= float(max_gap_sec))
        q_in = query_t[inside]
        w = np.where(ok, (q_in - t_lo) / np.where(ok, dt, 1.0), np.nan)
        vals = v_arr[idx_lo] + w * (v_arr[idx_hi] - v_arr[idx_lo])
        target_pos = np.flatnonzero(inside)
        out[target_pos[ok]] = vals[ok]

    # Exact matches at last sample
    last_exact = (hi == len(t_arr)) & np.isclose(query_t, t_arr[-1], atol=1e-9)
    out[last_exact] = v_arr[-1]
    return out


def _interp_on_1s_grid(rel_s: float, curve: np.ndarray) -> float:
    """Evaluate a 1-second reference array at fractional offset rel_s without NaN bleed."""
    n = len(curve)
    if n == 0 or not math.isfinite(rel_s) or rel_s < 0.0:
        return float("nan")
    if rel_s >= n - 1:
        val = float(curve[-1])
        return val if math.isfinite(val) else float("nan")
    lo = int(math.floor(rel_s))
    hi = min(lo + 1, n - 1)
    v_lo = float(curve[lo])
    v_hi = float(curve[hi])
    if math.isfinite(v_lo) and math.isfinite(v_hi):
        frac = rel_s - float(lo)
        return v_lo + frac * (v_hi - v_lo)
    if math.isfinite(v_lo) and (rel_s - float(lo)) <= 0.5:
        return v_lo
    if math.isfinite(v_hi) and (float(hi) - rel_s) <= 0.5:
        return v_hi
    return float("nan")


def _max_sample_gap(t_start: float, t_end: float, samples: Sequence[FreshSample]) -> float:
    """Compute maximum time gap entering or inside [t_start, t_end] among fresh samples."""
    if not samples:
        return max(0.0, float(t_end - t_start))
    pts = [float(t_start)] + [s.t_sec for s in samples] + [float(t_end)]
    diffs = [pts[i] - pts[i - 1] for i in range(1, len(pts)) if pts[i] >= pts[i - 1]]
    return float(max(diffs)) if diffs else 0.0


def fit_nominal_timing(
    fit_starts: np.ndarray,
    fit_ends: np.ndarray,
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    cfg: Mapping[str, Any],
) -> NominalTimingParams:
    """Estimate nominal timing scales strictly from fit-period cycles."""
    det = cfg["detector"]
    dep = det["depress_onset"]
    max_hold = float(det["max_hold_sec"])
    proxy_hold = float(det["proxy_max_hold_sec"])

    p_highs: list[float] = []
    p_mids: list[float] = []
    v_shapes: list[float] = []
    durs: list[float] = []

    front_frac = float(dep["high_front_fraction"])
    high_pct = float(dep["high_percentile"])
    mid_lo_off = int(dep["mid_ref_start_offset_s"])
    mid_hi_off = int(dep["mid_ref_end_offset_s"])
    vs_lo_s = int(dep["v_shape_window_start_s"])
    vs_hi_s = int(dep["v_shape_window_end_s"])
    vs_pct = float(dep["v_shape_percentile"])
    min_vs = float(dep["min_v_shape"])

    for t0, t1 in zip(fit_starts, fit_ends, strict=True):
        dur = float(t1 - t0)
        if dur <= 20.0:
            continue
        durs.append(dur)
        front_end = max(10, int(round(front_frac * dur)))
        front_ticks = float(t0) + np.arange(0, front_end + 1, dtype=np.float64)
        p_front, p_ok = _zoh_with_ttl(proxy_t, proxy_v, front_ticks, proxy_hold)
        p_fin = p_front[p_ok]
        if len(p_fin) >= 6:
            ph = float(np.percentile(p_fin, high_pct))
            if math.isfinite(ph) and ph > 0.5:
                p_highs.append(ph)

        dur_int = int(round(dur))
        mid_a = max(0, dur_int + mid_lo_off)
        mid_b = max(mid_a + 1, dur_int + mid_hi_off)
        mid_ticks = float(t0) + np.arange(mid_a, mid_b + 1, dtype=np.float64)
        p_mid_vals, pm_ok = _zoh_with_ttl(proxy_t, proxy_v, mid_ticks, proxy_hold)
        pm_fin = p_mid_vals[pm_ok]
        if len(pm_fin) >= 4:
            pm = float(np.median(pm_fin))
            if math.isfinite(pm) and pm > 0.5:
                p_mids.append(pm)

        vs_ticks = float(t0) + np.arange(vs_lo_s, vs_hi_s + 1, dtype=np.float64)
        v_vals, v_ok = _zoh_with_ttl(valve_t, valve_v, vs_ticks, max_hold)
        v_fin = v_vals[v_ok]
        if len(v_fin) >= 4:
            vs = max(float(np.percentile(v_fin, vs_pct)), min_vs)
            if math.isfinite(vs):
                v_shapes.append(vs)

    if not p_highs or not p_mids or not durs:
        raise ValueError("Insufficient valid fit cycles to estimate nominal timing scales")

    p_high_nom = float(np.median(p_highs))
    p_mid_nom = float(np.median(p_mids))
    p_anchor_nom = float(dep["anchor_peak_ratio"]) * p_high_nom
    v_shape_nom = float(np.median(v_shapes)) if v_shapes else max(50.0, min_vs)
    median_dur = float(np.median(durs))
    min_dep_s = max(60, int(round(float(dep["min_elapsed_dur_frac"]) * median_dur)))

    return NominalTimingParams(
        p_high_nom=p_high_nom,
        p_mid_nom=p_mid_nom,
        p_anchor_nom=p_anchor_nom,
        v_shape_nom=v_shape_nom,
        min_depress_elapsed_s=min_dep_s,
        median_fit_dur_s=median_dur,
    )


def _extract_fresh_samples(
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    t_origin: float,
    t_lo: float,
    t_hi: float,
    *,
    right_inclusive: bool,
) -> tuple[FreshSample, ...]:
    """Collect distinct finite real temperature observations in [t_lo, t_hi] or [t_lo, t_hi)."""
    lo = int(np.searchsorted(t_arr, t_lo, side="left"))
    hi = int(np.searchsorted(t_arr, t_hi, side="right" if right_inclusive else "left"))
    out: list[FreshSample] = []
    last_t = float("-inf")
    for raw_idx in range(lo, hi):
        val = float(v_arr[raw_idx])
        ts = float(t_arr[raw_idx])
        if not math.isfinite(val) or not math.isfinite(ts):
            continue
        if ts <= last_t:
            continue
        out.append(FreshSample(sample_idx=int(raw_idx), t_sec=ts, rel_s=ts - t_origin, val=val))
        last_t = ts
    return tuple(out)


def _causal_cure_phase(
    rel_s: float,
    t_high_s: int | None,
    t_ramp_s: int | None,
    t_mid_s: int | None,
    cool_s: int = 85,
) -> str:
    """Return causal curing phase label at elapsed time rel_s strictly before depressurization."""
    if t_mid_s is not None and rel_s >= float(t_mid_s):
        return "P3B"
    if t_ramp_s is not None and rel_s >= float(t_ramp_s):
        return "P3A"
    if t_high_s is not None and rel_s >= float(t_high_s + cool_s):
        return "P2B"
    if t_high_s is not None and rel_s >= float(t_high_s):
        return "P2A"
    return "P1"


def extract_causal_cycle_trace(
    cycle_idx: int,
    t_cure_start: float,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    timing: NominalTimingParams,
    cfg: Mapping[str, Any],
) -> CausalCycleTrace:
    """Trace one cycle strictly causally from t_cure_start through complete tail without future bounds."""
    det = cfg["detector"]
    dep = det["depress_onset"]
    early_cfg = det["early"]
    tail_cfg = det["tail"]

    max_hold = float(det["max_hold_sec"])
    proxy_hold = float(det["proxy_max_hold_sec"])
    max_scan_s = int(dep["max_cure_scan_s"])
    early_max_s = int(early_cfg["max_horizon_s"])
    tail_max_tau = int(tail_cfg["tail_max_tau_s"])

    # Determine causal scan end bounded only by available channel timestamps.
    channel_end = float(proxy_t[-1]) if len(proxy_t) else float(t_cure_start)
    if len(temp_t):
        channel_end = max(channel_end, float(temp_t[-1]))
    if len(valve_t):
        channel_end = max(channel_end, float(valve_t[-1]))
    avail_scan = max(0, min(max_scan_s, int(math.floor(channel_end - float(t_cure_start)))))
    scan_ticks = float(t_cure_start) + np.arange(0, avail_scan + 1, dtype=np.float64)
    p_scan, p_ok = _zoh_with_ttl(proxy_t, proxy_v, scan_ticks, proxy_hold)
    v_scan, v_ok = _zoh_with_ttl(valve_t, valve_v, scan_ticks, max_hold)

    high_thresh = float(dep["high_on_ratio"]) * timing.p_high_nom
    ramp_thresh = float(dep["ramp_drop_ratio"]) * timing.p_high_nom
    ramp_min_off = int(dep["ramp_min_offset_s"])
    mid_upper = timing.p_mid_nom + float(dep["mid_band_margin"]) * timing.p_high_nom
    mid_lower = float(dep["mid_min_ratio"]) * timing.p_high_nom
    mid_break = float(dep["mid_break_fraction"]) * timing.p_mid_nom
    v_closed = float(dep["valve_closed_pct"])
    break_confirm = int(dep["break_confirm_s"])
    min_dep_s = int(timing.min_depress_elapsed_s)

    seen_high = False
    t_high_s: int | None = None
    seen_ramp = False
    t_ramp_s: int | None = None
    seen_mid = False
    t_mid_s: int | None = None
    break_run = 0

    dep_s: int | None = None
    dep_reason = "not_detected"
    for s in range(len(scan_ticks)):
        if p_ok[s]:
            pv = float(p_scan[s])
            if not seen_high and pv >= high_thresh:
                seen_high = True
                t_high_s = s
            if seen_high and not seen_ramp and t_high_s is not None and s >= (t_high_s + ramp_min_off) and pv < ramp_thresh:
                seen_ramp = True
                t_ramp_s = s
            if seen_ramp and not seen_mid and (mid_lower <= pv <= mid_upper):
                seen_mid = True
                t_mid_s = s

            if s >= min_dep_s:
                if pv < timing.p_anchor_nom:
                    dep_s = s
                    dep_reason = "proxy_below_anchor"
                    break
                if seen_mid and pv < mid_break and v_ok[s] and float(v_scan[s]) <= v_closed:
                    break_run += 1
                    if break_run >= break_confirm:
                        dep_s = s
                        dep_reason = "mid_break_valve_closed"
                        break
                else:
                    break_run = 0
        else:
            break_run = 0

    # Early window: [t_cure_start, t_depress_start) (or [t_cure_start, min(channel_end, t_cure_start + early_max_s)])
    if dep_s is None:
        early_end_t = min(channel_end, float(t_cure_start) + float(early_max_s))
        early_samples = _extract_fresh_samples(
            temp_t, temp_v, float(t_cure_start), float(t_cure_start), early_end_t, right_inclusive=True
        )
        # Interpolated trace for completed fit reference (strictly within early window)
        early_grid = float(t_cure_start) + np.arange(0, early_max_s + 1, dtype=np.float64)
        e_lo = max(0, int(np.searchsorted(temp_t, t_cure_start - max_hold, side="left")))
        e_hi = int(np.searchsorted(temp_t, early_end_t, side="right"))
        early_interp = _bounded_linear_interp(temp_t[e_lo:e_hi], temp_v[e_lo:e_hi], early_grid, max_hold)
        early_interp[early_grid > early_end_t] = np.nan
        return CausalCycleTrace(
            cycle_idx=int(cycle_idx),
            t_cure_start=float(t_cure_start),
            depress_detected=False,
            t_depress_start=None,
            depress_rel_s=None,
            depress_reason=dep_reason,
            t_bump_tau=None,
            t_vac_tau=None,
            tail_end_tau=None,
            t_tail_end=None,
            tail_stop_reason="depress_not_detected",
            t_pre_temp_c=float("nan"),
            t_pre_age_s=float("inf"),
            early_samples=early_samples,
            tail_samples=(),
            early_interp_trace=early_interp,
            tail_temp_interp=np.full(tail_max_tau + 1, np.nan, dtype=np.float64),
            tail_delta_interp=np.full(tail_max_tau + 1, np.nan, dtype=np.float64),
            early_max_gap_s=_max_sample_gap(t_cure_start, early_end_t, early_samples),
            tail_max_gap_s=float("nan"),
            tail_phase_by_tau=(),
        )

    t_dep = float(t_cure_start) + float(dep_s)
    early_samples = _extract_fresh_samples(
        temp_t, temp_v, float(t_cure_start), float(t_cure_start), t_dep, right_inclusive=False
    )
    early_grid = float(t_cure_start) + np.arange(0, early_max_s + 1, dtype=np.float64)
    e_lo = max(0, int(np.searchsorted(temp_t, t_cure_start - max_hold, side="left")))
    e_hi = int(np.searchsorted(temp_t, t_dep, side="left"))
    early_interp = _bounded_linear_interp(temp_t[e_lo:e_hi], temp_v[e_lo:e_hi], early_grid, max_hold)
    early_interp[early_grid >= t_dep] = np.nan

    # Pre-depressurization temperature baseline T_pre strictly from samples <= t_dep.
    pre_win = float(tail_cfg["pre_window_sec"])
    pre_lo = int(np.searchsorted(temp_t, t_dep - pre_win, side="left"))
    pre_hi = int(np.searchsorted(temp_t, t_dep, side="right"))
    pre_vals = temp_v[pre_lo:pre_hi]
    pre_ts = temp_t[pre_lo:pre_hi]
    fin_pre = np.isfinite(pre_vals)
    if np.any(fin_pre):
        t_pre_temp_c = float(np.median(pre_vals[fin_pre]))
        t_pre_age_s = float(t_dep - float(pre_ts[fin_pre][-1]))
    else:
        prev_idx = int(np.searchsorted(temp_t, t_dep, side="right")) - 1
        if prev_idx >= 0 and (t_dep - float(temp_t[prev_idx])) <= max_hold and math.isfinite(float(temp_v[prev_idx])):
            t_pre_temp_c = float(temp_v[prev_idx])
            t_pre_age_s = float(t_dep - float(temp_t[prev_idx]))
        else:
            t_pre_temp_c = float("nan")
            t_pre_age_s = float("inf")

    # Causal tail scan: [t_dep, t_tail_end] covering P4A -> B -> P4B while blocking next-tire bleed.
    avail_tail = max(0, min(tail_max_tau, int(math.floor(channel_end - t_dep))))
    tail_ticks = t_dep + np.arange(0, avail_tail + 1, dtype=np.float64)
    p_tail, pt_ok = _zoh_with_ttl(proxy_t, proxy_v, tail_ticks, proxy_hold)
    v_tail, vt_ok = _zoh_with_ttl(valve_t, valve_v, tail_ticks, max_hold)

    bump_min_tau = int(dep["bump_min_tau_s"])
    p_low_thresh = float(dep["p_low_ratio"]) * timing.p_high_nom
    v_lift = float(dep["valve_lift_pct"])
    vac_delay = int(dep["bump_close_vac_delay_s"])
    vac_max_delay = int(dep["bump_close_max_delay_s"])
    next_shape_vac_off = int(dep["next_shape_min_vac_offset_s"])
    next_shape_fallback = int(dep["next_shape_fallback_tau_s"])
    next_shape_v = float(dep["next_shape_valve_ratio"]) * timing.v_shape_nom
    p4b_cap = int(tail_cfg["p4b_max_duration_s"])
    no_bump_cap = int(tail_cfg["no_bump_max_tau_s"])

    state = "P4A"
    seen_v_closed = False
    seen_p_low = False
    t_bump_tau: int | None = None
    v_close_tau: int | None = None
    t_vac_tau: int | None = None
    stop_reason = "hard_tail_cap"
    tail_phases: list[str] = []

    for tau in range(len(tail_ticks)):
        pv_ok = bool(pt_ok[tau])
        pv = float(p_tail[tau]) if pv_ok else float("nan")
        vv_ok = bool(vt_ok[tau])
        vv = float(v_tail[tau]) if vv_ok else float("nan")

        if tau >= bump_min_tau and pv_ok and pv <= p_low_thresh:
            seen_p_low = True

        # Check causal termination triggers BEFORE accepting tick tau into the current cycle.
        if tau >= bump_min_tau and seen_p_low and pv_ok and pv >= timing.p_anchor_nom:
            stop_reason = "next_pressure_rise"
            break
        if state == "P4B" and t_vac_tau is not None and tau >= (t_vac_tau + next_shape_vac_off) and vv_ok and vv >= next_shape_v:
            stop_reason = "next_shaping_valve"
            break
        if tau >= next_shape_fallback and vv_ok and vv >= next_shape_v:
            stop_reason = "next_shaping_valve_fallback"
            break
        if state == "P4B" and t_vac_tau is not None and (tau - t_vac_tau) > p4b_cap:
            stop_reason = "p4b_duration_cap"
            break
        if state == "P4A" and tau > no_bump_cap:
            stop_reason = "no_bump_cap"
            break

        # Advance causal tail phase state machine.
        if state == "P4A":
            if vv_ok and vv <= v_closed:
                seen_v_closed = True
            if tau >= bump_min_tau and seen_p_low and seen_v_closed and vv_ok and vv >= v_lift:
                state = "B"
                t_bump_tau = tau
        elif state == "B":
            if t_bump_tau is not None and tau > t_bump_tau and v_close_tau is None and vv_ok and vv <= v_closed:
                v_close_tau = tau
            if v_close_tau is not None:
                delay = tau - v_close_tau
                if (delay >= vac_delay and (not pv_ok or pv <= p_low_thresh)) or delay >= vac_max_delay:
                    state = "P4B"
                    t_vac_tau = tau

        tail_phases.append(state)

    if not tail_phases:
        tail_end_tau = 0
        tail_phases = ["P4A"]
    else:
        tail_end_tau = len(tail_phases) - 1
    if stop_reason == "hard_tail_cap" and avail_tail < tail_max_tau:
        stop_reason = "channel_end"
        t_tail_end = min(channel_end, t_dep + float(tail_max_tau))
    else:
        t_tail_end = t_dep + float(tail_end_tau)

    # Fresh real temperature observations strictly inside [t_dep, t_tail_end].
    tail_samples = _extract_fresh_samples(
        temp_t, temp_v, t_dep, t_dep, t_tail_end, right_inclusive=True
    )

    # Completed-cycle interpolated tail trace (ONLY used after cycle completion as past history).
    tail_grid = t_dep + np.arange(0, tail_max_tau + 1, dtype=np.float64)
    # Include latest real sample <= t_dep (within max_hold) so tau=0..first_tail_sample interpolates cleanly
    # ONLY when the cycle has already completed (and strictly <= t_tail_end, NEVER peeking past t_tail_end!).
    t_lo = max(0, int(np.searchsorted(temp_t, t_dep - max_hold, side="left")))
    t_hi = int(np.searchsorted(temp_t, t_tail_end, side="right"))
    tail_temp_interp = _bounded_linear_interp(temp_t[t_lo:t_hi], temp_v[t_lo:t_hi], tail_grid, max_hold)
    tail_temp_interp[tail_grid > t_tail_end] = np.nan
    if math.isfinite(t_pre_temp_c):
        tail_delta_interp = tail_temp_interp - t_pre_temp_c
    else:
        tail_delta_interp = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)

    return CausalCycleTrace(
        cycle_idx=int(cycle_idx),
        t_cure_start=float(t_cure_start),
        depress_detected=True,
        t_depress_start=t_dep,
        depress_rel_s=float(dep_s),
        depress_reason=dep_reason,
        t_bump_tau=t_bump_tau,
        t_vac_tau=t_vac_tau,
        tail_end_tau=tail_end_tau,
        t_tail_end=t_tail_end,
        tail_stop_reason=stop_reason,
        t_pre_temp_c=t_pre_temp_c,
        t_pre_age_s=t_pre_age_s,
        early_samples=early_samples,
        tail_samples=tail_samples,
        early_interp_trace=early_interp,
        tail_temp_interp=tail_temp_interp,
        tail_delta_interp=tail_delta_interp,
        early_max_gap_s=_max_sample_gap(t_cure_start, t_dep, early_samples),
        tail_max_gap_s=_max_sample_gap(t_dep, t_tail_end, tail_samples),
        tail_phase_by_tau=tuple(tail_phases),
    )


def _confirm_fresh_sample_scores(
    samples: Sequence[FreshSample],
    raw_scores: Sequence[float],
    *,
    min_samples: int,
    min_span_s: float,
    max_gap_sec: float,
) -> tuple[np.ndarray, bool, float]:
    """Causal fresh-sample confirmation with zero ZOH repeat-voting.

    At each fresh sample j, evaluates the maximum over contiguous start indices i < j
    of min(raw_scores[i : j + 1]) subject to:
      - j - i + 1 >= min_samples distinct timestamps
      - samples[j].t_sec - samples[i].t_sec >= min_span_s
      - no inter-sample gap > max_gap_sec and no non-finite score in [i, j].
    """
    n = len(samples)
    confirmed = np.full(n, np.nan, dtype=np.float64)
    if n < min_samples:
        return confirmed, False, float("nan")

    run_start = 0
    for j in range(n):
        sc_j = float(raw_scores[j])
        if not math.isfinite(sc_j):
            run_start = j + 1
            continue
        if j > run_start and (samples[j].t_sec - samples[j - 1].t_sec) > float(max_gap_sec):
            run_start = j

        if (j - run_start + 1) < min_samples:
            continue

        # Because min(raw_scores[i : j+1]) is non-decreasing in i, the largest qualifying i attains the max.
        best_i = -1
        for i in range(j - min_samples + 1, run_start - 1, -1):
            if (samples[j].t_sec - samples[i].t_sec) >= float(min_span_s) and samples[j].t_sec > samples[i].t_sec:
                best_i = i
                break
        if best_i >= 0:
            confirmed[j] = float(min(raw_scores[best_i : j + 1]))

    fin = np.isfinite(confirmed)
    scorable = bool(fin.any())
    cycle_score = float(np.max(confirmed[fin])) if scorable else float("nan")
    return confirmed, scorable, cycle_score


def fit_early_reference(
    fit_traces: Sequence[CausalCycleTrace],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit per-second early curing temperature reference curves strictly on fit cycles."""
    det = cfg["detector"]
    early_cfg = det["early"]
    max_s = int(early_cfg["max_horizon_s"])
    min_frac = float(early_cfg["min_fit_support_frac"])
    upper_q = float(early_cfg["upper_scale_quantile"])
    mad_factor = float(det["mad_scale_factor"])
    scale_floor = float(det["scale_floor_c"])

    n_cycles = len(fit_traces)
    if n_cycles == 0:
        raise ValueError("Cannot fit early reference on empty trace list")

    mat = np.vstack([tr.early_interp_trace[: max_s + 1] for tr in fit_traces])
    med = np.full(max_s + 1, np.nan, dtype=np.float64)
    scale = np.full(max_s + 1, np.nan, dtype=np.float64)
    counts = np.zeros(max_s + 1, dtype=np.int64)
    min_count = max(3, int(math.ceil(min_frac * n_cycles)))

    last_supported = 0
    for s in range(max_s + 1):
        col = mat[:, s]
        fin = col[np.isfinite(col)]
        counts[s] = len(fin)
        if len(fin) >= min_count:
            m = float(np.median(fin))
            mad = mad_factor * float(np.median(np.abs(fin - m)))
            q_hi = float(np.quantile(fin, upper_q))
            med[s] = m
            scale[s] = max(q_hi - m, mad, scale_floor)
            last_supported = s

    return {
        "max_horizon_s": max_s,
        "last_supported_s": int(last_supported),
        "fit_median": med,
        "fit_upper_scale": scale,
        "fit_valid_counts": counts,
    }


def score_early_branch(
    trace: CausalCycleTrace,
    early_ref: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    proxy_t: np.ndarray | None = None,
    proxy_v: np.ndarray | None = None,
    timing: NominalTimingParams | None = None,
    threshold: float | None = None,
) -> BranchDecision:
    """Evaluate causal early curing upper-temperature exceedance without repeat-sample voting."""
    det = cfg["detector"]
    min_samples = int(det["min_confirm_samples"])
    min_span_s = float(det["min_confirm_span_s"])
    max_gap = float(det["max_hold_sec"])

    fit_med = np.asarray(early_ref["fit_median"], dtype=np.float64)
    fit_scale = np.asarray(early_ref["fit_upper_scale"], dtype=np.float64)
    last_sup = int(early_ref["last_supported_s"])

    samples = trace.early_samples
    raw_scores: list[float] = []
    for item in samples:
        s_lookup = min(max(0.0, item.rel_s), float(last_sup))
        m = _interp_on_1s_grid(s_lookup, fit_med)
        sc = _interp_on_1s_grid(s_lookup, fit_scale)
        if math.isfinite(m) and math.isfinite(sc) and sc > 0.0:
            raw_scores.append(max(0.0, (item.val - m) / sc))
        else:
            raw_scores.append(float("nan"))

    confirmed, scorable, cycle_score = _confirm_fresh_sample_scores(
        samples,
        raw_scores,
        min_samples=min_samples,
        min_span_s=min_span_s,
        max_gap_sec=max_gap,
    )

    hit_idx: int | None = None
    if threshold is not None and scorable:
        hits = np.flatnonzero(np.isfinite(confirmed) & (confirmed > float(threshold)))
        if len(hits) > 0:
            hit_idx = int(hits[0])

    if hit_idx is not None:
        hit_sample = samples[hit_idx]
        phase = _resolve_early_phase(trace, hit_sample.rel_s, proxy_t, proxy_v, timing, cfg)
        rel_dep = (
            float(hit_sample.t_sec - trace.t_depress_start)
            if trace.t_depress_start is not None
            else None
        )
        return BranchDecision(
            scorable=True,
            alarm=True,
            first_alarm_t_sec=float(hit_sample.t_sec),
            first_alarm_rel_cure_s=float(hit_sample.rel_s),
            first_alarm_rel_dep_s=rel_dep,
            trigger_phase=phase,
            trigger_signal="early_temp_heat",
            cycle_score=cycle_score,
            threshold=threshold,
            fresh_samples_in_window=len(samples),
            fresh_samples_until_alarm=hit_idx + 1,
            miss_or_unscorable_reason="",
        )

    reason = ""
    if not scorable:
        reason = "insufficient_fresh_early_temp_samples"
    elif threshold is not None:
        reason = f"early_score_{cycle_score:.3f}_le_{float(threshold):.3f}"
    return BranchDecision(
        scorable=scorable,
        alarm=False,
        first_alarm_t_sec=None,
        first_alarm_rel_cure_s=None,
        first_alarm_rel_dep_s=None,
        trigger_phase="none",
        trigger_signal="none",
        cycle_score=cycle_score,
        threshold=threshold,
        fresh_samples_in_window=len(samples),
        fresh_samples_until_alarm=None,
        miss_or_unscorable_reason=reason,
    )


def _resolve_early_phase(
    trace: CausalCycleTrace,
    rel_s: float,
    proxy_t: np.ndarray | None,
    proxy_v: np.ndarray | None,
    timing: NominalTimingParams | None,
    cfg: Mapping[str, Any],
) -> str:
    """Resolve causal curing sub-phase (P1/P2A/P2B/P3A/P3B) using only data <= t_cure_start + rel_s."""
    if proxy_t is None or proxy_v is None or timing is None:
        return "early_cure"
    dep = cfg["detector"]["depress_onset"]
    proxy_hold = float(cfg["detector"]["proxy_max_hold_sec"])
    end_s = max(0, int(math.floor(rel_s)))
    ticks = trace.t_cure_start + np.arange(0, end_s + 1, dtype=np.float64)
    p_vals, p_ok = _zoh_with_ttl(proxy_t, proxy_v, ticks, proxy_hold)
    high_thresh = float(dep["high_on_ratio"]) * timing.p_high_nom
    ramp_thresh = float(dep["ramp_drop_ratio"]) * timing.p_high_nom
    ramp_min_off = int(dep["ramp_min_offset_s"])
    mid_upper = timing.p_mid_nom + float(dep["mid_band_margin"]) * timing.p_high_nom
    mid_lower = float(dep["mid_min_ratio"]) * timing.p_high_nom

    t_high_s: int | None = None
    t_ramp_s: int | None = None
    t_mid_s: int | None = None
    for s in range(len(ticks)):
        if not p_ok[s]:
            continue
        pv = float(p_vals[s])
        if t_high_s is None and pv >= high_thresh:
            t_high_s = s
        if t_high_s is not None and t_ramp_s is None and s >= (t_high_s + ramp_min_off) and pv < ramp_thresh:
            t_ramp_s = s
        if t_ramp_s is not None and t_mid_s is None and (mid_lower <= pv <= mid_upper):
            t_mid_s = s
    return _causal_cure_phase(rel_s, t_high_s, t_ramp_s, t_mid_s)


def _recent_tail_reference(
    history: Sequence[Mapping[str, Any]],
    current_t_cure_start: float,
    tail_max_tau: int,
    *,
    history_k: int,
    min_hist: int,
    fallback_temp_med: np.ndarray | None = None,
    fallback_delta_med: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal per-tau recent medians from strictly completed prior cycles."""
    completed = [
        item for item in history if float(item["t_tail_end"]) <= float(current_t_cure_start)
    ]
    ref_t = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)
    ref_d = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)

    if completed:
        t_mat = np.vstack([np.asarray(item["tail_temp"], dtype=np.float64) for item in completed])
        d_mat = np.vstack([np.asarray(item["tail_delta"], dtype=np.float64) for item in completed])
        for tau in range(tail_max_tau + 1):
            t_col = t_mat[:, tau]
            t_fin = t_col[np.isfinite(t_col)]
            if len(t_fin) >= min_hist:
                ref_t[tau] = float(np.median(t_fin[-history_k:]))
            d_col = d_mat[:, tau]
            d_fin = d_col[np.isfinite(d_col)]
            if len(d_fin) >= min_hist:
                ref_d[tau] = float(np.median(d_fin[-history_k:]))

    if fallback_temp_med is not None:
        miss_t = ~np.isfinite(ref_t)
        ref_t[miss_t] = fallback_temp_med[miss_t]
    if fallback_delta_med is not None:
        miss_d = ~np.isfinite(ref_d)
        ref_d[miss_d] = fallback_delta_med[miss_d]
    return ref_t, ref_d


def _score_tail_cycle_channels(
    trace: CausalCycleTrace,
    ref_t: np.ndarray,
    ref_d: np.ndarray,
    tail_ref: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute per-sample standardized directional confirmed scores for both tail features."""
    det = cfg["detector"]
    min_samples = int(det["min_confirm_samples"])
    min_span_s = float(det["min_confirm_span_s"])
    max_gap = float(det["max_hold_sec"])

    supported_mask = np.asarray(tail_ref["supported_mask"], dtype=bool)
    res_t_med = np.asarray(tail_ref["res_temp_median"], dtype=np.float64)
    res_t_scale = np.asarray(tail_ref["res_temp_scale"], dtype=np.float64)
    res_d_med = np.asarray(tail_ref["res_delta_median"], dtype=np.float64)
    res_d_scale = np.asarray(tail_ref["res_delta_scale"], dtype=np.float64)
    norm_t = float(tail_ref.get("norm_temp_q", 1.0))
    norm_d = float(tail_ref.get("norm_delta_q", 1.0))

    max_supported_tau = int(tail_ref["max_supported_tau"])
    samples = trace.tail_samples
    n = len(samples)

    z_t_pos = [float("nan")] * n
    z_t_neg = [float("nan")] * n
    z_d_pos = [float("nan")] * n
    z_d_neg = [float("nan")] * n

    for idx, item in enumerate(samples):
        tau_s = float(item.rel_s)
        if tau_s < 0.0 or tau_s > float(max_supported_tau):
            continue
        tau_lo = int(math.floor(tau_s))
        tau_hi = min(tau_lo + 1, len(supported_mask) - 1)
        if not (supported_mask[tau_lo] or supported_mask[tau_hi]):
            continue

        mu_t = _interp_on_1s_grid(tau_s, ref_t)
        m_rt = _interp_on_1s_grid(tau_s, res_t_med)
        s_rt = _interp_on_1s_grid(tau_s, res_t_scale)
        if math.isfinite(mu_t) and math.isfinite(m_rt) and math.isfinite(s_rt) and s_rt > 0.0:
            zt = ((item.val - mu_t) - m_rt) / s_rt
            z_t_pos[idx] = max(0.0, zt)
            z_t_neg[idx] = max(0.0, -zt)

        if math.isfinite(trace.t_pre_temp_c):
            delta_val = item.val - trace.t_pre_temp_c
            mu_d = _interp_on_1s_grid(tau_s, ref_d)
            m_rd = _interp_on_1s_grid(tau_s, res_d_med)
            s_rd = _interp_on_1s_grid(tau_s, res_d_scale)
            if math.isfinite(mu_d) and math.isfinite(m_rd) and math.isfinite(s_rd) and s_rd > 0.0:
                zd = ((delta_val - mu_d) - m_rd) / s_rd
                z_d_pos[idx] = max(0.0, zd)
                z_d_neg[idx] = max(0.0, -zd)

    c_tp, ok_tp, sc_tp = _confirm_fresh_sample_scores(
        samples, z_t_pos, min_samples=min_samples, min_span_s=min_span_s, max_gap_sec=max_gap
    )
    c_tn, ok_tn, sc_tn = _confirm_fresh_sample_scores(
        samples, z_t_neg, min_samples=min_samples, min_span_s=min_span_s, max_gap_sec=max_gap
    )
    c_dp, ok_dp, sc_dp = _confirm_fresh_sample_scores(
        samples, z_d_pos, min_samples=min_samples, min_span_s=min_span_s, max_gap_sec=max_gap
    )
    c_dn, ok_dn, sc_dn = _confirm_fresh_sample_scores(
        samples, z_d_neg, min_samples=min_samples, min_span_s=min_span_s, max_gap_sec=max_gap
    )

    channels = {
        "tail_traj_heat": c_tp / norm_t,
        "tail_traj_cool": c_tn / norm_t,
        "tail_delta_heat": c_dp / norm_d,
        "tail_delta_cool": c_dn / norm_d,
    }
    raw_t_score = float(np.nanmax([sc_tp, sc_tn])) if (ok_tp or ok_tn) else float("nan")
    raw_d_score = float(np.nanmax([sc_dp, sc_dn])) if (ok_dp or ok_dn) else float("nan")

    combined_per_sample = np.full(n, np.nan, dtype=np.float64)
    signal_per_sample = ["none"] * n
    for j in range(n):
        best_val = float("-inf")
        best_names: list[str] = []
        for cname, arr in channels.items():
            v = float(arr[j])
            if not math.isfinite(v):
                continue
            if v > best_val + 1e-12:
                best_val = v
                best_names = [cname]
            elif abs(v - best_val) <= 1e-12:
                best_names.append(cname)
        if math.isfinite(best_val):
            combined_per_sample[j] = best_val
            signal_per_sample[j] = "+".join(best_names)

    fin = np.isfinite(combined_per_sample)
    scorable = bool(fin.any())
    cycle_score = float(np.max(combined_per_sample[fin])) if scorable else float("nan")
    return {
        "confirmed": combined_per_sample,
        "signals": signal_per_sample,
        "scorable": scorable,
        "cycle_score": cycle_score,
        "raw_temp_score": raw_t_score,
        "raw_delta_score": raw_d_score,
    }


def _tail_phase_at_sample(trace: CausalCycleTrace, rel_dep_s: float) -> str:
    """Map tail sample relative time tau to causal tail phase (P4A / B / P4B)."""
    if not trace.tail_phase_by_tau:
        return "tail"
    idx = min(max(0, int(math.floor(rel_dep_s))), len(trace.tail_phase_by_tau) - 1)
    return str(trace.tail_phase_by_tau[idx])


def fit_tail_reference(
    fit_traces: Sequence[CausalCycleTrace],
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit depressurization-aligned rolling residual scales and feature normalizers strictly on fit."""
    det = cfg["detector"]
    tail_cfg = det["tail"]
    tail_max_tau = int(tail_cfg["tail_max_tau_s"])
    hist_k = int(tail_cfg["history_k"])
    min_hist = int(tail_cfg["history_min_cycles"])
    max_buf = int(tail_cfg["history_max_buffer"])
    min_frac = float(tail_cfg["min_fit_support_frac"])
    norm_q = float(tail_cfg["feature_norm_quantile"])
    mad_factor = float(det["mad_scale_factor"])
    scale_floor = float(det["scale_floor_c"])

    valid_fit = [tr for tr in fit_traces if tr.depress_detected and tr.t_tail_end is not None]
    if len(valid_fit) < min_hist + 2:
        raise ValueError(f"Insufficient valid fit cycles for tail model: {len(valid_fit)}")

    # 1. Fit-period static fallback curves and support mask.
    t_stack = np.vstack([tr.tail_temp_interp[: tail_max_tau + 1] for tr in valid_fit])
    d_stack = np.vstack([tr.tail_delta_interp[: tail_max_tau + 1] for tr in valid_fit])
    min_count = max(min_hist, int(math.ceil(min_frac * len(valid_fit))))

    fit_temp_med = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)
    fit_delta_med = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)
    supported_mask = np.zeros(tail_max_tau + 1, dtype=bool)
    fit_counts = np.zeros(tail_max_tau + 1, dtype=np.int64)

    for tau in range(tail_max_tau + 1):
        t_fin = t_stack[:, tau][np.isfinite(t_stack[:, tau])]
        d_fin = d_stack[:, tau][np.isfinite(d_stack[:, tau])]
        fit_counts[tau] = min(len(t_fin), len(d_fin))
        if len(t_fin) >= min_count:
            fit_temp_med[tau] = float(np.median(t_fin))
        if len(d_fin) >= min_count:
            fit_delta_med[tau] = float(np.median(d_fin))
        if len(t_fin) >= min_count and len(d_fin) >= min_count:
            supported_mask[tau] = True

    sup_indices = np.flatnonzero(supported_mask)
    if len(sup_indices) == 0:
        raise ValueError("No supported tail offsets found in fit split")
    max_supported_tau = int(sup_indices[-1])

    # 2. Strictly causal forward rolling pass on fit to collect residual distributions.
    buffer: deque[dict[str, Any]] = deque(maxlen=max_buf)
    res_t_rows: list[np.ndarray] = []
    res_d_rows: list[np.ndarray] = []
    fit_rolling_refs: list[tuple[CausalCycleTrace, np.ndarray, np.ndarray]] = []

    for tr in valid_fit:
        ref_t, ref_d = _recent_tail_reference(
            buffer,
            tr.t_cure_start,
            tail_max_tau,
            history_k=hist_k,
            min_hist=min_hist,
            fallback_temp_med=None,
            fallback_delta_med=None,
        )
        # Only include offsets with >= min_hist causal recent predecessors in residual estimation.
        rt = tr.tail_temp_interp[: tail_max_tau + 1] - ref_t
        rd = tr.tail_delta_interp[: tail_max_tau + 1] - ref_d
        res_t_rows.append(rt)
        res_d_rows.append(rd)
        # Keep fallback-filled reference for pass-2 feature normalization on fit.
        ref_t_full = np.where(np.isfinite(ref_t), ref_t, fit_temp_med)
        ref_d_full = np.where(np.isfinite(ref_d), ref_d, fit_delta_med)
        fit_rolling_refs.append((tr, ref_t_full, ref_d_full))

        buffer.append(
            {
                "t_tail_end": float(tr.t_tail_end),
                "tail_temp": tr.tail_temp_interp[: tail_max_tau + 1].copy(),
                "tail_delta": tr.tail_delta_interp[: tail_max_tau + 1].copy(),
            }
        )

    rt_mat = np.vstack(res_t_rows)
    rd_mat = np.vstack(res_d_rows)
    res_t_med = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)
    res_t_scale = np.full(tail_max_tau + 1, scale_floor, dtype=np.float64)
    res_d_med = np.full(tail_max_tau + 1, np.nan, dtype=np.float64)
    res_d_scale = np.full(tail_max_tau + 1, scale_floor, dtype=np.float64)

    for tau in range(tail_max_tau + 1):
        if not supported_mask[tau]:
            continue
        ct = rt_mat[:, tau]
        ft = ct[np.isfinite(ct)]
        if len(ft) >= min_hist:
            mt = float(np.median(ft))
            st = max(mad_factor * float(np.median(np.abs(ft - mt))), scale_floor)
            res_t_med[tau] = mt
            res_t_scale[tau] = st
        else:
            res_t_med[tau] = 0.0
            res_t_scale[tau] = scale_floor

        cd = rd_mat[:, tau]
        fd = cd[np.isfinite(cd)]
        if len(fd) >= min_hist:
            md = float(np.median(fd))
            sd = max(mad_factor * float(np.median(np.abs(fd - md))), scale_floor)
            res_d_med[tau] = md
            res_d_scale[tau] = sd
        else:
            res_d_med[tau] = 0.0
            res_d_scale[tau] = scale_floor

    # 3. Compute fit-split feature tail quantiles to equalize traj vs delta scales (strictly on fit).
    prelim_ref: dict[str, Any] = {
        "tail_max_tau_s": tail_max_tau,
        "max_supported_tau": max_supported_tau,
        "supported_mask": supported_mask,
        "fit_valid_counts": fit_counts,
        "fit_temp_median": fit_temp_med,
        "fit_delta_median": fit_delta_med,
        "res_temp_median": res_t_med,
        "res_temp_scale": res_t_scale,
        "res_delta_median": res_d_med,
        "res_delta_scale": res_d_scale,
        "norm_temp_q": 1.0,
        "norm_delta_q": 1.0,
    }
    raw_t_scores: list[float] = []
    raw_d_scores: list[float] = []
    # Skip initial min_hist warmup cycles when estimating steady rolling score quantiles.
    for idx_c, (tr, ref_t_full, ref_d_full) in enumerate(fit_rolling_refs):
        if idx_c < min_hist:
            continue
        scored = _score_tail_cycle_channels(tr, ref_t_full, ref_d_full, prelim_ref, cfg)
        if math.isfinite(scored["raw_temp_score"]):
            raw_t_scores.append(float(scored["raw_temp_score"]))
        if math.isfinite(scored["raw_delta_score"]):
            raw_d_scores.append(float(scored["raw_delta_score"]))

    norm_t = max(float(np.quantile(raw_t_scores, norm_q)) if raw_t_scores else 1.0, 1.0)
    norm_d = max(float(np.quantile(raw_d_scores, norm_q)) if raw_d_scores else 1.0, 1.0)
    prelim_ref["norm_temp_q"] = norm_t
    prelim_ref["norm_delta_q"] = norm_d

    fit_tail_history = [
        {
            "t_tail_end": float(item["t_tail_end"]),
            "tail_temp": item["tail_temp"].tolist(),
            "tail_delta": item["tail_delta"].tolist(),
        }
        for item in buffer
    ]
    return prelim_ref, fit_tail_history


def replay_tail_branch(
    traces: Sequence[CausalCycleTrace],
    tail_ref: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    threshold: float | None = None,
    initial_history: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[BranchDecision], list[dict[str, Any]]]:
    """Chronologically replay the unified tail detector without labels or future information."""
    tail_cfg = cfg["detector"]["tail"]
    tail_max_tau = int(tail_cfg["tail_max_tau_s"])
    hist_k = int(tail_cfg["history_k"])
    min_hist = int(tail_cfg["history_min_cycles"])
    max_buf = int(tail_cfg["history_max_buffer"])

    fit_temp_med = np.asarray(tail_ref["fit_temp_median"], dtype=np.float64)
    fit_delta_med = np.asarray(tail_ref["fit_delta_median"], dtype=np.float64)

    buffer: deque[dict[str, Any]] = deque(maxlen=max_buf)
    for item in initial_history:
        buffer.append(
            {
                "t_tail_end": float(item["t_tail_end"]),
                "tail_temp": np.asarray(item["tail_temp"], dtype=np.float64),
                "tail_delta": np.asarray(item["tail_delta"], dtype=np.float64),
            }
        )

    decisions: list[BranchDecision] = []
    for tr in traces:
        if not tr.depress_detected or tr.t_depress_start is None or tr.t_tail_end is None:
            decisions.append(
                BranchDecision(
                    scorable=False,
                    alarm=False,
                    first_alarm_t_sec=None,
                    first_alarm_rel_cure_s=None,
                    first_alarm_rel_dep_s=None,
                    trigger_phase="none",
                    trigger_signal="none",
                    cycle_score=float("nan"),
                    threshold=threshold,
                    fresh_samples_in_window=len(tr.tail_samples),
                    fresh_samples_until_alarm=None,
                    miss_or_unscorable_reason="depress_start_not_detected",
                )
            )
            continue

        ref_t, ref_d = _recent_tail_reference(
            buffer,
            tr.t_cure_start,
            tail_max_tau,
            history_k=hist_k,
            min_hist=min_hist,
            fallback_temp_med=fit_temp_med,
            fallback_delta_med=fit_delta_med,
        )
        scored = _score_tail_cycle_channels(tr, ref_t, ref_d, tail_ref, cfg)
        confirmed = scored["confirmed"]
        signals = scored["signals"]
        scorable = bool(scored["scorable"])
        cycle_score = float(scored["cycle_score"])

        hit_idx: int | None = None
        if threshold is not None and scorable:
            hits = np.flatnonzero(np.isfinite(confirmed) & (confirmed > float(threshold)))
            if len(hits) > 0:
                hit_idx = int(hits[0])

        if hit_idx is not None:
            hit_sample = tr.tail_samples[hit_idx]
            phase = _tail_phase_at_sample(tr, hit_sample.rel_s)
            decisions.append(
                BranchDecision(
                    scorable=True,
                    alarm=True,
                    first_alarm_t_sec=float(hit_sample.t_sec),
                    first_alarm_rel_cure_s=float(hit_sample.t_sec - tr.t_cure_start),
                    first_alarm_rel_dep_s=float(hit_sample.rel_s),
                    trigger_phase=phase,
                    trigger_signal=str(signals[hit_idx]),
                    cycle_score=cycle_score,
                    threshold=threshold,
                    fresh_samples_in_window=len(tr.tail_samples),
                    fresh_samples_until_alarm=hit_idx + 1,
                    miss_or_unscorable_reason="",
                )
            )
        else:
            reason = ""
            if not scorable:
                reason = "insufficient_fresh_tail_temp_samples"
            elif threshold is not None:
                reason = f"tail_score_{cycle_score:.3f}_le_{float(threshold):.3f}"
            decisions.append(
                BranchDecision(
                    scorable=scorable,
                    alarm=False,
                    first_alarm_t_sec=None,
                    first_alarm_rel_cure_s=None,
                    first_alarm_rel_dep_s=None,
                    trigger_phase="none",
                    trigger_signal="none",
                    cycle_score=cycle_score,
                    threshold=threshold,
                    fresh_samples_in_window=len(tr.tail_samples),
                    fresh_samples_until_alarm=None,
                    miss_or_unscorable_reason=reason,
                )
            )

        # Update causal unlabeled rolling history strictly AFTER scoring this cycle.
        buffer.append(
            {
                "t_tail_end": float(tr.t_tail_end),
                "tail_temp": tr.tail_temp_interp[: tail_max_tau + 1].copy(),
                "tail_delta": tr.tail_delta_interp[: tail_max_tau + 1].copy(),
            }
        )

    final_history = [
        {
            "t_tail_end": float(item["t_tail_end"]),
            "tail_temp": item["tail_temp"].tolist(),
            "tail_delta": item["tail_delta"].tolist(),
        }
        for item in buffer
    ]
    return decisions, final_history


def combine_branch_decisions(
    early: BranchDecision,
    tail: BranchDecision,
) -> BranchDecision:
    """Combine early_only and tail_only via causal earliest-trigger OR rule."""
    scorable = bool(early.scorable or tail.scorable)
    e_thr = early.threshold
    t_thr = tail.threshold

    ratios: list[float] = []
    if early.scorable and math.isfinite(early.cycle_score) and e_thr is not None and e_thr > 0.0:
        ratios.append(early.cycle_score / e_thr)
    if tail.scorable and math.isfinite(tail.cycle_score) and t_thr is not None and t_thr > 0.0:
        ratios.append(tail.cycle_score / t_thr)
    norm_score = float(max(ratios)) if ratios else float("nan")

    chosen: BranchDecision | None = None
    if early.alarm and tail.alarm:
        if early.first_alarm_t_sec is not None and tail.first_alarm_t_sec is not None:
            chosen = early if early.first_alarm_t_sec <= tail.first_alarm_t_sec else tail
        else:
            chosen = early
    elif early.alarm:
        chosen = early
    elif tail.alarm:
        chosen = tail

    total_samples = early.fresh_samples_in_window + tail.fresh_samples_in_window
    if chosen is not None:
        samples_until = (
            chosen.fresh_samples_until_alarm
            if chosen is early
            else (
                early.fresh_samples_in_window + chosen.fresh_samples_until_alarm
                if chosen.fresh_samples_until_alarm is not None
                else None
            )
        )
        return BranchDecision(
            scorable=scorable,
            alarm=True,
            first_alarm_t_sec=chosen.first_alarm_t_sec,
            first_alarm_rel_cure_s=chosen.first_alarm_rel_cure_s,
            first_alarm_rel_dep_s=chosen.first_alarm_rel_dep_s,
            trigger_phase=chosen.trigger_phase,
            trigger_signal=chosen.trigger_signal,
            cycle_score=norm_score,
            threshold=1.0,
            fresh_samples_in_window=total_samples,
            fresh_samples_until_alarm=samples_until,
            miss_or_unscorable_reason="",
        )

    if not scorable:
        reason = f"early:{early.miss_or_unscorable_reason};tail:{tail.miss_or_unscorable_reason}"
    else:
        reason = f"early:{early.miss_or_unscorable_reason};tail:{tail.miss_or_unscorable_reason}"
    return BranchDecision(
        scorable=scorable,
        alarm=False,
        first_alarm_t_sec=None,
        first_alarm_rel_cure_s=None,
        first_alarm_rel_dep_s=None,
        trigger_phase="none",
        trigger_signal="none",
        cycle_score=norm_score,
        threshold=1.0,
        fresh_samples_in_window=total_samples,
        fresh_samples_until_alarm=None,
        miss_or_unscorable_reason=reason,
    )


def _extract_channel_arrays(
    channels: Mapping[str, Any],
    proxy_tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted float64 (t, v) arrays for temp, valve, and timing proxy pressure."""
    for required in (TAG_TEMP, TAG_VALVE, proxy_tag):
        if required not in channels:
            raise KeyError(f"Missing required channel {required!r}")
    temp_df = channels[TAG_TEMP]
    valve_df = channels[TAG_VALVE]
    proxy_df = channels[proxy_tag]
    return (
        temp_df["t_sec"].to_numpy(dtype=np.float64),
        temp_df["val"].to_numpy(dtype=np.float64),
        valve_df["t_sec"].to_numpy(dtype=np.float64),
        valve_df["val"].to_numpy(dtype=np.float64),
        proxy_df["t_sec"].to_numpy(dtype=np.float64),
        proxy_df["val"].to_numpy(dtype=np.float64),
    )


def fit_and_calibrate_machine(
    fit_cycle_ids: np.ndarray,
    fit_starts: np.ndarray,
    fit_ends: np.ndarray,
    fit_targets: np.ndarray,
    cal_cycle_ids: np.ndarray,
    cal_starts: np.ndarray,
    cal_targets: np.ndarray,
    fit_channels: Mapping[str, Any],
    dev_channels: Mapping[str, Any],
    proxy_tag: str,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], list[DualCycleDecisions]]:
    """Fit nominal timing + early/tail references on fit and calibrate thresholds strictly on cal."""
    if int(np.sum(np.asarray(fit_targets, dtype=np.int64) != 0)) > 0:
        raise ValueError("Leakage guard violated: non-normal cycle found in fit split")
    if int(np.sum(np.asarray(cal_targets, dtype=np.int64) != 0)) > 0:
        raise ValueError("Leakage guard violated: non-normal cycle found in cal split")

    ft_t, ft_v, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_channels, proxy_tag)
    dt_t, dt_v, dv_t, dv_v, dp_t, dp_v = _extract_channel_arrays(dev_channels, proxy_tag)

    timing = fit_nominal_timing(fit_starts, fit_ends, fp_t, fp_v, fv_t, fv_v, cfg)

    fit_traces = [
        extract_causal_cycle_trace(
            int(cidx), float(t0), ft_t, ft_v, fv_t, fv_v, fp_t, fp_v, timing, cfg
        )
        for cidx, t0 in zip(fit_cycle_ids, fit_starts, strict=True)
    ]
    early_ref = fit_early_reference(fit_traces, cfg)
    tail_ref, fit_tail_hist = fit_tail_reference(fit_traces, cfg)

    # Extract causal traces for cal strictly from dev_channels (<= cal boundary).
    cal_traces = [
        extract_causal_cycle_trace(
            int(cidx), float(t0), dt_t, dt_v, dv_t, dv_v, dp_t, dp_v, timing, cfg
        )
        for cidx, t0 in zip(cal_cycle_ids, cal_starts, strict=True)
    ]

    cal_early_raw = [
        score_early_branch(tr, early_ref, cfg, proxy_t=dp_t, proxy_v=dp_v, timing=timing, threshold=None)
        for tr in cal_traces
    ]
    cal_tail_raw, cal_tail_hist = replay_tail_branch(
        cal_traces, tail_ref, cfg, threshold=None, initial_history=fit_tail_hist
    )

    q_branch = float(cfg["calibration"]["branch_order_stat_quantile"])
    thr_early, rank_early, n_cal_early = calibrate_order_stat_threshold(
        [d.cycle_score for d in cal_early_raw], q_branch
    )
    thr_tail, rank_tail, n_cal_tail = calibrate_order_stat_threshold(
        [d.cycle_score for d in cal_tail_raw], q_branch
    )

    # Re-evaluate cal with frozen calibrated thresholds for exact cal FP accounting.
    cal_early_final = [
        score_early_branch(
            tr, early_ref, cfg, proxy_t=dp_t, proxy_v=dp_v, timing=timing, threshold=thr_early
        )
        for tr in cal_traces
    ]
    cal_tail_final, _ = replay_tail_branch(
        cal_traces, tail_ref, cfg, threshold=thr_tail, initial_history=fit_tail_hist
    )
    cal_decisions = [
        DualCycleDecisions(
            early=de,
            tail=dt,
            combined=combine_branch_decisions(de, dt),
            trace=tr,
        )
        for de, dt, tr in zip(cal_early_final, cal_tail_final, cal_traces, strict=True)
    ]

    frozen_model = {
        "proxy_tag": str(proxy_tag),
        "timing": timing.to_dict(),
        "early_ref": {
            "max_horizon_s": int(early_ref["max_horizon_s"]),
            "last_supported_s": int(early_ref["last_supported_s"]),
            "fit_median": early_ref["fit_median"].tolist(),
            "fit_upper_scale": early_ref["fit_upper_scale"].tolist(),
            "fit_valid_counts": early_ref["fit_valid_counts"].tolist(),
        },
        "tail_ref": {
            "tail_max_tau_s": int(tail_ref["tail_max_tau_s"]),
            "max_supported_tau": int(tail_ref["max_supported_tau"]),
            "supported_mask": tail_ref["supported_mask"].tolist(),
            "fit_valid_counts": tail_ref["fit_valid_counts"].tolist(),
            "fit_temp_median": tail_ref["fit_temp_median"].tolist(),
            "fit_delta_median": tail_ref["fit_delta_median"].tolist(),
            "res_temp_median": tail_ref["res_temp_median"].tolist(),
            "res_temp_scale": tail_ref["res_temp_scale"].tolist(),
            "res_delta_median": tail_ref["res_delta_median"].tolist(),
            "res_delta_scale": tail_ref["res_delta_scale"].tolist(),
            "norm_temp_q": float(tail_ref["norm_temp_q"]),
            "norm_delta_q": float(tail_ref["norm_delta_q"]),
        },
        "calibration": {
            "branch_order_stat_quantile": q_branch,
            "threshold_early": float(thr_early),
            "cal_rank_early": int(rank_early),
            "cal_scorable_early": int(n_cal_early),
            "threshold_tail": float(thr_tail),
            "cal_rank_tail": int(rank_tail),
            "cal_scorable_tail": int(n_cal_tail),
        },
        "cal_tail_history": cal_tail_hist,
    }
    return frozen_model, cal_decisions


def replay_machine_eval(
    eval_cycle_ids: np.ndarray,
    eval_starts: np.ndarray,
    channels: Mapping[str, Any],
    proxy_tag: str,
    frozen_model: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> list[DualCycleDecisions]:
    """Replay frozen early_only, tail_only, and combined detectors chronologically on eval."""
    t_t, t_v, v_t, v_v, p_t, p_v = _extract_channel_arrays(channels, proxy_tag)
    timing = NominalTimingParams.from_dict(frozen_model["timing"])
    early_ref = frozen_model["early_ref"]
    tail_ref = frozen_model["tail_ref"]
    thr_early = float(frozen_model["calibration"]["threshold_early"])
    thr_tail = float(frozen_model["calibration"]["threshold_tail"])
    init_hist = frozen_model["cal_tail_history"]

    eval_traces = [
        extract_causal_cycle_trace(
            int(cidx), float(t0), t_t, t_v, v_t, v_v, p_t, p_v, timing, cfg
        )
        for cidx, t0 in zip(eval_cycle_ids, eval_starts, strict=True)
    ]

    early_decs = [
        score_early_branch(
            tr, early_ref, cfg, proxy_t=p_t, proxy_v=p_v, timing=timing, threshold=thr_early
        )
        for tr in eval_traces
    ]
    tail_decs, _ = replay_tail_branch(
        eval_traces, tail_ref, cfg, threshold=thr_tail, initial_history=init_hist
    )
    return [
        DualCycleDecisions(
            early=de,
            tail=dt,
            combined=combine_branch_decisions(de, dt),
            trace=tr,
        )
        for de, dt, tr in zip(early_decs, tail_decs, eval_traces, strict=True)
    ]
