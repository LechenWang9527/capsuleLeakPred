"""Causal online detectors, 4D grouped GMM, and CU412 transfer models for CU308."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

STAGE_NAMES: tuple[str, ...] = ("P1", "P2A", "P2B", "P3A", "P3B")
STAGE_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(STAGE_NAMES)}

GMM4D_FEATURE_NAMES: tuple[str, ...] = (
    "temp_high_steady_mean_c",
    "temp_mid_steady_mean_c",
    "valve_high_steady_mean_pct",
    "valve_high_steady_std_pct",
)
GMM4D_GROUPS: tuple[tuple[str, slice], ...] = (
    ("temp", slice(0, 2)),
    ("valve", slice(2, 4)),
)
RIDGE_FEATURE_NAMES: tuple[str, ...] = (
    "t_rel_s",
    "t_rel_s_sq",
    "stage_P1",
    "stage_P2A",
    "stage_P2B",
    "stage_P3A",
    "stage_P3B",
    "temp_prev1_c",
    "temp_prev2_c",
    "dt1_s",
    "dt2_s",
    "valve_prev_pct",
    "fit_temp_median_c",
)


@dataclass(frozen=True)
class InCycleSample:
    """Single real in-cycle temperature observation with its integer-second arrival tick."""

    sample_idx: int
    t_sec: float
    t_rel_sec: float
    arrival_sec: int
    val: float


@dataclass
class CycleTelemetry:
    """Causal 1-second ZOH traces and in-cycle real sample metadata for one curing cycle."""

    cycle_idx: int
    t_start: float
    t_end: float
    duration_sec: float
    horizon_end_s: int
    temp_val: np.ndarray
    temp_valid: np.ndarray
    temp_sample_idx: np.ndarray
    temp_sample_t: np.ndarray
    temp_age: np.ndarray
    valve_val: np.ndarray
    valve_valid: np.ndarray
    valve_sample_idx: np.ndarray
    valve_sample_t: np.ndarray
    valve_age: np.ndarray
    setpoint_val: np.ndarray
    setpoint_valid: np.ndarray
    temp_samples: tuple[InCycleSample, ...]
    temp_sparse_stale_sec: int
    temp_break_stale_sec: int
    valve_sparse_stale_sec: int
    valve_break_stale_sec: int
    temp_gap_before_start_sec: float


@dataclass(frozen=True)
class OnlineDecision:
    """Per-cycle decision emitted by an online or offline detector."""

    scorable: bool
    alarm: bool
    first_alarm_sec: int | None
    trigger_signal: str
    cycle_score: float
    samples_until_alarm: int | None
    cold_start: bool = False
    miss_or_unscorable_reason: str = ""
    fallback_insufficient_history: int = 0
    fallback_valve_invalid: int = 0
    fallback_missing_reference: int = 0
    total_samples_evaluated: int = 0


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


def calibrate_order_stat_threshold(scores: Sequence[float] | np.ndarray, quantile: float) -> tuple[float, int, int]:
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
    """Assign 1-based event IDs to positive cycles sorted by start time using a gap threshold."""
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample latest observation at or before each tick with a maximum hold duration."""
    n_ticks = len(ticks)
    if len(t_arr) == 0:
        return (
            np.full(n_ticks, np.nan, dtype=np.float64),
            np.zeros(n_ticks, dtype=bool),
            np.full(n_ticks, -1, dtype=np.int64),
            np.full(n_ticks, np.nan, dtype=np.float64),
            np.full(n_ticks, np.inf, dtype=np.float64),
        )
    idx = np.searchsorted(t_arr, ticks, side="right") - 1
    has_obs = idx >= 0
    clipped = np.clip(idx, 0, len(t_arr) - 1)
    sample_t = np.where(has_obs, t_arr[clipped], np.nan)
    age = np.where(has_obs, ticks - sample_t, np.inf)
    valid = has_obs & (age <= float(max_hold_sec)) & np.isfinite(v_arr[clipped])
    val = np.where(valid, v_arr[clipped], np.nan)
    sample_idx = np.where(has_obs, idx, -1).astype(np.int64)
    return val, valid, sample_idx, sample_t, age


def extract_cycle_telemetry(
    cycle_idx: int,
    t_start: float,
    t_end: float,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    setpoint_t: np.ndarray,
    setpoint_v: np.ndarray,
    *,
    horizon_s: int,
    max_hold_sec: float,
    setpoint_max_hold_sec: float,
    recording_break_gap_sec: float,
) -> CycleTelemetry:
    """Build causal 1-second replay traces and real in-cycle sample records for one cycle."""
    dur = max(0.0, float(t_end) - float(t_start))
    horizon_end_s = min(int(horizon_s), int(math.floor(dur)))
    ticks = float(t_start) + np.arange(horizon_end_s + 1, dtype=np.float64)

    temp_val, temp_valid, temp_idx, temp_st, temp_age = _zoh_with_ttl(
        temp_t, temp_v, ticks, max_hold_sec
    )
    valve_val, valve_valid, valve_idx, valve_st, valve_age = _zoh_with_ttl(
        valve_t, valve_v, ticks, max_hold_sec
    )
    sp_val, sp_valid, _, _, sp_age = _zoh_with_ttl(
        setpoint_t, setpoint_v, ticks, setpoint_max_hold_sec
    )

    # Separate sparse sampling (deadband hold > 60s while other channels stay active)
    # from recording breaks (cross-channel silence > 60s or gap exceeding break threshold
    # together with concurrent valve silence).
    temp_stale = ~temp_valid
    valve_stale = ~valve_valid
    temp_break_mask = temp_stale & (
        (valve_stale & (sp_age > max_hold_sec))
        | ((temp_age > recording_break_gap_sec) & valve_stale)
    )
    temp_sparse_mask = temp_stale & ~temp_break_mask

    valve_break_mask = valve_stale & (
        (temp_stale & (sp_age > max_hold_sec))
        | ((valve_age > recording_break_gap_sec) & temp_stale)
    )
    valve_sparse_mask = valve_stale & ~valve_break_mask

    # Gap on temperature channel immediately before t_start (purely past).
    prev_pos = int(np.searchsorted(temp_t, t_start, side="right")) - 1
    temp_gap_before = float(t_start - temp_t[prev_pos]) if prev_pos >= 0 else float("inf")

    # All real in-cycle temperature samples arriving within [t_start, t_start + horizon_end_s].
    lo = int(np.searchsorted(temp_t, t_start, side="left"))
    hi = int(np.searchsorted(temp_t, float(t_start) + float(horizon_end_s), side="right"))
    in_cycle: list[InCycleSample] = []
    for raw_idx in range(lo, hi):
        val = float(temp_v[raw_idx])
        if not math.isfinite(val):
            continue
        ts = float(temp_t[raw_idx])
        rel = ts - float(t_start)
        arr_sec = int(math.ceil(rel - 1e-12)) if rel > 0.0 else 0
        if 0 <= arr_sec <= horizon_end_s:
            in_cycle.append(
                InCycleSample(
                    sample_idx=int(raw_idx),
                    t_sec=ts,
                    t_rel_sec=rel,
                    arrival_sec=arr_sec,
                    val=val,
                )
            )

    return CycleTelemetry(
        cycle_idx=int(cycle_idx),
        t_start=float(t_start),
        t_end=float(t_end),
        duration_sec=dur,
        horizon_end_s=horizon_end_s,
        temp_val=temp_val,
        temp_valid=temp_valid,
        temp_sample_idx=temp_idx,
        temp_sample_t=temp_st,
        temp_age=temp_age,
        valve_val=valve_val,
        valve_valid=valve_valid,
        valve_sample_idx=valve_idx,
        valve_sample_t=valve_st,
        valve_age=valve_age,
        setpoint_val=sp_val,
        setpoint_valid=sp_valid,
        temp_samples=tuple(in_cycle),
        temp_sparse_stale_sec=int(temp_sparse_mask.sum()),
        temp_break_stale_sec=int(temp_break_mask.sum()),
        valve_sparse_stale_sec=int(valve_sparse_mask.sum()),
        valve_break_stale_sec=int(valve_break_mask.sum()),
        temp_gap_before_start_sec=temp_gap_before,
    )


def _pad_trace(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    """Pad a per-second trace up to horizon_s + 1 ticks with NaN."""
    out = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    n = min(len(arr), horizon_s + 1)
    out[:n] = arr[:n]
    return out


def _max_contiguous_true(mask: np.ndarray) -> int:
    """Return the maximum consecutive run length of True entries in a boolean array."""
    best = 0
    cur = 0
    for flag in mask:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _count_in_cycle_samples_up_to(samples: Sequence[InCycleSample], sec: int | None) -> int | None:
    """Count distinct real in-cycle temperature samples arrived on or before tick sec."""
    if sec is None:
        return None
    return sum(1 for item in samples if item.arrival_sec <= sec)


# ---------------------------------------------------------------------------
# Method A (Local Online Baseline, Pressure Disabled) & Method B (Early Confirm)
# ---------------------------------------------------------------------------


def fit_online_envelope(
    fit_cycles: Sequence[CycleTelemetry],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit per-second temperature and valve envelopes and medians on fit-period cycles only."""
    horizon_s = int(cfg["replay"]["horizon_s"])
    a_cfg = cfg["method_a"]
    q = float(a_cfg["quantile"])
    heat_buf = float(a_cfg["heat_buffer_c"])
    valve_buf = float(a_cfg["valve_buffer_pp"])
    mad_factor = float(cfg["method_c"]["mad_scale_factor"])

    n_cycles = len(fit_cycles)
    if n_cycles == 0:
        raise ValueError("Cannot fit online envelope on empty cycle list")

    temp_mat = np.full((n_cycles, horizon_s + 1), np.nan, dtype=np.float64)
    valve_mat = np.full((n_cycles, horizon_s + 1), np.nan, dtype=np.float64)
    for row_i, cyc in enumerate(fit_cycles):
        temp_mat[row_i] = _pad_trace(cyc.temp_val, horizon_s)
        valve_mat[row_i] = _pad_trace(cyc.valve_val, horizon_s)

    heat_limit = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    valve_limit = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    fit_temp_median = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    fit_temp_mad = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    temp_valid_counts = np.zeros(horizon_s + 1, dtype=np.int64)
    valve_valid_counts = np.zeros(horizon_s + 1, dtype=np.int64)

    for s in range(horizon_s + 1):
        t_col = temp_mat[:, s]
        t_fin = t_col[np.isfinite(t_col)]
        temp_valid_counts[s] = len(t_fin)
        if len(t_fin) > 0:
            heat_limit[s] = float(np.quantile(t_fin, q)) + heat_buf
            med = float(np.median(t_fin))
            fit_temp_median[s] = med
            fit_temp_mad[s] = mad_factor * float(np.median(np.abs(t_fin - med)))

        v_col = valve_mat[:, s]
        v_fin = v_col[np.isfinite(v_col)]
        valve_valid_counts[s] = len(v_fin)
        if len(v_fin) > 0:
            valve_limit[s] = float(np.quantile(v_fin, q)) + valve_buf

    return {
        "horizon_s": horizon_s,
        "quantile": q,
        "heat_buffer_c": heat_buf,
        "valve_buffer_pp": valve_buf,
        "heat_limit": heat_limit,
        "valve_limit": valve_limit,
        "fit_temp_median": fit_temp_median,
        "fit_temp_mad": fit_temp_mad,
        "temp_valid_counts": temp_valid_counts,
        "valve_valid_counts": valve_valid_counts,
        "pressure_branch_disabled": True,
    }


def _first_consecutive_hit(
    values: np.ndarray,
    valid: np.ndarray,
    limits: np.ndarray,
    start_s: int,
    stop_s: int,
    persistence_s: int,
) -> tuple[int | None, bool, float]:
    """Return first trailing consecutive breach second, scorability, and max excess."""
    n = len(values)
    hi = min(stop_s, n - 1)
    if hi < start_s:
        return None, False, float("nan")
    lim_slice = limits[start_s : hi + 1]
    val_slice = values[start_s : hi + 1]
    valid_slice = valid[start_s : hi + 1] & np.isfinite(lim_slice) & np.isfinite(val_slice)
    scorable = _max_contiguous_true(valid_slice) >= persistence_s

    run = 0
    first_hit: int | None = None
    max_excess = float("-inf")
    for offset in range(len(valid_slice)):
        if not valid_slice[offset]:
            run = 0
            continue
        excess = float(val_slice[offset] - lim_slice[offset])
        if excess > max_excess:
            max_excess = excess
        if excess > 0.0:
            run += 1
            if run >= persistence_s and first_hit is None:
                first_hit = start_s + offset
        else:
            run = 0
    score = max_excess if math.isfinite(max_excess) else float("nan")
    return first_hit, scorable, score


def score_method_a(
    cyc: CycleTelemetry,
    envelope: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    temp_only: bool = False,
) -> OnlineDecision:
    """Evaluate local online baseline A (or temperature-only branch A_temp), pressure disabled."""
    a_cfg = cfg["method_a"]
    persistence_s = int(a_cfg["persistence_s"])
    heat_limit = np.asarray(envelope["heat_limit"], dtype=np.float64)
    valve_limit = np.asarray(envelope["valve_limit"], dtype=np.float64)

    t_hit, t_scorable, t_excess = _first_consecutive_hit(
        cyc.temp_val,
        cyc.temp_valid,
        heat_limit,
        int(a_cfg["heat_start_s"]),
        int(a_cfg["heat_stop_s"]),
        persistence_s,
    )
    if temp_only:
        reason = "" if t_scorable else "insufficient_valid_temp_ticks_in_window"
        return OnlineDecision(
            scorable=t_scorable,
            alarm=t_hit is not None,
            first_alarm_sec=t_hit,
            trigger_signal="temp" if t_hit is not None else "none",
            cycle_score=t_excess,
            samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, t_hit),
            miss_or_unscorable_reason=reason,
            total_samples_evaluated=len(cyc.temp_samples),
        )

    v_hit, v_scorable, v_excess = _first_consecutive_hit(
        cyc.valve_val,
        cyc.valve_valid,
        valve_limit,
        int(a_cfg["valve_start_s"]),
        int(a_cfg["valve_stop_s"]),
        persistence_s,
    )
    scorable = t_scorable or v_scorable
    if t_hit is not None and v_hit is not None:
        if t_hit < v_hit:
            hit, signal = t_hit, "temp"
        elif v_hit < t_hit:
            hit, signal = v_hit, "valve"
        else:
            hit, signal = t_hit, "temp+valve"
    elif t_hit is not None:
        hit, signal = t_hit, "temp"
    elif v_hit is not None:
        hit, signal = v_hit, "valve"
    else:
        hit, signal = None, "none"

    finite_excess = [x for x in (t_excess, v_excess) if math.isfinite(x)]
    cycle_score = max(finite_excess) if finite_excess else float("nan")
    reason = "" if scorable else "insufficient_valid_ticks_in_active_windows"
    return OnlineDecision(
        scorable=scorable,
        alarm=hit is not None,
        first_alarm_sec=hit,
        trigger_signal=signal,
        cycle_score=cycle_score,
        samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, hit),
        miss_or_unscorable_reason=reason,
        total_samples_evaluated=len(cyc.temp_samples),
    )


def score_early_real_sample_confirm(
    cyc: CycleTelemetry,
    heat_limit: np.ndarray,
    cfg: Mapping[str, Any],
) -> tuple[int | None, bool]:
    """Check 0..119s temperature with real two-sample confirmation and >= 9s continuous span.

    Pre-cycle readings cannot start the timer; an old carried-over sample cannot start a new
    breach or act as the second confirmation sample. Any stale or non-breaching tick resets state.
    """
    b_cfg = cfg["method_b"]
    start_s = int(b_cfg["early_start_s"])
    stop_s = min(int(b_cfg["early_stop_s"]), cyc.horizon_end_s)
    min_span_s = int(b_cfg["min_span_s"])
    min_distinct = int(b_cfg["min_distinct_samples"])
    if stop_s < start_s:
        return None, False

    arrivals_by_sec: dict[int, list[InCycleSample]] = {}
    for sample in cyc.temp_samples:
        if start_s <= sample.arrival_sec <= stop_s:
            arrivals_by_sec.setdefault(sample.arrival_sec, []).append(sample)

    # Check scorability of the early window (whether >=2 distinct valid samples spanning >=9s exist).
    valid_run_arrivals: list[tuple[int, float]] = []
    early_scorable = False

    # Active breaching episode: list of (arrival_sec, raw_t_sec) of in-cycle breaching samples.
    breach_samples: list[tuple[int, float]] = []
    early_hit: int | None = None

    for s in range(start_s, stop_s + 1):
        lim = float(heat_limit[s]) if s < len(heat_limit) else float("nan")
        tick_valid = bool(cyc.temp_valid[s]) and math.isfinite(lim) and math.isfinite(float(cyc.temp_val[s]))
        if not tick_valid:
            valid_run_arrivals.clear()
            breach_samples.clear()
            continue

        arrived = arrivals_by_sec.get(s, [])
        for sample in arrived:
            valid_run_arrivals.append((s, sample.t_sec))
        if (
            not early_scorable
            and len(valid_run_arrivals) >= min_distinct
            and (s - valid_run_arrivals[0][0]) >= min_span_s
            and valid_run_arrivals[-1][1] > valid_run_arrivals[0][1]
        ):
            early_scorable = True

        if arrived:
            # Process newly arrived in-cycle samples in chronological order.
            for sample in arrived:
                if sample.val > lim:
                    breach_samples.append((s, sample.t_sec))
                else:
                    breach_samples.clear()
            # Ensure the final held tick value is also strictly above the limit.
            if float(cyc.temp_val[s]) <= lim:
                breach_samples.clear()
        else:
            # No new sample arrived on tick s: an active breach continues if still above limit,
            # but an inactive state must NOT start on an already-held reading.
            if float(cyc.temp_val[s]) <= lim:
                breach_samples.clear()

        if (
            early_hit is None
            and len(breach_samples) >= min_distinct
            and (s - breach_samples[0][0]) >= min_span_s
            and breach_samples[-1][1] > breach_samples[0][1]
        ):
            early_hit = s

    return early_hit, early_scorable


def score_method_b(
    cyc: CycleTelemetry,
    envelope: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    temp_only: bool = False,
) -> OnlineDecision:
    """Evaluate Method B: complete Method A (or A_temp) plus 0..119s real-sample confirmation."""
    base = score_method_a(cyc, envelope, cfg, temp_only=temp_only)
    heat_limit = np.asarray(envelope["heat_limit"], dtype=np.float64)
    early_hit, early_scorable = score_early_real_sample_confirm(cyc, heat_limit, cfg)

    scorable = base.scorable or early_scorable
    if early_hit is not None and (base.first_alarm_sec is None or early_hit < base.first_alarm_sec):
        return OnlineDecision(
            scorable=scorable,
            alarm=True,
            first_alarm_sec=early_hit,
            trigger_signal="temp_early",
            cycle_score=base.cycle_score,
            samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, early_hit),
            miss_or_unscorable_reason="",
            total_samples_evaluated=len(cyc.temp_samples),
        )
    return OnlineDecision(
        scorable=scorable,
        alarm=base.alarm,
        first_alarm_sec=base.first_alarm_sec,
        trigger_signal=base.trigger_signal,
        cycle_score=base.cycle_score,
        samples_until_alarm=base.samples_until_alarm,
        miss_or_unscorable_reason="" if scorable else base.miss_or_unscorable_reason,
        total_samples_evaluated=len(cyc.temp_samples),
    )


# ---------------------------------------------------------------------------
# Shared Two-Sample + Span Interval Confirmation (Used by Methods C and E)
# ---------------------------------------------------------------------------


def confirm_interval_scores(
    cyc: CycleTelemetry,
    sample_scores: Mapping[int, float],
    *,
    min_span_s: int,
    min_distinct_samples: int,
    threshold: float | None = None,
) -> tuple[np.ndarray, float, int | None, bool, int | None]:
    """Compute B-style confirmed scores over uninterrupted valid temperature intervals.

    At each valid tick s, finds the maximum over valid in-cycle start samples i of
    min(z[i:]) subject to s - arr_sec[i] >= min_span_s and >= min_distinct_samples
    distinct timestamps in [i, last]. Because min(z[i:]) is non-decreasing in i,
    the maximum is attained at the largest qualifying index i*.
    """
    n_ticks = cyc.horizon_end_s + 1
    confirmed = np.full(n_ticks, np.nan, dtype=np.float64)

    arrivals_by_sec: dict[int, list[InCycleSample]] = {}
    for sample in cyc.temp_samples:
        arrivals_by_sec.setdefault(sample.arrival_sec, []).append(sample)

    # Active valid run entries: list of (arrival_sec, raw_t_sec, score)
    run_entries: list[tuple[int, float, float]] = []

    for s in range(n_ticks):
        if not bool(cyc.temp_valid[s]):
            run_entries.clear()
            continue

        arrived = arrivals_by_sec.get(s, [])
        for sample in arrived:
            z_val = sample_scores.get(sample.sample_idx, float("nan"))
            if not math.isfinite(z_val):
                run_entries.clear()
            else:
                run_entries.append((s, sample.t_sec, float(z_val)))

        m = len(run_entries)
        if m < min_distinct_samples:
            continue

        last_t = run_entries[-1][1]
        best_i = -1
        for i in range(m - min_distinct_samples, -1, -1):
            if (s - run_entries[i][0]) >= min_span_s and last_t > run_entries[i][1]:
                best_i = i
                break
        if best_i >= 0:
            confirmed[s] = min(entry[2] for entry in run_entries[best_i:])

    finite_mask = np.isfinite(confirmed)
    scorable = bool(finite_mask.any())
    cycle_score = float(np.max(confirmed[finite_mask])) if scorable else float("nan")

    first_alarm_sec: int | None = None
    if threshold is not None and scorable:
        hits = np.flatnonzero(finite_mask & (confirmed > float(threshold)))
        if len(hits) > 0:
            first_alarm_sec = int(hits[0])

    samples_until = _count_in_cycle_samples_up_to(cyc.temp_samples, first_alarm_sec)
    return confirmed, cycle_score, first_alarm_sec, scorable, samples_until


# ---------------------------------------------------------------------------
# Method C (Recent Normal Trajectory Deviation, K = 5, 10, 20)
# ---------------------------------------------------------------------------


def _should_reset_run(
    cyc: CycleTelemetry,
    is_post_downtime: bool,
    is_post_recording_break: bool,
    prev_t_end: float | None,
    downtime_gap_sec: float,
    recording_break_gap_sec: float,
) -> bool:
    """Return True if rolling production history must be cleared before cycle cyc."""
    if is_post_downtime or is_post_recording_break:
        return True
    if prev_t_end is None:
        return True
    if (cyc.t_start - prev_t_end) > downtime_gap_sec:
        return True
    if cyc.temp_gap_before_start_sec > recording_break_gap_sec:
        return True
    return False


def fit_method_c(
    fit_cycles: Sequence[CycleTelemetry],
    fit_post_downtime: Sequence[bool],
    fit_post_break: Sequence[bool],
    envelope: Mapping[str, Any],
    cfg: Mapping[str, Any],
    window_k: int,
) -> dict[str, Any]:
    """Fit per-second warm deviation center and MAD scale by rolling strictly forward on fit."""
    horizon_s = int(cfg["replay"]["horizon_s"])
    c_cfg = cfg["method_c"]
    min_hist = int(c_cfg["min_history_cycles"])
    mad_factor = float(c_cfg["mad_scale_factor"])
    scale_floor = float(c_cfg["scale_floor_c"])
    downtime_gap = float(cfg["replay"]["downtime_gap_sec"])
    break_gap = float(cfg["replay"]["recording_break_gap_sec"])

    buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=int(window_k))
    warm_devs: list[np.ndarray] = []
    prev_t_end: float | None = None

    for cyc, post_dt, post_brk in zip(fit_cycles, fit_post_downtime, fit_post_break, strict=True):
        if _should_reset_run(cyc, bool(post_dt), bool(post_brk), prev_t_end, downtime_gap, break_gap):
            buffer.clear()

        completed = [trace for end_t, trace in buffer if end_t <= cyc.t_start]
        cur_trace = _pad_trace(cyc.temp_val, horizon_s)
        if len(completed) >= min_hist:
            stack = np.vstack(completed)
            valid_counts = np.isfinite(stack).sum(axis=0)
            dev = np.full(horizon_s + 1, np.nan, dtype=np.float64)
            eligible = (valid_counts >= min_hist) & np.isfinite(cur_trace)
            if eligible.any():
                ref_med = np.nanmedian(stack[:, eligible], axis=0)
                dev[eligible] = cur_trace[eligible] - ref_med
            warm_devs.append(dev)

        buffer.append((cyc.t_end, cur_trace))
        prev_t_end = cyc.t_end

    warm_med = np.full(horizon_s + 1, np.nan, dtype=np.float64)
    warm_scale = np.full(horizon_s + 1, scale_floor, dtype=np.float64)
    warm_counts = np.zeros(horizon_s + 1, dtype=np.int64)

    if warm_devs:
        dev_mat = np.vstack(warm_devs)
        for s in range(horizon_s + 1):
            col = dev_mat[:, s]
            fin = col[np.isfinite(col)]
            warm_counts[s] = len(fin)
            if len(fin) > 0:
                med = float(np.median(fin))
                mad = mad_factor * float(np.median(np.abs(fin - med)))
                warm_med[s] = med
                warm_scale[s] = max(mad, scale_floor)

    cold_med = np.asarray(envelope["fit_temp_median"], dtype=np.float64)
    cold_mad = np.asarray(envelope["fit_temp_mad"], dtype=np.float64)
    cold_scale = np.where(np.isfinite(cold_mad), np.maximum(cold_mad, scale_floor), np.nan)

    tail_history = [
        {"t_end": float(end_t), "temp_trace": trace.tolist()}
        for end_t, trace in buffer
    ]
    return {
        "window_k": int(window_k),
        "min_history_cycles": min_hist,
        "scale_floor_c": scale_floor,
        "warm_dev_median": warm_med,
        "warm_dev_scale": warm_scale,
        "warm_fit_counts": warm_counts,
        "cold_temp_median": cold_med,
        "cold_temp_scale": cold_scale,
        "fit_tail_history": tail_history,
        "fit_last_t_end": prev_t_end,
    }


def replay_method_c(
    cycles: Sequence[CycleTelemetry],
    post_downtime: Sequence[bool],
    post_break: Sequence[bool],
    model_c: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    threshold: float | None = None,
    initial_history: Sequence[Mapping[str, Any]] = (),
    initial_last_t_end: float | None = None,
) -> tuple[list[OnlineDecision], list[dict[str, Any]], float | None]:
    """Chronologically score cycles for Method C without looking at labels or future cycles."""
    horizon_s = int(cfg["replay"]["horizon_s"])
    c_cfg = cfg["method_c"]
    window_k = int(model_c["window_k"])
    min_hist = int(model_c["min_history_cycles"])
    min_span_s = int(c_cfg["min_span_s"])
    min_distinct = int(c_cfg["min_distinct_samples"])
    downtime_gap = float(cfg["replay"]["downtime_gap_sec"])
    break_gap = float(cfg["replay"]["recording_break_gap_sec"])

    warm_med = np.asarray(model_c["warm_dev_median"], dtype=np.float64)
    warm_scale = np.asarray(model_c["warm_dev_scale"], dtype=np.float64)
    cold_med = np.asarray(model_c["cold_temp_median"], dtype=np.float64)
    cold_scale = np.asarray(model_c["cold_temp_scale"], dtype=np.float64)

    buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=window_k)
    for item in initial_history:
        buffer.append((float(item["t_end"]), np.asarray(item["temp_trace"], dtype=np.float64)))
    prev_t_end = float(initial_last_t_end) if initial_last_t_end is not None else None

    decisions: list[OnlineDecision] = []
    for cyc, post_dt, post_brk in zip(cycles, post_downtime, post_break, strict=True):
        if _should_reset_run(cyc, bool(post_dt), bool(post_brk), prev_t_end, downtime_gap, break_gap):
            buffer.clear()

        completed = [trace for end_t, trace in buffer if end_t <= cyc.t_start]
        is_cold = len(completed) < min_hist
        stack = np.vstack(completed) if completed else None

        sample_scores: dict[int, float] = {}
        fallback_ref = 0
        for sample in cyc.temp_samples:
            s = sample.arrival_sec
            if s < 0 or s > horizon_s:
                continue
            used_warm = False
            z_val = float("nan")
            if not is_cold and stack is not None and math.isfinite(float(warm_med[s])) and math.isfinite(float(warm_scale[s])):
                col = stack[:, s]
                fin = col[np.isfinite(col)]
                if len(fin) >= min_hist:
                    ref = float(np.median(fin))
                    dev = sample.val - ref
                    z_val = max(0.0, (dev - float(warm_med[s])) / float(warm_scale[s]))
                    used_warm = True
            if not used_warm:
                c_m = float(cold_med[s])
                c_s = float(cold_scale[s])
                if math.isfinite(c_m) and math.isfinite(c_s) and c_s > 0.0:
                    z_val = max(0.0, (sample.val - c_m) / c_s)
                else:
                    fallback_ref += 1
                    z_val = float("nan")
            sample_scores[sample.sample_idx] = z_val

        _, cycle_score, first_hit, scorable, samples_until = confirm_interval_scores(
            cyc,
            sample_scores,
            min_span_s=min_span_s,
            min_distinct_samples=min_distinct,
            threshold=threshold,
        )
        decisions.append(
            OnlineDecision(
                scorable=scorable,
                alarm=first_hit is not None,
                first_alarm_sec=first_hit,
                trigger_signal=("temp_cold" if is_cold else "temp") if first_hit is not None else "none",
                cycle_score=cycle_score,
                samples_until_alarm=samples_until,
                cold_start=is_cold,
                miss_or_unscorable_reason="" if scorable else "insufficient_valid_temp_span_or_samples",
                fallback_missing_reference=fallback_ref,
                total_samples_evaluated=len(cyc.temp_samples),
            )
        )

        # Update rolling history strictly after cycle completion without consulting any label.
        buffer.append((cyc.t_end, _pad_trace(cyc.temp_val, horizon_s)))
        prev_t_end = cyc.t_end

    final_history = [
        {"t_end": float(end_t), "temp_trace": trace.tolist()}
        for end_t, trace in buffer
    ]
    return decisions, final_history, prev_t_end


# ---------------------------------------------------------------------------
# Method D (Offline 4D Grouped Directional 2-Component Full-Covariance GMM)
# ---------------------------------------------------------------------------


def extract_setpoint_stage_features(
    t_start: float,
    t_end: float,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    setpoint_t: np.ndarray,
    setpoint_v: np.ndarray,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, bool, str, dict[str, float]]:
    """Identify high-pressure and mid-pressure steady stages from Setpoint jumps and extract 4D features.

    Strictly uses PressureInBladder_Setpoint for timing only (never as a pressure feature),
    and returns [temp_high_steady_mean, temp_mid_steady_mean, valve_high_steady_mean, valve_high_steady_std].
    """
    d_cfg = cfg["method_d"]["stage_detection"]
    max_hold = float(cfg["replay"]["max_hold_sec"])
    sp_max_hold = float(cfg["replay"]["setpoint_max_hold_sec"])
    dur = max(0.0, float(t_end) - float(t_start))
    dur_int = int(math.floor(dur))
    nan_vec = np.full(4, np.nan, dtype=np.float64)

    if dur_int < int(d_cfg["min_high_total_s"]) + int(d_cfg["min_stage_duration_s"]):
        return nan_vec, False, "cycle_too_short_for_stages", {}

    ticks = float(t_start) + np.arange(dur_int + 1, dtype=np.float64)
    sp_val, sp_valid, _, _, _ = _zoh_with_ttl(setpoint_t, setpoint_v, ticks, sp_max_hold)
    temp_val, temp_valid, _, _, _ = _zoh_with_ttl(temp_t, temp_v, ticks, max_hold)
    valve_val, valve_valid, _, _, _ = _zoh_with_ttl(valve_t, valve_v, ticks, max_hold)

    front_end = max(10, int(round(float(d_cfg["high_front_fraction"]) * dur)))
    front_end = min(front_end, dur_int)
    front_sp = sp_val[: front_end + 1]
    front_fin = front_sp[np.isfinite(front_sp)]
    if len(front_fin) < 6:
        return nan_vec, False, "insufficient_front_setpoint_ticks", {}

    p_high = float(np.percentile(front_fin, float(d_cfg["high_percentile"])))
    if not math.isfinite(p_high) or p_high <= float(d_cfg["min_p_high"]):
        return nan_vec, False, "invalid_setpoint_p_high", {}

    sp_norm = sp_val / p_high
    high_on_ratio = float(d_cfg["high_on_ratio"])
    high_on_max = min(int(d_cfg["high_on_search_max_s"]), dur_int // 2)
    on_candidates = np.flatnonzero(np.isfinite(sp_norm[: high_on_max + 1]) & (sp_norm[: high_on_max + 1] >= high_on_ratio))
    if len(on_candidates) == 0:
        return nan_vec, False, "high_stage_start_not_found", {}
    t_high_on = int(on_candidates[0])

    # Detect setpoint step-down or ramp-down leaving the high-pressure plateau.
    off_lo = t_high_on + int(d_cfg["high_off_min_offset_s"])
    min_stage_dur = int(d_cfg["min_stage_duration_s"])
    off_hi = dur_int - min_stage_dur
    drop_ratio = float(d_cfg["high_off_drop_ratio"])
    ramp_trigger = float(d_cfg["high_off_ramp_trigger_ratio"])
    ramp_lookahead = int(d_cfg["high_off_ramp_lookahead_s"])
    off_confirm = int(d_cfg["high_off_confirm_s"])

    t_high_off: int | None = None
    for s in range(off_lo, off_hi + 1):
        if not math.isfinite(float(sp_norm[s])):
            continue
        is_step_drop = float(sp_norm[s]) < drop_ratio
        ahead = min(s + ramp_lookahead, dur_int)
        is_ramp_drop = (
            float(sp_norm[s]) < ramp_trigger
            and math.isfinite(float(sp_norm[ahead]))
            and float(sp_norm[ahead]) < drop_ratio
        )
        if is_step_drop or is_ramp_drop:
            c_end = min(s + off_confirm, dur_int + 1)
            seg = sp_norm[s:c_end]
            if np.isfinite(seg).all() and np.all(seg < ramp_trigger):
                t_high_off = s
                break

    if t_high_off is None:
        return nan_vec, False, "high_to_mid_setpoint_transition_not_found", {"p_high": p_high}

    if (t_high_off - t_high_on) < int(d_cfg["min_high_total_s"]):
        return nan_vec, False, "high_stage_too_short", {"p_high": p_high}

    t_high_steady_start = min(t_high_on + int(d_cfg["high_cool_s"]), t_high_off - min_stage_dur)
    if t_high_steady_start < t_high_on or (t_high_off - t_high_steady_start) < min_stage_dur:
        return nan_vec, False, "high_steady_window_too_short", {"p_high": p_high}

    # Estimate mid-pressure setpoint ratio after t_high_off.
    ref_lo = max(t_high_off, dur_int + int(d_cfg["mid_ref_start_offset_s"]))
    ref_hi = max(ref_lo + 1, dur_int + int(d_cfg["mid_ref_end_offset_s"]))
    ref_hi = min(ref_hi, dur_int + 1)
    mid_ref_vals = sp_norm[ref_lo:ref_hi]
    mid_ref_fin = mid_ref_vals[np.isfinite(mid_ref_vals)]
    if len(mid_ref_fin) < 4:
        mid_ref_vals = sp_norm[t_high_off : dur_int + 1]
        mid_ref_fin = mid_ref_vals[np.isfinite(mid_ref_vals)]
    if len(mid_ref_fin) < 4:
        return nan_vec, False, "insufficient_mid_setpoint_ticks", {"p_high": p_high}

    p_mid_ratio = float(np.median(mid_ref_fin))
    if not (float(d_cfg["mid_ratio_min"]) <= p_mid_ratio <= float(d_cfg["mid_ratio_max"])):
        return nan_vec, False, "mid_setpoint_ratio_out_of_bounds", {"p_high": p_high, "p_mid_ratio": p_mid_ratio}

    mid_tol = float(d_cfg["mid_band_tol"])
    mid_confirm = int(d_cfg["mid_confirm_s"])
    t_mid_on: int | None = None
    for s in range(t_high_off, dur_int - min_stage_dur + 1):
        seg = sp_norm[s : min(s + mid_confirm, dur_int + 1)]
        if len(seg) >= mid_confirm and np.isfinite(seg).all() and np.all(np.abs(seg - p_mid_ratio) <= mid_tol):
            t_mid_on = s
            break
    if t_mid_on is None:
        return nan_vec, False, "mid_steady_start_not_found", {"p_high": p_high, "p_mid_ratio": p_mid_ratio}

    mid_break = float(d_cfg["mid_break_fraction"]) * p_mid_ratio
    t_mid_off = dur_int
    for s in range(t_mid_on + 1, dur_int + 1):
        if math.isfinite(float(sp_norm[s])) and float(sp_norm[s]) < mid_break:
            t_mid_off = s
            break
    if (t_mid_off - t_mid_on) < min_stage_dur:
        return nan_vec, False, "mid_steady_window_too_short", {"p_high": p_high, "p_mid_ratio": p_mid_ratio}

    # Check minimum valid ticks and real valve sample count inside the identified windows.
    high_sl = slice(t_high_steady_start, t_high_off)
    mid_sl = slice(t_mid_on, t_mid_off)

    high_temp = temp_val[high_sl][temp_valid[high_sl]]
    mid_temp = temp_val[mid_sl][temp_valid[mid_sl]]
    high_valve = valve_val[high_sl][valve_valid[high_sl]]

    v_lo = int(np.searchsorted(valve_t, float(t_start) + float(t_high_steady_start), side="left"))
    v_hi = int(np.searchsorted(valve_t, float(t_start) + float(t_high_off), side="left"))
    real_valve_n = max(0, v_hi - v_lo)

    if len(high_temp) < int(d_cfg["min_valid_temp_ticks"]):
        return nan_vec, False, "insufficient_high_temp_ticks", {}
    if len(mid_temp) < int(d_cfg["min_valid_temp_ticks"]):
        return nan_vec, False, "insufficient_mid_temp_ticks", {}
    if len(high_valve) < int(d_cfg["min_valid_valve_ticks"]) or real_valve_n < int(d_cfg["min_real_valve_samples"]):
        return nan_vec, False, "insufficient_high_valve_samples", {}

    features = np.array(
        [
            float(np.mean(high_temp)),
            float(np.mean(mid_temp)),
            float(np.mean(high_valve)),
            float(np.std(high_valve, ddof=0)),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        return nan_vec, False, "non_finite_4d_features", {}

    stage_info = {
        "p_high": p_high,
        "p_mid_ratio": p_mid_ratio,
        "t_high_on": float(t_high_on),
        "t_high_steady_start": float(t_high_steady_start),
        "t_high_off": float(t_high_off),
        "t_mid_on": float(t_mid_on),
        "t_mid_off": float(t_mid_off),
    }
    return features, True, "", stage_info


def _floor_covariance(cov: np.ndarray, floor: float) -> np.ndarray:
    """Symmetrize a covariance matrix and clamp eigenvalues from below at floor."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, float(floor))
    floored = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (floored + floored.T)


def _chol_mahalanobis_sq(diff: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """Compute squared Mahalanobis distances via lower Cholesky factor."""
    solved = np.linalg.solve(chol, diff.T)
    return np.sum(solved * solved, axis=0)


def fit_gmm_4d(
    x_fit: np.ndarray,
    *,
    floor: float = 0.01,
    tol: float = 1e-6,
    max_iter: int = 500,
) -> dict[str, Any]:
    """Standardize 4D features and fit a deterministic 2-component full-covariance GMM."""
    x = np.asarray(x_fit, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError(f"Expected (n, 4) array for 4D GMM, got shape {x.shape}")
    if len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("4D GMM requires at least 4 finite fit rows")

    feat_mean = x.mean(axis=0)
    raw_std = x.std(axis=0, ddof=0)
    feat_scale = np.where(raw_std > 1e-12, raw_std, 1.0)
    z = (x - feat_mean) / feat_scale

    centered = z - z.mean(axis=0)
    pc1 = np.linalg.svd(centered, full_matrices=False)[2][0]
    if pc1[int(np.argmax(np.abs(pc1)))] < 0.0:
        pc1 = -pc1
    proj = centered @ pc1
    first = proj <= float(np.median(proj))
    if first.all() or (~first).all():
        first = np.arange(len(z)) < (len(z) // 2)
    resp = np.column_stack((first, ~first)).astype(np.float64)

    prev_loglik = -np.inf
    constant = z.shape[1] * math.log(2.0 * math.pi)
    converged = False
    iterations = 0
    weights = np.array([0.5, 0.5], dtype=np.float64)
    means = np.zeros((2, 4), dtype=np.float64)
    covs = np.repeat(np.eye(4, dtype=np.float64)[None], 2, axis=0)
    loglik = float("-inf")

    for iterations in range(int(max_iter) + 1):
        counts = resp.sum(axis=0)
        if np.any(counts <= 1e-12):
            raise RuntimeError("Degenerate empty component encountered during 4D GMM EM")
        weights = counts / float(len(z))
        means = (resp.T @ z) / counts[:, None]
        cov_list: list[np.ndarray] = []
        log_prob: list[np.ndarray] = []
        for k, mean_k in enumerate(means):
            diff = z - mean_k
            cov_k = _floor_covariance((diff.T * resp[:, k]) @ diff / counts[k], floor)
            cov_list.append(cov_k)
            chol = np.linalg.cholesky(cov_k)
            log_det = 2.0 * float(np.log(np.diag(chol)).sum())
            d2 = _chol_mahalanobis_sq(diff, chol)
            log_prob.append(math.log(float(weights[k])) - 0.5 * (constant + log_det + d2))
        covs = np.asarray(cov_list, dtype=np.float64)
        log_norm = np.logaddexp(log_prob[0], log_prob[1])
        loglik = float(log_norm.sum())
        converged = abs(loglik - prev_loglik) <= float(tol)
        if converged:
            break
        resp = np.exp(np.column_stack(log_prob) - log_norm[:, None])
        prev_loglik = loglik

    min_eig_full = float(min(np.linalg.eigvalsh(covs[k]).min() for k in range(2)))
    min_eig_blocks = float(
        min(
            np.linalg.eigvalsh(covs[k, sl, sl]).min()
            for k in range(2)
            for _, sl in GMM4D_GROUPS
        )
    )
    return {
        "feature_names": list(GMM4D_FEATURE_NAMES),
        "mean": feat_mean,
        "scale": feat_scale,
        "weights": weights,
        "means": means,
        "covs": covs,
        "iterations": int(iterations),
        "converged": bool(converged),
        "loglik": float(loglik),
        "min_eigenvalue_full": min_eig_full,
        "min_eigenvalue_blocks": min_eig_blocks,
        "floor": float(floor),
        "tol": float(tol),
        "max_iter": int(max_iter),
    }


def score_gmm_4d(
    x: np.ndarray,
    model: Mapping[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Score 4D features via 2D marginal grouped directional squared Mahalanobis distance.

    For each component, evaluates the temperature (0:2) and valve (2:4) 2D blocks; a block
    contributes only when BOTH dimensions exceed that component's center (> 0). Takes max
    across the two groups within each component, then min across components.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != 4:
        raise ValueError(f"Expected (n, 4) array for 4D GMM scoring, got shape {x_arr.shape}")

    feat_mean = np.asarray(model["mean"], dtype=np.float64)
    feat_scale = np.asarray(model["scale"], dtype=np.float64)
    means = np.asarray(model["means"], dtype=np.float64)
    covs = np.asarray(model["covs"], dtype=np.float64)

    n = len(x_arr)
    out_scores = np.full(n, np.nan, dtype=np.float64)
    out_groups = ["unscorable"] * n
    finite_rows = np.isfinite(x_arr).all(axis=1)
    if not finite_rows.any():
        return out_scores, out_groups

    z = (x_arr[finite_rows] - feat_mean) / feat_scale
    comp_scores: list[np.ndarray] = []
    comp_temp: list[np.ndarray] = []
    comp_valve: list[np.ndarray] = []

    for k in range(len(means)):
        block_vals: dict[str, np.ndarray] = {}
        for g_name, sl in GMM4D_GROUPS:
            diff = z[:, sl] - means[k, sl]
            chol = np.linalg.cholesky(covs[k, sl, sl])
            d2 = _chol_mahalanobis_sq(diff, chol)
            dir_mask = np.all(diff > 0.0, axis=1)
            block_vals[g_name] = np.where(dir_mask, d2, 0.0)
        comp_temp.append(block_vals["temp"])
        comp_valve.append(block_vals["valve"])
        comp_scores.append(np.maximum(block_vals["temp"], block_vals["valve"]))

    comp_mat = np.vstack(comp_scores)
    win_comp = np.argmin(comp_mat, axis=0)
    win_score = comp_mat[win_comp, np.arange(len(z))]

    valid_indices = np.flatnonzero(finite_rows)
    for local_i, global_i in enumerate(valid_indices):
        k_star = int(win_comp[local_i])
        t_sc = float(comp_temp[k_star][local_i])
        v_sc = float(comp_valve[k_star][local_i])
        sc = float(win_score[local_i])
        out_scores[global_i] = sc
        if sc <= 0.0:
            out_groups[global_i] = "none"
        elif t_sc > v_sc:
            out_groups[global_i] = "temp"
        elif v_sc > t_sc:
            out_groups[global_i] = "valve"
        else:
            out_groups[global_i] = "temp+valve"

    return out_scores, out_groups


# ---------------------------------------------------------------------------
# Method E (Normal Trajectory Prediction Residual) & Method F (Sample CUSUM)
# ---------------------------------------------------------------------------


def causal_setpoint_stages(
    setpoint_val: np.ndarray,
    setpoint_valid: np.ndarray,
    *,
    sp_high_nom: float,
    sp_mid_ratio_nom: float,
    cfg: Mapping[str, Any],
) -> list[str]:
    """Classify current known process stage causally at each relative second from Setpoint."""
    cs_cfg = cfg["method_e"]["causal_stage"]
    high_thresh = float(cs_cfg["high_on_ratio"]) * float(sp_high_nom)
    ramp_thresh = float(cs_cfg["ramp_drop_ratio"]) * float(sp_high_nom)
    mid_upper = (float(sp_mid_ratio_nom) + float(cs_cfg["mid_band_margin"])) * float(sp_high_nom)
    mid_lower = float(cs_cfg["mid_min_ratio"]) * float(sp_high_nom)
    cool_s = int(cs_cfg["high_cool_s"])
    ramp_min_offset = int(cs_cfg["ramp_min_offset_s"])

    seen_high = False
    t_high_seen = -1
    seen_ramp = False
    seen_mid = False
    stages: list[str] = []

    for s in range(len(setpoint_val)):
        valid = bool(setpoint_valid[s]) and math.isfinite(float(setpoint_val[s]))
        sp = float(setpoint_val[s]) if valid else float("nan")
        if valid:
            if not seen_high and sp >= high_thresh:
                seen_high = True
                t_high_seen = s
            if seen_high and not seen_ramp and s >= (t_high_seen + ramp_min_offset) and sp < ramp_thresh:
                seen_ramp = True
            if seen_ramp and not seen_mid and (mid_lower <= sp <= mid_upper):
                seen_mid = True

        if seen_mid:
            stages.append("P3B")
        elif seen_ramp:
            stages.append("P3A")
        elif seen_high and s >= (t_high_seen + cool_s):
            stages.append("P2B")
        elif seen_high:
            stages.append("P2A")
        else:
            stages.append("P1")
    return stages


def _build_cycle_e_rows(
    cyc: CycleTelemetry,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    fit_temp_median: np.ndarray,
    sp_high_nom: float,
    sp_mid_ratio_nom: float,
    cfg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build causal pre-arrival prediction records for each real in-cycle temperature sample."""
    max_hold = float(cfg["replay"]["max_hold_sec"])
    horizon_s = int(cfg["replay"]["horizon_s"])
    stages = causal_setpoint_stages(
        cyc.setpoint_val,
        cyc.setpoint_valid,
        sp_high_nom=sp_high_nom,
        sp_mid_ratio_nom=sp_mid_ratio_nom,
        cfg=cfg,
    )

    records: list[dict[str, Any]] = []
    # Keep strictly past in-cycle valid temperature samples inside the current uninterrupted run.
    prev_samples: list[InCycleSample] = []

    for sample in cyc.temp_samples:
        s = sample.arrival_sec
        if s < 0 or s > horizon_s or s >= len(stages):
            continue

        # Reset temperature history if the gap from the previous sample exceeds max_hold_sec.
        if prev_samples and (sample.t_sec - prev_samples[-1].t_sec) > max_hold:
            prev_samples.clear()

        stage = stages[s]
        med_s = float(fit_temp_median[s]) if s < len(fit_temp_median) else float("nan")

        # Latest strictly prior valve reading before sample arrival.
        v_idx = int(np.searchsorted(valve_t, sample.t_sec, side="left")) - 1
        valve_ok = False
        valve_prev = float("nan")
        if v_idx >= 0:
            v_age = sample.t_sec - float(valve_t[v_idx])
            v_val = float(valve_v[v_idx])
            if 0.0 < v_age <= max_hold and math.isfinite(v_val):
                valve_ok = True
                valve_prev = v_val

        has_hist = len(prev_samples) >= 2
        if not math.isfinite(med_s):
            fallback_reason = "missing_reference"
            feat_vec: np.ndarray | None = None
        elif not has_hist:
            fallback_reason = "insufficient_history"
            feat_vec = None
        elif not valve_ok:
            fallback_reason = "valve_invalid"
            feat_vec = None
        else:
            prev1 = prev_samples[-1]
            prev2 = prev_samples[-2]
            dt1 = sample.t_sec - prev1.t_sec
            dt2 = prev1.t_sec - prev2.t_sec
            onehot = [1.0 if stage == name else 0.0 for name in STAGE_NAMES]
            feat_vec = np.array(
                [
                    sample.t_rel_sec,
                    sample.t_rel_sec * sample.t_rel_sec,
                    *onehot,
                    prev1.val,
                    prev2.val,
                    dt1,
                    dt2,
                    valve_prev,
                    med_s,
                ],
                dtype=np.float64,
            )
            fallback_reason = ""

        records.append(
            {
                "sample": sample,
                "stage": stage,
                "med_s": med_s,
                "features": feat_vec,
                "fallback_reason": fallback_reason,
            }
        )
        # Append current sample ONLY AFTER constructing its causal pre-arrival feature vector.
        prev_samples.append(sample)

    return records


def fit_method_e(
    fit_cycles: Sequence[CycleTelemetry],
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    envelope: Mapping[str, Any],
    sp_high_nom: float,
    sp_mid_ratio_nom: float,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit standardized Ridge predictor (alpha=1, unpenalized intercept) and per-stage residual scales."""
    e_cfg = cfg["method_e"]
    alpha = float(e_cfg["ridge_alpha"])
    mad_factor = float(e_cfg["mad_scale_factor"])
    scale_floor = float(e_cfg["scale_floor_c"])
    min_stage_n = int(e_cfg["min_stage_fit_samples"])
    fit_temp_median = np.asarray(envelope["fit_temp_median"], dtype=np.float64)

    all_cycle_records: list[list[dict[str, Any]]] = []
    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    fb_hist = 0
    fb_valve = 0
    fb_ref = 0

    for cyc in fit_cycles:
        recs = _build_cycle_e_rows(
            cyc, valve_t, valve_v, fit_temp_median, sp_high_nom, sp_mid_ratio_nom, cfg
        )
        all_cycle_records.append(recs)
        for rec in recs:
            if rec["features"] is not None:
                x_rows.append(rec["features"])
                y_rows.append(rec["sample"].val)
            elif rec["fallback_reason"] == "insufficient_history":
                fb_hist += 1
            elif rec["fallback_reason"] == "valve_invalid":
                fb_valve += 1
            else:
                fb_ref += 1

    if len(x_rows) < len(RIDGE_FEATURE_NAMES) + 1:
        raise ValueError("Insufficient fit samples to train Method E Ridge regression")

    x_mat = np.vstack(x_rows)
    y_vec = np.asarray(y_rows, dtype=np.float64)
    x_mean = x_mat.mean(axis=0)
    raw_std = x_mat.std(axis=0, ddof=0)
    x_std = np.where(raw_std > 1e-12, raw_std, 1.0)
    x_scaled = (x_mat - x_mean) / x_std

    # Exact closed-form Ridge with unpenalized intercept (since x_scaled is zero-mean).
    intercept = float(y_vec.mean())
    y_centered = y_vec - intercept
    gram = x_scaled.T @ x_scaled + alpha * np.eye(x_scaled.shape[1], dtype=np.float64)
    coef = np.linalg.solve(gram, x_scaled.T @ y_centered)

    # Compute fit-period residuals by causal stage (including fallback predictions).
    stage_residuals: dict[str, list[float]] = {stage: [] for stage in STAGE_NAMES}
    all_residuals: list[float] = []
    for recs in all_cycle_records:
        for rec in recs:
            if rec["features"] is not None:
                z_feat = (rec["features"] - x_mean) / x_std
                y_hat = intercept + float(z_feat @ coef)
            elif math.isfinite(float(rec["med_s"])):
                y_hat = float(rec["med_s"])
            else:
                continue
            resid = rec["sample"].val - y_hat
            stage_residuals[rec["stage"]].append(resid)
            all_residuals.append(resid)

    all_arr = np.asarray(all_residuals, dtype=np.float64)
    global_med = float(np.median(all_arr))
    global_scale = max(mad_factor * float(np.median(np.abs(all_arr - global_med))), scale_floor)

    stage_med: dict[str, float] = {}
    stage_scale: dict[str, float] = {}
    stage_counts: dict[str, int] = {}
    for stage in STAGE_NAMES:
        vals = stage_residuals[stage]
        stage_counts[stage] = len(vals)
        if len(vals) >= min_stage_n:
            arr = np.asarray(vals, dtype=np.float64)
            med = float(np.median(arr))
            scale = max(mad_factor * float(np.median(np.abs(arr - med))), scale_floor)
            stage_med[stage] = med
            stage_scale[stage] = scale
        else:
            stage_med[stage] = global_med
            stage_scale[stage] = global_scale

    return {
        "feature_names": list(RIDGE_FEATURE_NAMES),
        "ridge_alpha": alpha,
        "x_mean": x_mean,
        "x_std": x_std,
        "intercept": intercept,
        "coef": coef,
        "sp_high_nom": float(sp_high_nom),
        "sp_mid_ratio_nom": float(sp_mid_ratio_nom),
        "stage_res_median": stage_med,
        "stage_res_scale": stage_scale,
        "stage_fit_counts": stage_counts,
        "global_res_median": global_med,
        "global_res_scale": global_scale,
        "fit_train_rows": int(len(y_vec)),
        "fit_fallback_insufficient_history": int(fb_hist),
        "fit_fallback_valve_invalid": int(fb_valve),
        "fit_fallback_missing_reference": int(fb_ref),
    }


def score_cycle_e_and_f(
    cyc: CycleTelemetry,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    fit_temp_median: np.ndarray,
    model_e: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    threshold_e: float | None = None,
    threshold_f: float | None = None,
) -> tuple[OnlineDecision, OnlineDecision]:
    """Score one cycle jointly for Method E (positive residual confirm) and Method F (sample CUSUM)."""
    e_cfg = cfg["method_e"]
    f_cfg = cfg["method_f"]
    drift_k = float(f_cfg["cusum_drift_k"])
    min_span_s = int(e_cfg["min_span_s"])
    min_distinct = int(e_cfg["min_distinct_samples"])

    x_mean = np.asarray(model_e["x_mean"], dtype=np.float64)
    x_std = np.asarray(model_e["x_std"], dtype=np.float64)
    intercept = float(model_e["intercept"])
    coef = np.asarray(model_e["coef"], dtype=np.float64)
    stage_med = model_e["stage_res_median"]
    stage_scale = model_e["stage_res_scale"]

    recs = _build_cycle_e_rows(
        cyc,
        valve_t,
        valve_v,
        fit_temp_median,
        float(model_e["sp_high_nom"]),
        float(model_e["sp_mid_ratio_nom"]),
        cfg,
    )

    signed_z_by_idx: dict[int, float] = {}
    pos_z_by_idx: dict[int, float] = {}
    fb_hist = 0
    fb_valve = 0
    fb_ref = 0

    for rec in recs:
        sample: InCycleSample = rec["sample"]
        if rec["features"] is not None:
            z_feat = (rec["features"] - x_mean) / x_std
            y_hat = intercept + float(z_feat @ coef)
        elif math.isfinite(float(rec["med_s"])):
            y_hat = float(rec["med_s"])
            if rec["fallback_reason"] == "insufficient_history":
                fb_hist += 1
            elif rec["fallback_reason"] == "valve_invalid":
                fb_valve += 1
        else:
            fb_ref += 1
            signed_z_by_idx[sample.sample_idx] = float("nan")
            pos_z_by_idx[sample.sample_idx] = float("nan")
            continue

        resid = sample.val - y_hat
        stage = rec["stage"]
        z_signed = (resid - float(stage_med[stage])) / float(stage_scale[stage])
        signed_z_by_idx[sample.sample_idx] = z_signed
        pos_z_by_idx[sample.sample_idx] = max(0.0, z_signed)

    # Method E: positive standardized residual with B-style two-sample + 9s confirmation.
    _, score_e, hit_e, scorable_e, samples_e = confirm_interval_scores(
        cyc,
        pos_z_by_idx,
        min_span_s=min_span_s,
        min_distinct_samples=min_distinct,
        threshold=threshold_e,
    )
    dec_e = OnlineDecision(
        scorable=scorable_e,
        alarm=hit_e is not None,
        first_alarm_sec=hit_e,
        trigger_signal="temp" if hit_e is not None else "none",
        cycle_score=score_e,
        samples_until_alarm=samples_e,
        miss_or_unscorable_reason="" if scorable_e else "insufficient_valid_temp_span_or_samples",
        fallback_insufficient_history=fb_hist,
        fallback_valve_invalid=fb_valve,
        fallback_missing_reference=fb_ref,
        total_samples_evaluated=len(recs),
    )

    # Method F: one-sided sample-level CUSUM S = max(0, S + z - k), reset at start and staleness.
    # Strictly updated ONLY when a real new in-cycle temperature sample arrives; never on held ticks.
    arrivals_by_sec: dict[int, list[InCycleSample]] = {}
    for sample in cyc.temp_samples:
        arrivals_by_sec.setdefault(sample.arrival_sec, []).append(sample)

    s_stat = 0.0
    max_s = float("-inf")
    updated_any = False
    hit_f: int | None = None

    for sec in range(cyc.horizon_end_s + 1):
        if not bool(cyc.temp_valid[sec]):
            s_stat = 0.0
            continue
        arrived = arrivals_by_sec.get(sec, [])
        for sample in arrived:
            z_val = signed_z_by_idx.get(sample.sample_idx, float("nan"))
            if not math.isfinite(z_val):
                s_stat = 0.0
                continue
            s_stat = max(0.0, s_stat + z_val - drift_k)
            updated_any = True
            if s_stat > max_s:
                max_s = s_stat
            if threshold_f is not None and hit_f is None and s_stat > float(threshold_f):
                hit_f = sec

    scorable_f = updated_any
    score_f = max_s if scorable_f else float("nan")
    dec_f = OnlineDecision(
        scorable=scorable_f,
        alarm=hit_f is not None,
        first_alarm_sec=hit_f,
        trigger_signal="temp_cusum" if hit_f is not None else "none",
        cycle_score=score_f,
        samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, hit_f),
        miss_or_unscorable_reason="" if scorable_f else "no_valid_in_cycle_temp_samples",
        fallback_insufficient_history=fb_hist,
        fallback_valve_invalid=fb_valve,
        fallback_missing_reference=fb_ref,
        total_samples_evaluated=len(recs),
    )
    return dec_e, dec_f


# ---------------------------------------------------------------------------
# Method T (Direct Transfer of CU412 Step 3 Temperature Upper Bound)
# ---------------------------------------------------------------------------


def fit_cu412_transfer_envelope(
    cu412_starts: np.ndarray,
    cu412_temp_t: np.ndarray,
    cu412_temp_v: np.ndarray,
    *,
    horizon_s: int,
    quantile: float,
    heat_buffer_c: float,
) -> dict[str, Any]:
    """Reconstruct CU412 Step 3 per-second temperature upper bound using zero CU308 samples."""
    starts = np.asarray(cu412_starts, dtype=np.float64)
    if len(starts) == 0:
        raise ValueError("CU412 November normal cycle starts cannot be empty")
    ticks = starts[:, None] + np.arange(horizon_s + 1, dtype=np.float64)
    idx = np.searchsorted(cu412_temp_t, ticks, side="right") - 1
    if int(idx.min()) < 0:
        raise ValueError("Missing initial CU412 temperature observation before cure start")
    curves = np.asarray_chkfinite(cu412_temp_v[idx], dtype=np.float64)
    heat_limit = np.quantile(curves, float(quantile), axis=0) + float(heat_buffer_c)
    typical = np.median(curves, axis=0)
    return {
        "cu412_cal_n": int(len(starts)),
        "horizon_s": int(horizon_s),
        "quantile": float(quantile),
        "heat_buffer_c": float(heat_buffer_c),
        "heat_limit": heat_limit,
        "typical": typical,
        "temp_quantiles": {
            "min": float(np.min(curves)),
            "p05": float(np.quantile(curves, 0.05)),
            "median": float(np.median(curves)),
            "p95": float(np.quantile(curves, 0.95)),
            "max": float(np.max(curves)),
        },
    }


def score_method_t(
    cyc: CycleTelemetry,
    transfer_model: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> OnlineDecision:
    """Apply frozen CU412 temperature envelope on CU308 via A's temperature branch only."""
    t_cfg = cfg["method_t"]
    heat_limit = np.asarray(transfer_model["heat_limit"], dtype=np.float64)
    hit, scorable, excess = _first_consecutive_hit(
        cyc.temp_val,
        cyc.temp_valid,
        heat_limit,
        int(t_cfg["heat_start_s"]),
        int(t_cfg["heat_stop_s"]),
        int(t_cfg["persistence_s"]),
    )
    return OnlineDecision(
        scorable=scorable,
        alarm=hit is not None,
        first_alarm_sec=hit,
        trigger_signal="temp_cu412_transfer" if hit is not None else "none",
        cycle_score=excess,
        samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, hit),
        miss_or_unscorable_reason="" if scorable else "insufficient_valid_temp_ticks_in_window",
        total_samples_evaluated=len(cyc.temp_samples),
    )


def combine_with_a_valve(
    temp_decision: OnlineDecision,
    cyc: CycleTelemetry,
    envelope: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> OnlineDecision:
    """Pre-defined appendix combination: temperature method OR Method A valve branch."""
    a_cfg = cfg["method_a"]
    valve_limit = np.asarray(envelope["valve_limit"], dtype=np.float64)
    v_hit, v_scorable, _ = _first_consecutive_hit(
        cyc.valve_val,
        cyc.valve_valid,
        valve_limit,
        int(a_cfg["valve_start_s"]),
        int(a_cfg["valve_stop_s"]),
        int(a_cfg["persistence_s"]),
    )
    t_hit = temp_decision.first_alarm_sec
    scorable = temp_decision.scorable or v_scorable
    if t_hit is not None and v_hit is not None:
        if t_hit < v_hit:
            hit, sig = t_hit, temp_decision.trigger_signal
        elif v_hit < t_hit:
            hit, sig = v_hit, "valve"
        else:
            hit, sig = t_hit, f"{temp_decision.trigger_signal}+valve"
    elif t_hit is not None:
        hit, sig = t_hit, temp_decision.trigger_signal
    elif v_hit is not None:
        hit, sig = v_hit, "valve"
    else:
        hit, sig = None, "none"

    return OnlineDecision(
        scorable=scorable,
        alarm=hit is not None,
        first_alarm_sec=hit,
        trigger_signal=sig,
        cycle_score=temp_decision.cycle_score,
        samples_until_alarm=_count_in_cycle_samples_up_to(cyc.temp_samples, hit),
        cold_start=temp_decision.cold_start,
        miss_or_unscorable_reason="" if scorable else temp_decision.miss_or_unscorable_reason,
        fallback_insufficient_history=temp_decision.fallback_insufficient_history,
        fallback_valve_invalid=temp_decision.fallback_valve_invalid,
        fallback_missing_reference=temp_decision.fallback_missing_reference,
        total_samples_evaluated=temp_decision.total_samples_evaluated,
    )
