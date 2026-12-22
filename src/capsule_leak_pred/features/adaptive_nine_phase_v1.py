"""Causal S2-S4 phase candidates for one 1 Hz curing cycle."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from capsule_leak_pred.features.pressure_exhaust_v1 import make_detector


_B_DETECTOR = make_detector("B")


@lru_cache(maxsize=8)
def _read_config(config_path: str) -> dict[str, Any]:
    """Read and validate one YAML mapping from disk."""
    import yaml

    with Path(config_path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, Mapping):
        raise ValueError(f"Detector configuration must be a mapping: {config_path}")
    return dict(config)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a fresh copy of cached UTF-8 YAML detector defaults."""
    config_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[3]
        / "configs"
        / "adaptive_nine_phase_v1.yaml"
    )
    return deepcopy(_read_config(str(config_path.resolve())))


def _merge_config(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively apply caller settings over the YAML defaults."""
    merged: dict[str, Any] = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _event(
    at: int | None = None,
    confirmed: int | None = None,
    reason: str = "not_observed",
) -> dict[str, int | str | None]:
    """Build one flat candidate and confirmation record."""
    return {"at": at, "confirmed": confirmed, "reason": reason}


def _relative(index: int | None, start: int) -> int | None:
    """Convert an absolute array index to seconds from the barcode."""
    return None if index is None else int(index - start)


def _finite_scalar(value: Any) -> float | None:
    """Return a finite numeric history value or ``None``."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _stable_windows(
    values: np.ndarray,
    lo: int,
    hi: int,
    window_s: int,
    max_range: float,
    max_slope: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return absolute starts, stable flags, and medians for complete windows."""
    lo = max(0, int(lo))
    hi = min(len(values) - 1, int(hi))
    width = max(2, int(window_s))
    if hi - lo + 1 < width:
        empty_int = np.empty(0, dtype=np.int64)
        empty_bool = np.empty(0, dtype=bool)
        empty_float = np.empty(0, dtype=np.float64)
        return empty_int, empty_bool, empty_float

    windows = sliding_window_view(values[lo : hi + 1], width)
    finite = np.isfinite(windows).all(axis=1)
    ranges = np.max(np.where(np.isfinite(windows), windows, -np.inf), axis=1) - np.min(
        np.where(np.isfinite(windows), windows, np.inf), axis=1
    )
    slopes = np.abs(windows[:, -1] - windows[:, 0]) / float(width - 1)
    stable = finite & (ranges <= float(max_range)) & (slopes <= float(max_slope))
    medians = np.median(windows, axis=1)
    starts = np.arange(lo, hi - width + 2, dtype=np.int64)
    return starts, stable, medians


def _first_run(mask: np.ndarray, run_length: int) -> tuple[int, int] | None:
    """Return offsets for the first complete true run and its confirmation."""
    width = max(1, int(run_length))
    if mask.size < width:
        return None
    windows = sliding_window_view(mask.astype(np.int8, copy=False), width)
    candidates = np.flatnonzero(np.sum(windows, axis=1) == width)
    if candidates.size == 0:
        return None
    first = int(candidates[0])
    return first, first + width - 1


def _pressure_low_reference(
    pressure: np.ndarray,
    start: int,
    config: Mapping[str, Any],
    history: Mapping[str, Any],
) -> tuple[float, float, str]:
    """Estimate a causal low baseline and noise from the initial local window."""
    p_cfg = config["pressure"]
    hist_low = _finite_scalar(history.get("low_ref"))
    hist_noise = _finite_scalar(history.get("noise_ref"))
    count = max(2, int(p_cfg["low_baseline_samples"]))
    min_noise = float(p_cfg["minimum_noise_bar"])
    prefix_lo = max(0, start - 90)
    prefix_starts, prefix_stable, prefix_medians = _stable_windows(
        pressure,
        prefix_lo,
        start - 1,
        count,
        float(p_cfg["low_stability_range_bar"]),
        float(p_cfg["high_platform_slope_bar"]),
    )
    prefix_rows = np.flatnonzero(prefix_stable)
    if prefix_rows.size:
        # The lowest stable pre-barcode band is the best visible low reference.
        row = int(prefix_rows[int(np.argmin(prefix_medians[prefix_rows]))])
        low = float(prefix_medians[row])
        at = int(prefix_starts[row])
        window = pressure[at : at + count]
        mad = float(np.median(np.abs(window - np.median(window))))
        return low, max(min_noise, 1.4826 * mad), "pre_barcode_pressure_plateau"

    if hist_low is not None:
        source = "history_initial_estimate"
        low = hist_low
        noise = max(min_noise, hist_noise if hist_noise is not None else min_noise)
    else:
        initial = pressure[start : min(len(pressure), start + count)]
        finite_idx = np.flatnonzero(np.isfinite(initial))
        if finite_idx.size:
            # Fix the cold-start reference from the first available read so a
            # later suffix cannot move the baseline of an already published event.
            source = "cycle_first_finite_sample"
            low = float(initial[int(finite_idx[0])])
            noise = min_noise
        else:
            source = "unavailable"
            low = 0.0
            noise = max(min_noise, hist_noise if hist_noise is not None else min_noise)
    return low, noise, source


def _find_pressure_rise(
    pressure: np.ndarray,
    start: int,
    low: float,
    noise: float,
    config: Mapping[str, Any],
    *,
    trend_start: int | None = None,
    min_height_above_low: float | None = None,
) -> tuple[int, int] | None:
    """Find the first sustained positive pressure trend after its allowed start."""
    p_cfg = config["pressure"]
    width = max(2, int(p_cfg["rise_window_s"]))
    first_start = (
        max(0, start - width + 1)
        if trend_start is None
        else max(0, int(trend_start))
    )
    if first_start >= pressure.size:
        return None
    segment = pressure[first_start:]
    if segment.size < width:
        return None
    windows = sliding_window_view(segment, width)
    diffs = np.diff(windows, axis=1)
    finite = np.isfinite(windows).all(axis=1)
    non_decreasing = diffs >= -max(noise, 0.0)
    non_decreasing_fraction = np.mean(non_decreasing, axis=1)
    net_rise = windows[:, -1] - windows[:, 0]
    required_height = (
        float(p_cfg["rise_min_height_above_low_bar"])
        if min_height_above_low is None
        else float(min_height_above_low)
    )
    enough_height = np.max(windows, axis=1) >= low + required_height
    minimum_net_rise = max(
        float(p_cfg["rise_min_delta_bar"]),
        float(p_cfg["rise_noise_multiplier"]) * float(noise),
    )
    confirmed = (
        finite
        & enough_height
        & (net_rise >= minimum_net_rise)
        & (
            non_decreasing_fraction
            >= float(p_cfg["rise_non_decreasing_fraction"])
        )
    )
    absolute_ends = first_start + np.arange(confirmed.size) + width - 1
    earliest_end = start if trend_start is None else int(trend_start)
    candidates = np.flatnonzero(confirmed & (absolute_ends >= earliest_end))
    if candidates.size == 0:
        return None
    window_start = int(first_start + int(candidates[0]))
    window = pressure[window_start : window_start + width]
    if trend_start is None:
        crosses_height = np.flatnonzero(window >= low + required_height)
        at = window_start + (int(crosses_height[0]) if crosses_height.size else 0)
    else:
        first_rising = np.flatnonzero(np.diff(window) > 0.0)
        at = window_start + (int(first_rising[0]) + 1 if first_rising.size else 0)
    confirmed_at = max(start, window_start + width - 1)
    return at, confirmed_at


def _find_stable_platform(
    pressure: np.ndarray,
    lo: int,
    low_level: float,
    config: Mapping[str, Any],
    *,
    window_name: str,
    range_name: str,
    slope_name: str,
    min_height: float,
    below_level: float | None = None,
    min_drop_below_level: float = 0.0,
) -> tuple[int, int, float] | None:
    """Return the first stable platform within configured pressure bounds."""
    p_cfg = config["pressure"]
    starts, stable, medians = _stable_windows(
        pressure,
        lo,
        len(pressure) - 1,
        int(p_cfg[window_name]),
        float(p_cfg[range_name]),
        float(p_cfg[slope_name]),
    )
    qualifies = stable & (medians >= low_level + float(min_height))
    if below_level is not None:
        qualifies &= medians <= float(below_level) - float(min_drop_below_level)
    idx = np.flatnonzero(qualifies)
    if idx.size == 0:
        return None
    row = int(idx[0])
    at = int(starts[row])
    confirmed = at + max(2, int(p_cfg[window_name])) - 1
    return at, confirmed, float(medians[row])


def _find_level_drop(
    pressure: np.ndarray,
    lo: int,
    level: float,
    departure_bar: float,
    confirm_samples: int,
) -> tuple[int, int] | None:
    """Return the first persistent drop below a frozen platform level."""
    threshold = float(level) - float(departure_bar)
    offsets = _first_run(np.isfinite(pressure[lo:]) & (pressure[lo:] <= threshold), confirm_samples)
    if offsets is None:
        return None
    at, confirmed = offsets
    return lo + at, lo + confirmed


def _find_fast_exhaust_drop(
    pressure: np.ndarray,
    lo: int,
    level: float,
    departure_bar: float,
    noise: float,
    config: Mapping[str, Any],
) -> tuple[int, int] | None:
    """Find a short, sustained pressure drop distinct from a slow ramp."""
    p_cfg = config["pressure"]
    width = max(2, int(p_cfg["p4a_fast_window_s"]))
    hi = len(pressure)
    lo = max(0, int(lo))
    if hi - lo < width:
        return None
    windows = sliding_window_view(pressure[lo:hi], width)
    finite = np.isfinite(windows).all(axis=1)
    differences = np.diff(windows, axis=1)
    falling_fraction = np.mean(differences < -max(float(noise), 0.0), axis=1)
    net_drop = windows[:, 0] - windows[:, -1]
    min_drop = max(
        float(p_cfg["p4a_fast_drop_bar"]),
        float(p_cfg["noise_departure_multiplier"]) * float(noise),
        float(departure_bar),
    )
    reached_departure = windows[:, -1] <= float(level) - float(departure_bar)
    qualifies = (
        finite
        & (net_drop >= min_drop)
        & (falling_fraction >= float(p_cfg["p4a_min_falling_fraction"]))
        & reached_departure
    )
    rows = np.flatnonzero(qualifies)
    if rows.size == 0:
        return None
    row = int(rows[0])
    window = windows[row]
    falling = np.flatnonzero(np.diff(window) < 0.0)
    at = lo + row + (int(falling[0]) + 1 if falling.size else 0)
    confirmed = lo + row + width - 1
    return at, confirmed


def _detect_p0(
    pressure: np.ndarray,
    valve: np.ndarray | None,
    start: int,
    low_level: float,
    config: Mapping[str, Any],
) -> dict[str, int | str | None]:
    """Find a small forming step or a sustained valve opening before P1."""
    p_cfg = config["pressure"]
    pulse_cfg = config["pulse"]
    stop = min(len(pressure), start + int(p_cfg["p0_search_window_s"]))

    pressure_event = _event(reason="no_independent_forming_evidence")
    step_min = float(p_cfg["p0_step_min_bar"])
    step_max = float(p_cfg["p0_step_max_bar"])
    starts, stable, medians = _stable_windows(
        pressure,
        start,
        stop - 1,
        min(5, int(p_cfg["low_baseline_samples"])),
        float(p_cfg["low_stability_range_bar"]),
        float(p_cfg["p0_step_slope_bar_per_s"]),
    )
    qualifies = stable & (medians >= low_level + step_min) & (medians <= low_level + step_max)
    rows = np.flatnonzero(qualifies)
    if rows.size:
        row = int(rows[0])
        at = int(starts[row])
        confirmed = at + min(5, int(p_cfg["low_baseline_samples"])) - 1
        pressure_event = _event(
            _relative(at, start),
            _relative(confirmed, start),
            "small_pressure_step",
        )
    elif stop - start < int(p_cfg["p0_search_window_s"]):
        pressure_event = _event(reason="forming_evidence_search_truncated")

    valve_event: dict[str, int | str | None] | None = None
    if valve is not None:
        threshold = float(pulse_cfg["valve_open_threshold"])
        segment = valve[start:stop]
        open_mask = np.isfinite(segment) & (segment > threshold)
        run = _first_run(open_mask, 2)
        if run is not None:
            run_at, run_confirmed = run
            absolute_at = start + run_at
            if absolute_at == start or not (
                np.isfinite(valve[absolute_at - 1]) and valve[absolute_at - 1] > threshold
            ):
                valve_event = _event(
                    _relative(absolute_at, start),
                    _relative(start + run_confirmed, start),
                    "valve_open_transition",
                )

    confirmed_events = [
        (event, priority)
        for event, priority in ((pressure_event, 0), (valve_event, 1))
        if event is not None and event["confirmed"] is not None
    ]
    if confirmed_events:
        confirmed_events.sort(key=lambda item: (int(item[0]["confirmed"]), item[1]))
        return confirmed_events[0][0]
    if valve_event is not None and valve_event["at"] is not None:
        return valve_event
    return pressure_event


def _detect_p2b(
    temperature: np.ndarray | None,
    pressure: np.ndarray,
    start: int,
    p2a_confirmed: int | None,
    high_level: float | None,
    config: Mapping[str, Any],
) -> dict[str, int | str | None]:
    """Find observed cooling followed by thermal settling on the high plateau."""
    if temperature is None:
        return _event(reason="temperature_missing")
    if p2a_confirmed is None or high_level is None:
        return _event(reason="high_pressure_platform_unconfirmed")

    t_cfg = config["thermal"]
    p_cfg = config["pressure"]
    lo = p2a_confirmed
    hi = min(len(temperature), len(pressure)) - 1
    width = max(2, int(t_cfg["settle_window_s"]))
    starts, stable, _ = _stable_windows(
        temperature,
        lo,
        hi,
        width,
        float(t_cfg["settle_range_c"]),
        float(t_cfg["settle_slope_c_per_s"]),
    )
    if starts.size == 0:
        return _event(reason="thermal_window_truncated")
    pressure_windows = sliding_window_view(pressure[lo : hi + 1], width)
    pressure_finite = np.isfinite(pressure_windows).all(axis=1)
    pressure_ranges = np.max(
        np.where(np.isfinite(pressure_windows), pressure_windows, -np.inf), axis=1
    ) - np.min(np.where(np.isfinite(pressure_windows), pressure_windows, np.inf), axis=1)
    pressure_centers = np.median(pressure_windows, axis=1)
    pressure_on_high_platform = (
        pressure_finite
        & (pressure_ranges <= float(p_cfg["high_platform_range_bar"]))
        & (
            np.abs(pressure_centers - float(high_level))
            <= float(p_cfg["p2b_pressure_tolerance_bar"])
        )
    )
    local = temperature[lo : hi + 1]
    safe = np.where(np.isfinite(local), local, -np.inf)
    running_peak = np.maximum.accumulate(safe)
    end_indices = starts + width - 1
    local_end_indices = end_indices - lo
    end_temps = temperature[end_indices]
    cooled = (
        np.isfinite(end_temps)
        & (
            running_peak[local_end_indices] - end_temps
            >= float(t_cfg["minimum_cooling_from_observed_peak_c"])
        )
    )
    rows = np.flatnonzero(stable & cooled & pressure_on_high_platform)
    if rows.size == 0:
        return _event(reason="thermal_split_not_observable")
    row = int(rows[0])
    at = int(starts[row])
    return _event(_relative(at, start), _relative(at + width - 1, start), "cooling_settled")


def _detect_relative_anchor(
    pressure: np.ndarray,
    start: int,
    p4a_at: int | None,
    low_level: float,
    mid_level: float | None,
    noise: float,
    config: Mapping[str, Any],
) -> dict[str, int | str | None]:
    """Find the relative M-to-L pressure crossing without changing B's zero."""
    if p4a_at is None:
        return _event(reason="physical_exhaust_candidate_unavailable")
    if mid_level is None:
        return _event(reason="mid_pressure_platform_unavailable")
    p_cfg = config["pressure"]
    span = float(mid_level - low_level)
    minimum_span = max(
        float(p_cfg["relative_anchor_min_span_bar"]),
        float(p_cfg["relative_anchor_noise_multiplier"]) * float(noise),
    )
    if not np.isfinite(span) or span <= minimum_span:
        return _event(reason="baseline_span_not_resolvable")

    fraction = float(p_cfg["relative_anchor_fraction"])
    threshold = low_level + fraction * span
    offsets = _first_run(
        np.isfinite(pressure[p4a_at:]) & (pressure[p4a_at:] <= threshold),
        int(p_cfg["relative_anchor_confirm_samples"]),
    )
    if offsets is None:
        return _event(reason="relative_pressure_crossing_unconfirmed")
    at, confirmed = offsets
    return _event(
        _relative(p4a_at + at, start),
        _relative(p4a_at + confirmed, start),
        "relative_mid_to_low_crossing",
    )


def _find_low_settle(
    pressure: np.ndarray,
    lo: int,
    low_level: float,
    config: Mapping[str, Any],
) -> tuple[int, int] | None:
    """Find a stable return to the initial low-pressure level."""
    p_cfg = config["pressure"]
    width = max(2, int(p_cfg["low_platform_window_s"]))
    starts, stable, medians = _stable_windows(
        pressure,
        lo,
        len(pressure) - 1,
        width,
        float(p_cfg["low_platform_range_bar"]),
        float(p_cfg["high_platform_slope_bar"]),
    )
    qualifies = stable & (
        np.abs(medians - low_level) <= float(p_cfg["low_platform_tolerance_bar"])
    )
    rows = np.flatnonzero(qualifies)
    if rows.size == 0:
        return None
    at = int(starts[int(rows[0])])
    return at, at + width - 1


def _detect_unload_pulse(
    pressure: np.ndarray,
    valve: np.ndarray | None,
    start: int,
    low_settle_confirmed: int | None,
    low_level: float,
    config: Mapping[str, Any],
) -> dict[str, int | str | None]:
    """Confirm a short pressure rise and return after the low-pressure tail."""
    if low_settle_confirmed is None:
        return _event(reason="low_pressure_platform_unconfirmed")
    pulse_cfg = config["pulse"]
    p_cfg = config["pressure"]
    search_start = min(
        len(pressure), low_settle_confirmed + 1 + int(pulse_cfg["low_samples_before_search"])
    )
    threshold = low_level + float(pulse_cfg["minimum_pressure_rise_bar"])
    high = np.flatnonzero(np.isfinite(pressure[search_start:]) & (pressure[search_start:] >= threshold))
    if high.size:
        at = search_start + int(high[0])
        return_limit = min(len(pressure) - 1, at + int(pulse_cfg["maximum_return_s"]))
        returns = np.flatnonzero(
            np.isfinite(pressure[at + 1 : return_limit + 1])
            & (
                pressure[at + 1 : return_limit + 1]
                <= low_level + float(p_cfg["low_platform_tolerance_bar"])
            )
        )
        if returns.size:
            confirmed = at + 1 + int(returns[0])
            reason = "pressure_pulse_confirmed"
            if valve is None or not np.isfinite(valve[at:confirmed + 1]).any():
                reason = "pressure_pulse_confirmed_valve_missing"
            elif not np.any(np.diff(valve[at:confirmed + 1]) != 0):
                reason = "pressure_rebound_without_valve_transition"
            return _event(_relative(at, start), _relative(confirmed, start), reason)
        return _event(_relative(at, start), reason="pulse_return_not_observed")

    enough_observation = len(pressure) - 1 >= low_settle_confirmed + int(pulse_cfg["observation_s"])
    if enough_observation:
        reason = "no_pressure_pulse_observed"
        if valve is None or not np.isfinite(valve[search_start:]).any():
            reason = "no_pressure_pulse_valve_missing"
        return _event(reason=reason)
    return _event(reason="pulse_observation_truncated")


def _detect_vacuum_and_end(
    pressure: np.ndarray,
    start: int,
    search_start: int | None,
    low_level: float,
    config: Mapping[str, Any],
) -> tuple[dict[str, int | str | None], dict[str, int | str | None]]:
    """Confirm measurable negative pressure and its observed recovery."""
    if search_start is None or search_start >= len(pressure):
        return _event(reason="vacuum_search_not_reached"), _event(reason="cycle_end_not_observed")
    v_cfg = config["vacuum"]
    below = np.isfinite(pressure[search_start:]) & (
        pressure[search_start:] < low_level - float(v_cfg["minimum_below_low_bar"])
    )
    run = _first_run(below, int(v_cfg["confirm_samples"]))
    if run is None:
        return _event(reason="vacuum_not_observed"), _event(reason="cycle_end_not_observed")
    at_offset, confirmed_offset = run
    at = search_start + at_offset
    confirmed = search_start + confirmed_offset
    p4b = _event(_relative(at, start), _relative(confirmed, start), "negative_pressure_confirmed")

    recovered = np.isfinite(pressure[confirmed:]) & (
        pressure[confirmed:] >= low_level - float(v_cfg["exit_tolerance_bar"])
    )
    exit_run = _first_run(recovered, int(v_cfg["exit_confirm_samples"]))
    if exit_run is None:
        end = _event(reason="vacuum_exit_not_observed")
    else:
        exit_at, exit_confirmed = exit_run
        end = _event(
            _relative(confirmed + exit_at, start),
            _relative(confirmed + exit_confirmed, start),
            "vacuum_exit_confirmed",
        )
    return p4b, end


def _apply_phase_order_guards(result: dict[str, Any]) -> None:
    """Mark a late earlier-stage candidate unknown when its successor was known.

    The candidate is invalidated only if the successor had already confirmed by
    the candidate's own confirmation time. A later-arriving successor therefore
    cannot rewrite a boundary that was already published.
    """
    for earlier_name, later_name in (
        ("p0", "p1"),
        ("p2b", "p3a"),
        ("b", "p4b"),
        ("b", "end"),
    ):
        earlier = result[earlier_name]
        later = result[later_name]
        earlier_at = earlier.get("at")
        earlier_confirmed = earlier.get("confirmed")
        later_at = later.get("at")
        later_confirmed = later.get("confirmed")
        if (
            earlier_at is not None
            and earlier_confirmed is not None
            and later_at is not None
            and later_confirmed is not None
            and int(earlier_at) >= int(later_at)
            and int(later_confirmed) <= int(earlier_confirmed)
        ):
            result[earlier_name] = {
                "at": int(earlier_at),
                "confirmed": None,
                "reason": f"phase_order_conflict_after_{later_name}",
            }

    relative = result["anchor_rel"]
    p4a = result["p4a"]
    if (
        relative.get("confirmed") is not None
        and p4a.get("confirmed") is not None
        and int(relative["confirmed"]) < int(p4a["confirmed"])
    ):
        result["anchor_rel"] = {
            "at": relative.get("at"),
            "confirmed": int(p4a["confirmed"]),
            "reason": "relative_crossing_confirmed_after_p4a_dependency",
        }


def detect_cycle(
    pressure: np.ndarray,
    temperature: np.ndarray | None = None,
    valve: np.ndarray | None = None,
    *,
    start: int = 0,
    history: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect causally supported phase entries for one barcode-bounded cycle.

    Inputs are equal-length 1 Hz arrays. The caller must stop the arrays before
    the next barcode; ``start`` is that barcode's index. Candidate ``at`` times
    may precede the barcode by one local trend window, while their confirmation
    is clamped to information available at or after the barcode. Optional
    history contains only ``low_ref``, ``high_ref``, and ``noise_ref`` pressure
    scalars from earlier eligible cycles.
    """
    p = np.asarray(pressure, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("pressure must be a one-dimensional array")
    if p.size == 0:
        raise ValueError("pressure must contain at least one sample")
    if isinstance(start, bool) or int(start) != start or not 0 <= int(start) < p.size:
        raise ValueError("start must be an in-range integer array index")
    start = int(start)

    def optional_channel(values: np.ndarray | None, name: str) -> np.ndarray | None:
        if values is None:
            return None
        channel = np.asarray(values, dtype=np.float64)
        if channel.ndim != 1 or channel.size != p.size:
            raise ValueError(f"{name} must be one-dimensional and match pressure length")
        return channel

    temp = optional_channel(temperature, "temperature")
    valve_values = optional_channel(valve, "valve")
    history_values: Mapping[str, Any] = history if isinstance(history, Mapping) else {}
    cfg = load_config() if config is None else _merge_config(load_config(), config)

    result: dict[str, Any] = {
        key: _event(reason="not_observed")
        for key in (
            "p0",
            "p1",
            "p2a",
            "p2b",
            "p3a",
            "p3b",
            "p4a",
            "b",
            "p4b",
            "low_settle",
            "end",
            "anchor_b",
            "anchor_rel",
        )
    }
    if not np.isfinite(p[start:]).any():
        result["p0"] = _event(reason="pressure_missing")
        result["p1"] = _event(reason="pressure_missing")
        for key in (
            "p2a",
            "p2b",
            "p3a",
            "p3b",
            "p4a",
            "b",
            "p4b",
            "low_settle",
            "end",
            "anchor_rel",
        ):
            result[key] = _event(reason="pressure_missing")
        valid, mark, _, reason = _B_DETECTOR(p, start, None, len(p) - 1, {})
        result["anchor_b"] = _event(
            _relative(mark, start),
            _relative(mark, start) if valid else None,
            "pressure_crossing_confirmed" if valid else reason,
        )
        return result

    low_level, noise, low_source = _pressure_low_reference(p, start, cfg, history_values)
    p0_event = _detect_p0(p, valve_values, start, low_level, cfg)
    pressure_p0_event = _detect_p0(p, None, start, low_level, cfg)
    initial_rise = _find_pressure_rise(p, start, low_level, noise, cfg)
    p0_confirmed_relative = pressure_p0_event["confirmed"]
    if p0_confirmed_relative is not None and (
        initial_rise is None
        or start + int(p0_confirmed_relative) < int(initial_rise[1])
    ):
        rise = _find_pressure_rise(
            p,
            start,
            low_level,
            noise,
            cfg,
            trend_start=start + int(p0_confirmed_relative) + 1,
            min_height_above_low=float(cfg["pressure"]["rise_after_p0_min_delta_bar"]),
        )
    else:
        rise = initial_rise
    result["p0"] = p0_event
    if rise is None:
        p1_at = None
        p1_confirmed = None
        result["p1"] = _event(reason="main_pressure_rise_unconfirmed")
    else:
        p1_at, p1_confirmed = rise
        if p1_at < start:
            p1_confirmed = max(start, p1_confirmed)
        result["p1"] = _event(
            _relative(p1_at, start),
            _relative(p1_confirmed, start),
            "sustained_pressure_rise",
        )

    if p1_confirmed is None:
        result["p2a"] = _event(reason="main_pressure_rise_unconfirmed")
        result["p2b"] = _detect_p2b(temp, p, start, None, None, cfg)
        result["p3a"] = _event(reason="high_pressure_platform_unconfirmed")
        result["p3b"] = _event(reason="high_pressure_platform_unconfirmed")
        result["p4a"] = _event(reason="mid_pressure_platform_unavailable")
        result["b"] = _event(reason="exhaust_not_confirmed")
        result["p4b"] = _event(reason="vacuum_search_not_reached")
        result["low_settle"] = _event(reason="low_pressure_platform_unconfirmed")
        result["end"] = _event(reason="cycle_end_not_observed")
        result["anchor_rel"] = _event(reason="physical_exhaust_unconfirmed")
    else:
        high = _find_stable_platform(
            p,
            p1_confirmed,
            low_level,
            cfg,
            window_name="high_platform_window_s",
            range_name="high_platform_range_bar",
            slope_name="high_platform_slope_bar",
            min_height=float(cfg["pressure"]["high_min_rise_bar"]),
        )
        if high is None:
            result["p2a"] = _event(reason="high_pressure_platform_unconfirmed")
            result["p2b"] = _detect_p2b(temp, p, start, None, None, cfg)
            result["p3a"] = _event(reason="high_pressure_platform_unconfirmed")
            result["p3b"] = _event(reason="high_pressure_platform_unconfirmed")
            result["p4a"] = _event(reason="high_pressure_platform_unconfirmed")
            result["b"] = _event(reason="exhaust_not_confirmed")
            result["p4b"] = _event(reason="vacuum_search_not_reached")
            result["low_settle"] = _event(reason="low_pressure_platform_unconfirmed")
            result["end"] = _event(reason="cycle_end_not_observed")
            result["anchor_rel"] = _event(reason="high_pressure_platform_unconfirmed")
        else:
            p2a_at, p2a_confirmed, high_level = high
            result["p2a"] = _event(
                _relative(p2a_at, start),
                _relative(p2a_confirmed, start),
                "stable_high_pressure_platform",
            )

            p3a_raw = _find_level_drop(
                p,
                p2a_confirmed,
                high_level,
                max(
                    float(cfg["pressure"]["p3a_departure_bar"]),
                    float(cfg["pressure"]["noise_departure_multiplier"]) * noise,
                ),
                int(cfg["pressure"]["p3a_confirm_samples"]),
            )
            if p3a_raw is None:
                p3a_at = None
                p3a_confirmed = None
                result["p3a"] = _event(reason="high_pressure_departure_unconfirmed")
            else:
                p3a_at, p3a_confirmed = p3a_raw
                result["p3a"] = _event(
                    _relative(p3a_at, start),
                    _relative(p3a_confirmed, start),
                    "sustained_departure_from_high_platform",
                )

            result["p2b"] = _detect_p2b(temp, p, start, p2a_confirmed, high_level, cfg)
            mid = (
                None
                if p3a_confirmed is None
                else _find_stable_platform(
                    p,
                    p3a_confirmed,
                    low_level,
                    cfg,
                    window_name="mid_platform_window_s",
                    range_name="mid_platform_range_bar",
                    slope_name="mid_platform_slope_bar",
                    min_height=float(cfg["pressure"]["mid_min_height_above_low_bar"]),
                    below_level=high_level,
                    min_drop_below_level=float(
                        cfg["pressure"]["mid_min_drop_from_high_bar"]
                    ),
                )
            )
            if mid is None:
                mid_level = None
                result["p3b"] = _event(reason="mid_pressure_platform_not_observed")
                result["p4a"] = _event(reason="mid_pressure_platform_unavailable")
                p4a_confirmed_abs = None
            else:
                p3b_at, p3b_confirmed, mid_level = mid
                result["p3b"] = _event(
                    _relative(p3b_at, start),
                    _relative(p3b_confirmed, start),
                    "stable_mid_pressure_platform",
                )
                p4a_raw = _find_fast_exhaust_drop(
                    p,
                    p3b_confirmed,
                    mid_level,
                    float(cfg["pressure"]["p4a_departure_bar"]),
                    noise,
                    cfg,
                )
                if p4a_raw is None:
                    p4a_confirmed_abs = None
                    result["p4a"] = _event(reason="mid_pressure_departure_unconfirmed")
                else:
                    p4a_at, p4a_confirmed_abs = p4a_raw
                    result["p4a"] = _event(
                        _relative(p4a_at, start),
                        _relative(p4a_confirmed_abs, start),
                        "sustained_departure_from_mid_platform",
                    )

            result["anchor_rel"] = _detect_relative_anchor(
                p,
                start,
                None if result["p4a"]["at"] is None else start + int(result["p4a"]["at"]),
                low_level,
                mid_level,
                noise,
                cfg,
            )

            low_settle = (
                None
                if p4a_confirmed_abs is None
                else _find_low_settle(p, p4a_confirmed_abs, low_level, cfg)
            )
            if low_settle is None:
                low_settle_confirmed = None
                result["low_settle"] = _event(reason="low_pressure_platform_unconfirmed")
                result["b"] = _event(reason="low_pressure_platform_unconfirmed")
            else:
                low_settle_at, low_settle_confirmed = low_settle
                result["low_settle"] = _event(
                    _relative(low_settle_at, start),
                    _relative(low_settle_confirmed, start),
                    "stable_return_to_low_pressure",
                )
                result["b"] = _detect_unload_pulse(
                    p,
                    valve_values,
                    start,
                    low_settle_confirmed,
                    low_level,
                    cfg,
                )
            vacuum_search = (
                None
                if low_settle_confirmed is None
                else low_settle_confirmed + 1
            )
            p4b_event, end_event = _detect_vacuum_and_end(
                p,
                start,
                vacuum_search,
                low_level,
                cfg,
            )
            result["p4b"] = p4b_event
            result["end"] = end_event

    valid, mark, _, reason = _B_DETECTOR(p, start, None, len(p) - 1, {})
    result["anchor_b"] = _event(
        _relative(mark, start),
        _relative(mark, start) if valid and mark is not None else None,
        "pressure_crossing_confirmed" if valid else reason,
    )
    result["diagnostics"] = {
        "low_pressure_reference_bar": float(low_level),
        "pressure_noise_bar": float(noise),
        "low_reference_source": low_source,
        "history_high_ref_bar": _finite_scalar(history_values.get("high_ref")),
        "cycle_end_is_array_boundary": False,
    }
    _apply_phase_order_guards(result)
    return result
