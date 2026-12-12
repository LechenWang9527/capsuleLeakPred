"""Causal phase-local sensor summaries and cross-phase physical indicators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from capsule_leak_pred.data.segmentation import CycleSegmentationResult

PHASES = ("P0", "P1", "P2A", "P2B", "P3A", "P3B", "P4A", "B", "P4B")

TEMPERATURE_SUFFIXES = (
    "mean_c",
    "median_c",
    "std_c",
    "min_c",
    "max_c",
    "p25_c",
    "p75_c",
    "p90_c",
    "p95_c",
    "rise_slope_c_per_s",
    "fall_slope_c_per_s",
    "mean_abs_step_c",
    "rel_to_prior_min_mean_c",
)
VALVE_SUFFIXES = (
    "mean_pct",
    "max_pct",
    "min_pct",
    "std_pct",
    "mean_abs_rate_pct_per_s",
    "switch_count",
    "frequent_switch",
)
PRESSURE_SUFFIXES = (
    "mean_bar",
    "max_bar",
    "min_bar",
    "std_bar",
    "mean_abs_rate_bar_per_s",
    "trend_bar_per_s",
)
SPECIAL_FEATURES = (
    "temp_P2A_drop_c",
    "temp_P2A_rebound_c",
    "temp_P4A_rise_c",
    "temp_P4A_rise_defined",
    "temp_P4A_peak_c",
    "temp_P4A_time_to_peak_s",
    "temp_P4B_early_rise_c",
    "temp_P4B_early_rise_slope_c_per_s",
    "temp_steady_mean_c",
    "temp_steady_peak_c",
    "temp_steady_std_c",
    "temp_release_range_c",
    "valve_steady_std_pct",
    "valve_steady_stable_lt_2_pct",
    "valve_P4A_open_to_zero_rate_pct_per_s",
    "valve_P4A_open_to_zero_observed",
    "pressure_P4A_decay_to_zero_s",
    "pressure_P4A_decay_to_zero_observed",
    "pressure_P4A_decay_to_zero_floor_s",
    "pressure_P4A_decay_to_zero_floor_observed",
    "pressure_steady_std_bar",
    "cross_steady_temp_pressure_corr",
    "cross_steady_temp_pressure_corr_defined",
    "cross_steady_temp_valve_corr",
    "cross_steady_temp_valve_corr_defined",
    "cross_P4A_rise_valve_mean_pct",
    "cross_P4A_rise_pressure_std_bar",
    "cross_steady_valve_to_pressure_std_ratio",
    "cross_steady_valve_to_pressure_std_ratio_defined",
)

COUNT_FEATURES = tuple(f"valve_{phase}_switch_count" for phase in PHASES)
FLAG_FEATURES = tuple(f"valve_{phase}_frequent_switch" for phase in PHASES) + (
    "temp_P4A_rise_defined",
    "valve_steady_stable_lt_2_pct",
    "valve_P4A_open_to_zero_observed",
    "pressure_P4A_decay_to_zero_observed",
    "pressure_P4A_decay_to_zero_floor_observed",
    "cross_steady_temp_pressure_corr_defined",
    "cross_steady_temp_valve_corr_defined",
    "cross_steady_valve_to_pressure_std_ratio_defined",
)


def phase_feature_columns() -> list[str]:
    """Return the canonical 263-column base feature order."""
    return (
        [f"temp_{phase}_{suffix}" for phase in PHASES for suffix in TEMPERATURE_SUFFIXES]
        + [f"valve_{phase}_{suffix}" for phase in PHASES for suffix in VALVE_SUFFIXES]
        + [f"pressure_{phase}_{suffix}" for phase in PHASES for suffix in PRESSURE_SUFFIXES]
        + list(SPECIAL_FEATURES)
    )


def feature_columns() -> list[str]:
    """Return the canonical phase-sensor feature order."""
    return phase_feature_columns()


def continuous_feature_columns() -> list[str]:
    """Return the 237 base features eligible for robust rolling transforms."""
    discrete = set(COUNT_FEATURES) | set(FLAG_FEATURES)
    return [name for name in phase_feature_columns() if name not in discrete]


def feature_units() -> dict[str, str]:
    """Map canonical features to physical or indicator units."""
    units: dict[str, str] = {}
    for phase in PHASES:
        for suffix in TEMPERATURE_SUFFIXES:
            units[f"temp_{phase}_{suffix}"] = "C/s" if suffix.endswith("_per_s") else "C"
        for suffix in VALVE_SUFFIXES:
            if suffix == "mean_abs_rate_pct_per_s":
                unit = "percentage_points/s"
            elif suffix == "switch_count":
                unit = "count"
            elif suffix == "frequent_switch":
                unit = "0/1"
            else:
                unit = "percentage_points"
            units[f"valve_{phase}_{suffix}"] = unit
        for suffix in PRESSURE_SUFFIXES:
            units[f"pressure_{phase}_{suffix}"] = "bar/s" if suffix.endswith("_per_s") else "bar"

    units.update(
        {
            "temp_P2A_drop_c": "C",
            "temp_P2A_rebound_c": "C",
            "temp_P4A_rise_c": "C",
            "temp_P4A_rise_defined": "0/1",
            "temp_P4A_peak_c": "C",
            "temp_P4A_time_to_peak_s": "s",
            "temp_P4B_early_rise_c": "C",
            "temp_P4B_early_rise_slope_c_per_s": "C/s",
            "temp_steady_mean_c": "C",
            "temp_steady_peak_c": "C",
            "temp_steady_std_c": "C",
            "temp_release_range_c": "C",
            "valve_steady_std_pct": "percentage_points",
            "valve_steady_stable_lt_2_pct": "0/1",
            "valve_P4A_open_to_zero_rate_pct_per_s": "percentage_points/s",
            "valve_P4A_open_to_zero_observed": "0/1",
            "pressure_P4A_decay_to_zero_s": "s",
            "pressure_P4A_decay_to_zero_observed": "0/1",
            "pressure_P4A_decay_to_zero_floor_s": "s",
            "pressure_P4A_decay_to_zero_floor_observed": "0/1",
            "pressure_steady_std_bar": "bar",
            "cross_steady_temp_pressure_corr": "correlation",
            "cross_steady_temp_pressure_corr_defined": "0/1",
            "cross_steady_temp_valve_corr": "correlation",
            "cross_steady_temp_valve_corr_defined": "0/1",
            "cross_P4A_rise_valve_mean_pct": "percentage_points",
            "cross_P4A_rise_pressure_std_bar": "bar",
            "cross_steady_valve_to_pressure_std_ratio": "percentage_points/bar",
            "cross_steady_valve_to_pressure_std_ratio_defined": "0/1",
        }
    )
    return units


def feature_source_phases() -> dict[str, tuple[str, ...]]:
    """Map each feature to the physical phases used by its definition."""
    sources = {
        f"{family}_{phase}_{suffix}": (phase,)
        for family, suffixes in (
            ("temp", TEMPERATURE_SUFFIXES),
            ("valve", VALVE_SUFFIXES),
            ("pressure", PRESSURE_SUFFIXES),
        )
        for phase in PHASES
        for suffix in suffixes
    }
    sources.update(
        {
            "temp_P2A_drop_c": ("P2A",),
            "temp_P2A_rebound_c": ("P2A",),
            "temp_P4A_rise_c": ("P4A",),
            "temp_P4A_rise_defined": ("P4A",),
            "temp_P4A_peak_c": ("P4A",),
            "temp_P4A_time_to_peak_s": ("P4A",),
            "temp_P4B_early_rise_c": ("P4B",),
            "temp_P4B_early_rise_slope_c_per_s": ("P4B",),
            "temp_steady_mean_c": ("P2B", "P3B"),
            "temp_steady_peak_c": ("P2B", "P3B"),
            "temp_steady_std_c": ("P2B", "P3B"),
            "temp_release_range_c": ("P4A", "P4B"),
            "valve_steady_std_pct": ("P2B", "P3B"),
            "valve_steady_stable_lt_2_pct": ("P2B", "P3B"),
            "valve_P4A_open_to_zero_rate_pct_per_s": ("P4A",),
            "valve_P4A_open_to_zero_observed": ("P4A",),
            "pressure_P4A_decay_to_zero_s": ("P4A",),
            "pressure_P4A_decay_to_zero_observed": ("P4A",),
            "pressure_P4A_decay_to_zero_floor_s": ("P4A",),
            "pressure_P4A_decay_to_zero_floor_observed": ("P4A",),
            "pressure_steady_std_bar": ("P2B", "P3B"),
            "cross_steady_temp_pressure_corr": ("P2B", "P3B"),
            "cross_steady_temp_pressure_corr_defined": ("P2B", "P3B"),
            "cross_steady_temp_valve_corr": ("P2B", "P3B"),
            "cross_steady_temp_valve_corr_defined": ("P2B", "P3B"),
            "cross_P4A_rise_valve_mean_pct": ("P4A",),
            "cross_P4A_rise_pressure_std_bar": ("P4A",),
            "cross_steady_valve_to_pressure_std_ratio": ("P2B", "P3B"),
            "cross_steady_valve_to_pressure_std_ratio_defined": ("P2B", "P3B"),
        }
    )
    for phase_index, phase in enumerate(PHASES):
        sources[f"temp_{phase}_rel_to_prior_min_mean_c"] = PHASES[: phase_index + 1]
    return sources


def feature_availability(name: str) -> str:
    """Return the offline phase availability label for one base feature."""
    sources = feature_source_phases()[name]
    if all(phase in {"P0", "P1", "P2A", "P2B", "P3A", "P3B"} for phase in sources):
        phase = sources[-1]
        return f"post_pulse_for_phase_{phase}"
    return "post_cycle"


def mad_floor_group(name: str) -> str:
    """Return the configured scale-floor family for a continuous feature."""
    if name == "cross_steady_valve_to_pressure_std_ratio":
        return "mechanical_ratio"
    if "_corr" in name:
        return "correlations"
    if name.endswith("_s") or "time_to_peak" in name:
        return "durations_and_peak_times"
    if name.startswith("temp_"):
        if "mean_abs_step" in name:
            return "temperature_mean_abs_steps"
        if "slope" in name:
            return "temperature_slopes"
        return "temperature_levels"
    if name.startswith("valve_"):
        return "valve_rates" if "rate" in name else "valve_levels_and_std"
    if name.startswith("pressure_"):
        if "rate" in name or "trend" in name:
            return "pressure_rates_and_trends"
        return "pressure_levels_and_std"
    if name == "cross_P4A_rise_valve_mean_pct":
        return "valve_levels_and_std"
    if name == "cross_P4A_rise_pressure_std_bar":
        return "pressure_levels_and_std"
    raise KeyError(name)


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _summary(values: np.ndarray, statistic: str) -> float:
    if values.size == 0:
        return float("nan")
    if statistic == "mean":
        return float(np.mean(values))
    if statistic == "median":
        return float(np.median(values))
    if statistic == "std":
        return float(np.std(values, ddof=0))
    if statistic == "min":
        return float(np.min(values))
    if statistic == "max":
        return float(np.max(values))
    if statistic.startswith("p"):
        return float(np.percentile(values, int(statistic[1:])))
    raise ValueError(f"Unsupported statistic: {statistic}")


def _linear_slope(rows: np.ndarray, column: int) -> float:
    times = rows[:, 0]
    values = rows[:, column]
    valid = np.isfinite(times) & np.isfinite(values)
    times = times[valid]
    values = values[valid]
    if times.size == 0:
        return float("nan")
    if times.size < 2 or np.ptp(times) == 0:
        return 0.0
    centered_times = times - np.mean(times)
    return float(np.sum(centered_times * (values - np.mean(values))) / np.sum(centered_times**2))


def _mean_abs_step(rows: np.ndarray, column: int, *, rate: bool = False) -> float:
    times = rows[:, 0]
    values = rows[:, column]
    elapsed = np.diff(times)
    change = np.diff(values)
    valid = (
        np.isfinite(times[:-1])
        & np.isfinite(times[1:])
        & np.isfinite(values[:-1])
        & np.isfinite(values[1:])
        & (elapsed > 0)
    )
    if np.any(valid):
        delta = change[valid] / elapsed[valid] if rate else change[valid]
        return float(np.mean(np.abs(delta)))
    return 0.0 if np.any(np.isfinite(values)) else float("nan")


def _first_peak_index(rows: np.ndarray, column: int) -> int | None:
    indices = np.flatnonzero(np.isfinite(rows[:, column]))
    return int(indices[np.argmax(rows[indices, column])]) if indices.size else None


def _time_from_peak_to_floor(
    rows: np.ndarray,
    column: int,
    floor_crossed: np.ndarray,
    above_floor: np.ndarray,
) -> tuple[float, bool]:
    peak_index = _first_peak_index(rows, column)
    if peak_index is None or not np.isfinite(rows[peak_index, 0]):
        return float("nan"), False
    times = rows[:, 0]
    if not above_floor[peak_index]:
        return 0.0, False
    for index in range(peak_index + 1, rows.shape[0]):
        if np.isfinite(times[index]) and floor_crossed[index]:
            elapsed = times[index] - times[peak_index]
            if elapsed > 0:
                return float(elapsed), True
            return 0.0, False
    later_times = times[peak_index + 1 :]
    later_times = later_times[np.isfinite(later_times)]
    observed_window = (
        max(0.0, float(np.max(later_times) - times[peak_index])) if later_times.size else 0.0
    )
    return max(observed_window, 1.0), False


def _return_to_zero_rate(rows: np.ndarray, column: int) -> tuple[float, bool]:
    peak_index = _first_peak_index(rows, column)
    if peak_index is None or not np.isfinite(rows[peak_index, 0]):
        return float("nan"), False
    peak_value = float(rows[peak_index, column])
    if peak_value <= 0:
        return 0.0, False
    duration, observed = _time_from_peak_to_floor(
        rows,
        column,
        np.isfinite(rows[:, column]) & (rows[:, column] <= 0),
        np.isfinite(rows[:, column]) & (rows[:, column] > 0),
    )
    if observed:
        return peak_value / duration, True
    later = np.flatnonzero(
        np.isfinite(rows[peak_index + 1 :, 0]) & np.isfinite(rows[peak_index + 1 :, column])
    ) + peak_index + 1
    if later.size == 0:
        return 0.0, False
    last = int(later[-1])
    elapsed = float(rows[last, 0] - rows[peak_index, 0])
    if elapsed <= 0:
        return 0.0, False
    drop = max(0.0, peak_value - float(rows[last, column]))
    return drop / elapsed, False


def _pair_correlation(rows: np.ndarray, left_column: int, right_column: int) -> tuple[float, bool]:
    left = rows[:, left_column]
    right = rows[:, right_column]
    valid = np.isfinite(left) & np.isfinite(right)
    left = left[valid]
    right = right[valid]
    if left.size < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return 0.0, False
    return float(np.corrcoef(left, right)[0, 1]), True


def _phase_rows(
    p_1s: np.ndarray,
    v_1s: np.ndarray,
    temp_1s: np.ndarray,
    grid: np.ndarray,
    start_s: float,
    end_s: float,
) -> np.ndarray:
    start = int(np.searchsorted(grid, start_s, side="left"))
    end = int(np.searchsorted(grid, end_s, side="left"))
    return np.column_stack(
        (
            grid[start:end].astype(np.float64),
            temp_1s[start:end],
            v_1s[start:end],
            p_1s[start:end],
        )
    )


def extract_phase_features(
    p_1s: np.ndarray,
    v_1s: np.ndarray,
    temp_1s: np.ndarray,
    grid: np.ndarray,
    result: CycleSegmentationResult,
    *,
    cfg: Mapping[str, Any],
    zero_floor_ratio: float,
) -> dict[str, float | int]:
    """Extract the canonical 263 phase features from one resampled segmented cycle."""
    arrays = {
        phase.short_code: _phase_rows(p_1s, v_1s, temp_1s, grid, phase.start_s, phase.end_s)
        for phase in result.phases
    }
    phase_by_short = {phase.short_code: phase for phase in result.phases}
    missing_late = not result.has_unload_bump
    if missing_late:
        for phase in ("B", "P4B"):
            arrays[phase] = np.empty((0, 4), dtype=np.float64)

    values: dict[str, float | int] = {}
    prefix_min = float("nan")
    switch_delta = float(cfg["valve_switch_delta_pct"])
    frequent_count = int(cfg["valve_frequent_switch_count"])
    for phase in PHASES:
        rows = arrays[phase]
        temperatures = _finite(rows[:, 1])
        valves = _finite(rows[:, 2])
        pressures = _finite(rows[:, 3])
        temp_mean = _summary(temperatures, "mean")
        values[f"temp_{phase}_mean_c"] = temp_mean
        values[f"temp_{phase}_median_c"] = _summary(temperatures, "median")
        values[f"temp_{phase}_std_c"] = _summary(temperatures, "std")
        values[f"temp_{phase}_min_c"] = _summary(temperatures, "min")
        values[f"temp_{phase}_max_c"] = _summary(temperatures, "max")
        values[f"temp_{phase}_p25_c"] = _summary(temperatures, "p25")
        values[f"temp_{phase}_p75_c"] = _summary(temperatures, "p75")
        values[f"temp_{phase}_p90_c"] = _summary(temperatures, "p90")
        values[f"temp_{phase}_p95_c"] = _summary(temperatures, "p95")
        temp_slope = _linear_slope(rows, 1)
        values[f"temp_{phase}_rise_slope_c_per_s"] = max(temp_slope, 0.0) if np.isfinite(temp_slope) else float("nan")
        values[f"temp_{phase}_fall_slope_c_per_s"] = min(temp_slope, 0.0) if np.isfinite(temp_slope) else float("nan")
        values[f"temp_{phase}_mean_abs_step_c"] = _mean_abs_step(rows, 1)
        if temperatures.size:
            local_min = float(np.min(temperatures))
            prefix_min = local_min if not np.isfinite(prefix_min) else min(prefix_min, local_min)
        values[f"temp_{phase}_rel_to_prior_min_mean_c"] = (
            temp_mean - prefix_min if np.isfinite(temp_mean) and np.isfinite(prefix_min) else float("nan")
        )

        values[f"valve_{phase}_mean_pct"] = _summary(valves, "mean")
        values[f"valve_{phase}_max_pct"] = _summary(valves, "max")
        values[f"valve_{phase}_min_pct"] = _summary(valves, "min")
        values[f"valve_{phase}_std_pct"] = _summary(valves, "std")
        values[f"valve_{phase}_mean_abs_rate_pct_per_s"] = _mean_abs_step(rows, 2, rate=True)
        valve_changes = np.diff(rows[:, 2])
        valid_pairs = np.isfinite(rows[:-1, 2]) & np.isfinite(rows[1:, 2])
        switch_count = int(np.count_nonzero(valid_pairs & (np.abs(valve_changes) > switch_delta)))
        values[f"valve_{phase}_switch_count"] = switch_count
        values[f"valve_{phase}_frequent_switch"] = int(switch_count > frequent_count)

        values[f"pressure_{phase}_mean_bar"] = _summary(pressures, "mean")
        values[f"pressure_{phase}_max_bar"] = _summary(pressures, "max")
        values[f"pressure_{phase}_min_bar"] = _summary(pressures, "min")
        values[f"pressure_{phase}_std_bar"] = _summary(pressures, "std")
        values[f"pressure_{phase}_mean_abs_rate_bar_per_s"] = _mean_abs_step(rows, 3, rate=True)
        values[f"pressure_{phase}_trend_bar_per_s"] = _linear_slope(rows, 3)

    p2a = arrays["P2A"]
    p4a = arrays["P4A"]
    p4b = arrays["P4B"]
    p2b = arrays["P2B"]
    p3b = arrays["P3B"]
    steady = np.concatenate((p2b, p3b), axis=0)
    p2a_temps = _finite(p2a[:, 1])
    values["temp_P2A_drop_c"] = float(p2a_temps[0] - np.min(p2a_temps)) if p2a_temps.size else float("nan")
    values["temp_P2A_rebound_c"] = float(p2a_temps[-1] - np.min(p2a_temps)) if p2a_temps.size else float("nan")

    p4a_temp = p4a[:, 1]
    p4a_temp_ix = np.flatnonzero(np.isfinite(p4a_temp))
    if p4a_temp_ix.size >= 2:
        p4a_rise = float(p4a_temp[p4a_temp_ix[-1]] - p4a_temp[p4a_temp_ix[0]])
        p4a_rise_defined = 1
    else:
        p4a_rise = 0.0
        p4a_rise_defined = 0
    p4a_peak_index = _first_peak_index(p4a, 1)
    if p4a_peak_index is None:
        p4a_peak = float("nan")
        p4a_time_to_peak = float("nan")
        rise_rows = p4a[:0]
    else:
        p4a_peak = float(p4a[p4a_peak_index, 1])
        first_temp_index = int(p4a_temp_ix[0])
        p4a_time_to_peak = float(p4a[p4a_peak_index, 0] - p4a[first_temp_index, 0])
        rise_rows = p4a[first_temp_index : p4a_peak_index + 1]
    values["temp_P4A_rise_c"] = p4a_rise
    values["temp_P4A_rise_defined"] = p4a_rise_defined
    values["temp_P4A_peak_c"] = p4a_peak
    values["temp_P4A_time_to_peak_s"] = p4a_time_to_peak

    if missing_late:
        early = np.empty((0, 4), dtype=np.float64)
    else:
        p4b_start = float(phase_by_short["P4B"].start_s)
        early_end = min(
            p4b_start + float(cfg["p4b_early_window_sec"]),
            float(phase_by_short["P4B"].end_s),
        )
        early = p4b[(p4b[:, 0] >= p4b_start) & (p4b[:, 0] < early_end)]
    early_temp = _finite(early[:, 1])
    values["temp_P4B_early_rise_c"] = float(early_temp[-1] - early_temp[0]) if early_temp.size else float("nan")
    early_slope = _linear_slope(early, 1)
    early_times = early[np.isfinite(early[:, 1]), 0]
    values["temp_P4B_early_rise_slope_c_per_s"] = (
        early_slope if early_times.size >= 2 and np.ptp(early_times) > 0 else float("nan")
    )

    steady_temps = _finite(steady[:, 1])
    steady_valves = _finite(steady[:, 2])
    steady_pressures = _finite(steady[:, 3])
    p2b_mean = _summary(_finite(p2b[:, 1]), "mean")
    p3b_mean = _summary(_finite(p3b[:, 1]), "mean")
    values["temp_steady_mean_c"] = (
        (p2b_mean + p3b_mean) / 2
        if np.isfinite(p2b_mean) and np.isfinite(p3b_mean)
        else float("nan")
    )
    values["temp_steady_peak_c"] = _summary(steady_temps, "max")
    values["temp_steady_std_c"] = _summary(steady_temps, "std")
    release_temps = np.concatenate((_finite(p4a[:, 1]), _finite(p4b[:, 1])))
    values["temp_release_range_c"] = (
        float(np.max(release_temps) - np.min(release_temps))
        if release_temps.size and not missing_late
        else float("nan")
    )

    steady_valve_std = _summary(steady_valves, "std")
    steady_pressure_std = _summary(steady_pressures, "std")
    values["valve_steady_std_pct"] = steady_valve_std
    stable_limit = float(cfg["steady_valve_stability_limit_pct"])
    values["valve_steady_stable_lt_2_pct"] = (
        int(steady_valve_std < stable_limit) if np.isfinite(steady_valve_std) else float("nan")
    )
    valve_rate, valve_observed = _return_to_zero_rate(p4a, 2)
    values["valve_P4A_open_to_zero_rate_pct_per_s"] = valve_rate
    values["valve_P4A_open_to_zero_observed"] = int(valve_observed)
    pressure_zero_time, pressure_zero_observed = _time_from_peak_to_floor(
        p4a,
        3,
        np.isfinite(p4a[:, 3]) & (p4a[:, 3] <= 0),
        np.isfinite(p4a[:, 3]) & (p4a[:, 3] > 0),
    )
    p4a_pressure_ratio = p4a[:, 3] / result.p_high
    pressure_relative_time, pressure_relative_observed = _time_from_peak_to_floor(
        p4a,
        3,
        np.isfinite(p4a_pressure_ratio) & (p4a_pressure_ratio <= zero_floor_ratio),
        np.isfinite(p4a_pressure_ratio) & (p4a_pressure_ratio > zero_floor_ratio),
    )
    values["pressure_P4A_decay_to_zero_s"] = pressure_zero_time
    values["pressure_P4A_decay_to_zero_observed"] = int(pressure_zero_observed)
    values["pressure_P4A_decay_to_zero_floor_s"] = pressure_relative_time
    values["pressure_P4A_decay_to_zero_floor_observed"] = int(pressure_relative_observed)
    values["pressure_steady_std_bar"] = steady_pressure_std

    temp_pressure_corr, temp_pressure_defined = _pair_correlation(steady, 1, 3)
    temp_valve_corr, temp_valve_defined = _pair_correlation(steady, 1, 2)
    values["cross_steady_temp_pressure_corr"] = temp_pressure_corr
    values["cross_steady_temp_pressure_corr_defined"] = int(temp_pressure_defined)
    values["cross_steady_temp_valve_corr"] = temp_valve_corr
    values["cross_steady_temp_valve_corr_defined"] = int(temp_valve_defined)
    values["cross_P4A_rise_valve_mean_pct"] = _summary(_finite(rise_rows[:, 2]), "mean")
    values["cross_P4A_rise_pressure_std_bar"] = _summary(_finite(rise_rows[:, 3]), "std")
    if np.isfinite(steady_valve_std) and np.isfinite(steady_pressure_std) and steady_pressure_std > 0:
        values["cross_steady_valve_to_pressure_std_ratio"] = steady_valve_std / steady_pressure_std
        values["cross_steady_valve_to_pressure_std_ratio_defined"] = 1
    else:
        values["cross_steady_valve_to_pressure_std_ratio"] = float("nan")
        values["cross_steady_valve_to_pressure_std_ratio_defined"] = 0

    if missing_late:
        for phase in ("B", "P4B"):
            for suffix in TEMPERATURE_SUFFIXES:
                values[f"temp_{phase}_{suffix}"] = float("nan")
            for suffix in VALVE_SUFFIXES:
                values[f"valve_{phase}_{suffix}"] = float("nan")
            for suffix in PRESSURE_SUFFIXES:
                values[f"pressure_{phase}_{suffix}"] = float("nan")
        values["temp_P4B_early_rise_c"] = float("nan")
        values["temp_P4B_early_rise_slope_c_per_s"] = float("nan")
        values["temp_release_range_c"] = float("nan")

    ordered = phase_feature_columns()
    return {name: values[name] for name in ordered}
