"""One-off feature extraction for the feature-importance evaluation plan.

Input arrays use columns [relative time (s), temperature (C), valve (%), pressure
(bar)] and retain the existing half-open, one-second ZOH phase slices. Non-finite
channel observations are excluded from direct summaries; no raw values are filled
or otherwise imputed. Population standard deviation (ddof=0) is used throughout.

Short finite segments remain numeric: direct summaries use available samples;
one-point slopes, rates, and temperature step volatility are zero. Correlations
that cannot be calculated are encoded as 0 with a separate defined flag. A
zero-denominator compensation index is also 0 with a defined flag of 0. Pressure
time-to-zero is right-censored when zero is not observed; its value is the
remaining observed window, with a one-second lower-bound proxy if that window is
empty, and a separate observed flag. The valve return rate uses the measured
opening decrease over the censored window; no measured movement is zero.

The P4A rise interval runs from the first finite temperature observation through
the first occurrence of the P4A maximum. Valve and pressure return-to-zero events
use the first maximum followed by the first later observation at or below zero.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

PHASES: tuple[str, ...] = (
    "P0",
    "P1",
    "P2A",
    "P2B",
    "P3A",
    "P3B",
    "P4A",
    "B",
    "P4B",
)

# A switch is a valve change of more than 2 percentage points; more than three
# such changes in one phase is classified as frequent. These explicit defaults
# make the plan's qualitative criterion reproducible.
VALVE_SWITCH_DELTA_PCT = 2.0
VALVE_FREQUENT_SWITCH_COUNT = 3
STEADY_VALVE_STABILITY_LIMIT_PCT = 2.0


def _build_feature_metadata() -> dict[str, tuple[str, str]]:
    """Build Chinese labels and units for each stable feature identifier."""
    metadata: dict[str, tuple[str, str]] = {}
    temperature_features = (
        ("mean_c", "温度均值", "°C"),
        ("median_c", "温度中位数", "°C"),
        ("std_c", "温度标准差", "°C"),
        ("min_c", "温度最小值", "°C"),
        ("max_c", "温度最大值", "°C"),
        ("p25_c", "温度第25百分位数", "°C"),
        ("p75_c", "温度第75百分位数", "°C"),
        ("p90_c", "温度第90百分位数", "°C"),
        ("p95_c", "温度第95百分位数", "°C"),
        ("rise_slope_c_per_s", "温度升温斜率；非升温段为0", "°C/s"),
        ("fall_slope_c_per_s", "温度降温斜率；非降温段为0", "°C/s"),
        ("mean_abs_step_c", "温度一阶差分绝对值均值", "°C"),
        ("relative_to_cycle_min_mean_c", "相对周期最低温的均值", "°C"),
    )
    valve_features = (
        ("mean_pct", "阀位均值", "%"),
        ("max_pct", "阀位最大值", "%"),
        ("min_pct", "阀位最小值", "%"),
        ("std_pct", "阀位标准差", "%"),
        ("mean_abs_rate_pct_per_s", "阀位变化速率绝对值均值", "%/s"),
        ("switch_count", "阀位变化次数；单次变化大于2个百分点", "次"),
        ("frequent_switch", "频繁阀位变化标记；次数大于3为1", "0/1"),
    )
    pressure_features = (
        ("mean_bar", "压力均值", "bar"),
        ("max_bar", "压力最大值", "bar"),
        ("min_bar", "压力最小值", "bar"),
        ("std_bar", "压力标准差", "bar"),
        ("mean_abs_rate_bar_per_s", "压力变化速率绝对值均值", "bar/s"),
        ("trend_bar_per_s", "压力线性趋势斜率", "bar/s"),
    )
    for phase in PHASES:
        for suffix, label, unit in temperature_features:
            metadata[f"temp_{phase}_{suffix}"] = (f"{phase}阶段{label}", unit)
        for suffix, label, unit in valve_features:
            metadata[f"valve_{phase}_{suffix}"] = (f"{phase}阶段{label}", unit)
        for suffix, label, unit in pressure_features:
            metadata[f"pressure_{phase}_{suffix}"] = (f"{phase}阶段{label}", unit)

    metadata.update(
        {
            "temp_P4A_rise_c": ("P4A升温幅度（末端温度减起始温度）", "°C"),
            "temp_P4A_rise_defined": ("P4A升温幅度是否由两个端点定义", "0/1"),
            "temp_P4A_peak_c": ("P4A升温峰值", "°C"),
            "temp_P4A_time_to_peak_s": ("P4A开始至首次达峰时间", "s"),
            "temp_steady_mean_c": ("P2B与P3B阶段均温的算术平均", "°C"),
            "temp_steady_peak_c": ("P2B与P3B合并最高温度", "°C"),
            "temp_steady_std_c": ("P2B与P3B合并温度标准差", "°C"),
            "temp_release_range_c": ("P4A与P4B合并温度极差", "°C"),
            "valve_steady_std_pct": ("P2B与P3B合并阀位标准差", "%"),
            "valve_steady_stable_lt_2_pct": ("稳态阀位标准差小于2个百分点标记", "0/1"),
            "valve_P4A_open_to_zero_rate_pct_per_s": (
                "P4A阀位最大值后的实测平均回落速率；未归零时为删失窗口速率",
                "%/s",
            ),
            "valve_P4A_open_to_zero_observed": ("P4A阀位最大值后是否观测到归零", "0/1"),
            "pressure_P4A_decay_to_zero_s": ("P4A压力最大值至归零耗时或右删失下界", "s"),
            "pressure_P4A_decay_to_zero_observed": ("P4A压力最大值后是否观测到归零", "0/1"),
            "pressure_steady_std_bar": ("P2B与P3B合并压力标准差", "bar"),
            "cross_steady_temp_pressure_corr": ("稳态温度与压力皮尔逊相关系数", "Pearson r"),
            "cross_steady_temp_pressure_corr_defined": ("稳态温度与压力相关系数是否有定义", "0/1"),
            "cross_steady_temp_valve_corr": ("稳态温度与阀位皮尔逊相关系数", "Pearson r"),
            "cross_steady_temp_valve_corr_defined": ("稳态温度与阀位相关系数是否有定义", "0/1"),
            "cross_P4A_rise_valve_mean_pct": ("P4A升温区间阀位均值", "%"),
            "cross_P4A_rise_pressure_std_bar": ("P4A升温区间压力标准差", "bar"),
            "cross_compensation_index_pct_c_per_bar": (
                "异常补偿指数（稳态阀位标准差乘P4A升温幅度，再除稳态压力标准差）",
                "%·°C/bar",
            ),
            "cross_compensation_index_defined": ("异常补偿指数是否有定义", "0/1"),
        }
    )
    return metadata

FEATURES: dict[str, tuple[str, str]] = _build_feature_metadata()


def _finite_values(rows: np.ndarray, column: int) -> np.ndarray:
    """Return finite observations for one channel without filling missing data."""
    values = rows[:, column]
    return values[np.isfinite(values)]


def _summary(values: np.ndarray, statistic: str) -> float:
    """Return one population summary, or NaN when there are no observations."""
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
    raise ValueError(f"Unsupported summary statistic: {statistic}")


def _mean_abs_step(rows: np.ndarray, column: int) -> float:
    """Return mean absolute change across adjacent finite observations."""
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
        return float(np.mean(np.abs(change[valid])))
    return 0.0 if np.any(np.isfinite(values)) else float("nan")

def _mean_abs_rate(rows: np.ndarray, column: int) -> float:
    """Return mean absolute channel change per second over valid adjacent rows."""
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
        return float(np.mean(np.abs(change[valid] / elapsed[valid])))
    return 0.0 if np.any(np.isfinite(values)) else float("nan")

def _linear_slope(rows: np.ndarray, column: int) -> float:
    """Return the least-squares channel slope against relative time."""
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

def _pair_correlation(rows: np.ndarray, left_column: int, right_column: int) -> tuple[float, bool]:
    """Return Pearson correlation and a flag indicating whether it is defined."""
    left = rows[:, left_column]
    right = rows[:, right_column]
    valid = np.isfinite(left) & np.isfinite(right)
    left = left[valid]
    right = right[valid]
    if left.size < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return 0.0, False
    return float(np.corrcoef(left, right)[0, 1]), True

def _cycle_minimum(phases: Mapping[str, np.ndarray]) -> float:
    """Return the minimum finite temperature observed anywhere in the cycle."""
    temperatures = [
        _finite_values(phases[phase], 1)
        for phase in PHASES
        if _finite_values(phases[phase], 1).size
    ]
    if not temperatures:
        return float("nan")
    return float(min(np.min(values) for values in temperatures))


def _first_peak_index(rows: np.ndarray, column: int) -> int | None:
    """Return the first row index of the maximum finite channel observation."""
    values = rows[:, column]
    valid_indices = np.flatnonzero(np.isfinite(values))
    if valid_indices.size == 0:
        return None
    local_peak = int(np.argmax(values[valid_indices]))
    return int(valid_indices[local_peak])


def _time_from_peak_to_zero(rows: np.ndarray, column: int) -> tuple[float, bool]:
    """Return event duration or a finite right-censoring lower bound and flag."""
    peak_index = _first_peak_index(rows, column)
    if peak_index is None:
        return float("nan"), False
    times = rows[:, 0]
    values = rows[:, column]
    if not np.isfinite(times[peak_index]):
        return float("nan"), False
    if values[peak_index] <= 0:
        return 0.0, False
    for index in range(peak_index + 1, rows.shape[0]):
        if (
            np.isfinite(times[index])
            and np.isfinite(values[index])
            and values[index] <= 0
        ):
            elapsed = times[index] - times[peak_index]
            if elapsed > 0:
                return float(elapsed), True
            return 0.0, False
    later_times = times[peak_index + 1 :]
    later_times = later_times[np.isfinite(later_times)]
    observed_window = (
        max(0.0, float(np.max(later_times) - times[peak_index]))
        if later_times.size
        else 0.0
    )
    return max(observed_window, 1.0), False


def _return_to_zero_rate(rows: np.ndarray, column: int) -> tuple[float, bool]:
    """Return measured drop rate to zero, or the observed censored-window rate."""
    peak_index = _first_peak_index(rows, column)
    if peak_index is None or not np.isfinite(rows[peak_index, 0]):
        return float("nan"), False
    peak_value = float(rows[peak_index, column])
    if peak_value <= 0:
        return 0.0, False
    duration, observed = _time_from_peak_to_zero(rows, column)
    if observed:
        return peak_value / duration, True
    times = rows[:, 0]
    values = rows[:, column]
    later_indices = np.arange(peak_index + 1, rows.shape[0])
    valid = np.isfinite(times[later_indices]) & np.isfinite(values[later_indices])
    later_indices = later_indices[valid]
    if later_indices.size == 0:
        return 0.0, False
    last_index = int(later_indices[-1])
    elapsed = float(times[last_index] - times[peak_index])
    if elapsed <= 0:
        return 0.0, False
    drop = max(0.0, peak_value - float(values[last_index]))
    return drop / elapsed, False

def _steady_rows(phases: Mapping[str, np.ndarray]) -> np.ndarray:
    """Concatenate observed P2B and P3B rows in phase order."""
    return np.concatenate((phases["P2B"], phases["P3B"]), axis=0)


def extract_features(phases: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Extract candidate temperature, valve, pressure, and cross-channel features.

    ``phases`` must contain PHASES in the supplied contract and each value must
    be a float array shaped ``(n_samples, 4)`` with columns time, temperature,
    valve, and pressure. The returned dict maps every stable ID in FEATURES to
    one scalar float. P2B and P3B mean IDs are the regular stage mean features;
    they are not duplicated as separate special-feature aliases.
    """
    arrays = {phase: np.asarray(phases[phase], dtype=float) for phase in PHASES}
    result: dict[str, float] = {}

    def add(feature_id: str, value: float) -> None:
        result[feature_id] = float(value)

    cycle_min = _cycle_minimum(arrays)
    for phase in PHASES:
        rows = arrays[phase]
        temperatures = _finite_values(rows, 1)
        valves = _finite_values(rows, 2)
        pressures = _finite_values(rows, 3)

        add(f"temp_{phase}_mean_c", _summary(temperatures, "mean"))
        add(f"temp_{phase}_median_c", _summary(temperatures, "median"))
        add(f"temp_{phase}_std_c", _summary(temperatures, "std"))
        add(f"temp_{phase}_min_c", _summary(temperatures, "min"))
        add(f"temp_{phase}_max_c", _summary(temperatures, "max"))
        add(f"temp_{phase}_p25_c", _summary(temperatures, "p25"))
        add(f"temp_{phase}_p75_c", _summary(temperatures, "p75"))
        add(f"temp_{phase}_p90_c", _summary(temperatures, "p90"))
        add(f"temp_{phase}_p95_c", _summary(temperatures, "p95"))
        temperature_slope = _linear_slope(rows, 1)
        # Directional features preserve the signed OLS slope in their direction;
        # a defined trend in the opposite direction is represented by 0.
        add(
            f"temp_{phase}_rise_slope_c_per_s",
            max(temperature_slope, 0.0) if np.isfinite(temperature_slope) else float("nan"),
        )
        add(
            f"temp_{phase}_fall_slope_c_per_s",
            min(temperature_slope, 0.0) if np.isfinite(temperature_slope) else float("nan"),
        )
        add(f"temp_{phase}_mean_abs_step_c", _mean_abs_step(rows, 1))
        phase_mean = _summary(temperatures, "mean")
        add(
            f"temp_{phase}_relative_to_cycle_min_mean_c",
            phase_mean - cycle_min if np.isfinite(phase_mean) and np.isfinite(cycle_min) else float("nan"),
        )

        add(f"valve_{phase}_mean_pct", _summary(valves, "mean"))
        add(f"valve_{phase}_max_pct", _summary(valves, "max"))
        add(f"valve_{phase}_min_pct", _summary(valves, "min"))
        add(f"valve_{phase}_std_pct", _summary(valves, "std"))
        add(f"valve_{phase}_mean_abs_rate_pct_per_s", _mean_abs_rate(rows, 2))
        valve_values = rows[:, 2]
        valve_changes = np.diff(valve_values)
        valve_pairs_valid = np.isfinite(valve_values[:-1]) & np.isfinite(valve_values[1:])
        switch_count = int(
            np.count_nonzero(
                valve_pairs_valid & (np.abs(valve_changes) > VALVE_SWITCH_DELTA_PCT)
            )
        )
        add(f"valve_{phase}_switch_count", float(switch_count))
        add(
            f"valve_{phase}_frequent_switch",
            float(switch_count > VALVE_FREQUENT_SWITCH_COUNT),
        )

        add(f"pressure_{phase}_mean_bar", _summary(pressures, "mean"))
        add(f"pressure_{phase}_max_bar", _summary(pressures, "max"))
        add(f"pressure_{phase}_min_bar", _summary(pressures, "min"))
        add(f"pressure_{phase}_std_bar", _summary(pressures, "std"))
        add(f"pressure_{phase}_mean_abs_rate_bar_per_s", _mean_abs_rate(rows, 3))
        add(f"pressure_{phase}_trend_bar_per_s", _linear_slope(rows, 3))

    # The stage means below are the planned P2B mean and P3B mean features;
    # separate aliases would duplicate them exactly, so no additional IDs exist.
    p4a = arrays["P4A"]
    p4b = arrays["P4B"]
    p2b = arrays["P2B"]
    p3b = arrays["P3B"]
    steady = _steady_rows(arrays)
    steady_temperatures = _finite_values(steady, 1)
    steady_valves = _finite_values(steady, 2)
    steady_pressures = _finite_values(steady, 3)

    p4a_temperatures = p4a[:, 1]
    p4a_valid_indices = np.flatnonzero(np.isfinite(p4a_temperatures))
    if p4a_valid_indices.size >= 2:
        p4a_start = float(p4a_temperatures[p4a_valid_indices[0]])
        p4a_end = float(p4a_temperatures[p4a_valid_indices[-1]])
        p4a_rise = p4a_end - p4a_start
        p4a_rise_defined = True
    else:
        p4a_rise = 0.0
        p4a_rise_defined = False
    p4a_peak_index = _first_peak_index(p4a, 1)
    if p4a_peak_index is None:
        p4a_peak = float("nan")
        p4a_time_to_peak = float("nan")
    else:
        p4a_peak = float(p4a[p4a_peak_index, 1])
        first_temp_index = int(p4a_valid_indices[0])
        if np.isfinite(p4a[first_temp_index, 0]) and np.isfinite(p4a[p4a_peak_index, 0]):
            p4a_time_to_peak = float(
                p4a[p4a_peak_index, 0] - p4a[first_temp_index, 0]
            )
        else:
            p4a_time_to_peak = float("nan")
    add("temp_P4A_rise_c", p4a_rise)
    add("temp_P4A_rise_defined", float(p4a_rise_defined))
    add("temp_P4A_peak_c", p4a_peak)
    add("temp_P4A_time_to_peak_s", p4a_time_to_peak)

    p2b_mean = _summary(_finite_values(p2b, 1), "mean")
    p3b_mean = _summary(_finite_values(p3b, 1), "mean")
    add(
        "temp_steady_mean_c",
        (p2b_mean + p3b_mean) / 2 if np.isfinite(p2b_mean) and np.isfinite(p3b_mean) else float("nan"),
    )
    add("temp_steady_peak_c", _summary(steady_temperatures, "max"))
    add("temp_steady_std_c", _summary(steady_temperatures, "std"))
    release_temperatures = np.concatenate(
        (_finite_values(p4a, 1), _finite_values(p4b, 1))
    )
    if release_temperatures.size:
        release_range = float(np.max(release_temperatures) - np.min(release_temperatures))
    else:
        release_range = float("nan")
    add("temp_release_range_c", release_range)

    steady_valve_std = _summary(steady_valves, "std")
    steady_pressure_std = _summary(steady_pressures, "std")
    add("valve_steady_std_pct", steady_valve_std)
    add(
        "valve_steady_stable_lt_2_pct",
        float(steady_valve_std < STEADY_VALVE_STABILITY_LIMIT_PCT)
        if np.isfinite(steady_valve_std)
        else float("nan"),
    )
    valve_return_rate, valve_return_observed = _return_to_zero_rate(p4a, 2)
    add("valve_P4A_open_to_zero_rate_pct_per_s", valve_return_rate)
    add("valve_P4A_open_to_zero_observed", float(valve_return_observed))
    pressure_decay_time, pressure_decay_observed = _time_from_peak_to_zero(p4a, 3)
    add("pressure_P4A_decay_to_zero_s", pressure_decay_time)
    add("pressure_P4A_decay_to_zero_observed", float(pressure_decay_observed))
    add("pressure_steady_std_bar", steady_pressure_std)

    temp_pressure_corr, temp_pressure_corr_defined = _pair_correlation(steady, 1, 3)
    add("cross_steady_temp_pressure_corr", temp_pressure_corr)
    add("cross_steady_temp_pressure_corr_defined", float(temp_pressure_corr_defined))
    temp_valve_corr, temp_valve_corr_defined = _pair_correlation(steady, 1, 2)
    add("cross_steady_temp_valve_corr", temp_valve_corr)
    add("cross_steady_temp_valve_corr_defined", float(temp_valve_corr_defined))
    p4a_peak_temp_index = _first_peak_index(p4a, 1)
    if p4a_peak_temp_index is None:
        rise_rows = p4a[:0]
    else:
        first_temp_index = int(p4a_valid_indices[0])
        rise_rows = p4a[first_temp_index : p4a_peak_temp_index + 1]
    add("cross_P4A_rise_valve_mean_pct", _summary(_finite_values(rise_rows, 2), "mean"))
    add("cross_P4A_rise_pressure_std_bar", _summary(_finite_values(rise_rows, 3), "std"))
    if (
        p4a_rise_defined
        and np.isfinite(steady_valve_std)
        and np.isfinite(steady_pressure_std)
        and steady_pressure_std != 0
    ):
        compensation_index = steady_valve_std * abs(p4a_rise) / steady_pressure_std
        compensation_index_defined = True
    else:
        compensation_index = 0.0
        compensation_index_defined = False
    add("cross_compensation_index_pct_c_per_bar", compensation_index)
    add("cross_compensation_index_defined", float(compensation_index_defined))

    return result
