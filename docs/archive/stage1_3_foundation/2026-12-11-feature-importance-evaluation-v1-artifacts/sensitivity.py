"""Synthetic sensitivity scans for temperature-related leak features."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
PHASE_ORDER = ("P0", "P1", "P2A", "P2B", "P3A", "P3B", "P4A", "B", "P4B")
P4A_RISE_TARGETS_C = (20.0, 30.0, 50.0, 60.0, 80.0)
MULTI_STAGE_PHASES = ("P2B", "P3B", "P4A")
SPECIAL_FEATURE_IDS = (
    "temp_P4A_rise_c",
    "temp_P2B_mean_c",
    "temp_P3B_mean_c",
)
DASHED_FEATURE_IDS = frozenset({"temp_P3B_mean_c"})
PLOT_FEATURE_LABELS = {
    "temp_P3A_mean_abs_step_c": "P3A mean absolute temp step",
    "temp_P4A_relative_to_cycle_min_mean_c": "P4A mean above cycle minimum",
    "temp_P3B_mean_abs_step_c": "P3B mean absolute temp step",
    "temp_P4A_rise_c": "P4A temperature rise",
    "temp_P2B_mean_c": "P2B mean temperature",
    "temp_P3B_mean_c": "P3B mean temperature",
}
CHANNEL_COLUMNS = (0, 1, 2, 3)
TEMPERATURE_COLUMN = 1
VALVE_AND_PRESSURE_COLUMNS = slice(2, 4)

FeatureExtractor = Callable[
    [dict[str, np.ndarray]], Mapping[str, float]
]


def _copy_and_validate_phases(
    leak_phases: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Copy the nine ordered phase arrays and validate their four-channel shape."""
    missing = set(PHASE_ORDER).difference(leak_phases)
    if missing:
        raise KeyError(f"Missing leak phases: {', '.join(sorted(missing))}")

    phases: dict[str, np.ndarray] = {}
    for phase in PHASE_ORDER:
        values = np.asarray(leak_phases[phase], dtype=float)
        if values.ndim != 2 or values.shape[1] != len(CHANNEL_COLUMNS):
            raise ValueError(f"Phase {phase} must have shape (n, 4)")
        if values.shape[0] == 0:
            raise ValueError(f"Phase {phase} must contain at least one sample")
        phases[phase] = values.copy()

    if phases["P4A"].shape[0] < 2:
        raise ValueError("P4A must contain at least two samples for a ramp scan")
    return phases


def _temperature_minimum(phases: Mapping[str, np.ndarray]) -> float:
    temperatures = [values[:, TEMPERATURE_COLUMN] for values in phases.values()]
    if not all(np.all(np.isfinite(values)) for values in temperatures):
        raise ValueError("Temperature samples must be finite")
    return min(
        float(np.min(values)) for values in temperatures
    )


def _verify_nonnegative_temperature(
    scenario_id: str,
    phases: Mapping[str, np.ndarray],
) -> float:
    minimum = _temperature_minimum(phases)
    if minimum < 0.0:
        raise ValueError(
            f"Scenario {scenario_id} has a negative temperature: {minimum:.6g} C"
        )
    return minimum


def _valve_pressure_unchanged(
    baseline: Mapping[str, np.ndarray],
    scenario: Mapping[str, np.ndarray],
) -> bool:
    return all(
        np.array_equal(
            baseline[phase][:, VALVE_AND_PRESSURE_COLUMNS],
            scenario[phase][:, VALVE_AND_PRESSURE_COLUMNS],
        )
        for phase in PHASE_ORDER
    )


def _boundary_changes(
    baseline: Mapping[str, np.ndarray],
    scenario: Mapping[str, np.ndarray],
) -> list[dict[str, float | str]]:
    """Report phase boundaries whose temperature jump changed from baseline."""
    changes: list[dict[str, float | str]] = []
    for left, right in zip(PHASE_ORDER, PHASE_ORDER[1:]):
        baseline_jump = float(
            baseline[right][0, TEMPERATURE_COLUMN]
            - baseline[left][-1, TEMPERATURE_COLUMN]
        )
        scenario_jump = float(
            scenario[right][0, TEMPERATURE_COLUMN]
            - scenario[left][-1, TEMPERATURE_COLUMN]
        )
        change = scenario_jump - baseline_jump
        if not np.isclose(change, 0.0, rtol=0.0, atol=1e-12):
            changes.append(
                {
                    "boundary": f"{left}->{right}",
                    "baseline_jump_c": baseline_jump,
                    "scenario_jump_c": scenario_jump,
                    "jump_change_c": change,
                }
            )
    return changes


def _feature_values(
    phases: dict[str, np.ndarray],
    extract_features: FeatureExtractor,
) -> dict[str, float]:
    values = extract_features(phases)
    if not isinstance(values, Mapping):
        raise TypeError(
            "extract_features must return a mapping of feature IDs to values"
        )
    return {str(feature_id): float(value) for feature_id, value in values.items()}


def _trend(values: list[float]) -> str:
    """Describe the observed score sequence without assuming monotonicity."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return "undefined_missing_or_nonfinite_score"
    differences = np.diff(array)
    if differences.size == 0 or np.all(np.isclose(differences, 0.0, atol=1e-10)):
        return "flat"
    if np.all(differences >= -1e-10):
        return "nondecreasing"
    if np.all(differences <= 1e-10):
        return "nonincreasing"
    return "nonmonotonic"


def _nice_z_ticks(lower: float, upper: float, target_count: int = 6) -> list[float]:
    """Choose readable rounded ticks for the common signed-z axis."""
    raw_step = (upper - lower) / max(target_count - 1, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw_step))
    fraction = raw_step / magnitude
    if fraction < 1.5:
        multiplier = 1.0
    elif fraction < 3.0:
        multiplier = 2.0
    elif fraction < 7.0:
        multiplier = 5.0
    else:
        multiplier = 10.0
    step = multiplier * magnitude
    first_tick = math.ceil(lower / step) * step
    last_tick = math.floor(upper / step) * step
    return [
        round(float(tick), 10)
        for tick in np.arange(first_tick, last_tick + step * 0.5, step)
    ]


def _plot_feature_label(feature_id: str) -> str:
    """Return a short English legend label without exposing raw feature IDs."""
    if feature_id in PLOT_FEATURE_LABELS:
        return PLOT_FEATURE_LABELS[feature_id]
    label = feature_id.removeprefix("temp_")
    if label.endswith("_c"):
        label = label[:-2]
    return label.replace("_", " ").title()


def _draw_series_segment(
    page: Any,
    first: tuple[float, float],
    second: tuple[float, float],
    color: tuple[float, float, float],
    *,
    dashed: bool,
    width: float,
) -> None:
    """Draw a solid or manually dashed line segment using PyMuPDF primitives."""
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        return
    if not dashed:
        page.draw_line(first, second, color=color, width=width)
        return

    dash_length = 8.0
    gap_length = 5.0
    position = 0.0
    while position < length:
        dash_end = min(position + dash_length, length)
        dash_start_point = (
            first[0] + dx * position / length,
            first[1] + dy * position / length,
        )
        dash_end_point = (
            first[0] + dx * dash_end / length,
            first[1] + dy * dash_end / length,
        )
        page.draw_line(
            dash_start_point,
            dash_end_point,
            color=color,
            width=width,
        )
        position = dash_end + gap_length


def _draw_sensitivity_plot(
    plot_path: Path,
    score_rows: list[dict[str, Any]],
    plot_feature_ids: list[str],
) -> None:
    """Draw two aligned z-score panels and rasterize them with installed PyMuPDF."""
    import pymupdf

    width = 1700.0
    height = 1030.0
    document = pymupdf.open()
    page = document.new_page(width=width, height=height)
    ink = (0.12, 0.16, 0.20)
    muted = (0.37, 0.42, 0.47)
    grid = (0.86, 0.88, 0.90)
    palette = (
        (0.00, 0.45, 0.70),
        (0.84, 0.37, 0.00),
        (0.00, 0.62, 0.45),
        (0.80, 0.47, 0.65),
        (0.35, 0.35, 0.35),
        (0.90, 0.62, 0.00),
    )
    colors = {
        feature_id: palette[index % len(palette)]
        for index, feature_id in enumerate(plot_feature_ids)
    }

    finite_scores = [
        float(row["z_score"])
        for row in score_rows
        if row["feature_id"] in plot_feature_ids
        and np.isfinite(float(row["z_score"]))
    ]
    y_min = min([0.0, *finite_scores]) if finite_scores else -1.0
    y_max = max([0.0, *finite_scores]) if finite_scores else 1.0
    span = max(y_max - y_min, 1.0)
    y_min -= 0.06 * span
    y_max += 0.08 * span

    left = {"x": 95.0, "y": 165.0, "w": 950.0, "h": 570.0}
    right = {"x": 1205.0, "y": 165.0, "w": 390.0, "h": 570.0}

    page.insert_text(
        (78.0, 43.0),
        "Synthetic feature sensitivity scan",
        fontsize=23,
        color=ink,
    )
    page.insert_text(
        (78.0, 73.0),
        (
            "Scores use the normal mean and sample standard deviation; "
            "synthetic scenarios are not validation data."
        ),
        fontsize=13,
        color=muted,
    )
    page.insert_text(
        (left["x"], 125.0),
        "P4A temperature-rise sweep",
        fontsize=17,
        color=ink,
    )
    page.insert_text(
        (right["x"], 125.0), "Multi-stage scenario", fontsize=17, color=ink
    )

    def y_position(score: float, panel: dict[str, float]) -> float:
        return panel["y"] + panel["h"] * (y_max - score) / (y_max - y_min)

    def draw_axes(panel: dict[str, float], *, show_y_labels: bool) -> None:
        x0, x1 = panel["x"], panel["x"] + panel["w"]
        y0, y1 = panel["y"], panel["y"] + panel["h"]
        page.draw_line((x0, y0), (x0, y1), color=muted, width=1.0)
        page.draw_line((x0, y1), (x1, y1), color=muted, width=1.0)
        for tick in _nice_z_ticks(y_min, y_max):
            y = y_position(tick, panel)
            page.draw_line((x0, y), (x1, y), color=grid, width=0.7)
            if show_y_labels:
                page.insert_text(
                    (x0 - 53.0, y + 4.0),
                    f"{tick:g}",
                    fontsize=11,
                    color=muted,
                )

    draw_axes(left, show_y_labels=True)
    draw_axes(right, show_y_labels=False)
    page.insert_text(
        (29.0, 465.0),
        "Signed z score",
        fontsize=13,
        color=muted,
        rotate=90,
    )

    sweep_rows = [
        row
        for row in score_rows
        if row["scenario_type"] in {"baseline", "single_axis"}
    ]
    multi_rows = [row for row in score_rows if row["scenario_type"] == "multi_stage"]
    x_values = [float(row["p4a_target_rise_c"]) for row in sweep_rows]
    x_low = min(x_values) if x_values else 0.0
    x_high = max(x_values) if x_values else 1.0
    x_span = max(x_high - x_low, 1.0)
    x_low -= 0.05 * x_span
    x_high += 0.05 * x_span

    def sweep_x(value: float) -> float:
        return left["x"] + left["w"] * (value - x_low) / (x_high - x_low)

    ticks = sorted({round(value, 3) for value in x_values})
    for tick in ticks:
        x = sweep_x(tick)
        page.draw_line(
            (x, left["y"] + left["h"]),
            (x, left["y"] + left["h"] + 5.0),
            color=muted,
            width=0.8,
        )
        page.insert_text(
            (x - 15.0, left["y"] + left["h"] + 22.0),
            f"{tick:g}",
            fontsize=11,
            color=muted,
        )
    page.insert_text(
        (left["x"] + 280.0, left["y"] + left["h"] + 52.0),
        "P4A temperature rise (C)",
        fontsize=13,
        color=muted,
    )

    for feature_id in plot_feature_ids:
        rows = [row for row in sweep_rows if row["feature_id"] == feature_id]
        rows.sort(
            key=lambda row: (
                float(row["p4a_target_rise_c"]),
                row["scenario_type"],
            )
        )
        points = [
            (
                sweep_x(float(row["p4a_target_rise_c"])),
                y_position(float(row["z_score"]), left),
            )
            for row in rows
            if np.isfinite(float(row["z_score"]))
        ]
        color = colors[feature_id]
        dashed = feature_id in DASHED_FEATURE_IDS
        for first, second in zip(points, points[1:]):
            _draw_series_segment(
                page,
                first,
                second,
                color,
                dashed=dashed,
                width=2.0,
            )
        for row in rows:
            score = float(row["z_score"])
            if not np.isfinite(score):
                continue
            center = (
                sweep_x(float(row["p4a_target_rise_c"])),
                y_position(score, left),
            )
            if row["scenario_type"] == "baseline":
                page.draw_circle(
                    center,
                    5.2,
                    color=color,
                    fill=(1.0, 1.0, 1.0),
                    width=2.0,
                )
            else:
                page.draw_circle(center, 4.3, color=color, fill=color, width=1.0)

    page.insert_text(
        (right["x"] + 50.0, right["y"] + right["h"] + 52.0),
        "Scenario",
        fontsize=13,
        color=muted,
    )
    category_x = (right["x"] + 88.0, right["x"] + 305.0)
    for feature_id in plot_feature_ids:
        by_scenario = {
            row["scenario_id"]: row
            for row in multi_rows
            if row["feature_id"] == feature_id
        }
        baseline = next(
            row
            for row in score_rows
            if row["scenario_id"] == "baseline" and row["feature_id"] == feature_id
        )
        multi = by_scenario.get("multi_stage_plus20c")
        if multi is None:
            continue
        pair = (baseline, multi)
        points = [
            (category_x[index], y_position(float(row["z_score"]), right))
            for index, row in enumerate(pair)
            if np.isfinite(float(row["z_score"]))
        ]
        color = colors[feature_id]
        dashed = feature_id in DASHED_FEATURE_IDS
        if len(points) == 2:
            _draw_series_segment(
                page,
                points[0],
                points[1],
                color,
                dashed=dashed,
                width=2.0,
            )
        for index, row in enumerate(pair):
            score = float(row["z_score"])
            if not np.isfinite(score):
                continue
            page.draw_circle(
                (category_x[index], y_position(score, right)),
                4.3,
                color=color,
                fill=color,
                width=1.0,
            )

    page.insert_textbox(
        pymupdf.Rect(
            right["x"] + 35.0,
            right["y"] + right["h"] + 12.0,
            right["x"] + 145.0,
            right["y"] + right["h"] + 45.0,
        ),
        "Baseline",
        fontsize=11,
        color=muted,
        align=1,
    )
    page.insert_textbox(
        pymupdf.Rect(
            right["x"] + 230.0,
            right["y"] + right["h"] + 12.0,
            right["x"] + 390.0,
            right["y"] + right["h"] + 45.0,
        ),
        "+20 C in P2B, P3B, P4A",
        fontsize=11,
        color=muted,
        align=1,
    )

    legend_y = 870.0
    legend_columns = 3
    legend_column_width = 525.0
    for index, feature_id in enumerate(plot_feature_ids):
        column = index % legend_columns
        row_number = index // legend_columns
        x = 100.0 + column * legend_column_width
        y = legend_y + row_number * 34.0
        color = colors[feature_id]
        _draw_series_segment(
            page,
            (x, y - 4.0),
            (x + 30.0, y - 4.0),
            color,
            dashed=feature_id in DASHED_FEATURE_IDS,
            width=2.5,
        )
        label = _plot_feature_label(feature_id)
        if feature_id in DASHED_FEATURE_IDS:
            label += " (dashed)"
        page.insert_text(
            (x + 38.0, y),
            label,
            fontsize=11,
            color=ink,
        )
    page.insert_text(
        (100.0, 995.0),
        (
            "Open circles mark the unchanged baseline; filled circles mark "
            "synthetic P4A targets."
        ),
        fontsize=11,
        color=muted,
    )

    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
    pixmap.save(str(plot_path))
    document.close()


def scan_sensitivity(
    leak_phases: dict[str, np.ndarray],
    extract_features: FeatureExtractor,
    normal: pd.DataFrame,
    ranking: pd.DataFrame,
    metadata: Mapping[str, tuple[str, str]],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Scan five P4A rise targets and one multi-stage synthetic scenario.

    Single-axis scenarios preserve the observed initial P4A temperature. A
    linear correction over P4A elapsed time changes the endpoint to the target
    rise. The multi-stage case adds 20 C to each temperature sample in P2B,
    P3B, and P4A. These synthetic records are sensitivity probes, not held-out
    validation data or evidence about physical hole size.
    """
    if "feature_id" not in ranking.columns:
        raise KeyError("ranking must contain a feature_id column")

    baseline = _copy_and_validate_phases(leak_phases)
    baseline_rise = float(
        baseline["P4A"][-1, TEMPERATURE_COLUMN]
        - baseline["P4A"][0, TEMPERATURE_COLUMN]
    )
    baseline_initial = float(baseline["P4A"][0, TEMPERATURE_COLUMN])
    baseline_minimum = _verify_nonnegative_temperature("baseline", baseline)
    baseline_features = _feature_values(baseline, extract_features)
    if not baseline_features:
        raise ValueError("extract_features returned no features")

    scenario_data: list[dict[str, Any]] = [
        {
            "scenario_id": "baseline",
            "scenario_label": "Baseline (as observed)",
            "scenario_type": "baseline",
            "target_rise_c": baseline_rise,
            "phases": baseline,
            "features": baseline_features,
            "minimum_temperature_c": baseline_minimum,
            "p4a_initial_preserved": True,
            "valve_pressure_unchanged": True,
            "boundary_changes": [],
        }
    ]

    p4a_times = baseline["P4A"][:, 0]
    if not np.all(np.isfinite(p4a_times)) or np.any(np.diff(p4a_times) < 0.0):
        raise ValueError("P4A relative times must be finite and ordered")
    elapsed = float(p4a_times[-1] - p4a_times[0])
    if elapsed <= 0.0:
        raise ValueError("P4A relative time must span a positive duration")
    ramp_progress = (p4a_times - p4a_times[0]) / elapsed

    target_verifications: list[dict[str, Any]] = []
    for target in P4A_RISE_TARGETS_C:
        scenario_id = f"p4a_rise_{int(target)}c"
        phases = {phase: values.copy() for phase, values in baseline.items()}
        p4a = phases["P4A"]
        current_rise = float(p4a[-1, TEMPERATURE_COLUMN] - p4a[0, TEMPERATURE_COLUMN])
        correction = target - current_rise
        p4a[:, TEMPERATURE_COLUMN] += correction * ramp_progress
        achieved = float(p4a[-1, TEMPERATURE_COLUMN] - p4a[0, TEMPERATURE_COLUMN])
        initial_preserved = bool(
            np.isclose(
                p4a[0, TEMPERATURE_COLUMN],
                baseline_initial,
                rtol=0.0,
                atol=1e-12,
            )
        )
        valve_pressure_unchanged = _valve_pressure_unchanged(baseline, phases)
        minimum_temperature = _verify_nonnegative_temperature(scenario_id, phases)
        if not initial_preserved:
            raise AssertionError(f"{scenario_id} changed the P4A initial temperature")
        if not np.isclose(achieved, target, rtol=0.0, atol=1e-9):
            raise AssertionError(f"{scenario_id} did not reach the requested rise")
        if not valve_pressure_unchanged:
            raise AssertionError(f"{scenario_id} changed valve or pressure samples")

        scenario_data.append(
            {
                "scenario_id": scenario_id,
                "scenario_label": f"P4A rise target {target:g} C",
                "scenario_type": "single_axis",
                "target_rise_c": float(target),
                "phases": phases,
                "features": _feature_values(phases, extract_features),
                "minimum_temperature_c": minimum_temperature,
                "p4a_initial_preserved": initial_preserved,
                "valve_pressure_unchanged": valve_pressure_unchanged,
                "boundary_changes": _boundary_changes(baseline, phases),
            }
        )
        target_verifications.append(
            {
                "scenario_id": scenario_id,
                "requested_target_rise_c": float(target),
                "achieved_target_rise_c": achieved,
                "target_error_c": achieved - float(target),
                "p4a_initial_c": float(p4a[0, TEMPERATURE_COLUMN]),
                "p4a_initial_preserved": initial_preserved,
                "valve_pressure_unchanged": valve_pressure_unchanged,
                "minimum_temperature_c": minimum_temperature,
            }
        )

    multi_stage_id = "multi_stage_plus20c"
    multi_stage = {phase: values.copy() for phase, values in baseline.items()}
    for phase in MULTI_STAGE_PHASES:
        multi_stage[phase][:, TEMPERATURE_COLUMN] += 20.0
    mean_shifts = {
        phase: float(
            np.mean(multi_stage[phase][:, TEMPERATURE_COLUMN])
            - np.mean(baseline[phase][:, TEMPERATURE_COLUMN])
        )
        for phase in MULTI_STAGE_PHASES
    }
    if not all(
        np.isclose(value, 20.0, rtol=0.0, atol=1e-10)
        for value in mean_shifts.values()
    ):
        raise AssertionError(
            "The multi-stage scenario did not add 20 C to each phase mean"
        )
    multi_stage_minimum = _verify_nonnegative_temperature(multi_stage_id, multi_stage)
    multi_stage_unchanged = _valve_pressure_unchanged(baseline, multi_stage)
    if not multi_stage_unchanged:
        raise AssertionError(
            "The multi-stage scenario changed valve or pressure samples"
        )
    scenario_data.append(
        {
            "scenario_id": multi_stage_id,
            "scenario_label": "+20 C in P2B, P3B, and P4A",
            "scenario_type": "multi_stage",
            "target_rise_c": baseline_rise,
            "phases": multi_stage,
            "features": _feature_values(multi_stage, extract_features),
            "minimum_temperature_c": multi_stage_minimum,
            "p4a_initial_preserved": False,
            "valve_pressure_unchanged": multi_stage_unchanged,
            "boundary_changes": _boundary_changes(baseline, multi_stage),
        }
    )

    expected_feature_ids = set(baseline_features)
    for scenario in scenario_data[1:]:
        if set(scenario["features"]) != expected_feature_ids:
            raise ValueError(
                f"Feature set changed for scenario {scenario['scenario_id']}"
            )

    missing_special = set(SPECIAL_FEATURE_IDS).difference(expected_feature_ids)
    if missing_special:
        raise KeyError(
            f"extract_features is missing required sensitivity features: "
            f"{', '.join(sorted(missing_special))}"
        )
    missing_normal = expected_feature_ids.difference(normal.columns)
    if missing_normal:
        raise KeyError(
            f"normal is missing feature columns: {', '.join(sorted(missing_normal))}"
        )

    feature_order = list(baseline_features)
    normal_stats: dict[str, tuple[float, float]] = {}
    for feature_id in feature_order:
        values = pd.to_numeric(normal[feature_id], errors="raise")
        normal_stats[feature_id] = (float(values.mean()), float(values.std(ddof=1)))

    ranked = ranking.dropna(subset=["feature_id"]).copy()
    signed_score_column = next(
        (
            column
            for column in ("signed_z", "signed_z_score", "z_score", "z")
            if column in ranked.columns
        ),
        None,
    )
    if signed_score_column is not None:
        ranked[signed_score_column] = pd.to_numeric(
            ranked[signed_score_column], errors="raise"
        )
        ranked = ranked.sort_values(signed_score_column, ascending=False, kind="stable")
    top_ranked_ids = [str(value) for value in ranked["feature_id"].head(3).tolist()]
    missing_ranked = set(top_ranked_ids).difference(expected_feature_ids)
    if missing_ranked:
        raise KeyError(
            f"ranking top features are missing from extract_features: "
            f"{', '.join(sorted(missing_ranked))}"
        )
    plot_feature_ids = list(dict.fromkeys(top_ranked_ids + list(SPECIAL_FEATURE_IDS)))

    feature_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    for scenario in scenario_data:
        for feature_id in feature_order:
            feature_name, unit = metadata.get(feature_id, (feature_id, ""))
            value = float(scenario["features"][feature_id])
            mean, standard_deviation = normal_stats[feature_id]
            z_score = (
                (value - mean) / standard_deviation
                if np.isfinite(value)
                and np.isfinite(mean)
                and np.isfinite(standard_deviation)
                and standard_deviation > 0.0
                else float("nan")
            )
            common = {
                "scenario_id": scenario["scenario_id"],
                "scenario_label": scenario["scenario_label"],
                "scenario_type": scenario["scenario_type"],
                "p4a_target_rise_c": float(scenario["target_rise_c"]),
                "feature_id": feature_id,
                "feature_name": feature_name,
                "unit": unit,
            }
            feature_rows.append({**common, "feature_value": value})
            score_rows.append(
                {
                    **common,
                    "normal_mean": mean,
                    "normal_std_sample": standard_deviation,
                    "z_score": z_score,
                }
            )

    trends: list[dict[str, Any]] = []
    for feature_id in feature_order:
        points = sorted(
            [
                row
                for row in score_rows
                if row["feature_id"] == feature_id
                and row["scenario_type"] in {"baseline", "single_axis"}
            ],
            key=lambda row: float(row["p4a_target_rise_c"]),
        )
        trends.append(
            {
                "feature_id": feature_id,
                "trend": _trend([float(row["z_score"]) for row in points]),
                "points": [
                    {
                        "p4a_temperature_rise_c": float(row["p4a_target_rise_c"]),
                        "scenario_id": row["scenario_id"],
                        "z_score": (
                            float(row["z_score"])
                            if np.isfinite(float(row["z_score"]))
                            else None
                        ),
                    }
                    for row in points
                ],
            }
        )

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "sensitivity_features.csv"
    scores_path = output_dir / "sensitivity_scores.csv"
    summary_path = output_dir / "sensitivity_summary.json"
    plot_path = output_dir / "sensitivity_curves.png"
    pd.DataFrame(feature_rows).to_csv(features_path, index=False, encoding="utf-8")
    pd.DataFrame(score_rows).to_csv(scores_path, index=False, encoding="utf-8")
    _draw_sensitivity_plot(plot_path, score_rows, plot_feature_ids)

    all_boundary_changes = {
        scenario["scenario_id"]: scenario["boundary_changes"]
        for scenario in scenario_data
        if scenario["boundary_changes"]
    }
    summary = {
        "scenario_count_including_baseline": len(scenario_data),
        "synthetic_scenario_count": len(scenario_data) - 1,
        "baseline_p4a_rise_c": baseline_rise,
        "baseline_minimum_temperature_c": baseline_minimum,
        "p4a_rise_target_checks": target_verifications,
        "multi_stage_mean_shifts_c": mean_shifts,
        "multi_stage_minimum_temperature_c": multi_stage_minimum,
        "multi_stage_valve_pressure_unchanged": multi_stage_unchanged,
        "single_axis_valve_pressure_unchanged": all(
            item["valve_pressure_unchanged"] for item in target_verifications
        ),
        "single_axis_p4a_initial_preserved": all(
            item["p4a_initial_preserved"] for item in target_verifications
        ),
        "endpoint_discontinuities": all_boundary_changes,
        "top_ranked_feature_ids": top_ranked_ids,
        "additional_required_feature_ids": list(SPECIAL_FEATURE_IDS),
        "plot_feature_ids": plot_feature_ids,
        "single_axis_score_trends": trends,
        "score_definition": (
            "(synthetic feature value - normal mean) / "
            "normal sample standard deviation"
        ),
        "plot_rasterizer": "PyMuPDF",
        "artifacts": {
            "features_csv": features_path.name,
            "scores_csv": scores_path.name,
            "summary_json": summary_path.name,
            "plot_png": plot_path.name,
        },
    }
    with summary_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    LOGGER.info(
        "Generated sensitivity artifacts for %d scenarios and %d features",
        len(scenario_data),
        len(feature_order),
    )
    return {
        **summary,
        "features_csv_path": str(features_path),
        "scores_csv_path": str(scores_path),
        "summary_json_path": str(summary_path),
        "plot_png_path": str(plot_path),
    }
