"""Label-free within-run rolling median, MAD, robust-z, and delta transforms."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.features.phase_sensor import (
    continuous_feature_columns,
    mad_floor_group,
)


def rolling_column_names(cfg: Mapping[str, Any]) -> list[str]:
    """Return the canonical ordered robust-z and physical-delta column names."""
    rolling = cfg["rolling"]
    windows = [int(window) for window in rolling["windows"]]
    robust = [
        f"{feature}__robust_z_k{window}"
        for feature in continuous_feature_columns()
        for window in windows
    ]
    deltas = [
        f"{feature}__delta_k{window}"
        for feature in rolling["delta_features"]
        for window in windows
    ]
    return robust + deltas


def add_rolling_features(
    frame: pd.DataFrame,
    *,
    cfg: Mapping[str, Any],
    strict_schema: bool = False,
) -> pd.DataFrame:
    """Append causal rolling features while preserving input row order and index."""
    rolling = cfg["rolling"]
    windows = [int(window) for window in rolling["windows"]]
    min_history = int(rolling["min_history"])
    normal_scale = float(rolling["normal_scale"])
    floors = rolling["mad_floor_by_group"]
    expected_base_columns = list(
        dict.fromkeys(continuous_feature_columns() + list(rolling["delta_features"]))
    )
    if strict_schema:
        missing_columns = [name for name in expected_base_columns if name not in frame.columns]
        if missing_columns:
            raise ValueError(f"Rolling input is missing canonical base features: {missing_columns}")
    base_columns = [name for name in continuous_feature_columns() if name in frame.columns]
    delta_features = [name for name in rolling["delta_features"] if name in frame.columns]
    transformed_columns = base_columns + [name for name in delta_features if name not in base_columns]
    row_count = len(frame)
    output_columns = {
        f"{feature}__robust_z_k{window}": np.full(row_count, np.nan, dtype=np.float64)
        for feature in base_columns
        for window in windows
    }
    output_columns.update(
        {
            f"{feature}__delta_k{window}": np.full(row_count, np.nan, dtype=np.float64)
            for feature in delta_features
            for window in windows
        }
    )
    cycles_in_run = np.zeros(row_count, dtype=np.int32)
    row_positions = np.arange(row_count, dtype=np.int64)
    ordered = (
        frame.assign(__feature_row_pos=row_positions)
        .sort_values(
            ["meta_workcenter", "meta_t_cure_start", "meta_cycle_idx", "__feature_row_pos"],
            kind="mergesort",
        )
    )
    sorted_positions = ordered["__feature_row_pos"].to_numpy(dtype=np.int64)
    workcenters = frame["meta_workcenter"].astype("string").to_numpy()
    starts = frame["meta_is_post_downtime"].fillna(False).to_numpy(dtype=bool)
    recording_breaks = frame["meta_is_post_recording_break"].fillna(False).to_numpy(dtype=bool)
    source_values = {
        feature: pd.to_numeric(frame[feature], errors="raise").to_numpy(dtype=np.float64)
        for feature in transformed_columns
    }

    run_positions: list[int] = []
    previous_workcenter: str | None = None
    for position in sorted_positions:
        workcenter = str(workcenters[position])
        if (
            not run_positions
            or workcenter != previous_workcenter
            or starts[position]
            or recording_breaks[position]
        ):
            run_positions = []
        cycles_in_run[position] = len(run_positions)

        for feature in base_columns:
            current = source_values[feature][position]
            for window in windows:
                history_positions = run_positions[-window:]
                history = source_values[feature][history_positions]
                history = history[np.isfinite(history)]
                if not np.isfinite(current) or history.size < min_history:
                    continue
                median = float(np.median(history))
                mad = float(np.median(np.abs(history - median)))
                floor = float(floors[mad_floor_group(feature)])
                scale = max(normal_scale * mad, floor)
                output_columns[f"{feature}__robust_z_k{window}"][position] = (current - median) / scale

        for feature in delta_features:
            current = source_values[feature][position]
            for window in windows:
                history_positions = run_positions[-window:]
                history = source_values[feature][history_positions]
                history = history[np.isfinite(history)]
                if not np.isfinite(current) or history.size < min_history:
                    continue
                median = float(np.median(history))
                output_columns[f"{feature}__delta_k{window}"][position] = current - median

        run_positions.append(int(position))
        previous_workcenter = workcenter

    result = frame.copy()
    result["meta_cycles_in_run"] = cycles_in_run
    rolling_frame = pd.DataFrame(output_columns, index=frame.index)
    return pd.concat((result, rolling_frame), axis=1)
