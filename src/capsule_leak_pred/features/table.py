"""Feature table assembly, FC60 joining, schema publication, and build audit."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from capsule_leak_pred.data.raw_io import (
    DEFAULT_PLANT_TIMEZONE,
    TAG_PRESSURE,
    TAG_TEMP,
    TAG_VALVE,
)
from capsule_leak_pred.data.segmentation import (
    CompleteCycle,
    CycleSegmentationResult,
    build_dynamic_grid,
    detect_complete_cycles,
    segment_cycle_phases,
    zoh_resample_single,
)
from capsule_leak_pred.features.phase_sensor import (
    COUNT_FEATURES,
    FLAG_FEATURES,
    continuous_feature_columns,
    extract_phase_features,
    feature_availability,
    feature_source_phases,
    feature_units,
    mad_floor_group,
    phase_feature_columns,
)
from capsule_leak_pred.features.rolling import add_rolling_features, rolling_column_names

METADATA_COLUMNS = (
    "meta_workcenter",
    "meta_barcode",
    "meta_cycle_idx",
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
    "meta_p_high",
    "meta_p_mid_ratio",
    "meta_v_shape",
    "meta_start_dt",
    "meta_cycles_in_run",
    "meta_qc_class",
    "meta_qc_grade",
)
TARGET_COLUMN = "target_leak"
PREDICTOR_GROUPS = {"phase_sensor", "rolling_robust_z", "rolling_delta"}


def feature_columns() -> list[str]:
    """Return the canonical 263 phase-sensor columns."""
    return phase_feature_columns()


def _check_composite_keys(frame: pd.DataFrame, label: str) -> None:
    key = frame[["meta_workcenter", "meta_barcode"]]
    if key.isna().to_numpy().any():
        raise ValueError(f"{label} composite keys contain null values.")
    if key.duplicated().any():
        raise ValueError(f"{label} composite keys are not unique.")


def _check_cu412_label_count(labels: pd.DataFrame) -> bool:
    normalized_workcenter = labels["meta_workcenter"].astype("string").str.strip().str.upper()
    cu412_labels = labels.loc[normalized_workcenter == "CU412"]
    if not cu412_labels.empty and int((cu412_labels["fc60_class"] == "X/").sum()) != 1:
        raise ValueError("CU412 FC60 positive-class count must equal one.")
    return not cu412_labels.empty


def join_fc60_labels(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Join one-to-one FC60 labels and append the two label-only QC metadata fields."""
    telemetry = frame.copy()
    label_rows = labels.copy()
    telemetry["meta_workcenter"] = telemetry["meta_workcenter"].astype("string").str.strip().str.upper()
    telemetry["meta_barcode"] = telemetry["meta_barcode"].astype("string").str.strip()
    label_rows["meta_workcenter"] = label_rows["meta_workcenter"].astype("string").str.strip().str.upper()
    label_rows["meta_barcode"] = label_rows["meta_barcode"].astype("string").str.strip()
    _check_composite_keys(telemetry, "Telemetry")
    _check_composite_keys(label_rows, "FC60")

    target_by_class = {"X/": 1, "O/": 0, "S/": -1, "R/": -1}
    if not label_rows["fc60_class"].isin(target_by_class).all():
        raise ValueError("FC60 contains an unsupported classification.")
    expected_targets = label_rows["fc60_class"].map(target_by_class).astype("int8")
    if not np.array_equal(expected_targets.to_numpy(), label_rows["target_leak"].to_numpy(dtype=np.int8)):
        raise ValueError("FC60 target values do not match the approved class mapping.")

    has_cu412_labels = _check_cu412_label_count(label_rows)

    merged = telemetry.merge(
        label_rows[["meta_workcenter", "meta_barcode", "fc60_class", "fc60_grade", "target_leak"]],
        on=["meta_workcenter", "meta_barcode"],
        how="left",
        validate="one_to_one",
        indicator="__label_match",
        sort=False,
    )
    unmatched = merged["__label_match"] == "left_only"
    merged["meta_qc_class"] = merged["fc60_class"].astype("string").where(~unmatched, "UNMATCHED_NORMAL")
    merged["meta_qc_grade"] = merged["fc60_grade"].astype("string")
    merged[TARGET_COLUMN] = merged[TARGET_COLUMN].fillna(0).astype("int8")
    merged = merged.drop(columns=["fc60_class", "fc60_grade", "__label_match"])
    if len(merged) != len(telemetry):
        raise ValueError("FC60 join changed the telemetry row count.")
    _check_composite_keys(merged, "Joined telemetry")

    if has_cu412_labels:
        event_rows = merged[
            (merged["meta_workcenter"] == "CU412")
            & merged["meta_start_dt"].astype("string").str.startswith("2026-12-07 01:45", na=False)
        ]
        if (
            len(event_rows) != 1
            or int(event_rows.iloc[0][TARGET_COLUMN]) != 1
            or str(event_rows.iloc[0]["meta_qc_class"]) != "X/"
        ):
            raise ValueError("The approved CU412 positive cycle did not match its FC60 label.")
    return merged


def select_supervised_dataset(
    frame: pd.DataFrame,
    schema: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """Return target 0/1 rows and aligned schema-ordered predictors with original dtypes."""
    schema_columns = schema["columns"]
    predictor_columns = [
        column["name"] for column in schema_columns if column["group"] in PREDICTOR_GROUPS
    ]
    excluded_columns = {
        column["name"] for column in schema_columns if column["group"] in {"metadata", "target"}
    }
    if (
        len(predictor_columns) != 1022
        or len(set(predictor_columns)) != 1022
        or any(name == TARGET_COLUMN or name.startswith("meta_") for name in predictor_columns)
        or set(predictor_columns) & excluded_columns
        or schema["column_groups"]["predictors"] != 1022
    ):
        raise ValueError("Feature schema must define exactly 1,022 unique non-metadata predictors.")

    target_columns = [column["name"] for column in schema_columns if column["group"] == "target"]
    if target_columns != [TARGET_COLUMN]:
        raise ValueError("Feature schema must define exactly one target_leak column.")
    missing_columns = [name for name in predictor_columns if name not in frame.columns]
    if missing_columns or TARGET_COLUMN not in frame.columns:
        raise ValueError("Feature frame is missing supervised selection columns.")

    eligible = frame[TARGET_COLUMN].isin((0, 1))
    return frame.loc[eligible, predictor_columns], frame.loc[eligible, TARGET_COLUMN]


def _channels_array(channels: Mapping[str, pd.DataFrame], tag: str) -> tuple[np.ndarray, np.ndarray]:
    frame = channels[tag]
    return frame["t_sec"].to_numpy(dtype=np.float64), frame["val"].to_numpy(dtype=np.float64)


def _cycle_metadata(
    workcenter: str,
    cycle: CompleteCycle,
    result: CycleSegmentationResult,
    plant_timezone: str,
) -> dict[str, Any]:
    return {
        "meta_workcenter": workcenter,
        "meta_barcode": str(cycle.barcode).strip(),
        "meta_cycle_idx": int(cycle.cycle_idx),
        "meta_t_cure_start": float(cycle.t_cure_start),
        "meta_t_cure_end": float(cycle.t_cure_end),
        "meta_cycle_duration_sec": float(cycle.cycle_duration_sec),
        "meta_prev_gap_sec": cycle.prev_gap_sec,
        "meta_next_gap_sec": cycle.next_gap_sec,
        "meta_is_post_downtime": bool(cycle.is_post_downtime),
        "meta_is_post_recording_break": bool(cycle.is_post_recording_break),
        "meta_has_next_tire": bool(cycle.has_next_tire),
        "meta_has_unload_bump": bool(result.has_unload_bump),
        "meta_vacuum_capped_by_stop": bool(result.vacuum_capped_by_stop),
        "meta_p_high": float(result.p_high),
        "meta_p_mid_ratio": float(result.p_mid_ratio),
        "meta_v_shape": float(result.v_shape),
        "meta_start_dt": datetime.fromtimestamp(
            float(cycle.t_cure_start), tz=ZoneInfo(plant_timezone)
        ).strftime("%Y-%m-%d %H:%M:%S"),
    }


def _ordered_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    for name in COUNT_FEATURES:
        frame[name] = pd.array(frame[name], dtype="Int32")
    for name in FLAG_FEATURES:
        frame[name] = pd.array(frame[name], dtype="Int8")
    for name in continuous_feature_columns():
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
    frame["meta_workcenter"] = frame["meta_workcenter"].astype("string")
    frame["meta_barcode"] = frame["meta_barcode"].astype("string")
    frame["meta_cycle_idx"] = frame["meta_cycle_idx"].astype("int32")
    for name in (
        "meta_t_cure_start",
        "meta_t_cure_end",
        "meta_cycle_duration_sec",
        "meta_prev_gap_sec",
        "meta_next_gap_sec",
        "meta_p_high",
        "meta_p_mid_ratio",
        "meta_v_shape",
    ):
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype("float64")
    for name in (
        "meta_is_post_downtime",
        "meta_is_post_recording_break",
        "meta_has_next_tire",
        "meta_has_unload_bump",
        "meta_vacuum_capped_by_stop",
    ):
        frame[name] = frame[name].astype(bool)
    frame["meta_start_dt"] = frame["meta_start_dt"].astype("string")
    frame["meta_cycles_in_run"] = frame["meta_cycles_in_run"].astype("int32")
    frame["meta_qc_class"] = frame["meta_qc_class"].astype("string")
    frame["meta_qc_grade"] = frame["meta_qc_grade"].astype("string")
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int8")
    return frame


def _metadata_schema(plant_timezone: str = DEFAULT_PLANT_TIMEZONE) -> list[dict[str, Any]]:
    definitions = (
        ("meta_workcenter", "string", "identifier", "post_cycle", "required composite key"),
        ("meta_barcode", "string", "identifier", "post_cycle", "required composite key"),
        ("meta_cycle_idx", "int32", "count", "post_cycle", "cycle sequence within workcenter"),
        ("meta_t_cure_start", "float64", "s since Unix epoch", "post_pulse", "cycle start timestamp"),
        ("meta_t_cure_end", "float64", "s since Unix epoch", "post_cycle", "cycle end timestamp"),
        ("meta_cycle_duration_sec", "float64", "s", "post_cycle", "cycle duration"),
        ("meta_prev_gap_sec", "float64", "s", "post_cycle", "null at first retained cycle"),
        ("meta_next_gap_sec", "float64", "s", "post_cycle", "null when raw next crossing is absent"),
        ("meta_is_post_downtime", "bool", "0/1", "post_cycle", "operational reset indicator"),
        ("meta_is_post_recording_break", "bool", "0/1", "post_cycle", "recording reset indicator"),
        ("meta_has_next_tire", "bool", "0/1", "post_cycle", "next-cycle availability"),
        ("meta_has_unload_bump", "bool", "0/1", "post_cycle", "late-phase availability"),
        ("meta_vacuum_capped_by_stop", "bool", "0/1", "post_cycle", "vacuum stop censoring"),
        ("meta_p_high", "float64", "bar", "post_cycle", "adaptive reference scale"),
        ("meta_p_mid_ratio", "float64", "ratio", "post_cycle", "adaptive reference scale"),
        ("meta_v_shape", "float64", "percentage_points", "post_cycle", "adaptive reference scale"),
        (
            "meta_start_dt",
            "string",
            f"plant-local datetime ({plant_timezone})",
            "post_pulse",
            "second precision",
        ),
        ("meta_cycles_in_run", "int32", "count", "post_cycle", "zero-based causal history index"),
        ("meta_qc_class", "string", "category", "label_only", "FC60 class or unmatched normal"),
        ("meta_qc_grade", "string", "category", "label_only", "FC60 grade; null when unmatched"),
    )
    columns = [
        {
            "name": name,
            "group": "metadata",
            "numerical_type": dtype,
            "unit": unit,
            "source_phases": [],
            "availability": availability,
            "missingness_semantics": missingness,
            "rolling_eligible": False,
        }
        for name, dtype, unit, availability, missingness in definitions
    ]
    columns[-2]["allowed_values"] = ["X/", "O/", "S/", "R/", "UNMATCHED_NORMAL"]
    return columns


def _feature_missingness(name: str) -> str:
    """Describe feature-specific missingness, censoring, and defined-flag semantics."""
    if name == "temp_P4B_early_rise_c":
        return "NaN when the early P4B window has no finite temperature observations or the phase is unavailable."
    if name == "temp_P4B_early_rise_slope_c_per_s":
        return (
            "NaN unless the early P4B window has at least two finite temperatures at distinct times "
            "and the phase is available."
        )
    late_phase = name.startswith(
        ("temp_B_", "temp_P4B_", "valve_B_", "valve_P4B_", "pressure_B_", "pressure_P4B_")
    )
    if late_phase:
        return "NaN when the phase has no finite samples or meta_has_unload_bump is false."
    if name == "temp_release_range_c":
        return (
            "NaN when no unload bump is observed or no finite P4A/P4B temperatures exist; otherwise "
            "range over available finite P4A and P4B temperatures."
        )
    if name in COUNT_FEATURES:
        return "Zero when no qualifying valve switches are observed; NaN when the phase is unavailable."
    if name.startswith("valve_") and name.endswith("_frequent_switch"):
        return "Zero when switch count is at or below threshold; NaN when the phase is unavailable."
    if name == "temp_P4A_rise_c":
        return "Zero when fewer than two finite P4A temperatures exist; temp_P4A_rise_defined is then zero."
    if name == "temp_P4A_rise_defined":
        return "Zero when fewer than two finite P4A temperatures exist; one when the rise has two endpoints."
    if name in {"cross_steady_temp_pressure_corr", "cross_steady_temp_valve_corr"}:
        return "Zero when correlation is undefined; the corresponding defined flag distinguishes undefined values."
    if name in {
        "cross_steady_temp_pressure_corr_defined",
        "cross_steady_temp_valve_corr_defined",
    }:
        return "Zero when fewer than two paired finite values exist or either input is constant."
    if name == "cross_steady_valve_to_pressure_std_ratio":
        return "NaN when either standard deviation is missing or pressure standard deviation is not positive."
    if name == "cross_steady_valve_to_pressure_std_ratio_defined":
        return "Zero when either standard deviation is missing or pressure standard deviation is not positive."
    if name == "valve_steady_stable_lt_2_pct":
        return "NaN when steady valve standard deviation is unavailable; otherwise zero or one."
    if name == "valve_P4A_open_to_zero_observed":
        return "Zero when no zero event is observed; one when the return-to-zero event is observed."
    if name in {
        "pressure_P4A_decay_to_zero_observed",
        "pressure_P4A_decay_to_zero_floor_observed",
    }:
        return "Zero when the configured floor is not observed; one when the event is observed."
    if name == "pressure_P4A_decay_to_zero_s":
        return "NaN without a finite P4A pressure peak; otherwise event duration or finite right-censored lower bound."
    if name == "pressure_P4A_decay_to_zero_floor_s":
        return (
            "NaN without a finite P4A pressure peak; otherwise relative-floor duration or finite "
            "right-censored lower bound."
        )
    if name in {"temp_P4A_peak_c", "temp_P4A_time_to_peak_s"}:
        return "NaN when P4A has no finite temperature observations."
    if name in {"cross_P4A_rise_valve_mean_pct", "cross_P4A_rise_pressure_std_bar"}:
        return "NaN when the P4A rise interval has no finite channel observations."
    if name in {"temp_P2A_drop_c", "temp_P2A_rebound_c"}:
        return "NaN when P2A has no finite temperature observations."
    if name == "temp_steady_mean_c":
        return "NaN unless both P2B and P3B have finite temperature means."
    if name in {"temp_steady_peak_c", "temp_steady_std_c", "valve_steady_std_pct", "pressure_steady_std_bar"}:
        return "NaN when the source steady phases have no finite observations."
    return "NaN when no finite source samples exist."


def _schema(
    frame: pd.DataFrame,
    cfg: Mapping[str, Any],
    plant_timezone: str = DEFAULT_PLANT_TIMEZONE,
) -> dict[str, Any]:
    units = feature_units()
    sources = feature_source_phases()
    counts = set(COUNT_FEATURES)
    flags = set(FLAG_FEATURES)
    columns: list[dict[str, Any]] = []
    for name in phase_feature_columns():
        dtype = "Int32" if name in counts else "Int8" if name in flags else "float64"
        column = {
            "name": name,
            "group": "phase_sensor",
            "numerical_type": dtype,
            "unit": units[name],
            "source_phases": list(sources[name]),
            "availability": feature_availability(name),
            "missingness_semantics": _feature_missingness(name),
            "rolling_eligible": name in continuous_feature_columns(),
        }
        if name in {
            "pressure_P4A_decay_to_zero_floor_s",
            "pressure_P4A_decay_to_zero_floor_observed",
        }:
            column["normalization_provenance"] = (
                "Relative to p_high estimated over [0, max(10, round(0.40 * "
                "completed_cycle_duration_sec))) s; the upper boundary is "
                "exclusive on the one-second grid."
            )
        columns.append(column)
    rolling = cfg["rolling"]
    windows = [int(window) for window in rolling["windows"]]
    for feature in continuous_feature_columns():
        for window in windows:
            name = f"{feature}__robust_z_k{window}"
            columns.append(
                {
                    "name": name,
                    "group": "rolling_robust_z",
                    "numerical_type": "float64",
                    "unit": "dimensionless",
                    "source_phases": list(sources[feature]),
                    "availability": feature_availability(feature),
                    "missingness_semantics": (
                        f"Inherits base semantics: {_feature_missingness(feature)} "
                        "Also NaN when current value is missing or fewer than min_history finite prior rows exist."
                    ),
                    "rolling_eligible": False,
                    "base_feature": feature,
                    "window": window,
                    "scale_floor_group": mad_floor_group(feature),
                }
            )
    for feature in rolling["delta_features"]:
        for window in windows:
            name = f"{feature}__delta_k{window}"
            columns.append(
                {
                    "name": name,
                    "group": "rolling_delta",
                    "numerical_type": "float64",
                    "unit": units[feature],
                    "source_phases": list(sources[feature]),
                    "availability": feature_availability(feature),
                    "missingness_semantics": (
                        f"Inherits base semantics: {_feature_missingness(feature)} "
                        "Also NaN when current value is missing or fewer than min_history finite prior rows exist."
                    ),
                    "rolling_eligible": False,
                    "base_feature": feature,
                    "window": window,
                }
            )
    columns.extend(_metadata_schema(plant_timezone))
    columns.append(
        {
            "name": TARGET_COLUMN,
            "group": "target",
            "numerical_type": "int8",
            "unit": "-1/0/1",
            "source_phases": [],
            "availability": "label_only",
            "missingness_semantics": "FC60 S/ and R/ remain excluded as -1; unmatched telemetry maps to 0",
            "rolling_eligible": False,
            "allowed_values": [-1, 0, 1],
        }
    )
    groups = Counter(column["group"] for column in columns)
    group_counts = {
        "phase_sensor": int(groups["phase_sensor"]),
        "rolling_robust_z": int(groups["rolling_robust_z"]),
        "rolling_delta": int(groups["rolling_delta"]),
        "rolling": int(groups["rolling_robust_z"] + groups["rolling_delta"]),
        "metadata": int(groups["metadata"]),
        "target": int(groups["target"]),
        "predictors": int(groups["phase_sensor"] + groups["rolling_robust_z"] + groups["rolling_delta"]),
        "total": len(columns),
    }
    return {
        "schema_version": 2,
        "row_count": int(len(frame)),
        "column_groups": group_counts,
        "rolling": {
            "windows": windows,
            "min_history": int(rolling["min_history"]),
            "normal_scale": float(rolling["normal_scale"]),
            "mad_floor_by_group": {str(key): float(value) for key, value in rolling["mad_floor_by_group"].items()},
            "delta_features": list(rolling["delta_features"]),
            "run_reset_columns": ["meta_is_post_downtime", "meta_is_post_recording_break"],
        },
        "availability_note": (
            "Phase availability is computed offline after pulse segmentation; p_mid_ratio depends on a "
            "pulse-end-relative window, so online alerts must validate boundary availability independently."
        ),
        "columns": columns,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def assemble_feature_table(
    workcenter_channels: Mapping[str, Mapping[str, pd.DataFrame]],
    labels: pd.DataFrame,
    *,
    segmentation_cfg: Mapping[str, Any],
    feature_cfg: Mapping[str, Any],
    ingestion_audit: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Detect and segment each cycle, build causal predictors, then join anonymized labels."""
    _check_cu412_label_count(labels)
    plant_timezone = (ingestion_audit or {}).get("plant_timezone", DEFAULT_PLANT_TIMEZONE)
    rows: list[dict[str, Any]] = []
    detection_diagnostics: Counter[str] = Counter()
    attempted_cycles = 0
    segmentation_failures = 0
    no_bump_cycles = 0
    for raw_workcenter in sorted(workcenter_channels):
        workcenter = str(raw_workcenter).strip().upper()
        channels = workcenter_channels[raw_workcenter]
        diagnostics: dict[str, int] = {}
        cycles = detect_complete_cycles(channels, dict(segmentation_cfg), diagnostics=diagnostics)
        detection_diagnostics.update(diagnostics)
        p_t, p_v = _channels_array(channels, str(segmentation_cfg["channels"]["pressure"]))
        v_t, v_v = _channels_array(channels, str(segmentation_cfg["channels"]["valve"]))
        temp_t, temp_v = _channels_array(channels, str(segmentation_cfg["channels"]["temp"]))
        for cycle in cycles:
            attempted_cycles += 1
            grid = build_dynamic_grid(float(cycle.cycle_duration_sec), dict(segmentation_cfg))
            p_1s = zoh_resample_single(float(cycle.t_cure_start), p_t, p_v, grid)
            v_1s = zoh_resample_single(float(cycle.t_cure_start), v_t, v_v, grid)
            temp_1s = zoh_resample_single(float(cycle.t_cure_start), temp_t, temp_v, grid)
            segmentation = segment_cycle_phases(
                p_1s,
                v_1s,
                temp_1s,
                grid,
                float(cycle.cycle_duration_sec),
                bool(cycle.has_next_tire),
                dict(segmentation_cfg),
            )
            if segmentation is None:
                segmentation_failures += 1
                continue
            if not segmentation.has_unload_bump:
                no_bump_cycles += 1
            feature_values = extract_phase_features(
                p_1s,
                v_1s,
                temp_1s,
                grid,
                segmentation,
                cfg=feature_cfg,
                zero_floor_ratio=float(segmentation_cfg["phases"]["p4a_exhaust"]["zero_floor_ratio"]),
            )
            row = dict(feature_values)
            row.update(_cycle_metadata(workcenter, cycle, segmentation, plant_timezone))
            rows.append(row)
    if segmentation_failures:
        raise ValueError(f"Feature segmentation failed for {segmentation_failures} accepted cycles.")

    frame = pd.DataFrame(rows, columns=phase_feature_columns() + list(METADATA_COLUMNS[:17]))
    frame = add_rolling_features(frame, cfg=feature_cfg, strict_schema=True)
    frame = join_fc60_labels(frame, labels, cfg=feature_cfg)
    ordered_columns = (
        phase_feature_columns()
        + rolling_column_names(feature_cfg)
        + list(METADATA_COLUMNS)
        + [TARGET_COLUMN]
    )
    frame = _ordered_dtypes(frame)
    frame = frame[ordered_columns]
    schema = _schema(frame, feature_cfg, plant_timezone)
    if len(frame.columns) != 1043:
        raise ValueError("Feature table does not match the approved 1,043-column schema.")
    if len(frame) != detection_diagnostics.get("accepted_pulses", attempted_cycles):
        raise ValueError("Retained feature rows do not match accepted cycle detections.")

    config_payload = json.dumps(
        {"segmentation": segmentation_cfg, "features": feature_cfg},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    predictor_columns = phase_feature_columns() + rolling_column_names(feature_cfg)
    numeric_predictors = frame[predictor_columns].select_dtypes(include=[np.number])
    infinite_predictor_count = int(
        np.isinf(numeric_predictors.to_numpy(dtype=np.float64, na_value=np.nan)).sum()
    )
    label_counts = frame["meta_qc_class"].value_counts(dropna=False).to_dict()
    target_counts = frame[TARGET_COLUMN].value_counts(dropna=False).to_dict()
    audit = {
        "audit_version": 2,
        "source": dict(ingestion_audit or {}),
        "configuration_fingerprint_sha256": hashlib.sha256(config_payload).hexdigest(),
        "workcenter_count": int(len(workcenter_channels)),
        "cycle_detection": {
            "accepted_pulses": int(detection_diagnostics.get("accepted_pulses", attempted_cycles)),
            "attempted_cycles": int(attempted_cycles),
            "retained_feature_rows": int(len(frame)),
            "segmentation_failures": int(segmentation_failures),
            "recovered_no_unload_bump_cycles": int(no_bump_cycles),
            "diagnostics": {str(key): int(value) for key, value in detection_diagnostics.items()},
        },
        "keys": {
            "composite_key_columns": ["meta_workcenter", "meta_barcode"],
            "unique_composite_keys": int(len(frame[["meta_workcenter", "meta_barcode"]].drop_duplicates())),
            "duplicate_composite_keys": int(frame[["meta_workcenter", "meta_barcode"]].duplicated().sum()),
        },
        "labels": {
            "class_counts": {str(key): int(value) for key, value in label_counts.items()},
            "target_counts": {str(key): int(value) for key, value in target_counts.items()},
            "matched_rows": int((frame["meta_qc_class"] != "UNMATCHED_NORMAL").sum()),
            "unmatched_normal_rows": int((frame["meta_qc_class"] == "UNMATCHED_NORMAL").sum()),
            "excluded_training_rows": int((frame[TARGET_COLUMN] == -1).sum()),
        },
        "feature_counts": dict(schema["column_groups"]),
        "missingness_by_column": {str(column): int(value) for column, value in frame.isna().sum().items()},
        "infinite_predictor_values": infinite_predictor_count,
    }
    return frame, schema, _jsonable(audit)
