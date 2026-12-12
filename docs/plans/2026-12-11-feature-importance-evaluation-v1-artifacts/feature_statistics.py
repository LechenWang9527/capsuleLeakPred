"""Summarize normal-feature distributions and score one leak cycle."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)

_QUANTILES = {
    "p05": 0.05,
    "p10": 0.10,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p90": 0.90,
    "p95": 0.95,
    "p99": 0.99,
}


def evaluate(
    normal: pd.DataFrame,
    leak: pd.Series,
    metadata: dict[str, tuple[str, str]],
    out_dir: Path,
) -> pd.DataFrame:
    """Export distribution, leak-score, threshold, and ranking tables.

    ``normal`` contains one row per normal cycle and one column per feature.
    ``metadata`` maps each feature identifier to its Chinese display name and
    unit. Empirical percentiles use the explicit midrank definition
    ``(count_less + 0.5 * count_equal) / n``. Normal observations are never
    removed as outliers; IQR fences are used only to count and flag them.

    Returns the ranking sorted by descending signed z score. Features with an
    undefined z score appear last, preserving their input column order.
    """
    if not normal.columns.is_unique:
        raise ValueError("normal must have unique feature columns")
    if not leak.index.is_unique:
        raise ValueError("leak must have unique feature identifiers")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    distribution_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    check_results: dict[str, list[tuple[float, bool]]] = {}

    def record_check(name: str, primary: object, independent: object) -> None:
        """Collect one NumPy/pandas numerical comparison."""
        primary_finite = pd.notna(primary) and np.isfinite(float(primary))
        independent_finite = pd.notna(independent) and np.isfinite(
            float(independent)
        )
        if not primary_finite and not independent_finite:
            difference = float("nan")
            passed = True
        elif primary_finite and independent_finite:
            difference = abs(float(primary) - float(independent))
            passed = bool(
                np.isclose(
                    float(primary),
                    float(independent),
                    rtol=1e-10,
                    atol=1e-10,
                )
            )
        else:
            difference = float("nan")
            passed = False
        check_results.setdefault(name, []).append((difference, passed))

    for column in normal.columns:
        feature_id = str(column)
        feature_name, unit = metadata.get(feature_id, (feature_id, ""))
        numeric = pd.to_numeric(normal[column], errors="coerce")
        all_values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        finite_values = all_values[np.isfinite(all_values)]
        finite_series = pd.Series(finite_values, dtype=np.float64)
        n_finite = int(finite_values.size)
        n_nonfinite = int(all_values.size - n_finite)

        if n_finite:
            mean = float(finite_series.mean())
            median = float(finite_series.median())
            minimum = float(finite_series.min())
            maximum = float(finite_series.max())
            quantile_values = finite_series.quantile(
                list(_QUANTILES.values()), interpolation="linear"
            )
            quantiles = {
                name: float(value)
                for name, value in zip(_QUANTILES, quantile_values)
            }
            q1 = quantiles["p25"]
            q3 = quantiles["p75"]
            iqr = q3 - q1
            mad_raw = float((finite_series - median).abs().median())
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            iqr_outlier_count = int(
                np.count_nonzero(
                    (finite_values < lower_fence)
                    | (finite_values > upper_fence)
                )
            )
            iqr_outlier_rate = iqr_outlier_count / n_finite
            std_sample = (
                float(finite_series.std(ddof=1)) if n_finite >= 2 else float("nan")
            )

            # Independent NumPy checks of the pandas distribution summaries.
            record_check("mean_numpy_vs_pandas", mean, np.mean(finite_values))
            record_check("median_numpy_vs_pandas", median, np.median(finite_values))
            numpy_std = (
                float(np.std(finite_values, ddof=1))
                if n_finite >= 2
                else float("nan")
            )
            record_check("sample_std_numpy_vs_pandas", std_sample, numpy_std)
            numpy_mad = float(np.median(np.abs(finite_values - np.median(finite_values))))
            record_check("raw_mad_numpy_vs_pandas", mad_raw, numpy_mad)
            record_check("minimum_numpy_vs_pandas", minimum, np.min(finite_values))
            record_check("maximum_numpy_vs_pandas", maximum, np.max(finite_values))
            for quantile_name, probability in _QUANTILES.items():
                numpy_quantile = float(
                    np.quantile(finite_values, probability, method="linear")
                )
                record_check(
                    f"{quantile_name}_numpy_vs_pandas",
                    quantiles[quantile_name],
                    numpy_quantile,
                )
            pandas_outlier_count = int(
                (
                    (finite_series < lower_fence)
                    | (finite_series > upper_fence)
                ).sum()
            )
            record_check(
                "iqr_outlier_count_numpy_vs_pandas",
                iqr_outlier_count,
                pandas_outlier_count,
            )
        else:
            mean = median = minimum = maximum = float("nan")
            std_sample = mad_raw = float("nan")
            quantiles = {name: float("nan") for name in _QUANTILES}
            q1 = q3 = iqr = lower_fence = upper_fence = float("nan")
            iqr_outlier_count = 0
            iqr_outlier_rate = float("nan")
            for check_name in (
                "mean_numpy_vs_pandas",
                "median_numpy_vs_pandas",
                "sample_std_numpy_vs_pandas",
                "raw_mad_numpy_vs_pandas",
                "minimum_numpy_vs_pandas",
                "maximum_numpy_vs_pandas",
                "iqr_outlier_count_numpy_vs_pandas",
                *(f"{name}_numpy_vs_pandas" for name in _QUANTILES),
            ):
                record_check(check_name, float("nan"), float("nan"))

        scale_status = (
            "no_finite_normal"
            if n_finite == 0
            else "insufficient_normal"
            if n_finite < 2
            else "zero_variance"
            if std_sample == 0
            else "ok"
        )
        distribution_status = (
            "no_finite_normal"
            if n_finite == 0
            else "insufficient_for_sample_std"
            if n_finite < 2
            else "ok"
        )
        distribution_rows.append(
            {
                "feature_id": feature_id,
                "feature_name": feature_name,
                "unit": unit,
                "n_normal_finite": n_finite,
                "n_normal_nonfinite": n_nonfinite,
                "normal_mean": mean,
                "normal_median": median,
                "normal_sample_std": std_sample,
                "normal_mad_raw": mad_raw,
                "normal_q1": q1,
                "normal_q3": q3,
                "normal_iqr": iqr,
                "normal_p05": quantiles["p05"],
                "normal_p10": quantiles["p10"],
                "normal_p25": quantiles["p25"],
                "normal_p50": quantiles["p50"],
                "normal_p75": quantiles["p75"],
                "normal_p90": quantiles["p90"],
                "normal_p95": quantiles["p95"],
                "normal_p99": quantiles["p99"],
                "normal_min": minimum,
                "normal_max": maximum,
                "iqr_lower_fence": lower_fence,
                "iqr_upper_fence": upper_fence,
                "iqr_outlier_count": iqr_outlier_count,
                "iqr_outlier_rate": iqr_outlier_rate,
                "scale_status": scale_status,
                "distribution_status": distribution_status,
            }
        )

        if column in leak.index:
            leak_numeric = pd.to_numeric(pd.Series([leak.loc[column]]), errors="coerce")
            leak_value = (
                float(leak_numeric.iloc[0])
                if pd.notna(leak_numeric.iloc[0])
                else float("nan")
            )
        else:
            leak_value = float("nan")
        leak_finite = bool(np.isfinite(leak_value))

        if not leak_finite:
            z_score = float("nan")
            z_status = "nonfinite_leak"
        elif n_finite < 2:
            z_score = float("nan")
            z_status = "insufficient_normal"
        elif std_sample == 0:
            z_score = float("nan")
            z_status = "zero_variance"
        else:
            z_score = (leak_value - mean) / std_sample
            z_status = "ok"

        if not leak_finite:
            percentile_rank = float("nan")
            percentile_status = "nonfinite_leak"
        elif n_finite == 0:
            percentile_rank = float("nan")
            percentile_status = "no_finite_normal"
        else:
            count_less = int(np.count_nonzero(finite_values < leak_value))
            count_equal = int(np.count_nonzero(finite_values == leak_value))
            percentile_rank = (
                (count_less + 0.5 * count_equal) / n_finite * 100.0
            )
            percentile_status = "ok"
            pandas_combined_rank = float(
                pd.Series(np.append(finite_values, leak_value))
                .rank(method="average")
                .iloc[-1]
            )
            independent_percentile = (
                (pandas_combined_rank - 1.0) / n_finite * 100.0
            )
            record_check(
                "midrank_percentile_numpy_vs_pandas",
                percentile_rank,
                independent_percentile,
            )

        if not leak_finite:
            mad_robust_score = float("nan")
            mad_status = "nonfinite_leak"
        elif n_finite == 0:
            mad_robust_score = float("nan")
            mad_status = "no_finite_normal"
        elif mad_raw == 0:
            mad_robust_score = float("nan")
            mad_status = "zero_mad"
        else:
            mad_robust_score = abs(leak_value - median) / (1.4826 * mad_raw)
            mad_status = "ok"

        score_rows.append(
            {
                "feature_id": feature_id,
                "feature_name": feature_name,
                "unit": unit,
                "leak_value": leak_value,
                "normal_mean": mean,
                "normal_sample_std": std_sample,
                "z_score": z_score,
                "z_status": z_status,
                "normal_percentile_rank_percent": percentile_rank,
                "percentile_status": percentile_status,
                "normal_median": median,
                "normal_mad_raw": mad_raw,
                "mad_robust_score": mad_robust_score,
                "mad_status": mad_status,
            }
        )

        thresholds: dict[str, float] = {
            "A": float("nan"),
            "B": float("nan"),
            "C": float("nan"),
        }
        independent_thresholds: dict[str, float] = {
            "A": float("nan"),
            "B": float("nan"),
            "C": float("nan"),
        }
        if n_finite:
            thresholds["B"] = quantiles["p99"]
            independent_thresholds["B"] = float(
                np.quantile(finite_values, 0.99, method="linear")
            )
            if n_finite >= 2:
                thresholds["A"] = quantiles["p95"] + 2.0 * std_sample
                thresholds["C"] = mean + 3.0 * std_sample
                independent_std = float(np.std(finite_values, ddof=1))
                independent_thresholds["A"] = float(
                    np.quantile(finite_values, 0.95, method="linear")
                    + 2.0 * independent_std
                )
                independent_thresholds["C"] = float(
                    np.mean(finite_values) + 3.0 * independent_std
                )
        for scheme in ("A", "B", "C"):
            record_check(
                f"threshold_{scheme}_numpy_vs_pandas",
                thresholds[scheme],
                independent_thresholds[scheme],
            )

        threshold_status = {
            scheme: (
                "no_finite_normal"
                if n_finite == 0
                else "insufficient_normal"
                if not np.isfinite(thresholds[scheme])
                else "constant_feature"
                if std_sample == 0
                else "ok"
            )
            for scheme in ("A", "B", "C")
        }
        threshold_record: dict[str, object] = {
            "feature_id": feature_id,
            "feature_name": feature_name,
            "unit": unit,
            "n_normal_finite": n_finite,
            "threshold_a_rule": "P95 + 2 * sample_std",
            "threshold_a": thresholds["A"],
            "threshold_a_status": threshold_status["A"],
            "threshold_b_rule": "P99",
            "threshold_b": thresholds["B"],
            "threshold_b_status": threshold_status["B"],
            "threshold_c_rule": "mean + 3 * sample_std",
            "threshold_c": thresholds["C"],
            "threshold_c_status": threshold_status["C"],
            "recommended_threshold_rule": "C: mean + 3 * sample_std",
            "recommended_threshold": thresholds["C"],
            "recommended_threshold_status": threshold_status["C"],
        }
        for scheme in ("A", "B", "C"):
            threshold = thresholds[scheme]
            if not leak_finite:
                leak_alarm: object = float("nan")
                leak_alarm_status = "nonfinite_leak"
            elif not np.isfinite(threshold):
                leak_alarm = float("nan")
                leak_alarm_status = "threshold_undefined"
            else:
                leak_alarm = bool(leak_value > threshold)
                leak_alarm_status = "alarm" if leak_alarm else "no_alarm"
            if n_finite and np.isfinite(threshold):
                false_alarm_count = int(
                    np.count_nonzero(finite_values > threshold)
                )
                false_alarm_rate = false_alarm_count / n_finite
                pandas_exceedances = finite_series.gt(threshold)
                record_check(
                    f"false_alarm_count_{scheme}_numpy_vs_pandas",
                    false_alarm_count,
                    int(pandas_exceedances.sum()),
                )
                record_check(
                    f"false_alarm_rate_{scheme}_numpy_vs_pandas",
                    false_alarm_rate,
                    float(pandas_exceedances.mean()),
                )
            else:
                false_alarm_count = float("nan")
                false_alarm_rate = float("nan")
                record_check(
                    f"false_alarm_count_{scheme}_numpy_vs_pandas",
                    float("nan"),
                    float("nan"),
                )
                record_check(
                    f"false_alarm_rate_{scheme}_numpy_vs_pandas",
                    float("nan"),
                    float("nan"),
                )
            threshold_record[f"false_alarm_count_{scheme.lower()}"] = (
                false_alarm_count
            )
            threshold_record[f"false_alarm_rate_{scheme.lower()}"] = (
                false_alarm_rate
            )
            threshold_record[f"leak_alarm_{scheme.lower()}"] = leak_alarm
            threshold_record[f"leak_alarm_{scheme.lower()}_status"] = (
                leak_alarm_status
            )
        threshold_record["recommended_false_alarm_count"] = threshold_record[
            "false_alarm_count_c"
        ]
        threshold_record["recommended_false_alarm_rate"] = threshold_record[
            "false_alarm_rate_c"
        ]
        threshold_record["recommended_leak_alarms"] = threshold_record[
            "leak_alarm_c"
        ]
        threshold_record["recommended_leak_alarm_status"] = threshold_record[
            "leak_alarm_c_status"
        ]
        threshold_rows.append(threshold_record)

    distribution_columns = [
        "feature_id",
        "feature_name",
        "unit",
        "n_normal_finite",
        "n_normal_nonfinite",
        "normal_mean",
        "normal_median",
        "normal_sample_std",
        "normal_mad_raw",
        "normal_q1",
        "normal_q3",
        "normal_iqr",
        "normal_p05",
        "normal_p10",
        "normal_p25",
        "normal_p50",
        "normal_p75",
        "normal_p90",
        "normal_p95",
        "normal_p99",
        "normal_min",
        "normal_max",
        "iqr_lower_fence",
        "iqr_upper_fence",
        "iqr_outlier_count",
        "iqr_outlier_rate",
        "scale_status",
        "distribution_status",
    ]
    score_columns = [
        "feature_id",
        "feature_name",
        "unit",
        "leak_value",
        "normal_mean",
        "normal_sample_std",
        "z_score",
        "z_status",
        "normal_percentile_rank_percent",
        "percentile_status",
        "normal_median",
        "normal_mad_raw",
        "mad_robust_score",
        "mad_status",
    ]
    threshold_columns = [
        "feature_id",
        "feature_name",
        "unit",
        "n_normal_finite",
        "threshold_a_rule",
        "threshold_a",
        "threshold_a_status",
        "false_alarm_count_a",
        "false_alarm_rate_a",
        "leak_alarm_a",
        "leak_alarm_a_status",
        "threshold_b_rule",
        "threshold_b",
        "threshold_b_status",
        "false_alarm_count_b",
        "false_alarm_rate_b",
        "leak_alarm_b",
        "leak_alarm_b_status",
        "threshold_c_rule",
        "threshold_c",
        "threshold_c_status",
        "false_alarm_count_c",
        "false_alarm_rate_c",
        "leak_alarm_c",
        "leak_alarm_c_status",
        "recommended_threshold_rule",
        "recommended_threshold",
        "recommended_threshold_status",
        "recommended_false_alarm_count",
        "recommended_false_alarm_rate",
        "recommended_leak_alarms",
        "recommended_leak_alarm_status",
    ]

    threshold_by_id = {row["feature_id"]: row for row in threshold_rows}
    order_by_id = {str(column): order for order, column in enumerate(normal.columns)}
    ranking_rows: list[dict[str, object]] = []
    for score in score_rows:
        threshold = threshold_by_id[score["feature_id"]]
        ranking_rows.append(
            {
                "feature_id": score["feature_id"],
                "feature_name": score["feature_name"],
                "unit": score["unit"],
                "leak_value": score["leak_value"],
                "z_score": score["z_score"],
                "z_status": score["z_status"],
                "normal_percentile_rank_percent": score[
                    "normal_percentile_rank_percent"
                ],
                "percentile_status": score["percentile_status"],
                "mad_robust_score": score["mad_robust_score"],
                "mad_status": score["mad_status"],
                "recommended_threshold_rule": threshold[
                    "recommended_threshold_rule"
                ],
                "recommended_threshold": threshold["recommended_threshold"],
                "recommended_threshold_status": threshold[
                    "recommended_threshold_status"
                ],
                "recommended_false_alarm_count": threshold[
                    "recommended_false_alarm_count"
                ],
                "recommended_false_alarm_rate": threshold[
                    "recommended_false_alarm_rate"
                ],
                "recommended_leak_alarms": threshold[
                    "recommended_leak_alarms"
                ],
                "recommended_leak_alarm_status": threshold[
                    "recommended_leak_alarm_status"
                ],
            }
        )

    ranking_rows.sort(
        key=lambda row: (
            0 if np.isfinite(float(row["z_score"])) else 1,
            -float(row["z_score"])
            if np.isfinite(float(row["z_score"]))
            else 0.0,
            order_by_id[row["feature_id"]],
        )
    )
    for rank, row in enumerate(ranking_rows, start=1):
        row["rank"] = rank
    ranking_columns = [
        "rank",
        "feature_id",
        "feature_name",
        "unit",
        "leak_value",
        "z_score",
        "z_status",
        "normal_percentile_rank_percent",
        "percentile_status",
        "mad_robust_score",
        "mad_status",
        "recommended_threshold_rule",
        "recommended_threshold",
        "recommended_threshold_status",
        "recommended_false_alarm_count",
        "recommended_false_alarm_rate",
        "recommended_leak_alarms",
        "recommended_leak_alarm_status",
    ]

    check_summary_rows = []
    for check_name, results in check_results.items():
        differences = [difference for difference, _ in results if np.isfinite(difference)]
        check_summary_rows.append(
            {
                "check_name": check_name,
                "features_checked": len(results),
                "features_passed": sum(passed for _, passed in results),
                "max_absolute_difference": (
                    max(differences) if differences else float("nan")
                ),
                "status": "passed"
                if all(passed for _, passed in results)
                else "failed",
            }
        )

    distribution = pd.DataFrame(distribution_rows, columns=distribution_columns)
    leak_scores = pd.DataFrame(score_rows, columns=score_columns)
    thresholds_frame = pd.DataFrame(threshold_rows, columns=threshold_columns)
    ranking = pd.DataFrame(ranking_rows, columns=ranking_columns)
    check_summary = pd.DataFrame(
        check_summary_rows,
        columns=[
            "check_name",
            "features_checked",
            "features_passed",
            "max_absolute_difference",
            "status",
        ],
    )

    outputs = {
        "feature_distribution.csv": distribution,
        "leak_feature_scores.csv": leak_scores,
        "feature_thresholds.csv": thresholds_frame,
        "feature_importance_ranking.csv": ranking,
        "cross_check_summary.csv": check_summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(out_dir / filename, index=False, encoding="utf-8", na_rep="")

    LOGGER.info(
        "Feature statistics exported for %d features to %s",
        len(ranking),
        out_dir,
    )
    return ranking
