"""Independently check the exported cohort, feature statistics and thresholds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
audit = json.loads((out / "cycle_audit.json").read_text(encoding="utf-8"))
matrix = pd.read_csv(out / "normal_features.csv", encoding="utf-8")
tables = {
    key: pd.read_csv(out / file, encoding="utf-8").set_index("feature_id")
    for key, file in (
        ("dist", "feature_distribution.csv"),
        ("leak", "leak_feature_scores.csv"),
        ("limits", "feature_thresholds.csv"),
        ("rank", "feature_importance_ranking.csv"),
    )
}
dist, leak, limits, rank = [tables[k] for k in ("dist", "leak", "limits", "rank")]
assert matrix.shape == (audit["normal_reference_cycles"], audit["candidate_features"])
assert matrix.shape[1] > 100
assert np.isfinite(matrix.to_numpy()).all()
assert np.isfinite(leak["leak_value"]).all()
assert audit["confirmed_leaks"] == 1 and len(audit["leak_phase_bounds"]) == 9
assert audit["complete_cycles_detected"] == matrix.shape[0] + 1 + sum(audit["excluded_after_detection"].values())
assert all(set(frame.index) == set(matrix.columns) and frame.index.is_unique for frame in tables.values())
assert rank["z_score"].dropna().is_monotonic_decreasing
assert rank["rank"].tolist() == list(range(1, matrix.shape[1] + 1))
assert not rank["feature_name"].str.contains(r"\?{2,}").any()

cols = matrix.columns
values = matrix.to_numpy()
leak_value = leak.loc[cols, "leak_value"].to_numpy()
means = np.mean(values, axis=0)
std = np.std(values, axis=0, ddof=1)
std[np.ptp(values, axis=0) == 0] = 0
np.testing.assert_allclose(dist.loc[cols, "normal_mean"], means, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(dist.loc[cols, "normal_sample_std"], std, rtol=1e-12, atol=1e-12)
valid = std > 0
z = (leak_value[valid] - means[valid]) / std[valid]
np.testing.assert_allclose(leak.loc[cols[valid], "z_score"], z, rtol=1e-10, atol=1e-10)
assert leak.loc[cols[~valid], "z_score"].isna().all()
midrank = 100 * (np.mean(values < leak_value, axis=0) + 0.5 * np.mean(values == leak_value, axis=0))
np.testing.assert_allclose(rank.loc[cols, "normal_percentile_rank_percent"], midrank, atol=1e-10)
for key, formula in (
    ("a", np.percentile(values, 95, axis=0) + 2 * std),
    ("b", np.percentile(values, 99, axis=0)),
    ("c", means + 3 * std),
):
    exported = limits.loc[cols, f"threshold_{key}"].to_numpy()
    np.testing.assert_allclose(exported, formula, rtol=1e-12, atol=1e-12)
    counts = (values > exported).sum(axis=0)
    np.testing.assert_array_equal(limits.loc[cols, f"false_alarm_count_{key}"], counts)
    np.testing.assert_allclose(limits.loc[cols, f"false_alarm_rate_{key}"], counts / len(matrix), atol=1e-12)
np.testing.assert_array_equal(rank.loc[cols, "recommended_threshold"], limits.loc[cols, "threshold_c"])
np.testing.assert_array_equal(rank.loc[cols, "recommended_leak_alarms"], leak_value > (means + 3 * std))
q1, q3 = np.percentile(values, [25, 75], axis=0)
iqr = q3 - q1
outside_iqr = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
np.testing.assert_array_equal(dist.loc[cols, "iqr_outlier_count"], outside_iqr.sum(axis=0))
assert (matrix["temp_P4A_rise_c"] > 20).sum() == audit["p4a_rise_gt_20_n"]
cross_checks = pd.read_csv(out / "cross_check_summary.csv", encoding="utf-8")
assert cross_checks["status"].eq("passed").all()
print(f"PASS: features={len(cols)}, normal={len(matrix)}, confirmed_leaks=1, phases=9, checks={len(cross_checks)}")

scores = pd.read_csv(out / "sensitivity_scores.csv", encoding="utf-8")
synth = pd.read_csv(out / "sensitivity_features.csv", encoding="utf-8")
summary = json.loads((out / "sensitivity_summary.json").read_text(encoding="utf-8"))
assert summary["synthetic_scenario_count"] == 6
assert scores.shape[0] == synth.shape[0] == 7 * len(cols)
assert set(synth["feature_id"]) == set(cols) and np.isfinite(synth["feature_value"]).all()
baseline = synth[synth["scenario_id"] == "baseline"].set_index("feature_id")
np.testing.assert_allclose(baseline.loc[cols, "feature_value"], leak_value)
rise = synth[synth["feature_id"].eq("temp_P4A_rise_c")].sort_values("p4a_target_rise_c")
np.testing.assert_allclose(rise["feature_value"], rise["p4a_target_rise_c"], atol=1e-9)
assert summary["single_axis_valve_pressure_unchanged"] and summary["multi_stage_valve_pressure_unchanged"]
assert summary["single_axis_p4a_initial_preserved"]
assert summary["baseline_minimum_temperature_c"] >= 0
assert summary["multi_stage_minimum_temperature_c"] >= 0
assert all(row["minimum_temperature_c"] >= 0 for row in summary["p4a_rise_target_checks"])
assert all(abs(row["target_error_c"]) <= 1e-9 for row in summary["p4a_rise_target_checks"])
score_values = synth["feature_value"].to_numpy()
scores_std = scores["normal_std_sample"].to_numpy()
scorable = scores_std > 0
np.testing.assert_allclose(
    scores.loc[scorable, "z_score"],
    (score_values[scorable] - scores.loc[scorable, "normal_mean"]) / scores_std[scorable],
)
assert (out / "sensitivity_curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
print("PASS: 6 synthetic scenarios and observed baseline, finite features, target changes and z scores")
