"""Unit tests for Step 2 temporal calibration, MAD-collapse gating, and P4B missingness."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Tuple
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation import (  # noqa: E402
    audit_normal_outliers,
    evaluate_causal_vs_absolute,
    evaluate_p4b_vacuum_features,
    load_step2_config,
    run_step2_evaluation,
    split_temporal_regimes,
    summarize_exploratory_window_tradeoff,
)
from capsule_leak_pred.evaluation.step2_figures import render_step2_figures  # noqa: E402


def _make_synthetic_step2_df() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rng = np.random.default_rng(20261212)
    n_nov = 120
    n_pre04 = 20
    n_post04 = 40
    n = n_nov + n_pre04 + n_post04
    starts = (
        pd.date_range("2026-11-05 00:00:00", periods=n_nov, freq="15min").tolist()
        + pd.date_range("2026-12-02 00:00:00", periods=n_pre04, freq="15min").tolist()
        + pd.date_range("2026-12-05 00:00:00", periods=n_post04, freq="15min").tolist()
    )
    cycles_in_run = np.arange(n, dtype=np.int32)
    cycles_in_run[0:3] = [0, 1, 2]
    cycles_in_run[10:13] = [0, 1, 2]
    is_post_dt = np.zeros(n, dtype=bool)
    is_post_dt[10] = True

    df = pd.DataFrame(
        {
            "meta_workcenter": ["CU412"] * n,
            "meta_barcode": [f"SYNBC{i:06d}" for i in range(n)],
            "meta_cycle_idx": np.arange(n, dtype=np.int32),
            "meta_start_dt": [s.strftime("%Y-%m-%d %H:%M:%S") for s in starts],
            "meta_cycle_duration_sec": np.full(n, 655.0),
            "meta_cycles_in_run": cycles_in_run,
            "meta_is_post_downtime": is_post_dt,
            "meta_is_post_recording_break": np.zeros(n, dtype=bool),
            "meta_has_unload_bump": np.ones(n, dtype=bool),
            "meta_vacuum_capped_by_stop": np.zeros(n, dtype=bool),
            "target_leak": np.zeros(n, dtype=np.int8),
        }
    )

    post04_mask = np.arange(n) >= (n_nov + n_pre04)
    p2b = 58.0 + rng.normal(0.0, 0.3, n)
    p3a_step = 0.008 + rng.normal(0.0, 0.001, n)
    p4a_rise = 0.3 + np.where(post04_mask, 3.0, 0.0) + rng.normal(0.0, 0.2, n)
    p4b_mean = 66.0 + np.where(post04_mask, 22.0, 0.0) + rng.normal(0.0, 3.5, n)
    p4b_early = 22.0 + np.where(post04_mask, -8.0, 0.0) + rng.normal(0.0, 1.0, n)
    b_min = 54.0 + rng.normal(0.0, 0.4, n)
    valve_b_max = np.where(post04_mask, 0.0, 20.0)  # zero Nov MAD, common 0.0 in Dec post-shift
    valve_p4b_max = np.zeros(n, dtype=np.float64)
    valve_p4b_max[n_nov + 2] = 5.0  # varies across non-Nov rows (must NOT be labeled Constant_Zero_Floor)
    press_b_min = np.zeros(n, dtype=np.float64)  # genuinely constant zero

    df["temp_P2B_mean_c"] = p2b
    df["temp_P3A_mean_abs_step_c"] = p3a_step
    df["temp_P4A_rise_c"] = p4a_rise
    df["temp_P4B_mean_c"] = p4b_mean
    df["temp_P4B_early_rise_c"] = p4b_early
    df["temp_P4B_early_rise_slope_c_per_s"] = p4b_early / 25.0
    df["temp_B_min_c"] = b_min
    df["valve_B_max_pct"] = valve_b_max
    df["valve_P4B_max_pct"] = valve_p4b_max
    df["pressure_B_min_bar"] = press_b_min

    warmup = df["meta_cycles_in_run"] < 3
    for feat in ("temp_P2B_mean_c", "temp_P3A_mean_abs_step_c", "temp_P4A_rise_c", "temp_P4B_mean_c", "temp_P4B_early_rise_c", "temp_B_min_c"):
        for k in (5, 10, 20):
            scale_dl = 3.5 if feat == "temp_P4B_mean_c" else (0.001 if feat == "temp_P3A_mean_abs_step_c" else 0.3)
            dl = rng.normal(0.0, scale_dl, n)
            rz = dl / (scale_dl * 1.3)
            dl[warmup] = np.nan
            rz[warmup] = np.nan
            df[f"{feat}__delta_k{k}"] = dl
            df[f"{feat}__robust_z_k{k}"] = rz

    # 1) Small-delta MAD-floor collapse spike in early warmup (<10): scale = 0.45 / 15.0 = 0.03 == floor, delta <= Nov q99, ABS near median
    df.loc[4, "meta_cycles_in_run"] = 4
    df.loc[4, "temp_P2B_mean_c"] = 58.0
    df.loc[4, "temp_P3A_mean_abs_step_c"] = 0.008
    df.loc[4, "temp_P4A_rise_c"] = 0.3
    df.loc[4, "temp_B_min_c"] = 54.0
    df.loc[4, "temp_P4B_mean_c"] = 66.0
    df.loc[4, "temp_P2B_mean_c__delta_k10"] = 0.45
    df.loc[4, "temp_P2B_mean_c__robust_z_k10"] = 15.0
    for other_c in ("temp_P3A_mean_abs_step_c", "temp_P4A_rise_c", "temp_B_min_c", "temp_P4B_mean_c"):
        df.loc[4, f"{other_c}__delta_k10"] = 0.0
        df.loc[4, f"{other_c}__robust_z_k10"] = 0.0

    # 2) Larger-delta scale-floor cycle in P4B (delta=5.2 > floor 5.0 yet < Nov q95 ~ 5.8 -> caught only by max(q95, floor))
    df.loc[60, "temp_P4B_mean_c__delta_k10"] = 5.2
    df.loc[60, "temp_P4B_mean_c__robust_z_k10"] = 5.2 / 0.03

    # 3) Verified step-noise spike (P3A step spike without steady drift)
    df.loc[70, "temp_P3A_mean_abs_step_c"] = 0.050
    df.loc[70, "temp_P2B_mean_c"] = 58.0
    df.loc[70, "temp_P4A_rise_c"] = 0.3
    df.loc[70, "temp_P2B_mean_c__delta_k10"] = 0.2
    df.loc[70, "temp_P2B_mean_c__robust_z_k10"] = 0.5
    df.loc[70, "temp_P4A_rise_c__delta_k10"] = 0.1
    df.loc[70, "temp_P4A_rise_c__robust_z_k10"] = 0.3

    # 4) No-bump NaN row in B/P4B
    df.loc[15, "meta_has_unload_bump"] = False
    for col in ("temp_B_min_c", "temp_P4B_mean_c", "temp_P4B_early_rise_c", "temp_P4B_early_rise_slope_c_per_s", "valve_B_max_pct", "valve_P4B_max_pct", "pressure_B_min_bar"):
        df.loc[15, col] = np.nan

    # 5) Confirmed December leak row at index n - 5
    leak_idx = n - 5
    df.loc[leak_idx, "target_leak"] = 1
    df.loc[leak_idx, "temp_P2B_mean_c"] = 85.0
    df.loc[leak_idx, "temp_P4A_rise_c"] = 45.0
    df.loc[leak_idx, "temp_B_min_c"] = 108.0
    df.loc[leak_idx, "temp_P4B_mean_c"] = 108.5
    df.loc[leak_idx, "temp_P4B_early_rise_c"] = 0.2
    df.loc[leak_idx, "temp_P4B_early_rise_slope_c_per_s"] = 0.02
    df.loc[leak_idx, "valve_B_max_pct"] = 0.0
    df.loc[leak_idx, "valve_P4B_max_pct"] = 2.0  # behind row n_nov+2 (5.0) -> true rank #2, NOT overwritten Constant_Zero_Floor
    for k in (5, 10, 20):
        df.loc[leak_idx, f"temp_P2B_mean_c__delta_k{k}"] = 26.5
        df.loc[leak_idx, f"temp_P2B_mean_c__robust_z_k{k}"] = 39.8
        df.loc[leak_idx, f"temp_P4A_rise_c__delta_k{k}"] = 41.0
        df.loc[leak_idx, f"temp_P4A_rise_c__robust_z_k{k}"] = 85.0
        df.loc[leak_idx, f"temp_B_min_c__delta_k{k}"] = 52.0
        df.loc[leak_idx, f"temp_B_min_c__robust_z_k{k}"] = 70.0
        df.loc[leak_idx, f"temp_P4B_mean_c__delta_k{k}"] = 15.0
        df.loc[leak_idx, f"temp_P4B_mean_c__robust_z_k{k}"] = 30.0
        df.loc[leak_idx, f"temp_P4B_early_rise_c__delta_k{k}"] = -12.0
        df.loc[leak_idx, f"temp_P4B_early_rise_c__robust_z_k{k}"] = -9.5

    schema = {
        "rolling": {
            "mad_floor_by_group": {
                "temperature_levels": 0.03,
                "temperature_mean_abs_steps": 0.0001,
                "valve_levels_and_std": 0.02,
                "pressure_levels_and_std": 0.0005,
            },
            "delta_features": [
                "temp_P2B_mean_c",
                "temp_P3A_mean_abs_step_c",
                "temp_P4A_rise_c",
                "temp_B_min_c",
                "temp_P4B_mean_c",
                "temp_P4B_early_rise_c",
            ],
        },
        "columns": [
            {"name": "temp_P2B_mean_c__robust_z_k10", "base_feature": "temp_P2B_mean_c", "scale_floor_group": "temperature_levels"},
            {"name": "temp_P3A_mean_abs_step_c__robust_z_k10", "base_feature": "temp_P3A_mean_abs_step_c", "scale_floor_group": "temperature_mean_abs_steps"},
            {"name": "temp_P4B_mean_c__robust_z_k10", "base_feature": "temp_P4B_mean_c", "scale_floor_group": "temperature_levels"},
            {"name": "valve_B_max_pct__robust_z_k10", "base_feature": "valve_B_max_pct", "scale_floor_group": "valve_levels_and_std"},
            {"name": "temp_B_min_c", "group": "phase_sensor"},
            {"name": "temp_P4B_mean_c", "group": "phase_sensor"},
            {"name": "temp_P4B_early_rise_c", "group": "phase_sensor"},
            {"name": "temp_P4B_early_rise_slope_c_per_s", "group": "phase_sensor"},
            {"name": "valve_B_max_pct", "group": "phase_sensor"},
            {"name": "valve_P4B_max_pct", "group": "phase_sensor"},
            {"name": "pressure_B_min_bar", "group": "phase_sensor"},
        ],
    }
    return df, schema


class TestStep2Evaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_step2_config(PROJECT_ROOT / "configs" / "evaluation_step2.yaml")
        self.cfg["phenotyping"]["outlier_probe_features"] = [
            "temp_P2B_mean_c",
            "temp_P3A_mean_abs_step_c",
            "temp_P4A_rise_c",
            "temp_B_min_c",
            "temp_P4B_mean_c",
        ]

    def test_temporal_calibration_strictly_excludes_december_and_leak(self) -> None:
        df_a, schema = _make_synthetic_step2_df()
        df_b = df_a.copy()
        dec_mask = pd.to_datetime(df_b["meta_start_dt"]) >= "2026-12-01"
        df_b.loc[dec_mask, "temp_P4A_rise_c"] = 999.0
        df_b.loc[dec_mask, "temp_P2B_mean_c__delta_k10"] = 999.0

        masks_a = split_temporal_regimes(
            df_a, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
        )
        masks_b = split_temporal_regimes(
            df_b, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
        )
        comp_a, _ = evaluate_causal_vs_absolute(df_a, schema, masks_a, self.cfg)
        comp_b, _ = evaluate_causal_vs_absolute(df_b, schema, masks_b, self.cfg)
        pd.testing.assert_series_equal(comp_a["nov_q99"], comp_b["nov_q99"])
        pd.testing.assert_series_equal(comp_a["tau_delta_used"].fillna(-1.0), comp_b["tau_delta_used"].fillna(-1.0))

    def test_calibration_raises_when_positive_in_november(self) -> None:
        df, _ = _make_synthetic_step2_df()
        df.loc[5, "target_leak"] = 1
        with self.assertRaisesRegex(ValueError, "Leakage check failed"):
            split_temporal_regimes(
                df, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
            )

    def test_dual_gate_uses_max_nov_q95_and_two_sided_metrics_agree(self) -> None:
        df, schema = _make_synthetic_step2_df()
        masks = split_temporal_regimes(
            df, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
        )
        comp_df, window_df = evaluate_causal_vs_absolute(df, schema, masks, self.cfg)

        # M1: On noisy P4B mean (Nov q95 > 5.0 floor), DUAL_GATE must choose Nov q95 (> 5.0), blocking cycle 60 (dl=5.2)
        dg_p4b = comp_df[(comp_df["feature"] == "temp_P4B_mean_c") & (comp_df["mode"] == "DUAL_GATE") & (comp_df["window_k"] == 10)].iloc[0]
        self.assertGreater(float(dg_p4b["tau_delta_used"]), 5.2)
        self.assertEqual(str(dg_p4b["tau_delta_source"]), "nov_q95")

        # M6: Two-sided ABS margin for temp_P4B_early_rise_c at Rank #1 must be positive in deviation space
        abs_early = comp_df[(comp_df["feature"] == "temp_P4B_early_rise_c") & (comp_df["mode"] == "ABS")].iloc[0]
        self.assertEqual(int(abs_early["leak_rank"]), 1)
        self.assertGreater(float(abs_early["leak_margin_vs_norm_max"]), 0.0)
        self.assertGreater(float(abs_early["leak_margin_ratio"]), 1.0)
        self.assertIn("or", str(abs_early["threshold_desc"]))

        # M2: Exploratory window note must retain all K candidates cleanly
        exp = summarize_exploratory_window_tradeoff(comp_df, window_df)
        self.assertEqual(exp["candidate_windows_retained_for_step3"], [5, 10, 20])

    def test_phenotype_priority_mad_collapse_and_step_noise_verified(self) -> None:
        df, schema = _make_synthetic_step2_df()
        masks = split_temporal_regimes(
            df, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
        )
        _, audit_df, meta = audit_normal_outliers(df, schema, masks, self.cfg)
        # M4: Cycle 4 has both cold_start (<10) AND verified 0.03-scale collapse -> MAD_FLOOR_COLLAPSE wins priority
        row4 = audit_df[audit_df["meta_cycle_idx"] == 4].iloc[0]
        self.assertEqual(row4["phenotype"], "MAD_FLOOR_COLLAPSE")
        self.assertTrue(bool(row4["flag_cold_start"]))
        self.assertGreater(int(meta["overlap_mad_and_cold_start"]), 0)

        # M4: Cycle 70 spiked on actual P3A step probe -> QUANTIZATION_STEP_NOISE
        row70 = audit_df[audit_df["meta_cycle_idx"] == 70].iloc[0]
        self.assertEqual(row70["phenotype"], "QUANTIZATION_STEP_NOISE")

    def test_p4b_constant_floor_missing_leak_and_no_bogus_z(self) -> None:
        df, schema = _make_synthetic_step2_df()
        masks = split_temporal_regimes(
            df, december_cutoff="2026-12-01", post_shift_cutoff="2026-12-04", warmup_min_history=3, early_run_max_cycles=10
        )
        p4b_df, pred_df = evaluate_p4b_vacuum_features(df, schema, masks, self.cfg)

        # M5: Only truly invariant pressure_B_min_bar gets Constant_Zero_Floor; varying valve_P4B_max_pct stays real rank (#1)
        p_const = p4b_df[p4b_df["feature"] == "pressure_B_min_bar"].iloc[0]
        v_var = p4b_df[p4b_df["feature"] == "valve_P4B_max_pct"].iloc[0]
        v_common = p4b_df[p4b_df["feature"] == "valve_B_max_pct"].iloc[0]
        self.assertEqual(p_const["role_classification"], "Constant_Zero_Floor")
        self.assertNotEqual(v_var["role_classification"], "Constant_Zero_Floor")
        self.assertEqual(int(v_var["leak_rank_abs"]), 2)
        self.assertGreater(float(v_common["leak_z_nov"]), -2000.0)  # schema valve floor 0.02 -> -1000, NOT -20,000,000
        self.assertNotEqual(v_common["role_classification"], "Inversion_Sensitive")

        # M7: Stratified capped/uncapped cols exist and missing leak sorts last without breaking rz_fa_dec04
        self.assertIn("dec04_capped_med", p4b_df.columns)
        df_missing = df.copy()
        df_missing.loc[df_missing["target_leak"] == 1, "temp_P4B_mean_c"] = np.nan
        p4b_miss, _ = evaluate_p4b_vacuum_features(df_missing, schema, masks, self.cfg)
        miss_row = p4b_miss[p4b_miss["feature"] == "temp_P4B_mean_c"].iloc[0]
        self.assertTrue(pd.isna(miss_row["leak_rank_abs"]))
        self.assertEqual(p4b_miss.iloc[-1]["feature"], "temp_P4B_mean_c")
        self.assertTrue(np.isfinite(float(miss_row["fa_dec_post04_rz10_pct"])))
        self.assertEqual(list(pred_df["rel_position"]), ["t-3", "t-2", "t-1", "LEAK_t0"])

    def test_end_to_end_artifacts_and_privacy_zero_barcodes(self) -> None:
        df, schema = _make_synthetic_step2_df()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "data" / "processed").mkdir(parents=True)
            pq = tmp_root / "data" / "processed" / "syn.parquet"
            sc = tmp_root / "data" / "processed" / "schema.json"
            df.to_parquet(pq, index=False)
            sc.write_text(json.dumps(schema), encoding="utf-8")

            cfg = json.loads(json.dumps(self.cfg))
            cfg["inputs"]["parquet_path"] = "data/processed/syn.parquet"
            cfg["inputs"]["schema_path"] = "data/processed/schema.json"
            res = run_step2_evaluation(cfg, project_root=tmp_root)
            figs = render_step2_figures(res, cfg, project_root=tmp_root)
            for rel_fig in figs.values():
                self.assertTrue((tmp_root / rel_fig).exists())
                self.assertGreater((tmp_root / rel_fig).stat().st_size, 1000)

            exp_dir = tmp_root / "experiments" / "cu412_step2_v1"
            for artifact in exp_dir.iterdir():
                text = artifact.read_text(encoding="utf-8")
                self.assertNotIn("SYNBC", text)


if __name__ == "__main__":
    unittest.main()
