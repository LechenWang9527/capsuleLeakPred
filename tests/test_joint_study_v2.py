"""Integration and contract tests for E1-E5 full study runner (joint_study_v2.py)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.joint_study_v2 import (
    WEEKLY_WINDOW_NAMES,
    _apply_policy_to_cached_scores,
    _build_acceptance_summary,
    _build_strong_signal_priority_decision,
    _validate_v1_diagnostic_source,
    run_joint_selection_study_v2,
)
from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    PER_TIME_SCORE_COLUMNS_V2,
    CycleDecisionV2,
    RealTimeRouteAModel,
    aggregate_cycle_decisions_v2,
    calibrate_joint_scores_v2,
    compute_whole_cycle_max_scores_v2,
    load_replay_v2_config,
    make_replay_v2_fixture,
    prepare_score_frame_v2,
    resolve_causal_per_time_scores,
    run_online_replay_v2,
    validate_per_time_scores_v2,
)
from capsule_leak_pred.features.joint_inputs import (
    FORBIDDEN_INPUT_LABEL_COLS,
    MachineTelemetry,
    RouteConfigSpec,
)
from capsule_leak_pred.features.residual_v2 import compute_cross_cycle_cusum
from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model
from capsule_leak_pred.models.regime_v2 import make_model as make_regime_model
from capsule_leak_pred.models.residual_v2 import FittedResidualModelState, make_model as make_residual_model
from capsule_leak_pred.models.threshold_v2 import load_threshold_v2_config, make_threshold_policy
from scripts.replay_v2 import parse_args as parse_cli_args

PERF_LOGGER = logging.getLogger("test_joint_study_v2.perf")


class TestJointStudyV2(unittest.TestCase):
    """Data-free synthetic unit & integration tests for E1-E5 joint_study_v2."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.replay_cfg, cls.core_cfg = load_replay_v2_config(ROOT / "configs" / "replay_v2.yaml")
        cls.tcfg = load_threshold_v2_config(ROOT / "configs" / "threshold_v2.yaml")
        cls.fx_109 = make_replay_v2_fixture(machine="CU109", seed=42, cfg=cls.core_cfg)
        cls.fx_119 = make_replay_v2_fixture(machine="CU119", seed=43, cfg=cls.core_cfg)
        cls.fx_308 = make_replay_v2_fixture(machine="CU308", sparse_temp=True, seed=44, cfg=cls.core_cfg)
        cls.fx_412 = make_replay_v2_fixture(machine="CU412", sparse_temp=True, seed=45, cfg=cls.core_cfg)

    def test_cached_policy_replay_matches_online_replay_bit_for_bit(self) -> None:
        rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        spec_r20 = rt.list_configs()[0]
        pol = make_threshold_policy(self.tcfg)
        t2_spec = next(p for p in pol.list_policies() if p.policy_id == "T2_quarantine_w200")

        ref_out = run_online_replay_v2(
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            self.fx_109.eval_input,
            rt,
            spec_r20,
            self.core_cfg,
            threshold_policy=pol,
            threshold_spec=t2_spec,
            with_fallback=False,
            seed=42,
        )
        fit_r = rt.fit(self.fx_109.fit_input, spec_r20, seed=42)
        f_sc = rt.score(self.fx_109.fit_input, fit_r)
        c_sc = rt.score(self.fx_109.cal_input, fit_r)
        e_sc = rt.score(self.fx_109.eval_input, fit_r)
        cal_st = calibrate_joint_scores_v2(
            f_sc,
            c_sc,
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            spec_r20,
            self.core_cfg,
            fit_applicable=fit_r.applicable,
            with_fallback=False,
        )
        fast_out = _apply_policy_to_cached_scores(
            f_sc,
            c_sc,
            e_sc,
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            self.fx_109.eval_input,
            cal_st,
            pol,
            t2_spec,
            init_hist_use_fit=True,
        )
        d_ref = ref_out["decisions"]
        d_fast = fast_out["decisions"]
        self.assertTrue(np.array_equal(d_ref.scorable, d_fast.scorable))
        self.assertTrue(np.array_equal(d_ref.alarm, d_fast.alarm))
        self.assertTrue(np.allclose(d_ref.max_score, d_fast.max_score, equal_nan=True))
        self.assertTrue(np.allclose(d_ref.thresholds, d_fast.thresholds, equal_nan=True))
        self.assertTrue(np.allclose(d_ref.first_alarm_rel_t0_s, d_fast.first_alarm_rel_t0_s, equal_nan=True))
        self.assertEqual(ref_out["threshold_state"].history_scores, fast_out["threshold_state"].history_scores)

    def test_integrated_study_synthetic_e1_to_e5_and_label_isolation(self) -> None:
        days_109 = self.fx_109.telemetry.days.copy()
        n_ev_109 = int(np.sum(self.fx_109.eval_mask))
        days_109[self.fx_109.eval_mask] = np.linspace(6, 30, num=n_ev_109, dtype=np.int64)
        tel_109_4w = MachineTelemetry(
            machine=self.fx_109.telemetry.machine,
            starts=self.fx_109.telemetry.starts,
            cycle_idx=self.fx_109.telemetry.cycle_idx,
            y=self.fx_109.telemetry.y,
            days=days_109,
            dates=self.fx_109.telemetry.dates,
            pressure=self.fx_109.telemetry.pressure,
            temp=self.fx_109.telemetry.temp,
            temp_is_fresh=self.fx_109.telemetry.temp_is_fresh,
            valve=self.fx_109.telemetry.valve,
            valve_source=self.fx_109.telemetry.valve_source,
            temp_source_type=self.fx_109.telemetry.temp_source_type,
            epoch_sec=self.fx_109.telemetry.epoch_sec,
        )
        shift_day = int(self.core_cfg["splits"]["cu412_shift_day"])
        days_412 = self.fx_412.telemetry.days.copy()
        n_ev_412 = int(np.sum(self.fx_412.eval_mask))
        days_412[self.fx_412.eval_mask] = np.linspace(max(6, shift_day - 5), shift_day + 5, num=n_ev_412, dtype=np.int64)
        tel_412_shift = MachineTelemetry(
            machine=self.fx_412.telemetry.machine,
            starts=self.fx_412.telemetry.starts,
            cycle_idx=self.fx_412.telemetry.cycle_idx,
            y=self.fx_412.telemetry.y,
            days=days_412,
            dates=self.fx_412.telemetry.dates,
            pressure=self.fx_412.telemetry.pressure,
            temp=self.fx_412.telemetry.temp,
            temp_is_fresh=self.fx_412.telemetry.temp_is_fresh,
            valve=self.fx_412.telemetry.valve,
            valve_source=self.fx_412.telemetry.valve_source,
            temp_source_type=self.fx_412.telemetry.temp_source_type,
            epoch_sec=self.fx_412.telemetry.epoch_sec,
        )
        tel_map = {
            "CU109": tel_109_4w,
            "CU119": self.fx_119.telemetry,
            "CU308": self.fx_308.telemetry,
            "CU412": tel_412_shift,
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="synth_replay",
                routes=("A", "B", "C", "D", "RESID", "E4"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=True,
                include_e1_v1_diagnostic=False,
                seed=42,
            )
            manifest = res["manifest"]
            self.assertTrue(manifest["label_blind_main_fit_cal"])
            self.assertTrue(manifest["predictions_saved_before_label_join"])
            self.assertTrue(manifest["integrated_label_isolation_check"]["passed"])
            self.assertEqual(
                set(manifest["authorized_machines_loaded"]),
                {"CU109", "CU119", "CU308", "CU412"},
            )

            out_dir = Path(res["out_dir"])
            pred_path = out_dir / "predictions" / "eval_cycle_decisions_before_labels.parquet"
            self.assertTrue(pred_path.exists())
            pred_df = pd.read_parquet(pred_path)
            self.assertGreater(len(pred_df), 0)
            for col in FORBIDDEN_INPUT_LABEL_COLS:
                self.assertNotIn(col, pred_df.columns)

            expected_csvs = [
                out_dir / "e1_adaptive_threshold" / "e1_art_policy_comparison.csv",
                out_dir / "e1_adaptive_threshold" / "e1_stress_remove_top_k.csv",
                out_dir / "e1_adaptive_threshold" / "e1_stress_leave_one_cal_day_out.csv",
                out_dir / "e1_adaptive_threshold" / "e1_stress_inject_burst.csv",
                out_dir / "e2_e3_residual" / "e2_e3_residual_comparison.csv",
                out_dir / "e2_e3_residual" / "e2_e3_cu119_cluster_ranking.csv",
                out_dir / "e2_e3_residual" / "e3_cross_cycle_cusum_exploration.csv",
                out_dir / "e4_regime" / "e4_regime_comparison.csv",
                out_dir / "e4_regime" / "e4_cu412_feedback_sensitivity.csv",
                out_dir / "e4_regime" / "e4_contamination_audit.csv",
                out_dir / "e5_joint_selection" / "e5_all_routes_ledger.csv",
                out_dir / "e5_joint_selection" / "e5_weekly_windows_top_routes.csv",
                out_dir / "e5_joint_selection" / "e5_cutoffs_10_20_30.csv",
                out_dir / "e5_joint_selection" / "e5_branch_ablation_and_priority.csv",
                out_dir / "e5_joint_selection" / "e5_acceptance_summary.csv",
            ]
            for csv_p in expected_csvs:
                self.assertTrue(csv_p.exists(), msg=f"Missing export: {csv_p}")

            # Verify every route produced metrics in e5_all_routes_ledger.
            main_df = res["main_ledger"]
            self.assertGreaterEqual(
                len({"A", "B", "C", "D", "RESID", "E4"}.intersection(set(main_df["route"].unique()))),
                6,
            )
            # Verify E4 quarantine non-absorption passed on all machines in synthetic audit.
            contam_df = res["e4_contamination"]
            quar_rows = contam_df[~contam_df["control_only"].to_numpy(dtype=bool)]
            self.assertFalse(quar_rows.empty)
            self.assertTrue((quar_rows["absorbed_n"] == 0).all())
            # Verify CU119 cluster ranking generated valid entries.
            cu119_df = res["cu119_ranking"]
            self.assertFalse(cu119_df.empty)
            self.assertTrue(set(WEEKLY_WINDOW_NAMES).issubset(set(res["weekly_ledger"]["window"].unique())))
            # Verify performance timings and per-machine checkpoints were recorded.
            self.assertTrue((out_dir / "performance_timings.csv").exists())
            self.assertIn("performance_summary", manifest)
            for mc in ("CU109", "CU119", "CU308", "CU412"):
                self.assertTrue((out_dir / "checkpoints" / mc / "done_blind.json").exists())
                self.assertTrue((out_dir / "checkpoints" / mc / "done_eval.json").exists())

            # Regression checks: E4 CU308 dual_parallel matches frozen E4_long_term_fixed,
            # T1/w50/w100 compute real CU412 stability segments, and strong-signal PRIOs populate ablation ledger.
            cu308_chk = manifest["cu308_dual_parallel_matches_long_term_fixed"]
            self.assertTrue(cu308_chk["checked"])
            self.assertTrue(cu308_chk["all_passed"], msg=str(cu308_chk))

            stab_df = res["stability_ledger"]
            for pol_e1 in ("T1_rolling_all_w200", "T2_quarantine_w50", "T2_quarantine_w100"):
                sub_s = stab_df[
                    (stab_df["machine"] == "CU412")
                    & (stab_df["route"] == "A")
                    & (stab_df["config_id"] == "A_rt_r20")
                    & (stab_df["policy_id"] == pol_e1)
                    & (stab_df["regime_name"] == "cu412_dec4_shift")
                ]
                self.assertEqual(len(sub_s), 1)
                self.assertGreater(int(sub_s.iloc[0]["pre_scorable"]), 0)
                self.assertGreater(int(sub_s.iloc[0]["post_scorable"]), 0)

            ab_df = res["ablation_ledger"]
            self.assertIn("first_hit_delta_vs_a_rt", ab_df.columns)
            for req_cid in (
                "R_temp_up_joint",
                "A_rt_r20+R_temp_up_joint",
                "PRIO(A_rt_r20+R_temp_up_joint)",
                "PRIO(A_rt_r20+R_temp_up_cusum)",
                "PRIO(R_temp_up_peak+R_temp_up_cusum)",
                "PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
            ):
                self.assertTrue(((ab_df["config_id"] == req_cid) & (ab_df["machine"] == "POOLED_DEV")).any(), msg=req_cid)

    def test_vectorized_replay_ops_parity_and_scale(self) -> None:
        rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        spec_r20 = rt.list_configs()[0]
        fit_r = rt.fit(self.fx_109.fit_input, spec_r20, seed=42)
        f_sc = rt.score(self.fx_109.fit_input, fit_r)
        c_sc = rt.score(self.fx_109.cal_input, fit_r)
        e_sc = rt.score(self.fx_109.eval_input, fit_r)

        fpca = make_fpca_model()
        spec_d = next(c for c in fpca.list_configs() if c.config_id == "D_temp_pc3_joint")
        fit_d = fpca.fit(self.fx_308.fit_input, spec_d, seed=44)
        raw_d_e = fpca.score(self.fx_308.eval_input, fit_d)
        fb_d_e = resolve_causal_per_time_scores(raw_d_e, self.fx_308.eval_input, spec_d, allow_fallback=True)
        validate_per_time_scores_v2(fb_d_e, self.fx_308.eval_input, spec_d)

        cal_st = calibrate_joint_scores_v2(
            f_sc, c_sc, self.fx_109.fit_input, self.fx_109.cal_input, spec_r20, self.core_cfg,
            fit_applicable=fit_r.applicable, with_fallback=False,
        )
        # Verify row-order invariance and PreparedScoreFrameV2 parity across every field (both native & fallback/unscorable).
        e_perm = e_sc.sample(frac=1.0, random_state=77).reset_index(drop=True)
        dec_base = aggregate_cycle_decisions_v2(e_sc, self.fx_109.eval_input, cal_st)
        prep_perm = prepare_score_frame_v2(e_perm, self.fx_109.eval_input, cal_st.branch_scales)
        dec_perm = aggregate_cycle_decisions_v2(e_perm, self.fx_109.eval_input, cal_st, _prepared=prep_perm)
        self.assertTrue(np.array_equal(dec_base.scorable, dec_perm.scorable))
        self.assertTrue(np.array_equal(dec_base.alarm, dec_perm.alarm))
        self.assertTrue(np.array_equal(dec_base.decision_status, dec_perm.decision_status))
        self.assertTrue(np.allclose(dec_base.max_score, dec_perm.max_score, equal_nan=True))
        self.assertTrue(np.allclose(dec_base.first_alarm_rel_t0_s, dec_perm.first_alarm_rel_t0_s, equal_nan=True))
        self.assertTrue(np.array_equal(dec_base.unscorable_reason, dec_perm.unscorable_reason))

        raw_d_f = fpca.score(self.fx_308.fit_input, fit_d)
        raw_d_c = fpca.score(self.fx_308.cal_input, fit_d)
        fb_d_f = resolve_causal_per_time_scores(raw_d_f, self.fx_308.fit_input, spec_d, allow_fallback=True)
        fb_d_c = resolve_causal_per_time_scores(raw_d_c, self.fx_308.cal_input, spec_d, allow_fallback=True)
        cal_d = calibrate_joint_scores_v2(
            fb_d_f, fb_d_c, self.fx_308.fit_input, self.fx_308.cal_input, spec_d, self.core_cfg,
            fit_applicable=fit_d.applicable, with_fallback=True,
        )
        fb_perm = fb_d_e.sample(frac=1.0, random_state=88).reset_index(drop=True)
        dec_d_base = aggregate_cycle_decisions_v2(fb_d_e, self.fx_308.eval_input, cal_d)
        dec_d_perm = aggregate_cycle_decisions_v2(
            fb_perm,
            self.fx_308.eval_input,
            cal_d,
            _prepared=prepare_score_frame_v2(fb_perm, self.fx_308.eval_input, cal_d.branch_scales),
        )
        self.assertTrue(np.array_equal(dec_d_base.alarm, dec_d_perm.alarm))
        self.assertTrue(np.array_equal(dec_d_base.unscorable_reason, dec_d_perm.unscorable_reason))
        self.assertTrue(np.array_equal(dec_d_base.fallback_used, dec_d_perm.fallback_used))

        # Verify single-cycle (n == 1) fast-path matches batch decision aggregation bit-for-bit.
        dec_batch_cut = aggregate_cycle_decisions_v2(
            e_sc, self.fx_109.eval_input, cal_st, max_rel_t0_s=15.0, max_arrival_rel_t0_s=15.0
        )
        singles_109 = self.fx_109.eval_input.iter_single_cycle_inputs()
        c_grp = {int(cid): g.reset_index(drop=True) for cid, g in e_sc.groupby("cycle_idx", sort=False)}
        for pos_i, one_ev in enumerate(singles_109):
            cid_i = int(one_ev.cycles["cycle_idx"].iloc[0])
            sc_i = c_grp[cid_i]
            validate_per_time_scores_v2(sc_i, one_ev, spec_r20)
            dec_1 = aggregate_cycle_decisions_v2(
                sc_i, one_ev, cal_st, max_rel_t0_s=15.0, max_arrival_rel_t0_s=15.0
            )
            self.assertEqual(bool(dec_1.scorable[0]), bool(dec_batch_cut.scorable[pos_i]))
            self.assertEqual(bool(dec_1.alarm[0]), bool(dec_batch_cut.alarm[pos_i]))
            self.assertEqual(str(dec_1.unscorable_reason[0]), str(dec_batch_cut.unscorable_reason[pos_i]))
            if np.isfinite(dec_1.max_score[0]) or np.isfinite(dec_batch_cut.max_score[pos_i]):
                self.assertAlmostEqual(float(dec_1.max_score[0]), float(dec_batch_cut.max_score[pos_i]), places=12)

        # Scale benchmark: 300,000 rows over 1,000 cycles (synthetic RESID-like score density).
        n_cyc_big = 1000
        per_cyc = 300
        fx_big = make_replay_v2_fixture(
            machine="CU109", n_fit=50, n_cal=50, n_eval=n_cyc_big, seed=123, cfg=self.core_cfg,
        )
        ev_in_big = fx_big.eval_input
        cids_ev = ev_in_big.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        starts_ev = ev_in_big.cycles["start_sec"].to_numpy(dtype=np.float64)
        anchors_ev = ev_in_big.cycles["anchor_sec"].to_numpy(dtype=np.float64)

        rep_cids = np.repeat(cids_ev, per_cyc)
        rep_anch = np.repeat(anchors_ev, per_cyc)
        rep_start = np.repeat(starts_ev, per_cyc)
        taus = np.tile(np.linspace(-250.0, 49.0, per_cyc, dtype=np.float64), n_cyc_big)
        obs_t = np.where(np.isfinite(rep_anch), rep_anch + taus, rep_start + (taus + 250.0))
        rng = np.random.default_rng(123)
        n_big = len(rep_cids)
        big_spec = RouteConfigSpec(
            route="RESID",
            config_id="BENCH_RESID_300K",
            input_group="bench",
            is_default_start=False,
            complexity_dim=1,
            params={"scale_mode": "identity"},
        )
        big_scores = pd.DataFrame(
            {
                "machine": np.full(n_big, "CU109", dtype=object),
                "cycle_idx": rep_cids,
                "config_id": np.full(n_big, "BENCH_RESID_300K", dtype=object),
                "branch": np.where(taus < 0.0, "resid_pre", "resid_p4a").astype(object),
                "obs_time_s": obs_t,
                "arrival_time_s": obs_t + 0.5,
                "rel_t0_s": taus,
                "stage": np.where(taus < 0.0, "P3B", "P4A").astype(object),
                "raw_score": rng.normal(loc=0.2, scale=0.8, size=n_big),
                "scorable": np.ones(n_big, dtype=bool),
                "reason": np.full(n_big, "", dtype=object),
                "state_version": np.full(n_big, INTERFACE_VERSION_V2, dtype=object),
                "timing_label": np.full(n_big, "causal_online_residual", dtype=object),
            }
        )
        scales_big = {
            "resid_pre": cal_st.branch_scales["p4a_rt_r20"],
            "resid_p4a": cal_st.branch_scales["p4a_rt_r20"],
        }
        cal_big = cal_st.__class__(
            machine="CU109",
            route="RESID",
            config_id="BENCH_RESID_300K",
            version_key="CU109|BENCH|v2",
            scale_mode="fit_branch_robust",
            branch_scales=scales_big,
            threshold=1.5,
            alpha=0.005,
            cal_n_scorable=50,
            cal_rank=50,
            rank_resolution_sufficient=True,
            calibration_status="calibrated",
        )
        t0 = time.perf_counter()
        validate_per_time_scores_v2(big_scores, ev_in_big, big_spec)
        max_arr = compute_whole_cycle_max_scores_v2(big_scores, ev_in_big, scales_big)
        prep_big = prepare_score_frame_v2(big_scores, ev_in_big, scales_big)
        for cut in (None, 10.0, 20.0, 30.0, None, 10.0, 20.0, 30.0, None, None):
            dec_b = aggregate_cycle_decisions_v2(
                big_scores,
                ev_in_big,
                cal_big,
                max_rel_t0_s=cut,
                max_arrival_rel_t0_s=cut,
                _prepared=prep_big,
            )
        dt_300k = time.perf_counter() - t0
        self.assertEqual(len(max_arr), n_cyc_big)
        self.assertEqual(len(dec_b.cycle_idx), n_cyc_big)
        msg_300k = f"[PERF] 300k_rows_validate_max_prepare_10x_agg_s={dt_300k:.3f}"
        PERF_LOGGER.info(msg_300k)
        print(msg_300k)
        self.assertLess(dt_300k, 5.0)

    def test_e3_cross_cycle_cusum_reuse_matches_direct_score_cross_cycle(self) -> None:
        res_model = make_residual_model(ROOT / "configs" / "residual_v2.yaml")
        cfg_joint = next(c for c in res_model.list_configs() if c.config_id == "R_temp_up_joint")
        cfg_na = next(c for c in res_model.list_configs() if c.config_id == "R_valve_excess_joint")

        fit_ok = res_model.fit(self.fx_109.fit_input, cfg_joint, seed=42)
        self.assertTrue(fit_ok.applicable)
        cc_true = res_model.score_cross_cycle(
            self.fx_109.eval_input, fit_ok, allow_unconfirmed_machine_segments=True
        )
        cc_false_direct = res_model.score_cross_cycle(
            self.fx_109.eval_input, fit_ok, allow_unconfirmed_machine_segments=False
        )
        cc_false_reused = compute_cross_cycle_cusum(
            self.fx_109.eval_input.cycles,
            cc_true["summary_z"].to_numpy(dtype=np.float64),
            tolerance_k=float(fit_ok.state.cusum_tolerance_k),
            long_stop_gap_s=1800.0,
            allow_unconfirmed_machine_segments=False,
            control_temp_rise_z=cc_true["control_temp_rise_z"].to_numpy(dtype=np.float64),
        )
        pd.testing.assert_frame_equal(cc_false_direct, cc_false_reused)

        fx_novalve = make_replay_v2_fixture(machine="CU109", valve_active=False, seed=42, cfg=self.core_cfg)
        fit_na = res_model.fit(fx_novalve.fit_input, cfg_na, seed=42)
        self.assertFalse(fit_na.applicable)
        cc_na_true = res_model.score_cross_cycle(
            fx_novalve.eval_input, fit_na, allow_unconfirmed_machine_segments=True
        )
        cc_na_direct = res_model.score_cross_cycle(
            fx_novalve.eval_input, fit_na, allow_unconfirmed_machine_segments=False
        )
        is_ok_na = bool(fit_na.applicable and isinstance(fit_na.state, FittedResidualModelState))
        cc_na_reused = compute_cross_cycle_cusum(
            fx_novalve.eval_input.cycles,
            cc_na_true["summary_z"].to_numpy(dtype=np.float64),
            tolerance_k=0.5,
            long_stop_gap_s=1800.0,
            allow_unconfirmed_machine_segments=False,
            control_temp_rise_z=(cc_na_true["control_temp_rise_z"].to_numpy(dtype=np.float64) if is_ok_na else None),
        )
        pd.testing.assert_frame_equal(cc_na_direct, cc_na_reused)

    def test_per_machine_checkpoint_and_resume_equivalence(self) -> None:
        tel_map = {
            "CU109": self.fx_109.telemetry,
            "CU119": self.fx_119.telemetry,
        }
        with tempfile.TemporaryDirectory() as tmp:
            res_fresh = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="ckpt_run",
                routes=("A", "B", "E4"),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=True,
                seed=42,
            )
            self.assertEqual(res_fresh["manifest"]["executed_machines"], ["CU109", "CU119"])
            self.assertEqual(res_fresh["manifest"]["resumed_machines"], [])

            out_dir = Path(res_fresh["out_dir"])
            # Simulate interruption after CU119 blind phase saved but before CU119 eval finished.
            (out_dir / "checkpoints" / "CU119" / "done_eval.json").unlink()
            (out_dir / "checkpoints" / "CU119" / "mc_eval_results.pkl").unlink()
            # Also verify CU109 hits done_eval and CU119 recovers directly from done_blind.
            res_partial = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="ckpt_run",
                routes=("A", "B", "E4"),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=True,
                seed=42,
            )
            self.assertEqual(res_partial["manifest"]["resumed_machines"], ["CU109"])
            self.assertEqual(res_partial["manifest"]["executed_machines"], ["CU119"])
            pd.testing.assert_frame_equal(res_fresh["main_ledger"], res_partial["main_ledger"])
            pd.testing.assert_frame_equal(res_fresh["acceptance_summary"], res_partial["acceptance_summary"])

            # Full resume when both machines finished.
            res_full_resume = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="ckpt_run",
                routes=("A", "B", "E4"),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=True,
                seed=42,
            )
            self.assertEqual(res_full_resume["manifest"]["resumed_machines"], ["CU109", "CU119"])
            self.assertEqual(res_full_resume["manifest"]["executed_machines"], [])
            pd.testing.assert_frame_equal(res_fresh["main_ledger"], res_full_resume["main_ledger"])

            # Signature change (different routes) invalidates checkpoints safely.
            res_invalid = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="ckpt_run",
                routes=("A", "B"),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=True,
                seed=42,
            )
            self.assertEqual(res_invalid["manifest"]["executed_machines"], ["CU109", "CU119"])
            self.assertEqual(res_invalid["manifest"]["resumed_machines"], [])

            # Explicit resume=False (--no-resume) bypasses checkpoints.
            res_no_resume = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="ckpt_run",
                routes=("A", "B"),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc=tel_map,
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=False,
                seed=42,
            )
            self.assertEqual(res_no_resume["manifest"]["executed_machines"], ["CU109", "CU119"])
            self.assertEqual(res_no_resume["manifest"]["resumed_machines"], [])

    def test_realistic_scale_telemetry_timing_diagnostics(self) -> None:
        # 400 realistic-length synthetic cycles (~700s/cycle -> ~260k obs rows, cal >= 200).
        fx_scale = make_replay_v2_fixture(
            machine="CU109",
            n_fit=60,
            n_cal=210,
            n_eval=130,
            seed=2026,
            cfg=self.core_cfg,
        )
        tel_scale = fx_scale.telemetry
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            res_abcd = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=Path(tmp),
                run_id="scale_abcd_e4",
                routes=("A", "B", "C", "D", "E4"),
                machines=("CU109",),
                telemetry_override_by_mc={"CU109": tel_scale},
                include_stress_tests=False,
                include_e1_v1_diagnostic=False,
                include_label_isolation_check=False,
                resume=False,
                seed=42,
            )
            dt_abcd = time.perf_counter() - t0

        perf = res_abcd["manifest"]["performance_summary"]
        timings_df = res_abcd["performance_timings"]
        self.assertFalse(timings_df.empty)
        msg_abcd = f"[PERF] synth_400cyc_abcd_e4_wall_s={dt_abcd:.3f} by_route_s={perf.get('by_route_s')}"
        PERF_LOGGER.info(msg_abcd)
        print(msg_abcd)
        self.assertLess(dt_abcd, 120.0)

        # Diagnostic timing of 1 ResidualModelV2 config on the same 400-cycle input (no brittle bound on C).
        res_model = make_residual_model(ROOT / "configs" / "residual_v2.yaml")
        cfg_r = next(c for c in res_model.list_configs() if c.config_id == "R_temp_up_joint")
        t_r0 = time.perf_counter()
        fit_r = res_model.fit(fx_scale.fit_input, cfg_r, seed=42)
        t_r_fit = time.perf_counter() - t_r0
        t_s0 = time.perf_counter()
        eval_sc_r = res_model.score(fx_scale.eval_input, fit_r)
        t_r_score = time.perf_counter() - t_s0
        validate_per_time_scores_v2(eval_sc_r, fx_scale.eval_input, cfg_r)
        self.assertGreater(len(eval_sc_r), 0)
        msg_resid = f"[PERF] diag_400cyc_resid_1cfg fit_s={t_r_fit:.3f} eval_score_s={t_r_score:.3f} eval_rows={len(eval_sc_r)}"
        PERF_LOGGER.info(msg_resid)
        print(msg_resid)

    def test_cli_replay_flags_parse(self) -> None:
        args = parse_cli_args(["--replay", "--run-id", "test_run", "--routes", "A", "RESID", "--no-resume"])
        self.assertTrue(args.replay)
        self.assertTrue(args.no_resume)
        self.assertEqual(args.run_id, "test_run")
        self.assertEqual(args.routes, ["A", "RESID"])

    def test_acceptance_gates_fail_on_missing_zero_denom_and_cu412_shrinkage(self) -> None:
        base_main = [
            {"suite": "E5", "machine": "CU109", "route": "A", "config_id": "A_rt_r20", "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": "standalone", "control_only": False, "fit_applicable": True, "meets_fp_budget": True, "first_hit": 2, "first_tires": 2, "fp": 1, "scorable": 500, "fp_per_1000": 2.0, "coverage_delta_vs_ref": 0, "missed_first_event_ids": "", "fit_reason": "ok"},
            {"suite": "E5", "machine": "CU412", "route": "A", "config_id": "A_rt_r20", "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": "standalone", "control_only": False, "fit_applicable": True, "meets_fp_budget": True, "first_hit": 3, "first_tires": 3, "fp": 0, "scorable": 400, "fp_per_1000": 0.0, "coverage_delta_vs_ref": 0, "missed_first_event_ids": "", "fit_reason": "ok"},
        ]
        base_week = [
            {"machine": "CU109", "route": "A", "config_id": "A_rt_r20", "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": "standalone", "window": w, "meets_fp_budget": True, "coverage_delta_vs_ref": 0, "first_hit": 1, "fp": 0, "median_earlier_vs_ref_s": 0.0}
            for w in WEEKLY_WINDOW_NAMES[:2]
        ]

        def _cand(mc: str, *, fit_app: bool = True, fh: int = 2, cov: int = 0) -> dict[str, object]:
            return {"suite": "COMBO", "machine": mc, "route": "COMBO", "config_id": "CAND", "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": "strong_signal_priority", "control_only": False, "fit_applicable": fit_app, "meets_fp_budget": True, "first_hit": fh, "first_tires": fh, "fp": 1, "scorable": 400, "fp_per_1000": 2.5, "coverage_delta_vs_ref": cov, "missed_first_event_ids": "", "fit_reason": "ok"}

        def _stab(mc: str, reg: str, *, route: str = "COMBO", cid: str = "CAND", bm: str = "strong_signal_priority", pre_s: int = 100, post_s: int = 100, ok: bool = True) -> dict[str, object]:
            return {"machine": mc, "route": route, "config_id": cid, "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": bm, "regime_name": reg, "pre_scorable": pre_s, "post_scorable": post_s, "pre_fp_per_1000": 1.0, "post_fp_per_1000": 1.0, "both_regimes_meet_budget": ok, "stability_status": "ok" if (pre_s > 0 and post_s > 0) else "unassessable"}

        cand_week = [
            {"machine": "CU109", "route": "COMBO", "config_id": "CAND", "policy_id": "T0_fixed_h0", "eval_variant": "native", "branch_mode": "strong_signal_priority", "window": w, "meets_fp_budget": True, "coverage_delta_vs_ref": 0, "first_hit": 1, "fp": -1, "median_earlier_vs_ref_s": 5.0}
            for w in WEEKLY_WINDOW_NAMES[:2]
        ]
        # 1. Missing CU412 stability segment must fail (never default cu412_ok=True).
        acc_miss, _, _ = _build_acceptance_summary(
            main_metric_rows=base_main + [_cand("CU109", fh=2), _cand("CU412", fh=3)],
            weekly_metric_rows=base_week + cand_week,
            stability_rows=[_stab("CU109", "restart_vs_continuous"), _stab("CU412", "restart_vs_continuous")],
            dev_machines=("CU109",),
            shift_machines=("CU412",),
            core_cfg=self.core_cfg,
        )
        r_miss = acc_miss[acc_miss["config_id"] == "CAND"].iloc[0]
        self.assertFalse(bool(r_miss["cu412_both_le_5pm"]))
        self.assertFalse(bool(r_miss["all_segments_assessable"]))
        self.assertFalse(bool(r_miss["passes_all_acceptance_gates"]))

        # 2. Zero denominator on post segment must fail.
        acc_zero, _, _ = _build_acceptance_summary(
            main_metric_rows=base_main + [_cand("CU109", fh=2), _cand("CU412", fh=3)],
            weekly_metric_rows=base_week + cand_week,
            stability_rows=[_stab("CU109", "restart_vs_continuous"), _stab("CU412", "restart_vs_continuous"), _stab("CU412", "cu412_dec4_shift", post_s=0, ok=False)],
            dev_machines=("CU109",),
            shift_machines=("CU412",),
            core_cfg=self.core_cfg,
        )
        r_zero = acc_zero[acc_zero["config_id"] == "CAND"].iloc[0]
        self.assertFalse(bool(r_zero["cu412_both_le_5pm"]))
        self.assertIn("cu412_segment_missing_or_zero_denominator", str(r_zero["failure_reasons"]))

        # 3. CU412 lost first hit or coverage shrinkage or not_applicable must fail.
        acc_cov, _, _ = _build_acceptance_summary(
            main_metric_rows=base_main + [_cand("CU109", fh=2), _cand("CU412", fh=2, cov=-5)],
            weekly_metric_rows=base_week + cand_week,
            stability_rows=[_stab("CU109", "restart_vs_continuous"), _stab("CU412", "restart_vs_continuous"), _stab("CU412", "cu412_dec4_shift", ok=True)],
            dev_machines=("CU109",),
            shift_machines=("CU412",),
            core_cfg=self.core_cfg,
        )
        r_cov = acc_cov[acc_cov["config_id"] == "CAND"].iloc[0]
        self.assertTrue(bool(r_cov["cu412_both_le_5pm"]))
        self.assertFalse(bool(r_cov["cu412_first_hit_ge_a_rt"]))
        self.assertFalse(bool(r_cov["cu412_coverage_ge_a_rt"]))
        self.assertFalse(bool(r_cov["passes_all_acceptance_gates"]))
        self.assertIn("cu412_lost_first_tire_vs_A_rt", str(r_cov["failure_reasons"]))
        self.assertIn("cu412_coverage_shrunk_vs_A_rt", str(r_cov["failure_reasons"]))

    def test_v1_eval_only_source_rejected_feedback_delay_key_and_priority_preserve(self) -> None:
        # 1. Eval-only source (days >= 6, zero cal) must be marked unavailable without 35 zero-cal rows.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eval_only_p = tmp_dir / "eval_only.parquet"
            full_p = tmp_dir / "full_v1.parquet"
            rows_eval_only = []
            rows_full = []
            for mc in ("CU109", "CU119"):
                for day_i, d_val in enumerate((1, 2, 3, 4, 5, 6, 7)):
                    n_per_d = 120 if d_val in (3, 4) else 20
                    for j in range(n_per_d):
                        rec = {
                            "machine": mc,
                            "day": int(d_val),
                            "start_sec": float(day_i * 10000 + j * 10),
                            "cycle_idx": int(day_i * 1000 + j),
                            "s_col": float(0.1 + 0.001 * j),
                            "y": int(1 if (d_val == 7 and j == 0) else 0),
                        }
                        rows_full.append(rec)
                        if d_val >= 6:
                            rows_eval_only.append(rec)
            pd.DataFrame(rows_full).to_parquet(full_p, index=False)
            pd.DataFrame(rows_eval_only).to_parquet(eval_only_p, index=False)

            ok_ev, _, _ = _validate_v1_diagnostic_source(
                pd.read_parquet(eval_only_p), score_col="s_col", tcfg=self.tcfg, machines=("CU109", "CU119"), min_cal_rank_n=200,
            )
            self.assertFalse(ok_ev)

            res_v1 = run_joint_selection_study_v2(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=tmp_dir,
                run_id="v1_src_check",
                routes=("A",),
                machines=("CU109", "CU119"),
                telemetry_override_by_mc={"CU109": self.fx_109.telemetry, "CU119": self.fx_119.telemetry},
                include_stress_tests=False,
                include_e1_v1_diagnostic=True,
                include_label_isolation_check=False,
                v1_diagnostic_candidates=[(full_p, "s_col", "complete_src"), (eval_only_p, "s_col", "eval_only_src")],
                resume=False,
                seed=42,
            )
            v1_df = res_v1["v1_diagnostic"]
            sub_ev = v1_df[v1_df["v1_source"] == "eval_only_src"]
            self.assertEqual(len(sub_ev), 1)
            self.assertEqual(str(sub_ev.iloc[0]["v1_source_status"]), "unavailable")
            self.assertFalse(bool(sub_ev.iloc[0]["meets_fp_budget"]))
            self.assertEqual(int(sub_ev.iloc[0]["h0_cal_n"]), 0)
            self.assertGreater(len(v1_df[v1_df["v1_source"] == "complete_src"]), 0)

            # 2. Verify delay_days reads regime_v2.yaml feedback_and_promotion.delayed_feedback_days, not threshold_v2 defaults.
            real_reg = make_regime_model(ROOT / "configs" / "regime_v2.yaml")
            real_reg_cfg = dict(real_reg.cfg)
            real_reg_cfg["feedback_and_promotion"] = dict(real_reg_cfg["feedback_and_promotion"], delayed_feedback_days=13)
            real_reg.cfg = real_reg_cfg
            fake_tcfg = dict(self.tcfg)
            fake_tcfg["defaults"] = dict(fake_tcfg["defaults"], delayed_feedback_days=2)
            captured_delays: list[int] = []

            def _fake_fb(*args, **kwargs) -> pd.DataFrame:
                captured_delays.append(int(kwargs["delay_days"]))
                return pd.DataFrame()

            with patch("capsule_leak_pred.evaluation.joint_study_v2.make_regime_model", return_value=real_reg), patch(
                "capsule_leak_pred.evaluation.joint_study_v2.load_threshold_v2_config", return_value=fake_tcfg
            ), patch("capsule_leak_pred.evaluation.joint_study_v2.evaluate_feedback_modes_audit", side_effect=_fake_fb):
                run_joint_selection_study_v2(
                    ROOT,
                    self.replay_cfg,
                    self.core_cfg,
                    output_dir=tmp_dir,
                    run_id="delay_check",
                    routes=("E4",),
                    machines=("CU412",),
                    telemetry_override_by_mc={"CU412": self.fx_412.telemetry},
                    include_stress_tests=False,
                    include_e1_v1_diagnostic=False,
                    include_label_isolation_check=False,
                    resume=False,
                    seed=42,
                )
            self.assertEqual(captured_delays, [13])

        # 3. Verify strong-signal priority helper preserves base alarms & thresholds while letting CUSUM supplement.
        def _mk_dec(route: str, cid: str, alarm: list[bool], arr: list[float], thr: float) -> CycleDecisionV2:
            n = len(alarm)
            al = np.array(alarm, dtype=bool)
            ar = np.array(arr, dtype=np.float64)
            return CycleDecisionV2(
                machine="CU109",
                route=route,
                config_id=cid,
                cycle_idx=np.arange(n, dtype=np.int64),
                scorable=np.ones(n, dtype=bool),
                alarm=al,
                decision_status=np.where(al, "alarm", "normal").astype(object),
                max_score=np.where(al, thr + 1.0, 0.0),
                first_alarm_rel_t0_s=ar,
                first_alarm_obs_time_s=ar,
                first_alarm_arrival_time_s=ar,
                first_alarm_abs_time_s=ar,
                first_alarm_stage=np.where(al, "P4A", "").astype(object),
                first_alarm_branch=np.where(al, route, "").astype(object),
                first_alarm_timing_label=np.where(al, "causal_online", "").astype(object),
                trigger_source=np.where(al, "native", "none").astype(object),
                fallback_used=np.zeros(n, dtype=bool),
                unscorable_reason=np.full(n, "", dtype=object),
                thresholds=np.full(n, thr, dtype=np.float64),
                threshold=thr,
                state_versions=np.full(n, INTERFACE_VERSION_V2, dtype=object),
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )

        dec_a = _mk_dec("A", "A_rt_r20", [True, False, False], [10.0, np.nan, np.nan], thr=3.0)
        dec_pk = _mk_dec("RESID", "R_temp_up_peak", [True, True, False], [15.0, 5.0, np.nan], thr=4.5)
        dec_cu = _mk_dec("RESID", "R_temp_up_cusum", [False, False, True], [np.nan, np.nan, 20.0], thr=2.2)

        prio_pc = _build_strong_signal_priority_decision(
            dec_pk, dec_cu, route="RESID", config_id="PRIO(R_temp_up_peak+R_temp_up_cusum)",
            supp_route_label="RESID_cusum", supp_applicable=True, supp_reason="ok",
        )
        self.assertTrue(np.array_equal(prio_pc.alarm, np.array([True, True, True])))
        self.assertTrue(np.allclose(prio_pc.thresholds, 4.5))
        self.assertEqual(list(prio_pc.trigger_source), ["native", "native", "supplement_RESID_cusum"])

        prio_ap = _build_strong_signal_priority_decision(
            dec_a, dec_pk, route="A+RESID", config_id="PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
            supp_route_label="RESID_peak", supp_applicable=True, supp_reason="ok",
        )
        prio_apc = _build_strong_signal_priority_decision(
            prio_ap, dec_cu, route="A+RESID", config_id="PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
            supp_route_label="RESID_cusum", supp_applicable=True, supp_reason="ok",
        )
        self.assertTrue(np.array_equal(prio_apc.alarm, np.array([True, True, True])))
        self.assertTrue(np.allclose(prio_apc.thresholds, 3.0))
        self.assertEqual(list(prio_apc.trigger_source), ["native", "supplement_RESID_peak", "supplement_RESID_cusum"])


if __name__ == "__main__":
    unittest.main()
