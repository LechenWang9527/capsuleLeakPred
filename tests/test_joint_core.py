"""Unit and regression tests for Phase 4 joint-core inputs, calibration, 4 metrics, and folds.

Zero external raw-data dependency and stdlib unittest only (no pytest/scipy/sklearn).
Run from repository root:
    python -B -m unittest discover -s tests -p test_joint_core.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capsule_leak_pred.evaluation.joint_selection import (
    BranchScaleParams,
    CycleDecisionTable,
    JointCalibrationState,
    NON_SELECTABLE_CONTROL_CONFIG_IDS,
    RouteABaselineModel,
    aggregate_cycle_decisions,
    build_outer_and_inner_folds,
    calibrate_joint_scores,
    compare_paired_lead_time,
    compute_phase4_metrics,
    compute_regime_stability,
    evaluate_config_on_split,
    evaluate_cumulative_cutoffs,
    load_route_models,
    make_r20_config,
    make_r30_config,
    pool_phase4_metrics,
    run_joint_selection_study,
    select_candidate_from_inner_folds,
    verify_a0_baselines,
)
from capsule_leak_pred.features.joint_inputs import (
    EARLY_BRANCH_FEATURE_COLS,
    FORBIDDEN_INPUT_LABEL_COLS,
    PER_TIME_SCORE_COLUMNS,
    PROCESS_FEATURE_COLS,
    THERMAL_STATE_FEATURE_COLS,
    JointInputBundle,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    assert_scope_allowed,
    build_per_time_score_frame,
    extract_joint_bundle,
    load_joint_config,
    make_minimal_joint_fixture,
    validate_per_time_scores,
)


class _DummyMultiBranchModel:
    """Minimal synthetic route model exercising multi-branch timing and native missingness."""

    route: str = "B"

    def __init__(self, drop_cycle_ids: set[int] | None = None, add_late_spike: bool = False) -> None:
        self._drop_cycle_ids = drop_cycle_ids or set()
        self._add_late_spike = bool(add_late_spike)

    def list_configs(self) -> list[RouteConfigSpec]:
        return [
            RouteConfigSpec(
                route="B",
                config_id="B_dummy_pair",
                input_group="temp_pair",
                is_default_start=True,
                complexity_dim=2,
                uses_late_branch=self._add_late_spike,
            )
        ]

    def fit(self, train_bundle: JointInputBundle, config: RouteConfigSpec, seed: int = 42) -> RouteFitResult:
        del train_bundle, seed
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={},
            diagnostics={"dummy": True},
        )

    def score(self, eval_bundle: JointInputBundle, fit_result: RouteFitResult) -> pd.DataFrame:
        cids = eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        mat = eval_bundle.curves.temp_rise[:, :21].copy()
        obs = eval_bundle.curves.temp_obs_mask[:, :21].copy()
        for i, cid in enumerate(cids):
            if int(cid) in self._drop_cycle_ids:
                mat[i, :] = np.nan
                obs[i, :] = False
        main_df = build_per_time_score_frame(
            eval_bundle,
            fit_result.config.config_id,
            "p4a_main",
            mat,
            obs,
            offsets_s=eval_bundle.curves.p4a_offsets_s[:21],
            unscorable_reasons="dummy_native_missing",
        )
        if not self._add_late_spike:
            return main_df

        late_mat = eval_bundle.curves.temp_rise[:, 21:31].copy()
        late_obs = eval_bundle.curves.temp_obs_mask[:, 21:31].copy()
        # Inject strong late score at tau=25 for eval bundles to test early-alarm preservation.
        if eval_bundle.split_role == "eval":
            late_mat[:, 4] = np.where(late_obs[:, 4], 50.0, np.nan)
        late_df = build_per_time_score_frame(
            eval_bundle,
            fit_result.config.config_id,
            "p4a_late",
            late_mat,
            late_obs,
            offsets_s=eval_bundle.curves.p4a_offsets_s[21:31],
            unscorable_reasons="dummy_late_missing",
        )
        return pd.concat([main_df, late_df], ignore_index=True)


class TestJointCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_joint_config(ROOT / "configs" / "joint_core.yaml")
        cls.fx_default = make_minimal_joint_fixture(
            machine="CU109",
            n_fit=45,
            n_cal=205,
            n_eval=60,
            valve_active=True,
            include_cluster_event=True,
            seed=42,
            cfg=cls.cfg,
        )

    def test_scope_guard_blocks_cu410_and_cug02(self) -> None:
        assert_scope_allowed(["CU109", "CU119", "CU308", "CU412"], self.cfg)
        for bad in ("CU410", "cu410", "CUG02", "G02"):
            with self.assertRaises(ValueError):
                assert_scope_allowed([bad], self.cfg)

    def test_minimal_fixture_schema_and_label_isolation(self) -> None:
        fx = self.fx_default
        for bundle in (fx.full_bundle, fx.fit_bundle, fx.cal_bundle, fx.eval_bundle):
            self.assertTrue(FORBIDDEN_INPUT_LABEL_COLS.isdisjoint(bundle.cycles.columns))
            for col in PROCESS_FEATURE_COLS + THERMAL_STATE_FEATURE_COLS + EARLY_BRANCH_FEATURE_COLS:
                self.assertIn(col, bundle.cycles.columns)
            self.assertEqual(bundle.curves.temp_rise.shape, (bundle.n_cycles, 31))
            self.assertEqual(bundle.curves.pre_temp_rise.shape, (bundle.n_cycles, 60))

        self.assertGreaterEqual(fx.cal_bundle.n_cycles, 199)
        self.assertTrue(fx.fit_bundle.channel_availability.valve_active_p4a)

        # Constructing a JointInputBundle containing label column y must raise immediately.
        bad_df = fx.eval_bundle.cycles.copy()
        bad_df["y"] = 0
        with self.assertRaises(ValueError):
            JointInputBundle(
                machine=fx.machine,
                split_role="eval",
                fold_id=0,
                cycles=bad_df,
                curves=fx.eval_bundle.curves,
                fit_ref=fx.fit_ref,
            )

    def test_unified_protocol_and_score_validation_guards(self) -> None:
        model = RouteABaselineModel()
        self.assertIsInstance(model, JointRouteModel)
        c_r20 = make_r20_config("A0_r20")
        fit_res = model.fit(self.fx_default.fit_bundle, c_r20, seed=42)
        self.assertTrue(fit_res.applicable)
        scores_df = model.score(self.fx_default.eval_bundle, fit_res)
        for col in PER_TIME_SCORE_COLUMNS:
            self.assertIn(col, scores_df.columns)
        validate_per_time_scores(scores_df, self.fx_default.eval_bundle, c_r20)

        # 1. Dropped cycle must fail validation.
        first_cid = int(self.fx_default.eval_bundle.cycles["cycle_idx"].iloc[0])
        with self.assertRaises(ValueError):
            validate_per_time_scores(
                scores_df[scores_df["cycle_idx"] != first_cid],
                self.fx_default.eval_bundle,
                c_r20,
            )

        # 2. Finite score (e.g. 0.0) on scorable=False must fail validation.
        bad_zero = scores_df.copy()
        unsc_ix = bad_zero.index[~bad_zero["scorable"]]
        self.assertGreater(len(unsc_ix), 0)
        bad_zero.loc[unsc_ix[0], "raw_score"] = 0.0
        with self.assertRaises(ValueError):
            validate_per_time_scores(bad_zero, self.fx_default.eval_bundle, c_r20)

        # 3. Missing reason on scorable=False must fail validation.
        bad_reason = scores_df.copy()
        bad_reason.loc[unsc_ix[0], "reason"] = ""
        with self.assertRaises(ValueError):
            validate_per_time_scores(bad_reason, self.fx_default.eval_bundle, c_r20)

        # 4. NaN score on scorable=True must fail validation.
        bad_nan = scores_df.copy()
        sc_ix = bad_nan.index[bad_nan["scorable"]]
        bad_nan.loc[sc_ix[0], "raw_score"] = np.nan
        with self.assertRaises(ValueError):
            validate_per_time_scores(bad_nan, self.fx_default.eval_bundle, c_r20)

    def test_strict_prefix_causality_raw_telemetry_and_bundle_truncation(self) -> None:
        fx = make_minimal_joint_fixture(
            machine="CU109",
            n_fit=20,
            n_cal=15,
            n_eval=20,
            bump_tau=24,
            seed=7,
            cfg=self.cfg,
        )
        # Pick Event 1 leak cycle inside eval.
        ev1_rows = np.flatnonzero((fx.y_full == 1) & fx.is_first_tire_full)
        target_idx = int(ev1_rows[0])
        target_mask = np.zeros(len(fx.y_full), dtype=bool)
        target_mask[target_idx] = True

        full_one = fx.full_bundle.subset(target_mask, split_role="eval", fold_id=0)
        mark = int(full_one.cycles["anchor_sec"].iloc[0])
        model = RouteABaselineModel()
        c_r30 = model.list_configs()[1]
        fit_res = model.fit(fx.fit_bundle, c_r30, seed=42)
        sc_full = model.score(full_one, fit_res)

        for tau_cut in (0, 10, 20, 23, 26):
            corrupted = MachineTelemetry(
                machine=fx.telemetry.machine,
                starts=fx.telemetry.starts,
                cycle_idx=fx.telemetry.cycle_idx,
                y=fx.telemetry.y,
                days=fx.telemetry.days,
                dates=fx.telemetry.dates,
                pressure=fx.telemetry.pressure.copy(),
                temp=fx.telemetry.temp.copy(),
                temp_is_fresh=fx.telemetry.temp_is_fresh.copy(),
                valve=fx.telemetry.valve.copy() if fx.telemetry.valve is not None else None,
                valve_source=fx.telemetry.valve_source,
                temp_source_type=fx.telemetry.temp_source_type,
                epoch_sec=fx.telemetry.epoch_sec,
            )
            t_cut = mark + tau_cut
            corrupted.pressure[t_cut + 1 :] = 999.0
            corrupted.temp[t_cut + 1 :] = 195.0
            corrupted.temp_is_fresh[t_cut + 1 :] = True
            if corrupted.valve is not None:
                corrupted.valve[t_cut + 1 :] = 100.0

            cut_one = extract_joint_bundle(
                corrupted,
                fx.fit_ref,
                fx.cfg,
                cycle_mask=target_mask,
                split_role="eval",
                fold_id=0,
                rel_t0_cutoff=tau_cut,
            )
            upto = tau_cut + 1
            for attr in (
                "temp_rise",
                "traj_dev",
                "running_max_temp_rise",
                "running_max_traj_dev",
                "press_pos_dev_signed",
                "valve_pprog_dev_signed",
            ):
                np.testing.assert_allclose(
                    getattr(full_one.curves, attr)[:, :upto],
                    getattr(cut_one.curves, attr)[:, :upto],
                    equal_nan=True,
                )
            np.testing.assert_allclose(
                full_one.curves.pre_temp_rise,
                cut_one.curves.pre_temp_rise,
                equal_nan=True,
            )
            np.testing.assert_array_equal(
                full_one.curves.before_unload_mask[:, :upto],
                cut_one.curves.before_unload_mask[:, :upto],
            )
            np.testing.assert_array_equal(
                full_one.curves.late_gate_ok_mask[:, :upto],
                cut_one.curves.late_gate_ok_mask[:, :upto],
            )

            # Model scores at rel_t0_s <= tau_cut must be bit-for-bit identical.
            sc_cut = model.score(cut_one, fit_res)
            sc_trunc = model.score(full_one.truncate_p4a(tau_cut), fit_res)
            f_sub = sc_full[sc_full["rel_t0_s"] <= tau_cut].sort_values("rel_t0_s")["raw_score"].to_numpy()
            c_sub = sc_cut[sc_cut["rel_t0_s"] <= tau_cut].sort_values("rel_t0_s")["raw_score"].to_numpy()
            t_sub = sc_trunc[sc_trunc["rel_t0_s"] <= tau_cut].sort_values("rel_t0_s")["raw_score"].to_numpy()
            np.testing.assert_allclose(f_sub, c_sub, equal_nan=True)
            np.testing.assert_allclose(f_sub, t_sub, equal_nan=True)

    def test_four_tire_cluster_late_hit_not_counted_as_first_tire_hit(self) -> None:
        fx = make_minimal_joint_fixture(
            machine="CU119",
            n_fit=45,
            n_cal=205,
            n_eval=60,
            valve_active=False,
            include_cluster_event=True,
            seed=42,
            cfg=self.cfg,
        )
        self.assertFalse(fx.fit_bundle.channel_availability.valve_active_p4a)
        self.assertTrue(np.all(np.isnan(fx.eval_bundle.curves.valve_pprog_dev_signed)))

        model = RouteABaselineModel()
        c_r20 = make_r20_config("A0_r20")
        ev_eval = fx.event_ids_full[fx.eval_mask]
        first_eval = fx.is_first_tire_full[fx.eval_mask]
        pseq_eval = fx.pos_seq_full[fx.eval_mask]

        out = evaluate_config_on_split(
            model,
            c_r20,
            fx.fit_bundle,
            fx.cal_bundle,
            fx.eval_bundle,
            fx.y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            self.cfg,
            include_fallback=False,
            include_cutoffs=False,
        )["variants"]["native"]

        met = out["metrics"]
        dec: CycleDecisionTable = out["decisions"]
        # Event 1 (single tire) hit + Event 2 (4-tire cluster) hits Tire 4 only -> events_hit=2, first_hit=1!
        self.assertEqual(met["events"], 2)
        self.assertEqual(met["events_hit"], 2)
        self.assertEqual(met["first_tires"], 2)
        self.assertEqual(met["first_hit"], 1)
        self.assertEqual(met["positive"], 5)
        self.assertEqual(met["detected"], 2)

        cl_idx = np.flatnonzero(ev_eval == fx.cluster_event_id)
        self.assertEqual(cl_idx.size, 4)
        self.assertFalse(bool(dec.alarm[cl_idx[0]]))
        self.assertEqual(int(np.sum(dec.alarm[cl_idx[:3]])), 0)
        self.assertTrue(bool(dec.alarm[cl_idx[3]]))

    def test_calibration_rank_resolution_guard_and_carryforward(self) -> None:
        model = RouteABaselineModel()
        c_r20 = make_r20_config("A1_r20")
        fit_hi = model.fit(self.fx_default.fit_bundle, c_r20)
        cal_hi = calibrate_joint_scores(
            model.score(self.fx_default.fit_bundle, fit_hi),
            model.score(self.fx_default.cal_bundle, fit_hi),
            self.fx_default.fit_bundle,
            self.fx_default.cal_bundle,
            c_r20,
            self.cfg,
            fold_id=1,
        )
        self.assertTrue(cal_hi.rank_resolution_sufficient)
        self.assertEqual(cal_hi.calibration_status, "calibrated")
        self.assertTrue(math.isfinite(cal_hi.threshold))

        # Low-N calibration (< 199) without prior must fail rank guard and yield NaN threshold.
        small_cal_b = self.fx_default.cal_bundle.subset(np.arange(25, dtype=np.int64), split_role="cal", fold_id=2)
        fit_sc = model.score(self.fx_default.fit_bundle, fit_hi)
        small_cal_sc = model.score(small_cal_b, fit_hi)
        cal_low = calibrate_joint_scores(
            fit_sc,
            small_cal_sc,
            self.fx_default.fit_bundle,
            small_cal_b,
            c_r20,
            self.cfg,
            prior_valid_calibration=None,
            fold_id=2,
        )
        self.assertFalse(cal_low.rank_resolution_sufficient)
        self.assertFalse(math.isfinite(cal_low.threshold))
        self.assertEqual(cal_low.calibration_status, "insufficient_calibration_samples")

        # Version-matched prior valid calibration is carried forward explicitly.
        cal_carry = calibrate_joint_scores(
            fit_sc,
            small_cal_sc,
            self.fx_default.fit_bundle,
            small_cal_b,
            c_r20,
            self.cfg,
            prior_valid_calibration=cal_hi,
            fold_id=2,
        )
        self.assertEqual(cal_carry.calibration_status, "carried_forward_prior_threshold")
        self.assertEqual(cal_carry.threshold, cal_hi.threshold)
        self.assertEqual(cal_carry.carried_from_fold_id, 1)

        # Mismatched config version must NOT carry forward prior threshold.
        other_cfg = make_r20_config("A1_r20_other")
        cal_mismatch = calibrate_joint_scores(
            fit_sc,
            small_cal_sc,
            self.fx_default.fit_bundle,
            small_cal_b,
            other_cfg,
            self.cfg,
            prior_valid_calibration=cal_hi,
            fold_id=2,
        )
        self.assertEqual(cal_mismatch.calibration_status, "insufficient_calibration_samples")
        self.assertFalse(math.isfinite(cal_mismatch.threshold))

    def test_paired_lead_time_clock_fallback_and_unknown_site_deadline(self) -> None:
        n = 6
        cidx = np.arange(n, dtype=np.int64)
        first_mask = np.array([True, True, True, True, False, False], dtype=bool)
        ev_ids = np.array([1, 2, 3, 4, 0, 0], dtype=np.int64)

        def _dec(alarm: list[bool], rel: list[float], abs_t: list[float], cid: str) -> CycleDecisionTable:
            return CycleDecisionTable(
                machine="CU109",
                route="A",
                config_id=cid,
                cycle_idx=cidx,
                scorable=np.ones(n, dtype=bool),
                alarm=np.array(alarm, dtype=bool),
                decision_status=np.where(alarm, "suspected_leak", "normal").astype(object),
                max_score=np.zeros(n),
                first_alarm_rel_t0_s=np.array(rel, dtype=np.float64),
                first_alarm_abs_time_s=np.array(abs_t, dtype=np.float64),
                first_alarm_branch=np.full(n, "b", dtype=object),
                first_alarm_timing_label=np.full(n, "causal_online_p4a", dtype=object),
                trigger_source=np.where(alarm, "native", "none").astype(object),
                fallback_used=np.zeros(n, dtype=bool),
                unscorable_reason=np.full(n, "", dtype=object),
                threshold=1.0,
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )

        # Event 1: both aligned (ref=12, cand=8 -> +4s); Event 2: unaligned fallback to abs_time (2010-2004=+6s).
        # Event 3: gained by cand only; Event 4: lost by cand (hit by ref only).
        ref_d = _dec([True, True, False, True, False, False], [12.0, 10.0, np.nan, 9.0, np.nan, np.nan], [1012.0, 2010.0, np.nan, 3009.0, np.nan, np.nan], "A1_r20")
        cand_d = _dec([True, True, True, False, False, False], [8.0, np.nan, 5.0, np.nan, np.nan, np.nan], [1008.0, 2004.0, 2505.0, np.nan, np.nan, np.nan], "B_test")

        paired = compare_paired_lead_time(cand_d, ref_d, first_mask, ev_ids)
        self.assertEqual(paired["paired_first_hit_n"], 2)
        self.assertAlmostEqual(paired["median_earlier_vs_ref_s"], 5.0, places=6)
        self.assertEqual(paired["gained_first_event_ids"], "3")
        self.assertEqual(paired["lost_first_event_ids"], "4")

        # Empty intersection skips speed comparison cleanly.
        cand_disjoint = _dec([False, False, True, False, False, False], [np.nan, np.nan, 5.0, np.nan, np.nan, np.nan], [np.nan, np.nan, 2505.0, np.nan, np.nan, np.nan], "B_dis")
        paired_empty = compare_paired_lead_time(cand_disjoint, ref_d, first_mask, ev_ids)
        self.assertEqual(paired_empty["paired_first_hit_n"], 0)
        self.assertFalse(math.isfinite(paired_empty["median_earlier_vs_ref_s"]))

        # Verify site deadline is explicitly unknown (NaN) in compute_phase4_metrics.
        df = pd.DataFrame({"cycle_idx": cidx})
        y = np.array([1, 1, 1, 1, 0, 0], dtype=np.int64)
        met = compute_phase4_metrics(
            df,
            y,
            cand_d,
            np.ones(n, dtype=bool),
            ev_ids,
            first_mask,
            np.array([1, 2, 3, 4, 0, 0], dtype=np.int64),
            self.cfg,
            ref_decisions=ref_d,
        )
        self.assertEqual(met["site_lead_status"], "unknown_site_deadline")
        self.assertFalse(math.isfinite(met["site_intervention_lead_s"]))

    def test_regime_stability_dual_budget_and_unassessable_guard(self) -> None:
        n = 500
        y = np.zeros(n, dtype=np.int64)
        first = np.zeros(n, dtype=bool)
        pre_m = np.arange(n) < 250
        post_m = ~pre_m

        def _make_dec(fp_indices: list[int], unsc_indices: list[int] | None = None) -> CycleDecisionTable:
            sc = np.ones(n, dtype=bool)
            if unsc_indices:
                sc[unsc_indices] = False
            al = np.zeros(n, dtype=bool)
            al[fp_indices] = True
            return CycleDecisionTable(
                machine="CU412",
                route="A",
                config_id="A0_r20",
                cycle_idx=np.arange(n, dtype=np.int64),
                scorable=sc,
                alarm=al,
                decision_status=np.where(al, "suspected_leak", np.where(sc, "normal", "insufficient_info")).astype(object),
                max_score=np.zeros(n),
                first_alarm_rel_t0_s=np.full(n, np.nan),
                first_alarm_abs_time_s=np.full(n, np.nan),
                first_alarm_branch=np.full(n, "none", dtype=object),
                first_alarm_timing_label=np.full(n, "none", dtype=object),
                trigger_source=np.full(n, "none", dtype=object),
                fallback_used=np.zeros(n, dtype=bool),
                unscorable_reason=np.full(n, "", dtype=object),
                threshold=1.0,
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )

        # Zero delta (12‰ -> 12‰) MUST still FAIL dual <= 5‰ gate!
        st_zero_fail = compute_regime_stability(
            y,
            _make_dec([0, 1, 2, 250, 251, 252]),
            pre_m,
            post_m,
            first,
            self.cfg,
            regime_name="shift",
            pre_label="pre",
            post_label="post",
        )
        self.assertAlmostEqual(st_zero_fail["delta_fp_per_1000"], 0.0, places=4)
        self.assertFalse(st_zero_fail["both_regimes_meet_budget"])

        # Both <= 5‰ (4‰ -> 4‰) PASSES dual budget gate.
        st_pass = compute_regime_stability(
            y,
            _make_dec([0, 250]),
            pre_m,
            post_m,
            first,
            self.cfg,
            regime_name="shift",
            pre_label="pre",
            post_label="post",
        )
        self.assertTrue(st_pass["both_regimes_meet_budget"])

        # Zero denominator in post regime -> unassessable.
        st_unass = compute_regime_stability(
            y,
            _make_dec([], unsc_indices=list(range(250, 500))),
            pre_m,
            post_m,
            first,
            self.cfg,
            regime_name="shift",
            pre_label="pre",
            post_label="post",
        )
        self.assertEqual(st_unass["stability_status"], "unassessable")
        self.assertFalse(math.isfinite(st_unass["delta_fp_per_1000"]))
        self.assertFalse(st_unass["both_regimes_meet_budget"])

    def test_outer_inner_folds_0_0_1_2_and_outer_label_mutation_invariance(self) -> None:
        starts_list: list[int] = []
        days_list: list[int] = []
        for d in range(31):
            for k in range(4):
                starts_list.append(d * 86400 + k * 21600)
                days_list.append(d)
        starts = np.asarray(starts_list, dtype=np.int64)
        days = np.asarray(days_list, dtype=np.int64)
        y = np.zeros(len(days), dtype=np.int64)
        y[days == 8] = np.array([1, 0, 0, 0])
        y[days == 15] = np.array([1, 0, 0, 0])

        _, _, _, _, folds_ideal = build_outer_and_inner_folds(
            starts, days, y, self.cfg, feedback_mode="ideal_historical_labels"
        )
        self.assertEqual([f["n_inner_weeks"] for f in folds_ideal], [0, 0, 1, 2])
        for f in folds_ideal:
            for inf in f["inner_folds"]:
                self.assertLessEqual(inf["eval_end_day"], f["cal_start_day"])

        _, _, _, _, folds_frozen = build_outer_and_inner_folds(
            starts, days, y, self.cfg, feedback_mode="frozen_initial"
        )
        self.assertEqual([f["n_inner_weeks"] for f in folds_frozen], [0, 0, 0, 0])

        _, _, _, _, folds_delay14 = build_outer_and_inner_folds(
            starts, days, y, self.cfg, feedback_mode="delayed_feedback", feedback_delay_days=14
        )
        self.assertEqual([f["n_inner_weeks"] for f in folds_delay14], [0, 0, 0, 1])

        # Outer-label mutation invariance: flipping y in outer Fold 3 (days 21..26) must not alter
        # Fold 3 fit_mask, cal_mask, or inner_folds in any feedback mode!
        y_mut = y.copy()
        y_mut[(days >= 21) & (days <= 26)] = 1
        for mode, delay in (("frozen_initial", 0), ("ideal_historical_labels", 0), ("delayed_feedback", 7)):
            _, _, _, _, f_orig = build_outer_and_inner_folds(starts, days, y, self.cfg, feedback_mode=mode, feedback_delay_days=delay)
            _, _, _, _, f_mut = build_outer_and_inner_folds(starts, days, y_mut, self.cfg, feedback_mode=mode, feedback_delay_days=delay)
            np.testing.assert_array_equal(f_orig[2]["fit_mask"], f_mut[2]["fit_mask"])
            np.testing.assert_array_equal(f_orig[2]["cal_mask"], f_mut[2]["cal_mask"])
            self.assertEqual(f_orig[2]["n_inner_weeks"], f_mut[2]["n_inner_weeks"])

    def test_a_r20_fallback_simulation_trigger_attribution_and_early_preservation(self) -> None:
        fx = self.fx_default
        ev_eval = fx.event_ids_full[fx.eval_mask]
        first_eval = fx.is_first_tire_full[fx.eval_mask]
        pseq_eval = fx.pos_seq_full[fx.eval_mask]
        eval_cids = fx.eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)

        # Event 1 first tire in eval: hide from native model so fallback_A_r20 must rescue it!
        ev1_local = int(np.flatnonzero((fx.y_eval == 1) & first_eval)[0])
        ev1_cid = int(eval_cids[ev1_local])
        norm_local = int(np.flatnonzero((fx.y_eval == 0) & fx.eval_bundle.cycles["anchor_valid"].to_numpy())[0])
        norm_cid = int(eval_cids[norm_local])

        dummy = _DummyMultiBranchModel(drop_cycle_ids={ev1_cid, norm_cid}, add_late_spike=False)
        c_spec = dummy.list_configs()[0]
        res = evaluate_config_on_split(
            dummy,
            c_spec,
            fx.fit_bundle,
            fx.cal_bundle,
            fx.eval_bundle,
            fx.y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            self.cfg,
            include_fallback=True,
            include_cutoffs=True,
        )
        nat_dec: CycleDecisionTable = res["variants"]["native"]["decisions"]
        fb_dec: CycleDecisionTable = res["variants"]["with_a_r20_fallback"]["decisions"]

        # Native cannot score ev1_local -> missed; fallback rescues ev1_local and attributes trigger cleanly.
        self.assertFalse(bool(nat_dec.scorable[ev1_local]))
        self.assertFalse(bool(nat_dec.alarm[ev1_local]))
        self.assertEqual(nat_dec.decision_status[ev1_local], "insufficient_info")

        self.assertTrue(bool(fb_dec.scorable[ev1_local]))
        self.assertTrue(bool(fb_dec.alarm[ev1_local]))
        self.assertEqual(fb_dec.trigger_source[ev1_local], "fallback_A_r20")
        self.assertGreaterEqual(int(res["variants"]["with_a_r20_fallback"]["metrics"]["fallback_first_hit"]), 1)

        # Broken-anchor cycle has no signal in native OR A_r20 -> stays insufficient_info.
        broken_local = int(np.flatnonzero(~fx.eval_bundle.cycles["anchor_valid"].to_numpy())[0])
        self.assertEqual(fb_dec.decision_status[broken_local], "insufficient_info")

        # Cumulative 10/20/30 s cutoffs are monotonic in detected positives and FP.
        cuts = {int(r["cutoff_s"]): r for r in res["variants"]["with_a_r20_fallback"]["cutoffs"]}
        self.assertLessEqual(cuts[10]["detected"], cuts[20]["detected"])
        self.assertLessEqual(cuts[20]["detected"], cuts[30]["detected"])
        self.assertLessEqual(cuts[10]["fp"], cuts[20]["fp"])
        self.assertLessEqual(cuts[20]["fp"], cuts[30]["fp"])

        # Early-alarm timestamp preservation when a late branch fires strongly at tau=25.
        dummy_late = _DummyMultiBranchModel(drop_cycle_ids=set(), add_late_spike=True)
        cl_spec = dummy_late.list_configs()[0]
        fit_r = dummy_late.fit(fx.fit_bundle, cl_spec)
        f_sc = dummy_late.score(fx.fit_bundle, fit_r)
        c_sc = dummy_late.score(fx.cal_bundle, fit_r)
        e_sc = dummy_late.score(fx.eval_bundle, fit_r)
        cal_s = calibrate_joint_scores(f_sc, c_sc, fx.fit_bundle, fx.cal_bundle, cl_spec, self.cfg)
        dec_late = aggregate_cycle_decisions(e_sc, fx.eval_bundle, cal_s)
        self.assertTrue(bool(dec_late.alarm[ev1_local]))
        # Event 1 started rising at tau=8 -> first alarm MUST remain <= 20 s, never overwritten by tau=25!
        self.assertLessEqual(float(dec_late.first_alarm_rel_t0_s[ev1_local]), 20.0)
        self.assertEqual(dec_late.first_alarm_branch[ev1_local], "p4a_main")

    def test_inner_selection_default_fallback_and_lexicographic_ranking(self) -> None:
        c_def = RouteConfigSpec("B", "B_def", "temp_pair", True, 2)
        c_good = RouteConfigSpec("B", "B_good", "temp_pair_p", False, 3)
        c_high_fp = RouteConfigSpec("B", "B_high_fp", "temp_pair_v", False, 3)
        c_low_cov = RouteConfigSpec("B", "B_low_cov", "temp_pair_v", False, 3)
        cfgs = [c_def, c_good, c_high_fp, c_low_cov]

        # Fewer than 2 inner weeks -> stays on default.
        cid_0, _ = select_candidate_from_inner_folds([], cfgs, self.cfg, default_config_id="B_def", n_inner_weeks=1)
        self.assertEqual(cid_0, "B_def")

        # 2 inner weeks with positive events: B_good wins; B_high_fp (>5‰) and B_low_cov (<A1 cov) rejected.
        rows = [
            # Week 1
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0},
            {"config_id": "B_def", "route": "B", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0},
            {"config_id": "B_good", "route": "B", "first_hit": 2, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 2.0},
            {"config_id": "B_high_fp", "route": "B", "first_hit": 2, "first_tires": 2, "fp": 5, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 3.0},
            {"config_id": "B_low_cov", "route": "B", "first_hit": 2, "first_tires": 2, "fp": 0, "scorable": 450, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 3.0},
            # Week 2
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0},
            {"config_id": "B_def", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0},
            {"config_id": "B_good", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 0, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 1.0},
            {"config_id": "B_high_fp", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 4, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 3.0},
            {"config_id": "B_low_cov", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 0, "scorable": 450, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 3.0},
        ]
        cid_sel, _ = select_candidate_from_inner_folds(rows, cfgs, self.cfg, default_config_id="B_def", n_inner_weeks=2)
        self.assertEqual(cid_sel, "B_good")

    def test_verify_a0_baselines_exact_match_and_pool_median(self) -> None:
        # Verify exact pooled median over raw hit first-tire timestamps (NOT median of medians).
        mc_rows = [
            {
                "route": "A",
                "config_id": "A0_r20",
                "cal_n_scorable": 300,
                "rank_resolution_sufficient": True,
                "first_hit": 8,
                "first_tires": 8,
                "events_hit": 8,
                "events": 8,
                "detected": 8,
                "positive": 8,
                "pos_scorable": 8,
                "fp": 6,
                "scorable": 2914,
                "normal": 2915,
                "unscorable": 1,
                "meets_fp_budget": True,
                "eval_o_total": 0,
                "eval_o_scorable": 0,
                "eval_o_hit": 0,
                "_first_hit_rel_t0_vals": [5.0, 6.0, 6.0, 6.0, 7.0, 7.0, 8.0, 9.0],
            },
            {
                "route": "A",
                "config_id": "A0_r20",
                "cal_n_scorable": 290,
                "rank_resolution_sufficient": True,
                "first_hit": 5,
                "first_tires": 6,
                "events_hit": 6,
                "events": 6,
                "detected": 6,
                "positive": 9,
                "pos_scorable": 9,
                "fp": 2,
                "scorable": 2787,
                "normal": 2789,
                "unscorable": 2,
                "meets_fp_budget": True,
                "eval_o_total": 0,
                "eval_o_scorable": 0,
                "eval_o_hit": 0,
                "_first_hit_rel_t0_vals": [10.0, 11.0, 12.0, 13.0, 14.0],
            },
            {
                "route": "A",
                "config_id": "A0_r20",
                "cal_n_scorable": 280,
                "rank_resolution_sufficient": True,
                "first_hit": 6,
                "first_tires": 6,
                "events_hit": 6,
                "events": 6,
                "detected": 6,
                "positive": 6,
                "pos_scorable": 6,
                "fp": 4,
                "scorable": 1941,
                "normal": 2125,
                "unscorable": 184,
                "meets_fp_budget": True,
                "eval_o_total": 0,
                "eval_o_scorable": 0,
                "eval_o_hit": 0,
                "_first_hit_rel_t0_vals": [10.0, 10.0, 11.0, 12.0, 13.0, 15.0],
            },
        ]
        pooled = pool_phase4_metrics(mc_rows, self.cfg)
        self.assertEqual(pooled["first_hit"], 19)
        self.assertEqual(pooled["first_tires"], 20)
        self.assertEqual(pooled["fp"], 12)
        self.assertEqual(pooled["scorable"], 7642)
        self.assertAlmostEqual(pooled["median_first_hit_rel_t0_s"], 10.0, places=6)

        vdf = verify_a0_baselines(
            {
                "CU109": {**mc_rows[0], "threshold": 3.7},
                "CU119": {**mc_rows[1], "threshold": 6.7},
                "CU308": {**mc_rows[2], "threshold": 1.35},
            },
            pooled,
            {
                "CU109": {"detected": 8, "positive": 8, "fp": 266, "scorable": 2914},
                "CU119": {"detected": 2, "positive": 9, "fp": 2, "scorable": 2787},
                "CU308": {"detected": 6, "positive": 6, "fp": 0, "scorable": 2086},
            },
            {
                "pre_fp": 27,
                "pre_scorable": 2103,
                "pre_fp_per_1000": 12.8388,
                "post_fp": 137,
                "post_scorable": 368,
                "post_fp_per_1000": 372.2826,
                "delta_fp_per_1000": 359.4438,
                "post_first_hit": 1,
                "post_first_tires": 1,
                "threshold": 0.95,
            },
            {
                "cluster_n_tires": 4,
                "first_tire_alarm": False,
                "last_tire_alarm": True,
                "counted_as_first_hit": False,
            },
            self.cfg,
        )
        self.assertTrue((vdf["status"] == "EXACT_MATCH").all(), vdf.to_string())

    def test_lazy_route_loader_handles_missing_and_loaded_routes(self) -> None:
        loaded_a, status_a = load_route_models(["A"], self.cfg, strict=True)
        self.assertIn("A", loaded_a)
        self.assertEqual(status_a["A"], "loaded")

        loaded_all, status_all = load_route_models(["A", "B", "C", "D"], self.cfg, strict=False)
        self.assertIn("A", loaded_all)
        for r in ("A", "B", "C", "D"):
            self.assertIn(r, status_all)

    def test_short_minimal_fixture_no_out_of_bounds(self) -> None:
        # Minimum allowed sizes (n_eval=15) must not index out of bounds and disables 4-tire cluster cleanly.
        fx15 = make_minimal_joint_fixture(
            machine="CU109",
            n_fit=12,
            n_cal=5,
            n_eval=15,
            include_cluster_event=True,
            sparse_temp=True,
            valve_active=False,
            seed=11,
            cfg=self.cfg,
        )
        self.assertEqual(fx15.eval_bundle.n_cycles, 15)
        self.assertEqual(fx15.cluster_event_id, 0)
        self.assertEqual(int(np.sum(fx15.y_eval == 1)), 1)
        model = RouteABaselineModel()
        c_r20 = make_r20_config("A0_r20")
        fit_r = model.fit(fx15.fit_bundle, c_r20)
        sc = model.score(fx15.eval_bundle, fit_r)
        validate_per_time_scores(sc, fx15.eval_bundle, c_r20)

        # Boundary check: n_eval=27 disables cluster (24+3 == 27), n_eval=28 enables 4-tire cluster.
        fx27 = make_minimal_joint_fixture(n_fit=12, n_cal=5, n_eval=27, include_cluster_event=True, seed=12, cfg=self.cfg)
        self.assertEqual(fx27.cluster_event_id, 0)
        self.assertEqual(int(np.sum(fx27.y_eval == 1)), 1)

        fx28 = make_minimal_joint_fixture(n_fit=12, n_cal=5, n_eval=28, include_cluster_event=True, seed=13, cfg=self.cfg)
        self.assertGreater(fx28.cluster_event_id, 0)
        self.assertEqual(int(np.sum(fx28.y_eval == 1)), 5)

    def test_delayed_feedback_inner_visibility_and_inner_cross_boundary_events(self) -> None:
        starts_list: list[int] = []
        days_list: list[int] = []
        for d in range(31):
            for k in range(4):
                starts_list.append(d * 86400 + k * 21600)
                days_list.append(d)
        starts = np.asarray(starts_list, dtype=np.int64)
        days = np.asarray(days_list, dtype=np.int64)
        y = np.zeros(len(days), dtype=np.int64)

        # Leak on day 2 (visible by inner week 2 decision day 13 even with 7-day delay: 2 < 6).
        i_day2 = int(np.flatnonzero(days == 2)[1])
        y[i_day2] = 1
        # Leak on day 8 (NOT yet visible on inner week 2 decision day 13 under 7-day delay: 8 >= 6).
        i_day8 = int(np.flatnonzero(days == 8)[1])
        y[i_day8] = 1
        # Cross-boundary 2-tire event spanning inner week 1 -> inner week 2 (day 12 23:00 -> day 13 01:00, gap=2h < 6h).
        i1 = int(np.flatnonzero(days == 12)[-1])
        i2 = int(np.flatnonzero(days == 13)[0])
        starts[i1] = 12 * 86400 + 23 * 3600
        starts[i2] = 13 * 86400 + 1 * 3600
        y[i1] = 1
        y[i2] = 1
        # Leak on day 21 (NOT visible at Outer Fold 4 decision day 27 under 7-day delay: 21 >= 20).
        i_day21 = int(np.flatnonzero(days == 21)[1])
        y[i_day21] = 1

        # 1. Ideal historical labels on Outer Fold 4: cross-boundary event (i1, i2) stays intact in inner week 1.
        _, _, _, _, f_ideal = build_outer_and_inner_folds(
            starts, days, y, self.cfg, feedback_mode="ideal_historical_labels"
        )
        in_ideal = f_ideal[3]["inner_folds"]
        self.assertEqual(len(in_ideal), 2)
        self.assertTrue(bool(in_ideal[0]["eval_mask"][i1]))
        self.assertTrue(bool(in_ideal[0]["eval_mask"][i2]))
        self.assertFalse(bool(in_ideal[1]["eval_mask"][i1]))
        self.assertFalse(bool(in_ideal[1]["eval_mask"][i2]))
        self.assertFalse(bool(in_ideal[1]["cal_mask"][i1]))
        self.assertFalse(bool(in_ideal[1]["cal_mask"][i2]))

        # 2. Delayed feedback (7d) on Outer Fold 4 (ev_start=27, outer vis_cutoff=20):
        #    Inner week 2 (cur_start=13) has historical visibility day = 13 - 7 = 6.
        _, _, _, _, f_del = build_outer_and_inner_folds(
            starts, days, y, self.cfg, feedback_mode="delayed_feedback", feedback_delay_days=7
        )
        in_del = f_del[3]["inner_folds"]
        self.assertEqual(len(in_del), 2)
        self.assertEqual(in_del[1]["label_visible_before_day"], 6)
        self.assertFalse(bool(in_del[1]["fit_mask"][i_day2]))  # day 2 < 6 -> visible, filtered out
        self.assertTrue(bool(in_del[1]["fit_mask"][i_day8]))   # day 8 >= 6 -> invisible on day 13, NOT filtered!
        self.assertTrue(bool(in_del[0]["eval_mask"][i1]))
        self.assertTrue(bool(in_del[0]["eval_mask"][i2]))
        self.assertFalse(bool(in_del[1]["eval_mask"][i2]))

        # 3. Mutating ALL labels invisible at Outer Fold 4 decision time (days >= 20) must NOT change
        #    Outer Fold 4 fit/cal or ANY inner fold fit/cal/eval masks!
        y_mut = y.copy()
        y_mut[days >= 20] = 1 - y_mut[days >= 20]
        _, _, _, _, f_del_mut = build_outer_and_inner_folds(
            starts, days, y_mut, self.cfg, feedback_mode="delayed_feedback", feedback_delay_days=7
        )
        np.testing.assert_array_equal(f_del[3]["fit_mask"], f_del_mut[3]["fit_mask"])
        np.testing.assert_array_equal(f_del[3]["cal_mask"], f_del_mut[3]["cal_mask"])
        self.assertEqual(len(f_del[3]["inner_folds"]), len(f_del_mut[3]["inner_folds"]))
        for a, b in zip(f_del[3]["inner_folds"], f_del_mut[3]["inner_folds"], strict=True):
            np.testing.assert_array_equal(a["fit_mask"], b["fit_mask"])
            np.testing.assert_array_equal(a["cal_mask"], b["cal_mask"])
            np.testing.assert_array_equal(a["eval_mask"], b["eval_mask"])

    def test_run_joint_selection_study_halts_on_a0_mismatch(self) -> None:
        fake_baseline = {
            "manifest": {"a0_verification_all_exact": False},
            "verification": pd.DataFrame([{"check": "A0_r20", "machine": "CU109", "status": "DEVIATION"}]),
        }
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with (
                mock.patch(
                    "capsule_leak_pred.evaluation.joint_selection._load_authorized_telemetries",
                    return_value=({}, ["CU109", "CU119", "CU308"], ["CU412"]),
                ),
                mock.patch(
                    "capsule_leak_pred.evaluation.joint_selection.run_joint_baseline_check",
                    return_value=fake_baseline,
                ),
                mock.patch(
                    "capsule_leak_pred.evaluation.joint_selection.load_route_models",
                    side_effect=AssertionError("load_route_models must not run when A0 verification fails"),
                ),
            ):
                res = run_joint_selection_study(ROOT, self.cfg, output_dir=out_dir)
            self.assertTrue(res["halted_before_ranking"])
            self.assertEqual(res["manifest"]["mode"], "halted_a0_mismatch")
            self.assertFalse(res["manifest"]["a0_verification_all_exact"])
            self.assertTrue(res["outer_folds"].empty)
            self.assertTrue(res["outer_pooled"].empty)
            self.assertTrue(res["selection_log"].empty)
            self.assertTrue((out_dir / "run_manifest.json").exists())

    def test_internal_fallback_flag_not_counted_as_external_a_r20_fallback(self) -> None:
        fx = self.fx_default
        ev_b = fx.eval_bundle
        ev_eval = fx.event_ids_full[fx.eval_mask]
        first_eval = fx.is_first_tire_full[fx.eval_mask]
        pseq_eval = fx.pos_seq_full[fx.eval_mask]
        ev1_local = int(np.flatnonzero((fx.y_eval == 1) & first_eval)[0])

        # Native Route C-like score frame with model-internal fallback_used=True on branch="gmr_p4a".
        mat = ev_b.curves.temp_rise[:, :21].copy()
        obs = ev_b.curves.temp_obs_mask[:, :21].copy()
        internal_fb = np.ones(ev_b.n_cycles, dtype=bool)
        scores_native = build_per_time_score_frame(
            ev_b,
            "C_proc_k1_gmr",
            "gmr_p4a",
            mat,
            obs,
            offsets_s=ev_b.curves.p4a_offsets_s[:21],
            fallback_used=internal_fb,
        )
        cal_state = JointCalibrationState(
            machine=ev_b.machine,
            route="C",
            config_id="C_proc_k1_gmr",
            version_key="test|C|C_proc_k1_gmr",
            scale_mode="identity",
            branch_scales={"gmr_p4a": BranchScaleParams("gmr_p4a", True, 0.0, 1.0, 40, "identity")},
            threshold=2.0,
            alpha=0.005,
            cal_n_scorable=205,
            cal_rank=205,
            rank_resolution_sufficient=True,
            calibration_status="calibrated",
            fold_id=0,
        )
        dec = aggregate_cycle_decisions(scores_native, ev_b, cal_state)
        self.assertTrue(bool(dec.alarm[ev1_local]))
        self.assertEqual(dec.trigger_source[ev1_local], "native")
        self.assertFalse(bool(np.any(dec.fallback_used)))

        met = compute_phase4_metrics(
            ev_b.cycles,
            fx.y_eval,
            dec,
            np.ones(ev_b.n_cycles, dtype=bool),
            ev_eval,
            first_eval,
            pseq_eval,
            self.cfg,
            calibration=cal_state,
        )
        self.assertEqual(met["fallback_alarm_n"], 0)
        self.assertEqual(met["fallback_fp"], 0)
        self.assertEqual(met["fallback_first_hit"], 0)
        self.assertEqual(met["fallback_scorable_norm"], 0)
        self.assertGreaterEqual(met["native_first_hit"], 1)

        # Positive control: explicit external branch == "fallback_A_r20" IS counted as external fallback.
        scores_ext = build_per_time_score_frame(
            ev_b,
            "C_proc_k1_gmr",
            "fallback_A_r20",
            mat,
            obs,
            offsets_s=ev_b.curves.p4a_offsets_s[:21],
            fallback_used=True,
        )
        cal_ext = JointCalibrationState(
            machine=ev_b.machine,
            route="C",
            config_id="C_proc_k1_gmr",
            version_key="test|C|C_proc_k1_gmr|fb=1",
            scale_mode="identity",
            branch_scales={"fallback_A_r20": BranchScaleParams("fallback_A_r20", True, 0.0, 1.0, 40, "identity")},
            threshold=2.0,
            alpha=0.005,
            cal_n_scorable=205,
            cal_rank=205,
            rank_resolution_sufficient=True,
            calibration_status="calibrated",
            fold_id=0,
        )
        dec_ext = aggregate_cycle_decisions(scores_ext, ev_b, cal_ext)
        self.assertTrue(bool(dec_ext.alarm[ev1_local]))
        self.assertEqual(dec_ext.trigger_source[ev1_local], "fallback_A_r20")
        self.assertTrue(bool(dec_ext.fallback_used[ev1_local]))
        met_ext = compute_phase4_metrics(
            ev_b.cycles,
            fx.y_eval,
            dec_ext,
            np.ones(ev_b.n_cycles, dtype=bool),
            ev_eval,
            first_eval,
            pseq_eval,
            self.cfg,
            calibration=cal_ext,
        )
        self.assertGreaterEqual(met_ext["fallback_first_hit"], 1)
        self.assertGreater(met_ext["fallback_scorable_norm"], 0)
        self.assertEqual(met_ext["native_alarm_n"], 0)

    def test_a_r30_excluded_from_inner_per_route_and_cross_route_selection(self) -> None:
        c_r20 = make_r20_config("A_r20", is_default_start=True)
        c_r30 = make_r30_config("A_r30")
        c_b = RouteConfigSpec("B", "B_pair_base", "pair_only", True, 2)
        self.assertIn("A_r30", NON_SELECTABLE_CONTROL_CONFIG_IDS)
        self.assertTrue(bool(c_r30.params.get("control_only")))
        # RouteABaselineModel still exposes A_r30 for outer/baseline late-window control reporting.
        self.assertIn("A_r30", [c.config_id for c in RouteABaselineModel(include_r30=True).list_configs()])

        # Mimic CU308 ideal-feedback inner weeks where A_r30 has 0 FP and higher scorable than A_r20.
        rows = [
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 2, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
            {"config_id": "A_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 2, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
            {"config_id": "A_r30", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 0, "scorable": 520, "rank_resolution_sufficient": True, "paired_deltas_s": [5.0]},
            {"config_id": "B_pair_base", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 2, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
            {"config_id": "A_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
            {"config_id": "A_r30", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 0, "scorable": 520, "rank_resolution_sufficient": True, "paired_deltas_s": [5.0]},
            {"config_id": "B_pair_base", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_deltas_s": [0.0]},
        ]
        sel_a, _ = select_candidate_from_inner_folds(rows, [c_r20, c_r30], self.cfg, default_config_id="A_r20", n_inner_weeks=2)
        self.assertEqual(sel_a, "A_r20")
        sel_cross, _ = select_candidate_from_inner_folds(rows, [c_r20, c_r30, c_b], self.cfg, default_config_id="A_r20", n_inner_weeks=2)
        self.assertEqual(sel_cross, "A_r20")

        # End-to-end replay guard: A_r30 remains in outer outputs, but is excluded from selection_log and CU412 shortlist.
        fx412 = make_minimal_joint_fixture(
            machine="CU412", n_fit=24, n_cal=20, n_eval=20, include_cluster_event=False, cfg=self.cfg
        )
        fake_baseline = {"manifest": {"a0_verification_all_exact": True}}
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with (
                mock.patch(
                    "capsule_leak_pred.evaluation.joint_selection._load_authorized_telemetries",
                    return_value=({"CU109": self.fx_default.telemetry, "CU412": fx412.telemetry}, ["CU109"], ["CU412"]),
                ),
                mock.patch(
                    "capsule_leak_pred.evaluation.joint_selection.run_joint_baseline_check",
                    return_value=fake_baseline,
                ),
            ):
                res = run_joint_selection_study(
                    ROOT,
                    self.cfg,
                    routes=("A",),
                    feedback_modes=("frozen_initial",),
                    output_dir=out_dir,
                )
            self.assertIn("A_r30", set(res["outer_folds"]["config_id"].astype(str)))
            self.assertIn("A_r30", set(res["outer_pooled"]["config_id"].astype(str)))
            self.assertNotIn("A_r30", set(res["selection_log"]["selected_config_id"].astype(str)))
            self.assertIn("A_r20", set(res["cu412_shift"]["config_id"].astype(str)))
            self.assertNotIn("A_r30", set(res["cu412_shift"]["config_id"].astype(str)))

    def test_inner_selection_pooled_raw_paired_median_and_empty_paired_skip(self) -> None:
        c_skew = RouteConfigSpec("B", "B_skew", "pair_only", True, 3)
        c_steady = RouteConfigSpec("B", "B_steady", "pair_only", False, 3)
        # B_skew: week 1 has [1, 1, 1] (med=1), week 2 has [10] (med=10) -> median-of-medians=5.5, raw median=1.0!
        # B_steady: week 1 has [2, 2, 2] (med=2), week 2 has [2] (med=2) -> raw median=2.0 -> B_steady MUST win!
        rows_raw = [
            {"config_id": "A1_r20", "route": "A", "first_hit": 3, "first_tires": 3, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0, "paired_deltas_s": [0.0, 0.0, 0.0]},
            {"config_id": "B_skew", "route": "B", "first_hit": 3, "first_tires": 3, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 1.0, "paired_deltas_s": [1.0, 1.0, 1.0]},
            {"config_id": "B_steady", "route": "B", "first_hit": 3, "first_tires": 3, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 2.0, "paired_deltas_s": [2.0, 2.0, 2.0]},
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 0.0, "paired_deltas_s": [0.0]},
            {"config_id": "B_skew", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 10.0, "paired_deltas_s": [10.0]},
            {"config_id": "B_steady", "route": "B", "first_hit": 1, "first_tires": 1, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "median_earlier_vs_ref_s": 2.0, "paired_deltas_s": [2.0]},
        ]
        sel_raw, _ = select_candidate_from_inner_folds(rows_raw, [c_skew, c_steady], self.cfg, default_config_id="B_skew", n_inner_weeks=2)
        self.assertEqual(sel_raw, "B_steady")

        # Empty paired intersection must be skipped (never imputed as 0.0 to beat a slower simpler model).
        c_slow_simple = RouteConfigSpec("B", "B_slow_simple", "pair_only", True, 2)
        c_unpaired_complex = RouteConfigSpec("B", "B_unpaired_complex", "pair_plus_pressure", False, 4)
        rows_empty = [
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 1, "paired_deltas_s": [0.0]},
            {"config_id": "B_slow_simple", "route": "B", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 1, "paired_deltas_s": [-3.0]},
            {"config_id": "B_unpaired_complex", "route": "B", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 0, "paired_deltas_s": []},
            {"config_id": "A1_r20", "route": "A", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 1, "paired_deltas_s": [0.0]},
            {"config_id": "B_slow_simple", "route": "B", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 1, "paired_deltas_s": [-2.0]},
            {"config_id": "B_unpaired_complex", "route": "B", "first_hit": 1, "first_tires": 2, "fp": 1, "scorable": 500, "rank_resolution_sufficient": True, "paired_first_hit_n": 0, "paired_deltas_s": []},
        ]
        sel_skip, _ = select_candidate_from_inner_folds(
            rows_empty,
            [c_slow_simple, c_unpaired_complex],
            self.cfg,
            default_config_id="B_slow_simple",
            n_inner_weeks=2,
        )
        self.assertEqual(sel_skip, "B_slow_simple")


if __name__ == "__main__":
    unittest.main()
