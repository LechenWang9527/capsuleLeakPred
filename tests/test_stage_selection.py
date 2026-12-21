"""Unit and regression tests for A-E stage feature selection, causality, calibration, and coverage."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capsule_leak_pred.evaluation.stage_selection import (
    assign_leak_events,
    build_rolling_fold_assignments,
    compute_eval_metrics,
    compute_identical_cutoff_ablation,
    select_variant_from_prior_folds,
)
from capsule_leak_pred.features.stage_selection import (
    ExtractedStageData,
    MachineTelemetry,
    assert_scope_allowed,
    extract_cycle_causal_features,
    extract_machine_features,
    fit_stage_reference,
    load_stage_config,
)
from capsule_leak_pred.models.stage_selection import (
    calibrate_order_stat_threshold,
    fit_and_calibrate_variant,
    prune_redundant_features_fit_only,
    score_variant_cycles,
    solve_cone_mahalanobis,
)


def _make_synthetic_telemetry(
    machine: str = "CU109",
    n_cycles: int = 30,
    *,
    valve_active: bool = True,
    p_high: float = 16.0,
    t_base: float = 35.0,
    restart_at: int | None = None,
    leak_cycles: dict[int, dict[str, float]] | None = None,
    missing_anchor_cycles: set[int] | None = None,
    hold_temp_cycles: set[int] | None = None,
    bump_tau: int = 22,
    p4b_warm_c: float = 0.0,
    seed: int = 7,
) -> MachineTelemetry:
    """Build realistic multi-stage 1-second synthetic telemetry for causality and gating tests."""
    rng = np.random.default_rng(seed)
    leak_cycles = leak_cycles or {}
    missing_anchor_cycles = missing_anchor_cycles or set()
    hold_temp_cycles = hold_temp_cycles or set()

    cycle_span = 900
    starts_list: list[int] = []
    cur = 600
    for c in range(n_cycles):
        if restart_at is not None and c == restart_at:
            cur += 2500
        starts_list.append(cur)
        cur += cycle_span
    total_len = cur + 200

    pressure = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, t_base, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)
    y = np.zeros(n_cycles, dtype=np.int64)

    for c, s in enumerate(starts_list):
        if c in missing_anchor_cycles:
            pressure[s : s + 700] = 2.0
            continue

        # P1 pressurization: s..s+30 up to p_high.
        pressure[s : s + 30] = np.linspace(0.5, p_high, 30)
        # P2A + P2B high pressure steady: s+30..s+320.
        pressure[s + 30 : s + 320] = p_high + rng.normal(0.0, 0.05, 290)
        # P3A ramp-down: s+320..s+360 down to 11 bar.
        pressure[s + 320 : s + 360] = np.linspace(p_high, 11.0, 40)
        # P3B mid-pressure hold: s+360..s+600 at 11 bar.
        pressure[s + 360 : s + 600] = 11.0 + rng.normal(0.0, 0.05, 240)
        # Exhaust drop at mark = s + 600: drops from 11 bar to 0.1 bar over 15 s.
        mark = s + 600
        pressure[mark : mark + 15] = np.linspace(5.0, 0.1, 15)
        pressure[mark + 15 : mark + 40] = 0.1
        # Unload bump at bump_tau: pressure rebound + optional valve lift.
        if bump_tau <= 30:
            pressure[mark + bump_tau : mark + bump_tau + 4] = 0.8
            if valve_active:
                valve[mark + bump_tau : mark + bump_tau + 5] = 12.0

        # Normal temperature trajectory.
        if c in hold_temp_cycles:
            temp[s - 30 : mark + 40] = t_base
        else:
            temp[s - 30 : s + 30] = t_base + rng.normal(0.0, 0.1, 60)
            # P2A cooling from initial thermal peak.
            temp[s + 30 : s + 115] = t_base + np.linspace(3.0, 0.0, 85) + rng.normal(0.0, 0.08, 85)
            # P2B, P3A, P3B gentle drift.
            temp[s + 115 : mark] = t_base + rng.normal(0.0, 0.1, mark - (s + 115))
            # Mild normal late warming after bump_tau.
            temp[mark : mark + 35] = t_base + rng.normal(0.0, 0.1, 35)
            if p4b_warm_c > 0.0 and bump_tau <= 30:
                temp[mark + bump_tau + 2 : mark + 35] += p4b_warm_c

        if c in leak_cycles:
            spec = leak_cycles[c]
            y[c] = int(spec.get("y", 1))
            if "p2b_boost" in spec:
                temp[s + 120 : s + 310] += float(spec["p2b_boost"])
            if "p4a_rise" in spec:
                onset = int(spec.get("p4a_onset", 5))
                end_r = int(spec.get("p4a_end", 31))
                temp[mark + onset : mark + end_r] += float(spec["p4a_rise"])
            if "local_peak_rise" in spec:
                # Flat peak at tau=10..15, then drops by 0.6 C at tau=17.
                pk = float(spec["local_peak_rise"])
                temp[mark + 10 : mark + 17] = t_base + pk
                temp[mark + 17 : mark + 31] = t_base + pk - 0.6

    starts = np.array(starts_list, dtype=np.int64)
    days = (starts // 86400).astype(np.int64)
    # Spread cycles across days 0..20 when n_cycles is larger if needed; keep monotonic.
    dates = np.array([f"2026-11-{int(d) + 1:02d}" for d in days], dtype=object)
    eps = 1e-6
    fresh = np.zeros(total_len, dtype=bool)
    fresh[0] = True
    fresh[1:] = np.abs(temp[1:] - temp[:-1]) > eps

    return MachineTelemetry(
        machine=machine,
        starts=starts,
        cycle_idx=np.arange(n_cycles, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh,
        valve=valve,
        valve_source="synthetic_active" if valve_active else "synthetic_zero",
        temp_source_type="held_1hz_export",
        epoch_sec=0.0,
    )


class TestStageSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_stage_config(ROOT / "configs" / "stage_selection.yaml")

    def test_scope_guard_blocks_cu410_and_g02(self) -> None:
        assert_scope_allowed(["CU109", "CU119", "CU308", "CU412"], self.cfg)
        for bad in ("CU410", "cu410", "CUG02", "G02"):
            with self.assertRaises(ValueError):
                assert_scope_allowed([bad], self.cfg)

    def test_strict_causality_actual_feature_pipeline_prefix_invariance(self) -> None:
        tel = _make_synthetic_telemetry(
            n_cycles=25,
            leak_cycles={22: {"p2b_boost": 4.0, "p4a_rise": 8.0, "p4a_onset": 7, "p4a_end": 31}},
            bump_tau=24,
        )
        fit_mask = np.arange(25) < 20
        fit_ref = fit_stage_reference(tel, fit_mask, self.cfg)

        target_pos = 22
        full_rec, full_tr = extract_cycle_causal_features(tel, target_pos, fit_ref, self.cfg, t_cutoff=None)
        mark = int(full_rec["anchor_sec"])

        # Corrupt ALL data strictly after t_cut and check exact prefix invariance at each decision checkpoint.
        checkpoints = [
            (int(full_rec["t_p2a_end_s"]), ["p2a_temp_dev_med_c", "p2a_rebound_from_min_c"], ["p4a_r10_max_c", "p4a_r20_max_c"]),
            (int(full_rec["t_p2b_end_s"]), ["p2b_temp_resid_med_c", "p2b_persist_high_s"], ["p4a_r10_max_c"]),
            (mark, ["anchor_sec", "p3b_pre_temp_at_t0_c", "p3b_pre_slope_at_t0_c"], ["p4a_r20_mean_c", "p4a_press_resid_dev_bar"]),
            (mark + 10, ["p4a_r10_max_c"], ["p4a_r20_mean_c", "p4a_press_resid_dev_bar", "p4a_r30_mean_c"]),
            (mark + 20, ["p4a_r10_max_c", "p4a_r20_max_c", "p4a_r20_mean_c", "p4a_r20_traj_dev_max_c", "p4a_pprog_dev_max_20_c", "p4a_press_resid_dev_bar"], ["p4a_r30_mean_c"]),
            (mark + 30, ["p4a_r20_max_c", "p4a_r30_max_c", "p4a_r30_mean_c", "p4a_r30_gated_traj_dev_max_c", "p4a_pprog_dev_max_gated_c"], []),
        ]

        for t_cut, must_match, must_be_nan in checkpoints:
            corrupted = MachineTelemetry(
                machine=tel.machine,
                starts=tel.starts,
                cycle_idx=tel.cycle_idx,
                y=tel.y,
                days=tel.days,
                dates=tel.dates,
                pressure=tel.pressure.copy(),
                temp=tel.temp.copy(),
                temp_is_fresh=tel.temp_is_fresh.copy(),
                valve=tel.valve.copy() if tel.valve is not None else None,
                valve_source=tel.valve_source,
                temp_source_type=tel.temp_source_type,
                epoch_sec=tel.epoch_sec,
            )
            corrupted.pressure[t_cut + 1 :] = 999.0
            corrupted.temp[t_cut + 1 :] = 195.0
            if corrupted.valve is not None:
                corrupted.valve[t_cut + 1 :] = 100.0

            cut_rec, cut_tr = extract_cycle_causal_features(corrupted, target_pos, fit_ref, self.cfg, t_cutoff=t_cut)
            for fname in must_match:
                v_full = float(full_rec[fname])
                v_cut = float(cut_rec[fname])
                self.assertTrue(math.isfinite(v_full), f"{fname} should be finite in full run")
                self.assertAlmostEqual(v_full, v_cut, places=12, msg=f"Causality violation in {fname} at t_cut={t_cut}")
            for fname in must_be_nan:
                self.assertFalse(math.isfinite(float(cut_rec[fname])), f"{fname} leaked future before cutoff t_cut={t_cut}")
            if t_cut >= mark:
                upto = min(31, t_cut - mark + 1)
                np.testing.assert_allclose(full_tr["temp_rise"][:upto], cut_tr["temp_rise"][:upto], equal_nan=True)
                np.testing.assert_allclose(full_tr["pprog_dev"][:upto], cut_tr["pprog_dev"][:upto], equal_nan=True)

        # Verify P3A ramp-down feature is extracted causally on a two-stage pressure ramp cycle.
        self.assertTrue(math.isfinite(float(full_rec["p3a_temp_dev_at_p_c"])))
        self.assertTrue(math.isfinite(float(full_rec["p3a_press_drop_rate_bar_per_s"])))

        # Verify causal first-alarm timestamp stays exact (tau=7) when future after mark+10 is corrupted.
        ext_full = extract_machine_features(tel, fit_ref, self.cfg)
        v_r20 = next(v for v in self.cfg["variants"] if v["name"] == "A_r20")
        # Override threshold directly to test causal trigger second cleanly.
        det_r20 = fit_and_calibrate_variant(ext_full, fit_mask, fit_mask, v_r20, self.cfg)
        sc_full = score_variant_cycles(ext_full, det_r20, self.cfg, threshold_override=3.0)
        self.assertTrue(sc_full.alarm[target_pos])
        self.assertEqual(sc_full.first_alarm_rel_t0_s[target_pos], 7.0)

    def test_honest_delayed_and_retrospective_labels(self) -> None:
        tel = _make_synthetic_telemetry(
            n_cycles=22,
            leak_cycles={21: {"local_peak_rise": 7.0}},
            bump_tau=35,
        )
        fit_mask = np.arange(22) < 20
        fit_ref = fit_stage_reference(tel, fit_mask, self.cfg)
        full_rec, _ = extract_cycle_causal_features(tel, 21, fit_ref, self.cfg, t_cutoff=None)
        mark = int(full_rec["anchor_sec"])

        # Peak happened at tau=10..16, drop >= 0.3 C occurred at tau=17 -> confirm must be 17, never 10!
        self.assertEqual(full_rec["p4a_local_peak_confirm_tau_s"], 17.0)
        # Before tau=17 rollback, local peak must remain unconfirmed (NaN).
        pre_rec, _ = extract_cycle_causal_features(tel, 21, fit_ref, self.cfg, t_cutoff=mark + 15)
        self.assertFalse(math.isfinite(float(pre_rec["p4a_local_peak_rise_c"])))

        ext = extract_machine_features(tel, fit_ref, self.cfg)
        v_lp = next(v for v in self.cfg["variants"] if v["name"] == "B_local_peak_delayed")
        det_lp = fit_and_calibrate_variant(ext, fit_mask, fit_mask, v_lp, self.cfg)
        sc_lp = score_variant_cycles(ext, det_lp, self.cfg, threshold_override=2.0)
        self.assertEqual(sc_lp.timing_label[21], "delayed_peak_confirm")
        self.assertEqual(sc_lp.first_alarm_rel_t0_s[21], 17.0)

        # Pre-exhaust anchor slope must be labeled retrospective_at_t0_anchor at tau=0.0, never negative!
        v_ref = next(v for v in self.cfg["variants"] if v["name"] == "C_p3_at_t0_ref_only")
        det_ref = fit_and_calibrate_variant(ext, fit_mask, fit_mask, v_ref, self.cfg)
        sc_ref = score_variant_cycles(ext, det_ref, self.cfg, threshold_override=-10.0)
        self.assertEqual(sc_ref.timing_label[21], "retrospective_at_t0_anchor")
        self.assertEqual(sc_ref.first_alarm_rel_t0_s[21], 0.0)

    def test_phase_gating_unload_bump_inactive_valve_and_restart_reset(self) -> None:
        # 1. Active valve & pressure rebound stop P4A gating before P4B +25 C warming spike.
        tel = _make_synthetic_telemetry(n_cycles=22, valve_active=True, bump_tau=20, p4b_warm_c=25.0, restart_at=10)
        fit_mask = np.arange(22) < 18
        fit_ref = fit_stage_reference(tel, fit_mask, self.cfg)
        self.assertTrue(fit_ref.valve_active_p4a)
        ext = extract_machine_features(tel, fit_ref, self.cfg)

        # Restart flag is 1 ONLY at restart_at=10.
        flags = ext.frame["p0_restart_flag"].to_numpy()
        self.assertEqual(flags[10], 1.0)
        self.assertEqual(float(np.sum(flags)), 1.0)

        # Uncapped r30 sees the +25 C P4B spike, whereas gated P4A stops at tau=20 and excludes it!
        self.assertGreater(float(ext.frame.loc[20, "p4a_r30_max_c"]), 20.0)
        self.assertEqual(float(ext.frame.loc[20, "p4a_tau_stop_s"]), 20.0)
        self.assertLess(float(ext.frame.loc[20, "p4a_r30_gated_max_c"]), 2.0)

        # 2. Inactive valve machine (all zero valve like CU119): valve_active_p4a must be False,
        # pressure rebound still gates P4A, and D_plus_valve_comp cleanly skips inactive valve branch.
        tel_nov = _make_synthetic_telemetry(n_cycles=22, valve_active=False, bump_tau=20, p4b_warm_c=25.0)
        fit_ref_nov = fit_stage_reference(tel_nov, fit_mask, self.cfg)
        self.assertFalse(fit_ref_nov.valve_active_p4a)
        ext_nov = extract_machine_features(tel_nov, fit_ref_nov, self.cfg)
        self.assertTrue(ext_nov.frame["p4a_valve_comp_resid_30_c"].isna().all())
        # Pressure rebound confirmed at bump_tau + 1 = 21 (2 consecutive seconds 20, 21), excluding spike at 22+.
        self.assertEqual(float(ext_nov.frame.loc[20, "p4a_tau_stop_s"]), 21.0)
        self.assertLess(float(ext_nov.frame.loc[20, "p4a_r30_gated_max_c"]), 2.0)
        v_vc = next(v for v in self.cfg["variants"] if v["name"] == "D_plus_valve_comp")
        det_vc = fit_and_calibrate_variant(ext_nov, fit_mask, fit_mask, v_vc, self.cfg)
        self.assertTrue(det_vc.scaled_branches[0].active)
        self.assertFalse(det_vc.scaled_branches[1].active)

    def test_held_value_not_counted_as_repeated_fresh_confirmation(self) -> None:
        tel = _make_synthetic_telemetry(n_cycles=10, hold_temp_cycles={8})
        fit_mask = np.arange(10) < 6
        fit_ref = fit_stage_reference(tel, fit_mask, self.cfg)
        rec, _ = extract_cycle_causal_features(tel, 8, fit_ref, self.cfg)
        self.assertEqual(int(rec["p4a_export_n_20"]), 21)
        self.assertLessEqual(int(rec["p4a_fresh_n_20"]), 1)

    def test_no_future_label_selection_and_cross_boundary_event_isolation(self) -> None:
        # Build synthetic timeline spanning days 0..31 with a cross-boundary leak event across day 12->13.
        starts_list = []
        days_list = []
        y_list = []
        for d in range(32):
            for k in range(5):
                s = d * 86400 + k * 14400
                starts_list.append(s)
                days_list.append(d)
                y_list.append(0)
        starts = np.array(starts_list, dtype=np.int64)
        days = np.array(days_list, dtype=np.int64)
        y = np.array(y_list, dtype=np.int64)

        # Put leak tires at last slot of day 12 (23:00) and first slot of day 13 (01:00) -> gap=2h < 6h!
        i1 = int(np.flatnonzero(days == 12)[-1])
        i2 = int(np.flatnonzero(days == 13)[0])
        starts[i1] = 12 * 86400 + 23 * 3600
        starts[i2] = 13 * 86400 + 1 * 3600
        y[i1] = 1
        y[i2] = 1

        cycle_fold, ev_ids, is_first, _, fold_specs = build_rolling_fold_assignments(starts, days, y, self.cfg)
        # Both tires of cross-boundary event must belong to Fold 1 (index 0), never split!
        self.assertEqual(int(ev_ids[i1]), int(ev_ids[i2]))
        self.assertEqual(int(cycle_fold[i1]), 0)
        self.assertEqual(int(cycle_fold[i2]), 0)
        self.assertTrue(bool(is_first[i1]))
        self.assertFalse(bool(is_first[i2]))

        # Every cycle with day >= 6 is assigned to exactly ONE fold (no double counting).
        eval_union = np.zeros(len(days), dtype=np.int64)
        for fs in fold_specs:
            eval_union += fs["eval_mask"].astype(np.int64)
        self.assertTrue(np.all(eval_union[days >= 6] == 1))
        self.assertTrue(np.all(eval_union[days < 6] == 0))
        # Fold 2 fit/cal must NOT contain either tire of the cross-boundary event.
        self.assertFalse(bool(fold_specs[1]["cal_ideal"][i1]))
        self.assertFalse(bool(fold_specs[1]["cal_ideal"][i2]))

        # Future-fold perturbation invariance for historical selector.
        base_metrics = {
            1: {
                "A_r20": {"CU109": {"fp": 1, "scorable": 500, "first_hit": 2, "events_hit": 2, "detected": 2, "rank_resolution_sufficient": True, "median_lead_to_p4a_end_s": 12.0}},
                "B_r30_gated_traj": {"CU109": {"fp": 0, "scorable": 500, "first_hit": 3, "events_hit": 3, "detected": 3, "rank_resolution_sufficient": True, "median_lead_to_p4a_end_s": 10.0}},
            },
            2: {
                "A_r20": {"CU109": {"fp": 0, "scorable": 500, "first_hit": 5, "events_hit": 5, "detected": 5, "rank_resolution_sufficient": True, "median_lead_to_p4a_end_s": 20.0}},
                "B_r30_gated_traj": {"CU109": {"fp": 99, "scorable": 500, "first_hit": 0, "events_hit": 0, "detected": 0, "rank_resolution_sufficient": False, "median_lead_to_p4a_end_s": 0.0}},
            },
        }
        v_sub = [v for v in self.cfg["variants"] if v["name"] in ("A_r20", "B_r30_gated_traj")]
        sel_a, _ = select_variant_from_prior_folds({1: base_metrics[1]}, [1], ["CU109"], v_sub, self.cfg)
        # Perturb fold 2 massively and re-select for fold 2 using only prior fold 1 -> must be identical!
        sel_b, _ = select_variant_from_prior_folds({1: base_metrics[1], 2: base_metrics[2]}, [1], ["CU109"], v_sub, self.cfg)
        self.assertEqual(sel_a, sel_b)
        self.assertEqual(sel_a, "B_r30_gated_traj")
        # Fold 1 with no prior folds must stay on baseline A_r20.
        sel_f1, _ = select_variant_from_prior_folds({}, [], ["CU109"], v_sub, self.cfg)
        self.assertEqual(sel_f1, "A_r20")

    def test_joint_calibration_rank_resolution_and_shared_cutoff_artifact(self) -> None:
        # Rank resolution guard: n=150 < 199 at alpha=0.005 must NOT pass resolution guard.
        thr_low, n_low, rank_low, ok_low = calibrate_order_stat_threshold(np.arange(150, dtype=float), 0.005, 199)
        self.assertFalse(ok_low)
        self.assertFalse(math.isfinite(thr_low))
        self.assertEqual(n_low, 150)
        self.assertEqual(rank_low, 151)

        # n=200 >= 199 passes with rank=200 (max of cal scores).
        thr_ok, n_ok, rank_ok, ok_hi = calibrate_order_stat_threshold(np.arange(1, 201, dtype=float), 0.005, 199)
        self.assertTrue(ok_hi)
        self.assertEqual(n_ok, 200)
        self.assertEqual(rank_ok, 200)
        self.assertEqual(thr_ok, 200.0)

        # Shared-cutoff threshold-shift artifact detection.
        n = 450
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "machine": ["CU109"] * n,
                "cycle_idx": np.arange(n),
                "start_sec": np.arange(n) * 900,
                "day": np.concatenate([np.zeros(100), np.full(210, 3), np.full(140, 6)]).astype(int),
                "date": ["2026-11-01"] * n,
                "y": np.zeros(n, dtype=int),
                "anchor_valid": [True] * n,
                "anchor_sec": np.arange(n) * 900 + 600,
                "anchor_reason": [""] * n,
                "p0_restart_flag": np.zeros(n),
                "p1_abnormal_dur_flag": np.zeros(n),
                "p4a_tau_stop_s": np.full(n, 30.0),
                "p4a_boundary_uncertain": [False] * n,
                "p4a_r20_max_c": rng.normal(0.0, 1.0, n),
                "p4a_r30_max_c": rng.normal(-5.0, 0.2, n),  # strictly inactive below r20 on eval!
            }
        )
        # Inject one spike ONLY in cal on r30 to raise the joint threshold, and 3 positives driven solely by r20.
        df.loc[150, "p4a_r30_max_c"] = 5.0
        df.loc[350:352, "y"] = 1
        df.loc[350:352, "p4a_r20_max_c"] = 12.0
        ext = ExtractedStageData(machine="CU109", frame=df, p4a_traces={})
        fit_m = df["day"].to_numpy() < 3
        cal_m = (df["day"].to_numpy() >= 3) & (df["day"].to_numpy() < 6)
        eval_m = df["day"].to_numpy() >= 6

        v_split = next(v for v in self.cfg["variants"] if v["name"] == "A_split")
        det = fit_and_calibrate_variant(ext, fit_m, cal_m, v_split, self.cfg)
        sc = score_variant_cycles(ext, det, self.cfg)
        ev_ids, is_first, _ = assign_leak_events(df["start_sec"].to_numpy(), df["y"].to_numpy(), 21600.0)
        abl = compute_identical_cutoff_ablation(ext, det, sc, None, eval_m, ev_ids, is_first, self.cfg)
        self.assertIsNotNone(abl)
        assert abl is not None
        self.assertTrue(abl["alarms_identical_at_shared_cut"])
        self.assertFalse(abl["has_genuine_incremental_evidence"])
        self.assertFalse(abl["has_coverage_only_gain"])

        # Coverage-only extra scorable normals with identical alarms must NOT count as genuine alarm evidence!
        df_cov = df.copy()
        df_cov.loc[400:410, "p4a_r20_max_c"] = np.nan
        ext_cov = ExtractedStageData(machine="CU308", frame=df_cov, p4a_traces={})
        det_cov = fit_and_calibrate_variant(ext_cov, fit_m, cal_m, v_split, self.cfg)
        sc_cov = score_variant_cycles(ext_cov, det_cov, self.cfg)
        abl_cov = compute_identical_cutoff_ablation(ext_cov, det_cov, sc_cov, None, eval_m, ev_ids, is_first, self.cfg)
        self.assertIsNotNone(abl_cov)
        assert abl_cov is not None
        self.assertEqual(abl_cov["added_cov_norm_n"], 11)
        self.assertTrue(abl_cov["alarms_identical_at_shared_cut"])
        self.assertFalse(abl_cov["has_genuine_incremental_evidence"])
        self.assertTrue(abl_cov["has_coverage_only_gain"])

    def test_missing_value_fallback_and_cone_md_math(self) -> None:
        # 1. Cone MD exact mathematical properties.
        cov = np.array([[1.0, 0.6], [0.6, 1.0]])
        signs = np.array([1, 1], dtype=np.int64)
        z_cool = np.array([[-2.0, -3.0], [0.0, -1.0]])
        d_cool = solve_cone_mahalanobis(z_cool, cov, signs)
        np.testing.assert_allclose(d_cool, [0.0, 0.0], atol=1e-10)

        z_mono = np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 3.0]])
        d_mono = solve_cone_mahalanobis(z_mono, cov, signs)
        self.assertLessEqual(d_mono[0], d_mono[1])
        self.assertLessEqual(d_mono[1], d_mono[2])

        # 1D exact identity.
        z1 = np.array([[-2.5], [0.0], [3.5]])
        np.testing.assert_allclose(solve_cone_mahalanobis(z1, np.ones((1, 1)), np.array([1])), [0.0, 0.0, 3.5])
        np.testing.assert_allclose(solve_cone_mahalanobis(z1, np.ones((1, 1)), np.array([0])), [2.5, 0.0, 3.5])

        # 2. Missing value fallback in cone_md: never treats NaN as 0; falls back cleanly to 1D!
        n = 320
        rng = np.random.default_rng(19)
        df = pd.DataFrame(
            {
                "machine": ["CU308"] * n,
                "cycle_idx": np.arange(n),
                "start_sec": np.arange(n) * 900,
                "day": np.concatenate([np.zeros(80), np.full(210, 3), np.full(30, 6)]).astype(int),
                "date": ["2026-11-01"] * n,
                "y": np.zeros(n, dtype=int),
                "anchor_valid": [True] * n,
                "anchor_sec": np.arange(n) * 900 + 600,
                "anchor_reason": [""] * n,
                "p0_restart_flag": np.zeros(n),
                "p1_abnormal_dur_flag": np.zeros(n),
                "p4a_tau_stop_s": np.full(n, 30.0),
                "p4a_boundary_uncertain": [False] * n,
                "p4a_r20_max_c": rng.normal(0.0, 1.0, n),
                "p4a_pprog_dev_max_gated_c": rng.normal(0.0, 1.0, n),
            }
        )
        # Row 300: missing 2nd feature, strong 1st feature -> must fall back to 1D and alarm!
        df.loc[300, "p4a_r20_max_c"] = 15.0
        df.loc[300, "p4a_pprog_dev_max_gated_c"] = np.nan
        # Row 301: both missing -> unscorable, NaN score, alarm=False!
        df.loc[301, "p4a_r20_max_c"] = np.nan
        df.loc[301, "p4a_pprog_dev_max_gated_c"] = np.nan

        ext = ExtractedStageData(machine="CU308", frame=df, p4a_traces={})
        v_md = next(v for v in self.cfg["variants"] if v["name"] == "E_2d_cone_md")
        det = fit_and_calibrate_variant(ext, df["day"].to_numpy() < 3, (df["day"].to_numpy() >= 3) & (df["day"].to_numpy() < 6), v_md, self.cfg)
        sc = score_variant_cycles(ext, det, self.cfg)
        self.assertTrue(sc.scorable[300])
        self.assertTrue(sc.fallback_used[300])
        self.assertTrue(sc.alarm[300])
        self.assertFalse(sc.scorable[301])
        self.assertFalse(math.isfinite(sc.scores[301]))
        self.assertFalse(sc.alarm[301])

    def test_fit_only_redundancy_pruning_prefers_earlier_and_drops_constant(self) -> None:
        rng = np.random.default_rng(23)
        n = 120
        x = rng.normal(0.0, 1.0, n)
        fit_df = pd.DataFrame(
            {
                "day": np.repeat([0, 1, 2], n // 3),
                "p4a_r20_max_c": x,
                "p4a_r30_max_c": x * 1.05 + 0.01 * rng.normal(0.0, 1.0, n),  # |Spearman| > 0.99 with r20
                "p4a_valve_comp_resid_30_c": np.zeros(n),  # constant -> DROPPED_DEGENERATE
                "p2b_temp_resid_med_c": rng.normal(0.0, 1.0, n),  # independent -> KEPT
            }
        )
        kept, audit, _ = prune_redundant_features_fit_only(
            fit_df,
            ["p4a_r20_max_c", "p4a_r30_max_c", "p4a_valve_comp_resid_30_c", "p2b_temp_resid_med_c"],
            self.cfg,
        )
        self.assertIn("p4a_r20_max_c", kept)
        self.assertNotIn("p4a_r30_max_c", kept)
        self.assertIn("p2b_temp_resid_med_c", kept)
        status_map = {r["feature"]: r["status"] for r in audit}
        self.assertEqual(status_map["p4a_valve_comp_resid_30_c"], "DROPPED_DEGENERATE")
        self.assertEqual(status_map["p4a_r30_max_c"], "DROPPED_REDUNDANT")

    def test_machine_isolation_and_identity_preservation(self) -> None:
        tel_a = _make_synthetic_telemetry(machine="CU109", n_cycles=15, p_high=15.0, t_base=30.0, missing_anchor_cycles={2, 11})
        tel_b = _make_synthetic_telemetry(machine="CU119", n_cycles=15, p_high=22.0, t_base=50.0, missing_anchor_cycles={4})
        ref_a = fit_stage_reference(tel_a, np.arange(15) < 10, self.cfg)
        ref_b = fit_stage_reference(tel_b, np.arange(15) < 10, self.cfg)
        self.assertNotAlmostEqual(ref_a.p_high_ref, ref_b.p_high_ref, places=1)

        ext_a = extract_machine_features(tel_a, ref_a, self.cfg)
        # All 15 cycles preserved including broken anchors 2 and 11!
        self.assertEqual(len(ext_a.frame), 15)
        self.assertEqual(ext_a.frame["cycle_idx"].tolist(), list(range(15)))
        self.assertFalse(bool(ext_a.frame.loc[2, "anchor_valid"]))
        self.assertFalse(bool(ext_a.frame.loc[11, "anchor_valid"]))

        v_r20 = next(v for v in self.cfg["variants"] if v["name"] == "A_r20")
        det_a = fit_and_calibrate_variant(ext_a, np.arange(15) < 10, np.arange(15) < 10, v_r20, self.cfg)
        sc_a = score_variant_cycles(ext_a, det_a, self.cfg, threshold_override=5.0)
        ev_ids, is_first, pos_seq = assign_leak_events(ext_a.frame["start_sec"].to_numpy(), ext_a.frame["y"].to_numpy(), 21600.0)
        met = compute_eval_metrics(ext_a.frame, sc_a, np.ones(15, dtype=bool), ev_ids, is_first, pos_seq, self.cfg, detector=det_a)
        self.assertEqual(met["scorable"] + met["unscorable"], met["normal"])
        self.assertEqual(met["unscorable"], 2)


if __name__ == "__main__":
    unittest.main()
