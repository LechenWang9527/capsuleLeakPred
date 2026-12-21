"""Synthetic stdlib unittest suite for Round 5 (V5-H) timely-warning evaluation."""

from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.h_timely_v5 import (
    _align_cycle_keys_strict,
    _compute_parity,
    _pool_arm_rows,
    _resolve_cycle_first_crossing,
    _run_g1_t2_rolling_thresholds,
    apply_h1_conflict_gate,
    apply_h2_pprog_alignment,
    assert_v5_scope_allowed,
    classify_timing_opportunity,
    extract_v5_signals,
    fit_h1_pre_recovery,
    fit_h2_pprog_timing,
    fit_h3_full_cycle,
    load_v5_config,
    score_h3_branches,
    validate_v5_timing_config,
)
from capsule_leak_pred.features.stage_selection import MachineTelemetry, _detect_value_change_fresh


def _make_synth_telemetry(
    *,
    n_cycles: int = 30,
    cycle_len: int = 1200,
    gap_s: int = 100,
    seed: int = 42,
) -> tuple[MachineTelemetry, pd.DataFrame]:
    """Create deterministic synthetic 1-Hz telemetry and cycle boundary DataFrame."""
    rng = np.random.default_rng(seed)
    step = cycle_len + gap_s
    total_len = n_cycles * step + 200
    press = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, 50.0, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)

    starts = np.arange(n_cycles, dtype=np.int64) * step + 100
    y = np.zeros(n_cycles, dtype=np.int64)
    days = np.floor(starts / 86400.0).astype(np.int64)
    dates = np.array(["2026-11-01"] * n_cycles, dtype=object)

    rows = []
    for i in range(n_cycles):
        s0 = int(starts[i])
        t0 = s0 + 600
        press[s0 : s0 + 400] = 16.0 + rng.normal(0.0, 0.05, 400)
        press[s0 + 400 : s0 + 440] = np.linspace(16.0, 10.0, 40)
        press[s0 + 440 : t0] = 10.0 + rng.normal(0.0, 0.05, t0 - (s0 + 440))
        press[t0 : t0 + 18] = np.linspace(5.5, 0.2, 18) + rng.normal(0.0, 0.02, 18)
        press[t0 + 18 : t0 + 61] = 0.2 + np.linspace(0.0, 0.8, 43) + rng.normal(0.0, 0.02, 43)

        temp[s0 : t0] = 52.0 + rng.normal(0.0, 0.1, t0 - s0)
        temp[t0 : t0 + 61] = 52.0 + np.linspace(0.0, 3.0, 61) + rng.normal(0.0, 0.08, 61)
        valve[t0 + 18 : t0 + 45] = 10.0

        rows.append(
            {
                "cycle_idx": i,
                "start_sec": s0,
                "day": int(days[i]),
                "anchor_valid": True,
                "anchor_sec": float(t0),
                "p4a_p_pre_bar": 10.0,
                "p3b_pre_temp_at_t0_c": 52.0,
                "p4a_tau_stop_s": 18.0,
                "p4a_stop_reason": "pressure_rebound",
                "t_p2a_end_s": float(s0 + 120),
                "t_p2b_end_s": float(s0 + 400),
                "t_p3a_start_s": float(s0 + 400),
                "t_p3a_end_s": float(s0 + 440),
                "t_p3b_online_end_s": float(t0 - 1),
                "p3b_hold_pressure_bar": 10.0,
            }
        )

    t_fresh = _detect_value_change_fresh(temp, 1e-6)
    tel = MachineTelemetry(
        machine="SYN_DEV",
        starts=starts,
        cycle_idx=np.arange(n_cycles, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=press,
        temp=temp,
        temp_is_fresh=t_fresh,
        valve=valve,
        valve_source="synthetic",
        temp_source_type="held_1hz_export",
        epoch_sec=0.0,
    )
    return tel, pd.DataFrame(rows)


def _dummy_metric_row(
    machine: str,
    *,
    mode: str = "recal_replay",
    fp: int = 1,
    norm_scorable: int = 1000,
    fp_delta: int = 0,
    fp_rem_sc: int = 0,
    fp_rem_unsc: int = 0,
    scorable_delta: int = 0,
    became_insuff: int = 0,
    common_fp: int = 1,
    common_h0_fp: int = 1,
    lost_orig: int = 0,
    delayed: int = 0,
    paired_nf: int = 0,
    gained_ok: int = 0,
    gained_any: int = 0,
    cal_ok: bool = True,
    deltas: list[float] | None = None,
) -> dict:
    return {
        "machine": machine,
        "anon_machine_key": machine,
        "arm_id": "H_TEST",
        "mode": mode,
        "eval_window": "FULL_ONBOARDING",
        "eval_cycles": norm_scorable + 5,
        "orig_win_first_hit": 5,
        "first_any_alarm": 5 + gained_any,
        "first_tires": 6,
        "in_prod_new_verified_hit": 0,
        "post_cycle_timely_verified_hit": 0,
        "site_late_hit": 0,
        "site_clock_unknown_hit": 5,
        "offline_before_next_start_hit": 5 + gained_ok,
        "offline_late_hit": 0,
        "offline_no_next_cycle_hit": 0,
        "gained_offline_ok_first_count": gained_ok,
        "no_alarm_first_hit": 1 - gained_any,
        "events_hit": 6,
        "events": 6,
        "fp": fp,
        "norm_scorable": norm_scorable,
        "norm_unscorable": 0,
        "norm_total": norm_scorable,
        "meets_5per1000_cap": (1000.0 * fp / norm_scorable) <= 5.0,
        "fp_delta_vs_h0": fp_delta,
        "fp_removed_vs_h0": fp_rem_sc + fp_rem_unsc,
        "fp_removed_scorable_vs_h0": fp_rem_sc,
        "fp_removed_to_unscorable_vs_h0": fp_rem_unsc,
        "fp_added_vs_h0": 0,
        "scorable_delta_vs_h0": scorable_delta,
        "became_insufficient_vs_h0": became_insuff,
        "early_coverage_ratio": 1.0,
        "h3_late_coverage_ratio": 0.0,
        "active_h3_branch_count": 0,
        "h3_actually_enabled": False,
        "common_norm_n": norm_scorable,
        "common_fp": common_fp,
        "common_h0_fp": common_h0_fp,
        "o_total": 0,
        "o_hit": 0,
        "lost_orig_first_count": lost_orig,
        "lost_orig_first_ids": "",
        "gained_first_count": gained_any,
        "gained_first_ids": "",
        "delayed_hit_count": delayed,
        "delayed_hit_ids": "",
        "paired_nonfinite_count": paired_nf,
        "cal_n_scorable": 300,
        "cal_rank_sufficient": cal_ok,
        "_raw_time_deltas_s": [] if deltas is None else deltas,
    }


class TestHTimelyV5(unittest.TestCase):
    """Unit tests covering V5-H causality, real G1_local_T2, H1/H2/H3, parity, and gating."""

    def test_scope_guard_blocks_sealed_and_disabled(self) -> None:
        cfg = load_v5_config()
        assert_v5_scope_allowed(["CU109", "CU119", "CU308"], cfg)
        with self.assertRaises(PermissionError):
            assert_v5_scope_allowed(["CU410"], cfg)
        for bad in ("CU412", "CUG02", "G02", "CU999"):
            with self.assertRaises(ValueError):
                assert_v5_scope_allowed([bad], cfg)

    def test_timing_config_rejects_overlap_between_orig_and_h3_late(self) -> None:
        cfg = copy.deepcopy(load_v5_config())
        orig, lo, hi = validate_v5_timing_config(cfg)
        self.assertEqual(orig, 30)
        self.assertGreater(lo, orig)
        self.assertGreaterEqual(hi, lo)

        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["h3_full_cycle"]["late_tau_start_s"] = 21
        with self.assertRaises(ValueError):
            validate_v5_timing_config(bad_cfg)

    def test_align_cycle_keys_and_parity_gate(self) -> None:
        cids = np.array([0, 1, 2], dtype=np.int64)
        starts = np.array([100, 200, 300], dtype=np.int64)
        good = pd.DataFrame({"cycle_idx": [0, 1, 2], "start_sec": [100, 200, 300]})
        _align_cycle_keys_strict(good, cids, starts, context="ok")

        dup = pd.DataFrame({"cycle_idx": [0, 1, 1], "start_sec": [100, 200, 200]})
        with self.assertRaises(ValueError):
            _align_cycle_keys_strict(dup, cids, starts, context="dup")

        bad_start = pd.DataFrame({"cycle_idx": [0, 1, 2], "start_sec": [100, 205, 300]})
        with self.assertRaises(ValueError):
            _align_cycle_keys_strict(bad_start, cids, starts, context="mismatch")

        frozen = pd.DataFrame(
            {
                "cycle_idx": [0, 1, 2],
                "start_sec": [100, 200, 300],
                "alarm": [False, True, False],
                "scorable": [True, True, False],
                "threshold": [10.0, 10.0, float("nan")],
            }
        )
        ok_p = _compute_parity(
            frozen, cids, starts,
            np.array([False, True, False]),
            np.array([True, True, False]),
            np.array([10.0, 10.0, float("nan")]),
            machine="M1", label="ok",
        )
        self.assertTrue(ok_p["passed"])

        bad_key = _compute_parity(
            frozen, cids, np.array([100, 201, 300], dtype=np.int64),
            np.array([False, True, False]),
            np.array([True, True, False]),
            np.array([10.0, 10.0, float("nan")]),
            machine="M1", label="bad_key",
        )
        self.assertFalse(bad_key["passed"])
        self.assertFalse(bad_key["keys_exact_match"])

        bad_thr = _compute_parity(
            frozen, cids, starts,
            np.array([False, True, False]),
            np.array([True, True, False]),
            np.array([10.0, 10.5, float("nan")]),
            machine="M1", label="bad_thr",
        )
        self.assertFalse(bad_thr["passed"])
        self.assertAlmostEqual(bad_thr["max_thr_abs_diff"], 0.5)

        bad_drop = _compute_parity(
            frozen, cids, starts,
            np.array([False, True, False]),
            np.array([True, True, False]),
            np.array([10.0, 10.0, float("nan")]),
            machine="M1", label="bad_drop",
            dropped_score_rows_n=2,
        )
        self.assertFalse(bad_drop["passed"])

    def test_real_g1_t2_floor_and_rolling_formula(self) -> None:
        # Build 220 calibration scores giving H0 = rank ceil(0.995*221)=220 -> 10.0
        cal = np.linspace(0.0, 10.0, 220)
        # Quiet eval scores must NEVER lower threshold below H0 (unlike order-stat bug).
        quiet_eval = np.zeros(220, dtype=np.float64)
        sc_ok = np.ones(220, dtype=bool)
        thr_q, cal_n, suff = _run_g1_t2_rolling_thresholds(
            cal, quiet_eval, sc_ok,
            alpha=0.005, min_cal_rank_n=199, rolling_w=200,
            upper_quantile=0.95, quantile_method="linear",
            config_id="D_temp_pc3_joint",
        )
        self.assertTrue(suff)
        self.assertEqual(cal_n, 220)
        self.assertTrue(np.all(thr_q >= 9.95))

        # High non-alarming scores raising Q + (Q - M) above H0 must raise threshold after updating.
        cal2 = np.full(200, 1.0, dtype=np.float64)
        cal2[-1] = 3.0  # H0 = 3.0
        high_eval = np.full(205, 2.5, dtype=np.float64)
        thr_r, _, suff_r = _run_g1_t2_rolling_thresholds(
            cal2, high_eval, np.ones(205, dtype=bool),
            alpha=0.005, min_cal_rank_n=199, rolling_w=200,
            upper_quantile=0.95, quantile_method="linear",
            config_id="D_temp_pc3_joint",
        )
        self.assertTrue(suff_r)
        self.assertAlmostEqual(float(thr_r[0]), 3.0, places=6)
        # Wait: 2.5 < 3.0 so all admitted; once window fills with 2.5, Q=M=2.5 -> cand=2.5 floored by H0=3.0.
        self.assertAlmostEqual(float(thr_r[-1]), 3.0, places=6)

        # Ramp non-alarming eval: med=2.0, q95=2.9 -> cand=3.8 > H0=3.0.
        ramp_pattern = np.linspace(1.0, 2.95, 200)
        eval_ramp = np.concatenate([ramp_pattern, np.array([2.0])])
        thr_up, _, _ = _run_g1_t2_rolling_thresholds(
            cal2, eval_ramp, np.ones(201, dtype=bool),
            alpha=0.005, min_cal_rank_n=199, rolling_w=200,
            upper_quantile=0.95, quantile_method="linear",
            config_id="D_temp_pc3_joint",
        )
        expected_q = float(np.quantile(ramp_pattern, 0.95, method="linear"))
        expected_m = float(np.median(ramp_pattern))
        self.assertAlmostEqual(float(thr_up[-1]), expected_q + (expected_q - expected_m), places=6)

        # Alarm isolation: a huge spike > H0 must NOT pollute the rolling queue.
        spike_eval = np.array([100.0] + [1.0] * 5, dtype=np.float64)
        thr_sp, _, _ = _run_g1_t2_rolling_thresholds(
            cal2, spike_eval, np.ones(6, dtype=bool),
            alpha=0.005, min_cal_rank_n=199, rolling_w=200,
            config_id="D_temp_pc3_joint",
        )
        self.assertTrue(np.allclose(thr_sp, 3.0))

        # Fewer than 199 calibration cycles must mark rank resolution insufficient.
        thr_short, n_short, suff_short = _run_g1_t2_rolling_thresholds(
            np.arange(100, dtype=np.float64), np.arange(10, dtype=np.float64),
            np.ones(10, dtype=bool), min_cal_rank_n=199,
        )
        self.assertEqual(n_short, 100)
        self.assertFalse(suff_short)
        self.assertTrue(all(not math.isfinite(x) for x in thr_short))

    def test_classify_timing_opportunity_boundaries(self) -> None:
        cases = [
            (dict(alarm=True, alarm_arrival_time_s=610.0, completion_time_s=650.0, next_start_time_s=700.0, latest_intercept_time_s=690.0, response_time_s=10.0), "timely_in_production", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=660.0, completion_time_s=650.0, next_start_time_s=700.0, latest_intercept_time_s=690.0, response_time_s=10.0), "timely_post_cycle_backfill", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=680.0, completion_time_s=650.0, next_start_time_s=700.0, latest_intercept_time_s=690.0, response_time_s=10.0), "late", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=700.0, completion_time_s=650.0, next_start_time_s=700.0, latest_intercept_time_s=750.0, response_time_s=10.0), "late", "offline_late"),
            (dict(alarm=True, alarm_arrival_time_s=700.0, completion_time_s=700.0, next_start_time_s=700.0, response_time_s=0.0), "late", "offline_late"),
            (dict(alarm=True, alarm_arrival_time_s=750.0, completion_time_s=700.0, next_start_time_s=5000.0, latest_intercept_time_s=780.0, response_time_s=20.0), "timely_post_cycle_backfill", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=620.0, completion_time_s=float("nan"), next_start_time_s=700.0, site_deadline_override_s=680.0), "timely_stage_unknown", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=620.0, completion_time_s=float("nan"), next_start_time_s=700.0), "unknown_site_clock", "offline_before_next_start"),
            (dict(alarm=True, alarm_arrival_time_s=620.0, completion_time_s=float("nan"), next_start_time_s=float("nan")), "unknown_site_clock", "no_next_cycle"),
            (dict(alarm=False, alarm_arrival_time_s=float("nan"), completion_time_s=650.0, next_start_time_s=700.0), "no_alarm", "no_alarm"),
        ]
        for kwargs, exp_site, exp_off in cases:
            out = classify_timing_opportunity(**kwargs)
            self.assertEqual(out["site_status"], exp_site)
            self.assertEqual(out["offline_proxy_status"], exp_off)

    def test_prefix_causality_and_next_start_invariance(self) -> None:
        cfg = load_v5_config()
        tel, cyc = _make_synth_telemetry(n_cycles=4, seed=7)
        t0_c0 = int(cyc.loc[0, "anchor_sec"])
        cut_tau = 12
        cut_abs = np.array([int(cyc.loc[i, "anchor_sec"]) + cut_tau for i in range(4)], dtype=np.float64)
        sig_orig = extract_v5_signals(tel, cyc, cfg, t_cutoff_by_cycle=cut_abs, cap_at_next_start=False)

        press_mut = tel.pressure.copy()
        temp_mut = tel.temp.copy()
        starts_mut = tel.starts.copy()
        press_mut[t0_c0 + cut_tau + 1 : t0_c0 + 80] = 99.0
        temp_mut[t0_c0 + cut_tau + 1 : t0_c0 + 80] = 199.0
        starts_mut[1:] += 500
        tel_mut = MachineTelemetry(
            machine=tel.machine, starts=starts_mut, cycle_idx=tel.cycle_idx, y=tel.y,
            days=tel.days, dates=tel.dates, pressure=press_mut, temp=temp_mut,
            temp_is_fresh=_detect_value_change_fresh(temp_mut, 1e-6), valve=tel.valve,
            valve_source=tel.valve_source, temp_source_type=tel.temp_source_type, epoch_sec=tel.epoch_sec,
        )
        sig_mut = extract_v5_signals(tel_mut, cyc, cfg, t_cutoff_by_cycle=cut_abs, cap_at_next_start=False)

        np.testing.assert_allclose(sig_orig.temp_rise[0, : cut_tau + 1], sig_mut.temp_rise[0, : cut_tau + 1], equal_nan=True)
        np.testing.assert_allclose(sig_orig.press_progress[0, : cut_tau + 1], sig_mut.press_progress[0, : cut_tau + 1], equal_nan=True)
        np.testing.assert_allclose(sig_orig.pre_max_drop_c[0], sig_mut.pre_max_drop_c[0], equal_nan=True)
        np.testing.assert_allclose(sig_orig.tp_resp_slope[0, : cut_tau + 1], sig_mut.tp_resp_slope[0, : cut_tau + 1], equal_nan=True)

    def test_h1_wait_expiry_and_no_double_override_with_h2(self) -> None:
        cfg = load_v5_config()
        tel, cyc = _make_synth_telemetry(n_cycles=26, seed=11)
        temp = tel.temp.copy()
        t0_24 = int(cyc.loc[24, "anchor_sec"])
        t0_25 = int(cyc.loc[25, "anchor_sec"])
        temp[t0_24 - 30 : t0_24 - 15] = 35.0
        temp[t0_24 : t0_24 + 15] = 51.0  # held low through tau=14 (conflict persists)
        temp[t0_25 - 30 : t0_25 - 15] = 35.0
        temp[t0_25 : t0_25 + 15] = 51.0
        tel2 = MachineTelemetry(
            machine=tel.machine, starts=tel.starts, cycle_idx=tel.cycle_idx, y=tel.y,
            days=tel.days, dates=tel.dates, pressure=tel.pressure, temp=temp,
            temp_is_fresh=_detect_value_change_fresh(temp, 1e-6), valve=tel.valve,
            valve_source=tel.valve_source, temp_source_type=tel.temp_source_type, epoch_sec=tel.epoch_sec,
        )
        sig_fit = extract_v5_signals(tel2, cyc.iloc[:24].reset_index(drop=True), cfg)
        h1_fit = fit_h1_pre_recovery(sig_fit, cfg, t_len=31)
        self.assertTrue(h1_fit.applicable)

        sig_ev = extract_v5_signals(tel2, cyc.iloc[24:].reset_index(drop=True), cfg)
        base_sc = np.zeros((2, 31), dtype=np.float64)
        base_val = np.ones((2, 31), dtype=bool)
        thr = 10.0
        base_sc[0, 1] = 12.0  # within max_wait=10 -> deferred
        base_sc[0, 12] = 12.0  # after max_wait=10 (12-0=12>10) -> wait expired, restored!
        base_sc[1, 1] = 25.0  # strong evidence >= 2.0 * thr -> immediate override

        eff_sc, _, stats = apply_h1_conflict_gate(sig_ev, h1_fit, base_sc, base_val, cfg)
        self.assertEqual(stats["conflict_cycles"], 2)
        self.assertGreater(stats["wait_expired_points"], 0)
        self.assertLess(eff_sc[0, 1], thr)
        self.assertAlmostEqual(eff_sc[0, 12], 12.0)  # restored!
        self.assertGreater(eff_sc[1, 1], thr)

        # H12 single-override check: H2 already gave 12.5 from raw 25.0 -> H1 must NOT divide to 6.25!
        h2_attenuated = np.full((2, 31), 12.5, dtype=np.float64)
        raw_ref = np.full((2, 31), 25.0, dtype=np.float64)
        eff_h12, _, _ = apply_h1_conflict_gate(
            sig_ev, h1_fit, h2_attenuated, base_val, cfg, override_ref_score_mat=raw_ref
        )
        self.assertAlmostEqual(eff_h12[1, 1], 12.5)

    def test_h2_requires_current_fresh_and_falls_back_when_stale(self) -> None:
        cfg = load_v5_config()
        tel, cyc = _make_synth_telemetry(n_cycles=26, seed=19)
        fit_sig = extract_v5_signals(tel, cyc.iloc[:24].reset_index(drop=True), cfg)
        h2_fit = fit_h2_pprog_timing(fit_sig, np.ones((24, 31)), np.ones((24, 31), dtype=bool), cfg)
        self.assertTrue(h2_fit.applicable)

        press = tel.pressure.copy()
        t0_24 = int(cyc.loc[24, "anchor_sec"])
        # Held constant pressure across tau=5..20 -> press_fresh is False there!
        press[t0_24 + 5 : t0_24 + 21] = press[t0_24 + 4]
        tel_held = MachineTelemetry(
            machine=tel.machine, starts=tel.starts, cycle_idx=tel.cycle_idx, y=tel.y,
            days=tel.days, dates=tel.dates, pressure=press, temp=tel.temp,
            temp_is_fresh=tel.temp_is_fresh, valve=tel.valve,
            valve_source=tel.valve_source, temp_source_type=tel.temp_source_type, epoch_sec=tel.epoch_sec,
        )
        ev_sig = extract_v5_signals(tel_held, cyc.iloc[24:].reset_index(drop=True), cfg)
        base_sc = np.full((2, 31), 5.0, dtype=np.float64)
        base_val = np.ones((2, 31), dtype=bool)
        out_sc, _, stats = apply_h2_pprog_alignment(ev_sig, h2_fit, base_sc, base_val, cfg)
        self.assertGreater(stats["fallback_points"], 0)
        np.testing.assert_allclose(out_sc[0, 5:21], base_sc[0, 5:21])  # non-fresh pressure falls back!

    def test_h3_deferred_backfill_no_backdate_and_orig_indep_separation(self) -> None:
        early_sc = np.zeros((2, 31), dtype=np.float64)
        early_val = np.ones((2, 31), dtype=bool)
        early_br = np.full((2, 31), "fpca_p4a", dtype=object)
        early_ev = np.tile(np.arange(1000.0, 1031.0), (2, 1))
        early_sc[0, 17] = 15.0  # alarms at 17s
        thr = np.array([10.0, 10.0], dtype=np.float64)
        anch = np.array([1000.0, 1000.0], dtype=np.float64)
        h3_scores = {
            "h3_p2b_press_dev": {
                "score": np.array([[20.0], [20.0]], dtype=np.float64),  # ev_time=800 < review_time=1030
                "ev_time": np.array([[800.0], [800.0]], dtype=np.float64),
                "rel_t0": np.array([[-200.0], [-200.0]], dtype=np.float64),
            },
        }
        # Mode 1: frozen_diag (deferred backfill after early window review at 1030s).
        res_d = _resolve_cycle_first_crossing(
            early_sc, early_val, early_br, early_ev, thr,
            h3_scores=h3_scores, active_h3_ids=["h3_p2b_press_dev"],
            h3_thresholds=np.array([10.0, 10.0]),
            h3_only_if_no_early_alarm=True,
            anchor_sec=anch, orig_max_tau_s=30,
        )
        # Cycle 0 keeps early alarm at tau=17 (never overwritten/revoked).
        self.assertEqual(str(res_d[12][0]), "fpca_p4a")
        self.assertAlmostEqual(float(res_d[10][0]), 17.0)
        self.assertTrue(bool(res_d[14][0]))  # orig_window_independent_hit
        # Cycle 1 deferred H3 MUST emit at review_time=1030 (NOT backdated to 800)!
        self.assertAlmostEqual(float(res_d[7][1]), 800.0)   # raw_evidence_time_s
        self.assertAlmostEqual(float(res_d[8][1]), 1030.0)  # emit_time_s >= review_time_s
        self.assertTrue(bool(res_d[15][1]))                 # h3_backfill_wait_applied
        self.assertFalse(bool(res_d[14][1]))

        # Mode 2: recal_replay (parallel live H3) keeps orig_window_independent_hit for cycle 0!
        res_r = _resolve_cycle_first_crossing(
            early_sc, early_val, early_br, early_ev, thr,
            h3_scores=h3_scores, active_h3_ids=["h3_p2b_press_dev"],
            h3_thresholds=np.array([10.0, 10.0]),
            h3_only_if_no_early_alarm=False,
            anchor_sec=anch, orig_max_tau_s=30,
        )
        self.assertEqual(str(res_r[12][0]), "h3_p2b_press_dev")
        self.assertAlmostEqual(float(res_r[8][0]), 800.0)
        self.assertTrue(bool(res_r[14][0]))  # original window still recorded independently!
        self.assertFalse(bool(res_r[15][1]))

    def test_h3_current_fresh_enforcement(self) -> None:
        cfg = load_v5_config()
        tel, cyc = _make_synth_telemetry(n_cycles=25, seed=29)
        fit_sig = extract_v5_signals(tel, cyc, cfg)
        h3_fit = fit_h3_full_cycle(fit_sig, np.ones((25, 31)), np.ones((25, 31), dtype=bool), cfg)
        # Force non-fresh late temp on cycle 0 across tau=31..60.
        temp = tel.temp.copy()
        t0_0 = int(cyc.loc[0, "anchor_sec"])
        temp[t0_0 + 31 : t0_0 + 61] = temp[t0_0 + 30]
        tel_stale = MachineTelemetry(
            machine=tel.machine, starts=tel.starts, cycle_idx=tel.cycle_idx, y=tel.y,
            days=tel.days, dates=tel.dates, pressure=tel.pressure, temp=temp,
            temp_is_fresh=_detect_value_change_fresh(temp, 1e-6), valve=tel.valve,
            valve_source=tel.valve_source, temp_source_type=tel.temp_source_type, epoch_sec=tel.epoch_sec,
        )
        ev_sig = extract_v5_signals(tel_stale, cyc.iloc[:1].reset_index(drop=True), cfg)
        sc = score_h3_branches(ev_sig, h3_fit)
        self.assertTrue(np.all(np.isnan(sc["h3_p4a_late_time"]["score"][0])))
        self.assertTrue(np.all(np.isnan(sc["h3_p4a_late_pprog"]["score"][0])))

    def test_pooled_median_and_replace_candidate_gates(self) -> None:
        cfg = load_v5_config()
        # Median of pooled [1, 1, 1, 1, 100] == 1.0, NOT median([1, 1, 100]) -> wait use [0,0,0,0,10,10]
        r1 = _dummy_metric_row("M1", fp_delta=-1, fp_rem_sc=1, deltas=[1.0, 1.0, 1.0, 1.0])
        r2 = _dummy_metric_row("M2", deltas=[10.0])
        p_ok = _pool_arm_rows([r1, r2], cfg, baseline_parity_ok=True)
        self.assertAlmostEqual(p_ok["median_earlier_vs_h0_s"], 1.0)
        self.assertTrue(p_ok["replace_candidate_eligible"])

        # Block frozen_diag mode.
        p_diag = _pool_arm_rows([_dummy_metric_row("M1", mode="frozen_diag", fp_delta=-1, fp_rem_sc=1)], cfg)
        self.assertFalse(p_diag["replace_candidate_eligible"])

        # Block parity failure.
        p_par = _pool_arm_rows([r1], cfg, baseline_parity_ok=False)
        self.assertFalse(p_par["replace_candidate_eligible"])

        # Block became_insufficient > 0 (even if FP dropped via unscorable).
        p_ins = _pool_arm_rows([_dummy_metric_row("M1", fp_delta=-1, fp_rem_unsc=1, became_insuff=1)], cfg)
        self.assertFalse(p_ins["replace_candidate_eligible"])

        # Block offline_late-only "gain".
        p_late = _pool_arm_rows([_dummy_metric_row("M1", gained_any=1, gained_ok=0)], cfg)
        self.assertFalse(p_late["replace_candidate_eligible"])

        # Block common_fp regression, cal_rank insufficient, and non-finite paired timestamp.
        self.assertFalse(_pool_arm_rows([_dummy_metric_row("M1", fp_delta=-1, fp_rem_sc=1, common_fp=2, common_h0_fp=1)], cfg)["replace_candidate_eligible"])
        self.assertFalse(_pool_arm_rows([_dummy_metric_row("M1", fp_delta=-1, fp_rem_sc=1, cal_ok=False)], cfg)["replace_candidate_eligible"])
        self.assertFalse(_pool_arm_rows([_dummy_metric_row("M1", fp_delta=-1, fp_rem_sc=1, paired_nf=1)], cfg)["replace_candidate_eligible"])


if __name__ == "__main__":
    unittest.main()
