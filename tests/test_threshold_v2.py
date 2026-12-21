"""Unit tests for Phase 4 Round 2 (E1) adaptive thresholding (threshold_v2)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.replay_v2 import (
    AdaptiveThresholdPolicy,
    FixedThresholdPolicy,
    RealTimeRouteAModel,
    ThresholdState,
    compute_whole_cycle_max_scores_v2,
    make_replay_v2_fixture,
    run_online_replay_v2,
)
from capsule_leak_pred.models.threshold_v2 import (
    E1ThresholdPolicy,
    assign_leak_events_from_starts,
    calibrate_h0_order_stat,
    load_threshold_v2_config,
    make_t0_policy_spec,
    make_t1_policy_spec,
    make_t2_policy_spec,
    make_threshold_policy,
    replay_cycle_score_stream,
    reproduce_v1_threshold_diagnostic,
    run_e1_replay_suite,
    stress_inject_consecutive_high_scores,
    stress_leave_one_cal_day_out,
    stress_remove_top_cal_scores,
)


class ThresholdV2Tests(unittest.TestCase):
    """Comprehensive synthetic tests for E1 adaptive thresholding and stress suites."""

    def test_config_and_protocol_contract(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "threshold_v2.yaml"
        self.assertTrue(cfg_path.exists())
        cfg = load_threshold_v2_config(cfg_path)
        self.assertEqual(int(cfg["defaults"]["min_cal_rank_n"]), 199)
        self.assertAlmostEqual(float(cfg["defaults"]["alpha"]), 0.005, places=9)
        self.assertEqual(int(cfg["defaults"]["window_w"]), 200)

        pol = make_threshold_policy(cfg)
        self.assertIsInstance(pol, AdaptiveThresholdPolicy)
        self.assertIsInstance(pol, E1ThresholdPolicy)
        ids = [p.policy_id for p in pol.list_policies()]
        self.assertEqual(
            ids,
            [
                "T0_fixed_h0",
                "T1_rolling_all_w200",
                "T2_quarantine_w200",
                "T2_quarantine_w50",
                "T2_quarantine_w100",
            ],
        )

        pol_all = make_threshold_policy(cfg, include_t1_sensitivity=True)
        ids_all = [p.policy_id for p in pol_all.list_policies()]
        self.assertIn("T1_rolling_all_w50", ids_all)
        self.assertIn("T1_rolling_all_w100", ids_all)

    def test_h0_order_stat_rank_guard_and_carryforward(self) -> None:
        pol = make_threshold_policy()
        t2_spec = make_t2_policy_spec(window_w=50)
        rng = np.random.default_rng(7)

        # Exactly 199 finite calibration samples -> ceil(0.995 * 200) = 199 <= 199 -> sufficient.
        cal_199 = rng.normal(1.0, 0.3, size=199)
        cal_199_with_nan = np.concatenate([cal_199, np.array([np.nan, np.inf])])
        thr, n_cal, rank, suff = calibrate_h0_order_stat(cal_199_with_nan, alpha=0.005, min_cal_rank_n=199)
        self.assertEqual(n_cal, 199)
        self.assertEqual(rank, 199)
        self.assertTrue(suff)
        self.assertAlmostEqual(thr, float(np.max(cal_199)), places=12)

        # Matches FixedThresholdPolicy bit-for-bit.
        fixed_pol = FixedThresholdPolicy()
        st_fixed = fixed_pol.init_state("CU109", "A_rt_r20", cal_199_with_nan, np.empty(0), "vkey_1", make_t0_policy_spec())
        st_e1_t0 = pol.init_state("CU109", "A_rt_r20", cal_199_with_nan, np.empty(0), "vkey_1", make_t0_policy_spec())
        self.assertAlmostEqual(st_fixed.h0_threshold, st_e1_t0.h0_threshold, places=12)
        self.assertEqual(st_fixed.h0_status, st_e1_t0.h0_status)

        # 198 finite samples -> insufficient even if init_history_scores has >= 50 values.
        cal_198 = cal_199[:198]
        hist_60 = rng.normal(1.0, 0.2, size=60)
        st_insuff = pol.init_state("CU109", "A_rt_r20", cal_198, hist_60, "vkey_1", t2_spec)
        self.assertFalse(st_insuff.h0_rank_sufficient)
        self.assertEqual(st_insuff.h0_status, "insufficient_calibration_samples")
        td_insuff = pol.get_threshold(st_insuff)
        self.assertEqual(td_insuff.status, "insufficient_calibration_samples")
        self.assertFalse(math.isfinite(td_insuff.threshold))

        # Valid same-version prior state carries forward H0; mismatched version/machine rejects.
        prior_ok = pol.init_state("CU109", "A_rt_r20", cal_199, hist_60, "vkey_1", t2_spec)
        prior_ok = ThresholdState(
            machine=prior_ok.machine,
            config_id=prior_ok.config_id,
            policy_spec=prior_ok.policy_spec,
            version_key=prior_ok.version_key,
            h0_threshold=prior_ok.h0_threshold,
            h0_cal_n=prior_ok.h0_cal_n,
            h0_cal_rank=prior_ok.h0_cal_rank,
            h0_rank_sufficient=prior_ok.h0_rank_sufficient,
            h0_status=prior_ok.h0_status,
            history_scores=prior_ok.history_scores,
            state_version=prior_ok.state_version,
            extra={"fold_id": 1},
        )
        st_cf = pol.init_state("CU109", "A_rt_r20", cal_198, hist_60[:10], "vkey_1", t2_spec, prior_valid_state=prior_ok)
        self.assertEqual(st_cf.h0_status, "carried_forward")
        self.assertEqual(st_cf.carried_from_fold_id, 1)
        self.assertAlmostEqual(st_cf.h0_threshold, prior_ok.h0_threshold, places=12)
        td_cf = pol.get_threshold(st_cf)
        self.assertEqual(td_cf.status, "carried_forward")
        self.assertAlmostEqual(td_cf.threshold, prior_ok.h0_threshold, places=12)

        # Version mismatch, machine mismatch, or unvalidated prior must NOT carry forward.
        st_bad_ver = pol.init_state("CU109", "A_rt_r20", cal_198, hist_60, "vkey_other", t2_spec, prior_valid_state=prior_ok)
        self.assertEqual(st_bad_ver.h0_status, "insufficient_calibration_samples")
        st_bad_mc = pol.init_state("CU119", "A_rt_r20", cal_198, hist_60, "vkey_1", t2_spec, prior_valid_state=prior_ok)
        self.assertEqual(st_bad_mc.h0_status, "insufficient_calibration_samples")
        st_bad_prior = pol.init_state("CU109", "A_rt_r20", cal_198, hist_60, "vkey_1", t2_spec, prior_valid_state=st_insuff)
        self.assertEqual(st_bad_prior.h0_status, "insufficient_calibration_samples")

    def test_exact_rolling_formula_warmup_quarantine_and_override(self) -> None:
        pol = make_threshold_policy()
        cal_scores = np.linspace(0.5, 2.0, 200)  # H0 = 2.0
        # 100-item history where median=1.5 and top 6 values are 40.9 -> Q95=40.9 -> H = 40.9 + (40.9 - 1.5) = 80.3
        hist_94 = np.linspace(0.8, 2.2, 94)
        # Force median of the 100-item combined array [hist_94, 6*40.9] cleanly:
        # Sorted positions 49 and 50 determine median. Set values near middle around 1.5.
        hist_94[45:55] = 1.5
        hist_100 = np.concatenate([hist_94, np.full(6, 40.9)])

        t2_w100 = make_t2_policy_spec(window_w=100)
        st = pol.init_state("CU412", "A_rt_r20", cal_scores, hist_100, "vk", t2_w100)
        td = pol.get_threshold(st)
        self.assertEqual(td.status, "adaptive_active")
        self.assertAlmostEqual(td.rolling_median, 1.5, places=12)
        self.assertAlmostEqual(td.rolling_q_upper, 40.9, places=12)
        self.assertAlmostEqual(td.threshold, 80.3, places=10)

        # Warmup (< W) falls back to H0 and activates once W scorable non-quarantined cycles arrive.
        t2_w5 = make_t2_policy_spec(window_w=5)
        st_w = pol.init_state("CU109", "A_rt_r20", cal_scores, np.array([1.0, np.nan, 1.2]), "vk", t2_w5)
        self.assertEqual(len(st_w.history_scores), 2)
        td_w = pol.get_threshold(st_w)
        self.assertEqual(td_w.status, "warmup_h0")
        self.assertAlmostEqual(td_w.threshold, 2.0, places=12)

        # Alarm cycle quarantined under T2, unscorable skipped, normal admitted.
        st_w = pol.update(st_w, 5.0, True, True, cycle_idx=1)
        self.assertEqual(len(st_w.history_scores), 2)
        self.assertEqual(st_w.quarantined_alarm_count, 1)
        st_w = pol.update(st_w, float("nan"), False, False, cycle_idx=2)
        self.assertEqual(len(st_w.history_scores), 2)
        self.assertEqual(st_w.quarantined_unscorable_count, 1)
        for idx, val in enumerate([1.4, 3.0, 3.2], start=3):
            st_w = pol.update(st_w, val, True, False, cycle_idx=idx)
        self.assertEqual(len(st_w.history_scores), 5)
        td_active = pol.get_threshold(st_w)
        self.assertEqual(td_active.status, "adaptive_active")
        expected_arr = np.array([1.0, 1.2, 1.4, 3.0, 3.2])
        exp_m = float(np.median(expected_arr))
        exp_q = float(np.quantile(expected_arr, 0.95, method="linear"))
        self.assertAlmostEqual(td_active.threshold, max(2.0, exp_q + (exp_q - exp_m)), places=12)

        # T1 admits scorable alarm cycle, skips unscorable; quarantine_override works cleanly.
        t1_w5 = make_t1_policy_spec(window_w=5)
        st_t1 = pol.init_state("CU109", "A_rt_r20", cal_scores, np.array([1.0, 1.1, 1.2, 1.3, 1.4]), "vk", t1_w5)
        st_t1 = pol.update(st_t1, 9.0, True, True, cycle_idx=10)
        self.assertEqual(st_t1.history_scores[-1], 9.0)
        self.assertEqual(st_t1.admitted_count, 1)
        st_t1_ovr = pol.update(st_t1, 12.0, True, True, cycle_idx=11, quarantine_override=True)
        self.assertEqual(st_t1_ovr.history_scores[-1], 9.0)
        self.assertEqual(st_t1_ovr.quarantined_alarm_count, 1)
        st_t1_nan = pol.update(st_t1_ovr, float("nan"), True, False, cycle_idx=12)
        self.assertEqual(st_t1_nan.history_scores[-1], 9.0)
        self.assertEqual(st_t1_nan.quarantined_unscorable_count, 1)

    def test_online_replay_v2_parity_and_label_future_invariance(self) -> None:
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        pol = make_threshold_policy()
        rt_model = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        rt_cfg = rt_model.list_configs()[0]

        suite = run_e1_replay_suite(
            fx.fit_input,
            fx.cal_input,
            fx.eval_input,
            fx.cfg,
            model=rt_model,
            config=rt_cfg,
            include_stress_tests=False,
            y_eval=fx.y_eval,
            event_ids_eval=fx.event_ids_full[fx.eval_mask],
            is_first_eval=fx.is_first_tire_full[fx.eval_mask],
        )
        self.assertEqual(len(suite["metrics"]), 5)

        # Verify bit-for-bit parity between run_online_replay_v2 and replay_cycle_score_stream for T2_quarantine_w200.
        t2_spec = pol.get_policy("T2_quarantine_w200")
        r_t2 = suite["replay_results"][t2_spec.policy_id]
        fit_sc = rt_model.score(fx.fit_input, r_t2["fit_result"])
        cal_sc = rt_model.score(fx.cal_input, r_t2["fit_result"])
        scales = r_t2["calibration"].branch_scales

        tr_max = compute_whole_cycle_max_scores_v2(fit_sc, fx.fit_input, scales)
        cal_max = compute_whole_cycle_max_scores_v2(cal_sc, fx.cal_input, scales)
        hist_init = np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])

        dec_t2 = r_t2["decisions"]
        stream_t2 = replay_cycle_score_stream(
            machine="CU109",
            config_id=rt_cfg.config_id,
            cal_scores=cal_max,
            init_history_scores=hist_init,
            eval_scores=dec_t2.max_score,
            policy_spec=t2_spec,
            policy=pol,
            version_key=r_t2["calibration"].version_key,
            eval_scorable=dec_t2.scorable,
            eval_cycle_idx=dec_t2.cycle_idx,
        )
        self.assertTrue(np.allclose(dec_t2.thresholds, stream_t2["thresholds"], equal_nan=True))
        self.assertTrue(np.array_equal(dec_t2.alarm, stream_t2["alarm"]))
        self.assertTrue(np.array_equal(dec_t2.scorable, stream_t2["scorable"]))

        # Verify cal-only init_history mode (for E5 learned models).
        out_cal_only = run_online_replay_v2(
            fx.fit_input,
            fx.cal_input,
            fx.eval_input,
            rt_model,
            rt_cfg,
            fx.cfg,
            threshold_policy=pol,
            threshold_spec=t2_spec,
            init_history_scores=cal_max[np.isfinite(cal_max)],
        )
        self.assertEqual(
            out_cal_only["threshold_timeline"]["history_len"].iloc[0],
            min(200, int(np.sum(np.isfinite(cal_max)))),
        )

        # Future score corruption invariance: changing scores after prefix k leaves [0..k] identical.
        k = 20
        corrupted_eval = dec_t2.max_score.copy()
        corrupted_eval[k + 1 :] = 999.0
        stream_corrupt = replay_cycle_score_stream(
            machine="CU109",
            config_id=rt_cfg.config_id,
            cal_scores=cal_max,
            init_history_scores=hist_init,
            eval_scores=corrupted_eval,
            policy_spec=t2_spec,
            policy=pol,
            version_key=r_t2["calibration"].version_key,
            eval_scorable=dec_t2.scorable,
            eval_cycle_idx=dec_t2.cycle_idx,
        )
        self.assertTrue(np.allclose(stream_t2["thresholds"][: k + 1], stream_corrupt["thresholds"][: k + 1], equal_nan=True))
        self.assertTrue(np.array_equal(stream_t2["alarm"][: k + 1], stream_corrupt["alarm"][: k + 1]))

    def test_v1_diagnostic_reproduction_and_label_mutation_invariance(self) -> None:
        rng = np.random.default_rng(123)
        rows: list[dict[str, object]] = []
        cid_counter = 0

        for mc in ("CU109", "CU119", "CU308", "CU412"):
            # Days 0..2 (fit=60), Days 3..5 (cal=210), Days 6..39 (eval=160)
            n_fit, n_cal, n_eval = 60, 210, 160
            days = np.concatenate(
                [
                    np.repeat([0, 1, 2], n_fit // 3),
                    np.repeat([3, 4, 5], n_cal // 3),
                    np.linspace(6, 39, n_eval, dtype=np.int64),
                ]
            )
            n_tot = len(days)
            starts = np.arange(n_tot, dtype=np.int64) * 900 + 100
            scores = np.abs(rng.normal(1.2, 0.45, size=n_tot))
            y = np.zeros(n_tot, dtype=np.int64)

            if mc == "CU119":
                # Recent warm normal fluctuation (9 cycles = 4.5% of W=200, 9% of W=100, 18% of W=50)
                # lifts short W=50/100 thresholds above 8.0 C, while W=200 and H0 (6.7 C) stay below 8.0 C.
                cal_idx = np.flatnonzero((days >= 3) & (days < 6))
                scores[cal_idx[0]] = 6.7  # H0 = 6.7
                eval_idx = np.flatnonzero(days >= 6)
                scores[eval_idx[25:34]] = 4.8  # normal warm fluctuations (< H0=6.7)
                scores[eval_idx[40]] = 8.0  # first tire with 8.0 C
                y[eval_idx[40]] = 1
                starts[eval_idx[40]] += 30000
            elif mc == "CU412":
                # Shift after day >= 33
                post_idx = np.flatnonzero(days >= 33)
                scores[post_idx] = rng.normal(4.5, 0.8, size=len(post_idx))
                y[post_idx[-5]] = 1
                starts[post_idx[-5]] += 30000
            else:
                eval_idx = np.flatnonzero(days >= 6)
                scores[eval_idx[20]] = 10.5
                y[eval_idx[20]] = 1
                starts[eval_idx[20]] += 30000

            # Include one unscorable NaN and one O/ cycle in eval
            eval_idx = np.flatnonzero(days >= 6)
            scores[eval_idx[2]] = np.nan
            y[eval_idx[3]] = -1

            for i in range(n_tot):
                rows.append(
                    {
                        "machine": mc,
                        "cycle_idx": cid_counter,
                        "start_sec": int(starts[i]),
                        "day": int(days[i]),
                        "p4a_r20_max_c": float(scores[i]),
                        "y": int(y[i]),
                    }
                )
                cid_counter += 1

        audit_df = pd.DataFrame(rows)
        diag_orig = reproduce_v1_threshold_diagnostic(audit_df)

        # Permuting/deleting future labels must leave threshold timelines identical.
        audit_zero = audit_df.copy()
        audit_zero.loc[audit_zero["day"] >= 6, "y"] = 0
        diag_zero = reproduce_v1_threshold_diagnostic(audit_zero)
        self.assertTrue(
            np.allclose(
                diag_orig["timelines"]["threshold"].to_numpy(dtype=np.float64),
                diag_zero["timelines"]["threshold"].to_numpy(dtype=np.float64),
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                diag_orig["timelines"]["alarm"].to_numpy(dtype=bool),
                diag_zero["timelines"]["alarm"].to_numpy(dtype=bool),
            )
        )

        # Verify CU119 8.0 C first tire is hit by T0 and T2_w200, and blocked by short W=50/100 windows.
        pm = diag_orig["per_machine"]
        cu119_t0 = pm[(pm["machine"] == "CU119") & (pm["policy_id"] == "T0_fixed_h0")].iloc[0]
        cu119_w200 = pm[(pm["machine"] == "CU119") & (pm["policy_id"] == "T2_quarantine_w200")].iloc[0]
        cu119_w100 = pm[(pm["machine"] == "CU119") & (pm["policy_id"] == "T2_quarantine_w100")].iloc[0]
        cu119_w50 = pm[(pm["machine"] == "CU119") & (pm["policy_id"] == "T2_quarantine_w50")].iloc[0]
        self.assertEqual(int(cu119_t0["first_hit"]), 1)
        self.assertEqual(int(cu119_w200["first_hit"]), 1)
        self.assertEqual(int(cu119_w100["first_hit"]), 0)
        self.assertEqual(int(cu119_w50["first_hit"]), 0)
        self.assertGreaterEqual(int(cu119_w50["blocked_first_tires_n"]), 1)

        blk = diag_orig["blocked_first_tires"]
        cu119_blk = blk[(blk["machine"] == "CU119") & (blk["policy_id"] == "T2_quarantine_w50")]
        self.assertFalse(cu119_blk.empty)
        self.assertAlmostEqual(float(cu119_blk.iloc[0]["score"]), 8.0, places=6)

        # Verify CU412 shift columns populated
        sh = diag_orig["shift_machine"]
        self.assertIn("post_shift_fp_per_1000", sh.columns)
        self.assertFalse(diag_orig["pooled_dev"].empty)

    def test_stress_remove_top_cal_and_leave_one_day_out(self) -> None:
        rng = np.random.default_rng(99)
        t0_spec = make_t0_policy_spec()
        t2_spec = make_t2_policy_spec(window_w=100)

        # Case A: n_cal = 300 across 3 days (100/day) so leaving 1 day leaves 200 >= 199.
        cal_300 = rng.normal(1.2, 0.3, size=300)
        cal_300[50] = 6.0
        cal_300[150] = 4.5
        cal_300[250] = 3.2
        cal_days_300 = np.repeat([3, 4, 5], 100)
        fit_hist = rng.normal(1.2, 0.3, size=50)
        eval_scores = rng.normal(1.2, 0.3, size=80)
        eval_scores[20] = 5.0  # normal outlier FP when top cal removed
        eval_scores[40] = 7.0  # first tire
        y_ev = np.zeros(80, dtype=np.int64)
        y_ev[40] = 1
        starts_ev = np.arange(80, dtype=np.int64) * 900
        ev_ids, is_first, _ = assign_leak_events_from_starts(starts_ev, y_ev)

        res_topk = stress_remove_top_cal_scores(
            "CU109",
            "A_rt_r20",
            cal_300,
            eval_scores,
            t0_spec,
            fit_history_scores=fit_hist,
            remove_top_k=(0, 1, 2, 3),
            y_eval=y_ev,
            event_ids_eval=ev_ids,
            is_first_eval=is_first,
        )
        sum_k = res_topk["summary"]
        self.assertEqual(len(sum_k), 4)
        self.assertAlmostEqual(float(sum_k.loc[sum_k["remove_k"] == 0, "h0_threshold"].iloc[0]), 6.0, places=9)
        self.assertAlmostEqual(float(sum_k.loc[sum_k["remove_k"] == 1, "h0_threshold"].iloc[0]), 4.5, places=9)
        self.assertEqual(int(sum_k.loc[sum_k["remove_k"] == 0, "fp"].iloc[0]), 0)
        self.assertGreaterEqual(int(sum_k.loc[sum_k["remove_k"] == 1, "fp"].iloc[0]), 1)

        res_lodo = stress_leave_one_cal_day_out(
            "CU109",
            "A_rt_r20",
            cal_300,
            cal_days_300,
            eval_scores,
            t2_spec,
            fit_history_scores=fit_hist,
            y_eval=y_ev,
            event_ids_eval=ev_ids,
            is_first_eval=is_first,
        )
        sum_d = res_lodo["summary"]
        self.assertEqual(list(sum_d["left_out_day"]), ["none", "3", "4", "5"])
        self.assertTrue(bool((sum_d["h0_status"] == "calibrated").all()))
        self.assertAlmostEqual(float(sum_d.loc[sum_d["left_out_day"] == "3", "h0_threshold"].iloc[0]), 4.5, places=9)

        # Case B: n_cal = 205 across 3 days -> leaving 1 day leaves < 199 -> insufficient_calibration_samples.
        cal_205 = rng.normal(1.2, 0.3, size=205)
        cal_days_205 = np.concatenate([np.full(70, 3), np.full(70, 4), np.full(65, 5)])
        res_lodo_small = stress_leave_one_cal_day_out(
            "CU109",
            "A_rt_r20",
            cal_205,
            cal_days_205,
            eval_scores,
            t2_spec,
            y_eval=y_ev,
            event_ids_eval=ev_ids,
            is_first_eval=is_first,
        )
        sum_small = res_lodo_small["summary"]
        self.assertEqual(sum_small.loc[sum_small["left_out_day"] == "none", "h0_status"].iloc[0], "calibrated")
        self.assertEqual(sum_small.loc[sum_small["left_out_day"] == "3", "h0_status"].iloc[0], "insufficient_calibration_samples")
        self.assertFalse(math.isfinite(float(sum_small.loc[sum_small["left_out_day"] == "3", "h0_threshold"].iloc[0])))

    def test_stress_inject_consecutive_high_scores_contamination_and_recovery(self) -> None:
        rng = np.random.default_rng(2026)
        cal_scores = np.concatenate([rng.normal(1.2, 0.25, size=209), np.array([4.8])])
        init_hist = np.full(100, 1.5, dtype=np.float64)
        init_hist[-10:] = np.linspace(1.8, 3.0, 10)

        # 160 normal cycles + 1 leak first tire at index 10 with score 15.0 (well above H0=4.8, below poisoned H~80.3)
        eval_scores = rng.normal(1.4, 0.2, size=160)
        eval_scores[10] = 15.0
        y_eval = np.zeros(160, dtype=np.int64)
        y_eval[10] = 1
        starts_ev = np.arange(160, dtype=np.int64) * 900
        ev_ids, is_first, _ = assign_leak_events_from_starts(starts_ev, y_eval)

        t1_w100 = make_t1_policy_spec(window_w=100)
        t2_w100 = make_t2_policy_spec(window_w=100)

        # Under T1: burst=6 saturates Q95=40.9 -> H=80.3, misses real leak at idx 10, then recovers once evicted.
        res_t1 = stress_inject_consecutive_high_scores(
            "CU412",
            "A_rt_r20",
            cal_scores,
            init_hist,
            eval_scores,
            t1_w100,
            burst_lengths=(1, 5, 6),
            injected_score=40.9,
            inject_pos=0,
            y_eval=y_eval,
            event_ids_eval=ev_ids,
            is_first_eval=is_first,
        )
        s_t1 = res_t1["summary"]
        row_b6 = s_t1[s_t1["burst_len"] == 6].iloc[0]
        self.assertEqual(int(row_b6["admitted_injected_n"]), 6)
        self.assertEqual(int(row_b6["quarantined_injected_n"]), 0)
        tl_b6 = res_t1["runs_by_burst"][6]["timeline"]
        first_real_after_inj = tl_b6.loc[~tl_b6["is_injected"]].iloc[0]
        self.assertAlmostEqual(float(first_real_after_inj["threshold"]), 80.3, places=6)
        self.assertGreaterEqual(float(row_b6["peak_post_inject_threshold"]), 80.3 - 1e-6)
        self.assertGreater(float(row_b6["threshold_jump"]), 70.0)
        # Real first tire at index 10 is missed due to poisoned threshold, and injected 6 high scores are NOT counted as real detections.
        self.assertEqual(int(row_b6["first_hit"]), 0)
        self.assertEqual(int(row_b6["first_tires"]), 1)
        self.assertEqual(int(row_b6["positive"]), 1)
        self.assertEqual(int(row_b6["scorable"]), 159)
        self.assertEqual(row_b6["lost_vs_baseline_first_event_ids"], "1")
        self.assertTrue(bool(row_b6["full_eviction_within_eval"]))
        self.assertEqual(int(row_b6["admitted_cycles_to_full_eviction"]), 100)
        self.assertTrue(bool(row_b6["recovered_threshold_within_eval"]))
        self.assertEqual(int(row_b6["injected_remaining_at_end"]), 0)

        # Under T2: all 1, 5, 6 injected high scores trigger alarm and are quarantined -> zero contamination.
        res_t2 = stress_inject_consecutive_high_scores(
            "CU412",
            "A_rt_r20",
            cal_scores,
            init_hist,
            eval_scores,
            t2_w100,
            burst_lengths=(1, 5, 6),
            injected_score=40.9,
            inject_pos=0,
            y_eval=y_eval,
            event_ids_eval=ev_ids,
            is_first_eval=is_first,
        )
        s_t2 = res_t2["summary"]
        for b in (1, 5, 6):
            rb = s_t2[s_t2["burst_len"] == b].iloc[0]
            self.assertEqual(int(rb["admitted_injected_n"]), 0)
            self.assertEqual(int(rb["quarantined_injected_n"]), b)
            self.assertAlmostEqual(float(rb["threshold_jump"]), 0.0, places=12)
            self.assertEqual(int(rb["first_hit"]), 1)
            self.assertEqual(int(rb["eval_cycles_to_threshold_recovery"]), 0)
            self.assertEqual(int(rb["eval_cycles_to_full_eviction"]), 0)

    def test_end_to_end_e1_suite_with_stress_on_fixture(self) -> None:
        fx = make_replay_v2_fixture(machine="CU308", sparse_temp=True, seed=42)
        out = run_e1_replay_suite(
            fx.fit_input,
            fx.cal_input,
            fx.eval_input,
            fx.cfg,
            include_stress_tests=True,
            y_eval=fx.y_eval,
            event_ids_eval=fx.event_ids_full[fx.eval_mask],
            is_first_eval=fx.is_first_tire_full[fx.eval_mask],
        )
        self.assertEqual(len(out["metrics"]), 5)
        self.assertIn("remove_top_cal_scores", out["stress_tests"])
        self.assertIn("leave_one_cal_day_out", out["stress_tests"])
        self.assertIn("inject_consecutive_high_scores", out["stress_tests"])
        self.assertFalse(out["stress_tests"]["remove_top_cal_scores"].empty)
        self.assertFalse(out["stress_tests"]["leave_one_cal_day_out"].empty)
        self.assertFalse(out["stress_tests"]["inject_consecutive_high_scores"].empty)


if __name__ == "__main__":
    unittest.main()
