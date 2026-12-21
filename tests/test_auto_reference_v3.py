"""Zero-real-data unit and contract tests for Round 3 (v3) Group B (auto_reference_v3)."""

from __future__ import annotations

import ast
import copy
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.transfer_v3 import (
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    AutoReferencePolicyV3,
    AutoRefStateV3,
    BaselineG1FixedPolicyV3,
    RealTimeRouteAModelV3,
    SourceReferenceSummaryV3,
    TargetHistorySeedV3,
    make_f1_synthetic_fold_fixture,
    run_transfer_replay_v3,
    verify_future_batch_and_label_invariance,
    verify_interleaved_state_isolation,
    verify_restart_resume_invariance,
    verify_stranger_id_invariance,
    verify_zero_history_target_isolation,
)
from capsule_leak_pred.models.auto_reference_v3 import (
    V3AutoReferencePolicy,
    build_source_reference_summary_v3,
    build_target_history_seed_v3,
    fit_single_source_g0_priors,
    load_auto_reference_v3_config,
    make_auto_reference_policy,
    run_auto_ref_stress_suite_v3,
)

try:
    from capsule_leak_pred.evaluation.onboarding_v3 import (
        run_capacity_benchmark_v3,
        run_onboarding_audit_v3,
        run_z2_onboarding_sensitivity,
    )

    HAS_ONBOARDING_V3 = True
except ImportError:
    HAS_ONBOARDING_V3 = False


class AutoReferenceV3Tests(unittest.TestCase):
    """Comprehensive synthetic unit, mathematical, and invariance tests for G0-G3 policies."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_path = ROOT / "configs" / "auto_reference_v3.yaml"
        cls.cfg = load_auto_reference_v3_config(cls.cfg_path)
        cls.policy = make_auto_reference_policy(cls.cfg)
        cls.world = make_f1_synthetic_fold_fixture(seed=42)
        cls.fx = cls.world.fixtures[cls.world.target_key]
        cls.scorer = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cls.scorer_cfg = cls.scorer.list_configs()[0]

    def test_config_protocol_and_dependency_isolation(self) -> None:
        self.assertTrue(self.cfg_path.exists())
        self.assertIsInstance(self.policy, AutoReferencePolicyV3)
        self.assertIsInstance(self.policy, V3AutoReferencePolicy)

        spec_ids = [s.policy_id for s in self.policy.list_specs()]
        self.assertEqual(
            spec_ids,
            [
                "G0_source_frozen",
                "G1_local_T0",
                "G1_local_T2",
                "G2_shared_blend",
                "G3_shared_to_local_T2",
            ],
        )

        # Also verify compatibility when transfer_v3.yaml dict is passed directly.
        pol_from_tr = make_auto_reference_policy(self.world.transfer_cfg)
        self.assertEqual([s.policy_id for s in pol_from_tr.list_specs()], spec_ids)

        # Static AST verification: unidirectional dependency & no machine ID hardcoding.
        src_path = ROOT / "src" / "capsule_leak_pred" / "models" / "auto_reference_v3.py"
        src_text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        forbidden_mods = {"compensation_v3", "onboarding_v3", "sequence_v3"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for fm in forbidden_mods:
                    self.assertNotIn(fm, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for fm in forbidden_mods:
                        self.assertNotIn(fm, alias.name)
        for mc in ("CU109", "CU119", "CU308", "CU410", "CU412", "CUG02"):
            self.assertNotIn(mc, src_text)

    def test_g0_source_prior_and_single_source_diagnostic(self) -> None:
        g0_spec = self.policy.get_spec("G0_source_frozen")
        prior = self.policy.fit_source_prior(self.world.source_summaries_a_rt, g0_spec)
        self.assertTrue(prior.applicable)
        self.assertEqual(len(prior.per_source_thresholds), 2)
        self.assertAlmostEqual(
            prior.prior_raw_threshold,
            max(prior.per_source_thresholds.values()),
            places=12,
        )

        # Single-source negative-transfer diagnostic helper.
        per_src = fit_single_source_g0_priors(self.world.source_summaries_a_rt, self.policy, g0_spec)
        self.assertEqual(set(per_src.keys()), set(self.world.source_keys))
        for sk, sp_prior in per_src.items():
            self.assertTrue(sp_prior.applicable)
            self.assertAlmostEqual(
                sp_prior.prior_raw_threshold,
                prior.per_source_thresholds[sk],
                places=12,
            )

        # Helper builders produce valid label-free SourceReferenceSummaryV3 & TargetHistorySeedV3.
        src_sum = build_source_reference_summary_v3(
            self.fx.fit_input, self.fx.cal_input, self.scorer, self.scorer_cfg
        )
        self.assertEqual(src_sum.source_key, self.fx.state_key)
        self.assertGreaterEqual(src_sum.fit_resolution_floor, 0.05)

        tgt_seed = build_target_history_seed_v3(
            self.fx.fit_input, self.fx.cal_input, self.scorer, self.scorer_cfg
        )
        self.assertEqual(len(tgt_seed.cal_scores), self.fx.cal_input.n_cycles)

        # G0 never updates during replay.
        st = self.policy.init_target_state("M_G0", self.scorer_cfg.config_id, g0_spec, prior=prior, scenario="Z")
        dec0 = self.policy.get_threshold(st)
        self.assertTrue(dec0.ready)
        self.assertEqual(dec0.active_mode, "source_only")
        self.assertAlmostEqual(dec0.threshold, prior.prior_raw_threshold, places=12)
        st1, rec1 = self.policy.update_after_cycle(
            st, cycle_idx=1, day=6, start_sec=100.0, cycle_score=2.0, scorable=True, alarm=False
        )
        self.assertFalse(rec1.admitted_to_update_queue)
        self.assertEqual(len(st1.update_queue), 0)
        self.assertAlmostEqual(self.policy.get_threshold(st1).threshold, prior.prior_raw_threshold, places=12)

    def test_g1_t0_parity_and_g1_t2_exact_formula(self) -> None:
        ref_pol = BaselineG1FixedPolicyV3()
        ref_spec = ref_pol.list_specs()[0]
        g1_t0 = self.policy.get_spec("G1_local_T0")
        g1_t2 = self.policy.get_spec("G1_local_T2")

        res_ref = run_transfer_replay_v3(
            self.world.target_h_input,
            self.scorer,
            self.scorer_cfg,
            ref_pol,
            ref_spec,
            target_history=self.world.target_h_history,
            scenario="H",
        )
        res_g1_t0 = run_transfer_replay_v3(
            self.world.target_h_input,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            g1_t0,
            target_history=self.world.target_h_history,
            scenario="H",
        )
        self.assertTrue(np.array_equal(res_ref.decisions.alarm, res_g1_t0.decisions.alarm))
        self.assertTrue(np.allclose(res_ref.decisions.thresholds, res_g1_t0.decisions.thresholds, equal_nan=True))

        # Verify exact G1-T2 formula max(H0, Q95 + (Q95 - M)) and quarantine semantics.
        rng = np.random.default_rng(77)
        cal_arr = np.linspace(0.5, 2.0, 200)  # H0 = 2.0
        hist_94 = np.linspace(0.8, 2.2, 94)
        hist_94[45:55] = 1.5
        fit_hist = np.concatenate([hist_94, np.full(6, 40.9)])
        seed_h = TargetHistorySeedV3(
            fit_scores=fit_hist,
            cal_scores=cal_arr,
            fit_days=np.zeros(len(fit_hist), dtype=np.int64),
            cal_days=np.full(len(cal_arr), 3, dtype=np.int64),
            fit_resolution_floor=0.05,
        )
        # With cal_only config, initial queue has cal_arr (200 items -> Q95+Q95-M).
        st_learned = self.policy.init_target_state(
            "SYN_L", "D_temp_pc3_joint", g1_t2, target_history=seed_h, scenario="H"
        )
        dec_learned = self.policy.get_threshold(st_learned)
        self.assertTrue(dec_learned.ready)
        self.assertEqual(dec_learned.active_mode, "local_t2")
        exp_m = float(np.median(cal_arr))
        exp_q = float(np.quantile(cal_arr, 0.95, method="linear"))
        self.assertAlmostEqual(dec_learned.threshold, max(2.0, exp_q + (exp_q - exp_m)), places=12)

        # Warmup (<W) in G1-T2 falls back to H0, quarantines alarms/unscorable/switches, activates at W.
        small_w_pol = make_auto_reference_policy({"rolling_window_w": 5})
        g1_t2_w5 = small_w_pol.get_spec("G1_local_T2")
        seed_small = TargetHistorySeedV3(
            fit_scores=np.empty(0, dtype=np.float64),
            cal_scores=np.linspace(0.5, 2.0, 200),
            fit_days=np.zeros(0, dtype=np.int64),
            cal_days=np.full(200, 3, dtype=np.int64),
            fit_resolution_floor=0.05,
        )
        # Build explicit warmup state with 2-item queue (<5) to verify H0 warmup -> active transition.
        st_wu = small_w_pol.init_target_state("SYN_WU", "A_rt_r20", g1_t2_w5, target_history=seed_small, scenario="H")
        st_wu = AutoRefStateV3(
            state_key=st_wu.state_key,
            config_id=st_wu.config_id,
            spec=st_wu.spec,
            prior=st_wu.prior,
            scenario=st_wu.scenario,
            active_mode=st_wu.active_mode,
            ready=st_wu.ready,
            ref_version=st_wu.ref_version,
            local_fit_scores=st_wu.local_fit_scores,
            local_cal_scores=st_wu.local_cal_scores,
            update_queue=(1.0, 1.2),
            bootstrap_queue=(1.0, 1.2),
            local_h0_threshold=st_wu.local_h0_threshold,
            local_h0_cal_n=st_wu.local_h0_cal_n,
            local_ready=st_wu.local_ready,
            extra=dict(st_wu.extra),
        )
        dec_wu = small_w_pol.get_threshold(st_wu)
        self.assertEqual(dec_wu.reason, "local_t2_warmup_h0")
        self.assertAlmostEqual(dec_wu.threshold, 2.0, places=12)

        # Alarm, unscorable, and suspected_switch must all be quarantined from update_queue.
        st_wu, r_al = small_w_pol.update_after_cycle(
            st_wu, cycle_idx=1, day=6, start_sec=100.0, cycle_score=8.0, scorable=True, alarm=True
        )
        st_wu, r_un = small_w_pol.update_after_cycle(
            st_wu, cycle_idx=2, day=6, start_sec=200.0, cycle_score=float("nan"), scorable=False, alarm=False, quality_valid=False
        )
        st_wu, r_sw = small_w_pol.update_after_cycle(
            st_wu, cycle_idx=3, day=6, start_sec=300.0, cycle_score=1.3, scorable=True, alarm=False, suspected_switch=True
        )
        self.assertFalse(r_al.admitted_to_update_queue)
        self.assertFalse(r_un.admitted_to_update_queue)
        self.assertFalse(r_sw.admitted_to_update_queue)
        self.assertEqual(len(st_wu.update_queue), 2)

        for cid, val in enumerate([1.4, 3.0, 3.2], start=4):
            st_wu, r_ok = small_w_pol.update_after_cycle(
                st_wu, cycle_idx=cid, day=6, start_sec=400.0 + cid * 100.0, cycle_score=float(val), scorable=True, alarm=False
            )
            self.assertTrue(r_ok.admitted_to_update_queue)
        dec_act = small_w_pol.get_threshold(st_wu)
        exp_arr = np.array([1.0, 1.2, 1.4, 3.0, 3.2])
        exp_thr = max(2.0, float(np.quantile(exp_arr, 0.95)) + (float(np.quantile(exp_arr, 0.95)) - float(np.median(exp_arr))))
        self.assertAlmostEqual(dec_act.threshold, exp_thr, places=12)
        del rng

    def test_g2_exact_blending_and_no_reliable_scale_guard(self) -> None:
        g2_spec = self.policy.get_spec("G2_shared_blend")

        # Construct two sources with exact known fit median & scale.
        rng = np.random.default_rng(101)
        s1_fit = np.concatenate([np.full(10, 0.0), np.full(10, 1.0), np.full(10, 2.0), np.full(10, 3.0)])
        s2_fit = np.concatenate([np.full(10, 2.0), np.full(10, 4.0), np.full(10, 6.0), np.full(10, 8.0)])
        s1_cal = np.linspace(0.5, 4.0, 200)
        s2_cal = np.linspace(1.0, 7.0, 200)
        summaries = [
            SourceReferenceSummaryV3("S1", s1_fit, s1_cal, fit_resolution_floor=0.05),
            SourceReferenceSummaryV3("S2", s2_fit, s2_cal, fit_resolution_floor=0.05),
        ]
        prior = self.policy.fit_source_prior(summaries, g2_spec)
        self.assertTrue(prior.applicable)

        m1, iqr1 = float(np.median(s1_fit)), float(np.quantile(s1_fit, 0.75) - np.quantile(s1_fit, 0.25))
        m2, iqr2 = float(np.median(s2_fit)), float(np.quantile(s2_fit, 0.75) - np.quantile(s2_fit, 0.25))
        scl1, scl2 = iqr1 / 1.349, iqr2 / 1.349
        self.assertAlmostEqual(prior.prior_median, 0.5 * (m1 + m2), places=12)
        self.assertAlmostEqual(prior.prior_scale, 0.5 * (scl1 + scl2), places=12)

        # Target starts in Z: n < 20 strictly uses source prior (w = 0.0).
        st = self.policy.init_target_state("SYN_G2", "A_rt_r20", g2_spec, prior=prior, scenario="Z")
        t_vals = rng.normal(5.0, 1.2, size=25)
        for i in range(19):
            d_i = self.policy.get_threshold(st)
            self.assertEqual(d_i.active_mode, "source_only")
            self.assertAlmostEqual(d_i.blend_weight_w, 0.0, places=12)
            self.assertAlmostEqual(
                d_i.threshold,
                prior.prior_median + prior.prior_std_threshold_h * prior.prior_scale,
                places=12,
            )
            st, _ = self.policy.update_after_cycle(
                st, cycle_idx=i, day=6, start_sec=float(i * 900), cycle_score=float(t_vals[i]), scorable=True, alarm=False
            )

        # Cycle 20 (n=19 before cycle -> still source_only); after cycle 20 -> n=20 -> blended!
        d_19 = self.policy.get_threshold(st)
        self.assertEqual(d_19.active_mode, "source_only")
        st, rec_20 = self.policy.update_after_cycle(
            st, cycle_idx=19, day=6, start_sec=19 * 900.0, cycle_score=float(t_vals[19]), scorable=True, alarm=False
        )
        self.assertTrue(rec_20.switched_between_cycles)
        self.assertEqual(rec_20.active_mode_after, "blended")

        d_20 = self.policy.get_threshold(st)
        self.assertEqual(d_20.status, "blended_active")
        w_exp = 20.0 / (20.0 + 50.0)
        arr20 = t_vals[:20]
        m_loc = float(np.median(arr20))
        s_loc = max((float(np.quantile(arr20, 0.75) - np.quantile(arr20, 0.25))) / 1.349, prior.resolution_floor)
        m_mix = (1.0 - w_exp) * prior.prior_median + w_exp * m_loc
        s_mix = (1.0 - w_exp) * prior.prior_scale + w_exp * s_loc
        self.assertAlmostEqual(d_20.blend_weight_w, w_exp, places=12)
        self.assertAlmostEqual(d_20.threshold, m_mix + prior.prior_std_threshold_h * s_mix, places=12)

        # No reliable scale guard: constant fit scores with floor=0.0 must yield applicable=False & not ready.
        bad_src = [
            SourceReferenceSummaryV3("BAD_1", np.ones(20), np.ones(205), fit_resolution_floor=0.0),
            SourceReferenceSummaryV3("BAD_2", np.ones(20), np.ones(205), fit_resolution_floor=0.0),
        ]
        bad_prior = self.policy.fit_source_prior(bad_src, g2_spec)
        self.assertFalse(bad_prior.applicable)
        self.assertEqual(bad_prior.reason, "no_reliable_scale")
        st_bad = self.policy.init_target_state("SYN_BAD", "A_rt_r20", g2_spec, prior=bad_prior, scenario="Z")
        dec_bad = self.policy.get_threshold(st_bad)
        self.assertFalse(dec_bad.ready)
        self.assertEqual(dec_bad.status, "no_reliable_scale")
        self.assertFalse(math.isfinite(dec_bad.threshold))

    def test_g1_waiting_to_active_and_g3_mismatch_dual_queue_resilience(self) -> None:
        # Build a 320-cycle stream across days 6..15 (32 cycles/day):
        # Days 6, 7, 8 (96 cycles) -> local fit; Days 9..15 (224 cycles) -> local cal reaches 199 at cycle 295.
        rng = np.random.default_rng(314)
        n_cycles = 320
        days = np.repeat(np.arange(6, 16, dtype=np.int64), 32)
        starts = np.arange(n_cycles, dtype=np.float64) * 900.0
        # Target scores live around ~8.0 C, whereas source prior threshold is intentionally low (~2.5 C).
        target_scores = rng.normal(8.0, 0.6, size=n_cycles)

        low_prior = self.policy.fit_source_prior(
            [
                SourceReferenceSummaryV3("LOW_1", rng.normal(1.0, 0.3, 40), rng.normal(1.0, 0.3, 210), 0.05),
                SourceReferenceSummaryV3("LOW_2", rng.normal(1.1, 0.3, 40), rng.normal(1.1, 0.3, 210), 0.05),
            ],
            self.policy.get_spec("G3_shared_to_local_T2"),
        )
        self.assertLess(low_prior.prior_median + low_prior.prior_std_threshold_h * low_prior.prior_scale, 4.0)

        # 1. Verify G1_local_T0 and G1_local_T2 causal waiting period & activation at n_cal == 199.
        for pid, expected_mode in (("G1_local_T0", "local_t0"), ("G1_local_T2", "local_t2")):
            sp = self.policy.get_spec(pid)
            st = self.policy.init_target_state("SYN_Z", "A_rt_r20", sp, prior=low_prior, scenario="Z")
            modes_seen: list[str] = []
            ready_flags: list[bool] = []
            for i in range(n_cycles):
                dec = self.policy.get_threshold(st)
                modes_seen.append(dec.active_mode)
                ready_flags.append(dec.ready)
                rd = bool(dec.ready and math.isfinite(dec.threshold))
                al = bool(rd and target_scores[i] > dec.threshold)
                st, _ = self.policy.update_after_cycle(
                    st, cycle_idx=i, day=int(days[i]), start_sec=float(starts[i]),
                    cycle_score=float(target_scores[i]), scorable=rd, alarm=al, quality_valid=True,
                )
            # First 3 days (96 cycles) + 198 cal cycles = 294 cycles wait; cycle 295 (0-based 295) is ready!
            self.assertFalse(any(ready_flags[:295]))
            self.assertTrue(all(ready_flags[295:]))
            self.assertEqual(modes_seen[294], "waiting")
            self.assertEqual(modes_seen[295], expected_mode)
            self.assertEqual(st.first_local_ready_cycle_seq, 295)

        # 2. Verify G3 negative-transfer resilience:
        # Source prior alarms on ALL 295 cycles (<4.0 vs ~8.0), so update_queue quarantines them all,
        # yet independent bootstrap_queue STILL establishes local H0 and switches between cycles to local_t2!
        g3_spec = self.policy.get_spec("G3_shared_to_local_T2")
        st_g3 = self.policy.init_target_state("SYN_G3", "A_rt_r20", g3_spec, prior=low_prior, scenario="Z")
        switched_steps: list[int] = []
        alarms_before_switch = 0
        alarms_after_switch = 0
        for i in range(n_cycles):
            dec = self.policy.get_threshold(st_g3)
            self.assertTrue(dec.ready)
            al = bool(target_scores[i] > dec.threshold)
            if not dec.local_ready:
                alarms_before_switch += int(al)
            else:
                alarms_after_switch += int(al)
            st_g3, rec = self.policy.update_after_cycle(
                st_g3, cycle_idx=i, day=int(days[i]), start_sec=float(starts[i]),
                cycle_score=float(target_scores[i]), scorable=True, alarm=al, quality_valid=True,
            )
            if rec.switched_between_cycles:
                switched_steps.append(i)
                # Switching occurs strictly between cycles (threshold_before was source_only, threshold_after is local_t2).
                self.assertEqual(rec.active_mode_before, "source_only")
                self.assertEqual(rec.active_mode_after, "local_t2")

        self.assertEqual(switched_steps, [294])
        self.assertGreater(alarms_before_switch, 250)
        self.assertLessEqual(alarms_after_switch, 1)
        self.assertTrue(st_g3.local_ready)
        self.assertEqual(st_g3.active_mode, "local_t2")

    def test_contract_invariances_across_all_g_policies(self) -> None:
        for spec in self.policy.list_specs():
            prior = self.policy.fit_source_prior(self.world.source_summaries_a_rt, spec)
            self.assertTrue(prior.applicable)

            # Scenario Z checks (stranger ID, restart/resume, interleaved isolation, zero-history isolation).
            self.assertTrue(
                verify_stranger_id_invariance(
                    self.world.target_z_input, self.scorer, self.scorer_cfg, self.policy, spec, prior=prior, scenario="Z"
                )["passed"],
                msg=f"stranger_id failed for {spec.policy_id}",
            )
            self.assertTrue(
                verify_restart_resume_invariance(
                    self.world.target_z_input, self.scorer, self.scorer_cfg, self.policy, spec, prior=prior, scenario="Z"
                )["passed"],
                msg=f"restart_resume failed for {spec.policy_id}",
            )
            self.assertTrue(
                verify_interleaved_state_isolation(
                    {k: self.world.fixtures[k].eval_input for k in ("SYN_SRC1", "SYN_SRC2", "SYN_TGT")},
                    self.scorer,
                    self.scorer_cfg,
                    self.policy,
                    spec,
                    prior=prior,
                    scenario="Z",
                )["passed"],
                msg=f"interleaved_isolation failed for {spec.policy_id}",
            )
            self.assertTrue(
                verify_zero_history_target_isolation(
                    self.world, self.scorer, self.scorer_cfg, self.policy, spec
                )["passed"],
                msg=f"zero_history_isolation failed for {spec.policy_id}",
            )

            # Even if someone accidentally passes target_history in Z/Z2, it MUST be ignored.
            st_clean = self.policy.init_target_state(
                "T_Z", self.scorer_cfg.config_id, spec, prior=prior, target_history=None, scenario="Z"
            )
            st_leak_try = self.policy.init_target_state(
                "T_Z", self.scorer_cfg.config_id, spec, prior=prior, target_history=self.world.target_h_history, scenario="Z"
            )
            self.assertEqual(self.policy.get_threshold(st_clean).threshold if self.policy.get_threshold(st_clean).ready else -1.0,
                             self.policy.get_threshold(st_leak_try).threshold if self.policy.get_threshold(st_leak_try).ready else -1.0)
            self.assertEqual(len(st_leak_try.local_cal_scores), 0)

            # Scenario H future batch & label mutation invariance.
            self.assertTrue(
                verify_future_batch_and_label_invariance(
                    self.fx, self.scorer, self.scorer_cfg, self.policy, spec
                )["passed"],
                msg=f"future_batch_label_invariance failed for {spec.policy_id}",
            )

    def test_power_outage_rollback_and_pollution_stress_suite(self) -> None:
        g2_spec = self.policy.get_spec("G2_shared_blend")
        g3_spec = self.policy.get_spec("G3_shared_to_local_T2")
        prior_g2 = self.policy.fit_source_prior(self.world.source_summaries_a_rt, g2_spec)
        prior_g3 = self.policy.fit_source_prior(self.world.source_summaries_a_rt, g3_spec)

        # Unverified state rollback never becomes ready/normal.
        st_unver = self.policy.init_target_state("UNVER", self.scorer_cfg.config_id, g2_spec, prior=None, scenario="Z")
        rb_unver = self.policy.rollback_to_last_verified(st_unver, reason="power_loss")
        dec_unver = self.policy.get_threshold(rb_unver)
        self.assertFalse(dec_unver.ready)
        self.assertFalse(math.isfinite(dec_unver.threshold))

        # Corrupt G2 active state mid-stream (and test rollback after JSON restart!).
        res_g2 = run_transfer_replay_v3(
            self.world.target_z_input, self.scorer, self.scorer_cfg, self.policy, g2_spec, prior=prior_g2, scenario="Z"
        )
        json_txt = json.dumps(self.policy.serialize_state(res_g2.final_state), allow_nan=False)
        restarted = self.policy.deserialize_state(json.loads(json_txt))
        exp_thr = self.policy.get_threshold(restarted).threshold

        corrupted = copy.deepcopy(restarted)
        corrupted.update_queue = corrupted.update_queue + (999.0,) * 25
        recovered = self.policy.rollback_to_last_verified(corrupted, reason="power_outage_test")
        rec_dec = self.policy.get_threshold(recovered)
        self.assertTrue(rec_dec.ready)
        self.assertAlmostEqual(rec_dec.threshold, exp_thr, places=12)
        self.assertIn("|rollback", recovered.ref_version)

        # Group B pollution stress suite (1, 5, 6 bursts in first 20 cycles + top-k + LODO).
        stress_out = run_auto_ref_stress_suite_v3(
            self.world.target_z_input,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            [g2_spec, g3_spec],
            prior=prior_g3,
            target_history=self.world.target_h_history,
            scenario="Z",
        )
        inj_df = stress_out["pollution_injection"]
        for pid in ("G2_shared_blend", "G3_shared_to_local_T2"):
            for burst in (1, 5, 6):
                row = inj_df[(inj_df["policy_id"] == pid) & (inj_df["burst_len"] == burst)].iloc[0]
                self.assertEqual(int(row["admitted_update_n"]), 0)
                self.assertAlmostEqual(float(row["update_contamination_rate"]), 0.0, places=9)
                self.assertAlmostEqual(float(row["max_threshold_lift"]), 0.0, places=9)
                self.assertEqual(int(row["blocked_original_alarms_n"]), 0)
                self.assertTrue(bool(row["recovered_within_eval"]))
                # Bootstrap queue explicitly logs the injected quality-valid spikes and queue divergence.
                self.assertEqual(int(row["admitted_bootstrap_n"]), burst)
                self.assertGreater(float(row["max_bootstrap_divergence"]), 1.0)

        cal_df = stress_out["calibration_sensitivity"]
        self.assertFalse(cal_df.empty)
        self.assertTrue(bool((cal_df["stress_type"] == "remove_top_cal").any()))
        self.assertTrue(bool((cal_df["stress_type"] == "leave_one_cal_day_out").any()))
        lodo_days = cal_df[(cal_df["stress_type"] == "leave_one_cal_day_out") & (cal_df["case"] != "none")]
        for row_d in lodo_days.itertuples(index=False):
            self.assertEqual(bool(row_d.ready), int(row_d.local_cal_n) >= 199)

        # Balanced 3-day cal set (68/day = 204): leaving any single cal day drops n < 199 -> not ready.
        bal_hist = TargetHistorySeedV3(
            fit_scores=np.ones(30, dtype=np.float64),
            cal_scores=np.linspace(0.5, 2.5, 204),
            fit_days=np.repeat([0, 1, 2], 10),
            cal_days=np.repeat([3, 4, 5], 68),
            fit_resolution_floor=0.05,
        )
        bal_stress = run_auto_ref_stress_suite_v3(
            self.world.target_z_input,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            [g2_spec],
            prior=prior_g2,
            target_history=bal_hist,
            scenario="Z",
        )
        bal_lodo = bal_stress["calibration_sensitivity"]
        bal_drop = bal_lodo[(bal_lodo["stress_type"] == "leave_one_cal_day_out") & (bal_lodo["case"] != "none")]
        self.assertEqual(len(bal_drop), 3)
        self.assertTrue(bool((~bal_drop["ready"].to_numpy(dtype=bool)).all()))

    @unittest.skipUnless(HAS_ONBOARDING_V3, "onboarding_v3 module not available")
    def test_cross_module_onboarding_v3_integration_smoke(self) -> None:
        g2_spec = self.policy.get_spec("G2_shared_blend")
        g3_spec = self.policy.get_spec("G3_shared_to_local_T2")
        prior_g2 = self.policy.fit_source_prior(self.world.source_summaries_a_rt, g2_spec)
        prior_g3 = self.policy.fit_source_prior(self.world.source_summaries_a_rt, g3_spec)

        z2_out = run_z2_onboarding_sensitivity(
            self.world.target_z_input, prior_g3, self.policy, g3_spec, self.scorer, self.scorer_cfg
        )
        self.assertEqual(len(z2_out.summary_df), 3)

        audit_g2 = run_onboarding_audit_v3(
            self.world.target_z_input, prior_g2, self.policy, g2_spec, self.scorer, self.scorer_cfg
        )
        self.assertTrue(audit_g2.all_passed, msg=str(audit_g2.audit_table_df))

        cap_df = run_capacity_benchmark_v3(
            self.world.target_z_input,
            prior_g3,
            self.policy,
            g3_spec,
            self.scorer,
            self.scorer_cfg,
            state_counts=(10,),
            n_cycles_per_state=5,
        )
        self.assertTrue(bool(cap_df["capacity_only_no_sample_inflation"].all()))


if __name__ == "__main__":
    unittest.main()
