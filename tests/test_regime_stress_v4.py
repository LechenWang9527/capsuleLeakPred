"""Zero-real-data unit and regression tests for Round 4 (v4) Group D regime guard and stress suite.

Covers:
- ``configs/regime_stress_v4.yaml`` schema & configuration loading
- ``models/regime_guard_v4.py`` (RegimeGuardV4 protocol, six scenarios, delayed feedback,
  no-feedback freeze, snapshot isolation, count-only promotion block, rollback)
- ``evaluation/regime_stress_v4.py`` (six-scenario & 1/5/6 burst stress suite,
  observed-vs-simulated table separation, negative failure/rollback detection)
- Dependency & machine-ID token isolation, label isolation, stranger-ID invariance,
  and JSON restart/resume invariance.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.regime_stress_v4 import (  # noqa: E402
    _compute_baseline_threshold,
    _make_synthetic_precalibration_v4,
    run_regime_stress_suite_v4,
    split_observed_and_simulated_stress_v4,
    summarize_observed_regime_replay_v4,
)
from capsule_leak_pred.evaluation.transfer_v4 import (  # noqa: E402
    FORBIDDEN_INPUT_LABEL_COLS_V4,
    REGIME_PROMPT_VALUES_V4,
    REGIME_SCENARIO_IDS_V4,
    REGIME_STRESS_COLUMNS_V4,
    SEGMENT_TAG_VALUES_V4,
    BaselineG1PolicyAdapterV4,
    FeedbackEventV4,
    RealTimeRouteAModelV3,
    ReferencePolicyV4,
    ReferenceSpecV4,
    RegimeFeedbackUpdateRecordV4,
    RegimeGuardDecisionV4,
    RegimeGuardStateV4,
    RegimeGuardV4,
    RegimeStressReportV4,
    TargetHistorySeedV3,
    TransferInputV3,
    anonymize_transfer_input,
    check_bcd_modules_available_v4,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
    load_transfer_v4_config,
    make_regime_stress_fixture_v4,
    make_transfer_v4_mini_fixture,
    run_reference_replay_v4,
    upgrade_transfer_input_v3_to_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
)
from capsule_leak_pred.features.joint_inputs import JointInputBundle  # noqa: E402
from capsule_leak_pred.models.regime_guard_v4 import (  # noqa: E402
    DEFAULT_REGIME_STRESS_CONFIG_PATH,
    load_regime_stress_v4_config,
    make_regime_guard_v4,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold  # noqa: E402


class _AlarmSwallowingBrokenGuard:
    """Faulty mock guard that suppresses leak alarms via local_reject_applied=True on S3/S6."""

    def __init__(self) -> None:
        self._inner = make_regime_guard_v4()

    def init_guard_state(self, state_key: str, **kwargs: Any) -> RegimeGuardStateV4:
        return self._inner.init_guard_state(state_key, **kwargs)

    def assess_pre_exhaust_cycle(
        self,
        state: RegimeGuardStateV4,
        cycle_meta: dict[str, Any],
        pre_exhaust_channels: dict[str, float],
        quality_flags: dict[str, bool],
        pre_exhaust_meta: dict[str, Any],
    ) -> RegimeGuardDecisionV4:
        dec = self._inner.assess_pre_exhaust_cycle(
            state, cycle_meta, pre_exhaust_channels, quality_flags, pre_exhaust_meta
        )
        if dec.regime_prompt == "unknown_regime_shift":
            return RegimeGuardDecisionV4(
                state_key=dec.state_key,
                cycle_idx=dec.cycle_idx,
                regime_prompt=dec.regime_prompt,
                segment_tag=dec.segment_tag,
                active_snapshot_id=dec.active_snapshot_id,
                ref_version=dec.ref_version,
                ref_accept_time=dec.ref_accept_time,
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=dec.suspect_channels,
                local_reject_applied=True,
                rollback_recommended=False,
                reason="buggy_alarm_masking_on_switch",
            )
        return dec

    def step_post_cycle_feedback(
        self,
        state: RegimeGuardStateV4,
        **kwargs: Any,
    ) -> tuple[RegimeGuardStateV4, RegimeFeedbackUpdateRecordV4]:
        return self._inner.step_post_cycle_feedback(state, **kwargs)

    def rollback_to_verified_snapshot(
        self, state: RegimeGuardStateV4, *, reason: str = "rollback"
    ) -> RegimeGuardStateV4:
        return self._inner.rollback_to_verified_snapshot(state, reason=reason)

    def serialize_guard_state(self, state: RegimeGuardStateV4) -> dict[str, Any]:
        return self._inner.serialize_guard_state(state)

    def deserialize_guard_state(self, payload: dict[str, Any]) -> RegimeGuardStateV4:
        return self._inner.deserialize_guard_state(payload)


class _ContaminatingBrokenGuard:
    """Faulty mock guard that admits unconfirmed/alarming switch cycles into snapshot."""

    def __init__(self) -> None:
        self._inner = make_regime_guard_v4()

    def init_guard_state(self, state_key: str, **kwargs: Any) -> RegimeGuardStateV4:
        return self._inner.init_guard_state(state_key, **kwargs)

    def assess_pre_exhaust_cycle(
        self,
        state: RegimeGuardStateV4,
        cycle_meta: dict[str, Any],
        pre_exhaust_channels: dict[str, float],
        quality_flags: dict[str, bool],
        pre_exhaust_meta: dict[str, Any],
    ) -> RegimeGuardDecisionV4:
        return self._inner.assess_pre_exhaust_cycle(
            state, cycle_meta, pre_exhaust_channels, quality_flags, pre_exhaust_meta
        )

    def step_post_cycle_feedback(
        self,
        state: RegimeGuardStateV4,
        **kwargs: Any,
    ) -> tuple[RegimeGuardStateV4, RegimeFeedbackUpdateRecordV4]:
        nxt, rec = self._inner.step_post_cycle_feedback(state, **kwargs)
        cid = int(kwargs["cycle_idx"])
        g_dec: RegimeGuardDecisionV4 = kwargs["guard_decision"]
        if g_dec.regime_prompt == "unknown_regime_shift" and cid not in nxt.admitted_feedback_cycles:
            nxt.admitted_feedback_cycles = nxt.admitted_feedback_cycles + (cid,)
        return nxt, rec

    def rollback_to_verified_snapshot(
        self, state: RegimeGuardStateV4, *, reason: str = "rollback"
    ) -> RegimeGuardStateV4:
        return self._inner.rollback_to_verified_snapshot(state, reason=reason)

    def serialize_guard_state(self, state: RegimeGuardStateV4) -> dict[str, Any]:
        return self._inner.serialize_guard_state(state)

    def deserialize_guard_state(self, payload: dict[str, Any]) -> RegimeGuardStateV4:
        return self._inner.deserialize_guard_state(payload)


class _NoOpRollbackBrokenGuard(_AlarmSwallowingBrokenGuard):
    """Faulty mock guard whose rollback fails to restore or freeze."""

    def rollback_to_verified_snapshot(
        self, state: RegimeGuardStateV4, *, reason: str = "rollback"
    ) -> RegimeGuardStateV4:
        del reason
        return state


class TestRegimeGuardAndStressV4(unittest.TestCase):
    """Comprehensive synthetic test suite for Group D v4 deliverables."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_regime_stress_v4_config()
        cls.rx = make_regime_stress_fixture_v4(seed=42)
        cls.guard = make_regime_guard_v4()
        cls.scorer = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cls.sc_cfg = cls.scorer.list_configs()[0]

    def test_config_dependency_isolation_and_frozen_signatures(self) -> None:
        self.assertTrue(DEFAULT_REGIME_STRESS_CONFIG_PATH.exists())
        self.assertEqual(int(self.cfg["version"]), 4)
        self.assertEqual(list(self.cfg["stress_suite"]["scenarios"]), list(REGIME_SCENARIO_IDS_V4))
        self.assertEqual(list(self.cfg["stress_suite"]["burst_lengths"]), [1, 5, 6])
        self.assertEqual(float(self.cfg["stress_suite"]["feedback_delay_days"]), 7.0)
        self.assertEqual(int(self.cfg["stress_suite"]["synthetic_precalibration"]["n_scores"]), 199)
        self.assertNotEqual(float(self.cfg["stress_suite"]["known_regime_threshold_multiplier"]), 1.0)
        self.assertFalse(bool(self.cfg["stress_suite"]["real_shift_calendar_verified"]))
        self.assertFalse(bool(self.cfg["guard"]["allow_count_only_promotion"]))

        # Verify load_regime_stress_v4_config handles transfer_v4.yaml compatibility cleanly.
        tr_cfg, _ = load_transfer_v4_config(ROOT / "configs" / "transfer_v4.yaml")
        compat_cfg = load_regime_stress_v4_config(tr_cfg)
        self.assertEqual(list(compat_cfg["stress_suite"]["burst_lengths"]), [1, 5, 6])

        # Enforce zero cross-group imports and zero real machine tokens in Group D deliverables.
        forbidden_mods = (
            "reference_v4",
            "weak_leak_v4",
            "auto_reference_v3",
            "compensation_v3",
            "sequence_v3",
            "onboarding_v3",
            "joint_selection",
            "sklearn",
            "scipy",
        )
        forbidden_tokens = ("CU109", "CU119", "CU308", "CU410", "CU412", "CUG02")
        for rel in (
            "src/capsule_leak_pred/models/regime_guard_v4.py",
            "src/capsule_leak_pred/evaluation/regime_stress_v4.py",
            "configs/regime_stress_v4.yaml",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, msg=f"Machine token {tok} found in {rel}")
            if rel.endswith(".py"):
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    mods: list[str] = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mods = [node.module]
                    for m_name in mods:
                        for bad in forbidden_mods:
                            self.assertNotIn(bad, m_name, msg=f"Forbidden import {m_name} in {rel}")

        # Verify exact frozen protocol & entrypoint signatures.
        self.assertIsInstance(self.guard, RegimeGuardV4)
        sig_guard = inspect.signature(make_regime_guard_v4)
        self.assertIn("cfg", sig_guard.parameters)

        sig_suite = inspect.signature(run_regime_stress_suite_v4)
        expected_params = (
            "base_input",
            "scorer",
            "scorer_cfg",
            "guard",
            "ref_policy",
            "ref_spec",
            "prior",
            "scenarios",
            "burst_lengths",
            "feedback_delay_days",
            "seed",
        )
        self.assertEqual(tuple(sig_suite.parameters.keys()), expected_params)
        bcd_avail = check_bcd_modules_available_v4(tr_cfg)
        self.assertTrue(bool(bcd_avail.get("regime_guard_v4", False)))
        self.assertTrue(bool(bcd_avail.get("regime_stress_v4", False)))

    def test_transfer_v4_docstring_smoke_example_and_replay_integration(self) -> None:
        rep = run_regime_stress_suite_v4(self.rx.eval_input, self.scorer, self.sc_cfg, self.guard, seed=42)
        self.assertIsInstance(rep, RegimeStressReportV4)
        self.assertTrue(rep.all_passed, msg=str(rep.diagnostics))
        self.assertFalse(rep.real_shift_calendar_verified)
        self.assertEqual(list(rep.summary_df.columns), list(REGIME_STRESS_COLUMNS_V4))
        self.assertTrue(bool(rep.summary_df["is_simulated"].all()))
        self.assertFalse(bool(rep.summary_df["real_shift_calendar_verified"].any()))
        self.assertTrue(bool((rep.summary_df["evidence_origin"] == "controlled_simulation").all()))
        self.assertTrue(bool(rep.summary_df["passed"].all()))
        self.assertEqual(set(rep.summary_df["scenario_id"].tolist()), set(REGIME_SCENARIO_IDS_V4))

        s6_rows = rep.summary_df[rep.summary_df["scenario_id"] == "S6_switch_with_leak"]
        self.assertEqual(set(s6_rows["burst_len"].astype(int).tolist()), {0, 1, 5, 6})
        self.assertTrue(bool((s6_rows["swallowed_leak_alarms"] == 0).all()))
        self.assertTrue(bool((s6_rows["snapshot_contaminations"] == 0).all()))
        thresholds = rep.diagnostics["initial_snapshot_thresholds"]
        self.assertNotEqual(thresholds["RCP_BASE_v1"], thresholds["RCP_KNOWN_B_v1"])
        self.assertFalse(bool(rep.diagnostics["empirical_regime_shift_evaluable"]))
        self.assertIn("no verified real shift calendar", rep.diagnostics["empirical_evaluation_blocker"])
        s2_tl = rep.timeline_df[rep.timeline_df["scenario_id"] == "S2_known_regime_return"].reset_index(drop=True)
        k_pos = int(np.flatnonzero(s2_tl["regime_prompt"].to_numpy(dtype=object) == "known_regime_recall")[0])
        self.assertAlmostEqual(float(s2_tl.iloc[k_pos]["guard_alarm_threshold"]), thresholds["RCP_BASE_v1"])
        self.assertAlmostEqual(float(s2_tl.iloc[k_pos + 1]["guard_alarm_threshold"]), thresholds["RCP_KNOWN_B_v1"])
        self.assertAlmostEqual(float(s2_tl.iloc[k_pos + 1]["threshold"]), thresholds["RCP_KNOWN_B_v1"])

        # Also check BaselineG1PolicyAdapterV4 + run_reference_replay_v4 integration with real RegimeGuardV4.
        pol_b = BaselineG1PolicyAdapterV4()
        spec_b = pol_b.list_specs()[0]
        res_bd = run_reference_replay_v4(
            self.rx.eval_input,
            self.scorer,
            self.sc_cfg,
            pol_b,
            spec_b,
            scenario="Z",
            regime_guard=self.guard,
            guard_state=self.guard.init_guard_state(
                self.rx.state_key,
                initial_snapshot={
                    "snapshot_id": "RCP_A_v1",
                    "recipe_id": "RCP_A",
                    "acquisition_version": "v4_acq_1",
                    "ref_accept_time": 0.0,
                    "verified": True,
                },
                known_regime_snapshots={"RCP_KNOWN_B": self.rx.known_snapshot},
            ),
            feedback_events_by_cycle=self.rx.feedback_events_by_cycle,
            seed=42,
        )
        validate_v4_cycle_decisions(res_bd.decisions, self.rx.eval_input)
        validate_v4_score_frame(res_bd.eval_scores, self.rx.eval_input, self.sc_cfg)
        prompts = set(res_bd.decisions.regime_prompts.tolist())
        self.assertIn("restart_warmup", prompts)
        self.assertIn("known_regime_recall", prompts)
        self.assertIn("unknown_regime_shift", prompts)
        self.assertIn("acquisition_or_identity_suspect", prompts)

    def test_six_scenarios_two_channel_separation_and_delayed_feedback(self) -> None:
        base_ch = {
            "p0_init_temp_c": 35.0,
            "p1_pressurize_dur_s": 40.0,
            "p1_plateau_pressure_bar": 12.0,
            "p3b_hold_pressure_bar": 8.0,
            "p3b_pre_temp_at_t0_c": 35.2,
            "p3b_pre_slope_at_t0_c": 0.05,
            "pressure_setpoint_bar": 8.0,
        }
        base_scales = {k: 0.5 for k in base_ch}
        init_snap = {
            "snapshot_id": "SNAP_BASE_v1",
            "recipe_id": "RCP_A",
            "acquisition_version": "v4_acq_1",
            "ref_accept_time": 0.0,
            "verified": True,
            "independent_calibration_verified": True,
            "threshold": 7.5,
            "channel_center": base_ch,
            "channel_scale": base_scales,
        }
        known_b = {
            "snapshot_id": "SNAP_KNOWN_B_v1",
            "recipe_id": "RCP_KNOWN_B",
            "acquisition_version": "v4_acq_1",
            "ref_accept_time": 0.0,
            "verified": True,
            "independent_calibration_verified": True,
            "threshold": 9.0,
            "channel_center": base_ch,
            "channel_scale": base_scales,
        }
        base_meta = {
            "anon_machine_key": "SYN_D4",
            "cycle_idx": 1,
            "start_sec": 10000,
            "acquisition_version": "v4_acq_1",
            "collection_anomaly_flag": False,
            "pre_exhaust_steady_ok": True,
            "capsule_id": "CAP_01",
            "capsule_id_verified": True,
            "bladder_change_flag": False,
            "recipe_id": "RCP_A",
            "recipe_verified": True,
            "long_stop_flag": False,
        }

        # Scenario 1: Normal restart vs out-of-bounds restart warmup.
        st = self.guard.init_guard_state("SYN_D4", initial_snapshot=init_snap, known_regime_snapshots={"RCP_KNOWN_B": known_b})
        d_s1_ok = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 1, "start_sec": 10000, "day": 0}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, long_stop_flag=True)
        )
        self.assertEqual(d_s1_ok.regime_prompt, "restart_warmup")
        self.assertFalse(d_s1_ok.local_reject_applied)
        self.assertTrue(d_s1_ok.freeze_updates)
        self.assertFalse(d_s1_ok.allow_snapshot_write)
        self.assertAlmostEqual(d_s1_ok.alarm_threshold, 7.5)

        oob_ch = dict(base_ch, p0_init_temp_c=60.0)
        d_s1_oob = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 2, "start_sec": 10920, "day": 0}, oob_ch, {"pre_exhaust_steady_ok": False}, dict(base_meta, long_stop_flag=True, pre_exhaust_steady_ok=False)
        )
        self.assertEqual(d_s1_oob.regime_prompt, "restart_warmup")
        self.assertTrue(d_s1_oob.local_reject_applied)
        self.assertTrue(d_s1_oob.freeze_updates)

        # Scenario 2: Known regime return vs version mismatch / initial deviation.
        d_s2_ok = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 3, "start_sec": 11840, "day": 0}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, recipe_id="RCP_KNOWN_B")
        )
        self.assertEqual(d_s2_ok.regime_prompt, "known_regime_recall")
        self.assertEqual(d_s2_ok.active_snapshot_id, "SNAP_KNOWN_B_v1")
        self.assertAlmostEqual(d_s2_ok.alarm_threshold, 7.5)
        self.assertFalse(d_s2_ok.allow_snapshot_write)
        self.assertFalse(d_s2_ok.local_reject_applied)
        st_b, _ = self.guard.step_post_cycle_feedback(
            st,
            cycle_idx=3,
            start_sec=11840.0,
            cycle_score=0.5,
            leak_alarm=False,
            scorable=True,
            guard_decision=d_s2_ok,
            delayed_feedback_events=[],
        )
        d_s2_next = self.guard.assess_pre_exhaust_cycle(
            st_b,
            {"cycle_idx": 4, "start_sec": 12760, "day": 0},
            base_ch,
            {"pre_exhaust_steady_ok": True},
            dict(base_meta, cycle_idx=4, start_sec=12760, recipe_id="RCP_KNOWN_B"),
        )
        self.assertAlmostEqual(d_s2_next.alarm_threshold, 9.0)

        d_s2_ver = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 4, "start_sec": 12760, "day": 0}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, recipe_id="RCP_KNOWN_B", acquisition_version="v4_acq_other")
        )
        self.assertEqual(d_s2_ver.regime_prompt, "acquisition_or_identity_suspect")
        self.assertTrue(d_s2_ver.local_reject_applied)
        self.assertFalse(d_s2_ver.allow_snapshot_write)

        # Scenario 3: Unknown shift freezes old snapshot, runs shadow-only, never masks leak alarm.
        d_s3 = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 5, "start_sec": 13680, "day": 0}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, recipe_id="RCP_UNKNOWN_Z", recipe_verified=False)
        )
        self.assertEqual(d_s3.regime_prompt, "unknown_regime_shift")
        self.assertIn(d_s3.segment_tag, SEGMENT_TAG_VALUES_V4)
        self.assertIn(d_s3.regime_prompt, REGIME_PROMPT_VALUES_V4)
        self.assertTrue(d_s3.shadow_only)
        self.assertTrue(d_s3.freeze_updates)
        self.assertFalse(d_s3.allow_snapshot_write)
        self.assertFalse(d_s3.local_reject_applied)

        # Delayed feedback causality: admitted strictly at/after arrival time and takes effect next cycle.
        delay_s = 7.0 * 86400.0
        d_clean = self.guard.assess_pre_exhaust_cycle(
            st, {"cycle_idx": 10, "start_sec": 20000, "day": 0}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, cycle_idx=10, start_sec=20000)
        )
        st1, rec1 = self.guard.step_post_cycle_feedback(
            st,
            cycle_idx=10,
            start_sec=20000.0,
            cycle_score=0.5,
            leak_alarm=False,
            scorable=True,
            guard_decision=d_clean,
            delayed_feedback_events=[
                FeedbackEventV4("SYN_D4", 10, 20000, 20000.0 + delay_s, True)
            ],
        )
        self.assertEqual(rec1.admitted_cycle_indices, ())
        self.assertEqual(st1.admitted_feedback_cycles, ())
        self.assertIsNone(st1.pending_feedback_buffer[10]["confirmed_normal"])
        self.assertIsNone(st1.pending_feedback_buffer[10]["feedback_arrival_time"])

        # Step through normal cycles to day + 7 without unflagged long-stop gaps:
        t_pre1 = 20000.0 + delay_s - 1840.0
        t_pre2 = 20000.0 + delay_s - 920.0
        d_pre1 = self.guard.assess_pre_exhaust_cycle(
            st1, {"cycle_idx": 11, "start_sec": t_pre1, "day": 6}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, cycle_idx=11, start_sec=int(t_pre1))
        )
        # An unflagged multi-day gap right at t_pre1 MUST trigger restart_warmup and freeze admission!
        self.assertEqual(d_pre1.regime_prompt, "restart_warmup")
        self.assertTrue(d_pre1.freeze_updates)
        st_w1, rec_w1 = self.guard.step_post_cycle_feedback(
            st1,
            cycle_idx=11,
            start_sec=t_pre1,
            cycle_score=0.6,
            leak_alarm=False,
            scorable=True,
            guard_decision=d_pre1,
            delayed_feedback_events=[],
        )
        self.assertEqual(rec_w1.admitted_cycle_indices, ())

        # Complete the second warmup cycle at t_pre2 (still < 7 days after cycle 10).
        d_pre2 = self.guard.assess_pre_exhaust_cycle(
            st_w1, {"cycle_idx": 12, "start_sec": t_pre2, "day": 6}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, cycle_idx=12, start_sec=int(t_pre2))
        )
        st2, rec2 = self.guard.step_post_cycle_feedback(
            st_w1,
            cycle_idx=12,
            start_sec=t_pre2,
            cycle_score=0.6,
            leak_alarm=False,
            scorable=True,
            guard_decision=d_pre2,
            delayed_feedback_events=[],
        )
        self.assertEqual(rec2.admitted_cycle_indices, ())
        self.assertEqual(st2.admitted_feedback_cycles, ())

        # Step at day + 7 (>= arrival_time): cycle 10 matures and admits, taking effect at next cycle!
        t_mat = 20000.0 + delay_s
        d_mat = self.guard.assess_pre_exhaust_cycle(
            st2, {"cycle_idx": 13, "start_sec": t_mat, "day": 7}, base_ch, {"pre_exhaust_steady_ok": True}, dict(base_meta, cycle_idx=13, start_sec=int(t_mat))
        )
        self.assertEqual(d_mat.regime_prompt, "normal")
        self.assertEqual(d_mat.ref_accept_time, 0.0)
        st3, rec3 = self.guard.step_post_cycle_feedback(
            st2,
            cycle_idx=13,
            start_sec=t_mat,
            cycle_score=0.55,
            leak_alarm=False,
            scorable=True,
            guard_decision=d_mat,
            delayed_feedback_events=[
                FeedbackEventV4("SYN_D4", 10, 20000, t_mat, True)
            ],
        )
        self.assertEqual(rec3.admitted_cycle_indices, (10,))
        self.assertEqual(st3.admitted_feedback_cycles, (10,))
        self.assertEqual(st3.ref_accept_time, t_mat)
        self.assertLessEqual(st3.ref_accept_time, t_mat + 920.0)

        # Scenario 5: channel-specific valve_valid=False disables valve while preserving thermal-pressure verified path.
        d_valve_bad = self.guard.assess_pre_exhaust_cycle(
            st3,
            {"cycle_idx": 14, "start_sec": t_mat + 920.0, "day": 7},
            base_ch,
            {"pre_exhaust_steady_ok": True, "valve_valid": False, "temp_valid": True, "pressure_valid": True},
            dict(base_meta, cycle_idx=14, start_sec=int(t_mat + 920.0)),
        )
        self.assertEqual(d_valve_bad.regime_prompt, "acquisition_or_identity_suspect")
        self.assertEqual(d_valve_bad.suspect_channels, ("valve",))
        self.assertTrue(d_valve_bad.freeze_updates)
        self.assertFalse(d_valve_bad.allow_snapshot_write)
        self.assertFalse(d_valve_bad.local_reject_applied)

    def test_feedback_updates_alarm_threshold_only_after_independent_arrival(self) -> None:
        cfg = self.guard.config
        cfg["guard"]["min_feedback_threshold_update_n"] = 199
        guard = make_regime_guard_v4(cfg)
        init_snap = {
            "snapshot_id": "SYN_PRIOR_v1",
            "recipe_id": "RCP_A",
            "acquisition_version": "v4_acq_1",
            "threshold": 10.0,
            "ref_accept_time": 0.0,
            "verified": True,
            "independent_calibration_verified": True,
            "has_verified_fallback": True,
        }
        channels = {
            "p0_init_temp_c": 35.0,
            "p1_pressurize_dur_s": 40.0,
            "p1_plateau_pressure_bar": 12.0,
            "p3b_hold_pressure_bar": 8.0,
            "p3b_pre_temp_at_t0_c": 35.2,
            "p3b_pre_slope_at_t0_c": 0.05,
            "pressure_setpoint_bar": 8.0,
        }

        state = guard.init_guard_state("SYN_FB", initial_snapshot=init_snap)
        for i in range(199):
            cycle_idx = i + 1
            start_sec = 10000.0 + i * 920.0
            meta = {
                "anon_machine_key": "SYN_FB",
                "cycle_idx": cycle_idx,
                "start_sec": int(start_sec),
                "acquisition_version": "v4_acq_1",
                "collection_anomaly_flag": False,
                "pre_exhaust_steady_ok": True,
                "capsule_id": "CAP_01",
                "capsule_id_verified": True,
                "recipe_id": "RCP_A",
                "recipe_verified": True,
            }
            decision = guard.assess_pre_exhaust_cycle(
                state,
                {"cycle_idx": cycle_idx, "start_sec": start_sec, "day": 1},
                channels,
                {"pre_exhaust_steady_ok": True},
                meta,
            )
            self.assertAlmostEqual(decision.alarm_threshold, 10.0)
            state, record = guard.step_post_cycle_feedback(
                state,
                cycle_idx=cycle_idx,
                start_sec=start_sec,
                cycle_score=0.5 + i * 0.001,
                leak_alarm=False,
                scorable=True,
                guard_decision=decision,
                delayed_feedback_events=[
                    FeedbackEventV4("SYN_FB", cycle_idx, int(start_sec), start_sec, True)
                ],
            )
            self.assertEqual(record.admitted_cycle_indices, (cycle_idx,))
            if i < 198:
                self.assertAlmostEqual(float(state.extra["alarm_threshold"]), 10.0)

        self.assertLess(float(state.extra["alarm_threshold"]), 10.0)
        self.assertEqual(int(state.extra["threshold_update_count"]), 1)
        self.assertAlmostEqual(
            float(state.last_verified_snapshot["threshold"]),
            float(state.extra["alarm_threshold"]),
        )
        next_decision = guard.assess_pre_exhaust_cycle(
            state,
            {"cycle_idx": 200, "start_sec": 10000 + 199 * 920, "day": 2},
            channels,
            {"pre_exhaust_steady_ok": True},
            {
                "anon_machine_key": "SYN_FB",
                "cycle_idx": 200,
                "start_sec": 10000 + 199 * 920,
                "acquisition_version": "v4_acq_1",
                "pre_exhaust_steady_ok": True,
                "recipe_id": "RCP_A",
                "recipe_verified": True,
            },
        )
        self.assertAlmostEqual(next_decision.alarm_threshold, float(state.extra["alarm_threshold"]))

        no_feedback_state = guard.init_guard_state("SYN_NO_FB", initial_snapshot=init_snap)
        for i in range(5):
            cycle_idx = i + 1
            start_sec = 50000.0 + i * 920.0
            meta = {
                "anon_machine_key": "SYN_NO_FB",
                "cycle_idx": cycle_idx,
                "start_sec": int(start_sec),
                "acquisition_version": "v4_acq_1",
                "pre_exhaust_steady_ok": True,
                "recipe_id": "RCP_A",
                "recipe_verified": True,
            }
            decision = guard.assess_pre_exhaust_cycle(
                no_feedback_state,
                {"cycle_idx": cycle_idx, "start_sec": start_sec, "day": 2},
                channels,
                {"pre_exhaust_steady_ok": True},
                meta,
            )
            no_feedback_state, record = guard.step_post_cycle_feedback(
                no_feedback_state,
                cycle_idx=cycle_idx,
                start_sec=start_sec,
                cycle_score=0.6,
                leak_alarm=False,
                scorable=True,
                guard_decision=decision,
                delayed_feedback_events=[],
            )
            self.assertEqual(record.admitted_cycle_indices, ())
        self.assertEqual(no_feedback_state.admitted_feedback_cycles, ())
        self.assertAlmostEqual(float(no_feedback_state.extra["alarm_threshold"]), 10.0)

    def test_label_isolation_stranger_id_and_restart_resume_invariance(self) -> None:
        # 1. Forbidden label columns in cycles must raise ValueError immediately.
        b_orig = self.rx.eval_input.bundle
        for bad_v3_col in ("y", "event_id"):
            bad_v3_cyc = self.rx.eval_input.cycles.copy()
            bad_v3_cyc[bad_v3_col] = 0
            with self.assertRaises(ValueError):
                JointInputBundle(
                    machine=b_orig.machine,
                    split_role=b_orig.split_role,
                    fold_id=b_orig.fold_id,
                    cycles=bad_v3_cyc,
                    curves=b_orig.curves,
                    fit_ref=b_orig.fit_ref,
                )
        for bad_col in ("feedback_y", "true_label"):
            self.assertIn(bad_col, FORBIDDEN_INPUT_LABEL_COLS_V4)
            bad_cyc = self.rx.eval_input.cycles.copy()
            bad_cyc[bad_col] = 0
            bad_in = TransferInputV3(
                state_key=self.rx.state_key,
                split_role="eval",
                fold_id=0,
                bundle=JointInputBundle(
                    machine=b_orig.machine,
                    split_role=b_orig.split_role,
                    fold_id=b_orig.fold_id,
                    cycles=bad_cyc,
                    curves=b_orig.curves,
                    fit_ref=b_orig.fit_ref,
                ),
                metadata=self.rx.eval_input.metadata,
            )
            with self.assertRaises(ValueError):
                run_regime_stress_suite_v4(bad_in, self.scorer, self.sc_cfg, self.guard, seed=42)

        # 2. Stranger-ID invariance on full stress suite.
        anon_in = upgrade_transfer_input_v3_to_v4(
            anonymize_transfer_input(self.rx.eval_input, "STRANGER_V4_UNSEEN_999")
        )
        rep_a = run_regime_stress_suite_v4(self.rx.eval_input, self.scorer, self.sc_cfg, self.guard, seed=42)
        rep_b = run_regime_stress_suite_v4(anon_in, self.scorer, self.sc_cfg, self.guard, seed=42)
        self.assertEqual(rep_b.state_key, "STRANGER_V4_UNSEEN_999")
        self.assertTrue(rep_a.summary_df.equals(rep_b.summary_df))
        self.assertTrue(np.array_equal(rep_a.timeline_df["alarm"].to_numpy(), rep_b.timeline_df["alarm"].to_numpy()))
        self.assertTrue(np.array_equal(rep_a.timeline_df["regime_prompt"].to_numpy(), rep_b.timeline_df["regime_prompt"].to_numpy()))

        # 3. JSON serialize/deserialize restart-resume invariance across guard states.
        pol_b = BaselineG1PolicyAdapterV4()
        spec_b = pol_b.list_specs()[0]
        fx = make_transfer_v4_mini_fixture(state_key="SYN_RR", n_fit=24, n_cal=202, n_eval=64, seed=42)
        fit_r = self.scorer.fit(fx.fit_input, self.sc_cfg, seed=42)
        cal_sc, _ = compute_whole_cycle_max_scores_v3(self.scorer.score(fx.cal_input, fit_r), fx.cal_input)
        fit_sc, _ = compute_whole_cycle_max_scores_v3(self.scorer.score(fx.fit_input, fit_r), fx.fit_input)
        t_hist = TargetHistorySeedV3(
            fit_scores=fit_sc,
            cal_scores=cal_sc,
            fit_days=fx.fit_input.cycles["day"].to_numpy(dtype=np.int64),
            cal_days=fx.cal_input.cycles["day"].to_numpy(dtype=np.int64),
            fit_resolution_floor=estimate_measurement_resolution(fit_sc),
        )
        fb_full = {
            int(c): [FeedbackEventV4("SYN_RR", int(c), int(s), float(s) + 86400.0, True)]
            for c, s in zip(
                fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                fx.eval_input.cycles["start_sec"].to_numpy(dtype=np.int64).tolist(),
                strict=True,
            )
        }
        init_g = self.guard.init_guard_state(
            "SYN_RR",
            initial_snapshot={"snapshot_id": "SYN_RR_v1", "recipe_id": "RCP_A", "acquisition_version": "v4_acq_1", "ref_accept_time": 0.0, "verified": True},
        )
        # Uninterrupted replay across eval_input using explicit trace.
        n_ev = fx.eval_input.n_cycles
        k = n_ev // 2
        st_full = self.guard.clone_guard_state(init_g)
        prompts_full: list[str] = []
        admitted_full: list[tuple[int, ...]] = []
        for i in range(n_ev):
            row = fx.eval_input.cycles.iloc[i]
            cid = int(row["cycle_idx"])
            st_s = float(row["start_sec"])
            dec_g = self.guard.assess_pre_exhaust_cycle(
                st_full, {"cycle_idx": cid, "start_sec": st_s, "day": int(row["day"])}, {}, {"pre_exhaust_steady_ok": True}, dict(row)
            )
            prompts_full.append(dec_g.regime_prompt)
            st_full, _ = self.guard.step_post_cycle_feedback(
                st_full, cycle_idx=cid, start_sec=st_s, cycle_score=0.5, leak_alarm=False, scorable=True, guard_decision=dec_g, delayed_feedback_events=fb_full[cid]
            )
            admitted_full.append(st_full.admitted_feedback_cycles)

        st_part1 = self.guard.clone_guard_state(init_g)
        prompts_split: list[str] = []
        admitted_split: list[tuple[int, ...]] = []
        for i in range(k):
            row = fx.eval_input.cycles.iloc[i]
            cid = int(row["cycle_idx"])
            st_s = float(row["start_sec"])
            dec_g = self.guard.assess_pre_exhaust_cycle(
                st_part1, {"cycle_idx": cid, "start_sec": st_s, "day": int(row["day"])}, {}, {"pre_exhaust_steady_ok": True}, dict(row)
            )
            prompts_split.append(dec_g.regime_prompt)
            st_part1, _ = self.guard.step_post_cycle_feedback(
                st_part1, cycle_idx=cid, start_sec=st_s, cycle_score=0.5, leak_alarm=False, scorable=True, guard_decision=dec_g, delayed_feedback_events=fb_full[cid]
            )
            admitted_split.append(st_part1.admitted_feedback_cycles)

        payload_json = json.dumps(self.guard.serialize_guard_state(st_part1), ensure_ascii=False)
        st_resumed = self.guard.deserialize_guard_state(json.loads(payload_json))
        for i in range(k, n_ev):
            row = fx.eval_input.cycles.iloc[i]
            cid = int(row["cycle_idx"])
            st_s = float(row["start_sec"])
            dec_g = self.guard.assess_pre_exhaust_cycle(
                st_resumed, {"cycle_idx": cid, "start_sec": st_s, "day": int(row["day"])}, {}, {"pre_exhaust_steady_ok": True}, dict(row)
            )
            prompts_split.append(dec_g.regime_prompt)
            st_resumed, _ = self.guard.step_post_cycle_feedback(
                st_resumed, cycle_idx=cid, start_sec=st_s, cycle_score=0.5, leak_alarm=False, scorable=True, guard_decision=dec_g, delayed_feedback_events=fb_full[cid]
            )
            admitted_split.append(st_resumed.admitted_feedback_cycles)

        self.assertEqual(prompts_full, prompts_split)
        self.assertEqual(admitted_full, admitted_split)
        self.assertEqual(st_full.ref_version, st_resumed.ref_version)
        self.assertTrue(
            math.isnan(st_full.ref_accept_time) and math.isnan(st_resumed.ref_accept_time)
            or math.isclose(st_full.ref_accept_time, st_resumed.ref_accept_time, abs_tol=1e-9)
        )

        # Confirm H scenario run_reference_replay_v4 executes cleanly with TargetHistorySeedV3 + guard.
        res_h = run_reference_replay_v4(
            fx.eval_input,
            self.scorer,
            self.sc_cfg,
            pol_b,
            spec_b,
            target_history=t_hist,
            scenario="H",
            fit_result=fit_r,
            regime_guard=self.guard,
            feedback_events_by_cycle=fb_full,
            seed=42,
        )
        obs_df = summarize_observed_regime_replay_v4(res_h, real_shift_calendar_verified=False)
        rep_sim = run_regime_stress_suite_v4(fx.eval_input, self.scorer, self.sc_cfg, self.guard, seed=42)
        split = split_observed_and_simulated_stress_v4(obs_df, rep_sim.summary_df)
        self.assertFalse(bool(split["observed"]["is_simulated"].any()))
        self.assertTrue(bool(split["simulated"]["is_simulated"].all()))
        self.assertEqual(len(split["combined_strict_split"]), len(obs_df) + len(rep_sim.summary_df))
        with self.assertRaises(ValueError):
            split_observed_and_simulated_stress_v4(rep_sim.summary_df, rep_sim.summary_df)

        # Verify explicit external ReferencePolicyV4 + ReferenceSpecV4 integration path (Group A Step 3 interface).
        class _ReadyExternalPolicyAdapter(BaselineG1PolicyAdapterV4):
            def init_target_state(
                self,
                state_key: str,
                config_id: str,
                spec: ReferenceSpecV4,
                *,
                prior: Any = None,
                target_history: TargetHistorySeedV3 | None = None,
                scenario: str = "Z",
                init_accept_time: float = float("nan"),
            ) -> Any:
                return super().init_target_state(
                    state_key,
                    config_id,
                    spec,
                    prior=prior,
                    target_history=t_hist if target_history is None else target_history,
                    scenario="H" if scenario != "S4_NO_FALLBACK" else "Z",
                    init_accept_time=0.0,
                )

        ext_pol = _ReadyExternalPolicyAdapter()
        self.assertIsInstance(ext_pol, ReferencePolicyV4)
        ext_spec = ext_pol.list_specs()[0]
        rep_ext = run_regime_stress_suite_v4(
            fx.eval_input,
            self.scorer,
            self.sc_cfg,
            self.guard,
            ref_policy=ext_pol,
            ref_spec=ext_spec,
            scenarios=("S1_stop_restart", "S3_unknown_regime_switch", "S6_switch_with_leak"),
            burst_lengths=(1, 5),
            seed=42,
        )
        self.assertTrue(rep_ext.all_passed, msg=str(rep_ext.summary_df))

    def test_negative_probes_catch_swallowing_contamination_and_broken_rollback(self) -> None:
        # 1. Alarm-swallowing guard must fail S3/S6 with swallowed_leak_alarms > 0 and trigger rollback.
        sw_guard = _AlarmSwallowingBrokenGuard()
        rep_sw = run_regime_stress_suite_v4(
            self.rx.eval_input,
            self.scorer,
            self.sc_cfg,
            sw_guard,
            scenarios=("S3_unknown_regime_switch", "S6_switch_with_leak"),
            burst_lengths=(1, 5),
            seed=42,
        )
        self.assertFalse(rep_sw.all_passed)
        s6_sw = rep_sw.summary_df[
            (rep_sw.summary_df["scenario_id"] == "S6_switch_with_leak")
            & (rep_sw.summary_df["burst_len"] == 5)
        ].iloc[0]
        self.assertFalse(bool(s6_sw["passed"]))
        self.assertGreater(int(s6_sw["swallowed_leak_alarms"]), 0)
        self.assertGreater(int(s6_sw["auto_rollbacks"]), 0)
        s6_sw_audit = next(
            row
            for row in rep_sw.diagnostics["rollback_audits"]
            if row["scenario_id"] == "S6_switch_with_leak" and row["burst_len"] == 1
        )
        self.assertEqual(
            s6_sw_audit["first_violation_cycle_idx"],
            s6_sw_audit["first_rollback_cycle_idx"],
        )
        self.assertGreater(int(s6_sw_audit["rollback_next_cycle_checks"]), 0)
        self.assertGreater(int(s6_sw_audit["rollback_next_cycle_violations"]), 0)
        s3_sw_audit = next(
            row
            for row in rep_sw.diagnostics["rollback_audits"]
            if row["scenario_id"] == "S3_unknown_regime_switch" and row["burst_len"] == 0
        )
        self.assertEqual(
            s3_sw_audit["first_violation_cycle_idx"],
            s3_sw_audit["first_rollback_cycle_idx"],
        )
        self.assertTrue(
            any("first_observed_coverage_drop" in event["reason"] for event in s3_sw_audit["events"])
        )

        # 2. Snapshot-contaminating guard must fail with snapshot_contaminations > 0 and trigger rollback.
        ct_guard = _ContaminatingBrokenGuard()
        rep_ct = run_regime_stress_suite_v4(
            self.rx.eval_input,
            self.scorer,
            self.sc_cfg,
            ct_guard,
            scenarios=("S6_switch_with_leak",),
            burst_lengths=(1,),
            seed=42,
        )
        self.assertFalse(rep_ct.all_passed)
        s6_ct = rep_ct.summary_df[rep_ct.summary_df["burst_len"] == 1].iloc[0]
        self.assertFalse(bool(s6_ct["passed"]))
        self.assertGreater(int(s6_ct["snapshot_contaminations"]), 0)
        self.assertGreater(int(s6_ct["auto_rollbacks"]), 0)
        s6_ct_audit = next(
            row
            for row in rep_ct.diagnostics["rollback_audits"]
            if row["scenario_id"] == "S6_switch_with_leak" and row["burst_len"] == 1
        )
        self.assertEqual(
            s6_ct_audit["first_violation_cycle_idx"],
            s6_ct_audit["first_rollback_cycle_idx"],
        )
        self.assertGreater(int(s6_ct_audit["rollback_next_cycle_checks"]), 0)

        # 3. Broken no-op rollback guard must fail rollback_probe.
        nb_guard = _NoOpRollbackBrokenGuard()
        rep_nb = run_regime_stress_suite_v4(
            self.rx.eval_input,
            self.scorer,
            self.sc_cfg,
            nb_guard,
            scenarios=("S6_switch_with_leak",),
            burst_lengths=(1,),
            seed=42,
        )
        self.assertFalse(rep_nb.all_passed)
        self.assertFalse(bool(rep_nb.diagnostics["sub_audits"]["s6_no_feedback_freeze_and_rollback_probe"]["passed"]))

    def test_baseline_threshold_rank_boundary_198_and_199(self) -> None:
        alpha = 0.005
        min_cal_n = 199
        iqr_mult = 5.0
        scale_floor = 0.35

        # 1. n=198 (<199) must fall back to robust IQR threshold; n=199 (>=199) must call calibrate_order_stat_threshold.
        scores_198 = np.linspace(0.5, 1.5, 198, dtype=np.float64)
        sc_198 = np.ones(198, dtype=bool)
        thr_198 = _compute_baseline_threshold(
            scores_198,
            sc_198,
            alpha=alpha,
            min_cal_n=min_cal_n,
            iqr_mult=iqr_mult,
            scale_floor=scale_floor,
        )
        expected_fb_198 = float(
            max(
                float(np.median(scores_198))
                + iqr_mult * max(float(np.quantile(scores_198, 0.75) - np.quantile(scores_198, 0.25)) / 1.349, scale_floor),
                float(np.quantile(scores_198, 0.90)) + 0.5,
            )
        )
        self.assertAlmostEqual(thr_198, expected_fb_198, places=9)
        _, _, _, suff_198 = calibrate_order_stat_threshold(scores_198, alpha, min_cal_n)
        self.assertFalse(suff_198)

        scores_199 = np.append(scores_198, 5.2)
        sc_199 = np.ones(199, dtype=bool)
        exp_thr_199, n_cal_199, rank_199, suff_199 = calibrate_order_stat_threshold(scores_199, alpha, min_cal_n)
        self.assertTrue(suff_199)
        self.assertEqual(n_cal_199, 199)
        self.assertEqual(rank_199, 199)
        self.assertAlmostEqual(exp_thr_199, 5.2, places=9)
        thr_199 = _compute_baseline_threshold(
            scores_199,
            sc_199,
            alpha=alpha,
            min_cal_n=min_cal_n,
            iqr_mult=iqr_mult,
            scale_floor=scale_floor,
        )
        self.assertTrue(math.isfinite(thr_199))
        self.assertAlmostEqual(thr_199, exp_thr_199, places=9)

        # 2. End-to-end run_regime_stress_suite_v4 regression across n=198 and n=199 scorable cycles.
        fx_cal = make_transfer_v4_mini_fixture(state_key="SYN_CAL_RANK", n_fit=24, n_cal=199, n_eval=64, seed=42)
        in_199 = fx_cal.cal_input
        in_198 = in_199.subset(np.arange(198, dtype=np.int64))

        fit_199 = self.scorer.fit(in_199, self.sc_cfg, seed=42)
        raw_199, sc_raw_199 = compute_whole_cycle_max_scores_v3(self.scorer.score(in_199, fit_199), in_199)
        self.assertEqual(int(np.sum(sc_raw_199)), 199)
        _, exp_synthetic_thr, calibration_provenance = _make_synthetic_precalibration_v4(
            self.cfg["stress_suite"]
        )
        self.assertEqual(calibration_provenance["origin"], "configured_controlled_synthetic_precalibration")

        rep_198 = run_regime_stress_suite_v4(
            in_198,
            self.scorer,
            self.sc_cfg,
            self.guard,
            scenarios=("S6_switch_with_leak",),
            burst_lengths=(1,),
            seed=42,
        )
        self.assertTrue(rep_198.all_passed, msg=str(rep_198.summary_df))
        self.assertFalse(bool(rep_198.diagnostics["empirical_regime_shift_evaluable"]))

        rep_199 = run_regime_stress_suite_v4(
            in_199,
            self.scorer,
            self.sc_cfg,
            self.guard,
            scenarios=("S6_switch_with_leak",),
            burst_lengths=(1,),
            seed=42,
        )
        self.assertTrue(rep_199.all_passed, msg=str(rep_199.summary_df))
        self.assertAlmostEqual(
            float(rep_199.diagnostics["base_threshold_used"]),
            round(float(exp_synthetic_thr), 6),
            places=6,
        )
        self.assertAlmostEqual(
            float(rep_198.diagnostics["base_threshold_used"]),
            float(rep_199.diagnostics["base_threshold_used"]),
            places=8,
        )
        self.assertEqual(
            rep_199.diagnostics["threshold_calibration"]["origin"],
            "configured_controlled_synthetic_precalibration",
        )


if __name__ == "__main__":
    unittest.main()
