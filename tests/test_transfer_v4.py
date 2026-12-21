"""Zero-real-data Step 1 unit and contract tests for Round 4 (v4) transfer_v4 interfaces."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import transfer_v4 as transfer_v4_cli  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v4 import (  # noqa: E402
    ALLOWED_DEV_MACHINES,
    COUNTERFACTUAL_IDS_V4,
    FORBIDDEN_INPUT_LABEL_COLS_V4,
    FOUR_LINE_IDS_V4,
    FROZEN_CYCLE_KEY_V4,
    INTERFACE_VERSION_V4,
    PER_TIME_SCORE_COLUMNS_V4,
    REFERENCE_6ARM_IDS_V4,
    REGIME_PROMPT_VALUES_V4,
    REGIME_SCENARIO_IDS_V4,
    SCORABLE_STATUS_VALUES_V4,
    SEGMENT_TAG_VALUES_V4,
    V4_UNIFIED_INPUT_FIELDS,
    V4_UNIFIED_OUTPUT_COLUMNS,
    WEAK_LEAK_5WAY_IDS_V4,
    WEAK_LEAK_Z_OVERLAY_IDS_V4,
    BaselineG1PolicyAdapterV4,
    CycleDecisionV4,
    FeedbackEventV4,
    PhysicalCounterexampleAuditV4,
    RealTimeRouteAModelV3,
    ReferenceDecisionV4,
    ReferencePolicyV4,
    ReferenceSpecV4,
    ReferenceStateV4,
    ReferenceUpdateRecordV4,
    RegimeFeedbackUpdateRecordV4,
    RegimeGuardDecisionV4,
    RegimeGuardStateV4,
    RegimeGuardV4,
    TransferInputV3,
    WeakLeak5WayResultV4,
    WeakLeakProtocolV4,
    assert_v4_dev_scope_allowed,
    assert_v4_holdout_gate_satisfied,
    build_not_applicable_score_frame_v4,
    build_v4_score_frame,
    build_v4_unified_input_view,
    compute_config_hash_v4,
    load_transfer_v4_config,
    make_f1_synthetic_world_v4,
    make_regime_stress_fixture_v4,
    make_transfer_v4_mini_fixture,
    make_weak_leak_counterexample_fixture_v4,
    load_v4_bcd_modules,
    run_contract_check_v4,
    run_dev_replay_v4,
    run_freeze_v4,
    run_reference_replay_v4,
    _evaluate_f4_four_lines_v4,
    _build_h_baseline_repro_check_v4,
    _fpca_parent_replays_from_blind_state_v4,
    upgrade_v3_scores_to_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
    validate_v4_unified_input,
    verify_v4_future_and_label_invariance,
    verify_v4_prefix_invariance,
    verify_v4_restart_resume_invariance,
    verify_v4_stranger_id_invariance,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec, RouteFitResult  # noqa: E402


class _MockGroupBPolicyV4(BaselineG1PolicyAdapterV4):
    """Minimal Group B mock confirming ReferencePolicyV4 supports R1/R2 + state cloning."""

    def list_specs(self) -> list[ReferenceSpecV4]:
        return [
            ReferenceSpecV4(
                policy_id="R1_R2_mock",
                family="R1_R2",
                r1_tie_tol=1e-9,
                r2_block1_n=10,
                r2_block2_n=10,
                r2_allow_short_block_merge=False,
                r2_shadow_only=True,
            )
        ]

    def get_decision(
        self,
        state: ReferenceStateV4,
        *,
        pre_exhaust: dict[str, float] | None = None,
    ) -> ReferenceDecisionV4:
        del pre_exhaust
        return ReferenceDecisionV4(
            state_key=state.state_key,
            policy_id=state.spec.policy_id,
            ready=True,
            threshold=3.2,
            status="r1_matched_active",
            active_mode="shared_r1",
            segment_tag="shared",
            ref_version=f"{INTERFACE_VERSION_V4}|R1_mock",
            ref_accept_time=0.0,
            reason="ok",
            selected_source_key="SYN_SRC1",
            r1_fallback_used=False,
            r2_floor_threshold=float("nan"),
            r2_block1_n=0,
            r2_block2_n=0,
        )


class _MockGroupCWeakLeakV4:
    """Minimal Group C mock confirming WeakLeakProtocolV4 and counterexample stop contract."""

    route: str = "P4A_TP_V4"

    def list_configs(self) -> list[RouteConfigSpec]:
        return [
            RouteConfigSpec(
                route=self.route,
                config_id="P4A_TP_link_3pt",
                input_group="p4a_tp_link",
                is_default_start=True,
                complexity_dim=1,
                requires_valve_p3b=False,
                uses_early_branch=True,
                params={"max_tau_s": 20, "min_consecutive_fresh": 3, "min_bin_cycles": 10},
            )
        ]

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        del seed
        validate_v4_unified_input(train_input)
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={"fit_n": train_input.n_cycles},
        )

    def fit_from_sources(
        self,
        source_inputs: list[TransferInputV3],
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        del seed
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=bool(source_inputs),
            status="ok",
            reason="ok",
            state={"n_sources": len(source_inputs)},
        )

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        if not fit_result.applicable:
            return build_not_applicable_score_frame_v4(eval_input, fit_result.config, fit_result.reason)
        n = eval_input.n_cycles
        offsets = eval_input.curves.p4a_offsets_s
        keep_t = offsets <= 20
        sub_off = offsets[keep_t]
        t_len = len(sub_off)
        tr = eval_input.curves.temp_rise[:, keep_t]
        tf = eval_input.curves.temp_fresh_mask[:, keep_t]
        pf = eval_input.curves.pressure_fresh_mask[:, keep_t]
        valid = np.isfinite(tr) & tf & pf
        score_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        sc_mat = np.zeros((n, t_len), dtype=bool)
        for i in range(n):
            streak = 0
            cur_max = 0.0
            for j in range(t_len):
                if valid[i, j]:
                    streak += 1
                    if streak >= 3:
                        z3 = float(np.min(np.maximum(0.0, tr[i, j - 2 : j + 1])))
                        cur_max = max(cur_max, z3)
                        score_mat[i, j] = cur_max
                        sc_mat[i, j] = True
                else:
                    streak = 0
        return build_v4_score_frame(
            eval_input,
            fit_result.config,
            "p4a_tp_link_3pt",
            score_mat,
            sc_mat,
            offsets_s=sub_off,
            ref_version=f"{INTERFACE_VERSION_V4}|tp_mock",
            ref_accept_time=0.0,
            segment_tag="stable",
            regime_prompt="normal",
            unscorable_reasons="lt3_fresh_tp_points",
        )

    def evaluate_weak_leak_5way_v4(
        self,
        primary_fit_scores: pd.DataFrame,
        primary_cal_scores: pd.DataFrame,
        primary_eval_scores: pd.DataFrame,
        fit_input: TransferInputV3,
        cal_input: TransferInputV3,
        eval_input: TransferInputV3,
        tp_fit_result: RouteFitResult,
        *,
        alpha: float = 0.005,
        min_cal_rank_n: int = 199,
        seed: int = 42,
    ) -> WeakLeak5WayResultV4:
        del primary_fit_scores, primary_cal_scores, fit_input, cal_input, alpha, min_cal_rank_n, seed
        tp_sc = self.score(eval_input, tp_fit_result)
        return WeakLeak5WayResultV4(
            state_key=eval_input.state_key,
            fit_applicable=True,
            joint_threshold=3.0,
            joint_ready=True,
            decisions_by_arm={},
            scores_by_arm={"W_ctrl_orig": primary_eval_scores, "W_tp_only": tp_sc},
        )

    def audit_physical_counterexample_v4(
        self,
        eval_input: TransferInputV3,
        tp_scores_df: pd.DataFrame,
        fit_result: RouteFitResult,
        *,
        suspect_cycle_idx: list[int] | None = None,
    ) -> PhysicalCounterexampleAuditV4:
        del tp_scores_df, fit_result
        cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        flat_n = 0
        if suspect_cycle_idx:
            for cid in suspect_cycle_idx:
                pos = int(np.flatnonzero(cids == int(cid))[0])
                tr20 = eval_input.curves.temp_rise[pos, :21]
                fin = tr20[np.isfinite(tr20)]
                if fin.size > 0 and float(np.max(fin)) < 0.15:
                    flat_n += 1
        stop = flat_n > 0
        return PhysicalCounterexampleAuditV4(
            state_key=eval_input.state_key,
            separable=not stop,
            stop_triggered=stop,
            failure_categories=("flat_temp_zero_rise",) if stop else (),
            missing_evidence=("verified_capsule_id", "valve_semantic_truth", "site_deadline_clock") if stop else (),
            flat_temp_zero_rise_count=flat_n,
            thermal_inertia_lag_count=0,
            pressure_outage_count=0,
            lt3_fresh_tp_count=0,
            early_vacuum_count=0,
            summary_df=pd.DataFrame({"state_key": [eval_input.state_key], "flat_temp_zero_rise_count": [flat_n]}),
            reason="flat_temp_inseparable_stop" if stop else "ok",
        )


class _MockGroupDRegimeGuardV4:
    """Minimal Group D mock confirming two-channel separation & delayed next-cycle feedback."""

    def init_guard_state(
        self,
        state_key: str,
        *,
        initial_snapshot: dict | None = None,
        known_regime_snapshots: dict | None = None,
        scenario_hint: str = "normal",
    ) -> RegimeGuardStateV4:
        del scenario_hint
        snap = dict(initial_snapshot) if initial_snapshot else {"snapshot_id": "init_snap", "ref_accept_time": 0.0}
        return RegimeGuardStateV4(
            state_key=str(state_key),
            active_snapshot_id=str(snap.get("snapshot_id", "init_snap")),
            ref_version=f"{INTERFACE_VERSION_V4}|guard_init",
            ref_accept_time=float(snap.get("ref_accept_time", 0.0)),
            known_snapshots=dict(known_regime_snapshots or {}),
            last_verified_snapshot=snap,
        )

    def assess_pre_exhaust_cycle(
        self,
        state: RegimeGuardStateV4,
        cycle_meta: dict,
        pre_exhaust_channels: dict[str, float],
        quality_flags: dict[str, bool],
        pre_exhaust_meta: dict,
    ) -> RegimeGuardDecisionV4:
        del pre_exhaust_channels, quality_flags
        cid = int(cycle_meta["cycle_idx"])
        if bool(pre_exhaust_meta.get("collection_anomaly_flag", False)):
            return RegimeGuardDecisionV4(
                state_key=state.state_key,
                cycle_idx=cid,
                regime_prompt="acquisition_or_identity_suspect",
                segment_tag="switch",
                active_snapshot_id=state.active_snapshot_id,
                ref_version=state.ref_version,
                ref_accept_time=state.ref_accept_time,
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=("temp", "valve"),
                local_reject_applied=True,
                rollback_recommended=False,
                reason="collection_anomaly_detected",
            )
        if not bool(pre_exhaust_meta.get("recipe_verified", True)):
            return RegimeGuardDecisionV4(
                state_key=state.state_key,
                cycle_idx=cid,
                regime_prompt="unknown_regime_shift",
                segment_tag="switch",
                active_snapshot_id=state.active_snapshot_id,
                ref_version=state.ref_version,
                ref_accept_time=state.ref_accept_time,
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=(),
                local_reject_applied=False,
                rollback_recommended=False,
                reason="unknown_recipe_shadow_only",
            )
        return RegimeGuardDecisionV4(
            state_key=state.state_key,
            cycle_idx=cid,
            regime_prompt="normal",
            segment_tag="stable",
            active_snapshot_id=state.active_snapshot_id,
            ref_version=state.ref_version,
            ref_accept_time=state.ref_accept_time,
            allow_snapshot_write=not state.freeze_updates,
            allow_candidate_promotion=False,
            freeze_updates=state.freeze_updates,
            shadow_only=True,
            suspect_channels=(),
            local_reject_applied=False,
            rollback_recommended=False,
            reason="ok",
        )

    def step_post_cycle_feedback(
        self,
        state: RegimeGuardStateV4,
        *,
        cycle_idx: int,
        start_sec: float,
        cycle_score: float,
        leak_alarm: bool,
        scorable: bool,
        guard_decision: RegimeGuardDecisionV4,
        delayed_feedback_events: list[FeedbackEventV4] = (),
    ) -> tuple[RegimeGuardStateV4, RegimeFeedbackUpdateRecordV4]:
        del cycle_score
        admitted: list[int] = []
        for ev in delayed_feedback_events:
            if ev.confirmed_normal is True and ev.feedback_arrival_time <= float(start_sec) + 1e-9:
                if not guard_decision.freeze_updates and not leak_alarm and scorable:
                    admitted.append(int(ev.cycle_idx))
        nxt = RegimeGuardStateV4(
            state_key=state.state_key,
            active_snapshot_id=state.active_snapshot_id,
            ref_version=state.ref_version,
            ref_accept_time=float(start_sec) if admitted else state.ref_accept_time,
            freeze_updates=guard_decision.freeze_updates,
            shadow_only=True,
            step_count=state.step_count + 1,
            known_snapshots=dict(state.known_snapshots),
            admitted_feedback_cycles=state.admitted_feedback_cycles + tuple(admitted),
            quarantined_cycles=state.quarantined_cycles + ((int(cycle_idx),) if leak_alarm or not scorable else ()),
            rollback_count=state.rollback_count,
            last_verified_snapshot=state.last_verified_snapshot,
        )
        rec = RegimeFeedbackUpdateRecordV4(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            eval_clock_s=float(start_sec),
            action="admitted_delayed_feedback" if admitted else "frozen_or_pending",
            admitted_cycle_indices=tuple(admitted),
            quarantined_this_cycle=bool(leak_alarm or not scorable),
            rollback_triggered=False,
            freeze_updates_after=nxt.freeze_updates,
            ref_version_after=nxt.ref_version,
            ref_accept_time_after=nxt.ref_accept_time,
            reason=guard_decision.reason,
        )
        return nxt, rec

    def rollback_to_verified_snapshot(self, state: RegimeGuardStateV4, *, reason: str = "rollback") -> RegimeGuardStateV4:
        return RegimeGuardStateV4(
            state_key=state.state_key,
            active_snapshot_id=str((state.last_verified_snapshot or {}).get("snapshot_id", "init_snap")),
            ref_version=f"{state.ref_version}|rollback",
            ref_accept_time=float((state.last_verified_snapshot or {}).get("ref_accept_time", 0.0)),
            freeze_updates=True,
            shadow_only=True,
            step_count=state.step_count,
            rollback_count=state.rollback_count + 1,
            last_verified_snapshot=state.last_verified_snapshot,
            extra={"rollback_reason": str(reason)},
        )

    def serialize_guard_state(self, state: RegimeGuardStateV4) -> dict:
        return {"state_key": state.state_key, "step_count": state.step_count}

    def deserialize_guard_state(self, payload: dict) -> RegimeGuardStateV4:
        return RegimeGuardStateV4(
            state_key=str(payload["state_key"]),
            active_snapshot_id="init_snap",
            ref_version=f"{INTERFACE_VERSION_V4}|deser",
            ref_accept_time=0.0,
            step_count=int(payload["step_count"]),
        )


class TestTransferV4Contract(unittest.TestCase):
    """Comprehensive Step 1 tests for Round 4 interfaces, causality, isolation, and B/C/D contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.transfer_cfg, cls.core_cfg = load_transfer_v4_config(ROOT / "configs" / "transfer_v4.yaml")
        cls.world = make_f1_synthetic_world_v4(seed=42, core_cfg=cls.core_cfg, transfer_cfg=cls.transfer_cfg)
        cls.fx = cls.world.fixtures[cls.world.target_key]

    def test_no_top_level_or_static_bcd_imports(self) -> None:
        src_path = ROOT / "src" / "capsule_leak_pred" / "evaluation" / "transfer_v4.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {
            "reference_v4",
            "weak_leak_v4",
            "regime_guard_v4",
            "regime_stress_v4",
            "auto_reference_v3",
            "compensation_v3",
            "onboarding_v3",
            "sequence_v3",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for f in forbidden:
                    self.assertNotIn(f, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for f in forbidden:
                        self.assertNotIn(f, alias.name)

    def test_scope_isolation_and_cu410_holdout_lock(self) -> None:
        self.assertEqual(ALLOWED_DEV_MACHINES, ("CU109", "CU119", "CU308"))
        assert_v4_dev_scope_allowed(["CU109", "CU119", "CU308"], self.transfer_cfg)
        with self.assertRaises(ValueError):
            assert_v4_dev_scope_allowed(["CU412"], self.transfer_cfg)
        with self.assertRaises(ValueError):
            assert_v4_dev_scope_allowed(["CUG02"], self.transfer_cfg)
        with self.assertRaises(PermissionError):
            assert_v4_dev_scope_allowed(["CU410"], self.transfer_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dummy = tmp_root / "mod.py"
            dummy.write_text("x = 1\n", encoding="utf-8")
            sha_ok = hashlib.sha256(dummy.read_bytes()).hexdigest()
            mp = tmp_root / "freeze_manifest.json"
            with self.assertRaises(PermissionError):
                assert_v4_holdout_gate_satisfied(mp, tmp_root)
            mp.write_text(
                json.dumps(
                    {
                        "f3_selection_gate_passed": True,
                        "frozen_candidate_id": "Z_R1_R2",
                        "independent_review_passed": True,
                        "independent_review_signoff": "GroupE_OK",
                        "source_sha256": {"mod.py": sha_ok},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(assert_v4_holdout_gate_satisfied(mp, tmp_root)["frozen_candidate_id"], "Z_R1_R2")

    def test_posthoc_loads_fpca_parent_replays_from_blind_state(self) -> None:
        parent_replays = {"Z_R1_R2_combo": object()}
        self.assertIs(
            _fpca_parent_replays_from_blind_state_v4({"fpca_parent_6arm": parent_replays}),
            parent_replays,
        )
        self.assertEqual(_fpca_parent_replays_from_blind_state_v4({}), {})
        self.assertEqual(_fpca_parent_replays_from_blind_state_v4({"fpca_parent_6arm": None}), {})

    def test_unified_input_10_fields_and_frozen_unique_key(self) -> None:
        self.assertEqual(FROZEN_CYCLE_KEY_V4, ("anon_machine_key", "cycle_idx", "start_sec"))
        self.assertEqual(len(V4_UNIFIED_INPUT_FIELDS), 10)
        self.assertEqual(len(V4_UNIFIED_OUTPUT_COLUMNS), 13)
        validate_v4_unified_input(self.fx.eval_input)
        view = build_v4_unified_input_view(self.fx.eval_input)
        for field_name in V4_UNIFIED_INPUT_FIELDS:
            self.assertIn(field_name, view)
        self.assertEqual(view["anon_machine_key"], self.fx.state_key)
        self.assertTrue(bool(np.all(view["t_arr"] >= view["t_obs"] - 1e-9)))
        pre_m = ~pd.Series(view["stage"]).isin(["P4A", "B_P4B"]).to_numpy(dtype=bool)
        self.assertTrue(bool(np.all(np.isnan(view["t0"][pre_m]))))

        for col in FORBIDDEN_INPUT_LABEL_COLS_V4:
            self.assertNotIn(col, self.fx.eval_input.cycles.columns)
            self.assertNotIn(col, self.fx.eval_input.require_observations().columns)

        bad_cyc = self.fx.eval_input.cycles.copy()
        bad_cyc["feedback_y"] = 0
        bad_bundle = self.fx.eval_input.bundle
        from capsule_leak_pred.features.joint_inputs import JointInputBundle

        bad_in = TransferInputV3(
            state_key=self.fx.state_key,
            split_role="eval",
            fold_id=0,
            bundle=JointInputBundle(
                machine=bad_bundle.machine,
                split_role=bad_bundle.split_role,
                fold_id=bad_bundle.fold_id,
                cycles=bad_cyc,
                curves=bad_bundle.curves,
                fit_ref=bad_bundle.fit_ref,
            ),
            metadata=self.fx.eval_input.metadata,
        )
        with self.assertRaises(ValueError):
            validate_v4_unified_input(bad_in)

    def test_unified_output_13_fields_and_causality_validation(self) -> None:
        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        fit_a = rt.fit(self.fx.fit_input, cfg_a, seed=42)
        sc_v3 = rt.score(self.fx.eval_input, fit_a)
        sc_v4 = upgrade_v3_scores_to_v4(sc_v3, self.fx.eval_input, cfg_a)
        validate_v4_score_frame(sc_v4, self.fx.eval_input, cfg_a)
        self.assertTrue(all(c in sc_v4.columns for c in PER_TIME_SCORE_COLUMNS_V4))
        self.assertEqual(sc_v4["config_hash"].iloc[0], compute_config_hash_v4(cfg_a))

        # Reject future ref_accept_time > cycle start_sec.
        bad_acc = sc_v4.copy()
        bad_acc.loc[bad_acc.index[0], "ref_accept_time"] = float(bad_acc["start_sec"].iloc[0]) + 10.0
        with self.assertRaises(ValueError):
            validate_v4_score_frame(bad_acc, self.fx.eval_input, cfg_a)

        # Reject invalid segment_tag / scorable_status / regime_prompt.
        bad_seg = sc_v4.copy()
        bad_seg.loc[bad_seg.index[0], "segment_tag"] = "bad_segment"
        with self.assertRaises(ValueError):
            validate_v4_score_frame(bad_seg, self.fx.eval_input, cfg_a)

        # Reject inconsistent margin.
        bad_mar = sc_v4.copy()
        sc_idx = bad_mar.index[bad_mar["scorable"].to_numpy(dtype=bool)][0]
        bad_mar.loc[sc_idx, "threshold"] = 2.0
        bad_mar.loc[sc_idx, "margin"] = 999.0
        with self.assertRaises(ValueError):
            validate_v4_score_frame(bad_mar, self.fx.eval_input, cfg_a)

    def test_invariance_suite_and_replay_v4(self) -> None:
        rt = RealTimeRouteAModelV3(include_fresh_control=True, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        pol = BaselineG1PolicyAdapterV4()
        spec = pol.list_specs()[0]

        self.assertTrue(verify_v4_prefix_invariance(rt, cfg_a, rt.fit(self.fx.fit_input, cfg_a), self.fx.eval_input)["passed"])
        self.assertTrue(verify_v4_future_and_label_invariance(self.fx, rt, cfg_a, pol, spec)["passed"])
        self.assertTrue(
            verify_v4_stranger_id_invariance(
                self.world.target_h_input, rt, cfg_a, pol, spec,
                target_history=self.world.target_h_history, scenario="H",
            )["passed"]
        )
        self.assertTrue(
            verify_v4_restart_resume_invariance(
                self.world.target_h_input, rt, cfg_a, pol, spec,
                target_history=self.world.target_h_history, scenario="H",
            )["passed"]
        )

    def test_mock_bcd_protocols_and_synthetic_fixtures(self) -> None:
        self.assertEqual(len(REFERENCE_6ARM_IDS_V4), 6)
        self.assertEqual(len(COUNTERFACTUAL_IDS_V4), 5)
        self.assertEqual(len(WEAK_LEAK_5WAY_IDS_V4), 5)
        self.assertEqual(len(WEAK_LEAK_Z_OVERLAY_IDS_V4), 2)
        self.assertEqual(len(REGIME_SCENARIO_IDS_V4), 6)
        self.assertEqual(len(FOUR_LINE_IDS_V4), 4)
        self.assertIn("scorable", SCORABLE_STATUS_VALUES_V4)
        self.assertIn("shared", SEGMENT_TAG_VALUES_V4)
        self.assertIn("unknown_regime_shift", REGIME_PROMPT_VALUES_V4)

        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cfg_a = rt.list_configs()[0]

        # Group B protocol + clone_state + two-channel replay.
        pol_b = _MockGroupBPolicyV4()
        self.assertIsInstance(pol_b, ReferencePolicyV4)
        spec_b = pol_b.list_specs()[0]
        pr_b = pol_b.fit_source_prior(
            self.world.source_fit_inputs, self.world.source_cal_inputs, rt, cfg_a, spec_b
        )
        st_b = pol_b.init_target_state(self.world.target_z_input.state_key, cfg_a.config_id, spec_b, prior=pr_b)
        st_clone = pol_b.clone_state(st_b)
        self.assertEqual(st_clone.state_key, st_b.state_key)

        # Group D protocol + two-channel separation (regime_prompt never swallows leak alarm).
        rx = make_regime_stress_fixture_v4(seed=42)
        guard_d = _MockGroupDRegimeGuardV4()
        self.assertIsInstance(guard_d, RegimeGuardV4)
        res_bd = run_reference_replay_v4(
            rx.eval_input,
            rt,
            cfg_a,
            pol_b,
            spec_b,
            prior=pr_b,
            scenario="Z",
            regime_guard=guard_d,
            feedback_events_by_cycle=rx.feedback_events_by_cycle,
        )
        validate_v4_cycle_decisions(res_bd.decisions, rx.eval_input)
        self.assertIn("unknown_regime_shift", set(res_bd.decisions.regime_prompts.tolist()))
        self.assertIn("acquisition_or_identity_suspect", set(res_bd.decisions.regime_prompts.tolist()))
        # Verify S3 unknown_regime_switch cycles still remain scorable (not suppressed!).
        s3_cid = rx.scenario_cycle_map["S3_unknown_regime_switch"][0]
        s3_pos = int(np.flatnonzero(res_bd.decisions.cycle_idx == s3_cid)[0])
        self.assertTrue(bool(res_bd.decisions.scorable[s3_pos]))

        class GuardThresholdOverride(_MockGroupDRegimeGuardV4):
            def assess_pre_exhaust_cycle(self, *args, **kwargs):
                decision = super().assess_pre_exhaust_cycle(*args, **kwargs)
                return replace(decision, alarm_threshold=1e12)

        res_thr = run_reference_replay_v4(
            rx.eval_input,
            rt,
            cfg_a,
            pol_b,
            spec_b,
            prior=pr_b,
            scenario="Z",
            regime_guard=GuardThresholdOverride(),
            feedback_events_by_cycle=rx.feedback_events_by_cycle,
        )
        ready_thr = np.asarray(res_thr.decisions.ready, dtype=bool)
        self.assertTrue(bool(np.any(ready_thr)))
        self.assertTrue(bool(np.all(res_thr.decisions.thresholds[ready_thr] == 1e12)))
        self.assertFalse(bool(np.any(res_thr.decisions.alarm[ready_thr])))
        self.assertTrue(bool(res_thr.threshold_timeline.loc[ready_thr, "guard_alarm_threshold_applied"].all()))
        reject_thr = np.asarray(
            res_thr.decisions.regime_prompts == "acquisition_or_identity_suspect", dtype=bool
        )
        if np.any(reject_thr):
            self.assertFalse(bool(np.any(res_thr.threshold_timeline.loc[reject_thr, "guard_alarm_threshold_applied"])))
            self.assertFalse(bool(np.any(res_thr.decisions.ready[reject_thr])))

        # Group C protocol + counterexample inseparable flat-temp stop.
        cx = make_weak_leak_counterexample_fixture_v4(seed=42)
        mod_c = _MockGroupCWeakLeakV4()
        self.assertIsInstance(mod_c, WeakLeakProtocolV4)
        cfg_c = mod_c.list_configs()[0]
        fit_c = mod_c.fit(cx.fit_input, cfg_c, seed=42)
        sc_c = mod_c.score(cx.eval_input, fit_c)
        validate_v4_score_frame(sc_c, cx.eval_input, cfg_c)
        self.assertTrue(verify_v4_prefix_invariance(mod_c, cfg_c, fit_c, cx.eval_input)["passed"])

        # <3 consecutive fresh TP points cycle must be unscorable in TP-link mock.
        lt3_rows = sc_c[sc_c["cycle_idx"] == cx.lt3_fresh_tp_cid]
        self.assertFalse(bool(lt3_rows["scorable"].any()))

        # Inseparable flat-temp counterexample triggers immediate stop with missing evidence.
        aud_stop = mod_c.audit_physical_counterexample_v4(
            cx.eval_input, sc_c, fit_c, suspect_cycle_idx=[cx.inseparable_flat_cid]
        )
        self.assertTrue(aud_stop.stop_triggered)
        self.assertFalse(aud_stop.separable)
        self.assertGreater(len(aud_stop.missing_evidence), 0)

    def test_check_contract_zero_workspace_writes_and_cli(self) -> None:
        exp_v4_dir = ROOT / "experiments" / "reference_weak_leak_v4"
        existed_before = exp_v4_dir.exists()
        res = run_contract_check_v4(ROOT, self.transfer_cfg, self.core_cfg, output_dir=None)
        self.assertTrue(res["manifest"]["all_contract_checks_passed"], msg=str(res["audit"]))
        self.assertTrue(res["manifest"]["synthetic_only"])
        self.assertFalse(res["manifest"]["contains_real_data"])
        self.assertFalse(res["manifest"]["workspace_written"])
        self.assertEqual(transfer_v4_cli.main(["--check-contract"]), 0)
        self.assertEqual(transfer_v4_cli.main(["--holdout"]), 2)
        if not existed_before:
            self.assertFalse(exp_v4_dir.exists())

    def test_f4_independent_line_verdicts_and_veto_unit(self) -> None:
        dev_mcs = ["CU109", "CU119", "CU308"]

        def _row(mc: str, scen: str, pid: str, cid: str, bm: str, win: str, fh: int, ft: int, fp: int, sc: int, lost: str = "") -> dict:
            rate = round(1000.0 * fp / float(sc), 4) if sc > 0 else float("nan")
            return {
                "machine": mc,
                "scenario": scen,
                "policy_id": pid,
                "config_id": cid,
                "branch_mode": bm,
                "eval_window": win,
                "first_hit": fh,
                "first_tires": ft,
                "fp": fp,
                "norm_scorable": sc,
                "norm_total": sc,
                "eval_cycles": sc + 100,
                "fp_per_1000": rate,
                "boot_fp_ci_lo_per_1000": 0.0,
                "boot_fp_ci_hi_per_1000": rate + 1.0,
                "lost_first_event_ids": lost,
                "gained_first_event_ids": "NONE",
                "lost_first_event_ids_vs_Z_G3_FPCA_orig": "NONE",
                "gained_first_event_ids_vs_Z_G3_FPCA_orig": "NONE",
                "r2_shared_state_verified": True,
            }

        mm_rows = [
            _row("POOLED_DEV", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", 19, 20, 5, 7642),
            _row("CU109", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", 8, 8, 4, 2914),
            _row("CU119", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", 5, 6, 1, 2787),
            _row("CU308", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", 6, 6, 0, 1941),
            _row("POOLED_DEV", "H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a", "FULL_ONBOARDING", 19, 20, 3, 7642),
            _row("POOLED_DEV", "H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a_guarded", "FULL_ONBOARDING", 19, 20, 3, 7642),
            _row("POOLED_DEV", "H", "G1_local_T2", "A_rt_r20", "guarded_observed", "FULL_ONBOARDING", 19, 20, 5, 7642),
            # Z baseline + passing Z_R1_R2_combo
            _row("POOLED_DEV", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 18, 20, 30, 7642),
            _row("CU109", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 8, 8, 24, 2914),
            _row("CU109", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "W3_Nov21_27", 2, 2, 16, 744),
            _row("CU119", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 5, 6, 5, 2787),
            _row("CU308", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 5, 6, 1, 1941),
            _row("POOLED_DEV", "Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup", "FULL_ONBOARDING", 18, 20, 29, 7642),
            _row("CU109", "Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup", "FULL_ONBOARDING", 8, 8, 23, 2914),
            _row("CU119", "Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup", "FULL_ONBOARDING", 5, 6, 3, 2787),
            _row("CU308", "Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup", "FULL_ONBOARDING", 5, 6, 3, 1941),
            _row("POOLED_DEV", "Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 19, 20, 10, 7642),
            # The pooled rate is below 5‰, but CU109 is above its per-machine budget.
            _row("POOLED_DEV", "Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "FULL_ONBOARDING", 19, 20, 24, 7642),
            _row("CU109", "Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "FULL_ONBOARDING", 8, 8, 18, 2914),
            _row("CU119", "Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "FULL_ONBOARDING", 5, 6, 3, 2787),
            dict(
                _row("CU308", "Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "FULL_ONBOARDING", 6, 6, 3, 1941),
                gained_first_event_ids_vs_Z_G3_FPCA_orig="308_missed_first_tire",
                gained_first_count_vs_Z_G3_FPCA_orig=1,
            ),
            _row("CU109", "Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 8, 8, 8, 2914),
            _row("CU109", "Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "W3_Nov21_27", 2, 2, 2, 744),
            _row("CU119", "Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 5, 6, 2, 2787),
            _row("CU308", "Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "FULL_ONBOARDING", 6, 6, 0, 1941),
        ]
        mm_df = pd.DataFrame(mm_rows)

        weak_df = pd.DataFrame(
            [
                {
                    "machine": mc,
                    "arm_id": arm,
                    "first_hit": 5 if mc == "CU119" else (8 if mc == "CU109" else 6),
                    "first_tires": 6 if mc == "CU119" else (8 if mc == "CU109" else 6),
                    "fp": 1,
                    "norm_scorable": 2500,
                    "fp_per_1000": 0.4,
                    "physical_stop_triggered": (mc == "CU119" and arm in ("W_tp_only", "W_merged_joint")),
                    "rescued_missed_h_first_n": 0,
                    "cluster_only_subseq_valid": (mc == "CU119"),
                }
                for mc in dev_mcs
                for arm in WEAK_LEAK_5WAY_IDS_V4
            ]
        )
        reg_df = pd.DataFrame(
            [
                {"is_simulated": False, "swallowed_leak_alarms": 0, "snapshot_contaminations": 0, "passed": True}
            ]
        )
        ref_2x2_df, verdicts = _evaluate_f4_four_lines_v4(
            mm_df, weak_df, reg_df, {1: True, 2: True, 3: True}, True, self.transfer_cfg
        )
        self.assertFalse(ref_2x2_df.empty)
        self.assertEqual(verdicts["Z_onboarding"]["frozen_candidate_id"], "NONE")
        self.assertEqual(verdicts["Z_onboarding"]["conclusion_level"], "部分改善")
        a_only_row = ref_2x2_df[ref_2x2_df["arm_id"] == "Z_R1_R2_combo"].iloc[0]
        self.assertTrue(bool(a_only_row["diagnostic_only"]))
        self.assertFalse(bool(a_only_row["all_z_gates_passed"]))
        hybrid_row = ref_2x2_df[
            ref_2x2_df["arm_id"] == "Z_R1_R2_combo_G3_FPCA_parent"
        ].iloc[0]
        self.assertFalse(bool(hybrid_row["all_z_gates_passed"]))
        self.assertIn("paired_per_machine_Z_FPCA_parent_gate_failed", str(hybrid_row["veto_reasons"]))
        z_pair_gate = json.loads(hybrid_row["paired_gate_vs_Z_G3_FPCA_orig"])
        self.assertFalse(z_pair_gate["machines"]["CU109"]["checks"]["per_machine_fp_budget"])
        self.assertEqual(verdicts["H_adaptation"]["frozen_candidate_id"], "NONE")
        self.assertEqual(verdicts["weak_leak_p4a_tp"]["frozen_candidate_id"], "NONE")
        self.assertEqual(verdicts["regime_switching"]["frozen_candidate_id"], "NONE")

        # When h_repro_ok=False (ranking stopped), ALL 4 lines freeze NONE.
        _, verdicts_stopped = _evaluate_f4_four_lines_v4(
            mm_df, weak_df, reg_df, {1: True, 2: True, 3: True}, False, self.transfer_cfg
        )
        for lid in FOUR_LINE_IDS_V4:
            self.assertEqual(verdicts_stopped[lid]["frozen_candidate_id"], "NONE")

    def test_z_fpca_reproduction_requires_exact_real_branch_and_policy_id(self) -> None:
        wrong_parent = pd.DataFrame(
            [
                {
                    "scenario": "Z",
                    "eval_window": "FULL_ONBOARDING",
                    "machine": mc,
                    "policy_id": "Z_G3_T2_orig",
                    "config_id": "D_temp_pc3_joint",
                    "branch_mode": "g3_fpca_with_a_startup",
                    "first_hit": 18,
                    "first_tires": 20,
                    "fp": 29,
                    "norm_scorable": 7642,
                }
                for mc in ("CU109", "CU119", "CU308", "POOLED_DEV")
            ]
        )
        repro_df, repro_ok = _build_h_baseline_repro_check_v4(
            wrong_parent, [], self.transfer_cfg
        )
        self.assertFalse(repro_ok)
        z109 = repro_df[repro_df["check"] == "Z_G3_FPCA_CU109"].iloc[0]
        self.assertFalse(bool(z109["exact_match"]))
        self.assertEqual(z109["actual"], "missing_or_duplicate")

        correct_policy_missing_metric = wrong_parent.copy()
        correct_policy_missing_metric["policy_id"] = "Z_G3_FPCA_orig"
        correct_policy_missing_metric.loc[
            correct_policy_missing_metric["machine"] == "CU308", "first_hit"
        ] = np.nan
        repro_missing, repro_missing_ok = _build_h_baseline_repro_check_v4(
            correct_policy_missing_metric, [], self.transfer_cfg
        )
        self.assertFalse(repro_missing_ok)
        z308 = repro_missing[repro_missing["check"] == "Z_G3_FPCA_CU308"].iloc[0]
        self.assertFalse(bool(z308["exact_match"]))
        self.assertEqual(z308["actual"], "missing_or_nonfinite_metrics")

    def test_step3_bcd_dynamic_integration_and_freeze_on_synthetic_world(self) -> None:
        mods = load_v4_bcd_modules(self.transfer_cfg)
        self.assertIn("reference_v4", mods)
        self.assertIn("weak_leak_v4", mods)
        self.assertIn("regime_stress_v4", mods)

        tel_map = {
            "CU109": self.world.fixtures["SYN_SRC1"].base.telemetry,
            "CU119": self.world.fixtures["SYN_TGT"].base.telemetry,
            "CU308": self.world.fixtures["SYN_SRC2"].base.telemetry,
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_out = Path(tmp)
            with mock.patch(
                "capsule_leak_pred.evaluation.transfer_v4.load_dev_telemetry_v3",
                side_effect=lambda mc, root, tcfg, ccfg: tel_map[mc],
            ):
                rc_rep = transfer_v4_cli.main(
                    ["--replay-dev", "--no-resume", "--output-dir", str(tmp_out), "--run-id", "syn_v4"]
                )
                self.assertEqual(rc_rep, 0)
                rc_frz = transfer_v4_cli.main(
                    ["--freeze", "--output-dir", str(tmp_out), "--run-id", "syn_v4"]
                )
                self.assertEqual(rc_frz, 0)

            run_dir = tmp_out / "syn_v4"
            for req_file in self.transfer_cfg["outputs"]["required_formal_files"]:
                self.assertTrue((run_dir / req_file).exists(), msg=f"Missing deliverable {req_file}")
            self.assertTrue((tmp_out / "freeze_manifest.json").exists())
            self.assertTrue((run_dir / "configs" / "transfer_v4.yaml").exists())

            manifest = json.loads((run_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["holdout_machine"], "CU410")
            self.assertFalse(manifest["independent_review_passed"])
            self.assertEqual(manifest["independent_review_signoff"], "")
            self.assertTrue(manifest["cu412_cug02_isolated"])
            self.assertTrue(manifest["ranking_stopped"])
            for lid in FOUR_LINE_IDS_V4:
                self.assertEqual(manifest["frozen_candidates_by_line"][lid], "NONE")

            # Verify paired_attribution.csv stays strictly label-free and anonymous.
            pa_cols = set(pd.read_csv(run_dir / "paired_attribution.csv", nrows=0, encoding="utf-8").columns)
            for bad_c in FORBIDDEN_INPUT_LABEL_COLS_V4:
                self.assertNotIn(bad_c, pa_cols)

            # Verify regime_stress.csv strictly separates observed vs controlled simulated records.
            reg_df = pd.read_csv(run_dir / "regime_stress.csv", encoding="utf-8")
            self.assertFalse(reg_df.empty)
            self.assertTrue(bool((~reg_df["is_simulated"]).any()))
            self.assertTrue(bool(reg_df["is_simulated"].any()))
            self.assertEqual(
                len(manifest["predictions_before_labels_parquets"]),
                3,
            )


if __name__ == "__main__":
    unittest.main()
