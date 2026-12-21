"""Zero-real-data unit and contract tests for Round 3 (v3) transfer_v3 F0/F1/F3/F4 interfaces."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.transfer_v3 import (
    ARCHETYPE_NAMES_V3,
    CAUSAL_OBS_COLUMNS_V3,
    F1_OUTER_FOLDS,
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    FPCAR20FallbackScorerV3,
    INTERFACE_VERSION_V3,
    NEW_MACHINE_WIRING_REQUIREMENTS,
    PER_TIME_SCORE_COLUMNS_V3,
    SEQUENCE_INPUT_COLUMNS_V3,
    TRANSFER_CYCLE_META_COLUMNS_V3,
    AutoRefDecisionV3,
    AutoRefSpecV3,
    AutoRefStateV3,
    AutoRefUpdateRecordV3,
    AutoReferencePolicyV3,
    BaselineG1FixedPolicyV3,
    CausalScorerV3,
    CrossCycleSequenceModelV3,
    RealTimeRouteAModelV3,
    SequenceFitResultV3,
    SequenceScoreResultV3,
    SourcePriorV3,
    SourceReferenceSummaryV3,
    TargetHistorySeedV3,
    TransferInputV3,
    V2ScorerAdapterV3,
    ValveAuditProviderV3,
    ValveChannelAuditV3,
    anonymize_transfer_input,
    assert_holdout_gate_satisfied,
    assert_v3_dev_scope_allowed,
    build_f1_scenario_splits,
    build_not_applicable_score_frame_v3,
    build_per_time_score_frame_v3,
    check_bcd_modules_available,
    compute_day_block_bootstrap_fp,
    compute_replay_fingerprint_v3,
    evaluate_transfer_decisions_v3,
    extract_sequence_input_from_scores_v3,
    load_transfer_v3_config,
    load_v3_bcd_modules,
    make_f1_synthetic_fold_fixture,
    make_transfer_v3_fixture,
    make_truncated_transfer_samples,
    merge_supplement_branch_decisions_v3,
    run_contract_check_v3,
    run_freeze_v3,
    run_holdout_v3,
    run_transfer_replay_v3,
    split_telemetry_and_labels_v3,
    validate_per_time_scores_v3,
    validate_telemetry_temporal_consistency,
    verify_future_batch_and_label_invariance,
    verify_interleaved_state_isolation,
    verify_restart_resume_invariance,
    verify_stranger_id_invariance,
    verify_transfer_prefix_invariance,
    verify_zero_history_target_isolation,
)
from capsule_leak_pred.evaluation.transfer_v3 import (
    _evaluate_f3_selection_gates,
    _parse_bool_flag_v3,
    _read_replay_deliverables_v3,
    _run_g3_fpca_with_a_fallback_z_v3,
)
from capsule_leak_pred.features.joint_inputs import MachineTelemetry, RouteConfigSpec, RouteFitResult
from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model


class _MockGroupBG2Policy(BaselineG1FixedPolicyV3):
    """Minimal G2 shared-to-local blending mock validating Group B's frozen contract."""

    def list_specs(self) -> list[AutoRefSpecV3]:
        return [
            AutoRefSpecV3(
                policy_id="G2_shared_blend_mock",
                family="G2",
                alpha=0.005,
                min_cal_rank_n=199,
                rolling_window_w=200,
                min_target_blend_n=20,
                blend_shrinkage_k=50.0,
                quarantine_alarms=True,
                quarantine_unscorable=True,
            )
        ]

    def init_target_state(
        self,
        state_key: str,
        config_id: str,
        spec: AutoRefSpecV3,
        *,
        prior: SourcePriorV3 | None = None,
        target_history: TargetHistorySeedV3 | None = None,
        scenario: str = "Z",
    ) -> AutoRefStateV3:
        del target_history
        ready = bool(prior is not None and prior.applicable and np.isfinite(prior.prior_scale) and prior.prior_scale > 0)
        mode = "source_only" if ready else "waiting"
        return AutoRefStateV3(
            state_key=str(state_key),
            config_id=str(config_id),
            spec=spec,
            prior=prior,
            scenario=str(scenario),
            active_mode=mode,
            ready=ready,
            ref_version=f"{INTERFACE_VERSION_V3}|{spec.policy_id}|{mode}|n=0",
        )

    def get_threshold(self, state: AutoRefStateV3) -> AutoRefDecisionV3:
        if state.prior is None or not state.prior.applicable:
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=state.spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status="no_reliable_scale",
                active_mode="waiting",
                ref_version=state.ref_version,
                reason="missing_source_prior",
                target_valid_n=len(state.update_queue),
                blend_weight_w=0.0,
                local_cal_n=0,
                local_ready=False,
            )
        n = len(state.update_queue)
        if n < state.spec.min_target_blend_n:
            w = 0.0
            m_mix = state.prior.prior_median
            s_mix = state.prior.prior_scale
            mode = "source_only"
            status = "source_active"
        else:
            arr = np.asarray(state.update_queue, dtype=np.float64)
            m_loc = float(np.median(arr))
            iqr_loc = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))
            s_loc = max(iqr_loc / 1.349, state.prior.resolution_floor)
            w = float(n) / float(n + state.spec.blend_shrinkage_k)
            m_mix = (1.0 - w) * state.prior.prior_median + w * m_loc
            s_mix = (1.0 - w) * state.prior.prior_scale + w * s_loc
            mode = "blended"
            status = "blended_active"
        thr = float(m_mix + state.prior.prior_std_threshold_h * s_mix)
        return AutoRefDecisionV3(
            state_key=state.state_key,
            policy_id=state.spec.policy_id,
            ready=True,
            threshold=thr,
            status=status,
            active_mode=mode,
            ref_version=state.ref_version,
            reason="ok",
            target_valid_n=n,
            blend_weight_w=w,
            local_cal_n=0,
            local_ready=False,
            m_active=m_mix,
            s_active=s_mix,
        )

    def update_after_cycle(
        self,
        state: AutoRefStateV3,
        *,
        cycle_idx: int,
        day: int,
        start_sec: float,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        quality_valid: bool = True,
        suspected_switch: bool = False,
    ) -> tuple[AutoRefStateV3, AutoRefUpdateRecordV3]:
        del start_sec
        before = self.get_threshold(state)
        q = list(state.update_queue)
        quarantined = bool(alarm or not quality_valid or not np.isfinite(cycle_score) or suspected_switch)
        if not quarantined:
            q.append(float(cycle_score))
            if state.spec.rolling_window_w > 0:
                q = q[-state.spec.rolling_window_w :]
            action = "admitted_update"
        elif alarm:
            action = "quarantined_alarm"
        else:
            action = "quarantined_unscorable"
        step_next = state.step_count + 1
        mode_after = "blended" if len(q) >= state.spec.min_target_blend_n else "source_only"
        rv_after = f"{INTERFACE_VERSION_V3}|{state.spec.policy_id}|{mode_after}|n={len(q)}|step={step_next}"
        nxt = AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode=mode_after,
            ready=state.ready,
            ref_version=rv_after,
            step_count=step_next,
            update_queue=tuple(q),
            quarantined_alarm_count=state.quarantined_alarm_count + int(bool(alarm)),
            quarantined_unscorable_count=state.quarantined_unscorable_count + int(not bool(scorable)),
            admitted_count=state.admitted_count + int(not quarantined),
        )
        after = self.get_threshold(nxt)
        rec = AutoRefUpdateRecordV3(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=state.spec.policy_id,
            action=action,
            admitted_to_update_queue=not quarantined,
            admitted_to_bootstrap_queue=bool(quality_valid and np.isfinite(cycle_score)),
            switched_between_cycles=False,
            active_mode_before=before.active_mode,
            active_mode_after=after.active_mode,
            threshold_before=before.threshold,
            threshold_after=after.threshold,
            bootstrap_divergence=0.0,
            ref_version_after=rv_after,
            reason=action,
        )
        return nxt, rec


class _MockGroupCCompensationModel:
    """Minimal W1/W2 hold-stage compensation mock validating Group C's frozen contract."""

    route: str = "W_COMP"

    def list_configs(self) -> list[RouteConfigSpec]:
        return [
            RouteConfigSpec(
                route="W_COMP",
                config_id="W2_mock_press_recovery",
                input_group="hold_valve_pressure",
                is_default_start=True,
                complexity_dim=2,
                requires_valve_p3b=True,
                uses_early_branch=True,
                params={"response_lag_s": 6.0},
            )
        ]

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        del seed
        obs = train_input.require_observations()
        hold = obs[obs["stage"].isin(["P2A", "P2B", "P3B"]) & obs["valve_valid"].to_numpy(dtype=bool)]
        v_vals = hold["valve_pct"].to_numpy(dtype=np.float64)
        if v_vals.size < 20 or float(np.std(v_vals)) < 0.1:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason="valve_missing_or_constant",
            )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={"v_base": float(np.median(v_vals)), "lag_s": float(config.params.get("response_lag_s", 6.0))},
        )

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        if not fit_result.applicable:
            return build_not_applicable_score_frame_v3(eval_input, fit_result.config, fit_result.reason)
        obs = eval_input.require_observations()
        v_base = float(fit_result.state["v_base"])
        lag_s = float(fit_result.state["lag_s"])
        rows: list[dict[str, object]] = []
        hold_by_cid = {
            int(c): grp
            for c, grp in obs[obs["stage"].isin(["P2A", "P2B", "P3B"])].groupby("cycle_idx", sort=False)
        }
        for c_row in eval_input.cycles[["cycle_idx", "start_sec"]].itertuples(index=False):
            cid = int(c_row.cycle_idx)
            grp = hold_by_cid.get(cid)
            if grp is None or grp.empty:
                rows.append(
                    {
                        "state_key": eval_input.state_key,
                        "cycle_idx": cid,
                        "config_id": fit_result.config.config_id,
                        "branch": "w2_press_recovery",
                        "obs_time_s": float(c_row.start_sec),
                        "arrival_time_s": float(c_row.start_sec),
                        "evidence_time_s": float(c_row.start_sec),
                        "rel_t0_s": float("nan"),
                        "stage": "UNSCORABLE",
                        "raw_score": float("nan"),
                        "threshold": float("nan"),
                        "scorable": False,
                        "reason": "no_hold_stage_obs",
                        "ref_version": f"{INTERFACE_VERSION_V3}|W2_mock",
                        "action_id": -1,
                        "action_time_s": float("nan"),
                    }
                )
                continue
            v_ok = grp["valve_valid"].to_numpy(dtype=bool) & grp["pressure_valid"].to_numpy(dtype=bool)
            sub = grp.loc[v_ok]
            if len(sub) < 10:
                rows.append(
                    {
                        "state_key": eval_input.state_key,
                        "cycle_idx": cid,
                        "config_id": fit_result.config.config_id,
                        "branch": "w2_press_recovery",
                        "obs_time_s": float(c_row.start_sec),
                        "arrival_time_s": float(c_row.start_sec),
                        "evidence_time_s": float(c_row.start_sec),
                        "rel_t0_s": float("nan"),
                        "stage": "UNSCORABLE",
                        "raw_score": float("nan"),
                        "threshold": float("nan"),
                        "scorable": False,
                        "reason": "insufficient_valid_hold_points",
                        "ref_version": f"{INTERFACE_VERSION_V3}|W2_mock",
                        "action_id": -1,
                        "action_time_s": float("nan"),
                    }
                )
                continue
            # Emit strictly at response arrival time (>= action_time_s + lag_s), never backdated.
            act_row = sub.iloc[0]
            act_t = float(act_row["obs_time_s"])
            resp_rows = sub[sub["obs_time_s"] >= act_t + lag_s]
            if resp_rows.empty:
                rows.append(
                    {
                        "state_key": eval_input.state_key,
                        "cycle_idx": cid,
                        "config_id": fit_result.config.config_id,
                        "branch": "w2_press_recovery",
                        "obs_time_s": act_t,
                        "arrival_time_s": float(act_row["arrival_time_s"]),
                        "evidence_time_s": float(act_row["arrival_time_s"]),
                        "rel_t0_s": float("nan"),
                        "stage": "UNSCORABLE",
                        "raw_score": float("nan"),
                        "threshold": float("nan"),
                        "scorable": False,
                        "reason": "no_response_in_5_7s",
                        "ref_version": f"{INTERFACE_VERSION_V3}|W2_mock",
                        "action_id": 0,
                        "action_time_s": act_t,
                    }
                )
                continue
            rr = resp_rows.iloc[0]
            score_v = max(0.0, float(sub["valve_pct"].max() - v_base))
            rows.append(
                {
                    "state_key": eval_input.state_key,
                    "cycle_idx": cid,
                    "config_id": fit_result.config.config_id,
                    "branch": "w2_press_recovery",
                    "obs_time_s": float(rr["obs_time_s"]),
                    "arrival_time_s": float(rr["arrival_time_s"]),
                    "evidence_time_s": float(rr["arrival_time_s"]),
                    "rel_t0_s": float("nan"),
                    "stage": str(rr["stage"]),
                    "raw_score": score_v,
                    "threshold": float("nan"),
                    "scorable": True,
                    "reason": "",
                    "ref_version": f"{INTERFACE_VERSION_V3}|W2_mock",
                    "action_id": 0,
                    "action_time_s": act_t,
                }
            )
        return pd.DataFrame(rows)

    def audit_valve_channel(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> ValveChannelAuditV3:
        obs = eval_input.require_observations()
        v = obs["valve_pct"].to_numpy(dtype=np.float64)
        fin = v[np.isfinite(v)]
        return ValveChannelAuditV3(
            state_key=eval_input.state_key,
            valve_present=fin.size > 0,
            valve_active=bool(fit_result.applicable),
            semantic_classification="valve_signal_unverified",
            value_min=float(np.min(fin)) if fin.size else float("nan"),
            value_max=float(np.max(fin)) if fin.size else float("nan"),
            value_std=float(np.std(fin)) if fin.size else float("nan"),
            min_positive_step=0.1,
            fresh_rate_hold=0.5,
            fresh_rate_p4a=0.1,
            n_actions_total=eval_input.n_cycles,
            median_valid_duration_s=30.0,
            per_cycle_diagnostics=pd.DataFrame({"state_key": [eval_input.state_key], "cycle_idx": [0]}),
        )


class _MockGroupDSequenceModel:
    """Minimal W4 cross-cycle CUSUM mock validating Group D's frozen contract."""

    def fit(self, train_seq_df: pd.DataFrame, *, seed: int = 42) -> SequenceFitResultV3:
        del seed
        ok = train_seq_df["hold_scorable"].to_numpy(dtype=bool) & np.isfinite(
            train_seq_df["hold_resid_summary"].to_numpy(dtype=np.float64)
        )
        vals = train_seq_df.loc[ok, "hold_resid_summary"].to_numpy(dtype=np.float64)
        cap_rate = float(train_seq_df["capsule_id_verified"].mean()) if len(train_seq_df) else 0.0
        rec_rate = float(train_seq_df["recipe_verified"].mean()) if len(train_seq_df) else 0.0
        formal_ok = bool(cap_rate >= 1.0 and rec_rate >= 1.0 and vals.size >= 5)
        center = float(np.median(vals)) if vals.size else 0.0
        iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)) if vals.size >= 4 else 1.0
        scale = max(iqr / 1.349, 0.25)
        return SequenceFitResultV3(
            applicable=vals.size >= 5,
            formal_claim_allowed=formal_ok,
            status="ok" if formal_ok else "identity_or_process_unverified",
            reason="ok" if formal_ok else "missing_verified_capsule_or_recipe_id",
            center=center,
            scale=scale,
            tolerance_k=0.5,
            fit_valid_n=int(vals.size),
            capsule_verified_rate=cap_rate,
            recipe_verified_rate=rec_rate,
        )

    def score_stream(
        self,
        eval_seq_df: pd.DataFrame,
        fit_result: SequenceFitResultV3,
        *,
        allow_unverified_exploratory: bool = False,
    ) -> SequenceScoreResultV3:
        sk = str(eval_seq_df["state_key"].iloc[0]) if not eval_seq_df.empty else "EMPTY"
        if not fit_result.formal_claim_allowed and not allow_unverified_exploratory:
            return SequenceScoreResultV3(
                state_key=sk,
                formal_claim_allowed=False,
                exploratory_only=False,
                status="identity_or_process_unverified",
                reason=fit_result.reason,
                scores_df=pd.DataFrame(
                    {
                        "cycle_idx": eval_seq_df["cycle_idx"].to_numpy(dtype=np.int64),
                        "z_cycle": np.full(len(eval_seq_df), np.nan),
                        "w4_cusum_k05": np.full(len(eval_seq_df), np.nan),
                        "w4_prev1_ctrl": np.full(len(eval_seq_df), np.nan),
                        "segment_id": np.zeros(len(eval_seq_df), dtype=np.int64),
                        "reset_reason": np.full(len(eval_seq_df), "identity_unverified", dtype=object),
                        "scorable": np.zeros(len(eval_seq_df), dtype=bool),
                    }
                ),
                segment_breaks_n=len(eval_seq_df),
            )
        n = len(eval_seq_df)
        z_arr = np.full(n, np.nan, dtype=np.float64)
        s_arr = np.full(n, np.nan, dtype=np.float64)
        p1_arr = np.full(n, np.nan, dtype=np.float64)
        seg_arr = np.zeros(n, dtype=np.int64)
        rst_arr = np.full(n, "", dtype=object)
        sc_arr = np.zeros(n, dtype=bool)
        cur_s = 0.0
        prev_z = float("nan")
        prev_cap = None
        prev_rec = None
        seg_id = 0
        breaks = 0
        for i, r in enumerate(eval_seq_df.itertuples(index=False)):
            reset_r = ""
            if bool(r.bladder_change_flag) or (prev_cap is not None and str(r.capsule_id) != prev_cap):
                reset_r = "bladder_change"
            elif prev_rec is not None and str(r.recipe_id) != prev_rec:
                reset_r = "recipe_change"
            elif bool(r.long_stop_flag):
                reset_r = "long_stop"
            elif not bool(r.hold_scorable) or not np.isfinite(float(r.hold_resid_summary)):
                reset_r = "unscorable_gap"
            if reset_r:
                cur_s = 0.0
                prev_z = float("nan")
                seg_id += 1
                breaks += 1
                rst_arr[i] = reset_r
            prev_cap = str(r.capsule_id)
            prev_rec = str(r.recipe_id)
            seg_arr[i] = seg_id
            if bool(r.hold_scorable) and np.isfinite(float(r.hold_resid_summary)):
                zi = (float(r.hold_resid_summary) - fit_result.center) / fit_result.scale
                cur_s = max(0.0, cur_s + zi - fit_result.tolerance_k)
                z_arr[i] = zi
                s_arr[i] = cur_s
                p1_arr[i] = 0.5 * (zi + prev_z) if np.isfinite(prev_z) else zi
                prev_z = zi
                sc_arr[i] = True
        return SequenceScoreResultV3(
            state_key=sk,
            formal_claim_allowed=fit_result.formal_claim_allowed,
            exploratory_only=not fit_result.formal_claim_allowed,
            status="ok",
            reason="ok",
            scores_df=pd.DataFrame(
                {
                    "cycle_idx": eval_seq_df["cycle_idx"].to_numpy(dtype=np.int64),
                    "z_cycle": z_arr,
                    "w4_cusum_k05": s_arr,
                    "w4_prev1_ctrl": p1_arr,
                    "segment_id": seg_arr,
                    "reset_reason": rst_arr,
                    "scorable": sc_arr,
                }
            ),
            segment_breaks_n=breaks,
        )


class TestTransferV3Contract(unittest.TestCase):
    """Comprehensive synthetic unit and contract tests for v3 Group A Step 1 deliverables."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.transfer_cfg, cls.core_cfg = load_transfer_v3_config(ROOT / "configs" / "transfer_v3.yaml")
        cls.world = make_f1_synthetic_fold_fixture(
            seed=42, core_cfg=cls.core_cfg, transfer_cfg=cls.transfer_cfg
        )
        cls.fx = cls.world.fixtures[cls.world.target_key]

    def test_no_top_level_bcd_imports(self) -> None:
        src_path = ROOT / "src" / "capsule_leak_pred" / "evaluation" / "transfer_v3.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"auto_reference_v3", "compensation_v3", "onboarding_v3", "sequence_v3"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for f in forbidden:
                    self.assertNotIn(f, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for f in forbidden:
                        self.assertNotIn(f, alias.name)

    def test_scope_isolation_and_holdout_hard_gates(self) -> None:
        # Allowed dev machines pass; CU412/CUG02 disabled; CU410 hard-isolated.
        assert_v3_dev_scope_allowed(["CU109", "CU119", "CU308"], self.transfer_cfg)
        with self.assertRaises(ValueError):
            assert_v3_dev_scope_allowed(["CU412"], self.transfer_cfg)
        with self.assertRaises(ValueError):
            assert_v3_dev_scope_allowed(["CUG02"], self.transfer_cfg)
        with self.assertRaises(PermissionError):
            assert_v3_dev_scope_allowed(["CU410"], self.transfer_cfg)

        # Holdout gate must reject missing manifest, failed F3 gate, missing review signoff, and hash drift.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dummy_src = tmp_root / "src_dummy.py"
            dummy_src.write_text("x = 1\n", encoding="utf-8")
            import hashlib

            sha_ok = hashlib.sha256(dummy_src.read_bytes()).hexdigest()
            mp = tmp_root / "freeze_manifest.json"
            with self.assertRaises(PermissionError):
                assert_holdout_gate_satisfied(mp, tmp_root)

            # Fails F3 selection gate.
            mp.write_text(
                json.dumps(
                    {
                        "f3_selection_gate_passed": False,
                        "frozen_candidate_id": "G3_A_rt",
                        "independent_review_passed": True,
                        "independent_review_signoff": "E_OK",
                        "source_sha256": {"src_dummy.py": sha_ok},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                assert_holdout_gate_satisfied(mp, tmp_root)

            # Fails independent review gate.
            mp.write_text(
                json.dumps(
                    {
                        "f3_selection_gate_passed": True,
                        "frozen_candidate_id": "G3_A_rt",
                        "independent_review_passed": False,
                        "independent_review_signoff": "",
                        "source_sha256": {"src_dummy.py": sha_ok},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                assert_holdout_gate_satisfied(mp, tmp_root)

            # Passes when all gates and hashes match.
            mp.write_text(
                json.dumps(
                    {
                        "f3_selection_gate_passed": True,
                        "frozen_candidate_id": "G3_A_rt",
                        "independent_review_passed": True,
                        "independent_review_signoff": "GroupE_Pass_2026-12-17",
                        "source_sha256": {"src_dummy.py": sha_ok},
                    }
                ),
                encoding="utf-8",
            )
            loaded = assert_holdout_gate_satisfied(mp, tmp_root)
            self.assertEqual(loaded["frozen_candidate_id"], "G3_A_rt")

            # Hash drift immediately blocks holdout again.
            dummy_src.write_text("x = 2\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                assert_holdout_gate_satisfied(mp, tmp_root)

    def test_label_isolation_and_temporal_consistency_guard(self) -> None:
        for col in FORBIDDEN_INPUT_LABEL_COLS_V3:
            self.assertNotIn(col, self.fx.eval_input.cycles.columns)
            self.assertNotIn(col, self.fx.eval_input.require_observations().columns)
        for col in TRANSFER_CYCLE_META_COLUMNS_V3:
            self.assertIn(col, self.fx.eval_input.cycles.columns)
        self.assertEqual(list(self.fx.eval_input.require_observations().columns), list(CAUSAL_OBS_COLUMNS_V3))
        self.assertEqual(list(self.fx.sequence_eval_df.columns), list(SEQUENCE_INPUT_COLUMNS_V3))

        # Injecting label into TransferInputV3 raises ValueError.
        bad_obs = self.fx.eval_input.require_observations().copy()
        bad_obs["y"] = 0
        with self.assertRaises(ValueError):
            TransferInputV3(
                state_key=self.fx.state_key,
                split_role="eval",
                fold_id=0,
                bundle=self.fx.eval_input.bundle,
                metadata=self.fx.eval_input.metadata,
                observations=bad_obs,
            )

        # Temporal inconsistency (decreasing starts) fails fast.
        bad_starts = self.fx.telemetry.starts.copy()
        bad_starts[5] = bad_starts[4] - 10
        bad_tel = MachineTelemetry(
            machine="SYN_BAD",
            starts=bad_starts,
            cycle_idx=self.fx.telemetry.cycle_idx,
            y=self.fx.telemetry.y,
            days=self.fx.telemetry.days,
            dates=self.fx.telemetry.dates,
            pressure=self.fx.telemetry.pressure,
            temp=self.fx.telemetry.temp,
            temp_is_fresh=self.fx.telemetry.temp_is_fresh,
            valve=self.fx.telemetry.valve,
            valve_source=self.fx.telemetry.valve_source,
            temp_source_type=self.fx.telemetry.temp_source_type,
            epoch_sec=self.fx.telemetry.epoch_sec,
        )
        with self.assertRaises(ValueError):
            validate_telemetry_temporal_consistency(bad_tel)

    def test_f0_edge_archetypes_dual_clock_and_truncation(self) -> None:
        for arch in ARCHETYPE_NAMES_V3:
            self.assertIn(arch, self.fx.archetype_cycle_idx)
            self.assertGreater(len(self.fx.archetype_cycle_idx[arch]), 0)

        obs = self.fx.eval_input.require_observations()
        # rel_t0_s strictly NaN before P4A/B_P4B.
        pre = obs[~obs["stage"].isin(["P4A", "B_P4B"])]
        self.assertTrue(np.all(np.isnan(pre["rel_t0_s"].to_numpy(dtype=np.float64))))
        self.assertTrue(np.all(obs["arrival_time_s"].to_numpy(dtype=np.float64) >= obs["obs_time_s"].to_numpy(dtype=np.float64) - 1e-9))

        # Verify out_of_order_arrival archetype actually contains an out-of-order arrival pair.
        ooo_cid = self.fx.archetype_cycle_idx["out_of_order_arrival"][0]
        ooo_obs = obs[obs["cycle_idx"] == ooo_cid].sort_values("obs_time_s")
        self.assertTrue(bool(np.any(np.diff(ooo_obs["arrival_time_s"].to_numpy(dtype=np.float64)) < 0.0)))

        # Verify pressure_outage archetype has NaN pressure during P3B while preserving valid anchor.
        po_cid = self.fx.archetype_cycle_idx["pressure_outage"][0]
        po_obs = obs[(obs["cycle_idx"] == po_cid) & (obs["stage"] == "P3B")]
        self.assertTrue(bool(np.any(~po_obs["pressure_valid"].to_numpy(dtype=bool))))

        # Verify valve-constant machine variant marks valve inactive.
        fx_const = self.world.fixtures["SYN_SRC2"]
        self.assertFalse(fx_const.fit_ref.channel_availability.valve_active_p3b)
        self.assertFalse(fx_const.fit_ref.channel_availability.valve_active_p4a)

        # Dual-clock arrival truncation drops delayed packet.
        delay_cid = self.fx.archetype_cycle_idx["positive_arrival_delay"][0]
        ev_cids = self.fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        pos = int(np.flatnonzero(ev_cids == delay_cid)[0])
        one = self.fx.eval_input.subset(np.array([pos], dtype=np.int64))
        t0 = float(one.cycles["anchor_sec"].iat[0])
        cut_in = one.truncate_at_arrival_time(t0 + 12.0)
        cut_obs = cut_in.require_observations()
        self.assertTrue(bool((cut_obs["arrival_time_s"].to_numpy(dtype=np.float64) <= t0 + 12.0 + 1e-9).all()))
        # tau=8 had +10s delay -> arrives at t0+18 > t0+12, so tau=8 must be absent.
        self.assertFalse(bool(np.any(cut_obs["rel_t0_s"].to_numpy(dtype=np.float64) == 8.0)))

        snaps = make_truncated_transfer_samples(self.fx.eval_input, cutoffs=(10, 20))
        self.assertEqual(set(snaps.keys()), {10, 20})

    def test_validate_per_time_scores_v3_rejects_violations(self) -> None:
        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        fit_r = rt.fit(self.fx.fit_input, cfg_a)
        sc = rt.score(self.fx.eval_input, fit_r)
        validate_per_time_scores_v3(sc, self.fx.eval_input, cfg_a)
        self.assertTrue(all(c in sc.columns for c in PER_TIME_SCORE_COLUMNS_V3))

        # Backdated evidence_time_s < action_time_s must fail.
        bad_act = sc.copy()
        bad_act["action_time_s"] = bad_act["evidence_time_s"] + 5.0
        with self.assertRaises(ValueError):
            validate_per_time_scores_v3(bad_act, self.fx.eval_input, cfg_a)

        # evidence_time_s < arrival_time_s must fail.
        bad_ev = sc.copy()
        bad_ev.loc[bad_ev.index[0], "evidence_time_s"] = bad_ev.loc[bad_ev.index[0], "arrival_time_s"] - 1.0
        with self.assertRaises(ValueError):
            validate_per_time_scores_v3(bad_ev, self.fx.eval_input, cfg_a)

        # scorable=False with finite raw_score must fail.
        bad_nan = sc.copy()
        u_ix = bad_nan.index[~bad_nan["scorable"].to_numpy(dtype=bool)]
        self.assertGreater(len(u_ix), 0)
        bad_nan.loc[u_ix[0], "raw_score"] = 0.0
        with self.assertRaises(ValueError):
            validate_per_time_scores_v3(bad_nan, self.fx.eval_input, cfg_a)

    def test_f1_splits_and_invariance_suite(self) -> None:
        self.assertEqual(len(F1_OUTER_FOLDS), 3)
        blind_map = {
            "CU109": self.world.fixtures["SYN_SRC1"].blind_telemetry,
            "CU308": self.world.fixtures["SYN_SRC2"].blind_telemetry,
            "CU119": self.world.fixtures["SYN_TGT"].blind_telemetry,
        }
        sp_h = build_f1_scenario_splits(F1_OUTER_FOLDS[0], blind_map, self.core_cfg, self.transfer_cfg, scenario="H")
        self.assertIsNotNone(sp_h.target_fit_input)
        self.assertIsNotNone(sp_h.target_cal_input)
        sp_z = build_f1_scenario_splits(F1_OUTER_FOLDS[0], blind_map, self.core_cfg, self.transfer_cfg, scenario="Z")
        self.assertIsNone(sp_z.target_fit_input)
        self.assertIsNone(sp_z.target_cal_input)
        sp_z2 = build_f1_scenario_splits(
            F1_OUTER_FOLDS[0], blind_map, self.core_cfg, self.transfer_cfg, scenario="Z2", z2_start_day=20
        )
        self.assertEqual(sp_z2.onboarding_start_day, 20)
        self.assertTrue(bool((sp_z2.target_eval_input.cycles["day"].to_numpy(dtype=np.int64) >= 20).all()))

        rt = RealTimeRouteAModelV3(include_fresh_control=True, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        pol = BaselineG1FixedPolicyV3()
        spec = pol.list_specs()[0]

        self.assertTrue(verify_transfer_prefix_invariance(rt, cfg_a, rt.fit(self.fx.fit_input, cfg_a), self.fx.eval_input)["passed"])
        self.assertTrue(verify_future_batch_and_label_invariance(self.fx, rt, cfg_a, pol, spec)["passed"])
        self.assertTrue(
            verify_stranger_id_invariance(
                self.world.target_h_input, rt, cfg_a, pol, spec, target_history=self.world.target_h_history, scenario="H"
            )["passed"]
        )
        self.assertTrue(
            verify_restart_resume_invariance(
                self.world.target_h_input, rt, cfg_a, pol, spec, target_history=self.world.target_h_history, scenario="H"
            )["passed"]
        )
        self.assertTrue(
            verify_interleaved_state_isolation(
                {k: self.world.fixtures[k].eval_input for k in ("SYN_SRC1", "SYN_SRC2", "SYN_TGT")},
                rt,
                cfg_a,
                pol,
                spec,
                scenario="Z",
            )["passed"]
        )
        self.assertTrue(verify_zero_history_target_isolation(self.world, rt, cfg_a, pol, spec)["passed"])

    def test_mock_bcd_contracts_and_posthoc_evaluation(self) -> None:
        # Group B mock (G2 blending) + stranger ID + restart + zero-history isolation.
        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        pol_b = _MockGroupBG2Policy()
        self.assertIsInstance(pol_b, AutoReferencePolicyV3)
        spec_b = pol_b.list_specs()[0]
        prior_b = pol_b.fit_source_prior(self.world.source_summaries_a_rt, spec_b)
        self.assertTrue(prior_b.applicable)
        self.assertEqual(len(prior_b.per_source_thresholds), 2)

        res_z = run_transfer_replay_v3(
            self.world.target_z_input, rt, cfg_a, pol_b, spec_b, prior=prior_b, target_history=None, scenario="Z"
        )
        self.assertTrue(bool(res_z.decisions.ready.all()))
        self.assertTrue(verify_stranger_id_invariance(self.world.target_z_input, rt, cfg_a, pol_b, spec_b, prior=prior_b, scenario="Z")["passed"])
        self.assertTrue(verify_restart_resume_invariance(self.world.target_z_input, rt, cfg_a, pol_b, spec_b, prior=prior_b, scenario="Z")["passed"])

        # Group C mock (W2 delayed response) + constant-valve not_applicable + A+W supplement merge.
        mod_c = _MockGroupCCompensationModel()
        self.assertIsInstance(mod_c, CausalScorerV3)
        self.assertIsInstance(mod_c, ValveAuditProviderV3)
        cfg_c = mod_c.list_configs()[0]
        fit_c_ok = mod_c.fit(self.fx.fit_input, cfg_c)
        self.assertTrue(fit_c_ok.applicable)
        sc_c = mod_c.score(self.fx.eval_input, fit_c_ok)
        validate_per_time_scores_v3(sc_c, self.fx.eval_input, cfg_c)
        audit_c = mod_c.audit_valve_channel(self.fx.eval_input, fit_c_ok)
        self.assertTrue(audit_c.valve_active)

        fit_c_const = mod_c.fit(self.world.fixtures["SYN_SRC2"].fit_input, cfg_c)
        self.assertFalse(fit_c_const.applicable)
        sc_c_const = mod_c.score(self.world.fixtures["SYN_SRC2"].eval_input, fit_c_const)
        validate_per_time_scores_v3(sc_c_const, self.world.fixtures["SYN_SRC2"].eval_input, cfg_c)
        self.assertFalse(bool(sc_c_const["scorable"].any()))

        merged = merge_supplement_branch_decisions_v3(
            res_z.decisions, sc_c, self.world.target_z_input, supp_threshold=3.0, supp_branch_label="w2_mock"
        )
        # Strong-signal-first: every primary A alarm must be preserved.
        self.assertTrue(bool(np.all(merged["merged"].alarm[res_z.decisions.alarm])))
        self.assertTrue(bool(np.array_equal(merged["branch_off_control"].alarm, res_z.decisions.alarm)))

        # C -> D sequence bridge + Group D mock (W4 CUSUM verified vs unverified identity).
        bridged_seq = extract_sequence_input_from_scores_v3(self.fx.eval_input, sc_c)
        self.assertEqual(list(bridged_seq.columns), list(SEQUENCE_INPUT_COLUMNS_V3))
        mod_d = _MockGroupDSequenceModel()
        self.assertIsInstance(mod_d, CrossCycleSequenceModelV3)
        fit_d = mod_d.fit(self.fx.sequence_fit_df)
        self.assertTrue(fit_d.formal_claim_allowed)
        out_d = mod_d.score_stream(self.fx.sequence_eval_df, fit_d)
        self.assertTrue(out_d.formal_claim_allowed)
        self.assertGreater(out_d.segment_breaks_n, 0)  # bladder_change and restart trigger breaks

        unver_fit = self.fx.sequence_fit_df.copy()
        unver_fit["capsule_id_verified"] = False
        fit_d_unver = mod_d.fit(unver_fit)
        self.assertFalse(fit_d_unver.formal_claim_allowed)
        out_d_unver = mod_d.score_stream(self.fx.sequence_eval_df, fit_d_unver, allow_unverified_exploratory=False)
        self.assertFalse(out_d_unver.formal_claim_allowed)
        self.assertFalse(bool(out_d_unver.scores_df["scorable"].any()))

        # Post-hoc Group A evaluation (including Z2 cross-boundary event exclusion & day-block bootstrap).
        eval_h = evaluate_transfer_decisions_v3(
            res_z.decisions,
            self.world.target_label_store,
            self.world.target_z_input.cycles,
            self.transfer_cfg,
            ref_decisions=res_z.decisions,
            onboarding_start_day=6,
        )
        self.assertEqual(eval_h["summary"]["machine"], "SYN_TGT")
        self.assertEqual(len(eval_h["cold_start_bins"]), 5)
        self.assertEqual(len(eval_h["weekly"]), 4)
        self.assertGreater(eval_h["summary"]["n_prod_days"], 0)

        # Cross-boundary Z2 test starting at day 27: day-26->day-27 event must report as cross_boundary_subseq only.
        d27_mask = self.world.target_z_input.cycles["day"].to_numpy(dtype=np.int64) >= 27
        z2_27_in = self.world.target_z_input.subset(d27_mask)
        res_z2_27 = run_transfer_replay_v3(
            z2_27_in, rt, cfg_a, pol_b, spec_b, prior=prior_b, target_history=None, scenario="Z2"
        )
        eval_z2_27 = evaluate_transfer_decisions_v3(
            res_z2_27.decisions,
            self.world.target_label_store,
            z2_27_in.cycles,
            self.transfer_cfg,
            onboarding_start_day=27,
        )
        self.assertEqual(eval_z2_27["summary"]["first_tires"], 0)
        self.assertEqual(eval_z2_27["summary"]["cross_boundary_subseq_tires"], 1)

        # V2 FPCA adapter smoke test on TransferInputV3.
        fpca_v3 = V2ScorerAdapterV3(make_fpca_model(), state_prefix="v1_fpca")
        d_pc3 = next(c for c in fpca_v3.list_configs() if c.config_id == "D_temp_pc3_joint")
        fit_fpca = fpca_v3.fit(self.fx.fit_input, d_pc3, seed=42)
        sc_fpca = fpca_v3.score(self.fx.eval_input, fit_fpca)
        validate_per_time_scores_v3(sc_fpca, self.fx.eval_input, d_pc3)

    def test_run_contract_check_v3_and_wiring_spec(self) -> None:
        self.assertGreaterEqual(len(NEW_MACHINE_WIRING_REQUIREMENTS), 6)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_contract_check_v3(ROOT, self.transfer_cfg, self.core_cfg, output_dir=Path(tmp))
            self.assertTrue(res["manifest"]["all_contract_checks_passed"], msg=str(res["audit"]))
            self.assertTrue(res["manifest"]["synthetic_only"])
            self.assertFalse(res["manifest"]["contains_real_data"])
            trunc_dir = Path(res["truncated_samples_dir"])
            cyc_pq = pd.read_parquet(trunc_dir / "synthetic_cycles.parquet")
            for forbidden in FORBIDDEN_INPUT_LABEL_COLS_V3:
                self.assertNotIn(forbidden, cyc_pq.columns)
            obs_pq = pd.read_parquet(trunc_dir / "synthetic_observations_full.parquet")
            self.assertEqual(list(obs_pq.columns), list(CAUSAL_OBS_COLUMNS_V3))
            sc_pq = pd.read_parquet(trunc_dir / "synthetic_a_rt_scores_eval.parquet")
            self.assertTrue(all(c in sc_pq.columns for c in PER_TIME_SCORE_COLUMNS_V3))

    def test_step2_dynamic_bcd_modules_and_real_synthetic_integration(self) -> None:
        bcd = check_bcd_modules_available(self.transfer_cfg)
        self.assertTrue(all(bcd.values()), msg=str(bcd))
        mods = load_v3_bcd_modules(self.transfer_cfg)
        pol = mods["auto_reference_v3"].make_auto_reference_policy()
        comp = mods["compensation_v3"].make_compensation_model()
        seq = mods["sequence_v3"].make_sequence_model()
        onb = mods["onboarding_v3"]

        rt = RealTimeRouteAModelV3()
        cfg_a = next(c for c in rt.list_configs() if c.config_id == "A_rt_r20")
        specs = {s.policy_id: s for s in pol.list_specs()}
        self.assertTrue(
            {"G0_source_frozen", "G1_local_T0", "G1_local_T2", "G2_shared_blend", "G3_shared_to_local_T2"}.issubset(specs.keys())
        )

        # Test G3 prior + Z replay + Z2 + audit + compact capacity via real B & D modules.
        prior_g3 = pol.fit_source_prior(self.world.source_summaries_a_rt, specs["G3_shared_to_local_T2"])
        res_g3 = run_transfer_replay_v3(
            self.world.target_z_input, rt, cfg_a, pol, specs["G3_shared_to_local_T2"], prior=prior_g3, scenario="Z"
        )
        self.assertEqual(len(res_g3.decisions.cycle_idx), self.world.target_z_input.n_cycles)

        z2_out = onb.run_z2_onboarding_sensitivity(
            self.world.target_z_input, prior_g3, pol, specs["G3_shared_to_local_T2"], rt, cfg_a, start_days=(13, 20), seed=42
        )
        self.assertEqual(tuple(z2_out.summary_df["start_day"].tolist()), (13, 20))

        aud = onb.run_onboarding_audit_v3(
            self.world.target_z_input,
            prior_g3,
            pol,
            specs["G3_shared_to_local_T2"],
            rt,
            cfg_a,
            peer_inputs=[self.world.fixtures["SYN_SRC1"].eval_input.subset(np.arange(15))],
            seed=42,
        )
        self.assertEqual(aud.manual_intervention_count, 0)
        self.assertTrue(aud.all_passed, msg=str(aud.audit_table_df))

        cap_df = onb.run_capacity_benchmark_v3(
            self.world.target_z_input,
            prior_g3,
            pol,
            specs["G3_shared_to_local_T2"],
            rt,
            cfg_a,
            state_counts=(2, 4),
            n_cycles_per_state=5,
            seed=42,
        )
        self.assertEqual(cap_df["n_states"].tolist(), [2, 4])
        self.assertTrue(bool(cap_df["capacity_only_no_sample_inflation"].all()))

        # Test C (W0-W3) & C->D (W4) end-to-end on synthetic fixture.
        w_cfgs = {c.config_id: c for c in comp.list_configs()}
        w1_fit = comp.fit(self.fx.fit_input, w_cfgs["W1_valve_peak"], seed=42)
        audit_w0 = comp.audit_valve_channel(self.fx.eval_input, w1_fit)
        self.assertTrue(audit_w0.valve_present)

        a_fit = rt.fit(self.fx.fit_input, cfg_a, seed=42)
        t_hist = mods["auto_reference_v3"].build_target_history_seed_v3(
            self.fx.fit_input, self.fx.cal_input, rt, cfg_a, seed=42
        )
        res_h_a = run_transfer_replay_v3(
            self.fx.eval_input, rt, cfg_a, pol, specs["G1_local_T2"], target_history=t_hist, scenario="H", fit_result=a_fit
        )
        bundle_w = mods["compensation_v3"].evaluate_supplement_branch_bundle_v3(
            res_h_a.decisions,
            t_hist.fit_scores,
            t_hist.cal_scores,
            res_h_a.decisions.max_score,
            self.fx.fit_input,
            self.fx.cal_input,
            self.fx.eval_input,
            comp,
            w1_fit,
            alpha=0.005,
            min_cal_rank_n=5,
        )
        self.assertTrue(bool(np.all(bundle_w["merged"].alarm[res_h_a.decisions.alarm])))
        seq_ev = extract_sequence_input_from_scores_v3(self.fx.eval_input, bundle_w["eval_scores_df"])
        seq_fit = seq.fit(self.fx.sequence_fit_df, seed=42)
        seq_out = seq.score_stream(seq_ev, seq_fit, allow_unverified_exploratory=False)
        self.assertTrue(seq_out.formal_claim_allowed)
        seq_ev_unver = seq_ev.copy()
        seq_ev_unver["capsule_id_verified"] = False
        seq_out_unver = seq.score_stream(seq_ev_unver, seq_fit, allow_unverified_exploratory=False)
        self.assertFalse(seq_out_unver.formal_claim_allowed)

    def test_fpca_r20_fallback_scorer_and_g3_pending_a_startup(self) -> None:
        fpca = FPCAR20FallbackScorerV3(self.core_cfg)
        d_cfg = fpca.list_configs()[0]
        self.assertEqual(d_cfg.config_id, "D_temp_pc3_joint")
        fit_r = fpca.fit(self.fx.fit_input, d_cfg, seed=42)
        self.assertTrue(fit_r.applicable)
        sc_df = fpca.score(self.fx.eval_input, fit_r)
        validate_per_time_scores_v3(sc_df, self.fx.eval_input, d_cfg)

        # Verify causal G3 + FPCA+A falls back safely to A while local fit/cal incomplete.
        mods = load_v3_bcd_modules(self.transfer_cfg)
        pol = mods["auto_reference_v3"].make_auto_reference_policy()
        specs = {s.policy_id: s for s in pol.list_specs()}
        rt = RealTimeRouteAModelV3()
        cfg_a = next(c for c in rt.list_configs() if c.config_id == "A_rt_r20")
        prior_g3 = pol.fit_source_prior(self.world.source_summaries_a_rt, specs["G3_shared_to_local_T2"])
        a_fit = rt.fit(self.fx.fit_input, cfg_a, seed=42)

        res_comb, meta = _run_g3_fpca_with_a_fallback_z_v3(
            self.world.target_z_input,
            rt,
            cfg_a,
            fpca,
            d_cfg,
            pol,
            specs["G3_shared_to_local_T2"],
            specs["G1_local_T2"],
            mods["auto_reference_v3"].build_target_history_seed_v3,
            prior_a=prior_g3,
            a_fit_result=a_fit,
            scenario="Z",
            seed=42,
        )
        self.assertEqual(len(res_comb.decisions.cycle_idx), self.world.target_z_input.n_cycles)
        # In the small synthetic stream (<199 cal cycles), must remain safely on A without failing.
        self.assertFalse(meta["fpca_activated"])

    def test_fingerprint_invalidation_f3_gate_rejection_and_holdout_block(self) -> None:
        fp1 = compute_replay_fingerprint_v3(
            ROOT, self.transfer_cfg, self.core_cfg, blind_tel_by_machine={"SYN": self.fx.blind_telemetry}, seed=42
        )
        cfg_mod = json.loads(json.dumps(self.transfer_cfg))
        cfg_mod["f3_evaluation"]["target_fp_per_1000"] = 4.0
        fp2 = compute_replay_fingerprint_v3(
            ROOT, cfg_mod, self.core_cfg, blind_tel_by_machine={"SYN": self.fx.blind_telemetry}, seed=42
        )
        self.assertNotEqual(fp1["fingerprint_sha256"], fp2["fingerprint_sha256"])

        # Synthetic candidate failing FP budget on one dev machine must cause F3 gate rejection.
        synth_rows = []
        for mc in ("CU109", "CU119", "CU308"):
            synth_rows.append(
                {
                    "machine": mc, "scenario": "H", "policy_id": "G1_local_T2", "config_id": "A_rt_r20",
                    "branch_mode": "standalone", "eval_window": "FULL_ONBOARDING", "first_hit": 5, "first_tires": 6,
                    "first_missed_waiting": 0, "fp": 1, "norm_scorable": 2000, "fp_per_1000": 0.5,
                    "meets_fp_budget": True, "gained_first_event_ids": "", "lost_first_event_ids": "",
                    "median_earlier_vs_ref_s": float("nan"),
                }
            )
            synth_rows.append(
                {
                    "machine": mc, "scenario": "Z", "policy_id": "G1_local_T2", "config_id": "A_rt_r20",
                    "branch_mode": "standalone", "eval_window": "FULL_ONBOARDING", "first_hit": 4, "first_tires": 6,
                    "first_missed_waiting": 2, "fp": 1, "norm_scorable": 1500, "fp_per_1000": 0.67,
                    "meets_fp_budget": True, "gained_first_event_ids": "", "lost_first_event_ids": "",
                    "median_earlier_vs_ref_s": float("nan"),
                }
            )
            synth_rows.append(
                {
                    "machine": mc, "scenario": "Z", "policy_id": "G3_shared_to_local_T2", "config_id": "A_rt_r20",
                    "branch_mode": "standalone", "eval_window": "FULL_ONBOARDING", "first_hit": 5, "first_tires": 6,
                    "first_missed_waiting": 0, "fp": 15 if mc == "CU119" else 1, "norm_scorable": 2000,
                    "fp_per_1000": 7.5 if mc == "CU119" else 0.5, "meets_fp_budget": (mc != "CU119"),
                    "gained_first_event_ids": "1", "lost_first_event_ids": "", "median_earlier_vs_ref_s": 0.0,
                }
            )
            synth_rows.append(
                {
                    "machine": mc, "scenario": "Z", "policy_id": "G3_shared_to_local_T2", "config_id": "D_temp_pc3_joint_with_A_startup",
                    "branch_mode": "g3_fpca_with_a_startup", "eval_window": "FULL_ONBOARDING", "first_hit": 5, "first_tires": 6,
                    "first_missed_waiting": 0, "fp": 16 if mc == "CU109" else 1, "norm_scorable": 2000,
                    "fp_per_1000": 8.0 if mc == "CU109" else 0.5, "meets_fp_budget": (mc != "CU109"),
                    "gained_first_event_ids": "1", "lost_first_event_ids": "", "median_earlier_vs_ref_s": 0.0,
                }
            )
        gate = _evaluate_f3_selection_gates(
            pd.DataFrame(synth_rows),
            pd.DataFrame(columns=["scenario", "policy_id", "eval_window", "machine", "audit_all_passed", "manual_intervention_count"]),
            pd.DataFrame(columns=["scenario", "config_id", "branch_mode", "machine", "fit_applicable"]),
            repro_ok=True,
            transfer_cfg=self.transfer_cfg,
        )
        self.assertFalse(gate["f3_selection_gate_passed"])
        self.assertEqual(gate["frozen_candidate_id"], "NONE")
        by_cid = {r["candidate_id"]: r for r in gate["candidate_audits"]}
        self.assertEqual(by_cid["Z|G3_shared_to_local_T2|A_rt_r20"]["worst_machine_fp_per_1000"], 7.5)
        g3_fpca_aud = by_cid["Z|G3_shared_to_local_T2|D_temp_pc3_joint_with_A_startup"]
        self.assertNotIn("incomplete_dev_machine_coverage", g3_fpca_aud["rejection_reasons"])
        self.assertEqual(g3_fpca_aud["worst_machine_fp_per_1000"], 8.0)

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "freeze_manifest.json"
            m_path.write_text(
                json.dumps(
                    {
                        "f3_selection_gate_passed": False,
                        "frozen_candidate_id": "NONE",
                        "independent_review_passed": False,
                        "independent_review_signoff": "",
                        "source_sha256": fp1["source_sha256"],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                run_holdout_v3(ROOT, self.transfer_cfg, self.core_cfg, m_path, output_dir=Path(tmp))

    def test_freeze_csv_roundtrip_nan_cleanup_and_w_cu119_clue_only(self) -> None:
        # Reproduce exact pd.read_csv NaN->'nan' bug (R01) across CSV round-trip and run_freeze_v3.
        def _mm_row(
            mc: str,
            sc: str,
            pid: str,
            cid: str,
            bmode: str,
            ew: str,
            *,
            fh: int,
            ft: int,
            fp: int,
            nsc: int,
            lost: str = "",
            gained: str = "",
            lead: float = 0.0,
        ) -> dict[str, object]:
            return {
                "machine": mc,
                "scenario": sc,
                "policy_id": pid,
                "config_id": cid,
                "branch_mode": bmode,
                "eval_window": ew,
                "first_hit": fh,
                "first_tires": ft,
                "first_missed_waiting": 0,
                "fp": fp,
                "norm_scorable": nsc,
                "fp_per_1000": round(1000.0 * fp / float(nsc), 4) if nsc > 0 else float("nan"),
                "meets_fp_budget": (fp * 1000.0 / float(nsc) <= 5.0) if nsc > 0 else False,
                "lost_first_event_ids": lost,
                "gained_first_event_ids": gained,
                "median_earlier_vs_ref_s": lead,
            }

        rows: list[dict[str, object]] = [
            # Fixed v2 repro rows.
            _mm_row("CU109", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=8, ft=8, fp=4, nsc=2914, lead=float("nan")),
            _mm_row("CU119", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=5, ft=6, fp=1, nsc=2787, lead=float("nan")),
            _mm_row("CU308", "H", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=6, ft=6, fp=0, nsc=1941, lead=float("nan")),
            _mm_row("POOLED_DEV", "H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a", "FULL_ONBOARDING", fh=19, ft=20, fp=3, nsc=7642, lead=0.0),
            # Scenario Z G1_local_T2 reference.
            _mm_row("CU109", "Z", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=7, ft=8, fp=9, nsc=2404),
            _mm_row("CU119", "Z", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=4, ft=6, fp=1, nsc=2288),
            _mm_row("CU308", "Z", "G1_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=0, ft=6, fp=0, nsc=1514),
            # Zero-history G0_source_frozen: empty lost on CU119/CU109 in COMMON_READY must stay empty after CSV round-trip.
            _mm_row("CU109", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=8, ft=8, fp=0, nsc=2914, gained="1"),
            _mm_row("CU119", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=5, ft=6, fp=217, nsc=2787, gained="1"),
            _mm_row("CU308", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=5, ft=6, fp=0, nsc=1941, gained="1", lost="1"),
            _mm_row("CU109", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=8, ft=8, fp=0, nsc=2914, lost=""),
            _mm_row("CU119", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=5, ft=6, fp=217, nsc=2787, lost=""),
            _mm_row("CU308", "Z", "G0_source_frozen", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=5, ft=6, fp=0, nsc=1941, lost="1"),
            # Zero-history G3_shared_to_local_T2: single numeric ID vs empty cells.
            _mm_row("CU109", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=8, ft=8, fp=9, nsc=2914, gained="1"),
            _mm_row("CU119", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=5, ft=6, fp=1, nsc=2787, gained="1"),
            _mm_row("CU308", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "FULL_ONBOARDING", fh=1, ft=6, fp=0, nsc=1941, gained="1", lost="2"),
            _mm_row("CU109", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=8, ft=8, fp=9, nsc=2914, lost=""),
            _mm_row("CU119", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=5, ft=6, fp=1, nsc=2787, lost=""),
            _mm_row("CU308", "Z", "G3_shared_to_local_T2", "A_rt_r20", "standalone", "COMMON_READY_VS_H_G1_T2", fh=1, ft=6, fp=0, nsc=1941, lost="1"),
            # W2_press_recovery in H: passes FP + 2 clean gain weeks, gains ONLY on CU119 -> must trigger clue-only gate even after CSV round-trip.
            _mm_row("CU109", "H", "G1_local_T2", "A_rt_r20+W2_press_recovery", "A_plus_W_strong_first", "FULL_ONBOARDING", fh=8, ft=8, fp=4, nsc=2915, gained="", lost=""),
            _mm_row("CU119", "H", "G1_local_T2", "A_rt_r20+W2_press_recovery", "A_plus_W_strong_first", "FULL_ONBOARDING", fh=6, ft=6, fp=1, nsc=2788, gained="6", lost=""),
            _mm_row("CU308", "H", "G1_local_T2", "A_rt_r20+W2_press_recovery", "A_plus_W_strong_first", "FULL_ONBOARDING", fh=6, ft=6, fp=0, nsc=1941, gained="", lost=""),
        ]
        for w_idx, w_name in enumerate(("W1_Nov07_13", "W2_Nov14_20", "W3_Nov21_27", "W4_Nov28_end")):
            for mc in ("CU109", "CU119", "CU308"):
                rows.append(_mm_row(mc, "H", "G1_local_T2", "A_rt_r20", "standalone", w_name, fh=1, ft=1, fp=0, nsc=500))
                gain_w = (w_idx in (1, 2)) and (mc == "CU119")
                rows.append(
                    _mm_row(
                        mc,
                        "H",
                        "G1_local_T2",
                        "A_rt_r20+W2_press_recovery",
                        "A_plus_W_strong_first",
                        w_name,
                        fh=2 if gain_w else 1,
                        ft=2 if gain_w else 1,
                        fp=0,
                        nsc=500,
                    )
                )

        machine_mem = pd.DataFrame(rows)
        onboard_mem = pd.DataFrame(
            [
                {
                    "machine": mc,
                    "scenario": sc,
                    "policy_id": pid,
                    "eval_window": ew,
                    "audit_all_passed": True if ew == "FULL_ONBOARDING" else None,
                    "manual_intervention_count": 0 if ew == "FULL_ONBOARDING" else None,
                }
                for mc in ("CU109", "CU119", "CU308")
                for sc, pid in (("H", "G1_local_T2"), ("Z", "G0_source_frozen"), ("Z", "G3_shared_to_local_T2"))
                for ew in ("FULL_ONBOARDING", "COMMON_READY_VS_H_G1_T2")
            ]
        )
        weak_mem = pd.DataFrame(
            [
                {
                    "machine": mc,
                    "stage_family": "W1_W3",
                    "scenario": "H",
                    "config_id": "W2_press_recovery",
                    "branch_mode": "A_plus_W_strong_first",
                    "fit_applicable": True,
                }
                for mc in ("CU109", "CU119", "CU308")
            ]
            + [
                {
                    "machine": "CU119",
                    "stage_family": "W0_diag",
                    "scenario": "H",
                    "config_id": "W1_valve_peak",
                    "branch_mode": "w0_posthoc_diagnostic_only",
                    "fit_applicable": None,
                }
            ]
        )

        gate_mem = _evaluate_f3_selection_gates(machine_mem, onboard_mem, weak_mem, True, self.transfer_cfg)
        mem_reasons = {a["candidate_id"]: list(a["rejection_reasons"]) for a in gate_mem["candidate_audits"]}
        self.assertIn("post_ready_lost_first_vs_H:CU308", mem_reasons["Z|G0_source_frozen|A_rt_r20"])
        self.assertNotIn("post_ready_lost_first_vs_H:CU119", mem_reasons["Z|G0_source_frozen|A_rt_r20"])
        self.assertNotIn("post_ready_lost_first_vs_H:CU109", mem_reasons["Z|G0_source_frozen|A_rt_r20"])
        self.assertIn("cu119_single_machine_clue_only", mem_reasons["H|G1_local_T2|A_rt_r20+W2_press_recovery"])
        self.assertFalse(gate_mem["f3_selection_gate_passed"])

        # Verify _parse_bool_flag_v3 does not misinterpret string "False" as True.
        self.assertIs(_parse_bool_flag_v3("False"), False)
        self.assertIs(_parse_bool_flag_v3("True"), True)
        self.assertIsNone(_parse_bool_flag_v3(float("nan")))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            machine_mem.to_csv(tmp_dir / "machine_metrics.csv", index=False, encoding="utf-8")
            onboard_mem.to_csv(tmp_dir / "onboarding.csv", index=False, encoding="utf-8")
            weak_mem.to_csv(tmp_dir / "weak_signal_ablation.csv", index=False, encoding="utf-8")
            for empty_name in ("cold_start.csv", "coverage.csv", "capacity.csv", "failure_cases.csv"):
                (tmp_dir / empty_name).write_text("placeholder\n", encoding="utf-8")

            # Raw pd.read_csv without dtype override produces NaN / float IDs; _evaluate_f3_selection_gates must still match.
            raw_mm = pd.read_csv(tmp_dir / "machine_metrics.csv", encoding="utf-8")
            raw_ob = pd.read_csv(tmp_dir / "onboarding.csv", encoding="utf-8")
            raw_wk = pd.read_csv(tmp_dir / "weak_signal_ablation.csv", encoding="utf-8")
            gate_raw = _evaluate_f3_selection_gates(raw_mm, raw_ob, raw_wk, True, self.transfer_cfg)
            raw_reasons = {a["candidate_id"]: list(a["rejection_reasons"]) for a in gate_raw["candidate_audits"]}
            self.assertEqual(raw_reasons, mem_reasons)

            # _read_replay_deliverables_v3 preserves clean strings (no 'nan', no '1.0').
            clean_mm, _, _ = _read_replay_deliverables_v3(tmp_dir)
            g3_cu109 = clean_mm[
                (clean_mm["policy_id"] == "G3_shared_to_local_T2")
                & (clean_mm["machine"] == "CU109")
                & (clean_mm["eval_window"] == "FULL_ONBOARDING")
            ].iloc[0]
            self.assertEqual(g3_cu109["gained_first_event_ids"], "1")
            self.assertEqual(g3_cu109["lost_first_event_ids"], "")

            # End-to-end run_freeze_v3 isolated to tmp_dir via synthetic telemetry patch.
            cfg_test = json.loads(json.dumps(self.transfer_cfg))
            cfg_test["outputs"]["experiments_dir"] = str(tmp_dir)
            tel_map = {
                "CU109": self.world.fixtures["SYN_SRC1"].telemetry,
                "CU119": self.world.fixtures["SYN_TGT"].telemetry,
                "CU308": self.world.fixtures["SYN_SRC2"].telemetry,
            }
            blind_map_test = {
                mc: split_telemetry_and_labels_v3(tel_map[mc], mc, self.core_cfg)[0]
                for mc in ("CU109", "CU119", "CU308")
            }
            fp_info = compute_replay_fingerprint_v3(
                ROOT,
                cfg_test,
                self.core_cfg,
                blind_tel_by_machine=blind_map_test,
                seed=int(cfg_test.get("seed", 42)),
            )
            (tmp_dir / "replay_manifest.json").write_text(
                json.dumps({"fingerprint_sha256": fp_info["fingerprint_sha256"]}),
                encoding="utf-8",
            )
            with mock.patch(
                "capsule_leak_pred.evaluation.transfer_v3.load_dev_telemetry_v3",
                side_effect=lambda mc, root, tcfg, ccfg: tel_map[mc],
            ):
                freeze_res = run_freeze_v3(ROOT, cfg_test, self.core_cfg, output_dir=tmp_dir)

            freeze_audits = freeze_res["manifest"]["f3_gate_audit"]["candidate_audits"]
            freeze_reasons = {a["candidate_id"]: list(a["rejection_reasons"]) for a in freeze_audits}
            self.assertEqual(freeze_reasons, mem_reasons)
            self.assertFalse(freeze_res["manifest"]["f3_selection_gate_passed"])
            self.assertEqual(freeze_res["manifest"]["frozen_candidate_id"], "NONE")


if __name__ == "__main__":
    unittest.main()
