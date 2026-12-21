"""Zero-real-data unit, audit, and capacity tests for Round 3 (v3) Group D deliverables.

Covers:
- ``models/sequence_v3.py`` (W4 cross-cycle one-sided CUSUM vs prev-1 control,
  identity/process verification gating, segment breaks, calibration, and score framing)
- ``evaluation/onboarding_v3.py`` (Z2 multi-start sensitivity, stranger-ID invariance,
  restart/resume, interleaved multi-machine isolation, power-outage rollback,
  active-queue quarantine, 1/5/6 high-score pollution stress, and 100/500-state capacity)
- ``configs/onboarding_v3.yaml`` schema & parameter loading
"""

from __future__ import annotations

import ast
import copy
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

from capsule_leak_pred.evaluation.onboarding_v3 import (
    DEFAULT_ONBOARDING_CONFIG_PATH,
    load_onboarding_v3_config,
    run_capacity_benchmark_v3,
    run_onboarding_audit_v3,
    run_pollution_stress_v3,
    run_z2_onboarding_sensitivity,
    verify_active_queue_quarantine_v3,
    verify_power_outage_rollback_v3,
)
from capsule_leak_pred.evaluation.transfer_v3 import (
    CAPACITY_COLUMNS_V3,
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    INTERFACE_VERSION_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    SEQUENCE_INPUT_COLUMNS_V3,
    AutoRefDecisionV3,
    AutoRefSpecV3,
    AutoRefStateV3,
    AutoRefUpdateRecordV3,
    AutoReferencePolicyV3,
    BaselineG1FixedPolicyV3,
    CrossCycleSequenceModelV3,
    RealTimeRouteAModelV3,
    SourcePriorV3,
    TargetHistorySeedV3,
    TransferInputV3,
    build_transfer_input_v3,
    evaluate_transfer_decisions_v3,
    extract_sequence_input_from_scores_v3,
    fit_transfer_reference_v3,
    load_transfer_v3_config,
    make_f1_synthetic_fold_fixture,
    make_transfer_v3_fixture,
    validate_per_time_scores_v3,
)
from capsule_leak_pred.features.joint_inputs import MachineTelemetry, RouteConfigSpec
from capsule_leak_pred.models.sequence_v3 import (
    W4_SCORE_COLUMNS_V3,
    calibrate_sequence_thresholds_v3,
    make_sequence_model,
    sequence_result_to_per_time_scores_v3,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold


class _SyntheticG2G3Policy(BaselineG1FixedPolicyV3):
    """Self-contained synthetic G2/G3 AutoReferencePolicyV3 for independent Group D audits."""

    def __init__(self, *, mode_kind: str = "G2", local_fit_days: int = 3, min_cal_n: int = 199) -> None:
        self._mode_kind = str(mode_kind)
        self._local_fit_days = int(local_fit_days)
        self._min_cal_n = int(min_cal_n)

    def list_specs(self) -> list[AutoRefSpecV3]:
        if self._mode_kind == "G3":
            return [
                AutoRefSpecV3(
                    policy_id="G3_shared_to_local_T2",
                    family="G3",
                    alpha=0.005,
                    min_cal_rank_n=self._min_cal_n,
                    rolling_window_w=200,
                    min_target_blend_n=20,
                    blend_shrinkage_k=50.0,
                    local_fit_complete_days=self._local_fit_days,
                    quarantine_alarms=True,
                    quarantine_unscorable=True,
                    quarantine_suspected_switch=True,
                )
            ]
        return [
            AutoRefSpecV3(
                policy_id="G2_shared_blend",
                family="G2",
                alpha=0.005,
                min_cal_rank_n=self._min_cal_n,
                rolling_window_w=200,
                min_target_blend_n=20,
                blend_shrinkage_k=50.0,
                local_fit_complete_days=self._local_fit_days,
                quarantine_alarms=True,
                quarantine_unscorable=True,
                quarantine_suspected_switch=True,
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
        has_prior = bool(
            prior is not None
            and prior.applicable
            and math.isfinite(float(prior.prior_scale))
            and float(prior.prior_scale) > 0.0
            and math.isfinite(float(prior.prior_std_threshold_h))
        )
        mode = "source_only" if has_prior else "waiting"
        rv = f"{INTERFACE_VERSION_V3}|{spec.policy_id}|{mode}|n=0"
        st = AutoRefStateV3(
            state_key=str(state_key),
            config_id=str(config_id),
            spec=spec,
            prior=prior,
            scenario=str(scenario),
            active_mode=mode,
            ready=has_prior,
            ref_version=rv,
        )
        if has_prior:
            st.last_verified_snapshot = self.serialize_state(st)
        return st

    def _compute_thr(self, state: AutoRefStateV3) -> tuple[bool, float, str, str, float]:
        if state.local_ready and math.isfinite(float(state.local_h0_threshold)) and state.spec.family == "G3":
            q = list(state.update_queue)
            if len(q) >= min(20, max(5, state.spec.min_cal_rank_n)):
                arr = np.asarray(q[-state.spec.rolling_window_w :], dtype=np.float64)
                med = float(np.median(arr))
                q95 = float(np.quantile(arr, state.spec.upper_quantile, method=state.spec.quantile_method))
                thr = max(float(state.local_h0_threshold), q95 + (q95 - med))
            else:
                thr = float(state.local_h0_threshold)
            return True, thr, "local_t2_active", "local_t2", 1.0
        if state.prior is None or not state.prior.applicable:
            return False, float("nan"), "no_reliable_scale", "waiting", 0.0
        q = state.update_queue
        n = len(q)
        if n < int(state.spec.min_target_blend_n):
            w = 0.0
            m_mix = float(state.prior.prior_median)
            s_mix = float(state.prior.prior_scale)
            status = "source_active"
            mode = "source_only"
        else:
            arr = np.asarray(q[-state.spec.rolling_window_w :], dtype=np.float64)
            m_loc = float(np.median(arr))
            iqr_loc = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))
            s_loc = max(iqr_loc / 1.349, float(state.prior.resolution_floor))
            w = float(n) / float(n + float(state.spec.blend_shrinkage_k))
            m_mix = (1.0 - w) * float(state.prior.prior_median) + w * m_loc
            s_mix = (1.0 - w) * float(state.prior.prior_scale) + w * s_loc
            status = "blended_active"
            mode = "blended"
        thr = float(m_mix + float(state.prior.prior_std_threshold_h) * s_mix)
        return True, thr, status, mode, w

    def get_threshold(self, state: AutoRefStateV3) -> AutoRefDecisionV3:
        ready, thr, status, mode, w = self._compute_thr(state)
        return AutoRefDecisionV3(
            state_key=state.state_key,
            policy_id=state.spec.policy_id,
            ready=ready,
            threshold=thr,
            status=status,
            active_mode=mode,
            ref_version=state.ref_version,
            reason="ok" if ready else status,
            target_valid_n=len(state.update_queue),
            blend_weight_w=w,
            local_cal_n=state.local_h0_cal_n,
            local_ready=state.local_ready,
            h0_threshold=float(state.local_h0_threshold),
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
        before_dec = self.get_threshold(state)
        step_next = state.step_count + 1
        onboard_day = int(day) if state.onboarding_start_day is None else int(state.onboarding_start_day)
        onboard_sec = float(start_sec) if not math.isfinite(state.onboarding_start_sec) else float(state.onboarding_start_sec)

        comp_days = list(state.completed_days)
        last_seen_day = state.extra.get("last_seen_day")
        if last_seen_day is not None and int(day) > int(last_seen_day):
            if int(last_seen_day) not in comp_days:
                comp_days.append(int(last_seen_day))

        q_upd = list(state.update_queue)
        q_boot = list(state.bootstrap_queue)
        valid_score = bool(quality_valid and math.isfinite(float(cycle_score)))
        quarantined = bool(
            (not valid_score)
            or (state.spec.quarantine_alarms and bool(alarm))
            or (state.spec.quarantine_unscorable and (not bool(scorable)))
            or (state.spec.quarantine_suspected_switch and bool(suspected_switch))
        )
        adm_upd = False
        adm_boot = False
        if valid_score:
            q_boot.append(float(cycle_score))
            adm_boot = True
        if not quarantined:
            q_upd.append(float(cycle_score))
            if state.spec.rolling_window_w > 0:
                q_upd = q_upd[-state.spec.rolling_window_w :]
            adm_upd = True
            action = "admitted_update"
        elif alarm:
            action = "quarantined_alarm"
        elif suspected_switch:
            action = "quarantined_switch"
        else:
            action = "quarantined_unscorable"

        local_h0 = float(state.local_h0_threshold)
        local_cal_n = int(state.local_h0_cal_n)
        local_ready = bool(state.local_ready)
        switched = False
        if state.spec.family == "G3" and not local_ready and len(comp_days) >= int(state.spec.local_fit_complete_days):
            if valid_score:
                cal_vals = list(state.local_cal_scores) + [float(cycle_score)]
            else:
                cal_vals = list(state.local_cal_scores)
            thr_l, n_c, _, suff = calibrate_order_stat_threshold(
                np.asarray(cal_vals, dtype=np.float64),
                state.spec.alpha,
                state.spec.min_cal_rank_n,
            )
            local_cal_n = int(n_c)
            if suff and math.isfinite(thr_l):
                local_h0 = float(thr_l)
                local_ready = True
                switched = True
                action = "switched_to_local"
        else:
            cal_vals = list(state.local_cal_scores)

        # Measure divergence between active update queue and bootstrap queue.
        div_val = float("nan")
        if q_upd and q_boot:
            div_val = abs(float(np.median(q_boot)) - float(np.median(q_upd)))

        extra_next = dict(state.extra)
        extra_next["last_seen_day"] = int(day)
        next_state = AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode=before_dec.active_mode,
            ready=before_dec.ready,
            ref_version=state.ref_version,
            step_count=step_next,
            onboarding_start_day=onboard_day,
            onboarding_start_sec=onboard_sec,
            completed_days=tuple(comp_days),
            local_fit_scores=state.local_fit_scores,
            local_cal_scores=tuple(cal_vals),
            update_queue=tuple(q_upd),
            bootstrap_queue=tuple(q_boot),
            local_h0_threshold=local_h0,
            local_h0_cal_n=local_cal_n,
            local_ready=local_ready,
            first_scorable_cycle_seq=state.first_scorable_cycle_seq or (1 if before_dec.ready else None),
            first_local_ready_cycle_seq=state.first_local_ready_cycle_seq or (step_next if local_ready else None),
            first_scorable_elapsed_s=0.0 if before_dec.ready else float("nan"),
            first_local_ready_elapsed_s=(float(start_sec) - onboard_sec) if local_ready and not math.isfinite(state.first_local_ready_elapsed_s) else state.first_local_ready_elapsed_s,
            quarantined_alarm_count=state.quarantined_alarm_count + int(bool(alarm)),
            quarantined_unscorable_count=state.quarantined_unscorable_count + int(not bool(scorable)),
            quarantined_switch_count=state.quarantined_switch_count + int(bool(suspected_switch)),
            admitted_count=state.admitted_count + int(adm_upd),
            last_verified_snapshot=state.last_verified_snapshot,
            extra=extra_next,
        )
        ready_after, _, _, mode_after, _ = self._compute_thr(next_state)
        rv_after = f"{INTERFACE_VERSION_V3}|{state.spec.policy_id}|{mode_after}|n={len(q_upd)}|step={step_next}"
        next_state.ready = ready_after
        next_state.active_mode = mode_after
        next_state.ref_version = rv_after
        if adm_upd or switched:
            snap_state = copy.copy(next_state)
            snap_state.last_verified_snapshot = None
            next_state.last_verified_snapshot = self.serialize_state(snap_state)

        after_dec = self.get_threshold(next_state)
        rec = AutoRefUpdateRecordV3(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=state.spec.policy_id,
            action=action,
            admitted_to_update_queue=adm_upd,
            admitted_to_bootstrap_queue=adm_boot,
            switched_between_cycles=switched,
            active_mode_before=before_dec.active_mode,
            active_mode_after=after_dec.active_mode,
            threshold_before=before_dec.threshold,
            threshold_after=after_dec.threshold,
            bootstrap_divergence=div_val,
            ref_version_after=rv_after,
            reason=action,
        )
        return next_state, rec


class _BrokenNoSnapshotRollbackPolicy(_SyntheticG2G3Policy):
    """Test helper with no snapshot and a broken no-op rollback to validate audit detection."""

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
        st = super().init_target_state(
            state_key, config_id, spec, prior=prior, target_history=target_history, scenario=scenario
        )
        st.last_verified_snapshot = None
        return st

    def update_after_cycle(self, state: AutoRefStateV3, **kwargs: Any) -> tuple[AutoRefStateV3, AutoRefUpdateRecordV3]:
        nxt, rec = super().update_after_cycle(state, **kwargs)
        nxt.last_verified_snapshot = None
        return nxt, rec

    def rollback_to_last_verified(self, state: AutoRefStateV3, *, reason: str = "rollback") -> AutoRefStateV3:
        del reason
        return state  # Intentionally buggy no-op!


def _make_sequence_df(
    n_rows: int = 12,
    *,
    state_key: str = "SYN_SEQ",
    vals: np.ndarray | None = None,
    cap_id: str = "CAP_A",
    rec_id: str = "RCP_1",
    cap_verified: bool = True,
    rec_verified: bool = True,
    start_cid: int = 0,
    start_sec0: int = 1000,
    step_sec: int = 920,
) -> pd.DataFrame:
    cids = np.arange(start_cid, start_cid + n_rows, dtype=np.int64)
    starts = start_sec0 + np.arange(n_rows, dtype=np.int64) * step_sec
    days = starts // 86400
    v = np.zeros(n_rows, dtype=np.float64) if vals is None else np.asarray(vals, dtype=np.float64)
    return pd.DataFrame(
        {
            "state_key": np.full(n_rows, state_key, dtype=object),
            "cycle_idx": cids,
            "start_sec": starts,
            "day": days,
            "hold_resid_summary": v,
            "hold_scorable": np.ones(n_rows, dtype=bool),
            "capsule_id": np.full(n_rows, cap_id, dtype=object),
            "capsule_id_verified": np.full(n_rows, cap_verified, dtype=bool),
            "bladder_change_flag": np.zeros(n_rows, dtype=bool),
            "recipe_id": np.full(n_rows, rec_id, dtype=object),
            "recipe_verified": np.full(n_rows, rec_verified, dtype=bool),
            "long_stop_flag": np.zeros(n_rows, dtype=bool),
            "evidence_time_s": starts.astype(np.float64) + 550.0,
        },
        columns=list(SEQUENCE_INPUT_COLUMNS_V3),
    )


class TestOnboardingAndSequenceV3(unittest.TestCase):
    """Comprehensive synthetic test suite for Group D v3 modules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.transfer_cfg, cls.core_cfg = load_transfer_v3_config(ROOT / "configs" / "transfer_v3.yaml")
        cls.onb_cfg = load_onboarding_v3_config()
        cls.world = make_f1_synthetic_fold_fixture(
            seed=42, core_cfg=cls.core_cfg, transfer_cfg=cls.transfer_cfg
        )
        cls.fx = cls.world.fixtures[cls.world.target_key]
        cls.rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cls.rt_cfg = cls.rt.list_configs()[0]

    def test_config_dependency_isolation_and_frozen_signatures(self) -> None:
        self.assertTrue(DEFAULT_ONBOARDING_CONFIG_PATH.exists())
        self.assertEqual(int(self.onb_cfg["version"]), 3)
        self.assertEqual(list(self.onb_cfg["z2_sensitivity"]["start_days"]), [13, 20, 27])
        self.assertEqual(list(self.onb_cfg["onboarding_audit"]["stress_inject_bursts"]), [1, 5, 6])
        self.assertEqual(list(self.onb_cfg["capacity_benchmark"]["state_counts"]), [100, 500])
        self.assertTrue(bool(self.onb_cfg["capacity_benchmark"]["capacity_only_no_sample_inflation"]))
        self.assertFalse(bool(self.onb_cfg["capacity_benchmark"]["site_latency_budget_known"]))

        forbidden_mods = ("sklearn", "scipy", "auto_reference_v3", "compensation_v3", "joint_selection")
        forbidden_tokens = ("CU109", "CU119", "CU308", "CU410", "CU412", "CUG02")
        for rel in (
            "src/capsule_leak_pred/models/sequence_v3.py",
            "src/capsule_leak_pred/evaluation/onboarding_v3.py",
        ):
            src_text = (ROOT / rel).read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, src_text, msg=f"Machine ID token {tok} found in {rel}")
            tree = ast.parse(src_text)
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod_name in mods:
                    for bad in forbidden_mods:
                        self.assertNotIn(bad, mod_name, msg=f"Forbidden import {mod_name} in {rel}")

        seq_model = make_sequence_model()
        self.assertIsInstance(seq_model, CrossCycleSequenceModelV3)

        # Verify frozen entrypoints accept exact documented positional/keyword calls.
        sig_z2 = inspect.signature(run_z2_onboarding_sensitivity)
        for p in ("target_input", "prior", "policy", "spec", "scorer", "scorer_cfg", "start_days", "cfg"):
            self.assertIn(p, sig_z2.parameters)
        sig_audit = inspect.signature(run_onboarding_audit_v3)
        for p in ("target_input", "prior", "policy", "spec", "scorer", "scorer_cfg", "peer_inputs", "cfg", "seed"):
            self.assertIn(p, sig_audit.parameters)
        sig_cap = inspect.signature(run_capacity_benchmark_v3)
        for p in ("sample_input", "prior", "policy", "spec", "scorer", "scorer_cfg", "state_counts", "n_cycles_per_state", "seed"):
            self.assertIn(p, sig_cap.parameters)

    def test_w4_sequence_validation_and_identity_gating(self) -> None:
        seq_model = make_sequence_model()
        train_df = self.fx.sequence_fit_df

        # Label column injection and malformed schemas must raise ValueError immediately.
        for bad_col in ("y", "y_eval", "event_id"):
            bad_df = train_df.copy()
            bad_df[bad_col] = 0
            with self.assertRaises(ValueError):
                seq_model.fit(bad_df)
            fit_ok = seq_model.fit(train_df)
            bad_eval = self.fx.sequence_eval_df.copy()
            bad_eval[bad_col] = 0
            with self.assertRaises(ValueError):
                seq_model.score_stream(bad_eval, fit_ok)

        with self.assertRaises(ValueError):
            seq_model.fit(train_df.drop(columns=["capsule_id_verified"]))

        bad_1row = _make_sequence_df(1, vals=np.array([0.0]))
        bad_1row["start_sec"] = np.nan
        with self.assertRaises(ValueError):
            seq_model.fit(bad_1row)

        # Unverified capsule or recipe blocks formal claims and preserves failure evidence.
        fx_unver = make_transfer_v3_fixture(
            state_key="SYN_UNVER", capsule_identity_verified=False, recipe_verified=True, seed=55
        )
        fit_unver = seq_model.fit(fx_unver.sequence_fit_df)
        self.assertTrue(fit_unver.applicable)
        self.assertFalse(fit_unver.formal_claim_allowed)
        self.assertEqual(fit_unver.status, "identity_or_process_unverified")
        self.assertIn("capsule_unverified_rate", fit_unver.diagnostics["identity_failure_evidence"])

        out_blocked = seq_model.score_stream(fx_unver.sequence_eval_df, fit_unver, allow_unverified_exploratory=False)
        self.assertFalse(out_blocked.formal_claim_allowed)
        self.assertFalse(out_blocked.exploratory_only)
        self.assertEqual(out_blocked.status, "identity_or_process_unverified")
        self.assertFalse(bool(out_blocked.scores_df["scorable"].any()))
        self.assertTrue(bool(out_blocked.scores_df["w4_cusum_k05"].isna().all()))
        self.assertIn("identity_failure_evidence", out_blocked.diagnostics)

        # Exploratory mode explicitly marks formal_claim_allowed=False and exploratory_only=True.
        out_expl = seq_model.score_stream(fx_unver.sequence_eval_df, fit_unver, allow_unverified_exploratory=True)
        self.assertFalse(out_expl.formal_claim_allowed)
        self.assertTrue(out_expl.exploratory_only)
        self.assertEqual(out_expl.status, "exploratory_unverified_identity")
        self.assertTrue(bool(out_expl.scores_df["scorable"].any()))
        self.assertFalse(bool(out_expl.scores_df["formal_claim_allowed"].any()))

        # Verified fit + unverified eval rows: blocks formal claims on unverified eval stream.
        fit_ok = seq_model.fit(train_df)
        self.assertTrue(fit_ok.formal_claim_allowed)
        eval_unver = self.fx.sequence_eval_df.copy()
        eval_unver["recipe_verified"] = False
        out_eval_unver = seq_model.score_stream(eval_unver, fit_ok, allow_unverified_exploratory=False)
        self.assertFalse(out_eval_unver.formal_claim_allowed)
        self.assertEqual(out_eval_unver.status, "identity_or_process_unverified")
        self.assertFalse(bool(out_eval_unver.scores_df["scorable"].any()))
        self.assertTrue(bool((out_eval_unver.scores_df["reset_reason"] == "recipe_unverified").all()))

    def test_w4_segment_breaks_weak_drift_and_per_time_bridge(self) -> None:
        seq_model = make_sequence_model()
        # Controlled train distribution: median = 0.0, Q25 = -0.6745, Q75 = +0.6745 -> IQR = 1.349 -> scale = 1.0.
        train_vals = np.array([-1.0, -0.6745, 0.0, 0.6745, 1.0])
        train_df = _make_sequence_df(len(train_vals), vals=train_vals)
        fit_res = seq_model.fit(train_df, seed=42)
        self.assertTrue(fit_res.formal_claim_allowed)
        self.assertAlmostEqual(fit_res.center, 0.0, places=6)
        self.assertAlmostEqual(fit_res.scale, 1.0, places=5)

        # Build 16-row eval stream testing:
        # 0..3: 4-tire weak drift z=1.2 -> CUSUM accumulates [0.7, 1.4, 2.1, 2.8], prev1 caps at [0.7, 1.4, 1.4, 1.4]
        # 4..5: bladder change reset (capsule CAP_A -> CAP_B, flag True at 4)
        # 6: recipe change reset (RCP_1 -> RCP_2)
        # 7: long stop gap (>1800s) reset
        # 8: non-consecutive cycle_idx jump reset
        # 9: unscorable gap (hold_scorable=False), followed by fresh segment at 10
        # 11: state_key switch to SYN_SEQ_2 with large start_sec jump (must emit state_key_changed, NOT false long_stop)
        n_ev = 12
        eval_vals = np.array([1.2, 1.2, 1.2, 1.2, 2.0, 1.5, 2.0, 2.0, 2.0, float("nan"), 2.0, 1.5])
        ev_df = _make_sequence_df(n_ev, vals=eval_vals, start_cid=100, start_sec0=10000, step_sec=920)
        ev_df.loc[4:, "capsule_id"] = "CAP_B"
        ev_df.loc[4, "bladder_change_flag"] = True
        ev_df.loc[6:, "recipe_id"] = "RCP_2"
        ev_df.loc[7:, "start_sec"] = ev_df.loc[7:, "start_sec"] + 3000  # > 1800s gap at row 7
        ev_df.loc[8:, "cycle_idx"] = ev_df.loc[8:, "cycle_idx"] + 2     # non-consecutive jump at row 8
        ev_df.loc[9, "hold_scorable"] = False
        ev_df.loc[11, "state_key"] = "SYN_SEQ_2"
        ev_df.loc[11, "start_sec"] = 999999

        out = seq_model.score_stream(ev_df, fit_res)
        self.assertTrue(out.formal_claim_allowed)
        sc_df = out.scores_df
        self.assertEqual(list(sc_df.columns), list(W4_SCORE_COLUMNS_V3))

        # Tire 3 (idx=2) triggers earlier than Tire 4 under threshold=2.0 while prev1 never reaches 2.0.
        self.assertAlmostEqual(float(sc_df.loc[0, "w4_cusum_k05"]), 0.7, places=5)
        self.assertAlmostEqual(float(sc_df.loc[1, "w4_cusum_k05"]), 1.4, places=5)
        self.assertAlmostEqual(float(sc_df.loc[2, "w4_cusum_k05"]), 2.1, places=5)
        self.assertAlmostEqual(float(sc_df.loc[3, "w4_cusum_k05"]), 2.8, places=5)
        self.assertAlmostEqual(float(sc_df.loc[2, "w4_prev1_ctrl"]), 1.4, places=5)
        self.assertAlmostEqual(float(sc_df.loc[3, "w4_prev1_ctrl"]), 1.4, places=5)

        # Verify each boundary resets CUSUM cleanly to max(0, z - 0.5) and increments segment_id.
        self.assertEqual(str(sc_df.loc[4, "reset_reason"]), "bladder_change")
        self.assertAlmostEqual(float(sc_df.loc[4, "w4_cusum_k05"]), 1.5, places=5)
        self.assertAlmostEqual(float(sc_df.loc[5, "w4_cusum_k05"]), 2.5, places=5)
        self.assertEqual(str(sc_df.loc[6, "reset_reason"]), "recipe_change")
        self.assertAlmostEqual(float(sc_df.loc[6, "w4_cusum_k05"]), 1.5, places=5)
        self.assertEqual(str(sc_df.loc[7, "reset_reason"]), "long_stop")
        self.assertAlmostEqual(float(sc_df.loc[7, "w4_cusum_k05"]), 1.5, places=5)
        self.assertEqual(str(sc_df.loc[8, "reset_reason"]), "non_consecutive_cycle")
        self.assertAlmostEqual(float(sc_df.loc[8, "w4_cusum_k05"]), 1.5, places=5)
        self.assertEqual(str(sc_df.loc[9, "reset_reason"]), "unscorable_gap")
        self.assertFalse(bool(sc_df.loc[9, "scorable"]))
        self.assertTrue(math.isnan(float(sc_df.loc[9, "w4_cusum_k05"])))
        self.assertAlmostEqual(float(sc_df.loc[10, "w4_cusum_k05"]), 1.5, places=5)
        self.assertGreater(int(sc_df.loc[10, "segment_id"]), int(sc_df.loc[8, "segment_id"]))
        self.assertEqual(str(sc_df.loc[11, "reset_reason"]), "state_key_changed")

        # Calibration guard (<199 not ready, >=199 ready) + fixture 4-tire cluster + per-time schema check.
        cal_small = calibrate_sequence_thresholds_v3(out)
        self.assertFalse(cal_small["W4_cusum_k05"]["ready"])
        self.assertTrue(math.isnan(cal_small["W4_cusum_k05"]["threshold"]))

        fx_fit = seq_model.fit(self.fx.sequence_fit_df, seed=42)
        fx_out = seq_model.score_stream(self.fx.sequence_eval_df, fx_fit)
        self.assertTrue(fx_out.formal_claim_allowed)
        cl_cids = self.fx.archetype_cycle_idx["four_tire_cluster"]
        cl_rows = fx_out.scores_df[fx_out.scores_df["cycle_idx"].isin(cl_cids)].sort_values("cycle_idx")
        self.assertGreater(float(cl_rows.iloc[2]["w4_cusum_k05"]), float(cl_rows.iloc[2]["w4_prev1_ctrl"]))

        # Calibrate on >=199 normal sequence cycles and validate PER_TIME_SCORE_COLUMNS_V3 export.
        rng = np.random.default_rng(7)
        cal_big_df = _make_sequence_df(205, state_key=self.fx.state_key, vals=rng.normal(0.0, 0.4, 205))
        cal_big_out = seq_model.score_stream(cal_big_df, fx_fit)
        cal_thr = calibrate_sequence_thresholds_v3(cal_big_out)
        self.assertTrue(cal_thr["W4_cusum_k05"]["ready"])
        self.assertTrue(cal_thr["W4_prev1_ctrl"]["ready"])

        for variant in ("W4_cusum_k05", "W4_prev1_ctrl"):
            pt_df = sequence_result_to_per_time_scores_v3(
                fx_out,
                self.fx.eval_input,
                variant=variant,
                threshold=cal_thr[variant]["threshold"],
            )
            cfg_v = RouteConfigSpec(
                route="W4",
                config_id=variant,
                input_group="w4_sequence",
                is_default_start=False,
                complexity_dim=1,
            )
            validate_per_time_scores_v3(pt_df, self.fx.eval_input, cfg_v)
            self.assertTrue(all(c in pt_df.columns for c in PER_TIME_SCORE_COLUMNS_V3))

        # Verify C->D score extraction bridge compatibility.
        bridged = extract_sequence_input_from_scores_v3(self.fx.eval_input, pt_df)
        self.assertEqual(list(bridged.columns), list(SEQUENCE_INPUT_COLUMNS_V3))

    def test_z2_onboarding_sensitivity_and_cross_boundary_isolation(self) -> None:
        pol = _SyntheticG2G3Policy(mode_kind="G2")
        self.assertIsInstance(pol, AutoReferencePolicyV3)
        spec = pol.list_specs()[0]
        prior = pol.fit_source_prior(self.world.source_summaries_a_rt, spec)
        self.assertTrue(prior.applicable)

        z2_out = run_z2_onboarding_sensitivity(
            self.world.target_z_input,
            prior,
            pol,
            spec,
            self.rt,
            self.rt_cfg,
            start_days=(13, 20, 27),
        )
        self.assertEqual(z2_out.start_days, (13, 20, 27))
        self.assertEqual(len(z2_out.summary_df), 3)
        self.assertTrue(bool(z2_out.summary_df["cold_start_sensitivity_only"].all()))
        for d in (13, 20, 27):
            rep = z2_out.replays_by_start_day[d]
            self.assertEqual(rep.decisions.scenario, "Z2")
            self.assertGreater(len(rep.decisions.cycle_idx), 0)
            self.assertTrue(bool(np.all(rep.decisions.day >= d)))

        # Corrupt target days < 20 and confirm Z2 start_day=20 decisions remain bit-for-bit identical.
        fx_tgt = self.world.fixtures[self.world.target_key]
        tel_cor = MachineTelemetry(
            machine=fx_tgt.blind_telemetry.machine,
            starts=fx_tgt.blind_telemetry.starts.copy(),
            cycle_idx=fx_tgt.blind_telemetry.cycle_idx.copy(),
            y=np.zeros_like(fx_tgt.blind_telemetry.y),
            days=fx_tgt.blind_telemetry.days.copy(),
            dates=fx_tgt.blind_telemetry.dates.copy(),
            pressure=fx_tgt.blind_telemetry.pressure.copy(),
            temp=fx_tgt.blind_telemetry.temp.copy(),
            temp_is_fresh=fx_tgt.blind_telemetry.temp_is_fresh.copy(),
            valve=fx_tgt.blind_telemetry.valve.copy() if fx_tgt.blind_telemetry.valve is not None else None,
            valve_source=fx_tgt.blind_telemetry.valve_source,
            temp_source_type=fx_tgt.blind_telemetry.temp_source_type,
            epoch_sec=fx_tgt.blind_telemetry.epoch_sec,
        )
        d20_pos = int(np.flatnonzero(tel_cor.days >= 20)[0])
        cut_sec = max(0, int(tel_cor.starts[d20_pos]) - 100)
        tel_cor.temp[:cut_sec] = 175.0
        cor_in = build_transfer_input_v3(
            tel_cor,
            self.world.target_z_input.fit_ref,
            self.world.core_cfg,
            state_key=self.world.target_z_input.state_key,
            cycle_mask=fx_tgt.eval_mask,
            split_role="target_z2_corrupted_pre20",
            fold_id=1,
            include_observations=True,
            late_arrival_offsets_by_cycle=fx_tgt.late_arrival_offsets_by_cycle,
            rel_start_arrival_delays_by_cycle=fx_tgt.rel_start_arrival_delays_by_cycle,
        )
        z2_cor = run_z2_onboarding_sensitivity(
            cor_in, prior, pol, spec, self.rt, self.rt_cfg, start_days=(20,)
        )
        d_orig20 = z2_out.replays_by_start_day[20].decisions
        d_cor20 = z2_cor.replays_by_start_day[20].decisions
        self.assertTrue(np.array_equal(d_orig20.alarm, d_cor20.alarm))
        self.assertTrue(np.allclose(d_orig20.thresholds, d_cor20.thresholds, equal_nan=True))
        self.assertEqual(
            z2_out.replays_by_start_day[20].prediction_sha256,
            z2_cor.replays_by_start_day[20].prediction_sha256,
        )

        # Group A post-hoc join on Z2 day 27 excludes day 26->27 cross-boundary first tire.
        d27_mask = self.world.target_z_input.cycles["day"].to_numpy(dtype=np.int64) >= 27
        ev_27 = evaluate_transfer_decisions_v3(
            z2_out.replays_by_start_day[27].decisions,
            self.world.target_label_store,
            self.world.target_z_input.subset(d27_mask).cycles,
            self.transfer_cfg,
            onboarding_start_day=27,
        )
        self.assertEqual(int(ev_27["summary"]["first_tires"]), 0)
        self.assertEqual(int(ev_27["summary"]["cross_boundary_subseq_tires"]), 1)

        # Empty slice (> max day) returns explicit status without crashing.
        z2_empty = run_z2_onboarding_sensitivity(
            self.world.target_z_input, prior, pol, spec, self.rt, self.rt_cfg, start_days=(999,)
        )
        self.assertEqual(str(z2_empty.summary_df.iloc[0]["status"]), "no_cycles_after_start_day")

    def test_onboarding_audit_power_outage_quarantine_and_stress(self) -> None:
        # 1. Baseline G1-T0 in Scenario H (ready with target history).
        pol_g1 = BaselineG1FixedPolicyV3()
        spec_g1 = pol_g1.list_specs()[0]
        rep_g1 = run_onboarding_audit_v3(
            self.world.target_h_input,
            None,
            pol_g1,
            spec_g1,
            self.rt,
            self.rt_cfg,
            target_history=self.world.target_h_history,
            scenario="H",
            seed=42,
        )
        self.assertTrue(rep_g1.all_passed, msg=str(rep_g1.audit_table_df))
        self.assertEqual(rep_g1.manual_intervention_count, 0)
        self.assertTrue(rep_g1.stranger_id_invariant)
        self.assertTrue(rep_g1.restart_resume_invariant)
        self.assertTrue(rep_g1.interleaved_isolation_passed)

        # 2. G2 shared blend in Scenario Z with explicit prior, peer streams, active quarantine & stress checks.
        pol_g2 = _SyntheticG2G3Policy(mode_kind="G2")
        spec_g2 = pol_g2.list_specs()[0]
        prior_g2 = pol_g2.fit_source_prior(self.world.source_summaries_a_rt, spec_g2)
        rep_g2 = run_onboarding_audit_v3(
            self.world.target_z_input,
            prior_g2,
            pol_g2,
            spec_g2,
            self.rt,
            self.rt_cfg,
            peer_inputs=[self.world.fixtures["SYN_SRC1"].eval_input],
            scenario="Z",
            seed=42,
        )
        self.assertTrue(rep_g2.all_passed, msg=str(rep_g2.audit_table_df))
        stress_g2 = rep_g2.pollution_stress_df
        self.assertEqual(set(stress_g2["burst_len"].astype(int).tolist()), {0, 1, 5, 6})
        inj_g2 = stress_g2[stress_g2["is_synthetic_injection"].astype(bool)]
        self.assertTrue(bool((inj_g2["update_queue_contamination_rate"] == 0.0).all()))
        self.assertTrue(bool((inj_g2["max_threshold_lift"] == 0.0).all()))
        self.assertTrue(bool((inj_g2["blocked_original_alarms_n"] == 0).all()))

        # 3. G3 stress test on 204-cycle cal_input with local_fit_days=0, min_cal_n=199:
        # injection inside first 20 cycles enters bootstrap/initial calibration while update_queue quarantines it.
        pol_g3 = _SyntheticG2G3Policy(mode_kind="G3", local_fit_days=0, min_cal_n=199)
        spec_g3 = pol_g3.list_specs()[0]
        prior_g3 = pol_g3.fit_source_prior(self.world.source_summaries_a_rt, spec_g3)
        stress_g3 = run_pollution_stress_v3(
            self.fx.cal_input,
            prior_g3,
            pol_g3,
            spec_g3,
            self.rt,
            self.rt_cfg,
            scenario="Z",
            seed=42,
        )
        inj6 = stress_g3[stress_g3["burst_len"].astype(int) == 6].iloc[0]
        self.assertEqual(float(inj6["update_queue_contamination_rate"]), 0.0)
        self.assertGreater(float(inj6["bootstrap_queue_contamination_rate"]), 0.0)
        self.assertGreater(float(inj6["first_cal_h0_lift"]), 0.0)

        # 4. Broken no-snapshot rollback MUST be caught by verify_power_outage_rollback_v3.
        broken_pol = _BrokenNoSnapshotRollbackPolicy(mode_kind="G2")
        broken_spec = broken_pol.list_specs()[0]
        broken_prior = broken_pol.fit_source_prior(self.world.source_summaries_a_rt, broken_spec)
        po_bad = verify_power_outage_rollback_v3(
            self.world.target_z_input,
            broken_prior,
            broken_pol,
            broken_spec,
            self.rt,
            self.rt_cfg,
            scenario="Z",
        )
        self.assertFalse(po_bad["verified_rollback_passed"])
        self.assertFalse(po_bad["passed"])

        # 5. Direct active quarantine check confirms unscorable, alarm, and suspected_switch are all blocked.
        st_active = pol_g2.init_target_state("SYN_Q", self.rt_cfg.config_id, spec_g2, prior=prior_g2, scenario="Z")
        q_res = verify_active_queue_quarantine_v3(st_active, pol_g2, spec_g2)
        self.assertTrue(q_res["passed"])
        self.assertTrue(q_res["active_checked"])
        self.assertTrue(q_res["unscorable_quarantined"])
        self.assertTrue(q_res["alarm_quarantined"])
        self.assertTrue(q_res["switch_quarantined"])

    def test_capacity_benchmark_100_and_500_states(self) -> None:
        pol = _SyntheticG2G3Policy(mode_kind="G2")
        spec = pol.list_specs()[0]
        prior = pol.fit_source_prior(self.world.source_summaries_a_rt, spec)

        cap_df = run_capacity_benchmark_v3(
            self.world.target_z_input,
            prior,
            pol,
            spec,
            self.rt,
            self.rt_cfg,
            state_counts=(100, 500),
            n_cycles_per_state=20,
            seed=42,
        )
        self.assertEqual(list(cap_df.columns), list(CAPACITY_COLUMNS_V3))
        self.assertEqual(cap_df["n_states"].tolist(), [100, 500])
        self.assertEqual(cap_df["total_cycles_processed"].tolist(), [2000, 10000])
        self.assertTrue(bool(cap_df["capacity_only_no_sample_inflation"].all()))
        self.assertFalse(bool(cap_df["site_latency_budget_known"].any()))
        for num_col in (
            "wall_elapsed_s",
            "throughput_cycles_per_s",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_max_ms",
            "peak_memory_mb",
            "state_bytes_per_machine",
            "total_state_mb",
        ):
            vals = cap_df[num_col].to_numpy(dtype=np.float64)
            self.assertTrue(bool(np.all(np.isfinite(vals) & (vals > 0.0))), msg=f"Invalid values in {num_col}: {vals}")


if __name__ == "__main__":
    unittest.main()
