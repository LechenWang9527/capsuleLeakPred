"""Unit and contract tests for Phase 4 Round 2 (v2) causal online replay (zero raw data)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.joint_selection import compute_phase4_metrics
from capsule_leak_pred.evaluation.replay_v2 import (
    ARCHETYPE_NAMES,
    CAUSAL_OBS_COLUMNS,
    INTERFACE_VERSION_V2,
    PER_TIME_SCORE_COLUMNS_V2,
    AdaptiveThresholdPolicy,
    CausalScorerModel,
    CycleDecisionV2,
    FixedThresholdPolicy,
    RealTimeRouteAModel,
    RegimeCycleMeta,
    RegimeModelState,
    RegimeUpdateRecord,
    ReplayInputV2,
    StreamingRegimeModel,
    ThresholdDecision,
    ThresholdPolicySpec,
    ThresholdState,
    V1RouteAdapter,
    aggregate_cycle_decisions_v2,
    build_not_applicable_score_frame_v2,
    build_per_time_score_frame_v2,
    build_replay_input_v2,
    calibrate_joint_scores_v2,
    export_synthetic_truncated_samples,
    load_replay_v2_config,
    make_replay_v2_fixture,
    make_truncated_replay_samples,
    resolve_causal_per_time_scores,
    run_e0_and_prefix_checks,
    run_online_replay_v2,
    validate_per_time_scores_v2,
    verify_future_label_mutation_invariance,
    verify_raw_telemetry_corruption_invariance,
    verify_scorer_prefix_invariance,
)
from capsule_leak_pred.features.joint_inputs import (
    FORBIDDEN_INPUT_LABEL_COLS,
    RouteConfigSpec,
    RouteFitResult,
)
from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model


class _MockRollingThresholdPolicy:
    """Minimal T2-like rolling window policy for validating B contract with replay engine."""

    def list_policies(self) -> list[ThresholdPolicySpec]:
        return [
            ThresholdPolicySpec(
                policy_id="T2_mock_w10",
                mode="quarantined_rolling",
                window_w=10,
                alpha=0.005,
                min_cal_rank_n=199,
                quarantine_alarms=True,
                quarantine_unscorable=True,
            )
        ]

    def init_state(
        self,
        machine: str,
        config_id: str,
        cal_scores: np.ndarray,
        init_history_scores: np.ndarray,
        version_key: str,
        policy_spec: ThresholdPolicySpec,
        *,
        prior_valid_state: ThresholdState | None = None,
    ) -> ThresholdState:
        del prior_valid_state
        finite_cal = np.sort(np.asarray(cal_scores, dtype=np.float64)[np.isfinite(cal_scores)])
        h0 = float(finite_cal[-1]) if finite_cal.size > 0 else float("nan")
        hist = tuple(float(x) for x in init_history_scores[np.isfinite(init_history_scores)][-policy_spec.window_w :])
        return ThresholdState(
            machine=machine,
            config_id=config_id,
            policy_spec=policy_spec,
            version_key=version_key,
            h0_threshold=h0,
            h0_cal_n=int(finite_cal.size),
            h0_cal_rank=int(finite_cal.size),
            h0_rank_sufficient=bool(finite_cal.size >= policy_spec.min_cal_rank_n),
            h0_status="calibrated" if finite_cal.size >= policy_spec.min_cal_rank_n else "insufficient",
            history_scores=hist,
            state_version=f"{INTERFACE_VERSION_V2}|{policy_spec.policy_id}|n={len(hist)}",
        )

    def get_threshold(self, state: ThresholdState) -> ThresholdDecision:
        if len(state.history_scores) >= 3:
            med = float(np.median(state.history_scores))
            thr = float(max(state.h0_threshold, med + 1.5))
            status = "adaptive_mock"
        else:
            med = float("nan")
            thr = state.h0_threshold
            status = "fallback_h0"
        return ThresholdDecision(
            policy_id=state.policy_spec.policy_id,
            threshold=thr,
            status=status,
            state_version=state.state_version,
            reason=status,
            history_len=len(state.history_scores),
            h0_threshold=state.h0_threshold,
            rolling_median=med,
        )

    def update(
        self,
        state: ThresholdState,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        *,
        cycle_idx: int = -1,
        quarantine_override: bool | None = None,
    ) -> ThresholdState:
        del cycle_idx
        quarantined = (
            bool(quarantine_override)
            if quarantine_override is not None
            else (bool(alarm) or not bool(scorable) or not np.isfinite(cycle_score))
        )
        hist = list(state.history_scores)
        if not quarantined:
            hist.append(float(cycle_score))
            if state.policy_spec.window_w > 0:
                hist = hist[-state.policy_spec.window_w :]
        return ThresholdState(
            machine=state.machine,
            config_id=state.config_id,
            policy_spec=state.policy_spec,
            version_key=state.version_key,
            h0_threshold=state.h0_threshold,
            h0_cal_n=state.h0_cal_n,
            h0_cal_rank=state.h0_cal_rank,
            h0_rank_sufficient=state.h0_rank_sufficient,
            h0_status=state.h0_status,
            history_scores=tuple(hist),
            state_version=f"{INTERFACE_VERSION_V2}|{state.policy_spec.policy_id}|step={state.step_count + 1}",
            step_count=state.step_count + 1,
            quarantined_alarm_count=state.quarantined_alarm_count + int(bool(alarm)),
            quarantined_unscorable_count=state.quarantined_unscorable_count + int(not bool(scorable)),
            admitted_count=state.admitted_count + int(not quarantined),
        )


class _MockCausalResidualModel:
    """Minimal Group C CausalScorerModel operating strictly on CAUSAL_OBS_COLUMNS."""

    route: str = "C"

    def list_configs(self) -> list[RouteConfigSpec]:
        return [
            RouteConfigSpec(
                route="C",
                config_id="C_mock_temp_resid",
                input_group="causal_obs",
                is_default_start=True,
                complexity_dim=1,
                params={"scale_mode": "robust_z"},
            )
        ]

    def fit(self, train_input: ReplayInputV2, config: RouteConfigSpec, seed: int = 42) -> RouteFitResult:
        del seed
        obs = train_input.require_observations()
        p4a = obs[(obs["stage"] == "P4A") & obs["temp_valid"].to_numpy(dtype=bool)]
        med = float(np.median(p4a["temp_c"])) if not p4a.empty else 30.0
        return RouteFitResult(
            route="C",
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={"base_temp_c": med},
        )

    def score(self, eval_input: ReplayInputV2, fit_result: RouteFitResult) -> pd.DataFrame:
        obs = eval_input.require_observations()
        base = float(fit_result.state["base_temp_c"])
        p4a = obs[obs["stage"] == "P4A"].sort_values(["cycle_idx", "arrival_time_s", "obs_time_s"])
        valid_by_cid: dict[int, pd.DataFrame] = {
            int(cid): grp[grp["temp_valid"].to_numpy(dtype=bool)]
            for cid, grp in p4a.groupby("cycle_idx", sort=False)
        }
        cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        taus = np.arange(21, dtype=np.int64)
        mat = np.full((eval_input.n_cycles, len(taus)), np.nan, dtype=np.float64)
        scorable_mask = np.zeros((eval_input.n_cycles, len(taus)), dtype=bool)
        arr_mat = np.full((eval_input.n_cycles, len(taus)), np.nan, dtype=np.float64)
        for i, cid in enumerate(cids):
            sub = valid_by_cid.get(int(cid))
            if sub is None or sub.empty:
                continue
            for r in sub.itertuples(index=False):
                tau_i = int(round(float(r.rel_t0_s)))
                if 0 <= tau_i <= 20:
                    mat[i, tau_i] = max(0.0, float(r.temp_c) - base)
                    scorable_mask[i, tau_i] = True
                    arr_mat[i, tau_i] = float(r.arrival_time_s)
        return build_per_time_score_frame_v2(
            eval_input,
            fit_result.config.config_id,
            "C_mock_resid",
            mat,
            scorable_mask,
            offsets_s=taus,
            arrival_times_matrix=arr_mat,
            stage="P4A",
            state_version=f"{INTERFACE_VERSION_V2}|C_mock",
            timing_label="causal_online_p4a",
            unscorable_reasons="missing_temp_p4a",
        )


class _MockStreamingRegimeModel:
    """Minimal Group D StreamingRegimeModel implementing fit_long_term / score_cycle / update_after_cycle."""

    route: str = "D"

    def __init__(self) -> None:
        self._rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)

    def list_configs(self) -> list[RouteConfigSpec]:
        return [
            RouteConfigSpec(
                route="D",
                config_id="D_mock_dual_regime",
                input_group="rt_r20",
                is_default_start=True,
                complexity_dim=1,
                params={"max_tau_s": 20, "obs_mode": "all_valid_obs", "scale_mode": "identity"},
            )
        ]

    def fit_long_term(self, train_input: ReplayInputV2, config: RouteConfigSpec, seed: int = 42) -> RegimeModelState:
        rt_fit = self._rt.fit(train_input, self._rt.list_configs()[0], seed=seed)
        return RegimeModelState(
            machine=train_input.machine,
            config_id=config.config_id,
            applicable=rt_fit.applicable,
            status=rt_fit.status,
            reason=rt_fit.reason,
            state_version=f"{INTERFACE_VERSION_V2}|D_mock|long",
            long_term_state=rt_fit,
        )

    def score_cycle(self, cycle_input: ReplayInputV2, state: RegimeModelState) -> tuple[pd.DataFrame, RegimeCycleMeta]:
        df = self._rt.score(cycle_input, state.long_term_state)
        df["config_id"] = state.config_id
        df["branch"] = "D_long_term"
        df["state_version"] = state.state_version
        cid = int(cycle_input.cycles["cycle_idx"].iloc[0])
        restart = float(cycle_input.cycles["p0_restart_flag"].iloc[0]) == 1.0
        status = "candidate_shift" if restart else "known_normal"
        df["regime_state"] = status
        df["regime_hint"] = bool(restart)
        meta = RegimeCycleMeta(
            machine=cycle_input.machine,
            cycle_idx=cid,
            config_id=state.config_id,
            regime_status=status,
            regime_hint=bool(restart),
            active_ref_mode="dual_parallel" if state.short_queue else "long_term",
            deviating_metrics=("p0_restart",) if restart else (),
            n_deviating_metrics=int(restart),
            recent_deviations_in_5=int(restart),
            short_queue_len=len(state.short_queue),
            state_version=state.state_version,
        )
        return df, meta

    def update_after_cycle(
        self,
        state: RegimeModelState,
        cycle_input: ReplayInputV2,
        cycle_decision: CycleDecisionV2,
        *,
        visible_feedback_y: int | None = None,
    ) -> tuple[RegimeModelState, RegimeUpdateRecord]:
        del cycle_input
        cid = int(cycle_decision.cycle_idx[0])
        alarm = bool(cycle_decision.alarm[0])
        scorable = bool(cycle_decision.scorable[0])
        q = list(state.short_queue)
        if visible_feedback_y == 1:
            action = "quarantined_feedback"
            admitted = False
        elif alarm:
            action = "quarantined_alarm"
            admitted = False
        elif not scorable:
            action = "quarantined_unscorable"
            admitted = False
        else:
            q.append(float(cycle_decision.max_score[0]))
            q = q[-20:]
            action = "admitted_short"
            admitted = True
        sv = f"{INTERFACE_VERSION_V2}|D_mock|step={state.step_count + 1}|q={len(q)}"
        next_state = RegimeModelState(
            machine=state.machine,
            config_id=state.config_id,
            applicable=state.applicable,
            status=state.status,
            reason=state.reason,
            state_version=sv,
            long_term_state=state.long_term_state,
            short_queue=q,
            step_count=state.step_count + 1,
        )
        rec = RegimeUpdateRecord(
            cycle_idx=cid,
            action=action,
            admitted_to_short=admitted,
            short_queue_len_after=len(q),
            state_version_after=sv,
        )
        return next_state, rec


class TestReplayV2(unittest.TestCase):
    """Comprehensive synthetic unit tests for replay_v2 E0 and B/C/D contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.replay_cfg, cls.core_cfg = load_replay_v2_config(ROOT / "configs" / "replay_v2.yaml")
        cls.fx_109 = make_replay_v2_fixture(machine="CU109", seed=42, cfg=cls.core_cfg)
        cls.fx_308 = make_replay_v2_fixture(machine="CU308", sparse_temp=True, seed=43, cfg=cls.core_cfg)

    def test_no_circular_bcd_imports(self) -> None:
        src_path = ROOT / "src" / "capsule_leak_pred" / "evaluation" / "replay_v2.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden_targets = {"threshold_v2", "residual_v2", "regime_v2"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for t in forbidden_targets:
                    self.assertNotIn(t, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for t in forbidden_targets:
                        self.assertNotIn(t, alias.name)

    def test_replay_input_strips_and_guards_forbidden_labels(self) -> None:
        for col in FORBIDDEN_INPUT_LABEL_COLS:
            self.assertNotIn(col, self.fx_109.eval_input.cycles.columns)
            self.assertNotIn(col, self.fx_109.eval_input.require_observations().columns)

        bad_cycles = self.fx_109.eval_input.cycles.copy()
        bad_cycles["y"] = 0
        bad_bundle = self.fx_109.eval_input.bundle.subset(np.arange(self.fx_109.eval_input.n_cycles))
        bad_bundle.cycles = bad_cycles
        with self.assertRaises(ValueError):
            ReplayInputV2("CU109", "eval", 0, bad_bundle)

        bad_obs = self.fx_109.eval_input.require_observations().copy()
        bad_obs["target_leak"] = 0
        with self.assertRaises(ValueError):
            ReplayInputV2("CU109", "eval", 0, self.fx_109.eval_input.bundle, observations=bad_obs)

    def test_validate_per_time_scores_v2_and_not_applicable(self) -> None:
        rt = RealTimeRouteAModel()
        cfg_r20 = rt.list_configs()[0]
        fit_r = rt.fit(self.fx_109.fit_input, cfg_r20)
        sc_df = rt.score(self.fx_109.eval_input, fit_r)
        validate_per_time_scores_v2(sc_df, self.fx_109.eval_input, cfg_r20)
        self.assertTrue(all(c in sc_df.columns for c in PER_TIME_SCORE_COLUMNS_V2))

        na_df = build_not_applicable_score_frame_v2(self.fx_109.eval_input, cfg_r20, "missing_channel_test")
        validate_per_time_scores_v2(na_df, self.fx_109.eval_input, cfg_r20)
        self.assertFalse(na_df["scorable"].any())
        self.assertFalse(na_df["is_applicable"].any())

        # Corrupt: scorable=False with finite raw_score must fail.
        bad1 = sc_df.copy()
        unsc_pos = bad1.index[~bad1["scorable"].to_numpy(dtype=bool)]
        self.assertGreater(len(unsc_pos), 0)
        bad1.loc[unsc_pos[0], "raw_score"] = 1.23
        with self.assertRaises(ValueError):
            validate_per_time_scores_v2(bad1, self.fx_109.eval_input, cfg_r20)

        # Corrupt: arrival_time_s < obs_time_s must fail.
        bad2 = sc_df.copy()
        bad2.loc[bad2.index[0], "arrival_time_s"] = bad2.loc[bad2.index[0], "obs_time_s"] - 1.0
        with self.assertRaises(ValueError):
            validate_per_time_scores_v2(bad2, self.fx_109.eval_input, cfg_r20)

    def test_causal_observations_archetypes_and_four_tire_cluster(self) -> None:
        obs = self.fx_109.eval_input.require_observations()
        self.assertEqual(list(obs.columns), list(CAUSAL_OBS_COLUMNS))

        for k in ARCHETYPE_NAMES:
            self.assertIn(k, self.fx_109.archetype_cycle_idx)
            self.assertGreater(len(self.fx_109.archetype_cycle_idx[k]), 0)

        # Prior to P4A/B_P4B stages, rel_t0_s MUST be NaN.
        pre = obs[~obs["stage"].isin(["P4A", "B_P4B"])]
        post = obs[obs["stage"].isin(["P4A", "B_P4B"])]
        self.assertTrue(np.all(np.isnan(pre["rel_t0_s"].to_numpy(dtype=np.float64))))
        self.assertTrue(np.all(np.isfinite(post["rel_t0_s"].to_numpy(dtype=np.float64))))
        self.assertTrue(np.all(~pre["before_unload"].to_numpy(dtype=bool)))
        self.assertTrue(np.all(~obs.loc[obs["stage"] == "B_P4B", "before_unload"].to_numpy(dtype=bool)))

        # Verify CU119-like 4-tire cluster where ONLY tire 4 hits -> events_hit=1, first_hit excludes it.
        cluster_cids = set(self.fx_109.archetype_cycle_idx["four_tire_cluster"])
        self.assertEqual(len(cluster_cids), 4)
        ev_cids = self.fx_109.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        ev_first = self.fx_109.is_first_tire_full[self.fx_109.eval_mask]
        ev_ids = self.fx_109.event_ids_full[self.fx_109.eval_mask]
        ev_pseq = self.fx_109.pos_seq_full[self.fx_109.eval_mask]

        n_ev = len(ev_cids)
        dec_cluster = CycleDecisionV2(
            machine="CU109",
            route="A",
            config_id="cluster_test",
            cycle_idx=ev_cids.copy(),
            scorable=np.ones(n_ev, dtype=bool),
            alarm=(ev_ids == self.fx_109.cluster_event_id) & (ev_pseq == 4),
            decision_status=np.full(n_ev, "normal", dtype=object),
            max_score=np.zeros(n_ev, dtype=np.float64),
            first_alarm_rel_t0_s=np.where((ev_ids == self.fx_109.cluster_event_id) & (ev_pseq == 4), 12.0, np.nan),
            first_alarm_obs_time_s=np.full(n_ev, np.nan, dtype=np.float64),
            first_alarm_arrival_time_s=np.full(n_ev, np.nan, dtype=np.float64),
            first_alarm_abs_time_s=np.full(n_ev, np.nan, dtype=np.float64),
            first_alarm_stage=np.full(n_ev, "P4A", dtype=object),
            first_alarm_branch=np.full(n_ev, "test", dtype=object),
            first_alarm_timing_label=np.full(n_ev, "test", dtype=object),
            trigger_source=np.full(n_ev, "test", dtype=object),
            fallback_used=np.zeros(n_ev, dtype=bool),
            unscorable_reason=np.full(n_ev, "", dtype=object),
            thresholds=np.ones(n_ev, dtype=np.float64),
            threshold=1.0,
            state_versions=np.full(n_ev, INTERFACE_VERSION_V2, dtype=object),
            calibration_status="calibrated",
            rank_resolution_sufficient=True,
        )
        m_cl = compute_phase4_metrics(
            self.fx_109.eval_input.cycles,
            self.fx_109.y_eval,
            dec_cluster,
            np.ones(n_ev, dtype=bool),
            ev_ids,
            ev_first,
            ev_pseq,
            self.core_cfg,
        )
        self.assertEqual(int(m_cl["events_hit"]), 1)
        self.assertEqual(int(m_cl["first_hit"]), 0)

    def test_rt_route_a_prefix_invariance_and_fresh_control(self) -> None:
        rt = RealTimeRouteAModel(include_fresh_control=True, include_r30_control=True)
        self.assertIsInstance(rt, CausalScorerModel)
        for cfg_spec in rt.list_configs():
            out = run_online_replay_v2(
                self.fx_109.fit_input,
                self.fx_109.cal_input,
                self.fx_109.eval_input,
                rt,
                cfg_spec,
                self.core_cfg,
                with_fallback=False,
                seed=42,
            )
            p_res = verify_scorer_prefix_invariance(
                rt,
                cfg_spec,
                out["fit_result"],
                self.fx_109.eval_input,
                cutoffs=(0, 5, 10, 15, 20, 25, 30),
                with_fallback=False,
                cal_state=out["calibration"],
            )
            self.assertTrue(p_res["passed"], msg=str(p_res))

        # Smoke test make_truncated_replay_samples snapshot helper.
        snaps = make_truncated_replay_samples(self.fx_109.eval_input, cutoffs=(10, 20))
        self.assertEqual(set(snaps.keys()), {10, 20})
        self.assertEqual(snaps[10].rel_t0_cutoff, 10)

    def test_delayed_arrival_causality_and_irreversible_alarm(self) -> None:
        late_cid = int(self.fx_109.archetype_cycle_idx["late_arrival_sample"][0])
        eval_cids = self.fx_109.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        idx = int(np.flatnonzero(eval_cids == late_cid)[0])
        one_in = self.fx_109.eval_input.subset(np.array([idx], dtype=np.int64), split_role="eval", fold_id=0)
        obs = one_in.require_observations()
        delayed = obs[obs["arrival_time_s"] > obs["obs_time_s"] + 1e-6]
        self.assertGreater(len(delayed), 0)

        t0 = float(one_in.cycles["anchor_sec"].iloc[0])
        # Truncate at arrival time t0 + 10 must drop delayed points that arrived at >= t0 + 25.
        trunc_arr = one_in.truncate_at_arrival_time(t0 + 10.0)
        t_obs = trunc_arr.require_observations()
        self.assertTrue(np.all(t_obs["arrival_time_s"].to_numpy(dtype=np.float64) <= t0 + 10.0 + 1e-9))

        # Synthetic two-spike delayed score frame: alarm locks at earliest arrival (tau=2) and never revokes.
        score_rows = pd.DataFrame(
            [
                {
                    "machine": "CU109",
                    "cycle_idx": late_cid,
                    "config_id": "delay_test",
                    "branch": "A_rt",
                    "obs_time_s": t0 + 2.0,
                    "arrival_time_s": t0 + 2.0,
                    "rel_t0_s": 2.0,
                    "stage": "P4A",
                    "raw_score": 5.0,
                    "scorable": True,
                    "reason": "",
                    "state_version": INTERFACE_VERSION_V2,
                    "abs_time_s": t0 + 2.0,
                    "timing_label": "causal_online_p4a",
                    "fallback_used": False,
                },
                {
                    "machine": "CU109",
                    "cycle_idx": late_cid,
                    "config_id": "delay_test",
                    "branch": "A_rt",
                    "obs_time_s": t0 + 5.0,
                    "arrival_time_s": t0 + 22.0,
                    "rel_t0_s": 5.0,
                    "stage": "P4A",
                    "raw_score": 9.0,
                    "scorable": True,
                    "reason": "",
                    "state_version": INTERFACE_VERSION_V2,
                    "abs_time_s": t0 + 5.0,
                    "timing_label": "causal_online_p4a",
                    "fallback_used": False,
                },
            ]
        )
        taus_zero = np.arange(1, dtype=np.int64)
        fit_sc_mat = np.zeros((self.fx_109.fit_input.n_cycles, 1), dtype=np.float64)
        cal_sc_mat = np.ones((self.fx_109.cal_input.n_cycles, 1), dtype=np.float64) * 3.0
        cal = calibrate_joint_scores_v2(
            build_per_time_score_frame_v2(
                self.fx_109.fit_input,
                "delay_test",
                "A_rt",
                fit_sc_mat,
                np.ones_like(fit_sc_mat, dtype=bool),
                offsets_s=taus_zero,
            ),
            build_per_time_score_frame_v2(
                self.fx_109.cal_input,
                "delay_test",
                "A_rt",
                cal_sc_mat,
                np.ones_like(cal_sc_mat, dtype=bool),
                offsets_s=taus_zero,
            ),
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            RouteConfigSpec(
                route="A",
                config_id="delay_test",
                input_group="rt_r20",
                is_default_start=False,
                complexity_dim=1,
                params={"scale_mode": "identity"},
            ),
            self.core_cfg,
            with_fallback=False,
        )
        dec_early = aggregate_cycle_decisions_v2(score_rows, one_in, cal, max_arrival_rel_t0_s=10.0)
        dec_full = aggregate_cycle_decisions_v2(score_rows, one_in, cal, max_arrival_rel_t0_s=30.0)
        self.assertTrue(bool(dec_early.alarm[0]))
        self.assertTrue(bool(dec_full.alarm[0]))
        self.assertAlmostEqual(float(dec_early.max_score[0]), 5.0)
        self.assertAlmostEqual(float(dec_full.max_score[0]), 9.0)
        self.assertAlmostEqual(float(dec_early.first_alarm_rel_t0_s[0]), 2.0)
        self.assertAlmostEqual(float(dec_full.first_alarm_rel_t0_s[0]), 2.0)

    def test_cu308_causal_fallback_prefix_invariance(self) -> None:
        fpca = V1RouteAdapter(make_fpca_model(), state_prefix="v1_fpca")
        d_pc3 = next(c for c in fpca.list_configs() if c.config_id == "D_temp_pc3_joint")
        out = run_online_replay_v2(
            self.fx_308.fit_input,
            self.fx_308.cal_input,
            self.fx_308.eval_input,
            fpca,
            d_pc3,
            self.core_cfg,
            with_fallback=True,
            seed=43,
        )
        p_res = verify_scorer_prefix_invariance(
            fpca,
            d_pc3,
            out["fit_result"],
            self.fx_308.eval_input,
            cutoffs=(0, 5, 10, 15, 20, 25, 30),
            with_fallback=True,
            cal_state=out["calibration"],
        )
        self.assertTrue(p_res["passed"], msg=str(p_res))

        # Check late_second_temp_point cycle uses fallback at tau<=20 without future suppression.
        late2_cid = int(self.fx_308.archetype_cycle_idx["late_second_temp_point"][0])
        full_resolved = resolve_causal_per_time_scores(
            fpca.score(self.fx_308.eval_input, out["fit_result"]),
            self.fx_308.eval_input,
            d_pc3,
            allow_fallback=True,
        )
        sub_full = full_resolved[(full_resolved["cycle_idx"] == late2_cid) & (full_resolved["scorable"])]
        fb_early = sub_full[(sub_full["rel_t0_s"] <= 20.0) & (sub_full["branch"] == "fallback_A_r20")]
        self.assertGreater(len(fb_early), 0)

    def test_raw_telemetry_corruption_and_label_mutation_invariance(self) -> None:
        rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        cfg_r20 = rt.list_configs()[0]
        fit_r = rt.fit(self.fx_109.fit_input, cfg_r20)
        cal_df = rt.score(self.fx_109.cal_input, fit_r)
        fit_df = rt.score(self.fx_109.fit_input, fit_r)
        cal_r = calibrate_joint_scores_v2(
            fit_df, cal_df, self.fx_109.fit_input, self.fx_109.cal_input, cfg_r20, self.core_cfg, with_fallback=False
        )
        eval_positions = np.flatnonzero(self.fx_109.eval_mask)[:12].tolist()
        raw_res = verify_raw_telemetry_corruption_invariance(
            self.fx_109.telemetry,
            self.fx_109.fit_ref,
            self.core_cfg,
            eval_positions,
            rt,
            cfg_r20,
            fit_r,
            cutoffs=(0, 10, 20),
            with_fallback=False,
            cal_state=cal_r,
        )
        self.assertTrue(raw_res["passed"], msg=str(raw_res))

        lbl_res = verify_future_label_mutation_invariance(
            self.fx_109.telemetry,
            self.core_cfg,
            rt,
            cfg_r20,
            with_fallback=False,
            seed=42,
        )
        self.assertTrue(lbl_res["passed"], msg=str(lbl_res))

    def test_group_bcd_mock_protocols_and_truncated_exports(self) -> None:
        rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        pol_b = _MockRollingThresholdPolicy()
        self.assertIsInstance(pol_b, AdaptiveThresholdPolicy)
        out_b = run_online_replay_v2(
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            self.fx_109.eval_input,
            rt,
            rt.list_configs()[0],
            self.core_cfg,
            threshold_policy=pol_b,
            threshold_spec=pol_b.list_policies()[0],
        )
        self.assertGreater(out_b["threshold_state"].quarantined_alarm_count, 0)
        self.assertEqual(len(out_b["threshold_timeline"]), self.fx_109.eval_input.n_cycles)

        mod_c = _MockCausalResidualModel()
        self.assertIsInstance(mod_c, CausalScorerModel)
        out_c = run_online_replay_v2(
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            self.fx_109.eval_input,
            mod_c,
            mod_c.list_configs()[0],
            self.core_cfg,
        )
        self.assertEqual(len(out_c["decisions"].alarm), self.fx_109.eval_input.n_cycles)

        mod_d = _MockStreamingRegimeModel()
        self.assertIsInstance(mod_d, StreamingRegimeModel)
        out_d = run_online_replay_v2(
            self.fx_109.fit_input,
            self.fx_109.cal_input,
            self.fx_109.eval_input,
            mod_d,
            mod_d.list_configs()[0],
            self.core_cfg,
            threshold_policy=pol_b,
            threshold_spec=pol_b.list_policies()[0],
            visible_feedback_by_cycle=None,
        )
        self.assertEqual(len(out_d["regime_timeline"]), self.fx_109.eval_input.n_cycles)
        self.assertTrue((out_d["regime_timeline"]["update_action"] != "quarantined_feedback").all())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            e0_out = run_e0_and_prefix_checks(
                ROOT,
                self.replay_cfg,
                self.core_cfg,
                output_dir=tmp_dir,
                fixture_only=True,
            )
            self.assertTrue(e0_out["manifest"]["all_audit_passed"])
            trunc_dir = Path(e0_out["truncated_samples_dir"])
            t_manifest = json.loads((trunc_dir / "truncated_samples_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(t_manifest["contains_real_data"])
            self.assertTrue(t_manifest["synthetic_only"])
            cyc_pq = pd.read_parquet(trunc_dir / "synthetic_cycles.parquet")
            for forbidden in FORBIDDEN_INPUT_LABEL_COLS:
                self.assertNotIn(forbidden, cyc_pq.columns)

    def test_dual_arrival_and_obs_cutoff_truncation(self) -> None:
        # Cycle with late arrival at tau=12 (arr = obs + 20s) should not enter <=15s causal slices.
        eval_cids = self.fx_109.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        anchors = self.fx_109.eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)
        valid_pos = int(np.flatnonzero(self.fx_109.eval_input.cycles["anchor_valid"].to_numpy(dtype=bool) & np.isfinite(anchors))[0])
        cid_late = int(eval_cids[valid_pos])
        t0_late = float(anchors[valid_pos])

        full_in = build_replay_input_v2(
            self.fx_109.telemetry,
            self.fx_109.fit_ref,
            self.core_cfg,
            cycle_mask=self.fx_109.eval_mask,
            split_role="eval",
            late_arrival_offsets_by_cycle={cid_late: {12: 20.0}},
        )
        trunc_in = full_in.truncate_at_arrival_time(t0_late + 15.0)
        obs_t = trunc_in.require_observations()
        sub_obs = obs_t[obs_t["cycle_idx"] == cid_late]
        self.assertTrue((sub_obs["obs_time_s"].to_numpy(dtype=np.float64) <= t0_late + 15.0 + 1e-9).all())
        self.assertTrue((sub_obs["arrival_time_s"].to_numpy(dtype=np.float64) <= t0_late + 15.0 + 1e-9).all())
        self.assertFalse(np.any((sub_obs["rel_t0_s"].to_numpy(dtype=np.float64) == 12.0)))
        tau12_idx = int(np.flatnonzero(trunc_in.bundle.curves.p4a_offsets_s == 12)[0])
        self.assertFalse(bool(trunc_in.bundle.curves.temp_obs_mask[valid_pos, tau12_idx]))
        self.assertTrue(np.isnan(float(trunc_in.bundle.curves.temp_rise[valid_pos, tau12_idx])))

        # build_replay_input_v2(..., rel_t0_cutoff=15, arrival_delay_s=20.0) must strip unarrived points.
        delayed_rel_in = build_replay_input_v2(
            self.fx_109.telemetry,
            self.fx_109.fit_ref,
            self.core_cfg,
            cycle_mask=self.fx_109.eval_mask,
            split_role="eval",
            rel_t0_cutoff=15,
            arrival_delay_s=20.0,
        )
        d_obs = delayed_rel_in.require_observations()
        self.assertTrue((np.isnan(d_obs["rel_t0_s"].to_numpy(dtype=np.float64)) | (d_obs["rel_t0_s"].to_numpy(dtype=np.float64) <= -5.0 + 1e-9)).all())

        # aggregate_cycle_decisions_v2 with max_rel_t0_s + max_arrival_rel_t0_s drops late-arrival spike at tau=12.
        rt = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
        cfg_a = rt.list_configs()[0]
        fit_a = rt.fit(self.fx_109.fit_input, cfg_a, seed=42)
        sc_f = rt.score(self.fx_109.fit_input, fit_a)
        sc_c = rt.score(self.fx_109.cal_input, fit_a)
        cal_a = calibrate_joint_scores_v2(sc_f, sc_c, self.fx_109.fit_input, self.fx_109.cal_input, cfg_a, self.core_cfg)
        one_ev = self.fx_109.eval_input.subset(np.array([valid_pos], dtype=np.int64), split_role="eval")
        sc_e = build_per_time_score_frame_v2(
            one_ev,
            cfg_a.config_id,
            "p4a_rt_r20",
            np.array([[0.0, float(cal_a.threshold) * 100.0 + 50.0]], dtype=np.float64),
            np.array([[True, True]], dtype=bool),
            offsets_s=np.array([5.0, 12.0], dtype=np.float64),
            stage="P4A",
            state_version=INTERFACE_VERSION_V2,
            timing_label="causal_online",
            arrival_times_matrix=np.array([[t0_late + 5.0, t0_late + 32.0]], dtype=np.float64),
        )
        dec_both = aggregate_cycle_decisions_v2(
            sc_e, one_ev, cal_a, max_rel_t0_s=15.0, max_arrival_rel_t0_s=15.0
        )
        self.assertFalse(bool(dec_both.alarm[0]))
        self.assertAlmostEqual(float(dec_both.max_score[0]), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
