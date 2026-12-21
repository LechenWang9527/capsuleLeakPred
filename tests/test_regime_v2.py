"""Unit and regression tests for E4 streaming regime model (models/regime_v2.py)."""

from __future__ import annotations

import ast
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

from capsule_leak_pred.evaluation.replay_v2 import (
    OPTIONAL_SCORE_COLUMNS_V2,
    PER_TIME_SCORE_COLUMNS_V2,
    CausalScorerModel,
    CycleDecisionV2,
    FixedThresholdPolicy,
    RegimeModelState,
    ReplayInputV2,
    StreamingRegimeModel,
    ThresholdDecision,
    ThresholdPolicySpec,
    ThresholdState,
    build_replay_input_v2,
    make_replay_v2_fixture,
    run_online_replay_v2,
    validate_per_time_scores_v2,
)
from capsule_leak_pred.features.joint_inputs import (
    FORBIDDEN_INPUT_LABEL_COLS,
    JointInputBundle,
    MachineTelemetry,
    extract_joint_bundle,
    fit_joint_reference,
)
from capsule_leak_pred.models.regime_v2 import (
    StreamingRegimeV2Model,
    evaluate_feedback_modes_audit,
    make_model,
    run_contamination_audit,
)


class _SimpleT2QuarantinePolicy(FixedThresholdPolicy):
    """Lightweight T2 quarantine threshold policy for E4 + T2 integration tests."""

    def list_policies(self) -> list[ThresholdPolicySpec]:
        return [
            ThresholdPolicySpec(
                policy_id="T2_quarantine_w200",
                mode="rolling_quarantine",
                window_w=200,
                alpha=0.005,
                min_cal_rank_n=199,
                upper_quantile=0.95,
                quantile_method="linear",
                quarantine_alarms=True,
                quarantine_unscorable=True,
                description="T2 alarm/unscorable quarantine sliding window control.",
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
        st = super().init_state(
            machine,
            config_id,
            cal_scores,
            init_history_scores,
            version_key,
            policy_spec,
            prior_valid_state=prior_valid_state,
        )
        fin = np.asarray(init_history_scores, dtype=np.float64)
        fin = fin[np.isfinite(fin)][-int(policy_spec.window_w) :]
        return ThresholdState(
            machine=st.machine,
            config_id=st.config_id,
            policy_spec=st.policy_spec,
            version_key=st.version_key,
            h0_threshold=st.h0_threshold,
            h0_cal_n=st.h0_cal_n,
            h0_cal_rank=st.h0_cal_rank,
            h0_rank_sufficient=st.h0_rank_sufficient,
            h0_status=st.h0_status,
            history_scores=tuple(float(v) for v in fin.tolist()),
            state_version=st.state_version,
            carried_from_fold_id=st.carried_from_fold_id,
            extra=dict(st.extra),
        )

    def get_threshold(self, state: ThresholdState) -> ThresholdDecision:
        if not math.isfinite(state.h0_threshold):
            return super().get_threshold(state)
        w = int(state.policy_spec.window_w)
        if len(state.history_scores) < w:
            return ThresholdDecision(
                policy_id=state.policy_spec.policy_id,
                threshold=state.h0_threshold,
                status="warmup_h0",
                state_version=state.state_version,
                reason=f"warmup_{len(state.history_scores)}_lt_{w}",
                history_len=len(state.history_scores),
                h0_threshold=state.h0_threshold,
            )
        arr = np.asarray(state.history_scores[-w:], dtype=np.float64)
        med = float(np.median(arr))
        q = float(np.quantile(arr, float(state.policy_spec.upper_quantile)))
        cand = q + (q - med)
        thr = max(float(state.h0_threshold), cand)
        return ThresholdDecision(
            policy_id=state.policy_spec.policy_id,
            threshold=thr,
            status="adaptive_active",
            state_version=state.state_version,
            reason="t2_active",
            history_len=len(state.history_scores),
            h0_threshold=state.h0_threshold,
            rolling_median=med,
            rolling_q_upper=q,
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
        hist = list(state.history_scores)
        q_al = state.quarantined_alarm_count
        q_un = state.quarantined_unscorable_count
        adm = state.admitted_count
        quarantine = (not bool(scorable)) or bool(alarm) or (not math.isfinite(float(cycle_score)))
        if quarantine_override is not None:
            quarantine = bool(quarantine_override)
        if quarantine:
            if not bool(scorable):
                q_un += 1
            elif bool(alarm):
                q_al += 1
        else:
            hist.append(float(cycle_score))
            w = int(state.policy_spec.window_w)
            if w > 0 and len(hist) > w:
                hist = hist[-w:]
            adm += 1
        return ThresholdState(
            machine=state.machine,
            config_id=state.config_id,
            policy_spec=state.policy_spec,
            version_key=state.state_version,
            h0_threshold=state.h0_threshold,
            h0_cal_n=state.h0_cal_n,
            h0_cal_rank=state.h0_cal_rank,
            h0_rank_sufficient=state.h0_rank_sufficient,
            h0_status=state.h0_status,
            history_scores=tuple(hist),
            state_version=state.state_version,
            step_count=state.step_count + 1,
            quarantined_alarm_count=q_al,
            quarantined_unscorable_count=q_un,
            admitted_count=adm,
            carried_from_fold_id=state.carried_from_fold_id,
            extra=dict(state.extra),
        )


def _clone_replay_input_with_overrides(
    base_in: ReplayInputV2,
    *,
    cycles_override: pd.DataFrame | None = None,
    temp_rise_override: np.ndarray | None = None,
    split_role: str | None = None,
) -> ReplayInputV2:
    """Create an independent ReplayInputV2 copy with optional cycles/curves overrides."""
    sub_b = base_in.bundle.subset(
        np.arange(base_in.n_cycles, dtype=np.int64),
        split_role=base_in.split_role if split_role is None else split_role,
        fold_id=base_in.fold_id,
    )
    df = sub_b.cycles.copy() if cycles_override is None else cycles_override.copy()
    curves = sub_b.curves
    if temp_rise_override is not None:
        curves.temp_rise[:] = temp_rise_override
        curves.temp_obs_mask[:] = np.isfinite(temp_rise_override)
    new_b = JointInputBundle(
        machine=sub_b.machine,
        split_role=sub_b.split_role,
        fold_id=sub_b.fold_id,
        cycles=df,
        curves=curves,
        fit_ref=sub_b.fit_ref,
        rel_t0_cutoff=sub_b.rel_t0_cutoff,
    )
    return ReplayInputV2(
        machine=base_in.machine,
        split_role=new_b.split_role,
        fold_id=base_in.fold_id,
        bundle=new_b,
        observations=base_in.observations.copy() if base_in.observations is not None else None,
        arrival_time_mode=base_in.arrival_time_mode,
        arrival_time_is_simulated=base_in.arrival_time_is_simulated,
        rel_t0_cutoff=base_in.rel_t0_cutoff,
        cutoff_abs_time_s=base_in.cutoff_abs_time_s,
    )


def _build_synthetic_cu412_shift_fixture(
    seed: int = 77,
    *,
    n_pre: int = 10,
    n_shift_normal_1: int = 25,
    n_shift_normal_2: int = 15,
    n_return_normal: int = 8,
) -> tuple[ReplayInputV2, ReplayInputV2, ReplayInputV2, np.ndarray, dict[str, Any], int]:
    """Build synthetic CU412-like shift fixture: pre -> shift -> leak 167 -> shift -> return."""
    fx = make_replay_v2_fixture(machine="CU412", n_fit=50, n_cal=205, n_eval=20, seed=seed)
    rng = np.random.default_rng(seed + 500)

    n_total_eval = n_pre + n_shift_normal_1 + 1 + n_shift_normal_2 + n_return_normal
    tmpl = fx.cal_input
    idx_rep = np.arange(n_total_eval, dtype=np.int64) % tmpl.n_cycles
    ev_b = tmpl.bundle.subset(idx_rep, split_role="eval", fold_id=0)
    df = ev_b.cycles.copy()
    curves = ev_b.curves

    base_cid = int(fx.eval_input.cycles["cycle_idx"].min())
    df["cycle_idx"] = base_cid + np.arange(n_total_eval, dtype=np.int64)
    base_start = int(tmpl.cycles["start_sec"].max()) + 1000
    df["start_sec"] = base_start + np.arange(n_total_eval, dtype=np.int64) * 920
    df["anchor_valid"] = True
    df["anchor_sec"] = df["start_sec"].to_numpy(dtype=np.float64) + 600.0
    df["anchor_reason"] = ""
    df["p0_restart_flag"] = 0.0

    # Assign 1 day per ~4 cycles so delayed 7-day feedback triggers cleanly within eval.
    shift_pos = n_pre
    leak_pos = n_pre + n_shift_normal_1
    return_pos = leak_pos + 1 + n_shift_normal_2
    df["day"] = 10 + (np.arange(n_total_eval, dtype=np.int64) // 2)

    y_eval = np.zeros(n_total_eval, dtype=np.int64)
    y_eval[leak_pos] = 1

    # Baseline process covariates from fit median.
    base_p1_dur = float(np.nanmedian(fx.fit_input.cycles["p1_pressurize_dur_s"]))
    base_p1_p = float(np.nanmedian(fx.fit_input.cycles["p1_plateau_pressure_bar"]))
    base_p3b_p = float(np.nanmedian(fx.fit_input.cycles["p3b_hold_pressure_bar"]))

    is_shifted = (np.arange(n_total_eval) >= shift_pos) & (np.arange(n_total_eval) < return_pos)
    df["p1_pressurize_dur_s"] = np.where(is_shifted, base_p1_dur + 18.0, base_p1_dur) + rng.normal(0.0, 0.4, n_total_eval)
    df["p1_plateau_pressure_bar"] = np.where(is_shifted, base_p1_p + 2.5, base_p1_p) + rng.normal(0.0, 0.05, n_total_eval)
    df["p3b_hold_pressure_bar"] = np.where(is_shifted, base_p3b_p + 2.0, base_p3b_p) + rng.normal(0.0, 0.05, n_total_eval)

    t_len = curves.temp_rise.shape[1]
    base_curve = np.linspace(0.0, 0.5, t_len)
    tr_mat = np.tile(base_curve, (n_total_eval, 1)) + rng.normal(0.0, 0.08, (n_total_eval, t_len))
    tr_mat[is_shifted] += 3.5
    # Cycle-167-style strong leak on top of shifted normal (+6.0 C above shifted normal = +9.5 C).
    tr_mat[leak_pos, 6:25] += np.linspace(5.0, 8.5, 19)

    curves.temp_rise[:] = tr_mat
    curves.temp_obs_mask[:] = True
    curves.temp_fresh_mask[:] = True
    curves.before_unload_mask[:, :24] = True
    curves.before_unload_mask[:, 24:] = False
    curves.late_gate_ok_mask[:, :21] = False
    curves.late_gate_ok_mask[:, 21:24] = True
    curves.late_gate_ok_mask[:, 24:] = False

    new_bundle = JointInputBundle(
        machine="CU412",
        split_role="eval",
        fold_id=0,
        cycles=df,
        curves=curves,
        fit_ref=ev_b.fit_ref,
    )
    eval_in = ReplayInputV2(
        machine="CU412",
        split_role="eval",
        fold_id=0,
        bundle=new_bundle,
        observations=None,
    )
    return fx.fit_input, fx.cal_input, eval_in, y_eval, fx.cfg, shift_pos


class TestRegimeV2(unittest.TestCase):
    def test_protocol_configs_and_dependency_boundaries(self) -> None:
        model = make_model()
        self.assertIsInstance(model, StreamingRegimeV2Model)
        self.assertIsInstance(model, StreamingRegimeModel)
        self.assertNotIsInstance(model, CausalScorerModel)
        self.assertEqual(model.route, "E4")

        configs = model.list_configs()
        self.assertLessEqual(len(configs), 12)
        self.assertEqual(len(configs), 5)
        self.assertEqual(len({c.config_id for c in configs}), 5)
        defaults = [c for c in configs if c.is_default_start]
        self.assertEqual(len(defaults), 1)
        self.assertEqual(defaults[0].config_id, "E4_dual_parallel_w200")

        ctrl = next(c for c in configs if c.config_id == "E4_short_term_unquarantined_ctrl")
        self.assertTrue(bool(ctrl.params["control_only"]))
        self.assertFalse(bool(ctrl.params["quarantine_alarms"]))

        src_text = (SRC / "capsule_leak_pred" / "models" / "regime_v2.py").read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)
        for mod_name in imported_modules:
            self.assertFalse(mod_name.startswith("sklearn"))
            self.assertFalse(mod_name.startswith("scipy"))
            self.assertFalse(mod_name.startswith("capsule_leak_pred.evaluation.joint_selection"))

    def test_e0_archetypes_across_machines_and_replay_integration(self) -> None:
        model = make_model()
        cfg_map = {c.config_id: c for c in model.list_configs()}
        t2_policy = _SimpleT2QuarantinePolicy()
        t2_spec = t2_policy.list_policies()[0]

        fixtures = [
            make_replay_v2_fixture(machine="CU109", valve_active=True, sparse_temp=False, seed=42),
            make_replay_v2_fixture(machine="CU119", valve_active=False, sparse_temp=False, seed=43),
            make_replay_v2_fixture(machine="CU308", valve_active=True, sparse_temp=True, seed=44),
        ]
        for fx in fixtures:
            for cid in ("E4_dual_parallel_w200", "E4_long_term_fixed", "E4_short_term_sim_w200"):
                c_spec = cfg_map[cid]
                res = run_online_replay_v2(
                    fx.fit_input,
                    fx.cal_input,
                    fx.eval_input,
                    model,
                    c_spec,
                    fx.cfg,
                    threshold_policy=t2_policy if cid == "E4_long_term_fixed" else None,
                    threshold_spec=t2_spec if cid == "E4_long_term_fixed" else None,
                    with_fallback=(fx.machine == "CU308"),
                    seed=42,
                )
                ev_sc = res["eval_scores"]
                dec: CycleDecisionV2 = res["decisions"]
                reg_tl: pd.DataFrame = res["regime_timeline"]
                validate_per_time_scores_v2(ev_sc, fx.eval_input, c_spec)
                for col in PER_TIME_SCORE_COLUMNS_V2 + OPTIONAL_SCORE_COLUMNS_V2:
                    self.assertIn(col, ev_sc.columns)
                self.assertNotIn("short_term", set(ev_sc["branch"].astype(str).unique()))
                if cid == "E4_dual_parallel_w200":
                    for aux_col in ("active_ref_mode", "long_term_aux_score", "short_term_aux_score", "short_term_scorable", "short_term_support_n"):
                        self.assertIn(aux_col, ev_sc.columns)
                    self.assertTrue(bool(ev_sc["short_term_scorable"].any()))

                self.assertEqual(len(reg_tl), fx.eval_input.n_cycles)

                # Broken anchor & missing_temp_p4a must stay unscorable and quarantined.
                broken_cid = fx.archetype_cycle_idx["broken_anchor"][0]
                miss_cid = fx.archetype_cycle_idx["missing_temp_p4a"][0]
                b_idx = int(np.flatnonzero(dec.cycle_idx == broken_cid)[0])
                m_idx = int(np.flatnonzero(dec.cycle_idx == miss_cid)[0])
                self.assertFalse(bool(dec.scorable[b_idx]))
                self.assertTrue(str(dec.unscorable_reason[b_idx]).startswith("anchor:"))
                b_tl = reg_tl[reg_tl["cycle_idx"] == broken_cid].iloc[0]
                self.assertEqual(str(b_tl["regime_status"]), "unknown")
                self.assertEqual(str(b_tl["update_action"]), "quarantined_unscorable")

                if fx.machine != "CU308":
                    self.assertFalse(bool(dec.scorable[m_idx]))
                    m_tl = reg_tl[reg_tl["cycle_idx"] == miss_cid].iloc[0]
                    self.assertEqual(str(m_tl["update_action"]), "quarantined_unscorable")

                # Early unload must mask P4B warming strictly before causal p4a_tau_stop_s (< 20s).
                eu_cid = fx.archetype_cycle_idx["early_unload"][0]
                eu_tau_stop = float(
                    fx.eval_input.cycles.loc[fx.eval_input.cycles["cycle_idx"] == eu_cid, "p4a_tau_stop_s"].iloc[0]
                )
                self.assertLess(eu_tau_stop, 20.0)
                eu_nat = ev_sc[(ev_sc["cycle_idx"] == eu_cid) & (ev_sc["scorable"]) & (ev_sc["branch"] != "fallback_A_r20")]
                self.assertTrue((eu_nat["rel_t0_s"] < eu_tau_stop).all())

                # Late second temp point (tau=5 & tau=24) must still score tau=5 without waiting for tau=24.
                l2_cid = fx.archetype_cycle_idx["late_second_temp_point"][0]
                l2_nat = ev_sc[(ev_sc["cycle_idx"] == l2_cid) & (ev_sc["scorable"]) & (ev_sc["branch"] != "fallback_A_r20")]
                self.assertTrue((l2_nat["rel_t0_s"] <= 20.0).all())
                self.assertIn(5.0, l2_nat["rel_t0_s"].tolist())

                # Late arrival sample (tau=8 arrives at t0+18): arrival_time_s must equal anchor + 18.
                la_cid = fx.archetype_cycle_idx["late_arrival_sample"][0]
                la_rows = ev_sc[(ev_sc["cycle_idx"] == la_cid) & (ev_sc["scorable"]) & (ev_sc["rel_t0_s"] == 8.0)]
                if not la_rows.empty:
                    la_anchor = float(
                        fx.eval_input.cycles.loc[fx.eval_input.cycles["cycle_idx"] == la_cid, "anchor_sec"].iloc[0]
                    )
                    np.testing.assert_allclose(la_rows["arrival_time_s"].to_numpy(), la_anchor + 18.0, atol=1e-6)

                # Early leaks (single_early_leak and 4th tire of cluster) must trigger alarm.
                ev1_cid = fx.archetype_cycle_idx["single_early_leak"][0]
                cl4_cid = fx.archetype_cycle_idx["four_tire_cluster"][-1]
                self.assertTrue(bool(dec.alarm[dec.cycle_idx == ev1_cid][0]))
                self.assertTrue(bool(dec.alarm[dec.cycle_idx == cl4_cid][0]))

    def test_label_isolation_and_future_label_mutation_invariance(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", seed=55)
        cfg_map = {c.config_id: c for c in model.list_configs()}

        for forbidden in FORBIDDEN_INPUT_LABEL_COLS:
            self.assertNotIn(forbidden, fx.fit_input.cycles.columns)
            self.assertNotIn(forbidden, fx.eval_input.cycles.columns)

        def _run_with_eval_y(y_override: np.ndarray, cid: str) -> dict[str, object]:
            tel_mod = MachineTelemetry(
                machine=fx.telemetry.machine,
                starts=fx.telemetry.starts,
                cycle_idx=fx.telemetry.cycle_idx,
                y=y_override,
                days=fx.telemetry.days,
                dates=fx.telemetry.dates,
                pressure=fx.telemetry.pressure,
                temp=fx.telemetry.temp,
                temp_is_fresh=fx.telemetry.temp_is_fresh,
                valve=fx.telemetry.valve,
                valve_source=fx.telemetry.valve_source,
                temp_source_type=fx.telemetry.temp_source_type,
                epoch_sec=fx.telemetry.epoch_sec,
            )
            fref = fit_joint_reference(tel_mod, fx.fit_mask, fx.cfg)
            full_in = build_replay_input_v2(tel_mod, fref, fx.cfg, split_role="full", fold_id=0, include_observations=True)
            f_in = full_in.subset(fx.fit_mask, split_role="fit", fold_id=0)
            c_in = full_in.subset(fx.cal_mask, split_role="cal", fold_id=0)
            e_in = full_in.subset(fx.eval_mask, split_role="eval", fold_id=0)
            return run_online_replay_v2(
                f_in, c_in, e_in, model, cfg_map[cid], fx.cfg,
                with_fallback=False, seed=42, visible_feedback_by_cycle=None,
            )

        y_zero = fx.telemetry.y.copy()
        y_zero[fx.eval_mask] = 0
        rng = np.random.default_rng(999)
        y_perm = fx.telemetry.y.copy()
        y_perm[fx.eval_mask] = rng.permutation(y_perm[fx.eval_mask])

        for cid in ("E4_dual_parallel_w200", "E4_long_term_fixed", "E4_short_term_sim_w200"):
            out_orig = _run_with_eval_y(fx.telemetry.y, cid)
            out_zero = _run_with_eval_y(y_zero, cid)
            out_perm = _run_with_eval_y(y_perm, cid)

            for out_alt in (out_zero, out_perm):
                d0: CycleDecisionV2 = out_orig["decisions"]
                d1: CycleDecisionV2 = out_alt["decisions"]
                self.assertTrue(np.array_equal(d0.scorable, d1.scorable))
                self.assertTrue(np.array_equal(d0.alarm, d1.alarm))
                np.testing.assert_allclose(d0.max_score, d1.max_score, atol=0.0, rtol=0.0, equal_nan=True)
                np.testing.assert_allclose(d0.first_alarm_rel_t0_s, d1.first_alarm_rel_t0_s, atol=0.0, rtol=0.0, equal_nan=True)
                pd.testing.assert_frame_equal(out_orig["regime_timeline"], out_alt["regime_timeline"])

    def test_prefix_causality_arrival_truncation_and_outcome_independence(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        c_spec = model.list_configs()[0]
        r_state = model.fit_long_term(fx.fit_input, c_spec, seed=42)
        self.assertTrue(r_state.applicable)

        # 1. P4A prefix truncation invariance (tau <= 10 and tau <= 20).
        one_ev = fx.eval_input.subset(np.array([0], dtype=np.int64), split_role="eval")
        sc_full, meta_full = model.score_cycle(one_ev, r_state)
        for cut in (10, 20):
            ev_cut = one_ev.truncate_p4a(cut)
            sc_cut, meta_cut = model.score_cycle(ev_cut, r_state)
            validate_per_time_scores_v2(sc_cut, ev_cut, c_spec)
            self.assertEqual(meta_full, meta_cut)
            f_sub = sc_full[sc_full["scorable"] & (sc_full["rel_t0_s"] <= float(cut))].sort_values(
                ["branch", "rel_t0_s"]
            )
            c_sub = sc_cut[sc_cut["scorable"] & (sc_cut["rel_t0_s"] <= float(cut))].sort_values(
                ["branch", "rel_t0_s"]
            )
            self.assertEqual(f_sub["branch"].tolist(), c_sub["branch"].tolist())
            np.testing.assert_allclose(f_sub["raw_score"], c_sub["raw_score"], atol=0.0, rtol=0.0)
            np.testing.assert_allclose(f_sub["short_term_aux_score"], c_sub["short_term_aux_score"], atol=0.0, rtol=0.0)

        # 2. Arrival-time truncation on late_arrival_sample (tau=8 arrives at t0+18).
        la_cid = fx.archetype_cycle_idx["late_arrival_sample"][0]
        la_pos = int(np.flatnonzero(fx.eval_input.cycles["cycle_idx"].to_numpy() == la_cid)[0])
        la_ev = fx.eval_input.subset(np.array([la_pos], dtype=np.int64), split_role="eval")
        la_anchor = float(la_ev.cycles["anchor_sec"].iloc[0])
        la_cut = la_ev.truncate_at_arrival_time(la_anchor + 12.0)
        sc_la_cut, _ = model.score_cycle(la_cut, r_state)
        validate_per_time_scores_v2(sc_la_cut, la_cut, c_spec)
        self.assertNotIn(8.0, sc_la_cut.loc[sc_la_cut["scorable"], "rel_t0_s"].tolist())

        # 3. Mid-cycle truncation before P1/P3B completion must NOT leak future regime evidence.
        dev_ev = _clone_replay_input_with_overrides(one_ev)
        dev_ev.cycles.loc[0, "p1_pressurize_dur_s"] = 999.0
        dev_ev.cycles.loc[0, "p1_plateau_pressure_bar"] = 99.0
        dev_ev.cycles.loc[0, "p3b_hold_pressure_bar"] = 99.0
        t_start = float(dev_ev.cycles["start_sec"].iloc[0])
        t_p1_end = float(dev_ev.cycles["t_p1_end_s"].iloc[0])
        dev_before_p1 = ReplayInputV2(
            machine=dev_ev.machine,
            split_role="eval",
            fold_id=0,
            bundle=dev_ev.bundle,
            observations=None,
            cutoff_abs_time_s=t_start + 5.0,
        )
        _, meta_early = model.score_cycle(dev_before_p1, r_state)
        self.assertEqual(meta_early.regime_status, "unknown")
        self.assertEqual(meta_early.n_deviating_metrics, 0)
        self.assertEqual(meta_early.reason, "missing_regime_evidence")

        # After P1 completes (2 deviated P1 metrics), P3B is still excluded before anchor_sec.
        dev_after_p1_before_p3b = ReplayInputV2(
            machine=dev_ev.machine,
            split_role="eval",
            fold_id=0,
            bundle=dev_ev.bundle,
            observations=None,
            cutoff_abs_time_s=t_p1_end + 5.0,
        )
        _, meta_mid = model.score_cycle(dev_after_p1_before_p3b, r_state)
        self.assertEqual(meta_mid.n_deviating_metrics, 2)
        self.assertNotIn("p3b_hold_pressure_bar", meta_mid.deviating_metrics)

        # 4. Regime judgment must be strictly invariant to P4A temperature outcome mutations.
        _, meta_ref = model.score_cycle(one_ev, r_state)
        for shift_c in (-5.0, 0.0, 25.0):
            mut_tr = one_ev.curves.temp_rise.copy() + shift_c
            mut_ev = _clone_replay_input_with_overrides(one_ev, temp_rise_override=mut_tr)
            _, meta_mut = model.score_cycle(mut_ev, r_state)
            self.assertEqual(meta_ref.regime_status, meta_mut.regime_status)
            self.assertEqual(meta_ref.regime_hint, meta_mut.regime_hint)
            self.assertEqual(meta_ref.deviating_metrics, meta_mut.deviating_metrics)
            self.assertEqual(meta_ref.recent_deviations_in_5, meta_mut.recent_deviations_in_5)

    def test_score_first_admit_after_and_state_immutability(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        c_spec = model.list_configs()[0]
        state0 = model.fit_long_term(fx.fit_input, c_spec, seed=42)
        q_len_0 = len(state0.short_queue)

        one_ev = fx.eval_input.subset(np.array([0], dtype=np.int64), split_role="eval")
        sc0, meta0 = model.score_cycle(one_ev, state0)
        # score_cycle must not mutate state0.
        self.assertEqual(len(state0.short_queue), q_len_0)
        self.assertEqual(state0.step_count, 0)

        # Mutate current cycle temperature wildly; score_cycle still evaluates against past state0.
        spiked_tr = one_ev.curves.temp_rise.copy()
        spiked_tr[:, :21] = 20.0
        spiked_ev = _clone_replay_input_with_overrides(one_ev, temp_rise_override=spiked_tr)
        sc_spiked, _ = model.score_cycle(spiked_ev, state0)
        self.assertGreater(float(sc_spiked["raw_score"].max()), float(sc0["raw_score"].max()) + 10.0)

        dec_norm = CycleDecisionV2(
            machine=fx.machine,
            route=model.route,
            config_id=c_spec.config_id,
            cycle_idx=one_ev.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            scorable=np.array([True]),
            alarm=np.array([False]),
            decision_status=np.array(["normal"], dtype=object),
            max_score=np.array([0.5]),
            first_alarm_rel_t0_s=np.array([np.nan]),
            first_alarm_obs_time_s=np.array([np.nan]),
            first_alarm_arrival_time_s=np.array([np.nan]),
            first_alarm_abs_time_s=np.array([np.nan]),
            first_alarm_stage=np.array(["none"], dtype=object),
            first_alarm_branch=np.array(["none"], dtype=object),
            first_alarm_timing_label=np.array(["none"], dtype=object),
            trigger_source=np.array(["none"], dtype=object),
            fallback_used=np.array([False]),
            unscorable_reason=np.array([""], dtype=object),
            thresholds=np.array([3.0]),
            threshold=3.0,
            state_versions=np.array([meta0.state_version], dtype=object),
            calibration_status="calibrated",
            rank_resolution_sufficient=True,
        )
        state1, upd1 = model.update_after_cycle(state0, one_ev, dec_norm, visible_feedback_y=None)
        self.assertEqual(state0.step_count, 0)
        self.assertEqual(len(state0.short_queue), q_len_0)
        self.assertEqual(state1.step_count, 1)
        self.assertTrue(upd1.admitted_to_short)
        self.assertEqual(upd1.action, "admitted_short")

    def test_visible_recipe_precedence_and_candidate_shift_3_of_5(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", n_fit=40, n_cal=20, n_eval=16, seed=88)
        c_spec = next(c for c in model.list_configs() if c.config_id == "E4_long_term_fixed")

        fit_df = fx.fit_input.cycles.copy()
        n_fit = len(fit_df)
        fit_recipes = np.where(np.arange(n_fit) < n_fit // 2, "R_A", "R_B")
        fit_df["recipe_version"] = fit_recipes
        fit_tr = fx.fit_input.curves.temp_rise.copy()
        fit_tr[fit_recipes == "R_B", :21] += 4.0
        fit_rec_in = _clone_replay_input_with_overrides(fx.fit_input, cycles_override=fit_df, temp_rise_override=fit_tr)

        r_state = model.fit_long_term(fit_rec_in, c_spec, seed=42)
        self.assertTrue(r_state.applicable)
        self.assertEqual(r_state.long_term_state.recipe_col, "recipe_version")
        self.assertEqual(set(r_state.long_term_state.known_recipes), {"R_A", "R_B"})

        # Cycle with known R_B and R_B-level temp_rise (+4.0 C) should score near 0 (not anomalous!).
        ev0 = fx.eval_input.subset(np.array([0], dtype=np.int64), split_role="eval")
        ev_rb_df = ev0.cycles.copy()
        ev_rb_df["recipe_version"] = "R_B"
        ev_rb_tr = ev0.curves.temp_rise.copy()
        ev_rb_tr[:, :21] += 4.0
        ev_rb = _clone_replay_input_with_overrides(ev0, cycles_override=ev_rb_df, temp_rise_override=ev_rb_tr)
        sc_rb, meta_rb = model.score_cycle(ev_rb, r_state)
        self.assertEqual(meta_rb.regime_status, "known_normal")
        self.assertFalse(meta_rb.regime_hint)
        self.assertLess(float(sc_rb["raw_score"].max()), 2.0)

        # Unseen recipe R_C must trigger deviation; 3 of 5 establishes candidate_shift.
        cur_state = r_state
        statuses: list[str] = []
        for step in range(4):
            ev_rc_df = ev0.cycles.copy()
            ev_rc_df["cycle_idx"] = int(ev0.cycles["cycle_idx"].iloc[0]) + step + 10
            ev_rc_df["recipe_version"] = "R_C"
            ev_rc = _clone_replay_input_with_overrides(ev0, cycles_override=ev_rc_df)
            _, meta_rc = model.score_cycle(ev_rc, cur_state)
            statuses.append(meta_rc.regime_status)
            dec_stub = CycleDecisionV2(
                machine=fx.machine,
                route=model.route,
                config_id=c_spec.config_id,
                cycle_idx=ev_rc.cycles["cycle_idx"].to_numpy(dtype=np.int64),
                scorable=np.array([True]),
                alarm=np.array([False]),
                decision_status=np.array(["normal"], dtype=object),
                max_score=np.array([0.0]),
                first_alarm_rel_t0_s=np.array([np.nan]),
                first_alarm_obs_time_s=np.array([np.nan]),
                first_alarm_arrival_time_s=np.array([np.nan]),
                first_alarm_abs_time_s=np.array([np.nan]),
                first_alarm_stage=np.array(["none"], dtype=object),
                first_alarm_branch=np.array(["none"], dtype=object),
                first_alarm_timing_label=np.array(["none"], dtype=object),
                trigger_source=np.array(["none"], dtype=object),
                fallback_used=np.array([False]),
                unscorable_reason=np.array([""], dtype=object),
                thresholds=np.array([3.0]),
                threshold=3.0,
                state_versions=np.array([meta_rc.state_version], dtype=object),
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )
            cur_state, _ = model.update_after_cycle(cur_state, ev_rc, dec_stub)

        self.assertEqual(statuses[:2], ["unknown", "unknown"])
        self.assertEqual(statuses[2:], ["candidate_shift", "candidate_shift"])

        # Missing recipe on a cycle falls back cleanly to process bounds.
        ev_nan_df = ev0.cycles.copy()
        ev_nan_df["recipe_version"] = np.nan
        ev_nan = _clone_replay_input_with_overrides(ev0, cycles_override=ev_nan_df)
        _, meta_nan = model.score_cycle(ev_nan, r_state)
        self.assertEqual(meta_nan.regime_status, "known_normal")

    def test_cu412_shift_three_feedback_modes_and_rollback(self) -> None:
        model = make_model()
        fit_in, cal_in, eval_in, y_eval, core_cfg, shift_pos = _build_synthetic_cu412_shift_fixture(seed=77)
        cfg_map = {c.config_id: c for c in model.list_configs()}

        # Compare label-free main on E4_short_term_sim_w200 vs E4_long_term_fixed: must produce identical alarms.
        res_lt = run_online_replay_v2(
            fit_in, cal_in, eval_in, model, cfg_map["E4_long_term_fixed"], core_cfg,
            seed=42, visible_feedback_by_cycle=None,
        )
        res_sim_lf = run_online_replay_v2(
            fit_in, cal_in, eval_in, model, cfg_map["E4_short_term_sim_w200"], core_cfg,
            seed=42, visible_feedback_by_cycle=None,
        )
        self.assertTrue(np.array_equal(res_lt["decisions"].alarm, res_sim_lf["decisions"].alarm))

        # Audit all three feedback modes on E4_short_term_sim_w200.
        audit_df = evaluate_feedback_modes_audit(
            fit_in,
            cal_in,
            eval_in,
            y_eval,
            core_cfg,
            model=model,
            config_id="E4_short_term_sim_w200",
            shift_start_pos=shift_pos,
            delay_days=7,
            seed=42,
        )
        by_mode = {str(r.feedback_mode): r for r in audit_df.itertuples(index=False)}

        # 1. Label-free main: NEVER promotes without independent confirmation.
        lf = by_mode["label_free_main"]
        self.assertFalse(bool(lf.promoted_ever))
        self.assertEqual(int(lf.ref_generation), 0)
        self.assertEqual(int(lf.leak_detected_n), 1)
        self.assertGreater(int(lf.post_shift_total_fp), 10)

        # 2. Immediate feedback: shift initial FPs occur before promotion, after promotion FPs drop to 0,
        #    Cycle-167 leak is NOT absorbed, and rollback occurs once covariates return to bounds.
        imm = by_mode["immediate_feedback"]
        self.assertTrue(bool(imm.promoted_ever))
        self.assertEqual(int(imm.ref_generation), 1)
        self.assertGreater(int(imm.initial_shift_fp), 0)
        self.assertEqual(int(imm.after_promote_fp), 0)
        self.assertEqual(int(imm.leak_detected_n), 1)
        self.assertGreaterEqual(int(imm.rollback_count), 1)

        # 3. Delayed 7-day feedback: stays unpromoted during 7-day wait, promotes only after feedback arrives,
        #    and detects the leak.
        del7 = by_mode["delayed_feedback_7d"]
        self.assertTrue(bool(del7.promoted_ever))
        self.assertGreater(int(del7.first_promoted_eval_pos), int(imm.first_promoted_eval_pos))
        self.assertGreater(int(del7.initial_shift_fp), int(imm.initial_shift_fp))
        self.assertEqual(int(del7.after_promote_fp), 0)
        self.assertEqual(int(del7.leak_detected_n), 1)

        # 4. Safety rollback when promoted short-term model misses a feedback-confirmed leak (y=1, alarm=False).
        c_spec = cfg_map["E4_short_term_sim_w200"]
        imm_map = {int(c): int(yv) for c, yv in zip(eval_in.cycles["cycle_idx"], y_eval, strict=True)}
        res_imm = run_online_replay_v2(
            fit_in, cal_in, eval_in, model, c_spec, core_cfg,
            seed=42, visible_feedback_by_cycle=imm_map,
        )
        # Reconstruct a promoted state right before return_pos to test missed-leak safety rollback directly.
        r_prom = model.fit_long_term(fit_in, c_spec, seed=42)
        for i in range(shift_pos + 16):
            one_i = eval_in.subset(np.array([i], dtype=np.int64), split_role="eval")
            _, meta_i = model.score_cycle(one_i, r_prom)
            dec_i = CycleDecisionV2(
                machine="CU412",
                route=model.route,
                config_id=c_spec.config_id,
                cycle_idx=one_i.cycles["cycle_idx"].to_numpy(dtype=np.int64),
                scorable=np.array([True]),
                alarm=np.array([i >= shift_pos]),
                decision_status=np.array(["suspected_leak" if i >= shift_pos else "normal"], dtype=object),
                max_score=np.array([5.0 if i >= shift_pos else 0.2]),
                first_alarm_rel_t0_s=np.array([5.0 if i >= shift_pos else np.nan]),
                first_alarm_obs_time_s=np.array([np.nan]),
                first_alarm_arrival_time_s=np.array([np.nan]),
                first_alarm_abs_time_s=np.array([np.nan]),
                first_alarm_stage=np.array(["P4A" if i >= shift_pos else "none"], dtype=object),
                first_alarm_branch=np.array(["regime_primary" if i >= shift_pos else "none"], dtype=object),
                first_alarm_timing_label=np.array(["causal_online_p4a"], dtype=object),
                trigger_source=np.array(["native" if i >= shift_pos else "none"], dtype=object),
                fallback_used=np.array([False]),
                unscorable_reason=np.array([""], dtype=object),
                thresholds=np.array([3.0]),
                threshold=3.0,
                state_versions=np.array([meta_i.state_version], dtype=object),
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )
            r_prom, _ = model.update_after_cycle(r_prom, one_i, dec_i, visible_feedback_y=0)
        self.assertTrue(bool(r_prom.diagnostics["promoted_to_short"]))
        missed_ev = eval_in.subset(np.array([shift_pos + 17], dtype=np.int64), split_role="eval")
        dec_miss = CycleDecisionV2(
            machine="CU412",
            route=model.route,
            config_id=c_spec.config_id,
            cycle_idx=missed_ev.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            scorable=np.array([True]),
            alarm=np.array([False]),
            decision_status=np.array(["normal"], dtype=object),
            max_score=np.array([0.4]),
            first_alarm_rel_t0_s=np.array([np.nan]),
            first_alarm_obs_time_s=np.array([np.nan]),
            first_alarm_arrival_time_s=np.array([np.nan]),
            first_alarm_abs_time_s=np.array([np.nan]),
            first_alarm_stage=np.array(["none"], dtype=object),
            first_alarm_branch=np.array(["none"], dtype=object),
            first_alarm_timing_label=np.array(["none"], dtype=object),
            trigger_source=np.array(["none"], dtype=object),
            fallback_used=np.array([False]),
            unscorable_reason=np.array([""], dtype=object),
            thresholds=np.array([3.0]),
            threshold=3.0,
            state_versions=np.array([r_prom.state_version], dtype=object),
            calibration_status="calibrated",
            rank_resolution_sufficient=True,
        )
        r_rb, upd_rb = model.update_after_cycle(r_prom, missed_ev, dec_miss, visible_feedback_y=1)
        self.assertFalse(bool(r_rb.diagnostics["promoted_to_short"]))
        self.assertEqual(upd_rb.action, "rollback_to_long")
        self.assertEqual(upd_rb.reason, "missed_feedback_confirmed_leak")
        self.assertEqual(len(res_imm["regime_timeline"]), eval_in.n_cycles)

    def test_continuous_leak_non_absorption_and_contamination_audit(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        norm_prefix = fx.eval_input.subset(np.array([0, 0, 0, 0, 0], dtype=np.int64), split_role="eval")

        audit_df = run_contamination_audit(
            fx.fit_input,
            fx.cal_input,
            norm_prefix,
            fx.cfg,
            model=model,
            leak_counts=(1, 5, 6, 10),
            inject_temp_rise_c=12.0,
            seed=42,
        )
        # All guarded E4 configs must have 0 absorbed leaks, 0 admitted leaks, and 0 score decay.
        guarded = audit_df[~audit_df["control_only"]]
        self.assertTrue(bool(guarded["non_absorption_passed"].all()))
        self.assertEqual(int(guarded["absorbed_n"].sum()), 0)
        self.assertEqual(int(guarded["admitted_leak_n"].sum()), 0)
        np.testing.assert_allclose(guarded["score_decay"].to_numpy(dtype=np.float64), 0.0, atol=1e-12)
        dp_guarded = guarded[guarded["config_id"] == "E4_dual_parallel_w200"]
        np.testing.assert_allclose(dp_guarded["short_aux_score_decay"].to_numpy(dtype=np.float64), 0.0, atol=1e-12)

        # Unquarantined stress control demonstrates contamination when quarantine is disabled.
        ctrl = audit_df[audit_df["control_only"]]
        self.assertGreater(int(ctrl["admitted_leak_n"].sum()), 0)
        ctrl_10 = ctrl[ctrl["k_consecutive_leaks"] == 10].iloc[0]
        self.assertGreater(float(ctrl_10["short_queue_mean_temp_after"]), 1.0)
        self.assertGreater(float(ctrl_10["score_decay"]), 0.0)
        self.assertGreater(int(ctrl_10["absorbed_n"]), 0)

        # Post-promotion E4_short_term_sim_w200 must also refuse to absorb 6 consecutive label-free leaks.
        fit_in, cal_in, eval_in, _, core_cfg, shift_pos = _build_synthetic_cu412_shift_fixture(seed=91)
        c_sim = next(c for c in model.list_configs() if c.config_id == "E4_short_term_sim_w200")
        r_prom = model.fit_long_term(fit_in, c_sim, seed=42)
        for i in range(shift_pos + 16):
            one_i = eval_in.subset(np.array([i], dtype=np.int64), split_role="eval")
            _, meta_i = model.score_cycle(one_i, r_prom)
            dec_i = CycleDecisionV2(
                machine="CU412",
                route=model.route,
                config_id=c_sim.config_id,
                cycle_idx=one_i.cycles["cycle_idx"].to_numpy(dtype=np.int64),
                scorable=np.array([True]),
                alarm=np.array([i >= shift_pos]),
                decision_status=np.array(["suspected_leak" if i >= shift_pos else "normal"], dtype=object),
                max_score=np.array([5.0 if i >= shift_pos else 0.2]),
                first_alarm_rel_t0_s=np.array([5.0 if i >= shift_pos else np.nan]),
                first_alarm_obs_time_s=np.array([np.nan]),
                first_alarm_arrival_time_s=np.array([np.nan]),
                first_alarm_abs_time_s=np.array([np.nan]),
                first_alarm_stage=np.array(["P4A" if i >= shift_pos else "none"], dtype=object),
                first_alarm_branch=np.array(["regime_primary" if i >= shift_pos else "none"], dtype=object),
                first_alarm_timing_label=np.array(["causal_online_p4a"], dtype=object),
                trigger_source=np.array(["native" if i >= shift_pos else "none"], dtype=object),
                fallback_used=np.array([False]),
                unscorable_reason=np.array([""], dtype=object),
                thresholds=np.array([3.0]),
                threshold=3.0,
                state_versions=np.array([meta_i.state_version], dtype=object),
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )
            r_prom, _ = model.update_after_cycle(r_prom, one_i, dec_i, visible_feedback_y=0)
        self.assertTrue(bool(r_prom.diagnostics["promoted_to_short"]))
        prom_mu_before = r_prom.diagnostics["promoted_short_ref"].mu.copy()
        prom_sc_before = r_prom.diagnostics["promoted_short_ref"].scale.copy()

        leak_tmpl = eval_in.subset(np.array([shift_pos + 1], dtype=np.int64), split_role="eval")
        leak_tr = leak_tmpl.curves.temp_rise.copy()
        leak_tr[:, :21] = 12.0
        leak_scores: list[float] = []
        cur_st = r_prom
        for step in range(6):
            l_df = leak_tmpl.cycles.copy()
            l_df["cycle_idx"] = 880000 + step
            l_ev = _clone_replay_input_with_overrides(leak_tmpl, cycles_override=l_df, temp_rise_override=leak_tr)
            sc_l, meta_l = model.score_cycle(l_ev, cur_st)
            max_l = float(sc_l.loc[sc_l["scorable"], "raw_score"].max())
            leak_scores.append(max_l)
            self.assertGreater(max_l, 5.0)
            dec_l = CycleDecisionV2(
                machine="CU412",
                route=model.route,
                config_id=c_sim.config_id,
                cycle_idx=l_ev.cycles["cycle_idx"].to_numpy(dtype=np.int64),
                scorable=np.array([True]),
                alarm=np.array([True]),
                decision_status=np.array(["suspected_leak"], dtype=object),
                max_score=np.array([max_l]),
                first_alarm_rel_t0_s=np.array([0.0]),
                first_alarm_obs_time_s=np.array([np.nan]),
                first_alarm_arrival_time_s=np.array([np.nan]),
                first_alarm_abs_time_s=np.array([np.nan]),
                first_alarm_stage=np.array(["P4A"], dtype=object),
                first_alarm_branch=np.array(["regime_primary"], dtype=object),
                first_alarm_timing_label=np.array(["causal_online_p4a"], dtype=object),
                trigger_source=np.array(["native"], dtype=object),
                fallback_used=np.array([False]),
                unscorable_reason=np.array([""], dtype=object),
                thresholds=np.array([3.0]),
                threshold=3.0,
                state_versions=np.array([meta_l.state_version], dtype=object),
                calibration_status="calibrated",
                rank_resolution_sufficient=True,
            )
            cur_st, upd_l = model.update_after_cycle(cur_st, l_ev, dec_l, visible_feedback_y=None)
            self.assertFalse(upd_l.admitted_to_short)
            self.assertEqual(upd_l.action, "quarantined_alarm")
        np.testing.assert_allclose(leak_scores, leak_scores[0], atol=1e-12)
        np.testing.assert_allclose(cur_st.diagnostics["promoted_short_ref"].mu, prom_mu_before, atol=1e-12)
        np.testing.assert_allclose(cur_st.diagnostics["promoted_short_ref"].scale, prom_sc_before, atol=1e-12)

    def test_dual_parallel_matches_long_term_primary_decisions_and_audits_short(self) -> None:
        model = make_model()
        cfg_map = {c.config_id: c for c in model.list_configs()}
        t2_policy = _SimpleT2QuarantinePolicy()
        t2_spec = t2_policy.list_policies()[0]

        # 1. Exact primary-decision equivalence across T0/T2 and with/without fallback on CU109 & CU308.
        cases = [
            (make_replay_v2_fixture(machine="CU109", valve_active=True, sparse_temp=False, seed=42), False, False),
            (make_replay_v2_fixture(machine="CU308", valve_active=True, sparse_temp=True, seed=44), True, False),
            (make_replay_v2_fixture(machine="CU308", valve_active=True, sparse_temp=True, seed=44), True, True),
        ]
        for fx, with_fb, use_t2 in cases:
            pol = t2_policy if use_t2 else None
            pspec = t2_spec if use_t2 else None
            res_lt = run_online_replay_v2(
                fx.fit_input, fx.cal_input, fx.eval_input, model, cfg_map["E4_long_term_fixed"], fx.cfg,
                threshold_policy=pol, threshold_spec=pspec, with_fallback=with_fb, seed=42,
            )
            for dp_id in ("E4_dual_parallel_w200", "E4_dual_parallel_w100"):
                res_dp = run_online_replay_v2(
                    fx.fit_input, fx.cal_input, fx.eval_input, model, cfg_map[dp_id], fx.cfg,
                    threshold_policy=pol, threshold_spec=pspec, with_fallback=with_fb, seed=42,
                )
                cal_lt = res_lt["calibration"]
                cal_dp = res_dp["calibration"]
                self.assertNotIn("short_term", cal_dp.branch_scales)
                self.assertEqual(set(cal_lt.branch_scales.keys()), set(cal_dp.branch_scales.keys()))
                self.assertEqual(cal_lt.threshold, cal_dp.threshold)

                d_lt: CycleDecisionV2 = res_lt["decisions"]
                d_dp: CycleDecisionV2 = res_dp["decisions"]
                self.assertTrue(np.array_equal(d_lt.scorable, d_dp.scorable))
                self.assertTrue(np.array_equal(d_lt.alarm, d_dp.alarm))
                self.assertTrue(np.array_equal(d_lt.decision_status, d_dp.decision_status))
                np.testing.assert_allclose(d_lt.max_score, d_dp.max_score, atol=0.0, rtol=0.0, equal_nan=True)
                np.testing.assert_allclose(
                    d_lt.first_alarm_rel_t0_s, d_dp.first_alarm_rel_t0_s, atol=0.0, rtol=0.0, equal_nan=True
                )
                np.testing.assert_allclose(
                    d_lt.first_alarm_obs_time_s, d_dp.first_alarm_obs_time_s, atol=0.0, rtol=0.0, equal_nan=True
                )
                np.testing.assert_allclose(
                    d_lt.first_alarm_arrival_time_s, d_dp.first_alarm_arrival_time_s, atol=0.0, rtol=0.0, equal_nan=True
                )
                self.assertTrue(np.array_equal(d_lt.first_alarm_branch, d_dp.first_alarm_branch))
                self.assertTrue(np.array_equal(d_lt.trigger_source, d_dp.trigger_source))
                np.testing.assert_allclose(d_lt.thresholds, d_dp.thresholds, atol=0.0, rtol=0.0, equal_nan=True)
                pd.testing.assert_frame_equal(
                    res_lt["threshold_timeline"].drop(columns=["config_id"]),
                    res_dp["threshold_timeline"].drop(columns=["config_id"]),
                )

                # Short-term queue must still update and emit finite audit scores in dual_parallel.
                dp_tl = res_dp["regime_timeline"]
                self.assertIn("admitted_short", set(dp_tl["update_action"].tolist()))
                self.assertGreater(int(dp_tl["short_queue_len"].iloc[-1]), 0)
                dp_sc = res_dp["eval_scores"]
                self.assertTrue(bool(dp_sc["short_term_scorable"].any()))

        # 2. Drift/narrowing stress check (reproduces CU308 short-term FP inflation risk):
        #    When short_queue shifts down during eval so z_st spikes above threshold on normal cycles,
        #    dual_parallel must NOT absorb short_term into main max alarms and must match long_term_fixed.
        fx308 = make_replay_v2_fixture(machine="CU308", valve_active=True, sparse_temp=True, seed=66)
        n_drift = 110
        tmpl = fx308.eval_input.subset(np.zeros(n_drift, dtype=np.int64), split_role="eval")
        d_df = tmpl.cycles.copy()
        d_df["cycle_idx"] = 700000 + np.arange(n_drift, dtype=np.int64)
        d_df["start_sec"] = 500000 + np.arange(n_drift, dtype=np.int64) * 920
        d_df["anchor_valid"] = True
        d_df["anchor_sec"] = d_df["start_sec"].to_numpy(dtype=np.float64) + 600.0
        d_df["anchor_reason"] = ""
        d_df["p0_restart_flag"] = 0.0
        d_tr = np.full_like(tmpl.curves.temp_rise, np.nan)
        # First 100 cycles flush W=100 short_queue to (-0.5 C, tight scale); last 10 sit at normal (0.05 / 0.10 C).
        d_tr[:100, 5] = -0.5
        d_tr[:100, 15] = -0.5
        d_tr[100:, 5] = 0.05
        d_tr[100:, 15] = 0.10
        drift_eval = _clone_replay_input_with_overrides(tmpl, cycles_override=d_df, temp_rise_override=d_tr)
        drift_eval.bundle.curves.before_unload_mask[:, :21] = True

        res_lt_d = run_online_replay_v2(
            fx308.fit_input, fx308.cal_input, drift_eval, model, cfg_map["E4_long_term_fixed"], fx308.cfg, seed=42,
        )
        res_dp_d = run_online_replay_v2(
            fx308.fit_input, fx308.cal_input, drift_eval, model, cfg_map["E4_dual_parallel_w100"], fx308.cfg, seed=42,
        )
        self.assertTrue(np.array_equal(res_lt_d["decisions"].alarm, res_dp_d["decisions"].alarm))
        np.testing.assert_allclose(res_lt_d["decisions"].max_score, res_dp_d["decisions"].max_score, atol=0.0, rtol=0.0)
        self.assertEqual(int(np.sum(res_dp_d["decisions"].alarm[100:])), 0)
        # Confirm short_term_aux_score did elevate relative to long_term_aux_score, proving it stayed audit-only.
        tail_sc = res_dp_d["eval_scores"][res_dp_d["eval_scores"]["cycle_idx"] >= 700100]
        self.assertGreater(
            float(tail_sc["short_term_aux_score"].max()),
            float(tail_sc["long_term_aux_score"].max()) + 1.0,
        )

        # 3. Shift fixture under immediate normal feedback: dual_parallel retains long-term alarms
        #    while short_term_aux_score adapts downward for audit.
        fit_in, cal_in, eval_in, y_eval, core_cfg, shift_pos = _build_synthetic_cu412_shift_fixture(seed=77)
        imm_map = {int(c): int(yv) for c, yv in zip(eval_in.cycles["cycle_idx"], y_eval, strict=True)}
        res_lt_sh = run_online_replay_v2(
            fit_in, cal_in, eval_in, model, cfg_map["E4_long_term_fixed"], core_cfg,
            seed=42, visible_feedback_by_cycle=imm_map,
        )
        res_dp_sh = run_online_replay_v2(
            fit_in, cal_in, eval_in, model, cfg_map["E4_dual_parallel_w200"], core_cfg,
            seed=42, visible_feedback_by_cycle=imm_map,
        )
        self.assertTrue(np.array_equal(res_lt_sh["decisions"].alarm, res_dp_sh["decisions"].alarm))
        late_shift_cid = int(eval_in.cycles["cycle_idx"].iloc[shift_pos + 22])
        late_rows = res_dp_sh["eval_scores"][res_dp_sh["eval_scores"]["cycle_idx"] == late_shift_cid]
        self.assertLess(float(late_rows["short_term_aux_score"].max()), float(late_rows["long_term_aux_score"].max()) - 2.0)

    def test_degenerate_and_not_applicable_guards(self) -> None:
        model = make_model()
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        c_spec = model.list_configs()[0]

        # 1. Empty train_input -> not_applicable.
        empty_fit = fx.fit_input.subset(np.zeros(fx.fit_input.n_cycles, dtype=bool), split_role="fit")
        st_empty = model.fit_long_term(empty_fit, c_spec, seed=42)
        self.assertFalse(st_empty.applicable)
        self.assertEqual(st_empty.status, "not_applicable")

        one_ev = fx.eval_input.subset(np.array([0], dtype=np.int64), split_role="eval")
        sc_na, meta_na = model.score_cycle(one_ev, st_empty)
        validate_per_time_scores_v2(sc_na, one_ev, c_spec)
        self.assertFalse(bool(sc_na["scorable"].any()))
        self.assertEqual(meta_na.regime_status, "unknown")

        dec_na = CycleDecisionV2(
            machine=fx.machine,
            route=model.route,
            config_id=c_spec.config_id,
            cycle_idx=one_ev.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            scorable=np.array([False]),
            alarm=np.array([False]),
            decision_status=np.array(["insufficient_info"], dtype=object),
            max_score=np.array([np.nan]),
            first_alarm_rel_t0_s=np.array([np.nan]),
            first_alarm_obs_time_s=np.array([np.nan]),
            first_alarm_arrival_time_s=np.array([np.nan]),
            first_alarm_abs_time_s=np.array([np.nan]),
            first_alarm_stage=np.array(["none"], dtype=object),
            first_alarm_branch=np.array(["none"], dtype=object),
            first_alarm_timing_label=np.array(["none"], dtype=object),
            trigger_source=np.array(["none"], dtype=object),
            fallback_used=np.array([False]),
            unscorable_reason=np.array([st_empty.reason], dtype=object),
            thresholds=np.array([np.nan]),
            threshold=float("nan"),
            state_versions=np.array([st_empty.state_version], dtype=object),
            calibration_status="not_applicable",
            rank_resolution_sufficient=False,
        )
        st_after, upd_na = model.update_after_cycle(st_empty, one_ev, dec_na)
        self.assertEqual(upd_na.action, "skipped_unapplicable")
        self.assertFalse(upd_na.admitted_to_short)
        self.assertEqual(st_after.step_count, 1)

        # 2. Constant temp_rise in fit -> degenerate.
        const_tr = np.ones_like(fx.fit_input.curves.temp_rise)
        const_fit = _clone_replay_input_with_overrides(fx.fit_input, temp_rise_override=const_tr)
        st_const = model.fit_long_term(const_fit, c_spec, seed=42)
        self.assertFalse(st_const.applicable)
        self.assertEqual(st_const.status, "degenerate")


if __name__ == "__main__":
    unittest.main()
