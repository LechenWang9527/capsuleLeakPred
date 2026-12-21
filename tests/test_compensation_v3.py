"""Zero-real-data unit, causality, and W0-W3 verification tests for compensation_v3."""

from __future__ import annotations

import ast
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
    OPTIONAL_SCORE_COLUMNS_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    SEQUENCE_INPUT_COLUMNS_V3,
    BaselineG1FixedPolicyV3,
    CausalScorerV3,
    ChannelMetadataV3,
    RealTimeRouteAModelV3,
    TargetHistorySeedV3,
    TransferInputV3,
    TransferableScorerV3,
    ValveAuditProviderV3,
    ValveChannelAuditV3,
    aggregate_cycle_decisions_v3,
    anonymize_transfer_input,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
    evaluate_transfer_decisions_v3,
    extract_sequence_input_from_scores_v3,
    load_transfer_v3_config,
    make_f1_synthetic_fold_fixture,
    run_transfer_replay_v3,
    split_telemetry_and_labels_v3,
    validate_per_time_scores_v3,
    verify_future_batch_and_label_invariance,
    verify_stranger_id_invariance,
    verify_transfer_prefix_invariance,
)
from capsule_leak_pred.features.compensation_v3 import (
    HOLD_STAGES_V3,
    compute_w1_30s_cost_integral,
    detect_actions_and_match_responses,
    evaluate_stage_compensation,
    extract_hold_compensation_series,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec
from capsule_leak_pred.models.compensation_v3 import (
    DEFAULT_CONFIG_PATH,
    FittedCompensationStateV3,
    HoldCompensationModelV3,
    W0_DIAG_COLUMNS_V3,
    calibrate_supplement_threshold_v3,
    evaluate_supplement_branch_bundle_v3,
    load_compensation_v3_config,
    make_compensation_model,
    summarize_w0_distance_to_threshold,
)


def _clone_input_with_obs(base_in: TransferInputV3, new_obs: pd.DataFrame) -> TransferInputV3:
    return TransferInputV3(
        state_key=base_in.state_key,
        split_role=base_in.split_role,
        fold_id=base_in.fold_id,
        bundle=base_in.bundle,
        metadata=base_in.metadata,
        observations=new_obs,
        rel_t0_cutoff=base_in.rel_t0_cutoff,
        cutoff_abs_time_s=base_in.cutoff_abs_time_s,
    )


class TestCompensationV3(unittest.TestCase):
    """Comprehensive synthetic unit, causality, and W0-W3 verification tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.transfer_cfg, cls.core_cfg = load_transfer_v3_config(ROOT / "configs" / "transfer_v3.yaml")
        cls.world = make_f1_synthetic_fold_fixture(
            seed=42,
            core_cfg=cls.core_cfg,
            transfer_cfg=cls.transfer_cfg,
        )
        cls.fx = cls.world.fixtures["SYN_TGT"]
        cls.fx_const = cls.world.fixtures["SYN_SRC2"]
        cls.model = make_compensation_model()
        cls.cfgs = {c.config_id: c for c in cls.model.list_configs()}

    def test_protocol_yaml_and_no_forbidden_imports(self) -> None:
        self.assertIsInstance(self.model, HoldCompensationModelV3)
        self.assertIsInstance(self.model, CausalScorerV3)
        self.assertIsInstance(self.model, TransferableScorerV3)
        self.assertIsInstance(self.model, ValveAuditProviderV3)
        self.assertEqual(self.model.route, "W_COMP")
        self.assertTrue(DEFAULT_CONFIG_PATH.exists())

        configs = self.model.list_configs()
        self.assertEqual(sum(1 for c in configs if c.is_default_start), 1)
        for req_id in ("W1_valve_peak", "W1_valve_cost_30s", "W2_press_recovery", "W3_joint_w1_w2"):
            self.assertIn(req_id, self.cfgs)

        w_defs = self.transfer_cfg["w_compensation_defaults"]
        comp_cfg = load_compensation_v3_config(DEFAULT_CONFIG_PATH)["model"]
        for key in (
            "hold_stages",
            "action_pos_delta_quantile",
            "action_merge_window_s",
            "response_window_start_s",
            "response_window_end_s",
            "integral_window_s",
            "integral_min_valid_s",
            "integral_max_gap_s",
            "ridge_alpha",
            "scale_floor",
            "cusum_tolerance_k",
            "supplement_tail_alpha",
            "min_actions_for_applicable",
        ):
            self.assertEqual(comp_cfg[key], w_defs[key], msg=f"YAML mismatch on {key}")

        # Verify no sklearn/scipy/Group B/D imports or hardcoded machine identifiers in Group C modules.
        forbidden_mods = {"sklearn", "scipy", "auto_reference_v3", "onboarding_v3", "sequence_v3"}
        forbidden_ids = ("CU109", "CU119", "CU308", "CU410", "CU412", "CUG02")
        for rel in (
            "src/capsule_leak_pred/features/compensation_v3.py",
            "src/capsule_leak_pred/models/compensation_v3.py",
        ):
            src_txt = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src_txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for fm in forbidden_mods:
                        self.assertNotIn(fm, node.module)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        for fm in forbidden_mods:
                            self.assertNotIn(fm, alias.name)
            for mid in forbidden_ids:
                self.assertNotIn(mid, src_txt)
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("scipy", sys.modules)

    def test_all_configs_schema_empty_and_inapplicable_valve(self) -> None:
        required_cols = list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3)
        for cfg_id, cfg_spec in self.cfgs.items():
            fit_res = self.model.fit(self.fx.fit_input, cfg_spec, seed=42)
            self.assertTrue(fit_res.applicable, msg=f"{cfg_id}: {fit_res.reason}")
            scores_df = self.model.score(self.fx.eval_input, fit_res)
            validate_per_time_scores_v3(scores_df, self.fx.eval_input, cfg_spec)
            for col in required_cols:
                self.assertIn(col, scores_df.columns)

            sc_stages = set(scores_df.loc[scores_df["scorable"].to_numpy(dtype=bool), "stage"].astype(str))
            self.assertTrue(sc_stages.issubset(set(HOLD_STAGES_V3)))
            self.assertFalse(sc_stages & {"P3A", "P4A", "B_P4B"})

            empty_in = self.fx.eval_input.subset(np.zeros(self.fx.eval_input.n_cycles, dtype=bool))
            empty_df = self.model.score(empty_in, fit_res)
            validate_per_time_scores_v3(empty_df, empty_in, cfg_spec)
            self.assertTrue(empty_df.empty)

        # Constant or missing valve must return applicable=False and unscorable NaN scores.
        for cfg_spec in self.cfgs.values():
            fit_bad = self.model.fit(self.fx_const.fit_input, cfg_spec, seed=42)
            self.assertFalse(fit_bad.applicable)
            self.assertEqual(fit_bad.status, "not_applicable")
            sc_bad = self.model.score(self.fx_const.eval_input, fit_bad)
            validate_per_time_scores_v3(sc_bad, self.fx_const.eval_input, cfg_spec)
            self.assertFalse(bool(sc_bad["scorable"].any()))
            self.assertFalse(bool(sc_bad["is_applicable"].any()))
            self.assertTrue(np.all(np.isnan(sc_bad["raw_score"].to_numpy(dtype=np.float64))))

        # Metadata valve_present=False must return not_applicable on both fit and score.
        fit_ok = self.model.fit(self.fx.fit_input, self.cfgs["W1_valve_peak"], seed=42)
        no_meta_fit = ChannelMetadataV3(
            state_key=self.fx.fit_input.state_key,
            temp_source_type=self.fx.fit_input.metadata.temp_source_type,
            pressure_source_type=self.fx.fit_input.metadata.pressure_source_type,
            pressure_setpoint_available=False,
            valve_present=False,
            valve_semantic_status="unavailable",
        )
        no_valve_fit_in = TransferInputV3(
            state_key=self.fx.fit_input.state_key,
            split_role="fit",
            fold_id=0,
            bundle=self.fx.fit_input.bundle,
            metadata=no_meta_fit,
            observations=self.fx.fit_input.observations,
        )
        self.assertFalse(self.model.fit(no_valve_fit_in, self.cfgs["W1_valve_peak"], seed=42).applicable)

        no_meta = ChannelMetadataV3(
            state_key=self.fx.eval_input.state_key,
            temp_source_type=self.fx.eval_input.metadata.temp_source_type,
            pressure_source_type=self.fx.eval_input.metadata.pressure_source_type,
            pressure_setpoint_available=False,
            valve_present=False,
            valve_semantic_status="unavailable",
        )
        no_valve_in = TransferInputV3(
            state_key=self.fx.eval_input.state_key,
            split_role="eval",
            fold_id=0,
            bundle=self.fx.eval_input.bundle,
            metadata=no_meta,
            observations=self.fx.eval_input.observations,
        )
        sc_nv = self.model.score(no_valve_in, fit_ok)
        validate_per_time_scores_v3(sc_nv, no_valve_in, self.cfgs["W1_valve_peak"])
        self.assertFalse(bool(sc_nv["scorable"].any()))
        self.assertFalse(bool(sc_nv["is_applicable"].any()))

        # Insufficient actions: W1 active while W2/W3 must report not_applicable.
        low_act_cfg = RouteConfigSpec(
            route="W_COMP",
            config_id="W2_press_recovery",
            input_group="w2_press_recovery",
            is_default_start=False,
            complexity_dim=2,
            requires_valve_p3b=True,
            uses_early_branch=True,
            params={"branch_kind": "w2_press_recovery", "min_actions_for_applicable": 99999},
        )
        fit_low_act = self.model.fit(self.fx.fit_input, low_act_cfg, seed=42)
        self.assertFalse(fit_low_act.applicable)
        self.assertIn("insufficient_valve_actions", fit_low_act.reason)

        # observations=None fallback must gracefully report not_applicable (no crash).
        no_obs_in = TransferInputV3(
            state_key=self.fx.eval_input.state_key,
            split_role="eval",
            fold_id=0,
            bundle=self.fx.eval_input.bundle,
            metadata=self.fx.eval_input.metadata,
            observations=None,
        )
        sc_no_obs = self.model.score(no_obs_in, fit_ok)
        validate_per_time_scores_v3(sc_no_obs, no_obs_in, self.cfgs["W1_valve_peak"])
        self.assertFalse(bool(sc_no_obs["scorable"].any()))

    def test_causality_no_self_input_and_prefix_invariance(self) -> None:
        # 1. W1 target self-input isolation: mutating valve_pct[i] or pressure_bar[i] must NOT alter w1_predicted[i].
        one_in = self.fx.eval_input.subset(np.array([0], dtype=np.int64))
        w2_fit = self.model.fit(self.fx.fit_input, self.cfgs["W2_press_recovery"], seed=42)
        assert isinstance(w2_fit.state, FittedCompensationStateV3)
        p3b_params = w2_fit.state.stage_models["P3B"]
        eff_cfg = w2_fit.state.effective_model_cfg

        ser0 = extract_hold_compensation_series(one_in, eff_cfg)
        res0 = evaluate_stage_compensation(ser0, p3b_params, eff_cfg)
        elig_ix = np.flatnonzero(res0.w1_eligible)
        self.assertGreater(elig_ix.size, 5)
        pick_local = int(elig_ix[-5])
        pick_obs_t = float(ser0.obs_time_s[res0.row_idx[pick_local]])

        obs_mut = one_in.require_observations().copy()
        hit_r = obs_mut["obs_time_s"].to_numpy(dtype=np.float64) == pick_obs_t
        obs_mut.loc[hit_r, "valve_pct"] = obs_mut.loc[hit_r, "valve_pct"] + 12.0
        obs_mut.loc[hit_r, "pressure_bar"] = obs_mut.loc[hit_r, "pressure_bar"] - 1.5
        ser1 = extract_hold_compensation_series(_clone_input_with_obs(one_in, obs_mut), eff_cfg)
        res1 = evaluate_stage_compensation(ser1, p3b_params, eff_cfg)
        self.assertTrue(
            math.isclose(float(res0.w1_predicted[pick_local]), float(res1.w1_predicted[pick_local]), abs_tol=1e-12)
        )

        # 2. W2 target self-input isolation: mutating response pressure[r] must NOT alter resp_pred_dp_bar.
        m_ix = np.flatnonzero(res0.w2_scorable)
        self.assertGreater(m_ix.size, 0)
        act_k = int(m_ix[0])
        resp_obs_t = float(res0.resp_obs_time_s[act_k])
        obs_mut2 = one_in.require_observations().copy()
        hit_resp = obs_mut2["obs_time_s"].to_numpy(dtype=np.float64) == resp_obs_t
        obs_mut2.loc[hit_resp, "pressure_bar"] = obs_mut2.loc[hit_resp, "pressure_bar"] - 2.0
        ser2 = extract_hold_compensation_series(_clone_input_with_obs(one_in, obs_mut2), eff_cfg)
        res2 = evaluate_stage_compensation(ser2, p3b_params, eff_cfg)
        self.assertTrue(
            math.isclose(float(res0.resp_pred_dp_bar[act_k]), float(res2.resp_pred_dp_bar[act_k]), abs_tol=1e-12)
        )

        # 3. No response backdating: W2/W3 evidence_time_s >= arrival_time_s >= obs_time_s >= action_time_s + 5.0.
        for cfg_id in ("W2_press_recovery", "W3_joint_w1_w2"):
            fit_c = self.model.fit(self.fx.fit_input, self.cfgs[cfg_id], seed=42)
            sc_df = self.model.score(self.fx.eval_input, fit_c)
            sc_ok = sc_df[sc_df["scorable"].to_numpy(dtype=bool)]
            self.assertGreater(len(sc_ok), 0)
            obs_t = sc_ok["obs_time_s"].to_numpy(dtype=np.float64)
            arr_t = sc_ok["arrival_time_s"].to_numpy(dtype=np.float64)
            ev_t = sc_ok["evidence_time_s"].to_numpy(dtype=np.float64)
            act_t = sc_ok["action_time_s"].to_numpy(dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(act_t)))
            self.assertTrue(np.all(obs_t >= act_t + 5.0 - 1e-9))
            self.assertTrue(np.all(obs_t <= act_t + 7.0 + 1e-9))
            self.assertTrue(np.all(arr_t >= obs_t - 1e-9))
            self.assertTrue(np.all(ev_t >= arr_t - 1e-9))
            self.assertTrue(np.all(ev_t >= act_t + 5.0 - 1e-9))

        # 4. Held valve isolation: valve_fresh=False must NOT score W1 or trigger actions.
        obs_held = one_in.require_observations().copy()
        p3b_m = (obs_held["stage"] == "P3B").to_numpy(dtype=bool)
        p3b_rows = np.flatnonzero(p3b_m)
        obs_held.loc[p3b_rows[5:], "valve_pct"] = float(obs_held.loc[p3b_rows[5], "valve_pct"]) + 10.0
        obs_held.loc[p3b_rows[5:], "valve_fresh"] = False
        held_in = _clone_input_with_obs(one_in, obs_held)
        for cfg_id in ("W1_valve_peak", "W1_valve_cost_30s", "W2_press_recovery"):
            fit_c = self.model.fit(self.fx.fit_input, self.cfgs[cfg_id], seed=42)
            sc_h = self.model.score(held_in, fit_c)
            validate_per_time_scores_v3(sc_h, held_in, self.cfgs[cfg_id])
            sc_h_ok = sc_h[sc_h["scorable"].to_numpy(dtype=bool)]
            if not sc_h_ok.empty:
                cutoff_t = float(obs_held.loc[p3b_rows[5], "obs_time_s"])
                if cfg_id in ("W1_valve_peak", "W1_valve_cost_30s"):
                    self.assertTrue(np.all(sc_h_ok["obs_time_s"].to_numpy(dtype=np.float64) < cutoff_t))
                else:
                    self.assertTrue(np.all(sc_h_ok["action_time_s"].to_numpy(dtype=np.float64) < cutoff_t))

        # 5. P4A prefix invariance for all 4 configs.
        for cfg_id, cfg_spec in self.cfgs.items():
            fit_c = self.model.fit(self.fx.fit_input, cfg_spec, seed=42)
            p_res = verify_transfer_prefix_invariance(
                self.model, cfg_spec, fit_c, self.fx.eval_input, cutoffs=(0, 5, 10, 15, 20, 25, 30)
            )
            self.assertTrue(p_res["passed"], msg=f"{cfg_id} prefix failed: {p_res}")

        # 6. Mid-hold-stage out-of-order arrival truncation invariance.
        ooo_cid = self.fx.archetype_cycle_idx["out_of_order_arrival"][0]
        ev_cids = self.fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        ooo_pos = int(np.flatnonzero(ev_cids == ooo_cid)[0])
        ooo_in = self.fx.eval_input.subset(np.array([ooo_pos], dtype=np.int64))
        ooo_obs = ooo_in.require_observations().copy()
        s_ooo = float(ooo_in.cycles["start_sec"].iat[0])
        # Delay a P3B action row (rel_start=430) past both its response (435) and P4A t0 (600 + 5)!
        act430_mask = (ooo_obs["stage"] == "P3B") & (np.abs(ooo_obs["rel_start_s"] - 430.0) < 0.5)
        ooo_obs.loc[act430_mask, "arrival_time_s"] = s_ooo + 605.0
        ooo_delayed_in = _clone_input_with_obs(ooo_in, ooo_obs)

        for cfg_id, cfg_spec in self.cfgs.items():
            fit_c = self.model.fit(self.fx.fit_input, cfg_spec, seed=42)
            full_df = self.model.score(ooo_delayed_in, fit_c)
            validate_per_time_scores_v3(full_df, ooo_delayed_in, cfg_spec)
            for cut_off in (425.0, 440.0, 520.0, 602.0, 610.0):
                cut_s = s_ooo + cut_off
                trunc_in = ooo_delayed_in.truncate_at_arrival_time(cut_s)
                trunc_df = self.model.score(trunc_in, fit_c)
                validate_per_time_scores_v3(trunc_df, trunc_in, cfg_spec)

                def _to_map(df: pd.DataFrame, max_ev: float | None) -> dict[tuple[str, float, float, float], float]:
                    sub = df[df["scorable"].to_numpy(dtype=bool)]
                    out: dict[tuple[str, float, float, float], float] = {}
                    for r in sub[["branch", "obs_time_s", "arrival_time_s", "evidence_time_s", "raw_score"]].itertuples(index=False):
                        if max_ev is not None and (float(r.evidence_time_s) > max_ev + 1e-9 or float(r.obs_time_s) > max_ev + 1e-9):
                            continue
                        out[(str(r.branch), round(float(r.obs_time_s), 6), round(float(r.arrival_time_s), 6), round(float(r.evidence_time_s), 6))] = float(r.raw_score)
                    return out

                exp_m = _to_map(full_df, cut_s)
                got_m = _to_map(trunc_df, None)
                self.assertEqual(set(exp_m.keys()), set(got_m.keys()), msg=f"{cfg_id} key mismatch at {cut_off}")
                for k_item in exp_m:
                    self.assertTrue(math.isclose(exp_m[k_item], got_m[k_item], abs_tol=1e-10))

        # 7. Future-batch, label-mutation, and stranger-ID invariance.
        pol = BaselineG1FixedPolicyV3()
        spec = pol.list_specs()[0]
        w3_cfg = self.cfgs["W3_joint_w1_w2"]
        fb_res = verify_future_batch_and_label_invariance(self.fx, self.model, w3_cfg, pol, spec, prefix_cycles_k=30, seed=42)
        self.assertTrue(fb_res["passed"], msg=str(fb_res))

        w3_fit = self.model.fit(self.fx.fit_input, w3_cfg, seed=42)
        sc_orig = self.model.score(self.fx.eval_input, w3_fit)
        sc_anon = self.model.score(anonymize_transfer_input(self.fx.eval_input, "STRANGER_PRESS_XYZ"), w3_fit)
        np.testing.assert_allclose(
            sc_orig["raw_score"].to_numpy(dtype=np.float64),
            sc_anon["raw_score"].to_numpy(dtype=np.float64),
            equal_nan=True,
        )
        str_res = verify_stranger_id_invariance(
            self.fx.eval_input, self.model, w3_cfg, pol, spec, scenario="Z", seed=42
        )
        self.assertTrue(str_res["passed"], msg=str(str_res))

    def test_physical_constraints_and_edge_cases(self) -> None:
        # 1. Active depressurization (< 6 bar or finite rel_t0_s) excluded even with high valve opening.
        one_in = self.fx.eval_input.subset(np.array([0], dtype=np.int64))
        obs_dep = one_in.require_observations().copy()
        p3b_ix = np.flatnonzero((obs_dep["stage"] == "P3B").to_numpy(dtype=bool))
        obs_dep.loc[p3b_ix[-10:], "pressure_bar"] = 4.5
        obs_dep.loc[p3b_ix[-10:], "valve_pct"] = 25.0
        obs_dep.loc[p3b_ix[-10:], "valve_fresh"] = True
        dep_in = _clone_input_with_obs(one_in, obs_dep)

        w1_fit = self.model.fit(self.fx.fit_input, self.cfgs["W1_valve_peak"], seed=42)
        sc_dep = self.model.score(dep_in, w1_fit)
        dep_t_start = float(obs_dep.loc[p3b_ix[-10], "obs_time_s"])
        sc_dep_ok = sc_dep[sc_dep["scorable"].to_numpy(dtype=bool)]
        self.assertTrue(np.all(sc_dep_ok["obs_time_s"].to_numpy(dtype=np.float64) < dep_t_start))

        # 2. Known setpoint vs causal pre-action confirmed plateau fallback.
        obs_sp = one_in.require_observations().copy()
        obs_sp["pressure_setpoint_bar"] = 11.25
        obs_sp["pressure_setpoint_valid"] = True
        ser_sp = extract_hold_compensation_series(_clone_input_with_obs(one_in, obs_sp), self.cfgs["W1_valve_peak"].params)
        self.assertTrue(np.all(ser_sp.setpoint_missing_flag == 0.0))
        np.testing.assert_allclose(ser_sp.pressure_target_bar, 11.25)

        obs_no_sp = one_in.require_observations().copy()
        p3b_m = (obs_no_sp["stage"] == "P3B").to_numpy(dtype=bool)
        p3b_r = np.flatnonzero(p3b_m)
        # Mutate late P3B pressure after point 20: early plateau targets (< point 20) must be unchanged.
        ser_nosp_orig = extract_hold_compensation_series(one_in, {})
        obs_no_sp.loc[p3b_r[20:], "pressure_bar"] = 13.8
        ser_nosp_mut = extract_hold_compensation_series(_clone_input_with_obs(one_in, obs_no_sp), {})
        self.assertTrue(np.all(ser_nosp_orig.setpoint_missing_flag == 1.0))
        p3b_ser_ix = np.flatnonzero(ser_nosp_orig.stage == "P3B")
        np.testing.assert_allclose(
            ser_nosp_orig.pressure_target_bar[p3b_ser_ix[:20]],
            ser_nosp_mut.pressure_target_bar[p3b_ser_ix[:20]],
            equal_nan=True,
        )

        # 3. 30s integral gap rule (<= 3s gap, >= 20s valid duration, held points do not advance duration).
        t_arr = np.arange(0.0, 35.0, dtype=np.float64)
        c_pos = np.zeros(35, dtype=np.int64)
        blk = np.zeros(35, dtype=np.int64)
        pos_r = np.ones(35, dtype=np.float64) * 2.0
        sv = np.ones(35, dtype=bool)
        # Insert a 5-second gap [10..14]: remaining continuous segments are 0..9 (9s) and 15..34 (19s).
        # Total valid duration over 0..34 is 9 + 19 = 28s, but over any 30s window [t-30, t] at t=34:
        # [4, 9] (5s) + [15, 34] (19s) = 24s >= 20s; while at t=24: [0, 9] (9s) + [15, 24] (9s) = 18s < 20s!
        sv[10:15] = False
        sc_int, raw_int, dur_int, rsn_int = compute_w1_30s_cost_integral(
            t_arr, c_pos, blk, pos_r, sv, stage="P3B", non_monotonic_cycles=frozenset(), window_s=30.0, min_valid_s=20.0, max_gap_s=3.0
        )
        self.assertFalse(bool(sc_int[24]))
        self.assertTrue(math.isclose(float(dur_int[24]), 18.0, abs_tol=1e-9))
        self.assertIn("insufficient_valid_duration_30s", str(rsn_int[24]))
        self.assertTrue(bool(sc_int[34]))
        self.assertTrue(math.isclose(float(dur_int[34]), 24.0, abs_tol=1e-9))
        self.assertTrue(math.isclose(float(raw_int[34]), 2.0, abs_tol=1e-9))

        # 4. Action 5s merge + cross-stage/outage non-matching for W2.
        obs_act = one_in.require_observations().copy()
        p3b_all = np.flatnonzero((obs_act["stage"] == "P3B").to_numpy(dtype=bool))
        # Reset P3B valve to flat 2.0, then inject:
        # - Two pulses 3s apart (at 20 and 23) -> must merge into 1 action at 20.
        # - Pulse at 60 with pressure outage during 64..68 -> must be unmatched (no_response_pressure_5_7s).
        # - Pulse at -2 from end of P3B -> must be unmatched (cross_stage_before_response).
        obs_act.loc[p3b_all, "valve_pct"] = 2.0
        obs_act.loc[p3b_all, "valve_fresh"] = True
        obs_act.loc[p3b_all[20], "valve_pct"] = 6.0
        obs_act.loc[p3b_all[23], "valve_pct"] = 9.0
        obs_act.loc[p3b_all[60], "valve_pct"] = 6.0
        obs_act.loc[p3b_all[64:69], "pressure_bar"] = np.nan
        obs_act.loc[p3b_all[64:69], "pressure_valid"] = False
        obs_act.loc[p3b_all[-2], "valve_pct"] = 6.0

        ser_act = extract_hold_compensation_series(_clone_input_with_obs(one_in, obs_act), {})
        p3b_ser = np.flatnonzero(ser_act.stage == "P3B")
        act_b = detect_actions_and_match_responses(
            ser_act,
            p3b_ser,
            stage="P3B",
            action_delta_thr=1.0,
            w1_z=np.ones(p3b_ser.size, dtype=np.float64),
            w1_cost_z=np.ones(p3b_ser.size, dtype=np.float64),
            model_cfg={"action_merge_window_s": 5.0, "response_window_start_s": 5.0, "response_window_end_s": 7.0},
        )
        # Expect exactly 3 actions (merged 20+23 -> 20, outage -> 60, cross-stage -> -2).
        self.assertEqual(int(act_b["action_row_idx"].size), 3)
        self.assertTrue(bool(act_b["resp_matched"][0]))
        self.assertFalse(bool(act_b["resp_matched"][1]))
        self.assertIn("no_response_pressure_5_7s", str(act_b["resp_unmatched_reason"][1]))
        self.assertFalse(bool(act_b["resp_matched"][2]))
        self.assertIn("cross_stage_before_response", str(act_b["resp_unmatched_reason"][2]))

    def test_w0_audit_and_w1_w2_w3_behavior(self) -> None:
        w1_fit = self.model.fit(self.fx.fit_input, self.cfgs["W1_valve_peak"], seed=42)
        audit = self.model.audit_valve_channel(self.fx.eval_input, w1_fit)
        self.assertIsInstance(audit, ValveChannelAuditV3)
        self.assertTrue(audit.valve_present)
        self.assertTrue(audit.valve_active)
        self.assertEqual(audit.semantic_classification, "valve_signal_unverified")
        self.assertGreater(audit.n_actions_total, 0)
        self.assertTrue(math.isfinite(audit.median_valid_duration_s))
        self.assertEqual(list(audit.per_cycle_diagnostics.columns), list(W0_DIAG_COLUMNS_V3))
        self.assertEqual(len(audit.per_cycle_diagnostics), self.fx.eval_input.n_cycles)

        diag_df = audit.per_cycle_diagnostics.set_index("cycle_idx")
        spike_cid = self.fx.archetype_cycle_idx["high_score_valve_normal_control"][0]
        cluster_cids = self.fx.archetype_cycle_idx["four_tire_cluster"]
        norm_cid = self.fx.archetype_cycle_idx["normal_continuous"][0]

        # W0: single-point spike flagged True; sustained 4-tire cluster tires 1..3 flagged False.
        self.assertEqual(str(diag_df.loc[spike_cid, "peak_stage"]), "P3B")
        self.assertTrue(bool(diag_df.loc[spike_cid, "is_single_point"]))
        self.assertTrue(bool(diag_df.loc[spike_cid, "valve_fresh_at_peak"]))

        for cl_cid in cluster_cids[:3]:
            self.assertEqual(str(diag_df.loc[cl_cid, "peak_stage"]), "P3B")
            self.assertFalse(bool(diag_df.loc[cl_cid, "is_single_point"]))
            self.assertGreaterEqual(int(diag_df.loc[cl_cid, "n_actions"]), 3)
            self.assertGreater(float(diag_df.loc[cl_cid, "w1_cost_30s_score"]), float(diag_df.loc[spike_cid, "w1_cost_30s_score"]))
            self.assertGreater(float(diag_df.loc[cl_cid, "w2_recovery_score"]), float(diag_df.loc[spike_cid, "w2_recovery_score"]))
            self.assertGreater(float(diag_df.loc[cl_cid, "w3_joint_score"]), float(diag_df.loc[spike_cid, "w3_joint_score"]))
            self.assertGreater(float(diag_df.loc[cl_cid, "w3_joint_score"]), float(diag_df.loc[norm_cid, "w3_joint_score"]))

        # W0 threshold distance helper works cleanly.
        dist_df = summarize_w0_distance_to_threshold(audit, threshold=4.0, score_col="w1_peak_score")
        self.assertIn("distance_below_threshold", dist_df.columns)
        self.assertIn("excess_above_threshold", dist_df.columns)

        # W3 config variant using w3_w1_mode="cost_30s" works and produces valid scores.
        w3_cost_cfg = RouteConfigSpec(
            route="W_COMP",
            config_id="W3_joint_w1_w2",
            input_group="w3_joint_w1_w2",
            is_default_start=False,
            complexity_dim=2,
            requires_valve_p3b=True,
            uses_early_branch=True,
            params={"branch_kind": "w3_joint_w1_w2", "w3_w1_mode": "cost_30s"},
        )
        fit_w3c = self.model.fit(self.fx.fit_input, w3_cost_cfg, seed=42)
        self.assertTrue(fit_w3c.applicable)
        sc_w3c = self.model.score(self.fx.eval_input, fit_w3c)
        validate_per_time_scores_v3(sc_w3c, self.fx.eval_input, w3_cost_cfg)

    def test_zero_history_source_ensemble_transfer(self) -> None:
        src_inputs = [
            self.world.fixtures["SYN_SRC1"].fit_input,
            self.world.fixtures["SYN_SRC2"].fit_input,
        ]
        for cfg_id, cfg_spec in self.cfgs.items():
            src_fit = self.model.fit_from_sources(src_inputs, cfg_spec, seed=42)
            self.assertTrue(src_fit.applicable, msg=f"{cfg_id} source fit failed: {src_fit.reason}")
            assert isinstance(src_fit.state, FittedCompensationStateV3)
            self.assertEqual(src_fit.state.ref_mode, "source_ensemble")
            self.assertEqual(src_fit.state.n_sources_total, 2)
            self.assertEqual(src_fit.state.n_sources_active, 1)  # SYN_SRC1 active, SYN_SRC2 constant

            sc_z = self.model.score(self.world.target_z_input, src_fit)
            validate_per_time_scores_v3(sc_z, self.world.target_z_input, cfg_spec)
            self.assertTrue(bool(sc_z["scorable"].any()))
            self.assertTrue(
                verify_transfer_prefix_invariance(
                    self.model, cfg_spec, src_fit, self.world.target_z_input, cutoffs=(0, 10, 20, 30)
                )["passed"]
            )

        # Out-of-scale target valve must be masked causally as target_valve_scale_unsupported.
        w1_src_fit = self.model.fit_from_sources(src_inputs, self.cfgs["W1_valve_peak"], seed=42)
        one_z = self.world.target_z_input.subset(np.array([0], dtype=np.int64))
        obs_big = one_z.require_observations().copy()
        obs_big["valve_pct"] = obs_big["valve_pct"] * 500.0 + 250.0
        sc_big = self.model.score(_clone_input_with_obs(one_z, obs_big), w1_src_fit)
        validate_per_time_scores_v3(sc_big, one_z, self.cfgs["W1_valve_peak"])
        self.assertFalse(bool(sc_big["scorable"].any()))
        self.assertIn("target_valve_scale_unsupported", str(sc_big["reason"].iat[0]))

        # All constant sources -> not_applicable.
        fit_all_const = self.model.fit_from_sources(
            [self.fx_const.fit_input],
            self.cfgs["W1_valve_peak"],
            seed=42,
        )
        self.assertFalse(fit_all_const.applicable)

    def test_supplement_merge_controls_and_c_to_d_bridge(self) -> None:
        # Primary Route A replay on Scenario H.
        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        rt_cfg = rt.list_configs()[0]
        rt_fit = rt.fit(self.fx.fit_input, rt_cfg, seed=42)
        a_eval_scores_arr, _ = self._compute_cycle_max(rt, rt_fit, self.fx.eval_input)

        pol = BaselineG1FixedPolicyV3()
        spec = pol.list_specs()[0]

        t_hist = TargetHistorySeedV3(
            fit_scores=self.fx.a_rt_fit_scores,
            cal_scores=self.fx.a_rt_cal_scores,
            fit_days=self.fx.fit_input.cycles["day"].to_numpy(dtype=np.int64),
            cal_days=self.fx.cal_input.cycles["day"].to_numpy(dtype=np.int64),
            fit_resolution_floor=estimate_measurement_resolution(self.fx.a_rt_fit_scores),
        )
        res_a = run_transfer_replay_v3(
            self.fx.eval_input, rt, rt_cfg, pol, spec, target_history=t_hist, scenario="H", fit_result=rt_fit, seed=42
        )

        # Insufficient calibration rank (< 199) must set ready=False.
        w3_cfg = self.cfgs["W3_joint_w1_w2"]
        w3_fit = self.model.fit(self.fx.fit_input, w3_cfg, seed=42)
        small_cal = self.fx.cal_input.subset(np.arange(30, dtype=np.int64))
        small_cal_info = calibrate_supplement_threshold_v3(small_cal, self.model, w3_fit, alpha=0.005, min_cal_rank_n=199)
        self.assertFalse(small_cal_info["ready"])
        self.assertEqual(small_cal_info["status"], "insufficient_calibration")

        # Full calibration + A+W merge + fixed-threshold branch-off + joint-max ablation.
        bundle = evaluate_supplement_branch_bundle_v3(
            res_a.decisions,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            a_eval_scores_arr,
            self.fx.fit_input,
            self.fx.cal_input,
            self.fx.eval_input,
            self.model,
            w3_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        self.assertTrue(bundle["cal_info"]["ready"])
        merged_dec = bundle["merged"]
        off_dec = bundle["branch_off_control"]
        joint_dec = bundle["joint_max_ablation"]

        # Branch-off control preserves identical A alarms; merged never revokes any A alarm.
        self.assertTrue(np.array_equal(off_dec.alarm, res_a.decisions.alarm))
        self.assertTrue(bool(np.all(merged_dec.alarm[res_a.decisions.alarm])))

        # Merged A+W3 recovers the 4-tire cluster's first tire (missed by A alone).
        ev_cids = self.fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        first_cl_cid = self.fx.archetype_cycle_idx["four_tire_cluster"][0]
        first_cl_pos = int(np.flatnonzero(ev_cids == first_cl_cid)[0])
        self.assertFalse(bool(res_a.decisions.alarm[first_cl_pos]))
        self.assertTrue(bool(merged_dec.alarm[first_cl_pos]))
        self.assertTrue(bool(joint_dec.ready.all()))
        self.assertEqual(bundle["eval_counts"]["total_cycles"], self.fx.eval_input.n_cycles)

        # Joint-max ablation score frame must pass causal validation and match earliest trigger row.
        self.assertIn("joint_scores_df", bundle)
        j_df = bundle["joint_scores_df"]
        joint_cfg_spec = RouteConfigSpec(
            route=joint_dec.route,
            config_id=joint_dec.config_id,
            input_group="joint_max_ablation",
            is_default_start=False,
            complexity_dim=w3_cfg.complexity_dim + 1,
        )
        validate_per_time_scores_v3(j_df, self.fx.eval_input, joint_cfg_spec)
        j_meta = bundle["joint_max_meta"]
        w_eval_max, w_eval_sc = compute_whole_cycle_max_scores_v3(bundle["eval_scores_df"], self.fx.eval_input)
        expected_joint = np.fmax(
            (a_eval_scores_arr - float(j_meta["a_fit_center"])) / float(j_meta["a_fit_scale"]),
            np.where(w_eval_sc, (w_eval_max - float(j_meta["w_fit_center"])) / float(j_meta["w_fit_scale"]), np.nan),
        )
        np.testing.assert_allclose(joint_dec.max_score, expected_joint, rtol=1e-9, atol=1e-9, equal_nan=True)
        thr_j = float(j_meta["joint_threshold_z"])
        for pos_j in np.flatnonzero(joint_dec.alarm).tolist():
            cid_j = int(ev_cids[pos_j])
            hits = j_df[
                (j_df["cycle_idx"] == cid_j)
                & j_df["scorable"].to_numpy(dtype=bool)
                & (j_df["raw_score"].to_numpy(dtype=np.float64) > thr_j)
            ].sort_values(["evidence_time_s", "arrival_time_s", "obs_time_s", "branch"], kind="mergesort")
            self.assertGreater(len(hits), 0)
            earliest = hits.iloc[0]
            self.assertAlmostEqual(
                float(joint_dec.first_alarm_evidence_time_s[pos_j]), float(earliest["evidence_time_s"]), places=9
            )
            self.assertAlmostEqual(float(joint_dec.first_alarm_obs_time_s[pos_j]), float(earliest["obs_time_s"]), places=9)
            self.assertEqual(str(joint_dec.first_alarm_stage[pos_j]), str(earliest["stage"]))
            self.assertNotEqual(str(joint_dec.first_alarm_stage[pos_j]), "UNSCORABLE")
            if str(joint_dec.first_alarm_stage[pos_j]) == "P4A":
                self.assertTrue(math.isfinite(float(joint_dec.first_alarm_rel_t0_s[pos_j])))
                self.assertGreaterEqual(float(joint_dec.first_alarm_rel_t0_s[pos_j]), 0.0)
                self.assertGreater(float(joint_dec.first_alarm_evidence_time_s[pos_j]), float(joint_dec.start_sec[pos_j]))

        # C -> D sequence bridge compatibility across all 4 configs.
        for cfg_id, cfg_spec in self.cfgs.items():
            fit_c = self.model.fit(self.fx.fit_input, cfg_spec, seed=42)
            sc_c = self.model.score(self.fx.eval_input, fit_c)
            seq_df = extract_sequence_input_from_scores_v3(self.fx.eval_input, sc_c)
            self.assertEqual(list(seq_df.columns), list(SEQUENCE_INPUT_COLUMNS_V3))
            self.assertEqual(len(seq_df), self.fx.eval_input.n_cycles)
            self.assertTrue(bool(seq_df["hold_scorable"].any()), msg=f"{cfg_id} produced no hold_scorable rows for W4")

    def test_joint_max_ablation_causal_timestamps_and_lead_time(self) -> None:
        rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        rt_cfg = rt.list_configs()[0]
        rt_fit = rt.fit(self.fx.fit_input, rt_cfg, seed=42)
        rt_eval_df = rt.score(self.fx.eval_input, rt_fit)
        a_eval_scores_arr, _ = compute_whole_cycle_max_scores_v3(rt_eval_df, self.fx.eval_input)

        pol = BaselineG1FixedPolicyV3()
        spec = pol.list_specs()[0]
        t_hist = TargetHistorySeedV3(
            fit_scores=self.fx.a_rt_fit_scores,
            cal_scores=self.fx.a_rt_cal_scores,
            fit_days=self.fx.fit_input.cycles["day"].to_numpy(dtype=np.int64),
            cal_days=self.fx.cal_input.cycles["day"].to_numpy(dtype=np.int64),
            fit_resolution_floor=estimate_measurement_resolution(self.fx.a_rt_fit_scores),
        )
        res_a = run_transfer_replay_v3(
            self.fx.eval_input, rt, rt_cfg, pol, spec, target_history=t_hist, scenario="H", fit_result=rt_fit, seed=42
        )
        _, label_store = split_telemetry_and_labels_v3(self.fx.telemetry, self.fx.state_key, self.core_cfg)
        n_ev = self.fx.eval_input.n_cycles
        anchors = self.fx.eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)

        # 1. W inapplicable -> Route A drives all joint-max triggers with real P4A evidence timestamps (no start_sec backdate).
        w_inapp_fit = self.model.fit(self.fx_const.fit_input, self.cfgs["W1_valve_peak"], seed=42)
        self.assertFalse(w_inapp_fit.applicable)
        bun_a_only = evaluate_supplement_branch_bundle_v3(
            res_a.decisions,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            a_eval_scores_arr,
            self.fx.fit_input,
            self.fx.cal_input,
            self.fx.eval_input,
            self.model,
            w_inapp_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        j_a = bun_a_only["joint_max_ablation"]
        self.assertTrue(bool(j_a.alarm.any()))
        for pos_i in np.flatnonzero(j_a.alarm).tolist():
            self.assertEqual(str(j_a.first_alarm_stage[pos_i]), "P4A")
            self.assertTrue(str(j_a.first_alarm_branch[pos_i]).startswith("joint_max_a_"))
            self.assertTrue(math.isfinite(float(j_a.first_alarm_rel_t0_s[pos_i])))
            self.assertGreaterEqual(float(j_a.first_alarm_rel_t0_s[pos_i]), 0.0)
            self.assertGreater(float(j_a.first_alarm_evidence_time_s[pos_i]), float(j_a.start_sec[pos_i]))
            self.assertGreaterEqual(float(j_a.first_alarm_evidence_time_s[pos_i]), float(anchors[pos_i]) - 1e-9)

        implied_thr = float(bun_a_only["joint_max_meta"]["implied_a_threshold_deg_c"])
        ref_same_thr = aggregate_cycle_decisions_v3(
            rt_eval_df,
            self.fx.eval_input,
            route="A",
            config_id=rt_cfg.config_id,
            policy_id=spec.policy_id,
            scenario="H",
            thresholds_by_cycle=np.full(n_ev, implied_thr, dtype=np.float64),
            ready_by_cycle=np.ones(n_ev, dtype=bool),
            ref_modes_by_cycle=np.full(n_ev, "fixed_calibration", dtype=object),
            ref_versions_by_cycle=np.full(n_ev, "test_same_thr", dtype=object),
        )
        ev_same = evaluate_transfer_decisions_v3(
            j_a,
            label_store,
            self.fx.eval_input.cycles,
            self.transfer_cfg,
            ref_decisions=ref_same_thr,
            onboarding_start_day=None,
        )
        self.assertGreater(int(ev_same["summary"]["paired_first_hit_n"]), 0)
        self.assertEqual(float(ev_same["summary"]["median_earlier_vs_ref_s"]), 0.0)

        ev_vs_a = evaluate_transfer_decisions_v3(
            j_a,
            label_store,
            self.fx.eval_input.cycles,
            self.transfer_cfg,
            ref_decisions=res_a.decisions,
            onboarding_start_day=None,
        )
        self.assertGreater(int(ev_vs_a["summary"]["paired_first_hit_n"]), 0)
        self.assertLessEqual(abs(float(ev_vs_a["summary"]["median_earlier_vs_ref_s"])), 20.0)

        # 2. W fit & calibrated normally, but muted during eval hold stage -> A hits alone without fake hold-length lead.
        obs_quiet = self.fx.eval_input.require_observations().copy()
        hold_m = obs_quiet["stage"].isin(HOLD_STAGES_V3).to_numpy(dtype=bool)
        obs_quiet.loc[hold_m, "valve_pct"] = 0.0
        obs_quiet.loc[hold_m, "valve_fresh"] = False
        quiet_eval_in = _clone_input_with_obs(self.fx.eval_input, obs_quiet)
        w1_fit = self.model.fit(self.fx.fit_input, self.cfgs["W1_valve_peak"], seed=42)
        self.assertTrue(w1_fit.applicable)
        bun_quiet = evaluate_supplement_branch_bundle_v3(
            res_a.decisions,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            a_eval_scores_arr,
            self.fx.fit_input,
            self.fx.cal_input,
            quiet_eval_in,
            self.model,
            w1_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        self.assertTrue(bun_quiet["cal_info"]["ready"])
        j_q = bun_quiet["joint_max_ablation"]
        self.assertTrue(bool(j_q.alarm.any()))
        for pos_i in np.flatnonzero(j_q.alarm).tolist():
            self.assertEqual(str(j_q.first_alarm_stage[pos_i]), "P4A")
            self.assertTrue(math.isfinite(float(j_q.first_alarm_rel_t0_s[pos_i])))
            self.assertGreater(float(j_q.first_alarm_evidence_time_s[pos_i]), float(j_q.start_sec[pos_i]))
            self.assertGreaterEqual(float(j_q.first_alarm_evidence_time_s[pos_i]), float(anchors[pos_i]) - 1e-9)

        implied_thr_q = float(bun_quiet["joint_max_meta"]["implied_a_threshold_deg_c"])
        ref_same_q = aggregate_cycle_decisions_v3(
            rt_eval_df,
            self.fx.eval_input,
            route="A",
            config_id=rt_cfg.config_id,
            policy_id=spec.policy_id,
            scenario="H",
            thresholds_by_cycle=np.full(n_ev, implied_thr_q, dtype=np.float64),
            ready_by_cycle=np.ones(n_ev, dtype=bool),
            ref_modes_by_cycle=np.full(n_ev, "fixed_calibration", dtype=object),
            ref_versions_by_cycle=np.full(n_ev, "test_same_thr", dtype=object),
        )
        ev_quiet_same = evaluate_transfer_decisions_v3(
            j_q,
            label_store,
            quiet_eval_in.cycles,
            self.transfer_cfg,
            ref_decisions=ref_same_q,
            onboarding_start_day=None,
        )
        self.assertGreater(int(ev_quiet_same["summary"]["paired_first_hit_n"]), 0)
        self.assertEqual(float(ev_quiet_same["summary"]["median_earlier_vs_ref_s"]), 0.0)
        ev_quiet_vs_a = evaluate_transfer_decisions_v3(
            j_q,
            label_store,
            quiet_eval_in.cycles,
            self.transfer_cfg,
            ref_decisions=res_a.decisions,
            onboarding_start_day=None,
        )
        both_q = res_a.decisions.alarm & j_q.alarm
        self.assertTrue(bool(both_q.any()))
        spurious_hold_lead = float(
            np.median(res_a.decisions.first_alarm_evidence_time_s[both_q] - res_a.decisions.start_sec[both_q])
        )
        self.assertGreater(spurious_hold_lead, 0.0)
        self.assertLessEqual(abs(float(ev_quiet_vs_a["summary"]["median_earlier_vs_ref_s"])), 20.0)
        if spurious_hold_lead > 20.0:
            self.assertLess(float(ev_quiet_vs_a["summary"]["median_earlier_vs_ref_s"]), spurious_hold_lead)

        # 3. Active W1-W3 branches preserve causal branch-specific timestamps & W response <= evidence_time_s.
        ev_cids = self.fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        for cfg_id, cfg_spec in self.cfgs.items():
            w_fit = self.model.fit(self.fx.fit_input, cfg_spec, seed=42)
            bun = evaluate_supplement_branch_bundle_v3(
                res_a.decisions,
                self.fx.a_rt_fit_scores,
                self.fx.a_rt_cal_scores,
                a_eval_scores_arr,
                self.fx.fit_input,
                self.fx.cal_input,
                self.fx.eval_input,
                self.model,
                w_fit,
                alpha=0.005,
                min_cal_rank_n=199,
            )
            j_dec = bun["joint_max_ablation"]
            j_rows = bun["joint_scores_df"]
            j_cfg = RouteConfigSpec(
                route=j_dec.route,
                config_id=j_dec.config_id,
                input_group="joint_max_ablation",
                is_default_start=False,
                complexity_dim=cfg_spec.complexity_dim + 1,
            )
            validate_per_time_scores_v3(j_rows, self.fx.eval_input, j_cfg)
            thr_b = float(bun["joint_max_meta"]["joint_threshold_z"])
            for pos_i in np.flatnonzero(j_dec.alarm).tolist():
                br = str(j_dec.first_alarm_branch[pos_i])
                st = str(j_dec.first_alarm_stage[pos_i])
                if br.startswith("joint_max_a_"):
                    self.assertEqual(st, "P4A", msg=f"{cfg_id} P4A mismatch")
                    self.assertTrue(math.isfinite(float(j_dec.first_alarm_rel_t0_s[pos_i])))
                    self.assertGreater(float(j_dec.first_alarm_evidence_time_s[pos_i]), float(j_dec.start_sec[pos_i]))
                elif br.startswith("joint_max_w_"):
                    self.assertIn(st, set(HOLD_STAGES_V3), msg=f"{cfg_id} hold stage mismatch")
                    cid_i = int(ev_cids[pos_i])
                    match_r = j_rows[
                        (j_rows["cycle_idx"] == cid_i)
                        & (j_rows["branch"] == br)
                        & (j_rows["raw_score"].to_numpy(dtype=np.float64) > thr_b)
                    ].sort_values(["evidence_time_s", "arrival_time_s", "obs_time_s"], kind="mergesort")
                    self.assertGreater(len(match_r), 0)
                    act_t = float(match_r.iloc[0]["action_time_s"])
                    if math.isfinite(act_t):
                        self.assertGreaterEqual(float(j_dec.first_alarm_evidence_time_s[pos_i]) + 1e-9, act_t)

        # 4. Edge cases: fit_input=None, custom mismatched primary_a_eval_scores fallback, and empty eval_input.
        bun_no_fit = evaluate_supplement_branch_bundle_v3(
            res_a.decisions,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            a_eval_scores_arr,
            None,
            self.fx.cal_input,
            self.fx.eval_input,
            self.model,
            w1_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        self.assertTrue(bool(bun_no_fit["joint_max_ablation"].ready.all()))

        custom_a_scores = np.where(np.isfinite(a_eval_scores_arr), a_eval_scores_arr + 0.01, np.nan)
        bun_fb = evaluate_supplement_branch_bundle_v3(
            res_a.decisions,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            custom_a_scores,
            self.fx.fit_input,
            self.fx.cal_input,
            self.fx.eval_input,
            self.model,
            w_inapp_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        j_fb = bun_fb["joint_max_ablation"]
        m_a_fb = float(bun_fb["joint_max_meta"]["a_fit_center"])
        s_a_fb = float(bun_fb["joint_max_meta"]["a_fit_scale"])
        np.testing.assert_allclose(j_fb.max_score, (custom_a_scores - m_a_fb) / s_a_fb, rtol=1e-9, atol=1e-9, equal_nan=True)
        for pos_i in np.flatnonzero(j_fb.alarm).tolist():
            self.assertEqual(str(j_fb.first_alarm_stage[pos_i]), "P4A")
            self.assertGreater(float(j_fb.first_alarm_evidence_time_s[pos_i]), float(j_fb.start_sec[pos_i]))

        empty_eval = self.fx.eval_input.subset(np.zeros(n_ev, dtype=bool))
        empty_rt_df = rt.score(empty_eval, rt_fit)
        empty_a_dec = aggregate_cycle_decisions_v3(
            empty_rt_df,
            empty_eval,
            route="A",
            config_id=rt_cfg.config_id,
            policy_id=spec.policy_id,
            scenario="H",
            thresholds_by_cycle=np.empty(0, dtype=np.float64),
            ready_by_cycle=np.empty(0, dtype=bool),
            ref_modes_by_cycle=np.empty(0, dtype=object),
            ref_versions_by_cycle=np.empty(0, dtype=object),
        )
        bun_empty = evaluate_supplement_branch_bundle_v3(
            empty_a_dec,
            self.fx.a_rt_fit_scores,
            self.fx.a_rt_cal_scores,
            np.empty(0, dtype=np.float64),
            self.fx.fit_input,
            self.fx.cal_input,
            empty_eval,
            self.model,
            w1_fit,
            alpha=0.005,
            min_cal_rank_n=199,
        )
        self.assertTrue(bun_empty["joint_scores_df"].empty)
        self.assertEqual(len(bun_empty["joint_max_ablation"].cycle_idx), 0)

    @staticmethod
    def _compute_cycle_max(
        rt: RealTimeRouteAModelV3,
        rt_fit: object,
        inp: TransferInputV3,
    ) -> tuple[np.ndarray, np.ndarray]:
        df = rt.score(inp, rt_fit)  # type: ignore[arg-type]
        return compute_whole_cycle_max_scores_v3(df, inp)


if __name__ == "__main__":
    unittest.main()
