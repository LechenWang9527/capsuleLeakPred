"""Unit, causality, applicability, and E2/E3 verification tests for residual_v2."""

from __future__ import annotations

import logging
import math
import sys
import time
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
    ReplayInputV2,
    build_replay_input_v2,
    load_replay_v2_config,
    make_replay_v2_fixture,
    run_online_replay_v2,
    validate_per_time_scores_v2,
    verify_future_label_mutation_invariance,
    verify_raw_telemetry_corruption_invariance,
    verify_scorer_prefix_invariance,
)
from capsule_leak_pred.features.joint_inputs import (
    MachineTelemetry,
    RouteConfigSpec,
    extract_joint_bundle,
    fit_joint_reference,
    load_joint_config,
)
from capsule_leak_pred.features.residual_v2 import (
    STAGE_TO_CODE,
    compute_cross_cycle_cusum,
    compute_onesided_cusum,
    extract_causal_residual_inputs,
    fit_stage_residual_model,
    score_stage_residuals,
)
from capsule_leak_pred.features.stage_selection import _detect_value_change_fresh
from capsule_leak_pred.models.residual_v2 import (
    DEFAULT_CONFIG_PATH,
    FittedResidualModelState,
    ResidualModelV2,
    make_model,
)


def _make_clean_synthetic_telemetry(
    cfg: dict,
    *,
    machine: str = "CU109",
    n_fit: int = 35,
    n_cal: int = 205,
    n_eval: int = 12,
    valve_active: bool = True,
    seed: int = 77,
) -> tuple[MachineTelemetry, np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic synthetic telemetry with normal and specialized E2/E3 eval cycles."""
    if n_eval < 10:
        raise ValueError(f"n_eval must be >= 10 for specialized eval roles, got {n_eval}")
    rng = np.random.default_rng(seed)
    n_total = n_fit + n_cal + n_eval
    days = np.concatenate(
        [
            np.linspace(0, 2, n_fit, dtype=np.int64),
            np.linspace(3, 5, n_cal, dtype=np.int64),
            np.linspace(6, 8, n_eval, dtype=np.int64),
        ]
    )

    starts_list: list[int] = []
    cur = 600
    for c in range(n_total):
        if c == n_fit + n_cal + 9:
            cur += 2400  # restart gap
        starts_list.append(cur)
        cur += 920
    total_len = cur + 200

    pressure = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, 35.0, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)
    y = np.zeros(n_total, dtype=np.int64)

    eval_base = n_fit + n_cal
    # Eval special roles:
    # +0: normal
    # +1: warming leak in P4A (+5.5 C)
    # +2: cooling anomaly in P4A (-6.0 C)
    # +3: P3B hold pressure drop (-1.8 bar)
    # +4: P3B active valve excess (+6.5 %)
    # +5: pure timing-shift in P4A (faster depressurization, T matches P(phi) normally!)
    # +6: decoupled T-P leak in P4A (T rises +5.0 C while P drops slowly)
    # +7: small sustained drift (+1.0 C ramp in P4A) for CUSUM vs peak test
    # +8: single-point spike (+6.0 C at tau=6)
    y[eval_base + 1] = 1
    y[eval_base + 3] = 1
    y[eval_base + 4] = 1
    y[eval_base + 6] = 1
    y[eval_base + 7] = 1
    y[eval_base + 8] = 1

    for c, s in enumerate(starts_list):
        p_high = 16.0 + rng.normal(0.0, 0.1)
        p_mid = 11.0 + rng.normal(0.0, 0.08)
        t_base = 35.0 + rng.normal(0.0, 0.2)

        pressure[s : s + 30] = np.linspace(0.5, p_high, 30)
        pressure[s + 30 : s + 320] = p_high + rng.normal(0.0, 0.03, 290)
        pressure[s + 320 : s + 360] = np.linspace(p_high, p_mid, 40)
        pressure[s + 360 : s + 600] = p_mid + rng.normal(0.0, 0.03, 240)
        mark = s + 600
        # Normal exhaust pressure & cooling relationship: T(phi) rises slightly with phi (0 -> +0.8 C).
        p_exh = np.linspace(5.2, 0.12, 18) + rng.normal(0.0, 0.02, 18)
        pressure[mark : mark + 18] = p_exh
        pressure[mark + 18 : mark + 40] = 0.12 + rng.normal(0.0, 0.015, 22)
        pressure[mark + 24 : mark + 28] = 0.85

        if valve_active:
            valve[s + 360 : mark] = 2.0 + 0.15 * (p_mid - pressure[s + 360 : mark]) + rng.normal(0.0, 0.15, 240)
            valve[mark + 24 : mark + 29] = 11.5

        temp[s - 30 : s + 30] = t_base + rng.normal(0.0, 0.05, 60)
        temp[s + 30 : s + 115] = t_base + np.linspace(3.0, 0.0, 85) + rng.normal(0.0, 0.05, 85)
        temp[s + 115 : mark] = t_base + rng.normal(0.0, 0.05, mark - (s + 115))

        phi = np.clip((p_mid - pressure[mark : mark + 35]) / max(1.0, p_mid), 0.0, 1.0)
        temp[mark : mark + 35] = t_base + 1.5 * phi + rng.normal(0.0, 0.05, 35)

        if c == eval_base + 1:
            temp[mark + 6 : mark + 22] += 5.5
        elif c == eval_base + 2:
            temp[mark + 6 : mark + 22] -= 6.0
        elif c == eval_base + 3:
            pressure[s + 450 : s + 470] -= np.linspace(0.2, 1.8, 20)
        elif c == eval_base + 4 and valve_active:
            valve[s + 460 : s + 485] += 6.5
        elif c == eval_base + 5:
            # Pure timing shift: exhaust drops twice as fast (over 9s instead of 18s),
            # while temperature still follows exact normal T(phi) = t_base + 1.5 * phi!
            fast_p = np.linspace(5.2, 0.12, 9)
            pressure[mark : mark + 9] = fast_p
            pressure[mark + 9 : mark + 24] = 0.12 + rng.normal(0.0, 0.015, 15)
            phi_fast = np.clip((p_mid - pressure[mark : mark + 24]) / max(1.0, p_mid), 0.0, 1.0)
            temp[mark : mark + 24] = t_base + 1.5 * phi_fast + rng.normal(0.0, 0.03, 24)
        elif c == eval_base + 6:
            temp[mark + 4 : mark + 20] += 5.0
        elif c == eval_base + 7:
            temp[mark + 3 : mark + 20] += np.linspace(0.3, 1.2, 17)
        elif c == eval_base + 8:
            temp[mark + 6] += 6.0

    starts = np.asarray(starts_list, dtype=np.int64)
    dates = np.array([f"2026-11-{int(d) + 1:02d}" for d in days], dtype=object)
    eps = float(cfg["stages"]["value_change_eps"])
    fresh = _detect_value_change_fresh(temp, eps)

    tel = MachineTelemetry(
        machine=machine,
        starts=starts,
        cycle_idx=np.arange(n_total, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh,
        valve=valve,
        valve_source="synthetic_active" if valve_active else "synthetic_zero",
        temp_source_type="held_1hz_export",
        epoch_sec=0.0,
    )
    fit_mask = np.zeros(n_total, dtype=bool)
    fit_mask[:n_fit] = True
    cal_mask = np.zeros(n_total, dtype=bool)
    cal_mask[n_fit : n_fit + n_cal] = True
    eval_mask = np.zeros(n_total, dtype=bool)
    eval_mask[n_fit + n_cal :] = True
    return tel, fit_mask, cal_mask, eval_mask


class TestResidualV2(unittest.TestCase):
    """Comprehensive tests for E2/E3 residual_v2 features, model, and causality."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fx_cu109 = make_replay_v2_fixture(machine="CU109", seed=42)
        cls.fx_cu308 = make_replay_v2_fixture(machine="CU308", sparse_temp=True, seed=43)
        cls.fx_novalve = make_replay_v2_fixture(machine="CU119", valve_active=False, seed=44)
        cls.model = make_model()

    def test_protocol_and_yaml_defaults(self) -> None:
        self.assertIsInstance(self.model, ResidualModelV2)
        self.assertIsInstance(self.model, CausalScorerModel)
        self.assertTrue(DEFAULT_CONFIG_PATH.exists())
        configs = self.model.list_configs()
        self.assertLessEqual(len(configs), 12)
        self.assertEqual(sum(1 for c in configs if c.is_default_start), 1)

        cfg_ids = {c.config_id for c in configs}
        for expected in (
            "R_temp_up_peak",
            "R_temp_up_cusum",
            "R_temp_up_joint",
            "R_temp_down_joint",
            "R_temp_up_median_ctrl",
            "R_press_drop_peak",
            "R_press_drop_cusum",
            "R_press_drop_joint",
            "R_valve_excess_joint",
            "R_tp_pprog_peak",
            "R_tp_pprog_joint",
            "R_tp_time_ctrl",
        ):
            self.assertIn(expected, cfg_ids)

        replay_cfg, _ = load_replay_v2_config(ROOT / "configs" / "replay_v2.yaml")
        res_defs = replay_cfg["e2_e3_residual_defaults"]
        m_cfg = load_joint_config(DEFAULT_CONFIG_PATH)["model"]
        self.assertAlmostEqual(float(m_cfg["cusum_tolerance_k"]), float(res_defs["cusum_tolerance_k"]))
        self.assertAlmostEqual(float(m_cfg["max_valid_gap_s"]), float(res_defs["max_valid_gap_s"]))
        self.assertAlmostEqual(float(m_cfg["ridge_alpha"]), float(res_defs["ridge_alpha"]))
        self.assertAlmostEqual(float(m_cfg["scale_floor"]), float(res_defs["scale_floor"]))

        # Verify no sklearn or scipy dependency in residual_v2 modules.
        self.assertNotIn("sklearn", sys.modules)
        self.assertNotIn("scipy", sys.modules)

    def test_all_configs_schema_and_empty_input(self) -> None:
        for fx in (self.fx_cu109, self.fx_cu308):
            for cfg_spec in self.model.list_configs():
                fit_res = self.model.fit(fx.fit_input, cfg_spec, seed=42)
                scores_df = self.model.score(fx.eval_input, fit_res)
                validate_per_time_scores_v2(scores_df, fx.eval_input, cfg_spec)
                for col in PER_TIME_SCORE_COLUMNS_V2 + OPTIONAL_SCORE_COLUMNS_V2:
                    self.assertIn(col, scores_df.columns)

                empty_in = fx.eval_input.subset(np.zeros(fx.eval_input.n_cycles, dtype=bool))
                empty_df = self.model.score(empty_in, fit_res)
                validate_per_time_scores_v2(empty_df, empty_in, cfg_spec)
                self.assertTrue(empty_df.empty)

    def test_missing_or_constant_valve_not_applicable(self) -> None:
        valve_cfg = next(c for c in self.model.list_configs() if c.config_id == "R_valve_excess_joint")
        fit_res = self.model.fit(self.fx_novalve.fit_input, valve_cfg, seed=42)
        self.assertFalse(fit_res.applicable)
        self.assertEqual(fit_res.status, "not_applicable")
        self.assertIn("valve_inactive_or_constant", fit_res.reason)

        sc_df = self.model.score(self.fx_novalve.eval_input, fit_res)
        validate_per_time_scores_v2(sc_df, self.fx_novalve.eval_input, valve_cfg)
        self.assertFalse(bool(sc_df["scorable"].any()))
        self.assertFalse(bool(sc_df["is_applicable"].any()))
        self.assertTrue(np.all(np.isnan(sc_df["raw_score"].to_numpy(dtype=np.float64))))

    def test_no_target_self_input_and_held_value_isolation(self) -> None:
        # 1. Target self-input check: mutating target temp_c[i], pressure_bar[i], valve_pct[i]
        #    must NOT change predicted[i].
        ev_in = self.fx_cu109.eval_input.subset(np.array([0], dtype=np.int64))
        obs_orig = ev_in.require_observations().copy()

        for cfg_id, mut_col, target_stage in (
            ("R_temp_up_peak", "temp_c", "P4A"),
            ("R_press_drop_peak", "pressure_bar", "P3B"),
            ("R_valve_excess_joint", "valve_pct", "P3B"),
            ("R_tp_pprog_peak", "temp_c", "P4A"),
        ):
            cfg_spec = next(c for c in self.model.list_configs() if c.config_id == cfg_id)
            fit_res = self.model.fit(self.fx_cu109.fit_input, cfg_spec, seed=42)
            self.assertTrue(fit_res.applicable)
            state = fit_res.state
            assert isinstance(state, FittedResidualModelState)
            fam = state.families[0]
            st_params = state.stage_models[(fam, target_stage)]

            ser0 = extract_causal_residual_inputs(ev_in)
            res0 = score_stage_residuals(ser0, st_params, self.model._effective_model_cfg(cfg_spec))
            sc_ix = np.flatnonzero(res0.scorable_mask)
            self.assertGreater(sc_ix.size, 2)
            pick_pos = int(sc_ix[-1])
            pick_obs_t = float(ser0.obs_time_s[pick_pos])

            obs_mut = obs_orig.copy()
            hit_row = obs_mut["obs_time_s"].to_numpy(dtype=np.float64) == pick_obs_t
            obs_mut.loc[hit_row, mut_col] = obs_mut.loc[hit_row, mut_col] + 7.5
            mut_in = ReplayInputV2(
                machine=ev_in.machine,
                split_role=ev_in.split_role,
                fold_id=ev_in.fold_id,
                bundle=ev_in.bundle,
                observations=obs_mut,
            )
            ser1 = extract_causal_residual_inputs(mut_in)
            res1 = score_stage_residuals(ser1, st_params, self.model._effective_model_cfg(cfg_spec))
            self.assertTrue(
                math.isclose(float(res0.predicted[pick_pos]), float(res1.predicted[pick_pos]), abs_tol=1e-12),
                f"{cfg_id}: target {mut_col} leaked into its own prediction",
            )

        # 2. Held-value isolation: held temp (valid=True, fresh=False) must NOT update CUSUM or score.
        obs_held = obs_orig.copy()
        p4a_mask = (obs_held["stage"] == "P4A") & (obs_held["rel_t0_s"] >= 2.0) & (obs_held["rel_t0_s"] <= 15.0)
        p4a_idx = np.flatnonzero(p4a_mask.to_numpy(dtype=bool))
        base_t = float(obs_held.loc[p4a_idx[0], "temp_c"]) + 5.0
        obs_held.loc[p4a_idx, "temp_c"] = base_t
        obs_held.loc[p4a_idx, "temp_valid"] = True
        obs_held.loc[p4a_idx, "temp_fresh"] = False
        obs_held.loc[p4a_idx[0], "temp_fresh"] = True  # only tau=2 is fresh!

        held_in = ReplayInputV2(
            machine=ev_in.machine,
            split_role=ev_in.split_role,
            fold_id=ev_in.fold_id,
            bundle=ev_in.bundle,
            observations=obs_held,
        )
        cusum_cfg = next(c for c in self.model.list_configs() if c.config_id == "R_temp_up_cusum")
        fit_c = self.model.fit(self.fx_cu109.fit_input, cusum_cfg, seed=42)
        sc_held = self.model.score(held_in, fit_c)
        p4a_sc = sc_held[(sc_held["stage"] == "P4A") & sc_held["scorable"].to_numpy(dtype=bool)]
        scored_rels = set(np.round(p4a_sc["rel_t0_s"].to_numpy(dtype=np.float64), 3).tolist())
        self.assertIn(2.0, scored_rels)
        for held_tau in range(3, 16):
            self.assertNotIn(float(held_tau), scored_rels)

    def test_pressure_requires_two_points_and_no_setpoint_substitution(self) -> None:
        press_cfg = next(c for c in self.model.list_configs() if c.config_id == "R_press_drop_peak")
        fit_p = self.model.fit(self.fx_cu109.fit_input, press_cfg, seed=42)
        self.assertTrue(fit_p.applicable)

        ev_in = self.fx_cu109.eval_input.subset(np.array([0], dtype=np.int64))
        obs_1pt = ev_in.require_observations().copy()
        # Keep only ONE valid pressure point in P3B and NaN pressure elsewhere in P2A/P2B/P3B.
        hold_m = obs_1pt["stage"].isin(["P2A", "P2B", "P3B"]).to_numpy(dtype=bool)
        p3b_ix = np.flatnonzero((obs_1pt["stage"] == "P3B").to_numpy(dtype=bool))
        obs_1pt.loc[hold_m, "pressure_bar"] = np.nan
        obs_1pt.loc[hold_m, "pressure_valid"] = False
        obs_1pt.loc[hold_m, "pressure_fresh"] = False
        obs_1pt.loc[p3b_ix[0], "pressure_bar"] = 11.0
        obs_1pt.loc[p3b_ix[0], "pressure_valid"] = True
        obs_1pt.loc[p3b_ix[0], "pressure_fresh"] = True

        one_pt_in = ReplayInputV2(
            machine=ev_in.machine,
            split_role=ev_in.split_role,
            fold_id=ev_in.fold_id,
            bundle=ev_in.bundle,
            observations=obs_1pt,
        )
        sc_1pt = self.model.score(one_pt_in, fit_p)
        validate_per_time_scores_v2(sc_1pt, one_pt_in, press_cfg)
        self.assertFalse(bool(sc_1pt["scorable"].any()))

        # Ensure P4A/B_P4B active exhaust never triggers pressure-hold scoring.
        sc_full = self.model.score(ev_in, fit_p)
        scored_stages = set(sc_full.loc[sc_full["scorable"].to_numpy(dtype=bool), "stage"].astype(str))
        self.assertNotIn("P3A", scored_stages)
        self.assertNotIn("P4A", scored_stages)
        self.assertNotIn("B_P4B", scored_stages)

    def test_cusum_formula_stage_and_gap_resets(self) -> None:
        z = np.array([1.2, 1.2, 1.2, 1.2, 1.2, 1.5, 2.0], dtype=np.float64)
        obs_t = np.array([0.0, 1.0, 2.0, 3.0, 20.0, 21.0, 22.0], dtype=np.float64)
        cpos = np.zeros(7, dtype=np.int64)
        st = np.array(
            [
                STAGE_TO_CODE["P2B"],
                STAGE_TO_CODE["P2B"],
                STAGE_TO_CODE["P3B"],  # stage switch resets!
                STAGE_TO_CODE["P3B"],
                STAGE_TO_CODE["P3B"],  # gap 20 - 3 = 17 > 15 resets!
                STAGE_TO_CODE["P3B"],
                STAGE_TO_CODE["P3B"],
            ],
            dtype=np.int64,
        )
        valid = np.ones(7, dtype=bool)
        s_out = compute_onesided_cusum(z, obs_t, cpos, st, valid, tolerance_k=0.5, max_valid_gap_s=15.0)
        expected = np.array([0.7, 1.4, 0.7, 1.4, 0.7, 1.7, 3.2], dtype=np.float64)
        np.testing.assert_allclose(s_out, expected, atol=1e-12)

    def test_cross_cycle_cusum_continuity_and_breaks(self) -> None:
        cyc_df = pd.DataFrame(
            {
                "machine": ["CU109"] * 7,
                "cycle_idx": [0, 1, 2, 3, 4, 5, 7],  # gap between 5 and 7
                "start_sec": [0.0, 900.0, 1800.0, 2700.0, 5000.0, 5900.0, 7700.0],
                "p0_restart_flag": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                "capsule_id": ["CAP1", "CAP1", "CAP1", "CAP2", "CAP2", "CAP2", "CAP2"],
                "recipe_id": ["R1", "R1", "R1", "R1", "R1", "R1", "R1"],
            }
        )
        z_sum = np.array([1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2], dtype=np.float64)
        ctrl = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        out = compute_cross_cycle_cusum(
            cyc_df,
            z_sum,
            tolerance_k=0.5,
            long_stop_gap_s=1800.0,
            allow_unconfirmed_machine_segments=False,
            control_temp_rise_z=ctrl,
        )
        expected = np.array([0.7, 1.4, 2.1, 0.7, 0.7, 1.4, 0.7], dtype=np.float64)
        np.testing.assert_allclose(out["cross_cusum"].to_numpy(dtype=np.float64), expected, atol=1e-12)
        np.testing.assert_allclose(out["cross_temp_rise_cusum"].to_numpy(dtype=np.float64), np.zeros(7), atol=1e-12)

        # Without capsule_id: strict mode disconnects; exploratory mode allows continuous segments.
        cyc_noid = cyc_df.drop(columns=["capsule_id", "recipe_id"])
        out_strict = compute_cross_cycle_cusum(cyc_noid, z_sum, allow_unconfirmed_machine_segments=False)
        self.assertTrue(np.all(np.isnan(out_strict["cross_cusum"].to_numpy(dtype=np.float64))))
        out_exp = compute_cross_cycle_cusum(cyc_noid, z_sum, allow_unconfirmed_machine_segments=True)
        np.testing.assert_allclose(
            out_exp["cross_cusum"].to_numpy(dtype=np.float64),
            np.array([0.7, 1.4, 2.1, 2.8, 0.7, 1.4, 0.7]),
            atol=1e-12,
        )

    def test_e2_e3_physical_behaviors_and_directions(self) -> None:
        core_cfg = load_joint_config(ROOT / "configs" / "joint_core.yaml")
        tel, fit_m, cal_m, eval_m = _make_clean_synthetic_telemetry(core_cfg)
        fit_ref = fit_joint_reference(tel, fit_m, core_cfg)
        full_in = build_replay_input_v2(tel, fit_ref, core_cfg, split_role="full", include_observations=True)
        fit_in = full_in.subset(fit_m, split_role="fit", fold_id=0)
        eval_in = full_in.subset(eval_m, split_role="eval", fold_id=0)

        def _cycle_max_map(cfg_id: str) -> dict[int, float]:
            spec = next(c for c in self.model.list_configs() if c.config_id == cfg_id)
            fr = self.model.fit(fit_in, spec, seed=42)
            self.assertTrue(fr.applicable)
            sc = self.model.score(eval_in, fr)
            validate_per_time_scores_v2(sc, eval_in, spec)
            ok = sc[sc["scorable"].to_numpy(dtype=bool)]
            grp = ok.groupby("cycle_idx")["raw_score"].max()
            return {int(k): float(v) for k, v in grp.items()}

        ev_cids = eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        c_norm, c_warm, c_cool, c_pdrop, c_valve, c_shift, c_tp_leak, c_drift, c_spike = [
            int(ev_cids[i]) for i in range(9)
        ]

        # Direction separation: warming vs cooling
        m_up = _cycle_max_map("R_temp_up_joint")
        m_down = _cycle_max_map("R_temp_down_joint")
        self.assertGreater(m_up[c_warm], m_up[c_norm] * 3.0)
        self.assertLess(m_up[c_cool], m_up[c_warm] * 0.25)
        self.assertGreater(m_down[c_cool], m_down[c_norm] * 3.0)
        self.assertLess(m_down[c_warm], m_down[c_cool] * 0.25)

        # Pressure hold loss and active valve excess
        m_press = _cycle_max_map("R_press_drop_joint")
        self.assertGreater(m_press[c_pdrop], m_press[c_norm] * 3.0)
        m_valve = _cycle_max_map("R_valve_excess_joint")
        self.assertGreater(m_valve[c_valve], m_valve[c_norm] * 3.0)

        # Pure timing-shift vs decoupled T-P leak: tp_pprog stays calm on timing shift, spikes on decoupled leak!
        m_tp_p = _cycle_max_map("R_tp_pprog_joint")
        m_tp_t = _cycle_max_map("R_tp_time_ctrl")
        self.assertGreater(m_tp_p[c_tp_leak], m_tp_p[c_shift] * 2.5)
        self.assertGreater(m_tp_t[c_shift], m_tp_p[c_shift])

        # Sustained small drift triggers CUSUM strongly; single spike triggers peak immediately
        m_cusum = _cycle_max_map("R_temp_up_cusum")
        m_peak = _cycle_max_map("R_temp_up_peak")
        self.assertGreater(m_cusum[c_drift], m_cusum[c_norm] * 2.0)
        self.assertGreater(m_peak[c_spike], m_peak[c_norm] * 3.0)

        # Cross-cycle method smoke check
        tp_spec = next(c for c in self.model.list_configs() if c.config_id == "R_tp_pprog_peak")
        tp_fit = self.model.fit(fit_in, tp_spec, seed=42)
        cross_df = self.model.score_cross_cycle(eval_in, tp_fit, allow_unconfirmed_machine_segments=True)
        self.assertEqual(len(cross_df), eval_in.n_cycles)

    def test_causality_arrival_truncation_prefix_and_corruption(self) -> None:
        # 1. Arrival-time truncation invariance across ALL cycles (including late_arrival_sample!)
        late_cid = self.fx_cu109.archetype_cycle_idx["late_arrival_sample"][0]
        anch_row = self.fx_cu109.eval_input.cycles.loc[
            self.fx_cu109.eval_input.cycles["cycle_idx"] == late_cid
        ].iloc[0]
        t0_late = float(anch_row["anchor_sec"])

        for cfg_id in ("R_temp_up_joint", "R_press_drop_joint", "R_valve_excess_joint", "R_tp_pprog_joint"):
            spec = next(c for c in self.model.list_configs() if c.config_id == cfg_id)
            fit_res = self.model.fit(self.fx_cu109.fit_input, spec, seed=42)
            full_sc = self.model.score(self.fx_cu109.eval_input, fit_res)
            for cut_off in (10.0, 15.0, 20.0):
                cut_abs = t0_late + cut_off
                trunc_arr_in = self.fx_cu109.eval_input.truncate_at_arrival_time(cut_abs)
                trunc_arr_sc = self.model.score(trunc_arr_in, fit_res)
                validate_per_time_scores_v2(trunc_arr_sc, trunc_arr_in, spec)

                f_ok = full_sc[full_sc["scorable"].to_numpy(dtype=bool) & (full_sc["arrival_time_s"] <= cut_abs + 1e-9)]
                t_ok = trunc_arr_sc[trunc_arr_sc["scorable"].to_numpy(dtype=bool)]
                f_map = {
                    (int(r.cycle_idx), str(r.branch), round(float(r.obs_time_s), 6), round(float(r.arrival_time_s), 6)): float(r.raw_score)
                    for r in f_ok[["cycle_idx", "branch", "obs_time_s", "arrival_time_s", "raw_score"]].itertuples(index=False)
                }
                t_map = {
                    (int(r.cycle_idx), str(r.branch), round(float(r.obs_time_s), 6), round(float(r.arrival_time_s), 6)): float(r.raw_score)
                    for r in t_ok[["cycle_idx", "branch", "obs_time_s", "arrival_time_s", "raw_score"]].itertuples(index=False)
                }
                self.assertEqual(set(f_map.keys()), set(t_map.keys()), f"{cfg_id} key mismatch at arr cut {cut_off}")
                for key, v_exp in f_map.items():
                    self.assertTrue(math.isclose(v_exp, t_map[key], abs_tol=1e-10), f"{cfg_id} val diff at {key}")

        # 2. Device-time prefix invariance across non-out-of-order telemetry for all applicable configs
        core_cfg = load_joint_config(ROOT / "configs" / "joint_core.yaml")
        tel, fit_m, _, eval_m = _make_clean_synthetic_telemetry(core_cfg, n_fit=25, n_cal=15, n_eval=10)
        fref = fit_joint_reference(tel, fit_m, core_cfg)
        full_in = build_replay_input_v2(tel, fref, core_cfg, split_role="full", include_observations=True)
        fit_in = full_in.subset(fit_m, split_role="fit", fold_id=0)
        eval_in = full_in.subset(eval_m, split_role="eval", fold_id=0)

        for spec in self.model.list_configs():
            fit_res = self.model.fit(fit_in, spec, seed=42)
            p_res = verify_scorer_prefix_invariance(
                self.model,
                spec,
                fit_res,
                eval_in,
                cutoffs=(0, 5, 10, 15, 20, 25, 30),
                with_fallback=False,
            )
            self.assertTrue(p_res["passed"], f"Prefix invariance failed for {spec.config_id}: {p_res}")

        # 3. Raw telemetry future-corruption invariance on ReplayV2Fixture telemetry
        for cfg_id in ("R_temp_up_joint", "R_press_drop_joint", "R_tp_pprog_joint"):
            spec = next(c for c in self.model.list_configs() if c.config_id == cfg_id)
            fit_res = self.model.fit(self.fx_cu109.fit_input, spec, seed=42)
            eval_positions = list(np.flatnonzero(self.fx_cu109.eval_mask)[:8])
            raw_res = verify_raw_telemetry_corruption_invariance(
                self.fx_cu109.telemetry,
                self.fx_cu109.fit_ref,
                self.fx_cu109.cfg,
                eval_positions,
                self.model,
                spec,
                fit_res,
                cutoffs=(0, 10, 20),
                with_fallback=False,
            )
            self.assertTrue(raw_res["passed"], f"Raw corruption invariance failed for {cfg_id}: {raw_res}")

        # 4. Future label deletion & permutation invariance (observations=True and replay_v2 helper)
        lbl_res = verify_future_label_mutation_invariance(
            self.fx_cu109.telemetry,
            self.fx_cu109.cfg,
            self.model,
            self.model.list_configs()[0],
            with_fallback=False,
            seed=42,
        )
        self.assertTrue(lbl_res["passed"], f"verify_future_label_mutation_invariance failed: {lbl_res}")

        y_perm = self.fx_cu109.telemetry.y.copy()
        rng = np.random.default_rng(123)
        y_perm[self.fx_cu109.eval_mask] = rng.permutation(y_perm[self.fx_cu109.eval_mask])
        tel_perm = MachineTelemetry(
            machine=self.fx_cu109.telemetry.machine,
            starts=self.fx_cu109.telemetry.starts,
            cycle_idx=self.fx_cu109.telemetry.cycle_idx,
            y=y_perm,
            days=self.fx_cu109.telemetry.days,
            dates=self.fx_cu109.telemetry.dates,
            pressure=self.fx_cu109.telemetry.pressure,
            temp=self.fx_cu109.telemetry.temp,
            temp_is_fresh=self.fx_cu109.telemetry.temp_is_fresh,
            valve=self.fx_cu109.telemetry.valve,
            valve_source=self.fx_cu109.telemetry.valve_source,
            temp_source_type=self.fx_cu109.telemetry.temp_source_type,
            epoch_sec=self.fx_cu109.telemetry.epoch_sec,
        )
        perm_full = build_replay_input_v2(
            tel_perm,
            self.fx_cu109.fit_ref,
            self.fx_cu109.cfg,
            include_observations=True,
            late_arrival_offsets_by_cycle=self.fx_cu109.late_arrival_offsets_by_cycle,
        )
        perm_eval = perm_full.subset(self.fx_cu109.eval_mask, split_role="eval", fold_id=0)
        spec_def = self.model.list_configs()[0]
        fr_def = self.model.fit(self.fx_cu109.fit_input, spec_def, seed=42)
        sc_a = self.model.score(self.fx_cu109.eval_input, fr_def)
        sc_b = self.model.score(perm_eval, fr_def)
        np.testing.assert_allclose(
            sc_a["raw_score"].to_numpy(dtype=np.float64),
            sc_b["raw_score"].to_numpy(dtype=np.float64),
            equal_nan=True,
        )

    def test_online_replay_integration(self) -> None:
        for cfg_id, with_fb in (
            ("R_temp_up_peak", False),
            ("R_tp_pprog_joint", True),
        ):
            spec = next(c for c in self.model.list_configs() if c.config_id == cfg_id)
            out = run_online_replay_v2(
                self.fx_cu109.fit_input,
                self.fx_cu109.cal_input,
                self.fx_cu109.eval_input,
                self.model,
                spec,
                self.fx_cu109.cfg,
                with_fallback=with_fb,
                seed=42,
            )
            dec = out["decisions"]
            self.assertEqual(len(dec.cycle_idx), self.fx_cu109.eval_input.n_cycles)
            self.assertTrue(out["calibration"].rank_resolution_sufficient)
            # Single early leak in ReplayV2Fixture should trigger alarm.
            leak_cid = self.fx_cu109.archetype_cycle_idx["single_early_leak"][0]
            leak_pos = int(np.flatnonzero(dec.cycle_idx == leak_cid)[0])
            self.assertTrue(bool(dec.alarm[leak_pos]), f"{cfg_id} missed synthetic single_early_leak")

    def test_stage_only_and_delayed_fast_path_equivalence(self) -> None:
        spec_def = self.model.list_configs()[0]
        fr_def = self.model.fit(self.fx_cu109.fit_input, spec_def, seed=42)
        eval_series = extract_causal_residual_inputs(self.fx_cu109.eval_input)
        eff_cfg = self.model._effective_model_cfg(spec_def)
        assert isinstance(fr_def.state, FittedResidualModelState)
        for (_fam, _st), params in fr_def.state.stage_models.items():
            if not params.active:
                continue
            ref_res = score_stage_residuals(eval_series, params, eff_cfg, stage_only=False)
            fast_res = score_stage_residuals(eval_series, params, eff_cfg, stage_only=True)
            np.testing.assert_array_equal(ref_res.scorable_mask, fast_res.scorable_mask)
            np.testing.assert_array_equal(ref_res.unscorable_reason, fast_res.unscorable_reason)
            np.testing.assert_allclose(ref_res.z_pos, fast_res.z_pos, atol=1e-12, rtol=1e-12, equal_nan=True)
            np.testing.assert_allclose(ref_res.z_neg, fast_res.z_neg, atol=1e-12, rtol=1e-12, equal_nan=True)
            np.testing.assert_allclose(
                ref_res.signed_resid, fast_res.signed_resid, atol=1e-12, rtol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                ref_res.cusum_gap_dt, fast_res.cusum_gap_dt, atol=1e-12, rtol=1e-12, equal_nan=True
            )
            sc = ref_res.scorable_mask
            np.testing.assert_allclose(
                ref_res.predicted[sc], fast_res.predicted[sc], atol=1e-12, rtol=1e-12, equal_nan=True
            )

        # Explicitly verify delayed-arrival + duplicate-timestamp fast bisect path matches exact past rules.
        fx = self.fx_cu109.eval_input
        obs_base = fx.observations
        assert obs_base is not None
        one_cid = int(fx.cycles["cycle_idx"].iloc[0])
        sub_obs = obs_base[obs_base["cycle_idx"] == one_cid].copy().reset_index(drop=True)
        dup_row = sub_obs.iloc[5:6].copy()
        dup_row["temp_c"] = float(dup_row["temp_c"].iloc[0]) + 1.25
        sub_obs = pd.concat([sub_obs, dup_row], ignore_index=True)
        sub_obs["arrival_time_s"] = sub_obs["obs_time_s"].to_numpy(dtype=np.float64)
        # Move an earlier observation later in arrival_time_s to trigger delayed arrival path.
        if len(sub_obs) > 20:
            sub_obs.loc[10, "arrival_time_s"] = float(sub_obs.loc[18, "arrival_time_s"]) + 0.5
        one_sub = fx.subset(np.array([0], dtype=np.int64))
        one_in = ReplayInputV2(
            machine=fx.machine,
            split_role="eval",
            fold_id=0,
            bundle=one_sub.bundle,
            observations=sub_obs,
        )
        ser = extract_causal_residual_inputs(one_in)
        self.assertTrue(ser.has_out_of_order_arrivals)
        # Re-check every delayed row obeys strict obs_t[j] < obs_t[i] over earlier arrival indices j < i.
        for i in range(ser.n_rows):
            if not ser.prev_temp_valid[i]:
                continue
            past = (ser.obs_time_s[:i] < ser.obs_time_s[i]) & ser.temp_valid[:i]
            self.assertTrue(np.any(past))
            ix_t = np.flatnonzero(past)
            best_j = int(ix_t[int(np.argmax(ser.obs_time_s[:i][ix_t]))])
            self.assertAlmostEqual(float(ser.prev_temp_c[i]), float(ser.temp_c[best_j]), places=12)
            self.assertAlmostEqual(
                float(ser.dt_temp_s[i]),
                float(ser.obs_time_s[i] - ser.obs_time_s[best_j]),
                places=12,
            )

        # Verify unscorable-cycle searchsorted path when all cycles lack valid temp in eval_input.
        obs_unsc = obs_base.copy()
        obs_unsc["temp_valid"] = False
        obs_unsc["temp_fresh"] = False
        unsc_in = ReplayInputV2(
            machine=fx.machine,
            split_role=fx.split_role,
            fold_id=fx.fold_id,
            bundle=fx.bundle,
            observations=obs_unsc,
        )
        joint_spec = next(c for c in self.model.list_configs() if c.config_id == "R_temp_up_joint")
        fr_joint = self.model.fit(self.fx_cu109.fit_input, joint_spec, seed=42)
        m_nocache = ResidualModelV2(enable_cache=False)
        df_unsc_nc = m_nocache.score(unsc_in, fr_joint)
        df_unsc = self.model.score(unsc_in, fr_joint)
        validate_per_time_scores_v2(df_unsc, unsc_in, joint_spec)
        pd.testing.assert_frame_equal(df_unsc_nc, df_unsc, check_exact=True)
        self.assertEqual(len(df_unsc), unsc_in.n_cycles)
        self.assertFalse(bool(df_unsc["scorable"].any()))
        reasons_u = [str(r) for r in df_unsc["reason"].tolist()]
        self.assertTrue(all(bool(r) for r in reasons_u))
        self.assertTrue(any("missing_temp_" in r for r in reasons_u))

    def test_multi_cycle_equivalence_and_performance(self) -> None:
        core_cfg = load_joint_config(ROOT / "configs" / "joint_core.yaml")
        tel, fit_m, cal_m, eval_m = _make_clean_synthetic_telemetry(
            core_cfg,
            machine="SYN_PERF",
            n_fit=50,
            n_cal=50,
            n_eval=30,
            valve_active=True,
            seed=123,
        )
        fit_ref = fit_joint_reference(tel, fit_m, core_cfg)
        full_in = build_replay_input_v2(tel, fit_ref, core_cfg, split_role="full", include_observations=True)
        fit_in = full_in.subset(fit_m, split_role="fit", fold_id=0)
        cal_in = full_in.subset(cal_m, split_role="cal", fold_id=0)
        eval_in = full_in.subset(eval_m, split_role="eval", fold_id=0)

        def _run_all_configs(
            model: ResidualModelV2,
        ) -> tuple[
            dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
            tuple[float, float, float],
        ]:
            outputs: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
            fit_t = 0.0
            score_t = 0.0
            cross_t = 0.0
            for cfg in model.list_configs():
                ta = time.perf_counter()
                fr = model.fit(fit_in, cfg, seed=42)
                tb = time.perf_counter()
                s_fit = model.score(fit_in, fr)
                s_cal = model.score(cal_in, fr)
                s_eval = model.score(eval_in, fr)
                tc = time.perf_counter()
                cc_eval = model.score_cross_cycle(eval_in, fr)
                td = time.perf_counter()
                fit_t += tb - ta
                score_t += tc - tb
                cross_t += td - tc
                outputs[cfg.config_id] = (s_fit, s_cal, s_eval, cc_eval)
            return outputs, (fit_t, score_t, cross_t)

        m_nocache = ResidualModelV2(enable_cache=False)
        m_cached = make_model()

        # Check all-configs equivalence on fx_cu109 (includes delayed arrivals & unscorable cases).
        for cfg in m_nocache.list_configs():
            fr_nc = m_nocache.fit(self.fx_cu109.fit_input, cfg, seed=42)
            fr_ca = m_cached.fit(self.fx_cu109.fit_input, cfg, seed=42)
            self.assertEqual(fr_nc.applicable, fr_ca.applicable)
            for split_in in (self.fx_cu109.fit_input, self.fx_cu109.cal_input, self.fx_cu109.eval_input):
                df_nc = m_nocache.score(split_in, fr_nc)
                df_ca = m_cached.score(split_in, fr_ca)
                pd.testing.assert_frame_equal(df_nc, df_ca, check_exact=False, atol=1e-12, rtol=1e-12)
                df_sorted = df_ca.sort_values(
                    ["cycle_idx", "arrival_time_s", "obs_time_s", "branch"], kind="mergesort"
                ).reset_index(drop=True)
                pd.testing.assert_frame_equal(df_ca, df_sorted, check_exact=True)

        m_cached.clear_caches()

        tx0 = time.perf_counter()
        _ = extract_causal_residual_inputs(fit_in)
        _ = extract_causal_residual_inputs(cal_in)
        _ = extract_causal_residual_inputs(eval_in)
        extract_3_s = time.perf_counter() - tx0

        t0 = time.perf_counter()
        out_nocache, (nc_fit_s, nc_score_s, nc_cross_s) = _run_all_configs(m_nocache)
        elapsed_nocache = time.perf_counter() - t0

        t1 = time.perf_counter()
        out_cached, (ca_fit_s, ca_score_s, ca_cross_s) = _run_all_configs(m_cached)
        elapsed_cached = time.perf_counter() - t1

        for cfg_id in out_nocache:
            for split_i in range(4):
                pd.testing.assert_frame_equal(
                    out_nocache[cfg_id][split_i],
                    out_cached[cfg_id][split_i],
                    check_exact=False,
                    atol=1e-12,
                    rtol=1e-12,
                )

        n_obs_total = (
            (len(fit_in.observations) if fit_in.observations is not None else 0)
            + (len(cal_in.observations) if cal_in.observations is not None else 0)
            + (len(eval_in.observations) if eval_in.observations is not None else 0)
        )
        logger = logging.getLogger("test_residual_v2.perf")
        logger.propagate = False
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        logger.info(
            "cycles=%d obs=%d configs=%d extract3_s=%.3f nocache_s=%.3f(fit=%.3f,score=%.3f,cross=%.3f) cached_s=%.3f(fit=%.3f,score=%.3f,cross=%.3f) speedup=%.2fx",
            int(full_in.n_cycles),
            int(n_obs_total),
            len(m_cached.list_configs()),
            extract_3_s,
            elapsed_nocache,
            nc_fit_s,
            nc_score_s,
            nc_cross_s,
            elapsed_cached,
            ca_fit_s,
            ca_score_s,
            ca_cross_s,
            elapsed_nocache / max(elapsed_cached, 1e-9),
        )
        self.assertLess(elapsed_cached, elapsed_nocache)
        self.assertLess(elapsed_cached, 30.0)


if __name__ == "__main__":
    unittest.main()
