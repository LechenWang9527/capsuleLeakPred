"""Zero-real-data unit, mathematical, and contract tests for Round 4 Group B (reference_v4)."""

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
    F1FoldSpec,
    F1ScenarioSplitV3,
    TargetHistorySeedV3,
    TransferInputV3,
    build_f1_scenario_splits,
    build_source_prior_fit_reference,
    build_transfer_input_v3,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
    fit_transfer_reference_v3,
    split_telemetry_and_labels_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    COUNTERFACTUAL_IDS_V4,
    COUNTERFACTUAL_WINDOW_COLUMNS_V4,
    FORBIDDEN_INPUT_LABEL_COLS_V4,
    PAIRED_ATTRIBUTION_COLUMNS_V4,
    R1_STEADY_CHANNEL_COLS_V4,
    REFERENCE_6ARM_IDS_V4,
    RealTimeRouteAModelV3,
    ReferencePolicyV4,
    ReferenceStateV4,
    SourcePriorV4,
    SourceR1ProfileV4,
    load_transfer_v4_config,
    make_f1_synthetic_world_v4,
    make_transfer_v4_mini_fixture,
    run_reference_replay_v4,
    upgrade_transfer_input_v3_to_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
    verify_v4_future_and_label_invariance,
    verify_v4_restart_resume_invariance,
    verify_v4_stranger_id_invariance,
)
from capsule_leak_pred.features.joint_inputs import (
    JointInputBundle,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
)
from capsule_leak_pred.models.reference_v4 import (
    V4ReferencePolicy,
    build_paired_attribution_table_v4,
    load_reference_v4_config,
    make_reference_policy_v4,
    run_reference_6arm_comparison_v4,
    run_reference_counterfactuals_v4,
)


def _build_extended_z_world(
    *,
    n_fit: int = 24,
    n_cal: int = 36,
    n_eval: int = 96,
    seed: int = 77,
):
    """Build deterministic 3-machine synthetic world with long enough eval for R2 2-block tests."""
    fx_s1 = make_transfer_v4_mini_fixture(
        state_key="SYN_EXT_SRC1",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=64,
        temp_offset_c=0.0,
        temp_scale=1.0,
        seed=seed,
    )
    fx_s2 = make_transfer_v4_mini_fixture(
        state_key="SYN_EXT_SRC2",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=64,
        temp_offset_c=-4.5,
        temp_scale=2.0,
        seed=seed + 1,
    )
    fx_tgt = make_transfer_v4_mini_fixture(
        state_key="SYN_EXT_TGT",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        temp_offset_c=0.1,
        temp_scale=1.02,
        seed=seed + 2,
    )
    prior_fref = build_source_prior_fit_reference(
        [fx_s1.base.fit_ref, fx_s2.base.fit_ref],
        fx_tgt.state_key,
        temp_source_type=fx_tgt.base.blind_telemetry.temp_source_type,
        valve_source=fx_tgt.base.blind_telemetry.valve_source,
    )
    tgt_z_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            fx_tgt.base.blind_telemetry,
            prior_fref,
            fx_tgt.base.cfg,
            state_key=fx_tgt.state_key,
            cycle_mask=fx_tgt.base.eval_mask,
            split_role="target_eval_z",
            fold_id=1,
            include_observations=True,
        )
    )
    return fx_s1, fx_s2, fx_tgt, tgt_z_in


def _clone_input_with_steady_overrides(
    inp: TransferInputV3,
    *,
    col_overrides: dict[str, np.ndarray] | None = None,
    setpoint_vals: np.ndarray | None = None,
) -> TransferInputV3:
    cyc = inp.cycles.copy()
    if col_overrides:
        for col, vals in col_overrides.items():
            cyc[col] = np.asarray(vals, dtype=np.float64)
    obs = inp.observations.copy() if inp.observations is not None else None
    if setpoint_vals is not None and obs is not None and not obs.empty:
        cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
        cid_to_sp = {int(c): float(v) for c, v in zip(cids.tolist(), setpoint_vals.tolist(), strict=True)}
        obs_cids = obs["cycle_idx"].to_numpy(dtype=np.int64)
        pre_m = obs["stage"].isin(["P2A", "P2B", "P3A", "P3B"]).to_numpy(dtype=bool)
        sp_col = obs["pressure_setpoint_bar"].to_numpy(dtype=np.float64).copy()
        sp_val_col = obs["pressure_setpoint_valid"].to_numpy(dtype=bool).copy()
        for r_i in np.flatnonzero(pre_m):
            val = cid_to_sp.get(int(obs_cids[r_i]), float("nan"))
            if math.isfinite(val):
                sp_col[r_i] = val
                sp_val_col[r_i] = True
            else:
                sp_col[r_i] = float("nan")
                sp_val_col[r_i] = False
        obs["pressure_setpoint_bar"] = sp_col
        obs["pressure_setpoint_valid"] = sp_val_col

    new_bundle = JointInputBundle(
        machine=inp.state_key,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        cycles=cyc,
        curves=inp.curves,
        fit_ref=inp.fit_ref,
        rel_t0_cutoff=inp.rel_t0_cutoff,
    )
    return TransferInputV3(
        state_key=inp.state_key,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        bundle=new_bundle,
        metadata=inp.metadata,
        observations=obs,
        rel_t0_cutoff=inp.rel_t0_cutoff,
        cutoff_abs_time_s=inp.cutoff_abs_time_s,
    )


class ReferenceV4Tests(unittest.TestCase):
    """Comprehensive zero-real-data unit and workflow tests for Group B (reference_v4)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_path = ROOT / "configs" / "reference_v4.yaml"
        cls.cfg = load_reference_v4_config(cls.cfg_path)
        cls.policy = make_reference_policy_v4(cls.cfg)
        cls.world = make_f1_synthetic_world_v4(seed=42)
        cls.fx = cls.world.fixtures[cls.world.target_key]
        cls.scorer = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
        cls.scorer_cfg = cls.scorer.list_configs()[0]

    def test_config_protocol_isolation_and_no_short_merge_guard(self) -> None:
        self.assertTrue(self.cfg_path.exists())
        self.assertIsInstance(self.policy, ReferencePolicyV4)
        self.assertIsInstance(self.policy, V4ReferencePolicy)

        spec_ids = [s.policy_id for s in self.policy.list_specs()]
        for arm_id in REFERENCE_6ARM_IDS_V4:
            self.assertIn(arm_id, spec_ids)
        for base_id in ("G0_source_frozen", "G1_local_T0", "G1_local_T2"):
            self.assertIn(base_id, spec_ids)

        tr_cfg, _ = load_transfer_v4_config(ROOT / "configs" / "transfer_v4.yaml")
        pol_from_tr = make_reference_policy_v4(tr_cfg)
        self.assertEqual([s.policy_id for s in pol_from_tr.list_specs()], spec_ids)

        with self.assertRaises(ValueError):
            make_reference_policy_v4({"r2_allow_short_block_merge": True})

        src_path = ROOT / "src" / "capsule_leak_pred" / "models" / "reference_v4.py"
        src_text = src_path.read_text(encoding="utf-8")
        yaml_text = self.cfg_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        forbidden_mods = {
            "weak_leak_v4",
            "regime_guard_v4",
            "regime_stress_v4",
            "compensation_v3",
            "onboarding_v3",
            "sequence_v3",
            "auto_reference_v3",
        }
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
            self.assertNotIn(mc, yaml_text)

    def test_r1_matching_constant_drop_setpoint_and_fallbacks(self) -> None:
        r1_spec = self.policy.get_spec("Z_R1_R2_combo")
        prior = self.policy.fit_source_prior(
            self.world.source_fit_inputs,
            self.world.source_cal_inputs,
            self.scorer,
            self.scorer_cfg,
            r1_spec,
            seed=42,
        )
        self.assertTrue(prior.applicable)
        self.assertTrue(prior.r1_profiles["SYN_SRC1"].applicable)
        self.assertTrue(prior.r1_profiles["SYN_SRC2"].applicable)

        # SYN_TGT matches SYN_SRC1 (offset +0.2 vs SYN_SRC2 offset -4.0).
        st = self.policy.init_target_state(
            self.world.target_z_input.state_key,
            self.scorer_cfg.config_id,
            r1_spec,
            prior=prior,
            scenario="Z",
        )
        # Pick normal cycle steady pre-exhaust row.
        from capsule_leak_pred.evaluation.transfer_v4 import extract_pre_exhaust_steady_row_v4

        pre_normal = extract_pre_exhaust_steady_row_v4(self.world.target_z_input, 0)
        dec = self.policy.get_decision(st, pre_exhaust=pre_normal)
        self.assertTrue(dec.ready)
        self.assertEqual(dec.status, "r1_matched_active")
        self.assertEqual(dec.selected_source_key, "SYN_SRC1")
        self.assertFalse(dec.r1_fallback_used)
        self.assertAlmostEqual(dec.threshold, prior.r1_profiles["SYN_SRC1"].calibrated_threshold, places=12)

        # 1. All sources out of 95% support domain -> fallback to G3.
        far_pre = dict(pre_normal)
        far_pre["p0_init_temp_c"] = 99.0
        far_pre["p3b_pre_temp_at_t0_c"] = 99.0
        dec_far = self.policy.get_decision(st, pre_exhaust=far_pre)
        self.assertTrue(dec_far.ready)
        self.assertTrue(dec_far.r1_fallback_used)
        self.assertEqual(dec_far.status, "r1_fallback_g3_active")
        self.assertIn("support", dec_far.reason)

        # 2. Missing core pressure channels -> fallback to G3.
        no_press = dict(pre_normal)
        no_press["p1_plateau_pressure_bar"] = float("nan")
        no_press["p3b_hold_pressure_bar"] = float("nan")
        dec_np = self.policy.get_decision(st, pre_exhaust=no_press)
        self.assertTrue(dec_np.ready)
        self.assertTrue(dec_np.r1_fallback_used)
        self.assertIn("missing_core", dec_np.reason)

        # 3. Distance tie within 1e-9 -> fallback to G3; if G3 also unusable -> insufficient_info.
        tie_prof_1 = SourceR1ProfileV4(
            source_key="S_A",
            active_channels=("p0_init_temp_c", "p1_plateau_pressure_bar"),
            channel_medians={"p0_init_temp_c": 35.0, "p1_plateau_pressure_bar": 16.0},
            channel_iqrs={"p0_init_temp_c": 1.0, "p1_plateau_pressure_bar": 1.0},
            channel_resolutions={"p0_init_temp_c": 0.05, "p1_plateau_pressure_bar": 0.05},
            setpoint_valid=False,
            setpoint_median=float("nan"),
            setpoint_iqr=float("nan"),
            setpoint_resolution=0.05,
            fit_distance_q95=2.0,
            calibrated_threshold=3.0,
            fit_n=20,
            cal_n=200,
            applicable=True,
            reason="ok",
        )
        tie_prof_2 = SourceR1ProfileV4(
            source_key="S_B",
            active_channels=("p0_init_temp_c", "p1_plateau_pressure_bar"),
            channel_medians={"p0_init_temp_c": 35.0, "p1_plateau_pressure_bar": 16.0},
            channel_iqrs={"p0_init_temp_c": 1.0, "p1_plateau_pressure_bar": 1.0},
            channel_resolutions={"p0_init_temp_c": 0.05, "p1_plateau_pressure_bar": 0.05},
            setpoint_valid=False,
            setpoint_median=float("nan"),
            setpoint_iqr=float("nan"),
            setpoint_resolution=0.05,
            fit_distance_q95=2.0,
            calibrated_threshold=4.5,
            fit_n=20,
            cal_n=200,
            applicable=True,
            reason="ok",
        )
        tie_prior = SourcePriorV4(
            policy_id=r1_spec.policy_id,
            family=r1_spec.family,
            g3_prior=prior.g3_prior,
            r1_profiles={"S_A": tie_prof_1, "S_B": tie_prof_2},
            prior_version="tie_test",
            prior_accept_time=0.0,
            applicable=True,
            reason="ok",
        )
        st_tie = self.policy.init_target_state("SYN_TIE", "A_rt_r20", r1_spec, prior=tie_prior, scenario="Z")
        dec_tie = self.policy.get_decision(
            st_tie, pre_exhaust={"p0_init_temp_c": 35.3, "p1_plateau_pressure_bar": 16.1}
        )
        self.assertTrue(dec_tie.ready)
        self.assertTrue(dec_tie.r1_fallback_used)
        self.assertIn("tie", dec_tie.reason)

        # When both R1 and G3 are unavailable -> insufficient_info.
        bad_g3 = copy.deepcopy(prior.g3_prior)
        from dataclasses import replace

        bad_g3 = replace(bad_g3, applicable=False, reason="no_reliable_scale")
        bad_prior = SourcePriorV4(
            policy_id=r1_spec.policy_id,
            family=r1_spec.family,
            g3_prior=bad_g3,
            r1_profiles={"S_A": tie_prof_1, "S_B": tie_prof_2},
            prior_version="bad_test",
            prior_accept_time=0.0,
            applicable=False,
            reason="no_g3",
        )
        st_insuff = self.policy.init_target_state("SYN_INSUFF", "A_rt_r20", r1_spec, prior=bad_prior, scenario="Z")
        dec_insuff = self.policy.get_decision(
            st_insuff, pre_exhaust={"p0_init_temp_c": 35.3, "p1_plateau_pressure_bar": 16.1}
        )
        self.assertFalse(dec_insuff.ready)
        self.assertEqual(dec_insuff.status, "insufficient_info")
        self.assertEqual(dec_insuff.segment_tag, "unknown")

    def test_r1_constant_channel_drop_resolution_iqr_floor_and_conditional_setpoint(self) -> None:
        small_pol = make_reference_policy_v4(
            {"alpha": 0.06, "min_cal_rank_n": 20, "r2_block1_n": 20, "r2_block2_n": 20, "rolling_window_w": 20}
        )
        r1_spec = small_pol.get_spec("Z_R1_T2_orig")
        fx1 = make_transfer_v4_mini_fixture(state_key="S1", n_fit=16, n_cal=24, n_eval=64, seed=11)
        fx2 = make_transfer_v4_mini_fixture(state_key="S2", n_fit=16, n_cal=24, n_eval=64, seed=12)

        # Make p1_pressurize_dur_s strictly constant on S1, and give p3b_pre_slope_at_t0_c zero raw IQR
        # with quantized 0.2 steps (75% at 0.0, 25% at 0.2 -> IQR=0 but non-constant -> res=0.2 floor!).
        n1 = fx1.fit_input.n_cycles
        quant_slope = np.zeros(n1, dtype=np.float64)
        quant_slope[:4] = 0.2
        sp_s1 = np.linspace(10.5, 11.5, n1)
        sp_s2 = np.linspace(12.0, 13.0, fx2.fit_input.n_cycles)

        f1_mod = _clone_input_with_steady_overrides(
            fx1.fit_input,
            col_overrides={
                "p1_pressurize_dur_s": np.full(n1, 30.0),
                "p3b_pre_slope_at_t0_c": quant_slope,
            },
            setpoint_vals=sp_s1,
        )
        f2_mod = _clone_input_with_steady_overrides(fx2.fit_input, setpoint_vals=sp_s2)

        # Case A: Both sources AND target have valid setpoint -> setpoint actively participates.
        pr_both_sp = small_pol.fit_source_prior(
            [f1_mod, f2_mod], [fx1.cal_input, fx2.cal_input], self.scorer, self.scorer_cfg, r1_spec
        )
        p1 = pr_both_sp.r1_profiles["S1"]
        self.assertNotIn("p1_pressurize_dur_s", p1.active_channels)
        self.assertIn("p3b_pre_slope_at_t0_c", p1.active_channels)
        self.assertGreaterEqual(p1.channel_iqrs["p3b_pre_slope_at_t0_c"], 0.2 - 1e-9)
        self.assertTrue(p1.setpoint_valid)
        self.assertTrue(pr_both_sp.r1_profiles["S2"].setpoint_valid)

        from capsule_leak_pred.evaluation.transfer_v4 import extract_pre_exhaust_steady_row_v4

        st_sp = small_pol.init_target_state("SYN_SP", "A_rt_r20", r1_spec, prior=pr_both_sp, scenario="Z")
        pre_sp = extract_pre_exhaust_steady_row_v4(f1_mod, 0)
        pre_sp["pressure_setpoint_bar"] = 11.0  # Matches S1 setpoint median 11.0 vs S2 12.5
        dec_sp = small_pol.get_decision(st_sp, pre_exhaust=pre_sp)
        self.assertEqual(dec_sp.selected_source_key, "S1")
        self.assertFalse(dec_sp.r1_fallback_used)

        # Target missing setpoint -> no imputation, falls back cleanly to non-setpoint channels.
        pre_no_sp = dict(pre_sp)
        pre_no_sp["pressure_setpoint_bar"] = float("nan")
        dec_nosp = small_pol.get_decision(st_sp, pre_exhaust=pre_no_sp)
        self.assertTrue(dec_nosp.ready)

        # Case B: One source lacks setpoint -> setpoint must NOT be imputed or used.
        f2_no_sp = _clone_input_with_steady_overrides(
            fx2.fit_input, setpoint_vals=np.full(fx2.fit_input.n_cycles, float("nan"))
        )
        pr_one_sp = small_pol.fit_source_prior(
            [f1_mod, f2_no_sp], [fx1.cal_input, fx2.cal_input], self.scorer, self.scorer_cfg, r1_spec
        )
        self.assertFalse(pr_one_sp.r1_profiles["S2"].setpoint_valid)

    def test_r2_two_block_guard_no_short_merge_and_next_cycle_effect(self) -> None:
        # Configure small R2 blocks (12 + 12) with alpha=0.08 so ceil(0.92*13)=12 passes rank sufficiency.
        pol_r2 = make_reference_policy_v4(
            {
                "alpha": 0.08,
                "local_fit_complete_days": 2,
                "min_cal_rank_n": 12,
                "r2_block1_n": 12,
                "r2_block2_n": 12,
                "rolling_window_w": 12,
            }
        )
        sp_r2 = pol_r2.get_spec("Z_G3_R2_guarded")
        prior = pol_r2.fit_source_prior(
            self.world.source_fit_inputs,
            self.world.source_cal_inputs,
            self.scorer,
            self.scorer_cfg,
            pol_r2.get_spec("Z_G3_T2_orig"),
            seed=42,
        )
        st = pol_r2.init_target_state("SYN_R2", "A_rt_r20", sp_r2, prior=prior, scenario="Z")

        # Days 0,1 -> 6 cycles/day = 12 fit cycles; then Block 1 (12 cycles around 1.0..2.0 -> T0_1 ~ 2.0);
        # then Block 2 (12 cycles around 3.0..4.5 -> T0_2 ~ 4.5); then eval cycles!
        # Wait: ensure startup prior doesn't alarm on Block 2 so both update_queue and blocks see clean cycles,
        # OR even if startup alarms, R2 blocks still collect clean quality-valid cycles!
        days = [0] * 6 + [1] * 6 + [2] * 12 + [3] * 12 + [4] * 12
        scores = (
            list(np.linspace(0.8, 1.5, 12))
            + list(np.linspace(0.8, 2.0, 12))  # Block 1 max = 2.0
            + list(np.linspace(1.0, 4.5, 12))  # Block 2 max = 4.5 -> T_floor = max(2.0, 4.5) = 4.5!
            + [2.8] * 12
        )

        # Verify suspected_switch mid-Block 1 strictly clears partial block and NEVER merges short blocks!
        st_sw = pol_r2.clone_state(st)
        for i in range(18):  # 12 fit + 6 of Block 1
            st_sw, _ = pol_r2.update_after_cycle(
                st_sw, cycle_idx=i, day=days[i], start_sec=float(i * 900),
                cycle_score=scores[i], scorable=True, alarm=False, quality_valid=True,
            )
        self.assertEqual(len(st_sw.r2_block1_scores), 6)
        st_sw, rec_sw = pol_r2.update_after_cycle(
            st_sw, cycle_idx=999, day=2, start_sec=19 * 900.0,
            cycle_score=2.0, scorable=True, alarm=False, quality_valid=True, suspected_switch=True,
        )
        self.assertEqual(len(st_sw.r2_block1_scores), 0)
        self.assertFalse(st_sw.r2_ready)
        self.assertIn("no_short_merge", rec_sw.action)

        # Now run full uninterrupted sequence and verify exact next-cycle R2 activation!
        switch_idx = -1
        for i, (d_i, sc_i) in enumerate(zip(days, scores, strict=True)):
            dec_pre = pol_r2.get_decision(st)
            if i == 35:
                # Cycle 35 is the 12th cycle of Block 2: BEFORE it finishes, R2 is NOT active yet!
                self.assertFalse(dec_pre.local_ready)
            if i >= 36:
                self.assertTrue(dec_pre.local_ready)
                self.assertGreaterEqual(dec_pre.threshold, 4.5 - 1e-9)
                self.assertAlmostEqual(dec_pre.r2_floor_threshold, 4.5, places=6)
            st, rec = pol_r2.update_after_cycle(
                st, cycle_idx=i, day=d_i, start_sec=float(i * 900),
                cycle_score=float(sc_i), scorable=True, alarm=False, quality_valid=True,
            )
            if rec.switched_between_cycles:
                switch_idx = i
        self.assertEqual(switch_idx, 35)
        self.assertTrue(st.r2_ready)
        self.assertIn("block1", st.extra.get("r2_diagnostics", {}))
        self.assertIn("block2", st.extra.get("r2_diagnostics", {}))

        # Production 199 + 199 R2 boundary test under default alpha=0.005 (199+198 unready, 199+199 active next cycle).
        sp_prod = self.policy.get_spec("Z_G3_R2_guarded")
        prior_prod = self.policy.fit_source_prior(
            self.world.source_fit_inputs,
            self.world.source_cal_inputs,
            self.scorer,
            self.scorer_cfg,
            self.policy.get_spec("Z_G3_T2_orig"),
            seed=42,
        )
        st_199 = self.policy.init_target_state("SYN_R2_199", "A_rt_r20", sp_prod, prior=prior_prod, scenario="Z")
        fit_days_n = int(sp_prod.local_fit_complete_days)
        idx = 0
        for d_f in range(fit_days_n):
            for _ in range(3):
                st_199, _ = self.policy.update_after_cycle(
                    st_199, cycle_idx=idx, day=d_f, start_sec=float(idx * 600),
                    cycle_score=1.0, scorable=True, alarm=False, quality_valid=True,
                )
                idx += 1
        # Block 1: 199 cycles with max 2.2 -> T0_1=2.2
        b1_vals = list(np.linspace(0.5, 2.2, 199))
        for j, val in enumerate(b1_vals):
            st_199, _ = self.policy.update_after_cycle(
                st_199, cycle_idx=idx + j, day=fit_days_n, start_sec=float((idx + j) * 600),
                cycle_score=float(val), scorable=True, alarm=False, quality_valid=True,
            )
        idx += 199
        # Block 2: first 198 cycles -> still NOT r2_ready
        b2_vals = list(np.linspace(0.7, 3.8, 199))
        for j in range(198):
            st_199, _ = self.policy.update_after_cycle(
                st_199, cycle_idx=idx + j, day=fit_days_n + 1, start_sec=float((idx + j) * 600),
                cycle_score=float(b2_vals[j]), scorable=True, alarm=False, quality_valid=True,
            )
        self.assertFalse(st_199.r2_ready)
        self.assertFalse(self.policy.get_decision(st_199).local_ready)
        # Cycle 199 of Block 2 activates R2 for the next cycle with T_floor = max(2.2, 3.8) = 3.8.
        st_199, rec_199 = self.policy.update_after_cycle(
            st_199, cycle_idx=idx + 198, day=fit_days_n + 1, start_sec=float((idx + 198) * 600),
            cycle_score=float(b2_vals[198]), scorable=True, alarm=False, quality_valid=True,
        )
        self.assertTrue(rec_199.switched_between_cycles)
        self.assertTrue(st_199.r2_ready)
        dec_199 = self.policy.get_decision(st_199)
        self.assertTrue(dec_199.local_ready)
        self.assertAlmostEqual(dec_199.r2_floor_threshold, 3.8, places=6)
        self.assertGreaterEqual(dec_199.threshold, 3.8 - 1e-9)

    def test_6arm_comparison_shared_switch_state_and_r1_r2_combo(self) -> None:
        fx_s1, fx_s2, fx_tgt, tgt_z_in = _build_extended_z_world(n_fit=20, n_cal=24, n_eval=96, seed=77)
        small_pol = make_reference_policy_v4(
            {
                "alpha": 0.05,
                "local_fit_complete_days": 2,
                "min_cal_rank_n": 20,
                "r2_block1_n": 20,
                "r2_block2_n": 20,
                "rolling_window_w": 20,
            }
        )
        res_6 = run_reference_6arm_comparison_v4(
            tgt_z_in,
            [fx_s1.fit_input, fx_s2.fit_input],
            [fx_s1.cal_input, fx_s2.cal_input],
            self.scorer,
            self.scorer_cfg,
            small_pol,
            seed=77,
        )
        self.assertEqual(list(res_6.replays_by_arm.keys()), list(REFERENCE_6ARM_IDS_V4))
        self.assertEqual(len(res_6.summary_df), 6)
        self.assertIsNotNone(res_6.shared_switch_seq)
        self.assertIsNotNone(res_6.shared_switch_cycle_idx)
        self.assertTrue(res_6.diagnostics["shared_state_verified"])

        sw_seq = int(res_6.shared_switch_seq)
        d_r2 = res_6.replays_by_arm["Z_G3_R2_guarded"].decisions
        d_del = res_6.replays_by_arm["Z_G3_T2_delayed_unprotected"].decisions
        d_wait = res_6.replays_by_arm["Z_wait_T2_orig"].decisions

        # Exact shared state up to switch cycle (0..sw_seq-1).
        self.assertTrue(np.allclose(d_r2.thresholds[:sw_seq], d_del.thresholds[:sw_seq], equal_nan=True))
        self.assertTrue(np.array_equal(d_r2.alarm[:sw_seq], d_del.alarm[:sw_seq]))
        self.assertTrue(np.array_equal(d_r2.ready[:sw_seq], d_del.ready[:sw_seq]))

        # Delayed unprotected T2 uses T0_1 while G3_R2 uses max(T0_1, T0_2) after switch.
        self.assertTrue(np.all(d_r2.thresholds[sw_seq:] >= d_del.thresholds[sw_seq:] - 1e-12))

        # Wait arm emits zero alarms before local readiness.
        wait_not_ready = ~d_wait.ready
        self.assertTrue(bool(np.any(wait_not_ready)))
        self.assertFalse(bool(np.any(d_wait.alarm[wait_not_ready])))

        for rep in res_6.replays_by_arm.values():
            validate_v4_cycle_decisions(rep.decisions, tgt_z_in)
            validate_v4_score_frame(rep.eval_scores, tgt_z_in, self.scorer_cfg)

    def test_paired_attribution_table_schema_gaps_and_label_isolation(self) -> None:
        spec = self.policy.get_spec("Z_R1_R2_combo")
        prior = self.policy.fit_source_prior(
            self.world.source_fit_inputs,
            self.world.source_cal_inputs,
            self.scorer,
            self.scorer_cfg,
            spec,
            seed=42,
        )
        rep = run_reference_replay_v4(
            self.world.target_z_input,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            spec,
            prior=prior,
            scenario="Z",
            seed=42,
        )
        fb_mask = np.zeros(self.world.target_z_input.n_cycles, dtype=bool)
        fb_mask[:10] = True

        attr_df = build_paired_attribution_table_v4(
            self.world.target_z_input,
            rep.eval_scores,
            rep,
            feedback_arrived_mask=fb_mask,
        )
        self.assertEqual(list(attr_df.columns), list(PAIRED_ATTRIBUTION_COLUMNS_V4))
        self.assertEqual(len(attr_df), self.world.target_z_input.n_cycles)
        for forb in FORBIDDEN_INPUT_LABEL_COLS_V4:
            self.assertNotIn(forb, attr_df.columns)

        self.assertEqual(set(attr_df["feedback_arrival_status"].iloc[:10]), {"arrived"})
        self.assertEqual(set(attr_df["feedback_arrival_status"].iloc[10:]), {"pending"})

        # Check outage/missing temp gap metrics on known synthetic archetypes.
        miss_cid = self.fx.archetype_cycle_idx["missing_temp_p4a"][0]
        pout_cid = self.fx.archetype_cycle_idx["pressure_outage"][0]
        row_miss = attr_df[attr_df["cycle_idx"] == miss_cid].iloc[0]
        row_pout = attr_df[attr_df["cycle_idx"] == pout_cid].iloc[0]
        self.assertGreaterEqual(float(row_miss["max_temp_gap_s"]), 20.0)
        self.assertGreaterEqual(float(row_pout["max_press_gap_s"]), 35.0)

        # Also test curves fallback when observations=None.
        no_obs_in = TransferInputV3(
            state_key=self.world.target_z_input.state_key,
            split_role=self.world.target_z_input.split_role,
            fold_id=self.world.target_z_input.fold_id,
            bundle=self.world.target_z_input.bundle,
            metadata=self.world.target_z_input.metadata,
            observations=None,
        )
        attr_no_obs = build_paired_attribution_table_v4(no_obs_in, rep.eval_scores, rep)
        self.assertEqual(list(attr_no_obs.columns), list(PAIRED_ATTRIBUTION_COLUMNS_V4))
        self.assertEqual(set(attr_no_obs["feedback_arrival_status"]), {"pending_untracked"})

    def test_5_counterfactuals_h_and_z_including_cf1_under_199_unknown(self) -> None:
        # Build clean F1ScenarioSplitV3 in Scenario H from synthetic 3-machine telemetry.
        blind_map = {
            sk: self.world.fixtures[sk].base.blind_telemetry
            for sk in ("SYN_SRC1", "SYN_SRC2", "SYN_TGT")
        }
        fold = F1FoldSpec(fold_id=3, source_machines=("SYN_SRC1", "SYN_SRC2"), target_machine="SYN_TGT")
        split_h = build_f1_scenario_splits(
            fold,
            blind_map,
            self.world.core_cfg,
            self.world.transfer_cfg,
            scenario="H",
            state_key_map={"SYN_SRC1": "SYN_SRC1", "SYN_SRC2": "SYN_SRC2", "SYN_TGT": "SYN_TGT"},
            include_observations=True,
        )

        cf_res = run_reference_counterfactuals_v4(
            split_h,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            seed=42,
        )
        self.assertEqual(list(cf_res.window_summary_df.columns), list(COUNTERFACTUAL_WINDOW_COLUMNS_V4))
        self.assertEqual(set(cf_res.window_summary_df["cf_id"]), set(COUNTERFACTUAL_IDS_V4))

        # CF1: sub-windows with < 199 cycles MUST be marked unknown and NOT ready!
        # In make_f1_synthetic_world_v4(n_cal=202), days 3..5 hold 101+100+1 cycles, so late (d>3 -> 101<199)
        # must stay unknown while full (202) and early (201) are rank-sufficient.
        cf1_full = cf_res.replays_by_variant["CF1_cal_d4_6_full"]
        cf1_late = cf_res.replays_by_variant["CF1_cal_d5_6_late"]
        self.assertTrue(bool(cf1_full.decisions.ready.all()))
        self.assertFalse(bool(cf1_late.decisions.ready.any()))
        self.assertEqual(set(cf1_late.decisions.segment_tags.tolist()), {"unknown"})

        # CF4: burst injections never admit into update_queue and do not lift normal thresholds.
        for b_len in (1, 5, 6):
            row = cf_res.window_summary_df[cf_res.window_summary_df["variant_id"] == f"CF4_delayed_burst_{b_len}"].iloc[0]
            self.assertIn("burst_admitted=0", str(row["detail"]))
            self.assertIn("swallowed=0", str(row["detail"]))

        # CF5: visibility diagnostics populated.
        self.assertIn("cf5_visibility", cf_res.diagnostics)

        # Also check CF5 with an explicit mock weak_scorer + Scenario Z split.
        split_z = build_f1_scenario_splits(
            fold,
            blind_map,
            self.world.core_cfg,
            self.world.transfer_cfg,
            scenario="Z",
            state_key_map={"SYN_SRC1": "SYN_SRC1", "SYN_SRC2": "SYN_SRC2", "SYN_TGT": "SYN_TGT"},
            include_observations=True,
        )
        cf_z = run_reference_counterfactuals_v4(
            split_z,
            self.scorer,
            self.scorer_cfg,
            self.policy,
            cf_ids=("CF1", "CF2", "CF5"),
            weak_scorer=self.scorer,
            seed=42,
        )
        self.assertIn("CF5_weak_scorer_p4a_20s", cf_z.replays_by_variant)
        self.assertIn("CF2_z_delayed_prefix", cf_z.replays_by_variant)
        self.assertFalse(bool(cf_z.replays_by_variant["CF1_src_cal_d5_6_late"].decisions.ready.any()))
        self.assertEqual(set(cf_z.replays_by_variant["CF1_src_cal_d5_6_late"].decisions.segment_tags.tolist()), {"unknown"})

    def test_invariance_verifiers_json_roundtrip_and_rollback(self) -> None:
        pol_fast = make_reference_policy_v4(
            {"alpha": 0.08, "local_fit_complete_days": 2, "min_cal_rank_n": 12, "r2_block1_n": 12, "r2_block2_n": 12}
        )
        for pid in ("Z_R1_R2_combo", "Z_G3_T2_orig", "Z_wait_T2_orig", "Z_G3_R2_guarded"):
            sp = pol_fast.get_spec(pid)
            pr = pol_fast.fit_source_prior(
                self.world.source_fit_inputs, self.world.source_cal_inputs, self.scorer, self.scorer_cfg, sp, seed=42
            )
            self.assertTrue(
                verify_v4_stranger_id_invariance(
                    self.world.target_z_input, self.scorer, self.scorer_cfg, pol_fast, sp, prior=pr, scenario="Z"
                )["passed"],
                msg=f"stranger_id failed for {pid}",
            )
            self.assertTrue(
                verify_v4_restart_resume_invariance(
                    self.world.target_z_input, self.scorer, self.scorer_cfg, pol_fast, sp, prior=pr, scenario="Z"
                )["passed"],
                msg=f"restart_resume failed for {pid}",
            )
            self.assertTrue(
                verify_v4_future_and_label_invariance(
                    self.fx, self.scorer, self.scorer_cfg, pol_fast, sp
                )["passed"],
                msg=f"future_and_label failed for {pid}",
            )

        # JSON allow_nan=False & rollback safety check.
        sp_r1_r2 = pol_fast.get_spec("Z_R1_R2_combo")
        pr_r1_r2 = pol_fast.fit_source_prior(
            self.world.source_fit_inputs, self.world.source_cal_inputs, self.scorer, self.scorer_cfg, sp_r1_r2
        )
        rep = run_reference_replay_v4(
            self.world.target_z_input, self.scorer, self.scorer_cfg, pol_fast, sp_r1_r2, prior=pr_r1_r2, scenario="Z"
        )
        ser = pol_fast.serialize_state(rep.final_state)
        json_txt = json.dumps(ser, allow_nan=False)
        reloaded = pol_fast.deserialize_state(json.loads(json_txt))
        self.assertEqual(reloaded.state_key, rep.final_state.state_key)

        corrupted = pol_fast.clone_state(reloaded)
        corrupted.update_queue = corrupted.update_queue + (999.0,) * 20
        restored = pol_fast.rollback_to_last_verified(corrupted, reason="unit_test_corruption")
        self.assertIn("|rollback", restored.ref_version)
        self.assertEqual(len(restored.update_queue), len(reloaded.last_verified_snapshot["update_queue"]))

        unver = pol_fast.init_target_state("UNVER", self.scorer_cfg.config_id, sp_r1_r2, prior=None, scenario="Z")
        rb_unver = pol_fast.rollback_to_last_verified(unver, reason="no_prior")
        self.assertFalse(pol_fast.get_decision(rb_unver).ready)


if __name__ == "__main__":
    unittest.main()
