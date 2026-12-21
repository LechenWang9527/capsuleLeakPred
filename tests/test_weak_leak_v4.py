"""Comprehensive synthetic regression tests for Group C weak_leak_v4 modules."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    CausalScorerV3,
    FPCAR20FallbackScorerV3,
    MachineTelemetry,
    RealTimeRouteAModelV3,
    TransferInputV3,
    build_transfer_input_v3,
    compute_whole_cycle_max_scores_v3,
    fit_transfer_reference_v3,
    make_transfer_v3_fixture,
    split_telemetry_and_labels_v3,
    _detect_value_change_fresh,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    BaselineG1PolicyAdapterV4,
    WEAK_LEAK_5WAY_IDS_V4,
    WEAK_LEAK_Z_OVERLAY_IDS_V4,
    WeakLeakProtocolV4,
    anonymize_transfer_input,
    make_f1_synthetic_world_v4,
    make_transfer_v4_mini_fixture,
    make_weak_leak_counterexample_fixture_v4,
    upgrade_transfer_input_v3_to_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
    verify_v4_future_and_label_invariance,
    verify_v4_prefix_invariance,
    verify_v4_stranger_id_invariance,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec, _default_fixture_config
from capsule_leak_pred.features.weak_leak_v4 import (
    extract_p4a_tp_link_features_v4,
    fit_p4a_tp_bin_reference_v4,
)
from capsule_leak_pred.models.weak_leak_v4 import (
    WeakLeakZOverlayResultV4,
    _build_cycle_decision_v4,
    audit_physical_counterexample_v4,
    evaluate_weak_leak_5way_v4,
    evaluate_weak_leak_z_overlays_v4,
    load_weak_leak_v4_config,
    make_weak_leak_model_v4,
)


FORBIDDEN_IMPORTS = {
    "reference_v4",
    "regime_guard_v4",
    "regime_stress_v4",
    "auto_reference_v3",
    "onboarding_v3",
    "sequence_v3",
    "sklearn",
    "scipy",
}


def _make_weak_leak_large_cal_inputs(
    *,
    state_key: str = "SYN_H5_V4",
    n_fit: int = 24,
    n_cal: int = 202,
    n_eval: int = 64,
    seed: int = 101,
) -> dict[str, object]:
    """Build synthetic H-scenario fixture with n_cal >= 199, TP weak-leak, and fallback cycles."""
    use_core = dict(_default_fixture_config())
    with (ROOT_DIR / "configs" / "transfer_v4.yaml").open("r", encoding="utf-8") as fh:
        tr_cfg = yaml.safe_load(fh)
    v3_fx = make_transfer_v3_fixture(
        state_key=state_key,
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=True,
        sparse_temp=False,
        seed=seed,
        core_cfg=use_core,
        transfer_cfg=tr_cfg,
    )
    rng = np.random.default_rng(seed + 77)
    tel_src = v3_fx.telemetry
    pressure = tel_src.pressure.copy()
    temp = tel_src.temp.copy()
    y = tel_src.y.copy()
    starts = tel_src.starts.copy()
    eval_base = int(np.flatnonzero(v3_fx.eval_mask)[0])

    # Clear baseline eval leaks to zero first so test cases isolate TP weak-leak vs fallback cleanly.
    y[v3_fx.eval_mask] = 0

    # Inject a subtle P4A TP-coupled weak-leak pulse (~+0.65C around tau=5..11 while blowdown pressure sweeps),
    # large enough for aligned TP-link (res ~0.05C -> z > 10) yet moderate compared to primary fit spread,
    # plus a short 2s pressure-aligned thermal bump to verify lag negative control degradation.
    tp_cluster = [eval_base + 5, eval_base + 6]
    for c_i in tp_cluster:
        mk = int(starts[c_i]) + 600
        y[c_i] = 1
        ref_t = float(np.nanmedian(temp[mk - 30 : mk]))
        temp[mk : mk + 5] = ref_t + rng.normal(0.0, 0.015, 5)
        temp[mk + 5 : mk + 10] = ref_t + np.array([0.55, 0.72, 0.85, 0.75, 0.58]) + rng.normal(0.0, 0.01, 5)
        temp[mk + 10 : mk + 21] = ref_t + rng.normal(0.0, 0.015, 11)
        pressure[mk : mk + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.015, 15)

    # Localized pulse strictly at tau=6..8 only (3 consecutive fresh points):
    # aligned 3pt catches tau=6,7,8 -> peak at 8; lag_neg_control lags by 1 step and catches tau=7,8,9 (one at baseline)!
    pos_pulse = eval_base + 12
    mk_p = int(starts[pos_pulse]) + 600
    y[pos_pulse] = 1
    ref_tp = float(np.nanmedian(temp[mk_p - 30 : mk_p]))
    temp[mk_p : mk_p + 21] = ref_tp + rng.normal(0.0, 0.01, 21)
    temp[mk_p + 6 : mk_p + 9] = ref_tp + np.array([0.65, 0.80, 0.70])
    pressure[mk_p : mk_p + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.01, 15)

    # Held-temp / <3 fresh TP cycle that must cleanly fall back to primary in W_merged_joint.
    pos_fb = eval_base + 18
    mk_fb = int(starts[pos_fb]) + 600
    temp[mk_fb + 2 : mk_fb + 21] = float(temp[mk_fb + 1])

    eps = float(use_core["stages"]["value_change_eps"])
    fresh_t = _detect_value_change_fresh(temp, eps)
    tel_new = MachineTelemetry(
        machine=state_key,
        starts=starts,
        cycle_idx=tel_src.cycle_idx.copy(),
        y=y,
        days=tel_src.days.copy(),
        dates=tel_src.dates.copy(),
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh_t,
        valve=tel_src.valve.copy() if tel_src.valve is not None else None,
        valve_source=tel_src.valve_source,
        temp_source_type="held_1hz_export",
        epoch_sec=tel_src.epoch_sec,
    )
    blind_tel, label_store = split_telemetry_and_labels_v3(tel_new, state_key, use_core)
    fit_ref = fit_transfer_reference_v3(blind_tel, v3_fx.fit_mask, use_core, state_key=state_key)
    fit_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fit_ref, use_core, state_key=state_key, cycle_mask=v3_fx.fit_mask, split_role="fit", include_observations=True)
    )
    cal_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fit_ref, use_core, state_key=state_key, cycle_mask=v3_fx.cal_mask, split_role="cal", include_observations=True)
    )
    eval_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fit_ref, use_core, state_key=state_key, cycle_mask=v3_fx.eval_mask, split_role="eval", include_observations=True)
    )
    return {
        "fit_input": fit_in,
        "cal_input": cal_in,
        "eval_input": eval_in,
        "label_store": label_store,
        "tp_cluster_cids": [int(tel_new.cycle_idx[p]) for p in tp_cluster],
        "pulse_cid": int(tel_new.cycle_idx[pos_pulse]),
        "fallback_cid": int(tel_new.cycle_idx[pos_fb]),
    }


class TestWeakLeakV4(unittest.TestCase):
    """Contract, isolation, feature physics, 5-way H, Z 2-overlay, and counterexample audit tests."""

    def test_contract_ast_isolation_and_config_parity(self) -> None:
        files_to_check = [
            ROOT_DIR / "src" / "capsule_leak_pred" / "features" / "weak_leak_v4.py",
            ROOT_DIR / "src" / "capsule_leak_pred" / "models" / "weak_leak_v4.py",
            ROOT_DIR / "configs" / "weak_leak_v4.yaml",
        ]
        machine_id_pattern = re.compile(r"\bCU[0-9A-Za-z]+\b")
        for fpath in files_to_check:
            txt = fpath.read_text(encoding="utf-8")
            self.assertIsNone(
                machine_id_pattern.search(txt),
                msg=f"Forbidden machine identifier found in {fpath}",
            )
            if fpath.suffix == ".py":
                tree = ast.parse(txt, filename=str(fpath))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            leaf = alias.name.split(".")[-1]
                            self.assertNotIn(top, FORBIDDEN_IMPORTS)
                            self.assertNotIn(leaf, FORBIDDEN_IMPORTS)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        parts = set(node.module.split("."))
                        self.assertFalse(parts & FORBIDDEN_IMPORTS, msg=f"Forbidden import in {fpath}: {node.module}")

        cfg_yaml = load_weak_leak_v4_config()
        with (ROOT_DIR / "configs" / "transfer_v4.yaml").open("r", encoding="utf-8") as fh:
            full_tr_yaml = yaml.safe_load(fh)
        tr_yaml = full_tr_yaml["weak_leak_v4"]
        f0_yaml = full_tr_yaml["f0_contract"]
        m_cfg = cfg_yaml["model"]
        self.assertEqual(int(m_cfg["p4a_max_tau_s"]), int(tr_yaml["p4a_max_tau_s"]))
        self.assertAlmostEqual(float(m_cfg["pressure_drop_bin_width"]), float(tr_yaml["pressure_drop_bin_width"]))
        self.assertEqual(int(m_cfg["min_ref_cycles_per_bin"]), int(tr_yaml["min_ref_cycles_per_bin"]))
        self.assertEqual(int(m_cfg["min_consecutive_fresh_points"]), int(tr_yaml["min_consecutive_fresh_points"]))
        self.assertAlmostEqual(float(m_cfg["resolution_min_floor"]), float(f0_yaml["resolution_min_floor"]))
        self.assertAlmostEqual(float(m_cfg["joint_recalibration_alpha"]), float(tr_yaml["joint_recalibration_alpha"]))
        self.assertEqual(int(m_cfg["min_cal_rank_n"]), int(tr_yaml["min_cal_rank_n"]))

        model = make_weak_leak_model_v4()
        self.assertIsInstance(model, WeakLeakProtocolV4)
        self.assertIsInstance(model, CausalScorerV3)
        self.assertEqual([c.config_id for c in model.list_configs()], ["P4A_TP_link_3pt", "P4A_TP_link_lag_neg_ctrl"])

    def test_tp_bin_reference_sparse_masking_held_exclusion_and_unload_cutoff(self) -> None:
        fx = make_weak_leak_counterexample_fixture_v4(seed=42)
        ref = fit_p4a_tp_bin_reference_v4(
            fx.fit_input,
            max_tau_s=20,
            press_bin_width=0.1,
            min_bin_cycles=10,
            resolution_min_floor=0.05,
        )
        self.assertTrue(ref.applicable)
        self.assertGreaterEqual(ref.temp_resolution_eps, 0.05)
        sparse_mask = ref.support_cycles < 10
        self.assertTrue(np.any(sparse_mask))
        self.assertTrue(np.all(np.isnan(ref.median_dt[sparse_mask])))
        self.assertTrue(np.all(np.isnan(ref.mad_dt[sparse_mask])))

        # < 10 cycles must make reference not applicable and produce unscorable frames cleanly.
        ref_small = fit_p4a_tp_bin_reference_v4(fx.fit_input.truncate_before_cycle(8), min_bin_cycles=10)
        self.assertFalse(ref_small.applicable)
        bundle_small = extract_p4a_tp_link_features_v4(fx.eval_input, ref_small)
        self.assertFalse(np.any(bundle_small.scorable_mask))

        # Standard feature extraction: check held/lt3, outage, and lag negative control behavior.
        bundle_std = extract_p4a_tp_link_features_v4(fx.eval_input, ref, lag_neg_control=False)
        bundle_lag = extract_p4a_tp_link_features_v4(fx.eval_input, ref, lag_neg_control=True)

        cids = fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        idx_lt3 = int(np.flatnonzero(cids == fx.lt3_fresh_tp_cid)[0])
        idx_pout = int(np.flatnonzero(cids == fx.pressure_outage_cid)[0])
        idx_vac = int(np.flatnonzero(cids == fx.early_vacuum_cid)[0])
        idx_sep = int(np.flatnonzero(cids == fx.separable_cluster_cids[0])[0])

        self.assertFalse(np.any(bundle_std.scorable_mask[idx_lt3]))
        self.assertFalse(np.any(bundle_std.scorable_mask[idx_pout]))
        # After unload cutoff points in early_vacuum cycle must not be scorable.
        bu_vac = fx.eval_input.curves.before_unload_mask[idx_vac, : bundle_std.offsets_s.size]
        self.assertFalse(np.any(bundle_std.scorable_mask[idx_vac] & (~bu_vac)))
        # Separable cycle must produce high running_max score and lag control must start >= 1 step later.
        self.assertTrue(np.any(bundle_std.scorable_mask[idx_sep]))
        self.assertGreater(float(np.nanmax(bundle_std.running_max_matrix[idx_sep])), 10.0)
        first_std_tau = int(bundle_std.offsets_s[np.flatnonzero(bundle_std.scorable_mask[idx_sep])[0]])
        first_lag_tau = int(bundle_lag.offsets_s[np.flatnonzero(bundle_lag.scorable_mask[idx_sep])[0]])
        self.assertGreater(first_lag_tau, first_std_tau)

    def test_v4_prefix_arrival_stranger_and_future_label_invariances(self) -> None:
        fx = make_transfer_v4_mini_fixture(state_key="SYN_INV_V4", n_fit=24, n_cal=24, n_eval=64, seed=77)
        model = make_weak_leak_model_v4()
        cfgs = model.list_configs()
        for cfg in cfgs:
            fit_res = model.fit(fx.fit_input, cfg, seed=77)
            scores_full = model.score(fx.eval_input, fit_res)
            validate_v4_score_frame(scores_full, fx.eval_input, cfg)

            pref_res = verify_v4_prefix_invariance(
                model,
                cfg,
                fit_res,
                fx.eval_input,
                cutoffs=(0, 5, 10, 15, 20, 25, 30),
            )
            self.assertTrue(pref_res["passed"], msg=f"Prefix invariance failed for {cfg.config_id}: {pref_res}")

            # Verify arrival-clock truncation invariance as well.
            t_cut = float(fx.eval_input.cycles["anchor_sec"].iloc[5]) + 10.0
            trunc_arr_in = fx.eval_input.truncate_at_arrival_time(t_cut)
            scores_arr = model.score(trunc_arr_in, fit_res)
            validate_v4_score_frame(scores_arr, trunc_arr_in, cfg)
            sc_full = scores_full[scores_full["scorable"] & (scores_full["evidence_time"] <= t_cut + 1e-9)]
            sc_sub = scores_arr[scores_arr["scorable"]]
            self.assertEqual(len(sc_full), len(sc_sub))
            self.assertTrue(np.allclose(sc_full["raw_score"].to_numpy(), sc_sub["raw_score"].to_numpy(), atol=1e-10))

        # Stranger ID and future-batch/label-permutation invariance via Step-1 BaselineG1PolicyAdapterV4.
        policy = BaselineG1PolicyAdapterV4()
        p_spec = policy.list_specs()[0]
        std_cfg = cfgs[0]
        stranger_res = verify_v4_stranger_id_invariance(
            fx.eval_input,
            model,
            std_cfg,
            policy,
            p_spec,
            scenario="H",
            seed=77,
        )
        self.assertTrue(stranger_res["passed"], msg=f"Stranger ID invariance failed: {stranger_res}")

        fl_res = verify_v4_future_and_label_invariance(fx, model, std_cfg, policy, p_spec, seed=77)
        self.assertTrue(fl_res["passed"], msg=f"Future/label invariance failed: {fl_res}")

    def test_evaluate_weak_leak_5way_and_min_cal_rank_guard(self) -> None:
        h5 = _make_weak_leak_large_cal_inputs(n_fit=24, n_cal=202, n_eval=64, seed=101)
        fit_in = h5["fit_input"]
        cal_in = h5["cal_input"]
        eval_in = h5["eval_input"]

        # Primary route A_rt baseline.
        rt = RealTimeRouteAModelV3()
        rt_cfg = rt.list_configs()[0]
        rt_fit = rt.fit(fit_in, rt_cfg, seed=101)
        p_fit_df = rt.score(fit_in, rt_fit)
        p_cal_df = rt.score(cal_in, rt_fit)
        p_eval_df = rt.score(eval_in, rt_fit)

        tp_model = make_weak_leak_model_v4()
        tp_cfg = tp_model.list_configs()[0]
        tp_fit = tp_model.fit(fit_in, tp_cfg, seed=101)

        res = evaluate_weak_leak_5way_v4(
            p_fit_df,
            p_cal_df,
            p_eval_df,
            fit_in,
            cal_in,
            eval_in,
            tp_fit,
            alpha=0.005,
            min_cal_rank_n=199,
            seed=101,
        )
        self.assertTrue(res.fit_applicable)
        self.assertTrue(res.joint_ready)
        self.assertTrue(math.isfinite(res.joint_threshold))
        self.assertEqual(set(res.decisions_by_arm.keys()), set(WEAK_LEAK_5WAY_IDS_V4))
        self.assertEqual(set(res.scores_by_arm.keys()), set(WEAK_LEAK_5WAY_IDS_V4))

        for arm_id in WEAK_LEAK_5WAY_IDS_V4:
            dec = res.decisions_by_arm[arm_id]
            sc_df = res.scores_by_arm[arm_id]
            validate_v4_cycle_decisions(dec, eval_in)
            validate_v4_score_frame(
                sc_df,
                eval_in,
                RouteConfigSpec(
                    route=dec.route,
                    config_id=dec.config_id,
                    input_group="P4A_TP_5way",
                    is_default_start=False,
                    complexity_dim=4,
                ),
                require_all_cycles=True,
            )

        # W_branch_off_same_thr must share the exact joint_threshold with W_merged_joint.
        dec_joint = res.decisions_by_arm["W_merged_joint"]
        dec_off = res.decisions_by_arm["W_branch_off_same_thr"]
        dec_tp = res.decisions_by_arm["W_tp_only"]
        dec_lag = res.decisions_by_arm["W_causal_lag_neg_ctrl"]
        self.assertTrue(np.allclose(dec_joint.thresholds, dec_off.thresholds, equal_nan=True))

        # TP cluster cycles must trigger under W_merged_joint & W_tp_only.
        cids = eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        for cid in h5["tp_cluster_cids"]:
            idx = int(np.flatnonzero(cids == cid)[0])
            self.assertTrue(bool(dec_joint.alarm[idx]))
            self.assertTrue(bool(dec_tp.alarm[idx]))

        # On short localized 3-point TP pulse, W_merged_joint scores strictly higher / catches better than lag neg ctrl.
        idx_pulse = int(np.flatnonzero(cids == h5["pulse_cid"])[0])
        self.assertGreater(
            float(dec_joint.max_score[idx_pulse]),
            float(dec_lag.max_score[idx_pulse]),
        )

        # Fallback cycle (<3 fresh TP points) must fail in W_tp_only yet succeed as fallback_scorable in W_merged_joint.
        idx_fb = int(np.flatnonzero(cids == h5["fallback_cid"])[0])
        self.assertFalse(bool(dec_tp.scorable[idx_fb]))
        self.assertTrue(bool(dec_joint.scorable[idx_fb]))
        self.assertTrue(bool(dec_joint.fallback_used[idx_fb]))
        self.assertEqual(str(dec_joint.scorable_status[idx_fb]), "fallback_scorable")
        self.assertTrue(bool(str(dec_joint.unscorable_reason[idx_fb]).strip()))

        # Rank guard check: cal_n < 199 must disable calibration ready/alarm across all arms.
        short_cal_in = cal_in.truncate_before_cycle(100)
        short_p_cal = p_cal_df[p_cal_df["cycle_idx"].isin(short_cal_in.cycles["cycle_idx"])]
        res_short = evaluate_weak_leak_5way_v4(
            p_fit_df,
            short_p_cal,
            p_eval_df,
            fit_in,
            short_cal_in,
            eval_in,
            tp_fit,
            alpha=0.005,
            min_cal_rank_n=199,
            seed=101,
        )
        self.assertFalse(res_short.joint_ready)
        self.assertTrue(math.isnan(res_short.joint_threshold))
        for arm_id in WEAK_LEAK_5WAY_IDS_V4:
            d_s = res_short.decisions_by_arm[arm_id]
            self.assertFalse(np.any(d_s.ready))
            self.assertFalse(np.any(d_s.alarm))
            self.assertTrue(np.all(d_s.scorable_status == "waiting"))

    def test_evaluate_weak_leak_z_overlays_on_f1_synthetic_world(self) -> None:
        world = make_f1_synthetic_world_v4(seed=42, n_fit=24, n_cal=202, n_eval=64)
        rt = RealTimeRouteAModelV3()
        rt_cfg = rt.list_configs()[0]
        fpca = FPCAR20FallbackScorerV3(world.core_cfg)
        fpca_cfg = fpca.list_configs()[0]

        p_src_fit_scores = []
        p_src_cal_scores = []
        f_src_fit_scores = []
        f_src_cal_scores = []
        for sf_in, sc_in in zip(world.source_fit_inputs, world.source_cal_inputs, strict=True):
            rf = rt.fit(sf_in, rt_cfg, seed=42)
            p_src_fit_scores.append(rt.score(sf_in, rf))
            p_src_cal_scores.append(rt.score(sc_in, rf))

            ff = fpca.fit(sf_in, fpca_cfg, seed=42)
            f_src_fit_scores.append(fpca.score(sf_in, ff))
            f_src_cal_scores.append(fpca.score(sc_in, ff))

        rt_prior_fit = rt.fit(world.source_fit_inputs[0], rt_cfg, seed=42)
        p_tgt_eval = rt.score(world.target_z_input, rt_prior_fit)
        fpca_prior_fit = fpca.fit(world.source_fit_inputs[0], fpca_cfg, seed=42)
        f_tgt_eval = fpca.score(world.target_z_input, fpca_prior_fit)

        z_res = evaluate_weak_leak_z_overlays_v4(
            p_src_fit_scores,
            p_src_cal_scores,
            p_tgt_eval,
            f_src_fit_scores,
            f_src_cal_scores,
            f_tgt_eval,
            world.source_fit_inputs,
            world.source_cal_inputs,
            world.target_z_input,
            alpha=0.005,
            min_cal_rank_n=199,
            seed=42,
        )
        self.assertIsInstance(z_res, WeakLeakZOverlayResultV4)
        self.assertEqual(z_res.arms, WEAK_LEAK_Z_OVERLAY_IDS_V4)
        self.assertFalse(z_res.diagnostics["fpca_fallback_to_primary"])
        # SYN_TGT matches SYN_SRC1 (index 0) cleanly over shifted sparse SYN_SRC2 (index 1).
        matched = np.asarray(z_res.diagnostics["matched_source_idx_by_cycle"], dtype=np.int64)
        self.assertGreaterEqual(float(np.mean(matched == 0)), 0.8)

        for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4:
            dec = z_res.decisions_by_arm[arm_id]
            sc_df = z_res.scores_by_arm[arm_id]
            validate_v4_cycle_decisions(dec, world.target_z_input)
            validate_v4_score_frame(
                sc_df,
                world.target_z_input,
                RouteConfigSpec(
                    route=dec.route,
                    config_id=dec.config_id,
                    input_group="P4A_TP_Z_overlay",
                    is_default_start=False,
                    complexity_dim=4,
                ),
                require_all_cycles=True,
            )

        # Future target-cycle deletion invariance on Z overlays.
        k = 20
        tgt_pref = world.target_z_input.truncate_before_cycle(k)
        cids_pref = tgt_pref.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        p_tgt_pref = p_tgt_eval[p_tgt_eval["cycle_idx"].isin(cids_pref)].reset_index(drop=True)
        f_tgt_pref = f_tgt_eval[f_tgt_eval["cycle_idx"].isin(cids_pref)].reset_index(drop=True)
        z_pref = evaluate_weak_leak_z_overlays_v4(
            p_src_fit_scores,
            p_src_cal_scores,
            p_tgt_pref,
            f_src_fit_scores,
            f_src_cal_scores,
            f_tgt_pref,
            world.source_fit_inputs,
            world.source_cal_inputs,
            tgt_pref,
            alpha=0.005,
            min_cal_rank_n=199,
            seed=42,
        )
        for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4:
            d_full = z_res.decisions_by_arm[arm_id]
            d_sub = z_pref.decisions_by_arm[arm_id]
            self.assertTrue(np.array_equal(d_full.alarm[:k], d_sub.alarm))
            self.assertTrue(np.allclose(d_full.max_score[:k], d_sub.max_score, equal_nan=True))
            self.assertTrue(np.allclose(d_full.thresholds[:k], d_sub.thresholds, equal_nan=True))

    def test_z_parent_context_fallback_preserves_parent_and_blocks_unscorable_gain(self) -> None:
        world = make_f1_synthetic_world_v4(seed=42, n_fit=24, n_cal=202, n_eval=64)
        rt = RealTimeRouteAModelV3()
        rt_cfg = rt.list_configs()[0]
        p_src_fit_scores = []
        p_src_cal_scores = []
        for sf_in, sc_in in zip(world.source_fit_inputs, world.source_cal_inputs, strict=True):
            rf = rt.fit(sf_in, rt_cfg, seed=42)
            p_src_fit_scores.append(rt.score(sf_in, rf))
            p_src_cal_scores.append(rt.score(sc_in, rf))
        rt_prior_fit = rt.fit(world.source_fit_inputs[0], rt_cfg, seed=42)
        p_tgt_eval = rt.score(world.target_z_input, rt_prior_fit)

        # A pre-existing synthetic replay supplies parent-shaped decisions and per-time scores.
        legacy = evaluate_weak_leak_z_overlays_v4(
            p_src_fit_scores,
            p_src_cal_scores,
            p_tgt_eval,
            None,
            None,
            None,
            world.source_fit_inputs,
            world.source_cal_inputs,
            world.target_z_input,
            min_cal_rank_n=199,
            seed=42,
        )
        matched = np.asarray(legacy.diagnostics["matched_source_idx_by_cycle"], dtype=np.int64)
        target_cids = world.target_z_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        switch_cid = int(np.max(target_cids)) + 1
        parent_contexts = {
            arm_id: {
                "parent_id": f"synthetic_{arm_id}",
                "parent_decisions": legacy.decisions_by_arm[arm_id],
                "parent_eval_scores": legacy.scores_by_arm[arm_id],
                "parent_fit_inputs": world.source_fit_inputs,
                "parent_cal_inputs": world.source_cal_inputs,
                "parent_fit_scores": p_src_fit_scores,
                "parent_cal_scores": p_src_cal_scores,
                "parent_switch_cycle_idx": switch_cid,
                "parent_source_idx_by_cycle": matched if arm_id == "Z_R1_R2_plus_TP" else np.full(len(target_cids), -1),
            }
            for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4
        }
        tp_model = make_weak_leak_model_v4()
        tp_fit = tp_model.fit_from_sources(world.source_fit_inputs, tp_model.list_configs()[0], seed=42)

        # Insufficient joint calibration must copy the parent's per-cycle result exactly.
        fallback = evaluate_weak_leak_z_overlays_v4(
            p_src_fit_scores,
            p_src_cal_scores,
            p_tgt_eval,
            None,
            None,
            None,
            world.source_fit_inputs,
            world.source_cal_inputs,
            world.target_z_input,
            tp_source_fit_result=tp_fit,
            z_parent_contexts=parent_contexts,
            min_cal_rank_n=10_000,
            seed=42,
        )
        for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4:
            parent = legacy.decisions_by_arm[arm_id]
            got = fallback.decisions_by_arm[arm_id]
            for attr in (
                "cycle_idx", "scorable", "ready", "alarm", "max_score", "thresholds",
                "first_alarm_evidence_time_s", "fallback_used", "ref_versions", "ref_accept_times",
            ):
                np.testing.assert_array_equal(getattr(got, attr), getattr(parent, attr))
            diag = fallback.diagnostics["tp_availability_by_arm"][arm_id]
            self.assertEqual(diag["tp_overlay_scorable_cycle_n"], 0)
            self.assertEqual(diag["parent_fallback_cycle_n"], world.target_z_input.n_cycles)
            self.assertIn("insufficient_joint_cal_n", diag["unavailable_reason"])
            self.assertIn("tp_source_fit_scorable_n", diag)
            self.assertIn("tp_source_cal_scorable_n", diag)

        # Even when TP itself has scores, an unscorable parent cycle cannot become a TP-only gain.
        no_score_parent_df = p_tgt_eval.copy()
        no_score_parent_df["scorable"] = False
        no_score_parent_df["raw_score"] = np.nan
        no_score_parent_df["norm_score"] = np.nan
        parent_cfg = RouteConfigSpec(
            route="P4A_TP_V4",
            config_id="synthetic_unscorable_parent",
            input_group="P4A_TP_Z_overlay",
            is_default_start=False,
            complexity_dim=4,
        )
        parent_dec = _build_cycle_decision_v4(
            no_score_parent_df,
            world.target_z_input,
            parent_cfg,
            policy_id="synthetic_parent",
            scenario="Z",
            thresholds_by_cycle=np.full(len(target_cids), np.nan),
            ready_by_cycle=np.zeros(len(target_cids), dtype=bool),
            ref_modes_by_cycle=["waiting"] * len(target_cids),
            ref_versions_by_cycle=["synthetic_parent"] * len(target_cids),
            ref_accept_by_cycle=np.full(len(target_cids), np.nan),
            segment_tags_by_cycle=["waiting"] * len(target_cids),
            regime_prompts_by_cycle=["normal"] * len(target_cids),
            not_ready_reasons_by_cycle=["parent_unscorable"] * len(target_cids),
        )
        no_score_contexts = {
            arm_id: {
                **parent_contexts[arm_id],
                "parent_decisions": parent_dec,
                "parent_eval_scores": no_score_parent_df,
            }
            for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4
        }
        no_gain = evaluate_weak_leak_z_overlays_v4(
            p_src_fit_scores,
            p_src_cal_scores,
            p_tgt_eval,
            None,
            None,
            None,
            world.source_fit_inputs,
            world.source_cal_inputs,
            world.target_z_input,
            tp_source_fit_result=tp_fit,
            z_parent_contexts=no_score_contexts,
            min_cal_rank_n=199,
            seed=42,
        )
        for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4:
            dec = no_gain.decisions_by_arm[arm_id]
            self.assertFalse(np.any(dec.scorable))
            self.assertFalse(np.any(dec.alarm))
            diag = no_gain.diagnostics["tp_availability_by_arm"][arm_id]
            self.assertEqual(diag["tp_overlay_scorable_cycle_n"], 0)

    def test_audit_physical_counterexample_v4_separable_vs_stop(self) -> None:
        fx = make_weak_leak_counterexample_fixture_v4(seed=42)
        model = make_weak_leak_model_v4()
        tp_cfg = model.list_configs()[0]
        tp_fit = model.fit(fx.fit_input, tp_cfg, seed=42)
        tp_scores = model.score(fx.eval_input, tp_fit)

        # Case 1: Auditing separable cluster + mechanical gap cycles must NOT trigger inseparable flat stop.
        audit_sep = audit_physical_counterexample_v4(
            fx.eval_input,
            tp_scores,
            tp_fit,
            suspect_cycle_idx=fx.separable_cluster_cids,
        )
        self.assertTrue(audit_sep.separable)
        self.assertFalse(audit_sep.stop_triggered)
        self.assertEqual(audit_sep.flat_temp_zero_rise_count, 0)
        self.assertGreaterEqual(audit_sep.thermal_inertia_lag_count, 1)
        self.assertGreaterEqual(audit_sep.pressure_outage_count, 1)
        self.assertGreaterEqual(audit_sep.lt3_fresh_tp_count, 1)
        self.assertGreaterEqual(audit_sep.early_vacuum_count, 1)

        # Case 2: Including inseparable flat-temp cycle triggers immediate stop & non-empty missing_evidence.
        all_suspect = fx.separable_cluster_cids + [
            fx.inseparable_flat_cid,
            fx.thermal_lag_gt20_cid,
            fx.pressure_outage_cid,
            fx.lt3_fresh_tp_cid,
            fx.early_vacuum_cid,
        ]
        audit_stop = audit_physical_counterexample_v4(
            fx.eval_input,
            tp_scores,
            tp_fit,
            suspect_cycle_idx=all_suspect,
        )
        self.assertFalse(audit_stop.separable, msg=f"audit_stop reason={audit_stop.reason}, rows={audit_stop.summary_df.to_dict('records')}")
        self.assertTrue(audit_stop.stop_triggered)
        self.assertEqual(audit_stop.flat_temp_zero_rise_count, 1)
        self.assertGreaterEqual(len(audit_stop.missing_evidence), 1)
        self.assertIn("flat_temp_zero_rise_with_normal_tp_drop", audit_stop.failure_categories)

        cat_map = dict(
            zip(
                audit_stop.summary_df["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                audit_stop.summary_df["category"].astype(str).tolist(),
                strict=True,
            )
        )
        self.assertEqual(cat_map[fx.inseparable_flat_cid], "flat_temp_zero_rise_inseparable")
        self.assertEqual(cat_map[fx.thermal_lag_gt20_cid], "thermal_inertia_lag_gt20s")
        self.assertEqual(cat_map[fx.pressure_outage_cid], "pressure_outage")
        self.assertEqual(cat_map[fx.lt3_fresh_tp_cid], "lt3_fresh_tp")
        self.assertEqual(cat_map[fx.early_vacuum_cid], "early_vacuum")


if __name__ == "__main__":
    unittest.main()
