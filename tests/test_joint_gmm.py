"""Unit and regression tests for Route C (GMM / GMR) operating-regime models."""

from __future__ import annotations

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

from capsule_leak_pred.features.joint_inputs import (
    OPTIONAL_SCORE_COLUMNS,
    PER_TIME_SCORE_COLUMNS,
    THERMAL_STATE_FEATURE_COLS,
    JointInputBundle,
    JointRouteModel,
    make_minimal_joint_fixture,
    validate_per_time_scores,
)
from capsule_leak_pred.models.joint_gmm import JointGMMModel, _log_norm_sf, make_model


def _make_two_regime_bundle(
    *,
    n_per_regime: int = 20,
    seed: int = 101,
    split_role: str = "fit",
) -> JointInputBundle:
    """Build a synthetic JointInputBundle with two cleanly separated X-Y regimes."""
    base_fx = make_minimal_joint_fixture(
        machine="CU109",
        n_fit=max(12, 2 * n_per_regime),
        n_cal=10,
        n_eval=15,
        valve_active=True,
        seed=seed,
    )
    template = base_fx.fit_bundle
    n_total = 2 * n_per_regime
    rng = np.random.default_rng(seed)

    # Repeat template rows cleanly and overwrite covariates and P4A temp_rise curves.
    idx_rep = np.arange(n_total, dtype=np.int64) % template.n_cycles
    bundle = template.subset(idx_rep, split_role=split_role, fold_id=0)

    df = bundle.cycles.copy()
    df["cycle_idx"] = np.arange(n_total, dtype=np.int64)
    df["start_sec"] = 1000 + np.arange(n_total, dtype=np.int64) * 900
    df["anchor_valid"] = True
    df["anchor_sec"] = df["start_sec"].to_numpy(dtype=np.float64) + 600.0
    df["anchor_reason"] = ""

    regime = np.concatenate([np.zeros(n_per_regime, dtype=np.int64), np.ones(n_per_regime, dtype=np.int64)])
    df["p0_restart_flag"] = regime.astype(np.float64)
    df["p1_pressurize_dur_s"] = np.where(regime == 0, 26.0, 42.0) + rng.normal(0.0, 0.5, n_total)
    df["p1_plateau_pressure_bar"] = np.where(regime == 0, 16.0, 17.5) + rng.normal(0.0, 0.08, n_total)
    df["p3b_hold_pressure_bar"] = np.where(regime == 0, 11.0, 12.2) + rng.normal(0.0, 0.08, n_total)
    df["p3b_hold_valve_pct"] = np.where(regime == 0, 2.0, 4.5) + rng.normal(0.0, 0.1, n_total)
    df["p0_init_temp_c"] = np.where(regime == 0, 35.0, 42.0) + rng.normal(0.0, 0.15, n_total)
    df["p3b_pre_temp_at_t0_c"] = np.where(regime == 0, 35.0, 42.0) + rng.normal(0.0, 0.15, n_total)
    df["p3b_pre_slope_at_t0_c"] = np.where(regime == 0, 0.0, 1.2) + rng.normal(0.0, 0.1, n_total)

    curves = bundle.curves
    t_len = curves.temp_rise.shape[1]
    y_curves = np.where(regime[:, None] == 0, 0.0, 5.0) + rng.normal(0.0, 0.15, (n_total, t_len))
    curves.temp_rise[:] = y_curves
    curves.temp_raw[:] = 35.0 + y_curves
    curves.temp_obs_mask[:] = True
    curves.temp_fresh_mask[:] = True
    curves.before_unload_mask[:, :24] = True
    curves.before_unload_mask[:, 24:] = False
    curves.late_gate_ok_mask[:, :21] = False
    curves.late_gate_ok_mask[:, 21:24] = True
    curves.late_gate_ok_mask[:, 24:] = False

    return JointInputBundle(
        machine=bundle.machine,
        split_role=split_role,
        fold_id=0,
        cycles=df,
        curves=curves,
        fit_ref=bundle.fit_ref,
    )


class TestJointGMM(unittest.TestCase):
    def test_factory_protocol_dependencies_and_twelve_configs(self) -> None:
        model = make_model()
        self.assertIsInstance(model, JointGMMModel)
        self.assertIsInstance(model, JointRouteModel)
        self.assertEqual(model.route, "C")

        configs = model.list_configs()
        self.assertEqual(len(configs), 12)
        config_ids = [c.config_id for c in configs]
        self.assertEqual(len(set(config_ids)), 12)
        self.assertTrue(all(c.route == "C" for c in configs))
        self.assertTrue(all(not c.requires_valve_p4a and not c.requires_valve_p3b for c in configs))

        defaults = [c for c in configs if c.is_default_start]
        self.assertEqual(len(defaults), 1)
        self.assertEqual(defaults[0].input_group, "process")
        self.assertEqual(int(defaults[0].params["n_components"]), 1)
        self.assertEqual(str(defaults[0].params["mode"]), "gmr")

        combos = {
            (c.input_group, int(c.params["n_components"]), str(c.params["mode"]))
            for c in configs
        }
        expected = {
            (ig, k, mode)
            for ig in ("process", "process_thermal")
            for k in (1, 2, 3)
            for mode in ("gmr", "hard_group")
        }
        self.assertEqual(combos, expected)

        # Anti-circular-import and dependency check: no evaluation/sklearn/scipy imports.
        src_text = (SRC / "capsule_leak_pred" / "models" / "joint_gmm.py").read_text(encoding="utf-8")
        self.assertNotIn("capsule_leak_pred.evaluation", src_text)
        self.assertNotIn("import sklearn", src_text)
        self.assertNotIn("from sklearn", src_text)
        self.assertNotIn("import scipy", src_text)
        self.assertNotIn("from scipy", src_text)

    def test_log_norm_sf_accuracy_and_extreme_tail_stability(self) -> None:
        z_grid = np.array(
            [-15.0, -5.0, -3.51, -3.5, -3.49, -1.0, 0.0, 1.0, 3.49, 3.5, 3.51, 5.0, 10.0, 20.0],
            dtype=np.float64,
        )
        got = _log_norm_sf(z_grid)
        ref = np.array([math.log(0.5 * math.erfc(float(z) / math.sqrt(2.0))) for z in z_grid], dtype=np.float64)
        np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)

        extreme = _log_norm_sf(np.array([50.0, 200.0, np.nan], dtype=np.float64))
        self.assertTrue(np.isfinite(extreme[0]))
        self.assertTrue(np.isfinite(extreme[1]))
        self.assertLess(extreme[1], extreme[0])
        self.assertLess(extreme[0], got[-1])
        self.assertTrue(np.isnan(extreme[2]))

    def test_regime_weights_depend_only_on_x_and_no_lenient_switching(self) -> None:
        model = make_model()
        train_b = _make_two_regime_bundle(n_per_regime=24, seed=21, split_role="fit")
        eval_base = _make_two_regime_bundle(n_per_regime=4, seed=22, split_role="eval")

        target_ids = [
            "C_proc_k2_hard",
            "C_proc_k2_gmr",
            "C_proc_therm_k2_hard",
            "C_proc_therm_k2_gmr",
            "C_proc_therm_k3_gmr",
        ]
        cfg_map = {c.config_id: c for c in model.list_configs()}

        for cid in target_ids:
            cfg = cfg_map[cid]
            fit_res = model.fit(train_b, cfg, seed=42)
            self.assertTrue(fit_res.applicable, f"{cid} failed to fit: {fit_res.reason}")
            self.assertEqual(fit_res.status, "ok")

            w_orig = model.predict_regime_weights(eval_base, fit_res)
            sc_orig = model.score(eval_base, fit_res)
            validate_per_time_scores(sc_orig, eval_base, cfg)

            # Mutate Y wildly while holding X strictly fixed.
            for shift in (0.0, 5.0, 25.0, -8.0):
                eval_mut = eval_base.subset(np.arange(eval_base.n_cycles), split_role="eval")
                eval_mut.curves.temp_rise[:] = shift
                eval_mut.curves.temp_rise[:, :5] = np.nan
                eval_mut.curves.temp_obs_mask[:, :5] = False

                w_mut = model.predict_regime_weights(eval_mut, fit_res)
                sc_mut = model.score(eval_mut, fit_res)
                validate_per_time_scores(sc_mut, eval_mut, cfg)

                w_cols = [c for c in w_orig.columns if c.startswith("w_")]
                np.testing.assert_allclose(
                    w_orig[w_cols].to_numpy(dtype=np.float64),
                    w_mut[w_cols].to_numpy(dtype=np.float64),
                    atol=0.0,
                    rtol=0.0,
                )
                self.assertEqual(
                    w_orig["assigned_cluster"].tolist(),
                    w_mut["assigned_cluster"].tolist(),
                )
                self.assertEqual(
                    w_orig["low_density_fallback"].tolist(),
                    w_mut["low_density_fallback"].tolist(),
                )
                np.testing.assert_allclose(
                    w_orig["support_n"].to_numpy(dtype=np.float64),
                    w_mut["support_n"].to_numpy(dtype=np.float64),
                    atol=0.0,
                    rtol=0.0,
                )
                # Cycle-level support_n and fallback_used in score() must stay invariant to Y.
                orig_cyc = sc_orig.groupby("cycle_idx")[["support_n", "fallback_used"]].first()
                mut_cyc = sc_mut.groupby("cycle_idx")[["support_n", "fallback_used"]].first()
                np.testing.assert_allclose(orig_cyc["support_n"], mut_cyc["support_n"], atol=0.0, rtol=0.0)
                self.assertEqual(orig_cyc["fallback_used"].tolist(), mut_cyc["fallback_used"].tolist())

            # Anti-lenient-switching test:
            # Cycle 0 has Regime A X (expects Y~0), Cycle 4 has Regime B X (expects Y~5).
            # Set BOTH to Y=+5.0: Cycle 0 must score strongly anomalous, Cycle 4 must stay normal!
            if cid in ("C_proc_k2_hard", "C_proc_k2_gmr", "C_proc_therm_k2_hard", "C_proc_therm_k2_gmr"):
                eval_probe = eval_base.subset(np.arange(eval_base.n_cycles), split_role="eval")
                eval_probe.curves.temp_rise[:] = 5.0
                sc_probe = model.score(eval_probe, fit_res)
                c0_score = float(sc_probe.loc[sc_probe["cycle_idx"] == 0, "raw_score"].median())
                c4_score = float(sc_probe.loc[sc_probe["cycle_idx"] == 4, "raw_score"].median())
                self.assertGreater(c0_score, c4_score + 2.0)

        # Upper-tail directionality check on fixed X: warming (+6 C) >> normal (0 C) > cooling (-4 C).
        cfg_gmr = cfg_map["C_proc_therm_k2_gmr"]
        fit_gmr = model.fit(train_b, cfg_gmr, seed=42)
        scores_by_y: list[float] = []
        for y_val in (-4.0, 0.0, 6.0):
            ev = eval_base.subset(np.array([0], dtype=np.int64), split_role="eval")
            ev.curves.temp_rise[:] = y_val
            df_s = model.score(ev, fit_gmr)
            scores_by_y.append(float(df_s.loc[df_s["scorable"], "raw_score"].mean()))
        self.assertLess(scores_by_y[0], scores_by_y[1])
        self.assertLess(scores_by_y[1], scores_by_y[2])
        self.assertGreater(scores_by_y[2], 5.0)

    def test_all_12_configs_across_active_inactive_and_sparse_fixtures(self) -> None:
        model = make_model()
        configs = model.list_configs()

        fixtures = [
            make_minimal_joint_fixture(machine="CU109", valve_active=True, sparse_temp=False, seed=42),
            make_minimal_joint_fixture(machine="CU119", valve_active=False, sparse_temp=False, seed=43),
            make_minimal_joint_fixture(machine="CU308", valve_active=True, sparse_temp=True, seed=44),
        ]
        for fx in fixtures:
            eval_cycles = fx.eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            broken_pos = int(np.flatnonzero(~fx.eval_bundle.cycles["anchor_valid"].to_numpy(dtype=bool))[0])
            broken_cid = int(eval_cycles[broken_pos])

            for cfg in configs:
                fit_res = model.fit(fx.fit_bundle, cfg, seed=42)
                self.assertTrue(fit_res.applicable, f"{fx.machine} {cfg.config_id}: {fit_res.reason}")
                self.assertEqual(fit_res.status, "ok")
                if not fx.fit_bundle.channel_availability.valve_active_p3b:
                    self.assertNotIn("p3b_hold_valve_pct", fit_res.state.active_x_cols)

                sc_df = model.score(fx.eval_bundle, fit_res)
                validate_per_time_scores(sc_df, fx.eval_bundle, cfg)
                for col in PER_TIME_SCORE_COLUMNS + OPTIONAL_SCORE_COLUMNS:
                    self.assertIn(col, sc_df.columns)

                # Unscorable broken-anchor cycle must remain explicitly represented.
                broken_rows = sc_df[sc_df["cycle_idx"] == broken_cid]
                self.assertEqual(len(broken_rows), 1)
                self.assertFalse(bool(broken_rows["scorable"].iloc[0]))
                self.assertTrue(str(broken_rows["reason"].iloc[0]).startswith("anchor:"))

                # Early leak cycles (ev1 and tire 4 of cluster) must exceed median normal score.
                if fx.machine == "CU109":
                    cyc_max = sc_df.groupby("cycle_idx")["raw_score"].max()
                    norm_cids = eval_cycles[fx.y_eval == 0]
                    norm_med = float(np.nanmedian(cyc_max.loc[norm_cids].to_numpy(dtype=np.float64)))
                    early_leak_cid = int(eval_cycles[10])  # ev1_pos = eval_start_pos + 10
                    self.assertGreater(float(cyc_max.loc[early_leak_cid]), norm_med + 2.0)

    def test_prefix_causality_invariance_and_p4b_unload_gating(self) -> None:
        model = make_model()
        fx = make_minimal_joint_fixture(
            machine="CU109",
            valve_active=True,
            bump_tau=24,
            p4b_warm_c=15.0,
            seed=42,
        )
        cfg_map = {c.config_id: c for c in model.list_configs()}

        for cid in ("C_proc_k2_hard", "C_proc_therm_k3_gmr"):
            cfg = cfg_map[cid]
            fit_res = model.fit(fx.fit_bundle, cfg, seed=42)
            self.assertTrue(fit_res.applicable)

            sc_full = model.score(fx.eval_bundle, fit_res)
            sc_trunc = model.score(fx.eval_bundle.truncate_p4a(15), fit_res)
            validate_per_time_scores(sc_trunc, fx.eval_bundle, cfg)

            # Every scorable timestamp <= 15 s must match bit-for-bit after truncating tau > 15.
            f_sub = sc_full[(sc_full["scorable"]) & (sc_full["rel_t0_s"] <= 15.0)].sort_values(
                ["cycle_idx", "rel_t0_s"]
            )
            t_sub = sc_trunc[(sc_trunc["scorable"]) & (sc_trunc["rel_t0_s"] <= 15.0)].sort_values(
                ["cycle_idx", "rel_t0_s"]
            )
            self.assertEqual(f_sub["cycle_idx"].tolist(), t_sub["cycle_idx"].tolist())
            self.assertEqual(f_sub["rel_t0_s"].tolist(), t_sub["rel_t0_s"].tolist())
            np.testing.assert_allclose(f_sub["raw_score"], t_sub["raw_score"], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(f_sub["support_n"], t_sub["support_n"], atol=1e-12, rtol=1e-12)
            self.assertEqual(f_sub["fallback_used"].tolist(), t_sub["fallback_used"].tolist())

            # Unload bump at tau=24 must prevent +15 C P4B warming at tau>=24 from inflating normal scores.
            sc_ok = sc_full[sc_full["scorable"]]
            self.assertTrue((sc_ok["rel_t0_s"] < 24.0).all())

    def test_low_density_fallback_and_missing_covariate_no_imputation(self) -> None:
        model = make_model()
        fx = make_minimal_joint_fixture(machine="CU109", valve_active=True, seed=42)
        cfg_map = {c.config_id: c for c in model.list_configs()}
        cfg_proc = cfg_map["C_proc_k2_gmr"]
        cfg_therm = cfg_map["C_proc_therm_k2_gmr"]

        fit_proc = model.fit(fx.fit_bundle, cfg_proc, seed=42)
        fit_therm = model.fit(fx.fit_bundle, cfg_therm, seed=42)
        self.assertTrue(fit_proc.applicable and fit_therm.applicable)

        ev = fx.eval_bundle.subset(np.arange(12, dtype=np.int64), split_role="eval")
        # Pick two valid anchored normal cycles: row 0 -> out-of-distribution X; row 1 -> missing thermal X.
        valid_rows = np.flatnonzero(ev.cycles["anchor_valid"].to_numpy(dtype=bool))
        ood_row = int(valid_rows[0])
        miss_row = int(valid_rows[1])
        ood_cid = int(ev.cycles.loc[ood_row, "cycle_idx"])
        miss_cid = int(ev.cycles.loc[miss_row, "cycle_idx"])

        ev.cycles.loc[ood_row, "p1_plateau_pressure_bar"] += 25.0
        ev.cycles.loc[miss_row, "p3b_pre_slope_at_t0_c"] = np.nan

        sc_proc = model.score(ev, fit_proc)
        sc_therm = model.score(ev, fit_therm)
        validate_per_time_scores(sc_proc, ev, cfg_proc)
        validate_per_time_scores(sc_therm, ev, cfg_therm)

        # Row ood_row triggers low-density fallback while still producing finite global scores.
        ood_rows = sc_therm[sc_therm["cycle_idx"] == ood_cid]
        self.assertTrue(bool(ood_rows["scorable"].all()))
        self.assertTrue(bool(ood_rows["fallback_used"].all()))

        # Row miss_row is still scorable by process-only config, and explicitly unscorable by thermal config.
        miss_proc_rows = sc_proc[sc_proc["cycle_idx"] == miss_cid]
        miss_therm_rows = sc_therm[sc_therm["cycle_idx"] == miss_cid]
        self.assertTrue(bool(miss_proc_rows["scorable"].all()))
        self.assertEqual(len(miss_therm_rows), 1)
        self.assertFalse(bool(miss_therm_rows["scorable"].iloc[0]))
        self.assertEqual(str(miss_therm_rows["reason"].iloc[0]), "missing_thermal_covariate")

    def test_degenerate_and_not_applicable_fit_guards(self) -> None:
        model = make_model()
        fx = make_minimal_joint_fixture(machine="CU109", valve_active=True, seed=42)
        cfg_map = {c.config_id: c for c in model.list_configs()}

        # 1. Empty fit bundle -> not_applicable.
        empty_fit = fx.fit_bundle.subset(np.zeros(fx.fit_bundle.n_cycles, dtype=bool), split_role="fit")
        res_empty = model.fit(empty_fit, cfg_map["C_proc_k1_gmr"], seed=42)
        self.assertFalse(res_empty.applicable)
        self.assertEqual(res_empty.status, "not_applicable")
        sc_empty = model.score(fx.eval_bundle, res_empty)
        validate_per_time_scores(sc_empty, fx.eval_bundle, cfg_map["C_proc_k1_gmr"])
        self.assertFalse(bool(sc_empty["scorable"].any()))

        # 2. All-constant covariates -> degenerate.
        const_fit = fx.fit_bundle.subset(np.arange(fx.fit_bundle.n_cycles, dtype=np.int64), split_role="fit")
        for col in const_fit.cycles.columns:
            if col.startswith("p0_") or col.startswith("p1_") or col.startswith("p3b_"):
                const_fit.cycles[col] = 1.0
        res_const = model.fit(const_fit, cfg_map["C_proc_k2_hard"], seed=42)
        self.assertFalse(res_const.applicable)
        self.assertEqual(res_const.status, "degenerate")
        sc_const = model.score(fx.eval_bundle, res_const)
        validate_per_time_scores(sc_const, fx.eval_bundle, cfg_map["C_proc_k2_hard"])

        # 3. Missing thermal covariates in process_thermal -> not_applicable (prevents duplicate of process).
        no_therm_fit = fx.fit_bundle.subset(np.arange(fx.fit_bundle.n_cycles, dtype=np.int64), split_role="fit")
        for col in THERMAL_STATE_FEATURE_COLS:
            no_therm_fit.cycles[col] = np.nan
        res_no_therm = model.fit(no_therm_fit, cfg_map["C_proc_therm_k1_gmr"], seed=42)
        self.assertFalse(res_no_therm.applicable)
        self.assertEqual(res_no_therm.status, "not_applicable")


if __name__ == "__main__":
    unittest.main()
