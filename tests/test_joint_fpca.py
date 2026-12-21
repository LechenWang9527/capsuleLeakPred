"""Unit and regression tests for Route D (FPCA) joint selection model."""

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

from capsule_leak_pred.features.joint_inputs import (
    JointInputBundle,
    JointRouteModel,
    MachineTelemetry,
    PER_TIME_SCORE_COLUMNS,
    RouteConfigSpec,
    extract_joint_bundle,
    make_minimal_joint_fixture,
    validate_per_time_scores,
)
from capsule_leak_pred.models.joint_fpca import JointFPCAModel, make_model


def _scorable_score_map(df: pd.DataFrame) -> dict[tuple[int, str, float], float]:
    """Map (cycle_idx, branch, rel_t0_s) -> raw_score for all scorable rows."""
    sc = df[df["scorable"].to_numpy(dtype=bool)]
    return {
        (int(row.cycle_idx), str(row.branch), float(row.rel_t0_s)): float(row.raw_score)
        for row in sc.itertuples(index=False)
    }


class TestJointFPCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = make_model()
        cls.dense_fx = make_minimal_joint_fixture(machine="CU109", seed=42)
        cls.sparse_fx = make_minimal_joint_fixture(machine="CU308", sparse_temp=True, seed=42)
        cls.configs = cls.model.list_configs()
        cls.cfg_by_id = {c.config_id: c for c in cls.configs}

    def test_no_evaluation_import_and_protocol_compliance(self) -> None:
        src_path = SRC / "capsule_leak_pred" / "models" / "joint_fpca.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.append(node.module)
        for mod in imported:
            self.assertNotIn("evaluation", mod)

        self.assertIsInstance(self.model, JointRouteModel)
        self.assertEqual(self.model.route, "D")

    def test_list_configs_search_space_and_default_start(self) -> None:
        self.assertEqual(len(self.configs), 12)
        ids = [c.config_id for c in self.configs]
        self.assertEqual(len(set(ids)), 12)

        combos = {
            (
                str(c.params["input_group"]),
                int(c.params["n_components"]),
                str(c.params["score_mode"]),
            )
            for c in self.configs
        }
        expected_combos = {
            (grp, k, mode)
            for grp in ("temp", "temp_pressure")
            for k in (1, 2, 3)
            for mode in ("upward_residual", "resid_score_joint")
        }
        self.assertEqual(combos, expected_combos)

        defaults = [c for c in self.configs if c.is_default_start]
        self.assertEqual(len(defaults), 1)
        d0 = defaults[0]
        self.assertEqual(d0.params["input_group"], "temp")
        self.assertEqual(d0.params["n_components"], 1)
        self.assertEqual(d0.params["score_mode"], "upward_residual")
        self.assertTrue(all(c.route == "D" for c in self.configs))

    def test_all_12_configs_fit_score_validate_and_detect_leak_on_dense_fixture(self) -> None:
        fx = self.dense_fx
        eval_cycles = fx.eval_bundle.cycles
        broken_mask = ~eval_cycles["anchor_valid"].to_numpy(dtype=bool)
        broken_cids = set(eval_cycles.loc[broken_mask, "cycle_idx"].to_numpy(dtype=np.int64).tolist())
        self.assertGreaterEqual(len(broken_cids), 1)

        ev1_cycle_idx = int(fx.telemetry.cycle_idx[np.flatnonzero(fx.is_first_tire_full & fx.eval_mask)[0]])
        normal_cids = set(
            eval_cycles.loc[
                (fx.y_eval == 0) & eval_cycles["anchor_valid"].to_numpy(dtype=bool), "cycle_idx"
            ]
            .to_numpy(dtype=np.int64)
            .tolist()
        )

        for cfg in self.configs:
            with self.subTest(config_id=cfg.config_id):
                fit_res = self.model.fit(fx.fit_bundle, cfg, seed=42)
                self.assertTrue(fit_res.applicable, msg=fit_res.reason)
                self.assertEqual(fit_res.status, "ok")

                scores_df = self.model.score(fx.eval_bundle, fit_res)
                validate_per_time_scores(scores_df, fx.eval_bundle, cfg, require_all_cycles=True)
                for col in PER_TIME_SCORE_COLUMNS:
                    self.assertIn(col, scores_df.columns)
                self.assertTrue(np.all(scores_df["is_applicable"].to_numpy(dtype=bool)))
                self.assertEqual(set(scores_df["branch"].unique()), {"fpca_p4a"})

                broken_rows = scores_df[scores_df["cycle_idx"].isin(broken_cids)]
                self.assertFalse(broken_rows.empty)
                self.assertFalse(np.any(broken_rows["scorable"].to_numpy(dtype=bool)))
                self.assertTrue(np.all(np.isnan(broken_rows["raw_score"].to_numpy(dtype=np.float64))))
                self.assertTrue(
                    all(str(r).startswith("anchor:") for r in broken_rows["reason"].tolist())
                )

                scorable_df = scores_df[scores_df["scorable"].to_numpy(dtype=bool)]
                cyc_max = scorable_df.groupby("cycle_idx")["raw_score"].max()
                ev1_max = float(cyc_max.loc[ev1_cycle_idx])
                norm_med = float(np.median([float(cyc_max.loc[cid]) for cid in normal_cids if cid in cyc_max.index]))
                self.assertGreater(ev1_max, norm_med + 3.0)

    def test_strict_causality_truncate_p4a_prefix_invariance(self) -> None:
        fx = self.dense_fx
        rep_ids = [
            "D_temp_pc1_upward",
            "D_temp_pc3_joint",
            "D_tp_pc2_upward",
            "D_tp_pc3_joint",
        ]
        for cid in rep_ids:
            cfg = self.cfg_by_id[cid]
            fit_res = self.model.fit(fx.fit_bundle, cfg, seed=42)
            self.assertTrue(fit_res.applicable)
            full_df = self.model.score(fx.eval_bundle, fit_res)
            full_map = _scorable_score_map(full_df)

            for cutoff in (0, 5, 10, 15, 20, 25):
                with self.subTest(config_id=cid, cutoff=cutoff):
                    trunc_bundle = fx.eval_bundle.truncate_p4a(cutoff)
                    trunc_df = self.model.score(trunc_bundle, fit_res)
                    validate_per_time_scores(trunc_df, trunc_bundle, cfg, require_all_cycles=True)
                    trunc_map = _scorable_score_map(trunc_df)

                    self.assertTrue(all(k[2] <= float(cutoff) for k in trunc_map))
                    expected_prefix = {k: v for k, v in full_map.items() if k[2] <= float(cutoff)}
                    self.assertEqual(set(trunc_map.keys()), set(expected_prefix.keys()))
                    for key, expected_val in expected_prefix.items():
                        self.assertAlmostEqual(trunc_map[key], expected_val, places=11)

    def test_strict_causality_corrupted_future_telemetry_invariance(self) -> None:
        fx = self.dense_fx
        tel = fx.telemetry
        eval_indices = np.flatnonzero(fx.eval_mask)

        for cid in ("D_temp_pc2_upward", "D_tp_pc3_joint"):
            cfg = self.cfg_by_id[cid]
            fit_res = self.model.fit(fx.fit_bundle, cfg, seed=42)
            full_df = self.model.score(fx.eval_bundle, fit_res)
            full_map = _scorable_score_map(full_df)

            for cutoff in (5, 10, 20):
                with self.subTest(config_id=cid, cutoff=cutoff):
                    corrupted_temp = tel.temp.copy()
                    corrupted_press = tel.pressure.copy()
                    corrupted_valve = tel.valve.copy() if tel.valve is not None else None
                    for pos in eval_indices:
                        if bool(fx.full_bundle.cycles.loc[pos, "anchor_valid"]):
                            mark = int(fx.full_bundle.cycles.loc[pos, "anchor_sec"])
                            next_s = int(tel.starts[pos + 1]) if pos + 1 < len(tel.starts) else len(corrupted_temp)
                            hi = min(len(corrupted_temp), next_s)
                            lo = min(hi, mark + cutoff + 1)
                            if lo < hi:
                                corrupted_temp[lo:hi] += 40.0
                                corrupted_press[lo:hi] += 8.0
                                if corrupted_valve is not None:
                                    corrupted_valve[lo:hi] = 50.0

                    corrupted_tel = MachineTelemetry(
                        machine=tel.machine,
                        starts=tel.starts,
                        cycle_idx=tel.cycle_idx,
                        y=tel.y,
                        days=tel.days,
                        dates=tel.dates,
                        pressure=corrupted_press,
                        temp=corrupted_temp,
                        temp_is_fresh=tel.temp_is_fresh.copy(),
                        valve=corrupted_valve,
                        valve_source=tel.valve_source,
                        temp_source_type=tel.temp_source_type,
                        epoch_sec=tel.epoch_sec,
                    )
                    trunc_bundle = extract_joint_bundle(
                        corrupted_tel,
                        fx.fit_ref,
                        fx.cfg,
                        cycle_mask=fx.eval_mask,
                        split_role="eval",
                        fold_id=0,
                        rel_t0_cutoff=cutoff,
                    )
                    trunc_df = self.model.score(trunc_bundle, fit_res)
                    validate_per_time_scores(trunc_df, trunc_bundle, cfg, require_all_cycles=True)
                    trunc_map = _scorable_score_map(trunc_df)

                    expected_prefix = {k: v for k, v in full_map.items() if k[2] <= float(cutoff)}
                    self.assertEqual(set(trunc_map.keys()), set(expected_prefix.keys()))
                    for key, expected_val in expected_prefix.items():
                        self.assertAlmostEqual(trunc_map[key], expected_val, places=11)

    def test_sparse_temp_fixture_retains_unscorable_reasons_and_scores_observed_ticks(self) -> None:
        fx = self.sparse_fx
        eval_cycles = fx.eval_bundle.cycles
        ultra_sparse_cids = set(
            eval_cycles.loc[
                eval_cycles["anchor_valid"].to_numpy(dtype=bool)
                & (eval_cycles["p4a_export_n_20"].to_numpy(dtype=np.int64) == 0),
                "cycle_idx",
            ]
            .to_numpy(dtype=np.int64)
            .tolist()
        )
        self.assertGreaterEqual(len(ultra_sparse_cids), 2)

        regular_sparse_norm_cids = set(
            eval_cycles.loc[
                eval_cycles["anchor_valid"].to_numpy(dtype=bool)
                & (eval_cycles["p4a_export_n_20"].to_numpy(dtype=np.int64) >= 4)
                & (fx.y_eval == 0),
                "cycle_idx",
            ]
            .to_numpy(dtype=np.int64)
            .tolist()
        )
        self.assertGreater(len(regular_sparse_norm_cids), 0)

        for cid in ("D_temp_pc1_upward", "D_temp_pc2_joint", "D_tp_pc2_upward", "D_tp_pc3_joint"):
            cfg = self.cfg_by_id[cid]
            with self.subTest(config_id=cid):
                fit_res = self.model.fit(fx.fit_bundle, cfg, seed=42)
                self.assertTrue(fit_res.applicable, msg=fit_res.reason)
                scores_df = self.model.score(fx.eval_bundle, fit_res)
                validate_per_time_scores(scores_df, fx.eval_bundle, cfg, require_all_cycles=True)

                us_rows = scores_df[scores_df["cycle_idx"].isin(ultra_sparse_cids)]
                self.assertFalse(us_rows.empty)
                self.assertFalse(np.any(us_rows["scorable"].to_numpy(dtype=bool)))
                self.assertTrue(np.all(np.isnan(us_rows["raw_score"].to_numpy(dtype=np.float64))))
                for r in us_rows["reason"].tolist():
                    self.assertIn(r, ("no_p4a_temp_obs", "insufficient_p4a_temp_obs"))

                if cfg.input_group == "temp":
                    reg_sc = scores_df[
                        scores_df["cycle_idx"].isin(regular_sparse_norm_cids)
                        & scores_df["scorable"].to_numpy(dtype=bool)
                    ]
                    self.assertFalse(reg_sc.empty)
                    self.assertTrue(set(reg_sc["rel_t0_s"].unique()).issubset({5.0, 10.0, 15.0, 20.0}))

    def test_upward_residual_rejects_cooling_excursion(self) -> None:
        fx = self.dense_fx
        norm_idx = int(
            np.flatnonzero(
                (fx.y_eval == 0) & fx.eval_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
            )[0]
        )
        base_bundle = fx.eval_bundle.subset(np.array([norm_idx], dtype=np.int64))
        cool_bundle = fx.eval_bundle.subset(np.array([norm_idx], dtype=np.int64))
        hot_bundle = fx.eval_bundle.subset(np.array([norm_idx], dtype=np.int64))

        cool_bundle.curves.temp_rise[0, 5:21] -= 5.0
        hot_bundle.curves.temp_rise[0, 5:21] += 5.0
        full_cool_bundle = fx.eval_bundle.subset(np.array([norm_idx], dtype=np.int64))
        full_cool_bundle.curves.temp_rise[0, :] -= 5.0

        upward_ids = (
            "D_temp_pc1_upward",
            "D_temp_pc2_upward",
            "D_temp_pc3_upward",
            "D_tp_pc1_upward",
            "D_tp_pc2_upward",
            "D_tp_pc3_upward",
        )
        for cid in upward_ids:
            with self.subTest(config_id=cid):
                cfg = self.cfg_by_id[cid]
                fit_res = self.model.fit(fx.fit_bundle, cfg, seed=42)
                base_df = self.model.score(base_bundle, fit_res)
                cool_df = self.model.score(cool_bundle, fit_res)
                hot_df = self.model.score(hot_bundle, fit_res)
                full_cool_df = self.model.score(full_cool_bundle, fit_res)

                base_max = float(base_df["raw_score"].max())
                cool_max = float(cool_df["raw_score"].max())
                hot_max = float(hot_df["raw_score"].max())
                full_cool_max = float(full_cool_df["raw_score"].max())

                self.assertLess(cool_max, hot_max - 5.0)
                self.assertLess(abs(cool_max - base_max), 2.5)
                self.assertLess(full_cool_max, hot_max - 5.0)
                self.assertLessEqual(full_cool_max, max(base_max + 1.5, 1.5))

                cool_during = cool_df[(cool_df["rel_t0_s"] >= 5.0) & (cool_df["rel_t0_s"] <= 20.0)]
                self.assertFalse(cool_during.empty)
                self.assertLessEqual(float(cool_during["raw_score"].max()), base_max + 1.0)

                base_post = base_df[base_df["rel_t0_s"] >= 21.0]
                cool_post = cool_df[cool_df["rel_t0_s"] >= 21.0]
                if not base_post.empty and not cool_post.empty:
                    self.assertLess(
                        abs(float(cool_post["raw_score"].max()) - float(base_post["raw_score"].max())),
                        1.5,
                    )

    def test_not_applicable_degenerate_and_empty_bundles(self) -> None:
        fx = self.dense_fx
        cfg_temp = self.cfg_by_id["D_temp_pc1_upward"]
        cfg_tp = self.cfg_by_id["D_tp_pc2_joint"]

        # 1. Insufficient fit cycles.
        small_fit = fx.fit_bundle.subset(np.arange(5, dtype=np.int64))
        res_small = self.model.fit(small_fit, cfg_temp, seed=42)
        self.assertFalse(res_small.applicable)
        self.assertEqual(res_small.status, "not_applicable")
        df_small = self.model.score(fx.eval_bundle, res_small)
        validate_per_time_scores(df_small, fx.eval_bundle, cfg_temp, require_all_cycles=True)
        self.assertFalse(np.any(df_small["is_applicable"].to_numpy(dtype=bool)))

        # 2. Missing pressure in fit fold for temp_pressure.
        no_press_fit = fx.fit_bundle.subset(np.arange(fx.fit_bundle.n_cycles, dtype=np.int64))
        no_press_fit.curves.pressure_norm[:, :] = np.nan
        no_press_fit.curves.pressure_obs_mask[:, :] = False
        res_nop = self.model.fit(no_press_fit, cfg_tp, seed=42)
        self.assertFalse(res_nop.applicable)
        self.assertEqual(res_nop.status, "not_applicable")
        df_nop = self.model.score(fx.eval_bundle, res_nop)
        validate_per_time_scores(df_nop, fx.eval_bundle, cfg_tp, require_all_cycles=True)

        # 3. Zero-variance degenerate fit curves.
        flat_fit = fx.fit_bundle.subset(np.arange(fx.fit_bundle.n_cycles, dtype=np.int64))
        flat_fit.curves.temp_rise[:, :] = np.where(flat_fit.curves.temp_obs_mask, 0.0, np.nan)
        flat_fit.curves.pre_temp_rise[:, :] = np.where(flat_fit.curves.pre_temp_obs_mask, 0.0, np.nan)
        res_flat = self.model.fit(flat_fit, cfg_temp, seed=42)
        self.assertFalse(res_flat.applicable)
        self.assertEqual(res_flat.status, "degenerate")
        df_flat = self.model.score(fx.eval_bundle, res_flat)
        validate_per_time_scores(df_flat, fx.eval_bundle, cfg_temp, require_all_cycles=True)

        # 4. Empty evaluation bundle.
        fit_ok = self.model.fit(fx.fit_bundle, cfg_temp, seed=42)
        empty_eval = fx.eval_bundle.subset(np.zeros(fx.eval_bundle.n_cycles, dtype=bool))
        df_empty = self.model.score(empty_eval, fit_ok)
        self.assertTrue(df_empty.empty)
        validate_per_time_scores(df_empty, empty_eval, cfg_temp, require_all_cycles=True)

    def test_determinism_and_columnar_dtypes(self) -> None:
        fx = self.dense_fx
        cfg = self.cfg_by_id["D_tp_pc3_joint"]
        res_a = self.model.fit(fx.fit_bundle, cfg, seed=42)
        res_b = JointFPCAModel().fit(fx.fit_bundle, cfg, seed=42)
        df_a = self.model.score(fx.eval_bundle, res_a)
        df_b = JointFPCAModel().score(fx.eval_bundle, res_b)
        pd.testing.assert_frame_equal(df_a, df_b)

        self.assertTrue(pd.api.types.is_integer_dtype(df_a["cycle_idx"]))
        self.assertTrue(pd.api.types.is_float_dtype(df_a["rel_t0_s"]))
        self.assertTrue(pd.api.types.is_float_dtype(df_a["abs_time_s"]))
        self.assertTrue(pd.api.types.is_float_dtype(df_a["raw_score"]))
        self.assertTrue(pd.api.types.is_bool_dtype(df_a["scorable"]))


if __name__ == "__main__":
    unittest.main()
