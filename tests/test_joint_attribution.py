"""Unit tests for Phase 4 Section 3.3 attribution, timelines, and minimal-temp controls.

Stdlib unittest only (no pytest/scipy/sklearn) and zero local raw-data dependencies.
Run from repository root:
    python -B -m unittest discover -s tests -p test_joint_attribution.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capsule_leak_pred.evaluation.joint_attribution import (
    DEFAULT_ATTRIBUTION_CONFIG,
    compute_same_scale_branch_ablation,
    run_joint_attribution_study,
    run_machine_attribution,
)
from capsule_leak_pred.evaluation.joint_selection import (
    BranchScaleParams,
    JointCalibrationState,
    aggregate_cycle_decisions,
    load_route_models,
)
from capsule_leak_pred.features.joint_inputs import (
    build_per_time_score_frame,
    load_joint_config,
    make_minimal_joint_fixture,
)


class TestJointAttribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core_cfg = load_joint_config(ROOT / "configs" / "joint_core.yaml")
        cls.attr_cfg = load_joint_config(DEFAULT_ATTRIBUTION_CONFIG)
        cls.models, cls.route_status = load_route_models(["A", "B", "C", "D"], cls.core_cfg, strict=True)
        cls.fx_cu109 = make_minimal_joint_fixture(
            machine="CU109",
            n_fit=45,
            n_cal=205,
            n_eval=60,
            valve_active=True,
            include_cluster_event=True,
            seed=42,
            cfg=cls.core_cfg,
        )
        cls.fx_cu119 = make_minimal_joint_fixture(
            machine="CU119",
            n_fit=45,
            n_cal=205,
            n_eval=60,
            valve_active=False,
            include_cluster_event=True,
            seed=43,
            cfg=cls.core_cfg,
        )

    def test_active_valve_attribution_blocks_timelines_and_same_scale_scope(self) -> None:
        res = run_machine_attribution(self.fx_cu109.telemetry, self.models, self.core_cfg, self.attr_cfg)

        metrics_df = pd.DataFrame(res["metrics_rows"])
        paired_df = pd.DataFrame(res["paired_rows"])
        same_df = pd.DataFrame(res["same_scale_rows"])
        min_df = pd.DataFrame(res["min_temp_rows"])
        pos_df = pd.DataFrame(res["pos_timeline_rows"])

        # All 38 standard configs (A:2, B:12, C:12, D:12) evaluated on native.
        nat_cfgs = set(metrics_df[metrics_df["eval_variant"] == "native"]["config_id"].tolist())
        self.assertEqual(len(nat_cfgs), 38)

        # Verify all required paired attribution blocks exist across B, C, D.
        b_blocks = set(paired_df[paired_df["route"] == "B"]["block_name"].tolist())
        c_blocks = set(paired_df[paired_df["route"] == "C"]["block_name"].tolist())
        d_blocks = set(paired_df[paired_df["route"] == "D"]["block_name"].tolist())
        self.assertEqual(b_blocks, {"pressure_position", "valve_compensation", "early_p2_p3", "p4a_late"})
        self.assertEqual(c_blocks, {"thermal_state", "restart_flag"})
        self.assertEqual(d_blocks, {"temp_pressure", "score_distance"})

        # Refit-only comparisons must explicitly declare paired_recalibrated_only (no hard-coded old threshold).
        refit_mask = (
            ((paired_df["route"] == "B") & paired_df["block_name"].isin(["pressure_position", "valve_compensation"]))
            | paired_df["route"].isin(["C", "D"])
        )
        self.assertTrue((paired_df.loc[refit_mask, "comparison_mode"] == "paired_recalibrated_only").all())

        # Same-scale branch ablation applies ONLY to Route B independent branches.
        self.assertFalse(same_df.empty)
        self.assertEqual(set(same_df["route"].unique()), {"B"})
        self.assertTrue(
            set(same_df["removed_branch"].unique()).issubset(
                {"early_p2_p3", "p4a_late", "early_p2_p3+p4a_late"}
            )
        )

        # First-tire and 4-tire cluster timeline preserved without miscounting Tire 4 as first tire.
        a_pos = pos_df[(pos_df["config_id"] == "A_r20") & (pos_df["eval_variant"] == "native")]
        self.assertEqual(len(a_pos), 5)
        self.assertEqual(int(a_pos["is_first_tire"].sum()), 2)
        self.assertEqual(int(a_pos[a_pos["is_first_tire"]]["alarm"].sum()), 1)

        # Minimal-temp controls never participate in search.
        self.assertTrue((~min_df["participates_in_search"]).all())

    def test_inactive_valve_and_minimal_temp_c_not_applicable_honesty(self) -> None:
        res = run_machine_attribution(self.fx_cu119.telemetry, self.models, self.core_cfg, self.attr_cfg)
        paired_df = pd.DataFrame(res["paired_rows"])
        min_df = pd.DataFrame(res["min_temp_rows"])

        # Route B valve_compensation pairs must be marked not_applicable on valve-inactive CU119.
        val_rows = paired_df[(paired_df["route"] == "B") & (paired_df["block_name"] == "valve_compensation")]
        self.assertEqual(len(val_rows), 4)
        self.assertTrue((val_rows["status"] == "not_applicable").all())
        self.assertTrue((~val_rows["full_applicable"]).all())

        # Minimal-temp simplified controls across A, B, C, D.
        nat_min = min_df[min_df["eval_variant"] == "native"].set_index("config_id")
        self.assertTrue(bool(nat_min.loc["A_min_temp", "applicable"]))
        self.assertTrue(bool(nat_min.loc["B_min_temp", "applicable"]))
        self.assertTrue(bool(nat_min.loc["D_min_temp", "applicable"]))

        # Route C minimal-temp control must NOT fabricate fake temperature-only regimes!
        self.assertFalse(bool(nat_min.loc["C_min_temp", "applicable"]))
        self.assertEqual(str(nat_min.loc["C_min_temp", "control_status"]), "not_applicable")
        self.assertIn("requires_pre_exhaust_regime_covariates_X", str(nat_min.loc["C_min_temp", "reason"]))
        self.assertEqual(int(nat_min.loc["C_min_temp", "scorable"]), 0)

    def test_same_scale_branch_ablation_detects_identical_vs_genuine_gain(self) -> None:
        fx = self.fx_cu109
        ev_b = fx.eval_bundle
        n = ev_b.n_cycles
        y_ev = fx.y_eval
        ev_ev = fx.event_ids_full[fx.eval_mask]
        first_ev = fx.is_first_tire_full[fx.eval_mask]

        # Build main branch matching temp_rise[0..20] and an extra branch.
        main_mat = ev_b.curves.temp_rise[:, :21].copy()
        main_obs = ev_b.curves.temp_obs_mask[:, :21].copy()
        main_df = build_per_time_score_frame(
            ev_b, "B_test", "p4a_main", main_mat, main_obs, offsets_s=ev_b.curves.p4a_offsets_s[:21]
        )

        # Case 1: silent added branch (always below threshold 3.0) -> identical alarms at same cut!
        silent_mat = np.full((n, 10), 0.1, dtype=np.float64)
        silent_obs = ev_b.curves.temp_obs_mask[:, 21:31].copy()
        silent_df = build_per_time_score_frame(
            ev_b, "B_test", "p4a_late", silent_mat, silent_obs, offsets_s=ev_b.curves.p4a_offsets_s[21:31]
        )
        full_silent = pd.concat([main_df, silent_df], ignore_index=True)
        cal_state = JointCalibrationState(
            machine=ev_b.machine,
            route="B",
            config_id="B_test",
            version_key="test|B|B_test",
            scale_mode="identity",
            branch_scales={
                "p4a_main": BranchScaleParams("p4a_main", True, 0.0, 1.0, 40, "identity"),
                "p4a_late": BranchScaleParams("p4a_late", True, 0.0, 1.0, 40, "identity"),
            },
            threshold=3.0,
            alpha=0.005,
            cal_n_scorable=205,
            cal_rank=205,
            rank_resolution_sufficient=True,
            calibration_status="calibrated",
            fold_id=0,
        )
        dec_silent = aggregate_cycle_decisions(full_silent, ev_b, cal_state)
        abl_silent = compute_same_scale_branch_ablation(
            full_silent,
            ev_b,
            cal_state,
            dec_silent,
            y_ev,
            ev_ev,
            first_ev,
            removed_branches=("p4a_late",),
            reduced_config_id="B_base",
            fit_applicable=True,
            fit_reason="",
        )
        self.assertTrue(abl_silent["alarms_identical_at_same_cut"])
        self.assertFalse(abl_silent["has_genuine_incremental_evidence"])
        self.assertEqual(abl_silent["delta_detected_same_cut"], 0)

        # Case 2: added branch catches missed cluster first tire at same threshold -> genuine evidence!
        cl_first_local = int(np.flatnonzero((ev_ev == fx.cluster_event_id) & first_ev)[0])
        gain_mat = silent_mat.copy()
        gain_mat[cl_first_local, 2] = 9.0
        gain_df = build_per_time_score_frame(
            ev_b, "B_test", "p4a_late", gain_mat, silent_obs, offsets_s=ev_b.curves.p4a_offsets_s[21:31]
        )
        full_gain = pd.concat([main_df, gain_df], ignore_index=True)
        dec_gain = aggregate_cycle_decisions(full_gain, ev_b, cal_state)
        abl_gain = compute_same_scale_branch_ablation(
            full_gain,
            ev_b,
            cal_state,
            dec_gain,
            y_ev,
            ev_ev,
            first_ev,
            removed_branches=("p4a_late",),
            reduced_config_id="B_base",
            fit_applicable=True,
            fit_reason="",
        )
        self.assertFalse(abl_gain["alarms_identical_at_same_cut"])
        self.assertTrue(abl_gain["has_genuine_incremental_evidence"])
        self.assertEqual(abl_gain["delta_first_hit_same_cut"], 1)
        self.assertEqual(abl_gain["delta_detected_same_cut"], 1)

    def test_end_to_end_export_strictly_inside_attribution_subdir_and_scope_guard(self) -> None:
        sub_attr_cfg = {**self.attr_cfg, "scope": {"dev_machines": ["CU109", "CU119"], "split_mode": "frozen_initial"}}
        with tempfile.TemporaryDirectory() as td:
            parent_dir = Path(td)
            out_dir = parent_dir / "attribution"
            res = run_joint_attribution_study(
                ROOT,
                self.core_cfg,
                sub_attr_cfg,
                routes=("A", "B", "C", "D"),
                strict_routes=True,
                output_dir=out_dir,
                telemetry_by_mc={
                    "CU109": self.fx_cu109.telemetry,
                    "CU119": self.fx_cu119.telemetry,
                },
            )
            # Parent dir must contain ONLY the attribution subdir (zero side effects outside attribution/).
            self.assertEqual([p.name for p in parent_dir.iterdir()], ["attribution"])
            expected_files = {
                "attribution_manifest.json",
                "config_snapshot.json",
                "frozen_all_configs_metrics.csv",
                "paired_block_attribution.csv",
                "same_scale_branch_ablation.csv",
                "minimal_temp_controls.csv",
                "first_tire_event_timeline.csv",
                "positive_cluster_timeline.csv",
                "cycle_decisions_frozen.parquet",
            }
            self.assertTrue(expected_files.issubset({p.name for p in out_dir.iterdir()}))

            manifest = json.loads((out_dir / "attribution_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["split_mode"], "frozen_initial")
            self.assertEqual(set(manifest["machines"].keys()), {"CU109", "CU119"})

            # POOLED_DEV row present in minimal_temp_controls.
            mt = res["minimal_temp_controls"]
            pooled_ids = set(mt[mt["machine"] == "POOLED_DEV"]["config_id"].tolist())
            self.assertTrue({"A_min_temp", "B_min_temp", "C_min_temp", "D_min_temp"}.issubset(pooled_ids))

            # Scope guard strictly blocks CU410 / CUG02.
            bad_cfg = {**self.attr_cfg, "scope": {"dev_machines": ["CU410"], "split_mode": "frozen_initial"}}
            with self.assertRaises(ValueError):
                run_joint_attribution_study(ROOT, self.core_cfg, bad_cfg, output_dir=out_dir)


if __name__ == "__main__":
    unittest.main()
