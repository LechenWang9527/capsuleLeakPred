"""Unit, causality, applicability, and mathematical verification tests for Route B (joint_md)."""

from __future__ import annotations

import itertools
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

from capsule_leak_pred.features.joint_inputs import (
    OPTIONAL_SCORE_COLUMNS,
    PER_TIME_SCORE_COLUMNS,
    JointInputBundle,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    extract_joint_bundle,
    fit_joint_reference,
    load_joint_config,
    make_minimal_joint_fixture,
    validate_per_time_scores,
)
from capsule_leak_pred.models.joint_md import (
    JointMDModel,
    make_model,
    solve_cone_mahalanobis,
)


def _calibrate_cycle_order_stat(
    scores_df: pd.DataFrame,
    alpha: float = 0.005,
    min_cal_n: int = 199,
) -> float:
    """Compute whole-cycle max order-statistic threshold strictly from calibration score rows."""
    sc = scores_df.loc[scores_df["scorable"].to_numpy(dtype=bool)]
    if sc.empty:
        return float("nan")
    cycle_max = sc.groupby("cycle_idx")["raw_score"].max().to_numpy(dtype=np.float64)
    fin = cycle_max[np.isfinite(cycle_max)]
    n_cal = int(fin.size)
    rank = int(math.ceil((1.0 - alpha) * (n_cal + 1)))
    if n_cal < min_cal_n or rank > n_cal:
        return float("nan")
    return float(np.sort(fin)[rank - 1])


def _first_alarm_by_cycle(scores_df: pd.DataFrame, threshold: float) -> dict[int, tuple[float, float, str]]:
    """Return earliest scorable threshold crossing (rel_t0_s, abs_time_s, branch) per cycle_idx."""
    sc = scores_df.loc[scores_df["scorable"].to_numpy(dtype=bool)]
    hits = sc.loc[sc["raw_score"].to_numpy(dtype=np.float64) > threshold]
    if hits.empty:
        return {}
    ordered = hits.sort_values(["cycle_idx", "abs_time_s"], kind="mergesort")
    out: dict[int, tuple[float, float, str]] = {}
    for cid, grp in ordered.groupby("cycle_idx", sort=False):
        row = grp.iloc[0]
        out[int(cid)] = (float(row["rel_t0_s"]), float(row["abs_time_s"]), str(row["branch"]))
    return out


def _bruteforce_cone_md(z: np.ndarray, cov: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Exact active-set enumeration oracle for small p <= 4 to test cone solver accuracy."""
    n, p = z.shape
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        zi = z[i]
        best_val = float("inf")
        best_d2 = 0.0
        for mask in itertools.product((False, True), repeat=p):
            # Active mask: True => w_j is free (still sign-checked for feasibility); False => w_j = 0.
            # Must include all unconstrained coordinates (signs[j] == 0).
            if any((not mask[j]) and signs[j] == 0 for j in range(p)):
                continue
            free_ix = [j for j in range(p) if mask[j]]
            if not free_ix:
                obj = 0.0
                d2 = 0.0
            else:
                c_sub = cov[np.ix_(free_ix, free_ix)]
                z_sub = zi[free_ix]
                w_sub = np.linalg.solve(c_sub, z_sub)
                feasible = True
                for loc_k, j in enumerate(free_ix):
                    if signs[j] > 0 and w_sub[loc_k] < -1e-12:
                        feasible = False
                        break
                    if signs[j] < 0 and w_sub[loc_k] > 1e-12:
                        feasible = False
                        break
                if not feasible:
                    continue
                d2 = float(max(0.0, np.dot(w_sub, c_sub @ w_sub)))
                obj = 0.5 * d2 - float(np.dot(z_sub, w_sub))
            if obj < best_val:
                best_val = obj
                best_d2 = d2
        out[i] = math.sqrt(max(0.0, best_d2))
    return out


def _make_causality_telemetry(
    cfg: dict,
    *,
    n_fit: int = 45,
    n_cal: int = 205,
    bump_tau: int = 28,
    seed: int = 101,
) -> tuple[MachineTelemetry, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build deterministic multi-stage synthetic telemetry with early, late-only, and P2B leaks."""
    rng = np.random.default_rng(seed)
    n_eval = 6
    n_total = n_fit + n_cal + n_eval

    fit_days = np.linspace(0, 2, n_fit, dtype=np.int64)
    cal_days = np.linspace(3, 5, n_cal, dtype=np.int64)
    eval_days = np.full(n_eval, 6, dtype=np.int64)
    days = np.concatenate([fit_days, cal_days, eval_days]).astype(np.int64)

    eval_base = n_fit + n_cal
    special = {
        "early_leak": eval_base + 0,
        "late_only_leak": eval_base + 1,
        "p2b_early_leak": eval_base + 2,
    }

    starts_list: list[int] = []
    cur = 600
    for _ in range(n_total):
        starts_list.append(cur)
        cur += 920
    total_len = cur + 200

    pressure = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, 35.0, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)
    y = np.zeros(n_total, dtype=np.int64)
    for pos in special.values():
        y[pos] = 1

    for c, s in enumerate(starts_list):
        pressure[s : s + 30] = np.linspace(0.5, 16.0, 30)
        pressure[s + 30 : s + 320] = 16.0 + rng.normal(0.0, 0.04, 290)
        pressure[s + 320 : s + 360] = np.linspace(16.0, 11.0, 40)
        pressure[s + 360 : s + 600] = 11.0 + rng.normal(0.0, 0.04, 240)
        mark = s + 600
        pressure[mark : mark + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.03, 15)
        pressure[mark + 15 : mark + 40] = 0.12 + rng.normal(0.0, 0.02, 25)
        pressure[mark + bump_tau : mark + bump_tau + 4] = 0.85
        valve[mark + bump_tau : mark + bump_tau + 5] = 11.5 + rng.normal(0.0, 0.4, 5)
        valve[s + 360 : mark] = 2.0 + rng.normal(0.0, 0.25, 240)

        temp[s - 30 : s + 30] = 35.0 + rng.normal(0.0, 0.06, 60)
        temp[s + 30 : s + 115] = 35.0 + np.linspace(3.0, 0.0, 85) + rng.normal(0.0, 0.06, 85)
        temp[s + 115 : mark] = 35.0 + rng.normal(0.0, 0.06, mark - (s + 115))
        temp[mark : mark + 35] = 35.0 + np.linspace(0.0, 0.5, 35) + rng.normal(0.0, 0.06, 35)

        if c == special["early_leak"]:
            temp[mark + 8 : mark + 35] += 6.0
        elif c == special["late_only_leak"]:
            temp[mark + 23 : mark + 28] += 6.0
        elif c == special["p2b_early_leak"]:
            temp[s + 120 : s + 310] += 6.5

    starts = np.asarray(starts_list, dtype=np.int64)
    dates = np.array([f"2026-11-{int(d) + 1:02d}" for d in days], dtype=object)
    eps = float(cfg["stages"]["value_change_eps"])
    fresh = np.zeros(total_len, dtype=bool)
    fresh[0] = True
    fresh[1:] = np.abs(temp[1:] - temp[:-1]) > eps

    tel = MachineTelemetry(
        machine="CU109",
        starts=starts,
        cycle_idx=np.arange(n_total, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh,
        valve=valve,
        valve_source="synthetic_active",
        temp_source_type="held_1hz_export",
        epoch_sec=0.0,
    )
    fit_mask = np.zeros(n_total, dtype=bool)
    fit_mask[:n_fit] = True
    cal_mask = np.zeros(n_total, dtype=bool)
    cal_mask[n_fit : n_fit + n_cal] = True
    eval_mask = np.zeros(n_total, dtype=bool)
    eval_mask[eval_base:] = True
    return tel, fit_mask, cal_mask, eval_mask, special


def _make_early_unload_telemetry(
    cfg: dict,
    *,
    n_fit: int = 45,
    n_cal: int = 205,
    seed: int = 202,
) -> tuple[MachineTelemetry, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build synthetic telemetry with early unload (10..20s) and post-unload P4B spikes."""
    rng = np.random.default_rng(seed)
    n_eval = 4
    n_total = n_fit + n_cal + n_eval

    fit_days = np.linspace(0, 2, n_fit, dtype=np.int64)
    cal_days = np.linspace(3, 5, n_cal, dtype=np.int64)
    eval_days = np.full(n_eval, 6, dtype=np.int64)
    days = np.concatenate([fit_days, cal_days, eval_days]).astype(np.int64)

    eval_base = n_fit + n_cal
    special = {
        "early_unload_norm_spike": eval_base + 0,
        "early_unload_norm_quiet": eval_base + 1,
        "early_unload_leak": eval_base + 2,
        "late_unload_leak": eval_base + 3,
    }

    starts_list: list[int] = []
    cur = 600
    for _ in range(n_total):
        starts_list.append(cur)
        cur += 920
    total_len = cur + 200

    pressure = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, 35.0, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)
    y = np.zeros(n_total, dtype=np.int64)
    y[special["early_unload_leak"]] = 1
    y[special["late_unload_leak"]] = 1

    for c, s in enumerate(starts_list):
        if c < eval_base:
            bump_tau = 15 if (c % 3 == 0) else 26
        elif c == special["late_unload_leak"]:
            bump_tau = 26
        else:
            bump_tau = 14

        pressure[s : s + 30] = np.linspace(0.5, 16.0, 30)
        pressure[s + 30 : s + 320] = 16.0 + rng.normal(0.0, 0.04, 290)
        pressure[s + 320 : s + 360] = np.linspace(16.0, 11.0, 40)
        pressure[s + 360 : s + 600] = 11.0 + rng.normal(0.0, 0.04, 240)
        mark = s + 600
        pressure[mark : mark + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.03, 15)
        pressure[mark + 15 : mark + 40] = 0.12 + rng.normal(0.0, 0.02, 25)
        pressure[mark + bump_tau : mark + bump_tau + 4] = 0.85
        valve[mark + bump_tau : mark + bump_tau + 5] = 11.5 + rng.normal(0.0, 0.4, 5)
        valve[s + 360 : mark] = 2.0 + rng.normal(0.0, 0.25, 240)

        temp[s - 30 : s + 30] = 35.0 + rng.normal(0.0, 0.06, 60)
        temp[s + 30 : s + 115] = 35.0 + np.linspace(3.0, 0.0, 85) + rng.normal(0.0, 0.06, 85)
        temp[s + 115 : mark] = 35.0 + rng.normal(0.0, 0.06, mark - (s + 115))
        temp[mark : mark + 35] = 35.0 + np.linspace(0.0, 0.5, 35) + rng.normal(0.0, 0.06, 35)

        # Post-unload normal P4B warming inside 16..20s on early-unload cycles.
        if c < eval_base and bump_tau == 15:
            temp[mark + 17 : mark + 35] += 25.0
        elif c == special["early_unload_norm_spike"]:
            temp[mark + 16 : mark + 35] += 25.0
        elif c == special["early_unload_leak"]:
            temp[mark + 7 : mark + 35] += 6.0
        elif c == special["late_unload_leak"]:
            temp[mark + 22 : mark + 26] += 6.0

    starts = np.asarray(starts_list, dtype=np.int64)
    dates = np.array([f"2026-11-{int(d) + 1:02d}" for d in days], dtype=object)
    eps = float(cfg["stages"]["value_change_eps"])
    fresh = np.zeros(total_len, dtype=bool)
    fresh[0] = True
    fresh[1:] = np.abs(temp[1:] - temp[:-1]) > eps

    tel = MachineTelemetry(
        machine="CU109",
        starts=starts,
        cycle_idx=np.arange(n_total, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh,
        valve=valve,
        valve_source="synthetic_active",
        temp_source_type="held_1hz_export",
        epoch_sec=0.0,
    )
    fit_mask = np.zeros(n_total, dtype=bool)
    fit_mask[:n_fit] = True
    cal_mask = np.zeros(n_total, dtype=bool)
    cal_mask[n_fit : n_fit + n_cal] = True
    eval_mask = np.zeros(n_total, dtype=bool)
    eval_mask[eval_base:] = True
    return tel, fit_mask, cal_mask, eval_mask, special


class TestJointMD(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_active = make_minimal_joint_fixture(machine="CU109", valve_active=True, seed=42)
        cls.fixture_novalve = make_minimal_joint_fixture(machine="CU119", valve_active=False, seed=42)
        cls.fixture_sparse = make_minimal_joint_fixture(
            machine="CU308", valve_active=False, sparse_temp=True, seed=42
        )

    def test_factory_protocol_and_twelve_configs(self) -> None:
        model = make_model()
        self.assertIsInstance(model, JointRouteModel)
        self.assertIsInstance(model, JointMDModel)
        self.assertEqual(model.route, "B")

        configs = model.list_configs()
        self.assertEqual(len(configs), 12)
        self.assertEqual(len({c.config_id for c in configs}), 12)
        self.assertTrue(all(c.route == "B" for c in configs))

        defaults = [c for c in configs if c.is_default_start]
        self.assertEqual(len(defaults), 1)
        self.assertEqual(defaults[0].input_group, "pair_only")
        self.assertFalse(defaults[0].uses_early_branch)
        self.assertFalse(defaults[0].uses_late_branch)

        seen_combos: set[tuple[str, bool, bool]] = set()
        for c in configs:
            seen_combos.add((c.input_group, c.uses_early_branch, c.uses_late_branch))
            self.assertEqual(c.requires_valve_p4a, c.input_group == "pair_plus_valve")
            self.assertFalse(c.requires_valve_p3b)
        self.assertEqual(len(seen_combos), 12)
        self.assertEqual(
            {c.input_group for c in configs},
            {"pair_only", "pair_plus_pressure", "pair_plus_valve"},
        )

        raw_yaml = load_joint_config(ROOT / "configs" / "joint_md.yaml")
        self.assertEqual(len(raw_yaml["configs"]), 12)

    def test_all_twelve_configs_contract_on_minimal_fixture(self) -> None:
        model = make_model()
        fx = self.fixture_active
        broken_cycles = fx.eval_bundle.cycles.loc[
            ~fx.eval_bundle.cycles["anchor_valid"].to_numpy(dtype=bool), "cycle_idx"
        ].to_numpy(dtype=np.int64)
        self.assertGreater(broken_cycles.size, 0)

        for cfg_spec in model.list_configs():
            fit_res = model.fit(fx.fit_bundle, cfg_spec, seed=42)
            self.assertTrue(fit_res.applicable, f"{cfg_spec.config_id} should be applicable")
            self.assertEqual(fit_res.status, "ok")

            scores_df = model.score(fx.eval_bundle, fit_res)
            validate_per_time_scores(scores_df, fx.eval_bundle, cfg_spec)
            for col in PER_TIME_SCORE_COLUMNS + OPTIONAL_SCORE_COLUMNS:
                self.assertIn(col, scores_df.columns)

            main_rows = scores_df.loc[scores_df["branch"] == "p4a_main"]
            for bc in broken_cycles:
                sub = main_rows.loc[main_rows["cycle_idx"] == int(bc)]
                self.assertEqual(len(sub), 1)
                self.assertFalse(bool(sub["scorable"].iloc[0]))
                self.assertFalse(math.isfinite(float(sub["raw_score"].iloc[0])))
                self.assertTrue(bool(sub["reason"].iloc[0]))

            if cfg_spec.config_id in ("B_pair_late", "B_press_late"):
                late_rows = scores_df.loc[scores_df["branch"] == "p4a_late"]
                self.assertTrue(bool(late_rows["scorable"].any()))
            if cfg_spec.uses_late_branch and not fit_res.state.p4a_late.active:
                late_rows = scores_df.loc[scores_df["branch"] == "p4a_late"]
                self.assertFalse(bool(late_rows["scorable"].any()))
                self.assertFalse(bool(late_rows["is_applicable"].any()))
                self.assertEqual(
                    fit_res.diagnostics["branches"]["p4a_late"]["status"],
                    "degenerate",
                )

        # Empty eval bundle edge case must produce valid empty score frame.
        cfg0 = model.list_configs()[0]
        fit0 = model.fit(fx.fit_bundle, cfg0, seed=42)
        empty_eval = fx.eval_bundle.subset(np.zeros(fx.eval_bundle.n_cycles, dtype=bool))
        empty_df = model.score(empty_eval, fit0)
        validate_per_time_scores(empty_df, empty_eval, cfg0)
        self.assertTrue(empty_df.empty)

    def test_fit_only_valve_gate_and_no_eval_peeking(self) -> None:
        model = make_model()
        fx_nov = self.fixture_novalve
        self.assertFalse(fx_nov.fit_bundle.channel_availability.valve_active_p4a)

        for cfg_spec in model.list_configs():
            fit_res = model.fit(fx_nov.fit_bundle, cfg_spec, seed=42)
            scores_df = model.score(fx_nov.eval_bundle, fit_res)
            validate_per_time_scores(scores_df, fx_nov.eval_bundle, cfg_spec)

            if cfg_spec.requires_valve_p4a:
                self.assertFalse(fit_res.applicable)
                self.assertEqual(fit_res.status, "not_applicable")
                self.assertIn("valve", fit_res.reason)
                self.assertFalse(bool(scores_df["scorable"].any()))
                self.assertFalse(bool(scores_df["is_applicable"].any()))

                # Even when eval_bundle has active valve, fit-fold gate must block scoring.
                scores_peek_test = model.score(self.fixture_active.eval_bundle, fit_res)
                validate_per_time_scores(scores_peek_test, self.fixture_active.eval_bundle, cfg_spec)
                self.assertFalse(bool(scores_peek_test["scorable"].any()))
                self.assertFalse(bool(scores_peek_test["is_applicable"].any()))
            else:
                self.assertTrue(fit_res.applicable)
                self.assertEqual(fit_res.status, "ok")

    def test_per_timestamp_causality_and_no_30s_backfill_control(self) -> None:
        model = make_model()
        cfg = self.fixture_active.cfg
        tel, fit_mask, cal_mask, eval_mask, special = _make_causality_telemetry(cfg, bump_tau=28)

        fit_ref = fit_joint_reference(tel, fit_mask, cfg)
        full_bundle = extract_joint_bundle(tel, fit_ref, cfg, split_role="full", fold_id=0)
        fit_bundle = full_bundle.subset(fit_mask, split_role="fit", fold_id=0)
        cal_bundle = full_bundle.subset(cal_mask, split_role="cal", fold_id=0)
        eval_bundle = full_bundle.subset(eval_mask, split_role="eval", fold_id=0)

        configs_by_id = {c.config_id: c for c in model.list_configs()}
        early_leak_cid = int(tel.cycle_idx[special["early_leak"]])
        late_leak_cid = int(tel.cycle_idx[special["late_only_leak"]])
        p2b_leak_cid = int(tel.cycle_idx[special["p2b_early_leak"]])

        # 1. Exact P4A prefix invariance under raw future telemetry corruption after t0 + 10.
        cfg_full = configs_by_id["B_press_early_late"]
        fit_full = model.fit(fit_bundle, cfg_full, seed=42)
        self.assertTrue(fit_full.applicable)
        scores_full = model.score(eval_bundle, fit_full)
        validate_per_time_scores(scores_full, eval_bundle, cfg_full)

        cal_scores_full = model.score(cal_bundle, fit_full)
        thr_full = _calibrate_cycle_order_stat(cal_scores_full)
        self.assertTrue(math.isfinite(thr_full))

        early_row_idx = int(np.flatnonzero(eval_bundle.cycles["cycle_idx"].to_numpy() == early_leak_cid)[0])
        t_cut_10 = int(eval_bundle.cycles.loc[early_row_idx, "anchor_sec"]) + 10
        corrupt_p4a = MachineTelemetry(
            machine=tel.machine,
            starts=tel.starts,
            cycle_idx=tel.cycle_idx,
            y=tel.y,
            days=tel.days,
            dates=tel.dates,
            pressure=tel.pressure.copy(),
            temp=tel.temp.copy(),
            temp_is_fresh=tel.temp_is_fresh.copy(),
            valve=tel.valve.copy() if tel.valve is not None else None,
            valve_source=tel.valve_source,
            temp_source_type=tel.temp_source_type,
            epoch_sec=tel.epoch_sec,
        )
        corrupt_p4a.pressure[t_cut_10 + 1 :] = 99.0
        corrupt_p4a.temp[t_cut_10 + 1 :] = 195.0
        if corrupt_p4a.valve is not None:
            corrupt_p4a.valve[t_cut_10 + 1 :] = 100.0
        fresh_corr = np.zeros_like(corrupt_p4a.temp_is_fresh)
        fresh_corr[0] = True
        fresh_corr[1:] = np.abs(corrupt_p4a.temp[1:] - corrupt_p4a.temp[:-1]) > 1e-6
        corrupt_p4a.temp_is_fresh = fresh_corr

        single_eval_mask = np.zeros(len(tel.starts), dtype=bool)
        single_eval_mask[special["early_leak"]] = True
        cut_bundle = extract_joint_bundle(
            corrupt_p4a,
            fit_ref,
            cfg,
            cycle_mask=single_eval_mask,
            split_role="eval",
            rel_t0_cutoff=10,
        )
        scores_cut = model.score(cut_bundle, fit_full)
        validate_per_time_scores(scores_cut, cut_bundle, cfg_full)

        # Must have zero scorable rows beyond tau=10 and match full run bit-for-bit up to tau=10.
        sc_cut = scores_cut.loc[scores_cut["scorable"].to_numpy(dtype=bool)]
        self.assertTrue(np.all(sc_cut["rel_t0_s"].to_numpy(dtype=np.float64) <= 10.0))

        full_early_main = scores_full.loc[
            (scores_full["cycle_idx"] == early_leak_cid)
            & (scores_full["branch"] == "p4a_main")
            & (scores_full["rel_t0_s"] <= 10.0)
        ].sort_values("rel_t0_s")
        cut_early_main = sc_cut.loc[sc_cut["branch"] == "p4a_main"].sort_values("rel_t0_s")
        np.testing.assert_allclose(
            cut_early_main["raw_score"].to_numpy(dtype=np.float64),
            full_early_main["raw_score"].to_numpy(dtype=np.float64),
            atol=1e-12,
        )

        # Also verify truncate_p4a(10) catches the early leak at tau=8 without seeing tau > 10.
        trunc_bundle = eval_bundle.truncate_p4a(10)
        scores_trunc = model.score(trunc_bundle, fit_full)
        alarms_trunc = _first_alarm_by_cycle(scores_trunc, thr_full)
        self.assertIn(early_leak_cid, alarms_trunc)
        self.assertEqual(alarms_trunc[early_leak_cid][0], 8.0)

        # 2. Control comparison: turning late branch ON preserves the exact tau=8 early alarm.
        for base_id, late_id in (("B_pair_base", "B_pair_late"), ("B_press_base", "B_press_late")):
            fit_base = model.fit(fit_bundle, configs_by_id[base_id], seed=42)
            fit_late = model.fit(fit_bundle, configs_by_id[late_id], seed=42)
            sc_base = model.score(eval_bundle, fit_base)
            sc_late = model.score(eval_bundle, fit_late)
            thr_base = _calibrate_cycle_order_stat(model.score(cal_bundle, fit_base))
            thr_late = _calibrate_cycle_order_stat(model.score(cal_bundle, fit_late))

            alarms_base = _first_alarm_by_cycle(sc_base, thr_base)
            alarms_late = _first_alarm_by_cycle(sc_late, thr_late)

            self.assertIn(early_leak_cid, alarms_base)
            self.assertIn(early_leak_cid, alarms_late)
            self.assertEqual(alarms_base[early_leak_cid][0], 8.0)
            self.assertEqual(alarms_late[early_leak_cid][0], 8.0)
            self.assertEqual(alarms_late[early_leak_cid][2], "p4a_main")

            # Late-only anomaly is silent in 0..20 (late=False) and caught causally in 23..27 (late=True).
            self.assertNotIn(late_leak_cid, alarms_base)
            self.assertIn(late_leak_cid, alarms_late)
            self.assertGreaterEqual(alarms_late[late_leak_cid][0], 23.0)
            self.assertLess(alarms_late[late_leak_cid][0], 28.0)
            self.assertEqual(alarms_late[late_leak_cid][2], "p4a_late")

        # 3. Pre-exhaust P2/P3 causality: corrupting future temp/valve strictly after p2b_confirm_abs_s
        #    preserves exact P2A and P2B scores and triggers at p2b_confirm_abs_s (< -200 s).
        cfg_early = configs_by_id["B_pair_early"]
        fit_early = model.fit(fit_bundle, cfg_early, seed=42)
        sc_early_full = model.score(eval_bundle, fit_early)
        thr_early = _calibrate_cycle_order_stat(model.score(cal_bundle, fit_early))

        p2b_row_idx = int(np.flatnonzero(eval_bundle.cycles["cycle_idx"].to_numpy() == p2b_leak_cid)[0])
        t_p2a = float(eval_bundle.cycles.loc[p2b_row_idx, "t_p2a_end_s"])
        t_p2b = int(eval_bundle.cycles.loc[p2b_row_idx, "p2b_confirm_abs_s"])

        corrupt_p2b = MachineTelemetry(
            machine=tel.machine,
            starts=tel.starts,
            cycle_idx=tel.cycle_idx,
            y=tel.y,
            days=tel.days,
            dates=tel.dates,
            pressure=tel.pressure.copy(),
            temp=tel.temp.copy(),
            temp_is_fresh=tel.temp_is_fresh.copy(),
            valve=tel.valve.copy() if tel.valve is not None else None,
            valve_source=tel.valve_source,
            temp_source_type=tel.temp_source_type,
            epoch_sec=tel.epoch_sec,
        )
        corrupt_p2b.temp[t_p2b + 1 :] = 195.0
        if corrupt_p2b.valve is not None:
            corrupt_p2b.valve[t_p2b + 1 :] = 100.0
        fresh_p2b = np.zeros_like(corrupt_p2b.temp_is_fresh)
        fresh_p2b[0] = True
        fresh_p2b[1:] = np.abs(corrupt_p2b.temp[1:] - corrupt_p2b.temp[:-1]) > 1e-6
        corrupt_p2b.temp_is_fresh = fresh_p2b

        p2b_mask = np.zeros(len(tel.starts), dtype=bool)
        p2b_mask[special["p2b_early_leak"]] = True
        p2b_cut_bundle = extract_joint_bundle(
            corrupt_p2b,
            fit_ref,
            cfg,
            cycle_mask=p2b_mask,
            split_role="eval",
        )
        sc_early_cut = model.score(p2b_cut_bundle, fit_early)
        validate_per_time_scores(sc_early_cut, p2b_cut_bundle, cfg_early)

        full_p2b_rows = sc_early_full.loc[
            (sc_early_full["cycle_idx"] == p2b_leak_cid)
            & (sc_early_full["branch"] == "early_p2_p3")
            & (sc_early_full["abs_time_s"] <= float(t_p2b))
        ].sort_values("abs_time_s")
        cut_p2b_rows = sc_early_cut.loc[
            (sc_early_cut["branch"] == "early_p2_p3")
            & (sc_early_cut["scorable"])
            & (sc_early_cut["abs_time_s"] <= float(t_p2b))
        ].sort_values("abs_time_s")

        self.assertEqual(len(cut_p2b_rows), 2)
        np.testing.assert_allclose(
            cut_p2b_rows["abs_time_s"].to_numpy(dtype=np.float64),
            [t_p2a, float(t_p2b)],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            cut_p2b_rows["raw_score"].to_numpy(dtype=np.float64),
            full_p2b_rows["raw_score"].to_numpy(dtype=np.float64),
            atol=1e-12,
        )
        # P2A checkpoint stays normal below threshold; P2B checkpoint immediately exceeds threshold.
        self.assertLessEqual(float(cut_p2b_rows["raw_score"].iloc[0]), thr_early)
        self.assertGreater(float(cut_p2b_rows["raw_score"].iloc[1]), thr_early)

        # Also verify bundle-level pre-exhaust truncation (before P3A/P3B/t0 exist) preserves P2A/P2B scores.
        pre_only_bundle = eval_bundle.subset(
            eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64) == p2b_leak_cid,
            split_role="eval",
        )
        for col in ("p3a_temp_dev_at_p_c", "t_p3a_end_s", "p3b_online_slope_c", "p3b_online_peak_abs_s", "anchor_sec"):
            pre_only_bundle.cycles[col] = np.nan
        pre_only_bundle.cycles["anchor_valid"] = False
        sc_pre_only = model.score(pre_only_bundle, fit_early)
        validate_per_time_scores(sc_pre_only, pre_only_bundle, cfg_early)
        early_pre_rows = sc_pre_only.loc[
            (sc_pre_only["branch"] == "early_p2_p3") & (sc_pre_only["scorable"])
        ].sort_values("abs_time_s")
        self.assertEqual(len(early_pre_rows), 2)
        self.assertTrue(bool(early_pre_rows["rel_t0_s"].isna().all()))
        np.testing.assert_allclose(
            early_pre_rows["raw_score"].to_numpy(dtype=np.float64),
            full_p2b_rows["raw_score"].to_numpy(dtype=np.float64),
            atol=1e-12,
        )

    def test_sparse_sampling_missing_values_stay_unscorable(self) -> None:
        model = make_model()
        fx_sp = self.fixture_sparse
        no_early_temp_cids = fx_sp.eval_bundle.cycles.loc[
            fx_sp.eval_bundle.cycles["p4a_export_n_20"].to_numpy(dtype=np.int64) == 0,
            "cycle_idx",
        ].to_numpy(dtype=np.int64)
        self.assertGreaterEqual(no_early_temp_cids.size, 2)

        for cfg_spec in model.list_configs():
            fit_res = model.fit(fx_sp.fit_bundle, cfg_spec, seed=42)
            sc = model.score(fx_sp.eval_bundle, fit_res)
            validate_per_time_scores(sc, fx_sp.eval_bundle, cfg_spec)
            if cfg_spec.requires_valve_p4a:
                self.assertFalse(fit_res.applicable)
                continue
            self.assertTrue(fit_res.applicable)
            main_sc = sc.loc[sc["branch"] == "p4a_main"]
            for cid in no_early_temp_cids:
                sub = main_sc.loc[main_sc["cycle_idx"] == int(cid)]
                self.assertEqual(len(sub), 1)
                self.assertFalse(bool(sub["scorable"].iloc[0]))
                self.assertFalse(math.isfinite(float(sub["raw_score"].iloc[0])))

    def test_cone_md_math_exactness_and_degeneracy_guards(self) -> None:
        rng = np.random.default_rng(77)
        for p in (1, 2, 3, 4):
            a = rng.normal(0.0, 1.0, size=(20, p))
            cov = (a.T @ a) / 20.0 + 0.1 * np.eye(p)
            d_inv = 1.0 / np.sqrt(np.diag(cov))
            corr = cov * np.outer(d_inv, d_inv)
            for signs_arr in (
                np.ones(p, dtype=np.int64),
                np.array([1 if j % 2 == 0 else 0 for j in range(p)], dtype=np.int64),
                np.array([-1 if j % 2 == 1 else 1 for j in range(p)], dtype=np.int64),
            ):
                z = rng.normal(0.0, 1.5, size=(30, p))
                z[0, :] = -2.0 * np.where(signs_arr == 0, 0.0, signs_arr)
                got = solve_cone_mahalanobis(z, corr, signs_arr)
                oracle = _bruteforce_cone_md(z, corr, signs_arr)
                np.testing.assert_allclose(got, oracle, atol=1e-10)
                if np.all(signs_arr != 0):
                    self.assertAlmostEqual(float(got[0]), 0.0, places=12)

        # Degeneracy checks: constant feature, insufficient fit cycles, and tight cond gate.
        model = make_model()
        fx = self.fixture_active
        cfg_press = next(c for c in model.list_configs() if c.config_id == "B_press_base")

        const_fit = fx.fit_bundle.subset(np.ones(fx.fit_bundle.n_cycles, dtype=bool))
        const_fit.curves.press_pos_dev_abs[:, :] = 1.0
        res_const = model.fit(const_fit, cfg_press, seed=42)
        self.assertFalse(res_const.applicable)
        self.assertEqual(res_const.status, "degenerate")
        self.assertIn("constant_feature", res_const.reason)
        sc_const = model.score(fx.eval_bundle, res_const)
        validate_per_time_scores(sc_const, fx.eval_bundle, cfg_press)
        self.assertFalse(bool(sc_const["scorable"].any()))

        tiny_fit = fx.fit_bundle.subset(np.arange(3, dtype=np.int64))
        res_tiny = model.fit(tiny_fit, cfg_press, seed=42)
        self.assertFalse(res_tiny.applicable)
        self.assertEqual(res_tiny.status, "fit_failed")
        self.assertIn("insufficient_fit_cycles", res_tiny.reason)

        # Ill-conditioned covariance guard when shrinkage is turned off on nearly collinear features.
        raw_cfg = load_joint_config(ROOT / "configs" / "joint_md.yaml")
        raw_cfg["model"]["md_min_shrinkage"] = 0.0
        raw_cfg["model"]["max_cond_number"] = 5.0
        tight_model = JointMDModel(config=raw_cfg)
        collinear_fit = fx.fit_bundle.subset(np.ones(fx.fit_bundle.n_cycles, dtype=bool))
        collinear_fit.curves.running_max_traj_dev[:] = (
            collinear_fit.curves.running_max_temp_rise
            + rng.normal(0.0, 1e-4, size=collinear_fit.curves.running_max_temp_rise.shape)
        )
        cfg_pair = next(c for c in tight_model.list_configs() if c.config_id == "B_pair_base")
        res_cond = tight_model.fit(collinear_fit, cfg_pair, seed=42)
        self.assertFalse(res_cond.applicable)
        self.assertEqual(res_cond.status, "degenerate")
        self.assertIn("cond_exceeds_gate", res_cond.reason)

    def test_early_unload_in_10_to_20s_gates_fit_and_score(self) -> None:
        model = make_model()
        cfg = self.fixture_active.cfg
        tel, fit_mask, cal_mask, eval_mask, special = _make_early_unload_telemetry(cfg)

        fit_ref = fit_joint_reference(tel, fit_mask, cfg)
        full_bundle = extract_joint_bundle(tel, fit_ref, cfg, split_role="full", fold_id=0)
        fit_bundle = full_bundle.subset(fit_mask, split_role="fit", fold_id=0)
        cal_bundle = full_bundle.subset(cal_mask, split_role="cal", fold_id=0)
        eval_bundle = full_bundle.subset(eval_mask, split_role="eval", fold_id=0)

        fit_stops = fit_bundle.cycles["p4a_tau_stop_s"].to_numpy(dtype=np.float64)
        self.assertTrue(np.any((fit_stops >= 10.0) & (fit_stops <= 20.0)))
        eval_stops = eval_bundle.cycles["p4a_tau_stop_s"].to_numpy(dtype=np.float64)
        self.assertEqual(float(eval_stops[0]), 14.0)
        self.assertEqual(float(eval_stops[1]), 14.0)
        self.assertEqual(float(eval_stops[2]), 14.0)
        self.assertEqual(float(eval_stops[3]), 26.0)

        # Corrupt all curve channels strictly after before_unload_mask in both fit and eval bundles.
        fit_mut = fit_bundle.subset(np.ones(fit_bundle.n_cycles, dtype=bool), split_role="fit", fold_id=0)
        eval_mut = eval_bundle.subset(np.ones(eval_bundle.n_cycles, dtype=bool), split_role="eval", fold_id=0)
        for bnd in (fit_mut, eval_mut):
            post_mask = ~np.asarray(bnd.curves.before_unload_mask, dtype=bool)
            for fname in (
                "temp_rise",
                "traj_dev",
                "running_max_temp_rise",
                "running_max_traj_dev",
                "press_pos_dev_abs",
                "valve_pprog_dev_abs",
            ):
                arr = getattr(bnd.curves, fname)
                arr[post_mask] = 999.0

        eval_cids = eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        cid_to_pos = {int(cid): pos for pos, cid in enumerate(eval_cids)}
        eval_taus = np.asarray(eval_bundle.curves.p4a_offsets_s, dtype=np.int64)
        tau_to_col = {int(t): idx for idx, t in enumerate(eval_taus)}

        for cfg_spec in model.list_configs():
            res_orig = model.fit(fit_bundle, cfg_spec, seed=42)
            res_mut = model.fit(fit_mut, cfg_spec, seed=42)
            self.assertEqual(res_orig.applicable, res_mut.applicable)
            self.assertEqual(res_orig.status, res_mut.status)
            self.assertTrue(res_orig.applicable)

            p_orig = res_orig.state.p4a_main.params
            p_mut = res_mut.state.p4a_main.params
            assert p_orig is not None and p_mut is not None
            self.assertEqual(p_orig.fit_sample_n, p_mut.fit_sample_n)
            self.assertEqual(p_orig.fit_cycle_n, p_mut.fit_cycle_n)
            np.testing.assert_allclose(p_orig.mean, p_mut.mean, atol=1e-12)
            np.testing.assert_allclose(p_orig.std, p_mut.std, atol=1e-12)
            np.testing.assert_allclose(p_orig.covariance, p_mut.covariance, atol=1e-12)
            np.testing.assert_allclose(p_orig.precision, p_mut.precision, atol=1e-12)
            self.assertAlmostEqual(p_orig.score_center, p_mut.score_center, places=12)
            self.assertAlmostEqual(p_orig.score_scale, p_mut.score_scale, places=12)

            if res_orig.state.p4a_late is not None and res_orig.state.p4a_late.active:
                lp_orig = res_orig.state.p4a_late.params
                lp_mut = res_mut.state.p4a_late.params
                assert lp_orig is not None and lp_mut is not None
                np.testing.assert_allclose(lp_orig.mean, lp_mut.mean, atol=1e-12)
                np.testing.assert_allclose(lp_orig.std, lp_mut.std, atol=1e-12)
                np.testing.assert_allclose(lp_orig.covariance, lp_mut.covariance, atol=1e-12)

            sc_orig = model.score(eval_bundle, res_orig)
            sc_mut = model.score(eval_mut, res_mut)
            validate_per_time_scores(sc_orig, eval_bundle, cfg_spec)
            validate_per_time_scores(sc_mut, eval_mut, cfg_spec)

            self.assertEqual(list(sc_orig["branch"]), list(sc_mut["branch"]))
            self.assertEqual(list(sc_orig["cycle_idx"]), list(sc_mut["cycle_idx"]))
            self.assertEqual(list(sc_orig["scorable"]), list(sc_mut["scorable"]))
            np.testing.assert_allclose(
                sc_orig["rel_t0_s"].to_numpy(dtype=np.float64),
                sc_mut["rel_t0_s"].to_numpy(dtype=np.float64),
                equal_nan=True,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                sc_orig["raw_score"].to_numpy(dtype=np.float64),
                sc_mut["raw_score"].to_numpy(dtype=np.float64),
                equal_nan=True,
                atol=1e-12,
            )

            # Verify exact boundary parity with Routes C and D:
            # p4a_main strictly within before_unload_mask[:, 0..20]; p4a_late within before_unload & late_gate.
            main_sc = sc_orig.loc[(sc_orig["branch"] == "p4a_main") & sc_orig["scorable"]]
            for cid, tau_val in zip(main_sc["cycle_idx"].to_numpy(dtype=np.int64), main_sc["rel_t0_s"].to_numpy(dtype=np.float64)):
                rpos = cid_to_pos[int(cid)]
                cpos = tau_to_col[int(round(float(tau_val)))]
                self.assertTrue(bool(eval_bundle.curves.before_unload_mask[rpos, cpos]))
                self.assertLessEqual(float(tau_val), 20.0)
                self.assertLess(float(tau_val), float(eval_stops[rpos]))

            for early_key in ("early_unload_norm_spike", "early_unload_norm_quiet", "early_unload_leak"):
                cid_early = int(tel.cycle_idx[special[early_key]])
                sub_early = main_sc.loc[main_sc["cycle_idx"] == cid_early]
                self.assertEqual(float(sub_early["rel_t0_s"].max()), 13.0)

            if cfg_spec.uses_late_branch:
                late_all = sc_orig.loc[sc_orig["branch"] == "p4a_late"]
                late_sc = late_all.loc[late_all["scorable"].to_numpy(dtype=bool)]
                for cid, tau_val in zip(late_sc["cycle_idx"].to_numpy(dtype=np.int64), late_sc["rel_t0_s"].to_numpy(dtype=np.float64)):
                    rpos = cid_to_pos[int(cid)]
                    cpos = tau_to_col[int(round(float(tau_val)))]
                    self.assertTrue(bool(eval_bundle.curves.before_unload_mask[rpos, cpos]))
                    self.assertTrue(bool(eval_bundle.curves.late_gate_ok_mask[rpos, cpos]))
                    self.assertGreaterEqual(float(tau_val), 21.0)
                for early_key in ("early_unload_norm_spike", "early_unload_norm_quiet", "early_unload_leak"):
                    cid_early = int(tel.cycle_idx[special[early_key]])
                    sub_l = late_all.loc[late_all["cycle_idx"] == cid_early]
                    self.assertEqual(len(sub_l), 1)
                    self.assertFalse(bool(sub_l["scorable"].iloc[0]))

        # Verify raw telemetry mutation strictly after tau_stop=14 leaves p4a_main scores invariant.
        spike_pos = special["early_unload_norm_spike"]
        spike_cid = int(tel.cycle_idx[spike_pos])
        spike_mark = int(tel.starts[spike_pos]) + 600
        corrupt_tel = MachineTelemetry(
            machine=tel.machine,
            starts=tel.starts,
            cycle_idx=tel.cycle_idx,
            y=tel.y,
            days=tel.days,
            dates=tel.dates,
            pressure=tel.pressure.copy(),
            temp=tel.temp.copy(),
            temp_is_fresh=tel.temp_is_fresh.copy(),
            valve=tel.valve.copy() if tel.valve is not None else None,
            valve_source=tel.valve_source,
            temp_source_type=tel.temp_source_type,
            epoch_sec=tel.epoch_sec,
        )
        corrupt_tel.temp[spike_mark + 14 :] += 80.0
        fresh_c = np.zeros_like(corrupt_tel.temp_is_fresh)
        fresh_c[0] = True
        fresh_c[1:] = np.abs(corrupt_tel.temp[1:] - corrupt_tel.temp[:-1]) > 1e-6
        corrupt_tel.temp_is_fresh = fresh_c
        spike_mask = np.zeros(len(tel.starts), dtype=bool)
        spike_mask[spike_pos] = True
        corrupt_bundle = extract_joint_bundle(corrupt_tel, fit_ref, cfg, cycle_mask=spike_mask, split_role="eval")

        configs_by_id = {c.config_id: c for c in model.list_configs()}
        for cfg_id in ("B_pair_base", "B_press_late"):
            cfg_s = configs_by_id[cfg_id]
            fit_res = model.fit(fit_bundle, cfg_s, seed=42)
            sc_ev = model.score(eval_bundle, fit_res)
            sc_cor = model.score(corrupt_bundle, fit_res)
            validate_per_time_scores(sc_cor, corrupt_bundle, cfg_s)
            ev_rows = sc_ev.loc[(sc_ev["cycle_idx"] == spike_cid) & (sc_ev["branch"] == "p4a_main")].sort_values("rel_t0_s")
            cor_rows = sc_cor.loc[sc_cor["branch"] == "p4a_main"].sort_values("rel_t0_s")
            np.testing.assert_allclose(
                ev_rows["raw_score"].to_numpy(dtype=np.float64),
                cor_rows["raw_score"].to_numpy(dtype=np.float64),
                atol=1e-12,
            )

            # Calibrated alarm check: post-unload +25C P4B spike on cycle 250 must not alarm,
            # while early leak (tau=7 < 14) and late leak (tau=22 < 26 when late=True) trigger honestly.
            thr = _calibrate_cycle_order_stat(model.score(cal_bundle, fit_res))
            self.assertTrue(math.isfinite(thr))
            alarms = _first_alarm_by_cycle(sc_ev, thr)
            self.assertNotIn(spike_cid, alarms)
            self.assertIn(int(tel.cycle_idx[special["early_unload_leak"]]), alarms)
            self.assertEqual(alarms[int(tel.cycle_idx[special["early_unload_leak"]])][0], 7.0)
            late_leak_cid = int(tel.cycle_idx[special["late_unload_leak"]])
            if cfg_s.uses_late_branch:
                self.assertIn(late_leak_cid, alarms)
                self.assertEqual(alarms[late_leak_cid][0], 22.0)
                self.assertEqual(alarms[late_leak_cid][2], "p4a_late")
            else:
                self.assertNotIn(late_leak_cid, alarms)

    def test_vectorized_large_sample_replay_speed(self) -> None:
        model = make_model()
        fx = self.fixture_active
        cfg_spec = next(c for c in model.list_configs() if c.config_id == "B_press_early_late")
        fit_res = model.fit(fx.fit_bundle, cfg_spec, seed=42)
        self.assertTrue(fit_res.applicable)

        n_repeats = 17
        idx = np.tile(np.arange(fx.eval_bundle.n_cycles, dtype=np.int64), n_repeats)
        large_eval = fx.eval_bundle.subset(idx, split_role="eval", fold_id=0)
        large_eval.cycles["cycle_idx"] = np.arange(large_eval.n_cycles, dtype=np.int64)

        t0 = time.perf_counter()
        large_scores = model.score(large_eval, fit_res)
        elapsed = time.perf_counter() - t0

        validate_per_time_scores(large_scores, large_eval, cfg_spec)
        self.assertGreater(len(large_scores), 20000)
        self.assertLess(elapsed, 5.0)


if __name__ == "__main__":
    unittest.main()
