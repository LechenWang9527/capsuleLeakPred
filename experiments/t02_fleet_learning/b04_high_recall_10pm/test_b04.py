"""Strict unit tests for T02-B04 causal engines, thermodynamic guards, and NP fusion."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from engines import (
    calibrate_scalar_branch,
    consec_2of2_diagnostic,
    fuse_distributed_np,
    hot_start_early_cooling,
    mid_cycle_balance,
    phase_aligned_wide_exhaust,
)
from engines_r02 import (
    CausalRollingConformal,
    decide_rolling_conformal_branch,
    hot_start_early_cooling_v2,
)

CFG_PATH = Path(__file__).with_name("config_r01.json")
CFG_R02_PATH = Path(__file__).with_name("config_r02.json")


def _load_cfg() -> dict:
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


def _make_synthetic_press(
    n_cycles: int = 80,
    cycle_len: int = 800,
    cadence: int = 10,
    *,
    with_valve: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    L = n_cycles * cycle_len + 200
    temp = np.full(L, 55.0, dtype=np.float64)
    pres = np.full(L, 0.0, dtype=np.float64)
    valve = np.full(L, 0.0, dtype=np.float64) if with_valve else None
    barcode = np.zeros(L, dtype=np.int64)
    recipe = np.full(L, 1001.0, dtype=np.float64)

    starts = []
    anchors = []
    roles = []
    for c in range(n_cycles):
        s0 = c * cycle_len
        a = s0 + 700
        starts.append(s0)
        anchors.append(float(a))
        roles.append("fit" if c < 30 else ("cal" if c < 55 else "eval"))
        barcode[s0 : s0 + cycle_len] = 10000 + c

        # Charging ramp: reaches 16 bar at s0 + 50
        pres[s0 + 20 : s0 + 50] = np.linspace(0.0, 16.5, 30)
        pres[s0 + 50 : a] = np.linspace(16.5, 12.0, a - (s0 + 50)) + rng.normal(0, 0.03, a - (s0 + 50))
        pres[a : a + 10] = np.linspace(12.0, 0.0, 10)
        if valve is not None:
            valve[s0 + 50 : a] = 20.0 + rng.normal(0, 0.5, a - (s0 + 50))

        # Normal hot start (100C -> cooling down to 70C by s0+80 -> 55C hold -> normal warm-up after a+25)
        t_cyc = np.full(cycle_len, 55.0, dtype=np.float64)
        t_cyc[:30] = 100.0 + rng.normal(0, 0.8)
        t_cyc[30:50] = np.linspace(100.0, 72.0, 20)
        t_cyc[50:80] = 72.0 + rng.normal(0, 0.8)
        t_cyc[80:700] = 55.0 + rng.normal(0, 0.3)
        # Normal warm-up after exhaust +25s
        t_cyc[700:725] = 55.0
        t_cyc[725:760] = np.linspace(55.0, 80.0, 35)
        # Apply 10s zero-order hold with random phase 0..9
        if cadence > 1:
            phase = int(rng.integers(0, cadence))
            held = np.empty_like(t_cyc)
            cur = t_cyc[0]
            for t in range(cycle_len):
                if (t - phase) % cadence == 0:
                    cur = t_cyc[t]
                held[t] = cur
            t_cyc = held
        temp[s0 : s0 + cycle_len] = t_cyc

    split = pd.DataFrame(
        {"cycle_idx": np.arange(n_cycles), "start_s": starts, "anchor_s": anchors, "role": roles}
    )
    raw: dict[str, np.ndarray] = {"temp": temp, "pressure": pres, "barcode": barcode, "recipe": recipe}
    if valve is not None:
        raw["valve"] = valve
    return split, raw


class TestB04CausalEngines(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _load_cfg()
        self.cfg["min_cal"] = 20

    def test_01_early_cooling_causal_prefix_invariance(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=60, cadence=1)
        df_full = hot_start_early_cooling(split, raw, self.cfg)
        # Corrupt everything after cycle 40's decision offset (start + offset + 1)
        c_test = 40
        cut = int(split.loc[c_test, "start_s"]) + int(df_full.loc[c_test, "e1_offset_s"]) + 1
        raw_corrupt = {k: v.copy() for k, v in raw.items()}
        raw_corrupt["temp"][cut:] = 999.0
        raw_corrupt["pressure"][cut:] = 0.0
        df_corrupt = hot_start_early_cooling(split.iloc[: c_test + 1].copy(), raw_corrupt, self.cfg)
        self.assertAlmostEqual(
            float(df_full.loc[c_test, "e1_score"]),
            float(df_corrupt.loc[c_test, "e1_score"]),
            places=12,
        )

    def test_02_hot_start_gate_blocks_cold_start_burst(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=70, cadence=1)
        # Inject CU914/CU512-like cold start burst on cycles 55..60 (T_init=56C, T_later=56C, drop=0C!)
        for c in range(55, 61):
            s0 = int(split.loc[c, "start_s"])
            raw["temp"][s0 : s0 + 120] = 56.0
        df = hot_start_early_cooling(split, raw, self.cfg)
        sub = df.iloc[55:61]
        self.assertFalse(bool(sub["e1_gate_pass"].any()), "Cold-start burst must be blocked by hot-start gate")
        self.assertTrue(np.all(sub["e1_score"].to_numpy() == 0.0))

    def test_03_hot_start_gate_passes_real_hot_leak(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=70, cadence=1)
        # Inject CUG07-like real hot leak on cycle 60: hot start 100C, stays hot 92C at h..h+30 (normal 72C)
        s0 = int(split.loc[60, "start_s"])
        raw["temp"][s0 : s0 + 30] = 100.0
        raw["temp"][s0 + 50 : s0 + 80] = 92.0
        df = hot_start_early_cooling(split, raw, self.cfg)
        self.assertTrue(bool(df.loc[60, "e1_gate_pass"]))
        self.assertGreater(float(df.loc[60, "e1_score"]), 5.0)

    def test_04_phase_exhaust_causal_invariance(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=70, cadence=10)
        df_full, _ = phase_aligned_wide_exhaust(split, raw, self.cfg)
        c_test = 60
        cut = int(split.loc[c_test, "anchor_s"]) + 46
        raw_corrupt = {k: v.copy() for k, v in raw.items()}
        raw_corrupt["temp"][cut:] = 250.0
        df_corrupt, _ = phase_aligned_wide_exhaust(split.iloc[: c_test + 1].copy(), raw_corrupt, self.cfg)
        self.assertAlmostEqual(
            float(df_full.loc[c_test, "e3_score"]),
            float(df_corrupt.loc[c_test, "e3_score"]),
            places=12,
        )

    def test_05_phase_alignment_catches_late_leak_rejects_normal_ramp(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=95, cadence=10, seed=7)
        # Inject clear leak spike at anchor + 28s (+35C above baseline) on cycle 90
        a90 = int(split.loc[90, "anchor_s"])
        raw["temp"][a90 + 28 : a90 + 45] = 95.0
        df, _ = phase_aligned_wide_exhaust(split, raw, self.cfg)
        self.assertGreater(float(df.loc[90, "e3_score"]), 3.0)
        # Normal eval cycles should mostly be 0.0
        eval_norm = df.iloc[60:89]["e3_score"].to_numpy()
        self.assertLess(float(np.mean(eval_norm > 2.0)), 0.05)

    def test_06_mid_balance_graceful_missing_valve(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=60, with_valve=False)
        df = mid_cycle_balance(split, raw, self.cfg)
        self.assertTrue(df["e2_score"].isna().all())
        self.assertTrue((df["e2_reason"] == "no_valve").all())

    def test_07_mid_balance_causal_invariance(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=60, with_valve=True)
        df_full = mid_cycle_balance(split, raw, self.cfg)
        c_test = 50
        cut = int(split.loc[c_test, "anchor_s"]) - 29
        raw_c = {k: v.copy() for k, v in raw.items()}
        raw_c["valve"][cut:] = 99.0
        raw_c["pressure"][cut:] = 0.0
        df_c = mid_cycle_balance(split.iloc[: c_test + 1].copy(), raw_c, self.cfg)
        self.assertAlmostEqual(
            float(df_full.loc[c_test, "e2_score"]),
            float(df_c.loc[c_test, "e2_score"]),
            places=12,
        )

    def test_08_np_calibration_budget_monotonicity(self) -> None:
        rng = np.random.default_rng(123)
        scores = np.abs(rng.normal(0, 1, 500))
        cal_mask = np.ones(500, dtype=bool)
        thr_5pm, _, _ = calibrate_scalar_branch(scores, cal_mask, 0.005, min_cal=100)
        thr_10pm, _, _ = calibrate_scalar_branch(scores, cal_mask, 0.010, min_cal=100)
        self.assertLessEqual(thr_10pm, thr_5pm)
        # Empirical strict > FA rate on cal must be <= alpha
        self.assertLessEqual(float(np.mean(scores > thr_10pm)), 0.010)

    def test_08b_small_alpha_clamps_to_empirical_max_not_inf(self) -> None:
        scores = np.linspace(0.0, 2.0, 150)
        cal_mask = np.ones(150, dtype=bool)
        thr, n_cal, clamped = calibrate_scalar_branch(scores, cal_mask, 0.0025, min_cal=100)
        self.assertEqual(n_cal, 150)
        self.assertTrue(clamped)
        self.assertAlmostEqual(thr, 2.0, places=12)

    def test_09_fusion_gracefully_handles_missing_mid_branch(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=90, with_valve=False)
        e1 = hot_start_early_cooling(split, raw, self.cfg)
        e2 = mid_cycle_balance(split, raw, self.cfg)
        e3, e3_ev = phase_aligned_wide_exhaust(split, raw, self.cfg)
        # Dummy C1 checkpoints
        cp_rows = []
        rng = np.random.default_rng(11)
        for c in range(len(split)):
            cp_rows.append(
                {
                    "cycle_idx": c, "tau": 10.0, "score": float(rng.normal(-5.0, 0.5)),
                    "eligible": True, "physical": False, "rise": 0.2, "excess": 0.1,
                }
            )
        cp = pd.DataFrame(cp_rows)
        res = fuse_distributed_np(
            split, cp, e1, e2, e3, e3_ev, self.cfg,
            {"c1": 0.5, "mid": 0.5}, alpha_total=0.010,
        )
        # Mid branch disabled -> c1 takes full 1.0 weight without crashing
        self.assertIn("c1", res["meta"])
        self.assertNotIn("mid", res["meta"])
        self.assertAlmostEqual(res["meta"]["c1"]["alpha"], 0.010, places=9)

    def test_10_consec_2of2_only_triggers_on_pair(self) -> None:
        split, raw = _make_synthetic_press(n_cycles=80)
        rng = np.random.default_rng(99)
        scores = np.abs(rng.normal(0, 1, 80))
        scores[60] = 10.0  # isolated single spike
        scores[70] = 10.0  # consecutive pair
        scores[71] = 10.0
        offsets = np.full(80, 100.0)
        recipes = np.full(80, 1001.0)
        al, _, _ = consec_2of2_diagnostic(split, scores, offsets, recipes, self.cfg)
        self.assertFalse(bool(al[60]), "Isolated spike must not trigger 2-of-2")
        self.assertFalse(bool(al[70]), "First of pair must not trigger 2-of-2")
        self.assertTrue(bool(al[71]), "Second of consecutive pair must trigger 2-of-2")

    def test_11_r02_adaptive_window_keeps_fast_charging_and_is_causal(self) -> None:
        cfg_r2 = json.loads(CFG_R02_PATH.read_text(encoding="utf-8"))
        split, raw = _make_synthetic_press(n_cycles=60, cadence=1)
        # Force fast charging (reaches 16 bar at s0 + 18s < 30s)
        for c in range(len(split)):
            s0 = int(split.loc[c, "start_s"])
            raw["pressure"][s0 : s0 + 18] = np.linspace(0.0, 16.5, 18)
            raw["pressure"][s0 + 18 : s0 + 60] = 16.5
        df_full = hot_start_early_cooling_v2(split, raw, cfg_r2)
        self.assertTrue((df_full.iloc[25:]["e1_reason"] == "valid").all(), "Fast-charging cycles (h=18s) must remain valid")
        # Future corruption invariance
        c_test = 40
        cut = int(split.loc[c_test, "start_s"]) + int(df_full.loc[c_test, "e1_offset_s"]) + 1
        raw_c = {k: v.copy() for k, v in raw.items()}
        raw_c["temp"][cut:] = 999.0
        raw_c["pressure"][cut:] = 0.0
        df_c = hot_start_early_cooling_v2(split.iloc[: c_test + 1].copy(), raw_c, cfg_r2)
        self.assertAlmostEqual(float(df_full.loc[c_test, "e1_score"]), float(df_c.loc[c_test, "e1_score"]), places=12)

    def test_12_r02_rolling_conformal_outlier_guard_and_causality(self) -> None:
        q = CausalRollingConformal(maxlen=200)
        for x in np.linspace(0.0, 1.5, 199):
            q.append(float(x))
        q.append(9.5)  # single freak cal outlier
        thr = q.threshold(alpha=0.004, z_floor=3.0)
        self.assertAlmostEqual(thr, 3.0, places=6, msg="Single freak outlier must not freeze threshold at 9.5")
        # Verify rolling decision does not depend on future eval scores
        cfg_r2 = json.loads(CFG_R02_PATH.read_text(encoding="utf-8"))
        cfg_r2["min_cal"] = 20
        split, _ = _make_synthetic_press(n_cycles=80)
        rng = np.random.default_rng(77)
        scores = np.abs(rng.normal(0, 0.8, 80))
        scores[65] = 4.5
        scores_fut = scores.copy()
        scores_fut[66:] = 50.0
        off = np.full(80, 60.0)
        rec = np.full(80, 1001.0)
        r1 = decide_rolling_conformal_branch(split, scores, off, rec, cfg_r2, alpha=0.004)
        r2 = decide_rolling_conformal_branch(split, scores_fut, off, rec, cfg_r2, alpha=0.004)
        self.assertEqual(bool(r1["alarm"][65]), bool(r2["alarm"][65]))
        self.assertAlmostEqual(float(r1["threshold"][65]), float(r2["threshold"][65]), places=12)


if __name__ == "__main__":
    unittest.main()
