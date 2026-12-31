"""Unit & adversarial stress tests for T02-B06 Universal Drift-Resilient Calibrator."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
B04_DIR = ROOT / "experiments/t02_fleet_learning/b04_high_recall_10pm"
for p in (str(THIS_DIR), str(B04_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from universal_calibrator import (
    DEFAULT_RECIPE_ID,
    run_online_c1_calibration,
    sanitize_raw_channels,
)


def _make_synthetic_stream(
    n_cal: int = 240,
    eval_scores: list[float] | None = None,
    eval_rises: list[float] | None = None,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    eval_scores = eval_scores or [0.0] * 100
    eval_rises = eval_rises or [0.5] * len(eval_scores)
    n_ev = len(eval_scores)
    n = n_cal + n_ev

    roles = ["cal"] * n_cal + ["eval"] * n_ev
    starts = np.arange(n, dtype=np.float64) * 800.0
    anchors = starts + 650.0
    split = pd.DataFrame({"cycle_idx": np.arange(n), "start_s": starts, "anchor_s": anchors, "role": roles})
    recipes = np.array(["R1"] * n, dtype=object)

    cal_s = rng.normal(loc=-4.0, scale=0.6, size=n_cal)
    cal_r = rng.uniform(0.0, 1.2, size=n_cal)

    rows = []
    for i in range(n):
        sc = float(cal_s[i]) if i < n_cal else float(eval_scores[i - n_cal])
        ri = float(cal_r[i]) if i < n_cal else float(eval_rises[i - n_cal])
        ex = max(0.0, ri - 0.5)
        rows.append((i, 15.0, sc, True, (ri >= 2.5 and ex >= 1.5), ri, ex, 0.5))
    cp = pd.DataFrame(rows, columns=["cycle_idx", "tau", "score", "eligible", "physical", "rise", "excess", "bg_q95"])
    return split, cp, recipes


class TestUniversalCalibrator(unittest.TestCase):
    def test_01_strict_causality_all_modes(self):
        rng = np.random.default_rng(123)
        ev_s = rng.normal(-4.0, 0.7, size=120).tolist()
        ev_r = rng.uniform(0.0, 3.0, size=120).tolist()
        split, cp, recs = _make_synthetic_stream(220, ev_s, ev_r)
        probe_idx = 220 + 55

        for mode in ("U1", "U2a", "U2b", "U2c", "U3"):
            r1 = run_online_c1_calibration(split, cp, recs, mode=mode)
            cp2 = cp.copy()
            # Massively corrupt all future cycles > probe_idx
            cp2.loc[cp2["cycle_idx"] > probe_idx, "score"] = 999.0
            cp2.loc[cp2["cycle_idx"] > probe_idx, "rise"] = 50.0
            cp2.loc[cp2["cycle_idx"] > probe_idx, "physical"] = True
            r2 = run_online_c1_calibration(split, cp2, recs, mode=mode)
            np.testing.assert_allclose(r1["threshold"][: probe_idx + 1], r2["threshold"][: probe_idx + 1], equal_nan=True)
            np.testing.assert_array_equal(r1["alarm"][: probe_idx + 1], r2["alarm"][: probe_idx + 1])

    def test_02_anti_masking_consecutive_true_leaks(self):
        """5 consecutive true leaks (rise >= 10C) must ALL be caught (5/5), zero queue pollution."""
        rng = np.random.default_rng(7)
        ev_s = rng.normal(-4.0, 0.6, size=60).tolist()
        ev_r = rng.uniform(0.0, 1.0, size=60).tolist()
        # Inject 5 consecutive true leaks at eval indices 30..34
        for k in range(30, 35):
            ev_s[k] = 2.5
            ev_r[k] = 12.0
        split, cp, recs = _make_synthetic_stream(240, ev_s, ev_r)
        for mode in ("U1", "U2a", "U2b", "U2c", "U3"):
            res = run_online_c1_calibration(split, cp, recs, mode=mode)
            hits = res["alarm"][240 + 30 : 240 + 35]
            self.assertEqual(int(hits.sum()), 5, f"{mode} masked consecutive true leaks: {hits}")
            if mode in ("U2b", "U2c", "U3"):
                self.assertEqual(res["quarantined_true_count"], 5)
                self.assertEqual(res["mild_admitted_count"], 0)

    def test_03_mild_drift_recovery_without_storm(self):
        """Sustained 40-cycle mild drift (rise=3.2C) must adapt smoothly and then recover."""
        rng = np.random.default_rng(99)
        # 20 normal -> 45 mild-drifted (score slightly above cal max ~-2.1, rise=3.2C) -> 60 recovered normal -> 1 real leak
        ev_s = rng.normal(-4.0, 0.5, size=20).tolist()
        ev_r = [0.5] * 20
        for _ in range(45):
            ev_s.append(float(rng.normal(-1.8, 0.35)))
            ev_r.append(3.2)
        ev_s.extend(rng.normal(-4.0, 0.5, size=60).tolist())
        ev_r.extend([0.5] * 60)
        # Final real weak-to-medium leak after recovery
        ev_s.append(1.5)
        ev_r.append(10.0)

        split, cp, recs = _make_synthetic_stream(240, ev_s, ev_r)
        res_u1 = run_online_c1_calibration(split, cp, recs, mode="U1")
        res_u2b = run_online_c1_calibration(split, cp, recs, mode="U2b")
        res_u2c = run_online_c1_calibration(split, cp, recs, mode="U2c")
        drift_fa_u1 = int(res_u1["alarm"][240 + 20 : 240 + 65].sum())
        drift_fa_u2b = int(res_u2b["alarm"][240 + 20 : 240 + 65].sum())
        drift_fa_u2c = int(res_u2c["alarm"][240 + 20 : 240 + 65].sum())
        self.assertLess(drift_fa_u2b, drift_fa_u1)
        self.assertLessEqual(drift_fa_u2c, 6, f"U2c failed to quell mild drift quickly: {drift_fa_u2c}")
        self.assertTrue(bool(res_u2b["alarm"][-1]), "Post-recovery true leak missed by U2b!")
        self.assertTrue(bool(res_u2c["alarm"][-1]), "Post-recovery true leak missed by U2c!")

    def test_04_weak_isolated_and_double_first_tire_leak_preserved(self):
        """2 consecutive weak leaks (rise=3.5C, logit=-1.2 < 0) must BOTH alarm (2/2)."""
        rng = np.random.default_rng(11)
        ev_s = rng.normal(-4.0, 0.5, size=40).tolist()
        ev_r = [0.5] * 40
        for idx in (20, 21):
            ev_s[idx] = -1.2
            ev_r[idx] = 3.5
        split, cp, recs = _make_synthetic_stream(240, ev_s, ev_r)
        for mode in ("U1", "U2a", "U2b", "U2c", "U3"):
            res = run_online_c1_calibration(split, cp, recs, mode=mode)
            self.assertEqual(int(res["alarm"][240 + 20 : 240 + 22].sum()), 2, f"{mode} missed weak 2-tire leak")

    def test_05_sentinel_and_missing_recipe_sanitization(self):
        raw = {
            "temp": np.array([-999.9, 60.5, 850.0, 61.2, 0.0, 300.0]),
            "pressure": np.array([15.0, 16.0, 16.0, 16.0, 16.0, 16.0]),
            "barcode": np.array([1001.0, 1001.0, 1001.0, 1001.0, np.nan, 1002.0]),
            "recipe": np.full(6, np.nan),
        }
        clean, meta = sanitize_raw_channels(raw)
        self.assertEqual(meta["n_sentinel_masked"], 4)
        self.assertFalse(meta["recipe_present"])
        self.assertEqual(int(np.isfinite(clean["temp"]).sum()), 2)
        # Missing recipe stays NaN so Engine 1 v2 safely disables instead of mixing recipes
        self.assertTrue(np.all(np.isnan(clean["recipe"])))

    def test_06_u3_blocks_early_cliff_at_15_20s(self):
        split, cp, recs = _make_synthetic_stream(220, [0.5, 0.5], [4.0, 4.0])
        cp.loc[cp["cycle_idx"] == 220, ["tau", "bg_q95"]] = [15.0, 5.0]  # cliff already started at 15s!
        cp.loc[cp["cycle_idx"] == 221, ["tau", "bg_q95"]] = [15.0, 0.8]  # quiet background -> real leak!
        res = run_online_c1_calibration(split, cp, recs, mode="U3")
        self.assertFalse(bool(res["alarm"][220]), "U3 failed to suppress cliff at tau=15s")
        self.assertTrue(bool(res["alarm"][221]), "U3 suppressed valid quiet-background leak at tau=15s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
