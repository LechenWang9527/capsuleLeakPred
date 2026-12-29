"""Unit & anti-leakage verification tests for T02 Layer 1 causal features."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from features_t02 import (  # noqa: E402
    BANNED_FEATURE_NAMES,
    CHECKPOINTS,
    build_machine_causal_feature_table,
)


def _make_synthetic_machine(
    *,
    n_cycles: int = 80,
    cycle_len: int = 800,
    t0_rel: int = 700,
    early_warm: bool = False,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    L = n_cycles * cycle_len + 200
    temp = np.full(L, 60.0, dtype=np.float64)
    press = np.full(L, 16.0, dtype=np.float64)
    valve = np.full(L, 20.0, dtype=np.float64)
    starts = np.arange(n_cycles, dtype=np.int64) * cycle_len
    days = (starts // 86400).astype(np.int64)
    anch = (starts + t0_rel).astype(np.float64)

    for i in range(n_cycles):
        s0 = int(starts[i])
        t0 = int(anch[i])
        press[s0 : s0 + 50] = np.linspace(1.0, 16.0, 50)
        press[t0 - 60 : t0] = 9.0
        press[t0 : s0 + cycle_len] = 0.1
        valve[s0 : s0 + 50] = 80.0 + rng.normal(0.0, 1.0, 50)
        valve[s0 + 50 : t0] = 20.0 + rng.normal(0.0, 0.5, t0 - s0 - 50)
        valve[t0 : s0 + cycle_len] = 5.0
        # 10s step-held temperature
        t_cycle = 60.0 + rng.normal(0.0, 0.15, size=cycle_len)
        if early_warm:
            for tau in range(20, 80):
                t_cycle[t0_rel + tau] += (tau - 19) * 0.7
        # Quantize to 10s hold
        for j in range(0, cycle_len, 10):
            t_cycle[j : j + 10] = t_cycle[j]
        temp[s0 : s0 + cycle_len] = t_cycle

    fpca_smat = np.abs(rng.normal(0.2, 0.3, size=(n_cycles, 30)))
    fpca_vmat = np.ones((n_cycles, 30), dtype=bool)
    recipes = np.full(n_cycles, "R1", dtype=object)
    return {
        "temp": temp,
        "pressure": press,
        "valve": valve,
        "starts": starts,
        "days": days,
        "anchor_sec": anch,
        "recipes": recipes,
        "fpca_smat": fpca_smat,
        "fpca_vmat": fpca_vmat,
    }


class TestT02Features(unittest.TestCase):
    def test_strict_causal_truncation_and_downtime_invariance(self) -> None:
        """Mutating cycle i AFTER checkpoint tau=20 OR stretching post-cycle downtime by 4000s
        must produce BIT-IDENTICAL feature vectors and waveforms for all checkpoints <= 20s!"""
        d1 = _make_synthetic_machine(n_cycles=45, seed=1)
        d2 = {k: v.copy() for k, v in d1.items()}

        # Mutate last cycle (cid=44) wildly after tau=20s AND simulate 4000s bladder-change downtime
        cid_t = 44
        t0 = int(d2["anchor_sec"][cid_t])
        d2["temp"][t0 + 21 : t0 + 90] += 80.0
        d2["pressure"][t0 + 21 : t0 + 90] = 0.0
        d2["valve"][t0 + 21 : t0 + 90] = 99.0
        d2["fpca_smat"][cid_t, 21:] = 999.0

        out1 = build_machine_causal_feature_table(machine="M1", fit_end_day=1, **d1)
        out2 = build_machine_causal_feature_table(machine="M1", fit_end_day=1, **d2)

        self.assertTrue(BANNED_FEATURE_NAMES.isdisjoint(set(out1["feature_names"])))
        m1 = (out1["cycle_idx"] == cid_t) & (out1["checkpoint_s"] <= 20)
        m2 = (out2["cycle_idx"] == cid_t) & (out2["checkpoint_s"] <= 20)
        self.assertEqual(int(np.sum(m1)), 3)  # checkpoints 10, 15, 20
        np.testing.assert_allclose(out1["X"][m1], out2["X"][m2], rtol=0.0, atol=0.0, equal_nan=True)
        np.testing.assert_allclose(out1["W"][m1], out2["W"][m2], rtol=0.0, atol=0.0, equal_nan=True)

    def test_dual_scale_separates_slow_drift_from_sudden_jump(self) -> None:
        """Slow multi-cycle pre-temp drift should have high pre_t_z_long but near-zero pre_t_z_short,
        whereas a sudden single-cycle jump has BOTH high long and short z-scores."""
        d = _make_synthetic_machine(n_cycles=70, seed=3)
        # Shift last 8 cycles' curing & pre-exhaust temp up by +3.0C (slow ambient/mold drift)
        for cid in range(62, 70):
            s0 = int(d["starts"][cid])
            d["temp"][s0 : s0 + 790] += 3.0
        out = build_machine_causal_feature_table(machine="M_DRIFT", fit_end_day=1, **d)
        fn = out["feature_names"]
        i_zl = fn.index("pre_t_z_long")
        i_zs = fn.index("pre_t_z_short")

        # First shifted cycle (cid=62): sudden jump -> BOTH long & short high
        r62 = out["X"][(out["cycle_idx"] == 62) & (out["checkpoint_s"] == 20)][0]
        self.assertGreater(float(r62[i_zl]), 3.0)
        self.assertGreater(float(r62[i_zs]), 3.0)

        # 8th drifted cycle (cid=69): settled slow drift -> long still high, short near 0!
        r69 = out["X"][(out["cycle_idx"] == 69) & (out["checkpoint_s"] == 20)][0]
        self.assertGreater(float(r69[i_zl]), 3.0)
        self.assertLess(abs(float(r69[i_zs])), 1.0)

    def test_quiet_horizon_distinguishes_cold_vs_early_warming(self) -> None:
        d_cold = _make_synthetic_machine(n_cycles=50, early_warm=False, seed=10)
        d_warm = _make_synthetic_machine(n_cycles=50, early_warm=True, seed=11)
        o_cold = build_machine_causal_feature_table(machine="COLD", fit_end_day=1, **d_cold)
        o_warm = build_machine_causal_feature_table(machine="WARM", fit_end_day=1, **d_warm)
        self.assertGreaterEqual(int(o_cold["cycle_t_quiet"][45]), 50)
        self.assertLessEqual(int(o_warm["cycle_t_quiet"][45]), 20)

    def test_repressurization_blocks_later_checkpoints(self) -> None:
        d = _make_synthetic_machine(n_cycles=40, seed=5)
        # Repressurize cycle 35 at tau=22s -> checkpoints 25..60 must NOT be emitted
        t0 = int(d["anchor_sec"][35])
        d["pressure"][t0 + 22 : t0 + 95] = 10.0
        out = build_machine_causal_feature_table(machine="REP", fit_end_day=1, **d)
        cps = out["checkpoint_s"][out["cycle_idx"] == 35].tolist()
        self.assertEqual(cps, [10, 15, 20])


if __name__ == "__main__":
    unittest.main()
