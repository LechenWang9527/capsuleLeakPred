"""Unit & anti-leakage tests for T02 / B02 LOMO-CV pipeline & MiniROCKET transform."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from run_t02_b02_benchmark import (  # noqa: E402
    DeterministicMiniRocket1D,
    evaluate_scores_on_target_machine,
)


class TestT02B02(unittest.TestCase):
    def test_minirocket_deterministic_and_shape(self) -> None:
        rng = np.random.default_rng(1)
        W = rng.normal(0.0, 1.0, size=(200, 91)).astype(np.float32)
        mr1 = DeterministicMiniRocket1D(n_biases_per_kernel=2, dilations=(1, 2, 4), seed=99).fit(W)
        mr2 = DeterministicMiniRocket1D(n_biases_per_kernel=2, dilations=(1, 2, 4), seed=99).fit(W)
        F1 = mr1.transform(W[:50])
        F2 = mr2.transform(W[:50])
        self.assertEqual(F1.shape, (50, 3 * 84 * 2))
        np.testing.assert_allclose(F1, F2, rtol=0.0, atol=0.0)
        self.assertGreaterEqual(float(F1.min()), 0.0)
        self.assertLessEqual(float(F1.max()), 1.0)

    def test_layer3_conformal_calibration_bounds_fa_and_catches_injected_leak(self) -> None:
        """On i.i.d. normal scores + 1 injected high-score leak, Layer 3 enforces low FA and hits leak."""
        rng = np.random.default_rng(2026)
        n_cal = 250
        n_ev = 400
        n_tot = n_cal + n_ev
        cps = [10, 20, 30]
        rcid = np.repeat(np.arange(n_tot, dtype=np.int64), len(cps))
        rcp = np.tile(np.asarray(cps, dtype=np.int32), n_tot)
        scores = rng.normal(0.0, 1.0, size=len(rcid))

        # Inject a leak at eval cycle idx = n_cal + 150 rising at cp=20
        lk_cid = n_cal + 150
        scores[(rcid == lk_cid) & (rcp >= 20)] = 12.0

        split_role = np.array(["cal"] * n_cal + ["eval"] * n_ev, dtype=object)
        is_leak = np.zeros(n_tot, dtype=bool)
        is_leak[lk_cid] = True
        is_ref = ~is_leak
        ev_ids = np.array(["E1" if i == lk_cid else "" for i in range(n_tot)], dtype=object)

        lake = {
            "row_cycle_idx": rcid,
            "row_checkpoint_s": rcp,
            "cycle_split_role": split_role,
            "cycle_recipes": np.full(n_tot, "R1", dtype=object),
            "cycle_is_ref": is_ref,
            "cycle_is_leak": is_leak,
            "cycle_event_ids": ev_ids,
            "cycle_starts": np.arange(n_tot, dtype=np.int64) * 800,
            "cycle_anchor_sec": np.arange(n_tot, dtype=np.float64) * 800 + 700,
        }
        srow, erows, _ = evaluate_scores_on_target_machine(lake, scores, alpha=0.005)
        self.assertEqual(srow["first_tire_hit"], "1/1")
        self.assertEqual(erows[0]["first_hit_tau_s"], 20.0)
        self.assertLessEqual(srow["ref_fa_per_1000"], 15.0)


if __name__ == "__main__":
    unittest.main()
