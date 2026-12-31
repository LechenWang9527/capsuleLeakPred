"""Regression cases for first-tire identification and causal pressure matching."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_first_tire as ft  # noqa: E402


class TestFirstTire(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = json.loads(ft.CONFIG.read_text(encoding="utf-8"))

    def test_pressure_matching_is_strictly_historical(self) -> None:
        pair = np.array([[16.5, 10.]] * 20 + [[16.5, 12.], [16.3, 20.], [16.5, 80.]])
        rec = np.repeat("A", len(pair))
        scores = ft.valve_residuals(pair, rec, self.cfg)
        self.assertTrue(np.isnan(scores.z[19]))
        self.assertEqual(scores.z[20], 4.)
        self.assertTrue(np.isnan(scores.z[21]))
        rec[20] = "B"
        self.assertTrue(np.isnan(ft.valve_residuals(pair, rec, self.cfg).z[20]))

    def test_no_later_cycle_can_change_a_plateau(self) -> None:
        p = np.r_[np.full(400, 16.5), np.full(300, 12.), np.zeros(100)]
        v = np.r_[np.full(400, 20.), np.full(300, 8.), np.full(100, 99.)]
        values = ft.plateau_means(p, v, np.array([0, 710]), np.array([700, 750]), self.cfg)
        np.testing.assert_allclose(values["high_late"][0], [16.5, 20.])
        np.testing.assert_allclose(values["hold"][0], [12., 8.])
        for stage in values.values():
            self.assertTrue(np.isnan(stage[1]).all())

    def test_first_before_filtering_and_past_only_calibration(self) -> None:
        first = ft.first_mask(np.array(["e", "e", ""]), np.array([True, True, False]),
                              np.array([2, 0, 3]))
        np.testing.assert_array_equal(first, [False, True, False])
        role = pd.Series(["fit", "cal", "eval"])
        scores = pd.Series([1., 2., 900.])
        self.assertEqual(ft.threshold(scores, role, 2), 2.)
        self.assertEqual(ft.threshold(scores, role, 3), np.inf)

    def test_union_bounds_do_not_double_count(self) -> None:
        df = pd.DataFrame({
            "machine": "A", "role": ["cal", "eval", "eval", "eval", "eval"],
            "recipe": "r", "valid": True, "ref": [False, True, True, False, False],
            "first": [False, False, False, True, True], "leak": [False, False, False, True, True],
            "possible": [False, True, False, True, False],
            "valve": [1., 2., 2., 2., 2.], "trained": [1., 0., 0., 0., 0.],
        })
        base = pd.DataFrame([dict(ref_total=2, ref_scorable=2, ref_fa=1, first_hits=1,
                                  n_events=2, leak_tires=2)], index=["A"])
        summary = ft.evaluate(df, {**self.cfg, "min_calibration": 1}, base)
        self.assertEqual(summary.union_first.tolist(), [2, 1])
        self.assertEqual(summary.union_fa_min.tolist(), [2, 1])
        self.assertEqual(summary.union_fa_max.tolist(), [2, 1])


if __name__ == "__main__":
    unittest.main()
