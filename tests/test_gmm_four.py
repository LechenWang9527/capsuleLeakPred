"""Regression checks for the retrospective four-method comparison."""
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from capsule_leak_pred.evaluation import gmm_four as bench  # noqa: E402


class FourMethods(unittest.TestCase):
    """Test marginal distance, direction, temporal boundaries and paired stress."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = yaml.safe_load((ROOT / "configs/gmm_four.yaml").read_text(encoding="utf-8"))
        cls.d = bench.read_features(cls.cfg, ROOT)
        cls.train = cls.d.loc[cls.d.meta_start_dt < "2026-11-21"]
        cls.cal = cls.d.loc[cls.d.meta_start_dt.between("2026-11-21", "2026-12-01", inclusive="left")]
        cls.model = bench.fit(cls.train, 5, cls.cfg)

    def test_scores(self) -> None:
        x = np.array([[1., 2., -3., -4., 5., -6.]])
        m, v = np.zeros((1, 6)), np.eye(6)[None]
        for group, direction, expected in [(False, False, 91), (True, False, 61), (True, True, 25)]:
            np.testing.assert_allclose(bench.scores(x, m, v, group, direction), [expected])
        np.testing.assert_allclose(bench.scores(x, np.vstack([m, x]), np.repeat(v, 2, axis=0),
                                                False, False), [0])

    def test_isolation(self) -> None:
        for bad in (self.cal, self.train.assign(target_leak=1)):
            with self.assertRaises(ValueError):
                bench.fit(bad, 5, self.cfg)
        for bad in (self.train, self.cal.assign(target_leak=1), self.d.tail(1)):
            with self.assertRaises(ValueError):
                bench.calibrate(bad, 5, self.cfg, self.model)

    def test_calibration_and_injections(self) -> None:
        limits = bench.calibrate(self.cal, 5, self.cfg, self.model)
        values = bench.evaluate(*bench.predictors(self.cal, 5, self.cfg), *self.model)
        for method, scores in values.items():
            self.assertAlmostEqual(limits[method], np.percentile(scores, 99.5))
        mix = self.model[1]
        self.assertAlmostEqual(sum(mix["weights"]), 1.)
        self.assertGreater(np.linalg.eigvalsh(mix["covs"]).min(), 0)
        x, cold = bench.predictors(self.d, 5, self.cfg)
        mask = ((self.d.meta_start_dt >= "2026-12-04") & self.d.target_leak.eq(0)
                & self.d.meta_cycles_in_run.ge(10)).to_numpy()
        sample = x[mask]
        rows = bench.stress(sample, cold[mask], x[self.d.target_leak.eq(1)][0],
                            self.model, limits, self.cfg, 5)
        np.testing.assert_array_equal(sample, x[mask])
        self.assertEqual(len(rows), 56)
        self.assertTrue(all(r["n"] == 282 and 0 <= r["hits"] <= 282 for r in rows))
