"""Unit tests for B03 RecipeBucketThresholdPolicy invariants."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from recipe_policy import RecipeBucketThresholdPolicy, replay_score_matrices_causal  # noqa: E402


class TestB03RecipePolicy(unittest.TestCase):
    def _make_mat(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(scores)
        mat = np.full((n, 5), np.nan, dtype=np.float64)
        mat[:, 2] = scores
        valid = np.isfinite(mat)
        return mat, valid

    def test_missing_recipe_bit_for_bit_matches_m0(self) -> None:
        rng = np.random.default_rng(7)
        cal = rng.normal(0.5, 0.3, size=220)
        ev = rng.normal(0.6, 0.5, size=300)
        ev[50] = 9.0
        mat, val = self._make_mat(ev)
        cids = np.arange(len(ev), dtype=np.int64)

        p_m0 = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
        p_m0.seed_from_calibration(cal, None)
        out_m0 = replay_score_matrices_causal(p_m0, cycle_idx=cids, recipes=[""] * len(ev), score_mat=mat, valid_mat=val)

        p_r1 = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=False)
        p_r1.seed_from_calibration(cal, [""] * len(cal))
        out_r1 = replay_score_matrices_causal(p_r1, cycle_idx=cids, recipes=[""] * len(ev), score_mat=mat, valid_mat=val)

        np.testing.assert_array_equal(out_m0["alarm"], out_r1["alarm"])
        np.testing.assert_allclose(out_m0["threshold"], out_r1["threshold"], rtol=0, atol=1e-12)

    def test_future_truncation_causality(self) -> None:
        rng = np.random.default_rng(13)
        cal = rng.normal(0.5, 0.4, size=220)
        ev = np.concatenate([rng.normal(0.2, 0.1, size=240), rng.normal(2.0, 0.5, size=100)])
        recs = ["REC_B"] * 240 + ["REC_C"] * 100
        mat, val = self._make_mat(ev)
        cids = np.arange(len(ev), dtype=np.int64)

        p_full = RecipeBucketThresholdPolicy()
        p_full.seed_from_calibration(cal, ["REC_A"] * len(cal))
        out_full = replay_score_matrices_causal(p_full, cycle_idx=cids, recipes=recs, score_mat=mat, valid_mat=val)

        cut = 250
        p_tr = RecipeBucketThresholdPolicy()
        p_tr.seed_from_calibration(cal, ["REC_A"] * len(cal))
        out_tr = replay_score_matrices_causal(
            p_tr, cycle_idx=cids[:cut], recipes=recs[:cut], score_mat=mat[:cut], valid_mat=val[:cut]
        )
        np.testing.assert_array_equal(out_full["alarm"][:cut], out_tr["alarm"])
        np.testing.assert_allclose(out_full["threshold"][:cut], out_tr["threshold"], rtol=0, atol=1e-12)

    def test_cross_recipe_isolation_and_aba_instant_restore(self) -> None:
        rng = np.random.default_rng(21)
        # Recipe A is quiet (around 0.2), Recipe B is noisy (around 2.0)
        cal_a = rng.normal(0.2, 0.1, size=220)
        ev_b = rng.normal(2.0, 0.3, size=250)
        ev_a_ret = rng.normal(0.2, 0.1, size=30)
        ev = np.concatenate([ev_b, ev_a_ret])
        recs = ["REC_B"] * len(ev_b) + ["REC_A"] * len(ev_a_ret)
        mat, val = self._make_mat(ev)
        cids = np.arange(len(ev), dtype=np.int64)

        pol = RecipeBucketThresholdPolicy()
        pol.seed_from_calibration(cal_a, ["REC_A"] * len(cal_a))
        thr_a_init, _, _ = pol.get_threshold("REC_A")
        out = replay_score_matrices_causal(pol, cycle_idx=cids, recipes=recs, score_mat=mat, valid_mat=val)

        # Returning to REC_A on cycle 250 must INSTANTLY restore REC_A's exact clean threshold!
        self.assertAlmostEqual(float(out["threshold"][len(ev_b)]), thr_a_init, places=10)
        self.assertEqual(out["mode"][len(ev_b)], "recipe_graduated")

    def test_robust_floor_blocks_single_cal_spike_lockin(self) -> None:
        rng = np.random.default_rng(31)
        cal = rng.normal(0.5, 0.3, size=220)
        cal[150] = 88.8  # simulate CU214 #432 single cold-dip outlier
        pol_raw = RecipeBucketThresholdPolicy(robust_cal_floor=False)
        pol_raw.seed_from_calibration(cal, ["R1"] * len(cal))
        pol_rob = RecipeBucketThresholdPolicy(robust_cal_floor=True)
        pol_rob.seed_from_calibration(cal, ["R1"] * len(cal))

        self.assertGreater(pol_raw.machine_floor_h0, 80.0)
        self.assertLess(pol_rob.machine_floor_h0, 3.0)

    def test_anti_masking_5_consecutive_leaks_after_switch(self) -> None:
        rng = np.random.default_rng(99)
        cal = rng.normal(0.5, 0.3, size=220)
        ev = rng.normal(0.4, 0.2, size=50)
        # Inject 5 consecutive leaks right at position 5 of brand-new recipe
        ev[5:10] = [25.0, 32.0, 28.0, 35.0, 22.0]
        recs = ["NEW_REC"] * len(ev)
        mat, val = self._make_mat(ev)
        cids = np.arange(len(ev), dtype=np.int64)

        pol = RecipeBucketThresholdPolicy()
        pol.seed_from_calibration(cal, ["OLD_REC"] * len(cal))
        out = replay_score_matrices_causal(pol, cycle_idx=cids, recipes=recs, score_mat=mat, valid_mat=val)

        self.assertTrue(bool(np.all(out["alarm"][5:10])), "All 5 injected leaks after switch must alarm!")
        self.assertEqual(pol.buckets["NEW_REC"].quarantined_n, 5)
        self.assertTrue(all(x < 5.0 for x in pol.buckets["NEW_REC"].clean_scores), "Zero leaks admitted!")


if __name__ == "__main__":
    unittest.main()
