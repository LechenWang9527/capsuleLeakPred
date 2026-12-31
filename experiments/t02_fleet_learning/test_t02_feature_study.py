"""Unit & strict-causality tests for T02 / B02-R3 exhaust-phase extra features & FPCA horizon fix."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from exhaust_features_extra import (  # noqa: E402
    EXTRA_FEATURE_NAMES,
    apply_fpca_horizon_fix,
    extract_exhaust_extra_features,
)
from run_t02_b02_fa_control import build_fast_training_dataset  # noqa: E402


class TestExhaustExtraFeatures(unittest.TestCase):
    BASE_NAMES = [
        "tau_cp", "rise_max_upto_tau", "rise_max_0_20",
        "z_loc_max", "z_short_max", "onset_tau_exc2c", "fpca_at_tau",
    ]

    def _build_synthetic(self, *, mutate_after_20: bool = False, stretch_downtime: int = 0) -> np.ndarray:
        n_c = 15
        cps = [10, 20, 40]
        base_len = 800
        starts = np.arange(n_c, dtype=np.int64) * base_len
        if stretch_downtime > 0:
            starts[12:] += stretch_downtime
        L = int(starts[-1]) + base_len + 200
        pressure = np.full(L, 16.0, dtype=np.float64)
        anch = starts.astype(np.float64) + 600.0
        for cid in range(n_c):
            t0 = int(anch[cid])
            # Linear depressurization 6 -> 0 bar in 12s, then flat vacuum
            for k in range(61):
                pressure[t0 + k] = max(0.0, 6.0 - 0.5 * k)
        if mutate_after_20:
            t0_11 = int(anch[11])
            pressure[t0_11 + 21 : t0_11 + 50] = 1.5  # strong mutation strictly AFTER tau=20

        rcid = np.repeat(np.arange(n_c, dtype=np.int64), len(cps))
        rcp = np.tile(np.asarray(cps, dtype=np.int32), n_c)
        X = np.zeros((len(rcid), len(self.BASE_NAMES)), dtype=np.float32)
        X[:, 0] = rcp.astype(np.float32)
        X[:, 5] = 99.0
        W = np.zeros((len(rcid), 91), dtype=np.float32)
        return extract_exhaust_extra_features(
            temp=np.full_like(pressure, 60.0), pressure=pressure,
            starts=starts,
            anchor_sec=anch,
            recipes=["R1"] * n_c,
            row_cycle_idx=rcid,
            row_checkpoint_s=rcp,
            X_base=X,
            W_base=W,
            base_feature_names=self.BASE_NAMES,
        )

    def test_strict_causal_truncation_and_downtime_invariance(self) -> None:
        e_base = self._build_synthetic(mutate_after_20=False, stretch_downtime=0)
        e_mut = self._build_synthetic(mutate_after_20=True, stretch_downtime=0)
        e_down = self._build_synthetic(mutate_after_20=False, stretch_downtime=4000)

        # Row for cycle 11, cp=20 is index 11*3 + 1 = 34
        np.testing.assert_allclose(e_base[34], e_mut[34], equal_nan=True)
        np.testing.assert_allclose(e_base[34], e_down[34], equal_nan=True)
        # Row for cycle 11, cp=40 is index 35 -> MUST detect the post-20s rebound mutation!
        i_reb = EXTRA_FEATURE_NAMES.index("p_rebound_upto_tau_z_short")
        self.assertGreater(float(e_mut[35, i_reb]), float(e_base[35, i_reb]) + 5.0)

    def test_fpca_horizon_fix_masks_only_gt_29s(self) -> None:
        X = np.zeros((3, len(self.BASE_NAMES)), dtype=np.float32)
        X[:, 0] = [15.0, 29.0, 40.0]
        X[:, 6] = [1.2, 2.3, 0.0]
        Xf = apply_fpca_horizon_fix(X, self.BASE_NAMES)
        self.assertAlmostEqual(float(Xf[0, 6]), 1.2, places=5)
        self.assertAlmostEqual(float(Xf[1, 6]), 2.3, places=5)
        self.assertTrue(np.isnan(float(Xf[2, 6])))

    def test_pressure_pool_admits_early_warming_normal_cycles(self) -> None:
        """Regression test (review bug #1): normal early-warming cycles rising +28C at cp=60s
        (but quiet 0C at cp<=20s) MUST be admitted into the rolling exhaust-pressure pool."""
        n_c = 40
        cps = [10, 20, 60]
        starts = np.arange(n_c, dtype=np.int64) * 800
        L = int(starts[-1]) + 900
        pressure = np.full(L, 16.0, dtype=np.float64)
        anch = starts.astype(np.float64) + 600.0
        for cid in range(n_c):
            t0 = int(anch[cid])
            for k in range(61):
                pressure[t0 + k] = max(0.0, 6.0 - 0.5 * k)

        rcid = np.repeat(np.arange(n_c, dtype=np.int64), len(cps))
        rcp = np.tile(np.asarray(cps, dtype=np.int32), n_c)
        fnames = list(self.BASE_NAMES) + ["excess_max_0_20"]
        X = np.zeros((len(rcid), len(fnames)), dtype=np.float32)
        X[:, 0] = rcp.astype(np.float32)
        # Normal early-warming press: 28C rise by cp=60s, but 0.5C at cp<=20s!
        X[:, 1] = np.where(rcp == 60, 28.0, 0.5)
        X[:, 2] = 0.5
        X[:, 5] = 99.0
        X[:, 7] = 0.1  # excess_max_0_20 = 0.1C
        W = np.zeros((len(rcid), 91), dtype=np.float32)

        temp = np.full_like(pressure, 60.0)
        for t0 in anch.astype(int):
            temp[t0 + 30 : t0 + 61] += 28.0
        # The first five cycles have no feature rows. The next two have a
        # boundary blowout at second 29 and a missing temperature respectively.
        temp[int(anch[5]) + 29] += 15.0
        temp[int(anch[6]) : int(anch[6]) + 30] = np.nan
        keep = rcid >= 5
        rcid, rcp, X, W = rcid[keep], rcp[keep], X[keep], W[keep]
        out, stats = extract_exhaust_extra_features(
            temp=temp,
            pressure=pressure, starts=starts, anchor_sec=anch, recipes=["R1"] * n_c,
            row_cycle_idx=rcid, row_checkpoint_s=rcp, X_base=X, W_base=W,
            base_feature_names=fnames, return_stats=True,
        )
        self.assertEqual(stats["eligible_cycles"], 35)
        self.assertEqual(stats["admitted_cycles"], 33)
        j = EXTRA_FEATURE_NAMES.index("p_at_tau_z_short")
        self.assertTrue(np.all(np.isnan(out[rcid < 12, j])))
        self.assertTrue(np.all(np.isfinite(out[rcid == 12, j])))
        # After 10 warm-up cycles, p_at_tau_z_short and p_min_upto_tau_z_short must be finite!
        i_pat = EXTRA_FEATURE_NAMES.index("p_at_tau_z_short")
        i_pmin = EXTRA_FEATURE_NAMES.index("p_min_upto_tau_z_short")
        tail_mask = rcid >= 15
        self.assertTrue(np.all(np.isfinite(out[tail_mask, i_pat])))
        self.assertTrue(np.all(np.isfinite(out[tail_mask, i_pmin])))

    def test_cliff_aug_co_updates_derived_features(self) -> None:
        """All augmented measurements must come from one eligible training row."""
        fnames = [
            "tau_cp", "t_quiet_s", "bg_q95_at_tau", "bg_q95_look10", "bg_scale_at_tau",
            "rise_max_upto_tau", "rise_at_tau", "rise_max_0_20", "rise_max_21_tau",
            "excess_max_q95env", "excess_at_q95env",
            "z_loc_max", "z_loc_at_tau", "z_loc_21_tau", "z_loc_mean_last5",
            "z_short_max", "z_short_at_tau", "temp_slope_last10s",
            "onset_tau_exc2c", "frac_tau_exc2c", "fpca_z_long",
            "z_area_upto_tau", "z_max_step_jump", "z_short_ratio_to_long",
            "late_rise_gain_20_tau", "temp_press_lag_s",
        ]
        n_rows = 20
        X = np.zeros((n_rows, len(fnames)), dtype=np.float32)
        X[:, fnames.index("tau_cp")] = 40.0
        X[:, fnames.index("t_quiet_s")] = 15.0
        X[:, fnames.index("bg_q95_at_tau")] = 10.0
        X[:, fnames.index("bg_q95_look10")] = 18.0
        X[:, fnames.index("bg_scale_at_tau")] = 1.5
        # Distinct measured times and matching pressure lags detect column mixing.
        onset = np.arange(21, 21 + n_rows)
        for name in ("rise_max_upto_tau", "rise_at_tau", "rise_max_21_tau", "late_rise_gain_20_tau"):
            X[:, fnames.index(name)] = 13.0
        for name in ("excess_at_q95env", "excess_max_q95env", "z_loc_max", "z_loc_at_tau",
                     "z_loc_21_tau", "z_short_max", "z_short_at_tau", "z_max_step_jump"):
            X[:, fnames.index(name)] = 3.0
        X[:, fnames.index("z_loc_mean_last5")] = 3.0 * np.minimum(41 - onset, 5) / 5
        X[:, fnames.index("z_area_upto_tau")] = 3.0 * (41 - onset)
        X[:, fnames.index("z_short_ratio_to_long")] = 1
        X[:, fnames.index("onset_tau_exc2c")] = onset
        X[:, fnames.index("frac_tau_exc2c")] = (41 - onset) / 41
        X[:, fnames.index("temp_press_lag_s")] = onset - 12
        lk = {
            "row_cycle_idx": np.arange(n_rows, dtype=np.int64),
            "row_checkpoint_s": np.full(n_rows, 40, dtype=np.int32),
            "X": X,
            "cycle_is_leak": np.zeros(n_rows, dtype=bool),
            "cycle_is_ref": np.ones(n_rows, dtype=bool),
            "cycle_near_leak_buf": np.zeros(n_rows, dtype=bool),
            "cycle_split_role": np.full(n_rows, "eval", dtype=object),
            "cycle_event_ids": np.full(n_rows, "", dtype=object),
        }
        col_idx = np.arange(len(fnames), dtype=np.int64)
        X_tr, y_tr, _ = build_fast_training_dataset(
            {"M1": lk}, ["M1"], fnames, col_idx, cliff_free_only=False, enable_cliff_aug=True, seed=42
        )
        Xa = X_tr[n_rows:]
        order = np.argsort(Xa[:, fnames.index("onset_tau_exc2c")])
        np.testing.assert_array_equal(Xa[order], X)
        self.assertFalse(y_tr.any())
        hit2 = Xa[:, fnames.index("excess_max_q95env")] >= 2.0
        self.assertTrue(np.any(hit2))
        self.assertTrue(np.all(Xa[hit2, fnames.index("onset_tau_exc2c")] < 90.0))
        self.assertTrue(np.all(Xa[hit2, fnames.index("frac_tau_exc2c")] > 0.0))
        self.assertTrue(np.all(Xa[hit2, fnames.index("temp_press_lag_s")] < 90.0))
        self.assertTrue(np.all(Xa[hit2, fnames.index("z_short_max")] > 0.5))
        self.assertTrue(np.all(Xa[hit2, fnames.index("z_max_step_jump")] > 0.5))
        self.assertTrue(np.all(Xa[hit2, fnames.index("z_area_upto_tau")] > 1.0))
        self.assertTrue(np.all(Xa[hit2, fnames.index("z_loc_mean_last5")] > 0.4))
        self.assertTrue(np.all(Xa[hit2, fnames.index("late_rise_gain_20_tau")] > 1.0))


    def test_no_measured_cliff_does_not_fabricate_one(self) -> None:
        from cliff_negatives import sample_cliff_rows

        names = ["tau_cp", "t_quiet_s", "bg_q95_at_tau", "bg_q95_look10", "excess_at_q95env"]
        rows = np.array([[40, 15, 10, 18, 0], [40, 15, 10, 18, np.nan]])
        pick = sample_cliff_rows(rows, names, np.random.default_rng(42), cliff_free_only=False)
        self.assertEqual(pick.size, 0)


if __name__ == "__main__":
    unittest.main()
