"""Anti-leakage & invariant unit tests for T02 / B02-R2 cliff-free FA control."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from run_t02_b02_fa_control import (  # noqa: E402
    build_fast_training_dataset,
    compute_cliff_free_eligibility,
    compute_physical_plausibility,
    evaluate_gated_scores,
)


def _make_dummy_lake(n_cycles: int, n_feat: int, fnames: list[str], *, leak_cids: tuple[int, ...] = (), n_cal: int = 60) -> dict:
    cps = [10, 20, 40, 60]
    rcid = np.repeat(np.arange(n_cycles, dtype=np.int64), len(cps))
    rcp = np.tile(np.asarray(cps, dtype=np.int32), n_cycles)
    X = np.zeros((len(rcid), n_feat), dtype=np.float32)
    X[:, fnames.index("tau_cp")] = rcp.astype(np.float32)
    X[:, fnames.index("t_quiet_s")] = 20.0
    X[:, fnames.index("bg_q95_at_tau")] = np.where(rcp <= 20, 0.5, 8.0)
    X[:, fnames.index("bg_q95_look10")] = np.where(rcp <= 20, 1.0, 12.0)
    X[:, fnames.index("rise_max_upto_tau")] = 0.5
    X[:, fnames.index("excess_max_q95env")] = 0.2

    role = np.array(["fit"] * 40 + ["cal"] * n_cal + ["eval"] * (n_cycles - 40 - n_cal), dtype=object)
    is_leak = np.zeros(n_cycles, dtype=bool)
    for c in leak_cids:
        is_leak[c] = True
    is_ref = ~is_leak
    ev_ids = np.array([f"E{i}" if is_leak[i] else "" for i in range(n_cycles)], dtype=object)
    return {
        "row_cycle_idx": rcid,
        "row_checkpoint_s": rcp,
        "X": X,
        "cycle_split_role": role,
        "cycle_recipes": np.full(n_cycles, "R1", dtype=object),
        "cycle_is_ref": is_ref,
        "cycle_is_leak": is_leak,
        "cycle_near_leak_buf": is_leak.copy(),
        "cycle_event_ids": ev_ids,
        "cycle_starts": np.arange(n_cycles, dtype=np.int64) * 800,
        "cycle_anchor_sec": np.arange(n_cycles, dtype=np.float64) * 800 + 700,
    }


class TestT02B02FAControl(unittest.TestCase):
    FNAMES = [
        "tau_cp", "t_quiet_s", "tau_minus_t_quiet", "bg_q95_at_tau", "bg_q95_look10",
        "rise_max_upto_tau", "rise_at_tau", "excess_max_q95env", "z_loc_max", "fpca_z_long",
    ]

    def test_cliff_free_gate_blocks_post_cliff_and_allows_cold_60s(self) -> None:
        X = np.zeros((4, len(self.FNAMES)), dtype=np.float32)
        # Row 0: cp=15s (always allowed)
        X[0, 0] = 15; X[0, 3] = 5.0; X[0, 4] = 10.0
        # Row 1: cp=40s on early-warm cliff (blocked)
        X[1, 0] = 40; X[1, 3] = 6.0; X[1, 4] = 12.0
        # Row 2: cp=60s on cold quiet press (allowed)
        X[2, 0] = 60; X[2, 3] = 1.8; X[2, 4] = 2.2
        # Row 3: cp=30s approaching cliff within 10s lookahead (blocked)
        X[3, 0] = 30; X[3, 3] = 1.5; X[3, 4] = 6.5
        elig = compute_cliff_free_eligibility(X, self.FNAMES)
        self.assertEqual(elig.tolist(), [True, False, True, False])

    def test_unlabeled_fit_target_never_uses_target_labels_or_eval_rows(self) -> None:
        m1 = _make_dummy_lake(120, len(self.FNAMES), self.FNAMES, leak_cids=(90,))
        # Target machine has a leak inside eval (cid=95) and an extreme spike inside fit (cid=10)
        mt = _make_dummy_lake(120, len(self.FNAMES), self.FNAMES, leak_cids=(10, 95))
        # Put extreme 25C spike on fit cid=10 so spike guard must exclude it WITHOUT checking is_leak!
        mt["X"][mt["row_cycle_idx"] == 10, self.FNAMES.index("rise_max_upto_tau")] = 25.0
        # Put distinct sentinel value on eval/cal rows of target machine so we verify 0 enter training
        mt["X"][mt["row_cycle_idx"] >= 40, self.FNAMES.index("fpca_z_long")] = 9999.0

        lakes = {"M1": m1, "MT": mt}
        col_idx = np.arange(len(self.FNAMES), dtype=np.int64)

        # Even if we flip is_leak completely on MT, training output must be 100% bit-identical!
        X1, y1, w1 = build_fast_training_dataset(
            lakes, ["M1"], self.FNAMES, col_idx, cliff_free_only=True,
            enable_cliff_aug=False, unlabeled_fit_target_machine="MT", seed=7,
        )
        # Verify zero cal/eval rows of MT entered training
        self.assertFalse(np.any(X1[:, self.FNAMES.index("fpca_z_long")] > 9000.0))
        # Verify extreme spike in fit (25C) was excluded from negatives
        self.assertFalse(np.any(X1[y1 == 0, self.FNAMES.index("rise_max_upto_tau")] >= 15.0))

        mt["cycle_is_leak"][:] = True  # adversarial flip of ALL target labels
        mt["cycle_is_ref"][:] = False
        X2, y2, w2 = build_fast_training_dataset(
            lakes, ["M1"], self.FNAMES, col_idx, cliff_free_only=True,
            enable_cliff_aug=False, unlabeled_fit_target_machine="MT", seed=7,
        )
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(w1, w2)

    def test_physical_gate_blocks_zero_rise_noise_but_passes_real_leak(self) -> None:
        lk = _make_dummy_lake(180, len(self.FNAMES), self.FNAMES, leak_cids=(140,), n_cal=60)
        scores = np.full(len(lk["row_cycle_idx"]), -5.0, dtype=np.float64)
        # High-score zero-rise false alarm candidate on normal eval cid=120
        scores[(lk["row_cycle_idx"] == 120) & (lk["row_checkpoint_s"] == 20)] = -1.0
        # Real thermal leak on cid=140 at cp=20
        m_lk = (lk["row_cycle_idx"] == 140) & (lk["row_checkpoint_s"] == 20)
        lk["X"][m_lk, self.FNAMES.index("rise_max_upto_tau")] = 10.0
        lk["X"][m_lk, self.FNAMES.index("excess_max_q95env")] = 8.0
        scores[m_lk] = 3.0

        srow, _ = evaluate_gated_scores(
            lk, scores, self.FNAMES, alpha=0.005,
            apply_cliff_free_gate=True, apply_physical_gate=True, fleet_score_floor=-2.0,
        )
        self.assertEqual(srow["ref_fa"], 0)
        self.assertEqual(srow["first_tire_hit"], "1/1")


if __name__ == "__main__":
    unittest.main()
