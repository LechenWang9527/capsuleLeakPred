"""T03-B01-R02 Mandatory 10-Test Causal, Drift-Immunity & Regime-Calibration Verification Gate.

Inherits all 8 mandatory R01 tests and adds 2 R02-specific tests:
  - test_09: ShortRef-detrended curve L=4 blind-gap invariance + +5 degC slow-drift FA immunity
  - test_10: Regime-normalized causal calibration zero future leakage + quiet-regime leak recovery

Run:
    .venv/Scripts/python.exe -m unittest discover -s experiments/t03_pinhole_leak/b01_r02_refinement -p "test_*.py" -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_R02_DIR = Path(__file__).resolve().parent
_R01_DIR = _R02_DIR.parent / "b01_observability"
for p in (str(_R02_DIR), str(_R01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_b01_observability import TestT03B01Observability as _BaseR01Tests  # noqa: E402
from r02_clean_engine import (  # noqa: E402
    CLEAN_FEATS,
    CLEAN_IDX,
    EXH_CURVE_LEN,
    VAC_AL_LEN,
    apply_causal_conformal_fast,
    apply_regime_norm_conformal_alarms,
    run_r02_clean_machine,
)
from unsupervised_routes import apply_causal_conformal_alarms  # noqa: E402


class TestT03B01R02Refinement(_BaseR01Tests):
    """All 8 R01 causal & autocorrelation tests + 2 R02 refinement gates (10/10 total)."""

    def test_09_detrended_curve_blind_gap_and_drift_immunity(self) -> None:
        """Corrupting c-1..c-4 curves MUST NOT alter cycle c detrended scores; +5C slow drift must be absorbed."""
        rng = np.random.default_rng(20261230)
        n_c = 450
        starts = np.arange(n_c, dtype=np.float64) * 700.0
        rk = np.array(["REC_A"] * n_c, dtype=object)
        caps = {"has_vacuum": True, "has_valve": False, "has_dm": False}

        # Build baseline exhaust curves with a smooth +5 degC slow seasonal drift starting at c=180
        tau = np.arange(EXH_CURVE_LEN, dtype=np.float64)
        base_curve = -0.02 * tau
        W_exh = np.zeros((n_c, EXH_CURVE_LEN), dtype=np.float64)
        for c in range(n_c):
            drift = 5.0 * min(1.0, max(0.0, (c - 180) / 80.0))
            W_exh[c] = base_curve + drift + rng.normal(0.0, 0.15, size=EXH_CURVE_LEN)

        W_vac = rng.normal(-0.75, 0.02, size=(n_c, VAC_AL_LEN))
        X_clean = np.full((n_c, len(CLEAN_FEATS)), np.nan, dtype=np.float64)
        X_clean[:, CLEAN_IDX["t_to_10bar"]] = rng.normal(40.0, 1.5, size=n_c)
        X_clean[:, CLEAN_IDX["p0_mean"]] = rng.normal(2.2, 0.04, size=n_c)
        X_clean[:, CLEAN_IDX["dt_max_20"]] = np.max(W_exh[:, :21], axis=1)
        X_clean[:, CLEAN_IDX["vac_al_min"]] = np.min(W_vac, axis=1)
        X_clean[:, CLEAN_IDX["vac_al_med30"]] = np.median(W_vac[:, :30], axis=1)
        X_clean[:, CLEAN_IDX["vac_al_rebound"]] = rng.normal(0.05, 0.01, size=n_c)

        out1 = run_r02_clean_machine(
            starts=starts,
            X_clean_raw=X_clean,
            W_exh=W_exh,
            W_vac_al=W_vac,
            regime_keys=rk,
            caps=caps,
            is_high_freq_temp=True,
        )

        # (A) Corrupt strictly inside L=4 blind gap [296..299] before target cycle c=300
        W_exh_mut = W_exh.copy()
        W_exh_mut[296:300, :] += 25.0
        out2 = run_r02_clean_machine(
            starts=starts,
            X_clean_raw=X_clean,
            W_exh=W_exh_mut,
            W_vac_al=W_vac,
            regime_keys=rk,
            caps=caps,
            is_high_freq_temp=True,
        )
        self.assertAlmostEqual(
            float(out1["route_scores"]["R2_M1_DetrExh_RMS"][300]),
            float(out2["route_scores"]["R2_M1_DetrExh_RMS"][300]),
            places=12,
        )
        self.assertAlmostEqual(
            float(out1["route_scores"]["R2_M1_DetrExh_Peak"][300]),
            float(out2["route_scores"]["R2_M1_DetrExh_Peak"][300]),
            places=12,
        )

        # (B) After slow +5C drift settles (c >= 310), ShortRef-detrended RMS must stay quiet (< 1.5)!
        settled_med = float(np.nanmedian(out1["route_scores"]["R2_M1_DetrExh_RMS"][310:]))
        self.assertLess(settled_med, 1.0, f"Detrended RMS failed to absorb +5C drift: med={settled_med:.3f}")

    def test_10_regime_norm_calibration_causal_and_quiet_sensitivity(self) -> None:
        """M3 must have ZERO future leakage and catch quiet-regime leaks missed by global calibration."""
        rng = np.random.default_rng(777)
        n = 1400
        starts = np.arange(n, dtype=np.float64) * 700.0
        # Alternating blocks of Quiet Regime A (sigma=0.25) and Noisy Regime B (sigma=1.50)
        rk = np.array(["QUIET_A" if (i // 100) % 2 == 0 else "NOISY_B" for i in range(n)], dtype=object)
        scores = np.array(
            [abs(rng.normal(0.0, 0.25)) if rk[i] == "QUIET_A" else abs(rng.normal(0.0, 1.50)) for i in range(n)],
            dtype=np.float64,
        )
        # Inject a crystal-clear leak in QUIET_A at c=1220: amplitude 2.4 (>9 sigma for QUIET_A, <2 sigma for NOISY_B!)
        leak_idx = 1220
        assert rk[leak_idx] == "QUIET_A"
        scores[leak_idx] = 2.40

        res_glob = apply_causal_conformal_alarms(scores, starts, rk, alpha=0.005)
        res_fast = apply_causal_conformal_fast(scores, starts, rk, alpha=0.005)
        np.testing.assert_allclose(res_glob["thr_1"], res_fast["thr_1"], equal_nan=True)
        np.testing.assert_array_equal(res_glob["alarm_1"], res_fast["alarm_1"])
        np.testing.assert_allclose(res_glob["thr_2"], res_fast["thr_2"], equal_nan=True)
        np.testing.assert_array_equal(res_glob["alarm_2"], res_fast["alarm_2"])
        res_m3 = apply_regime_norm_conformal_alarms(scores, starts, rk, alpha=0.005)

        # (A) Strict causality: mutating scores strictly AFTER c=1100 must NOT alter M3 at c<=1100
        scores_mut = scores.copy()
        scores_mut[1101:] += 999.0
        res_m3_mut = apply_regime_norm_conformal_alarms(scores_mut, starts, rk, alpha=0.005)
        np.testing.assert_allclose(res_m3["norm_scores"][:1101], res_m3_mut["norm_scores"][:1101], equal_nan=True)
        np.testing.assert_array_equal(res_m3["alarm_1"][:1101], res_m3_mut["alarm_1"][:1101])

        # (B) Quiet-regime sensitivity: Global_Cal misses the 2.40 leak in QUIET_A, while M3 catches it!
        self.assertFalse(bool(res_glob["alarm_1"][leak_idx]), "Expected Global_Cal to miss quiet-regime leak")
        self.assertTrue(bool(res_m3["alarm_1"][leak_idx]), "Expected M3 RegimeNorm_Cal to catch quiet-regime leak")

        # (C) Overall normal FA rate of M3 must stay controlled (<= 10pm on 1200 finite cycles)
        norm_ok = res_m3["ready_1"].copy()
        norm_ok[leak_idx] = False
        fa_pm = 1000.0 * float(np.sum(res_m3["alarm_1"][norm_ok])) / float(np.sum(norm_ok))
        self.assertLessEqual(fa_pm, 10.0, f"M3 FA rate exploded: {fa_pm:.2f}pm")


if __name__ == "__main__":
    unittest.main(verbosity=2)
