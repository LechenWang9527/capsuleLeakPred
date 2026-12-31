"""Mandatory 8-test causal, anti-leakage, physical-direction & anti-autocorrelation suite for T03-B01."""

from __future__ import annotations

import unittest

import numpy as np

from pinhole_physics_features import (
    FEAT_IDX,
    detect_hardware_capabilities,
    extract_machine_physics,
    extract_single_cycle_physics,
)
from unsupervised_routes import (
    apply_causal_conformal_alarms,
    estimate_ar1_phi,
    run_blind_unsupervised_machine,
)


def _make_synthetic_press(
    n_cycles: int = 80,
    *,
    with_valve: bool = True,
    with_vacuum: bool = True,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Generate clean synthetic 1Hz press telemetry with realistic P0/P1/P2/P3/P4A/P4B phases."""
    rng = np.random.default_rng(seed)
    cyc_len = 820
    total_s = n_cycles * cyc_len + 200
    P = np.zeros(total_s, dtype=np.float64)
    T = np.full(total_s, 62.0, dtype=np.float64)
    V = np.zeros(total_s, dtype=np.float64) if with_valve else None
    starts = np.arange(n_cycles, dtype=np.int64) * cyc_len
    recipes = np.full(n_cycles, "REC_A", dtype=object)

    for c in range(n_cycles):
        s = int(starts[c])
        # P0 shaping [0..35], P1 ramp [35..55], P2 high [55..320], P3 mid [320..700], P4A/B [700..780]
        P[s : s + 35] = 0.4 + rng.normal(0, 0.02, 35)
        P[s + 35 : s + 55] = np.linspace(0.4, 16.5, 20)
        P[s + 55 : s + 320] = 16.5 - np.linspace(0.0, 0.15, 265) + rng.normal(0, 0.015, 265)
        P[s + 320 : s + 700] = 12.0 - np.linspace(0.0, 0.20, 380) + rng.normal(0, 0.02, 380)
        P[s + 700 : s + 707] = np.linspace(12.0, 0.5, 7)
        if with_vacuum:
            P[s + 707 : s + 765] = -0.30 + rng.normal(0, 0.02, 58)
            P[s + 765 : s + 800] = 0.0
        else:
            P[s + 707 : s + 800] = 0.02 + np.abs(rng.normal(0, 0.01, 93))

        T[s : s + 700] = 62.0 + rng.normal(0, 0.15, 700)
        T[s + 700 : s + 730] = 62.0 + np.linspace(0.0, 0.6, 30) + rng.normal(0, 0.15, 30)
        T[s + 730 : s + 780] = 62.6 + np.linspace(0.0, 12.0, 50) + rng.normal(0, 0.3, 50)

        if V is not None:
            V[s + 35 : s + 65] = 48.0 + rng.normal(0, 1.0, 30)
            V[s + 65 : s + 320] = 20.0 + rng.normal(0, 0.6, 255)
            V[s + 320 : s + 700] = 6.0 + rng.normal(0, 0.3, 380)

    return P, T, V, starts, recipes


class TestT03B01Observability(unittest.TestCase):
    """8 mandatory anti-leakage, causality, physical-direction & autocorrelation tests."""

    def test_01_future_truncation_invariance(self) -> None:
        """Mutating telemetry strictly AFTER anchor + 30s must NOT alter P0-P3 or <=30s features."""
        P, T, V, starts, _ = _make_synthetic_press(n_cycles=10, with_valve=True, with_vacuum=True)
        caps = detect_hardware_capabilities(P, V, None)
        s = int(starts[5])
        a = s + 703
        f1, w1, _, _ = extract_single_cycle_physics(
            pressure=P, temp=T, valve=V, setpoint=None, dm_temp=None, start_sec=s, anchor_sec=a, caps=caps
        )
        P2, T2, V2 = P.copy(), T.copy(), V.copy() if V is not None else None
        P2[a + 31 :] = 999.0
        T2[a + 31 :] = 999.0
        if V2 is not None:
            V2[a + 31 :] = 99.0
        f2, w2, _, _ = extract_single_cycle_physics(
            pressure=P2, temp=T2, valve=V2, setpoint=None, dm_temp=None, start_sec=s, anchor_sec=a, caps=caps
        )
        for nm in ("t_to_10bar", "p1_v_mean", "p2_v_mean", "p2_dp100s", "p3_std", "dt_max_20", "dt_max_30", "dt_slope_15_30"):
            self.assertAlmostEqual(float(f1[FEAT_IDX[nm]]), float(f2[FEAT_IDX[nm]]), places=9, msg=f"Leak in {nm}")
        np.testing.assert_allclose(w1[:31], w2[:31], equal_nan=True)

    def test_02_next_cycle_start_and_downtime_invariance(self) -> None:
        """Stretching downtime / mutating cycle c+1 must produce IDENTICAL cycle c features & curves."""
        P, T, V, starts, recipes = _make_synthetic_press(n_cycles=12, with_valve=True, with_vacuum=True)
        out1 = extract_machine_physics(pressure=P, temp=T, starts=starts, valve=V, recipes=recipes)

        # Insert a 4000s downtime gap right after cycle 5 ends (at starts[6])
        pad = 4000
        cut = int(starts[6])
        P2 = np.concatenate([P[:cut], np.zeros(pad), P[cut:]])
        T2 = np.concatenate([T[:cut], np.full(pad, 40.0), T[cut:]])
        V2 = np.concatenate([V[:cut], np.zeros(pad), V[cut:]]) if V is not None else None
        starts2 = starts.copy()
        starts2[6:] += pad
        out2 = extract_machine_physics(pressure=P2, temp=T2, starts=starts2, valve=V2, recipes=recipes)

        np.testing.assert_allclose(out1["X_raw"][5], out2["X_raw"][5], equal_nan=True)
        np.testing.assert_allclose(out1["W_exh"][5], out2["W_exh"][5], equal_nan=True)
        np.testing.assert_allclose(out1["W_vac"][5], out2["W_vac"][5], equal_nan=True)

    def test_03_blind_gap_4_prevents_recent_pinhole_poisoning(self) -> None:
        """Corrupting cycles c-1..c-4 with massive spikes MUST NOT change cycle c's baseline or score."""
        P, T, V, starts, recipes = _make_synthetic_press(n_cycles=70, with_valve=True, with_vacuum=True)
        ext1 = extract_machine_physics(pressure=P, temp=T, starts=starts, valve=V, recipes=recipes)
        res1 = run_blind_unsupervised_machine(
            starts=starts,
            X_raw=ext1["X_raw"],
            W_exh=ext1["W_exh"],
            W_vac=ext1["W_vac"],
            aux=ext1["aux"],
            regime_keys=ext1["regime_keys"],
            caps=ext1["caps"],
            blind_gap=4,
        )
        # Inject massive leaks into cycles 61, 62, 63, 64 (c-4 .. c-1 relative to c=65)
        X_mut = ext1["X_raw"].copy()
        W_mut = ext1["W_exh"].copy()
        X_mut[61:65, :] += 50.0
        W_mut[61:65, :] += 50.0
        res2 = run_blind_unsupervised_machine(
            starts=starts,
            X_raw=X_mut,
            W_exh=W_mut,
            W_vac=ext1["W_vac"],
            aux=ext1["aux"],
            regime_keys=ext1["regime_keys"],
            caps=ext1["caps"],
            blind_gap=4,
        )
        np.testing.assert_allclose(res1["Z_short"][65], res2["Z_short"][65], equal_nan=True)
        np.testing.assert_allclose(res1["Z_long"][65], res2["Z_long"][65], equal_nan=True)
        self.assertAlmostEqual(float(res1["route_scores"]["U2_Exh_SPE30"][65]), float(res2["route_scores"]["U2_Exh_SPE30"][65]), places=9)

    def test_04_one_sided_physical_clamping_blocks_cooling_false_alarms(self) -> None:
        """Severe cooling / lower valve opening / deeper vacuum MUST produce 0.0 on U2 SPE_+ and Z_pos."""
        P, T, V, starts, recipes = _make_synthetic_press(n_cycles=70, with_valve=True, with_vacuum=True)
        # Make cycle 65 much COLDER (-8C during exhaust), LOWER valve (-8%), DEEPER vacuum (-0.75 bar across P4B)
        s65 = int(starts[65])
        T[s65 + 700 : s65 + 785] -= 8.0
        P[s65 + 710 : s65 + 785] = -0.75
        assert V is not None
        V[s65 + 65 : s65 + 320] = 10.0
        ext = extract_machine_physics(pressure=P, temp=T, starts=starts, valve=V, recipes=recipes)
        res = run_blind_unsupervised_machine(
            starts=starts,
            X_raw=ext["X_raw"],
            W_exh=ext["W_exh"],
            W_vac=ext["W_vac"],
            aux=ext["aux"],
            regime_keys=ext["regime_keys"],
            caps=ext["caps"],
        )
        self.assertEqual(float(res["Z_pos"][65, FEAT_IDX["dt_max_20"]]), 0.0)
        self.assertEqual(float(res["Z_pos"][65, FEAT_IDX["p2_v_mean"]]), 0.0)
        self.assertEqual(float(res["Z_pos"][65, FEAT_IDX["p4_min"]]), 0.0)
        self.assertLess(float(res["route_scores"]["U2_Exh_SPE30"][65]), 0.05)
        self.assertLess(float(res["route_scores"]["U2_Vac_SPE"][65]), 0.05)

    def test_05_zero_bar_clipped_pressure_masks_vacuum_features(self) -> None:
        """Digital presses clipped at >=0 bar MUST auto-mask ALL P4B vacuum features to NaN."""
        P, T, V, starts, recipes = _make_synthetic_press(n_cycles=20, with_valve=True, with_vacuum=False)
        ext = extract_machine_physics(pressure=P, temp=T, starts=starts, valve=V, recipes=recipes)
        self.assertFalse(ext["caps"]["has_vacuum"])
        self.assertTrue(ext["caps"]["has_valve"])
        for nm in ("p4_min", "p4b_vac_med", "p4b_vac_rebound"):
            self.assertTrue(np.all(np.isnan(ext["X_raw"][:, FEAT_IDX[nm]])), msg=f"{nm} not masked on 0-bar press")

    def test_06_ar1_prewhitening_reduces_autocorrelation(self) -> None:
        """On high-autocorrelation AR(1) (rho=0.75) series, causal AR(1) innovation drops lag-1 rho sharply."""
        rng = np.random.default_rng(123)
        n = 600
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.75 * x[i - 1] + rng.normal(0, 1.0)
        adj = np.ones(n - 1, dtype=bool)
        phi_hat = estimate_ar1_phi(x[:300], adj[:299])
        self.assertGreater(phi_hat, 0.60)
        innov = x[301:] - phi_hat * x[300:-1]
        rho_after = abs(float(np.corrcoef(innov[:-1], innov[1:])[0, 1]))
        self.assertLess(rho_after, 0.15)

    def test_07_empirical_pair_calibration_controls_autocorrelated_2of2_fa(self) -> None:
        """Under rho=0.70 normal drift, naive q97 2-of-2 explodes >15pm, while empirical M2 stays near ~5pm."""
        rng = np.random.default_rng(777)
        n = 4000
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.70 * x[i - 1] + rng.normal(0, 1.0)
        s = np.maximum(0.0, x)
        starts = np.arange(n, dtype=np.int64) * 800
        rk = np.full(n, "R1", dtype=object)
        # Naive q97 2-of-2 check
        q97 = float(np.quantile(s[:600], 0.97))
        naive_2of2 = float(np.mean((s[601:] > q97) & (s[600:-1] > q97)))
        self.assertGreater(naive_2of2, 0.015)  # confirms >15pm inflation!
        # Empirical pair conformal calibration at alpha=0.005
        out = apply_causal_conformal_alarms(s, starts, rk, alpha=0.005, min_cal=200)
        eval_mask = out["ready_2"]
        emp_2of2 = float(np.mean(out["alarm_2"][eval_mask]))
        self.assertLess(emp_2of2, 0.007)  # tightly anchored near 5pm even under rho=0.70!

    def test_08_recipe_switch_and_downtime_reset_pair_state(self) -> None:
        """Crossing a recipe switch OR downtime >3600s MUST invalidate M2(c) and prevent 2-of-2 alarm."""
        n = 400
        scores = np.zeros(n, dtype=np.float64)
        starts = np.arange(n, dtype=np.int64) * 800
        rk = np.full(n, "R1", dtype=object)
        # Trigger huge scores on 300 & 301 across a recipe switch, and 350 & 351 across 5000s downtime
        scores[300] = 100.0
        scores[301] = 100.0
        rk[301:] = "R2"
        scores[350] = 100.0
        scores[351] = 100.0
        starts[351:] += 5000
        out = apply_causal_conformal_alarms(scores, starts, rk, alpha=0.005, min_cal=199)
        self.assertFalse(bool(out["alarm_2"][301]))
        self.assertTrue(np.isnan(out["m2_score"][301]))
        self.assertFalse(bool(out["alarm_2"][351]))
        self.assertTrue(np.isnan(out["m2_score"][351]))


if __name__ == "__main__":
    unittest.main()
