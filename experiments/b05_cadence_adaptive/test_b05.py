"""Unit & anti-leakage verification tests for B05 cadence-aware adaptive monitoring."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from core_b05 import (  # noqa: E402
    B05Config,
    BranchNormalizer,
    CausalThermalProfileTracker,
    TEMPLATE_LEN,
    cadence_to_phase_tolerance_s,
    compute_causal_phys_allow_curve,
    compute_local_deviation_curve,
    compute_refit_day_windows,
    estimate_temp_cadence_s,
    extract_extended_p4a_traces,
)


class TestB05Core(unittest.TestCase):
    def test_refit_windows_never_overlap_for_any_qc_cutoff(self) -> None:
        """M0: Shadow window must NEVER overlap calibration window even when 10 <= qc_cutoff < 15."""
        for q in range(0, 45):
            win = compute_refit_day_windows(q, w_train_days=14, cal_pool_days=7, shadow_days=2)
            if q < 9:
                self.assertIsNone(win, f"qc_cutoff={q} should be rejected")
            else:
                self.assertIsNotNone(win, f"qc_cutoff={q} should succeed")
                assert win is not None
                self.assertGreaterEqual(win["fit_lo"], 0)
                self.assertLess(win["fit_lo"], win["fit_hi"])
                self.assertLessEqual(win["fit_hi"], win["cal_lo"])
                self.assertLess(win["cal_lo"], win["cal_hi"])
                self.assertLessEqual(win["cal_hi"], win["sh_lo"])
                self.assertLess(win["sh_lo"], win["sh_hi"])
                self.assertLessEqual(win["sh_hi"], q)

    def test_cadence_estimator_10s_vs_1s(self) -> None:
        """M4: Auto-distinguish 10s-polled legacy presses from 1s-polled presses."""
        rng = np.random.default_rng(42)
        # 10s step-held signal (with occasional unchanged plateau)
        steps_10 = np.repeat(50.0 + rng.normal(0.0, 0.5, size=200), 10)
        c10 = estimate_temp_cadence_s(steps_10)
        self.assertAlmostEqual(c10, 10.0, delta=0.5)
        self.assertEqual(cadence_to_phase_tolerance_s(c10), 5)

        # 1s continuous signal
        steps_1 = 50.0 + rng.normal(0.0, 0.2, size=2000)
        c1 = estimate_temp_cadence_s(steps_1)
        self.assertAlmostEqual(c1, 1.0, delta=0.5)
        self.assertEqual(cadence_to_phase_tolerance_s(c1), 1)

    def test_strict_causal_truncation_invariance(self) -> None:
        """Zero future leakage: mutating current cycle after tau_cut must not change outputs <= tau_cut."""
        cfg = B05Config(
            enable_aligned_guard=True,
            enable_adaptive_window=True,
            enable_local_profile=True,
            enable_phase_tolerance=True,
        )
        tracker = CausalThermalProfileTracker(cfg, phase_shift_s=5)
        rng = np.random.default_rng(7)
        fit_r = rng.normal(0.0, 0.2, size=(80, TEMPLATE_LEN))
        fit_pl = np.full(80, 95, dtype=np.int64)
        tracker.seed_from_fit(fit_r, fit_pl, ["REC_Q"] * 80)
        prof = tracker.get_profile("REC_Q")
        self.assertGreaterEqual(prof["t_eff"], 55)

        # Build two copies of a test cycle identical up to tau_cut=27, wildly different afterwards
        base_curve = np.zeros(TEMPLATE_LEN, dtype=np.float64)
        base_curve[25:28] = 6.0
        mut_curve = base_curve.copy()
        mut_curve[28:] = 80.0
        vm = np.ones(TEMPLATE_LEN, dtype=bool)

        z1, zv1 = compute_local_deviation_curve(base_curve, vm, prof, t_eff=prof["t_eff"])
        z2, zv2 = compute_local_deviation_curve(mut_curve, vm, prof, t_eff=prof["t_eff"])
        a1 = compute_causal_phys_allow_curve(base_curve, vm, 0.0, prof, cfg, t_eff=prof["t_eff"])
        a2 = compute_causal_phys_allow_curve(mut_curve, vm, 0.0, prof, cfg, t_eff=prof["t_eff"])

        np.testing.assert_allclose(z1[:28], z2[:28], rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(zv1[:28], zv2[:28])
        np.testing.assert_array_equal(a1[:28], a2[:28])

    def test_adaptive_window_quiet_vs_early_warming_and_post_margin(self) -> None:
        """M2: Quiet recipe opens up to 60s (bounded by P10 post_len - 10s); early-warming stays at 29s."""
        cfg = B05Config(
            enable_aligned_guard=True,
            enable_adaptive_window=True,
            enable_local_profile=True,
            enable_phase_tolerance=True,
        )
        tracker = CausalThermalProfileTracker(cfg, phase_shift_s=5)
        rng = np.random.default_rng(123)
        tau = np.arange(TEMPLATE_LEN, dtype=np.float64)

        # Quiet cold recipe with 55s post-exhaust duration -> T_eff capped at 45s (55 - 10)
        q_curves = rng.normal(0.0, 0.25, size=(70, TEMPLATE_LEN))
        tracker.seed_from_fit(q_curves, np.full(70, 55, dtype=np.int64), ["QUIET"] * 70)
        p_quiet = tracker.get_profile("QUIET")
        self.assertEqual(p_quiet["t_eff"], 45)

        # Early-warming recipe (warms linearly from 18s onward) -> T_eff stays at 29s
        warm_base = np.maximum(0.0, (tau - 18.0) * 0.7)
        for _ in range(70):
            tracker.admit_clean_cycle(warm_base + rng.normal(0.0, 0.4, size=TEMPLATE_LEN), 100, "WARM")
        tracker._force_refresh_all()
        p_warm = tracker.get_profile("WARM")
        self.assertEqual(p_warm["t_eff"], 29)

        # Cliff-at-35s recipe (flat to 32s, shoots to +10C by 40s like CU511) -> cliff buffer stops at 29s
        cliff_base = np.maximum(0.0, (tau - 32.0) * 1.3)
        for _ in range(110):
            tracker.admit_clean_cycle(cliff_base + rng.normal(0.0, 0.2, size=TEMPLATE_LEN), 100, "CLIFF35")
        tracker._force_refresh_all()
        p_cliff = tracker.get_profile("CLIFF35")
        self.assertEqual(p_cliff["t_eff"], 29)

    def test_cold_start_recipe_guard_and_full_trust_at_100(self) -> None:
        """Cold-start unseen recipe guards conservatively at [0,20s]; at n>=100 reaches w_r=1.0."""
        cfg = B05Config(enable_aligned_guard=True, enable_phase_tolerance=True)
        rng = np.random.default_rng(55)
        tau = np.arange(TEMPLATE_LEN, dtype=np.float64)
        tr = CausalThermalProfileTracker(cfg, phase_shift_s=5)
        # Machine prior is very quiet (0C everywhere)
        tr.seed_from_fit(rng.normal(0.0, 0.2, size=(120, TEMPLATE_LEN)), np.full(120, 100), ["OLD_Q"] * 120)
        # Switch to unseen early-warming recipe (flat until 20s, +12C at 29s)
        warm_curve = np.maximum(0.0, (tau - 21.0) * 1.5)
        p_cold = tr.get_profile("NEW_WARM")
        self.assertFalse(p_cold["local_ready"])
        allow_cold = compute_causal_phys_allow_curve(warm_curve, np.ones(TEMPLATE_LEN, dtype=bool), 0.0, p_cold, cfg, t_eff=29)
        # Blocked during cold start because rise in [0,20s] is 0C
        self.assertFalse(bool(np.any(allow_cold[:30])))
        # Yet an immediate +10C blowout at tau=10s is still allowed immediately!
        blow = warm_curve.copy()
        blow[10:] += 10.0
        allow_blow = compute_causal_phys_allow_curve(blow, np.ones(TEMPLATE_LEN, dtype=bool), 0.0, p_cold, cfg, t_eff=29)
        self.assertTrue(bool(allow_blow[10]))

        # After 100 clean cycles of QUIET2 on a noisy prior, w_r reaches 1.0 (zero bias)
        for _ in range(105):
            tr.admit_clean_cycle(rng.normal(0.0, 0.2, size=TEMPLATE_LEN), 100, "NEW_Q2")
        tr._force_refresh_all()
        self.assertAlmostEqual(tr.get_profile("NEW_Q2")["w_recipe"], 1.0, places=6)

    def test_phase_tolerance_absorbs_4s_left_shift_without_blinding_leak(self) -> None:
        """M4: 5s template right-shift absorbs 4s normal warmup phase shift yet flags +12C blowout."""
        tau = np.arange(TEMPLATE_LEN, dtype=np.float64)
        normal_ramp = np.maximum(0.0, (tau - 18.0) * 0.8)  # 0 until 18s, then +0.8C/s
        rng = np.random.default_rng(9)
        fit_r = normal_ramp[None, :] + rng.normal(0.0, 0.3, size=(80, TEMPLATE_LEN))

        cfg_no = B05Config(enable_aligned_guard=True, enable_local_profile=True, enable_phase_tolerance=False)
        cfg_ph = B05Config(enable_aligned_guard=True, enable_local_profile=True, enable_phase_tolerance=True)
        tr_no = CausalThermalProfileTracker(cfg_no, phase_shift_s=0)
        tr_ph = CausalThermalProfileTracker(cfg_ph, phase_shift_s=5)
        tr_no.seed_from_fit(fit_r, np.full(80, 90, dtype=np.int64), ["R1"] * 80)
        tr_ph.seed_from_fit(fit_r, np.full(80, 90, dtype=np.int64), ["R1"] * 80)

        # Normal curve shifted 4s left by 10s PLC phase aliasing
        shifted_normal = np.maximum(0.0, (tau + 4.0 - 18.0) * 0.8)
        vm = np.ones(TEMPLATE_LEN, dtype=bool)
        z_no, _ = compute_local_deviation_curve(shifted_normal, vm, tr_no.get_profile("R1"), t_eff=29)
        z_ph, _ = compute_local_deviation_curve(shifted_normal, vm, tr_ph.get_profile("R1"), t_eff=29)
        self.assertGreater(float(np.nanmax(z_no)), 4.0)
        self.assertLess(float(np.nanmax(z_ph)), 0.5)

        # True steam leak (+12C jump at tau=15s) still scores very high and passes aligned guard
        leak_curve = normal_ramp.copy()
        leak_curve[15:] += 12.0
        p_ph = tr_ph.get_profile("R1")
        z_lk, _ = compute_local_deviation_curve(leak_curve, vm, p_ph, t_eff=29)
        allow_lk = compute_causal_phys_allow_curve(leak_curve, vm, 0.0, p_ph, cfg_ph, t_eff=29)
        self.assertGreater(float(z_lk[15]), 10.0)
        self.assertTrue(bool(allow_lk[15]))

    def test_aligned_guard_passes_late_rise_on_quiet_and_blocks_normal_warmup(self) -> None:
        """M1: Allows +15.8C at tau=27s on quiet press; blocks +9C normal warmup on early-warm press."""
        tau = np.arange(TEMPLATE_LEN, dtype=np.float64)
        rng = np.random.default_rng(11)
        cfg = B05Config(enable_aligned_guard=True, enable_phase_tolerance=True)

        # Quiet machine
        tr_q = CausalThermalProfileTracker(cfg, phase_shift_s=5)
        tr_q.seed_from_fit(rng.normal(0.0, 0.2, size=(80, TEMPLATE_LEN)), np.full(80, 90), ["Q"] * 80)
        late_leak = np.zeros(TEMPLATE_LEN)
        late_leak[27:] = 15.8
        vm = np.ones(TEMPLATE_LEN, dtype=bool)
        allow_q = compute_causal_phys_allow_curve(late_leak, vm, 0.0, tr_q.get_profile("Q"), cfg, t_eff=29)
        self.assertFalse(bool(allow_q[20]))
        self.assertTrue(bool(allow_q[27]))

        # Early-warming machine where +9C at 29s is normal
        warm = np.maximum(0.0, (tau - 19.0) * 0.9)  # +9.0C at 29s
        tr_w = CausalThermalProfileTracker(cfg, phase_shift_s=5)
        tr_w.seed_from_fit(warm[None, :] + rng.normal(0.0, 0.3, size=(80, TEMPLATE_LEN)), np.full(80, 90), ["W"] * 80)
        allow_w = compute_causal_phys_allow_curve(warm, vm, 0.0, tr_w.get_profile("W"), cfg, t_eff=29)
        self.assertFalse(bool(np.any(allow_w[:30])))

    def test_repressurization_stops_extended_trace(self) -> None:
        """Extractor stops reading if pressure climbs back >= 2 bar (next cycle start)."""
        temp = np.full(200, 50.0, dtype=np.float64)
        temp[125:160] = 90.0  # Next cycle heating after repressurization at t=120
        press = np.full(200, 0.1, dtype=np.float64)
        press[120:] = 12.0  # Repressurized at tau=20
        out = extract_extended_p4a_traces(
            temp, press, starts=np.array([0], dtype=np.int64),
            anchor_sec=np.array([100.0]), cids=np.array([0], dtype=np.int64),
        )
        self.assertTrue(bool(out["valid"][0, 19]))
        self.assertFalse(bool(out["valid"][0, 20]))
        self.assertFalse(bool(out["valid"][0, 30]))

    def test_normalizer_identity_when_local_disabled(self) -> None:
        norm = BranchNormalizer.fit_from_cal([1.0, 2.0, 3.0] * 10, [0.1, 0.5, 1.0] * 10)
        fp = np.arange(30, dtype=np.float64)
        fv = np.ones(30, dtype=bool)
        fb = np.full(30, "fpca_p4a", dtype=object)
        sc, vm, bm = norm.fuse_cycle_curve(fp, fv, fb, None, None, t_eff=29, enable_local=False)
        np.testing.assert_allclose(sc, fp)
        np.testing.assert_array_equal(vm, fv)
        self.assertEqual(bm[0], "fpca_p4a")


if __name__ == "__main__":
    unittest.main()
