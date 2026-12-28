"""9 strict unit tests for B03-R2 (policy_v2.py).

Verifies all 5 original B03 invariants PLUS 4 new B03-R2 defect-remediation invariants:
1. Missing Recipe ID bit-for-bit matches frozen G1_local_T2.
2. Truncated future causality (max diff <= 1e-12).
3. Cross-recipe isolation & instant A->B->A restore.
4. Single calibration spike outlier guard (CU214 #432 protection).
5. Fit-set truncated-head integrity gate (excludes day-0 t0=440s head cycle from Fit).
6. Primary [0, 20s] window restriction removes blind 21..30s tail.
7. Lightweight per-recipe mean shrinkage mu_r(tau) absorbs mild +2C tail shift while staying
   100% immune to 5 consecutive injected strong leaks (5/5 hit, 5/5 quarantined, 0 drift).
8. Pure drift-only trigger fires 0 times on stable zero-drift streams and triggers on real drift.
9. Champion-Challenger shadow anti-collapse gate blocks floor collapse and healthy-champion swaps.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"

for p in (str(EXP_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy_v2 import (  # noqa: E402
    RecipeBucketPolicyV2,
    apply_fit_head_integrity_gate,
    compute_max_consecutive_fa,
    compute_switch_first50_fa,
    compute_t2_from_queue,
    evaluate_shadow_promotion_gate,
    restrict_window_to_primary_20s,
    should_trigger_drift_refit,
)


class TestB03V2Policy(unittest.TestCase):
    def test_1_missing_recipe_bit_for_bit_matches_g1_t2(self) -> None:
        rng = np.random.default_rng(11)
        cal = rng.normal(0.5, 0.7, size=250)
        ev = rng.normal(0.6, 0.8, size=400)
        pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=False, enable_mean_recenter=True)
        pol.seed_from_calibration(cal, None)

        ref_floor = float(np.sort(cal)[int(np.ceil((len(cal) + 1) * 0.995)) - 1])
        ref_q = list(cal[-200:])
        for sc in ev:
            thr_p, mode, _ = pol.get_threshold("")
            thr_r, _, _, _ = compute_t2_from_queue(ref_q, ref_floor, 200)
            self.assertEqual(mode, "machine_fallback")
            self.assertAlmostEqual(thr_p, thr_r, places=12)
            self.assertIsNone(pol.get_delta_mu_p4a(""))
            al = bool(sc > thr_p)
            pol.update_after_cycle(recipe_id="", cycle_score=float(sc), scorable=True, alarm=al)
            if not al:
                ref_q.append(float(sc))
                ref_q = ref_q[-200:]

    def test_2_future_truncation_causality(self) -> None:
        rng = np.random.default_rng(22)
        cal = rng.normal(0.2, 0.4, size=240)
        recs = ["A"] * 120 + ["B"] * 220 + ["A"] * 60
        sc = rng.normal(0.3, 0.4, size=len(recs))
        traces = rng.normal(0.1, 0.2, size=(len(recs), 21))
        masks = np.ones((len(recs), 21), dtype=bool)

        def run_prefix(limit: int) -> tuple[list[float], list[np.ndarray | None]]:
            p = RecipeBucketPolicyV2(enable_recipe_buckets=True, enable_mean_recenter=True)
            p.seed_from_calibration(cal, ["A"] * len(cal))
            thrs, dms = [], []
            for i in range(limit):
                t, _, _ = p.get_threshold(recs[i])
                dm = p.get_delta_mu_p4a(recs[i])
                thrs.append(t)
                dms.append(None if dm is None else dm.copy())
                p.update_after_cycle(
                    recipe_id=recs[i], cycle_score=float(sc[i]), scorable=True,
                    alarm=bool(sc[i] > t), p4a_trace_21=traces[i], p4a_mask_21=masks[i],
                )
            return thrs, dms

        t_full, dm_full = run_prefix(len(recs))
        t_cut, dm_cut = run_prefix(260)
        self.assertLessEqual(float(np.max(np.abs(np.asarray(t_full[:260]) - np.asarray(t_cut)))), 1e-12)
        for a, b in zip(dm_full[:260], dm_cut):
            if a is None or b is None:
                self.assertEqual(a is None, b is None)
            else:
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-12)

    def test_3_cross_recipe_isolation_and_aba_restore(self) -> None:
        rng = np.random.default_rng(33)
        cal_a = rng.normal(0.1, 0.2, size=220)
        pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, cold_start_floor_mult=5.0)
        pol.seed_from_calibration(cal_a, ["REC_A"] * len(cal_a))
        thr_a_before, _, _ = pol.get_threshold("REC_A")
        for _ in range(250):
            s = float(rng.normal(2.5, 0.4))
            t, _, _ = pol.get_threshold("REC_B")
            pol.update_after_cycle(recipe_id="REC_B", cycle_score=s, scorable=True, alarm=bool(s > t))
        thr_b, mode_b, _ = pol.get_threshold("REC_B")
        thr_a_after, mode_a, _ = pol.get_threshold("REC_A")
        self.assertEqual(mode_b, "recipe_graduated")
        self.assertGreater(thr_b, thr_a_before * 2.0)
        self.assertEqual(mode_a, "recipe_graduated")
        self.assertAlmostEqual(thr_a_after, thr_a_before, places=12)

    def test_4_single_cal_spike_outlier_guard(self) -> None:
        rng = np.random.default_rng(44)
        cal = rng.normal(0.4, 0.5, size=260)
        cal[12] = 88.8
        pol = RecipeBucketPolicyV2(robust_cal_floor=True)
        pol.seed_from_calibration(cal, ["REC_214"] * len(cal))
        self.assertLess(pol.machine_floor_h0, 6.0)

    def test_5_fit_head_integrity_gate_excludes_short_day0_cycle(self) -> None:
        starts = np.array([0, 500, 1250, 2000], dtype=np.int64)
        pressure = np.zeros(2800, dtype=np.float64)
        fake_t0 = {0: 440, 500: 1170, 1250: 1920, 2000: 2680}  # rel t0: 440, 670, 670, 680

        def fake_det(_p, s0, _sn, _mx, _cfg):
            return True, fake_t0[int(s0)], 15.0, ""

        fit_mask = np.array([True, True, True, False], dtype=bool)
        cleaned, excl = apply_fit_head_integrity_gate(fit_mask, starts, pressure, fake_det, {}, min_fit_t0_s=450)
        self.assertEqual(excl, [0])
        self.assertFalse(cleaned[0])
        self.assertTrue(cleaned[1] and cleaned[2])

    def test_6_primary_20s_window_drops_21_to_30s(self) -> None:
        sc = np.ones((5, 31), dtype=np.float64)
        vm = np.ones((5, 31), dtype=bool)
        bm = np.full((5, 31), "fpca_p4a", dtype=object)
        sc2, vm2, bm2 = restrict_window_to_primary_20s(sc, vm, bm, max_tau_s=20)
        self.assertEqual(sc2.shape, (5, 21))
        self.assertEqual(vm2.shape, (5, 21))
        self.assertIsNotNone(bm2)
        self.assertEqual(bm2.shape, (5, 21))

    def test_7_mean_shrinkage_adapts_mild_tail_and_blocks_5_consecutive_leaks(self) -> None:
        rng = np.random.default_rng(77)
        cal = rng.normal(0.1, 0.25, size=240)
        pol = RecipeBucketPolicyV2(
            enable_recipe_buckets=True, enable_mean_recenter=True,
            mean_min_n=25, mean_shrinkage_k=40.0, mean_deadband_c=0.2,
            mean_clip_hi_c=4.5, mean_admit_rise_cap_c=6.0,
        )
        pol.seed_from_calibration(cal, ["OLD"] * len(cal))

        # 1) Feed 5 clean cycles of NEW_REC then inject 5 consecutive strong leaks (+25C, score=35)
        for _ in range(5):
            tr = np.zeros(21, dtype=np.float64)
            pol.update_after_cycle(
                recipe_id="NEW_REC", cycle_score=0.2, scorable=True, alarm=False,
                p4a_trace_21=tr, p4a_mask_21=np.ones(21, dtype=bool),
            )
        hits = 0
        for _ in range(5):
            t, _, _ = pol.get_threshold("NEW_REC")
            lk_score = 35.0
            al = lk_score > t
            if al:
                hits += 1
            lk_tr = np.linspace(0.0, 25.0, 21)
            pol.update_after_cycle(
                recipe_id="NEW_REC", cycle_score=lk_score, scorable=True, alarm=al,
                p4a_trace_21=lk_tr, p4a_mask_21=np.ones(21, dtype=bool),
            )
        self.assertEqual(hits, 5)
        self.assertEqual(pol.buckets["NEW_REC"].quarantined_n, 5)
        self.assertEqual(pol.buckets["NEW_REC"].mean_n_cycles, 5)  # ZERO leak traces admitted

        # 2) Feed 120 clean short-tail cycles with +2.0C gentle warming at tau=17..20s
        for _ in range(120):
            tr = np.zeros(21, dtype=np.float64)
            tr[17:] = 2.0 + rng.normal(0.0, 0.1, size=4)
            pol.update_after_cycle(
                recipe_id="NEW_REC", cycle_score=0.3, scorable=True, alarm=False,
                p4a_trace_21=tr, p4a_mask_21=np.ones(21, dtype=bool),
            )
        dm = pol.get_delta_mu_p4a("NEW_REC")
        self.assertIsNotNone(dm)
        self.assertLess(abs(float(dm[5])), 1e-6)         # early tau=5 untouched
        self.assertGreater(float(dm[19]), 1.0)           # tail tau=19 smoothly learned
        self.assertLessEqual(float(dm[19]), 4.5)         # strictly bounded

    def test_8_drift_only_trigger_zero_refits_on_stable_machine(self) -> None:
        # Stable machine: 1 FA out of 300 cycles, low median score -> MUST NOT trigger
        trig, rsn = should_trigger_drift_refit(
            day=20, last_attempt_day=6, recent_qc_ref_scorable=300, recent_qc_ref_fa=1,
            recent_qc_ref_scores=np.zeros(300), init_cal_p95=1.5,
        )
        self.assertFalse(trig)
        self.assertEqual(rsn, "stable_no_drift")

        # Drifting machine (CU421): 25 FAs out of 250 cycles -> MUST trigger
        trig2, _ = should_trigger_drift_refit(
            day=17, last_attempt_day=8, recent_qc_ref_scorable=250, recent_qc_ref_fa=25,
            recent_qc_ref_scores=np.full(250, 9.0), init_cal_p95=1.8,
        )
        self.assertTrue(trig2)

    def test_9_shadow_anti_collapse_gate_blocks_bad_challengers(self) -> None:
        cal_ok = np.linspace(0.0, 2.0, 400)
        # Reject when champion is already healthy (fa=1)
        ok1, _ = evaluate_shadow_promotion_gate(
            champion_recent_fa=1, champion_recent_n=300,
            challenger_cal_scores=cal_ok, challenger_floor=3.0, challenger_shadow_fa=0,
        )
        self.assertFalse(ok1)

        # Reject when challenger floor collapses below 1.25 * P95 (P95 ~ 1.90 -> min safe ~ 2.38)
        ok2, rsn2 = evaluate_shadow_promotion_gate(
            champion_recent_fa=20, champion_recent_n=300,
            challenger_cal_scores=cal_ok, challenger_floor=1.20, challenger_shadow_fa=1,
        )
        self.assertFalse(ok2)
        self.assertIn("floor_collapse", rsn2)

        # Accept when champion broken (fa=25), floor safe (3.2 > 2.38), challenger cuts FA to 2
        ok3, _ = evaluate_shadow_promotion_gate(
            champion_recent_fa=25, champion_recent_n=300,
            challenger_cal_scores=cal_ok, challenger_floor=3.20, challenger_shadow_fa=2,
        )
        self.assertTrue(ok3)

        # Helper metric sanity checks
        self.assertEqual(compute_max_consecutive_fa(np.array([True, True, True, True]), np.array([False, True, True, False])), 2)
        sw, fa50 = compute_switch_first50_fa(["A", "A", "B", "B"], np.ones(4, bool), np.ones(4, bool), np.array([False, False, True, False]))
        self.assertEqual((sw, fa50), (1, 1))


if __name__ == "__main__":
    unittest.main()
