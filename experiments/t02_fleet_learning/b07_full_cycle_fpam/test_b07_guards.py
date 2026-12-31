"""8 Mandatory Unit & Adversarial Tests for T02-B07-R01 Full-Cycle Guards (v1.2).

Must pass 8/8 before running any 16-press B-H experiment:
  1. Strict causality (tampering future t > tau & future cycles yields 0 diff)
  2. Post-stoppage 1st-tire strong real leak MUST alarm (Module A never mutes)
  3. Post-stoppage mild thermal lag (CUH12-style e1_score 3.2..4.7) suppressed by Module A
  4. Prolonged open-mold stoppage during severe leak MUST still alarm (Module C anti-drop)
  5. Phase IV +/-6s normal opening-time jitter (incl. 10s quantization) yields 0 FAs
  6. Phase II 3.5-4.0C normal slow-climb immunity (CU511/512) + mid-cure blowout hit
  7. 5 consecutive strong leaks anti-masking (5/5 caught, zero queue pollution)
  8. Sensor fault health gate (sentinels -999.9/850, NaN offline, stuck-at flatline)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
B04_DIR = ROOT / "experiments/t02_fleet_learning/b04_high_recall_10pm"
B06_U_DIR = ROOT / "experiments/t02_fleet_learning/b06_universal_calibration"
for p in (str(THIS_DIR), str(B04_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engines_r02 import decide_rolling_conformal_branch
from full_cycle_guards import (
    DEFAULT_B07_CFG,
    decide_e1_with_stoppage_margin,
    detect_cycle_stuck_at,
    run_phase2_mid_cure_guard,
    run_phase4_open_peak_guard,
)
from universal_calibrator import sanitize_raw_channels

CFG_R02 = json.loads((B04_DIR / "config_r02.json").read_text(encoding="utf-8"))


def _make_synthetic_press(
    n_fit: int = 120,
    n_cal: int = 160,
    n_eval: int = 120,
    *,
    cycle_len: int = 900,
    cure_len: int = 700,
    slow_climb_c: float = 0.2,
    open_jitter_s: int = 0,
    quantize_10s: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Build synthetic multi-cycle curing press telemetry."""
    rng = np.random.default_rng(seed)
    n_cyc = n_fit + n_cal + n_eval
    total_s = n_cyc * cycle_len + 4000
    temp = np.full(total_s, 60.0, dtype=np.float64)
    pres = np.zeros(total_s, dtype=np.float64)
    bc = np.full(total_s, np.nan, dtype=np.float64)
    rec = np.full(total_s, 1001.0, dtype=np.float64)

    starts = np.zeros(n_cyc, dtype=np.int64)
    anchors = np.zeros(n_cyc, dtype=np.float64)
    roles = np.array(["fit"] * n_fit + ["cal"] * n_cal + ["eval"] * n_eval, dtype=object)

    cur_s = 0
    for i in range(n_cyc):
        starts[i] = cur_s
        a = cur_s + cure_len
        anchors[i] = float(a)
        bc[cur_s : cur_s + cycle_len - 20] = 8000000 + i

        # Pressure profile: ramp to 18 bar at +45s, hold till cure_len, drop to 0
        pres[cur_s + 45 : a] = 18.0
        pres[a : a + 15] = np.linspace(18.0, 0.0, 15)

        # Temperature profile:
        # Phase I cooling 90 -> 60 over 0..90s
        t = np.arange(cycle_len, dtype=np.float64)
        prof = np.full(cycle_len, 60.0, dtype=np.float64)
        prof[:90] = 90.0 - 30.0 * (t[:90] / 90.0)
        # Phase II optional normal slow climb across [105..690]
        if slow_climb_c > 0:
            c_idx = np.arange(105, cure_len)
            prof[c_idx] = 60.0 + slow_climb_c * ((c_idx - 105) / max(1, cure_len - 105))
        # Phase IV normal opening warmup ramp after L2+30s with optional timing jitter
        jit = int(rng.integers(-open_jitter_s, open_jitter_s + 1)) if open_jitter_s > 0 else 0
        open_t0 = cure_len + 30 + jit
        for k in range(open_t0, min(cycle_len, open_t0 + 90)):
            dt = k - open_t0
            # Sigmoid-like ramp up to +25C plateau (reaches plateau by ~65s, robust to +-6s jitter)
            prof[k] = prof[cure_len - 1] + 25.0 * (1.0 - np.exp(-dt / 18.0))
        if open_t0 + 90 < cycle_len:
            prof[open_t0 + 90 :] = prof[cure_len - 1] + 25.0

        prof += rng.normal(0.0, 0.15, size=cycle_len)
        if quantize_10s:
            phi = int(rng.integers(0, 10))
            q_prof = prof.copy()
            for k in range(cycle_len):
                src_k = max(0, ((k + phi) // 10) * 10 - phi)
                q_prof[k] = prof[src_k]
            prof = q_prof

        temp[cur_s : cur_s + cycle_len] = prof
        cur_s += cycle_len

    split = pd.DataFrame(dict(cycle_idx=np.arange(n_cyc), start_s=starts, anchor_s=anchors, role=roles))
    raw = {"temp": temp, "pressure": pres, "barcode": bc, "recipe": rec}
    recipes = np.full(n_cyc, "1001", dtype=object)
    return split, raw, recipes


class TestB07FullCycleGuards(unittest.TestCase):
    def test_01_strict_causality_all_modules(self) -> None:
        """Tampering future t > target cycle must produce bit-identical decisions up to target."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=60, seed=1)
        rng = np.random.default_rng(7)
        scores = np.abs(rng.normal(0.5, 0.5, size=len(split)))
        offs = np.full(len(split), 85.0)
        rec_f = np.full(len(split), 1001.0)

        # Baseline runs
        e1_a = decide_e1_with_stoppage_margin(split, scores, offs, rec_f, CFG_R02)
        p2_a = run_phase2_mid_cure_guard(split, raw, recipes)
        p4_a = run_phase4_open_peak_guard(split, raw, recipes)

        # Tamper everything strictly AFTER eval cycle k_cut (index 230)
        k_cut = 230
        s_cut = int(split.loc[k_cut + 1, "start_s"])
        raw_mod = {k: v.copy() for k, v in raw.items()}
        raw_mod["temp"][s_cut:] += 80.0
        scores_mod = scores.copy()
        scores_mod[k_cut + 1 :] = 99.0

        e1_b = decide_e1_with_stoppage_margin(split, scores_mod, offs, rec_f, CFG_R02)
        p2_b = run_phase2_mid_cure_guard(split, raw_mod, recipes)
        p4_b = run_phase4_open_peak_guard(split, raw_mod, recipes)

        np.testing.assert_array_equal(e1_a["alarm"][: k_cut + 1], e1_b["alarm"][: k_cut + 1])
        np.testing.assert_array_equal(p2_a["alarm"][: k_cut + 1], p2_b["alarm"][: k_cut + 1])
        np.testing.assert_array_equal(p4_a["alarm"][: k_cut + 1], p4_b["alarm"][: k_cut + 1])
        # Also verify parity with original decide_rolling_conformal_branch when stop_k_cycles=0
        e1_orig = decide_rolling_conformal_branch(split, scores, offs, rec_f, CFG_R02, alpha=0.004)
        e1_zero = decide_e1_with_stoppage_margin(
            split, scores, offs, rec_f, CFG_R02, alpha=0.004, stop_k_cycles=0, stop_thr_mult=1.0
        )
        np.testing.assert_array_equal(e1_orig["alarm"], e1_zero["alarm"])

    def test_02_post_stoppage_first_tire_strong_leak_must_alarm(self) -> None:
        """Module A MUST NOT mute a strong real leak on 1st tire after 2h stoppage."""
        split, _, _ = _make_synthetic_press(n_fit=80, n_cal=180, n_eval=40, seed=2)
        # Inject a 2-hour stoppage before eval cycle index 270
        idx_stop = 270
        split = split.copy()
        split.loc[idx_stop:, "start_s"] += 7200
        split.loc[idx_stop:, "anchor_s"] += 7200

        rng = np.random.default_rng(11)
        scores = np.clip(rng.normal(0.4, 0.5, size=len(split)), 0.0, 2.5)
        scores[idx_stop] = 12.0  # Strong real charging leak right after 2h stoppage (like CUH12-1180 / CUC11-E02)
        offs = np.full(len(split), 85.0)
        rec_f = np.full(len(split), 1001.0)

        res = decide_e1_with_stoppage_margin(split, scores, offs, rec_f, CFG_R02, alpha=0.004)
        self.assertEqual(int(res["k_stop"][idx_stop]), 1)
        self.assertTrue(bool(res["alarm"][idx_stop]), "Strong real leak on k_stop=1 MUST alarm!")

    def test_03_post_stoppage_cuh12_mild_lag_suppressed(self) -> None:
        """CUH12-style post-stoppage mild cooling lag (e1_score 3.2..4.7 across k=1..8) suppressed."""
        split, _, _ = _make_synthetic_press(n_fit=80, n_cal=200, n_eval=40, seed=3)
        idx_stop = 290
        split = split.copy()
        split.loc[idx_stop:, "start_s"] += 5038  # Exact CUH12 84-min stoppage
        split.loc[idx_stop:, "anchor_s"] += 5038

        rng = np.random.default_rng(12)
        scores = np.clip(rng.normal(0.3, 0.5, size=len(split)), 0.0, 2.8)
        # Inject exact CUH12 post-stoppage FA scores at k=1,2,4,5,7,8
        for dk, sc_v in [(0, 4.5), (1, 4.7), (3, 4.7), (4, 3.9), (6, 3.45), (7, 3.2)]:
            scores[idx_stop + dk] = sc_v
        offs = np.full(len(split), 85.0)
        rec_f = np.full(len(split), 1001.0)

        base = decide_rolling_conformal_branch(split, scores, offs, rec_f, CFG_R02, alpha=0.004)
        mod_a = decide_e1_with_stoppage_margin(split, scores, offs, rec_f, CFG_R02, alpha=0.004)
        self.assertEqual(int(base["alarm"][idx_stop : idx_stop + 8].sum()), 6)
        self.assertEqual(int(mod_a["alarm"][idx_stop : idx_stop + 8].sum()), 0)

    def test_04_prolonged_open_mold_stoppage_during_severe_leak_not_dropped(self) -> None:
        """If operator halts press for 1h during severe leak, Module C MUST STILL alarm (anti-drop!)."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=40, seed=4)
        leak_idx = 215
        # Simulate operator opening mold and halting press for 3600s after leak_idx!
        split = split.copy()
        split.loc[leak_idx + 1 :, "start_s"] += 3600
        split.loc[leak_idx + 1 :, "anchor_s"] += 3600
        # Extend raw arrays to accommodate shift
        pad = 4000
        raw_ext = {
            "temp": np.concatenate([raw["temp"], np.full(pad, 60.0)]),
            "pressure": np.concatenate([raw["pressure"], np.zeros(pad)]),
            "barcode": np.concatenate([raw["barcode"], np.full(pad, np.nan)]),
            "recipe": np.concatenate([raw["recipe"], np.full(pad, 1001.0)]),
        }
        # Inject real +8C open-mold leak peak at L2+55..85s on leak_idx
        a = int(split.loc[leak_idx, "anchor_s"])
        raw_ext["temp"][a + 55 : a + 88] += 8.0

        res = run_phase4_open_peak_guard(split, raw_ext, recipes)
        self.assertTrue(bool(res["scorable"][leak_idx]), "Stoppage cycle must NOT be dropped!")
        self.assertTrue(bool(res["alarm"][leak_idx]), "Severe leak during prolonged stoppage MUST alarm!")

    def test_05_phase4_opening_jitter_and_10s_quantization_zero_fa(self) -> None:
        """+/-6s normal opening-time jitter + 10s quantization must yield 0 FAs on Module C."""
        split, raw, recipes = _make_synthetic_press(
            n_fit=80, n_cal=120, n_eval=100, open_jitter_s=6, quantize_10s=True, seed=5
        )
        res = run_phase4_open_peak_guard(split, raw, recipes)
        eval_mask = split["role"].eq("eval").to_numpy()
        self.assertEqual(int(res["alarm"][eval_mask].sum()), 0)

    def test_06_phase2_slow_climb_immunity_and_blowout_hit(self) -> None:
        """3.8C normal slow-climb press (CU511/512) has 0 FAs; mid-cure blowout (+20C) fires online."""
        split, raw, recipes = _make_synthetic_press(
            n_fit=80, n_cal=120, n_eval=60, slow_climb_c=3.8, seed=6
        )
        blow_idx = 225
        s0 = int(split.loc[blow_idx, "start_s"])
        # Mid-cure blowout starting at +220s (well before exhaust at 700s)
        raw["temp"][s0 + 220 : s0 + 700] += 25.0

        res = run_phase2_mid_cure_guard(split, raw, recipes)
        eval_mask = split["role"].eq("eval").to_numpy()
        non_blow = eval_mask.copy()
        non_blow[blow_idx] = False
        self.assertEqual(int(res["alarm"][non_blow].sum()), 0, "Normal 3.8C slow-climb must yield 0 FAs!")
        self.assertTrue(bool(res["alarm"][blow_idx]), "Mid-cure blowout must alarm!")
        # Verify early online detection (well before exhaust at s0 + 700)
        self.assertLess(float(res["alarm_s"][blow_idx]) - s0, 260.0)

    def test_07_anti_masking_five_consecutive_strong_leaks(self) -> None:
        """5 consecutive strong leaks in Phase II & Phase IV must ALL be caught (5/5)."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=40, seed=7)
        leak_idxs = [210, 211, 212, 213, 214]
        raw_p2 = {k: v.copy() for k, v in raw.items()}
        raw_p4 = {k: v.copy() for k, v in raw.items()}
        for idx in leak_idxs:
            s0 = int(split.loc[idx, "start_s"])
            a = int(split.loc[idx, "anchor_s"])
            raw_p2["temp"][s0 + 300 : a] += 12.0
            raw_p4["temp"][a + 55 : a + 88] += 9.0

        r2 = run_phase2_mid_cure_guard(split, raw_p2, recipes)
        r4 = run_phase4_open_peak_guard(split, raw_p4, recipes)
        self.assertEqual(int(r2["alarm"][leak_idxs].sum()), 5, "Phase II 5-consec leaks must all alarm!")
        self.assertEqual(int(r4["alarm"][leak_idxs].sum()), 5, "Phase IV 5-consec leaks must all alarm!")

    def test_08_sensor_health_sentinels_offline_and_stuck_at(self) -> None:
        """Sentinels (-999.9/850), NaN offline, and stuck-at flatline must safely mark unscorable."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=20, seed=8)
        # Cycle 205: stuck-at constant 65.0C
        c_stuck = 205
        s_st = int(split.loc[c_stuck, "start_s"])
        raw["temp"][s_st : s_st + 900] = 65.0
        # Cycle 206: hardware sentinels (-999.9 and 850.0) across whole curing segment
        c_sent = 206
        s_se = int(split.loc[c_sent, "start_s"])
        raw["temp"][s_se : s_se + 750] = -999.9
        raw["temp"][s_se + 750 : s_se + 900] = 850.0

        self.assertTrue(detect_cycle_stuck_at(raw["temp"][s_st : s_st + 700]))
        clean, meta = sanitize_raw_channels(raw)
        self.assertEqual(meta["n_sentinel_masked"], 900)

        r2 = run_phase2_mid_cure_guard(split, clean, recipes)
        r4 = run_phase4_open_peak_guard(split, clean, recipes)
        self.assertFalse(bool(r2["scorable"][c_stuck]))
        self.assertFalse(bool(r4["scorable"][c_stuck]))
        self.assertFalse(bool(r2["scorable"][c_sent]))
        self.assertFalse(bool(r4["scorable"][c_sent]))

    def test_09_phase2_v2_cold_start_and_cold_dip_zero_fa_and_causal(self) -> None:
        """Module B v2 (hot_state_gate=True) blocks cold-mold startup & cold-dip rebounds while strictly causal."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=40, seed=9)
        # Cycle 210: cold-mold startup warming smoothly from 36C back to normal 60C (+24C climb)
        c_cold = 210
        s_c = int(split.loc[c_cold, "start_s"])
        raw["temp"][s_c + 105 : s_c + 700] = np.linspace(36.0, 60.0, 595)
        # Cycle 215: mid-cure cold dip (60C -> 43C -> 55C rebound, like CUG07-2664)
        c_dip = 215
        s_d = int(split.loc[c_dip, "start_s"])
        raw["temp"][s_d + 250 : s_d + 350] = np.linspace(60.0, 43.0, 100)
        raw["temp"][s_d + 350 : s_d + 700] = np.linspace(43.0, 55.0, 350)

        r_v1 = run_phase2_mid_cure_guard(split, raw, recipes, hot_state_gate=False)
        r_v2 = run_phase2_mid_cure_guard(split, raw, recipes, hot_state_gate=True)
        self.assertTrue(bool(r_v1["alarm"][c_cold]), "v1 should reproduce cold-start FA")
        self.assertTrue(bool(r_v1["alarm"][c_dip]), "v1 should reproduce cold-dip FA")
        self.assertFalse(bool(r_v2["alarm"][c_cold]), "v2 hot_state_gate MUST suppress cold-start warmup")
        self.assertFalse(bool(r_v2["alarm"][c_dip]), "v2 hot_state_gate MUST suppress cold-dip rebound")

        # Verify strict causality of v2 under future tampering after cycle 218
        k_cut = 218
        raw_mod = {k: v.copy() for k, v in raw.items()}
        raw_mod["temp"][int(split.loc[k_cut + 1, "start_s"]) :] += 90.0
        r_v2_mod = run_phase2_mid_cure_guard(split, raw_mod, recipes, hot_state_gate=True)
        np.testing.assert_array_equal(r_v2["alarm"][: k_cut + 1], r_v2_mod["alarm"][: k_cut + 1])

    def test_10_phase2_v2_cold_start_first_tire_blowout_must_alarm(self) -> None:
        """Even on a cold-start first tire (40C), a true mid-cure blowout (>100C) MUST still alarm online."""
        split, raw, recipes = _make_synthetic_press(n_fit=80, n_cal=120, n_eval=30, seed=10)
        c_blow = 212
        s_b = int(split.loc[c_blow, "start_s"])
        # Starts cold at 40C, warms to 48C, then blows out at +320s up to 110C
        raw["temp"][s_b + 105 : s_b + 320] = np.linspace(40.0, 48.0, 215)
        raw["temp"][s_b + 320 : s_b + 700] = np.linspace(48.0, 110.0, 380)

        r_v2 = run_phase2_mid_cure_guard(split, raw, recipes, hot_state_gate=True)
        self.assertTrue(bool(r_v2["alarm"][c_blow]), "Cold-start first-tire mid-cure blowout MUST alarm!")
        # Must wait until real-time temperature actually exceeds normal hot ceiling (~60.5C), then fire online
        hit_off = float(r_v2["alarm_s"][c_blow]) - s_b
        self.assertGreater(hit_off, 320.0)
        self.assertLess(hit_off, 480.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
