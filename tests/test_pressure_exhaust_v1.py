from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "capsule_leak_pred" / "features" / "pressure_exhaust_v1.py"
SPEC = importlib.util.spec_from_file_location("pressure_exhaust_v1_standalone", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
pressure_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pressure_module)


H0_CFG = {
    "timing": {
        "cross_min_s": 450,
        "cross_max_s": 800,
        "pressure_drop_bar": 6.0,
        "plateau_min_bar": 8.0,
        "plateau_offset_start_s": -30,
        "plateau_offset_end_s": -10,
        "tail_margin_s": 30,
    }
}


def pressure_with_crossing(mark: int, length: int = 1200) -> np.ndarray:
    pressure = np.full(length, 12.0)
    pressure[mark:] = 5.0
    return pressure


class PressureExhaustV1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.b = pressure_module.make_detector("B")
        self.c = pressure_module.make_detector("C")

    def detect(self, detector, pressure, *, start=0, next_start=None, max_idx=None, **kwargs):
        if max_idx is None:
            max_idx = len(pressure) - 1
        return detector(pressure, start, next_start, max_idx, H0_CFG, check_tail_margin=False, **kwargs)

    def test_default_config_loads_by_standalone_path(self) -> None:
        self.assertEqual(pressure_module.make_detector("B").__name__, "detect_causal_exhaust_anchor_b")

    def test_b_searches_earlier_and_later_than_frozen_window(self) -> None:
        for mark in (449, 450, 800, 801, 817, 1000):
            with self.subTest(mark=mark):
                pressure = pressure_with_crossing(mark)
                ok, actual, _, reason = self.detect(
                    self.b, pressure, require_pre510=True
                )
                self.assertTrue(ok, reason)
                self.assertEqual(actual, mark)

    def test_h0_a_keeps_frozen_window_and_pre510_behavior(self) -> None:
        a = pressure_module.make_detector("A")
        p449 = pressure_with_crossing(449)
        self.assertEqual(a(p449, 0, None, len(p449) - 1, H0_CFG, check_tail_margin=False)[3], "no_6bar_crossing")
        p500 = pressure_with_crossing(500)
        self.assertEqual(a(p500, 0, None, len(p500) - 1, H0_CFG, require_pre510=True, check_tail_margin=False)[3], "mark_before_510")
        p817 = pressure_with_crossing(817)
        self.assertEqual(a(p817, 0, None, len(p817) - 1, H0_CFG, check_tail_margin=False)[3], "no_6bar_crossing")

    def test_requires_exactly_20_valid_high_pressure_reads(self) -> None:
        pressure = pressure_with_crossing(100)
        pressure[70] = 8.0
        result = self.detect(self.b, pressure)
        self.assertFalse(result[0])
        self.assertEqual(result[1], 100)
        self.assertEqual(result[3], "plateau_below_8bar")

        pressure = pressure_with_crossing(100)
        pressure[75] = np.nan
        self.assertEqual(self.detect(self.b, pressure)[3], "plateau_below_8bar")

    def test_rejects_missing_point_before_crossing(self) -> None:
        pressure = pressure_with_crossing(100)
        pressure[99] = np.nan
        result = self.detect(self.b, pressure)
        self.assertFalse(result[0])
        self.assertEqual(result[3], "no_6bar_crossing")

    def test_b_keeps_searching_after_plateau_failure(self) -> None:
        pressure = pressure_with_crossing(100)
        pressure[70] = 8.0
        pressure[101:160] = 12.0
        pressure[160:] = 5.0
        result = self.detect(self.b, pressure)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 160)

    def test_c_waits_for_three_low_samples_and_returns_t0(self) -> None:
        pressure = pressure_with_crossing(100)
        pressure[101:103] = 5.0
        result = self.detect(self.c, pressure, max_idx=101)
        self.assertFalse(result[0])
        self.assertEqual(result[3], "candidate_unconfirmed")
        result = self.detect(self.c, pressure, max_idx=102)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 100)

    def test_c_rejects_one_or_two_low_points_then_rearms_after_high_pressure(self) -> None:
        pressure = np.full(260, 12.0)
        pressure[80] = 5.0
        pressure[81] = 5.0
        pressure[82:150] = 12.0
        pressure[150:] = 5.0
        result = self.detect(self.c, pressure)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 150)

    def test_c_cancels_on_gap_and_retries_after_pressure_recovery(self) -> None:
        pressure = np.full(260, 12.0)
        pressure[80] = 5.0
        pressure[81] = np.nan
        pressure[82:150] = 12.0
        pressure[150:] = 5.0
        result = self.detect(self.c, pressure)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 150)

    def test_c_cancels_on_rebound_and_retries_later_crossing(self) -> None:
        pressure = np.full(260, 12.0)
        pressure[80] = 5.0
        pressure[81] = 6.0
        pressure[82:150] = 12.0
        pressure[150:] = 5.0
        result = self.detect(self.c, pressure)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 150)

    def test_c_preserves_first_lock_for_long_midcycle_drop(self) -> None:
        pressure = np.full(260, 12.0)
        pressure[80:86] = 5.0
        pressure[86:150] = 12.0
        pressure[150:] = 5.0
        result = self.detect(self.c, pressure)
        self.assertTrue(result[0], result[3])
        self.assertEqual(result[1], 80)

    def test_barcode_start_shift_does_not_move_anchor_when_plateau_remains(self) -> None:
        pressure = pressure_with_crossing(100, length=300)
        early = self.detect(self.b, pressure, start=0)
        later = self.detect(self.b, pressure, start=12)
        self.assertEqual(early[1], 100)
        self.assertEqual(later[1], 100)

    def test_anchor_offset_is_invariant_when_cycle_crosses_midnight(self) -> None:
        pressure = pressure_with_crossing(100, length=300)
        offset = 86_350
        shifted = np.full(offset, 12.0)
        shifted = np.concatenate((shifted, pressure))
        base = self.detect(self.c, pressure, start=0)
        across_midnight = self.detect(self.c, shifted, start=offset)
        self.assertTrue(base[0], base[3])
        self.assertTrue(across_midnight[0], across_midnight[3])
        self.assertEqual(across_midnight[1] - offset, base[1])

    def test_c_does_not_cross_cycle_or_read_past_max_idx(self) -> None:
        pressure = pressure_with_crossing(100, 140)
        result = self.detect(self.c, pressure, next_start=101, max_idx=139)
        self.assertFalse(result[0])
        self.assertEqual(result[3], "candidate_unconfirmed")

        result = self.detect(self.c, pressure, max_idx=100)
        self.assertFalse(result[0])
        self.assertEqual(result[3], "candidate_unconfirmed")

    def test_pre_window_cannot_reach_into_previous_cycle(self) -> None:
        pressure = pressure_with_crossing(100)
        result = self.detect(self.b, pressure, start=80)
        self.assertFalse(result[0])
        self.assertEqual(result[3], "plateau_below_8bar")

    def test_b_and_c_lock_from_the_visible_prefix_without_tail_margin(self) -> None:
        pressure = pressure_with_crossing(100, length=140)

        b_prefix = self.b(pressure[:101], 0, None, 100, H0_CFG)
        b_full = self.b(pressure, 0, None, 100, H0_CFG)
        self.assertTrue(b_prefix[0], b_prefix[3])
        self.assertTrue(b_full[0], b_full[3])
        self.assertEqual(b_prefix[1], 100)
        self.assertEqual(b_full[1], b_prefix[1])

        c_before_confirmation = self.c(pressure[:102], 0, None, 101, H0_CFG)
        self.assertFalse(c_before_confirmation[0])
        self.assertEqual(c_before_confirmation[3], "candidate_unconfirmed")
        c_prefix = self.c(pressure[:103], 0, None, 102, H0_CFG)
        c_full = self.c(pressure, 0, None, 102, H0_CFG)
        self.assertTrue(c_prefix[0], c_prefix[3])
        self.assertTrue(c_full[0], c_full[3])
        self.assertEqual(c_prefix[1], 100)
        self.assertEqual(c_full[1], c_prefix[1])

    def test_a_keeps_its_offline_tail_margin_check(self) -> None:
        cfg = {
            "timing": {
                **H0_CFG["timing"],
                "cross_min_s": 90,
                "cross_max_s": 110,
            }
        }
        pressure = pressure_with_crossing(100, length=120)
        detector = pressure_module.make_detector("A")
        no_check = detector(pressure, 0, None, 100, cfg, check_tail_margin=False)
        checked = detector(pressure, 0, None, 100, cfg, check_tail_margin=True)
        self.assertTrue(no_check[0], no_check[3])
        self.assertFalse(checked[0])
        self.assertEqual(checked[1], 100)
        self.assertTrue(math.isnan(checked[2]))
        self.assertEqual(checked[3], "tail_truncated")

    def test_arm_validation(self) -> None:
        with self.assertRaises(ValueError):
            pressure_module.make_detector("D")


if __name__ == "__main__":
    unittest.main()
