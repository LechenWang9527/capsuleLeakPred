"""Tests for causal S2-S4 nine-phase detection."""

from __future__ import annotations

import unittest

import numpy as np

from capsule_leak_pred.features.adaptive_nine_phase_v1 import (
    _apply_phase_order_guards,
    detect_cycle,
    load_config,
)


def _cycle(*, temperature: bool = True) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    pressure = np.zeros(230, dtype=np.float64)
    pressure[:30] = 0.1
    pressure[30:51] = np.linspace(0.1, 20.0, 21)
    pressure[51:100] = 20.0
    pressure[100:121] = np.linspace(20.0, 12.0, 21)
    pressure[121:160] = 12.0
    pressure[160:181] = np.linspace(12.0, 0.0, 21)
    pressure[181:190] = 0.0
    pressure[190] = 1.5
    pressure[191] = 3.0
    pressure[192:200] = 0.0
    pressure[200:211] = -5.0
    pressure[211:] = 0.0

    temp_values = np.full(pressure.size, 87.5, dtype=np.float64)
    temp_values[:56] = 100.0
    temp_values[56:76] = np.linspace(100.0, 87.5, 20)
    return pressure, temp_values if temperature else None, np.zeros(pressure.size)


class AdaptiveNinePhaseTests(unittest.TestCase):
    def test_load_config_has_stage_defaults(self) -> None:
        config = load_config()
        self.assertEqual(config["version"], 1)
        self.assertIn("relative_anchor_fraction", config["pressure"])

    def test_s2_s3_s4_events_are_distinct_and_causal(self) -> None:
        pressure, temperature, valve = _cycle()
        result = detect_cycle(pressure, temperature, valve, start=0)

        self.assertIsNotNone(result["p1"]["confirmed"])
        self.assertIsNotNone(result["p2a"]["confirmed"])
        self.assertIsNotNone(result["p2b"]["confirmed"])
        self.assertIsNotNone(result["p3a"]["confirmed"])
        self.assertIsNotNone(result["p3b"]["confirmed"])
        self.assertIsNotNone(result["p4a"]["confirmed"])
        self.assertEqual(result["anchor_b"]["at"], 171)
        self.assertEqual(result["anchor_rel"]["at"], 170)
        self.assertEqual(result["b"]["at"], 191)
        self.assertEqual(result["b"]["confirmed"], 192)
        self.assertEqual(result["p4b"]["at"], 200)
        self.assertEqual(result["end"]["at"], 211)
        self.assertLessEqual(result["anchor_rel"]["at"], result["anchor_b"]["at"])

    def test_b_zero_point_is_unchanged_when_future_is_truncated(self) -> None:
        pressure, temperature, valve = _cycle()
        full = detect_cycle(pressure, temperature, valve)
        truncated = detect_cycle(pressure[:173], temperature[:173], valve[:173])

        self.assertEqual(full["anchor_b"], truncated["anchor_b"])
        for key in ("p1", "p2a", "p2b", "p3a", "p3b", "p4a"):
            self.assertEqual(full[key], truncated[key])
        self.assertIsNone(truncated["end"]["at"])
        self.assertIsNone(truncated["end"]["confirmed"])

    def test_temperature_is_only_needed_for_p2a_p2b_split(self) -> None:
        pressure, _, valve = _cycle(temperature=False)
        result = detect_cycle(pressure, None, valve)

        self.assertEqual(result["p2b"]["reason"], "temperature_missing")
        self.assertIsNotNone(result["p3a"]["confirmed"])
        self.assertIsNotNone(result["p4a"]["confirmed"])
        self.assertEqual(result["anchor_b"]["at"], 171)

    def test_flat_temperature_does_not_invent_thermal_boundary(self) -> None:
        pressure, temperature, valve = _cycle()
        temperature[:] = 90.0
        result = detect_cycle(pressure, temperature, valve)

        self.assertIsNone(result["p2b"]["at"])
        self.assertEqual(result["p2b"]["reason"], "thermal_split_not_observable")

    def test_missing_valve_does_not_block_pressure_pulse_or_anchor(self) -> None:
        pressure, temperature, _ = _cycle()
        result = detect_cycle(pressure, temperature, None)

        self.assertEqual(result["b"]["at"], 191)
        self.assertEqual(result["b"]["confirmed"], 192)
        self.assertEqual(result["b"]["reason"], "pressure_pulse_confirmed_valve_missing")
        self.assertEqual(result["anchor_b"]["at"], 171)

    def test_long_rebound_is_not_confirmed_as_unload_pulse(self) -> None:
        pressure, temperature, valve = _cycle()
        pressure[190:208] = 3.0
        result = detect_cycle(pressure, temperature, valve)

        self.assertEqual(result["b"]["at"], 190)
        self.assertIsNone(result["b"]["confirmed"])
        self.assertEqual(result["b"]["reason"], "pulse_return_not_observed")

    def test_zero_gauge_tail_does_not_create_vacuum_or_end(self) -> None:
        pressure, temperature, valve = _cycle()
        pressure[200:] = 0.0
        result = detect_cycle(pressure, temperature, valve)

        self.assertIsNone(result["p4b"]["at"])
        self.assertEqual(result["p4b"]["reason"], "vacuum_not_observed")
        self.assertIsNone(result["end"]["at"])

    def test_history_supplies_initial_baseline_without_prebarcode_plateau(self) -> None:
        pressure, temperature, valve = _cycle()
        result = detect_cycle(
            pressure,
            temperature,
            valve,
            history={"low_ref": 9.0, "high_ref": 25.0, "noise_ref": 0.2},
        )

        self.assertAlmostEqual(result["diagnostics"]["low_pressure_reference_bar"], 9.0)
        self.assertEqual(result["diagnostics"]["low_reference_source"], "history_initial_estimate")
        self.assertEqual(result["diagnostics"]["history_high_ref_bar"], 25.0)

    def test_pressure_validation_rejects_mismatched_channels(self) -> None:
        pressure, temperature, _ = _cycle()
        with self.assertRaisesRegex(ValueError, "temperature"):
            detect_cycle(pressure, temperature[:-1])

    def test_nonzero_start_returns_relative_temperature_boundary(self) -> None:
        pressure, temperature, valve = _cycle()
        prefix_length = 20
        pressure_with_prefix = np.concatenate((np.full(prefix_length, 0.1), pressure))
        temperature_with_prefix = np.concatenate((np.full(prefix_length, 100.0), temperature))
        valve_with_prefix = np.concatenate((np.zeros(prefix_length), valve))

        base = detect_cycle(pressure, temperature, valve)
        prefixed = detect_cycle(
            pressure_with_prefix,
            temperature_with_prefix,
            valve_with_prefix,
            start=prefix_length,
        )

        for key in ("p1", "p2a", "p2b", "p3a", "p3b", "p4a", "anchor_b", "anchor_rel"):
            self.assertEqual(base[key], prefixed[key])

    def test_first_ten_seconds_of_rise_are_not_used_as_noise(self) -> None:
        pressure = np.concatenate((np.linspace(0.0, 10.0, 10), np.full(20, 10.0)))
        result = detect_cycle(pressure)

        self.assertIsNotNone(result["p1"]["confirmed"])
        self.assertLessEqual(result["p1"]["confirmed"], 9)
        self.assertEqual(result["diagnostics"]["low_reference_source"], "cycle_first_finite_sample")

    def test_rise_candidate_can_precede_barcode_but_confirmation_cannot(self) -> None:
        pressure = np.concatenate((np.zeros(10), np.arange(1.0, 6.0)))
        result = detect_cycle(pressure, start=14)

        self.assertLess(result["p1"]["at"], 0)
        self.assertEqual(result["p1"]["confirmed"], 0)

    def test_history_supplies_low_reference_when_initial_pressure_is_rising(self) -> None:
        pressure = np.concatenate((np.linspace(0.0, 10.0, 10), np.full(20, 10.0)))
        result = detect_cycle(pressure, history={"low_ref": 0.0, "noise_ref": 0.1})

        self.assertEqual(result["diagnostics"]["low_reference_source"], "history_initial_estimate")
        self.assertAlmostEqual(result["diagnostics"]["low_pressure_reference_bar"], 0.0)
        self.assertIsNotNone(result["p1"]["confirmed"])

    def test_confirmed_events_do_not_change_after_more_future_samples(self) -> None:
        pressure, temperature, valve = _cycle()
        full = detect_cycle(pressure, temperature, valve)
        event_keys = ("p0", "p1", "p2a", "p2b", "p3a", "p3b", "p4a", "b", "anchor_b", "anchor_rel")

        for stop in (70, 85, 100, 130, 160, 173):
            prefix = detect_cycle(pressure[:stop], temperature[:stop], valve[:stop])
            for key in event_keys:
                confirmed = full[key]["confirmed"]
                if confirmed is not None and confirmed < stop:
                    self.assertEqual(full[key], prefix[key], msg=f"{key} changed at prefix {stop}")

    def test_mid_platform_search_skips_stable_level_too_close_to_high(self) -> None:
        pressure = np.zeros(220, dtype=np.float64)
        pressure[:20] = 0.1
        pressure[20:41] = np.linspace(0.1, 20.0, 21)
        pressure[41:80] = 20.0
        pressure[80:92] = np.linspace(20.0, 19.0, 12)
        pressure[92:112] = 19.0
        pressure[112:132] = np.linspace(19.0, 12.0, 20)
        pressure[132:160] = 12.0
        pressure[160:181] = np.linspace(12.0, 0.0, 21)
        pressure[181:] = 0.0

        result = detect_cycle(pressure)

        self.assertIsNotNone(result["p3b"]["confirmed"])
        self.assertGreaterEqual(result["p3b"]["at"], 131)
        self.assertLess(result["p3b"]["at"], 160)

    def test_slow_pressure_rises_across_former_fixed_duration_limits(self) -> None:
        for duration_s, final_pressure in ((140, 20.0), (160, 5.0)):
            with self.subTest(duration_s=duration_s, final_pressure=final_pressure):
                pressure = np.concatenate(
                    (
                        np.full(20, 0.1),
                        np.linspace(0.1, final_pressure, duration_s + 1),
                        np.full(20, final_pressure),
                    )
                )
                result = detect_cycle(pressure)

                self.assertIsNotNone(result["p1"]["confirmed"])
                self.assertLess(result["p1"]["confirmed"], duration_s + 20)

    def test_p1_starts_after_independent_p0_step_with_or_without_valve(self) -> None:
        start = 20
        pressure = np.concatenate(
            (
                np.full(start, 0.2),
                np.full(20, 0.2),
                np.linspace(0.2, 1.2, 4),
                np.linspace(1.2, 12.0, 160),
                np.full(30, 12.0),
            )
        )
        valve = np.zeros(pressure.size)
        p0_rel = 20
        valve[start + p0_rel + 1 : start + p0_rel + 3] = 2.0

        with_valve = detect_cycle(pressure, valve=valve, start=start)
        without_valve = detect_cycle(pressure, start=start)
        p0_confirmed_abs = start + int(with_valve["p0"]["confirmed"])
        p0_prefix = detect_cycle(
            pressure[: p0_confirmed_abs + 1],
            valve=valve[: p0_confirmed_abs + 1],
            start=start,
        )

        self.assertIsNotNone(with_valve["p0"]["confirmed"])
        self.assertEqual(with_valve["p0"], p0_prefix["p0"])
        self.assertGreaterEqual(with_valve["p1"]["at"], 24)
        self.assertGreaterEqual(without_valve["p1"]["at"], 24)
        self.assertEqual(without_valve["p0"]["reason"], "no_independent_forming_evidence")

    def test_p0_uses_earliest_confirmed_pressure_or_valve_evidence(self) -> None:
        pressure = np.zeros(120, dtype=np.float64)
        valve = pressure.copy()
        valve[22:26] = 10.0
        pressure[34:50] = 1.2

        full = detect_cycle(pressure, valve=valve, start=20)
        valve_prefix = detect_cycle(pressure[:24], valve=valve[:24], start=20)
        longer_prefix = detect_cycle(pressure[:40], valve=valve[:40], start=20)

        self.assertEqual(full["p0"]["reason"], "valve_open_transition")
        self.assertEqual(full["p0"], {"at": 2, "confirmed": 3, "reason": "valve_open_transition"})
        self.assertEqual(valve_prefix["p0"], full["p0"])
        self.assertEqual(longer_prefix["p0"], full["p0"])

    def test_p0_prefers_pressure_when_both_confirm_in_same_second(self) -> None:
        pressure = np.zeros(80, dtype=np.float64)
        valve = pressure.copy()
        pressure[30:50] = 1.2
        valve[33:36] = 10.0

        result = detect_cycle(pressure, valve=valve, start=20)

        self.assertEqual(result["p0"]["reason"], "small_pressure_step")
        self.assertEqual(result["p0"]["confirmed"], 14)

    def test_cold_start_baseline_does_not_move_after_published_cutoff(self) -> None:
        pressure = np.zeros(120, dtype=np.float64)
        valve = pressure.copy()
        valve[22:26] = 10.0
        pressure[34:50] = 1.2
        cutoff = 24
        prefix = detect_cycle(pressure[:cutoff + 1], valve=valve[:cutoff + 1], start=20)

        poisoned = pressure.copy()
        poisoned[25:35] = np.array([-5.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0])
        full_poisoned = detect_cycle(poisoned, valve=valve, start=20)

        self.assertEqual(prefix["p0"], {"at": 2, "confirmed": 3, "reason": "valve_open_transition"})
        self.assertIsNone(prefix["p1"]["confirmed"])
        self.assertFalse(
            full_poisoned["p1"]["confirmed"] is not None
            and full_poisoned["p1"]["confirmed"] <= cutoff - 20,
            msg=full_poisoned["p1"],
        )

    def test_late_p0_after_confirmed_p1_is_marked_unknown(self) -> None:
        pressure = np.concatenate((np.zeros(30), np.linspace(0.0, 10.0, 31), np.full(30, 10.0)))
        valve = np.zeros(pressure.size)
        valve[60:62] = 10.0

        result = detect_cycle(pressure, valve=valve)

        self.assertEqual(result["p0"]["reason"], "phase_order_conflict_after_p1")
        self.assertIsNone(result["p0"]["confirmed"])
        self.assertIsNotNone(result["p1"]["confirmed"])

    def test_order_guard_keeps_p0_when_p1_was_not_confirmed_yet(self) -> None:
        result = {
            "p0": {"at": 5, "confirmed": 7, "reason": "valve_open_transition"},
            "p1": {"at": 3, "confirmed": 8, "reason": "sustained_pressure_rise"},
            "p2b": {"at": 12, "confirmed": 20, "reason": "cooling_settled"},
            "p3a": {"at": 10, "confirmed": 21, "reason": "pressure_drop"},
            "b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "p4b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "end": {"at": None, "confirmed": None, "reason": "not_observed"},
            "p4a": {"at": None, "confirmed": None, "reason": "not_observed"},
            "anchor_rel": {"at": None, "confirmed": None, "reason": "not_observed"},
        }

        _apply_phase_order_guards(result)

        self.assertEqual(result["p0"]["confirmed"], 7)
        self.assertEqual(result["p2b"]["confirmed"], 20)

    def test_late_p2b_is_marked_unknown_without_removing_p3a(self) -> None:
        result = {
            "p0": {"at": None, "confirmed": None, "reason": "unknown"},
            "p1": {"at": 0, "confirmed": 5, "reason": "rise"},
            "p2b": {"at": 45, "confirmed": 54, "reason": "cooling_settled"},
            "p3a": {"at": 40, "confirmed": 50, "reason": "pressure_drop"},
            "b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "p4b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "end": {"at": None, "confirmed": None, "reason": "not_observed"},
            "p4a": {"at": None, "confirmed": None, "reason": "not_observed"},
            "anchor_rel": {"at": None, "confirmed": None, "reason": "not_observed"},
        }

        _apply_phase_order_guards(result)

        self.assertEqual(result["p2b"]["at"], 45)
        self.assertIsNone(result["p2b"]["confirmed"])
        self.assertEqual(result["p2b"]["reason"], "phase_order_conflict_after_p3a")
        self.assertEqual(result["p3a"]["confirmed"], 50)

    def test_late_pressure_p0_does_not_retract_already_confirmed_p1(self) -> None:
        pressure = np.zeros(120, dtype=np.float64)
        pressure[20:25] = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        pressure[25:50] = 10.0
        pressure[50:90] = 2.0

        result = detect_cycle(pressure)

        self.assertEqual(result["p0"]["at"], 50)
        self.assertIsNone(result["p0"]["confirmed"])
        self.assertEqual(result["p0"]["reason"], "phase_order_conflict_after_p1")
        self.assertIsNotNone(result["p1"]["confirmed"])

    def test_relative_anchor_confirmation_waits_for_p4a_dependency(self) -> None:
        result = {
            "p0": {"at": None, "confirmed": None, "reason": "unknown"},
            "p1": {"at": 0, "confirmed": 5, "reason": "rise"},
            "p2b": {"at": 50, "confirmed": 60, "reason": "cooling"},
            "p3a": {"at": 100, "confirmed": 102, "reason": "drop"},
            "p4a": {"at": 678, "confirmed": 678, "reason": "fast_drop"},
            "anchor_rel": {"at": 675, "confirmed": 677, "reason": "relative_cross"},
            "b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "p4b": {"at": None, "confirmed": None, "reason": "not_observed"},
            "end": {"at": None, "confirmed": None, "reason": "not_observed"},
        }

        _apply_phase_order_guards(result)

        self.assertEqual(result["anchor_rel"]["at"], 675)
        self.assertEqual(result["anchor_rel"]["confirmed"], 678)
        self.assertEqual(
            result["anchor_rel"]["reason"],
            "relative_crossing_confirmed_after_p4a_dependency",
        )

    def test_late_unload_pulse_after_vacuum_or_end_is_not_confirmed(self) -> None:
        result = {
            "p0": {"at": None, "confirmed": None, "reason": "unknown"},
            "p1": {"at": 0, "confirmed": 5, "reason": "rise"},
            "p2b": {"at": 50, "confirmed": 60, "reason": "cooling"},
            "p3a": {"at": 100, "confirmed": 102, "reason": "drop"},
            "p4a": {"at": 150, "confirmed": 154, "reason": "fast_drop"},
            "anchor_rel": {"at": 170, "confirmed": 172, "reason": "relative_cross"},
            "b": {"at": 220, "confirmed": 222, "reason": "pulse"},
            "p4b": {"at": 180, "confirmed": 182, "reason": "vacuum"},
            "end": {"at": 200, "confirmed": 202, "reason": "vacuum_exit"},
        }

        _apply_phase_order_guards(result)

        self.assertEqual(result["b"]["at"], 220)
        self.assertIsNone(result["b"]["confirmed"])
        self.assertEqual(result["b"]["reason"], "phase_order_conflict_after_p4b")
        self.assertEqual(result["p4b"]["confirmed"], 182)
        self.assertEqual(result["end"]["confirmed"], 202)


if __name__ == "__main__":
    unittest.main()
