"""Tests for the single-cycle phase-detection CSV command."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from capsule_leak_pred.features.adaptive_nine_phase_v1 import detect_cycle


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "detect_phases.py"
PHASES = ("p0", "p1", "p2a", "p2b", "p3a", "p3b", "p4a", "b", "p4b")
FIELDS = ("phase", "at", "confirmed", "reason")


def _cycle() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic 1 Hz pressure, temperature, and valve cycle."""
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

    temperature = np.full(pressure.size, 87.5, dtype=np.float64)
    temperature[:56] = 100.0
    temperature[56:76] = np.linspace(100.0, 87.5, 20)
    valve = np.zeros(pressure.size, dtype=np.float64)
    return pressure, temperature, valve


def _write_input(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_cli(input_path: Path, working_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(input_path)],
        cwd=working_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


class DetectPhasesCliTests(unittest.TestCase):
    def test_csv_output_matches_detect_cycle_for_normal_synthetic_cycle(self) -> None:
        pressure, temperature, valve = _cycle()
        expected = detect_cycle(pressure, temperature, valve)

        with tempfile.TemporaryDirectory() as directory:
            working_dir = Path(directory)
            input_path = working_dir / "cycle.csv"
            rows = [
                {
                    "pressure": pressure[index],
                    "temperature": temperature[index],
                    "valve": valve[index],
                }
                for index in range(pressure.size)
            ]
            _write_input(input_path, ("pressure", "temperature", "valve"), rows)
            completed = _run_cli(input_path.resolve(), working_dir)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        reader = csv.DictReader(io.StringIO(completed.stdout))
        self.assertEqual(tuple(reader.fieldnames or ()), FIELDS)
        output_rows = list(reader)
        self.assertEqual(tuple(row["phase"] for row in output_rows), PHASES)

        for row in output_rows:
            event = expected[row["phase"]]
            expected_at = "" if event["at"] is None else str(int(event["at"]))
            expected_confirmed = (
                "" if event["confirmed"] is None else str(int(event["confirmed"]))
            )
            self.assertEqual(row["at"], expected_at, row["phase"])
            self.assertEqual(row["confirmed"], expected_confirmed, row["phase"])
            self.assertEqual(row["reason"], event["reason"], row["phase"])

    def test_all_missing_pressure_is_reported_as_unobserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            working_dir = Path(directory)
            input_path = working_dir / "missing_pressure.csv"
            rows = [{"pressure": ""} for _ in range(12)]
            _write_input(input_path, ("pressure",), rows)
            completed = _run_cli(input_path.resolve(), working_dir)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        reader = csv.DictReader(io.StringIO(completed.stdout))
        self.assertEqual(tuple(reader.fieldnames or ()), FIELDS)
        output_rows = list(reader)
        self.assertEqual(tuple(row["phase"] for row in output_rows), PHASES)
        for row in output_rows:
            self.assertEqual(row["at"], "", row["phase"])
            self.assertEqual(row["confirmed"], "", row["phase"])
            self.assertEqual(row["reason"], "pressure_missing", row["phase"])

    def test_missing_pressure_header_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            working_dir = Path(directory)
            input_path = working_dir / "wrong_header.csv"
            _write_input(input_path, ("temp",), [{"temp": 90.0}])
            completed = _run_cli(input_path.resolve(), working_dir)

        self.assertNotEqual(completed.returncode, 0)
        self.assertTrue(completed.stderr.strip())


if __name__ == "__main__":
    unittest.main()
