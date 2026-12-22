"""Regression checks for machine-level historian exports."""

from pathlib import Path
import tempfile
import unittest

from capsule_leak_pred.features.machine_phases import read_export, segment_machine


class MachineTests(unittest.TestCase):
    def test_barcode_bounds_and_gap(self) -> None:
        """Repeated samples stay in one cycle and missing seconds cannot shift tags."""
        header = "site\nTag,TimeStamp,QualityState,Value\n"
        tags = {"barcode": "ID", "pressure": "P"}
        lines = [
            f"CU1_CU_{tag},12/09/2026 00:00:0{i}:001,Good,{value}\n"
            for tag, values in (("ID", ["", 10, 10, 11]), ("P", [1, 2, 3, 4]))
            for i, value in enumerate(values)
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "machine.csv"
            path.write_text(header + "".join(lines), encoding="utf-8")
            origin, channels = read_export(path, "CU1", tags)
            result = segment_machine("CU1", origin, channels, 90)
            self.assertEqual(result.barcode.tolist(), [10, 11])
            self.assertEqual(result.start_time.dt.second.tolist(), [1, 3])
            self.assertEqual(result.ends_at_file_boundary.tolist(), [False, True])
            self.assertTrue(result.p4a_confirmed.isna().all())
            path.write_text(header + "".join(lines[:-2] + lines[-1:]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "continuous"):
                read_export(path, "CU1", tags)
