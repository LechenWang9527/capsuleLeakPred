"""Synthetic label reconciliation tests; no project label files are opened."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels2


def fc_row(machine: str, barcode: str, curing: str, cls: str, art: str) -> dict[str, object]:
    return {
        "machine": machine,
        "barcode": barcode,
        "curing": pd.Timestamp(curing),
        "cls": cls,
        "art": art,
        "invalid_source": False,
        "source_conflict": False,
    }


def daily(machine: str, date: str, quantity: float, art: str, leaky: bool | None,
          alarm: float, reason: str) -> dict[str, object]:
    return {
        "machine": machine,
        "date": pd.Timestamp(date),
        "quantity": quantity,
        "leaky_count": quantity if leaky else 0.0,
        "art": art,
        "leaky": leaky,
        "alarm": alarm,
        "reason": reason,
    }


class Labels2Tests(unittest.TestCase):
    def test_mixed_reasons_cross_midnight_and_machine_isolation(self) -> None:
        fc = pd.DataFrame([
            fc_row("CU215", "0000000001", "2026-08-27 23:30", "X/", "A"),
            fc_row("CU215", "0000000002", "2026-08-28 02:00", "X/", "A"),
            fc_row("CU215", "0000000003", "2026-09-08 09:00", "X/", "B"),
            fc_row("CU215", "0000000004", "2026-09-14 09:00", "O/", "C"),
            fc_row("CU914", "0000000005", "2026-09-14 10:00", "X/", "D"),
        ])
        ledger = [
            daily("CU215", "2026-08-27", 2, "A", True, 1.0, "Bottom Crack"),
        ]
        holes = [{
            "machine": "CU215", "date": pd.Timestamp("2026-09-08"),
            "art": "B", "quantity": 1.0, "reason": "Small Hole",
        }]
        index = pd.DataFrame([
            {"machine": "CU215", "cycle_idx": n, "barcode": f"{n:010d}",
             "start_time": pd.Timestamp(start)}
            for n, start in ((1, "2026-08-27 23:29"), (2, "2026-08-28 01:59"),
                             (3, "2026-09-08 08:59"), (4, "2026-09-14 08:59"))
        ])

        result = labels2._reconcile_tables(fc, ledger, holes, index)

        self.assertEqual(len(result), 4)
        self.assertEqual(result.iloc[0].category, "target")
        self.assertEqual(result.iloc[1].category, "target")
        self.assertEqual(result.iloc[0].event, result.iloc[1].event)
        self.assertNotEqual(result.iloc[1].event, result.iloc[2].event)
        self.assertEqual(result.iloc[2].category, "pinhole")
        self.assertEqual(result.iloc[3].category, "other")
        self.assertEqual(result.iloc[0].factory_alarm, 1.0)
        self.assertEqual(result.iloc[0].time_diff_s, 60.0)

    def test_ambiguous_daily_and_cycle_matches_remain_pending(self) -> None:
        fc = pd.DataFrame([
            fc_row("CU107", "0000000010", "2026-11-03 08:00", "X/", "E"),
            fc_row("CU107", "0000000011", "2026-11-07 08:00", "X/", "F"),
        ])
        ledger = [
            daily("CU107", "2026-11-03", 1, "E", True, 0.0, "Bottom Crack A"),
            daily("CU107", "2026-11-03", 1, "E", True, 1.0, "Bottom Crack B"),
            daily("CU107", "2026-11-07", 1, "F", True, 1.0, "Bottom Crack"),
        ]
        index = pd.DataFrame([
            {"machine": "CU107", "cycle_idx": 1, "barcode": "0000000010",
             "start_time": pd.Timestamp("2026-11-03 07:59")},
            {"machine": "CU107", "cycle_idx": 2, "barcode": "0000000011",
             "start_time": pd.Timestamp("2026-11-07 07:59")},
            {"machine": "CU107", "cycle_idx": 3, "barcode": "0000000011",
             "start_time": pd.Timestamp("2026-11-07 08:01")},
        ])

        result = labels2._reconcile_tables(fc, ledger, [], index)

        self.assertEqual(result.category.tolist(), ["pending", "pending"])
        self.assertTrue(np.isnan(result.loc[0, "factory_alarm"]))
        self.assertTrue(np.isnan(result.loc[1, "time_diff_s"]))
        self.assertIn("ambiguous", result.loc[0, "reason"])
        self.assertIn("ambiguous", result.loc[1, "reason"])

    def test_2026_09_16_0144_is_always_pending(self) -> None:
        fc = pd.DataFrame([
            fc_row("CU215", "0000000020", "2026-09-16 01:44", "X/", "G"),
        ])
        ledger = [daily("CU215", "2026-09-16", 1, "G", True, 1.0, "Bottom Crack")]
        index = pd.DataFrame([{
            "machine": "CU215", "cycle_idx": 20, "barcode": "0000000020",
            "start_time": pd.Timestamp("2026-09-16 01:43"),
        }])

        result = labels2._reconcile_tables(fc, ledger, [], index)

        self.assertEqual(result.loc[0, "category"], "pending")
        self.assertIn("held pending", result.loc[0, "reason"])


if __name__ == "__main__":
    unittest.main()
