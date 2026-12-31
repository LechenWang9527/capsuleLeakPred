"""Exact, separate temperature inputs for case testing."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_case_channels import inspect_csv, route  # noqa: E402
from check_case_outcomes import find_segments, rising_edges  # noqa: E402


class TestCaseChannels(unittest.TestCase):
    def test_noncontiguous_barcode_is_ambiguous(self) -> None:
        bc = np.array([101, 101, np.nan, 102, 101])
        self.assertEqual(find_segments(bc, 101), [(0, 1), (4, 4)])
        self.assertEqual(find_segments(bc, 102), [(3, 3)])
        self.assertEqual(find_segments(bc, 103), [])

    def test_alarm_hold_or_missing_previous_second_is_not_an_edge(self) -> None:
        faw = np.array([1, 1, 0, 1, 1, np.nan, 1, 0, 1])
        self.assertEqual(rising_edges(faw).tolist(), [3, 8])

    def test_alphabetic_machine_can_have_original_sensor(self) -> None:
        data = (b"Hefei HH1\r\nWorkcenter,Tag,TimeStamp,QualityState,Value,Aggregate\r\n"
                b"CUG02,CUG02_CU_INF_TemperatureLeakyBladder_Actual,t,Good,70.1,None\r\n")
        self.assertEqual(route(inspect_csv(BytesIO(data), ["CUG02"]), "CUG02"), "leak_temp")

    def test_pt100_is_not_original_and_aliases_do_not_count(self) -> None:
        data = (b"Workcenter,Tag,QualityState,Value\n"
                b"CUF02,CUF02_CU_CU_TemperaturePT100InBladder_Actual,Good,71\n"
                b"CUF02,CUF02_CU_INF_TemperatureLeakyBladder_Actual,Bad,0\n"
                b"CUF02,CUF02_CU_INF_TemperatureLeakyBladder_Actual,Good,\n"
                b"CUC02,CUC02_CU_CU_TemperaturePT100T_Actual,Good,72\n"
                b"CUC02,CUC02_CU_DM_TemperatureAverageLeakyBladder_Actual,Good,72\n")
        counts = inspect_csv(BytesIO(data), ["CUF02", "CUC02"])
        self.assertEqual(route(counts, "CUF02"), "pt100_separate")
        self.assertEqual(route(counts, "CUC02"), "no_temperature")

    def test_conflicting_machine_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Workcenter"):
            inspect_csv(BytesIO(b"Workcenter,Tag,QualityState,Value\n"
                                b"CUG07,CU321_CU_INF_Barcode_Actual,Good,123\n"), ["CUG07"])

    def test_both_channels_keep_distinct_counts(self) -> None:
        data = (b"Workcenter,Tag,QualityState,Value\n"
                b"CU321,CU321_CU_CU_TemperaturePT100InBladder_Actual,Good,71\n"
                b"CU321,CU321_CU_INF_TemperatureLeakyBladder_Actual,Good,70\n")
        counts = inspect_csv(BytesIO(data), ["CU321"])
        self.assertEqual(route(counts, "CU321"), "both_review_separately")
        self.assertEqual(counts["CU321", "leak_temp"], 1)
        self.assertEqual(counts["CU321", "pt100"], 1)


if __name__ == "__main__":
    unittest.main()
