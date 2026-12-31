"""Reference, first-tire and coverage accounting for T02-B03-R04."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .fleet_metrics import metrics, review_labels


class FleetReviewTest(unittest.TestCase):
    def test_identical_keys_unscored_first_and_other_outcomes(self) -> None:
        ids = np.arange(8)
        trace = pd.DataFrame(dict(machine="M", cycle_idx=ids, start_s=ids*600))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.npz"
            np.savez(f, cycle_starts=ids*600, cycle_split_role=["eval"]*8,
                     cycle_recipes=["x"]*2+["y"]*6,
                     cycle_is_ref=np.array([True, False, False, True, True, False, False, True]),
                     cycle_is_pin=ids == 5, cycle_is_pending=ids == 6,
                     cycle_is_leak=(ids == 1) | (ids == 2),
                     cycle_event_ids=["", "L", "L", "", "", "", "", ""])
            with self.assertRaises(AssertionError):
                review_labels(f, trace.iloc[1:].copy(), 50)
            df = review_labels(f, trace, 50)
        df["A_scorable"] = ids != 3
        df["A_alarm"] = ids == 0
        df["A_time"] = np.where(df.A_alarm, 10., np.nan)
        df["early_raw"] = np.nan
        df["F_scorable"] = ids != 1
        df["F_alarm"] = (ids >= 2) & (ids < 7)
        df["F_time"] = np.where(df.F_alarm, df.start_s + 80, np.nan)
        result = metrics(df, "F")
        self.assertEqual((result["first_hits"], result["event_hits"], result["n_events"]), (0, 1, 1))
        self.assertEqual((result["ref_fa"], result["common_fa"], result["ref_scorable"]), (2, 1, 4))
        self.assertEqual((result["other_alarms"], result["switch_first50_fa"]), (2, 2))
        self.assertEqual((result["fa_added"], result["fa_removed"]), (2, 1))

