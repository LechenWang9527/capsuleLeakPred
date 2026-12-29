"""Read-only regression checks on the locked B04 artifacts."""
import json
import unittest

import numpy as np
import pandas as pd

from evaluate import CFG, HERE, digest, verify, reconcile, rate
from replay import B, CORE, CACHE
from check_windows import sensor_runs


class TestB04(unittest.TestCase):
    """Check source identity, raw exclusions, time support and reference denominators."""

    def test_locked_inputs_and_predictions(self) -> None:
        """Both replays retain the same frozen code, cache and feature inputs."""
        base = HERE/"blind02"
        verify(base)
        verify(HERE/"delayed01")
        self.assertEqual(digest(base/"lock.json"),
                         "551d32819ef96089980f40272ecdb045b4f6240173061e8b9222c26d8f24d07c")
        inputs = json.loads((base/"inputs.json").read_text(encoding="utf-8"))
        for path,h in inputs["inputs"].items():
            self.assertEqual(digest(HERE.parents[1]/path),h)
        for m in CFG["machines"]:
            for name in CFG["frozen_arms"]:
                f = f"{m}_{name}.csv"
                self.assertEqual(digest(base/f),digest(HERE/"delayed01"/f))

    def test_850_is_missing_and_coverage_loss_retained(self) -> None:
        """Pre-masking must not alter cleaned samples or drop unscored records."""
        for m,expected in zip(CFG["machines"],[80,2062]):
            raw = np.load(CACHE/f"{m}.npz")["temp"]
            mask = raw==CFG["temp_check_c"]
            self.assertEqual(mask.sum(),expected)
            np.testing.assert_array_equal(B._clean_temperature(raw,CORE),
                                          B._clean_temperature(np.where(mask,np.nan,raw),CORE))
            df = pd.read_csv(HERE/"blind02"/f"{m}_S4b.csv")
            windows = pd.read_csv(HERE/f"{m}_windows.csv").query("route=='R2'")
            struck = df.merge(windows).query("bad_pre60_to_post30>0")
            self.assertEqual(len(struck),int(m=="CU809"))
            self.assertFalse(struck.scorable.any())
            self.assertFalse(struck.alarm.any())
            self.assertEqual((~df.scorable).sum(),2)

    def test_sensor_run_boundaries(self) -> None:
        """Never wrap a missing border observation to the opposite end of the file."""
        x = CFG["temp_check_c"]
        runs = sensor_runs("fixture",np.array([x,49,x,x,51,x]))
        self.assertEqual(runs.seconds.tolist(),[1,2,1])
        self.assertTrue(pd.isna(runs.before_c.iloc[0]))
        self.assertTrue(pd.isna(runs.after_c.iloc[-1]))
        self.assertEqual((runs.before_c.iloc[1],runs.after_c.iloc[1]),(49,51))
        real = pd.read_csv(HERE/"CU809_850.csv").sort_values("seconds").iloc[-1]
        self.assertEqual((real.seconds,real.before_c,real.after_c),(1650,51.3,57.1))

    def test_counts_and_outcomes(self) -> None:
        """Cross-check exclusions by machine, pinhole event and scored reference set."""
        fc = reconcile(HERE/"blind02")
        self.assertEqual(len(fc),5)
        self.assertEqual(fc.event.nunique(),2)
        df = pd.read_csv(HERE/"cycles.csv",low_memory=False,dtype={"barcode":str})
        self.assertFalse(df.duplicated(["machine","arm","cycle_idx"]).any())
        self.assertTrue(df.pin.equals(df.barcode.isin(fc.barcode)))
        for m,n,p in [("CU512",2727,4),("CU809",2679,1)]:
            g = df[(df.machine==m)&(df.arm=="S4b")]
            self.assertEqual((rate(g)["scored"],rate(g)["fa"],rate(g)["pin"]),(n,0,p))
            self.assertEqual(len(g),n+p+2)
            self.assertTrue(g.loc[g.alarm,"alarm_rel_t0_s"].between(0,30).all())
        h = df[df.arm=="H0"]
        self.assertEqual(set(h.machine),{"CU512"})
        self.assertEqual((rate(h)["scored"],rate(h)["fa"]),(2718,10))
        self.assertEqual(df.query("arm=='S4b' and machine=='CU512' and segment==8").scorable.sum(),180)


if __name__=="__main__":
    unittest.main()
