"""Read-only contract checks for the independent B04 second batch."""
import json
import unittest

import numpy as np
import pandas as pd

from evaluate2 import stats, event_rows
from join2 import index_table
from run2 import BASE, SPEC, CACHE, digest, frozen, manifest


class BatchTests(unittest.TestCase):
    """Test time boundaries, exclusions and classification-independent denominators."""

    def test_frozen(self) -> None:
        """The first prediction digest predates cohort reconciliation."""
        folder = BASE/"blind01"
        frozen.verify(folder)
        self.assertEqual(digest(folder/"lock.json"),
                         "c9be7dc2e49b3fc3a63b198b55213ed33ffc730fe0a478ef6c6ecfb51c6df9f6")
        self.assertEqual(manifest(),json.loads((folder/"inputs.json").read_text(encoding="utf-8")))

    def test_mixed(self) -> None:
        """Pending and pinhole alarms are neither hits nor reference alarms."""
        d = pd.DataFrame(dict(category=["target","target","pending","pinhole","reference","reference"],
                              scorable=[False,True,True,True,True,False],
                              alarm=[False,True,True,True,True,False],
                              first=[True,False,False,False,False,False],
                              event=["x","x","y","z",None,None],tire_no=[1,2,1,1,0,0],
                              machine="fixture",arm="test",factory_alarm=0,curing="",
                              alarm_time="",alarm_rel_t0_s=5,actual_sec=15))
        a = stats(d)
        self.assertEqual((a["first_hit"],a["tire_hit"],a["fa"],a["scored"],a["ref"]),(0,1,1,1,2))
        self.assertEqual(event_rows(d)[0]["hit_no"],2)
        self.assertFalse(event_rows(d)[0]["first"])

    def test_paired_cycles(self) -> None:
        """No scoring window can include the next tire. Never drop a truncated tire."""
        folder = BASE/"blind01"
        inv = index_table(folder)
        for m in SPEC:
            g = inv[inv.machine.eq(m)]
            expected = g[g.day>=8]
            for name in ("H0","A20","S4b","S4a"):
                df = pd.read_csv(folder/f"{m}_{name}.csv")
                np.testing.assert_array_equal(df.cycle_idx,expected.cycle_idx)
                np.testing.assert_array_equal(df.start_sec,expected.start_sec)
                valid = df.scorable
                self.assertTrue((df.loc[valid,"anchor_sec"]+30 <
                                 expected.next_sec.to_numpy()[valid]).all())
                self.assertFalse(df.scorable.iloc[-1])
                self.assertTrue(df.loc[df.alarm,"alarm_rel_t0_s"].between(0,30).all())

    def test_rebuild(self) -> None:
        """Recount alert, coverage and first-hit totals without the summary functions."""
        df = pd.read_csv(BASE/"results/cycles.csv",low_memory=False)
        totals = pd.read_csv(BASE/"results/summary.csv")
        self.assertFalse(df.duplicated(["machine","cycle_idx","arm"]).any())
        for x in totals.itertuples():
            g = df[(df.machine==x.machine)&(df.arm==x.arm)]
            target = g[g.category=="target"]
            ref = g[g.category=="reference"]
            self.assertEqual((len(g),len(target),len(ref)),(x.n,x.tires,x.ref))
            self.assertEqual(len(g),len(target)+len(ref)+x.pending)
            self.assertEqual((ref.scorable.sum(),ref.alarm.sum()),(x.scored,x.fa))
            self.assertEqual(target.groupby("event").alarm.any().sum(),x.event_hit)
            self.assertEqual(target.sort_values("start_sec").drop_duplicates("event").alarm.sum(),x.first_hit)
            self.assertEqual(target.alarm.sum(),x.tire_hit)

    def test_late_rise_observations(self) -> None:
        """Keep the two late CU107 signals as evidence without changing the gate."""
        folder = BASE/"blind01"
        t = np.load(CACHE/"CU107.npz")["temp"]
        h = pd.read_csv(folder/"CU107_H0.csv")
        g = pd.read_csv(folder/"CU107_S4b.csv")
        start = pd.Timestamp(SPEC["CU107"][0])+pd.to_timedelta(g.start_sec,unit="s")
        indices = g.index[start.between("2026-11-07 21:50","2026-11-07 22:12")]
        self.assertEqual(len(indices),2)
        for i,tau in zip(indices,[27,25]):
            k = int(g.at[i,"anchor_sec"])
            self.assertEqual(h.at[i,"anchor_sec"],k)
            self.assertEqual(h.at[i,"alarm_rel_t0_s"],tau)
            rise = t[k:k+31]-np.median(t[k-15:k-4])
            self.assertTrue(np.isfinite(rise).all())
            self.assertLessEqual(rise[:21].max(),0.5)
            self.assertEqual(np.flatnonzero(rise>=2.5)[0],tau)
            self.assertTrue(g.at[i,"raw_stat_alarm"])
            self.assertFalse(g.at[i,"alarm"])


if __name__=="__main__":
    unittest.main()
