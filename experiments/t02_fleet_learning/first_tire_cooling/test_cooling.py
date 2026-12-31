"""Regression checks for the time boundary, recipe isolation and alarm budget."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from .cooling import calibrate, combine, early_series, measure

CFG = json.loads(Path(__file__).with_name("r01.json").read_text(encoding="utf-8"))
SCREEN = CFG | json.loads(Path(__file__).with_name("r03.json").read_text(encoding="utf-8"))


class CoolingTest(unittest.TestCase):
    def test_landmark_and_time_boundary(self):
        p = np.r_[np.zeros(54), np.full(100, 16.)]
        t = np.r_[np.full(30, 90.), np.full(124, 70.)]
        self.assertEqual(measure(t, p, CFG, True), (20., 83, "valid"))
        self.assertEqual(measure(t, p, CFG, False), (20., 89, "valid"))
        t[84:] = 170
        p[84:] = 0
        self.assertEqual(measure(t, p, CFG, True), (20., 83, "valid"))
        self.assertEqual(measure(t[:83], p, CFG, True)[2], "incomplete")
        t[:3] = np.nan
        self.assertEqual(measure(t, p, CFG, True)[2], "valid")
        t[3] = np.nan
        self.assertEqual(measure(t, p, CFG, True)[2], "bad_temperature")

    def test_no_reselecting_crossing(self):
        p = np.zeros(140)
        p[40] = p[80] = 16
        p[39] = np.nan
        t = np.ones(140)
        self.assertEqual(measure(t, p, CFG, True)[2], "early_or_missing_crossing")
        p[0] = 17
        self.assertEqual(measure(t, p, CFG, True)[2], "early_or_missing_crossing")
        self.assertEqual(measure(t, np.zeros(140), CFG, True)[2], "no_crossing")

    def test_cold_start_recipe_return_and_prefix(self):
        split = pd.DataFrame({"start_s": np.arange(24)*180})
        raw = dict(barcode=np.repeat(np.arange(24)+1, 180),
                   pressure=np.tile(np.r_[np.zeros(60), np.full(120, 16.)], 24),
                   pt100=np.tile(np.r_[np.full(30, 90.), np.full(150, 65.)], 24),
                   recipe=np.repeat([1.]*20 + [2., 1., 1., 1.], 180))
        raw["pt100"][21*180+60:21*180+90] = 67.
        raw["barcode"][22*180+80] = -1
        a = early_series(split, raw, CFG, True)
        self.assertEqual(a.loc[20, "prior_n"], 0)
        self.assertEqual(a.loc[21, "prior_n"], 20)
        self.assertEqual(a.loc[21, "early_raw"], 4)
        self.assertEqual(a.loc[22, "reason"], "interrupted")
        self.assertEqual(a.loc[23, "prior_n"], 21)
        b = early_series(split.iloc[:22], {k:v[:21*180+90] for k,v in raw.items()}, CFG, True)
        pd.testing.assert_frame_equal(a.iloc[:22], b)

    def test_rank_boundary(self):
        v = np.arange(200.)
        self.assertIsNone(calibrate(v, v < 198, CFG)["threshold"])
        self.assertEqual(calibrate(v, v < 199, CFG)["threshold"], 198)

    def test_mad_uses_only_past_drops(self):
        drops = np.r_[np.tile([20., 21., 22., 23.], 5), 14.]
        split = pd.DataFrame(dict(start_s=np.arange(len(drops))*120))
        raw = dict(barcode=np.repeat(np.arange(len(drops))+1, 120),
                   recipe=np.ones(len(drops)*120),
                   pressure=np.tile(np.r_[np.zeros(60), np.full(60, 16.)], len(drops)),
                   pt100=np.concatenate([np.r_[np.full(30, 90.), np.full(90, 90.-d)]
                                         for d in drops]))
        a = early_series(split, raw, SCREEN, True)
        self.assertAlmostEqual(a.loc[20, "early_raw"], 7.5*0.6745)

    def test_joint_margin_with_strict_tie_and_late_gate(self):
        ids = np.arange(222)
        split = pd.DataFrame(dict(cycle_idx=ids, start_s=ids*600, anchor_s=ids*600+500,
                                  role=["fit"]*20+["cal"]*199+["eval"]*3))
        cp = pd.DataFrame(dict(cycle_idx=ids, eligible=True, physical=True, tau=10,
                               score=np.r_[np.arange(20), np.full(199, 10.), 10., 11., 30.]))
        cp.loc[221, "physical"] = False
        early = pd.DataFrame(dict(early_raw=np.r_[np.zeros(219), 3.5, 4.1, np.nan], offset_s=89))
        result, info = combine(split, cp, early, SCREEN)
        self.assertEqual(info["threshold"], 0.)
        self.assertEqual(result.alarm.tolist(), [False, True, False])
        early.loc[218, "early_raw"] = 4.1
        result, info = combine(split, cp, early, SCREEN)
        self.assertAlmostEqual(info["threshold"], 0.6)
        self.assertFalse(result.alarm.any())

    def test_physical_calibration_keeps_denominator_and_ignores_impossible_peak(self):
        split = pd.DataFrame(dict(cycle_idx=np.arange(220), start_s=np.arange(220)*600,
                                  anchor_s=np.arange(220)*600+500,
                                  role=["fit"]*20+["cal"]*199+["eval"]))
        cp = pd.DataFrame(dict(cycle_idx=split.cycle_idx, eligible=True, physical=True,
                               score=np.r_[np.arange(20), 100, np.ones(198)*10, 12], tau=10))
        cp.loc[20, "physical"] = False
        a, before = combine(split, cp, None, CFG)
        b, after = combine(split, cp, None, CFG, match_physical=True)
        self.assertEqual((before["n"], after["n"], after["empty"]), (199, 199, 1))
        self.assertEqual(before["late_fit"], after["late_fit"])
        self.assertFalse(a.alarm.iloc[0])
        self.assertTrue(b.alarm.iloc[0])
        cp.loc[20, "physical"] = True
        _, same = combine(split, cp, None, CFG, match_physical=True)
        self.assertEqual(before["threshold"], same["threshold"])

    def test_one_alarm_gate_and_tie(self):
        n = 222
        split = pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=np.arange(n)*600,
                                  anchor_s=np.arange(n)*600+500,
                                  role=["fit"]*20+["cal"]*199+["eval"]*3))
        v = np.r_[np.arange(20), np.ones(199)*15, 20, 20, 15]
        cp = pd.DataFrame(dict(cycle_idx=split.cycle_idx, eligible=True, physical=True,
                               score=v, tau=10))
        cp.loc[220, "physical"] = False
        early = pd.DataFrame(dict(early_raw=np.r_[v[:-3], 20, 0, 15], offset_s=89))
        result, info = combine(split, cp, early, CFG)
        self.assertEqual(info["n"], 199)
        self.assertEqual(result.alarm.tolist(), [True, False, False])
        self.assertEqual(result.alarm_s.iloc[0], 219*600+89)
        self.assertEqual(result.branch.iloc[0], "early")
