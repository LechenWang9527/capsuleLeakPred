"""Unit tests for B02 frozen H0 replay entry (isolation, slicing, boundary exclusion, causality)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import zipfile

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run as b02_run  # noqa: E402


class TestB02ReplayEntry(unittest.TestCase):
    def setUp(self) -> None:
        self.cfgs, _ = b02_run.load_snapshot_configs(EXP_DIR / "snapshot")
        self.core_cfg = self.cfgs["joint_core.yaml"]
        self.transfer_cfg = self.cfgs["transfer_v4.yaml"]
        self.v5_cfg = self.cfgs["h_timely_v5.yaml"]

    def _make_synthetic_stream(self, n_days: int = 8, cycles_per_day: int = 80, seed: int = 7) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        total_s = n_days * 86400
        barcode = np.full(total_s, np.nan, dtype=np.float64)
        pressure = np.full(total_s, 0.2, dtype=np.float32)
        temp = np.full(total_s, 55.0, dtype=np.float32)
        valve = np.full(total_s, 0.0, dtype=np.float32)

        step = 86400 // cycles_per_day
        bc_val = 8540000001
        for d in range(n_days):
            for c in range(cycles_per_day):
                s = d * 86400 + c * step + 10
                if s + 750 >= total_s:
                    continue
                barcode[s : s + 700] = float(bc_val)
                bc_val += 1
                # Pressure: ramp up, plateau 16 bar, mid hold 12 bar, exhaust at s + 600
                pressure[s + 20 : s + 380] = 16.0
                pressure[s + 380 : s + 600] = 12.0
                pressure[s + 600 : s + 660] = 0.2
                valve[s + 20 : s + 600] = 15.0
                # Normal temp with small cycle noise + post-unload warm-up after +35s
                base_t = 55.0 + float(rng.normal(0.0, 0.4))
                temp[s : s + 635] = base_t + rng.normal(0.0, 0.05, size=635).astype(np.float32)
                temp[s + 635 : s + 670] = base_t + 8.0
                # Inject one obvious leak in last day cycle 5
                if d == n_days - 1 and c == 5:
                    temp[s + 605 : s + 625] = base_t + 25.0
        return {"barcode": barcode, "pressure": pressure, "temp": temp, "valve": valve}

    def test_zip_slice_reader_and_non_good_handling(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "test.zip"
            s1 = (
                "Hefei HH1\n"
                "Workcenter,Tag,TimeStamp,QualityState,Value,Aggregate\n"
                "CU914,CU914_CU_INF_Barcode_Actual,11/15/2026 00:00:00:001,Good,8540000001,None\n"
                "CU914,CU914_CU_INF_Barcode_Actual,11/15/2026 00:00:01:001,Bad,,None\n"
                "CU914,CU914_CU_INF_TemperatureLeakyBladder_Actual,11/15/2026 00:00:00:001,Good,55.2,None\n"
                "CU914,CU914_CU_INF_TemperatureLeakyBladder_Actual,11/15/2026 00:00:01:001,Bad - No Data,55.2,None\n"
                "CU914,CU914_CU_CU_PressureInBladder_Actual,11/15/2026 00:00:00:001,Good,12.0,None\n"
                "CU914,CU914_CU_CU_PressureInBladder_Actual,11/15/2026 00:00:01:001,Good,11.9,None\n"
                "CU914,CU914_CU_CU_PercentageControlValveOpenPressureInBladder_Actual,11/15/2026 00:00:00:001,Good,10.0,None\n"
                "CU914,CU914_CU_CU_PercentageControlValveOpenPressureInBladder_Actual,11/15/2026 00:00:01:001,Good,9.5,None\n"
                "CU914,CU914_CU_INF_IDRecipe_Actual,11/15/2026 00:00:00:001,Good,138574,None\n"
                "CU914,CU914_CU_INF_IDRecipe_Actual,11/15/2026 00:00:01:001,Bad,,None\n"
                "CU914,CU914_CU_FAW_FaultBladderLeakage_Actual,11/15/2026 00:00:00:001,Good,0,None\n"
                "CU914,CU914_CU_FAW_FaultBladderLeakage_Actual,11/15/2026 00:00:01:001,Good,1,None\n"
            )
            s2 = (
                "Hefei HH1\n"
                "Workcenter,Tag,TimeStamp,QualityState,Value,Aggregate\n"
                "CU914,CU914_CU_INF_Barcode_Actual,11/15/2026 00:00:02:001,Good,8540000001,None\n"
                "CU914,CU914_CU_INF_Barcode_Actual,11/15/2026 00:00:03:001,Bad,,None\n"
                "CU914,CU914_CU_INF_TemperatureLeakyBladder_Actual,11/15/2026 00:00:02:001,Good,55.2,None\n"
                "CU914,CU914_CU_INF_TemperatureLeakyBladder_Actual,11/15/2026 00:00:03:001,Bad - No Data,55.2,None\n"
                "CU914,CU914_CU_CU_PressureInBladder_Actual,11/15/2026 00:00:02:001,Good,12.0,None\n"
                "CU914,CU914_CU_CU_PressureInBladder_Actual,11/15/2026 00:00:03:001,Good,11.9,None\n"
                "CU914,CU914_CU_CU_PercentageControlValveOpenPressureInBladder_Actual,11/15/2026 00:00:02:001,Good,10.0,None\n"
                "CU914,CU914_CU_CU_PercentageControlValveOpenPressureInBladder_Actual,11/15/2026 00:00:03:001,Good,9.5,None\n"
                "CU914,CU914_CU_INF_IDRecipe_Actual,11/15/2026 00:00:02:001,Good,138574,None\n"
                "CU914,CU914_CU_INF_IDRecipe_Actual,11/15/2026 00:00:03:001,Bad,,None\n"
                "CU914,CU914_CU_FAW_FaultBladderLeakage_Actual,11/15/2026 00:00:02:001,Good,0,None\n"
                "CU914,CU914_CU_FAW_FaultBladderLeakage_Actual,11/15/2026 00:00:03:001,Good,1,None\n"
            )
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("03_Curves/CU914/s1.csv", s1)
                zf.writestr("03_Curves/CU914/s2.csv", s2)
            h0, diag, audit = b02_run.read_machine_channels_from_zip(
                zp, "CU914", ["03_Curves/CU914/s1.csv", "03_Curves/CU914/s2.csv"], expected_seconds=4
            )
            self.assertEqual(len(audit), 2)
            self.assertTrue(all(x["strict_1s_monotonic"] for x in audit))
            self.assertEqual(len(h0["temp"]), 4)
            self.assertAlmostEqual(float(h0["temp"][0]), 55.2, places=4)
            self.assertTrue(np.isnan(h0["temp"][1]))
            self.assertTrue(np.isnan(h0["barcode"][1]))
            self.assertEqual(diag["recipe"][0], "138574")
            self.assertEqual(diag["recipe"][1], "")
            self.assertEqual(list(diag["faw"]), [0, 1, 0, 1])

            # Duplicate / overlapping slice timestamp must fail fast
            zp_bad = Path(td) / "bad.zip"
            with zipfile.ZipFile(zp_bad, "w") as zf:
                zf.writestr("03_Curves/CU914/s1.csv", s1)
                zf.writestr("03_Curves/CU914/s2.csv", s1)
            with self.assertRaises(ValueError):
                b02_run.read_machine_channels_from_zip(
                    zp_bad, "CU914", ["03_Curves/CU914/s1.csv", "03_Curves/CU914/s2.csv"], expected_seconds=4
                )

    def test_rejects_probe_only_slice(self) -> None:
        with self.assertRaises(ValueError):
            b02_run.read_machine_channels_from_zip(
                Path("dummy.zip"), "CU914", ["03_Curves/CU914/CU914_probe_only.csv"], expected_seconds=10
            )

    def test_synthetic_h0_replay_causality_and_leak_detection(self) -> None:
        # 8 days * 80 cycles/day: days 0-2 fit (240), days 3-5 cal (240 >= 199), days 6-7 eval (160)
        h0_ch = self._make_synthetic_stream(n_days=8, cycles_per_day=80, seed=11)
        tel, _, _ = b02_run.build_telemetry_from_h0_channels(
            "SYN01", h0_ch, self.core_cfg, epoch_iso="2026-11-15T00:00:00"
        )
        pred_full, _, sum_full = b02_run.run_frozen_h0_on_telemetry(
            machine="SYN01", fold_id=1, tel=tel, fit_end_day=3, cal_end_day=6,
            epoch_iso="2026-11-15T00:00:00",
            core_cfg=self.core_cfg, transfer_cfg=self.transfer_cfg, v5_cfg=self.v5_cfg,
        )
        self.assertTrue(sum_full["segment_counts"]["segment_sum_matches_total"])
        self.assertGreaterEqual(sum_full["h0_eval"]["alarm_n"], 1)
        # Verify the injected leak on day 7 cycle 5 alarmed
        day7 = pred_full.loc[pred_full["day"] == 7].reset_index(drop=True)
        self.assertTrue(bool(day7.loc[5, "alarm"]), "Injected synthetic leak did not alarm!")

        # Future truncation causality test: truncate stream at end of day 6 -> day 6 predictions must match identically!
        h0_trunc = {k: v[: 7 * 86400] for k, v in h0_ch.items()}
        tel_tr, _, _ = b02_run.build_telemetry_from_h0_channels(
            "SYN01", h0_trunc, self.core_cfg, epoch_iso="2026-11-15T00:00:00"
        )
        pred_tr, _, _ = b02_run.run_frozen_h0_on_telemetry(
            machine="SYN01", fold_id=1, tel=tel_tr, fit_end_day=3, cal_end_day=6,
            epoch_iso="2026-11-15T00:00:00",
            core_cfg=self.core_cfg, transfer_cfg=self.transfer_cfg, v5_cfg=self.v5_cfg,
        )
        # Compare all non-last day 6 cycles strictly
        d6_full = pred_full.loc[pred_full["day"] == 6].iloc[:-1].reset_index(drop=True)
        d6_tr = pred_tr.loc[pred_tr["day"] == 6].iloc[:-1].reset_index(drop=True)
        self.assertEqual(len(d6_full), len(d6_tr))
        np.testing.assert_array_equal(d6_full["alarm"].to_numpy(), d6_tr["alarm"].to_numpy())
        np.testing.assert_allclose(d6_full["max_score"].to_numpy(), d6_tr["max_score"].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(d6_full["threshold"].to_numpy(), d6_tr["threshold"].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
