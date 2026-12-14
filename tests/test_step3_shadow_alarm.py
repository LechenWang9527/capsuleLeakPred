"""Regression checks for calibrated rules, multivariate scores and online timing."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.evaluation.step3_benchmark import (  # noqa: E402
    TAG_PRESSURE, TAG_TEMP, TAG_VALVE, calibrate, compare, first_hits, fit_online,
    invariance, load_curves, phase_labels, read_features, replay, sample_curves,
    strata, stress,
)
from capsule_leak_pred.models.track_a import (  # noqa: E402
    HYBRID, MULTI, THERMAL, fit_rules, predictors, rule_scores,
)
from capsule_leak_pred.models.track_b import distances, fit_boundary  # noqa: E402


class ShadowAlarmTests(unittest.TestCase):
    """Exercise the actual time split and isolated synthetic raw prefixes."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the frozen CU412 features and generation once."""
        cls.cfg = yaml.safe_load((ROOT / "configs/evaluation_step3.yaml").read_text(encoding="utf-8"))
        cls.frame = read_features(cls.cfg, ROOT)
        cls.masks = strata(cls.frame, cls.cfg)
        cls.curves = load_curves(cls.frame, cls.cfg, ROOT)
        cls.models = calibrate(cls.frame, cls.curves, cls.cfg)

    def test_calibration_rejects_positive_and_future_rows(self) -> None:
        """Reject contaminated fit calls even when the whole driver is bypassed."""
        bad = self.frame.iloc[:2].copy()
        bad.loc[bad.index[0], "target_leak"] = 1
        for sample in (bad, self.frame.tail(2)):
            for fit in (fit_rules, fit_boundary):
                with self.assertRaises(ValueError):
                    fit(sample, 5, self.cfg)
            with self.assertRaises(ValueError):
                fit_online(sample, self.curves[:2], self.cfg)
        with self.assertRaises(ValueError):
            calibrate(bad, self.curves[:2], self.cfg)

    def test_overwrite_all_december(self) -> None:
        """Every fitted numeric quantity must be identical."""
        self.assertEqual(invariance(self.frame, self.curves, self.cfg, self.models), 0.0)

    def test_strata_and_audit_coverage(self) -> None:
        """No truncated audits or omitted strata."""
        self.assertEqual([int(m.sum()) for m in self.masks.values()], [2836, 260, 404, 275, 3225])
        self.assertEqual(self.cfg["windows"], [5, 10, 20])
        for k in self.cfg["windows"]:
            audits = []
            rows, stats = compare(self.frame, self.masks, k, self.models[k], self.cfg, audits)
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum(map(len, audits)), sum(
                row["fp"] for row in rows if row["stratum"] in list(self.masks)[:3]))
            self.assertEqual(stats["counterexamples"], {"3": 0, "1955": 0})
            self.assertLessEqual(stats["mechanical_cal_fp"], 14)
            self.assertEqual(stats["cold"], 275)

    def test_hybrid_decisions(self) -> None:
        """Validate both hard FP budgets and the unique leak for every window."""
        leak = self.frame.target_leak.eq(1)
        self.assertEqual(leak.sum(), 1)
        for k in self.cfg["windows"]:
            x, cold = predictors(self.frame, k, self.cfg)
            score = rule_scores(x, cold, self.models[k]["rules"])[HYBRID]
            self.assertEqual(np.isfinite(score).sum(), 3501)
            self.assertGreater(score[leak].item(), 1)
            for group, limit in [("Cal-Nov", 14), ("Eval-Dec-Post04", 2)]:
                self.assertLessEqual((score[self.masks[group]] > 1).sum(), limit)

    def test_absolute_fallback(self) -> None:
        """Missing history selects the absolute thermal model on both tracks."""
        sample = self.frame.iloc[[0, 3]].copy()
        sample[f"{THERMAL[0]}__delta_k5"] = np.nan
        x, cold = predictors(sample, 5, self.cfg)
        self.assertTrue(cold.all())
        np.testing.assert_equal(x[:, :2], sample[THERMAL].to_numpy())
        model = self.models[5]
        self.assertTrue(np.isfinite(distances(x, cold, model["boundary"])).all())
        x[:, :2] = model["rules"]["absolute"] + 1
        self.assertTrue((rule_scores(x, cold, model["rules"])[MULTI] > 1).all())

    def test_positive_definiteness(self) -> None:
        """Check both covariance and precision, not just invertibility."""
        for k in self.cfg["windows"]:
            for model in self.models[k]["boundary"]:
                for key in ("covariance", "precision"):
                    matrix = model[key]
                    np.testing.assert_allclose(matrix, matrix.T)
                    self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0)
                np.testing.assert_allclose(model["covariance"] @ model["precision"],
                                           np.eye(len(matrix)), atol=1e-12)

    def test_raw_truncation_equivalence(self) -> None:
        """Truncate irregular raw channels strictly before first detection plus 1 s."""
        o = self.cfg["online"]
        t = np.arange(o["horizon_s"] + 1)
        bounds = self.models["online"]
        channels = {}
        for tag, values in [(TAG_TEMP, bounds["heat"] + np.where(t >= 165, 1, -1)),
                            (TAG_PRESSURE, np.full(len(t), 17.0)),
                            (TAG_VALVE, np.zeros(len(t)))]:
            channels[tag] = pd.DataFrame({"t_sec": t - 0.25, "val": values})

        def detect(data: dict, horizon: int) -> tuple[int, str]:
            """Return first heat alarm and causal phase label."""
            curve = sample_curves(np.array([0.0]), data, horizon)
            hit = first_hits(curve, bounds, o)[0, 0]
            return int(hit), str(phase_labels(curve[0, 1], o)[hit])

        result = detect(channels, int(t[-1]))
        self.assertEqual(result, (165 + o["persistence_s"] - 1, "P2B"))
        cutoff = result[0] + 1
        truncated = {tag: d[d.t_sec < cutoff] for tag, d in channels.items()}
        self.assertEqual(detect(truncated, cutoff - 1), result)
        self.assertEqual(detect(truncated, cutoff - 2)[0], -1)

    def test_real_prefix(self) -> None:
        """Compare actual first-hit results after removing all future samples."""
        online = self.models["online"]
        audits = []
        trace, stats = replay(self.frame, self.curves, online, self.cfg, audits)
        second = stats["t_detect_rel_sec"]
        self.assertEqual(stats["normal_n"], 3500)
        self.assertEqual(stats["excluded"], 0)
        self.assertGreater(stats["lead_s"], 0)
        self.assertEqual(len(audits[0]), stats["fp"])
        self.assertLessEqual(stats["fa_per_1000"], 5)
        self.assertTrue(trace.cumulative_fp.is_monotonic_increasing)
        prefix = self.curves[self.frame.target_leak.eq(1), :, :second + 1]
        self.assertEqual(first_hits(prefix, online, self.cfg["online"])[0, 0], second)

    def test_fault_injections(self) -> None:
        """Check paired sample sizes, channel separation and unchanged inputs."""
        original = self.curves.copy()
        results = stress(self.frame, self.masks["Eval-Dec-Post04"], self.curves,
                         self.models, self.cfg)
        self.assertEqual(len(results), 42)
        self.assertGreaterEqual(results.n.min(), 200)
        self.assertEqual(results.loc[results["mode"] == "pressure", "temp_and"].max(), 0)
        rupture = results[results.level == -2]
        self.assertEqual(len(rupture), 3)
        self.assertTrue((rupture[["press_valve_or", "hybrid", "online"]] >= 0.95).all().all())
        np.testing.assert_equal(original, self.curves)
