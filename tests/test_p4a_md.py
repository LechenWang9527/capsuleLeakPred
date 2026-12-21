"""Unit, invariant, and subset regression tests for P4A-only shrinkage Mahalanobis detection."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.data.raw_io import (  # noqa: E402
    TAG_PRESSURE,
    TAG_PRESSURE_SETPOINT,
    TAG_TEMP,
    TAG_VALVE,
    _publish_channel_cache,
)
from capsule_leak_pred.evaluation.dual_p4 import (  # noqa: E402
    _slice_channels_strictly_before,
    load_machine_dataset,
)
from capsule_leak_pred.evaluation.p4a_md import (  # noqa: E402
    _extract_machine_p4a_records,
    run_p4a_md_experiment,
)
from capsule_leak_pred.models.dual_p4 import (  # noqa: E402
    FreshSample,
    NominalTimingParams,
    _extract_channel_arrays,
    extract_causal_cycle_trace,
    fit_nominal_timing,
)
from capsule_leak_pred.models.p4a_md import (  # noqa: E402
    P4ACycleRecord,
    P4ATrajectoryReference,
    extract_p4a_cycle_record,
    extract_p4a_feature_row,
    fit_and_calibrate_p4a_detector,
    fit_p4a_trajectory_reference,
    fit_shrinkage_md,
    inject_generic_warming_ramp,
    run_fit_only_feature_selection,
    score_p4a_detector,
    solve_positive_cone_md,
)


def _base_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs/p4a_md.yaml").read_text(encoding="utf-8"))


def _make_cycle_channels(
    t0: float,
    *,
    cure_dur: float = 400.0,
    bump_offset_s: float = 33.0,
    vac_dur_s: float = 36.0,
    next_shape_offset_s: float | None = 76.0,
    temp_step: float = 10.0,
    temp_base: float = 59.0,
    p4b_rise_c: float = 25.0,
    proxy_is_setpoint: bool = False,
    early_heat_c: float = 0.0,
    p4a_ramp_c: float = 0.0,
    b_p4b_spike_c: float = 0.0,
    omit_bump: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct one realistic synthetic curing + tail cycle with optional P4A ramp or B/P4B spike."""
    noise = rng if rng is not None else np.random.default_rng(0)
    t_dep = t0 + cure_dur
    t_end_window = t_dep + (
        next_shape_offset_s + 15.0 if next_shape_offset_s is not None else bump_offset_s + vac_dur_s + 20.0
    )

    rel_ts = np.arange(-15.0, (t_end_window - t0) + 0.1, temp_step, dtype=np.float64)
    vals = np.empty_like(rel_ts)
    for i, r in enumerate(rel_ts):
        if r < 0.0:
            v = temp_base + 28.0
        elif r < cure_dur:
            v = temp_base + 28.0 * math.exp(-r / 45.0)
            if early_heat_c != 0.0 and r >= 80.0:
                v += early_heat_c
        else:
            tau = r - cure_dur
            if tau < bump_offset_s:
                frac = min(1.0, max(0.0, tau / max(1.0, bump_offset_s)))
                v = temp_base + early_heat_c + 0.5 * frac + p4a_ramp_c * frac
            elif tau < bump_offset_s + 6.0:
                v = temp_base + early_heat_c + 1.5 + p4a_ramp_c + b_p4b_spike_c
            else:
                frac = min(1.0, max(0.0, (tau - (bump_offset_s + 6.0)) / vac_dur_s))
                v = temp_base + early_heat_c + p4b_rise_c * frac + 0.5 * p4a_ramp_c + b_p4b_spike_c
        vals[i] = v + float(noise.normal(0.0, 0.20))

    v_rel = np.arange(-50.0, (t_end_window - t0) + 0.1, 1.0, dtype=np.float64)
    v_vals = np.zeros_like(v_rel)
    for i, r in enumerate(v_rel):
        if -40.0 <= r < -32.0:
            v_vals[i] = 75.0
        elif 0.0 <= r < 20.0:
            v_vals[i] = 85.0
        elif 20.0 <= r < cure_dur:
            v_vals[i] = 12.0 + float(noise.normal(0.0, 0.2))
        elif (not omit_bump) and (bump_offset_s <= (r - cure_dur) < bump_offset_s + 3.0):
            v_vals[i] = 15.0
        elif next_shape_offset_s is not None and (r - cure_dur) >= next_shape_offset_s:
            v_vals[i] = 72.0
        else:
            v_vals[i] = 0.0

    p_rel = np.arange(-50.0, (t_end_window - t0) + 0.1, 1.0, dtype=np.float64)
    p_vals = np.zeros_like(p_rel)
    high_end = 0.45 * cure_dur
    ramp_end = 0.78 * cure_dur
    for i, r in enumerate(p_rel):
        if r < 0.0:
            p_vals[i] = 0.2
        elif r < 15.0:
            p_vals[i] = 2.0 + (14.5 * r / 15.0)
        elif r < high_end:
            p_vals[i] = 16.5
        elif r < ramp_end:
            frac = (r - high_end) / max(1.0, ramp_end - high_end)
            p_vals[i] = 16.5 - 4.4 * frac
        elif r < cure_dur:
            p_vals[i] = 12.1
        else:
            tau = r - cure_dur
            if proxy_is_setpoint:
                p_vals[i] = 0.0
            else:
                if tau < 20.0:
                    p_vals[i] = max(0.0, 12.1 * (1.0 - tau / 20.0))
                elif (not omit_bump) and (bump_offset_s <= tau < bump_offset_s + 4.0):
                    p_vals[i] = 0.15
                else:
                    p_vals[i] = 0.0

    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    return {
        TAG_TEMP: (t0 + rel_ts, vals),
        TAG_VALVE: (t0 + v_rel, v_vals),
        proxy_tag: (t0 + p_rel, p_vals),
    }


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    ts = np.concatenate([p[0] for p in parts])
    vs = np.concatenate([p[1] for p in parts])
    df = pd.DataFrame({"t_sec": ts.astype("float64"), "val": vs.astype("float64")})
    return df.sort_values("t_sec", kind="mergesort").drop_duplicates("t_sec", keep="last").reset_index(drop=True)


def _build_synthetic_series(
    *,
    start_dt: datetime,
    n_cycles: int,
    anomalies: dict[int, dict[str, float]],
    normal_perturbations: dict[int, dict[str, float]] | None = None,
    proxy_is_setpoint: bool,
    cure_dur: float = 400.0,
    seed: int = 7,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build a chronological synthetic dataset of curing + P4A cycles."""
    rng = np.random.default_rng(seed)
    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    norm_pert = normal_perturbations or {}

    t_parts: list[tuple[np.ndarray, np.ndarray]] = []
    v_parts: list[tuple[np.ndarray, np.ndarray]] = []
    p_parts: list[tuple[np.ndarray, np.ndarray]] = []
    rows: list[dict] = []

    cur_dt = start_dt
    for idx in range(n_cycles):
        t0 = cur_dt.timestamp()
        anom = anomalies.get(idx, {})
        npert = norm_pert.get(idx, {})
        is_pos = bool(anom)
        params = anom if is_pos else npert
        ch = _make_cycle_channels(
            t0,
            cure_dur=cure_dur,
            next_shape_offset_s=76.0 if not is_pos else None,
            temp_base=(59.0 if proxy_is_setpoint else 54.0) + float(rng.normal(0.0, 0.8)),
            proxy_is_setpoint=proxy_is_setpoint,
            early_heat_c=float(params.get("early_heat_c", 0.0)),
            p4a_ramp_c=float(params.get("p4a_ramp_c", 0.0)),
            omit_bump=bool(params.get("omit_bump", False)),
            rng=rng,
        )
        trim_t = t0 + cure_dur + 82.0
        for parts, tag in ((t_parts, TAG_TEMP), (v_parts, TAG_VALVE), (p_parts, proxy_tag)):
            tt, vv = ch[tag]
            m = tt <= trim_t
            parts.append((tt[m], vv[m]))

        t_cure_end = t0 + cure_dur + (0.0 if proxy_is_setpoint else 16.0)
        rows.append(
            {
                "meta_workcenter": "CU308" if proxy_is_setpoint else "CU412",
                "meta_barcode": f"990000{idx:05d}",
                "meta_cycle_idx": idx,
                "meta_t_cure_start": t0,
                "meta_t_cure_end": t_cure_end,
                "meta_cycle_duration_sec": t_cure_end - t0,
                "meta_start_dt": cur_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "meta_prev_gap_sec": None if idx == 0 else 115.0,
                "meta_next_gap_sec": 115.0 if not is_pos else 1800.0,
                "meta_is_post_downtime": idx == 0,
                "meta_is_post_recording_break": False,
                "meta_has_next_tire": not is_pos,
                "meta_has_unload_bump": not bool(params.get("omit_bump", False)),
                "meta_vacuum_capped_by_stop": is_pos,
                "meta_cycles_in_run": idx,
                "meta_qc_class": "X/" if is_pos else "UNMATCHED_NORMAL",
                "target_leak": np.int8(1 if is_pos else 0),
            }
        )
        step_sec = int(cure_dur + (1800 if is_pos else 115))
        cur_dt = cur_dt + timedelta(seconds=step_sec)

    channels = {
        TAG_TEMP: _merge_parts(t_parts),
        TAG_VALVE: _merge_parts(v_parts),
        proxy_tag: _merge_parts(p_parts),
    }
    return pd.DataFrame(rows), channels


class P4AMahalanobisTests(unittest.TestCase):
    """Verify P4A cutoff isolation, real-time slopes, one-sided MD, missingness, and end-to-end runs."""

    def test_p4a_strictly_excludes_b_and_p4b_and_handles_missing_bump(self) -> None:
        """A huge +80 C spike in B/P4B must never enter P4A; missing bump marks P4A unconfirmed."""
        cfg = _base_cfg()
        timing = NominalTimingParams(16.5, 12.1, 1.98, 75.0, 260, 400.0)

        ch_clean = _make_cycle_channels(
            1000.0, proxy_is_setpoint=True, b_p4b_spike_c=0.0, rng=np.random.default_rng(1)
        )
        ch_spike = _make_cycle_channels(
            1000.0, proxy_is_setpoint=True, b_p4b_spike_c=80.0, rng=np.random.default_rng(1)
        )
        tr_clean = extract_causal_cycle_trace(
            1, 1000.0, ch_clean[TAG_TEMP][0], ch_clean[TAG_TEMP][1],
            ch_clean[TAG_VALVE][0], ch_clean[TAG_VALVE][1],
            ch_clean[TAG_PRESSURE_SETPOINT][0], ch_clean[TAG_PRESSURE_SETPOINT][1],
            timing, cfg,
        )
        tr_spike = extract_causal_cycle_trace(
            2, 1000.0, ch_spike[TAG_TEMP][0], ch_spike[TAG_TEMP][1],
            ch_spike[TAG_VALVE][0], ch_spike[TAG_VALVE][1],
            ch_spike[TAG_PRESSURE_SETPOINT][0], ch_spike[TAG_PRESSURE_SETPOINT][1],
            timing, cfg,
        )
        rec_clean = extract_p4a_cycle_record(tr_clean, ch_clean[TAG_TEMP][0], ch_clean[TAG_TEMP][1], cfg)
        rec_spike = extract_p4a_cycle_record(tr_spike, ch_spike[TAG_TEMP][0], ch_spike[TAG_TEMP][1], cfg)

        self.assertTrue(rec_clean.p4a_confirmed)
        self.assertTrue(rec_spike.p4a_confirmed)
        self.assertEqual(rec_spike.b_p4b_intrusion_count, 0)
        self.assertEqual(len(rec_clean.p4a_samples), len(rec_spike.p4a_samples))
        for a, b in zip(rec_clean.p4a_samples, rec_spike.p4a_samples, strict=True):
            self.assertLess(b.rel_s, float(rec_spike.t_bump_tau))
            self.assertAlmostEqual(a.val, b.val, places=10)

        # Missing unload bump -> P4A end unconfirmed so B/P4B can never bleed in.
        ch_nobump = _make_cycle_channels(
            1000.0, proxy_is_setpoint=True, omit_bump=True, rng=np.random.default_rng(1)
        )
        tr_nb = extract_causal_cycle_trace(
            3, 1000.0, ch_nobump[TAG_TEMP][0], ch_nobump[TAG_TEMP][1],
            ch_nobump[TAG_VALVE][0], ch_nobump[TAG_VALVE][1],
            ch_nobump[TAG_PRESSURE_SETPOINT][0], ch_nobump[TAG_PRESSURE_SETPOINT][1],
            timing, cfg,
        )
        rec_nb = extract_p4a_cycle_record(tr_nb, ch_nobump[TAG_TEMP][0], ch_nobump[TAG_TEMP][1], cfg)
        self.assertFalse(rec_nb.p4a_confirmed)
        self.assertEqual(rec_nb.unscorable_base_reason, "p4a_bump_not_detected")
        self.assertEqual(len(rec_nb.p4a_samples), 0)

    def test_real_timestamp_slopes_duplicates_constants_and_single_sample_honesty(self) -> None:
        """Slopes use real dt only, deduplicate timestamps, reject constant features, and keep m=1 slopes NaN."""
        cfg = _base_cfg()
        cands = list(cfg["p4a_features"]["candidates"])
        tref = P4ATrajectoryReference(
            max_tau_s=40,
            min_supported_tau=0,
            max_supported_tau=35,
            delta_median_curve=np.zeros(41, dtype=np.float64),
            temp_median_curve=np.full(41, 60.0, dtype=np.float64),
            bin_counts=np.full(41, 50, dtype=np.int64),
        )
        # Irregular timestamps with a duplicate at tau=24s; exact slope = (64 - 60) / (24 - 4) = 0.20 C/s
        rec_dup = P4ACycleRecord(
            cycle_idx=1,
            t_cure_start=100.0,
            depress_detected=True,
            t_depress_start=500.0,
            depress_rel_s=400.0,
            t_bump_tau=34,
            p4a_confirmed=True,
            p4a_duration_s=34.0,
            t_p4a_confirm=534.0,
            confirm_rel_cure_s=434.0,
            confirm_rel_dep_s=34.0,
            t_pre_temp_c=60.0,
            t_pre_age_s=5.0,
            pre30_fresh_n=2,
            t_pre_used_fallback=False,
            p4a_samples=(
                FreshSample(1, 504.0, 4.0, 60.0),
                FreshSample(2, 524.0, 24.0, 63.0),
                FreshSample(3, 524.0, 24.0, 64.0),  # duplicate timestamp
            ),
            p4a_max_gap_s=20.0,
            b_p4b_intrusion_count=0,
            unscorable_base_reason="",
        )
        row = extract_p4a_feature_row(rec_dup, tref, cands, cfg)
        rmap = dict(zip(cands, row, strict=True))
        self.assertAlmostEqual(rmap["max_rise_c"], 4.0, places=9)
        self.assertAlmostEqual(rmap["robust_slope_c_per_s"], 0.20, places=9)
        self.assertAlmostEqual(rmap["max_adj_rise_rate_c_per_s"], 0.20, places=9)
        self.assertAlmostEqual(rmap["pos_excess_area_cs"], 40.0, places=9)  # 0.5 * (0 + 4) * 20
        # Above 0.5 C margin starts at t = 4 + 20 * (0.5 / 4.0) = 6.5 -> dur = 17.5 s
        self.assertAlmostEqual(rmap["pos_excess_dur_s"], 17.5, places=9)

        # Constant temperature inside P4A -> exact 0.0 slope and area
        rec_const = P4ACycleRecord(
            **{
                **rec_dup.__dict__,
                "p4a_samples": (
                    FreshSample(1, 505.0, 5.0, 60.0),
                    FreshSample(2, 515.0, 15.0, 60.0),
                    FreshSample(3, 525.0, 25.0, 60.0),
                ),
            }
        )
        rc = dict(zip(cands, extract_p4a_feature_row(rec_const, tref, cands, cfg), strict=True))
        self.assertEqual(rc["robust_slope_c_per_s"], 0.0)
        self.assertEqual(rc["pos_excess_area_cs"], 0.0)
        self.assertEqual(rc["pos_excess_dur_s"], 0.0)

        # Constant column in fit_shrinkage_md must raise ValueError
        x_const = np.column_stack([np.linspace(0.0, 1.0, 20), np.ones(20)])
        with self.assertRaises(ValueError):
            fit_shrinkage_md(x_const, ["max_rise_c", "robust_slope_c_per_s"], cfg)

        # Single fresh P4A sample (m=1): m>=1 features finite; m>=2 temporal features strictly NaN
        rec_one = P4ACycleRecord(
            **{
                **rec_dup.__dict__,
                "p4a_samples": (FreshSample(1, 520.0, 20.0, 65.0),),
            }
        )
        r1 = dict(zip(cands, extract_p4a_feature_row(rec_one, tref, cands, cfg), strict=True))
        self.assertAlmostEqual(r1["max_rise_c"], 5.0, places=9)
        self.assertTrue(math.isnan(r1["robust_slope_c_per_s"]))
        self.assertTrue(math.isnan(r1["max_adj_rise_rate_c_per_s"]))
        self.assertTrue(math.isnan(r1["pos_excess_area_cs"]))
        self.assertTrue(math.isnan(r1["persist_second_rise_c"]))

    def test_positive_cone_mahalanobis_mathematical_invariants(self) -> None:
        """Verify p=1 identity, zero on cooling, monotonicity, and non-inflation under correlation."""
        # p = 1 exact identity
        z1 = np.array([[-3.0], [0.0], [2.5]], dtype=np.float64)
        d1 = solve_positive_cone_md(z1, np.array([[1.0]]), np.array([1]))
        np.testing.assert_allclose(d1, np.array([0.0, 0.0, 2.5]), atol=1e-10)

        # p = 2 correlated covariance
        cov = np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float64)
        prec = np.linalg.inv(cov)
        signs = np.array([1, 1], dtype=np.int64)
        z2 = np.array(
            [
                [-5.0, -5.0],  # pure cooling -> 0.0
                [0.5, -5.0],   # anti-correlated cooling -> exact 0.5 (no 1/(1-rho^2) blowup)
                [3.0, -3.0],   # exact 3.0
                [3.0, 0.5],    # exact 3.0
                [3.0, 3.0],    # interior cone -> sqrt(z^T prec z) = sqrt(10)
            ],
            dtype=np.float64,
        )
        d2 = solve_positive_cone_md(z2, cov, signs)
        expected_sym = math.sqrt(float(z2[4] @ prec @ z2[4]))
        np.testing.assert_allclose(d2, np.array([0.0, 0.5, 3.0, 3.0, expected_sym]), atol=1e-9)
        self.assertGreater(d2[4], d2[3])

    def test_unscorable_not_true_negative_and_honest_p4a_end_confirmation(self) -> None:
        """Unscorable cycles never alarm or enter scorable denominator; alarms report exact P4A_end."""
        cfg = _base_cfg()
        rng = np.random.default_rng(12)
        recs: list[P4ACycleRecord] = []
        for i in range(25):
            t_dep = 1000.0 + i * 500.0
            samps = (
                FreshSample(1, t_dep + 8.0, 8.0, 60.0 + float(rng.normal(0.0, 0.2))),
                FreshSample(2, t_dep + 18.0, 18.0, 60.2 + float(rng.normal(0.0, 0.2))),
                FreshSample(3, t_dep + 28.0, 28.0, 60.5 + float(rng.normal(0.0, 0.2))),
            )
            recs.append(
                P4ACycleRecord(
                    cycle_idx=i, t_cure_start=t_dep - 400.0, depress_detected=True,
                    t_depress_start=t_dep, depress_rel_s=400.0, t_bump_tau=33,
                    p4a_confirmed=True, p4a_duration_s=33.0, t_p4a_confirm=t_dep + 33.0,
                    confirm_rel_cure_s=433.0, confirm_rel_dep_s=33.0, t_pre_temp_c=60.0,
                    t_pre_age_s=6.0, pre30_fresh_n=2, t_pre_used_fallback=False,
                    p4a_samples=samps, p4a_max_gap_s=10.0, b_p4b_intrusion_count=0,
                    unscorable_base_reason="",
                )
            )
        frozen, _ = fit_and_calibrate_p4a_detector(
            recs[:15], recs[15:], ["max_rise_c", "robust_slope_c_per_s"], "pos_rise", cfg
        )

        # Eval: 1 hot leak (strong early sample at +10s, end at +33s), 1 m=1 cycle, 1 m=0 cycle
        t_dep_leak = 20000.0
        leak_rec = P4ACycleRecord(
            cycle_idx=100, t_cure_start=t_dep_leak - 400.0, depress_detected=True,
            t_depress_start=t_dep_leak, depress_rel_s=400.0, t_bump_tau=33,
            p4a_confirmed=True, p4a_duration_s=33.0, t_p4a_confirm=t_dep_leak + 33.0,
            confirm_rel_cure_s=433.0, confirm_rel_dep_s=33.0, t_pre_temp_c=60.0,
            t_pre_age_s=5.0, pre30_fresh_n=2, t_pre_used_fallback=False,
            p4a_samples=(
                FreshSample(1, t_dep_leak + 10.0, 10.0, 68.0),
                FreshSample(2, t_dep_leak + 20.0, 20.0, 78.0),
            ),
            p4a_max_gap_s=13.0, b_p4b_intrusion_count=0, unscorable_base_reason="",
        )
        one_samp_rec = P4ACycleRecord(
            **{**leak_rec.__dict__, "cycle_idx": 101, "p4a_samples": (FreshSample(1, t_dep_leak + 12.0, 12.0, 85.0),)}
        )
        zero_samp_rec = P4ACycleRecord(
            **{
                **leak_rec.__dict__,
                "cycle_idx": 102,
                "p4a_samples": (),
                "unscorable_base_reason": "zero_p4a_fresh_samples",
            }
        )
        decs = score_p4a_detector([leak_rec, one_samp_rec, zero_samp_rec], frozen, cfg)
        # Leak hits and reports EXACT end-of-P4A confirmation (+33 s), NOT backdated to +20 s!
        self.assertTrue(decs[0].scorable and decs[0].alarm)
        self.assertEqual(decs[0].confirm_phase, "P4A_end")
        self.assertAlmostEqual(float(decs[0].confirm_t_sec), t_dep_leak + 33.0, places=6)
        self.assertAlmostEqual(float(decs[0].confirm_rel_dep_s), 33.0, places=6)

        # m=1 and m=0 MUST be unscorable (never alarm, NaN score, explicit reason)
        self.assertFalse(decs[1].scorable)
        self.assertFalse(decs[1].alarm)
        self.assertTrue(math.isnan(decs[1].cycle_score))
        self.assertEqual(decs[1].miss_or_unscorable_reason, "insufficient_p4a_fresh_samples_lt_2")
        self.assertFalse(decs[2].scorable)
        self.assertFalse(decs[2].alarm)
        self.assertEqual(decs[2].miss_or_unscorable_reason, "zero_p4a_fresh_samples")

    def test_end_to_end_synthetic_dual_machine_pipeline(self) -> None:
        """Full synthetic CU308 + CU412 run exports all tables, zero privacy leaks, and 0.0 invariance."""
        tz = ZoneInfo("Asia/Singapore")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _base_cfg()
            cfg["inputs"]["segmentation_config"] = str(ROOT / "configs/segmentation.yaml")
            cfg["selection"]["n_folds"] = 3
            cfg["p4a_features"]["traj_min_bin_samples"] = 4

            # CU308: fit=24, cal=10, eval=10 (incl 1 P4A leak + 1 normal cooling outlier + 1 missing-bump)
            df308_dev, ch308_dev = _build_synthetic_series(
                start_dt=datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz),
                n_cycles=34,
                anomalies={},
                proxy_is_setpoint=True,
                seed=101,
            )
            df308_eval, ch308_eval = _build_synthetic_series(
                start_dt=datetime(2026, 11, 10, 0, 0, 0, tzinfo=tz),
                n_cycles=10,
                anomalies={3: {"p4a_ramp_c": 14.0}},
                normal_perturbations={5: {"p4a_ramp_c": -8.0}, 7: {"omit_bump": True}},
                proxy_is_setpoint=True,
                seed=102,
            )
            df308_eval["meta_cycle_idx"] = df308_eval["meta_cycle_idx"] + len(df308_dev)
            df308_eval["meta_barcode"] = [f"771000{i:05d}" for i in range(len(df308_eval))]
            df308 = pd.concat([df308_dev, df308_eval], ignore_index=True)
            ch308 = {
                tag: pd.concat([ch308_dev[tag], ch308_eval[tag]], ignore_index=True)
                .sort_values("t_sec", kind="mergesort")
                .drop_duplicates("t_sec", keep="last")
                .reset_index(drop=True)
                for tag in (TAG_TEMP, TAG_VALVE, TAG_PRESSURE_SETPOINT)
            }
            (root / "data/interim/cu308").mkdir(parents=True, exist_ok=True)
            df308.to_parquet(root / cfg["inputs"]["cu308"]["cycle_index_parquet"], index=False)
            _publish_channel_cache(
                root / cfg["inputs"]["cu308"]["channels_cache"],
                "syn_cu308",
                {"CU308": ch308},
                cache_schema_version=2,
                timestamp_policy="naive_plant_zone_explicit_offsets_preserved_v1",
                plant_timezone="Asia/Singapore",
                telemetry_digests=["0" * 64],
                telemetry_rows_scanned=100,
                telemetry_rows_retained=100,
                target_tags=(TAG_PRESSURE_SETPOINT, TAG_VALVE, TAG_TEMP),
                parquet_engine="pyarrow",
                compression="zstd",
            )
            cfg["splits"]["cu308"].update({"fit_count": 24, "cal_count": 10, "eval_count": 10})

            # CU412: fit=24, cal=10, eval=10 (incl 1 early+P4A leak)
            df412_fit, ch412_fit = _build_synthetic_series(
                start_dt=datetime(2026, 11, 5, 0, 0, 0, tzinfo=tz),
                n_cycles=24,
                anomalies={},
                proxy_is_setpoint=False,
                seed=201,
            )
            df412_cal, ch412_cal = _build_synthetic_series(
                start_dt=datetime(2026, 11, 22, 0, 0, 0, tzinfo=tz),
                n_cycles=10,
                anomalies={},
                proxy_is_setpoint=False,
                seed=202,
            )
            df412_eval, ch412_eval = _build_synthetic_series(
                start_dt=datetime(2026, 12, 2, 0, 0, 0, tzinfo=tz),
                n_cycles=10,
                anomalies={4: {"early_heat_c": 22.0, "p4a_ramp_c": 18.0}},
                proxy_is_setpoint=False,
                seed=203,
            )
            df412_cal["meta_cycle_idx"] = df412_cal["meta_cycle_idx"] + len(df412_fit)
            df412_eval["meta_cycle_idx"] = df412_eval["meta_cycle_idx"] + len(df412_fit) + len(df412_cal)
            df412_cal["meta_barcode"] = [f"772000{i:05d}" for i in range(len(df412_cal))]
            df412_eval["meta_barcode"] = [f"773000{i:05d}" for i in range(len(df412_eval))]
            df412 = pd.concat([df412_fit, df412_cal, df412_eval], ignore_index=True)
            ch412 = {
                tag: pd.concat([ch412_fit[tag], ch412_cal[tag], ch412_eval[tag]], ignore_index=True)
                .sort_values("t_sec", kind="mergesort")
                .drop_duplicates("t_sec", keep="last")
                .reset_index(drop=True)
                for tag in (TAG_TEMP, TAG_VALVE, TAG_PRESSURE)
            }
            (root / "data/processed").mkdir(parents=True, exist_ok=True)
            df412.to_parquet(root / cfg["inputs"]["cu412"]["features_parquet"], index=False)
            _publish_channel_cache(
                root / cfg["inputs"]["cu412"]["channels_cache"],
                "syn_cu412",
                {"CU412": ch412},
                cache_schema_version=2,
                timestamp_policy="naive_plant_zone_explicit_offsets_preserved_v1",
                plant_timezone="Asia/Singapore",
                telemetry_digests=["1" * 64],
                telemetry_rows_scanned=100,
                telemetry_rows_retained=100,
                target_tags=(TAG_PRESSURE, TAG_VALVE, TAG_TEMP),
                parquet_engine="pyarrow",
                compression="zstd",
            )

            res = run_p4a_md_experiment(cfg, root)
            out_dir = Path(res["output_dir"])
            for fname in (
                "comparison.csv",
                "early_or_comparison.csv",
                "events.csv",
                "candidate_audit.csv",
                "candidate_correlation.csv",
                "dimension_selection.csv",
                "p4a_data_quality.csv",
                "false_alarms.csv",
                "config_snapshot.yaml",
                "run_metadata.json",
                "verify.log",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["privacy_scan"]["barcode_file_hits"], 0)
            self.assertEqual(meta["privacy_scan"]["xlsx_filename_file_hits"], 0)
            self.assertEqual(meta["selection_summary"]["fit_only_selection_invariance_max_abs_diff"], 0.0)
            for wc in ("CU308", "CU412"):
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["eval_perturbation_max_abs_diff"], 0.0)
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["eval_b_p4b_intrusions"], 0)
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["eval_next_tire_intrusions"], 0)

            # Baseline temperature t_pre_temp_c must fail weak-ramp sensitivity screening.
            cand_df = pd.read_csv(out_dir / "candidate_audit.csv")
            tpre_rows = cand_df[cand_df["feature"] == "t_pre_temp_c"]
            self.assertTrue(bool((~tpre_rows["dual_screen_pass"]).all()))

            # Cooling outlier on CU308 eval index 5: two_sided has >= pos_rise FPs, and missing-bump is unscorable.
            comp = pd.read_csv(out_dir / "comparison.csv")
            c308_pos = comp[(comp["machine"] == "CU308") & (comp["method"] == "p4a_md_selected_pos_rise")].iloc[0]
            c308_two = comp[(comp["machine"] == "CU308") & (comp["method"] == "p4a_md_selected_two_sided")].iloc[0]
            self.assertEqual(int(c308_pos["event_hits"]), 1)
            self.assertGreaterEqual(int(c308_pos["eval_normal_unscorable_n"]), 1)
            self.assertLessEqual(int(c308_pos["eval_fp"]), int(c308_two["eval_fp"]))

            # CU412 positive event hits P4A_end alone and P2A when combined with early_only OR.
            ev = pd.read_csv(out_dir / "events.csv")
            e412_p4a = ev[(ev["machine"] == "CU412") & (ev["method"] == "p4a_md_selected_pos_rise")].iloc[0]
            e412_or = ev[(ev["machine"] == "CU412") & (ev["method"] == "p4a_md_selected_pos_rise_or_early")].iloc[0]
            self.assertEqual(int(e412_p4a["hit"]), 1)
            self.assertEqual(str(e412_p4a["confirm_phase"]), "P4A_end")
            self.assertEqual(int(e412_or["hit"]), 1)
            self.assertEqual(str(e412_or["confirm_phase"]), "P2A")

    def test_real_cache_chronological_subset_smoke(self) -> None:
        """Smoke-test fit-only selection and calibration on a small chronological real-cache subset."""
        cfg = _base_cfg()
        cache308 = ROOT / cfg["inputs"]["cu308"]["channels_cache"] / "CURRENT"
        cache412 = ROOT / cfg["inputs"]["cu412"]["channels_cache"] / "CURRENT"
        if not (cache308.is_file() and cache412.is_file()):
            self.skipTest("Local read-only channel caches not available")

        fit_sub_by_wc: dict[str, list[P4ACycleRecord]] = {}
        cal_sub_by_wc: dict[str, list[P4ACycleRecord]] = {}
        for mkey in ("cu308", "cu412"):
            df, channels, audit, _ = load_machine_dataset(mkey, cfg, ROOT)
            wc = str(audit["workcenter"])
            proxy_tag = str(audit["proxy_pressure_tag"])
            fit_df = df[df["split"] == "fit"].iloc[:80].reset_index(drop=True)
            cal_df = df[df["split"] == "cal"].iloc[:40].reset_index(drop=True)
            fit_cut = float(df[df["split"] == "cal"]["meta_t_cure_start"].min())
            dev_cut = float(df[df["split"] == "eval"]["meta_t_cure_start"].min())
            fit_ch = _slice_channels_strictly_before(channels, fit_cut)
            dev_ch = _slice_channels_strictly_before(channels, dev_cut)
            _, _, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_ch, proxy_tag)
            timing = fit_nominal_timing(
                fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
                fp_t, fp_v, fv_t, fv_v, cfg,
            )
            fit_recs = _extract_machine_p4a_records(fit_df, fit_ch, proxy_tag, timing, cfg)
            cal_recs = _extract_machine_p4a_records(cal_df, dev_ch, proxy_tag, timing, cfg)
            self.assertEqual(sum(r.b_p4b_intrusion_count for r in fit_recs), 0)
            self.assertEqual(sum(r.b_p4b_intrusion_count for r in cal_recs), 0)
            fit_sub_by_wc[wc] = fit_recs
            cal_sub_by_wc[wc] = cal_recs

        sel = run_fit_only_feature_selection(fit_sub_by_wc, cfg)
        self.assertGreaterEqual(len(sel["surviving_candidates"]), 2)
        self.assertGreaterEqual(len(sel["selected_mv_features"]), 2)
        for wc in ("CU308", "CU412"):
            fmod, cdecs = fit_and_calibrate_p4a_detector(
                fit_sub_by_wc[wc], cal_sub_by_wc[wc], sel["selected_mv_features"], "pos_rise", cfg
            )
            self.assertGreater(float(fmod["md_model"]["min_eigenvalue"]), 0.0)
            self.assertEqual(len(cdecs), 40)


if __name__ == "__main__":
    unittest.main()
