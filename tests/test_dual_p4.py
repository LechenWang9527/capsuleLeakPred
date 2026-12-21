"""Unit and regression tests for unified CU308 + CU412 early-and-tail P4 leak detection."""

from __future__ import annotations

import copy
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
    TAG_BARCODE,
    TAG_PRESSURE,
    TAG_PRESSURE_SETPOINT,
    TAG_TEMP,
    TAG_VALVE,
    _publish_channel_cache,
)
from capsule_leak_pred.evaluation.dual_p4 import run_dual_p4_experiment  # noqa: E402
from capsule_leak_pred.models.dual_p4 import (  # noqa: E402
    NominalTimingParams,
    calibrate_order_stat_threshold,
    combine_branch_decisions,
    extract_causal_cycle_trace,
    fit_and_calibrate_machine,
    fit_early_reference,
    fit_nominal_timing,
    fit_tail_reference,
    replay_machine_eval,
    replay_tail_branch,
    score_early_branch,
)


def _base_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs/dual_p4.yaml").read_text(encoding="utf-8"))


def _make_full_cycle_channels(
    t0: float,
    *,
    cure_dur: float = 400.0,
    bump_offset_s: float = 32.0,
    vac_dur_s: float = 36.0,
    next_shape_offset_s: float | None = 76.0,
    temp_step: float = 10.0,
    temp_base: float = 60.0,
    p4b_rise_c: float = 25.0,
    proxy_is_setpoint: bool = False,
    early_heat_c: float = 0.0,
    p4a_delta_c: float = 0.0,
    next_tire_spike_c: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct one realistic synthetic cycle covering P0 through P4B and optional next shaping."""
    noise = rng if rng is not None else np.random.default_rng(0)
    t_dep = t0 + cure_dur
    t_bump = t_dep + bump_offset_s
    t_vac = t_bump + 6.0
    t_end_window = t_dep + (next_shape_offset_s + 15.0 if next_shape_offset_s is not None else bump_offset_s + vac_dur_s + 20.0)

    # Temperature samples every temp_step seconds from t0 - 15 to t_end_window
    rel_ts = np.arange(-15.0, (t_end_window - t0) + 0.1, temp_step, dtype=np.float64)
    vals = np.empty_like(rel_ts)
    for i, r in enumerate(rel_ts):
        if r < 0.0:
            v = temp_base + 30.0
        elif r < cure_dur:
            v = temp_base + 30.0 * math.exp(-r / 45.0)
            if early_heat_c != 0.0 and r >= 80.0:
                v += early_heat_c
        else:
            tau = r - cure_dur
            if next_shape_offset_s is not None and tau >= next_shape_offset_s:
                v = temp_base + p4b_rise_c + next_tire_spike_c
            elif tau < bump_offset_s:
                v = temp_base + (p4a_delta_c if tau >= 10.0 else 0.0)
            elif tau < bump_offset_s + 6.0:
                v = temp_base + (p4a_delta_c if p4a_delta_c != 0.0 else 1.5)
            else:
                frac = min(1.0, max(0.0, (tau - (bump_offset_s + 6.0)) / vac_dur_s))
                v = temp_base + p4b_rise_c * frac + (0.5 * p4a_delta_c if p4a_delta_c != 0.0 else 0.0)
        vals[i] = v + float(noise.normal(0.0, 0.25))

    # Valve every 1 second
    v_rel = np.arange(-50.0, (t_end_window - t0) + 0.1, 1.0, dtype=np.float64)
    v_vals = np.zeros_like(v_rel)
    for i, r in enumerate(v_rel):
        if -40.0 <= r < -32.0:
            v_vals[i] = 75.0
        elif 0.0 <= r < 20.0:
            v_vals[i] = 85.0
        elif 20.0 <= r < cure_dur:
            v_vals[i] = 12.0 + float(noise.normal(0.0, 0.3))
        elif bump_offset_s <= (r - cure_dur) < bump_offset_s + 3.0:
            v_vals[i] = 15.0
        elif next_shape_offset_s is not None and (r - cure_dur) >= next_shape_offset_s:
            v_vals[i] = 72.0
        else:
            v_vals[i] = 0.0

    # Proxy pressure every 1 second (instant step for setpoint, gradual exhaust for actual)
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
                if tau < 24.0:
                    p_vals[i] = max(0.0, 12.1 * (1.0 - tau / 24.0))
                elif bump_offset_s <= tau < bump_offset_s + 4.0:
                    p_vals[i] = 0.15
                else:
                    p_vals[i] = 0.0

    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    return {
        TAG_TEMP: (t0 + rel_ts, vals),
        TAG_VALVE: (t0 + v_rel, v_vals),
        proxy_tag: (t0 + p_rel, p_vals),
    }


def _merge_channel_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    ts = np.concatenate([p[0] for p in parts])
    vs = np.concatenate([p[1] for p in parts])
    df = pd.DataFrame({"t_sec": ts.astype("float64"), "val": vs.astype("float64")})
    return df.sort_values("t_sec", kind="mergesort").drop_duplicates("t_sec", keep="last").reset_index(drop=True)


def _build_synthetic_machine_series(
    *,
    start_dt: datetime,
    n_fit: int,
    n_cal: int,
    n_eval_norm: int,
    eval_anomalies: dict[int, dict[str, float]],
    proxy_is_setpoint: bool,
    cure_dur: float = 400.0,
    p4b_shift_after_eval_idx: int | None = None,
    p4b_shift_c: float = 0.0,
    seed: int = 11,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build a multi-cycle synthetic machine dataset with fit, cal, and eval cycles."""
    rng = np.random.default_rng(seed)
    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    total_eval = n_eval_norm + len(eval_anomalies)
    n_total = n_fit + n_cal + total_eval

    t_parts: list[tuple[np.ndarray, np.ndarray]] = []
    v_parts: list[tuple[np.ndarray, np.ndarray]] = []
    p_parts: list[tuple[np.ndarray, np.ndarray]] = []
    rows: list[dict] = []

    # Space cycles cleanly with 115 s inter-cycle gap (next shaping at +76 s, next cure start at +115 s)
    cur_dt = start_dt
    for idx in range(n_total):
        t0 = cur_dt.timestamp()
        eval_local = idx - (n_fit + n_cal)
        is_eval = eval_local >= 0
        anom = eval_anomalies.get(eval_local, {}) if is_eval else {}
        is_pos = bool(anom)
        p4b_rise = 25.0 + (p4b_shift_c if (p4b_shift_after_eval_idx is not None and eval_local >= p4b_shift_after_eval_idx) else 0.0)
        ch = _make_full_cycle_channels(
            t0,
            cure_dur=cure_dur,
            next_shape_offset_s=76.0 if not is_pos else None,
            temp_base=60.0 if proxy_is_setpoint else 54.0,
            p4b_rise_c=p4b_rise,
            proxy_is_setpoint=proxy_is_setpoint,
            early_heat_c=float(anom.get("early_heat_c", 0.0)),
            p4a_delta_c=float(anom.get("p4a_delta_c", 0.0)),
            rng=rng,
        )
        # Keep timestamps strictly before next cycle's shaping overlap by trimming after t0 + cure_dur + 82s
        trim_t = t0 + cure_dur + 82.0
        for parts, tag in ((t_parts, TAG_TEMP), (v_parts, TAG_VALVE), (p_parts, proxy_tag)):
            tt, vv = ch[tag]
            m = tt <= trim_t
            parts.append((tt[m], vv[m]))

        # Actual pressure crosses p_anchor (~2 bar) later than setpoint drop
        t_cure_end = t0 + cure_dur + (0.0 if proxy_is_setpoint else 20.0)
        rows.append(
            {
                "meta_workcenter": "CU308" if proxy_is_setpoint else "CU412",
                "meta_barcode": f"880000{idx:05d}",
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
                "meta_has_unload_bump": True,
                "meta_vacuum_capped_by_stop": is_pos,
                "meta_cycles_in_run": idx,
                "meta_qc_class": "X/" if is_pos else "UNMATCHED_NORMAL",
                "target_leak": np.int8(1 if is_pos else 0),
            }
        )
        step_sec = int(cure_dur + (1800 if is_pos else 115))
        cur_dt = cur_dt + timedelta(seconds=step_sec)

    channels = {
        TAG_TEMP: _merge_channel_parts(t_parts),
        TAG_VALVE: _merge_channel_parts(v_parts),
        proxy_tag: _merge_channel_parts(p_parts),
    }
    return pd.DataFrame(rows), channels


class DualP4Tests(unittest.TestCase):
    """Verify causality, no repeat voting, next-tire blocking, two-sided tail, drift, and anti-leakage."""

    def test_causal_depress_onset_and_no_next_tire_intrusion(self) -> None:
        """Causal tail stops before next-tire shaping burst and ignores huge next-tire thermal spikes."""
        cfg = _base_cfg()
        for proxy_is_sp in (True, False):
            proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_sp else TAG_PRESSURE
            timing = NominalTimingParams(
                p_high_nom=16.5,
                p_mid_nom=12.1,
                p_anchor_nom=1.98,
                v_shape_nom=75.0,
                min_depress_elapsed_s=260,
                median_fit_dur_s=400.0,
            )
            ch = _make_full_cycle_channels(
                1000.0,
                cure_dur=400.0,
                bump_offset_s=32.0,
                next_shape_offset_s=76.0,
                proxy_is_setpoint=proxy_is_sp,
                next_tire_spike_c=80.0,
            )
            tr = extract_causal_cycle_trace(
                0,
                1000.0,
                ch[TAG_TEMP][0],
                ch[TAG_TEMP][1],
                ch[TAG_VALVE][0],
                ch[TAG_VALVE][1],
                ch[proxy_tag][0],
                ch[proxy_tag][1],
                timing,
                cfg,
            )
            self.assertTrue(tr.depress_detected)
            self.assertIsNotNone(tr.t_depress_start)
            self.assertIsNotNone(tr.t_tail_end)
            # Causal depressurization onset aligns within 0..3 s of physical exhaust start (400 s).
            self.assertAlmostEqual(float(tr.depress_rel_s), 400.0, delta=3.0)
            # Tail MUST stop strictly before next shaping burst at +76 s (t_dep + 76).
            self.assertEqual(tr.tail_stop_reason, "next_shaping_valve")
            self.assertLess(float(tr.t_tail_end), 1000.0 + 400.0 + 76.0)
            # None of the 80 C next-tire spike samples may enter tail_samples.
            self.assertTrue(all(s.val < 110.0 for s in tr.tail_samples))

    def test_prefix_truncation_invariance_early_and_tail(self) -> None:
        """Truncating raw streams right at first_alarm_t_sec keeps identical trigger; -0.5s prevents trigger."""
        cfg = _base_cfg()
        tz = ZoneInfo("Asia/Singapore")
        df, channels = _build_synthetic_machine_series(
            start_dt=datetime(2026, 11, 1, 0, 0, 0, tzinfo=tz),
            n_fit=14,
            n_cal=8,
            n_eval_norm=4,
            eval_anomalies={1: {"early_heat_c": 22.0}, 3: {"p4a_delta_c": 35.0}},
            proxy_is_setpoint=False,
            seed=21,
        )
        fit_df = df.iloc[:14]
        cal_df = df.iloc[14:22]
        eval_df = df.iloc[22:].reset_index(drop=True)
        model, _ = fit_and_calibrate_machine(
            fit_df["meta_cycle_idx"].to_numpy(),
            fit_df["meta_t_cure_start"].to_numpy(),
            fit_df["meta_t_cure_end"].to_numpy(),
            fit_df["target_leak"].to_numpy(),
            cal_df["meta_cycle_idx"].to_numpy(),
            cal_df["meta_t_cure_start"].to_numpy(),
            cal_df["target_leak"].to_numpy(),
            channels,
            channels,
            TAG_PRESSURE,
            cfg,
        )
        full_decs = replay_machine_eval(
            eval_df["meta_cycle_idx"].to_numpy(),
            eval_df["meta_t_cure_start"].to_numpy(),
            channels,
            TAG_PRESSURE,
            model,
            cfg,
        )
        # Early anomaly at eval index 1
        d_early = full_decs[1].early
        self.assertTrue(d_early.alarm)
        self.assertIsNotNone(d_early.first_alarm_t_sec)

        # Tail anomaly at eval index 3
        d_tail = full_decs[3].tail
        self.assertTrue(d_tail.alarm)
        self.assertIsNotNone(d_tail.first_alarm_t_sec)

        for target_idx, branch_name, hit_t in (
            (1, "early", float(d_early.first_alarm_t_sec)),
            (3, "tail", float(d_tail.first_alarm_t_sec)),
        ):
            for offset_s, expect_hit in ((0.0, True), (-0.5, False)):
                cut = hit_t + offset_s
                trunc_ch = {
                    tag: frame.loc[frame["t_sec"] <= cut].reset_index(drop=True)
                    for tag, frame in channels.items()
                }
                sub_eval = eval_df.iloc[: target_idx + 1]
                sub_decs = replay_machine_eval(
                    sub_eval["meta_cycle_idx"].to_numpy(),
                    sub_eval["meta_t_cure_start"].to_numpy(),
                    trunc_ch,
                    TAG_PRESSURE,
                    model,
                    cfg,
                )
                dec = sub_decs[target_idx].early if branch_name == "early" else sub_decs[target_idx].tail
                if expect_hit:
                    self.assertTrue(dec.alarm)
                    self.assertAlmostEqual(float(dec.first_alarm_t_sec), hit_t, places=6)
                else:
                    self.assertFalse(dec.alarm)

    def test_no_repeat_sample_voting_early_and_tail(self) -> None:
        """One fresh extreme sample held for 40 s cannot confirm; a 2nd fresh sample >=5 s later confirms."""
        cfg = _base_cfg()
        timing = NominalTimingParams(16.5, 12.1, 1.98, 75.0, 260, 400.0)
        t0 = 5000.0
        t_dep = t0 + 400.0

        valve_t = t0 + np.arange(-50.0, 480.0, 1.0)
        valve_v = np.where(valve_t < t_dep, 12.0, 0.0)
        valve_v[(valve_t >= t_dep + 32.0) & (valve_t < t_dep + 35.0)] = 15.0
        sp_t = t0 + np.array([-50.0, 0.0, 15.0, 200.0, 320.0, 399.0, 400.0, 480.0])
        sp_v = np.array([0.0, 16.5, 16.5, 16.5, 12.1, 12.1, 0.0, 0.0])

        # Only ONE hot early sample (at +100s) and ONE hot tail sample (at +10s after t_dep), held via ZOH
        temp_t_one = np.array([t0 - 5.0, t0 + 100.0, t_dep - 10.0, t_dep + 10.0], dtype=np.float64)
        temp_v_one = np.array([60.0, 120.0, 60.0, 115.0], dtype=np.float64)
        tr1 = extract_causal_cycle_trace(
            1, t0, temp_t_one, temp_v_one, valve_t, valve_v, sp_t, sp_v, timing, cfg
        )
        early_ref = {
            "max_horizon_s": 720,
            "last_supported_s": 400,
            "fit_median": np.full(721, 60.0),
            "fit_upper_scale": np.full(721, 2.0),
            "fit_valid_counts": np.full(721, 50),
        }
        tail_ref = {
            "tail_max_tau_s": 100,
            "max_supported_tau": 70,
            "supported_mask": np.array([i <= 70 for i in range(101)], dtype=bool),
            "fit_temp_median": np.full(101, 60.0),
            "fit_delta_median": np.zeros(101),
            "res_temp_median": np.zeros(101),
            "res_temp_scale": np.full(101, 1.5),
            "res_delta_median": np.zeros(101),
            "res_delta_scale": np.full(101, 1.5),
            "norm_temp_q": 1.0,
            "norm_delta_q": 1.0,
        }
        # Early has 2 samples (+100s=120C, +390s=60C -> gap 290s > 60s), so cannot confirm!
        de1 = score_early_branch(tr1, early_ref, cfg, threshold=2.0)
        self.assertFalse(de1.alarm)
        # Tail has ONLY 1 fresh sample (+10s), so MUST NOT confirm or be scorable!
        dt1 = replay_tail_branch([tr1], tail_ref, cfg, threshold=2.0)[0][0]
        self.assertFalse(dt1.scorable)
        self.assertFalse(dt1.alarm)

        # Add a 2nd fresh sample 8 s later in early (+108s) and 10 s later in tail (+20s) -> BOTH confirm!
        temp_t_two = np.array(
            [t0 - 5.0, t0 + 100.0, t0 + 108.0, t_dep - 10.0, t_dep + 10.0, t_dep + 20.0],
            dtype=np.float64,
        )
        temp_v_two = np.array([60.0, 120.0, 120.0, 60.0, 115.0, 115.0], dtype=np.float64)
        tr2 = extract_causal_cycle_trace(
            2, t0, temp_t_two, temp_v_two, valve_t, valve_v, sp_t, sp_v, timing, cfg
        )
        de2 = score_early_branch(tr2, early_ref, cfg, threshold=2.0)
        self.assertTrue(de2.alarm)
        self.assertAlmostEqual(float(de2.first_alarm_t_sec), t0 + 108.0, places=6)

        dt2 = replay_tail_branch([tr2], tail_ref, cfg, threshold=2.0)[0][0]
        self.assertTrue(dt2.scorable)
        self.assertTrue(dt2.alarm)
        self.assertAlmostEqual(float(dt2.first_alarm_t_sec), t_dep + 20.0, places=6)

    def test_two_sided_tail_detects_heating_and_cooling(self) -> None:
        """Unified tail branch detects both abnormal P4A heating and abnormal P4A cooling."""
        cfg = _base_cfg()
        tz = ZoneInfo("Asia/Singapore")
        df, channels = _build_synthetic_machine_series(
            start_dt=datetime(2026, 11, 1, 0, 0, 0, tzinfo=tz),
            n_fit=14,
            n_cal=8,
            n_eval_norm=4,
            eval_anomalies={1: {"p4a_delta_c": +28.0}, 4: {"p4a_delta_c": -18.0}},
            proxy_is_setpoint=True,
            seed=33,
        )
        fit_df = df.iloc[:14]
        cal_df = df.iloc[14:22]
        eval_df = df.iloc[22:].reset_index(drop=True)
        model, _ = fit_and_calibrate_machine(
            fit_df["meta_cycle_idx"].to_numpy(),
            fit_df["meta_t_cure_start"].to_numpy(),
            fit_df["meta_t_cure_end"].to_numpy(),
            fit_df["target_leak"].to_numpy(),
            cal_df["meta_cycle_idx"].to_numpy(),
            cal_df["meta_t_cure_start"].to_numpy(),
            cal_df["target_leak"].to_numpy(),
            channels,
            channels,
            TAG_PRESSURE_SETPOINT,
            cfg,
        )
        decs = replay_machine_eval(
            eval_df["meta_cycle_idx"].to_numpy(),
            eval_df["meta_t_cure_start"].to_numpy(),
            channels,
            TAG_PRESSURE_SETPOINT,
            model,
            cfg,
        )
        self.assertTrue(decs[1].tail.alarm)
        self.assertIn("heat", decs[1].tail.trigger_signal)
        self.assertEqual(decs[1].tail.trigger_phase, "P4A")
        self.assertTrue(decs[4].tail.alarm)
        self.assertIn("cool", decs[4].tail.trigger_signal)
        self.assertEqual(decs[4].tail.trigger_phase, "P4A")

    def test_regime_shift_adaptation_without_mad_collapse(self) -> None:
        """Rolling K=5 tail reference adapts within floor(K/2)=2 cycles after a +24 C P4B shift."""
        cfg = _base_cfg()
        tz = ZoneInfo("Asia/Singapore")
        df, channels = _build_synthetic_machine_series(
            start_dt=datetime(2026, 11, 1, 0, 0, 0, tzinfo=tz),
            n_fit=14,
            n_cal=8,
            n_eval_norm=12,
            eval_anomalies={},
            proxy_is_setpoint=False,
            p4b_shift_after_eval_idx=3,
            p4b_shift_c=24.0,
            seed=44,
        )
        fit_df = df.iloc[:14]
        cal_df = df.iloc[14:22]
        eval_df = df.iloc[22:].reset_index(drop=True)
        model, _ = fit_and_calibrate_machine(
            fit_df["meta_cycle_idx"].to_numpy(),
            fit_df["meta_t_cure_start"].to_numpy(),
            fit_df["meta_t_cure_end"].to_numpy(),
            fit_df["target_leak"].to_numpy(),
            cal_df["meta_cycle_idx"].to_numpy(),
            cal_df["meta_t_cure_start"].to_numpy(),
            cal_df["target_leak"].to_numpy(),
            channels,
            channels,
            TAG_PRESSURE,
            cfg,
        )
        # Verify residual scale floor >= 1.0 C everywhere (no MAD collapse)
        scales = np.asarray(model["tail_ref"]["res_temp_scale"], dtype=np.float64)
        self.assertTrue(np.all(scales >= 1.0 - 1e-12))

        decs = replay_machine_eval(
            eval_df["meta_cycle_idx"].to_numpy(),
            eval_df["meta_t_cure_start"].to_numpy(),
            channels,
            TAG_PRESSURE,
            model,
            cfg,
        )
        # After 3 post-shift cycles (indices 3, 4, 5), all subsequent normal cycles (6..11) MUST stay silent.
        post_adapted_fps = sum(1 for d in decs[6:] if d.tail.alarm)
        self.assertEqual(post_adapted_fps, 0)

    def test_fit_cal_rejects_positives(self) -> None:
        """Passing any positive target in fit or cal MUST raise ValueError."""
        cfg = _base_cfg()
        tz = ZoneInfo("Asia/Singapore")
        df, channels = _build_synthetic_machine_series(
            start_dt=datetime(2026, 11, 1, 0, 0, 0, tzinfo=tz),
            n_fit=10,
            n_cal=6,
            n_eval_norm=2,
            eval_anomalies={},
            proxy_is_setpoint=True,
            seed=55,
        )
        bad_fit_y = df.iloc[:10]["target_leak"].to_numpy().copy()
        bad_fit_y[2] = 1
        with self.assertRaises(ValueError):
            fit_and_calibrate_machine(
                df.iloc[:10]["meta_cycle_idx"].to_numpy(),
                df.iloc[:10]["meta_t_cure_start"].to_numpy(),
                df.iloc[:10]["meta_t_cure_end"].to_numpy(),
                bad_fit_y,
                df.iloc[10:16]["meta_cycle_idx"].to_numpy(),
                df.iloc[10:16]["meta_t_cure_start"].to_numpy(),
                df.iloc[10:16]["target_leak"].to_numpy(),
                channels,
                channels,
                TAG_PRESSURE_SETPOINT,
                cfg,
            )

        bad_cal_y = df.iloc[10:16]["target_leak"].to_numpy().copy()
        bad_cal_y[1] = 1
        with self.assertRaises(ValueError):
            fit_and_calibrate_machine(
                df.iloc[:10]["meta_cycle_idx"].to_numpy(),
                df.iloc[:10]["meta_t_cure_start"].to_numpy(),
                df.iloc[:10]["meta_t_cure_end"].to_numpy(),
                df.iloc[:10]["target_leak"].to_numpy(),
                df.iloc[10:16]["meta_cycle_idx"].to_numpy(),
                df.iloc[10:16]["meta_t_cure_start"].to_numpy(),
                bad_cal_y,
                channels,
                channels,
                TAG_PRESSURE_SETPOINT,
                cfg,
            )

    def test_end_to_end_pipeline_outputs_invariance_and_privacy(self) -> None:
        """End-to-end synthetic CU308 + CU412 run exports clean CSVs/metadata with zero barcode leaks."""
        tz = ZoneInfo("Asia/Singapore")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _base_cfg()
            # Point segmentation config to real repository read-only config
            cfg["inputs"]["segmentation_config"] = str(ROOT / "configs/segmentation.yaml")

            # Build synthetic CU308 (fit=10, cal=6, eval=6 incl 1 P4A heat leak)
            df308_dev, ch308_dev = _build_synthetic_machine_series(
                start_dt=datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz),
                n_fit=10,
                n_cal=6,
                n_eval_norm=0,
                eval_anomalies={},
                proxy_is_setpoint=True,
                seed=101,
            )
            df308_eval, ch308_eval = _build_synthetic_machine_series(
                start_dt=datetime(2026, 11, 10, 0, 0, 0, tzinfo=tz),
                n_fit=0,
                n_cal=0,
                n_eval_norm=5,
                eval_anomalies={2: {"p4a_delta_c": 34.0}},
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
            cfg["splits"]["cu308"].update({"fit_count": 10, "cal_count": 6, "eval_count": 6})

            # Build synthetic CU412 (fit Nov 1-20 = 10, cal Nov 21-30 = 6, eval Dec = 6 incl 1 early+P4A leak)
            df412_fit, ch412_fit = _build_synthetic_machine_series(
                start_dt=datetime(2026, 11, 5, 0, 0, 0, tzinfo=tz),
                n_fit=10,
                n_cal=0,
                n_eval_norm=0,
                eval_anomalies={},
                proxy_is_setpoint=False,
                seed=201,
            )
            df412_cal, ch412_cal = _build_synthetic_machine_series(
                start_dt=datetime(2026, 11, 22, 0, 0, 0, tzinfo=tz),
                n_fit=0,
                n_cal=6,
                n_eval_norm=0,
                eval_anomalies={},
                proxy_is_setpoint=False,
                seed=202,
            )
            df412_eval, ch412_eval = _build_synthetic_machine_series(
                start_dt=datetime(2026, 12, 2, 0, 0, 0, tzinfo=tz),
                n_fit=0,
                n_cal=0,
                n_eval_norm=5,
                eval_anomalies={3: {"early_heat_c": 22.0, "p4a_delta_c": 36.0}},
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

            res = run_dual_p4_experiment(cfg, root)
            out_dir = Path(res["output_dir"])
            for fname in (
                "comparison.csv",
                "events.csv",
                "event_window_diagnostics.csv",
                "false_alarms.csv",
                "config_snapshot.yaml",
                "run_metadata.json",
                "verify.log",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            comp = pd.read_csv(out_dir / "comparison.csv")
            self.assertEqual(len(comp), 6)
            # CU308 combined hits the P4A leak; CU412 combined hits the early+P4A leak
            c308_comb = comp[(comp["machine"] == "CU308") & (comp["branch"] == "combined")].iloc[0]
            c412_comb = comp[(comp["machine"] == "CU412") & (comp["branch"] == "combined")].iloc[0]
            self.assertEqual(int(c308_comb["event_hits"]), 1)
            self.assertEqual(int(c412_comb["event_hits"]), 1)
            self.assertEqual(int(c308_comb["next_tire_intrusions"]), 0)
            self.assertEqual(int(c412_comb["next_tire_intrusions"]), 0)

            meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["privacy_scan"]["barcode_file_hits"], 0)
            self.assertEqual(meta["privacy_scan"]["xlsx_filename_file_hits"], 0)
            for wc in ("CU308", "CU412"):
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["eval_perturbation_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
