"""Unit, causality, isolation, anti-assimilation, calibration, and end-to-end tests for online_p4a."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from collections.abc import Sequence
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
from capsule_leak_pred.evaluation.dual_p4 import _max_nested_diff  # noqa: E402
from capsule_leak_pred.evaluation.online_p4a import run_online_p4a_experiment  # noqa: E402
from capsule_leak_pred.models.dual_p4 import (  # noqa: E402
    FreshSample,
    NominalTimingParams,
    calibrate_order_stat_threshold,
    extract_causal_cycle_trace,
    fit_nominal_timing,
)
from capsule_leak_pred.models.online_p4a import (  # noqa: E402
    OnlineP4ACycleRecord,
    PreDepressContext,
    RecentConditionState,
    _fast_pos_cone_md_single,
    extract_online_p4a_record,
    fit_and_calibrate_online_suite,
    fit_online_p4a_cap_tau,
    replay_online_suite,
    score_online_cycle,
)
from capsule_leak_pred.models.p4a_md import (  # noqa: E402
    P4ATrajectoryReference,
    extract_p4a_cycle_record,
    solve_positive_cone_md,
)


def _base_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs/online_p4a.yaml").read_text(encoding="utf-8"))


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
    mid_pressure_bar: float = 12.1,
    high_pressure_bar: float = 16.5,
    early_heat_c: float = 0.0,
    p4a_ramp_c: float = 0.0,
    p4a_step_c: float = 0.0,
    b_p4b_spike_c: float = 0.0,
    omit_bump: bool = False,
    custom_p4a_temp_offsets: Sequence[tuple[float, float]] | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct one synthetic curing + tail cycle with configurable P4A waveform and process level."""
    noise = rng if rng is not None else np.random.default_rng(0)
    t_dep = t0 + cure_dur
    t_end_window = t_dep + (
        next_shape_offset_s + 15.0 if next_shape_offset_s is not None else bump_offset_s + vac_dur_s + 20.0
    )

    if custom_p4a_temp_offsets is None:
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
                    v = temp_base + early_heat_c + 0.4 * frac + p4a_step_c + p4a_ramp_c * frac
                elif tau < bump_offset_s + 6.0:
                    v = temp_base + early_heat_c + 1.5 + p4a_step_c + p4a_ramp_c + b_p4b_spike_c
                else:
                    frac = min(1.0, max(0.0, (tau - (bump_offset_s + 6.0)) / vac_dur_s))
                    v = temp_base + early_heat_c + p4b_rise_c * frac + 0.5 * p4a_ramp_c + b_p4b_spike_c
            vals[i] = v + float(noise.normal(0.0, 0.20))
    else:
        pre_rel = np.arange(-15.0, cure_dur - 1.0, temp_step, dtype=np.float64)
        pre_vals = np.array(
            [
                (temp_base + 28.0 if r < 0.0 else temp_base + 28.0 * math.exp(-r / 45.0))
                + float(noise.normal(0.0, 0.05))
                for r in pre_rel
            ],
            dtype=np.float64,
        )
        p4a_rel = np.array([cure_dur + float(tau) for tau, _ in custom_p4a_temp_offsets], dtype=np.float64)
        p4a_vals = np.array([temp_base + float(delta) for _, delta in custom_p4a_temp_offsets], dtype=np.float64)
        post_rel = np.arange(cure_dur + bump_offset_s + 2.0, (t_end_window - t0) + 0.1, temp_step, dtype=np.float64)
        post_vals = np.full_like(post_rel, temp_base + 20.0 + b_p4b_spike_c)
        rel_ts = np.concatenate([pre_rel, p4a_rel, post_rel])
        vals = np.concatenate([pre_vals, p4a_vals, post_vals])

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
            p_vals[i] = 2.0 + ((high_pressure_bar - 2.0) * r / 15.0)
        elif r < high_end:
            p_vals[i] = high_pressure_bar
        elif r < ramp_end:
            frac = (r - high_end) / max(1.0, ramp_end - high_end)
            p_vals[i] = high_pressure_bar - (high_pressure_bar - mid_pressure_bar) * frac
        elif r < cure_dur:
            p_vals[i] = mid_pressure_bar
        else:
            tau = r - cure_dur
            if proxy_is_setpoint:
                p_vals[i] = 0.0
            else:
                if tau < 20.0:
                    p_vals[i] = max(0.0, mid_pressure_bar * (1.0 - tau / 20.0))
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
    base_temp_c: float | None = None,
    seed: int = 7,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build a chronological synthetic dataset of curing + P4A cycles."""
    rng = np.random.default_rng(seed)
    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    norm_pert = normal_perturbations or {}
    default_base = (59.0 if proxy_is_setpoint else 54.0) if base_temp_c is None else base_temp_c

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
            cure_dur=float(params.get("cure_dur", cure_dur)),
            next_shape_offset_s=76.0 if not is_pos else None,
            temp_base=float(params.get("temp_base", default_base)) + float(rng.normal(0.0, 0.7)),
            proxy_is_setpoint=proxy_is_setpoint,
            mid_pressure_bar=float(params.get("mid_pressure_bar", 12.1)),
            early_heat_c=float(params.get("early_heat_c", 0.0)),
            p4a_ramp_c=float(params.get("p4a_ramp_c", 0.0)),
            p4a_step_c=float(params.get("p4a_step_c", 0.0)),
            omit_bump=bool(params.get("omit_bump", False)),
            rng=rng,
        )
        c_dur = float(params.get("cure_dur", cure_dur))
        trim_t = t0 + c_dur + 82.0
        for parts, tag in ((t_parts, TAG_TEMP), (v_parts, TAG_VALVE), (p_parts, proxy_tag)):
            tt, vv = ch[tag]
            m = tt <= trim_t
            parts.append((tt[m], vv[m]))

        t_cure_end = t0 + c_dur + (0.0 if proxy_is_setpoint else 16.0)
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
        step_sec = int(c_dur + (1800 if is_pos else 115))
        cur_dt = cur_dt + timedelta(seconds=step_sec)

    channels = {
        TAG_TEMP: _merge_parts(t_parts),
        TAG_VALVE: _merge_parts(v_parts),
        proxy_tag: _merge_parts(p_parts),
    }
    return pd.DataFrame(rows), channels


def _fit_synthetic_suite(
    *,
    proxy_is_setpoint: bool = False,
    n_fit: int = 40,
    n_cal: int = 20,
    seed: int = 11,
) -> tuple[dict, NominalTimingParams, dict, float]:
    """Fit and calibrate an online suite on clean synthetic normal cycles for focused invariant tests."""
    cfg = _base_cfg()
    cfg["p4a_features"]["traj_min_bin_samples"] = 4
    cfg["online_p4a"]["min_bucket_samples_2d"] = 6
    cfg["online_p4a"]["min_bucket_samples_expanded"] = 8
    cfg["online_p4a"]["context"]["gmm_min_cluster_samples"] = 12
    cfg["online_p4a"]["context"]["gmm_min_cluster_p4a_cycles"] = 10
    cfg["online_p4a"]["recent"]["min_cycles"] = 3

    tz = ZoneInfo("Asia/Singapore")
    proxy_tag = TAG_PRESSURE_SETPOINT if proxy_is_setpoint else TAG_PRESSURE
    df_fit, ch_fit = _build_synthetic_series(
        start_dt=datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz),
        n_cycles=n_fit,
        anomalies={},
        proxy_is_setpoint=proxy_is_setpoint,
        seed=seed,
    )
    df_cal, ch_cal = _build_synthetic_series(
        start_dt=datetime(2026, 11, 15, 0, 0, 0, tzinfo=tz),
        n_cycles=n_cal,
        anomalies={},
        proxy_is_setpoint=proxy_is_setpoint,
        seed=seed + 1,
    )
    df_cal["meta_cycle_idx"] = df_cal["meta_cycle_idx"] + n_fit

    ft_t = ch_fit[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    ft_v = ch_fit[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
    fv_t = ch_fit[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    fv_v = ch_fit[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    fp_t = ch_fit[proxy_tag]["t_sec"].to_numpy(dtype=np.float64)
    fp_v = ch_fit[proxy_tag]["val"].to_numpy(dtype=np.float64)

    timing = fit_nominal_timing(
        df_fit["meta_t_cure_start"].to_numpy(dtype=np.float64),
        df_fit["meta_t_cure_end"].to_numpy(dtype=np.float64),
        fp_t,
        fp_v,
        fv_t,
        fv_v,
        cfg,
    )
    fit_traces = [
        extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), ft_t, ft_v, fv_t, fv_v, fp_t, fp_v, timing, cfg)
        for r in df_fit.itertuples(index=False)
    ]
    cap_tau = fit_online_p4a_cap_tau([extract_p4a_cycle_record(tr, ft_t, ft_v, cfg) for tr in fit_traces], cfg)
    fit_recs = [
        extract_online_p4a_record(
            tr, ft_t, ft_v, fv_t, fv_v, fp_t, fp_v, proxy_is_setpoint=proxy_is_setpoint, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        for tr in fit_traces
    ]

    ct_t = ch_cal[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    ct_v = ch_cal[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
    cv_t = ch_cal[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    cv_v = ch_cal[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    cp_t = ch_cal[proxy_tag]["t_sec"].to_numpy(dtype=np.float64)
    cp_v = ch_cal[proxy_tag]["val"].to_numpy(dtype=np.float64)
    cal_traces = [
        extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), ct_t, ct_v, cv_t, cv_v, cp_t, cp_v, timing, cfg)
        for r in df_cal.itertuples(index=False)
    ]
    cal_recs = [
        extract_online_p4a_record(
            tr, ct_t, ct_v, cv_t, cv_v, cp_t, cp_v, proxy_is_setpoint=proxy_is_setpoint, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        for tr in cal_traces
    ]
    frozen_suite, _, _, _, _ = fit_and_calibrate_online_suite(
        fit_recs, cal_recs, fit_traces, cal_traces, cp_t, cp_v, timing, cap_tau, cfg, seed=seed
    )
    return cfg, timing, frozen_suite, cap_tau


def _write_synthetic_cu308(
    root: Path,
    cfg: dict,
    *,
    cu308_offset_c: float = 0.0,
    cu308_extra_anomalies: dict[int, dict[str, float]] | None = None,
) -> None:
    """Write synthetic CU308 cycle index and channel cache under root."""
    tz = ZoneInfo("Asia/Singapore")
    df308_dev, ch308_dev = _build_synthetic_series(
        start_dt=datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz),
        n_cycles=46,
        anomalies={},
        proxy_is_setpoint=True,
        base_temp_c=59.0 + cu308_offset_c,
        seed=101,
    )
    an308 = {3: {"p4a_step_c": 10.0, "p4a_ramp_c": 8.0}}
    if cu308_extra_anomalies:
        an308.update(cu308_extra_anomalies)
    df308_eval, ch308_eval = _build_synthetic_series(
        start_dt=datetime(2026, 11, 10, 0, 0, 0, tzinfo=tz),
        n_cycles=12,
        anomalies=an308,
        normal_perturbations={5: {"p4a_ramp_c": -8.0}, 7: {"omit_bump": True}},
        proxy_is_setpoint=True,
        base_temp_c=59.0 + cu308_offset_c,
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
    cfg["splits"]["cu308"].update({"fit_count": 32, "cal_count": 14, "eval_count": 12})


def _write_synthetic_cu412(
    root: Path,
    cfg: dict,
    *,
    cu412_offset_c: float = 0.0,
) -> None:
    """Write synthetic CU412 features parquet and channel cache under root."""
    tz = ZoneInfo("Asia/Singapore")
    df412_fit, ch412_fit = _build_synthetic_series(
        start_dt=datetime(2026, 11, 5, 0, 0, 0, tzinfo=tz),
        n_cycles=32,
        anomalies={},
        proxy_is_setpoint=False,
        base_temp_c=54.0 + cu412_offset_c,
        seed=201,
    )
    df412_cal, ch412_cal = _build_synthetic_series(
        start_dt=datetime(2026, 11, 22, 0, 0, 0, tzinfo=tz),
        n_cycles=14,
        anomalies={},
        proxy_is_setpoint=False,
        base_temp_c=54.0 + cu412_offset_c,
        seed=202,
    )
    df412_pre, ch412_pre = _build_synthetic_series(
        start_dt=datetime(2026, 12, 2, 0, 0, 0, tzinfo=tz),
        n_cycles=7,
        anomalies={3: {"early_heat_c": 20.0, "p4a_step_c": 12.0, "p4a_ramp_c": 6.0}},
        proxy_is_setpoint=False,
        base_temp_c=54.0 + cu412_offset_c,
        seed=203,
    )
    df412_post, ch412_post = _build_synthetic_series(
        start_dt=datetime(2026, 12, 5, 0, 0, 0, tzinfo=tz),
        n_cycles=7,
        anomalies={4: {"p4a_step_c": 14.0, "p4a_ramp_c": 6.0}},
        normal_perturbations={i: {"temp_base": 46.0 + cu412_offset_c} for i in (0, 1, 2, 3, 5, 6)},
        proxy_is_setpoint=False,
        base_temp_c=54.0 + cu412_offset_c,
        seed=204,
    )
    df412_cal["meta_cycle_idx"] = df412_cal["meta_cycle_idx"] + len(df412_fit)
    df412_pre["meta_cycle_idx"] = df412_pre["meta_cycle_idx"] + len(df412_fit) + len(df412_cal)
    df412_post["meta_cycle_idx"] = df412_post["meta_cycle_idx"] + len(df412_fit) + len(df412_cal) + len(df412_pre)
    df412_cal["meta_barcode"] = [f"772000{i:05d}" for i in range(len(df412_cal))]
    df412_pre["meta_barcode"] = [f"773000{i:05d}" for i in range(len(df412_pre))]
    df412_post["meta_barcode"] = [f"774000{i:05d}" for i in range(len(df412_post))]
    df412 = pd.concat([df412_fit, df412_cal, df412_pre, df412_post], ignore_index=True)
    ch412 = {
        tag: pd.concat([ch412_fit[tag], ch412_cal[tag], ch412_pre[tag], ch412_post[tag]], ignore_index=True)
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


def _write_synthetic_dual_workspace(
    root: Path,
    cfg: dict,
    *,
    cu308_offset_c: float = 0.0,
    cu308_extra_anomalies: dict[int, dict[str, float]] | None = None,
) -> None:
    """Populate a temporary workspace with synthetic CU308 and CU412 caches and tables."""
    _write_synthetic_cu308(root, cfg, cu308_offset_c=cu308_offset_c, cu308_extra_anomalies=cu308_extra_anomalies)
    _write_synthetic_cu412(root, cfg)


class OnlineP4ATests(unittest.TestCase):
    """Test future truncation, machine isolation, held values, unknown regimes, non-assimilation, and calibration."""

    def test_fast_2d_pos_cone_md_matches_general_solver(self) -> None:
        """Exact closed-form 2D positive-cone MD matches general Gauss-Seidel solver to 1e-10."""
        cfg = _base_cfg()
        rng = np.random.default_rng(123)
        signs = np.array([1, 1], dtype=np.int64)
        for rho in (-0.85, -0.3, 0.0, 0.5, 0.9):
            cov = np.array([[1.2, rho * math.sqrt(1.2 * 0.8)], [rho * math.sqrt(1.2 * 0.8), 0.8]], dtype=np.float64)
            prec = np.linalg.inv(cov)
            z_mat = rng.normal(0.0, 3.0, size=(30, 2))
            ref = solve_positive_cone_md(z_mat, cov, signs)
            fast = np.array([_fast_pos_cone_md_single(z_mat[i], cov, prec, signs, cfg) for i in range(len(z_mat))])
            np.testing.assert_allclose(fast, ref, atol=1e-10, rtol=1e-10)

    def test_future_truncation_invariance(self) -> None:
        """Online decisions and scores at <= t_cut are bit-for-bit invariant to future truncation or +80 C spikes."""
        cfg, timing, frozen_suite, cap_tau = _fit_synthetic_suite(proxy_is_setpoint=False, seed=21)
        t0 = 1_800_000_000.0
        ch_base = _make_cycle_channels(
            t0,
            cure_dur=400.0,
            bump_offset_s=33.0,
            temp_base=54.0,
            proxy_is_setpoint=False,
            p4a_step_c=1.0,
            p4a_ramp_c=12.0,
            b_p4b_spike_c=0.0,
            rng=np.random.default_rng(77),
        )
        ch_corrupt_future = _make_cycle_channels(
            t0,
            cure_dur=400.0,
            bump_offset_s=33.0,
            temp_base=54.0,
            proxy_is_setpoint=False,
            p4a_step_c=1.0,
            p4a_ramp_c=12.0,
            b_p4b_spike_c=80.0,
            rng=np.random.default_rng(77),
        )

        tr_full = extract_causal_cycle_trace(
            500, t0, ch_base[TAG_TEMP][0], ch_base[TAG_TEMP][1],
            ch_base[TAG_VALVE][0], ch_base[TAG_VALVE][1],
            ch_base[TAG_PRESSURE][0], ch_base[TAG_PRESSURE][1], timing, cfg
        )
        rec_full = extract_online_p4a_record(
            tr_full, ch_base[TAG_TEMP][0], ch_base[TAG_TEMP][1],
            ch_base[TAG_VALVE][0], ch_base[TAG_VALVE][1],
            ch_base[TAG_PRESSURE][0], ch_base[TAG_PRESSURE][1],
            proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        self.assertGreaterEqual(len(rec_full.online_p4a_samples), 3)
        self.assertEqual(rec_full.b_p4b_intrusion_count, 0)

        # Also check B/P4B +80 C spike does not alter any P4A sample or score.
        tr_spike = extract_causal_cycle_trace(
            500, t0, ch_corrupt_future[TAG_TEMP][0], ch_corrupt_future[TAG_TEMP][1],
            ch_corrupt_future[TAG_VALVE][0], ch_corrupt_future[TAG_VALVE][1],
            ch_corrupt_future[TAG_PRESSURE][0], ch_corrupt_future[TAG_PRESSURE][1], timing, cfg
        )
        rec_spike = extract_online_p4a_record(
            tr_spike, ch_corrupt_future[TAG_TEMP][0], ch_corrupt_future[TAG_TEMP][1],
            ch_corrupt_future[TAG_VALVE][0], ch_corrupt_future[TAG_VALVE][1],
            ch_corrupt_future[TAG_PRESSURE][0], ch_corrupt_future[TAG_PRESSURE][1],
            proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        self.assertEqual(rec_spike.b_p4b_intrusion_count, 0)
        self.assertEqual(len(rec_spike.online_p4a_samples), len(rec_full.online_p4a_samples))

        global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
        cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
        cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
        recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}

        # Test strict truncation right after 1st sample and right after 2nd sample.
        for cut_k in (0, 1):
            t_cut = float(rec_full.online_p4a_samples[cut_k].t_sec)
            trunc = {}
            for tag, (tt, vv) in ch_base.items():
                m = tt <= t_cut
                trunc[tag] = (tt[m], vv[m])

            tr_t = extract_causal_cycle_trace(
                500, t0, trunc[TAG_TEMP][0], trunc[TAG_TEMP][1],
                trunc[TAG_VALVE][0], trunc[TAG_VALVE][1],
                trunc[TAG_PRESSURE][0], trunc[TAG_PRESSURE][1], timing, cfg
            )
            rec_t = extract_online_p4a_record(
                tr_t, trunc[TAG_TEMP][0], trunc[TAG_TEMP][1],
                trunc[TAG_VALVE][0], trunc[TAG_VALVE][1],
                trunc[TAG_PRESSURE][0], trunc[TAG_PRESSURE][1],
                proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
            )
            self.assertEqual(len(rec_t.online_p4a_samples), cut_k + 1)

            for grp in ("B", "C", "D", "E", "F"):
                thr = float(frozen_suite["p4a_calibration"][grp]["threshold"])
                kwargs: dict = {
                    "group": grp,
                    "method": grp,
                    "global_traj_ref": global_traj,
                    "global_bank": frozen_suite["global_bank_exp"] if grp == "C" else frozen_suite["global_bank_2d"],
                    "cfg": cfg,
                    "threshold": thr,
                    "allow_expanded_dim": grp == "C",
                }
                if grp in ("D", "F"):
                    kwargs.update(
                        {
                            "gmm_model": frozen_suite["gmm_model"],
                            "cluster_traj_refs": cl_trajs,
                            "cluster_banks": cl_banks,
                        }
                    )
                if grp == "E":
                    kwargs.update(
                        {
                            "context_scaler": frozen_suite["context_scaler"],
                            "recent_bank_global": frozen_suite["recent_bank_e"],
                            "recent_state": RecentConditionState(cfg, frozen_suite["cal_history_e"]),
                            "update_recent_state": False,
                        }
                    )
                if grp == "F":
                    kwargs.update(
                        {
                            "recent_bank_global": frozen_suite["recent_bank_f_global"],
                            "recent_banks_by_cluster": recent_banks_f_c,
                            "recent_state": RecentConditionState(cfg, frozen_suite["cal_history_f"]),
                            "two_tier_scales": frozen_suite["two_tier_scales_f"],
                            "update_recent_state": False,
                        }
                    )
                d_full = score_online_cycle(rec_full, **kwargs)
                d_trunc = score_online_cycle(rec_t, **kwargs)
                d_spike = score_online_cycle(rec_spike, **kwargs)

                self.assertEqual(d_full.regime_cluster, d_trunc.regime_cluster)
                self.assertEqual(d_full.regime_unknown, d_trunc.regime_unknown)
                for j in range(cut_k + 1):
                    self.assertAlmostEqual(
                        d_full.step_results[j].combined_step_score,
                        d_trunc.step_results[j].combined_step_score,
                        places=12,
                    )
                    self.assertAlmostEqual(
                        d_full.step_results[j].combined_step_score,
                        d_spike.step_results[j].combined_step_score,
                        places=12,
                    )
                # Alarm before or at t_cut must fire at the exact same timestamp in truncated & full streams.
                if d_full.alarm and d_full.first_alarm_t_sec is not None and d_full.first_alarm_t_sec <= t_cut:
                    self.assertTrue(d_trunc.alarm)
                    self.assertAlmostEqual(float(d_full.first_alarm_t_sec), float(d_trunc.first_alarm_t_sec), places=12)
                else:
                    self.assertFalse(d_trunc.alarm)

    def test_machine_isolation(self) -> None:
        """Perturbing either machine's inputs produces exact 0.0 diff on the other machine's full outputs."""
        with tempfile.TemporaryDirectory() as tmp_shared, tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r_shared, r1, r2 = Path(tmp_shared), Path(tmp1), Path(tmp2)
            cfg1, cfg2 = _base_cfg(), _base_cfg()
            for c in (cfg1, cfg2):
                c["inputs"]["segmentation_config"] = str(ROOT / "configs/segmentation.yaml")
                c["p4a_features"]["traj_min_bin_samples"] = 4
                c["online_p4a"]["min_bucket_samples_2d"] = 6
                c["online_p4a"]["min_bucket_samples_expanded"] = 8
                c["online_p4a"]["context"]["gmm_min_cluster_samples"] = 12
                c["online_p4a"]["context"]["gmm_min_cluster_p4a_cycles"] = 10
                c["online_p4a"]["recent"]["min_cycles"] = 3

            # Share identical CU412 files on disk (same cache generation) while perturbing CU308 (+45 C + extra leaks).
            _write_synthetic_cu412(r_shared, cfg1)
            shared_412_pq = str(r_shared / cfg1["inputs"]["cu412"]["features_parquet"])
            shared_412_cache = str(r_shared / cfg1["inputs"]["cu412"]["channels_cache"])
            for c in (cfg1, cfg2):
                c["inputs"]["cu412"]["features_parquet"] = shared_412_pq
                c["inputs"]["cu412"]["channels_cache"] = shared_412_cache

            _write_synthetic_cu308(r1, cfg1, cu308_offset_c=0.0)
            _write_synthetic_cu308(
                r2,
                cfg2,
                cu308_offset_c=45.0,
                cu308_extra_anomalies={1: {"p4a_step_c": 20.0}, 8: {"early_heat_c": 25.0}},
            )
            res1 = run_online_p4a_experiment(cfg1, r1)
            res2 = run_online_p4a_experiment(cfg2, r2)

            diff_meta = _max_nested_diff(res1["metadata"]["machines"]["CU412"], res2["metadata"]["machines"]["CU412"])
            self.assertEqual(diff_meta, 0.0)
            p4a_1 = [x for x in res1["comparison_p4a"] if x["machine"] == "CU412"]
            p4a_2 = [x for x in res2["comparison_p4a"] if x["machine"] == "CU412"]
            self.assertEqual(_max_nested_diff(p4a_1, p4a_2), 0.0)
            jnt_1 = [x for x in res1["comparison_joint"] if x["machine"] == "CU412"]
            jnt_2 = [x for x in res2["comparison_joint"] if x["machine"] == "CU412"]
            self.assertEqual(_max_nested_diff(jnt_1, jnt_2), 0.0)

            # Symmetric check: share identical CU308 files while perturbing CU412 (+35 C).
            cfg3 = copy.deepcopy(cfg1)
            cfg3["inputs"]["cu308"]["cycle_index_parquet"] = str(r1 / cfg1["inputs"]["cu308"]["cycle_index_parquet"])
            cfg3["inputs"]["cu308"]["channels_cache"] = str(r1 / cfg1["inputs"]["cu308"]["channels_cache"])
            cfg3["inputs"]["cu412"]["features_parquet"] = "data/processed/cu412_wide_features.parquet"
            cfg3["inputs"]["cu412"]["channels_cache"] = "data/interim/channels_cache"
            with tempfile.TemporaryDirectory() as tmp3:
                r3 = Path(tmp3)
                _write_synthetic_cu412(r3, cfg3, cu412_offset_c=35.0)
                res3 = run_online_p4a_experiment(cfg3, r3)
                self.assertEqual(
                    _max_nested_diff(res1["metadata"]["machines"]["CU308"], res3["metadata"]["machines"]["CU308"]),
                    0.0,
                )

    def test_held_value_never_repeat_confirms(self) -> None:
        """A weak signal held via ZOH, duplicate timestamp, or dt < min_span never confirms; new point >=5s does."""
        cfg, timing, frozen_suite, cap_tau = _fit_synthetic_suite(proxy_is_setpoint=False, seed=31)
        global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
        cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
        cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
        recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}
        thr_f = float(frozen_suite["p4a_calibration"]["F"]["threshold"])
        scales_f = frozen_suite["two_tier_scales_f"]

        # Choose a weak warming amplitude strictly between weak threshold and strong threshold.
        # Place both samples inside progress bin 1 ([12, 24)s relative to t_dep = t0 + 403s).
        t0 = 1_800_050_000.0
        weak_delta = None
        for cand in np.linspace(0.5, 10.0, 191):
            ch_probe = _make_cycle_channels(
                t0,
                temp_base=54.0,
                custom_p4a_temp_offsets=[(16.0, float(cand))],
                rng=np.random.default_rng(1),
            )
            tr_p = extract_causal_cycle_trace(
                1, t0, ch_probe[TAG_TEMP][0], ch_probe[TAG_TEMP][1],
                ch_probe[TAG_VALVE][0], ch_probe[TAG_VALVE][1],
                ch_probe[TAG_PRESSURE][0], ch_probe[TAG_PRESSURE][1], timing, cfg
            )
            rec_p = extract_online_p4a_record(
                tr_p, ch_probe[TAG_TEMP][0], ch_probe[TAG_TEMP][1],
                ch_probe[TAG_VALVE][0], ch_probe[TAG_VALVE][1],
                ch_probe[TAG_PRESSURE][0], ch_probe[TAG_PRESSURE][1],
                proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
            )
            dec_p = score_online_cycle(
                rec_p,
                group="F",
                method="F_online_full",
                global_traj_ref=global_traj,
                global_bank=frozen_suite["global_bank_2d"],
                cfg=cfg,
                threshold=thr_f,
                gmm_model=frozen_suite["gmm_model"],
                cluster_traj_refs=cl_trajs,
                cluster_banks=cl_banks,
                recent_bank_global=frozen_suite["recent_bank_f_global"],
                recent_banks_by_cluster=recent_banks_f_c,
                recent_state=RecentConditionState(cfg, frozen_suite["cal_history_f"]),
                two_tier_scales=scales_f,
                update_recent_state=False,
            )
            if (not dec_p.alarm) and dec_p.unconfirmed_weak_signal:
                ch_probe2 = _make_cycle_channels(
                    t0,
                    temp_base=54.0,
                    custom_p4a_temp_offsets=[(16.0, float(cand)), (23.0, float(cand))],
                    rng=np.random.default_rng(1),
                )
                tr_p2 = extract_causal_cycle_trace(
                    1, t0, ch_probe2[TAG_TEMP][0], ch_probe2[TAG_TEMP][1],
                    ch_probe2[TAG_VALVE][0], ch_probe2[TAG_VALVE][1],
                    ch_probe2[TAG_PRESSURE][0], ch_probe2[TAG_PRESSURE][1], timing, cfg
                )
                rec_p2 = extract_online_p4a_record(
                    tr_p2, ch_probe2[TAG_TEMP][0], ch_probe2[TAG_TEMP][1],
                    ch_probe2[TAG_VALVE][0], ch_probe2[TAG_VALVE][1],
                    ch_probe2[TAG_PRESSURE][0], ch_probe2[TAG_PRESSURE][1],
                    proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
                )
                dec_p2 = score_online_cycle(
                    rec_p2,
                    group="F",
                    method="F_online_full",
                    global_traj_ref=global_traj,
                    global_bank=frozen_suite["global_bank_2d"],
                    cfg=cfg,
                    threshold=thr_f,
                    gmm_model=frozen_suite["gmm_model"],
                    cluster_traj_refs=cl_trajs,
                    cluster_banks=cl_banks,
                    recent_bank_global=frozen_suite["recent_bank_f_global"],
                    recent_banks_by_cluster=recent_banks_f_c,
                    recent_state=RecentConditionState(cfg, frozen_suite["cal_history_f"]),
                    two_tier_scales=scales_f,
                    update_recent_state=False,
                )
                if dec_p2.alarm and dec_p2.samples_until_alarm == 2 and "local_persist" in dec_p2.trigger_signal:
                    weak_delta = float(cand)
                    break

        self.assertIsNotNone(weak_delta, "Expected a weak-signal band strictly between persist and strong thresholds")
        assert weak_delta is not None

        def _score_f(rec: OnlineP4ACycleRecord) -> object:
            return score_online_cycle(
                rec,
                group="F",
                method="F_online_full",
                global_traj_ref=global_traj,
                global_bank=frozen_suite["global_bank_2d"],
                cfg=cfg,
                threshold=thr_f,
                gmm_model=frozen_suite["gmm_model"],
                cluster_traj_refs=cl_trajs,
                cluster_banks=cl_banks,
                recent_bank_global=frozen_suite["recent_bank_f_global"],
                recent_banks_by_cluster=recent_banks_f_c,
                recent_state=RecentConditionState(cfg, frozen_suite["cal_history_f"]),
                two_tier_scales=scales_f,
                update_recent_state=False,
            )

        # (a) Single fresh weak sample at tau=16s (held by ZOH across remaining P4A) -> NO alarm, review pending.
        ch_one = _make_cycle_channels(t0, temp_base=54.0, custom_p4a_temp_offsets=[(16.0, weak_delta)], rng=np.random.default_rng(1))
        tr_one = extract_causal_cycle_trace(
            2, t0, ch_one[TAG_TEMP][0], ch_one[TAG_TEMP][1],
            ch_one[TAG_VALVE][0], ch_one[TAG_VALVE][1],
            ch_one[TAG_PRESSURE][0], ch_one[TAG_PRESSURE][1], timing, cfg
        )
        rec_one = extract_online_p4a_record(
            tr_one, ch_one[TAG_TEMP][0], ch_one[TAG_TEMP][1],
            ch_one[TAG_VALVE][0], ch_one[TAG_VALVE][1],
            ch_one[TAG_PRESSURE][0], ch_one[TAG_PRESSURE][1],
            proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        dec_one = _score_f(rec_one)
        self.assertFalse(dec_one.alarm)
        self.assertTrue(dec_one.unconfirmed_weak_signal)
        self.assertTrue(dec_one.review_flag)

        # (b) Duplicate timestamp injected directly into record -> deduplicated, still NO alarm!
        s0 = rec_one.online_p4a_samples[0]
        rec_dup = OnlineP4ACycleRecord(**{**rec_one.__dict__, "online_p4a_samples": (s0, s0, s0)})
        dec_dup = _score_f(rec_dup)
        self.assertFalse(dec_dup.alarm)
        self.assertEqual(dec_dup.n_p4a_samples, 1)

        # (c) Second sample only 2.0s later (< min_confirm_span_s = 5.0s) -> NO confirmation!
        ch_short = _make_cycle_channels(
            t0, temp_base=54.0, custom_p4a_temp_offsets=[(16.0, weak_delta), (18.0, weak_delta)], rng=np.random.default_rng(1)
        )
        tr_short = extract_causal_cycle_trace(
            3, t0, ch_short[TAG_TEMP][0], ch_short[TAG_TEMP][1],
            ch_short[TAG_VALVE][0], ch_short[TAG_VALVE][1],
            ch_short[TAG_PRESSURE][0], ch_short[TAG_PRESSURE][1], timing, cfg
        )
        rec_short = extract_online_p4a_record(
            tr_short, ch_short[TAG_TEMP][0], ch_short[TAG_TEMP][1],
            ch_short[TAG_VALVE][0], ch_short[TAG_VALVE][1],
            ch_short[TAG_PRESSURE][0], ch_short[TAG_PRESSURE][1],
            proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        dec_short = _score_f(rec_short)
        self.assertFalse(dec_short.alarm)
        self.assertTrue(dec_short.unconfirmed_weak_signal)

        # (d) Independent second fresh sample 7.0s later (>= 5.0s) -> confirms cleanly at sample #2!
        ch_conf = _make_cycle_channels(
            t0, temp_base=54.0, custom_p4a_temp_offsets=[(16.0, weak_delta), (23.0, weak_delta)], rng=np.random.default_rng(1)
        )
        tr_conf = extract_causal_cycle_trace(
            4, t0, ch_conf[TAG_TEMP][0], ch_conf[TAG_TEMP][1],
            ch_conf[TAG_VALVE][0], ch_conf[TAG_VALVE][1],
            ch_conf[TAG_PRESSURE][0], ch_conf[TAG_PRESSURE][1], timing, cfg
        )
        rec_conf = extract_online_p4a_record(
            tr_conf, ch_conf[TAG_TEMP][0], ch_conf[TAG_TEMP][1],
            ch_conf[TAG_VALVE][0], ch_conf[TAG_VALVE][1],
            ch_conf[TAG_PRESSURE][0], ch_conf[TAG_PRESSURE][1],
            proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
        )
        dec_conf = _score_f(rec_conf)
        self.assertTrue(dec_conf.alarm)
        self.assertEqual(dec_conf.samples_until_alarm, 2)
        self.assertAlmostEqual(
            float(dec_conf.first_alarm_rel_dep_s), float(rec_conf.online_p4a_samples[1].rel_s), places=6
        )
        self.assertIn("local_persist", dec_conf.trigger_signal)

    def test_unknown_regime_prompts_review_and_never_masks_strong_leak(self) -> None:
        """Unfamiliar regime alone never alarms; strong leak in unfamiliar regime fires on sample #1 with both flags."""
        cfg, timing, frozen_suite, cap_tau = _fit_synthetic_suite(proxy_is_setpoint=True, seed=41)
        global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
        cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
        cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
        recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}
        thr_f = float(frozen_suite["p4a_calibration"]["F"]["threshold"])
        scales_f = frozen_suite["two_tier_scales_f"]

        def _eval_case(temp_base: float, mid_p: float, p4a_step: float) -> object:
            t0 = 1_800_100_000.0
            ch = _make_cycle_channels(
                t0,
                temp_base=temp_base,
                proxy_is_setpoint=True,
                mid_pressure_bar=mid_p,
                p4a_step_c=p4a_step,
                rng=np.random.default_rng(3),
            )
            tr = extract_causal_cycle_trace(
                9, t0, ch[TAG_TEMP][0], ch[TAG_TEMP][1],
                ch[TAG_VALVE][0], ch[TAG_VALVE][1],
                ch[TAG_PRESSURE_SETPOINT][0], ch[TAG_PRESSURE_SETPOINT][1], timing, cfg
            )
            rec = extract_online_p4a_record(
                tr, ch[TAG_TEMP][0], ch[TAG_TEMP][1],
                ch[TAG_VALVE][0], ch[TAG_VALVE][1],
                ch[TAG_PRESSURE_SETPOINT][0], ch[TAG_PRESSURE_SETPOINT][1],
                proxy_is_setpoint=True, online_p4a_cap_tau_s=cap_tau, cfg=cfg
            )
            return score_online_cycle(
                rec,
                group="F",
                method="F_online_full",
                global_traj_ref=global_traj,
                global_bank=frozen_suite["global_bank_2d"],
                cfg=cfg,
                threshold=thr_f,
                gmm_model=frozen_suite["gmm_model"],
                cluster_traj_refs=cl_trajs,
                cluster_banks=cl_banks,
                recent_bank_global=frozen_suite["recent_bank_f_global"],
                recent_banks_by_cluster=recent_banks_f_c,
                recent_state=RecentConditionState(cfg, frozen_suite["cal_history_f"]),
                two_tier_scales=scales_f,
                update_recent_state=False,
            )

        # (a) Unfamiliar temperature level (78 C vs fit 59 C) with flat P4A -> review ONLY, no leak alarm.
        dec_benign = _eval_case(temp_base=78.0, mid_p=12.1, p4a_step=0.0)
        self.assertTrue(dec_benign.regime_unknown)
        self.assertTrue(dec_benign.review_flag)
        self.assertFalse(dec_benign.alarm)

        # (b) Unfamiliar temperature level WITH strong +16 C P4A step -> BOTH leak alarm on sample #1 AND regime_unknown!
        dec_leak = _eval_case(temp_base=78.0, mid_p=12.1, p4a_step=16.0)
        self.assertTrue(dec_leak.regime_unknown)
        self.assertTrue(dec_leak.review_flag)
        self.assertTrue(dec_leak.alarm)
        self.assertEqual(dec_leak.samples_until_alarm, 1)

        # (c) CU308 constant pressure setpoint shift (12.1 -> 15.5 bar) -> process context shift triggers review only.
        dec_sp_benign = _eval_case(temp_base=59.0, mid_p=15.5, p4a_step=0.0)
        self.assertTrue(dec_sp_benign.regime_unknown)
        self.assertIn("process_param_shift", dec_sp_benign.regime_reason)
        self.assertFalse(dec_sp_benign.alarm)

        dec_sp_leak = _eval_case(temp_base=59.0, mid_p=15.5, p4a_step=16.0)
        self.assertTrue(dec_sp_leak.regime_unknown)
        self.assertTrue(dec_sp_leak.alarm)
        self.assertEqual(dec_sp_leak.samples_until_alarm, 1)

    def test_consecutive_anomalies_never_auto_promote(self) -> None:
        """Ten consecutive strong leaks must all alarm without assimilating; unfamiliar streaks register pending only."""
        cfg, timing, frozen_suite, cap_tau = _fit_synthetic_suite(proxy_is_setpoint=False, seed=51)
        tz = ZoneInfo("Asia/Singapore")
        df_seq, ch_seq = _build_synthetic_series(
            start_dt=datetime(2026, 12, 1, 0, 0, 0, tzinfo=tz),
            n_cycles=10,
            anomalies={i: {"p4a_step_c": 12.0, "p4a_ramp_c": 6.0} for i in range(10)},
            proxy_is_setpoint=False,
            seed=52,
        )
        t_t = ch_seq[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
        t_v = ch_seq[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
        v_t = ch_seq[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        v_v = ch_seq[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        p_t = ch_seq[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
        p_v = ch_seq[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)

        traces = [
            extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), t_t, t_v, v_t, v_v, p_t, p_v, timing, cfg)
            for r in df_seq.itertuples(index=False)
        ]
        recs = [
            extract_online_p4a_record(
                tr, t_t, t_v, v_t, v_v, p_t, p_v, proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
            )
            for tr in traces
        ]

        # Replay without passing ANY labels; verify ALL 10 consecutive leak cycles alarm in both E and F.
        eval_p4a, _, _, pending = replay_online_suite(recs, traces, p_t, p_v, timing, frozen_suite, cfg)
        for grp in ("E", "F"):
            decs = eval_p4a[grp]
            self.assertEqual(sum(1 for d in decs if d.alarm), 10, f"Group {grp} assimilated consecutive leaks")
            self.assertGreaterEqual(len(pending[grp]), 1)
            pr = pending[grp][0]
            self.assertEqual(pr.n_cycles, 10)
            self.assertFalse(pr.auto_promoted)
            self.assertTrue(pr.requires_process_change_record)
            self.assertTrue(pr.requires_independent_leak_check)
            self.assertEqual(pr.status, "pending_verification")

        # Separately test 6 consecutive shifted-regime benign cycles in Group F -> never admitted, pending registered!
        df_shift, ch_shift = _build_synthetic_series(
            start_dt=datetime(2026, 12, 2, 0, 0, 0, tzinfo=tz),
            n_cycles=6,
            anomalies={},
            normal_perturbations={i: {"temp_base": 76.0} for i in range(6)},
            proxy_is_setpoint=False,
            seed=53,
        )
        st_t = ch_shift[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
        st_v = ch_shift[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
        sv_t = ch_shift[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        sv_v = ch_shift[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        sp_t = ch_shift[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
        sp_v = ch_shift[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
        s_traces = [
            extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), st_t, st_v, sv_t, sv_v, sp_t, sp_v, timing, cfg)
            for r in df_shift.itertuples(index=False)
        ]
        s_recs = [
            extract_online_p4a_record(
                tr, st_t, st_v, sv_t, sv_v, sp_t, sp_v, proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg
            )
            for tr in s_traces
        ]
        init_buf_len = len(frozen_suite["cal_history_f"])
        state_f = RecentConditionState(cfg, frozen_suite["cal_history_f"])
        global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
        cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
        cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
        recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}
        for r in s_recs:
            d = score_online_cycle(
                r,
                group="F",
                method="F_online_full",
                global_traj_ref=global_traj,
                global_bank=frozen_suite["global_bank_2d"],
                cfg=cfg,
                threshold=float(frozen_suite["p4a_calibration"]["F"]["threshold"]),
                gmm_model=frozen_suite["gmm_model"],
                cluster_traj_refs=cl_trajs,
                cluster_banks=cl_banks,
                recent_bank_global=frozen_suite["recent_bank_f_global"],
                recent_banks_by_cluster=recent_banks_f_c,
                recent_state=state_f,
                two_tier_scales=frozen_suite["two_tier_scales_f"],
                update_recent_state=True,
            )
            self.assertTrue(d.regime_unknown)
            self.assertFalse(d.alarm)
        self.assertEqual(len(state_f.entries), init_buf_len)
        pend_shift = state_f.get_pending_regimes()
        self.assertEqual(len(pend_shift), 1)
        self.assertEqual(pend_shift[0].n_cycles, 6)
        self.assertFalse(pend_shift[0].auto_promoted)

    def test_whole_cycle_calibration_and_joint_early_calibration(self) -> None:
        """Whole-cycle cal thresholds equal exact order statistics across all steps/branches and unscorable cycles never alarm."""
        cfg = _base_cfg()
        cfg["p4a_features"]["traj_min_bin_samples"] = 4
        cfg["online_p4a"]["min_bucket_samples_2d"] = 6
        cfg["online_p4a"]["min_bucket_samples_expanded"] = 8
        cfg["online_p4a"]["context"]["gmm_min_cluster_samples"] = 12
        cfg["online_p4a"]["context"]["gmm_min_cluster_p4a_cycles"] = 10
        cfg["online_p4a"]["recent"]["min_cycles"] = 3
        cfg["calibration"]["branch_order_stat_quantile"] = 0.90
        cfg["calibration"]["joint_order_stat_quantile"] = 0.90

        tz = ZoneInfo("Asia/Singapore")
        df_fit, ch_fit = _build_synthetic_series(
            start_dt=datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz), n_cycles=40, anomalies={}, proxy_is_setpoint=False, seed=61
        )
        df_cal, ch_cal = _build_synthetic_series(
            start_dt=datetime(2026, 11, 15, 0, 0, 0, tzinfo=tz), n_cycles=20, anomalies={}, proxy_is_setpoint=False, seed=62
        )
        df_cal["meta_cycle_idx"] = df_cal["meta_cycle_idx"] + 40

        ft_t = ch_fit[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
        ft_v = ch_fit[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
        fv_t = ch_fit[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        fv_v = ch_fit[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        fp_t = ch_fit[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
        fp_v = ch_fit[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
        timing = fit_nominal_timing(
            df_fit["meta_t_cure_start"].to_numpy(dtype=np.float64),
            df_fit["meta_t_cure_end"].to_numpy(dtype=np.float64),
            fp_t, fp_v, fv_t, fv_v, cfg
        )
        fit_traces = [
            extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), ft_t, ft_v, fv_t, fv_v, fp_t, fp_v, timing, cfg)
            for r in df_fit.itertuples(index=False)
        ]
        cap_tau = fit_online_p4a_cap_tau([extract_p4a_cycle_record(tr, ft_t, ft_v, cfg) for tr in fit_traces], cfg)
        fit_recs = [
            extract_online_p4a_record(tr, ft_t, ft_v, fv_t, fv_v, fp_t, fp_v, proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg)
            for tr in fit_traces
        ]

        ct_t = ch_cal[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
        ct_v = ch_cal[TAG_TEMP]["val"].to_numpy(dtype=np.float64)
        cv_t = ch_cal[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
        cv_v = ch_cal[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
        cp_t = ch_cal[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
        cp_v = ch_cal[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
        cal_traces = [
            extract_causal_cycle_trace(int(r.meta_cycle_idx), float(r.meta_t_cure_start), ct_t, ct_v, cv_t, cv_v, cp_t, cp_v, timing, cfg)
            for r in df_cal.itertuples(index=False)
        ]
        cal_recs = [
            extract_online_p4a_record(tr, ct_t, ct_v, cv_t, cv_v, cp_t, cp_v, proxy_is_setpoint=False, online_p4a_cap_tau_s=cap_tau, cfg=cfg)
            for tr in cal_traces
        ]

        # Append one unscorable record (zero P4A samples) to verify it never enters cal denominator or alarms.
        unsc_rec = OnlineP4ACycleRecord(
            **{
                **cal_recs[-1].__dict__,
                "cycle_idx": 999,
                "online_p4a_samples": (),
                "unscorable_online_reason": "zero_p4a_fresh_samples",
            }
        )
        cal_recs_plus = cal_recs + [unsc_rec]
        cal_traces_plus = cal_traces + [cal_traces[-1]]

        frozen_suite, cal_p4a, cal_joint, _, _ = fit_and_calibrate_online_suite(
            fit_recs, cal_recs_plus, fit_traces, cal_traces_plus, cp_t, cp_v, timing, cap_tau, cfg, seed=61
        )
        for grp in ("B", "C", "D", "E", "F"):
            decs = cal_p4a[grp]
            self.assertFalse(decs[-1].scorable)
            self.assertFalse(decs[-1].alarm)
            self.assertTrue(math.isnan(decs[-1].cycle_score))

            cal_info = frozen_suite["p4a_calibration"][grp]
            sc_scores = [d.cycle_score for d in decs if d.scorable]
            self.assertEqual(int(cal_info["cal_scorable_n"]), len(sc_scores))
            exp_thr, exp_rank, _ = calibrate_order_stat_threshold(sc_scores, 0.90)
            self.assertEqual(int(cal_info["cal_rank"]), exp_rank)
            if grp in ("B", "C", "D"):
                self.assertAlmostEqual(float(cal_info["threshold"]), exp_thr, places=9)
            fp_cnt = sum(1 for d in decs if d.alarm)
            self.assertLessEqual(fp_cnt, len(sc_scores) - exp_rank + (1 if grp in ("E", "F") else 0))

            # Joint calibration uses its own order statistic on whole-cycle joint max.
            j_info = frozen_suite["joint_calibration"][grp]
            j_decs = cal_joint[grp]
            j_fp = sum(1 for d in j_decs if d.alarm)
            self.assertLessEqual(j_fp, int(j_info["cal_scorable_n"]) - int(j_info["cal_rank"]) + 1)

    def test_end_to_end_synthetic_online_p4a_pipeline(self) -> None:
        """Full dual-machine synthetic run exports all artifacts, passes privacy/invariance, and detects earlier than A."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _base_cfg()
            cfg["inputs"]["segmentation_config"] = str(ROOT / "configs/segmentation.yaml")
            cfg["p4a_features"]["traj_min_bin_samples"] = 4
            cfg["online_p4a"]["min_bucket_samples_2d"] = 6
            cfg["online_p4a"]["min_bucket_samples_expanded"] = 8
            cfg["online_p4a"]["context"]["gmm_min_cluster_samples"] = 12
            cfg["online_p4a"]["context"]["gmm_min_cluster_p4a_cycles"] = 10
            cfg["online_p4a"]["recent"]["min_cycles"] = 3
            _write_synthetic_dual_workspace(root, cfg)

            res = run_online_p4a_experiment(cfg, root)
            out_dir = Path(res["output_dir"])
            for fname in (
                "comparison_p4a.csv",
                "comparison_joint.csv",
                "events_p4a.csv",
                "events_joint.csv",
                "false_alarm_diagnosis_crosstab.csv",
                "false_alarm_diagnosis_details.csv",
                "false_alarms_online.csv",
                "regime_review_coverage.csv",
                "pending_regimes.csv",
                "config_snapshot.yaml",
                "run_metadata.json",
                "verify.log",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")

            meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["privacy_scan"]["barcode_file_hits"], 0)
            self.assertEqual(meta["privacy_scan"]["xlsx_filename_file_hits"], 0)
            for wc in ("CU308", "CU412"):
                self.assertEqual(meta["machines"][wc]["group_a_features"], ["mean_rise_c", "traj_abs_dev_max_c"])
                self.assertEqual(
                    meta["machines"][wc]["online_base_2d_features"], ["mean_rise_c", "traj_delta_dev_max_c"]
                )
                self.assertEqual(meta["machines"][wc]["group_a_p4a_md_parity_max_abs_diff"], 0.0)
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["eval_perturbation_max_abs_diff"], 0.0)
                self.assertEqual(meta["machines"][wc]["anti_leakage"]["future_truncation_spotcheck_max_abs_diff"], 0.0)
                self.assertEqual(meta["machines"][wc]["intrusions"]["eval"]["b_p4b_intrusions"], 0)

            # Group B-F detect synthetic P4A leaks strictly earlier than Group A (sec_before_p4a_end > 0).
            ev_p4a = pd.read_csv(out_dir / "events_p4a.csv")
            ev308_a = ev_p4a[(ev_p4a["machine"] == "CU308") & (ev_p4a["group"] == "A")].iloc[0]
            ev308_f = ev_p4a[(ev_p4a["machine"] == "CU308") & (ev_p4a["group"] == "F")].iloc[0]
            self.assertEqual(int(ev308_a["hit"]), 1)
            self.assertEqual(int(ev308_f["hit"]), 1)
            self.assertAlmostEqual(float(ev308_a["sec_before_p4a_end"]), 0.0, places=3)
            self.assertGreater(float(ev308_f["sec_before_p4a_end"]), 5.0)

            # Cross-tab sums match scorable counts on every row.
            ct = pd.read_csv(out_dir / "false_alarm_diagnosis_crosstab.csv")
            for row in ct.itertuples(index=False):
                cell_sum = (
                    int(row.cell_pre_norm_rise_norm)
                    + int(row.cell_pre_norm_rise_abn)
                    + int(row.cell_pre_dev_rise_norm)
                    + int(row.cell_pre_dev_rise_abn)
                )
                self.assertEqual(cell_sum, int(row.scorable_n))
                self.assertEqual(int(row.scorable_n) + int(row.unscorable_n), int(row.total_cycles))

            # CU412 post-Dec-4 temperature shift should be flagged as regime_unknown in Group F.
            rc = pd.read_csv(out_dir / "regime_review_coverage.csv")
            rc412_post = rc[(rc["machine"] == "CU412") & (rc["group"] == "F") & (rc["period"] == "post_dec04")].iloc[0]
            self.assertGreater(int(rc412_post["regime_unknown_n"]), 0)


if __name__ == "__main__":
    unittest.main()
