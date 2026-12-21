"""Phase 4 Round 2 (E2/E3) causal residual feature engineering, regression, and CUSUM.

Implements strictly causal per-observation feature extraction from ``CAUSAL_OBS_COLUMNS``,
stage-progress historical median baselines, Ridge linear response predictors with
time-blocked validation, directional residual scaling, intra-cycle one-sided CUSUM
with stage/gap resets, and supplementary cross-cycle CUSUM with identity/stop breaks.

Module Dependency Rule
----------------------
Imports shared data structures and contracts strictly from
``capsule_leak_pred.features.joint_inputs`` and ``capsule_leak_pred.evaluation.replay_v2``.
Uses only NumPy, Pandas, PyYAML, and Python standard library (no sklearn/scipy).
"""

from __future__ import annotations

import bisect
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.replay_v2 import CAUSAL_OBS_COLUMNS, ReplayInputV2

LOGGER = logging.getLogger(__name__)

STAGE_NAMES: tuple[str, ...] = ("P0", "P1", "P2A", "P2B", "P3A", "P3B", "P4A", "B_P4B")
STAGE_TO_CODE: dict[str, int] = {name: idx for idx, name in enumerate(STAGE_NAMES)}

TEMP_STAGES: tuple[str, ...] = ("P2A", "P2B", "P3A", "P3B", "P4A")
PRESSURE_HOLD_STAGES: tuple[str, ...] = ("P2A", "P2B", "P3B")
VALVE_HOLD_STAGES: tuple[str, ...] = ("P2A", "P2B", "P3B")
TP_STAGES: tuple[str, ...] = ("P3A", "P4A")

RESIDUAL_FAMILY_STAGES: dict[str, tuple[str, ...]] = {
    "temp": TEMP_STAGES,
    "pressure": PRESSURE_HOLD_STAGES,
    "valve": VALVE_HOLD_STAGES,
    "tp_pprog": TP_STAGES,
    "tp_time": TP_STAGES,
}


@dataclass(frozen=True)
class CausalResidualSeries:
    """Observation-level causal arrays aligned in strict processing order (no target self-input)."""

    n_cycles: int
    n_rows: int
    cycle_idx_by_pos: np.ndarray  # (N,) int64
    cycle_pos: np.ndarray  # (M,) int64
    cycle_idx: np.ndarray  # (M,) int64
    obs_time_s: np.ndarray  # (M,) float64
    arrival_time_s: np.ndarray  # (M,) float64
    rel_start_s: np.ndarray  # (M,) float64
    rel_t0_s: np.ndarray  # (M,) float64
    stage: np.ndarray  # (M,) object
    stage_code: np.ndarray  # (M,) int64
    stage_elapsed_s: np.ndarray  # (M,) float64
    stage_progress: np.ndarray  # (M,) float64
    before_unload: np.ndarray  # (M,) bool
    late_gate_ok: np.ndarray  # (M,) bool
    temp_c: np.ndarray  # (M,) float64
    temp_valid: np.ndarray  # (M,) bool
    temp_fresh: np.ndarray  # (M,) bool
    pressure_bar: np.ndarray  # (M,) float64
    pressure_valid: np.ndarray  # (M,) bool
    pressure_fresh: np.ndarray  # (M,) bool
    valve_pct: np.ndarray  # (M,) float64
    valve_valid: np.ndarray  # (M,) bool
    valve_fresh: np.ndarray  # (M,) bool
    p0_init_temp_c: np.ndarray  # (M,) float64
    p0_restart_flag: np.ndarray  # (M,) float64
    pre_stage_temp_c: np.ndarray  # (M,) float64
    pre_stage_slope_c: np.ndarray  # (M,) float64
    pre_stage_press_bar: np.ndarray  # (M,) float64
    prev_temp_c: np.ndarray  # (M,) float64
    dt_temp_s: np.ndarray  # (M,) float64
    prev_temp_valid: np.ndarray  # (M,) bool
    dt_temp_fresh_s: np.ndarray  # (M,) float64
    prev_pressure_bar: np.ndarray  # (M,) float64
    dt_pressure_s: np.ndarray  # (M,) float64
    prev_pressure_valid: np.ndarray  # (M,) bool
    dt_pressure_fresh_s: np.ndarray  # (M,) float64
    prev_valve_pct: np.ndarray  # (M,) float64
    dt_valve_s: np.ndarray  # (M,) float64
    prev_valve_valid: np.ndarray  # (M,) bool
    dt_valve_fresh_s: np.ndarray  # (M,) float64
    has_out_of_order_arrivals: bool = False
    out_of_order_cycle_count: int = 0


@dataclass(frozen=True)
class LinearHeadParams:
    """Frozen Ridge linear model parameters on standardized covariates."""

    feature_names: tuple[str, ...]
    active_mask: np.ndarray  # (D,) bool
    x_mean: np.ndarray  # (D_act,) float64
    x_std: np.ndarray  # (D_act,) float64
    y_bias: float
    weights: np.ndarray  # (D_act,) float64
    fit_rows: int


@dataclass(frozen=True)
class StageResidualModelParams:
    """Frozen fit-fold parameters for one (residual_family, stage) predictor and directional scales."""

    family: str
    stage: str
    active: bool
    status: str  # "ok" | "not_applicable" | "insufficient_samples" | "degenerate"
    reason: str
    predictor_mode: str  # "ridge" | "median_baseline"
    bin_edges: np.ndarray  # (n_bins + 1,) float64
    bin_medians: np.ndarray  # (n_bins,) float64
    global_median: float
    time_scale_s: float
    primary_head: LinearHeadParams | None = None
    nolag_head: LinearHeadParams | None = None
    valve_covariate_active: bool = False
    resid_center: float = 0.0
    scale_pos: float = 0.25
    scale_neg: float = 0.25
    scale_pos_late: float = 0.25
    scale_neg_late: float = 0.25
    resid_center_late: float = 0.0
    fit_cycle_n: int = 0
    fit_row_n: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageResidualResult:
    """Evaluated per-observation residuals and eligibility masks for one stage model."""

    scorable_mask: np.ndarray  # (M,) bool
    predicted: np.ndarray  # (M,) float64
    baseline_pred: np.ndarray  # (M,) float64
    signed_resid: np.ndarray  # (M,) float64 (anomaly-oriented sign before directional split)
    z_pos: np.ndarray  # (M,) float64 (forward/positive direction standardized residual)
    z_neg: np.ndarray  # (M,) float64 (opposite/negative direction standardized residual)
    cusum_gap_dt: np.ndarray  # (M,) float64
    unscorable_reason: np.ndarray  # (M,) object


def _finite_median_val(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.median(fin)) if fin.size > 0 else float("nan")


def _finite_mean_val(arr: np.ndarray) -> float:
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else float("nan")


def _lookup_progress_curve(vals: np.ndarray, edges: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Lookup 1D binned curve cleanly on finite inputs, preserving NaNs."""
    n_bins = int(medians.size)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    if n_bins == 0:
        return out
    ok = np.isfinite(vals)
    if not np.any(ok):
        return out
    ix = np.clip(np.digitize(vals[ok], edges) - 1, 0, n_bins - 1)
    out[ok] = medians[ix]
    return out


def _fit_binned_median_curve(
    progress: np.ndarray,
    values: np.ndarray,
    n_bins: int,
    min_bin_samples: int,
    fallback_val: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit stage-progress historical median lookup curve with linear interpolation over sparse bins."""
    edges = np.linspace(0.0, 1.0, int(max(2, n_bins)) + 1)
    fin_all = values[np.isfinite(values)]
    g_med = float(np.median(fin_all)) if fin_all.size > 0 else float(fallback_val)
    if not math.isfinite(g_med):
        g_med = 0.0

    curve = np.full(int(max(2, n_bins)), np.nan, dtype=np.float64)
    ok = np.isfinite(progress) & np.isfinite(values)
    n_b = int(curve.size)
    if np.any(ok):
        p_ok = np.clip(progress[ok], 0.0, 1.0)
        v_ok = values[ok]
        b_ix = np.clip(np.digitize(p_ok, edges) - 1, 0, n_b - 1)
        eff_min = min(int(min_bin_samples), max(2, int(v_ok.size) // (n_b * 2)))
        counts = np.bincount(b_ix, minlength=n_b)
        if np.any(counts >= eff_min):
            starts = np.empty(n_b, dtype=np.int64)
            starts[0] = 0
            if n_b > 1:
                starts[1:] = np.cumsum(counts[:-1])
            v_sorted = v_ok[np.argsort(b_ix, kind="mergesort")]
            for b in range(n_b):
                c_b = int(counts[b])
                if c_b >= eff_min:
                    s_b = int(starts[b])
                    curve[b] = float(np.median(v_sorted[s_b : s_b + c_b]))

    valid_b = np.flatnonzero(np.isfinite(curve))
    if valid_b.size == 0:
        curve[:] = g_med
    elif valid_b.size < curve.size:
        grid = np.arange(curve.size, dtype=np.float64)
        curve[:] = np.interp(grid, valid_b.astype(np.float64), curve[valid_b])
    return edges, curve, g_med


def _compute_window_median_le(
    obs_times: np.ndarray,
    vals: np.ndarray,
    valid: np.ndarray,
    lo_t: float,
    hi_t: float,
) -> float:
    """Compute median of valid vals with lo_t <= obs_time < hi_t."""
    mask = valid & (obs_times >= lo_t) & (obs_times < hi_t)
    if not np.any(mask):
        return float("nan")
    return float(np.median(vals[mask]))


def _compute_sorted_window_median_le(
    obs_sorted: np.ndarray,
    vals: np.ndarray,
    valid: np.ndarray,
    lo_t: float,
    hi_t: float,
) -> float:
    """Compute median of valid vals with lo_t <= obs_sorted < hi_t on ascending obs_sorted."""
    if obs_sorted.size == 0 or not (hi_t > lo_t):
        return float("nan")
    i0 = int(np.searchsorted(obs_sorted, lo_t, side="left"))
    i1 = int(np.searchsorted(obs_sorted, hi_t, side="left"))
    if i1 <= i0:
        return float("nan")
    v_sub = vals[i0:i1][valid[i0:i1]]
    if v_sub.size == 0:
        return float("nan")
    return float(np.median(v_sub))


def _compute_pre_stage_stats(
    code: int,
    t_stage_s: float,
    cycle_first_obs_t: float,
    prior_t: np.ndarray,
    prior_tv: np.ndarray,
    prior_tok: np.ndarray,
    prior_pv: np.ndarray,
    prior_pok: np.ndarray,
    p0_init_t: float,
    cycle_anchor_temp: float,
    cycle_anchor_press: float,
    *,
    is_sorted_obs: bool = False,
) -> tuple[float, float, float]:
    """Compute strictly within-cycle pre-stage thermal and pressure references."""
    p2a_code = STAGE_TO_CODE["P2A"]
    p3b_code = STAGE_TO_CODE["P3B"]
    p4a_code = STAGE_TO_CODE["P4A"]
    med_fn = _compute_sorted_window_median_le if is_sorted_obs else _compute_window_median_le

    ref_t = med_fn(prior_t, prior_tv, prior_tok, t_stage_s - 30.0, t_stage_s)
    if not math.isfinite(ref_t):
        ref_t = med_fn(prior_t, prior_tv, prior_tok, t_stage_s - 60.0, t_stage_s)
    if not math.isfinite(ref_t):
        if code == p4a_code:
            ref_t = cycle_anchor_temp
        elif math.isfinite(p0_init_t):
            ref_t = p0_init_t

    base_t = med_fn(prior_t, prior_tv, prior_tok, t_stage_s - 120.0, t_stage_s - 90.0)
    if math.isfinite(ref_t) and math.isfinite(base_t):
        slope_t = ref_t - base_t
    elif math.isfinite(ref_t) and code != p4a_code and (t_stage_s - cycle_first_obs_t) >= 15.0:
        early_t = med_fn(prior_t, prior_tv, prior_tok, cycle_first_obs_t, min(t_stage_s, cycle_first_obs_t + 10.0))
        slope_t = (ref_t - early_t) if math.isfinite(early_t) else 0.0
    else:
        slope_t = 0.0

    if code == p4a_code:
        ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 30.0, t_stage_s - 10.0)
        if not math.isfinite(ref_p):
            ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 60.0, t_stage_s)
        if not math.isfinite(ref_p):
            ref_p = cycle_anchor_press
    elif code in (p2a_code, p3b_code):
        ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 5.0, t_stage_s)
        if not math.isfinite(ref_p):
            ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 30.0, t_stage_s)
    else:
        ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 10.0, t_stage_s)
        if not math.isfinite(ref_p):
            ref_p = med_fn(prior_t, prior_pv, prior_pok, t_stage_s - 30.0, t_stage_s)

    return ref_t, slope_t, ref_p


def _fill_pre_stage_refs_slice(
    obs_t: np.ndarray,
    st_code: np.ndarray,
    t_val: np.ndarray,
    t_ok: np.ndarray,
    p_val: np.ndarray,
    p_ok: np.ndarray,
    p0_init_t: float,
    cycle_anchor_temp: float,
    cycle_anchor_press: float,
    pre_temp_out: np.ndarray,
    pre_slope_out: np.ndarray,
    pre_press_out: np.ndarray,
    *,
    is_sorted_obs: bool = True,
) -> None:
    """Populate pre-stage causal thermal and pressure references for one monotonic cycle slice."""
    m = obs_t.size
    if m == 0:
        return
    valid_codes = (
        STAGE_TO_CODE["P2A"],
        STAGE_TO_CODE["P2B"],
        STAGE_TO_CODE["P3A"],
        STAGE_TO_CODE["P3B"],
        STAGE_TO_CODE["P4A"],
    )
    cyc_first_t = float(obs_t[0])

    change = np.zeros(m, dtype=bool)
    change[0] = True
    if m > 1:
        change[1:] = st_code[1:] != st_code[:-1]
    blk_starts = np.flatnonzero(change)
    blk_ends = np.append(blk_starts[1:], m)

    for b_s, b_e in zip(blk_starts.tolist(), blk_ends.tolist(), strict=True):
        code = int(st_code[b_s])
        if code not in valid_codes:
            continue
        ref_t, slope_t, ref_p = _compute_pre_stage_stats(
            code,
            float(obs_t[b_s]),
            cyc_first_t,
            obs_t[:b_s],
            t_val[:b_s],
            t_ok[:b_s],
            p_val[:b_s],
            p_ok[:b_s],
            p0_init_t,
            cycle_anchor_temp,
            cycle_anchor_press,
            is_sorted_obs=is_sorted_obs,
        )
        pre_temp_out[b_s:b_e] = ref_t
        pre_slope_out[b_s:b_e] = slope_t
        pre_press_out[b_s:b_e] = ref_p


def _compute_delayed_cycle_arrays(
    obs_t: np.ndarray,
    arr_t: np.ndarray,
    st_code: np.ndarray,
    t_val: np.ndarray,
    t_ok: np.ndarray,
    t_fr: np.ndarray,
    p_val: np.ndarray,
    p_ok: np.ndarray,
    p_fr: np.ndarray,
    v_val: np.ndarray,
    v_ok: np.ndarray,
    v_fr: np.ndarray,
    p0_init_t: float,
    cycle_anchor_temp: float,
    cycle_anchor_press: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute strictly arrival-and-device-time causal arrays for a single cycle with delayed arrivals.

    Caller passes arrays already sorted by ``(arrival_time_s, obs_time_s)``.
    At arrival index ``i``, only prior arrived indices ``j < i`` with ``obs_t[j] < obs_t[i]``
    are visible, guaranteeing bit-for-bit invariance under both ``truncate_at_arrival_time``
    and physical device-time causality.
    """
    m = obs_t.size
    pre_temp = np.full(m, np.nan, dtype=np.float64)
    pre_slope = np.zeros(m, dtype=np.float64)
    pre_press = np.full(m, np.nan, dtype=np.float64)
    prev_t = np.full(m, np.nan, dtype=np.float64)
    dt_t = np.full(m, np.nan, dtype=np.float64)
    prev_t_ok = np.zeros(m, dtype=bool)
    dt_t_fr = np.full(m, np.nan, dtype=np.float64)
    prev_p = np.full(m, np.nan, dtype=np.float64)
    dt_p = np.full(m, np.nan, dtype=np.float64)
    prev_p_ok = np.zeros(m, dtype=bool)
    dt_p_fr = np.full(m, np.nan, dtype=np.float64)
    prev_v = np.full(m, np.nan, dtype=np.float64)
    dt_v = np.full(m, np.nan, dtype=np.float64)
    prev_v_ok = np.zeros(m, dtype=bool)
    dt_v_fr = np.full(m, np.nan, dtype=np.float64)

    p2a_code = STAGE_TO_CODE["P2A"]
    p2b_code = STAGE_TO_CODE["P2B"]
    p3a_code = STAGE_TO_CODE["P3A"]
    p3b_code = STAGE_TO_CODE["P3B"]
    p4a_code = STAGE_TO_CODE["P4A"]
    pre_stage_codes = (p2a_code, p2b_code, p3a_code, p3b_code, p4a_code)

    def _list_window_median(ts: list[float], vs: list[float], lo_t: float, hi_t: float) -> float:
        if not ts or not (hi_t > lo_t):
            return float("nan")
        i0 = bisect.bisect_left(ts, lo_t)
        i1 = bisect.bisect_left(ts, hi_t)
        if i1 <= i0:
            return float("nan")
        return float(np.median(vs[i0:i1]))

    def _ins_unique_tv(ts: list[float], vs: list[float], t: float, v: float) -> None:
        ix = bisect.bisect_left(ts, t)
        if ix == len(ts) or ts[ix] != t:
            ts.insert(ix, t)
            vs.insert(ix, v)

    def _ins_unique_t(ts: list[float], t: float) -> None:
        ix = bisect.bisect_left(ts, t)
        if ix == len(ts) or ts[ix] != t:
            ts.insert(ix, t)

    if m > 0 and np.all(np.isfinite(obs_t)):
        obs_list = obs_t.tolist()
        st_list = st_code.tolist()
        tv_list = t_val.tolist()
        tok_list = t_ok.tolist()
        tfr_list = t_fr.tolist()
        pv_list = p_val.tolist()
        pok_list = p_ok.tolist()
        pfr_list = p_fr.tolist()
        vv_list = v_val.tolist()
        vok_list = v_ok.tolist()
        vfr_list = v_fr.tolist()

        stage_first_obs: dict[int, float] = {}
        t_ok_t: list[float] = []
        t_ok_v: list[float] = []
        t_fr_t: list[float] = []
        p_ok_by_st: dict[int, tuple[list[float], list[float]]] = {}
        p_fr_by_st: dict[int, list[float]] = {}
        v_ok_by_st: dict[int, tuple[list[float], list[float]]] = {}
        v_fr_by_st: dict[int, list[float]] = {}

        hist_t_t: list[float] = []
        hist_t_v: list[float] = []
        hist_p_t: list[float] = []
        hist_p_v: list[float] = []
        pre_cache: dict[int, tuple[float, float, float, float, float]] = {}
        cyc_first_t = float("inf")

        for i in range(m):
            cur_obs = float(obs_list[i])
            cur_st = int(st_list[i])
            if cur_obs < cyc_first_t:
                cyc_first_t = cur_obs
            if cur_st not in stage_first_obs or cur_obs < stage_first_obs[cur_st]:
                stage_first_obs[cur_st] = cur_obs
            t_stage_s = stage_first_obs[cur_st]

            if i > 0:
                pos_t = bisect.bisect_left(t_ok_t, cur_obs) - 1
                if pos_t >= 0:
                    prev_t[i] = t_ok_v[pos_t]
                    dt_t[i] = cur_obs - t_ok_t[pos_t]
                    prev_t_ok[i] = True
                pos_tf = bisect.bisect_left(t_fr_t, cur_obs) - 1
                if pos_tf >= 0:
                    dt_t_fr[i] = cur_obs - t_fr_t[pos_tf]

                p_entry = p_ok_by_st.get(cur_st)
                if p_entry is not None:
                    pt_l, pv_l = p_entry
                    pos_p = bisect.bisect_left(pt_l, cur_obs) - 1
                    if pos_p >= 0:
                        prev_p[i] = pv_l[pos_p]
                        dt_p[i] = cur_obs - pt_l[pos_p]
                        prev_p_ok[i] = True
                pf_entry = p_fr_by_st.get(cur_st)
                if pf_entry is not None:
                    pos_pf = bisect.bisect_left(pf_entry, cur_obs) - 1
                    if pos_pf >= 0:
                        dt_p_fr[i] = cur_obs - pf_entry[pos_pf]

                v_entry = v_ok_by_st.get(cur_st)
                if v_entry is not None:
                    vt_l, vv_l = v_entry
                    pos_v = bisect.bisect_left(vt_l, cur_obs) - 1
                    if pos_v >= 0:
                        prev_v[i] = vv_l[pos_v]
                        dt_v[i] = cur_obs - vt_l[pos_v]
                        prev_v_ok[i] = True
                vf_entry = v_fr_by_st.get(cur_st)
                if vf_entry is not None:
                    pos_vf = bisect.bisect_left(vf_entry, cur_obs) - 1
                    if pos_vf >= 0:
                        dt_v_fr[i] = cur_obs - vf_entry[pos_vf]

            if cur_st in pre_stage_codes:
                cached = pre_cache.get(cur_st)
                if cached is not None and cached[0] == t_stage_s and cached[1] == cyc_first_t:
                    pre_temp[i], pre_slope[i], pre_press[i] = cached[2], cached[3], cached[4]
                else:
                    ref_t = _list_window_median(hist_t_t, hist_t_v, t_stage_s - 30.0, t_stage_s)
                    if not math.isfinite(ref_t):
                        ref_t = _list_window_median(hist_t_t, hist_t_v, t_stage_s - 60.0, t_stage_s)
                    if not math.isfinite(ref_t):
                        if cur_st == p4a_code:
                            ref_t = cycle_anchor_temp
                        elif math.isfinite(p0_init_t):
                            ref_t = p0_init_t

                    base_t = _list_window_median(hist_t_t, hist_t_v, t_stage_s - 120.0, t_stage_s - 90.0)
                    if math.isfinite(ref_t) and math.isfinite(base_t):
                        slope_t = ref_t - base_t
                    elif math.isfinite(ref_t) and cur_st != p4a_code and (t_stage_s - cyc_first_t) >= 15.0:
                        early_t = _list_window_median(
                            hist_t_t,
                            hist_t_v,
                            cyc_first_t,
                            min(t_stage_s, cyc_first_t + 10.0),
                        )
                        slope_t = (ref_t - early_t) if math.isfinite(early_t) else 0.0
                    else:
                        slope_t = 0.0

                    if cur_st == p4a_code:
                        ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 30.0, t_stage_s - 10.0)
                        if not math.isfinite(ref_p):
                            ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 60.0, t_stage_s)
                        if not math.isfinite(ref_p):
                            ref_p = cycle_anchor_press
                    elif cur_st in (p2a_code, p3b_code):
                        ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 5.0, t_stage_s)
                        if not math.isfinite(ref_p):
                            ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 30.0, t_stage_s)
                    else:
                        ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 10.0, t_stage_s)
                        if not math.isfinite(ref_p):
                            ref_p = _list_window_median(hist_p_t, hist_p_v, t_stage_s - 30.0, t_stage_s)

                    pre_temp[i] = ref_t
                    pre_slope[i] = slope_t
                    pre_press[i] = ref_p
                    pre_cache[cur_st] = (t_stage_s, cyc_first_t, ref_t, slope_t, ref_p)

            early_changed = False
            if tok_list[i]:
                tv = float(tv_list[i])
                _ins_unique_tv(t_ok_t, t_ok_v, cur_obs, tv)
                ix_ht = bisect.bisect_right(hist_t_t, cur_obs)
                hist_t_t.insert(ix_ht, cur_obs)
                hist_t_v.insert(ix_ht, tv)
                early_changed = True
            if tfr_list[i]:
                _ins_unique_t(t_fr_t, cur_obs)

            if pok_list[i]:
                pv = float(pv_list[i])
                p_pair = p_ok_by_st.get(cur_st)
                if p_pair is None:
                    p_ok_by_st[cur_st] = ([cur_obs], [pv])
                else:
                    _ins_unique_tv(p_pair[0], p_pair[1], cur_obs, pv)
                ix_hp = bisect.bisect_right(hist_p_t, cur_obs)
                hist_p_t.insert(ix_hp, cur_obs)
                hist_p_v.insert(ix_hp, pv)
                early_changed = True
            if pfr_list[i]:
                pf_list = p_fr_by_st.get(cur_st)
                if pf_list is None:
                    p_fr_by_st[cur_st] = [cur_obs]
                else:
                    _ins_unique_t(pf_list, cur_obs)

            if vok_list[i]:
                v_pair = v_ok_by_st.get(cur_st)
                if v_pair is None:
                    v_ok_by_st[cur_st] = ([cur_obs], [float(vv_list[i])])
                else:
                    _ins_unique_tv(v_pair[0], v_pair[1], cur_obs, float(vv_list[i]))
            if vfr_list[i]:
                vf_list = v_fr_by_st.get(cur_st)
                if vf_list is None:
                    v_fr_by_st[cur_st] = [cur_obs]
                else:
                    _ins_unique_t(vf_list, cur_obs)

            if early_changed and pre_cache:
                stale_sts = [k_st for k_st, c_val in pre_cache.items() if c_val[0] > cur_obs]
                for k_st in stale_sts:
                    del pre_cache[k_st]
    else:
        # Track earliest observed obs_time_s seen per stage so far in arrival order.
        stage_first_obs = {}
        for i in range(m):
            cur_obs = float(obs_t[i])
            cur_st = int(st_code[i])
            if cur_st not in stage_first_obs or cur_obs < stage_first_obs[cur_st]:
                stage_first_obs[cur_st] = cur_obs
            t_stage_s = stage_first_obs[cur_st]

            if i > 0:
                p_obs = obs_t[:i]
                phys_past = p_obs < cur_obs
                if np.any(phys_past):
                    # Latest prior valid temp (any stage in this cycle).
                    cand_t = phys_past & t_ok[:i]
                    if np.any(cand_t):
                        ix_t = np.flatnonzero(cand_t)
                        best_jt = int(ix_t[int(np.argmax(p_obs[ix_t]))])
                        prev_t[i] = t_val[best_jt]
                        dt_t[i] = cur_obs - float(p_obs[best_jt])
                        prev_t_ok[i] = True
                    cand_t_fr = phys_past & t_fr[:i]
                    if np.any(cand_t_fr):
                        dt_t_fr[i] = cur_obs - float(np.max(p_obs[cand_t_fr]))

                    # Latest prior valid pressure in SAME stage (no cross-stage hold rate).
                    same_st = st_code[:i] == cur_st
                    cand_p = phys_past & same_st & p_ok[:i]
                    if np.any(cand_p):
                        ix_p = np.flatnonzero(cand_p)
                        best_jp = int(ix_p[int(np.argmax(p_obs[ix_p]))])
                        prev_p[i] = p_val[best_jp]
                        dt_p[i] = cur_obs - float(p_obs[best_jp])
                        prev_p_ok[i] = True
                    cand_p_fr = phys_past & same_st & p_fr[:i]
                    if np.any(cand_p_fr):
                        dt_p_fr[i] = cur_obs - float(np.max(p_obs[cand_p_fr]))

                    cand_v = phys_past & same_st & v_ok[:i]
                    if np.any(cand_v):
                        ix_v = np.flatnonzero(cand_v)
                        best_jv = int(ix_v[int(np.argmax(p_obs[ix_v]))])
                        prev_v[i] = v_val[best_jv]
                        dt_v[i] = cur_obs - float(p_obs[best_jv])
                        prev_v_ok[i] = True
                    cand_v_fr = phys_past & same_st & v_fr[:i]
                    if np.any(cand_v_fr):
                        dt_v_fr[i] = cur_obs - float(np.max(p_obs[cand_v_fr]))

            if cur_st in pre_stage_codes:
                cyc_first_t = float(np.min(obs_t[: i + 1]))
                ref_t, slope_t, ref_p = _compute_pre_stage_stats(
                    cur_st,
                    t_stage_s,
                    cyc_first_t,
                    obs_t[:i],
                    t_val[:i],
                    t_ok[:i],
                    p_val[:i],
                    p_ok[:i],
                    p0_init_t,
                    cycle_anchor_temp,
                    cycle_anchor_press,
                )
                pre_temp[i] = ref_t
                pre_slope[i] = slope_t
                pre_press[i] = ref_p

    return (
        pre_temp,
        pre_slope,
        pre_press,
        prev_t,
        dt_t,
        prev_t_ok,
        dt_t_fr,
        prev_p,
        dt_p,
        prev_p_ok,
        dt_p_fr,
        prev_v,
        dt_v,
        prev_v_ok,
        dt_v_fr,
    )


def _vectorized_prev_in_cycle(
    mask: np.ndarray,
    vals: np.ndarray,
    times: np.ndarray,
    cycle_pos: np.ndarray,
    stage_code: np.ndarray,
    *,
    require_same_stage: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find most recent strictly prior masked row within cycle (and optionally same stage) in O(M)."""
    m = vals.size
    prev_val = np.full(m, np.nan, dtype=np.float64)
    prev_dt = np.full(m, np.nan, dtype=np.float64)
    prev_ok = np.zeros(m, dtype=bool)
    if m <= 1 or not np.any(mask):
        return prev_val, prev_dt, prev_ok

    idx_arr = np.arange(m, dtype=np.int64)
    marker = np.where(mask, idx_arr, -1)
    last_inc = np.maximum.accumulate(marker)

    prev_idx = np.full(m, -1, dtype=np.int64)
    prev_idx[1:] = last_inc[:-1]

    valid = prev_idx >= 0
    safe_idx = np.maximum(prev_idx, 0)
    valid &= cycle_pos[safe_idx] == cycle_pos
    valid &= times > times[safe_idx]
    if require_same_stage:
        valid &= stage_code[safe_idx] == stage_code

    prev_val[valid] = vals[safe_idx[valid]]
    prev_dt[valid] = times[valid] - times[safe_idx[valid]]
    prev_ok[valid] = True
    return prev_val, prev_dt, prev_ok


def _observations_from_bundle_curves(replay_input: ReplayInputV2) -> pd.DataFrame:
    """Construct P3B[-60..-1] + P4A/B_P4B[0..30] CAUSAL_OBS_COLUMNS stream when observations is None."""
    bundle = replay_input.bundle
    n = bundle.n_cycles
    if n == 0:
        return pd.DataFrame(
            {c: pd.Series(dtype=object if c in ("machine", "stage") else np.float64) for c in CAUSAL_OBS_COLUMNS}
        )

    curves = bundle.curves
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anch_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
    pre_offs = curves.pre_offsets_s.astype(np.float64)
    p4a_offs = curves.p4a_offsets_s.astype(np.float64)
    n_pre = int(pre_offs.size)
    n_p4a = int(p4a_offs.size)

    chunks: list[dict[str, np.ndarray]] = []
    for i in range(n):
        if not bool(anch_valid[i]) or not math.isfinite(float(anchors[i])):
            continue
        t0 = float(anchors[i])
        st = float(starts[i])
        cid = int(cids[i])

        # Pre-exhaust P3B segment [-60..-1]
        obs_pre = t0 + pre_offs
        t_pre = curves.pre_temp_raw[i, :]
        tok_pre = curves.pre_temp_obs_mask[i, :] & np.isfinite(t_pre)
        tfr_pre = curves.pre_temp_fresh_mask[i, :] & tok_pre
        p_pre = curves.pre_pressure[i, :]
        pok_pre = curves.pre_pressure_obs_mask[i, :] & np.isfinite(p_pre)
        pfr_pre = np.zeros(n_pre, dtype=bool)
        if np.any(pok_pre):
            fin_p = np.flatnonzero(pok_pre)
            pfr_pre[fin_p[0]] = True
            if fin_p.size > 1:
                pfr_pre[fin_p[1:]] = np.abs(p_pre[fin_p[1:]] - p_pre[fin_p[:-1]]) > 1e-6

        chunks.append(
            {
                "machine": np.full(n_pre, replay_input.machine, dtype=object),
                "cycle_idx": np.full(n_pre, cid, dtype=np.int64),
                "obs_time_s": obs_pre,
                "arrival_time_s": obs_pre.copy(),
                "rel_start_s": obs_pre - st,
                "rel_t0_s": np.full(n_pre, np.nan, dtype=np.float64),
                "stage": np.full(n_pre, "P3B", dtype=object),
                "stage_elapsed_s": np.arange(n_pre, dtype=np.float64),
                "stage_progress": np.clip(np.arange(n_pre, dtype=np.float64) / max(1.0, float(n_pre)), 0.0, 1.0),
                "temp_c": t_pre,
                "temp_valid": tok_pre,
                "temp_fresh": tfr_pre,
                "pressure_bar": p_pre,
                "pressure_valid": pok_pre,
                "pressure_fresh": pfr_pre,
                "valve_pct": np.full(n_pre, np.nan, dtype=np.float64),
                "valve_valid": np.zeros(n_pre, dtype=bool),
                "valve_fresh": np.zeros(n_pre, dtype=bool),
                "before_unload": np.zeros(n_pre, dtype=bool),
                "late_gate_ok": np.zeros(n_pre, dtype=bool),
                "arrival_is_simulated": np.ones(n_pre, dtype=bool),
            }
        )

        # P4A / B_P4B segment [0..30]
        obs_p4 = t0 + p4a_offs
        bu = curves.before_unload_mask[i, :]
        lg = curves.late_gate_ok_mask[i, :]
        t_p4 = curves.temp_raw[i, :]
        tok_p4 = curves.temp_obs_mask[i, :] & np.isfinite(t_p4)
        tfr_p4 = curves.temp_fresh_mask[i, :] & tok_p4
        p_p4 = curves.pressure[i, :]
        pok_p4 = curves.pressure_obs_mask[i, :] & np.isfinite(p_p4)
        pfr_p4 = curves.pressure_fresh_mask[i, :] & pok_p4
        v_p4 = curves.valve[i, :]
        vok_p4 = curves.valve_obs_mask[i, :] & np.isfinite(v_p4)
        keep_p4 = tok_p4 | pok_p4 | vok_p4 | bu
        if np.any(keep_p4):
            ix_p4 = np.flatnonzero(keep_p4)
            st_p4 = np.where(bu[ix_p4], "P4A", "B_P4B").astype(object)
            phi_p4 = np.where(np.isfinite(curves.pressure_progress[i, ix_p4]), curves.pressure_progress[i, ix_p4], 0.0)
            chunks.append(
                {
                    "machine": np.full(ix_p4.size, replay_input.machine, dtype=object),
                    "cycle_idx": np.full(ix_p4.size, cid, dtype=np.int64),
                    "obs_time_s": obs_p4[ix_p4],
                    "arrival_time_s": obs_p4[ix_p4].copy(),
                    "rel_start_s": obs_p4[ix_p4] - st,
                    "rel_t0_s": p4a_offs[ix_p4],
                    "stage": st_p4,
                    "stage_elapsed_s": p4a_offs[ix_p4],
                    "stage_progress": np.where(bu[ix_p4], phi_p4, 1.0),
                    "temp_c": t_p4[ix_p4],
                    "temp_valid": tok_p4[ix_p4],
                    "temp_fresh": tfr_p4[ix_p4],
                    "pressure_bar": p_p4[ix_p4],
                    "pressure_valid": pok_p4[ix_p4],
                    "pressure_fresh": pfr_p4[ix_p4],
                    "valve_pct": v_p4[ix_p4],
                    "valve_valid": vok_p4[ix_p4],
                    "valve_fresh": np.zeros(ix_p4.size, dtype=bool),
                    "before_unload": bu[ix_p4],
                    "late_gate_ok": lg[ix_p4],
                    "arrival_is_simulated": np.ones(ix_p4.size, dtype=bool),
                }
            )

    if not chunks:
        return pd.DataFrame(
            {c: pd.Series(dtype=object if c in ("machine", "stage") else np.float64) for c in CAUSAL_OBS_COLUMNS}
        )
    merged = {col: np.concatenate([ch[col] for ch in chunks]) for col in CAUSAL_OBS_COLUMNS}
    return pd.DataFrame(merged, columns=list(CAUSAL_OBS_COLUMNS))


def extract_causal_residual_inputs(replay_input: ReplayInputV2) -> CausalResidualSeries:
    """Build strictly causal per-observation predictors and masks from ReplayInputV2.observations."""
    if replay_input.observations is None:
        LOGGER.debug(
            "ReplayInputV2.observations is None for %s; falling back to P3B/P4A bundle.curves stream.",
            replay_input.machine,
        )
        obs_df = _observations_from_bundle_curves(replay_input)
    else:
        obs_df = replay_input.observations
    cyc_df = replay_input.cycles
    n_cycles = replay_input.n_cycles
    cycle_idx_by_pos = (
        cyc_df["cycle_idx"].to_numpy(dtype=np.int64) if n_cycles > 0 else np.empty(0, dtype=np.int64)
    )

    if n_cycles == 0 or obs_df.empty:
        return CausalResidualSeries(
            n_cycles=n_cycles,
            n_rows=0,
            cycle_idx_by_pos=cycle_idx_by_pos,
            cycle_pos=np.empty(0, dtype=np.int64),
            cycle_idx=np.empty(0, dtype=np.int64),
            obs_time_s=np.empty(0, dtype=np.float64),
            arrival_time_s=np.empty(0, dtype=np.float64),
            rel_start_s=np.empty(0, dtype=np.float64),
            rel_t0_s=np.empty(0, dtype=np.float64),
            stage=np.empty(0, dtype=object),
            stage_code=np.empty(0, dtype=np.int64),
            stage_elapsed_s=np.empty(0, dtype=np.float64),
            stage_progress=np.empty(0, dtype=np.float64),
            before_unload=np.empty(0, dtype=bool),
            late_gate_ok=np.empty(0, dtype=bool),
            temp_c=np.empty(0, dtype=np.float64),
            temp_valid=np.empty(0, dtype=bool),
            temp_fresh=np.empty(0, dtype=bool),
            pressure_bar=np.empty(0, dtype=np.float64),
            pressure_valid=np.empty(0, dtype=bool),
            pressure_fresh=np.empty(0, dtype=bool),
            valve_pct=np.empty(0, dtype=np.float64),
            valve_valid=np.empty(0, dtype=bool),
            valve_fresh=np.empty(0, dtype=bool),
            p0_init_temp_c=np.empty(0, dtype=np.float64),
            p0_restart_flag=np.empty(0, dtype=np.float64),
            pre_stage_temp_c=np.empty(0, dtype=np.float64),
            pre_stage_slope_c=np.empty(0, dtype=np.float64),
            pre_stage_press_bar=np.empty(0, dtype=np.float64),
            prev_temp_c=np.empty(0, dtype=np.float64),
            dt_temp_s=np.empty(0, dtype=np.float64),
            prev_temp_valid=np.empty(0, dtype=bool),
            dt_temp_fresh_s=np.empty(0, dtype=np.float64),
            prev_pressure_bar=np.empty(0, dtype=np.float64),
            dt_pressure_s=np.empty(0, dtype=np.float64),
            prev_pressure_valid=np.empty(0, dtype=bool),
            dt_pressure_fresh_s=np.empty(0, dtype=np.float64),
            prev_valve_pct=np.empty(0, dtype=np.float64),
            dt_valve_s=np.empty(0, dtype=np.float64),
            prev_valve_valid=np.empty(0, dtype=bool),
            dt_valve_fresh_s=np.empty(0, dtype=np.float64),
        )

    missing_cols = [c for c in CAUSAL_OBS_COLUMNS if c not in obs_df.columns]
    if missing_cols:
        raise ValueError(f"observations missing required CAUSAL_OBS_COLUMNS: {missing_cols}")

    obs_cids_raw = obs_df["cycle_idx"].to_numpy(dtype=np.int64)
    if np.all(cycle_idx_by_pos[1:] > cycle_idx_by_pos[:-1]):
        pos_raw = np.searchsorted(cycle_idx_by_pos, obs_cids_raw)
        if np.any((pos_raw < 0) | (pos_raw >= n_cycles)) or not np.all(cycle_idx_by_pos[pos_raw] == obs_cids_raw):
            raise ValueError("observations contains cycle_idx absent from ReplayInputV2.cycles")
    else:
        cid_map = {int(c): i for i, c in enumerate(cycle_idx_by_pos.tolist())}
        pos_raw = np.array([cid_map[int(c)] for c in obs_cids_raw], dtype=np.int64)

    obs_t_raw = obs_df["obs_time_s"].to_numpy(dtype=np.float64)
    arr_t_raw = obs_df["arrival_time_s"].to_numpy(dtype=np.float64)

    # Sort into strict processing order: (cycle_pos, arrival_time_s, obs_time_s).
    need_sort = False
    if pos_raw.size > 1:
        same_c = pos_raw[1:] == pos_raw[:-1]
        if np.any(pos_raw[1:] < pos_raw[:-1]):
            need_sort = True
        elif np.any(same_c & (arr_t_raw[1:] < arr_t_raw[:-1])):
            need_sort = True
        elif np.any(same_c & (arr_t_raw[1:] == arr_t_raw[:-1]) & (obs_t_raw[1:] < obs_t_raw[:-1])):
            need_sort = True

    stage_raw_col = obs_df["stage"]
    is_cat_stage = isinstance(stage_raw_col.dtype, pd.CategoricalDtype)
    stage_raw_arr = stage_raw_col.to_numpy(dtype=object)
    if need_sort:
        order = np.lexsort((obs_t_raw, arr_t_raw, pos_raw))
        c_pos = pos_raw[order]
        obs_cids = obs_cids_raw[order]
        obs_t = obs_t_raw[order]
        arr_t = arr_t_raw[order]
        rel_start = obs_df["rel_start_s"].to_numpy(dtype=np.float64)[order]
        rel_t0 = obs_df["rel_t0_s"].to_numpy(dtype=np.float64)[order]
        stage_arr = stage_raw_arr[order]
        st_elapsed = obs_df["stage_elapsed_s"].to_numpy(dtype=np.float64)[order]
        st_prog = obs_df["stage_progress"].to_numpy(dtype=np.float64)[order]
        before_unload = obs_df["before_unload"].to_numpy(dtype=bool)[order]
        late_gate = obs_df["late_gate_ok"].to_numpy(dtype=bool)[order]
        t_val = obs_df["temp_c"].to_numpy(dtype=np.float64)[order]
        t_ok = obs_df["temp_valid"].to_numpy(dtype=bool)[order] & np.isfinite(t_val)
        t_fr = obs_df["temp_fresh"].to_numpy(dtype=bool)[order] & t_ok
        p_val = obs_df["pressure_bar"].to_numpy(dtype=np.float64)[order]
        p_ok = obs_df["pressure_valid"].to_numpy(dtype=bool)[order] & np.isfinite(p_val)
        p_fr = obs_df["pressure_fresh"].to_numpy(dtype=bool)[order] & p_ok
        v_val = obs_df["valve_pct"].to_numpy(dtype=np.float64)[order]
        v_ok = obs_df["valve_valid"].to_numpy(dtype=bool)[order] & np.isfinite(v_val)
        v_fr = obs_df["valve_fresh"].to_numpy(dtype=bool)[order] & v_ok
    else:
        order = None
        c_pos = pos_raw
        obs_cids = obs_cids_raw
        obs_t = obs_t_raw
        arr_t = arr_t_raw
        rel_start = obs_df["rel_start_s"].to_numpy(dtype=np.float64)
        rel_t0 = obs_df["rel_t0_s"].to_numpy(dtype=np.float64)
        stage_arr = stage_raw_arr
        st_elapsed = obs_df["stage_elapsed_s"].to_numpy(dtype=np.float64)
        st_prog = obs_df["stage_progress"].to_numpy(dtype=np.float64)
        before_unload = obs_df["before_unload"].to_numpy(dtype=bool)
        late_gate = obs_df["late_gate_ok"].to_numpy(dtype=bool)
        t_val = obs_df["temp_c"].to_numpy(dtype=np.float64)
        t_ok = obs_df["temp_valid"].to_numpy(dtype=bool) & np.isfinite(t_val)
        t_fr = obs_df["temp_fresh"].to_numpy(dtype=bool) & t_ok
        p_val = obs_df["pressure_bar"].to_numpy(dtype=np.float64)
        p_ok = obs_df["pressure_valid"].to_numpy(dtype=bool) & np.isfinite(p_val)
        p_fr = obs_df["pressure_fresh"].to_numpy(dtype=bool) & p_ok
        v_val = obs_df["valve_pct"].to_numpy(dtype=np.float64)
        v_ok = obs_df["valve_valid"].to_numpy(dtype=bool) & np.isfinite(v_val)
        v_fr = obs_df["valve_fresh"].to_numpy(dtype=bool) & v_ok

    m = obs_t.size
    if is_cat_stage:
        cat_codes = stage_raw_col.cat.codes.to_numpy(dtype=np.int64)
        if order is not None:
            cat_codes = cat_codes[order]
        cat_lookup = np.array([STAGE_TO_CODE.get(str(c), -1) for c in stage_raw_col.cat.categories], dtype=np.int64)
        st_code = np.where(cat_codes >= 0, cat_lookup[np.maximum(cat_codes, 0)], -1)
    else:
        st_code = np.full(m, -1, dtype=np.int64)
        for code_i, name_s in enumerate(STAGE_NAMES):
            st_code[stage_arr == name_s] = code_i

    p0_init_cyc = (
        cyc_df["p0_init_temp_c"].to_numpy(dtype=np.float64)
        if "p0_init_temp_c" in cyc_df.columns
        else np.full(n_cycles, np.nan, dtype=np.float64)
    )
    p0_rest_cyc = (
        cyc_df["p0_restart_flag"].to_numpy(dtype=np.float64)
        if "p0_restart_flag" in cyc_df.columns
        else np.zeros(n_cycles, dtype=np.float64)
    )
    anc_t_cyc = (
        cyc_df["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64)
        if "p3b_pre_temp_at_t0_c" in cyc_df.columns
        else np.full(n_cycles, np.nan, dtype=np.float64)
    )
    anc_p_cyc = (
        cyc_df["p4a_p_pre_bar"].to_numpy(dtype=np.float64)
        if "p4a_p_pre_bar" in cyc_df.columns
        else np.full(n_cycles, np.nan, dtype=np.float64)
    )

    p0_init_row = p0_init_cyc[c_pos]
    p0_rest_row = p0_rest_cyc[c_pos]

    # Fast vectorized lagged predictors assuming monotonic obs_t within cycles;
    # any cycle with out-of-order obs_t (due to delayed arrivals) is recomputed individually.
    prev_t, dt_t, prev_t_ok = _vectorized_prev_in_cycle(t_ok, t_val, obs_t, c_pos, st_code, require_same_stage=False)
    _, dt_t_fr, _ = _vectorized_prev_in_cycle(t_fr, t_val, obs_t, c_pos, st_code, require_same_stage=False)
    prev_p, dt_p, prev_p_ok = _vectorized_prev_in_cycle(p_ok, p_val, obs_t, c_pos, st_code, require_same_stage=True)
    _, dt_p_fr, _ = _vectorized_prev_in_cycle(p_fr, p_val, obs_t, c_pos, st_code, require_same_stage=True)
    prev_v, dt_v, prev_v_ok = _vectorized_prev_in_cycle(v_ok, v_val, obs_t, c_pos, st_code, require_same_stage=True)
    _, dt_v_fr, _ = _vectorized_prev_in_cycle(v_fr, v_val, obs_t, c_pos, st_code, require_same_stage=True)

    pre_temp = np.full(m, np.nan, dtype=np.float64)
    pre_slope = np.zeros(m, dtype=np.float64)
    pre_press = np.full(m, np.nan, dtype=np.float64)

    cyc_change = np.zeros(m, dtype=bool)
    cyc_change[0] = True
    if m > 1:
        cyc_change[1:] = c_pos[1:] != c_pos[:-1]
    blk_starts = np.flatnonzero(cyc_change)
    blk_ends = np.append(blk_starts[1:], m)

    ooo_cycles = 0
    for b_s, b_e in zip(blk_starts.tolist(), blk_ends.tolist(), strict=True):
        cp = int(c_pos[b_s])
        obs_c = obs_t[b_s:b_e]
        non_mono = bool(obs_c.size > 1 and np.any(obs_c[1:] <= obs_c[:-1]))
        if not non_mono:
            all_fin_t = bool(np.all(np.isfinite(obs_c)))
            _fill_pre_stage_refs_slice(
                obs_c,
                st_code[b_s:b_e],
                t_val[b_s:b_e],
                t_ok[b_s:b_e],
                p_val[b_s:b_e],
                p_ok[b_s:b_e],
                float(p0_init_cyc[cp]),
                float(anc_t_cyc[cp]),
                float(anc_p_cyc[cp]),
                pre_temp[b_s:b_e],
                pre_slope[b_s:b_e],
                pre_press[b_s:b_e],
                is_sorted_obs=all_fin_t,
            )
        else:
            ooo_cycles += 1
            res = _compute_delayed_cycle_arrays(
                obs_c,
                arr_t[b_s:b_e],
                st_code[b_s:b_e],
                t_val[b_s:b_e],
                t_ok[b_s:b_e],
                t_fr[b_s:b_e],
                p_val[b_s:b_e],
                p_ok[b_s:b_e],
                p_fr[b_s:b_e],
                v_val[b_s:b_e],
                v_ok[b_s:b_e],
                v_fr[b_s:b_e],
                float(p0_init_cyc[cp]),
                float(anc_t_cyc[cp]),
                float(anc_p_cyc[cp]),
            )
            (
                pre_temp[b_s:b_e],
                pre_slope[b_s:b_e],
                pre_press[b_s:b_e],
                prev_t[b_s:b_e],
                dt_t[b_s:b_e],
                prev_t_ok[b_s:b_e],
                dt_t_fr[b_s:b_e],
                prev_p[b_s:b_e],
                dt_p[b_s:b_e],
                prev_p_ok[b_s:b_e],
                dt_p_fr[b_s:b_e],
                prev_v[b_s:b_e],
                dt_v[b_s:b_e],
                prev_v_ok[b_s:b_e],
                dt_v_fr[b_s:b_e],
            ) = res

    return CausalResidualSeries(
        n_cycles=n_cycles,
        n_rows=m,
        cycle_idx_by_pos=cycle_idx_by_pos,
        cycle_pos=c_pos,
        cycle_idx=obs_cids,
        obs_time_s=obs_t,
        arrival_time_s=arr_t,
        rel_start_s=rel_start,
        rel_t0_s=rel_t0,
        stage=stage_arr,
        stage_code=st_code,
        stage_elapsed_s=st_elapsed,
        stage_progress=st_prog,
        before_unload=before_unload,
        late_gate_ok=late_gate,
        temp_c=t_val,
        temp_valid=t_ok,
        temp_fresh=t_fr,
        pressure_bar=p_val,
        pressure_valid=p_ok,
        pressure_fresh=p_fr,
        valve_pct=v_val,
        valve_valid=v_ok,
        valve_fresh=v_fr,
        p0_init_temp_c=p0_init_row,
        p0_restart_flag=p0_rest_row,
        pre_stage_temp_c=pre_temp,
        pre_stage_slope_c=pre_slope,
        pre_stage_press_bar=pre_press,
        prev_temp_c=prev_t,
        dt_temp_s=dt_t,
        prev_temp_valid=prev_t_ok,
        dt_temp_fresh_s=dt_t_fr,
        prev_pressure_bar=prev_p,
        dt_pressure_s=dt_p,
        prev_pressure_valid=prev_p_ok,
        dt_pressure_fresh_s=dt_p_fr,
        prev_valve_pct=prev_v,
        dt_valve_s=dt_v,
        prev_valve_valid=prev_v_ok,
        dt_valve_fresh_s=dt_v_fr,
        has_out_of_order_arrivals=ooo_cycles > 0,
        out_of_order_cycle_count=ooo_cycles,
    )


def _fit_ridge_head(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    *,
    ridge_alpha: float,
    min_feature_std: float,
    min_fit_rows: int,
) -> LinearHeadParams | None:
    """Fit standardized Ridge regression predicting y from finite covariate rows."""
    n, d = x.shape
    if n < max(int(min_fit_rows), 3) or d == 0:
        return None
    finite_rows = np.all(np.isfinite(x), axis=1) & np.isfinite(y)
    if int(np.sum(finite_rows)) < max(int(min_fit_rows), 3):
        return None

    x_ok = x[finite_rows]
    y_ok = y[finite_rows]
    x_mean_all = np.mean(x_ok, axis=0)
    x_std_all = np.std(x_ok, axis=0, ddof=1)
    active = np.isfinite(x_std_all) & (x_std_all > float(min_feature_std))
    y_bias = float(np.mean(y_ok))

    if not np.any(active):
        return LinearHeadParams(
            feature_names=tuple(str(f) for f in feature_names),
            active_mask=active,
            x_mean=np.empty(0, dtype=np.float64),
            x_std=np.empty(0, dtype=np.float64),
            y_bias=y_bias,
            weights=np.empty(0, dtype=np.float64),
            fit_rows=int(y_ok.size),
        )

    xm = x_mean_all[active]
    xs = x_std_all[active]
    z = (x_ok[:, active] - xm[None, :]) / xs[None, :]
    yc = y_ok - y_bias
    d_act = int(z.shape[1])
    alpha = max(1e-6, float(ridge_alpha))
    gram = z.T @ z + alpha * np.eye(d_act, dtype=np.float64)
    rhs = z.T @ yc
    try:
        weights = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        weights, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
    return LinearHeadParams(
        feature_names=tuple(str(f) for f in feature_names),
        active_mask=active,
        x_mean=xm,
        x_std=xs,
        y_bias=y_bias,
        weights=weights.astype(np.float64),
        fit_rows=int(y_ok.size),
    )


def _predict_ridge_head(x: np.ndarray, head: LinearHeadParams | None) -> np.ndarray:
    """Predict with a frozen Ridge head; rows with non-finite active features yield NaN."""
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if head is None or n == 0:
        return out
    if not np.any(head.active_mask):
        out[:] = head.y_bias
        return out
    x_sub = x[:, head.active_mask]
    ok = np.all(np.isfinite(x_sub), axis=1)
    if np.any(ok):
        z = (x_sub[ok] - head.x_mean[None, :]) / head.x_std[None, :]
        out[ok] = head.y_bias + z @ head.weights
    return out


def _estimate_directional_scales(
    resid: np.ndarray,
    *,
    scale_floor: float,
) -> tuple[float, float, float]:
    """Estimate robust median center and separate 1-sigma MAD scales for + and - directions."""
    fin = resid[np.isfinite(resid)]
    fl = float(scale_floor)
    if fin.size == 0:
        return 0.0, fl, fl
    center = float(np.median(fin))
    centered = fin - center
    abs_mad = 1.4826 * float(np.median(np.abs(centered)))
    sym_scale = max(fl, abs_mad)

    pos = centered[centered > 0.0]
    neg = -centered[centered < 0.0]
    scale_pos = max(fl, 1.4826 * float(np.median(pos))) if pos.size >= 5 else sym_scale
    scale_neg = max(fl, 1.4826 * float(np.median(neg))) if neg.size >= 5 else sym_scale
    return center, scale_pos, scale_neg


def _extract_stage_design(
    series: CausalResidualSeries,
    family: str,
    stage: str,
    *,
    max_valid_gap_s: float,
    max_pressure_gap_s: float,
    require_fresh_target: bool,
    valve_cov_active: bool,
    time_scale_s: float,
    row_idx: np.ndarray | None = None,
    include_reasons: bool = True,
) -> dict[str, Any]:
    """Build stage target, progress key, predictors, eligibility mask, and reasons for one (family, stage)."""
    def _sl(arr: np.ndarray) -> np.ndarray:
        return arr if row_idx is None else arr[row_idx]

    st_code_s = _sl(series.stage_code)
    m = int(st_code_s.size)
    st_mask = st_code_s == STAGE_TO_CODE[stage]
    if stage == "P4A":
        rel_t0_s = _sl(series.rel_t0_s)
        p4a_gate = (
            _sl(series.before_unload)
            & np.isfinite(rel_t0_s)
            & (rel_t0_s >= 0.0)
            & ((rel_t0_s <= 20.0) | _sl(series.late_gate_ok))
            & (rel_t0_s <= 30.0)
        )
        st_mask = st_mask & p4a_gate

    reasons = np.full(m, "", dtype=object) if include_reasons else np.empty(0, dtype=object)

    if family == "temp":
        t_valid_s = _sl(series.temp_valid)
        t_fresh_s = _sl(series.temp_fresh)
        t_c_s = _sl(series.temp_c)
        pre_temp_s = _sl(series.pre_stage_temp_c)
        pre_slope_s = _sl(series.pre_stage_slope_c)
        p_valid_s = _sl(series.pressure_valid)
        p_bar_s = _sl(series.pressure_bar)
        st_elap_s = _sl(series.stage_elapsed_s)
        st_prog_s = _sl(series.stage_progress)
        prev_t_ok_s = _sl(series.prev_temp_valid)
        prev_t_c_s = _sl(series.prev_temp_c)
        dt_t_s = _sl(series.dt_temp_s)

        t_tgt = t_fresh_s if require_fresh_target else t_valid_s
        y_val = t_c_s - pre_temp_s
        prog = st_prog_s
        has_lag = prev_t_ok_s & (dt_t_s > 0.0) & (dt_t_s <= float(max_valid_gap_s))
        prev_rise = np.where(has_lag, prev_t_c_s - pre_temp_s, np.nan)
        x_primary = np.column_stack(
            [
                st_elap_s,
                st_prog_s,
                pre_temp_s,
                pre_slope_s,
                p_bar_s,
                prev_rise,
                dt_t_s,
            ]
        )
        x_nolag = np.column_stack(
            [
                st_elap_s,
                st_prog_s,
                pre_temp_s,
                pre_slope_s,
                p_bar_s,
            ]
        )
        feat_primary = (
            "stage_elapsed_s",
            "stage_progress",
            "pre_stage_temp_c",
            "pre_stage_slope_c",
            "pressure_bar",
            "prev_temp_rise",
            "dt_temp_s",
        )
        feat_nolag = (
            "stage_elapsed_s",
            "stage_progress",
            "pre_stage_temp_c",
            "pre_stage_slope_c",
            "pressure_bar",
        )
        fin_pre_t = np.isfinite(pre_temp_s)
        eligible = st_mask & t_valid_s & t_tgt & fin_pre_t & p_valid_s & np.isfinite(prog)
        if include_reasons:
            miss_t = st_mask & (~t_valid_s)
            miss_f = st_mask & t_valid_s & (~t_tgt)
            miss_ref = st_mask & t_tgt & (~fin_pre_t)
            miss_p = st_mask & t_tgt & fin_pre_t & (~p_valid_s)
            reasons[miss_t] = f"missing_temp_{stage}"
            reasons[miss_f] = f"held_temp_not_fresh_{stage}"
            reasons[miss_ref] = f"missing_pre_thermal_ref_{stage}"
            reasons[miss_p] = f"missing_measured_pressure_{stage}"
        gap_dt = series.dt_temp_fresh_s if row_idx is None else _sl(series.dt_temp_fresh_s)
        anom_sign = 1.0  # obs - pred
        rate_scale = np.ones(m, dtype=np.float64)

    elif family == "pressure":
        p_valid_s = _sl(series.pressure_valid)
        p_fresh_s = _sl(series.pressure_fresh)
        p_bar_s = _sl(series.pressure_bar)
        prev_p_ok_s = _sl(series.prev_pressure_valid)
        prev_p_bar_s = _sl(series.prev_pressure_bar)
        dt_p_s = _sl(series.dt_pressure_s)
        st_elap_s = _sl(series.stage_elapsed_s)
        st_prog_s = _sl(series.stage_progress)

        p_tgt = p_fresh_s if require_fresh_target else p_valid_s
        lag_ok = prev_p_ok_s & (dt_p_s > 0.0) & (dt_p_s <= float(max_pressure_gap_s))
        y_val = np.where(lag_ok, p_bar_s - prev_p_bar_s, np.nan)
        prog = st_prog_s
        rate_scale = np.where(lag_ok, dt_p_s, np.nan)
        if valve_cov_active:
            v_cov = np.where(_sl(series.prev_valve_valid), _sl(series.prev_valve_pct), _sl(series.valve_pct))
            x_primary = np.column_stack(
                [
                    prev_p_bar_s,
                    dt_p_s,
                    st_elap_s,
                    st_prog_s,
                    v_cov,
                ]
            )
            feat_primary = (
                "prev_pressure_bar",
                "dt_pressure_s",
                "stage_elapsed_s",
                "stage_progress",
                "valve_pct",
            )
            cov_ok = np.isfinite(v_cov)
        else:
            x_primary = np.column_stack(
                [
                    prev_p_bar_s,
                    dt_p_s,
                    st_elap_s,
                    st_prog_s,
                ]
            )
            feat_primary = (
                "prev_pressure_bar",
                "dt_pressure_s",
                "stage_elapsed_s",
                "stage_progress",
            )
            cov_ok = np.ones(m, dtype=bool)
        x_nolag = np.empty((m, 0), dtype=np.float64)
        feat_nolag: tuple[str, ...] = ()
        eligible = st_mask & p_valid_s & p_tgt & lag_ok & cov_ok & np.isfinite(prog)
        if include_reasons:
            miss_p = st_mask & (~p_valid_s)
            miss_f = st_mask & p_valid_s & (~p_tgt)
            miss_lag = st_mask & p_tgt & (~lag_ok)
            miss_v = st_mask & p_tgt & lag_ok & (~cov_ok)
            reasons[miss_p] = f"missing_measured_pressure_{stage}"
            reasons[miss_f] = f"held_pressure_not_fresh_{stage}"
            reasons[miss_lag] = f"insufficient_pressure_points_for_rate_{stage}"
            reasons[miss_v] = f"missing_valve_covariate_{stage}"
        gap_dt = series.dt_pressure_fresh_s if row_idx is None else _sl(series.dt_pressure_fresh_s)
        anom_sign = -1.0  # pred - obs (unexpected pressure drop is positive!)

    elif family == "valve":
        v_valid_s = _sl(series.valve_valid)
        v_fresh_s = _sl(series.valve_fresh)
        v_pct_s = _sl(series.valve_pct)
        p_valid_s = _sl(series.pressure_valid)
        p_bar_s = _sl(series.pressure_bar)
        pre_p_s = _sl(series.pre_stage_press_bar)
        prev_p_ok_s = _sl(series.prev_pressure_valid)
        prev_p_bar_s = _sl(series.prev_pressure_bar)
        dt_p_s = _sl(series.dt_pressure_s)
        st_elap_s = _sl(series.stage_elapsed_s)
        st_prog_s = _sl(series.stage_progress)

        v_tgt = v_fresh_s if require_fresh_target else v_valid_s
        y_val = v_pct_s
        prog = st_prog_s
        p_deficit = pre_p_s - p_bar_s
        lag_ok = prev_p_ok_s & (dt_p_s > 0.0) & (dt_p_s <= float(max_pressure_gap_s))
        dp_dt = np.where(lag_ok, (p_bar_s - prev_p_bar_s) / np.maximum(dt_p_s, 1.0), np.nan)
        x_primary = np.column_stack(
            [
                pre_p_s,
                p_bar_s,
                p_deficit,
                dp_dt,
                st_prog_s,
                st_elap_s,
            ]
        )
        x_nolag = np.column_stack(
            [
                pre_p_s,
                p_bar_s,
                p_deficit,
                st_prog_s,
                st_elap_s,
            ]
        )
        feat_primary = (
            "target_press_bar",
            "pressure_bar",
            "press_deficit_bar",
            "dp_dt_bar_per_s",
            "stage_progress",
            "stage_elapsed_s",
        )
        feat_nolag = (
            "target_press_bar",
            "pressure_bar",
            "press_deficit_bar",
            "stage_progress",
            "stage_elapsed_s",
        )
        fin_pre_p = np.isfinite(pre_p_s)
        eligible = st_mask & v_valid_s & v_tgt & p_valid_s & fin_pre_p & np.isfinite(prog)
        if include_reasons:
            miss_v = st_mask & (~v_valid_s)
            miss_f = st_mask & v_valid_s & (~v_tgt)
            miss_p = st_mask & v_tgt & (~p_valid_s)
            miss_ref = st_mask & v_tgt & p_valid_s & (~fin_pre_p)
            reasons[miss_v] = f"missing_valve_{stage}"
            reasons[miss_f] = f"held_valve_not_fresh_{stage}"
            reasons[miss_p] = f"missing_measured_pressure_{stage}"
            reasons[miss_ref] = f"missing_target_pressure_ref_{stage}"
        gap_dt = series.dt_valve_fresh_s if row_idx is None else _sl(series.dt_valve_fresh_s)
        anom_sign = 1.0  # obs - pred (higher than expected valve compensation)
        rate_scale = np.ones(m, dtype=np.float64)

    elif family == "tp_pprog":
        t_valid_s = _sl(series.temp_valid)
        t_fresh_s = _sl(series.temp_fresh)
        t_c_s = _sl(series.temp_c)
        pre_temp_s = _sl(series.pre_stage_temp_c)
        pre_slope_s = _sl(series.pre_stage_slope_c)
        p_valid_s = _sl(series.pressure_valid)
        p_bar_s = _sl(series.pressure_bar)
        pre_p_s = _sl(series.pre_stage_press_bar)
        st_prog_s = _sl(series.stage_progress)

        t_tgt = t_fresh_s if require_fresh_target else t_valid_s
        y_val = t_c_s - pre_temp_s
        prog = st_prog_s  # pressure-drop progress in P3A and P4A
        x_primary = np.column_stack(
            [
                st_prog_s,
                p_bar_s,
                pre_temp_s,
                pre_slope_s,
                pre_p_s,
            ]
        )
        x_nolag = np.empty((m, 0), dtype=np.float64)
        feat_primary = (
            "pressure_drop_progress",
            "pressure_bar",
            "pre_stage_temp_c",
            "pre_stage_slope_c",
            "pre_stage_press_bar",
        )
        feat_nolag = ()
        fin_pre_t = np.isfinite(pre_temp_s)
        fin_pre_p = np.isfinite(pre_p_s)
        eligible = st_mask & t_valid_s & t_tgt & fin_pre_t & p_valid_s & fin_pre_p & np.isfinite(prog)
        if include_reasons:
            miss_t = st_mask & (~t_valid_s)
            miss_f = st_mask & t_valid_s & (~t_tgt)
            miss_p = st_mask & t_tgt & (~p_valid_s)
            miss_ref = st_mask & t_tgt & p_valid_s & ((~fin_pre_t) | (~fin_pre_p))
            reasons[miss_t] = f"missing_temp_{stage}"
            reasons[miss_f] = f"held_temp_not_fresh_{stage}"
            reasons[miss_p] = f"missing_measured_pressure_{stage}"
            reasons[miss_ref] = f"missing_pre_stage_ref_{stage}"
        gap_dt = series.dt_temp_fresh_s if row_idx is None else _sl(series.dt_temp_fresh_s)
        anom_sign = 1.0
        rate_scale = np.ones(m, dtype=np.float64)

    elif family == "tp_time":
        t_valid_s = _sl(series.temp_valid)
        t_fresh_s = _sl(series.temp_fresh)
        t_c_s = _sl(series.temp_c)
        pre_temp_s = _sl(series.pre_stage_temp_c)
        pre_slope_s = _sl(series.pre_stage_slope_c)
        st_elap_s = _sl(series.stage_elapsed_s)

        t_tgt = t_fresh_s if require_fresh_target else t_valid_s
        y_val = t_c_s - pre_temp_s
        prog = np.clip(st_elap_s / max(1.0, float(time_scale_s)), 0.0, 1.0)
        x_primary = np.column_stack(
            [
                st_elap_s,
                pre_temp_s,
                pre_slope_s,
            ]
        )
        x_nolag = np.empty((m, 0), dtype=np.float64)
        feat_primary = ("stage_elapsed_s", "pre_stage_temp_c", "pre_stage_slope_c")
        feat_nolag = ()
        fin_pre_t = np.isfinite(pre_temp_s)
        eligible = st_mask & t_valid_s & t_tgt & fin_pre_t & np.isfinite(st_elap_s)
        if include_reasons:
            miss_t = st_mask & (~t_valid_s)
            miss_f = st_mask & t_valid_s & (~t_tgt)
            miss_ref = st_mask & t_tgt & (~fin_pre_t)
            reasons[miss_t] = f"missing_temp_{stage}"
            reasons[miss_f] = f"held_temp_not_fresh_{stage}"
            reasons[miss_ref] = f"missing_pre_thermal_ref_{stage}"
        gap_dt = series.dt_temp_fresh_s if row_idx is None else _sl(series.dt_temp_fresh_s)
        anom_sign = 1.0
        rate_scale = np.ones(m, dtype=np.float64)

    else:
        raise ValueError(f"Unsupported residual family: {family!r}")

    return {
        "st_mask": st_mask,
        "eligible": eligible,
        "y_val": y_val,
        "prog": prog,
        "rate_scale": rate_scale,
        "x_primary": x_primary,
        "x_nolag": x_nolag,
        "feat_primary": feat_primary,
        "feat_nolag": feat_nolag,
        "gap_dt": gap_dt,
        "anom_sign": anom_sign,
        "reasons": reasons,
    }


def fit_stage_residual_model(
    train_series: CausalResidualSeries,
    family: str,
    stage: str,
    *,
    predictor_mode: str = "ridge",
    model_cfg: Mapping[str, Any],
    valve_active_p3b_hint: bool | None = None,
) -> StageResidualModelParams:
    """Fit stage median baseline, optional Ridge head, time-blocked CV diagnostics, and directional scales."""
    ridge_alpha = float(model_cfg.get("ridge_alpha", 1.0))
    scale_floor = float(model_cfg.get("scale_floor", 0.25))
    max_gap = float(model_cfg.get("max_valid_gap_s", 15.0))
    max_p_gap = float(model_cfg.get("max_pressure_gap_s", 60.0))
    n_bins = int(model_cfg.get("p3a_prog_bins", 12)) if stage == "P3A" else int(model_cfg.get("n_prog_bins", 20))
    min_bin = int(model_cfg.get("min_bin_samples", 5))
    n_cv = int(model_cfg.get("n_cv_blocks", 3))
    min_cycles = int(model_cfg.get("min_fit_cycles", 5))
    min_rows = int(model_cfg.get("min_fit_rows", 10))
    min_f_std = float(model_cfg.get("min_feature_std", 1.0e-8))
    min_t_std = float(model_cfg.get("min_target_std", 1.0e-6))
    v_min_std = float(model_cfg.get("valve_active_min_std", 0.1))
    v_min_p99 = float(model_cfg.get("valve_active_min_p99", 1.0))
    req_fresh = bool(model_cfg.get("require_fresh_target", True))
    time_scale_s = float(model_cfg.get("p3a_max_dur_s", 150.0)) if stage == "P3A" else float(model_cfg.get("p4a_late_max_tau_s", 30.0))

    st_code = STAGE_TO_CODE[stage]
    st_rows_idx = np.flatnonzero(train_series.stage_code == st_code)
    if st_rows_idx.size == 0:
        return StageResidualModelParams(
            family=family,
            stage=stage,
            active=False,
            status="not_applicable",
            reason=f"no_observations_in_stage_{stage}",
            predictor_mode=predictor_mode,
            bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
            bin_medians=np.zeros(n_bins, dtype=np.float64),
            global_median=0.0,
            time_scale_s=time_scale_s,
            scale_pos=scale_floor,
            scale_neg=scale_floor,
            scale_pos_late=scale_floor,
            scale_neg_late=scale_floor,
        )

    # Check 1Hz observation-level valve channel activity strictly on fit observations
    # (never impute missing/constant as 0; never rely on cycle-mean std which shrinks by sqrt(T)).
    v_ok_st = train_series.valve_valid[st_rows_idx]
    v_stage_vals = train_series.valve_pct[st_rows_idx][v_ok_st]
    valve_stage_active = False
    if v_stage_vals.size >= max(min_rows, 10):
        v_std = float(np.std(v_stage_vals, ddof=1))
        v_p99 = float(np.percentile(v_stage_vals, 99.0))
        v_fresh_st = train_series.valve_fresh[st_rows_idx]
        v_fresh_n = int(np.sum(v_fresh_st))
        v_fresh_cyc = int(np.unique(train_series.cycle_pos[st_rows_idx][v_fresh_st]).size)
        if (
            math.isfinite(v_std)
            and v_std >= v_min_std
            and v_p99 >= v_min_p99
            and v_fresh_n >= min_rows
            and v_fresh_cyc >= min_cycles
        ):
            valve_stage_active = True

    if family == "valve" and not valve_stage_active:
        return StageResidualModelParams(
            family=family,
            stage=stage,
            active=False,
            status="not_applicable",
            reason=f"valve_inactive_or_constant_{stage}",
            predictor_mode=predictor_mode,
            bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
            bin_medians=np.zeros(n_bins, dtype=np.float64),
            global_median=0.0,
            time_scale_s=time_scale_s,
            scale_pos=scale_floor,
            scale_neg=scale_floor,
            scale_pos_late=scale_floor,
            scale_neg_late=scale_floor,
        )

    if stage == "P4A":
        rel_t0_st = train_series.rel_t0_s[st_rows_idx]
        p4a_gate_st = (
            train_series.before_unload[st_rows_idx]
            & np.isfinite(rel_t0_st)
            & (rel_t0_st >= 0.0)
            & ((rel_t0_st <= 20.0) | train_series.late_gate_ok[st_rows_idx])
            & (rel_t0_st <= 30.0)
        )
        st_mask_idx = st_rows_idx[p4a_gate_st]
    else:
        st_mask_idx = st_rows_idx

    design = _extract_stage_design(
        train_series,
        family,
        stage,
        max_valid_gap_s=max_gap,
        max_pressure_gap_s=max_p_gap,
        require_fresh_target=req_fresh,
        valve_cov_active=valve_stage_active,
        time_scale_s=time_scale_s,
        row_idx=st_mask_idx,
        include_reasons=False,
    )
    elig = design["eligible"]
    y_val = design["y_val"]
    prog = design["prog"]
    rate_scale = design["rate_scale"]
    x_pri = design["x_primary"]
    x_nolag = design["x_nolag"]

    fit_ix = np.flatnonzero(elig & np.isfinite(y_val))
    fit_cpos = train_series.cycle_pos[st_mask_idx][fit_ix]
    fit_cycles = np.unique(fit_cpos)
    n_fit_cyc = int(fit_cycles.size)
    n_fit_rows = int(fit_ix.size)

    if n_fit_cyc < min_cycles or n_fit_rows < min_rows:
        return StageResidualModelParams(
            family=family,
            stage=stage,
            active=False,
            status="insufficient_samples",
            reason=f"insufficient_{family}_{stage}_cyc={n_fit_cyc}_rows={n_fit_rows}",
            predictor_mode=predictor_mode,
            bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
            bin_medians=np.zeros(n_bins, dtype=np.float64),
            global_median=0.0,
            time_scale_s=time_scale_s,
            fit_cycle_n=n_fit_cyc,
            fit_row_n=n_fit_rows,
            scale_pos=scale_floor,
            scale_neg=scale_floor,
            scale_pos_late=scale_floor,
            scale_neg_late=scale_floor,
        )

    if family == "valve":
        t_sd = float(np.std(y_val[fit_ix], ddof=1))
        if not math.isfinite(t_sd) or t_sd <= min_t_std:
            return StageResidualModelParams(
                family=family,
                stage=stage,
                active=False,
                status="degenerate",
                reason=f"constant_target_{family}_{stage}",
                predictor_mode=predictor_mode,
                bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
                bin_medians=np.zeros(n_bins, dtype=np.float64),
                global_median=0.0,
                time_scale_s=time_scale_s,
                fit_cycle_n=n_fit_cyc,
                fit_row_n=n_fit_rows,
                scale_pos=scale_floor,
                scale_neg=scale_floor,
                scale_pos_late=scale_floor,
                scale_neg_late=scale_floor,
            )

    # Time-blocked CV on chronological cycles to evaluate baseline vs Ridge & calibrate honest out-of-block scales.
    sorted_cycs = np.sort(fit_cycles)
    eff_cv = min(max(1, n_cv), n_fit_cyc)
    cv_pred_base = np.full(n_fit_rows, np.nan, dtype=np.float64)
    cv_pred_ridge = np.full(n_fit_rows, np.nan, dtype=np.float64)
    y_fit = y_val[fit_ix]
    prog_fit = prog[fit_ix]
    rscale_fit = rate_scale[fit_ix]
    xp_fit = x_pri[fit_ix]
    xn_fit = x_nolag[fit_ix]

    def _fit_and_pred_pair(
        tr_mask: np.ndarray,
        va_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        y_tr_norm = y_fit[tr_mask] / np.where(rscale_fit[tr_mask] > 0.0, rscale_fit[tr_mask], 1.0)
        edges_b, med_b, _ = _fit_binned_median_curve(prog_fit[tr_mask], y_tr_norm, n_bins, min_bin, 0.0)
        base_tr = _lookup_progress_curve(prog_fit[tr_mask], edges_b, med_b) * rscale_fit[tr_mask]
        base_va = _lookup_progress_curve(prog_fit[va_mask], edges_b, med_b) * rscale_fit[va_mask]
        if predictor_mode == "median_baseline":
            return base_va, base_va
        res_tr = y_fit[tr_mask] - base_tr
        h_pri = _fit_ridge_head(
            xp_fit[tr_mask],
            res_tr,
            design["feat_primary"],
            ridge_alpha=ridge_alpha,
            min_feature_std=min_f_std,
            min_fit_rows=min_rows,
        )
        h_nol = (
            _fit_ridge_head(
                xn_fit[tr_mask],
                res_tr,
                design["feat_nolag"],
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=min_rows,
            )
            if xn_fit.shape[1] > 0
            else None
        )
        corr_va = _predict_ridge_head(xp_fit[va_mask], h_pri)
        miss_corr = ~np.isfinite(corr_va)
        if np.any(miss_corr) and h_nol is not None:
            corr_va[miss_corr] = _predict_ridge_head(xn_fit[va_mask][miss_corr], h_nol)
        ridge_va = np.where(np.isfinite(corr_va), base_va + corr_va, base_va)
        return base_va, ridge_va

    if eff_cv >= 2:
        blocks = np.array_split(sorted_cycs, eff_cv)
        cyc_to_fold = np.full(train_series.n_cycles, -1, dtype=np.int64)
        for f_ix, blk in enumerate(blocks):
            cyc_to_fold[blk] = f_ix
        row_fold = cyc_to_fold[fit_cpos]
        for f_ix in range(len(blocks)):
            va_m = row_fold == f_ix
            tr_m = ~va_m
            if np.sum(tr_m) < min_rows or not np.any(va_m):
                continue
            b_va, r_va = _fit_and_pred_pair(tr_m, va_m)
            cv_pred_base[va_m] = b_va
            cv_pred_ridge[va_m] = r_va

    # Fit full-train baseline & Ridge heads.
    y_norm_all = y_fit / np.where(rscale_fit > 0.0, rscale_fit, 1.0)
    edges_full, med_full, gmed_full = _fit_binned_median_curve(prog_fit, y_norm_all, n_bins, min_bin, 0.0)
    base_full = _lookup_progress_curve(prog_fit, edges_full, med_full) * rscale_fit

    head_pri: LinearHeadParams | None = None
    head_nol: LinearHeadParams | None = None
    if predictor_mode == "ridge":
        res_full = y_fit - base_full
        head_pri = _fit_ridge_head(
            xp_fit,
            res_full,
            design["feat_primary"],
            ridge_alpha=ridge_alpha,
            min_feature_std=min_f_std,
            min_fit_rows=min_rows,
        )
        if xn_fit.shape[1] > 0:
            head_nol = _fit_ridge_head(
                xn_fit,
                res_full,
                design["feat_nolag"],
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=min_rows,
            )

    corr_full = _predict_ridge_head(xp_fit, head_pri) if predictor_mode == "ridge" else np.zeros(n_fit_rows)
    if predictor_mode == "ridge" and head_nol is not None:
        miss_cf = ~np.isfinite(corr_full)
        if np.any(miss_cf):
            corr_full[miss_cf] = _predict_ridge_head(xn_fit[miss_cf], head_nol)
    pred_full = np.where(np.isfinite(corr_full), base_full + corr_full, base_full)

    # Prefer out-of-block CV predictions when complete, else fallback to full-train predictions.
    use_cv = np.all(np.isfinite(cv_pred_ridge))
    ref_pred = cv_pred_ridge if use_cv else pred_full
    anom_sign = float(design["anom_sign"])
    signed_cv_resid = anom_sign * (y_fit - ref_pred)

    if stage == "P4A":
        rel_fit = train_series.rel_t0_s[st_mask_idx][fit_ix]
        early_m = np.isfinite(rel_fit) & (rel_fit <= 20.0)
        late_m = np.isfinite(rel_fit) & (rel_fit >= 21.0)
        center_e, sp_e, sn_e = _estimate_directional_scales(
            signed_cv_resid[early_m] if np.any(early_m) else signed_cv_resid,
            scale_floor=scale_floor,
        )
        if int(np.sum(late_m)) >= min_rows:
            center_l, sp_l, sn_l = _estimate_directional_scales(signed_cv_resid[late_m], scale_floor=scale_floor)
        else:
            center_l, sp_l, sn_l = center_e, sp_e, sn_e
    else:
        center_e, sp_e, sn_e = _estimate_directional_scales(signed_cv_resid, scale_floor=scale_floor)
        center_l, sp_l, sn_l = center_e, sp_e, sn_e

    cv_ok = np.isfinite(cv_pred_base) & np.isfinite(cv_pred_ridge)
    if np.any(cv_ok):
        err_base = y_fit[cv_ok] - cv_pred_base[cv_ok]
        err_ridge = y_fit[cv_ok] - cv_pred_ridge[cv_ok]
        cv_base_rmse = float(np.sqrt(np.mean(err_base * err_base)))
        cv_ridge_rmse = float(np.sqrt(np.mean(err_ridge * err_ridge)))
        cv_base_mae = float(np.mean(np.abs(err_base)))
        cv_ridge_mae = float(np.mean(np.abs(err_ridge)))
    else:
        err_base = y_fit - base_full
        err_ridge = y_fit - pred_full
        cv_base_rmse = float(np.sqrt(np.mean(err_base * err_base)))
        cv_ridge_rmse = float(np.sqrt(np.mean(err_ridge * err_ridge)))
        cv_base_mae = float(np.mean(np.abs(err_base)))
        cv_ridge_mae = float(np.mean(np.abs(err_ridge)))

    diag = {
        "fit_cycle_n": n_fit_cyc,
        "fit_row_n": n_fit_rows,
        "valve_covariate_active": bool(valve_stage_active),
        "cv_used_out_of_block": bool(use_cv),
        "cv_blocks": int(eff_cv),
        "cv_base_rmse": round(cv_base_rmse, 6),
        "cv_ridge_rmse": round(cv_ridge_rmse, 6),
        "cv_base_mae": round(cv_base_mae, 6),
        "cv_ridge_mae": round(cv_ridge_mae, 6),
        "resid_center": round(center_e, 6),
        "scale_pos": round(sp_e, 6),
        "scale_neg": round(sn_e, 6),
        "scale_pos_late": round(sp_l, 6),
        "scale_neg_late": round(sn_l, 6),
    }

    return StageResidualModelParams(
        family=family,
        stage=stage,
        active=True,
        status="ok",
        reason="ok",
        predictor_mode=predictor_mode,
        bin_edges=edges_full,
        bin_medians=med_full,
        global_median=gmed_full,
        time_scale_s=time_scale_s,
        primary_head=head_pri,
        nolag_head=head_nol,
        valve_covariate_active=valve_stage_active,
        resid_center=center_e,
        scale_pos=sp_e,
        scale_neg=sn_e,
        scale_pos_late=sp_l,
        scale_neg_late=sn_l,
        resid_center_late=center_l,
        fit_cycle_n=n_fit_cyc,
        fit_row_n=n_fit_rows,
        diagnostics=diag,
    )


def score_stage_residuals(
    eval_series: CausalResidualSeries,
    params: StageResidualModelParams,
    model_cfg: Mapping[str, Any],
    *,
    stage_only: bool = False,
    include_reasons: bool = True,
) -> StageResidualResult:
    """Evaluate causal predictions, signed residuals, and directional z-scores for one stage."""
    m = eval_series.n_rows
    if not params.active or m == 0:
        return StageResidualResult(
            scorable_mask=np.zeros(m, dtype=bool),
            predicted=np.full(m, np.nan, dtype=np.float64),
            baseline_pred=np.full(m, np.nan, dtype=np.float64),
            signed_resid=np.full(m, np.nan, dtype=np.float64),
            z_pos=np.full(m, np.nan, dtype=np.float64),
            z_neg=np.full(m, np.nan, dtype=np.float64),
            cusum_gap_dt=np.full(m, np.nan, dtype=np.float64),
            unscorable_reason=np.full(m, params.reason or "stage_inactive", dtype=object),
        )

    max_gap = float(model_cfg.get("max_valid_gap_s", 15.0))
    max_p_gap = float(model_cfg.get("max_pressure_gap_s", 60.0))
    req_fresh = bool(model_cfg.get("require_fresh_target", True))

    if stage_only:
        st_mask = eval_series.stage_code == STAGE_TO_CODE[params.stage]
        if params.stage == "P4A":
            st_mask = (
                st_mask
                & eval_series.before_unload
                & np.isfinite(eval_series.rel_t0_s)
                & (eval_series.rel_t0_s >= 0.0)
                & ((eval_series.rel_t0_s <= 20.0) | eval_series.late_gate_ok)
                & (eval_series.rel_t0_s <= 30.0)
            )
        st_idx = np.flatnonzero(st_mask)
        if params.family == "pressure":
            full_gap_dt = eval_series.dt_pressure_fresh_s
        elif params.family == "valve":
            full_gap_dt = eval_series.dt_valve_fresh_s
        else:
            full_gap_dt = eval_series.dt_temp_fresh_s

        scorable_full = np.zeros(m, dtype=bool)
        phys_full = np.full(m, np.nan, dtype=np.float64)
        base_full = np.full(m, np.nan, dtype=np.float64)
        resid_full = np.full(m, np.nan, dtype=np.float64)
        zp_full = np.full(m, np.nan, dtype=np.float64)
        zn_full = np.full(m, np.nan, dtype=np.float64)
        reasons_full = np.full(m, "", dtype=object)
        if st_idx.size == 0:
            return StageResidualResult(
                scorable_mask=scorable_full,
                predicted=phys_full,
                baseline_pred=base_full,
                signed_resid=resid_full,
                z_pos=zp_full,
                z_neg=zn_full,
                cusum_gap_dt=full_gap_dt,
                unscorable_reason=reasons_full,
            )

        design = _extract_stage_design(
            eval_series,
            params.family,
            params.stage,
            max_valid_gap_s=max_gap,
            max_pressure_gap_s=max_p_gap,
            require_fresh_target=req_fresh,
            valve_cov_active=params.valve_covariate_active,
            time_scale_s=params.time_scale_s,
            row_idx=st_idx,
            include_reasons=include_reasons,
        )
        elig = design["eligible"]
        y_val = design["y_val"]
        prog = design["prog"]
        rate_scale = design["rate_scale"]
        x_pri = design["x_primary"]
        x_nol = design["x_nolag"]

        base_pred = _lookup_progress_curve(prog, params.bin_edges, params.bin_medians) * rate_scale
        pred = base_pred.copy()
        if params.predictor_mode == "ridge" and params.primary_head is not None:
            corr = _predict_ridge_head(x_pri, params.primary_head)
            if params.nolag_head is not None:
                miss = (~np.isfinite(corr)) & elig
                if np.any(miss):
                    corr[miss] = _predict_ridge_head(x_nol[miss], params.nolag_head)
            use_r = np.isfinite(corr)
            pred[use_r] = base_pred[use_r] + corr[use_r]

        scorable_sub = elig & np.isfinite(y_val) & np.isfinite(pred)
        sub_m = int(st_idx.size)
        sr_sub = np.full(sub_m, np.nan, dtype=np.float64)
        zp_sub = np.full(sub_m, np.nan, dtype=np.float64)
        zn_sub = np.full(sub_m, np.nan, dtype=np.float64)
        anom_sign = float(design["anom_sign"])
        sr_sub[scorable_sub] = anom_sign * (y_val[scorable_sub] - pred[scorable_sub])

        if params.stage == "P4A":
            rel_sub = eval_series.rel_t0_s[st_idx]
            late_m = scorable_sub & np.isfinite(rel_sub) & (rel_sub >= 21.0)
            early_m = scorable_sub & (~late_m)
            if np.any(early_m):
                zp_sub[early_m] = (sr_sub[early_m] - params.resid_center) / params.scale_pos
                zn_sub[early_m] = (params.resid_center - sr_sub[early_m]) / params.scale_neg
            if np.any(late_m):
                zp_sub[late_m] = (sr_sub[late_m] - params.resid_center_late) / params.scale_pos_late
                zn_sub[late_m] = (params.resid_center_late - sr_sub[late_m]) / params.scale_neg_late
        else:
            zp_sub[scorable_sub] = (sr_sub[scorable_sub] - params.resid_center) / params.scale_pos
            zn_sub[scorable_sub] = (params.resid_center - sr_sub[scorable_sub]) / params.scale_neg

        if params.family in ("temp", "tp_pprog", "tp_time"):
            phys_sub = eval_series.pre_stage_temp_c[st_idx] + pred
        elif params.family == "pressure":
            phys_sub = eval_series.prev_pressure_bar[st_idx] + pred
        else:
            phys_sub = pred

        scorable_full[st_idx] = scorable_sub
        phys_full[st_idx] = phys_sub
        base_full[st_idx] = base_pred
        resid_full[st_idx] = sr_sub
        zp_full[st_idx] = zp_sub
        zn_full[st_idx] = zn_sub
        if include_reasons:
            reasons_full[st_idx] = design["reasons"]
        return StageResidualResult(
            scorable_mask=scorable_full,
            predicted=phys_full,
            baseline_pred=base_full,
            signed_resid=resid_full,
            z_pos=zp_full,
            z_neg=zn_full,
            cusum_gap_dt=full_gap_dt,
            unscorable_reason=reasons_full,
        )

    design = _extract_stage_design(
        eval_series,
        params.family,
        params.stage,
        max_valid_gap_s=max_gap,
        max_pressure_gap_s=max_p_gap,
        require_fresh_target=req_fresh,
        valve_cov_active=params.valve_covariate_active,
        time_scale_s=params.time_scale_s,
        include_reasons=include_reasons,
    )
    elig = design["eligible"]
    y_val = design["y_val"]
    prog = design["prog"]
    rate_scale = design["rate_scale"]
    x_pri = design["x_primary"]
    x_nol = design["x_nolag"]
    reasons = design["reasons"] if include_reasons else np.full(m, "", dtype=object)

    base_pred = _lookup_progress_curve(prog, params.bin_edges, params.bin_medians) * rate_scale
    pred = base_pred.copy()
    if params.predictor_mode == "ridge" and params.primary_head is not None:
        corr = _predict_ridge_head(x_pri, params.primary_head)
        if params.nolag_head is not None:
            miss = (~np.isfinite(corr)) & elig
            if np.any(miss):
                corr[miss] = _predict_ridge_head(x_nol[miss], params.nolag_head)
        use_r = np.isfinite(corr)
        pred[use_r] = base_pred[use_r] + corr[use_r]

    scorable = elig & np.isfinite(y_val) & np.isfinite(pred)
    signed_resid = np.full(m, np.nan, dtype=np.float64)
    z_pos = np.full(m, np.nan, dtype=np.float64)
    z_neg = np.full(m, np.nan, dtype=np.float64)

    anom_sign = float(design["anom_sign"])
    signed_resid[scorable] = anom_sign * (y_val[scorable] - pred[scorable])

    if params.stage == "P4A":
        late_m = scorable & np.isfinite(eval_series.rel_t0_s) & (eval_series.rel_t0_s >= 21.0)
        early_m = scorable & (~late_m)
        if np.any(early_m):
            z_pos[early_m] = (signed_resid[early_m] - params.resid_center) / params.scale_pos
            z_neg[early_m] = (params.resid_center - signed_resid[early_m]) / params.scale_neg
        if np.any(late_m):
            z_pos[late_m] = (signed_resid[late_m] - params.resid_center_late) / params.scale_pos_late
            z_neg[late_m] = (params.resid_center_late - signed_resid[late_m]) / params.scale_neg_late
    else:
        z_pos[scorable] = (signed_resid[scorable] - params.resid_center) / params.scale_pos
        z_neg[scorable] = (params.resid_center - signed_resid[scorable]) / params.scale_neg

    # Convert physical target prediction into observable signal space for diagnostics.
    phys_pred = pred.copy()
    if params.family in ("temp", "tp_pprog", "tp_time"):
        phys_pred = eval_series.pre_stage_temp_c + pred
    elif params.family == "pressure":
        phys_pred = eval_series.prev_pressure_bar + pred

    return StageResidualResult(
        scorable_mask=scorable,
        predicted=phys_pred,
        baseline_pred=base_pred,
        signed_resid=signed_resid,
        z_pos=z_pos,
        z_neg=z_neg,
        cusum_gap_dt=design["gap_dt"],
        unscorable_reason=reasons,
    )


def compute_onesided_cusum(
    z_values: np.ndarray,
    obs_times_s: np.ndarray,
    cycle_pos: np.ndarray,
    stage_code: np.ndarray,
    valid_mask: np.ndarray,
    *,
    gap_dt_s: np.ndarray | None = None,
    tolerance_k: float = 0.5,
    max_valid_gap_s: float = 15.0,
) -> np.ndarray:
    """Compute strictly causal one-sided CUSUM ``S = max(0, S + z - k)`` in sequence order.

    Resets ``S = 0.0`` on cycle change, stage switch, or gap ``> max_valid_gap_s`` since
    the previous valid update. Rows with ``valid_mask == False`` do not update CUSUM and emit NaN.
    """
    n = z_values.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or not np.any(valid_mask):
        return out

    idx_ok = np.flatnonzero(valid_mask & np.isfinite(z_values) & np.isfinite(obs_times_s))
    if idx_ok.size == 0:
        return out

    k_val = float(tolerance_k)
    max_gap = float(max_valid_gap_s)
    z_ok = z_values[idx_ok]
    t_ok = obs_times_s[idx_ok]
    c_ok = cycle_pos[idx_ok]
    s_ok = stage_code[idx_ok]
    n_ok = int(idx_ok.size)

    reset_arr = np.zeros(n_ok, dtype=bool)
    reset_arr[0] = True
    if n_ok > 1:
        dt = t_ok[1:] - t_ok[:-1]
        r_sub = (c_ok[1:] != c_ok[:-1]) | (s_ok[1:] != s_ok[:-1]) | (dt > max_gap)
        if gap_dt_s is not None:
            g_ok = gap_dt_s[idx_ok[1:]]
            r_sub |= np.isfinite(g_ok) & (g_ok > max_gap)
        reset_arr[1:] = r_sub

    z_list = z_ok.tolist()
    r_list = reset_arr.tolist()
    s_out = [0.0] * n_ok
    cur_s = 0.0
    for k_i in range(n_ok):
        if r_list[k_i]:
            cur_s = 0.0
        cur_s = cur_s + float(z_list[k_i]) - k_val
        if cur_s < 0.0:
            cur_s = 0.0
        s_out[k_i] = cur_s

    out[idx_ok] = np.asarray(s_out, dtype=np.float64)
    return out


def compute_cross_cycle_cusum(
    cycles_df: pd.DataFrame,
    summary_z: np.ndarray,
    *,
    tolerance_k: float = 0.5,
    long_stop_gap_s: float = 1800.0,
    allow_unconfirmed_machine_segments: bool = False,
    control_temp_rise_z: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute supplementary cross-cycle one-sided CUSUM with strict identity/continuity resets.

    Each cycle contributes at most one standardized residual summary. Accumulation resets on:
    - missing or changed ``capsule_id`` / ``bladder_id`` (unless ``allow_unconfirmed_machine_segments=True``),
    - changed ``recipe_id`` / ``process_id`` (when present),
    - restart flag (``p0_restart_flag == 1``) or ``start_sec`` gap ``> long_stop_gap_s``,
    - non-consecutive ``cycle_idx`` (missing cycles) or unscorable cycle summary.

    Also computes a simple continuous early temperature-rise CUSUM control when
    ``control_temp_rise_z`` is provided, avoiding late (>20 s) normal warming.
    """
    n = len(cycles_df)
    if summary_z.shape != (n,):
        raise ValueError(f"summary_z shape {summary_z.shape} != ({n},)")
    if control_temp_rise_z is not None and control_temp_rise_z.shape != (n,):
        raise ValueError(f"control_temp_rise_z shape {control_temp_rise_z.shape} != ({n},)")

    if n == 0:
        return pd.DataFrame(
            columns=[
                "machine",
                "cycle_idx",
                "start_sec",
                "identity_confirmed",
                "segment_id",
                "reset_reason",
                "summary_z",
                "cross_cusum",
                "control_temp_rise_z",
                "cross_temp_rise_cusum",
            ]
        )

    machines = cycles_df["machine"].astype(str).to_numpy(dtype=object)
    cids = cycles_df["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cycles_df["start_sec"].to_numpy(dtype=np.float64)
    restarts = (
        cycles_df["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
        if "p0_restart_flag" in cycles_df.columns
        else np.zeros(n, dtype=bool)
    )

    cap_col = "capsule_id" if "capsule_id" in cycles_df.columns else ("bladder_id" if "bladder_id" in cycles_df.columns else None)
    rec_col = "recipe_id" if "recipe_id" in cycles_df.columns else ("process_id" if "process_id" in cycles_df.columns else None)
    caps = cycles_df[cap_col].fillna("").astype(str).to_numpy(dtype=object) if cap_col else np.full(n, "", dtype=object)
    recs = cycles_df[rec_col].fillna("").astype(str).to_numpy(dtype=object) if rec_col else np.full(n, "", dtype=object)

    cross_s = np.full(n, np.nan, dtype=np.float64)
    ctrl_s = np.full(n, np.nan, dtype=np.float64)
    seg_ids = np.zeros(n, dtype=np.int64)
    id_confirmed = np.zeros(n, dtype=bool)
    reset_reasons = np.full(n, "", dtype=object)

    cur_s = 0.0
    cur_ctrl = 0.0
    seg_id = 0
    prev_mc: str | None = None
    prev_cid: int | None = None
    prev_start: float | None = None
    prev_cap: str = ""
    prev_rec: str = ""
    k_val = float(tolerance_k)
    gap_lim = float(long_stop_gap_s)

    for i in range(n):
        mc = str(machines[i])
        cid = int(cids[i])
        st = float(starts[i])
        cap = str(caps[i]).strip()
        rec = str(recs[i]).strip()
        z_i = float(summary_z[i])
        has_id = bool(cap)
        id_confirmed[i] = has_id

        r_reason = ""
        if not has_id and not allow_unconfirmed_machine_segments:
            r_reason = "unconfirmed_capsule_identity"
        elif prev_mc is None or mc != prev_mc:
            r_reason = "machine_init"
        elif has_id and cap != prev_cap:
            r_reason = "capsule_changed"
        elif rec_col is not None and rec != prev_rec:
            r_reason = "recipe_changed"
        elif bool(restarts[i]) or (prev_start is not None and (st - prev_start) > gap_lim):
            r_reason = "restart_or_long_stop"
        elif prev_cid is not None and cid != prev_cid + 1:
            r_reason = "non_consecutive_cycle"
        elif not math.isfinite(z_i):
            r_reason = "unscorable_cycle_summary"

        if not has_id and not allow_unconfirmed_machine_segments:
            cur_s = 0.0
            cur_ctrl = 0.0
            seg_id += 1
            seg_ids[i] = seg_id
            reset_reasons[i] = r_reason
            prev_mc, prev_cid, prev_start, prev_cap, prev_rec = mc, cid, st, cap, rec
            continue

        if r_reason:
            cur_s = 0.0
            cur_ctrl = 0.0
            seg_id += 1
            reset_reasons[i] = r_reason

        seg_ids[i] = seg_id
        if math.isfinite(z_i):
            cur_s = max(0.0, cur_s + z_i - k_val)
            cross_s[i] = cur_s
        if control_temp_rise_z is not None:
            zc = float(control_temp_rise_z[i])
            if math.isfinite(zc):
                cur_ctrl = max(0.0, cur_ctrl + zc - k_val)
                ctrl_s[i] = cur_ctrl

        prev_mc, prev_cid, prev_start, prev_cap, prev_rec = mc, cid, st, cap, rec

    return pd.DataFrame(
        {
            "machine": machines,
            "cycle_idx": cids,
            "start_sec": starts,
            "identity_confirmed": id_confirmed,
            "segment_id": seg_ids,
            "reset_reason": reset_reasons,
            "summary_z": summary_z,
            "cross_cusum": cross_s,
            "control_temp_rise_z": (
                control_temp_rise_z
                if control_temp_rise_z is not None
                else np.full(n, np.nan, dtype=np.float64)
            ),
            "cross_temp_rise_cusum": ctrl_s,
        }
    )


__all__ = [
    "CausalResidualSeries",
    "LinearHeadParams",
    "PRESSURE_HOLD_STAGES",
    "RESIDUAL_FAMILY_STAGES",
    "STAGE_NAMES",
    "STAGE_TO_CODE",
    "StageResidualModelParams",
    "StageResidualResult",
    "TEMP_STAGES",
    "TP_STAGES",
    "VALVE_HOLD_STAGES",
    "compute_cross_cycle_cusum",
    "compute_onesided_cusum",
    "extract_causal_residual_inputs",
    "fit_stage_residual_model",
    "score_stage_residuals",
]
