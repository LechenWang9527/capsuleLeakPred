"""Round 3 (v3) hold-stage valve compensation cost (W1), pressure recovery (W2),
same-action joint anomaly (W3), and channel audit feature engineering (W0).

Module Dependency Rule
----------------------
Imports shared contracts only from ``capsule_leak_pred.evaluation.transfer_v3``
and reuses v2 regression/scaling utilities from ``capsule_leak_pred.features.residual_v2``.
Uses only NumPy, Pandas, and Python standard library (no sklearn/scipy).
Never branches on machine identifiers or reads quality labels.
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

from capsule_leak_pred.evaluation.transfer_v3 import (
    CAUSAL_OBS_COLUMNS_V3,
    TransferInputV3,
    estimate_measurement_resolution,
)
from capsule_leak_pred.features.residual_v2 import (
    STAGE_NAMES,
    STAGE_TO_CODE,
    VALVE_HOLD_STAGES,
    LinearHeadParams,
    _estimate_directional_scales,
    _fit_binned_median_curve,
    _fit_ridge_head,
    _lookup_progress_curve,
    _observations_from_bundle_curves,
    _predict_ridge_head,
    _vectorized_prev_in_cycle,
)

LOGGER = logging.getLogger(__name__)

HOLD_STAGES_V3: tuple[str, ...] = tuple(VALVE_HOLD_STAGES)
HOLD_STAGE_CODES_V3: frozenset[int] = frozenset(STAGE_TO_CODE[s] for s in HOLD_STAGES_V3)

W1_FEAT_PRIMARY: tuple[str, ...] = (
    "pre_press_deficit_bar",
    "pre_press_slope_bar_s",
    "stage_elapsed_s",
    "stage_progress",
    "setpoint_missing_flag",
)
W1_FEAT_NOLAG: tuple[str, ...] = (
    "pre_press_deficit_bar",
    "stage_elapsed_s",
    "stage_progress",
    "setpoint_missing_flag",
)
W2_FEAT_PRIMARY: tuple[str, ...] = (
    "actual_dt_s",
    "start_press_deficit_bar",
    "valve_delta_pct",
    "pre_press_slope_bar_s",
    "setpoint_missing_flag",
)
W2_FEAT_NOLAG: tuple[str, ...] = (
    "actual_dt_s",
    "start_press_deficit_bar",
    "valve_delta_pct",
    "setpoint_missing_flag",
)


@dataclass(frozen=True)
class HoldCompensationSeries:
    """Strictly causal hold-stage observation arrays sorted by (cycle_pos, arrival_time_s, obs_time_s)."""

    state_key: str
    n_cycles: int
    n_rows: int
    cycle_idx_by_pos: np.ndarray  # (N,) int64
    start_sec_by_pos: np.ndarray  # (N,) float64
    day_by_pos: np.ndarray  # (N,) int64
    p0_restart_by_pos: np.ndarray  # (N,) float64
    p0_init_temp_by_pos: np.ndarray  # (N,) float64
    last_obs_by_pos: np.ndarray  # (N,) float64
    last_arr_by_pos: np.ndarray  # (N,) float64
    cycle_pos: np.ndarray  # (M,) int64
    cycle_idx: np.ndarray  # (M,) int64
    obs_time_s: np.ndarray  # (M,) float64
    arrival_time_s: np.ndarray  # (M,) float64
    rel_start_s: np.ndarray  # (M,) float64
    rel_t0_s: np.ndarray  # (M,) float64
    stage: np.ndarray  # (M,) object
    stage_code: np.ndarray  # (M,) int64
    stage_block_id: np.ndarray  # (M,) int64
    stage_elapsed_s: np.ndarray  # (M,) float64
    stage_progress: np.ndarray  # (M,) float64
    pressure_bar: np.ndarray  # (M,) float64
    pressure_valid: np.ndarray  # (M,) bool
    pressure_fresh: np.ndarray  # (M,) bool
    pressure_target_bar: np.ndarray  # (M,) float64
    setpoint_missing_flag: np.ndarray  # (M,) float64 (0.0 known setpoint, 1.0 causal plateau)
    prev_pressure_bar: np.ndarray  # (M,) float64
    dt_pressure_s: np.ndarray  # (M,) float64
    prev_pressure_valid: np.ndarray  # (M,) bool
    pre_press_slope_bar_s: np.ndarray  # (M,) float64
    valve_pct: np.ndarray  # (M,) float64
    valve_valid: np.ndarray  # (M,) bool
    valve_fresh: np.ndarray  # (M,) bool
    prev_valve_pct: np.ndarray  # (M,) float64
    dt_valve_s: np.ndarray  # (M,) float64
    prev_valve_valid: np.ndarray  # (M,) bool
    non_monotonic_cycles: frozenset[int] = field(default_factory=frozenset)
    raw_valve_min: float = float("nan")
    raw_valve_max: float = float("nan")
    raw_valve_std: float = float("nan")
    raw_valve_min_step: float = float("nan")
    fresh_rate_hold: float = float("nan")
    fresh_rate_p4a: float = float("nan")
    default_arrival_delay_s: float = 0.0


@dataclass(frozen=True)
class StageW1Params:
    """Frozen fit-fold parameters for one hold stage W1 valve residual & 30s integral."""

    stage: str
    active: bool
    status: str
    reason: str
    bin_edges: np.ndarray
    bin_medians: np.ndarray
    global_median: float
    primary_head: LinearHeadParams | None
    nolag_head: LinearHeadParams | None
    resid_center: float
    scale_pos: float
    cost_center: float
    cost_scale_pos: float
    valve_resolution: float
    action_delta_q90: float
    action_delta_thr: float
    valve_p01: float
    valve_p99: float
    valve_std: float
    fit_cycle_n: int
    fit_row_n: int
    fit_action_n: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageW2Params:
    """Frozen fit-fold parameters for one hold stage W2 5-7s pressure recovery predictor."""

    stage: str
    active: bool
    status: str
    reason: str
    primary_head: LinearHeadParams | None
    nolag_head: LinearHeadParams | None
    deficit_center: float
    deficit_scale_pos: float
    fit_cycle_n: int
    fit_action_n: int
    fit_matched_n: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageCompModelParams:
    """Combined frozen W1 + W2 stage parameters for one hold stage."""

    stage: str
    w1: StageW1Params
    w2: StageW2Params


@dataclass(frozen=True)
class StageCompEvalResult:
    """Strictly causal evaluated W1, W2, and W3 quantities for one hold stage."""

    stage: str
    row_idx: np.ndarray  # indices into HoldCompensationSeries (M_st,)
    w1_eligible: np.ndarray  # (M_st,) bool
    w1_predicted: np.ndarray  # (M_st,) float64
    w1_signed_resid: np.ndarray  # (M_st,) float64
    w1_z: np.ndarray  # (M_st,) float64
    w1_reasons: np.ndarray  # (M_st,) object
    w1_cost_scorable: np.ndarray  # (M_st,) bool
    w1_cost_raw: np.ndarray  # (M_st,) float64
    w1_cost_z: np.ndarray  # (M_st,) float64
    w1_valid_dur_s: np.ndarray  # (M_st,) float64
    w1_cost_reasons: np.ndarray  # (M_st,) object
    # Detected actions in this stage (A,)
    action_row_idx: np.ndarray  # global index into HoldCompensationSeries
    action_local_idx: np.ndarray  # local index into row_idx (0..M_st-1)
    action_cycle_pos: np.ndarray  # (A,) int64
    action_cycle_idx: np.ndarray  # (A,) int64
    action_id: np.ndarray  # (A,) int64 (per-cycle 1-based)
    action_obs_time_s: np.ndarray  # (A,) float64
    action_arr_time_s: np.ndarray  # (A,) float64
    action_delta_v: np.ndarray  # (A,) float64
    action_start_p: np.ndarray  # (A,) float64
    action_start_deficit: np.ndarray  # (A,) float64
    action_pre_slope: np.ndarray  # (A,) float64
    action_sp_missing: np.ndarray  # (A,) float64
    action_w1_z: np.ndarray  # (A,) float64
    action_w1_cost_z: np.ndarray  # (A,) float64
    resp_matched: np.ndarray  # (A,) bool
    resp_row_idx: np.ndarray  # (A,) int64 (-1 if unmatched)
    resp_obs_time_s: np.ndarray  # (A,) float64
    resp_arr_time_s: np.ndarray  # (A,) float64
    resp_evidence_time_s: np.ndarray  # (A,) float64
    resp_actual_dt_s: np.ndarray  # (A,) float64
    resp_actual_dp_bar: np.ndarray  # (A,) float64
    resp_pred_dp_bar: np.ndarray  # (A,) float64
    resp_pressure_fresh: np.ndarray  # (A,) bool
    resp_unmatched_reason: np.ndarray  # (A,) object
    w2_scorable: np.ndarray  # (A,) bool
    w2_deficit_bar: np.ndarray  # (A,) float64
    w2_z: np.ndarray  # (A,) float64
    w3_scorable: np.ndarray  # (A,) bool
    w3_z: np.ndarray  # (A,) float64


def _empty_eval_result(stage: str) -> StageCompEvalResult:
    ef = np.empty(0, dtype=np.float64)
    ei = np.empty(0, dtype=np.int64)
    eb = np.empty(0, dtype=bool)
    eo = np.empty(0, dtype=object)
    return StageCompEvalResult(
        stage=stage,
        row_idx=ei,
        w1_eligible=eb,
        w1_predicted=ef,
        w1_signed_resid=ef,
        w1_z=ef,
        w1_reasons=eo,
        w1_cost_scorable=eb,
        w1_cost_raw=ef,
        w1_cost_z=ef,
        w1_valid_dur_s=ef,
        w1_cost_reasons=eo,
        action_row_idx=ei,
        action_local_idx=ei,
        action_cycle_pos=ei,
        action_cycle_idx=ei,
        action_id=ei,
        action_obs_time_s=ef,
        action_arr_time_s=ef,
        action_delta_v=ef,
        action_start_p=ef,
        action_start_deficit=ef,
        action_pre_slope=ef,
        action_sp_missing=ef,
        action_w1_z=ef,
        action_w1_cost_z=ef,
        resp_matched=eb,
        resp_row_idx=ei,
        resp_obs_time_s=ef,
        resp_arr_time_s=ef,
        resp_evidence_time_s=ef,
        resp_actual_dt_s=ef,
        resp_actual_dp_bar=ef,
        resp_pred_dp_bar=ef,
        resp_pressure_fresh=eb,
        resp_unmatched_reason=eo,
        w2_scorable=eb,
        w2_deficit_bar=ef,
        w2_z=ef,
        w3_scorable=eb,
        w3_z=ef,
    )


def _compute_monotonic_stage_plateau_and_slope(
    obs_t: np.ndarray,
    p_bar: np.ndarray,
    p_ok: np.ndarray,
    pre_stage_p: float,
    *,
    confirm_pts: int,
    min_pts: int,
    slope_window_s: float,
    max_p_gap_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal pre-observation confirmed stage plateau and pre-action pressure slope in O(M log M)."""
    m = obs_t.size
    plateau = np.full(m, np.nan, dtype=np.float64)
    pre_slope = np.full(m, np.nan, dtype=np.float64)
    if m == 0:
        return plateau, pre_slope

    ok_ix = np.flatnonzero(p_ok)
    if ok_ix.size == 0:
        if math.isfinite(pre_stage_p):
            plateau[:] = pre_stage_p
        return plateau, pre_slope

    vt = obs_t[ok_ix]
    vp = p_bar[ok_ix]
    k_n = int(ok_ix.size)

    # Causal confirmed stage plateau strictly BEFORE each row's obs_time_s:
    # count_before[i] = number of valid same-stage pressure points with obs_t < obs_t[i].
    cnt_before = np.searchsorted(vt, obs_t, side="left")
    cap = max(int(confirm_pts), int(min_pts), 1)
    med_table = np.full(min(k_n, cap) + 1, pre_stage_p, dtype=np.float64)
    eff_min = max(1, int(min_pts))
    for k in range(eff_min, min(k_n, cap) + 1):
        med_table[k] = float(np.median(vp[:k]))
    plateau[:] = med_table[np.minimum(cnt_before, med_table.size - 1)]

    # Strictly pre-observation pressure slope at the latest prior valid point j = cnt_before - 1.
    has_prev = cnt_before >= 2
    if np.any(has_prev):
        j_arr = cnt_before[has_prev] - 1
        t_j = vt[j_arr]
        p_j = vp[j_arr]
        dt_to_cur = obs_t[has_prev] - t_j
        # Anchor earlier valid pressure point within [t_j - slope_window_s, t_j - 1.0].
        i_lo = np.searchsorted(vt, t_j - float(slope_window_s), side="left")
        i_lo = np.minimum(i_lo, np.maximum(0, j_arr - 1))
        t_lo = vt[i_lo]
        p_lo = vp[i_lo]
        dt_sl = t_j - t_lo
        ok_sl = (dt_to_cur > 0.0) & (dt_to_cur <= float(max_p_gap_s)) & (dt_sl > 0.0) & (dt_sl <= float(max_p_gap_s))
        sl_vals = np.full(j_arr.size, np.nan, dtype=np.float64)
        sl_vals[ok_sl] = (p_j[ok_sl] - p_lo[ok_sl]) / dt_sl[ok_sl]
        pre_slope[has_prev] = sl_vals

    return plateau, pre_slope


def _compute_ooo_hold_cycle_arrays(
    obs_t: np.ndarray,
    st_code: np.ndarray,
    st_blk: np.ndarray,
    p_bar: np.ndarray,
    p_ok: np.ndarray,
    v_pct: np.ndarray,
    v_ok: np.ndarray,
    sp_bar: np.ndarray,
    sp_ok: np.ndarray,
    pre_stage_p_map: Mapping[int, float],
    *,
    confirm_pts: int,
    min_pts: int,
    slope_window_s: float,
    max_p_gap_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact arrival-order causal extraction for a cycle with out-of-order arrivals."""
    m = obs_t.size
    p_target = np.full(m, np.nan, dtype=np.float64)
    sp_miss = np.ones(m, dtype=np.float64)
    prev_p = np.full(m, np.nan, dtype=np.float64)
    dt_p = np.full(m, np.nan, dtype=np.float64)
    prev_p_ok = np.zeros(m, dtype=bool)
    pre_slope = np.full(m, np.nan, dtype=np.float64)
    prev_v = np.full(m, np.nan, dtype=np.float64)
    dt_v = np.full(m, np.nan, dtype=np.float64)
    prev_v_ok = np.zeros(m, dtype=bool)

    cap = max(int(confirm_pts), int(min_pts), 1)
    eff_min = max(1, int(min_pts))

    p_hist_by_blk: dict[int, tuple[list[float], list[float]]] = {}
    v_hist_by_blk: dict[int, tuple[list[float], list[float]]] = {}

    for i in range(m):
        t_i = float(obs_t[i])
        blk = int(st_blk[i])
        p_pair = p_hist_by_blk.get(blk)
        v_pair = v_hist_by_blk.get(blk)

        # 1. Target pressure: known setpoint first, else causal confirmed plateau strictly < t_i.
        if bool(sp_ok[i]) and math.isfinite(float(sp_bar[i])):
            p_target[i] = float(sp_bar[i])
            sp_miss[i] = 0.0
        else:
            sp_miss[i] = 1.0
            if p_pair is not None:
                pt_l, pv_l = p_pair
                n_bef = bisect.bisect_left(pt_l, t_i)
                if n_bef >= eff_min:
                    p_target[i] = float(np.median(pv_l[: min(n_bef, cap)]))
                else:
                    fb_p = float(pre_stage_p_map.get(blk, float("nan")))
                    if math.isfinite(fb_p):
                        p_target[i] = fb_p
            else:
                fb_p = float(pre_stage_p_map.get(blk, float("nan")))
                if math.isfinite(fb_p):
                    p_target[i] = fb_p

        # 2. Strictly prior same-stage-block valid pressure and pre-action pressure slope.
        if p_pair is not None:
            pt_l, pv_l = p_pair
            pos_p = bisect.bisect_left(pt_l, t_i) - 1
            if pos_p >= 0:
                t_prev = pt_l[pos_p]
                p_prev = pv_l[pos_p]
                prev_p[i] = p_prev
                dt_cur = t_i - t_prev
                dt_p[i] = dt_cur
                prev_p_ok[i] = True
                if pos_p >= 1 and 0.0 < dt_cur <= float(max_p_gap_s):
                    j_lo = bisect.bisect_left(pt_l, t_prev - float(slope_window_s))
                    if j_lo >= pos_p:
                        j_lo = pos_p - 1
                    dt_sl = t_prev - pt_l[j_lo]
                    if 0.0 < dt_sl <= float(max_p_gap_s):
                        pre_slope[i] = (p_prev - pv_l[j_lo]) / dt_sl

        # 3. Strictly prior same-stage-block valid valve.
        if v_pair is not None:
            vt_l, vv_l = v_pair
            pos_v = bisect.bisect_left(vt_l, t_i) - 1
            if pos_v >= 0:
                prev_v[i] = vv_l[pos_v]
                dt_v[i] = t_i - vt_l[pos_v]
                prev_v_ok[i] = True

        # 4. Admit current arrived row into history AFTER computing row i's covariates.
        if bool(p_ok[i]):
            pv = float(p_bar[i])
            if p_pair is None:
                p_hist_by_blk[blk] = ([t_i], [pv])
            else:
                ix = bisect.bisect_left(p_pair[0], t_i)
                if ix == len(p_pair[0]) or p_pair[0][ix] != t_i:
                    p_pair[0].insert(ix, t_i)
                    p_pair[1].insert(ix, pv)
        if bool(v_ok[i]):
            vv = float(v_pct[i])
            if v_pair is None:
                v_hist_by_blk[blk] = ([t_i], [vv])
            else:
                ix = bisect.bisect_left(v_pair[0], t_i)
                if ix == len(v_pair[0]) or v_pair[0][ix] != t_i:
                    v_pair[0].insert(ix, t_i)
                    v_pair[1].insert(ix, vv)

    return p_target, sp_miss, prev_p, dt_p, prev_p_ok, pre_slope, prev_v, dt_v, prev_v_ok


def extract_hold_compensation_series(
    transfer_input: TransferInputV3,
    model_cfg: Mapping[str, Any],
) -> HoldCompensationSeries:
    """Extract strictly causal hold-stage arrays from TransferInputV3 without machine-ID branching."""
    cyc = transfer_input.cycles
    n_cycles = transfer_input.n_cycles
    cids_all = cyc["cycle_idx"].to_numpy(dtype=np.int64) if n_cycles > 0 else np.empty(0, dtype=np.int64)
    starts_all = cyc["start_sec"].to_numpy(dtype=np.float64) if n_cycles > 0 else np.empty(0, dtype=np.float64)
    days_all = cyc["day"].to_numpy(dtype=np.int64) if n_cycles > 0 else np.empty(0, dtype=np.int64)
    rest_all = (
        cyc["p0_restart_flag"].to_numpy(dtype=np.float64)
        if "p0_restart_flag" in cyc.columns and n_cycles > 0
        else np.zeros(n_cycles, dtype=np.float64)
    )
    init_t_all = (
        cyc["p0_init_temp_c"].to_numpy(dtype=np.float64)
        if "p0_init_temp_c" in cyc.columns and n_cycles > 0
        else np.full(n_cycles, np.nan, dtype=np.float64)
    )

    if transfer_input.observations is None:
        obs_v2 = _observations_from_bundle_curves(transfer_input.to_replay_input_v2())
        obs_df = obs_v2.copy()
        obs_df["state_key"] = transfer_input.state_key
        obs_df["start_sec"] = np.nan
        obs_df["pressure_setpoint_bar"] = np.nan
        obs_df["pressure_setpoint_valid"] = False
    else:
        obs_df = transfer_input.observations

    last_obs = starts_all.copy()
    last_arr = starts_all.copy()

    def _empty_series(delay_s: float = 0.0) -> HoldCompensationSeries:
        ef = np.empty(0, dtype=np.float64)
        ei = np.empty(0, dtype=np.int64)
        eb = np.empty(0, dtype=bool)
        eo = np.empty(0, dtype=object)
        return HoldCompensationSeries(
            state_key=transfer_input.state_key,
            n_cycles=n_cycles,
            n_rows=0,
            cycle_idx_by_pos=cids_all,
            start_sec_by_pos=starts_all,
            day_by_pos=days_all,
            p0_restart_by_pos=rest_all,
            p0_init_temp_by_pos=init_t_all,
            last_obs_by_pos=last_obs,
            last_arr_by_pos=last_arr,
            cycle_pos=ei,
            cycle_idx=ei,
            obs_time_s=ef,
            arrival_time_s=ef,
            rel_start_s=ef,
            rel_t0_s=ef,
            stage=eo,
            stage_code=ei,
            stage_block_id=ei,
            stage_elapsed_s=ef,
            stage_progress=ef,
            pressure_bar=ef,
            pressure_valid=eb,
            pressure_fresh=eb,
            pressure_target_bar=ef,
            setpoint_missing_flag=ef,
            prev_pressure_bar=ef,
            dt_pressure_s=ef,
            prev_pressure_valid=eb,
            pre_press_slope_bar_s=ef,
            valve_pct=ef,
            valve_valid=eb,
            valve_fresh=eb,
            prev_valve_pct=ef,
            dt_valve_s=ef,
            prev_valve_valid=eb,
            default_arrival_delay_s=delay_s,
        )

    if n_cycles == 0 or obs_df.empty:
        return _empty_series()

    for col in CAUSAL_OBS_COLUMNS_V3:
        if col not in obs_df.columns and transfer_input.observations is not None:
            raise ValueError(f"observations missing required CAUSAL_OBS_COLUMNS_V3 column: {col}")

    obs_cids_raw = obs_df["cycle_idx"].to_numpy(dtype=np.int64)
    if n_cycles > 1 and np.all(cids_all[1:] > cids_all[:-1]):
        pos_raw = np.searchsorted(cids_all, obs_cids_raw)
        if np.any((pos_raw < 0) | (pos_raw >= n_cycles)) or not np.all(cids_all[pos_raw] == obs_cids_raw):
            raise ValueError("observations contains cycle_idx absent from TransferInputV3.cycles")
    else:
        cid_map = {int(c): i for i, c in enumerate(cids_all.tolist())}
        pos_raw = np.array([cid_map[int(c)] for c in obs_cids_raw.tolist()], dtype=np.int64)

    obs_t_raw = obs_df["obs_time_s"].to_numpy(dtype=np.float64)
    arr_t_raw = obs_df["arrival_time_s"].to_numpy(dtype=np.float64)
    delay_s = max(0.0, float(arr_t_raw[0] - obs_t_raw[0])) if obs_t_raw.size > 0 else 0.0
    last_arr = starts_all + delay_s

    need_sort = False
    if pos_raw.size > 1:
        same_c = pos_raw[1:] == pos_raw[:-1]
        if (
            np.any(pos_raw[1:] < pos_raw[:-1])
            or np.any(same_c & (arr_t_raw[1:] < arr_t_raw[:-1]))
            or np.any(same_c & (arr_t_raw[1:] == arr_t_raw[:-1]) & (obs_t_raw[1:] < obs_t_raw[:-1]))
        ):
            need_sort = True

    stage_col = obs_df["stage"]
    is_cat = isinstance(stage_col.dtype, pd.CategoricalDtype)
    stage_raw = stage_col.to_numpy(dtype=object)
    if need_sort:
        order = np.lexsort((obs_t_raw, arr_t_raw, pos_raw))
        c_pos_all = pos_raw[order]
        obs_cids_all = obs_cids_raw[order]
        obs_t_all = obs_t_raw[order]
        arr_t_all = arr_t_raw[order]
        stage_all = stage_raw[order]
        v_pct_all = obs_df["valve_pct"].to_numpy(dtype=np.float64)[order]
        v_ok_all = obs_df["valve_valid"].to_numpy(dtype=bool)[order] & np.isfinite(v_pct_all)
        v_fr_all = obs_df["valve_fresh"].to_numpy(dtype=bool)[order] & v_ok_all
        p_bar_all = obs_df["pressure_bar"].to_numpy(dtype=np.float64)[order]
        p_ok_all = obs_df["pressure_valid"].to_numpy(dtype=bool)[order] & np.isfinite(p_bar_all)
    else:
        order = None
        c_pos_all = pos_raw
        obs_cids_all = obs_cids_raw
        obs_t_all = obs_t_raw
        arr_t_all = arr_t_raw
        stage_all = stage_raw
        v_pct_all = obs_df["valve_pct"].to_numpy(dtype=np.float64)
        v_ok_all = obs_df["valve_valid"].to_numpy(dtype=bool) & np.isfinite(v_pct_all)
        v_fr_all = obs_df["valve_fresh"].to_numpy(dtype=bool) & v_ok_all
        p_bar_all = obs_df["pressure_bar"].to_numpy(dtype=np.float64)
        p_ok_all = obs_df["pressure_valid"].to_numpy(dtype=bool) & np.isfinite(p_bar_all)

    m_all = obs_t_all.size
    if is_cat:
        cat_codes = stage_col.cat.codes.to_numpy(dtype=np.int64)
        if order is not None:
            cat_codes = cat_codes[order]
        lookup = np.array([STAGE_TO_CODE.get(str(c), -1) for c in stage_col.cat.categories], dtype=np.int64)
        st_code_all = np.where(cat_codes >= 0, lookup[np.maximum(cat_codes, 0)], -1)
    else:
        st_code_all = np.full(m_all, -1, dtype=np.int64)
        for ci, nm in enumerate(STAGE_NAMES):
            st_code_all[stage_all == nm] = ci

    # Update per-cycle last observed/arrived timestamps (strictly from arrived rows).
    cyc_change = np.zeros(m_all, dtype=bool)
    cyc_change[0] = True
    if m_all > 1:
        cyc_change[1:] = c_pos_all[1:] != c_pos_all[:-1]
    blk_s_all = np.flatnonzero(cyc_change)
    blk_e_all = np.append(blk_s_all[1:], m_all)
    last_ix_all = blk_e_all - 1
    last_cp_all = c_pos_all[last_ix_all]
    last_obs[last_cp_all] = obs_t_all[last_ix_all]
    last_arr[last_cp_all] = arr_t_all[last_ix_all]

    # Global valve summary statistics across the provided stream (for W0 audit).
    fin_v_all = v_pct_all[v_ok_all]
    raw_v_min = float(np.min(fin_v_all)) if fin_v_all.size > 0 else float("nan")
    raw_v_max = float(np.max(fin_v_all)) if fin_v_all.size > 0 else float("nan")
    raw_v_std = float(np.std(fin_v_all, ddof=1)) if fin_v_all.size >= 2 else (0.0 if fin_v_all.size == 1 else float("nan"))
    raw_v_step = (
        estimate_measurement_resolution(fin_v_all, min_floor=1e-6)
        if fin_v_all.size >= 2 and math.isfinite(raw_v_std) and raw_v_std > 1e-9
        else float("nan")
    )

    hold_stage_names = tuple(str(s) for s in model_cfg.get("hold_stages", HOLD_STAGES_V3))
    hold_codes = np.array([STAGE_TO_CODE[s] for s in hold_stage_names if s in STAGE_TO_CODE], dtype=np.int64)
    is_hold_all = np.isin(st_code_all, hold_codes)
    p4a_code = STAGE_TO_CODE["P4A"]
    hold_v_ok = is_hold_all & v_ok_all
    p4a_v_ok = (st_code_all == p4a_code) & v_ok_all
    fresh_rate_hold = float(np.mean(v_fr_all[hold_v_ok])) if np.any(hold_v_ok) else float("nan")
    fresh_rate_p4a = float(np.mean(v_fr_all[p4a_v_ok])) if np.any(p4a_v_ok) else float("nan")

    # Assign contiguous stage-block IDs on full stream BEFORE slicing to hold stages
    # so any intervening non-hold stage splits stage_block_id on monotonic cycles, while
    # out-of-order cycles share one block ID per (cycle_pos, stage_code) so delayed packets
    # arriving after a later stage still link causally to their own stage history.
    st_change_all = np.zeros(m_all, dtype=bool)
    st_change_all[0] = True
    if m_all > 1:
        st_change_all[1:] = (c_pos_all[1:] != c_pos_all[:-1]) | (st_code_all[1:] != st_code_all[:-1])
    st_blk_all = np.cumsum(st_change_all, dtype=np.int64) - 1

    for cs_a, ce_a in zip(blk_s_all.tolist(), blk_e_all.tolist(), strict=True):
        obs_ca = obs_t_all[cs_a:ce_a]
        if obs_ca.size > 1 and bool(np.any(obs_ca[1:] <= obs_ca[:-1])):
            cp_a = int(c_pos_all[cs_a])
            st_blk_all[cs_a:ce_a] = -(cp_a * 16 + np.maximum(st_code_all[cs_a:ce_a], 0) + 1)

    # Compute last valid pressure strictly before each hold block (fallback when < min_pts in stage).
    pre_stage_p_map: dict[int, float] = {}
    if np.any(p_ok_all):
        idx_p = np.where(p_ok_all, np.arange(m_all, dtype=np.int64), -1)
        last_p_inc = np.maximum.accumulate(idx_p)
        blk_starts_st = np.flatnonzero(st_change_all)
        hold_blk_starts = blk_starts_st[is_hold_all[blk_starts_st]]
        for bs in hold_blk_starts.tolist():
            if bs > 0:
                lp = int(last_p_inc[bs - 1])
                if lp >= 0 and c_pos_all[lp] == c_pos_all[bs] and obs_t_all[lp] < obs_t_all[bs]:
                    pre_stage_p_map[int(st_blk_all[bs])] = float(p_bar_all[lp])

    hold_idx = np.flatnonzero(is_hold_all)
    if hold_idx.size == 0:
        empty = _empty_series(delay_s=delay_s)
        return HoldCompensationSeries(
            **{
                **empty.__dict__,
                "raw_valve_min": raw_v_min,
                "raw_valve_max": raw_v_max,
                "raw_valve_std": raw_v_std,
                "raw_valve_min_step": raw_v_step,
                "fresh_rate_hold": fresh_rate_hold,
                "fresh_rate_p4a": fresh_rate_p4a,
            }
        )

    def _slice_col(col: str, dtype: Any) -> np.ndarray:
        arr = obs_df[col].to_numpy(dtype=dtype)
        if order is not None:
            return arr[order[hold_idx]]
        return arr[hold_idx]

    c_pos = c_pos_all[hold_idx]
    obs_cids = obs_cids_all[hold_idx]
    obs_t = obs_t_all[hold_idx]
    arr_t = arr_t_all[hold_idx]
    rel_start = _slice_col("rel_start_s", np.float64)
    rel_t0 = _slice_col("rel_t0_s", np.float64)
    stage_arr = stage_all[hold_idx]
    st_code = st_code_all[hold_idx]
    st_blk = st_blk_all[hold_idx]
    st_elapsed = _slice_col("stage_elapsed_s", np.float64)
    st_prog = _slice_col("stage_progress", np.float64)
    p_bar = p_bar_all[hold_idx]
    p_ok = p_ok_all[hold_idx]
    p_fr = _slice_col("pressure_fresh", bool) & p_ok
    sp_bar = _slice_col("pressure_setpoint_bar", np.float64)
    sp_ok = _slice_col("pressure_setpoint_valid", bool) & np.isfinite(sp_bar)
    v_pct = v_pct_all[hold_idx]
    v_ok = v_ok_all[hold_idx]
    v_fr = v_fr_all[hold_idx]

    m = obs_t.size
    confirm_pts = int(model_cfg.get("stage_plateau_confirm_points", 30))
    min_pts = int(model_cfg.get("stage_plateau_min_points", 3))
    slope_win_s = float(model_cfg.get("pre_slope_window_s", 5.0))
    max_p_gap_s = float(model_cfg.get("max_pressure_gap_s", 15.0))

    # Fast vectorized lagged values on monotonic cycles; OOO cycles recomputed cleanly below.
    prev_p, dt_p, prev_p_ok = _vectorized_prev_in_cycle(p_ok, p_bar, obs_t, c_pos, st_blk, require_same_stage=True)
    prev_v, dt_v, prev_v_ok = _vectorized_prev_in_cycle(v_ok, v_pct, obs_t, c_pos, st_blk, require_same_stage=True)

    p_target = np.where(sp_ok, sp_bar, np.nan)
    sp_miss = np.where(sp_ok, 0.0, 1.0).astype(np.float64)
    pre_slope = np.full(m, np.nan, dtype=np.float64)

    # Identify non-monotonic cycles (out-of-order arrivals) and populate plateau + slope.
    h_cyc_ch = np.zeros(m, dtype=bool)
    h_cyc_ch[0] = True
    if m > 1:
        h_cyc_ch[1:] = c_pos[1:] != c_pos[:-1]
    hc_starts = np.flatnonzero(h_cyc_ch)
    hc_ends = np.append(hc_starts[1:], m)

    ooo_cycles: set[int] = set()
    for cs, ce in zip(hc_starts.tolist(), hc_ends.tolist(), strict=True):
        cp = int(c_pos[cs])
        obs_c = obs_t[cs:ce]
        non_mono = bool(obs_c.size > 1 and np.any(obs_c[1:] <= obs_c[:-1]))
        if non_mono:
            ooo_cycles.add(cp)
            (
                p_target[cs:ce],
                sp_miss[cs:ce],
                prev_p[cs:ce],
                dt_p[cs:ce],
                prev_p_ok[cs:ce],
                pre_slope[cs:ce],
                prev_v[cs:ce],
                dt_v[cs:ce],
                prev_v_ok[cs:ce],
            ) = _compute_ooo_hold_cycle_arrays(
                obs_c,
                st_code[cs:ce],
                st_blk[cs:ce],
                p_bar[cs:ce],
                p_ok[cs:ce],
                v_pct[cs:ce],
                v_ok[cs:ce],
                sp_bar[cs:ce],
                sp_ok[cs:ce],
                pre_stage_p_map,
                confirm_pts=confirm_pts,
                min_pts=min_pts,
                slope_window_s=slope_win_s,
                max_p_gap_s=max_p_gap_s,
            )
        else:
            blk_c = st_blk[cs:ce]
            b_ch = np.zeros(ce - cs, dtype=bool)
            b_ch[0] = True
            if ce - cs > 1:
                b_ch[1:] = blk_c[1:] != blk_c[:-1]
            bs_list = np.flatnonzero(b_ch)
            be_list = np.append(bs_list[1:], ce - cs)
            for bs_l, be_l in zip(bs_list.tolist(), be_list.tolist(), strict=True):
                gs = cs + bs_l
                ge = cs + be_l
                blk_id = int(st_blk[gs])
                plat_s, sl_s = _compute_monotonic_stage_plateau_and_slope(
                    obs_t[gs:ge],
                    p_bar[gs:ge],
                    p_ok[gs:ge],
                    float(pre_stage_p_map.get(blk_id, float("nan"))),
                    confirm_pts=confirm_pts,
                    min_pts=min_pts,
                    slope_window_s=slope_win_s,
                    max_p_gap_s=max_p_gap_s,
                )
                use_plat = ~sp_ok[gs:ge]
                p_target[gs:ge] = np.where(use_plat, plat_s, sp_bar[gs:ge])
                pre_slope[gs:ge] = sl_s

    return HoldCompensationSeries(
        state_key=transfer_input.state_key,
        n_cycles=n_cycles,
        n_rows=m,
        cycle_idx_by_pos=cids_all,
        start_sec_by_pos=starts_all,
        day_by_pos=days_all,
        p0_restart_by_pos=rest_all,
        p0_init_temp_by_pos=init_t_all,
        last_obs_by_pos=last_obs,
        last_arr_by_pos=last_arr,
        cycle_pos=c_pos,
        cycle_idx=obs_cids,
        obs_time_s=obs_t,
        arrival_time_s=arr_t,
        rel_start_s=rel_start,
        rel_t0_s=rel_t0,
        stage=stage_arr,
        stage_code=st_code,
        stage_block_id=st_blk,
        stage_elapsed_s=st_elapsed,
        stage_progress=st_prog,
        pressure_bar=p_bar,
        pressure_valid=p_ok,
        pressure_fresh=p_fr,
        pressure_target_bar=p_target,
        setpoint_missing_flag=sp_miss,
        prev_pressure_bar=prev_p,
        dt_pressure_s=dt_p,
        prev_pressure_valid=prev_p_ok,
        pre_press_slope_bar_s=pre_slope,
        valve_pct=v_pct,
        valve_valid=v_ok,
        valve_fresh=v_fr,
        prev_valve_pct=prev_v,
        dt_valve_s=dt_v,
        prev_valve_valid=prev_v_ok,
        non_monotonic_cycles=frozenset(ooo_cycles),
        raw_valve_min=raw_v_min,
        raw_valve_max=raw_v_max,
        raw_valve_std=raw_v_std,
        raw_valve_min_step=raw_v_step,
        fresh_rate_hold=fresh_rate_hold,
        fresh_rate_p4a=fresh_rate_p4a,
        default_arrival_delay_s=delay_s,
    )


def _extract_w1_stage_design(
    series: HoldCompensationSeries,
    row_idx: np.ndarray,
    stage: str,
    model_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Build strictly pre-action W1 design matrices (never using current valve opening as input)."""
    floor_bar = float(model_cfg.get("hold_depressurize_floor_bar", 6.0))
    max_p_gap = float(model_cfg.get("max_pressure_gap_s", 15.0))
    req_fresh = bool(model_cfg.get("require_fresh_valve", True))

    p_bar = series.pressure_bar[row_idx]
    p_ok = series.pressure_valid[row_idx]
    rel_t0 = series.rel_t0_s[row_idx]
    not_depress = (~np.isfinite(rel_t0)) & p_ok & (p_bar >= floor_bar)

    v_pct = series.valve_pct[row_idx]
    v_ok = series.valve_valid[row_idx]
    v_fr = series.valve_fresh[row_idx]
    v_tgt = v_fr if req_fresh else v_ok

    p_tgt = series.pressure_target_bar[row_idx]
    sp_miss = series.setpoint_missing_flag[row_idx]
    prev_p = series.prev_pressure_bar[row_idx]
    prev_p_ok = series.prev_pressure_valid[row_idx]
    dt_p = series.dt_pressure_s[row_idx]
    pre_sl = series.pre_press_slope_bar_s[row_idx]
    st_elap = series.stage_elapsed_s[row_idx]
    st_prog = series.stage_progress[row_idx]

    # Strictly pre-action pressure deficit using prior measured pressure (< obs_time_s).
    pre_p_valid = prev_p_ok & (dt_p > 0.0) & (dt_p <= max_p_gap)
    pre_deficit = np.where(pre_p_valid & np.isfinite(p_tgt), p_tgt - prev_p, np.nan)

    x_primary = np.column_stack([pre_deficit, pre_sl, st_elap, st_prog, sp_miss])
    x_nolag = np.column_stack([pre_deficit, st_elap, st_prog, sp_miss])

    eligible = (
        not_depress
        & v_ok
        & v_tgt
        & np.isfinite(p_tgt)
        & pre_p_valid
        & np.isfinite(st_elap)
        & np.isfinite(st_prog)
    )

    m = row_idx.size
    reasons = np.full(m, "", dtype=object)
    miss_v = ~v_ok
    miss_vf = v_ok & (~v_tgt)
    miss_p = v_tgt & (~p_ok)
    depress = v_tgt & p_ok & (~not_depress)
    miss_tgt = not_depress & v_tgt & (~np.isfinite(p_tgt))
    miss_prev = not_depress & v_tgt & np.isfinite(p_tgt) & (~pre_p_valid)
    reasons[miss_v] = f"missing_valve_{stage}"
    reasons[miss_vf] = f"held_valve_not_fresh_{stage}"
    reasons[miss_p] = f"missing_measured_pressure_{stage}"
    reasons[depress] = f"active_depressurization_excluded_{stage}"
    reasons[miss_tgt] = f"missing_pressure_target_{stage}"
    reasons[miss_prev] = f"missing_pre_action_pressure_{stage}"

    return {
        "eligible": eligible,
        "not_depress": not_depress,
        "y_val": v_pct,
        "prog": st_prog,
        "x_primary": x_primary,
        "x_nolag": x_nolag,
        "reasons": reasons,
    }


def _integrate_sorted_points_at(
    ts: list[float],
    rs: list[float],
    cur_t: float,
    *,
    window_s: float,
    max_gap_s: float,
) -> tuple[float, float]:
    """Integrate positive residual over [cur_t - window_s, cur_t] on sorted (ts, rs) without bridging > max_gap_s."""
    left_t = cur_t - window_s
    hi = bisect.bisect_right(ts, cur_t)
    if hi < 2:
        return 0.0, 0.0
    lo = bisect.bisect_left(ts, left_t)
    start_k = max(1, lo)
    dur = 0.0
    area = 0.0
    for k in range(start_k, hi):
        t0 = ts[k - 1]
        t1 = ts[k]
        dt = t1 - t0
        if dt <= 0.0 or dt > max_gap_s:
            continue
        r0 = rs[k - 1]
        r1 = rs[k]
        if t0 < left_t:
            if t1 <= left_t:
                continue
            frac = (t1 - left_t) / dt
            r_left = r1 + frac * (r0 - r1)
            d_seg = t1 - left_t
            dur += d_seg
            area += 0.5 * (r_left + r1) * d_seg
        else:
            dur += dt
            area += 0.5 * (r0 + r1) * dt
    return area, dur


def compute_w1_30s_cost_integral(
    obs_t: np.ndarray,
    cycle_pos: np.ndarray,
    stage_block_id: np.ndarray,
    pos_resid: np.ndarray,
    sample_valid: np.ndarray,
    *,
    stage: str,
    non_monotonic_cycles: frozenset[int],
    window_s: float = 30.0,
    min_valid_s: float = 20.0,
    max_gap_s: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal 30s positive-residual integral per valid second without bridging gaps > max_gap_s.

    Only points with ``sample_valid == True`` (real fresh valve samples) advance valid duration.
    """
    m = obs_t.size
    scorable = np.zeros(m, dtype=bool)
    cost_raw = np.full(m, np.nan, dtype=np.float64)
    valid_dur = np.full(m, np.nan, dtype=np.float64)
    reasons = np.full(m, "", dtype=object)
    if m == 0:
        return scorable, cost_raw, valid_dur, reasons

    blk_change = np.zeros(m, dtype=bool)
    blk_change[0] = True
    if m > 1:
        blk_change[1:] = stage_block_id[1:] != stage_block_id[:-1]
    b_starts = np.flatnonzero(blk_change)
    b_ends = np.append(b_starts[1:], m)

    win = float(window_s)
    min_v = float(min_valid_s)
    mgap = float(max_gap_s)

    for bs, be in zip(b_starts.tolist(), b_ends.tolist(), strict=True):
        cp = int(cycle_pos[bs])
        sv_sl = sample_valid[bs:be] & np.isfinite(pos_resid[bs:be]) & np.isfinite(obs_t[bs:be])
        if not np.any(sv_sl):
            continue

        if cp not in non_monotonic_cycles:
            # Vectorized O(K log K) exact trapezoidal integration over [t - window_s, t].
            rel_ix = np.flatnonzero(sv_sl)
            t_f = obs_t[bs:be][rel_ix]
            r_f = np.maximum(0.0, pos_resid[bs:be][rel_ix])
            k_n = t_f.size
            if k_n == 1:
                valid_dur[bs + rel_ix[0]] = 0.0
                reasons[bs + rel_ix[0]] = f"insufficient_valid_duration_30s_{stage}"
                continue

            dt = np.diff(t_f)
            good = (dt > 0.0) & (dt <= mgap)
            seg_d = np.where(good, dt, 0.0)
            seg_a = np.where(good, 0.5 * (r_f[:-1] + r_f[1:]) * dt, 0.0)
            cum_d = np.empty(k_n, dtype=np.float64)
            cum_a = np.empty(k_n, dtype=np.float64)
            cum_d[0] = 0.0
            cum_a[0] = 0.0
            cum_d[1:] = np.cumsum(seg_d)
            cum_a[1:] = np.cumsum(seg_a)

            left_t = t_f - win
            j_arr = np.searchsorted(t_f, left_t, side="left")
            dur = cum_d - cum_d[j_arr]
            area = cum_a - cum_a[j_arr]

            # Exact left-boundary clipping for segments straddling t_f - window_s.
            straddle = (j_arr > 0) & (t_f[j_arr] > left_t)
            if np.any(straddle):
                s_idx = np.flatnonzero(straddle)
                jm1 = j_arr[s_idx] - 1
                g_s = good[jm1]
                if np.any(g_s):
                    s_ok = s_idx[g_s]
                    jm1_ok = jm1[g_s]
                    j_ok = j_arr[s_ok]
                    d_clip = t_f[j_ok] - left_t[s_ok]
                    frac = d_clip / dt[jm1_ok]
                    r_left = r_f[j_ok] + frac * (r_f[jm1_ok] - r_f[j_ok])
                    dur[s_ok] += d_clip
                    area[s_ok] += 0.5 * (r_left + r_f[j_ok]) * d_clip

            ok_dur = dur >= min_v
            g_ix = bs + rel_ix
            valid_dur[g_ix] = dur
            scorable[g_ix[ok_dur]] = True
            cost_raw[g_ix[ok_dur]] = area[ok_dur] / dur[ok_dur]
            reasons[g_ix[~ok_dur]] = f"insufficient_valid_duration_30s_{stage}"
        else:
            # Exact arrival-order integration for out-of-order cycles.
            ts_arr: list[float] = []
            rs_arr: list[float] = []
            for loc in range(be - bs):
                if not bool(sv_sl[loc]):
                    continue
                gi = bs + loc
                cur_t = float(obs_t[gi])
                cur_r = max(0.0, float(pos_resid[gi]))
                ix = bisect.bisect_left(ts_arr, cur_t)
                if ix == len(ts_arr) or ts_arr[ix] != cur_t:
                    ts_arr.insert(ix, cur_t)
                    rs_arr.insert(ix, cur_r)
                else:
                    rs_arr[ix] = cur_r
                area_i, dur_i = _integrate_sorted_points_at(
                    ts_arr, rs_arr, cur_t, window_s=win, max_gap_s=mgap
                )
                valid_dur[gi] = dur_i
                if dur_i >= min_v:
                    scorable[gi] = True
                    cost_raw[gi] = area_i / dur_i
                else:
                    reasons[gi] = f"insufficient_valid_duration_30s_{stage}"

    return scorable, cost_raw, valid_dur, reasons


def detect_actions_and_match_responses(
    series: HoldCompensationSeries,
    row_idx: np.ndarray,
    *,
    stage: str,
    action_delta_thr: float,
    w1_z: np.ndarray,
    w1_cost_z: np.ndarray,
    model_cfg: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Detect hold-stage valve actions (> max(q90, res), 5s merge) and match 5-7s first-arriving pressure."""
    floor_bar = float(model_cfg.get("hold_depressurize_floor_bar", 6.0))
    merge_s = float(model_cfg.get("action_merge_window_s", 5.0))
    resp_lo = float(model_cfg.get("response_window_start_s", 5.0))
    resp_hi = float(model_cfg.get("response_window_end_s", 7.0))
    max_prev_gap = float(model_cfg.get("max_action_prev_gap_s", 15.0))
    req_v_fresh = bool(model_cfg.get("require_fresh_valve", True))
    req_p_fresh = bool(model_cfg.get("w2_require_pressure_fresh", False))

    m = row_idx.size
    if m == 0 or not math.isfinite(float(action_delta_thr)):
        return {
            "action_row_idx": np.empty(0, dtype=np.int64),
            "action_local_idx": np.empty(0, dtype=np.int64),
            "action_cycle_pos": np.empty(0, dtype=np.int64),
            "action_cycle_idx": np.empty(0, dtype=np.int64),
            "action_id": np.empty(0, dtype=np.int64),
            "action_obs_time_s": np.empty(0, dtype=np.float64),
            "action_arr_time_s": np.empty(0, dtype=np.float64),
            "action_delta_v": np.empty(0, dtype=np.float64),
            "action_start_p": np.empty(0, dtype=np.float64),
            "action_start_deficit": np.empty(0, dtype=np.float64),
            "action_pre_slope": np.empty(0, dtype=np.float64),
            "action_sp_missing": np.empty(0, dtype=np.float64),
            "action_w1_z": np.empty(0, dtype=np.float64),
            "action_w1_cost_z": np.empty(0, dtype=np.float64),
            "resp_matched": np.empty(0, dtype=bool),
            "resp_row_idx": np.empty(0, dtype=np.int64),
            "resp_obs_time_s": np.empty(0, dtype=np.float64),
            "resp_arr_time_s": np.empty(0, dtype=np.float64),
            "resp_evidence_time_s": np.empty(0, dtype=np.float64),
            "resp_actual_dt_s": np.empty(0, dtype=np.float64),
            "resp_actual_dp_bar": np.empty(0, dtype=np.float64),
            "resp_pressure_fresh": np.empty(0, dtype=bool),
            "resp_unmatched_reason": np.empty(0, dtype=object),
        }

    c_pos = series.cycle_pos[row_idx]
    c_idx = series.cycle_idx[row_idx]
    obs_t = series.obs_time_s[row_idx]
    arr_t = series.arrival_time_s[row_idx]
    rel_t0 = series.rel_t0_s[row_idx]
    st_blk = series.stage_block_id[row_idx]
    p_bar = series.pressure_bar[row_idx]
    p_ok = series.pressure_valid[row_idx]
    p_fr = series.pressure_fresh[row_idx]
    p_tgt = series.pressure_target_bar[row_idx]
    sp_miss = series.setpoint_missing_flag[row_idx]
    pre_sl = series.pre_press_slope_bar_s[row_idx]
    v_pct = series.valve_pct[row_idx]
    v_ok = series.valve_valid[row_idx]
    v_fr = series.valve_fresh[row_idx]
    prev_v = series.prev_valve_pct[row_idx]
    prev_v_ok = series.prev_valve_valid[row_idx]
    dt_v = series.dt_valve_s[row_idx]

    not_depress = (~np.isfinite(rel_t0)) & p_ok & (p_bar >= floor_bar)
    resp_p_ok = not_depress & (p_fr if req_p_fresh else p_ok)
    v_tgt = v_fr if req_v_fresh else v_ok
    delta_v = np.where(prev_v_ok & (dt_v > 0.0) & (dt_v <= max_prev_gap), v_pct - prev_v, np.nan)
    cand_mask = not_depress & v_ok & v_tgt & np.isfinite(delta_v) & (delta_v > float(action_delta_thr))

    blk_ch = np.zeros(m, dtype=bool)
    blk_ch[0] = True
    if m > 1:
        blk_ch[1:] = st_blk[1:] != st_blk[:-1]
    b_starts = np.flatnonzero(blk_ch)
    b_ends = np.append(b_starts[1:], m)

    act_gix: list[int] = []
    act_lix: list[int] = []
    act_cp: list[int] = []
    act_cid: list[int] = []
    act_id: list[int] = []
    act_ot: list[float] = []
    act_at: list[float] = []
    act_dv: list[float] = []
    act_sp: list[float] = []
    act_sd: list[float] = []
    act_sl: list[float] = []
    act_sm: list[float] = []
    act_wz: list[float] = []
    act_cz: list[float] = []
    r_matched: list[bool] = []
    r_gix: list[int] = []
    r_ot: list[float] = []
    r_at: list[float] = []
    r_ev: list[float] = []
    r_dt: list[float] = []
    r_dp: list[float] = []
    r_pf: list[bool] = []
    r_reason: list[str] = []

    cyc_action_counter: dict[int, int] = {}
    stage_action_offset = int(STAGE_TO_CODE.get(stage, 0)) * 10000

    for bs, be in zip(b_starts.tolist(), b_ends.tolist(), strict=True):
        if not np.any(cand_mask[bs:be]):
            continue
        cp = int(c_pos[bs])
        cid = int(c_idx[bs])

        if cp not in series.non_monotonic_cycles:
            cand_rel = np.flatnonzero(cand_mask[bs:be])
            p_rel = np.flatnonzero(resp_p_ok[bs:be])
            p_times = obs_t[bs:be][p_rel] if p_rel.size > 0 else np.empty(0, dtype=np.float64)
            blk_end_t = float(obs_t[be - 1])
            last_act_t = -float("inf")

            for loc in cand_rel.tolist():
                gi = bs + loc
                t_a = float(obs_t[gi])
                if t_a - last_act_t <= merge_s + 1e-9:
                    continue
                last_act_t = t_a
                next_aid = cyc_action_counter.get(cp, 0) + 1
                cyc_action_counter[cp] = next_aid
                uid_aid = stage_action_offset + next_aid

                p0 = float(p_bar[gi])
                ptgt = float(p_tgt[gi])
                act_gix.append(int(row_idx[gi]))
                act_lix.append(gi)
                act_cp.append(cp)
                act_cid.append(cid)
                act_id.append(uid_aid)
                act_ot.append(t_a)
                act_at.append(float(arr_t[gi]))
                act_dv.append(float(delta_v[gi]))
                act_sp.append(p0)
                act_sd.append(ptgt - p0 if math.isfinite(ptgt) else float("nan"))
                act_sl.append(float(pre_sl[gi]))
                act_sm.append(float(sp_miss[gi]))
                act_wz.append(float(w1_z[gi]))
                act_cz.append(float(w1_cost_z[gi]))

                if p_times.size > 0:
                    j_p = int(np.searchsorted(p_times, t_a + resp_lo - 1e-9, side="left"))
                else:
                    j_p = 0
                if j_p < p_times.size and float(p_times[j_p]) <= t_a + resp_hi + 1e-9:
                    r_loc = bs + int(p_rel[j_p])
                    rt_o = float(obs_t[r_loc])
                    rt_a = float(arr_t[r_loc])
                    r_matched.append(True)
                    r_gix.append(int(row_idx[r_loc]))
                    r_ot.append(rt_o)
                    r_at.append(rt_a)
                    r_ev.append(max(float(arr_t[gi]), rt_a))
                    r_dt.append(rt_o - t_a)
                    r_dp.append(float(p_bar[r_loc]) - p0)
                    r_pf.append(bool(p_fr[r_loc]))
                    r_reason.append("")
                else:
                    r_matched.append(False)
                    r_gix.append(-1)
                    r_ot.append(float("nan"))
                    r_at.append(float("nan"))
                    r_ev.append(float("nan"))
                    r_dt.append(float("nan"))
                    r_dp.append(float("nan"))
                    r_pf.append(False)
                    if blk_end_t < t_a + resp_lo - 1e-9:
                        r_reason.append(f"cross_stage_before_response_{stage}")
                    else:
                        r_reason.append(f"no_response_pressure_5_7s_{stage}")
        else:
            # Exact arrival-order action detection & first-arriving response matching for OOO cycles.
            # Within one contiguous stage_block_id slice, all rows share the same stage block.
            arrived_act_obs: list[float] = []
            arrived_resp_p: list[tuple[float, float, int, float, bool]] = []  # (arr_t, obs_t, loc, p_val, p_fresh)
            pending_indices: list[int] = []  # indices into act_* lists waiting for first-arriving response

            for loc in range(be - bs):
                gi = bs + loc
                cur_o = float(obs_t[gi])
                cur_a = float(arr_t[gi])

                # 1. If this arriving row is a valid response pressure, resolve earliest pending actions first.
                if bool(resp_p_ok[gi]):
                    cur_p = float(p_bar[gi])
                    cur_pf = bool(p_fr[gi])
                    arrived_resp_p.append((cur_a, cur_o, gi, cur_p, cur_pf))
                    still_pending: list[int] = []
                    for a_pos in pending_indices:
                        t_a = act_ot[a_pos]
                        if (t_a + resp_lo - 1e-9) <= cur_o <= (t_a + resp_hi + 1e-9):
                            r_matched[a_pos] = True
                            r_gix[a_pos] = int(row_idx[gi])
                            r_ot[a_pos] = cur_o
                            r_at[a_pos] = cur_a
                            r_ev[a_pos] = max(act_at[a_pos], cur_a)
                            r_dt[a_pos] = cur_o - t_a
                            r_dp[a_pos] = cur_p - act_sp[a_pos]
                            r_pf[a_pos] = cur_pf
                            r_reason[a_pos] = ""
                        else:
                            still_pending.append(a_pos)
                    pending_indices = still_pending

                # 2. If this arriving row is an action candidate, check 5s merge against arrived past actions <= cur_o.
                if bool(cand_mask[gi]):
                    pos_prev = bisect.bisect_right(arrived_act_obs, cur_o) - 1
                    if pos_prev >= 0 and (cur_o - arrived_act_obs[pos_prev]) <= merge_s + 1e-9:
                        continue
                    bisect.insort(arrived_act_obs, cur_o)
                    next_aid = cyc_action_counter.get(cp, 0) + 1
                    cyc_action_counter[cp] = next_aid
                    uid_aid = stage_action_offset + next_aid

                    p0 = float(p_bar[gi])
                    ptgt = float(p_tgt[gi])
                    a_pos = len(act_gix)
                    act_gix.append(int(row_idx[gi]))
                    act_lix.append(gi)
                    act_cp.append(cp)
                    act_cid.append(cid)
                    act_id.append(uid_aid)
                    act_ot.append(cur_o)
                    act_at.append(cur_a)
                    act_dv.append(float(delta_v[gi]))
                    act_sp.append(p0)
                    act_sd.append(ptgt - p0 if math.isfinite(ptgt) else float("nan"))
                    act_sl.append(float(pre_sl[gi]))
                    act_sm.append(float(sp_miss[gi]))
                    act_wz.append(float(w1_z[gi]))
                    act_cz.append(float(w1_cost_z[gi]))

                    # Check whether a valid response pressure in [cur_o + 5, cur_o + 7] ALREADY arrived.
                    best_r: tuple[float, float, int, float, bool] | None = None
                    for cand_r in arrived_resp_p:
                        if (cur_o + resp_lo - 1e-9) <= cand_r[1] <= (cur_o + resp_hi + 1e-9):
                            if best_r is None or (cand_r[0], cand_r[1]) < (best_r[0], best_r[1]):
                                best_r = cand_r
                    if best_r is not None:
                        r_matched.append(True)
                        r_gix.append(int(row_idx[best_r[2]]))
                        r_ot.append(best_r[1])
                        r_at.append(best_r[0])
                        r_ev.append(max(cur_a, best_r[0]))
                        r_dt.append(best_r[1] - cur_o)
                        r_dp.append(best_r[3] - p0)
                        r_pf.append(best_r[4])
                        r_reason.append("")
                    else:
                        r_matched.append(False)
                        r_gix.append(-1)
                        r_ot.append(float("nan"))
                        r_at.append(float("nan"))
                        r_ev.append(float("nan"))
                        r_dt.append(float("nan"))
                        r_dp.append(float("nan"))
                        r_pf.append(False)
                        r_reason.append(f"no_response_pressure_5_7s_{stage}")
                        pending_indices.append(a_pos)

    return {
        "action_row_idx": np.asarray(act_gix, dtype=np.int64),
        "action_local_idx": np.asarray(act_lix, dtype=np.int64),
        "action_cycle_pos": np.asarray(act_cp, dtype=np.int64),
        "action_cycle_idx": np.asarray(act_cid, dtype=np.int64),
        "action_id": np.asarray(act_id, dtype=np.int64),
        "action_obs_time_s": np.asarray(act_ot, dtype=np.float64),
        "action_arr_time_s": np.asarray(act_at, dtype=np.float64),
        "action_delta_v": np.asarray(act_dv, dtype=np.float64),
        "action_start_p": np.asarray(act_sp, dtype=np.float64),
        "action_start_deficit": np.asarray(act_sd, dtype=np.float64),
        "action_pre_slope": np.asarray(act_sl, dtype=np.float64),
        "action_sp_missing": np.asarray(act_sm, dtype=np.float64),
        "action_w1_z": np.asarray(act_wz, dtype=np.float64),
        "action_w1_cost_z": np.asarray(act_cz, dtype=np.float64),
        "resp_matched": np.asarray(r_matched, dtype=bool),
        "resp_row_idx": np.asarray(r_gix, dtype=np.int64),
        "resp_obs_time_s": np.asarray(r_ot, dtype=np.float64),
        "resp_arr_time_s": np.asarray(r_at, dtype=np.float64),
        "resp_evidence_time_s": np.asarray(r_ev, dtype=np.float64),
        "resp_actual_dt_s": np.asarray(r_dt, dtype=np.float64),
        "resp_actual_dp_bar": np.asarray(r_dp, dtype=np.float64),
        "resp_pressure_fresh": np.asarray(r_pf, dtype=bool),
        "resp_unmatched_reason": np.asarray(r_reason, dtype=object),
    }


def fit_stage_compensation_model(
    train_series: HoldCompensationSeries,
    stage: str,
    model_cfg: Mapping[str, Any],
) -> StageCompModelParams:
    """Fit W1 (valve Ridge + 30s cost scale + action threshold) and W2 (5-7s recovery Ridge) for one stage."""
    ridge_alpha = float(model_cfg.get("ridge_alpha", 1.0))
    scale_floor = float(model_cfg.get("scale_floor", 0.25))
    w2_scale_floor = float(model_cfg.get("w2_pressure_scale_floor_bar", 0.02))
    v_res_floor = float(model_cfg.get("valve_resolution_min_floor", 0.05))
    v_min_std = float(model_cfg.get("valve_active_min_std", 0.1))
    v_min_p99 = float(model_cfg.get("valve_active_min_p99", 1.0))
    min_actions = int(model_cfg.get("min_actions_for_applicable", 10))
    min_cycles = int(model_cfg.get("min_fit_cycles", 5))
    min_rows = int(model_cfg.get("min_fit_rows", 10))
    n_bins = int(model_cfg.get("n_prog_bins", 20))
    min_bin = int(model_cfg.get("min_bin_samples", 5))
    n_cv = int(model_cfg.get("n_cv_blocks", 3))
    min_f_std = float(model_cfg.get("min_feature_std", 1.0e-8))
    min_t_std = float(model_cfg.get("min_target_std", 1.0e-6))
    q_act = float(model_cfg.get("action_pos_delta_quantile", 0.90))
    max_prev_gap = float(model_cfg.get("max_action_prev_gap_s", 15.0))
    win_s = float(model_cfg.get("integral_window_s", 30.0))
    min_valid_s = float(model_cfg.get("integral_min_valid_s", 20.0))
    max_gap_s = float(model_cfg.get("integral_max_gap_s", 3.0))

    def _inactive_pair(reason: str) -> StageCompModelParams:
        return StageCompModelParams(
            stage=stage,
            w1=StageW1Params(
                stage=stage,
                active=False,
                status="not_applicable",
                reason=reason,
                bin_edges=np.linspace(0.0, 1.0, n_bins + 1),
                bin_medians=np.zeros(n_bins, dtype=np.float64),
                global_median=0.0,
                primary_head=None,
                nolag_head=None,
                resid_center=0.0,
                scale_pos=scale_floor,
                cost_center=0.0,
                cost_scale_pos=scale_floor,
                valve_resolution=v_res_floor,
                action_delta_q90=float("nan"),
                action_delta_thr=float("nan"),
                valve_p01=float("nan"),
                valve_p99=float("nan"),
                valve_std=float("nan"),
                fit_cycle_n=0,
                fit_row_n=0,
                fit_action_n=0,
            ),
            w2=StageW2Params(
                stage=stage,
                active=False,
                status="not_applicable",
                reason=reason,
                primary_head=None,
                nolag_head=None,
                deficit_center=0.0,
                deficit_scale_pos=w2_scale_floor,
                fit_cycle_n=0,
                fit_action_n=0,
                fit_matched_n=0,
            ),
        )

    st_code = STAGE_TO_CODE[stage]
    row_idx = np.flatnonzero(train_series.stage_code == st_code)
    if row_idx.size == 0:
        return _inactive_pair(f"no_observations_in_stage_{stage}")

    v_ok_st = train_series.valve_valid[row_idx]
    v_vals = train_series.valve_pct[row_idx][v_ok_st]
    if v_vals.size < max(min_rows, 10):
        return _inactive_pair(f"valve_inactive_or_constant_{stage}")

    v_std = float(np.std(v_vals, ddof=1))
    v_p01 = float(np.percentile(v_vals, 1.0))
    v_p99 = float(np.percentile(v_vals, 99.0))
    v_fr_st = train_series.valve_fresh[row_idx]
    v_fr_n = int(np.sum(v_fr_st))
    v_fr_cyc = int(np.unique(train_series.cycle_pos[row_idx][v_fr_st]).size)
    if (
        not math.isfinite(v_std)
        or v_std < v_min_std
        or v_p99 < v_min_p99
        or v_fr_n < min_rows
        or v_fr_cyc < min_cycles
    ):
        return _inactive_pair(f"valve_inactive_or_constant_{stage}")

    v_res = estimate_measurement_resolution(v_vals, min_floor=v_res_floor)
    design = _extract_w1_stage_design(train_series, row_idx, stage, model_cfg)
    elig = design["eligible"]
    y_val = design["y_val"]
    prog = design["prog"]
    x_pri = design["x_primary"]
    x_nol = design["x_nolag"]

    fit_ix = np.flatnonzero(elig & np.isfinite(y_val))
    cpos_st = train_series.cycle_pos[row_idx]
    fit_cpos = cpos_st[fit_ix]
    fit_cycles = np.unique(fit_cpos)
    n_fit_cyc = int(fit_cycles.size)
    n_fit_rows = int(fit_ix.size)
    if n_fit_cyc < min_cycles or n_fit_rows < min_rows:
        return _inactive_pair(f"insufficient_w1_{stage}_cyc={n_fit_cyc}_rows={n_fit_rows}")

    y_fit = y_val[fit_ix]
    if float(np.std(y_fit, ddof=1)) <= min_t_std:
        return _inactive_pair(f"constant_valve_target_{stage}")

    prog_fit = prog[fit_ix]
    xp_fit = x_pri[fit_ix]
    xn_fit = x_nol[fit_ix]

    # Time-blocked CV on chronological cycles for honest out-of-block W1 residual scaling.
    sorted_cycs = np.sort(fit_cycles)
    eff_cv = min(max(1, n_cv), n_fit_cyc)
    cv_pred = np.full(n_fit_rows, np.nan, dtype=np.float64)
    if eff_cv >= 2:
        blocks = np.array_split(sorted_cycs, eff_cv)
        cyc_to_fold = np.full(train_series.n_cycles, -1, dtype=np.int64)
        for f_i, blk in enumerate(blocks):
            cyc_to_fold[blk] = f_i
        r_fold = cyc_to_fold[fit_cpos]
        for f_i in range(len(blocks)):
            va_m = r_fold == f_i
            tr_m = ~va_m
            if int(np.sum(tr_m)) < min_rows or not np.any(va_m):
                continue
            eb, mb, _ = _fit_binned_median_curve(prog_fit[tr_m], y_fit[tr_m], n_bins, min_bin, 0.0)
            b_tr = _lookup_progress_curve(prog_fit[tr_m], eb, mb)
            b_va = _lookup_progress_curve(prog_fit[va_m], eb, mb)
            hp = _fit_ridge_head(
                xp_fit[tr_m],
                y_fit[tr_m] - b_tr,
                W1_FEAT_PRIMARY,
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=min_rows,
            )
            hn = _fit_ridge_head(
                xn_fit[tr_m],
                y_fit[tr_m] - b_tr,
                W1_FEAT_NOLAG,
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=min_rows,
            )
            c_va = _predict_ridge_head(xp_fit[va_m], hp)
            miss = ~np.isfinite(c_va)
            if np.any(miss) and hn is not None:
                c_va[miss] = _predict_ridge_head(xn_fit[va_m][miss], hn)
            cv_pred[va_m] = np.where(np.isfinite(c_va), b_va + c_va, b_va)

    edges_full, med_full, gmed_full = _fit_binned_median_curve(prog_fit, y_fit, n_bins, min_bin, 0.0)
    base_full = _lookup_progress_curve(prog_fit, edges_full, med_full)
    head_pri = _fit_ridge_head(
        xp_fit,
        y_fit - base_full,
        W1_FEAT_PRIMARY,
        ridge_alpha=ridge_alpha,
        min_feature_std=min_f_std,
        min_fit_rows=min_rows,
    )
    head_nol = _fit_ridge_head(
        xn_fit,
        y_fit - base_full,
        W1_FEAT_NOLAG,
        ridge_alpha=ridge_alpha,
        min_feature_std=min_f_std,
        min_fit_rows=min_rows,
    )
    corr_full = _predict_ridge_head(xp_fit, head_pri)
    miss_f = ~np.isfinite(corr_full)
    if np.any(miss_f) and head_nol is not None:
        corr_full[miss_f] = _predict_ridge_head(xn_fit[miss_f], head_nol)
    pred_full = np.where(np.isfinite(corr_full), base_full + corr_full, base_full)

    use_cv_w1 = bool(np.all(np.isfinite(cv_pred)))
    ref_pred_w1 = cv_pred if use_cv_w1 else pred_full
    w1_resid_fit = y_fit - ref_pred_w1
    w1_center, w1_scale_pos, _ = _estimate_directional_scales(w1_resid_fit, scale_floor=scale_floor)

    # Compute out-of-block standardized W1 z across all stage rows to fit 30s integral scale.
    w1_z_all = np.full(row_idx.size, np.nan, dtype=np.float64)
    w1_z_all[fit_ix] = (w1_resid_fit - w1_center) / w1_scale_pos
    c_sc, c_raw, c_dur, _ = compute_w1_30s_cost_integral(
        train_series.obs_time_s[row_idx],
        cpos_st,
        train_series.stage_block_id[row_idx],
        np.maximum(0.0, w1_z_all),
        elig & train_series.valve_fresh[row_idx] & np.isfinite(w1_z_all),
        stage=stage,
        non_monotonic_cycles=train_series.non_monotonic_cycles,
        window_s=win_s,
        min_valid_s=min_valid_s,
        max_gap_s=max_gap_s,
    )
    c_fin = c_raw[c_sc & np.isfinite(c_raw)]
    if c_fin.size >= min_rows:
        cost_center, cost_scale_pos, _ = _estimate_directional_scales(c_fin, scale_floor=scale_floor)
    else:
        cost_center, cost_scale_pos = 0.0, scale_floor

    w1_cost_z_all = np.full(row_idx.size, np.nan, dtype=np.float64)
    if np.any(c_sc):
        w1_cost_z_all[c_sc] = (c_raw[c_sc] - cost_center) / cost_scale_pos

    # Action threshold: max(q90 of positive valve increments in fit split, valve resolution).
    prev_v = train_series.prev_valve_pct[row_idx]
    prev_v_ok = train_series.prev_valve_valid[row_idx]
    dt_v = train_series.dt_valve_s[row_idx]
    dv_all = np.where(prev_v_ok & (dt_v > 0.0) & (dt_v <= max_prev_gap), y_val - prev_v, np.nan)
    pos_dv_mask = design["not_depress"] & train_series.valve_valid[row_idx] & train_series.valve_fresh[row_idx] & np.isfinite(dv_all) & (dv_all > 1e-9)
    pos_dv = dv_all[pos_dv_mask]
    if pos_dv.size >= min_actions:
        act_q90 = float(np.quantile(pos_dv, q_act))
        act_thr = max(act_q90, float(v_res))
    else:
        act_q90 = float("nan")
        act_thr = float("nan")

    # Detect actions and match 5-7s responses in fit split for W2 fitting.
    act_bundle = detect_actions_and_match_responses(
        train_series,
        row_idx,
        stage=stage,
        action_delta_thr=act_thr,
        w1_z=w1_z_all,
        w1_cost_z=w1_cost_z_all,
        model_cfg=model_cfg,
    )
    n_fit_actions = int(act_bundle["action_row_idx"].size)
    matched = act_bundle["resp_matched"]
    n_fit_matched = int(np.sum(matched))

    w1_cv_rmse = float(np.sqrt(np.mean((y_fit - ref_pred_w1) ** 2)))
    w1_params = StageW1Params(
        stage=stage,
        active=True,
        status="ok",
        reason="ok",
        bin_edges=edges_full,
        bin_medians=med_full,
        global_median=gmed_full,
        primary_head=head_pri,
        nolag_head=head_nol,
        resid_center=w1_center,
        scale_pos=w1_scale_pos,
        cost_center=cost_center,
        cost_scale_pos=cost_scale_pos,
        valve_resolution=float(v_res),
        action_delta_q90=act_q90,
        action_delta_thr=act_thr,
        valve_p01=v_p01,
        valve_p99=v_p99,
        valve_std=v_std,
        fit_cycle_n=n_fit_cyc,
        fit_row_n=n_fit_rows,
        fit_action_n=n_fit_actions,
        diagnostics={
            "w1_cv_used": use_cv_w1,
            "w1_cv_rmse": round(w1_cv_rmse, 6),
            "w1_center": round(w1_center, 6),
            "w1_scale_pos": round(w1_scale_pos, 6),
            "w1_cost_center": round(cost_center, 6),
            "w1_cost_scale_pos": round(cost_scale_pos, 6),
            "w1_cost_scorable_rows": int(c_fin.size),
            "valve_resolution": round(float(v_res), 6),
            "action_delta_q90": round(act_q90, 6) if math.isfinite(act_q90) else float("nan"),
            "action_delta_thr": round(act_thr, 6) if math.isfinite(act_thr) else float("nan"),
            "fit_action_n": n_fit_actions,
        },
    )

    # Fit W2 Ridge recovery predictor on matched actions.
    m_ix = np.flatnonzero(
        matched
        & np.isfinite(act_bundle["resp_actual_dp_bar"])
        & np.isfinite(act_bundle["action_start_deficit"])
        & np.isfinite(act_bundle["action_delta_v"])
        & np.isfinite(act_bundle["resp_actual_dt_s"])
    )
    w2_cycles = np.unique(act_bundle["action_cycle_pos"][m_ix]) if m_ix.size > 0 else np.empty(0, dtype=np.int64)
    if n_fit_actions < min_actions or m_ix.size < min_actions or w2_cycles.size < min_cycles:
        w2_reason = (
            f"insufficient_valve_actions_{stage}_n={n_fit_actions}"
            if n_fit_actions < min_actions
            else f"insufficient_w2_matched_responses_{stage}_n={m_ix.size}_cyc={w2_cycles.size}"
        )
        w2_params = StageW2Params(
            stage=stage,
            active=False,
            status="not_applicable",
            reason=w2_reason,
            primary_head=None,
            nolag_head=None,
            deficit_center=0.0,
            deficit_scale_pos=w2_scale_floor,
            fit_cycle_n=int(w2_cycles.size),
            fit_action_n=n_fit_actions,
            fit_matched_n=int(m_ix.size),
            diagnostics={"fit_action_n": n_fit_actions, "fit_matched_n": int(m_ix.size)},
        )
        return StageCompModelParams(stage=stage, w1=w1_params, w2=w2_params)

    xw2_pri = np.column_stack(
        [
            act_bundle["resp_actual_dt_s"][m_ix],
            act_bundle["action_start_deficit"][m_ix],
            act_bundle["action_delta_v"][m_ix],
            act_bundle["action_pre_slope"][m_ix],
            act_bundle["action_sp_missing"][m_ix],
        ]
    )
    xw2_nol = np.column_stack(
        [
            act_bundle["resp_actual_dt_s"][m_ix],
            act_bundle["action_start_deficit"][m_ix],
            act_bundle["action_delta_v"][m_ix],
            act_bundle["action_sp_missing"][m_ix],
        ]
    )
    yw2 = act_bundle["resp_actual_dp_bar"][m_ix]
    cpos_w2 = act_bundle["action_cycle_pos"][m_ix]
    w2_min_rows = min(min_rows, max(4, int(m_ix.size // 2)))

    # Time-blocked CV for W2 recovery-deficit scale calibration.
    eff_cv_w2 = min(max(1, n_cv), int(w2_cycles.size))
    cv_pred_w2 = np.full(m_ix.size, np.nan, dtype=np.float64)
    if eff_cv_w2 >= 2:
        w2_blocks = np.array_split(np.sort(w2_cycles), eff_cv_w2)
        c_to_f = np.full(train_series.n_cycles, -1, dtype=np.int64)
        for fi, blk in enumerate(w2_blocks):
            c_to_f[blk] = fi
        rf = c_to_f[cpos_w2]
        for fi in range(len(w2_blocks)):
            vm = rf == fi
            tm = ~vm
            if int(np.sum(tm)) < w2_min_rows or not np.any(vm):
                continue
            hp2 = _fit_ridge_head(
                xw2_pri[tm],
                yw2[tm],
                W2_FEAT_PRIMARY,
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=w2_min_rows,
            )
            hn2 = _fit_ridge_head(
                xw2_nol[tm],
                yw2[tm],
                W2_FEAT_NOLAG,
                ridge_alpha=ridge_alpha,
                min_feature_std=min_f_std,
                min_fit_rows=w2_min_rows,
            )
            pv = _predict_ridge_head(xw2_pri[vm], hp2)
            miss_v = ~np.isfinite(pv)
            if np.any(miss_v) and hn2 is not None:
                pv[miss_v] = _predict_ridge_head(xw2_nol[vm][miss_v], hn2)
            cv_pred_w2[vm] = pv

    w2_head_pri = _fit_ridge_head(
        xw2_pri,
        yw2,
        W2_FEAT_PRIMARY,
        ridge_alpha=ridge_alpha,
        min_feature_std=min_f_std,
        min_fit_rows=w2_min_rows,
    )
    w2_head_nol = _fit_ridge_head(
        xw2_nol,
        yw2,
        W2_FEAT_NOLAG,
        ridge_alpha=ridge_alpha,
        min_feature_std=min_f_std,
        min_fit_rows=w2_min_rows,
    )
    pred_w2_full = _predict_ridge_head(xw2_pri, w2_head_pri)
    miss_w2 = ~np.isfinite(pred_w2_full)
    if np.any(miss_w2) and w2_head_nol is not None:
        pred_w2_full[miss_w2] = _predict_ridge_head(xw2_nol[miss_w2], w2_head_nol)

    use_cv_w2 = bool(np.all(np.isfinite(cv_pred_w2)))
    ref_pred_w2 = cv_pred_w2 if use_cv_w2 else pred_w2_full
    # Positive deficit = expected more recovery than actually occurred (pred - actual).
    deficit_fit = ref_pred_w2 - yw2
    def_center, def_scale_pos, _ = _estimate_directional_scales(deficit_fit, scale_floor=w2_scale_floor)
    w2_rmse = float(np.sqrt(np.mean(deficit_fit * deficit_fit))) if np.all(np.isfinite(deficit_fit)) else float("nan")

    w2_params = StageW2Params(
        stage=stage,
        active=bool(w2_head_pri is not None or w2_head_nol is not None),
        status="ok" if (w2_head_pri is not None or w2_head_nol is not None) else "fit_failed",
        reason="ok" if (w2_head_pri is not None or w2_head_nol is not None) else f"w2_ridge_fit_failed_{stage}",
        primary_head=w2_head_pri,
        nolag_head=w2_head_nol,
        deficit_center=def_center,
        deficit_scale_pos=def_scale_pos,
        fit_cycle_n=int(w2_cycles.size),
        fit_action_n=n_fit_actions,
        fit_matched_n=int(m_ix.size),
        diagnostics={
            "w2_cv_used": use_cv_w2,
            "w2_cv_rmse_bar": round(w2_rmse, 6) if math.isfinite(w2_rmse) else float("nan"),
            "w2_deficit_center_bar": round(def_center, 6),
            "w2_deficit_scale_pos_bar": round(def_scale_pos, 6),
            "fit_action_n": n_fit_actions,
            "fit_matched_n": int(m_ix.size),
            "fit_action_response_rate": round(float(m_ix.size) / max(1.0, float(n_fit_actions)), 4),
        },
    )
    return StageCompModelParams(stage=stage, w1=w1_params, w2=w2_params)


def _predict_w1_single(
    design: Mapping[str, Any],
    w1: StageW1Params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict W1 valve expectation, signed residual, and standardized z for one fitted stage."""
    elig = design["eligible"]
    y_val = design["y_val"]
    base_pred = _lookup_progress_curve(design["prog"], w1.bin_edges, w1.bin_medians)
    pred = base_pred.copy()
    if w1.primary_head is not None:
        corr = _predict_ridge_head(design["x_primary"], w1.primary_head)
        if w1.nolag_head is not None:
            miss = (~np.isfinite(corr)) & elig
            if np.any(miss):
                corr[miss] = _predict_ridge_head(design["x_nolag"][miss], w1.nolag_head)
        ok_c = np.isfinite(corr)
        pred[ok_c] = base_pred[ok_c] + corr[ok_c]
    sc = elig & np.isfinite(y_val) & np.isfinite(pred)
    signed = np.full(y_val.size, np.nan, dtype=np.float64)
    z = np.full(y_val.size, np.nan, dtype=np.float64)
    signed[sc] = y_val[sc] - pred[sc]
    z[sc] = (signed[sc] - w1.resid_center) / w1.scale_pos
    return pred, signed, z


def _predict_w2_single(
    act_bundle: Mapping[str, np.ndarray],
    w2: StageW2Params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict W2 pressure recovery, recovery deficit, and standardized z on detected actions."""
    n_a = int(act_bundle["action_row_idx"].size)
    pred_dp = np.full(n_a, np.nan, dtype=np.float64)
    deficit = np.full(n_a, np.nan, dtype=np.float64)
    z = np.full(n_a, np.nan, dtype=np.float64)
    sc = np.zeros(n_a, dtype=bool)
    if n_a == 0 or not w2.active:
        return sc, pred_dp, deficit, z

    matched = act_bundle["resp_matched"]
    xw2_pri = np.column_stack(
        [
            act_bundle["resp_actual_dt_s"],
            act_bundle["action_start_deficit"],
            act_bundle["action_delta_v"],
            act_bundle["action_pre_slope"],
            act_bundle["action_sp_missing"],
        ]
    )
    xw2_nol = np.column_stack(
        [
            act_bundle["resp_actual_dt_s"],
            act_bundle["action_start_deficit"],
            act_bundle["action_delta_v"],
            act_bundle["action_sp_missing"],
        ]
    )
    p_hat = _predict_ridge_head(xw2_pri, w2.primary_head)
    miss = (~np.isfinite(p_hat)) & matched
    if np.any(miss) and w2.nolag_head is not None:
        p_hat[miss] = _predict_ridge_head(xw2_nol[miss], w2.nolag_head)

    actual_dp = act_bundle["resp_actual_dp_bar"]
    sc = matched & np.isfinite(p_hat) & np.isfinite(actual_dp)
    pred_dp[sc] = p_hat[sc]
    deficit[sc] = p_hat[sc] - actual_dp[sc]
    z[sc] = (deficit[sc] - w2.deficit_center) / w2.deficit_scale_pos
    return sc, pred_dp, deficit, z


def _finalize_stage_eval(
    series: HoldCompensationSeries,
    row_idx: np.ndarray,
    stage: str,
    design: Mapping[str, Any],
    w1_pred: np.ndarray,
    w1_signed: np.ndarray,
    w1_z: np.ndarray,
    w1_cost_sc: np.ndarray,
    w1_cost_raw: np.ndarray,
    w1_cost_z: np.ndarray,
    w1_valid_dur: np.ndarray,
    w1_cost_reasons: np.ndarray,
    act_bundle: Mapping[str, np.ndarray],
    w2_sc: np.ndarray,
    w2_pred_dp: np.ndarray,
    w2_deficit: np.ndarray,
    w2_z: np.ndarray,
    model_cfg: Mapping[str, Any],
) -> StageCompEvalResult:
    w3_mode = str(model_cfg.get("w3_w1_mode", "peak")).strip().lower()
    w1_for_w3 = act_bundle["action_w1_cost_z"] if w3_mode == "cost_30s" else act_bundle["action_w1_z"]
    w3_sc = w2_sc & np.isfinite(w1_for_w3) & np.isfinite(w2_z)
    w3_z = np.full(w2_z.size, np.nan, dtype=np.float64)
    w3_z[w3_sc] = np.minimum(w1_for_w3[w3_sc], w2_z[w3_sc])

    w1_elig_final = design["eligible"] & np.isfinite(w1_z)
    w1_reasons = design["reasons"].copy()
    pred_fail = design["eligible"] & (~np.isfinite(w1_z))
    if np.any(pred_fail):
        w1_reasons[pred_fail] = f"missing_w1_prediction_{stage}"

    cost_reasons_out = w1_cost_reasons.copy()
    miss_base = (~w1_elig_final) & (cost_reasons_out == "")
    if np.any(miss_base):
        cost_reasons_out[miss_base] = w1_reasons[miss_base]

    return StageCompEvalResult(
        stage=stage,
        row_idx=row_idx,
        w1_eligible=w1_elig_final,
        w1_predicted=w1_pred,
        w1_signed_resid=w1_signed,
        w1_z=w1_z,
        w1_reasons=w1_reasons,
        w1_cost_scorable=w1_cost_sc & np.isfinite(w1_cost_z),
        w1_cost_raw=w1_cost_raw,
        w1_cost_z=w1_cost_z,
        w1_valid_dur_s=w1_valid_dur,
        w1_cost_reasons=cost_reasons_out,
        action_row_idx=act_bundle["action_row_idx"],
        action_local_idx=act_bundle["action_local_idx"],
        action_cycle_pos=act_bundle["action_cycle_pos"],
        action_cycle_idx=act_bundle["action_cycle_idx"],
        action_id=act_bundle["action_id"],
        action_obs_time_s=act_bundle["action_obs_time_s"],
        action_arr_time_s=act_bundle["action_arr_time_s"],
        action_delta_v=act_bundle["action_delta_v"],
        action_start_p=act_bundle["action_start_p"],
        action_start_deficit=act_bundle["action_start_deficit"],
        action_pre_slope=act_bundle["action_pre_slope"],
        action_sp_missing=act_bundle["action_sp_missing"],
        action_w1_z=act_bundle["action_w1_z"],
        action_w1_cost_z=act_bundle["action_w1_cost_z"],
        resp_matched=act_bundle["resp_matched"],
        resp_row_idx=act_bundle["resp_row_idx"],
        resp_obs_time_s=act_bundle["resp_obs_time_s"],
        resp_arr_time_s=act_bundle["resp_arr_time_s"],
        resp_evidence_time_s=act_bundle["resp_evidence_time_s"],
        resp_actual_dt_s=act_bundle["resp_actual_dt_s"],
        resp_actual_dp_bar=act_bundle["resp_actual_dp_bar"],
        resp_pred_dp_bar=w2_pred_dp,
        resp_pressure_fresh=act_bundle["resp_pressure_fresh"],
        resp_unmatched_reason=act_bundle["resp_unmatched_reason"],
        w2_scorable=w2_sc,
        w2_deficit_bar=w2_deficit,
        w2_z=w2_z,
        w3_scorable=w3_sc,
        w3_z=w3_z,
    )


def evaluate_stage_compensation(
    eval_series: HoldCompensationSeries,
    params: StageCompModelParams,
    model_cfg: Mapping[str, Any],
) -> StageCompEvalResult:
    """Evaluate W1 peak, W1 30s integral, W2 pressure recovery, and W3 joint anomaly for one stage."""
    stage = params.stage
    if not params.w1.active or eval_series.n_rows == 0:
        return _empty_eval_result(stage)

    row_idx = np.flatnonzero(eval_series.stage_code == STAGE_TO_CODE[stage])
    if row_idx.size == 0:
        return _empty_eval_result(stage)

    design = _extract_w1_stage_design(eval_series, row_idx, stage, model_cfg)
    w1_pred, w1_signed, w1_z = _predict_w1_single(design, params.w1)

    win_s = float(model_cfg.get("integral_window_s", 30.0))
    min_valid_s = float(model_cfg.get("integral_min_valid_s", 20.0))
    max_gap_s = float(model_cfg.get("integral_max_gap_s", 3.0))
    sample_valid = design["eligible"] & eval_series.valve_fresh[row_idx] & np.isfinite(w1_z)
    c_sc, c_raw, c_dur, c_reasons = compute_w1_30s_cost_integral(
        eval_series.obs_time_s[row_idx],
        eval_series.cycle_pos[row_idx],
        eval_series.stage_block_id[row_idx],
        np.maximum(0.0, w1_z),
        sample_valid,
        stage=stage,
        non_monotonic_cycles=eval_series.non_monotonic_cycles,
        window_s=win_s,
        min_valid_s=min_valid_s,
        max_gap_s=max_gap_s,
    )
    c_z = np.full(row_idx.size, np.nan, dtype=np.float64)
    c_z[c_sc] = (c_raw[c_sc] - params.w1.cost_center) / params.w1.cost_scale_pos

    act_bundle = detect_actions_and_match_responses(
        eval_series,
        row_idx,
        stage=stage,
        action_delta_thr=params.w1.action_delta_thr,
        w1_z=w1_z,
        w1_cost_z=c_z,
        model_cfg=model_cfg,
    )
    w2_sc, w2_pred_dp, w2_deficit, w2_z = _predict_w2_single(act_bundle, params.w2)
    return _finalize_stage_eval(
        eval_series,
        row_idx,
        stage,
        design,
        w1_pred,
        w1_signed,
        w1_z,
        c_sc,
        c_raw,
        c_z,
        c_dur,
        c_reasons,
        act_bundle,
        w2_sc,
        w2_pred_dp,
        w2_deficit,
        w2_z,
        model_cfg,
    )


def evaluate_source_ensemble_stage_compensation(
    eval_series: HoldCompensationSeries,
    source_params_list: Sequence[StageCompModelParams],
    model_cfg: Mapping[str, Any],
) -> StageCompEvalResult:
    """Evaluate equal-weighted frozen source-machine ensemble on target with strict per-row causality.

    Each active source predictor produces a training-standardized score; active sources are averaged
    with equal weight. Out-of-support target valve values are masked causally per observation
    (never peeking at future cycles) so prefix and future-batch invariance hold strictly.
    """
    active_src = [p for p in source_params_list if p.w1.active]
    if not active_src or eval_series.n_rows == 0:
        stage = source_params_list[0].stage if source_params_list else "P3B"
        return _empty_eval_result(stage)

    stage = active_src[0].stage
    row_idx = np.flatnonzero(eval_series.stage_code == STAGE_TO_CODE[stage])
    if row_idx.size == 0:
        return _empty_eval_result(stage)

    design = _extract_w1_stage_design(eval_series, row_idx, stage, model_cfg)

    # Causal per-observation scale-support guard against physically incompatible target valve scales.
    max_ratio = float(model_cfg.get("transfer_scale_max_ratio", 10.0))
    src_p01 = min(p.w1.valve_p01 for p in active_src if math.isfinite(p.w1.valve_p01))
    src_p99 = max(p.w1.valve_p99 for p in active_src if math.isfinite(p.w1.valve_p99))
    src_span = max(1.0, src_p99 - src_p01)
    lo_bound = src_p01 - max_ratio * src_span
    hi_bound = src_p99 + max_ratio * src_span
    v_obs = design["y_val"]
    in_scale = np.isfinite(v_obs) & (v_obs >= lo_bound) & (v_obs <= hi_bound)

    m = row_idx.size
    pred_stack = np.empty((len(active_src), m), dtype=np.float64)
    signed_stack = np.empty((len(active_src), m), dtype=np.float64)
    z_stack = np.empty((len(active_src), m), dtype=np.float64)
    for k, sp in enumerate(active_src):
        pr_k, sr_k, z_k = _predict_w1_single(design, sp.w1)
        pred_stack[k] = pr_k
        signed_stack[k] = sr_k
        z_stack[k] = z_k

    # Equal-weighted mean across active source machines.
    valid_cnt = np.sum(np.isfinite(z_stack), axis=0)
    ok_ens = (valid_cnt > 0) & in_scale
    w1_pred = np.full(m, np.nan, dtype=np.float64)
    w1_signed = np.full(m, np.nan, dtype=np.float64)
    w1_z = np.full(m, np.nan, dtype=np.float64)
    if np.any(ok_ens):
        w1_pred[ok_ens] = np.nanmean(pred_stack[:, ok_ens], axis=0)
        w1_signed[ok_ens] = np.nanmean(signed_stack[:, ok_ens], axis=0)
        w1_z[ok_ens] = np.nanmean(z_stack[:, ok_ens], axis=0)

    out_of_scale = design["eligible"] & (~in_scale)
    if np.any(out_of_scale):
        design["reasons"][out_of_scale] = f"target_valve_scale_unsupported_{stage}"
        design["eligible"] = design["eligible"] & in_scale

    win_s = float(model_cfg.get("integral_window_s", 30.0))
    min_valid_s = float(model_cfg.get("integral_min_valid_s", 20.0))
    max_gap_s = float(model_cfg.get("integral_max_gap_s", 3.0))
    sample_valid = design["eligible"] & eval_series.valve_fresh[row_idx] & np.isfinite(w1_z)
    c_sc, c_raw, c_dur, c_reasons = compute_w1_30s_cost_integral(
        eval_series.obs_time_s[row_idx],
        eval_series.cycle_pos[row_idx],
        eval_series.stage_block_id[row_idx],
        np.maximum(0.0, w1_z),
        sample_valid,
        stage=stage,
        non_monotonic_cycles=eval_series.non_monotonic_cycles,
        window_s=win_s,
        min_valid_s=min_valid_s,
        max_gap_s=max_gap_s,
    )
    # Standardize 30s integral with each source's training scale, then average equally across sources.
    c_z = np.full(m, np.nan, dtype=np.float64)
    if np.any(c_sc):
        cz_parts = [(c_raw[c_sc] - sp.w1.cost_center) / sp.w1.cost_scale_pos for sp in active_src]
        c_z[c_sc] = np.mean(np.vstack(cz_parts), axis=0)

    # Source action threshold: equal-weighted median across active sources.
    src_thrs = [sp.w1.action_delta_thr for sp in active_src if math.isfinite(sp.w1.action_delta_thr)]
    ens_act_thr = float(np.median(src_thrs)) if src_thrs else float("nan")
    act_bundle = detect_actions_and_match_responses(
        eval_series,
        row_idx,
        stage=stage,
        action_delta_thr=ens_act_thr,
        w1_z=w1_z,
        w1_cost_z=c_z,
        model_cfg=model_cfg,
    )

    active_w2_src = [sp for sp in active_src if sp.w2.active]
    n_a = int(act_bundle["action_row_idx"].size)
    if active_w2_src and n_a > 0:
        p2_stack = np.empty((len(active_w2_src), n_a), dtype=np.float64)
        d2_stack = np.empty((len(active_w2_src), n_a), dtype=np.float64)
        z2_stack = np.empty((len(active_w2_src), n_a), dtype=np.float64)
        for k, sp in enumerate(active_w2_src):
            _, p_k, d_k, z_k = _predict_w2_single(act_bundle, sp.w2)
            p2_stack[k] = p_k
            d2_stack[k] = d_k
            z2_stack[k] = z_k
        ok2 = np.sum(np.isfinite(z2_stack), axis=0) > 0
        w2_sc = ok2
        w2_pred = np.full(n_a, np.nan, dtype=np.float64)
        w2_def = np.full(n_a, np.nan, dtype=np.float64)
        w2_z = np.full(n_a, np.nan, dtype=np.float64)
        if np.any(ok2):
            w2_pred[ok2] = np.nanmean(p2_stack[:, ok2], axis=0)
            w2_def[ok2] = np.nanmean(d2_stack[:, ok2], axis=0)
            w2_z[ok2] = np.nanmean(z2_stack[:, ok2], axis=0)
    else:
        w2_sc = np.zeros(n_a, dtype=bool)
        w2_pred = np.full(n_a, np.nan, dtype=np.float64)
        w2_def = np.full(n_a, np.nan, dtype=np.float64)
        w2_z = np.full(n_a, np.nan, dtype=np.float64)

    return _finalize_stage_eval(
        eval_series,
        row_idx,
        stage,
        design,
        w1_pred,
        w1_signed,
        w1_z,
        c_sc,
        c_raw,
        c_z,
        c_dur,
        c_reasons,
        act_bundle,
        w2_sc,
        w2_pred,
        w2_def,
        w2_z,
        model_cfg,
    )


__all__ = [
    "HOLD_STAGES_V3",
    "HOLD_STAGE_CODES_V3",
    "HoldCompensationSeries",
    "StageCompEvalResult",
    "StageCompModelParams",
    "StageW1Params",
    "StageW2Params",
    "W1_FEAT_NOLAG",
    "W1_FEAT_PRIMARY",
    "W2_FEAT_NOLAG",
    "W2_FEAT_PRIMARY",
    "compute_w1_30s_cost_integral",
    "detect_actions_and_match_responses",
    "evaluate_source_ensemble_stage_compensation",
    "evaluate_stage_compensation",
    "extract_hold_compensation_series",
    "fit_stage_compensation_model",
]
