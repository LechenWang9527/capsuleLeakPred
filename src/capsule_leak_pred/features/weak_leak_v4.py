"""P4A 0-20s temperature-pressure link features and R1 pre-exhaust profiles (v4).

Strictly causal, zero-target-leakage feature extraction for weak leak analysis:
- Fits per-(tau_bin, pressure_drop_bin) robust normal temperature-rise tables
  with strict minimum cycle support (< min_bin_cycles masked to NaN).
- Enforces fresh temperature and fresh pressure intersection, before_unload
  masking, arrival-order streaming, and >= min_consecutive_fresh consecutive
  points before emitting 0-20s causal online running maximums.
- Supports causal 1-valid-sample lagged previous-pressure-bin negative control.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.transfer_v3 import (
    TransferInputV3,
    estimate_measurement_resolution,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    R1_STEADY_CHANNEL_COLS_V4,
    TPLinkBinReferenceV4,
    TPLinkFeatureBundleV4,
)

LOGGER = logging.getLogger(__name__)

PRE_EXHAUST_SETPOINT_STAGES: frozenset[str] = frozenset({"P2A", "P2B", "P3A", "P3B"})
R1_ALL_CHANNELS_V4: tuple[str, ...] = R1_STEADY_CHANNEL_COLS_V4 + ("pressure_setpoint_bar",)


@dataclass(frozen=True)
class PreExhaustProfileV4:
    """Robust pre-exhaust operating-state reference derived from fit/source cycles."""

    state_key: str
    n_cycles: int
    medians: dict[str, float]
    iqrs: dict[str, float]
    scales: dict[str, float]
    active_channels: tuple[str, ...]
    setpoint_present: bool
    distance_support_q95: float
    channel_count: int


@dataclass(frozen=True)
class _ObsLookupGrid:
    """Aligned P4A observation fields mapped onto curves offset columns."""

    present: np.ndarray  # (N, T) bool
    arrival_time: np.ndarray  # (N, T) float64
    obs_time: np.ndarray  # (N, T) float64
    temp_c: np.ndarray  # (N, T) float64
    temp_fresh: np.ndarray  # (N, T) bool
    pressure_bar: np.ndarray  # (N, T) float64
    pressure_fresh: np.ndarray  # (N, T) bool
    before_unload: np.ndarray  # (N, T) bool


def extract_pre_exhaust_steady_matrix_v4(
    inp: TransferInputV3,
    *,
    optional_setpoint_col: str = "pressure_setpoint_bar",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract R1 pre-exhaust steady features vectorized across all cycles in O(N + M).

    Returns:
        df: DataFrame aligned 1:1 with ``inp.cycles`` containing ``R1_ALL_CHANNELS_V4``.
        anomaly_flag: Boolean (N,) vector indicating acquisition/collection anomaly.
        steady_ok: Boolean (N,) vector indicating valid pre-exhaust steady state.
    """
    cyc = inp.cycles
    n = int(len(cyc))
    data: dict[str, np.ndarray] = {}
    for col in R1_STEADY_CHANNEL_COLS_V4:
        if col in cyc.columns:
            arr = cyc[col].to_numpy(dtype=np.float64).copy()
            arr[~np.isfinite(arr)] = np.nan
        else:
            arr = np.full(n, np.nan, dtype=np.float64)
        data[col] = arr

    sp_arr = np.full(n, np.nan, dtype=np.float64)
    if (
        n > 0
        and inp.observations is not None
        and not inp.observations.empty
        and optional_setpoint_col in inp.observations.columns
    ):
        obs = inp.observations
        sp_vals = obs[optional_setpoint_col].to_numpy(dtype=np.float64)
        st_arr = obs["stage"].astype(str).to_numpy(dtype=object)
        sp_valid = (
            obs["pressure_setpoint_valid"].to_numpy(dtype=bool)
            if "pressure_setpoint_valid" in obs.columns
            else np.ones(len(obs), dtype=bool)
        )
        m = np.isin(st_arr, list(PRE_EXHAUST_SETPOINT_STAGES)) & sp_valid & np.isfinite(sp_vals)
        if np.any(m):
            sub_cids = obs.loc[m, "cycle_idx"].to_numpy(dtype=np.int64)
            sub_sp = sp_vals[m]
            med_by_cid = (
                pd.Series(sub_sp)
                .groupby(sub_cids, sort=False)
                .median()
                .to_dict()
            )
            cids_cyc = cyc["cycle_idx"].to_numpy(dtype=np.int64)
            for idx_r, cid_v in enumerate(cids_cyc.tolist()):
                if cid_v in med_by_cid:
                    val = float(med_by_cid[cid_v])
                    if math.isfinite(val):
                        sp_arr[idx_r] = val
    data["pressure_setpoint_bar"] = sp_arr

    anom = (
        cyc["collection_anomaly_flag"].to_numpy(dtype=bool)
        if "collection_anomaly_flag" in cyc.columns
        else np.zeros(n, dtype=bool)
    )
    steady_ok = (
        cyc["pre_exhaust_steady_ok"].to_numpy(dtype=bool)
        if "pre_exhaust_steady_ok" in cyc.columns
        else np.ones(n, dtype=bool)
    )
    return pd.DataFrame(data), anom, steady_ok


def fit_pre_exhaust_profile_v4(
    fit_input: TransferInputV3,
    *,
    iqr_divisor: float = 1.349,
    support_quantile: float = 0.95,
    scale_floor: float = 1e-3,
    require_both_sources_and_target_setpoint: bool = True,
) -> PreExhaustProfileV4:
    """Fit robust pre-exhaust medians, IQRs, and 95% support quantile on fit cycles."""
    df, anom, steady_ok = extract_pre_exhaust_steady_matrix_v4(fit_input)
    valid_rows = (~anom) & steady_ok
    sub = df.loc[valid_rows] if np.any(valid_rows) else df

    medians: dict[str, float] = {}
    iqrs: dict[str, float] = {}
    scales: dict[str, float] = {}
    active: list[str] = []

    for col in R1_ALL_CHANNELS_V4:
        vals = sub[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            medians[col] = float("nan")
            iqrs[col] = float("nan")
            scales[col] = float("nan")
            continue
        med = float(np.median(fin))
        iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25)) if fin.size >= 4 else 0.0
        scl = max(iqr / max(float(iqr_divisor), 1e-6), float(scale_floor))
        medians[col] = med
        iqrs[col] = iqr
        scales[col] = scl
        active.append(col)

    setpoint_present = math.isfinite(medians.get("pressure_setpoint_bar", float("nan")))
    profile = PreExhaustProfileV4(
        state_key=fit_input.state_key,
        n_cycles=int(sub.shape[0]),
        medians=medians,
        iqrs=iqrs,
        scales=scales,
        active_channels=tuple(active),
        setpoint_present=setpoint_present,
        distance_support_q95=float("nan"),
        channel_count=len(active),
    )
    if sub.shape[0] > 0 and active:
        dists = compute_pre_exhaust_distance_matrix_v4(
            sub,
            profile,
            require_both_sources_and_target_setpoint=require_both_sources_and_target_setpoint,
        )
        fin_d = dists[np.isfinite(dists)]
        q95 = float(np.quantile(fin_d, float(support_quantile))) if fin_d.size > 0 else float("nan")
    else:
        q95 = float("nan")
    return PreExhaustProfileV4(
        state_key=profile.state_key,
        n_cycles=profile.n_cycles,
        medians=profile.medians,
        iqrs=profile.iqrs,
        scales=profile.scales,
        active_channels=profile.active_channels,
        setpoint_present=profile.setpoint_present,
        distance_support_q95=q95,
        channel_count=profile.channel_count,
    )


def compute_pre_exhaust_distance_matrix_v4(
    pre_df: pd.DataFrame,
    profile: PreExhaustProfileV4,
    *,
    require_both_sources_and_target_setpoint: bool = True,
) -> np.ndarray:
    """Compute RMS standardized pre-exhaust state distance for rows in ``pre_df``."""
    n = int(len(pre_df))
    if n == 0 or not profile.active_channels:
        return np.full(n, np.nan, dtype=np.float64)

    sum_sq = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    sp_available_in_target = bool(
        "pressure_setpoint_bar" in pre_df.columns
        and np.any(np.isfinite(pre_df["pressure_setpoint_bar"].to_numpy(dtype=np.float64)))
    )
    use_sp = (not require_both_sources_and_target_setpoint) or (
        profile.setpoint_present and sp_available_in_target
    )

    for col in profile.active_channels:
        if col == "pressure_setpoint_bar" and not use_sp:
            continue
        med = float(profile.medians.get(col, float("nan")))
        scl = float(profile.scales.get(col, float("nan")))
        if not (math.isfinite(med) and math.isfinite(scl) and scl > 0.0):
            continue
        vals = pre_df[col].to_numpy(dtype=np.float64) if col in pre_df.columns else np.full(n, np.nan)
        fin = np.isfinite(vals)
        z = np.where(fin, (vals - med) / scl, 0.0)
        sum_sq += z * z
        cnt += fin.astype(np.float64)

    out = np.full(n, np.nan, dtype=np.float64)
    ok = cnt > 0.0
    out[ok] = np.sqrt(sum_sq[ok] / cnt[ok])
    return out


def match_pre_exhaust_sources_v4(
    eval_input: TransferInputV3,
    source_profiles: Sequence[PreExhaustProfileV4],
    *,
    source_recipes: Sequence[set[str]] | None = None,
    require_both_sources_and_target_setpoint: bool = True,
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically match each target cycle to the closest applicable source profile.

    Returns:
        best_src_idx: (N,) int64 index into ``source_profiles`` (-1 when no valid source exists).
        best_dist: (N,) float64 nearest pre-exhaust RMS distance.
        in_support: (N,) bool whether ``best_dist <= support_q95`` for matched source.
        recipe_matched: (N,) bool whether verified target recipe matches matched source.
    """
    n = eval_input.n_cycles
    if n == 0 or not source_profiles:
        return (
            np.full(n, -1, dtype=np.int64),
            np.full(n, np.nan, dtype=np.float64),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
        )

    pre_df, _, _ = extract_pre_exhaust_steady_matrix_v4(eval_input)
    n_src = len(source_profiles)
    dist_mat = np.full((n, n_src), np.nan, dtype=np.float64)
    for s_idx, prof in enumerate(source_profiles):
        dist_mat[:, s_idx] = compute_pre_exhaust_distance_matrix_v4(
            pre_df,
            prof,
            require_both_sources_and_target_setpoint=require_both_sources_and_target_setpoint,
        )

    cyc = eval_input.cycles
    rec_ids = (
        cyc["recipe_id"].astype(str).to_numpy(dtype=object)
        if "recipe_id" in cyc.columns
        else np.full(n, "", dtype=object)
    )
    rec_ver = (
        cyc["recipe_verified"].to_numpy(dtype=bool)
        if "recipe_verified" in cyc.columns
        else np.zeros(n, dtype=bool)
    )

    best_idx = np.full(n, -1, dtype=np.int64)
    best_dist = np.full(n, np.nan, dtype=np.float64)
    in_sup = np.zeros(n, dtype=bool)
    rec_matched = np.zeros(n, dtype=bool)

    for i in range(n):
        row_d = dist_mat[i]
        fin_s = np.flatnonzero(np.isfinite(row_d))
        if fin_s.size == 0:
            # Deterministic lexical tie-break by state_key when pre-exhaust channels are all NaN.
            ranked = sorted(range(n_src), key=lambda s: str(source_profiles[s].state_key))
            best_idx[i] = int(ranked[0])
            continue

        t_rec = str(rec_ids[i]) if bool(rec_ver[i]) else ""
        # Prefer verified recipe overlap and in-95%-support sources without dropping coverage.
        def _sort_key(s_idx: int) -> tuple[int, int, float, str]:
            d_val = float(row_d[s_idx])
            q95 = float(source_profiles[s_idx].distance_support_q95)
            sup_ok = 0 if (math.isfinite(q95) and d_val <= q95 + tie_tol) else 1
            rec_ok = (
                0
                if (t_rec and source_recipes is not None and t_rec in source_recipes[s_idx])
                else 1
            )
            q_bucket = float(round(d_val / max(tie_tol, 1e-12)) * max(tie_tol, 1e-12))
            return (rec_ok, sup_ok, q_bucket, str(source_profiles[s_idx].state_key))

        chosen = min(fin_s.tolist(), key=_sort_key)
        d_chosen = float(row_d[chosen])
        q95_chosen = float(source_profiles[chosen].distance_support_q95)
        best_idx[i] = int(chosen)
        best_dist[i] = d_chosen
        in_sup[i] = bool(math.isfinite(q95_chosen) and d_chosen <= q95_chosen + tie_tol)
        rec_matched[i] = bool(
            t_rec and source_recipes is not None and t_rec in source_recipes[chosen]
        )

    return best_idx, best_dist, in_sup, rec_matched


def _build_p4a_obs_grid(
    inp: TransferInputV3,
    sel_cols: np.ndarray,
    offsets_s: np.ndarray,
) -> tuple[_ObsLookupGrid, bool]:
    """Align causal P4A observations onto the `(N, len(offsets_s))` offset grid."""
    n = inp.n_cycles
    t_len = int(offsets_s.size)
    curves = inp.curves
    cids = inp.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = inp.cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = inp.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    has_obs = inp.observations is not None and not inp.observations.empty
    t_fresh_base = np.asarray(curves.temp_fresh_mask[:, sel_cols], dtype=bool)
    p_fresh_base = np.asarray(curves.pressure_fresh_mask[:, sel_cols], dtype=bool)
    bu_base = np.asarray(curves.before_unload_mask[:, sel_cols], dtype=bool)
    temp_base = np.asarray(curves.temp_raw[:, sel_cols], dtype=np.float64)
    press_base = np.asarray(curves.pressure[:, sel_cols], dtype=np.float64)

    obs_time_grid = np.where(
        (anch_valid & np.isfinite(anch_sec))[:, None],
        anch_sec[:, None] + offsets_s[None, :].astype(np.float64),
        np.nan,
    )

    if not has_obs:
        present = (
            (anch_valid & np.isfinite(anch_sec))[:, None]
            & (
                np.asarray(curves.temp_obs_mask[:, sel_cols], dtype=bool)
                | np.asarray(curves.pressure_obs_mask[:, sel_cols], dtype=bool)
                | np.isfinite(temp_base)
                | np.isfinite(press_base)
            )
        )
        return (
            _ObsLookupGrid(
                present=present,
                arrival_time=obs_time_grid.copy(),
                obs_time=obs_time_grid,
                temp_c=temp_base,
                temp_fresh=t_fresh_base,
                pressure_bar=press_base,
                pressure_fresh=p_fresh_base,
                before_unload=bu_base,
            ),
            False,
        )

    assert inp.observations is not None
    obs = inp.observations
    cid_to_row = {int(c): idx for idx, c in enumerate(cids.tolist())}
    tau_to_col = {int(t): col for col, t in enumerate(offsets_s.tolist())}
    max_tau = int(offsets_s[-1]) if t_len > 0 else -1

    present = np.zeros((n, t_len), dtype=bool)
    arr_grid = np.full((n, t_len), np.nan, dtype=np.float64)
    t_val_grid = temp_base.copy()
    p_val_grid = press_base.copy()
    t_fresh_grid = np.zeros((n, t_len), dtype=bool)
    p_fresh_grid = np.zeros((n, t_len), dtype=bool)
    bu_grid = np.zeros((n, t_len), dtype=bool)

    rel_t0 = obs["rel_t0_s"].to_numpy(dtype=np.float64)
    obs_cids = obs["cycle_idx"].to_numpy(dtype=np.int64)
    cand_m = np.isfinite(rel_t0) & (rel_t0 >= -1e-6) & (rel_t0 <= float(max_tau) + 1e-6)
    if np.any(cand_m):
        sub_obs = obs.loc[cand_m]
        sub_cids = obs_cids[cand_m]
        sub_rel = np.rint(rel_t0[cand_m]).astype(np.int64)
        sub_obs_t = sub_obs["obs_time_s"].to_numpy(dtype=np.float64)
        sub_arr_t = sub_obs["arrival_time_s"].to_numpy(dtype=np.float64)
        sub_tc = sub_obs["temp_c"].to_numpy(dtype=np.float64)
        sub_tf = sub_obs["temp_fresh"].to_numpy(dtype=bool)
        sub_pb = sub_obs["pressure_bar"].to_numpy(dtype=np.float64)
        sub_pf = sub_obs["pressure_fresh"].to_numpy(dtype=bool)
        sub_bu = sub_obs["before_unload"].to_numpy(dtype=bool)

        for k_row in range(len(sub_obs)):
            r_idx = cid_to_row.get(int(sub_cids[k_row]))
            c_idx = tau_to_col.get(int(sub_rel[k_row]))
            if r_idx is None or c_idx is None:
                continue
            if not bool(anch_valid[r_idx]) or not math.isfinite(float(anch_sec[r_idx])):
                continue
            obs_t_k = float(sub_obs_t[k_row])
            arr_t_k = float(sub_arr_t[k_row])
            if not (math.isfinite(obs_t_k) and math.isfinite(arr_t_k)):
                continue
            if inp.cutoff_abs_time_s is not None:
                cut_abs = float(inp.cutoff_abs_time_s)
                if obs_t_k > cut_abs + 1e-9 or arr_t_k > cut_abs + 1e-9:
                    continue
            if inp.rel_t0_cutoff is not None:
                t0_lim = float(anch_sec[r_idx]) + float(inp.rel_t0_cutoff)
                if obs_t_k > t0_lim + 1e-9 or arr_t_k > t0_lim + 1e-9:
                    continue

            # Preserve earliest-arrival record if duplicates appear at the same grid offset.
            if present[r_idx, c_idx] and arr_t_k >= arr_grid[r_idx, c_idx]:
                continue
            present[r_idx, c_idx] = True
            arr_grid[r_idx, c_idx] = arr_t_k
            obs_time_grid[r_idx, c_idx] = obs_t_k
            if math.isfinite(float(sub_tc[k_row])):
                t_val_grid[r_idx, c_idx] = float(sub_tc[k_row])
            if math.isfinite(float(sub_pb[k_row])):
                p_val_grid[r_idx, c_idx] = float(sub_pb[k_row])
            t_fresh_grid[r_idx, c_idx] = bool(sub_tf[k_row]) and bool(t_fresh_base[r_idx, c_idx])
            p_fresh_grid[r_idx, c_idx] = bool(sub_pf[k_row]) and bool(p_fresh_base[r_idx, c_idx])
            bu_grid[r_idx, c_idx] = bool(sub_bu[k_row]) and bool(bu_base[r_idx, c_idx])

    return (
        _ObsLookupGrid(
            present=present,
            arrival_time=arr_grid,
            obs_time=obs_time_grid,
            temp_c=t_val_grid,
            temp_fresh=t_fresh_grid,
            pressure_bar=p_val_grid,
            pressure_fresh=p_fresh_grid,
            before_unload=bu_grid,
        ),
        True,
    )


def _extract_pre_pressure_vector(cyc: pd.DataFrame) -> np.ndarray:
    """Return pre-exhaust pressure baseline P_pre per cycle (falling back only to P3B hold)."""
    n = int(len(cyc))
    if "p4a_p_pre_bar" in cyc.columns:
        p_pre = cyc["p4a_p_pre_bar"].to_numpy(dtype=np.float64).copy()
    else:
        p_pre = np.full(n, np.nan, dtype=np.float64)
    if "p3b_hold_pressure_bar" in cyc.columns:
        p3b = cyc["p3b_hold_pressure_bar"].to_numpy(dtype=np.float64)
        fill = (~np.isfinite(p_pre)) & np.isfinite(p3b)
        p_pre[fill] = p3b[fill]
    return p_pre


def _extract_pre_temp_vector(cyc: pd.DataFrame) -> np.ndarray:
    """Return pre-exhaust temperature baseline T_pre per cycle (`p3b_pre_temp_at_t0_c`)."""
    n = int(len(cyc))
    if "p3b_pre_temp_at_t0_c" in cyc.columns:
        return cyc["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64).copy()
    return np.full(n, np.nan, dtype=np.float64)


def _pressure_drop_bin_index(
    ratio: float,
    press_bin_width: float,
    n_press_bins: int,
) -> int:
    """Map pressure drop ratio in [0, 1] into bin index [0, n_press_bins - 1]."""
    clipped = min(1.0, max(0.0, float(ratio)))
    idx = int(math.floor((clipped + 1e-12) / float(press_bin_width)))
    return max(0, min(n_press_bins - 1, idx))


def fit_p4a_tp_bin_reference_v4(
    fit_input: TransferInputV3,
    *,
    max_tau_s: int = 20,
    press_bin_width: float = 0.1,
    min_bin_cycles: int = 10,
    resolution_min_floor: float = 0.05,
    require_fresh_temp_and_press: bool = True,
    enforce_before_unload: bool = True,
) -> TPLinkBinReferenceV4:
    """Fit P4A 0-20s (tau_bin, pressure_drop_bin) normal delta-T reference table.

    Strictly fits on ``fit_input`` only. Sparse bins with fewer than ``min_bin_cycles``
    distinct supporting cycles are left explicitly NaN (no cross-bin interpolation).
    """
    max_tau = int(max_tau_s)
    bw = float(press_bin_width)
    if max_tau < 0 or bw <= 0.0:
        raise ValueError("max_tau_s must be >= 0 and press_bin_width must be > 0")
    n_press_bins = max(1, int(round(1.0 / bw)))
    tau_edges = np.arange(0, max_tau + 2, dtype=np.float64) - 0.5
    press_edges = np.linspace(0.0, 1.0, n_press_bins + 1, dtype=np.float64)
    n_tau_bins = max_tau + 1

    med_dt = np.full((n_tau_bins, n_press_bins), np.nan, dtype=np.float64)
    mad_dt = np.full((n_tau_bins, n_press_bins), np.nan, dtype=np.float64)
    sup_cyc = np.zeros((n_tau_bins, n_press_bins), dtype=np.int64)

    pre_prof = fit_pre_exhaust_profile_v4(fit_input)
    starts = fit_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    fin_starts = starts[np.isfinite(starts)]
    ref_accept_time = float(np.max(fin_starts)) if fin_starts.size > 0 else float("nan")

    curves = fit_input.curves
    all_offsets = curves.p4a_offsets_s.astype(np.int64)
    sel_cols = np.flatnonzero((all_offsets >= 0) & (all_offsets <= max_tau))
    if fit_input.n_cycles == 0 or sel_cols.size == 0:
        return TPLinkBinReferenceV4(
            state_key=fit_input.state_key,
            max_tau_s=max_tau,
            tau_bin_edges=tau_edges,
            press_bin_edges=press_edges,
            min_bin_cycles=int(min_bin_cycles),
            median_dt=med_dt,
            mad_dt=mad_dt,
            support_cycles=sup_cyc,
            temp_resolution_eps=float(resolution_min_floor),
            press_resolution_eps=min(float(resolution_min_floor), 0.01),
            pre_exhaust_medians=dict(pre_prof.medians),
            pre_exhaust_iqrs=dict(pre_prof.iqrs),
            ref_accept_time=ref_accept_time,
            applicable=False,
            reason="empty_fit_input_or_no_p4a_offsets",
        )

    offsets_s = all_offsets[sel_cols]
    obs_grid, _ = _build_p4a_obs_grid(fit_input, sel_cols, offsets_s)
    cyc = fit_input.cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = cyc["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = cyc["anchor_sec"].to_numpy(dtype=np.float64)
    anom = (
        cyc["collection_anomaly_flag"].to_numpy(dtype=bool)
        if "collection_anomaly_flag" in cyc.columns
        else np.zeros(fit_input.n_cycles, dtype=bool)
    )
    steady_ok = (
        cyc["pre_exhaust_steady_ok"].to_numpy(dtype=bool)
        if "pre_exhaust_steady_ok" in cyc.columns
        else np.ones(fit_input.n_cycles, dtype=bool)
    )
    t_pre = _extract_pre_temp_vector(cyc)
    p_pre = _extract_pre_pressure_vector(cyc)
    temp_rise_mat = np.asarray(curves.temp_rise[:, sel_cols], dtype=np.float64)

    press_vals_all: list[float] = []
    temp_vals_all: list[float] = []

    p_eps_min = min(float(resolution_min_floor), 0.01)
    # Collect valid points first to estimate sensor quantization floor before residual scaling.
    cand_records: list[tuple[int, int, int, float, float, float]] = []
    for i in range(fit_input.n_cycles):
        if (
            not bool(anch_valid[i])
            or not math.isfinite(float(anch_sec[i]))
            or bool(anom[i])
            or not bool(steady_ok[i])
            or not math.isfinite(float(t_pre[i]))
            or not math.isfinite(float(p_pre[i]))
            or float(p_pre[i]) <= p_eps_min
        ):
            continue
        cid = int(cids[i])
        t0_temp = float(t_pre[i])
        p0_press = float(p_pre[i])
        for j in range(offsets_s.size):
            if not bool(obs_grid.present[i, j]):
                continue
            if enforce_before_unload and not bool(obs_grid.before_unload[i, j]):
                continue
            if require_fresh_temp_and_press and not (
                bool(obs_grid.temp_fresh[i, j]) and bool(obs_grid.pressure_fresh[i, j])
            ):
                continue
            t_cur = float(obs_grid.temp_c[i, j])
            p_cur = float(obs_grid.pressure_bar[i, j])
            dt_val = float(temp_rise_mat[i, j])
            if not math.isfinite(dt_val) and math.isfinite(t_cur):
                dt_val = t_cur - t0_temp
            if not (math.isfinite(dt_val) and math.isfinite(p_cur)):
                continue
            temp_vals_all.append(t_cur if math.isfinite(t_cur) else dt_val)
            press_vals_all.append(p_cur)
            bt = int(offsets_s[j])
            if 0 <= bt < n_tau_bins:
                cand_records.append((i, cid, bt, p_cur, p0_press, dt_val))

    temp_res_eps = (
        float(estimate_measurement_resolution(np.asarray(temp_vals_all, dtype=np.float64), min_floor=float(resolution_min_floor)))
        if temp_vals_all
        else float(resolution_min_floor)
    )
    press_res_eps = (
        float(estimate_measurement_resolution(np.asarray(press_vals_all, dtype=np.float64), min_floor=p_eps_min))
        if press_vals_all
        else float(p_eps_min)
    )

    bin_vals: dict[tuple[int, int], list[float]] = {}
    bin_cids: dict[tuple[int, int], set[int]] = {}
    for _, cid, bt, p_cur, p0_press, dt_val in cand_records:
        denom_p = max(p0_press, press_res_eps)
        r_val = min(1.0, max(0.0, (p0_press - p_cur) / denom_p))
        bp = _pressure_drop_bin_index(r_val, bw, n_press_bins)
        key = (bt, bp)
        bin_vals.setdefault(key, []).append(dt_val)
        bin_cids.setdefault(key, set()).add(cid)

    supported_bins = 0
    for (bt, bp), cset in bin_cids.items():
        n_sup = len(cset)
        sup_cyc[bt, bp] = int(n_sup)
        if n_sup >= int(min_bin_cycles):
            arr = np.asarray(bin_vals[(bt, bp)], dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            med_dt[bt, bp] = med
            mad_dt[bt, bp] = mad
            supported_bins += 1

    applicable = supported_bins > 0
    reason = "ok" if applicable else "insufficient_tp_bin_support"
    return TPLinkBinReferenceV4(
        state_key=fit_input.state_key,
        max_tau_s=max_tau,
        tau_bin_edges=tau_edges,
        press_bin_edges=press_edges,
        min_bin_cycles=int(min_bin_cycles),
        median_dt=med_dt,
        mad_dt=mad_dt,
        support_cycles=sup_cyc,
        temp_resolution_eps=temp_res_eps,
        press_resolution_eps=press_res_eps,
        pre_exhaust_medians=dict(pre_prof.medians),
        pre_exhaust_iqrs=dict(pre_prof.iqrs),
        ref_accept_time=ref_accept_time,
        applicable=applicable,
        reason=reason,
    )


def extract_p4a_tp_link_features_v4(
    eval_input: TransferInputV3,
    ref_table: TPLinkBinReferenceV4 | None = None,
    *,
    max_tau_s: int = 20,
    press_bin_width: float = 0.1,
    min_bin_cycles: int = 10,
    min_consecutive_fresh: int = 3,
    lag_neg_control: bool = False,
    max_fresh_gap_s: float = 5.0,
    scale_floor: float | None = None,
    mad_scale_factor: float = 1.4826,
    require_fresh_temp_and_press: bool = True,
    enforce_before_unload: bool = True,
) -> TPLinkFeatureBundleV4:
    """Extract causal 0-20s TP-link 3-point persistent features and running max.

    Processes arrived valid TP observations strictly in causal ``(arrival_time_s,
    obs_time_s)`` order so late/out-of-order packets or truncated future data
    cannot alter already emitted prefix scores.
    """
    max_tau = int(max_tau_s)
    bw = float(press_bin_width)
    min_consec = max(1, int(min_consecutive_fresh))
    n = eval_input.n_cycles
    cyc = eval_input.cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64).copy()

    curves = eval_input.curves
    all_offsets = curves.p4a_offsets_s.astype(np.int64)
    sel_cols = np.flatnonzero((all_offsets >= 0) & (all_offsets <= max_tau))
    offsets_s = all_offsets[sel_cols].copy()
    t_len = int(offsets_s.size)

    delta_t_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    r_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    z_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    p3_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    rmax_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    valid_fresh_tp_mask = np.zeros((n, t_len), dtype=bool)
    sup_mat = np.zeros((n, t_len), dtype=np.int64)
    ev_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    scorable_mask = np.zeros((n, t_len), dtype=bool)
    reasons = np.full((n, t_len), "uninitialized", dtype=object)

    if n == 0 or t_len == 0:
        return TPLinkFeatureBundleV4(
            state_key=eval_input.state_key,
            cycle_idx=cids,
            offsets_s=offsets_s,
            delta_t_matrix=delta_t_mat,
            press_drop_ratio_matrix=r_mat,
            z_point_matrix=z_mat,
            persistent_3pt_matrix=p3_mat,
            running_max_matrix=rmax_mat,
            valid_fresh_tp_mask=valid_fresh_tp_mask,
            bin_support_n_matrix=sup_mat,
            evidence_time_matrix=ev_mat,
            scorable_mask=scorable_mask,
            reasons=reasons,
        )

    if ref_table is None or not ref_table.applicable:
        msg = "missing_tp_reference" if ref_table is None else (ref_table.reason or "tp_reference_not_applicable")
        reasons.fill(msg)
        return TPLinkFeatureBundleV4(
            state_key=eval_input.state_key,
            cycle_idx=cids,
            offsets_s=offsets_s,
            delta_t_matrix=delta_t_mat,
            press_drop_ratio_matrix=r_mat,
            z_point_matrix=z_mat,
            persistent_3pt_matrix=p3_mat,
            running_max_matrix=rmax_mat,
            valid_fresh_tp_mask=valid_fresh_tp_mask,
            bin_support_n_matrix=sup_mat,
            evidence_time_matrix=ev_mat,
            scorable_mask=scorable_mask,
            reasons=reasons,
        )

    eff_bw = float(
        ref_table.press_bin_edges[1] - ref_table.press_bin_edges[0]
        if ref_table.press_bin_edges.size >= 2
        else bw
    )
    n_tau_bins, n_press_bins = ref_table.median_dt.shape
    eff_min_cycles = max(int(min_bin_cycles), int(ref_table.min_bin_cycles))
    eps_t = max(float(ref_table.temp_resolution_eps), float(scale_floor) if scale_floor is not None else 0.0, 1e-6)
    eps_p = max(float(ref_table.press_resolution_eps), 1e-6)

    obs_grid, _ = _build_p4a_obs_grid(eval_input, sel_cols, offsets_s)
    anch_valid = cyc["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = cyc["anchor_sec"].to_numpy(dtype=np.float64)
    anom = (
        cyc["collection_anomaly_flag"].to_numpy(dtype=bool)
        if "collection_anomaly_flag" in cyc.columns
        else np.zeros(n, dtype=bool)
    )
    steady_ok = (
        cyc["pre_exhaust_steady_ok"].to_numpy(dtype=bool)
        if "pre_exhaust_steady_ok" in cyc.columns
        else np.ones(n, dtype=bool)
    )
    t_pre = _extract_pre_temp_vector(cyc)
    p_pre = _extract_pre_pressure_vector(cyc)
    temp_rise_mat = np.asarray(curves.temp_rise[:, sel_cols], dtype=np.float64)

    for i in range(n):
        if not bool(anch_valid[i]) or not math.isfinite(float(anch_sec[i])):
            reasons[i, :] = "invalid_anchor"
            continue
        if bool(anom[i]):
            reasons[i, :] = "collection_anomaly_flag"
            continue
        if not bool(steady_ok[i]):
            reasons[i, :] = "pre_exhaust_unsteady"
            continue
        if not math.isfinite(float(t_pre[i])):
            reasons[i, :] = "missing_pre_temp_t0"
            continue
        if not math.isfinite(float(p_pre[i])) or float(p_pre[i]) <= eps_p:
            reasons[i, :] = "missing_pre_pressure"
            continue

        t0_temp = float(t_pre[i])
        p0_press = float(p_pre[i])
        # tuples: (arr_t, obs_t, j, bt, bp, dt_val)
        arrived_candidates: list[tuple[float, float, int, int, int, float]] = []

        for j in range(t_len):
            if not bool(obs_grid.present[i, j]):
                reasons[i, j] = "missing_or_unarrived_p4a_point"
                continue
            t_cur = float(obs_grid.temp_c[i, j])
            p_cur = float(obs_grid.pressure_bar[i, j])
            dt_val = float(temp_rise_mat[i, j])
            if not math.isfinite(dt_val) and math.isfinite(t_cur):
                dt_val = t_cur - t0_temp
            if math.isfinite(dt_val):
                delta_t_mat[i, j] = dt_val
            if math.isfinite(p_cur):
                r_val = min(1.0, max(0.0, (p0_press - p_cur) / max(p0_press, eps_p)))
                r_mat[i, j] = r_val
            else:
                r_val = float("nan")

            if enforce_before_unload and not bool(obs_grid.before_unload[i, j]):
                reasons[i, j] = "after_unload_cutoff"
                continue
            if not (math.isfinite(dt_val) and math.isfinite(r_val)):
                reasons[i, j] = "missing_temp_or_pressure"
                continue
            if require_fresh_temp_and_press and not (
                bool(obs_grid.temp_fresh[i, j]) and bool(obs_grid.pressure_fresh[i, j])
            ):
                reasons[i, j] = "held_or_non_fresh_tp"
                continue

            bt = int(offsets_s[j])
            bp = _pressure_drop_bin_index(r_val, eff_bw, n_press_bins)
            obs_t = float(obs_grid.obs_time[i, j])
            arr_t = float(obs_grid.arrival_time[i, j])
            arrived_candidates.append((arr_t, obs_t, j, bt, bp, dt_val))

        if not arrived_candidates:
            continue

        arrived_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        max_obs_seen = -np.inf
        streak: deque[tuple[float, float, float]] = deque(maxlen=min_consec)
        running_max = -np.inf
        has_running_max = False
        prev_valid: tuple[float, float, int, int, float] | None = None

        for arr_t, obs_t, j, bt, bp, dt_val in arrived_candidates:
            if obs_t <= max_obs_seen + 1e-9:
                reasons[i, j] = "stale_out_of_order_sample"
                continue
            max_obs_seen = obs_t

            if not (0 <= bt < n_tau_bins and 0 <= bp < n_press_bins):
                reasons[i, j] = "tau_or_press_bin_out_of_range"
                streak.clear()
                continue

            if not lag_neg_control:
                sup_n = int(ref_table.support_cycles[bt, bp])
                sup_mat[i, j] = sup_n
                med = float(ref_table.median_dt[bt, bp])
                mad = float(ref_table.mad_dt[bt, bp])
                if sup_n < eff_min_cycles or not (math.isfinite(med) and math.isfinite(mad)):
                    reasons[i, j] = "sparse_tp_bin_support"
                    streak.clear()
                    continue
                eval_dt = dt_val
                ev_t = max(arr_t, obs_t)
            else:
                if prev_valid is None:
                    reasons[i, j] = "lag_neg_ctrl_initial_point"
                    prev_valid = (arr_t, obs_t, bt, bp, dt_val)
                    streak.clear()
                    continue
                prev_arr, prev_obs, prev_bt, prev_bp, prev_dt = prev_valid
                prev_valid = (arr_t, obs_t, bt, bp, dt_val)
                if (obs_t - prev_obs) > float(max_fresh_gap_s) + 1e-9:
                    reasons[i, j] = "fresh_gap_exceeded_lag_neg_ctrl"
                    streak.clear()
                    continue
                # Use previously arrived visible pressure-drop bin and 1-sample lagged delta_t.
                use_bt = bt
                sup_n = int(ref_table.support_cycles[use_bt, prev_bp])
                med = float(ref_table.median_dt[use_bt, prev_bp])
                mad = float(ref_table.mad_dt[use_bt, prev_bp])
                if sup_n < eff_min_cycles or not (math.isfinite(med) and math.isfinite(mad)):
                    use_bt = prev_bt
                    sup_n = int(ref_table.support_cycles[use_bt, prev_bp])
                    med = float(ref_table.median_dt[use_bt, prev_bp])
                    mad = float(ref_table.mad_dt[use_bt, prev_bp])
                sup_mat[i, j] = sup_n
                if sup_n < eff_min_cycles or not (math.isfinite(med) and math.isfinite(mad)):
                    reasons[i, j] = "sparse_tp_bin_support"
                    streak.clear()
                    continue
                eval_dt = prev_dt
                ev_t = max(arr_t, obs_t, prev_arr)

            denom = max(float(mad_scale_factor) * mad, eps_t)
            z_pt = max(0.0, eval_dt - med) / denom
            z_mat[i, j] = z_pt
            valid_fresh_tp_mask[i, j] = True

            if streak and (obs_t - streak[-1][0]) > float(max_fresh_gap_s) + 1e-9:
                streak.clear()
            streak.append((obs_t, ev_t, z_pt))

            if len(streak) < min_consec:
                reasons[i, j] = "lt3_fresh_tp_points"
                continue

            p3_val = min(item[2] for item in streak)
            p3_ev = max(ev_t, max(item[1] for item in streak))
            p3_mat[i, j] = p3_val
            if not has_running_max:
                running_max = p3_val
                has_running_max = True
            else:
                running_max = max(running_max, p3_val)
            rmax_mat[i, j] = running_max
            ev_mat[i, j] = p3_ev
            scorable_mask[i, j] = True
            reasons[i, j] = "ok"

    return TPLinkFeatureBundleV4(
        state_key=eval_input.state_key,
        cycle_idx=cids,
        offsets_s=offsets_s,
        delta_t_matrix=delta_t_mat,
        press_drop_ratio_matrix=r_mat,
        z_point_matrix=z_mat,
        persistent_3pt_matrix=p3_mat,
        running_max_matrix=rmax_mat,
        valid_fresh_tp_mask=valid_fresh_tp_mask,
        bin_support_n_matrix=sup_mat,
        evidence_time_matrix=ev_mat,
        scorable_mask=scorable_mask,
        reasons=reasons,
    )
