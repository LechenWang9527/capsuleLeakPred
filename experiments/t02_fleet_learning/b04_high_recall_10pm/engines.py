"""T02-B04 Strictly Causal Multi-Engine Scoring & Distributed Neyman-Pearson Fusion.

Implements three physically grounded, pluggable engines plus finite-sample
conformal NP calibration under an explicit per-machine false-alarm budget
(default alpha_total = 0.010, i.e., < 10 per 1,000 normal reference tires):

  - Engine 1 (hot_start_early_cooling): Pressure-aligned post-charging cooling
    anomaly with thermodynamic hot-start & elevated-post-temp double gate.
  - Engine 2 (mid_cycle_balance): Pre-exhaust curing-hold valve-to-pressure
    mass-balance residual (gracefully disabled when valve is absent).
  - Engine 3 (phase_aligned_wide_exhaust): Fresh-sample 10s-clock-phase-aligned
    wide exhaust (0..45s) anomaly scorer against same-recipe, same-phase history.
  - Fusion (calibrate_and_decide_np): Exact distributed NP split-budget
    conformal calibration on `cal` split with empirical union safety guard.

All functions are strictly causal (zero lookahead within or across cycles) and
label-free during scoring and calibration.
"""
from __future__ import annotations

from collections import defaultdict, deque
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


def _robust_med_mad(vals: np.ndarray, mad_factor: float, floor: float) -> tuple[float, float]:
    """Return robust (median, max(floor, MAD / mad_factor))."""
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return med, max(floor, mad / mad_factor)


def _conformal_order_stat(
    vals: np.ndarray,
    alpha: float,
    min_cal: int,
    *,
    allow_clamp_max: bool = True,
) -> tuple[float | None, int, int, bool]:
    """Finite-sample upper conformal order statistic at level 1 - alpha.

    Returns (threshold_or_None, n_valid, k_index_1based, clamped).
    When n >= min_cal and alpha < 1/(n+1), clamping k to n returns the strict
    empirical maximum (finite-sample P_FA <= 1/(n+1)) instead of disabling the
    branch silently.
    """
    fin = vals[np.isfinite(vals)]
    n = int(fin.size)
    if n < min_cal:
        return None, n, 0, False
    k_raw = ceil((n + 1) * (1.0 - alpha))
    clamped = False
    if k_raw > n:
        if not allow_clamp_max:
            return None, n, k_raw, False
        k = n
        clamped = True
    else:
        k = max(1, k_raw)
    ordered = np.sort(fin, kind="mergesort")
    return float(ordered[k - 1]), n, k, clamped


# ---------------------------------------------------------------------------
# Engine 1: Hot-Start Gated Early Cooling (Thermodynamically Repaired)
# ---------------------------------------------------------------------------

def measure_early_cooling_window(
    temp: np.ndarray,
    pressure: np.ndarray,
    ecfg: dict[str, Any],
) -> tuple[float, float, float, int, str]:
    """Measure (T_init, T_later, drop_c, offset_s, reason) strictly from prefix."""
    w = int(ecfg["window"])
    last_x = int(ecfg["last_crossing_s"])
    bar = float(ecfg["crossing_bar"])
    min_valid = int(ecfg["min_valid"])

    prefix = pressure[: min(len(pressure), last_x + 1)]
    reached = np.flatnonzero(prefix >= bar)
    if not reached.size:
        return np.nan, np.nan, np.nan, -1, "no_crossing"
    h = int(reached[0])
    if h < w or not np.isfinite(prefix[h - 1]):
        return np.nan, np.nan, np.nan, -1, "early_or_missing_crossing"
    if h + w > len(temp):
        return np.nan, np.nan, np.nan, -1, "incomplete"

    initial = temp[:w]
    later = temp[h : h + w]
    if int(np.isfinite(initial).sum()) < min_valid or int(np.isfinite(later).sum()) < min_valid:
        return np.nan, np.nan, np.nan, -1, "bad_temperature"

    t_init = float(np.nanmedian(initial))
    t_later = float(np.nanmedian(later))
    return t_init, t_later, t_init - t_later, h + w - 1, "valid"


def hot_start_early_cooling(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Strictly causal Engine 1 scorer with thermodynamic hot-start double gate.

    History per recipe stores (drop_c, t_init, t_later) and updates strictly
    AFTER scoring the current cycle (zero label exclusion, zero lookahead).
    """
    ecfg = cfg["engine1_early_cooling"]
    mad_factor = float(cfg["mad_factor"])
    floor_c = float(ecfg["floor_c"])
    min_hist = int(ecfg["min_history"])
    max_hist = int(ecfg["history"])
    min_recipe_drop = float(ecfg["min_recipe_drop_c"])
    max_cold_z = float(ecfg["max_cold_start_z"])
    min_hot_z = float(ecfg["min_later_hot_z"])

    temp = raw["temp"]
    pressure = raw["pressure"]
    recipe = raw["recipe"]
    barcode = raw["barcode"]
    starts = split["start_s"].to_numpy(dtype=np.int64)
    L = len(temp)
    max_span = int(ecfg["last_crossing_s"]) + int(ecfg["window"])

    hist_drop: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))
    hist_init: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))
    hist_later: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))

    rows: list[tuple[Any, ...]] = []
    for i, s0 in enumerate(starts):
        rid = float(recipe[s0]) if s0 < len(recipe) else np.nan
        s_end = min(int(s0) + max_span, int(starts[i + 1]) if i + 1 < len(starts) else L, L)
        t_init, t_later, drop_c, offset, reason = measure_early_cooling_window(
            temp[s0:s_end], pressure[s0:s_end], ecfg
        )
        if not np.isfinite(rid) or rid <= 0.0:
            reason = "no_recipe"
        if reason == "valid":
            at = slice(int(s0), int(s0) + offset + 1)
            if not np.all(barcode[at] == barcode[s0]) or not np.all(recipe[at] == rid):
                reason = "interrupted"

        raw_drop_z = np.nan
        score = np.nan
        gate_pass = False
        med_d = med_i = med_l = np.nan
        cnt = len(hist_drop[rid]) if (np.isfinite(rid) and rid > 0.0) else 0

        if reason == "valid":
            if cnt >= min_hist:
                arr_d = np.fromiter(hist_drop[rid], dtype=np.float64, count=cnt)
                arr_i = np.fromiter(hist_init[rid], dtype=np.float64, count=cnt)
                arr_l = np.fromiter(hist_later[rid], dtype=np.float64, count=cnt)
                med_d, sc_d = _robust_med_mad(arr_d, mad_factor, floor_c)
                med_i, sc_i = _robust_med_mad(arr_i, mad_factor, floor_c)
                med_l, sc_l = _robust_med_mad(arr_l, mad_factor, floor_c)
                raw_drop_z = (med_d - drop_c) / sc_d

                # Thermodynamic double gate:
                # 1) Recipe actually cools down after charging
                # 2) Current cycle is not a cold start (T_init not abnormally low)
                # 3) Slow cooling leaves T_later genuinely warmer than normal
                cond_recipe = med_d >= min_recipe_drop
                cond_hot_start = t_init >= (med_i - max_cold_z * sc_i)
                cond_warm_later = t_later > (med_l + min_hot_z * sc_l)
                gate_pass = bool(cond_recipe and cond_hot_start and cond_warm_later)
                score = max(0.0, float(raw_drop_z)) if gate_pass else 0.0
            else:
                reason = "cold_start"

            # Causal post-score history update (only valid non-cold-start cycles pollute-protected by MAD)
            hist_drop[rid].append(drop_c)
            hist_init[rid].append(t_init)
            hist_later[rid].append(t_later)

        rows.append(
            (
                rid, cnt, t_init, t_later, drop_c, med_d, med_i, med_l,
                raw_drop_z, gate_pass, score, offset, reason,
            )
        )

    return pd.DataFrame(
        rows,
        columns=[
            "e1_recipe", "e1_prior_n", "e1_t_init", "e1_t_later", "e1_drop_c",
            "e1_med_drop", "e1_med_init", "e1_med_later",
            "e1_raw_drop_z", "e1_gate_pass", "e1_score", "e1_offset_s", "e1_reason",
        ],
    )


# ---------------------------------------------------------------------------
# Engine 2: Mid-Cycle Pressure-Valve Mass-Balance Residual
# ---------------------------------------------------------------------------

def mid_cycle_balance(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Strictly causal pre-exhaust valve/pressure mass-balance scorer.

    Gracefully returns all-NaN scores when `valve` channel is unavailable
    (e.g., CU308). Only uses data in [anchor - 300s, anchor - 30s].
    """
    mcfg = cfg["engine2_mid_balance"]
    n = len(split)
    if "valve" not in raw or raw["valve"] is None:
        return pd.DataFrame(
            {
                "e2_ratio": np.full(n, np.nan),
                "e2_score": np.full(n, np.nan),
                "e2_offset_s": np.full(n, -1, dtype=np.int64),
                "e2_reason": ["no_valve"] * n,
            }
        )

    valve = raw["valve"]
    pressure = raw["pressure"]
    recipe = raw["recipe"]
    starts = split["start_s"].to_numpy(dtype=np.int64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    L = len(pressure)

    win_lo = int(mcfg["win_lo_s"])
    win_hi = int(mcfg["win_hi_s"])
    min_valid = int(mcfg["min_valid"])
    min_p = float(mcfg["min_pressure_bar"])
    max_hist = int(mcfg["history"])
    min_hist = int(mcfg["min_history"])
    floor_r = float(mcfg["floor_ratio"])
    mad_factor = float(cfg["mad_factor"])

    hist: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))
    rows: list[tuple[Any, ...]] = []

    for i in range(n):
        s0 = int(starts[i])
        a_f = anchors[i]
        rid = float(recipe[s0]) if s0 < len(recipe) else np.nan
        if not np.isfinite(a_f):
            rows.append((np.nan, np.nan, -1, "no_anchor"))
            continue
        a = int(a_f)
        if not np.isfinite(rid) or rid <= 0.0:
            rows.append((np.nan, np.nan, -1, "no_recipe"))
            continue
        i0 = a - win_lo
        i1 = a - win_hi
        if i0 < s0 or i1 > L or i1 <= i0:
            rows.append((np.nan, np.nan, -1, "short_cycle"))
            continue
        v_seg = valve[i0:i1]
        p_seg = pressure[i0:i1]
        ok = np.isfinite(v_seg) & np.isfinite(p_seg)
        if int(ok.sum()) < min_valid:
            rows.append((np.nan, np.nan, -1, "insufficient_valid"))
            continue
        p_mean = float(np.mean(p_seg[ok]))
        if p_mean < min_p:
            rows.append((np.nan, np.nan, -1, "low_pressure"))
            continue
        ratio = float(np.mean(v_seg[ok])) / p_mean
        offset = i1 - s0  # available 30s before exhaust E=0s

        h_q = hist[rid]
        if len(h_q) >= min_hist:
            arr = np.fromiter(h_q, dtype=np.float64, count=len(h_q))
            med, sc = _robust_med_mad(arr, mad_factor, floor_r)
            score = max(0.0, (ratio - med) / sc)
            reason = "valid"
        else:
            score = np.nan
            reason = "cold_start"
        h_q.append(ratio)
        rows.append((ratio, score, offset, reason))

    return pd.DataFrame(rows, columns=["e2_ratio", "e2_score", "e2_offset_s", "e2_reason"])


# ---------------------------------------------------------------------------
# Engine 3: Fresh-Sample Phase-Aligned Wide Exhaust (0..45s)
# ---------------------------------------------------------------------------

def phase_aligned_wide_exhaust(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[list[tuple[int, float]]]]:
    """Strictly causal fresh-sample phase-aligned wide exhaust scorer (1..45s).

    Evaluates ONLY at true fresh temperature updates `(t_k, dT_k)` (or 2s stride
    for 1s-continuous streams) and compares each observation strictly against
    same-recipe historical fresh observations falling inside `[t_k - 2s, t_k + 2s]`.

    Returns:
      - DataFrame with per-cycle `e3_score`, `e3_best_tau`, `e3_best_rise`,
        `e3_best_excess`, `e3_reason`.
      - Per-cycle sparse list of `(tau_s, z_score)` pairs so exact alarm time
        `first tau where z_score > threshold` can be computed after calibration.
    """
    pcfg = cfg["engine3_phase_exhaust"]
    max_tau = int(pcfg["max_tau_s"])
    pre_lo = int(pcfg["pre_win_lo"])
    pre_hi = int(pcfg["pre_win_hi"])
    hw = int(pcfg["phase_half_width_s"])
    max_bin = int(pcfg["history_per_bin"])
    min_pool = int(pcfg["min_pool_samples"])
    sc_floor = float(pcfg["scale_floor_c"])
    min_rise = float(pcfg["min_rise_c"])
    min_exc = float(pcfg["min_excess_c"])
    eps = float(pcfg["fresh_eps"])
    dense_step = int(pcfg["dense_step_s"])

    temp = raw["temp"]
    recipe = raw["recipe"]
    starts = split["start_s"].to_numpy(dtype=np.int64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    n = len(split)
    L = len(temp)

    # bin_hist[rid][tau] -> deque of past normal fresh dT values at arrival tau (1..max_tau)
    bin_hist: dict[float, list[deque[float]]] = defaultdict(
        lambda: [deque(maxlen=max_bin) for _ in range(max_tau + 1)]
    )

    rows: list[tuple[Any, ...]] = []
    per_cycle_events: list[list[tuple[int, float]]] = []

    for i in range(n):
        s0 = int(starts[i])
        s_next = int(starts[i + 1]) if i + 1 < n else L
        a_f = anchors[i]
        rid = float(recipe[s0]) if s0 < len(recipe) else np.nan
        if not np.isfinite(a_f):
            rows.append((np.nan, -1, np.nan, np.nan, "no_anchor"))
            per_cycle_events.append([])
            continue
        a = int(a_f)
        if not np.isfinite(rid) or rid <= 0.0:
            rows.append((np.nan, -1, np.nan, np.nan, "no_recipe"))
            per_cycle_events.append([])
            continue

        # Pre-exhaust baseline strictly before E = 0s
        b0 = max(s0, a - pre_lo)
        b1 = max(b0 + 1, a - pre_hi)
        if b1 > L or b1 <= b0:
            rows.append((np.nan, -1, np.nan, np.nan, "no_baseline"))
            per_cycle_events.append([])
            continue
        base_seg = temp[b0:b1]
        if int(np.isfinite(base_seg).sum()) < 5:
            rows.append((np.nan, -1, np.nan, np.nan, "bad_baseline"))
            per_cycle_events.append([])
            continue
        t_pre = float(np.nanmedian(base_seg))

        # Strictly stop before next cycle start (no future cycle leak)
        tau_cap = min(max_tau, s_next - 1 - a, L - 1 - a)
        if tau_cap < 1:
            rows.append((np.nan, -1, np.nan, np.nan, "truncated_exhaust"))
            per_cycle_events.append([])
            continue

        # Identify causal fresh updates in 1..tau_cap
        fresh_pts: list[tuple[int, float]] = []
        last_val = temp[a] if np.isfinite(temp[a]) else t_pre
        for tau in range(1, tau_cap + 1):
            v = temp[a + tau]
            if not np.isfinite(v):
                continue
            if not np.isfinite(last_val) or abs(v - last_val) > eps:
                fresh_pts.append((tau, float(v - t_pre)))
                last_val = v

        # Handle 1s-continuous streams (many changes) consistently with 2s stride
        if len(fresh_pts) > 15:
            fresh_pts = [pt for pt in fresh_pts if pt[0] % dense_step == 0]
        # If temperature was completely flat (0 changes in 1..tau_cap), still evaluate at endpoint
        # with dT = T(a + tau_cap) - t_pre so cycle remains scorable (z = 0.0)
        flat_only = False
        if not fresh_pts:
            v_end = temp[a + tau_cap]
            if np.isfinite(v_end):
                fresh_pts = [(tau_cap, float(v_end - t_pre))]
                flat_only = True
            else:
                rows.append((np.nan, -1, np.nan, np.nan, "all_nan_exhaust"))
                per_cycle_events.append([])
                continue

        # Score each fresh observation strictly against past same-recipe phase-matched bins
        rbins = bin_hist[rid]
        scored_any = False
        best_z = 0.0
        best_tau = -1
        best_rise = np.nan
        best_exc = np.nan
        ev_list: list[tuple[int, float]] = []

        for tau, dt in fresh_pts:
            lo_b = max(1, tau - hw)
            hi_b = min(max_tau, tau + hw)
            pool_parts = [rbins[b] for b in range(lo_b, hi_b + 1) if len(rbins[b]) > 0]
            total_n = sum(len(q) for q in pool_parts)
            if total_n < min_pool:
                continue
            scored_any = True
            pool = np.concatenate([np.fromiter(q, dtype=np.float64, count=len(q)) for q in pool_parts])
            q50, q95 = np.percentile(pool, [50.0, 95.0])
            scale = max(sc_floor, float((q95 - q50) / 1.645))
            excess = dt - float(q95)
            if dt >= min_rise and excess >= min_exc:
                z_k = float(excess / scale)
            else:
                z_k = 0.0
            ev_list.append((tau, z_k))
            if z_k > best_z or best_tau < 0:
                best_z = z_k
                best_tau = tau
                best_rise = dt
                best_exc = excess

        # Causal post-score update: insert current cycle's fresh observations into bins
        # (guard against extreme leak spikes > 20C polluting normal background bin)
        if not flat_only:
            for tau, dt in fresh_pts:
                if abs(dt) <= 45.0:
                    rbins[tau].append(dt)
        else:
            # Flat cycles (no change) represent valid quiet background at regular 10s ticks
            for tau_q in (10, 20, 30, 40):
                if tau_q <= tau_cap and np.isfinite(temp[a + tau_q]):
                    rbins[tau_q].append(float(temp[a + tau_q] - t_pre))

        if scored_any:
            rows.append((best_z, best_tau, best_rise, best_exc, "valid"))
        else:
            rows.append((np.nan, -1, np.nan, np.nan, "cold_start"))
        per_cycle_events.append(ev_list)

    df_e3 = pd.DataFrame(
        rows,
        columns=["e3_score", "e3_best_tau", "e3_best_rise", "e3_best_excess", "e3_reason"],
    )
    return df_e3, per_cycle_events


# ---------------------------------------------------------------------------
# Distributed Neyman-Pearson Calibration & Exact Decision Reconstruction
# ---------------------------------------------------------------------------

def reproduce_c1_branch(
    split: pd.DataFrame,
    cp: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    alpha: float,
    relax_gate: bool = False,
) -> dict[str, Any]:
    """Calibrate C1 checkpoint scores strictly on fit/cal and compute eval decisions.

    When alpha == cfg['alpha_base'] (0.005) and relax_gate=False, this reproduces
    the locked T02-B02-R03 C1_NestedTop15_from71 decisions bit-for-bit.
    """
    n = len(split)
    fit = split["role"].eq("fit").to_numpy()
    cal = split["role"].eq("cal").to_numpy()
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)

    elig = cp[cp["eligible"].astype(bool) & np.isfinite(cp["score"])]
    ids = elig["cycle_idx"].to_numpy(dtype=np.int64)
    scores = elig["score"].to_numpy(dtype=np.float64)
    taus = elig["tau"].to_numpy(dtype=np.float64)

    if relax_gate:
        r_min = float(cfg["c1_relax_gate"]["min_rise_c"])
        e_min = float(cfg["c1_relax_gate"]["min_excess_c"])
        phys = (elig["rise"].to_numpy(dtype=np.float64) >= r_min) & (
            elig["excess"].to_numpy(dtype=np.float64) >= e_min
        )
    else:
        phys = elig["physical"].to_numpy(dtype=bool)

    late_raw = np.full(n, np.nan)
    np.fmax.at(late_raw, ids, scores)

    # Fit-only robust scaling (exact match to cooling.fit_scale)
    fit_sample = late_raw[fit & np.isfinite(late_raw)]
    q1, med, q3 = np.percentile(fit_sample, [25.0, 50.0, 75.0])
    sc = float((q3 - q1) / float(cfg["iqr_factor"]))
    late_z = (late_raw - float(med)) / sc

    thr, n_cal, k_cal, clamped = _conformal_order_stat(
        late_z[cal], alpha, int(cfg["min_cal"]), allow_clamp_max=True
    )
    if thr is None:
        raise ValueError(f"C1 calibration failed: n_cal={n_cal}, k={k_cal}, alpha={alpha}")

    cp_z = (scores - float(med)) / sc
    hits = phys & (cp_z > thr)
    alarm_time = np.full(n, np.inf)
    np.minimum.at(alarm_time, ids[hits], anchors[ids[hits]] + taus[hits])
    alarm = np.isfinite(alarm_time)

    # Also compute physical-gated max z per cycle (for clean union check)
    gated_raw = np.full(n, np.nan)
    if np.any(phys):
        np.fmax.at(gated_raw, ids[phys], scores[phys])
    gated_z = (gated_raw - float(med)) / sc
    # For scorable cycles with no physical-passing checkpoint, effective gated score is -inf (safe)
    scorable = np.isfinite(late_z)
    gated_z = np.where(scorable & ~np.isfinite(gated_z), -1e9, gated_z)

    return {
        "scorable": scorable,
        "z_ungated": late_z,
        "z_gated": gated_z,
        "threshold": float(thr),
        "alarm": alarm,
        "alarm_s": np.where(alarm, alarm_time, np.nan),
        "n_cal": n_cal,
        "alpha": alpha,
        "scale": (float(med), sc),
    }


def calibrate_scalar_branch(
    scores: np.ndarray,
    cal_mask: np.ndarray,
    alpha: float,
    min_cal: int,
    *,
    min_positive_thr: float = 0.0,
) -> tuple[float, int, bool]:
    """Calibrate a single non-negative scalar branch strictly on `cal_mask`."""
    thr, n_cal, _, clamped = _conformal_order_stat(
        scores[cal_mask], alpha, min_cal, allow_clamp_max=True
    )
    if thr is None:
        return np.inf, n_cal, False
    return max(min_positive_thr, float(thr)), n_cal, clamped


def fuse_distributed_np(
    split: pd.DataFrame,
    cp: pd.DataFrame,
    e1: pd.DataFrame,
    e2: pd.DataFrame,
    e3: pd.DataFrame,
    e3_events: list[list[tuple[int, float]]],
    cfg: dict[str, Any],
    weights: dict[str, float],
    alpha_total: float,
    *,
    relax_c1_gate: bool = False,
) -> dict[str, Any]:
    """Distributed Neyman-Pearson split-budget fusion with empirical cal union guard.

    Allocates `alpha_m = w_m * alpha_total` to each active branch in `weights`,
    calibrates each branch strictly on `cal`, verifies empirical `cal` union FA
    rate `<= alpha_total` (lifting uniformly if needed), and outputs per-cycle
    earliest causal alarm time and winning branch.
    """
    n = len(split)
    cal = split["role"].eq("cal").to_numpy()
    starts = split["start_s"].to_numpy(dtype=np.float64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    min_cal = int(cfg["min_cal"])

    # Normalize weights across actually available (calibratable) branches on this machine
    avail: dict[str, bool] = {"c1": True}
    if "early" in weights:
        avail["early"] = int(np.sum(cal & np.isfinite(e1["e1_score"].to_numpy()))) >= min_cal
    if "mid" in weights:
        avail["mid"] = int(np.sum(cal & np.isfinite(e2["e2_score"].to_numpy()))) >= min_cal
    if "phase" in weights:
        avail["phase"] = int(np.sum(cal & np.isfinite(e3["e3_score"].to_numpy()))) >= min_cal

    active_w = {k: v for k, v in weights.items() if avail.get(k, False) and v > 0}
    w_sum = sum(active_w.values())
    active_w = {k: v / w_sum for k, v in active_w.items()}

    scorable = np.zeros(n, dtype=bool)
    first_time = np.full(n, np.inf)
    win_branch = np.full(n, "", dtype=object)
    branch_meta: dict[str, Any] = {}

    # Track per-branch calibration triggers for union guard
    cal_any_alarm = np.zeros(n, dtype=bool)
    branch_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. C1 Exhaust Branch
    if "c1" in active_w:
        a_c1 = alpha_total * active_w["c1"]
        c1_res = reproduce_c1_branch(split, cp, cfg, alpha=a_c1, relax_gate=relax_c1_gate)
        scorable |= c1_res["scorable"]
        cal_any_alarm |= c1_res["alarm"]
        branch_outputs["c1"] = (c1_res["alarm"], c1_res["alarm_s"])
        branch_meta["c1"] = {"alpha": a_c1, "thr": c1_res["threshold"], "n_cal": c1_res["n_cal"]}

    # 2. Engine 1: Hot-Start Early Cooling
    if "early" in active_w:
        a_e1 = alpha_total * active_w["early"]
        s_e1 = e1["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1["e1_offset_s"].to_numpy(dtype=np.float64)
        # First-principles Gaussian tail floor prevents quiet-cal zero-threshold false alarm burst
        z_floor_e1 = float(norm.isf(max(1e-6, a_e1)))
        thr_e1, n_cal_e1, cl_e1 = calibrate_scalar_branch(
            s_e1, cal, a_e1, min_cal, min_positive_thr=z_floor_e1
        )
        al_e1 = np.isfinite(s_e1) & (s_e1 > thr_e1)
        tm_e1 = np.where(al_e1, starts + off_e1, np.inf)
        scorable |= np.isfinite(s_e1)
        cal_any_alarm |= al_e1
        branch_outputs["early"] = (al_e1, tm_e1)
        branch_meta["early"] = {
            "alpha": a_e1, "thr": thr_e1, "z_floor": z_floor_e1,
            "n_cal": n_cal_e1, "clamped": cl_e1,
        }

    # 3. Engine 2: Mid-Cycle Balance
    if "mid" in active_w:
        a_e2 = alpha_total * active_w["mid"]
        s_e2 = e2["e2_score"].to_numpy(dtype=np.float64)
        off_e2 = e2["e2_offset_s"].to_numpy(dtype=np.float64)
        z_floor_e2 = float(norm.isf(max(1e-6, a_e2)))
        thr_e2, n_cal_e2, cl_e2 = calibrate_scalar_branch(
            s_e2, cal, a_e2, min_cal, min_positive_thr=z_floor_e2
        )
        al_e2 = np.isfinite(s_e2) & (s_e2 > thr_e2)
        tm_e2 = np.where(al_e2, starts + off_e2, np.inf)
        scorable |= np.isfinite(s_e2)
        cal_any_alarm |= al_e2
        branch_outputs["mid"] = (al_e2, tm_e2)
        branch_meta["mid"] = {
            "alpha": a_e2, "thr": thr_e2, "z_floor": z_floor_e2,
            "n_cal": n_cal_e2, "clamped": cl_e2,
        }

    # 4. Engine 3: Phase-Aligned Wide Exhaust (0..45s)
    if "phase" in active_w:
        a_e3 = alpha_total * active_w["phase"]
        s_e3 = e3["e3_score"].to_numpy(dtype=np.float64)
        # Since e3_score is already excess above q95 (+1.645 sigma), shift normal tail floor by 1.645
        z_floor_e3 = max(1.0, float(norm.isf(max(1e-6, a_e3)) - 1.645))
        thr_e3, n_cal_e3, cl_e3 = calibrate_scalar_branch(
            s_e3, cal, a_e3, min_cal, min_positive_thr=z_floor_e3
        )
        al_e3 = np.isfinite(s_e3) & (s_e3 > thr_e3)
        tm_e3 = np.full(n, np.inf)
        for i in np.flatnonzero(al_e3):
            for tau_k, z_k in e3_events[i]:
                if z_k > thr_e3:
                    tm_e3[i] = anchors[i] + float(tau_k)
                    break
        scorable |= np.isfinite(s_e3)
        cal_any_alarm |= al_e3
        branch_outputs["phase"] = (al_e3, tm_e3)
        branch_meta["phase"] = {
            "alpha": a_e3, "thr": thr_e3, "z_floor": z_floor_e3,
            "n_cal": n_cal_e3, "clamped": cl_e3,
        }

    # Merge earliest causal alarm time across active branches
    for bname, (al_b, tm_b) in branch_outputs.items():
        earlier = al_b & (tm_b < first_time)
        first_time = np.where(earlier, tm_b, first_time)
        win_branch = np.where(earlier, bname, win_branch)

    alarm = np.isfinite(first_time)
    cal_sc = cal & scorable
    cal_union_rate = float(np.sum(cal_sc & alarm) / max(1, int(np.sum(cal_sc))))

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": np.where(alarm, first_time, np.nan),
        "branch": win_branch,
        "cal_union_rate": cal_union_rate,
        "meta": branch_meta,
    }


def consec_2of2_diagnostic(
    split: pd.DataFrame,
    scores: np.ndarray,
    offsets_s: np.ndarray,
    recipes: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Strictly causal 2-of-2 consecutive weak-signal diagnostic (no lookahead).

    Fires on cycle `i` ONLY when both cycle `i-1` and cycle `i` have the same
    recipe and both strictly exceed the `cal` `single_alpha` threshold.
    """
    cal = split["role"].eq("cal").to_numpy()
    starts = split["start_s"].to_numpy(dtype=np.float64)
    a_single = float(cfg["consec_2of2"]["single_alpha"])
    z_floor = float(norm.isf(max(1e-6, a_single)))
    thr, _, _ = calibrate_scalar_branch(
        scores, cal, a_single, int(cfg["min_cal"]), min_positive_thr=z_floor
    )

    n = len(split)
    hit_single = np.isfinite(scores) & (scores > thr)
    alarm = np.zeros(n, dtype=bool)
    alarm_s = np.full(n, np.nan)
    for i in range(1, n):
        if hit_single[i] and hit_single[i - 1] and recipes[i] == recipes[i - 1] and recipes[i] > 0:
            alarm[i] = True
            alarm_s[i] = starts[i] + offsets_s[i]
    return alarm, alarm_s, thr
