"""T02-B07-R01 Minimal Full-Cycle Guards & Stoppage-Aware Early Cooling (v1.2).

Strictly isolated under experiments/t02_fleet_learning/b07_full_cycle_fpam/
(zero modifications to frozen mainline b04_high_recall_10pm/ or b06_universal_calibration/).

Implements 3 strictly causal, orthogonal, zero-future-leakage modules atop frozen C1-U2c:
  - Module A: Stoppage-margin-guarded Engine 1 v2 (reduces post-stoppage E1 FAs
              without muting strong real leaks after stoppages).
  - Module B: Phase II mid/late-curing smooth heavy-tail climb guard
              ([L1+60s .. L2-10s], 15s causal trailing median, per-machine/recipe
              heavy-tail calibration; immune to 3-4C normal slow-climb presses).
  - Module C: Phase IV fixed-horizon post-exhaust open-peak settlement guard
              ([L2+30s .. min(L2+H, next_start)], 5s causal trailing median;
              NEVER uses L3 or drops prolonged open-mold stoppages).
  - Unified stuck-at sensor health check (zero-variance fault masking).
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_U_DIR = T02_DIR / "b06_universal_calibration"
for p in (str(T02_DIR), str(B04_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engines_r02 import CausalRollingConformal

# Fixed v1.2 preset physical parameters (frozen BEFORE R01 execution; no grid search)
DEFAULT_B07_CFG: dict[str, Any] = {
    # Module A: early_v2 stoppage heavy-tail margin
    "stop_gap_min_s": 900.0,     # 15 min effective stoppage threshold (engineering constant)
    "stop_k_cycles": 10,         # post-stoppage transient horizon (cycles)
    "stop_thr_mult": 1.6,        # threshold multiplier during k <= K_stop (never mutes strong leaks!)
    # Module B: Phase II mid/late-curing heavy-tail climb guard
    "p2_l1_bar": 16.0,           # consistent with config_r02.json crossing_bar
    "p2_start_after_l1_s": 60,   # strictly after Phase I (L1 + 40s), zero overlap
    "p2_end_before_l2_s": 10,
    "p2_smooth_win_s": 15,       # causal trailing median filter (engineering constant)
    "p2_min_valid_frac": 0.80,
    "p2_z_thr": 8.0,
    "p2_floor_c": 2.0,
    "p2_ref_hi_mult": 1.5,
    # Module C: Phase IV fixed-horizon post-exhaust open-peak guard (settlement channel)
    "p4_start_after_l2_s": 30,
    "p4_horizon_s": 90,          # fixed causal horizon H (90s primary, 120s sensitivity)
    "p4_smooth_win_s": 5,        # causal trailing median filter (engineering constant)
    "p4_min_valid_frac": 0.70,
    "p4_z_thr": 6.5,
    "p4_q99_margin_c": 2.5,
    # Shared calibration constants (reused from frozen B04/B06)
    "roll_window": 200,
    "min_recipe_hist": 50,
    "min_machine_hist": 50,
    "mad_floor_c": 0.25,
}


def _causal_trailing_median(arr: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal trailing median filter of window `win` (never reads future)."""
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, int(win))
    min_p = max(1, w // 2)
    return (
        pd.Series(arr, dtype="float64")
        .rolling(window=w, min_periods=min_p)
        .median()
        .to_numpy(dtype=np.float64)
    )


def detect_cycle_stuck_at(temp_seg: np.ndarray, min_valid_pts: int = 300) -> bool:
    """Return True if temperature is flatline stuck-at (zero variance across >= min_valid_pts)."""
    fin = temp_seg[np.isfinite(temp_seg)]
    if len(fin) < min_valid_pts:
        return False
    return bool((float(np.max(fin)) - float(np.min(fin))) == 0.0)


def compute_causal_stoppage_counter(
    starts: np.ndarray,
    anchors: np.ndarray,
    stop_gap_min_s: float = 900.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal inter-cycle gap_s and post-stoppage cycle counter k_stop.

    For cycle i, uses ONLY cycle i's start_s and cycle i-1's already-elapsed
    anchor_s (or start_s + 700s fallback if anchor_s missing). Zero future lookahead.
    """
    n = len(starts)
    gaps = np.zeros(n, dtype=np.float64)
    k_stop = np.full(n, 999, dtype=np.int64)
    ks = 999
    for i in range(1, n):
        prev_end = (
            float(anchors[i - 1]) + 120.0
            if np.isfinite(anchors[i - 1])
            else float(starts[i - 1]) + 820.0
        )
        g = max(0.0, float(starts[i]) - prev_end)
        gaps[i] = g
        ks = 1 if g >= float(stop_gap_min_s) else min(999, ks + 1)
        k_stop[i] = ks
    return gaps, k_stop


def decide_e1_with_stoppage_margin(
    split: pd.DataFrame,
    scores: np.ndarray,
    offsets_s: np.ndarray,
    recipes: np.ndarray,
    cfg_r02: dict[str, Any],
    *,
    alpha: float = 0.004,
    stop_gap_min_s: float = 900.0,
    stop_k_cycles: int = 10,
    stop_thr_mult: float = 1.6,
) -> dict[str, Any]:
    """Module A: Exact causal rolling conformal E1v2 with post-stoppage heavy-tail margin.

    Identical bit-for-bit to `decide_rolling_conformal_branch` when `stop_k_cycles == 0`
    or `stop_thr_mult == 1.0`. During `1 <= k_stop <= stop_k_cycles`, multiplies
    the online threshold by `stop_thr_mult` (never mutes strong real leaks).
    """
    ecfg = cfg_r02["engine1_v2"]
    min_cal = int(cfg_r02["min_cal"])
    roll_w = int(ecfg["roll_window"])
    min_rec_roll = int(ecfg["min_recipe_roll"])
    z_floor = max(float(ecfg["z_heavy_tail_floor"]), float(norm.isf(max(1e-6, alpha))))

    kw = {
        "maxlen": roll_w,
        "outlier_ratio_vs_second": float(ecfg["outlier_ratio_vs_second"]),
        "outlier_ratio_vs_q95": float(ecfg["outlier_ratio_vs_q95"]),
        "outlier_abs_min": float(ecfg["outlier_abs_min"]),
        "outlier_fallback_q95_mult": float(ecfg["outlier_fallback_q95_mult"]),
    }
    mq = CausalRollingConformal(**kw)
    rq: dict[float, CausalRollingConformal] = defaultdict(lambda: CausalRollingConformal(**kw))

    roles = split["role"].astype(str).to_numpy()
    starts = split["start_s"].to_numpy(dtype=np.float64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    n = len(split)

    gaps, k_stop = compute_causal_stoppage_counter(starts, anchors, stop_gap_min_s=stop_gap_min_s)

    cal_ids = np.flatnonzero(roles == "cal")
    for c in cal_ids:
        v = float(scores[c])
        if np.isfinite(v):
            mq.append(v)
            rid = float(recipes[c])
            if np.isfinite(rid) and rid > 0.0:
                rq[rid].append(v)

    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    alarm_s = np.full(n, np.nan)
    thr_arr = np.full(n, np.nan)

    if len(mq) < min_cal:
        return {
            "scorable": scorable,
            "alarm": alarm,
            "alarm_s": alarm_s,
            "threshold": thr_arr,
            "k_stop": k_stop,
            "gap_s": gaps,
            "n_cal": len(mq),
            "active": False,
        }

    eval_ids = np.flatnonzero(roles == "eval")
    for c in eval_ids:
        v = float(scores[c])
        if not np.isfinite(v):
            continue
        scorable[c] = True
        rid = float(recipes[c])
        use_q = rq[rid] if (np.isfinite(rid) and rid > 0.0 and len(rq[rid]) >= min_rec_roll) else mq
        base_thr = use_q.threshold(alpha, z_floor)
        mult = float(stop_thr_mult) if (stop_k_cycles > 0 and 1 <= int(k_stop[c]) <= int(stop_k_cycles)) else 1.0
        eff_thr = base_thr * mult
        thr_arr[c] = eff_thr
        hit = bool(v > eff_thr)
        alarm[c] = hit
        if hit:
            alarm_s[c] = starts[c] + float(offsets_s[c])
        else:
            # Anti-pollution: do NOT admit elevated post-stoppage scores above base_thr into clean steady queue
            if v <= base_thr:
                mq.append(v)
                if np.isfinite(rid) and rid > 0.0:
                    rq[rid].append(v)

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": alarm_s,
        "threshold": thr_arr,
        "k_stop": k_stop,
        "gap_s": gaps,
        "n_cal": len(cal_ids),
        "active": True,
    }


def _robust_ref_stats(q: deque[float], mad_floor: float) -> tuple[float, float, float]:
    """Compute (median, robust_sigma, q99) from causal history queue."""
    arr = np.fromiter(q, dtype=np.float64, count=len(q))
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    sc = max(1.4826 * mad, float(mad_floor))
    q99 = float(np.quantile(arr, 0.99, method="linear"))
    return med, sc, q99


def run_phase2_mid_cure_guard(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    recipes: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    hot_state_gate: bool = False,
) -> dict[str, Any]:
    """Module B: Strictly causal Phase II ([L1+60s .. L2-10s]) heavy-tail climb guard.

    Monitors 15s causal trailing-median temperature climb above the running minimum
    within the curing plateau. Fires online at the FIRST second t where:
      (climb(t) - med_II) / sc_II > p2_z_thr
      AND climb(t) > max(p2_floor_c, p2_ref_hi_mult * q99_II)
    When `hot_state_gate=True` (R01-R2 zero-new-hyperparameter thermodynamic guard),
    also requires the real-time smoothed temperature at the firing second t to exceed
    the causal historical normal curing ceiling:
      T_sm(t) > max(hi_q99_II, plat_med_II + p2_floor_c)
    This blocks cold-mold startup warmups and mid-cure cold-dip rebounds while STILL
    firing online on a cold-start first-tire mid-cure blowout that surpasses normal
    hot operating temperatures.
    Alarming cycles are permanently quarantined from the rolling reference queue.
    """
    c = {**DEFAULT_B07_CFG, **(cfg or {})}
    temp = np.asarray(raw["temp"], dtype=np.float64)
    pres = np.asarray(raw["pressure"], dtype=np.float64)
    n_sec = len(temp)

    starts = split["start_s"].to_numpy(dtype=np.int64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    roles = split["role"].astype(str).to_numpy()
    rec_arr = np.asarray(recipes, dtype=object)
    n = len(starts)

    l1_bar = float(c["p2_l1_bar"])
    off_after_l1 = int(c["p2_start_after_l1_s"])
    off_before_l2 = int(c["p2_end_before_l2_s"])
    sm_win = int(c["p2_smooth_win_s"])
    min_vf = float(c["p2_min_valid_frac"])
    z_thr = float(c["p2_z_thr"])
    floor_c = float(c["p2_floor_c"])
    ref_mult = float(c["p2_ref_hi_mult"])
    roll_w = int(c["roll_window"])
    min_rh = int(c["min_recipe_hist"])
    min_mh = int(c["min_machine_hist"])
    mad_floor = float(c["mad_floor_c"])

    mq: deque[float] = deque(maxlen=roll_w)
    rq: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=roll_w))
    mq_med: deque[float] = deque(maxlen=roll_w)
    rq_med: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=roll_w))
    mq_hi: deque[float] = deque(maxlen=roll_w)
    rq_hi: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=roll_w))

    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    alarm_s = np.full(n, np.nan, dtype=np.float64)
    max_climb_arr = np.full(n, np.nan, dtype=np.float64)
    z_arr = np.full(n, np.nan, dtype=np.float64)
    thr_c_arr = np.full(n, np.nan, dtype=np.float64)
    hot_thr_arr = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        s0 = int(starts[i])
        s_next = int(starts[i + 1]) if i + 1 < n else n_sec
        a = int(anchors[i]) if np.isfinite(anchors[i]) else -1
        role = roles[i]
        r_str = str(rec_arr[i]).strip()
        rk = r_str if (r_str and r_str != "0" and r_str.lower() != "nan") else "__DEF__"

        if a <= s0 + 180 or a > n_sec:
            continue
        if detect_cycle_stuck_at(temp[s0 : min(a, n_sec)]):
            continue

        p_head = pres[s0 : min(s_next, s0 + 181)]
        rc16 = np.flatnonzero(p_head >= l1_bar)
        if not rc16.size:
            rc16 = np.flatnonzero(p_head >= 12.0)
        h1 = int(rc16[0]) if rc16.size else 50

        c_start = s0 + h1 + off_after_l1
        c_end = min(a - off_before_l2, s_next, n_sec)
        if c_end - c_start < max(60, sm_win + 15):
            continue

        seg = temp[c_start:c_end]
        if float(np.isfinite(seg).mean()) < min_vf:
            continue

        sm = _causal_trailing_median(seg, sm_win)
        # Skip initial sm_win-1 startup samples of rolling median
        sm_body = sm[sm_win - 1 :]
        fin_mask = np.isfinite(sm_body)
        if int(fin_mask.sum()) < 30:
            continue

        # Strictly causal running minimum & instantaneous climb curve
        run_min = np.full(len(sm_body), np.inf, dtype=np.float64)
        cur_min = np.inf
        climb_curve = np.full(len(sm_body), np.nan, dtype=np.float64)
        for j in range(len(sm_body)):
            v = sm_body[j]
            if np.isfinite(v):
                if v < cur_min:
                    cur_min = v
                run_min[j] = cur_min
                climb_curve[j] = v - cur_min

        cyc_max_climb = float(np.nanmax(climb_curve))
        cyc_med_t = float(np.nanmedian(sm_body))
        cyc_max_t = float(np.nanmax(sm_body))
        max_climb_arr[i] = cyc_max_climb

        if role in ("fit", "cal"):
            # Seed strictly from warmup fit/cal cycles (guard against huge >15C blowout during warmup)
            if cyc_max_climb <= 15.0:
                mq.append(cyc_max_climb)
                rq[rk].append(cyc_max_climb)
                mq_med.append(cyc_med_t)
                rq_med[rk].append(cyc_med_t)
                mq_hi.append(cyc_max_t)
                rq_hi[rk].append(cyc_max_t)
            continue

        if role != "eval":
            continue

        use_rec = len(rq[rk]) >= min_rh
        use_q = rq[rk] if use_rec else mq
        if len(use_q) < min_mh:
            continue

        scorable[i] = True
        med, sc, q99 = _robust_ref_stats(use_q, mad_floor)
        c_thr = max(med + z_thr * sc, floor_c, ref_mult * q99)
        thr_c_arr[i] = c_thr
        z_arr[i] = (cyc_max_climb - med) / sc

        cond = np.isfinite(climb_curve) & (climb_curve > c_thr)
        if hot_state_gate:
            use_med_q = rq_med[rk] if use_rec else mq_med
            use_hi_q = rq_hi[rk] if use_rec else mq_hi
            plat_med = float(np.median(np.fromiter(use_med_q, dtype=np.float64, count=len(use_med_q))))
            hi_arr = np.fromiter(use_hi_q, dtype=np.float64, count=len(use_hi_q))
            hi_q99 = float(np.quantile(hi_arr, 0.99, method="linear"))
            hot_thr = max(hi_q99, plat_med + floor_c)
            hot_thr_arr[i] = hot_thr
            cond = cond & np.isfinite(sm_body) & (sm_body > hot_thr)

        hits = np.flatnonzero(cond)
        if hits.size > 0:
            alarm[i] = True
            # Exact online detection timestamp: c_start + (sm_win - 1) + first hitting index
            alarm_s[i] = float(c_start + (sm_win - 1) + int(hits[0]))
            # Permanently quarantine alarming cycle from reference queue (anti-masking!)
        else:
            # Anti-pollution: do not push cold-start warmup ramps (>15C) into normal climb/temp history
            if (not hot_state_gate) or (cyc_max_climb <= 15.0):
                mq.append(cyc_max_climb)
                rq[rk].append(cyc_max_climb)
                mq_med.append(cyc_med_t)
                rq_med[rk].append(cyc_med_t)
                mq_hi.append(cyc_max_t)
                rq_hi[rk].append(cyc_max_t)

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": alarm_s,
        "max_climb_c": max_climb_arr,
        "z_score": z_arr,
        "thr_c": thr_c_arr,
        "hot_thr_c": hot_thr_arr,
    }


def run_phase4_open_peak_guard(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    recipes: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Module C: Strictly causal fixed-horizon Phase IV post-exhaust settlement guard.

    Monitors fixed causal horizon [L2 + 30s .. min(L2 + H, next_start)] using a
    5s causal trailing median of (T - T_pre). NEVER uses future L3 duration for
    regression and NEVER excludes prolonged open-mold stoppages.

    Fires at settlement time `min(L2 + H, next_start) - 1` (or online at first
    second crossing c_thr within [L2+30..L2+H], strictly causal!) when BOTH:
      (pk_IV - med_IV) / sc_IV > p4_z_thr
      AND pk_IV > q99_IV + p4_q99_margin_c
    """
    c = {**DEFAULT_B07_CFG, **(cfg or {})}
    temp = np.asarray(raw["temp"], dtype=np.float64)
    n_sec = len(temp)

    starts = split["start_s"].to_numpy(dtype=np.int64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    roles = split["role"].astype(str).to_numpy()
    rec_arr = np.asarray(recipes, dtype=object)
    n = len(starts)

    start_off = int(c["p4_start_after_l2_s"])
    horizon_s = int(c["p4_horizon_s"])
    sm_win = int(c["p4_smooth_win_s"])
    min_vf = float(c["p4_min_valid_frac"])
    z_thr = float(c["p4_z_thr"])
    q99_margin = float(c["p4_q99_margin_c"])
    roll_w = int(c["roll_window"])
    min_rh = int(c["min_recipe_hist"])
    min_mh = int(c["min_machine_hist"])
    mad_floor = float(c["mad_floor_c"])

    mq: deque[float] = deque(maxlen=roll_w)
    rq: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=roll_w))

    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    alarm_s = np.full(n, np.nan, dtype=np.float64)
    peak_c_arr = np.full(n, np.nan, dtype=np.float64)
    z_arr = np.full(n, np.nan, dtype=np.float64)
    thr_c_arr = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        s0 = int(starts[i])
        s_next = int(starts[i + 1]) if i + 1 < n else n_sec
        a = int(anchors[i]) if np.isfinite(anchors[i]) else -1
        role = roles[i]
        r_str = str(rec_arr[i]).strip()
        rk = r_str if (r_str and r_str != "0" and r_str.lower() != "nan") else "__DEF__"

        if a <= s0 + 180 or a >= n_sec:
            continue
        if detect_cycle_stuck_at(temp[s0 : min(a, n_sec)]):
            continue

        pre_seg = temp[max(s0, a - 60) : max(s0 + 1, a - 10)]
        if not np.any(np.isfinite(pre_seg)):
            continue
        t_pre = float(np.nanmedian(pre_seg))

        w_start = a + start_off
        w_end = min(n_sec, s_next, a + horizon_s + 1)
        if w_end - w_start < 15:
            continue

        seg = temp[w_start:w_end] - t_pre
        if float(np.isfinite(seg).mean()) < min_vf:
            continue

        sm = _causal_trailing_median(seg, sm_win)
        fin = sm[np.isfinite(sm)]
        if len(fin) < 10:
            continue
        cyc_peak = float(np.max(fin))
        peak_c_arr[i] = cyc_peak

        if role in ("fit", "cal"):
            mq.append(cyc_peak)
            rq[rk].append(cyc_peak)
            continue

        if role != "eval":
            continue

        use_q = rq[rk] if len(rq[rk]) >= min_rh else mq
        if len(use_q) < min_mh:
            continue

        scorable[i] = True
        med, sc, q99 = _robust_ref_stats(use_q, mad_floor)
        c_thr = max(med + z_thr * sc, q99 + q99_margin)
        thr_c_arr[i] = c_thr
        z_arr[i] = (cyc_peak - med) / sc

        hits = np.flatnonzero(np.isfinite(sm) & (sm > c_thr))
        if hits.size > 0:
            alarm[i] = True
            # Exact strictly causal crossing second within [L2+30..L2+H]
            alarm_s[i] = float(w_start + int(hits[0]))
            # Permanently quarantine alarming cycle (anti-masking!)
        else:
            mq.append(cyc_peak)
            rq[rk].append(cyc_peak)

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": alarm_s,
        "peak_c": peak_c_arr,
        "z_score": z_arr,
        "thr_c": thr_c_arr,
    }


def merge_multi_branches(
    branches: list[tuple[str, dict[str, np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Earliest-alarm causal OR fusion across arbitrary named branches."""
    n = len(branches[0][1]["alarm"])
    sc = np.zeros(n, dtype=bool)
    al = np.zeros(n, dtype=bool)
    best_t = np.full(n, np.inf, dtype=np.float64)
    best_br = np.full(n, "", dtype=object)

    for name, res in branches:
        b_sc = np.asarray(res["scorable"], dtype=bool)
        b_al = np.asarray(res["alarm"], dtype=bool)
        b_t = np.asarray(res["alarm_s"], dtype=np.float64)
        sc |= b_sc
        al |= b_al
        eff_t = np.where(b_al & np.isfinite(b_t), b_t, np.inf)
        earlier = b_al & (eff_t < best_t)
        best_t = np.where(earlier, eff_t, best_t)
        best_br = np.where(earlier, name, best_br)

    tm = np.where(al & np.isfinite(best_t), best_t, np.nan)
    return sc, al, tm, best_br
