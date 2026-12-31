"""T02-B04-R02 Adaptive Hot-Start Early Cooling (Engine 1 v2) & Causal Rolling Conformal.

Engineering repairs over R01 Engine 1 (zero target-label fitting, strictly causal):
  1. Adaptive pre-charging window `w_init = min(init_window_cap, h)` (with `h >= 8s`)
     prevents dropping fast-charging cycles (`h < 30s`), fixing R01's silent
     disabling of Engine 1 on CU215 (`cal_n: 98 -> 290`).
  2. Causal rolling recipe-aware conformal calibrator (`CausalRollingConformal`)
     with single-outlier spike guard and heavy-tail floor (`max(3.0, norm.isf(alpha))`),
     seeded strictly from `cal` and updated strictly after non-alarming eval cycles.
"""
from __future__ import annotations

import bisect
from collections import defaultdict, deque
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from engines import _robust_med_mad


class CausalRollingConformal:
    """Strictly causal rolling order-statistic threshold with single-outlier guard."""

    def __init__(
        self,
        maxlen: int = 300,
        *,
        outlier_ratio_vs_second: float = 1.5,
        outlier_ratio_vs_q95: float = 2.5,
        outlier_abs_min: float = 3.5,
        outlier_fallback_q95_mult: float = 1.8,
    ) -> None:
        self.maxlen = int(maxlen)
        self.r_sec = float(outlier_ratio_vs_second)
        self.r_q95 = float(outlier_ratio_vs_q95)
        self.abs_min = float(outlier_abs_min)
        self.fb_q95 = float(outlier_fallback_q95_mult)
        self._q: deque[float] = deque()
        self._sorted: list[float] = []

    def append(self, val: float) -> None:
        if not np.isfinite(val):
            return
        v = float(val)
        if len(self._q) == self.maxlen:
            old = self._q.popleft()
            idx = bisect.bisect_left(self._sorted, old)
            self._sorted.pop(idx)
        self._q.append(v)
        bisect.insort(self._sorted, v)

    def __len__(self) -> int:
        return len(self._q)

    def threshold(self, alpha: float, z_floor: float) -> float:
        n = len(self._sorted)
        if n == 0:
            return np.inf
        k = min(n, max(1, ceil((n + 1) * (1.0 - alpha))))
        thr = self._sorted[k - 1]
        if k == n and n >= 50:
            q95 = self._sorted[int(0.95 * (n - 1))]
            second = self._sorted[-2]
            if thr > max(second * self.r_sec, q95 * self.r_q95, self.abs_min):
                thr = max(second, q95 * self.fb_q95)
        return max(float(z_floor), float(thr))


def measure_adaptive_early_cooling(
    temp: np.ndarray,
    pressure: np.ndarray,
    ecfg: dict[str, Any],
) -> tuple[float, float, float, int, str]:
    """Measure (T_init, T_later, drop_c, offset_s, reason) using adaptive pre-charging window."""
    w_cap = int(ecfg["init_window_cap"])
    w_lat = int(ecfg["later_window"])
    min_h = int(ecfg["min_crossing_s"])
    last_x = int(ecfg["last_crossing_s"])
    bar = float(ecfg["crossing_bar"])
    min_init_frac = float(ecfg["min_init_valid_frac"])
    min_lat_valid = int(ecfg["min_later_valid"])

    prefix = pressure[: min(len(pressure), last_x + 1)]
    reached = np.flatnonzero(prefix >= bar)
    if not reached.size:
        return np.nan, np.nan, np.nan, -1, "no_crossing"
    h = int(reached[0])
    if h < min_h or not np.isfinite(prefix[h - 1]):
        return np.nan, np.nan, np.nan, -1, "early_or_missing_crossing"
    if h + w_lat > len(temp):
        return np.nan, np.nan, np.nan, -1, "incomplete"

    w_init = min(w_cap, h)
    initial = temp[:w_init]
    later = temp[h : h + w_lat]
    min_init_valid = max(1, int(ceil(w_init * min_init_frac)))
    if int(np.isfinite(initial).sum()) < min_init_valid or int(np.isfinite(later).sum()) < min_lat_valid:
        return np.nan, np.nan, np.nan, -1, "bad_temperature"

    t_init = float(np.nanmedian(initial))
    t_later = float(np.nanmedian(later))
    return t_init, t_later, t_init - t_later, h + w_lat - 1, "valid"


def hot_start_early_cooling_v2(
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Strictly causal Engine 1 v2 with adaptive pre-charging window & hot-start double gate."""
    ecfg = cfg["engine1_v2"]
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
    max_span = int(ecfg["last_crossing_s"]) + int(ecfg["later_window"])

    hist_drop: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))
    hist_init: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))
    hist_later: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=max_hist))

    rows: list[tuple[Any, ...]] = []
    for i, s0 in enumerate(starts):
        rid = float(recipe[s0]) if s0 < len(recipe) else np.nan
        s_end = min(int(s0) + max_span, int(starts[i + 1]) if i + 1 < len(starts) else L, L)
        t_init, t_later, drop_c, offset, reason = measure_adaptive_early_cooling(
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

                cond_recipe = med_d >= min_recipe_drop
                cond_hot_start = t_init >= (med_i - max_cold_z * sc_i)
                cond_warm_later = t_later > (med_l + min_hot_z * sc_l)
                gate_pass = bool(cond_recipe and cond_hot_start and cond_warm_later)
                score = max(0.0, float(raw_drop_z)) if gate_pass else 0.0
            else:
                reason = "cold_start"

            hist_drop[rid].append(drop_c)
            hist_init[rid].append(t_init)
            hist_later[rid].append(t_later)

        rows.append((rid, cnt, t_init, t_later, drop_c, raw_drop_z, gate_pass, score, offset, reason))

    return pd.DataFrame(
        rows,
        columns=[
            "e1_recipe", "e1_prior_n", "e1_t_init", "e1_t_later", "e1_drop_c",
            "e1_raw_drop_z", "e1_gate_pass", "e1_score", "e1_offset_s", "e1_reason",
        ],
    )


def decide_rolling_conformal_branch(
    split: pd.DataFrame,
    scores: np.ndarray,
    offsets_s: np.ndarray,
    recipes: np.ndarray,
    cfg: dict[str, Any],
    *,
    alpha: float,
) -> dict[str, Any]:
    """Strictly causal rolling recipe-aware conformal decision over eval cycles.

    Seeds machine & per-recipe queues exclusively from `cal` split, then scans
    `eval` chronologically, admitting non-alarming valid cycles AFTER deciding.
    """
    ecfg = cfg["engine1_v2"]
    min_cal = int(cfg["min_cal"])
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
    n = len(split)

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
            "n_cal": len(mq),
            "active": False,
            "z_floor": z_floor,
        }

    eval_ids = np.flatnonzero(roles == "eval")
    for c in eval_ids:
        v = float(scores[c])
        if not np.isfinite(v):
            continue
        scorable[c] = True
        rid = float(recipes[c])
        use_q = rq[rid] if (np.isfinite(rid) and rid > 0.0 and len(rq[rid]) >= min_rec_roll) else mq
        thr = use_q.threshold(alpha, z_floor)
        thr_arr[c] = thr
        hit = bool(v > thr)
        alarm[c] = hit
        if hit:
            alarm_s[c] = starts[c] + float(offsets_s[c])
        else:
            mq.append(v)
            if np.isfinite(rid) and rid > 0.0:
                rq[rid].append(v)

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": alarm_s,
        "threshold": thr_arr,
        "n_cal": len(cal_ids),
        "active": True,
        "z_floor": z_floor,
    }
