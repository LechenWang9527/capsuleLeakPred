"""Strictly causal per-Recipe-ID dynamic threshold policy (B03 R1) and helpers.

Design invariants:
- Zero future leakage: decision for cycle i depends ONLY on past cycles (< i) and
  the prior-visible recipe_id at cycle start.
- Bit-for-bit backward compatibility: when recipe_id is missing/empty (legacy machines
  like CU109/CU119/CU308) and robust_cal_floor=False, degrades identically to G1_local_T2.
- Cross-recipe isolation: noise or drift in recipe B never contaminates recipe A's bucket.
- Anti-masking: alarmed or unscorable cycles are strictly quarantined and never admitted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


def compute_t2_from_queue(
    queue: Sequence[float],
    floor_h0: float,
    window_w: int = 200,
    upper_quantile: float = 0.95,
    quantile_method: str = "linear",
) -> tuple[float, float, float, str]:
    """Exact G1_local_T2 formula: max(floor_h0, Q95 + (Q95 - Median))."""
    if not math.isfinite(float(floor_h0)):
        return float("nan"), float("nan"), float("nan"), "floor_missing"
    w = int(window_w)
    if w <= 0 or len(queue) < w:
        return float(floor_h0), float("nan"), float("nan"), "warmup_floor"
    arr = np.asarray(queue[-w:], dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size < w:
        return float(floor_h0), float("nan"), float("nan"), "warmup_floor"
    med = float(np.median(fin))
    q_up = float(np.quantile(fin, float(upper_quantile), method=str(quantile_method)))
    cand = q_up + (q_up - med)
    thr = max(float(floor_h0), cand)
    reason = "t2_raised" if cand > float(floor_h0) else "t2_floored"
    return thr, med, q_up, reason


def calibrate_bucket_floor(
    scores: Sequence[float],
    *,
    alpha: float = 0.005,
    min_cal_n: int = 199,
    robust_outlier_guard: bool = True,
    spike_ratio_cap: float = 3.5,
) -> tuple[float, bool, str]:
    """Calibrate order-statistic threshold floor from clean scores.

    When robust_outlier_guard=True, protects against a single extreme cold-dip outlier
    (e.g. CU214 #432 = 88.8 when rank-2 is ~3) permanently locking the floor: if the
    top-1 value exceeds spike_ratio_cap * max(rank_2, 2*Q95 - Med), falls back to
    max(rank_2, 2*Q95 - Med).
    """
    arr = np.asarray(scores, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n < int(min_cal_n):
        return float("nan"), False, f"insufficient_n={n}"
    s_sorted = np.sort(fin)
    rank = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    rank = min(max(rank, 1), n)
    raw_thr = float(s_sorted[rank - 1])
    if not robust_outlier_guard or n < 10:
        return raw_thr, True, "raw_order_stat"

    med = float(np.median(s_sorted))
    q95 = float(np.quantile(s_sorted, 0.95, method="linear"))
    t2_ref = q95 + (q95 - med)
    rank2 = float(s_sorted[-2])
    ref_anchor = max(rank2, t2_ref, 1e-6)
    if rank == n and raw_thr > float(spike_ratio_cap) * ref_anchor:
        guarded = max(rank2, t2_ref)
        return float(guarded), True, f"robust_spike_trimmed(raw={raw_thr:.2f}->guarded={guarded:.2f})"
    return raw_thr, True, "order_stat_clean"


@dataclass
class RecipeBucketState:
    recipe_id: str
    clean_scores: list[float] = field(default_factory=list)
    rolling_queue: list[float] = field(default_factory=list)
    floor_h0: float = float("nan")
    graduated: bool = False
    floor_reason: str = "cold_start"
    quarantined_n: int = 0
    admitted_n: int = 0


class RecipeBucketThresholdPolicy:
    """Causal per-Recipe-ID threshold manager with shrinkage cold-start & instant restore."""

    def __init__(
        self,
        *,
        alpha: float = 0.005,
        min_cal_n: int = 199,
        rolling_window_w: int = 200,
        min_blend_n: int = 20,
        shrinkage_k: float = 50.0,
        upper_quantile: float = 0.95,
        quantile_method: str = "linear",
        robust_cal_floor: bool = True,
        enable_recipe_buckets: bool = True,
        cold_start_floor_mult: float = 1.0,
    ) -> None:
        self.alpha = float(alpha)
        self.min_cal_n = int(min_cal_n)
        self.rolling_window_w = int(rolling_window_w)
        self.min_blend_n = int(min_blend_n)
        self.shrinkage_k = float(shrinkage_k)
        self.upper_quantile = float(upper_quantile)
        self.quantile_method = str(quantile_method)
        self.robust_cal_floor = bool(robust_cal_floor)
        self.enable_recipe_buckets = bool(enable_recipe_buckets)
        self.cold_start_floor_mult = float(cold_start_floor_mult)

        self.machine_floor_h0: float = float("nan")
        self.machine_queue: list[float] = []
        self.buckets: dict[str, RecipeBucketState] = {}
        self.last_recipe_id: str = ""

    @staticmethod
    def _norm_recipe(recipe_id: str | int | None) -> str:
        if recipe_id is None:
            return ""
        s = str(recipe_id).strip()
        if not s or s == "0" or s.upper() == "UNKNOWN" or s.lower() == "nan":
            return ""
        return s

    def seed_from_calibration(
        self,
        cal_scores: Sequence[float],
        cal_recipes: Sequence[str | int | None] | None = None,
    ) -> None:
        """Seed machine fallback and initial recipe bucket(s) strictly from Cal period."""
        fin_scores = [float(x) for x in cal_scores if x is not None and math.isfinite(float(x))]
        floor, ok, _ = calibrate_bucket_floor(
            fin_scores,
            alpha=self.alpha,
            min_cal_n=self.min_cal_n,
            robust_outlier_guard=self.robust_cal_floor,
        )
        if not ok:
            raise ValueError(f"Insufficient calibration scores: {len(fin_scores)} < {self.min_cal_n}")
        self.machine_floor_h0 = floor
        self.machine_queue = list(fin_scores[-self.rolling_window_w :]) if self.rolling_window_w > 0 else []

        if not self.enable_recipe_buckets or cal_recipes is None:
            return

        by_rec: dict[str, list[float]] = {}
        for sc, rec in zip(cal_scores, cal_recipes):
            if sc is None or not math.isfinite(float(sc)):
                continue
            rk = self._norm_recipe(rec)
            if not rk:
                continue
            by_rec.setdefault(rk, []).append(float(sc))

        for rk, r_scores in by_rec.items():
            b = RecipeBucketState(recipe_id=rk)
            b.clean_scores = list(r_scores)
            b.admitted_n = len(r_scores)
            b.rolling_queue = list(r_scores[-self.rolling_window_w :]) if self.rolling_window_w > 0 else []
            r_floor, r_ok, r_rsn = calibrate_bucket_floor(
                b.clean_scores,
                alpha=self.alpha,
                min_cal_n=self.min_cal_n,
                robust_outlier_guard=self.robust_cal_floor,
            )
            if r_ok:
                b.floor_h0 = r_floor
                b.graduated = True
                b.floor_reason = f"seeded_cal:{r_rsn}"
            else:
                b.floor_reason = f"seeded_partial_n={len(r_scores)}"
            self.buckets[rk] = b

    def _machine_prior_threshold(self) -> float:
        thr, _, _, _ = compute_t2_from_queue(
            self.machine_queue,
            self.machine_floor_h0,
            self.rolling_window_w,
            self.upper_quantile,
            self.quantile_method,
        )
        return thr

    def get_threshold(self, recipe_id: str | int | None = None) -> tuple[float, str, str]:
        """Return (threshold, mode, reason) strictly before scoring the current cycle."""
        rk = self._norm_recipe(recipe_id)
        if not self.enable_recipe_buckets or not rk:
            thr, _, _, rsn = compute_t2_from_queue(
                self.machine_queue,
                self.machine_floor_h0,
                self.rolling_window_w,
                self.upper_quantile,
                self.quantile_method,
            )
            return thr, "machine_fallback", rsn

        b = self.buckets.get(rk)
        if b is not None and b.graduated and math.isfinite(b.floor_h0):
            thr, _, _, rsn = compute_t2_from_queue(
                b.rolling_queue,
                b.floor_h0,
                self.rolling_window_w,
                self.upper_quantile,
                self.quantile_method,
            )
            return thr, "recipe_graduated", f"rec={rk}|{rsn}|n={b.admitted_n}"

        prior_thr = self._machine_prior_threshold() * self.cold_start_floor_mult
        if b is None or len(b.clean_scores) < self.min_blend_n:
            n_cur = 0 if b is None else len(b.clean_scores)
            return prior_thr, "recipe_cold_prior", f"rec={rk}|prior|n={n_cur}"

        # Empirical-Bayes shrinkage blend from machine prior toward new recipe's own clean distribution
        arr = np.asarray(b.clean_scores, dtype=np.float64)
        n_r = int(arr.size)
        med_r = float(np.median(arr))
        q95_r = float(np.quantile(arr, self.upper_quantile, method=self.quantile_method))
        q99_r = float(np.quantile(arr, 0.99, method=self.quantile_method))
        local_cand = max(q95_r + (q95_r - med_r), q99_r)
        w = float(n_r) / (float(n_r) + self.shrinkage_k)
        thr = (1.0 - w) * prior_thr + w * local_cand
        return float(thr), "recipe_shrinkage_blend", f"rec={rk}|w={w:.3f}|n={n_r}|loc={local_cand:.3f}"

    def update_after_cycle(
        self,
        *,
        recipe_id: str | int | None,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
    ) -> str:
        """Update bucket state after cycle finishes. Alarmed & unscorable are strictly quarantined."""
        rk = self._norm_recipe(recipe_id)
        qual_ok = bool(scorable) and math.isfinite(float(cycle_score))

        # When recipe buckets disabled or recipe missing: exact G1_local_T2 machine queue update
        if not self.enable_recipe_buckets or not rk:
            if not qual_ok:
                return "quarantined_unscorable"
            if alarm:
                return "quarantined_alarm"
            self.machine_queue.append(float(cycle_score))
            if self.rolling_window_w > 0 and len(self.machine_queue) > self.rolling_window_w:
                self.machine_queue = self.machine_queue[-self.rolling_window_w :]
            return "admitted_machine"

        b = self.buckets.get(rk)
        if b is None:
            b = RecipeBucketState(recipe_id=rk)
            self.buckets[rk] = b

        self.last_recipe_id = rk
        if not qual_ok:
            b.quarantined_n += 1
            return "quarantined_unscorable"
        if alarm:
            b.quarantined_n += 1
            return "quarantined_alarm"

        # Admit clean cycle strictly into THIS recipe's own bucket (zero cross-recipe leakage)
        val = float(cycle_score)
        b.clean_scores.append(val)
        b.admitted_n += 1
        b.rolling_queue.append(val)
        if self.rolling_window_w > 0 and len(b.rolling_queue) > self.rolling_window_w:
            b.rolling_queue = b.rolling_queue[-self.rolling_window_w :]

        # Also keep machine fallback queue fresh with clean cycles for future brand-new recipes
        self.machine_queue.append(val)
        if self.rolling_window_w > 0 and len(self.machine_queue) > self.rolling_window_w:
            self.machine_queue = self.machine_queue[-self.rolling_window_w :]

        if not b.graduated and len(b.clean_scores) >= self.min_cal_n:
            r_floor, r_ok, r_rsn = calibrate_bucket_floor(
                b.clean_scores,
                alpha=self.alpha,
                min_cal_n=self.min_cal_n,
                robust_outlier_guard=self.robust_cal_floor,
            )
            if r_ok:
                b.floor_h0 = r_floor
                b.graduated = True
                b.floor_reason = f"graduated_n={len(b.clean_scores)}:{r_rsn}"
                return f"graduated_recipe:{rk}"

        return f"admitted_recipe:{rk}"


def replay_score_matrices_causal(
    policy: RecipeBucketThresholdPolicy,
    *,
    cycle_idx: np.ndarray,
    recipes: Sequence[str | int | None],
    score_mat: np.ndarray,
    valid_mat: np.ndarray,
    branch_mat: np.ndarray | None = None,
    phys_allow_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Replay pre-computed strictly-causal per-tau score matrices against a threshold policy.

    Args:
        score_mat: shape (n_cycles, n_tau), causal score at each tau (NaN when invalid).
        valid_mat: shape (n_cycles, n_tau), bool mask of valid scores.
        phys_allow_mask: optional per-cycle bool mask (e.g. directional positive-rise guard);
            when False, a cycle cannot trigger a positive leak alarm even if score > threshold.
    """
    n = len(cycle_idx)
    scorable = np.any(valid_mat, axis=1)
    max_score = np.full(n, np.nan, dtype=np.float64)
    thresholds = np.full(n, np.nan, dtype=np.float64)
    alarms = np.zeros(n, dtype=bool)
    first_tau = np.full(n, np.nan, dtype=np.float64)
    first_branch = np.full(n, "", dtype=object)
    modes = np.full(n, "", dtype=object)

    for i in range(n):
        rec = recipes[i] if i < len(recipes) else ""
        thr, mode, _ = policy.get_threshold(rec)
        thresholds[i] = thr
        modes[i] = mode

        if not bool(scorable[i]):
            policy.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        row_v = valid_mat[i]
        row_s = score_mat[i]
        fin_vals = row_s[row_v & np.isfinite(row_s)]
        if fin_vals.size == 0:
            scorable[i] = False
            policy.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        ms = float(np.max(fin_vals))
        max_score[i] = ms
        allow_pos = True if phys_allow_mask is None else bool(phys_allow_mask[i])

        # First strictly > threshold tau in chronological order
        al = False
        if allow_pos and math.isfinite(thr):
            hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr))
            if hits.size > 0:
                al = True
                t_hit = int(hits[0])
                first_tau[i] = float(t_hit)
                if branch_mat is not None:
                    first_branch[i] = str(branch_mat[i, t_hit])
        alarms[i] = al
        policy.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    return {
        "cycle_idx": np.asarray(cycle_idx, dtype=np.int64),
        "scorable": scorable,
        "max_score": max_score,
        "threshold": thresholds,
        "alarm": alarms,
        "first_tau": first_tau,
        "first_branch": first_branch,
        "mode": modes,
    }
