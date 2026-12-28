"""B03-R2 core causal modules:
1. Fit-set truncated-head integrity gate (prevents partial day-0 head cycles entering Fit/Cal).
2. Exact single-cycle causal FPCA scoring with lightweight per-recipe mean shrinkage mu_r(tau)
   (shared machine phi & noise_var unchanged; bounded anti-masking mean recentering in [0, 20s]).
3. RecipeBucketThresholdPolicyV2 (per-recipe buckets, empirical-Bayes cold-start, robust spike
   floor guard, instant A->B->A restore, bit-for-bit fallback when Recipe ID missing).
4. DriftOnlyShadowController (ZERO blind periodic refits; sustained QC-delayed drift trigger +
   larger Cal pool + Champion-Challenger shadow anti-collapse gate).
5. Full 7-metric pre-registered evaluator (3 primary + 4 anti-pitfall metrics incl. paired lead
   time, legacy-3 non-regression delta, threshold tightness, switch-50 FA, max consecutive FAs).

Strictly isolated under experiments/b03_recipe_id_v2/; zero edits to src/, configs/, or snapshots.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Fit-Set Integrity Gate & Strict [0, 20s] Window Helper
# ---------------------------------------------------------------------------


def apply_fit_head_integrity_gate(
    fit_mask: np.ndarray,
    starts: np.ndarray,
    pressure: np.ndarray,
    detector: Any,
    core_cfg: Mapping[str, Any],
    *,
    min_fit_t0_s: int = 450,
) -> tuple[np.ndarray, list[int]]:
    """Exclude truncated file-start head cycle (or abnormally short <min_fit_t0_s cycles)
    strictly from Fit/Cal masks while leaving evaluation cycles untouched.

    Fixes B03 v1 defect where CU119 cid=0 (day=0, t0=440s) entered SegB Fit and perturbed
    the calibrated threshold floor from 11.445 to 11.148.
    """
    out = np.asarray(fit_mask, dtype=bool).copy()
    excluded: list[int] = []
    n_c = len(starts)
    max_idx = len(pressure) - 1
    for cid in np.flatnonzero(out):
        i = int(cid)
        s0 = int(starts[i])
        s_next = int(starts[i + 1]) if i + 1 < n_c else None
        ok, mark, _, _ = detector(pressure, s0, s_next, max_idx, core_cfg)
        if not ok or mark is None:
            continue
        t0_rel = int(mark) - s0
        # File-start truncated head cycle or abnormally short cycle never enters Fit/Cal
        if (i == 0 and t0_rel < int(min_fit_t0_s)) or t0_rel < int(min_fit_t0_s):
            out[i] = False
            excluded.append(i)
    return out, excluded


def restrict_window_to_primary_20s(
    score_mat: np.ndarray,
    valid_mat: np.ndarray,
    branch_mat: np.ndarray | None = None,
    *,
    max_tau_s: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Strictly restrict scoring matrices to tau in [0, max_tau_s] (drops blind 21..30s tail)."""
    k = int(max_tau_s) + 1
    sc = np.asarray(score_mat, dtype=np.float64)[:, :k].copy()
    vm = np.asarray(valid_mat, dtype=bool)[:, :k].copy()
    bm = None if branch_mat is None else np.asarray(branch_mat)[:, :k].copy()
    return sc, vm, bm


# ---------------------------------------------------------------------------
# 2. Exact Single-Cycle Causal Woodbury FPCA Re-Scorer with Mean Shift delta_mu
# ---------------------------------------------------------------------------


def extract_fpca_runtime_context(fit_res: Any, fpca_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Unpack frozen FittedFPCAState and fpca_p4a branch scaler for fast exact per-cycle scoring."""
    st_dict = fit_res.state
    fpca_fit = st_dict["fpca_fit"]
    fpca_state = fpca_fit.state["state"] if isinstance(fpca_fit.state, Mapping) and "state" in fpca_fit.state else fpca_fit.state
    branch_scales = st_dict["branch_scales"]
    bp = branch_scales["fpca_p4a"]
    scfg = fpca_cfg["scoring"]
    pre_len = int(fpca_state.pre_len)
    p4a_len = int(fpca_state.p4a_len)
    grid_len = pre_len + p4a_len
    phi_t = np.asarray(fpca_state.phi[:grid_len, :], dtype=np.float64)
    return {
        "state": fpca_state,
        "pre_len": pre_len,
        "p4a_len": p4a_len,
        "grid_len": grid_len,
        "mu_T": np.asarray(fpca_state.mu_T, dtype=np.float64),
        "scale_T": float(fpca_state.scale_T),
        "phi_t": phi_t,
        "outer_t": phi_t[:, :, None] * phi_t[:, None, :],
        "lambdas": np.asarray(fpca_state.lambdas, dtype=np.float64),
        "prior_prec": np.diag(1.0 / np.asarray(fpca_state.lambdas, dtype=np.float64)),
        "inv_var_t": 1.0 / np.asarray(fpca_state.noise_var[:grid_len], dtype=np.float64),
        "supported_p4a_t": np.asarray(fpca_state.supported_p4a_t, dtype=bool),
        "spe_comb_tau_scale": np.asarray(fpca_state.spe_comb_tau_scale, dtype=np.float64),
        "t2_tau_scale": np.asarray(fpca_state.t2_tau_scale, dtype=np.float64),
        "score_tau_center": np.asarray(fpca_state.score_tau_center, dtype=np.float64),
        "score_tau_scale": np.asarray(fpca_state.score_tau_scale, dtype=np.float64),
        "z_cool_gate": float(fpca_state.z_cool_gate),
        "score_mode": str(fpca_state.score_mode),
        "min_t_obs": int(scfg["min_p4a_temp_obs_for_score"]),
        "recent_w": max(1, int(scfg["recent_residual_window_s"])),
        "recent_blend": float(scfg["recent_residual_blend"]),
        "w_spe": float(scfg["joint_spe_weight"]),
        "w_t2": float(scfg["joint_t2_weight"]),
        "bp_center": float(bp.center),
        "bp_scale": float(bp.scale),
        "bp_mode": str(bp.mode),
        "bp_active": bool(bp.active),
    }


def score_single_cycle_fpca_recentered(
    ctx: Mapping[str, Any],
    *,
    pre_temp_rise: np.ndarray,
    pre_obs_mask: np.ndarray,
    p4a_temp_rise: np.ndarray,
    p4a_obs_mask: np.ndarray,
    delta_mu_p4a: np.ndarray | None = None,
    max_tau_s: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact single-cycle causal Woodbury PACE-FPCA score over tau=0..max_tau_s.

    When delta_mu_p4a is None or all zeros, reproduces FPCAR20FallbackScorerV3's
    fpca_p4a unified score to <= 1e-12.
    """
    k_out = int(max_tau_s) + 1
    if not bool(ctx["bp_active"]):
        return np.full(k_out, np.nan, dtype=np.float64), np.zeros(k_out, dtype=bool)

    pre_len = int(ctx["pre_len"])
    m_pre = np.asarray(pre_obs_mask[:pre_len], dtype=bool) & np.isfinite(pre_temp_rise[:pre_len])
    m_p4a = (
        np.asarray(p4a_obs_mask[:k_out], dtype=bool)
        & np.isfinite(p4a_temp_rise[:k_out])
        & ctx["supported_p4a_t"][:k_out]
    )

    cum_t = np.cumsum(m_p4a.astype(np.int64))
    scorable = m_p4a & (cum_t >= int(ctx["min_t_obs"]))
    if not np.any(scorable):
        return np.full(k_out, np.nan, dtype=np.float64), np.zeros(k_out, dtype=bool)

    y_p4a = np.asarray(p4a_temp_rise[:k_out], dtype=np.float64)
    if delta_mu_p4a is not None:
        y_p4a = y_p4a - np.asarray(delta_mu_p4a[:k_out], dtype=np.float64)

    mu_pre = ctx["mu_T"][:pre_len]
    mu_p4a = ctx["mu_T"][pre_len : pre_len + k_out]
    scale_t = float(ctx["scale_T"])

    z_pre = np.where(m_pre, (np.asarray(pre_temp_rise[:pre_len], dtype=np.float64) - mu_pre) / scale_t, 0.0)
    z_p4a = np.where(m_p4a, (y_p4a - mu_p4a) / scale_t, 0.0)

    phi_pre = ctx["phi_t"][:pre_len, :]
    phi_p4a = ctx["phi_t"][pre_len : pre_len + k_out, :]
    outer_pre = ctx["outer_t"][:pre_len, :, :]
    outer_p4a = ctx["outer_t"][pre_len : pre_len + k_out, :, :]
    iv_pre = ctx["inv_var_t"][:pre_len]
    iv_p4a = ctx["inv_var_t"][pre_len : pre_len + k_out]
    prior_prec = ctx["prior_prec"]
    lambdas = ctx["lambdas"]
    z_gate = float(ctx["z_cool_gate"])

    # Upward-filtered Woodbury solve for reconstruction residuals (xi_up)
    m_pre_up = m_pre & (z_pre >= -z_gate)
    m_p4a_up = m_p4a & (z_p4a >= -z_gate)
    w_pre_up = np.where(m_pre_up, iv_pre, 0.0)
    w_p4a_up = np.where(m_p4a_up, iv_p4a, 0.0)

    a_pre_up = prior_prec + np.einsum("j,jkl->kl", w_pre_up, outer_pre)
    b_pre_up = np.einsum("j,jk->k", w_pre_up * z_pre, phi_pre)
    a_up = a_pre_up[None, :, :] + np.cumsum(w_p4a_up[:, None, None] * outer_p4a, axis=0)
    b_up = b_pre_up[None, :] + np.cumsum((w_p4a_up * z_p4a)[:, None] * phi_p4a, axis=0)
    xi_up = np.linalg.solve(a_up, b_up[..., None])[..., 0]

    # Full Woodbury solve for Mahalanobis t_dist (xi_raw)
    if ctx["score_mode"] == "resid_score_joint":
        w_pre_f = np.where(m_pre, iv_pre, 0.0)
        w_p4a_f = np.where(m_p4a, iv_p4a, 0.0)
        a_pre_f = prior_prec + np.einsum("j,jkl->kl", w_pre_f, outer_pre)
        b_pre_f = np.einsum("j,jk->k", w_pre_f * z_pre, phi_pre)
        a_f = a_pre_f[None, :, :] + np.cumsum(w_p4a_f[:, None, None] * outer_p4a, axis=0)
        b_f = b_pre_f[None, :] + np.cumsum((w_p4a_f * z_p4a)[:, None] * phi_p4a, axis=0)
        xi_raw = np.linalg.solve(a_f, b_f[..., None])[..., 0]
        t_dist = np.sqrt(np.maximum(0.0, np.sum((xi_raw * xi_raw) / lambdas[None, :], axis=1)))
    else:
        t_dist = np.zeros(k_out, dtype=np.float64)

    # Masked upward SPE per tau
    recent_w = int(ctx["recent_w"])
    r_blend = float(ctx["recent_blend"])
    a_blend = 1.0 - r_blend
    spe_t = np.full(k_out, np.nan, dtype=np.float64)
    for tau in range(k_out):
        if not scorable[tau]:
            continue
        sl = slice(0, tau + 1)
        m_sl = m_p4a[sl]
        if not np.any(m_sl):
            continue
        recon = phi_p4a[sl, :] @ xi_up[tau, :]
        resid = np.maximum(0.0, z_p4a[sl] - np.maximum(0.0, recon))
        sq = np.where(m_sl, (resid * resid) * iv_p4a[sl], 0.0)
        cnt_all = int(np.sum(m_sl))
        all_mean = float(np.sum(sq)) / cnt_all
        r_lo = max(0, tau - recent_w + 1)
        m_rec = m_sl[r_lo:]
        cnt_rec = int(np.sum(m_rec))
        rec_mean = (float(np.sum(sq[r_lo:])) / cnt_rec) if cnt_rec > 0 else all_mean
        spe_t[tau] = math.sqrt(max(0.0, a_blend * all_mean + r_blend * rec_mean))

    if ctx["score_mode"] == "upward_residual":
        unscaled = spe_t
    else:
        unscaled = (
            float(ctx["w_spe"]) * (spe_t / ctx["spe_comb_tau_scale"][:k_out])
            + float(ctx["w_t2"]) * (t_dist / ctx["t2_tau_scale"][:k_out])
        )
    eff_sc = scorable & np.isfinite(unscaled)
    raw = np.full(k_out, np.nan, dtype=np.float64)
    stdz = (unscaled - ctx["score_tau_center"][:k_out]) / ctx["score_tau_scale"][:k_out]
    unified = stdz if str(ctx.get("bp_mode", "")) == "identity" else ((stdz - float(ctx["bp_center"])) / float(ctx["bp_scale"]))
    raw[eff_sc] = unified[eff_sc]
    return raw, eff_sc


# ---------------------------------------------------------------------------
# 3. RecipeBucketThresholdPolicyV2 (with Optional Bounded Mean Shrinkage mu_r)
# ---------------------------------------------------------------------------


def compute_t2_from_queue(
    queue: Sequence[float],
    floor_h0: float,
    window_w: int = 200,
    upper_quantile: float = 0.95,
    quantile_method: str = "linear",
) -> tuple[float, float, float, str]:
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
        return float(guarded), True, f"robust_spike_trimmed({raw_thr:.2f}->{guarded:.2f})"
    return raw_thr, True, "order_stat_clean"


@dataclass
class RecipeBucketStateV2:
    recipe_id: str
    clean_scores: list[float] = field(default_factory=list)
    rolling_queue: list[float] = field(default_factory=list)
    floor_h0: float = float("nan")
    graduated: bool = False
    floor_reason: str = "cold_start"
    quarantined_n: int = 0
    admitted_n: int = 0
    # Causal bounded mean-shift accumulator over tau=0..20 (clean, non-alarmed, low-rise only)
    mean_sum: np.ndarray = field(default_factory=lambda: np.zeros(21, dtype=np.float64))
    mean_cnt: np.ndarray = field(default_factory=lambda: np.zeros(21, dtype=np.int64))
    mean_n_cycles: int = 0


class RecipeBucketPolicyV2:
    """Strictly causal per-Recipe-ID threshold + bounded shrinkage mean-recentering policy."""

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
        enable_mean_recenter: bool = False,
        mean_min_n: int = 25,
        mean_shrinkage_k: float = 60.0,
        mean_deadband_c: float = 0.20,
        mean_clip_lo_c: float = -1.0,
        mean_clip_hi_c: float = 4.5,
        mean_admit_rise_cap_c: float = 6.0,
        mu_global_p4a: np.ndarray | None = None,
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

        self.enable_mean_recenter = bool(enable_mean_recenter)
        self.mean_min_n = int(mean_min_n)
        self.mean_shrinkage_k = float(mean_shrinkage_k)
        self.mean_deadband_c = float(mean_deadband_c)
        self.mean_clip_lo_c = float(mean_clip_lo_c)
        self.mean_clip_hi_c = float(mean_clip_hi_c)
        self.mean_admit_rise_cap_c = float(mean_admit_rise_cap_c)
        self.mu_global_p4a = (
            np.zeros(21, dtype=np.float64)
            if mu_global_p4a is None
            else np.asarray(mu_global_p4a[:21], dtype=np.float64).copy()
        )

        self.machine_floor_h0: float = float("nan")
        self.machine_queue: list[float] = []
        self.buckets: dict[str, RecipeBucketStateV2] = {}
        self.init_cal_p95: float = float("nan")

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
        cal_p4a_traces: np.ndarray | None = None,
        cal_p4a_masks: np.ndarray | None = None,
    ) -> None:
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
        self.init_cal_p95 = float(np.quantile(fin_scores, 0.95))
        self.machine_queue = list(fin_scores[-self.rolling_window_w :]) if self.rolling_window_w > 0 else []

        if not self.enable_recipe_buckets or cal_recipes is None:
            return

        by_rec: dict[str, list[int]] = {}
        for idx, (sc, rec) in enumerate(zip(cal_scores, cal_recipes)):
            if sc is None or not math.isfinite(float(sc)):
                continue
            rk = self._norm_recipe(rec)
            if not rk:
                continue
            by_rec.setdefault(rk, []).append(idx)

        for rk, idxs in by_rec.items():
            b = RecipeBucketStateV2(recipe_id=rk)
            r_scores = [float(cal_scores[i]) for i in idxs]
            b.clean_scores = list(r_scores)
            b.admitted_n = len(r_scores)
            b.rolling_queue = list(r_scores[-self.rolling_window_w :]) if self.rolling_window_w > 0 else []
            if self.enable_mean_recenter and cal_p4a_traces is not None and cal_p4a_masks is not None:
                for i in idxs:
                    self._accumulate_trace(b, cal_p4a_traces[i, :21], cal_p4a_masks[i, :21])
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

    def _accumulate_trace(
        self,
        b: RecipeBucketStateV2,
        trace_21: np.ndarray,
        mask_21: np.ndarray,
    ) -> None:
        fin = np.asarray(mask_21[:21], dtype=bool) & np.isfinite(trace_21[:21])
        if not np.any(fin):
            return
        max_rise = float(np.max(trace_21[:21][fin]))
        if max_rise >= self.mean_admit_rise_cap_c:
            return
        diff = np.clip(trace_21[:21] - self.mu_global_p4a, -3.0, 5.0)
        b.mean_sum[fin] += diff[fin]
        b.mean_cnt[fin] += 1
        b.mean_n_cycles += 1

    def get_delta_mu_p4a(self, recipe_id: str | int | None) -> np.ndarray | None:
        """Strictly causal bounded Empirical-Bayes mean shift delta_mu_r(tau) for tau=0..20."""
        if not self.enable_mean_recenter or not self.enable_recipe_buckets:
            return None
        rk = self._norm_recipe(recipe_id)
        if not rk:
            return None
        b = self.buckets.get(rk)
        if b is None or b.mean_n_cycles < self.mean_min_n:
            return None
        cnt = b.mean_cnt.astype(np.float64)
        valid = cnt >= float(self.mean_min_n)
        if not np.any(valid):
            return None
        raw_delta = np.zeros(21, dtype=np.float64)
        w = cnt / (cnt + self.mean_shrinkage_k)
        raw_delta[valid] = w[valid] * (b.mean_sum[valid] / cnt[valid])
        # Soft deadband: ignore tiny random noise < deadband_c so stable recipes stay untouched
        abs_d = np.abs(raw_delta)
        shrunk = np.sign(raw_delta) * np.maximum(0.0, abs_d - self.mean_deadband_c)
        clipped = np.clip(shrunk, self.mean_clip_lo_c, self.mean_clip_hi_c)
        if float(np.max(np.abs(clipped))) < 1e-6:
            return None
        return clipped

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
        p4a_trace_21: np.ndarray | None = None,
        p4a_mask_21: np.ndarray | None = None,
    ) -> str:
        rk = self._norm_recipe(recipe_id)
        qual_ok = bool(scorable) and math.isfinite(float(cycle_score))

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
            b = RecipeBucketStateV2(recipe_id=rk)
            self.buckets[rk] = b

        if not qual_ok:
            b.quarantined_n += 1
            return "quarantined_unscorable"
        if alarm:
            b.quarantined_n += 1
            return "quarantined_alarm"

        val = float(cycle_score)
        b.clean_scores.append(val)
        b.admitted_n += 1
        b.rolling_queue.append(val)
        if self.rolling_window_w > 0 and len(b.rolling_queue) > self.rolling_window_w:
            b.rolling_queue = b.rolling_queue[-self.rolling_window_w :]

        if self.enable_mean_recenter and p4a_trace_21 is not None and p4a_mask_21 is not None:
            self._accumulate_trace(b, p4a_trace_21, p4a_mask_21)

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


# ---------------------------------------------------------------------------
# 4. Pure Drift-Only Detector & Champion-Challenger Shadow Anti-Collapse Gate
# ---------------------------------------------------------------------------


def should_trigger_drift_refit(
    *,
    day: int,
    last_attempt_day: int,
    recent_qc_ref_scorable: int,
    recent_qc_ref_fa: int,
    recent_qc_ref_scores: Sequence[float],
    init_cal_p95: float,
    cooldown_days: int = 4,
    min_recent_n: int = 100,
    min_recent_fa: int = 3,
    fa_rate_trigger_per_1000: float = 12.0,
    score_med_mult: float = 3.0,
    score_med_floor: float = 4.0,
) -> tuple[bool, str]:
    """Strictly causal sustained-drift detector (ZERO blind periodic trigger).

    Stable machines with <=2 FAs per 3 days and normal median scores NEVER trigger refits.
    """
    if (int(day) - int(last_attempt_day)) < int(cooldown_days):
        return False, "cooldown"
    if int(recent_qc_ref_scorable) < int(min_recent_n):
        return False, "insufficient_recent_n"
    fa_rate = 1000.0 * float(recent_qc_ref_fa) / float(recent_qc_ref_scorable)
    if int(recent_qc_ref_fa) >= int(min_recent_fa) and fa_rate > float(fa_rate_trigger_per_1000):
        return True, f"drift_fa_rate({recent_qc_ref_fa}/{recent_qc_ref_scorable}={fa_rate:.1f}pm)"
    arr = np.asarray(recent_qc_ref_scores, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size >= int(min_recent_n) and math.isfinite(float(init_cal_p95)):
        med = float(np.median(fin))
        thr_med = max(float(score_med_floor), float(score_med_mult) * float(init_cal_p95))
        if med > thr_med:
            return True, f"drift_median({med:.2f}>{thr_med:.2f})"
    return False, "stable_no_drift"


def evaluate_shadow_promotion_gate(
    *,
    champion_recent_fa: int,
    champion_recent_n: int,
    challenger_cal_scores: Sequence[float],
    challenger_floor: float,
    challenger_shadow_fa: int,
    champion_shadow_med: float | None = None,
    challenger_shadow_med: float | None = None,
    trigger_reason: str = "drift_fa_rate",
    min_champ_fa_to_replace: int = 3,
    min_fa_reduction_ratio: float = 0.50,
    min_floor_to_p95_ratio: float = 1.25,
    abs_min_floor: float = 1.0,
) -> tuple[bool, str]:
    """Champion-Challenger shadow anti-collapse gate.

    Supports both FA-burst drift and score-scale drift (e.g., when physical guard masked raw FAs
    yet Champion's score median inflated >3x). Always enforces anti-collapse floor guard.
    """
    if not math.isfinite(float(challenger_floor)):
        return False, "reject:floor_nan"
    arr = np.asarray(challenger_cal_scores, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size < 199:
        return False, f"reject:cal_n_low({fin.size})"
    cal_p95 = float(np.quantile(fin, 0.95))
    min_safe_floor = max(float(abs_min_floor), float(min_floor_to_p95_ratio) * max(cal_p95, 0.2))
    if float(challenger_floor) < min_safe_floor:
        return False, f"reject:floor_collapse({challenger_floor:.2f}<{min_safe_floor:.2f})"

    if int(champion_recent_fa) >= int(min_champ_fa_to_replace):
        max_allowed_fa = int(math.floor(float(champion_recent_fa) * (1.0 - float(min_fa_reduction_ratio))))
        if int(challenger_shadow_fa) > max_allowed_fa:
            return False, f"reject:insufficient_fa_gain(chal={challenger_shadow_fa},champ={champion_recent_fa})"
        return True, f"promote_fa(champ={champion_recent_fa}->{challenger_shadow_fa},floor={challenger_floor:.2f},p95={cal_p95:.2f})"

    # Score-scale drift path: Champion median inflated drastically while Challenger restores scale
    if (
        "drift_median" in str(trigger_reason)
        and champion_shadow_med is not None
        and challenger_shadow_med is not None
        and math.isfinite(float(champion_shadow_med))
        and math.isfinite(float(challenger_shadow_med))
        and float(champion_shadow_med) > 4.0
        and float(challenger_shadow_med) <= 0.5 * float(champion_shadow_med)
        and int(challenger_shadow_fa) <= int(champion_recent_fa)
    ):
        return True, (
            f"promote_scale(med={champion_shadow_med:.2f}->{challenger_shadow_med:.2f},"
            f"fa={champion_recent_fa}->{challenger_shadow_fa},floor={challenger_floor:.2f})"
        )
    return False, f"reject:champion_healthy(fa={champion_recent_fa})"


# ---------------------------------------------------------------------------
# 5. Pre-Registered 7-Metric Evaluator (+ Max Consecutive FAs)
# ---------------------------------------------------------------------------


def compute_max_consecutive_fa(is_ref: np.ndarray, alarm: np.ndarray) -> int:
    best = 0
    cur = 0
    for r, a in zip(is_ref, alarm):
        if bool(r) and bool(a):
            cur += 1
            if cur > best:
                best = cur
        elif bool(r):
            cur = 0
    return int(best)


def compute_switch_first50_fa(
    recipes: Sequence[str],
    is_ref: np.ndarray,
    scorable: np.ndarray,
    alarm: np.ndarray,
) -> tuple[int, int]:
    """Count (n_switches, total_fa_in_first_50_cycles_after_each_switch)."""
    n = len(recipes)
    if n == 0:
        return 0, 0
    switches = 0
    fa_50 = 0
    in_window = 0
    prev = str(recipes[0])
    for i in range(1, n):
        cur = str(recipes[i])
        if cur != prev:
            switches += 1
            in_window = 50
            prev = cur
        if in_window > 0:
            if bool(is_ref[i]) and bool(scorable[i]) and bool(alarm[i]):
                fa_50 += 1
            in_window -= 1
    return int(switches), int(fa_50)


def summarize_v2_metrics(
    *,
    machine: str,
    cohort: str,
    arm: str,
    bundle: Mapping[str, Any],
    eval_cids: np.ndarray,
    out: Mapping[str, np.ndarray],
    anch_eval: np.ndarray,
    m0_ref_first_taus: Mapping[str, float] | None = None,
    m0_ref_fa: int | None = None,
    refit_stats: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Compute all 7 pre-registered B03-R2 metrics with raw numerators/denominators."""
    tel = bundle["tel"]
    is_leak = bundle["is_leak"][eval_cids]
    is_ref = bundle["is_ref"][eval_cids]
    ev_ids = bundle["event_ids"][eval_cids]
    recipes_eval = bundle["recipes"][eval_cids]
    starts_all = tel.starts
    starts_ev = starts_all[eval_cids]

    sc = np.asarray(out["scorable"], dtype=bool)
    al = np.asarray(out["alarm"], dtype=bool)
    thr = np.asarray(out["threshold"], dtype=np.float64)
    ms = np.asarray(out["max_score"], dtype=np.float64)
    ftau = np.asarray(out["first_tau"], dtype=np.float64)

    ref_total = int(np.sum(is_ref))
    ref_sc = int(np.sum(is_ref & sc))
    ref_fa = int(np.sum(is_ref & sc & al))
    fa_rate = round(1000.0 * ref_fa / max(ref_sc, 1), 4)
    cov_pct = round(100.0 * ref_sc / max(ref_total, 1), 2)

    uniq_evs = sorted(set(ev_ids[is_leak].tolist()))
    first_hits = 0
    ev_hits = 0
    tire_hits = int(np.sum(is_leak & al))
    leak_tires = int(np.sum(is_leak))
    first_taus_map: dict[str, float] = {}
    lead_secs: list[float] = []

    for eid in uniq_evs:
        idx = np.flatnonzero(ev_ids == eid)
        idx = idx[np.argsort(starts_ev[idx])]
        p0 = int(idx[0])
        if bool(al[p0]):
            first_hits += 1
            tau0 = float(ftau[p0])
            if math.isfinite(tau0):
                first_taus_map[eid] = tau0
                cid0 = int(eval_cids[p0])
                a0 = float(anch_eval[p0])
                if math.isfinite(a0) and cid0 + 1 < len(starts_all):
                    lead = float(starts_all[cid0 + 1]) - (a0 + tau0)
                    lead_secs.append(lead)
        if bool(np.any(al[idx])):
            ev_hits += 1

    # Paired timing delta vs M0 strictly on commonly detected first tires (positive = delayed!)
    paired_deltas: list[float] = []
    if m0_ref_first_taus is not None:
        for eid, t_cur in first_taus_map.items():
            if eid in m0_ref_first_taus and math.isfinite(m0_ref_first_taus[eid]):
                paired_deltas.append(t_cur - m0_ref_first_taus[eid])

    # Threshold tightness ratio per recipe (n>=50)
    tight_ratios: list[float] = []
    for rec in pd.unique(recipes_eval):
        rm_sc = is_ref & (recipes_eval == rec) & sc
        if int(np.sum(rm_sc)) < 50:
            continue
        p95 = float(np.nanquantile(ms[rm_sc], 0.95))
        t_med = float(np.nanmedian(thr[rm_sc]))
        if math.isfinite(p95) and math.isfinite(t_med):
            tight_ratios.append(t_med / max(p95, 0.2))

    n_sw, sw50_fa = compute_switch_first50_fa(recipes_eval, is_ref, sc, al)
    max_consec = compute_max_consecutive_fa(is_ref, sc & al)
    rs = refit_stats or {}

    row = {
        "cohort": cohort,
        "machine": machine,
        "arm": arm,
        "eval_cycles": len(eval_cids),
        "events": len(uniq_evs),
        "first_tire_hit": f"{first_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "event_hit": f"{ev_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "tire_hit": f"{tire_hits}/{leak_tires}" if leak_tires else "-",
        "ref_total": ref_total,
        "ref_scorable": ref_sc,
        "cov_pct": cov_pct,
        "ref_fa": ref_fa,
        "ref_fa_per_1000": fa_rate,
        "delta_fa_vs_m0": (ref_fa - int(m0_ref_fa)) if m0_ref_fa is not None else 0,
        "first_tau_med_s": round(float(np.median(list(first_taus_map.values()))), 1) if first_taus_map else None,
        "paired_dtau_vs_m0_s": round(float(np.median(paired_deltas)), 1) if paired_deltas else None,
        "lead_to_next_med_s": round(float(np.median(lead_secs)), 1) if lead_secs else None,
        "thr_med": round(float(np.nanmedian(thr[is_ref & sc])), 3) if ref_sc else None,
        "thr_p95_ratio_med": round(float(np.median(tight_ratios)), 2) if tight_ratios else None,
        "n_switches": n_sw,
        "switch_first50_fa": sw50_fa,
        "max_consec_fa": max_consec,
        "refit_triggered": int(rs.get("triggered", 0)),
        "refit_promoted": int(rs.get("promoted", 0)),
        "refit_rejected_shadow": int(rs.get("rejected", 0)),
    }
    return row, first_taus_map
