"""Online causal P4A leak detection and pre-depressurization operating-regime modeling.

Implements:
- Pre-depressurization context extraction (temperature level/trend and available process info,
  treating CU308 bladder pressure setpoint strictly as process context).
- Machine-isolated fit-only GMM regime recognition (allowing K = 1, BIC selection, low-density
  and sparse-cluster fallback to the machine global baseline, review-only unfamiliar regime flag).
- Online sample-by-sample P4A scoring triggered strictly by new fresh temperature observations,
  progress-binned and dimension-unified via fit reference distributions, using one-sided
  positive-cone shrinkage Mahalanobis distance.
- Non-assimilating bounded recent operating-condition tracking with score-then-update semantics,
  label-free frozen-baseline admission gating, and pending-verification candidate regime registry.
- Whole-cycle calibration on independent cal covering all detection timestamps and branches,
  plus separate joint calibration with dual_p4's early curing detector.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from capsule_leak_pred.models.dual_p4 import (
    BranchDecision,
    CausalCycleTrace,
    FreshSample,
    NominalTimingParams,
    _confirm_fresh_sample_scores,
    _zoh_with_ttl,
    calibrate_order_stat_threshold,
    fit_early_reference,
    score_early_branch,
)
from capsule_leak_pred.models.p4a_md import (
    CANDIDATE_SPECS,
    P4ACycleRecord,
    P4ADecision,
    P4ATrajectoryReference,
    ShrinkageMDModel,
    _deduplicate_ascending_samples,
    _lookup_p4a_curve,
    extract_p4a_cycle_record,
    fit_and_calibrate_p4a_detector,
    fit_p4a_trajectory_reference,
    fit_shrinkage_md,
    score_p4a_detector,
    score_shrinkage_md,
    solve_positive_cone_md,
)

LOGGER = logging.getLogger(__name__)

GROUP_SPECS: tuple[tuple[str, str], ...] = (
    ("A", "A_p4a_end_2d"),
    ("B", "B_online_2d"),
    ("C", "C_online_adaptive_dim"),
    ("D", "D_online_gmm_2d"),
    ("E", "E_online_recent_2d"),
    ("F", "F_online_full"),
)


@dataclass(frozen=True)
class PreDepressContext:
    """Strictly pre-depressurization (t <= t_dep) operating-condition context for one cycle."""

    values: dict[str, float]
    proxy_is_setpoint: bool


@dataclass(frozen=True)
class OnlineP4ACycleRecord:
    """Causal online P4A record paired with retrospective end-of-P4A record for Group A/reporting."""

    cycle_idx: int
    t_cure_start: float
    depress_detected: bool
    t_depress_start: float | None
    depress_rel_s: float | None
    t_bump_tau: int | None
    p4a_confirmed: bool
    p4a_duration_s: float | None
    t_p4a_end_reported: float | None
    t_pre_temp_c: float
    t_pre_age_s: float
    pre30_fresh_n: int
    t_pre_used_fallback: bool
    context: PreDepressContext
    online_p4a_samples: tuple[FreshSample, ...]
    p4a_end_record: P4ACycleRecord
    t_online_done: float | None
    b_p4b_intrusion_count: int
    unscorable_online_reason: str


@dataclass(frozen=True)
class RegimeAssignment:
    """Result of pre-depressurization operating-regime recognition."""

    cluster_id: int | None
    used_global_fallback: bool
    regime_unknown: bool
    log_density: float
    max_posterior: float
    reason: str
    ctx_std: tuple[float, ...]


@dataclass(frozen=True)
class OnlineStepResult:
    """Per-fresh-sample causal update output inside P4A."""

    step_idx: int
    sample: FreshSample
    n_samples_so_far: int
    progress_bin: int
    dim_used: str
    fallback_used: bool
    local_unified_score: float
    global_unified_score: float
    strong_score: float
    persist_score: float
    global_strong_score: float
    combined_step_score: float
    trigger_branch: str


@dataclass(frozen=True)
class OnlineP4ADecision:
    """Whole-cycle decision emitted by one online or baseline P4A group (or joint with early)."""

    group: str
    method: str
    scorable: bool
    alarm: bool
    first_alarm_t_sec: float | None
    first_alarm_rel_cure_s: float | None
    first_alarm_rel_dep_s: float | None
    sec_before_p4a_end: float | None
    trigger_phase: str
    trigger_signal: str
    cycle_score: float
    threshold: float | None
    n_p4a_samples: int
    samples_until_alarm: int | None
    regime_cluster: int | None
    regime_unknown: bool
    regime_fallback: bool
    regime_reason: str
    regime_log_density: float
    unconfirmed_weak_signal: bool
    review_flag: bool
    review_reasons: str
    recent_shift_applied: bool
    recent_history_used_n: int
    frozen_global_cycle_score: float
    miss_or_unscorable_reason: str
    step_results: tuple[OnlineStepResult, ...] = ()


@dataclass(frozen=True)
class PendingRegimeRecord:
    """Registered unfamiliar or anomalous operating-condition streak awaiting manual verification."""

    pending_id: int
    start_cycle_idx: int
    end_cycle_idx: int
    start_t_sec: float
    end_t_sec: float
    n_cycles: int
    trigger_reason: str
    mean_t_pre_c: float
    mean_depress_rel_s: float
    auto_promoted: bool = False
    requires_process_change_record: bool = True
    requires_independent_leak_check: bool = True
    status: str = "pending_verification"


def _fast_pos_cone_md_single(
    z_vec: np.ndarray,
    cov: np.ndarray,
    prec: np.ndarray,
    signs: np.ndarray,
    cfg: Mapping[str, Any],
) -> float:
    """Compute exact one-sided positive-cone Mahalanobis distance for a single standardized vector."""
    p = len(z_vec)
    if p == 1:
        s0 = int(signs[0])
        c0 = float(cov[0, 0])
        scale = 1.0 / math.sqrt(c0) if c0 > 0.0 else 0.0
        if s0 > 0:
            return max(0.0, float(z_vec[0])) * scale
        if s0 < 0:
            return max(0.0, -float(z_vec[0])) * scale
        return abs(float(z_vec[0])) * scale

    if p == 2 and int(signs[0]) > 0 and int(signs[1]) > 0:
        w0 = float(prec[0, 0] * z_vec[0] + prec[0, 1] * z_vec[1])
        w1 = float(prec[1, 0] * z_vec[0] + prec[1, 1] * z_vec[1])
        if w0 >= 0.0 and w1 >= 0.0:
            d2 = max(0.0, float(w0 * z_vec[0] + w1 * z_vec[1]))
            return math.sqrt(d2)
        c00 = float(cov[0, 0])
        c11 = float(cov[1, 1])
        d0 = max(0.0, float(z_vec[0])) / math.sqrt(c00) if c00 > 0.0 else 0.0
        d1 = max(0.0, float(z_vec[1])) / math.sqrt(c11) if c11 > 0.0 else 0.0
        return max(d0, d1)

    mcfg = cfg["md_model"]
    out = solve_positive_cone_md(
        z_vec.reshape(1, -1),
        cov,
        signs,
        max_iter=int(mcfg["cone_max_iter"]),
        tol=float(mcfg["cone_tol"]),
    )
    return float(out[0])


def fit_online_p4a_cap_tau(
    fit_p4a_records: Sequence[P4ACycleRecord],
    cfg: Mapping[str, Any],
) -> float:
    """Estimate causal online P4A upper duration cap strictly from fit confirmed P4A durations."""
    ocfg = cfg["online_p4a"]
    q_cap = float(ocfg["online_p4a_cap_quantile"])
    min_cap = float(ocfg["online_p4a_min_cap_tau_sec"])
    max_cap = float(ocfg["online_p4a_max_tau_sec"])
    durs = [
        float(r.p4a_duration_s)
        for r in fit_p4a_records
        if r.p4a_confirmed and r.p4a_duration_s is not None and math.isfinite(float(r.p4a_duration_s))
    ]
    if not durs:
        return max_cap
    est = float(np.quantile(np.asarray(durs, dtype=np.float64), q_cap))
    return float(min(max_cap, max(min_cap, est)))


def extract_pre_depress_context(
    trace: CausalCycleTrace,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    *,
    proxy_is_setpoint: bool,
    cfg: Mapping[str, Any],
) -> PreDepressContext:
    """Extract operating-condition features strictly from data at or before t_depress_start."""
    ccfg = cfg["online_p4a"]["context"]
    feat_names = [str(x) for x in ccfg["feature_names"]]
    vals: dict[str, float] = {fn: float("nan") for fn in feat_names}

    if not trace.depress_detected or trace.t_depress_start is None or trace.depress_rel_s is None:
        return PreDepressContext(values=vals, proxy_is_setpoint=proxy_is_setpoint)

    t_dep = float(trace.t_depress_start)
    t_start = float(trace.t_cure_start)
    det = cfg["detector"]
    max_hold = float(det["max_hold_sec"])
    proxy_hold = float(det["proxy_max_hold_sec"])
    min_slope_dt = float(cfg["p4a_features"]["min_slope_dt_sec"])

    if "t_pre_temp_c" in vals:
        vals["t_pre_temp_c"] = float(trace.t_pre_temp_c)
    if "depress_rel_s" in vals:
        vals["depress_rel_s"] = float(trace.depress_rel_s)

    if "pre_temp_slope_c_per_min" in vals:
        trend_win = float(ccfg["pre_trend_window_sec"])
        min_span = float(ccfg["pre_trend_min_span_sec"])
        lo_t = max(t_start, t_dep - trend_win)
        lo_i = int(np.searchsorted(temp_t, lo_t, side="left"))
        hi_i = int(np.searchsorted(temp_t, t_dep, side="right"))
        ts = temp_t[lo_i:hi_i]
        vs = temp_v[lo_i:hi_i]
        fin = np.isfinite(ts) & np.isfinite(vs)
        ts = ts[fin]
        vs = vs[fin]
        if len(ts) < 2 or float(ts[-1] - ts[0]) < min_span:
            # Widen strictly inside [t_start + 0.5*(t_dep - t_start), t_dep] if late window is sparse.
            lo_wide = t_start + 0.5 * max(0.0, t_dep - t_start)
            lo_i = int(np.searchsorted(temp_t, lo_wide, side="left"))
            ts = temp_t[lo_i:hi_i]
            vs = temp_v[lo_i:hi_i]
            fin = np.isfinite(ts) & np.isfinite(vs)
            ts = ts[fin]
            vs = vs[fin]
        if len(ts) >= 2 and float(ts[-1] - ts[0]) >= min_span:
            # Deduplicate ascending timestamps strictly <= t_dep.
            dedup_t: list[float] = []
            dedup_v: list[float] = []
            for tt, vv in zip(ts.tolist(), vs.tolist(), strict=True):
                if dedup_t and abs(tt - dedup_t[-1]) <= 1e-12:
                    dedup_v[-1] = vv
                else:
                    dedup_t.append(tt)
                    dedup_v.append(vv)
            if len(dedup_t) >= 2 and (dedup_t[-1] - dedup_t[0]) >= min_span:
                slopes: list[float] = []
                for i in range(len(dedup_t)):
                    for j in range(i + 1, len(dedup_t)):
                        dt = dedup_t[j] - dedup_t[i]
                        if dt >= min_slope_dt:
                            slopes.append((dedup_v[j] - dedup_v[i]) / dt * 60.0)
                if slopes:
                    vals["pre_temp_slope_c_per_min"] = float(np.median(slopes))

    proc_start = max(t_start, t_dep + float(ccfg["pre_proc_start_offset_s"]))
    proc_end = max(proc_start, t_dep + float(ccfg["pre_proc_end_offset_s"]))
    proc_step = max(1.0, float(ccfg["pre_proc_step_s"]))
    proc_ticks = np.arange(proc_start, proc_end + 1e-9, proc_step, dtype=np.float64)
    if len(proc_ticks) == 0:
        proc_ticks = np.array([min(t_dep, proc_start)], dtype=np.float64)
    proc_ticks = proc_ticks[proc_ticks <= t_dep]

    if "pre_pressure_mid_bar" in vals and len(proc_ticks) > 0:
        p_mid, p_ok = _zoh_with_ttl(proxy_t, proxy_v, proc_ticks, proxy_hold)
        if np.any(p_ok):
            vals["pre_pressure_mid_bar"] = float(np.median(p_mid[p_ok]))

    if "pre_valve_mean_pct" in vals and len(proc_ticks) > 0:
        v_mid, v_ok = _zoh_with_ttl(valve_t, valve_v, proc_ticks, max_hold)
        if np.any(v_ok):
            vals["pre_valve_mean_pct"] = float(np.mean(v_mid[v_ok]))

    if "pre_pressure_high_bar" in vals:
        hi_end = max(t_start, t_dep + float(ccfg["pre_high_end_offset_s"]))
        hi_ticks = np.arange(t_start, hi_end + 1e-9, proc_step, dtype=np.float64)
        hi_ticks = hi_ticks[hi_ticks <= t_dep]
        if len(hi_ticks) > 0:
            p_hi, ph_ok = _zoh_with_ttl(proxy_t, proxy_v, hi_ticks, proxy_hold)
            if np.any(ph_ok):
                vals["pre_pressure_high_bar"] = float(
                    np.percentile(p_hi[ph_ok], float(ccfg["pre_high_percentile"]))
                )

    return PreDepressContext(values=vals, proxy_is_setpoint=proxy_is_setpoint)


def extract_online_p4a_record(
    trace: CausalCycleTrace,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    valve_t: np.ndarray,
    valve_v: np.ndarray,
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    *,
    proxy_is_setpoint: bool,
    online_p4a_cap_tau_s: float,
    cfg: Mapping[str, Any],
) -> OnlineP4ACycleRecord:
    """Build strictly causal online P4A sample record paired with end-of-P4A record.

    Online sample acceptance uses only causal state at floor(tau) == "P4A" and
    tau <= online_p4a_cap_tau_s, never depending on future unload-bump confirmation
    or final phase duration.
    """
    p4a_end_rec = extract_p4a_cycle_record(trace, temp_t, temp_v, cfg)
    ctx = extract_pre_depress_context(
        trace,
        temp_t,
        temp_v,
        valve_t,
        valve_v,
        proxy_t,
        proxy_v,
        proxy_is_setpoint=proxy_is_setpoint,
        cfg=cfg,
    )

    if not trace.depress_detected or trace.t_depress_start is None or trace.depress_rel_s is None:
        return OnlineP4ACycleRecord(
            cycle_idx=int(trace.cycle_idx),
            t_cure_start=float(trace.t_cure_start),
            depress_detected=False,
            t_depress_start=None,
            depress_rel_s=None,
            t_bump_tau=None,
            p4a_confirmed=False,
            p4a_duration_s=None,
            t_p4a_end_reported=None,
            t_pre_temp_c=float("nan"),
            t_pre_age_s=float("inf"),
            pre30_fresh_n=0,
            t_pre_used_fallback=False,
            context=ctx,
            online_p4a_samples=(),
            p4a_end_record=p4a_end_rec,
            t_online_done=None,
            b_p4b_intrusion_count=0,
            unscorable_online_reason="depress_start_not_detected",
        )

    t_dep = float(trace.t_depress_start)
    phases = trace.tail_phase_by_tau
    n_phases = len(phases)

    raw_online: list[FreshSample] = []
    for s in trace.tail_samples:
        if not (math.isfinite(s.t_sec) and math.isfinite(s.rel_s) and math.isfinite(s.val)):
            continue
        if s.rel_s < 0.0 or s.rel_s > float(online_p4a_cap_tau_s) + 1e-12:
            continue
        tau_idx = int(math.floor(s.rel_s))
        if tau_idx < 0 or tau_idx >= n_phases:
            continue
        if phases[tau_idx] != "P4A":
            continue
        raw_online.append(s)

    online_samples = _deduplicate_ascending_samples(raw_online)
    intrusions = sum(
        1 for s in online_samples if trace.t_bump_tau is not None and s.rel_s >= float(trace.t_bump_tau)
    )

    # Causal completion timestamp of online P4A window for prior-history ordering only.
    first_non_p4a = next((i for i, ph in enumerate(phases) if ph != "P4A"), None)
    if first_non_p4a is not None:
        done_tau = min(float(first_non_p4a), float(online_p4a_cap_tau_s))
    else:
        done_tau = min(float(max(0, n_phases - 1)), float(online_p4a_cap_tau_s))
    t_done = t_dep + done_tau
    if online_samples:
        t_done = max(t_done, float(online_samples[-1].t_sec))

    t_pre = float(trace.t_pre_temp_c)
    if not math.isfinite(t_pre):
        unsc_reason = "missing_t_pre"
    elif len(online_samples) == 0:
        unsc_reason = "zero_p4a_fresh_samples"
    else:
        unsc_reason = ""

    return OnlineP4ACycleRecord(
        cycle_idx=int(trace.cycle_idx),
        t_cure_start=float(trace.t_cure_start),
        depress_detected=True,
        t_depress_start=t_dep,
        depress_rel_s=float(trace.depress_rel_s),
        t_bump_tau=trace.t_bump_tau,
        p4a_confirmed=p4a_end_rec.p4a_confirmed,
        p4a_duration_s=p4a_end_rec.p4a_duration_s,
        t_p4a_end_reported=p4a_end_rec.t_p4a_confirm,
        t_pre_temp_c=t_pre,
        t_pre_age_s=float(trace.t_pre_age_s),
        pre30_fresh_n=int(p4a_end_rec.pre30_fresh_n),
        t_pre_used_fallback=bool(p4a_end_rec.t_pre_used_fallback),
        context=ctx,
        online_p4a_samples=online_samples,
        p4a_end_record=p4a_end_rec,
        t_online_done=t_done,
        b_p4b_intrusion_count=int(intrusions),
        unscorable_online_reason=unsc_reason,
    )


def progress_bin_index(tau_s: float, bins: Sequence[Sequence[float]]) -> int:
    """Map causal elapsed depressurization time tau_s into a fixed progress bin index."""
    if not bins:
        return 0
    for idx, bounds in enumerate(bins):
        lo = float(bounds[0])
        hi = float(bounds[1])
        if idx == len(bins) - 1:
            if tau_s >= lo:
                return idx
        elif lo <= tau_s < hi:
            return idx
    return 0 if tau_s < float(bins[0][0]) else len(bins) - 1


def compute_prefix_features(
    prefix_samples: Sequence[FreshSample],
    t_pre_temp_c: float,
    traj_ref: P4ATrajectoryReference,
    feature_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute online prefix P4A features strictly from observed fresh samples up to now."""
    fcfg = cfg["p4a_features"]
    ocfg = cfg["online_p4a"]
    min_slope_dt = float(fcfg["min_slope_dt_sec"])
    min_span = float(ocfg["expanded_min_span_sec"])

    vals: dict[str, float] = {fn: float("nan") for fn in feature_names}
    if not math.isfinite(t_pre_temp_c) or not prefix_samples:
        return np.array([vals[fn] for fn in feature_names], dtype=np.float64)

    samples = _deduplicate_ascending_samples(prefix_samples)
    m = len(samples)
    if m == 0:
        return np.array([vals[fn] for fn in feature_names], dtype=np.float64)

    ts = np.array([float(s.t_sec) for s in samples], dtype=np.float64)
    taus = np.array([float(s.rel_s) for s in samples], dtype=np.float64)
    temps = np.array([float(s.val) for s in samples], dtype=np.float64)
    deltas = temps - float(t_pre_temp_c)

    if "mean_rise_c" in vals:
        vals["mean_rise_c"] = float(np.mean(deltas))
    if "max_rise_c" in vals:
        vals["max_rise_c"] = float(np.max(deltas))
    if "net_rise_c" in vals:
        vals["net_rise_c"] = float(deltas[-1])
    if "traj_delta_dev_max_c" in vals:
        res = [
            float(deltas[k])
            - _lookup_p4a_curve(
                float(taus[k]),
                traj_ref.delta_median_curve,
                traj_ref.min_supported_tau,
                traj_ref.max_supported_tau,
            )
            for k in range(m)
        ]
        vals["traj_delta_dev_max_c"] = float(np.max(res)) if all(math.isfinite(v) for v in res) else float("nan")

    span_s = float(ts[-1] - ts[0]) if m >= 2 else 0.0
    if m >= 2 and span_s >= min_span:
        if "p4a_internal_delta_c" in vals:
            vals["p4a_internal_delta_c"] = float(temps[-1] - temps[0])
        if "robust_slope_c_per_s" in vals:
            pair_slopes: list[float] = []
            for i in range(m):
                for j in range(i + 1, m):
                    dt = float(ts[j] - ts[i])
                    if dt >= min_slope_dt:
                        pair_slopes.append(float((temps[j] - temps[i]) / dt))
            if pair_slopes:
                vals["robust_slope_c_per_s"] = float(np.median(pair_slopes))
        if "persist_second_rise_c" in vals:
            sorted_desc = np.sort(deltas)[::-1]
            vals["persist_second_rise_c"] = float(sorted_desc[1])

    return np.array([vals[fn] for fn in feature_names], dtype=np.float64)


def _kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic k-means++ centroid initialization for EM Gaussian mixture."""
    n, d = x.shape
    centers = np.empty((k, d), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    min_dist2 = np.sum((x - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(np.sum(min_dist2))
        if total <= 1e-12 or not math.isfinite(total):
            idx = int(rng.integers(0, n))
        else:
            probs = min_dist2 / total
            idx = int(rng.choice(n, p=probs))
        centers[c] = x[idx]
        d2 = np.sum((x - centers[c]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)
    return centers


def _gaussian_log_prob_matrix(
    x: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    reg_covar: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted log-density per component and total log-density per row."""
    n, d = x.shape
    k = len(weights)
    weighted_log_prob = np.empty((n, k), dtype=np.float64)
    const = -0.5 * d * math.log(2.0 * math.pi)
    eye = np.eye(d, dtype=np.float64)

    for c in range(k):
        cov = 0.5 * (covs[c] + covs[c].T)
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            chol = np.linalg.cholesky(cov + reg_covar * eye)
        log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
        diff = (x - means[c]).T
        sol = np.linalg.solve(chol, diff)
        maha2 = np.sum(sol * sol, axis=0)
        lw = math.log(max(float(weights[c]), 1e-12))
        weighted_log_prob[:, c] = lw + const - 0.5 * log_det - 0.5 * maha2

    max_lp = np.max(weighted_log_prob, axis=1, keepdims=True)
    log_dens = max_lp[:, 0] + np.log(np.sum(np.exp(weighted_log_prob - max_lp), axis=1))
    return weighted_log_prob, log_dens


def _fit_single_gmm_em(
    x: np.ndarray,
    k: int,
    *,
    reg_covar: float,
    n_init: int,
    max_iter: int,
    tol: float,
    seed: int,
) -> dict[str, Any]:
    """Fit a regularized full-covariance Gaussian Mixture Model via EM."""
    n, d = x.shape
    eye = np.eye(d, dtype=np.float64)

    if k == 1:
        mean = np.mean(x, axis=0)
        diff = x - mean
        cov = (diff.T @ diff) / float(max(1, n)) + reg_covar * eye
        cov = 0.5 * (cov + cov.T)
        weights = np.array([1.0], dtype=np.float64)
        means = mean.reshape(1, d)
        covs = cov.reshape(1, d, d)
        wlp, log_dens = _gaussian_log_prob_matrix(x, weights, means, covs, reg_covar)
        ll = float(np.sum(log_dens))
        n_params = d + (d * (d + 1)) // 2
        bic = -2.0 * ll + float(n_params) * math.log(float(n))
        return {
            "k": 1,
            "weights": weights,
            "means": means,
            "covs": covs,
            "log_likelihood": ll,
            "bic": bic,
            "log_densities": log_dens,
            "resp": np.ones((n, 1), dtype=np.float64),
        }

    rng = np.random.default_rng(seed + 97 * k)
    best_res: dict[str, Any] | None = None
    emp_cov = (x - np.mean(x, axis=0)).T @ (x - np.mean(x, axis=0)) / float(max(1, n)) + reg_covar * eye

    for _ in range(max(1, n_init)):
        means = _kmeans_pp_init(x, k, rng)
        weights = np.full(k, 1.0 / float(k), dtype=np.float64)
        covs = np.repeat(emp_cov.reshape(1, d, d), k, axis=0)

        prev_ll = float("-inf")
        wlp = np.zeros((n, k), dtype=np.float64)
        log_dens = np.zeros(n, dtype=np.float64)
        for _ in range(max_iter):
            wlp, log_dens = _gaussian_log_prob_matrix(x, weights, means, covs, reg_covar)
            ll = float(np.sum(log_dens))
            resp = np.exp(wlp - log_dens[:, None])
            nk = np.sum(resp, axis=0)
            if np.any(nk < 1e-6):
                break
            weights = nk / float(n)
            means = (resp.T @ x) / nk[:, None]
            new_covs = np.empty((k, d, d), dtype=np.float64)
            for c in range(k):
                diff = x - means[c]
                weighted_diff = diff * resp[:, c : c + 1]
                cov_c = (weighted_diff.T @ diff) / float(nk[c]) + reg_covar * eye
                new_covs[c] = 0.5 * (cov_c + cov_c.T)
            covs = new_covs
            if abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
                break
            prev_ll = ll

        wlp, log_dens = _gaussian_log_prob_matrix(x, weights, means, covs, reg_covar)
        ll = float(np.sum(log_dens))
        resp = np.exp(wlp - log_dens[:, None])
        n_params = (k - 1) + k * d + k * (d * (d + 1)) // 2
        bic = -2.0 * ll + float(n_params) * math.log(float(n))
        if best_res is None or ll > best_res["log_likelihood"]:
            best_res = {
                "k": k,
                "weights": weights,
                "means": means,
                "covs": covs,
                "log_likelihood": ll,
                "bic": bic,
                "log_densities": log_dens,
                "resp": resp,
            }

    assert best_res is not None
    # Deterministic cluster ordering by descending weight, then first mean coordinate.
    order = sorted(
        range(k),
        key=lambda c: (-float(best_res["weights"][c]), float(best_res["means"][c, 0])),
    )
    best_res["weights"] = best_res["weights"][order]
    best_res["means"] = best_res["means"][order]
    best_res["covs"] = best_res["covs"][order]
    best_res["resp"] = best_res["resp"][:, order]
    return best_res


def fit_context_gmm(
    fit_records: Sequence[OnlineP4ACycleRecord],
    cfg: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Fit per-machine pre-depressurization GMM strictly on fit records (K >= 1, BIC selection)."""
    ccfg = cfg["online_p4a"]["context"]
    all_feats = [str(x) for x in ccfg["feature_names"]]
    min_std = float(ccfg["min_feature_std"])
    min_cov = float(ccfg["min_fit_coverage"])
    rel_tol = float(ccfg["const_guard_rel_tol"])
    abs_tols = dict(ccfg["const_guard_abs_tol"])
    max_k = int(ccfg["gmm_max_components"])
    min_cl_n = int(ccfg["gmm_min_cluster_samples"])
    min_cl_frac = float(ccfg["gmm_min_cluster_frac"])
    min_cl_p4a = int(ccfg["gmm_min_cluster_p4a_cycles"])
    reg_covar = float(ccfg["gmm_reg_covar"])
    n_init = int(ccfg["gmm_n_init"])
    max_iter = int(ccfg["gmm_max_iter"])
    tol = float(ccfg["gmm_tol"])
    bic_margin = float(ccfg["gmm_bic_min_improvement"])
    ld_q = float(ccfg["log_density_quantile"])

    dep_recs = [r for r in fit_records if r.depress_detected]
    n_dep = len(dep_recs)
    if n_dep < 5:
        raise ValueError(f"Insufficient fit depressurized cycles ({n_dep}) to fit context GMM")

    active_feats: list[str] = []
    const_guards: dict[str, dict[str, float]] = {}
    dropped_feats: dict[str, str] = {}

    for fn in all_feats:
        col = np.array([float(r.context.values.get(fn, float("nan"))) for r in dep_recs], dtype=np.float64)
        fin = col[np.isfinite(col)]
        cov = float(len(fin)) / float(n_dep)
        if cov < min_cov or len(fin) < 5:
            dropped_feats[fn] = f"low_fit_coverage_{cov:.3f}"
            continue
        sd = float(np.std(fin, ddof=1))
        med = float(np.median(fin))
        if not math.isfinite(sd) or sd <= min_std:
            tol_val = max(float(abs_tols.get(fn, 1.0)), rel_tol * abs(med))
            const_guards[fn] = {"median": med, "tol": tol_val}
        else:
            active_feats.append(fn)

    if not active_feats:
        return {
            "active_features": [],
            "constant_guards": const_guards,
            "dropped_features": dropped_feats,
            "feature_mean": [],
            "feature_std": [],
            "selected_k": 1,
            "weights": [1.0],
            "means": [],
            "covs": [],
            "reg_covar": reg_covar,
            "log_density_threshold": float("-inf"),
            "fit_valid_n": int(n_dep),
            "bic_table": [],
            "cluster_fit_counts": {"0": int(n_dep)},
        }

    raw_mat = np.array(
        [[float(r.context.values.get(fn, float("nan"))) for fn in active_feats] for r in dep_recs],
        dtype=np.float64,
    )
    valid_mask = np.all(np.isfinite(raw_mat), axis=1)
    x_raw = raw_mat[valid_mask]
    p4a_ok_flags = np.array(
        [
            bool(r.p4a_confirmed and r.unscorable_online_reason == "" and len(r.online_p4a_samples) >= 1)
            for r, keep in zip(dep_recs, valid_mask.tolist(), strict=True)
            if keep
        ],
        dtype=bool,
    )
    n_valid = len(x_raw)
    if n_valid < 5:
        raise ValueError(f"Insufficient finite context rows ({n_valid}) to fit context GMM")

    mean = np.mean(x_raw, axis=0)
    std = np.std(x_raw, axis=0, ddof=1)
    std = np.where(std > min_std, std, 1.0)
    z = (x_raw - mean) / std

    eff_min_cl = max(min_cl_n, int(round(min_cl_frac * n_valid)))
    bic_table: list[dict[str, Any]] = []
    candidates_fitted: dict[int, dict[str, Any]] = {}

    for k in range(1, max_k + 1):
        if k > 1 and n_valid < k * eff_min_cl:
            bic_table.append(
                {
                    "k": k,
                    "valid": False,
                    "reason": f"n_valid_{n_valid}_lt_{k * eff_min_cl}",
                    "bic": None,
                    "log_likelihood": None,
                    "min_cluster_n": 0,
                    "min_cluster_p4a_n": 0,
                }
            )
            continue
        fit_k = _fit_single_gmm_em(
            z,
            k,
            reg_covar=reg_covar,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            seed=seed,
        )
        labels = np.argmax(fit_k["resp"], axis=1)
        cl_counts = [int(np.sum(labels == c)) for c in range(k)]
        cl_p4a = [int(np.sum((labels == c) & p4a_ok_flags)) for c in range(k)]
        min_c = min(cl_counts)
        min_p = min(cl_p4a)
        valid_k = (k == 1) or (min_c >= eff_min_cl and min_p >= min_cl_p4a)
        reason = "ok" if valid_k else f"small_cluster_n={min_c}_p4a={min_p}"
        bic_table.append(
            {
                "k": k,
                "valid": bool(valid_k),
                "reason": reason,
                "bic": round(float(fit_k["bic"]), 4),
                "log_likelihood": round(float(fit_k["log_likelihood"]), 4),
                "min_cluster_n": int(min_c),
                "min_cluster_p4a_n": int(min_p),
            }
        )
        if valid_k:
            candidates_fitted[k] = fit_k

    # Choose K=1 unless a larger valid K lowers BIC by at least bic_margin.
    selected_k = 1
    best_bic = float(candidates_fitted[1]["bic"])
    for k in sorted(candidates_fitted.keys()):
        if k == 1:
            continue
        bic_k = float(candidates_fitted[k]["bic"])
        if bic_k <= best_bic - bic_margin:
            selected_k = k
            best_bic = bic_k

    chosen = candidates_fitted[selected_k]
    fit_ld = chosen["log_densities"]
    ld_thr = float(np.quantile(fit_ld, ld_q))
    chosen_labels = np.argmax(chosen["resp"], axis=1)
    cl_fit_counts = {str(c): int(np.sum(chosen_labels == c)) for c in range(selected_k)}

    return {
        "active_features": list(active_feats),
        "constant_guards": const_guards,
        "dropped_features": dropped_feats,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "selected_k": int(selected_k),
        "weights": chosen["weights"].tolist(),
        "means": chosen["means"].tolist(),
        "covs": chosen["covs"].tolist(),
        "reg_covar": float(reg_covar),
        "log_density_threshold": float(ld_thr),
        "fit_valid_n": int(n_valid),
        "bic_table": bic_table,
        "cluster_fit_counts": cl_fit_counts,
    }


def assign_context_regime(
    ctx: PreDepressContext,
    gmm_model: Mapping[str, Any],
    cluster_valid_flags: Mapping[int, bool] | None = None,
) -> RegimeAssignment:
    """Assign pre-depressurization context to a known GMM cluster or unfamiliar fallback."""
    const_guards = gmm_model["constant_guards"]
    for fn, spec in const_guards.items():
        val = float(ctx.values.get(fn, float("nan")))
        if not math.isfinite(val):
            return RegimeAssignment(
                cluster_id=None,
                used_global_fallback=True,
                regime_unknown=True,
                log_density=float("nan"),
                max_posterior=float("nan"),
                reason=f"missing_const_context:{fn}",
                ctx_std=(),
            )
        if abs(val - float(spec["median"])) > float(spec["tol"]):
            return RegimeAssignment(
                cluster_id=None,
                used_global_fallback=True,
                regime_unknown=True,
                log_density=float("nan"),
                max_posterior=float("nan"),
                reason=f"process_param_shift:{fn}",
                ctx_std=(),
            )

    active_feats = list(gmm_model["active_features"])
    if not active_feats:
        return RegimeAssignment(
            cluster_id=0,
            used_global_fallback=False,
            regime_unknown=False,
            log_density=0.0,
            max_posterior=1.0,
            reason="single_global_no_varying_context",
            ctx_std=(),
        )

    raw_vals: list[float] = []
    for fn in active_feats:
        v = float(ctx.values.get(fn, float("nan")))
        if not math.isfinite(v):
            return RegimeAssignment(
                cluster_id=None,
                used_global_fallback=True,
                regime_unknown=True,
                log_density=float("nan"),
                max_posterior=float("nan"),
                reason=f"missing_context:{fn}",
                ctx_std=(),
            )
        raw_vals.append(v)

    mean = np.asarray(gmm_model["feature_mean"], dtype=np.float64)
    std = np.asarray(gmm_model["feature_std"], dtype=np.float64)
    z = (np.asarray(raw_vals, dtype=np.float64) - mean) / std
    ctx_std_tuple = tuple(float(v) for v in z.tolist())

    weights = np.asarray(gmm_model["weights"], dtype=np.float64)
    means = np.asarray(gmm_model["means"], dtype=np.float64)
    covs = np.asarray(gmm_model["covs"], dtype=np.float64)
    reg_covar = float(gmm_model["reg_covar"])
    ld_thr = float(gmm_model["log_density_threshold"])

    wlp, log_dens_arr = _gaussian_log_prob_matrix(z.reshape(1, -1), weights, means, covs, reg_covar)
    log_dens = float(log_dens_arr[0])
    resp = np.exp(wlp[0] - log_dens)
    best_c = int(np.argmax(resp))
    max_post = float(resp[best_c])

    if not math.isfinite(log_dens) or log_dens < ld_thr:
        return RegimeAssignment(
            cluster_id=None,
            used_global_fallback=True,
            regime_unknown=True,
            log_density=log_dens,
            max_posterior=max_post,
            reason="low_gmm_density",
            ctx_std=ctx_std_tuple,
        )

    if cluster_valid_flags is not None and not cluster_valid_flags.get(best_c, False):
        return RegimeAssignment(
            cluster_id=None,
            used_global_fallback=True,
            regime_unknown=True,
            log_density=log_dens,
            max_posterior=max_post,
            reason=f"sparse_cluster_fallback:c{best_c}",
            ctx_std=ctx_std_tuple,
        )

    return RegimeAssignment(
        cluster_id=best_c,
        used_global_fallback=False,
        regime_unknown=False,
        log_density=log_dens,
        max_posterior=max_post,
        reason="known_cluster",
        ctx_std=ctx_std_tuple,
    )


def _max_pair_abs_corr(x: np.ndarray) -> float:
    """Compute maximum off-diagonal absolute Pearson correlation across columns."""
    p = x.shape[1]
    if p <= 1 or len(x) < 5:
        return 0.0
    corr = np.corrcoef(x, rowvar=False)
    max_r = 0.0
    for i in range(p):
        for j in range(i + 1, p):
            val = abs(float(corr[i, j]))
            if math.isfinite(val) and val > max_r:
                max_r = val
    return max_r


def _fit_one_md_bucket(
    x_rows: np.ndarray,
    feature_names: Sequence[str],
    cfg: Mapping[str, Any],
    *,
    min_samples: int,
    enforce_redundancy: bool,
) -> dict[str, Any] | None:
    """Fit one progress/dim shrinkage MD bucket and its fit-only unified score normalizer."""
    ocfg = cfg["online_p4a"]
    arr = np.asarray(x_rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_names):
        return None
    valid = np.all(np.isfinite(arr), axis=1)
    x_ok = arr[valid]
    if len(x_ok) < min_samples:
        return None
    if enforce_redundancy and len(feature_names) >= 3:
        if _max_pair_abs_corr(x_ok) > float(ocfg["expanded_max_pair_abs_corr"]):
            return None
    try:
        model = fit_shrinkage_md(x_ok, feature_names, cfg)
    except ValueError:
        return None
    if enforce_redundancy and len(feature_names) >= 3:
        if model.cond_number > float(ocfg["expanded_max_cond_number"]):
            return None

    raw_scores, _, _ = score_shrinkage_md(x_ok, model, cfg, direction_mode="pos_rise")
    fin = raw_scores[np.isfinite(raw_scores)]
    if len(fin) == 0:
        return None
    q_norm = float(ocfg["score_norm_quantile"])
    floor = float(ocfg["score_norm_floor"])
    norm_scale = max(float(np.quantile(fin, q_norm)), floor)
    return {
        "md_model": model.to_dict(),
        "norm_scale": float(norm_scale),
        "fit_n": int(len(x_ok)),
    }


def fit_progress_md_bank(
    fit_records: Sequence[OnlineP4ACycleRecord],
    traj_ref: P4ATrajectoryReference,
    cfg: Mapping[str, Any],
    *,
    include_expanded_dims: bool,
    recent_shifts_by_idx_step: Mapping[tuple[int, int], np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Fit progress-binned and dimension-specific one-sided shrinkage MD buckets on fit records."""
    ocfg = cfg["online_p4a"]
    bins = [list(b) for b in ocfg["progress_bins_sec"]]
    base_2d = [str(x) for x in ocfg["base_2d_features"]]
    exp_3d = [str(x) for x in ocfg["expanded_3d_features"]]
    exp_4d = [str(x) for x in ocfg["expanded_4d_features"]]
    min_n_2d = int(ocfg["min_bucket_samples_2d"])
    min_n_exp = int(ocfg["min_bucket_samples_expanded"])
    min_span = float(ocfg["expanded_min_span_sec"])

    dim_feature_map: dict[str, list[str]] = {"2d": base_2d}
    if include_expanded_dims:
        dim_feature_map["3d"] = exp_3d
        dim_feature_map["4d"] = exp_4d

    rows_by_key: dict[tuple[str, str], list[np.ndarray]] = {}
    for b_key in [str(i) for i in range(len(bins))] + ["all"]:
        for d_key in dim_feature_map:
            rows_by_key[(b_key, d_key)] = []

    for rec_pos, rec in enumerate(fit_records):
        if not rec.p4a_confirmed or rec.unscorable_online_reason != "" or not rec.online_p4a_samples:
            continue
        samples = rec.online_p4a_samples
        for k in range(len(samples)):
            prefix = samples[: k + 1]
            b_idx = progress_bin_index(float(samples[k].rel_s), bins)
            b_key = str(b_idx)
            shift = None
            if recent_shifts_by_idx_step is not None:
                shift = recent_shifts_by_idx_step.get((rec_pos, k))

            vec_2d = compute_prefix_features(prefix, rec.t_pre_temp_c, traj_ref, base_2d, cfg)
            if shift is not None:
                vec_2d = vec_2d - shift
            if np.all(np.isfinite(vec_2d)):
                rows_by_key[(b_key, "2d")].append(vec_2d)
                rows_by_key[("all", "2d")].append(vec_2d)

            if include_expanded_dims and len(prefix) >= 2:
                span_s = float(prefix[-1].t_sec - prefix[0].t_sec)
                if span_s >= min_span:
                    vec_3d = compute_prefix_features(prefix, rec.t_pre_temp_c, traj_ref, exp_3d, cfg)
                    if shift is not None:
                        vec_3d[:2] = vec_3d[:2] - shift
                    if np.all(np.isfinite(vec_3d)):
                        rows_by_key[(b_key, "3d")].append(vec_3d)
                        rows_by_key[("all", "3d")].append(vec_3d)
                    if len(prefix) >= 3:
                        vec_4d = compute_prefix_features(prefix, rec.t_pre_temp_c, traj_ref, exp_4d, cfg)
                        if shift is not None:
                            vec_4d[:2] = vec_4d[:2] - shift
                        if np.all(np.isfinite(vec_4d)):
                            rows_by_key[(b_key, "4d")].append(vec_4d)
                            rows_by_key[("all", "4d")].append(vec_4d)

    buckets: dict[str, dict[str, Any]] = {}
    for (b_key, d_key), rows in rows_by_key.items():
        if not rows:
            continue
        mat = np.vstack(rows)
        min_req = min_n_2d if d_key == "2d" else min_n_exp
        fitted = _fit_one_md_bucket(
            mat,
            dim_feature_map[d_key],
            cfg,
            min_samples=min_req,
            enforce_redundancy=(d_key != "2d"),
        )
        if fitted is not None:
            buckets[f"{b_key}:{d_key}"] = fitted

    if "all:2d" not in buckets:
        return None
    return {
        "progress_bins_sec": bins,
        "dim_features": dim_feature_map,
        "buckets": buckets,
    }


def _lookup_bank_bucket(
    bank: Mapping[str, Any],
    bin_idx: int,
    preferred_dims: Sequence[str],
) -> tuple[dict[str, Any], str, bool]:
    """Resolve the highest-priority valid (progress_bin, dim) bucket with sparse fallback."""
    buckets = bank["buckets"]
    b_str = str(bin_idx)
    first_dim = preferred_dims[0]
    for d_key in preferred_dims:
        exact_key = f"{b_str}:{d_key}"
        if exact_key in buckets:
            return buckets[exact_key], d_key, bool(d_key != first_dim)
        all_key = f"all:{d_key}"
        if all_key in buckets:
            return buckets[all_key], d_key, True
    return buckets["all:2d"], "2d", True


def _score_prefix_with_bank(
    prefix_samples: Sequence[FreshSample],
    t_pre_temp_c: float,
    traj_ref: P4ATrajectoryReference,
    bank: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    allow_expanded_dim: bool,
    recent_shift_2d: np.ndarray | None = None,
) -> tuple[float, str, bool, int, np.ndarray]:
    """Score one causal prefix using a progress-binned MD bank; returns unified score and 2D vec."""
    ocfg = cfg["online_p4a"]
    bins = bank["progress_bins_sec"]
    tau_k = float(prefix_samples[-1].rel_s)
    bin_idx = progress_bin_index(tau_k, bins)
    m = len(prefix_samples)
    span_s = float(prefix_samples[-1].t_sec - prefix_samples[0].t_sec) if m >= 2 else 0.0
    min_span = float(ocfg["expanded_min_span_sec"])

    if allow_expanded_dim and m >= 3 and span_s >= min_span:
        preferred = ("4d", "3d", "2d")
    elif allow_expanded_dim and m >= 2 and span_s >= min_span:
        preferred = ("3d", "2d")
    else:
        preferred = ("2d",)

    bucket, dim_used, fb_used = _lookup_bank_bucket(bank, bin_idx, preferred)
    feat_names = bank["dim_features"][dim_used]
    vec = compute_prefix_features(prefix_samples, t_pre_temp_c, traj_ref, feat_names, cfg)
    vec_2d_raw = vec[:2].copy()
    if recent_shift_2d is not None:
        vec = vec.copy()
        vec[:2] = vec[:2] - recent_shift_2d

    if not np.all(np.isfinite(vec)):
        if dim_used != "2d":
            bucket, dim_used, fb_used = _lookup_bank_bucket(bank, bin_idx, ("2d",))
            feat_names = bank["dim_features"]["2d"]
            vec = compute_prefix_features(prefix_samples, t_pre_temp_c, traj_ref, feat_names, cfg)
            vec_2d_raw = vec[:2].copy()
            if recent_shift_2d is not None:
                vec = vec - recent_shift_2d
            fb_used = True
        if not np.all(np.isfinite(vec)):
            return float("nan"), dim_used, fb_used, bin_idx, vec_2d_raw

    md = ShrinkageMDModel.from_dict(bucket["md_model"])
    z_vec = (vec - md.mean) / md.std
    raw_d = _fast_pos_cone_md_single(z_vec, md.covariance, md.precision, md.warming_signs, cfg)
    unified = raw_d / float(bucket["norm_scale"])
    return float(unified), dim_used, fb_used, bin_idx, vec_2d_raw


class RecentConditionState:
    """Strictly causal, label-free, non-assimilating recent operating-condition buffer.

    Only admits completed prior cycles passing frozen-baseline and known-regime gates.
    Consecutive anomalies or unfamiliar regimes are never auto-promoted; instead they are
    logged as pending_verification candidate regimes requiring external process change
    records and independent leak verification.
    """

    def __init__(self, cfg: Mapping[str, Any], initial_entries: Sequence[Mapping[str, Any]] = ()) -> None:
        rcfg = cfg["online_p4a"]["recent"]
        self.history_k = int(rcfg["history_k"])
        self.min_cycles = int(rcfg["min_cycles"])
        self.max_buffer = int(rcfg["max_buffer"])
        self.bandwidth = float(rcfg["context_bandwidth"])
        self.recency_decay = float(rcfg["recency_decay"])
        self.max_shift_std = float(rcfg["max_shift_std"])
        self.admit_max_frozen = float(rcfg["admit_max_frozen_unified_score"])
        self.pending_min_cycles = int(rcfg["pending_regime_min_cycles"])

        self.entries: list[dict[str, Any]] = [copy.deepcopy(dict(e)) for e in initial_entries[-self.max_buffer :]]
        self._streak: list[dict[str, Any]] = []
        self._pending_records: list[PendingRegimeRecord] = []
        self._next_pending_id: int = 1

    def export_entries(self) -> list[dict[str, Any]]:
        """Serialize admitted prior entries for frozen carry-over from fit -> cal -> eval."""
        return copy.deepcopy(self.entries)

    def get_pending_regimes(self) -> list[PendingRegimeRecord]:
        """Return all registered pending-verification streaks (flushing any active open streak)."""
        records = list(self._pending_records)
        open_rec = self._build_streak_record(self._next_pending_id)
        if open_rec is not None:
            records.append(open_rec)
        return records

    def _build_streak_record(self, pending_id: int) -> PendingRegimeRecord | None:
        if len(self._streak) < self.pending_min_cycles:
            return None
        t_pres = [float(item["t_pre_temp_c"]) for item in self._streak if math.isfinite(float(item["t_pre_temp_c"]))]
        deps = [float(item["depress_rel_s"]) for item in self._streak if math.isfinite(float(item["depress_rel_s"]))]
        reasons = sorted({str(item["reason"]) for item in self._streak if item["reason"]})
        return PendingRegimeRecord(
            pending_id=int(pending_id),
            start_cycle_idx=int(self._streak[0]["cycle_idx"]),
            end_cycle_idx=int(self._streak[-1]["cycle_idx"]),
            start_t_sec=float(self._streak[0]["t_cure_start"]),
            end_t_sec=float(self._streak[-1]["t_cure_start"]),
            n_cycles=int(len(self._streak)),
            trigger_reason="+".join(reasons) if reasons else "rejected_streak",
            mean_t_pre_c=float(np.mean(t_pres)) if t_pres else float("nan"),
            mean_depress_rel_s=float(np.mean(deps)) if deps else float("nan"),
            auto_promoted=False,
            requires_process_change_record=True,
            requires_independent_leak_check=True,
            status="pending_verification",
        )

    def _close_streak(self) -> None:
        rec = self._build_streak_record(self._next_pending_id)
        if rec is not None:
            self._pending_records.append(rec)
            self._next_pending_id += 1
        self._streak = []

    def query_shift(
        self,
        *,
        current_t_cure_start: float,
        bin_idx: int,
        cluster_id: int | None,
        ctx_std: Sequence[float],
        fit_std_2d: np.ndarray,
    ) -> tuple[np.ndarray, int, bool]:
        """Compute bounded context-weighted recent 2D shift strictly from prior completed cycles."""
        zero = np.zeros(2, dtype=np.float64)
        completed = [
            e for e in self.entries if float(e["t_done"]) <= float(current_t_cure_start)
        ]
        if len(completed) < self.min_cycles:
            return zero, len(completed), False

        pool = completed
        if cluster_id is not None:
            same_cl = [e for e in completed if e.get("cluster_id") == int(cluster_id)]
            if len(same_cl) >= self.min_cycles:
                pool = same_cl

        pool = pool[-self.history_k :]
        b_key = str(bin_idx)
        bin_pool = [e for e in pool if b_key in e["bin_residuals_2d"]]
        use_key = b_key if len(bin_pool) >= self.min_cycles else "all"
        active_pool = bin_pool if use_key == b_key else [e for e in pool if "all" in e["bin_residuals_2d"]]
        if len(active_pool) < self.min_cycles:
            return zero, len(active_pool), False

        cur_ctx = np.asarray(ctx_std, dtype=np.float64) if len(ctx_std) > 0 else None
        bw2 = max(1e-6, self.bandwidth * self.bandwidth)
        weights: list[float] = []
        residuals: list[np.ndarray] = []
        n_act = len(active_pool)
        for idx, entry in enumerate(active_pool):
            age_rank = n_act - 1 - idx
            w = self.recency_decay ** float(age_rank)
            ent_ctx = entry.get("ctx_std")
            if cur_ctx is not None and ent_ctx and len(ent_ctx) == len(cur_ctx):
                diff = cur_ctx - np.asarray(ent_ctx, dtype=np.float64)
                d2 = float(np.dot(diff, diff)) / float(len(cur_ctx))
                w *= math.exp(-0.5 * d2 / bw2)
            weights.append(w)
            residuals.append(np.asarray(entry["bin_residuals_2d"][use_key], dtype=np.float64))

        w_arr = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 1e-12 or not math.isfinite(w_sum):
            return zero, len(active_pool), False
        w_arr = w_arr / w_sum
        res_mat = np.vstack(residuals)
        raw_shift = np.sum(res_mat * w_arr[:, None], axis=0)
        cap = self.max_shift_std * np.asarray(fit_std_2d, dtype=np.float64)
        bounded = np.clip(raw_shift, -cap, cap)
        return bounded, len(active_pool), True

    def update_after_cycle(
        self,
        *,
        rec: OnlineP4ACycleRecord,
        cluster_id: int | None,
        ctx_std: Sequence[float],
        bin_residuals_2d: Mapping[str, Sequence[float]],
        scorable: bool,
        alarm: bool,
        unconfirmed_weak: bool,
        regime_unknown: bool,
        frozen_global_score: float,
    ) -> bool:
        """Update buffer strictly AFTER scoring current cycle without reading any labels."""
        if not scorable or rec.t_online_done is None:
            return False

        reject_reasons: list[str] = []
        if alarm:
            reject_reasons.append("alarm")
        if unconfirmed_weak:
            reject_reasons.append("unconfirmed_weak")
        if regime_unknown:
            reject_reasons.append("regime_unknown")
        if not math.isfinite(frozen_global_score) or frozen_global_score > self.admit_max_frozen:
            reject_reasons.append("frozen_gate_exceeded")

        if reject_reasons:
            self._streak.append(
                {
                    "cycle_idx": int(rec.cycle_idx),
                    "t_cure_start": float(rec.t_cure_start),
                    "t_pre_temp_c": float(rec.t_pre_temp_c),
                    "depress_rel_s": float(rec.depress_rel_s) if rec.depress_rel_s is not None else float("nan"),
                    "reason": "+".join(reject_reasons),
                }
            )
            return False

        self._close_streak()
        if not bin_residuals_2d or "all" not in bin_residuals_2d:
            return False

        self.entries.append(
            {
                "cycle_idx": int(rec.cycle_idx),
                "t_done": float(rec.t_online_done),
                "cluster_id": int(cluster_id) if cluster_id is not None else None,
                "ctx_std": [float(x) for x in ctx_std],
                "bin_residuals_2d": {str(k): [float(v) for v in vec] for k, vec in bin_residuals_2d.items()},
            }
        )
        if len(self.entries) > self.max_buffer:
            self.entries = self.entries[-self.max_buffer :]
        return True


def _compute_cycle_bin_residuals(
    rec: OnlineP4ACycleRecord,
    traj_ref: P4ATrajectoryReference,
    ref_bank: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, list[float]]:
    """Compute per-progress-bin mean 2D residuals (x - fit_mean) for an admitted completed cycle."""
    ocfg = cfg["online_p4a"]
    base_2d = [str(x) for x in ocfg["base_2d_features"]]
    bins = ref_bank["progress_bins_sec"]
    buckets = ref_bank["buckets"]

    res_by_bin: dict[str, list[np.ndarray]] = {}
    all_res: list[np.ndarray] = []
    samples = rec.online_p4a_samples
    for k in range(len(samples)):
        prefix = samples[: k + 1]
        b_idx = progress_bin_index(float(samples[k].rel_s), bins)
        b_key = str(b_idx)
        vec = compute_prefix_features(prefix, rec.t_pre_temp_c, traj_ref, base_2d, cfg)
        if not np.all(np.isfinite(vec)):
            continue
        bkt = buckets.get(f"{b_key}:2d") or buckets["all:2d"]
        mu_fit = np.asarray(bkt["md_model"]["mean"], dtype=np.float64)
        resid = vec - mu_fit
        res_by_bin.setdefault(b_key, []).append(resid)
        all_res.append(resid)

    out: dict[str, list[float]] = {}
    for b_key, arrs in res_by_bin.items():
        out[b_key] = np.mean(np.vstack(arrs), axis=0).tolist()
    if all_res:
        out["all"] = np.mean(np.vstack(all_res), axis=0).tolist()
    return out


def _sec_before_p4a_end(rec: OnlineP4ACycleRecord, alarm_t_sec: float | None) -> float | None:
    """Compute lead time before reported P4A end (positive means earlier than P4A_end)."""
    if alarm_t_sec is None or rec.t_p4a_end_reported is None:
        return None
    if not (math.isfinite(alarm_t_sec) and math.isfinite(rec.t_p4a_end_reported)):
        return None
    return float(rec.t_p4a_end_reported - alarm_t_sec)


def _standardize_context_vector(
    ctx: PreDepressContext,
    context_scaler: Mapping[str, Any] | None,
) -> tuple[float, ...]:
    """Standardize active pre-depressurization context features using fit-only mean and std."""
    if context_scaler is None:
        return ()
    active_feats = list(context_scaler.get("active_features", ()))
    if not active_feats:
        return ()
    raw_vals: list[float] = []
    for fn in active_feats:
        v = float(ctx.values.get(fn, float("nan")))
        if not math.isfinite(v):
            return ()
        raw_vals.append(v)
    mean = np.asarray(context_scaler["feature_mean"], dtype=np.float64)
    std = np.asarray(context_scaler["feature_std"], dtype=np.float64)
    z = (np.asarray(raw_vals, dtype=np.float64) - mean) / std
    return tuple(float(v) for v in z.tolist())


def score_online_cycle(
    rec: OnlineP4ACycleRecord,
    *,
    group: str,
    method: str,
    global_traj_ref: P4ATrajectoryReference,
    global_bank: Mapping[str, Any],
    cfg: Mapping[str, Any],
    threshold: float | None = None,
    allow_expanded_dim: bool = False,
    gmm_model: Mapping[str, Any] | None = None,
    context_scaler: Mapping[str, Any] | None = None,
    cluster_traj_refs: Mapping[int, P4ATrajectoryReference] | None = None,
    cluster_banks: Mapping[int, Mapping[str, Any]] | None = None,
    recent_bank_global: Mapping[str, Any] | None = None,
    recent_banks_by_cluster: Mapping[int, Mapping[str, Any]] | None = None,
    recent_state: RecentConditionState | None = None,
    two_tier_scales: Mapping[str, float] | None = None,
    update_recent_state: bool = True,
) -> OnlineP4ADecision:
    """Score one cycle strictly causally across its fresh P4A sample arrivals.

    Never reads future samples, final phase duration, or evaluation labels.
    Updates recent_state strictly AFTER scoring the cycle when update_recent_state is True.
    """
    ocfg = cfg["online_p4a"]
    min_confirm = int(ocfg["min_confirm_samples"])
    min_span = float(ocfg["min_confirm_span_s"])
    max_gap = float(ocfg["max_confirm_gap_sec"])

    # 1. Pre-depressurization regime assignment (strictly t <= t_dep).
    if gmm_model is not None and rec.depress_detected:
        valid_flags = (
            {int(cid): True for cid in cluster_banks} if cluster_banks is not None else None
        )
        reg = assign_context_regime(rec.context, gmm_model, valid_flags)
    else:
        ctx_std = _standardize_context_vector(rec.context, context_scaler) if rec.depress_detected else ()
        reg = RegimeAssignment(
            cluster_id=None,
            used_global_fallback=False,
            regime_unknown=False,
            log_density=float("nan"),
            max_posterior=float("nan"),
            reason="not_applicable",
            ctx_std=ctx_std,
        )

    # Unscorable cycles (no valid P4A data) are listed separately and never treated as normal.
    if rec.unscorable_online_reason != "" or not rec.online_p4a_samples:
        review_reasons = [f"regime:{reg.reason}"] if reg.regime_unknown else []
        return OnlineP4ADecision(
            group=group,
            method=method,
            scorable=False,
            alarm=False,
            first_alarm_t_sec=None,
            first_alarm_rel_cure_s=None,
            first_alarm_rel_dep_s=None,
            sec_before_p4a_end=None,
            trigger_phase="none",
            trigger_signal="none",
            cycle_score=float("nan"),
            threshold=threshold,
            n_p4a_samples=len(rec.online_p4a_samples),
            samples_until_alarm=None,
            regime_cluster=reg.cluster_id,
            regime_unknown=reg.regime_unknown,
            regime_fallback=reg.used_global_fallback,
            regime_reason=reg.reason,
            regime_log_density=reg.log_density,
            unconfirmed_weak_signal=False,
            review_flag=bool(reg.regime_unknown),
            review_reasons=";".join(review_reasons),
            recent_shift_applied=False,
            recent_history_used_n=0,
            frozen_global_cycle_score=float("nan"),
            miss_or_unscorable_reason=rec.unscorable_online_reason or "zero_p4a_fresh_samples",
            step_results=(),
        )

    # 2. Choose local trajectory reference and MD bank (never using unfamiliar cluster data).
    use_cluster = (
        reg.cluster_id is not None
        and not reg.used_global_fallback
        and cluster_traj_refs is not None
        and reg.cluster_id in cluster_traj_refs
    )
    local_traj = cluster_traj_refs[reg.cluster_id] if (use_cluster and cluster_traj_refs is not None and reg.cluster_id is not None) else global_traj_ref

    if recent_state is not None and not reg.regime_unknown:
        if use_cluster and recent_banks_by_cluster is not None and reg.cluster_id in recent_banks_by_cluster:
            local_bank = recent_banks_by_cluster[reg.cluster_id]
        elif recent_bank_global is not None:
            local_bank = recent_bank_global
        elif use_cluster and cluster_banks is not None and reg.cluster_id in cluster_banks:
            local_bank = cluster_banks[reg.cluster_id]
        else:
            local_bank = global_bank
    else:
        if use_cluster and cluster_banks is not None and reg.cluster_id in cluster_banks:
            local_bank = cluster_banks[reg.cluster_id]
        else:
            local_bank = global_bank

    # Reference baseline bank used to center recent residuals (frozen fit mean/std).
    ref_center_bank = (
        cluster_banks[reg.cluster_id]
        if (use_cluster and cluster_banks is not None and reg.cluster_id is not None)
        else global_bank
    )

    samples = _deduplicate_ascending_samples(rec.online_p4a_samples)
    n_s = len(samples)
    local_scores = np.full(n_s, np.nan, dtype=np.float64)
    global_scores = np.full(n_s, np.nan, dtype=np.float64)
    step_meta: list[tuple[int, str, bool]] = []
    any_shift_applied = False
    max_hist_used = 0

    for k in range(n_s):
        prefix = samples[: k + 1]
        g_score, g_dim, g_fb, g_bin, _ = _score_prefix_with_bank(
            prefix,
            rec.t_pre_temp_c,
            global_traj_ref,
            global_bank,
            cfg,
            allow_expanded_dim=False,
            recent_shift_2d=None,
        )
        global_scores[k] = g_score

        shift_2d: np.ndarray | None = None
        if recent_state is not None and not reg.regime_unknown:
            b_idx = progress_bin_index(float(samples[k].rel_s), ref_center_bank["progress_bins_sec"])
            bkt_ref = ref_center_bank["buckets"].get(f"{b_idx}:2d") or ref_center_bank["buckets"]["all:2d"]
            fit_std_2d = np.asarray(bkt_ref["md_model"]["std"], dtype=np.float64)
            shift_val, hist_n, applied = recent_state.query_shift(
                current_t_cure_start=rec.t_cure_start,
                bin_idx=b_idx,
                cluster_id=reg.cluster_id if use_cluster else None,
                ctx_std=reg.ctx_std,
                fit_std_2d=fit_std_2d,
            )
            max_hist_used = max(max_hist_used, hist_n)
            if applied:
                any_shift_applied = True
                shift_2d = shift_val

        if local_bank is global_bank and local_traj is global_traj_ref and not allow_expanded_dim and shift_2d is None:
            l_score, l_dim, l_fb, l_bin = g_score, g_dim, g_fb, g_bin
        else:
            l_score, l_dim, l_fb, l_bin, _ = _score_prefix_with_bank(
                prefix,
                rec.t_pre_temp_c,
                local_traj,
                local_bank,
                cfg,
                allow_expanded_dim=allow_expanded_dim,
                recent_shift_2d=shift_2d,
            )
        local_scores[k] = l_score
        step_meta.append((l_bin, l_dim, l_fb))

    fin_g = global_scores[np.isfinite(global_scores)]
    frozen_global_cycle_score = float(np.max(fin_g)) if len(fin_g) > 0 else float("nan")

    # 3. Combine per-step scores (single-tier for B-E; two-tier + global strong channel for F).
    step_results: list[OnlineStepResult] = []
    combined_steps = np.full(n_s, np.nan, dtype=np.float64)
    unconfirmed_weak = False

    if two_tier_scales is not None:
        s_local_strong = float(two_tier_scales["sigma_local_strong"])
        s_local_persist = float(two_tier_scales["sigma_local_persist"])
        s_global_strong = float(two_tier_scales["sigma_global_strong"])
        strong_mult = float(ocfg["strong_scale_mult"])
        gstrong_mult = float(ocfg["global_strong_scale_mult"])

        persist_arr, _, _ = _confirm_fresh_sample_scores(
            samples,
            local_scores.tolist(),
            min_samples=min_confirm,
            min_span_s=min_span,
            max_gap_sec=max_gap,
        )

        for k in range(n_s):
            ls = float(local_scores[k])
            gs = float(global_scores[k])
            ps = float(persist_arr[k])
            u_ls = ls / (strong_mult * s_local_strong) if math.isfinite(ls) else float("nan")
            u_lp = ps / s_local_persist if math.isfinite(ps) else float("nan")
            u_gs = gs / (gstrong_mult * s_global_strong) if math.isfinite(gs) else float("nan")

            cands: list[tuple[float, str]] = []
            if math.isfinite(u_ls):
                cands.append((u_ls, "local_strong"))
            if math.isfinite(u_lp):
                cands.append((u_lp, "local_persist"))
            if math.isfinite(u_gs):
                cands.append((u_gs, "global_strong"))

            if cands:
                best_val = max(v for v, _ in cands)
                best_names = [nm for v, nm in cands if abs(v - best_val) <= 1e-12]
                trig_br = "+".join(best_names)
                combined_steps[k] = best_val
            else:
                best_val = float("nan")
                trig_br = "none"

            b_idx, d_used, fb_used = step_meta[k]
            step_results.append(
                OnlineStepResult(
                    step_idx=k,
                    sample=samples[k],
                    n_samples_so_far=k + 1,
                    progress_bin=b_idx,
                    dim_used=d_used,
                    fallback_used=fb_used,
                    local_unified_score=ls,
                    global_unified_score=gs,
                    strong_score=u_ls,
                    persist_score=u_lp,
                    global_strong_score=u_gs,
                    combined_step_score=best_val,
                    trigger_branch=trig_br,
                )
            )
    else:
        for k in range(n_s):
            ls = float(local_scores[k])
            gs = float(global_scores[k])
            combined_steps[k] = ls
            b_idx, d_used, fb_used = step_meta[k]
            step_results.append(
                OnlineStepResult(
                    step_idx=k,
                    sample=samples[k],
                    n_samples_so_far=k + 1,
                    progress_bin=b_idx,
                    dim_used=d_used,
                    fallback_used=fb_used,
                    local_unified_score=ls,
                    global_unified_score=gs,
                    strong_score=ls,
                    persist_score=float("nan"),
                    global_strong_score=gs,
                    combined_step_score=ls,
                    trigger_branch=f"online_{d_used}" if math.isfinite(ls) else "none",
                )
            )

    fin_comb = np.isfinite(combined_steps)
    scorable = bool(fin_comb.any())
    cycle_score = float(np.max(combined_steps[fin_comb])) if scorable else float("nan")

    hit_idx: int | None = None
    if threshold is not None and scorable:
        hits = np.flatnonzero(fin_comb & (combined_steps > float(threshold)))
        if len(hits) > 0:
            hit_idx = int(hits[0])

    # Identify unconfirmed trailing weak signal (evidence insufficient for alarm -> review pending).
    if two_tier_scales is not None and threshold is not None and scorable and hit_idx is None:
        weak_point_thr = float(threshold) * float(two_tier_scales["sigma_local_persist"])
        t_last = float(samples[-1].t_sec)
        for k in range(n_s):
            ls = float(local_scores[k])
            # Trailing sample without an independent follow-up >= min_span later to confirm/refute.
            if math.isfinite(ls) and ls > weak_point_thr and (t_last - float(samples[k].t_sec)) < min_span:
                unconfirmed_weak = True
                break

    review_reasons_list: list[str] = []
    if reg.regime_unknown:
        review_reasons_list.append(f"regime_unknown:{reg.reason}")
    if unconfirmed_weak:
        review_reasons_list.append("unconfirmed_weak_signal")
    review_flag = bool(review_reasons_list)

    if hit_idx is not None:
        st = step_results[hit_idx]
        hit_s = st.sample
        alarm_t = float(hit_s.t_sec)
        decision = OnlineP4ADecision(
            group=group,
            method=method,
            scorable=True,
            alarm=True,
            first_alarm_t_sec=alarm_t,
            first_alarm_rel_cure_s=float(alarm_t - rec.t_cure_start),
            first_alarm_rel_dep_s=float(hit_s.rel_s),
            sec_before_p4a_end=_sec_before_p4a_end(rec, alarm_t),
            trigger_phase="P4A_online",
            trigger_signal=st.trigger_branch,
            cycle_score=cycle_score,
            threshold=threshold,
            n_p4a_samples=n_s,
            samples_until_alarm=hit_idx + 1,
            regime_cluster=reg.cluster_id,
            regime_unknown=reg.regime_unknown,
            regime_fallback=reg.used_global_fallback,
            regime_reason=reg.reason,
            regime_log_density=reg.log_density,
            unconfirmed_weak_signal=False,
            review_flag=bool(reg.regime_unknown),
            review_reasons=";".join(review_reasons_list),
            recent_shift_applied=any_shift_applied,
            recent_history_used_n=max_hist_used,
            frozen_global_cycle_score=frozen_global_cycle_score,
            miss_or_unscorable_reason="",
            step_results=tuple(step_results),
        )
    else:
        reason = (
            f"{method}_score_{cycle_score:.3f}_le_{float(threshold):.3f}"
            if (scorable and threshold is not None and math.isfinite(cycle_score))
            else ("" if scorable else "nonfinite_online_score")
        )
        decision = OnlineP4ADecision(
            group=group,
            method=method,
            scorable=scorable,
            alarm=False,
            first_alarm_t_sec=None,
            first_alarm_rel_cure_s=None,
            first_alarm_rel_dep_s=None,
            sec_before_p4a_end=None,
            trigger_phase="none",
            trigger_signal="none",
            cycle_score=cycle_score,
            threshold=threshold,
            n_p4a_samples=n_s,
            samples_until_alarm=None,
            regime_cluster=reg.cluster_id,
            regime_unknown=reg.regime_unknown,
            regime_fallback=reg.used_global_fallback,
            regime_reason=reg.reason,
            regime_log_density=reg.log_density,
            unconfirmed_weak_signal=unconfirmed_weak,
            review_flag=review_flag,
            review_reasons=";".join(review_reasons_list),
            recent_shift_applied=any_shift_applied,
            recent_history_used_n=max_hist_used,
            frozen_global_cycle_score=frozen_global_cycle_score,
            miss_or_unscorable_reason=reason,
            step_results=tuple(step_results),
        )

    # 4. Score-then-update: update recent buffer strictly AFTER scoring this cycle.
    if recent_state is not None and update_recent_state:
        bin_res = _compute_cycle_bin_residuals(rec, local_traj, ref_center_bank, cfg)
        recent_state.update_after_cycle(
            rec=rec,
            cluster_id=reg.cluster_id if use_cluster else None,
            ctx_std=reg.ctx_std,
            bin_residuals_2d=bin_res,
            scorable=decision.scorable,
            alarm=decision.alarm,
            unconfirmed_weak=decision.unconfirmed_weak_signal,
            regime_unknown=decision.regime_unknown,
            frozen_global_score=frozen_global_cycle_score,
        )

    return decision


def _adapt_group_a_decision(
    dec: P4ADecision,
    rec: OnlineP4ACycleRecord,
    *,
    threshold_override: float | None = None,
) -> OnlineP4ADecision:
    """Adapt Group A (frozen 2D P4A_end) decision into OnlineP4ADecision format."""
    thr = threshold_override if threshold_override is not None else dec.threshold
    alarm = bool(dec.scorable and thr is not None and math.isfinite(dec.cycle_score) and dec.cycle_score > float(thr))
    if alarm:
        return OnlineP4ADecision(
            group="A",
            method="A_p4a_end_2d",
            scorable=True,
            alarm=True,
            first_alarm_t_sec=dec.confirm_t_sec,
            first_alarm_rel_cure_s=dec.confirm_rel_cure_s,
            first_alarm_rel_dep_s=dec.confirm_rel_dep_s,
            sec_before_p4a_end=0.0 if dec.confirm_t_sec is not None else None,
            trigger_phase="P4A_end",
            trigger_signal=dec.trigger_signal,
            cycle_score=dec.cycle_score,
            threshold=thr,
            n_p4a_samples=dec.n_p4a_samples,
            samples_until_alarm=dec.n_p4a_samples,
            regime_cluster=None,
            regime_unknown=False,
            regime_fallback=False,
            regime_reason="not_applicable",
            regime_log_density=float("nan"),
            unconfirmed_weak_signal=False,
            review_flag=False,
            review_reasons="",
            recent_shift_applied=False,
            recent_history_used_n=0,
            frozen_global_cycle_score=dec.cycle_score,
            miss_or_unscorable_reason="",
            step_results=(),
        )
    reason = (
        f"A_p4a_end_2d_score_{dec.cycle_score:.3f}_le_{float(thr):.3f}"
        if (dec.scorable and thr is not None and math.isfinite(dec.cycle_score))
        else dec.miss_or_unscorable_reason
    )
    return OnlineP4ADecision(
        group="A",
        method="A_p4a_end_2d",
        scorable=dec.scorable,
        alarm=False,
        first_alarm_t_sec=None,
        first_alarm_rel_cure_s=None,
        first_alarm_rel_dep_s=None,
        sec_before_p4a_end=None,
        trigger_phase="none",
        trigger_signal="none",
        cycle_score=dec.cycle_score,
        threshold=thr,
        n_p4a_samples=dec.n_p4a_samples,
        samples_until_alarm=None,
        regime_cluster=None,
        regime_unknown=False,
        regime_fallback=False,
        regime_reason="not_applicable",
        regime_log_density=float("nan"),
        unconfirmed_weak_signal=False,
        review_flag=False,
        review_reasons="",
        recent_shift_applied=False,
        recent_history_used_n=0,
        frozen_global_cycle_score=dec.cycle_score,
        miss_or_unscorable_reason=reason,
        step_results=(),
    )


def combine_online_p4a_with_early_calibrated(
    p4a_dec: OnlineP4ADecision,
    early_dec: BranchDecision,
    rec: OnlineP4ACycleRecord,
    *,
    p4a_fit_scale: float,
    early_fit_scale: float,
    joint_threshold: float,
) -> OnlineP4ADecision:
    """Combine a P4A decision with dual_p4 early detection under a dedicated joint cal threshold.

    Both p4a_dec and early_dec must already have been evaluated at their respective joint-scaled
    thresholds (joint_threshold * p4a_fit_scale and joint_threshold * early_fit_scale).
    """
    scorable = bool(p4a_dec.scorable or early_dec.scorable)
    parts: list[float] = []
    if p4a_dec.scorable and math.isfinite(p4a_dec.cycle_score):
        parts.append(float(p4a_dec.cycle_score) / float(p4a_fit_scale))
    if early_dec.scorable and math.isfinite(early_dec.cycle_score):
        parts.append(float(early_dec.cycle_score) / float(early_fit_scale))
    joint_score = float(max(parts)) if parts else float("nan")

    if early_dec.alarm and p4a_dec.alarm:
        if (
            early_dec.first_alarm_t_sec is not None
            and p4a_dec.first_alarm_t_sec is not None
            and early_dec.first_alarm_t_sec <= p4a_dec.first_alarm_t_sec
        ):
            use_early = True
        else:
            use_early = early_dec.first_alarm_t_sec is not None and p4a_dec.first_alarm_t_sec is None
    elif early_dec.alarm:
        use_early = True
    elif p4a_dec.alarm:
        use_early = False
    else:
        return OnlineP4ADecision(
            group=p4a_dec.group,
            method=f"{p4a_dec.method}_joint_early",
            scorable=scorable,
            alarm=False,
            first_alarm_t_sec=None,
            first_alarm_rel_cure_s=None,
            first_alarm_rel_dep_s=None,
            sec_before_p4a_end=None,
            trigger_phase="none",
            trigger_signal="none",
            cycle_score=joint_score,
            threshold=float(joint_threshold),
            n_p4a_samples=p4a_dec.n_p4a_samples,
            samples_until_alarm=None,
            regime_cluster=p4a_dec.regime_cluster,
            regime_unknown=p4a_dec.regime_unknown,
            regime_fallback=p4a_dec.regime_fallback,
            regime_reason=p4a_dec.regime_reason,
            regime_log_density=p4a_dec.regime_log_density,
            unconfirmed_weak_signal=p4a_dec.unconfirmed_weak_signal,
            review_flag=p4a_dec.review_flag,
            review_reasons=p4a_dec.review_reasons,
            recent_shift_applied=p4a_dec.recent_shift_applied,
            recent_history_used_n=p4a_dec.recent_history_used_n,
            frozen_global_cycle_score=p4a_dec.frozen_global_cycle_score,
            miss_or_unscorable_reason=f"early:{early_dec.miss_or_unscorable_reason};p4a:{p4a_dec.miss_or_unscorable_reason}",
            step_results=p4a_dec.step_results,
        )

    if use_early:
        alarm_t = early_dec.first_alarm_t_sec
        return OnlineP4ADecision(
            group=p4a_dec.group,
            method=f"{p4a_dec.method}_joint_early",
            scorable=scorable,
            alarm=True,
            first_alarm_t_sec=alarm_t,
            first_alarm_rel_cure_s=early_dec.first_alarm_rel_cure_s,
            first_alarm_rel_dep_s=early_dec.first_alarm_rel_dep_s,
            sec_before_p4a_end=_sec_before_p4a_end(rec, alarm_t),
            trigger_phase=early_dec.trigger_phase,
            trigger_signal=early_dec.trigger_signal,
            cycle_score=joint_score,
            threshold=float(joint_threshold),
            n_p4a_samples=p4a_dec.n_p4a_samples,
            samples_until_alarm=early_dec.fresh_samples_until_alarm,
            regime_cluster=p4a_dec.regime_cluster,
            regime_unknown=p4a_dec.regime_unknown,
            regime_fallback=p4a_dec.regime_fallback,
            regime_reason=p4a_dec.regime_reason,
            regime_log_density=p4a_dec.regime_log_density,
            unconfirmed_weak_signal=False,
            review_flag=bool(p4a_dec.regime_unknown),
            review_reasons=p4a_dec.review_reasons if p4a_dec.regime_unknown else "",
            recent_shift_applied=p4a_dec.recent_shift_applied,
            recent_history_used_n=p4a_dec.recent_history_used_n,
            frozen_global_cycle_score=p4a_dec.frozen_global_cycle_score,
            miss_or_unscorable_reason="",
            step_results=p4a_dec.step_results,
        )

    return OnlineP4ADecision(
        group=p4a_dec.group,
        method=f"{p4a_dec.method}_joint_early",
        scorable=scorable,
        alarm=True,
        first_alarm_t_sec=p4a_dec.first_alarm_t_sec,
        first_alarm_rel_cure_s=p4a_dec.first_alarm_rel_cure_s,
        first_alarm_rel_dep_s=p4a_dec.first_alarm_rel_dep_s,
        sec_before_p4a_end=p4a_dec.sec_before_p4a_end,
        trigger_phase=p4a_dec.trigger_phase,
        trigger_signal=p4a_dec.trigger_signal,
        cycle_score=joint_score,
        threshold=float(joint_threshold),
        n_p4a_samples=p4a_dec.n_p4a_samples,
        samples_until_alarm=p4a_dec.samples_until_alarm,
        regime_cluster=p4a_dec.regime_cluster,
        regime_unknown=p4a_dec.regime_unknown,
        regime_fallback=p4a_dec.regime_fallback,
        regime_reason=p4a_dec.regime_reason,
        regime_log_density=p4a_dec.regime_log_density,
        unconfirmed_weak_signal=False,
        review_flag=bool(p4a_dec.regime_unknown),
        review_reasons=p4a_dec.review_reasons if p4a_dec.regime_unknown else "",
        recent_shift_applied=p4a_dec.recent_shift_applied,
        recent_history_used_n=p4a_dec.recent_history_used_n,
        frozen_global_cycle_score=p4a_dec.frozen_global_cycle_score,
        miss_or_unscorable_reason="",
        step_results=p4a_dec.step_results,
    )


def _safe_fit_quantile_scale(scores: Sequence[float], q: float, floor: float) -> float:
    arr = np.asarray(scores, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return float(floor)
    return max(float(np.quantile(fin, q)), float(floor))


def _fit_recent_global_pass(
    fit_records: Sequence[OnlineP4ACycleRecord],
    global_traj_ref: P4ATrajectoryReference,
    global_bank_2d: Mapping[str, Any],
    context_scaler: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run causal forward rolling pass on fit for Group E and fit recent-adjusted global bank."""
    state = RecentConditionState(cfg)
    warmup_done_records: list[OnlineP4ACycleRecord] = []
    warmup_shifts: dict[tuple[int, int], np.ndarray] = {}

    for rec in fit_records:
        if not rec.p4a_confirmed or rec.unscorable_online_reason != "" or not rec.online_p4a_samples:
            continue
        ctx_std = _standardize_context_vector(rec.context, context_scaler)
        samples = rec.online_p4a_samples
        g_scores: list[float] = []
        rec_shifts: dict[int, np.ndarray] = {}
        had_shift = False
        for k in range(len(samples)):
            prefix = samples[: k + 1]
            gs, _, _, b_idx, _ = _score_prefix_with_bank(
                prefix,
                rec.t_pre_temp_c,
                global_traj_ref,
                global_bank_2d,
                cfg,
                allow_expanded_dim=False,
            )
            g_scores.append(gs)
            bkt = global_bank_2d["buckets"].get(f"{b_idx}:2d") or global_bank_2d["buckets"]["all:2d"]
            fit_std = np.asarray(bkt["md_model"]["std"], dtype=np.float64)
            sh, _, applied = state.query_shift(
                current_t_cure_start=rec.t_cure_start,
                bin_idx=b_idx,
                cluster_id=None,
                ctx_std=ctx_std,
                fit_std_2d=fit_std,
            )
            rec_shifts[k] = sh
            if applied:
                had_shift = True

        if had_shift:
            new_pos = len(warmup_done_records)
            warmup_done_records.append(rec)
            for k, sh in rec_shifts.items():
                warmup_shifts[(new_pos, k)] = sh

        fin_g = [v for v in g_scores if math.isfinite(v)]
        g_cycle = float(max(fin_g)) if fin_g else float("nan")
        bin_res = _compute_cycle_bin_residuals(rec, global_traj_ref, global_bank_2d, cfg)
        state.update_after_cycle(
            rec=rec,
            cluster_id=None,
            ctx_std=ctx_std,
            bin_residuals_2d=bin_res,
            scorable=bool(fin_g),
            alarm=False,
            unconfirmed_weak=False,
            regime_unknown=False,
            frozen_global_score=g_cycle,
        )

    recent_bank = fit_progress_md_bank(
        warmup_done_records,
        global_traj_ref,
        cfg,
        include_expanded_dims=False,
        recent_shifts_by_idx_step=warmup_shifts,
    )
    if recent_bank is None:
        recent_bank = copy.deepcopy(dict(global_bank_2d))
    return recent_bank, state.export_entries()


def _fit_recent_gmm_pass(
    fit_records: Sequence[OnlineP4ACycleRecord],
    gmm_model: Mapping[str, Any],
    global_traj_ref: P4ATrajectoryReference,
    global_bank_2d: Mapping[str, Any],
    cluster_traj_refs: Mapping[int, P4ATrajectoryReference],
    cluster_banks_2d: Mapping[int, Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[str, float], list[dict[str, Any]], list[float]]:
    """Run causal forward rolling pass on fit for Group F, fitting cluster recent banks and scales."""
    ocfg = cfg["online_p4a"]
    valid_flags = {int(cid): True for cid in cluster_banks_2d}
    state = RecentConditionState(cfg)

    all_warm_recs: list[OnlineP4ACycleRecord] = []
    all_warm_shifts: dict[tuple[int, int], np.ndarray] = {}
    cl_warm_recs: dict[int, list[OnlineP4ACycleRecord]] = {int(cid): [] for cid in cluster_banks_2d}
    cl_warm_shifts: dict[int, dict[tuple[int, int], np.ndarray]] = {int(cid): {} for cid in cluster_banks_2d}

    for rec in fit_records:
        if not rec.p4a_confirmed or rec.unscorable_online_reason != "" or not rec.online_p4a_samples:
            continue
        reg = assign_context_regime(rec.context, gmm_model, valid_flags)
        use_cl = reg.cluster_id is not None and not reg.used_global_fallback and reg.cluster_id in cluster_banks_2d
        l_traj = cluster_traj_refs[reg.cluster_id] if (use_cl and reg.cluster_id is not None) else global_traj_ref
        l_ref_bank = cluster_banks_2d[reg.cluster_id] if (use_cl and reg.cluster_id is not None) else global_bank_2d

        samples = rec.online_p4a_samples
        g_scores: list[float] = []
        rec_shifts: dict[int, np.ndarray] = {}
        had_shift = False
        for k in range(len(samples)):
            prefix = samples[: k + 1]
            gs, _, _, b_idx, _ = _score_prefix_with_bank(
                prefix,
                rec.t_pre_temp_c,
                global_traj_ref,
                global_bank_2d,
                cfg,
                allow_expanded_dim=False,
            )
            g_scores.append(gs)
            if not reg.regime_unknown:
                bkt = l_ref_bank["buckets"].get(f"{b_idx}:2d") or l_ref_bank["buckets"]["all:2d"]
                fit_std = np.asarray(bkt["md_model"]["std"], dtype=np.float64)
                sh, _, applied = state.query_shift(
                    current_t_cure_start=rec.t_cure_start,
                    bin_idx=b_idx,
                    cluster_id=reg.cluster_id if use_cl else None,
                    ctx_std=reg.ctx_std,
                    fit_std_2d=fit_std,
                )
                rec_shifts[k] = sh
                if applied:
                    had_shift = True
            else:
                rec_shifts[k] = np.zeros(2, dtype=np.float64)

        if had_shift and not reg.regime_unknown:
            pos_all = len(all_warm_recs)
            all_warm_recs.append(rec)
            for k, sh in rec_shifts.items():
                all_warm_shifts[(pos_all, k)] = sh
            if use_cl and reg.cluster_id is not None:
                cid = int(reg.cluster_id)
                pos_c = len(cl_warm_recs[cid])
                cl_warm_recs[cid].append(rec)
                for k, sh in rec_shifts.items():
                    cl_warm_shifts[cid][(pos_c, k)] = sh

        fin_g = [v for v in g_scores if math.isfinite(v)]
        g_cycle = float(max(fin_g)) if fin_g else float("nan")
        bin_res = _compute_cycle_bin_residuals(rec, l_traj, l_ref_bank, cfg)
        state.update_after_cycle(
            rec=rec,
            cluster_id=reg.cluster_id if use_cl else None,
            ctx_std=reg.ctx_std,
            bin_residuals_2d=bin_res,
            scorable=bool(fin_g),
            alarm=False,
            unconfirmed_weak=False,
            regime_unknown=reg.regime_unknown,
            frozen_global_score=g_cycle,
        )

    recent_bank_global = fit_progress_md_bank(
        all_warm_recs,
        global_traj_ref,
        cfg,
        include_expanded_dims=False,
        recent_shifts_by_idx_step=all_warm_shifts,
    )
    if recent_bank_global is None:
        recent_bank_global = copy.deepcopy(dict(global_bank_2d))

    recent_banks_by_cluster: dict[int, dict[str, Any]] = {}
    for cid, c_bank in cluster_banks_2d.items():
        fitted_c = fit_progress_md_bank(
            cl_warm_recs[cid],
            cluster_traj_refs[cid],
            cfg,
            include_expanded_dims=False,
            recent_shifts_by_idx_step=cl_warm_shifts[cid],
        )
        recent_banks_by_cluster[cid] = fitted_c if fitted_c is not None else copy.deepcopy(dict(c_bank))

    # Second causal forward pass on fit to measure steady-state cycle scales for F's 3 branches.
    min_confirm = int(ocfg["min_confirm_samples"])
    min_span = float(ocfg["min_confirm_span_s"])
    max_gap = float(ocfg["max_confirm_gap_sec"])
    q_cyc = float(ocfg["cycle_scale_quantile"])
    floor = float(ocfg["score_norm_floor"])
    min_warm = int(ocfg["recent"]["min_cycles"])

    state2 = RecentConditionState(cfg)
    local_strong_maxes: list[float] = []
    local_persist_maxes: list[float] = []
    global_strong_maxes: list[float] = []
    unit_scales = {"sigma_local_strong": 1.0, "sigma_local_persist": 1.0, "sigma_global_strong": 1.0}
    seen_scorable = 0

    for rec in fit_records:
        dec_tmp = score_online_cycle(
            rec,
            group="F",
            method="F_online_full",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=None,
            allow_expanded_dim=False,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
            recent_bank_global=recent_bank_global,
            recent_banks_by_cluster=recent_banks_by_cluster,
            recent_state=state2,
            two_tier_scales=unit_scales,
            update_recent_state=True,
        )
        if not dec_tmp.scorable:
            continue
        seen_scorable += 1
        if seen_scorable <= min_warm:
            continue
        l_arr = [st.local_unified_score for st in dec_tmp.step_results if math.isfinite(st.local_unified_score)]
        g_arr = [st.global_unified_score for st in dec_tmp.step_results if math.isfinite(st.global_unified_score)]
        if l_arr:
            local_strong_maxes.append(float(max(l_arr)))
        if g_arr:
            global_strong_maxes.append(float(max(g_arr)))
        _, ok_p, sc_p = _confirm_fresh_sample_scores(
            rec.online_p4a_samples,
            [st.local_unified_score for st in dec_tmp.step_results],
            min_samples=min_confirm,
            min_span_s=min_span,
            max_gap_sec=max_gap,
        )
        if ok_p and math.isfinite(sc_p):
            local_persist_maxes.append(float(sc_p))

    sigma_ls = _safe_fit_quantile_scale(local_strong_maxes, q_cyc, floor)
    sigma_gs = _safe_fit_quantile_scale(global_strong_maxes, q_cyc, floor)
    sigma_lp = (
        _safe_fit_quantile_scale(local_persist_maxes, q_cyc, floor)
        if local_persist_maxes
        else max(floor, 0.75 * sigma_ls)
    )
    two_tier_scales = {
        "sigma_local_strong": float(sigma_ls),
        "sigma_local_persist": float(sigma_lp),
        "sigma_global_strong": float(sigma_gs),
    }

    # Third quick pass on fit with final two_tier_scales to obtain exact F fit cycle scores for joint scaling.
    state3 = RecentConditionState(cfg)
    f_fit_scores: list[float] = []
    seen3 = 0
    for rec in fit_records:
        dec3 = score_online_cycle(
            rec,
            group="F",
            method="F_online_full",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=None,
            allow_expanded_dim=False,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
            recent_bank_global=recent_bank_global,
            recent_banks_by_cluster=recent_banks_by_cluster,
            recent_state=state3,
            two_tier_scales=two_tier_scales,
            update_recent_state=True,
        )
        if dec3.scorable:
            seen3 += 1
            if seen3 > min_warm and math.isfinite(dec3.cycle_score):
                f_fit_scores.append(float(dec3.cycle_score))

    return (
        recent_bank_global,
        recent_banks_by_cluster,
        two_tier_scales,
        state3.export_entries(),
        f_fit_scores,
    )


def fit_and_calibrate_online_suite(
    fit_records: Sequence[OnlineP4ACycleRecord],
    cal_records: Sequence[OnlineP4ACycleRecord],
    fit_traces: Sequence[CausalCycleTrace],
    cal_traces: Sequence[CausalCycleTrace],
    proxy_t_dev: np.ndarray,
    proxy_v_dev: np.ndarray,
    timing: NominalTimingParams,
    online_p4a_cap_tau_s: float,
    cfg: Mapping[str, Any],
    *,
    seed: int,
) -> tuple[
    dict[str, Any],
    dict[str, list[OnlineP4ADecision]],
    dict[str, list[OnlineP4ADecision]],
    list[BranchDecision],
    dict[str, list[PendingRegimeRecord]],
]:
    """Fit all six groups (A-F) + early reference strictly on fit; calibrate strictly on cal."""
    ocfg = cfg["online_p4a"]
    group_a_feats = [str(x) for x in ocfg["group_a_features"]]
    q_p4a = float(cfg["calibration"]["branch_order_stat_quantile"])
    q_joint = float(cfg["calibration"]["joint_order_stat_quantile"])
    q_cyc = float(ocfg["cycle_scale_quantile"])
    floor = float(ocfg["score_norm_floor"])

    # 1. Existing dual_p4 early curing detector (strictly fit -> cal).
    early_ref = fit_early_reference(fit_traces, cfg)
    early_fit_decs = [score_early_branch(tr, early_ref, cfg, threshold=None) for tr in fit_traces]
    early_fit_scale = _safe_fit_quantile_scale([d.cycle_score for d in early_fit_decs], q_cyc, floor)
    early_cal_raw = [
        score_early_branch(tr, early_ref, cfg, proxy_t=proxy_t_dev, proxy_v=proxy_v_dev, timing=timing, threshold=None)
        for tr in cal_traces
    ]
    thr_early_only, rank_early, n_cal_early = calibrate_order_stat_threshold(
        [d.cycle_score for d in early_cal_raw], q_p4a
    )
    early_cal_decs = [
        score_early_branch(
            tr, early_ref, cfg, proxy_t=proxy_t_dev, proxy_v=proxy_v_dev, timing=timing, threshold=thr_early_only
        )
        for tr in cal_traces
    ]

    # 2. Global P4A trajectory reference and Group A (frozen 2D P4A_end baseline: mean_rise_c + traj_abs_dev_max_c).
    fit_p4a_end_recs = [r.p4a_end_record for r in fit_records]
    cal_p4a_end_recs = [r.p4a_end_record for r in cal_records]
    global_traj_ref = fit_p4a_trajectory_reference(fit_p4a_end_recs, cfg)
    frozen_a, cal_a_raw = fit_and_calibrate_p4a_detector(
        fit_p4a_end_recs, cal_p4a_end_recs, group_a_feats, "pos_rise", cfg
    )
    fit_a_decs = score_p4a_detector(fit_p4a_end_recs, frozen_a, cfg)
    fit_scale_a = _safe_fit_quantile_scale([d.cycle_score for d in fit_a_decs], q_cyc, floor)
    cal_a_decs = [_adapt_group_a_decision(d, r) for d, r in zip(cal_a_raw, cal_records, strict=True)]

    # 3. Group B (global frozen 2D online) and Group C (global adaptive-dim online).
    global_bank_2d = fit_progress_md_bank(fit_records, global_traj_ref, cfg, include_expanded_dims=False)
    global_bank_exp = fit_progress_md_bank(fit_records, global_traj_ref, cfg, include_expanded_dims=True)
    if global_bank_2d is None or global_bank_exp is None:
        raise ValueError("Failed to fit global progress-binned MD bank on fit records")

    fit_b_scores = [
        score_online_cycle(
            r, group="B", method="B_online_2d", global_traj_ref=global_traj_ref, global_bank=global_bank_2d, cfg=cfg
        ).cycle_score
        for r in fit_records
    ]
    fit_scale_b = _safe_fit_quantile_scale(fit_b_scores, q_cyc, floor)
    cal_b_raw = [
        score_online_cycle(
            r, group="B", method="B_online_2d", global_traj_ref=global_traj_ref, global_bank=global_bank_2d, cfg=cfg
        )
        for r in cal_records
    ]
    thr_b, rank_b, n_cal_b = calibrate_order_stat_threshold([d.cycle_score for d in cal_b_raw], q_p4a)
    cal_b_decs = [
        score_online_cycle(
            r,
            group="B",
            method="B_online_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=thr_b,
        )
        for r in cal_records
    ]

    fit_c_scores = [
        score_online_cycle(
            r,
            group="C",
            method="C_online_adaptive_dim",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_exp,
            cfg=cfg,
            allow_expanded_dim=True,
        ).cycle_score
        for r in fit_records
    ]
    fit_scale_c = _safe_fit_quantile_scale(fit_c_scores, q_cyc, floor)
    cal_c_raw = [
        score_online_cycle(
            r,
            group="C",
            method="C_online_adaptive_dim",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_exp,
            cfg=cfg,
            allow_expanded_dim=True,
        )
        for r in cal_records
    ]
    thr_c, rank_c, n_cal_c = calibrate_order_stat_threshold([d.cycle_score for d in cal_c_raw], q_p4a)
    cal_c_decs = [
        score_online_cycle(
            r,
            group="C",
            method="C_online_adaptive_dim",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_exp,
            cfg=cfg,
            threshold=thr_c,
            allow_expanded_dim=True,
        )
        for r in cal_records
    ]

    # 4. Pre-depressurization GMM and per-cluster P4A models (Group D).
    gmm_model = fit_context_gmm(fit_records, cfg, seed=seed)
    sel_k = int(gmm_model["selected_k"])
    cluster_fit_recs: dict[int, list[OnlineP4ACycleRecord]] = {c: [] for c in range(sel_k)}
    for r in fit_records:
        if not r.depress_detected:
            continue
        reg = assign_context_regime(r.context, gmm_model, None)
        if reg.cluster_id is not None and not reg.regime_unknown:
            cluster_fit_recs[int(reg.cluster_id)].append(r)

    cluster_traj_refs: dict[int, P4ATrajectoryReference] = {}
    cluster_banks_2d: dict[int, dict[str, Any]] = {}
    min_cl_p4a = int(ocfg["context"]["gmm_min_cluster_p4a_cycles"])
    for c in range(sel_k):
        c_recs = cluster_fit_recs[c]
        c_p4a_recs = [r.p4a_end_record for r in c_recs if r.p4a_confirmed and r.unscorable_online_reason == ""]
        if sel_k == 1:
            cluster_traj_refs[c] = global_traj_ref
            cluster_banks_2d[c] = copy.deepcopy(global_bank_2d)
            continue
        if len(c_p4a_recs) < min_cl_p4a:
            continue
        try:
            c_traj = fit_p4a_trajectory_reference(c_p4a_recs, cfg)
        except ValueError:
            c_traj = global_traj_ref
        c_bank = fit_progress_md_bank(c_recs, c_traj, cfg, include_expanded_dims=False)
        if c_bank is not None:
            cluster_traj_refs[c] = c_traj
            cluster_banks_2d[c] = c_bank

    fit_d_scores = [
        score_online_cycle(
            r,
            group="D",
            method="D_online_gmm_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
        ).cycle_score
        for r in fit_records
    ]
    fit_scale_d = _safe_fit_quantile_scale(fit_d_scores, q_cyc, floor)
    cal_d_raw = [
        score_online_cycle(
            r,
            group="D",
            method="D_online_gmm_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
        )
        for r in cal_records
    ]
    thr_d, rank_d, n_cal_d = calibrate_order_stat_threshold([d.cycle_score for d in cal_d_raw], q_p4a)
    cal_d_decs = [
        score_online_cycle(
            r,
            group="D",
            method="D_online_gmm_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=thr_d,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
        )
        for r in cal_records
    ]

    # 5. Group E (recent operating-condition baseline + B).
    context_scaler = {
        "active_features": list(gmm_model["active_features"]),
        "feature_mean": list(gmm_model["feature_mean"]),
        "feature_std": list(gmm_model["feature_std"]),
    }
    recent_bank_e, fit_hist_e = _fit_recent_global_pass(
        fit_records, global_traj_ref, global_bank_2d, context_scaler, cfg
    )
    state_e_fit = RecentConditionState(cfg)
    fit_e_scores: list[float] = []
    min_warm = int(ocfg["recent"]["min_cycles"])
    seen_e = 0
    for r in fit_records:
        de = score_online_cycle(
            r,
            group="E",
            method="E_online_recent_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            context_scaler=context_scaler,
            recent_bank_global=recent_bank_e,
            recent_state=state_e_fit,
            update_recent_state=True,
        )
        if de.scorable:
            seen_e += 1
            if seen_e > min_warm and math.isfinite(de.cycle_score):
                fit_e_scores.append(float(de.cycle_score))
    fit_scale_e = _safe_fit_quantile_scale(fit_e_scores, q_cyc, floor)

    state_e_cal1 = RecentConditionState(cfg, fit_hist_e)
    cal_e_raw = [
        score_online_cycle(
            r,
            group="E",
            method="E_online_recent_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            context_scaler=context_scaler,
            recent_bank_global=recent_bank_e,
            recent_state=state_e_cal1,
            update_recent_state=True,
        )
        for r in cal_records
    ]
    thr_e, rank_e, n_cal_e = calibrate_order_stat_threshold([d.cycle_score for d in cal_e_raw], q_p4a)
    state_e_cal2 = RecentConditionState(cfg, fit_hist_e)
    cal_e_decs = [
        score_online_cycle(
            r,
            group="E",
            method="E_online_recent_2d",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=thr_e,
            context_scaler=context_scaler,
            recent_bank_global=recent_bank_e,
            recent_state=state_e_cal2,
            update_recent_state=True,
        )
        for r in cal_records
    ]
    cal_hist_e = state_e_cal2.export_entries()

    # 6. Group F (GMM + recent + one-sided MD + strong-or-persist + global strong channel).
    (
        recent_bank_f_global,
        recent_banks_f_cluster,
        two_tier_scales_f,
        fit_hist_f,
        fit_f_scores,
    ) = _fit_recent_gmm_pass(
        fit_records,
        gmm_model,
        global_traj_ref,
        global_bank_2d,
        cluster_traj_refs,
        cluster_banks_2d,
        cfg,
    )
    fit_scale_f = _safe_fit_quantile_scale(fit_f_scores, q_cyc, floor)

    state_f_cal1 = RecentConditionState(cfg, fit_hist_f)
    cal_f_raw = [
        score_online_cycle(
            r,
            group="F",
            method="F_online_full",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
            recent_bank_global=recent_bank_f_global,
            recent_banks_by_cluster=recent_banks_f_cluster,
            recent_state=state_f_cal1,
            two_tier_scales=two_tier_scales_f,
            update_recent_state=True,
        )
        for r in cal_records
    ]
    thr_f, rank_f, n_cal_f = calibrate_order_stat_threshold([d.cycle_score for d in cal_f_raw], q_p4a)
    state_f_cal2 = RecentConditionState(cfg, fit_hist_f)
    cal_f_decs = [
        score_online_cycle(
            r,
            group="F",
            method="F_online_full",
            global_traj_ref=global_traj_ref,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=thr_f,
            gmm_model=gmm_model,
            cluster_traj_refs=cluster_traj_refs,
            cluster_banks=cluster_banks_2d,
            recent_bank_global=recent_bank_f_global,
            recent_banks_by_cluster=recent_banks_f_cluster,
            recent_state=state_f_cal2,
            two_tier_scales=two_tier_scales_f,
            update_recent_state=True,
        )
        for r in cal_records
    ]
    cal_hist_f = state_f_cal2.export_entries()

    # 7. Dedicated whole-cycle joint (P4A + Early) calibration on independent cal for every group A-F.
    cal_p4a_by_group: dict[str, list[OnlineP4ADecision]] = {
        "A": cal_a_decs,
        "B": cal_b_decs,
        "C": cal_c_decs,
        "D": cal_d_decs,
        "E": cal_e_decs,
        "F": cal_f_decs,
    }
    fit_scales_by_group: dict[str, float] = {
        "A": float(fit_scale_a),
        "B": float(fit_scale_b),
        "C": float(fit_scale_c),
        "D": float(fit_scale_d),
        "E": float(fit_scale_e),
        "F": float(fit_scale_f),
    }
    cal_raw_for_joint: dict[str, list[OnlineP4ADecision]] = {
        "A": cal_a_decs,
        "B": cal_b_raw,
        "C": cal_c_raw,
        "D": cal_d_raw,
        "E": cal_e_raw,
        "F": cal_f_raw,
    }

    joint_calibration: dict[str, dict[str, Any]] = {}
    cal_joint_by_group: dict[str, list[OnlineP4ADecision]] = {}
    for g, _ in GROUP_SPECS:
        p_scale = fit_scales_by_group[g]
        joint_cal_scores: list[float] = []
        for pd_c, ed_c in zip(cal_raw_for_joint[g], early_cal_raw, strict=True):
            parts: list[float] = []
            if pd_c.scorable and math.isfinite(pd_c.cycle_score):
                parts.append(float(pd_c.cycle_score) / p_scale)
            if ed_c.scorable and math.isfinite(ed_c.cycle_score):
                parts.append(float(ed_c.cycle_score) / float(early_fit_scale))
            joint_cal_scores.append(float(max(parts)) if parts else float("nan"))
        j_thr, j_rank, j_n = calibrate_order_stat_threshold(joint_cal_scores, q_joint)
        joint_calibration[g] = {
            "joint_order_stat_quantile": q_joint,
            "joint_threshold": float(j_thr),
            "p4a_fit_scale": float(p_scale),
            "early_fit_scale": float(early_fit_scale),
            "p4a_joint_threshold": float(j_thr * p_scale),
            "early_joint_threshold": float(j_thr * early_fit_scale),
            "cal_rank": int(j_rank),
            "cal_scorable_n": int(j_n),
        }

    frozen_suite: dict[str, Any] = {
        "online_p4a_cap_tau_s": float(online_p4a_cap_tau_s),
        "timing": timing.to_dict(),
        "early_ref": {
            "max_horizon_s": int(early_ref["max_horizon_s"]),
            "last_supported_s": int(early_ref["last_supported_s"]),
            "fit_median": early_ref["fit_median"].tolist(),
            "fit_upper_scale": early_ref["fit_upper_scale"].tolist(),
            "fit_valid_counts": early_ref["fit_valid_counts"].tolist(),
        },
        "early_calibration": {
            "branch_order_stat_quantile": q_p4a,
            "threshold_early_only": float(thr_early_only),
            "cal_rank": int(rank_early),
            "cal_scorable_n": int(n_cal_early),
            "early_fit_scale": float(early_fit_scale),
        },
        "global_traj_ref": global_traj_ref.to_dict(),
        "group_a_frozen": frozen_a,
        "global_bank_2d": global_bank_2d,
        "global_bank_exp": global_bank_exp,
        "context_scaler": context_scaler,
        "gmm_model": gmm_model,
        "cluster_traj_refs": {str(c): tr.to_dict() for c, tr in cluster_traj_refs.items()},
        "cluster_banks_2d": {str(c): bk for c, bk in cluster_banks_2d.items()},
        "recent_bank_e": recent_bank_e,
        "recent_bank_f_global": recent_bank_f_global,
        "recent_banks_f_cluster": {str(c): bk for c, bk in recent_banks_f_cluster.items()},
        "two_tier_scales_f": two_tier_scales_f,
        "fit_history_e": fit_hist_e,
        "cal_history_e": cal_hist_e,
        "fit_history_f": fit_hist_f,
        "cal_history_f": cal_hist_f,
        "p4a_calibration": {
            "A": dict(frozen_a["calibration"]),
            "B": {"branch_order_stat_quantile": q_p4a, "threshold": float(thr_b), "cal_rank": int(rank_b), "cal_scorable_n": int(n_cal_b)},
            "C": {"branch_order_stat_quantile": q_p4a, "threshold": float(thr_c), "cal_rank": int(rank_c), "cal_scorable_n": int(n_cal_c)},
            "D": {"branch_order_stat_quantile": q_p4a, "threshold": float(thr_d), "cal_rank": int(rank_d), "cal_scorable_n": int(n_cal_d)},
            "E": {"branch_order_stat_quantile": q_p4a, "threshold": float(thr_e), "cal_rank": int(rank_e), "cal_scorable_n": int(n_cal_e)},
            "F": {"branch_order_stat_quantile": q_p4a, "threshold": float(thr_f), "cal_rank": int(rank_f), "cal_scorable_n": int(n_cal_f)},
        },
        "joint_calibration": joint_calibration,
    }

    # Evaluate calibrated joint decisions on cal using exact frozen joint thresholds.
    cal_joint_by_group = _replay_joint_decisions(
        cal_records,
        cal_traces,
        proxy_t_dev,
        proxy_v_dev,
        timing,
        frozen_suite,
        cfg,
        use_fit_initial_history=True,
    )

    cal_pending = {
        "E": state_e_cal2.get_pending_regimes(),
        "F": state_f_cal2.get_pending_regimes(),
    }
    return frozen_suite, cal_p4a_by_group, cal_joint_by_group, early_cal_decs, cal_pending


def _replay_joint_decisions(
    records: Sequence[OnlineP4ACycleRecord],
    traces: Sequence[CausalCycleTrace],
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    timing: NominalTimingParams,
    frozen_suite: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    use_fit_initial_history: bool,
) -> dict[str, list[OnlineP4ADecision]]:
    """Replay dedicated joint-calibrated (P4A + Early) detectors for all 6 groups."""
    early_ref = frozen_suite["early_ref"]
    global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
    global_bank_2d = frozen_suite["global_bank_2d"]
    global_bank_exp = frozen_suite["global_bank_exp"]
    gmm_model = frozen_suite["gmm_model"]
    cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
    cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
    recent_bank_e = frozen_suite["recent_bank_e"]
    recent_bank_f_g = frozen_suite["recent_bank_f_global"]
    recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}
    two_tier_f = frozen_suite["two_tier_scales_f"]
    init_e = frozen_suite["fit_history_e"] if use_fit_initial_history else frozen_suite["cal_history_e"]
    init_f = frozen_suite["fit_history_f"] if use_fit_initial_history else frozen_suite["cal_history_f"]

    p4a_end_recs = [r.p4a_end_record for r in records]
    raw_a = score_p4a_detector(p4a_end_recs, frozen_suite["group_a_frozen"], cfg)

    out: dict[str, list[OnlineP4ADecision]] = {}
    for g, mname in GROUP_SPECS:
        jc = frozen_suite["joint_calibration"][g]
        j_thr = float(jc["joint_threshold"])
        p_scale = float(jc["p4a_fit_scale"])
        e_scale = float(jc["early_fit_scale"])
        p_thr = float(jc["p4a_joint_threshold"])
        e_thr = float(jc["early_joint_threshold"])

        early_decs = [
            score_early_branch(tr, early_ref, cfg, proxy_t=proxy_t, proxy_v=proxy_v, timing=timing, threshold=e_thr)
            for tr in traces
        ]

        if g == "A":
            p_decs = [_adapt_group_a_decision(d, r, threshold_override=p_thr) for d, r in zip(raw_a, records, strict=True)]
        elif g == "B":
            p_decs = [
                score_online_cycle(
                    r, group="B", method=mname, global_traj_ref=global_traj, global_bank=global_bank_2d, cfg=cfg, threshold=p_thr
                )
                for r in records
            ]
        elif g == "C":
            p_decs = [
                score_online_cycle(
                    r,
                    group="C",
                    method=mname,
                    global_traj_ref=global_traj,
                    global_bank=global_bank_exp,
                    cfg=cfg,
                    threshold=p_thr,
                    allow_expanded_dim=True,
                )
                for r in records
            ]
        elif g == "D":
            p_decs = [
                score_online_cycle(
                    r,
                    group="D",
                    method=mname,
                    global_traj_ref=global_traj,
                    global_bank=global_bank_2d,
                    cfg=cfg,
                    threshold=p_thr,
                    gmm_model=gmm_model,
                    cluster_traj_refs=cl_trajs,
                    cluster_banks=cl_banks,
                )
                for r in records
            ]
        elif g == "E":
            ctx_scaler = frozen_suite["context_scaler"]
            st_e = RecentConditionState(cfg, init_e)
            p_decs = []
            for r, ed in zip(records, early_decs, strict=True):
                pd_cur = score_online_cycle(
                    r,
                    group="E",
                    method=mname,
                    global_traj_ref=global_traj,
                    global_bank=global_bank_2d,
                    cfg=cfg,
                    threshold=p_thr,
                    context_scaler=ctx_scaler,
                    recent_bank_global=recent_bank_e,
                    recent_state=st_e,
                    update_recent_state=False,
                )
                # Update recent state strictly after scoring, rejecting early alarms as well.
                if pd_cur.scorable:
                    bin_res = _compute_cycle_bin_residuals(r, global_traj, global_bank_2d, cfg)
                    ctx_std = _standardize_context_vector(r.context, ctx_scaler) if r.depress_detected else ()
                    st_e.update_after_cycle(
                        rec=r,
                        cluster_id=None,
                        ctx_std=ctx_std,
                        bin_residuals_2d=bin_res,
                        scorable=pd_cur.scorable,
                        alarm=bool(pd_cur.alarm or ed.alarm),
                        unconfirmed_weak=pd_cur.unconfirmed_weak_signal,
                        regime_unknown=pd_cur.regime_unknown,
                        frozen_global_score=pd_cur.frozen_global_cycle_score,
                    )
                p_decs.append(pd_cur)
        else:
            st_f = RecentConditionState(cfg, init_f)
            valid_flags = {int(cid): True for cid in cl_banks}
            p_decs = []
            for r, ed in zip(records, early_decs, strict=True):
                pd_cur = score_online_cycle(
                    r,
                    group="F",
                    method=mname,
                    global_traj_ref=global_traj,
                    global_bank=global_bank_2d,
                    cfg=cfg,
                    threshold=p_thr,
                    gmm_model=gmm_model,
                    cluster_traj_refs=cl_trajs,
                    cluster_banks=cl_banks,
                    recent_bank_global=recent_bank_f_g,
                    recent_banks_by_cluster=recent_banks_f_c,
                    recent_state=st_f,
                    two_tier_scales=two_tier_f,
                    update_recent_state=False,
                )
                if pd_cur.scorable:
                    reg = assign_context_regime(r.context, gmm_model, valid_flags)
                    use_cl = reg.cluster_id is not None and not reg.used_global_fallback and reg.cluster_id in cl_banks
                    l_traj = cl_trajs[reg.cluster_id] if (use_cl and reg.cluster_id is not None) else global_traj
                    l_ref_bank = cl_banks[reg.cluster_id] if (use_cl and reg.cluster_id is not None) else global_bank_2d
                    bin_res = _compute_cycle_bin_residuals(r, l_traj, l_ref_bank, cfg)
                    st_f.update_after_cycle(
                        rec=r,
                        cluster_id=reg.cluster_id if use_cl else None,
                        ctx_std=reg.ctx_std,
                        bin_residuals_2d=bin_res,
                        scorable=pd_cur.scorable,
                        alarm=bool(pd_cur.alarm or ed.alarm),
                        unconfirmed_weak=pd_cur.unconfirmed_weak_signal,
                        regime_unknown=pd_cur.regime_unknown,
                        frozen_global_score=pd_cur.frozen_global_cycle_score,
                    )
                p_decs.append(pd_cur)

        out[g] = [
            combine_online_p4a_with_early_calibrated(
                pd_cur,
                ed_cur,
                rec_cur,
                p4a_fit_scale=p_scale,
                early_fit_scale=e_scale,
                joint_threshold=j_thr,
            )
            for pd_cur, ed_cur, rec_cur in zip(p_decs, early_decs, records, strict=True)
        ]
    return out


def replay_online_suite(
    eval_records: Sequence[OnlineP4ACycleRecord],
    eval_traces: Sequence[CausalCycleTrace],
    proxy_t: np.ndarray,
    proxy_v: np.ndarray,
    timing: NominalTimingParams,
    frozen_suite: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> tuple[
    dict[str, list[OnlineP4ADecision]],
    dict[str, list[OnlineP4ADecision]],
    list[BranchDecision],
    dict[str, list[PendingRegimeRecord]],
]:
    """Replay frozen six-group P4A-only, early-only, and joint-calibrated detectors on eval."""
    early_ref = frozen_suite["early_ref"]
    thr_early = float(frozen_suite["early_calibration"]["threshold_early_only"])
    early_eval_decs = [
        score_early_branch(tr, early_ref, cfg, proxy_t=proxy_t, proxy_v=proxy_v, timing=timing, threshold=thr_early)
        for tr in eval_traces
    ]

    global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
    global_bank_2d = frozen_suite["global_bank_2d"]
    global_bank_exp = frozen_suite["global_bank_exp"]
    gmm_model = frozen_suite["gmm_model"]
    cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
    cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
    recent_bank_e = frozen_suite["recent_bank_e"]
    recent_bank_f_g = frozen_suite["recent_bank_f_global"]
    recent_banks_f_c = {int(k): v for k, v in frozen_suite["recent_banks_f_cluster"].items()}
    two_tier_f = frozen_suite["two_tier_scales_f"]
    p4a_cals = frozen_suite["p4a_calibration"]

    raw_a = score_p4a_detector([r.p4a_end_record for r in eval_records], frozen_suite["group_a_frozen"], cfg)
    eval_a = [_adapt_group_a_decision(d, r) for d, r in zip(raw_a, eval_records, strict=True)]

    eval_b = [
        score_online_cycle(
            r,
            group="B",
            method="B_online_2d",
            global_traj_ref=global_traj,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=float(p4a_cals["B"]["threshold"]),
        )
        for r in eval_records
    ]

    eval_c = [
        score_online_cycle(
            r,
            group="C",
            method="C_online_adaptive_dim",
            global_traj_ref=global_traj,
            global_bank=global_bank_exp,
            cfg=cfg,
            threshold=float(p4a_cals["C"]["threshold"]),
            allow_expanded_dim=True,
        )
        for r in eval_records
    ]

    eval_d = [
        score_online_cycle(
            r,
            group="D",
            method="D_online_gmm_2d",
            global_traj_ref=global_traj,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=float(p4a_cals["D"]["threshold"]),
            gmm_model=gmm_model,
            cluster_traj_refs=cl_trajs,
            cluster_banks=cl_banks,
        )
        for r in eval_records
    ]

    state_e = RecentConditionState(cfg, frozen_suite["cal_history_e"])
    eval_e = [
        score_online_cycle(
            r,
            group="E",
            method="E_online_recent_2d",
            global_traj_ref=global_traj,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=float(p4a_cals["E"]["threshold"]),
            context_scaler=frozen_suite["context_scaler"],
            recent_bank_global=recent_bank_e,
            recent_state=state_e,
            update_recent_state=True,
        )
        for r in eval_records
    ]

    state_f = RecentConditionState(cfg, frozen_suite["cal_history_f"])
    eval_f = [
        score_online_cycle(
            r,
            group="F",
            method="F_online_full",
            global_traj_ref=global_traj,
            global_bank=global_bank_2d,
            cfg=cfg,
            threshold=float(p4a_cals["F"]["threshold"]),
            gmm_model=gmm_model,
            cluster_traj_refs=cl_trajs,
            cluster_banks=cl_banks,
            recent_bank_global=recent_bank_f_g,
            recent_banks_by_cluster=recent_banks_f_c,
            recent_state=state_f,
            two_tier_scales=two_tier_f,
            update_recent_state=True,
        )
        for r in eval_records
    ]

    eval_p4a_by_group = {
        "A": eval_a,
        "B": eval_b,
        "C": eval_c,
        "D": eval_d,
        "E": eval_e,
        "F": eval_f,
    }
    eval_joint_by_group = _replay_joint_decisions(
        eval_records,
        eval_traces,
        proxy_t,
        proxy_v,
        timing,
        frozen_suite,
        cfg,
        use_fit_initial_history=False,
    )
    eval_pending = {
        "E": state_e.get_pending_regimes(),
        "F": state_f.get_pending_regimes(),
    }
    return eval_p4a_by_group, eval_joint_by_group, early_eval_decs, eval_pending
