"""P4A-only temperature-rise feature extraction, shrinkage Mahalanobis distance, and fit-only selection.

Strictly isolates the P4A depressurization window [t_dep, t_dep + t_bump_tau) before unload bump B
and vacuum P4B, reusing causal timing and fresh temperature samples from ``dual_p4``.
"""

from __future__ import annotations

import itertools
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
    calibrate_order_stat_threshold,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateFeatureSpec:
    """Static metadata for one P4A candidate feature."""

    name: str
    category: str
    unit: str
    min_samples: int
    warming_sign: int


CANDIDATE_SPECS: dict[str, CandidateFeatureSpec] = {
    "max_rise_c": CandidateFeatureSpec("max_rise_c", "max_rise", "C", 1, 1),
    "net_rise_c": CandidateFeatureSpec("net_rise_c", "net_rise", "C", 1, 1),
    "mean_rise_c": CandidateFeatureSpec("mean_rise_c", "mean_rise", "C", 1, 1),
    "p4a_internal_delta_c": CandidateFeatureSpec("p4a_internal_delta_c", "internal_delta", "C", 2, 1),
    "robust_slope_c_per_s": CandidateFeatureSpec("robust_slope_c_per_s", "robust_slope", "C/s", 2, 1),
    "max_adj_rise_rate_c_per_s": CandidateFeatureSpec("max_adj_rise_rate_c_per_s", "max_adj_rate", "C/s", 2, 1),
    "pos_excess_area_cs": CandidateFeatureSpec("pos_excess_area_cs", "pos_area", "C*s", 2, 1),
    "pos_excess_dur_s": CandidateFeatureSpec("pos_excess_dur_s", "pos_dur", "s", 2, 1),
    "persist_second_rise_c": CandidateFeatureSpec("persist_second_rise_c", "persistence_level", "C", 2, 1),
    "persist_pos_step_frac": CandidateFeatureSpec("persist_pos_step_frac", "persistence_step", "frac", 2, 1),
    "traj_delta_dev_max_c": CandidateFeatureSpec("traj_delta_dev_max_c", "traj_delta_dev", "C", 1, 1),
    "traj_abs_dev_max_c": CandidateFeatureSpec("traj_abs_dev_max_c", "traj_abs_dev", "C", 1, 1),
    "t_pre_temp_c": CandidateFeatureSpec("t_pre_temp_c", "temp_baseline", "C", 1, 0),
}


@dataclass(frozen=True)
class P4ACycleRecord:
    """Strict pre-unload P4A fresh-sample record for one cycle."""

    cycle_idx: int
    t_cure_start: float
    depress_detected: bool
    t_depress_start: float | None
    depress_rel_s: float | None
    t_bump_tau: int | None
    p4a_confirmed: bool
    p4a_duration_s: float | None
    t_p4a_confirm: float | None
    confirm_rel_cure_s: float | None
    confirm_rel_dep_s: float | None
    t_pre_temp_c: float
    t_pre_age_s: float
    pre30_fresh_n: int
    t_pre_used_fallback: bool
    p4a_samples: tuple[FreshSample, ...]
    p4a_max_gap_s: float
    b_p4b_intrusion_count: int
    unscorable_base_reason: str


@dataclass(frozen=True)
class P4ATrajectoryReference:
    """Fit-only P4A normal median trajectories estimated strictly from fresh P4A samples."""

    max_tau_s: int
    min_supported_tau: int
    max_supported_tau: int
    delta_median_curve: np.ndarray
    temp_median_curve: np.ndarray
    bin_counts: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tau_s": int(self.max_tau_s),
            "min_supported_tau": int(self.min_supported_tau),
            "max_supported_tau": int(self.max_supported_tau),
            "delta_median_curve": self.delta_median_curve.tolist(),
            "temp_median_curve": self.temp_median_curve.tolist(),
            "bin_counts": self.bin_counts.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> P4ATrajectoryReference:
        return cls(
            max_tau_s=int(payload["max_tau_s"]),
            min_supported_tau=int(payload["min_supported_tau"]),
            max_supported_tau=int(payload["max_supported_tau"]),
            delta_median_curve=np.asarray(payload["delta_median_curve"], dtype=np.float64),
            temp_median_curve=np.asarray(payload["temp_median_curve"], dtype=np.float64),
            bin_counts=np.asarray(payload["bin_counts"], dtype=np.int64),
        )


@dataclass(frozen=True)
class ShrinkageMDModel:
    """Standardized Ledoit-Wolf shrinkage Mahalanobis distance model."""

    feature_names: tuple[str, ...]
    warming_signs: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    covariance: np.ndarray
    precision: np.ndarray
    shrinkage_lw_raw: float
    shrinkage_used: float
    min_eigenvalue: float
    max_eigenvalue: float
    cond_number: float
    fit_valid_n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "warming_signs": self.warming_signs.astype(int).tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "covariance": self.covariance.tolist(),
            "precision": self.precision.tolist(),
            "shrinkage_lw_raw": float(self.shrinkage_lw_raw),
            "shrinkage_used": float(self.shrinkage_used),
            "min_eigenvalue": float(self.min_eigenvalue),
            "max_eigenvalue": float(self.max_eigenvalue),
            "cond_number": float(self.cond_number),
            "fit_valid_n": int(self.fit_valid_n),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShrinkageMDModel:
        return cls(
            feature_names=tuple(str(x) for x in payload["feature_names"]),
            warming_signs=np.asarray(payload["warming_signs"], dtype=np.int64),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            covariance=np.asarray(payload["covariance"], dtype=np.float64),
            precision=np.asarray(payload["precision"], dtype=np.float64),
            shrinkage_lw_raw=float(payload["shrinkage_lw_raw"]),
            shrinkage_used=float(payload["shrinkage_used"]),
            min_eigenvalue=float(payload["min_eigenvalue"]),
            max_eigenvalue=float(payload["max_eigenvalue"]),
            cond_number=float(payload["cond_number"]),
            fit_valid_n=int(payload["fit_valid_n"]),
        )


@dataclass(frozen=True)
class P4ADecision:
    """Whole-P4A cycle decision reported strictly at end-of-P4A confirmation timestamp."""

    scorable: bool
    alarm: bool
    confirm_t_sec: float | None
    confirm_rel_cure_s: float | None
    confirm_rel_dep_s: float | None
    confirm_phase: str
    trigger_signal: str
    cycle_score: float
    threshold: float | None
    n_p4a_samples: int
    z_scores: tuple[float, ...]
    direction_class: str
    miss_or_unscorable_reason: str = ""


def _deduplicate_ascending_samples(samples: Sequence[FreshSample]) -> tuple[FreshSample, ...]:
    """Ensure fresh samples are finite and strictly ascending in timestamp."""
    ordered = sorted(
        (s for s in samples if math.isfinite(s.t_sec) and math.isfinite(s.val) and math.isfinite(s.rel_s)),
        key=lambda item: item.t_sec,
    )
    dedup: list[FreshSample] = []
    for item in ordered:
        if dedup and abs(item.t_sec - dedup[-1].t_sec) <= 1e-12:
            dedup[-1] = item
        else:
            dedup.append(item)
    return tuple(dedup)


def _max_gap_in_window(t_start: float, t_end: float, samples: Sequence[FreshSample]) -> float:
    """Compute maximum time gap across [t_start, t_end] among fresh samples."""
    if not samples:
        return max(0.0, float(t_end - t_start))
    pts = [float(t_start)] + [float(s.t_sec) for s in samples] + [float(t_end)]
    diffs = [pts[i] - pts[i - 1] for i in range(1, len(pts)) if pts[i] >= pts[i - 1]]
    return float(max(diffs)) if diffs else 0.0


def extract_p4a_cycle_record(
    trace: CausalCycleTrace,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    cfg: Mapping[str, Any],
) -> P4ACycleRecord:
    """Build a strict pre-unload P4A fresh-sample record from a causal dual_p4 trace.

    P4A strictly covers [t_depress_start, t_depress_start + t_bump_tau) and excludes
    all B_unload and P4B samples. If depressurization or unload bump is not causally
    confirmed, the record is marked unconfirmed so B/P4B can never bleed in.
    """
    pre_win = float(cfg["p4a_features"]["pre_window_sec"])

    if not trace.depress_detected or trace.t_depress_start is None or trace.depress_rel_s is None:
        return P4ACycleRecord(
            cycle_idx=int(trace.cycle_idx),
            t_cure_start=float(trace.t_cure_start),
            depress_detected=False,
            t_depress_start=None,
            depress_rel_s=None,
            t_bump_tau=None,
            p4a_confirmed=False,
            p4a_duration_s=None,
            t_p4a_confirm=None,
            confirm_rel_cure_s=None,
            confirm_rel_dep_s=None,
            t_pre_temp_c=float("nan"),
            t_pre_age_s=float("inf"),
            pre30_fresh_n=0,
            t_pre_used_fallback=False,
            p4a_samples=(),
            p4a_max_gap_s=float("nan"),
            b_p4b_intrusion_count=0,
            unscorable_base_reason="depress_start_not_detected",
        )

    t_dep = float(trace.t_depress_start)
    pre_lo = int(np.searchsorted(temp_t, t_dep - pre_win, side="left"))
    pre_hi = int(np.searchsorted(temp_t, t_dep, side="right"))
    pre_vals = temp_v[pre_lo:pre_hi]
    pre30_n = int(np.sum(np.isfinite(pre_vals)))
    t_pre = float(trace.t_pre_temp_c)
    used_fb = bool(pre30_n == 0 and math.isfinite(t_pre))

    if trace.t_bump_tau is None or int(trace.t_bump_tau) <= 0:
        return P4ACycleRecord(
            cycle_idx=int(trace.cycle_idx),
            t_cure_start=float(trace.t_cure_start),
            depress_detected=True,
            t_depress_start=t_dep,
            depress_rel_s=float(trace.depress_rel_s),
            t_bump_tau=trace.t_bump_tau,
            p4a_confirmed=False,
            p4a_duration_s=None,
            t_p4a_confirm=None,
            confirm_rel_cure_s=None,
            confirm_rel_dep_s=None,
            t_pre_temp_c=t_pre,
            t_pre_age_s=float(trace.t_pre_age_s),
            pre30_fresh_n=pre30_n,
            t_pre_used_fallback=used_fb,
            p4a_samples=(),
            p4a_max_gap_s=float("nan"),
            b_p4b_intrusion_count=0,
            unscorable_base_reason="p4a_bump_not_detected",
        )

    p4a_dur = float(trace.t_bump_tau)
    t_p4a_end = t_dep + p4a_dur
    # Strictly half-open [t_dep, t_p4a_end): zero B_unload or P4B samples can enter.
    raw_p4a = [
        s
        for s in trace.tail_samples
        if (s.t_sec >= t_dep - 1e-12) and (s.t_sec < t_p4a_end - 1e-12) and (0.0 <= s.rel_s < p4a_dur)
    ]
    p4a_samples = _deduplicate_ascending_samples(raw_p4a)
    intrusions = sum(1 for s in p4a_samples if s.t_sec >= t_p4a_end or s.rel_s >= p4a_dur)

    if not math.isfinite(t_pre):
        base_reason = "missing_t_pre"
    elif len(p4a_samples) == 0:
        base_reason = "zero_p4a_fresh_samples"
    else:
        base_reason = ""

    return P4ACycleRecord(
        cycle_idx=int(trace.cycle_idx),
        t_cure_start=float(trace.t_cure_start),
        depress_detected=True,
        t_depress_start=t_dep,
        depress_rel_s=float(trace.depress_rel_s),
        t_bump_tau=int(trace.t_bump_tau),
        p4a_confirmed=True,
        p4a_duration_s=p4a_dur,
        t_p4a_confirm=t_p4a_end,
        confirm_rel_cure_s=float(trace.depress_rel_s) + p4a_dur,
        confirm_rel_dep_s=p4a_dur,
        t_pre_temp_c=t_pre,
        t_pre_age_s=float(trace.t_pre_age_s),
        pre30_fresh_n=pre30_n,
        t_pre_used_fallback=used_fb,
        p4a_samples=p4a_samples,
        p4a_max_gap_s=_max_gap_in_window(t_dep, t_p4a_end, p4a_samples),
        b_p4b_intrusion_count=int(intrusions),
        unscorable_base_reason=base_reason,
    )


def inject_generic_warming_ramp(
    records: Sequence[P4ACycleRecord],
    *,
    amplitude_c: float,
    delay_frac: float = 0.0,
) -> list[P4ACycleRecord]:
    """Superimpose a generic linear weak warming ramp onto real fresh P4A samples only.

    Leaves T_pre, timestamps, phase durations, and unscorable records untouched.
    Never uses any real leak waveform template.
    """
    amp = float(amplitude_c)
    d_frac = float(delay_frac)
    denom = max(1e-6, 1.0 - d_frac)
    out: list[P4ACycleRecord] = []
    for rec in records:
        if not rec.p4a_confirmed or rec.p4a_duration_s is None or not rec.p4a_samples:
            out.append(rec)
            continue
        dur = float(rec.p4a_duration_s)
        shifted: list[FreshSample] = []
        for s in rec.p4a_samples:
            u = float(s.rel_s) / dur if dur > 0.0 else 0.0
            frac = min(1.0, max(0.0, (u - d_frac) / denom))
            shifted.append(
                FreshSample(
                    sample_idx=s.sample_idx,
                    t_sec=s.t_sec,
                    rel_s=s.rel_s,
                    val=float(s.val) + amp * frac,
                )
            )
        out.append(
            P4ACycleRecord(
                cycle_idx=rec.cycle_idx,
                t_cure_start=rec.t_cure_start,
                depress_detected=rec.depress_detected,
                t_depress_start=rec.t_depress_start,
                depress_rel_s=rec.depress_rel_s,
                t_bump_tau=rec.t_bump_tau,
                p4a_confirmed=rec.p4a_confirmed,
                p4a_duration_s=rec.p4a_duration_s,
                t_p4a_confirm=rec.t_p4a_confirm,
                confirm_rel_cure_s=rec.confirm_rel_cure_s,
                confirm_rel_dep_s=rec.confirm_rel_dep_s,
                t_pre_temp_c=rec.t_pre_temp_c,
                t_pre_age_s=rec.t_pre_age_s,
                pre30_fresh_n=rec.pre30_fresh_n,
                t_pre_used_fallback=rec.t_pre_used_fallback,
                p4a_samples=tuple(shifted),
                p4a_max_gap_s=rec.p4a_max_gap_s,
                b_p4b_intrusion_count=rec.b_p4b_intrusion_count,
                unscorable_base_reason=rec.unscorable_base_reason,
            )
        )
    return out


def fit_p4a_trajectory_reference(
    fit_records: Sequence[P4ACycleRecord],
    cfg: Mapping[str, Any],
) -> P4ATrajectoryReference:
    """Fit P4A normal delta and absolute temperature trajectories from fresh P4A samples only."""
    fcfg = cfg["p4a_features"]
    max_tau = int(fcfg["traj_max_tau_sec"])
    half_win = float(fcfg["traj_half_window_sec"])
    min_bin = int(fcfg["traj_min_bin_samples"])

    taus: list[float] = []
    deltas: list[float] = []
    temps: list[float] = []
    for rec in fit_records:
        if not rec.p4a_confirmed or not math.isfinite(rec.t_pre_temp_c) or not rec.p4a_samples:
            continue
        for s in rec.p4a_samples:
            if 0.0 <= s.rel_s <= float(max_tau) and math.isfinite(s.val):
                taus.append(float(s.rel_s))
                deltas.append(float(s.val - rec.t_pre_temp_c))
                temps.append(float(s.val))

    if len(taus) < min_bin:
        raise ValueError(f"Insufficient fresh P4A samples ({len(taus)}) to fit P4A trajectory reference")

    tau_arr = np.asarray(taus, dtype=np.float64)
    delta_arr = np.asarray(deltas, dtype=np.float64)
    temp_arr = np.asarray(temps, dtype=np.float64)

    delta_curve = np.full(max_tau + 1, np.nan, dtype=np.float64)
    temp_curve = np.full(max_tau + 1, np.nan, dtype=np.float64)
    counts = np.zeros(max_tau + 1, dtype=np.int64)

    for tau in range(max_tau + 1):
        mask = np.abs(tau_arr - float(tau)) <= half_win
        cnt = int(np.sum(mask))
        counts[tau] = cnt
        if cnt >= min_bin:
            delta_curve[tau] = float(np.median(delta_arr[mask]))
            temp_curve[tau] = float(np.median(temp_arr[mask]))

    supported = np.flatnonzero(np.isfinite(delta_curve) & np.isfinite(temp_curve))
    if len(supported) == 0:
        # Fallback for tiny synthetic datasets: global median over all observed P4A samples.
        med_d = float(np.median(delta_arr))
        med_t = float(np.median(temp_arr))
        lo_t = max(0, int(math.floor(float(np.min(tau_arr)))))
        hi_t = min(max_tau, max(lo_t, int(math.ceil(float(np.max(tau_arr))))))
        delta_curve[lo_t : hi_t + 1] = med_d
        temp_curve[lo_t : hi_t + 1] = med_t
        supported = np.arange(lo_t, hi_t + 1, dtype=np.int64)

    min_sup = int(supported[0])
    max_sup = int(supported[-1])

    # Linearly bridge any isolated internal sparse bin strictly within [min_sup, max_sup].
    if max_sup > min_sup:
        grid = np.arange(min_sup, max_sup + 1, dtype=np.float64)
        valid_d = np.isfinite(delta_curve[min_sup : max_sup + 1])
        if not np.all(valid_d):
            delta_curve[min_sup : max_sup + 1] = np.interp(
                grid, grid[valid_d], delta_curve[min_sup : max_sup + 1][valid_d]
            )
        valid_t = np.isfinite(temp_curve[min_sup : max_sup + 1])
        if not np.all(valid_t):
            temp_curve[min_sup : max_sup + 1] = np.interp(
                grid, grid[valid_t], temp_curve[min_sup : max_sup + 1][valid_t]
            )

    return P4ATrajectoryReference(
        max_tau_s=max_tau,
        min_supported_tau=min_sup,
        max_supported_tau=max_sup,
        delta_median_curve=delta_curve,
        temp_median_curve=temp_curve,
        bin_counts=counts,
    )


def _lookup_p4a_curve(tau_s: float, curve: np.ndarray, min_sup: int, max_sup: int) -> float:
    """Evaluate a 1-second P4A reference curve at fractional offset tau_s clamped to fit support."""
    if not math.isfinite(tau_s):
        return float("nan")
    q = min(max(float(tau_s), float(min_sup)), float(max_sup))
    lo = int(math.floor(q))
    hi = min(lo + 1, max_sup)
    v_lo = float(curve[lo])
    v_hi = float(curve[hi])
    if math.isfinite(v_lo) and math.isfinite(v_hi):
        return v_lo + (q - float(lo)) * (v_hi - v_lo)
    return v_lo if math.isfinite(v_lo) else v_hi


def _piecewise_positive_area_and_duration(
    ts: np.ndarray,
    deltas: np.ndarray,
    dur_margin_c: float,
) -> tuple[float, float]:
    """Compute exact analytical positive-excess integral (C*s) and duration above margin (s)."""
    area = 0.0
    dur = 0.0
    for k in range(1, len(ts)):
        dt = float(ts[k] - ts[k - 1])
        if dt <= 0.0:
            continue
        a = float(deltas[k - 1])
        b = float(deltas[k])
        # Exact integral of max(0, linear(a, b)) over [0, dt]
        if a >= 0.0 and b >= 0.0:
            area += 0.5 * (a + b) * dt
        elif a > 0.0 and b < 0.0:
            area += 0.5 * a * (dt * (a / (a - b)))
        elif a < 0.0 and b > 0.0:
            area += 0.5 * b * (dt * (b / (b - a)))

        # Exact duration where linear(a, b) > dur_margin_c
        aa = a - dur_margin_c
        bb = b - dur_margin_c
        if aa > 0.0 and bb > 0.0:
            dur += dt
        elif aa > 0.0 and bb <= 0.0:
            dur += dt * (aa / (aa - bb))
        elif aa <= 0.0 and bb > 0.0:
            dur += dt * (bb / (bb - aa))
    return float(area), float(dur)


def extract_p4a_feature_row(
    rec: P4ACycleRecord,
    traj_ref: P4ATrajectoryReference,
    candidate_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute all requested candidate P4A features for one cycle using real fresh samples only."""
    fcfg = cfg["p4a_features"]
    min_slope_dt = float(fcfg["min_slope_dt_sec"])
    min_span = float(fcfg["min_span_sec"])
    pos_margin = float(fcfg["pos_dur_margin_c"])

    vals: dict[str, float] = {name: float("nan") for name in candidate_names}
    if not rec.p4a_confirmed or not math.isfinite(rec.t_pre_temp_c):
        return np.array([vals[name] for name in candidate_names], dtype=np.float64)

    samples = _deduplicate_ascending_samples(rec.p4a_samples)
    m = len(samples)
    if m == 0:
        return np.array([vals[name] for name in candidate_names], dtype=np.float64)

    ts = np.array([float(s.t_sec) for s in samples], dtype=np.float64)
    taus = np.array([float(s.rel_s) for s in samples], dtype=np.float64)
    temps = np.array([float(s.val) for s in samples], dtype=np.float64)
    t_pre = float(rec.t_pre_temp_c)
    deltas = temps - t_pre

    # Single-sample-capable features (m >= 1)
    vals["max_rise_c"] = float(np.max(deltas))
    vals["net_rise_c"] = float(deltas[-1])
    vals["mean_rise_c"] = float(np.mean(deltas))
    vals["t_pre_temp_c"] = t_pre

    traj_d_res = [
        float(deltas[k])
        - _lookup_p4a_curve(
            float(taus[k]),
            traj_ref.delta_median_curve,
            traj_ref.min_supported_tau,
            traj_ref.max_supported_tau,
        )
        for k in range(m)
    ]
    traj_t_res = [
        float(temps[k])
        - _lookup_p4a_curve(
            float(taus[k]),
            traj_ref.temp_median_curve,
            traj_ref.min_supported_tau,
            traj_ref.max_supported_tau,
        )
        for k in range(m)
    ]
    vals["traj_delta_dev_max_c"] = float(np.max(traj_d_res)) if all(math.isfinite(x) for x in traj_d_res) else float("nan")
    vals["traj_abs_dev_max_c"] = float(np.max(traj_t_res)) if all(math.isfinite(x) for x in traj_t_res) else float("nan")

    # Multi-sample temporal features (strictly m >= 2 real fresh samples; zero held-value fabrication)
    span_s = float(ts[-1] - ts[0]) if m >= 2 else 0.0
    if m >= 2 and span_s >= min_span:
        vals["p4a_internal_delta_c"] = float(temps[-1] - temps[0])

        # Theil-Sen median pairwise slope over all real pairs with dt >= min_slope_dt
        pair_slopes: list[float] = []
        for i in range(m):
            for j in range(i + 1, m):
                dt = float(ts[j] - ts[i])
                if dt >= min_slope_dt:
                    pair_slopes.append(float((temps[j] - temps[i]) / dt))
        if pair_slopes:
            vals["robust_slope_c_per_s"] = float(np.median(pair_slopes))

        # Maximum adjacent pairwise heating rate over real adjacent fresh samples
        adj_rates: list[float] = []
        pos_steps = 0
        valid_steps = 0
        for k in range(1, m):
            dt = float(ts[k] - ts[k - 1])
            if dt >= min_slope_dt:
                d_temp = float(temps[k] - temps[k - 1])
                adj_rates.append(d_temp / dt)
                valid_steps += 1
                if d_temp > 0.0:
                    pos_steps += 1
        if adj_rates:
            vals["max_adj_rise_rate_c_per_s"] = float(np.max(adj_rates))
            vals["persist_pos_step_frac"] = float(pos_steps) / float(valid_steps)

        area_cs, dur_s = _piecewise_positive_area_and_duration(ts, deltas, pos_margin)
        vals["pos_excess_area_cs"] = area_cs
        vals["pos_excess_dur_s"] = dur_s

        sorted_desc = np.sort(deltas)[::-1]
        vals["persist_second_rise_c"] = float(sorted_desc[1])

    return np.array([vals[name] for name in candidate_names], dtype=np.float64)


def compute_p4a_features_matrix(
    records: Sequence[P4ACycleRecord],
    traj_ref: P4ATrajectoryReference,
    candidate_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute the (N, K) candidate feature matrix across a sequence of P4A cycle records."""
    n = len(records)
    k = len(candidate_names)
    if n == 0:
        return np.empty((0, k), dtype=np.float64)
    mat = np.full((n, k), np.nan, dtype=np.float64)
    for i, rec in enumerate(records):
        mat[i, :] = extract_p4a_feature_row(rec, traj_ref, candidate_names, cfg)
    return mat


def _ledoit_wolf_shrinkage_to_identity(z: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute closed-form Ledoit-Wolf (2004) shrinkage weight toward identity on standardized Z."""
    n, p = z.shape
    if p == 1:
        return 0.0, np.ones((1, 1), dtype=np.float64)
    s_mle = (z.T @ z) / float(n)
    s_unb = (z.T @ z) / float(max(1, n - 1))
    mu = float(np.trace(s_mle)) / float(p)
    diff = s_mle - mu * np.eye(p, dtype=np.float64)
    delta2 = float(np.sum(diff * diff)) / float(p)
    if delta2 <= 1e-12:
        return 1.0, s_unb
    row_sq = np.sum(z * z, axis=1)
    s_mle_frob2 = float(np.sum(s_mle * s_mle))
    beta2 = max(0.0, (float(np.sum(row_sq * row_sq)) - float(n) * s_mle_frob2)) / float(n * n * p)
    lw = min(beta2, delta2) / delta2
    return float(min(1.0, max(0.0, lw))), s_unb


def fit_shrinkage_md(
    x: np.ndarray,
    feature_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> ShrinkageMDModel:
    """Fit standardized Ledoit-Wolf shrinkage Mahalanobis parameters on finite normal rows."""
    mcfg = cfg["md_model"]
    min_std = float(mcfg["min_feature_std"])
    min_shrink = float(mcfg["min_shrinkage"])
    max_shrink = float(mcfg["max_shrinkage"])

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_names):
        raise ValueError(f"Expected 2D matrix with {len(feature_names)} columns, got {arr.shape}")
    valid_mask = np.all(np.isfinite(arr), axis=1)
    x_val = arr[valid_mask]
    n_valid, p = x_val.shape
    if n_valid < max(5, p + 2):
        raise ValueError(f"Insufficient finite normal rows ({n_valid}) for {p}D shrinkage MD")

    mean = np.mean(x_val, axis=0)
    std = np.std(x_val, axis=0, ddof=1)
    bad = [feature_names[j] for j in range(p) if not math.isfinite(float(std[j])) or float(std[j]) <= min_std]
    if bad:
        raise ValueError(f"Constant or degenerate feature(s) in fit fold: {bad}")

    z = (x_val - mean) / std
    if p == 1:
        lw_raw = 0.0
        lam = 0.0
        cov = np.ones((1, 1), dtype=np.float64)
    else:
        lw_raw, s_unb = _ledoit_wolf_shrinkage_to_identity(z)
        lam = min(max_shrink, max(min_shrink, lw_raw))
        cov = (1.0 - lam) * s_unb + lam * np.eye(p, dtype=np.float64)
        cov = 0.5 * (cov + cov.T)

    # Verify strict positive definiteness and compute precision spectrum.
    np.linalg.cholesky(cov)
    prec = np.linalg.inv(cov)
    prec = 0.5 * (prec + prec.T)
    eigs = np.linalg.eigvalsh(cov)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    cond = float(max_eig / min_eig) if min_eig > 0.0 else float("inf")

    signs = np.array([CANDIDATE_SPECS[name].warming_sign for name in feature_names], dtype=np.int64)
    return ShrinkageMDModel(
        feature_names=tuple(feature_names),
        warming_signs=signs,
        mean=mean,
        std=std,
        covariance=cov,
        precision=prec,
        shrinkage_lw_raw=float(lw_raw),
        shrinkage_used=float(lam),
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        cond_number=cond,
        fit_valid_n=int(n_valid),
    )


def solve_positive_cone_md(
    z: np.ndarray,
    cov: np.ndarray,
    signs: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-11,
) -> np.ndarray:
    """Compute exact dual cone-projected one-sided Mahalanobis distance.

    For warming features (signs[j] == +1), solves for each standardized vector z:
        D_pos(z) = min_{u <= 0} sqrt((z - u)^T cov^{-1} (z - u))
                 = max_{w >= 0, w^T cov w <= 1} max(0, w^T z)
    via strictly convex Gauss-Seidel coordinate descent on
        min_{w: signs * w >= 0} 0.5 * w^T cov w - w^T z.
    Properties:
      - Exact identity D_pos(z) == max(0, z) for p = 1.
      - Monotone non-decreasing in every positive-direction coordinate.
      - Equals ordinary Mahalanobis sqrt(z^T cov^{-1} z) whenever cov^{-1} z >= 0.
      - Zero on pure cooling vectors (all z_j <= 0 for positive-sign features).
      - No 1/(1 - rho^2) blowup when one correlated feature cools while another is slightly positive.
    """
    n, p = z.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if p == 1:
        s0 = int(signs[0])
        c0 = float(cov[0, 0])
        scale = 1.0 / math.sqrt(c0) if c0 > 0.0 else 0.0
        if s0 > 0:
            return np.maximum(0.0, z[:, 0]) * scale
        if s0 < 0:
            return np.maximum(0.0, -z[:, 0]) * scale
        return np.abs(z[:, 0]) * scale

    if np.all(signs == 0):
        prec = np.linalg.inv(cov)
        d2 = np.maximum(0.0, np.einsum("ij,jk,ik->i", z, prec, z))
        return np.sqrt(d2)

    w = np.zeros((n, p), dtype=np.float64)
    diag = np.diag(cov)
    for _ in range(max_iter):
        max_diff = 0.0
        for j in range(p):
            col_dot = w @ cov[:, j] - w[:, j] * diag[j]
            w_new = (z[:, j] - col_dot) / diag[j]
            sj = int(signs[j])
            if sj > 0:
                w_new = np.maximum(0.0, w_new)
            elif sj < 0:
                w_new = np.minimum(0.0, w_new)
            diff = float(np.max(np.abs(w_new - w[:, j])))
            if diff > max_diff:
                max_diff = diff
            w[:, j] = w_new
        if max_diff <= tol:
            break

    d2 = np.maximum(0.0, np.einsum("ij,jk,ik->i", w, cov, w))
    return np.sqrt(d2)


def classify_z_direction(z_row: np.ndarray, signs: np.ndarray) -> str:
    """Summarize empirical anomaly direction across warming features for one cycle."""
    if not np.all(np.isfinite(z_row)):
        return "unscorable"
    warming_idx = np.flatnonzero(signs > 0)
    if len(warming_idx) == 0:
        return "context_only"
    zw = z_row[warming_idx]
    if bool(np.all(zw > 0.0)):
        return "all_warming"
    if bool(np.all(zw <= 0.0)):
        return "cooling_or_flat"
    if float(np.mean(zw)) > 0.0:
        return "mixed_net_warming"
    return "mixed_net_cooling"


def score_shrinkage_md(
    x: np.ndarray,
    model: ShrinkageMDModel,
    cfg: Mapping[str, Any],
    *,
    direction_mode: str = "pos_rise",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score matrix X under two-sided or positive-heating-constrained shrinkage MD.

    Returns ``(scores, scorable_mask, z_matrix)``. Unscorable rows always receive NaN.
    """
    arr = np.asarray(x, dtype=np.float64)
    n, p = arr.shape
    if p != len(model.feature_names):
        raise ValueError(f"Expected {len(model.feature_names)} columns, got {p}")
    scorable = np.all(np.isfinite(arr), axis=1)
    scores = np.full(n, np.nan, dtype=np.float64)
    z_mat = np.full((n, p), np.nan, dtype=np.float64)
    if not np.any(scorable):
        return scores, scorable, z_mat

    z_ok = (arr[scorable] - model.mean) / model.std
    z_mat[scorable] = z_ok

    if direction_mode == "two_sided":
        d2 = np.maximum(0.0, np.einsum("ij,jk,ik->i", z_ok, model.precision, z_ok))
        scores[scorable] = np.sqrt(d2)
    elif direction_mode == "pos_rise":
        mcfg = cfg["md_model"]
        scores[scorable] = solve_positive_cone_md(
            z_ok,
            model.covariance,
            model.warming_signs,
            max_iter=int(mcfg["cone_max_iter"]),
            tol=float(mcfg["cone_tol"]),
        )
    else:
        raise ValueError(f"Unsupported direction_mode: {direction_mode!r}")
    return scores, scorable, z_mat


def _build_unscorable_reason(rec: P4ACycleRecord, feature_names: Sequence[str], row_vals: np.ndarray) -> str:
    """Explain precisely why a cycle is unscorable for a given feature subset."""
    if rec.unscorable_base_reason:
        return rec.unscorable_base_reason
    needs_two = any(CANDIDATE_SPECS[f].min_samples >= 2 for f in feature_names)
    if needs_two and len(rec.p4a_samples) < 2:
        return "insufficient_p4a_fresh_samples_lt_2"
    missing_feats = [f for f, v in zip(feature_names, row_vals, strict=True) if not math.isfinite(float(v))]
    if missing_feats:
        return f"nonfinite_features:{'+'.join(missing_feats)}"
    return "unscorable_unknown"


def fit_and_calibrate_p4a_detector(
    fit_records: Sequence[P4ACycleRecord],
    cal_records: Sequence[P4ACycleRecord],
    feature_names: Sequence[str],
    direction_mode: str,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], list[P4ADecision]]:
    """Fit P4A trajectory + shrinkage MD strictly on fit, calibrate order-stat threshold strictly on cal."""
    feat_tuple = tuple(feature_names)
    traj_ref = fit_p4a_trajectory_reference(fit_records, cfg)
    x_fit = compute_p4a_features_matrix(fit_records, traj_ref, feat_tuple, cfg)
    md_model = fit_shrinkage_md(x_fit, feat_tuple, cfg)

    x_cal = compute_p4a_features_matrix(cal_records, traj_ref, feat_tuple, cfg)
    cal_scores, cal_scorable, _ = score_shrinkage_md(x_cal, md_model, cfg, direction_mode=direction_mode)

    q_branch = float(cfg["calibration"]["branch_order_stat_quantile"])
    thr, rank_1b, n_cal_sc = calibrate_order_stat_threshold(cal_scores[cal_scorable], q_branch)

    frozen = {
        "feature_names": list(feat_tuple),
        "direction_mode": str(direction_mode),
        "traj_ref": traj_ref.to_dict(),
        "md_model": md_model.to_dict(),
        "calibration": {
            "branch_order_stat_quantile": q_branch,
            "threshold": float(thr),
            "cal_rank": int(rank_1b),
            "cal_scorable_n": int(n_cal_sc),
            "cal_total_n": int(len(cal_records)),
        },
    }
    cal_decisions = score_p4a_detector(cal_records, frozen, cfg)
    return frozen, cal_decisions


def score_p4a_detector(
    records: Sequence[P4ACycleRecord],
    frozen_detector: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> list[P4ADecision]:
    """Score cycles using a frozen P4A shrinkage MD model; report alarms strictly at P4A_end."""
    feat_names = tuple(str(x) for x in frozen_detector["feature_names"])
    direction_mode = str(frozen_detector["direction_mode"])
    traj_ref = P4ATrajectoryReference.from_dict(frozen_detector["traj_ref"])
    md_model = ShrinkageMDModel.from_dict(frozen_detector["md_model"])
    thr = float(frozen_detector["calibration"]["threshold"])

    x = compute_p4a_features_matrix(records, traj_ref, feat_names, cfg)
    scores, scorable_mask, z_mat = score_shrinkage_md(x, md_model, cfg, direction_mode=direction_mode)

    decisions: list[P4ADecision] = []
    for i, rec in enumerate(records):
        sc = bool(scorable_mask[i])
        val = float(scores[i])
        z_row = z_mat[i]
        dir_cls = classify_z_direction(z_row, md_model.warming_signs)
        if not sc:
            decisions.append(
                P4ADecision(
                    scorable=False,
                    alarm=False,
                    confirm_t_sec=None,
                    confirm_rel_cure_s=None,
                    confirm_rel_dep_s=None,
                    confirm_phase="none",
                    trigger_signal="none",
                    cycle_score=float("nan"),
                    threshold=thr,
                    n_p4a_samples=len(rec.p4a_samples),
                    z_scores=tuple(float(v) for v in z_row),
                    direction_class=dir_cls,
                    miss_or_unscorable_reason=_build_unscorable_reason(rec, feat_names, x[i]),
                )
            )
            continue

        is_alarm = bool(val > thr)
        if is_alarm:
            decisions.append(
                P4ADecision(
                    scorable=True,
                    alarm=True,
                    confirm_t_sec=rec.t_p4a_confirm,
                    confirm_rel_cure_s=rec.confirm_rel_cure_s,
                    confirm_rel_dep_s=rec.confirm_rel_dep_s,
                    confirm_phase="P4A_end",
                    trigger_signal=f"p4a_md_{direction_mode}_{len(feat_names)}d",
                    cycle_score=val,
                    threshold=thr,
                    n_p4a_samples=len(rec.p4a_samples),
                    z_scores=tuple(float(v) for v in z_row),
                    direction_class=dir_cls,
                    miss_or_unscorable_reason="",
                )
            )
        else:
            decisions.append(
                P4ADecision(
                    scorable=True,
                    alarm=False,
                    confirm_t_sec=rec.t_p4a_confirm,
                    confirm_rel_cure_s=rec.confirm_rel_cure_s,
                    confirm_rel_dep_s=rec.confirm_rel_dep_s,
                    confirm_phase="none",
                    trigger_signal="none",
                    cycle_score=val,
                    threshold=thr,
                    n_p4a_samples=len(rec.p4a_samples),
                    z_scores=tuple(float(v) for v in z_row),
                    direction_class=dir_cls,
                    miss_or_unscorable_reason=f"p4a_score_{val:.3f}_le_{thr:.3f}",
                )
            )
    return decisions


def combine_p4a_with_early(
    p4a_dec: P4ADecision,
    early_dec: BranchDecision,
) -> P4ADecision:
    """Combine a whole-P4A decision with dual_p4's independent early_only alarm via OR."""
    scorable = bool(p4a_dec.scorable or early_dec.scorable)
    ratios: list[float] = []
    if p4a_dec.scorable and math.isfinite(p4a_dec.cycle_score) and p4a_dec.threshold is not None and p4a_dec.threshold > 0.0:
        ratios.append(p4a_dec.cycle_score / p4a_dec.threshold)
    if early_dec.scorable and math.isfinite(early_dec.cycle_score) and early_dec.threshold is not None and early_dec.threshold > 0.0:
        ratios.append(early_dec.cycle_score / early_dec.threshold)
    norm_score = float(max(ratios)) if ratios else float("nan")

    if early_dec.alarm and p4a_dec.alarm:
        if (
            early_dec.first_alarm_t_sec is not None
            and p4a_dec.confirm_t_sec is not None
            and early_dec.first_alarm_t_sec <= p4a_dec.confirm_t_sec
        ):
            use_early = True
        else:
            use_early = early_dec.first_alarm_t_sec is not None
    elif early_dec.alarm:
        use_early = True
    elif p4a_dec.alarm:
        use_early = False
    else:
        return P4ADecision(
            scorable=scorable,
            alarm=False,
            confirm_t_sec=None,
            confirm_rel_cure_s=None,
            confirm_rel_dep_s=None,
            confirm_phase="none",
            trigger_signal="none",
            cycle_score=norm_score,
            threshold=1.0,
            n_p4a_samples=p4a_dec.n_p4a_samples,
            z_scores=p4a_dec.z_scores,
            direction_class=p4a_dec.direction_class,
            miss_or_unscorable_reason=f"early:{early_dec.miss_or_unscorable_reason};p4a:{p4a_dec.miss_or_unscorable_reason}",
        )

    if use_early:
        return P4ADecision(
            scorable=scorable,
            alarm=True,
            confirm_t_sec=early_dec.first_alarm_t_sec,
            confirm_rel_cure_s=early_dec.first_alarm_rel_cure_s,
            confirm_rel_dep_s=early_dec.first_alarm_rel_dep_s,
            confirm_phase=early_dec.trigger_phase,
            trigger_signal=early_dec.trigger_signal,
            cycle_score=norm_score,
            threshold=1.0,
            n_p4a_samples=p4a_dec.n_p4a_samples,
            z_scores=p4a_dec.z_scores,
            direction_class=p4a_dec.direction_class,
            miss_or_unscorable_reason="",
        )

    return P4ADecision(
        scorable=scorable,
        alarm=True,
        confirm_t_sec=p4a_dec.confirm_t_sec,
        confirm_rel_cure_s=p4a_dec.confirm_rel_cure_s,
        confirm_rel_dep_s=p4a_dec.confirm_rel_dep_s,
        confirm_phase=p4a_dec.confirm_phase,
        trigger_signal=p4a_dec.trigger_signal,
        cycle_score=norm_score,
        threshold=1.0,
        n_p4a_samples=p4a_dec.n_p4a_samples,
        z_scores=p4a_dec.z_scores,
        direction_class=p4a_dec.direction_class,
        miss_or_unscorable_reason="",
    )


def _build_time_forward_folds(
    n_fit: int,
    n_folds: int,
    initial_train_frac: float,
    inner_fit_frac: float,
) -> list[dict[str, tuple[int, int]]]:
    """Construct strictly chronological expanding-window walk-forward CV splits inside fit."""
    if n_fit < 20:
        raise ValueError(f"Insufficient fit cycles ({n_fit}) for walk-forward CV")
    init_end = max(10, int(round(initial_train_frac * n_fit)))
    rem = n_fit - init_end
    if rem < n_folds * 2:
        raise ValueError(f"Insufficient remaining fit cycles ({rem}) for {n_folds} folds")

    edges = [init_end + int(round(rem * k / n_folds)) for k in range(n_folds + 1)]
    folds: list[dict[str, tuple[int, int]]] = []
    for k in range(n_folds):
        tr_end = edges[k]
        val_start = edges[k]
        val_end = edges[k + 1]
        inner_fit_end = max(6, min(tr_end - 3, int(round(inner_fit_frac * tr_end))))
        folds.append(
            {
                "inner_fit": (0, inner_fit_end),
                "inner_cal": (inner_fit_end, tr_end),
                "val": (val_start, val_end),
            }
        )
    return folds


def _mode_fraction(values: np.ndarray) -> float:
    """Compute fraction of finite values equal to the most frequent rounded reading (0.001 precision)."""
    fin = values[np.isfinite(values)]
    if len(fin) == 0:
        return 1.0
    rounded = np.round(fin, 4)
    _, counts = np.unique(rounded, return_counts=True)
    return float(np.max(counts)) / float(len(fin))


def _pairwise_corr_matrices(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise-complete Pearson and Spearman correlation matrices."""
    p = x.shape[1]
    pearson = np.full((p, p), np.nan, dtype=np.float64)
    spearman = np.full((p, p), np.nan, dtype=np.float64)
    for i in range(p):
        pearson[i, i] = 1.0
        spearman[i, i] = 1.0
        for j in range(i + 1, p):
            mask = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
            if int(np.sum(mask)) < 5:
                continue
            xi = x[mask, i]
            xj = x[mask, j]
            if float(np.std(xi)) <= 1e-12 or float(np.std(xj)) <= 1e-12:
                r_p = 0.0
                r_s = 0.0
            else:
                r_p = float(np.corrcoef(xi, xj)[0, 1])
                # Rank transform via average ranks for ties
                ri = _average_ranks(xi)
                rj = _average_ranks(xj)
                r_s = float(np.corrcoef(ri, rj)[0, 1]) if (np.std(ri) > 1e-12 and np.std(rj) > 1e-12) else 0.0
            pearson[i, j] = pearson[j, i] = r_p
            spearman[i, j] = spearman[j, i] = r_s
    return pearson, spearman


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute midranks for Spearman correlation without SciPy dependency."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _evaluate_subset_on_folds(
    subset_indices: Sequence[int],
    subset_names: Sequence[str],
    precomp_by_machine: Mapping[str, list[dict[str, Any]]],
    cfg: Mapping[str, Any],
    *,
    direction_mode: str,
) -> dict[str, Any]:
    """Evaluate a candidate feature subset across both machines' strictly fold-internal fit CV."""
    scfg = cfg["selection"]
    q_cv = float(scfg["cv_order_stat_quantile"])
    ramp_names = [str(r["name"]) for r in scfg["synthetic_ramps"]]
    idx_arr = list(subset_indices)

    per_machine: dict[str, dict[str, Any]] = {}
    valid_all = True
    fail_reason = ""

    for wc, folds in precomp_by_machine.items():
        val_total = 0
        val_scorable = 0
        val_fp = 0
        fold_fa_rates: list[float] = []
        fold_conds: list[float] = []
        fold_lambdas: list[float] = []
        ramp_hits = {rn: 0 for rn in ramp_names}
        ramp_scorable = {rn: 0 for rn in ramp_names}
        ramp_total = {rn: 0 for rn in ramp_names}

        for fold in folds:
            x_ifit = fold["inner_fit"][:, idx_arr]
            x_ical = fold["inner_cal"][:, idx_arr]
            x_val = fold["val"][:, idx_arr]
            try:
                model = fit_shrinkage_md(x_ifit, subset_names, cfg)
            except ValueError as exc:
                valid_all = False
                fail_reason = f"{wc}:fit_error:{exc}"
                break

            fold_conds.append(model.cond_number)
            fold_lambdas.append(model.shrinkage_used)

            cal_scores, cal_sc, _ = score_shrinkage_md(x_ical, model, cfg, direction_mode=direction_mode)
            if int(np.sum(cal_sc)) < 3:
                valid_all = False
                fail_reason = f"{wc}:insufficient_inner_cal_scorable"
                break
            thr, _, _ = calibrate_order_stat_threshold(cal_scores[cal_sc], q_cv)

            v_scores, v_sc, _ = score_shrinkage_md(x_val, model, cfg, direction_mode=direction_mode)
            n_val = len(x_val)
            n_sc = int(np.sum(v_sc))
            n_fp = int(np.sum(v_sc & (v_scores > thr)))
            val_total += n_val
            val_scorable += n_sc
            val_fp += n_fp
            fold_fa_rates.append(1000.0 * n_fp / float(n_sc) if n_sc > 0 else float("nan"))

            for rn in ramp_names:
                xr = fold["ramps"][rn][:, idx_arr]
                r_scores, r_sc, _ = score_shrinkage_md(xr, model, cfg, direction_mode=direction_mode)
                ramp_total[rn] += len(xr)
                ramp_scorable[rn] += int(np.sum(r_sc))
                ramp_hits[rn] += int(np.sum(r_sc & (r_scores > thr)))

        if not valid_all:
            break

        cov = float(val_scorable) / float(val_total) if val_total > 0 else 0.0
        fa_all = 1000.0 * float(val_fp) / float(val_total) if val_total > 0 else float("nan")
        fa_sc = 1000.0 * float(val_fp) / float(val_scorable) if val_scorable > 0 else float("nan")
        ramp_eff = {rn: float(ramp_hits[rn]) / float(ramp_total[rn]) if ramp_total[rn] > 0 else 0.0 for rn in ramp_names}
        ramp_sc_sens = {
            rn: float(ramp_hits[rn]) / float(ramp_scorable[rn]) if ramp_scorable[rn] > 0 else 0.0 for rn in ramp_names
        }
        mean_eff_sens = float(np.mean(list(ramp_eff.values()))) if ramp_eff else 0.0
        mean_sc_sens = float(np.mean(list(ramp_sc_sens.values()))) if ramp_sc_sens else 0.0
        fin_fa = [x for x in fold_fa_rates if math.isfinite(x)]

        per_machine[wc] = {
            "val_total": int(val_total),
            "val_scorable": int(val_scorable),
            "val_fp": int(val_fp),
            "coverage": cov,
            "fa_per_1000_all": fa_all,
            "fa_per_1000_scorable": fa_sc,
            "fold_fa_std": float(np.std(fin_fa, ddof=0)) if fin_fa else float("nan"),
            "eff_sens_weak": mean_eff_sens,
            "scorable_sens_weak": mean_sc_sens,
            "ramp_eff_sens": ramp_eff,
            "max_cond": float(max(fold_conds)) if fold_conds else float("inf"),
            "mean_shrinkage": float(np.mean(fold_lambdas)) if fold_lambdas else float("nan"),
        }

    if not valid_all:
        return {"valid": False, "fail_reason": fail_reason, "per_machine": per_machine}

    wcs = list(precomp_by_machine.keys())
    fa_sc_list = [per_machine[wc]["fa_per_1000_scorable"] for wc in wcs]
    sens_list = [per_machine[wc]["eff_sens_weak"] for wc in wcs]
    cov_list = [per_machine[wc]["coverage"] for wc in wcs]
    cond_list = [per_machine[wc]["max_cond"] for wc in wcs]

    worst_fa = float(max(fa_sc_list))
    mean_fa = float(np.mean(fa_sc_list))
    worst_sens = float(min(sens_list))
    mean_sens = float(np.mean(sens_list))
    min_cov = float(min(cov_list))
    max_cond = float(max(cond_list))

    w_worst_s = float(scfg["utility_weight_worst_sens"])
    w_mean_s = float(scfg["utility_weight_mean_sens"])
    p_worst_fa = float(scfg["utility_penalty_worst_fa"])
    p_mean_fa = float(scfg["utility_penalty_mean_fa"])
    utility = (
        w_worst_s * worst_sens
        + w_mean_s * mean_sens
        - p_worst_fa * (worst_fa / 1000.0)
        - p_mean_fa * (mean_fa / 1000.0)
    )
    return {
        "valid": True,
        "fail_reason": "",
        "per_machine": per_machine,
        "worst_fa_per_1000": worst_fa,
        "mean_fa_per_1000": mean_fa,
        "worst_eff_sens": worst_sens,
        "mean_eff_sens": mean_sens,
        "min_coverage": min_cov,
        "max_cond_number": max_cond,
        "utility": float(utility),
    }


def run_fit_only_feature_selection(
    fit_records_by_machine: Mapping[str, Sequence[P4ACycleRecord]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Run frozen fit-only time-forward CV screening, correlation audit, and dimensionality selection.

    Accepts strictly fit-period normal records only; has no access to cal or eval splits.
    """
    candidates = [str(x) for x in cfg["p4a_features"]["candidates"]]
    scfg = cfg["selection"]
    n_folds = int(scfg["n_folds"])
    init_frac = float(scfg["initial_train_frac"])
    inner_frac = float(scfg["inner_fit_frac"])
    ramps = list(scfg["synthetic_ramps"])
    scr = scfg["screening"]
    max_pair_corr = float(scfg["max_pair_abs_corr"])
    max_cond_limit = float(scfg["max_cond_number"])
    exhaustive_max_d = int(scfg["exhaustive_max_dim"])
    max_eval_d = int(scfg["max_eval_dim"])
    parsimony_margin = float(scfg["parsimony_utility_margin"])
    parsimony_fa_deg = float(scfg["parsimony_max_fa_degrade_per_1000"])

    wcs = sorted(fit_records_by_machine.keys())
    precomp_by_machine: dict[str, list[dict[str, Any]]] = {}
    full_fit_x: dict[str, np.ndarray] = {}
    corr_pearson_by_wc: dict[str, np.ndarray] = {}
    corr_spearman_by_wc: dict[str, np.ndarray] = {}

    for wc in wcs:
        recs = list(fit_records_by_machine[wc])
        folds = _build_time_forward_folds(len(recs), n_folds, init_frac, inner_frac)
        fold_data: list[dict[str, Any]] = []
        for fspec in folds:
            if_lo, if_hi = fspec["inner_fit"]
            ic_lo, ic_hi = fspec["inner_cal"]
            v_lo, v_hi = fspec["val"]
            if_recs = recs[if_lo:if_hi]
            ic_recs = recs[ic_lo:ic_hi]
            v_recs = recs[v_lo:v_hi]

            tref = fit_p4a_trajectory_reference(if_recs, cfg)
            x_if = compute_p4a_features_matrix(if_recs, tref, candidates, cfg)
            x_ic = compute_p4a_features_matrix(ic_recs, tref, candidates, cfg)
            x_v = compute_p4a_features_matrix(v_recs, tref, candidates, cfg)
            x_ramps: dict[str, np.ndarray] = {}
            for ramp in ramps:
                r_recs = inject_generic_warming_ramp(
                    v_recs,
                    amplitude_c=float(ramp["amplitude_c"]),
                    delay_frac=float(ramp["delay_frac"]),
                )
                x_ramps[str(ramp["name"])] = compute_p4a_features_matrix(r_recs, tref, candidates, cfg)
            fold_data.append(
                {
                    "inner_fit": x_if,
                    "inner_cal": x_ic,
                    "val": x_v,
                    "ramps": x_ramps,
                }
            )
        precomp_by_machine[wc] = fold_data

        # Full fit feature matrix (strictly fit-only trajectory reference) for distribution & correlation audit.
        full_tref = fit_p4a_trajectory_reference(recs, cfg)
        x_full = compute_p4a_features_matrix(recs, full_tref, candidates, cfg)
        full_fit_x[wc] = x_full
        cp, cs = _pairwise_corr_matrices(x_full)
        corr_pearson_by_wc[wc] = cp
        corr_spearman_by_wc[wc] = cs

    # Stage 1: Single-candidate quality, distribution, and fold-CV audit.
    candidate_audit_rows: list[dict[str, Any]] = []
    surviving_indices: list[int] = []
    min_std_gate = float(scr["min_feature_std"])
    max_mode_gate = float(scr["max_mode_frac"])
    min_cov_gate = float(scr["min_cv_coverage"])
    min_sens_lift_gate = float(scr["min_weak_sens_lift"])

    for j, cname in enumerate(candidates):
        spec = CANDIDATE_SPECS[cname]
        ev_pos = _evaluate_subset_on_folds([j], [cname], precomp_by_machine, cfg, direction_mode="pos_rise")
        ev_two = _evaluate_subset_on_folds([j], [cname], precomp_by_machine, cfg, direction_mode="two_sided")

        fail_reasons_dual: list[str] = []
        per_wc_stats: dict[str, dict[str, Any]] = {}
        for wc in wcs:
            col = full_fit_x[wc][:, j]
            fin = col[np.isfinite(col)]
            n_tot = len(col)
            n_fin = len(fin)
            fit_cov = float(n_fin) / float(n_tot) if n_tot > 0 else 0.0
            sd = float(np.std(fin, ddof=1)) if n_fin >= 2 else 0.0
            med = float(np.median(fin)) if n_fin >= 1 else float("nan")
            mad = 1.4826 * float(np.median(np.abs(fin - med))) if n_fin >= 1 else float("nan")
            iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25)) if n_fin >= 1 else float("nan")
            mode_f = _mode_fraction(fin)
            mean_v = float(np.mean(fin)) if n_fin >= 1 else float("nan")
            skew = (
                float(np.mean(((fin - mean_v) / sd) ** 3))
                if (n_fin >= 3 and sd > 1e-12)
                else float("nan")
            )

            # Check per-fold std strictly inside every inner_fit fold
            min_fold_std = min(
                float(np.std(f["inner_fit"][np.isfinite(f["inner_fit"][:, j]), j], ddof=1))
                if int(np.sum(np.isfinite(f["inner_fit"][:, j]))) >= 2
                else 0.0
                for f in precomp_by_machine[wc]
            )

            m_pos = ev_pos["per_machine"].get(wc, {}) if ev_pos["valid"] else {}
            m_two = ev_two["per_machine"].get(wc, {}) if ev_two["valid"] else {}
            cv_cov = float(m_pos.get("coverage", 0.0))
            cv_fa_all_pos = float(m_pos.get("fa_per_1000_all", float("nan")))
            cv_fa_pos = float(m_pos.get("fa_per_1000_scorable", float("nan")))
            cv_sens_pos = float(m_pos.get("eff_sens_weak", 0.0))
            cv_sc_sens_pos = float(m_pos.get("scorable_sens_weak", 0.0))
            cv_sens_lift_pos = (
                cv_sens_pos - (cv_fa_all_pos / 1000.0) if math.isfinite(cv_fa_all_pos) else 0.0
            )
            cv_fa_two = float(m_two.get("fa_per_1000_scorable", float("nan")))
            cv_sens_two = float(m_two.get("eff_sens_weak", 0.0))

            wc_fails: list[str] = []
            if not ev_pos["valid"]:
                wc_fails.append(str(ev_pos["fail_reason"]))
            if min_fold_std <= min_std_gate:
                wc_fails.append(f"constant_fold_std_{min_fold_std:.2e}")
            if mode_f > max_mode_gate:
                wc_fails.append(f"high_mode_frac_{mode_f:.3f}_gt_{max_mode_gate:.2f}")
            if cv_cov < min_cov_gate:
                wc_fails.append(f"low_cv_cov_{cv_cov:.3f}_lt_{min_cov_gate:.2f}")
            if cv_sens_lift_pos < min_sens_lift_gate:
                wc_fails.append(f"low_weak_sens_lift_{cv_sens_lift_pos:.3f}_lt_{min_sens_lift_gate:.2f}")

            for fr in wc_fails:
                fail_reasons_dual.append(f"{wc}:{fr}")

            per_wc_stats[wc] = {
                "machine": wc,
                "feature": cname,
                "category": spec.category,
                "unit": spec.unit,
                "min_samples": spec.min_samples,
                "warming_sign": spec.warming_sign,
                "fit_n": n_tot,
                "fit_finite_n": n_fin,
                "fit_coverage": round(fit_cov, 6),
                "fit_mean": round(mean_v, 6) if math.isfinite(mean_v) else None,
                "fit_std": round(sd, 6),
                "fit_min_fold_std": round(min_fold_std, 6),
                "fit_p05": round(float(np.quantile(fin, 0.05)), 6) if n_fin else None,
                "fit_p50": round(med, 6) if math.isfinite(med) else None,
                "fit_p95": round(float(np.quantile(fin, 0.95)), 6) if n_fin else None,
                "fit_p99": round(float(np.quantile(fin, 0.99)), 6) if n_fin else None,
                "fit_mad": round(mad, 6) if math.isfinite(mad) else None,
                "fit_iqr": round(iqr, 6) if math.isfinite(iqr) else None,
                "fit_skew": round(skew, 4) if math.isfinite(skew) else None,
                "fit_mode_frac": round(mode_f, 4),
                "fit_pos_frac": round(float(np.mean(fin > 0.0)), 4) if n_fin else None,
                "cv_coverage": round(cv_cov, 6),
                "cv_fa_per_1000_pos": round(cv_fa_pos, 4) if math.isfinite(cv_fa_pos) else None,
                "cv_eff_sens_weak_pos": round(cv_sens_pos, 6),
                "cv_net_weak_sens_lift_pos": round(cv_sens_lift_pos, 6),
                "cv_scorable_sens_weak_pos": round(cv_sc_sens_pos, 6),
                "cv_fa_per_1000_two_sided": round(cv_fa_two, 4) if math.isfinite(cv_fa_two) else None,
                "cv_eff_sens_weak_two_sided": round(cv_sens_two, 6),
                "wc_pass": len(wc_fails) == 0,
                "wc_fail_reason": ";".join(wc_fails),
            }

        dual_pass = len(fail_reasons_dual) == 0
        if dual_pass:
            surviving_indices.append(j)
        for wc in wcs:
            row = per_wc_stats[wc]
            row["dual_screen_pass"] = dual_pass
            row["dual_screen_reason"] = "PASS" if dual_pass else ";".join(fail_reasons_dual)
            candidate_audit_rows.append(row)

    # Stage 2: Pairwise correlation audit table across all candidates.
    corr_rows: list[dict[str, Any]] = []
    max_abs_corr_mat = np.zeros((len(candidates), len(candidates)), dtype=np.float64)
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            r308_p = float(corr_pearson_by_wc[wcs[0]][i, j])
            r412_p = float(corr_pearson_by_wc[wcs[1]][i, j]) if len(wcs) > 1 else r308_p
            r308_s = float(corr_spearman_by_wc[wcs[0]][i, j])
            r412_s = float(corr_spearman_by_wc[wcs[1]][i, j]) if len(wcs) > 1 else r308_s
            vals_abs = [abs(v) for v in (r308_p, r412_p) if math.isfinite(v)]
            max_r = max(vals_abs) if vals_abs else 0.0
            max_abs_corr_mat[i, j] = max_abs_corr_mat[j, i] = max_r
            corr_rows.append(
                {
                    "feature_a": candidates[i],
                    "feature_b": candidates[j],
                    f"{wcs[0]}_pearson": round(r308_p, 4) if math.isfinite(r308_p) else None,
                    f"{wcs[-1]}_pearson": round(r412_p, 4) if math.isfinite(r412_p) else None,
                    f"{wcs[0]}_spearman": round(r308_s, 4) if math.isfinite(r308_s) else None,
                    f"{wcs[-1]}_spearman": round(r412_s, 4) if math.isfinite(r412_s) else None,
                    "max_abs_pearson_dual": round(max_r, 4),
                    "exceeds_redundancy_gate": bool(max_r > max_pair_corr),
                }
            )

    def _subset_max_corr(indices: Sequence[int]) -> float:
        if len(indices) <= 1:
            return 0.0
        return float(max(max_abs_corr_mat[a, b] for a, b in itertools.combinations(indices, 2)))

    # Stage 3: Dimension sweep (d = 1..max_eval_d plus all-surviving reference).
    if not surviving_indices:
        raise RuntimeError("No candidate features passed fit-only screening gates")

    max_d_search = min(max_eval_d, len(surviving_indices))
    best_by_dim: dict[int, dict[str, Any]] = {}
    prev_best_indices: tuple[int, ...] = ()

    for d in range(1, max_d_search + 1):
        if d <= exhaustive_max_d:
            combo_pool = [
                comb
                for comb in itertools.combinations(surviving_indices, d)
                if _subset_max_corr(comb) <= max_pair_corr
            ]
        else:
            if not prev_best_indices:
                combo_pool = []
            else:
                combo_pool = [
                    tuple(sorted(prev_best_indices + (cand,)))
                    for cand in surviving_indices
                    if cand not in prev_best_indices
                    and _subset_max_corr(prev_best_indices + (cand,)) <= max_pair_corr
                ]

        best_entry: dict[str, Any] | None = None
        for comb in combo_pool:
            names = [candidates[idx] for idx in comb]
            ev_pos = _evaluate_subset_on_folds(comb, names, precomp_by_machine, cfg, direction_mode="pos_rise")
            if not ev_pos["valid"]:
                continue
            if ev_pos["max_cond_number"] > max_cond_limit:
                continue
            ev_two = _evaluate_subset_on_folds(comb, names, precomp_by_machine, cfg, direction_mode="two_sided")
            entry = {
                "dim": d,
                "indices": comb,
                "features": tuple(names),
                "max_pair_abs_corr": _subset_max_corr(comb),
                "pos_eval": ev_pos,
                "two_eval": ev_two,
                "is_unconstrained_all": False,
            }
            if best_entry is None or (
                entry["pos_eval"]["utility"],
                entry["pos_eval"]["worst_eff_sens"],
                -entry["pos_eval"]["worst_fa_per_1000"],
                -entry["pos_eval"]["max_cond_number"],
            ) > (
                best_entry["pos_eval"]["utility"],
                best_entry["pos_eval"]["worst_eff_sens"],
                -best_entry["pos_eval"]["worst_fa_per_1000"],
                -best_entry["pos_eval"]["max_cond_number"],
            ):
                best_entry = entry

        if best_entry is not None:
            best_by_dim[d] = best_entry
            prev_best_indices = best_entry["indices"]
        else:
            prev_best_indices = ()

    # Add full-surviving-pool unconstrained reference row (for complete dimensionality contrast).
    all_surv_comb = tuple(surviving_indices)
    all_surv_names = tuple(candidates[idx] for idx in all_surv_comb)
    all_surv_entry: dict[str, Any] | None = None
    if len(all_surv_comb) > 1 and len(all_surv_comb) not in best_by_dim:
        ev_pos_all = _evaluate_subset_on_folds(
            all_surv_comb, all_surv_names, precomp_by_machine, cfg, direction_mode="pos_rise"
        )
        ev_two_all = _evaluate_subset_on_folds(
            all_surv_comb, all_surv_names, precomp_by_machine, cfg, direction_mode="two_sided"
        )
        if ev_pos_all["valid"]:
            all_surv_entry = {
                "dim": len(all_surv_comb),
                "indices": all_surv_comb,
                "features": all_surv_names,
                "max_pair_abs_corr": _subset_max_corr(all_surv_comb),
                "pos_eval": ev_pos_all,
                "two_eval": ev_two_all,
                "is_unconstrained_all": True,
            }

    # Apply frozen parsimony rule across valid constrained dimensions (d >= 1).
    valid_dims = sorted(best_by_dim.keys())
    if not valid_dims:
        raise RuntimeError("No valid feature subset satisfied correlation and condition-number gates")

    def _pick_parsimonious(dims: Sequence[int]) -> int:
        best_util = max(best_by_dim[d]["pos_eval"]["utility"] for d in dims)
        min_worst_fa = min(best_by_dim[d]["pos_eval"]["worst_fa_per_1000"] for d in dims)
        for d in sorted(dims):
            ev = best_by_dim[d]["pos_eval"]
            if (ev["utility"] >= best_util - parsimony_margin) and (
                ev["worst_fa_per_1000"] <= min_worst_fa + parsimony_fa_deg
            ):
                return int(d)
        # Fallback: exact utility maximizer (ties broken by smaller dim)
        return int(max(dims, key=lambda d: (best_by_dim[d]["pos_eval"]["utility"], -d)))

    primary_dim = _pick_parsimonious(valid_dims)
    mv_dims = [d for d in valid_dims if d >= 2]
    selected_mv_dim = primary_dim if primary_dim >= 2 else (_pick_parsimonious(mv_dims) if mv_dims else primary_dim)

    # Assemble transparent dimension_selection rows.
    dim_rows: list[dict[str, Any]] = []
    entries_ordered = [best_by_dim[d] for d in valid_dims]
    if all_surv_entry is not None:
        entries_ordered.append(all_surv_entry)

    best_global_util = max(best_by_dim[d]["pos_eval"]["utility"] for d in valid_dims)
    for entry in entries_ordered:
        d = int(entry["dim"])
        ev_p = entry["pos_eval"]
        ev_t = entry["two_eval"]
        is_all_ref = bool(entry["is_unconstrained_all"])
        if not is_all_ref and d == primary_dim and d == selected_mv_dim:
            status = "SELECTED_PRIMARY_AND_MV"
            rationale = (
                f"Smallest dimension within {parsimony_margin:.3f} of peak utility "
                f"({ev_p['utility']:.4f} vs {best_global_util:.4f}), low dual-machine CV FA, "
                f"max_corr={entry['max_pair_abs_corr']:.3f} <= {max_pair_corr:.2f}, "
                f"max_cond={ev_p['max_cond_number']:.2f} <= {max_cond_limit:.1f}."
            )
        elif not is_all_ref and d == primary_dim:
            status = "SELECTED_PRIMARY_1D"
            rationale = (
                f"Parsimony winner at d=1 (utility {ev_p['utility']:.4f} vs peak {best_global_util:.4f}); "
                f"best multivariate d={selected_mv_dim} also evaluated for MD comparison."
            )
        elif not is_all_ref and d == selected_mv_dim:
            status = "SELECTED_BEST_MULTIVARIATE"
            rationale = (
                f"Best constrained multivariate dimension (d={d}, utility {ev_p['utility']:.4f}, "
                f"max_corr={entry['max_pair_abs_corr']:.3f}, max_cond={ev_p['max_cond_number']:.2f})."
            )
        elif is_all_ref:
            status = "UNCONSTRAINED_ALL_SURVIVING_REF"
            rationale = (
                f"All {d} screened features without redundancy filter "
                f"(max_corr={entry['max_pair_abs_corr']:.3f}, max_cond={ev_p['max_cond_number']:.2f}); "
                "reference only to illustrate redundancy/conditioning degradation."
            )
        else:
            status = "CONSTRAINED_DIM_SWEEP"
            delta_u = ev_p["utility"] - best_by_dim[primary_dim]["pos_eval"]["utility"]
            rationale = (
                f"Constrained best at d={d} (delta_utility vs primary={delta_u:+.4f}, "
                f"max_corr={entry['max_pair_abs_corr']:.3f}, max_cond={ev_p['max_cond_number']:.2f})."
            )

        row: dict[str, Any] = {
            "dim": d,
            "is_unconstrained_all": is_all_ref,
            "features": ";".join(entry["features"]),
            "selection_status": status,
            "max_pair_abs_corr_dual": round(float(entry["max_pair_abs_corr"]), 4),
            "max_cond_number_dual": round(float(ev_p["max_cond_number"]), 4),
            "min_coverage_dual": round(float(ev_p["min_coverage"]), 6),
            "pos_worst_fa_per_1000": round(float(ev_p["worst_fa_per_1000"]), 4),
            "pos_mean_fa_per_1000": round(float(ev_p["mean_fa_per_1000"]), 4),
            "pos_worst_eff_sens": round(float(ev_p["worst_eff_sens"]), 6),
            "pos_mean_eff_sens": round(float(ev_p["mean_eff_sens"]), 6),
            "pos_utility": round(float(ev_p["utility"]), 6),
            "two_worst_fa_per_1000": round(float(ev_t["worst_fa_per_1000"]), 4) if ev_t["valid"] else None,
            "two_worst_eff_sens": round(float(ev_t["worst_eff_sens"]), 6) if ev_t["valid"] else None,
            "two_mean_eff_sens": round(float(ev_t["mean_eff_sens"]), 6) if ev_t["valid"] else None,
            "two_utility": round(float(ev_t["utility"]), 6) if ev_t["valid"] else None,
            "rationale": rationale,
        }
        for wc in wcs:
            mp = ev_p["per_machine"][wc]
            row[f"{wc}_cov"] = round(float(mp["coverage"]), 6)
            row[f"{wc}_pos_fa_per_1000"] = round(float(mp["fa_per_1000_scorable"]), 4)
            row[f"{wc}_pos_eff_sens"] = round(float(mp["eff_sens_weak"]), 6)
            row[f"{wc}_pos_scorable_sens"] = round(float(mp["scorable_sens_weak"]), 6)
            row[f"{wc}_max_cond"] = round(float(mp["max_cond"]), 4)
            row[f"{wc}_mean_shrinkage"] = round(float(mp["mean_shrinkage"]), 4)
            for r in ramps:
                rn = str(r["name"])
                row[f"{wc}_sens_{rn}"] = round(float(mp["ramp_eff_sens"][rn]), 4)
        dim_rows.append(row)

    selected_primary_features = list(best_by_dim[primary_dim]["features"])
    selected_mv_features = list(best_by_dim[selected_mv_dim]["features"])
    sweep_subsets = {int(e["dim"]): list(e["features"]) for e in entries_ordered}

    return {
        "surviving_candidates": [candidates[i] for i in surviving_indices],
        "candidate_audit": candidate_audit_rows,
        "correlation_audit": corr_rows,
        "dimension_selection": dim_rows,
        "primary_dim": int(primary_dim),
        "primary_features": selected_primary_features,
        "selected_mv_dim": int(selected_mv_dim),
        "selected_mv_features": selected_mv_features,
        "sweep_subsets": sweep_subsets,
    }
