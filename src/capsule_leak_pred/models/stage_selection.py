"""Scoring models, fit-only redundancy pruning, cone Mahalanobis distance, and joint calibration.

All scaling, covariance, shrinkage, redundancy filtering, and order-statistic calibration
parameters are fitted strictly on designated normal fit/cal subsets without touching evaluation.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.features.stage_selection import ExtractedStageData, STAGE_FEATURE_SPECS

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScaledBranchParams:
    """Fit-only median/upper-tail scale parameters for one 1D branch."""

    feature: str
    active: bool
    center: float
    scale: float
    direction: int
    fit_valid_n: int
    inactive_reason: str = ""


@dataclass(frozen=True)
class ConeMDParams:
    """Fit-only standardized Ledoit-Wolf shrinkage cone Mahalanobis model."""

    features: tuple[str, ...]
    signs: np.ndarray
    active: bool
    mean: np.ndarray
    std: np.ndarray
    covariance: np.ndarray
    precision: np.ndarray
    shrinkage_used: float
    cond_number: float
    score_center: float
    score_scale: float
    fit_valid_n: int
    inactive_reason: str = ""


@dataclass(frozen=True)
class FittedVariantDetector:
    """Frozen variant detector calibrated on fit (scaling/MD) and cal (joint order-stat)."""

    name: str
    group: str
    scorer: str  # "raw_1d", "scaled_max", or "cone_md"
    branches: tuple[tuple[str, ...], ...]
    base_branch_count: int | None
    scaled_branches: tuple[ScaledBranchParams, ...] = ()
    md_branches: tuple[ConeMDParams, ...] = ()
    threshold: float = float("nan")
    cal_n_scorable: int = 0
    cal_rank: int = 0
    rank_resolution_sufficient: bool = False
    alpha: float = 0.005


@dataclass
class ScoredCyclesResult:
    """Per-cycle scores, alarms, fallback usage, and causal first-alarm timestamps."""

    scores: np.ndarray
    scorable: np.ndarray
    alarm: np.ndarray
    fallback_used: np.ndarray
    first_alarm_branch: np.ndarray
    first_alarm_stage: np.ndarray
    first_alarm_rel_t0_s: np.ndarray
    first_alarm_rel_start_s: np.ndarray
    lead_to_p4a_end_s: np.ndarray
    timing_label: np.ndarray
    unscorable_reason: np.ndarray
    threshold: float
    rank_resolution_sufficient: bool


def average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute exact midranks for Spearman correlation without SciPy."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman_corr_pair(x: np.ndarray, y: np.ndarray) -> float:
    """Compute pairwise-complete Spearman correlation on two 1D arrays."""
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 5:
        return float("nan")
    rx = average_ranks(x[ok])
    ry = average_ranks(y[ok])
    if float(np.std(rx)) <= 1e-12 or float(np.std(ry)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _cross_day_instability(vals: np.ndarray, days: np.ndarray) -> float:
    """Ratio of cross-day median dispersion to overall IQR on fit fold (lower is better)."""
    ok = np.isfinite(vals)
    fin = vals[ok]
    if fin.size < 10:
        return float("inf")
    iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25))
    iqr = max(iqr, 1e-6)
    day_meds: list[float] = []
    for d in np.unique(days[ok]):
        part = vals[ok & (days == d)]
        if part.size >= 3:
            day_meds.append(float(np.median(part)))
    if len(day_meds) < 2:
        return 0.0
    return float(np.std(day_meds, ddof=0) / iqr)


def prune_redundant_features_fit_only(
    fit_df: pd.DataFrame,
    candidate_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop degenerate and high-Spearman redundant features strictly inside one fit fold.

    Tie-break priority when |Spearman| >= threshold:
      1. Earlier decision time (nominal_order_s)
      2. Lower missing rate in fit fold
      3. Better cross-day stability in fit fold
      4. Lexicographic feature name
    """
    scfg = cfg["selection"]
    min_std = float(scfg["min_feature_std"])
    rho_cut = float(scfg["spearman_redundancy_thresh"])
    days = fit_df["day"].to_numpy(dtype=np.int64) if "day" in fit_df else np.zeros(len(fit_df), dtype=np.int64)

    active: list[str] = []
    audit_rows: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}

    for fname in candidate_names:
        spec = STAGE_FEATURE_SPECS[fname]
        if spec.direction == -99:
            audit_rows.append(
                {
                    "feature": fname,
                    "stage": spec.stage,
                    "physical_group": spec.physical_group,
                    "status": "CONTEXT_ONLY",
                    "reason": "context_variable_not_leak_scorer",
                    "paired_with": "",
                    "abs_spearman": float("nan"),
                    "fit_missing_rate": float("nan"),
                    "fit_day_instability": float("nan"),
                }
            )
            continue
        vals = fit_df[fname].to_numpy(dtype=np.float64) if fname in fit_df else np.full(len(fit_df), np.nan)
        fin = vals[np.isfinite(vals)]
        miss_rate = 1.0 - (float(fin.size) / float(len(vals))) if len(vals) else 1.0
        sd = float(np.std(fin, ddof=1)) if fin.size >= 2 else 0.0
        instab = _cross_day_instability(vals, days)
        meta[fname] = {
            "vals": vals,
            "miss_rate": miss_rate,
            "std": sd,
            "instab": instab,
            "order_s": spec.nominal_order_s,
            "group": spec.physical_group,
        }
        if fin.size < 5 or not math.isfinite(sd) or sd <= min_std:
            audit_rows.append(
                {
                    "feature": fname,
                    "stage": spec.stage,
                    "physical_group": spec.physical_group,
                    "status": "DROPPED_DEGENERATE",
                    "reason": f"finite_n={fin.size},std={sd:.3e}",
                    "paired_with": "",
                    "abs_spearman": float("nan"),
                    "fit_missing_rate": round(miss_rate, 6),
                    "fit_day_instability": round(instab, 6) if math.isfinite(instab) else float("nan"),
                }
            )
            continue
        active.append(fname)

    # Sort active features by preference key: earlier -> lower missing -> more stable -> name.
    def _pref_key(name: str) -> tuple[float, float, float, str]:
        m = meta[name]
        return (float(m["order_s"]), float(m["miss_rate"]), float(m["instab"]), name)

    ordered = sorted(active, key=_pref_key)
    kept: list[str] = []
    corr_rows: list[dict[str, Any]] = []

    for i, fa in enumerate(ordered):
        for fb in ordered[i + 1 :]:
            rho = spearman_corr_pair(meta[fa]["vals"], meta[fb]["vals"])
            if math.isfinite(rho):
                corr_rows.append(
                    {
                        "feature_a": fa,
                        "feature_b": fb,
                        "spearman": round(rho, 4),
                        "abs_spearman": round(abs(rho), 4),
                        "exceeds_gate": bool(abs(rho) >= rho_cut),
                    }
                )

    for fname in ordered:
        spec = STAGE_FEATURE_SPECS[fname]
        m = meta[fname]
        dropped_by: tuple[str, float] | None = None
        for kname in kept:
            rho = spearman_corr_pair(m["vals"], meta[kname]["vals"])
            if math.isfinite(rho) and abs(rho) >= rho_cut:
                dropped_by = (kname, abs(rho))
                break
        if dropped_by is not None:
            audit_rows.append(
                {
                    "feature": fname,
                    "stage": spec.stage,
                    "physical_group": spec.physical_group,
                    "status": "DROPPED_REDUNDANT",
                    "reason": f"abs_spearman>={rho_cut:.2f}_with_preferred",
                    "paired_with": dropped_by[0],
                    "abs_spearman": round(dropped_by[1], 4),
                    "fit_missing_rate": round(m["miss_rate"], 6),
                    "fit_day_instability": round(m["instab"], 6) if math.isfinite(m["instab"]) else float("nan"),
                }
            )
        else:
            kept.append(fname)
            audit_rows.append(
                {
                    "feature": fname,
                    "stage": spec.stage,
                    "physical_group": spec.physical_group,
                    "status": "KEPT",
                    "reason": "passed_fit_nondegenerate_and_redundancy",
                    "paired_with": "",
                    "abs_spearman": float("nan"),
                    "fit_missing_rate": round(m["miss_rate"], 6),
                    "fit_day_instability": round(m["instab"], 6) if math.isfinite(m["instab"]) else float("nan"),
                }
            )
    return kept, audit_rows, corr_rows


def _ledoit_wolf_shrinkage(z: np.ndarray) -> tuple[float, np.ndarray]:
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


def solve_cone_mahalanobis(
    z: np.ndarray,
    cov: np.ndarray,
    signs: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-11,
) -> np.ndarray:
    """Compute exact dual cone-projected one-sided Mahalanobis distance.

    For signs[j] == +1 (warming), enforces w_j >= 0; for signs[j] == 0 (two-sided),
    w_j is unconstrained; for signs[j] == -1, w_j <= 0.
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
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", z, prec, z)))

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


def fit_cone_md_branch(
    fit_df: pd.DataFrame,
    features: Sequence[str],
    cfg: Mapping[str, Any],
) -> ConeMDParams:
    """Fit one cone-projected Ledoit-Wolf shrinkage MD branch strictly on fit rows."""
    scfg = cfg["selection"]
    ccfg = cfg["calibration"]
    min_std = float(scfg["min_feature_std"])
    min_sh = float(scfg["md_min_shrinkage"])
    max_sh = float(scfg["md_max_shrinkage"])
    max_cond = float(scfg["max_cond_number"])
    scale_floor = float(ccfg["scale_floor"])
    upper_q = float(ccfg["scale_upper_quantile"])

    feat_t = tuple(features)
    p = len(feat_t)
    signs = np.array([STAGE_FEATURE_SPECS[f].direction for f in feat_t], dtype=np.int64)
    signs = np.where(signs == -99, 0, signs)

    if any(f not in fit_df.columns for f in feat_t):
        return ConeMDParams(
            features=feat_t,
            signs=signs,
            active=False,
            mean=np.zeros(p),
            std=np.ones(p),
            covariance=np.eye(p),
            precision=np.eye(p),
            shrinkage_used=1.0,
            cond_number=float("inf"),
            score_center=0.0,
            score_scale=1.0,
            fit_valid_n=0,
            inactive_reason="missing_column",
        )

    x = fit_df[list(feat_t)].to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(x), axis=1)
    x_ok = x[ok]
    n_ok = int(x_ok.shape[0])
    if n_ok < max(5, p + 2):
        return ConeMDParams(
            features=feat_t,
            signs=signs,
            active=False,
            mean=np.zeros(p),
            std=np.ones(p),
            covariance=np.eye(p),
            precision=np.eye(p),
            shrinkage_used=1.0,
            cond_number=float("inf"),
            score_center=0.0,
            score_scale=1.0,
            fit_valid_n=n_ok,
            inactive_reason=f"insufficient_fit_rows_{n_ok}",
        )

    mean = np.mean(x_ok, axis=0)
    std = np.std(x_ok, axis=0, ddof=1)
    if np.any((~np.isfinite(std)) | (std <= min_std)):
        return ConeMDParams(
            features=feat_t,
            signs=signs,
            active=False,
            mean=mean,
            std=std,
            covariance=np.eye(p),
            precision=np.eye(p),
            shrinkage_used=1.0,
            cond_number=float("inf"),
            score_center=0.0,
            score_scale=1.0,
            fit_valid_n=n_ok,
            inactive_reason="degenerate_feature_std",
        )

    z = (x_ok - mean) / std
    if p == 1:
        lam = 0.0
        cov = np.ones((1, 1), dtype=np.float64)
    else:
        lw, s_unb = _ledoit_wolf_shrinkage(z)
        lam = min(max_sh, max(min_sh, lw))
        cov = 0.5 * ((1.0 - lam) * s_unb + lam * np.eye(p) + ((1.0 - lam) * s_unb + lam * np.eye(p)).T)

    eigs = np.linalg.eigvalsh(cov)
    cond = float(eigs[-1] / eigs[0]) if eigs[0] > 0.0 else float("inf")
    if not math.isfinite(cond) or cond > max_cond:
        return ConeMDParams(
            features=feat_t,
            signs=signs,
            active=False,
            mean=mean,
            std=std,
            covariance=cov,
            precision=np.eye(p),
            shrinkage_used=lam,
            cond_number=cond,
            score_center=0.0,
            score_scale=1.0,
            fit_valid_n=n_ok,
            inactive_reason=f"cond_exceeds_gate_{cond:.2f}",
        )
    prec = np.linalg.inv(cov)
    raw_fit = solve_cone_mahalanobis(
        z,
        cov,
        signs,
        max_iter=int(scfg["cone_max_iter"]),
        tol=float(scfg["cone_tol"]),
    )
    sc_center = float(np.median(raw_fit))
    sc_scale = max(float(np.quantile(raw_fit, upper_q) - sc_center), scale_floor)
    return ConeMDParams(
        features=feat_t,
        signs=signs,
        active=True,
        mean=mean,
        std=std,
        covariance=cov,
        precision=prec,
        shrinkage_used=lam,
        cond_number=cond,
        score_center=sc_center,
        score_scale=sc_scale,
        fit_valid_n=n_ok,
    )


def score_cone_md_branch(
    df: pd.DataFrame,
    params: ConeMDParams,
    cfg: Mapping[str, Any],
    *,
    standardized: bool = True,
) -> np.ndarray:
    """Evaluate one cone-MD branch on df; rows with any NaN feature stay NaN."""
    n = len(df)
    scores = np.full(n, np.nan, dtype=np.float64)
    if not params.active or n == 0:
        return scores
    x = df[list(params.features)].to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(x), axis=1)
    if not np.any(ok):
        return scores
    z = (x[ok] - params.mean) / params.std
    scfg = cfg["selection"]
    raw = solve_cone_mahalanobis(
        z,
        params.covariance,
        params.signs,
        max_iter=int(scfg["cone_max_iter"]),
        tol=float(scfg["cone_tol"]),
    )
    scores[ok] = (raw - params.score_center) / params.score_scale if standardized else raw
    return scores


def fit_scaled_branch(
    fit_df: pd.DataFrame,
    feature: str,
    cfg: Mapping[str, Any],
) -> ScaledBranchParams:
    """Fit median and upper-tail scale for one 1D branch strictly on fit rows."""
    ccfg = cfg["calibration"]
    scfg = cfg["selection"]
    scale_floor = float(ccfg["scale_floor"])
    upper_q = float(ccfg["scale_upper_quantile"])
    min_std = float(scfg["min_feature_std"])
    spec = STAGE_FEATURE_SPECS[feature]
    direction = 0 if spec.direction == -99 else int(spec.direction)

    if feature not in fit_df.columns:
        return ScaledBranchParams(feature, False, float("nan"), scale_floor, direction, 0, "missing_column")
    vals = fit_df[feature].to_numpy(dtype=np.float64)
    fin = vals[np.isfinite(vals)]
    if fin.size < 5:
        return ScaledBranchParams(feature, False, float("nan"), scale_floor, direction, int(fin.size), "insufficient_fit_rows")
    sd = float(np.std(fin, ddof=1))
    if not math.isfinite(sd) or sd <= min_std:
        return ScaledBranchParams(feature, False, float(np.median(fin)), scale_floor, direction, int(fin.size), "constant_in_fit")
    center = float(np.median(fin))
    scale = max(float(np.quantile(fin, upper_q) - center), scale_floor)
    return ScaledBranchParams(feature, True, center, scale, direction, int(fin.size))


def calibrate_order_stat_threshold(
    cal_scores: np.ndarray,
    alpha: float,
    min_cal_rank_n: int,
) -> tuple[float, int, int, bool]:
    """Calibrate whole-cycle max order-statistic threshold with strict rank-resolution guard."""
    fin = cal_scores[np.isfinite(cal_scores)]
    n_cal = int(fin.size)
    if n_cal == 0:
        return float("nan"), 0, 0, False
    rank = int(math.ceil((1.0 - alpha) * (n_cal + 1)))
    sufficient = (n_cal >= int(min_cal_rank_n)) and (rank <= n_cal)
    if rank > n_cal:
        return float("nan"), n_cal, rank, False
    thr = float(np.sort(fin)[rank - 1])
    return thr, n_cal, rank, sufficient


def _score_matrix_for_detector(
    df: pd.DataFrame,
    detector: FittedVariantDetector,
    cfg: Mapping[str, Any],
    *,
    max_active_branches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[tuple[str, ...]]]:
    """Compute whole-cycle scores, fallback flags, and per-branch score arrays."""
    n = len(df)
    fallback_used = np.zeros(n, dtype=bool)
    branch_scores: list[np.ndarray] = []
    branch_names: list[tuple[str, ...]] = []

    if detector.scorer == "raw_1d":
        feat = detector.branches[0][0]
        arr = df[feat].to_numpy(dtype=np.float64) if feat in df.columns else np.full(n, np.nan)
        return arr, fallback_used, [arr], [(feat,)]

    if detector.scorer == "scaled_max":
        use_branches = detector.scaled_branches
        if max_active_branches is not None:
            use_branches = use_branches[:max_active_branches]
        active_arrays: list[np.ndarray] = []
        for bp in use_branches:
            if not bp.active:
                arr = np.full(n, np.nan, dtype=np.float64)
            else:
                raw = df[bp.feature].to_numpy(dtype=np.float64)
                arr = (raw - bp.center) / bp.scale
            branch_scores.append(arr)
            branch_names.append((bp.feature,))
            if bp.active:
                active_arrays.append(arr)
        if not active_arrays:
            return np.full(n, np.nan, dtype=np.float64), fallback_used, branch_scores, branch_names
        mat = np.vstack(active_arrays)
        any_fin = np.any(np.isfinite(mat), axis=0)
        scores = np.full(n, np.nan, dtype=np.float64)
        if np.any(any_fin):
            scores[any_fin] = np.nanmax(mat[:, any_fin], axis=0)
        return scores, fallback_used, branch_scores, branch_names

    if detector.scorer == "cone_md":
        md_list = detector.md_branches
        if max_active_branches is not None:
            target_dim = int(max_active_branches)
            base_prefix = detector.branches[0][:target_dim]
            exact = tuple(m for m in md_list if m.features == base_prefix)
            if exact:
                md_list = exact
            else:
                md_list = tuple(m for m in md_list if len(m.features) <= target_dim)[:1]
        scores = np.full(n, np.nan, dtype=np.float64)
        filled = np.zeros(n, dtype=bool)
        for idx, mp in enumerate(md_list):
            arr = score_cone_md_branch(df, mp, cfg, standardized=True)
            branch_scores.append(arr)
            branch_names.append(mp.features)
            take = (~filled) & np.isfinite(arr)
            if np.any(take):
                scores[take] = arr[take]
                filled[take] = True
                if idx > 0:
                    fallback_used[take] = True
        return scores, fallback_used, branch_scores, branch_names

    raise ValueError(f"Unsupported scorer: {detector.scorer!r}")


def fit_and_calibrate_variant(
    extracted: ExtractedStageData,
    fit_mask: np.ndarray,
    cal_mask: np.ndarray,
    variant_cfg: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> FittedVariantDetector:
    """Fit detector parameters strictly on fit_mask and calibrate joint threshold on cal_mask."""
    df = extracted.frame
    fit_df = df.loc[fit_mask]
    cal_df = df.loc[cal_mask]
    name = str(variant_cfg["name"])
    group = str(variant_cfg["group"])
    scorer = str(variant_cfg["scorer"])
    branches = tuple(tuple(str(x) for x in b) for b in variant_cfg["branches"])
    base_cnt = int(variant_cfg["base_branch_count"]) if variant_cfg.get("base_branch_count") is not None else None
    alpha = float(cfg["calibration"]["alpha"])
    min_cal_n = int(cfg["calibration"]["min_cal_rank_n"])

    scaled_params: list[ScaledBranchParams] = []
    md_params: list[ConeMDParams] = []

    if scorer == "scaled_max":
        for b in branches:
            scaled_params.append(fit_scaled_branch(fit_df, b[0], cfg))
    elif scorer == "cone_md":
        all_specs = list(branches) + [tuple(str(x) for x in fb) for fb in variant_cfg.get("fallback_branches", [])]
        for b in all_specs:
            md_params.append(fit_cone_md_branch(fit_df, b, cfg))

    proto = FittedVariantDetector(
        name=name,
        group=group,
        scorer=scorer,
        branches=branches,
        base_branch_count=base_cnt,
        scaled_branches=tuple(scaled_params),
        md_branches=tuple(md_params),
        alpha=alpha,
    )
    cal_scores, _, _, _ = _score_matrix_for_detector(cal_df, proto, cfg)
    thr, n_cal, rank, suff = calibrate_order_stat_threshold(cal_scores, alpha, min_cal_n)
    return FittedVariantDetector(
        name=name,
        group=group,
        scorer=scorer,
        branches=branches,
        base_branch_count=base_cnt,
        scaled_branches=tuple(scaled_params),
        md_branches=tuple(md_params),
        threshold=thr,
        cal_n_scorable=n_cal,
        cal_rank=rank,
        rank_resolution_sufficient=suff,
        alpha=alpha,
    )


def _first_exceed_tau_1d(
    feature: str,
    row: pd.Series,
    row_idx: int,
    traces: Mapping[str, np.ndarray],
    raw_cut: float,
) -> tuple[float, str]:
    """Return exact causal first trigger offset (seconds relative to t0) and honest timing label."""
    spec = STAGE_FEATURE_SPECS[feature]
    anchor_s = float(row["anchor_sec"]) if math.isfinite(float(row["anchor_sec"])) else float("nan")
    tau_stop = int(row["p4a_tau_stop_s"]) if math.isfinite(float(row["p4a_tau_stop_s"])) else 31

    if feature in ("p2a_temp_dev_med_c", "p2a_rebound_from_min_c"):
        t_abs = float(row["t_p2a_end_s"])
        rel = (t_abs - anchor_s) if (math.isfinite(t_abs) and math.isfinite(anchor_s)) else float("nan")
        return rel, spec.timing_label
    if feature in ("p2b_temp_resid_med_c", "p2b_temp_resid_max_c", "p2b_persist_high_s"):
        t_abs = float(row["p2b_confirm_abs_s"])
        rel = (t_abs - anchor_s) if (math.isfinite(t_abs) and math.isfinite(anchor_s)) else float("nan")
        return rel, spec.timing_label
    if feature == "p3a_temp_dev_at_p_c":
        t_abs = float(row["t_p3b_online_end_s"])
        rel = (t_abs - anchor_s) if (math.isfinite(t_abs) and math.isfinite(anchor_s)) else float("nan")
        return rel, spec.timing_label
    if feature in ("p3b_online_slope_c", "p3b_online_press_dev_bar", "p3b_online_valve_comp_pct"):
        t_abs = float(row["p3b_online_peak_abs_s"]) if feature == "p3b_online_slope_c" else float(row["t_p3b_online_end_s"])
        rel = (t_abs - anchor_s) if (math.isfinite(t_abs) and math.isfinite(anchor_s)) else float("nan")
        return rel, spec.timing_label
    if feature in ("p3b_pre_slope_at_t0_c", "p3b_pre_temp_at_t0_c"):
        return 0.0, "retrospective_at_t0_anchor"
    if feature == "p4a_local_peak_rise_c":
        return float(row["p4a_local_peak_confirm_tau_s"]), "delayed_peak_confirm"
    if feature == "p4a_tp_lead_s":
        return float(row["p4a_tp_confirm_tau_s"]), "delayed_tp_confirm"
    if feature == "p4a_press_at_t_onset_ratio":
        return float(row["p4a_tp_onset_tau_s"]), "causal_online_p4a"
    if feature == "p4a_r20_mean_c":
        return 20.0, "causal_online_p4a"
    if feature == "p4a_r30_mean_c":
        return 30.0, "causal_online_p4a"
    if feature == "p4a_press_resid_dev_bar":
        return 17.0, "causal_online_p4a"

    trace_map: dict[str, tuple[str, int, int]] = {
        "p4a_r10_max_c": ("temp_rise", 0, 11),
        "p4a_r20_max_c": ("temp_rise", 0, 21),
        "p4a_r30_max_c": ("temp_rise", 0, 31),
        "p4a_r30_gated_max_c": ("temp_rise", 0, min(31, tau_stop)),
        "p4a_r20_traj_dev_max_c": ("traj_dev", 0, 21),
        "p4a_r30_traj_dev_max_c": ("traj_dev", 0, 31),
        "p4a_r30_gated_traj_dev_max_c": ("traj_dev", 0, min(31, tau_stop)),
        "p4a_late_traj_dev_max_c": ("traj_dev", 21, min(31, tau_stop)),
        "p4a_late_cov_only_traj_c": ("traj_dev", 21, min(31, tau_stop)),
        "p4a_pprog_dev_max_20_c": ("pprog_dev", 0, 21),
        "p4a_pprog_dev_max_30_c": ("pprog_dev", 0, 31),
        "p4a_pprog_dev_max_gated_c": ("pprog_dev", 0, min(31, tau_stop)),
        "p4a_press_weighted_rise_30_c": ("press_weighted", 0, min(31, tau_stop)),
        "p4a_valve_comp_resid_30_c": ("valve_comp", 0, 31),
    }
    if feature in trace_map and trace_map[feature][0] in traces:
        tkey, lo, hi = trace_map[feature]
        seq = traces[tkey][row_idx, lo:hi]
        hits = np.flatnonzero(np.isfinite(seq) & (seq > raw_cut))
        if hits.size:
            return float(lo + int(hits[0])), "causal_online_p4a"
        return float(max(lo, hi - 1)), "causal_online_p4a"
    return float(spec.nominal_order_s), spec.timing_label


def score_variant_cycles(
    extracted: ExtractedStageData,
    detector: FittedVariantDetector,
    cfg: Mapping[str, Any],
    *,
    threshold_override: float | None = None,
    max_active_branches: int | None = None,
) -> ScoredCyclesResult:
    """Score every cycle with causal first-alarm timestamps and explicit timing honesty labels."""
    df = extracted.frame
    n = len(df)
    thr = float(detector.threshold) if threshold_override is None else float(threshold_override)
    scores, fb_used, branch_scores, branch_names = _score_matrix_for_detector(
        df,
        detector,
        cfg,
        max_active_branches=max_active_branches,
    )
    scorable = np.isfinite(scores)
    alarm = scorable & math.isfinite(thr) & (scores > thr)

    first_branch = np.full(n, "none", dtype=object)
    first_stage = np.full(n, "none", dtype=object)
    first_rel_t0 = np.full(n, np.nan, dtype=np.float64)
    first_rel_start = np.full(n, np.nan, dtype=np.float64)
    lead_end = np.full(n, np.nan, dtype=np.float64)
    timing_lbl = np.full(n, "none", dtype=object)
    unsc_reason = np.full(n, "", dtype=object)

    anchor_arr = df["anchor_sec"].to_numpy(dtype=np.float64)
    start_arr = df["start_sec"].to_numpy(dtype=np.float64)
    tau_stop_arr = df["p4a_tau_stop_s"].to_numpy(dtype=np.float64)
    anchor_reason_arr = df["anchor_reason"].to_numpy(dtype=object)

    for i in range(n):
        if not scorable[i]:
            ar = str(anchor_reason_arr[i])
            unsc_reason[i] = f"anchor:{ar}" if ar else "missing_branch_features"
            continue
        if not alarm[i]:
            continue
        row = df.iloc[i]
        p4a_end = min(30.0, float(tau_stop_arr[i])) if math.isfinite(tau_stop_arr[i]) else 30.0

        if detector.scorer in ("raw_1d", "scaled_max"):
            best_t = float("inf")
            best_feat = ""
            best_lbl = "causal_online_p4a"
            for b_idx, (b_arr, b_feats) in enumerate(zip(branch_scores, branch_names, strict=True)):
                if not math.isfinite(b_arr[i]) or not (b_arr[i] > thr):
                    continue
                feat = b_feats[0]
                if detector.scorer == "raw_1d":
                    raw_cut = thr
                else:
                    bp = detector.scaled_branches[b_idx]
                    raw_cut = bp.center + thr * bp.scale
                rel_t, lbl = _first_exceed_tau_1d(feat, row, i, extracted.p4a_traces, raw_cut)
                order_t = rel_t if math.isfinite(rel_t) else STAGE_FEATURE_SPECS[feat].nominal_order_s
                if order_t < best_t:
                    best_t = order_t
                    best_feat = feat
                    best_lbl = lbl
            if best_feat:
                first_branch[i] = best_feat
                first_stage[i] = STAGE_FEATURE_SPECS[best_feat].stage
                first_rel_t0[i] = best_t
                if math.isfinite(anchor_arr[i]):
                    first_rel_start[i] = (anchor_arr[i] + best_t) - start_arr[i]
                lead_end[i] = p4a_end - best_t
                timing_lbl[i] = best_lbl
        else:
            # cone_md: report the exact branch that scored this cycle and its honest latest feature time.
            used_feats: tuple[str, ...] = ()
            for b_arr, b_feats in zip(branch_scores, branch_names, strict=True):
                if math.isfinite(b_arr[i]):
                    used_feats = b_feats
                    break
            if used_feats:
                times = []
                labels = []
                for feat in used_feats:
                    if len(used_feats) == 1:
                        # Fallback 1D branch: use exact online trigger time when available.
                        mp = next(m for m in detector.md_branches if m.features == used_feats)
                        raw_d = mp.score_center + thr * mp.score_scale
                        raw_cut = float(mp.mean[0] + raw_d * mp.std[0])
                        t_f, lbl_f = _first_exceed_tau_1d(feat, row, i, extracted.p4a_traces, raw_cut)
                    else:
                        # Joint multivariate evaluation waits until all features in vector are finalized.
                        t_f = p4a_end if "gated" in feat else STAGE_FEATURE_SPECS[feat].nominal_order_s
                        if feat.startswith("p2") or feat.startswith("p3b_online"):
                            t_f, _ = _first_exceed_tau_1d(feat, row, i, extracted.p4a_traces, float("-inf"))
                        lbl_f = STAGE_FEATURE_SPECS[feat].timing_label
                    times.append(t_f)
                    labels.append(lbl_f)
                fin_times = [t for t in times if math.isfinite(t)]
                eff_t = float(max(fin_times)) if fin_times else p4a_end
                first_branch[i] = "+".join(used_feats)
                first_stage[i] = "+".join(sorted({STAGE_FEATURE_SPECS[f].stage for f in used_feats}))
                first_rel_t0[i] = eff_t
                if math.isfinite(anchor_arr[i]):
                    first_rel_start[i] = (anchor_arr[i] + eff_t) - start_arr[i]
                lead_end[i] = p4a_end - eff_t
                if any(lbl.startswith("delayed") for lbl in labels):
                    timing_lbl[i] = "delayed_confirm"
                elif any(lbl.startswith("retrospective") for lbl in labels):
                    timing_lbl[i] = "retrospective_at_t0_anchor"
                else:
                    timing_lbl[i] = "causal_online_p4a" if eff_t >= 0.0 else "causal_online_pre_t0"

    return ScoredCyclesResult(
        scores=scores,
        scorable=scorable,
        alarm=alarm,
        fallback_used=fb_used,
        first_alarm_branch=first_branch,
        first_alarm_stage=first_stage,
        first_alarm_rel_t0_s=first_rel_t0,
        first_alarm_rel_start_s=first_rel_start,
        lead_to_p4a_end_s=lead_end,
        timing_label=timing_lbl,
        unscorable_reason=unsc_reason,
        threshold=thr,
        rank_resolution_sufficient=detector.rank_resolution_sufficient,
    )
