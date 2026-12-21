"""Route B: Causal per-timestamp one-sided shrinkage Mahalanobis distance models.

Implements :class:`capsule_leak_pred.features.joint_inputs.JointRouteModel` for
Phase 4 Route B (12 pre-registered configurations: 3 P4A input groups x
early P2/P3 branch toggle x gated late P4A branch toggle).

Causality & Applicability Guarantees
------------------------------------
1. Strict online per-timestamp scoring: ``p4a_main`` scores ``tau in 0..20``
   (gated by ``before_unload_mask``) and optional ``p4a_late`` scores
   ``tau in 21..30`` (gated by ``before_unload_mask & late_gate_ok_mask``)
   at each observed timestamp without waiting for 30 s end-of-window features.
2. Optional ``early_p2_p3`` evaluates progressive causal prefix cone-MD across
   confirmed P2A, P2B, P3A, and P3B checkpoints using only features whose
   confirmation timestamps are ``<=`` the current checkpoint time.
3. Valve activity is checked strictly from ``train_bundle.channel_availability``
   (fit-fold only). Degenerate/constant features or ill-conditioned covariances
   are recorded explicitly without silent imputation or silent dimension fallback.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.features.joint_inputs import (
    EARLY_BRANCH_FEATURE_COLS,
    EARLY_BRANCH_TIME_COLS,
    OPTIONAL_SCORE_COLUMNS,
    PER_TIME_SCORE_COLUMNS,
    JointInputBundle,
    JointPrefixCurves,
    JointRouteModel,
    RouteConfigSpec,
    RouteFitResult,
    build_not_applicable_score_frame,
    build_per_time_score_frame,
    load_joint_config,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "joint_md.yaml"


@dataclass(frozen=True)
class ConeMDModelParams:
    """Fit-only standardized Ledoit-Wolf shrinkage cone-MD parameters."""

    features: tuple[str, ...]
    signs: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    covariance: np.ndarray
    precision: np.ndarray
    shrinkage_used: float
    cond_number: float
    score_center: float
    score_scale: float
    fit_sample_n: int
    fit_cycle_n: int


@dataclass(frozen=True)
class P4ABranchState:
    """Fitted state and applicability metadata for one P4A window branch."""

    branch: str
    active: bool
    status: str
    reason: str
    features: tuple[str, ...]
    min_tau_s: int
    max_tau_s: int
    require_late_gate: bool
    params: ConeMDModelParams | None = None


@dataclass(frozen=True)
class EarlyP2P3BranchState:
    """Fitted causal progressive prefix cone-MD state for P2/P3 checkpoints."""

    branch: str
    active: bool
    status: str
    reason: str
    active_feature_mask: tuple[bool, ...]
    subset_models: dict[int, ConeMDModelParams] = field(default_factory=dict)
    subset_failures: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class FittedRouteBState:
    """Complete frozen Route B fit state across requested branches."""

    p4a_main: P4ABranchState
    p4a_late: P4ABranchState | None
    early_p2_p3: EarlyP2P3BranchState | None


def _ledoit_wolf_shrinkage(z: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute analytical Ledoit-Wolf shrinkage intensity toward identity on standardized z."""
    n, p = z.shape
    if p <= 1:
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
    precision: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-11,
) -> np.ndarray:
    """Compute exact dual cone-projected one-sided Mahalanobis distance.

    For ``signs[j] == +1`` (upper-tail anomalous), enforces dual variable ``w_j >= 0``;
    for ``signs[j] == -1``, enforces ``w_j <= 0``; for ``signs[j] == 0``, ``w_j`` is
    unconstrained (two-sided). Uses exact closed-form solutions for ``p == 1``,
    all-unconstrained, and one-sided ``p == 2``, and active-set-filtered vectorized
    coordinate descent for ``p >= 3``.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for z, got shape {z_arr.shape}")
    n, p = z_arr.shape
    if n == 0:
        return np.empty(0, dtype=np.float64)

    cov_arr = np.asarray(cov, dtype=np.float64)
    signs_arr = np.asarray(signs, dtype=np.int64)
    if cov_arr.shape != (p, p) or signs_arr.shape != (p,):
        raise ValueError(f"Shape mismatch: z={z_arr.shape}, cov={cov_arr.shape}, signs={signs_arr.shape}")

    diag = np.diag(cov_arr)
    if np.any((~np.isfinite(diag)) | (diag <= 0.0)):
        raise ValueError("Covariance matrix must have strictly positive finite diagonal")

    if p == 1:
        s0 = int(signs_arr[0])
        inv_sd = 1.0 / math.sqrt(float(diag[0]))
        if s0 > 0:
            return np.maximum(0.0, z_arr[:, 0]) * inv_sd
        if s0 < 0:
            return np.maximum(0.0, -z_arr[:, 0]) * inv_sd
        return np.abs(z_arr[:, 0]) * inv_sd

    if np.all(signs_arr == 0):
        prec = np.linalg.inv(cov_arr) if precision is None else np.asarray(precision, dtype=np.float64)
        d2 = np.maximum(0.0, np.sum((z_arr @ prec) * z_arr, axis=1))
        return np.sqrt(d2)

    if p == 2 and signs_arr[0] != 0 and signs_arr[1] != 0:
        s0 = 1.0 if signs_arr[0] > 0 else -1.0
        s1 = 1.0 if signs_arr[1] > 0 else -1.0
        z0 = z_arr[:, 0] * s0
        z1 = z_arr[:, 1] * s1
        c00 = float(cov_arr[0, 0])
        c11 = float(cov_arr[1, 1])
        c01 = float(cov_arr[0, 1]) * (s0 * s1)
        det = c00 * c11 - c01 * c01
        if det <= 1e-15:
            raise ValueError(f"Singular 2x2 covariance in cone solver (det={det:.3e})")
        w0_unc = (c11 * z0 - c01 * z1) / det
        w1_unc = (c00 * z1 - c01 * z0) / det
        d2 = np.zeros(n, dtype=np.float64)
        m1 = (w0_unc > 0.0) & (w1_unc > 0.0)
        if np.any(m1):
            d2[m1] = z0[m1] * w0_unc[m1] + z1[m1] * w1_unc[m1]
        m2 = (~m1) & (z0 > 0.0) & ((c00 * z1 - c01 * z0) <= 0.0)
        if np.any(m2):
            d2[m2] = (z0[m2] * z0[m2]) / c00
        m3 = (~m1) & (~m2) & (z1 > 0.0) & ((c11 * z0 - c01 * z1) <= 0.0)
        if np.any(m3):
            d2[m3] = (z1[m3] * z1[m3]) / c11
        return np.sqrt(np.maximum(0.0, d2))

    # General p >= 3 (or mixed constrained/unconstrained p == 2): filter zero and interior rows first.
    prec = np.linalg.inv(cov_arr) if precision is None else np.asarray(precision, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)

    zero_cond = np.ones(n, dtype=bool)
    for j in range(p):
        sj = int(signs_arr[j])
        if sj > 0:
            zero_cond &= z_arr[:, j] <= 0.0
        elif sj < 0:
            zero_cond &= z_arr[:, j] >= 0.0
        else:
            zero_cond &= z_arr[:, j] == 0.0

    nz_idx = np.flatnonzero(~zero_cond)
    if nz_idx.size == 0:
        return out

    z_nz = z_arr[nz_idx]
    w_unc = z_nz @ prec
    unc_ok = np.ones(nz_idx.size, dtype=bool)
    for j in range(p):
        sj = int(signs_arr[j])
        if sj > 0:
            unc_ok &= w_unc[:, j] >= 0.0
        elif sj < 0:
            unc_ok &= w_unc[:, j] <= 0.0

    if np.any(unc_ok):
        d2_unc = np.maximum(0.0, np.sum(z_nz[unc_ok] * w_unc[unc_ok], axis=1))
        out[nz_idx[unc_ok]] = np.sqrt(d2_unc)

    rem_idx = nz_idx[~unc_ok]
    if rem_idx.size == 0:
        return out

    z_rem = z_arr[rem_idx]
    w_rem = np.zeros((rem_idx.size, p), dtype=np.float64)
    active = np.arange(rem_idx.size, dtype=np.int64)
    for _ in range(int(max_iter)):
        w_act = w_rem[active]
        z_act = z_rem[active]
        max_diff = np.zeros(active.size, dtype=np.float64)
        for j in range(p):
            col_dot = w_act @ cov_arr[:, j] - w_act[:, j] * diag[j]
            w_new = (z_act[:, j] - col_dot) / diag[j]
            sj = int(signs_arr[j])
            if sj > 0:
                w_new = np.maximum(0.0, w_new)
            elif sj < 0:
                w_new = np.minimum(0.0, w_new)
            diff = np.abs(w_new - w_act[:, j])
            max_diff = np.maximum(max_diff, diff)
            w_act[:, j] = w_new
        w_rem[active] = w_act
        keep = max_diff > tol
        if not np.any(keep):
            break
        active = active[keep]

    d2_rem = np.maximum(0.0, np.sum((w_rem @ cov_arr) * w_rem, axis=1))
    out[rem_idx] = np.sqrt(d2_rem)
    return out


def _extract_curve_tensors(
    curves: JointPrefixCurves,
    feature_names: Sequence[str],
    col_indices: np.ndarray,
) -> np.ndarray:
    """Stack selected (N, T, P) P4A curve features without mutating source tensors."""
    n = curves.temp_rise.shape[0]
    t_len = int(col_indices.size)
    p = len(feature_names)
    out = np.empty((n, t_len, p), dtype=np.float64)
    for k, fname in enumerate(feature_names):
        if not hasattr(curves, fname):
            raise ValueError(f"Unknown JointPrefixCurves feature: {fname!r}")
        arr = np.asarray(getattr(curves, fname), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n:
            raise ValueError(f"Invalid shape {arr.shape} for curve feature {fname!r}")
        out[:, :, k] = arr[:, col_indices]
    return out


def _fit_cone_md_matrix(
    x_rows: np.ndarray,
    features: Sequence[str],
    signs: Sequence[int],
    *,
    fit_cycle_n: int,
    model_cfg: Mapping[str, Any],
    cal_cfg: Mapping[str, Any],
) -> tuple[ConeMDModelParams | None, dict[str, Any]]:
    """Fit standardized Ledoit-Wolf shrinkage cone-MD model on finite observation rows."""
    feat_t = tuple(str(f) for f in features)
    p = len(feat_t)
    signs_arr = np.asarray(signs, dtype=np.int64)
    min_fit_cycles = int(model_cfg["min_fit_cycles"])
    min_fit_rows = max(int(model_cfg["min_fit_rows"]), p + 2)
    min_std = float(model_cfg["min_feature_std"])
    min_sh = float(model_cfg["md_min_shrinkage"])
    max_sh = float(model_cfg["md_max_shrinkage"])
    max_cond = float(model_cfg["max_cond_number"])
    max_iter = int(model_cfg["cone_max_iter"])
    tol = float(model_cfg["cone_tol"])
    scale_floor = float(cal_cfg["scale_floor"])
    upper_q = float(cal_cfg["scale_upper_quantile"])

    n_rows = int(x_rows.shape[0])
    if fit_cycle_n < min_fit_cycles:
        return None, {
            "status": "fit_failed",
            "reason": f"insufficient_fit_cycles_{fit_cycle_n}",
            "fit_sample_n": n_rows,
            "fit_cycle_n": int(fit_cycle_n),
            "features": list(feat_t),
        }
    if n_rows < min_fit_rows:
        return None, {
            "status": "fit_failed",
            "reason": f"insufficient_fit_rows_{n_rows}",
            "fit_sample_n": n_rows,
            "fit_cycle_n": int(fit_cycle_n),
            "features": list(feat_t),
        }

    mean = np.mean(x_rows, axis=0)
    std = np.std(x_rows, axis=0, ddof=1)
    bad = (~np.isfinite(std)) | (std <= min_std)
    if np.any(bad):
        bad_names = [feat_t[idx] for idx in np.flatnonzero(bad)]
        return None, {
            "status": "degenerate",
            "reason": f"constant_feature:{','.join(bad_names)}",
            "fit_sample_n": n_rows,
            "fit_cycle_n": int(fit_cycle_n),
            "features": list(feat_t),
            "degenerate_features": bad_names,
            "feature_stds": {feat_t[i]: float(std[i]) for i in range(p)},
        }

    z = (x_rows - mean) / std
    if p == 1:
        lam = 0.0
        cov = np.ones((1, 1), dtype=np.float64)
    else:
        lw, s_unb = _ledoit_wolf_shrinkage(z)
        lam = min(max_sh, max(min_sh, lw))
        raw_cov = (1.0 - lam) * s_unb + lam * np.eye(p, dtype=np.float64)
        cov = 0.5 * (raw_cov + raw_cov.T)

    eigs = np.linalg.eigvalsh(cov)
    if (not np.all(np.isfinite(eigs))) or float(eigs[0]) <= 1e-12:
        return None, {
            "status": "degenerate",
            "reason": "singular_covariance",
            "fit_sample_n": n_rows,
            "fit_cycle_n": int(fit_cycle_n),
            "features": list(feat_t),
            "shrinkage_used": float(lam),
            "min_eig": float(eigs[0]) if eigs.size else float("nan"),
        }

    cond = float(eigs[-1] / eigs[0])
    if (not math.isfinite(cond)) or cond > max_cond:
        return None, {
            "status": "degenerate",
            "reason": f"cond_exceeds_gate_{cond:.2f}",
            "fit_sample_n": n_rows,
            "fit_cycle_n": int(fit_cycle_n),
            "features": list(feat_t),
            "shrinkage_used": float(lam),
            "cond_number": float(cond),
        }

    prec = np.linalg.inv(cov)
    prec = 0.5 * (prec + prec.T)
    raw_fit = solve_cone_mahalanobis(
        z,
        cov,
        signs_arr,
        precision=prec,
        max_iter=max_iter,
        tol=tol,
    )
    sc_center = float(np.median(raw_fit))
    sc_scale = max(float(np.quantile(raw_fit, upper_q) - sc_center), scale_floor)

    params = ConeMDModelParams(
        features=feat_t,
        signs=signs_arr,
        mean=mean,
        std=std,
        covariance=cov,
        precision=prec,
        shrinkage_used=float(lam),
        cond_number=float(cond),
        score_center=sc_center,
        score_scale=sc_scale,
        fit_sample_n=n_rows,
        fit_cycle_n=int(fit_cycle_n),
    )
    diag_dict = {
        "status": "ok",
        "reason": "",
        "fit_sample_n": n_rows,
        "fit_cycle_n": int(fit_cycle_n),
        "features": list(feat_t),
        "shrinkage_used": float(lam),
        "cond_number": float(cond),
        "score_center": sc_center,
        "score_scale": sc_scale,
    }
    return params, diag_dict


def _score_cone_md_params(
    x_rows: np.ndarray,
    params: ConeMDModelParams,
    model_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute standardized cone-MD anomaly scores for finite (M, P) matrix."""
    if x_rows.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    z = (x_rows - params.mean) / params.std
    raw = solve_cone_mahalanobis(
        z,
        params.covariance,
        params.signs,
        precision=params.precision,
        max_iter=int(model_cfg["cone_max_iter"]),
        tol=float(model_cfg["cone_tol"]),
    )
    return (raw - params.score_center) / params.score_scale


class JointMDModel:
    """Phase 4 Route B (One-Sided Shrinkage Mahalanobis) implementing JointRouteModel."""

    route: str = "B"

    def __init__(
        self,
        config_path: Path | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if config is not None:
            self._cfg: dict[str, Any] = dict(config)
        else:
            path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
            self._cfg = load_joint_config(path)

        if str(self._cfg.get("route", "B")) != "B":
            raise ValueError(f"Expected route='B' in config, got {self._cfg.get('route')!r}")

        self._model_cfg: dict[str, Any] = dict(self._cfg["model"])
        self._cal_cfg: dict[str, Any] = dict(self._cfg["calibration"])
        self._input_groups: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in self._cfg["input_groups"].items()
        }
        self._early_cfg: dict[str, Any] = dict(self._cfg["early_branch"])
        self._specs: list[RouteConfigSpec] = self._build_config_specs()

    def _build_config_specs(self) -> list[RouteConfigSpec]:
        specs: list[RouteConfigSpec] = []
        default_count = 0
        for item in self._cfg["configs"]:
            ig = str(item["input_group"])
            if ig not in self._input_groups:
                raise ValueError(f"Unknown input_group {ig!r} in joint_md config")
            ig_def = self._input_groups[ig]
            is_def = bool(item.get("is_default_start", False))
            if is_def:
                default_count += 1
            early_on = bool(item.get("uses_early_branch", False))
            late_on = bool(item.get("uses_late_branch", False))
            params = {
                "p4a_features": list(ig_def["features"]),
                "p4a_signs": [int(s) for s in ig_def["signs"]],
                "base_dim": int(ig_def["base_dim"]),
                "p4a_main_min_tau_s": int(self._model_cfg["p4a_main_min_tau_s"]),
                "p4a_main_max_tau_s": int(self._model_cfg["p4a_main_max_tau_s"]),
                "p4a_late_min_tau_s": int(self._model_cfg["p4a_late_min_tau_s"]),
                "p4a_late_max_tau_s": int(self._model_cfg["p4a_late_max_tau_s"]),
                "early_features": list(self._early_cfg["features"]) if early_on else [],
                "early_signs": [int(s) for s in self._early_cfg["signs"]] if early_on else [],
            }
            specs.append(
                RouteConfigSpec(
                    route="B",
                    config_id=str(item["config_id"]),
                    input_group=ig,
                    is_default_start=is_def,
                    complexity_dim=int(item["complexity_dim"]),
                    requires_valve_p4a=bool(item.get("requires_valve_p4a", ig_def["requires_valve_p4a"])),
                    requires_valve_p3b=bool(item.get("requires_valve_p3b", False)),
                    uses_early_branch=early_on,
                    uses_late_branch=late_on,
                    params=params,
                    description=str(item.get("description", "")),
                )
            )
        if len(specs) > 12:
            raise ValueError(f"Route B supports at most 12 configs, got {len(specs)}")
        if default_count != 1:
            raise ValueError(f"Route B must designate exactly 1 default config, got {default_count}")
        return specs

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return the 12 pre-registered Route B candidate configurations."""
        return list(self._specs)

    def _resolve_group_features(self, config: RouteConfigSpec) -> tuple[tuple[str, ...], list[int]]:
        if config.input_group in self._input_groups:
            ig = self._input_groups[config.input_group]
            feats = tuple(str(f) for f in config.params.get("p4a_features", ig["features"]))
            signs = [int(s) for s in config.params.get("p4a_signs", ig["signs"])]
            return feats, signs
        if "p4a_features" in config.params:
            feats = tuple(str(f) for f in config.params["p4a_features"])
            signs = [int(s) for s in config.params.get("p4a_signs", [1] * len(feats))]
            return feats, signs
        raise ValueError(f"Unsupported input_group {config.input_group!r} for Route B")

    def _fit_p4a_branch(
        self,
        bundle: JointInputBundle,
        *,
        branch_name: str,
        features: tuple[str, ...],
        signs: Sequence[int],
        min_tau_s: int,
        max_tau_s: int,
        require_late_gate: bool,
    ) -> tuple[P4ABranchState, dict[str, Any]]:
        offs = np.asarray(bundle.curves.p4a_offsets_s, dtype=np.int64)
        col_ix = np.flatnonzero((offs >= min_tau_s) & (offs <= max_tau_s))
        if col_ix.size == 0:
            st = P4ABranchState(
                branch=branch_name,
                active=False,
                status="fit_failed",
                reason=f"empty_tau_window_{min_tau_s}_{max_tau_s}",
                features=features,
                min_tau_s=min_tau_s,
                max_tau_s=max_tau_s,
                require_late_gate=require_late_gate,
            )
            return st, {"status": st.status, "reason": st.reason}

        x_tensor = _extract_curve_tensors(bundle.curves, features, col_ix)
        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        before_unload = np.asarray(bundle.curves.before_unload_mask[:, col_ix], dtype=bool)
        valid_mask = anchor_valid[:, None] & before_unload & np.all(np.isfinite(x_tensor), axis=2)
        if require_late_gate:
            valid_mask &= np.asarray(bundle.curves.late_gate_ok_mask[:, col_ix], dtype=bool)

        fit_cycle_n = int(np.sum(np.any(valid_mask, axis=1)))
        x_rows = x_tensor[valid_mask]
        params, diag = _fit_cone_md_matrix(
            x_rows,
            features,
            signs,
            fit_cycle_n=fit_cycle_n,
            model_cfg=self._model_cfg,
            cal_cfg=self._cal_cfg,
        )
        if params is None:
            st = P4ABranchState(
                branch=branch_name,
                active=False,
                status=str(diag["status"]),
                reason=f"{branch_name}:{diag['reason']}",
                features=features,
                min_tau_s=min_tau_s,
                max_tau_s=max_tau_s,
                require_late_gate=require_late_gate,
            )
            return st, diag

        st = P4ABranchState(
            branch=branch_name,
            active=True,
            status="ok",
            reason="",
            features=features,
            min_tau_s=min_tau_s,
            max_tau_s=max_tau_s,
            require_late_gate=require_late_gate,
            params=params,
        )
        return st, diag

    def _fit_early_branch(self, bundle: JointInputBundle) -> tuple[EarlyP2P3BranchState, dict[str, Any]]:
        early_feats = tuple(str(f) for f in self._early_cfg["features"])
        early_signs = [int(s) for s in self._early_cfg["signs"]]
        if len(early_feats) != 4:
            raise ValueError(f"Expected 4 early features, got {early_feats}")

        n = bundle.n_cycles
        min_fit_cycles = int(self._model_cfg["min_fit_cycles"])
        min_std = float(self._model_cfg["min_feature_std"])

        vals = np.full((n, 4), np.nan, dtype=np.float64)
        times = np.full((n, 4), np.nan, dtype=np.float64)
        for j, fname in enumerate(early_feats):
            tname = EARLY_BRANCH_TIME_COLS[fname]
            if fname in bundle.cycles.columns:
                vals[:, j] = bundle.cycles[fname].to_numpy(dtype=np.float64)
            if tname in bundle.cycles.columns:
                times[:, j] = bundle.cycles[tname].to_numpy(dtype=np.float64)

        active_flags = [False, False, False, False]
        degenerate_feats: list[str] = []
        for j, fname in enumerate(early_feats):
            ok = np.isfinite(vals[:, j]) & np.isfinite(times[:, j])
            cnt = int(np.sum(ok))
            sd = float(np.std(vals[ok, j], ddof=1)) if cnt >= 2 else 0.0
            if cnt >= min_fit_cycles and math.isfinite(sd) and sd > min_std:
                active_flags[j] = True
            else:
                degenerate_feats.append(fname)

        if not any(active_flags):
            reason = f"early_p2_p3:no_active_features({','.join(degenerate_feats)})"
            st = EarlyP2P3BranchState(
                branch=str(self._early_cfg.get("branch_name", "early_p2_p3")),
                active=False,
                status="degenerate",
                reason=reason,
                active_feature_mask=tuple(active_flags),
            )
            return st, {
                "status": "degenerate",
                "reason": reason,
                "active_features": [],
                "degenerate_features": degenerate_feats,
            }

        subset_models: dict[int, ConeMDModelParams] = {}
        subset_failures: dict[int, dict[str, Any]] = {}
        for code in range(1, 16):
            sub_idx = [j for j in range(4) if (code >> j) & 1]
            if not all(active_flags[j] for j in sub_idx):
                continue
            ok_sub = np.all(np.isfinite(vals[:, sub_idx]) & np.isfinite(times[:, sub_idx]), axis=1)
            n_ok = int(np.sum(ok_sub))
            x_sub = vals[ok_sub][:, sub_idx]
            sub_feats = [early_feats[j] for j in sub_idx]
            sub_signs = [early_signs[j] for j in sub_idx]
            # Early checkpoints are 1 row per cycle, so row count equals cycle count.
            sub_model_cfg = dict(self._model_cfg)
            sub_model_cfg["min_fit_rows"] = max(min_fit_cycles, len(sub_idx) + 2)
            params, diag = _fit_cone_md_matrix(
                x_sub,
                sub_feats,
                sub_signs,
                fit_cycle_n=n_ok,
                model_cfg=sub_model_cfg,
                cal_cfg=self._cal_cfg,
            )
            if params is not None:
                subset_models[code] = params
            else:
                subset_failures[code] = diag

        if not subset_models:
            reason = "early_p2_p3:all_subsets_failed"
            st = EarlyP2P3BranchState(
                branch=str(self._early_cfg.get("branch_name", "early_p2_p3")),
                active=False,
                status="degenerate",
                reason=reason,
                active_feature_mask=tuple(active_flags),
                subset_failures=subset_failures,
            )
            return st, {
                "status": "degenerate",
                "reason": reason,
                "active_features": [early_feats[j] for j in range(4) if active_flags[j]],
                "degenerate_features": degenerate_feats,
                "subset_failures": subset_failures,
            }

        full_code = sum((1 << j) for j in range(4) if active_flags[j])
        full_diag = (
            {
                "shrinkage_used": subset_models[full_code].shrinkage_used,
                "cond_number": subset_models[full_code].cond_number,
                "fit_cycle_n": subset_models[full_code].fit_cycle_n,
            }
            if full_code in subset_models
            else {}
        )
        st = EarlyP2P3BranchState(
            branch=str(self._early_cfg.get("branch_name", "early_p2_p3")),
            active=True,
            status="ok",
            reason="",
            active_feature_mask=tuple(active_flags),
            subset_models=subset_models,
            subset_failures=subset_failures,
        )
        return st, {
            "status": "ok",
            "reason": "",
            "active_features": [early_feats[j] for j in range(4) if active_flags[j]],
            "degenerate_features": degenerate_feats,
            "n_fitted_subsets": len(subset_models),
            "subset_failures": subset_failures,
            **full_diag,
        }

    def fit(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit Route B models strictly on normal fit-fold cycles in train_bundle."""
        avail = train_bundle.channel_availability
        base_diag: dict[str, Any] = {
            "machine": train_bundle.machine,
            "split_role": train_bundle.split_role,
            "fold_id": int(train_bundle.fold_id),
            "seed": int(seed),
            "fit_n_cycles": int(train_bundle.n_cycles),
            "valve_active_p4a": bool(avail.valve_active_p4a),
            "valve_active_p3b": bool(avail.valve_active_p3b),
            "unload_boundary_reliable_in_fit": bool(avail.unload_boundary_reliable_in_fit),
            "p4a_conservative_cap_s": int(avail.p4a_conservative_cap_s),
            "branches": {},
        }

        if config.requires_valve_p4a and not avail.valve_active_p4a:
            reason = "valve_inactive_p4a_in_fit"
            base_diag["branches"]["p4a_main"] = {"status": "not_applicable", "reason": reason}
            LOGGER.info(
                "Route B %s (%s fold=%d): not_applicable (%s)",
                config.config_id,
                train_bundle.machine,
                train_bundle.fold_id,
                reason,
            )
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=reason,
                state=None,
                diagnostics=base_diag,
            )

        p4a_features, p4a_signs = self._resolve_group_features(config)
        main_min = int(config.params.get("p4a_main_min_tau_s", self._model_cfg["p4a_main_min_tau_s"]))
        main_max = int(config.params.get("p4a_main_max_tau_s", self._model_cfg["p4a_main_max_tau_s"]))
        main_state, main_diag = self._fit_p4a_branch(
            train_bundle,
            branch_name="p4a_main",
            features=p4a_features,
            signs=p4a_signs,
            min_tau_s=main_min,
            max_tau_s=main_max,
            require_late_gate=False,
        )
        base_diag["branches"]["p4a_main"] = main_diag

        if not main_state.active:
            LOGGER.info(
                "Route B %s (%s fold=%d): %s (%s)",
                config.config_id,
                train_bundle.machine,
                train_bundle.fold_id,
                main_state.status,
                main_state.reason,
            )
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status=main_state.status,
                reason=main_state.reason,
                state=None,
                diagnostics=base_diag,
            )

        late_state: P4ABranchState | None = None
        if config.uses_late_branch:
            late_min = int(config.params.get("p4a_late_min_tau_s", self._model_cfg["p4a_late_min_tau_s"]))
            late_max = int(config.params.get("p4a_late_max_tau_s", self._model_cfg["p4a_late_max_tau_s"]))
            late_state, late_diag = self._fit_p4a_branch(
                train_bundle,
                branch_name="p4a_late",
                features=p4a_features,
                signs=p4a_signs,
                min_tau_s=late_min,
                max_tau_s=late_max,
                require_late_gate=True,
            )
            base_diag["branches"]["p4a_late"] = late_diag
            if not late_state.active:
                base_diag["late_branch_inactive"] = True
                LOGGER.info(
                    "Route B %s (%s fold=%d): p4a_late inactive (%s)",
                    config.config_id,
                    train_bundle.machine,
                    train_bundle.fold_id,
                    late_state.reason,
                )

        early_state: EarlyP2P3BranchState | None = None
        if config.uses_early_branch:
            early_state, early_diag = self._fit_early_branch(train_bundle)
            base_diag["branches"]["early_p2_p3"] = early_diag
            if not early_state.active:
                base_diag["early_branch_inactive"] = True
                LOGGER.info(
                    "Route B %s (%s fold=%d): early_p2_p3 inactive (%s)",
                    config.config_id,
                    train_bundle.machine,
                    train_bundle.fold_id,
                    early_state.reason,
                )

        state = FittedRouteBState(
            p4a_main=main_state,
            p4a_late=late_state,
            early_p2_p3=early_state,
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state=state,
            diagnostics=base_diag,
        )

    def _score_p4a_branch(
        self,
        eval_bundle: JointInputBundle,
        config: RouteConfigSpec,
        branch_state: P4ABranchState,
    ) -> pd.DataFrame:
        if not branch_state.active or branch_state.params is None:
            return build_not_applicable_score_frame(
                eval_bundle,
                config,
                branch_state.reason,
                branch=branch_state.branch,
            )

        offs = np.asarray(eval_bundle.curves.p4a_offsets_s, dtype=np.int64)
        col_ix = np.flatnonzero((offs >= branch_state.min_tau_s) & (offs <= branch_state.max_tau_s))
        if col_ix.size == 0:
            return build_not_applicable_score_frame(
                eval_bundle,
                config,
                f"empty_tau_window_{branch_state.min_tau_s}_{branch_state.max_tau_s}",
                branch=branch_state.branch,
            )

        n = eval_bundle.n_cycles
        t_len = int(col_ix.size)
        x_tensor = _extract_curve_tensors(eval_bundle.curves, branch_state.features, col_ix)
        anchor_valid = eval_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        before_unload = np.asarray(eval_bundle.curves.before_unload_mask[:, col_ix], dtype=bool)
        scorable_mask = anchor_valid[:, None] & before_unload & np.all(np.isfinite(x_tensor), axis=2)
        if branch_state.require_late_gate:
            scorable_mask &= np.asarray(eval_bundle.curves.late_gate_ok_mask[:, col_ix], dtype=bool)

        score_matrix = np.full((n, t_len), np.nan, dtype=np.float64)
        if np.any(scorable_mask):
            score_matrix[scorable_mask] = _score_cone_md_params(
                x_tensor[scorable_mask],
                branch_state.params,
                self._model_cfg,
            )

        unsc_reason = (
            f"missing_or_gated_{branch_state.branch}"
            if branch_state.require_late_gate
            else "missing_branch_input"
        )
        return build_per_time_score_frame(
            eval_bundle,
            config.config_id,
            branch_state.branch,
            score_matrix,
            scorable_mask,
            offsets_s=offs[col_ix],
            unscorable_reasons=unsc_reason,
            timing_label="causal_online_p4a",
            fallback_used=False,
            support_n=float(branch_state.params.fit_cycle_n),
            is_applicable=True,
        )

    def _score_early_branch(
        self,
        eval_bundle: JointInputBundle,
        config: RouteConfigSpec,
        early_state: EarlyP2P3BranchState,
    ) -> pd.DataFrame:
        if not early_state.active:
            return build_not_applicable_score_frame(
                eval_bundle,
                config,
                early_state.reason,
                branch=early_state.branch,
            )

        n = eval_bundle.n_cycles
        early_feats = tuple(str(f) for f in self._early_cfg["features"])
        cols = list(PER_TIME_SCORE_COLUMNS) + list(OPTIONAL_SCORE_COLUMNS)
        if n == 0:
            return pd.DataFrame(
                {
                    "machine": np.empty(0, dtype=object),
                    "cycle_idx": np.empty(0, dtype=np.int64),
                    "config_id": np.empty(0, dtype=object),
                    "branch": np.empty(0, dtype=object),
                    "rel_t0_s": np.empty(0, dtype=np.float64),
                    "abs_time_s": np.empty(0, dtype=np.float64),
                    "raw_score": np.empty(0, dtype=np.float64),
                    "scorable": np.empty(0, dtype=bool),
                    "reason": np.empty(0, dtype=object),
                    "timing_label": np.empty(0, dtype=object),
                    "fallback_used": np.empty(0, dtype=bool),
                    "support_n": np.empty(0, dtype=np.float64),
                    "is_applicable": np.empty(0, dtype=bool),
                },
                columns=cols,
            )

        vals = np.full((n, 4), np.nan, dtype=np.float64)
        times = np.full((n, 4), np.nan, dtype=np.float64)
        for j, fname in enumerate(early_feats):
            tname = EARLY_BRANCH_TIME_COLS[fname]
            if fname in eval_bundle.cycles.columns:
                vals[:, j] = eval_bundle.cycles[fname].to_numpy(dtype=np.float64)
            if tname in eval_bundle.cycles.columns:
                times[:, j] = eval_bundle.cycles[tname].to_numpy(dtype=np.float64)

        active_arr = np.asarray(early_state.active_feature_mask, dtype=bool)
        fin_ft = active_arr[None, :] & np.isfinite(vals) & np.isfinite(times)

        # Causal prefix availability at each checkpoint s: include j iff t_j <= t_s and finite.
        mask_code = np.zeros((n, 4), dtype=np.int64)
        fb_mat = np.zeros((n, 4), dtype=bool)
        for s in range(4):
            if not active_arr[s]:
                continue
            trig = fin_ft[:, s]
            t_s = times[:, s]
            code_s = np.zeros(n, dtype=np.int64)
            prior_miss = np.zeros(n, dtype=bool)
            for j in range(4):
                if not active_arr[j]:
                    continue
                avail_j = trig & fin_ft[:, j] & (times[:, j] <= t_s)
                code_s[avail_j] += 1 << j
                if j < s:
                    prior_miss |= trig & (~avail_j)
            mask_code[trig, s] = code_s[trig]
            fb_mat[trig, s] = prior_miss[trig]

        score_mat = np.full((n, 4), np.nan, dtype=np.float64)
        sup_mat = np.full((n, 4), np.nan, dtype=np.float64)
        for code in np.unique(mask_code):
            c_int = int(code)
            if c_int <= 0:
                continue
            params = early_state.subset_models.get(c_int)
            if params is None:
                continue
            ii, ss = np.nonzero(mask_code == c_int)
            sub_cols = np.asarray([j for j in range(4) if (c_int >> j) & 1], dtype=np.int64)
            x_sub = vals[ii[:, None], sub_cols[None, :]]
            score_mat[ii, ss] = _score_cone_md_params(x_sub, params, self._model_cfg)
            sup_mat[ii, ss] = float(params.fit_cycle_n)

        scorable_mat = np.isfinite(score_mat) & np.isfinite(times)
        r_ix, c_ix = np.nonzero(scorable_mat)
        n_ok = int(r_ix.size)

        has_any = np.any(scorable_mat, axis=1)
        unsc_ix = np.flatnonzero(~has_any)
        n_unsc = int(unsc_ix.size)

        cycle_ids = eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        anchors = eval_bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
        starts = eval_bundle.cycles["start_sec"].to_numpy(dtype=np.float64)

        total = n_ok + n_unsc
        out_cycle = np.empty(total, dtype=np.int64)
        out_rel = np.empty(total, dtype=np.float64)
        out_abs = np.empty(total, dtype=np.float64)
        out_raw = np.empty(total, dtype=np.float64)
        out_sc = np.empty(total, dtype=bool)
        out_reason = np.empty(total, dtype=object)
        out_fb = np.empty(total, dtype=bool)
        out_sup = np.empty(total, dtype=np.float64)

        if n_ok > 0:
            abs_ok = times[r_ix, c_ix]
            anc_ok = anchors[r_ix]
            out_cycle[:n_ok] = cycle_ids[r_ix]
            out_abs[:n_ok] = abs_ok
            out_rel[:n_ok] = np.where(np.isfinite(anc_ok), abs_ok - anc_ok, np.nan)
            out_raw[:n_ok] = score_mat[r_ix, c_ix]
            out_sc[:n_ok] = True
            out_reason[:n_ok] = ""
            out_fb[:n_ok] = fb_mat[r_ix, c_ix]
            out_sup[:n_ok] = sup_mat[r_ix, c_ix]

        if n_unsc > 0:
            out_cycle[n_ok:] = cycle_ids[unsc_ix]
            out_rel[n_ok:] = np.nan
            out_abs[n_ok:] = np.where(np.isfinite(anchors[unsc_ix]), anchors[unsc_ix], starts[unsc_ix])
            out_raw[n_ok:] = np.nan
            out_sc[n_ok:] = False
            out_reason[n_ok:] = "missing_early_p2_p3"
            out_fb[n_ok:] = False
            out_sup[n_ok:] = np.nan

        return pd.DataFrame(
            {
                "machine": np.full(total, eval_bundle.machine, dtype=object),
                "cycle_idx": out_cycle,
                "config_id": np.full(total, config.config_id, dtype=object),
                "branch": np.full(total, early_state.branch, dtype=object),
                "rel_t0_s": out_rel,
                "abs_time_s": out_abs,
                "raw_score": out_raw,
                "scorable": out_sc,
                "reason": out_reason,
                "timing_label": np.full(total, "causal_online_pre_t0", dtype=object),
                "fallback_used": out_fb,
                "support_n": out_sup,
                "is_applicable": np.full(total, True, dtype=bool),
            },
            columns=cols,
        )

    def score(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Score every cycle/timestamp causally in columnar vectorized form."""
        if (not fit_result.applicable) or fit_result.state is None:
            return build_not_applicable_score_frame(
                eval_bundle,
                fit_result.config,
                fit_result.reason or "not_applicable",
            )

        if not isinstance(fit_result.state, FittedRouteBState):
            raise TypeError(f"Expected FittedRouteBState, got {type(fit_result.state)!r}")

        state = fit_result.state
        df_main = self._score_p4a_branch(eval_bundle, fit_result.config, state.p4a_main)
        frames: list[pd.DataFrame] = [df_main]

        if state.early_p2_p3 is not None:
            frames.append(self._score_early_branch(eval_bundle, fit_result.config, state.early_p2_p3))

        if state.p4a_late is not None:
            frames.append(self._score_p4a_branch(eval_bundle, fit_result.config, state.p4a_late))

        if len(frames) == 1:
            return df_main
        return pd.concat(frames, ignore_index=True)


def make_model(config_path: Path | None = None) -> JointRouteModel:
    """Zero-argument factory returning a Route B JointRouteModel instance."""
    return JointMDModel(config_path=config_path)


__all__ = [
    "ConeMDModelParams",
    "DEFAULT_CONFIG_PATH",
    "EarlyP2P3BranchState",
    "FittedRouteBState",
    "JointMDModel",
    "P4ABranchState",
    "make_model",
    "solve_cone_mahalanobis",
]
