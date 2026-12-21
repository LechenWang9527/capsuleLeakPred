"""Route C (GMM / GMR) operating-regime and conditional upper-tail scoring model.

Implements 12 pre-registered configurations crossing 2 covariate groups (process only vs.
process + pre-exhaust thermal state), 3 component counts (K = 1, 2, 3), and 2 inference modes
(hard X-regime grouping vs. full Gaussian Mixture Regression preserving multimodal tails).

Strict Causality & Regime-Selection Guard
-----------------------------------------
Regime gating weights ``w_k(X) = P(C = k | X)`` are computed exclusively from pre-exhaust
covariates ``X`` (never from evaluated P4A temperature rise ``Y``). Upper-tail anomaly scores
``-log10 P(Y >= y | X)`` evaluate positive warming deviations without SciPy dependencies.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.features.joint_inputs import (
    PROCESS_FEATURE_COLS,
    THERMAL_STATE_FEATURE_COLS,
    JointInputBundle,
    RouteConfigSpec,
    RouteFitResult,
    build_not_applicable_score_frame,
    build_per_time_score_frame,
    load_joint_config,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "joint_gmm.yaml"

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_10 = math.log(10.0)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _default_gmm_config() -> dict[str, Any]:
    """Return built-in default Route C configuration mirroring configs/joint_gmm.yaml."""
    configs: list[dict[str, Any]] = []
    for input_group, label in (
        ("process", "Process covariates only"),
        ("process_thermal", "Process plus pre-exhaust thermal covariates"),
    ):
        for k in (1, 2, 3):
            for mode in ("gmr", "hard_group"):
                short_grp = "proc" if input_group == "process" else "proc_therm"
                short_mode = "gmr" if mode == "gmr" else "hard"
                is_default = (input_group == "process") and (k == 1) and (mode == "gmr")
                configs.append(
                    {
                        "config_id": f"C_{short_grp}_k{k}_{short_mode}",
                        "input_group": input_group,
                        "n_components": k,
                        "mode": mode,
                        "is_default_start": is_default,
                        "description": f"{label}, {k}-component {mode}.",
                    }
                )
    return {
        "version": 1,
        "route": "C",
        "study": "joint_selection_v1",
        "seed": 42,
        "input_groups": {
            "process": {
                "covariates": list(PROCESS_FEATURE_COLS),
                "requires_thermal": False,
            },
            "process_thermal": {
                "covariates": list(PROCESS_FEATURE_COLS) + list(THERMAL_STATE_FEATURE_COLS),
                "requires_thermal": True,
            },
        },
        "gmm": {
            "n_init": 5,
            "max_iter": 100,
            "tol": 1.0e-6,
            "reg_covar": 0.05,
            "min_feature_std": 1.0e-8,
            "min_fit_cycles_base": 8,
            "min_fit_cycles_per_component": 3,
            "min_fit_cov_rate": 0.5,
            "min_component_weight": 0.001,
            "min_component_n": 0.99,
        },
        "gmr": {
            "ridge_alpha": 2.0,
            "prior_strength": 3.0,
            "sigma_floor": 0.25,
            "early_summary_end_tau": 20,
            "late_summary_start_tau": 21,
            "min_tau_fit_samples": 5,
            "min_component_tau_samples": 3.0,
        },
        "scoring": {
            "score_scale": "neg_log10_sf",
            "early_end_tau": 20,
            "low_density_d2_mult": 2.0,
            "low_density_d2_per_dim": 16.0,
            "low_density_logp_margin": 12.0,
        },
        "configs": configs,
    }


@dataclass(frozen=True)
class FittedGMMState:
    """Frozen fit-fold parameters for Route C GMM grouping or GMR conditioning."""

    mode: str  # "hard_group" or "gmr"
    input_group: str
    n_components: int
    active_x_cols: tuple[str, ...]
    dropped_x_cols: tuple[str, ...]
    fit_n: int
    n_offsets: int
    x_mean: np.ndarray  # (D,)
    x_std: np.ndarray  # (D,)
    pi: np.ndarray  # (K,)
    x_means: np.ndarray  # (K, D) in standardized space
    x_covs: np.ndarray  # (K, D, D)
    x_precs: np.ndarray  # (K, D, D)
    x_logdets: np.ndarray  # (K,)
    low_density_d2_thresh: float
    low_density_logp_thresh: float
    y_tau_valid: np.ndarray  # (T,) bool
    global_y_mean: np.ndarray  # (T,)
    global_y_std: np.ndarray  # (T,)
    comp_support_n: np.ndarray  # (K,)
    cluster_y_mean: np.ndarray | None = None  # (K, T) for hard_group
    cluster_y_std: np.ndarray | None = None  # (K, T) for hard_group
    gmr_intercepts: np.ndarray | None = None  # (K, T) for gmr
    gmr_betas: np.ndarray | None = None  # (K, D, T) for gmr
    gmr_stds: np.ndarray | None = None  # (K, T) for gmr
    fit_log_ll: float = float("nan")
    em_n_iter: int = 0
    gmr_summary_cols: tuple[str, ...] = field(default_factory=tuple)


def _log_norm_sf(z: np.ndarray | float) -> np.ndarray:
    """Compute vectorized log P(N(0, 1) >= z) without SciPy across all real z.

    Uses an all-positive power series for ``|z| < 3.5`` and Laplace's continued
    fraction for Mills ratio when ``|z| >= 3.5`` to avoid underflow on extreme tails.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    orig_shape = z_arr.shape
    flat = z_arr.ravel()
    out = np.full(flat.shape, np.nan, dtype=np.float64)
    fin_mask = np.isfinite(flat)
    if not np.any(fin_mask):
        return out.reshape(orig_shape)

    small_mask = fin_mask & (np.abs(flat) < 3.5)
    if np.any(small_mask):
        zs = flat[small_mask]
        x = np.abs(zs) * _INV_SQRT2
        x2 = x * x
        term = x.copy()
        total = x.copy()
        for n in range(1, 38):
            term = term * (2.0 * x2) / float(2 * n + 1)
            total = total + term
        erf_abs = np.clip(_TWO_OVER_SQRT_PI * np.exp(-x2) * total, 0.0, 1.0)
        sf_small = np.where(zs >= 0.0, 0.5 * (1.0 - erf_abs), 0.5 * (1.0 + erf_abs))
        out[small_mask] = np.log(np.maximum(sf_small, 1e-300))

    pos_mask = fin_mask & (flat >= 3.5)
    if np.any(pos_mask):
        zp = flat[pos_mask]
        cf = zp.copy()
        for m in range(36, 0, -1):
            cf = zp + float(m) / cf
        mills = 1.0 / cf
        out[pos_mask] = -0.5 * (zp * zp) - 0.5 * _LOG_2PI + np.log(mills)

    neg_mask = fin_mask & (flat <= -3.5)
    if np.any(neg_mask):
        zn = -flat[neg_mask]
        cf = zn.copy()
        for m in range(36, 0, -1):
            cf = zn + float(m) / cf
        mills = 1.0 / cf
        log_sf_pos = -0.5 * (zn * zn) - 0.5 * _LOG_2PI + np.log(mills)
        out[neg_mask] = np.log1p(-np.exp(log_sf_pos))

    out[fin_mask] = np.minimum(0.0, out[fin_mask])
    return out.reshape(orig_shape)


def _regularize_and_invert_cov(
    cov: np.ndarray,
    add_reg_covar: float,
    min_eig: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Symmetrize covariance, enforce SPD eigenvalue floor, and return (cov, prec, logdet)."""
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T)
    if add_reg_covar > 0.0:
        sym = sym + float(add_reg_covar) * np.eye(d, dtype=np.float64)
    floor = max(float(add_reg_covar), float(min_eig))
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, floor)
    c_spd = (eigvecs * eigvals[None, :]) @ eigvecs.T
    c_spd = 0.5 * (c_spd + c_spd.T)
    prec = (eigvecs / eigvals[None, :]) @ eigvecs.T
    prec = 0.5 * (prec + prec.T)
    logdet = float(np.sum(np.log(eigvals)))
    return c_spd, prec, logdet


def _gaussian_log_pdf_batch(
    x: np.ndarray,
    mean: np.ndarray,
    prec: np.ndarray,
    logdet: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute batch Gaussian log-density and squared Mahalanobis distance."""
    d = x.shape[1]
    diff = x - mean[None, :]
    maha = np.sum((diff @ prec) * diff, axis=1)
    log_pdf = -0.5 * (float(d) * _LOG_2PI + logdet + maha)
    return log_pdf, maha


def _kmeans_pp_init(
    data: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Initialize K component responsibilities via seeded k-means++ and brief Lloyd steps."""
    n = data.shape[0]
    if n < k:
        return None
    centers = np.empty((k, data.shape[1]), dtype=np.float64)
    first_ix = int(rng.integers(0, n))
    centers[0] = data[first_ix]
    min_d2 = np.sum((data - centers[0][None, :]) ** 2, axis=1)

    for c in range(1, k):
        total = float(np.sum(min_d2))
        if not math.isfinite(total) or total <= 1e-15:
            return None
        probs = min_d2 / total
        nxt = int(rng.choice(n, p=probs))
        centers[c] = data[nxt]
        d2_new = np.sum((data - centers[c][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(15):
        d2_all = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2_all, axis=1)
        for c in range(k):
            mask = new_labels == c
            if np.any(mask):
                centers[c] = np.mean(data[mask], axis=0)
            else:
                far_ix = int(np.argmax(np.min(d2_all, axis=1)))
                new_labels[far_ix] = c
                centers[c] = data[far_ix]
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

    if k == 1:
        return np.ones((n, 1), dtype=np.float64)

    resp = np.full((n, k), 0.05 / float(k - 1), dtype=np.float64)
    resp[np.arange(n), labels] = 0.95
    return resp


def _fit_gmm_em(
    data: np.ndarray,
    k: int,
    *,
    n_init: int,
    max_iter: int,
    tol: float,
    reg_covar: float,
    min_component_weight: float,
    min_component_n: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int] | None:
    """Fit a K-component multivariate GMM via EM, handling missing data via conditional E-step."""
    n, p = data.shape
    obs_mask = np.isfinite(data)
    complete_rows = np.all(obs_mask, axis=1)
    n_complete = int(np.sum(complete_rows))

    if k == 1:
        means = np.zeros((1, p), dtype=np.float64)
        covs = np.zeros((1, p, p), dtype=np.float64)
        for j in range(p):
            col = data[obs_mask[:, j], j]
            means[0, j] = float(np.mean(col)) if col.size else 0.0
        filled = np.where(obs_mask, data, means[0][None, :])
        diff = filled - means[0][None, :]
        cov_raw = (diff.T @ diff) / float(max(1, n))
        cov_spd, prec_spd, logdet = _regularize_and_invert_cov(cov_raw, reg_covar)
        covs[0] = cov_spd
        ll = float(np.sum(_gaussian_log_pdf_batch(filled, means[0], prec_spd, logdet)[0]))
        return (
            np.array([1.0], dtype=np.float64),
            means,
            covs,
            np.ones((n, 1), dtype=np.float64),
            ll,
            1,
        )

    # Group rows by missingness pattern (at most a handful when only summary Y columns can be NaN).
    pattern_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pat_map: dict[bytes, list[int]] = {}
    for i in range(n):
        key = obs_mask[i].tobytes()
        pat_map.setdefault(key, []).append(i)
    for key, idx_list in pat_map.items():
        row_ix = np.asarray(idx_list, dtype=np.int64)
        m_bool = np.frombuffer(key, dtype=bool)
        pattern_groups.append((row_ix, np.flatnonzero(m_bool), np.flatnonzero(~m_bool)))

    # Prepare complete matrix for k-means++ seeding (impute missing entries with col mean only for init).
    init_data = data.copy()
    if n_complete < n:
        col_means = np.nanmean(init_data, axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        nan_ix = np.nonzero(~obs_mask)
        init_data[nan_ix] = col_means[nan_ix[1]]

    best_result: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int] | None = None
    best_ll = -float("inf")

    for init_i in range(max(1, int(n_init))):
        rng = np.random.default_rng(int(seed) + init_i * 997)
        resp = _kmeans_pp_init(init_data, k, rng)
        if resp is None:
            continue

        pi = np.full(k, 1.0 / float(k), dtype=np.float64)
        means = np.zeros((k, p), dtype=np.float64)
        covs = np.broadcast_to(np.eye(p, dtype=np.float64), (k, p, p)).copy()
        prev_ll = -float("inf")
        final_ll = -float("inf")
        last_log_sum: np.ndarray | None = None
        collapsed = False
        n_iters_used = 0

        for it in range(1, max(1, int(max_iter)) + 1):
            n_iters_used = it
            nk = np.sum(resp, axis=0)
            if np.any(nk < min_component_n):
                if it <= 10:
                    # Reseed dead components from worst-explained / farthest samples.
                    score_pool = last_log_sum.copy() if last_log_sum is not None else None
                    for dead_c in np.flatnonzero(nk < min_component_n):
                        if score_pool is not None:
                            cand = int(np.argmin(score_pool))
                            score_pool[cand] = float("inf")
                        else:
                            donor = int(np.argmax(nk))
                            donor_pts = init_data[resp[:, donor] > 0.5]
                            center_d = np.mean(donor_pts, axis=0) if donor_pts.size else np.mean(init_data, axis=0)
                            cand = int(np.argmax(np.sum((init_data - center_d[None, :]) ** 2, axis=1)))
                        resp[cand, :] = 0.0
                        resp[cand, dead_c] = 1.0
                    nk = np.sum(resp, axis=0)
                if np.any(nk < min_component_n):
                    collapsed = True
                    break

            pi = nk / float(n)
            if np.any(pi < min_component_weight):
                collapsed = True
                break

            # M-step (exact conditional expectations for missing-data patterns).
            new_means = np.zeros((k, p), dtype=np.float64)
            new_covs = np.zeros((k, p, p), dtype=np.float64)
            for c in range(k):
                sum_u = np.zeros(p, dtype=np.float64)
                sum_uu = np.zeros((p, p), dtype=np.float64)
                for row_ix, o_ix, m_ix in pattern_groups:
                    r_pat = resp[row_ix, c]
                    pat_w = float(np.sum(r_pat))
                    if pat_w <= 1e-15:
                        continue
                    if m_ix.size == 0:
                        u_pat = data[row_ix]
                        sum_u += r_pat @ u_pat
                        sum_uu += (u_pat * r_pat[:, None]).T @ u_pat
                    else:
                        u_imp = np.empty((row_ix.size, p), dtype=np.float64)
                        u_o = data[row_ix][:, o_ix]
                        u_imp[:, o_ix] = u_o
                        cov_c = covs[c]
                        cov_oo = cov_c[np.ix_(o_ix, o_ix)]
                        _, prec_oo, _ = _regularize_and_invert_cov(cov_oo, 1e-9)
                        cov_mo = cov_c[np.ix_(m_ix, o_ix)]
                        cov_mm = cov_c[np.ix_(m_ix, m_ix)]
                        gain = cov_mo @ prec_oo
                        delta_o = u_o - means[c, o_ix][None, :]
                        u_imp[:, m_ix] = means[c, m_ix][None, :] + delta_o @ gain.T
                        cond_cov = cov_mm - gain @ cov_mo.T
                        cond_cov = 0.5 * (cond_cov + cond_cov.T)
                        sum_u += r_pat @ u_imp
                        sum_uu += (u_imp * r_pat[:, None]).T @ u_imp
                        sum_uu[np.ix_(m_ix, m_ix)] += pat_w * cond_cov

                mu_c = sum_u / nk[c]
                cov_raw = (sum_uu / nk[c]) - np.outer(mu_c, mu_c)
                cov_spd, _, _ = _regularize_and_invert_cov(cov_raw, reg_covar)
                new_means[c] = mu_c
                new_covs[c] = cov_spd

            means = new_means
            covs = new_covs

            # E-step across observed-coordinate patterns.
            log_probs = np.empty((n, k), dtype=np.float64)
            for row_ix, o_ix, m_ix in pattern_groups:
                if o_ix.size == 0:
                    for c in range(k):
                        log_probs[row_ix, c] = math.log(pi[c])
                    continue
                u_o = data[row_ix][:, o_ix]
                for c in range(k):
                    if m_ix.size == 0:
                        _, prec_oo, logdet_oo = _regularize_and_invert_cov(covs[c], 0.0)
                    else:
                        _, prec_oo, logdet_oo = _regularize_and_invert_cov(covs[c][np.ix_(o_ix, o_ix)], 0.0)
                    lp_o, _ = _gaussian_log_pdf_batch(u_o, means[c, o_ix], prec_oo, logdet_oo)
                    log_probs[row_ix, c] = math.log(pi[c]) + lp_o

            max_lp = np.max(log_probs, axis=1, keepdims=True)
            log_sum = max_lp[:, 0] + np.log(np.sum(np.exp(log_probs - max_lp), axis=1))
            last_log_sum = log_sum
            ll = float(np.sum(log_sum))
            resp = np.exp(log_probs - log_sum[:, None])
            final_ll = ll

            if it > 1 and abs(ll - prev_ll) <= float(tol) * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll

        if collapsed:
            continue
        nk_final = np.sum(resp, axis=0)
        pi_final = nk_final / float(n)
        if np.any(nk_final < min_component_n) or np.any(pi_final < min_component_weight):
            continue
        if final_ll > best_ll and math.isfinite(final_ll):
            best_ll = final_ll
            best_result = (pi_final, means, covs, resp, final_ll, n_iters_used)

    return best_result


class JointGMMModel:
    """Route C model implementing GMM regime grouping and GMR conditional scoring."""

    route: str = "C"

    def __init__(self, cfg: Mapping[str, Any] | None = None) -> None:
        self.cfg: dict[str, Any] = copy.deepcopy(dict(cfg)) if cfg is not None else _default_gmm_config()
        self._configs: list[RouteConfigSpec] = self._build_config_specs()

    def _build_config_specs(self) -> list[RouteConfigSpec]:
        groups_cfg = self.cfg["input_groups"]
        specs: list[RouteConfigSpec] = []
        default_count = 0
        for item in self.cfg["configs"]:
            ig = str(item["input_group"])
            k = int(item["n_components"])
            mode = str(item["mode"])
            if ig not in groups_cfg:
                raise ValueError(f"Unknown input_group {ig!r} in Route C config")
            if k not in (1, 2, 3):
                raise ValueError(f"Route C n_components must be 1, 2, or 3, got {k}")
            if mode not in ("hard_group", "gmr"):
                raise ValueError(f"Unknown Route C mode {mode!r}")
            covs = tuple(str(c) for c in groups_cfg[ig]["covariates"])
            is_def = bool(item.get("is_default_start", False))
            if is_def:
                default_count += 1
            specs.append(
                RouteConfigSpec(
                    route=self.route,
                    config_id=str(item["config_id"]),
                    input_group=ig,
                    is_default_start=is_def,
                    complexity_dim=len(covs) + k,
                    requires_valve_p4a=False,
                    requires_valve_p3b=False,
                    uses_early_branch=False,
                    uses_late_branch=False,
                    params={
                        "input_group": ig,
                        "n_components": k,
                        "mode": mode,
                        "covariates": list(covs),
                    },
                    description=str(item.get("description", "")),
                )
            )
        if len(specs) > 12:
            raise ValueError(f"Route C allows at most 12 configs, got {len(specs)}")
        if default_count != 1:
            raise ValueError(f"Route C requires exactly 1 default start config, got {default_count}")
        return specs

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return the 12 pre-registered Route C configurations."""
        return list(self._configs)

    @staticmethod
    def _branch_name(mode: str) -> str:
        return "gmr_p4a" if mode == "gmr" else "gmm_p4a"

    def _resolve_active_covariates(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
    ) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
        """Select non-degenerate covariates strictly from train_bundle."""
        gmm_cfg = self.cfg["gmm"]
        min_std = float(gmm_cfg["min_feature_std"])
        min_cov_rate = float(gmm_cfg["min_fit_cov_rate"])
        raw_covs = tuple(str(c) for c in config.params["covariates"])
        valve_active_p3b = bool(train_bundle.channel_availability.valve_active_p3b)

        active: list[str] = []
        dropped: list[str] = []
        thermal_set = set(THERMAL_STATE_FEATURE_COLS)
        active_thermal_count = 0

        for col in raw_covs:
            if col == "p3b_hold_valve_pct" and not valve_active_p3b:
                dropped.append(f"{col}:valve_inactive_p3b")
                continue
            if col not in train_bundle.cycles.columns:
                dropped.append(f"{col}:missing_column")
                continue
            vals = train_bundle.cycles[col].to_numpy(dtype=np.float64)
            fin = vals[np.isfinite(vals)]
            cov_rate = float(fin.size / len(vals)) if len(vals) else 0.0
            if cov_rate < min_cov_rate or fin.size < 5:
                dropped.append(f"{col}:low_coverage_{cov_rate:.3f}")
                continue
            sd = float(np.std(fin, ddof=1)) if fin.size >= 2 else 0.0
            if not math.isfinite(sd) or sd <= min_std:
                dropped.append(f"{col}:constant_in_fit")
                continue
            active.append(col)
            if col in thermal_set:
                active_thermal_count += 1

        if config.input_group == "process_thermal" and active_thermal_count == 0:
            return (), tuple(dropped), "thermal_covariates_unavailable_equivalent_to_process"
        if not active:
            return (), tuple(dropped), "no_nondegenerate_covariates"
        return tuple(active), tuple(dropped), None

    def _compute_x_weights(
        self,
        bundle: JointInputBundle,
        state: FittedGMMState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute X-only mixture responsibilities w_k(X) without reading any Y curves."""
        n = bundle.n_cycles
        k = state.n_components

        w_full = np.full((n, k), np.nan, dtype=np.float64)
        log_px_full = np.full(n, np.nan, dtype=np.float64)
        d2_min_full = np.full(n, np.nan, dtype=np.float64)
        low_density_full = np.zeros(n, dtype=bool)
        if n == 0:
            return w_full, np.zeros(n, dtype=bool), log_px_full, d2_min_full, low_density_full

        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        if any(c not in bundle.cycles.columns for c in state.active_x_cols):
            return w_full, np.zeros(n, dtype=bool), log_px_full, d2_min_full, low_density_full

        x_mat = bundle.cycles[list(state.active_x_cols)].to_numpy(dtype=np.float64)
        x_finite = np.all(np.isfinite(x_mat), axis=1)
        valid_x = anchor_valid & x_finite
        if not np.any(valid_x):
            return w_full, valid_x, log_px_full, d2_min_full, low_density_full

        zx = (x_mat[valid_x] - state.x_mean[None, :]) / state.x_std[None, :]
        m = zx.shape[0]
        log_probs = np.empty((m, k), dtype=np.float64)
        d2_mat = np.empty((m, k), dtype=np.float64)
        for c in range(k):
            lp_c, d2_c = _gaussian_log_pdf_batch(
                zx,
                state.x_means[c],
                state.x_precs[c],
                float(state.x_logdets[c]),
            )
            log_probs[:, c] = math.log(float(state.pi[c])) + lp_c
            d2_mat[:, c] = d2_c

        max_lp = np.max(log_probs, axis=1, keepdims=True)
        log_px_val = max_lp[:, 0] + np.log(np.sum(np.exp(log_probs - max_lp), axis=1))
        w_val = np.exp(log_probs - log_px_val[:, None])
        d2_min_val = np.min(d2_mat, axis=1)

        w_full[valid_x] = w_val
        log_px_full[valid_x] = log_px_val
        d2_min_full[valid_x] = d2_min_val
        low_density_full[valid_x] = (
            (log_px_val < state.low_density_logp_thresh)
            | (d2_min_val > state.low_density_d2_thresh)
        )
        return w_full, valid_x, log_px_full, d2_min_full, low_density_full

    def predict_regime_weights(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Return per-cycle X-only regime weights and density diagnostics for audit/testing."""
        n = eval_bundle.n_cycles
        cycle_ids = (
            eval_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            if n > 0
            else np.empty(0, dtype=np.int64)
        )
        if not fit_result.applicable or not isinstance(fit_result.state, FittedGMMState):
            return pd.DataFrame(
                {
                    "machine": np.full(n, eval_bundle.machine, dtype=object),
                    "cycle_idx": cycle_ids,
                    "config_id": np.full(n, fit_result.config.config_id, dtype=object),
                    "valid_x": np.zeros(n, dtype=bool),
                    "assigned_cluster": np.full(n, -1, dtype=np.int64),
                    "log_px": np.full(n, np.nan, dtype=np.float64),
                    "min_d2_x": np.full(n, np.nan, dtype=np.float64),
                    "low_density_fallback": np.zeros(n, dtype=bool),
                    "support_n": np.full(n, np.nan, dtype=np.float64),
                }
            )

        state = fit_result.state
        w_full, valid_x, log_px, d2_min, low_dens = self._compute_x_weights(eval_bundle, state)
        assigned = np.full(n, -1, dtype=np.int64)
        support = np.full(n, np.nan, dtype=np.float64)
        if np.any(valid_x):
            k_star = np.argmax(w_full[valid_x], axis=1)
            assigned[valid_x] = k_star
            if state.mode == "hard_group":
                sup_val = np.where(low_dens[valid_x], float(state.fit_n), state.comp_support_n[k_star])
            else:
                mix_sup = w_full[valid_x] @ state.comp_support_n
                sup_val = np.where(low_dens[valid_x], float(state.fit_n), mix_sup)
            support[valid_x] = sup_val

        cols: dict[str, Any] = {
            "machine": np.full(n, eval_bundle.machine, dtype=object),
            "cycle_idx": cycle_ids,
            "config_id": np.full(n, fit_result.config.config_id, dtype=object),
            "valid_x": valid_x,
            "assigned_cluster": assigned,
            "log_px": log_px,
            "min_d2_x": d2_min,
            "low_density_fallback": low_dens,
            "support_n": support,
        }
        for c in range(state.n_components):
            cols[f"w_{c}"] = w_full[:, c]
        return pd.DataFrame(cols)

    def fit(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit Route C GMM or GMR model strictly on normal historical train_bundle."""
        if train_bundle.n_cycles == 0:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason="empty_train_bundle",
            )

        k = int(config.params["n_components"])
        mode = str(config.params["mode"])
        input_group = str(config.params["input_group"])
        gmm_cfg = self.cfg["gmm"]
        gmr_cfg = self.cfg["gmr"]
        sc_cfg = self.cfg["scoring"]

        active_cols, dropped_cols, cov_err = self._resolve_active_covariates(train_bundle, config)
        if cov_err is not None:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable" if "equivalent" in cov_err else "degenerate",
                reason=cov_err,
                diagnostics={"dropped_x_cols": list(dropped_cols)},
            )

        x_raw = train_bundle.cycles[list(active_cols)].to_numpy(dtype=np.float64)
        anchor_valid = train_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        taus = train_bundle.curves.p4a_offsets_s
        early_end = int(sc_cfg["early_end_tau"])
        p4a_gate_fit = np.where(
            taus[None, :] <= early_end,
            train_bundle.curves.before_unload_mask,
            train_bundle.curves.late_gate_ok_mask,
        )
        y_mat = train_bundle.curves.temp_rise
        y_valid_mat = train_bundle.curves.temp_obs_mask & p4a_gate_fit & np.isfinite(y_mat)
        has_any_y = np.any(y_valid_mat, axis=1)

        fit_valid_mask = anchor_valid & np.all(np.isfinite(x_raw), axis=1) & has_any_y
        n_fit = int(np.sum(fit_valid_mask))
        min_req = max(
            int(gmm_cfg["min_fit_cycles_base"]),
            int(gmm_cfg["min_fit_cycles_per_component"]) * k,
        )
        if n_fit < min_req:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason=f"insufficient_valid_fit_cycles:{n_fit}<{min_req}",
                diagnostics={"active_x_cols": list(active_cols), "dropped_x_cols": list(dropped_cols), "fit_n": n_fit},
            )

        x_fit = x_raw[fit_valid_mask]
        x_mean = np.mean(x_fit, axis=0)
        x_std = np.std(x_fit, axis=0, ddof=1)
        min_std = float(gmm_cfg["min_feature_std"])
        if np.any((~np.isfinite(x_std)) | (x_std <= min_std)):
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason="degenerate_x_std_after_filter",
                diagnostics={"active_x_cols": list(active_cols), "fit_n": n_fit},
            )

        zx_fit = (x_fit - x_mean[None, :]) / x_std[None, :]
        n_unique_x = int(np.unique(np.round(zx_fit, 9), axis=0).shape[0])
        if n_unique_x < k:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason=f"distinct_x_below_components:{n_unique_x}<{k}",
                diagnostics={"active_x_cols": list(active_cols), "fit_n": n_fit},
            )

        y_fit_mat = y_mat[fit_valid_mask]
        y_fit_mask = y_valid_mat[fit_valid_mask]
        reg_covar = float(gmm_cfg["reg_covar"])
        d = len(active_cols)
        n_offsets = y_fit_mat.shape[1]

        summary_cols: list[str] = []
        if mode == "hard_group":
            em_res = _fit_gmm_em(
                zx_fit,
                k,
                n_init=int(gmm_cfg["n_init"]),
                max_iter=int(gmm_cfg["max_iter"]),
                tol=float(gmm_cfg["tol"]),
                reg_covar=reg_covar,
                min_component_weight=float(gmm_cfg["min_component_weight"]),
                min_component_n=float(gmm_cfg["min_component_n"]),
                seed=int(seed),
            )
            if em_res is None:
                return RouteFitResult(
                    route=self.route,
                    config=config,
                    applicable=False,
                    status="fit_failed",
                    reason="gmm_x_em_collapsed",
                    diagnostics={"active_x_cols": list(active_cols), "fit_n": n_fit},
                )
            pi, x_means, x_covs, gamma_train, fit_ll, em_iters = em_res
        else:
            # Joint (X, Y_summary) GMM during fit; test-time weights use ONLY the X marginal.
            e_end = int(gmr_cfg["early_summary_end_tau"])
            l_start = int(gmr_cfg["late_summary_start_tau"])
            early_mask = y_fit_mask[:, : e_end + 1]
            late_mask = y_fit_mask[:, l_start:]

            y_sum_parts: list[np.ndarray] = []
            for label_s, m_sub, slice_arr in (
                ("y_early_mean", early_mask, y_fit_mat[:, : e_end + 1]),
                ("y_late_mean", late_mask, y_fit_mat[:, l_start:]),
            ):
                cnt = np.sum(m_sub, axis=1)
                vals_s = np.full(n_fit, np.nan, dtype=np.float64)
                has_v = cnt > 0
                if np.any(has_v):
                    sums = np.sum(np.where(m_sub[has_v], slice_arr[has_v], 0.0), axis=1)
                    vals_s[has_v] = sums / cnt[has_v].astype(np.float64)
                fin_s = vals_s[np.isfinite(vals_s)]
                if fin_s.size >= max(5, k) and float(np.std(fin_s, ddof=1)) > min_std:
                    mu_s = float(np.mean(fin_s))
                    sd_s = float(np.std(fin_s, ddof=1))
                    y_sum_parts.append((vals_s - mu_s) / sd_s)
                    summary_cols.append(label_s)

            u_fit = np.hstack([zx_fit, np.column_stack(y_sum_parts)]) if y_sum_parts else zx_fit
            em_res = _fit_gmm_em(
                u_fit,
                k,
                n_init=int(gmm_cfg["n_init"]),
                max_iter=int(gmm_cfg["max_iter"]),
                tol=float(gmm_cfg["tol"]),
                reg_covar=reg_covar,
                min_component_weight=float(gmm_cfg["min_component_weight"]),
                min_component_n=float(gmm_cfg["min_component_n"]),
                seed=int(seed),
            )
            if em_res is None:
                return RouteFitResult(
                    route=self.route,
                    config=config,
                    applicable=False,
                    status="fit_failed",
                    reason="joint_gmr_em_collapsed",
                    diagnostics={"active_x_cols": list(active_cols), "fit_n": n_fit},
                )
            pi, u_means, u_covs, gamma_train, fit_ll, em_iters = em_res
            x_means = u_means[:, :d].copy()
            x_covs = u_covs[:, :d, :d].copy()

        # Precompute SPD precisions, log-determinants, and X-only fit density bounds.
        x_covs_spd = np.empty((k, d, d), dtype=np.float64)
        x_precs = np.empty((k, d, d), dtype=np.float64)
        x_logdets = np.empty(k, dtype=np.float64)
        for c in range(k):
            c_spd, p_spd, ld = _regularize_and_invert_cov(x_covs[c], 0.0, min_eig=reg_covar)
            x_covs_spd[c] = c_spd
            x_precs[c] = p_spd
            x_logdets[c] = ld

        log_px_fit_mat = np.empty((n_fit, k), dtype=np.float64)
        d2_fit_mat = np.empty((n_fit, k), dtype=np.float64)
        for c in range(k):
            lp_c, d2_c = _gaussian_log_pdf_batch(zx_fit, x_means[c], x_precs[c], float(x_logdets[c]))
            log_px_fit_mat[:, c] = math.log(float(pi[c])) + lp_c
            d2_fit_mat[:, c] = d2_c
        max_lp_f = np.max(log_px_fit_mat, axis=1, keepdims=True)
        log_px_fit = max_lp_f[:, 0] + np.log(np.sum(np.exp(log_px_fit_mat - max_lp_f), axis=1))
        d2_min_fit = np.min(d2_fit_mat, axis=1)

        d2_q995 = float(np.quantile(d2_min_fit, 0.995))
        logp_q005 = float(np.quantile(log_px_fit, 0.005))
        low_d2_thresh = max(
            d2_q995 * float(sc_cfg["low_density_d2_mult"]),
            float(d) * float(sc_cfg["low_density_d2_per_dim"]),
        )
        low_logp_thresh = logp_q005 - float(sc_cfg["low_density_logp_margin"])

        # Fit per-progress normal distributions for Y_tau (tau = 0..30).
        min_tau_samples = int(gmr_cfg["min_tau_fit_samples"])
        prior_strength = float(gmr_cfg["prior_strength"])
        sigma_floor = float(gmr_cfg["sigma_floor"])
        ridge_alpha = float(gmr_cfg["ridge_alpha"])
        min_comp_tau = float(gmr_cfg["min_component_tau_samples"])

        y_tau_valid = np.zeros(n_offsets, dtype=bool)
        global_y_mean = np.zeros(n_offsets, dtype=np.float64)
        global_y_std = np.full(n_offsets, sigma_floor, dtype=np.float64)

        if mode == "hard_group":
            hard_k_fit = np.argmax(log_px_fit_mat, axis=1)
            comp_support = np.array([float(np.sum(hard_k_fit == c)) for c in range(k)], dtype=np.float64)
            cluster_y_mean = np.zeros((k, n_offsets), dtype=np.float64)
            cluster_y_std = np.full((k, n_offsets), sigma_floor, dtype=np.float64)
            gmr_intercepts = None
            gmr_betas = None
            gmr_stds = None
        else:
            comp_support = np.sum(gamma_train, axis=0).astype(np.float64)
            cluster_y_mean = None
            cluster_y_std = None
            gmr_intercepts = np.zeros((k, n_offsets), dtype=np.float64)
            gmr_betas = np.zeros((k, d, n_offsets), dtype=np.float64)
            gmr_stds = np.full((k, n_offsets), sigma_floor, dtype=np.float64)

        eye_d = np.eye(d, dtype=np.float64)
        for tau in range(n_offsets):
            obs_ix = np.flatnonzero(y_fit_mask[:, tau])
            if obs_ix.size < min_tau_samples:
                continue
            y_tau = y_fit_mat[obs_ix, tau]
            g_mu = float(np.mean(y_tau))
            g_var = float(np.var(y_tau, ddof=1)) if y_tau.size >= 2 else (sigma_floor * sigma_floor)
            g_var = max(sigma_floor * sigma_floor, g_var)
            y_tau_valid[tau] = True
            global_y_mean[tau] = g_mu
            global_y_std[tau] = math.sqrt(g_var)

            if mode == "hard_group":
                assert cluster_y_mean is not None and cluster_y_std is not None
                k_sub = hard_k_fit[obs_ix]
                sub_stats: list[tuple[float, float, float]] = []
                dof_sum = 0.0
                ss_within = 0.0
                for c in range(k):
                    sub = y_tau[k_sub == c]
                    n_sub = float(sub.size)
                    if n_sub >= 1.0:
                        mu_sub = float(np.mean(sub))
                        if sub.size >= 2:
                            var_sub = float(np.var(sub, ddof=1))
                            dof_sum += n_sub - 1.0
                            ss_within += (n_sub - 1.0) * var_sub
                        else:
                            var_sub = float("nan")
                        sub_stats.append((n_sub, mu_sub, var_sub))
                    else:
                        sub_stats.append((0.0, g_mu, float("nan")))

                pooled_var = max(sigma_floor * sigma_floor, ss_within / dof_sum) if dof_sum >= 1.0 else g_var
                for c, (n_sub, mu_sub, var_sub) in enumerate(sub_stats):
                    if n_sub >= min_comp_tau:
                        mu_c = mu_sub
                        eff_var = var_sub if math.isfinite(var_sub) else pooled_var
                        w_shr = n_sub / (n_sub + prior_strength)
                        var_c = w_shr * eff_var + (1.0 - w_shr) * pooled_var
                    elif n_sub >= 1.0:
                        w_mu = n_sub / (n_sub + 2.0)
                        mu_c = w_mu * mu_sub + (1.0 - w_mu) * g_mu
                        eff_var = var_sub if math.isfinite(var_sub) else pooled_var
                        w_shr = n_sub / (n_sub + prior_strength)
                        var_c = w_shr * eff_var + (1.0 - w_shr) * pooled_var
                    else:
                        mu_c = g_mu
                        var_c = pooled_var
                    cluster_y_mean[c, tau] = mu_c
                    cluster_y_std[c, tau] = max(sigma_floor, math.sqrt(max(0.0, var_c)))
            else:
                assert gmr_intercepts is not None and gmr_betas is not None and gmr_stds is not None
                zx_tau = zx_fit[obs_ix]
                n_obs_tau = float(obs_ix.size)
                mu_x_g = np.mean(zx_tau, axis=0)
                dx_g = zx_tau - mu_x_g[None, :]
                dy_g = y_tau - g_mu
                s_xx_g = (dx_g.T @ dx_g) / n_obs_tau
                s_xy_g = (dx_g.T @ dy_g) / n_obs_tau
                beta_g = np.linalg.solve(n_obs_tau * s_xx_g + ridge_alpha * eye_d, n_obs_tau * s_xy_g)
                inter_g = g_mu - float(beta_g @ mu_x_g)
                resid_g = y_tau - (inter_g + zx_tau @ beta_g)
                g_cond_var = max(sigma_floor * sigma_floor, float(np.mean(resid_g * resid_g)))

                for c in range(k):
                    g = gamma_train[obs_ix, c]
                    g_sum = float(np.sum(g))
                    if g_sum < min_comp_tau:
                        gmr_intercepts[c, tau] = inter_g
                        gmr_betas[c, :, tau] = beta_g
                        gmr_stds[c, tau] = math.sqrt(g_cond_var)
                        continue
                    w_norm = g / g_sum
                    mu_x_c = w_norm @ zx_tau
                    mu_y_c = float(w_norm @ y_tau)
                    dx = zx_tau - mu_x_c[None, :]
                    dy = y_tau - mu_y_c
                    s_xx = (dx * w_norm[:, None]).T @ dx
                    s_xy = (dx * w_norm[:, None]).T @ dy
                    a_mat = g_sum * s_xx + ridge_alpha * eye_d
                    beta_c = np.linalg.solve(a_mat, g_sum * s_xy)
                    inter_c = mu_y_c - float(beta_c @ mu_x_c)
                    resid = y_tau - (inter_c + zx_tau @ beta_c)
                    var_res = float(w_norm @ (resid * resid))
                    w_shr = g_sum / (g_sum + prior_strength)
                    var_c = w_shr * var_res + (1.0 - w_shr) * g_cond_var
                    gmr_intercepts[c, tau] = inter_c
                    gmr_betas[c, :, tau] = beta_c
                    gmr_stds[c, tau] = max(sigma_floor, math.sqrt(max(0.0, var_c)))

        raw_valid_tau_ix = np.flatnonzero(y_tau_valid)
        if raw_valid_tau_ix.size == 0:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason="no_valid_p4a_fit_targets",
                diagnostics={"active_x_cols": list(active_cols), "fit_n": n_fit},
            )

        # Interpolate sparse/post-unload offsets across directly fitted tau positions
        # so sparse event-timestamp samples in eval remain smoothly scorable.
        if raw_valid_tau_ix.size < n_offsets:
            grid_tau = np.arange(n_offsets, dtype=np.float64)
            x_valid = raw_valid_tau_ix.astype(np.float64)
            global_y_mean = np.interp(grid_tau, x_valid, global_y_mean[raw_valid_tau_ix])
            global_y_std = np.maximum(
                sigma_floor,
                np.interp(grid_tau, x_valid, global_y_std[raw_valid_tau_ix]),
            )
            if mode == "hard_group":
                assert cluster_y_mean is not None and cluster_y_std is not None
                for c in range(k):
                    cluster_y_mean[c] = np.interp(grid_tau, x_valid, cluster_y_mean[c, raw_valid_tau_ix])
                    cluster_y_std[c] = np.maximum(
                        sigma_floor,
                        np.interp(grid_tau, x_valid, cluster_y_std[c, raw_valid_tau_ix]),
                    )
            else:
                assert gmr_intercepts is not None and gmr_betas is not None and gmr_stds is not None
                for c in range(k):
                    gmr_intercepts[c] = np.interp(grid_tau, x_valid, gmr_intercepts[c, raw_valid_tau_ix])
                    gmr_stds[c] = np.maximum(
                        sigma_floor,
                        np.interp(grid_tau, x_valid, gmr_stds[c, raw_valid_tau_ix]),
                    )
                    for j_col in range(d):
                        gmr_betas[c, j_col] = np.interp(
                            grid_tau,
                            x_valid,
                            gmr_betas[c, j_col, raw_valid_tau_ix],
                        )
            y_tau_valid[:] = True

        state = FittedGMMState(
            mode=mode,
            input_group=input_group,
            n_components=k,
            active_x_cols=active_cols,
            dropped_x_cols=dropped_cols,
            fit_n=n_fit,
            n_offsets=n_offsets,
            x_mean=x_mean,
            x_std=x_std,
            pi=pi,
            x_means=x_means,
            x_covs=x_covs_spd,
            x_precs=x_precs,
            x_logdets=x_logdets,
            low_density_d2_thresh=low_d2_thresh,
            low_density_logp_thresh=low_logp_thresh,
            y_tau_valid=y_tau_valid,
            global_y_mean=global_y_mean,
            global_y_std=global_y_std,
            comp_support_n=comp_support,
            cluster_y_mean=cluster_y_mean,
            cluster_y_std=cluster_y_std,
            gmr_intercepts=gmr_intercepts,
            gmr_betas=gmr_betas,
            gmr_stds=gmr_stds,
            fit_log_ll=fit_ll,
            em_n_iter=em_iters,
            gmr_summary_cols=tuple(summary_cols),
        )
        diagnostics = {
            "machine": train_bundle.machine,
            "mode": mode,
            "input_group": input_group,
            "n_components": k,
            "active_x_cols": list(active_cols),
            "dropped_x_cols": list(dropped_cols),
            "fit_n": n_fit,
            "component_weights": [round(float(v), 6) for v in pi],
            "component_support_n": [round(float(v), 2) for v in comp_support],
            "valid_tau_count": int(raw_valid_tau_ix.size),
            "fit_log_ll": round(float(fit_ll), 4),
            "em_n_iter": int(em_iters),
            "gmr_summary_cols": list(summary_cols),
        }
        LOGGER.info(
            "Fitted %s on %s: fit_n=%d K=%d dim=%d support=%s",
            config.config_id,
            train_bundle.machine,
            n_fit,
            k,
            d,
            diagnostics["component_support_n"],
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="",
            state=state,
            diagnostics=diagnostics,
        )

    def _build_unscorable_reasons(
        self,
        bundle: JointInputBundle,
        state: FittedGMMState,
        valid_x: np.ndarray,
        p4a_gate: np.ndarray,
        scorable_mask: np.ndarray,
    ) -> list[str]:
        """Build diagnostic reasons for cycles with zero scorable P4A timestamps."""
        n = bundle.n_cycles
        reasons = [""] * n
        has_any = np.any(scorable_mask, axis=1)
        if np.all(has_any):
            return reasons

        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        anchor_reasons = bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
        thermal_set = set(THERMAL_STATE_FEATURE_COLS)
        proc_cols = [c for c in state.active_x_cols if c not in thermal_set]
        therm_cols = [c for c in state.active_x_cols if c in thermal_set]

        proc_ok = (
            np.all(np.isfinite(bundle.cycles[proc_cols].to_numpy(dtype=np.float64)), axis=1)
            if (proc_cols and all(c in bundle.cycles.columns for c in proc_cols))
            else np.ones(n, dtype=bool)
        )
        therm_ok = (
            np.all(np.isfinite(bundle.cycles[therm_cols].to_numpy(dtype=np.float64)), axis=1)
            if (therm_cols and all(c in bundle.cycles.columns for c in therm_cols))
            else np.ones(n, dtype=bool)
        )
        obs_any = np.any(bundle.curves.temp_obs_mask, axis=1)
        gated_obs_any = np.any(bundle.curves.temp_obs_mask & p4a_gate, axis=1)

        for i in np.flatnonzero(~has_any):
            if not anchor_valid[i]:
                ar = str(anchor_reasons[i])
                reasons[i] = f"anchor:{ar}" if ar else "no_valid_anchor"
            elif not valid_x[i]:
                if not proc_ok[i]:
                    reasons[i] = "missing_process_covariate"
                elif not therm_ok[i]:
                    reasons[i] = "missing_thermal_covariate"
                else:
                    reasons[i] = "missing_covariate"
            elif not obs_any[i]:
                reasons[i] = "missing_p4a_temp"
            elif not gated_obs_any[i]:
                reasons[i] = "outside_p4a_gate"
            else:
                reasons[i] = "no_fit_tau_reference"
        return reasons

    def score(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Score eval_bundle causally per timestamp using vectorized upper-tail log-survival."""
        branch_name = self._branch_name(str(fit_result.config.params.get("mode", "gmr")))
        if not fit_result.applicable or not isinstance(fit_result.state, FittedGMMState):
            return build_not_applicable_score_frame(
                eval_bundle,
                fit_result.config,
                fit_result.reason or "not_applicable",
                branch=branch_name,
            )

        state = fit_result.state
        n = eval_bundle.n_cycles
        t_len = eval_bundle.curves.temp_rise.shape[1]
        score_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        scorable_mask = np.zeros((n, t_len), dtype=bool)
        if n == 0:
            return build_per_time_score_frame(
                eval_bundle,
                fit_result.config.config_id,
                branch_name,
                score_mat,
                scorable_mask,
                timing_label="causal_online_p4a",
                is_applicable=True,
            )

        w_full, valid_x, _, _, low_dens = self._compute_x_weights(eval_bundle, state)
        taus = eval_bundle.curves.p4a_offsets_s
        early_end = int(self.cfg["scoring"]["early_end_tau"])
        p4a_gate = np.where(
            taus[None, :] <= early_end,
            eval_bundle.curves.before_unload_mask,
            eval_bundle.curves.late_gate_ok_mask,
        )
        y_mat = eval_bundle.curves.temp_rise
        scorable_mask = (
            valid_x[:, None]
            & eval_bundle.curves.temp_obs_mask
            & p4a_gate
            & state.y_tau_valid[None, :]
            & np.isfinite(y_mat)
        )

        support_arr = np.full(n, np.nan, dtype=np.float64)
        if np.any(valid_x):
            k_star = np.argmax(w_full[valid_x], axis=1)
            if state.mode == "hard_group":
                support_arr[valid_x] = np.where(
                    low_dens[valid_x],
                    float(state.fit_n),
                    state.comp_support_n[k_star],
                )
            else:
                mix_sup = w_full[valid_x] @ state.comp_support_n
                support_arr[valid_x] = np.where(low_dens[valid_x], float(state.fit_n), mix_sup)

        # Evaluate normal-regime scores vectorized on scorable cells.
        norm_rows_mask = valid_x & (~low_dens)
        norm_cell_mask = scorable_mask & norm_rows_mask[:, None]
        if np.any(norm_cell_mask):
            if state.mode == "hard_group":
                assert state.cluster_y_mean is not None and state.cluster_y_std is not None
                full_k_star = np.zeros(n, dtype=np.int64)
                full_k_star[valid_x] = np.argmax(w_full[valid_x], axis=1)
                r_ix, c_ix = np.nonzero(norm_cell_mask)
                k_cell = full_k_star[r_ix]
                mu_cell = state.cluster_y_mean[k_cell, c_ix]
                std_cell = state.cluster_y_std[k_cell, c_ix]
                z_cell = (y_mat[r_ix, c_ix] - mu_cell) / std_cell
                score_mat[r_ix, c_ix] = -_log_norm_sf(z_cell) / _LOG_10
            else:
                assert (
                    state.gmr_intercepts is not None
                    and state.gmr_betas is not None
                    and state.gmr_stds is not None
                )
                norm_ix = np.flatnonzero(norm_rows_mask)
                x_norm = eval_bundle.cycles.iloc[norm_ix][list(state.active_x_cols)].to_numpy(dtype=np.float64)
                zx_norm = (x_norm - state.x_mean[None, :]) / state.x_std[None, :]
                mu_ntk = (
                    state.gmr_intercepts.T[None, :, :]
                    + np.einsum("nd,kdt->ntk", zx_norm, state.gmr_betas)
                )
                sub_sc = scorable_mask[norm_ix]
                sr_ix, sc_ix = np.nonzero(sub_sc)
                glob_r_ix = norm_ix[sr_ix]

                y_cells = y_mat[glob_r_ix, sc_ix][:, None]
                mu_cells = mu_ntk[sr_ix, sc_ix, :]
                std_cells = state.gmr_stds.T[sc_ix, :]
                z_cells = (y_cells - mu_cells) / std_cells
                log_sf_k = _log_norm_sf(z_cells)

                w_cells = np.maximum(w_full[glob_r_ix], 1e-300)
                log_terms = np.log(w_cells) + log_sf_k
                m_max = np.max(log_terms, axis=1, keepdims=True)
                log_mix_sf = m_max[:, 0] + np.log(np.sum(np.exp(log_terms - m_max), axis=1))
                log_mix_sf = np.minimum(0.0, log_mix_sf)
                score_mat[glob_r_ix, sc_ix] = -log_mix_sf / _LOG_10

        # Low-density fallback rows revert to fit-fold global marginal normal trajectory.
        fb_cell_mask = scorable_mask & (valid_x & low_dens)[:, None]
        if np.any(fb_cell_mask):
            fr_ix, fc_ix = np.nonzero(fb_cell_mask)
            z_fb = (y_mat[fr_ix, fc_ix] - state.global_y_mean[fc_ix]) / state.global_y_std[fc_ix]
            score_mat[fr_ix, fc_ix] = -_log_norm_sf(z_fb) / _LOG_10

        reasons = self._build_unscorable_reasons(eval_bundle, state, valid_x, p4a_gate, scorable_mask)
        return build_per_time_score_frame(
            eval_bundle,
            fit_result.config.config_id,
            branch_name,
            score_mat,
            scorable_mask,
            unscorable_reasons=reasons,
            timing_label="causal_online_p4a",
            fallback_used=low_dens,
            support_n=support_arr,
            is_applicable=True,
        )


def make_model(config_path: Path | None = None) -> JointGMMModel:
    """Zero-arg factory returning a Route C JointRouteModel instance."""
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    if path.exists():
        cfg = load_joint_config(path)
    else:
        LOGGER.warning("Config path %s not found; using built-in default Route C config", path)
        cfg = _default_gmm_config()
    return JointGMMModel(cfg)


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "FittedGMMState",
    "JointGMMModel",
    "make_model",
]
