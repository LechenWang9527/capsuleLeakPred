"""Route D (FPCA) causal prefix functional principal component model for Phase 4.

Implements Yao-Muller-Wang (2005) masked-covariance PACE-FPCA strictly on fit-fold
normal cycles and scores evaluation cycles causally at each P4A decision timestamp
using only the elapsed-time-aligned prefix up to ``t0 + tau`` (pre-exhaust P3B
hold ``[-60, -1]`` concatenated with observed P4A ``[0, tau]``).

Anti-circular-import rule: imports shared contracts and score builders strictly from
``capsule_leak_pred.features.joint_inputs`` and never imports ``evaluation``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.features.joint_inputs import (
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

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "joint_fpca.yaml"


@dataclass(frozen=True)
class FittedFPCAState:
    """Frozen Route D FPCA basis, noise variances, and fit-fold normalization scales."""

    input_group: str
    n_components: int
    score_mode: str
    use_pre_exhaust_prefix: bool
    pre_len: int
    p4a_len: int
    mu_T: np.ndarray  # (L,)
    scale_T: float
    mu_P: np.ndarray | None  # (L,) or None
    scale_P: float
    phi: np.ndarray  # (M, K)
    lambdas: np.ndarray  # (K,)
    noise_var: np.ndarray  # (M,)
    supported_p4a_t: np.ndarray  # (p4a_len,) bool
    supported_p4a_p: np.ndarray | None  # (p4a_len,) bool or None
    spe_t_tau_scale: np.ndarray  # (p4a_len,)
    spe_p_tau_scale: np.ndarray  # (p4a_len,)
    spe_comb_tau_scale: np.ndarray  # (p4a_len,)
    t2_tau_scale: np.ndarray  # (p4a_len,)
    score_tau_center: np.ndarray  # (p4a_len,)
    score_tau_scale: np.ndarray  # (p4a_len,)
    z_cool_gate: float
    fit_valid_n: int
    fit_scorable_n: int


def _gaussian_kernel_matrix(offsets: np.ndarray, bandwidth: float) -> np.ndarray:
    """Build 1D Gaussian kernel weight matrix along time offsets."""
    bw = max(float(bandwidth), 1e-6)
    diff = offsets[:, None].astype(np.float64) - offsets[None, :].astype(np.float64)
    return np.exp(-0.5 * (diff / bw) ** 2)


def _smooth_mean_1d(
    vals: np.ndarray,
    mask: np.ndarray,
    offsets: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    """Estimate 1D Nadaraya-Watson smoothed mean curve from masked observations."""
    t_len = vals.shape[1]
    if t_len == 0:
        return np.empty(0, dtype=np.float64)
    cnt = np.sum(mask, axis=0).astype(np.float64)
    if float(np.sum(cnt)) <= 0.0:
        return np.zeros(t_len, dtype=np.float64)
    col_sum = np.sum(np.where(mask, vals, 0.0), axis=0)
    kern = _gaussian_kernel_matrix(offsets, bandwidth)
    num = kern @ col_sum
    den = kern @ cnt
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    if np.all(ok):
        return out
    if not np.any(ok):
        return np.zeros(t_len, dtype=np.float64)
    return np.interp(offsets.astype(np.float64), offsets[ok].astype(np.float64), out[ok])


def _build_segment_block_kernel(
    pre_offsets: np.ndarray,
    p4a_offsets: np.ndarray,
    bw_pre: float,
    bw_p4a: float,
) -> np.ndarray:
    """Build block-diagonal 1D kernel so smoothing never blurs across the t0 boundary."""
    n_pre = len(pre_offsets)
    n_p4a = len(p4a_offsets)
    total = n_pre + n_p4a
    kern = np.zeros((total, total), dtype=np.float64)
    if n_pre > 0:
        kern[:n_pre, :n_pre] = _gaussian_kernel_matrix(pre_offsets, bw_pre)
    if n_p4a > 0:
        kern[n_pre:, n_pre:] = _gaussian_kernel_matrix(p4a_offsets, bw_p4a)
    return kern


def _compute_supported_p4a_mask(
    obs_p4a: np.ndarray,
    p4a_offsets: np.ndarray,
    bw_p4a: float,
    min_count: int,
    min_frac: float,
) -> np.ndarray:
    """Identify P4A grid offsets supported by fit observations without extrapolating past unload."""
    n_valid, p4a_len = obs_p4a.shape
    if n_valid == 0 or p4a_len == 0:
        return np.zeros(p4a_len, dtype=bool)
    eff_min = float(max(int(min_count), int(math.ceil(float(min_frac) * float(n_valid)))))
    cnt = np.sum(obs_p4a, axis=0).astype(np.float64)
    raw_ok = np.flatnonzero(cnt >= eff_min)
    if raw_ok.size == 0:
        return np.zeros(p4a_len, dtype=bool)
    max_raw_tau = int(p4a_offsets[int(raw_ok[-1])])
    kern = _gaussian_kernel_matrix(p4a_offsets, bw_p4a)
    kern_cnt = kern @ cnt
    return (p4a_offsets <= max_raw_tau) & (kern_cnt >= eff_min)


def _smooth_tau_quantile_scale(
    mat: np.ndarray,
    scorable: np.ndarray,
    p4a_offsets: np.ndarray,
    bandwidth: float,
    upper_q: float,
    scale_floor: float,
) -> np.ndarray:
    """Compute fit-fold smoothed positive upper-quantile scale across P4A offsets."""
    p4a_len = mat.shape[1]
    fin = scorable & np.isfinite(mat)
    if not np.any(fin):
        return np.full(p4a_len, float(scale_floor), dtype=np.float64)
    global_q = max(float(np.quantile(mat[fin], upper_q)), float(scale_floor))

    raw_q = np.zeros(p4a_len, dtype=np.float64)
    weights = np.zeros(p4a_len, dtype=np.float64)
    for j in range(p4a_len):
        vals = mat[fin[:, j], j]
        if vals.size >= 3:
            raw_q[j] = float(np.quantile(vals, upper_q))
            weights[j] = float(vals.size)
        elif vals.size >= 1:
            raw_q[j] = float(np.max(vals))
            weights[j] = float(vals.size)

    kern = _gaussian_kernel_matrix(p4a_offsets, bandwidth)
    num = kern @ (raw_q * weights)
    den = kern @ weights
    out = np.where(den > 1e-9, num / np.maximum(den, 1e-9), global_q)
    return np.maximum(out, float(scale_floor))


def _smooth_tau_center_and_scale(
    mat: np.ndarray,
    scorable: np.ndarray,
    p4a_offsets: np.ndarray,
    bandwidth: float,
    upper_q: float,
    scale_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fit-fold smoothed median center and upper-tail scale across P4A offsets."""
    p4a_len = mat.shape[1]
    fin = scorable & np.isfinite(mat)
    if not np.any(fin):
        return (
            np.zeros(p4a_len, dtype=np.float64),
            np.full(p4a_len, float(scale_floor), dtype=np.float64),
        )
    all_fin = mat[fin]
    global_med = float(np.median(all_fin))
    global_scale = max(float(np.quantile(all_fin, upper_q)) - global_med, float(scale_floor))

    raw_med = np.zeros(p4a_len, dtype=np.float64)
    raw_scale = np.zeros(p4a_len, dtype=np.float64)
    weights = np.zeros(p4a_len, dtype=np.float64)
    for j in range(p4a_len):
        vals = mat[fin[:, j], j]
        if vals.size >= 4:
            med_j = float(np.median(vals))
            q_j = float(np.quantile(vals, upper_q))
            raw_med[j] = med_j
            raw_scale[j] = max(q_j - med_j, float(scale_floor))
            weights[j] = float(vals.size)
        elif vals.size >= 1:
            med_j = float(np.median(vals))
            raw_med[j] = med_j
            raw_scale[j] = global_scale
            weights[j] = float(vals.size)

    kern = _gaussian_kernel_matrix(p4a_offsets, bandwidth)
    den = kern @ weights
    med_out = np.where(den > 1e-9, (kern @ (raw_med * weights)) / np.maximum(den, 1e-9), global_med)
    scale_out = np.where(den > 1e-9, (kern @ (raw_scale * weights)) / np.maximum(den, 1e-9), global_scale)
    return med_out, np.maximum(scale_out, float(scale_floor))


def _active_p4a_mask(curves: JointPrefixCurves, early_cutoff_s: int) -> np.ndarray:
    """Strictly causal active P4A mask combining before-unload and late-window gating."""
    taus = curves.p4a_offsets_s[None, :]
    return curves.before_unload_mask & ((taus <= int(early_cutoff_s)) | curves.late_gate_ok_mask)


def _masked_channel_spe(
    z_p4a: np.ndarray,
    m_p4a: np.ndarray,
    xi_tau: np.ndarray,
    phi_sl: np.ndarray,
    inv_var_sl: np.ndarray,
    r_lo: int,
    all_blend: float,
    recent_blend: float,
    *,
    upward_only: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal prefix and recent-window standardized residual RMS for one channel."""
    sl = slice(0, phi_sl.shape[0])
    m_sub = m_p4a[:, sl]
    zhat = xi_tau @ phi_sl.T
    if upward_only:
        resid = np.maximum(0.0, z_p4a[:, sl] - np.maximum(0.0, zhat))
    else:
        resid = np.abs(z_p4a[:, sl] - zhat)
    sq = np.where(m_sub, (resid * resid) * inv_var_sl[None, :], 0.0)
    cnt_all = np.sum(m_sub, axis=1)
    has_obs = cnt_all > 0
    mean_all = np.where(has_obs, np.sum(sq, axis=1) / np.maximum(cnt_all, 1), np.nan)
    cnt_rec = np.sum(m_sub[:, r_lo:], axis=1)
    mean_rec = np.where(
        cnt_rec > 0,
        np.sum(sq[:, r_lo:], axis=1) / np.maximum(cnt_rec, 1),
        mean_all,
    )
    vals = np.full(z_p4a.shape[0], np.nan, dtype=np.float64)
    vals[has_obs] = np.sqrt(
        np.maximum(0.0, all_blend * mean_all[has_obs] + recent_blend * mean_rec[has_obs])
    )
    return vals, has_obs


class JointFPCAModel:
    """Route D (FPCA) model implementing the JointRouteModel protocol."""

    route: str = "D"

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        if cfg is None:
            self.cfg: dict[str, Any] = load_joint_config(DEFAULT_CONFIG_PATH)
        elif isinstance(cfg, (Path, str)):
            self.cfg = load_joint_config(Path(cfg))
        elif isinstance(cfg, Mapping):
            self.cfg = {k: v for k, v in cfg.items()}
        else:
            raise TypeError(f"Unsupported cfg type: {type(cfg).__name__}")
        self.branch_name: str = str(self.cfg.get("branch_name", "fpca_p4a"))

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return the 12 pre-registered Route D (FPCA) configurations (2 x 3 x 2)."""
        space = self.cfg["search_space"]
        input_groups = [str(g) for g in space["input_groups"]]
        n_pcs_list = [int(k) for k in space["n_components_grid"]]
        score_modes = [str(m) for m in space["score_modes"]]
        default_id = str(space["default_config_id"])

        configs: list[RouteConfigSpec] = []
        for grp in input_groups:
            if grp not in ("temp", "temp_pressure"):
                raise ValueError(f"Unsupported Route D input_group: {grp!r}")
            grp_short = "temp" if grp == "temp" else "tp"
            n_ch = 1 if grp == "temp" else 2
            for n_pc in n_pcs_list:
                if n_pc < 1 or n_pc > 3:
                    raise ValueError(f"Route D n_components must be in {{1, 2, 3}}, got {n_pc}")
                for mode in score_modes:
                    if mode not in ("upward_residual", "resid_score_joint"):
                        raise ValueError(f"Unsupported Route D score_mode: {mode!r}")
                    mode_short = "upward" if mode == "upward_residual" else "joint"
                    cfg_id = f"D_{grp_short}_pc{n_pc}_{mode_short}"
                    is_default = cfg_id == default_id
                    configs.append(
                        RouteConfigSpec(
                            route=self.route,
                            config_id=cfg_id,
                            input_group=grp,
                            is_default_start=is_default,
                            complexity_dim=int(n_ch * n_pc),
                            requires_valve_p4a=False,
                            requires_valve_p3b=False,
                            uses_early_branch=False,
                            uses_late_branch=True,
                            params={
                                "input_group": grp,
                                "n_components": n_pc,
                                "score_mode": mode,
                            },
                            description=(
                                f"PACE-FPCA on {grp} prefix ({n_pc} PCs, {mode})"
                            ),
                        )
                    )

        if len(configs) > 12:
            raise ValueError(f"Route D exceeded 12 config limit: {len(configs)}")
        default_count = sum(1 for c in configs if c.is_default_start)
        if default_count != 1:
            raise ValueError(
                f"Expected exactly 1 default_start config matching {default_id!r}, got {default_count}"
            )
        return configs

    def _resolve_config_params(self, config: RouteConfigSpec) -> tuple[str, int, str]:
        if config.route != self.route:
            raise ValueError(f"Expected route {self.route!r}, got {config.route!r}")
        grp = str(config.params.get("input_group", config.input_group))
        n_pc = int(config.params.get("n_components", 1))
        mode = str(config.params.get("score_mode", "upward_residual"))
        if grp not in ("temp", "temp_pressure"):
            raise ValueError(f"Unsupported input_group: {grp!r}")
        if n_pc < 1 or n_pc > 3:
            raise ValueError(f"n_components must be in {{1, 2, 3}}, got {n_pc}")
        if mode not in ("upward_residual", "resid_score_joint"):
            raise ValueError(f"Unsupported score_mode: {mode!r}")
        return grp, n_pc, mode

    def _extract_stacked_inputs(
        self,
        bundle: JointInputBundle,
        input_group: str,
        use_pre: bool,
        early_cutoff_s: int,
        supported_p4a_t: np.ndarray | None = None,
        supported_p4a_p: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Assemble causal elapsed-time-aligned prefix arrays and masks."""
        curves = bundle.curves
        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool) & np.isfinite(
            bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
        )
        p4a_active = _active_p4a_mask(curves, early_cutoff_s) & anchor_valid[:, None]
        p4a_len = curves.temp_rise.shape[1]

        t_p4a_mask = curves.temp_obs_mask & np.isfinite(curves.temp_rise) & p4a_active
        if supported_p4a_t is not None:
            t_p4a_mask = t_p4a_mask & supported_p4a_t[None, :]

        if use_pre:
            pre_len = curves.pre_temp_rise.shape[1]
            t_pre_mask = (
                curves.pre_temp_obs_mask
                & np.isfinite(curves.pre_temp_rise)
                & anchor_valid[:, None]
            )
            y_t = np.concatenate([curves.pre_temp_rise, curves.temp_rise], axis=1)
            m_t = np.concatenate([t_pre_mask, t_p4a_mask], axis=1)
            pre_offsets = curves.pre_offsets_s.astype(np.float64)
        else:
            pre_len = 0
            y_t = curves.temp_rise.copy()
            m_t = t_p4a_mask
            pre_offsets = np.empty(0, dtype=np.float64)

        out: dict[str, Any] = {
            "anchor_valid": anchor_valid,
            "p4a_active": p4a_active,
            "pre_len": pre_len,
            "p4a_len": p4a_len,
            "pre_offsets": pre_offsets,
            "p4a_offsets": curves.p4a_offsets_s.astype(np.float64),
            "y_t": y_t,
            "m_t": m_t,
            "m_t_p4a": t_p4a_mask,
            "y_p": None,
            "m_p": None,
            "m_p_p4a": None,
        }

        if input_group == "temp_pressure":
            p_p4a_mask = curves.pressure_obs_mask & np.isfinite(curves.pressure_norm) & p4a_active
            if supported_p4a_p is not None:
                p_p4a_mask = p_p4a_mask & supported_p4a_p[None, :]
            if use_pre:
                p_pre_mask = (
                    curves.pre_pressure_obs_mask
                    & np.isfinite(curves.pre_pressure_norm)
                    & anchor_valid[:, None]
                )
                y_p = np.concatenate([curves.pre_pressure_norm, curves.pressure_norm], axis=1)
                m_p = np.concatenate([p_pre_mask, p_p4a_mask], axis=1)
            else:
                y_p = curves.pressure_norm.copy()
                m_p = p_p4a_mask
            out["y_p"] = y_p
            out["m_p"] = m_p
            out["m_p_p4a"] = p_p4a_mask

        return out

    def _solve_woodbury_xi(
        self,
        state: FittedFPCAState,
        n: int,
        w_t: np.ndarray,
        z_t: np.ndarray,
        phi_t: np.ndarray,
        outer_t: np.ndarray,
        w_p: np.ndarray | None,
        z_p: np.ndarray | None,
        phi_p: np.ndarray | None,
        outer_p: np.ndarray | None,
    ) -> np.ndarray:
        """Solve batched KxK PACE posterior PC scores causally across P4A offsets."""
        pre_len = state.pre_len
        k_dim = state.n_components
        prior_prec = np.diag(1.0 / state.lambdas)
        if pre_len > 0:
            a_pre = prior_prec[None, :, :] + np.einsum("nj,jkl->nkl", w_t[:, :pre_len], outer_t[:pre_len])
            b_pre = np.einsum("nj,jk->nk", w_t[:, :pre_len] * z_t[:, :pre_len], phi_t[:pre_len])
        else:
            a_pre = np.broadcast_to(prior_prec[None, :, :], (n, k_dim, k_dim)).copy()
            b_pre = np.zeros((n, k_dim), dtype=np.float64)

        a_p4a_step = w_t[:, pre_len:, None, None] * outer_t[None, pre_len:, :, :]
        b_p4a_step = (w_t[:, pre_len:] * z_t[:, pre_len:])[:, :, None] * phi_t[None, pre_len:, :]

        if (
            state.input_group == "temp_pressure"
            and w_p is not None
            and z_p is not None
            and phi_p is not None
            and outer_p is not None
        ):
            if pre_len > 0:
                a_pre = a_pre + np.einsum("nj,jkl->nkl", w_p[:, :pre_len], outer_p[:pre_len])
                b_pre = b_pre + np.einsum("nj,jk->nk", w_p[:, :pre_len] * z_p[:, :pre_len], phi_p[:pre_len])
            a_p4a_step = a_p4a_step + w_p[:, pre_len:, None, None] * outer_p[None, pre_len:, :, :]
            b_p4a_step = b_p4a_step + (w_p[:, pre_len:] * z_p[:, pre_len:])[:, :, None] * phi_p[None, pre_len:, :]

        a_all = a_pre[:, None, :, :] + np.cumsum(a_p4a_step, axis=1)
        b_all = b_pre[:, None, :] + np.cumsum(b_p4a_step, axis=1)
        # Solve batched KxK systems (K <= 3) in a NumPy 1.x/2.x compatible shape.
        return np.linalg.solve(a_all, b_all[..., None])[..., 0]

    def _compute_prefix_components(
        self,
        bundle: JointInputBundle,
        state: FittedFPCAState,
        early_cutoff_s: int,
    ) -> dict[str, np.ndarray | None]:
        """Vectorized causal Woodbury PACE projection and P4A reconstruction residuals."""
        scfg = self.cfg["scoring"]
        min_t_obs = int(scfg["min_p4a_temp_obs_for_score"])
        min_p_obs = int(scfg["min_p4a_press_obs_for_score"])
        recent_w = max(1, int(scfg["recent_residual_window_s"]))
        recent_blend = float(scfg["recent_residual_blend"])
        all_blend = 1.0 - recent_blend

        inputs = self._extract_stacked_inputs(
            bundle,
            state.input_group,
            state.use_pre_exhaust_prefix,
            early_cutoff_s,
            supported_p4a_t=state.supported_p4a_t,
            supported_p4a_p=state.supported_p4a_p,
        )
        n = bundle.n_cycles
        pre_len = state.pre_len
        p4a_len = state.p4a_len
        grid_len = pre_len + p4a_len

        m_t = inputs["m_t"]
        m_t_p4a = inputs["m_t_p4a"]
        anchor_valid = inputs["anchor_valid"]
        p4a_active = inputs["p4a_active"]

        cum_t = np.cumsum(m_t_p4a.astype(np.int64), axis=1)
        scorable = (
            anchor_valid[:, None]
            & p4a_active
            & state.supported_p4a_t[None, :]
            & (cum_t >= min_t_obs)
        )

        if state.input_group == "temp":
            scorable &= m_t_p4a
        else:
            m_p_p4a = inputs["m_p_p4a"]
            cum_p = np.cumsum(m_p_p4a.astype(np.int64), axis=1)
            scorable &= (
                (state.supported_p4a_p[None, :] if state.supported_p4a_p is not None else True)
                & (cum_p >= min_p_obs)
                & (m_t_p4a | m_p_p4a)
            )

        if n == 0:
            empty = np.empty((0, p4a_len), dtype=np.float64)
            return {
                "scorable": np.zeros((0, p4a_len), dtype=bool),
                "spe_T": empty,
                "spe_P": empty.copy() if state.input_group == "temp_pressure" else None,
                "t_dist": empty.copy(),
                "m_t_p4a": m_t_p4a,
                "m_p_p4a": inputs["m_p_p4a"],
                "anchor_valid": anchor_valid,
                "p4a_active": p4a_active,
            }

        z_t = np.where(m_t, (inputs["y_t"] - state.mu_T[None, :]) / state.scale_T, 0.0)
        phi_t = state.phi[:grid_len, :]
        inv_var_t = 1.0 / state.noise_var[:grid_len]
        # Exclude anomalous downward temperature drops from reconstruction PC fitting
        # so cooling excursions neither trigger false upward residuals nor poison later prefixes.
        m_t_up = m_t & (z_t >= -state.z_cool_gate)
        w_t_up = np.where(m_t_up, inv_var_t[None, :], 0.0)
        outer_t = phi_t[:, :, None] * phi_t[:, None, :]

        if state.input_group == "temp_pressure":
            m_p = inputs["m_p"]
            z_p = np.where(m_p, (inputs["y_p"] - state.mu_P[None, :]) / state.scale_P, 0.0)
            phi_p = state.phi[grid_len:, :]
            inv_var_p = 1.0 / state.noise_var[grid_len:]
            w_p = np.where(m_p, inv_var_p[None, :], 0.0)
            outer_p = phi_p[:, :, None] * phi_p[:, None, :]
        else:
            m_p_p4a = None
            z_p = None
            phi_p = None
            inv_var_p = None
            w_p = None
            outer_p = None

        xi_up = self._solve_woodbury_xi(
            state, n, w_t_up, z_t, phi_t, outer_t, w_p, z_p, phi_p, outer_p
        )
        if state.score_mode == "resid_score_joint":
            w_t_full = np.where(m_t, inv_var_t[None, :], 0.0)
            xi_raw = self._solve_woodbury_xi(
                state, n, w_t_full, z_t, phi_t, outer_t, w_p, z_p, phi_p, outer_p
            )
            t2 = np.sum((xi_raw * xi_raw) / state.lambdas[None, None, :], axis=2)
            t_dist = np.sqrt(np.maximum(0.0, t2))
        else:
            t_dist = np.zeros((n, p4a_len), dtype=np.float64)

        phi_t_p4a = phi_t[pre_len:, :]
        inv_var_t_p4a = inv_var_t[pre_len:]
        z_t_p4a = z_t[:, pre_len:]
        spe_t = np.full((n, p4a_len), np.nan, dtype=np.float64)

        if state.input_group == "temp_pressure":
            phi_p_p4a = phi_p[pre_len:, :]
            inv_var_p_p4a = inv_var_p[pre_len:]
            z_p_p4a = z_p[:, pre_len:]
            spe_p = np.full((n, p4a_len), np.nan, dtype=np.float64)
        else:
            phi_p_p4a = None
            inv_var_p_p4a = None
            z_p_p4a = None
            spe_p = None

        for tau in range(p4a_len):
            sl = slice(0, tau + 1)
            r_lo = max(0, tau - recent_w + 1)
            vals_t, has_t = _masked_channel_spe(
                z_t_p4a,
                m_t_p4a,
                xi_up[:, tau, :],
                phi_t_p4a[sl, :],
                inv_var_t_p4a[sl],
                r_lo,
                all_blend,
                recent_blend,
                upward_only=True,
            )
            spe_t[has_t, tau] = vals_t[has_t]

            if state.input_group == "temp_pressure":
                vals_p, has_p = _masked_channel_spe(
                    z_p_p4a,
                    m_p_p4a,
                    xi_up[:, tau, :],
                    phi_p_p4a[sl, :],
                    inv_var_p_p4a[sl],
                    r_lo,
                    all_blend,
                    recent_blend,
                    upward_only=False,
                )
                spe_p[has_p, tau] = vals_p[has_p]

        return {
            "scorable": scorable,
            "spe_T": spe_t,
            "spe_P": spe_p,
            "t_dist": t_dist,
            "m_t_p4a": m_t_p4a,
            "m_p_p4a": m_p_p4a,
            "anchor_valid": anchor_valid,
            "p4a_active": p4a_active,
        }

    def _combine_raw_score(
        self,
        comp: dict[str, np.ndarray | None],
        state: FittedFPCAState,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Combine residual and score components using frozen fit-fold scales."""
        scfg = self.cfg["scoring"]
        w_t = float(scfg["tp_temp_weight"])
        w_p = float(scfg["tp_press_weight"])
        w_spe = float(scfg["joint_spe_weight"])
        w_t2 = float(scfg["joint_t2_weight"])

        spe_t = comp["spe_T"]
        t_dist = comp["t_dist"]
        scorable = comp["scorable"]

        if state.input_group == "temp":
            spe_comb = spe_t
        else:
            spe_p = comp["spe_P"]
            spe_comb = w_t * (spe_t / state.spe_t_tau_scale[None, :]) + w_p * (
                spe_p / state.spe_p_tau_scale[None, :]
            )

        if state.score_mode == "upward_residual":
            unscaled = spe_comb
        else:
            unscaled = w_spe * (spe_comb / state.spe_comb_tau_scale[None, :]) + w_t2 * (
                t_dist / state.t2_tau_scale[None, :]
            )

        eff_scorable = scorable & np.isfinite(unscaled)
        raw = np.full(unscaled.shape, np.nan, dtype=np.float64)
        standardized = (unscaled - state.score_tau_center[None, :]) / state.score_tau_scale[None, :]
        raw[eff_scorable] = standardized[eff_scorable]
        return raw, eff_scorable

    def fit(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit masked-covariance PACE-FPCA basis and per-tau scales strictly on train_bundle."""
        _ = int(seed)
        grp, n_pc, mode = self._resolve_config_params(config)

        gcfg = self.cfg["grid"]
        fcfg = self.cfg["fpca"]
        acfg = self.cfg["applicability"]
        scfg = self.cfg["scoring"]

        use_pre = bool(gcfg["use_pre_exhaust_prefix"])
        early_cutoff_s = int(gcfg["early_cutoff_s"])
        min_fit_cycles = int(acfg["min_fit_cycles"])
        min_fit_obs = int(acfg["min_fit_p4a_obs_per_cycle"])
        min_grid_cnt = int(acfg["min_grid_obs_count"])
        min_grid_frac = float(acfg["min_grid_obs_frac"])
        min_temp_rate = float(acfg["min_fit_temp_obs_rate"])
        min_press_rate = float(acfg["min_fit_press_obs_rate"])

        avail = train_bundle.channel_availability
        if train_bundle.n_cycles < min_fit_cycles:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"insufficient_fit_cycles_{train_bundle.n_cycles}_lt_{min_fit_cycles}",
            )
        if avail.p4a_temp_obs_rate_30 < min_temp_rate:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"insufficient_fit_temp_obs_rate_{avail.p4a_temp_obs_rate_30:.3f}",
            )

        raw_in = self._extract_stacked_inputs(train_bundle, grp, use_pre, early_cutoff_s)
        anchor_valid = raw_in["anchor_valid"]
        m_t_p4a_all = raw_in["m_t_p4a"]
        obs_t_cnt = np.sum(m_t_p4a_all, axis=1)
        valid_mask = anchor_valid & (obs_t_cnt >= min_fit_obs)

        if grp == "temp_pressure":
            m_p_p4a_all = raw_in["m_p_p4a"]
            obs_p_cnt = np.sum(m_p_p4a_all, axis=1)
            n_anch = int(np.sum(anchor_valid))
            press_rate = float(np.mean(obs_p_cnt[anchor_valid] >= 1)) if n_anch > 0 else 0.0
            if press_rate < min_press_rate:
                return RouteFitResult(
                    route=self.route,
                    config=config,
                    applicable=False,
                    status="not_applicable",
                    reason=f"insufficient_fit_press_obs_rate_{press_rate:.3f}",
                )
            valid_mask &= obs_p_cnt >= min_fit_obs

        n_valid = int(np.sum(valid_mask))
        if n_valid < min_fit_cycles:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"insufficient_valid_fit_cycles_{n_valid}_lt_{min_fit_cycles}",
            )

        fit_sub = train_bundle.subset(valid_mask, split_role="fit_valid")
        fit_in = self._extract_stacked_inputs(fit_sub, grp, use_pre, early_cutoff_s)
        pre_len = int(fit_in["pre_len"])
        p4a_len = int(fit_in["p4a_len"])
        grid_len = pre_len + p4a_len
        pre_offsets = fit_in["pre_offsets"]
        p4a_offsets = fit_in["p4a_offsets"]

        bw_mean_pre = float(fcfg["mean_bandwidth_pre_s"])
        bw_mean_p4a = float(fcfg["mean_bandwidth_p4a_s"])
        bw_cov_pre = float(fcfg["cov_bandwidth_pre_s"])
        bw_cov_p4a = float(fcfg["cov_bandwidth_p4a_s"])
        t_scale_floor = float(fcfg["temp_scale_floor_c"])
        p_scale_floor = float(fcfg["pressure_scale_floor"])
        noise_floor = float(fcfg["noise_var_floor"])
        min_eig_abs = float(fcfg["min_eig_abs"])
        min_eig_rel = float(fcfg["min_eig_rel"])

        supported_p4a_t = _compute_supported_p4a_mask(
            fit_in["m_t_p4a"],
            p4a_offsets,
            bw_mean_p4a,
            min_grid_cnt,
            min_grid_frac,
        )
        if int(np.sum(supported_p4a_t)) < min_fit_obs:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason="insufficient_supported_p4a_temp_grid",
            )

        y_t = fit_in["y_t"]
        m_t = fit_in["m_t"].copy()
        m_t[:, pre_len:] &= supported_p4a_t[None, :]
        mu_t_pre = (
            _smooth_mean_1d(y_t[:, :pre_len], m_t[:, :pre_len], pre_offsets, bw_mean_pre)
            if pre_len > 0
            else np.empty(0, dtype=np.float64)
        )
        mu_t_p4a = _smooth_mean_1d(y_t[:, pre_len:], m_t[:, pre_len:], p4a_offsets, bw_mean_p4a)
        mu_t = np.concatenate([mu_t_pre, mu_t_p4a])

        res_t_p4a = (y_t[:, pre_len:] - mu_t_p4a[None, :])[m_t[:, pre_len:]]
        raw_std_t = float(np.std(res_t_p4a, ddof=1)) if res_t_p4a.size >= 2 else 0.0
        scale_t = max(raw_std_t, t_scale_floor)
        z_t = np.where(m_t, (y_t - mu_t[None, :]) / scale_t, 0.0)

        cool_min_z = float(scfg.get("cool_gate_min_z", 1.5))
        cool_max_z = float(scfg.get("cool_gate_max_z", 2.5))
        cool_q = float(scfg.get("cool_gate_quantile", 0.01))
        cool_margin_z = float(scfg.get("cool_gate_margin_z", 0.25))
        if res_t_p4a.size >= 10:
            q_low_z = float(np.quantile(res_t_p4a / scale_t, cool_q))
            z_cool_gate = min(cool_max_z, max(cool_min_z, -q_low_z + cool_margin_z))
        else:
            z_cool_gate = cool_min_z

        if grp == "temp_pressure":
            supported_p4a_p = _compute_supported_p4a_mask(
                fit_in["m_p_p4a"],
                p4a_offsets,
                bw_mean_p4a,
                min_grid_cnt,
                min_grid_frac,
            )
            if int(np.sum(supported_p4a_p)) < min_fit_obs:
                return RouteFitResult(
                    route=self.route,
                    config=config,
                    applicable=False,
                    status="degenerate",
                    reason="insufficient_supported_p4a_press_grid",
                )
            y_p = fit_in["y_p"]
            m_p = fit_in["m_p"].copy()
            m_p[:, pre_len:] &= supported_p4a_p[None, :]
            mu_p_pre = (
                _smooth_mean_1d(y_p[:, :pre_len], m_p[:, :pre_len], pre_offsets, bw_mean_pre)
                if pre_len > 0
                else np.empty(0, dtype=np.float64)
            )
            mu_p_p4a = _smooth_mean_1d(y_p[:, pre_len:], m_p[:, pre_len:], p4a_offsets, bw_mean_p4a)
            mu_p = np.concatenate([mu_p_pre, mu_p_p4a])
            res_p_p4a = (y_p[:, pre_len:] - mu_p_p4a[None, :])[m_p[:, pre_len:]]
            raw_std_p = float(np.std(res_p_p4a, ddof=1)) if res_p_p4a.size >= 2 else 0.0
            scale_p = max(raw_std_p, p_scale_floor)
            z_p = np.where(m_p, (y_p - mu_p[None, :]) / scale_p, 0.0)

            z_stack = np.concatenate([z_t, z_p], axis=1)
            w_stack = np.concatenate([m_t, m_p], axis=1).astype(np.float64)
        else:
            supported_p4a_p = None
            mu_p = None
            scale_p = 1.0
            z_stack = z_t
            w_stack = m_t.astype(np.float64)

        m_dim = z_stack.shape[1]
        c_num = z_stack.T @ z_stack
        c_den = w_stack.T @ w_stack

        # PACE covariance smoothing omits the within-channel diagonal (s == t).
        c_num_off = c_num.copy()
        c_den_off = c_den.copy()
        diag_ix = np.arange(m_dim)
        c_num_off[diag_ix, diag_ix] = 0.0
        c_den_off[diag_ix, diag_ix] = 0.0

        k_seg = _build_segment_block_kernel(pre_offsets, p4a_offsets, bw_cov_pre, bw_cov_p4a)
        if grp == "temp":
            k_full = k_seg
        else:
            k_full = np.zeros((m_dim, m_dim), dtype=np.float64)
            k_full[:grid_len, :grid_len] = k_seg
            k_full[grid_len:, grid_len:] = k_seg

        s_num = k_full @ c_num_off @ k_full.T
        s_den = k_full @ c_den_off @ k_full.T
        g_smooth = np.where(s_den > 1e-9, s_num / np.maximum(s_den, 1e-9), 0.0)
        g_smooth = 0.5 * (g_smooth + g_smooth.T)

        # Restrict covariance matrix strictly to supported grid positions.
        grid_supported = np.zeros(m_dim, dtype=bool)
        if pre_len > 0:
            grid_supported[:pre_len] = np.sum(m_t[:, :pre_len], axis=0) >= 1
        grid_supported[pre_len:grid_len] = supported_p4a_t
        if grp == "temp_pressure":
            if pre_len > 0:
                grid_supported[grid_len : grid_len + pre_len] = np.sum(m_p[:, :pre_len], axis=0) >= 1
            grid_supported[grid_len + pre_len :] = supported_p4a_p

        g_smooth[~grid_supported, :] = 0.0
        g_smooth[:, ~grid_supported] = 0.0

        evals, evecs = np.linalg.eigh(g_smooth)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        top_eig = float(evals[0]) if evals.size > 0 else 0.0
        eig_cut = max(min_eig_abs, min_eig_rel * max(0.0, top_eig))
        pos_mask = evals > eig_cut
        n_pos = int(np.sum(pos_mask))
        if top_eig <= min_eig_abs or n_pos < n_pc:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason=f"insufficient_positive_eigenvalues_{n_pos}_lt_{n_pc}",
                diagnostics={"top_eig": top_eig, "n_pos_eigs": n_pos, "fit_valid_n": n_valid},
            )

        lambdas = evals[:n_pc].astype(np.float64)
        phi = evecs[:, :n_pc].astype(np.float64).copy()
        for k in range(n_pc):
            p4a_t_loading = phi[pre_len:grid_len, k]
            s_load = float(np.sum(p4a_t_loading))
            if abs(s_load) > 1e-12:
                if s_load < 0.0:
                    phi[:, k] *= -1.0
            else:
                ix_max = int(np.argmax(np.abs(phi[:, k])))
                if phi[ix_max, k] < 0.0:
                    phi[:, k] *= -1.0

        # Estimate pointwise measurement noise variance from raw diagonal minus PSD signal variance.
        pos_evals = evals[evals > 1e-9]
        pos_evecs = evecs[:, evals > 1e-9]
        sig_var = (
            np.sum((pos_evecs * pos_evecs) * pos_evals[None, :], axis=1)
            if pos_evals.size > 0
            else np.zeros(m_dim, dtype=np.float64)
        )
        diag_cnt = np.diag(c_den)
        diag_sum = np.diag(c_num)
        diag_cnt_s = k_full @ diag_cnt
        diag_sum_s = k_full @ diag_sum
        raw_var_s = np.where(diag_cnt_s > 1e-9, diag_sum_s / np.maximum(diag_cnt_s, 1e-9), 0.0)
        noise_var = np.where(
            grid_supported,
            np.maximum(raw_var_s - sig_var, noise_floor),
            1.0,
        )

        # Build partial state to compute fit-fold per-tau standardization scales strictly in-fold.
        unit_scale = np.ones(p4a_len, dtype=np.float64)
        zero_center = np.zeros(p4a_len, dtype=np.float64)
        partial_state = FittedFPCAState(
            input_group=grp,
            n_components=n_pc,
            score_mode=mode,
            use_pre_exhaust_prefix=use_pre,
            pre_len=pre_len,
            p4a_len=p4a_len,
            mu_T=mu_t,
            scale_T=scale_t,
            mu_P=mu_p,
            scale_P=scale_p,
            phi=phi,
            lambdas=lambdas,
            noise_var=noise_var,
            supported_p4a_t=supported_p4a_t,
            supported_p4a_p=supported_p4a_p,
            spe_t_tau_scale=unit_scale,
            spe_p_tau_scale=unit_scale,
            spe_comb_tau_scale=unit_scale,
            t2_tau_scale=unit_scale,
            score_tau_center=zero_center,
            score_tau_scale=unit_scale,
            z_cool_gate=z_cool_gate,
            fit_valid_n=n_valid,
            fit_scorable_n=0,
        )

        fit_comp = self._compute_prefix_components(fit_sub, partial_state, early_cutoff_s)
        fit_scorable = fit_comp["scorable"]
        fit_scorable_n = int(np.sum(np.any(fit_scorable, axis=1)))
        if fit_scorable_n < min_fit_cycles:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="degenerate",
                reason=f"insufficient_scorable_fit_cycles_{fit_scorable_n}_lt_{min_fit_cycles}",
            )

        tau_bw = float(scfg["score_tau_smooth_bandwidth_s"])
        upper_q = float(scfg["score_scale_upper_quantile"])
        score_floor = float(scfg["score_scale_floor"])
        w_t = float(scfg["tp_temp_weight"])
        w_p = float(scfg["tp_press_weight"])
        w_spe = float(scfg["joint_spe_weight"])
        w_t2 = float(scfg["joint_t2_weight"])

        spe_t_scale = _smooth_tau_quantile_scale(
            fit_comp["spe_T"], fit_scorable, p4a_offsets, tau_bw, upper_q, score_floor
        )
        if grp == "temp_pressure":
            spe_p_scale = _smooth_tau_quantile_scale(
                fit_comp["spe_P"], fit_scorable, p4a_offsets, tau_bw, upper_q, score_floor
            )
            spe_comb = w_t * (fit_comp["spe_T"] / spe_t_scale[None, :]) + w_p * (
                fit_comp["spe_P"] / spe_p_scale[None, :]
            )
        else:
            spe_p_scale = unit_scale
            spe_comb = fit_comp["spe_T"]

        if mode == "resid_score_joint":
            spe_comb_scale = _smooth_tau_quantile_scale(
                spe_comb, fit_scorable, p4a_offsets, tau_bw, upper_q, score_floor
            )
            t2_scale = _smooth_tau_quantile_scale(
                fit_comp["t_dist"], fit_scorable, p4a_offsets, tau_bw, upper_q, score_floor
            )
            unscaled = w_spe * (spe_comb / spe_comb_scale[None, :]) + w_t2 * (
                fit_comp["t_dist"] / t2_scale[None, :]
            )
        else:
            spe_comb_scale = unit_scale
            t2_scale = unit_scale
            unscaled = spe_comb

        score_center, score_scale = _smooth_tau_center_and_scale(
            unscaled, fit_scorable, p4a_offsets, tau_bw, upper_q, score_floor
        )

        final_state = FittedFPCAState(
            input_group=grp,
            n_components=n_pc,
            score_mode=mode,
            use_pre_exhaust_prefix=use_pre,
            pre_len=pre_len,
            p4a_len=p4a_len,
            mu_T=mu_t,
            scale_T=scale_t,
            mu_P=mu_p,
            scale_P=scale_p,
            phi=phi,
            lambdas=lambdas,
            noise_var=noise_var,
            supported_p4a_t=supported_p4a_t,
            supported_p4a_p=supported_p4a_p,
            spe_t_tau_scale=spe_t_scale,
            spe_p_tau_scale=spe_p_scale,
            spe_comb_tau_scale=spe_comb_scale,
            t2_tau_scale=t2_scale,
            score_tau_center=score_center,
            score_tau_scale=score_scale,
            z_cool_gate=z_cool_gate,
            fit_valid_n=n_valid,
            fit_scorable_n=fit_scorable_n,
        )

        total_pos = float(np.sum(pos_evals)) if pos_evals.size > 0 else 1.0
        diagnostics = {
            "fit_total_n": int(train_bundle.n_cycles),
            "fit_valid_n": int(n_valid),
            "fit_scorable_n": int(fit_scorable_n),
            "max_supported_p4a_tau_t": int(p4a_offsets[np.flatnonzero(supported_p4a_t)[-1]]),
            "max_supported_p4a_tau_p": (
                int(p4a_offsets[np.flatnonzero(supported_p4a_p)[-1]])
                if supported_p4a_p is not None
                else None
            ),
            "temp_scale_c": round(float(scale_t), 6),
            "pressure_scale": round(float(scale_p), 6) if grp == "temp_pressure" else None,
            "z_cool_gate": round(float(z_cool_gate), 6),
            "eigenvalues": [round(float(v), 6) for v in lambdas],
            "explained_var_ratio": [round(float(v / total_pos), 6) for v in lambdas],
            "p4a_temp_obs_rate_30": round(float(avail.p4a_temp_obs_rate_30), 6),
        }
        LOGGER.info(
            "Fitted %s on %s fold=%d: valid=%d scorable=%d eigs=%s",
            config.config_id,
            train_bundle.machine,
            train_bundle.fold_id,
            n_valid,
            fit_scorable_n,
            diagnostics["eigenvalues"],
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state=final_state,
            diagnostics=diagnostics,
        )

    def score(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Score evaluation cycles causally across P4A timestamps in columnar form."""
        if fit_result.route != self.route:
            raise ValueError(f"Expected fit_result for route {self.route!r}, got {fit_result.route!r}")
        if not fit_result.applicable or fit_result.state is None:
            return build_not_applicable_score_frame(
                eval_bundle,
                fit_result.config,
                fit_result.reason or "not_applicable",
            )

        state: FittedFPCAState = fit_result.state
        if eval_bundle.curves.temp_rise.shape[1] != state.p4a_len:
            raise ValueError(
                f"P4A grid width mismatch: got {eval_bundle.curves.temp_rise.shape[1]}, expected {state.p4a_len}"
            )
        if state.use_pre_exhaust_prefix and eval_bundle.curves.pre_temp_rise.shape[1] != state.pre_len:
            raise ValueError(
                f"Pre-exhaust grid width mismatch: got {eval_bundle.curves.pre_temp_rise.shape[1]}, expected {state.pre_len}"
            )

        early_cutoff_s = int(self.cfg["grid"]["early_cutoff_s"])
        min_t_obs = int(self.cfg["scoring"]["min_p4a_temp_obs_for_score"])
        min_p_obs = int(self.cfg["scoring"]["min_p4a_press_obs_for_score"])

        comp = self._compute_prefix_components(eval_bundle, state, early_cutoff_s)
        raw_mat, eff_scorable = self._combine_raw_score(comp, state)

        n = eval_bundle.n_cycles
        anchor_valid = comp["anchor_valid"]
        anchor_reasons = eval_bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
        p4a_active = comp["p4a_active"]
        m_t_p4a = comp["m_t_p4a"]
        m_p_p4a = comp["m_p_p4a"]

        # Build explicit unscorable reasons only for cycles with zero scorable points.
        has_any = np.any(eff_scorable, axis=1)
        reasons_per_cycle: list[str] = [""] * n
        unsc_indices = np.flatnonzero(~has_any)
        for i in unsc_indices:
            if not anchor_valid[i]:
                reasons_per_cycle[i] = f"anchor:{anchor_reasons[i]}" if anchor_reasons[i] else "no_anchor"
            elif not np.any(p4a_active[i]):
                reasons_per_cycle[i] = "outside_active_p4a_window"
            elif not np.any(p4a_active[i] & state.supported_p4a_t):
                reasons_per_cycle[i] = "unsupported_fit_grid_tau"
            else:
                n_t_obs = int(np.sum(m_t_p4a[i]))
                if n_t_obs == 0:
                    reasons_per_cycle[i] = "no_p4a_temp_obs"
                elif n_t_obs < min_t_obs:
                    reasons_per_cycle[i] = "insufficient_p4a_temp_obs"
                elif state.input_group == "temp_pressure":
                    n_p_obs = int(np.sum(m_p_p4a[i]))
                    if n_p_obs == 0:
                        reasons_per_cycle[i] = "no_p4a_press_obs"
                    elif n_p_obs < min_p_obs:
                        reasons_per_cycle[i] = "insufficient_p4a_press_obs"
                    else:
                        reasons_per_cycle[i] = "no_joint_active_obs"
                else:
                    reasons_per_cycle[i] = "missing_fpca_input"

        return build_per_time_score_frame(
            eval_bundle,
            fit_result.config.config_id,
            self.branch_name,
            raw_mat,
            eff_scorable,
            offsets_s=eval_bundle.curves.p4a_offsets_s,
            unscorable_reasons=reasons_per_cycle,
            timing_label="causal_online_p4a",
            fallback_used=False,
            support_n=float(state.fit_valid_n),
            is_applicable=True,
        )


def make_model() -> JointRouteModel:
    """Zero-argument factory returning the default Route D JointFPCAModel instance."""
    return JointFPCAModel()


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "FittedFPCAState",
    "JointFPCAModel",
    "make_model",
]
