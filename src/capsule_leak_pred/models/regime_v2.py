"""Phase 4 Round 2 (E4) streaming long-term and short-term regime model.

Implements :class:`capsule_leak_pred.evaluation.replay_v2.StreamingRegimeModel`
under strict label isolation and causal online ordering:

1. Dependency direction: imports shared contracts, data bundles, validators, and
   replay helpers strictly from ``capsule_leak_pred.features.joint_inputs`` and
   ``capsule_leak_pred.evaluation.replay_v2``; never imports v1 ``joint_selection``,
   ``sklearn``, or ``scipy``.
2. Label-free main path: when ``visible_feedback_y=None``, neither
   ``fit_long_term``, ``score_cycle``, nor ``update_after_cycle`` inspects any
   target-machine quality label. Unscorable or alarming cycles are quarantined
   from short-term history, and short-term references are never promoted to
   replace the frozen long-term reference without independent confirmation.
3. Regime identification without outcome peeking: checks visible recipe version
   first when present, otherwise checks restart-stratified 1st-99th percentile
   bounds on completed pre-exhaust process covariates (``p1_pressurize_dur_s``,
   ``p1_plateau_pressure_bar``, ``p3b_hold_pressure_bar``). Candidate shifts
   require at least 3 deviating cycles within the last 5 evaluated cycles.
4. Feedback simulation, rollback, and contamination audit: supports explicit
   independent quality feedback (immediate or 7-day delayed) for simulated
   new-reference activation and automatic rollback to the frozen long-term
   reference, plus synthetic continuous-leak contamination auditing.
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

from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    CycleDecisionV2,
    RegimeCycleMeta,
    RegimeModelState,
    RegimeUpdateRecord,
    ReplayInputV2,
    build_not_applicable_score_frame_v2,
    build_per_time_score_frame_v2,
    run_online_replay_v2,
    validate_per_time_scores_v2,
)
from capsule_leak_pred.features.joint_inputs import (
    JointInputBundle,
    RouteConfigSpec,
    load_joint_config,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "regime_v2.yaml"


def _default_regime_config() -> dict[str, Any]:
    """Return built-in default E4 configuration mirroring configs/regime_v2.yaml."""
    return {
        "version": 2,
        "route": "E4",
        "study": "joint_selection_v2",
        "seed": 42,
        "regime": {
            "short_window_w": 200,
            "sensitivity_windows": [100],
            "regime_bounds_q_low": 0.01,
            "regime_bounds_q_high": 0.99,
            "regime_min_deviating_metrics": 2,
            "candidate_window_n": 5,
            "candidate_min_deviating_cycles": 3,
            "regime_check_features": [
                "p1_pressurize_dur_s",
                "p1_plateau_pressure_bar",
                "p3b_hold_pressure_bar",
            ],
            "recipe_columns": ["recipe_version", "recipe_id", "formula_version"],
            "stratify_by_restart": True,
            "min_stratum_bound_n": 10,
            "min_stratum_ref_n": 10,
        },
        "reference": {
            "max_tau_s": 20,
            "early_cutoff_s": 20,
            "min_fit_cycles": 10,
            "min_short_cycles": 10,
            "min_tau_samples": 3,
            "upper_quantile": 0.95,
            "quantile_method": "linear",
            "scale_floor": 0.25,
            "min_feature_std": 1.0e-8,
            "use_late_gate_above_20": True,
        },
        "feedback_and_promotion": {
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "min_confirmed_shift_normal_n": 15,
            "delayed_feedback_days": 7,
            "rollback_normal_streak": 5,
            "rollback_alarm_window_m": 20,
            "rollback_alarm_burst_k": 5,
            "rollback_on_missed_feedback_leak": True,
        },
        "contamination_audit": {
            "inject_consecutive_leaks": [1, 5, 6, 10],
            "inject_temp_rise_c": 12.0,
        },
        "configs": [
            {
                "config_id": "E4_dual_parallel_w200",
                "input_group": "p4a_temp_regime_dual",
                "ref_mode": "dual_parallel",
                "short_window_w": 200,
                "quarantine_alarms": True,
                "quarantine_unscorable": True,
                "allow_unconfirmed_promote": False,
                "stratify_by_restart": True,
                "control_only": False,
                "is_default_start": True,
                "complexity_dim": 2,
                "description": (
                    "Frozen stratified long-term reference for primary alarms paired with "
                    "audit-only quarantined W=200 short-term observation and regime hints."
                ),
            },
            {
                "config_id": "E4_long_term_fixed",
                "input_group": "p4a_temp_regime_long",
                "ref_mode": "long_term",
                "short_window_w": 0,
                "quarantine_alarms": True,
                "quarantine_unscorable": True,
                "allow_unconfirmed_promote": False,
                "stratify_by_restart": True,
                "control_only": False,
                "is_default_start": False,
                "complexity_dim": 1,
                "description": (
                    "Frozen stratified long-term reference control with causal "
                    "regime deviation tracking."
                ),
            },
            {
                "config_id": "E4_short_term_sim_w200",
                "input_group": "p4a_temp_regime_sim",
                "ref_mode": "short_term_sim",
                "short_window_w": 200,
                "quarantine_alarms": True,
                "quarantine_unscorable": True,
                "allow_unconfirmed_promote": False,
                "stratify_by_restart": True,
                "control_only": False,
                "is_default_start": False,
                "complexity_dim": 2,
                "description": (
                    "New-reference activation simulation requiring both verified regime "
                    "shift and independent normal quality feedback, with automatic rollback."
                ),
            },
            {
                "config_id": "E4_dual_parallel_w100",
                "input_group": "p4a_temp_regime_dual",
                "ref_mode": "dual_parallel",
                "short_window_w": 100,
                "quarantine_alarms": True,
                "quarantine_unscorable": True,
                "allow_unconfirmed_promote": False,
                "stratify_by_restart": True,
                "control_only": False,
                "is_default_start": False,
                "complexity_dim": 2,
                "description": (
                    "Audit-only quarantined W=100 short-term observation paired with "
                    "frozen long-term primary alarms."
                ),
            },
            {
                "config_id": "E4_short_term_unquarantined_ctrl",
                "input_group": "p4a_temp_regime_ctrl",
                "ref_mode": "short_term_sim",
                "short_window_w": 200,
                "quarantine_alarms": False,
                "quarantine_unscorable": True,
                "allow_unconfirmed_promote": True,
                "stratify_by_restart": True,
                "control_only": True,
                "is_default_start": False,
                "complexity_dim": 2,
                "description": (
                    "Unquarantined pollution and premature-promotion stress control "
                    "(non-selectable)."
                ),
            },
        ],
    }


@dataclass(frozen=True)
class CurveReference:
    """Normal P4A temperature-rise baseline curve and upper dispersion scale."""

    mu: np.ndarray  # shape (width,)
    scale: np.ndarray  # shape (width,)
    n_cycles: int
    stratum: str


@dataclass(frozen=True)
class RegimeBounds:
    """Fit-fold 1st-99th percentile bounds for pre-exhaust process covariates."""

    bounds: dict[str, tuple[float, float]]
    n_cycles: int
    source: str


@dataclass(frozen=True)
class LongTermReferenceState:
    """Frozen fit-fold long-term reference curves, recipe registry, and regime bounds."""

    global_ref: CurveReference
    stratum_refs: dict[int, CurveReference]
    recipe_col: str | None
    known_recipes: tuple[str, ...]
    recipe_refs: dict[str, CurveReference]
    global_bounds: RegimeBounds
    stratum_bounds: dict[int, RegimeBounds]
    max_tau_s: int
    early_cutoff_s: int
    width: int
    scale_floor: float
    min_tau_samples: int
    min_short_cycles: int
    min_stratum_ref_n: int
    upper_quantile: float
    quantile_method: str
    use_late_gate_above_20: bool


@dataclass(frozen=True)
class ShortQueueRecord:
    """Immutable per-cycle summary admitted to short-term rolling observation window."""

    cycle_idx: int
    day: int
    restart_flag: float
    p4a_temp_rise: np.ndarray  # shape (width,), NaN outside valid gate
    p4a_valid_mask: np.ndarray  # shape (width,) bool
    is_deviating_regime: bool
    recipe_version: str | None
    feedback_confirmed_normal: bool
    alarm_at_score_time: bool


@dataclass(frozen=True)
class _RegimeEval:
    """Internal per-cycle causal regime evaluation result."""

    regime_status: str
    regime_hint: bool
    deviating_metrics: tuple[str, ...]
    is_deviating: bool
    evidence_missing: bool
    recent_flags_including_cur: tuple[bool, ...]
    recent_deviations_in_5: int
    selected_lt_ref: CurveReference
    recipe_version: str | None
    restart_flag: float
    reason: str


def _quantile_linear(vals: np.ndarray, q: float, method: str = "linear") -> float:
    """Compute quantile without SciPy across NumPy versions."""
    try:
        return float(np.quantile(vals, q, method=method))
    except TypeError:
        return float(np.quantile(vals, q, interpolation=method))


def _active_p4a_obs_mask(bundle: JointInputBundle, width: int, early_cutoff_s: int, use_late_gate: bool) -> np.ndarray:
    """Compute strictly causal valid P4A observation mask within [0, width - 1]."""
    curves = bundle.curves
    taus = curves.p4a_offsets_s[:width]
    gate = curves.before_unload_mask[:, :width].copy()
    if use_late_gate and width - 1 > early_cutoff_s:
        gate &= (taus[None, :] <= early_cutoff_s) | curves.late_gate_ok_mask[:, :width]
    return curves.temp_obs_mask[:, :width] & gate & np.isfinite(curves.temp_rise[:, :width])


def _fit_curve_reference(
    temp_mat: np.ndarray,
    valid_mask: np.ndarray,
    *,
    stratum: str,
    min_tau_samples: int,
    upper_quantile: float,
    quantile_method: str,
    scale_floor: float,
) -> CurveReference | None:
    """Fit median trajectory and upper-tail scale curve across valid cycle rows."""
    row_has = np.any(valid_mask, axis=1)
    n_valid = int(np.sum(row_has))
    if n_valid == 0:
        return None
    sub_mat = temp_mat[row_has]
    sub_mask = valid_mask[row_has]
    width = sub_mat.shape[1]

    mu = np.full(width, np.nan, dtype=np.float64)
    scale = np.full(width, np.nan, dtype=np.float64)
    eff_min = min(int(min_tau_samples), max(1, n_valid))

    all_fin = sub_mat[sub_mask]
    if all_fin.size == 0:
        return None
    global_med = float(np.median(all_fin))
    global_q = _quantile_linear(all_fin, upper_quantile, method=quantile_method)
    global_scale = max(global_q - global_med, float(scale_floor))

    for j in range(width):
        vals = sub_mat[sub_mask[:, j], j]
        if vals.size >= eff_min:
            m_j = float(np.median(vals))
            q_j = _quantile_linear(vals, upper_quantile, method=quantile_method)
            mu[j] = m_j
            scale[j] = max(q_j - m_j, float(scale_floor))

    ok_ix = np.flatnonzero(np.isfinite(mu))
    if ok_ix.size == 0:
        mu[:] = global_med
        scale[:] = global_scale
    elif ok_ix.size < width:
        grid = np.arange(width, dtype=np.float64)
        mu[:] = np.interp(grid, ok_ix.astype(np.float64), mu[ok_ix])
        scale[:] = np.maximum(
            float(scale_floor),
            np.interp(grid, ok_ix.astype(np.float64), scale[ok_ix]),
        )

    return CurveReference(
        mu=mu,
        scale=np.maximum(scale, float(scale_floor)),
        n_cycles=n_valid,
        stratum=stratum,
    )


def _fit_bounds_subset(
    cycles_df: pd.DataFrame,
    mask: np.ndarray,
    features: Sequence[str],
    q_low: float,
    q_high: float,
    quantile_method: str,
    min_samples: int,
    source: str,
) -> RegimeBounds | None:
    """Compute [q_low, q_high] bounds on selected cycles for available regime features."""
    sub = cycles_df.loc[mask]
    if len(sub) < int(min_samples):
        return None
    bounds: dict[str, tuple[float, float]] = {}
    for col in features:
        if col not in sub.columns:
            continue
        vals = sub[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size < int(min_samples):
            continue
        lo = _quantile_linear(fin, q_low, method=quantile_method)
        hi = _quantile_linear(fin, q_high, method=quantile_method)
        if math.isfinite(lo) and math.isfinite(hi):
            bounds[str(col)] = (min(lo, hi), max(lo, hi))
    if not bounds:
        return None
    return RegimeBounds(bounds=bounds, n_cycles=int(len(sub)), source=source)


def _build_short_ref_from_queue(
    queue: Sequence[ShortQueueRecord],
    *,
    restart_flag: float,
    stratify_by_restart: bool,
    min_short_cycles: int,
    min_stratum_ref_n: int,
    min_tau_samples: int,
    upper_quantile: float,
    quantile_method: str,
    scale_floor: float,
    width: int,
) -> CurveReference | None:
    """Build short-term CurveReference from rolling queue, stratifying by restart when supported."""
    if len(queue) < int(min_short_cycles):
        return None
    if stratify_by_restart and math.isfinite(restart_flag) and restart_flag in (0.0, 1.0):
        target = int(round(restart_flag))
        sub_q = [
            rec
            for rec in queue
            if math.isfinite(rec.restart_flag) and int(round(rec.restart_flag)) == target
        ]
        if len(sub_q) >= max(int(min_short_cycles), int(min_stratum_ref_n)):
            mat = np.vstack([rec.p4a_temp_rise[:width] for rec in sub_q])
            msk = np.vstack([rec.p4a_valid_mask[:width] for rec in sub_q])
            ref = _fit_curve_reference(
                mat,
                msk,
                stratum=f"short_restart_{target}",
                min_tau_samples=min_tau_samples,
                upper_quantile=upper_quantile,
                quantile_method=quantile_method,
                scale_floor=scale_floor,
            )
            if ref is not None:
                return ref

    mat = np.vstack([rec.p4a_temp_rise[:width] for rec in queue])
    msk = np.vstack([rec.p4a_valid_mask[:width] for rec in queue])
    return _fit_curve_reference(
        mat,
        msk,
        stratum="short_global",
        min_tau_samples=min_tau_samples,
        upper_quantile=upper_quantile,
        quantile_method=quantile_method,
        scale_floor=scale_floor,
    )


def _format_state_version(
    config_id: str,
    active_mode: str,
    lt_n: int,
    short_len: int,
    admitted_count: int,
    ref_generation: int,
    rollback_count: int,
) -> str:
    return (
        f"{INTERFACE_VERSION_V2}|{config_id}|mode={active_mode}"
        f"|lt_n={lt_n}|st_n={short_len}|adm={admitted_count}"
        f"|gen={ref_generation}|rb={rollback_count}"
    )


def _extract_arrival_info(
    cycle_input: ReplayInputV2,
    width: int,
) -> tuple[np.ndarray | None, float]:
    """Extract causal arrival-time matrix and safe cycle-level arrival delay."""
    obs_df = cycle_input.observations
    if obs_df is None or obs_df.empty:
        return None, 0.0

    arr_s = obs_df["arrival_time_s"].to_numpy(dtype=np.float64)
    obs_s = obs_df["obs_time_s"].to_numpy(dtype=np.float64)
    deltas = arr_s - obs_s
    fin_d = deltas[np.isfinite(deltas)]
    default_delay = max(0.0, float(np.median(fin_d))) if fin_d.size > 0 else 0.0
    if not np.any(np.abs(deltas) > 1e-6):
        return None, default_delay

    bundle = cycle_input.bundle
    n = bundle.n_cycles
    taus = bundle.curves.p4a_offsets_s[:width].astype(np.float64)
    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)

    arr_lookup = {
        (int(r.cycle_idx), round(float(r.obs_time_s), 6)): float(r.arrival_time_s)
        for r in obs_df[["cycle_idx", "obs_time_s", "arrival_time_s"]].itertuples(index=False)
    }
    arrival_mat = anchors[:, None] + taus[None, :]
    for i in range(n):
        if not bool(anchor_valid[i]) or not math.isfinite(float(anchors[i])):
            continue
        cid = int(cids[i])
        for j in range(width):
            obs_t = float(anchors[i] + taus[j])
            arrival_mat[i, j] = arr_lookup.get((cid, round(obs_t, 6)), obs_t + default_delay)
    return arrival_mat, default_delay


def _get_cycle_cutoff_abs_time(cycle_input: ReplayInputV2) -> float | None:
    """Infer strictly causal observation time cutoff for a single-cycle input."""
    t_cut: float | None = None
    if cycle_input.cutoff_abs_time_s is not None:
        t_cut = float(cycle_input.cutoff_abs_time_s)
    if cycle_input.observations is not None:
        if cycle_input.observations.empty:
            return float("-inf")
        max_obs = float(cycle_input.observations["obs_time_s"].max())
        t_cut = max_obs if t_cut is None else min(t_cut, max_obs)
    return t_cut


def _is_feature_causally_completed(
    feat: str,
    row: pd.Series,
    t_cut: float | None,
    obs_df: pd.DataFrame | None,
) -> bool:
    """Return True iff the pre-exhaust stage producing ``feat`` has completed by ``t_cut``."""
    if feat in ("p1_pressurize_dur_s", "p1_plateau_pressure_bar"):
        t_p1_end = float(row.get("t_p1_end_s", float("nan")))
        if not math.isfinite(t_p1_end):
            return False
        if t_cut is not None and t_p1_end > t_cut + 1e-9:
            return False
        return True

    if feat == "p3b_hold_pressure_bar":
        anchor_valid = bool(row.get("anchor_valid", False))
        anchor_sec = float(row.get("anchor_sec", float("nan")))
        if anchor_valid and math.isfinite(anchor_sec):
            return t_cut is None or anchor_sec <= t_cut + 1e-9
        p3b_peak = float(row.get("p3b_online_peak_abs_s", float("nan")))
        if math.isfinite(p3b_peak):
            return t_cut is None or p3b_peak <= t_cut + 1e-9
        if obs_df is not None and not obs_df.empty:
            stages = set(obs_df["stage"].astype(str).tolist())
            return ("P4A" in stages) or ("B_P4B" in stages)
        return False

    anchor_valid = bool(row.get("anchor_valid", False))
    anchor_sec = float(row.get("anchor_sec", float("nan")))
    return anchor_valid and math.isfinite(anchor_sec) and (t_cut is None or anchor_sec <= t_cut + 1e-9)


def _evaluate_cycle_regime(
    cycle_input: ReplayInputV2,
    state: RegimeModelState,
    lt_state: LongTermReferenceState,
    cfg: Mapping[str, Any],
    *,
    stratify_by_restart: bool,
) -> _RegimeEval:
    """Evaluate causal regime status using visible recipe or completed pre-exhaust bounds."""
    rcfg = cfg["regime"]
    min_dev = int(rcfg["regime_min_deviating_metrics"])
    cand_win = int(rcfg["candidate_window_n"])
    cand_min = int(rcfg["candidate_min_deviating_cycles"])
    check_features = [str(c) for c in rcfg["regime_check_features"]]

    row = cycle_input.cycles.iloc[0]
    rf = float(row.get("p0_restart_flag", float("nan")))
    stratum = int(round(rf)) if math.isfinite(rf) and rf in (0.0, 1.0) else None
    default_lt_ref = (
        lt_state.stratum_refs.get(stratum, lt_state.global_ref)
        if (stratify_by_restart and stratum is not None)
        else lt_state.global_ref
    )

    recipe_val: str | None = None
    recipe_checked = False
    recipe_known = False
    deviating_metrics: list[str] = []
    evidence_missing = False
    is_deviating = False
    selected_lt_ref = default_lt_ref

    if lt_state.recipe_col is not None and lt_state.recipe_col in cycle_input.cycles.columns:
        raw_rec = row[lt_state.recipe_col]
        if raw_rec is not None and not pd.isna(raw_rec) and str(raw_rec).strip() != "":
            recipe_val = str(raw_rec).strip()
            recipe_checked = True
            if recipe_val in lt_state.known_recipes:
                recipe_known = True
                selected_lt_ref = lt_state.recipe_refs.get(recipe_val, default_lt_ref)
            else:
                is_deviating = True
                deviating_metrics.append(lt_state.recipe_col)

    if not recipe_checked:
        bounds_obj = (
            lt_state.stratum_bounds.get(stratum, lt_state.global_bounds)
            if (stratify_by_restart and stratum is not None)
            else lt_state.global_bounds
        )
        t_cut = _get_cycle_cutoff_abs_time(cycle_input)
        avail_count = 0
        for feat in check_features:
            if feat not in bounds_obj.bounds or feat not in cycle_input.cycles.columns:
                continue
            if not _is_feature_causally_completed(feat, row, t_cut, cycle_input.observations):
                continue
            val = float(row[feat])
            if not math.isfinite(val):
                continue
            avail_count += 1
            lo, hi = bounds_obj.bounds[feat]
            if val < lo or val > hi:
                deviating_metrics.append(feat)

        n_req = len(check_features)
        if len(deviating_metrics) >= min_dev:
            is_deviating = True
            evidence_missing = False
        elif avail_count == n_req:
            is_deviating = False
            evidence_missing = False
        elif avail_count < min_dev or (len(deviating_metrics) + (n_req - avail_count) >= min_dev):
            is_deviating = False
            evidence_missing = True
        else:
            is_deviating = False
            evidence_missing = False

    recent_list = (list(state.recent_deviation_flags) + [bool(is_deviating)])[-cand_win:]
    recent_n = int(sum(1 for flag in recent_list if flag))
    promoted = bool(state.diagnostics.get("promoted_to_short", False))

    if evidence_missing:
        regime_status = "unknown"
        regime_hint = bool(promoted or recent_n >= cand_min)
        reason = "missing_regime_evidence"
    elif promoted:
        regime_status = "confirmed_shift"
        regime_hint = True
        reason = "confirmed_shift_active"
    elif recent_n >= cand_min:
        regime_status = "candidate_shift"
        regime_hint = True
        reason = f"candidate_shift_{recent_n}_of_{len(recent_list)}"
    elif is_deviating:
        regime_status = "unknown"
        regime_hint = True
        reason = (
            "unseen_recipe_version"
            if recipe_checked and not recipe_known
            else f"single_cycle_deviation_{len(deviating_metrics)}_metrics"
        )
    else:
        regime_status = "known_normal"
        regime_hint = False
        reason = "recipe_match" if recipe_known else "within_regime_bounds"

    return _RegimeEval(
        regime_status=regime_status,
        regime_hint=regime_hint,
        deviating_metrics=tuple(deviating_metrics),
        is_deviating=is_deviating,
        evidence_missing=evidence_missing,
        recent_flags_including_cur=tuple(recent_list),
        recent_deviations_in_5=recent_n,
        selected_lt_ref=selected_lt_ref,
        recipe_version=recipe_val,
        restart_flag=rf,
        reason=reason,
    )


class StreamingRegimeV2Model:
    """E4 long/short streaming regime reference model implementing StreamingRegimeModel."""

    route: str = "E4"

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        if cfg is None:
            if DEFAULT_CONFIG_PATH.exists():
                self.cfg: dict[str, Any] = load_joint_config(DEFAULT_CONFIG_PATH)
            else:
                self.cfg = _default_regime_config()
        elif isinstance(cfg, (Path, str)):
            self.cfg = load_joint_config(Path(cfg))
        elif isinstance(cfg, Mapping):
            self.cfg = {k: v for k, v in cfg.items()}
        else:
            raise TypeError(f"Unsupported cfg type: {type(cfg).__name__}")

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return pre-registered E4 regime configurations."""
        out: list[RouteConfigSpec] = []
        for raw in self.cfg["configs"]:
            cid = str(raw["config_id"])
            ref_mode = str(raw["ref_mode"])
            short_w = int(raw.get("short_window_w", 200))
            control_only = bool(raw.get("control_only", False))
            params = {
                "ref_mode": ref_mode,
                "short_window_w": short_w,
                "quarantine_alarms": bool(raw.get("quarantine_alarms", True)),
                "quarantine_unscorable": bool(raw.get("quarantine_unscorable", True)),
                "allow_unconfirmed_promote": bool(raw.get("allow_unconfirmed_promote", False)),
                "stratify_by_restart": bool(raw.get("stratify_by_restart", True)),
                "control_only": control_only,
                "scale_mode": "fit_branch_robust",
            }
            out.append(
                RouteConfigSpec(
                    route=self.route,
                    config_id=cid,
                    input_group=str(raw["input_group"]),
                    is_default_start=bool(raw.get("is_default_start", False)),
                    complexity_dim=int(raw.get("complexity_dim", 1)),
                    requires_valve_p4a=False,
                    requires_valve_p3b=False,
                    uses_early_branch=False,
                    uses_late_branch=False,
                    params=params,
                    description=str(raw.get("description", "")),
                )
            )
        return out

    def fit_long_term(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RegimeModelState:
        """Fit frozen long-term normal curves and stratified 1st-99th percentile regime bounds."""
        del seed
        rcfg = self.cfg["regime"]
        ref_cfg = self.cfg["reference"]
        fb_cfg = self.cfg["feedback_and_promotion"]

        max_tau = int(ref_cfg["max_tau_s"])
        early_cut = int(ref_cfg["early_cutoff_s"])
        use_late_gate = bool(ref_cfg.get("use_late_gate_above_20", True))
        min_fit = int(ref_cfg["min_fit_cycles"])
        min_short = int(ref_cfg["min_short_cycles"])
        min_tau_n = int(ref_cfg["min_tau_samples"])
        upper_q = float(ref_cfg["upper_quantile"])
        q_method = str(ref_cfg.get("quantile_method", "linear"))
        scale_floor = float(ref_cfg["scale_floor"])
        min_std = float(ref_cfg.get("min_feature_std", 1.0e-8))

        ref_mode = str(config.params.get("ref_mode", "dual_parallel"))
        short_w = int(config.params.get("short_window_w", rcfg["short_window_w"]))
        stratify_restart = bool(config.params.get("stratify_by_restart", rcfg["stratify_by_restart"]))
        min_stratum_bound_n = int(rcfg.get("min_stratum_bound_n", 10))
        min_stratum_ref_n = int(rcfg.get("min_stratum_ref_n", 10))

        bundle = train_input.bundle
        t_avail = bundle.curves.temp_rise.shape[1]
        if max_tau < 0 or max_tau >= t_avail:
            sv = f"{INTERFACE_VERSION_V2}|{config.config_id}|not_applicable"
            return RegimeModelState(
                machine=train_input.machine,
                config_id=config.config_id,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_max_tau_{max_tau}",
                state_version=sv,
            )

        width = max_tau + 1
        valid_mask = _active_p4a_obs_mask(bundle, width, early_cut, use_late_gate)
        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        row_valid = anchor_valid & np.any(valid_mask, axis=1)
        n_valid = int(np.sum(row_valid))
        if n_valid < min_fit:
            sv = f"{INTERFACE_VERSION_V2}|{config.config_id}|not_applicable"
            return RegimeModelState(
                machine=train_input.machine,
                config_id=config.config_id,
                applicable=False,
                status="not_applicable",
                reason=f"insufficient_fit_cycles:{n_valid}<{min_fit}",
                state_version=sv,
                diagnostics={"fit_valid_n": n_valid},
            )

        temp_sl = bundle.curves.temp_rise[:, :width]
        valid_vals_per_row = np.where(valid_mask[row_valid], temp_sl[row_valid], -np.inf)
        cyc_max = np.max(valid_vals_per_row, axis=1)
        cyc_std = float(np.std(cyc_max, ddof=1)) if cyc_max.size >= 2 else 0.0
        if not math.isfinite(cyc_std) or cyc_std <= min_std:
            sv = f"{INTERFACE_VERSION_V2}|{config.config_id}|degenerate"
            return RegimeModelState(
                machine=train_input.machine,
                config_id=config.config_id,
                applicable=False,
                status="degenerate",
                reason="constant_fit_temp_rise",
                state_version=sv,
                diagnostics={"fit_valid_n": n_valid, "cyc_std": cyc_std},
            )

        global_ref = _fit_curve_reference(
            temp_sl[row_valid],
            valid_mask[row_valid],
            stratum="global",
            min_tau_samples=min_tau_n,
            upper_quantile=upper_q,
            quantile_method=q_method,
            scale_floor=scale_floor,
        )
        assert global_ref is not None

        restart_vals = (
            bundle.cycles["p0_restart_flag"].to_numpy(dtype=np.float64)
            if "p0_restart_flag" in bundle.cycles.columns
            else np.zeros(bundle.n_cycles, dtype=np.float64)
        )
        stratum_refs: dict[int, CurveReference] = {}
        if stratify_restart:
            for s_val in (0, 1):
                s_mask = row_valid & np.isfinite(restart_vals) & (np.round(restart_vals) == s_val)
                if int(np.sum(s_mask)) >= min_stratum_ref_n:
                    s_ref = _fit_curve_reference(
                        temp_sl[s_mask],
                        valid_mask[s_mask],
                        stratum=f"restart_{s_val}",
                        min_tau_samples=min_tau_n,
                        upper_quantile=upper_q,
                        quantile_method=q_method,
                        scale_floor=scale_floor,
                    )
                    if s_ref is not None:
                        stratum_refs[s_val] = s_ref

        check_features = [str(c) for c in rcfg["regime_check_features"]]
        q_low = float(rcfg["regime_bounds_q_low"])
        q_high = float(rcfg["regime_bounds_q_high"])
        global_bounds = _fit_bounds_subset(
            bundle.cycles,
            row_valid,
            check_features,
            q_low,
            q_high,
            q_method,
            min_samples=min_fit,
            source="global",
        )
        if global_bounds is None:
            sv = f"{INTERFACE_VERSION_V2}|{config.config_id}|not_applicable"
            return RegimeModelState(
                machine=train_input.machine,
                config_id=config.config_id,
                applicable=False,
                status="not_applicable",
                reason="missing_regime_bound_features",
                state_version=sv,
            )

        stratum_bounds: dict[int, RegimeBounds] = {}
        if stratify_restart:
            for s_val in (0, 1):
                s_mask = row_valid & np.isfinite(restart_vals) & (np.round(restart_vals) == s_val)
                sb = _fit_bounds_subset(
                    bundle.cycles,
                    s_mask,
                    check_features,
                    q_low,
                    q_high,
                    q_method,
                    min_samples=min_stratum_bound_n,
                    source=f"restart_{s_val}",
                )
                if sb is not None:
                    stratum_bounds[s_val] = sb

        recipe_col: str | None = None
        known_recipes: list[str] = []
        recipe_refs: dict[str, CurveReference] = {}
        for cand_col in [str(c) for c in rcfg.get("recipe_columns", ())]:
            if cand_col not in bundle.cycles.columns:
                continue
            ser = bundle.cycles.loc[row_valid, cand_col]
            non_null = [str(v).strip() for v in ser.tolist() if v is not None and not pd.isna(v) and str(v).strip() != ""]
            if len(non_null) >= min_fit:
                recipe_col = cand_col
                known_recipes = sorted(set(non_null))
                full_str = bundle.cycles[cand_col].fillna("").astype(str).str.strip().to_numpy(dtype=object)
                for rec_name in known_recipes:
                    rmask = row_valid & (full_str == rec_name)
                    if int(np.sum(rmask)) >= min_stratum_ref_n:
                        rref = _fit_curve_reference(
                            temp_sl[rmask],
                            valid_mask[rmask],
                            stratum=f"recipe:{rec_name}",
                            min_tau_samples=min_tau_n,
                            upper_quantile=upper_q,
                            quantile_method=q_method,
                            scale_floor=scale_floor,
                        )
                        if rref is not None:
                            recipe_refs[rec_name] = rref
                break

        lt_state = LongTermReferenceState(
            global_ref=global_ref,
            stratum_refs=stratum_refs,
            recipe_col=recipe_col,
            known_recipes=tuple(known_recipes),
            recipe_refs=recipe_refs,
            global_bounds=global_bounds,
            stratum_bounds=stratum_bounds,
            max_tau_s=max_tau,
            early_cutoff_s=early_cut,
            width=width,
            scale_floor=scale_floor,
            min_tau_samples=min_tau_n,
            min_short_cycles=min_short,
            min_stratum_ref_n=min_stratum_ref_n,
            upper_quantile=upper_q,
            quantile_method=q_method,
            use_late_gate_above_20=use_late_gate,
        )

        init_short_queue: list[ShortQueueRecord] = []
        if ref_mode in ("dual_parallel", "short_term_sim") and short_w > 0:
            cids_arr = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            days_arr = bundle.cycles["day"].to_numpy(dtype=np.int64)
            rec_col_arr = (
                bundle.cycles[recipe_col].fillna("").astype(str).str.strip().to_numpy(dtype=object)
                if recipe_col is not None
                else None
            )
            valid_ix = np.flatnonzero(row_valid)[-short_w:]
            for idx_i in valid_ix.tolist():
                vmask = valid_mask[idx_i].copy()
                trow = np.where(vmask, temp_sl[idx_i], np.nan)
                rstr = str(rec_col_arr[idx_i]) if rec_col_arr is not None and str(rec_col_arr[idx_i]) else None
                init_short_queue.append(
                    ShortQueueRecord(
                        cycle_idx=int(cids_arr[idx_i]),
                        day=int(days_arr[idx_i]),
                        restart_flag=float(restart_vals[idx_i]),
                        p4a_temp_rise=trow,
                        p4a_valid_mask=vmask,
                        is_deviating_regime=False,
                        recipe_version=rstr,
                        feedback_confirmed_normal=True,
                        alarm_at_score_time=False,
                    )
                )

        short_ref = _build_short_ref_from_queue(
            init_short_queue,
            restart_flag=0.0,
            stratify_by_restart=stratify_restart,
            min_short_cycles=min_short,
            min_stratum_ref_n=min_stratum_ref_n,
            min_tau_samples=min_tau_n,
            upper_quantile=upper_q,
            quantile_method=q_method,
            scale_floor=scale_floor,
            width=width,
        )

        allow_unconfirmed = bool(config.params.get("allow_unconfirmed_promote", False))
        init_promoted = bool(ref_mode == "short_term_sim" and allow_unconfirmed and short_ref is not None)
        active_init = (
            "dual_parallel"
            if ref_mode == "dual_parallel"
            else ("short_term_sim" if init_promoted else "long_term")
        )
        sv = _format_state_version(
            config.config_id,
            active_init,
            global_ref.n_cycles,
            len(init_short_queue),
            0,
            1 if init_promoted else 0,
            0,
        )
        diagnostics: dict[str, Any] = {
            "config_params": dict(config.params),
            "ref_mode": ref_mode,
            "short_window_w": short_w,
            "quarantine_alarms": bool(config.params.get("quarantine_alarms", fb_cfg["quarantine_alarms"])),
            "quarantine_unscorable": bool(config.params.get("quarantine_unscorable", fb_cfg["quarantine_unscorable"])),
            "allow_unconfirmed_promote": allow_unconfirmed,
            "stratify_by_restart": stratify_restart,
            "fit_valid_n": n_valid,
            "short_ref_global": short_ref,
            "post_shift_confirmed_queue": list(init_short_queue) if init_promoted else [],
            "promoted_to_short": init_promoted,
            "promoted_short_ref": short_ref if init_promoted else None,
            "candidate_shift_seen": False,
            "ref_generation": 1 if init_promoted else 0,
            "rollback_count": 0,
            "rollback_history": [],
            "promotion_history": [],
            "normal_bounds_streak": 0,
            "recent_alarm_flags": [],
            "admitted_count": 0,
            "quarantined_alarm_count": 0,
            "quarantined_unscorable_count": 0,
            "quarantined_feedback_count": 0,
            "pending_records": {},
        }
        LOGGER.info(
            "Fitted E4 %s on %s: fit_valid_n=%d short_init_n=%d recipe_col=%s",
            config.config_id,
            train_input.machine,
            n_valid,
            len(init_short_queue),
            recipe_col,
        )
        return RegimeModelState(
            machine=train_input.machine,
            config_id=config.config_id,
            applicable=True,
            status="ok",
            reason="ok",
            state_version=sv,
            long_term_state=lt_state,
            short_queue=init_short_queue,
            recent_deviation_flags=[],
            step_count=0,
            diagnostics=diagnostics,
        )

    def score_cycle(
        self,
        cycle_input: ReplayInputV2,
        state: RegimeModelState,
    ) -> tuple[pd.DataFrame, RegimeCycleMeta]:
        """Score one cycle causally first, emitting regime hints separately from alarms."""
        if cycle_input.n_cycles != 1:
            raise ValueError(f"score_cycle requires single-cycle ReplayInputV2, got {cycle_input.n_cycles}")

        cid = int(cycle_input.cycles["cycle_idx"].iloc[0])
        config = next(
            (c for c in self.list_configs() if c.config_id == state.config_id),
            RouteConfigSpec(
                route=self.route,
                config_id=state.config_id,
                input_group="p4a_temp_regime",
                is_default_start=False,
                complexity_dim=1,
                params=dict(state.diagnostics.get("config_params", {})),
            ),
        )
        if not state.applicable or not isinstance(state.long_term_state, LongTermReferenceState):
            na_df = build_not_applicable_score_frame_v2(
                cycle_input,
                config,
                state.reason or "not_applicable",
                branch="not_applicable",
                state_version=state.state_version,
            )
            na_meta = RegimeCycleMeta(
                machine=cycle_input.machine,
                cycle_idx=cid,
                config_id=state.config_id,
                regime_status="unknown",
                regime_hint=False,
                active_ref_mode="long_term",
                deviating_metrics=(),
                n_deviating_metrics=0,
                recent_deviations_in_5=0,
                short_queue_len=len(state.short_queue),
                state_version=state.state_version,
                reason=state.reason or "not_applicable",
            )
            return na_df, na_meta

        lt_state = state.long_term_state
        ref_mode = str(state.diagnostics.get("ref_mode", "dual_parallel"))
        stratify_restart = bool(state.diagnostics.get("stratify_by_restart", True))
        ev_reg = _evaluate_cycle_regime(
            cycle_input,
            state,
            lt_state,
            self.cfg,
            stratify_by_restart=stratify_restart,
        )

        bundle = cycle_input.bundle
        width = min(lt_state.width, bundle.curves.temp_rise.shape[1])
        taus = bundle.curves.p4a_offsets_s[:width]
        obs_mask = _active_p4a_obs_mask(bundle, width, lt_state.early_cutoff_s, lt_state.use_late_gate_above_20)
        temp_sl = bundle.curves.temp_rise[:, :width]
        arrival_mat, default_delay = _extract_arrival_info(cycle_input, width)

        anchor_valid = bool(bundle.cycles["anchor_valid"].iloc[0])
        anchor_reason = str(bundle.cycles["anchor_reason"].fillna("").iloc[0])
        ref_temp = float(bundle.cycles["p3b_pre_temp_at_t0_c"].iloc[0])
        if not anchor_valid:
            unsc_reason = f"anchor:{anchor_reason}" if anchor_reason else "anchor:invalid"
        elif not math.isfinite(ref_temp):
            unsc_reason = "missing_ref_temp"
        elif not np.any(bundle.curves.temp_obs_mask[0, :width]):
            unsc_reason = f"missing_temp_in_0_{lt_state.max_tau_s}"
        else:
            unsc_reason = "outside_p4a_unload_gate"

        lt_ref = ev_reg.selected_lt_ref
        z_lt = (temp_sl - lt_ref.mu[:width][None, :]) / lt_ref.scale[:width][None, :]
        lt_scorable = obs_mask & np.isfinite(z_lt)
        lt_any = bool(np.any(lt_scorable))

        st_ref: CurveReference | None = None
        if ref_mode == "dual_parallel":
            st_ref = _build_short_ref_from_queue(
                state.short_queue,
                restart_flag=ev_reg.restart_flag,
                stratify_by_restart=stratify_restart,
                min_short_cycles=lt_state.min_short_cycles,
                min_stratum_ref_n=lt_state.min_stratum_ref_n,
                min_tau_samples=lt_state.min_tau_samples,
                upper_quantile=lt_state.upper_quantile,
                quantile_method=lt_state.quantile_method,
                scale_floor=lt_state.scale_floor,
                width=width,
            )
            if st_ref is not None:
                z_st = (temp_sl - st_ref.mu[:width][None, :]) / st_ref.scale[:width][None, :]
                st_scorable = obs_mask & np.isfinite(z_st)
                st_map = {
                    int(round(float(taus[j]))): float(z_st[0, j])
                    for j in range(width)
                    if bool(st_scorable[0, j])
                }
            else:
                st_map = {}

            scores_df = build_per_time_score_frame_v2(
                cycle_input,
                state.config_id,
                "long_term",
                z_lt,
                lt_scorable,
                offsets_s=taus,
                stage="P4A",
                state_version=state.state_version,
                unscorable_reasons=[unsc_reason],
                timing_label="causal_online_p4a",
                fallback_used=False,
                support_n=float(lt_ref.n_cycles),
                is_applicable=True,
                arrival_delay_s=default_delay,
                arrival_times_matrix=arrival_mat,
                regime_state=ev_reg.regime_status,
                regime_hint=ev_reg.regime_hint,
                quarantine_recommended=(not lt_any),
            )
            st_aux_vals = [
                st_map.get(int(round(float(rt))), float("nan"))
                if bool(sc) and math.isfinite(float(rt))
                else float("nan")
                for sc, rt in zip(scores_df["scorable"], scores_df["rel_t0_s"], strict=True)
            ]
            st_aux_arr = np.asarray(st_aux_vals, dtype=np.float64)
            st_ok_arr = scores_df["scorable"].to_numpy(dtype=bool) & np.isfinite(st_aux_arr)
            scores_df["active_ref_mode"] = "dual_parallel"
            scores_df["long_term_aux_score"] = scores_df["raw_score"].to_numpy(dtype=np.float64)
            scores_df["short_term_aux_score"] = st_aux_arr
            scores_df["short_term_scorable"] = st_ok_arr
            scores_df["short_term_support_n"] = np.where(
                st_ok_arr,
                float(st_ref.n_cycles) if st_ref is not None else float("nan"),
                float("nan"),
            )
            active_mode = "dual_parallel"
        elif ref_mode == "short_term_sim":
            promoted = bool(state.diagnostics.get("promoted_to_short", False))
            prom_ref: CurveReference | None = state.diagnostics.get("promoted_short_ref")
            if promoted and isinstance(prom_ref, CurveReference):
                active_ref = prom_ref
                active_mode = "short_term_sim"
            else:
                active_ref = lt_ref
                active_mode = "long_term"

            z_prim = (temp_sl - active_ref.mu[:width][None, :]) / active_ref.scale[:width][None, :]
            prim_scorable = obs_mask & np.isfinite(z_prim)
            scores_df = build_per_time_score_frame_v2(
                cycle_input,
                state.config_id,
                "regime_primary",
                z_prim,
                prim_scorable,
                offsets_s=taus,
                stage="P4A",
                state_version=state.state_version,
                unscorable_reasons=[unsc_reason],
                timing_label="causal_online_p4a",
                fallback_used=False,
                support_n=float(active_ref.n_cycles),
                is_applicable=True,
                arrival_delay_s=default_delay,
                arrival_times_matrix=arrival_mat,
                regime_state=ev_reg.regime_status,
                regime_hint=ev_reg.regime_hint,
                quarantine_recommended=(not bool(np.any(prim_scorable))),
            )
            # Attach auxiliary uncalibrated audit scores without registering extra threshold branches.
            scores_df["active_ref_mode"] = active_mode
            if promoted and isinstance(prom_ref, CurveReference):
                lt_map = {
                    int(round(float(taus[j]))): float(z_lt[0, j])
                    for j in range(width)
                    if bool(lt_scorable[0, j])
                }
                scores_df["long_term_aux_score"] = [
                    lt_map.get(int(round(float(rt))), float("nan"))
                    if bool(sc) and math.isfinite(float(rt))
                    else float("nan")
                    for sc, rt in zip(scores_df["scorable"], scores_df["rel_t0_s"], strict=True)
                ]
                scores_df["short_term_aux_score"] = scores_df["raw_score"].to_numpy(dtype=np.float64)
            else:
                scores_df["long_term_aux_score"] = scores_df["raw_score"].to_numpy(dtype=np.float64)
                scores_df["short_term_aux_score"] = float("nan")
        else:
            active_mode = "long_term"
            scores_df = build_per_time_score_frame_v2(
                cycle_input,
                state.config_id,
                "long_term",
                z_lt,
                lt_scorable,
                offsets_s=taus,
                stage="P4A",
                state_version=state.state_version,
                unscorable_reasons=[unsc_reason],
                timing_label="causal_online_p4a",
                fallback_used=False,
                support_n=float(lt_ref.n_cycles),
                is_applicable=True,
                arrival_delay_s=default_delay,
                arrival_times_matrix=arrival_mat,
                regime_state=ev_reg.regime_status,
                regime_hint=ev_reg.regime_hint,
                quarantine_recommended=(not lt_any),
            )

        meta = RegimeCycleMeta(
            machine=cycle_input.machine,
            cycle_idx=cid,
            config_id=state.config_id,
            regime_status=ev_reg.regime_status,
            regime_hint=ev_reg.regime_hint,
            active_ref_mode=active_mode,
            deviating_metrics=ev_reg.deviating_metrics,
            n_deviating_metrics=len(ev_reg.deviating_metrics),
            recent_deviations_in_5=ev_reg.recent_deviations_in_5,
            short_queue_len=len(state.short_queue),
            state_version=state.state_version,
            reason=ev_reg.reason,
        )
        return scores_df, meta

    def update_after_cycle(
        self,
        state: RegimeModelState,
        cycle_input: ReplayInputV2,
        cycle_decision: CycleDecisionV2,
        *,
        visible_feedback_y: int | None = None,
    ) -> tuple[RegimeModelState, RegimeUpdateRecord]:
        """Update short-term queue, shift promotion, and rollback strictly after scoring."""
        if cycle_input.n_cycles != 1:
            raise ValueError(f"update_after_cycle requires single-cycle ReplayInputV2, got {cycle_input.n_cycles}")
        if len(cycle_decision.cycle_idx) != 1:
            raise ValueError(f"cycle_decision must have length 1, got {len(cycle_decision.cycle_idx)}")

        cid = int(cycle_input.cycles["cycle_idx"].iloc[0])
        dec_cid = int(cycle_decision.cycle_idx[0])
        if cid != dec_cid:
            raise ValueError(f"cycle_input cycle_idx {cid} != cycle_decision cycle_idx {dec_cid}")

        if not state.applicable or not isinstance(state.long_term_state, LongTermReferenceState):
            new_state = RegimeModelState(
                machine=state.machine,
                config_id=state.config_id,
                applicable=False,
                status=state.status,
                reason=state.reason,
                state_version=state.state_version,
                long_term_state=state.long_term_state,
                short_queue=list(state.short_queue),
                recent_deviation_flags=list(state.recent_deviation_flags),
                step_count=state.step_count + 1,
                diagnostics=dict(state.diagnostics),
            )
            return new_state, RegimeUpdateRecord(
                cycle_idx=cid,
                action="skipped_unapplicable",
                admitted_to_short=False,
                short_queue_len_after=len(new_state.short_queue),
                state_version_after=new_state.state_version,
                reason=state.reason or "not_applicable",
            )

        lt_state = state.long_term_state
        rcfg = self.cfg["regime"]
        fb_cfg = self.cfg["feedback_and_promotion"]

        ref_mode = str(state.diagnostics.get("ref_mode", "dual_parallel"))
        short_w = int(state.diagnostics.get("short_window_w", rcfg["short_window_w"]))
        quarantine_alarms = bool(state.diagnostics.get("quarantine_alarms", fb_cfg["quarantine_alarms"]))
        quarantine_unscorable = bool(state.diagnostics.get("quarantine_unscorable", fb_cfg["quarantine_unscorable"]))
        allow_unconfirmed_promote = bool(state.diagnostics.get("allow_unconfirmed_promote", False))
        stratify_restart = bool(state.diagnostics.get("stratify_by_restart", True))

        cand_win = int(rcfg["candidate_window_n"])
        cand_min = int(rcfg["candidate_min_deviating_cycles"])
        min_confirm_n = int(fb_cfg["min_confirmed_shift_normal_n"])
        rb_normal_streak_req = int(fb_cfg["rollback_normal_streak"])
        rb_alarm_win = int(fb_cfg["rollback_alarm_window_m"])
        rb_alarm_burst_k = int(fb_cfg["rollback_alarm_burst_k"])
        rb_missed_fb = bool(fb_cfg.get("rollback_on_missed_feedback_leak", True))

        ev_reg = _evaluate_cycle_regime(
            cycle_input,
            state,
            lt_state,
            self.cfg,
            stratify_by_restart=stratify_restart,
        )

        scorable = bool(cycle_decision.scorable[0])
        alarm = bool(cycle_decision.alarm[0])
        unsc_reason = str(cycle_decision.unscorable_reason[0])

        new_short_queue = list(state.short_queue)
        new_post_shift_queue = list(state.diagnostics.get("post_shift_confirmed_queue", []))
        new_recent_flags = list(ev_reg.recent_flags_including_cur)

        promoted = bool(state.diagnostics.get("promoted_to_short", False))
        promoted_ref: CurveReference | None = state.diagnostics.get("promoted_short_ref")
        cand_shift_seen = bool(state.diagnostics.get("candidate_shift_seen", False)) or (
            ev_reg.recent_deviations_in_5 >= cand_min
        )
        ref_gen = int(state.diagnostics.get("ref_generation", 0))
        rb_count = int(state.diagnostics.get("rollback_count", 0))
        rb_history = list(state.diagnostics.get("rollback_history", []))
        prom_history = list(state.diagnostics.get("promotion_history", []))
        normal_streak = int(state.diagnostics.get("normal_bounds_streak", 0))
        if not ev_reg.is_deviating and not ev_reg.evidence_missing:
            normal_streak += 1
        else:
            normal_streak = 0

        recent_alarms = list(state.diagnostics.get("recent_alarm_flags", []))
        if scorable and promoted:
            recent_alarms = (recent_alarms + [alarm])[-rb_alarm_win:]

        admitted_cnt = int(state.diagnostics.get("admitted_count", 0))
        q_alarm_cnt = int(state.diagnostics.get("quarantined_alarm_count", 0))
        q_unsc_cnt = int(state.diagnostics.get("quarantined_unscorable_count", 0))
        q_fb_cnt = int(state.diagnostics.get("quarantined_feedback_count", 0))

        bundle = cycle_input.bundle
        width = min(lt_state.width, bundle.curves.temp_rise.shape[1])
        obs_mask = _active_p4a_obs_mask(bundle, width, lt_state.early_cutoff_s, lt_state.use_late_gate_above_20)
        vmask = obs_mask[0].copy()
        trow = np.where(vmask, bundle.curves.temp_rise[0, :width], np.nan)
        day_i = int(bundle.cycles["day"].iloc[0]) if "day" in bundle.cycles.columns else -1
        rec_obj = ShortQueueRecord(
            cycle_idx=cid,
            day=day_i,
            restart_flag=ev_reg.restart_flag,
            p4a_temp_rise=trow,
            p4a_valid_mask=vmask,
            is_deviating_regime=ev_reg.is_deviating,
            recipe_version=ev_reg.recipe_version,
            feedback_confirmed_normal=(visible_feedback_y == 0),
            alarm_at_score_time=alarm,
        )

        # Keep bounded pending records so delayed feedback can reconcile cycles later.
        pending_records = dict(state.diagnostics.get("pending_records", {}))
        if visible_feedback_y is None and ref_mode in ("dual_parallel", "short_term_sim"):
            pending_records[cid] = rec_obj
            if len(pending_records) > max(short_w * 4, 1000):
                oldest_cid = next(iter(pending_records))
                pending_records.pop(oldest_cid, None)

        admitted = False
        action = "skipped_unapplicable"
        reason = ""

        if visible_feedback_y is not None and int(visible_feedback_y) != 0:
            action = "quarantined_feedback"
            reason = f"feedback_y_{int(visible_feedback_y)}"
            q_fb_cnt += 1
        elif (not scorable or not bool(np.any(vmask))) and quarantine_unscorable:
            action = "quarantined_unscorable"
            reason = unsc_reason or "unscorable_cycle"
            q_unsc_cnt += 1
        elif alarm and quarantine_alarms and visible_feedback_y is None:
            action = "quarantined_alarm"
            reason = "suspected_leak_alarm_quarantined"
            q_alarm_cnt += 1
        elif ref_mode == "long_term":
            action = "skipped_unapplicable"
            reason = "long_term_fixed_only"
        else:
            if short_w > 0:
                new_short_queue.append(rec_obj)
                if len(new_short_queue) > short_w:
                    new_short_queue = new_short_queue[-short_w:]
            admitted = True
            admitted_cnt += 1
            action = "admitted_short"
            if visible_feedback_y == 0:
                reason = "admitted_feedback_normal"
            elif alarm and not quarantine_alarms:
                reason = "admitted_unquarantined_ctrl"
            else:
                reason = "admitted_normal_scorable"

            if ref_mode == "short_term_sim":
                in_shift_or_dev = ev_reg.is_deviating or cand_shift_seen or promoted
                if in_shift_or_dev and (visible_feedback_y == 0 or allow_unconfirmed_promote):
                    new_post_shift_queue.append(rec_obj)
                    if len(new_post_shift_queue) > max(1, short_w):
                        new_post_shift_queue = new_post_shift_queue[-max(1, short_w) :]

        # Clear transient deviation buffer if regime stays stably within original bounds before promotion.
        if ref_mode == "short_term_sim" and not promoted and normal_streak >= cand_win:
            cand_shift_seen = False
            new_post_shift_queue = []

        # Promotion and rollback transitions for short_term_sim.
        if ref_mode == "short_term_sim":
            if allow_unconfirmed_promote:
                # Pollution stress control updates active short reference directly from unquarantined short_queue.
                promoted = True
                promoted_ref = _build_short_ref_from_queue(
                    new_short_queue,
                    restart_flag=0.0,
                    stratify_by_restart=False,
                    min_short_cycles=lt_state.min_short_cycles,
                    min_stratum_ref_n=lt_state.min_stratum_ref_n,
                    min_tau_samples=lt_state.min_tau_samples,
                    upper_quantile=lt_state.upper_quantile,
                    quantile_method=lt_state.quantile_method,
                    scale_floor=lt_state.scale_floor,
                    width=lt_state.width,
                )
            elif promoted:
                rb_reason: str | None = None
                if normal_streak >= rb_normal_streak_req:
                    rb_reason = f"regime_returned_normal_streak_{normal_streak}"
                elif rb_missed_fb and visible_feedback_y == 1 and not alarm:
                    rb_reason = "missed_feedback_confirmed_leak"
                elif len(recent_alarms) >= rb_alarm_win and sum(1 for a in recent_alarms if a) >= rb_alarm_burst_k:
                    rb_reason = f"short_term_alarm_burst_{sum(1 for a in recent_alarms if a)}_of_{len(recent_alarms)}"

                if rb_reason is not None:
                    promoted = False
                    promoted_ref = None
                    new_post_shift_queue = []
                    cand_shift_seen = False
                    recent_alarms = []
                    rb_count += 1
                    rb_history.append(
                        {
                            "cycle_idx": cid,
                            "reason": rb_reason,
                            "ref_generation_before": ref_gen,
                        }
                    )
                    action = "rollback_to_long"
                    reason = rb_reason
                elif admitted and new_post_shift_queue:
                    promoted_ref = _build_short_ref_from_queue(
                        new_post_shift_queue,
                        restart_flag=0.0,
                        stratify_by_restart=False,
                        min_short_cycles=min(lt_state.min_short_cycles, min_confirm_n),
                        min_stratum_ref_n=lt_state.min_stratum_ref_n,
                        min_tau_samples=lt_state.min_tau_samples,
                        upper_quantile=lt_state.upper_quantile,
                        quantile_method=lt_state.quantile_method,
                        scale_floor=lt_state.scale_floor,
                        width=lt_state.width,
                    )
            else:
                confirmed_n = sum(
                    1
                    for rec in new_post_shift_queue
                    if rec.feedback_confirmed_normal
                )
                shift_ok = cand_shift_seen or (ev_reg.recent_deviations_in_5 >= cand_min)
                if shift_ok and confirmed_n >= min_confirm_n:
                    cand_ref = _build_short_ref_from_queue(
                        new_post_shift_queue,
                        restart_flag=0.0,
                        stratify_by_restart=False,
                        min_short_cycles=min(lt_state.min_short_cycles, min_confirm_n),
                        min_stratum_ref_n=lt_state.min_stratum_ref_n,
                        min_tau_samples=lt_state.min_tau_samples,
                        upper_quantile=lt_state.upper_quantile,
                        quantile_method=lt_state.quantile_method,
                        scale_floor=lt_state.scale_floor,
                        width=lt_state.width,
                    )
                    if cand_ref is not None:
                        promoted = True
                        promoted_ref = cand_ref
                        ref_gen += 1
                        recent_alarms = []
                        prom_history.append(
                            {
                                "cycle_idx": cid,
                                "ref_generation": ref_gen,
                                "confirmed_n": confirmed_n,
                                "unconfirmed_ctrl": False,
                            }
                        )

        active_after = (
            "dual_parallel"
            if ref_mode == "dual_parallel"
            else ("short_term_sim" if (ref_mode == "short_term_sim" and promoted) else "long_term")
        )
        new_sv = _format_state_version(
            state.config_id,
            active_after,
            lt_state.global_ref.n_cycles,
            len(new_short_queue),
            admitted_cnt,
            ref_gen,
            rb_count,
        )

        new_diag = dict(state.diagnostics)
        new_diag.update(
            {
                "post_shift_confirmed_queue": new_post_shift_queue,
                "promoted_to_short": promoted,
                "promoted_short_ref": promoted_ref,
                "candidate_shift_seen": cand_shift_seen,
                "ref_generation": ref_gen,
                "rollback_count": rb_count,
                "rollback_history": rb_history,
                "promotion_history": prom_history,
                "normal_bounds_streak": normal_streak,
                "recent_alarm_flags": recent_alarms,
                "admitted_count": admitted_cnt,
                "quarantined_alarm_count": q_alarm_cnt,
                "quarantined_unscorable_count": q_unsc_cnt,
                "quarantined_feedback_count": q_fb_cnt,
                "pending_records": pending_records,
            }
        )

        new_state = RegimeModelState(
            machine=state.machine,
            config_id=state.config_id,
            applicable=True,
            status=state.status,
            reason=state.reason,
            state_version=new_sv,
            long_term_state=lt_state,
            short_queue=new_short_queue,
            recent_deviation_flags=new_recent_flags,
            step_count=state.step_count + 1,
            diagnostics=new_diag,
        )
        upd = RegimeUpdateRecord(
            cycle_idx=cid,
            action=action,
            admitted_to_short=admitted,
            short_queue_len_after=len(new_short_queue),
            state_version_after=new_sv,
            reason=reason,
        )
        return new_state, upd

    def release_delayed_feedback(
        self,
        state: RegimeModelState,
        feedback_by_cycle: Mapping[int, int],
        *,
        current_cycle_idx: int = -1,
    ) -> tuple[RegimeModelState, list[RegimeUpdateRecord]]:
        """Reconcile previously scored pending cycles when delayed quality feedback arrives."""
        if not state.applicable or not isinstance(state.long_term_state, LongTermReferenceState):
            return state, []

        lt_state = state.long_term_state
        rcfg = self.cfg["regime"]
        fb_cfg = self.cfg["feedback_and_promotion"]
        ref_mode = str(state.diagnostics.get("ref_mode", "dual_parallel"))
        short_w = int(state.diagnostics.get("short_window_w", rcfg["short_window_w"]))
        min_confirm_n = int(fb_cfg["min_confirmed_shift_normal_n"])
        allow_unconfirmed_promote = bool(state.diagnostics.get("allow_unconfirmed_promote", False))
        rb_missed_fb = bool(fb_cfg.get("rollback_on_missed_feedback_leak", True))

        pending = dict(state.diagnostics.get("pending_records", {}))
        new_short_queue = list(state.short_queue)
        new_post_shift_queue = list(state.diagnostics.get("post_shift_confirmed_queue", []))
        promoted = bool(state.diagnostics.get("promoted_to_short", False))
        promoted_ref: CurveReference | None = state.diagnostics.get("promoted_short_ref")
        cand_shift_seen = bool(state.diagnostics.get("candidate_shift_seen", False))
        ref_gen = int(state.diagnostics.get("ref_generation", 0))
        rb_count = int(state.diagnostics.get("rollback_count", 0))
        rb_history = list(state.diagnostics.get("rollback_history", []))
        prom_history = list(state.diagnostics.get("promotion_history", []))
        admitted_cnt = int(state.diagnostics.get("admitted_count", 0))
        q_fb_cnt = int(state.diagnostics.get("quarantined_feedback_count", 0))

        existing_short_cids = {r.cycle_idx for r in new_short_queue}
        existing_post_cids = {r.cycle_idx for r in new_post_shift_queue}
        records: list[RegimeUpdateRecord] = []

        for cid in sorted(list(pending.keys())):
            if cid not in feedback_by_cycle:
                continue
            rec = pending.pop(cid)
            y_val = int(feedback_by_cycle[cid])
            if y_val != 0:
                q_fb_cnt += 1
                new_short_queue = [r for r in new_short_queue if r.cycle_idx != cid]
                new_post_shift_queue = [r for r in new_post_shift_queue if r.cycle_idx != cid]
                act = "quarantined_feedback"
                rsn = f"delayed_feedback_y_{y_val}"
                if promoted and rb_missed_fb and y_val == 1 and not rec.alarm_at_score_time:
                    promoted = False
                    promoted_ref = None
                    new_post_shift_queue = []
                    cand_shift_seen = False
                    rb_count += 1
                    rb_history.append(
                        {
                            "cycle_idx": current_cycle_idx if current_cycle_idx >= 0 else cid,
                            "reason": "delayed_missed_feedback_leak",
                            "ref_generation_before": ref_gen,
                        }
                    )
                    act = "rollback_to_long"
                    rsn = "delayed_missed_feedback_leak"
                records.append(
                    RegimeUpdateRecord(
                        cycle_idx=cid,
                        action=act,
                        admitted_to_short=False,
                        short_queue_len_after=len(new_short_queue),
                        state_version_after=state.state_version,
                        reason=rsn,
                    )
                )
                continue

            confirmed_rec = ShortQueueRecord(
                cycle_idx=rec.cycle_idx,
                day=rec.day,
                restart_flag=rec.restart_flag,
                p4a_temp_rise=rec.p4a_temp_rise,
                p4a_valid_mask=rec.p4a_valid_mask,
                is_deviating_regime=rec.is_deviating_regime,
                recipe_version=rec.recipe_version,
                feedback_confirmed_normal=True,
                alarm_at_score_time=rec.alarm_at_score_time,
            )
            if short_w > 0 and cid not in existing_short_cids and bool(np.any(rec.p4a_valid_mask)):
                new_short_queue.append(confirmed_rec)
                if len(new_short_queue) > short_w:
                    new_short_queue = new_short_queue[-short_w:]
                existing_short_cids.add(cid)
                admitted_cnt += 1

            if (
                ref_mode == "short_term_sim"
                and (rec.is_deviating_regime or cand_shift_seen or promoted)
                and cid not in existing_post_cids
                and bool(np.any(rec.p4a_valid_mask))
            ):
                new_post_shift_queue.append(confirmed_rec)
                if len(new_post_shift_queue) > max(1, short_w):
                    new_post_shift_queue = new_post_shift_queue[-max(1, short_w) :]
                existing_post_cids.add(cid)

            records.append(
                RegimeUpdateRecord(
                    cycle_idx=cid,
                    action="admitted_short",
                    admitted_to_short=True,
                    short_queue_len_after=len(new_short_queue),
                    state_version_after=state.state_version,
                    reason="delayed_feedback_confirmed_normal",
                )
            )

        if ref_mode == "short_term_sim" and new_post_shift_queue:
            confirmed_n = sum(
                1
                for r in new_post_shift_queue
                if r.feedback_confirmed_normal or allow_unconfirmed_promote
            )
            if not promoted and cand_shift_seen and confirmed_n >= min_confirm_n:
                cand_ref = _build_short_ref_from_queue(
                    new_post_shift_queue,
                    restart_flag=0.0,
                    stratify_by_restart=False,
                    min_short_cycles=min(lt_state.min_short_cycles, min_confirm_n),
                    min_stratum_ref_n=lt_state.min_stratum_ref_n,
                    min_tau_samples=lt_state.min_tau_samples,
                    upper_quantile=lt_state.upper_quantile,
                    quantile_method=lt_state.quantile_method,
                    scale_floor=lt_state.scale_floor,
                    width=lt_state.width,
                )
                if cand_ref is not None:
                    promoted = True
                    promoted_ref = cand_ref
                    ref_gen += 1
                    prom_history.append(
                        {
                            "cycle_idx": current_cycle_idx,
                            "ref_generation": ref_gen,
                            "confirmed_n": confirmed_n,
                            "via_delayed_feedback": True,
                        }
                    )
            elif promoted:
                promoted_ref = _build_short_ref_from_queue(
                    new_post_shift_queue,
                    restart_flag=0.0,
                    stratify_by_restart=False,
                    min_short_cycles=min(lt_state.min_short_cycles, min_confirm_n),
                    min_stratum_ref_n=lt_state.min_stratum_ref_n,
                    min_tau_samples=lt_state.min_tau_samples,
                    upper_quantile=lt_state.upper_quantile,
                    quantile_method=lt_state.quantile_method,
                    scale_floor=lt_state.scale_floor,
                    width=lt_state.width,
                )

        active_after = (
            "dual_parallel"
            if ref_mode == "dual_parallel"
            else ("short_term_sim" if (ref_mode == "short_term_sim" and promoted) else "long_term")
        )
        new_sv = _format_state_version(
            state.config_id,
            active_after,
            lt_state.global_ref.n_cycles,
            len(new_short_queue),
            admitted_cnt,
            ref_gen,
            rb_count,
        )
        new_diag = dict(state.diagnostics)
        new_diag.update(
            {
                "post_shift_confirmed_queue": new_post_shift_queue,
                "promoted_to_short": promoted,
                "promoted_short_ref": promoted_ref,
                "candidate_shift_seen": cand_shift_seen,
                "ref_generation": ref_gen,
                "rollback_count": rb_count,
                "rollback_history": rb_history,
                "promotion_history": prom_history,
                "admitted_count": admitted_cnt,
                "quarantined_feedback_count": q_fb_cnt,
                "pending_records": pending,
            }
        )
        new_state = RegimeModelState(
            machine=state.machine,
            config_id=state.config_id,
            applicable=state.applicable,
            status=state.status,
            reason=state.reason,
            state_version=new_sv,
            long_term_state=lt_state,
            short_queue=new_short_queue,
            recent_deviation_flags=list(state.recent_deviation_flags),
            step_count=state.step_count,
            diagnostics=new_diag,
        )
        return new_state, records


def make_model(cfg: Mapping[str, Any] | Path | str | None = None) -> StreamingRegimeV2Model:
    """Factory consistent with v2 route modules."""
    return StreamingRegimeV2Model(cfg=cfg)


# ---------------------------------------------------------------------------
# Audit Helpers: Three Feedback Modes, Shift Initial Phase, & Pollution Test
# ---------------------------------------------------------------------------


def _inject_consecutive_leak_cycles(
    base_input: ReplayInputV2,
    k_leaks: int,
    *,
    temp_rise_c: float = 12.0,
    start_cycle_id: int = 900000,
) -> ReplayInputV2:
    """Create a synthetic label-free ReplayInputV2 of k consecutive high-temp-rise cycles."""
    valid_rows = np.flatnonzero(base_input.cycles["anchor_valid"].to_numpy(dtype=bool))
    if valid_rows.size == 0:
        raise ValueError("base_input must contain at least one valid anchored cycle for leak injection")
    tmpl_pos = int(valid_rows[0])
    idx_arr = np.full(int(k_leaks), tmpl_pos, dtype=np.int64)
    inj_bundle = base_input.bundle.subset(idx_arr, split_role="eval", fold_id=base_input.fold_id)

    df = inj_bundle.cycles.copy()
    new_cids = start_cycle_id + np.arange(int(k_leaks), dtype=np.int64)
    df["cycle_idx"] = new_cids
    base_start = int(base_input.cycles["start_sec"].max()) + 1000
    df["start_sec"] = base_start + np.arange(int(k_leaks), dtype=np.int64) * 920
    df["anchor_sec"] = df["start_sec"].to_numpy(dtype=np.float64) + 600.0
    if "day" in df.columns:
        df["day"] = int(base_input.cycles["day"].max()) + 1

    curves = inj_bundle.curves
    curves.temp_rise[:, :21] = float(temp_rise_c)
    curves.temp_obs_mask[:, :21] = True
    curves.temp_fresh_mask[:, :21] = True
    curves.before_unload_mask[:, :21] = True
    curves.running_max_temp_rise[:] = np.nan
    for j in range(curves.temp_rise.shape[1]):
        if j <= 20:
            curves.running_max_temp_rise[:, j] = float(temp_rise_c)

    new_bundle = JointInputBundle(
        machine=inj_bundle.machine,
        split_role="eval",
        fold_id=base_input.fold_id,
        cycles=df,
        curves=curves,
        fit_ref=inj_bundle.fit_ref,
        rel_t0_cutoff=base_input.rel_t0_cutoff,
    )
    return ReplayInputV2(
        machine=base_input.machine,
        split_role="eval",
        fold_id=base_input.fold_id,
        bundle=new_bundle,
        observations=None,
        arrival_time_mode=base_input.arrival_time_mode,
        arrival_time_is_simulated=base_input.arrival_time_is_simulated,
    )


def run_contamination_audit(
    fit_input: ReplayInputV2,
    cal_input: ReplayInputV2,
    eval_prefix_input: ReplayInputV2,
    core_cfg: Mapping[str, Any],
    *,
    model: StreamingRegimeV2Model | None = None,
    config_ids: Sequence[str] | None = None,
    leak_counts: Sequence[int] | None = None,
    inject_temp_rise_c: float | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Audit whether consecutive leaks (1, 5, 6, 10) are quarantined vs absorbed."""
    use_model = make_model() if model is None else model
    audit_cfg = use_model.cfg.get("contamination_audit", {})
    counts = [int(k) for k in (leak_counts or audit_cfg.get("inject_consecutive_leaks", [1, 5, 6, 10]))]
    rise_c = float(inject_temp_rise_c if inject_temp_rise_c is not None else audit_cfg.get("inject_temp_rise_c", 12.0))
    cfg_map = {c.config_id: c for c in use_model.list_configs()}
    sel_ids = list(config_ids) if config_ids is not None else [
        "E4_long_term_fixed",
        "E4_dual_parallel_w200",
        "E4_short_term_sim_w200",
        "E4_short_term_unquarantined_ctrl",
    ]

    from capsule_leak_pred.evaluation.replay_v2 import (
        FixedThresholdPolicy,
        aggregate_cycle_decisions_v2,
        calibrate_joint_scores_v2,
        compute_whole_cycle_max_scores_v2,
    )

    rows: list[dict[str, Any]] = []
    for cid in sel_ids:
        c_spec = cfg_map[cid]
        # Fit and calibrate once per configuration; eval streams differ only by injected leaks.
        r_state0 = use_model.fit_long_term(fit_input, c_spec, seed=seed)
        tr_frames = [
            use_model.score_cycle(fit_input.subset(np.array([i], dtype=np.int64), split_role="fit"), r_state0)[0]
            for i in range(fit_input.n_cycles)
        ]
        cal_frames = [
            use_model.score_cycle(cal_input.subset(np.array([i], dtype=np.int64), split_role="cal"), r_state0)[0]
            for i in range(cal_input.n_cycles)
        ]
        train_sc = pd.concat(tr_frames, ignore_index=True)
        cal_sc = pd.concat(cal_frames, ignore_index=True)
        cal_state = calibrate_joint_scores_v2(
            train_sc,
            cal_sc,
            fit_input,
            cal_input,
            c_spec,
            core_cfg,
            fit_applicable=r_state0.applicable,
        )
        cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_input, cal_state.branch_scales)
        tr_max = compute_whole_cycle_max_scores_v2(train_sc, fit_input, cal_state.branch_scales)
        hist_init = np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])
        t_pol = FixedThresholdPolicy()
        t_spec = t_pol.list_policies()[0]
        t_state0 = t_pol.init_state(
            eval_prefix_input.machine,
            c_spec.config_id,
            cal_max,
            hist_init,
            cal_state.version_key,
            t_spec,
        )

        for k in counts:
            inj_in = _inject_consecutive_leak_cycles(
                eval_prefix_input,
                k,
                temp_rise_c=rise_c,
                start_cycle_id=900000 + k * 100,
            )
            pre_b = eval_prefix_input.bundle
            inj_b = inj_in.bundle
            comb_df = pd.concat([pre_b.cycles, inj_b.cycles], ignore_index=True)
            pre_c = pre_b.curves
            inj_c = inj_b.curves
            comb_curves = type(pre_c)(
                p4a_offsets_s=pre_c.p4a_offsets_s.copy(),
                pre_offsets_s=pre_c.pre_offsets_s.copy(),
                temp_rise=np.vstack([pre_c.temp_rise, inj_c.temp_rise]),
                temp_raw=np.vstack([pre_c.temp_raw, inj_c.temp_raw]),
                traj_dev=np.vstack([pre_c.traj_dev, inj_c.traj_dev]),
                pprog_dev=np.vstack([pre_c.pprog_dev, inj_c.pprog_dev]),
                running_max_temp_rise=np.vstack([pre_c.running_max_temp_rise, inj_c.running_max_temp_rise]),
                running_max_traj_dev=np.vstack([pre_c.running_max_traj_dev, inj_c.running_max_traj_dev]),
                pressure=np.vstack([pre_c.pressure, inj_c.pressure]),
                pressure_norm=np.vstack([pre_c.pressure_norm, inj_c.pressure_norm]),
                pressure_progress=np.vstack([pre_c.pressure_progress, inj_c.pressure_progress]),
                press_pos_dev_signed=np.vstack([pre_c.press_pos_dev_signed, inj_c.press_pos_dev_signed]),
                press_pos_dev_abs=np.vstack([pre_c.press_pos_dev_abs, inj_c.press_pos_dev_abs]),
                valve=np.vstack([pre_c.valve, inj_c.valve]),
                valve_pprog_dev_signed=np.vstack([pre_c.valve_pprog_dev_signed, inj_c.valve_pprog_dev_signed]),
                valve_pprog_dev_abs=np.vstack([pre_c.valve_pprog_dev_abs, inj_c.valve_pprog_dev_abs]),
                valve_comp_resid=np.vstack([pre_c.valve_comp_resid, inj_c.valve_comp_resid]),
                temp_obs_mask=np.vstack([pre_c.temp_obs_mask, inj_c.temp_obs_mask]),
                temp_fresh_mask=np.vstack([pre_c.temp_fresh_mask, inj_c.temp_fresh_mask]),
                pressure_obs_mask=np.vstack([pre_c.pressure_obs_mask, inj_c.pressure_obs_mask]),
                pressure_fresh_mask=np.vstack([pre_c.pressure_fresh_mask, inj_c.pressure_fresh_mask]),
                valve_obs_mask=np.vstack([pre_c.valve_obs_mask, inj_c.valve_obs_mask]),
                before_unload_mask=np.vstack([pre_c.before_unload_mask, inj_c.before_unload_mask]),
                late_gate_ok_mask=np.vstack([pre_c.late_gate_ok_mask, inj_c.late_gate_ok_mask]),
                decision_change_mask=np.vstack([pre_c.decision_change_mask, inj_c.decision_change_mask]),
                pre_temp_rise=np.vstack([pre_c.pre_temp_rise, inj_c.pre_temp_rise]),
                pre_temp_raw=np.vstack([pre_c.pre_temp_raw, inj_c.pre_temp_raw]),
                pre_pressure=np.vstack([pre_c.pre_pressure, inj_c.pre_pressure]),
                pre_pressure_norm=np.vstack([pre_c.pre_pressure_norm, inj_c.pre_pressure_norm]),
                pre_temp_obs_mask=np.vstack([pre_c.pre_temp_obs_mask, inj_c.pre_temp_obs_mask]),
                pre_temp_fresh_mask=np.vstack([pre_c.pre_temp_fresh_mask, inj_c.pre_temp_fresh_mask]),
                pre_pressure_obs_mask=np.vstack([pre_c.pre_pressure_obs_mask, inj_c.pre_pressure_obs_mask]),
            )
            comb_bundle = JointInputBundle(
                machine=pre_b.machine,
                split_role="eval",
                fold_id=eval_prefix_input.fold_id,
                cycles=comb_df,
                curves=comb_curves,
                fit_ref=pre_b.fit_ref,
            )
            comb_eval = ReplayInputV2(
                machine=eval_prefix_input.machine,
                split_role="eval",
                fold_id=eval_prefix_input.fold_id,
                bundle=comb_bundle,
                observations=None,
            )

            r_state = r_state0
            t_state = t_state0
            inj_cids = set(inj_b.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist())
            inj_alarms: list[bool] = []
            inj_scores_list: list[float] = []
            inj_short_aux_list: list[float] = []
            admitted_leak_n = 0
            quarantined_leak_n = 0

            for i in range(comb_eval.n_cycles):
                one_ev = comb_eval.subset(np.array([i], dtype=np.int64), split_role="eval")
                c_idx = int(one_ev.cycles["cycle_idx"].iloc[0])
                td = t_pol.get_threshold(t_state)
                sc_df, r_meta = use_model.score_cycle(one_ev, r_state)
                validate_per_time_scores_v2(sc_df, one_ev, c_spec)
                one_dec = aggregate_cycle_decisions_v2(
                    sc_df,
                    one_ev,
                    cal_state,
                    thresholds_by_cycle=np.array([td.threshold], dtype=np.float64),
                    state_versions_by_cycle=np.array([f"{td.state_version}|{r_meta.state_version}"], dtype=object),
                )
                r_state, r_upd = use_model.update_after_cycle(r_state, one_ev, one_dec, visible_feedback_y=None)
                t_state = t_pol.update(
                    t_state,
                    float(one_dec.max_score[0]),
                    bool(one_dec.scorable[0]),
                    bool(one_dec.alarm[0]),
                    cycle_idx=c_idx,
                )
                if c_idx in inj_cids:
                    inj_alarms.append(bool(one_dec.alarm[0]))
                    inj_scores_list.append(float(one_dec.max_score[0]))
                    if "short_term_aux_score" in sc_df.columns:
                        aux_arr = sc_df["short_term_aux_score"].to_numpy(dtype=np.float64)
                        fin_aux = aux_arr[np.isfinite(aux_arr)]
                        inj_short_aux_list.append(float(np.max(fin_aux)) if fin_aux.size > 0 else float("nan"))
                    if r_upd.admitted_to_short:
                        admitted_leak_n += 1
                    if r_upd.action == "quarantined_alarm":
                        quarantined_leak_n += 1

            detected_n = int(sum(1 for a in inj_alarms if a))
            absorbed_n = int(k - detected_n)
            first_score = float(inj_scores_list[0]) if inj_scores_list else float("nan")
            last_score = float(inj_scores_list[-1]) if inj_scores_list else float("nan")
            first_short_aux = float(inj_short_aux_list[0]) if inj_short_aux_list else float("nan")
            last_short_aux = float(inj_short_aux_list[-1]) if inj_short_aux_list else float("nan")
            short_med_after = (
                float(np.mean([float(np.nanmedian(r.p4a_temp_rise)) for r in r_state.short_queue]))
                if r_state.short_queue
                else float("nan")
            )

            rows.append(
                {
                    "config_id": cid,
                    "control_only": bool(c_spec.params.get("control_only", False)),
                    "k_consecutive_leaks": int(k),
                    "detected_n": detected_n,
                    "absorbed_n": absorbed_n,
                    "admitted_leak_n": admitted_leak_n,
                    "quarantined_leak_n": quarantined_leak_n,
                    "first_leak_score": first_score,
                    "last_leak_score": last_score,
                    "score_decay": first_score - last_score if math.isfinite(first_score) and math.isfinite(last_score) else float("nan"),
                    "first_short_aux_score": first_short_aux,
                    "last_short_aux_score": last_short_aux,
                    "short_aux_score_decay": (
                        first_short_aux - last_short_aux
                        if math.isfinite(first_short_aux) and math.isfinite(last_short_aux)
                        else float("nan")
                    ),
                    "short_queue_len_after": len(r_state.short_queue),
                    "short_queue_mean_temp_after": short_med_after,
                    "non_absorption_passed": bool(absorbed_n == 0 and admitted_leak_n == 0),
                }
            )
    return pd.DataFrame(rows)


def evaluate_feedback_modes_audit(
    fit_input: ReplayInputV2,
    cal_input: ReplayInputV2,
    eval_input: ReplayInputV2,
    y_eval: np.ndarray,
    core_cfg: Mapping[str, Any],
    *,
    model: StreamingRegimeV2Model | None = None,
    config_id: str = "E4_short_term_sim_w200",
    shift_start_pos: int | None = None,
    delay_days: int = 7,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare label-free main, immediate feedback, and delayed-7d feedback on one config."""
    use_model = make_model() if model is None else model
    cfg_map = {c.config_id: c for c in use_model.list_configs()}
    c_spec = cfg_map[config_id]
    eval_cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    eval_days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    y_arr = np.asarray(y_eval, dtype=np.int64)
    if y_arr.shape != (eval_input.n_cycles,):
        raise ValueError(f"y_eval shape {y_arr.shape} != ({eval_input.n_cycles},)")

    # 1. Label-free main mode (visible_feedback_y=None everywhere).
    res_lf = run_online_replay_v2(
        fit_input, cal_input, eval_input, use_model, c_spec, core_cfg,
        with_fallback=False, seed=seed, visible_feedback_by_cycle=None,
    )
    # 2. Immediate feedback mode.
    imm_map = {int(c): int(yv) for c, yv in zip(eval_cids, y_arr, strict=True)}
    res_imm = run_online_replay_v2(
        fit_input, cal_input, eval_input, use_model, c_spec, core_cfg,
        with_fallback=False, seed=seed, visible_feedback_by_cycle=imm_map,
    )

    # 3. Causal 7-day delayed feedback streaming mode using release_delayed_feedback.
    from capsule_leak_pred.evaluation.replay_v2 import (
        FixedThresholdPolicy,
        aggregate_cycle_decisions_v2,
        calibrate_joint_scores_v2,
        compute_whole_cycle_max_scores_v2,
    )

    r_state = use_model.fit_long_term(fit_input, c_spec, seed=seed)
    tr_frames = [
        use_model.score_cycle(fit_input.subset(np.array([i], dtype=np.int64), split_role="fit"), r_state)[0]
        for i in range(fit_input.n_cycles)
    ]
    cal_frames = [
        use_model.score_cycle(cal_input.subset(np.array([i], dtype=np.int64), split_role="cal"), r_state)[0]
        for i in range(cal_input.n_cycles)
    ]
    train_sc = pd.concat(tr_frames, ignore_index=True)
    cal_sc = pd.concat(cal_frames, ignore_index=True)
    cal_state = calibrate_joint_scores_v2(
        train_sc, cal_sc, fit_input, cal_input, c_spec, core_cfg, fit_applicable=r_state.applicable
    )
    cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_input, cal_state.branch_scales)
    tr_max = compute_whole_cycle_max_scores_v2(train_sc, fit_input, cal_state.branch_scales)
    hist_init = np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])
    t_pol = FixedThresholdPolicy()
    t_spec = t_pol.list_policies()[0]
    t_state = t_pol.init_state(eval_input.machine, c_spec.config_id, cal_max, hist_init, cal_state.version_key, t_spec)

    delayed_alarms = np.zeros(eval_input.n_cycles, dtype=bool)
    delayed_scorable = np.zeros(eval_input.n_cycles, dtype=bool)
    delayed_modes: list[str] = []
    cid_day_y = [(int(c), int(d), int(yv)) for c, d, yv in zip(eval_cids, eval_days, y_arr, strict=True)]
    released_cids: set[int] = set()

    for i in range(eval_input.n_cycles):
        cur_day = int(eval_days[i])
        cur_cid = int(eval_cids[i])
        # Release labels only for cycles strictly >= delay_days older than current day.
        to_release = {
            c: yv
            for c, d, yv in cid_day_y
            if c not in released_cids and (cur_day - d) >= int(delay_days)
        }
        if to_release:
            r_state, _ = use_model.release_delayed_feedback(r_state, to_release, current_cycle_idx=cur_cid)
            released_cids.update(to_release.keys())

        one_ev = eval_input.subset(np.array([i], dtype=np.int64), split_role="eval")
        td = t_pol.get_threshold(t_state)
        sc_df, r_meta = use_model.score_cycle(one_ev, r_state)
        validate_per_time_scores_v2(sc_df, one_ev, c_spec)
        delayed_modes.append(r_meta.active_ref_mode)
        one_dec = aggregate_cycle_decisions_v2(
            sc_df,
            one_ev,
            cal_state,
            thresholds_by_cycle=np.array([td.threshold], dtype=np.float64),
            state_versions_by_cycle=np.array([f"{td.state_version}|{r_meta.state_version}"], dtype=object),
        )
        delayed_scorable[i] = bool(one_dec.scorable[0])
        delayed_alarms[i] = bool(one_dec.alarm[0])
        r_state, _ = use_model.update_after_cycle(r_state, one_ev, one_dec, visible_feedback_y=None)
        t_state = t_pol.update(t_state, float(one_dec.max_score[0]), bool(one_dec.scorable[0]), bool(one_dec.alarm[0]), cycle_idx=cur_cid)

    # Summarize across the 3 modes.
    s_pos = int(shift_start_pos) if shift_start_pos is not None else 0
    norm_mask = y_arr == 0
    leak_mask = y_arr == 1
    post_mask = np.arange(eval_input.n_cycles) >= s_pos

    summary_rows: list[dict[str, Any]] = []
    for mode_name, sc_arr, al_arr, modes_list, r_st in (
        ("label_free_main", res_lf["decisions"].scorable, res_lf["decisions"].alarm, res_lf["regime_timeline"]["active_ref_mode"].tolist(), res_lf["fit_result"]),
        ("immediate_feedback", res_imm["decisions"].scorable, res_imm["decisions"].alarm, res_imm["regime_timeline"]["active_ref_mode"].tolist(), res_imm["fit_result"]),
        ("delayed_feedback_7d", delayed_scorable, delayed_alarms, delayed_modes, r_state),
    ):
        promoted_cycles = [idx for idx, m in enumerate(modes_list) if m == "short_term_sim"]
        first_prom_pos = promoted_cycles[0] if promoted_cycles else None
        init_shift_mask = post_mask if first_prom_pos is None else (post_mask & (np.arange(eval_input.n_cycles) < first_prom_pos))
        after_prom_mask = np.zeros(eval_input.n_cycles, dtype=bool) if first_prom_pos is None else (np.arange(eval_input.n_cycles) >= first_prom_pos)

        summary_rows.append(
            {
                "config_id": config_id,
                "feedback_mode": mode_name,
                "eval_n": int(eval_input.n_cycles),
                "post_shift_norm_scorable": int(np.sum(post_mask & norm_mask & sc_arr)),
                "post_shift_total_fp": int(np.sum(post_mask & norm_mask & sc_arr & al_arr)),
                "initial_shift_norm_scorable": int(np.sum(init_shift_mask & norm_mask & sc_arr)),
                "initial_shift_fp": int(np.sum(init_shift_mask & norm_mask & sc_arr & al_arr)),
                "after_promote_norm_scorable": int(np.sum(after_prom_mask & norm_mask & sc_arr)),
                "after_promote_fp": int(np.sum(after_prom_mask & norm_mask & sc_arr & al_arr)),
                "leak_detected_n": int(np.sum(leak_mask & al_arr)),
                "leak_total_n": int(np.sum(leak_mask)),
                "promoted_ever": bool(first_prom_pos is not None),
                "first_promoted_eval_pos": first_prom_pos if first_prom_pos is not None else -1,
                "ref_generation": int(r_st.diagnostics.get("ref_generation", 0)),
                "rollback_count": int(r_st.diagnostics.get("rollback_count", 0)),
            }
        )
    return pd.DataFrame(summary_rows)


__all__ = [
    "CurveReference",
    "DEFAULT_CONFIG_PATH",
    "LongTermReferenceState",
    "RegimeBounds",
    "ShortQueueRecord",
    "StreamingRegimeV2Model",
    "evaluate_feedback_modes_audit",
    "make_model",
    "run_contamination_audit",
]
