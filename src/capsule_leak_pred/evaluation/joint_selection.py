"""Phase 4 joint model-feature calibration, 4-metric evaluation, A0/A1 baselines, and replay.

Module Dependency Rule
----------------------
This module imports shared contracts from ``capsule_leak_pred.features.joint_inputs``
and lazily imports Route B/C/D modules (``models.joint_md``, ``models.joint_gmm``,
``models.joint_fpca``) via their ``make_model()`` factory only when full integration
or route replay is invoked. Route B/C/D modules must NEVER import this module.

Responsibilities Owned by Route A (joint-core)
----------------------------------------------
1. Unified per-branch fit-only scaling and whole-cycle order-statistic calibration
   (alpha = 0.005, n_cal >= 199 rank-resolution guard, version-matched carry-forward).
2. Chronological first-alarm aggregation across timestamps and branches (strict ``>``),
   plus cumulative 10/20/30 s cutoff evaluation and A_r20 fallback deployment simulation.
3. Exact Phase 4 four-metric evaluation:
   - First-tire detection rate (all events in denominator; late hits in multi-tire
     clusters never counted as first-tire hits).
   - Paired alarm lead time (seconds) on commonly hit first tires (site deadline
     explicitly reported as unknown; never fabricated from window caps).
   - Whole-cycle false positive rate per 1000 scorable normal reference cycles,
     paired common-scorable comparison, and separate O/ accounting.
   - Regime stability (CU412 pre/post Dec 4 and restart vs continuous production;
     both regimes must satisfy <= 5/1000).
4. Exact A0 baseline reproduction, A1 rolling-fold baseline, outer/inner time-forward
   folds (0/0/1/2 complete inner weeks), feedback isolation modes (frozen_initial,
   ideal_historical_labels, delayed_feedback), and memory-safe per-config streaming
   replay for Routes A, B, C, and D.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import platform
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from capsule_leak_pred.evaluation.stage_selection import (
    assign_leak_events,
    build_rolling_fold_assignments,
    wilson_ci,
)
from capsule_leak_pred.features.joint_inputs import (
    INTERFACE_VERSION,
    JointInputBundle,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    assert_scope_allowed,
    build_not_applicable_score_frame,
    build_per_time_score_frame,
    extract_joint_bundle,
    fit_joint_reference,
    load_machine_telemetry,
    validate_per_time_scores,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

ROUTE_MODULE_MAP: dict[str, str] = {
    "B": "capsule_leak_pred.models.joint_md",
    "C": "capsule_leak_pred.models.joint_gmm",
    "D": "capsule_leak_pred.models.joint_fpca",
}

NON_SELECTABLE_CONTROL_CONFIG_IDS: frozenset[str] = frozenset({"A_r30", "A0_r30", "A1_r30"})


def _is_selectable_candidate(config: RouteConfigSpec) -> bool:
    """Return False for non-selectable late-window control configs (e.g. A_r30)."""
    return (
        config.config_id not in NON_SELECTABLE_CONTROL_CONFIG_IDS
        and not bool(config.params.get("control_only", False))
    )


# ---------------------------------------------------------------------------
# Route A Baseline Model (implements JointRouteModel)
# ---------------------------------------------------------------------------


def make_r20_config(config_id: str = "A_r20", *, is_default_start: bool = True) -> RouteConfigSpec:
    """Create the canonical Route A 0..20 s exhaust temperature rise configuration."""
    return RouteConfigSpec(
        route="A",
        config_id=config_id,
        input_group="r20",
        is_default_start=is_default_start,
        complexity_dim=1,
        params={"max_tau_s": 20, "scale_mode": "identity"},
        description="1D exhaust temperature rise T(t0+tau)-ref_t0 over tau in [0, 20] s",
    )


def make_r30_config(config_id: str = "A_r30") -> RouteConfigSpec:
    """Create the Route A 0..30 s late-window control configuration (non-selectable)."""
    return RouteConfigSpec(
        route="A",
        config_id=config_id,
        input_group="r30",
        is_default_start=False,
        complexity_dim=1,
        params={"max_tau_s": 30, "scale_mode": "identity", "control_only": True},
        description="1D exhaust temperature rise T(t0+tau)-ref_t0 over tau in [0, 30] s (late control)",
    )


class RouteABaselineModel:
    """Route A baseline (A0/A1 r20 and r30 late control) on the unified per-time interface."""

    route: str = "A"

    def __init__(self, include_r30: bool = True) -> None:
        self._include_r30 = bool(include_r30)

    def list_configs(self) -> list[RouteConfigSpec]:
        cfgs = [make_r20_config("A_r20", is_default_start=True)]
        if self._include_r30:
            cfgs.append(make_r30_config("A_r30"))
        return cfgs

    def fit(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        del seed
        max_tau = int(config.params.get("max_tau_s", 20))
        if max_tau < 0 or max_tau >= train_bundle.curves.temp_rise.shape[1]:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_max_tau_{max_tau}",
            )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={"max_tau_s": max_tau},
            diagnostics={
                "fit_n": int(train_bundle.n_cycles),
                "max_tau_s": max_tau,
                "p4a_temp_obs_rate_20": train_bundle.channel_availability.p4a_temp_obs_rate_20,
            },
        )

    def score(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        if not fit_result.applicable:
            return build_not_applicable_score_frame(eval_bundle, fit_result.config, fit_result.reason)
        max_tau = int(fit_result.state["max_tau_s"])
        mat = eval_bundle.curves.temp_rise[:, : max_tau + 1]
        obs = eval_bundle.curves.temp_obs_mask[:, : max_tau + 1]

        anchor_valid = eval_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        anchor_reasons = eval_bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
        ref_temps = eval_bundle.cycles["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64)
        reasons: list[str] = []
        for i in range(eval_bundle.n_cycles):
            if not anchor_valid[i]:
                ar = str(anchor_reasons[i])
                reasons.append(f"anchor:{ar}" if ar else "anchor:invalid")
            elif not math.isfinite(ref_temps[i]):
                reasons.append("missing_ref_temp")
            else:
                reasons.append(f"missing_temp_in_0_{max_tau}")

        return build_per_time_score_frame(
            eval_bundle,
            fit_result.config.config_id,
            f"p4a_r{max_tau}",
            mat,
            obs,
            offsets_s=eval_bundle.curves.p4a_offsets_s[: max_tau + 1],
            unscorable_reasons=reasons,
            timing_label="causal_online_p4a",
            fallback_used=False,
            support_n=float(fit_result.diagnostics.get("fit_n", float("nan"))),
            is_applicable=True,
        )


def make_model() -> RouteABaselineModel:
    """Factory consistent with B/C/D route modules."""
    return RouteABaselineModel(include_r30=True)


# ---------------------------------------------------------------------------
# Unified Calibration, Scaling, Fallback Simulation, and Decision Aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchScaleParams:
    """Fit-only branch normalization parameters."""

    branch: str
    active: bool
    center: float
    scale: float
    fit_valid_n: int
    mode: str  # "identity" or "fit_branch_robust"
    inactive_reason: str = ""


@dataclass(frozen=True)
class JointCalibrationState:
    """Frozen whole-cycle calibration state owned by Route A."""

    machine: str
    route: str
    config_id: str
    version_key: str
    scale_mode: str
    branch_scales: dict[str, BranchScaleParams]
    threshold: float
    alpha: float
    cal_n_scorable: int
    cal_rank: int
    rank_resolution_sufficient: bool
    calibration_status: str  # calibrated | carried_forward_prior_threshold | insufficient_calibration_samples | not_applicable
    fold_id: int = 0
    carried_from_fold_id: int | None = None


@dataclass
class CycleDecisionTable:
    """Compact cycle-level decision table aligned 1:1 with bundle.cycles."""

    machine: str
    route: str
    config_id: str
    cycle_idx: np.ndarray
    scorable: np.ndarray
    alarm: np.ndarray
    decision_status: np.ndarray  # suspected_leak | normal | insufficient_info
    max_score: np.ndarray
    first_alarm_rel_t0_s: np.ndarray
    first_alarm_abs_time_s: np.ndarray
    first_alarm_branch: np.ndarray
    first_alarm_timing_label: np.ndarray
    trigger_source: np.ndarray  # native | fallback_A_r20 | none
    fallback_used: np.ndarray
    unscorable_reason: np.ndarray
    threshold: float
    calibration_status: str
    rank_resolution_sufficient: bool


def _map_cycle_positions(bundle: JointInputBundle, score_cycle_idx: np.ndarray) -> np.ndarray:
    """Map score frame cycle_idx values onto contiguous 0..N-1 bundle row positions."""
    bundle_ids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    if bundle_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    if np.all(bundle_ids[1:] > bundle_ids[:-1]):
        pos = np.searchsorted(bundle_ids, score_cycle_idx)
        if np.any((pos < 0) | (pos >= bundle_ids.size)) or not np.all(bundle_ids[pos] == score_cycle_idx):
            raise ValueError("Score frame contains cycle_idx absent from bundle")
        return pos.astype(np.int64)
    lookup = {int(cid): idx for idx, cid in enumerate(bundle_ids)}
    try:
        return np.array([lookup[int(cid)] for cid in score_cycle_idx], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Score frame contains unknown cycle_idx {exc.args[0]}") from exc


def _resolve_scale_mode(config: RouteConfigSpec, with_fallback: bool, scores_df: pd.DataFrame) -> str:
    req = str(config.params.get("scale_mode", "fit_branch_robust"))
    if with_fallback:
        return "fit_branch_robust"
    if req == "identity":
        n_branches = int(scores_df["branch"].nunique()) if not scores_df.empty else 1
        if n_branches <= 1:
            return "identity"
    return "fit_branch_robust"


def fit_branch_scalers(
    fit_scores_df: pd.DataFrame,
    fit_bundle: JointInputBundle,
    cfg: Mapping[str, Any],
    *,
    scale_mode: str = "fit_branch_robust",
    extra_fallback_r20: bool = False,
) -> dict[str, BranchScaleParams]:
    """Fit per-branch median/q95 scaling strictly on fit-fold normal cycles."""
    ccfg = cfg["calibration"]
    scfg = cfg["selection"]
    scale_floor = float(ccfg["scale_floor"])
    upper_q = float(ccfg["scale_upper_quantile"])
    min_std = float(scfg["min_feature_std"])
    n_fit = fit_bundle.n_cycles
    out: dict[str, BranchScaleParams] = {}

    if not fit_scores_df.empty:
        pos_all = _map_cycle_positions(fit_bundle, fit_scores_df["cycle_idx"].to_numpy(dtype=np.int64))
        sc_all = fit_scores_df["scorable"].to_numpy(dtype=bool)
        raw_all = fit_scores_df["raw_score"].to_numpy(dtype=np.float64)
        br_all = fit_scores_df["branch"].astype(str).to_numpy(dtype=object)

        for br in pd.unique(br_all):
            br_str = str(br)
            m = (br_all == br_str) & sc_all & np.isfinite(raw_all)
            if scale_mode == "identity":
                cnt = int(np.unique(pos_all[m]).size) if np.any(m) else 0
                out[br_str] = BranchScaleParams(
                    branch=br_str,
                    active=cnt > 0,
                    center=0.0,
                    scale=1.0,
                    fit_valid_n=cnt,
                    mode="identity",
                    inactive_reason="" if cnt > 0 else "no_finite_fit_scores",
                )
                continue

            if not np.any(m):
                out[br_str] = BranchScaleParams(
                    branch=br_str,
                    active=False,
                    center=float("nan"),
                    scale=scale_floor,
                    fit_valid_n=0,
                    mode="fit_branch_robust",
                    inactive_reason="no_finite_fit_scores",
                )
                continue

            cyc_max = np.full(n_fit, -np.inf, dtype=np.float64)
            seen = np.zeros(n_fit, dtype=bool)
            p_m = pos_all[m]
            np.maximum.at(cyc_max, p_m, raw_all[m])
            seen[p_m] = True
            fin = cyc_max[seen]
            n_ok = int(fin.size)
            if n_ok < 5:
                out[br_str] = BranchScaleParams(
                    branch=br_str,
                    active=False,
                    center=float("nan"),
                    scale=scale_floor,
                    fit_valid_n=n_ok,
                    mode="fit_branch_robust",
                    inactive_reason=f"insufficient_fit_rows_{n_ok}",
                )
                continue
            sd = float(np.std(fin, ddof=1))
            center = float(np.median(fin))
            if not math.isfinite(sd) or sd <= min_std:
                out[br_str] = BranchScaleParams(
                    branch=br_str,
                    active=False,
                    center=center,
                    scale=scale_floor,
                    fit_valid_n=n_ok,
                    mode="fit_branch_robust",
                    inactive_reason="constant_in_fit",
                )
                continue
            scale = max(float(np.quantile(fin, upper_q) - center), scale_floor)
            out[br_str] = BranchScaleParams(
                branch=br_str,
                active=True,
                center=center,
                scale=scale,
                fit_valid_n=n_ok,
                mode="fit_branch_robust",
            )

    if extra_fallback_r20:
        # Always fit fallback_A_r20 scale on fit_bundle normal A_r20 maxes so calibration is well-defined
        # even when the native model has 100% coverage on fit_bundle.
        r20_mat = fit_bundle.curves.temp_rise[:, :21]
        any_fin = np.any(np.isfinite(r20_mat), axis=1)
        fin = np.nanmax(r20_mat[any_fin], axis=1) if np.any(any_fin) else np.empty(0, dtype=np.float64)
        n_ok = int(fin.size)
        if n_ok >= 5:
            sd = float(np.std(fin, ddof=1))
            center = float(np.median(fin))
            if math.isfinite(sd) and sd > min_std:
                scale = max(float(np.quantile(fin, upper_q) - center), scale_floor)
                out["fallback_A_r20"] = BranchScaleParams(
                    branch="fallback_A_r20",
                    active=True,
                    center=center,
                    scale=scale,
                    fit_valid_n=n_ok,
                    mode="fit_branch_robust",
                )
            else:
                out["fallback_A_r20"] = BranchScaleParams(
                    branch="fallback_A_r20",
                    active=False,
                    center=center,
                    scale=scale_floor,
                    fit_valid_n=n_ok,
                    mode="fit_branch_robust",
                    inactive_reason="constant_in_fit",
                )
        else:
            out["fallback_A_r20"] = BranchScaleParams(
                branch="fallback_A_r20",
                active=False,
                center=float("nan"),
                scale=scale_floor,
                fit_valid_n=n_ok,
                mode="fit_branch_robust",
                inactive_reason=f"insufficient_fit_rows_{n_ok}",
            )
    return out


def compute_unified_scores_array(
    scores_df: pd.DataFrame,
    branch_scales: Mapping[str, BranchScaleParams],
) -> np.ndarray:
    """Vectorized mapping of raw_score -> unified_score using frozen fit-only branch scalers."""
    n_rows = len(scores_df)
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0:
        return out
    sc = scores_df["scorable"].to_numpy(dtype=bool)
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    br_arr = scores_df["branch"].astype(str).to_numpy(dtype=object)
    for br_name, bp in branch_scales.items():
        if not bp.active:
            continue
        m = (br_arr == br_name) & sc & np.isfinite(raw)
        if np.any(m):
            if bp.mode == "identity":
                out[m] = raw[m]
            else:
                out[m] = (raw[m] - bp.center) / bp.scale
    return out


def build_a_r20_fallback_scores(
    native_scores_df: pd.DataFrame,
    bundle: JointInputBundle,
    config: RouteConfigSpec,
) -> pd.DataFrame:
    """Build Section-2 A_r20 fallback deployment scores strictly for native-unscorable cycles."""
    n = bundle.n_cycles
    cycle_ids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    native_has_sc = np.zeros(n, dtype=bool)
    native_reason_map: dict[int, str] = {}

    if not native_scores_df.empty:
        pos = _map_cycle_positions(bundle, native_scores_df["cycle_idx"].to_numpy(dtype=np.int64))
        sc = native_scores_df["scorable"].to_numpy(dtype=bool)
        if np.any(sc):
            native_has_sc[pos[sc]] = True
        reasons = native_scores_df["reason"].fillna("").astype(str).to_numpy(dtype=object)
        for p_i, r_i in zip(pos[~sc], reasons[~sc], strict=True):
            if int(p_i) not in native_reason_map and str(r_i):
                native_reason_map[int(p_i)] = str(r_i)

    missing_pos = np.flatnonzero(~native_has_sc)
    if missing_pos.size == 0:
        return native_scores_df

    # Keep all rows of native-scorable cycles untouched.
    keep_cids = set(cycle_ids[native_has_sc].tolist())
    native_kept = native_scores_df[native_scores_df["cycle_idx"].isin(keep_cids)].copy()

    # Build A_r20 scores ONLY for native-unscorable cycles.
    sub_bundle = bundle.subset(missing_pos, split_role=bundle.split_role, fold_id=bundle.fold_id)
    r20_mat = sub_bundle.curves.temp_rise[:, :21]
    r20_obs = sub_bundle.curves.temp_obs_mask[:, :21]
    anchor_valid = sub_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
    anchor_reasons = sub_bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
    ref_temps = sub_bundle.cycles["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64)

    fb_unsc_reasons: list[str] = []
    for k_i, orig_p in enumerate(missing_pos):
        nat_r = native_reason_map.get(int(orig_p), "native_unscorable")
        if not anchor_valid[k_i]:
            ar = str(anchor_reasons[k_i]) or "invalid"
            fb_r = f"anchor:{ar}"
        elif not math.isfinite(ref_temps[k_i]):
            fb_r = "missing_ref_temp"
        else:
            fb_r = "missing_temp_in_0_20"
        fb_unsc_reasons.append(f"{nat_r}|fallback_A_r20:{fb_r}")

    fb_df = build_per_time_score_frame(
        sub_bundle,
        config.config_id,
        "fallback_A_r20",
        r20_mat,
        r20_obs,
        offsets_s=sub_bundle.curves.p4a_offsets_s[:21],
        unscorable_reasons=fb_unsc_reasons,
        timing_label="causal_online_p4a",
        fallback_used=True,
        is_applicable=True,
    )
    if native_kept.empty:
        return fb_df
    return pd.concat([native_kept, fb_df], ignore_index=True)


def _whole_cycle_max_scores(
    scores_df: pd.DataFrame,
    bundle: JointInputBundle,
    branch_scales: Mapping[str, BranchScaleParams],
) -> np.ndarray:
    """Compute whole-cycle maximum unified score across all valid timestamps & branches."""
    n = bundle.n_cycles
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or scores_df.empty:
        return out
    u_score = compute_unified_scores_array(scores_df, branch_scales)
    ok = np.isfinite(u_score)
    if not np.any(ok):
        return out
    pos = _map_cycle_positions(bundle, scores_df["cycle_idx"].to_numpy(dtype=np.int64))
    p_ok = pos[ok]
    buf = np.full(n, -np.inf, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    np.maximum.at(buf, p_ok, u_score[ok])
    seen[p_ok] = True
    out[seen] = buf[seen]
    return out


def calibrate_joint_scores(
    fit_scores_df: pd.DataFrame,
    cal_scores_df: pd.DataFrame,
    fit_bundle: JointInputBundle,
    cal_bundle: JointInputBundle,
    config: RouteConfigSpec,
    cfg: Mapping[str, Any],
    *,
    fit_applicable: bool = True,
    with_fallback: bool = False,
    prior_valid_calibration: JointCalibrationState | None = None,
    fold_id: int = 0,
) -> JointCalibrationState:
    """Fit branch scaling on fit_bundle and calibrate whole-cycle threshold on cal_bundle."""
    ccfg = cfg["calibration"]
    alpha = float(ccfg["alpha"])
    min_cal_n = int(ccfg["min_cal_rank_n"])
    allow_carry = bool(ccfg.get("allow_prior_threshold_carryforward", True))

    scale_mode = _resolve_scale_mode(config, with_fallback, fit_scores_df)
    version_key = f"{fit_bundle.machine}|{config.route}|{config.config_id}|{scale_mode}|fb={int(with_fallback)}"

    if not fit_applicable and not with_fallback:
        return JointCalibrationState(
            machine=fit_bundle.machine,
            route=config.route,
            config_id=config.config_id,
            version_key=version_key,
            scale_mode=scale_mode,
            branch_scales={},
            threshold=float("nan"),
            alpha=alpha,
            cal_n_scorable=0,
            cal_rank=0,
            rank_resolution_sufficient=False,
            calibration_status="not_applicable",
            fold_id=int(fold_id),
        )

    branch_scales = fit_branch_scalers(
        fit_scores_df,
        fit_bundle,
        cfg,
        scale_mode=scale_mode,
        extra_fallback_r20=with_fallback,
    )
    cal_max = _whole_cycle_max_scores(cal_scores_df, cal_bundle, branch_scales)
    thr, n_cal, rank, suff = calibrate_order_stat_threshold(cal_max, alpha, min_cal_n)

    if suff and math.isfinite(thr):
        return JointCalibrationState(
            machine=fit_bundle.machine,
            route=config.route,
            config_id=config.config_id,
            version_key=version_key,
            scale_mode=scale_mode,
            branch_scales=branch_scales,
            threshold=thr,
            alpha=alpha,
            cal_n_scorable=n_cal,
            cal_rank=rank,
            rank_resolution_sufficient=True,
            calibration_status="calibrated",
            fold_id=int(fold_id),
        )

    if (
        allow_carry
        and prior_valid_calibration is not None
        and prior_valid_calibration.version_key == version_key
        and prior_valid_calibration.rank_resolution_sufficient
        and math.isfinite(prior_valid_calibration.threshold)
    ):
        return JointCalibrationState(
            machine=fit_bundle.machine,
            route=config.route,
            config_id=config.config_id,
            version_key=version_key,
            scale_mode=prior_valid_calibration.scale_mode,
            branch_scales=prior_valid_calibration.branch_scales,
            threshold=prior_valid_calibration.threshold,
            alpha=alpha,
            cal_n_scorable=n_cal,
            cal_rank=rank,
            rank_resolution_sufficient=False,
            calibration_status="carried_forward_prior_threshold",
            fold_id=int(fold_id),
            carried_from_fold_id=prior_valid_calibration.fold_id,
        )

    return JointCalibrationState(
        machine=fit_bundle.machine,
        route=config.route,
        config_id=config.config_id,
        version_key=version_key,
        scale_mode=scale_mode,
        branch_scales=branch_scales,
        threshold=float("nan"),
        alpha=alpha,
        cal_n_scorable=n_cal,
        cal_rank=rank,
        rank_resolution_sufficient=False,
        calibration_status="insufficient_calibration_samples",
        fold_id=int(fold_id),
    )


def aggregate_cycle_decisions(
    scores_df: pd.DataFrame,
    bundle: JointInputBundle,
    calibration: JointCalibrationState,
    *,
    max_rel_t0_s: float | None = None,
    threshold_override: float | None = None,
) -> CycleDecisionTable:
    """Aggregate per-timestamp scores into exact chronological cycle-level decisions."""
    n = bundle.n_cycles
    cycle_ids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    thr = float(calibration.threshold) if threshold_override is None else float(threshold_override)

    max_score = np.full(n, np.nan, dtype=np.float64)
    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    first_rel = np.full(n, np.nan, dtype=np.float64)
    first_abs = np.full(n, np.nan, dtype=np.float64)
    first_branch = np.full(n, "none", dtype=object)
    first_tlbl = np.full(n, "none", dtype=object)
    trigger_src = np.full(n, "none", dtype=object)
    cycle_fb = np.zeros(n, dtype=bool)
    unsc_reason = np.full(n, "", dtype=object)

    if n == 0:
        return CycleDecisionTable(
            machine=bundle.machine,
            route=calibration.route,
            config_id=calibration.config_id,
            cycle_idx=cycle_ids,
            scorable=scorable,
            alarm=alarm,
            decision_status=np.empty(0, dtype=object),
            max_score=max_score,
            first_alarm_rel_t0_s=first_rel,
            first_alarm_abs_time_s=first_abs,
            first_alarm_branch=first_branch,
            first_alarm_timing_label=first_tlbl,
            trigger_source=trigger_src,
            fallback_used=cycle_fb,
            unscorable_reason=unsc_reason,
            threshold=thr,
            calibration_status=calibration.calibration_status,
            rank_resolution_sufficient=calibration.rank_resolution_sufficient,
        )

    if not scores_df.empty:
        pos = _map_cycle_positions(bundle, scores_df["cycle_idx"].to_numpy(dtype=np.int64))
        u_score = compute_unified_scores_array(scores_df, calibration.branch_scales)
        rel_t0 = scores_df["rel_t0_s"].to_numpy(dtype=np.float64)
        abs_t = scores_df["abs_time_s"].to_numpy(dtype=np.float64)
        branches = scores_df["branch"].astype(str).to_numpy(dtype=object)
        if "timing_label" in scores_df.columns:
            tlbl = scores_df["timing_label"].fillna("").astype(str).to_numpy(dtype=object)
        else:
            tlbl = np.where(np.isfinite(rel_t0) & (rel_t0 < 0.0), "causal_online_pre_t0", "causal_online_p4a")
        # External A_r20 fallback is recognized strictly by branch == "fallback_A_r20".
        # Model-internal fallback_used flags remain native diagnostics, not external fallback.
        fb_row = branches == "fallback_A_r20"
        reasons = scores_df["reason"].fillna("").astype(str).to_numpy(dtype=object)

        valid_sc = np.isfinite(u_score)
        if max_rel_t0_s is not None:
            cut = float(max_rel_t0_s)
            in_cut = (np.isfinite(rel_t0) & (rel_t0 <= cut)) | (
                (~np.isfinite(rel_t0)) & (tlbl == "causal_online_pre_t0")
            )
            valid_sc &= in_cut

        ok_idx = np.flatnonzero(valid_sc)
        if ok_idx.size > 0:
            p_ok = pos[ok_idx]
            buf = np.full(n, -np.inf, dtype=np.float64)
            np.maximum.at(buf, p_ok, u_score[ok_idx])
            scorable[p_ok] = True
            max_score[scorable] = buf[scorable]
            fb_ok = ok_idx[fb_row[ok_idx]]
            if fb_ok.size > 0:
                cycle_fb[pos[fb_ok]] = True

            if math.isfinite(thr):
                hit_idx = ok_idx[u_score[ok_idx] > thr]
                if hit_idx.size > 0:
                    h_pos = pos[hit_idx]
                    h_abs = np.nan_to_num(abs_t[hit_idx], nan=1e18)
                    h_rel = np.nan_to_num(rel_t0[hit_idx], nan=1e18)
                    h_br = np.asarray(branches[hit_idx], dtype=str)
                    # Deterministic chronological first crossing: (cycle, abs_time_s, rel_t0_s, branch).
                    order = np.lexsort((h_br, h_rel, h_abs, h_pos))
                    s_hit = hit_idx[order]
                    s_pos = h_pos[order]
                    first_mask = np.empty(s_pos.size, dtype=bool)
                    first_mask[0] = True
                    if s_pos.size > 1:
                        first_mask[1:] = s_pos[1:] != s_pos[:-1]
                    chosen_rows = s_hit[first_mask]
                    chosen_pos = s_pos[first_mask]

                    alarm[chosen_pos] = True
                    first_rel[chosen_pos] = rel_t0[chosen_rows]
                    first_abs[chosen_pos] = abs_t[chosen_rows]
                    first_branch[chosen_pos] = branches[chosen_rows]
                    first_tlbl[chosen_pos] = tlbl[chosen_rows]
                    is_fb_trig = branches[chosen_rows] == "fallback_A_r20"
                    trigger_src[chosen_pos] = np.where(is_fb_trig, "fallback_A_r20", "native")

        unsc_pos_set = set(np.flatnonzero(~scorable).tolist())
        if unsc_pos_set:
            for p_i, r_i in zip(pos, reasons, strict=True):
                pi = int(p_i)
                if pi in unsc_pos_set and not unsc_reason[pi] and str(r_i):
                    unsc_reason[pi] = str(r_i)

    default_unsc = "no_observation_by_cutoff" if max_rel_t0_s is not None else "unscorable"
    for i in np.flatnonzero(~scorable):
        if not unsc_reason[i]:
            unsc_reason[i] = default_unsc

    status = np.where(alarm, "suspected_leak", np.where(scorable, "normal", "insufficient_info"))
    return CycleDecisionTable(
        machine=bundle.machine,
        route=calibration.route,
        config_id=calibration.config_id,
        cycle_idx=cycle_ids,
        scorable=scorable,
        alarm=alarm,
        decision_status=status.astype(object),
        max_score=max_score,
        first_alarm_rel_t0_s=first_rel,
        first_alarm_abs_time_s=first_abs,
        first_alarm_branch=first_branch,
        first_alarm_timing_label=first_tlbl,
        trigger_source=trigger_src,
        fallback_used=cycle_fb,
        unscorable_reason=unsc_reason,
        threshold=thr,
        calibration_status=calibration.calibration_status,
        rank_resolution_sufficient=calibration.rank_resolution_sufficient,
    )


# ---------------------------------------------------------------------------
# Phase 4 Four-Metric Evaluation, Paired Lead Time, and Regime Stability
# ---------------------------------------------------------------------------


def compare_paired_lead_time(
    cand: CycleDecisionTable,
    ref: CycleDecisionTable,
    first_mask: np.ndarray,
    event_ids: np.ndarray,
) -> dict[str, Any]:
    """Compare first-tire alarm timing strictly on events hit by BOTH candidate and reference."""
    cand_hit = first_mask & cand.alarm
    ref_hit = first_mask & ref.alarm
    both = cand_hit & ref_hit
    gained = cand_hit & (~ref_hit)
    lost = (~cand_hit) & ref_hit
    both_miss = first_mask & (~cand_hit) & (~ref_hit)

    deltas: list[float] = []
    for i in np.flatnonzero(both):
        tc_rel = float(cand.first_alarm_rel_t0_s[i])
        tr_rel = float(ref.first_alarm_rel_t0_s[i])
        if math.isfinite(tc_rel) and math.isfinite(tr_rel):
            deltas.append(tr_rel - tc_rel)
        else:
            tc_abs = float(cand.first_alarm_abs_time_s[i])
            tr_abs = float(ref.first_alarm_abs_time_s[i])
            if math.isfinite(tc_abs) and math.isfinite(tr_abs):
                deltas.append(tr_abs - tc_abs)

    return {
        "paired_first_hit_n": int(len(deltas)),
        "median_earlier_vs_ref_s": round(float(np.median(deltas)), 4) if deltas else float("nan"),
        "gained_first_event_ids": ",".join(str(int(x)) for x in np.unique(event_ids[gained])),
        "lost_first_event_ids": ",".join(str(int(x)) for x in np.unique(event_ids[lost])),
        "both_missed_first_event_ids": ",".join(str(int(x)) for x in np.unique(event_ids[both_miss])),
        "paired_deltas_s": deltas,
    }


def compute_phase4_metrics(
    cycles_df: pd.DataFrame,
    y: np.ndarray,
    decisions: CycleDecisionTable,
    eval_mask: np.ndarray,
    event_ids: np.ndarray,
    is_first_tire: np.ndarray,
    pos_seq: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    calibration: JointCalibrationState | None = None,
    ref_decisions: CycleDecisionTable | None = None,
) -> dict[str, Any]:
    """Compute Phase 4 four-metric summary on eval_mask (plus raw numerators/denominators)."""
    z = float(cfg["calibration"]["wilson_z"])
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    y_arr = np.asarray(y, dtype=np.int64)
    ev_m = np.asarray(eval_mask, dtype=bool)

    pos = ev_m & (y_arr == 1)
    norm = ev_m & (y_arr == 0)
    o_cls = ev_m & (y_arr == -1)

    # Metric 1: First-tire detection rate (denominator = all events, never excluding unscorable).
    eval_ev_ids = np.unique(event_ids[pos & (event_ids > 0)])
    n_events = int(eval_ev_ids.size)
    hit_ev_ids = np.unique(event_ids[pos & decisions.alarm & (event_ids > 0)])
    events_hit = int(hit_ev_ids.size)

    first_mask = pos & is_first_tire
    n_first = int(np.sum(first_mask))
    first_hit = int(np.sum(first_mask & decisions.alarm))
    first_rate = (first_hit / float(n_first)) if n_first > 0 else float("nan")
    fh_lo, fh_hi = wilson_ci(first_hit, n_first, z)
    missed_first_evs = [int(event_ids[i]) for i in np.flatnonzero(first_mask & (~decisions.alarm))]

    pos_n = int(np.sum(pos))
    pos_sc = int(np.sum(pos & decisions.scorable))
    det = int(np.sum(pos & decisions.alarm))
    missed_pos = [int(pos_seq[i]) for i in np.flatnonzero(pos & (~decisions.alarm))]

    # Metric 2: Alarm timing (site deadline unknown; replay rel_t0_s on hit first tires).
    first_hit_idx = np.flatnonzero(first_mask & decisions.alarm)
    first_rel_vals = decisions.first_alarm_rel_t0_s[first_hit_idx]
    first_rel_fin = first_rel_vals[np.isfinite(first_rel_vals)]
    all_hit_idx = np.flatnonzero(pos & decisions.alarm)
    all_rel_vals = decisions.first_alarm_rel_t0_s[all_hit_idx]
    all_rel_fin = all_rel_vals[np.isfinite(all_rel_vals)]

    paired = (
        compare_paired_lead_time(decisions, ref_decisions, first_mask, event_ids)
        if ref_decisions is not None
        else {
            "paired_first_hit_n": 0,
            "median_earlier_vs_ref_s": float("nan"),
            "gained_first_event_ids": "",
            "lost_first_event_ids": "",
            "both_missed_first_event_ids": "",
            "paired_deltas_s": [],
        }
    )

    # Metric 3: Whole-cycle FP rate per 1000 scorable normal reference cycles + coverage.
    norm_n = int(np.sum(norm))
    norm_sc = int(np.sum(norm & decisions.scorable))
    norm_unsc = norm_n - norm_sc
    cov_rate = (norm_sc / float(norm_n)) if norm_n > 0 else float("nan")
    fp = int(np.sum(norm & decisions.alarm))
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    fp_lo, fp_hi = wilson_ci(fp, norm_sc, z)
    fp_status = "ok" if norm_sc > 0 else "unassessable"
    meets_budget = bool(norm_sc > 0 and math.isfinite(fp_rate) and fp_rate <= target_fp)

    # Matched common-scorable comparison vs reference (prevents coverage-shrinkage gaming).
    if ref_decisions is not None:
        common_norm = norm & decisions.scorable & ref_decisions.scorable
        c_n = int(np.sum(common_norm))
        c_fp_cand = int(np.sum(common_norm & decisions.alarm))
        c_fp_ref = int(np.sum(common_norm & ref_decisions.alarm))
        c_rate_cand = (1000.0 * c_fp_cand / float(c_n)) if c_n > 0 else float("nan")
        c_rate_ref = (1000.0 * c_fp_ref / float(c_n)) if c_n > 0 else float("nan")
        ref_sc_n = int(np.sum(norm & ref_decisions.scorable))
        cov_delta = norm_sc - ref_sc_n
    else:
        c_n = norm_sc
        c_fp_cand = fp
        c_fp_ref = 0
        c_rate_cand = fp_rate
        c_rate_ref = float("nan")
        cov_delta = 0

    # Separate O/ reporting and trigger attribution.
    o_n = int(np.sum(o_cls))
    o_sc = int(np.sum(o_cls & decisions.scorable))
    o_hit = int(np.sum(o_cls & decisions.alarm))
    native_trig = decisions.trigger_source == "native"
    fb_trig = decisions.trigger_source == "fallback_A_r20"

    return {
        "machine": decisions.machine,
        "route": decisions.route,
        "config_id": decisions.config_id,
        "calibration_status": decisions.calibration_status,
        "cal_n_scorable": int(calibration.cal_n_scorable) if calibration is not None else 0,
        "cal_rank": int(calibration.cal_rank) if calibration is not None else 0,
        "rank_resolution_sufficient": bool(decisions.rank_resolution_sufficient),
        "threshold": round(float(decisions.threshold), 6) if math.isfinite(decisions.threshold) else float("nan"),
        # Metric 1: First-tire detection
        "first_hit": first_hit,
        "first_tires": n_first,
        "first_hit_rate": round(first_rate, 4) if math.isfinite(first_rate) else float("nan"),
        "first_hit_status": "ok" if n_first > 0 else "no_events",
        "first_hit_ci_low": round(fh_lo, 4) if math.isfinite(fh_lo) else float("nan"),
        "first_hit_ci_high": round(fh_hi, 4) if math.isfinite(fh_hi) else float("nan"),
        "events_hit": events_hit,
        "events": n_events,
        "detected": det,
        "positive": pos_n,
        "pos_scorable": pos_sc,
        "pos_unscorable": pos_n - pos_sc,
        "missed_first_event_ids": ",".join(str(x) for x in missed_first_evs),
        "missed_pos_seqs": ",".join(str(x) for x in missed_pos),
        # Metric 2: Alarm timing & paired lead time
        "site_intervention_lead_s": float("nan"),
        "site_lead_status": "unknown_site_deadline",
        "median_first_hit_rel_t0_s": round(float(np.median(first_rel_fin)), 4) if first_rel_fin.size else float("nan"),
        "median_all_hit_rel_t0_s": round(float(np.median(all_rel_fin)), 4) if all_rel_fin.size else float("nan"),
        "paired_first_hit_n": int(paired["paired_first_hit_n"]),
        "median_earlier_vs_ref_s": paired["median_earlier_vs_ref_s"],
        "gained_first_event_ids": paired["gained_first_event_ids"],
        "lost_first_event_ids": paired["lost_first_event_ids"],
        "both_missed_first_event_ids": paired["both_missed_first_event_ids"],
        # Metric 3: Whole-cycle FP rate & coverage
        "fp": fp,
        "scorable": norm_sc,
        "normal": norm_n,
        "unscorable": norm_unsc,
        "coverage_rate": round(cov_rate, 6) if math.isfinite(cov_rate) else float("nan"),
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_low_per_1000": round(1000.0 * fp_lo, 4) if math.isfinite(fp_lo) else float("nan"),
        "fp_ci_high_per_1000": round(1000.0 * fp_hi, 4) if math.isfinite(fp_hi) else float("nan"),
        "fp_status": fp_status,
        "meets_fp_budget": meets_budget,
        "common_norm_scorable": c_n,
        "cand_fp_common": c_fp_cand,
        "cand_fp_per_1000_common": round(c_rate_cand, 4) if math.isfinite(c_rate_cand) else float("nan"),
        "ref_fp_common": c_fp_ref,
        "ref_fp_per_1000_common": round(c_rate_ref, 4) if math.isfinite(c_rate_ref) else float("nan"),
        "coverage_delta_vs_ref": int(cov_delta),
        # Trigger attribution & O/ audit
        "native_alarm_n": int(np.sum(ev_m & native_trig)),
        "fallback_alarm_n": int(np.sum(ev_m & fb_trig)),
        "native_fp": int(np.sum(norm & native_trig)),
        "fallback_fp": int(np.sum(norm & fb_trig)),
        "native_first_hit": int(np.sum(first_mask & native_trig)),
        "fallback_first_hit": int(np.sum(first_mask & fb_trig)),
        "fallback_scorable_norm": int(np.sum(norm & decisions.scorable & decisions.fallback_used)),
        "eval_o_total": o_n,
        "eval_o_scorable": o_sc,
        "eval_o_hit": o_hit,
        # Internal raw arrays for exact pooled median computation (stripped before CSV export).
        "_first_hit_rel_t0_vals": first_rel_fin.tolist(),
        "_paired_deltas_s": [float(d) for d in paired.get("paired_deltas_s", []) if math.isfinite(float(d))],
    }


def strip_internal_metric_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Remove private underscore-prefixed arrays before writing CSV/JSON tables."""
    return {k: v for k, v in row.items() if not str(k).startswith("_")}


def pool_phase4_metrics(
    machine_rows: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    label: str = "POOLED_DEV",
) -> dict[str, Any]:
    """Pool raw numerators, denominators, and hit first-tire timestamps across machines."""
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    z = float(cfg["calibration"]["wilson_z"])
    first_hit = sum(int(r["first_hit"]) for r in machine_rows)
    first_tires = sum(int(r["first_tires"]) for r in machine_rows)
    events_hit = sum(int(r["events_hit"]) for r in machine_rows)
    events = sum(int(r["events"]) for r in machine_rows)
    detected = sum(int(r["detected"]) for r in machine_rows)
    positive = sum(int(r["positive"]) for r in machine_rows)
    pos_sc = sum(int(r["pos_scorable"]) for r in machine_rows)
    fp = sum(int(r["fp"]) for r in machine_rows)
    scorable = sum(int(r["scorable"]) for r in machine_rows)
    normal = sum(int(r["normal"]) for r in machine_rows)
    unscorable = sum(int(r["unscorable"]) for r in machine_rows)
    o_tot = sum(int(r["eval_o_total"]) for r in machine_rows)
    o_sc = sum(int(r["eval_o_scorable"]) for r in machine_rows)
    o_hit = sum(int(r["eval_o_hit"]) for r in machine_rows)

    all_first_rel: list[float] = []
    all_paired_deltas: list[float] = []
    for r in machine_rows:
        vals = r.get("_first_hit_rel_t0_vals", [])
        all_first_rel.extend(float(v) for v in vals if math.isfinite(float(v)))
        pvals = r.get("_paired_deltas_s", [])
        all_paired_deltas.extend(float(v) for v in pvals if math.isfinite(float(v)))

    fp_rate = (1000.0 * fp / float(scorable)) if scorable > 0 else float("nan")
    fp_lo, fp_hi = wilson_ci(fp, scorable, z)
    fh_rate = (first_hit / float(first_tires)) if first_tires > 0 else float("nan")
    fh_lo, fh_hi = wilson_ci(first_hit, first_tires, z)
    every_mc_meets = all(bool(r["meets_fp_budget"]) for r in machine_rows) if machine_rows else False

    first_row = machine_rows[0] if machine_rows else {}
    return {
        "machine": label,
        "route": str(first_row.get("route", "")),
        "config_id": str(first_row.get("config_id", "")),
        "calibration_status": "pooled",
        "cal_n_scorable": min((int(r["cal_n_scorable"]) for r in machine_rows), default=0),
        "cal_rank": 0,
        "rank_resolution_sufficient": all(bool(r["rank_resolution_sufficient"]) for r in machine_rows),
        "threshold": float("nan"),
        "first_hit": first_hit,
        "first_tires": first_tires,
        "first_hit_rate": round(fh_rate, 4) if math.isfinite(fh_rate) else float("nan"),
        "first_hit_status": "ok" if first_tires > 0 else "no_events",
        "first_hit_ci_low": round(fh_lo, 4) if math.isfinite(fh_lo) else float("nan"),
        "first_hit_ci_high": round(fh_hi, 4) if math.isfinite(fh_hi) else float("nan"),
        "events_hit": events_hit,
        "events": events,
        "detected": detected,
        "positive": positive,
        "pos_scorable": pos_sc,
        "pos_unscorable": positive - pos_sc,
        "missed_first_event_ids": "",
        "missed_pos_seqs": "",
        "site_intervention_lead_s": float("nan"),
        "site_lead_status": "unknown_site_deadline",
        "median_first_hit_rel_t0_s": round(float(np.median(all_first_rel)), 4) if all_first_rel else float("nan"),
        "median_all_hit_rel_t0_s": float("nan"),
        "paired_first_hit_n": sum(int(r.get("paired_first_hit_n", 0)) for r in machine_rows),
        "median_earlier_vs_ref_s": round(float(np.median(all_paired_deltas)), 4) if all_paired_deltas else float("nan"),
        "gained_first_event_ids": "",
        "lost_first_event_ids": "",
        "both_missed_first_event_ids": "",
        "fp": fp,
        "scorable": scorable,
        "normal": normal,
        "unscorable": unscorable,
        "coverage_rate": round(scorable / float(normal), 6) if normal > 0 else float("nan"),
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_low_per_1000": round(1000.0 * fp_lo, 4) if math.isfinite(fp_lo) else float("nan"),
        "fp_ci_high_per_1000": round(1000.0 * fp_hi, 4) if math.isfinite(fp_hi) else float("nan"),
        "fp_status": "ok" if scorable > 0 else "unassessable",
        "meets_fp_budget": bool(every_mc_meets and math.isfinite(fp_rate) and fp_rate <= target_fp),
        "common_norm_scorable": sum(int(r.get("common_norm_scorable", 0)) for r in machine_rows),
        "cand_fp_common": sum(int(r.get("cand_fp_common", 0)) for r in machine_rows),
        "cand_fp_per_1000_common": float("nan"),
        "ref_fp_common": sum(int(r.get("ref_fp_common", 0)) for r in machine_rows),
        "ref_fp_per_1000_common": float("nan"),
        "coverage_delta_vs_ref": sum(int(r.get("coverage_delta_vs_ref", 0)) for r in machine_rows),
        "native_alarm_n": sum(int(r.get("native_alarm_n", 0)) for r in machine_rows),
        "fallback_alarm_n": sum(int(r.get("fallback_alarm_n", 0)) for r in machine_rows),
        "native_fp": sum(int(r.get("native_fp", 0)) for r in machine_rows),
        "fallback_fp": sum(int(r.get("fallback_fp", 0)) for r in machine_rows),
        "native_first_hit": sum(int(r.get("native_first_hit", 0)) for r in machine_rows),
        "fallback_first_hit": sum(int(r.get("fallback_first_hit", 0)) for r in machine_rows),
        "fallback_scorable_norm": sum(int(r.get("fallback_scorable_norm", 0)) for r in machine_rows),
        "eval_o_total": o_tot,
        "eval_o_scorable": o_sc,
        "eval_o_hit": o_hit,
    }


def compute_regime_stability(
    y: np.ndarray,
    decisions: CycleDecisionTable,
    pre_mask: np.ndarray,
    post_mask: np.ndarray,
    is_first_tire: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    regime_name: str,
    pre_label: str,
    post_label: str,
) -> dict[str, Any]:
    """Compute Metric 4 (Regime Stability): pre/post FP rates, post-pre delta, and dual <=5‰ gate."""
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    y_arr = np.asarray(y, dtype=np.int64)
    pre_m = np.asarray(pre_mask, dtype=bool)
    post_m = np.asarray(post_mask, dtype=bool)

    def _seg(mask: np.ndarray) -> dict[str, Any]:
        norm = mask & (y_arr == 0)
        pos = mask & (y_arr == 1)
        first = pos & is_first_tire
        sc = int(np.sum(norm & decisions.scorable))
        fp = int(np.sum(norm & decisions.alarm))
        rate = (1000.0 * fp / float(sc)) if sc > 0 else float("nan")
        return {
            "normal": int(np.sum(norm)),
            "scorable": sc,
            "fp": fp,
            "fp_per_1000": rate,
            "first_hit": int(np.sum(first & decisions.alarm)),
            "first_tires": int(np.sum(first)),
            "detected": int(np.sum(pos & decisions.alarm)),
            "positive": int(np.sum(pos)),
        }

    s_pre = _seg(pre_m)
    s_post = _seg(post_m)
    assessable = s_pre["scorable"] > 0 and s_post["scorable"] > 0
    delta = (s_post["fp_per_1000"] - s_pre["fp_per_1000"]) if assessable else float("nan")
    both_ok = bool(
        assessable
        and math.isfinite(s_pre["fp_per_1000"])
        and math.isfinite(s_post["fp_per_1000"])
        and s_pre["fp_per_1000"] <= target_fp
        and s_post["fp_per_1000"] <= target_fp
    )
    return {
        "machine": decisions.machine,
        "route": decisions.route,
        "config_id": decisions.config_id,
        "regime_name": regime_name,
        "pre_label": pre_label,
        "post_label": post_label,
        "pre_fp": s_pre["fp"],
        "pre_scorable": s_pre["scorable"],
        "pre_normal": s_pre["normal"],
        "pre_fp_per_1000": round(s_pre["fp_per_1000"], 4) if math.isfinite(s_pre["fp_per_1000"]) else float("nan"),
        "pre_first_hit": s_pre["first_hit"],
        "pre_first_tires": s_pre["first_tires"],
        "post_fp": s_post["fp"],
        "post_scorable": s_post["scorable"],
        "post_normal": s_post["normal"],
        "post_fp_per_1000": round(s_post["fp_per_1000"], 4) if math.isfinite(s_post["fp_per_1000"]) else float("nan"),
        "post_first_hit": s_post["first_hit"],
        "post_first_tires": s_post["first_tires"],
        "delta_fp_per_1000": round(delta, 4) if math.isfinite(delta) else float("nan"),
        "both_regimes_meet_budget": both_ok,
        "stability_status": "ok" if assessable else "unassessable",
        "threshold": round(float(decisions.threshold), 6) if math.isfinite(decisions.threshold) else float("nan"),
    }


def evaluate_cumulative_cutoffs(
    scores_df: pd.DataFrame,
    bundle: JointInputBundle,
    y: np.ndarray,
    calibration: JointCalibrationState,
    eval_mask: np.ndarray,
    event_ids: np.ndarray,
    is_first_tire: np.ndarray,
    pos_seq: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    cutoffs_s: Sequence[int] = (10, 20, 30),
    ref_decisions_by_cutoff: Mapping[int, CycleDecisionTable] | None = None,
) -> list[dict[str, Any]]:
    """Report cumulative 10/20/30 s performance under the exact frozen threshold."""
    rows: list[dict[str, Any]] = []
    for cut in cutoffs_s:
        dec_cut = aggregate_cycle_decisions(scores_df, bundle, calibration, max_rel_t0_s=float(cut))
        ref_dec = ref_decisions_by_cutoff.get(int(cut)) if ref_decisions_by_cutoff is not None else None
        met = strip_internal_metric_fields(
            compute_phase4_metrics(
                bundle.cycles,
                y,
                dec_cut,
                eval_mask,
                event_ids,
                is_first_tire,
                pos_seq,
                cfg,
                calibration=calibration,
                ref_decisions=ref_dec,
            )
        )
        met["cutoff_s"] = int(cut)
        rows.append(met)
    return rows


# ---------------------------------------------------------------------------
# Outer/Inner Time-Forward Folds and Feedback Isolation Modes (Section 3.2)
# ---------------------------------------------------------------------------


def build_outer_and_inner_folds(
    starts: np.ndarray,
    days: np.ndarray,
    y: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    feedback_mode: str = "ideal_historical_labels",
    feedback_delay_days: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build outer weekly folds with strict inner historical weeks (0/0/1/2) and feedback isolation.

    Feedback modes:
      - ``frozen_initial``: fit=[0, 3), cal=[3, 6) normal; zero use of later QC labels.
      - ``ideal_historical_labels``: all historical labels strictly before outer eval_start visible.
      - ``delayed_feedback``: only labels with ``day < eval_start - feedback_delay_days`` are visible;
        unverified cycles in ``[eval_start - delay, eval_start)`` are never filtered using future labels.
    """
    cycle_fold, event_ids, is_first, pos_seq, base_folds = build_rolling_fold_assignments(
        starts, days, y, cfg
    )
    rcfg = cfg["splits"]["rolling"]
    first_eval_day = int(rcfg["eval_start_days"][0])
    cal_days = int(rcfg["cal_days"])
    week_days = int(rcfg.get("inner_week_days", 7))
    delay = max(0, int(feedback_delay_days)) if feedback_mode == "delayed_feedback" else 0

    enriched: list[dict[str, Any]] = []
    for fs in base_folds:
        ev_start = int(fs["eval_start_day"])
        cal_start = int(fs["cal_start_day"])

        if feedback_mode == "frozen_initial":
            fit_mask = fs["fit_frozen"].copy()
            cal_mask = fs["cal_frozen"].copy()
            vis_cutoff_day = int(cfg["splits"]["fixed"]["cal_end_day"])
            unverified_in_cal = 0
        elif feedback_mode == "ideal_historical_labels":
            fit_mask = fs["fit_ideal"].copy()
            cal_mask = fs["cal_ideal"].copy()
            vis_cutoff_day = ev_start
            unverified_in_cal = 0
        elif feedback_mode == "delayed_feedback":
            vis_cutoff_day = ev_start - delay
            # Only apply y == 0 filter where feedback has arrived (day < vis_cutoff_day).
            # Cycles in [vis_cutoff_day, ev_start) do NOT inspect future labels y.
            known_ok = np.where(days < vis_cutoff_day, y == 0, True)
            fit_mask = (days < cal_start) & known_ok
            cal_mask = (days >= cal_start) & (days < ev_start) & known_ok
            unverified_in_cal = int(np.sum(cal_mask & (days >= vis_cutoff_day)))
        else:
            raise ValueError(f"Unsupported feedback_mode: {feedback_mode!r}")

        # Complete historical weeks strictly inside fit segment AND with visible feedback.
        inner_limit_day = cal_start if feedback_mode != "delayed_feedback" else min(cal_start, vis_cutoff_day)
        inner_folds: list[dict[str, Any]] = []
        if feedback_mode != "frozen_initial" and first_eval_day + week_days <= inner_limit_day:
            gap_sec = float(cfg["splits"]["event_gap_sec"])
            n_cycles = len(days)
            n_inner_slots = (inner_limit_day - first_eval_day) // week_days
            # Mask out all labels not visible at outer decision time (day >= vis_cutoff_day).
            y_vis = np.where(days < vis_cutoff_day, y, 0)
            in_ev_ids, _, _ = assign_leak_events(starts, y_vis, gap_sec)

            def _inner_slot(day_val: int) -> int:
                if day_val < first_eval_day:
                    return -1
                if day_val >= first_eval_day + n_inner_slots * week_days:
                    return n_inner_slots
                return (day_val - first_eval_day) // week_days

            inner_cycle_slot = np.array([_inner_slot(int(d)) for d in days], dtype=np.int64)
            ev_slot_map: dict[int, int] = {}
            ev_span_map: dict[int, tuple[int, int]] = {}
            ev_cross_inner: set[int] = set()
            ev_max_day_map: dict[int, int] = {}

            for ev in np.unique(in_ev_ids[in_ev_ids > 0]):
                ev_int = int(ev)
                idx = np.flatnonzero(in_ev_ids == ev_int)
                first_pos = int(idx[int(np.argmin(starts[idx]))])
                slot_first = _inner_slot(int(days[first_pos]))
                slots_all = {_inner_slot(int(days[j])) for j in idx}
                ev_slot_map[ev_int] = slot_first
                ev_span_map[ev_int] = (int(np.min(starts[idx])), int(np.max(starts[idx])))
                ev_max_day_map[ev_int] = int(np.max(days[idx]))
                if len(slots_all) > 1:
                    ev_cross_inner.add(ev_int)
                    # Keep cross-boundary event intact in its first tire's inner week if all tires < inner_limit_day.
                    if 0 <= slot_first < n_inner_slots and ev_max_day_map[ev_int] < inner_limit_day:
                        inner_cycle_slot[idx] = slot_first
                    else:
                        # Event began before first_eval_day or straddles inner_limit_day: never split into inner eval.
                        inner_cycle_slot[idx] = -1

            for w_slot in range(n_inner_slots):
                cur_start = first_eval_day + w_slot * week_days
                cur_end = cur_start + week_days
                in_cal_start = cur_start - cal_days
                # Historical label visibility at inner decision day cur_start.
                in_vis_day = (
                    min(cur_start - delay, vis_cutoff_day)
                    if feedback_mode == "delayed_feedback"
                    else cur_start
                )
                in_known_ok = np.where(days < in_vis_day, y_vis == 0, True)

                # Isolate intact visible events from inner fit/cal strictly using labels visible by in_vis_day.
                blocked_in_pre = np.zeros(n_cycles, dtype=bool)
                in_isolated_cnt = 0
                if feedback_mode == "ideal_historical_labels":
                    for ev_int, ev_slot in ev_slot_map.items():
                        lo_s, hi_s = ev_span_map[ev_int]
                        in_ev_span = (in_ev_ids == ev_int) | ((starts >= lo_s) & (starts <= hi_s))
                        if ev_slot >= w_slot:
                            if np.any(in_ev_span & (days < cur_start)):
                                in_isolated_cnt += 1
                            blocked_in_pre |= in_ev_span
                        elif ev_int in ev_cross_inner:
                            if np.any(in_ev_span & (days < cur_start)):
                                in_isolated_cnt += 1
                            blocked_in_pre |= in_ev_span
                else:
                    y_in_vis = np.where(days < in_vis_day, y_vis, 0)
                    vis_ev_ids, _, _ = assign_leak_events(starts, y_in_vis, gap_sec)
                    for ev in np.unique(vis_ev_ids[vis_ev_ids > 0]):
                        idx_v = np.flatnonzero(vis_ev_ids == int(ev))
                        lo_s, hi_s = int(np.min(starts[idx_v])), int(np.max(starts[idx_v]))
                        in_ev_span = (vis_ev_ids == int(ev)) | ((starts >= lo_s) & (starts <= hi_s))
                        if np.any(days[idx_v] >= in_cal_start):
                            blocked_in_pre |= in_ev_span
                            in_isolated_cnt += 1

                in_fit = (days < in_cal_start) & in_known_ok & (~blocked_in_pre)
                in_cal = (days >= in_cal_start) & (days < cur_start) & in_known_ok & (~blocked_in_pre)
                in_eval = inner_cycle_slot == w_slot
                in_unverified_cal = int(np.sum(in_cal & (days >= in_vis_day)))

                if np.any(in_eval):
                    inner_folds.append(
                        {
                            "inner_fold_id": w_slot + 1,
                            "eval_start_day": cur_start,
                            "eval_end_day": cur_end,
                            "cal_start_day": in_cal_start,
                            "label_visible_before_day": in_vis_day,
                            "fit_mask": in_fit,
                            "cal_mask": in_cal,
                            "eval_mask": in_eval,
                            "unverified_in_cal_n": in_unverified_cal,
                            "cross_boundary_events_isolated": in_isolated_cnt,
                        }
                    )

        enriched.append(
            {
                **fs,
                "feedback_mode": feedback_mode,
                "feedback_delay_days": delay,
                "label_visible_before_day": vis_cutoff_day,
                "fit_mask": fit_mask,
                "cal_mask": cal_mask,
                "unverified_in_cal_n": unverified_in_cal,
                "inner_folds": inner_folds,
                "n_inner_weeks": len(inner_folds),
            }
        )
    return cycle_fold, event_ids, is_first, pos_seq, enriched


# ---------------------------------------------------------------------------
# Inner-Fold Candidate Selection (Section 3.3)
# ---------------------------------------------------------------------------


def select_candidate_from_inner_folds(
    inner_rows: Sequence[Mapping[str, Any]],
    configs: Sequence[RouteConfigSpec],
    cfg: Mapping[str, Any],
    *,
    default_config_id: str,
    n_inner_weeks: int,
) -> tuple[str, str]:
    """Select one candidate strictly from completed inner historical weeks per Section 3.3."""
    min_weeks = int(cfg["splits"]["rolling"].get("min_inner_weeks_for_selection", 2))
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    if n_inner_weeks < min_weeks or not inner_rows:
        return default_config_id, f"insufficient_inner_weeks({n_inner_weeks}<{min_weeks})_use_default"

    df = pd.DataFrame(inner_rows)
    a1_sub = df[df["config_id"] == "A1_r20"]
    if a1_sub.empty:
        return default_config_id, "missing_inner_A1_reference_use_default"

    a1_first_tires = int(a1_sub["first_tires"].sum())
    if a1_first_tires <= 0:
        return default_config_id, "no_positive_events_in_inner_weeks_use_default"

    a1_first_hit = int(a1_sub["first_hit"].sum())
    a1_scorable = int(a1_sub["scorable"].sum())
    cfg_map = {c.config_id: c for c in configs if _is_selectable_candidate(c)}

    eligible: list[dict[str, Any]] = []
    for cid, part in df.groupby("config_id"):
        cid_str = str(cid)
        if cid_str not in cfg_map:
            continue
        if len(part) < min_weeks:
            continue
        if not bool(part["rank_resolution_sufficient"].all()):
            continue
        tot_sc = int(part["scorable"].sum())
        tot_fp = int(part["fp"].sum())
        if tot_sc <= 0 or tot_sc < a1_scorable:
            continue
        fp_rate = 1000.0 * tot_fp / float(tot_sc)
        if fp_rate > target_fp:
            continue
        tot_fh = int(part["first_hit"].sum())
        if tot_fh < a1_first_hit:
            continue

        # Pool ALL raw paired first-tire deltas across inner weeks (never median of weekly medians).
        raw_deltas: list[float] = []
        raw_col = (
            "paired_deltas_s"
            if "paired_deltas_s" in part.columns
            else ("_paired_deltas_s" if "_paired_deltas_s" in part.columns else None)
        )
        if raw_col is not None:
            for item in part[raw_col].tolist():
                if isinstance(item, (Sequence, np.ndarray)) and not isinstance(item, (str, bytes)):
                    raw_deltas.extend(float(v) for v in item if math.isfinite(float(v)))
        else:
            for _, r_row in part.iterrows():
                p_n = r_row.get("paired_first_hit_n")
                if p_n is not None and pd.notna(p_n) and int(p_n) <= 0:
                    continue
                val = r_row.get("median_earlier_vs_ref_s", float("nan"))
                if val is not None and pd.notna(val) and math.isfinite(float(val)):
                    raw_deltas.append(float(val))

        eligible.append(
            {
                "cid": cid_str,
                "tot_fh": tot_fh,
                "fp_rate_r": round(fp_rate, 4),
                "raw_deltas": raw_deltas,
                "med_earlier_r": round(float(np.median(raw_deltas)), 3) if raw_deltas else None,
                "comp_dim": int(cfg_map[cid_str].complexity_dim),
            }
        )

    if not eligible:
        return default_config_id, "no_inner_candidate_passed_gates_use_default"

    # Sequential priority: 1) first_hit desc, 2) fp_rate asc, 3) pooled raw paired lead time desc
    # (skipping candidates with empty paired intersection without imputing 0.0), 4) fewer inputs.
    max_fh = max(e["tot_fh"] for e in eligible)
    top_fh = [e for e in eligible if e["tot_fh"] == max_fh]
    min_fp_r = min(e["fp_rate_r"] for e in top_fh)
    top_fp = [e for e in top_fh if e["fp_rate_r"] == min_fp_r]

    if len(top_fp) > 1:
        paired_only = [e for e in top_fp if e["med_earlier_r"] is not None]
        unpaired_only = [e for e in top_fp if e["med_earlier_r"] is None]
        if paired_only:
            max_med = max(float(e["med_earlier_r"]) for e in paired_only)
            best_paired = [e for e in paired_only if float(e["med_earlier_r"]) == max_med]
            top_time = best_paired + unpaired_only
        else:
            top_time = top_fp
    else:
        top_time = top_fp

    top_time.sort(key=lambda e: (e["comp_dim"], 0 if e["cid"] == default_config_id else 1, e["cid"]))
    best_id = str(top_time[0]["cid"])
    return best_id, f"selected_from_{n_inner_weeks}_inner_weeks"


# ---------------------------------------------------------------------------
# Lazy Route Loader (B/C/D make_model() factories)
# ---------------------------------------------------------------------------


def load_route_models(
    routes: Sequence[str],
    cfg: Mapping[str, Any],
    *,
    strict: bool = False,
) -> tuple[dict[str, JointRouteModel], dict[str, str]]:
    """Lazily load requested route models via each module's make_model() factory."""
    max_cfgs = int(cfg["selection"].get("max_configs_per_route", 12))
    loaded: dict[str, JointRouteModel] = {}
    status: dict[str, str] = {}

    for raw_r in routes:
        r = str(raw_r).strip().upper()
        if r == "A":
            loaded["A"] = RouteABaselineModel(include_r30=True)
            status["A"] = "loaded"
            continue
        mod_path = ROUTE_MODULE_MAP.get(r)
        if mod_path is None:
            raise ValueError(f"Unknown route {r!r}; expected one of A, B, C, D")
        try:
            mod = importlib.import_module(mod_path)
        except ModuleNotFoundError as exc:
            msg = f"module_not_found:{mod_path}"
            status[r] = msg
            LOGGER.warning("Route %s unavailable (%s)", r, msg)
            if strict:
                raise RuntimeError(msg) from exc
            continue

        factory = getattr(mod, "make_model", None)
        if not callable(factory):
            msg = f"missing_make_model_factory:{mod_path}"
            status[r] = msg
            if strict:
                raise RuntimeError(msg)
            continue

        model = factory()
        if not isinstance(model, JointRouteModel):
            msg = f"invalid_protocol:{mod_path}"
            status[r] = msg
            if strict:
                raise TypeError(msg)
            continue

        cfgs = model.list_configs()
        if len(cfgs) > max_cfgs:
            raise ValueError(f"Route {r} returned {len(cfgs)} configs, exceeding cap {max_cfgs}")
        if not any(c.is_default_start for c in cfgs):
            raise ValueError(f"Route {r} must mark at least one config with is_default_start=True")
        loaded[r] = model
        status[r] = f"loaded({len(cfgs)}_configs)"
    return loaded, status


# ---------------------------------------------------------------------------
# Streaming Single-Config Evaluator (Memory-Safe)
# ---------------------------------------------------------------------------


def evaluate_config_on_split(
    model: JointRouteModel,
    config: RouteConfigSpec,
    fit_bundle: JointInputBundle,
    cal_bundle: JointInputBundle,
    eval_bundle: JointInputBundle,
    y_eval: np.ndarray,
    ev_ids_eval: np.ndarray,
    is_first_eval: np.ndarray,
    pos_seq_eval: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    fold_id: int = 0,
    seed: int = 42,
    ref_decisions: CycleDecisionTable | None = None,
    prior_cal_map: dict[str, JointCalibrationState] | None = None,
    include_fallback: bool = True,
    include_cutoffs: bool = True,
) -> dict[str, Any]:
    """Fit, score, calibrate, and immediately aggregate one config (native + optional A_r20 fallback)."""
    fit_res = model.fit(fit_bundle, config, seed=seed)

    fit_scores = model.score(fit_bundle, fit_res)
    validate_per_time_scores(fit_scores, fit_bundle, config)
    cal_scores = model.score(cal_bundle, fit_res)
    validate_per_time_scores(cal_scores, cal_bundle, config)
    eval_scores = model.score(eval_bundle, fit_res)
    validate_per_time_scores(eval_scores, eval_bundle, config)

    eval_mask_all = np.ones(eval_bundle.n_cycles, dtype=bool)
    cutoffs = tuple(int(x) for x in cfg["timing"]["p4a_cutoffs_s"])
    variants_out: dict[str, dict[str, Any]] = {}

    eval_modes = [("native", False)]
    if include_fallback and config.route != "A":
        eval_modes.append(("with_a_r20_fallback", True))

    for mode_label, use_fb in eval_modes:
        if use_fb:
            f_sc = build_a_r20_fallback_scores(fit_scores, fit_bundle, config)
            c_sc = build_a_r20_fallback_scores(cal_scores, cal_bundle, config)
            e_sc = build_a_r20_fallback_scores(eval_scores, eval_bundle, config)
        else:
            f_sc, c_sc, e_sc = fit_scores, cal_scores, eval_scores

        scale_mode = _resolve_scale_mode(config, use_fb, f_sc)
        vkey = f"{fit_bundle.machine}|{config.route}|{config.config_id}|{scale_mode}|fb={int(use_fb)}"
        prior_cal = prior_cal_map.get(vkey) if prior_cal_map is not None else None

        cal_state = calibrate_joint_scores(
            f_sc,
            c_sc,
            fit_bundle,
            cal_bundle,
            config,
            cfg,
            fit_applicable=fit_res.applicable,
            with_fallback=use_fb,
            prior_valid_calibration=prior_cal,
            fold_id=fold_id,
        )
        if prior_cal_map is not None and cal_state.rank_resolution_sufficient and math.isfinite(cal_state.threshold):
            prior_cal_map[vkey] = cal_state

        dec = aggregate_cycle_decisions(e_sc, eval_bundle, cal_state)
        met = compute_phase4_metrics(
            eval_bundle.cycles,
            y_eval,
            dec,
            eval_mask_all,
            ev_ids_eval,
            is_first_eval,
            pos_seq_eval,
            cfg,
            calibration=cal_state,
            ref_decisions=ref_decisions,
        )
        cut_rows = (
            evaluate_cumulative_cutoffs(
                e_sc,
                eval_bundle,
                y_eval,
                cal_state,
                eval_mask_all,
                ev_ids_eval,
                is_first_eval,
                pos_seq_eval,
                cfg,
                cutoffs_s=cutoffs,
            )
            if include_cutoffs
            else []
        )
        restart_flag = eval_bundle.cycles["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
        restart_stab = compute_regime_stability(
            y_eval,
            dec,
            ~restart_flag,
            restart_flag,
            is_first_eval,
            cfg,
            regime_name="restart_vs_continuous",
            pre_label="continuous",
            post_label="restart",
        )
        variants_out[mode_label] = {
            "calibration": cal_state,
            "decisions": dec,
            "metrics": met,
            "cutoffs": cut_rows,
            "restart_stability": restart_stab,
        }

    # Explicit drop of large per-timestamp frames on return.
    return {
        "fit_result": fit_res,
        "variants": variants_out,
    }


def _stitch_decisions_template(
    machine: str,
    route: str,
    config_id: str,
    cycle_idx: np.ndarray,
) -> CycleDecisionTable:
    n = len(cycle_idx)
    return CycleDecisionTable(
        machine=machine,
        route=route,
        config_id=config_id,
        cycle_idx=cycle_idx.copy(),
        scorable=np.zeros(n, dtype=bool),
        alarm=np.zeros(n, dtype=bool),
        decision_status=np.full(n, "insufficient_info", dtype=object),
        max_score=np.full(n, np.nan, dtype=np.float64),
        first_alarm_rel_t0_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_abs_time_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_branch=np.full(n, "none", dtype=object),
        first_alarm_timing_label=np.full(n, "none", dtype=object),
        trigger_source=np.full(n, "none", dtype=object),
        fallback_used=np.zeros(n, dtype=bool),
        unscorable_reason=np.full(n, "", dtype=object),
        threshold=float("nan"),
        calibration_status="pooled",
        rank_resolution_sufficient=True,
    )


def _assign_stitched_slice(dst: CycleDecisionTable, mask: np.ndarray, src: CycleDecisionTable) -> None:
    dst.scorable[mask] = src.scorable
    dst.alarm[mask] = src.alarm
    dst.decision_status[mask] = src.decision_status
    dst.max_score[mask] = src.max_score
    dst.first_alarm_rel_t0_s[mask] = src.first_alarm_rel_t0_s
    dst.first_alarm_abs_time_s[mask] = src.first_alarm_abs_time_s
    dst.first_alarm_branch[mask] = src.first_alarm_branch
    dst.first_alarm_timing_label[mask] = src.first_alarm_timing_label
    dst.trigger_source[mask] = src.trigger_source
    dst.fallback_used[mask] = src.fallback_used
    dst.unscorable_reason[mask] = src.unscorable_reason
    dst.rank_resolution_sufficient = bool(dst.rank_resolution_sufficient and src.rank_resolution_sufficient)


# ---------------------------------------------------------------------------
# A0 Baseline Verification + A1 Rolling Baseline Runner (--baseline)
# ---------------------------------------------------------------------------


def verify_a0_baselines(
    a0_dev_metrics: Mapping[str, Mapping[str, Any]],
    a0_pooled: Mapping[str, Any],
    a0_r30_metrics: Mapping[str, Mapping[str, Any]],
    cu412_stability: Mapping[str, Any],
    cu119_cluster_audit: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Verify exact reproduction of Section 3.1 and Step 1 baseline facts."""
    exp = cfg.get("baseline_expected", {})
    rows: list[dict[str, Any]] = []

    def _check_dict(check_name: str, machine: str, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
        devs: list[str] = []
        for k, ev in expected.items():
            av = actual.get(k)
            if isinstance(ev, int):
                if av is None or int(av) != int(ev):
                    devs.append(f"{k}:actual={av}_vs_exp={ev}")
            else:
                if av is None or not math.isfinite(float(av)) or abs(round(float(av), 2) - round(float(ev), 2)) > 0.015:
                    devs.append(f"{k}:actual={av}_vs_exp={ev}")
        rows.append(
            {
                "check": check_name,
                "machine": machine,
                "status": "EXACT_MATCH" if not devs else "DEVIATION",
                "deviations": ";".join(devs) if devs else "none",
                "summary": json.dumps(
                    {k: actual.get(k) for k in expected},
                    ensure_ascii=False,
                ),
            }
        )

    for mc in ("CU109", "CU119", "CU308"):
        if mc in exp and mc in a0_dev_metrics:
            _check_dict("A0_r20", mc, a0_dev_metrics[mc], exp[mc])
        r30_exp = exp.get("r30_control", {}).get(mc)
        if r30_exp and mc in a0_r30_metrics:
            _check_dict("A0_r30_control", mc, a0_r30_metrics[mc], r30_exp)

    if "pooled_dev" in exp:
        _check_dict("A0_pooled_dev_and_median_t0", "POOLED_DEV", a0_pooled, exp["pooled_dev"])

    if "CU412" in exp:
        _check_dict("A0_CU412_shift_stability", "CU412", cu412_stability, exp["CU412"])

    # Section 5 critical audit: CU119 4-tire cluster hits only Tire 4 -> NOT first-tire hit.
    c_devs: list[str] = []
    if int(cu119_cluster_audit.get("cluster_n_tires", 0)) != 4:
        c_devs.append(f"cluster_n_tires={cu119_cluster_audit.get('cluster_n_tires')}")
    if bool(cu119_cluster_audit.get("first_tire_alarm", True)):
        c_devs.append("first_tire_incorrectly_alarmed")
    if not bool(cu119_cluster_audit.get("last_tire_alarm", False)):
        c_devs.append("tire4_not_alarmed")
    if bool(cu119_cluster_audit.get("counted_as_first_hit", True)):
        c_devs.append("miscounted_as_first_hit")
    rows.append(
        {
            "check": "CU119_four_tire_cluster_first_miss",
            "machine": "CU119",
            "status": "EXACT_MATCH" if not c_devs else "DEVIATION",
            "deviations": ";".join(c_devs) if c_devs else "none",
            "summary": json.dumps(cu119_cluster_audit, ensure_ascii=False),
        }
    )
    return pd.DataFrame(rows)


def _collect_manifest_meta(root: Path, cfg: Mapping[str, Any], source_files: Sequence[str]) -> dict[str, Any]:
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        git_head = "unknown"
    hashes: dict[str, str] = {}
    for rel in source_files:
        p = root / rel
        if p.exists():
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "interface_version": INTERFACE_VERSION,
        "git_head": git_head,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "source_sha256": hashes,
        "config": dict(cfg),
    }


def _load_authorized_telemetries(
    root: Path,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, MachineTelemetry], list[str], list[str]]:
    dev_machines = [str(m) for m in cfg["scope"]["dev_machines"]]
    shift_machines = [str(m) for m in cfg["scope"]["shift_stress_machines"]]
    all_machines = dev_machines + shift_machines
    assert_scope_allowed(all_machines, cfg)
    tel_by_mc = {mc: load_machine_telemetry(mc, root, cfg) for mc in all_machines}
    return tel_by_mc, dev_machines, shift_machines


def run_joint_baseline_check(
    root: Path,
    cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    telemetry_by_mc: Mapping[str, MachineTelemetry] | None = None,
) -> dict[str, Any]:
    """Run Step-1 A0 exact reproduction, 4-metric verification, CU412 shift, and A1 rolling baseline."""
    if telemetry_by_mc is None:
        tel_by_mc, dev_machines, shift_machines = _load_authorized_telemetries(root, cfg)
    else:
        dev_machines = [str(m) for m in cfg["scope"]["dev_machines"]]
        shift_machines = [str(m) for m in cfg["scope"]["shift_stress_machines"]]
        assert_scope_allowed(dev_machines + shift_machines, cfg)
        tel_by_mc = dict(telemetry_by_mc)
    all_machines = dev_machines + shift_machines
    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    shift_day = int(cfg["splits"]["cu412_shift_day"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])
    seed = int(cfg.get("seed", 42))

    model_a = RouteABaselineModel(include_r30=True)
    cfg_a0_r20 = make_r20_config("A0_r20", is_default_start=True)
    cfg_a0_r30 = make_r30_config("A0_r30")
    cfg_a1_r20 = make_r20_config("A1_r20", is_default_start=True)
    cfg_a1_r30 = make_r30_config("A1_r30")

    fixed_bundles: dict[str, JointInputBundle] = {}
    a0_r20_metrics_by_mc: dict[str, dict[str, Any]] = {}
    a0_r30_metrics_by_mc: dict[str, dict[str, Any]] = {}
    a0_metric_rows: list[dict[str, Any]] = []
    cutoff_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    cycle_audit_parts: list[pd.DataFrame] = []
    cu119_cluster_audit: dict[str, Any] = {}
    cu412_shift_row: dict[str, Any] = {}

    # 1. Fixed-split A0_r20 and A0_r30 across dev machines and CU412.
    for mc in all_machines:
        tel = tel_by_mc[mc]
        fit_mask = (tel.days < fit_end) & (tel.y == 0)
        cal_mask = (tel.days >= fit_end) & (tel.days < cal_end) & (tel.y == 0)
        eval_mask = tel.days >= eval_start
        ev_ids, is_first, pos_seq = assign_leak_events(tel.starts, tel.y, gap_sec)

        fit_ref = fit_joint_reference(tel, fit_mask, cfg)
        full_b = extract_joint_bundle(tel, fit_ref, cfg, split_role="full", fold_id=0)
        fixed_bundles[mc] = full_b

        fit_b = full_b.subset(fit_mask, split_role="fit", fold_id=0)
        cal_b = full_b.subset(cal_mask, split_role="cal", fold_id=0)
        eval_b = full_b.subset(eval_mask, split_role="eval", fold_id=0)
        y_ev = tel.y[eval_mask]
        ev_ev = ev_ids[eval_mask]
        first_ev = is_first[eval_mask]
        pseq_ev = pos_seq[eval_mask]

        res_r20 = evaluate_config_on_split(
            model_a,
            cfg_a0_r20,
            fit_b,
            cal_b,
            eval_b,
            y_ev,
            ev_ev,
            first_ev,
            pseq_ev,
            cfg,
            fold_id=0,
            seed=seed,
            include_fallback=False,
            include_cutoffs=True,
        )["variants"]["native"]

        res_r30 = evaluate_config_on_split(
            model_a,
            cfg_a0_r30,
            fit_b,
            cal_b,
            eval_b,
            y_ev,
            ev_ev,
            first_ev,
            pseq_ev,
            cfg,
            fold_id=0,
            seed=seed,
            ref_decisions=res_r20["decisions"],
            include_fallback=False,
            include_cutoffs=True,
        )["variants"]["native"]

        if mc in dev_machines:
            a0_r20_metrics_by_mc[mc] = res_r20["metrics"]
            a0_r30_metrics_by_mc[mc] = res_r30["metrics"]
        a0_metric_rows.append(strip_internal_metric_fields(res_r20["metrics"]))
        a0_metric_rows.append(strip_internal_metric_fields(res_r30["metrics"]))
        cutoff_rows.extend(res_r20["cutoffs"])
        cutoff_rows.extend(res_r30["cutoffs"])
        stability_rows.append(res_r20["restart_stability"])
        stability_rows.append(res_r30["restart_stability"])

        # CU119 4-tire cluster event audit (aggregate event-level stats only).
        if mc == "CU119":
            dec20: CycleDecisionTable = res_r20["decisions"]
            for eid in np.unique(ev_ev[ev_ev > 0]):
                idx_e = np.flatnonzero(ev_ev == eid)
                if idx_e.size == 4:
                    alarms_e = dec20.alarm[idx_e]
                    first_e = first_ev[idx_e]
                    cu119_cluster_audit = {
                        "event_id": int(eid),
                        "cluster_n_tires": int(idx_e.size),
                        "first_tire_alarm": bool(alarms_e[np.flatnonzero(first_e)[0]]) if np.any(first_e) else False,
                        "tires_1_to_3_alarm_n": int(np.sum(alarms_e[:3])),
                        "last_tire_alarm": bool(alarms_e[-1]),
                        "event_hit": bool(np.any(alarms_e)),
                        "counted_as_first_hit": bool(np.any(first_e & alarms_e)),
                    }
                    break

        if mc == "CU412":
            ev_days = eval_b.cycles["day"].to_numpy(dtype=np.int64)
            cu412_shift_row = compute_regime_stability(
                y_ev,
                res_r20["decisions"],
                ev_days < shift_day,
                ev_days >= shift_day,
                first_ev,
                cfg,
                regime_name="cu412_dec4_shift",
                pre_label="pre_dec4",
                post_label="post_dec4",
            )
            stability_rows.append(cu412_shift_row)
            stability_rows.append(
                compute_regime_stability(
                    y_ev,
                    res_r30["decisions"],
                    ev_days < shift_day,
                    ev_days >= shift_day,
                    first_ev,
                    cfg,
                    regime_name="cu412_dec4_shift",
                    pre_label="pre_dec4",
                    post_label="post_dec4",
                )
            )

        dec20 = res_r20["decisions"]
        dec30 = res_r30["decisions"]
        cycle_audit_parts.append(
            pd.DataFrame(
                {
                    "machine": eval_b.cycles["machine"],
                    "cycle_idx": eval_b.cycles["cycle_idx"],
                    "start_sec": eval_b.cycles["start_sec"],
                    "day": eval_b.cycles["day"],
                    "date": eval_b.cycles["date"],
                    "y": y_ev,
                    "event_id": ev_ev,
                    "is_first_tire": first_ev,
                    "pos_seq": pseq_ev,
                    "a0_r20_scorable": dec20.scorable,
                    "a0_r20_alarm": dec20.alarm,
                    "a0_r20_score": dec20.max_score,
                    "a0_r20_threshold": dec20.threshold,
                    "a0_r20_rel_t0_s": dec20.first_alarm_rel_t0_s,
                    "a0_r20_unscorable_reason": dec20.unscorable_reason,
                    "a0_r30_scorable": dec30.scorable,
                    "a0_r30_alarm": dec30.alarm,
                    "a0_r30_score": dec30.max_score,
                }
            )
        )

    a0_pooled_r20 = pool_phase4_metrics([a0_r20_metrics_by_mc[m] for m in dev_machines], cfg, label="POOLED_DEV")
    a0_pooled_r30 = pool_phase4_metrics([a0_r30_metrics_by_mc[m] for m in dev_machines], cfg, label="POOLED_DEV")
    a0_metric_rows.append(a0_pooled_r20)
    a0_metric_rows.append(a0_pooled_r30)

    verify_df = verify_a0_baselines(
        a0_r20_metrics_by_mc,
        a0_pooled_r20,
        a0_r30_metrics_by_mc,
        cu412_shift_row,
        cu119_cluster_audit,
        cfg,
    )

    # 2. Rolling-fold A1_r20 and A1_r30 across configured feedback modes on dev machines.
    a1_fold_rows: list[dict[str, Any]] = []
    a1_pooled_rows: list[dict[str, Any]] = []

    for fb_spec in cfg["splits"]["feedback_modes"]:
        fb_name = str(fb_spec["name"])
        fb_kind = str(fb_spec["kind"])
        fb_delay = int(fb_spec.get("delay_days", 0))
        pooled_r20_mc: list[dict[str, Any]] = []
        pooled_r30_mc: list[dict[str, Any]] = []

        for mc in dev_machines:
            tel = tel_by_mc[mc]
            _, ev_ids, is_first, pos_seq, outer_folds = build_outer_and_inner_folds(
                tel.starts,
                tel.days,
                tel.y,
                cfg,
                feedback_mode=fb_kind,
                feedback_delay_days=fb_delay,
            )
            stitched_r20 = _stitch_decisions_template(mc, "A", "A1_r20", tel.cycle_idx)
            stitched_r30 = _stitch_decisions_template(mc, "A", "A1_r30", tel.cycle_idx)
            all_eval_mask = np.zeros(len(tel.starts), dtype=bool)
            prior_cal_map: dict[str, JointCalibrationState] = {}

            for fs in outer_folds:
                fid = int(fs["fold_id"])
                ev_m = fs["eval_mask"]
                if not np.any(ev_m):
                    continue
                all_eval_mask |= ev_m
                fit_m = fs["fit_mask"]
                cal_m = fs["cal_mask"]

                if fb_kind == "frozen_initial":
                    base_b = fixed_bundles[mc]
                    fit_b = base_b.subset(fit_m, split_role="fit", fold_id=fid)
                    cal_b = base_b.subset(cal_m, split_role="cal", fold_id=fid)
                    eval_b = base_b.subset(ev_m, split_role="eval", fold_id=fid)
                else:
                    if int(np.sum(fit_m)) < 10:
                        fref = fixed_bundles[mc].fit_ref
                    else:
                        fref = fit_joint_reference(tel, fit_m, cfg)
                    need_m = fit_m | cal_m | ev_m
                    fold_b = extract_joint_bundle(tel, fref, cfg, cycle_mask=need_m, split_role="fold", fold_id=fid)
                    need_pos = np.flatnonzero(need_m)
                    fit_b = fold_b.subset(fit_m[need_pos], split_role="fit", fold_id=fid)
                    cal_b = fold_b.subset(cal_m[need_pos], split_role="cal", fold_id=fid)
                    eval_b = fold_b.subset(ev_m[need_pos], split_role="eval", fold_id=fid)

                res20 = evaluate_config_on_split(
                    model_a,
                    cfg_a1_r20,
                    fit_b,
                    cal_b,
                    eval_b,
                    tel.y[ev_m],
                    ev_ids[ev_m],
                    is_first[ev_m],
                    pos_seq[ev_m],
                    cfg,
                    fold_id=fid,
                    seed=seed,
                    prior_cal_map=prior_cal_map,
                    include_fallback=False,
                    include_cutoffs=False,
                )["variants"]["native"]

                res30 = evaluate_config_on_split(
                    model_a,
                    cfg_a1_r30,
                    fit_b,
                    cal_b,
                    eval_b,
                    tel.y[ev_m],
                    ev_ids[ev_m],
                    is_first[ev_m],
                    pos_seq[ev_m],
                    cfg,
                    fold_id=fid,
                    seed=seed,
                    ref_decisions=res20["decisions"],
                    prior_cal_map=prior_cal_map,
                    include_fallback=False,
                    include_cutoffs=False,
                )["variants"]["native"]

                _assign_stitched_slice(stitched_r20, ev_m, res20["decisions"])
                _assign_stitched_slice(stitched_r30, ev_m, res30["decisions"])

                for res_obj in (res20, res30):
                    row = strip_internal_metric_fields(res_obj["metrics"])
                    row.update(
                        {
                            "feedback_mode": fb_name,
                            "fold_id": fid,
                            "eval_start_day": int(fs["eval_start_day"]),
                            "n_inner_weeks": int(fs["n_inner_weeks"]),
                            "unverified_in_cal_n": int(fs["unverified_in_cal_n"]),
                            "cross_boundary_isolated": int(fs["cross_boundary_events_isolated"]),
                        }
                    )
                    a1_fold_rows.append(row)

            p20 = compute_phase4_metrics(
                fixed_bundles[mc].cycles,
                tel.y,
                stitched_r20,
                all_eval_mask,
                ev_ids,
                is_first,
                pos_seq,
                cfg,
            )
            p30 = compute_phase4_metrics(
                fixed_bundles[mc].cycles,
                tel.y,
                stitched_r30,
                all_eval_mask,
                ev_ids,
                is_first,
                pos_seq,
                cfg,
                ref_decisions=stitched_r20,
            )
            pooled_r20_mc.append(p20)
            pooled_r30_mc.append(p30)
            for p_obj in (p20, p30):
                clean = strip_internal_metric_fields(p_obj)
                clean["feedback_mode"] = fb_name
                a1_pooled_rows.append(clean)

        for plist in (pooled_r20_mc, pooled_r30_mc):
            pr = pool_phase4_metrics(plist, cfg, label="POOLED_DEV")
            pr["feedback_mode"] = fb_name
            a1_pooled_rows.append(pr)

    a0_metrics_df = pd.DataFrame(a0_metric_rows)
    a0_cutoffs_df = pd.DataFrame(cutoff_rows)
    a0_stability_df = pd.DataFrame(stability_rows)
    a1_folds_df = pd.DataFrame(a1_fold_rows)
    a1_pooled_df = pd.DataFrame(a1_pooled_rows)
    cluster_df = pd.DataFrame([cu119_cluster_audit]) if cu119_cluster_audit else pd.DataFrame()
    cycle_audit_df = pd.concat(cycle_audit_parts, ignore_index=True)

    out_dir = output_dir if output_dir is not None else (root / cfg["outputs"]["experiments_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    exports = {
        "baseline_a0_verification.csv": verify_df,
        "baseline_a0_four_metrics.csv": a0_metrics_df,
        "baseline_a0_cutoffs_10_20_30.csv": a0_cutoffs_df,
        "baseline_a0_stability.csv": a0_stability_df,
        "baseline_a0_cu119_cluster_audit.csv": cluster_df,
        "baseline_a1_rolling_folds.csv": a1_folds_df,
        "baseline_a1_rolling_pooled.csv": a1_pooled_df,
    }
    for fname, frame in exports.items():
        frame.to_csv(out_dir / fname, index=False, float_format="%.6g", encoding="utf-8")
    cycle_audit_df.to_parquet(out_dir / "baseline_cycle_scores.parquet", index=False)

    all_exact = bool((verify_df["status"] == "EXACT_MATCH").all()) if not verify_df.empty else False
    manifest = {
        **_collect_manifest_meta(
            root,
            cfg,
            (
                "configs/joint_core.yaml",
                "src/capsule_leak_pred/features/joint_inputs.py",
                "src/capsule_leak_pred/evaluation/joint_selection.py",
                "scripts/joint_selection.py",
            ),
        ),
        "mode": "baseline",
        "authorized_machines_loaded": all_machines,
        "excluded_frozen_machines": list(cfg["scope"]["excluded_frozen_machines"]),
        "input_cycle_counts": {mc: int(len(tel_by_mc[mc].starts)) for mc in all_machines},
        "channel_availability": {mc: fixed_bundles[mc].channel_availability.to_dict() for mc in all_machines},
        "a0_verification_all_exact": all_exact,
    }
    (out_dir / "baseline_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "verification": verify_df,
        "a0_metrics": a0_metrics_df,
        "a0_cutoffs": a0_cutoffs_df,
        "a0_stability": a0_stability_df,
        "cu119_cluster": cluster_df,
        "a1_folds": a1_folds_df,
        "a1_pooled": a1_pooled_df,
    }


# ---------------------------------------------------------------------------
# Full Joint Selection Replay Across Routes A, B, C, D
# ---------------------------------------------------------------------------


def run_joint_selection_study(
    root: Path,
    cfg: Mapping[str, Any],
    *,
    routes: Sequence[str] = ("A", "B", "C", "D"),
    feedback_modes: Sequence[str] | None = None,
    strict_routes: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Phase 4 joint selection replay (outer/inner folds, selection, CU412 shift)."""
    tel_by_mc, dev_machines, _ = _load_authorized_telemetries(root, cfg)
    baseline_res = run_joint_baseline_check(
        root,
        cfg,
        output_dir=output_dir,
        telemetry_by_mc=tel_by_mc,
    )
    if not baseline_res["manifest"]["a0_verification_all_exact"]:
        LOGGER.error("A0 baseline verification failed; halting full replay and candidate ranking per Section 3.3")
        out_dir = output_dir if output_dir is not None else (root / cfg["outputs"]["experiments_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        halted_manifest = {
            **_collect_manifest_meta(
                root,
                cfg,
                (
                    "configs/joint_core.yaml",
                    "src/capsule_leak_pred/features/joint_inputs.py",
                    "src/capsule_leak_pred/evaluation/joint_selection.py",
                    "scripts/joint_selection.py",
                ),
            ),
            "mode": "halted_a0_mismatch",
            "halted_before_ranking": True,
            "route_status": {},
            "feedback_modes_run": [],
            "a0_verification_all_exact": False,
        }
        (out_dir / "run_manifest.json").write_text(
            json.dumps(halted_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        empty_df = pd.DataFrame()
        return {
            "manifest": halted_manifest,
            "baseline": baseline_res,
            "halted_before_ranking": True,
            "route_status": {},
            "ledger": empty_df,
            "outer_folds": empty_df,
            "outer_pooled": empty_df,
            "cutoffs": empty_df,
            "stability": empty_df,
            "selection_log": empty_df,
            "cu412_shift": empty_df,
        }

    loaded_models, route_status = load_route_models(routes, cfg, strict=strict_routes)

    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    shift_day = int(cfg["splits"]["cu412_shift_day"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])
    seed = int(cfg.get("seed", 42))

    # Pre-extract fixed-split bundles once per machine (reused for frozen_initial and CU412).
    fixed_bundles: dict[str, JointInputBundle] = {}
    for mc, tel in tel_by_mc.items():
        f_m = (tel.days < fit_end) & (tel.y == 0)
        fref = fit_joint_reference(tel, f_m, cfg)
        fixed_bundles[mc] = extract_joint_bundle(tel, fref, cfg, split_role="full", fold_id=0)

    selected_fb_specs = list(cfg["splits"]["feedback_modes"])
    if feedback_modes is not None:
        allow_fb = set(feedback_modes)
        selected_fb_specs = [f for f in selected_fb_specs if str(f["name"]) in allow_fb]

    model_a = RouteABaselineModel(include_r30=True)
    cfg_a1_r20 = make_r20_config("A1_r20", is_default_start=True)

    # All non-A configs + Route A configs; exclude control-only configs (A_r30) from selection pools.
    route_configs: dict[str, list[RouteConfigSpec]] = {
        r: m.list_configs() for r, m in loaded_models.items()
    }
    selectable_route_configs: dict[str, list[RouteConfigSpec]] = {
        r: [c for c in cfgs if _is_selectable_candidate(c)]
        for r, cfgs in route_configs.items()
    }
    default_by_route: dict[str, str] = {
        r: next(c.config_id for c in cfgs if c.is_default_start)
        for r, cfgs in selectable_route_configs.items()
    }
    selectable_all_configs = [c for cfgs in selectable_route_configs.values() for c in cfgs]

    ledger_rows: list[dict[str, Any]] = []
    outer_fold_rows: list[dict[str, Any]] = []
    outer_pooled_rows: list[dict[str, Any]] = []
    cutoff_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    frozen_winner_by_mc_route: dict[tuple[str, str], str] = {}

    for fb_spec in selected_fb_specs:
        fb_name = str(fb_spec["name"])
        fb_kind = str(fb_spec["kind"])
        fb_delay = int(fb_spec.get("delay_days", 0))

        for mc in dev_machines:
            tel = tel_by_mc[mc]
            _, ev_ids, is_first, pos_seq, outer_folds = build_outer_and_inner_folds(
                tel.starts,
                tel.days,
                tel.y,
                cfg,
                feedback_mode=fb_kind,
                feedback_delay_days=fb_delay,
            )
            all_eval_mask = np.zeros(len(tel.starts), dtype=bool)
            prior_cal_map: dict[str, JointCalibrationState] = {}

            # Stitched unique-cycle accumulators per (route, config_id, eval_variant) and selected policies.
            stitched_map: dict[tuple[str, str, str], CycleDecisionTable] = {}
            stitched_a1 = _stitch_decisions_template(mc, "A", "A1_r20", tel.cycle_idx)
            selected_stitched: dict[str, CycleDecisionTable] = {}

            for fs in outer_folds:
                fid = int(fs["fold_id"])
                ev_m = fs["eval_mask"]
                if not np.any(ev_m):
                    continue
                all_eval_mask |= ev_m
                fit_m = fs["fit_mask"]
                cal_m = fs["cal_mask"]

                if fb_kind == "frozen_initial":
                    base_b = fixed_bundles[mc]
                    fit_b = base_b.subset(fit_m, split_role="fit", fold_id=fid)
                    cal_b = base_b.subset(cal_m, split_role="cal", fold_id=fid)
                    eval_b = base_b.subset(ev_m, split_role="eval", fold_id=fid)
                else:
                    fref = (
                        fit_joint_reference(tel, fit_m, cfg)
                        if int(np.sum(fit_m)) >= 10
                        else fixed_bundles[mc].fit_ref
                    )
                    need_m = fit_m | cal_m | ev_m
                    fold_b = extract_joint_bundle(tel, fref, cfg, cycle_mask=need_m, split_role="fold", fold_id=fid)
                    need_pos = np.flatnonzero(need_m)
                    fit_b = fold_b.subset(fit_m[need_pos], split_role="fit", fold_id=fid)
                    cal_b = fold_b.subset(cal_m[need_pos], split_role="cal", fold_id=fid)
                    eval_b = fold_b.subset(ev_m[need_pos], split_role="eval", fold_id=fid)

                # Same-fold A1_r20 reference.
                a1_out = evaluate_config_on_split(
                    model_a,
                    cfg_a1_r20,
                    fit_b,
                    cal_b,
                    eval_b,
                    tel.y[ev_m],
                    ev_ids[ev_m],
                    is_first[ev_m],
                    pos_seq[ev_m],
                    cfg,
                    fold_id=fid,
                    seed=seed,
                    prior_cal_map=prior_cal_map,
                    include_fallback=False,
                    include_cutoffs=False,
                )["variants"]["native"]
                a1_dec: CycleDecisionTable = a1_out["decisions"]
                _assign_stitched_slice(stitched_a1, ev_m, a1_dec)

                # Inner-fold evaluation strictly inside outer fit segment (0/0/1/2 weeks).
                inner_metrics_all: list[dict[str, Any]] = []
                inner_folds = fs["inner_folds"]
                for ifs in inner_folds:
                    in_fit_m = ifs["fit_mask"]
                    in_cal_m = ifs["cal_mask"]
                    in_ev_m = ifs["eval_mask"]
                    if int(np.sum(in_fit_m)) < 10 or not np.any(in_ev_m):
                        continue
                    in_ref = fit_joint_reference(tel, in_fit_m, cfg)
                    in_need = in_fit_m | in_cal_m | in_ev_m
                    in_b = extract_joint_bundle(
                        tel,
                        in_ref,
                        cfg,
                        cycle_mask=in_need,
                        split_role="inner_fold",
                        fold_id=-int(ifs["inner_fold_id"]),
                    )
                    in_pos = np.flatnonzero(in_need)
                    ib_fit = in_b.subset(in_fit_m[in_pos], split_role="fit", fold_id=-int(ifs["inner_fold_id"]))
                    ib_cal = in_b.subset(in_cal_m[in_pos], split_role="cal", fold_id=-int(ifs["inner_fold_id"]))
                    ib_ev = in_b.subset(in_ev_m[in_pos], split_role="eval", fold_id=-int(ifs["inner_fold_id"]))

                    in_a1 = evaluate_config_on_split(
                        model_a,
                        cfg_a1_r20,
                        ib_fit,
                        ib_cal,
                        ib_ev,
                        tel.y[in_ev_m],
                        ev_ids[in_ev_m],
                        is_first[in_ev_m],
                        pos_seq[in_ev_m],
                        cfg,
                        fold_id=-int(ifs["inner_fold_id"]),
                        seed=seed,
                        include_fallback=False,
                        include_cutoffs=False,
                    )["variants"]["native"]
                    in_a1_row = strip_internal_metric_fields(in_a1["metrics"])
                    in_a1_row["inner_fold_id"] = int(ifs["inner_fold_id"])
                    in_a1_row["paired_deltas_s"] = []
                    inner_metrics_all.append(in_a1_row)

                    for r_name, r_model in loaded_models.items():
                        for c_spec in selectable_route_configs[r_name]:
                            in_res = evaluate_config_on_split(
                                r_model,
                                c_spec,
                                ib_fit,
                                ib_cal,
                                ib_ev,
                                tel.y[in_ev_m],
                                ev_ids[in_ev_m],
                                is_first[in_ev_m],
                                pos_seq[in_ev_m],
                                cfg,
                                fold_id=-int(ifs["inner_fold_id"]),
                                seed=seed,
                                ref_decisions=in_a1["decisions"],
                                include_fallback=False,
                                include_cutoffs=False,
                            )["variants"]["native"]
                            in_row = strip_internal_metric_fields(in_res["metrics"])
                            in_row["inner_fold_id"] = int(ifs["inner_fold_id"])
                            in_row["paired_deltas_s"] = list(in_res["metrics"].get("_paired_deltas_s", []))
                            inner_metrics_all.append(in_row)

                # Inner selection per route and across all routes (symmetric comparison; A_r30 excluded).
                chosen_per_route: dict[str, tuple[str, str]] = {}
                for r_name in loaded_models:
                    r_inner = [
                        row for row in inner_metrics_all
                        if row["route"] == r_name or row["config_id"] == "A1_r20"
                    ]
                    chosen_per_route[r_name] = select_candidate_from_inner_folds(
                        r_inner,
                        selectable_route_configs[r_name],
                        cfg,
                        default_config_id=default_by_route[r_name],
                        n_inner_weeks=len(inner_folds),
                    )
                chosen_cross_id, chosen_cross_reason = select_candidate_from_inner_folds(
                    inner_metrics_all,
                    selectable_all_configs,
                    cfg,
                    default_config_id=default_by_route.get("A", "A_r20"),
                    n_inner_weeks=len(inner_folds),
                )

                # Stream outer evaluation per config (immediate aggregation -> low RAM).
                fold_native_decisions: dict[str, CycleDecisionTable] = {}
                for r_name, r_model in loaded_models.items():
                    for c_spec in route_configs[r_name]:
                        ev_out = evaluate_config_on_split(
                            r_model,
                            c_spec,
                            fit_b,
                            cal_b,
                            eval_b,
                            tel.y[ev_m],
                            ev_ids[ev_m],
                            is_first[ev_m],
                            pos_seq[ev_m],
                            cfg,
                            fold_id=fid,
                            seed=seed,
                            ref_decisions=a1_dec,
                            prior_cal_map=prior_cal_map,
                            include_fallback=True,
                            include_cutoffs=True,
                        )
                        fit_r: RouteFitResult = ev_out["fit_result"]
                        nat_cal: JointCalibrationState = ev_out["variants"]["native"]["calibration"]
                        ledger_rows.append(
                            {
                                "feedback_mode": fb_name,
                                "machine": mc,
                                "fold_id": fid,
                                "route": r_name,
                                "config_id": c_spec.config_id,
                                "input_group": c_spec.input_group,
                                "is_default_start": c_spec.is_default_start,
                                "complexity_dim": c_spec.complexity_dim,
                                "applicable": fit_r.applicable,
                                "fit_status": fit_r.status,
                                "fit_reason": fit_r.reason,
                                "calibration_status": nat_cal.calibration_status,
                                "cal_n_scorable": nat_cal.cal_n_scorable,
                                "rank_resolution_sufficient": nat_cal.rank_resolution_sufficient,
                                "diagnostics_json": json.dumps(fit_r.diagnostics, ensure_ascii=False),
                            }
                        )
                        fold_native_decisions[c_spec.config_id] = ev_out["variants"]["native"]["decisions"]

                        for eval_var, vpayload in ev_out["variants"].items():
                            key = (r_name, c_spec.config_id, eval_var)
                            if key not in stitched_map:
                                stitched_map[key] = _stitch_decisions_template(
                                    mc, r_name, c_spec.config_id, tel.cycle_idx
                                )
                            _assign_stitched_slice(stitched_map[key], ev_m, vpayload["decisions"])

                            row = strip_internal_metric_fields(vpayload["metrics"])
                            row.update(
                                {
                                    "feedback_mode": fb_name,
                                    "eval_variant": eval_var,
                                    "fold_id": fid,
                                    "eval_start_day": int(fs["eval_start_day"]),
                                    "n_inner_weeks": int(fs["n_inner_weeks"]),
                                    "is_inner_selected_for_route": c_spec.config_id == chosen_per_route[r_name][0],
                                    "is_inner_selected_cross_route": c_spec.config_id == chosen_cross_id,
                                }
                            )
                            outer_fold_rows.append(row)

                            for crow in vpayload["cutoffs"]:
                                crow["feedback_mode"] = fb_name
                                crow["eval_variant"] = eval_var
                                crow["fold_id"] = fid
                                cutoff_rows.append(crow)

                            stab = dict(vpayload["restart_stability"])
                            stab["feedback_mode"] = fb_name
                            stab["eval_variant"] = eval_var
                            stab["fold_id"] = fid
                            stability_rows.append(stab)

                # Stitch selected policies onto unique outer eval cycles.
                for r_name, (cid, creason) in chosen_per_route.items():
                    pol_key = f"selected_route_{r_name}"
                    if pol_key not in selected_stitched:
                        selected_stitched[pol_key] = _stitch_decisions_template(mc, r_name, pol_key, tel.cycle_idx)
                    if cid in fold_native_decisions:
                        _assign_stitched_slice(selected_stitched[pol_key], ev_m, fold_native_decisions[cid])
                    selection_rows.append(
                        {
                            "feedback_mode": fb_name,
                            "machine": mc,
                            "fold_id": fid,
                            "scope": f"route_{r_name}",
                            "n_inner_weeks": len(inner_folds),
                            "selected_config_id": cid,
                            "selection_reason": creason,
                        }
                    )
                    if fb_kind == "ideal_historical_labels" and fid == len(outer_folds):
                        frozen_winner_by_mc_route[(mc, r_name)] = cid

                if "selected_cross_route" not in selected_stitched:
                    selected_stitched["selected_cross_route"] = _stitch_decisions_template(
                        mc, "ALL", "selected_cross_route", tel.cycle_idx
                    )
                if chosen_cross_id in fold_native_decisions:
                    _assign_stitched_slice(
                        selected_stitched["selected_cross_route"],
                        ev_m,
                        fold_native_decisions[chosen_cross_id],
                    )
                selection_rows.append(
                    {
                        "feedback_mode": fb_name,
                        "machine": mc,
                        "fold_id": fid,
                        "scope": "cross_route",
                        "n_inner_weeks": len(inner_folds),
                        "selected_config_id": chosen_cross_id,
                        "selection_reason": chosen_cross_reason,
                    }
                )

            # Compute unique-cycle pooled outer metrics per config and per selected policy.
            for (r_name, cid, eval_var), st_dec in stitched_map.items():
                p_met = strip_internal_metric_fields(
                    compute_phase4_metrics(
                        fixed_bundles[mc].cycles,
                        tel.y,
                        st_dec,
                        all_eval_mask,
                        ev_ids,
                        is_first,
                        pos_seq,
                        cfg,
                        ref_decisions=stitched_a1,
                    )
                )
                p_met["feedback_mode"] = fb_name
                p_met["eval_variant"] = eval_var
                p_met["policy_type"] = "fixed_candidate"
                outer_pooled_rows.append(p_met)

            for pol_key, st_dec in selected_stitched.items():
                p_met = strip_internal_metric_fields(
                    compute_phase4_metrics(
                        fixed_bundles[mc].cycles,
                        tel.y,
                        st_dec,
                        all_eval_mask,
                        ev_ids,
                        is_first,
                        pos_seq,
                        cfg,
                        ref_decisions=stitched_a1,
                    )
                )
                p_met["feedback_mode"] = fb_name
                p_met["eval_variant"] = "native"
                p_met["policy_type"] = "inner_selected_strategy"
                outer_pooled_rows.append(p_met)

    # Frozen CU412 shift stress test (never alters dev selection).
    cu412_rows: list[dict[str, Any]] = []
    if "CU412" in tel_by_mc:
        tel412 = tel_by_mc["CU412"]
        b412 = fixed_bundles["CU412"]
        f_m = (tel412.days < fit_end) & (tel412.y == 0)
        c_m = (tel412.days >= fit_end) & (tel412.days < cal_end) & (tel412.y == 0)
        e_m = tel412.days >= eval_start
        ev412, first412, pseq412 = assign_leak_events(tel412.starts, tel412.y, gap_sec)
        fit412 = b412.subset(f_m, split_role="fit", fold_id=0)
        cal412 = b412.subset(c_m, split_role="cal", fold_id=0)
        eval412 = b412.subset(e_m, split_role="eval", fold_id=0)
        ev_days412 = eval412.cycles["day"].to_numpy(dtype=np.int64)

        for r_name, r_model in loaded_models.items():
            # Test each route's default start plus any dev-selected config on CU412 (A_r30 excluded).
            test_ids = {default_by_route[r_name]}
            for mc in dev_machines:
                if (mc, r_name) in frozen_winner_by_mc_route:
                    test_ids.add(frozen_winner_by_mc_route[(mc, r_name)])
            test_ids -= NON_SELECTABLE_CONTROL_CONFIG_IDS
            for c_spec in route_configs[r_name]:
                if c_spec.config_id not in test_ids or not _is_selectable_candidate(c_spec):
                    continue
                out412 = evaluate_config_on_split(
                    r_model,
                    c_spec,
                    fit412,
                    cal412,
                    eval412,
                    tel412.y[e_m],
                    ev412[e_m],
                    first412[e_m],
                    pseq412[e_m],
                    cfg,
                    fold_id=0,
                    seed=seed,
                    include_fallback=True,
                    include_cutoffs=False,
                )
                for eval_var, vpayload in out412["variants"].items():
                    row412 = compute_regime_stability(
                        tel412.y[e_m],
                        vpayload["decisions"],
                        ev_days412 < shift_day,
                        ev_days412 >= shift_day,
                        first412[e_m],
                        cfg,
                        regime_name="cu412_dec4_shift",
                        pre_label="pre_dec4",
                        post_label="post_dec4",
                    )
                    row412["eval_variant"] = eval_var
                    cu412_rows.append(row412)

    out_dir = output_dir if output_dir is not None else (root / cfg["outputs"]["experiments_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ledger_df = pd.DataFrame(ledger_rows)
    outer_folds_df = pd.DataFrame(outer_fold_rows)
    outer_pooled_df = pd.DataFrame(outer_pooled_rows)
    cutoffs_df = pd.DataFrame(cutoff_rows)
    stability_df = pd.DataFrame(stability_rows)
    selection_df = pd.DataFrame(selection_rows)
    cu412_df = pd.DataFrame(cu412_rows)

    csv_map = {
        "candidate_ledger.csv": ledger_df,
        "outer_fold_metrics.csv": outer_folds_df,
        "outer_pooled_metrics.csv": outer_pooled_df,
        "outer_cutoffs_10_20_30.csv": cutoffs_df,
        "regime_stability.csv": stability_df,
        "inner_selection_log.csv": selection_df,
        "cu412_shift_stability.csv": cu412_df,
    }
    for fname, frame in csv_map.items():
        frame.to_csv(out_dir / fname, index=False, float_format="%.6g", encoding="utf-8")

    manifest = {
        **_collect_manifest_meta(
            root,
            cfg,
            (
                "configs/joint_core.yaml",
                "src/capsule_leak_pred/features/joint_inputs.py",
                "src/capsule_leak_pred/evaluation/joint_selection.py",
                "scripts/joint_selection.py",
                "src/capsule_leak_pred/models/joint_md.py",
                "src/capsule_leak_pred/models/joint_gmm.py",
                "src/capsule_leak_pred/models/joint_fpca.py",
            ),
        ),
        "mode": "full_replay",
        "halted_before_ranking": False,
        "route_status": route_status,
        "feedback_modes_run": [str(f["name"]) for f in selected_fb_specs],
        "a0_verification_all_exact": baseline_res["manifest"]["a0_verification_all_exact"],
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "baseline": baseline_res,
        "halted_before_ranking": False,
        "route_status": route_status,
        "ledger": ledger_df,
        "outer_folds": outer_folds_df,
        "outer_pooled": outer_pooled_df,
        "cutoffs": cutoffs_df,
        "stability": stability_df,
        "selection_log": selection_df,
        "cu412_shift": cu412_df,
    }


__all__ = [
    "NON_SELECTABLE_CONTROL_CONFIG_IDS",
    "ROUTE_MODULE_MAP",
    "BranchScaleParams",
    "CycleDecisionTable",
    "JointCalibrationState",
    "RouteABaselineModel",
    "aggregate_cycle_decisions",
    "build_a_r20_fallback_scores",
    "build_outer_and_inner_folds",
    "calibrate_joint_scores",
    "compare_paired_lead_time",
    "compute_phase4_metrics",
    "compute_regime_stability",
    "compute_unified_scores_array",
    "evaluate_config_on_split",
    "evaluate_cumulative_cutoffs",
    "fit_branch_scalers",
    "load_route_models",
    "make_model",
    "make_r20_config",
    "make_r30_config",
    "pool_phase4_metrics",
    "run_joint_baseline_check",
    "run_joint_selection_study",
    "select_candidate_from_inner_folds",
    "strip_internal_metric_fields",
    "verify_a0_baselines",
]
