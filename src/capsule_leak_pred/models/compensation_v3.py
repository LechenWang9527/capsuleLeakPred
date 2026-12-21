"""Round 3 (v3) hold-stage valve compensation, pressure recovery, and joint anomaly model (W0-W3).

Implements :class:`capsule_leak_pred.evaluation.transfer_v3.CausalScorerV3`,
:class:`capsule_leak_pred.evaluation.transfer_v3.TransferableScorerV3`, and
:class:`capsule_leak_pred.evaluation.transfer_v3.ValveAuditProviderV3` for:
- W0: Label-free valve channel semantic & single-point peak diagnostics
- W1: Hold-stage valve compensation Ridge residual peak & 30s positive-residual cost integral
- W2: Same-stage 5-7s post-action pressure recovery deficit (pred - actual)
- W3: Same-stage same-action joint anomaly min(z_W1, z_W2) emitted strictly at response arrival

Module Dependency Rule
----------------------
Imports shared contracts only from ``capsule_leak_pred.evaluation.transfer_v3``,
``capsule_leak_pred.features.joint_inputs``, ``capsule_leak_pred.features.compensation_v3``,
and ``capsule_leak_pred.models.stage_selection``. Uses only NumPy, Pandas, PyYAML,
and Python standard library (no sklearn/scipy, no machine-ID branching, no label reads).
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
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    INTERFACE_VERSION_V3,
    OPTIONAL_SCORE_COLUMNS_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    CycleDecisionV3,
    RealTimeRouteAModelV3,
    TransferInputV3,
    ValveChannelAuditV3,
    aggregate_cycle_decisions_v3,
    build_not_applicable_score_frame_v3,
    compute_whole_cycle_max_scores_v3,
    merge_supplement_branch_decisions_v3,
    validate_per_time_scores_v3,
)
from capsule_leak_pred.features.compensation_v3 import (
    HOLD_STAGES_V3,
    HoldCompensationSeries,
    StageCompEvalResult,
    StageCompModelParams,
    evaluate_source_ensemble_stage_compensation,
    evaluate_stage_compensation,
    extract_hold_compensation_series,
    fit_stage_compensation_model,
)
from capsule_leak_pred.features.joint_inputs import (
    RouteConfigSpec,
    RouteFitResult,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "compensation_v3.yaml"

BRANCH_KINDS_V3: tuple[str, ...] = (
    "w1_valve_peak",
    "w1_valve_cost_30s",
    "w2_press_recovery",
    "w3_joint_w1_w2",
)

W0_DIAG_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "cycle_idx",
    "start_sec",
    "day",
    "scorable",
    "peak_stage",
    "peak_obs_time_s",
    "peak_arrival_time_s",
    "peak_rel_start_s",
    "is_single_point",
    "neighbor_max_ratio",
    "valve_fresh_at_peak",
    "pressure_fresh_at_peak",
    "pressure_valid_at_peak",
    "hold_valve_fresh_rate",
    "hold_pressure_fresh_rate",
    "w1_peak_score",
    "w1_cost_30s_score",
    "w2_recovery_score",
    "w3_joint_score",
    "max_valid_duration_s",
    "n_actions",
    "n_matched_actions",
    "n_matched_fresh_pressure",
    "reason",
)

_MODEL_PARAM_OVERRIDE_KEYS: tuple[str, ...] = (
    "hold_stages",
    "hold_depressurize_floor_bar",
    "stage_plateau_confirm_points",
    "stage_plateau_min_points",
    "pre_slope_window_s",
    "max_pressure_gap_s",
    "max_action_prev_gap_s",
    "action_pos_delta_quantile",
    "action_merge_window_s",
    "response_window_start_s",
    "response_window_end_s",
    "integral_window_s",
    "integral_min_valid_s",
    "integral_max_gap_s",
    "ridge_alpha",
    "scale_floor",
    "w2_pressure_scale_floor_bar",
    "valve_resolution_min_floor",
    "valve_active_min_std",
    "valve_active_min_p99",
    "min_actions_for_applicable",
    "min_fit_cycles",
    "min_fit_rows",
    "n_prog_bins",
    "min_bin_samples",
    "n_cv_blocks",
    "min_feature_std",
    "min_target_std",
    "require_fresh_valve",
    "w2_require_pressure_fresh",
    "w3_w1_mode",
    "cusum_tolerance_k",
    "supplement_tail_alpha",
    "min_cal_rank_n",
    "single_point_neighbor_s",
    "single_point_neighbor_ratio",
    "transfer_scale_max_ratio",
)


def _default_compensation_v3_config() -> dict[str, Any]:
    """Built-in configuration mirroring configs/compensation_v3.yaml."""
    return {
        "version": 3,
        "route": "W_COMP",
        "study": "transfer_weak_leak_v3",
        "seed": 42,
        "model": {
            "hold_stages": list(HOLD_STAGES_V3),
            "hold_depressurize_floor_bar": 6.0,
            "stage_plateau_confirm_points": 30,
            "stage_plateau_min_points": 3,
            "pre_slope_window_s": 5.0,
            "max_pressure_gap_s": 15.0,
            "max_action_prev_gap_s": 15.0,
            "action_pos_delta_quantile": 0.90,
            "action_merge_window_s": 5.0,
            "response_window_start_s": 5.0,
            "response_window_end_s": 7.0,
            "integral_window_s": 30.0,
            "integral_min_valid_s": 20.0,
            "integral_max_gap_s": 3.0,
            "ridge_alpha": 1.0,
            "scale_floor": 0.25,
            "w2_pressure_scale_floor_bar": 0.02,
            "valve_resolution_min_floor": 0.05,
            "valve_active_min_std": 0.1,
            "valve_active_min_p99": 1.0,
            "min_actions_for_applicable": 10,
            "min_fit_cycles": 5,
            "min_fit_rows": 10,
            "n_prog_bins": 20,
            "min_bin_samples": 5,
            "n_cv_blocks": 3,
            "min_feature_std": 1.0e-8,
            "min_target_std": 1.0e-6,
            "require_fresh_valve": True,
            "w2_require_pressure_fresh": False,
            "w3_w1_mode": "peak",
            "cusum_tolerance_k": 0.5,
            "supplement_tail_alpha": 0.005,
            "min_cal_rank_n": 199,
            "single_point_neighbor_s": 2.0,
            "single_point_neighbor_ratio": 0.5,
            "transfer_scale_max_ratio": 10.0,
        },
        "configs": [
            {
                "config_id": "W1_valve_peak",
                "input_group": "w1_valve_peak",
                "is_default_start": True,
                "complexity_dim": 1,
                "requires_valve_p4a": False,
                "requires_valve_p3b": True,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"branch_kind": "w1_valve_peak"},
                "description": "Hold-stage valve compensation Ridge residual peak standardized per stage on fit fold",
            },
            {
                "config_id": "W1_valve_cost_30s",
                "input_group": "w1_valve_cost_30s",
                "is_default_start": False,
                "complexity_dim": 1,
                "requires_valve_p4a": False,
                "requires_valve_p3b": True,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"branch_kind": "w1_valve_cost_30s"},
                "description": "Hold-stage 30s positive valve residual integral per valid second (<=3s gaps, >=20s valid)",
            },
            {
                "config_id": "W2_press_recovery",
                "input_group": "w2_press_recovery",
                "is_default_start": False,
                "complexity_dim": 2,
                "requires_valve_p4a": False,
                "requires_valve_p3b": True,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"branch_kind": "w2_press_recovery"},
                "description": "Post-action 5-7s pressure recovery deficit (pred - actual) via Ridge on action covariates",
            },
            {
                "config_id": "W3_joint_w1_w2",
                "input_group": "w3_joint_w1_w2",
                "is_default_start": False,
                "complexity_dim": 2,
                "requires_valve_p4a": False,
                "requires_valve_p3b": True,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"branch_kind": "w3_joint_w1_w2"},
                "description": "Same-stage same-action joint anomaly min(z_W1_action, z_W2_response) at response arrival",
            },
        ],
    }


def load_compensation_v3_config(cfg: Mapping[str, Any] | Path | str | None = None) -> dict[str, Any]:
    """Load compensation_v3 configuration from mapping, YAML path, or built-in defaults."""
    base = _default_compensation_v3_config()
    raw: Mapping[str, Any] | None = None
    if cfg is None:
        if DEFAULT_CONFIG_PATH.exists():
            loaded = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected YAML mapping in {DEFAULT_CONFIG_PATH}")
            raw = loaded
    elif isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        raw = loaded
    elif isinstance(cfg, Mapping):
        raw = cfg
    else:
        raise TypeError(f"Unsupported cfg type for compensation_v3: {type(cfg).__name__}")

    if raw is None:
        return base

    out = dict(base)
    model_merged = dict(base["model"])
    has_section = ("model" in raw) or ("configs" in raw) or ("route" in raw)
    if has_section:
        for k in ("version", "route", "study", "seed"):
            if k in raw:
                out[k] = raw[k]
        if isinstance(raw.get("model"), Mapping):
            for mk, mv in raw["model"].items():
                model_merged[str(mk)] = mv
        if isinstance(raw.get("configs"), Sequence):
            out["configs"] = [dict(item) for item in raw["configs"]]
    else:
        for mk, mv in raw.items():
            model_merged[str(mk)] = mv
    out["model"] = model_merged
    return out


@dataclass(frozen=True)
class FittedCompensationStateV3:
    """Frozen fit-fold or equal-weighted source-ensemble state for Route W_COMP."""

    branch_kind: str
    ref_mode: str  # "local_fit" | "source_ensemble"
    hold_stages: tuple[str, ...]
    stage_models: dict[str, StageCompModelParams] = field(default_factory=dict)
    source_stage_models: dict[str, tuple[StageCompModelParams, ...]] = field(default_factory=dict)
    active_stages: tuple[str, ...] = ()
    effective_model_cfg: dict[str, Any] = field(default_factory=dict)
    n_sources_total: int = 1
    n_sources_active: int = 1


def _build_specs_from_cfg(route: str, entries: Sequence[Mapping[str, Any]]) -> list[RouteConfigSpec]:
    specs: list[RouteConfigSpec] = []
    default_count = 0
    for item in entries:
        is_def = bool(item.get("is_default_start", False))
        if is_def:
            default_count += 1
        specs.append(
            RouteConfigSpec(
                route=route,
                config_id=str(item["config_id"]),
                input_group=str(item["input_group"]),
                is_default_start=is_def,
                complexity_dim=int(item.get("complexity_dim", 1)),
                requires_valve_p4a=bool(item.get("requires_valve_p4a", False)),
                requires_valve_p3b=bool(item.get("requires_valve_p3b", True)),
                uses_early_branch=bool(item.get("uses_early_branch", True)),
                uses_late_branch=bool(item.get("uses_late_branch", False)),
                params=dict(item.get("params", {})),
                description=str(item.get("description", "")),
            )
        )
    if default_count != 1:
        raise ValueError(f"HoldCompensationModelV3 must designate exactly 1 default config, got {default_count}")
    return specs


def _resolve_branch_kind(config: RouteConfigSpec) -> str:
    if "branch_kind" in config.params:
        return str(config.params["branch_kind"]).strip().lower()
    grp = str(config.input_group).strip().lower()
    if grp in BRANCH_KINDS_V3:
        return grp
    return str(config.config_id).strip().lower()


def _group_pos_by_cycle(cycle_pos_arr: np.ndarray, n_cycles: int) -> list[np.ndarray]:
    """Group array row positions by cycle_pos in O(M + N)."""
    groups: list[list[int]] = [[] for _ in range(n_cycles)]
    for idx, cp in enumerate(cycle_pos_arr.tolist()):
        if 0 <= int(cp) < n_cycles:
            groups[int(cp)].append(idx)
    return [np.asarray(g, dtype=np.int64) if g else np.empty(0, dtype=np.int64) for g in groups]


def _stage_active_for_branch(params: StageCompModelParams, branch_kind: str) -> bool:
    if branch_kind in ("w1_valve_peak", "w1_valve_cost_30s"):
        return bool(params.w1.active)
    return bool(params.w1.active and params.w2.active)


def _compute_is_single_point(
    series: HoldCompensationSeries,
    st_eval: StageCompEvalResult,
    peak_local_ix: int,
    peak_score: float,
    *,
    neighbor_s: float,
    neighbor_ratio: float,
) -> tuple[bool, float]:
    """Determine whether a positive cycle peak is an isolated single-point spike."""
    if not math.isfinite(peak_score) or peak_score <= 0.0:
        return False, float("nan")

    g_peak = int(st_eval.row_idx[peak_local_ix])
    t_peak = float(series.obs_time_s[g_peak])
    blk_peak = int(series.stage_block_id[g_peak])
    cp_peak = int(series.cycle_pos[g_peak])

    blk_mask = (
        (series.cycle_pos[st_eval.row_idx] == cp_peak)
        & (series.stage_block_id[st_eval.row_idx] == blk_peak)
        & st_eval.w1_eligible
        & np.isfinite(st_eval.w1_z)
    )
    cand_ix = np.flatnonzero(blk_mask)
    if cand_ix.size <= 1:
        return True, float("nan")

    cand_obs = series.obs_time_s[st_eval.row_idx[cand_ix]]
    dt = np.abs(cand_obs - t_peak)
    nb_mask = (dt > 1e-9) & (dt <= float(neighbor_s) + 1e-9)
    if not np.any(nb_mask):
        return True, float("nan")

    nb_max = float(np.max(st_eval.w1_z[cand_ix[nb_mask]]))
    ratio = max(0.0, nb_max) / peak_score
    return bool(ratio < float(neighbor_ratio)), ratio


def _pick_dominant_reason(reasons: Sequence[str]) -> str:
    """Pick the most informative non-empty unscorable reason, avoiding row-0 warmup bias."""
    counts: dict[str, int] = {}
    for raw_r in reasons:
        r = str(raw_r).strip()
        if r:
            counts[r] = counts.get(r, 0) + 1
    if not counts:
        return ""
    for r in counts:
        if r.startswith("target_valve_scale_unsupported"):
            return r
    non_warmup = {
        r: c
        for r, c in counts.items()
        if not r.startswith(("missing_pre_action_pressure", "missing_pressure_target"))
    }
    pool = non_warmup if non_warmup else counts
    return max(pool.items(), key=lambda kv: kv[1])[0]


def _infer_unscorable_cycle_reason(
    cp: int,
    branch_kind: str,
    active_stages: Sequence[str],
    stage_evals: Mapping[str, StageCompEvalResult],
    hold_rows_by_cp: Sequence[np.ndarray],
    stage_rows_by_cp: Mapping[str, Sequence[np.ndarray]],
    stage_acts_by_cp: Mapping[str, Sequence[np.ndarray]],
    anchor_reason: str,
) -> str:
    """Return explicit, non-empty diagnostic reason for a cycle lacking scorable branch output."""
    if hold_rows_by_cp[cp].size == 0:
        return f"no_hold_stage_obs:{anchor_reason}" if anchor_reason else "no_hold_stage_obs"

    w1_reason_pool: list[str] = []
    any_w1_eligible = False
    cost_reason_pool: list[str] = []
    first_act_reason = ""
    saw_action = False
    saw_matched_action = False
    saw_w2_scorable_no_w1 = False

    for st in active_stages:
        st_eval = stage_evals[st]
        loc_ix = stage_rows_by_cp[st][cp]
        if loc_ix.size > 0:
            if np.any(st_eval.w1_eligible[loc_ix]):
                any_w1_eligible = True
            for r in st_eval.w1_reasons[loc_ix].tolist():
                if r:
                    w1_reason_pool.append(str(r))
            for r in st_eval.w1_cost_reasons[loc_ix].tolist():
                if r:
                    cost_reason_pool.append(str(r))

        act_ix = stage_acts_by_cp[st][cp]
        if act_ix.size > 0:
            saw_action = True
            if np.any(st_eval.resp_matched[act_ix]):
                saw_matched_action = True
            if branch_kind == "w3_joint_w1_w2" and np.any(st_eval.w2_scorable[act_ix] & (~st_eval.w3_scorable[act_ix])):
                saw_w2_scorable_no_w1 = True
                first_act_reason = first_act_reason or f"missing_w1_at_action_{st}"
            elif np.any(st_eval.resp_matched[act_ix] & (~st_eval.w2_scorable[act_ix])):
                first_act_reason = first_act_reason or f"missing_w2_prediction_{st}"
            else:
                for r in st_eval.resp_unmatched_reason[act_ix].tolist():
                    if r:
                        first_act_reason = str(r)
                        break

    dominant_w1 = _pick_dominant_reason(w1_reason_pool)
    dominant_cost = _pick_dominant_reason(cost_reason_pool)

    if branch_kind == "w1_valve_peak":
        return dominant_w1 or "unscorable_w1_hold"

    if branch_kind == "w1_valve_cost_30s":
        if dominant_cost:
            return dominant_cost
        if any_w1_eligible:
            return f"insufficient_valid_duration_30s_{active_stages[-1]}"
        return dominant_w1 or "insufficient_valid_duration_30s"

    # W2_press_recovery / W3_joint_w1_w2
    if saw_action:
        if saw_w2_scorable_no_w1 and first_act_reason:
            return first_act_reason
        if saw_matched_action and first_act_reason:
            return first_act_reason
        return first_act_reason or f"no_response_pressure_5_7s_{active_stages[-1]}"
    if any_w1_eligible:
        return "no_valve_action_detected"
    return dominant_w1 or "no_valve_action_detected"


class HoldCompensationModelV3:
    """Route W_COMP model implementing CausalScorerV3, TransferableScorerV3, and ValveAuditProviderV3."""

    route: str = "W_COMP"

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        raw_cfg = load_compensation_v3_config(cfg)
        self._cfg: dict[str, Any] = raw_cfg
        self.route = str(raw_cfg.get("route", "W_COMP"))
        self._model_cfg: dict[str, Any] = dict(raw_cfg["model"])
        self._specs: list[RouteConfigSpec] = _build_specs_from_cfg(self.route, raw_cfg.get("configs", []))

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return pre-registered W1/W2/W3 candidate configurations."""
        return list(self._specs)

    def _effective_model_cfg(self, config: RouteConfigSpec) -> dict[str, Any]:
        eff = dict(self._model_cfg)
        for key in _MODEL_PARAM_OVERRIDE_KEYS:
            if key in config.params:
                eff[key] = config.params[key]
        return eff

    def _fit_stage_dict(
        self,
        train_input: TransferInputV3,
        eff_cfg: Mapping[str, Any],
    ) -> tuple[HoldCompensationSeries | None, dict[str, StageCompModelParams], str]:
        if train_input.n_cycles == 0 or (
            train_input.observations is not None and train_input.observations.empty
        ):
            return None, {}, "empty_train_observations"
        if (not train_input.metadata.valve_present) or (
            str(train_input.metadata.valve_semantic_status).strip().lower() == "unavailable"
        ):
            return None, {}, "valve_missing_or_unavailable"

        train_series = extract_hold_compensation_series(train_input, eff_cfg)
        if train_series.n_rows == 0:
            return train_series, {}, "no_hold_stage_observations"

        hold_stages = tuple(str(s) for s in eff_cfg.get("hold_stages", HOLD_STAGES_V3))
        stage_models = {
            st: fit_stage_compensation_model(train_series, st, eff_cfg)
            for st in hold_stages
        }
        return train_series, stage_models, "ok"

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit hold-stage W1/W2/W3 models strictly on label-free train_input."""
        del seed
        branch_kind = _resolve_branch_kind(config)
        if branch_kind not in BRANCH_KINDS_V3:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_branch_kind_{branch_kind}",
            )

        eff_cfg = self._effective_model_cfg(config)
        hold_stages = tuple(str(s) for s in eff_cfg.get("hold_stages", HOLD_STAGES_V3))
        train_series, stage_models, pre_reason = self._fit_stage_dict(train_input, eff_cfg)
        if pre_reason != "ok":
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=pre_reason,
                diagnostics={
                    "fit_n_cycles": int(train_input.n_cycles),
                    "valve_semantic_status": str(train_input.metadata.valve_semantic_status),
                },
            )

        active_stages = tuple(st for st in hold_stages if _stage_active_for_branch(stage_models[st], branch_kind))
        stage_diag = {
            st: {
                "w1_active": bool(p.w1.active),
                "w1_reason": p.w1.reason,
                "w2_active": bool(p.w2.active),
                "w2_reason": p.w2.reason,
                "w1": dict(p.w1.diagnostics),
                "w2": dict(p.w2.diagnostics),
            }
            for st, p in stage_models.items()
        }
        assert train_series is not None

        if not active_stages:
            any_w1 = any(p.w1.active for p in stage_models.values())
            if not any_w1:
                reason = next((p.w1.reason for p in stage_models.values() if p.w1.reason), "valve_inactive_or_constant_in_fit")
            else:
                reason = next(
                    (p.w2.reason for p in stage_models.values() if p.w1.active and not p.w2.active and p.w2.reason),
                    "insufficient_w2_actions_or_responses",
                )
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=reason,
                diagnostics={
                    "fit_n_cycles": int(train_input.n_cycles),
                    "branch_kind": branch_kind,
                    "valve_semantic_status": str(train_input.metadata.valve_semantic_status),
                    "stage_status": stage_diag,
                },
            )

        state = FittedCompensationStateV3(
            branch_kind=branch_kind,
            ref_mode="local_fit",
            hold_stages=hold_stages,
            stage_models=stage_models,
            source_stage_models={st: (stage_models[st],) for st in hold_stages},
            active_stages=active_stages,
            effective_model_cfg=eff_cfg,
            n_sources_total=1,
            n_sources_active=1,
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state=state,
            diagnostics={
                "ref_mode": "local_fit",
                "branch_kind": branch_kind,
                "fit_n_cycles": int(train_input.n_cycles),
                "active_stages": list(active_stages),
                "valve_semantic_status": str(train_input.metadata.valve_semantic_status),
                "raw_valve_min": train_series.raw_valve_min,
                "raw_valve_max": train_series.raw_valve_max,
                "raw_valve_std": train_series.raw_valve_std,
                "raw_valve_min_step": train_series.raw_valve_min_step,
                "fresh_rate_hold": train_series.fresh_rate_hold,
                "fresh_rate_p4a": train_series.fresh_rate_p4a,
                "stage_status": stage_diag,
            },
        )

    def fit_from_sources(
        self,
        source_inputs: Sequence[TransferInputV3],
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit equal-weighted source-standardized ensemble strictly on source_inputs (zero target history)."""
        del seed
        branch_kind = _resolve_branch_kind(config)
        if branch_kind not in BRANCH_KINDS_V3:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_branch_kind_{branch_kind}",
            )
        if not source_inputs:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason="empty_source_inputs",
            )

        eff_cfg = self._effective_model_cfg(config)
        hold_stages = tuple(str(s) for s in eff_cfg.get("hold_stages", HOLD_STAGES_V3))
        per_stage_models: dict[str, list[StageCompModelParams]] = {st: [] for st in hold_stages}
        source_reasons: list[str] = []
        active_source_flags: list[bool] = []

        for src_in in source_inputs:
            _, st_dict, pre_reason = self._fit_stage_dict(src_in, eff_cfg)
            if pre_reason != "ok":
                source_reasons.append(pre_reason)
                active_source_flags.append(False)
                continue
            src_active = False
            for st in hold_stages:
                p = st_dict[st]
                if _stage_active_for_branch(p, branch_kind):
                    per_stage_models[st].append(p)
                    src_active = True
            active_source_flags.append(src_active)
            if not src_active:
                r = next((p.w2.reason if p.w1.active else p.w1.reason for p in st_dict.values() if p.w1.reason or p.w2.reason), "source_inactive")
                source_reasons.append(r)

        active_stages = tuple(st for st in hold_stages if len(per_stage_models[st]) > 0)
        n_src_total = len(source_inputs)
        n_src_active = int(sum(active_source_flags))
        if not active_stages:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=source_reasons[0] if source_reasons else "no_active_source_predictors",
                diagnostics={
                    "ref_mode": "source_ensemble",
                    "branch_kind": branch_kind,
                    "n_sources_total": n_src_total,
                    "n_sources_active": 0,
                    "source_reasons": source_reasons,
                },
            )

        src_tuple_map = {st: tuple(per_stage_models[st]) for st in hold_stages}
        state = FittedCompensationStateV3(
            branch_kind=branch_kind,
            ref_mode="source_ensemble",
            hold_stages=hold_stages,
            stage_models={st: per_stage_models[st][0] for st in active_stages},
            source_stage_models=src_tuple_map,
            active_stages=active_stages,
            effective_model_cfg=eff_cfg,
            n_sources_total=n_src_total,
            n_sources_active=n_src_active,
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state=state,
            diagnostics={
                "ref_mode": "source_ensemble",
                "branch_kind": branch_kind,
                "n_sources_total": n_src_total,
                "n_sources_active": n_src_active,
                "active_stages": list(active_stages),
                "active_sources_by_stage": {st: len(per_stage_models[st]) for st in active_stages},
            },
        )

    def _evaluate_stages(
        self,
        eval_series: HoldCompensationSeries,
        state: FittedCompensationStateV3,
        stages: Sequence[str],
    ) -> dict[str, StageCompEvalResult]:
        out: dict[str, StageCompEvalResult] = {}
        for st in stages:
            if state.ref_mode == "source_ensemble":
                out[st] = evaluate_source_ensemble_stage_compensation(
                    eval_series,
                    state.source_stage_models[st],
                    state.effective_model_cfg,
                )
            else:
                out[st] = evaluate_stage_compensation(
                    eval_series,
                    state.stage_models[st],
                    state.effective_model_cfg,
                )
        return out

    def _support_n_for_stage(self, state: FittedCompensationStateV3, stage: str, branch_kind: str) -> float:
        src_list = state.source_stage_models.get(stage)
        if not src_list:
            return float("nan")
        if branch_kind in ("w1_valve_peak", "w1_valve_cost_30s"):
            return float(sum(p.w1.fit_cycle_n for p in src_list if p.w1.active))
        return float(sum(p.w2.fit_matched_n for p in src_list if p.w2.active))

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Compute strictly causal per-timestamp scores conforming to PER_TIME_SCORE_COLUMNS_V3."""
        all_cols = list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3)
        if eval_input.n_cycles == 0:
            return pd.DataFrame(columns=all_cols)

        delay_s = 0.0
        if eval_input.observations is not None and not eval_input.observations.empty:
            delay_s = max(
                0.0,
                float(eval_input.observations["arrival_time_s"].iat[0])
                - float(eval_input.observations["obs_time_s"].iat[0]),
            )

        branch_fallback = _resolve_branch_kind(fit_result.config)
        if (not fit_result.applicable) or fit_result.state is None:
            return build_not_applicable_score_frame_v3(
                eval_input,
                fit_result.config,
                fit_result.reason or "not_applicable",
                branch=branch_fallback,
                ref_version=f"{INTERFACE_VERSION_V3}|{fit_result.config.config_id}|not_applicable",
                arrival_delay_s=delay_s,
            )

        if not isinstance(fit_result.state, FittedCompensationStateV3):
            raise TypeError(f"Expected FittedCompensationStateV3, got {type(fit_result.state)!r}")

        state = fit_result.state
        rv = f"{INTERFACE_VERSION_V3}|{fit_result.config.config_id}|mode={state.ref_mode}|stages={','.join(state.active_stages)}"
        if (not eval_input.metadata.valve_present) or (
            str(eval_input.metadata.valve_semantic_status).strip().lower() == "unavailable"
        ):
            return build_not_applicable_score_frame_v3(
                eval_input,
                fit_result.config,
                "valve_missing_or_unavailable_in_target",
                branch=state.branch_kind,
                ref_version=f"{rv}|unavailable",
                arrival_delay_s=delay_s,
            )

        eval_series = extract_hold_compensation_series(eval_input, state.effective_model_cfg)
        stage_evals = self._evaluate_stages(eval_series, state, state.active_stages)

        n_cycles = eval_input.n_cycles
        cids_all = eval_series.cycle_idx_by_pos
        starts_all = eval_series.start_sec_by_pos
        has_any_scorable = np.zeros(n_cycles, dtype=bool)
        chunks: list[dict[str, np.ndarray]] = []

        timing_lbl_map = {
            "w1_valve_peak": "causal_online_hold",
            "w1_valve_cost_30s": "causal_online_hold_30s",
            "w2_press_recovery": "causal_action_response_5_7s",
            "w3_joint_w1_w2": "causal_joint_action_response",
        }
        t_lbl = timing_lbl_map[state.branch_kind]

        for st in state.active_stages:
            ev = stage_evals[st]
            sup_n = self._support_n_for_stage(state, st, state.branch_kind)
            br_name = f"{state.branch_kind}_{st.lower()}"

            if state.branch_kind == "w1_valve_peak":
                sc_mask = ev.w1_eligible & np.isfinite(ev.w1_z)
                if not np.any(sc_mask):
                    continue
                g_ix = ev.row_idx[sc_mask]
                cpos_k = eval_series.cycle_pos[g_ix]
                cidx_k = eval_series.cycle_idx[g_ix]
                obs_k = eval_series.obs_time_s[g_ix]
                arr_k = eval_series.arrival_time_s[g_ix]
                ev_k = arr_k.copy()
                rel_k = eval_series.rel_t0_s[g_ix]
                raw_k = ev.w1_z[sc_mask]
                aid_k = np.full(raw_k.size, -1, dtype=np.int64)
                act_t_k = np.full(raw_k.size, np.nan, dtype=np.float64)
            elif state.branch_kind == "w1_valve_cost_30s":
                sc_mask = ev.w1_cost_scorable & np.isfinite(ev.w1_cost_z)
                if not np.any(sc_mask):
                    continue
                g_ix = ev.row_idx[sc_mask]
                cpos_k = eval_series.cycle_pos[g_ix]
                cidx_k = eval_series.cycle_idx[g_ix]
                obs_k = eval_series.obs_time_s[g_ix]
                arr_k = eval_series.arrival_time_s[g_ix]
                ev_k = arr_k.copy()
                rel_k = eval_series.rel_t0_s[g_ix]
                raw_k = ev.w1_cost_z[sc_mask]
                aid_k = np.full(raw_k.size, -1, dtype=np.int64)
                act_t_k = np.full(raw_k.size, np.nan, dtype=np.float64)
            else:
                if state.branch_kind == "w2_press_recovery":
                    sc_mask = ev.w2_scorable & np.isfinite(ev.w2_z)
                    raw_src = ev.w2_z
                else:
                    sc_mask = ev.w3_scorable & np.isfinite(ev.w3_z)
                    raw_src = ev.w3_z
                if not np.any(sc_mask):
                    continue
                cpos_k = ev.action_cycle_pos[sc_mask]
                cidx_k = ev.action_cycle_idx[sc_mask]
                obs_k = ev.resp_obs_time_s[sc_mask]
                arr_k = ev.resp_arr_time_s[sc_mask]
                ev_k = ev.resp_evidence_time_s[sc_mask]
                r_ix = ev.resp_row_idx[sc_mask]
                rel_k = np.where(r_ix >= 0, eval_series.rel_t0_s[np.maximum(0, r_ix)], np.nan)
                raw_k = raw_src[sc_mask]
                aid_k = ev.action_id[sc_mask]
                act_t_k = ev.action_obs_time_s[sc_mask]

            k_n = int(raw_k.size)
            has_any_scorable[cpos_k] = True
            chunks.append(
                {
                    "cycle_idx": cidx_k,
                    "branch": np.full(k_n, br_name, dtype=object),
                    "obs_time_s": obs_k,
                    "arrival_time_s": arr_k,
                    "evidence_time_s": ev_k,
                    "rel_t0_s": rel_k,
                    "stage": np.full(k_n, st, dtype=object),
                    "raw_score": raw_k,
                    "scorable": np.ones(k_n, dtype=bool),
                    "reason": np.full(k_n, "", dtype=object),
                    "timing_label": np.full(k_n, t_lbl, dtype=object),
                    "is_applicable": np.ones(k_n, dtype=bool),
                    "support_n": np.full(k_n, sup_n, dtype=np.float64),
                    "action_id": aid_k,
                    "action_time_s": act_t_k,
                    "quarantine_recommended": np.zeros(k_n, dtype=bool),
                }
            )

        unsc_pos = np.flatnonzero(~has_any_scorable)
        if unsc_pos.size > 0:
            hold_rows_by_cp = _group_pos_by_cycle(eval_series.cycle_pos, n_cycles)
            stage_rows_by_cp = {
                st: _group_pos_by_cycle(eval_series.cycle_pos[stage_evals[st].row_idx], n_cycles)
                for st in state.active_stages
            }
            stage_acts_by_cp = {
                st: _group_pos_by_cycle(stage_evals[st].action_cycle_pos, n_cycles)
                for st in state.active_stages
            }
            anch_reasons = (
                eval_input.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
                if "anchor_reason" in eval_input.cycles.columns
                else np.full(n_cycles, "", dtype=object)
            )
            u_reasons = [
                _infer_unscorable_cycle_reason(
                    int(cp),
                    state.branch_kind,
                    state.active_stages,
                    stage_evals,
                    hold_rows_by_cp,
                    stage_rows_by_cp,
                    stage_acts_by_cp,
                    str(anch_reasons[cp]),
                )
                for cp in unsc_pos.tolist()
            ]
            n_u = int(unsc_pos.size)
            u_obs = starts_all[unsc_pos].copy()
            u_arr = u_obs + delay_s
            u_app = np.array(
                [not r.startswith(("target_valve_scale_unsupported", "missing_valve", "valve_missing")) for r in u_reasons],
                dtype=bool,
            )
            chunks.append(
                {
                    "cycle_idx": cids_all[unsc_pos],
                    "branch": np.full(n_u, state.branch_kind, dtype=object),
                    "obs_time_s": u_obs,
                    "arrival_time_s": u_arr,
                    "evidence_time_s": u_arr.copy(),
                    "rel_t0_s": np.full(n_u, np.nan, dtype=np.float64),
                    "stage": np.full(n_u, "UNSCORABLE", dtype=object),
                    "raw_score": np.full(n_u, np.nan, dtype=np.float64),
                    "scorable": np.zeros(n_u, dtype=bool),
                    "reason": np.asarray(u_reasons, dtype=object),
                    "timing_label": np.full(n_u, t_lbl, dtype=object),
                    "is_applicable": u_app,
                    "support_n": np.full(n_u, np.nan, dtype=np.float64),
                    "action_id": np.full(n_u, -1, dtype=np.int64),
                    "action_time_s": np.full(n_u, np.nan, dtype=np.float64),
                    "quarantine_recommended": np.ones(n_u, dtype=bool),
                }
            )

        if not chunks:
            return pd.DataFrame(columns=all_cols)

        merged = {k: (chunks[0][k] if len(chunks) == 1 else np.concatenate([ch[k] for ch in chunks])) for k in chunks[0]}
        total_n = int(merged["cycle_idx"].size)
        order = np.lexsort(
            (
                merged["branch"].astype(str),
                merged["obs_time_s"],
                merged["arrival_time_s"],
                merged["evidence_time_s"],
                merged["cycle_idx"],
            )
        )
        ev_sorted = merged["evidence_time_s"][order]

        return pd.DataFrame(
            {
                "state_key": np.full(total_n, eval_input.state_key, dtype=object),
                "cycle_idx": merged["cycle_idx"][order],
                "config_id": np.full(total_n, fit_result.config.config_id, dtype=object),
                "branch": merged["branch"][order],
                "obs_time_s": merged["obs_time_s"][order],
                "arrival_time_s": merged["arrival_time_s"][order],
                "evidence_time_s": ev_sorted,
                "rel_t0_s": merged["rel_t0_s"][order],
                "stage": merged["stage"][order],
                "raw_score": merged["raw_score"][order],
                "threshold": np.full(total_n, np.nan, dtype=np.float64),
                "scorable": merged["scorable"][order],
                "reason": merged["reason"][order],
                "ref_version": np.full(total_n, rv, dtype=object),
                "machine": np.full(total_n, eval_input.state_key, dtype=object),
                "abs_time_s": ev_sorted.copy(),
                "timing_label": merged["timing_label"][order],
                "fallback_used": np.zeros(total_n, dtype=bool),
                "is_applicable": merged["is_applicable"][order],
                "ref_mode": np.full(total_n, state.ref_mode, dtype=object),
                "support_n": merged["support_n"][order],
                "action_id": merged["action_id"][order],
                "action_time_s": merged["action_time_s"][order],
                "quarantine_recommended": merged["quarantine_recommended"][order],
            },
            columns=all_cols,
        )

    def audit_valve_channel(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> ValveChannelAuditV3:
        """Run label-free W0 valve semantic, freshness, action, and single-point peak audit."""
        eff_cfg = self._effective_model_cfg(fit_result.config)
        if isinstance(fit_result.state, FittedCompensationStateV3):
            eff_cfg = dict(fit_result.state.effective_model_cfg)

        eval_series = extract_hold_compensation_series(eval_input, eff_cfg)
        v_min_std = float(eff_cfg.get("valve_active_min_std", 0.1))
        v_min_p99 = float(eff_cfg.get("valve_active_min_p99", 1.0))
        nb_s = float(eff_cfg.get("single_point_neighbor_s", 2.0))
        nb_ratio = float(eff_cfg.get("single_point_neighbor_ratio", 0.5))

        meta_sem = str(eval_input.metadata.valve_semantic_status).strip().lower()
        valve_present = bool(eval_input.metadata.valve_present) and math.isfinite(eval_series.raw_valve_std)
        if not eval_input.metadata.valve_present or meta_sem == "unavailable":
            sem_cls = "unavailable"
        elif meta_sem in ("control_output_verified", "actual_opening_verified"):
            sem_cls = meta_sem
        else:
            sem_cls = "valve_signal_unverified"

        valve_active = bool(
            fit_result.applicable
            and valve_present
            and math.isfinite(eval_series.raw_valve_std)
            and eval_series.raw_valve_std >= v_min_std
            and math.isfinite(eval_series.raw_valve_max)
            and eval_series.raw_valve_max >= v_min_p99
            and (not math.isfinite(eval_series.fresh_rate_hold) or eval_series.fresh_rate_hold > 0.0)
        )

        n_cycles = eval_input.n_cycles
        if n_cycles == 0:
            return ValveChannelAuditV3(
                state_key=eval_input.state_key,
                valve_present=valve_present,
                valve_active=valve_active,
                semantic_classification=sem_cls,
                value_min=eval_series.raw_valve_min,
                value_max=eval_series.raw_valve_max,
                value_std=eval_series.raw_valve_std,
                min_positive_step=eval_series.raw_valve_min_step,
                fresh_rate_hold=eval_series.fresh_rate_hold,
                fresh_rate_p4a=eval_series.fresh_rate_p4a,
                n_actions_total=0,
                median_valid_duration_s=float("nan"),
                per_cycle_diagnostics=pd.DataFrame(columns=list(W0_DIAG_COLUMNS_V3)),
                notes=f"{sem_cls}: empty eval_input; valve signal does not verify air injection volume.",
            )

        cids_all = eval_series.cycle_idx_by_pos
        starts_all = eval_series.start_sec_by_pos
        days_all = eval_series.day_by_pos
        hold_rows_by_cp = _group_pos_by_cycle(eval_series.cycle_pos, n_cycles)

        if (not fit_result.applicable) or (not isinstance(fit_result.state, FittedCompensationStateV3)):
            rows_na = [
                {
                    "state_key": eval_input.state_key,
                    "cycle_idx": int(cids_all[cp]),
                    "start_sec": float(starts_all[cp]),
                    "day": int(days_all[cp]),
                    "scorable": False,
                    "peak_stage": "NOT_APPLICABLE",
                    "peak_obs_time_s": float("nan"),
                    "peak_arrival_time_s": float("nan"),
                    "peak_rel_start_s": float("nan"),
                    "is_single_point": False,
                    "neighbor_max_ratio": float("nan"),
                    "valve_fresh_at_peak": False,
                    "pressure_fresh_at_peak": False,
                    "pressure_valid_at_peak": False,
                    "hold_valve_fresh_rate": float(np.mean(eval_series.valve_fresh[hold_rows_by_cp[cp]]))
                    if hold_rows_by_cp[cp].size > 0
                    else float("nan"),
                    "hold_pressure_fresh_rate": float(np.mean(eval_series.pressure_fresh[hold_rows_by_cp[cp]]))
                    if hold_rows_by_cp[cp].size > 0
                    else float("nan"),
                    "w1_peak_score": float("nan"),
                    "w1_cost_30s_score": float("nan"),
                    "w2_recovery_score": float("nan"),
                    "w3_joint_score": float("nan"),
                    "max_valid_duration_s": float("nan"),
                    "n_actions": 0,
                    "n_matched_actions": 0,
                    "n_matched_fresh_pressure": 0,
                    "reason": fit_result.reason or "not_applicable",
                }
                for cp in range(n_cycles)
            ]
            return ValveChannelAuditV3(
                state_key=eval_input.state_key,
                valve_present=valve_present,
                valve_active=False,
                semantic_classification=sem_cls,
                value_min=eval_series.raw_valve_min,
                value_max=eval_series.raw_valve_max,
                value_std=eval_series.raw_valve_std,
                min_positive_step=eval_series.raw_valve_min_step,
                fresh_rate_hold=eval_series.fresh_rate_hold,
                fresh_rate_p4a=eval_series.fresh_rate_p4a,
                n_actions_total=0,
                median_valid_duration_s=float("nan"),
                per_cycle_diagnostics=pd.DataFrame(rows_na, columns=list(W0_DIAG_COLUMNS_V3)),
                notes=f"{sem_cls}: compensation branch not applicable ({fit_result.reason}).",
            )

        state = fit_result.state
        stage_evals = self._evaluate_stages(eval_series, state, state.active_stages)
        stage_rows_by_cp = {
            st: _group_pos_by_cycle(eval_series.cycle_pos[stage_evals[st].row_idx], n_cycles)
            for st in state.active_stages
        }
        stage_acts_by_cp = {
            st: _group_pos_by_cycle(stage_evals[st].action_cycle_pos, n_cycles)
            for st in state.active_stages
        }

        diag_rows: list[dict[str, Any]] = []
        total_actions = 0
        dur_samples: list[float] = []

        for cp in range(n_cycles):
            h_ix = hold_rows_by_cp[cp]
            h_v_fr = float(np.mean(eval_series.valve_fresh[h_ix])) if h_ix.size > 0 else float("nan")
            h_p_fr = float(np.mean(eval_series.pressure_fresh[h_ix])) if h_ix.size > 0 else float("nan")

            best_w1 = -float("inf")
            best_stage = "NONE"
            best_local = -1
            best_st_eval: StageCompEvalResult | None = None
            best_g_ix = -1

            max_cost = -float("inf")
            max_dur = -float("inf")
            max_w2 = -float("inf")
            max_w3 = -float("inf")
            n_act = 0
            n_matched = 0
            n_matched_pfr = 0

            for st in state.active_stages:
                ev = stage_evals[st]
                loc_ix = stage_rows_by_cp[st][cp]
                if loc_ix.size > 0:
                    ok_w1 = ev.w1_eligible[loc_ix] & np.isfinite(ev.w1_z[loc_ix])
                    if np.any(ok_w1):
                        sub_loc = loc_ix[ok_w1]
                        sub_z = ev.w1_z[sub_loc]
                        i_max = int(np.argmax(sub_z))
                        z_val = float(sub_z[i_max])
                        if z_val > best_w1:
                            best_w1 = z_val
                            best_stage = st
                            best_local = int(sub_loc[i_max])
                            best_st_eval = ev
                            best_g_ix = int(ev.row_idx[best_local])
                    ok_cost = ev.w1_cost_scorable[loc_ix] & np.isfinite(ev.w1_cost_z[loc_ix])
                    if np.any(ok_cost):
                        max_cost = max(max_cost, float(np.max(ev.w1_cost_z[loc_ix[ok_cost]])))
                    fin_dur = ev.w1_valid_dur_s[loc_ix]
                    fin_dur = fin_dur[np.isfinite(fin_dur)]
                    if fin_dur.size > 0:
                        max_dur = max(max_dur, float(np.max(fin_dur)))

                act_ix = stage_acts_by_cp[st][cp]
                if act_ix.size > 0:
                    n_act += int(act_ix.size)
                    matched_m = ev.resp_matched[act_ix]
                    n_matched += int(np.sum(matched_m))
                    n_matched_pfr += int(np.sum(matched_m & ev.resp_pressure_fresh[act_ix]))
                    ok_w2 = ev.w2_scorable[act_ix] & np.isfinite(ev.w2_z[act_ix])
                    if np.any(ok_w2):
                        max_w2 = max(max_w2, float(np.max(ev.w2_z[act_ix[ok_w2]])))
                    ok_w3 = ev.w3_scorable[act_ix] & np.isfinite(ev.w3_z[act_ix])
                    if np.any(ok_w3):
                        max_w3 = max(max_w3, float(np.max(ev.w3_z[act_ix[ok_w3]])))

            total_actions += n_act
            w1_peak_val = best_w1 if best_g_ix >= 0 else float("nan")
            cost_val = max_cost if math.isfinite(max_cost) else float("nan")
            dur_val = max_dur if math.isfinite(max_dur) else float("nan")
            if math.isfinite(dur_val):
                dur_samples.append(dur_val)
            w2_val = max_w2 if math.isfinite(max_w2) else float("nan")
            w3_val = max_w3 if math.isfinite(max_w3) else float("nan")

            if best_g_ix >= 0 and best_st_eval is not None:
                is_sp, sp_ratio = _compute_is_single_point(
                    eval_series,
                    best_st_eval,
                    best_local,
                    w1_peak_val,
                    neighbor_s=nb_s,
                    neighbor_ratio=nb_ratio,
                )
                pk_obs = float(eval_series.obs_time_s[best_g_ix])
                pk_arr = float(eval_series.arrival_time_s[best_g_ix])
                pk_rel = float(eval_series.rel_start_s[best_g_ix])
                v_fr_pk = bool(eval_series.valve_fresh[best_g_ix])
                p_fr_pk = bool(eval_series.pressure_fresh[best_g_ix])
                p_ok_pk = bool(eval_series.pressure_valid[best_g_ix])
            else:
                is_sp, sp_ratio = False, float("nan")
                pk_obs, pk_arr, pk_rel = float("nan"), float("nan"), float("nan")
                v_fr_pk, p_fr_pk, p_ok_pk = False, False, False

            sc_any = any(math.isfinite(x) for x in (w1_peak_val, cost_val, w2_val, w3_val))
            reason_cp = ""
            if not sc_any:
                reason_cp = _infer_unscorable_cycle_reason(
                    cp,
                    state.branch_kind,
                    state.active_stages,
                    stage_evals,
                    hold_rows_by_cp,
                    stage_rows_by_cp,
                    stage_acts_by_cp,
                    "",
                )

            diag_rows.append(
                {
                    "state_key": eval_input.state_key,
                    "cycle_idx": int(cids_all[cp]),
                    "start_sec": float(starts_all[cp]),
                    "day": int(days_all[cp]),
                    "scorable": sc_any,
                    "peak_stage": best_stage,
                    "peak_obs_time_s": pk_obs,
                    "peak_arrival_time_s": pk_arr,
                    "peak_rel_start_s": pk_rel,
                    "is_single_point": is_sp,
                    "neighbor_max_ratio": sp_ratio,
                    "valve_fresh_at_peak": v_fr_pk,
                    "pressure_fresh_at_peak": p_fr_pk,
                    "pressure_valid_at_peak": p_ok_pk,
                    "hold_valve_fresh_rate": h_v_fr,
                    "hold_pressure_fresh_rate": h_p_fr,
                    "w1_peak_score": w1_peak_val,
                    "w1_cost_30s_score": cost_val,
                    "w2_recovery_score": w2_val,
                    "w3_joint_score": w3_val,
                    "max_valid_duration_s": dur_val,
                    "n_actions": n_act,
                    "n_matched_actions": n_matched,
                    "n_matched_fresh_pressure": n_matched_pfr,
                    "reason": reason_cp,
                }
            )

        med_dur = float(np.median(dur_samples)) if dur_samples else float("nan")
        notes = (
            f"{sem_cls}; active_stages={list(state.active_stages)}; "
            "valve_signal_unverified cannot distinguish command vs actual opening or prove leak volume."
        )
        return ValveChannelAuditV3(
            state_key=eval_input.state_key,
            valve_present=valve_present,
            valve_active=valve_active,
            semantic_classification=sem_cls,
            value_min=eval_series.raw_valve_min,
            value_max=eval_series.raw_valve_max,
            value_std=eval_series.raw_valve_std,
            min_positive_step=eval_series.raw_valve_min_step,
            fresh_rate_hold=eval_series.fresh_rate_hold,
            fresh_rate_p4a=eval_series.fresh_rate_p4a,
            n_actions_total=total_actions,
            median_valid_duration_s=med_dur,
            per_cycle_diagnostics=pd.DataFrame(diag_rows, columns=list(W0_DIAG_COLUMNS_V3)),
            notes=notes,
        )


def make_compensation_model(cfg: Mapping[str, Any] | Path | str | None = None) -> HoldCompensationModelV3:
    """Factory returning HoldCompensationModelV3 implementing CausalScorerV3/TransferableScorerV3/ValveAuditProviderV3."""
    return HoldCompensationModelV3(cfg=cfg)


def summarize_w0_distance_to_threshold(
    audit: ValveChannelAuditV3,
    threshold: float | np.ndarray,
    *,
    score_col: str = "w1_peak_score",
) -> pd.DataFrame:
    """Attach threshold distance (score - threshold and threshold - score) onto W0 per-cycle diagnostics."""
    df = audit.per_cycle_diagnostics.copy()
    if df.empty:
        df["threshold"] = np.empty(0, dtype=np.float64)
        df["excess_above_threshold"] = np.empty(0, dtype=np.float64)
        df["distance_below_threshold"] = np.empty(0, dtype=np.float64)
        return df

    thr_arr = np.broadcast_to(np.asarray(threshold, dtype=np.float64), (len(df),)).copy()
    sc_vals = df[score_col].to_numpy(dtype=np.float64)
    df["threshold"] = thr_arr
    df["excess_above_threshold"] = sc_vals - thr_arr
    df["distance_below_threshold"] = thr_arr - sc_vals
    return df


def _count_unscorable_categories(scores_df: pd.DataFrame, eval_input: TransferInputV3) -> dict[str, int]:
    """Separate calibration/eval unscorable counts into not_applicable, no_action, no_response, and missing_pred."""
    n = eval_input.n_cycles
    counts = {
        "total_cycles": n,
        "scorable_cycles": 0,
        "not_applicable_cycles": 0,
        "no_action_cycles": 0,
        "no_response_cycles": 0,
        "missing_prediction_or_input_cycles": 0,
        "insufficient_duration_cycles": 0,
        "other_unscorable_cycles": 0,
    }
    if n == 0 or scores_df.empty:
        return counts

    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    sc_cids = scores_df.loc[scores_df["scorable"].to_numpy(dtype=bool), "cycle_idx"].to_numpy(dtype=np.int64)
    sc_set = set(sc_cids.tolist())
    counts["scorable_cycles"] = int(len(sc_set))

    unsc_df = scores_df.loc[~scores_df["cycle_idx"].isin(sc_set)]
    reason_by_cid: dict[int, str] = {}
    for cid_v, r_v in zip(unsc_df["cycle_idx"].tolist(), unsc_df["reason"].fillna("").astype(str).tolist(), strict=False):
        if int(cid_v) not in reason_by_cid and r_v:
            reason_by_cid[int(cid_v)] = r_v

    for cid in cids.tolist():
        if int(cid) in sc_set:
            continue
        r = reason_by_cid.get(int(cid), "")
        if "not_applicable" in r or "valve_missing" in r or "valve_inactive" in r or "target_valve_scale_unsupported" in r:
            counts["not_applicable_cycles"] += 1
        elif r.startswith("no_valve_action"):
            counts["no_action_cycles"] += 1
        elif r.startswith(("no_response_pressure", "cross_stage_before_response")):
            counts["no_response_cycles"] += 1
        elif r.startswith("insufficient_valid_duration"):
            counts["insufficient_duration_cycles"] += 1
        elif r:
            counts["missing_prediction_or_input_cycles"] += 1
        else:
            counts["other_unscorable_cycles"] += 1
    return counts


def calibrate_supplement_threshold_v3(
    cal_input: TransferInputV3,
    scorer: HoldCompensationModelV3,
    fit_result: RouteFitResult,
    *,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
) -> dict[str, Any]:
    """Calibrate independent upper-tail 0.5% threshold for a W1/W2/W3 supplement branch."""
    cal_scores_df = scorer.score(cal_input, fit_result)
    validate_per_time_scores_v3(cal_scores_df, cal_input, fit_result.config)
    cyc_max, cyc_sc = compute_whole_cycle_max_scores_v3(cal_scores_df, cal_input)
    counts = _count_unscorable_categories(cal_scores_df, cal_input)

    if not fit_result.applicable:
        return {
            "config_id": fit_result.config.config_id,
            "threshold": float("nan"),
            "ready": False,
            "cal_scorable_n": 0,
            "rank_k": 0,
            "rank_sufficient": False,
            "status": "not_applicable",
            "reason": fit_result.reason,
            "cal_scores_df": cal_scores_df,
            "cal_cycle_max": cyc_max,
            "cal_cycle_scorable": cyc_sc,
            "counts": counts,
        }

    valid_vals = cyc_max[cyc_sc & np.isfinite(cyc_max)]
    thr, n_cal, rank_k, suff = calibrate_order_stat_threshold(
        valid_vals,
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
    )
    ready = bool(suff and math.isfinite(thr))
    reason = "ok" if ready else f"insufficient_cal_rank_n={n_cal}_lt_{int(min_cal_rank_n)}"
    return {
        "config_id": fit_result.config.config_id,
        "threshold": float(thr) if ready else float("nan"),
        "ready": ready,
        "cal_scorable_n": int(n_cal),
        "rank_k": int(rank_k),
        "rank_sufficient": bool(suff),
        "status": "calibrated" if ready else "insufficient_calibration",
        "reason": reason,
        "cal_scores_df": cal_scores_df,
        "cal_cycle_max": cyc_max,
        "cal_cycle_scorable": cyc_sc,
        "counts": counts,
    }


def _fit_robust_center_scale(values: np.ndarray, *, scale_floor: float) -> tuple[float, float, bool]:
    fin = np.asarray(values, dtype=np.float64)
    fin = fin[np.isfinite(fin)]
    if fin.size == 0:
        return float("nan"), float("nan"), False
    med = float(np.median(fin))
    iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25)) if fin.size >= 4 else 0.0
    scale = max(iqr / 1.349, float(scale_floor))
    return med, scale, True


def _extract_optional_col_slice(
    df: pd.DataFrame,
    col: str,
    idx: np.ndarray,
    *,
    kind: str,
    default_scalar: Any,
) -> np.ndarray:
    """Safely slice optional score metadata columns without pandas fillna dtype warnings."""
    n_out = int(idx.size)
    if col not in df.columns:
        dtype_map = {"bool": bool, "int": np.int64, "float": np.float64, "str": object}
        return np.full(n_out, default_scalar, dtype=dtype_map[kind])

    vals = df[col].to_numpy()[idx]
    if kind == "float":
        return np.asarray(vals, dtype=np.float64)
    if kind == "bool":
        if vals.dtype == bool:
            return vals
        return np.array([bool(default_scalar) if pd.isna(v) else bool(v) for v in vals.tolist()], dtype=bool)
    if kind == "int":
        if np.issubdtype(vals.dtype, np.integer):
            return vals.astype(np.int64, copy=False)
        return np.array([int(default_scalar) if pd.isna(v) else int(v) for v in vals.tolist()], dtype=np.int64)
    return np.array(
        [str(default_scalar) if (pd.isna(v) or not str(v).strip()) else str(v) for v in vals.tolist()],
        dtype=object,
    )


def _standardize_branch_score_rows_v3(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    cid_to_pos: Mapping[int, int],
    *,
    joint_config_id: str,
    branch_prefix: str,
    center: float,
    scale: float,
    threshold: float,
    ref_version: str,
    cycle_allow_mask: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Standardize scorable per-time branch rows while preserving original causal timestamps."""
    n_eval = eval_input.n_cycles
    all_cols = list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3)
    has_row = np.zeros(n_eval, dtype=bool)
    if (
        scores_df.empty
        or n_eval == 0
        or not math.isfinite(float(center))
        or not math.isfinite(float(scale))
        or float(scale) <= 0.0
    ):
        return pd.DataFrame(columns=all_cols), has_row

    cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
    pos = np.array([cid_to_pos[int(c)] for c in cids.tolist()], dtype=np.int64)
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    keep = scores_df["scorable"].to_numpy(dtype=bool) & np.isfinite(raw)
    if cycle_allow_mask is not None:
        keep &= cycle_allow_mask[pos]
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return pd.DataFrame(columns=all_cols), has_row

    has_row[pos[idx]] = True
    n_out = int(idx.size)
    ev_t = scores_df["evidence_time_s"].to_numpy(dtype=np.float64)[idx]
    src_branches = scores_df["branch"].astype(str).to_numpy()[idx]
    out_branches = np.array([f"{branch_prefix}_{b}" for b in src_branches.tolist()], dtype=object)

    out_df = pd.DataFrame(
        {
            "state_key": np.full(n_out, eval_input.state_key, dtype=object),
            "cycle_idx": cids[idx],
            "config_id": np.full(n_out, joint_config_id, dtype=object),
            "branch": out_branches,
            "obs_time_s": scores_df["obs_time_s"].to_numpy(dtype=np.float64)[idx],
            "arrival_time_s": scores_df["arrival_time_s"].to_numpy(dtype=np.float64)[idx],
            "evidence_time_s": ev_t,
            "rel_t0_s": scores_df["rel_t0_s"].to_numpy(dtype=np.float64)[idx],
            "stage": scores_df["stage"].astype(object).to_numpy()[idx],
            "raw_score": (raw[idx] - float(center)) / float(scale),
            "threshold": np.full(n_out, float(threshold), dtype=np.float64),
            "scorable": np.ones(n_out, dtype=bool),
            "reason": np.full(n_out, "", dtype=object),
            "ref_version": np.full(n_out, ref_version, dtype=object),
            "machine": np.full(n_out, eval_input.state_key, dtype=object),
            "abs_time_s": ev_t.copy(),
            "timing_label": _extract_optional_col_slice(
                scores_df, "timing_label", idx, kind="str", default_scalar="joint_max_causal"
            ),
            "fallback_used": _extract_optional_col_slice(
                scores_df, "fallback_used", idx, kind="bool", default_scalar=False
            ),
            "is_applicable": _extract_optional_col_slice(
                scores_df, "is_applicable", idx, kind="bool", default_scalar=True
            ),
            "ref_mode": np.full(n_out, "joint_max_ablation", dtype=object),
            "support_n": _extract_optional_col_slice(
                scores_df, "support_n", idx, kind="float", default_scalar=float("nan")
            ),
            "action_id": _extract_optional_col_slice(
                scores_df, "action_id", idx, kind="int", default_scalar=-1
            ),
            "action_time_s": _extract_optional_col_slice(
                scores_df, "action_time_s", idx, kind="float", default_scalar=float("nan")
            ),
            "quarantine_recommended": np.zeros(n_out, dtype=bool),
        },
        columns=all_cols,
    )
    return out_df, has_row


def _build_joint_max_score_frame_v3(
    primary_a_dec: CycleDecisionV3,
    primary_a_eval_scores: np.ndarray,
    eval_w_scores_df: pd.DataFrame,
    fit_input: TransferInputV3 | None,
    eval_input: TransferInputV3,
    *,
    m_a: float,
    s_a: float,
    ok_a: bool,
    m_w: float,
    s_w: float,
    ok_w: bool,
    thr_joint: float,
    joint_ready: bool,
    joint_config_id: str,
    w_config: RouteConfigSpec,
) -> pd.DataFrame:
    """Build causal per-timestamp score table for unified joint-max (A + W) calibration ablation."""
    all_cols = list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3)
    n_eval = eval_input.n_cycles
    ref_version = f"{INTERFACE_VERSION_V3}|joint_max_ablation"
    joint_cfg_spec = RouteConfigSpec(
        route=f"{primary_a_dec.route}+W_JOINT",
        config_id=joint_config_id,
        input_group="joint_max_ablation",
        is_default_start=False,
        complexity_dim=int(w_config.complexity_dim) + 1,
        params={
            "a_config_id": str(primary_a_dec.config_id),
            "w_config_id": str(w_config.config_id),
        },
        description=f"Unified joint-max ablation ({primary_a_dec.config_id} + {w_config.config_id})",
    )
    if n_eval == 0:
        empty_df = pd.DataFrame(columns=all_cols)
        validate_per_time_scores_v3(empty_df, eval_input, joint_cfg_spec)
        return empty_df

    thr_val = float(thr_joint) if joint_ready else float("nan")
    eval_cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    anchors = eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anchor_valid = eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)
    cid_to_pos = {int(c): idx for idx, c in enumerate(eval_cids.tolist())}
    p_a_eval = np.asarray(primary_a_eval_scores, dtype=np.float64)
    if p_a_eval.shape != (n_eval,):
        raise ValueError(f"primary_a_eval_scores length {p_a_eval.shape} != eval_input.n_cycles ({n_eval})")

    # Recompute Route A's causal per-timestamp P4A score trajectory aligned with primary_a_dec.
    a_eval_df = pd.DataFrame(columns=all_cols)
    a_df_max = np.full(n_eval, np.nan, dtype=np.float64)
    a_df_sc = np.zeros(n_eval, dtype=bool)
    if ok_a and bool(np.any(np.isfinite(p_a_eval))):
        rt_a = RealTimeRouteAModelV3()
        rt_cfg_map = {c.config_id: c for c in rt_a.list_configs()}
        rt_cfg = rt_cfg_map.get(str(primary_a_dec.config_id), rt_a.list_configs()[0])
        fit_a_source = fit_input if (fit_input is not None and fit_input.n_cycles > 0) else eval_input
        a_fit_res = rt_a.fit(fit_a_source, rt_cfg)
        if a_fit_res.applicable:
            a_eval_df = rt_a.score(eval_input, a_fit_res)
            a_df_max, a_df_sc = compute_whole_cycle_max_scores_v3(a_eval_df, eval_input)

    use_a_df = a_df_sc & np.isfinite(p_a_eval) & np.isclose(a_df_max, p_a_eval, atol=1e-9, rtol=1e-9)
    a_df_part, has_a_df = _standardize_branch_score_rows_v3(
        a_eval_df,
        eval_input,
        cid_to_pos,
        joint_config_id=joint_config_id,
        branch_prefix="joint_max_a",
        center=m_a,
        scale=s_a,
        threshold=thr_val,
        ref_version=ref_version,
        cycle_allow_mask=use_a_df,
    )

    w_df_part, has_w_df = _standardize_branch_score_rows_v3(
        eval_w_scores_df,
        eval_input,
        cid_to_pos,
        joint_config_id=joint_config_id,
        branch_prefix="joint_max_w",
        center=m_w,
        scale=s_w,
        threshold=thr_val,
        ref_version=ref_version,
    )

    # Causal fallback ONLY when primary_a_eval_scores is finite but differs from RealTimeRouteAModelV3.
    parts: list[pd.DataFrame] = []
    if not a_df_part.empty:
        parts.append(a_df_part)
    if not w_df_part.empty:
        parts.append(w_df_part)

    has_a_fb = np.zeros(n_eval, dtype=bool)
    fb_cps = np.flatnonzero(ok_a & np.isfinite(p_a_eval) & (~has_a_df))
    if fb_cps.size > 0:
        a_last_by_cid: dict[int, tuple[float, float, float, float, str]] = {}
        if not a_eval_df.empty:
            a_sc_sub = a_eval_df[a_eval_df["scorable"].to_numpy(dtype=bool)].sort_values(
                ["cycle_idx", "evidence_time_s", "arrival_time_s", "obs_time_s"],
                kind="mergesort",
            )
            for row in a_sc_sub.drop_duplicates(subset=["cycle_idx"], keep="last").itertuples(index=False):
                a_last_by_cid[int(row.cycle_idx)] = (
                    float(row.obs_time_s),
                    float(row.arrival_time_s),
                    float(row.evidence_time_s),
                    float(row.rel_t0_s),
                    str(row.stage),
                )

        obs_last_by_cid: dict[int, tuple[float, float, float, str]] = {}
        if eval_input.observations is not None and not eval_input.observations.empty:
            obs_df = eval_input.observations
            fb_cid_set = set(eval_cids[fb_cps].tolist())
            obs_sub = obs_df[obs_df["cycle_idx"].isin(fb_cid_set)].dropna(subset=["obs_time_s", "arrival_time_s"]).copy()
            if not obs_sub.empty:
                obs_sub["_is_p4a"] = (obs_sub["stage"].astype(str) == "P4A").astype(np.int64)
                obs_sub = obs_sub.sort_values(
                    ["cycle_idx", "_is_p4a", "arrival_time_s", "obs_time_s"],
                    kind="mergesort",
                )
                for row in obs_sub.drop_duplicates(subset=["cycle_idx"], keep="last").itertuples(index=False):
                    obs_last_by_cid[int(row.cycle_idx)] = (
                        float(row.obs_time_s),
                        float(row.arrival_time_s),
                        float(row.rel_t0_s),
                        str(row.stage),
                    )

        n_fb = int(fb_cps.size)
        fb_obs = np.empty(n_fb, dtype=np.float64)
        fb_arr = np.empty(n_fb, dtype=np.float64)
        fb_ev = np.empty(n_fb, dtype=np.float64)
        fb_rel = np.empty(n_fb, dtype=np.float64)
        fb_st = np.empty(n_fb, dtype=object)
        for k_i, cp in enumerate(fb_cps.tolist()):
            cid = int(eval_cids[cp])
            has_a_fb[cp] = True
            if bool(primary_a_dec.alarm[cp]) and math.isfinite(float(primary_a_dec.first_alarm_evidence_time_s[cp])):
                ev_t = float(primary_a_dec.first_alarm_evidence_time_s[cp])
                obs_t = float(primary_a_dec.first_alarm_obs_time_s[cp])
                arr_t = float(primary_a_dec.first_alarm_arrival_time_s[cp])
                obs_t = ev_t if not math.isfinite(obs_t) else obs_t
                arr_t = max(obs_t, ev_t) if not math.isfinite(arr_t) else max(obs_t, arr_t)
                ev_t = max(arr_t, ev_t)
                rel_t = float(primary_a_dec.first_alarm_rel_t0_s[cp])
                st_raw = primary_a_dec.first_alarm_stage[cp]
                st = "" if pd.isna(st_raw) else str(st_raw).strip()
            elif cid in a_last_by_cid:
                obs_t, arr_t, ev_t, rel_t, st = a_last_by_cid[cid]
            elif cid in obs_last_by_cid:
                obs_t, arr_t, rel_t, st = obs_last_by_cid[cid]
                arr_t = max(obs_t, arr_t)
                ev_t = arr_t
            elif bool(anchor_valid[cp]) and math.isfinite(float(anchors[cp])):
                obs_t = arr_t = ev_t = float(anchors[cp])
                rel_t = 0.0
                st = "P4A"
            else:
                obs_t = arr_t = ev_t = float(starts[cp])
                rel_t = float("nan")
                st = "A_SUMMARY"
            if not st or st in ("none", "UNSCORABLE", "NOT_APPLICABLE"):
                st = "P4A"
            fb_obs[k_i] = obs_t
            fb_arr[k_i] = max(obs_t, arr_t)
            fb_ev[k_i] = max(fb_arr[k_i], ev_t)
            fb_rel[k_i] = rel_t
            fb_st[k_i] = st

        parts.append(
            pd.DataFrame(
                {
                    "state_key": np.full(n_fb, eval_input.state_key, dtype=object),
                    "cycle_idx": eval_cids[fb_cps],
                    "config_id": np.full(n_fb, joint_config_id, dtype=object),
                    "branch": np.full(n_fb, f"joint_max_a_{primary_a_dec.config_id}", dtype=object),
                    "obs_time_s": fb_obs,
                    "arrival_time_s": fb_arr,
                    "evidence_time_s": fb_ev,
                    "rel_t0_s": fb_rel,
                    "stage": fb_st,
                    "raw_score": (p_a_eval[fb_cps] - float(m_a)) / float(s_a),
                    "threshold": np.full(n_fb, thr_val, dtype=np.float64),
                    "scorable": np.ones(n_fb, dtype=bool),
                    "reason": np.full(n_fb, "", dtype=object),
                    "ref_version": np.full(n_fb, ref_version, dtype=object),
                    "machine": np.full(n_fb, eval_input.state_key, dtype=object),
                    "abs_time_s": fb_ev.copy(),
                    "timing_label": np.full(n_fb, "causal_online_p4a", dtype=object),
                    "fallback_used": primary_a_dec.fallback_used[fb_cps].astype(bool),
                    "is_applicable": np.ones(n_fb, dtype=bool),
                    "ref_mode": np.full(n_fb, "joint_max_ablation", dtype=object),
                    "support_n": np.full(n_fb, float("nan"), dtype=np.float64),
                    "action_id": np.full(n_fb, -1, dtype=np.int64),
                    "action_time_s": np.full(n_fb, float("nan"), dtype=np.float64),
                    "quarantine_recommended": np.zeros(n_fb, dtype=bool),
                },
                columns=all_cols,
            )
        )

    # Explicit UNSCORABLE rows for cycles where neither A nor W produced a finite score.
    unsc_cps = np.flatnonzero(~(has_a_df | has_a_fb | has_w_df))
    if unsc_cps.size > 0:
        w_meta_by_cid: dict[int, tuple[float, float, float, str]] = {}
        if not eval_w_scores_df.empty:
            for row in eval_w_scores_df.drop_duplicates(subset=["cycle_idx"], keep="first").itertuples(index=False):
                w_meta_by_cid[int(row.cycle_idx)] = (
                    float(row.obs_time_s),
                    float(row.arrival_time_s),
                    float(row.evidence_time_s),
                    "" if pd.isna(row.reason) else str(row.reason).strip(),
                )

        n_u = int(unsc_cps.size)
        u_obs = np.empty(n_u, dtype=np.float64)
        u_arr = np.empty(n_u, dtype=np.float64)
        u_ev = np.empty(n_u, dtype=np.float64)
        u_reasons = np.empty(n_u, dtype=object)
        for k_i, cp in enumerate(unsc_cps.tolist()):
            cid = int(eval_cids[cp])
            a_r_raw = primary_a_dec.unscorable_reason[cp]
            a_r = "" if pd.isna(a_r_raw) else str(a_r_raw).strip()
            if cid in w_meta_by_cid:
                obs_t, arr_t, ev_t, w_r = w_meta_by_cid[cid]
                if not math.isfinite(obs_t):
                    obs_t = float(starts[cp])
                if not math.isfinite(arr_t) or arr_t < obs_t:
                    arr_t = obs_t
                if not math.isfinite(ev_t) or ev_t < arr_t:
                    ev_t = arr_t
            else:
                obs_t = arr_t = ev_t = float(starts[cp])
                w_r = ""
            u_obs[k_i] = obs_t
            u_arr[k_i] = arr_t
            u_ev[k_i] = ev_t
            comb = "|".join(r for r in (a_r, w_r) if r)
            u_reasons[k_i] = comb or "both_a_and_w_unscorable"

        parts.append(
            pd.DataFrame(
                {
                    "state_key": np.full(n_u, eval_input.state_key, dtype=object),
                    "cycle_idx": eval_cids[unsc_cps],
                    "config_id": np.full(n_u, joint_config_id, dtype=object),
                    "branch": np.full(n_u, "joint_max_unscorable", dtype=object),
                    "obs_time_s": u_obs,
                    "arrival_time_s": u_arr,
                    "evidence_time_s": u_ev,
                    "rel_t0_s": np.full(n_u, float("nan"), dtype=np.float64),
                    "stage": np.full(n_u, "UNSCORABLE", dtype=object),
                    "raw_score": np.full(n_u, float("nan"), dtype=np.float64),
                    "threshold": np.full(n_u, thr_val, dtype=np.float64),
                    "scorable": np.zeros(n_u, dtype=bool),
                    "reason": u_reasons,
                    "ref_version": np.full(n_u, ref_version, dtype=object),
                    "machine": np.full(n_u, eval_input.state_key, dtype=object),
                    "abs_time_s": u_ev.copy(),
                    "timing_label": np.full(n_u, "joint_max_unscorable", dtype=object),
                    "fallback_used": np.zeros(n_u, dtype=bool),
                    "is_applicable": np.full(n_u, bool(ok_a or ok_w), dtype=bool),
                    "ref_mode": np.full(n_u, "joint_max_ablation", dtype=object),
                    "support_n": np.full(n_u, float("nan"), dtype=np.float64),
                    "action_id": np.full(n_u, -1, dtype=np.int64),
                    "action_time_s": np.full(n_u, float("nan"), dtype=np.float64),
                    "quarantine_recommended": np.ones(n_u, dtype=bool),
                },
                columns=all_cols,
            )
        )

    joint_df_rows = parts[0].reset_index(drop=True) if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    order = np.lexsort(
        (
            joint_df_rows["branch"].astype(str).to_numpy(),
            joint_df_rows["obs_time_s"].to_numpy(dtype=np.float64),
            joint_df_rows["arrival_time_s"].to_numpy(dtype=np.float64),
            joint_df_rows["evidence_time_s"].to_numpy(dtype=np.float64),
            joint_df_rows["cycle_idx"].to_numpy(dtype=np.int64),
        )
    )
    joint_df_rows = joint_df_rows.iloc[order].reset_index(drop=True)
    joint_df_rows = joint_df_rows.loc[:, all_cols]
    validate_per_time_scores_v3(joint_df_rows, eval_input, joint_cfg_spec)
    return joint_df_rows


def evaluate_supplement_branch_bundle_v3(
    primary_a_dec: CycleDecisionV3,
    primary_a_fit_scores: np.ndarray,
    primary_a_cal_scores: np.ndarray,
    primary_a_eval_scores: np.ndarray,
    fit_input: TransferInputV3 | None,
    cal_input: TransferInputV3,
    eval_input: TransferInputV3,
    scorer: HoldCompensationModelV3,
    fit_result: RouteFitResult,
    *,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
    scale_floor: float = 0.25,
) -> dict[str, Any]:
    """Run main A+W merge, fixed-threshold branch-off control, and unified joint-max ablation."""
    cal_info = calibrate_supplement_threshold_v3(
        cal_input,
        scorer,
        fit_result,
        alpha=alpha,
        min_cal_rank_n=min_cal_rank_n,
    )
    eval_scores_df = scorer.score(eval_input, fit_result)
    validate_per_time_scores_v3(eval_scores_df, eval_input, fit_result.config)
    eval_counts = _count_unscorable_categories(eval_scores_df, eval_input)

    merge_dict = merge_supplement_branch_decisions_v3(
        primary_a_dec,
        eval_scores_df,
        eval_input,
        supp_threshold=float(cal_info["threshold"]),
        supp_ready=bool(cal_info["ready"]),
        supp_branch_label=fit_result.config.config_id,
    )

    # Joint-max unified calibration ablation: standardize each branch by its fit-split location/scale.
    if fit_input is not None and fit_input.n_cycles > 0 and fit_result.applicable:
        fit_scores_df = scorer.score(fit_input, fit_result)
        validate_per_time_scores_v3(fit_scores_df, fit_input, fit_result.config)
        w_fit_max, w_fit_sc = compute_whole_cycle_max_scores_v3(fit_scores_df, fit_input)
        m_w, s_w, ok_w = _fit_robust_center_scale(w_fit_max[w_fit_sc], scale_floor=scale_floor)
    else:
        m_w, s_w, ok_w = float("nan"), float("nan"), False

    w_cal_max = cal_info["cal_cycle_max"]
    w_cal_sc = cal_info["cal_cycle_scorable"]

    m_a, s_a, ok_a = _fit_robust_center_scale(primary_a_fit_scores, scale_floor=scale_floor)

    n_eval = eval_input.n_cycles
    n_cal = cal_input.n_cycles
    z_a_cal = (np.asarray(primary_a_cal_scores, dtype=np.float64) - m_a) / s_a if ok_a else np.full(n_cal, np.nan)
    z_w_cal = np.where(w_cal_sc, (w_cal_max - m_w) / s_w, np.nan) if ok_w else np.full(n_cal, np.nan)
    joint_cal = np.fmax(z_a_cal, z_w_cal)

    thr_joint, n_j_cal, _, suff_j = calibrate_order_stat_threshold(
        joint_cal[np.isfinite(joint_cal)],
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
    )
    joint_ready = bool(suff_j and math.isfinite(thr_joint))

    joint_config_id = f"{primary_a_dec.config_id}_joint_max_{fit_result.config.config_id}"
    joint_df_rows = _build_joint_max_score_frame_v3(
        primary_a_dec,
        primary_a_eval_scores,
        eval_scores_df,
        fit_input,
        eval_input,
        m_a=m_a,
        s_a=s_a,
        ok_a=ok_a,
        m_w=m_w,
        s_w=s_w,
        ok_w=ok_w,
        thr_joint=float(thr_joint),
        joint_ready=joint_ready,
        joint_config_id=joint_config_id,
        w_config=fit_result.config,
    )
    joint_dec = aggregate_cycle_decisions_v3(
        joint_df_rows,
        eval_input,
        route=f"{primary_a_dec.route}+W_JOINT",
        config_id=joint_config_id,
        policy_id=primary_a_dec.policy_id,
        scenario=primary_a_dec.scenario,
        thresholds_by_cycle=np.full(n_eval, float(thr_joint) if joint_ready else np.nan, dtype=np.float64),
        ready_by_cycle=np.full(n_eval, joint_ready, dtype=bool),
        ref_modes_by_cycle=np.full(n_eval, "joint_max_ablation", dtype=object),
        ref_versions_by_cycle=np.full(n_eval, f"{INTERFACE_VERSION_V3}|joint_max_ablation", dtype=object),
    )

    return {
        "config_id": fit_result.config.config_id,
        "cal_info": cal_info,
        "eval_scores_df": eval_scores_df,
        "eval_counts": eval_counts,
        "merged": merge_dict["merged"],
        "supplement_only": merge_dict["supplement_only"],
        "branch_off_control": merge_dict["branch_off_control"],
        "joint_max_ablation": joint_dec,
        "joint_scores_df": joint_df_rows,
        "joint_max_meta": {
            "joint_threshold_z": float(thr_joint) if joint_ready else float("nan"),
            "joint_cal_n": int(n_j_cal),
            "joint_ready": joint_ready,
            "implied_a_threshold_deg_c": float(m_a + thr_joint * s_a) if (ok_a and joint_ready) else float("nan"),
            "a_fit_center": m_a,
            "a_fit_scale": s_a,
            "w_fit_center": m_w,
            "w_fit_scale": s_w,
        },
    }


__all__ = [
    "BRANCH_KINDS_V3",
    "DEFAULT_CONFIG_PATH",
    "FittedCompensationStateV3",
    "HoldCompensationModelV3",
    "W0_DIAG_COLUMNS_V3",
    "calibrate_supplement_threshold_v3",
    "evaluate_supplement_branch_bundle_v3",
    "load_compensation_v3_config",
    "make_compensation_model",
    "summarize_w0_distance_to_threshold",
]
