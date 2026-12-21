"""Phase 4 Round 2 (E2/E3) causal residual & one-sided CUSUM scoring model.

Implements :class:`capsule_leak_pred.evaluation.replay_v2.CausalScorerModel`
across four physical residual families (temperature, hold-stage pressure loss,
active hold-stage valve compensation excess, and temperature-pressure alignment)
with separated directional statistics, peak vs. one-sided CUSUM vs. joint modes,
and supplementary cross-cycle CUSUM exploration.

Module Dependency Rule
----------------------
Imports shared contracts only from ``capsule_leak_pred.features.joint_inputs``,
``capsule_leak_pred.features.residual_v2``, and
``capsule_leak_pred.evaluation.replay_v2``. Uses only NumPy, Pandas, PyYAML,
and Python standard library (no sklearn/scipy).
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    OPTIONAL_SCORE_COLUMNS_V2,
    PER_TIME_SCORE_COLUMNS_V2,
    ReplayInputV2,
    build_not_applicable_score_frame_v2,
)
from capsule_leak_pred.features.joint_inputs import (
    RouteConfigSpec,
    RouteFitResult,
    load_joint_config,
)
from capsule_leak_pred.features.residual_v2 import (
    RESIDUAL_FAMILY_STAGES,
    STAGE_TO_CODE,
    CausalResidualSeries,
    StageResidualModelParams,
    StageResidualResult,
    compute_cross_cycle_cusum,
    compute_onesided_cusum,
    extract_causal_residual_inputs,
    fit_stage_residual_model,
    score_stage_residuals,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "residual_v2.yaml"


@dataclass(frozen=True)
class FittedResidualModelState:
    """Frozen fit-fold stage models and control scales for one Route RESID config."""

    families: tuple[str, ...]
    direction: str  # "up" | "drop" | "down" | "rise"
    predictor_mode: str  # "ridge" | "median_baseline"
    score_mode: str  # "peak" | "cusum" | "joint"
    cusum_tolerance_k: float
    max_valid_gap_s: float
    stage_models: dict[tuple[str, str], StageResidualModelParams] = field(default_factory=dict)
    early_temp_rise_center: float = 0.0
    early_temp_rise_scale: float = 0.25


def _default_residual_v2_config() -> dict[str, Any]:
    """Built-in default configuration mirroring configs/residual_v2.yaml."""
    return {
        "version": 2,
        "route": "RESID",
        "study": "joint_selection_v2",
        "seed": 42,
        "model": {
            "cusum_tolerance_k": 0.5,
            "max_valid_gap_s": 15.0,
            "max_pressure_gap_s": 60.0,
            "ridge_alpha": 1.0,
            "scale_floor": 0.25,
            "n_prog_bins": 20,
            "p3a_prog_bins": 12,
            "min_bin_samples": 5,
            "n_cv_blocks": 3,
            "min_fit_cycles": 5,
            "min_fit_rows": 10,
            "min_feature_std": 1.0e-8,
            "min_target_std": 1.0e-6,
            "p4a_main_max_tau_s": 20,
            "p4a_late_max_tau_s": 30,
            "p3a_max_dur_s": 150,
            "valve_active_min_std": 0.1,
            "valve_active_min_p99": 1.0,
            "require_fresh_target": True,
            "long_stop_gap_s": 1800.0,
        },
        "stage_groups": {k: list(v) for k, v in RESIDUAL_FAMILY_STAGES.items()},
        "configs": [
            {
                "config_id": "R_temp_up_peak",
                "input_group": "temp_up",
                "is_default_start": True,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "temp", "direction": "up", "predictor_mode": "ridge", "score_mode": "peak", "scale_mode": "fit_branch_robust"},
                "description": "Stage-wise temperature residual (warming +, Ridge peak)",
            },
            {
                "config_id": "R_temp_up_cusum",
                "input_group": "temp_up",
                "is_default_start": False,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "temp", "direction": "up", "predictor_mode": "ridge", "score_mode": "cusum", "scale_mode": "fit_branch_robust"},
                "description": "Stage-wise temperature residual (warming +, CUSUM)",
            },
            {
                "config_id": "R_temp_up_joint",
                "input_group": "temp_up",
                "is_default_start": False,
                "complexity_dim": 2,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "temp", "direction": "up", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Stage-wise temperature residual (warming +, peak + CUSUM)",
            },
            {
                "config_id": "R_temp_down_joint",
                "input_group": "temp_down",
                "is_default_start": False,
                "complexity_dim": 2,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "temp", "direction": "down", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Stage-wise temperature residual (cooling -, peak + CUSUM)",
            },
            {
                "config_id": "R_temp_up_median_ctrl",
                "input_group": "temp_up",
                "is_default_start": False,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "temp", "direction": "up", "predictor_mode": "median_baseline", "score_mode": "peak", "scale_mode": "fit_branch_robust"},
                "description": "Stage-progress historical median baseline control for temperature",
            },
            {
                "config_id": "R_press_drop_peak",
                "input_group": "press_drop",
                "is_default_start": False,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"residual_family": "pressure", "direction": "drop", "predictor_mode": "ridge", "score_mode": "peak", "scale_mode": "fit_branch_robust"},
                "description": "Hold-stage pressure loss residual (peak)",
            },
            {
                "config_id": "R_press_drop_cusum",
                "input_group": "press_drop",
                "is_default_start": False,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"residual_family": "pressure", "direction": "drop", "predictor_mode": "ridge", "score_mode": "cusum", "scale_mode": "fit_branch_robust"},
                "description": "Hold-stage pressure loss residual (CUSUM)",
            },
            {
                "config_id": "R_press_drop_joint",
                "input_group": "press_drop",
                "is_default_start": False,
                "complexity_dim": 2,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"residual_family": "pressure", "direction": "drop", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Hold-stage pressure loss residual (peak + CUSUM)",
            },
            {
                "config_id": "R_valve_excess_joint",
                "input_group": "valve_excess",
                "is_default_start": False,
                "complexity_dim": 2,
                "requires_valve_p3b": True,
                "uses_early_branch": True,
                "uses_late_branch": False,
                "params": {"residual_family": "valve", "direction": "up", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Active hold-stage valve compensation excess (peak + CUSUM)",
            },
            {
                "config_id": "R_tp_pprog_peak",
                "input_group": "tp_pprog",
                "is_default_start": False,
                "complexity_dim": 1,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "tp_pprog", "direction": "up", "predictor_mode": "ridge", "score_mode": "peak", "scale_mode": "fit_branch_robust"},
                "description": "Temp-pressure relation residual aligned by pressure-drop progress (peak)",
            },
            {
                "config_id": "R_tp_pprog_joint",
                "input_group": "tp_pprog",
                "is_default_start": False,
                "complexity_dim": 2,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "tp_pprog", "direction": "up", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Temp-pressure relation residual aligned by pressure-drop progress (peak + CUSUM)",
            },
            {
                "config_id": "R_tp_time_ctrl",
                "input_group": "tp_time",
                "is_default_start": False,
                "complexity_dim": 2,
                "uses_early_branch": True,
                "uses_late_branch": True,
                "params": {"residual_family": "tp_time", "direction": "up", "predictor_mode": "ridge", "score_mode": "joint", "scale_mode": "fit_branch_robust"},
                "description": "Elapsed-time aligned temperature control in P3A and P4A",
            },
        ],
    }


def _select_directional_z(res: StageResidualResult, direction: str) -> np.ndarray:
    """Select positive or opposite directional standardized residual without post-hoc switching."""
    if direction in ("up", "drop", "pos", "+"):
        return res.z_pos
    if direction in ("down", "rise", "neg", "-"):
        return res.z_neg
    raise ValueError(f"Unsupported residual direction: {direction!r}")


def _resolve_families(config: RouteConfigSpec) -> tuple[str, ...]:
    if "families" in config.params:
        return tuple(str(f) for f in config.params["families"])
    fam = str(config.params.get("residual_family", "temp"))
    return (fam,)


def _spot_array_sig(arr: np.ndarray) -> tuple[Any, ...]:
    """Return a cheap O(1) spot fingerprint for a 1D/ND NumPy array to guard against mutation."""
    flat = np.asarray(arr).ravel()
    n = int(flat.size)
    if n == 0:
        return (0,)
    if n <= 32:
        if flat.dtype == object:
            return (n, *(str(v) for v in flat.tolist()))
        return (n, flat.tobytes())
    ix = (0, n // 4, n // 2, (3 * n) // 4, n - 1)
    vals: list[Any] = [n]
    for k in ix:
        v = flat[k]
        if flat.dtype == object:
            vals.append(str(v))
        elif isinstance(v, (bool, np.bool_)):
            vals.append(bool(v))
        elif isinstance(v, (int, np.integer)):
            vals.append(int(v))
        else:
            fv = float(v)
            vals.append(("nan",) if math.isnan(fv) else fv)
    return tuple(vals)


def _freeze_cfg_value(v: Any) -> Any:
    """Convert nested config values into hashable tuples for cache keys."""
    if isinstance(v, Mapping):
        return tuple(sorted((str(k), _freeze_cfg_value(val)) for k, val in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze_cfg_value(val) for val in v)
    if isinstance(v, set):
        return tuple(sorted(_freeze_cfg_value(val) for val in v))
    return v


def _replay_input_fingerprint(replay_input: ReplayInputV2) -> tuple[Any, ...]:
    """Build a lightweight fingerprint catching truncation or in-place telemetry mutation."""
    obs_df = replay_input.observations
    cyc_df = replay_input.cycles
    obs_sig: tuple[Any, ...]
    if obs_df is None:
        curves = replay_input.bundle.curves
        obs_sig = (
            "bundle",
            replay_input.bundle.n_cycles,
            curves.temp_raw.shape,
            _spot_array_sig(curves.temp_raw),
            _spot_array_sig(curves.pressure),
            _spot_array_sig(curves.pre_temp_raw),
        )
    else:
        obs_sig = (
            "obs",
            len(obs_df),
            tuple(obs_df.columns),
            _spot_array_sig(obs_df["cycle_idx"].to_numpy()) if "cycle_idx" in obs_df.columns else (),
            _spot_array_sig(obs_df["obs_time_s"].to_numpy()) if "obs_time_s" in obs_df.columns else (),
            _spot_array_sig(obs_df["arrival_time_s"].to_numpy()) if "arrival_time_s" in obs_df.columns else (),
            _spot_array_sig(obs_df["temp_c"].to_numpy()) if "temp_c" in obs_df.columns else (),
            _spot_array_sig(obs_df["temp_valid"].to_numpy()) if "temp_valid" in obs_df.columns else (),
            _spot_array_sig(obs_df["pressure_bar"].to_numpy()) if "pressure_bar" in obs_df.columns else (),
            _spot_array_sig(obs_df["pressure_valid"].to_numpy()) if "pressure_valid" in obs_df.columns else (),
            _spot_array_sig(obs_df["valve_pct"].to_numpy()) if "valve_pct" in obs_df.columns else (),
            _spot_array_sig(obs_df["stage"].to_numpy()) if "stage" in obs_df.columns else (),
        )
    cyc_sig = (
        len(cyc_df),
        tuple(cyc_df.columns),
        _spot_array_sig(cyc_df["cycle_idx"].to_numpy()) if "cycle_idx" in cyc_df.columns else (),
        _spot_array_sig(cyc_df["start_sec"].to_numpy()) if "start_sec" in cyc_df.columns else (),
        _spot_array_sig(cyc_df["p0_init_temp_c"].to_numpy()) if "p0_init_temp_c" in cyc_df.columns else (),
        _spot_array_sig(cyc_df["p3b_pre_temp_at_t0_c"].to_numpy()) if "p3b_pre_temp_at_t0_c" in cyc_df.columns else (),
        _spot_array_sig(cyc_df["p4a_p_pre_bar"].to_numpy()) if "p4a_p_pre_bar" in cyc_df.columns else (),
    )
    curves_tr = replay_input.bundle.curves.temp_rise
    rel_cut = replay_input.rel_t0_cutoff
    abs_cut = replay_input.cutoff_abs_time_s
    return (
        str(replay_input.machine),
        str(replay_input.split_role),
        replay_input.fold_id,
        ("none",) if rel_cut is None else float(rel_cut),
        ("none",) if abs_cut is None else float(abs_cut),
        repr(replay_input.channel_availability),
        obs_sig,
        cyc_sig,
        _spot_array_sig(curves_tr[:, :21]) if curves_tr.size > 0 else curves_tr.shape,
    )


def _estimate_early_temp_rise_scale(
    train_input: ReplayInputV2,
    *,
    scale_floor: float,
) -> tuple[float, float]:
    """Fit median and MAD scale of early P4A (0..20s) temperature rise for cross-cycle control."""
    if train_input.n_cycles == 0:
        return 0.0, float(scale_floor)
    r20 = train_input.curves.temp_rise[:, :21]
    obs = train_input.curves.temp_obs_mask[:, :21]
    valid20 = obs & np.isfinite(r20)
    has_any = np.any(valid20, axis=1)
    if not np.any(has_any):
        return 0.0, float(scale_floor)
    masked = np.where(valid20[has_any], r20[has_any], np.nan)
    arr = np.nanmedian(masked, axis=1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, float(scale_floor)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    return med, max(float(scale_floor), mad)


class ResidualModelV2:
    """Causal per-observation residual and one-sided CUSUM scorer implementing CausalScorerModel."""

    route: str = "RESID"

    _MAX_SERIES_CACHE = 4
    _MAX_EARLY_SCALE_CACHE = 16
    _MAX_STAGE_MODEL_CACHE = 64
    _MAX_STAGE_RESULT_CACHE = 18
    _MAX_CUSUM_CACHE = 18

    def __init__(self, config_path: Path | None = None, *, enable_cache: bool = True) -> None:
        cfg_path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
        if cfg_path.exists():
            raw_cfg = load_joint_config(cfg_path)
        else:
            raw_cfg = _default_residual_v2_config()
        self._cfg: dict[str, Any] = raw_cfg
        self.route = str(raw_cfg.get("route", "RESID"))
        self._model_cfg: dict[str, Any] = dict(raw_cfg["model"])
        self._stage_groups: dict[str, tuple[str, ...]] = {
            str(k): tuple(str(s) for s in v)
            for k, v in raw_cfg.get("stage_groups", RESIDUAL_FAMILY_STAGES).items()
        }
        self._specs: list[RouteConfigSpec] = self._build_specs(raw_cfg.get("configs", []))
        self._enable_cache: bool = bool(enable_cache)
        self._cache_seq: int = 0
        self._series_cache: OrderedDict[
            int,
            tuple[
                int,
                pd.DataFrame | None,
                pd.DataFrame,
                Any,
                tuple[Any, ...],
                CausalResidualSeries,
            ],
        ] = OrderedDict()
        self._early_scale_cache: OrderedDict[tuple[int, float], tuple[float, float]] = OrderedDict()
        self._stage_model_cache: OrderedDict[tuple[Any, ...], StageResidualModelParams] = OrderedDict()
        self._stage_result_cache: OrderedDict[
            tuple[Any, ...], tuple[StageResidualModelParams, StageResidualResult]
        ] = OrderedDict()
        self._cusum_cache: OrderedDict[
            tuple[Any, ...], tuple[StageResidualResult, np.ndarray]
        ] = OrderedDict()

    def clear_caches(self) -> None:
        """Clear bounded extracted-series, stage-model, stage-residual, and CUSUM caches."""
        self._series_cache.clear()
        self._early_scale_cache.clear()
        self._stage_model_cache.clear()
        self._stage_result_cache.clear()
        self._cusum_cache.clear()

    def _get_or_extract_series(self, replay_input: ReplayInputV2) -> tuple[int, CausalResidualSeries]:
        if not self._enable_cache:
            return 0, extract_causal_residual_inputs(replay_input)

        obs_df = replay_input.observations
        cyc_df = replay_input.cycles
        bundle = None if obs_df is not None else replay_input.bundle
        fp = _replay_input_fingerprint(replay_input)

        matched_key: int | None = None
        for k, entry in self._series_cache.items():
            tok, c_obs, c_cyc, c_bundle, c_fp, _c_ser = entry
            if (
                c_obs is obs_df
                and c_cyc is cyc_df
                and (obs_df is not None or c_bundle is bundle)
                and c_fp == fp
            ):
                matched_key = k
                break

        if matched_key is not None:
            entry = self._series_cache[matched_key]
            self._series_cache.move_to_end(matched_key)
            return entry[0], entry[5]

        series = extract_causal_residual_inputs(replay_input)
        self._cache_seq += 1
        tok = self._cache_seq
        self._series_cache[tok] = (tok, obs_df, cyc_df, bundle, fp, series)
        while len(self._series_cache) > self._MAX_SERIES_CACHE:
            self._series_cache.popitem(last=False)
        return tok, series

    def _get_early_temp_rise_scale(
        self,
        train_input: ReplayInputV2,
        series_tok: int,
        *,
        scale_floor: float,
    ) -> tuple[float, float]:
        if not self._enable_cache or series_tok == 0:
            return _estimate_early_temp_rise_scale(train_input, scale_floor=scale_floor)
        key = (series_tok, float(scale_floor))
        cached = self._early_scale_cache.get(key)
        if cached is not None:
            self._early_scale_cache.move_to_end(key)
            return cached
        res = _estimate_early_temp_rise_scale(train_input, scale_floor=scale_floor)
        self._early_scale_cache[key] = res
        while len(self._early_scale_cache) > self._MAX_EARLY_SCALE_CACHE:
            self._early_scale_cache.popitem(last=False)
        return res

    def _get_or_fit_stage_model(
        self,
        train_series: CausalResidualSeries,
        train_tok: int,
        fam: str,
        st: str,
        *,
        predictor_mode: str,
        eff_cfg: Mapping[str, Any],
        valve_active_p3b_hint: bool,
    ) -> StageResidualModelParams:
        if not self._enable_cache or train_tok == 0:
            return fit_stage_residual_model(
                train_series,
                fam,
                st,
                predictor_mode=predictor_mode,
                model_cfg=eff_cfg,
                valve_active_p3b_hint=valve_active_p3b_hint,
            )
        fit_cfg_key = tuple(
            sorted(
                (str(k), _freeze_cfg_value(v))
                for k, v in eff_cfg.items()
                if k not in ("cusum_tolerance_k", "long_stop_gap_s")
            )
        )
        key = (train_tok, fam, st, predictor_mode, bool(valve_active_p3b_hint), fit_cfg_key)
        cached = self._stage_model_cache.get(key)
        if cached is not None:
            self._stage_model_cache.move_to_end(key)
            return cached
        params = fit_stage_residual_model(
            train_series,
            fam,
            st,
            predictor_mode=predictor_mode,
            model_cfg=eff_cfg,
            valve_active_p3b_hint=valve_active_p3b_hint,
        )
        self._stage_model_cache[key] = params
        while len(self._stage_model_cache) > self._MAX_STAGE_MODEL_CACHE:
            self._stage_model_cache.popitem(last=False)
        return params

    def _get_cusum_scores(
        self,
        series: CausalResidualSeries,
        series_tok: int,
        s_res: StageResidualResult,
        fam: str,
        st: str,
        z_dir: np.ndarray,
        sc: np.ndarray,
        state: FittedResidualModelState,
    ) -> np.ndarray:
        if self._enable_cache and series_tok != 0:
            key = (
                series_tok,
                fam,
                st,
                id(s_res),
                state.direction,
                float(state.cusum_tolerance_k),
                float(state.max_valid_gap_s),
            )
            cached = self._cusum_cache.get(key)
            if cached is not None and cached[0] is s_res:
                self._cusum_cache.move_to_end(key)
                return cached[1]
            c_arr = compute_onesided_cusum(
                z_dir,
                series.obs_time_s,
                series.cycle_pos,
                series.stage_code,
                sc,
                gap_dt_s=s_res.cusum_gap_dt,
                tolerance_k=state.cusum_tolerance_k,
                max_valid_gap_s=state.max_valid_gap_s,
            )
            self._cusum_cache[key] = (s_res, c_arr)
            while len(self._cusum_cache) > self._MAX_CUSUM_CACHE:
                self._cusum_cache.popitem(last=False)
            return c_arr

        return compute_onesided_cusum(
            z_dir,
            series.obs_time_s,
            series.cycle_pos,
            series.stage_code,
            sc,
            gap_dt_s=s_res.cusum_gap_dt,
            tolerance_k=state.cusum_tolerance_k,
            max_valid_gap_s=state.max_valid_gap_s,
        )

    def _build_specs(self, entries: Sequence[Mapping[str, Any]]) -> list[RouteConfigSpec]:
        specs: list[RouteConfigSpec] = []
        default_count = 0
        for item in entries:
            is_def = bool(item.get("is_default_start", False))
            if is_def:
                default_count += 1
            specs.append(
                RouteConfigSpec(
                    route=self.route,
                    config_id=str(item["config_id"]),
                    input_group=str(item["input_group"]),
                    is_default_start=is_def,
                    complexity_dim=int(item.get("complexity_dim", 1)),
                    requires_valve_p4a=bool(item.get("requires_valve_p4a", False)),
                    requires_valve_p3b=bool(item.get("requires_valve_p3b", False)),
                    uses_early_branch=bool(item.get("uses_early_branch", True)),
                    uses_late_branch=bool(item.get("uses_late_branch", False)),
                    params=dict(item.get("params", {})),
                    description=str(item.get("description", "")),
                )
            )
        if len(specs) > 12:
            raise ValueError(f"ResidualModelV2 supports at most 12 pre-registered configs, got {len(specs)}")
        if default_count != 1:
            raise ValueError(f"ResidualModelV2 must designate exactly 1 default config, got {default_count}")
        return specs

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return pre-registered E2/E3 candidate configurations."""
        return list(self._specs)

    def _effective_model_cfg(self, config: RouteConfigSpec) -> dict[str, Any]:
        eff = dict(self._model_cfg)
        for key in (
            "cusum_tolerance_k",
            "max_valid_gap_s",
            "max_pressure_gap_s",
            "ridge_alpha",
            "scale_floor",
            "require_fresh_target",
            "long_stop_gap_s",
        ):
            if key in config.params:
                eff[key] = config.params[key]
        return eff

    def fit(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit stage median references, Ridge heads, and directional residual scales strictly on train_input."""
        del seed
        eff_cfg = self._effective_model_cfg(config)
        families = _resolve_families(config)
        direction = str(config.params.get("direction", "drop" if families == ("pressure",) else "up"))
        predictor_mode = str(config.params.get("predictor_mode", "ridge"))
        score_mode = str(config.params.get("score_mode", "peak"))
        cusum_k = float(eff_cfg.get("cusum_tolerance_k", 0.5))
        max_gap = float(eff_cfg.get("max_valid_gap_s", 15.0))
        scale_floor = float(eff_cfg.get("scale_floor", 0.25))

        if predictor_mode not in ("ridge", "median_baseline"):
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_predictor_mode_{predictor_mode}",
            )
        if score_mode not in ("peak", "cusum", "joint"):
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_score_mode_{score_mode}",
            )

        if train_input.n_cycles == 0 or (
            train_input.observations is not None and train_input.observations.empty
        ):
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason="empty_train_observations",
            )

        obs_source = "observations" if train_input.observations is not None else "bundle_curves_fallback"
        train_tok, train_series = self._get_or_extract_series(train_input)
        avail = train_input.channel_availability
        stage_models: dict[tuple[str, str], StageResidualModelParams] = {}
        stage_diag: dict[str, Any] = {}

        custom_stages = config.params.get("stages")
        for fam in families:
            stages = (
                tuple(str(s) for s in custom_stages)
                if custom_stages is not None
                else self._stage_groups.get(fam, RESIDUAL_FAMILY_STAGES.get(fam, ()))
            )
            for st in stages:
                st_params = self._get_or_fit_stage_model(
                    train_series,
                    train_tok,
                    fam,
                    st,
                    predictor_mode=predictor_mode,
                    eff_cfg=eff_cfg,
                    valve_active_p3b_hint=bool(avail.valve_active_p3b),
                )
                stage_models[(fam, st)] = st_params
                stage_diag[f"{fam}:{st}"] = {
                    "active": bool(st_params.active),
                    "status": st_params.status,
                    "reason": st_params.reason,
                    **st_params.diagnostics,
                }

        active_keys = [k for k, p in stage_models.items() if p.active]
        if not active_keys:
            first_reason = next((p.reason for p in stage_models.values() if p.reason), "no_active_stage_models")
            if families == ("valve",):
                first_reason = "valve_inactive_or_constant_in_fit"
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=first_reason,
                diagnostics={
                    "machine": train_input.machine,
                    "fit_n_cycles": int(train_input.n_cycles),
                    "stage_status": stage_diag,
                },
            )

        early_center, early_scale = self._get_early_temp_rise_scale(
            train_input, train_tok, scale_floor=scale_floor
        )
        state = FittedResidualModelState(
            families=families,
            direction=direction,
            predictor_mode=predictor_mode,
            score_mode=score_mode,
            cusum_tolerance_k=cusum_k,
            max_valid_gap_s=max_gap,
            stage_models=stage_models,
            early_temp_rise_center=early_center,
            early_temp_rise_scale=early_scale,
        )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state=state,
            diagnostics={
                "machine": train_input.machine,
                "fit_n_cycles": int(train_input.n_cycles),
                "observations_source": obs_source,
                "active_stage_count": len(active_keys),
                "active_stages": [f"{f}:{s}" for f, s in active_keys],
                "stage_status": stage_diag,
                "early_temp_rise_center": round(early_center, 6),
                "early_temp_rise_scale": round(early_scale, 6),
            },
        )

    def _compute_series_tok_and_stage_results(
        self,
        eval_input: ReplayInputV2,
        state: FittedResidualModelState,
        eff_cfg: Mapping[str, Any],
    ) -> tuple[int, CausalResidualSeries, dict[tuple[str, str], StageResidualResult]]:
        series_tok, series = self._get_or_extract_series(eval_input)
        results: dict[tuple[str, str], StageResidualResult] = {}
        score_cfg_key = (
            float(eff_cfg.get("max_valid_gap_s", 15.0)),
            float(eff_cfg.get("max_pressure_gap_s", 60.0)),
            bool(eff_cfg.get("require_fresh_target", True)),
        )
        for key, params in state.stage_models.items():
            if not params.active:
                continue
            if self._enable_cache and series_tok != 0:
                c_key = (series_tok, key[0], key[1], id(params), score_cfg_key)
                cached = self._stage_result_cache.get(c_key)
                if cached is not None and cached[0] is params:
                    self._stage_result_cache.move_to_end(c_key)
                    results[key] = cached[1]
                    continue
                s_res = score_stage_residuals(series, params, eff_cfg, stage_only=True)
                self._stage_result_cache[c_key] = (params, s_res)
                while len(self._stage_result_cache) > self._MAX_STAGE_RESULT_CACHE:
                    self._stage_result_cache.popitem(last=False)
                results[key] = s_res
            else:
                results[key] = score_stage_residuals(series, params, eff_cfg, stage_only=True)
        return series_tok, series, results

    def _compute_series_and_stage_results(
        self,
        eval_input: ReplayInputV2,
        state: FittedResidualModelState,
        eff_cfg: Mapping[str, Any],
    ) -> tuple[CausalResidualSeries, dict[tuple[str, str], StageResidualResult]]:
        _, series, results = self._compute_series_tok_and_stage_results(eval_input, state, eff_cfg)
        return series, results

    def score(
        self,
        eval_input: ReplayInputV2,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Compute strictly causal per-observation scores conforming to PER_TIME_SCORE_COLUMNS_V2."""
        cols = list(PER_TIME_SCORE_COLUMNS_V2) + list(OPTIONAL_SCORE_COLUMNS_V2)
        if eval_input.n_cycles == 0:
            return pd.DataFrame(columns=cols)

        eff_cfg = self._effective_model_cfg(fit_result.config)
        delay_s = 0.0
        if eval_input.observations is not None and not eval_input.observations.empty:
            delay_s = max(
                0.0,
                float(eval_input.observations["arrival_time_s"].iat[0])
                - float(eval_input.observations["obs_time_s"].iat[0]),
            )

        sv_base = f"{INTERFACE_VERSION_V2}|{fit_result.config.config_id}"
        if (not fit_result.applicable) or fit_result.state is None:
            return build_not_applicable_score_frame_v2(
                eval_input,
                fit_result.config,
                fit_result.reason or "not_applicable",
                state_version=f"{sv_base}|not_applicable",
                arrival_delay_s=delay_s,
            )

        if not isinstance(fit_result.state, FittedResidualModelState):
            raise TypeError(f"Expected FittedResidualModelState, got {type(fit_result.state)!r}")

        state = fit_result.state
        sv = f"{sv_base}|dir={state.direction}|mode={state.score_mode}|k={state.cusum_tolerance_k}"
        series_tok, series, stage_results = self._compute_series_tok_and_stage_results(eval_input, state, eff_cfg)
        n_cycles = eval_input.n_cycles
        cids_all = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        starts_all = eval_input.cycles["start_sec"].to_numpy(dtype=np.float64)

        has_any_scorable = np.zeros(n_cycles, dtype=bool)
        scorable_z_by_key: dict[tuple[str, str], np.ndarray] = {}

        # Accumulate minimal (ix, raw_vals, chunk metadata) to sort & materialize once.
        sc_ix_parts: list[np.ndarray] = []
        raw_parts: list[np.ndarray] = []
        chunk_branches: list[str] = []
        chunk_timings: list[str] = []
        chunk_supports: list[float] = []
        chunk_counts: list[int] = []

        def _append_chunk_indices(
            ix: np.ndarray,
            vals_ix: np.ndarray,
            branch_name: str,
            support_n: float,
            timing_label: str,
        ) -> None:
            k_n = int(ix.size)
            if k_n == 0:
                return
            has_any_scorable[series.cycle_pos[ix]] = True
            sc_ix_parts.append(ix)
            raw_parts.append(vals_ix)
            chunk_branches.append(branch_name)
            chunk_timings.append(timing_label)
            chunk_supports.append(float(support_n))
            chunk_counts.append(k_n)

        for (fam, st), s_res in stage_results.items():
            params = state.stage_models[(fam, st)]
            z_dir = _select_directional_z(s_res, state.direction)
            sc = s_res.scorable_mask & np.isfinite(z_dir)
            scorable_z_by_key[(fam, st)] = sc

            if not np.any(sc):
                continue

            cusum_scores = (
                self._get_cusum_scores(series, series_tok, s_res, fam, st, z_dir, sc, state)
                if state.score_mode in ("cusum", "joint")
                else None
            )

            if st == "P4A":
                is_late = sc & np.isfinite(series.rel_t0_s) & (series.rel_t0_s >= 21.0)
                is_early = sc & (~is_late)
                sub_windows = (
                    (is_early, f"{fam}_{state.direction}", "p4a", "causal_online_p4a"),
                    (is_late, f"{fam}_{state.direction}", "p4a_late", "causal_online_p4a"),
                )
            else:
                sub_windows = ((sc, f"{fam}_{state.direction}", st.lower(), "causal_online_pre_t0"),)

            for win_mask, prefix, st_lbl, t_lbl in sub_windows:
                win_ix = np.flatnonzero(win_mask)
                if win_ix.size == 0:
                    continue
                if state.score_mode in ("peak", "joint"):
                    _append_chunk_indices(
                        win_ix,
                        np.maximum(0.0, z_dir[win_ix]),
                        f"resid_{prefix}_peak_{st_lbl}",
                        float(params.fit_cycle_n),
                        t_lbl,
                    )
                if state.score_mode in ("cusum", "joint") and cusum_scores is not None:
                    c_sub = cusum_scores[win_ix]
                    if np.all(np.isfinite(c_sub)):
                        _append_chunk_indices(
                            win_ix,
                            c_sub,
                            f"resid_{prefix}_cusum_{st_lbl}",
                            float(params.fit_cycle_n),
                            t_lbl,
                        )
                    else:
                        fin_c = np.isfinite(c_sub)
                        if np.any(fin_c):
                            _append_chunk_indices(
                                win_ix[fin_c],
                                c_sub[fin_c],
                                f"resid_{prefix}_cusum_{st_lbl}",
                                float(params.fit_cycle_n),
                                t_lbl,
                            )

        # Ensure every cycle_idx appears at least once (explicit unscorable diagnostics).
        unsc_pos = np.flatnonzero(~has_any_scorable)
        n_u = int(unsc_pos.size)
        u_obs = np.empty(0, dtype=np.float64)
        u_arr = np.empty(0, dtype=np.float64)
        u_reasons_arr = np.empty(0, dtype=object)
        if n_u > 0:
            u_obs = starts_all[unsc_pos].copy()
            u_arr = u_obs + delay_s
            anch_reasons = (
                eval_input.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
                if "anchor_reason" in eval_input.cycles.columns
                else np.full(n_cycles, "", dtype=object)
            )
            stage_items = [
                (st, STAGE_TO_CODE[st], stage_results[(fam, st)], scorable_z_by_key[(fam, st)])
                for (fam, st) in stage_results
            ]
            u_reasons: list[str] = []

            if series.n_rows > 0:
                cyc_starts = np.searchsorted(series.cycle_pos, unsc_pos, side="left")
                cyc_ends = np.searchsorted(series.cycle_pos, unsc_pos, side="right")
                for k_u, cp in enumerate(unsc_pos.tolist()):
                    cs = int(cyc_starts[k_u])
                    ce = int(cyc_ends[k_u])
                    diag_r = ""
                    if ce > cs:
                        u_obs[k_u] = float(series.obs_time_s[ce - 1])
                        u_arr[k_u] = float(series.arrival_time_s[ce - 1])
                        st_sl = series.stage_code[cs:ce]
                        for _st_name, st_code_v, s_res_v, sc_v in stage_items:
                            bad_ix = np.flatnonzero((st_sl == st_code_v) & (~sc_v[cs:ce]))
                            if bad_ix.size > 0:
                                r_sl = s_res_v.unscorable_reason[cs:ce]
                                for r_off in bad_ix.tolist():
                                    r_txt = str(r_sl[r_off])
                                    if r_txt:
                                        diag_r = r_txt
                                        break
                            if diag_r:
                                break
                    if diag_r:
                        u_reasons.append(diag_r)
                    elif str(anch_reasons[cp]):
                        u_reasons.append(f"anchor:{anch_reasons[cp]}")
                    else:
                        u_reasons.append(f"no_scorable_{fit_result.config.input_group}_obs")
            else:
                for cp in unsc_pos.tolist():
                    if str(anch_reasons[cp]):
                        u_reasons.append(f"anchor:{anch_reasons[cp]}")
                    else:
                        u_reasons.append(f"no_scorable_{fit_result.config.input_group}_obs")

            u_reasons_arr = np.asarray(u_reasons, dtype=object)
            raw_parts.append(np.full(n_u, np.nan, dtype=np.float64))
            chunk_branches.append(f"resid_{fit_result.config.input_group}")
            chunk_timings.append("causal_online_residual")
            chunk_supports.append(float("nan"))
            chunk_counts.append(n_u)

        if not chunk_counts:
            return pd.DataFrame(columns=cols)

        uniq_branches = sorted(set(chunk_branches))
        branch_rank_map = {b: i for i, b in enumerate(uniq_branches)}
        counts_arr = np.asarray(chunk_counts, dtype=np.int64)
        chunk_id_all = np.repeat(np.arange(len(chunk_counts), dtype=np.int32), counts_arr)

        branch_lookup = np.asarray(chunk_branches, dtype=object)
        timing_lookup = np.asarray(chunk_timings, dtype=object)
        support_lookup = np.asarray(chunk_supports, dtype=np.float64)
        brank_lookup = np.asarray([branch_rank_map[b] for b in chunk_branches], dtype=np.int32)
        brank_all = brank_lookup[chunk_id_all]

        if sc_ix_parts:
            sc_ix_all = sc_ix_parts[0] if len(sc_ix_parts) == 1 else np.concatenate(sc_ix_parts)
            n_sc_total = int(sc_ix_all.size)
            cidx_sc = series.cycle_idx[sc_ix_all]
            obs_sc = series.obs_time_s[sc_ix_all]
            arr_sc = series.arrival_time_s[sc_ix_all]
        else:
            sc_ix_all = np.empty(0, dtype=np.int64)
            n_sc_total = 0
            cidx_sc = np.empty(0, dtype=np.int64)
            obs_sc = np.empty(0, dtype=np.float64)
            arr_sc = np.empty(0, dtype=np.float64)

        raw_all = raw_parts[0] if len(raw_parts) == 1 else np.concatenate(raw_parts)
        if n_u > 0:
            u_cids = cids_all[unsc_pos]
            cidx_all = np.concatenate([cidx_sc, u_cids]) if n_sc_total > 0 else u_cids
            obs_all = np.concatenate([obs_sc, u_obs]) if n_sc_total > 0 else u_obs
            arr_all = np.concatenate([arr_sc, u_arr]) if n_sc_total > 0 else u_arr
            src_ix_all = (
                np.concatenate([sc_ix_all, np.full(n_u, -1, dtype=np.int64)])
                if n_sc_total > 0
                else np.full(n_u, -1, dtype=np.int64)
            )
        else:
            cidx_all = cidx_sc
            obs_all = obs_sc
            arr_all = arr_sc
            src_ix_all = sc_ix_all

        total_n = int(cidx_all.size)
        order = np.lexsort((brank_all, obs_all, arr_all, cidx_all))
        cid_sorted = chunk_id_all[order]
        obs_sorted = obs_all[order]

        if n_u == 0:
            src_sorted = src_ix_all[order]
            rel_sorted = series.rel_t0_s[src_sorted]
            stage_sorted = series.stage[src_sorted]
            reason_sorted = np.full(total_n, "", dtype=object)
            scorable_sorted = np.ones(total_n, dtype=bool)
            quar_sorted = np.zeros(total_n, dtype=bool)
        elif n_sc_total == 0:
            u_ord = order
            rel_sorted = np.full(total_n, np.nan, dtype=np.float64)
            stage_sorted = np.full(total_n, "UNSCORABLE", dtype=object)
            reason_sorted = u_reasons_arr[u_ord]
            scorable_sorted = np.zeros(total_n, dtype=bool)
            quar_sorted = np.ones(total_n, dtype=bool)
        else:
            src_sorted = src_ix_all[order]
            sc_mask = src_sorted >= 0
            u_mask = ~sc_mask
            rel_sorted = np.full(total_n, np.nan, dtype=np.float64)
            rel_sorted[sc_mask] = series.rel_t0_s[src_sorted[sc_mask]]
            stage_sorted = np.full(total_n, "UNSCORABLE", dtype=object)
            stage_sorted[sc_mask] = series.stage[src_sorted[sc_mask]]
            reason_sorted = np.full(total_n, "", dtype=object)
            reason_sorted[u_mask] = u_reasons_arr[order[u_mask] - n_sc_total]
            scorable_sorted = sc_mask
            quar_sorted = u_mask

        return pd.DataFrame(
            {
                "machine": np.full(total_n, eval_input.machine, dtype=object),
                "cycle_idx": cidx_all[order],
                "config_id": np.full(total_n, fit_result.config.config_id, dtype=object),
                "branch": branch_lookup[cid_sorted],
                "obs_time_s": obs_sorted,
                "arrival_time_s": arr_all[order],
                "rel_t0_s": rel_sorted,
                "stage": stage_sorted,
                "raw_score": raw_all[order],
                "scorable": scorable_sorted,
                "reason": reason_sorted,
                "state_version": np.full(total_n, sv, dtype=object),
                "abs_time_s": obs_sorted.copy(),
                "timing_label": timing_lookup[cid_sorted],
                "fallback_used": np.zeros(total_n, dtype=bool),
                "support_n": support_lookup[cid_sorted],
                "is_applicable": np.ones(total_n, dtype=bool),
                "regime_state": np.full(total_n, "not_applicable", dtype=object),
                "regime_hint": np.zeros(total_n, dtype=bool),
                "quarantine_recommended": quar_sorted,
            }
        )

    def score_cross_cycle(
        self,
        eval_input: ReplayInputV2,
        fit_result: RouteFitResult,
        *,
        allow_unconfirmed_machine_segments: bool = False,
        include_pre_t0_stages: bool = True,
    ) -> pd.DataFrame:
        """Compute supplementary cross-cycle residual CUSUM and early temp-rise control per cycle."""
        n = eval_input.n_cycles
        if n == 0:
            return compute_cross_cycle_cusum(
                eval_input.cycles,
                np.empty(0, dtype=np.float64),
                allow_unconfirmed_machine_segments=allow_unconfirmed_machine_segments,
            )

        if (not fit_result.applicable) or (not isinstance(fit_result.state, FittedResidualModelState)):
            return compute_cross_cycle_cusum(
                eval_input.cycles,
                np.full(n, np.nan, dtype=np.float64),
                allow_unconfirmed_machine_segments=allow_unconfirmed_machine_segments,
            )

        state = fit_result.state
        eff_cfg = self._effective_model_cfg(fit_result.config)
        series, stage_results = self._compute_series_and_stage_results(eval_input, state, eff_cfg)

        # Summarize one standardized directional residual per cycle, excluding late >20s warming.
        summary_z = np.full(n, np.nan, dtype=np.float64)
        cpos_parts: list[np.ndarray] = []
        z_parts: list[np.ndarray] = []
        p4a_code = STAGE_TO_CODE["P4A"]
        for (_fam, st), s_res in stage_results.items():
            if not include_pre_t0_stages and st != "P4A":
                continue
            z_dir = _select_directional_z(s_res, state.direction)
            ok = s_res.scorable_mask & np.isfinite(z_dir)
            if st == "P4A":
                ok &= np.isfinite(series.rel_t0_s) & (series.rel_t0_s <= 20.0)
            else:
                ok &= ~((series.stage_code == p4a_code) & (series.rel_t0_s > 20.0))
            if np.any(ok):
                cpos_parts.append(series.cycle_pos[ok])
                z_parts.append(z_dir[ok])

        if cpos_parts:
            all_c = cpos_parts[0] if len(cpos_parts) == 1 else np.concatenate(cpos_parts)
            all_z = z_parts[0] if len(z_parts) == 1 else np.concatenate(z_parts)
            ord_c = np.argsort(all_c)
            cs = all_c[ord_c]
            zs = all_z[ord_c]
            splits = np.flatnonzero(cs[1:] != cs[:-1]) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [cs.size]))
            for s_i, e_i in zip(starts.tolist(), ends.tolist(), strict=True):
                summary_z[int(cs[s_i])] = float(np.median(zs[s_i:e_i]))

        # Simple continuous early temperature-rise control (0..20s only, avoiding late >20s normal warming).
        ctrl_z = np.full(n, np.nan, dtype=np.float64)
        r20 = eval_input.curves.temp_rise[:, :21]
        obs20 = eval_input.curves.temp_obs_mask[:, :21]
        valid20 = obs20 & np.isfinite(r20)
        has20 = np.any(valid20, axis=1)
        if np.any(has20):
            row_meds = np.nanmedian(np.where(valid20[has20], r20[has20], np.nan), axis=1)
            ctrl_z[has20] = (row_meds - state.early_temp_rise_center) / state.early_temp_rise_scale

        return compute_cross_cycle_cusum(
            eval_input.cycles,
            summary_z,
            tolerance_k=state.cusum_tolerance_k,
            long_stop_gap_s=float(eff_cfg.get("long_stop_gap_s", 1800.0)),
            allow_unconfirmed_machine_segments=allow_unconfirmed_machine_segments,
            control_temp_rise_z=ctrl_z,
        )


def make_model(config_path: Path | None = None) -> ResidualModelV2:
    """Zero-argument factory returning a CausalScorerModel instance for E2/E3."""
    return ResidualModelV2(config_path=config_path)


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "FittedResidualModelState",
    "ResidualModelV2",
    "make_model",
]
