"""Fourth-round (v4) Group B cross-machine reference policies, paired attribution, and counterfactuals.

Implements:
- :func:`make_reference_policy_v4` returning :class:`V4ReferencePolicy` (:class:`ReferencePolicyV4`):
  G0/G1/G3 baselines plus v4 R1 (pre-exhaust condition-matched single-source startup),
  R2 (two consecutive 199-cycle blocks guarded threshold ``max(T_floor, T2)`` shadow mode),
  WAIT_T2, and G3_DELAYED_T2 (unprotected delayed T2 sharing exact state copy up to R2 switch).
- :func:`build_paired_attribution_table_v4`: label-free per-cycle paired attribution table.
- :func:`run_reference_6arm_comparison_v4`: fixed 6-arm Z comparison sharing exact switch state.
- :func:`run_reference_counterfactuals_v4`: 5 pre-registered counterfactual experiments (CF1-CF5).

Dependency & Isolation Rules
----------------------------
- Imports shared contracts only from ``transfer_v4``, ``transfer_v3``, ``joint_inputs``,
  and ``stage_selection``. Never imports Group C or Group D modules.
- Strictly label-free and machine-ID-free (never reads label columns or branches on machine IDs).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    F1ScenarioSplitV3,
    SourcePriorV3,
    SourceReferenceSummaryV3,
    TargetHistorySeedV3,
    TransferInputV3,
    _hash_cycle_decisions_v3,
    aggregate_cycle_decisions_v3,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    COUNTERFACTUAL_IDS_V4,
    COUNTERFACTUAL_WINDOW_COLUMNS_V4,
    FORBIDDEN_INPUT_LABEL_COLS_V4,
    INTERFACE_VERSION_V4,
    PAIRED_ATTRIBUTION_COLUMNS_V4,
    PER_TIME_SCORE_COLUMNS_V4,
    R1_STEADY_CHANNEL_COLS_V4,
    REFERENCE_6ARM_IDS_V4,
    CounterfactualSuiteResultV4,
    CausalScorerV3,
    CycleDecisionV4,
    FeedbackEventV4,
    Reference6ArmResultV4,
    ReferenceDecisionV4,
    ReferencePolicyV4,
    ReferenceReplayResultV4,
    ReferenceSpecV4,
    ReferenceStateV4,
    ReferenceUpdateRecordV4,
    RegimeGuardV4,
    SourcePriorV4,
    SourceR1ProfileV4,
    build_not_applicable_score_frame_v4,
    build_v4_score_frame,
    compute_config_hash_v4,
    extract_pre_exhaust_steady_row_v4,
    run_reference_replay_v4,
    upgrade_transfer_input_v3_to_v4,
    upgrade_v3_scores_to_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
    validate_v4_unified_input,
)
from capsule_leak_pred.features.joint_inputs import (
    JointInputBundle,
    RouteConfigSpec,
    RouteFitResult,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

VALID_V4_FAMILIES: frozenset[str] = frozenset(
    {"G0", "G1_T0", "G1_T2", "G3", "WAIT_T2", "G3_DELAYED_T2", "R1_T2", "G3_R2", "R1_R2"}
)

CORE_TEMP_CHANNELS_V4: tuple[str, ...] = (
    "p0_init_temp_c",
    "p3b_pre_temp_at_t0_c",
    "p3b_pre_slope_at_t0_c",
)
CORE_PRESS_CHANNELS_V4: tuple[str, ...] = (
    "p1_plateau_pressure_bar",
    "p3b_hold_pressure_bar",
)

DEFAULT_REFERENCE_V4_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "reference_v4.yaml"
)

DEFAULT_REFERENCE_V4_CONFIG: dict[str, Any] = {
    "version": 4,
    "study": "reference_weak_leak_v4",
    "interface_version": INTERFACE_VERSION_V4,
    "seed": 42,
    "defaults": {
        "alpha": 0.005,
        "min_cal_rank_n": 199,
        "rolling_window_w": 200,
        "min_target_blend_n": 20,
        "blend_shrinkage_k": 50.0,
        "local_fit_complete_days": 3,
        "min_fit_scale_samples": 4,
        "iqr_to_sigma_divisor": 1.349,
        "resolution_min_floor": 0.05,
        "r1_resolution_min_floor": 1.0e-3,
        "upper_quantile": 0.95,
        "quantile_method": "linear",
        "quarantine_alarms": True,
        "quarantine_unscorable": True,
        "quarantine_suspected_switch": True,
        "r1_steady_channels": list(R1_STEADY_CHANNEL_COLS_V4),
        "r1_core_temp_channels": list(CORE_TEMP_CHANNELS_V4),
        "r1_core_press_channels": list(CORE_PRESS_CHANNELS_V4),
        "r1_optional_setpoint_col": "pressure_setpoint_bar",
        "r1_require_both_sources_and_target_setpoint": True,
        "r1_support_quantile": 0.95,
        "r1_tie_tol": 1.0e-9,
        "r2_block1_n": 199,
        "r2_block2_n": 199,
        "r2_allow_short_block_merge": False,
        "r2_shadow_only": True,
        "h_init_history_mode": "auto",
        "g3_startup_mode": "source_prior",
        "g3_local_t2_seed_mode": "keep_quarantined_queue",
        "require_all_sources_valid": False,
        "snapshot_on_clean_admit": True,
        "bootstrap_window_cap": 200,
    },
    "policies": [
        {
            "policy_id": "Z_R1_R2_combo",
            "family": "R1_R2",
            "description": "R1 pre-exhaust condition-matched single-source startup plus R2 199+199 guarded T2.",
        },
        {
            "policy_id": "Z_G3_T2_orig",
            "family": "G3",
            "description": "Original G3 source-prior startup switching at 199 cal cycles to unprotected T2.",
        },
        {
            "policy_id": "Z_wait_T2_orig",
            "family": "WAIT_T2",
            "description": "Pure waiting startup with no alarms until local 3-day fit + 199 cal enable T2.",
        },
        {
            "policy_id": "Z_G3_T2_delayed_unprotected",
            "family": "G3_DELAYED_T2",
            "description": "G3 startup sharing exact state copy up to R2 switch, then unprotected T2.",
        },
        {
            "policy_id": "Z_R1_T2_orig",
            "family": "R1_T2",
            "description": "R1 pre-exhaust condition-matched single-source startup + original T2 switch.",
        },
        {
            "policy_id": "Z_G3_R2_guarded",
            "family": "G3_R2",
            "description": "G3 startup sharing state copy with delayed unprotected T2 + T_floor=max(T0_1,T0_2).",
        },
        {
            "policy_id": "G0_source_frozen",
            "family": "G0",
            "rolling_window_w": 0,
            "description": "Frozen source max raw threshold prior with no target updates.",
        },
        {
            "policy_id": "G1_local_T0",
            "family": "G1_T0",
            "rolling_window_w": 0,
            "description": "Local T0 order-statistic threshold after 3 fit days and >=199 cal cycles.",
        },
        {
            "policy_id": "G1_local_T2",
            "family": "G1_T2",
            "description": "Local T2 rolling W=200 threshold with quarantine for alarms, unscorable, switches.",
        },
    ],
    "arms_6way": list(REFERENCE_6ARM_IDS_V4),
    "counterfactuals": {
        "cf_ids": list(COUNTERFACTUAL_IDS_V4),
        "cf3_switch_window_cycles": 20,
        "cf4_inject_bursts": [1, 5, 6],
        "cf4_inject_position": 5,
        "cf4_inject_score_c": 40.9,
        "cf4_inject_multiplier": 5.0,
        "cf4_feedback_delay_days": 7.0,
        "cf5_p4a_max_tau_s": 20,
        "cf5_min_consecutive_fresh": 3,
    },
    "paired_attribution": {
        "pair_grouping": "same_day_anon",
        "default_feedback_status": "pending_untracked",
    },
}

_POLICY_ALIASES: dict[str, str] = {
    "G3_shared_to_local_T2": "Z_G3_T2_orig",
    "WAIT_T2": "Z_wait_T2_orig",
    "G3_DELAYED_T2": "Z_G3_T2_delayed_unprotected",
    "R1_T2": "Z_R1_T2_orig",
    "G3_R2": "Z_G3_R2_guarded",
    "R1_R2": "Z_R1_R2_combo",
}

_CF_ID_ALIASES: dict[str, str] = {
    "CF1": "CF1_cal_window",
    "CF2": "CF2_history_window",
    "CF3": "CF3_switch_handling",
    "CF4": "CF4_feedback_delay",
    "CF5": "CF5_cu119_visibility",
}


# ---------------------------------------------------------------------------
# Configuration & Numeric Helpers
# ---------------------------------------------------------------------------


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def _apply_transfer_v4_cfg_compat(merged: dict[str, Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt keys when caller passes transfer_v4.yaml or flat default overrides."""
    defaults = dict(merged["defaults"])
    cf_cfg = dict(merged.get("counterfactuals", {}))

    if isinstance(raw.get("reference_v4"), Mapping):
        r4 = raw["reference_v4"]
        for key in (
            "alpha",
            "min_cal_rank_n",
            "rolling_window_w",
            "local_fit_complete_days",
            "r1_steady_channels",
            "r1_optional_setpoint_col",
            "r1_require_both_sources_and_target_setpoint",
            "r1_support_quantile",
            "r1_tie_tol",
            "r1_iqr_to_sigma_divisor",
            "r2_block1_n",
            "r2_block2_n",
            "r2_allow_short_block_merge",
            "r2_shadow_only",
        ):
            if key in r4:
                dst_k = "iqr_to_sigma_divisor" if key == "r1_iqr_to_sigma_divisor" else key
                defaults[dst_k] = r4[key]

    if isinstance(raw.get("f1_splits"), Mapping):
        f1 = raw["f1_splits"]
        if "auto_local_fit_complete_days" in f1:
            defaults["local_fit_complete_days"] = f1["auto_local_fit_complete_days"]
        if "auto_local_min_cal_n" in f1:
            defaults["min_cal_rank_n"] = f1["auto_local_min_cal_n"]

    if isinstance(raw.get("f0_contract"), Mapping):
        f0 = raw["f0_contract"]
        if "resolution_min_floor" in f0:
            defaults["resolution_min_floor"] = f0["resolution_min_floor"]

    if isinstance(raw.get("regime_stress_v4"), Mapping):
        rs = raw["regime_stress_v4"]
        if "stress_inject_bursts" in rs:
            cf_cfg["cf4_inject_bursts"] = list(rs["stress_inject_bursts"])
        if "feedback_delay_days" in rs:
            cf_cfg["cf4_feedback_delay_days"] = float(rs["feedback_delay_days"])

    for key in list(defaults.keys()):
        if key in raw and not isinstance(raw[key], Mapping):
            defaults[key] = raw[key]

    merged["defaults"] = defaults
    merged["counterfactuals"] = cf_cfg
    return merged


def load_reference_v4_config(cfg: Mapping[str, Any] | Path | str | None = None) -> dict[str, Any]:
    """Load reference_v4 YAML configuration merged safely over built-in defaults."""
    base = _deep_merge_dicts(DEFAULT_REFERENCE_V4_CONFIG, {})
    if DEFAULT_REFERENCE_V4_CONFIG_PATH.exists():
        disk_raw = yaml.safe_load(DEFAULT_REFERENCE_V4_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        if isinstance(disk_raw, Mapping):
            base = _deep_merge_dicts(base, disk_raw)

    if cfg is None:
        return base
    if isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        merged = _deep_merge_dicts(base, loaded)
        return _apply_transfer_v4_cfg_compat(merged, loaded)
    if isinstance(cfg, Mapping):
        merged = _deep_merge_dicts(base, cfg)
        return _apply_transfer_v4_cfg_compat(merged, cfg)
    raise TypeError(f"Unsupported cfg type for reference_v4: {type(cfg).__name__}")


def build_reference_specs_v4(cfg: Mapping[str, Any] | None = None) -> list[ReferenceSpecV4]:
    """Build ordered list of pre-registered ReferenceSpecV4 policy specifications."""
    use_cfg = load_reference_v4_config(cfg)
    dcfg = use_cfg["defaults"]
    policies_cfg = use_cfg.get("policies", DEFAULT_REFERENCE_V4_CONFIG["policies"])

    if bool(dcfg.get("r2_allow_short_block_merge", False)):
        raise ValueError("R2 strictly forbids merging short blocks (r2_allow_short_block_merge must be False)")

    shared_params = {
        "min_fit_scale_samples": int(dcfg.get("min_fit_scale_samples", 4)),
        "iqr_to_sigma_divisor": float(dcfg.get("iqr_to_sigma_divisor", 1.349)),
        "resolution_min_floor": float(dcfg.get("resolution_min_floor", 0.05)),
        "r1_resolution_min_floor": float(dcfg.get("r1_resolution_min_floor", 1.0e-3)),
        "r1_core_temp_channels": list(dcfg.get("r1_core_temp_channels", CORE_TEMP_CHANNELS_V4)),
        "r1_core_press_channels": list(dcfg.get("r1_core_press_channels", CORE_PRESS_CHANNELS_V4)),
        "r1_optional_setpoint_col": str(dcfg.get("r1_optional_setpoint_col", "pressure_setpoint_bar")),
        "r1_require_both_sources_and_target_setpoint": bool(
            dcfg.get("r1_require_both_sources_and_target_setpoint", True)
        ),
        "upper_quantile": float(dcfg.get("upper_quantile", 0.95)),
        "quantile_method": str(dcfg.get("quantile_method", "linear")),
        "quarantine_alarms": bool(dcfg.get("quarantine_alarms", True)),
        "quarantine_unscorable": bool(dcfg.get("quarantine_unscorable", True)),
        "quarantine_suspected_switch": bool(dcfg.get("quarantine_suspected_switch", True)),
        "h_init_history_mode": str(dcfg.get("h_init_history_mode", "auto")),
        "g3_startup_mode": str(dcfg.get("g3_startup_mode", "source_prior")),
        "g3_local_t2_seed_mode": str(dcfg.get("g3_local_t2_seed_mode", "keep_quarantined_queue")),
        "require_all_sources_valid": bool(dcfg.get("require_all_sources_valid", False)),
        "snapshot_on_clean_admit": bool(dcfg.get("snapshot_on_clean_admit", True)),
        "bootstrap_window_cap": int(dcfg.get("bootstrap_window_cap", 200)),
        "min_target_blend_n": int(dcfg.get("min_target_blend_n", 20)),
        "blend_shrinkage_k": float(dcfg.get("blend_shrinkage_k", 50.0)),
    }

    specs: list[ReferenceSpecV4] = []
    for entry in policies_cfg:
        fam = str(entry["family"])
        if fam not in VALID_V4_FAMILIES:
            raise ValueError(f"Unsupported reference_v4 policy family {fam!r}")
        allow_merge = bool(entry.get("r2_allow_short_block_merge", dcfg.get("r2_allow_short_block_merge", False)))
        if allow_merge:
            raise ValueError("R2 strictly forbids merging short blocks (r2_allow_short_block_merge must be False)")
        params = dict(shared_params)
        for qk in ("quarantine_alarms", "quarantine_unscorable", "quarantine_suspected_switch"):
            if qk in entry:
                params[qk] = bool(entry[qk])
        if isinstance(entry.get("params"), Mapping):
            params.update(entry["params"])
        default_w = 0 if fam in ("G0", "G1_T0") else int(dcfg["rolling_window_w"])
        specs.append(
            ReferenceSpecV4(
                policy_id=str(entry["policy_id"]),
                family=fam,
                alpha=float(entry.get("alpha", dcfg["alpha"])),
                min_cal_rank_n=int(entry.get("min_cal_rank_n", dcfg["min_cal_rank_n"])),
                rolling_window_w=int(entry.get("rolling_window_w", default_w)),
                local_fit_complete_days=int(
                    entry.get("local_fit_complete_days", dcfg["local_fit_complete_days"])
                ),
                r1_steady_channels=tuple(
                    str(c) for c in entry.get("r1_steady_channels", dcfg["r1_steady_channels"])
                ),
                r1_support_quantile=float(entry.get("r1_support_quantile", dcfg["r1_support_quantile"])),
                r1_tie_tol=float(entry.get("r1_tie_tol", dcfg["r1_tie_tol"])),
                r2_block1_n=int(entry.get("r2_block1_n", dcfg["r2_block1_n"])),
                r2_block2_n=int(entry.get("r2_block2_n", dcfg["r2_block2_n"])),
                r2_allow_short_block_merge=False,
                r2_shadow_only=bool(entry.get("r2_shadow_only", dcfg.get("r2_shadow_only", True))),
                params=params,
                description=str(entry.get("description", "")),
            )
        )
    return specs


def _finite_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def _json_float(val: float) -> float | None:
    f = float(val)
    return f if math.isfinite(f) else None


def _from_json_float(val: Any) -> float:
    return float("nan") if val is None else float(val)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return _json_float(float(obj))
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _robust_loc_scale(
    values: Sequence[float] | np.ndarray,
    resolution_floor: float,
    *,
    min_samples: int = 4,
    iqr_divisor: float = 1.349,
) -> tuple[float, float, bool]:
    """Estimate robust median location and IQR/1.349 scale bounded by confirmed resolution floor."""
    fin = _finite_1d(values)
    if fin.size < max(1, int(min_samples)):
        return (float(np.median(fin)) if fin.size > 0 else float("nan")), float("nan"), False
    med = float(np.median(fin))
    iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25))
    floor_val = float(resolution_floor) if math.isfinite(float(resolution_floor)) else 0.0
    scale = max(iqr / float(iqr_divisor), max(0.0, floor_val))
    if not math.isfinite(med) or not math.isfinite(scale) or scale <= 0.0:
        return med, float("nan"), False
    return med, scale, True


def _t2_threshold_from_queue(
    queue: Sequence[float],
    h0: float,
    window_w: int,
    upper_quantile: float,
    quantile_method: str,
) -> tuple[float, float, float, str]:
    """Compute T2 threshold max(H0, Q + (Q - M)) from quarantined rolling queue."""
    if not math.isfinite(float(h0)):
        return float("nan"), float("nan"), float("nan"), "local_h0_missing"
    w = int(window_w)
    if w <= 0 or len(queue) < w:
        return float(h0), float("nan"), float("nan"), "local_t2_warmup_h0"
    arr = np.asarray(queue[-w:], dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size < w:
        return float(h0), float("nan"), float("nan"), "local_t2_warmup_h0"
    med = float(np.median(fin))
    q_up = float(np.quantile(fin, float(upper_quantile), method=str(quantile_method)))
    cand = q_up + (q_up - med)
    thr = max(float(h0), cand)
    reason = "local_t2_raised" if cand > float(h0) else "local_t2_floored_h0"
    return thr, med, q_up, reason


def _compute_r2_block_diagnostics(
    scores: Sequence[float],
    days: Sequence[int] | None = None,
) -> dict[str, float]:
    """Diagnostic-only tail mean and per-day concentration metrics (never used as switch gates)."""
    fin = _finite_1d(scores)
    if fin.size == 0:
        return {"tail_mean_5pct": float("nan"), "day_max_share": float("nan")}
    q95 = float(np.quantile(fin, 0.95))
    tail = fin[fin >= q95]
    tail_mean = float(np.mean(tail)) if tail.size > 0 else float(np.mean(fin))
    day_max_share = float("nan")
    if days is not None and len(days) == len(scores) and len(days) > 0:
        d_arr = np.asarray(days, dtype=np.int64)
        s_arr = np.asarray(scores, dtype=np.float64)
        hi_mask = np.isfinite(s_arr) & (s_arr >= q95)
        if np.any(hi_mask):
            _, counts = np.unique(d_arr[hi_mask], return_counts=True)
            day_max_share = float(np.max(counts) / float(np.sum(counts)))
        else:
            day_max_share = 0.0
    return {"tail_mean_5pct": tail_mean, "day_max_share": day_max_share}


def _seed_h_rolling_queue(
    fit_arr: np.ndarray,
    cal_arr: np.ndarray,
    config_id: str,
    spec: ReferenceSpecV4,
) -> tuple[float, ...]:
    """Select Scenario H initial rolling history matching v3 Route A vs learned-model rules."""
    w = int(spec.rolling_window_w)
    if w <= 0:
        return ()
    fit_fin = _finite_1d(fit_arr)
    cal_fin = _finite_1d(cal_arr)
    mode = str(spec.params.get("h_init_history_mode", "auto")).strip().lower()
    if mode == "cal_only" or (mode == "auto" and not str(config_id).startswith("A_")):
        chosen = cal_fin
    else:
        chosen = (
            np.concatenate([fit_fin, cal_fin])
            if (fit_fin.size and cal_fin.size)
            else (cal_fin if cal_fin.size else fit_fin)
        )
    if chosen.size > w:
        chosen = chosen[-w:]
    return tuple(float(x) for x in chosen.tolist())


def _is_prior_usable_for_g0(prior: SourcePriorV4 | None) -> bool:
    return bool(
        prior is not None
        and prior.g3_prior.applicable
        and math.isfinite(float(prior.g3_prior.prior_raw_threshold))
    )


def _is_prior_usable_for_g3(prior: SourcePriorV4 | None) -> bool:
    if prior is None:
        return False
    gp = prior.g3_prior
    return bool(
        gp.applicable
        and math.isfinite(float(gp.prior_median))
        and math.isfinite(float(gp.prior_scale))
        and float(gp.prior_scale) > 0.0
        and math.isfinite(float(gp.prior_std_threshold_h))
    )


def _g3_startup_threshold(prior: SourcePriorV4) -> tuple[float, float, float]:
    gp = prior.g3_prior
    m_p = float(gp.prior_median)
    s_p = float(gp.prior_scale)
    thr_p = float(m_p + float(gp.prior_std_threshold_h) * s_p)
    return thr_p, m_p, s_p


# ---------------------------------------------------------------------------
# Serialization Helpers for SourcePriorV4 & ReferenceStateV4
# ---------------------------------------------------------------------------


def _serialize_spec(spec: ReferenceSpecV4) -> dict[str, Any]:
    return {
        "policy_id": spec.policy_id,
        "family": spec.family,
        "alpha": float(spec.alpha),
        "min_cal_rank_n": int(spec.min_cal_rank_n),
        "rolling_window_w": int(spec.rolling_window_w),
        "local_fit_complete_days": int(spec.local_fit_complete_days),
        "r1_steady_channels": list(spec.r1_steady_channels),
        "r1_support_quantile": float(spec.r1_support_quantile),
        "r1_tie_tol": float(spec.r1_tie_tol),
        "r2_block1_n": int(spec.r2_block1_n),
        "r2_block2_n": int(spec.r2_block2_n),
        "r2_allow_short_block_merge": bool(spec.r2_allow_short_block_merge),
        "r2_shadow_only": bool(spec.r2_shadow_only),
        "params": _to_json_safe(dict(spec.params)),
        "description": spec.description,
    }


def _deserialize_spec(sp: Mapping[str, Any]) -> ReferenceSpecV4:
    return ReferenceSpecV4(
        policy_id=str(sp["policy_id"]),
        family=str(sp["family"]),
        alpha=float(sp["alpha"]),
        min_cal_rank_n=int(sp["min_cal_rank_n"]),
        rolling_window_w=int(sp["rolling_window_w"]),
        local_fit_complete_days=int(sp["local_fit_complete_days"]),
        r1_steady_channels=tuple(str(c) for c in sp["r1_steady_channels"]),
        r1_support_quantile=float(sp["r1_support_quantile"]),
        r1_tie_tol=float(sp["r1_tie_tol"]),
        r2_block1_n=int(sp["r2_block1_n"]),
        r2_block2_n=int(sp["r2_block2_n"]),
        r2_allow_short_block_merge=bool(sp["r2_allow_short_block_merge"]),
        r2_shadow_only=bool(sp["r2_shadow_only"]),
        params=dict(sp.get("params", {})),
        description=str(sp.get("description", "")),
    )


def _serialize_g3_prior(gp: SourcePriorV3) -> dict[str, Any]:
    return {
        "policy_id": str(gp.policy_id),
        "family": str(gp.family),
        "source_keys": list(gp.source_keys),
        "prior_median": _json_float(gp.prior_median),
        "prior_scale": _json_float(gp.prior_scale),
        "prior_std_threshold_h": _json_float(gp.prior_std_threshold_h),
        "prior_raw_threshold": _json_float(gp.prior_raw_threshold),
        "per_source_thresholds": {str(k): _json_float(v) for k, v in gp.per_source_thresholds.items()},
        "per_source_medians": {str(k): _json_float(v) for k, v in gp.per_source_medians.items()},
        "per_source_scales": {str(k): _json_float(v) for k, v in gp.per_source_scales.items()},
        "per_source_std_thresholds": {
            str(k): _json_float(v) for k, v in gp.per_source_std_thresholds.items()
        },
        "resolution_floor": _json_float(gp.resolution_floor),
        "applicable": bool(gp.applicable),
        "reason": str(gp.reason),
        "prior_version": str(gp.prior_version),
        "diagnostics": _to_json_safe(gp.diagnostics),
    }


def _deserialize_g3_prior(payload: Mapping[str, Any]) -> SourcePriorV3:
    return SourcePriorV3(
        policy_id=str(payload["policy_id"]),
        family=str(payload["family"]),
        source_keys=tuple(str(k) for k in payload["source_keys"]),
        prior_median=_from_json_float(payload["prior_median"]),
        prior_scale=_from_json_float(payload["prior_scale"]),
        prior_std_threshold_h=_from_json_float(payload["prior_std_threshold_h"]),
        prior_raw_threshold=_from_json_float(payload["prior_raw_threshold"]),
        per_source_thresholds={
            str(k): _from_json_float(v) for k, v in payload["per_source_thresholds"].items()
        },
        per_source_medians={
            str(k): _from_json_float(v) for k, v in payload["per_source_medians"].items()
        },
        per_source_scales={
            str(k): _from_json_float(v) for k, v in payload["per_source_scales"].items()
        },
        per_source_std_thresholds={
            str(k): _from_json_float(v) for k, v in payload["per_source_std_thresholds"].items()
        },
        resolution_floor=_from_json_float(payload["resolution_floor"]),
        applicable=bool(payload["applicable"]),
        reason=str(payload["reason"]),
        prior_version=str(payload["prior_version"]),
        diagnostics=dict(payload.get("diagnostics", {})),
    )


def _serialize_r1_profile(prof: SourceR1ProfileV4) -> dict[str, Any]:
    return {
        "source_key": str(prof.source_key),
        "active_channels": list(prof.active_channels),
        "channel_medians": {str(k): _json_float(v) for k, v in prof.channel_medians.items()},
        "channel_iqrs": {str(k): _json_float(v) for k, v in prof.channel_iqrs.items()},
        "channel_resolutions": {str(k): _json_float(v) for k, v in prof.channel_resolutions.items()},
        "setpoint_valid": bool(prof.setpoint_valid),
        "setpoint_median": _json_float(prof.setpoint_median),
        "setpoint_iqr": _json_float(prof.setpoint_iqr),
        "setpoint_resolution": _json_float(prof.setpoint_resolution),
        "fit_distance_q95": _json_float(prof.fit_distance_q95),
        "calibrated_threshold": _json_float(prof.calibrated_threshold),
        "fit_n": int(prof.fit_n),
        "cal_n": int(prof.cal_n),
        "applicable": bool(prof.applicable),
        "reason": str(prof.reason),
    }


def _deserialize_r1_profile(payload: Mapping[str, Any]) -> SourceR1ProfileV4:
    return SourceR1ProfileV4(
        source_key=str(payload["source_key"]),
        active_channels=tuple(str(c) for c in payload["active_channels"]),
        channel_medians={str(k): _from_json_float(v) for k, v in payload["channel_medians"].items()},
        channel_iqrs={str(k): _from_json_float(v) for k, v in payload["channel_iqrs"].items()},
        channel_resolutions={
            str(k): _from_json_float(v) for k, v in payload["channel_resolutions"].items()
        },
        setpoint_valid=bool(payload["setpoint_valid"]),
        setpoint_median=_from_json_float(payload["setpoint_median"]),
        setpoint_iqr=_from_json_float(payload["setpoint_iqr"]),
        setpoint_resolution=_from_json_float(payload["setpoint_resolution"]),
        fit_distance_q95=_from_json_float(payload["fit_distance_q95"]),
        calibrated_threshold=_from_json_float(payload["calibrated_threshold"]),
        fit_n=int(payload["fit_n"]),
        cal_n=int(payload["cal_n"]),
        applicable=bool(payload["applicable"]),
        reason=str(payload["reason"]),
    )


def _serialize_prior_v4(prior: SourcePriorV4 | None) -> dict[str, Any] | None:
    if prior is None:
        return None
    return {
        "policy_id": str(prior.policy_id),
        "family": str(prior.family),
        "g3_prior": _serialize_g3_prior(prior.g3_prior),
        "r1_profiles": {str(k): _serialize_r1_profile(v) for k, v in prior.r1_profiles.items()},
        "prior_version": str(prior.prior_version),
        "prior_accept_time": _json_float(prior.prior_accept_time),
        "applicable": bool(prior.applicable),
        "reason": str(prior.reason),
        "diagnostics": _to_json_safe(prior.diagnostics),
    }


def _deserialize_prior_v4(payload: Mapping[str, Any] | None) -> SourcePriorV4 | None:
    if payload is None:
        return None
    return SourcePriorV4(
        policy_id=str(payload["policy_id"]),
        family=str(payload["family"]),
        g3_prior=_deserialize_g3_prior(payload["g3_prior"]),
        r1_profiles={
            str(k): _deserialize_r1_profile(v) for k, v in payload["r1_profiles"].items()
        },
        prior_version=str(payload["prior_version"]),
        prior_accept_time=_from_json_float(payload["prior_accept_time"]),
        applicable=bool(payload["applicable"]),
        reason=str(payload["reason"]),
        diagnostics=dict(payload.get("diagnostics", {})),
    )


# ---------------------------------------------------------------------------
# R1 Pre-Exhaust Steady Fitting & Single-Source Condition Matching
# ---------------------------------------------------------------------------


def _assert_input_label_free_v4(inp: TransferInputV3, name: str) -> None:
    bad_c = FORBIDDEN_INPUT_LABEL_COLS_V4.intersection(inp.cycles.columns)
    if bad_c:
        raise ValueError(f"{name}.cycles contains forbidden label columns: {sorted(bad_c)}")
    if inp.observations is not None:
        bad_o = FORBIDDEN_INPUT_LABEL_COLS_V4.intersection(inp.observations.columns)
        if bad_o:
            raise ValueError(f"{name}.observations contains forbidden label columns: {sorted(bad_o)}")


def _fit_channel_robust_stats(
    values: np.ndarray,
    *,
    min_samples: int,
    res_floor: float,
) -> tuple[bool, float, float, float, str]:
    """Compute fit-period median and IQR bounded by resolution; drop constant channels."""
    fin = _finite_1d(values)
    if fin.size < max(1, int(min_samples)):
        return False, float("nan"), float("nan"), float("nan"), "insufficient_samples"
    ptp = float(np.max(fin) - np.min(fin))
    sd = float(np.std(fin))
    if not math.isfinite(ptp) or ptp <= 1e-12 or sd <= 1e-12 or np.unique(np.round(fin, 9)).size < 2:
        return False, float(np.median(fin)), 0.0, 0.0, "constant_channel_dropped"
    med = float(np.median(fin))
    res = estimate_measurement_resolution(fin, min_floor=float(res_floor), eps=1e-9)
    iqr_raw = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25))
    iqr = max(iqr_raw, res)
    if not (math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0):
        return False, med, float("nan"), res, "non_finite_scale"
    return True, med, iqr, res, "ok"


def _fit_source_r1_profile(
    fit_input: TransferInputV3,
    cal_threshold: float,
    cal_n: int,
    spec: ReferenceSpecV4,
) -> tuple[SourceR1ProfileV4, dict[str, list[float | None]]]:
    """Fit label-free pre-exhaust steady R1 profile strictly on fit_input."""
    sk = str(fit_input.state_key)
    min_samples = int(spec.params.get("min_fit_scale_samples", 4))
    r1_res_floor = float(spec.params.get("r1_resolution_min_floor", 1.0e-3))
    sp_col = str(spec.params.get("r1_optional_setpoint_col", "pressure_setpoint_bar"))
    core_temp = set(str(c) for c in spec.params.get("r1_core_temp_channels", CORE_TEMP_CHANNELS_V4))
    core_press = set(str(c) for c in spec.params.get("r1_core_press_channels", CORE_PRESS_CHANNELS_V4))

    n = fit_input.n_cycles
    cyc = fit_input.cycles
    steady_ok_col = (
        cyc["pre_exhaust_steady_ok"].to_numpy(dtype=bool)
        if "pre_exhaust_steady_ok" in cyc.columns
        else np.ones(n, dtype=bool)
    )
    all_cols = list(spec.r1_steady_channels) + [sp_col]
    extracted_cols: dict[str, list[float | None]] = {c: [] for c in all_cols}
    for i in range(n):
        if not bool(steady_ok_col[i]):
            continue
        row_d = extract_pre_exhaust_steady_row_v4(fit_input, i)
        for c in all_cols:
            v = float(row_d.get(c, float("nan")))
            extracted_cols[c].append(v if math.isfinite(v) else None)

    fit_valid_n = len(next(iter(extracted_cols.values()))) if extracted_cols else 0
    active_channels: list[str] = []
    ch_meds: dict[str, float] = {}
    ch_iqrs: dict[str, float] = {}
    ch_res: dict[str, float] = {}
    dropped_reasons: dict[str, str] = {}

    for col in spec.r1_steady_channels:
        arr = np.array(
            [float("nan") if v is None else float(v) for v in extracted_cols[col]],
            dtype=np.float64,
        )
        ok, med, iqr, res, rsn = _fit_channel_robust_stats(
            arr, min_samples=min_samples, res_floor=r1_res_floor
        )
        if ok:
            active_channels.append(col)
            ch_meds[col] = med
            ch_iqrs[col] = iqr
            ch_res[col] = res
        else:
            dropped_reasons[col] = rsn

    sp_arr = np.array(
        [float("nan") if v is None else float(v) for v in extracted_cols[sp_col]],
        dtype=np.float64,
    )
    sp_ok, sp_med, sp_iqr, sp_res, sp_rsn = _fit_channel_robust_stats(
        sp_arr, min_samples=min_samples, res_floor=r1_res_floor
    )

    has_core_temp = bool(core_temp.intersection(active_channels))
    has_core_press = bool(core_press.intersection(active_channels))
    fit_q95 = float("nan")

    if active_channels and fit_valid_n > 0:
        row_dists: list[float] = []
        for row_idx in range(fit_valid_n):
            terms: list[float] = []
            for col in active_channels:
                raw_v = extracted_cols[col][row_idx]
                if raw_v is not None and math.isfinite(float(raw_v)):
                    terms.append(abs(float(raw_v) - ch_meds[col]) / ch_iqrs[col])
            if len(terms) == len(active_channels) and terms:
                row_dists.append(float(np.mean(terms)))
        if row_dists:
            fit_q95 = float(np.quantile(np.asarray(row_dists, dtype=np.float64), spec.r1_support_quantile))

    thr_ok = bool(math.isfinite(float(cal_threshold)) and int(cal_n) >= int(spec.min_cal_rank_n))
    applicable = bool(
        has_core_temp and has_core_press and math.isfinite(fit_q95) and thr_ok and len(active_channels) > 0
    )
    if applicable:
        reason = "ok"
    elif not (has_core_temp and has_core_press):
        reason = f"missing_core_steady_channels:{sorted(dropped_reasons.keys())}"
    elif not thr_ok:
        reason = f"insufficient_source_cal(n={cal_n}<{spec.min_cal_rank_n})"
    else:
        reason = "r1_fit_distance_unavailable"

    prof = SourceR1ProfileV4(
        source_key=sk,
        active_channels=tuple(active_channels),
        channel_medians=ch_meds,
        channel_iqrs=ch_iqrs,
        channel_resolutions=ch_res,
        setpoint_valid=bool(sp_ok),
        setpoint_median=sp_med if sp_ok else float("nan"),
        setpoint_iqr=sp_iqr if sp_ok else float("nan"),
        setpoint_resolution=sp_res if sp_ok else float(r1_res_floor),
        fit_distance_q95=fit_q95,
        calibrated_threshold=float(cal_threshold) if thr_ok else float("nan"),
        fit_n=int(fit_valid_n),
        cal_n=int(cal_n),
        applicable=applicable,
        reason=reason,
    )
    if not sp_ok:
        dropped_reasons[sp_col] = sp_rsn
    return prof, extracted_cols


def _compute_subset_q95(
    prof: SourceR1ProfileV4,
    used_channels: Sequence[str],
    fit_records: Mapping[str, Sequence[float | None]] | None,
    support_quantile: float,
    setpoint_col: str,
) -> float:
    """Compute exact source fit-period q95 support radius on the active channel subset."""
    if tuple(used_channels) == prof.active_channels and math.isfinite(prof.fit_distance_q95):
        return float(prof.fit_distance_q95)
    if fit_records is None:
        return float(prof.fit_distance_q95)

    n_rows = len(next(iter(fit_records.values()))) if fit_records else 0
    if n_rows == 0:
        return float(prof.fit_distance_q95)

    meds = dict(prof.channel_medians)
    iqrs = dict(prof.channel_iqrs)
    if setpoint_col in used_channels and prof.setpoint_valid:
        meds[setpoint_col] = float(prof.setpoint_median)
        iqrs[setpoint_col] = float(prof.setpoint_iqr)

    dists: list[float] = []
    for idx in range(n_rows):
        vals: list[float] = []
        for col in used_channels:
            col_seq = fit_records.get(col)
            if col_seq is None or idx >= len(col_seq):
                break
            v = col_seq[idx]
            if v is None or not math.isfinite(float(v)) or col not in meds or col not in iqrs:
                break
            vals.append(abs(float(v) - meds[col]) / iqrs[col])
        if len(vals) == len(used_channels) and vals:
            dists.append(float(np.mean(vals)))
    if dists:
        return float(np.quantile(np.asarray(dists, dtype=np.float64), float(support_quantile)))
    return float(prof.fit_distance_q95)


def _select_r1_source(
    prior: SourcePriorV4 | None,
    pre_exhaust: Mapping[str, float] | None,
    spec: ReferenceSpecV4,
) -> tuple[str, float, bool, str]:
    """Select closest qualified source via R1 steady channels, or fallback to G3/insufficient_info."""
    has_g3 = _is_prior_usable_for_g3(prior)
    g3_thr = _g3_startup_threshold(prior)[0] if (prior is not None and has_g3) else float("nan")

    if prior is None or not prior.r1_profiles:
        if has_g3:
            return "", g3_thr, True, "r1_no_profiles_fallback_g3"
        return "", float("nan"), True, "insufficient_info_no_prior"

    app_profiles = {
        k: p for k, p in prior.r1_profiles.items() if p.applicable and math.isfinite(p.calibrated_threshold)
    }
    if not app_profiles:
        if has_g3:
            return "", g3_thr, True, "r1_profiles_inapplicable_fallback_g3"
        return "", float("nan"), True, "insufficient_info_no_qualified_source_or_g3"

    if pre_exhaust is None:
        if has_g3:
            return "", g3_thr, True, "r1_missing_pre_exhaust_fallback_g3"
        return "", float("nan"), True, "insufficient_info_missing_pre_exhaust"

    sp_col = str(spec.params.get("r1_optional_setpoint_col", "pressure_setpoint_bar"))
    require_both_sp = bool(spec.params.get("r1_require_both_sources_and_target_setpoint", True))
    core_temp = set(str(c) for c in spec.params.get("r1_core_temp_channels", CORE_TEMP_CHANNELS_V4))
    core_press = set(str(c) for c in spec.params.get("r1_core_press_channels", CORE_PRESS_CHANNELS_V4))

    # Same set of non-missing non-constant steady channels across all applicable sources & target.
    common_cols: list[str] = []
    for col in spec.r1_steady_channels:
        if not all(col in p.active_channels for p in app_profiles.values()):
            continue
        t_val = pre_exhaust.get(col, float("nan"))
        if t_val is not None and math.isfinite(float(t_val)):
            common_cols.append(col)

    # Optional setpoint: include only when all sources AND target have valid non-constant setpoint.
    sp_t = pre_exhaust.get(sp_col, float("nan"))
    target_sp_ok = sp_t is not None and math.isfinite(float(sp_t))
    all_src_sp_ok = (
        all(p.setpoint_valid for p in prior.r1_profiles.values())
        if require_both_sp
        else all(p.setpoint_valid for p in app_profiles.values())
    )
    if target_sp_ok and all_src_sp_ok:
        common_cols.append(sp_col)

    if not core_temp.intersection(common_cols) or not core_press.intersection(common_cols):
        if has_g3:
            return "", g3_thr, True, "r1_missing_core_temp_or_press_fallback_g3"
        return "", float("nan"), True, "insufficient_info_missing_core_channels"

    fit_records_by_src = prior.diagnostics.get("r1_fit_records", {}) if isinstance(prior.diagnostics, Mapping) else {}
    qualified: list[tuple[float, str, float]] = []
    out_of_support: list[str] = []

    for sk, prof in sorted(app_profiles.items()):
        terms: list[float] = []
        for col in common_cols:
            if col == sp_col:
                med = float(prof.setpoint_median)
                iqr = float(prof.setpoint_iqr)
            else:
                med = float(prof.channel_medians[col])
                iqr = float(prof.channel_iqrs[col])
            t_v = float(pre_exhaust[col])
            if not (math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0 and math.isfinite(t_v)):
                terms = []
                break
            terms.append(abs(t_v - med) / iqr)
        if not terms:
            continue
        dist = float(np.mean(terms))
        q95_s = _compute_subset_q95(
            prof,
            common_cols,
            fit_records_by_src.get(sk) if isinstance(fit_records_by_src, Mapping) else None,
            spec.r1_support_quantile,
            sp_col,
        )
        if math.isfinite(dist) and math.isfinite(q95_s) and dist <= q95_s + 1e-12:
            qualified.append((dist, sk, float(prof.calibrated_threshold)))
        else:
            out_of_support.append(sk)

    if not qualified:
        if has_g3:
            return "", g3_thr, True, f"r1_out_of_95pct_support_fallback_g3({','.join(out_of_support)})"
        return "", float("nan"), True, "insufficient_info_all_sources_out_of_support"

    qualified.sort(key=lambda item: (item[0], item[1]))
    best_dist, best_sk, best_thr = qualified[0]
    if len(qualified) >= 2:
        second_dist = qualified[1][0]
        if abs(second_dist - best_dist) <= float(spec.r1_tie_tol):
            if has_g3:
                return "", g3_thr, True, f"r1_tie_within_{spec.r1_tie_tol:.1e}_fallback_g3"
            return "", float("nan"), True, "insufficient_info_r1_tie_no_g3"

    return best_sk, best_thr, False, f"r1_matched_{best_sk}(d={best_dist:.4f})"


# ---------------------------------------------------------------------------
# Group B ReferencePolicyV4 Implementation
# ---------------------------------------------------------------------------


class V4ReferencePolicy:
    """ReferencePolicyV4 implementing G0/G1/G3, WAIT_T2, G3_DELAYED_T2, R1, and R2."""

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        self._cfg = load_reference_v4_config(cfg)
        self._specs = build_reference_specs_v4(self._cfg)

    def list_specs(self) -> list[ReferenceSpecV4]:
        """Return ordered list of ReferenceSpecV4 specifications."""
        return list(self._specs)

    def get_spec(self, policy_id: str) -> ReferenceSpecV4:
        """Retrieve a ReferenceSpecV4 by policy_id, family, or supported alias."""
        key = str(policy_id).strip()
        for sp in self._specs:
            if sp.policy_id == key:
                return sp
        alias = _POLICY_ALIASES.get(key)
        if alias is not None:
            for sp in self._specs:
                if sp.policy_id == alias:
                    return sp
        for sp in self._specs:
            if sp.family == key:
                return sp
        raise KeyError(f"Unknown reference_v4 policy_id {policy_id!r}")

    def fit_source_prior(
        self,
        source_fit_inputs: Sequence[TransferInputV3],
        source_cal_inputs: Sequence[TransferInputV3],
        scorer: CausalScorerV3,
        scorer_cfg: RouteConfigSpec,
        spec: ReferenceSpecV4,
        *,
        seed: int = 42,
    ) -> SourcePriorV4:
        """Fit multi-source G3 standardized prior and R1 steady profiles strictly on source day < 6."""
        if len(source_fit_inputs) != len(source_cal_inputs):
            raise ValueError(
                f"source_fit_inputs ({len(source_fit_inputs)}) != source_cal_inputs ({len(source_cal_inputs)})"
            )
        if not source_fit_inputs:
            empty_g3 = SourcePriorV3(
                policy_id=spec.policy_id,
                family=spec.family,
                source_keys=(),
                prior_median=float("nan"),
                prior_scale=float("nan"),
                prior_std_threshold_h=float("nan"),
                prior_raw_threshold=float("nan"),
                per_source_thresholds={},
                per_source_medians={},
                per_source_scales={},
                per_source_std_thresholds={},
                resolution_floor=0.0,
                applicable=False,
                reason="no_source_inputs",
                prior_version=f"{INTERFACE_VERSION_V4}|{spec.policy_id}|src=0|unusable",
            )
            return SourcePriorV4(
                policy_id=spec.policy_id,
                family=spec.family,
                g3_prior=empty_g3,
                r1_profiles={},
                prior_version=empty_g3.prior_version,
                prior_accept_time=float("nan"),
                applicable=False,
                reason="no_source_inputs",
            )

        min_fit_n = int(spec.params.get("min_fit_scale_samples", 4))
        iqr_div = float(spec.params.get("iqr_to_sigma_divisor", 1.349))
        res_floor_cfg = float(spec.params.get("resolution_min_floor", 0.05))
        require_all = bool(spec.params.get("require_all_sources_valid", False))

        summaries: list[SourceReferenceSummaryV3] = []
        r1_profiles: dict[str, SourceR1ProfileV4] = {}
        r1_fit_records: dict[str, dict[str, list[float | None]]] = {}
        per_thr: dict[str, float] = {}
        per_med: dict[str, float] = {}
        per_scl: dict[str, float] = {}
        per_h: dict[str, float] = {}
        valid_raw_keys: list[str] = []
        valid_std_keys: list[str] = []
        valid_floors: list[float] = []
        invalid_reasons: dict[str, str] = {}
        max_start_sec = 0.0

        for f_in, c_in in zip(source_fit_inputs, source_cal_inputs, strict=True):
            _assert_input_label_free_v4(f_in, "source_fit_input")
            _assert_input_label_free_v4(c_in, "source_cal_input")
            sk = str(f_in.state_key)
            fit_r = scorer.fit(f_in, scorer_cfg, seed=seed)
            f_max, f_sc = compute_whole_cycle_max_scores_v3(scorer.score(f_in, fit_r), f_in)
            c_max, c_sc = compute_whole_cycle_max_scores_v3(scorer.score(c_in, fit_r), c_in)
            f_vals = _finite_1d(f_max[f_sc])
            c_vals = _finite_1d(c_max[c_sc])
            res_floor = estimate_measurement_resolution(f_vals, min_floor=res_floor_cfg)

            summaries.append(
                SourceReferenceSummaryV3(
                    source_key=sk,
                    fit_scores=f_vals,
                    cal_scores=c_vals,
                    fit_resolution_floor=res_floor,
                )
            )
            m_s, s_s, scale_ok = _robust_loc_scale(
                f_vals, res_floor, min_samples=min_fit_n, iqr_divisor=iqr_div
            )
            thr_raw, n_cal, _, suff_raw = calibrate_order_stat_threshold(
                c_vals, float(spec.alpha), int(spec.min_cal_rank_n)
            )
            per_thr[sk] = float(thr_raw) if (suff_raw and math.isfinite(thr_raw)) else float("nan")
            per_med[sk] = m_s if scale_ok else float("nan")
            per_scl[sk] = s_s if scale_ok else float("nan")

            if scale_ok and c_vals.size > 0:
                z_cal = (c_vals - m_s) / s_s
                h_s, _, _, suff_h = calibrate_order_stat_threshold(
                    z_cal, float(spec.alpha), int(spec.min_cal_rank_n)
                )
                per_h[sk] = float(h_s) if (suff_h and math.isfinite(h_s)) else float("nan")
            else:
                suff_h = False
                per_h[sk] = float("nan")

            raw_ok = bool(suff_raw and math.isfinite(per_thr[sk]))
            std_ok = bool(scale_ok and suff_h and math.isfinite(per_h[sk]))
            if raw_ok:
                valid_raw_keys.append(sk)
            if std_ok:
                valid_std_keys.append(sk)
                valid_floors.append(res_floor)
            if not scale_ok:
                invalid_reasons[sk] = f"no_reliable_scale(fit_n={f_vals.size})"
            elif not raw_ok or not std_ok:
                invalid_reasons[sk] = f"insufficient_cal_samples(cal_n={n_cal}<{spec.min_cal_rank_n})"

            r1_prof, r1_recs = _fit_source_r1_profile(f_in, per_thr[sk], n_cal, spec)
            r1_profiles[sk] = r1_prof
            r1_fit_records[sk] = r1_recs

            if c_in.n_cycles > 0:
                max_start_sec = max(max_start_sec, float(c_in.cycles["start_sec"].max()))

        med_vals = [per_med[k] for k in valid_std_keys]
        scl_vals = [per_scl[k] for k in valid_std_keys]
        h_vals = [per_h[k] for k in valid_std_keys]
        raw_vals = [per_thr[k] for k in valid_raw_keys]

        prior_m = float(np.median(med_vals)) if med_vals else float("nan")
        prior_s = float(np.median(scl_vals)) if scl_vals else float("nan")
        prior_h = float(max(h_vals)) if h_vals else float("nan")
        prior_raw = float(max(raw_vals)) if raw_vals else float("nan")
        res_floor_all = float(np.median(valid_floors)) if valid_floors else res_floor_cfg

        if spec.family == "G0":
            g3_app = bool(raw_vals) and (not require_all or len(valid_raw_keys) == len(summaries))
            usable_n = len(valid_raw_keys)
        else:
            g3_app = bool(med_vals and scl_vals and h_vals and raw_vals) and (
                not require_all or len(valid_std_keys) == len(summaries)
            )
            usable_n = len(valid_std_keys)

        g3_reason = "ok" if (g3_app and not invalid_reasons) else (
            "partial_source_prior" if g3_app else ("no_reliable_scale" if (not med_vals or not scl_vals) else "insufficient_source_calibration")
        )
        g3_prior = SourcePriorV3(
            policy_id=spec.policy_id,
            family=spec.family,
            source_keys=tuple(s.source_key for s in summaries),
            prior_median=prior_m,
            prior_scale=prior_s,
            prior_std_threshold_h=prior_h,
            prior_raw_threshold=prior_raw,
            per_source_thresholds=per_thr,
            per_source_medians=per_med,
            per_source_scales=per_scl,
            per_source_std_thresholds=per_h,
            resolution_floor=res_floor_all,
            applicable=g3_app,
            reason=g3_reason,
            prior_version=f"{INTERFACE_VERSION_V4}|{spec.policy_id}|g3_src={usable_n}/{len(summaries)}",
            diagnostics={"invalid_source_reasons": dict(invalid_reasons)},
        )

        r1_usable = [k for k, p in r1_profiles.items() if p.applicable]
        r1_app = len(r1_usable) > 0
        if spec.family in ("R1_T2", "R1_R2"):
            overall_app = bool(r1_app or g3_app)
            reason = "ok" if r1_app else (f"r1_fallback_g3:{g3_reason}" if g3_app else "insufficient_info")
        else:
            overall_app = bool(g3_app)
            reason = g3_reason

        prior_ver = (
            f"{INTERFACE_VERSION_V4}|{spec.policy_id}|g3={usable_n}/{len(summaries)}|r1={len(r1_usable)}/{len(summaries)}"
        )
        return SourcePriorV4(
            policy_id=spec.policy_id,
            family=spec.family,
            g3_prior=g3_prior,
            r1_profiles=r1_profiles,
            prior_version=prior_ver,
            prior_accept_time=max_start_sec,
            applicable=overall_app,
            reason=reason,
            diagnostics={
                "r1_fit_records": r1_fit_records,
                "r1_applicable_sources": r1_usable,
                "g3_valid_sources": valid_std_keys,
            },
        )

    def _format_ref_version(
        self,
        spec: ReferenceSpecV4,
        active_mode: str,
        update_len: int,
        cal_n: int,
        step_count: int,
        *,
        r2_b1_n: int = 0,
        r2_b2_n: int = 0,
    ) -> str:
        base = (
            f"{INTERFACE_VERSION_V4}|{spec.policy_id}|{active_mode}"
            f"|n_upd={int(update_len)}|n_cal={int(cal_n)}|step={int(step_count)}"
        )
        if spec.family in ("G3_R2", "R1_R2", "G3_DELAYED_T2"):
            base += f"|b1={int(r2_b1_n)}|b2={int(r2_b2_n)}"
        return base

    def init_target_state(
        self,
        state_key: str,
        config_id: str,
        spec: ReferenceSpecV4,
        *,
        prior: SourcePriorV4 | None = None,
        target_history: TargetHistorySeedV3 | None = None,
        scenario: str = "Z",
        init_accept_time: float = float("nan"),
    ) -> ReferenceStateV4:
        """Initialize isolated per-machine v4 reference state for H, Z, or Z2."""
        sc = str(scenario).strip().upper()
        if sc not in ("H", "Z", "Z2"):
            raise ValueError(f"Unsupported scenario {scenario!r}; expected 'H', 'Z', or 'Z2'")

        use_hist = target_history if (sc == "H" and target_history is not None) else None
        if sc in ("Z", "Z2") and target_history is not None:
            LOGGER.warning("Ignoring target_history in zero-history scenario %s for %s", sc, spec.policy_id)

        w_win = int(spec.rolling_window_w)
        prior_floor = (
            float(prior.g3_prior.resolution_floor)
            if (prior is not None and math.isfinite(float(prior.g3_prior.resolution_floor)))
            else float(spec.params.get("resolution_min_floor", 0.05))
        )

        fit_tuple: tuple[float, ...] = ()
        cal_tuple: tuple[float, ...] = ()
        comp_days: tuple[int, ...] = ()
        upd_queue: tuple[float, ...] = ()
        r2_b1: tuple[float, ...] = ()
        r2_b2: tuple[float, ...] = ()
        r2_t0_1 = float("nan")
        r2_t0_2 = float("nan")
        r2_floor = float("nan")
        r2_ready = False
        local_h0 = float("nan")
        local_ready = False
        active_mode = "waiting"
        segment_tag = "waiting"
        ready = False
        last_seen_day: int | None = None
        tgt_res_floor = prior_floor

        if use_hist is not None:
            fit_fin = _finite_1d(use_hist.fit_scores)
            cal_fin = _finite_1d(use_hist.cal_scores)
            fit_tuple = tuple(float(x) for x in fit_fin.tolist())
            cal_tuple = tuple(float(x) for x in cal_fin.tolist())
            fit_days_arr = np.asarray(use_hist.fit_days, dtype=np.int64).ravel()
            cal_days_arr = np.asarray(use_hist.cal_days, dtype=np.int64).ravel()
            comp_days = tuple(sorted({int(d) for d in fit_days_arr.tolist()}))
            if cal_days_arr.size > 0:
                last_seen_day = int(np.max(cal_days_arr))
            elif fit_days_arr.size > 0:
                last_seen_day = int(np.max(fit_days_arr))
            if math.isfinite(float(use_hist.fit_resolution_floor)) and float(use_hist.fit_resolution_floor) > 0.0:
                tgt_res_floor = float(use_hist.fit_resolution_floor)

        fam = spec.family
        if fam == "G0":
            if _is_prior_usable_for_g0(prior):
                active_mode = "source_only"
                segment_tag = "shared"
                ready = True
            else:
                active_mode = "not_applicable" if prior is None else "waiting"
                segment_tag = "unknown"
                ready = False
            fit_tuple = ()
            cal_tuple = ()
            comp_days = ()
            last_seen_day = None

        elif fam in ("G1_T0", "G1_T2", "WAIT_T2"):
            if use_hist is not None:
                thr, _, _, suff = calibrate_order_stat_threshold(
                    np.asarray(cal_tuple, dtype=np.float64), float(spec.alpha), int(spec.min_cal_rank_n)
                )
                if suff and math.isfinite(thr):
                    local_h0 = float(thr)
                    local_ready = True
                    ready = True
                    segment_tag = "stable"
                    active_mode = "local_t0" if fam == "G1_T0" else "local_t2"
                    if fam != "G1_T0":
                        upd_queue = _seed_h_rolling_queue(
                            np.asarray(fit_tuple, dtype=np.float64),
                            np.asarray(cal_tuple, dtype=np.float64),
                            config_id,
                            spec,
                        )

        elif fam in ("G3", "R1_T2"):
            if use_hist is not None:
                thr, _, _, suff = calibrate_order_stat_threshold(
                    np.asarray(cal_tuple, dtype=np.float64), float(spec.alpha), int(spec.min_cal_rank_n)
                )
                if suff and math.isfinite(thr):
                    local_h0 = float(thr)
                    local_ready = True
                    ready = True
                    active_mode = "local_t2"
                    segment_tag = "stable"
                    upd_queue = _seed_h_rolling_queue(
                        np.asarray(fit_tuple, dtype=np.float64),
                        np.asarray(cal_tuple, dtype=np.float64),
                        config_id,
                        spec,
                    )
            if not local_ready:
                has_r1 = bool(
                    fam == "R1_T2"
                    and prior is not None
                    and any(p.applicable for p in prior.r1_profiles.values())
                )
                if has_r1:
                    ready = True
                    active_mode = "shared_r1"
                    segment_tag = "shared"
                elif _is_prior_usable_for_g3(prior):
                    ready = True
                    active_mode = "source_only"
                    segment_tag = "shared"
                else:
                    ready = False
                    active_mode = "waiting"
                    segment_tag = "unknown" if prior is not None else "waiting"

        elif fam in ("G3_DELAYED_T2", "G3_R2", "R1_R2"):
            b1_n = int(spec.r2_block1_n)
            b2_n = int(spec.r2_block2_n)
            if use_hist is not None and len(cal_tuple) >= b1_n:
                r2_b1 = cal_tuple[:b1_n]
                t1, _, _, s1 = calibrate_order_stat_threshold(
                    np.asarray(r2_b1, dtype=np.float64), float(spec.alpha), b1_n
                )
                if s1 and math.isfinite(t1):
                    r2_t0_1 = float(t1)
                    local_h0 = float(t1)
                rem_cal = cal_tuple[b1_n:]
                if len(rem_cal) >= b2_n and math.isfinite(r2_t0_1):
                    r2_b2 = rem_cal[:b2_n]
                    t2, _, _, s2 = calibrate_order_stat_threshold(
                        np.asarray(r2_b2, dtype=np.float64), float(spec.alpha), b2_n
                    )
                    _, _, sc_ok = _robust_loc_scale(
                        fit_tuple,
                        tgt_res_floor,
                        min_samples=int(spec.params.get("min_fit_scale_samples", 4)),
                        iqr_divisor=float(spec.params.get("iqr_to_sigma_divisor", 1.349)),
                    )
                    if s2 and math.isfinite(t2) and sc_ok:
                        r2_t0_2 = float(t2)
                        local_ready = True
                        ready = True
                        segment_tag = "stable"
                        if fam == "G3_DELAYED_T2":
                            active_mode = "local_t2"
                        else:
                            r2_ready = True
                            r2_floor = max(r2_t0_1, r2_t0_2)
                            active_mode = "local_r2_shadow" if spec.r2_shadow_only else "local_r2"
                        upd_queue = _seed_h_rolling_queue(
                            np.asarray(fit_tuple, dtype=np.float64),
                            np.asarray(cal_tuple, dtype=np.float64),
                            config_id,
                            spec,
                        )
                elif rem_cal:
                    r2_b2 = rem_cal

            if not local_ready:
                has_r1 = bool(
                    fam == "R1_R2"
                    and prior is not None
                    and any(p.applicable for p in prior.r1_profiles.values())
                )
                if has_r1:
                    ready = True
                    active_mode = "shared_r1"
                    segment_tag = "shared"
                elif _is_prior_usable_for_g3(prior):
                    ready = True
                    active_mode = "source_only"
                    segment_tag = "shared"
                else:
                    ready = False
                    active_mode = "waiting"
                    segment_tag = "unknown" if prior is not None else "waiting"

        acc_t = (
            float(init_accept_time)
            if (ready and math.isfinite(float(init_accept_time)))
            else (0.0 if ready else float("nan"))
        )
        rv = self._format_ref_version(
            spec,
            active_mode,
            len(upd_queue),
            len(cal_tuple),
            0,
            r2_b1_n=len(r2_b1),
            r2_b2_n=len(r2_b2),
        )
        extra: dict[str, Any] = {
            "target_resolution_floor": tgt_res_floor,
            "last_action": "init",
            "r2_block1_days": [],
            "r2_block2_days": [],
            "r2_diagnostics": {},
        }
        if last_seen_day is not None:
            extra["last_seen_day"] = int(last_seen_day)

        state = ReferenceStateV4(
            state_key=str(state_key),
            config_id=str(config_id),
            spec=spec,
            prior=prior,
            scenario=sc,
            active_mode=active_mode,
            segment_tag=segment_tag,
            ready=ready,
            ref_version=rv,
            ref_accept_time=acc_t,
            step_count=0,
            onboarding_start_day=None,
            onboarding_start_sec=float("nan"),
            completed_days=comp_days,
            local_fit_scores=fit_tuple,
            local_cal_scores=cal_tuple,
            update_queue=upd_queue,
            r2_block1_scores=r2_b1,
            r2_block2_scores=r2_b2,
            r2_t0_block1=r2_t0_1,
            r2_t0_block2=r2_t0_2,
            r2_floor_threshold=r2_floor,
            r2_ready=r2_ready,
            local_h0_threshold=local_h0,
            local_ready=local_ready,
            extra=extra,
        )
        if state.ready:
            state.last_verified_snapshot = self._serialize_payload(state, include_snapshot=False)
        return state

    def get_decision(
        self,
        state: ReferenceStateV4,
        *,
        pre_exhaust: Mapping[str, float] | None = None,
    ) -> ReferenceDecisionV4:
        """Freeze cycle-start v4 reference threshold, active source, and segment tag."""
        spec = state.spec
        fam = spec.family
        prior = state.prior
        acc_t = float(state.ref_accept_time) if state.ready and math.isfinite(float(state.ref_accept_time)) else float("nan")
        b1_n = len(state.r2_block1_scores)
        b2_n = len(state.r2_block2_scores)
        cal_n = len(state.local_cal_scores)
        upd_n = len(state.update_queue)

        if fam == "G0":
            if state.ready and _is_prior_usable_for_g0(prior):
                assert prior is not None
                gp = prior.g3_prior
                return ReferenceDecisionV4(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=float(gp.prior_raw_threshold),
                    status="source_active",
                    active_mode="source_only",
                    segment_tag="shared",
                    ref_version=state.ref_version,
                    ref_accept_time=acc_t,
                    reason="g0_source_frozen",
                    target_valid_n=0,
                    local_cal_n=0,
                    local_ready=False,
                    m_active=float(gp.prior_median),
                    s_active=float(gp.prior_scale),
                )
            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status="insufficient_info",
                active_mode="not_applicable" if prior is None else "waiting",
                segment_tag="unknown",
                ref_version=state.ref_version,
                ref_accept_time=float("nan"),
                reason="missing_source_prior" if prior is None else prior.reason,
            )

        if fam == "G1_T0":
            if state.ready and state.local_ready and math.isfinite(float(state.local_h0_threshold)):
                h0 = float(state.local_h0_threshold)
                m_f, s_f, _ = _robust_loc_scale(
                    state.local_fit_scores,
                    float(state.extra.get("target_resolution_floor", 0.05)),
                    min_samples=int(spec.params.get("min_fit_scale_samples", 4)),
                    iqr_divisor=float(spec.params.get("iqr_to_sigma_divisor", 1.349)),
                )
                return ReferenceDecisionV4(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=h0,
                    status="local_t0_active",
                    active_mode="local_t0",
                    segment_tag="stable",
                    ref_version=state.ref_version,
                    ref_accept_time=acc_t,
                    reason="local_t0_active",
                    target_valid_n=cal_n,
                    local_cal_n=cal_n,
                    local_ready=True,
                    m_active=m_f,
                    s_active=s_f,
                )
            in_fit = len(state.completed_days) < int(spec.local_fit_complete_days)
            st_lbl = "waiting_local_fit" if in_fit else "waiting_local_cal"
            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=st_lbl,
                active_mode="waiting",
                segment_tag="waiting",
                ref_version=state.ref_version,
                ref_accept_time=float("nan"),
                reason=st_lbl,
                target_valid_n=cal_n,
                local_cal_n=cal_n,
                local_ready=False,
            )

        # Post-local-ready threshold calculation shared across T2 and R2 families.
        if state.ready and state.local_ready and math.isfinite(float(state.local_h0_threshold)):
            h0 = float(state.local_h0_threshold)
            t2_thr, med_q, q_up, t2_reason = _t2_threshold_from_queue(
                state.update_queue,
                h0,
                int(spec.rolling_window_w),
                float(spec.params.get("upper_quantile", 0.95)),
                str(spec.params.get("quantile_method", "linear")),
            )
            if fam in ("G3_R2", "R1_R2") and state.r2_ready and math.isfinite(float(state.r2_floor_threshold)):
                t_floor = float(state.r2_floor_threshold)
                final_thr = max(t_floor, t2_thr) if math.isfinite(t2_thr) else t_floor
                shadow_tag = "shadow" if spec.r2_shadow_only else "active"
                reason = f"r2_{shadow_tag}|t_floor={t_floor:.6f}|{t2_reason}"
                return ReferenceDecisionV4(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=final_thr,
                    status=f"local_r2_{shadow_tag}",
                    active_mode=state.active_mode,
                    segment_tag="stable",
                    ref_version=state.ref_version,
                    ref_accept_time=acc_t,
                    reason=reason,
                    r2_floor_threshold=t_floor,
                    r2_block1_n=b1_n,
                    r2_block2_n=b2_n,
                    target_valid_n=upd_n,
                    local_cal_n=cal_n,
                    local_ready=True,
                    m_active=med_q,
                    s_active=(q_up - med_q) if (math.isfinite(q_up) and math.isfinite(med_q)) else float("nan"),
                )

            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=True,
                threshold=t2_thr,
                status="local_t2_active",
                active_mode="local_t2",
                segment_tag="stable",
                ref_version=state.ref_version,
                ref_accept_time=acc_t,
                reason=t2_reason,
                r2_floor_threshold=float("nan"),
                r2_block1_n=b1_n,
                r2_block2_n=b2_n,
                target_valid_n=upd_n,
                local_cal_n=cal_n,
                local_ready=True,
                m_active=med_q,
                s_active=(q_up - med_q) if (math.isfinite(q_up) and math.isfinite(med_q)) else float("nan"),
            )

        # Startup path before local_ready (WAIT_T2 vs G3 vs R1).
        if fam in ("G1_T2", "WAIT_T2"):
            in_fit = len(state.completed_days) < int(spec.local_fit_complete_days)
            st_lbl = "waiting_local_fit" if in_fit else "waiting_local_cal"
            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=st_lbl,
                active_mode="waiting",
                segment_tag="waiting",
                ref_version=state.ref_version,
                ref_accept_time=float("nan"),
                reason=st_lbl,
                r2_block1_n=b1_n,
                r2_block2_n=b2_n,
                target_valid_n=upd_n,
                local_cal_n=cal_n,
                local_ready=False,
            )

        if fam in ("R1_T2", "R1_R2"):
            sel_sk, r1_thr, fb_used, r1_reason = _select_r1_source(prior, pre_exhaust, spec)
            if math.isfinite(r1_thr):
                if not fb_used and prior is not None and sel_sk in prior.r1_profiles:
                    prof = prior.r1_profiles[sel_sk]
                    return ReferenceDecisionV4(
                        state_key=state.state_key,
                        policy_id=spec.policy_id,
                        ready=True,
                        threshold=r1_thr,
                        status="r1_matched_active",
                        active_mode="shared_r1",
                        segment_tag="shared",
                        ref_version=state.ref_version,
                        ref_accept_time=acc_t,
                        reason=r1_reason,
                        selected_source_key=sel_sk,
                        r1_fallback_used=False,
                        r2_block1_n=b1_n,
                        r2_block2_n=b2_n,
                        target_valid_n=upd_n,
                        local_cal_n=cal_n,
                        local_ready=False,
                    )
                assert prior is not None
                _, m_p, s_p = _g3_startup_threshold(prior)
                return ReferenceDecisionV4(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=r1_thr,
                    status="r1_fallback_g3_active",
                    active_mode="source_only",
                    segment_tag="shared",
                    ref_version=state.ref_version,
                    ref_accept_time=acc_t,
                    reason=r1_reason,
                    selected_source_key="",
                    r1_fallback_used=True,
                    r2_block1_n=b1_n,
                    r2_block2_n=b2_n,
                    target_valid_n=upd_n,
                    local_cal_n=cal_n,
                    local_ready=False,
                    m_active=m_p,
                    s_active=s_p,
                )
            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status="insufficient_info",
                active_mode="waiting",
                segment_tag="unknown",
                ref_version=state.ref_version,
                ref_accept_time=float("nan"),
                reason=r1_reason,
                r1_fallback_used=True,
                r2_block1_n=b1_n,
                r2_block2_n=b2_n,
                target_valid_n=upd_n,
                local_cal_n=cal_n,
                local_ready=False,
            )

        # G3 / G3_DELAYED_T2 / G3_R2 startup.
        if state.ready and _is_prior_usable_for_g3(prior):
            assert prior is not None
            thr_p, m_p, s_p = _g3_startup_threshold(prior)
            return ReferenceDecisionV4(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=True,
                threshold=thr_p,
                status="source_active",
                active_mode="source_only",
                segment_tag="shared",
                ref_version=state.ref_version,
                ref_accept_time=acc_t,
                reason="g3_source_startup_waiting_local",
                r2_block1_n=b1_n,
                r2_block2_n=b2_n,
                target_valid_n=upd_n,
                local_cal_n=cal_n,
                local_ready=False,
                m_active=m_p,
                s_active=s_p,
            )

        return ReferenceDecisionV4(
            state_key=state.state_key,
            policy_id=spec.policy_id,
            ready=False,
            threshold=float("nan"),
            status="insufficient_info",
            active_mode="waiting",
            segment_tag="unknown",
            ref_version=state.ref_version,
            ref_accept_time=float("nan"),
            reason="insufficient_info_no_g3_prior" if prior is None else prior.reason,
            r2_block1_n=b1_n,
            r2_block2_n=b2_n,
            target_valid_n=upd_n,
            local_cal_n=cal_n,
            local_ready=False,
        )

    def update_after_cycle(
        self,
        state: ReferenceStateV4,
        *,
        cycle_idx: int,
        day: int,
        start_sec: float,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        quality_valid: bool = True,
        suspected_switch: bool = False,
        quarantine_updates: bool = False,
    ) -> tuple[ReferenceStateV4, ReferenceUpdateRecordV4]:
        """Update reference state strictly after cycle finishes (effective next cycle)."""
        spec = state.spec
        fam = spec.family
        step_next = int(state.step_count) + 1
        onboard_day = int(day) if state.onboarding_start_day is None else int(state.onboarding_start_day)
        onboard_sec = (
            float(start_sec)
            if not math.isfinite(float(state.onboarding_start_sec))
            else float(state.onboarding_start_sec)
        )

        # Causal completed-day tracking: prior day completes strictly when a later day arrives.
        comp_days = list(state.completed_days)
        last_seen_day = state.extra.get("last_seen_day")
        if last_seen_day is not None and int(day) > int(last_seen_day):
            if int(last_seen_day) not in comp_days:
                comp_days.append(int(last_seen_day))

        score_f = float(cycle_score)
        qual_ok = bool(quality_valid) and math.isfinite(score_f)
        q_unsc = bool(spec.params.get("quarantine_unscorable", True))
        q_al = bool(spec.params.get("quarantine_alarms", True))
        q_sw = bool(spec.params.get("quarantine_suspected_switch", True))

        unscorable_event = (not qual_ok) or (bool(state.ready) and (not bool(scorable)) and q_unsc)
        alarm_event = bool(alarm) and q_al
        switch_event = bool(suspected_switch) and q_sw
        quarantine_ev = bool(quarantine_updates)

        fit_scores = list(state.local_fit_scores)
        cal_scores = list(state.local_cal_scores)
        upd_queue = list(state.update_queue)
        r2_b1 = list(state.r2_block1_scores)
        r2_b2 = list(state.r2_block2_scores)
        r2_t0_1 = float(state.r2_t0_block1)
        r2_t0_2 = float(state.r2_t0_block2)
        r2_floor = float(state.r2_floor_threshold)
        r2_ready = bool(state.r2_ready)
        local_h0 = float(state.local_h0_threshold)
        local_ready = bool(state.local_ready)
        ready_after = bool(state.ready)
        active_mode_after = str(state.active_mode)
        seg_before = str(state.segment_tag)
        seg_after = seg_before

        w_win = int(spec.rolling_window_w)
        snap_on_clean = bool(spec.params.get("snapshot_on_clean_admit", True))
        tgt_floor = float(state.extra.get("target_resolution_floor", spec.params.get("resolution_min_floor", 0.05)))
        min_fit_samples = int(spec.params.get("min_fit_scale_samples", 4))
        iqr_div = float(spec.params.get("iqr_to_sigma_divisor", 1.349))

        b1_days = list(state.extra.get("r2_block1_days", []))
        b2_days = list(state.extra.get("r2_block2_days", []))
        r2_diag = dict(state.extra.get("r2_diagnostics", {}))

        # Capture pre-cycle threshold (when R1 was active without pre_exhaust, summarize from prior).
        dec_before = self.get_decision(state)
        thr_before = float(dec_before.threshold)

        admitted = False
        action = "no_update"
        reason = "ok"
        r2_switched = False

        if fam == "G0":
            action = "frozen_source_no_update"
            reason = "g0_source_frozen"

        elif fam in ("G1_T0", "G1_T2", "WAIT_T2"):
            if not local_ready:
                if not qual_ok:
                    action = "quarantined_unscorable"
                    reason = "invalid_or_missing_cycle_score"
                elif switch_event or quarantine_ev:
                    action = "quarantined_switch"
                    reason = "switch_or_quarantine_blocked"
                elif len(comp_days) < int(spec.local_fit_complete_days):
                    fit_scores.append(score_f)
                    action = "admitted_local_fit"
                    reason = f"collecting_local_fit_days_{len(comp_days)}_of_{spec.local_fit_complete_days}"
                else:
                    cal_scores.append(score_f)
                    thr, n_c, _, suff = calibrate_order_stat_threshold(
                        np.asarray(cal_scores, dtype=np.float64), float(spec.alpha), int(spec.min_cal_rank_n)
                    )
                    if suff and math.isfinite(thr):
                        local_h0 = float(thr)
                        local_ready = True
                        ready_after = True
                        seg_after = "stable"
                        if fam == "G1_T0":
                            active_mode_after = "local_t0"
                            action = "switched_to_local_t0"
                        else:
                            active_mode_after = "local_t2"
                            action = "switched_to_local_t2"
                            if w_win > 0:
                                upd_queue = list(cal_scores[-w_win:])
                        reason = f"{active_mode_after}_calibrated_n={n_c}"
                    else:
                        action = "admitted_local_cal"
                        reason = f"collecting_local_cal_n={n_c}_of_{spec.min_cal_rank_n}"
            else:
                if fam == "G1_T0":
                    action = "frozen_local_t0"
                    reason = "g1_t0_frozen"
                elif unscorable_event:
                    action = "quarantined_unscorable"
                    reason = "quarantined_unscorable"
                elif alarm_event:
                    action = "quarantined_alarm"
                    reason = "quarantined_alarm"
                elif switch_event or quarantine_ev:
                    action = "quarantined_switch"
                    reason = "quarantined_switch_or_guard"
                else:
                    upd_queue.append(score_f)
                    if w_win > 0 and len(upd_queue) > w_win:
                        upd_queue = upd_queue[-w_win:]
                    admitted = True
                    action = "admitted_update"
                    reason = f"admitted_t2_queue_n={len(upd_queue)}"

        elif fam in ("G3", "R1_T2"):
            if unscorable_event:
                upd_reason = "quarantined_unscorable"
            elif alarm_event:
                upd_reason = "quarantined_alarm"
            elif switch_event or quarantine_ev:
                upd_reason = "quarantined_switch"
            elif not state.ready:
                upd_reason = "waiting_no_prior"
            else:
                upd_queue.append(score_f)
                if w_win > 0 and len(upd_queue) > w_win:
                    upd_queue = upd_queue[-w_win:]
                admitted = True
                upd_reason = f"admitted_update_n={len(upd_queue)}"

            if not local_ready:
                if not qual_ok:
                    action = "quarantined_unscorable"
                    reason = "invalid_or_missing_cycle_score"
                elif switch_event or quarantine_ev:
                    action = "quarantined_switch"
                    reason = f"{upd_reason}|local_fit_cal_quarantined_switch"
                elif len(comp_days) < int(spec.local_fit_complete_days):
                    fit_scores.append(score_f)
                    action = "admitted_update" if admitted else upd_reason
                    reason = f"{upd_reason}|local_fit_days={len(comp_days)}_of_{spec.local_fit_complete_days}"
                else:
                    cal_scores.append(score_f)
                    thr, n_c, _, suff = calibrate_order_stat_threshold(
                        np.asarray(cal_scores, dtype=np.float64), float(spec.alpha), int(spec.min_cal_rank_n)
                    )
                    if suff and math.isfinite(thr):
                        local_h0 = float(thr)
                        local_ready = True
                        ready_after = True
                        active_mode_after = "local_t2"
                        seg_after = "stable"
                        action = "switched_to_local_t2"
                        reason = f"switched_between_cycles_to_local_t2_n={n_c}"
                    else:
                        action = "admitted_update" if admitted else upd_reason
                        reason = f"{upd_reason}|local_cal_n={n_c}_of_{spec.min_cal_rank_n}"
            else:
                action = "admitted_update" if admitted else upd_reason
                reason = upd_reason

        elif fam in ("G3_DELAYED_T2", "G3_R2", "R1_R2"):
            # Active quarantined rolling queue (identical across G3_DELAYED_T2 and G3_R2).
            if unscorable_event:
                upd_reason = "quarantined_unscorable"
            elif alarm_event:
                upd_reason = "quarantined_alarm"
            elif switch_event or quarantine_ev:
                upd_reason = "quarantined_switch"
            elif not state.ready:
                upd_reason = "waiting_no_prior"
            else:
                upd_queue.append(score_f)
                if w_win > 0 and len(upd_queue) > w_win:
                    upd_queue = upd_queue[-w_win:]
                admitted = True
                upd_reason = f"admitted_update_n={len(upd_queue)}"

            if not local_ready:
                b1_req = int(spec.r2_block1_n)
                b2_req = int(spec.r2_block2_n)
                if not qual_ok:
                    action = "quarantined_unscorable"
                    reason = "invalid_or_missing_cycle_score"
                elif switch_event or quarantine_ev:
                    # Strictly forbid merging short blocks across regime switch / isolation.
                    if switch_event and (len(r2_b1) < b1_req or len(r2_b2) < b2_req):
                        r2_b1 = []
                        r2_b2 = []
                        b1_days = []
                        b2_days = []
                        r2_t0_1 = float("nan")
                        r2_t0_2 = float("nan")
                    action = "quarantined_switch_no_short_merge"
                    reason = f"{upd_reason}|r2_isolated_short_blocks_not_merged"
                elif len(comp_days) < int(spec.local_fit_complete_days):
                    fit_scores.append(score_f)
                    action = "admitted_update" if admitted else upd_reason
                    reason = f"{upd_reason}|r2_local_fit_days={len(comp_days)}_of_{spec.local_fit_complete_days}"
                else:
                    cal_scores.append(score_f)
                    if len(r2_b1) < b1_req:
                        r2_b1.append(score_f)
                        b1_days.append(int(day))
                        if len(r2_b1) == b1_req:
                            t1, _, _, s1 = calibrate_order_stat_threshold(
                                np.asarray(r2_b1, dtype=np.float64), float(spec.alpha), b1_req
                            )
                            if s1 and math.isfinite(t1):
                                r2_t0_1 = float(t1)
                                local_h0 = float(t1)
                                r2_diag["block1"] = _compute_r2_block_diagnostics(r2_b1, b1_days)
                        action = "collecting_r2_block1"
                        reason = f"{upd_reason}|r2_b1={len(r2_b1)}/{b1_req}"
                    elif len(r2_b2) < b2_req:
                        r2_b2.append(score_f)
                        b2_days.append(int(day))
                        if len(r2_b2) == b2_req:
                            t2, _, _, s2 = calibrate_order_stat_threshold(
                                np.asarray(r2_b2, dtype=np.float64), float(spec.alpha), b2_req
                            )
                            _, _, sc_ok = _robust_loc_scale(
                                fit_scores,
                                tgt_floor,
                                min_samples=min_fit_samples,
                                iqr_divisor=iqr_div,
                            )
                            if s2 and math.isfinite(t2) and math.isfinite(r2_t0_1) and sc_ok:
                                r2_t0_2 = float(t2)
                                r2_diag["block2"] = _compute_r2_block_diagnostics(r2_b2, b2_days)
                                local_h0 = r2_t0_1
                                local_ready = True
                                ready_after = True
                                seg_after = "stable"
                                r2_switched = True
                                if fam == "G3_DELAYED_T2":
                                    active_mode_after = "local_t2"
                                    action = "switched_to_delayed_local_t2"
                                    reason = f"switched_between_cycles_delayed_unprotected_t2|t0_1={r2_t0_1:.4f}|t0_2={r2_t0_2:.4f}"
                                else:
                                    r2_ready = True
                                    r2_floor = max(r2_t0_1, r2_t0_2)
                                    active_mode_after = "local_r2_shadow" if spec.r2_shadow_only else "local_r2"
                                    action = "switched_to_local_r2_shadow"
                                    reason = f"switched_between_cycles_r2|t_floor={r2_floor:.4f}"
                            else:
                                action = "r2_scale_or_threshold_invalid"
                                reason = f"{upd_reason}|r2_invalid_scale_or_threshold_retained_startup"
                        else:
                            action = "collecting_r2_block2"
                            reason = f"{upd_reason}|r2_b2={len(r2_b2)}/{b2_req}"
                    else:
                        action = "admitted_update" if admitted else upd_reason
                        reason = upd_reason
            else:
                action = "admitted_update" if admitted else upd_reason
                reason = upd_reason

        switched = (active_mode_after != str(state.active_mode)) or r2_switched
        acc_after = state.ref_accept_time
        if not ready_after:
            acc_after = float("nan")
        elif switched or (admitted and local_ready) or (not math.isfinite(float(acc_after))):
            acc_after = float(start_sec)

        rv_after = self._format_ref_version(
            spec,
            active_mode_after,
            len(upd_queue),
            len(cal_scores),
            step_next,
            r2_b1_n=len(r2_b1),
            r2_b2_n=len(r2_b2),
        )
        extra_next = dict(state.extra)
        extra_next["last_seen_day"] = int(day)
        extra_next["last_action"] = action
        extra_next["r2_block1_days"] = b1_days
        extra_next["r2_block2_days"] = b2_days
        extra_next["r2_diagnostics"] = r2_diag

        next_state = ReferenceStateV4(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode=active_mode_after,
            segment_tag=seg_after,
            ready=ready_after,
            ref_version=rv_after,
            ref_accept_time=acc_after,
            step_count=step_next,
            onboarding_start_day=onboard_day,
            onboarding_start_sec=onboard_sec,
            completed_days=tuple(comp_days),
            local_fit_scores=tuple(fit_scores),
            local_cal_scores=tuple(cal_scores),
            update_queue=tuple(upd_queue),
            r2_block1_scores=tuple(r2_b1),
            r2_block2_scores=tuple(r2_b2),
            r2_t0_block1=r2_t0_1,
            r2_t0_block2=r2_t0_2,
            r2_floor_threshold=r2_floor,
            r2_ready=r2_ready,
            local_h0_threshold=local_h0,
            local_ready=local_ready,
            quarantined_count=int(state.quarantined_count)
            + int(unscorable_event or alarm_event or switch_event or quarantine_ev),
            admitted_count=int(state.admitted_count) + int(admitted),
            last_verified_snapshot=state.last_verified_snapshot,
            extra=extra_next,
        )
        if ready_after and (switched or (snap_on_clean and admitted)):
            next_state.last_verified_snapshot = self._serialize_payload(next_state, include_snapshot=False)

        dec_after = self.get_decision(next_state)
        rec = ReferenceUpdateRecordV4(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=spec.policy_id,
            action=action,
            admitted=bool(admitted),
            switched_between_cycles=bool(switched),
            segment_before=seg_before,
            segment_after=dec_after.segment_tag,
            threshold_before=thr_before,
            threshold_after=float(dec_after.threshold),
            ref_version_after=rv_after,
            ref_accept_time_after=acc_after,
            reason=reason,
        )
        return next_state, rec

    def _serialize_payload(self, state: ReferenceStateV4, *, include_snapshot: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state_key": state.state_key,
            "config_id": state.config_id,
            "spec": _serialize_spec(state.spec),
            "prior": _serialize_prior_v4(state.prior),
            "scenario": state.scenario,
            "active_mode": state.active_mode,
            "segment_tag": state.segment_tag,
            "ready": bool(state.ready),
            "ref_version": state.ref_version,
            "ref_accept_time": _json_float(state.ref_accept_time),
            "step_count": int(state.step_count),
            "onboarding_start_day": state.onboarding_start_day,
            "onboarding_start_sec": _json_float(state.onboarding_start_sec),
            "completed_days": list(state.completed_days),
            "local_fit_scores": [_json_float(x) for x in state.local_fit_scores],
            "local_cal_scores": [_json_float(x) for x in state.local_cal_scores],
            "update_queue": [_json_float(x) for x in state.update_queue],
            "r2_block1_scores": [_json_float(x) for x in state.r2_block1_scores],
            "r2_block2_scores": [_json_float(x) for x in state.r2_block2_scores],
            "r2_t0_block1": _json_float(state.r2_t0_block1),
            "r2_t0_block2": _json_float(state.r2_t0_block2),
            "r2_floor_threshold": _json_float(state.r2_floor_threshold),
            "r2_ready": bool(state.r2_ready),
            "local_h0_threshold": _json_float(state.local_h0_threshold),
            "local_ready": bool(state.local_ready),
            "quarantined_count": int(state.quarantined_count),
            "admitted_count": int(state.admitted_count),
            "extra": _to_json_safe(state.extra),
        }
        if include_snapshot and state.last_verified_snapshot is not None:
            payload["last_verified_snapshot"] = _to_json_safe(state.last_verified_snapshot)
        else:
            payload["last_verified_snapshot"] = None
        return payload

    def serialize_state(self, state: ReferenceStateV4) -> dict[str, Any]:
        """Serialize ReferenceStateV4 into a strictly JSON-safe dictionary."""
        return self._serialize_payload(state, include_snapshot=True)

    def deserialize_state(self, payload: Mapping[str, Any]) -> ReferenceStateV4:
        """Restore ReferenceStateV4 from a serialized dictionary."""
        spec = _deserialize_spec(payload["spec"])
        prior = _deserialize_prior_v4(payload.get("prior"))
        raw_snap = payload.get("last_verified_snapshot")
        snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else None
        return ReferenceStateV4(
            state_key=str(payload["state_key"]),
            config_id=str(payload["config_id"]),
            spec=spec,
            prior=prior,
            scenario=str(payload["scenario"]),
            active_mode=str(payload["active_mode"]),
            segment_tag=str(payload["segment_tag"]),
            ready=bool(payload["ready"]),
            ref_version=str(payload["ref_version"]),
            ref_accept_time=_from_json_float(payload.get("ref_accept_time")),
            step_count=int(payload["step_count"]),
            onboarding_start_day=payload.get("onboarding_start_day"),
            onboarding_start_sec=_from_json_float(payload.get("onboarding_start_sec")),
            completed_days=tuple(int(d) for d in payload.get("completed_days", ())),
            local_fit_scores=tuple(_from_json_float(x) for x in payload.get("local_fit_scores", ())),
            local_cal_scores=tuple(_from_json_float(x) for x in payload.get("local_cal_scores", ())),
            update_queue=tuple(_from_json_float(x) for x in payload.get("update_queue", ())),
            r2_block1_scores=tuple(_from_json_float(x) for x in payload.get("r2_block1_scores", ())),
            r2_block2_scores=tuple(_from_json_float(x) for x in payload.get("r2_block2_scores", ())),
            r2_t0_block1=_from_json_float(payload.get("r2_t0_block1")),
            r2_t0_block2=_from_json_float(payload.get("r2_t0_block2")),
            r2_floor_threshold=_from_json_float(payload.get("r2_floor_threshold")),
            r2_ready=bool(payload.get("r2_ready", False)),
            local_h0_threshold=_from_json_float(payload.get("local_h0_threshold")),
            local_ready=bool(payload.get("local_ready", False)),
            quarantined_count=int(payload.get("quarantined_count", 0)),
            admitted_count=int(payload.get("admitted_count", 0)),
            last_verified_snapshot=snap,
            extra=dict(payload.get("extra", {})),
        )

    def clone_state(self, state: ReferenceStateV4) -> ReferenceStateV4:
        """Create an isolated deep copy of ReferenceStateV4 supporting state sharing/branching."""
        cloned = self.deserialize_state(self.serialize_state(state))
        if cloned.prior is None and state.prior is not None:
            cloned.prior = state.prior
        return cloned

    def rollback_to_last_verified(
        self,
        state: ReferenceStateV4,
        *,
        reason: str = "rollback",
    ) -> ReferenceStateV4:
        """Restore the last verified snapshot or revert explicitly to unready waiting state."""
        if state.last_verified_snapshot is not None:
            restored = self.deserialize_state(state.last_verified_snapshot)
            if restored.prior is None and state.prior is not None:
                restored.prior = state.prior
            restored.last_verified_snapshot = _to_json_safe(state.last_verified_snapshot)
            restored.extra = dict(restored.extra)
            restored.extra["rollback_reason"] = str(reason)
            restored.extra["rollback_count"] = int(restored.extra.get("rollback_count", 0)) + 1
            if not restored.ref_version.endswith("|rollback"):
                restored.ref_version = f"{restored.ref_version}|rollback"
            return restored

        return ReferenceStateV4(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode="waiting",
            segment_tag="waiting",
            ready=False,
            ref_version=f"{INTERFACE_VERSION_V4}|{state.spec.policy_id}|waiting_after_rollback",
            ref_accept_time=float("nan"),
            step_count=int(state.step_count),
            onboarding_start_day=state.onboarding_start_day,
            onboarding_start_sec=state.onboarding_start_sec,
            extra={"rollback_reason": str(reason), "rollback_count": 1},
        )


def make_reference_policy_v4(cfg: Mapping[str, Any] | Path | str | None = None) -> ReferencePolicyV4:
    """Factory entrypoint returning the frozen ReferencePolicyV4 implementation."""
    return V4ReferencePolicy(cfg=cfg)


# ---------------------------------------------------------------------------
# Memoized Scorer & Paired Attribution Table Builder (Label-Free)
# ---------------------------------------------------------------------------


class _MemoizedScorerV4:
    """Label-free cache avoiding redundant score evaluation across 6-arm and CF runs."""

    def __init__(self, wrapped: CausalScorerV3) -> None:
        self._wrapped = wrapped
        self.route: str = str(wrapped.route)
        self._cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._wrapped.list_configs()

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        return self._wrapped.fit(train_input, config, seed=seed)

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        key = (
            id(eval_input.curves),
            id(eval_input.observations),
            eval_input.state_key,
            fit_result.config.config_id,
            id(fit_result),
            eval_input.rel_t0_cutoff,
            eval_input.cutoff_abs_time_s,
        )
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        df = self._wrapped.score(eval_input, fit_result)
        self._cache[key] = df
        return df


def _max_missing_gap_s(times: np.ndarray, valid_mask: np.ndarray) -> float:
    """Compute longest consecutive missing or sparse duration in seconds."""
    if times.size == 0:
        return float("nan")
    order = np.argsort(times, kind="mergesort")
    t = times[order]
    v = valid_mask[order]
    max_gap = 0.0
    run_start: float | None = None
    prev_t: float | None = None
    for ti, vi in zip(t.tolist(), v.tolist(), strict=True):
        if not vi:
            if run_start is None:
                run_start = float(ti)
            prev_t = float(ti)
        else:
            if run_start is not None and prev_t is not None:
                max_gap = max(max_gap, prev_t - run_start + 1.0)
                run_start = None
            prev_t = None
    if run_start is not None and prev_t is not None:
        max_gap = max(max_gap, prev_t - run_start + 1.0)
    if np.sum(v) >= 2:
        v_diffs = np.diff(t[v])
        if v_diffs.size > 0:
            max_gap = max(max_gap, max(0.0, float(np.max(v_diffs)) - 1.0))
    return float(max_gap)


def build_paired_attribution_table_v4(
    eval_input: TransferInputV3,
    scores_df: pd.DataFrame,
    replay_result: ReferenceReplayResultV4,
    *,
    feedback_arrived_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build label-free per-cycle paired attribution table aligned with PAIRED_ATTRIBUTION_COLUMNS_V4."""
    validate_v4_unified_input(eval_input)
    dec = replay_result.decisions
    validate_v4_cycle_decisions(dec, eval_input)

    n = eval_input.n_cycles
    if n == 0:
        return pd.DataFrame(columns=list(PAIRED_ATTRIBUTION_COLUMNS_V4))

    if feedback_arrived_mask is not None:
        fb_mask = np.asarray(feedback_arrived_mask, dtype=bool)
        if fb_mask.shape != (n,):
            raise ValueError(f"feedback_arrived_mask shape {fb_mask.shape} != ({n},)")
    else:
        fb_mask = None

    cyc = eval_input.cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cyc["start_sec"].to_numpy(dtype=np.int64)
    days = cyc["day"].to_numpy(dtype=np.int64)
    dates = cyc["date"].astype(str).to_numpy(dtype=object)
    anch_valid = cyc["anchor_valid"].to_numpy(dtype=bool)

    obs_by_cid: dict[int, pd.DataFrame] = {}
    if eval_input.observations is not None and not eval_input.observations.empty:
        obs_by_cid = {
            int(cid): grp
            for cid, grp in eval_input.observations.groupby("cycle_idx", sort=False)
        }

    reason_by_cid: dict[int, str] = {}
    if not scores_df.empty and "cycle_idx" in scores_df.columns:
        r_col = "reject_or_fallback_reason" if "reject_or_fallback_reason" in scores_df.columns else "reason"
        if r_col in scores_df.columns:
            for cid_v, grp in scores_df.groupby("cycle_idx", sort=False):
                vals = [str(x).strip() for x in grp[r_col].dropna().tolist() if str(x).strip()]
                if vals:
                    reason_by_cid[int(cid_v)] = vals[0]

    curves = eval_input.curves
    p4a_offsets = curves.p4a_offsets_s.astype(np.float64)
    rows: list[dict[str, Any]] = []

    for i in range(n):
        cid_i = int(cids[i])
        day_i = int(days[i])
        grp = obs_by_cid.get(cid_i)
        if grp is not None and not grp.empty:
            t_arr_o = grp["obs_time_s"].to_numpy(dtype=np.float64)
            tv = grp["temp_valid"].to_numpy(dtype=bool)
            tf = grp["temp_fresh"].to_numpy(dtype=bool)
            pv = grp["pressure_valid"].to_numpy(dtype=bool)
            pf = grp["pressure_fresh"].to_numpy(dtype=bool)
            vv = grp["valve_valid"].to_numpy(dtype=bool)
            vf = grp["valve_fresh"].to_numpy(dtype=bool)

            t_fresh_rate = float(np.mean(tf))
            p_fresh_rate = float(np.mean(pf))
            v_fresh_rate = float(np.mean(vf)) if np.any(vv) else (0.0 if eval_input.metadata.valve_present else float("nan"))
            max_t_gap = _max_missing_gap_s(t_arr_o, tv)
            max_p_gap = _max_missing_gap_s(t_arr_o, pv)
            n_tv = int(np.sum(tv))
            held_ratio = float(np.sum(tv & (~tf)) / float(n_tv)) if n_tv > 0 else float("nan")
        else:
            tv = curves.temp_obs_mask[i]
            tf = curves.temp_fresh_mask[i]
            pv = curves.pressure_obs_mask[i]
            pf = curves.pressure_fresh_mask[i]
            vo = curves.valve_obs_mask[i]
            t_fresh_rate = float(np.mean(tf)) if tf.size else float("nan")
            p_fresh_rate = float(np.mean(pf)) if pf.size else float("nan")
            v_fresh_rate = float(np.mean(vo)) if eval_input.metadata.valve_present else float("nan")
            max_t_gap = _max_missing_gap_s(p4a_offsets, tv)
            max_p_gap = _max_missing_gap_s(p4a_offsets, pv)
            n_tv = int(np.sum(tv))
            held_ratio = float(np.sum(tv & (~tf)) / float(n_tv)) if n_tv > 0 else float("nan")

        if fb_mask is not None:
            fb_status = "arrived" if bool(fb_mask[i]) else "pending"
        else:
            fb_status = "pending_untracked"

        rr = str(dec.unscorable_reason[i]).strip()
        if not rr:
            if bool(dec.fallback_used[i]):
                rr = reason_by_cid.get(cid_i, "fallback_used")
            elif not bool(dec.scorable[i]):
                rr = reason_by_cid.get(cid_i, "unscorable")

        rows.append(
            {
                "anon_machine_key": str(eval_input.state_key),
                "cycle_idx": cid_i,
                "start_sec": int(starts[i]),
                "day": day_i,
                "date": str(dates[i]),
                "pair_group_id": f"{eval_input.state_key}_d{day_i:03d}",
                "segment_tag": str(dec.segment_tags[i]),
                "temp_fresh_rate": round(t_fresh_rate, 6) if math.isfinite(t_fresh_rate) else float("nan"),
                "press_fresh_rate": round(p_fresh_rate, 6) if math.isfinite(p_fresh_rate) else float("nan"),
                "valve_fresh_rate": round(v_fresh_rate, 6) if math.isfinite(v_fresh_rate) else float("nan"),
                "max_temp_gap_s": round(max_t_gap, 4) if math.isfinite(max_t_gap) else float("nan"),
                "max_press_gap_s": round(max_p_gap, 4) if math.isfinite(max_p_gap) else float("nan"),
                "held_value_ratio": round(held_ratio, 6) if math.isfinite(held_ratio) else float("nan"),
                "p4a_anchor_valid": bool(anch_valid[i]),
                "scorable_status": str(dec.scorable_status[i]),
                "raw_score": float(dec.max_score[i]),
                "norm_score": float(dec.norm_score[i]),
                "threshold": float(dec.thresholds[i]),
                "margin": float(dec.margin[i]),
                "alarm": bool(dec.alarm[i]),
                "first_alarm_rel_t0_s": float(dec.first_alarm_rel_t0_s[i]),
                "first_alarm_evidence_time": float(dec.first_alarm_evidence_time_s[i]),
                "ref_version": str(dec.ref_versions[i]),
                "ref_accept_time": float(dec.ref_accept_times[i]),
                "feedback_arrival_status": fb_status,
                "regime_prompt": str(dec.regime_prompts[i]),
                "reject_or_fallback_reason": rr,
            }
        )

    return pd.DataFrame(rows, columns=list(PAIRED_ATTRIBUTION_COLUMNS_V4))


# ---------------------------------------------------------------------------
# Stitching & Fixed 6-Arm Z Reference Comparison
# ---------------------------------------------------------------------------


def _hash_cycle_decisions_v4_local(dec: CycleDecisionV4) -> str:
    h = hashlib.sha256()
    payload = {
        "state_key": dec.state_key,
        "config_id": dec.config_id,
        "config_hash": dec.config_hash,
        "policy_id": dec.policy_id,
        "scenario": dec.scenario,
        "cycle_idx": dec.cycle_idx.tolist(),
        "scorable": dec.scorable.astype(int).tolist(),
        "ready": dec.ready.astype(int).tolist(),
        "alarm": dec.alarm.astype(int).tolist(),
        "thresholds": [None if not math.isfinite(float(x)) else round(float(x), 8) for x in dec.thresholds],
        "segment_tags": dec.segment_tags.astype(str).tolist(),
        "regime_prompts": dec.regime_prompts.astype(str).tolist(),
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _stitch_v4_replay_results(
    prefix_res: ReferenceReplayResultV4,
    suffix_res: ReferenceReplayResultV4 | None,
    *,
    policy_spec: ReferenceSpecV4,
    scorer_config: RouteConfigSpec,
) -> ReferenceReplayResultV4:
    """Stitch prefix [0..s] and suffix [s+1..N-1] v4 replays cleanly with stamped policy metadata."""
    da = prefix_res.decisions
    cfg_hash = compute_config_hash_v4({"scorer": scorer_config, "policy": policy_spec})

    if suffix_res is None:
        dec = CycleDecisionV4(
            state_key=da.state_key,
            route=da.route,
            config_id=da.config_id,
            config_hash=cfg_hash,
            policy_id=policy_spec.policy_id,
            scenario=da.scenario,
            cycle_idx=da.cycle_idx.copy(),
            start_sec=da.start_sec.copy(),
            day=da.day.copy(),
            scorable=da.scorable.copy(),
            scorable_status=da.scorable_status.copy(),
            ready=da.ready.copy(),
            alarm=da.alarm.copy(),
            decision_status=da.decision_status.copy(),
            max_score=da.max_score.copy(),
            norm_score=da.norm_score.copy(),
            thresholds=da.thresholds.copy(),
            margin=da.margin.copy(),
            first_alarm_rel_t0_s=da.first_alarm_rel_t0_s.copy(),
            first_alarm_obs_time_s=da.first_alarm_obs_time_s.copy(),
            first_alarm_arrival_time_s=da.first_alarm_arrival_time_s.copy(),
            first_alarm_evidence_time_s=da.first_alarm_evidence_time_s.copy(),
            first_alarm_stage=da.first_alarm_stage.copy(),
            first_alarm_branch=da.first_alarm_branch.copy(),
            trigger_source=da.trigger_source.copy(),
            fallback_used=da.fallback_used.copy(),
            unscorable_reason=da.unscorable_reason.copy(),
            ref_modes=da.ref_modes.copy(),
            ref_versions=da.ref_versions.copy(),
            ref_accept_times=da.ref_accept_times.copy(),
            segment_tags=da.segment_tags.copy(),
            regime_prompts=da.regime_prompts.copy(),
        )
        tl = prefix_res.threshold_timeline.copy()
        if not tl.empty:
            tl["policy_id"] = policy_spec.policy_id
        ev_sc = prefix_res.eval_scores.copy()
        if not ev_sc.empty:
            ev_sc["config_hash"] = cfg_hash
        return ReferenceReplayResultV4(
            decisions=dec,
            eval_scores=ev_sc,
            threshold_timeline=tl,
            final_state=prefix_res.final_state,
            prediction_sha256=_hash_cycle_decisions_v4_local(dec),
        )

    db = suffix_res.decisions
    dec = CycleDecisionV4(
        state_key=da.state_key,
        route=da.route,
        config_id=da.config_id,
        config_hash=cfg_hash,
        policy_id=policy_spec.policy_id,
        scenario=da.scenario,
        cycle_idx=np.concatenate([da.cycle_idx, db.cycle_idx]),
        start_sec=np.concatenate([da.start_sec, db.start_sec]),
        day=np.concatenate([da.day, db.day]),
        scorable=np.concatenate([da.scorable, db.scorable]),
        scorable_status=np.concatenate([da.scorable_status, db.scorable_status]).astype(object),
        ready=np.concatenate([da.ready, db.ready]),
        alarm=np.concatenate([da.alarm, db.alarm]),
        decision_status=np.concatenate([da.decision_status, db.decision_status]).astype(object),
        max_score=np.concatenate([da.max_score, db.max_score]),
        norm_score=np.concatenate([da.norm_score, db.norm_score]),
        thresholds=np.concatenate([da.thresholds, db.thresholds]),
        margin=np.concatenate([da.margin, db.margin]),
        first_alarm_rel_t0_s=np.concatenate([da.first_alarm_rel_t0_s, db.first_alarm_rel_t0_s]),
        first_alarm_obs_time_s=np.concatenate([da.first_alarm_obs_time_s, db.first_alarm_obs_time_s]),
        first_alarm_arrival_time_s=np.concatenate([da.first_alarm_arrival_time_s, db.first_alarm_arrival_time_s]),
        first_alarm_evidence_time_s=np.concatenate([da.first_alarm_evidence_time_s, db.first_alarm_evidence_time_s]),
        first_alarm_stage=np.concatenate([da.first_alarm_stage, db.first_alarm_stage]).astype(object),
        first_alarm_branch=np.concatenate([da.first_alarm_branch, db.first_alarm_branch]).astype(object),
        trigger_source=np.concatenate([da.trigger_source, db.trigger_source]).astype(object),
        fallback_used=np.concatenate([da.fallback_used, db.fallback_used]),
        unscorable_reason=np.concatenate([da.unscorable_reason, db.unscorable_reason]).astype(object),
        ref_modes=np.concatenate([da.ref_modes, db.ref_modes]).astype(object),
        ref_versions=np.concatenate([da.ref_versions, db.ref_versions]).astype(object),
        ref_accept_times=np.concatenate([da.ref_accept_times, db.ref_accept_times]),
        segment_tags=np.concatenate([da.segment_tags, db.segment_tags]).astype(object),
        regime_prompts=np.concatenate([da.regime_prompts, db.regime_prompts]).astype(object),
    )

    sc_a = prefix_res.eval_scores.copy()
    sc_b = suffix_res.eval_scores.copy()
    ev_sc = pd.concat([sc_a, sc_b], ignore_index=True)
    if not ev_sc.empty:
        ev_sc["config_hash"] = cfg_hash

    tl_a = prefix_res.threshold_timeline.copy()
    tl_b = suffix_res.threshold_timeline.copy()
    if not tl_a.empty:
        tl_a["policy_id"] = policy_spec.policy_id
    if not tl_b.empty:
        tl_b["policy_id"] = policy_spec.policy_id
        tl_b["cycle_seq"] = np.arange(len(tl_a) + 1, len(tl_a) + len(tl_b) + 1, dtype=np.int64)
    tl = pd.concat([tl_a, tl_b], ignore_index=True)

    return ReferenceReplayResultV4(
        decisions=dec,
        eval_scores=ev_sc,
        threshold_timeline=tl,
        final_state=suffix_res.final_state,
        prediction_sha256=_hash_cycle_decisions_v4_local(dec),
    )


def _find_switch_step_in_timeline(tl: pd.DataFrame) -> int | None:
    if tl.empty or "switched_between_cycles" not in tl.columns:
        return None
    hits = np.flatnonzero(tl["switched_between_cycles"].to_numpy(dtype=bool))
    return int(hits[0]) if hits.size > 0 else None


def run_reference_6arm_comparison_v4(
    target_z_input: TransferInputV3,
    source_fit_inputs: Sequence[TransferInputV3],
    source_cal_inputs: Sequence[TransferInputV3],
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    *,
    prior_bundles: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> Reference6ArmResultV4:
    """Execute the fixed 6-arm Z reference comparison with shared switch-point state copy."""
    validate_v4_unified_input(target_z_input)
    for f_in, c_in in zip(source_fit_inputs, source_cal_inputs, strict=True):
        _assert_input_label_free_v4(f_in, "source_fit_input")
        _assert_input_label_free_v4(c_in, "source_cal_input")

    memo_scorer = _MemoizedScorerV4(scorer)
    spec_map = {sp.policy_id: sp for sp in policy.list_specs()}
    for arm_id in REFERENCE_6ARM_IDS_V4:
        if arm_id not in spec_map:
            raise KeyError(f"Policy missing required 6-arm spec {arm_id!r}")

    if prior_bundles and isinstance(prior_bundles.get("fit_result"), RouteFitResult):
        src_fit_res = prior_bundles["fit_result"]
    elif source_fit_inputs:
        src_fit_res = memo_scorer.fit(source_fit_inputs[0], scorer_cfg, seed=seed)
    else:
        raise ValueError("run_reference_6arm_comparison_v4 requires source_fit_inputs or prior_bundles['fit_result']")

    # Fit or reuse SourcePriorV4 across specs sharing identical prior signature.
    prior_cache: dict[tuple[Any, ...], SourcePriorV4] = {}
    arm_priors: dict[str, SourcePriorV4 | None] = {}
    pb_by_arm = prior_bundles.get("priors_by_arm", {}) if isinstance(prior_bundles, Mapping) else {}
    shared_prior = prior_bundles.get("prior") if isinstance(prior_bundles, Mapping) else None

    for arm_id in REFERENCE_6ARM_IDS_V4:
        sp = spec_map[arm_id]
        if arm_id in pb_by_arm and isinstance(pb_by_arm[arm_id], SourcePriorV4):
            arm_priors[arm_id] = pb_by_arm[arm_id]
            continue
        if isinstance(shared_prior, SourcePriorV4):
            arm_priors[arm_id] = shared_prior
            continue
        if sp.family == "WAIT_T2":
            arm_priors[arm_id] = None
            continue
        pk = (float(sp.alpha), int(sp.min_cal_rank_n), tuple(sp.r1_steady_channels), float(sp.r1_support_quantile))
        if pk not in prior_cache:
            prior_cache[pk] = policy.fit_source_prior(
                source_fit_inputs, source_cal_inputs, memo_scorer, scorer_cfg, sp, seed=seed
            )
        arm_priors[arm_id] = prior_cache[pk]

    replays: dict[str, ReferenceReplayResultV4] = {}
    # Run Z_G3_R2_guarded first so we obtain the exact R2 switch boundary for shared-state cloning.
    sp_g3_r2 = spec_map["Z_G3_R2_guarded"]
    res_g3_r2 = run_reference_replay_v4(
        target_z_input,
        memo_scorer,
        scorer_cfg,
        policy,
        sp_g3_r2,
        prior=arm_priors["Z_G3_R2_guarded"],
        target_history=None,
        scenario="Z",
        fit_result=src_fit_res,
        seed=seed,
    )
    replays["Z_G3_R2_guarded"] = res_g3_r2

    sw_pos = _find_switch_step_in_timeline(res_g3_r2.threshold_timeline)
    n_cyc = target_z_input.n_cycles
    cids = target_z_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    shared_sw_cid: int | None = int(cids[sw_pos]) if (sw_pos is not None and 0 <= sw_pos < n_cyc) else None
    shared_sw_seq: int | None = int(sw_pos + 1) if sw_pos is not None else None

    # Build Z_G3_T2_delayed_unprotected directly from cloned state copy at the R2 switch boundary.
    sp_del = spec_map["Z_G3_T2_delayed_unprotected"]
    if sw_pos is not None and n_cyc > 0:
        pref_in = target_z_input.subset(np.arange(0, sw_pos + 1, dtype=np.int64))
        pref_res = run_reference_replay_v4(
            pref_in,
            memo_scorer,
            scorer_cfg,
            policy,
            sp_g3_r2,
            prior=arm_priors["Z_G3_R2_guarded"],
            target_history=None,
            scenario="Z",
            fit_result=src_fit_res,
            seed=seed,
        )
        cloned = policy.clone_state(pref_res.final_state)
        if not cloned.r2_ready or not math.isfinite(float(cloned.r2_t0_block1)):
            raise RuntimeError("Shared R2 switch boundary reached without valid r2_t0_block1")
        cloned_del = ReferenceStateV4(
            state_key=cloned.state_key,
            config_id=cloned.config_id,
            spec=sp_del,
            prior=arm_priors["Z_G3_T2_delayed_unprotected"] or cloned.prior,
            scenario=cloned.scenario,
            active_mode="local_t2",
            segment_tag="stable",
            ready=True,
            ref_version=(
                f"{INTERFACE_VERSION_V4}|{sp_del.policy_id}|local_t2"
                f"|n_upd={len(cloned.update_queue)}|n_cal={len(cloned.local_cal_scores)}"
                f"|step={cloned.step_count}|b1={len(cloned.r2_block1_scores)}|b2={len(cloned.r2_block2_scores)}"
            ),
            ref_accept_time=cloned.ref_accept_time,
            step_count=cloned.step_count,
            onboarding_start_day=cloned.onboarding_start_day,
            onboarding_start_sec=cloned.onboarding_start_sec,
            completed_days=cloned.completed_days,
            local_fit_scores=cloned.local_fit_scores,
            local_cal_scores=cloned.local_cal_scores,
            update_queue=cloned.update_queue,
            r2_block1_scores=cloned.r2_block1_scores,
            r2_block2_scores=cloned.r2_block2_scores,
            r2_t0_block1=cloned.r2_t0_block1,
            r2_t0_block2=cloned.r2_t0_block2,
            r2_floor_threshold=float("nan"),
            r2_ready=False,
            local_h0_threshold=float(cloned.r2_t0_block1),
            local_ready=True,
            quarantined_count=cloned.quarantined_count,
            admitted_count=cloned.admitted_count,
            last_verified_snapshot=None,
            extra=dict(cloned.extra),
        )
        cloned_del.last_verified_snapshot = policy.serialize_state(cloned_del)

        if sw_pos + 1 < n_cyc:
            suf_in = target_z_input.subset(np.arange(sw_pos + 1, n_cyc, dtype=np.int64))
            suf_res = run_reference_replay_v4(
                suf_in,
                memo_scorer,
                scorer_cfg,
                policy,
                sp_del,
                prior=arm_priors["Z_G3_T2_delayed_unprotected"],
                target_history=None,
                scenario="Z",
                fit_result=src_fit_res,
                initial_state=cloned_del,
                seed=seed,
            )
        else:
            suf_res = None
        res_del = _stitch_v4_replay_results(pref_res, suf_res, policy_spec=sp_del, scorer_config=scorer_cfg)
        validate_v4_cycle_decisions(res_del.decisions, target_z_input)
        validate_v4_score_frame(res_del.eval_scores, target_z_input, scorer_cfg)
        replays["Z_G3_T2_delayed_unprotected"] = res_del
    else:
        replays["Z_G3_T2_delayed_unprotected"] = run_reference_replay_v4(
            target_z_input,
            memo_scorer,
            scorer_cfg,
            policy,
            sp_del,
            prior=arm_priors["Z_G3_T2_delayed_unprotected"],
            target_history=None,
            scenario="Z",
            fit_result=src_fit_res,
            seed=seed,
        )

    for arm_id in REFERENCE_6ARM_IDS_V4:
        if arm_id in replays:
            continue
        sp = spec_map[arm_id]
        replays[arm_id] = run_reference_replay_v4(
            target_z_input,
            memo_scorer,
            scorer_cfg,
            policy,
            sp,
            prior=arm_priors[arm_id],
            target_history=None,
            scenario="Z",
            fit_result=src_fit_res,
            seed=seed,
        )

    summary_rows: list[dict[str, Any]] = []
    for arm_id in REFERENCE_6ARM_IDS_V4:
        sp = spec_map[arm_id]
        rep = replays[arm_id]
        d = rep.decisions
        tl = rep.threshold_timeline
        sw_seq = _find_switch_step_in_timeline(tl)
        ready_ix = np.flatnonzero(d.ready)
        sc_ix = np.flatnonzero(d.scorable)
        fin_thr = d.thresholds[np.isfinite(d.thresholds)]
        st_fin: ReferenceStateV4 = rep.final_state
        r1_fb_n = int(tl["reason"].astype(str).str.contains("fallback_g3", regex=False).sum()) if not tl.empty else 0
        summary_rows.append(
            {
                "arm_id": arm_id,
                "state_key": target_z_input.state_key,
                "policy_id": sp.policy_id,
                "family": sp.family,
                "config_id": scorer_cfg.config_id,
                "n_cycles": int(n_cyc),
                "n_ready": int(np.sum(d.ready)),
                "n_scorable": int(np.sum(d.scorable)),
                "scorable_rate": round(float(np.sum(d.scorable)) / float(n_cyc), 6) if n_cyc > 0 else float("nan"),
                "n_alarms": int(np.sum(d.alarm)),
                "n_waiting": int(np.sum(d.scorable_status == "waiting")),
                "n_insufficient_info": int(np.sum(d.scorable_status == "insufficient_info")),
                "first_ready_cycle_seq": int(ready_ix[0] + 1) if ready_ix.size > 0 else -1,
                "first_scorable_cycle_seq": int(sc_ix[0] + 1) if sc_ix.size > 0 else -1,
                "local_switch_cycle_seq": int(sw_seq + 1) if sw_seq is not None else -1,
                "local_switch_cycle_idx": int(cids[sw_seq]) if (sw_seq is not None and sw_seq < n_cyc) else -1,
                "shared_switch_cycle_idx": shared_sw_cid if shared_sw_cid is not None else -1,
                "shared_switch_seq": shared_sw_seq if shared_sw_seq is not None else -1,
                "r1_fallback_cycles": r1_fb_n,
                "r2_t0_block1": float(st_fin.r2_t0_block1),
                "r2_t0_block2": float(st_fin.r2_t0_block2),
                "r2_floor_threshold": float(st_fin.r2_floor_threshold),
                "r2_activated": bool(st_fin.r2_ready),
                "median_threshold": round(float(np.median(fin_thr)), 6) if fin_thr.size > 0 else float("nan"),
                "max_threshold": round(float(np.max(fin_thr)), 6) if fin_thr.size > 0 else float("nan"),
                "prediction_sha256": rep.prediction_sha256,
            }
        )

    ordered_replays = {arm_id: replays[arm_id] for arm_id in REFERENCE_6ARM_IDS_V4}
    return Reference6ArmResultV4(
        state_key=target_z_input.state_key,
        replays_by_arm=ordered_replays,
        shared_switch_cycle_idx=shared_sw_cid,
        shared_switch_seq=shared_sw_seq,
        summary_df=pd.DataFrame(summary_rows),
        diagnostics={
            "arms_6way": list(REFERENCE_6ARM_IDS_V4),
            "r2_block1_n": int(sp_g3_r2.r2_block1_n),
            "r2_block2_n": int(sp_g3_r2.r2_block2_n),
            "shared_state_verified": (
                bool(
                    np.allclose(
                        ordered_replays["Z_G3_R2_guarded"].decisions.thresholds[: shared_sw_seq],
                        ordered_replays["Z_G3_T2_delayed_unprotected"].decisions.thresholds[: shared_sw_seq],
                        equal_nan=True,
                    )
                )
                if shared_sw_seq is not None and shared_sw_seq > 0
                else True
            ),
        },
    )


# ---------------------------------------------------------------------------
# Five Pre-Registered Counterfactual Experiments (CF1 - CF5)
# ---------------------------------------------------------------------------


def _normalize_cf_ids(cf_ids: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in cf_ids:
        key = str(raw).strip()
        norm = _CF_ID_ALIASES.get(key.upper(), key)
        if norm not in COUNTERFACTUAL_IDS_V4:
            raise ValueError(f"Unsupported counterfactual id {raw!r}; expected one of {COUNTERFACTUAL_IDS_V4}")
        if norm not in out:
            out.append(norm)
    return out


def _empty_waiting_replay_v4(
    eval_input: TransferInputV3,
    scorer_cfg: RouteConfigSpec,
    policy_id: str,
    scenario: str,
    reason: str,
    *,
    segment_tag: str = "unknown",
    state: Any = None,
) -> ReferenceReplayResultV4:
    """Create a schema-valid non-ready / unknown replay when calibration rank < 199."""
    n = eval_input.n_cycles
    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)
    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    na_df = build_not_applicable_score_frame_v4(
        eval_input,
        scorer_cfg,
        reason,
        branch_id="not_applicable",
        scorable_status="insufficient_info" if segment_tag == "unknown" else "waiting",
        ref_version=f"{INTERFACE_VERSION_V4}|{policy_id}|{reason}",
        ref_accept_time=float("nan"),
        segment_tag=segment_tag,
        regime_prompt="insufficient_info" if segment_tag == "unknown" else "normal",
    )
    validate_v4_score_frame(na_df, eval_input, scorer_cfg)
    cfg_hash = compute_config_hash_v4({"scorer": scorer_cfg, "policy_id": policy_id, "reason": reason})
    dec = CycleDecisionV4(
        state_key=eval_input.state_key,
        route=scorer_cfg.route,
        config_id=scorer_cfg.config_id,
        config_hash=cfg_hash,
        policy_id=policy_id,
        scenario=scenario,
        cycle_idx=cids.copy(),
        start_sec=starts.copy(),
        day=days.copy(),
        scorable=np.zeros(n, dtype=bool),
        scorable_status=np.full(n, "insufficient_info" if segment_tag == "unknown" else "waiting", dtype=object),
        ready=np.zeros(n, dtype=bool),
        alarm=np.zeros(n, dtype=bool),
        decision_status=np.full(n, "waiting_not_ready", dtype=object),
        max_score=np.full(n, np.nan, dtype=np.float64),
        norm_score=np.full(n, np.nan, dtype=np.float64),
        thresholds=np.full(n, np.nan, dtype=np.float64),
        margin=np.full(n, np.nan, dtype=np.float64),
        first_alarm_rel_t0_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_obs_time_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_arrival_time_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_evidence_time_s=np.full(n, np.nan, dtype=np.float64),
        first_alarm_stage=np.full(n, "none", dtype=object),
        first_alarm_branch=np.full(n, "none", dtype=object),
        trigger_source=np.full(n, "none", dtype=object),
        fallback_used=np.zeros(n, dtype=bool),
        unscorable_reason=np.full(n, str(reason), dtype=object),
        ref_modes=np.full(n, "unknown" if segment_tag == "unknown" else "waiting", dtype=object),
        ref_versions=np.full(n, f"{INTERFACE_VERSION_V4}|{policy_id}|{reason}", dtype=object),
        ref_accept_times=np.full(n, np.nan, dtype=np.float64),
        segment_tags=np.full(n, segment_tag, dtype=object),
        regime_prompts=np.full(n, "insufficient_info" if segment_tag == "unknown" else "normal", dtype=object),
    )
    validate_v4_cycle_decisions(dec, eval_input)
    tl = pd.DataFrame(
        {
            "anon_machine_key": [eval_input.state_key] * n,
            "config_id": [scorer_cfg.config_id] * n,
            "policy_id": [policy_id] * n,
            "scenario": [scenario] * n,
            "cycle_seq": list(range(1, n + 1)),
            "cycle_idx": cids.tolist(),
            "day": days.tolist(),
            "ready": [False] * n,
            "threshold": [float("nan")] * n,
            "segment_tag": [segment_tag] * n,
            "regime_prompt": ["insufficient_info" if segment_tag == "unknown" else "normal"] * n,
            "ref_version": [f"{INTERFACE_VERSION_V4}|{policy_id}|{reason}"] * n,
            "ref_accept_time": [float("nan")] * n,
            "update_action": ["insufficient_info_no_future_peek"] * n,
            "admitted": [False] * n,
            "switched_between_cycles": [False] * n,
            "reason": [str(reason)] * n,
        }
    )
    return ReferenceReplayResultV4(
        decisions=dec,
        eval_scores=na_df,
        threshold_timeline=tl,
        final_state=state,
        prediction_sha256=_hash_cycle_decisions_v4_local(dec),
    )


def _summarize_cf_windows(
    cf_id: str,
    variant_id: str,
    rep: ReferenceReplayResultV4,
    *,
    detail: str = "",
) -> list[dict[str, Any]]:
    d = rep.decisions
    n = len(d.cycle_idx)
    ready_ix = np.flatnonzero(d.ready)
    first_ready = int(ready_ix[0] + 1) if ready_ix.size > 0 else -1
    rows: list[dict[str, Any]] = []
    if n == 0:
        rows.append(
            {
                "cf_id": cf_id,
                "variant_id": variant_id,
                "anon_machine_key": d.state_key,
                "segment_tag": "unknown",
                "n_cycles": 0,
                "n_scorable": 0,
                "n_alarms": 0,
                "first_ready_cycle_seq": -1,
                "ref_version": d.policy_id,
                "detail": detail,
            }
        )
        return rows

    seg_arr = d.segment_tags.astype(str)
    seen_segs: list[str] = []
    for s in seg_arr.tolist():
        if s not in seen_segs:
            seen_segs.append(s)

    for seg in seen_segs:
        m = seg_arr == seg
        rv_vals = d.ref_versions[m].astype(str)
        rows.append(
            {
                "cf_id": cf_id,
                "variant_id": variant_id,
                "anon_machine_key": d.state_key,
                "segment_tag": seg,
                "n_cycles": int(np.sum(m)),
                "n_scorable": int(np.sum(d.scorable[m])),
                "n_alarms": int(np.sum(d.alarm[m])),
                "first_ready_cycle_seq": first_ready,
                "ref_version": str(rv_vals[-1]) if rv_vals.size > 0 else d.policy_id,
                "detail": detail,
            }
        )
    return rows


def _inject_burst_transfer_input_v4(
    eval_input: TransferInputV3,
    insert_pos: int,
    burst_len: int,
    spike_c: float,
) -> tuple[TransferInputV3, np.ndarray]:
    """Insert burst_len synthetic high-score restart/switch cycles without losing original cycles."""
    n = eval_input.n_cycles
    if burst_len <= 0 or n == 0:
        return eval_input, np.ones(n, dtype=bool)

    pos = min(max(0, int(insert_pos)), n)
    template_idx = min(pos, n - 1)
    # Choose a valid-anchor template row if available so scorer emits finite scores on burst rows.
    valid_anch = np.flatnonzero(eval_input.cycles["anchor_valid"].to_numpy(dtype=bool))
    if valid_anch.size > 0:
        template_idx = int(valid_anch[0])

    cyc = eval_input.cycles
    orig_starts = cyc["start_sec"].to_numpy(dtype=np.int64)
    step_s = 920
    shift_s = int(burst_len) * step_s
    t_anchor_base = int(orig_starts[pos - 1]) + step_s if pos > 0 else int(orig_starts[0])

    burst_rows: list[pd.Series] = []
    burst_starts: list[int] = []
    for j in range(burst_len):
        row_b = cyc.iloc[template_idx].copy()
        new_start = t_anchor_base + j * step_s
        orig_t0_offset = (
            float(row_b["anchor_sec"]) - float(row_b["start_sec"])
            if bool(row_b["anchor_valid"]) and math.isfinite(float(row_b["anchor_sec"]))
            else 600.0
        )
        row_b["cycle_idx"] = int(-100000 - j)
        row_b["start_sec"] = int(new_start)
        row_b["day"] = int(cyc.iloc[min(pos, n - 1)]["day"])
        row_b["date"] = str(cyc.iloc[min(pos, n - 1)]["date"])
        if bool(row_b["anchor_valid"]):
            row_b["anchor_sec"] = float(new_start) + orig_t0_offset
        if "long_stop_flag" in row_b.index:
            row_b["long_stop_flag"] = bool(j == 0)
        if "recipe_verified" in row_b.index:
            row_b["recipe_verified"] = False
        burst_rows.append(row_b)
        burst_starts.append(new_start)

    pref_cyc = cyc.iloc[:pos].copy()
    suf_cyc = cyc.iloc[pos:].copy()
    if not suf_cyc.empty:
        suf_cyc["start_sec"] = suf_cyc["start_sec"].to_numpy(dtype=np.int64) + shift_s
        suf_anch_v = suf_cyc["anchor_valid"].to_numpy(dtype=bool)
        suf_anch = suf_cyc["anchor_sec"].to_numpy(dtype=np.float64).copy()
        suf_anch[suf_anch_v] += float(shift_s)
        suf_cyc["anchor_sec"] = suf_anch
        # Shift starting at pos=0 also ensures burst rows stay strictly <= suf_cyc[0].
        if pos == 0:
            for j, br in enumerate(burst_rows):
                br["start_sec"] = int(orig_starts[0]) + j * step_s
                if bool(br["anchor_valid"]):
                    br["anchor_sec"] = float(br["start_sec"]) + 600.0

    burst_df = pd.DataFrame(burst_rows).reset_index(drop=True)
    new_cyc = pd.concat([pref_cyc, burst_df, suf_cyc], ignore_index=True)

    # Rebuild curves by indexing template row for burst_len and overlaying high P4A temp_rise.
    idx_map = np.concatenate(
        [
            np.arange(0, pos, dtype=np.int64),
            np.full(burst_len, template_idx, dtype=np.int64),
            np.arange(pos, n, dtype=np.int64),
        ]
    )
    new_curves = eval_input.curves.subset(idx_map)
    for j in range(burst_len):
        b_row = pos + j
        # Inject strong P4A 0-20s warming spike while keeping valid fresh masks.
        t_lim = min(21, new_curves.temp_rise.shape[1])
        new_curves.temp_rise[b_row, :t_lim] = float(spike_c)
        new_curves.running_max_temp_rise[b_row, :] = float(spike_c)
        new_curves.traj_dev[b_row, :t_lim] = float(spike_c)
        new_curves.running_max_traj_dev[b_row, :] = float(spike_c)
        new_curves.temp_obs_mask[b_row, :t_lim] = True
        new_curves.temp_fresh_mask[b_row, :t_lim] = True
        new_curves.before_unload_mask[b_row, :t_lim] = True

    new_obs: pd.DataFrame | None = None
    if eval_input.observations is not None:
        obs = eval_input.observations
        if obs.empty:
            new_obs = obs.copy()
        else:
            suf_cids = set(suf_cyc["cycle_idx"].to_numpy(dtype=np.int64).tolist())
            obs_cids = obs["cycle_idx"].to_numpy(dtype=np.int64)
            obs_copy = obs.copy()
            in_suf = np.isin(obs_cids, list(suf_cids))
            if np.any(in_suf):
                obs_copy.loc[in_suf, "start_sec"] += shift_s
                obs_copy.loc[in_suf, "obs_time_s"] += float(shift_s)
                obs_copy.loc[in_suf, "arrival_time_s"] += float(shift_s)
            tpl_cid = int(cyc.iloc[template_idx]["cycle_idx"])
            tpl_obs = obs[obs_cids == tpl_cid].copy()
            burst_obs_parts: list[pd.DataFrame] = []
            for j in range(burst_len):
                bo = tpl_obs.copy()
                b_cid = int(-100000 - j)
                dt = float(burst_df.iloc[j]["start_sec"]) - float(cyc.iloc[template_idx]["start_sec"])
                bo["cycle_idx"] = b_cid
                bo["start_sec"] = int(burst_df.iloc[j]["start_sec"])
                bo["obs_time_s"] = bo["obs_time_s"].to_numpy(dtype=np.float64) + dt
                bo["arrival_time_s"] = bo["arrival_time_s"].to_numpy(dtype=np.float64) + dt
                p4a_m = bo["stage"].astype(str) == "P4A"
                if np.any(p4a_m):
                    bo.loc[p4a_m, "temp_c"] = 35.0 + float(spike_c)
                    bo.loc[p4a_m, "temp_valid"] = True
                    bo.loc[p4a_m, "temp_fresh"] = True
                burst_obs_parts.append(bo)
            new_obs = pd.concat([obs_copy, *burst_obs_parts], ignore_index=True)

    new_bundle = JointInputBundle(
        machine=eval_input.state_key,
        split_role=f"{eval_input.split_role}_burst_{burst_len}",
        fold_id=eval_input.fold_id,
        cycles=new_cyc,
        curves=new_curves,
        fit_ref=eval_input.fit_ref,
        rel_t0_cutoff=eval_input.rel_t0_cutoff,
    )
    inj_in = TransferInputV3(
        state_key=eval_input.state_key,
        split_role=new_bundle.split_role,
        fold_id=eval_input.fold_id,
        bundle=new_bundle,
        metadata=eval_input.metadata,
        observations=new_obs,
        rel_t0_cutoff=eval_input.rel_t0_cutoff,
        cutoff_abs_time_s=eval_input.cutoff_abs_time_s,
    )
    orig_mask = np.concatenate(
        [
            np.ones(pos, dtype=bool),
            np.zeros(burst_len, dtype=bool),
            np.ones(n - pos, dtype=bool),
        ]
    )
    return inj_in, orig_mask


def run_reference_counterfactuals_v4(
    fold_split: F1ScenarioSplitV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    *,
    cf_ids: Sequence[str] = ("CF1", "CF2", "CF3", "CF4", "CF5"),
    weak_scorer: CausalScorerV3 | None = None,
    regime_guard: RegimeGuardV4 | None = None,
    seed: int = 42,
) -> CounterfactualSuiteResultV4:
    """Execute the 5 pre-registered label-free counterfactual experiments (CF1-CF5)."""
    chosen_cfs = _normalize_cf_ids(cf_ids)
    eval_in = upgrade_transfer_input_v3_to_v4(fold_split.target_eval_input)
    validate_v4_unified_input(eval_in)
    memo_scorer = _MemoizedScorerV4(scorer)

    src_fits = [upgrade_transfer_input_v3_to_v4(v) for v in fold_split.source_fit_inputs.values()]
    src_cals = [upgrade_transfer_input_v3_to_v4(v) for v in fold_split.source_cal_inputs.values()]
    t_fit = upgrade_transfer_input_v3_to_v4(fold_split.target_fit_input) if fold_split.target_fit_input is not None else None
    t_cal = upgrade_transfer_input_v3_to_v4(fold_split.target_cal_input) if fold_split.target_cal_input is not None else None

    spec_map = {sp.policy_id: sp for sp in policy.list_specs()}
    sp_g1_t0 = spec_map.get("G1_local_T0", policy.list_specs()[0])
    sp_g1_t2 = spec_map.get("G1_local_T2", policy.list_specs()[0])
    sp_g3 = spec_map.get("Z_G3_T2_orig", policy.list_specs()[0])
    sp_g0 = spec_map.get("G0_source_frozen", sp_g3)

    replays_by_variant: dict[str, ReferenceReplayResultV4] = {}
    summary_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"cf_ids": chosen_cfs, "scenario": fold_split.scenario}

    def _register(cf_id: str, var_id: str, rep: ReferenceReplayResultV4, detail: str) -> None:
        replays_by_variant[var_id] = rep
        summary_rows.extend(_summarize_cf_windows(cf_id, var_id, rep, detail=detail))

    # ------------------------------------------------------------------
    # CF1: Calibration window sensitivity (11/4-6 vs 11/4-5 vs 11/5-6).
    # If any cal sub-window has < min_cal_rank_n (199), mark unknown and NEVER steal day>=7.
    # ------------------------------------------------------------------
    if "CF1_cal_window" in chosen_cfs:
        if t_fit is not None and t_cal is not None:
            fit_res_cf1 = memo_scorer.fit(t_fit, scorer_cfg, seed=seed)
            f_max, f_sc = compute_whole_cycle_max_scores_v3(memo_scorer.score(t_fit, fit_res_cf1), t_fit)
            c_max, c_sc = compute_whole_cycle_max_scores_v3(memo_scorer.score(t_cal, fit_res_cf1), t_cal)
            c_days = t_cal.cycles["day"].to_numpy(dtype=np.int64)
            uniq_d = sorted(int(d) for d in np.unique(c_days).tolist())
            d_min, d_max = (uniq_d[0], uniq_d[-1]) if uniq_d else (3, 5)
            windows = [
                ("CF1_cal_d4_6_full", np.ones(len(c_days), dtype=bool)),
                ("CF1_cal_d4_5_early", c_days < d_max if len(uniq_d) > 1 else np.ones(len(c_days), dtype=bool)),
                ("CF1_cal_d5_6_late", c_days > d_min if len(uniq_d) > 1 else np.ones(len(c_days), dtype=bool)),
            ]
            fit_vals = _finite_1d(f_max[f_sc])
            res_fl = estimate_measurement_resolution(fit_vals, min_floor=0.05)
            for var_id, w_mask in windows:
                sub_c_vals = _finite_1d(c_max[w_mask & c_sc])
                thr_w, n_w, _, suff_w = calibrate_order_stat_threshold(
                    sub_c_vals, float(sp_g1_t0.alpha), int(sp_g1_t0.min_cal_rank_n)
                )
                if not suff_w or not math.isfinite(thr_w):
                    rep_w = _empty_waiting_replay_v4(
                        eval_in,
                        scorer_cfg,
                        sp_g1_t0.policy_id,
                        fold_split.scenario,
                        f"cal_n={n_w}<{sp_g1_t0.min_cal_rank_n}_unknown_no_day7_peek",
                        segment_tag="unknown",
                    )
                    _register("CF1_cal_window", var_id, rep_w, f"n_cal={n_w}<{sp_g1_t0.min_cal_rank_n}|threshold=unknown")
                else:
                    th_w = TargetHistorySeedV3(
                        fit_scores=fit_vals,
                        cal_scores=sub_c_vals,
                        fit_days=t_fit.cycles["day"].to_numpy(dtype=np.int64),
                        cal_days=c_days[w_mask & c_sc] if np.sum(w_mask & c_sc) == sub_c_vals.size else c_days[w_mask],
                        fit_resolution_floor=res_fl,
                    )
                    rep_w = run_reference_replay_v4(
                        eval_in, memo_scorer, scorer_cfg, policy, sp_g1_t0,
                        target_history=th_w, scenario="H", fit_result=fit_res_cf1, seed=seed,
                    )
                    _register("CF1_cal_window", var_id, rep_w, f"n_cal={n_w}|thr={thr_w:.4f}")
        elif src_fits and src_cals:
            fit_res_s = memo_scorer.fit(src_fits[0], scorer_cfg, seed=seed)
            for tag, day_filter in (
                ("CF1_src_cal_d4_6_full", lambda d, dmin, dmax: np.ones(len(d), dtype=bool)),
                ("CF1_src_cal_d4_5_early", lambda d, dmin, dmax: d < dmax if dmax > dmin else np.ones(len(d), dtype=bool)),
                ("CF1_src_cal_d5_6_late", lambda d, dmin, dmax: d > dmin if dmax > dmin else np.ones(len(d), dtype=bool)),
            ):
                sub_cals: list[TransferInputV3] = []
                min_n = 10**9
                for sc_in in src_cals:
                    ds = sc_in.cycles["day"].to_numpy(dtype=np.int64)
                    u_d = sorted(int(x) for x in np.unique(ds).tolist())
                    m_d = day_filter(ds, u_d[0], u_d[-1]) if u_d else np.ones(len(ds), dtype=bool)
                    sub_sc = sc_in.subset(m_d)
                    sub_cals.append(sub_sc)
                    min_n = min(min_n, sub_sc.n_cycles)
                pr_cf1 = policy.fit_source_prior(src_fits, sub_cals, memo_scorer, scorer_cfg, sp_g0, seed=seed)
                if not pr_cf1.applicable:
                    rep_w = _empty_waiting_replay_v4(
                        eval_in, scorer_cfg, sp_g0.policy_id, "Z",
                        f"src_cal_n={min_n}<{sp_g0.min_cal_rank_n}_unknown", segment_tag="unknown",
                    )
                    _register("CF1_cal_window", tag, rep_w, f"min_src_cal_n={min_n}|unknown")
                else:
                    rep_w = run_reference_replay_v4(
                        eval_in, memo_scorer, scorer_cfg, policy, sp_g0,
                        prior=pr_cf1, scenario="Z", fit_result=fit_res_s, seed=seed,
                    )
                    _register("CF1_cal_window", tag, rep_w, f"min_src_cal_n={min_n}|thr={pr_cf1.g3_prior.prior_raw_threshold:.4f}")

    # ------------------------------------------------------------------
    # CF2: History start & window length (11/1-3 vs 11/1-2 vs 11/2-3 + Z delayed prefix).
    # ------------------------------------------------------------------
    if "CF2_history_window" in chosen_cfs:
        if t_fit is not None and t_cal is not None:
            f_days = t_fit.cycles["day"].to_numpy(dtype=np.int64)
            u_fd = sorted(int(d) for d in np.unique(f_days).tolist())
            fd_min, fd_max = (u_fd[0], u_fd[-1]) if u_fd else (0, 2)
            fit_wins = [
                ("CF2_fit_d1_3_full", np.ones(len(f_days), dtype=bool)),
                ("CF2_fit_d1_2_shift", f_days < fd_max if len(u_fd) > 1 else np.ones(len(f_days), dtype=bool)),
                ("CF2_fit_d2_3_short", f_days > fd_min if len(u_fd) > 1 else np.ones(len(f_days), dtype=bool)),
            ]
            for var_id, fm in fit_wins:
                sub_fit = t_fit.subset(fm)
                fit_r = memo_scorer.fit(sub_fit, scorer_cfg, seed=seed)
                if not fit_r.applicable:
                    rep_f = _empty_waiting_replay_v4(
                        eval_in, scorer_cfg, sp_g1_t2.policy_id, "H", f"fit_not_applicable:{fit_r.reason}", segment_tag="unknown"
                    )
                    _register("CF2_history_window", var_id, rep_f, f"fit_n={sub_fit.n_cycles}|not_applicable")
                    continue
                fm_v, f_sc = compute_whole_cycle_max_scores_v3(memo_scorer.score(sub_fit, fit_r), sub_fit)
                cm_v, c_sc = compute_whole_cycle_max_scores_v3(memo_scorer.score(t_cal, fit_r), t_cal)
                f_vals = _finite_1d(fm_v[f_sc])
                c_vals = _finite_1d(cm_v[c_sc])
                th_cf2 = TargetHistorySeedV3(
                    fit_scores=f_vals,
                    cal_scores=c_vals,
                    fit_days=sub_fit.cycles["day"].to_numpy(dtype=np.int64),
                    cal_days=t_cal.cycles["day"].to_numpy(dtype=np.int64),
                    fit_resolution_floor=estimate_measurement_resolution(f_vals, min_floor=0.05),
                )
                rep_f = run_reference_replay_v4(
                    eval_in, memo_scorer, scorer_cfg, policy, sp_g1_t2,
                    target_history=th_cf2, scenario="H", fit_result=fit_r, seed=seed,
                )
                _register("CF2_history_window", var_id, rep_f, f"fit_n={sub_fit.n_cycles}|cal_n={len(c_vals)}")
        elif src_fits and src_cals:
            for tag, day_filter in (
                ("CF2_src_fit_d1_3_full", lambda d, dmin, dmax: np.ones(len(d), dtype=bool)),
                ("CF2_src_fit_d1_2_shift", lambda d, dmin, dmax: d < dmax if dmax > dmin else np.ones(len(d), dtype=bool)),
                ("CF2_src_fit_d2_3_short", lambda d, dmin, dmax: d > dmin if dmax > dmin else np.ones(len(d), dtype=bool)),
            ):
                sub_fits = []
                for sf in src_fits:
                    ds = sf.cycles["day"].to_numpy(dtype=np.int64)
                    ud = sorted(int(x) for x in np.unique(ds).tolist())
                    m_d = day_filter(ds, ud[0], ud[-1]) if ud else np.ones(len(ds), dtype=bool)
                    sub_fits.append(sf.subset(m_d))
                fit_r = memo_scorer.fit(sub_fits[0], scorer_cfg, seed=seed)
                pr_2 = policy.fit_source_prior(sub_fits, src_cals, memo_scorer, scorer_cfg, sp_g3, seed=seed)
                rep_2 = run_reference_replay_v4(
                    eval_in, memo_scorer, scorer_cfg, policy, sp_g3,
                    prior=pr_2, scenario="Z", fit_result=fit_r, seed=seed,
                )
                _register("CF2_history_window", tag, rep_2, f"src_fit_n={sum(x.n_cycles for x in sub_fits)}")

        # Z delayed prefix check preserving full denominator awareness in detail.
        if eval_in.n_cycles >= 10:
            ev_days = eval_in.cycles["day"].to_numpy(dtype=np.int64)
            u_ed = sorted(int(d) for d in np.unique(ev_days).tolist())
            delay_cut_day = u_ed[len(u_ed) // 3] if len(u_ed) >= 3 else u_ed[0]
            keep_delay = np.flatnonzero(ev_days >= delay_cut_day)
            if keep_delay.size > 0:
                del_in = eval_in.subset(keep_delay)
                fit_src0 = memo_scorer.fit(src_fits[0] if src_fits else eval_in, scorer_cfg, seed=seed)
                pr_del = policy.fit_source_prior(src_fits, src_cals, memo_scorer, scorer_cfg, sp_g3, seed=seed) if src_fits else None
                rep_del = run_reference_replay_v4(
                    del_in, memo_scorer, scorer_cfg, policy, sp_g3,
                    prior=pr_del, scenario="Z", fit_result=fit_src0, seed=seed,
                )
                _register(
                    "CF2_history_window",
                    "CF2_z_delayed_prefix",
                    rep_del,
                    f"orig_total_cycles={eval_in.n_cycles}|delayed_start_day={delay_cut_day}|common_ready={int(np.sum(rep_del.decisions.ready))}",
                )

    # ------------------------------------------------------------------
    # CF3: Switch handling (retain prior ref vs clear rebuild vs verified reuse).
    # ------------------------------------------------------------------
    if "CF3_switch_handling" in chosen_cfs and eval_in.n_cycles >= 4:
        base_fit_in = t_fit if t_fit is not None else (src_fits[0] if src_fits else eval_in)
        fit_r3 = memo_scorer.fit(base_fit_in, scorer_cfg, seed=seed)
        pr_3 = (
            policy.fit_source_prior(src_fits, src_cals, memo_scorer, scorer_cfg, sp_g3, seed=seed)
            if (src_fits and src_cals)
            else None
        )
        th_3 = None
        if t_fit is not None and t_cal is not None:
            fm3, fsc3 = compute_whole_cycle_max_scores_v3(memo_scorer.score(t_fit, fit_r3), t_fit)
            cm3, csc3 = compute_whole_cycle_max_scores_v3(memo_scorer.score(t_cal, fit_r3), t_cal)
            th_3 = TargetHistorySeedV3(
                fit_scores=_finite_1d(fm3[fsc3]),
                cal_scores=_finite_1d(cm3[csc3]),
                fit_days=t_fit.cycles["day"].to_numpy(dtype=np.int64),
                cal_days=t_cal.cycles["day"].to_numpy(dtype=np.int64),
                fit_resolution_floor=estimate_measurement_resolution(_finite_1d(fm3[fsc3]), min_floor=0.05),
            )
        scen_3 = "H" if th_3 is not None else "Z"
        n3 = eval_in.n_cycles
        sw_idx = max(2, min(n3 - 2, n3 // 2))
        sw_win = int(self_cf4_cfg(policy).get("cf3_switch_window_cycles", 20))

        pref3 = eval_in.subset(np.arange(0, sw_idx, dtype=np.int64))
        suf3 = eval_in.subset(np.arange(sw_idx, n3, dtype=np.int64))
        rep_pref3 = run_reference_replay_v4(
            pref3, memo_scorer, scorer_cfg, policy, sp_g3,
            prior=pr_3, target_history=th_3, scenario=scen_3, fit_result=fit_r3, seed=seed,
        )

        # Variant 1: Retain original pre-switch reference frozen across switch.
        st_ret = policy.clone_state(rep_pref3.final_state)
        sp_ret = sp_g1_t0 if st_ret.local_ready else sp_g0
        st_ret_frozen = ReferenceStateV4(
            state_key=st_ret.state_key,
            config_id=st_ret.config_id,
            spec=sp_ret,
            prior=pr_3,
            scenario=scen_3,
            active_mode="local_t0" if st_ret.local_ready else "source_only",
            segment_tag="switch",
            ready=(st_ret.local_ready and math.isfinite(st_ret.local_h0_threshold))
            or bool(pr_3 is not None and _is_prior_usable_for_g0(pr_3)),
            ref_version=f"{INTERFACE_VERSION_V4}|CF3_retain|{st_ret.ref_version}",
            ref_accept_time=st_ret.ref_accept_time,
            step_count=st_ret.step_count,
            local_fit_scores=st_ret.local_fit_scores,
            local_cal_scores=st_ret.local_cal_scores,
            local_h0_threshold=st_ret.local_h0_threshold,
            local_ready=st_ret.local_ready,
            update_queue=st_ret.update_queue,
        )
        rep_suf_ret = run_reference_replay_v4(
            suf3, memo_scorer, scorer_cfg, policy, sp_ret,
            prior=pr_3, scenario=scen_3, fit_result=fit_r3, initial_state=st_ret_frozen, seed=seed,
        )
        rep_suf_ret.decisions.segment_tags[: min(sw_win, len(rep_suf_ret.decisions.segment_tags))] = "switch"
        rep_ret = _stitch_v4_replay_results(rep_pref3, rep_suf_ret, policy_spec=sp_ret, scorer_config=scorer_cfg)
        _register("CF3_switch_handling", "CF3_retain_prior_ref", rep_ret, f"switch_pos={sw_idx}")

        # Variant 2: Clear & rebuild from scratch under G1_local_T2.
        st_clr = policy.init_target_state(
            eval_in.state_key, scorer_cfg.config_id, sp_g1_t2, prior=None, target_history=None, scenario="Z"
        )
        rep_suf_clr = run_reference_replay_v4(
            suf3, memo_scorer, scorer_cfg, policy, sp_g1_t2,
            prior=None, scenario="Z", fit_result=fit_r3, initial_state=st_clr, seed=seed,
        )
        rep_clr = _stitch_v4_replay_results(rep_pref3, rep_suf_clr, policy_spec=sp_g1_t2, scorer_config=scorer_cfg)
        _register("CF3_switch_handling", "CF3_clear_rebuild", rep_clr, f"switch_pos={sw_idx}")

        # Variant 3: Verified snapshot reuse with switch quarantine.
        st_ver = policy.rollback_to_last_verified(policy.clone_state(rep_pref3.final_state), reason="cf3_verified_reuse")
        rep_suf_ver = run_reference_replay_v4(
            suf3, memo_scorer, scorer_cfg, policy, sp_g3,
            prior=pr_3, scenario=scen_3, fit_result=fit_r3, initial_state=st_ver, seed=seed,
        )
        rep_suf_ver.decisions.segment_tags[: min(sw_win, len(rep_suf_ver.decisions.segment_tags))] = "switch"
        rep_ver = _stitch_v4_replay_results(rep_pref3, rep_suf_ver, policy_spec=sp_g3, scorer_config=scorer_cfg)
        _register("CF3_switch_handling", "CF3_verified_reuse", rep_ver, f"switch_pos={sw_idx}")

    # ------------------------------------------------------------------
    # CF4: Feedback delay & 1/5/6 high-score burst contamination stress.
    # ------------------------------------------------------------------
    if "CF4_feedback_delay" in chosen_cfs:
        cf4_cfg = self_cf4_cfg(policy)
        bursts = [int(b) for b in cf4_cfg.get("cf4_inject_bursts", [1, 5, 6])]
        inj_pos = min(int(cf4_cfg.get("cf4_inject_position", 5)), max(0, eval_in.n_cycles - 1))
        spike_c = float(cf4_cfg.get("cf4_inject_score_c", 40.9))
        fb_delay_days = float(cf4_cfg.get("cf4_feedback_delay_days", 7.0))

        base_fit_in = t_fit if t_fit is not None else (src_fits[0] if src_fits else eval_in)
        fit_r4 = memo_scorer.fit(base_fit_in, scorer_cfg, seed=seed)
        pr_4 = (
            policy.fit_source_prior(src_fits, src_cals, memo_scorer, scorer_cfg, sp_g3, seed=seed)
            if (src_fits and src_cals)
            else None
        )
        # Clean frozen baseline (G0) vs delayed-feedback G3 (no burst).
        if pr_4 is not None and _is_prior_usable_for_g0(pr_4):
            rep_froz = run_reference_replay_v4(
                eval_in, memo_scorer, scorer_cfg, policy, sp_g0,
                prior=pr_4, scenario="Z", fit_result=fit_r4, regime_guard=regime_guard, seed=seed,
            )
            _register("CF4_feedback_delay", "CF4_frozen_clean", rep_froz, f"orig_n={eval_in.n_cycles}")

        fb_clean: dict[int, list[FeedbackEventV4]] = {}
        cids4 = eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        starts4 = eval_in.cycles["start_sec"].to_numpy(dtype=np.int64)
        delay_s = fb_delay_days * 86400.0
        for cid_v, st_v in zip(cids4.tolist(), starts4.tolist(), strict=True):
            fb_clean[int(cid_v)] = [
                FeedbackEventV4(
                    state_key=eval_in.state_key,
                    cycle_idx=int(cid_v),
                    start_sec=int(st_v),
                    feedback_arrival_time=float(st_v) + delay_s,
                    confirmed_normal=True,
                )
            ]
        rep_del_clean = run_reference_replay_v4(
            eval_in, memo_scorer, scorer_cfg, policy, sp_g3,
            prior=pr_4, scenario="Z", fit_result=fit_r4,
            regime_guard=regime_guard, feedback_events_by_cycle=fb_clean, seed=seed,
        )
        _register("CF4_feedback_delay", "CF4_delayed_clean", rep_del_clean, f"orig_n={eval_in.n_cycles}|delay_d={fb_delay_days}")

        for b_len in bursts:
            if b_len <= 0 or eval_in.n_cycles == 0:
                continue
            inj_in, orig_mask = _inject_burst_transfer_input_v4(eval_in, inj_pos, b_len, spike_c)
            fb_inj: dict[int, list[FeedbackEventV4]] = {}
            for cid_v, st_v in zip(
                inj_in.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                inj_in.cycles["start_sec"].to_numpy(dtype=np.int64).tolist(),
                strict=True,
            ):
                is_burst_cid = int(cid_v) < 0
                fb_inj[int(cid_v)] = [
                    FeedbackEventV4(
                        state_key=eval_in.state_key,
                        cycle_idx=int(cid_v),
                        start_sec=int(st_v),
                        feedback_arrival_time=float(st_v) + delay_s,
                        confirmed_normal=None if is_burst_cid else True,
                    )
                ]
            rep_b = run_reference_replay_v4(
                inj_in, memo_scorer, scorer_cfg, policy, sp_g3,
                prior=pr_4, scenario="Z", fit_result=fit_r4,
                regime_guard=regime_guard, feedback_events_by_cycle=fb_inj, seed=seed,
            )
            tl_b = rep_b.threshold_timeline
            burst_adm = int(np.sum(tl_b.loc[~orig_mask, "admitted"].to_numpy(dtype=bool))) if not tl_b.empty else 0
            orig_thr_b = rep_b.decisions.thresholds[orig_mask]
            orig_thr_c = rep_del_clean.decisions.thresholds
            both_f = np.isfinite(orig_thr_b) & np.isfinite(orig_thr_c)
            max_lift = float(np.max(orig_thr_b[both_f] - orig_thr_c[both_f])) if np.any(both_f) else 0.0
            swallowed = int(np.sum(rep_del_clean.decisions.alarm & (~rep_b.decisions.alarm[orig_mask])))
            _register(
                "CF4_feedback_delay",
                f"CF4_delayed_burst_{b_len}",
                rep_b,
                f"orig_n={int(np.sum(orig_mask))}|burst_admitted={burst_adm}|max_lift={max_lift:.6f}|swallowed={swallowed}",
            )

    # ------------------------------------------------------------------
    # CF5: Weak-leak P4A 0-20s signal visibility & identity verification.
    # ------------------------------------------------------------------
    if "CF5_cu119_visibility" in chosen_cfs:
        eval_20 = eval_in.truncate_p4a(20)
        base_fit_in = t_fit if t_fit is not None else (src_fits[0] if src_fits else eval_in)
        fit_r5 = memo_scorer.fit(base_fit_in, scorer_cfg, seed=seed)
        pr_5 = (
            policy.fit_source_prior(src_fits, src_cals, memo_scorer, scorer_cfg, sp_g3, seed=seed)
            if (src_fits and src_cals)
            else None
        )
        rep_5_prim = run_reference_replay_v4(
            eval_20, memo_scorer, scorer_cfg, policy, sp_g3,
            prior=pr_5, scenario="Z" if t_fit is None else "H", fit_result=fit_r5, seed=seed,
        )
        cap_ver_rate = float(np.mean(eval_20.cycles["capsule_id_verified"].to_numpy(dtype=bool))) if eval_20.n_cycles else 0.0
        rec_ver_rate = float(np.mean(eval_20.cycles["recipe_verified"].to_numpy(dtype=bool))) if eval_20.n_cycles else 0.0
        id_ok = bool(cap_ver_rate > 0.0 and rec_ver_rate > 0.0)
        _register(
            "CF5_cu119_visibility",
            "CF5_primary_p4a_20s",
            rep_5_prim,
            f"cap_ver={cap_ver_rate:.3f}|rec_ver={rec_ver_rate:.3f}|identity_ok={id_ok}",
        )

        # Count cycles with >=3 consecutive fresh TP points in P4A 0-20s.
        keep_t = eval_20.curves.p4a_offsets_s <= 20
        valid_tp = (
            np.isfinite(eval_20.curves.temp_rise[:, keep_t])
            & eval_20.curves.temp_fresh_mask[:, keep_t]
            & eval_20.curves.pressure_fresh_mask[:, keep_t]
            & eval_20.curves.before_unload_mask[:, keep_t]
        )
        n_3pt = 0
        for row_v in valid_tp:
            streak = 0
            for flag in row_v.tolist():
                streak = streak + 1 if flag else 0
                if streak >= 3:
                    n_3pt += 1
                    break

        if weak_scorer is not None:
            w_cfg = weak_scorer.list_configs()[0]
            w_fit = weak_scorer.fit(base_fit_in, w_cfg, seed=seed)
            rep_5_w = run_reference_replay_v4(
                eval_20, weak_scorer, w_cfg, policy, sp_g3,
                prior=pr_5, scenario="Z" if t_fit is None else "H", fit_result=w_fit, seed=seed,
            )
            _register(
                "CF5_cu119_visibility",
                "CF5_weak_scorer_p4a_20s",
                rep_5_w,
                f"n_3pt_fresh={n_3pt}/{eval_20.n_cycles}|identity_ok={id_ok}",
            )
        else:
            diagnostics["cf5_visibility"] = {
                "n_cycles": int(eval_20.n_cycles),
                "n_3pt_fresh_tp_20s": int(n_3pt),
                "capsule_verified_rate": cap_ver_rate,
                "recipe_verified_rate": rec_ver_rate,
                "identity_verifiable": id_ok,
            }

    win_df = pd.DataFrame(summary_rows, columns=list(COUNTERFACTUAL_WINDOW_COLUMNS_V4))
    return CounterfactualSuiteResultV4(
        state_key=eval_in.state_key,
        replays_by_variant=replays_by_variant,
        window_summary_df=win_df,
        diagnostics=diagnostics,
    )


def self_cf4_cfg(policy: Any) -> dict[str, Any]:
    raw_cfg = getattr(policy, "_cfg", None)
    if isinstance(raw_cfg, Mapping) and isinstance(raw_cfg.get("counterfactuals"), Mapping):
        return dict(raw_cfg["counterfactuals"])
    return dict(DEFAULT_REFERENCE_V4_CONFIG["counterfactuals"])


__all__ = [
    "CORE_PRESS_CHANNELS_V4",
    "CORE_TEMP_CHANNELS_V4",
    "DEFAULT_REFERENCE_V4_CONFIG",
    "DEFAULT_REFERENCE_V4_CONFIG_PATH",
    "VALID_V4_FAMILIES",
    "V4ReferencePolicy",
    "build_paired_attribution_table_v4",
    "build_reference_specs_v4",
    "load_reference_v4_config",
    "make_reference_policy_v4",
    "run_reference_6arm_comparison_v4",
    "run_reference_counterfactuals_v4",
]
