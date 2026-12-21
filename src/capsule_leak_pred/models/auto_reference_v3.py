"""Round 3 (v3) Group B cross-machine automatic reference and threshold policies (G0-G3).

Implements :class:`capsule_leak_pred.evaluation.transfer_v3.AutoReferencePolicyV3` across:
- ``G0_source_frozen``: Frozen max-threshold prior across equal-weighted source calibration sets.
- ``G1_local_T0``: Fully automatic per-machine local T0 order-statistic threshold.
- ``G1_local_T2``: Fully automatic per-machine local T2 W=200 quarantined rolling threshold.
- ``G2_shared_blend``: Shared standardized threshold prior smoothly blending target median/scale.
- ``G3_shared_to_local_T2``: Shared prior startup switching between cycles to local G1-T2, with an
  independent unquarantined local modeling (bootstrap) queue for negative-transfer resilience.

Design & Isolation Guarantees
-----------------------------
1. Unidirectional dependencies: imports contracts only from
   ``capsule_leak_pred.evaluation.transfer_v3`` and ``capsule_leak_pred.models.stage_selection``.
   Never imports Group C or Group D modules.
2. Strictly label-free & machine-ID-free: never reads label columns or branches on machine IDs.
3. Strict cycle-start threshold freezing: ``get_threshold(state)`` freezes the threshold prior to
   cycle scoring; ``update_after_cycle(...)`` mutates nothing in-place and executes strictly post-cycle.
4. Supports JSON-safe state serialization/deserialization and ``rollback_to_last_verified``,
   never marking unverified or unready states as normal.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    INTERFACE_VERSION_V3,
    AutoRefDecisionV3,
    AutoReferencePolicyV3,
    AutoRefSpecV3,
    AutoRefStateV3,
    AutoRefUpdateRecordV3,
    CausalScorerV3,
    SourcePriorV3,
    SourceReferenceSummaryV3,
    TargetHistorySeedV3,
    TransferInputV3,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
    run_transfer_replay_v3,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

VALID_G_FAMILIES_V3: frozenset[str] = frozenset({"G0", "G1_T0", "G1_T2", "G2", "G3"})

DEFAULT_AUTO_REFERENCE_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "auto_reference_v3.yaml"
)

DEFAULT_AUTO_REFERENCE_V3_CONFIG: dict[str, Any] = {
    "version": 3,
    "study": "transfer_weak_leak_v3",
    "interface_version": INTERFACE_VERSION_V3,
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
        "upper_quantile": 0.95,
        "quantile_method": "linear",
        "quarantine_alarms": True,
        "quarantine_unscorable": True,
        "quarantine_suspected_switch": True,
        "h_init_history_mode": "auto",
        "g3_startup_mode": "source_prior",
        "g3_local_t2_seed_mode": "keep_quarantined_queue",
        "require_all_sources_valid": False,
        "snapshot_on_clean_admit": True,
        "bootstrap_window_cap": 200,
    },
    "policies": [
        {
            "policy_id": "G0_source_frozen",
            "family": "G0",
            "rolling_window_w": 0,
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
            "role": "source_frozen_baseline",
            "description": "Frozen max-threshold prior across equal-weighted source calibration sets with no target update.",
        },
        {
            "policy_id": "G1_local_T0",
            "family": "G1_T0",
            "rolling_window_w": 0,
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
            "role": "local_fixed_baseline",
            "description": "Fully automatic per-machine local T0 order-statistic threshold after 3 fit days and >=199 cal cycles.",
        },
        {
            "policy_id": "G1_local_T2",
            "family": "G1_T2",
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
            "role": "local_adaptive_candidate",
            "description": "Fully automatic per-machine local T2 rolling W=200 threshold with alarm/unscorable quarantine.",
        },
        {
            "policy_id": "G2_shared_blend",
            "family": "G2",
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
            "role": "shared_to_local_blend_candidate",
            "description": "Shared standardized threshold prior smoothly blending target median/scale via w=n/(n+50) for n>=20.",
        },
        {
            "policy_id": "G3_shared_to_local_T2",
            "family": "G3",
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
            "role": "shared_to_local_switch_candidate",
            "description": "Shared source-prior startup with independent local bootstrap queue switching between cycles to local G1-T2.",
        },
    ],
    "stress_tests": {
        "inject_window_cycles": 20,
        "inject_position": 5,
        "inject_bursts": [1, 5, 6],
        "inject_score_c": 40.9,
        "inject_multiplier": 5.0,
        "remove_top_k": [0, 1, 2, 3],
        "leave_one_cal_day_out": True,
        "recovery_atol": 1.0e-9,
        "max_allowed_update_contamination_rate": 0.0,
    },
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


def _apply_transfer_cfg_compat(merged: dict[str, Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt keys if caller passes configs/transfer_v3.yaml or flat default overrides."""
    defaults = dict(merged["defaults"])
    stress = dict(merged["stress_tests"])

    if isinstance(raw.get("g_reference_defaults"), Mapping):
        gdef = raw["g_reference_defaults"]
        for key in (
            "alpha",
            "min_cal_rank_n",
            "rolling_window_w",
            "min_target_blend_n",
            "blend_shrinkage_k",
            "iqr_to_sigma_divisor",
            "upper_quantile",
            "quantile_method",
            "quarantine_alarms",
            "quarantine_unscorable",
            "quarantine_suspected_switch",
        ):
            if key in gdef:
                defaults[key] = gdef[key]
        stress_map = {
            "stress_inject_window_cycles": "inject_window_cycles",
            "stress_inject_bursts": "inject_bursts",
            "stress_inject_score_c": "inject_score_c",
            "stress_inject_multiplier": "inject_multiplier",
        }
        for src_k, dst_k in stress_map.items():
            if src_k in gdef:
                stress[dst_k] = gdef[src_k]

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

    for key in list(defaults.keys()):
        if key in raw and not isinstance(raw[key], Mapping):
            defaults[key] = raw[key]

    merged["defaults"] = defaults
    merged["stress_tests"] = stress
    return merged


def load_auto_reference_v3_config(cfg: Mapping[str, Any] | Path | str | None = None) -> dict[str, Any]:
    """Load auto_reference_v3 configuration merged safely over externalized defaults."""
    base = _deep_merge_dicts(DEFAULT_AUTO_REFERENCE_V3_CONFIG, {})
    if DEFAULT_AUTO_REFERENCE_CONFIG_PATH.exists():
        disk_raw = yaml.safe_load(DEFAULT_AUTO_REFERENCE_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        if isinstance(disk_raw, Mapping):
            base = _deep_merge_dicts(base, disk_raw)

    if cfg is None:
        return base
    if isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        merged = _deep_merge_dicts(base, loaded)
        return _apply_transfer_cfg_compat(merged, loaded)
    if isinstance(cfg, Mapping):
        merged = _deep_merge_dicts(base, cfg)
        return _apply_transfer_cfg_compat(merged, cfg)
    raise TypeError(f"Unsupported cfg type for auto_reference_v3: {type(cfg).__name__}")


def build_g_policy_specs(cfg: Mapping[str, Any] | None = None) -> list[AutoRefSpecV3]:
    """Construct the ordered list of G0-G3 AutoRefSpecV3 policies from config."""
    use_cfg = load_auto_reference_v3_config(cfg)
    dcfg = use_cfg["defaults"]
    policies_cfg = use_cfg.get("policies", DEFAULT_AUTO_REFERENCE_V3_CONFIG["policies"])

    shared_params = {
        "min_fit_scale_samples": int(dcfg.get("min_fit_scale_samples", 4)),
        "iqr_to_sigma_divisor": float(dcfg.get("iqr_to_sigma_divisor", 1.349)),
        "resolution_min_floor": float(dcfg.get("resolution_min_floor", 0.05)),
        "h_init_history_mode": str(dcfg.get("h_init_history_mode", "auto")),
        "g3_startup_mode": str(dcfg.get("g3_startup_mode", "source_prior")),
        "g3_local_t2_seed_mode": str(dcfg.get("g3_local_t2_seed_mode", "keep_quarantined_queue")),
        "require_all_sources_valid": bool(dcfg.get("require_all_sources_valid", False)),
        "snapshot_on_clean_admit": bool(dcfg.get("snapshot_on_clean_admit", True)),
        "bootstrap_window_cap": int(dcfg.get("bootstrap_window_cap", 200)),
    }

    specs: list[AutoRefSpecV3] = []
    for entry in policies_cfg:
        fam = str(entry["family"])
        if fam not in VALID_G_FAMILIES_V3:
            raise ValueError(f"Unsupported G-policy family {fam!r}")
        params = dict(shared_params)
        if isinstance(entry.get("params"), Mapping):
            params.update(entry["params"])
        default_w = 0 if fam in ("G0", "G1_T0") else int(dcfg["rolling_window_w"])
        specs.append(
            AutoRefSpecV3(
                policy_id=str(entry["policy_id"]),
                family=fam,
                alpha=float(entry.get("alpha", dcfg["alpha"])),
                min_cal_rank_n=int(entry.get("min_cal_rank_n", dcfg["min_cal_rank_n"])),
                rolling_window_w=int(entry.get("rolling_window_w", default_w)),
                min_target_blend_n=int(entry.get("min_target_blend_n", dcfg["min_target_blend_n"])),
                blend_shrinkage_k=float(entry.get("blend_shrinkage_k", dcfg["blend_shrinkage_k"])),
                local_fit_complete_days=int(
                    entry.get("local_fit_complete_days", dcfg["local_fit_complete_days"])
                ),
                upper_quantile=float(entry.get("upper_quantile", dcfg["upper_quantile"])),
                quantile_method=str(entry.get("quantile_method", dcfg["quantile_method"])),
                quarantine_alarms=bool(entry.get("quarantine_alarms", dcfg["quarantine_alarms"])),
                quarantine_unscorable=bool(
                    entry.get("quarantine_unscorable", dcfg["quarantine_unscorable"])
                ),
                quarantine_suspected_switch=bool(
                    entry.get("quarantine_suspected_switch", dcfg["quarantine_suspected_switch"])
                ),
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
    floor_eff = max(0.0, floor_val)
    scale = max(iqr / float(iqr_divisor), floor_eff)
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
    """Compute v2-consistent T2 threshold max(H0, Q + (Q - M)) from quarantined rolling queue."""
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


def _t2_queue_summary_stat(
    queue: Sequence[float],
    upper_quantile: float,
    quantile_method: str,
) -> float:
    """Compute Q + (Q - M) queue summary for queue-divergence monitoring."""
    if not queue:
        return float("nan")
    arr = _finite_1d(queue)
    if arr.size == 0:
        return float("nan")
    med = float(np.median(arr))
    q_up = float(np.quantile(arr, float(upper_quantile), method=str(quantile_method)))
    return float(q_up + (q_up - med))


def _compute_bootstrap_divergence(
    bootstrap_queue: Sequence[float],
    update_queue: Sequence[float],
    *,
    upper_quantile: float,
    quantile_method: str,
) -> float:
    """Measure non-negative divergence between unquarantined bootstrap queue and quarantined update queue."""
    if not bootstrap_queue or not update_queue:
        return float("nan")
    if len(bootstrap_queue) == len(update_queue) and bootstrap_queue == update_queue:
        return 0.0
    stat_b = _t2_queue_summary_stat(bootstrap_queue, upper_quantile, quantile_method)
    stat_u = _t2_queue_summary_stat(update_queue, upper_quantile, quantile_method)
    if not (math.isfinite(stat_b) and math.isfinite(stat_u)):
        return float("nan")
    return float(abs(stat_b - stat_u))


def _is_prior_usable_for_g0(prior: SourcePriorV3 | None) -> bool:
    return bool(
        prior is not None
        and prior.applicable
        and math.isfinite(float(prior.prior_raw_threshold))
    )


def _is_prior_usable_for_std(prior: SourcePriorV3 | None) -> bool:
    return bool(
        prior is not None
        and prior.applicable
        and math.isfinite(float(prior.prior_median))
        and math.isfinite(float(prior.prior_scale))
        and float(prior.prior_scale) > 0.0
        and math.isfinite(float(prior.prior_std_threshold_h))
    )


def _seed_h_rolling_queue(
    fit_arr: np.ndarray,
    cal_arr: np.ndarray,
    config_id: str,
    spec: AutoRefSpecV3,
) -> tuple[float, ...]:
    """Select Scenario H initial rolling history respecting Route A vs learned-model rules."""
    w = int(spec.rolling_window_w)
    if w <= 0:
        return ()
    fit_fin = _finite_1d(fit_arr)
    cal_fin = _finite_1d(cal_arr)
    mode = str(spec.params.get("h_init_history_mode", "auto")).strip().lower()
    if mode == "cal_only" or (mode == "auto" and not str(config_id).startswith("A_")):
        chosen = cal_fin
    else:
        chosen = np.concatenate([fit_fin, cal_fin]) if (fit_fin.size and cal_fin.size) else (
            cal_fin if cal_fin.size else fit_fin
        )
    if chosen.size > w:
        chosen = chosen[-w:]
    return tuple(float(x) for x in chosen.tolist())


def _serialize_prior(prior: SourcePriorV3 | None) -> dict[str, Any] | None:
    if prior is None:
        return None
    return {
        "policy_id": str(prior.policy_id),
        "family": str(prior.family),
        "source_keys": list(prior.source_keys),
        "prior_median": _json_float(prior.prior_median),
        "prior_scale": _json_float(prior.prior_scale),
        "prior_std_threshold_h": _json_float(prior.prior_std_threshold_h),
        "prior_raw_threshold": _json_float(prior.prior_raw_threshold),
        "per_source_thresholds": {str(k): _json_float(v) for k, v in prior.per_source_thresholds.items()},
        "per_source_medians": {str(k): _json_float(v) for k, v in prior.per_source_medians.items()},
        "per_source_scales": {str(k): _json_float(v) for k, v in prior.per_source_scales.items()},
        "per_source_std_thresholds": {
            str(k): _json_float(v) for k, v in prior.per_source_std_thresholds.items()
        },
        "resolution_floor": _json_float(prior.resolution_floor),
        "applicable": bool(prior.applicable),
        "reason": str(prior.reason),
        "prior_version": str(prior.prior_version),
        "diagnostics": dict(prior.diagnostics),
    }


def _deserialize_prior(payload: Mapping[str, Any] | None) -> SourcePriorV3 | None:
    if payload is None:
        return None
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


def _serialize_spec(spec: AutoRefSpecV3) -> dict[str, Any]:
    return {
        "policy_id": spec.policy_id,
        "family": spec.family,
        "alpha": spec.alpha,
        "min_cal_rank_n": spec.min_cal_rank_n,
        "rolling_window_w": spec.rolling_window_w,
        "min_target_blend_n": spec.min_target_blend_n,
        "blend_shrinkage_k": spec.blend_shrinkage_k,
        "local_fit_complete_days": spec.local_fit_complete_days,
        "upper_quantile": spec.upper_quantile,
        "quantile_method": spec.quantile_method,
        "quarantine_alarms": spec.quarantine_alarms,
        "quarantine_unscorable": spec.quarantine_unscorable,
        "quarantine_suspected_switch": spec.quarantine_suspected_switch,
        "params": dict(spec.params),
        "description": spec.description,
    }


def _deserialize_spec(sp: Mapping[str, Any]) -> AutoRefSpecV3:
    return AutoRefSpecV3(
        policy_id=str(sp["policy_id"]),
        family=str(sp["family"]),
        alpha=float(sp["alpha"]),
        min_cal_rank_n=int(sp["min_cal_rank_n"]),
        rolling_window_w=int(sp["rolling_window_w"]),
        min_target_blend_n=int(sp["min_target_blend_n"]),
        blend_shrinkage_k=float(sp["blend_shrinkage_k"]),
        local_fit_complete_days=int(sp["local_fit_complete_days"]),
        upper_quantile=float(sp["upper_quantile"]),
        quantile_method=str(sp["quantile_method"]),
        quarantine_alarms=bool(sp["quarantine_alarms"]),
        quarantine_unscorable=bool(sp["quarantine_unscorable"]),
        quarantine_suspected_switch=bool(sp["quarantine_suspected_switch"]),
        params=dict(sp.get("params", {})),
        description=str(sp.get("description", "")),
    )


# ---------------------------------------------------------------------------
# Group B AutoReferencePolicyV3 Implementation (G0-G3)
# ---------------------------------------------------------------------------


class V3AutoReferencePolicy:
    """Automatic cross-machine reference, blending, local calibration, and T2 update policy (G0-G3)."""

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        self._cfg = load_auto_reference_v3_config(cfg)
        self._specs = build_g_policy_specs(self._cfg)

    def list_specs(self) -> list[AutoRefSpecV3]:
        """Return ordered G0-G3 policy specifications."""
        return list(self._specs)

    def get_spec(self, policy_id: str) -> AutoRefSpecV3:
        """Retrieve one AutoRefSpecV3 by policy_id."""
        for spec in self._specs:
            if spec.policy_id == policy_id:
                return spec
        raise KeyError(f"Unknown auto-reference policy_id {policy_id!r}")

    def fit_source_prior(
        self,
        source_summaries: Sequence[SourceReferenceSummaryV3],
        spec: AutoRefSpecV3,
    ) -> SourcePriorV3:
        """Fit frozen source prior strictly from source day < 6 score distributions."""
        if not source_summaries:
            return SourcePriorV3(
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
                reason="no_source_summaries",
                prior_version=f"{INTERFACE_VERSION_V3}|{spec.policy_id}|src=0|unusable",
            )

        min_fit_n = int(spec.params.get("min_fit_scale_samples", 4))
        iqr_div = float(spec.params.get("iqr_to_sigma_divisor", 1.349))
        require_all = bool(spec.params.get("require_all_sources_valid", False))

        per_thr: dict[str, float] = {}
        per_med: dict[str, float] = {}
        per_scl: dict[str, float] = {}
        per_h: dict[str, float] = {}
        valid_raw_keys: list[str] = []
        valid_std_keys: list[str] = []
        invalid_reasons: dict[str, str] = {}
        valid_floors: list[float] = []

        for s in source_summaries:
            key = str(s.source_key)
            f_fin = _finite_1d(s.fit_scores)
            c_fin = _finite_1d(s.cal_scores)
            floor_s = float(s.fit_resolution_floor) if math.isfinite(float(s.fit_resolution_floor)) else 0.0
            floor_s = max(0.0, floor_s)

            m_s, s_s, scale_ok = _robust_loc_scale(
                f_fin,
                floor_s,
                min_samples=min_fit_n,
                iqr_divisor=iqr_div,
            )
            thr_raw, n_cal, _, suff_raw = calibrate_order_stat_threshold(
                c_fin,
                float(spec.alpha),
                int(spec.min_cal_rank_n),
            )
            per_thr[key] = float(thr_raw) if (suff_raw and math.isfinite(thr_raw)) else float("nan")
            per_med[key] = m_s if scale_ok else float("nan")
            per_scl[key] = s_s if scale_ok else float("nan")

            if scale_ok and c_fin.size > 0:
                z_cal = (c_fin - m_s) / s_s
                h_s, _, _, suff_h = calibrate_order_stat_threshold(
                    z_cal,
                    float(spec.alpha),
                    int(spec.min_cal_rank_n),
                )
                per_h[key] = float(h_s) if (suff_h and math.isfinite(h_s)) else float("nan")
            else:
                suff_h = False
                per_h[key] = float("nan")

            raw_ok = bool(suff_raw and math.isfinite(per_thr[key]))
            std_ok = bool(scale_ok and suff_h and math.isfinite(per_h[key]))
            if raw_ok:
                valid_raw_keys.append(key)
            if std_ok:
                valid_std_keys.append(key)
                valid_floors.append(floor_s)

            if not scale_ok:
                invalid_reasons[key] = f"no_reliable_scale(fit_n={f_fin.size},floor={floor_s})"
            elif not raw_ok or not std_ok:
                invalid_reasons[key] = f"insufficient_cal_samples(cal_n={n_cal}<{spec.min_cal_rank_n})"

        med_vals = [per_med[k] for k in valid_std_keys]
        scl_vals = [per_scl[k] for k in valid_std_keys]
        h_vals = [per_h[k] for k in valid_std_keys]
        raw_vals = [per_thr[k] for k in valid_raw_keys]

        prior_m = float(np.median(med_vals)) if med_vals else float("nan")
        prior_s = float(np.median(scl_vals)) if scl_vals else float("nan")
        prior_h = float(max(h_vals)) if h_vals else float("nan")
        prior_raw = float(max(raw_vals)) if raw_vals else float("nan")
        res_floor = float(np.median(valid_floors)) if valid_floors else 0.0

        if spec.family == "G0":
            app = bool(raw_vals) and (not require_all or len(valid_raw_keys) == len(source_summaries))
            usable_n = len(valid_raw_keys)
        else:
            app = bool(med_vals and scl_vals and h_vals and raw_vals) and (
                not require_all or len(valid_std_keys) == len(source_summaries)
            )
            usable_n = len(valid_std_keys)

        if app and not invalid_reasons:
            reason = "ok"
        elif app:
            reason = "partial_source_prior"
        elif not med_vals or not scl_vals:
            reason = "no_reliable_scale"
        else:
            reason = "insufficient_source_calibration"

        thr_spread = float(max(raw_vals) - min(raw_vals)) if len(raw_vals) >= 2 else 0.0
        thr_ratio = (
            float(max(raw_vals) / min(raw_vals))
            if (len(raw_vals) >= 2 and min(raw_vals) > 0.0)
            else float("nan")
        )
        h_spread = float(max(h_vals) - min(h_vals)) if len(h_vals) >= 2 else 0.0
        med_spread = float(max(med_vals) - min(med_vals)) if len(med_vals) >= 2 else 0.0
        scl_ratio = (
            float(max(scl_vals) / min(scl_vals))
            if (len(scl_vals) >= 2 and min(scl_vals) > 0.0)
            else float("nan")
        )

        diagnostics = {
            "n_sources_total": len(source_summaries),
            "n_sources_valid": usable_n,
            "valid_raw_source_keys": list(valid_raw_keys),
            "valid_std_source_keys": list(valid_std_keys),
            "invalid_source_reasons": dict(invalid_reasons),
            "per_source_threshold_min": float(min(raw_vals)) if raw_vals else float("nan"),
            "per_source_threshold_max": float(max(raw_vals)) if raw_vals else float("nan"),
            "per_source_threshold_spread": thr_spread,
            "per_source_threshold_ratio": thr_ratio,
            "per_source_std_threshold_spread": h_spread,
            "per_source_median_spread": med_spread,
            "per_source_scale_ratio": scl_ratio,
        }
        return SourcePriorV3(
            policy_id=spec.policy_id,
            family=spec.family,
            source_keys=tuple(str(s.source_key) for s in source_summaries),
            prior_median=prior_m,
            prior_scale=prior_s,
            prior_std_threshold_h=prior_h,
            prior_raw_threshold=prior_raw,
            per_source_thresholds=per_thr,
            per_source_medians=per_med,
            per_source_scales=per_scl,
            per_source_std_thresholds=per_h,
            resolution_floor=res_floor,
            applicable=app,
            reason=reason,
            prior_version=f"{INTERFACE_VERSION_V3}|{spec.policy_id}|src={usable_n}/{len(source_summaries)}",
            diagnostics=diagnostics,
        )

    def _compute_g2_threshold_parts(
        self,
        spec: AutoRefSpecV3,
        prior: SourcePriorV3 | None,
        update_queue: Sequence[float],
        target_res_floor: float,
    ) -> tuple[bool, float, str, str, str, float, float, float]:
        """Return (ready, threshold, status, active_mode, reason, w, m_active, s_active) for G2."""
        if not _is_prior_usable_for_std(prior):
            return (
                False,
                float("nan"),
                "no_reliable_scale",
                "waiting",
                "missing_or_unreliable_source_prior" if prior is None else prior.reason,
                0.0,
                float("nan"),
                float("nan"),
            )
        assert prior is not None
        n = len(update_queue)
        min_blend_n = int(spec.min_target_blend_n)
        h_prior = float(prior.prior_std_threshold_h)
        m_prior = float(prior.prior_median)
        s_prior = float(prior.prior_scale)

        if n < min_blend_n:
            thr = float(m_prior + h_prior * s_prior)
            return True, thr, "source_active", "source_only", "source_prior_active", 0.0, m_prior, s_prior

        w_win = int(spec.rolling_window_w)
        win_slice = update_queue[-w_win:] if w_win > 0 else update_queue
        eff_floor = float(target_res_floor) if (math.isfinite(target_res_floor) and target_res_floor > 0.0) else float(prior.resolution_floor)
        min_fit_n = int(spec.params.get("min_fit_scale_samples", 4))
        iqr_div = float(spec.params.get("iqr_to_sigma_divisor", 1.349))

        m_loc, s_loc, loc_ok = _robust_loc_scale(
            win_slice,
            eff_floor,
            min_samples=min_fit_n,
            iqr_divisor=iqr_div,
        )
        if not loc_ok or not math.isfinite(m_loc) or not math.isfinite(s_loc) or s_loc <= 0.0:
            return (
                False,
                float("nan"),
                "no_reliable_scale",
                "waiting",
                "no_reliable_target_scale",
                0.0,
                float("nan"),
                float("nan"),
            )

        w = float(n) / float(n + float(spec.blend_shrinkage_k))
        m_mix = (1.0 - w) * m_prior + w * m_loc
        s_mix = (1.0 - w) * s_prior + w * s_loc
        if not (math.isfinite(m_mix) and math.isfinite(s_mix) and s_mix > 0.0):
            return (
                False,
                float("nan"),
                "no_reliable_scale",
                "waiting",
                "non_finite_blended_scale",
                0.0,
                float("nan"),
                float("nan"),
            )
        thr = float(m_mix + h_prior * s_mix)
        return True, thr, "blended_active", "blended", "blended_active", w, m_mix, s_mix

    def _format_ref_version(
        self,
        spec: AutoRefSpecV3,
        active_mode: str,
        update_len: int,
        cal_n: int,
        step_count: int,
    ) -> str:
        return (
            f"{INTERFACE_VERSION_V3}|{spec.policy_id}|{active_mode}"
            f"|n_upd={int(update_len)}|n_cal={int(cal_n)}|step={int(step_count)}"
        )

    def init_target_state(
        self,
        state_key: str,
        config_id: str,
        spec: AutoRefSpecV3,
        *,
        prior: SourcePriorV3 | None = None,
        target_history: TargetHistorySeedV3 | None = None,
        scenario: str = "Z",
    ) -> AutoRefStateV3:
        """Initialize isolated target state for Scenario H, Z, or Z2 without reading labels."""
        sc = str(scenario).strip().upper()
        if sc not in ("H", "Z", "Z2"):
            raise ValueError(f"Unsupported scenario {scenario!r}; expected 'H', 'Z', or 'Z2'")

        # Zero-history scenarios strictly ignore target_history even if passed erroneously.
        use_history = target_history if (sc == "H" and target_history is not None) else None
        if sc in ("Z", "Z2") and target_history is not None:
            LOGGER.warning("Ignoring target_history in zero-history scenario %s for policy %s", sc, spec.policy_id)

        boot_cap = int(spec.params.get("bootstrap_window_cap", max(200, int(spec.rolling_window_w))))
        w_win = int(spec.rolling_window_w)
        prior_floor = float(prior.resolution_floor) if (prior is not None and math.isfinite(float(prior.resolution_floor))) else 0.0

        fit_tuple: tuple[float, ...] = ()
        cal_tuple: tuple[float, ...] = ()
        comp_days: tuple[int, ...] = ()
        upd_queue: tuple[float, ...] = ()
        boot_queue: tuple[float, ...] = ()
        local_h0 = float("nan")
        local_cal_n = 0
        local_ready = False
        active_mode = "waiting"
        ready = False
        last_seen_day: int | None = None
        tgt_res_floor = prior_floor

        if use_history is not None:
            fit_fin = _finite_1d(use_history.fit_scores)
            cal_fin = _finite_1d(use_history.cal_scores)
            fit_tuple = tuple(float(x) for x in fit_fin.tolist())
            cal_tuple = tuple(float(x) for x in cal_fin.tolist())
            fit_days_arr = np.asarray(use_history.fit_days, dtype=np.int64).ravel()
            cal_days_arr = np.asarray(use_history.cal_days, dtype=np.int64).ravel()
            comp_days = tuple(sorted({int(d) for d in fit_days_arr.tolist()}))
            if cal_days_arr.size > 0:
                last_seen_day = int(np.max(cal_days_arr))
            elif fit_days_arr.size > 0:
                last_seen_day = int(np.max(fit_days_arr))
            if math.isfinite(float(use_history.fit_resolution_floor)) and float(use_history.fit_resolution_floor) > 0.0:
                tgt_res_floor = float(use_history.fit_resolution_floor)

        if spec.family == "G0":
            if _is_prior_usable_for_g0(prior):
                active_mode = "source_only"
                ready = True
            else:
                active_mode = "not_applicable" if prior is None else "waiting"
                ready = False
            fit_tuple = ()
            cal_tuple = ()
            comp_days = ()
            last_seen_day = None

        elif spec.family in ("G1_T0", "G1_T2"):
            if use_history is not None:
                thr, n_cal, _, suff = calibrate_order_stat_threshold(
                    np.asarray(cal_tuple, dtype=np.float64),
                    float(spec.alpha),
                    int(spec.min_cal_rank_n),
                )
                local_cal_n = int(n_cal)
                if suff and math.isfinite(thr):
                    local_h0 = float(thr)
                    local_ready = True
                    ready = True
                    active_mode = "local_t0" if spec.family == "G1_T0" else "local_t2"
                    if spec.family == "G1_T2":
                        upd_queue = _seed_h_rolling_queue(
                            np.asarray(fit_tuple, dtype=np.float64),
                            np.asarray(cal_tuple, dtype=np.float64),
                            config_id,
                            spec,
                        )
                        all_h = np.concatenate([fit_fin, cal_fin]) if (fit_fin.size and cal_fin.size) else (
                            cal_fin if cal_fin.size else fit_fin
                        )
                        boot_queue = tuple(float(x) for x in all_h[-boot_cap:].tolist())
                else:
                    all_h = np.concatenate([fit_fin, cal_fin]) if (fit_fin.size and cal_fin.size) else (
                        cal_fin if cal_fin.size else fit_fin
                    )
                    boot_queue = tuple(float(x) for x in all_h[-boot_cap:].tolist())

        elif spec.family == "G2":
            if use_history is not None:
                upd_queue = _seed_h_rolling_queue(
                    np.asarray(fit_tuple, dtype=np.float64),
                    np.asarray(cal_tuple, dtype=np.float64),
                    config_id,
                    spec,
                )
                boot_queue = upd_queue[-boot_cap:]
            g2_ready, _, _, g2_mode, _, _, _, _ = self._compute_g2_threshold_parts(
                spec, prior, upd_queue, tgt_res_floor
            )
            ready = g2_ready
            active_mode = g2_mode

        elif spec.family == "G3":
            if use_history is not None:
                thr, n_cal, _, suff = calibrate_order_stat_threshold(
                    np.asarray(cal_tuple, dtype=np.float64),
                    float(spec.alpha),
                    int(spec.min_cal_rank_n),
                )
                local_cal_n = int(n_cal)
                all_h = np.concatenate([fit_fin, cal_fin]) if (fit_fin.size and cal_fin.size) else (
                    cal_fin if cal_fin.size else fit_fin
                )
                boot_queue = tuple(float(x) for x in all_h[-boot_cap:].tolist())
                if suff and math.isfinite(thr):
                    local_h0 = float(thr)
                    local_ready = True
                    ready = True
                    active_mode = "local_t2"
                    upd_queue = _seed_h_rolling_queue(
                        np.asarray(fit_tuple, dtype=np.float64),
                        np.asarray(cal_tuple, dtype=np.float64),
                        config_id,
                        spec,
                    )
                else:
                    if w_win > 0:
                        upd_queue = boot_queue[-w_win:]
                    if _is_prior_usable_for_std(prior):
                        ready = True
                        active_mode = "source_only"
                    else:
                        ready = False
                        active_mode = "waiting"
            else:
                startup_mode = str(spec.params.get("g3_startup_mode", "source_prior")).strip().lower()
                if startup_mode == "g2_blend":
                    g2_ready, _, _, g2_mode, _, _, _, _ = self._compute_g2_threshold_parts(
                        spec, prior, upd_queue, tgt_res_floor
                    )
                    ready = g2_ready
                    active_mode = g2_mode
                elif _is_prior_usable_for_std(prior):
                    ready = True
                    active_mode = "source_only"
                else:
                    ready = False
                    active_mode = "waiting"
        else:
            raise ValueError(f"Unsupported policy family: {spec.family!r}")

        rv = self._format_ref_version(spec, active_mode, len(upd_queue), local_cal_n, 0)
        extra: dict[str, Any] = {
            "target_resolution_floor": tgt_res_floor,
            "last_action": "init",
        }
        if last_seen_day is not None:
            extra["last_seen_day"] = int(last_seen_day)

        state = AutoRefStateV3(
            state_key=str(state_key),
            config_id=str(config_id),
            spec=spec,
            prior=prior,
            scenario=sc,
            active_mode=active_mode,
            ready=ready,
            ref_version=rv,
            step_count=0,
            onboarding_start_day=None,
            onboarding_start_sec=float("nan"),
            completed_days=comp_days,
            local_fit_scores=fit_tuple,
            local_cal_scores=cal_tuple,
            update_queue=upd_queue,
            bootstrap_queue=boot_queue,
            local_h0_threshold=local_h0,
            local_h0_cal_n=local_cal_n,
            local_ready=local_ready,
            extra=extra,
        )
        if ready:
            state.last_verified_snapshot = self._serialize_payload(state, include_snapshot=False)
        return state

    def get_threshold(self, state: AutoRefStateV3) -> AutoRefDecisionV3:
        """Freeze cycle-start reference threshold and readiness status prior to scoring."""
        spec = state.spec
        fam = spec.family
        prior = state.prior

        if fam == "G0":
            if state.ready and _is_prior_usable_for_g0(prior):
                assert prior is not None
                thr = float(prior.prior_raw_threshold)
                return AutoRefDecisionV3(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=thr,
                    status="source_active",
                    active_mode="source_only",
                    ref_version=state.ref_version,
                    reason="source_frozen_active",
                    target_valid_n=0,
                    blend_weight_w=0.0,
                    local_cal_n=0,
                    local_ready=False,
                    m_active=float(prior.prior_median),
                    s_active=float(prior.prior_scale),
                    h0_threshold=thr,
                )
            status = "not_applicable" if prior is None else "no_reliable_scale"
            mode = "not_applicable" if prior is None else "waiting"
            reason = "missing_source_prior" if prior is None else prior.reason
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=status,
                active_mode=mode,
                ref_version=state.ref_version,
                reason=reason,
                target_valid_n=0,
                blend_weight_w=0.0,
                local_cal_n=0,
                local_ready=False,
            )

        if fam == "G1_T0":
            if state.ready and state.local_ready and math.isfinite(float(state.local_h0_threshold)):
                h0 = float(state.local_h0_threshold)
                fit_m, fit_s, _ = _robust_loc_scale(
                    state.local_fit_scores,
                    float(state.extra.get("target_resolution_floor", 0.0)),
                    min_samples=int(spec.params.get("min_fit_scale_samples", 4)),
                    iqr_divisor=float(spec.params.get("iqr_to_sigma_divisor", 1.349)),
                )
                return AutoRefDecisionV3(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=h0,
                    status="local_t0_active",
                    active_mode="local_t0",
                    ref_version=state.ref_version,
                    reason="local_t0_active",
                    target_valid_n=len(state.local_cal_scores),
                    blend_weight_w=1.0,
                    local_cal_n=int(state.local_h0_cal_n),
                    local_ready=True,
                    m_active=fit_m,
                    s_active=fit_s,
                    h0_threshold=h0,
                )
            in_fit = len(state.completed_days) < int(spec.local_fit_complete_days)
            status = "waiting_local_fit" if in_fit else "waiting_local_cal"
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=status,
                active_mode="waiting",
                ref_version=state.ref_version,
                reason=status,
                target_valid_n=len(state.local_cal_scores),
                blend_weight_w=0.0,
                local_cal_n=len(state.local_cal_scores),
                local_ready=False,
                h0_threshold=float("nan"),
            )

        if fam == "G1_T2":
            if state.ready and state.local_ready and math.isfinite(float(state.local_h0_threshold)):
                h0 = float(state.local_h0_threshold)
                thr, med, q_up, reason = _t2_threshold_from_queue(
                    state.update_queue,
                    h0,
                    int(spec.rolling_window_w),
                    float(spec.upper_quantile),
                    str(spec.quantile_method),
                )
                return AutoRefDecisionV3(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=thr,
                    status="local_t2_active",
                    active_mode="local_t2",
                    ref_version=state.ref_version,
                    reason=reason,
                    target_valid_n=len(state.update_queue),
                    blend_weight_w=1.0,
                    local_cal_n=int(state.local_h0_cal_n),
                    local_ready=True,
                    m_active=med,
                    s_active=(q_up - med) if (math.isfinite(q_up) and math.isfinite(med)) else float("nan"),
                    h0_threshold=h0,
                )
            in_fit = len(state.completed_days) < int(spec.local_fit_complete_days)
            status = "waiting_local_fit" if in_fit else "waiting_local_cal"
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=status,
                active_mode="waiting",
                ref_version=state.ref_version,
                reason=status,
                target_valid_n=len(state.update_queue),
                blend_weight_w=0.0,
                local_cal_n=len(state.local_cal_scores),
                local_ready=False,
                h0_threshold=float("nan"),
            )

        if fam == "G2":
            if not state.ready:
                return AutoRefDecisionV3(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=False,
                    threshold=float("nan"),
                    status="no_reliable_scale",
                    active_mode="waiting",
                    ref_version=state.ref_version,
                    reason=str(state.extra.get("not_ready_reason", "no_reliable_scale")),
                    target_valid_n=len(state.update_queue),
                    blend_weight_w=0.0,
                    local_cal_n=0,
                    local_ready=False,
                )
            tgt_floor = float(state.extra.get("target_resolution_floor", 0.0))
            g2_ready, thr, status, mode, reason, w, m_act, s_act = self._compute_g2_threshold_parts(
                spec, prior, state.update_queue, tgt_floor
            )
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=g2_ready,
                threshold=thr,
                status=status,
                active_mode=mode,
                ref_version=state.ref_version,
                reason=reason,
                target_valid_n=len(state.update_queue),
                blend_weight_w=w,
                local_cal_n=0,
                local_ready=False,
                m_active=m_act,
                s_active=s_act,
                h0_threshold=float("nan"),
            )

        if fam == "G3":
            if state.ready and state.local_ready and math.isfinite(float(state.local_h0_threshold)):
                h0 = float(state.local_h0_threshold)
                thr, med, q_up, reason = _t2_threshold_from_queue(
                    state.update_queue,
                    h0,
                    int(spec.rolling_window_w),
                    float(spec.upper_quantile),
                    str(spec.quantile_method),
                )
                return AutoRefDecisionV3(
                    state_key=state.state_key,
                    policy_id=spec.policy_id,
                    ready=True,
                    threshold=thr,
                    status="local_t2_active",
                    active_mode="local_t2",
                    ref_version=state.ref_version,
                    reason=reason,
                    target_valid_n=len(state.update_queue),
                    blend_weight_w=1.0,
                    local_cal_n=int(state.local_h0_cal_n),
                    local_ready=True,
                    m_active=med,
                    s_active=(q_up - med) if (math.isfinite(q_up) and math.isfinite(med)) else float("nan"),
                    h0_threshold=h0,
                )
            if state.ready:
                startup_mode = str(spec.params.get("g3_startup_mode", "source_prior")).strip().lower()
                if startup_mode == "g2_blend":
                    tgt_floor = float(state.extra.get("target_resolution_floor", 0.0))
                    g2_ready, thr, status, mode, reason, w, m_act, s_act = self._compute_g2_threshold_parts(
                        spec, prior, state.update_queue, tgt_floor
                    )
                    return AutoRefDecisionV3(
                        state_key=state.state_key,
                        policy_id=spec.policy_id,
                        ready=g2_ready,
                        threshold=thr,
                        status=status,
                        active_mode=mode,
                        ref_version=state.ref_version,
                        reason=reason,
                        target_valid_n=len(state.update_queue),
                        blend_weight_w=w,
                        local_cal_n=len(state.local_cal_scores),
                        local_ready=False,
                        m_active=m_act,
                        s_active=s_act,
                        h0_threshold=float("nan"),
                    )
                if _is_prior_usable_for_std(prior):
                    assert prior is not None
                    m_p = float(prior.prior_median)
                    s_p = float(prior.prior_scale)
                    thr_p = float(m_p + float(prior.prior_std_threshold_h) * s_p)
                    return AutoRefDecisionV3(
                        state_key=state.state_key,
                        policy_id=spec.policy_id,
                        ready=True,
                        threshold=thr_p,
                        status="source_active",
                        active_mode="source_only",
                        ref_version=state.ref_version,
                        reason="source_startup_waiting_local_t2",
                        target_valid_n=len(state.update_queue),
                        blend_weight_w=0.0,
                        local_cal_n=len(state.local_cal_scores),
                        local_ready=False,
                        m_active=m_p,
                        s_active=s_p,
                        h0_threshold=float("nan"),
                    )
            in_fit = len(state.completed_days) < int(spec.local_fit_complete_days)
            status = "no_reliable_scale" if prior is not None and not prior.applicable else (
                "waiting_local_fit" if in_fit else "waiting_local_cal"
            )
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=spec.policy_id,
                ready=False,
                threshold=float("nan"),
                status=status,
                active_mode="waiting",
                ref_version=state.ref_version,
                reason=status,
                target_valid_n=len(state.update_queue),
                blend_weight_w=0.0,
                local_cal_n=len(state.local_cal_scores),
                local_ready=False,
                h0_threshold=float("nan"),
            )

        raise ValueError(f"Unsupported policy family: {fam!r}")

    def update_after_cycle(
        self,
        state: AutoRefStateV3,
        *,
        cycle_idx: int,
        day: int,
        start_sec: float,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        quality_valid: bool = True,
        suspected_switch: bool = False,
    ) -> tuple[AutoRefStateV3, AutoRefUpdateRecordV3]:
        """Update post-cycle state strictly after cycle scoring with quarantine and switch audits."""
        before_dec = self.get_threshold(state)
        spec = state.spec
        fam = spec.family
        step_next = int(state.step_count) + 1
        onboard_day = int(day) if state.onboarding_start_day is None else int(state.onboarding_start_day)
        onboard_sec = (
            float(start_sec)
            if not math.isfinite(float(state.onboarding_start_sec))
            else float(state.onboarding_start_sec)
        )

        # Causal completed-day tracking: a prior day completes strictly when a later day arrives.
        comp_days = list(state.completed_days)
        last_seen_day = state.extra.get("last_seen_day")
        if last_seen_day is not None and int(day) > int(last_seen_day):
            if int(last_seen_day) not in comp_days:
                comp_days.append(int(last_seen_day))

        score_f = float(cycle_score)
        qual_ok = bool(quality_valid) and math.isfinite(score_f)
        unscorable_event = (not qual_ok) or (bool(before_dec.ready) and (not bool(scorable)) and bool(spec.quarantine_unscorable))
        alarm_event = bool(alarm) and bool(spec.quarantine_alarms)
        switch_event = bool(suspected_switch) and bool(spec.quarantine_suspected_switch)

        fit_scores = list(state.local_fit_scores)
        cal_scores = list(state.local_cal_scores)
        upd_queue = list(state.update_queue)
        boot_queue = list(state.bootstrap_queue)
        local_h0 = float(state.local_h0_threshold)
        local_cal_n = int(state.local_h0_cal_n)
        local_ready = bool(state.local_ready)
        ready_after = bool(state.ready)
        active_mode_after = str(state.active_mode)

        w_win = int(spec.rolling_window_w)
        boot_cap = int(spec.params.get("bootstrap_window_cap", max(200, w_win)))
        snap_on_clean = bool(spec.params.get("snapshot_on_clean_admit", True))

        admitted_upd = False
        admitted_boot = False
        action = "no_update"
        reason = "ok"

        # 1. Update bootstrap queue (independent unquarantined quality-valid history for G1/G2/G3).
        if fam != "G0" and qual_ok:
            boot_queue.append(score_f)
            if boot_cap > 0 and len(boot_queue) > boot_cap:
                boot_queue = boot_queue[-boot_cap:]
            admitted_boot = True

        # 2. Policy-specific post-cycle admission, local modeling, and mode switching.
        if fam == "G0":
            action = "frozen_source_no_update"
            reason = "g0_source_frozen"

        elif fam in ("G1_T0", "G1_T2"):
            if not local_ready:
                if not qual_ok:
                    action = "quarantined_unscorable"
                    reason = "invalid_or_missing_cycle_score"
                elif switch_event:
                    action = "quarantined_switch"
                    reason = "suspected_switch_quarantined"
                elif len(comp_days) < int(spec.local_fit_complete_days):
                    fit_scores.append(score_f)
                    action = "admitted_local_fit"
                    reason = f"collecting_local_fit_days_{len(comp_days)}_of_{spec.local_fit_complete_days}"
                else:
                    cal_scores.append(score_f)
                    thr, n_c, _, suff = calibrate_order_stat_threshold(
                        np.asarray(cal_scores, dtype=np.float64),
                        float(spec.alpha),
                        int(spec.min_cal_rank_n),
                    )
                    local_cal_n = int(n_c)
                    if suff and math.isfinite(thr):
                        local_h0 = float(thr)
                        local_ready = True
                        ready_after = True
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
                    if unscorable_event:
                        action = "quarantined_unscorable"
                        reason = "g1_t0_frozen_unscorable"
                    elif alarm_event:
                        action = "quarantined_alarm"
                        reason = "g1_t0_frozen_alarm"
                    elif switch_event:
                        action = "quarantined_switch"
                        reason = "g1_t0_frozen_switch"
                    else:
                        action = "frozen_local_t0"
                        reason = "g1_t0_frozen"
                else:
                    if unscorable_event:
                        action = "quarantined_unscorable"
                        reason = "quarantined_unscorable"
                    elif alarm_event:
                        action = "quarantined_alarm"
                        reason = "quarantined_alarm"
                    elif switch_event:
                        action = "quarantined_switch"
                        reason = "quarantined_switch"
                    else:
                        upd_queue.append(score_f)
                        if w_win > 0 and len(upd_queue) > w_win:
                            upd_queue = upd_queue[-w_win:]
                        admitted_upd = True
                        action = "admitted_update"
                        reason = f"admitted_t2_queue_n={len(upd_queue)}"

        elif fam == "G2":
            if unscorable_event:
                action = "quarantined_unscorable"
                reason = "quarantined_unscorable"
            elif alarm_event:
                action = "quarantined_alarm"
                reason = "quarantined_alarm"
            elif switch_event:
                action = "quarantined_switch"
                reason = "quarantined_switch"
            elif not state.ready:
                action = "skipped_unready"
                reason = "no_reliable_scale"
            else:
                upd_queue.append(score_f)
                if w_win > 0 and len(upd_queue) > w_win:
                    upd_queue = upd_queue[-w_win:]
                admitted_upd = True
                tgt_floor = float(state.extra.get("target_resolution_floor", 0.0))
                g2_ready, _, _, g2_mode, g2_reason, _, _, _ = self._compute_g2_threshold_parts(
                    spec, state.prior, upd_queue, tgt_floor
                )
                ready_after = g2_ready
                active_mode_after = g2_mode
                action = "switched_to_blended" if (g2_mode == "blended" and state.active_mode != "blended") else "admitted_update"
                reason = g2_reason

        elif fam == "G3":
            # Active quarantined queue (only active when policy is ready to score/detect alarms).
            if unscorable_event:
                upd_reason = "quarantined_unscorable"
            elif alarm_event:
                upd_reason = "quarantined_alarm"
            elif switch_event:
                upd_reason = "quarantined_switch"
            elif not state.ready:
                upd_reason = "waiting_no_prior"
            else:
                upd_queue.append(score_f)
                if w_win > 0 and len(upd_queue) > w_win:
                    upd_queue = upd_queue[-w_win:]
                admitted_upd = True
                upd_reason = f"admitted_update_n={len(upd_queue)}"

            # Independent local initial modeling queue (all quality-valid history; never stalled by source alarms).
            if not local_ready:
                if not qual_ok:
                    action = "quarantined_unscorable"
                    reason = "invalid_or_missing_cycle_score"
                elif switch_event:
                    action = "quarantined_switch"
                    reason = f"{upd_reason}|local_fit_cal_quarantined_switch"
                elif len(comp_days) < int(spec.local_fit_complete_days):
                    fit_scores.append(score_f)
                    action = "admitted_update" if admitted_upd else upd_reason
                    reason = f"{upd_reason}|local_fit_days={len(comp_days)}_of_{spec.local_fit_complete_days}"
                else:
                    cal_scores.append(score_f)
                    thr, n_c, _, suff = calibrate_order_stat_threshold(
                        np.asarray(cal_scores, dtype=np.float64),
                        float(spec.alpha),
                        int(spec.min_cal_rank_n),
                    )
                    local_cal_n = int(n_c)
                    if suff and math.isfinite(thr):
                        local_h0 = float(thr)
                        local_ready = True
                        ready_after = True
                        active_mode_after = "local_t2"
                        seed_mode = str(spec.params.get("g3_local_t2_seed_mode", "keep_quarantined_queue")).strip().lower()
                        if seed_mode == "seed_from_local_cal" and w_win > 0 and len(upd_queue) < w_win:
                            upd_queue = list(cal_scores[-w_win:])
                        action = "switched_to_local_t2"
                        reason = f"switched_between_cycles_to_local_t2_n={n_c}"
                    else:
                        action = "admitted_update" if admitted_upd else upd_reason
                        reason = f"{upd_reason}|local_cal_n={n_c}_of_{spec.min_cal_rank_n}"
                if not local_ready and state.ready and str(spec.params.get("g3_startup_mode", "source_prior")).strip().lower() == "g2_blend":
                    tgt_floor = float(state.extra.get("target_resolution_floor", 0.0))
                    g2_ready, _, _, g2_mode, _, _, _, _ = self._compute_g2_threshold_parts(
                        spec, state.prior, upd_queue, tgt_floor
                    )
                    ready_after = g2_ready
                    active_mode_after = g2_mode
            else:
                action = "admitted_update" if admitted_upd else upd_reason
                reason = upd_reason

        switched_between_cycles = active_mode_after != str(before_dec.active_mode)
        first_sc_seq = state.first_scorable_cycle_seq
        first_sc_el = state.first_scorable_elapsed_s
        if first_sc_seq is None and ready_after:
            first_sc_seq = step_next
            first_sc_el = float(start_sec) - onboard_sec
        first_lr_seq = state.first_local_ready_cycle_seq
        first_lr_el = state.first_local_ready_elapsed_s
        if first_lr_seq is None and local_ready:
            first_lr_seq = step_next
            first_lr_el = float(start_sec) - onboard_sec

        rv_after = self._format_ref_version(spec, active_mode_after, len(upd_queue), local_cal_n, step_next)
        extra_next = dict(state.extra)
        extra_next["last_seen_day"] = int(day)
        extra_next["last_action"] = action

        next_state = AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode=active_mode_after,
            ready=ready_after,
            ref_version=rv_after,
            step_count=step_next,
            onboarding_start_day=onboard_day,
            onboarding_start_sec=onboard_sec,
            completed_days=tuple(comp_days),
            local_fit_scores=tuple(fit_scores),
            local_cal_scores=tuple(cal_scores),
            update_queue=tuple(upd_queue),
            bootstrap_queue=tuple(boot_queue),
            local_h0_threshold=local_h0,
            local_h0_cal_n=local_cal_n,
            local_ready=local_ready,
            first_scorable_cycle_seq=first_sc_seq,
            first_local_ready_cycle_seq=first_lr_seq,
            first_scorable_elapsed_s=first_sc_el,
            first_local_ready_elapsed_s=first_lr_el,
            quarantined_alarm_count=int(state.quarantined_alarm_count) + int(bool(alarm)),
            quarantined_unscorable_count=int(state.quarantined_unscorable_count) + int(not qual_ok or (bool(before_dec.ready) and not bool(scorable))),
            quarantined_switch_count=int(state.quarantined_switch_count) + int(bool(suspected_switch)),
            admitted_count=int(state.admitted_count) + int(admitted_upd),
            last_verified_snapshot=state.last_verified_snapshot,
            extra=extra_next,
        )

        if ready_after and (switched_between_cycles or (snap_on_clean and admitted_upd)):
            next_state.last_verified_snapshot = self._serialize_payload(next_state, include_snapshot=False)

        after_dec = self.get_threshold(next_state)
        boot_div = _compute_bootstrap_divergence(
            boot_queue,
            upd_queue,
            upper_quantile=float(spec.upper_quantile),
            quantile_method=str(spec.quantile_method),
        )
        record = AutoRefUpdateRecordV3(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=spec.policy_id,
            action=action,
            admitted_to_update_queue=admitted_upd,
            admitted_to_bootstrap_queue=admitted_boot,
            switched_between_cycles=switched_between_cycles,
            active_mode_before=before_dec.active_mode,
            active_mode_after=after_dec.active_mode,
            threshold_before=before_dec.threshold,
            threshold_after=after_dec.threshold,
            bootstrap_divergence=boot_div,
            ref_version_after=rv_after,
            reason=reason,
        )
        return next_state, record

    def _serialize_payload(self, state: AutoRefStateV3, *, include_snapshot: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state_key": state.state_key,
            "config_id": state.config_id,
            "spec": _serialize_spec(state.spec),
            "prior": _serialize_prior(state.prior),
            "scenario": state.scenario,
            "active_mode": state.active_mode,
            "ready": bool(state.ready),
            "ref_version": state.ref_version,
            "step_count": int(state.step_count),
            "onboarding_start_day": state.onboarding_start_day,
            "onboarding_start_sec": _json_float(state.onboarding_start_sec),
            "completed_days": list(state.completed_days),
            "local_fit_scores": [_json_float(x) for x in state.local_fit_scores],
            "local_cal_scores": [_json_float(x) for x in state.local_cal_scores],
            "update_queue": [_json_float(x) for x in state.update_queue],
            "bootstrap_queue": [_json_float(x) for x in state.bootstrap_queue],
            "local_h0_threshold": _json_float(state.local_h0_threshold),
            "local_h0_cal_n": int(state.local_h0_cal_n),
            "local_ready": bool(state.local_ready),
            "first_scorable_cycle_seq": state.first_scorable_cycle_seq,
            "first_local_ready_cycle_seq": state.first_local_ready_cycle_seq,
            "first_scorable_elapsed_s": _json_float(state.first_scorable_elapsed_s),
            "first_local_ready_elapsed_s": _json_float(state.first_local_ready_elapsed_s),
            "quarantined_alarm_count": int(state.quarantined_alarm_count),
            "quarantined_unscorable_count": int(state.quarantined_unscorable_count),
            "quarantined_switch_count": int(state.quarantined_switch_count),
            "admitted_count": int(state.admitted_count),
            "extra": dict(state.extra),
        }
        if include_snapshot and state.last_verified_snapshot is not None:
            payload["last_verified_snapshot"] = dict(state.last_verified_snapshot)
        else:
            payload["last_verified_snapshot"] = None
        return payload

    def serialize_state(self, state: AutoRefStateV3) -> dict[str, Any]:
        """Serialize AutoRefStateV3 into a strictly JSON-safe dictionary."""
        return self._serialize_payload(state, include_snapshot=True)

    def deserialize_state(self, payload: Mapping[str, Any]) -> AutoRefStateV3:
        """Restore AutoRefStateV3 from a serialized dictionary."""
        spec = _deserialize_spec(payload["spec"])
        prior = _deserialize_prior(payload.get("prior"))
        raw_snap = payload.get("last_verified_snapshot")
        snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else None
        return AutoRefStateV3(
            state_key=str(payload["state_key"]),
            config_id=str(payload["config_id"]),
            spec=spec,
            prior=prior,
            scenario=str(payload["scenario"]),
            active_mode=str(payload["active_mode"]),
            ready=bool(payload["ready"]),
            ref_version=str(payload["ref_version"]),
            step_count=int(payload["step_count"]),
            onboarding_start_day=payload["onboarding_start_day"],
            onboarding_start_sec=_from_json_float(payload["onboarding_start_sec"]),
            completed_days=tuple(int(d) for d in payload["completed_days"]),
            local_fit_scores=tuple(_from_json_float(x) for x in payload["local_fit_scores"]),
            local_cal_scores=tuple(_from_json_float(x) for x in payload["local_cal_scores"]),
            update_queue=tuple(_from_json_float(x) for x in payload["update_queue"]),
            bootstrap_queue=tuple(_from_json_float(x) for x in payload["bootstrap_queue"]),
            local_h0_threshold=_from_json_float(payload["local_h0_threshold"]),
            local_h0_cal_n=int(payload["local_h0_cal_n"]),
            local_ready=bool(payload["local_ready"]),
            first_scorable_cycle_seq=payload["first_scorable_cycle_seq"],
            first_local_ready_cycle_seq=payload["first_local_ready_cycle_seq"],
            first_scorable_elapsed_s=_from_json_float(payload["first_scorable_elapsed_s"]),
            first_local_ready_elapsed_s=_from_json_float(payload["first_local_ready_elapsed_s"]),
            quarantined_alarm_count=int(payload["quarantined_alarm_count"]),
            quarantined_unscorable_count=int(payload["quarantined_unscorable_count"]),
            quarantined_switch_count=int(payload["quarantined_switch_count"]),
            admitted_count=int(payload["admitted_count"]),
            last_verified_snapshot=snap,
            extra=dict(payload.get("extra", {})),
        )

    def rollback_to_last_verified(
        self,
        state: AutoRefStateV3,
        *,
        reason: str = "rollback",
    ) -> AutoRefStateV3:
        """Restore the last verified snapshot or revert to explicit unready waiting state."""
        if state.last_verified_snapshot is not None:
            restored = self.deserialize_state(state.last_verified_snapshot)
            if restored.prior is None and state.prior is not None:
                restored.prior = state.prior
            restored.last_verified_snapshot = dict(state.last_verified_snapshot)
            restored.extra = dict(restored.extra)
            restored.extra["rollback_reason"] = str(reason)
            restored.extra["rollback_count"] = int(restored.extra.get("rollback_count", 0)) + 1
            if not restored.ref_version.endswith("|rollback"):
                restored.ref_version = f"{restored.ref_version}|rollback"
            return restored

        # Never treat an unverified or unready state as normal after power loss.
        return AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode="waiting",
            ready=False,
            ref_version=f"{INTERFACE_VERSION_V3}|{state.spec.policy_id}|waiting_after_rollback",
            step_count=int(state.step_count),
            onboarding_start_day=state.onboarding_start_day,
            onboarding_start_sec=state.onboarding_start_sec,
            extra={"rollback_reason": str(reason), "rollback_count": 1},
        )


def make_auto_reference_policy(cfg: Mapping[str, Any] | Path | str | None = None) -> V3AutoReferencePolicy:
    """Factory entrypoint returning the frozen AutoReferencePolicyV3 implementation."""
    return V3AutoReferencePolicy(cfg=cfg)


# ---------------------------------------------------------------------------
# Group A Integration & Diagnostic Helpers (Strictly Label-Free)
# ---------------------------------------------------------------------------


def _assert_input_label_free(inp: TransferInputV3, name: str) -> None:
    bad_cyc = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(inp.cycles.columns)
    if bad_cyc:
        raise ValueError(f"{name}.cycles contains forbidden label columns: {sorted(bad_cyc)}")
    if inp.observations is not None:
        bad_obs = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(inp.observations.columns)
        if bad_obs:
            raise ValueError(f"{name}.observations contains forbidden label columns: {sorted(bad_obs)}")


def build_source_reference_summary_v3(
    fit_input: TransferInputV3,
    cal_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_config: RouteConfigSpec,
    *,
    min_resolution_floor: float = 0.05,
    seed: int = 42,
) -> SourceReferenceSummaryV3:
    """Build a label-free SourceReferenceSummaryV3 strictly from one source's day < 6 inputs."""
    _assert_input_label_free(fit_input, "fit_input")
    _assert_input_label_free(cal_input, "cal_input")
    fit_res = scorer.fit(fit_input, scorer_config, seed=seed)
    fit_df = scorer.score(fit_input, fit_res)
    cal_df = scorer.score(cal_input, fit_res)
    fit_max, _ = compute_whole_cycle_max_scores_v3(fit_df, fit_input)
    cal_max, _ = compute_whole_cycle_max_scores_v3(cal_df, cal_input)
    res_floor = estimate_measurement_resolution(fit_max, min_floor=float(min_resolution_floor))
    fit_days_u = int(np.unique(fit_input.cycles["day"].to_numpy(dtype=np.int64)).size) if fit_input.n_cycles else 0
    cal_days_u = int(np.unique(cal_input.cycles["day"].to_numpy(dtype=np.int64)).size) if cal_input.n_cycles else 0
    return SourceReferenceSummaryV3(
        source_key=fit_input.state_key,
        fit_scores=fit_max,
        cal_scores=cal_max,
        fit_resolution_floor=res_floor,
        fit_days=fit_days_u,
        cal_days=cal_days_u,
    )


def build_target_history_seed_v3(
    fit_input: TransferInputV3,
    cal_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_config: RouteConfigSpec,
    *,
    min_resolution_floor: float = 0.05,
    seed: int = 42,
) -> TargetHistorySeedV3:
    """Build a label-free TargetHistorySeedV3 for Scenario H strictly from target day < 6 inputs."""
    _assert_input_label_free(fit_input, "fit_input")
    _assert_input_label_free(cal_input, "cal_input")
    fit_res = scorer.fit(fit_input, scorer_config, seed=seed)
    fit_df = scorer.score(fit_input, fit_res)
    cal_df = scorer.score(cal_input, fit_res)
    fit_max, _ = compute_whole_cycle_max_scores_v3(fit_df, fit_input)
    cal_max, _ = compute_whole_cycle_max_scores_v3(cal_df, cal_input)
    res_floor = estimate_measurement_resolution(fit_max, min_floor=float(min_resolution_floor))
    return TargetHistorySeedV3(
        fit_scores=fit_max,
        cal_scores=cal_max,
        fit_days=fit_input.cycles["day"].to_numpy(dtype=np.int64),
        cal_days=cal_input.cycles["day"].to_numpy(dtype=np.int64),
        fit_resolution_floor=res_floor,
    )


def fit_single_source_g0_priors(
    source_summaries: Sequence[SourceReferenceSummaryV3],
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3 | None = None,
) -> dict[str, SourcePriorV3]:
    """Fit individual single-source G0 priors for negative-transfer diagnostic comparison."""
    use_spec = spec if spec is not None else next(s for s in policy.list_specs() if s.family == "G0")
    return {
        str(src.source_key): policy.fit_source_prior([src], use_spec)
        for src in source_summaries
    }


def _replay_raw_stream(
    state_key: str,
    config_id: str,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    *,
    prior: SourcePriorV3 | None,
    target_history: TargetHistorySeedV3 | None,
    scenario: str,
    cycle_idx: np.ndarray,
    days: np.ndarray,
    starts: np.ndarray,
    scores: np.ndarray,
    scorable: np.ndarray,
) -> dict[str, Any]:
    state = policy.init_target_state(
        state_key,
        config_id,
        spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
    )
    m = len(cycle_idx)
    thr = np.full(m, np.nan, dtype=np.float64)
    ready = np.zeros(m, dtype=bool)
    alarm = np.zeros(m, dtype=bool)
    adm_upd = np.zeros(m, dtype=bool)
    adm_boot = np.zeros(m, dtype=bool)
    bdiv = np.full(m, np.nan, dtype=np.float64)
    modes = np.empty(m, dtype=object)

    for i in range(m):
        dec = policy.get_threshold(state)
        thr_i = float(dec.threshold)
        rd_i = bool(dec.ready and math.isfinite(thr_i))
        qual_ok = bool(scorable[i] and math.isfinite(float(scores[i])))
        eff_sc = bool(rd_i and qual_ok)
        al_i = bool(eff_sc and float(scores[i]) > thr_i)

        thr[i] = thr_i
        ready[i] = rd_i
        alarm[i] = al_i
        modes[i] = dec.active_mode

        state, rec = policy.update_after_cycle(
            state,
            cycle_idx=int(cycle_idx[i]),
            day=int(days[i]),
            start_sec=float(starts[i]),
            cycle_score=float(scores[i]),
            scorable=eff_sc,
            alarm=al_i,
            quality_valid=qual_ok,
            suspected_switch=False,
        )
        adm_upd[i] = bool(rec.admitted_to_update_queue)
        adm_boot[i] = bool(rec.admitted_to_bootstrap_queue)
        bdiv[i] = float(rec.bootstrap_divergence)

    return {
        "thresholds": thr,
        "ready": ready,
        "alarm": alarm,
        "admitted_update": adm_upd,
        "admitted_bootstrap": adm_boot,
        "bootstrap_divergence": bdiv,
        "modes": modes,
        "final_state": state,
    }


def run_auto_ref_stress_suite_v3(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    specs: Sequence[AutoRefSpecV3] | None = None,
    *,
    prior: SourcePriorV3 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    cfg: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run Group B label-free stress suite: early 20-cycle burst injection, top-k cal removal, LODO."""
    _assert_input_label_free(eval_input, "eval_input")
    use_cfg = load_auto_reference_v3_config(cfg)
    scfg = use_cfg["stress_tests"]
    use_specs = list(specs) if specs is not None else policy.list_specs()

    fit_res = scorer.fit(eval_input, scorer_cfg, seed=seed)
    eval_scores = scorer.score(eval_input, fit_res)
    raw_max, raw_sc = compute_whole_cycle_max_scores_v3(eval_scores, eval_input)

    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    n = eval_input.n_cycles

    bursts = [int(b) for b in scfg.get("inject_bursts", [1, 5, 6]) if int(b) > 0]
    win_cycles = int(scfg.get("inject_window_cycles", 20))
    cfg_pos = int(scfg.get("inject_position", 5))
    inj_floor = float(scfg.get("inject_score_c", 40.9))
    inj_mult = float(scfg.get("inject_multiplier", 5.0))
    rec_atol = float(scfg.get("recovery_atol", 1.0e-9))

    inj_rows: list[dict[str, Any]] = []
    if n > 0:
        fin_raw = raw_max[np.isfinite(raw_max)]
        base_scale = float(np.quantile(fin_raw, 0.99)) if fin_raw.size else 1.0
        if prior is not None and math.isfinite(float(prior.prior_raw_threshold)):
            base_scale = max(base_scale, float(prior.prior_raw_threshold))
        inj_val = max(inj_floor, inj_mult * max(base_scale, 1.0))
        pos = min(max(0, cfg_pos), max(0, min(win_cycles, n) - 1))

        stream_hist = target_history if str(scenario).strip().upper() == "H" else None
        for sp in use_specs:
            base_run = _replay_raw_stream(
                eval_input.state_key,
                scorer_cfg.config_id,
                policy,
                sp,
                prior=prior,
                target_history=stream_hist,
                scenario=scenario,
                cycle_idx=cids,
                days=days,
                starts=starts,
                scores=raw_max,
                scorable=raw_sc,
            )
            base_thr = base_run["thresholds"]
            base_al = base_run["alarm"]
            base_h0 = float(base_run["final_state"].local_h0_threshold)

            for b_len in [0] + bursts:
                if b_len == 0:
                    run = base_run
                    real_mask = np.ones(n, dtype=bool)
                    eff_pos = pos
                else:
                    eff_pos = min(pos, max(0, min(win_cycles, n) - b_len)) if win_cycles >= b_len else pos
                    comb_cids = np.concatenate([cids[:eff_pos], np.array([-100000 - j for j in range(b_len)], dtype=np.int64), cids[eff_pos:]])
                    comb_days = np.concatenate([days[:eff_pos], np.full(b_len, int(days[eff_pos]), dtype=np.int64), days[eff_pos:]])
                    comb_starts = np.concatenate([starts[:eff_pos], np.full(b_len, float(starts[eff_pos]), dtype=np.float64), starts[eff_pos:]])
                    comb_scores = np.concatenate([raw_max[:eff_pos], np.full(b_len, inj_val, dtype=np.float64), raw_max[eff_pos:]])
                    comb_sc = np.concatenate([raw_sc[:eff_pos], np.ones(b_len, dtype=bool), raw_sc[eff_pos:]])
                    real_mask = np.concatenate([np.ones(eff_pos, dtype=bool), np.zeros(b_len, dtype=bool), np.ones(n - eff_pos, dtype=bool)])
                    run = _replay_raw_stream(
                        eval_input.state_key,
                        scorer_cfg.config_id,
                        policy,
                        sp,
                        prior=prior,
                        target_history=stream_hist,
                        scenario=scenario,
                        cycle_idx=comb_cids,
                        days=comb_days,
                        starts=comb_starts,
                        scores=comb_scores,
                        scorable=comb_sc,
                    )

                inj_mask = ~real_mask
                real_thr = run["thresholds"][real_mask]
                real_al = run["alarm"][real_mask]
                inj_h0 = float(run["final_state"].local_h0_threshold)

                adm_u = int(np.sum(run["admitted_update"][inj_mask])) if b_len > 0 else 0
                adm_b = int(np.sum(run["admitted_bootstrap"][inj_mask])) if b_len > 0 else 0
                post_thr = real_thr[eff_pos:]
                post_base_thr = base_thr[eff_pos:]
                post_al = real_al[eff_pos:]
                post_base_al = base_al[eff_pos:]
                both_fin = np.isfinite(post_thr) & np.isfinite(post_base_thr)
                max_lift = float(np.max(post_thr[both_fin] - post_base_thr[both_fin])) if np.any(both_fin) else (0.0 if b_len == 0 else float("nan"))
                blocked_orig = int(np.sum(post_base_al & (~post_al)))

                both_nan = (~np.isfinite(post_thr)) & (~np.isfinite(post_base_thr))
                same = both_nan | (both_fin & (np.abs(post_thr - post_base_thr) <= rec_atol))
                div_pos = np.flatnonzero(~same)
                if b_len == 0 or div_pos.size == 0:
                    rec_ok, rec_cycles = True, 0
                elif int(div_pos[-1]) + 1 < len(post_thr):
                    rec_ok, rec_cycles = True, int(div_pos[-1]) + 1
                else:
                    rec_ok, rec_cycles = False, -1

                fin_div = run["bootstrap_divergence"][np.isfinite(run["bootstrap_divergence"])]
                inj_rows.append(
                    {
                        "state_key": eval_input.state_key,
                        "policy_id": sp.policy_id,
                        "config_id": scorer_cfg.config_id,
                        "scenario": scenario,
                        "burst_len": b_len,
                        "is_synthetic_injection": bool(b_len > 0),
                        "inject_pos": eff_pos,
                        "admitted_update_n": adm_u,
                        "admitted_bootstrap_n": adm_b,
                        "update_contamination_rate": round(adm_u / float(b_len), 4) if b_len > 0 else 0.0,
                        "bootstrap_contamination_rate": round(adm_b / float(b_len), 4) if b_len > 0 else 0.0,
                        "max_threshold_lift": round(max_lift, 6) if math.isfinite(max_lift) else float("nan"),
                        "blocked_original_alarms_n": blocked_orig,
                        "recovered_within_eval": rec_ok,
                        "recovery_cycles": rec_cycles,
                        "local_h0_lift": round(inj_h0 - base_h0, 6) if (math.isfinite(inj_h0) and math.isfinite(base_h0)) else float("nan"),
                        "max_bootstrap_divergence": round(float(np.max(fin_div)), 6) if fin_div.size else float("nan"),
                    }
                )

    cal_rows: list[dict[str, Any]] = []
    if target_history is not None:
        cal_arr = np.asarray(target_history.cal_scores, dtype=np.float64)
        cal_days = np.asarray(target_history.cal_days, dtype=np.int64)
        fin_pos = np.flatnonzero(np.isfinite(cal_arr))
        sort_order = fin_pos[np.lexsort((fin_pos, cal_arr[fin_pos]))] if fin_pos.size else np.empty(0, dtype=np.int64)
        g1_t0 = next(
            (s for s in use_specs if s.family == "G1_T0"),
            next((s for s in policy.list_specs() if s.family == "G1_T0"), use_specs[0]),
        )

        for k_raw in scfg.get("remove_top_k", [0, 1, 2, 3]):
            k = max(0, int(k_raw))
            drop_n = min(k, int(sort_order.size))
            keep = np.ones(len(cal_arr), dtype=bool)
            if drop_n > 0:
                keep[sort_order[-drop_n:]] = False
            sub_hist = TargetHistorySeedV3(
                fit_scores=target_history.fit_scores,
                cal_scores=cal_arr[keep],
                fit_days=target_history.fit_days,
                cal_days=cal_days[keep] if cal_days.size == cal_arr.size else cal_days,
                fit_resolution_floor=target_history.fit_resolution_floor,
            )
            st_k = policy.init_target_state(
                eval_input.state_key, scorer_cfg.config_id, g1_t0, prior=prior, target_history=sub_hist, scenario="H"
            )
            dec_k = policy.get_threshold(st_k)
            cal_rows.append(
                {
                    "stress_type": "remove_top_cal",
                    "case": str(k),
                    "policy_id": g1_t0.policy_id,
                    "ready": dec_k.ready,
                    "local_cal_n": dec_k.local_cal_n,
                    "threshold": dec_k.threshold,
                    "status": dec_k.status,
                }
            )

        if bool(scfg.get("leave_one_cal_day_out", True)) and cal_days.size == cal_arr.size:
            for d_drop in [None] + sorted(int(d) for d in np.unique(cal_days).tolist()):
                keep = np.ones(len(cal_arr), dtype=bool) if d_drop is None else (cal_days != d_drop)
                sub_hist = TargetHistorySeedV3(
                    fit_scores=target_history.fit_scores,
                    cal_scores=cal_arr[keep],
                    fit_days=target_history.fit_days,
                    cal_days=cal_days[keep],
                    fit_resolution_floor=target_history.fit_resolution_floor,
                )
                st_d = policy.init_target_state(
                    eval_input.state_key, scorer_cfg.config_id, g1_t0, prior=prior, target_history=sub_hist, scenario="H"
                )
                dec_d = policy.get_threshold(st_d)
                cal_rows.append(
                    {
                        "stress_type": "leave_one_cal_day_out",
                        "case": "none" if d_drop is None else str(d_drop),
                        "policy_id": g1_t0.policy_id,
                        "ready": dec_d.ready,
                        "local_cal_n": dec_d.local_cal_n,
                        "threshold": dec_d.threshold,
                        "status": dec_d.status,
                    }
                )

    return {
        "pollution_injection": pd.DataFrame(inj_rows),
        "calibration_sensitivity": pd.DataFrame(cal_rows),
    }


__all__ = [
    "DEFAULT_AUTO_REFERENCE_CONFIG_PATH",
    "DEFAULT_AUTO_REFERENCE_V3_CONFIG",
    "VALID_G_FAMILIES_V3",
    "V3AutoReferencePolicy",
    "build_g_policy_specs",
    "build_source_reference_summary_v3",
    "build_target_history_seed_v3",
    "fit_single_source_g0_priors",
    "load_auto_reference_v3_config",
    "make_auto_reference_policy",
    "run_auto_ref_stress_suite_v3",
]
