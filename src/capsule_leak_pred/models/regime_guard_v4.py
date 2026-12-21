"""Round 4 (v4) Group D two-channel regime guard & delayed-feedback state machine.

Implements :class:`capsule_leak_pred.evaluation.transfer_v4.RegimeGuardV4` and factory
:func:`make_regime_guard_v4` for Phase 4/5 transition hardening across six scenarios:
1. Stop-restart warmup observation (reuse pre-stop snapshot; local reject if out of bounds).
2. Known regime recall (match verified snapshot; freeze & local reject on version mismatch/deviation).
3. Unknown regime switch (freeze old snapshot, shadow-only candidate, never mask leak alarms).
4. New machine cold start (shadow candidate / verified fallback; never count-promote; reject if no fallback).
5. Acquisition or identity change (immediate freeze of updates/promotion, local reject suspect channel, preserve unrelated verified path).
6. Switch with leak & delayed feedback (score-first, admit strictly after causal feedback arrival, next-cycle effective, immediate rollback on contamination).

Design & Isolation Guarantees
-----------------------------
1. Unidirectional dependency: imports shared contracts only from
   ``capsule_leak_pred.evaluation.transfer_v4`` and standard scientific libraries.
   Never imports Group B (``reference_v4``) or Group C (``weak_leak_v4``) modules.
2. Strictly label-free & machine-ID-free: never reads target quality labels or branches on
   machine identifiers.
3. Strict two-channel separation: ``regime_prompt`` depends strictly on pre-exhaust metadata,
   channel quality, and causal pre-exhaust steady measurements; it never reads post-exhaust
   leak scores, and regime-switch prompts never suppress leak alarms.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from capsule_leak_pred.evaluation.transfer_v4 import (
    INTERFACE_VERSION_V4,
    R1_STEADY_CHANNEL_COLS_V4,
    REGIME_PROMPT_VALUES_V4,
    SEGMENT_TAG_VALUES_V4,
    FeedbackEventV4,
    RegimeFeedbackUpdateRecordV4,
    RegimeGuardDecisionV4,
    RegimeGuardStateV4,
    RegimeGuardV4,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_REGIME_STRESS_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "regime_stress_v4.yaml"
)

DEFAULT_REGIME_STRESS_V4_CONFIG: dict[str, Any] = {
    "version": 4,
    "study": "reference_weak_leak_v4",
    "interface_version": INTERFACE_VERSION_V4,
    "seed": 42,
    "guard": {
        "long_stop_gap_s": 1800.0,
        "warmup_window_cycles": 2,
        "known_recall_window_cycles": 2,
        "warmup_out_of_bounds_z": 6.0,
        "known_regime_deviation_z": 5.0,
        "unknown_shift_z": 5.0,
        "unknown_shift_min_channels": 2,
        "min_channel_baseline_n": 10,
        "iqr_to_sigma_divisor": 1.349,
        "resolution_min_floor": 0.05,
        "warmup_temp_scale_floor_c": 1.0,
        "warmup_press_scale_floor_bar": 0.5,
        "warmup_dur_scale_floor_s": 5.0,
        "allow_count_only_promotion": False,
        "require_independent_calibration_for_promotion": True,
        "min_confirmed_feedback_for_candidate_shadow": 20,
        "sticky_freeze_on_acquisition_anomaly": True,
        "auto_rollback_on_contamination": True,
        "min_feedback_threshold_update_n": 199,
        "feedback_threshold_alpha": 0.005,
        "unknown_tokens": ["", "UNKNOWN", "NA", "N/A", "NONE", "NULL", "NAN"],
        "steady_channels": list(R1_STEADY_CHANNEL_COLS_V4) + ["pressure_setpoint_bar"],
        "core_steady_channels": [
            "p0_init_temp_c",
            "p1_plateau_pressure_bar",
            "p3b_hold_pressure_bar",
            "p3b_pre_temp_at_t0_c",
        ],
    },
    "stress_suite": {
        "scenarios": [
            "S1_stop_restart",
            "S2_known_regime_return",
            "S3_unknown_regime_switch",
            "S4_new_machine_cold_start",
            "S5_acquisition_change",
            "S6_switch_with_leak",
        ],
        "burst_lengths": [1, 5, 6],
        "feedback_delay_days": 7.0,
        "effective_next_cycle": True,
        "two_channel_strict_isolation": True,
        "separate_observed_vs_simulated": True,
        "real_shift_calendar_verified": False,
        "inject_score_floor": 40.9,
        "inject_score_multiplier": 5.0,
        "cold_start_count_probe_cycles": 505,
        "coverage_drop_tol": 1.0e-9,
        "threshold_iqr_multiplier": 5.0,
        "threshold_scale_floor": 0.35,
        "alpha": 0.005,
        "min_cal_rank_n": 199,
        "synthetic_precalibration": {
            "n_scores": 199,
            "seed": 42,
            "score_center": 1.0,
            "score_scale": 0.25,
        },
        "known_regime_threshold_multiplier": 1.5,
    },
}


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_regime_stress_v4_config(cfg: Mapping[str, Any] | Path | str | None = None) -> dict[str, Any]:
    """Load regime_stress_v4 configuration merged safely over externalized defaults."""
    base = _deep_merge_dicts(DEFAULT_REGIME_STRESS_V4_CONFIG, {})
    if DEFAULT_REGIME_STRESS_CONFIG_PATH.exists():
        disk_raw = yaml.safe_load(DEFAULT_REGIME_STRESS_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        if isinstance(disk_raw, Mapping):
            base = _deep_merge_dicts(base, disk_raw)

    if cfg is None:
        return base
    if isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        raw = loaded
    elif isinstance(cfg, Mapping):
        raw = cfg
    else:
        raise TypeError(f"Unsupported cfg type for regime_guard_v4: {type(cfg).__name__}")

    merged = _deep_merge_dicts(base, raw)
    if isinstance(raw.get("regime_stress_v4"), Mapping):
        rv4 = raw["regime_stress_v4"]
        ss = dict(merged["stress_suite"])
        if "scenarios_6way" in rv4:
            ss["scenarios"] = list(rv4["scenarios_6way"])
        if "stress_inject_bursts" in rv4:
            ss["burst_lengths"] = list(rv4["stress_inject_bursts"])
        if "feedback_delay_days" in rv4:
            ss["feedback_delay_days"] = float(rv4["feedback_delay_days"])
        if "effective_next_cycle" in rv4:
            ss["effective_next_cycle"] = bool(rv4["effective_next_cycle"])
        if "two_channel_strict_isolation" in rv4:
            ss["two_channel_strict_isolation"] = bool(rv4["two_channel_strict_isolation"])
        merged["stress_suite"] = ss
    return merged


def _json_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _from_json_float(val: Any) -> float:
    if val is None:
        return float("nan")
    f = float(val)
    return f if math.isfinite(f) else float("nan")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    return str(val).strip()


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return _json_float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _normalize_snapshot(
    snap: Mapping[str, Any] | None,
    *,
    default_id: str,
    default_verified: bool,
    default_accept_time: float,
) -> dict[str, Any]:
    raw = dict(snap) if snap is not None else {}
    snap_id = _clean_str(raw.get("snapshot_id")) or str(default_id)
    recipe_id = _clean_str(raw.get("recipe_id"))
    acq_ver = _clean_str(raw.get("acquisition_version"))
    verified = bool(raw.get("verified", default_verified))
    acc_raw = raw.get("ref_accept_time", default_accept_time)
    acc_f = _from_json_float(acc_raw)
    if not verified and not math.isfinite(acc_f):
        acc_f = float("nan")
    elif verified and acc_raw is None:
        acc_f = float(default_accept_time)

    ref_ver = _clean_str(raw.get("ref_version")) or f"{INTERFACE_VERSION_V4}|guard|{snap_id}"
    center_raw = raw.get("channel_center", {})
    scale_raw = raw.get("channel_scale", {})
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    if isinstance(center_raw, Mapping):
        for k, v in center_raw.items():
            vf = _from_json_float(v)
            if math.isfinite(vf):
                centers[str(k)] = vf
    if isinstance(scale_raw, Mapping):
        for k, v in scale_raw.items():
            vf = _from_json_float(v)
            if math.isfinite(vf) and vf > 0.0:
                scales[str(k)] = vf

    out = {
        "snapshot_id": snap_id,
        "recipe_id": recipe_id,
        "acquisition_version": acq_ver,
        "threshold": _json_float(raw.get("threshold")),
        "ref_accept_time": _json_float(acc_f),
        "ref_version": ref_ver,
        "verified": verified,
        "has_verified_fallback": bool(raw.get("has_verified_fallback", True)),
        "independent_calibration_verified": bool(raw.get("independent_calibration_verified", False)),
        "channel_center": centers,
        "channel_scale": scales,
        "score_center": _json_float(raw.get("score_center")),
        "score_scale": _json_float(raw.get("score_scale")),
        "admitted_count": int(raw.get("admitted_count", 0)),
    }
    return _to_json_safe(out)


def _channel_physical_floor(
    ch: str,
    res_floor: float,
    *,
    temp_floor: float = 1.0,
    press_floor: float = 0.5,
    dur_floor: float = 5.0,
) -> float:
    low = ch.lower()
    if "temp" in low or "slope" in low:
        return max(float(res_floor), float(temp_floor))
    if "press" in low or "setpoint" in low:
        return max(float(res_floor), float(press_floor))
    if "dur" in low:
        return max(float(res_floor), float(dur_floor))
    return float(res_floor)


def _compute_channel_deviations(
    channels: Mapping[str, float],
    centers: Mapping[str, Any],
    scales: Mapping[str, Any],
    *,
    channel_names: Sequence[str],
    res_floor: float,
    temp_floor: float = 1.0,
    press_floor: float = 0.5,
    dur_floor: float = 5.0,
) -> tuple[float, int, tuple[str, ...]]:
    """Compute max standardized absolute deviation across baseline pre-exhaust channels."""
    max_z = 0.0
    shifted: list[str] = []
    compared = 0
    for ch in channel_names:
        if ch not in channels or ch not in centers or ch not in scales:
            continue
        val = _from_json_float(channels.get(ch))
        ctr = _from_json_float(centers.get(ch))
        scl = _from_json_float(scales.get(ch))
        if not (math.isfinite(val) and math.isfinite(ctr) and math.isfinite(scl) and scl > 0.0):
            continue
        compared += 1
        phys_floor = _channel_physical_floor(
            ch,
            res_floor,
            temp_floor=temp_floor,
            press_floor=press_floor,
            dur_floor=dur_floor,
        )
        eff_scl = max(scl, phys_floor)
        z = abs(val - ctr) / eff_scl
        if z > max_z:
            max_z = z
        if z > 4.0:
            shifted.append(str(ch))
    return float(max_z), int(compared), tuple(shifted)


def _feedback_order_stat_threshold(
    scores: Sequence[float], *, alpha: float, min_cal_n: int
) -> float:
    """Return a finite-sample threshold only when independent feedback has enough rank support."""
    finite = np.asarray([float(x) for x in scores if math.isfinite(_from_json_float(x))], dtype=np.float64)
    n_cal = int(finite.size)
    rank = int(math.ceil((1.0 - float(alpha)) * (n_cal + 1)))
    if n_cal < int(min_cal_n) or n_cal == 0 or rank > n_cal:
        return float("nan")
    return float(np.sort(finite)[rank - 1])


class RegimeGuardV4Impl:
    """Two-channel regime prompt & delayed-feedback snapshot guard implementing RegimeGuardV4."""

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        self._cfg: dict[str, Any] = load_regime_stress_v4_config(cfg)
        gcfg = self._cfg["guard"]
        self._unknown_tokens: frozenset[str] = frozenset(
            str(t).strip().upper() for t in gcfg.get("unknown_tokens", [])
        )
        self._nonempty_unknown_tokens: frozenset[str] = frozenset(
            t for t in self._unknown_tokens if t != ""
        )

    @property
    def config(self) -> dict[str, Any]:
        return copy.deepcopy(self._cfg)

    def _lookup_known_snapshot(
        self,
        known_snapshots: Mapping[str, dict[str, Any]],
        recipe_id: str,
        snapshot_id: str = "",
    ) -> dict[str, Any] | None:
        if snapshot_id and snapshot_id in known_snapshots:
            return known_snapshots[snapshot_id]
        if recipe_id and recipe_id in known_snapshots:
            return known_snapshots[recipe_id]
        if recipe_id:
            for snap in known_snapshots.values():
                if _clean_str(snap.get("recipe_id")) == recipe_id:
                    return snap
        if snapshot_id:
            for snap in known_snapshots.values():
                if _clean_str(snap.get("snapshot_id")) == snapshot_id:
                    return snap
        return None

    def init_guard_state(
        self,
        state_key: str,
        *,
        initial_snapshot: Mapping[str, Any] | None = None,
        known_regime_snapshots: Mapping[str, Mapping[str, Any]] | None = None,
        scenario_hint: str = "normal",
    ) -> RegimeGuardStateV4:
        """Initialize isolated per-machine guard state with verified snapshot & delayed buffer."""
        hint = str(scenario_hint).strip().lower()
        cold_hints = {
            "cold_start",
            "cold_start_new_machine",
            "s4_new_machine_cold_start",
            "cold_start_no_fallback",
        }
        is_cold = hint in cold_hints or (
            initial_snapshot is not None and not bool(initial_snapshot.get("verified", True))
        )
        has_fallback = False if hint == "cold_start_no_fallback" else True
        if initial_snapshot is not None and "has_verified_fallback" in initial_snapshot:
            has_fallback = bool(initial_snapshot["has_verified_fallback"])

        norm_init = _normalize_snapshot(
            initial_snapshot,
            default_id="cold_start_shadow" if is_cold else "verified_init_v1",
            default_verified=not is_cold,
            default_accept_time=float("nan") if is_cold else 0.0,
        )

        known_norm: dict[str, dict[str, Any]] = {}
        if known_regime_snapshots:
            for k, snap in known_regime_snapshots.items():
                ns = _normalize_snapshot(
                    snap,
                    default_id=str(k),
                    default_verified=True,
                    default_accept_time=0.0,
                )
                known_norm[str(k)] = ns

        init_rec = _clean_str(norm_init.get("recipe_id"))
        if norm_init["verified"] and init_rec and init_rec not in known_norm:
            known_norm[init_rec] = copy.deepcopy(norm_init)

        ref_acc = _from_json_float(norm_init.get("ref_accept_time"))
        extra: dict[str, Any] = {
            "scenario_hint": str(scenario_hint),
            "active_recipe_id": init_rec,
            "active_acquisition_version": _clean_str(norm_init.get("acquisition_version")),
            "verified_acquisition_version": (
                _clean_str(norm_init.get("acquisition_version")) if norm_init["verified"] else ""
            ),
            "cold_start_unverified": bool(is_cold),
            "has_verified_fallback": bool(has_fallback),
            "independent_calibration_verified": bool(
                norm_init.get("independent_calibration_verified", False)
            ),
            "last_start_sec": None,
            "warmup_remaining": 0,
            "recall_remaining": 0,
            "acquisition_freeze_sticky": False,
            "contamination_detected": False,
            "channel_center": dict(norm_init.get("channel_center", {})),
            "channel_scale": dict(norm_init.get("channel_scale", {})),
            "channel_history": {},
            "score_history": [],
            "score_center": norm_init.get("score_center"),
            "score_scale": norm_init.get("score_scale"),
            "alarm_threshold": norm_init.get("threshold"),
            "candidate_shadow_buffer": [],
            "audit_log": [],
            "rejected_after_admission": [],
            "verified_snapshot_history": (
                [copy.deepcopy(norm_init)] if bool(norm_init.get("verified", False)) else []
            ),
        }
        return RegimeGuardStateV4(
            state_key=str(state_key),
            active_snapshot_id=str(norm_init["snapshot_id"]),
            ref_version=str(norm_init["ref_version"]),
            ref_accept_time=ref_acc,
            freeze_updates=False,
            shadow_only=True,
            step_count=0,
            known_snapshots=known_norm,
            pending_feedback_buffer={},
            admitted_feedback_cycles=(),
            quarantined_cycles=(),
            rollback_count=0,
            last_verified_snapshot=copy.deepcopy(norm_init) if norm_init["verified"] else None,
            extra=extra,
        )

    def _build_decision(
        self,
        state: RegimeGuardStateV4,
        cycle_idx: int,
        *,
        regime_prompt: str,
        segment_tag: str,
        active_snapshot_id: str | None = None,
        ref_version: str | None = None,
        ref_accept_time: float | None = None,
        allow_snapshot_write: bool,
        allow_candidate_promotion: bool,
        freeze_updates: bool,
        shadow_only: bool,
        suspect_channels: tuple[str, ...] = (),
        local_reject_applied: bool = False,
        rollback_recommended: bool = False,
        alarm_threshold: float | None = None,
        reason: str = "normal",
    ) -> RegimeGuardDecisionV4:
        if regime_prompt not in REGIME_PROMPT_VALUES_V4:
            raise ValueError(f"Invalid regime_prompt {regime_prompt!r}")
        if segment_tag not in SEGMENT_TAG_VALUES_V4:
            raise ValueError(f"Invalid segment_tag {segment_tag!r}")
        acc_val = state.ref_accept_time if ref_accept_time is None else float(ref_accept_time)
        return RegimeGuardDecisionV4(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            regime_prompt=str(regime_prompt),
            segment_tag=str(segment_tag),
            active_snapshot_id=state.active_snapshot_id if active_snapshot_id is None else str(active_snapshot_id),
            ref_version=state.ref_version if ref_version is None else str(ref_version),
            ref_accept_time=acc_val,
            allow_snapshot_write=bool(allow_snapshot_write),
            allow_candidate_promotion=bool(allow_candidate_promotion),
            freeze_updates=bool(freeze_updates),
            shadow_only=bool(shadow_only),
            suspect_channels=tuple(str(c) for c in suspect_channels),
            local_reject_applied=bool(local_reject_applied),
            rollback_recommended=bool(rollback_recommended),
            reason=str(reason),
            alarm_threshold=(
                _from_json_float(state.extra.get("alarm_threshold"))
                if alarm_threshold is None
                else _from_json_float(alarm_threshold)
            ),
        )

    def assess_pre_exhaust_cycle(
        self,
        state: RegimeGuardStateV4,
        cycle_meta: Mapping[str, Any],
        pre_exhaust_channels: Mapping[str, float],
        quality_flags: Mapping[str, bool],
        pre_exhaust_meta: Mapping[str, Any],
    ) -> RegimeGuardDecisionV4:
        """Emit pre-scoring regime prompt and snapshot write gate strictly without reading labels or post-exhaust scores."""
        gcfg = self._cfg["guard"]
        cid = int(cycle_meta.get("cycle_idx", pre_exhaust_meta.get("cycle_idx", 0)))
        start_sec = float(cycle_meta.get("start_sec", pre_exhaust_meta.get("start_sec", 0.0)))

        # 0. Verify causal snapshot clock before anything else.
        if math.isfinite(float(state.ref_accept_time)) and float(state.ref_accept_time) > start_sec + 1e-9:
            return self._build_decision(
                state,
                cid,
                regime_prompt="acquisition_or_identity_suspect",
                segment_tag="switch",
                ref_accept_time=float("nan"),
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=("ref_accept_time",),
                local_reject_applied=True,
                rollback_recommended=True,
                reason="future_ref_accept_time_violation",
            )

        acq_ver = _clean_str(pre_exhaust_meta.get("acquisition_version", ""))
        col_anom = bool(pre_exhaust_meta.get("collection_anomaly_flag", False))
        steady_ok = bool(
            pre_exhaust_meta.get("pre_exhaust_steady_ok", True)
            and quality_flags.get("pre_exhaust_steady_ok", True)
        )
        temp_valid = quality_flags.get("temp_valid", True)
        press_valid = quality_flags.get("pressure_valid", True)
        valve_valid = quality_flags.get("valve_valid", True)
        seg_ok = bool(
            quality_flags.get("segmentation_ok", True)
            and (not bool(cycle_meta.get("segmentation_anomaly", False)))
        )

        cap_present = "capsule_id" in pre_exhaust_meta
        cap_id = _clean_str(pre_exhaust_meta.get("capsule_id", ""))
        cap_ver = bool(pre_exhaust_meta.get("capsule_id_verified", True))
        cap_suspect = (not cap_ver) or (
            cap_present and cap_id.upper() in self._nonempty_unknown_tokens
        )

        rec_id = _clean_str(pre_exhaust_meta.get("recipe_id", ""))
        rec_ver = bool(pre_exhaust_meta.get("recipe_verified", True))
        long_stop_flag = bool(pre_exhaust_meta.get("long_stop_flag", False))

        unrelated_ok = bool(cycle_meta.get("unrelated_verified_path_available", False))
        has_fallback = bool(
            cycle_meta.get("has_verified_fallback", state.extra.get("has_verified_fallback", True))
        )

        core_chs = gcfg.get("core_steady_channels", R1_STEADY_CHANNEL_COLS_V4)
        finite_core = sum(
            1
            for c in core_chs
            if c in pre_exhaust_channels and math.isfinite(_from_json_float(pre_exhaust_channels.get(c)))
        )
        core_missing = (finite_core == 0) and bool(core_chs)

        last_start = state.extra.get("last_start_sec")
        gap_s = float(gcfg.get("long_stop_gap_s", 1800.0))
        gap_restart = bool(
            last_start is not None
            and math.isfinite(float(last_start))
            and (start_sec - float(last_start) >= gap_s)
        )
        is_restart = bool(
            long_stop_flag or gap_restart or int(state.extra.get("warmup_remaining", 0)) > 0
        )

        expected_acq = _clean_str(state.extra.get("verified_acquisition_version", ""))
        acq_is_unverified = (
            (acq_ver.upper() in self._nonempty_unknown_tokens)
            or ("unverified" in acq_ver.lower())
            or ("changed" in acq_ver.lower())
            or (acq_ver == "" and "acquisition_version" in pre_exhaust_meta and bool(expected_acq))
        )
        acq_mismatch = bool(expected_acq and acq_ver and acq_ver != expected_acq)
        acq_changed = bool(acq_is_unverified or acq_mismatch)

        # Compute pre-exhaust channel deviations only against established baseline.
        res_floor = float(gcfg.get("resolution_min_floor", 0.05))
        t_floor = float(gcfg.get("warmup_temp_scale_floor_c", 1.0))
        p_floor = float(gcfg.get("warmup_press_scale_floor_bar", 0.5))
        d_floor = float(gcfg.get("warmup_dur_scale_floor_s", 5.0))
        steady_chs = gcfg.get("steady_channels", list(R1_STEADY_CHANNEL_COLS_V4))
        base_centers = state.extra.get("channel_center", {})
        base_scales = state.extra.get("channel_scale", {})
        base_max_z, base_cmp_n, base_shifted = _compute_channel_deviations(
            pre_exhaust_channels,
            base_centers if isinstance(base_centers, Mapping) else {},
            base_scales if isinstance(base_scales, Mapping) else {},
            channel_names=steady_chs,
            res_floor=res_floor,
            temp_floor=t_floor,
            press_floor=p_floor,
            dur_floor=d_floor,
        )

        # 1. Stop-restart warmup out-of-bounds / segmentation anomaly (before generic acquisition suspect when restart flagged without collection anomaly).
        if is_restart and not col_anom and not acq_changed and not cap_suspect:
            warmup_oob_z = float(gcfg.get("warmup_out_of_bounds_z", 6.0))
            if (not steady_ok) or (not seg_ok) or (base_cmp_n > 0 and base_max_z > warmup_oob_z):
                sus_chs = list(base_shifted)
                if not steady_ok and "pre_exhaust_steady" not in sus_chs:
                    sus_chs.append("pre_exhaust_steady")
                if not seg_ok and "segmentation" not in sus_chs:
                    sus_chs.append("segmentation")
                return self._build_decision(
                    state,
                    cid,
                    regime_prompt="restart_warmup",
                    segment_tag="switch",
                    allow_snapshot_write=False,
                    allow_candidate_promotion=False,
                    freeze_updates=True,
                    shadow_only=True,
                    suspect_channels=tuple(sus_chs) or ("pre_exhaust_steady",),
                    local_reject_applied=not unrelated_ok,
                    reason="restart_warmup_out_of_bounds_local_reject",
                )

        # 2. Acquisition / telemetry quality / segmentation / identity suspect.
        channel_or_acq_fault = bool(
            col_anom
            or acq_changed
            or (not steady_ok)
            or (not seg_ok)
            or (temp_valid is False)
            or (press_valid is False)
        )
        if channel_or_acq_fault or (valve_valid is False) or cap_suspect:
            sus: list[str] = []
            if col_anom or acq_changed:
                sus.append("acquisition_version")
            if col_anom or (temp_valid is False):
                sus.append("temp")
            if press_valid is False:
                sus.append("pressure")
            if valve_valid is False:
                sus.append("valve")
            if not steady_ok:
                sus.append("pre_exhaust_steady")
            if not seg_ok:
                sus.append("segmentation")
            if cap_suspect:
                sus.append("capsule_id")

            # Preserve unrelated verified path when only identity or unused valve channel is suspect,
            # or when caller explicitly provides an unrelated verified fallback path.
            local_rej = bool(channel_or_acq_fault and not unrelated_ok)
            reason = (
                "acquisition_anomaly_freeze_and_local_reject"
                if local_rej
                else "suspect_identity_or_channel_disabled_verified_path_preserved"
            )
            return self._build_decision(
                state,
                cid,
                regime_prompt="acquisition_or_identity_suspect",
                segment_tag="switch",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=tuple(sus),
                local_reject_applied=local_rej,
                reason=reason,
            )

        # 3. Missing core pre-exhaust channels without fallback -> insufficient_info.
        if core_missing and not has_fallback:
            return self._build_decision(
                state,
                cid,
                regime_prompt="insufficient_info",
                segment_tag="waiting",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=tuple(str(c) for c in core_chs),
                local_reject_applied=True,
                reason="missing_core_pre_exhaust_channels_insufficient_info",
            )

        # 4. New machine cold start (uncalibrated local snapshot).
        is_cold_start = bool(
            state.extra.get("cold_start_unverified", False)
            or cycle_meta.get("cold_start", False)
        )
        if is_cold_start:
            if (not has_fallback) or core_missing:
                return self._build_decision(
                    state,
                    cid,
                    regime_prompt="insufficient_info",
                    segment_tag="waiting",
                    allow_snapshot_write=False,
                    allow_candidate_promotion=False,
                    freeze_updates=True,
                    shadow_only=True,
                    local_reject_applied=True,
                    reason="cold_start_no_verified_fallback_insufficient_info",
                )
            # Never auto-promote by cycle count alone.
            sticky = bool(state.extra.get("acquisition_freeze_sticky", False) or state.freeze_updates)
            return self._build_decision(
                state,
                cid,
                regime_prompt="cold_start_new_machine",
                segment_tag="shared",
                allow_snapshot_write=not sticky,
                allow_candidate_promotion=False,
                freeze_updates=sticky,
                shadow_only=True,
                local_reject_applied=False,
                reason="cold_start_shadow_candidate_with_verified_fallback",
            )

        # 5. Normal stop-restart warmup observation (reuse pre-stop verified snapshot).
        if is_restart:
            return self._build_decision(
                state,
                cid,
                regime_prompt="restart_warmup",
                segment_tag="switch",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                local_reject_applied=False,
                reason="restart_warmup_reuse_verified_snapshot",
            )

        # 6. Known regime recall vs unknown regime shift.
        active_recipe = _clean_str(state.extra.get("active_recipe_id", ""))
        rec_unknown = (not rec_ver) or (rec_id.upper() in self._nonempty_unknown_tokens)
        if rec_unknown:
            return self._build_decision(
                state,
                cid,
                regime_prompt="unknown_regime_shift",
                segment_tag="switch",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                local_reject_applied=False,
                reason="unverified_or_unknown_recipe_shadow_only",
            )

        matched_snap = self._lookup_known_snapshot(state.known_snapshots, rec_id) if rec_id else None
        is_recall_transition = bool(
            matched_snap is not None
            and (
                (active_recipe != "" and rec_id != active_recipe)
                or (active_recipe == "" and str(matched_snap.get("snapshot_id", "")) != state.active_snapshot_id)
                or (int(state.extra.get("recall_remaining", 0)) > 0 and rec_id == active_recipe)
                or bool(cycle_meta.get("force_known_recall", False))
            )
        )
        if is_recall_transition and matched_snap is not None:
            snap_acq = _clean_str(matched_snap.get("acquisition_version", ""))
            snap_acc_f = _from_json_float(matched_snap.get("ref_accept_time"))
            if snap_acq and acq_ver and snap_acq != acq_ver:
                return self._build_decision(
                    state,
                    cid,
                    regime_prompt="acquisition_or_identity_suspect",
                    segment_tag="switch",
                    allow_snapshot_write=False,
                    allow_candidate_promotion=False,
                    freeze_updates=True,
                    shadow_only=True,
                    suspect_channels=("acquisition_version",),
                    local_reject_applied=not unrelated_ok,
                    reason="known_regime_version_mismatch_freeze_no_old_write",
                )
            if math.isfinite(snap_acc_f) and snap_acc_f > start_sec + 1e-9:
                return self._build_decision(
                    state,
                    cid,
                    regime_prompt="acquisition_or_identity_suspect",
                    segment_tag="switch",
                    allow_snapshot_write=False,
                    allow_candidate_promotion=False,
                    freeze_updates=True,
                    shadow_only=True,
                    suspect_channels=("ref_accept_time",),
                    local_reject_applied=True,
                    rollback_recommended=True,
                    reason="known_regime_future_snapshot_clock_rejected",
                )
            snap_centers = matched_snap.get("channel_center", {})
            snap_scales = matched_snap.get("channel_scale", {})
            recall_z_lim = float(gcfg.get("known_regime_deviation_z", 5.0))
            rec_max_z, rec_cmp_n, rec_shifted = _compute_channel_deviations(
                pre_exhaust_channels,
                snap_centers if isinstance(snap_centers, Mapping) else {},
                snap_scales if isinstance(snap_scales, Mapping) else {},
                channel_names=steady_chs,
                res_floor=res_floor,
                temp_floor=t_floor,
                press_floor=p_floor,
                dur_floor=d_floor,
            )
            if rec_cmp_n > 0 and rec_max_z > recall_z_lim:
                return self._build_decision(
                    state,
                    cid,
                    regime_prompt="known_regime_recall",
                    segment_tag="switch",
                    allow_snapshot_write=False,
                    allow_candidate_promotion=False,
                    freeze_updates=True,
                    shadow_only=True,
                    suspect_channels=rec_shifted,
                    local_reject_applied=not unrelated_ok,
                    reason="known_regime_initial_deviation_local_reject",
                )
            return self._build_decision(
                state,
                cid,
                regime_prompt="known_regime_recall",
                segment_tag="switch",
                active_snapshot_id=str(matched_snap["snapshot_id"]),
                ref_version=str(matched_snap.get("ref_version", f"{INTERFACE_VERSION_V4}|guard|{matched_snap['snapshot_id']}")),
                ref_accept_time=snap_acc_f,
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                local_reject_applied=False,
                reason="known_regime_recalled_verified_snapshot",
            )

        if active_recipe and rec_id and rec_id != active_recipe:
            return self._build_decision(
                state,
                cid,
                regime_prompt="unknown_regime_shift",
                segment_tag="switch",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                local_reject_applied=False,
                reason="unseen_recipe_freeze_old_snapshot_shadow_only",
            )

        min_shift_ch = int(gcfg.get("unknown_shift_min_channels", 2))
        shift_z_lim = float(gcfg.get("unknown_shift_z", 5.0))
        if base_cmp_n >= min_shift_ch and len(base_shifted) >= min_shift_ch and base_max_z > shift_z_lim:
            return self._build_decision(
                state,
                cid,
                regime_prompt="unknown_regime_shift",
                segment_tag="switch",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                suspect_channels=base_shifted,
                local_reject_applied=False,
                reason="pre_exhaust_channel_shift_freeze_old_snapshot_shadow_only",
            )

        # 7. Normal operation (honoring sticky acquisition/rollback freeze if active).
        if bool(state.extra.get("acquisition_freeze_sticky", False)):
            return self._build_decision(
                state,
                cid,
                regime_prompt="normal",
                segment_tag="stable",
                allow_snapshot_write=False,
                allow_candidate_promotion=False,
                freeze_updates=True,
                shadow_only=True,
                local_reject_applied=False,
                reason="normal_scoring_frozen_awaiting_semantic_audit",
            )

        allow_promote = bool(
            (not bool(gcfg.get("require_independent_calibration_for_promotion", True)))
            or bool(state.extra.get("independent_calibration_verified", False))
        ) and (not bool(gcfg.get("allow_count_only_promotion", False)))
        # Even when independent calibration is verified, promotion is explicitly gated.
        if not bool(state.extra.get("independent_calibration_verified", False)):
            allow_promote = False

        return self._build_decision(
            state,
            cid,
            regime_prompt="normal",
            segment_tag="stable",
            allow_snapshot_write=True,
            allow_candidate_promotion=allow_promote,
            freeze_updates=False,
            shadow_only=True,
            local_reject_applied=False,
            reason="normal",
        )

    def step_post_cycle_feedback(
        self,
        state: RegimeGuardStateV4,
        *,
        cycle_idx: int,
        start_sec: float,
        cycle_score: float,
        leak_alarm: bool,
        scorable: bool,
        guard_decision: RegimeGuardDecisionV4,
        delayed_feedback_events: Sequence[FeedbackEventV4] = (),
    ) -> tuple[RegimeGuardStateV4, RegimeFeedbackUpdateRecordV4]:
        """Execute post-cycle delayed-feedback maturation, quarantine, and next-cycle snapshot updates."""
        gcfg = self._cfg["guard"]
        cid = int(cycle_idx)
        eval_clock = float(start_sec)
        score_f = float(cycle_score)

        known_snaps = copy.deepcopy(state.known_snapshots)
        pending = copy.deepcopy(state.pending_feedback_buffer)
        admitted_list = list(state.admitted_feedback_cycles)
        admitted_set = set(admitted_list)
        quarantined_list = list(state.quarantined_cycles)
        quarantined_set = set(quarantined_list)
        extra = copy.deepcopy(state.extra)
        audit_log = list(extra.get("audit_log", []))

        active_snap_id = state.active_snapshot_id
        ref_ver = state.ref_version
        ref_acc = float(state.ref_accept_time)
        last_verified_snapshot = copy.deepcopy(state.last_verified_snapshot)
        freeze_after = bool(guard_decision.freeze_updates or extra.get("acquisition_freeze_sticky", False))

        # Handle verified known-regime snapshot recall transition strictly after cycle scoring.
        if guard_decision.regime_prompt == "known_regime_recall" and not guard_decision.local_reject_applied:
            recalled = self._lookup_known_snapshot(
                known_snaps, "", snapshot_id=guard_decision.active_snapshot_id
            )
            if recalled is not None:
                active_snap_id = str(recalled["snapshot_id"])
                ref_ver = str(recalled.get("ref_version", guard_decision.ref_version))
                rec_acc_f = _from_json_float(recalled.get("ref_accept_time"))
                if math.isfinite(rec_acc_f) and rec_acc_f <= eval_clock + 1e-9:
                    ref_acc = rec_acc_f
                if _clean_str(recalled.get("recipe_id")):
                    extra["active_recipe_id"] = _clean_str(recalled.get("recipe_id"))
                if _clean_str(recalled.get("acquisition_version")):
                    extra["active_acquisition_version"] = _clean_str(recalled.get("acquisition_version"))
                extra["alarm_threshold"] = recalled.get("threshold")
                if bool(recalled.get("verified", False)):
                    last_verified_snapshot = copy.deepcopy(recalled)
                    history = list(extra.get("verified_snapshot_history", []))
                    if not any(
                        str(item.get("snapshot_id", "")) == str(recalled.get("snapshot_id", ""))
                        and str(item.get("ref_version", "")) == str(recalled.get("ref_version", ""))
                        for item in history
                        if isinstance(item, Mapping)
                    ):
                        history.append(copy.deepcopy(recalled))
                    extra["verified_snapshot_history"] = history[-400:]

        # Update window trackers for next cycle.
        extra["last_start_sec"] = eval_clock
        if guard_decision.regime_prompt == "restart_warmup":
            cur_rem = int(extra.get("warmup_remaining", 0))
            if cur_rem > 0:
                extra["warmup_remaining"] = cur_rem - 1
            else:
                extra["warmup_remaining"] = max(0, int(gcfg.get("warmup_window_cycles", 2)) - 1)
        else:
            extra["warmup_remaining"] = 0

        if guard_decision.regime_prompt == "known_regime_recall" and not guard_decision.local_reject_applied:
            if guard_decision.active_snapshot_id != state.active_snapshot_id:
                extra["recall_remaining"] = max(0, int(gcfg.get("known_recall_window_cycles", 2)) - 1)
            else:
                extra["recall_remaining"] = max(0, int(extra.get("recall_remaining", 0)) - 1)
        else:
            extra["recall_remaining"] = 0

        if (
            guard_decision.regime_prompt == "acquisition_or_identity_suspect"
            and guard_decision.local_reject_applied
            and bool(gcfg.get("sticky_freeze_on_acquisition_anomaly", True))
        ):
            extra["acquisition_freeze_sticky"] = True
            freeze_after = True

        # 1. Quarantine or buffer current cycle strictly AFTER scoring.
        is_clean_cycle = bool(
            scorable
            and (not leak_alarm)
            and math.isfinite(score_f)
            and (not guard_decision.freeze_updates)
            and guard_decision.allow_snapshot_write
            and (not guard_decision.local_reject_applied)
        )
        quarantined_this = not is_clean_cycle
        if quarantined_this:
            if cid not in quarantined_set:
                quarantined_list.append(cid)
                quarantined_set.add(cid)
            pending.pop(cid, None)
        else:
            if cid not in admitted_set:
                pending[cid] = {
                    "cycle_idx": cid,
                    "start_sec": float(start_sec),
                    "cycle_score": score_f,
                    "snapshot_id": guard_decision.active_snapshot_id,
                    "eligible": True,
                    "cold_start": bool(extra.get("cold_start_unverified", False)),
                    "feedback_arrival_time": None,
                    "confirmed_normal": None,
                    "feedback_source": "",
                }

        # 2. Register incoming delayed feedback events (sealed until arrival_time <= eval_clock).
        contamination_found = bool(guard_decision.rollback_recommended or extra.get("contamination_detected", False))
        for ev in delayed_feedback_events:
            ev_cid = int(ev.cycle_idx)
            ev_arr = float(ev.feedback_arrival_time)
            ev_conf = ev.confirmed_normal

            # Do not expose the future quality result before its arrival cycle.
            if not math.isfinite(ev_arr) or ev_arr > eval_clock + 1e-9:
                continue

            if ev_cid in admitted_set and ev_conf is False and math.isfinite(ev_arr) and ev_arr <= eval_clock + 1e-9:
                contamination_found = True
                rejected = set(int(c) for c in extra.get("rejected_after_admission", ()))
                rejected.add(ev_cid)
                extra["rejected_after_admission"] = sorted(rejected)
                if ev_cid not in quarantined_set:
                    quarantined_list.append(ev_cid)
                    quarantined_set.add(ev_cid)
                audit_log.append(
                    {
                        "event": "post_admission_contamination_detected",
                        "cycle_idx": ev_cid,
                        "eval_clock_s": eval_clock,
                        "source": str(ev.feedback_source),
                    }
                )
                continue

            if ev_cid in pending:
                entry = pending[ev_cid]
                if math.isfinite(ev_arr):
                    entry["feedback_arrival_time"] = ev_arr
                entry["confirmed_normal"] = ev_conf
                entry["feedback_source"] = str(ev.feedback_source)

        # 3. Evaluate matured pending entries strictly at eval_clock >= feedback_arrival_time.
        newly_admitted: list[int] = []
        score_hist = [float(x) for x in extra.get("score_history", [])]
        shadow_buf = list(extra.get("candidate_shadow_buffer", []))

        for p_cid in sorted(list(pending.keys())):
            p_entry = pending[p_cid]
            arr_raw = p_entry.get("feedback_arrival_time")
            if arr_raw is None:
                continue
            arr_f = float(arr_raw)
            if (not math.isfinite(arr_f)) or (arr_f > eval_clock + 1e-9):
                continue

            conf = p_entry.get("confirmed_normal")
            if conf is None:
                # Missing/unconfirmed feedback: keep updates frozen for this cycle.
                continue
            if conf is False:
                pending.pop(p_cid, None)
                if p_cid not in quarantined_set:
                    quarantined_list.append(p_cid)
                    quarantined_set.add(p_cid)
                continue

            # conf is True: only admit when guard is not frozen and snapshot matches.
            if freeze_after or not bool(p_entry.get("eligible", False)):
                continue
            if str(p_entry.get("snapshot_id", "")) != active_snap_id:
                continue

            pending.pop(p_cid, None)
            if p_cid in quarantined_set:
                contamination_found = True
                continue
            if p_cid not in admitted_set:
                admitted_list.append(p_cid)
                admitted_set.add(p_cid)
                newly_admitted.append(p_cid)

                sc_val = _from_json_float(p_entry.get("cycle_score"))
                if bool(p_entry.get("cold_start", False)):
                    if math.isfinite(sc_val):
                        shadow_buf.append({"cycle_idx": p_cid, "cycle_score": sc_val, "clock_s": eval_clock})
                        if len(shadow_buf) > 200:
                            shadow_buf = shadow_buf[-200:]
                else:
                    if math.isfinite(sc_val):
                        score_hist.append(sc_val)
                        if len(score_hist) > 200:
                            score_hist = score_hist[-200:]

        extra["score_history"] = score_hist
        extra["candidate_shadow_buffer"] = shadow_buf
        if len(score_hist) >= 4:
            arr_s = np.asarray(score_hist, dtype=np.float64)
            med_s = float(np.median(arr_s))
            iqr_s = float(np.quantile(arr_s, 0.75) - np.quantile(arr_s, 0.25))
            div_iqr = float(gcfg.get("iqr_to_sigma_divisor", 1.349))
            floor_s = float(gcfg.get("resolution_min_floor", 0.05))
            extra["score_center"] = med_s
            extra["score_scale"] = max(iqr_s / div_iqr, floor_s)

        feedback_threshold = _feedback_order_stat_threshold(
            score_hist,
            alpha=float(gcfg.get("feedback_threshold_alpha", 0.005)),
            min_cal_n=int(gcfg.get("min_feedback_threshold_update_n", 199)),
        )
        if (
            newly_admitted
            and bool(extra.get("independent_calibration_verified", False))
            and math.isfinite(feedback_threshold)
        ):
            old_threshold = _from_json_float(extra.get("alarm_threshold"))
            extra["alarm_threshold"] = feedback_threshold
            if not math.isfinite(old_threshold) or not math.isclose(
                old_threshold, feedback_threshold, rel_tol=0.0, abs_tol=1e-12
            ):
                extra["threshold_update_count"] = int(extra.get("threshold_update_count", 0)) + 1

        if newly_admitted and not bool(extra.get("cold_start_unverified", False)):
            ref_acc = float(eval_clock)
            ref_ver = f"{INTERFACE_VERSION_V4}|guard|{active_snap_id}|adm={len(admitted_list)}"

        extra["audit_log"] = audit_log[-200:]
        nxt = RegimeGuardStateV4(
            state_key=state.state_key,
            active_snapshot_id=active_snap_id,
            ref_version=ref_ver,
            ref_accept_time=ref_acc,
            freeze_updates=freeze_after,
            shadow_only=True,
            step_count=int(state.step_count) + 1,
            known_snapshots=known_snaps,
            pending_feedback_buffer=pending,
            admitted_feedback_cycles=tuple(admitted_list),
            quarantined_cycles=tuple(quarantined_list),
            rollback_count=int(state.rollback_count),
            last_verified_snapshot=copy.deepcopy(last_verified_snapshot),
            extra=extra,
        )

        # Refresh last_verified_snapshot strictly after verified normal delayed admission.
        if newly_admitted and (not contamination_found) and (not bool(extra.get("cold_start_unverified", False))):
            snap_payload = _normalize_snapshot(
                {
                    "snapshot_id": active_snap_id,
                    "recipe_id": extra.get("active_recipe_id", ""),
                    "acquisition_version": extra.get("verified_acquisition_version", ""),
                    "ref_accept_time": ref_acc,
                    "ref_version": ref_ver,
                    "verified": True,
                    "has_verified_fallback": extra.get("has_verified_fallback", True),
                    "independent_calibration_verified": extra.get("independent_calibration_verified", False),
                    "threshold": extra.get("alarm_threshold"),
                    "channel_center": extra.get("channel_center", {}),
                    "channel_scale": extra.get("channel_scale", {}),
                    "score_center": extra.get("score_center"),
                    "score_scale": extra.get("score_scale"),
                    "admitted_count": len(admitted_list),
                },
                default_id=active_snap_id,
                default_verified=True,
                default_accept_time=ref_acc,
            )
            snap_payload["admitted_feedback_cycles"] = list(admitted_list)
            snap_payload["score_history"] = list(score_hist)
            snap_payload["threshold_update_count"] = int(extra.get("threshold_update_count", 0))
            last_verified_snapshot = snap_payload
            nxt.last_verified_snapshot = copy.deepcopy(snap_payload)
            history = list(extra.get("verified_snapshot_history", []))
            history.append(copy.deepcopy(snap_payload))
            extra["verified_snapshot_history"] = history[-400:]
            for key, known in list(known_snaps.items()):
                if str(known.get("snapshot_id", "")) == active_snap_id:
                    known_snaps[key] = copy.deepcopy(snap_payload)

        # 4. Immediate rollback if contamination or clock violation occurred.
        rollback_triggered = False
        if admitted_set.intersection(quarantined_set):
            contamination_found = True

        if contamination_found and bool(gcfg.get("auto_rollback_on_contamination", True)):
            nxt = self.rollback_to_verified_snapshot(
                nxt,
                reason="contamination_or_clock_violation_auto_rollback",
            )
            rollback_triggered = True
            LOGGER.warning(
                "RegimeGuardV4 triggered immediate rollback on %s at cycle_idx=%d (eval_clock_s=%.1f)",
                state.state_key,
                cid,
                eval_clock,
            )

        if rollback_triggered:
            action = "rollback_to_verified_snapshot"
        elif newly_admitted:
            action = "admitted_delayed_feedback"
        elif quarantined_this:
            action = "quarantined_cycle"
        elif freeze_after:
            action = "frozen_updates"
        else:
            action = "pending_delayed_feedback"

        rec = RegimeFeedbackUpdateRecordV4(
            state_key=state.state_key,
            cycle_idx=cid,
            eval_clock_s=eval_clock,
            action=action,
            admitted_cycle_indices=tuple(newly_admitted),
            quarantined_this_cycle=quarantined_this,
            rollback_triggered=rollback_triggered,
            freeze_updates_after=bool(nxt.freeze_updates),
            ref_version_after=nxt.ref_version,
            ref_accept_time_after=float(nxt.ref_accept_time),
            reason=guard_decision.reason,
        )
        return nxt, rec

    def rollback_to_verified_snapshot(
        self,
        state: RegimeGuardStateV4,
        *,
        reason: str = "rollback",
    ) -> RegimeGuardStateV4:
        """Restore last verified snapshot, purge unverified admissions/pending writes, and freeze updates."""
        rb_count = int(state.rollback_count) + 1
        audit_log = list(state.extra.get("audit_log", []))
        audit_log.append(
            {
                "event": "rollback_to_verified_snapshot",
                "step_count": int(state.step_count),
                "rollback_count": rb_count,
                "reason": str(reason),
            }
        )

        history = [
            dict(snap)
            for snap in state.extra.get("verified_snapshot_history", ())
            if isinstance(snap, Mapping) and bool(snap.get("verified", True))
        ]
        rejected = {int(c) for c in state.extra.get("rejected_after_admission", ())}

        def _snapshot_is_safe(candidate: Mapping[str, Any]) -> bool:
            admitted = {int(c) for c in candidate.get("admitted_feedback_cycles", ())}
            return not admitted.intersection(rejected)

        safe_history = [snap for snap in history if _snapshot_is_safe(snap)]
        active_history = [
            candidate
            for candidate in safe_history
            if str(candidate.get("snapshot_id", "")) == state.active_snapshot_id
        ]
        snap = active_history[-1] if active_history else state.last_verified_snapshot
        if snap is not None and (
            str(snap.get("snapshot_id", "")) != state.active_snapshot_id
            or not _snapshot_is_safe(snap)
        ):
            snap = None
        if snap is None:
            active_known = [
                candidate
                for candidate in state.known_snapshots.values()
                if str(candidate.get("snapshot_id", "")) == state.active_snapshot_id
                and bool(candidate.get("verified", False))
                and _snapshot_is_safe(candidate)
            ]
            snap = active_known[-1] if active_known else None
        if snap is not None and bool(snap.get("verified", True)):
            snap_id = str(snap.get("snapshot_id", "verified_init_v1"))
            base_rv = str(snap.get("ref_version", f"{INTERFACE_VERSION_V4}|guard|{snap_id}"))
            if "|rollback" not in base_rv:
                base_rv = f"{base_rv}|rollback#{rb_count}"
            else:
                base_rv = f"{base_rv.split('|rollback')[0]}|rollback#{rb_count}"
            acc_t = _from_json_float(snap.get("ref_accept_time"))
            adm_cycles = tuple(int(c) for c in snap.get("admitted_feedback_cycles", ()))
            extra = copy.deepcopy(state.extra)
            extra["active_recipe_id"] = _clean_str(snap.get("recipe_id", extra.get("active_recipe_id", "")))
            extra["active_acquisition_version"] = _clean_str(
                snap.get("acquisition_version", extra.get("verified_acquisition_version", ""))
            )
            extra["channel_center"] = dict(snap.get("channel_center", extra.get("channel_center", {})))
            extra["channel_scale"] = dict(snap.get("channel_scale", extra.get("channel_scale", {})))
            extra["score_center"] = snap.get("score_center")
            extra["score_scale"] = snap.get("score_scale")
            extra["score_history"] = list(snap.get("score_history", []))
            extra["alarm_threshold"] = snap.get("threshold")
            extra["threshold_update_count"] = int(snap.get("threshold_update_count", 0))
            if safe_history:
                extra["verified_snapshot_history"] = copy.deepcopy(safe_history)
            known_snaps = copy.deepcopy(state.known_snapshots)
            for key, known in list(known_snaps.items()):
                if str(known.get("snapshot_id", "")) == snap_id:
                    known = copy.deepcopy(snap)
                # Keep an older verified version for every other snapshot id as well.
                same_id_history = [
                    item for item in safe_history
                    if str(item.get("snapshot_id", "")) == str(known.get("snapshot_id", ""))
                ]
                if same_id_history:
                    known = copy.deepcopy(same_id_history[-1])
                known_snaps[key] = known
            extra["contamination_detected"] = False
            extra["acquisition_freeze_sticky"] = True
            extra["rollback_reason"] = str(reason)
            extra["audit_log"] = audit_log[-200:]
            return RegimeGuardStateV4(
                state_key=state.state_key,
                active_snapshot_id=snap_id,
                ref_version=base_rv,
                ref_accept_time=acc_t,
                freeze_updates=True,
                shadow_only=True,
                step_count=int(state.step_count),
                known_snapshots=known_snaps,
                pending_feedback_buffer={},
                admitted_feedback_cycles=adm_cycles,
                quarantined_cycles=tuple(state.quarantined_cycles),
                rollback_count=rb_count,
                last_verified_snapshot=copy.deepcopy(snap),
                extra=extra,
            )

        # Unverified / cold-start state without verified snapshot must stay explicitly unverified & frozen.
        extra = copy.deepcopy(state.extra)
        extra["contamination_detected"] = False
        extra["acquisition_freeze_sticky"] = True
        extra["rollback_reason"] = str(reason)
        extra["candidate_shadow_buffer"] = []
        extra["audit_log"] = audit_log[-200:]
        return RegimeGuardStateV4(
            state_key=state.state_key,
            active_snapshot_id="unverified_after_rollback",
            ref_version=f"{INTERFACE_VERSION_V4}|guard|unverified_rollback#{rb_count}",
            ref_accept_time=float("nan"),
            freeze_updates=True,
            shadow_only=True,
            step_count=int(state.step_count),
            known_snapshots=copy.deepcopy(state.known_snapshots),
            pending_feedback_buffer={},
            admitted_feedback_cycles=(),
            quarantined_cycles=tuple(state.quarantined_cycles),
            rollback_count=rb_count,
            last_verified_snapshot=None,
            extra=extra,
        )

    def serialize_guard_state(self, state: RegimeGuardStateV4) -> dict[str, Any]:
        """Serialize RegimeGuardStateV4 into a strictly JSON-safe dictionary."""
        return _to_json_safe(
            {
                "state_key": str(state.state_key),
                "active_snapshot_id": str(state.active_snapshot_id),
                "ref_version": str(state.ref_version),
                "ref_accept_time": _json_float(state.ref_accept_time),
                "freeze_updates": bool(state.freeze_updates),
                "shadow_only": bool(state.shadow_only),
                "step_count": int(state.step_count),
                "known_snapshots": dict(state.known_snapshots),
                "pending_feedback_buffer": {
                    str(int(k)): dict(v) for k, v in state.pending_feedback_buffer.items()
                },
                "admitted_feedback_cycles": [int(c) for c in state.admitted_feedback_cycles],
                "quarantined_cycles": [int(c) for c in state.quarantined_cycles],
                "rollback_count": int(state.rollback_count),
                "last_verified_snapshot": state.last_verified_snapshot,
                "extra": dict(state.extra),
            }
        )

    def deserialize_guard_state(self, payload: Mapping[str, Any]) -> RegimeGuardStateV4:
        """Reconstruct RegimeGuardStateV4 from a JSON-deserialized dictionary."""
        raw_pending = payload.get("pending_feedback_buffer", {})
        pending: dict[int, dict[str, Any]] = {}
        if isinstance(raw_pending, Mapping):
            for k, v in raw_pending.items():
                if isinstance(v, Mapping):
                    pending[int(k)] = copy.deepcopy(dict(v))
        raw_known = payload.get("known_snapshots", {})
        known: dict[str, dict[str, Any]] = {}
        if isinstance(raw_known, Mapping):
            for k, v in raw_known.items():
                if isinstance(v, Mapping):
                    known[str(k)] = copy.deepcopy(dict(v))
        last_snap = payload.get("last_verified_snapshot")
        return RegimeGuardStateV4(
            state_key=str(payload["state_key"]),
            active_snapshot_id=str(payload["active_snapshot_id"]),
            ref_version=str(payload["ref_version"]),
            ref_accept_time=_from_json_float(payload.get("ref_accept_time")),
            freeze_updates=bool(payload.get("freeze_updates", False)),
            shadow_only=bool(payload.get("shadow_only", True)),
            step_count=int(payload.get("step_count", 0)),
            known_snapshots=known,
            pending_feedback_buffer=pending,
            admitted_feedback_cycles=tuple(int(c) for c in payload.get("admitted_feedback_cycles", ())),
            quarantined_cycles=tuple(int(c) for c in payload.get("quarantined_cycles", ())),
            rollback_count=int(payload.get("rollback_count", 0)),
            last_verified_snapshot=copy.deepcopy(dict(last_snap)) if isinstance(last_snap, Mapping) else None,
            extra=copy.deepcopy(dict(payload.get("extra", {}))),
        )

    def clone_guard_state(self, state: RegimeGuardStateV4) -> RegimeGuardStateV4:
        """Deep-clone a RegimeGuardStateV4 through canonical JSON round-trip semantics."""
        return self.deserialize_guard_state(self.serialize_guard_state(state))


def make_regime_guard_v4(cfg: Mapping[str, Any] | Path | str | None = None) -> RegimeGuardV4:
    """Factory returning a configured RegimeGuardV4 instance."""
    return RegimeGuardV4Impl(cfg=cfg)


__all__ = [
    "DEFAULT_REGIME_STRESS_CONFIG_PATH",
    "DEFAULT_REGIME_STRESS_V4_CONFIG",
    "RegimeGuardV4Impl",
    "load_regime_stress_v4_config",
    "make_regime_guard_v4",
]
