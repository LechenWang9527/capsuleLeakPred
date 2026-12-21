"""Phase 4 Section 3.3 attribution, timelines, and minimal-temp simplified controls.

Runs strictly on the frozen_initial historical split (fit days 0..2, cal days 3..5,
eval day >= 6) across the three authorized development machines (CU109, CU119, CU308)
using existing core modules, route factories, and local historical telemetry without
depending on main replay CSV outputs or modifying any existing experiment files.

Deliverables written exclusively under ``experiments/joint_selection_v1/attribution/``:
1. Local cycle-level frozen decisions (``cycle_decisions_frozen.parquet``), first-tire
   event timeline (``first_tire_event_timeline.csv``), positive cluster timeline
   (``positive_cluster_timeline.csv``), and complete config metrics
   (``frozen_all_configs_metrics.csv``).
2. Environment and configuration snapshots (``attribution_manifest.json``,
   ``config_snapshot.json``).
3. Paired information-block attribution (``paired_block_attribution.csv``):
   - Route B: pressure position, valve compensation (paired recalibration only);
     early P2/P3 and late P4A toggles (paired recalibration + same-scale branch disable).
   - Route C: pre-exhaust thermal state and removal of ``p0_restart_flag`` (paired
     recalibration only, including restart/continuous FP delta and early-leak masking).
   - Route D: temperature-pressure vs temperature-only and score-distance vs upward
     residual (paired recalibration only).
   - Dedicated same-scale, same-threshold branch ablation table
     (``same_scale_branch_ablation.csv``) strictly for Route B independent branches.
4. Minimal-temperature (P4A ``[0, 20]`` s temperature rise only) simplified controls
   across Routes A, B, C, and D (``minimal_temp_controls.csv``; never participates in
   candidate search; Route C recorded honestly as ``not_applicable`` because GMM/GMR
   requires pre-exhaust operating-regime covariates ``X``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import platform
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from capsule_leak_pred.evaluation.joint_selection import (
    CycleDecisionTable,
    JointCalibrationState,
    aggregate_cycle_decisions,
    build_a_r20_fallback_scores,
    calibrate_joint_scores,
    compare_paired_lead_time,
    compute_phase4_metrics,
    compute_regime_stability,
    load_route_models,
    pool_phase4_metrics,
    strip_internal_metric_fields,
)
from capsule_leak_pred.evaluation.stage_selection import assign_leak_events
from capsule_leak_pred.features.joint_inputs import (
    INTERFACE_VERSION,
    JointInputBundle,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    assert_scope_allowed,
    extract_joint_bundle,
    fit_joint_reference,
    load_joint_config,
    load_machine_telemetry,
    validate_per_time_scores,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_ATTRIBUTION_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "joint_attribution.yaml"


def _make_route_c_no_restart_config(base_cfg: RouteConfigSpec) -> RouteConfigSpec:
    """Build matched Route C attribution config omitting p0_restart_flag."""
    orig_covs = [str(c) for c in base_cfg.params.get("covariates", [])]
    reduced_covs = [c for c in orig_covs if c != "p0_restart_flag"]
    return RouteConfigSpec(
        route="C",
        config_id=f"{base_cfg.config_id}_no_restart",
        input_group=base_cfg.input_group,
        is_default_start=False,
        complexity_dim=max(1, int(base_cfg.complexity_dim) - 1),
        requires_valve_p4a=False,
        requires_valve_p3b=base_cfg.requires_valve_p3b,
        uses_early_branch=False,
        uses_late_branch=False,
        params={**dict(base_cfg.params), "covariates": reduced_covs},
        description=f"{base_cfg.description} (no p0_restart_flag control)",
    )


def _make_minimal_temp_configs(attr_cfg: Mapping[str, Any]) -> dict[str, RouteConfigSpec]:
    """Build non-search minimal-temperature simplified control configs for A, B, C, D."""
    acfg = attr_cfg.get("attribution", {})
    max_tau = int(acfg.get("minimal_temp_max_tau_s", 20))
    b_feat = str(acfg.get("route_b_min_temp_feature", "running_max_temp_rise"))
    d_pcs = int(acfg.get("route_d_min_temp_n_components", 1))
    d_mode = str(acfg.get("route_d_min_temp_score_mode", "upward_residual"))

    return {
        "A": RouteConfigSpec(
            route="A",
            config_id="A_min_temp",
            input_group="minimal_temp",
            is_default_start=False,
            complexity_dim=1,
            params={"max_tau_s": max_tau, "scale_mode": "identity"},
            description=f"Minimal-temp control: 1D P4A temp rise [0,{max_tau}]s (identical to A_r{max_tau})",
        ),
        "B": RouteConfigSpec(
            route="B",
            config_id="B_min_temp",
            input_group="minimal_temp",
            is_default_start=False,
            complexity_dim=1,
            params={
                "p4a_features": [b_feat],
                "p4a_signs": [1],
                "p4a_main_min_tau_s": 0,
                "p4a_main_max_tau_s": max_tau,
            },
            description=f"Minimal-temp control: 1D one-sided cone-MD on {b_feat} [0,{max_tau}]s",
        ),
        "C": RouteConfigSpec(
            route="C",
            config_id="C_min_temp",
            input_group="minimal_temp",
            is_default_start=False,
            complexity_dim=1,
            params={
                "input_group": "minimal_temp",
                "n_components": 1,
                "mode": "gmr",
                "covariates": [],
            },
            description="Minimal-temp control: GMM/GMR without regime covariates X (expected not_applicable)",
        ),
        "D": RouteConfigSpec(
            route="D",
            config_id="D_min_temp",
            input_group="temp",
            is_default_start=False,
            complexity_dim=d_pcs,
            params={
                "input_group": "temp",
                "n_components": d_pcs,
                "score_mode": d_mode,
            },
            description=f"Minimal-temp control: {d_pcs}-PC FPCA on P4A temp rise [0,{max_tau}]s without pre-exhaust prefix",
        ),
    }


def _evaluate_and_keep_eval_scores(
    model: JointRouteModel,
    config: RouteConfigSpec,
    fit_b: JointInputBundle,
    cal_b: JointInputBundle,
    eval_b: JointInputBundle,
    y_eval: np.ndarray,
    ev_eval: np.ndarray,
    first_eval: np.ndarray,
    pseq_eval: np.ndarray,
    core_cfg: Mapping[str, Any],
    *,
    seed: int,
    ref_decisions: CycleDecisionTable | None,
    include_fallback: bool,
    keep_native_eval_scores: bool = False,
) -> dict[str, Any]:
    """Fit, score, calibrate, and aggregate one config once; optionally return native eval_scores."""
    fit_res = model.fit(fit_b, config, seed=seed)
    fit_scores = model.score(fit_b, fit_res)
    validate_per_time_scores(fit_scores, fit_b, config)
    cal_scores = model.score(cal_b, fit_res)
    validate_per_time_scores(cal_scores, cal_b, config)
    eval_scores = model.score(eval_b, fit_res)
    validate_per_time_scores(eval_scores, eval_b, config)

    eval_mask_all = np.ones(eval_b.n_cycles, dtype=bool)
    restart_flag = eval_b.cycles["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
    modes = [("native", False)]
    if include_fallback and config.route != "A":
        modes.append(("with_a_r20_fallback", True))

    variants: dict[str, dict[str, Any]] = {}
    for label, use_fb in modes:
        if use_fb:
            f_sc = build_a_r20_fallback_scores(fit_scores, fit_b, config)
            c_sc = build_a_r20_fallback_scores(cal_scores, cal_b, config)
            e_sc = build_a_r20_fallback_scores(eval_scores, eval_b, config)
        else:
            f_sc, c_sc, e_sc = fit_scores, cal_scores, eval_scores

        cal_state = calibrate_joint_scores(
            f_sc,
            c_sc,
            fit_b,
            cal_b,
            config,
            core_cfg,
            fit_applicable=fit_res.applicable,
            with_fallback=use_fb,
            fold_id=0,
        )
        dec = aggregate_cycle_decisions(e_sc, eval_b, cal_state)
        met = compute_phase4_metrics(
            eval_b.cycles,
            y_eval,
            dec,
            eval_mask_all,
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            calibration=cal_state,
            ref_decisions=ref_decisions,
        )
        stab = compute_regime_stability(
            y_eval,
            dec,
            ~restart_flag,
            restart_flag,
            first_eval,
            core_cfg,
            regime_name="restart_vs_continuous",
            pre_label="continuous",
            post_label="restart",
        )
        variants[label] = {
            "calibration": cal_state,
            "decisions": dec,
            "metrics": met,
            "restart_stability": stab,
        }

    return {
        "fit_result": fit_res,
        "variants": variants,
        "native_eval_scores": eval_scores if keep_native_eval_scores else None,
    }


def compute_same_scale_branch_ablation(
    full_eval_scores: pd.DataFrame,
    eval_b: JointInputBundle,
    full_cal_state: JointCalibrationState,
    full_dec: CycleDecisionTable,
    y_eval: np.ndarray,
    ev_eval: np.ndarray,
    first_eval: np.ndarray,
    *,
    removed_branches: Sequence[str],
    reduced_config_id: str,
    fit_applicable: bool,
    fit_reason: str,
) -> dict[str, Any]:
    """Disable added branch(es) at the exact frozen scale and threshold of the full config."""
    rem_set = {str(b) for b in removed_branches}
    rem_label = "+".join(sorted(rem_set))
    base_row = {
        "machine": eval_b.machine,
        "route": full_cal_state.route,
        "full_config_id": full_cal_state.config_id,
        "reduced_config_id": reduced_config_id,
        "removed_branch": rem_label,
        "applicable": bool(fit_applicable),
        "status": "ok" if fit_applicable else "not_applicable",
        "reason": "" if fit_applicable else (fit_reason or "full_config_not_applicable"),
    }
    if not fit_applicable or not math.isfinite(full_cal_state.threshold):
        return {
            **base_row,
            "status": "not_applicable" if not fit_applicable else "insufficient_calibration",
            "reason": fit_reason if not fit_applicable else full_cal_state.calibration_status,
            "shared_threshold": float("nan"),
            "full_first_hit": 0,
            "branch_off_first_hit": 0,
            "delta_first_hit_same_cut": 0,
            "full_detected": 0,
            "branch_off_detected": 0,
            "delta_detected_same_cut": 0,
            "full_fp": 0,
            "branch_off_fp": 0,
            "delta_fp_same_cut": 0,
            "common_norm_scorable": 0,
            "added_cov_norm_n": 0,
            "common_fp_delta_same_cut": 0,
            "added_cov_fp_same_cut": 0,
            "added_cov_pos_hits_same_cut": 0,
            "n_pos_earlier_same_cut": 0,
            "median_timing_gain_s_same_cut": 0.0,
            "n_first_earlier_same_cut": 0,
            "median_first_timing_gain_s_same_cut": float("nan"),
            "alarms_identical_at_same_cut": True,
            "has_genuine_incremental_evidence": False,
            "has_coverage_only_gain": False,
        }

    kept_df = full_eval_scores[~full_eval_scores["branch"].astype(str).isin(rem_set)]
    abl_dec = aggregate_cycle_decisions(kept_df, eval_b, full_cal_state)

    pos = y_eval == 1
    norm = y_eval == 0
    first_pos = pos & first_eval

    full_first = int(np.sum(first_pos & full_dec.alarm))
    abl_first = int(np.sum(first_pos & abl_dec.alarm))
    full_det = int(np.sum(pos & full_dec.alarm))
    abl_det = int(np.sum(pos & abl_dec.alarm))
    full_fp = int(np.sum(norm & full_dec.alarm))
    abl_fp = int(np.sum(norm & abl_dec.alarm))

    common_norm = norm & full_dec.scorable & abl_dec.scorable
    added_cov_norm = norm & full_dec.scorable & (~abl_dec.scorable)
    added_cov_pos = pos & full_dec.scorable & (~abl_dec.scorable)

    common_fp_delta = int(np.sum(common_norm & full_dec.alarm)) - int(np.sum(common_norm & abl_dec.alarm))
    added_cov_fp = int(np.sum(added_cov_norm & full_dec.alarm))
    added_cov_pos_hits = int(np.sum(added_cov_pos & full_dec.alarm))

    def _paired_deltas(mask: np.ndarray) -> list[float]:
        both = mask & full_dec.alarm & abl_dec.alarm
        dts: list[float] = []
        for i in np.flatnonzero(both):
            tf_r = float(full_dec.first_alarm_rel_t0_s[i])
            ta_r = float(abl_dec.first_alarm_rel_t0_s[i])
            if math.isfinite(tf_r) and math.isfinite(ta_r):
                dts.append(ta_r - tf_r)
            else:
                tf_a = float(full_dec.first_alarm_abs_time_s[i])
                ta_a = float(abl_dec.first_alarm_abs_time_s[i])
                if math.isfinite(tf_a) and math.isfinite(ta_a):
                    dts.append(ta_a - tf_a)
        return dts

    pos_dts = _paired_deltas(pos)
    first_dts = _paired_deltas(first_pos)
    n_pos_earlier = int(sum(1 for d in pos_dts if d > 0.5))
    med_pos_gain = float(np.median(pos_dts)) if pos_dts else 0.0
    n_first_earlier = int(sum(1 for d in first_dts if d > 0.5))
    med_first_gain = float(np.median(first_dts)) if first_dts else float("nan")

    alarms_identical = bool(np.array_equal(full_dec.alarm, abl_dec.alarm) and n_pos_earlier == 0)
    has_genuine = bool(
        (not alarms_identical)
        and ((full_det - abl_det > 0) or (n_pos_earlier > 0 and med_pos_gain > 0.0))
    )
    has_cov_only = bool(alarms_identical and int(np.sum(added_cov_norm)) > 0 and added_cov_fp == 0)

    return {
        **base_row,
        "shared_threshold": round(float(full_cal_state.threshold), 6),
        "full_first_hit": full_first,
        "branch_off_first_hit": abl_first,
        "delta_first_hit_same_cut": full_first - abl_first,
        "full_detected": full_det,
        "branch_off_detected": abl_det,
        "delta_detected_same_cut": full_det - abl_det,
        "full_fp": full_fp,
        "branch_off_fp": abl_fp,
        "delta_fp_same_cut": full_fp - abl_fp,
        "common_norm_scorable": int(np.sum(common_norm)),
        "added_cov_norm_n": int(np.sum(added_cov_norm)),
        "common_fp_delta_same_cut": common_fp_delta,
        "added_cov_fp_same_cut": added_cov_fp,
        "added_cov_pos_hits_same_cut": added_cov_pos_hits,
        "n_pos_earlier_same_cut": n_pos_earlier,
        "median_timing_gain_s_same_cut": round(med_pos_gain, 4),
        "n_first_earlier_same_cut": n_first_earlier,
        "median_first_timing_gain_s_same_cut": round(med_first_gain, 4) if math.isfinite(med_first_gain) else float("nan"),
        "alarms_identical_at_same_cut": alarms_identical,
        "has_genuine_incremental_evidence": has_genuine,
        "has_coverage_only_gain": has_cov_only,
    }


def _compare_paired_recalibrated(
    machine: str,
    route: str,
    block_name: str,
    comparison_mode: str,
    full_id: str,
    reduced_id: str,
    cache: Mapping[str, dict[str, Any]],
    y_eval: np.ndarray,
    ev_eval: np.ndarray,
    first_eval: np.ndarray,
) -> dict[str, Any]:
    """Compare a full config against its block-removed twin after independent recalibration."""
    f_entry = cache.get(full_id)
    r_entry = cache.get(reduced_id)
    f_fit: RouteFitResult | None = f_entry["fit_result"] if f_entry is not None else None
    r_fit: RouteFitResult | None = r_entry["fit_result"] if r_entry is not None else None

    f_app = bool(f_fit.applicable) if f_fit is not None else False
    r_app = bool(r_fit.applicable) if r_fit is not None else False
    if not (f_app and r_app):
        reasons = []
        if not f_app:
            reasons.append(f"full:{f_fit.reason if f_fit is not None else 'missing'}")
        if not r_app:
            reasons.append(f"reduced:{r_fit.reason if r_fit is not None else 'missing'}")
        return {
            "machine": machine,
            "route": route,
            "block_name": block_name,
            "comparison_mode": comparison_mode,
            "full_config_id": full_id,
            "reduced_config_id": reduced_id,
            "full_applicable": f_app,
            "reduced_applicable": r_app,
            "status": "not_applicable",
            "reason": ";".join(reasons),
            "full_first_hit": 0,
            "reduced_first_hit": 0,
            "delta_first_hit": 0,
            "full_detected": 0,
            "reduced_detected": 0,
            "delta_detected": 0,
            "masked_positive_count": 0,
            "full_fp": 0,
            "full_scorable": 0,
            "full_fp_per_1000": float("nan"),
            "reduced_fp": 0,
            "reduced_scorable": 0,
            "reduced_fp_per_1000": float("nan"),
            "delta_fp": 0,
            "delta_fp_per_1000": float("nan"),
            "common_norm_scorable": 0,
            "full_fp_common": 0,
            "reduced_fp_common": 0,
            "delta_fp_common": 0,
            "coverage_delta": 0,
            "paired_first_hit_n": 0,
            "median_earlier_full_vs_reduced_s": float("nan"),
            "gained_first_event_ids": "",
            "lost_first_event_ids": "",
            "full_restart_fp": 0,
            "reduced_restart_fp": 0,
            "delta_restart_fp": 0,
            "full_steady_fp": 0,
            "reduced_steady_fp": 0,
            "delta_steady_fp": 0,
        }

    f_nat = f_entry["variants"]["native"]
    r_nat = r_entry["variants"]["native"]
    f_met = f_nat["metrics"]
    r_met = r_nat["metrics"]
    f_dec: CycleDecisionTable = f_nat["decisions"]
    r_dec: CycleDecisionTable = r_nat["decisions"]
    f_stab = f_nat["restart_stability"]
    r_stab = r_nat["restart_stability"]

    norm = y_eval == 0
    pos = y_eval == 1
    first_pos = pos & first_eval
    common_norm = norm & f_dec.scorable & r_dec.scorable
    c_n = int(np.sum(common_norm))
    c_fp_f = int(np.sum(common_norm & f_dec.alarm))
    c_fp_r = int(np.sum(common_norm & r_dec.alarm))

    # Positives detected by reduced model but missed by full model (e.g. thermal masking).
    masked_pos = int(np.sum(pos & r_dec.alarm & (~f_dec.alarm)))
    paired = compare_paired_lead_time(f_dec, r_dec, first_pos, ev_eval)

    f_rate = float(f_met["fp_per_1000"])
    r_rate = float(r_met["fp_per_1000"])
    d_rate = round(f_rate - r_rate, 4) if (math.isfinite(f_rate) and math.isfinite(r_rate)) else float("nan")

    return {
        "machine": machine,
        "route": route,
        "block_name": block_name,
        "comparison_mode": comparison_mode,
        "full_config_id": full_id,
        "reduced_config_id": reduced_id,
        "full_applicable": True,
        "reduced_applicable": True,
        "status": "ok",
        "reason": "",
        "full_first_hit": int(f_met["first_hit"]),
        "reduced_first_hit": int(r_met["first_hit"]),
        "delta_first_hit": int(f_met["first_hit"]) - int(r_met["first_hit"]),
        "full_detected": int(f_met["detected"]),
        "reduced_detected": int(r_met["detected"]),
        "delta_detected": int(f_met["detected"]) - int(r_met["detected"]),
        "masked_positive_count": masked_pos,
        "full_fp": int(f_met["fp"]),
        "full_scorable": int(f_met["scorable"]),
        "full_fp_per_1000": f_rate,
        "reduced_fp": int(r_met["fp"]),
        "reduced_scorable": int(r_met["scorable"]),
        "reduced_fp_per_1000": r_rate,
        "delta_fp": int(f_met["fp"]) - int(r_met["fp"]),
        "delta_fp_per_1000": d_rate,
        "common_norm_scorable": c_n,
        "full_fp_common": c_fp_f,
        "reduced_fp_common": c_fp_r,
        "delta_fp_common": c_fp_f - c_fp_r,
        "coverage_delta": int(f_met["scorable"]) - int(r_met["scorable"]),
        "paired_first_hit_n": int(paired["paired_first_hit_n"]),
        "median_earlier_full_vs_reduced_s": paired["median_earlier_vs_ref_s"],
        "gained_first_event_ids": paired["gained_first_event_ids"],
        "lost_first_event_ids": paired["lost_first_event_ids"],
        "full_restart_fp": int(f_stab["post_fp"]),
        "reduced_restart_fp": int(r_stab["post_fp"]),
        "delta_restart_fp": int(f_stab["post_fp"]) - int(r_stab["post_fp"]),
        "full_steady_fp": int(f_stab["pre_fp"]),
        "reduced_steady_fp": int(r_stab["pre_fp"]),
        "delta_steady_fp": int(f_stab["pre_fp"]) - int(r_stab["pre_fp"]),
    }


def _build_cycle_decision_frame(
    eval_b: JointInputBundle,
    y_eval: np.ndarray,
    ev_eval: np.ndarray,
    first_eval: np.ndarray,
    pseq_eval: np.ndarray,
    dec: CycleDecisionTable,
    eval_variant: str,
) -> pd.DataFrame:
    """Build compact per-cycle decision table for local parquet storage."""
    n = eval_b.n_cycles
    return pd.DataFrame(
        {
            "machine": eval_b.cycles["machine"].to_numpy(dtype=object),
            "cycle_idx": eval_b.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            "start_sec": eval_b.cycles["start_sec"].to_numpy(dtype=np.int64),
            "day": eval_b.cycles["day"].to_numpy(dtype=np.int64),
            "date": eval_b.cycles["date"].to_numpy(dtype=object),
            "y": y_eval.astype(np.int64),
            "event_id": ev_eval.astype(np.int64),
            "is_first_tire": first_eval.astype(bool),
            "pos_seq": pseq_eval.astype(np.int64),
            "p0_restart_flag": eval_b.cycles["p0_restart_flag"].to_numpy(dtype=np.float64),
            "anchor_valid": eval_b.cycles["anchor_valid"].to_numpy(dtype=bool),
            "route": np.full(n, dec.route, dtype=object),
            "config_id": np.full(n, dec.config_id, dtype=object),
            "eval_variant": np.full(n, eval_variant, dtype=object),
            "scorable": dec.scorable,
            "alarm": dec.alarm,
            "decision_status": dec.decision_status,
            "max_score": dec.max_score,
            "threshold": np.full(n, dec.threshold, dtype=np.float64),
            "first_alarm_rel_t0_s": dec.first_alarm_rel_t0_s,
            "first_alarm_abs_time_s": dec.first_alarm_abs_time_s,
            "first_alarm_branch": dec.first_alarm_branch,
            "trigger_source": dec.trigger_source,
            "unscorable_reason": dec.unscorable_reason,
        }
    )


def _build_positive_timeline_rows(
    eval_b: JointInputBundle,
    y_eval: np.ndarray,
    ev_eval: np.ndarray,
    first_eval: np.ndarray,
    pseq_eval: np.ndarray,
    dec: CycleDecisionTable,
    a0_dec: CycleDecisionTable,
    eval_variant: str,
) -> list[dict[str, Any]]:
    """Extract per-positive-tire timeline rows aligned against A0_r20."""
    rows: list[dict[str, Any]] = []
    pos_idx = np.flatnonzero(y_eval == 1)
    for i in pos_idx:
        t_c = float(dec.first_alarm_rel_t0_s[i])
        t_a = float(a0_dec.first_alarm_rel_t0_s[i])
        if dec.alarm[i] and a0_dec.alarm[i] and math.isfinite(t_c) and math.isfinite(t_a):
            earlier = round(t_a - t_c, 4)
        elif (
            dec.alarm[i]
            and a0_dec.alarm[i]
            and math.isfinite(float(dec.first_alarm_abs_time_s[i]))
            and math.isfinite(float(a0_dec.first_alarm_abs_time_s[i]))
        ):
            earlier = round(float(a0_dec.first_alarm_abs_time_s[i]) - float(dec.first_alarm_abs_time_s[i]), 4)
        else:
            earlier = float("nan")
        rows.append(
            {
                "machine": eval_b.machine,
                "event_id": int(ev_eval[i]),
                "pos_seq": int(pseq_eval[i]),
                "is_first_tire": bool(first_eval[i]),
                "day": int(eval_b.cycles["day"].iloc[i]),
                "date": str(eval_b.cycles["date"].iloc[i]),
                "route": dec.route,
                "config_id": dec.config_id,
                "eval_variant": eval_variant,
                "scorable": bool(dec.scorable[i]),
                "alarm": bool(dec.alarm[i]),
                "first_alarm_rel_t0_s": round(t_c, 4) if math.isfinite(t_c) else float("nan"),
                "first_alarm_branch": str(dec.first_alarm_branch[i]),
                "trigger_source": str(dec.trigger_source[i]),
                "a0_r20_alarm": bool(a0_dec.alarm[i]),
                "a0_r20_rel_t0_s": round(t_a, 4) if math.isfinite(t_a) else float("nan"),
                "earlier_vs_a0_s": earlier,
                "unscorable_reason": str(dec.unscorable_reason[i]),
            }
        )
    return rows


def run_machine_attribution(
    telemetry: MachineTelemetry,
    models: Mapping[str, JointRouteModel],
    core_cfg: Mapping[str, Any],
    attr_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Run one-shot frozen_initial attribution, timelines, and minimal-temp controls on one machine."""
    assert_scope_allowed([telemetry.machine], core_cfg)
    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])
    gap_sec = float(core_cfg["splits"]["event_gap_sec"])
    seed = int(attr_cfg.get("seed", core_cfg.get("seed", 42)))
    acfg = attr_cfg.get("attribution", {})
    include_fb = bool(acfg.get("include_fallback_eval", True))
    max_tau_min = int(acfg.get("minimal_temp_max_tau_s", 20))

    fit_mask = (telemetry.days < fit_end) & (telemetry.y == 0)
    cal_mask = (telemetry.days >= fit_end) & (telemetry.days < cal_end) & (telemetry.y == 0)
    eval_mask = telemetry.days >= eval_start
    ev_ids, is_first, pos_seq = assign_leak_events(telemetry.starts, telemetry.y, gap_sec)

    fit_ref = fit_joint_reference(telemetry, fit_mask, core_cfg)
    full_b = extract_joint_bundle(telemetry, fit_ref, core_cfg, split_role="full", fold_id=0)
    fit_b = full_b.subset(fit_mask, split_role="fit", fold_id=0)
    cal_b = full_b.subset(cal_mask, split_role="cal", fold_id=0)
    eval_b = full_b.subset(eval_mask, split_role="eval", fold_id=0)
    y_eval = telemetry.y[eval_mask]
    ev_eval = ev_ids[eval_mask]
    first_eval = is_first[eval_mask]
    pseq_eval = pos_seq[eval_mask]

    cache: dict[str, dict[str, Any]] = {}
    metrics_rows: list[dict[str, Any]] = []
    same_scale_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    min_temp_rows: list[dict[str, Any]] = []
    pos_timeline_rows: list[dict[str, Any]] = []
    cycle_frames: list[pd.DataFrame] = []

    # 1. Route A first (provides A_r20 reference for all other routes and A_min_temp reuse).
    model_a = models["A"]
    a_cfgs = model_a.list_configs()
    a_r20_spec = next(c for c in a_cfgs if c.config_id == "A_r20")
    a_r20_out = _evaluate_and_keep_eval_scores(
        model_a,
        a_r20_spec,
        fit_b,
        cal_b,
        eval_b,
        y_eval,
        ev_eval,
        first_eval,
        pseq_eval,
        core_cfg,
        seed=seed,
        ref_decisions=None,
        include_fallback=False,
    )
    cache["A_r20"] = a_r20_out
    a0_dec: CycleDecisionTable = a_r20_out["variants"]["native"]["decisions"]

    for c_spec in a_cfgs:
        out = a_r20_out if c_spec.config_id == "A_r20" else _evaluate_and_keep_eval_scores(
            model_a,
            c_spec,
            fit_b,
            cal_b,
            eval_b,
            y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            seed=seed,
            ref_decisions=a0_dec,
            include_fallback=False,
        )
        cache[c_spec.config_id] = out
        v = out["variants"]["native"]
        m_row = strip_internal_metric_fields(v["metrics"])
        m_row["eval_variant"] = "native"
        m_row["applicable"] = out["fit_result"].applicable
        m_row["fit_status"] = out["fit_result"].status
        m_row["fit_reason"] = out["fit_result"].reason
        m_row["restart_fp"] = v["restart_stability"]["post_fp"]
        m_row["restart_scorable"] = v["restart_stability"]["post_scorable"]
        m_row["steady_fp"] = v["restart_stability"]["pre_fp"]
        m_row["steady_scorable"] = v["restart_stability"]["pre_scorable"]
        metrics_rows.append(m_row)
        pos_timeline_rows.extend(
            _build_positive_timeline_rows(eval_b, y_eval, ev_eval, first_eval, pseq_eval, v["decisions"], a0_dec, "native")
        )
        cycle_frames.append(
            _build_cycle_decision_frame(eval_b, y_eval, ev_eval, first_eval, pseq_eval, v["decisions"], "native")
        )

    # 2. Evaluate Routes B, C, D (single fit per config; immediate same-scale branch ablation for B).
    for r_name in ("B", "C", "D"):
        if r_name not in models:
            continue
        r_model = models[r_name]
        for c_spec in r_model.list_configs():
            need_eval_sc = (r_name == "B") and (c_spec.uses_early_branch or c_spec.uses_late_branch)
            out = _evaluate_and_keep_eval_scores(
                r_model,
                c_spec,
                fit_b,
                cal_b,
                eval_b,
                y_eval,
                ev_eval,
                first_eval,
                pseq_eval,
                core_cfg,
                seed=seed,
                ref_decisions=a0_dec,
                include_fallback=include_fb,
                keep_native_eval_scores=need_eval_sc,
            )
            # Same-scale branch disable immediately before releasing native_eval_scores.
            if need_eval_sc and out["native_eval_scores"] is not None:
                nat = out["variants"]["native"]
                ev_sc = out["native_eval_scores"]
                prefix = c_spec.config_id.split("_")[1]  # pair | press | valve
                if c_spec.uses_early_branch:
                    red_id = f"B_{prefix}_late" if c_spec.uses_late_branch else f"B_{prefix}_base"
                    same_scale_rows.append(
                        compute_same_scale_branch_ablation(
                            ev_sc,
                            eval_b,
                            nat["calibration"],
                            nat["decisions"],
                            y_eval,
                            ev_eval,
                            first_eval,
                            removed_branches=("early_p2_p3",),
                            reduced_config_id=red_id,
                            fit_applicable=out["fit_result"].applicable,
                            fit_reason=out["fit_result"].reason,
                        )
                    )
                if c_spec.uses_late_branch:
                    red_id = f"B_{prefix}_early" if c_spec.uses_early_branch else f"B_{prefix}_base"
                    same_scale_rows.append(
                        compute_same_scale_branch_ablation(
                            ev_sc,
                            eval_b,
                            nat["calibration"],
                            nat["decisions"],
                            y_eval,
                            ev_eval,
                            first_eval,
                            removed_branches=("p4a_late",),
                            reduced_config_id=red_id,
                            fit_applicable=out["fit_result"].applicable,
                            fit_reason=out["fit_result"].reason,
                        )
                    )
                if c_spec.uses_early_branch and c_spec.uses_late_branch:
                    same_scale_rows.append(
                        compute_same_scale_branch_ablation(
                            ev_sc,
                            eval_b,
                            nat["calibration"],
                            nat["decisions"],
                            y_eval,
                            ev_eval,
                            first_eval,
                            removed_branches=("early_p2_p3", "p4a_late"),
                            reduced_config_id=f"B_{prefix}_base",
                            fit_applicable=out["fit_result"].applicable,
                            fit_reason=out["fit_result"].reason,
                        )
                    )
                out["native_eval_scores"] = None

            cache[c_spec.config_id] = out
            for eval_var, v in out["variants"].items():
                m_row = strip_internal_metric_fields(v["metrics"])
                m_row["eval_variant"] = eval_var
                m_row["applicable"] = out["fit_result"].applicable
                m_row["fit_status"] = out["fit_result"].status
                m_row["fit_reason"] = out["fit_result"].reason
                m_row["restart_fp"] = v["restart_stability"]["post_fp"]
                m_row["restart_scorable"] = v["restart_stability"]["post_scorable"]
                m_row["steady_fp"] = v["restart_stability"]["pre_fp"]
                m_row["steady_scorable"] = v["restart_stability"]["pre_scorable"]
                metrics_rows.append(m_row)
                pos_timeline_rows.extend(
                    _build_positive_timeline_rows(
                        eval_b, y_eval, ev_eval, first_eval, pseq_eval, v["decisions"], a0_dec, eval_var
                    )
                )
                cycle_frames.append(
                    _build_cycle_decision_frame(eval_b, y_eval, ev_eval, first_eval, pseq_eval, v["decisions"], eval_var)
                )

    # 3. Route C no-restart attribution controls (refit without p0_restart_flag; paired recalibration only).
    if "C" in models:
        model_c = models["C"]
        for c_spec in model_c.list_configs():
            nr_spec = _make_route_c_no_restart_config(c_spec)
            nr_out = _evaluate_and_keep_eval_scores(
                model_c,
                nr_spec,
                fit_b,
                cal_b,
                eval_b,
                y_eval,
                ev_eval,
                first_eval,
                pseq_eval,
                core_cfg,
                seed=seed,
                ref_decisions=a0_dec,
                include_fallback=False,
            )
            cache[nr_spec.config_id] = nr_out

    # 4. Assemble paired information-block attribution rows (strictly reusing cached evaluations).
    mc = telemetry.machine
    if "B" in models:
        # Pressure position and valve compensation (refit -> paired recalibration only).
        for suffix in ("base", "early", "late", "early_late"):
            paired_rows.append(
                _compare_paired_recalibrated(
                    mc,
                    "B",
                    "pressure_position",
                    "paired_recalibrated_only",
                    f"B_press_{suffix}",
                    f"B_pair_{suffix}",
                    cache,
                    y_eval,
                    ev_eval,
                    first_eval,
                )
            )
            paired_rows.append(
                _compare_paired_recalibrated(
                    mc,
                    "B",
                    "valve_compensation",
                    "paired_recalibrated_only",
                    f"B_valve_{suffix}",
                    f"B_pair_{suffix}",
                    cache,
                    y_eval,
                    ev_eval,
                    first_eval,
                )
            )
        # Early P2/P3 and late P4A toggles (paired recalibration + matched same_scale_branch_ablation).
        for grp in ("pair", "press", "valve"):
            for full_s, red_s, blk in (
                (f"B_{grp}_early", f"B_{grp}_base", "early_p2_p3"),
                (f"B_{grp}_early_late", f"B_{grp}_late", "early_p2_p3"),
                (f"B_{grp}_late", f"B_{grp}_base", "p4a_late"),
                (f"B_{grp}_early_late", f"B_{grp}_early", "p4a_late"),
            ):
                paired_rows.append(
                    _compare_paired_recalibrated(
                        mc,
                        "B",
                        blk,
                        "paired_recalibrated_and_same_scale_branch_off",
                        full_s,
                        red_s,
                        cache,
                        y_eval,
                        ev_eval,
                        first_eval,
                    )
                )

    if "C" in models:
        # Thermal state addition (same K, same mode -> paired recalibration only).
        for k in (1, 2, 3):
            for mode in ("gmr", "hard"):
                paired_rows.append(
                    _compare_paired_recalibrated(
                        mc,
                        "C",
                        "thermal_state",
                        "paired_recalibrated_only",
                        f"C_proc_therm_k{k}_{mode}",
                        f"C_proc_k{k}_{mode}",
                        cache,
                        y_eval,
                        ev_eval,
                        first_eval,
                    )
                )
        # Restart flag attribution (full vs no_restart -> paired recalibration only).
        for c_spec in models["C"].list_configs():
            paired_rows.append(
                _compare_paired_recalibrated(
                    mc,
                    "C",
                    "restart_flag",
                    "paired_recalibrated_only",
                    c_spec.config_id,
                    f"{c_spec.config_id}_no_restart",
                    cache,
                    y_eval,
                    ev_eval,
                    first_eval,
                )
            )

    if "D" in models:
        # Pressure curve addition and score-distance addition (refit -> paired recalibration only).
        for n_pc in (1, 2, 3):
            for mode in ("upward", "joint"):
                paired_rows.append(
                    _compare_paired_recalibrated(
                        mc,
                        "D",
                        "temp_pressure",
                        "paired_recalibrated_only",
                        f"D_tp_pc{n_pc}_{mode}",
                        f"D_temp_pc{n_pc}_{mode}",
                        cache,
                        y_eval,
                        ev_eval,
                        first_eval,
                    )
                )
            for grp in ("temp", "tp"):
                paired_rows.append(
                    _compare_paired_recalibrated(
                        mc,
                        "D",
                        "score_distance",
                        "paired_recalibrated_only",
                        f"D_{grp}_pc{n_pc}_joint",
                        f"D_{grp}_pc{n_pc}_upward",
                        cache,
                        y_eval,
                        ev_eval,
                        first_eval,
                    )
                )

    # 5. Minimal-temperature simplified controls across A, B, C, D (never participates in search).
    min_specs = _make_minimal_temp_configs(attr_cfg)
    fit_b20 = fit_b.truncate_p4a(max_tau_min)
    cal_b20 = cal_b.truncate_p4a(max_tau_min)
    eval_b20 = eval_b.truncate_p4a(max_tau_min)

    # A_min_temp directly reuses already-evaluated A_r20 when max_tau_min == 20.
    if max_tau_min == 20:
        a_min_nat = a_r20_out["variants"]["native"]
        a_min_row = strip_internal_metric_fields(a_min_nat["metrics"])
        a_min_row.update(
            {
                "config_id": "A_min_temp",
                "eval_variant": "native",
                "participates_in_search": False,
                "applicable": True,
                "control_status": "ok",
                "reason": "reused_A_r20_minimal_temp_0_20s",
                "restart_fp": a_min_nat["restart_stability"]["post_fp"],
                "steady_fp": a_min_nat["restart_stability"]["pre_fp"],
                "_first_hit_rel_t0_vals": a_min_nat["metrics"].get("_first_hit_rel_t0_vals", []),
                "_paired_deltas_s": a_min_nat["metrics"].get("_paired_deltas_s", []),
            }
        )
        min_temp_rows.append(a_min_row)
    else:
        a_min_out = _evaluate_and_keep_eval_scores(
            model_a,
            min_specs["A"],
            fit_b20,
            cal_b20,
            eval_b20,
            y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            seed=seed,
            ref_decisions=a0_dec,
            include_fallback=False,
        )
        v = a_min_out["variants"]["native"]
        row = strip_internal_metric_fields(v["metrics"])
        row.update(
            {
                "eval_variant": "native",
                "participates_in_search": False,
                "applicable": True,
                "control_status": "ok",
                "reason": f"minimal_temp_0_{max_tau_min}s",
                "restart_fp": v["restart_stability"]["post_fp"],
                "steady_fp": v["restart_stability"]["pre_fp"],
                "_first_hit_rel_t0_vals": v["metrics"].get("_first_hit_rel_t0_vals", []),
                "_paired_deltas_s": v["metrics"].get("_paired_deltas_s", []),
            }
        )
        min_temp_rows.append(row)

    # B_min_temp (1D cone-MD on running_max_temp_rise [0, 20]s).
    if "B" in models:
        b_min_out = _evaluate_and_keep_eval_scores(
            models["B"],
            min_specs["B"],
            fit_b20,
            cal_b20,
            eval_b20,
            y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            seed=seed,
            ref_decisions=a0_dec,
            include_fallback=include_fb,
        )
        for eval_var, v in b_min_out["variants"].items():
            row = strip_internal_metric_fields(v["metrics"])
            row.update(
                {
                    "eval_variant": eval_var,
                    "participates_in_search": False,
                    "applicable": bool(b_min_out["fit_result"].applicable),
                    "control_status": "ok" if b_min_out["fit_result"].applicable else "not_applicable",
                    "reason": "" if b_min_out["fit_result"].applicable else b_min_out["fit_result"].reason,
                    "restart_fp": v["restart_stability"]["post_fp"],
                    "steady_fp": v["restart_stability"]["pre_fp"],
                    "_first_hit_rel_t0_vals": v["metrics"].get("_first_hit_rel_t0_vals", []),
                    "_paired_deltas_s": v["metrics"].get("_paired_deltas_s", []),
                }
            )
            min_temp_rows.append(row)

    # C_min_temp: verify real JointGMMModel.fit() rejects empty covariates X -> honest not_applicable.
    if "C" in models:
        c_min_fit = models["C"].fit(fit_b20, min_specs["C"], seed=seed)
        c_reason = (
            f"requires_pre_exhaust_regime_covariates_X_not_in_minimal_temp_input(gmm_fit:{c_min_fit.reason})"
            if not c_min_fit.applicable
            else "unexpected_applicable_without_covariates"
        )
        c_min_scores = models["C"].score(eval_b20, c_min_fit)
        validate_per_time_scores(c_min_scores, eval_b20, min_specs["C"])
        c_min_cal = calibrate_joint_scores(
            models["C"].score(fit_b20, c_min_fit),
            models["C"].score(cal_b20, c_min_fit),
            fit_b20,
            cal_b20,
            min_specs["C"],
            core_cfg,
            fit_applicable=c_min_fit.applicable,
            with_fallback=False,
            fold_id=0,
        )
        c_min_dec = aggregate_cycle_decisions(c_min_scores, eval_b20, c_min_cal)
        c_min_met = compute_phase4_metrics(
            eval_b20.cycles,
            y_eval,
            c_min_dec,
            np.ones(eval_b20.n_cycles, dtype=bool),
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            calibration=c_min_cal,
            ref_decisions=a0_dec,
        )
        c_row = strip_internal_metric_fields(c_min_met)
        c_row.update(
            {
                "eval_variant": "native",
                "participates_in_search": False,
                "applicable": False,
                "control_status": "not_applicable",
                "reason": c_reason,
                "restart_fp": 0,
                "steady_fp": 0,
                "_first_hit_rel_t0_vals": [],
                "_paired_deltas_s": [],
            }
        )
        min_temp_rows.append(c_row)

    # D_min_temp: real JointFPCAModel with use_pre_exhaust_prefix=False on [0, 20]s temp rise only.
    if "D" in models:
        from capsule_leak_pred.models.joint_fpca import JointFPCAModel

        d_base_cfg = copy.deepcopy(getattr(models["D"], "cfg"))
        d_base_cfg["grid"] = {
            **dict(d_base_cfg["grid"]),
            "use_pre_exhaust_prefix": False,
            "p4a_max_tau_s": max_tau_min,
            "early_cutoff_s": max_tau_min,
        }
        model_d_min = JointFPCAModel(cfg=d_base_cfg)
        d_min_out = _evaluate_and_keep_eval_scores(
            model_d_min,
            min_specs["D"],
            fit_b20,
            cal_b20,
            eval_b20,
            y_eval,
            ev_eval,
            first_eval,
            pseq_eval,
            core_cfg,
            seed=seed,
            ref_decisions=a0_dec,
            include_fallback=include_fb,
        )
        for eval_var, v in d_min_out["variants"].items():
            row = strip_internal_metric_fields(v["metrics"])
            row.update(
                {
                    "eval_variant": eval_var,
                    "participates_in_search": False,
                    "applicable": bool(d_min_out["fit_result"].applicable),
                    "control_status": "ok" if d_min_out["fit_result"].applicable else "not_applicable",
                    "reason": "" if d_min_out["fit_result"].applicable else d_min_out["fit_result"].reason,
                    "restart_fp": v["restart_stability"]["post_fp"],
                    "steady_fp": v["restart_stability"]["pre_fp"],
                    "_first_hit_rel_t0_vals": v["metrics"].get("_first_hit_rel_t0_vals", []),
                    "_paired_deltas_s": v["metrics"].get("_paired_deltas_s", []),
                }
            )
            min_temp_rows.append(row)

    return {
        "machine": mc,
        "input_cycle_count": int(len(telemetry.starts)),
        "eval_cycle_count": int(eval_b.n_cycles),
        "channel_availability": full_b.channel_availability.to_dict(),
        "metrics_rows": metrics_rows,
        "same_scale_rows": same_scale_rows,
        "paired_rows": paired_rows,
        "min_temp_rows": min_temp_rows,
        "pos_timeline_rows": pos_timeline_rows,
        "cycle_decisions": pd.concat(cycle_frames, ignore_index=True) if cycle_frames else pd.DataFrame(),
    }


def _collect_attribution_manifest(
    root: Path,
    core_cfg: Mapping[str, Any],
    attr_cfg: Mapping[str, Any],
    route_status: Mapping[str, str],
    machine_meta: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        git_head = "unknown"

    src_files = (
        "configs/joint_core.yaml",
        "configs/joint_md.yaml",
        "configs/joint_gmm.yaml",
        "configs/joint_fpca.yaml",
        "configs/joint_attribution.yaml",
        "src/capsule_leak_pred/features/joint_inputs.py",
        "src/capsule_leak_pred/evaluation/joint_selection.py",
        "src/capsule_leak_pred/evaluation/joint_attribution.py",
        "src/capsule_leak_pred/models/joint_md.py",
        "src/capsule_leak_pred/models/joint_gmm.py",
        "src/capsule_leak_pred/models/joint_fpca.py",
        "scripts/joint_attribution.py",
    )
    hashes = {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in src_files
        if (root / rel).exists()
    }

    config_snapshot: dict[str, Any] = {
        "joint_core": dict(core_cfg),
        "joint_attribution": dict(attr_cfg),
    }
    for name, rel in (
        ("joint_md", "configs/joint_md.yaml"),
        ("joint_gmm", "configs/joint_gmm.yaml"),
        ("joint_fpca", "configs/joint_fpca.yaml"),
    ):
        p = root / rel
        if p.exists():
            config_snapshot[name] = load_joint_config(p)

    manifest = {
        "study": str(attr_cfg.get("study", "joint_selection_v1_attribution")),
        "interface_version": INTERFACE_VERSION,
        "split_mode": "frozen_initial",
        "git_head": git_head,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "route_status": dict(route_status),
        "machines": dict(machine_meta),
        "source_sha256": hashes,
    }
    return manifest, config_snapshot


def run_joint_attribution_study(
    root: Path,
    core_cfg: Mapping[str, Any],
    attr_cfg: Mapping[str, Any],
    *,
    routes: Sequence[str] = ("A", "B", "C", "D"),
    strict_routes: bool = True,
    output_dir: Path | None = None,
    telemetry_by_mc: Mapping[str, MachineTelemetry] | None = None,
) -> dict[str, Any]:
    """Run full Section 3.3 attribution across dev machines and export strictly to attribution/."""
    dev_machines = [str(m) for m in attr_cfg.get("scope", {}).get("dev_machines", core_cfg["scope"]["dev_machines"])]
    assert_scope_allowed(dev_machines, core_cfg)

    loaded_models, route_status = load_route_models(routes, core_cfg, strict=strict_routes)

    all_metrics_rows: list[dict[str, Any]] = []
    all_same_scale_rows: list[dict[str, Any]] = []
    all_paired_rows: list[dict[str, Any]] = []
    all_min_temp_raw: list[dict[str, Any]] = []
    all_pos_rows: list[dict[str, Any]] = []
    cycle_parts: list[pd.DataFrame] = []
    machine_meta: dict[str, Any] = {}

    for mc in dev_machines:
        tel = (
            telemetry_by_mc[mc]
            if telemetry_by_mc is not None and mc in telemetry_by_mc
            else load_machine_telemetry(mc, root, core_cfg)
        )
        m_res = run_machine_attribution(tel, loaded_models, core_cfg, attr_cfg)
        machine_meta[mc] = {
            "input_cycle_count": m_res["input_cycle_count"],
            "eval_cycle_count": m_res["eval_cycle_count"],
            "channel_availability": m_res["channel_availability"],
        }
        all_metrics_rows.extend(m_res["metrics_rows"])
        all_same_scale_rows.extend(m_res["same_scale_rows"])
        all_paired_rows.extend(m_res["paired_rows"])
        all_min_temp_raw.extend(m_res["min_temp_rows"])
        all_pos_rows.extend(m_res["pos_timeline_rows"])
        if not m_res["cycle_decisions"].empty:
            cycle_parts.append(m_res["cycle_decisions"])

    # Pool minimal-temp simplified controls across dev machines per (config_id, eval_variant).
    pooled_min_rows: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in all_min_temp_raw:
        by_key.setdefault((str(row["config_id"]), str(row["eval_variant"])), []).append(row)
    for (cid, ev_var), group in by_key.items():
        if all(bool(r["applicable"]) for r in group):
            prow = pool_phase4_metrics(group, core_cfg, label="POOLED_DEV")
            prow.update(
                {
                    "config_id": cid,
                    "eval_variant": ev_var,
                    "participates_in_search": False,
                    "applicable": True,
                    "control_status": "ok",
                    "reason": "pooled_dev_minimal_temp",
                    "restart_fp": sum(int(r.get("restart_fp", 0)) for r in group),
                    "steady_fp": sum(int(r.get("steady_fp", 0)) for r in group),
                }
            )
            pooled_min_rows.append(prow)
        else:
            pooled_min_rows.append(
                {
                    "machine": "POOLED_DEV",
                    "route": str(group[0]["route"]),
                    "config_id": cid,
                    "eval_variant": ev_var,
                    "participates_in_search": False,
                    "applicable": False,
                    "control_status": "not_applicable",
                    "reason": str(group[0]["reason"]),
                    "first_hit": 0,
                    "first_tires": sum(int(r["first_tires"]) for r in group),
                    "fp": 0,
                    "scorable": 0,
                    "fp_per_1000": float("nan"),
                }
            )

    min_temp_clean = [strip_internal_metric_fields(r) for r in all_min_temp_raw] + pooled_min_rows

    metrics_df = pd.DataFrame(all_metrics_rows)
    same_scale_df = pd.DataFrame(all_same_scale_rows)
    paired_df = pd.DataFrame(all_paired_rows)
    min_temp_df = pd.DataFrame(min_temp_clean)
    pos_timeline_df = pd.DataFrame(all_pos_rows)
    first_timeline_df = (
        pos_timeline_df[pos_timeline_df["is_first_tire"]].reset_index(drop=True)
        if not pos_timeline_df.empty
        else pd.DataFrame()
    )
    cycle_decisions_df = pd.concat(cycle_parts, ignore_index=True) if cycle_parts else pd.DataFrame()

    out_dir = (
        output_dir
        if output_dir is not None
        else (root / str(attr_cfg.get("outputs", {}).get("attribution_dir", "experiments/joint_selection_v1/attribution")))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_exports = {
        "frozen_all_configs_metrics.csv": metrics_df,
        "paired_block_attribution.csv": paired_df,
        "same_scale_branch_ablation.csv": same_scale_df,
        "minimal_temp_controls.csv": min_temp_df,
        "first_tire_event_timeline.csv": first_timeline_df,
        "positive_cluster_timeline.csv": pos_timeline_df,
    }
    for fname, frame in csv_exports.items():
        frame.to_csv(out_dir / fname, index=False, float_format="%.6g", encoding="utf-8")

    cycle_decisions_df.to_parquet(out_dir / "cycle_decisions_frozen.parquet", index=False)

    manifest, config_snapshot = _collect_attribution_manifest(
        root, core_cfg, attr_cfg, route_status, machine_meta
    )
    (out_dir / "attribution_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(config_snapshot, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "config_snapshot": config_snapshot,
        "output_dir": str(out_dir),
        "metrics": metrics_df,
        "paired_attribution": paired_df,
        "same_scale_ablation": same_scale_df,
        "minimal_temp_controls": min_temp_df,
        "first_tire_timeline": first_timeline_df,
        "positive_timeline": pos_timeline_df,
    }


__all__ = [
    "DEFAULT_ATTRIBUTION_CONFIG",
    "compute_same_scale_branch_ablation",
    "run_joint_attribution_study",
    "run_machine_attribution",
]
