"""Phase 4 Round 2 (E1-E5) integrated online replay, evaluation, ablation, and acceptance suite.

Strict Execution Boundaries
---------------------------
1. Label-blind main pipeline: every telemetry passed into feature reference estimation,
   bundle/observation construction, residual regression, FPCA/MD/GMM/Regime fitting,
   calibration, and rolling threshold updates has quality labels (``y``, ``event_id``,
   ``is_first_tire``, ``pos_seq``) stripped beforehand.
2. Save-before-join order: all cycle-level decisions, E1 threshold timelines, and E4
   regime timelines are frozen and saved to local ``predictions/*.parquet`` files BEFORE
   ground-truth labels are joined strictly post-hoc for metric computation.
3. No raw telemetry or per-tire details leave local outputs: console and manifest summaries
   contain strictly aggregate statistics, counts, and acceptance verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import pickle
import platform
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.joint_selection import (
    JointCalibrationState,
    compute_phase4_metrics,
    compute_regime_stability,
    pool_phase4_metrics,
    strip_internal_metric_fields,
)
from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    AdaptiveThresholdPolicy,
    CausalScorerModel,
    CycleDecisionV2,
    FixedThresholdPolicy,
    PreparedScoreFrameV2,
    RealTimeRouteAModel,
    ReplayInputV2,
    ThresholdPolicySpec,
    ThresholdState,
    V1RouteAdapter,
    aggregate_cycle_decisions_v2,
    build_not_applicable_score_frame_v2,
    build_replay_input_v2,
    calibrate_joint_scores_v2,
    compute_whole_cycle_max_scores_v2,
    load_replay_v2_config,
    make_replay_v2_fixture,
    prepare_score_frame_v2,
    resolve_causal_per_time_scores,
    validate_per_time_scores_v2,
)
from capsule_leak_pred.evaluation.stage_selection import (
    assign_leak_events,
    build_rolling_fold_assignments,
)
from capsule_leak_pred.features.joint_inputs import (
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    assert_scope_allowed,
    fit_joint_reference,
    load_joint_config,
    load_machine_telemetry,
)
from capsule_leak_pred.features.residual_v2 import compute_cross_cycle_cusum
from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model
from capsule_leak_pred.models.joint_gmm import make_model as make_gmm_model
from capsule_leak_pred.models.joint_md import make_model as make_md_model
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold
from capsule_leak_pred.models.regime_v2 import (
    StreamingRegimeV2Model,
    evaluate_feedback_modes_audit,
    make_model as make_regime_model,
    run_contamination_audit,
)
from capsule_leak_pred.models.residual_v2 import (
    FittedResidualModelState,
    ResidualModelV2,
    make_model as make_residual_model,
)
from capsule_leak_pred.models.threshold_v2 import (
    DEFAULT_THRESHOLD_V2_CONFIG,
    evaluate_threshold_stream_metrics,
    load_threshold_v2_config,
    make_threshold_policy,
    pool_e1_machine_metrics,
    replay_cycle_score_stream,
    reproduce_v1_threshold_diagnostic,
    stress_inject_consecutive_high_scores,
    stress_leave_one_cal_day_out,
    stress_remove_top_cal_scores,
)

LOGGER = logging.getLogger(__name__)

WEEKLY_WINDOW_NAMES: tuple[str, ...] = (
    "W1_Nov07_13",
    "W2_Nov14_20",
    "W3_Nov21_27",
    "W4_Nov28_end",
)

ROUTE_ORDER: tuple[str, ...] = ("A", "B", "C", "D", "RESID", "E4")


@dataclass
class MachineLabelGroundTruth:
    """Post-hoc ground-truth container held strictly outside model/threshold/regime state."""

    machine: str
    days: np.ndarray
    starts: np.ndarray
    y_full: np.ndarray
    ev_ids_full: np.ndarray
    is_first_full: np.ndarray
    pos_seq_full: np.ndarray
    cycle_fold_full: np.ndarray
    eval_mask: np.ndarray
    y_eval: np.ndarray
    ev_ids_eval: np.ndarray
    is_first_eval: np.ndarray
    pos_seq_eval: np.ndarray
    eval_days: np.ndarray
    weekly_eval_masks: dict[str, np.ndarray]
    cu119_cluster_event_id: int | None
    cu119_cluster_first_eval_pos: int | None
    cu119_cluster_all_eval_pos: np.ndarray
    days_lt_6_non_zero_count: int


@dataclass
class MachineReplayContext:
    """Strictly label-free replay inputs shared across E1-E5 on a single machine."""

    machine: str
    is_dev: bool
    is_shift_stress: bool
    fit_in: ReplayInputV2
    cal_in: ReplayInputV2
    eval_in: ReplayInputV2
    fit_in_no_obs: ReplayInputV2
    cal_in_no_obs: ReplayInputV2
    eval_in_no_obs: ReplayInputV2
    e4_fit_singles: list[ReplayInputV2] = field(default_factory=list)
    e4_cal_singles: list[ReplayInputV2] = field(default_factory=list)
    e4_eval_singles: list[ReplayInputV2] = field(default_factory=list)


@dataclass
class FrozenRunArtifact:
    """Label-free prediction record frozen before ground-truth label join."""

    suite: str
    machine: str
    route: str
    config_id: str
    input_group: str
    complexity_dim: int
    control_only: bool
    policy_id: str
    eval_variant: str
    branch_mode: str
    decisions: CycleDecisionV2
    calibration: JointCalibrationState
    fit_applicable: bool
    fit_status: str
    fit_reason: str
    eval_max_scores: np.ndarray
    cutoff_decisions: dict[int, CycleDecisionV2] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _read_git_head(root: Path) -> str:
    head_file = root / ".git" / "HEAD"
    if not head_file.exists():
        return "unknown"
    try:
        txt = head_file.read_text(encoding="utf-8").strip()
        if txt.startswith("ref:"):
            ref_path = root / ".git" / txt.split(":", 1)[1].strip()
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()
        return txt
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


CHECKPOINT_SCHEMA_VERSION = 1

TRACKED_SOURCE_FILES: tuple[str, ...] = (
    "configs/joint_core.yaml",
    "configs/replay_v2.yaml",
    "configs/threshold_v2.yaml",
    "configs/residual_v2.yaml",
    "configs/regime_v2.yaml",
    "src/capsule_leak_pred/evaluation/replay_v2.py",
    "src/capsule_leak_pred/evaluation/joint_study_v2.py",
    "src/capsule_leak_pred/models/threshold_v2.py",
    "src/capsule_leak_pred/features/residual_v2.py",
    "src/capsule_leak_pred/models/residual_v2.py",
    "src/capsule_leak_pred/models/regime_v2.py",
    "scripts/replay_v2.py",
)


def _compute_study_source_hashes(root: Path) -> dict[str, str]:
    return {rel: _file_sha256(root / rel) for rel in TRACKED_SOURCE_FILES}


def _telemetry_fingerprint(tel: MachineTelemetry) -> str:
    """Compute privacy-safe numeric digest of telemetry shape/arrays for checkpoint validation."""
    h = hashlib.sha256()
    payload = {
        "machine": tel.machine,
        "n_cycles": int(len(tel.starts)),
        "obs_cols": int(tel.pressure.shape[1]) if tel.pressure.ndim == 2 else 0,
        "day_min": int(np.min(tel.days)) if len(tel.days) else -1,
        "day_max": int(np.max(tel.days)) if len(tel.days) else -1,
        "y_sum": int(np.sum(tel.y)) if len(tel.y) else 0,
        "p_sum": round(float(np.nansum(tel.pressure)), 4),
        "t_sum": round(float(np.nansum(tel.temp)), 4),
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def _machine_checkpoint_signature(
    *,
    machine: str,
    seed: int,
    routes: Sequence[str],
    include_stress_tests: bool,
    is_dev: bool,
    is_shift_stress: bool,
    source_hashes: Mapping[str, str],
    telemetry_tag: str,
) -> str:
    payload = {
        "schema_v": CHECKPOINT_SCHEMA_VERSION,
        "interface_v": INTERFACE_VERSION_V2,
        "machine": str(machine),
        "seed": int(seed),
        "routes": sorted(str(r).upper() for r in routes),
        "include_stress_tests": bool(include_stress_tests),
        "is_dev": bool(is_dev),
        "is_shift_stress": bool(is_shift_stress),
        "source_hashes": dict(source_hashes),
        "telemetry_tag": str(telemetry_tag),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_to_csv(df: pd.DataFrame, path: Path, *, float_format: str = "%.6g") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        df.to_csv(tmp, index=False, float_format=float_format, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_write_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        with tmp.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class _TimingRecorder:
    """Structured timing ledger and progress logger for Phase 4 replay diagnostics."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(
        self,
        *,
        machine: str,
        phase: str,
        route: str,
        config_id: str,
        detail: str,
        elapsed_s: float,
        rows_fit: int = 0,
        rows_cal: int = 0,
        rows_eval: int = 0,
        resumed_from_checkpoint: bool = False,
        emit_log: bool = True,
    ) -> None:
        sec = round(float(elapsed_s), 4)
        self.rows.append(
            {
                "machine": str(machine),
                "phase": str(phase),
                "route": str(route),
                "config_id": str(config_id),
                "detail": str(detail),
                "elapsed_s": sec,
                "rows_fit": int(rows_fit),
                "rows_cal": int(rows_cal),
                "rows_eval": int(rows_eval),
                "resumed_from_checkpoint": bool(resumed_from_checkpoint),
            }
        )
        if emit_log:
            LOGGER.info(
                "[%s] phase=%s route=%s cfg=%s detail=%s elapsed=%.3fs rows=(%d,%d,%d)%s",
                machine,
                phase,
                route,
                config_id,
                detail,
                sec,
                int(rows_fit),
                int(rows_cal),
                int(rows_eval),
                " [resumed]" if resumed_from_checkpoint else "",
            )

    def to_dataframe(self) -> pd.DataFrame:
        cols = [
            "machine",
            "phase",
            "route",
            "config_id",
            "detail",
            "elapsed_s",
            "rows_fit",
            "rows_cal",
            "rows_eval",
            "resumed_from_checkpoint",
        ]
        if not self.rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(self.rows, columns=cols)

    def summarize(self, *, wall_elapsed_s: float) -> dict[str, Any]:
        df = self.to_dataframe()
        if df.empty:
            return {
                "wall_elapsed_s": round(float(wall_elapsed_s), 4),
                "recorded_steps": 0,
                "by_phase_s": {},
                "by_route_s": {},
                "by_machine_s": {},
                "top_slowest_steps": [],
            }
        by_phase = {str(k): round(float(v), 4) for k, v in df.groupby("phase")["elapsed_s"].sum().items()}
        by_route = {str(k): round(float(v), 4) for k, v in df.groupby("route")["elapsed_s"].sum().items()}
        by_machine = {str(k): round(float(v), 4) for k, v in df.groupby("machine")["elapsed_s"].sum().items()}
        slowest = (
            df.sort_values("elapsed_s", ascending=False)
            .head(15)
            .to_dict(orient="records")
        )
        return {
            "wall_elapsed_s": round(float(wall_elapsed_s), 4),
            "recorded_steps": int(len(df)),
            "by_phase_s": by_phase,
            "by_route_s": by_route,
            "by_machine_s": by_machine,
            "top_slowest_steps": slowest,
        }


def _mask_telemetry_labels(tel: MachineTelemetry) -> MachineTelemetry:
    """Create a label-free copy of MachineTelemetry for strictly label-blind E1-E5 pipelines."""
    return MachineTelemetry(
        machine=tel.machine,
        starts=tel.starts,
        cycle_idx=tel.cycle_idx,
        y=np.zeros_like(tel.y),
        days=tel.days,
        dates=tel.dates,
        pressure=tel.pressure,
        temp=tel.temp,
        temp_is_fresh=tel.temp_is_fresh,
        valve=tel.valve,
        valve_source=tel.valve_source,
        temp_source_type=tel.temp_source_type,
        epoch_sec=tel.epoch_sec,
    )


def _build_ground_truth(
    tel: MachineTelemetry,
    core_cfg: Mapping[str, Any],
) -> MachineLabelGroundTruth:
    """Build post-hoc ground truth separately from label-free pipeline inputs."""
    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])
    cycle_fold, ev_ids, is_first, pos_seq, _ = build_rolling_fold_assignments(
        tel.starts, tel.days, tel.y, core_cfg
    )
    eval_mask = tel.days >= eval_start
    y_ev = tel.y[eval_mask]
    ev_ev = ev_ids[eval_mask]
    first_ev = is_first[eval_mask]
    pos_ev = pos_seq[eval_mask]
    ev_days = tel.days[eval_mask]
    folds_ev = cycle_fold[eval_mask]

    weekly_masks: dict[str, np.ndarray] = {}
    for w_idx, w_name in enumerate(WEEKLY_WINDOW_NAMES):
        weekly_masks[w_name] = folds_ev == w_idx

    cluster_eid: int | None = None
    cluster_first_pos: int | None = None
    cluster_all_pos = np.empty(0, dtype=np.int64)
    if tel.machine == "CU119":
        for eid in np.unique(ev_ev[ev_ev > 0]):
            pos_e = np.flatnonzero((ev_ev == eid) & (y_ev == 1))
            if pos_e.size == 4:
                cluster_eid = int(eid)
                cluster_all_pos = pos_e
                first_cand = np.flatnonzero((ev_ev == eid) & (y_ev == 1) & first_ev)
                cluster_first_pos = int(first_cand[0]) if first_cand.size > 0 else int(pos_e[0])
                break

    pre_non_zero = int(np.sum((tel.days < cal_end) & (tel.y != 0)))
    if int(np.sum((tel.days < fit_end) & (tel.y != 0))) > 0:
        LOGGER.warning("Detected non-zero label in fit window (<day %d) on %s (ignored cleanly by label-blind pipeline)", fit_end, tel.machine)

    return MachineLabelGroundTruth(
        machine=tel.machine,
        days=tel.days.copy(),
        starts=tel.starts.copy(),
        y_full=tel.y.copy(),
        ev_ids_full=ev_ids,
        is_first_full=is_first,
        pos_seq_full=pos_seq,
        cycle_fold_full=cycle_fold,
        eval_mask=eval_mask,
        y_eval=y_ev,
        ev_ids_eval=ev_ev,
        is_first_eval=first_ev,
        pos_seq_eval=pos_ev,
        eval_days=ev_days,
        weekly_eval_masks=weekly_masks,
        cu119_cluster_event_id=cluster_eid,
        cu119_cluster_first_eval_pos=cluster_first_pos,
        cu119_cluster_all_eval_pos=cluster_all_pos,
        days_lt_6_non_zero_count=pre_non_zero,
    )


def _prepare_machine_context(
    mc: str,
    tel: MachineTelemetry,
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    is_dev: bool,
    is_shift_stress: bool,
    include_e4_singles: bool = True,
) -> MachineReplayContext:
    """Build label-blind bundles, CAUSAL_OBS_COLUMNS stream, and O(N) E4 slices once per machine."""
    tel_blind = _mask_telemetry_labels(tel)
    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])

    # Day boundaries ONLY — zero inspection of tel.y anywhere in fit/cal/eval!
    fit_mask = tel_blind.days < fit_end
    cal_mask = (tel_blind.days >= fit_end) & (tel_blind.days < cal_end)
    eval_mask = tel_blind.days >= eval_start

    fref = fit_joint_reference(tel_blind, fit_mask, core_cfg)
    rcfg_v2 = replay_cfg["replay_v2"]
    arr_mode = str(rcfg_v2["arrival_time_mode"])
    arr_sim = bool(rcfg_v2["arrival_time_is_simulated"])
    arr_delay = float(rcfg_v2.get("arrival_delay_s", 0.0))

    full_obs_in = build_replay_input_v2(
        tel_blind,
        fref,
        core_cfg,
        split_role="full",
        fold_id=0,
        arrival_delay_s=arr_delay,
        arrival_time_mode=arr_mode,
        arrival_time_is_simulated=arr_sim,
        include_observations=True,
    )
    fit_in = full_obs_in.subset(fit_mask, split_role="fit", fold_id=0)
    cal_in = full_obs_in.subset(cal_mask, split_role="cal", fold_id=0)
    eval_in = full_obs_in.subset(eval_mask, split_role="eval", fold_id=0)

    full_no_obs = ReplayInputV2(
        machine=mc,
        split_role="full",
        fold_id=0,
        bundle=full_obs_in.bundle,
        observations=None,
        arrival_time_mode=arr_mode,
        arrival_time_is_simulated=arr_sim,
    )
    fit_no_obs = full_no_obs.subset(fit_mask, split_role="fit", fold_id=0)
    cal_no_obs = full_no_obs.subset(cal_mask, split_role="cal", fold_id=0)
    eval_no_obs = full_no_obs.subset(eval_mask, split_role="eval", fold_id=0)

    e4_fit = fit_in.iter_single_cycle_inputs(split_role="fit", fold_id=0) if include_e4_singles else []
    e4_cal = cal_in.iter_single_cycle_inputs(split_role="cal", fold_id=0) if include_e4_singles else []
    e4_eval = eval_in.iter_single_cycle_inputs(split_role="eval", fold_id=0) if include_e4_singles else []

    return MachineReplayContext(
        machine=mc,
        is_dev=is_dev,
        is_shift_stress=is_shift_stress,
        fit_in=fit_in,
        cal_in=cal_in,
        eval_in=eval_in,
        fit_in_no_obs=fit_no_obs,
        cal_in_no_obs=cal_no_obs,
        eval_in_no_obs=eval_no_obs,
        e4_fit_singles=e4_fit,
        e4_cal_singles=e4_cal,
        e4_eval_singles=e4_eval,
    )


def _apply_policy_to_cached_scores(
    fit_sc: pd.DataFrame,
    cal_sc: pd.DataFrame,
    eval_sc: pd.DataFrame,
    fit_in: ReplayInputV2,
    cal_in: ReplayInputV2,
    eval_in: ReplayInputV2,
    cal_state: JointCalibrationState,
    policy: AdaptiveThresholdPolicy,
    policy_spec: ThresholdPolicySpec,
    *,
    init_hist_use_fit: bool,
    fit_max: np.ndarray | None = None,
    cal_max: np.ndarray | None = None,
    eval_max: np.ndarray | None = None,
    eval_scorable: np.ndarray | None = None,
    prepared_eval: PreparedScoreFrameV2 | None = None,
) -> dict[str, Any]:
    """Apply T0/T1/T2 policy to pre-scored eval_sc strictly once and vectorize aggregation."""
    if cal_max is None:
        cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_in, cal_state.branch_scales)
    if init_hist_use_fit:
        if fit_max is None:
            fit_max = compute_whole_cycle_max_scores_v2(fit_sc, fit_in, cal_state.branch_scales)
        hist_init = np.concatenate([fit_max[np.isfinite(fit_max)], cal_max[np.isfinite(cal_max)]])
    else:
        # Plan E5: fitted models initialize dynamic queue from out-of-sample calibration only.
        hist_init = cal_max[np.isfinite(cal_max)]

    prep_e = (
        prepared_eval
        if prepared_eval is not None
        else prepare_score_frame_v2(eval_sc, eval_in, cal_state.branch_scales)
    )
    if eval_max is None or eval_scorable is None:
        pre_dec = aggregate_cycle_decisions_v2(eval_sc, eval_in, cal_state, _prepared=prep_e)
        eval_max = pre_dec.max_score.astype(np.float64)
        eval_scorable = pre_dec.scorable.astype(bool)

    eval_cids = eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    stream_res = replay_cycle_score_stream(
        machine=eval_in.machine,
        config_id=cal_state.config_id,
        cal_scores=cal_max,
        init_history_scores=hist_init,
        eval_scores=eval_max,
        policy_spec=policy_spec,
        policy=policy,
        version_key=cal_state.version_key,
        eval_scorable=eval_scorable,
        eval_cycle_idx=eval_cids,
    )
    thr_arr = np.asarray(stream_res["thresholds"], dtype=np.float64)
    tl_df = stream_res["timeline"]
    sv_arr = (
        tl_df["state_version"].astype(str).to_numpy(dtype=object)
        if not tl_df.empty
        else np.full(eval_in.n_cycles, INTERFACE_VERSION_V2, dtype=object)
    )
    dec = aggregate_cycle_decisions_v2(
        eval_sc,
        eval_in,
        cal_state,
        thresholds_by_cycle=thr_arr,
        state_versions_by_cycle=sv_arr,
        _prepared=prep_e,
    )
    return {
        "decisions": dec,
        "stream_res": stream_res,
        "timeline": tl_df,
        "threshold_state": stream_res["final_state"],
        "cal_max": cal_max,
        "hist_init": hist_init,
        "eval_max": eval_max,
        "eval_scorable": eval_scorable,
    }


def _enrich_metrics_row(
    met: Mapping[str, Any],
    *,
    suite: str,
    window_name: str,
    policy_id: str,
    eval_variant: str,
    input_group: str = "",
    complexity_dim: int = 0,
    control_only: bool = False,
    branch_mode: str = "standalone",
    fit_applicable: bool = True,
    fit_reason: str = "ok",
    cutoff_s: int | None = None,
) -> dict[str, Any]:
    """Attach v2 paired lead counts, worst/latest case delta, and stripped CSV-ready metadata."""
    deltas = [float(d) for d in met.get("_paired_deltas_s", []) if math.isfinite(float(d))]
    clean = strip_internal_metric_fields(met)
    clean["suite"] = suite
    clean["window"] = window_name
    clean["policy_id"] = policy_id
    clean["eval_variant"] = eval_variant
    clean["input_group"] = input_group
    clean["complexity_dim"] = int(complexity_dim)
    clean["control_only"] = bool(control_only)
    clean["branch_mode"] = branch_mode
    clean["fit_applicable"] = bool(fit_applicable)
    clean["fit_reason"] = str(fit_reason)
    if cutoff_s is not None:
        clean["cutoff_s"] = int(cutoff_s)
    clean["paired_earlier_n"] = int(sum(1 for d in deltas if d > 1e-6))
    clean["paired_later_n"] = int(sum(1 for d in deltas if d < -1e-6))
    clean["paired_tied_n"] = int(sum(1 for d in deltas if abs(d) <= 1e-6))
    clean["min_lead_delta_s"] = round(float(min(deltas)), 4) if deltas else float("nan")
    clean["fallback_rate"] = (
        round(float(clean.get("fallback_scorable_norm", 0)) / float(clean["scorable"]), 6)
        if clean.get("scorable", 0) and float(clean["scorable"]) > 0
        else 0.0
    )
    return clean


def _compute_posthoc_cu119_rank(
    gt: MachineLabelGroundTruth,
    dec: CycleDecisionV2,
    *,
    suite: str,
    route: str,
    config_id: str,
    policy_id: str,
    eval_variant: str,
    branch_mode: str,
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any] | None:
    """Compute post-hoc ranking of CU119 Nov 14 4-tire first tire among scorable normal cycles."""
    if gt.cu119_cluster_first_eval_pos is None:
        return None
    f_pos = int(gt.cu119_cluster_first_eval_pos)
    norm_sc_mask = (gt.y_eval == 0) & dec.scorable & np.isfinite(dec.max_score)
    n_norm_sc = int(np.sum(norm_sc_mask))
    allowance_5pm = int(math.floor(float(target_fp_per_1000) / 1000.0 * float(n_norm_sc)))
    first_sc = float(dec.max_score[f_pos])
    first_scorable = bool(dec.scorable[f_pos]) and math.isfinite(first_sc)
    first_alarm = bool(dec.alarm[f_pos])
    if first_scorable and n_norm_sc > 0:
        n_ge = int(np.sum(dec.max_score[norm_sc_mask] >= first_sc - 1e-12))
        n_gt = int(np.sum(dec.max_score[norm_sc_mask] > first_sc + 1e-12))
        pct = float(n_ge) / float(n_norm_sc)
    else:
        n_ge = -1
        n_gt = -1
        pct = float("nan")

    other_first = (gt.y_eval == 1) & gt.is_first_eval & (gt.ev_ids_eval != int(gt.cu119_cluster_event_id or -1))
    other_first_total = int(np.sum(other_first))
    other_first_hit = int(np.sum(other_first & dec.alarm))
    cluster_any_hit = bool(np.any(dec.alarm[gt.cu119_cluster_all_eval_pos])) if gt.cu119_cluster_all_eval_pos.size > 0 else False

    return {
        "suite": suite,
        "machine": gt.machine,
        "route": route,
        "config_id": config_id,
        "policy_id": policy_id,
        "eval_variant": eval_variant,
        "branch_mode": branch_mode,
        "cluster_event_id": int(gt.cu119_cluster_event_id or -1),
        "first_tire_scorable": first_scorable,
        "first_tire_score": round(first_sc, 6) if math.isfinite(first_sc) else float("nan"),
        "first_tire_alarm": first_alarm,
        "cluster_any_tire_alarm": cluster_any_hit,
        "n_norm_ge_first_tire": n_ge,
        "n_norm_gt_first_tire": n_gt,
        "n_scorable_norm": n_norm_sc,
        "rank_percentile": round(pct, 6) if math.isfinite(pct) else float("nan"),
        "budget_5pm_max_allowed": allowance_5pm,
        "within_5pm_rank_budget": bool(first_scorable and 0 <= n_ge <= allowance_5pm),
        "other_cu119_first_hit": other_first_hit,
        "other_cu119_first_total": other_first_total,
        "other_cu119_first_lost": other_first_total - other_first_hit,
    }


def _build_prediction_frame(artifacts: Sequence[FrozenRunArtifact]) -> pd.DataFrame:
    """Serialize frozen label-free cycle decisions before post-hoc label evaluation."""
    chunks: list[pd.DataFrame] = []
    for art in artifacts:
        dec = art.decisions
        n = len(dec.cycle_idx)
        chunks.append(
            pd.DataFrame(
                {
                    "suite": np.full(n, art.suite, dtype=object),
                    "machine": np.full(n, art.machine, dtype=object),
                    "route": np.full(n, art.route, dtype=object),
                    "config_id": np.full(n, art.config_id, dtype=object),
                    "policy_id": np.full(n, art.policy_id, dtype=object),
                    "eval_variant": np.full(n, art.eval_variant, dtype=object),
                    "branch_mode": np.full(n, art.branch_mode, dtype=object),
                    "cycle_idx": dec.cycle_idx.astype(np.int64),
                    "scorable": dec.scorable.astype(bool),
                    "alarm": dec.alarm.astype(bool),
                    "max_score": dec.max_score.astype(np.float64),
                    "threshold": dec.thresholds.astype(np.float64),
                    "first_alarm_rel_t0_s": dec.first_alarm_rel_t0_s.astype(np.float64),
                    "first_alarm_obs_time_s": dec.first_alarm_obs_time_s.astype(np.float64),
                    "first_alarm_arrival_time_s": dec.first_alarm_arrival_time_s.astype(np.float64),
                    "first_alarm_stage": dec.first_alarm_stage.astype(object),
                    "first_alarm_branch": dec.first_alarm_branch.astype(object),
                    "trigger_source": dec.trigger_source.astype(object),
                    "fallback_used": dec.fallback_used.astype(bool),
                    "unscorable_reason": dec.unscorable_reason.astype(object),
                    "state_version": dec.state_versions.astype(object),
                }
            )
        )
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _run_e4_machine(
    ctx: MachineReplayContext,
    e4_model: StreamingRegimeV2Model,
    core_cfg: Mapping[str, Any],
    pol_e1: AdaptiveThresholdPolicy,
    t0_spec: ThresholdPolicySpec,
    t2_spec: ThresholdPolicySpec,
    *,
    seed: int,
    timer: _TimingRecorder | None = None,
    config_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute E4 configurations on one machine reusing cached fit/cal scoring cleanly."""
    mc = ctx.machine
    all_e4_configs = e4_model.list_configs()
    if config_ids is not None:
        allow_ids = set(str(cid) for cid in config_ids)
        e4_configs = [c for c in all_e4_configs if c.config_id in allow_ids]
    else:
        e4_configs = all_e4_configs
    artifacts: list[FrozenRunArtifact] = []
    timeline_parts: list[pd.DataFrame] = []
    thresh_tl_parts: list[pd.DataFrame] = []

    n_fit = ctx.fit_in.n_cycles
    n_cal = ctx.cal_in.n_cycles
    n_eval = ctx.eval_in.n_cycles

    for c_spec in e4_configs:
        t_cfg0 = time.perf_counter()
        r_state0 = e4_model.fit_long_term(ctx.fit_in, c_spec, seed=seed)
        tr_frames: list[pd.DataFrame] = []
        for one_tr in ctx.e4_fit_singles:
            sc_df, _ = e4_model.score_cycle(one_tr, r_state0)
            tr_frames.append(sc_df)
        train_sc = pd.concat(tr_frames, ignore_index=True) if tr_frames else build_not_applicable_score_frame_v2(ctx.fit_in, c_spec, "empty_train")
        validate_per_time_scores_v2(train_sc, ctx.fit_in_no_obs, c_spec)

        cal_frames: list[pd.DataFrame] = []
        for one_cal in ctx.e4_cal_singles:
            sc_df, _ = e4_model.score_cycle(one_cal, r_state0)
            cal_frames.append(sc_df)
        cal_sc = pd.concat(cal_frames, ignore_index=True) if cal_frames else build_not_applicable_score_frame_v2(ctx.cal_in, c_spec, "empty_cal")
        validate_per_time_scores_v2(cal_sc, ctx.cal_in_no_obs, c_spec)

        cal_state = calibrate_joint_scores_v2(
            train_sc,
            cal_sc,
            ctx.fit_in,
            ctx.cal_in,
            c_spec,
            core_cfg,
            fit_applicable=r_state0.applicable,
            with_fallback=False,
            fold_id=0,
        )
        cal_max = compute_whole_cycle_max_scores_v2(cal_sc, ctx.cal_in, cal_state.branch_scales)
        # Plan E5: calibration-only history initialization for fitted models.
        hist_init = cal_max[np.isfinite(cal_max)]
        n_eval_rows_last = 0

        use_policies = [t0_spec] if c_spec.params.get("control_only", False) else [t0_spec, t2_spec]
        for pol_spec in use_policies:
            r_state = r_state0
            t_state = pol_e1.init_state(
                mc,
                c_spec.config_id,
                cal_max,
                hist_init,
                cal_state.version_key,
                pol_spec,
            )
            eval_frames: list[pd.DataFrame] = []
            thr_arr = np.full(n_eval, np.nan, dtype=np.float64)
            sv_arr = np.full(n_eval, "", dtype=object)
            reg_rows: list[dict[str, Any]] = []
            tl_rows: list[dict[str, Any]] = []

            for i, one_ev in enumerate(ctx.e4_eval_singles):
                cid = int(one_ev.cycles["cycle_idx"].iloc[0])
                td_i = pol_e1.get_threshold(t_state)
                thr_arr[i] = float(td_i.threshold)

                sc_df, r_meta = e4_model.score_cycle(one_ev, r_state)
                validate_per_time_scores_v2(sc_df, one_ev, c_spec)
                eval_frames.append(sc_df)
                sv_comb = f"{td_i.state_version}|{r_meta.state_version}"
                sv_arr[i] = sv_comb

                one_dec = aggregate_cycle_decisions_v2(
                    sc_df,
                    one_ev,
                    cal_state,
                    thresholds_by_cycle=np.array([td_i.threshold], dtype=np.float64),
                    state_versions_by_cycle=np.array([sv_comb], dtype=object),
                )
                r_state, r_upd = e4_model.update_after_cycle(
                    r_state, one_ev, one_dec, visible_feedback_y=None
                )
                t_state = pol_e1.update(
                    t_state,
                    float(one_dec.max_score[0]),
                    bool(one_dec.scorable[0]),
                    bool(one_dec.alarm[0]),
                    cycle_idx=cid,
                )
                tl_rows.append(
                    {
                        "machine": mc,
                        "config_id": c_spec.config_id,
                        "policy_id": pol_spec.policy_id,
                        "cycle_idx": cid,
                        "threshold": float(td_i.threshold),
                        "status": td_i.status,
                        "history_len": td_i.history_len,
                        "state_version": td_i.state_version,
                    }
                )
                reg_rows.append(
                    {
                        "machine": mc,
                        "config_id": c_spec.config_id,
                        "policy_id": pol_spec.policy_id,
                        "cycle_idx": cid,
                        "regime_status": r_meta.regime_status,
                        "regime_hint": bool(r_meta.regime_hint),
                        "active_ref_mode": r_meta.active_ref_mode,
                        "n_deviating_metrics": int(r_meta.n_deviating_metrics),
                        "recent_deviations_in_5": int(r_meta.recent_deviations_in_5),
                        "update_action": r_upd.action,
                        "admitted_to_short": bool(r_upd.admitted_to_short),
                        "short_queue_len": int(r_upd.short_queue_len_after),
                        "state_version": r_upd.state_version_after,
                        "reason": r_upd.reason,
                    }
                )

            eval_sc = (
                pd.concat(eval_frames, ignore_index=True)
                if eval_frames
                else build_not_applicable_score_frame_v2(ctx.eval_in, c_spec, "empty_eval")
            )
            n_eval_rows_last = len(eval_sc)
            prep_e4 = prepare_score_frame_v2(eval_sc, ctx.eval_in, cal_state.branch_scales)
            dec = aggregate_cycle_decisions_v2(
                eval_sc,
                ctx.eval_in,
                cal_state,
                thresholds_by_cycle=thr_arr,
                state_versions_by_cycle=sv_arr,
                _prepared=prep_e4,
            )
            cut_decs: dict[int, CycleDecisionV2] = {}
            for cut in (10, 20, 30):
                cut_decs[cut] = aggregate_cycle_decisions_v2(
                    eval_sc,
                    ctx.eval_in,
                    cal_state,
                    max_rel_t0_s=float(cut),
                    max_arrival_rel_t0_s=float(cut),
                    thresholds_by_cycle=thr_arr,
                    state_versions_by_cycle=sv_arr,
                    _prepared=prep_e4,
                )

            reg_df = pd.DataFrame(reg_rows)
            tl_df = pd.DataFrame(tl_rows)
            timeline_parts.append(reg_df)
            thresh_tl_parts.append(tl_df)

            extra_e4 = {
                "ref_mode": str(c_spec.params.get("ref_mode", "dual_parallel")),
                "fit_cycles_n": n_fit,
                "cal_cycles_n": n_cal,
                "admitted_count": int(r_state.diagnostics.get("admitted_count", 0)),
                "quarantined_alarm_count": int(r_state.diagnostics.get("quarantined_alarm_count", 0)),
                "quarantined_unscorable_count": int(r_state.diagnostics.get("quarantined_unscorable_count", 0)),
                "regime_hint_count": int(reg_df["regime_hint"].sum()) if not reg_df.empty else 0,
                "candidate_shift_cycles": int((reg_df["regime_status"] == "candidate_shift").sum()) if not reg_df.empty else 0,
                "confirmed_shift_cycles": int((reg_df["regime_status"] == "confirmed_shift").sum()) if not reg_df.empty else 0,
                "ref_generation": int(r_state.diagnostics.get("ref_generation", 0)),
                "rollback_count": int(r_state.diagnostics.get("rollback_count", 0)),
            }
            artifacts.append(
                FrozenRunArtifact(
                    suite="E4",
                    machine=mc,
                    route="E4",
                    config_id=c_spec.config_id,
                    input_group=c_spec.input_group,
                    complexity_dim=c_spec.complexity_dim,
                    control_only=bool(c_spec.params.get("control_only", False)),
                    policy_id=pol_spec.policy_id,
                    eval_variant="native",
                    branch_mode=str(c_spec.params.get("ref_mode", "dual_parallel")),
                    decisions=dec,
                    calibration=cal_state,
                    fit_applicable=r_state0.applicable,
                    fit_status=r_state0.status,
                    fit_reason=r_state0.reason,
                    eval_max_scores=dec.max_score.astype(np.float64),
                    cutoff_decisions=cut_decs,
                    extra=extra_e4,
                )
            )
            del eval_frames, eval_sc, prep_e4

        if timer is not None:
            timer.record(
                machine=mc,
                phase="label_blind",
                route="E4",
                config_id=c_spec.config_id,
                detail=f"policies={len(use_policies)}",
                elapsed_s=time.perf_counter() - t_cfg0,
                rows_fit=len(train_sc),
                rows_cal=len(cal_sc),
                rows_eval=n_eval_rows_last,
            )
        del tr_frames, cal_frames, train_sc, cal_sc

    return {
        "artifacts": artifacts,
        "regime_timelines": pd.concat(timeline_parts, ignore_index=True) if timeline_parts else pd.DataFrame(),
        "threshold_timelines": pd.concat(thresh_tl_parts, ignore_index=True) if thresh_tl_parts else pd.DataFrame(),
    }


def _build_strong_signal_priority_decision(
    base_dec: CycleDecisionV2,
    supp_dec: CycleDecisionV2,
    *,
    route: str,
    config_id: str,
    supp_route_label: str,
    supp_applicable: bool,
    supp_reason: str,
) -> CycleDecisionV2:
    """Combine irreversible chronological alarms while preserving base_dec alarms & thresholds."""
    sc_u = base_dec.scorable | supp_dec.scorable
    if not supp_applicable:
        al_u = base_dec.alarm.copy()
        max_u = base_dec.max_score.copy()
        rel_u = base_dec.first_alarm_rel_t0_s.copy()
        obs_u = base_dec.first_alarm_obs_time_s.copy()
        arr_u = base_dec.first_alarm_arrival_time_s.copy()
        abs_u = base_dec.first_alarm_abs_time_s.copy()
        st_u = base_dec.first_alarm_stage.copy()
        br_u = base_dec.first_alarm_branch.copy()
        tl_u = base_dec.first_alarm_timing_label.copy()
        trig_u = base_dec.trigger_source.copy()
    else:
        al_u = base_dec.alarm | supp_dec.alarm
        both_al = base_dec.alarm & supp_dec.alarm
        base_arr = np.nan_to_num(base_dec.first_alarm_arrival_time_s, nan=1e18)
        supp_arr = np.nan_to_num(supp_dec.first_alarm_arrival_time_s, nan=1e18)
        base_obs = np.nan_to_num(base_dec.first_alarm_obs_time_s, nan=1e18)
        supp_obs = np.nan_to_num(supp_dec.first_alarm_obs_time_s, nan=1e18)
        base_rel = np.nan_to_num(base_dec.first_alarm_rel_t0_s, nan=1e18)
        supp_rel = np.nan_to_num(supp_dec.first_alarm_rel_t0_s, nan=1e18)
        supp_earlier = (
            (supp_arr < base_arr)
            | ((supp_arr == base_arr) & (supp_obs < base_obs))
            | ((supp_arr == base_arr) & (supp_obs == base_obs) & (supp_rel < base_rel))
        )
        pick_s = (supp_dec.alarm & (~base_dec.alarm)) | (both_al & supp_earlier)
        rel_u = np.where(pick_s, supp_dec.first_alarm_rel_t0_s, base_dec.first_alarm_rel_t0_s)
        obs_u = np.where(pick_s, supp_dec.first_alarm_obs_time_s, base_dec.first_alarm_obs_time_s)
        arr_u = np.where(pick_s, supp_dec.first_alarm_arrival_time_s, base_dec.first_alarm_arrival_time_s)
        abs_u = np.where(pick_s, supp_dec.first_alarm_abs_time_s, base_dec.first_alarm_abs_time_s)
        st_u = np.where(pick_s, supp_dec.first_alarm_stage, base_dec.first_alarm_stage)
        br_u = np.where(pick_s, supp_dec.first_alarm_branch, base_dec.first_alarm_branch)
        tl_u = np.where(pick_s, supp_dec.first_alarm_timing_label, base_dec.first_alarm_timing_label)
        trig_u = np.where(pick_s, f"supplement_{supp_route_label}", base_dec.trigger_source)
        max_u = np.where(base_dec.scorable, base_dec.max_score, supp_dec.max_score)

    return CycleDecisionV2(
        machine=base_dec.machine,
        route=route,
        config_id=config_id,
        cycle_idx=base_dec.cycle_idx.copy(),
        scorable=sc_u,
        alarm=al_u,
        decision_status=np.where(al_u, "alarm", np.where(sc_u, "normal", "insufficient_info")).astype(object),
        max_score=max_u.astype(np.float64),
        first_alarm_rel_t0_s=rel_u.astype(np.float64),
        first_alarm_obs_time_s=obs_u.astype(np.float64),
        first_alarm_arrival_time_s=arr_u.astype(np.float64),
        first_alarm_abs_time_s=abs_u.astype(np.float64),
        first_alarm_stage=st_u.astype(object),
        first_alarm_branch=br_u.astype(object),
        first_alarm_timing_label=tl_u.astype(object),
        trigger_source=trig_u.astype(object),
        fallback_used=base_dec.fallback_used | supp_dec.fallback_used,
        unscorable_reason=np.where(sc_u, "", base_dec.unscorable_reason).astype(object),
        thresholds=base_dec.thresholds.copy(),
        threshold=base_dec.threshold,
        state_versions=base_dec.state_versions.copy(),
        calibration_status=base_dec.calibration_status if supp_applicable else supp_reason,
        rank_resolution_sufficient=base_dec.rank_resolution_sufficient,
    )


def _evaluate_combo_pair(
    ctx: MachineReplayContext,
    a_cfg: RouteConfigSpec,
    a_fit_sc: pd.DataFrame,
    a_cal_sc: pd.DataFrame,
    a_eval_sc: pd.DataFrame,
    a_cal_state: JointCalibrationState,
    a_t0_dec: CycleDecisionV2,
    a_t2_dec: CycleDecisionV2,
    b_model_route: str,
    b_cfg: RouteConfigSpec,
    b_fit_res: RouteFitResult,
    b_fit_sc: pd.DataFrame,
    b_cal_sc: pd.DataFrame,
    b_eval_sc: pd.DataFrame,
    b_t0_art: FrozenRunArtifact,
    b_t2_art: FrozenRunArtifact,
    core_cfg: Mapping[str, Any],
    pol_e1: AdaptiveThresholdPolicy,
    t0_spec: ThresholdPolicySpec,
    t2_spec: ThresholdPolicySpec,
) -> list[FrozenRunArtifact]:
    """Construct fit-scaled joint_recal, same_scale_branch_drop, and strong_signal_priority runs."""
    mc = ctx.machine
    out_arts: list[FrozenRunArtifact] = []
    combo_cid = f"A_rt_r20+{b_cfg.config_id}"
    combo_spec = RouteConfigSpec(
        route="COMBO",
        config_id=combo_cid,
        input_group=f"rt_r20+{b_cfg.input_group}",
        is_default_start=False,
        complexity_dim=1 + int(b_cfg.complexity_dim),
        requires_valve_p4a=b_cfg.requires_valve_p4a,
        requires_valve_p3b=b_cfg.requires_valve_p3b,
        uses_early_branch=True,
        uses_late_branch=b_cfg.uses_late_branch,
        params={"scale_mode": "fit_branch_robust", "control_only": False},
    )

    if b_fit_res.applicable:
        # Order-invariant concat: branch scaling uses per-cycle/branch max & quantiles and
        # aggregation sorts chronologically via np.lexsort with deterministic branch tie-break.
        f_join = pd.concat([a_fit_sc, b_fit_sc], ignore_index=True)
        c_join = pd.concat([a_cal_sc, b_cal_sc], ignore_index=True)
        e_join = pd.concat([a_eval_sc, b_eval_sc], ignore_index=True)

        cal_join = calibrate_joint_scores_v2(
            f_join,
            c_join,
            ctx.fit_in,
            ctx.cal_in,
            combo_spec,
            core_cfg,
            fit_applicable=True,
            with_fallback=False,
            fold_id=0,
        )
        cal_max_j = compute_whole_cycle_max_scores_v2(c_join, ctx.cal_in, cal_join.branch_scales)
        prep_e_j = prepare_score_frame_v2(e_join, ctx.eval_in, cal_join.branch_scales)
        pre_dec_j = aggregate_cycle_decisions_v2(e_join, ctx.eval_in, cal_join, _prepared=prep_e_j)
        ev_max_j = pre_dec_j.max_score.astype(np.float64)
        ev_sc_j = pre_dec_j.scorable.astype(bool)

        for pol_spec in (t0_spec, t2_spec):
            applied = _apply_policy_to_cached_scores(
                f_join,
                c_join,
                e_join,
                ctx.fit_in,
                ctx.cal_in,
                ctx.eval_in,
                cal_join,
                pol_e1,
                pol_spec,
                init_hist_use_fit=False,
                cal_max=cal_max_j,
                eval_max=ev_max_j,
                eval_scorable=ev_sc_j,
                prepared_eval=prep_e_j,
            )
            out_arts.append(
                FrozenRunArtifact(
                    suite="COMBO",
                    machine=mc,
                    route=f"A+{b_model_route}",
                    config_id=combo_cid,
                    input_group=combo_spec.input_group,
                    complexity_dim=combo_spec.complexity_dim,
                    control_only=False,
                    policy_id=pol_spec.policy_id,
                    eval_variant="native",
                    branch_mode="joint_recal",
                    decisions=applied["decisions"],
                    calibration=cal_join,
                    fit_applicable=True,
                    fit_status="ok",
                    fit_reason="ok",
                    eval_max_scores=ev_max_j,
                )
            )
        del f_join, c_join, e_join, prep_e_j
    else:
        na_dec = aggregate_cycle_decisions_v2(
            build_not_applicable_score_frame_v2(ctx.eval_in, combo_spec, b_fit_res.reason or "not_applicable"),
            ctx.eval_in,
            JointCalibrationState(
                machine=mc,
                route=f"A+{b_model_route}",
                config_id=combo_cid,
                version_key=f"{mc}|{combo_cid}|na",
                scale_mode="fit_branch_robust",
                branch_scales={},
                threshold=float("nan"),
                alpha=float(core_cfg["calibration"]["alpha"]),
                cal_n_scorable=0,
                cal_rank=0,
                rank_resolution_sufficient=False,
                calibration_status="not_applicable",
            ),
        )
        for pol_spec in (t0_spec, t2_spec):
            out_arts.append(
                FrozenRunArtifact(
                    suite="COMBO",
                    machine=mc,
                    route=f"A+{b_model_route}",
                    config_id=combo_cid,
                    input_group=combo_spec.input_group,
                    complexity_dim=combo_spec.complexity_dim,
                    control_only=False,
                    policy_id=pol_spec.policy_id,
                    eval_variant="native",
                    branch_mode="joint_recal",
                    decisions=na_dec,
                    calibration=b_t0_art.calibration,
                    fit_applicable=False,
                    fit_status=b_fit_res.status,
                    fit_reason=b_fit_res.reason,
                    eval_max_scores=na_dec.max_score.astype(np.float64),
                )
            )

    # Strong-signal priority: preserve A_rt_r20 alarms identically, supplement only by candidate.
    for pol_spec, a_dec, b_art in (
        (t0_spec, a_t0_dec, b_t0_art),
        (t2_spec, a_t2_dec, b_t2_art),
    ):
        prio_dec = _build_strong_signal_priority_decision(
            a_dec,
            b_art.decisions,
            route=f"A+{b_model_route}",
            config_id=f"PRIO({combo_cid})",
            supp_route_label=b_model_route,
            supp_applicable=b_art.fit_applicable,
            supp_reason=b_art.fit_reason,
        )
        out_arts.append(
            FrozenRunArtifact(
                suite="COMBO",
                machine=mc,
                route=f"A+{b_model_route}",
                config_id=f"PRIO({combo_cid})",
                input_group=combo_spec.input_group,
                complexity_dim=combo_spec.complexity_dim,
                control_only=False,
                policy_id=pol_spec.policy_id,
                eval_variant="native",
                branch_mode="strong_signal_priority",
                decisions=prio_dec,
                calibration=a_cal_state if not b_art.fit_applicable else b_t0_art.calibration,
                fit_applicable=True,
                fit_status="ok" if b_art.fit_applicable else "a_only_fallback",
                fit_reason="ok" if b_art.fit_applicable else b_fit_res.reason,
                eval_max_scores=prio_dec.max_score.astype(np.float64),
            )
        )
    return out_arts


def _verify_integrated_label_isolation(core_cfg: Mapping[str, Any], seed: int = 42) -> dict[str, Any]:
    """Verify full E1+E2+E4 integrated replay produces identical predictions when labels are deleted or permuted."""
    fx = make_replay_v2_fixture(machine="CU109", seed=seed + 7, cfg=core_cfg)
    tel_orig = fx.telemetry
    fit_m = fx.fit_mask
    cal_m = fx.cal_mask
    eval_m = fx.eval_mask

    tcfg = load_threshold_v2_config()
    pol_e1 = make_threshold_policy(tcfg)
    t2_spec = next(p for p in pol_e1.list_policies() if p.policy_id == "T2_quarantine_w200")
    res_model = make_residual_model()
    res_spec = next(c for c in res_model.list_configs() if c.config_id == "R_temp_up_joint")
    e4_model = make_regime_model()
    e4_spec = next(c for c in e4_model.list_configs() if c.config_id == "E4_dual_parallel_w200")

    def _run_on_y(y_vec: np.ndarray) -> dict[str, Any]:
        t_mod = MachineTelemetry(
            machine=tel_orig.machine,
            starts=tel_orig.starts,
            cycle_idx=tel_orig.cycle_idx,
            y=y_vec,
            days=tel_orig.days,
            dates=tel_orig.dates,
            pressure=tel_orig.pressure,
            temp=tel_orig.temp,
            temp_is_fresh=tel_orig.temp_is_fresh,
            valve=tel_orig.valve,
            valve_source=tel_orig.valve_source,
            temp_source_type=tel_orig.temp_source_type,
            epoch_sec=tel_orig.epoch_sec,
        )
        t_blind = _mask_telemetry_labels(t_mod)
        fref = fit_joint_reference(t_blind, fit_m, core_cfg)
        full_in = build_replay_input_v2(t_blind, fref, core_cfg, include_observations=True)
        fit_i = full_in.subset(fit_m, split_role="fit", fold_id=0)
        cal_i = full_in.subset(cal_m, split_role="cal", fold_id=0)
        eval_i = full_in.subset(eval_m, split_role="eval", fold_id=0)

        r_fit = res_model.fit(fit_i, res_spec, seed=seed)
        r_f = res_model.score(fit_i, r_fit)
        r_c = res_model.score(cal_i, r_fit)
        r_e = res_model.score(eval_i, r_fit)
        r_cal = calibrate_joint_scores_v2(r_f, r_c, fit_i, cal_i, res_spec, core_cfg, fit_applicable=r_fit.applicable)
        r_out = _apply_policy_to_cached_scores(r_f, r_c, r_e, fit_i, cal_i, eval_i, r_cal, pol_e1, t2_spec, init_hist_use_fit=False)

        ctx_s = MachineReplayContext(
            machine="CU109",
            is_dev=True,
            is_shift_stress=False,
            fit_in=fit_i,
            cal_in=cal_i,
            eval_in=eval_i,
            fit_in_no_obs=fit_i,
            cal_in_no_obs=cal_i,
            eval_in_no_obs=eval_i,
            e4_fit_singles=fit_i.iter_single_cycle_inputs(split_role="fit", fold_id=0),
            e4_cal_singles=cal_i.iter_single_cycle_inputs(split_role="cal", fold_id=0),
            e4_eval_singles=eval_i.iter_single_cycle_inputs(split_role="eval", fold_id=0),
        )
        e4_out = _run_e4_machine(
            ctx_s,
            e4_model,
            core_cfg,
            pol_e1,
            pol_e1.list_policies()[0],
            t2_spec,
            seed=seed,
            config_ids=(e4_spec.config_id,),
        )
        return {
            "res_alarm": r_out["decisions"].alarm,
            "res_thr": r_out["decisions"].thresholds,
            "e4_alarm": e4_out["artifacts"][0].decisions.alarm,
            "e4_tl": e4_out["regime_timelines"],
        }

    rng = np.random.default_rng(seed + 99)
    res_o = _run_on_y(tel_orig.y)
    res_z = _run_on_y(np.zeros_like(tel_orig.y))
    res_p = _run_on_y(rng.permutation(tel_orig.y))

    diffs = 0
    for other in (res_z, res_p):
        if not np.array_equal(res_o["res_alarm"], other["res_alarm"]):
            diffs += 1
        if not np.allclose(res_o["res_thr"], other["res_thr"], equal_nan=True):
            diffs += 1
        if not np.array_equal(res_o["e4_alarm"], other["e4_alarm"]):
            diffs += 1
        if not res_o["e4_tl"].equals(other["e4_tl"]):
            diffs += 1
    return {
        "check": "integrated_e1_e2_e4_label_delete_and_permute_invariance",
        "diffs": int(diffs),
        "passed": bool(diffs == 0),
    }


def _read_checkpoint_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _concat_nonempty_parquets(paths: Sequence[Path]) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in paths if p.exists()]
    non_empty = [d for d in parts if not d.empty]
    return pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()


def _run_machine_label_blind(
    mc: str,
    ctx: MachineReplayContext,
    *,
    root: Path,
    core_cfg: Mapping[str, Any],
    tcfg: Mapping[str, Any],
    pol_e1: AdaptiveThresholdPolicy,
    e1_specs: Sequence[ThresholdPolicySpec],
    t0_spec: ThresholdPolicySpec,
    t1_spec: ThresholdPolicySpec,
    t2_spec: ThresholdPolicySpec,
    rt_model: RealTimeRouteAModel,
    rt_configs: Sequence[RouteConfigSpec],
    cfg_a_r20: RouteConfigSpec,
    resid_model: ResidualModelV2 | None,
    resid_model_cfg: Mapping[str, Any],
    md_adapter: V1RouteAdapter | None,
    gmm_adapter: V1RouteAdapter | None,
    fpca_adapter: V1RouteAdapter | None,
    e4_model: StreamingRegimeV2Model | None,
    run_a: bool,
    run_b: bool,
    run_c: bool,
    run_d: bool,
    run_resid: bool,
    include_stress_tests: bool,
    use_seed: int,
    timer: _TimingRecorder,
) -> dict[str, Any]:
    """Execute strictly label-blind E1-E5 pipelines on a single machine."""
    LOGGER.info("[%s] Running strictly label-blind E1-E5 pipeline", mc)
    mc_artifacts: list[FrozenRunArtifact] = []
    mc_e1_timeline_parts: list[pd.DataFrame] = []
    mc_e4_timeline_parts: list[pd.DataFrame] = []
    mc_e4_contam_parts: list[pd.DataFrame] = []
    mc_e2_cv_rows: list[dict[str, Any]] = []
    mc_e3_cross_by_mc_cfg: list[dict[str, Any]] = []
    mc_e1_stress_bundles: list[dict[str, Any]] = []

    combo_target_res_cids = {
        "R_temp_up_peak",
        "R_temp_up_cusum",
        "R_temp_up_joint",
        "R_temp_down_joint",
        "R_press_drop_peak",
        "R_press_drop_joint",
        "R_valve_excess_joint",
        "R_tp_pprog_joint",
        "R_tp_time_ctrl",
    }
    keep_a_scores_for_combo = bool(run_b or run_c or run_d or run_resid)

    a_r20_fit_sc = a_r20_cal_sc = a_r20_eval_sc = pd.DataFrame()
    a_r20_cal_state: JointCalibrationState | None = None
    a_r20_t0_dec: CycleDecisionV2 | None = None
    a_r20_t2_dec: CycleDecisionV2 | None = None

    if run_a or run_resid or run_b or run_c or run_d or (e4_model is not None):
        for c_spec in rt_configs:
            t_cfg0 = time.perf_counter()
            fit_r = rt_model.fit(ctx.fit_in, c_spec, seed=use_seed)
            f_sc = rt_model.score(ctx.fit_in, fit_r)
            c_sc = rt_model.score(ctx.cal_in, fit_r)
            e_sc = rt_model.score(ctx.eval_in, fit_r)
            validate_per_time_scores_v2(e_sc, ctx.eval_in, c_spec)

            cal_st = calibrate_joint_scores_v2(
                f_sc, c_sc, ctx.fit_in, ctx.cal_in, c_spec, core_cfg,
                fit_applicable=fit_r.applicable, with_fallback=False, fold_id=0,
            )
            f_max = compute_whole_cycle_max_scores_v2(f_sc, ctx.fit_in, cal_st.branch_scales)
            c_max = compute_whole_cycle_max_scores_v2(c_sc, ctx.cal_in, cal_st.branch_scales)
            prep_e = prepare_score_frame_v2(e_sc, ctx.eval_in, cal_st.branch_scales)
            pre_e = aggregate_cycle_decisions_v2(e_sc, ctx.eval_in, cal_st, _prepared=prep_e)
            e_max = pre_e.max_score.astype(np.float64)
            e_sc_m = pre_e.scorable.astype(bool)

            if c_spec.config_id == "A_rt_r20":
                if keep_a_scores_for_combo:
                    a_r20_fit_sc, a_r20_cal_sc, a_r20_eval_sc = f_sc, c_sc, e_sc
                a_r20_cal_state = cal_st

                pol_list_e1 = e1_specs if include_stress_tests else [t0_spec, t1_spec, t2_spec]
                for sp in pol_list_e1:
                    app = _apply_policy_to_cached_scores(
                        f_sc, c_sc, e_sc, ctx.fit_in, ctx.cal_in, ctx.eval_in,
                        cal_st, pol_e1, sp, init_hist_use_fit=True,
                        fit_max=f_max, cal_max=c_max, eval_max=e_max, eval_scorable=e_sc_m,
                        prepared_eval=prep_e,
                    )
                    if not app["timeline"].empty:
                        mc_e1_timeline_parts.append(app["timeline"])
                    dec_sp: CycleDecisionV2 = app["decisions"]
                    if sp.policy_id == "T0_fixed_h0":
                        a_r20_t0_dec = dec_sp
                    elif sp.policy_id == "T2_quarantine_w200":
                        a_r20_t2_dec = dec_sp

                    cut_decs_a: dict[int, CycleDecisionV2] = {}
                    if sp.policy_id in ("T0_fixed_h0", "T2_quarantine_w200"):
                        thr_a = dec_sp.thresholds
                        sv_a = dec_sp.state_versions
                        for cut in (10, 20, 30):
                            cut_decs_a[cut] = aggregate_cycle_decisions_v2(
                                e_sc, ctx.eval_in, cal_st, max_rel_t0_s=float(cut),
                                max_arrival_rel_t0_s=float(cut),
                                thresholds_by_cycle=thr_a, state_versions_by_cycle=sv_a,
                                _prepared=prep_e,
                            )

                    mc_artifacts.append(
                        FrozenRunArtifact(
                            suite="E1" if sp.policy_id in ("T1_rolling_all_w200", "T2_quarantine_w50", "T2_quarantine_w100") else "E5",
                            machine=mc,
                            route="A",
                            config_id=c_spec.config_id,
                            input_group=c_spec.input_group,
                            complexity_dim=c_spec.complexity_dim,
                            control_only=bool(c_spec.params.get("control_only", False)),
                            policy_id=sp.policy_id,
                            eval_variant="native",
                            branch_mode="standalone",
                            decisions=dec_sp,
                            calibration=cal_st,
                            fit_applicable=fit_r.applicable,
                            fit_status=fit_r.status,
                            fit_reason=fit_r.reason,
                            eval_max_scores=e_max,
                            cutoff_decisions=cut_decs_a,
                            extra={"stream_res": app["stream_res"]},
                        )
                    )

                if include_stress_tests:
                    scfg = tcfg["stress_tests"]
                    cal_days_arr = ctx.cal_in.cycles["day"].to_numpy(dtype=np.int64)
                    ev_cids_arr = ctx.eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
                    init_h = np.concatenate([f_max[np.isfinite(f_max)], c_max[np.isfinite(c_max)]])
                    for sp in (t0_spec, t1_spec, t2_spec):
                        tk = stress_remove_top_cal_scores(
                            mc, c_spec.config_id, c_max, e_max, sp, policy=pol_e1,
                            fit_history_scores=f_max, eval_scorable=e_sc_m,
                            eval_cycle_idx=ev_cids_arr, version_key=cal_st.version_key,
                            remove_top_k=scfg["remove_top_k"],
                        )
                        lo = stress_leave_one_cal_day_out(
                            mc, c_spec.config_id, c_max, cal_days_arr, e_max, sp, policy=pol_e1,
                            fit_history_scores=f_max, eval_scorable=e_sc_m,
                            eval_cycle_idx=ev_cids_arr, version_key=cal_st.version_key,
                        )
                        inj = stress_inject_consecutive_high_scores(
                            mc, c_spec.config_id, c_max, init_h, e_max, sp, policy=pol_e1,
                            eval_scorable=e_sc_m, eval_cycle_idx=ev_cids_arr,
                            version_key=cal_st.version_key,
                            burst_lengths=scfg["inject_burst_lengths"],
                            injected_score=float(scfg["inject_score_temp_c"]),
                            inject_pos=int(scfg["inject_position"]),
                            recovery_atol=float(scfg["recovery_atol"]),
                        )
                        mc_e1_stress_bundles.append(
                            {
                                "machine": mc,
                                "is_shift_stress": ctx.is_shift_stress,
                                "policy_id": sp.policy_id,
                                "topk": tk,
                                "lodo": lo,
                                "inject": inj,
                            }
                        )

                drop_spec = RouteConfigSpec(
                    route="A", config_id="A_rt_r20_fit_robust_ctrl", input_group="rt_r20",
                    is_default_start=False, complexity_dim=1,
                    params={"max_tau_s": 20, "obs_mode": "all_valid_obs", "scale_mode": "fit_branch_robust", "control_only": True},
                )
                cal_drop = calibrate_joint_scores_v2(
                    f_sc, c_sc, ctx.fit_in, ctx.cal_in, drop_spec, core_cfg,
                    fit_applicable=True, with_fallback=False, fold_id=0,
                )
                drop_c_max = compute_whole_cycle_max_scores_v2(c_sc, ctx.cal_in, cal_drop.branch_scales)
                prep_drop_e = prepare_score_frame_v2(e_sc, ctx.eval_in, cal_drop.branch_scales)
                pre_drop_e = aggregate_cycle_decisions_v2(e_sc, ctx.eval_in, cal_drop, _prepared=prep_drop_e)
                drop_e_max = pre_drop_e.max_score.astype(np.float64)
                drop_e_sc = pre_drop_e.scorable.astype(bool)
                for pol_sp in (t0_spec, t2_spec):
                    app_d = _apply_policy_to_cached_scores(
                        f_sc, c_sc, e_sc, ctx.fit_in, ctx.cal_in, ctx.eval_in,
                        cal_drop, pol_e1, pol_sp, init_hist_use_fit=False,
                        cal_max=drop_c_max, eval_max=drop_e_max, eval_scorable=drop_e_sc,
                        prepared_eval=prep_drop_e,
                    )
                    mc_artifacts.append(
                        FrozenRunArtifact(
                            suite="COMBO", machine=mc, route="A", config_id=drop_spec.config_id,
                            input_group=drop_spec.input_group, complexity_dim=1, control_only=True,
                            policy_id=pol_sp.policy_id, eval_variant="native", branch_mode="same_scale_branch_drop",
                            decisions=app_d["decisions"], calibration=cal_drop,
                            fit_applicable=True, fit_status="ok", fit_reason="ok",
                            eval_max_scores=app_d["eval_max"],
                        )
                    )
                del prep_drop_e
            elif run_a:
                pols_other = [t0_spec] if c_spec.params.get("control_only", False) else [t0_spec, t2_spec]
                for sp in pols_other:
                    app = _apply_policy_to_cached_scores(
                        f_sc, c_sc, e_sc, ctx.fit_in, ctx.cal_in, ctx.eval_in,
                        cal_st, pol_e1, sp, init_hist_use_fit=True,
                        fit_max=f_max, cal_max=c_max, eval_max=e_max, eval_scorable=e_sc_m,
                        prepared_eval=prep_e,
                    )
                    mc_artifacts.append(
                        FrozenRunArtifact(
                            suite="E5", machine=mc, route="A", config_id=c_spec.config_id,
                            input_group=c_spec.input_group, complexity_dim=c_spec.complexity_dim,
                            control_only=bool(c_spec.params.get("control_only", False)),
                            policy_id=sp.policy_id, eval_variant="native", branch_mode="standalone",
                            decisions=app["decisions"], calibration=cal_st,
                            fit_applicable=fit_r.applicable, fit_status=fit_r.status, fit_reason=fit_r.reason,
                            eval_max_scores=e_max,
                        )
                    )

            timer.record(
                machine=mc,
                phase="label_blind",
                route="A",
                config_id=c_spec.config_id,
                detail="rt_config_complete",
                elapsed_s=time.perf_counter() - t_cfg0,
                rows_fit=len(f_sc),
                rows_cal=len(c_sc),
                rows_eval=len(e_sc),
            )
            del prep_e, pre_e, f_max, c_max, e_max, e_sc_m
            if c_spec.config_id != "A_rt_r20" or not keep_a_scores_for_combo:
                del f_sc, c_sc, e_sc

    assert a_r20_t0_dec is not None and a_r20_t2_dec is not None and a_r20_cal_state is not None

    # ---- Route B / C / D (adapted v1 models under v2 causal replay & T0/T2) ----
    adapter_jobs: list[tuple[str, V1RouteAdapter, Sequence[bool]]] = []
    if md_adapter is not None:
        adapter_jobs.append(("B", md_adapter, (False,)))
    if gmm_adapter is not None:
        adapter_jobs.append(("C", gmm_adapter, (False,)))
    if fpca_adapter is not None:
        adapter_jobs.append(("D", fpca_adapter, (False, True)))

    for r_name, adapter, fb_modes in adapter_jobs:
        for c_spec in adapter.list_configs():
            t_cfg0 = time.perf_counter()
            is_ctrl = bool(c_spec.params.get("control_only", False))
            fit_r = adapter.fit(ctx.fit_in_no_obs, c_spec, seed=use_seed)
            raw_f = adapter.score(ctx.fit_in_no_obs, fit_r)
            raw_c = adapter.score(ctx.cal_in_no_obs, fit_r)
            raw_e = adapter.score(ctx.eval_in_no_obs, fit_r)
            validate_per_time_scores_v2(raw_e, ctx.eval_in_no_obs, c_spec)

            eval_rows_last = len(raw_e)
            for with_fb in fb_modes:
                if with_fb:
                    f_sc = resolve_causal_per_time_scores(raw_f, ctx.fit_in_no_obs, c_spec, allow_fallback=True)
                    c_sc = resolve_causal_per_time_scores(raw_c, ctx.cal_in_no_obs, c_spec, allow_fallback=True)
                    e_sc = resolve_causal_per_time_scores(raw_e, ctx.eval_in_no_obs, c_spec, allow_fallback=True)
                    ev_var = "with_causal_a_r20_fallback"
                else:
                    f_sc, c_sc, e_sc = raw_f, raw_c, raw_e
                    ev_var = "native"
                eval_rows_last = len(e_sc)

                cal_st = calibrate_joint_scores_v2(
                    f_sc, c_sc, ctx.fit_in_no_obs, ctx.cal_in_no_obs, c_spec, core_cfg,
                    fit_applicable=fit_r.applicable, with_fallback=with_fb, fold_id=0,
                )
                c_max = compute_whole_cycle_max_scores_v2(c_sc, ctx.cal_in_no_obs, cal_st.branch_scales)
                prep_e = prepare_score_frame_v2(e_sc, ctx.eval_in_no_obs, cal_st.branch_scales)
                pre_e = aggregate_cycle_decisions_v2(e_sc, ctx.eval_in_no_obs, cal_st, _prepared=prep_e)
                e_max = pre_e.max_score.astype(np.float64)
                e_sc_m = pre_e.scorable.astype(bool)

                run_pols = [t0_spec] if is_ctrl else [t0_spec, t2_spec]
                t0_art = t2_art = None
                for sp in run_pols:
                    app = _apply_policy_to_cached_scores(
                        f_sc, c_sc, e_sc, ctx.fit_in_no_obs, ctx.cal_in_no_obs, ctx.eval_in_no_obs,
                        cal_st, pol_e1, sp, init_hist_use_fit=False,
                        cal_max=c_max, eval_max=e_max, eval_scorable=e_sc_m,
                        prepared_eval=prep_e,
                    )
                    dec_sp: CycleDecisionV2 = app["decisions"]
                    cut_decs: dict[int, CycleDecisionV2] = {}
                    if c_spec.config_id in ("B_pair_base", "B_pair_early", "C_proc_k1_gmr", "C_proc_therm_k1_gmr", "D_temp_pc1_upward", "D_temp_pc3_joint"):
                        for cut in (10, 20, 30):
                            cut_decs[cut] = aggregate_cycle_decisions_v2(
                                e_sc, ctx.eval_in_no_obs, cal_st, max_rel_t0_s=float(cut),
                                max_arrival_rel_t0_s=float(cut),
                                thresholds_by_cycle=dec_sp.thresholds, state_versions_by_cycle=dec_sp.state_versions,
                                _prepared=prep_e,
                            )
                    art = FrozenRunArtifact(
                        suite="E5", machine=mc, route=r_name, config_id=c_spec.config_id,
                        input_group=c_spec.input_group, complexity_dim=c_spec.complexity_dim,
                        control_only=is_ctrl, policy_id=sp.policy_id, eval_variant=ev_var,
                        branch_mode="standalone", decisions=dec_sp, calibration=cal_st,
                        fit_applicable=fit_r.applicable, fit_status=fit_r.status, fit_reason=fit_r.reason,
                        eval_max_scores=e_max, cutoff_decisions=cut_decs,
                    )
                    mc_artifacts.append(art)
                    if sp.policy_id == "T0_fixed_h0":
                        t0_art = art
                    elif sp.policy_id == "T2_quarantine_w200":
                        t2_art = art

                if c_spec.config_id in ("B_pair_early", "B_press_base", "C_proc_therm_k1_gmr", "D_temp_pc3_joint") and not with_fb and t0_art is not None and t2_art is not None:
                    mc_artifacts.extend(
                        _evaluate_combo_pair(
                            ctx, cfg_a_r20, a_r20_fit_sc, a_r20_cal_sc, a_r20_eval_sc,
                            a_r20_cal_state, a_r20_t0_dec, a_r20_t2_dec, r_name, c_spec, fit_r, f_sc, c_sc, e_sc,
                            t0_art, t2_art, core_cfg, pol_e1, t0_spec, t2_spec,
                        )
                    )
                del prep_e, pre_e, f_sc, c_sc, e_sc

            timer.record(
                machine=mc,
                phase="label_blind",
                route=r_name,
                config_id=c_spec.config_id,
                detail=f"fb_modes={len(fb_modes)}",
                elapsed_s=time.perf_counter() - t_cfg0,
                rows_fit=len(raw_f),
                rows_cal=len(raw_c),
                rows_eval=eval_rows_last,
            )
            del raw_f, raw_c, raw_e

    # ---- Route RESID (E2/E3 ResidualModelV2 + cross-cycle CUSUM + A_rt combos) ----
    if resid_model is not None:
        default_tol_k = float(resid_model_cfg.get("cusum_tolerance_k", 0.5))
        default_gap_s = float(resid_model_cfg.get("long_stop_gap_s", 1800.0))
        resid_peak_arts: dict[str, FrozenRunArtifact] = {}
        resid_cusum_arts: dict[str, FrozenRunArtifact] = {}
        for c_spec in resid_model.list_configs():
            t_cfg0 = time.perf_counter()
            is_ctrl = bool(c_spec.params.get("control_only", False))
            fit_r = resid_model.fit(ctx.fit_in, c_spec, seed=use_seed)
            t_fit = time.perf_counter()
            stage_st = fit_r.diagnostics.get("stage_status", {})
            if isinstance(stage_st, Mapping):
                for st_key, st_info in stage_st.items():
                    mc_e2_cv_rows.append(
                        {
                            "machine": mc,
                            "config_id": c_spec.config_id,
                            "family_stage": str(st_key),
                            "applicable": bool(fit_r.applicable),
                            "stage_active": bool(st_info.get("active", False)),
                            "stage_status": str(st_info.get("status", "")),
                            "stage_reason": str(st_info.get("reason", "")),
                            "diagnostics_json": json.dumps(
                                {k: v for k, v in st_info.items() if k not in ("active", "status", "reason")},
                                default=str, ensure_ascii=False,
                            ),
                        }
                    )

            f_sc = resid_model.score(ctx.fit_in, fit_r)
            c_sc = resid_model.score(ctx.cal_in, fit_r)
            e_sc = resid_model.score(ctx.eval_in, fit_r)
            validate_per_time_scores_v2(e_sc, ctx.eval_in, c_spec)
            t_score = time.perf_counter()

            cal_st = calibrate_joint_scores_v2(
                f_sc, c_sc, ctx.fit_in, ctx.cal_in, c_spec, core_cfg,
                fit_applicable=fit_r.applicable, with_fallback=False, fold_id=0,
            )
            c_max = compute_whole_cycle_max_scores_v2(c_sc, ctx.cal_in, cal_st.branch_scales)
            prep_e = prepare_score_frame_v2(e_sc, ctx.eval_in, cal_st.branch_scales)
            pre_e = aggregate_cycle_decisions_v2(e_sc, ctx.eval_in, cal_st, _prepared=prep_e)
            e_max = pre_e.max_score.astype(np.float64)
            e_sc_m = pre_e.scorable.astype(bool)

            t0_art = t2_art = None
            for sp in (t0_spec, t2_spec):
                app = _apply_policy_to_cached_scores(
                    f_sc, c_sc, e_sc, ctx.fit_in, ctx.cal_in, ctx.eval_in,
                    cal_st, pol_e1, sp, init_hist_use_fit=False,
                    cal_max=c_max, eval_max=e_max, eval_scorable=e_sc_m,
                    prepared_eval=prep_e,
                )
                dec_sp = app["decisions"]
                cut_decs_r: dict[int, CycleDecisionV2] = {}
                for cut in (10, 20, 30):
                    cut_decs_r[cut] = aggregate_cycle_decisions_v2(
                        e_sc, ctx.eval_in, cal_st, max_rel_t0_s=float(cut),
                        max_arrival_rel_t0_s=float(cut),
                        thresholds_by_cycle=dec_sp.thresholds, state_versions_by_cycle=dec_sp.state_versions,
                        _prepared=prep_e,
                    )
                art = FrozenRunArtifact(
                    suite="E2_E3", machine=mc, route="RESID", config_id=c_spec.config_id,
                    input_group=c_spec.input_group, complexity_dim=c_spec.complexity_dim,
                    control_only=is_ctrl, policy_id=sp.policy_id, eval_variant="native",
                    branch_mode="standalone", decisions=dec_sp, calibration=cal_st,
                    fit_applicable=fit_r.applicable, fit_status=fit_r.status, fit_reason=fit_r.reason,
                    eval_max_scores=e_max, cutoff_decisions=cut_decs_r,
                )
                mc_artifacts.append(art)
                if sp.policy_id == "T0_fixed_h0":
                    t0_art = art
                elif sp.policy_id == "T2_quarantine_w200":
                    t2_art = art
            if c_spec.config_id == "R_temp_up_peak" and t0_art is not None and t2_art is not None:
                resid_peak_arts = {"T0_fixed_h0": t0_art, "T2_quarantine_w200": t2_art}
            elif c_spec.config_id == "R_temp_up_cusum" and t0_art is not None and t2_art is not None:
                resid_cusum_arts = {"T0_fixed_h0": t0_art, "T2_quarantine_w200": t2_art}

            if c_spec.config_id in combo_target_res_cids and t0_art is not None and t2_art is not None:
                mc_artifacts.extend(
                    _evaluate_combo_pair(
                        ctx, cfg_a_r20, a_r20_fit_sc, a_r20_cal_sc, a_r20_eval_sc,
                        a_r20_cal_state, a_r20_t0_dec, a_r20_t2_dec, "RESID", c_spec, fit_r, f_sc, c_sc, e_sc,
                        t0_art, t2_art, core_cfg, pol_e1, t0_spec, t2_spec,
                    )
                )
            t_pol = time.perf_counter()

            # E3 cross-cycle exploration strictly saved BEFORE label join.
            # Extract per-cycle summary_z once with score_cross_cycle(..., allow=True),
            # then reuse summary_z + control_temp_rise_z directly for allow=False.
            if c_spec.config_id in ("R_temp_up_joint", "R_press_drop_joint", "R_tp_pprog_joint"):
                cc_cal_true = resid_model.score_cross_cycle(
                    ctx.cal_in, fit_r, allow_unconfirmed_machine_segments=True
                )
                cc_ev_true = resid_model.score_cross_cycle(
                    ctx.eval_in, fit_r, allow_unconfirmed_machine_segments=True
                )
                is_fit_ok_r = bool(fit_r.applicable and isinstance(fit_r.state, FittedResidualModelState))
                tol_k = float(fit_r.state.cusum_tolerance_k) if is_fit_ok_r else float(c_spec.params.get("cusum_tolerance_k", default_tol_k))
                gap_s = float(c_spec.params.get("long_stop_gap_s", default_gap_s))
                cc_cal_false = compute_cross_cycle_cusum(
                    ctx.cal_in.cycles,
                    cc_cal_true["summary_z"].to_numpy(dtype=np.float64),
                    tolerance_k=tol_k,
                    long_stop_gap_s=gap_s,
                    allow_unconfirmed_machine_segments=False,
                    control_temp_rise_z=(cc_cal_true["control_temp_rise_z"].to_numpy(dtype=np.float64) if is_fit_ok_r else None),
                )
                cc_ev_false = compute_cross_cycle_cusum(
                    ctx.eval_in.cycles,
                    cc_ev_true["summary_z"].to_numpy(dtype=np.float64),
                    tolerance_k=tol_k,
                    long_stop_gap_s=gap_s,
                    allow_unconfirmed_machine_segments=False,
                    control_temp_rise_z=(cc_ev_true["control_temp_rise_z"].to_numpy(dtype=np.float64) if is_fit_ok_r else None),
                )
                for seg_allow, cc_cal, cc_ev in ((False, cc_cal_false, cc_ev_false), (True, cc_cal_true, cc_ev_true)):
                    for col_sig, label_sig in (("cross_cusum", "resid_cross_cusum"), ("cross_temp_rise_cusum", "control_temp_rise_cusum")):
                        c_vals = cc_cal[col_sig].to_numpy(dtype=np.float64)
                        e_vals = cc_ev[col_sig].to_numpy(dtype=np.float64)
                        thr_cc, n_cc, rank_cc, suff_cc = calibrate_order_stat_threshold(
                            c_vals, float(core_cfg["calibration"]["alpha"]), int(core_cfg["calibration"]["min_cal_rank_n"])
                        )
                        e_scorable_cc = np.isfinite(e_vals)
                        e_alarm_cc = e_scorable_cc & math.isfinite(thr_cc) & (e_vals > thr_cc)
                        mc_e3_cross_by_mc_cfg.append(
                            {
                                "machine": mc,
                                "config_id": c_spec.config_id,
                                "signal": label_sig,
                                "allow_unconfirmed_machine_segments": bool(seg_allow),
                                "identity_confirmed_n": int(cc_ev["identity_confirmed"].sum()) if not cc_ev.empty else 0,
                                "n_segments": int(cc_ev["segment_id"].nunique()) if not cc_ev.empty else 0,
                                "threshold": float(thr_cc),
                                "cal_n_scorable": int(n_cc),
                                "cal_rank": int(rank_cc),
                                "rank_sufficient": bool(suff_cc),
                                "scorable_cc": e_scorable_cc,
                                "alarm_cc": e_alarm_cc,
                                "scores_cc": e_vals,
                            }
                        )

            rows_f_len, rows_c_len, rows_e_len = len(f_sc), len(c_sc), len(e_sc)
            timer.record(
                machine=mc,
                phase="label_blind",
                route="RESID",
                config_id=c_spec.config_id,
                detail=(
                    f"fit={t_fit - t_cfg0:.3f}s score={t_score - t_fit:.3f}s "
                    f"cal_pol_combo={t_pol - t_score:.3f}s"
                ),
                elapsed_s=time.perf_counter() - t_cfg0,
                rows_fit=rows_f_len,
                rows_cal=rows_c_len,
                rows_eval=rows_e_len,
            )
            del f_sc, c_sc, e_sc, prep_e, pre_e, fit_r
            gc.collect()
        if resid_peak_arts and resid_cusum_arts:
            for pol_spec, a_dec_ref in ((t0_spec, a_r20_t0_dec), (t2_spec, a_r20_t2_dec)):
                p_art = resid_peak_arts.get(pol_spec.policy_id)
                c_art = resid_cusum_arts.get(pol_spec.policy_id)
                if p_art is None or c_art is None:
                    continue
                prio_pc = _build_strong_signal_priority_decision(
                    p_art.decisions,
                    c_art.decisions,
                    route="RESID",
                    config_id="PRIO(R_temp_up_peak+R_temp_up_cusum)",
                    supp_route_label="RESID_cusum",
                    supp_applicable=c_art.fit_applicable,
                    supp_reason=c_art.fit_reason,
                )
                mc_artifacts.append(
                    FrozenRunArtifact(
                        suite="COMBO",
                        machine=mc,
                        route="RESID",
                        config_id="PRIO(R_temp_up_peak+R_temp_up_cusum)",
                        input_group="temp_rise",
                        complexity_dim=2,
                        control_only=False,
                        policy_id=pol_spec.policy_id,
                        eval_variant="native",
                        branch_mode="strong_signal_priority",
                        decisions=prio_pc,
                        calibration=p_art.calibration,
                        fit_applicable=bool(p_art.fit_applicable),
                        fit_status=p_art.fit_status,
                        fit_reason=p_art.fit_reason,
                        eval_max_scores=prio_pc.max_score.astype(np.float64),
                    )
                )
                if a_dec_ref is not None and a_r20_cal_state is not None:
                    a_peak_dec = _build_strong_signal_priority_decision(
                        a_dec_ref,
                        p_art.decisions,
                        route="A+RESID",
                        config_id="PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
                        supp_route_label="RESID_peak",
                        supp_applicable=p_art.fit_applicable,
                        supp_reason=p_art.fit_reason,
                    )
                    a_peak_cusum_dec = _build_strong_signal_priority_decision(
                        a_peak_dec,
                        c_art.decisions,
                        route="A+RESID",
                        config_id="PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
                        supp_route_label="RESID_cusum",
                        supp_applicable=c_art.fit_applicable,
                        supp_reason=c_art.fit_reason,
                    )
                    any_res_ok = bool(p_art.fit_applicable or c_art.fit_applicable)
                    mc_artifacts.append(
                        FrozenRunArtifact(
                            suite="COMBO",
                            machine=mc,
                            route="A+RESID",
                            config_id="PRIO(A_rt_r20+R_temp_up_peak+R_temp_up_cusum)",
                            input_group="rt_r20+temp_rise",
                            complexity_dim=3,
                            control_only=False,
                            policy_id=pol_spec.policy_id,
                            eval_variant="native",
                            branch_mode="strong_signal_priority",
                            decisions=a_peak_cusum_dec,
                            calibration=a_r20_cal_state,
                            fit_applicable=True,
                            fit_status="ok" if any_res_ok else "a_only_fallback",
                            fit_reason="ok" if any_res_ok else f"{p_art.fit_reason};{c_art.fit_reason}",
                            eval_max_scores=a_peak_cusum_dec.max_score.astype(np.float64),
                        )
                    )
        resid_model.clear_caches()

    del a_r20_fit_sc, a_r20_cal_sc, a_r20_eval_sc

    # ---- Route E4 (StreamingRegimeV2Model + contamination audit) ----
    if e4_model is not None:
        e4_res = _run_e4_machine(
            ctx, e4_model, core_cfg, pol_e1, t0_spec, t2_spec, seed=use_seed, timer=timer
        )
        mc_artifacts.extend(e4_res["artifacts"])
        if not e4_res["regime_timelines"].empty:
            mc_e4_timeline_parts.append(e4_res["regime_timelines"])
        if not e4_res["threshold_timelines"].empty:
            mc_e1_timeline_parts.append(e4_res["threshold_timelines"])

        if include_stress_tests:
            t_contam0 = time.perf_counter()
            prefix_end = min(60, ctx.eval_in_no_obs.n_cycles)
            prefix_in = ctx.eval_in_no_obs.subset(np.arange(prefix_end, dtype=np.int64), split_role="eval", fold_id=0)
            contam_df = run_contamination_audit(
                ctx.fit_in_no_obs, ctx.cal_in_no_obs, prefix_in, core_cfg,
                model=e4_model, seed=use_seed,
            )
            if not contam_df.empty:
                contam_df["machine"] = mc
                mc_e4_contam_parts.append(contam_df)
            timer.record(
                machine=mc,
                phase="label_blind",
                route="E4",
                config_id="E4_contamination_audit",
                detail=f"prefix_cycles={prefix_end}",
                elapsed_s=time.perf_counter() - t_contam0,
                rows_eval=prefix_end,
            )

    mc_pred_df = _build_prediction_frame(mc_artifacts)
    mc_e1_tl_df = pd.concat(mc_e1_timeline_parts, ignore_index=True) if mc_e1_timeline_parts else pd.DataFrame()
    mc_e4_tl_df = pd.concat(mc_e4_timeline_parts, ignore_index=True) if mc_e4_timeline_parts else pd.DataFrame()
    mc_e4_contam_df = pd.concat(mc_e4_contam_parts, ignore_index=True) if mc_e4_contam_parts else pd.DataFrame()

    return {
        "artifacts": mc_artifacts,
        "e1_stress_bundles": mc_e1_stress_bundles,
        "e2_cv_rows": mc_e2_cv_rows,
        "e3_cross_by_mc_cfg": mc_e3_cross_by_mc_cfg,
        "pred_df": mc_pred_df,
        "e1_tl_df": mc_e1_tl_df,
        "e4_tl_df": mc_e4_tl_df,
        "e4_contam_df": mc_e4_contam_df,
    }


def _evaluate_machine_posthoc(
    mc: str,
    tel: MachineTelemetry,
    ctx: MachineReplayContext,
    blind_state: Mapping[str, Any],
    *,
    core_cfg: Mapping[str, Any],
    tcfg: Mapping[str, Any],
    e4_model: StreamingRegimeV2Model | None,
    shift_day: int,
    target_fp: float,
    use_seed: int,
    timer: _TimingRecorder,
) -> dict[str, Any]:
    """Run strictly post-hoc label join and metrics computation for one machine."""
    t_eval0 = time.perf_counter()
    gt = _build_ground_truth(tel, core_cfg)
    mc_artifacts: list[FrozenRunArtifact] = blind_state["artifacts"]
    mc_e1_stress_bundles: Sequence[dict[str, Any]] = blind_state["e1_stress_bundles"]
    mc_e3_cross_by_mc_cfg: Sequence[dict[str, Any]] = blind_state["e3_cross_by_mc_cfg"]

    a_ref_dec_by_pol: dict[str, CycleDecisionV2] = {
        art.policy_id: art.decisions
        for art in mc_artifacts
        if art.route == "A" and art.config_id == "A_rt_r20" and art.branch_mode == "standalone"
    }

    mc_e1_policy_rows: list[dict[str, Any]] = []
    mc_e1_weekly_rows: list[dict[str, Any]] = []
    mc_e1_blocked_parts: list[pd.DataFrame] = []

    t0_ref_art = next(
        (
            a for a in mc_artifacts
            if a.route == "A" and a.config_id == "A_rt_r20" and a.policy_id == "T0_fixed_h0" and a.branch_mode == "standalone"
        ),
        None,
    )
    t0_alarm_ref = t0_ref_art.decisions.alarm if t0_ref_art is not None else None
    for art in mc_artifacts:
        if art.route != "A" or art.config_id != "A_rt_r20" or art.branch_mode != "standalone":
            continue
        sr = art.extra.get("stream_res")
        if sr is None:
            continue
        ev_e1 = evaluate_threshold_stream_metrics(
            sr, gt.y_eval, gt.ev_ids_eval, gt.is_first_eval,
            eval_days=gt.eval_days, shift_day=shift_day if ctx.is_shift_stress else None,
            ref_t0_alarm=t0_alarm_ref, target_fp_per_1000=target_fp,
        )
        mc_e1_policy_rows.append(ev_e1["metrics"])
        if not ev_e1["blocked_first_tires"].empty:
            mc_e1_blocked_parts.append(ev_e1["blocked_first_tires"])

        for w_name in WEEKLY_WINDOW_NAMES:
            wm = gt.weekly_eval_masks[w_name]
            if not np.any(wm):
                continue
            ref_dec = a_ref_dec_by_pol.get("T0_fixed_h0")
            pm_w = compute_phase4_metrics(
                ctx.eval_in.cycles, gt.y_eval, art.decisions, wm,
                gt.ev_ids_eval, gt.is_first_eval, gt.pos_seq_eval, core_cfg,
                calibration=art.calibration, ref_decisions=ref_dec,
            )
            mc_e1_weekly_rows.append(
                _enrich_metrics_row(
                    pm_w, suite="E1", window_name=w_name, policy_id=art.policy_id,
                    eval_variant="native", input_group=art.input_group, complexity_dim=1,
                )
            )

    mc_stress_topk_rows: list[dict[str, Any]] = []
    mc_stress_lodo_rows: list[dict[str, Any]] = []
    mc_stress_inject_rows: list[dict[str, Any]] = []
    s_day = shift_day if ctx.is_shift_stress else None
    for item in mc_e1_stress_bundles:
        tk_df: pd.DataFrame = item["topk"]["summary"]
        tk_runs: Mapping[int, dict[str, Any]] = item["topk"]["runs_by_k"]
        tk_base = np.asarray(tk_runs[0]["alarm"], dtype=bool) if 0 in tk_runs else None
        for row_d in tk_df.to_dict(orient="records"):
            k_val = int(row_d["remove_k"])
            sr_k = tk_runs.get(k_val)
            if sr_k is not None:
                ev_m = evaluate_threshold_stream_metrics(
                    sr_k, gt.y_eval, gt.ev_ids_eval, gt.is_first_eval,
                    eval_days=gt.eval_days, shift_day=s_day,
                    ref_t0_alarm=tk_base, ref_label="k0", target_fp_per_1000=target_fp,
                )["metrics"]
                row_d.update(ev_m)
            row_d["stress_test"] = "remove_top_cal_scores"
            mc_stress_topk_rows.append(row_d)

        lo_df: pd.DataFrame = item["lodo"]["summary"]
        lo_runs: Mapping[str, dict[str, Any]] = item["lodo"]["runs_by_day"]
        lo_base = np.asarray(lo_runs["none"]["alarm"], dtype=bool) if "none" in lo_runs else None
        for row_d in lo_df.to_dict(orient="records"):
            d_key = str(row_d["left_out_day"])
            sr_d = lo_runs.get(d_key)
            if sr_d is not None:
                ev_m = evaluate_threshold_stream_metrics(
                    sr_d, gt.y_eval, gt.ev_ids_eval, gt.is_first_eval,
                    eval_days=gt.eval_days, shift_day=s_day,
                    ref_t0_alarm=lo_base, ref_label="none", target_fp_per_1000=target_fp,
                )["metrics"]
                row_d.update(ev_m)
            row_d["stress_test"] = "leave_one_cal_day_out"
            mc_stress_lodo_rows.append(row_d)

        inj_df: pd.DataFrame = item["inject"]["summary"]
        inj_runs: Mapping[int, dict[str, Any]] = item["inject"]["runs_by_burst"]
        inj_base_full = inj_runs.get(0)
        inj_base = (
            np.asarray(inj_base_full["alarm"], dtype=bool)[~np.asarray(inj_base_full["is_injected"], dtype=bool)]
            if inj_base_full is not None
            else None
        )
        for row_d in inj_df.to_dict(orient="records"):
            b_val = int(row_d["burst_len"])
            sr_b = inj_runs.get(b_val)
            if sr_b is not None:
                ev_m = evaluate_threshold_stream_metrics(
                    sr_b, gt.y_eval, gt.ev_ids_eval, gt.is_first_eval,
                    eval_days=gt.eval_days, shift_day=s_day,
                    ref_t0_alarm=inj_base, ref_label="burst0", target_fp_per_1000=target_fp,
                )["metrics"]
                row_d.update(ev_m)
            row_d["stress_test"] = "inject_consecutive_high_scores"
            mc_stress_inject_rows.append(row_d)

    mc_main_metric_rows: list[dict[str, Any]] = []
    mc_dev_pool_items: list[tuple[tuple[str, str, str, str, str], dict[str, Any]]] = []
    mc_weekly_metric_rows: list[dict[str, Any]] = []
    mc_cutoff_metric_rows: list[dict[str, Any]] = []
    mc_stability_rows: list[dict[str, Any]] = []
    mc_cu119_rank_rows: list[dict[str, Any]] = []
    mc_e4_summary_rows: list[dict[str, Any]] = []
    mc_ablation_rows: list[dict[str, Any]] = []

    eval_mask_all = np.ones(ctx.eval_in.n_cycles, dtype=bool)
    restart_flag = ctx.eval_in.cycles["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0

    for art in mc_artifacts:
        ref_pol = "T2_quarantine_w200" if art.policy_id == "T2_quarantine_w200" else "T0_fixed_h0"
        ref_dec = a_ref_dec_by_pol.get(ref_pol) or a_ref_dec_by_pol.get("T0_fixed_h0")

        pm = compute_phase4_metrics(
            ctx.eval_in.cycles, gt.y_eval, art.decisions, eval_mask_all,
            gt.ev_ids_eval, gt.is_first_eval, gt.pos_seq_eval, core_cfg,
            calibration=art.calibration, ref_decisions=ref_dec,
        )
        pm["regime_hint_count"] = art.extra.get("regime_hint_count", 0)
        row_clean = _enrich_metrics_row(
            pm, suite=art.suite, window_name="FULL_EVAL", policy_id=art.policy_id,
            eval_variant=art.eval_variant, input_group=art.input_group,
            complexity_dim=art.complexity_dim, control_only=art.control_only,
            branch_mode=art.branch_mode, fit_applicable=art.fit_applicable, fit_reason=art.fit_reason,
        )
        mc_main_metric_rows.append(row_clean)

        if ctx.is_dev and art.policy_id in ("T0_fixed_h0", "T2_quarantine_w200"):
            grp_k = (art.route, art.config_id, art.policy_id, art.eval_variant, art.branch_mode)
            mc_dev_pool_items.append((grp_k, pm))

        stab_r = compute_regime_stability(
            gt.y_eval, art.decisions, ~restart_flag, restart_flag, gt.is_first_eval,
            core_cfg, regime_name="restart_vs_continuous", pre_label="continuous", post_label="restart",
        )
        stab_r.update({"suite": art.suite, "policy_id": art.policy_id, "eval_variant": art.eval_variant, "branch_mode": art.branch_mode})
        mc_stability_rows.append(stab_r)

        if ctx.is_shift_stress:
            stab_412 = compute_regime_stability(
                gt.y_eval, art.decisions, gt.eval_days < shift_day, gt.eval_days >= shift_day,
                gt.is_first_eval, core_cfg, regime_name="cu412_dec4_shift", pre_label="pre_dec4", post_label="post_dec4",
            )
            stab_412.update({"suite": art.suite, "policy_id": art.policy_id, "eval_variant": art.eval_variant, "branch_mode": art.branch_mode})
            mc_stability_rows.append(stab_412)
            row_clean["cu412_pre_fp_per_1000"] = stab_412["pre_fp_per_1000"]
            row_clean["cu412_post_fp_per_1000"] = stab_412["post_fp_per_1000"]
            row_clean["cu412_both_meet_budget"] = stab_412["both_regimes_meet_budget"]

        if mc == "CU119" and art.policy_id == "T0_fixed_h0":
            rank_r = _compute_posthoc_cu119_rank(
                gt, art.decisions, suite=art.suite, route=art.route,
                config_id=art.config_id, policy_id=art.policy_id,
                eval_variant=art.eval_variant, branch_mode=art.branch_mode,
                target_fp_per_1000=target_fp,
            )
            if rank_r is not None:
                mc_cu119_rank_rows.append(rank_r)

        if art.policy_id in ("T0_fixed_h0", "T2_quarantine_w200"):
            for w_name in WEEKLY_WINDOW_NAMES:
                wm = gt.weekly_eval_masks[w_name]
                if not np.any(wm):
                    continue
                pm_w = compute_phase4_metrics(
                    ctx.eval_in.cycles, gt.y_eval, art.decisions, wm,
                    gt.ev_ids_eval, gt.is_first_eval, gt.pos_seq_eval, core_cfg,
                    calibration=art.calibration, ref_decisions=ref_dec,
                )
                mc_weekly_metric_rows.append(
                    _enrich_metrics_row(
                        pm_w, suite=art.suite, window_name=w_name, policy_id=art.policy_id,
                        eval_variant=art.eval_variant, input_group=art.input_group,
                        complexity_dim=art.complexity_dim, control_only=art.control_only,
                        branch_mode=art.branch_mode, fit_applicable=art.fit_applicable, fit_reason=art.fit_reason,
                    )
                )

        for cut_s, cut_dec in art.cutoff_decisions.items():
            pm_c = compute_phase4_metrics(
                ctx.eval_in.cycles, gt.y_eval, cut_dec, eval_mask_all,
                gt.ev_ids_eval, gt.is_first_eval, gt.pos_seq_eval, core_cfg,
                calibration=art.calibration, ref_decisions=ref_dec,
            )
            mc_cutoff_metric_rows.append(
                _enrich_metrics_row(
                    pm_c, suite=art.suite, window_name="FULL_EVAL", policy_id=art.policy_id,
                    eval_variant=art.eval_variant, input_group=art.input_group,
                    complexity_dim=art.complexity_dim, control_only=art.control_only,
                    branch_mode=art.branch_mode, fit_applicable=art.fit_applicable,
                    fit_reason=art.fit_reason, cutoff_s=cut_s,
                )
            )

        if art.route == "E4":
            e4_row = dict(row_clean)
            e4_row.update(art.extra)
            mc_e4_summary_rows.append(e4_row)

        is_temp_rise_ablation = (
            (art.route == "A" and art.config_id == "A_rt_r20" and art.policy_id in ("T0_fixed_h0", "T2_quarantine_w200"))
            or (art.route == "RESID" and art.config_id in ("R_temp_up_peak", "R_temp_up_cusum", "R_temp_up_joint"))
        )
        if (art.suite == "COMBO" and art.branch_mode in ("joint_recal", "strong_signal_priority", "same_scale_branch_drop")) or is_temp_rise_ablation:
            a_fh_n = int(np.sum((gt.y_eval == 1) & gt.is_first_eval & ref_dec.alarm)) if ref_dec is not None else 0
            a_fp_n = int(np.sum((gt.y_eval == 0) & ref_dec.alarm)) if ref_dec is not None else 0
            a_sc_n = int(np.sum((gt.y_eval == 0) & ref_dec.scorable)) if ref_dec is not None else 0
            a_fp_rate = (1000.0 * a_fp_n / float(a_sc_n)) if a_sc_n > 0 else float("nan")
            allowed_total_fp = int(math.floor(target_fp / 1000.0 * float(a_sc_n)))
            headroom_n = max(0, allowed_total_fp - a_fp_n)
            ab_row = dict(row_clean)
            ab_row["a_rt_first_hit"] = a_fh_n
            ab_row["a_rt_fp_used"] = a_fp_n
            ab_row["a_rt_fp_budget_max"] = allowed_total_fp
            ab_row["a_rt_fp_headroom_left"] = headroom_n
            ab_row["a_rt_budget_exhausted"] = bool(headroom_n == 0)
            ab_row["first_hit_delta_vs_a_rt"] = int(row_clean["first_hit"]) - a_fh_n if ref_dec is not None else 0
            ab_row["fp_delta_vs_a_rt"] = int(row_clean["fp"]) - a_fp_n if ref_dec is not None else 0
            ab_row["fp_per_1000_delta_vs_a_rt"] = (
                round(float(row_clean["fp_per_1000"]) - a_fp_rate, 4)
                if (ref_dec is not None and math.isfinite(float(row_clean["fp_per_1000"])) and math.isfinite(a_fp_rate))
                else float("nan")
            )
            ab_row["ref_threshold"] = float(ref_dec.threshold) if ref_dec is not None else float("nan")
            ab_row["cand_threshold"] = float(art.calibration.threshold) if art.calibration else float("nan")
            mc_ablation_rows.append(ab_row)

    mc_e3_cross_rows: list[dict[str, Any]] = []
    for item in mc_e3_cross_by_mc_cfg:
        sc_cc = item["scorable_cc"]
        al_cc = item["alarm_cc"]
        norm_m = gt.y_eval == 0
        pos_m = gt.y_eval == 1
        first_m = pos_m & gt.is_first_eval
        later_m = pos_m & (~gt.is_first_eval)
        norm_sc_n = int(np.sum(norm_m & sc_cc))
        fp_cc = int(np.sum(norm_m & al_cc))
        mc_e3_cross_rows.append(
            {
                "machine": mc,
                "config_id": item["config_id"],
                "signal": item["signal"],
                "allow_unconfirmed_machine_segments": item["allow_unconfirmed_machine_segments"],
                "identity_confirmed_n": item["identity_confirmed_n"],
                "n_segments": item["n_segments"],
                "cal_n_scorable": item["cal_n_scorable"],
                "threshold": round(item["threshold"], 6) if math.isfinite(item["threshold"]) else float("nan"),
                "first_hit": int(np.sum(first_m & al_cc)),
                "first_tires": int(np.sum(first_m)),
                "later_tire_hit": int(np.sum(later_m & al_cc)),
                "later_tires": int(np.sum(later_m)),
                "fp": fp_cc,
                "scorable": norm_sc_n,
                "fp_per_1000": round(1000.0 * fp_cc / float(norm_sc_n), 4) if norm_sc_n > 0 else float("nan"),
                "cu119_cluster_first_hit": bool(gt.cu119_cluster_first_eval_pos is not None and al_cc[gt.cu119_cluster_first_eval_pos]),
                "cu119_cluster_later_hit_n": int(np.sum(al_cc[gt.cu119_cluster_all_eval_pos[1:]])) if gt.cu119_cluster_all_eval_pos.size > 1 else 0,
            }
        )

    mc_e4_fb_rows: list[dict[str, Any]] = []
    if e4_model is not None:
        t_fb0 = time.perf_counter()
        shift_pos = int(np.argmax(gt.eval_days >= shift_day)) if ctx.is_shift_stress and np.any(gt.eval_days >= shift_day) else 0
        fb_df = evaluate_feedback_modes_audit(
            ctx.fit_in_no_obs, ctx.cal_in_no_obs, ctx.eval_in_no_obs,
            gt.y_eval, core_cfg, model=e4_model, config_id="E4_short_term_sim_w200",
            shift_start_pos=shift_pos,
            delay_days=int(e4_model.cfg["feedback_and_promotion"]["delayed_feedback_days"]),
            seed=use_seed,
        )
        if not fb_df.empty:
            fb_df["machine"] = mc
            mc_e4_fb_rows.extend(fb_df.to_dict(orient="records"))
        timer.record(
            machine=mc,
            phase="posthoc_eval",
            route="E4",
            config_id="E4_feedback_audit",
            detail=f"shift_pos={shift_pos}",
            elapsed_s=time.perf_counter() - t_fb0,
            rows_eval=int(ctx.eval_in_no_obs.n_cycles),
        )

    eval_elapsed = time.perf_counter() - t_eval0
    timer.record(
        machine=mc,
        phase="posthoc_eval",
        route="ALL",
        config_id="machine_eval_summary",
        detail=f"artifacts={len(mc_artifacts)}",
        elapsed_s=eval_elapsed,
        rows_eval=int(ctx.eval_in.n_cycles),
    )

    return {
        "machine": mc,
        "is_dev": bool(ctx.is_dev),
        "days_lt_6_non_zero_count": int(gt.days_lt_6_non_zero_count),
        "e2_cv_rows": list(blind_state["e2_cv_rows"]),
        "e1_policy_rows": mc_e1_policy_rows,
        "e1_weekly_rows": mc_e1_weekly_rows,
        "e1_blocked_df": pd.concat(mc_e1_blocked_parts, ignore_index=True) if mc_e1_blocked_parts else pd.DataFrame(),
        "stress_topk_rows": mc_stress_topk_rows,
        "stress_lodo_rows": mc_stress_lodo_rows,
        "stress_inject_rows": mc_stress_inject_rows,
        "main_metric_rows": mc_main_metric_rows,
        "dev_pool_items": mc_dev_pool_items,
        "weekly_metric_rows": mc_weekly_metric_rows,
        "cutoff_metric_rows": mc_cutoff_metric_rows,
        "stability_rows": mc_stability_rows,
        "cu119_rank_rows": mc_cu119_rank_rows,
        "e4_summary_rows": mc_e4_summary_rows,
        "ablation_rows": mc_ablation_rows,
        "e3_cross_rows": mc_e3_cross_rows,
        "e4_fb_rows": mc_e4_fb_rows,
        "posthoc_elapsed_s": round(float(eval_elapsed), 4),
    }


def _validate_v1_diagnostic_source(
    v1_tbl: pd.DataFrame,
    *,
    score_col: str,
    tcfg: Mapping[str, Any],
    machines: Sequence[str],
    min_cal_rank_n: int,
) -> tuple[bool, str, dict[str, dict[str, int]]]:
    """Require complete calibration (>=min_cal_rank_n) and eval segments on every machine."""
    vcfg = dict(DEFAULT_THRESHOLD_V2_CONFIG["v1_diagnostic"])
    vcfg.update(dict(tcfg.get("v1_diagnostic", {})))
    m_col = str(vcfg["machine_col"])
    d_col = str(vcfg["day_col"])
    t_col = str(vcfg["start_col"])
    cid_col = str(vcfg["cycle_idx_col"])
    fit_end_day = int(vcfg["fit_end_day"])
    cal_end_day = int(vcfg["cal_end_day"])
    eval_start_day = int(vcfg["eval_start_day"])

    missing_cols = [c for c in (m_col, d_col, t_col, cid_col, score_col) if c not in v1_tbl.columns]
    if missing_cols:
        return False, f"missing_columns:{','.join(missing_cols)}", {}

    counts_by_mc: dict[str, dict[str, int]] = {}
    bad_parts: list[str] = []
    m_series = v1_tbl[m_col].astype(str)
    for mc in machines:
        sub = v1_tbl[m_series == str(mc)]
        if sub.empty:
            counts_by_mc[str(mc)] = {"cal_finite_n": 0, "eval_finite_n": 0}
            bad_parts.append(f"{mc}(empty)")
            continue
        days = pd.to_numeric(sub[d_col], errors="coerce").to_numpy(dtype=np.float64)
        sc = pd.to_numeric(sub[score_col], errors="coerce").to_numpy(dtype=np.float64)
        sc_fin = np.isfinite(sc)
        cal_n = int(np.sum(np.isfinite(days) & (days >= fit_end_day) & (days < cal_end_day) & sc_fin))
        eval_n = int(np.sum(np.isfinite(days) & (days >= eval_start_day) & sc_fin))
        counts_by_mc[str(mc)] = {"cal_finite_n": cal_n, "eval_finite_n": eval_n}
        if cal_n < int(min_cal_rank_n):
            bad_parts.append(f"{mc}(cal_n={cal_n}<{min_cal_rank_n})")
        elif eval_n <= 0:
            bad_parts.append(f"{mc}(eval_n={eval_n})")

    if bad_parts:
        return False, f"incomplete_calibration_or_eval_segment:{';'.join(bad_parts)}", counts_by_mc
    return True, "complete_calibration_and_eval_segments", counts_by_mc


def _check_cu308_dual_parallel_predictions(
    pred_df: pd.DataFrame,
    *,
    run_e4: bool,
    cu308_in_run: bool,
) -> dict[str, Any]:
    """Verify CU308 E4_dual_parallel_{w200,w100} match frozen E4_long_term_fixed cycle-by-cycle."""
    if not cu308_in_run or not run_e4 or pred_df.empty:
        return {"checked": False, "all_passed": False, "reason": "cu308_or_e4_not_in_run", "pairs": {}}

    sub = pred_df[(pred_df["machine"] == "CU308") & (pred_df["route"] == "E4")].copy()
    if sub.empty:
        return {"checked": True, "all_passed": False, "reason": "missing_cu308_e4_predictions", "pairs": {}}

    pairs: dict[str, Any] = {}
    all_ok = True
    for pol_id in ("T0_fixed_h0", "T2_quarantine_w200"):
        base_df = sub[(sub["config_id"] == "E4_long_term_fixed") & (sub["policy_id"] == pol_id)].sort_values("cycle_idx")
        for cand_cid in ("E4_dual_parallel_w200", "E4_dual_parallel_w100"):
            cand_df = sub[(sub["config_id"] == cand_cid) & (sub["policy_id"] == pol_id)].sort_values("cycle_idx")
            key = f"{cand_cid}|{pol_id}"
            if base_df.empty or cand_df.empty or len(base_df) != len(cand_df):
                all_ok = False
                pairs[key] = {"passed": False, "base_n": int(len(base_df)), "cand_n": int(len(cand_df))}
                continue
            cid_ok = bool(np.array_equal(base_df["cycle_idx"].to_numpy(dtype=np.int64), cand_df["cycle_idx"].to_numpy(dtype=np.int64)))
            sc_diff = int(np.sum(base_df["scorable"].to_numpy(dtype=bool) != cand_df["scorable"].to_numpy(dtype=bool)))
            al_diff = int(np.sum(base_df["alarm"].to_numpy(dtype=bool) != cand_df["alarm"].to_numpy(dtype=bool)))
            thr_ok = bool(np.allclose(base_df["threshold"].to_numpy(dtype=np.float64), cand_df["threshold"].to_numpy(dtype=np.float64), rtol=0.0, atol=1e-12, equal_nan=True))
            ms_ok = bool(np.allclose(base_df["max_score"].to_numpy(dtype=np.float64), cand_df["max_score"].to_numpy(dtype=np.float64), rtol=0.0, atol=1e-12, equal_nan=True))
            pair_ok = bool(cid_ok and sc_diff == 0 and al_diff == 0 and thr_ok and ms_ok)
            all_ok = all_ok and pair_ok
            pairs[key] = {
                "passed": pair_ok,
                "n_cycles": int(len(base_df)),
                "scorable_diff_n": sc_diff,
                "alarm_diff_n": al_diff,
                "thresholds_equal": thr_ok,
                "max_scores_equal": ms_ok,
                "base_alarm_n": int(base_df["alarm"].sum()),
                "cand_alarm_n": int(cand_df["alarm"].sum()),
            }
    return {"checked": True, "all_passed": all_ok, "pairs": pairs}


def _assess_stability_segment(
    stability_rows: Sequence[Mapping[str, Any]],
    *,
    machine: str,
    route: str,
    config_id: str,
    policy_id: str,
    eval_variant: str,
    branch_mode: str,
    regime_name: str,
) -> tuple[bool, Mapping[str, Any] | None]:
    """Require unique segment row with strictly positive scorable denominators in both regimes."""
    matches = [
        r for r in stability_rows
        if r["machine"] == machine
        and r["route"] == route
        and r["config_id"] == config_id
        and r["policy_id"] == policy_id
        and r["eval_variant"] == eval_variant
        and r["branch_mode"] == branch_mode
        and r["regime_name"] == regime_name
    ]
    if len(matches) != 1:
        return False, (matches[0] if matches else None)
    row = matches[0]
    assessable = bool(
        int(row.get("pre_scorable", 0)) > 0
        and int(row.get("post_scorable", 0)) > 0
        and str(row.get("stability_status", "")) == "ok"
    )
    return assessable, row


def _build_acceptance_summary(
    *,
    main_metric_rows: Sequence[Mapping[str, Any]],
    weekly_metric_rows: Sequence[Mapping[str, Any]],
    stability_rows: Sequence[Mapping[str, Any]],
    dev_machines: Sequence[str],
    shift_machines: Sequence[str],
    core_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], Mapping[str, Any]]]:
    """Compute E5 acceptance gates across dev and CU412 shift regimes without silent defaults."""
    acceptance_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    a_ref_rows: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["machine"]), str(r["policy_id"])): r
        for r in main_metric_rows
        if r["route"] == "A" and r["config_id"] == "A_rt_r20" and r["branch_mode"] == "standalone"
    }
    a_weekly_rows = {
        (str(r["machine"]), str(r["window"]), str(r["policy_id"])): r
        for r in weekly_metric_rows
        if r["route"] == "A" and r["config_id"] == "A_rt_r20" and r["branch_mode"] == "standalone"
    }

    unique_candidates = sorted(
        {
            (r["suite"], r["route"], r["config_id"], r["policy_id"], r["eval_variant"], r["branch_mode"])
            for r in main_metric_rows
            if r["machine"] != "POOLED_DEV" and not r["control_only"]
        }
    )

    for suite_c, route_c, cid_c, pid_c, ev_c, bm_c in unique_candidates:
        sub_mc = {
            r["machine"]: r
            for r in main_metric_rows
            if r["route"] == route_c and r["config_id"] == cid_c and r["policy_id"] == pid_c and r["eval_variant"] == ev_c and r["branch_mode"] == bm_c and r["machine"] != "POOLED_DEV"
        }
        dev_rows = [sub_mc[m] for m in dev_machines if m in sub_mc]
        if not dev_rows:
            continue

        all_dev_applicable = len(dev_rows) == len(dev_machines) and all(bool(r["fit_applicable"]) for r in dev_rows)
        all_dev_fp_ok = len(dev_rows) == len(dev_machines) and all(bool(r["meets_fp_budget"]) for r in dev_rows)
        ref_pol_c = "T2_quarantine_w200" if pid_c == "T2_quarantine_w200" else "T0_fixed_h0"
        all_dev_fh_ge_a = len(dev_rows) == len(dev_machines) and all(
            (r["machine"], ref_pol_c) in a_ref_rows
            and int(r["first_hit"]) >= int(a_ref_rows[(r["machine"], ref_pol_c)]["first_hit"])
            for r in dev_rows
        )
        all_dev_cov_ge_a = len(dev_rows) == len(dev_machines) and all(
            int(r["coverage_delta_vs_ref"]) >= 0
            for r in dev_rows
        )

        repeat_gain_wins = 0
        for w_name in WEEKLY_WINDOW_NAMES:
            w_rows = [
                r for r in weekly_metric_rows
                if r["route"] == route_c and r["config_id"] == cid_c and r["policy_id"] == pid_c and r["eval_variant"] == ev_c and r["branch_mode"] == bm_c and r["window"] == w_name and r["machine"] in dev_machines
            ]
            if not w_rows:
                continue
            w_all_ok = all(bool(r["meets_fp_budget"]) and int(r["coverage_delta_vs_ref"]) >= 0 for r in w_rows)
            w_fh_delta = sum(
                int(r["first_hit"]) - int(a_weekly_rows.get((r["machine"], w_name, ref_pol_c), {}).get("first_hit", 0))
                for r in w_rows
            )
            w_fp_delta = sum(
                int(r["fp"]) - int(a_weekly_rows.get((r["machine"], w_name, ref_pol_c), {}).get("fp", 0))
                for r in w_rows
            )
            w_med_lead = [float(r["median_earlier_vs_ref_s"]) for r in w_rows if math.isfinite(float(r["median_earlier_vs_ref_s"]))]
            w_faster = bool(w_med_lead and max(w_med_lead) > 1.0)
            if w_all_ok and (w_fh_delta > 0 or (w_fh_delta == 0 and (w_fp_delta < 0 or w_faster))):
                repeat_gain_wins += 1

        all_dev_segments_ok = all(
            _assess_stability_segment(
                stability_rows,
                machine=d_mc,
                route=route_c,
                config_id=cid_c,
                policy_id=pid_c,
                eval_variant=ev_c,
                branch_mode=bm_c,
                regime_name="restart_vs_continuous",
            )[0]
            for d_mc in dev_machines
        )

        cu412_applicable = False
        cu412_fh_ge_a = False
        cu412_cov_ge_a = False
        cu412_segments_ok = False
        cu412_ok = False
        cu412_pre_rate = float("nan")
        cu412_post_rate = float("nan")
        if shift_machines:
            shift_rows = [sub_mc[s_mc] for s_mc in shift_machines if s_mc in sub_mc]
            if len(shift_rows) == len(shift_machines):
                cu412_applicable = all(bool(r["fit_applicable"]) for r in shift_rows)
                cu412_fh_ge_a = all(
                    (r["machine"], ref_pol_c) in a_ref_rows
                    and int(r["first_hit"]) >= int(a_ref_rows[(r["machine"], ref_pol_c)]["first_hit"])
                    for r in shift_rows
                )
                cu412_cov_ge_a = all(int(r["coverage_delta_vs_ref"]) >= 0 for r in shift_rows)
            cu412_rst_ok = True
            cu412_shift_seg_ok = True
            cu412_budget_ok = True
            for s_mc in shift_machines:
                rst_ok_s, _ = _assess_stability_segment(
                    stability_rows,
                    machine=s_mc,
                    route=route_c,
                    config_id=cid_c,
                    policy_id=pid_c,
                    eval_variant=ev_c,
                    branch_mode=bm_c,
                    regime_name="restart_vs_continuous",
                )
                shift_ok_s, s_row = _assess_stability_segment(
                    stability_rows,
                    machine=s_mc,
                    route=route_c,
                    config_id=cid_c,
                    policy_id=pid_c,
                    eval_variant=ev_c,
                    branch_mode=bm_c,
                    regime_name="cu412_dec4_shift",
                )
                cu412_rst_ok = cu412_rst_ok and rst_ok_s
                cu412_shift_seg_ok = cu412_shift_seg_ok and shift_ok_s
                if s_row is not None:
                    cu412_pre_rate = float(s_row["pre_fp_per_1000"])
                    cu412_post_rate = float(s_row["post_fp_per_1000"])
                    cu412_budget_ok = cu412_budget_ok and bool(s_row["both_regimes_meet_budget"])
                else:
                    cu412_budget_ok = False
            cu412_segments_ok = cu412_rst_ok and cu412_shift_seg_ok
            cu412_ok = bool(cu412_shift_seg_ok and cu412_budget_ok)

        all_segments_assessable = bool(all_dev_segments_ok and ((not shift_machines) or cu412_segments_ok))

        fails_reasons: list[str] = []
        if not all_dev_applicable:
            fails_reasons.append("not_applicable_on_some_dev_machine")
        if not all_dev_fp_ok:
            fails_reasons.append("dev_machine_exceeds_5pm_fp_budget")
        if not all_dev_fh_ge_a:
            fails_reasons.append("lost_first_tire_vs_A_rt")
        if not all_dev_cov_ge_a:
            fails_reasons.append("coverage_shrunk_vs_A_rt")
        if not all_segments_assessable:
            fails_reasons.append("segment_missing_or_zero_denominator")
        if repeat_gain_wins < int(core_cfg["selection"].get("min_repeat_windows_for_promotion", 2)):
            fails_reasons.append(f"repeat_gain_windows_{repeat_gain_wins}_lt_2")
        if not shift_machines:
            fails_reasons.append("cu412_not_evaluated")
        else:
            if not cu412_applicable:
                fails_reasons.append("cu412_not_applicable")
            if not cu412_fh_ge_a:
                fails_reasons.append("cu412_lost_first_tire_vs_A_rt")
            if not cu412_cov_ge_a:
                fails_reasons.append("cu412_coverage_shrunk_vs_A_rt")
            if not cu412_ok:
                fails_reasons.append(
                    "cu412_shift_exceeds_5pm_budget"
                    if cu412_segments_ok
                    else "cu412_segment_missing_or_zero_denominator"
                )

        passed_all = len(fails_reasons) == 0
        dev_fh = sum(int(r["first_hit"]) for r in dev_rows)
        dev_ft = sum(int(r["first_tires"]) for r in dev_rows)
        dev_fp = sum(int(r["fp"]) for r in dev_rows)
        dev_sc = sum(int(r["scorable"]) for r in dev_rows)

        acceptance_rows.append(
            {
                "suite": suite_c,
                "route": route_c,
                "config_id": cid_c,
                "policy_id": pid_c,
                "eval_variant": ev_c,
                "branch_mode": bm_c,
                "dev_first_hit": dev_fh,
                "dev_first_tires": dev_ft,
                "dev_fp": dev_fp,
                "dev_scorable": dev_sc,
                "dev_fp_per_1000": round(1000.0 * dev_fp / float(dev_sc), 4) if dev_sc > 0 else float("nan"),
                "all_dev_applicable": all_dev_applicable,
                "all_dev_fp_le_5pm": all_dev_fp_ok,
                "all_dev_first_hit_ge_a_rt": all_dev_fh_ge_a,
                "all_dev_coverage_ge_a_rt": all_dev_cov_ge_a,
                "all_segments_assessable": all_segments_assessable,
                "repeat_gain_windows": repeat_gain_wins,
                "cu412_applicable": cu412_applicable,
                "cu412_first_hit_ge_a_rt": cu412_fh_ge_a,
                "cu412_coverage_ge_a_rt": cu412_cov_ge_a,
                "cu412_pre_fp_per_1000": cu412_pre_rate,
                "cu412_post_fp_per_1000": cu412_post_rate,
                "cu412_both_le_5pm": cu412_ok,
                "passes_all_acceptance_gates": passed_all,
                "failure_reasons": ";".join(fails_reasons) if fails_reasons else "none",
            }
        )

        for r in dev_rows:
            if not r["meets_fp_budget"] or int(r["first_hit"]) < int(r["first_tires"]) or not r["fit_applicable"]:
                failure_rows.append(
                    {
                        "suite": suite_c,
                        "machine": r["machine"],
                        "route": route_c,
                        "config_id": cid_c,
                        "policy_id": pid_c,
                        "eval_variant": ev_c,
                        "branch_mode": bm_c,
                        "first_hit": r["first_hit"],
                        "first_tires": r["first_tires"],
                        "missed_first_event_ids": r["missed_first_event_ids"],
                        "fp": r["fp"],
                        "scorable": r["scorable"],
                        "fp_per_1000": r["fp_per_1000"],
                        "coverage_delta_vs_ref": r["coverage_delta_vs_ref"],
                        "fit_applicable": r["fit_applicable"],
                        "fit_reason": r["fit_reason"],
                    }
                )

    acceptance_df = pd.DataFrame(acceptance_rows)
    if not acceptance_df.empty:
        acceptance_df = acceptance_df.sort_values(
            ["passes_all_acceptance_gates", "all_dev_fp_le_5pm", "all_dev_first_hit_ge_a_rt", "dev_first_hit", "dev_fp_per_1000"],
            ascending=[False, False, False, False, True],
        ).reset_index(drop=True)
    return acceptance_df, pd.DataFrame(failure_rows), a_ref_rows


def run_joint_selection_study_v2(
    root: Path,
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
    routes: Sequence[str] | None = None,
    machines: Sequence[str] | None = None,
    telemetry_override_by_mc: Mapping[str, MachineTelemetry] | None = None,
    include_stress_tests: bool = True,
    include_e1_v1_diagnostic: bool = True,
    include_label_isolation_check: bool = True,
    v1_diagnostic_candidates: Sequence[tuple[Path, str, str]] | None = None,
    resume: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run integrated Phase 4 v2 E1-E5 replay per machine with checkpoints, save predictions before labels, then evaluate."""
    t_study0 = time.perf_counter()
    timer = _TimingRecorder()

    use_seed = int(seed if seed is not None else replay_cfg.get("seed", core_cfg.get("seed", 42)))
    base_out = (
        output_dir
        if output_dir is not None
        else (root / str(replay_cfg["outputs"]["experiments_dir"]))
    )
    sub_name = run_id or str(replay_cfg["outputs"].get("replay_subdir", "full_replay_v2"))
    out_dir = base_out / sub_name
    pred_dir = out_dir / "predictions"
    ckpt_root = out_dir / "checkpoints"
    e1_dir = out_dir / "e1_adaptive_threshold"
    e2_dir = out_dir / "e2_e3_residual"
    e4_dir = out_dir / "e4_regime"
    e5_dir = out_dir / "e5_joint_selection"
    for d in (out_dir, pred_dir, ckpt_root, e1_dir, e2_dir, e4_dir, e5_dir):
        d.mkdir(parents=True, exist_ok=True)

    dev_machines = [str(m) for m in core_cfg["scope"]["dev_machines"]]
    shift_machines = [str(m) for m in core_cfg["scope"]["shift_stress_machines"]]
    all_authorized = dev_machines + shift_machines
    target_machines = [str(m) for m in machines] if machines is not None else all_authorized
    assert_scope_allowed(target_machines, core_cfg)

    selected_routes = set(str(r).upper() for r in (routes or ROUTE_ORDER))
    run_a = "A" in selected_routes
    run_b = "B" in selected_routes
    run_c = "C" in selected_routes
    run_d = "D" in selected_routes
    run_resid = ("RESID" in selected_routes) or ("E2" in selected_routes) or ("E3" in selected_routes)
    run_e4 = "E4" in selected_routes

    tcfg = load_threshold_v2_config(root / "configs" / "threshold_v2.yaml")
    pol_e1 = make_threshold_policy(tcfg, include_t1_sensitivity=False)
    e1_specs = pol_e1.list_policies()
    t0_spec = next(s for s in e1_specs if s.policy_id == "T0_fixed_h0")
    t2_spec = next(s for s in e1_specs if s.policy_id == "T2_quarantine_w200")
    t1_spec = next(s for s in e1_specs if s.policy_id == "T1_rolling_all_w200")

    rt_model = RealTimeRouteAModel(include_fresh_control=True, include_r30_control=True)
    rt_configs = rt_model.list_configs()
    cfg_a_r20 = next(c for c in rt_configs if c.config_id == "A_rt_r20")

    resid_cfg_path = root / "configs" / "residual_v2.yaml"
    resid_model: ResidualModelV2 | None = make_residual_model(resid_cfg_path) if run_resid else None
    resid_model_cfg: Mapping[str, Any] = (
        dict(load_joint_config(resid_cfg_path).get("model", {}))
        if (run_resid and resid_cfg_path.exists())
        else {}
    )
    md_adapter: V1RouteAdapter | None = V1RouteAdapter(make_md_model(root / "configs" / "joint_md.yaml"), state_prefix="v1_md") if run_b else None
    gmm_adapter: V1RouteAdapter | None = V1RouteAdapter(make_gmm_model(root / "configs" / "joint_gmm.yaml"), state_prefix="v1_gmm") if run_c else None
    fpca_adapter: V1RouteAdapter | None = V1RouteAdapter(make_fpca_model(), state_prefix="v1_fpca") if run_d else None
    e4_model: StreamingRegimeV2Model | None = make_regime_model(root / "configs" / "regime_v2.yaml") if run_e4 else None

    source_hashes = _compute_study_source_hashes(root)
    shift_day = int(core_cfg["splits"]["cu412_shift_day"])
    target_fp = float(core_cfg["calibration"]["target_fp_per_1000"])

    # -----------------------------------------------------------------------
    # Stage 1-4 (Machine-by-machine):
    #   load single machine -> label-blind Phase A -> atomic blind checkpoint
    #   -> post-hoc label join Phase B -> atomic eval checkpoint -> free RAM
    # -----------------------------------------------------------------------
    resumed_machines: list[str] = []
    executed_machines: list[str] = []
    pred_parquet_parts: list[Path] = []
    e1_tl_parquet_parts: list[Path] = []
    e4_tl_parquet_parts: list[Path] = []
    e4_contam_parquet_parts: list[Path] = []

    e2_cv_rows: list[dict[str, Any]] = []
    days_lt_6_by_mc: dict[str, int] = {}
    e1_policy_rows: list[dict[str, Any]] = []
    e1_weekly_rows: list[dict[str, Any]] = []
    e1_blocked_parts: list[pd.DataFrame] = []
    e1_policy_dev_buckets: dict[str, list[dict[str, Any]]] = {}

    stress_topk_rows: list[dict[str, Any]] = []
    stress_lodo_rows: list[dict[str, Any]] = []
    stress_inject_rows: list[dict[str, Any]] = []

    main_metric_rows: list[dict[str, Any]] = []
    weekly_metric_rows: list[dict[str, Any]] = []
    cutoff_metric_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    cu119_rank_rows: list[dict[str, Any]] = []
    e4_summary_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    e3_cross_rows: list[dict[str, Any]] = []
    e4_fb_rows: list[dict[str, Any]] = []
    dev_pool_groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}

    for mc in target_machines:
        mc_ckpt_dir = ckpt_root / mc
        mc_ckpt_dir.mkdir(parents=True, exist_ok=True)
        mc_pred_pq = mc_ckpt_dir / "mc_predictions_before_labels.parquet"
        mc_e1_tl_pq = mc_ckpt_dir / "mc_e1_timelines.parquet"
        mc_e4_tl_pq = mc_ckpt_dir / "mc_e4_timelines.parquet"
        mc_e4_contam_pq = mc_ckpt_dir / "mc_e4_contam.parquet"
        mc_blind_pkl = mc_ckpt_dir / "mc_blind_state.pkl"
        mc_eval_pkl = mc_ckpt_dir / "mc_eval_results.pkl"
        done_blind_json = mc_ckpt_dir / "done_blind.json"
        done_eval_json = mc_ckpt_dir / "done_eval.json"

        override_tel = telemetry_override_by_mc[mc] if telemetry_override_by_mc is not None and mc in telemetry_override_by_mc else None
        tel_tag = f"override:{_telemetry_fingerprint(override_tel)}" if override_tel is not None else "raw_default"
        mc_sig = _machine_checkpoint_signature(
            machine=mc,
            seed=use_seed,
            routes=sorted(selected_routes),
            include_stress_tests=include_stress_tests,
            is_dev=(mc in dev_machines),
            is_shift_stress=(mc in shift_machines),
            source_hashes=source_hashes,
            telemetry_tag=tel_tag,
        )

        blind_meta = _read_checkpoint_json(done_blind_json) if resume else None
        eval_meta = _read_checkpoint_json(done_eval_json) if resume else None

        blind_ok = (
            bool(resume)
            and blind_meta is not None
            and blind_meta.get("signature") == mc_sig
            and bool(blind_meta.get("label_blind_complete", False))
            and mc_pred_pq.exists()
            and mc_e1_tl_pq.exists()
            and mc_e4_tl_pq.exists()
            and mc_e4_contam_pq.exists()
            and mc_blind_pkl.exists()
        )
        eval_ok = (
            bool(resume)
            and blind_ok
            and eval_meta is not None
            and eval_meta.get("signature") == mc_sig
            and bool(eval_meta.get("eval_complete", False))
            and mc_eval_pkl.exists()
        )

        if eval_ok:
            t_res0 = time.perf_counter()
            with mc_eval_pkl.open("rb") as f:
                mc_eval = pickle.load(f)
            resumed_machines.append(mc)
            timer.record(
                machine=mc,
                phase="checkpoint",
                route="RESUME",
                config_id="done_eval",
                detail="loaded_cached_machine_eval",
                elapsed_s=time.perf_counter() - t_res0,
                resumed_from_checkpoint=True,
            )
        else:
            executed_machines.append(mc)
            t_load0 = time.perf_counter()
            tel = override_tel if override_tel is not None else load_machine_telemetry(mc, root, core_cfg)
            ctx = _prepare_machine_context(
                mc,
                tel,
                replay_cfg,
                core_cfg,
                is_dev=(mc in dev_machines),
                is_shift_stress=(mc in shift_machines),
                include_e4_singles=(run_e4 and not blind_ok),
            )
            timer.record(
                machine=mc,
                phase="data_prep",
                route="ALL",
                config_id="context_prepare",
                detail=f"fit={ctx.fit_in.n_cycles} cal={ctx.cal_in.n_cycles} eval={ctx.eval_in.n_cycles}",
                elapsed_s=time.perf_counter() - t_load0,
                rows_fit=len(ctx.fit_in.observations) if ctx.fit_in.observations is not None else 0,
                rows_cal=len(ctx.cal_in.observations) if ctx.cal_in.observations is not None else 0,
                rows_eval=len(ctx.eval_in.observations) if ctx.eval_in.observations is not None else 0,
            )

            if blind_ok:
                t_res_b0 = time.perf_counter()
                with mc_blind_pkl.open("rb") as f:
                    blind_state = pickle.load(f)
                timer.record(
                    machine=mc,
                    phase="checkpoint",
                    route="RESUME",
                    config_id="done_blind",
                    detail="loaded_cached_blind_state",
                    elapsed_s=time.perf_counter() - t_res_b0,
                    resumed_from_checkpoint=True,
                )
            else:
                blind_res = _run_machine_label_blind(
                    mc, ctx,
                    root=root, core_cfg=core_cfg, tcfg=tcfg,
                    pol_e1=pol_e1, e1_specs=e1_specs, t0_spec=t0_spec, t1_spec=t1_spec, t2_spec=t2_spec,
                    rt_model=rt_model, rt_configs=rt_configs, cfg_a_r20=cfg_a_r20,
                    resid_model=resid_model, resid_model_cfg=resid_model_cfg,
                    md_adapter=md_adapter, gmm_adapter=gmm_adapter, fpca_adapter=fpca_adapter, e4_model=e4_model,
                    run_a=run_a, run_b=run_b, run_c=run_c, run_d=run_d, run_resid=run_resid,
                    include_stress_tests=include_stress_tests, use_seed=use_seed, timer=timer,
                )
                blind_state = {
                    "artifacts": blind_res["artifacts"],
                    "e1_stress_bundles": blind_res["e1_stress_bundles"],
                    "e2_cv_rows": blind_res["e2_cv_rows"],
                    "e3_cross_by_mc_cfg": blind_res["e3_cross_by_mc_cfg"],
                }
                t_save_b0 = time.perf_counter()
                _atomic_to_parquet(blind_res["pred_df"], mc_pred_pq)
                _atomic_to_parquet(blind_res["e1_tl_df"], mc_e1_tl_pq)
                _atomic_to_parquet(blind_res["e4_tl_df"], mc_e4_tl_pq)
                _atomic_to_parquet(blind_res["e4_contam_df"], mc_e4_contam_pq)
                _atomic_write_pickle(blind_state, mc_blind_pkl)
                _atomic_write_text(
                    done_blind_json,
                    json.dumps(
                        {
                            "schema_v": CHECKPOINT_SCHEMA_VERSION,
                            "signature": mc_sig,
                            "machine": mc,
                            "label_blind_complete": True,
                            "predictions_saved_before_labels": True,
                            "n_pred_rows": int(len(blind_res["pred_df"])),
                            "n_artifacts": int(len(blind_res["artifacts"])),
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                )
                timer.record(
                    machine=mc,
                    phase="checkpoint",
                    route="SAVE",
                    config_id="done_blind",
                    detail=f"pred_rows={len(blind_res['pred_df'])}",
                    elapsed_s=time.perf_counter() - t_save_b0,
                )
                del blind_res

            mc_eval = _evaluate_machine_posthoc(
                mc, tel, ctx, blind_state,
                core_cfg=core_cfg, tcfg=tcfg, e4_model=e4_model,
                shift_day=shift_day, target_fp=target_fp, use_seed=use_seed, timer=timer,
            )
            _atomic_write_pickle(mc_eval, mc_eval_pkl)
            _atomic_write_text(
                done_eval_json,
                json.dumps(
                    {
                        "schema_v": CHECKPOINT_SCHEMA_VERSION,
                        "signature": mc_sig,
                        "machine": mc,
                        "eval_complete": True,
                        "posthoc_elapsed_s": mc_eval["posthoc_elapsed_s"],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
            del tel, ctx, blind_state
            gc.collect()

        pred_parquet_parts.append(mc_pred_pq)
        e1_tl_parquet_parts.append(mc_e1_tl_pq)
        e4_tl_parquet_parts.append(mc_e4_tl_pq)
        e4_contam_parquet_parts.append(mc_e4_contam_pq)

        days_lt_6_by_mc[mc] = int(mc_eval["days_lt_6_non_zero_count"])
        e2_cv_rows.extend(mc_eval["e2_cv_rows"])
        e1_policy_rows.extend(mc_eval["e1_policy_rows"])
        if mc_eval["is_dev"]:
            for r_m in mc_eval["e1_policy_rows"]:
                e1_policy_dev_buckets.setdefault(str(r_m["policy_id"]), []).append(r_m)
        e1_weekly_rows.extend(mc_eval["e1_weekly_rows"])
        if not mc_eval["e1_blocked_df"].empty:
            e1_blocked_parts.append(mc_eval["e1_blocked_df"])
        stress_topk_rows.extend(mc_eval["stress_topk_rows"])
        stress_lodo_rows.extend(mc_eval["stress_lodo_rows"])
        stress_inject_rows.extend(mc_eval["stress_inject_rows"])
        main_metric_rows.extend(mc_eval["main_metric_rows"])
        for grp_k, pm_row in mc_eval["dev_pool_items"]:
            dev_pool_groups.setdefault(grp_k, []).append(pm_row)
        weekly_metric_rows.extend(mc_eval["weekly_metric_rows"])
        cutoff_metric_rows.extend(mc_eval["cutoff_metric_rows"])
        stability_rows.extend(mc_eval["stability_rows"])
        cu119_rank_rows.extend(mc_eval["cu119_rank_rows"])
        e4_summary_rows.extend(mc_eval["e4_summary_rows"])
        ablation_rows.extend(mc_eval["ablation_rows"])
        e3_cross_rows.extend(mc_eval["e3_cross_rows"])
        e4_fb_rows.extend(mc_eval["e4_fb_rows"])
        del mc_eval
        gc.collect()

    # -----------------------------------------------------------------------
    # Stage 3 & Stage 5: Merge frozen predictions, run isolation & pooling
    # -----------------------------------------------------------------------
    t_merge0 = time.perf_counter()
    pred_df = _concat_nonempty_parquets(pred_parquet_parts)
    e1_tl_df = _concat_nonempty_parquets(e1_tl_parquet_parts)
    e4_tl_df = _concat_nonempty_parquets(e4_tl_parquet_parts)
    e4_contam_df = _concat_nonempty_parquets(e4_contam_parquet_parts)
    e2_cv_df = pd.DataFrame(e2_cv_rows)

    pred_parquet = pred_dir / "eval_cycle_decisions_before_labels.parquet"
    e1_tl_parquet = pred_dir / "e1_threshold_timelines.parquet"
    e4_tl_parquet = pred_dir / "e4_regime_timelines.parquet"
    _atomic_to_parquet(pred_df, pred_parquet)
    _atomic_to_parquet(e1_tl_df, e1_tl_parquet)
    _atomic_to_parquet(e4_tl_df, e4_tl_parquet)
    if not e2_cv_df.empty:
        _atomic_to_csv(e2_cv_df, e2_dir / "e2_stage_cv_and_sampling_ledger.csv")
    n_frozen_pred_rows = int(len(pred_df))
    cu308_dual_parallel_check = _check_cu308_dual_parallel_predictions(
        pred_df, run_e4=run_e4, cu308_in_run=("CU308" in target_machines),
    )
    del pred_df, e1_tl_df, e4_tl_df
    timer.record(
        machine="ALL",
        phase="merge",
        route="ALL",
        config_id="parquet_merge",
        detail=f"frozen_pred_rows={n_frozen_pred_rows}",
        elapsed_s=time.perf_counter() - t_merge0,
    )

    # Integrated synthetic label-isolation check (deletes/permutes labels on E1+E2+E4).
    t_iso0 = time.perf_counter()
    if include_label_isolation_check:
        label_iso_check = _verify_integrated_label_isolation(core_cfg, seed=use_seed)
        timer.record(
            machine="SYNTH",
            phase="isolation_check",
            route="E1+E2+E4",
            config_id="label_delete_permute",
            detail=f"passed={label_iso_check['passed']}",
            elapsed_s=time.perf_counter() - t_iso0,
        )
    else:
        label_iso_check = {
            "check": "integrated_e1_e2_e4_label_delete_and_permute_invariance",
            "skipped": True,
            "passed": True,
        }

    # Optional v1 E1 old-score diagnostic reproduction (require complete cal+eval per machine).
    v1_diag_rows: list[dict[str, Any]] = []
    v1_diag_source_audit: list[dict[str, Any]] = []
    if include_e1_v1_diagnostic:
        v1_candidates = (
            list(v1_diagnostic_candidates)
            if v1_diagnostic_candidates is not None
            else [
                (root / "experiments" / "stage_feature_selection_v1" / "cycle_level_audit.parquet", "p4a_r20_max_c", "stage_audit_p4a_r20_max_c"),
                (root / "experiments" / "joint_selection_v1" / "baseline_cycle_scores.parquet", "a0_r20_score", "joint_v1_a0_r20_score"),
            ]
        )
        min_cal_rank_n = int(core_cfg["calibration"]["min_cal_rank_n"])
        for v1_p, s_col, tag in v1_candidates:
            if not v1_p.exists():
                reason = "file_not_found"
                v1_diag_source_audit.append({"v1_source": tag, "path": str(v1_p), "score_col": s_col, "status": "unavailable", "reason": reason})
                v1_diag_rows.append(
                    {
                        "machine": "ALL",
                        "config_id": f"v1_{s_col}",
                        "policy_id": "ALL",
                        "h0_threshold": float("nan"),
                        "h0_status": f"unavailable:{reason}",
                        "h0_cal_n": 0,
                        "h0_rank_sufficient": False,
                        "fp": float("nan"),
                        "norm_scorable": float("nan"),
                        "fp_per_1000": float("nan"),
                        "meets_fp_budget": False,
                        "v1_source": tag,
                        "aggregation": "unavailable",
                        "v1_source_status": "unavailable",
                        "v1_source_reason": reason,
                    }
                )
                continue
            v1_tbl = pd.read_parquet(v1_p)
            src_ok, src_reason, counts_by_mc = _validate_v1_diagnostic_source(
                v1_tbl,
                score_col=s_col,
                tcfg=tcfg,
                machines=target_machines,
                min_cal_rank_n=min_cal_rank_n,
            )
            v1_diag_source_audit.append(
                {
                    "v1_source": tag,
                    "path": str(v1_p),
                    "score_col": s_col,
                    "status": "available" if src_ok else "unavailable",
                    "reason": src_reason,
                    "counts_by_machine": counts_by_mc,
                }
            )
            if not src_ok:
                v1_diag_rows.append(
                    {
                        "machine": "ALL",
                        "config_id": f"v1_{s_col}",
                        "policy_id": "ALL",
                        "h0_threshold": float("nan"),
                        "h0_status": "unavailable_incomplete_calibration_segment",
                        "h0_cal_n": 0,
                        "h0_rank_sufficient": False,
                        "fp": float("nan"),
                        "norm_scorable": float("nan"),
                        "fp_per_1000": float("nan"),
                        "meets_fp_budget": False,
                        "v1_source": tag,
                        "aggregation": "unavailable",
                        "v1_source_status": "unavailable",
                        "v1_source_reason": src_reason,
                    }
                )
                continue
            repro = reproduce_v1_threshold_diagnostic(
                v1_tbl,
                cfg=tcfg,
                score_col=s_col,
                machines=target_machines,
                dev_machines=[m for m in dev_machines if m in target_machines],
                shift_machine=shift_machines[0] if shift_machines else "CU412",
            )
            for src_key, src_df in (("per_machine", repro["per_machine"]), ("pooled_dev", repro["pooled_dev"])):
                if src_df is not None and not src_df.empty:
                    sub = src_df.copy()
                    sub["v1_source"] = tag
                    sub["aggregation"] = src_key
                    sub["v1_source_status"] = "available"
                    sub["v1_source_reason"] = src_reason
                    v1_diag_rows.extend(sub.to_dict(orient="records"))
    v1_diag_df = pd.DataFrame(v1_diag_rows)

    for pid, r_list in e1_policy_dev_buckets.items():
        if r_list:
            e1_policy_rows.append(pool_e1_machine_metrics(r_list, label="POOLED_DEV", target_fp_per_1000=target_fp))

    e1_stress_topk_df = pd.DataFrame(stress_topk_rows)
    e1_stress_lodo_df = pd.DataFrame(stress_lodo_rows)
    e1_stress_inj_df = pd.DataFrame(stress_inject_rows)

    # Pool dev metrics cleanly per (route, config_id, policy_id, eval_variant, branch_mode).
    pooled_dev_rows: list[dict[str, Any]] = []
    for (r_k, cid_k, pid_k, ev_k, bm_k), rows_m in dev_pool_groups.items():
        if len(rows_m) == 0:
            continue
        p_m = pool_phase4_metrics(rows_m, core_cfg, label="POOLED_DEV")
        first_src = next(
            (r for r in main_metric_rows if r["route"] == r_k and r["config_id"] == cid_k and r["policy_id"] == pid_k and r["eval_variant"] == ev_k and r["branch_mode"] == bm_k),
            {},
        )
        p_clean = _enrich_metrics_row(
            p_m, suite=str(first_src.get("suite", "E5")), window_name="FULL_EVAL", policy_id=pid_k,
            eval_variant=ev_k, input_group=str(first_src.get("input_group", "")),
            complexity_dim=int(first_src.get("complexity_dim", 0)),
            control_only=bool(first_src.get("control_only", False)),
            branch_mode=bm_k,
            fit_applicable=all(bool(r.get("rank_resolution_sufficient", False) or r.get("calibration_status") != "not_applicable") for r in rows_m),
        )
        p_clean["every_dev_machine_meets_fp"] = bool(all(bool(r["meets_fp_budget"]) for r in rows_m))
        pooled_dev_rows.append(p_clean)
        main_metric_rows.append(p_clean)

    # Append POOLED_DEV comparison rows to ablation_rows for side-by-side failure vs PRIO summary.
    pooled_by_key = {
        (r["route"], r["config_id"], r["policy_id"], r["eval_variant"], r["branch_mode"]): r
        for r in pooled_dev_rows
    }
    ablation_keys = sorted(
        {(r["route"], r["config_id"], r["policy_id"], r["eval_variant"], r["branch_mode"]) for r in ablation_rows}
    )
    for grp_k in ablation_keys:
        p_row = pooled_by_key.get(grp_k)
        if p_row is None:
            continue
        r_k, cid_k, pid_k, ev_k, bm_k = grp_k
        ref_pol_p = "T2_quarantine_w200" if pid_k == "T2_quarantine_w200" else "T0_fixed_h0"
        p_ref = pooled_by_key.get(("A", "A_rt_r20", ref_pol_p, "native", "standalone"))
        dev_ab_subs = [
            r for r in ablation_rows
            if r["machine"] != "POOLED_DEV"
            and r["machine"] in dev_machines
            and r["route"] == r_k
            and r["config_id"] == cid_k
            and r["policy_id"] == pid_k
            and r["eval_variant"] == ev_k
            and r["branch_mode"] == bm_k
        ]
        ab_p = dict(p_row)
        a_fh_p = int(p_ref["first_hit"]) if p_ref is not None else 0
        a_fp_p = int(p_ref["fp"]) if p_ref is not None else 0
        a_rate_p = float(p_ref["fp_per_1000"]) if p_ref is not None else float("nan")
        ab_p["a_rt_first_hit"] = a_fh_p
        ab_p["a_rt_fp_used"] = sum(int(r.get("a_rt_fp_used", 0)) for r in dev_ab_subs)
        ab_p["a_rt_fp_budget_max"] = sum(int(r.get("a_rt_fp_budget_max", 0)) for r in dev_ab_subs)
        ab_p["a_rt_fp_headroom_left"] = sum(int(r.get("a_rt_fp_headroom_left", 0)) for r in dev_ab_subs)
        ab_p["a_rt_budget_exhausted"] = bool(ab_p["a_rt_fp_headroom_left"] == 0)
        ab_p["first_hit_delta_vs_a_rt"] = int(ab_p["first_hit"]) - a_fh_p if p_ref is not None else 0
        ab_p["fp_delta_vs_a_rt"] = int(ab_p["fp"]) - a_fp_p if p_ref is not None else 0
        ab_p["fp_per_1000_delta_vs_a_rt"] = (
            round(float(ab_p["fp_per_1000"]) - a_rate_p, 4)
            if (p_ref is not None and math.isfinite(float(ab_p["fp_per_1000"])) and math.isfinite(a_rate_p))
            else float("nan")
        )
        ablation_rows.append(ab_p)

    main_df = pd.DataFrame(main_metric_rows)
    weekly_df = pd.DataFrame(weekly_metric_rows)
    cutoffs_df = pd.DataFrame(cutoff_metric_rows)
    stability_df = pd.DataFrame(stability_rows)
    cu119_df = pd.DataFrame(cu119_rank_rows)
    e4_summary_df = pd.DataFrame(e4_summary_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    e3_cross_df = pd.DataFrame(e3_cross_rows)
    e4_fb_df = pd.DataFrame(e4_fb_rows)

    dev_in_run = [m for m in dev_machines if m in target_machines]
    shift_in_run = [m for m in shift_machines if m in target_machines]
    acceptance_df, failure_df, a_ref_rows = _build_acceptance_summary(
        main_metric_rows=main_metric_rows,
        weekly_metric_rows=weekly_metric_rows,
        stability_rows=stability_rows,
        dev_machines=dev_in_run,
        shift_machines=shift_in_run,
        core_cfg=core_cfg,
    )

    e1_pol_df = pd.DataFrame(e1_policy_rows)
    e1_week_df = pd.DataFrame(e1_weekly_rows)
    e1_blk_df = pd.concat(e1_blocked_parts, ignore_index=True) if e1_blocked_parts else pd.DataFrame()
    e2_res_df = main_df[main_df["suite"] == "E2_E3"].reset_index(drop=True) if not main_df.empty else pd.DataFrame()
    timings_df = timer.to_dataframe()
    timings_path = out_dir / "performance_timings.csv"
    _atomic_to_csv(timings_df, timings_path)

    csv_exports: list[tuple[Path, pd.DataFrame]] = [
        (e1_dir / "e1_v1_diagnostic_repro.csv", v1_diag_df),
        (e1_dir / "e1_art_policy_comparison.csv", e1_pol_df),
        (e1_dir / "e1_art_weekly_windows.csv", e1_week_df),
        (e1_dir / "e1_blocked_first_tires.csv", e1_blk_df),
        (e1_dir / "e1_stress_remove_top_k.csv", e1_stress_topk_df),
        (e1_dir / "e1_stress_leave_one_cal_day_out.csv", e1_stress_lodo_df),
        (e1_dir / "e1_stress_inject_burst.csv", e1_stress_inj_df),
        (e2_dir / "e2_e3_residual_comparison.csv", e2_res_df),
        (e2_dir / "e2_e3_cu119_cluster_ranking.csv", cu119_df),
        (e2_dir / "e2_e3_matched_common_and_combo.csv", ablation_df),
        (e2_dir / "e3_cross_cycle_cusum_exploration.csv", e3_cross_df),
        (e4_dir / "e4_regime_comparison.csv", e4_summary_df),
        (e4_dir / "e4_cu412_feedback_sensitivity.csv", e4_fb_df),
        (e4_dir / "e4_contamination_audit.csv", e4_contam_df),
        (e5_dir / "e5_all_routes_ledger.csv", main_df),
        (e5_dir / "e5_weekly_windows_top_routes.csv", weekly_df),
        (e5_dir / "e5_cutoffs_10_20_30.csv", cutoffs_df),
        (e5_dir / "e5_regime_stability.csv", stability_df),
        (e5_dir / "e5_branch_ablation_and_priority.csv", ablation_df),
        (e5_dir / "e5_acceptance_summary.csv", acceptance_df),
        (e5_dir / "e5_failure_and_gap_cases.csv", failure_df),
    ]
    for path_csv, frame in csv_exports:
        _atomic_to_csv(frame, path_csv)

    recommended_cands = (
        acceptance_df[
            acceptance_df["passes_all_acceptance_gates"]
            & (acceptance_df["config_id"] != "A_rt_r20")
        ]
        if not acceptance_df.empty
        else pd.DataFrame()
    )
    a_rt_base_t0_row = a_ref_rows.get(("CU109", "T0_fixed_h0"))
    baseline_pooled = next(
        (r for r in pooled_dev_rows if r["route"] == "A" and r["config_id"] == "A_rt_r20" and r["policy_id"] == "T0_fixed_h0" and r["branch_mode"] == "standalone"),
        {},
    )
    perf_summary = timer.summarize(wall_elapsed_s=time.perf_counter() - t_study0)

    manifest = {
        "interface_version_v2": INTERFACE_VERSION_V2,
        "git_head": _read_git_head(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seed": use_seed,
        "run_dir": str(out_dir),
        "authorized_machines_loaded": target_machines,
        "excluded_frozen_machines": list(core_cfg["scope"]["excluded_frozen_machines"]),
        "routes_executed": sorted(selected_routes),
        "resume_enabled": bool(resume),
        "resumed_machines": resumed_machines,
        "executed_machines": executed_machines,
        "arrival_time_is_simulated": bool(replay_cfg["replay_v2"]["arrival_time_is_simulated"]),
        "label_blind_main_fit_cal": True,
        "predictions_saved_before_label_join": True,
        "integrated_label_isolation_check": label_iso_check,
        "posthoc_days_lt_6_non_zero_count": days_lt_6_by_mc,
        "source_sha256": source_hashes,
        "predictions_files": {
            "eval_cycle_decisions_before_labels": str(pred_parquet),
            "e1_threshold_timelines": str(e1_tl_parquet),
            "e4_regime_timelines": str(e4_tl_parquet),
        },
        "performance_timings_csv": str(timings_path),
        "performance_summary": perf_summary,
        "n_frozen_prediction_rows": n_frozen_pred_rows,
        "n_unique_candidates_evaluated": int(len(acceptance_df)),
        "baseline_a_rt_r20_t0_pooled_dev": baseline_pooled,
        "cu109_a_rt_r20_t0_sample_check": bool(a_rt_base_t0_row is not None),
        "cu308_dual_parallel_matches_long_term_fixed": cu308_dual_parallel_check,
        "e1_v1_diagnostic_sources": v1_diag_source_audit,
        "any_non_baseline_candidate_passed_all_gates": bool(len(recommended_cands) > 0),
        "recommended_candidate_count": int(len(recommended_cands)),
        "conclusion_retain_baseline_reason": (
            "candidate_found_pass_all_gates"
            if len(recommended_cands) > 0
            else "no_candidate_passed_all_dev_and_cu412_and_repeat_window_gates_retain_A_rt_r20"
        ),
    }
    _atomic_write_text(
        out_dir / "run_manifest.json",
        json.dumps(manifest, indent=2, default=str, ensure_ascii=False),
    )

    return {
        "out_dir": str(out_dir),
        "manifest": manifest,
        "performance_timings": timings_df,
        "v1_diagnostic": v1_diag_df,
        "e1_policy": e1_pol_df,
        "e1_weekly": e1_week_df,
        "e1_blocked": e1_blk_df,
        "e1_stress_topk": e1_stress_topk_df,
        "e1_stress_lodo": e1_stress_lodo_df,
        "e1_stress_inject": e1_stress_inj_df,
        "e2_cv": e2_cv_df,
        "e2_e3_residual": e2_res_df,
        "cu119_ranking": cu119_df,
        "e3_cross_cycle": e3_cross_df,
        "e4_summary": e4_summary_df,
        "e4_feedback": e4_fb_df,
        "e4_contamination": e4_contam_df,
        "main_ledger": main_df,
        "weekly_ledger": weekly_df,
        "cutoffs_ledger": cutoffs_df,
        "stability_ledger": stability_df,
        "ablation_ledger": ablation_df,
        "acceptance_summary": acceptance_df,
        "failure_cases": failure_df,
    }


__all__ = [
    "FrozenRunArtifact",
    "MachineLabelGroundTruth",
    "MachineReplayContext",
    "WEEKLY_WINDOW_NAMES",
    "run_joint_selection_study_v2",
]
