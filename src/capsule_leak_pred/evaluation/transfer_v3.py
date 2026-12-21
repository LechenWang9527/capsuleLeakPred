"""Third-round (v3) cross-machine transfer and weak-leak shared contracts, F0/F1/F3/F4 core.

依赖方向与隔离规则
------------------
1. 依赖单向：B（``models/auto_reference_v3.py``）、C（``features/compensation_v3.py``、
   ``models/compensation_v3.py``）与 D（``evaluation/onboarding_v3.py``、``models/sequence_v3.py``）
   仅可从本模块及已有 ``features/joint_inputs.py``、``evaluation/replay_v2.py`` 导入共用契约。
   本模块顶层禁止导入 B/C/D 模块（仅在后续联调入口按需懒加载）。
2. 标签与机号隔离：算法层只接收匿名 ``state_key`` 的无标签 ``TransferInputV3``，严禁含
   ``FORBIDDEN_INPUT_LABEL_COLS_V3``，严禁按机号分支评分。真实机号与标签仅留在 A 的
   ``LabelStoreV3`` 与事后汇总层。
3. 机台范围：开发机仅限 ``CU109``、``CU119``、``CU308``；禁用 ``CU412``、``CUG02``/``G02``；
   ``CU410`` 在 F4 冻结与独立复核门槛通过前硬隔离。

共用数组/表列与状态生命周期
---------------------------
1. 因果逐秒输入 ``CAUSAL_OBS_COLUMNS_V3``（``TransferInputV3.observations``）：
   ``state_key`` (str), ``machine`` (str, 同 state_key), ``cycle_idx`` (int64), ``start_sec`` (int64),
   ``obs_time_s`` (float64), ``arrival_time_s`` (float64, >= obs_time_s), ``rel_start_s`` (float64),
   ``rel_t0_s`` (float64, 排气 t0 前严格 NaN), ``stage`` (str: P0|P1|P2A|P2B|P3A|P3B|P4A|B_P4B),
   ``stage_elapsed_s`` (float64), ``stage_progress`` (float64),
   ``temp_c/temp_valid/temp_fresh``, ``pressure_bar/pressure_valid/pressure_fresh``,
   ``pressure_setpoint_bar/pressure_setpoint_valid`` (缺设定值时 NaN/False),
   ``valve_pct/valve_valid/valve_fresh``, ``before_unload``, ``late_gate_ok``, ``arrival_is_simulated``.
2. 周期表元信息 ``TRANSFER_CYCLE_META_COLUMNS_V3``（附于 ``TransferInputV3.cycles``）：
   ``state_key``, ``cycle_idx``, ``start_sec``, ``day``, ``date``,
   ``capsule_id``, ``capsule_id_verified``, ``bladder_change_flag``,
   ``recipe_id``, ``recipe_verified``, ``long_stop_flag``.
3. 共用逐时刻评分输出 ``PER_TIME_SCORE_COLUMNS_V3``（所有评分器必填）：
   ``state_key`` (str), ``cycle_idx`` (int64), ``config_id`` (str), ``branch`` (str),
   ``obs_time_s`` (float64), ``arrival_time_s`` (float64), ``evidence_time_s`` (float64, >= arrival_time_s),
   ``rel_t0_s`` (float64), ``stage`` (str, 非空),
   ``raw_score`` (float64: scorable=True 时有限, False 时严格 NaN),
   ``threshold`` (float64: 未加门槛时 NaN), ``scorable`` (bool),
   ``reason`` (str: scorable=False 时非空), ``ref_version`` (str: 非空).
   可选诊断列 ``OPTIONAL_SCORE_COLUMNS_V3``：``machine``, ``abs_time_s``, ``timing_label``,
   ``fallback_used``, ``is_applicable``, ``ref_mode``, ``support_n``,
   ``action_id``, ``action_time_s`` (有限时必须 <= evidence_time_s), ``quarantine_recommended``.
   每条输入周期至少输出一行；使用 :func:`validate_per_time_scores_v3` 验收。
4. 跨胎序列输入 ``SEQUENCE_INPUT_COLUMNS_V3``（C->D 桥梁）：
   ``state_key``, ``cycle_idx``, ``start_sec``, ``day``, ``hold_resid_summary``, ``hold_scorable``,
   ``capsule_id``, ``capsule_id_verified``, ``bladder_change_flag``,
   ``recipe_id``, ``recipe_verified``, ``long_stop_flag``, ``evidence_time_s``.
5. 状态生命周期（严格顺序）：
   (a) 源先验仅用源机 ``day < 6`` 无标签数据拟合；
   (b) 每胎开始前调用 ``get_threshold(state)`` 冻结整胎门槛与就绪状态，未就绪严禁标为正常；
   (c) 胎内按 ``(arrival_time_s, evidence_time_s)`` 因果评分，首次严格 ``> threshold`` 即锁定报警；
   (d) 胎结束后调用 ``update_after_cycle(...)`` 接纳或隔离并记录原因；模式切换仅在周期间发生；
   (e) 断电/重启须支持 ``serialize_state`` / ``deserialize_state`` 与 ``rollback_to_last_verified``。

哈基米 B（``models/auto_reference_v3.py``）冻结接口
---------------------------------------------------
工厂函数：``make_auto_reference_policy(cfg: Mapping[str, Any] | None = None) -> AutoReferencePolicyV3``
实现 :class:`AutoReferencePolicyV3` 协议（覆写 G0–G3 必需 policy_id：``G0_source_frozen``、
``G1_local_T0``、``G1_local_T2``、``G2_shared_blend``、``G3_shared_to_local_T2``）：
- ``list_specs() -> list[AutoRefSpecV3]``
- ``fit_source_prior(source_summaries: Sequence[SourceReferenceSummaryV3], spec: AutoRefSpecV3) -> SourcePriorV3``
- ``init_target_state(state_key: str, config_id: str, spec: AutoRefSpecV3, *, prior: SourcePriorV3 | None = None, target_history: TargetHistorySeedV3 | None = None, scenario: str = "Z") -> AutoRefStateV3``
- ``get_threshold(state: AutoRefStateV3) -> AutoRefDecisionV3``
- ``update_after_cycle(state: AutoRefStateV3, *, cycle_idx: int, day: int, start_sec: float, cycle_score: float, scorable: bool, alarm: bool, quality_valid: bool = True, suspected_switch: bool = False) -> tuple[AutoRefStateV3, AutoRefUpdateRecordV3]``
- ``serialize_state(state: AutoRefStateV3) -> dict[str, Any]``
- ``deserialize_state(payload: Mapping[str, Any]) -> AutoRefStateV3``
- ``rollback_to_last_verified(state: AutoRefStateV3, *, reason: str = "rollback") -> AutoRefStateV3``

B 自测示例::

    from capsule_leak_pred.evaluation.transfer_v3 import (
        RealTimeRouteAModelV3, make_f1_synthetic_fold_fixture, run_transfer_replay_v3,
        verify_interleaved_state_isolation, verify_restart_resume_invariance, verify_stranger_id_invariance,
    )
    world = make_f1_synthetic_fold_fixture(seed=42)
    policy = make_auto_reference_policy()
    spec = policy.list_specs()[0]
    scorer = RealTimeRouteAModelV3()
    sc_cfg = scorer.list_configs()[0]
    prior = policy.fit_source_prior(world.source_summaries_a_rt, spec)
    res = run_transfer_replay_v3(
        world.target_z_input, scorer, sc_cfg, policy, spec, prior=prior, scenario="Z",
    )
    assert verify_stranger_id_invariance(world.target_z_input, scorer, sc_cfg, policy, spec, prior=prior)["passed"]
    assert verify_restart_resume_invariance(world.target_z_input, scorer, sc_cfg, policy, spec, prior=prior)["passed"]

哈基米 C（``features/compensation_v3.py``、``models/compensation_v3.py``）冻结接口
-----------------------------------------------------------------------------------
工厂函数：``make_compensation_model(cfg: Mapping[str, Any] | None = None) -> CausalScorerV3``
实现 :class:`CausalScorerV3`（并建议实现 :class:`TransferableScorerV3` 与 :class:`ValveAuditProviderV3`）：
- ``route: str``（如 ``"W_COMP"``）
- ``list_configs() -> list[RouteConfigSpec]``（必需含 ``W1_valve_peak``、``W1_valve_cost_30s``、
  ``W2_press_recovery``、``W3_joint_w1_w2``）
- ``fit(train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult``
- ``score(eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame``（返回 ``PER_TIME_SCORE_COLUMNS_V3``）
- 可选源迁移：``fit_from_sources(source_inputs: Sequence[TransferInputV3], config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult``
- W0 阀门诊断：``audit_valve_channel(eval_input: TransferInputV3, fit_result: RouteFitResult) -> ValveChannelAuditV3``
约束：保压段仅限在线确认的 P2A/P2B/P3B 且未降压；W2 响应取动作后 5–7s 首个到达实测压力，
``evidence_time_s`` 为响应到达时刻，严禁反填至 ``action_time_s``；阀门缺失或常量返 ``applicable=False``。

C 自测示例::

    from capsule_leak_pred.evaluation.transfer_v3 import (
        make_transfer_v3_fixture, make_truncated_transfer_samples,
        validate_per_time_scores_v3, verify_transfer_prefix_invariance,
    )
    fx = make_transfer_v3_fixture(state_key="SYN_C1", valve_active=True, seed=42)
    model = make_compensation_model()
    cfg_spec = model.list_configs()[0]
    fit_res = model.fit(fx.fit_input, cfg_spec, seed=42)
    scores_df = model.score(fx.eval_input, fit_res)
    validate_per_time_scores_v3(scores_df, fx.eval_input, cfg_spec)
    assert verify_transfer_prefix_invariance(model, cfg_spec, fit_res, fx.eval_input)["passed"]

哈基米 D（``models/sequence_v3.py``、``evaluation/onboarding_v3.py``）冻结接口
-------------------------------------------------------------------------------
1. ``models/sequence_v3.py`` 工厂：``make_sequence_model(cfg: Mapping[str, Any] | None = None) -> CrossCycleSequenceModelV3``
   - ``fit(train_seq_df: pd.DataFrame, *, seed: int = 42) -> SequenceFitResultV3``
   - ``score_stream(eval_seq_df: pd.DataFrame, fit_result: SequenceFitResultV3, *, allow_unverified_exploratory: bool = False) -> SequenceScoreResultV3``
   输入严格遵循 ``SEQUENCE_INPUT_COLUMNS_V3``；同输出 ``W4_cusum_k05`` 与 ``W4_prev1_ctrl``；
   换囊、换工艺、长停或身份未核实即断开，缺身份时 ``formal_claim_allowed=False`` 并留存原因。
2. ``evaluation/onboarding_v3.py`` 函数签名：
   - ``run_z2_onboarding_sensitivity(target_input: TransferInputV3, prior: SourcePriorV3 | None, policy: AutoReferencePolicyV3, spec: AutoRefSpecV3, scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, *, start_days: Sequence[int] = (13, 20, 27), cfg: Mapping[str, Any] | None = None) -> Z2ReplayOutputV3``
   - ``run_onboarding_audit_v3(target_input: TransferInputV3, prior: SourcePriorV3 | None, policy: AutoReferencePolicyV3, spec: AutoRefSpecV3, scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, *, peer_inputs: Sequence[TransferInputV3] = (), cfg: Mapping[str, Any] | None = None, seed: int = 42) -> OnboardingAuditReportV3``
   - ``run_capacity_benchmark_v3(sample_input: TransferInputV3, prior: SourcePriorV3 | None, policy: AutoReferencePolicyV3, spec: AutoRefSpecV3, scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, *, state_counts: Sequence[int] = (100, 500), n_cycles_per_state: int = 20, seed: int = 42) -> pd.DataFrame``
     （返回列 ``CAPACITY_COLUMNS_V3``，显式标 ``capacity_only_no_sample_inflation=True``）。

D 自测示例::

    from capsule_leak_pred.evaluation.transfer_v3 import (
        BaselineG1FixedPolicyV3, RealTimeRouteAModelV3,
        extract_sequence_input_from_scores_v3, make_transfer_v3_fixture,
    )
    fx = make_transfer_v3_fixture(state_key="SYN_D1", capsule_identity_verified=True, seed=42)
    seq_model = make_sequence_model()
    fit_seq = seq_model.fit(fx.sequence_fit_df, seed=42)
    seq_out = seq_model.score_stream(fx.sequence_eval_df, fit_seq)
    assert seq_out.formal_claim_allowed
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import logging
import math
import os
import pickle
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pyarrow as pa

from capsule_leak_pred.evaluation.joint_selection import (
    BranchScaleParams,
    JointCalibrationState,
    compare_paired_lead_time,
    compute_phase4_metrics,
    compute_regime_stability,
    fit_branch_scalers,
    strip_internal_metric_fields,
)
from capsule_leak_pred.evaluation.replay_v2 import (
    CAUSAL_OBS_COLUMNS,
    INTERFACE_VERSION_V2,
    PER_TIME_SCORE_COLUMNS_V2,
    CausalScorerModel,
    CycleDecisionV2,
    RealTimeRouteAModel,
    ReplayInputV2,
    V1RouteAdapter,
    adapt_v1_scores_to_v2,
    aggregate_cycle_decisions_v2,
    build_causal_observation_frame,
    build_per_time_score_frame_v2,
    compute_unified_scores_array_v2,
    make_rt_r20_config,
    make_rt_r30_config,
    resolve_causal_per_time_scores,
    validate_per_time_scores_v2,
)
from capsule_leak_pred.evaluation.stage_selection import assign_leak_events, wilson_ci
from capsule_leak_pred.features.joint_inputs import (
    FORBIDDEN_INPUT_LABEL_COLS,
    ChannelAvailability,
    FitJointReference,
    JointInputBundle,
    JointPrefixCurves,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    _default_fixture_config,
    extract_joint_bundle,
    fit_joint_reference,
    load_joint_config,
    load_machine_telemetry,
    make_minimal_joint_fixture,
)
from capsule_leak_pred.features.stage_selection import (
    FitStageReference,
    _clean_temperature,
    _detect_causal_b_p4b_stop,
    _detect_causal_exhaust_anchor,
    _detect_causal_p1_and_pre_stages,
    _detect_value_change_fresh,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frozen v3 Constants, Scope Rules, and Canonical Schemas
# ---------------------------------------------------------------------------

INTERFACE_VERSION_V3 = "transfer_v3.0"
NEUTRAL_INTERNAL_KEY = "ANON_INTERNAL_STREAM"

FROZEN_CYCLE_KEY: tuple[str, ...] = ("machine", "cycle_idx", "start_sec")
ALLOWED_DEV_MACHINES: tuple[str, ...] = ("CU109", "CU119", "CU308")
DISABLED_V3_MACHINES: tuple[str, ...] = ("CU412", "CUG02", "G02")
HOLDOUT_MACHINE = "CU410"

FORBIDDEN_INPUT_LABEL_COLS_V3: frozenset[str] = frozenset(
    set(FORBIDDEN_INPUT_LABEL_COLS)
    | {"label", "y_eval", "qc_class", "fc60_label", "capsule_leak"}
)

CAUSAL_OBS_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "machine",
    "cycle_idx",
    "start_sec",
    "obs_time_s",
    "arrival_time_s",
    "rel_start_s",
    "rel_t0_s",
    "stage",
    "stage_elapsed_s",
    "stage_progress",
    "temp_c",
    "temp_valid",
    "temp_fresh",
    "pressure_bar",
    "pressure_valid",
    "pressure_fresh",
    "pressure_setpoint_bar",
    "pressure_setpoint_valid",
    "valve_pct",
    "valve_valid",
    "valve_fresh",
    "before_unload",
    "late_gate_ok",
    "arrival_is_simulated",
)

TRANSFER_CYCLE_META_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "cycle_idx",
    "start_sec",
    "day",
    "date",
    "capsule_id",
    "capsule_id_verified",
    "bladder_change_flag",
    "recipe_id",
    "recipe_verified",
    "long_stop_flag",
)

PER_TIME_SCORE_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "cycle_idx",
    "config_id",
    "branch",
    "obs_time_s",
    "arrival_time_s",
    "evidence_time_s",
    "rel_t0_s",
    "stage",
    "raw_score",
    "threshold",
    "scorable",
    "reason",
    "ref_version",
)

OPTIONAL_SCORE_COLUMNS_V3: tuple[str, ...] = (
    "machine",
    "abs_time_s",
    "timing_label",
    "fallback_used",
    "is_applicable",
    "ref_mode",
    "support_n",
    "action_id",
    "action_time_s",
    "quarantine_recommended",
)

SEQUENCE_INPUT_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "cycle_idx",
    "start_sec",
    "day",
    "hold_resid_summary",
    "hold_scorable",
    "capsule_id",
    "capsule_id_verified",
    "bladder_change_flag",
    "recipe_id",
    "recipe_verified",
    "long_stop_flag",
    "evidence_time_s",
)

CAPACITY_COLUMNS_V3: tuple[str, ...] = (
    "policy_id",
    "config_id",
    "n_states",
    "n_cycles_per_state",
    "total_cycles_processed",
    "wall_elapsed_s",
    "throughput_cycles_per_s",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
    "peak_memory_mb",
    "state_bytes_per_machine",
    "total_state_mb",
    "capacity_only_no_sample_inflation",
    "site_latency_budget_known",
)

ARCHETYPE_NAMES_V3: tuple[str, ...] = (
    "normal_continuous",
    "missing_temp_p4a",
    "late_second_temp_point",
    "broken_anchor",
    "early_unload",
    "restart_cycle",
    "positive_arrival_delay",
    "high_score_valve_normal_control",
    "o_class",
    "pressure_outage",
    "single_early_leak",
    "out_of_order_arrival",
    "bladder_change",
    "four_tire_cluster",
    "cross_week_boundary_event",
)

WEEKLY_WINDOWS_V3: tuple[tuple[str, int, int | None], ...] = (
    ("W1_Nov07_13", 6, 13),
    ("W2_Nov14_20", 13, 20),
    ("W3_Nov21_27", 20, 27),
    ("W4_Nov28_end", 27, None),
)

COLD_START_CYCLE_BINS: tuple[tuple[int, int | None], ...] = (
    (1, 20),
    (21, 50),
    (51, 100),
    (101, 200),
    (201, None),
)

Z2_START_DAYS: tuple[int, ...] = (13, 20, 27)

NEW_MACHINE_WIRING_REQUIREMENTS: tuple[dict[str, Any], ...] = (
    {
        "item": "cycle_start_clock",
        "required": True,
        "unit_or_format": "epoch_seconds (Asia/Singapore) monotonic int64",
        "purpose": "Frozen cycle identity (machine, cycle_idx, start_sec) and restart gap detection.",
        "fallback_if_missing": "cannot_onboard",
    },
    {
        "item": "actual_bladder_pressure",
        "required": True,
        "unit_or_format": "bar, 1 Hz or event-timestamped with QualityState",
        "purpose": "Causal stage confirmation (P1/P2/P3/P4A), 6 bar exhaust anchor t0, and W2 pressure recovery.",
        "fallback_if_missing": "cannot_onboard (never substitute setpoint)",
    },
    {
        "item": "leak_detection_temperature",
        "required": True,
        "unit_or_format": "deg C in (0, 200), with explicit fresh/change flag",
        "purpose": "Real-time Route A (0-20 s rise) and local FPCA baseline; held values must not count as new points.",
        "fallback_if_missing": "unscorable_temp_branch",
    },
    {
        "item": "arrival_clock",
        "required": False,
        "unit_or_format": "system arrival timestamp >= obs_time_s",
        "purpose": "Real-time intervention latency and delayed-packet ordering.",
        "fallback_if_missing": "simulate arrival=obs+0s and set arrival_time_is_simulated=True; report relative time only",
    },
    {
        "item": "inlet_valve_channel",
        "required": False,
        "unit_or_format": "percent opening or control output, with semantic verification flag",
        "purpose": "Optional W1/W2/W3 compensation branches; label as valve_signal_unverified if command vs feedback unknown.",
        "fallback_if_missing": "mark W1/W2/W3 not_applicable and retain Route A",
    },
    {
        "item": "pressure_setpoint",
        "required": False,
        "unit_or_format": "bar, aligned with obs_time_s",
        "purpose": "Preferred pressure target for W1/W2 hold-stage error.",
        "fallback_if_missing": "use causal pre-action confirmed stage plateau with pressure_setpoint_valid=False",
    },
    {
        "item": "capsule_and_recipe_metadata",
        "required": False,
        "unit_or_format": "verified bladder/capsule ID, swap events, and recipe version",
        "purpose": "Mandatory boundary reset for formal W4 cross-cycle CUSUM and regime tracking.",
        "fallback_if_missing": "set verified=False; block formal W4 claims and keep audit evidence",
    },
    {
        "item": "post_hoc_quality_labels",
        "required": False,
        "unit_or_format": "FC60 X/ (leak=1), O/ (-1), unmatched (0) joined strictly offline by A",
        "purpose": "Offline evaluation only; strictly stripped before any model, reference, or threshold code.",
        "fallback_if_missing": "run unlabeled monitoring; report detection as unknown",
    },
)


# ---------------------------------------------------------------------------
# Shared Dataclasses & Frozen B / C / D Protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1FoldSpec:
    """One leave-one-machine-out outer fold for F1 cross-machine transfer."""

    fold_id: int
    source_machines: tuple[str, ...]
    target_machine: str


F1_OUTER_FOLDS: tuple[F1FoldSpec, ...] = (
    F1FoldSpec(fold_id=1, source_machines=("CU109", "CU308"), target_machine="CU119"),
    F1FoldSpec(fold_id=2, source_machines=("CU119", "CU308"), target_machine="CU109"),
    F1FoldSpec(fold_id=3, source_machines=("CU109", "CU119"), target_machine="CU308"),
)


@dataclass(frozen=True)
class ChannelMetadataV3:
    """Label-free, machine-ID-free channel and clock metadata passed into algorithms."""

    state_key: str
    temp_source_type: str
    pressure_source_type: str
    pressure_setpoint_available: bool
    valve_present: bool
    valve_semantic_status: str  # "unknown_valve_signal" | "control_output_verified" | "actual_opening_verified" | "unavailable"
    valve_unit: str = "pct"
    capsule_identity_available: bool = False
    recipe_metadata_available: bool = False
    arrival_time_mode: str = "simulated_zero_delay_device_time"
    arrival_time_is_simulated: bool = True
    has_site_deadline_clock: bool = False

    def with_state_key(self, new_state_key: str) -> ChannelMetadataV3:
        return ChannelMetadataV3(
            state_key=str(new_state_key),
            temp_source_type=self.temp_source_type,
            pressure_source_type=self.pressure_source_type,
            pressure_setpoint_available=self.pressure_setpoint_available,
            valve_present=self.valve_present,
            valve_semantic_status=self.valve_semantic_status,
            valve_unit=self.valve_unit,
            capsule_identity_available=self.capsule_identity_available,
            recipe_metadata_available=self.recipe_metadata_available,
            arrival_time_mode=self.arrival_time_mode,
            arrival_time_is_simulated=self.arrival_time_is_simulated,
            has_site_deadline_clock=self.has_site_deadline_clock,
        )


@dataclass
class LabelStoreV3:
    """Post-hoc ground-truth label container held exclusively by Group A evaluation."""

    machine: str
    state_key: str
    cycle_idx: np.ndarray
    start_sec: np.ndarray
    day: np.ndarray
    date: np.ndarray
    y: np.ndarray
    event_id: np.ndarray
    is_first_tire: np.ndarray
    pos_seq: np.ndarray

    def subset(self, mask_or_idx: np.ndarray) -> LabelStoreV3:
        arr = np.asarray(mask_or_idx)
        pos = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)
        return LabelStoreV3(
            machine=self.machine,
            state_key=self.state_key,
            cycle_idx=self.cycle_idx[pos].copy(),
            start_sec=self.start_sec[pos].copy(),
            day=self.day[pos].copy(),
            date=self.date[pos].copy(),
            y=self.y[pos].copy(),
            event_id=self.event_id[pos].copy(),
            is_first_tire=self.is_first_tire[pos].copy(),
            pos_seq=self.pos_seq[pos].copy(),
        )

    def align_to_cycles(self, cycles_df: pd.DataFrame) -> LabelStoreV3:
        """Align label arrays 1:1 to an evaluated cycles DataFrame by frozen (cycle_idx, start_sec)."""
        cids = cycles_df["cycle_idx"].to_numpy(dtype=np.int64)
        starts = cycles_df["start_sec"].to_numpy(dtype=np.int64)
        lookup = {
            (int(c), int(s)): i
            for i, (c, s) in enumerate(zip(self.cycle_idx.tolist(), self.start_sec.tolist(), strict=True))
        }
        try:
            pos = np.array([lookup[(int(c), int(s))] for c, s in zip(cids.tolist(), starts.tolist(), strict=True)], dtype=np.int64)
        except KeyError as exc:
            raise KeyError(f"Frozen cycle key (cycle_idx, start_sec) missing in LabelStoreV3: {exc.args[0]}") from exc
        return self.subset(pos)


@dataclass
class TransferInputV3:
    """Strictly label-free, anonymized causal input bundle and observation stream for v3."""

    state_key: str
    split_role: str
    fold_id: int
    bundle: JointInputBundle
    metadata: ChannelMetadataV3
    observations: pd.DataFrame | None = None
    rel_t0_cutoff: int | None = None
    cutoff_abs_time_s: float | None = None

    def __post_init__(self) -> None:
        if not str(self.state_key).strip():
            raise ValueError("TransferInputV3.state_key must be non-empty")
        if self.bundle.machine != self.state_key:
            raise ValueError(
                f"TransferInputV3 state_key {self.state_key!r} != bundle.machine {self.bundle.machine!r}"
            )
        if self.metadata.state_key != self.state_key:
            raise ValueError(
                f"TransferInputV3 state_key {self.state_key!r} != metadata.state_key {self.metadata.state_key!r}"
            )
        forbidden_cyc = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(self.bundle.cycles.columns)
        if forbidden_cyc:
            raise ValueError(
                f"TransferInputV3.cycles must not contain label columns: {sorted(forbidden_cyc)}"
            )
        missing_meta = [c for c in TRANSFER_CYCLE_META_COLUMNS_V3 if c not in self.bundle.cycles.columns]
        if missing_meta:
            raise ValueError(f"TransferInputV3.cycles missing metadata columns: {missing_meta}")
        if self.observations is not None:
            forbidden_obs = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(self.observations.columns)
            if forbidden_obs:
                raise ValueError(
                    f"TransferInputV3.observations must not contain label columns: {sorted(forbidden_obs)}"
                )
            missing_obs = [c for c in CAUSAL_OBS_COLUMNS_V3 if c not in self.observations.columns]
            if missing_obs:
                raise ValueError(f"TransferInputV3.observations missing columns: {missing_obs}")

    @property
    def cycles(self) -> pd.DataFrame:
        return self.bundle.cycles

    @property
    def curves(self) -> JointPrefixCurves:
        return self.bundle.curves

    @property
    def fit_ref(self) -> FitJointReference:
        return self.bundle.fit_ref

    @property
    def channel_availability(self) -> ChannelAvailability:
        return self.bundle.channel_availability

    @property
    def n_cycles(self) -> int:
        return self.bundle.n_cycles

    def require_observations(self) -> pd.DataFrame:
        if self.observations is None:
            raise ValueError("TransferInputV3.observations is None; build with include_observations=True")
        return self.observations

    def to_replay_input_v2(
        self,
        *,
        include_observations: bool = True,
        p4a_delayed_only: bool = False,
        p4a_only: bool = False,
    ) -> ReplayInputV2:
        """Project into a label-free ReplayInputV2 view keyed by anonymous state_key."""
        obs_v2: pd.DataFrame | None = None
        if include_observations and self.observations is not None:
            src_obs = self.observations
            if p4a_delayed_only and not src_obs.empty:
                rel_t0 = src_obs["rel_t0_s"].to_numpy(dtype=np.float64)
                arr_t = src_obs["arrival_time_s"].to_numpy(dtype=np.float64)
                obs_t = src_obs["obs_time_s"].to_numpy(dtype=np.float64)
                keep = np.isfinite(rel_t0) & (np.abs(arr_t - obs_t) > 1e-6)
                src_obs = src_obs.loc[keep]
            elif p4a_only and not src_obs.empty:
                rel_t0 = src_obs["rel_t0_s"].to_numpy(dtype=np.float64)
                src_obs = src_obs.loc[np.isfinite(rel_t0)]
            obs_v2 = src_obs[list(CAUSAL_OBS_COLUMNS)].copy()
        return ReplayInputV2(
            machine=self.state_key,
            split_role=self.split_role,
            fold_id=self.fold_id,
            bundle=self.bundle,
            observations=obs_v2,
            arrival_time_mode=self.metadata.arrival_time_mode,
            arrival_time_is_simulated=self.metadata.arrival_time_is_simulated,
            rel_t0_cutoff=self.rel_t0_cutoff,
            cutoff_abs_time_s=self.cutoff_abs_time_s,
        )

    def subset(
        self,
        mask_or_idx: np.ndarray,
        *,
        split_role: str | None = None,
        fold_id: int | None = None,
    ) -> TransferInputV3:
        sub_bundle = self.bundle.subset(mask_or_idx, split_role=split_role, fold_id=fold_id)
        sub_obs: pd.DataFrame | None = None
        if self.observations is not None:
            keep_cids = sub_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            if keep_cids.size == 0 or self.observations.empty:
                sub_obs = self.observations.iloc[0:0].copy()
            else:
                obs_cids = self.observations["cycle_idx"].to_numpy(dtype=np.int64)
                sub_obs = self.observations.loc[np.isin(obs_cids, keep_cids)].reset_index(drop=True)
        return TransferInputV3(
            state_key=self.state_key,
            split_role=sub_bundle.split_role,
            fold_id=sub_bundle.fold_id,
            bundle=sub_bundle,
            metadata=self.metadata,
            observations=sub_obs,
            rel_t0_cutoff=self.rel_t0_cutoff,
            cutoff_abs_time_s=self.cutoff_abs_time_s,
        )

    def truncate_before_cycle(self, n_keep: int) -> TransferInputV3:
        """Keep strictly the first n_keep cycles (0..n_keep-1) for future-batch invariance checks."""
        k = max(0, min(int(n_keep), self.n_cycles))
        return self.subset(np.arange(k, dtype=np.int64))

    def iter_single_cycle_inputs(
        self,
        *,
        split_role: str | None = None,
        fold_id: int | None = None,
    ) -> list[TransferInputV3]:
        """Slice into single-cycle TransferInputV3 items in O(N + M)."""
        n = self.n_cycles
        if n == 0:
            return []
        obs_by_cid: dict[int, pd.DataFrame] | None = None
        if self.observations is not None:
            empty_obs = self.observations.iloc[0:0].copy()
            obs_by_cid = (
                {}
                if self.observations.empty
                else {
                    int(cid): grp.reset_index(drop=True)
                    for cid, grp in self.observations.groupby("cycle_idx", sort=False)
                }
            )
        else:
            empty_obs = None

        cids = self.bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        role = split_role or self.split_role
        fid = self.fold_id if fold_id is None else int(fold_id)
        out: list[TransferInputV3] = []
        for i in range(n):
            sub_b = self.bundle.subset(np.array([i], dtype=np.int64), split_role=role, fold_id=fid)
            sub_obs = obs_by_cid.get(int(cids[i]), empty_obs) if obs_by_cid is not None else None
            out.append(
                TransferInputV3(
                    state_key=self.state_key,
                    split_role=sub_b.split_role,
                    fold_id=sub_b.fold_id,
                    bundle=sub_b,
                    metadata=self.metadata,
                    observations=sub_obs,
                    rel_t0_cutoff=self.rel_t0_cutoff,
                    cutoff_abs_time_s=self.cutoff_abs_time_s,
                )
            )
        return out

    @staticmethod
    def _mask_curves_after_arrival_fast(
        sub_bundle: JointInputBundle,
        obs: pd.DataFrame,
        cutoff_by_row: np.ndarray,
    ) -> None:
        """Fast P4A-focused curve masking for unarrived or past-cutoff observations."""
        if sub_bundle.n_cycles == 0:
            return
        delayed_lookup: dict[tuple[int, float], float] = {}
        if not obs.empty:
            rel_t0 = obs["rel_t0_s"].to_numpy(dtype=np.float64)
            obs_dev = obs["obs_time_s"].to_numpy(dtype=np.float64)
            obs_arr = obs["arrival_time_s"].to_numpy(dtype=np.float64)
            p4a_delayed = np.isfinite(rel_t0) & (np.abs(obs_arr - obs_dev) > 1e-6)
            if np.any(p4a_delayed):
                d_sub = obs.loc[p4a_delayed, ["cycle_idx", "obs_time_s", "arrival_time_s"]]
                delayed_lookup = {
                    (int(r.cycle_idx), round(float(r.obs_time_s), 6)): float(r.arrival_time_s)
                    for r in d_sub.itertuples(index=False)
                }
        if not delayed_lookup and np.all(np.isinf(cutoff_by_row)):
            return

        cids = sub_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        anch_valid = sub_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        anch_sec = sub_bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
        curves = sub_bundle.curves
        any_masked = False
        for i in range(sub_bundle.n_cycles):
            if not bool(anch_valid[i]) or not math.isfinite(float(anch_sec[i])):
                continue
            cut_i = float(cutoff_by_row[i])
            if not math.isfinite(cut_i):
                continue
            cid = int(cids[i])
            t0 = float(anch_sec[i])
            for tau_i, tau in enumerate(curves.p4a_offsets_s):
                obs_t = t0 + float(tau)
                arr_t = delayed_lookup.get((cid, round(obs_t, 6)), obs_t)
                if arr_t > cut_i + 1e-9 or obs_t > cut_i + 1e-9:
                    any_masked = True
                    for arr in (
                        curves.temp_rise,
                        curves.temp_raw,
                        curves.traj_dev,
                        curves.pprog_dev,
                        curves.running_max_temp_rise,
                        curves.running_max_traj_dev,
                        curves.pressure,
                        curves.pressure_norm,
                        curves.pressure_progress,
                        curves.press_pos_dev_signed,
                        curves.press_pos_dev_abs,
                        curves.valve,
                        curves.valve_pprog_dev_signed,
                        curves.valve_pprog_dev_abs,
                        curves.valve_comp_resid,
                    ):
                        arr[i, tau_i] = np.nan
                    for marr in (
                        curves.temp_obs_mask,
                        curves.temp_fresh_mask,
                        curves.pressure_obs_mask,
                        curves.pressure_fresh_mask,
                        curves.valve_obs_mask,
                        curves.before_unload_mask,
                        curves.late_gate_ok_mask,
                        curves.decision_change_mask,
                    ):
                        marr[i, tau_i] = False

        if any_masked:
            for i in range(sub_bundle.n_cycles):
                cur_tr = -np.inf
                cur_tj = -np.inf
                seen_tr = False
                seen_tj = False
                for j in range(curves.temp_rise.shape[1]):
                    v_tr = curves.temp_rise[i, j]
                    if math.isfinite(float(v_tr)):
                        seen_tr = True
                        cur_tr = max(cur_tr, float(v_tr))
                    if seen_tr and curves.temp_obs_mask[i, j]:
                        curves.running_max_temp_rise[i, j] = cur_tr
                    v_tj = curves.traj_dev[i, j]
                    if math.isfinite(float(v_tj)):
                        seen_tj = True
                        cur_tj = max(cur_tj, float(v_tj))
                    if seen_tj and curves.temp_obs_mask[i, j]:
                        curves.running_max_traj_dev[i, j] = cur_tj

    def truncate_p4a(self, max_tau: int) -> TransferInputV3:
        """Return a causally truncated copy at P4A offset max_tau (excluding unarrived samples)."""
        k = int(max_tau)
        sub_bundle = self.bundle.truncate_p4a(k)
        sub_obs: pd.DataFrame | None = None
        if self.observations is not None:
            obs = self.observations
            if obs.empty:
                sub_obs = obs.copy()
            else:
                cids = self.bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
                anch_valid = self.bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
                anch_sec = self.bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
                cut_by_row = np.where(
                    anch_valid & np.isfinite(anch_sec),
                    anch_sec + float(k),
                    float("inf"),
                )
                cut_map = {int(cid): float(ct) for cid, ct in zip(cids, cut_by_row, strict=True)}
                obs_cids = obs["cycle_idx"].to_numpy(dtype=np.int64)
                obs_t = obs["obs_time_s"].to_numpy(dtype=np.float64)
                arr_t = obs["arrival_time_s"].to_numpy(dtype=np.float64)
                max_t = np.array([cut_map.get(int(cid), float("inf")) for cid in obs_cids], dtype=np.float64)
                keep = (obs_t <= max_t + 1e-9) & (arr_t <= max_t + 1e-9)
                sub_obs = obs.loc[keep].reset_index(drop=True)
                self._mask_curves_after_arrival_fast(sub_bundle, obs, cut_by_row)
        return TransferInputV3(
            state_key=self.state_key,
            split_role=self.split_role,
            fold_id=self.fold_id,
            bundle=sub_bundle,
            metadata=self.metadata,
            observations=sub_obs,
            rel_t0_cutoff=k,
            cutoff_abs_time_s=self.cutoff_abs_time_s,
        )

    def truncate_at_arrival_time(self, cutoff_arrival_s: float) -> TransferInputV3:
        """Return a causally truncated copy keeping only rows with arrival_time_s <= cut and obs_time_s <= cut."""
        cut = float(cutoff_arrival_s)
        obs = self.require_observations()
        sub_bundle = self.bundle.subset(np.arange(self.n_cycles, dtype=np.int64))
        if obs.empty:
            keep_obs = obs.copy()
        else:
            keep_mask = (
                (obs["arrival_time_s"].to_numpy(dtype=np.float64) <= cut + 1e-9)
                & (obs["obs_time_s"].to_numpy(dtype=np.float64) <= cut + 1e-9)
            )
            keep_obs = obs.loc[keep_mask].reset_index(drop=True)
            self._mask_curves_after_arrival_fast(
                sub_bundle, obs, np.full(sub_bundle.n_cycles, cut, dtype=np.float64)
            )
        return TransferInputV3(
            state_key=self.state_key,
            split_role=self.split_role,
            fold_id=self.fold_id,
            bundle=sub_bundle,
            metadata=self.metadata,
            observations=keep_obs,
            rel_t0_cutoff=self.rel_t0_cutoff,
            cutoff_abs_time_s=cut,
        )


# ---- Group B Frozen Types & Protocol ----


@dataclass(frozen=True)
class AutoRefSpecV3:
    """Declarative specification for one G0-G3 automatic reference / threshold policy."""

    policy_id: str
    family: str  # "G0" | "G1_T0" | "G1_T2" | "G2" | "G3"
    alpha: float = 0.005
    min_cal_rank_n: int = 199
    rolling_window_w: int = 200
    min_target_blend_n: int = 20
    blend_shrinkage_k: float = 50.0
    local_fit_complete_days: int = 3
    upper_quantile: float = 0.95
    quantile_method: str = "linear"
    quarantine_alarms: bool = True
    quarantine_unscorable: bool = True
    quarantine_suspected_switch: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class SourceReferenceSummaryV3:
    """Label-free per-source score distributions strictly from source day < 6."""

    source_key: str
    fit_scores: np.ndarray  # 1D float64 (days 0..2)
    cal_scores: np.ndarray  # 1D float64 (days 3..5)
    fit_resolution_floor: float
    fit_days: int = 3
    cal_days: int = 3


@dataclass(frozen=True)
class SourcePriorV3:
    """Frozen source-machine prior shared across targets without peeking at target data."""

    policy_id: str
    family: str
    source_keys: tuple[str, ...]
    prior_median: float
    prior_scale: float
    prior_std_threshold_h: float
    prior_raw_threshold: float
    per_source_thresholds: dict[str, float]
    per_source_medians: dict[str, float]
    per_source_scales: dict[str, float]
    per_source_std_thresholds: dict[str, float]
    resolution_floor: float
    applicable: bool
    reason: str
    prior_version: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TargetHistorySeedV3:
    """Unlabeled historical target scores for Scenario H (strictly None in Z / Z2)."""

    fit_scores: np.ndarray
    cal_scores: np.ndarray
    fit_days: np.ndarray
    cal_days: np.ndarray
    fit_resolution_floor: float


@dataclass(frozen=True)
class AutoRefDecisionV3:
    """Cycle-start frozen reference and threshold decision emitted before cycle scoring."""

    state_key: str
    policy_id: str
    ready: bool
    threshold: float
    status: str  # source_active | blended_active | local_t0_active | local_t2_active | waiting_local_fit | waiting_local_cal | no_reliable_scale | not_applicable | rollback_active
    active_mode: str  # source_only | blended | local_t0 | local_t2 | waiting | not_applicable
    ref_version: str
    reason: str
    target_valid_n: int
    blend_weight_w: float
    local_cal_n: int
    local_ready: bool
    m_active: float = float("nan")
    s_active: float = float("nan")
    h0_threshold: float = float("nan")


@dataclass(frozen=True)
class AutoRefUpdateRecordV3:
    """Post-cycle admission, quarantine, mode-switch, and rollback audit record."""

    state_key: str
    cycle_idx: int
    day: int
    policy_id: str
    action: str
    admitted_to_update_queue: bool
    admitted_to_bootstrap_queue: bool
    switched_between_cycles: bool
    active_mode_before: str
    active_mode_after: str
    threshold_before: float
    threshold_after: float
    bootstrap_divergence: float
    ref_version_after: str
    reason: str


@dataclass
class AutoRefStateV3:
    """Isolated per-state-key automatic reference state supporting restart & rollback."""

    state_key: str
    config_id: str
    spec: AutoRefSpecV3
    prior: SourcePriorV3 | None
    scenario: str  # "H" | "Z" | "Z2"
    active_mode: str
    ready: bool
    ref_version: str
    step_count: int = 0
    onboarding_start_day: int | None = None
    onboarding_start_sec: float = float("nan")
    completed_days: tuple[int, ...] = ()
    local_fit_scores: tuple[float, ...] = ()
    local_cal_scores: tuple[float, ...] = ()
    update_queue: tuple[float, ...] = ()
    bootstrap_queue: tuple[float, ...] = ()
    local_h0_threshold: float = float("nan")
    local_h0_cal_n: int = 0
    local_ready: bool = False
    first_scorable_cycle_seq: int | None = None
    first_local_ready_cycle_seq: int | None = None
    first_scorable_elapsed_s: float = float("nan")
    first_local_ready_elapsed_s: float = float("nan")
    quarantined_alarm_count: int = 0
    quarantined_unscorable_count: int = 0
    quarantined_switch_count: int = 0
    admitted_count: int = 0
    last_verified_snapshot: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AutoReferencePolicyV3(Protocol):
    """Frozen protocol implemented by Group B (models/auto_reference_v3.py)."""

    def list_specs(self) -> list[AutoRefSpecV3]:
        ...

    def fit_source_prior(
        self,
        source_summaries: Sequence[SourceReferenceSummaryV3],
        spec: AutoRefSpecV3,
    ) -> SourcePriorV3:
        ...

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
        ...

    def get_threshold(self, state: AutoRefStateV3) -> AutoRefDecisionV3:
        ...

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
        ...

    def serialize_state(self, state: AutoRefStateV3) -> dict[str, Any]:
        ...

    def deserialize_state(self, payload: Mapping[str, Any]) -> AutoRefStateV3:
        ...

    def rollback_to_last_verified(
        self,
        state: AutoRefStateV3,
        *,
        reason: str = "rollback",
    ) -> AutoRefStateV3:
        ...


# ---- Group C Frozen Types & Protocols ----


@runtime_checkable
class CausalScorerV3(Protocol):
    """Frozen protocol implemented by Route A_rt, FPCA adapter, and Group C (compensation_v3)."""

    route: str

    def list_configs(self) -> list[RouteConfigSpec]:
        ...

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        ...

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        ...


@runtime_checkable
class TransferableScorerV3(CausalScorerV3, Protocol):
    """Optional zero-history source-transfer extension for Group C supplementary branches."""

    def fit_from_sources(
        self,
        source_inputs: Sequence[TransferInputV3],
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        ...


@dataclass(frozen=True)
class ValveChannelAuditV3:
    """Label-free W0 valve channel semantic and per-cycle diagnostic audit returned by Group C."""

    state_key: str
    valve_present: bool
    valve_active: bool
    semantic_classification: str
    value_min: float
    value_max: float
    value_std: float
    min_positive_step: float
    fresh_rate_hold: float
    fresh_rate_p4a: float
    n_actions_total: int
    median_valid_duration_s: float
    per_cycle_diagnostics: pd.DataFrame
    notes: str = ""


@runtime_checkable
class ValveAuditProviderV3(Protocol):
    """Optional W0 diagnostic audit interface implemented by Group C."""

    def audit_valve_channel(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> ValveChannelAuditV3:
        ...


# ---- Group D Frozen Types & Protocols ----


@dataclass(frozen=True)
class SequenceFitResultV3:
    """Fit-only normalization and identity-verification audit for W4 cross-cycle CUSUM."""

    applicable: bool
    formal_claim_allowed: bool
    status: str  # "ok" | "identity_or_process_unverified" | "insufficient_fit_samples"
    reason: str
    center: float
    scale: float
    tolerance_k: float
    fit_valid_n: int
    capsule_verified_rate: float
    recipe_verified_rate: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SequenceScoreResultV3:
    """Outputs for W4 one-sided CUSUM vs previous-1-cycle stop-loss auxiliary control."""

    state_key: str
    formal_claim_allowed: bool
    exploratory_only: bool
    status: str
    reason: str
    scores_df: pd.DataFrame  # columns include cycle_idx, z_cycle, w4_cusum_k05, w4_prev1_ctrl, segment_id, reset_reason, scorable
    segment_breaks_n: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CrossCycleSequenceModelV3(Protocol):
    """Frozen protocol implemented by Group D (models/sequence_v3.py) for W4 stop-loss auxiliary."""

    def fit(
        self,
        train_seq_df: pd.DataFrame,
        *,
        seed: int = 42,
    ) -> SequenceFitResultV3:
        ...

    def score_stream(
        self,
        eval_seq_df: pd.DataFrame,
        fit_result: SequenceFitResultV3,
        *,
        allow_unverified_exploratory: bool = False,
    ) -> SequenceScoreResultV3:
        ...


@dataclass
class CycleDecisionV3:
    """Whole-cycle irreversible decision table aligned 1:1 with TransferInputV3.cycles."""

    state_key: str
    route: str
    config_id: str
    policy_id: str
    scenario: str
    cycle_idx: np.ndarray
    start_sec: np.ndarray
    day: np.ndarray
    scorable: np.ndarray
    ready: np.ndarray
    alarm: np.ndarray
    decision_status: np.ndarray  # suspected_leak | normal | waiting_not_ready | insufficient_info
    max_score: np.ndarray
    thresholds: np.ndarray
    first_alarm_rel_t0_s: np.ndarray
    first_alarm_obs_time_s: np.ndarray
    first_alarm_arrival_time_s: np.ndarray
    first_alarm_evidence_time_s: np.ndarray
    first_alarm_stage: np.ndarray
    first_alarm_branch: np.ndarray
    trigger_source: np.ndarray
    fallback_used: np.ndarray
    unscorable_reason: np.ndarray
    ref_modes: np.ndarray
    ref_versions: np.ndarray


@dataclass
class TransferReplayResultV3:
    """Frozen label-free replay output before post-hoc label joining."""

    decisions: CycleDecisionV3
    eval_scores: pd.DataFrame
    threshold_timeline: pd.DataFrame
    final_state: AutoRefStateV3
    prediction_sha256: str


@dataclass(frozen=True)
class Z2ReplayOutputV3:
    """Container returned by Group D's Z2 multi-start onboarding sensitivity runner."""

    state_key: str
    policy_id: str
    config_id: str
    start_days: tuple[int, ...]
    replays_by_start_day: dict[int, TransferReplayResultV3]
    summary_df: pd.DataFrame


@dataclass(frozen=True)
class OnboardingAuditReportV3:
    """Container returned by Group D's unmanned onboarding & pollution audit runner."""

    state_key: str
    policy_id: str
    config_id: str
    manual_intervention_count: int
    stranger_id_invariant: bool
    restart_resume_invariant: bool
    interleaved_isolation_passed: bool
    pollution_stress_df: pd.DataFrame
    audit_table_df: pd.DataFrame
    all_passed: bool


@dataclass(frozen=True)
class F1ScenarioSplitV3:
    """Clean F1 split bundle for one fold and scenario (H, Z, or Z2)."""

    fold: F1FoldSpec
    scenario: str
    onboarding_start_day: int
    source_fit_inputs: dict[str, TransferInputV3]
    source_cal_inputs: dict[str, TransferInputV3]
    target_fit_input: TransferInputV3 | None
    target_cal_input: TransferInputV3 | None
    target_eval_input: TransferInputV3


# ---------------------------------------------------------------------------
# Config Loading, Scope Isolation, Holdout Hard Gate & Data Adapter Layer
# ---------------------------------------------------------------------------


def load_transfer_v3_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load transfer_v3 YAML and its linked joint_core YAML configuration."""
    transfer_cfg = load_joint_config(path)
    core_rel = Path(str(transfer_cfg.get("core_config_path", "configs/joint_core.yaml")))
    if core_rel.is_absolute():
        core_path = core_rel
    else:
        repo_root = path.resolve().parents[1] if path.parent.name == "configs" else path.resolve().parent
        cand = repo_root / core_rel
        core_path = cand if cand.exists() else core_rel
    core_cfg = load_joint_config(core_path)
    return transfer_cfg, core_cfg


def assert_v3_dev_scope_allowed(
    machines: Sequence[str],
    transfer_cfg: Mapping[str, Any],
) -> None:
    """Strictly enforce v3 dev scope: only CU109/CU119/CU308 allowed; CU412/CUG02/CU410 blocked."""
    scope = transfer_cfg.get("scope", {})
    allowed = {str(m).strip().upper() for m in scope.get("dev_machines", ALLOWED_DEV_MACHINES)}
    disabled = {str(m).strip().upper() for m in scope.get("disabled_machines", DISABLED_V3_MACHINES)}
    holdout = str(scope.get("holdout_machine", HOLDOUT_MACHINE)).strip().upper()
    for mc in machines:
        norm = str(mc).strip().upper()
        if norm in disabled or "412" in norm or "G02" in norm:
            raise ValueError(f"Machine {mc!r} is disabled in v3 study scope")
        if norm == holdout or "410" in norm:
            raise PermissionError(
                f"Holdout machine {mc!r} is hard-isolated until F4 freeze and independent review pass"
            )
        if norm not in allowed:
            raise ValueError(f"Machine {mc!r} is outside v3 authorized dev machines {sorted(allowed)}")


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_git_head_readonly(root: Path) -> str:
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


def assert_holdout_gate_satisfied(
    freeze_manifest_path: Path,
    root: Path,
    *,
    require_independent_review: bool = True,
) -> dict[str, Any]:
    """Verify F4 freeze manifest, selection gate, independent review signoff, and source hashes."""
    if not freeze_manifest_path.exists():
        raise PermissionError(
            f"CU410 holdout blocked: freeze manifest not found at {freeze_manifest_path}"
        )
    try:
        manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PermissionError(f"CU410 holdout blocked: unreadable freeze manifest: {exc}") from exc

    if not isinstance(manifest, dict):
        raise PermissionError("CU410 holdout blocked: freeze manifest must be a JSON object")
    if not bool(manifest.get("f3_selection_gate_passed", False)):
        raise PermissionError(
            "CU410 holdout blocked: f3_selection_gate_passed is False (retain CU410 untouched)"
        )
    cand_id = str(manifest.get("frozen_candidate_id", "")).strip()
    if not cand_id or cand_id.upper() == "NONE":
        raise PermissionError("CU410 holdout blocked: no qualifying frozen_candidate_id in manifest")
    if require_independent_review:
        if not bool(manifest.get("independent_review_passed", False)):
            raise PermissionError(
                "CU410 holdout blocked: independent_review_passed is False (Group E review required)"
            )
        signoff = str(manifest.get("independent_review_signoff", "")).strip()
        if not signoff:
            raise PermissionError("CU410 holdout blocked: independent_review_signoff is empty")

    source_hashes = manifest.get("source_sha256", {})
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise PermissionError("CU410 holdout blocked: freeze manifest lacks source_sha256 entries")
    mismatches: list[str] = []
    for rel, expected_sha in source_hashes.items():
        actual_sha = _file_sha256(root / str(rel))
        if actual_sha != str(expected_sha):
            mismatches.append(f"{rel}:expected={expected_sha[:12]},actual={actual_sha[:12]}")
    if mismatches:
        raise PermissionError(
            f"CU410 holdout blocked: workspace source hash drift detected: {'; '.join(mismatches)}"
        )
    return manifest


def validate_telemetry_temporal_consistency(tel: MachineTelemetry) -> None:
    """Fail fast on temporal or label/cycle-identity inconsistencies (F0 hard stop)."""
    n = len(tel.starts)
    if not (len(tel.cycle_idx) == n and len(tel.y) == n and len(tel.days) == n and len(tel.dates) == n):
        raise ValueError(f"Inconsistent cycle array lengths for {tel.machine}")
    if n == 0:
        return
    if np.any(tel.starts < 0):
        raise ValueError(f"Negative start_sec detected in {tel.machine}")
    if n > 1 and np.any(np.diff(tel.starts) < 0):
        raise ValueError(f"Non-monotonic start_sec detected in {tel.machine}")
    if n > 1 and np.any(np.diff(tel.days) < 0):
        raise ValueError(f"Non-monotonic day index detected in {tel.machine}")
    if np.unique(tel.cycle_idx).size != n:
        raise ValueError(f"Duplicate cycle_idx detected in {tel.machine}")
    bad_y = set(np.unique(tel.y).tolist()) - {-1, 0, 1}
    if bad_y:
        raise ValueError(f"Unexpected label values {sorted(bad_y)} in {tel.machine}")
    if len(tel.pressure) != len(tel.temp) or len(tel.temp_is_fresh) != len(tel.temp):
        raise ValueError(f"Misaligned telemetry signal lengths for {tel.machine}")
    if tel.valve is not None and len(tel.valve) != len(tel.pressure):
        raise ValueError(f"Misaligned valve signal length for {tel.machine}")


def load_dev_telemetry_v3(
    machine: str,
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
) -> MachineTelemetry:
    """Adapter layer loader strictly restricted to v3 dev machines (CU109, CU119, CU308)."""
    assert_v3_dev_scope_allowed([machine], transfer_cfg)
    tel = load_machine_telemetry(machine, root, core_cfg)
    validate_telemetry_temporal_consistency(tel)
    return tel


def load_holdout_telemetry_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    freeze_manifest_path: Path,
    *,
    require_independent_review: bool = True,
) -> MachineTelemetry:
    """Separate read-only F4 holdout loader for CU410; hard-gated by freeze + independent review."""
    assert_holdout_gate_satisfied(
        freeze_manifest_path,
        root,
        require_independent_review=require_independent_review,
    )
    hcfg = transfer_cfg["holdout_source"]
    mc = str(hcfg.get("machine", HOLDOUT_MACHINE)).strip().upper()
    if mc != HOLDOUT_MACHINE:
        raise ValueError(f"Holdout loader only accepts {HOLDOUT_MACHINE}, got {mc!r}")
    npz_rel = Path(str(hcfg["npz_path"]))
    npz_path = npz_rel if npz_rel.is_absolute() else (root / npz_rel)
    if not npz_path.exists():
        raise FileNotFoundError(f"Holdout telemetry file not found: {npz_path}")

    tcfg = core_cfg["timing"]
    epoch_ts = pd.Timestamp(tcfg["epoch_iso"], tz=tcfg["timezone"])
    epoch_sec = float(epoch_ts.timestamp())
    eps = float(core_cfg["stages"]["value_change_eps"])

    with np.load(npz_path) as z:
        pressure = np.asarray(z["pressure"], dtype=np.float64)
        temp = _clean_temperature(np.asarray(z["temp"], dtype=np.float64), core_cfg)
        valve = np.asarray(z["valve"], dtype=np.float64) if "valve" in z.files else None
        starts = np.asarray(z["starts"], dtype=np.int64)
        y = np.asarray(z["y"], dtype=np.int64)

    temp_is_fresh = _detect_value_change_fresh(temp, eps)
    cycle_idx = np.arange(len(starts), dtype=np.int64)
    days = np.floor(starts.astype(np.float64) / 86400.0).astype(np.int64)
    dates = np.array(
        [(epoch_ts + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%d") for s in starts],
        dtype=object,
    )
    tel = MachineTelemetry(
        machine=mc,
        starts=starts,
        cycle_idx=cycle_idx,
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=temp_is_fresh,
        valve=valve,
        valve_source="npz_valve" if valve is not None else "unavailable",
        temp_source_type=str(hcfg.get("temp_source_type", "held_1hz_export")),
        epoch_sec=epoch_sec,
    )
    validate_telemetry_temporal_consistency(tel)
    return tel


def split_telemetry_and_labels_v3(
    tel: MachineTelemetry,
    state_key: str,
    core_cfg: Mapping[str, Any],
) -> tuple[MachineTelemetry, LabelStoreV3]:
    """Strip labels from MachineTelemetry (setting y=0) and isolate truth into LabelStoreV3."""
    validate_telemetry_temporal_consistency(tel)
    gap_sec = float(core_cfg["splits"]["event_gap_sec"])
    ev_ids, is_first, pos_seq = assign_leak_events(tel.starts, tel.y, gap_sec)
    label_store = LabelStoreV3(
        machine=tel.machine,
        state_key=str(state_key),
        cycle_idx=tel.cycle_idx.copy(),
        start_sec=tel.starts.copy(),
        day=tel.days.copy(),
        date=tel.dates.copy(),
        y=tel.y.copy(),
        event_id=ev_ids,
        is_first_tire=is_first,
        pos_seq=pos_seq,
    )
    blind_tel = MachineTelemetry(
        machine=str(state_key),
        starts=tel.starts.copy(),
        cycle_idx=tel.cycle_idx.copy(),
        y=np.zeros_like(tel.y, dtype=np.int64),
        days=tel.days.copy(),
        dates=tel.dates.copy(),
        pressure=tel.pressure.copy(),
        temp=tel.temp.copy(),
        temp_is_fresh=tel.temp_is_fresh.copy(),
        valve=tel.valve.copy() if tel.valve is not None else None,
        valve_source=tel.valve_source,
        temp_source_type=tel.temp_source_type,
        epoch_sec=tel.epoch_sec,
    )
    return blind_tel, label_store


def estimate_measurement_resolution(
    values: np.ndarray,
    *,
    min_floor: float = 0.05,
    eps: float = 1e-6,
) -> float:
    """Estimate positive measurement resolution step strictly from a fit-split array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    if fin.size < 2:
        return float(min_floor)
    uniq = np.unique(np.round(fin, 6))
    if uniq.size < 2:
        return float(min_floor)
    diffs = np.diff(uniq)
    pos = diffs[diffs > float(eps)]
    if pos.size == 0:
        return float(min_floor)
    step = float(np.quantile(pos, 0.05))
    return max(float(min_floor), step)


# ---------------------------------------------------------------------------
# Machine-Agnostic Reference, Causal Observation Stream & TransferInputV3
# ---------------------------------------------------------------------------


def _neutralize_telemetry(tel: MachineTelemetry) -> MachineTelemetry:
    """Return a shallow telemetry view with NEUTRAL_INTERNAL_KEY to prevent legacy machine-ID branching."""
    return MachineTelemetry(
        machine=NEUTRAL_INTERNAL_KEY,
        starts=tel.starts,
        cycle_idx=tel.cycle_idx,
        y=np.zeros_like(tel.y, dtype=np.int64),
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


def fit_transfer_reference_v3(
    tel: MachineTelemetry,
    fit_mask: np.ndarray,
    core_cfg: Mapping[str, Any],
    *,
    state_key: str,
) -> FitJointReference:
    """Fit FitJointReference strictly without machine-ID branching or label peeking."""
    neutral_tel = _neutralize_telemetry(tel)
    ref = fit_joint_reference(neutral_tel, np.asarray(fit_mask, dtype=bool), core_cfg)
    sr = ref.stage_ref
    ca = ref.channel_availability
    new_sr = FitStageReference(
        machine=str(state_key),
        fit_n=sr.fit_n,
        p_high_ref=sr.p_high_ref,
        p1_dur_q01=sr.p1_dur_q01,
        p1_dur_q99=sr.p1_dur_q99,
        p2a_temp_med=sr.p2a_temp_med.copy(),
        p2b_temp_med=sr.p2b_temp_med.copy(),
        p2b_resid_q95=sr.p2b_resid_q95,
        p3a_p_edges=sr.p3a_p_edges.copy(),
        p3a_temp_by_p_med=sr.p3a_temp_by_p_med.copy(),
        p3b_pressure_med=sr.p3b_pressure_med,
        p3b_valve_med=sr.p3b_valve_med,
        p4a_delta_time_med=sr.p4a_delta_time_med.copy(),
        p4a_delta_pprog_med=sr.p4a_delta_pprog_med.copy(),
        p4a_pprog_edges=sr.p4a_pprog_edges.copy(),
        p4a_press_resid_med=sr.p4a_press_resid_med,
        p4a_theta_t_onset=sr.p4a_theta_t_onset,
        valve_active_p3b=sr.valve_active_p3b,
        valve_active_p4a=sr.valve_active_p4a,
        valve_p4a_base_pct=sr.valve_p4a_base_pct,
        valve_p4a_beta_c_per_pct=sr.valve_p4a_beta_c_per_pct,
        p4a_conservative_cap_s=sr.p4a_conservative_cap_s,
    )
    new_ca = ChannelAvailability(
        machine=str(state_key),
        temp_source_type=ca.temp_source_type,
        valve_source=ca.valve_source,
        valve_active_p3b=ca.valve_active_p3b,
        valve_active_p4a=ca.valve_active_p4a,
        unload_boundary_reliable_in_fit=ca.unload_boundary_reliable_in_fit,
        fit_unload_detected_rate=ca.fit_unload_detected_rate,
        p4a_conservative_cap_s=ca.p4a_conservative_cap_s,
        p4a_temp_obs_rate_20=ca.p4a_temp_obs_rate_20,
        p4a_temp_fresh_rate_20=ca.p4a_temp_fresh_rate_20,
        p4a_temp_obs_rate_30=ca.p4a_temp_obs_rate_30,
        fit_n=ca.fit_n,
    )
    return FitJointReference(
        stage_ref=new_sr,
        p4a_pressure_time_med=ref.p4a_pressure_time_med.copy(),
        p4a_pressure_time_iqr=ref.p4a_pressure_time_iqr.copy(),
        p4a_valve_by_pprog_med=ref.p4a_valve_by_pprog_med.copy(),
        p4a_valve_by_pprog_iqr=ref.p4a_valve_by_pprog_iqr.copy(),
        p3b_hold_pressure_med=ref.p3b_hold_pressure_med,
        p3b_hold_valve_med=ref.p3b_hold_valve_med,
        channel_availability=new_ca,
    )


def build_source_prior_fit_reference(
    source_refs: Sequence[FitJointReference],
    state_key: str,
    *,
    temp_source_type: str = "unknown",
    valve_source: str = "unknown",
) -> FitJointReference:
    """Combine source FitJointReferences with equal weight for zero-history target extraction (Z / Z2).

    Contains zero information from target cycles; conservatively sets unload reliability
    and P4A valve activity to False until target local calibration confirms them.
    """
    if not source_refs:
        raise ValueError("build_source_prior_fit_reference requires at least one source FitJointReference")

    def _med_scalar(vals: Sequence[float], default: float = float("nan")) -> float:
        fin = [float(v) for v in vals if math.isfinite(float(v))]
        return float(np.median(fin)) if fin else default

    def _med_arr(arrs: Sequence[np.ndarray]) -> np.ndarray:
        stacked = np.vstack([np.asarray(a, dtype=np.float64) for a in arrs])
        out = np.full(stacked.shape[1], np.nan, dtype=np.float64)
        for j in range(stacked.shape[1]):
            col = stacked[:, j]
            fin = col[np.isfinite(col)]
            if fin.size > 0:
                out[j] = float(np.median(fin))
        return out

    srs = [r.stage_ref for r in source_refs]
    cap_s = min(int(s.p4a_conservative_cap_s) for s in srs)
    sr = FitStageReference(
        machine=str(state_key),
        fit_n=int(sum(s.fit_n for s in srs)),
        p_high_ref=_med_scalar([s.p_high_ref for s in srs], 16.0),
        p1_dur_q01=_med_scalar([s.p1_dur_q01 for s in srs], 0.0),
        p1_dur_q99=_med_scalar([s.p1_dur_q99 for s in srs], 150.0),
        p2a_temp_med=_med_arr([s.p2a_temp_med for s in srs]),
        p2b_temp_med=_med_arr([s.p2b_temp_med for s in srs]),
        p2b_resid_q95=_med_scalar([s.p2b_resid_q95 for s in srs], 2.0),
        p3a_p_edges=srs[0].p3a_p_edges.copy(),
        p3a_temp_by_p_med=_med_arr([s.p3a_temp_by_p_med for s in srs]),
        p3b_pressure_med=_med_scalar([s.p3b_pressure_med for s in srs], 11.0),
        p3b_valve_med=float("nan"),
        p4a_delta_time_med=_med_arr([s.p4a_delta_time_med for s in srs]),
        p4a_delta_pprog_med=_med_arr([s.p4a_delta_pprog_med for s in srs]),
        p4a_pprog_edges=srs[0].p4a_pprog_edges.copy(),
        p4a_press_resid_med=_med_scalar([s.p4a_press_resid_med for s in srs], float("nan")),
        p4a_theta_t_onset=_med_scalar([s.p4a_theta_t_onset for s in srs], 2.5),
        valve_active_p3b=False,
        valve_active_p4a=False,
        valve_p4a_base_pct=0.0,
        valve_p4a_beta_c_per_pct=0.0,
        p4a_conservative_cap_s=cap_s,
    )
    ca = ChannelAvailability(
        machine=str(state_key),
        temp_source_type=str(temp_source_type),
        valve_source=str(valve_source),
        valve_active_p3b=False,
        valve_active_p4a=False,
        unload_boundary_reliable_in_fit=False,
        fit_unload_detected_rate=0.0,
        p4a_conservative_cap_s=cap_s,
        p4a_temp_obs_rate_20=_med_scalar([r.channel_availability.p4a_temp_obs_rate_20 for r in source_refs], 0.0),
        p4a_temp_fresh_rate_20=_med_scalar([r.channel_availability.p4a_temp_fresh_rate_20 for r in source_refs], 0.0),
        p4a_temp_obs_rate_30=_med_scalar([r.channel_availability.p4a_temp_obs_rate_30 for r in source_refs], 0.0),
        fit_n=0,
    )
    return FitJointReference(
        stage_ref=sr,
        p4a_pressure_time_med=_med_arr([r.p4a_pressure_time_med for r in source_refs]),
        p4a_pressure_time_iqr=_med_arr([r.p4a_pressure_time_iqr for r in source_refs]),
        p4a_valve_by_pprog_med=np.full_like(source_refs[0].p4a_valve_by_pprog_med, np.nan),
        p4a_valve_by_pprog_iqr=np.full_like(source_refs[0].p4a_valve_by_pprog_iqr, 0.5),
        p3b_hold_pressure_med=sr.p3b_pressure_med,
        p3b_hold_valve_med=float("nan"),
        channel_availability=ca,
    )


def build_causal_observation_frame_v3(
    telemetry: MachineTelemetry,
    bundle: JointInputBundle,
    core_cfg: Mapping[str, Any],
    *,
    state_key: str,
    rel_t0_cutoff: int | None = None,
    cutoff_abs_time_s: float | None = None,
    arrival_delay_s: float = 0.0,
    late_arrival_offsets_by_cycle: Mapping[int, Mapping[int, float]] | None = None,
    rel_start_arrival_delays_by_cycle: Mapping[int, Mapping[int, float]] | None = None,
    pressure_setpoint: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build strictly causal, machine-ID-free CAUSAL_OBS_COLUMNS_V3 DataFrame."""
    if bundle.n_cycles == 0:
        return pd.DataFrame(
            {
                c: pd.Series(dtype=object if c in ("state_key", "machine", "stage") else np.float64)
                for c in CAUSAL_OBS_COLUMNS_V3
            }
        )

    neutral_tel = _neutralize_telemetry(telemetry)
    v2_obs = build_causal_observation_frame(
        neutral_tel,
        bundle,
        core_cfg,
        rel_t0_cutoff=rel_t0_cutoff,
        cutoff_abs_time_s=cutoff_abs_time_s,
        arrival_delay_s=arrival_delay_s,
        late_arrival_offsets_by_cycle=late_arrival_offsets_by_cycle,
    )
    if v2_obs.empty:
        return pd.DataFrame(
            {
                c: pd.Series(dtype=object if c in ("state_key", "machine", "stage") else np.float64)
                for c in CAUSAL_OBS_COLUMNS_V3
            }
        )

    cid_to_start = dict(
        zip(
            bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
            bundle.cycles["start_sec"].to_numpy(dtype=np.int64).tolist(),
            strict=True,
        )
    )
    obs_cids = v2_obs["cycle_idx"].to_numpy(dtype=np.int64)
    start_arr = np.array([cid_to_start[int(c)] for c in obs_cids], dtype=np.int64)
    arr_t = v2_obs["arrival_time_s"].to_numpy(dtype=np.float64).copy()
    rel_start = v2_obs["rel_start_s"].to_numpy(dtype=np.float64)

    # Apply optional hold-stage / rel_start_s positive arrival delays (enables out-of-order testing).
    if rel_start_arrival_delays_by_cycle:
        for cid_k, off_map in rel_start_arrival_delays_by_cycle.items():
            c_mask = obs_cids == int(cid_k)
            if not np.any(c_mask):
                continue
            c_rows = np.flatnonzero(c_mask)
            rs_int = np.round(rel_start[c_rows]).astype(np.int64)
            for rs_off, extra_delay in off_map.items():
                if float(extra_delay) < 0.0:
                    raise ValueError(f"Arrival delay must be non-negative, got {extra_delay}")
                hit = c_rows[rs_int == int(rs_off)]
                if hit.size > 0:
                    arr_t[hit] += float(extra_delay)

    obs_t = v2_obs["obs_time_s"].to_numpy(dtype=np.float64)
    if pressure_setpoint is not None:
        sp_idx = np.round(obs_t).astype(np.int64)
        in_bounds = (sp_idx >= 0) & (sp_idx < len(pressure_setpoint))
        sp_vals = np.full(len(v2_obs), np.nan, dtype=np.float64)
        sp_vals[in_bounds] = np.asarray(pressure_setpoint, dtype=np.float64)[sp_idx[in_bounds]]
        sp_valid = np.isfinite(sp_vals)
    else:
        sp_vals = np.full(len(v2_obs), np.nan, dtype=np.float64)
        sp_valid = np.zeros(len(v2_obs), dtype=bool)

    out = pd.DataFrame(
        {
            "state_key": np.full(len(v2_obs), str(state_key), dtype=object),
            "machine": np.full(len(v2_obs), str(state_key), dtype=object),
            "cycle_idx": obs_cids,
            "start_sec": start_arr,
            "obs_time_s": obs_t,
            "arrival_time_s": arr_t,
            "rel_start_s": rel_start,
            "rel_t0_s": v2_obs["rel_t0_s"].to_numpy(dtype=np.float64),
            "stage": v2_obs["stage"].to_numpy(dtype=object),
            "stage_elapsed_s": v2_obs["stage_elapsed_s"].to_numpy(dtype=np.float64),
            "stage_progress": v2_obs["stage_progress"].to_numpy(dtype=np.float64),
            "temp_c": v2_obs["temp_c"].to_numpy(dtype=np.float64),
            "temp_valid": v2_obs["temp_valid"].to_numpy(dtype=bool),
            "temp_fresh": v2_obs["temp_fresh"].to_numpy(dtype=bool),
            "pressure_bar": v2_obs["pressure_bar"].to_numpy(dtype=np.float64),
            "pressure_valid": v2_obs["pressure_valid"].to_numpy(dtype=bool),
            "pressure_fresh": v2_obs["pressure_fresh"].to_numpy(dtype=bool),
            "pressure_setpoint_bar": sp_vals,
            "pressure_setpoint_valid": sp_valid,
            "valve_pct": v2_obs["valve_pct"].to_numpy(dtype=np.float64),
            "valve_valid": v2_obs["valve_valid"].to_numpy(dtype=bool),
            "valve_fresh": v2_obs["valve_fresh"].to_numpy(dtype=bool),
            "before_unload": v2_obs["before_unload"].to_numpy(dtype=bool),
            "late_gate_ok": v2_obs["late_gate_ok"].to_numpy(dtype=bool),
            "arrival_is_simulated": v2_obs["arrival_is_simulated"].to_numpy(dtype=bool),
        },
        columns=list(CAUSAL_OBS_COLUMNS_V3),
    )
    return out


def build_transfer_input_v3(
    telemetry: MachineTelemetry,
    fit_ref: FitJointReference,
    core_cfg: Mapping[str, Any],
    *,
    state_key: str,
    cycle_mask: np.ndarray | None = None,
    split_role: str = "full",
    fold_id: int = 0,
    rel_t0_cutoff: int | None = None,
    cutoff_abs_time_s: float | None = None,
    arrival_delay_s: float = 0.0,
    arrival_time_mode: str = "simulated_zero_delay_device_time",
    arrival_time_is_simulated: bool = True,
    include_observations: bool = True,
    late_arrival_offsets_by_cycle: Mapping[int, Mapping[int, float]] | None = None,
    rel_start_arrival_delays_by_cycle: Mapping[int, Mapping[int, float]] | None = None,
    pressure_setpoint: np.ndarray | None = None,
    valve_semantic_status: str | None = None,
    capsule_ids: Sequence[str] | None = None,
    capsule_id_verified: Sequence[bool] | bool = False,
    bladder_change_flags: Sequence[bool] | None = None,
    recipe_ids: Sequence[str] | None = None,
    recipe_verified: Sequence[bool] | bool = False,
) -> TransferInputV3:
    """Build strictly label-free, anonymized TransferInputV3 without machine-ID branching."""
    if cutoff_abs_time_s is not None and rel_t0_cutoff is not None:
        raise ValueError("Specify at most one of rel_t0_cutoff and cutoff_abs_time_s")
    if float(arrival_delay_s) < 0.0:
        raise ValueError(f"arrival_delay_s must be non-negative, got {arrival_delay_s}")

    neutral_tel = _neutralize_telemetry(telemetry)
    bundle = extract_joint_bundle(
        neutral_tel,
        fit_ref,
        core_cfg,
        cycle_mask=cycle_mask,
        split_role=split_role,
        fold_id=fold_id,
        rel_t0_cutoff=rel_t0_cutoff,
    )

    n = bundle.n_cycles
    cyc = bundle.cycles.copy()
    cyc["machine"] = str(state_key)
    cyc["state_key"] = str(state_key)

    n_total = len(telemetry.starts)
    if cycle_mask is None:
        sel_idx = np.arange(n_total, dtype=np.int64)
    else:
        arr = np.asarray(cycle_mask)
        sel_idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)

    def _align_cycle_meta(vals: Sequence[Any] | None, default: Any, dtype: Any) -> np.ndarray:
        if vals is None:
            return np.full(n, default, dtype=dtype)
        arr_v = np.asarray(vals, dtype=dtype)
        if arr_v.size == n:
            return arr_v.copy()
        if arr_v.size == n_total:
            return arr_v[sel_idx].copy()
        raise ValueError(f"Cycle metadata length {arr_v.size} matches neither selected ({n}) nor total ({n_total})")

    cap_id_arr = _align_cycle_meta(capsule_ids, "UNKNOWN", object)
    cap_ver_arr = (
        np.full(n, bool(capsule_id_verified), dtype=bool)
        if isinstance(capsule_id_verified, bool)
        else _align_cycle_meta(capsule_id_verified, False, bool)
    )
    blad_chg_arr = _align_cycle_meta(bladder_change_flags, False, bool)
    rec_id_arr = _align_cycle_meta(recipe_ids, "UNKNOWN", object)
    rec_ver_arr = (
        np.full(n, bool(recipe_verified), dtype=bool)
        if isinstance(recipe_verified, bool)
        else _align_cycle_meta(recipe_verified, False, bool)
    )
    long_stop_arr = (cyc["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0) if n > 0 else np.empty(0, dtype=bool)

    cyc["capsule_id"] = cap_id_arr
    cyc["capsule_id_verified"] = cap_ver_arr
    cyc["bladder_change_flag"] = blad_chg_arr
    cyc["recipe_id"] = rec_id_arr
    cyc["recipe_verified"] = rec_ver_arr
    cyc["long_stop_flag"] = long_stop_arr

    bundle = JointInputBundle(
        machine=str(state_key),
        split_role=split_role,
        fold_id=int(fold_id),
        cycles=cyc,
        curves=bundle.curves,
        fit_ref=fit_ref,
        rel_t0_cutoff=rel_t0_cutoff,
    )

    obs_df: pd.DataFrame | None = None
    if include_observations:
        obs_df = build_causal_observation_frame_v3(
            neutral_tel,
            bundle,
            core_cfg,
            state_key=str(state_key),
            rel_t0_cutoff=rel_t0_cutoff,
            cutoff_abs_time_s=cutoff_abs_time_s,
            arrival_delay_s=arrival_delay_s,
            late_arrival_offsets_by_cycle=late_arrival_offsets_by_cycle,
            rel_start_arrival_delays_by_cycle=rel_start_arrival_delays_by_cycle,
            pressure_setpoint=pressure_setpoint,
        )

    valve_present = telemetry.valve is not None and bool(np.any(np.isfinite(telemetry.valve)))
    v_sem = valve_semantic_status or ("unknown_valve_signal" if valve_present else "unavailable")
    meta = ChannelMetadataV3(
        state_key=str(state_key),
        temp_source_type=str(telemetry.temp_source_type),
        pressure_source_type="actual_signal",
        pressure_setpoint_available=bool(pressure_setpoint is not None),
        valve_present=valve_present,
        valve_semantic_status=v_sem,
        valve_unit="pct" if valve_present else "unavailable",
        capsule_identity_available=bool(np.any(cap_ver_arr)),
        recipe_metadata_available=bool(np.any(rec_ver_arr)),
        arrival_time_mode=str(arrival_time_mode),
        arrival_time_is_simulated=bool(arrival_time_is_simulated),
        has_site_deadline_clock=False,
    )

    inp = TransferInputV3(
        state_key=str(state_key),
        split_role=split_role,
        fold_id=int(fold_id),
        bundle=bundle,
        metadata=meta,
        observations=obs_df,
        rel_t0_cutoff=rel_t0_cutoff,
        cutoff_abs_time_s=cutoff_abs_time_s,
    )
    if cutoff_abs_time_s is not None and include_observations:
        inp = inp.truncate_at_arrival_time(float(cutoff_abs_time_s))
    elif rel_t0_cutoff is not None and include_observations:
        inp = inp.truncate_p4a(int(rel_t0_cutoff))
    return inp


def anonymize_transfer_input(inp: TransferInputV3, new_state_key: str) -> TransferInputV3:
    """Clone TransferInputV3 under a brand-new anonymous state_key for stranger-ID invariance tests."""
    sk = str(new_state_key).strip()
    if not sk:
        raise ValueError("new_state_key must be non-empty")
    cyc = inp.cycles.copy()
    cyc["machine"] = sk
    cyc["state_key"] = sk
    sub_curves = inp.curves.subset(np.arange(inp.n_cycles, dtype=np.int64))
    new_bundle = JointInputBundle(
        machine=sk,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        cycles=cyc,
        curves=sub_curves,
        fit_ref=inp.fit_ref,
        rel_t0_cutoff=inp.rel_t0_cutoff,
    )
    new_obs: pd.DataFrame | None = None
    if inp.observations is not None:
        new_obs = inp.observations.copy()
        new_obs["state_key"] = sk
        new_obs["machine"] = sk
    return TransferInputV3(
        state_key=sk,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        bundle=new_bundle,
        metadata=inp.metadata.with_state_key(sk),
        observations=new_obs,
        rel_t0_cutoff=inp.rel_t0_cutoff,
        cutoff_abs_time_s=inp.cutoff_abs_time_s,
    )


def build_f1_scenario_splits(
    fold: F1FoldSpec,
    blind_tel_by_machine: Mapping[str, MachineTelemetry],
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    *,
    scenario: str = "H",
    z2_start_day: int | None = None,
    state_key_map: Mapping[str, str] | None = None,
    include_observations: bool = True,
) -> F1ScenarioSplitV3:
    """Build strictly isolated F1 splits for scenarios H, Z, or Z2 without target leakage.

    - Source inputs strictly use day < cal_end_day (Nov 1-3 fit, Nov 4-6 cal).
    - Scenario H uses target's unlabeled days 0-2 (fit) and 3-5 (cal), eval day >= 6.
    - Scenario Z clears target history (days 0-5 never read) and builds target eval from day >= 6
      using ONLY the source-prior FitJointReference.
    - Scenario Z2 clears target history before z2_start_day (13, 20, or 27) using ONLY the same
      frozen source-prior FitJointReference (source day < 6).
    """
    sc = str(scenario).strip().upper()
    if sc not in ("H", "Z", "Z2"):
        raise ValueError(f"Unsupported F1 scenario: {scenario!r}")
    f1_cfg = transfer_cfg["f1_splits"]
    fit_end = int(f1_cfg["fit_end_day"])
    cal_end = int(f1_cfg["cal_end_day"])
    eval_start = int(f1_cfg["eval_start_day"])
    if sc == "Z2":
        if z2_start_day is None:
            raise ValueError("z2_start_day must be specified for scenario Z2")
        onboard_day = int(z2_start_day)
    else:
        onboard_day = eval_start

    def _skey(mc: str, prefix: str) -> str:
        if state_key_map and mc in state_key_map:
            return str(state_key_map[mc])
        return f"F{fold.fold_id}_{prefix}_{mc}"

    src_fit_inputs: dict[str, TransferInputV3] = {}
    src_cal_inputs: dict[str, TransferInputV3] = {}
    src_fit_refs: list[FitJointReference] = []

    for idx_s, src_mc in enumerate(fold.source_machines, start=1):
        tel_s = blind_tel_by_machine[src_mc]
        sk_s = _skey(src_mc, f"SRC{idx_s}")
        fit_m = tel_s.days < fit_end
        cal_m = (tel_s.days >= fit_end) & (tel_s.days < cal_end)
        fref_s = fit_transfer_reference_v3(tel_s, fit_m, core_cfg, state_key=sk_s)
        src_fit_refs.append(fref_s)
        src_fit_inputs[sk_s] = build_transfer_input_v3(
            tel_s,
            fref_s,
            core_cfg,
            state_key=sk_s,
            cycle_mask=fit_m,
            split_role="source_fit",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )
        src_cal_inputs[sk_s] = build_transfer_input_v3(
            tel_s,
            fref_s,
            core_cfg,
            state_key=sk_s,
            cycle_mask=cal_m,
            split_role="source_cal",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )

    tgt_tel = blind_tel_by_machine[fold.target_machine]
    sk_t = _skey(fold.target_machine, "TGT")
    ev_m = tgt_tel.days >= onboard_day

    if sc == "H":
        t_fit_m = tgt_tel.days < fit_end
        t_cal_m = (tgt_tel.days >= fit_end) & (tgt_tel.days < cal_end)
        t_fref = fit_transfer_reference_v3(tgt_tel, t_fit_m, core_cfg, state_key=sk_t)
        t_fit_in = build_transfer_input_v3(
            tgt_tel,
            t_fref,
            core_cfg,
            state_key=sk_t,
            cycle_mask=t_fit_m,
            split_role="target_fit_h",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )
        t_cal_in = build_transfer_input_v3(
            tgt_tel,
            t_fref,
            core_cfg,
            state_key=sk_t,
            cycle_mask=t_cal_m,
            split_role="target_cal_h",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )
        t_eval_in = build_transfer_input_v3(
            tgt_tel,
            t_fref,
            core_cfg,
            state_key=sk_t,
            cycle_mask=ev_m,
            split_role="target_eval_h",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )
    else:
        # Strict zero target history: never fit any reference on target's prior or future days.
        prior_fref = build_source_prior_fit_reference(
            src_fit_refs,
            sk_t,
            temp_source_type=tgt_tel.temp_source_type,
            valve_source=tgt_tel.valve_source,
        )
        t_fit_in = None
        t_cal_in = None
        t_eval_in = build_transfer_input_v3(
            tgt_tel,
            prior_fref,
            core_cfg,
            state_key=sk_t,
            cycle_mask=ev_m,
            split_role=f"target_eval_{sc.lower()}_d{onboard_day}",
            fold_id=fold.fold_id,
            include_observations=include_observations,
        )

    return F1ScenarioSplitV3(
        fold=fold,
        scenario=sc,
        onboarding_start_day=onboard_day,
        source_fit_inputs=src_fit_inputs,
        source_cal_inputs=src_cal_inputs,
        target_fit_input=t_fit_in,
        target_cal_input=t_cal_in,
        target_eval_input=t_eval_in,
    )


# ---------------------------------------------------------------------------
# Per-Timestamp v3 Score Builders, Strict Validator, and Reference Models
# ---------------------------------------------------------------------------


def build_per_time_score_frame_v3(
    eval_input: TransferInputV3,
    config_id: str,
    branch: str,
    score_matrix: np.ndarray,
    scorable_mask: np.ndarray,
    *,
    offsets_s: np.ndarray | None = None,
    stage: str | np.ndarray = "P4A",
    ref_version: str = INTERFACE_VERSION_V3,
    unscorable_reasons: Sequence[str] | str = "missing_branch_input",
    timing_label: str = "causal_online_p4a",
    fallback_used: np.ndarray | bool = False,
    support_n: np.ndarray | float = float("nan"),
    is_applicable: bool = True,
    ref_mode: str = "raw_uncalibrated",
    threshold: float = float("nan"),
    arrival_delay_s: float = 0.0,
    arrival_times_matrix: np.ndarray | None = None,
    evidence_times_matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build canonical PER_TIME_SCORE_COLUMNS_V3 DataFrame from an (N, T) P4A score tensor."""
    v2_df = build_per_time_score_frame_v2(
        eval_input.bundle,
        config_id,
        branch,
        score_matrix,
        scorable_mask,
        offsets_s=offsets_s,
        stage=stage,
        state_version=ref_version,
        unscorable_reasons=unscorable_reasons,
        timing_label=timing_label,
        fallback_used=fallback_used,
        support_n=support_n,
        is_applicable=is_applicable,
        arrival_delay_s=arrival_delay_s,
        arrival_times_matrix=arrival_times_matrix,
    )
    arr_t = v2_df["arrival_time_s"].to_numpy(dtype=np.float64)
    if evidence_times_matrix is not None and not v2_df.empty:
        # Map scorable rows to explicit evidence timestamps; fallback to arrival_time_s for unscorable rows.
        ev_t = arr_t.copy()
        eff_sc = (
            np.asarray(scorable_mask, dtype=bool)
            & np.isfinite(score_matrix)
            & eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)[:, None]
            & np.isfinite(eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64))[:, None]
        )
        r_ix, c_ix = np.nonzero(eff_sc)
        if r_ix.size > 0:
            ev_t[: r_ix.size] = evidence_times_matrix[r_ix, c_ix]
    else:
        ev_t = arr_t.copy()

    n_rows = len(v2_df)
    rv = str(ref_version).strip() or INTERFACE_VERSION_V3
    return pd.DataFrame(
        {
            "state_key": np.full(n_rows, eval_input.state_key, dtype=object),
            "cycle_idx": v2_df["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": v2_df["config_id"].to_numpy(dtype=object),
            "branch": v2_df["branch"].to_numpy(dtype=object),
            "obs_time_s": v2_df["obs_time_s"].to_numpy(dtype=np.float64),
            "arrival_time_s": arr_t,
            "evidence_time_s": ev_t,
            "rel_t0_s": v2_df["rel_t0_s"].to_numpy(dtype=np.float64),
            "stage": v2_df["stage"].to_numpy(dtype=object),
            "raw_score": v2_df["raw_score"].to_numpy(dtype=np.float64),
            "threshold": np.full(n_rows, float(threshold), dtype=np.float64),
            "scorable": v2_df["scorable"].to_numpy(dtype=bool),
            "reason": v2_df["reason"].to_numpy(dtype=object),
            "ref_version": np.full(n_rows, rv, dtype=object),
            "machine": np.full(n_rows, eval_input.state_key, dtype=object),
            "abs_time_s": ev_t.copy(),
            "timing_label": v2_df["timing_label"].to_numpy(dtype=object),
            "fallback_used": v2_df["fallback_used"].to_numpy(dtype=bool),
            "is_applicable": v2_df["is_applicable"].to_numpy(dtype=bool),
            "ref_mode": np.full(n_rows, str(ref_mode), dtype=object),
            "support_n": v2_df["support_n"].to_numpy(dtype=np.float64),
            "action_id": np.full(n_rows, -1, dtype=np.int64),
            "action_time_s": np.full(n_rows, np.nan, dtype=np.float64),
            "quarantine_recommended": v2_df["quarantine_recommended"].to_numpy(dtype=bool),
        },
        columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3),
    )


def build_not_applicable_score_frame_v3(
    eval_input: TransferInputV3,
    config: RouteConfigSpec,
    reason: str,
    *,
    branch: str = "not_applicable",
    ref_version: str = INTERFACE_VERSION_V3,
    arrival_delay_s: float = 0.0,
) -> pd.DataFrame:
    """Build explicit unscorable PER_TIME_SCORE_COLUMNS_V3 frame when a branch is not applicable."""
    n = eval_input.n_cycles
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    arr = starts + float(arrival_delay_s)
    clean_reason = str(reason).strip() or "not_applicable"
    rv = str(ref_version).strip() or INTERFACE_VERSION_V3
    return pd.DataFrame(
        {
            "state_key": np.full(n, eval_input.state_key, dtype=object),
            "cycle_idx": eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": np.full(n, config.config_id, dtype=object),
            "branch": np.full(n, str(branch), dtype=object),
            "obs_time_s": starts,
            "arrival_time_s": arr,
            "evidence_time_s": arr.copy(),
            "rel_t0_s": np.full(n, np.nan, dtype=np.float64),
            "stage": np.full(n, "NOT_APPLICABLE", dtype=object),
            "raw_score": np.full(n, np.nan, dtype=np.float64),
            "threshold": np.full(n, np.nan, dtype=np.float64),
            "scorable": np.zeros(n, dtype=bool),
            "reason": np.full(n, clean_reason, dtype=object),
            "ref_version": np.full(n, rv, dtype=object),
            "machine": np.full(n, eval_input.state_key, dtype=object),
            "abs_time_s": arr.copy(),
            "timing_label": np.full(n, "not_applicable", dtype=object),
            "fallback_used": np.zeros(n, dtype=bool),
            "is_applicable": np.zeros(n, dtype=bool),
            "ref_mode": np.full(n, "not_applicable", dtype=object),
            "support_n": np.full(n, np.nan, dtype=np.float64),
            "action_id": np.full(n, -1, dtype=np.int64),
            "action_time_s": np.full(n, np.nan, dtype=np.float64),
            "quarantine_recommended": np.zeros(n, dtype=bool),
        },
        columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3),
    )


def validate_per_time_scores_v3(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    config: RouteConfigSpec,
    *,
    require_all_cycles: bool = True,
) -> None:
    """Strictly validate PER_TIME_SCORE_COLUMNS_V3 schema, causality, NaN discipline, and cycle identity."""
    missing = [c for c in PER_TIME_SCORE_COLUMNS_V3 if c not in scores_df.columns]
    if missing:
        raise ValueError(f"Missing required v3 score columns: {missing}")

    if scores_df.empty:
        if eval_input.n_cycles > 0 and require_all_cycles:
            raise ValueError("Empty v3 score frame for non-empty TransferInputV3")
        return

    bad_sk = {str(x) for x in pd.unique(scores_df["state_key"])} - {eval_input.state_key}
    if bad_sk:
        raise ValueError(f"Unexpected state_key values in v3 score frame: {sorted(bad_sk)}")

    bad_cfg = {str(x) for x in pd.unique(scores_df["config_id"])} - {config.config_id}
    if bad_cfg:
        raise ValueError(f"Unexpected config_id values in v3 score frame: {sorted(bad_cfg)}")

    exp_c = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    got_u = np.unique(scores_df["cycle_idx"].to_numpy(dtype=np.int64))
    exp_u = np.sort(exp_c) if exp_c.size > 1 and not np.all(exp_c[1:] > exp_c[:-1]) else exp_c
    if got_u.size != exp_u.size or not np.array_equal(got_u, exp_u):
        expected_set = set(exp_u.tolist())
        got_set = set(got_u.tolist())
        extra = got_set - expected_set
        if extra:
            raise ValueError(f"v3 score frame contains unknown cycle_idx values: {sorted(extra)[:5]}")
        if require_all_cycles:
            dropped = expected_set - got_set
            if dropped:
                raise ValueError(
                    f"v3 score frame omitted {len(dropped)} cycle(s) (sample: {sorted(dropped)[:5]})"
                )

    sc = scores_df["scorable"].to_numpy(dtype=bool)
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    obs_t = scores_df["obs_time_s"].to_numpy(dtype=np.float64)
    arr_t = scores_df["arrival_time_s"].to_numpy(dtype=np.float64)
    ev_t = scores_df["evidence_time_s"].to_numpy(dtype=np.float64)

    if np.any(~np.isfinite(obs_t)):
        raise ValueError("All rows in v3 score frame must have finite obs_time_s")
    if np.any(~np.isfinite(arr_t)):
        raise ValueError("All rows in v3 score frame must have finite arrival_time_s")
    if np.any(~np.isfinite(ev_t)):
        raise ValueError("All rows in v3 score frame must have finite evidence_time_s")
    if np.any(arr_t + 1e-9 < obs_t):
        raise ValueError("Causality violation: arrival_time_s < obs_time_s")
    if np.any(ev_t + 1e-9 < arr_t):
        raise ValueError("Causality violation: evidence_time_s < arrival_time_s")

    if "action_time_s" in scores_df.columns:
        act_t = scores_df["action_time_s"].to_numpy(dtype=np.float64)
        act_fin = np.isfinite(act_t)
        if np.any(act_fin & (ev_t + 1e-9 < act_t)):
            raise ValueError("Causality violation: evidence_time_s < action_time_s (response backdated)")

    for col_name in ("stage", "ref_version", "branch"):
        col_s = scores_df[col_name]
        if col_s.isna().any() or bool((col_s.astype(str).str.strip() == "").any()):
            raise ValueError(f"All rows in v3 score frame must have non-empty {col_name}")

    if np.any(sc & (~np.isfinite(raw))):
        raise ValueError("Rows with scorable=True must have finite raw_score")
    if np.any((~sc) & np.isfinite(raw)):
        raise ValueError("Rows with scorable=False must have NaN raw_score (never 0.0)")

    unsc_mask = ~sc
    if np.any(unsc_mask):
        r_sub = scores_df["reason"].iloc[np.flatnonzero(unsc_mask)]
        if r_sub.isna().any() or bool((r_sub.astype(str).str.strip() == "").any()):
            raise ValueError("Rows with scorable=False must provide a non-empty reason string")


def _upgrade_v2_scores_to_v3(
    v2_df: pd.DataFrame,
    eval_input: TransferInputV3,
    *,
    ref_mode: str = "raw_uncalibrated",
) -> pd.DataFrame:
    """Convert PER_TIME_SCORE_COLUMNS_V2 DataFrame to canonical PER_TIME_SCORE_COLUMNS_V3."""
    n_rows = len(v2_df)
    if n_rows == 0:
        return pd.DataFrame(columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3))
    arr_t = v2_df["arrival_time_s"].to_numpy(dtype=np.float64)
    ev_t = (
        v2_df["evidence_time_s"].to_numpy(dtype=np.float64)
        if "evidence_time_s" in v2_df.columns
        else arr_t.copy()
    )
    rv = (
        v2_df["ref_version"].to_numpy(dtype=object)
        if "ref_version" in v2_df.columns
        else v2_df["state_version"].to_numpy(dtype=object)
    )
    return pd.DataFrame(
        {
            "state_key": np.full(n_rows, eval_input.state_key, dtype=object),
            "cycle_idx": v2_df["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": v2_df["config_id"].to_numpy(dtype=object),
            "branch": v2_df["branch"].to_numpy(dtype=object),
            "obs_time_s": v2_df["obs_time_s"].to_numpy(dtype=np.float64),
            "arrival_time_s": arr_t,
            "evidence_time_s": ev_t,
            "rel_t0_s": v2_df["rel_t0_s"].to_numpy(dtype=np.float64),
            "stage": v2_df["stage"].to_numpy(dtype=object),
            "raw_score": v2_df["raw_score"].to_numpy(dtype=np.float64),
            "threshold": np.full(n_rows, np.nan, dtype=np.float64),
            "scorable": v2_df["scorable"].to_numpy(dtype=bool),
            "reason": v2_df["reason"].to_numpy(dtype=object),
            "ref_version": rv,
            "machine": np.full(n_rows, eval_input.state_key, dtype=object),
            "abs_time_s": ev_t.copy(),
            "timing_label": (
                v2_df["timing_label"].to_numpy(dtype=object)
                if "timing_label" in v2_df.columns
                else np.full(n_rows, "causal_online_p4a", dtype=object)
            ),
            "fallback_used": (
                v2_df["fallback_used"].to_numpy(dtype=bool)
                if "fallback_used" in v2_df.columns
                else np.zeros(n_rows, dtype=bool)
            ),
            "is_applicable": (
                v2_df["is_applicable"].to_numpy(dtype=bool)
                if "is_applicable" in v2_df.columns
                else np.ones(n_rows, dtype=bool)
            ),
            "ref_mode": np.full(n_rows, str(ref_mode), dtype=object),
            "support_n": (
                v2_df["support_n"].to_numpy(dtype=np.float64)
                if "support_n" in v2_df.columns
                else np.full(n_rows, np.nan, dtype=np.float64)
            ),
            "action_id": np.full(n_rows, -1, dtype=np.int64),
            "action_time_s": np.full(n_rows, np.nan, dtype=np.float64),
            "quarantine_recommended": (
                v2_df["quarantine_recommended"].to_numpy(dtype=bool)
                if "quarantine_recommended" in v2_df.columns
                else np.zeros(n_rows, dtype=bool)
            ),
        },
        columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3),
    )


class RealTimeRouteAModelV3:
    """Machine-ID-free real-time Route A baseline implementing CausalScorerV3."""

    route: str = "A"

    def __init__(self, include_fresh_control: bool = True, include_r30_control: bool = True) -> None:
        self._rt_v2 = RealTimeRouteAModel(
            include_fresh_control=include_fresh_control,
            include_r30_control=include_r30_control,
        )

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._rt_v2.list_configs()

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        return self._rt_v2.fit(train_input.to_replay_input_v2(include_observations=False), config, seed=seed)

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        v2_df = self._rt_v2.score(eval_input.to_replay_input_v2(p4a_delayed_only=True), fit_result)
        out = _upgrade_v2_scores_to_v3(v2_df, eval_input, ref_mode="raw_uncalibrated")
        out["ref_version"] = (
            f"{INTERFACE_VERSION_V3}|{fit_result.config.config_id}"
            f"|obs={fit_result.state.get('obs_mode', 'all_valid_obs') if isinstance(fit_result.state, Mapping) else 'na'}"
        )
        return out


class V2ScorerAdapterV3:
    """Wrap any v1 JointRouteModel or v2 CausalScorerModel into CausalScorerV3 cleanly."""

    def __init__(
        self,
        wrapped_model: JointRouteModel | CausalScorerModel,
        state_prefix: str = "v2_adapt",
        *,
        expects_replay_v2: bool = False,
    ) -> None:
        self._wrapped = wrapped_model
        self.route: str = str(wrapped_model.route)
        self._prefix = str(state_prefix)
        self._expects_replay_v2 = bool(expects_replay_v2)

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._wrapped.list_configs()

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        if self._expects_replay_v2:
            return self._wrapped.fit(train_input.to_replay_input_v2(), config, seed=seed)
        return self._wrapped.fit(train_input.bundle, config, seed=seed)

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        if self._expects_replay_v2:
            v2_in = eval_input.to_replay_input_v2()
            raw_df = self._wrapped.score(v2_in, fit_result)
            if all(c in raw_df.columns for c in PER_TIME_SCORE_COLUMNS_V2):
                validate_per_time_scores_v2(raw_df, v2_in, fit_result.config)
                v2_df = raw_df
            else:
                sv = f"{INTERFACE_VERSION_V3}|{self._prefix}|{fit_result.config.config_id}"
                v2_df = adapt_v1_scores_to_v2(raw_df, eval_input.to_replay_input_v2(p4a_only=True), state_version=sv)
        else:
            v1_df = self._wrapped.score(eval_input.bundle, fit_result)
            sv = f"{INTERFACE_VERSION_V3}|{self._prefix}|{fit_result.config.config_id}"
            v2_df = adapt_v1_scores_to_v2(v1_df, eval_input.to_replay_input_v2(p4a_only=True), state_version=sv)
        return _upgrade_v2_scores_to_v3(v2_df, eval_input, ref_mode="raw_uncalibrated")


class BaselineG1FixedPolicyV3:
    """Reference G1-T0 implementation of AutoReferencePolicyV3 for Step 1 contract verification."""

    def list_specs(self) -> list[AutoRefSpecV3]:
        return [
            AutoRefSpecV3(
                policy_id="G1_local_T0",
                family="G1_T0",
                alpha=0.005,
                min_cal_rank_n=199,
                rolling_window_w=0,
                local_fit_complete_days=3,
                description="Reference automatic local G1-T0 policy (for contract verification before Group B).",
            )
        ]

    def fit_source_prior(
        self,
        source_summaries: Sequence[SourceReferenceSummaryV3],
        spec: AutoRefSpecV3,
    ) -> SourcePriorV3:
        per_thr: dict[str, float] = {}
        per_med: dict[str, float] = {}
        per_scl: dict[str, float] = {}
        per_h: dict[str, float] = {}
        floors: list[float] = []
        for s in source_summaries:
            f_fin = np.asarray(s.fit_scores, dtype=np.float64)
            f_fin = f_fin[np.isfinite(f_fin)]
            c_fin = np.asarray(s.cal_scores, dtype=np.float64)
            c_fin = c_fin[np.isfinite(c_fin)]
            floor_s = max(float(s.fit_resolution_floor), 1e-6)
            floors.append(floor_s)
            m_s = float(np.median(f_fin)) if f_fin.size > 0 else float("nan")
            iqr_s = float(np.quantile(f_fin, 0.75) - np.quantile(f_fin, 0.25)) if f_fin.size >= 4 else 0.0
            s_s = max(iqr_s / 1.349, floor_s) if math.isfinite(m_s) else float("nan")
            thr_raw, _, _, suff_raw = calibrate_order_stat_threshold(c_fin, spec.alpha, spec.min_cal_rank_n)
            per_thr[s.source_key] = float(thr_raw) if suff_raw else float("nan")
            per_med[s.source_key] = m_s
            per_scl[s.source_key] = s_s
            if math.isfinite(m_s) and math.isfinite(s_s) and s_s > 0.0 and c_fin.size > 0:
                z_cal = (c_fin - m_s) / s_s
                h_s, _, _, suff_h = calibrate_order_stat_threshold(z_cal, spec.alpha, spec.min_cal_rank_n)
                per_h[s.source_key] = float(h_s) if suff_h else float("nan")
            else:
                per_h[s.source_key] = float("nan")

        fin_med = [v for v in per_med.values() if math.isfinite(v)]
        fin_scl = [v for v in per_scl.values() if math.isfinite(v)]
        fin_h = [v for v in per_h.values() if math.isfinite(v)]
        fin_raw = [v for v in per_thr.values() if math.isfinite(v)]
        prior_m = float(np.median(fin_med)) if fin_med else float("nan")
        prior_s = float(np.median(fin_scl)) if fin_scl else float("nan")
        prior_h = float(max(fin_h)) if fin_h else float("nan")
        prior_raw = float(max(fin_raw)) if fin_raw else float("nan")
        app = bool(fin_med and fin_scl and fin_h and fin_raw)
        return SourcePriorV3(
            policy_id=spec.policy_id,
            family=spec.family,
            source_keys=tuple(s.source_key for s in source_summaries),
            prior_median=prior_m,
            prior_scale=prior_s,
            prior_std_threshold_h=prior_h,
            prior_raw_threshold=prior_raw,
            per_source_thresholds=per_thr,
            per_source_medians=per_med,
            per_source_scales=per_scl,
            per_source_std_thresholds=per_h,
            resolution_floor=float(np.median(floors)) if floors else 0.05,
            applicable=app,
            reason="ok" if app else "insufficient_source_calibration",
            prior_version=f"{INTERFACE_VERSION_V3}|{spec.policy_id}|src={len(source_summaries)}",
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
        sc = str(scenario).upper()
        if target_history is not None and sc == "H":
            cal_arr = np.asarray(target_history.cal_scores, dtype=np.float64)
            thr, n_cal, _, suff = calibrate_order_stat_threshold(cal_arr, spec.alpha, spec.min_cal_rank_n)
            ready = bool(suff and math.isfinite(thr))
            mode = "local_t0" if ready else "waiting"
            rv = f"{INTERFACE_VERSION_V3}|{spec.policy_id}|{mode}|n_cal={n_cal}"
            state = AutoRefStateV3(
                state_key=str(state_key),
                config_id=str(config_id),
                spec=spec,
                prior=prior,
                scenario=sc,
                active_mode=mode,
                ready=ready,
                ref_version=rv,
                local_fit_scores=tuple(float(x) for x in target_history.fit_scores[np.isfinite(target_history.fit_scores)]),
                local_cal_scores=tuple(float(x) for x in cal_arr[np.isfinite(cal_arr)]),
                local_h0_threshold=float(thr) if ready else float("nan"),
                local_h0_cal_n=int(n_cal),
                local_ready=ready,
            )
            if ready:
                state.last_verified_snapshot = self.serialize_state(state)
            return state

        rv = f"{INTERFACE_VERSION_V3}|{spec.policy_id}|waiting|step=0"
        return AutoRefStateV3(
            state_key=str(state_key),
            config_id=str(config_id),
            spec=spec,
            prior=prior,
            scenario=sc,
            active_mode="waiting",
            ready=False,
            ref_version=rv,
        )

    def get_threshold(self, state: AutoRefStateV3) -> AutoRefDecisionV3:
        if state.ready and math.isfinite(state.local_h0_threshold):
            return AutoRefDecisionV3(
                state_key=state.state_key,
                policy_id=state.spec.policy_id,
                ready=True,
                threshold=float(state.local_h0_threshold),
                status="local_t0_active",
                active_mode="local_t0",
                ref_version=state.ref_version,
                reason="ok",
                target_valid_n=len(state.local_cal_scores),
                blend_weight_w=1.0,
                local_cal_n=state.local_h0_cal_n,
                local_ready=True,
                h0_threshold=float(state.local_h0_threshold),
            )
        in_fit = len(state.completed_days) < int(state.spec.local_fit_complete_days)
        status = "waiting_local_fit" if in_fit else "waiting_local_cal"
        return AutoRefDecisionV3(
            state_key=state.state_key,
            policy_id=state.spec.policy_id,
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
        before_dec = self.get_threshold(state)
        step_next = state.step_count + 1
        onboard_day = int(day) if state.onboarding_start_day is None else int(state.onboarding_start_day)
        onboard_sec = float(start_sec) if not math.isfinite(state.onboarding_start_sec) else float(state.onboarding_start_sec)

        # Causal completed-day tracking: a prior day is complete strictly when a later day arrives.
        comp_days = list(state.completed_days)
        last_seen_day = state.extra.get("last_seen_day")
        if last_seen_day is not None and int(day) > int(last_seen_day):
            if int(last_seen_day) not in comp_days:
                comp_days.append(int(last_seen_day))

        fit_scores = list(state.local_fit_scores)
        cal_scores = list(state.local_cal_scores)
        local_h0 = float(state.local_h0_threshold)
        local_cal_n = int(state.local_h0_cal_n)
        local_ready = bool(state.local_ready)
        active_mode = state.active_mode
        ready = bool(state.ready)
        action = "skipped_frozen"
        admitted = False
        switched = False
        reason = "already_frozen"

        if not local_ready:
            if not quality_valid or not math.isfinite(float(cycle_score)):
                action = "quarantined_unscorable"
                reason = "invalid_or_missing_cycle_score"
            elif len(comp_days) < int(state.spec.local_fit_complete_days):
                fit_scores.append(float(cycle_score))
                action = "admitted_local_fit"
                admitted = True
                reason = f"collecting_local_fit_days_{len(comp_days)}_of_{state.spec.local_fit_complete_days}"
            else:
                cal_scores.append(float(cycle_score))
                action = "admitted_local_cal"
                admitted = True
                thr, n_c, _, suff = calibrate_order_stat_threshold(
                    np.asarray(cal_scores, dtype=np.float64),
                    state.spec.alpha,
                    state.spec.min_cal_rank_n,
                )
                local_cal_n = int(n_c)
                if suff and math.isfinite(thr):
                    local_h0 = float(thr)
                    local_ready = True
                    ready = True
                    active_mode = "local_t0"
                    switched = True
                    action = "switched_to_local"
                    reason = f"local_t0_calibrated_n={n_c}"
                else:
                    reason = f"collecting_local_cal_n={n_c}_of_{state.spec.min_cal_rank_n}"

        first_sc_seq = state.first_scorable_cycle_seq
        first_sc_el = state.first_scorable_elapsed_s
        if first_sc_seq is None and ready:
            first_sc_seq = step_next
            first_sc_el = float(start_sec) - onboard_sec
        first_lr_seq = state.first_local_ready_cycle_seq
        first_lr_el = state.first_local_ready_elapsed_s
        if first_lr_seq is None and local_ready:
            first_lr_seq = step_next
            first_lr_el = float(start_sec) - onboard_sec

        rv_after = f"{INTERFACE_VERSION_V3}|{state.spec.policy_id}|{active_mode}|n_cal={local_cal_n}|step={step_next}"
        extra_next = dict(state.extra)
        extra_next["last_seen_day"] = int(day)
        next_state = AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode=active_mode,
            ready=ready,
            ref_version=rv_after,
            step_count=step_next,
            onboarding_start_day=onboard_day,
            onboarding_start_sec=onboard_sec,
            completed_days=tuple(comp_days),
            local_fit_scores=tuple(fit_scores),
            local_cal_scores=tuple(cal_scores),
            update_queue=state.update_queue,
            bootstrap_queue=state.bootstrap_queue,
            local_h0_threshold=local_h0,
            local_h0_cal_n=local_cal_n,
            local_ready=local_ready,
            first_scorable_cycle_seq=first_sc_seq,
            first_local_ready_cycle_seq=first_lr_seq,
            first_scorable_elapsed_s=first_sc_el,
            first_local_ready_elapsed_s=first_lr_el,
            quarantined_alarm_count=state.quarantined_alarm_count + int(bool(alarm)),
            quarantined_unscorable_count=state.quarantined_unscorable_count + int(not bool(scorable)),
            quarantined_switch_count=state.quarantined_switch_count + int(bool(suspected_switch)),
            admitted_count=state.admitted_count + int(admitted),
            last_verified_snapshot=state.last_verified_snapshot,
            extra=extra_next,
        )
        if switched and ready:
            next_state.last_verified_snapshot = self.serialize_state(next_state)

        after_dec = self.get_threshold(next_state)
        rec = AutoRefUpdateRecordV3(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=state.spec.policy_id,
            action=action,
            admitted_to_update_queue=admitted,
            admitted_to_bootstrap_queue=admitted,
            switched_between_cycles=switched,
            active_mode_before=before_dec.active_mode,
            active_mode_after=after_dec.active_mode,
            threshold_before=before_dec.threshold,
            threshold_after=after_dec.threshold,
            bootstrap_divergence=float("nan"),
            ref_version_after=rv_after,
            reason=reason,
        )
        return next_state, rec

    def serialize_state(self, state: AutoRefStateV3) -> dict[str, Any]:
        return {
            "state_key": state.state_key,
            "config_id": state.config_id,
            "spec": {
                "policy_id": state.spec.policy_id,
                "family": state.spec.family,
                "alpha": state.spec.alpha,
                "min_cal_rank_n": state.spec.min_cal_rank_n,
                "rolling_window_w": state.spec.rolling_window_w,
                "min_target_blend_n": state.spec.min_target_blend_n,
                "blend_shrinkage_k": state.spec.blend_shrinkage_k,
                "local_fit_complete_days": state.spec.local_fit_complete_days,
                "upper_quantile": state.spec.upper_quantile,
                "quantile_method": state.spec.quantile_method,
                "quarantine_alarms": state.spec.quarantine_alarms,
                "quarantine_unscorable": state.spec.quarantine_unscorable,
                "quarantine_suspected_switch": state.spec.quarantine_suspected_switch,
                "params": dict(state.spec.params),
                "description": state.spec.description,
            },
            "scenario": state.scenario,
            "active_mode": state.active_mode,
            "ready": state.ready,
            "ref_version": state.ref_version,
            "step_count": state.step_count,
            "onboarding_start_day": state.onboarding_start_day,
            "onboarding_start_sec": None if not math.isfinite(state.onboarding_start_sec) else state.onboarding_start_sec,
            "completed_days": list(state.completed_days),
            "local_fit_scores": list(state.local_fit_scores),
            "local_cal_scores": list(state.local_cal_scores),
            "update_queue": list(state.update_queue),
            "bootstrap_queue": list(state.bootstrap_queue),
            "local_h0_threshold": None if not math.isfinite(state.local_h0_threshold) else state.local_h0_threshold,
            "local_h0_cal_n": state.local_h0_cal_n,
            "local_ready": state.local_ready,
            "first_scorable_cycle_seq": state.first_scorable_cycle_seq,
            "first_local_ready_cycle_seq": state.first_local_ready_cycle_seq,
            "first_scorable_elapsed_s": None if not math.isfinite(state.first_scorable_elapsed_s) else state.first_scorable_elapsed_s,
            "first_local_ready_elapsed_s": None if not math.isfinite(state.first_local_ready_elapsed_s) else state.first_local_ready_elapsed_s,
            "quarantined_alarm_count": state.quarantined_alarm_count,
            "quarantined_unscorable_count": state.quarantined_unscorable_count,
            "quarantined_switch_count": state.quarantined_switch_count,
            "admitted_count": state.admitted_count,
            "extra": dict(state.extra),
        }

    def deserialize_state(self, payload: Mapping[str, Any]) -> AutoRefStateV3:
        sp = payload["spec"]
        spec = AutoRefSpecV3(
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
        return AutoRefStateV3(
            state_key=str(payload["state_key"]),
            config_id=str(payload["config_id"]),
            spec=spec,
            prior=None,
            scenario=str(payload["scenario"]),
            active_mode=str(payload["active_mode"]),
            ready=bool(payload["ready"]),
            ref_version=str(payload["ref_version"]),
            step_count=int(payload["step_count"]),
            onboarding_start_day=payload["onboarding_start_day"],
            onboarding_start_sec=float("nan") if payload["onboarding_start_sec"] is None else float(payload["onboarding_start_sec"]),
            completed_days=tuple(int(d) for d in payload["completed_days"]),
            local_fit_scores=tuple(float(x) for x in payload["local_fit_scores"]),
            local_cal_scores=tuple(float(x) for x in payload["local_cal_scores"]),
            update_queue=tuple(float(x) for x in payload["update_queue"]),
            bootstrap_queue=tuple(float(x) for x in payload["bootstrap_queue"]),
            local_h0_threshold=float("nan") if payload["local_h0_threshold"] is None else float(payload["local_h0_threshold"]),
            local_h0_cal_n=int(payload["local_h0_cal_n"]),
            local_ready=bool(payload["local_ready"]),
            first_scorable_cycle_seq=payload["first_scorable_cycle_seq"],
            first_local_ready_cycle_seq=payload["first_local_ready_cycle_seq"],
            first_scorable_elapsed_s=float("nan") if payload["first_scorable_elapsed_s"] is None else float(payload["first_scorable_elapsed_s"]),
            first_local_ready_elapsed_s=float("nan") if payload["first_local_ready_elapsed_s"] is None else float(payload["first_local_ready_elapsed_s"]),
            quarantined_alarm_count=int(payload["quarantined_alarm_count"]),
            quarantined_unscorable_count=int(payload["quarantined_unscorable_count"]),
            quarantined_switch_count=int(payload["quarantined_switch_count"]),
            admitted_count=int(payload["admitted_count"]),
            extra=dict(payload.get("extra", {})),
        )

    def rollback_to_last_verified(
        self,
        state: AutoRefStateV3,
        *,
        reason: str = "rollback",
    ) -> AutoRefStateV3:
        if state.last_verified_snapshot is not None:
            restored = self.deserialize_state(state.last_verified_snapshot)
            restored.prior = state.prior
            restored.extra["rollback_reason"] = str(reason)
            restored.ref_version = f"{restored.ref_version}|rollback"
            return restored
        # Never mark unverified state as normal; stay explicitly not ready.
        return AutoRefStateV3(
            state_key=state.state_key,
            config_id=state.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=state.scenario,
            active_mode="waiting",
            ready=False,
            ref_version=f"{INTERFACE_VERSION_V3}|{state.spec.policy_id}|waiting_after_rollback",
            step_count=state.step_count,
            extra={"rollback_reason": str(reason)},
        )


def extract_sequence_input_from_scores_v3(
    eval_input: TransferInputV3,
    scores_df: pd.DataFrame,
    *,
    hold_stages: Sequence[str] = ("P2A", "P2B", "P3B"),
) -> pd.DataFrame:
    """Bridge Group C per-time scores into Group D's SEQUENCE_INPUT_COLUMNS_V3 per-cycle summary."""
    cyc = eval_input.cycles
    n = eval_input.n_cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cyc["start_sec"].to_numpy(dtype=np.int64)
    days = cyc["day"].to_numpy(dtype=np.int64)
    hold_set = {str(s) for s in hold_stages}

    summary = np.full(n, np.nan, dtype=np.float64)
    scorable = np.zeros(n, dtype=bool)
    ev_time = starts.astype(np.float64).copy()

    if not scores_df.empty and n > 0:
        cid_to_pos = {int(c): i for i, c in enumerate(cids.tolist())}
        sc_m = (
            scores_df["scorable"].to_numpy(dtype=bool)
            & scores_df["stage"].astype(str).isin(hold_set).to_numpy(dtype=bool)
            & np.isfinite(scores_df["raw_score"].to_numpy(dtype=np.float64))
        )
        sub = scores_df.loc[sc_m]
        for cid_val, grp in sub.groupby("cycle_idx", sort=False):
            pos = cid_to_pos.get(int(cid_val))
            if pos is None:
                continue
            vals = grp["raw_score"].to_numpy(dtype=np.float64)
            evs = grp["evidence_time_s"].to_numpy(dtype=np.float64)
            best_i = int(np.argmax(vals))
            summary[pos] = float(vals[best_i])
            scorable[pos] = True
            ev_time[pos] = float(evs[best_i])

    return pd.DataFrame(
        {
            "state_key": cyc["state_key"].to_numpy(dtype=object),
            "cycle_idx": cids,
            "start_sec": starts,
            "day": days,
            "hold_resid_summary": summary,
            "hold_scorable": scorable,
            "capsule_id": cyc["capsule_id"].to_numpy(dtype=object),
            "capsule_id_verified": cyc["capsule_id_verified"].to_numpy(dtype=bool),
            "bladder_change_flag": cyc["bladder_change_flag"].to_numpy(dtype=bool),
            "recipe_id": cyc["recipe_id"].to_numpy(dtype=object),
            "recipe_verified": cyc["recipe_verified"].to_numpy(dtype=bool),
            "long_stop_flag": cyc["long_stop_flag"].to_numpy(dtype=bool),
            "evidence_time_s": ev_time,
        },
        columns=list(SEQUENCE_INPUT_COLUMNS_V3),
    )


# ---------------------------------------------------------------------------
# Causal Replay, Cycle Aggregation, Branch Merging & Post-Hoc Evaluation
# ---------------------------------------------------------------------------


def compute_whole_cycle_max_scores_v3(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    *,
    max_rel_t0_s: float | None = None,
    max_arrival_rel_t0_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cycle max raw_score and scorable mask aligned 1:1 with eval_input.cycles."""
    n = eval_input.n_cycles
    out = np.full(n, np.nan, dtype=np.float64)
    scorable = np.zeros(n, dtype=bool)
    if n == 0 or scores_df.empty:
        return out, scorable

    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anchors = eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    cid_to_pos = {int(c): i for i, c in enumerate(cids.tolist())}
    sc_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
    pos = np.array([cid_to_pos[int(c)] for c in sc_cids.tolist()], dtype=np.int64)

    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    ok = scores_df["scorable"].to_numpy(dtype=bool) & np.isfinite(raw)
    rel_t0 = scores_df["rel_t0_s"].to_numpy(dtype=np.float64)
    ev_t = scores_df["evidence_time_s"].to_numpy(dtype=np.float64)
    stages = scores_df["stage"].to_numpy(dtype=object)
    row_anch = anchors[pos]

    if max_rel_t0_s is not None:
        cut = float(max_rel_t0_s)
        in_cut = (
            (np.isfinite(rel_t0) & (rel_t0 <= cut + 1e-9))
            | (np.isfinite(row_anch) & (ev_t <= row_anch + cut + 1e-9))
            | ((~np.isfinite(row_anch)) & (stages != "P4A") & (stages != "B_P4B"))
        )
        ok &= in_cut
    if max_arrival_rel_t0_s is not None:
        cut_a = float(max_arrival_rel_t0_s)
        in_arr = (
            (np.isfinite(row_anch) & (ev_t <= row_anch + cut_a + 1e-9))
            | ((~np.isfinite(row_anch)) & (stages != "P4A") & (stages != "B_P4B"))
        )
        ok &= in_arr

    ok_idx = np.flatnonzero(ok)
    if ok_idx.size > 0:
        p_ok = pos[ok_idx]
        buf = np.full(n, -np.inf, dtype=np.float64)
        np.maximum.at(buf, p_ok, raw[ok_idx])
        scorable[p_ok] = True
        out[scorable] = buf[scorable]
    return out, scorable


def aggregate_cycle_decisions_v3(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    *,
    route: str,
    config_id: str,
    policy_id: str,
    scenario: str,
    thresholds_by_cycle: np.ndarray,
    ready_by_cycle: np.ndarray,
    ref_modes_by_cycle: np.ndarray,
    ref_versions_by_cycle: np.ndarray,
    not_ready_reasons_by_cycle: Sequence[str] | None = None,
    max_rel_t0_s: float | None = None,
    max_arrival_rel_t0_s: float | None = None,
) -> CycleDecisionV3:
    """Aggregate v3 per-timestamp scores into irreversible chronological cycle decisions."""
    n = eval_input.n_cycles
    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)
    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    anchors = eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    thr_arr = np.asarray(thresholds_by_cycle, dtype=np.float64)
    ready_arr = np.asarray(ready_by_cycle, dtype=bool)
    mode_arr = np.asarray(ref_modes_by_cycle, dtype=object)
    rv_arr = np.asarray(ref_versions_by_cycle, dtype=object)

    max_score = np.full(n, np.nan, dtype=np.float64)
    raw_scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    first_rel = np.full(n, np.nan, dtype=np.float64)
    first_obs = np.full(n, np.nan, dtype=np.float64)
    first_arr = np.full(n, np.nan, dtype=np.float64)
    first_ev = np.full(n, np.nan, dtype=np.float64)
    first_stage = np.full(n, "none", dtype=object)
    first_branch = np.full(n, "none", dtype=object)
    trig_src = np.full(n, "none", dtype=object)
    fb_used = np.zeros(n, dtype=bool)
    unsc_reason = np.full(n, "", dtype=object)

    if n > 0 and not scores_df.empty:
        cid_to_pos = {int(c): i for i, c in enumerate(cids.tolist())}
        sc_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
        pos = np.array([cid_to_pos[int(c)] for c in sc_cids.tolist()], dtype=np.int64)
        raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
        sc_row = scores_df["scorable"].to_numpy(dtype=bool) & np.isfinite(raw)
        rel_t0 = scores_df["rel_t0_s"].to_numpy(dtype=np.float64)
        obs_t = scores_df["obs_time_s"].to_numpy(dtype=np.float64)
        arr_t = scores_df["arrival_time_s"].to_numpy(dtype=np.float64)
        ev_t = scores_df["evidence_time_s"].to_numpy(dtype=np.float64)
        stages = scores_df["stage"].to_numpy(dtype=object)
        branches = scores_df["branch"].to_numpy(dtype=object)
        row_anch = anchors[pos]

        if max_rel_t0_s is not None:
            cut = float(max_rel_t0_s)
            sc_row &= (
                (np.isfinite(rel_t0) & (rel_t0 <= cut + 1e-9))
                | (np.isfinite(row_anch) & (ev_t <= row_anch + cut + 1e-9))
                | ((~np.isfinite(row_anch)) & (stages != "P4A") & (stages != "B_P4B"))
            )
        if max_arrival_rel_t0_s is not None:
            cut_a = float(max_arrival_rel_t0_s)
            sc_row &= (
                (np.isfinite(row_anch) & (ev_t <= row_anch + cut_a + 1e-9))
                | ((~np.isfinite(row_anch)) & (stages != "P4A") & (stages != "B_P4B"))
            )

        ok_idx = np.flatnonzero(sc_row)
        if ok_idx.size > 0:
            p_ok = pos[ok_idx]
            buf = np.full(n, -np.inf, dtype=np.float64)
            np.maximum.at(buf, p_ok, raw[ok_idx])
            raw_scorable[p_ok] = True
            max_score[raw_scorable] = buf[raw_scorable]
            fb_hits = ok_idx[branches[ok_idx] == "fallback_A_r20"]
            if fb_hits.size > 0:
                fb_used[pos[fb_hits]] = True

            # Only cycles where reference is ready and threshold is finite can trigger alarms.
            row_ready = ready_arr[p_ok]
            row_thr = thr_arr[p_ok]
            hit_idx = ok_idx[row_ready & np.isfinite(row_thr) & (raw[ok_idx] > row_thr)]
            if hit_idx.size > 0:
                h_pos = pos[hit_idx]
                h_ev = np.nan_to_num(ev_t[hit_idx], nan=1e18)
                h_arr = np.nan_to_num(arr_t[hit_idx], nan=1e18)
                h_obs = np.nan_to_num(obs_t[hit_idx], nan=1e18)
                h_br = branches[hit_idx].astype(str)
                order = np.lexsort((h_br, h_obs, h_arr, h_ev, h_pos))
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
                first_obs[chosen_pos] = obs_t[chosen_rows]
                first_arr[chosen_pos] = arr_t[chosen_rows]
                first_ev[chosen_pos] = ev_t[chosen_rows]
                first_stage[chosen_pos] = stages[chosen_rows]
                first_branch[chosen_pos] = branches[chosen_rows]
                trig_src[chosen_pos] = np.where(
                    branches[chosen_rows] == "fallback_A_r20", "fallback_A_r20", "native"
                )

        # Populate raw unscorable reasons.
        raw_unsc_pos = set(np.flatnonzero(~raw_scorable).tolist())
        if raw_unsc_pos:
            reasons_col = scores_df["reason"].fillna("").astype(str).to_numpy(dtype=object)
            for p_i, r_i in zip(pos.tolist(), reasons_col.tolist(), strict=True):
                if p_i in raw_unsc_pos and not unsc_reason[p_i] and r_i:
                    unsc_reason[p_i] = r_i

    eff_scorable = raw_scorable & ready_arr & np.isfinite(thr_arr)
    for i in range(n):
        if not ready_arr[i] or not math.isfinite(float(thr_arr[i])):
            nr = (
                str(not_ready_reasons_by_cycle[i])
                if not_ready_reasons_by_cycle is not None and str(not_ready_reasons_by_cycle[i])
                else "reference_not_ready"
            )
            unsc_reason[i] = f"{nr}|{unsc_reason[i]}" if unsc_reason[i] else nr
        elif not raw_scorable[i] and not unsc_reason[i]:
            unsc_reason[i] = "unscorable_signal"

    status = np.where(
        alarm,
        "suspected_leak",
        np.where(
            ~ready_arr | (~np.isfinite(thr_arr)),
            "waiting_not_ready",
            np.where(eff_scorable, "normal", "insufficient_info"),
        ),
    )
    return CycleDecisionV3(
        state_key=eval_input.state_key,
        route=str(route),
        config_id=str(config_id),
        policy_id=str(policy_id),
        scenario=str(scenario),
        cycle_idx=cids,
        start_sec=starts,
        day=days,
        scorable=eff_scorable,
        ready=ready_arr,
        alarm=alarm,
        decision_status=status.astype(object),
        max_score=max_score,
        thresholds=thr_arr,
        first_alarm_rel_t0_s=first_rel,
        first_alarm_obs_time_s=first_obs,
        first_alarm_arrival_time_s=first_arr,
        first_alarm_evidence_time_s=first_ev,
        first_alarm_stage=first_stage,
        first_alarm_branch=first_branch,
        trigger_source=trig_src,
        fallback_used=fb_used,
        unscorable_reason=unsc_reason,
        ref_modes=mode_arr,
        ref_versions=rv_arr,
    )


def _hash_cycle_decisions_v3(dec: CycleDecisionV3) -> str:
    """Compute deterministic SHA-256 fingerprint over frozen label-free predictions."""
    h = hashlib.sha256()
    payload = {
        "state_key": dec.state_key,
        "config_id": dec.config_id,
        "policy_id": dec.policy_id,
        "scenario": dec.scenario,
        "cycle_idx": dec.cycle_idx.tolist(),
        "scorable": dec.scorable.astype(int).tolist(),
        "ready": dec.ready.astype(int).tolist(),
        "alarm": dec.alarm.astype(int).tolist(),
        "max_score": [None if not math.isfinite(float(x)) else round(float(x), 8) for x in dec.max_score],
        "thresholds": [None if not math.isfinite(float(x)) else round(float(x), 8) for x in dec.thresholds],
        "first_ev": [None if not math.isfinite(float(x)) else round(float(x), 6) for x in dec.first_alarm_evidence_time_s],
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def run_transfer_replay_v3(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_config: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    prior: SourcePriorV3 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    fit_result: RouteFitResult | None = None,
    initial_state: AutoRefStateV3 | None = None,
    seed: int = 42,
) -> TransferReplayResultV3:
    """Run strictly causal score-before-update online replay for any CausalScorerV3 + AutoReferencePolicyV3."""
    if fit_result is None:
        fit_result = scorer.fit(eval_input, scorer_config, seed=seed)

    eval_scores = scorer.score(eval_input, fit_result)
    validate_per_time_scores_v3(eval_scores, eval_input, scorer_config)

    if initial_state is not None:
        state = initial_state
    else:
        state = policy.init_target_state(
            eval_input.state_key,
            scorer_config.config_id,
            policy_spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
        )

    n = eval_input.n_cycles
    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    raw_max, raw_scorable = compute_whole_cycle_max_scores_v3(eval_scores, eval_input)

    thr_arr = np.full(n, np.nan, dtype=np.float64)
    ready_arr = np.zeros(n, dtype=bool)
    mode_arr = np.full(n, "waiting", dtype=object)
    rv_arr = np.full(n, state.ref_version, dtype=object)
    nr_reasons: list[str] = []
    timeline_rows: list[dict[str, Any]] = []

    for i in range(n):
        cid = int(cids[i])
        day_i = int(days[i])
        start_i = float(starts[i])

        # 1. Freeze threshold BEFORE scoring cycle i.
        dec_i = policy.get_threshold(state)
        thr_i = float(dec_i.threshold)
        ready_i = bool(dec_i.ready and math.isfinite(thr_i))
        thr_arr[i] = thr_i
        ready_arr[i] = ready_i
        mode_arr[i] = dec_i.active_mode
        rv_arr[i] = dec_i.ref_version
        nr_reasons.append(dec_i.reason if not ready_i else "")

        # 2. Evaluate cycle i against frozen threshold (strictly >).
        score_i = float(raw_max[i])
        qual_ok_i = bool(raw_scorable[i] and math.isfinite(score_i))
        eff_sc_i = bool(ready_i and qual_ok_i)
        alarm_i = bool(eff_sc_i and score_i > thr_i)

        # 3. Update state strictly AFTER cycle i finishes (label-free!).
        state, upd_i = policy.update_after_cycle(
            state,
            cycle_idx=cid,
            day=day_i,
            start_sec=start_i,
            cycle_score=score_i,
            scorable=eff_sc_i,
            alarm=alarm_i,
            quality_valid=qual_ok_i,
            suspected_switch=False,
        )
        timeline_rows.append(
            {
                "state_key": eval_input.state_key,
                "config_id": scorer_config.config_id,
                "policy_id": policy_spec.policy_id,
                "scenario": str(scenario),
                "cycle_seq": i + 1,
                "cycle_idx": cid,
                "day": day_i,
                "ready": ready_i,
                "threshold": thr_i,
                "status": dec_i.status,
                "active_mode": dec_i.active_mode,
                "target_valid_n": dec_i.target_valid_n,
                "blend_weight_w": dec_i.blend_weight_w,
                "local_cal_n": dec_i.local_cal_n,
                "local_ready": dec_i.local_ready,
                "ref_version": dec_i.ref_version,
                "update_action": upd_i.action,
                "admitted_to_update_queue": upd_i.admitted_to_update_queue,
                "switched_between_cycles": upd_i.switched_between_cycles,
                "bootstrap_divergence": upd_i.bootstrap_divergence,
                "reason": upd_i.reason,
            }
        )

    decisions = aggregate_cycle_decisions_v3(
        eval_scores,
        eval_input,
        route=scorer.route,
        config_id=scorer_config.config_id,
        policy_id=policy_spec.policy_id,
        scenario=scenario,
        thresholds_by_cycle=thr_arr,
        ready_by_cycle=ready_arr,
        ref_modes_by_cycle=mode_arr,
        ref_versions_by_cycle=rv_arr,
        not_ready_reasons_by_cycle=nr_reasons,
    )

    # Stamp cycle-frozen thresholds and ref_version onto per-time eval_scores copy.
    stamped = eval_scores.copy()
    if not stamped.empty and n > 0:
        cid_to_i = {int(c): i for i, c in enumerate(cids.tolist())}
        row_i = np.array([cid_to_i[int(c)] for c in stamped["cycle_idx"].to_numpy(dtype=np.int64)], dtype=np.int64)
        stamped["threshold"] = thr_arr[row_i]
        stamped["ref_version"] = rv_arr[row_i]
        stamped["ref_mode"] = mode_arr[row_i]

    pred_hash = _hash_cycle_decisions_v3(decisions)
    return TransferReplayResultV3(
        decisions=decisions,
        eval_scores=stamped,
        threshold_timeline=pd.DataFrame(timeline_rows),
        final_state=state,
        prediction_sha256=pred_hash,
    )


def merge_supplement_branch_decisions_v3(
    primary_a_dec: CycleDecisionV3,
    supp_scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    *,
    supp_threshold: float,
    supp_ready: bool = True,
    supp_branch_label: str = "supplement",
) -> dict[str, CycleDecisionV3]:
    """Merge primary Route A with a supplementary branch under strong-signal-first & branch-off ablation.

    Rules (Section III W):
      - Primary A alarms are NEVER revoked.
      - Merged alarm fires at earliest evidence_time_s between primary A and supplementary branch.
      - Fixed-threshold branch-off control disables supplementary triggers while preserving identical A threshold.
    """
    n = eval_input.n_cycles
    supp_thr_arr = np.full(n, float(supp_threshold), dtype=np.float64)
    supp_ready_arr = np.full(n, bool(supp_ready and math.isfinite(float(supp_threshold))), dtype=bool)
    supp_dec = aggregate_cycle_decisions_v3(
        supp_scores_df,
        eval_input,
        route="W_SUPP",
        config_id=f"{primary_a_dec.config_id}_supp_{supp_branch_label}",
        policy_id=primary_a_dec.policy_id,
        scenario=primary_a_dec.scenario,
        thresholds_by_cycle=supp_thr_arr,
        ready_by_cycle=supp_ready_arr,
        ref_modes_by_cycle=np.full(n, "supplement", dtype=object),
        ref_versions_by_cycle=np.full(n, f"{INTERFACE_VERSION_V3}|supp={supp_branch_label}", dtype=object),
    )

    # Strong-signal-first merge: A alarm is immutable; supplement can only add/advance alarm.
    merged_alarm = primary_a_dec.alarm | supp_dec.alarm
    merged_scorable = primary_a_dec.scorable | supp_dec.scorable
    merged_ready = primary_a_dec.ready | supp_dec.ready

    first_rel = primary_a_dec.first_alarm_rel_t0_s.copy()
    first_obs = primary_a_dec.first_alarm_obs_time_s.copy()
    first_arr = primary_a_dec.first_alarm_arrival_time_s.copy()
    first_ev = primary_a_dec.first_alarm_evidence_time_s.copy()
    first_stage = primary_a_dec.first_alarm_stage.copy()
    first_branch = primary_a_dec.first_alarm_branch.copy()
    trig_src = primary_a_dec.trigger_source.copy()

    for i in range(n):
        a_hit = bool(primary_a_dec.alarm[i])
        s_hit = bool(supp_dec.alarm[i])
        if s_hit and (
            (not a_hit)
            or (
                math.isfinite(float(supp_dec.first_alarm_evidence_time_s[i]))
                and (
                    not math.isfinite(float(primary_a_dec.first_alarm_evidence_time_s[i]))
                    or float(supp_dec.first_alarm_evidence_time_s[i]) < float(primary_a_dec.first_alarm_evidence_time_s[i])
                )
            )
        ):
            first_rel[i] = supp_dec.first_alarm_rel_t0_s[i]
            first_obs[i] = supp_dec.first_alarm_obs_time_s[i]
            first_arr[i] = supp_dec.first_alarm_arrival_time_s[i]
            first_ev[i] = supp_dec.first_alarm_evidence_time_s[i]
            first_stage[i] = supp_dec.first_alarm_stage[i]
            first_branch[i] = supp_dec.first_alarm_branch[i]
            trig_src[i] = f"supplement:{supp_branch_label}"

    status = np.where(
        merged_alarm,
        "suspected_leak",
        np.where(~merged_ready, "waiting_not_ready", np.where(merged_scorable, "normal", "insufficient_info")),
    )
    merged_dec = CycleDecisionV3(
        state_key=primary_a_dec.state_key,
        route=f"{primary_a_dec.route}+W",
        config_id=f"{primary_a_dec.config_id}+{supp_branch_label}",
        policy_id=primary_a_dec.policy_id,
        scenario=primary_a_dec.scenario,
        cycle_idx=primary_a_dec.cycle_idx.copy(),
        start_sec=primary_a_dec.start_sec.copy(),
        day=primary_a_dec.day.copy(),
        scorable=merged_scorable,
        ready=merged_ready,
        alarm=merged_alarm,
        decision_status=status.astype(object),
        max_score=primary_a_dec.max_score.copy(),
        thresholds=primary_a_dec.thresholds.copy(),
        first_alarm_rel_t0_s=first_rel,
        first_alarm_obs_time_s=first_obs,
        first_alarm_arrival_time_s=first_arr,
        first_alarm_evidence_time_s=first_ev,
        first_alarm_stage=first_stage,
        first_alarm_branch=first_branch,
        trigger_source=trig_src,
        fallback_used=primary_a_dec.fallback_used.copy(),
        unscorable_reason=primary_a_dec.unscorable_reason.copy(),
        ref_modes=primary_a_dec.ref_modes.copy(),
        ref_versions=primary_a_dec.ref_versions.copy(),
    )
    return {
        "merged": merged_dec,
        "supplement_only": supp_dec,
        "branch_off_control": primary_a_dec,
    }


def compute_day_block_bootstrap_fp(
    days: np.ndarray,
    norm_mask: np.ndarray,
    scorable: np.ndarray,
    alarm: np.ndarray,
    *,
    n_iters: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Block-bootstrap normal FP rate by production day to diagnose temporal clustering."""
    norm_m = np.asarray(norm_mask, dtype=bool)
    uniq_days = np.unique(days[norm_m])
    if uniq_days.size == 0:
        return {
            "n_prod_days": 0,
            "fp_days_with_alarm": 0,
            "max_single_day_fp": 0,
            "max_single_day_fp_share": 0.0,
            "fp_day_boot_ci_lo": float("nan"),
            "fp_day_boot_ci_hi": float("nan"),
            "fp_day_boot_p95": float("nan"),
        }

    day_sc = np.zeros(uniq_days.size, dtype=np.int64)
    day_fp = np.zeros(uniq_days.size, dtype=np.int64)
    for idx_d, d in enumerate(uniq_days.tolist()):
        m_d = norm_m & (days == d)
        day_sc[idx_d] = int(np.sum(m_d & scorable))
        day_fp[idx_d] = int(np.sum(m_d & alarm))

    total_fp = int(np.sum(day_fp))
    max_day_fp = int(np.max(day_fp)) if day_fp.size > 0 else 0
    fp_days_n = int(np.sum(day_fp > 0))
    share = float(max_day_fp / total_fp) if total_fp > 0 else 0.0

    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, uniq_days.size, size=(int(n_iters), uniq_days.size))
    boot_sc = day_sc[draws].sum(axis=1)
    boot_fp = day_fp[draws].sum(axis=1)
    valid = boot_sc > 0
    if np.any(valid):
        rates = 1000.0 * boot_fp[valid].astype(np.float64) / boot_sc[valid].astype(np.float64)
        lo = float(np.quantile(rates, 0.025))
        hi = float(np.quantile(rates, 0.975))
        p95 = float(np.quantile(rates, 0.95))
    else:
        lo, hi, p95 = float("nan"), float("nan"), float("nan")

    return {
        "n_prod_days": int(uniq_days.size),
        "fp_days_with_alarm": fp_days_n,
        "max_single_day_fp": max_day_fp,
        "max_single_day_fp_share": round(share, 4),
        "fp_day_boot_ci_lo": round(lo, 4) if math.isfinite(lo) else float("nan"),
        "fp_day_boot_ci_hi": round(hi, 4) if math.isfinite(hi) else float("nan"),
        "fp_day_boot_p95": round(p95, 4) if math.isfinite(p95) else float("nan"),
    }


def evaluate_transfer_decisions_v3(
    decisions: CycleDecisionV3,
    label_store: LabelStoreV3,
    eval_cycles_df: pd.DataFrame,
    transfer_cfg: Mapping[str, Any],
    *,
    ref_decisions: CycleDecisionV3 | None = None,
    onboarding_start_day: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Post-hoc Group A evaluation joining labels strictly AFTER predictions are frozen."""
    aligned = label_store.align_to_cycles(eval_cycles_df)
    ev_cfg = transfer_cfg["f3_evaluation"]
    z_val = float(ev_cfg["wilson_z"])
    target_fp = float(ev_cfg["target_fp_per_1000"])
    boot_iters = int(ev_cfg.get("day_block_bootstrap_iters", 500))

    y = aligned.y
    ev_ids = aligned.event_id
    is_first = aligned.is_first_tire
    days = aligned.day
    n = len(y)

    # Identify cross-boundary events whose first tire occurred strictly BEFORE onboarding_start_day.
    cross_boundary_ev_ids: set[int] = set()
    if onboarding_start_day is not None:
        full_pos_before = (label_store.y == 1) & (label_store.day < int(onboarding_start_day)) & (label_store.event_id > 0)
        if np.any(full_pos_before):
            cross_boundary_ev_ids = set(np.unique(label_store.event_id[full_pos_before]).tolist())

    in_scope_ev = (y == 1) & (ev_ids > 0) & (~np.isin(ev_ids, list(cross_boundary_ev_ids))) if cross_boundary_ev_ids else ((y == 1) & (ev_ids > 0))
    cross_subseq = (y == 1) & np.isin(ev_ids, list(cross_boundary_ev_ids)) if cross_boundary_ev_ids else np.zeros(n, dtype=bool)

    pos_m = in_scope_ev
    norm_m = y == 0
    o_m = y == -1
    first_m = pos_m & is_first

    norm_n = int(np.sum(norm_m))
    norm_sc = int(np.sum(norm_m & decisions.scorable))
    norm_wait = int(np.sum(norm_m & (~decisions.ready)))
    norm_unsc = norm_n - norm_sc
    fp = int(np.sum(norm_m & decisions.alarm))
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    fp_lo, fp_hi = wilson_ci(fp, norm_sc, z_val)

    n_first = int(np.sum(first_m))
    first_hit = int(np.sum(first_m & decisions.alarm))
    first_missed_wait = int(np.sum(first_m & (~decisions.ready)))
    first_missed_unsc = int(np.sum(first_m & (~decisions.scorable)))
    fh_lo, fh_hi = wilson_ci(first_hit, n_first, z_val)

    eval_ev_u = np.unique(ev_ids[pos_m])
    hit_ev_u = np.unique(ev_ids[pos_m & decisions.alarm])
    n_events = int(eval_ev_u.size)
    events_hit = int(hit_ev_u.size)

    pos_n = int(np.sum(pos_m))
    detected = int(np.sum(pos_m & decisions.alarm))
    o_total = int(np.sum(o_m))
    o_hit = int(np.sum(o_m & decisions.alarm))

    # Paired lead time on commonly hit first tires.
    paired_n = 0
    med_earlier_s = float("nan")
    worst_regress_s = float("nan")
    gained_first_ids = ""
    lost_first_ids = ""
    common_sc_fp = -1
    common_sc_n = 0
    common_sc_ref_fp = -1
    if ref_decisions is not None and len(ref_decisions.alarm) == n:
        both_first = first_m & decisions.alarm & ref_decisions.alarm
        deltas: list[float] = []
        for idx_i in np.flatnonzero(both_first):
            tc = float(decisions.first_alarm_rel_t0_s[idx_i])
            tr = float(ref_decisions.first_alarm_rel_t0_s[idx_i])
            if math.isfinite(tc) and math.isfinite(tr):
                deltas.append(tr - tc)
            else:
                tc_e = float(decisions.first_alarm_evidence_time_s[idx_i])
                tr_e = float(ref_decisions.first_alarm_evidence_time_s[idx_i])
                if math.isfinite(tc_e) and math.isfinite(tr_e):
                    deltas.append(tr_e - tc_e)
        paired_n = len(deltas)
        if deltas:
            med_earlier_s = round(float(np.median(deltas)), 4)
            worst_regress_s = round(float(np.min(deltas)), 4)
        gained_first_ids = ",".join(str(int(e)) for e in np.unique(ev_ids[first_m & decisions.alarm & (~ref_decisions.alarm)]))
        lost_first_ids = ",".join(str(int(e)) for e in np.unique(ev_ids[first_m & (~decisions.alarm) & ref_decisions.alarm]))
        common_norm = norm_m & decisions.scorable & ref_decisions.scorable
        common_sc_n = int(np.sum(common_norm))
        common_sc_fp = int(np.sum(common_norm & decisions.alarm))
        common_sc_ref_fp = int(np.sum(common_norm & ref_decisions.alarm))

    boot_stats = compute_day_block_bootstrap_fp(
        days, norm_m, decisions.scorable, decisions.alarm, n_iters=boot_iters, seed=seed
    )

    # Cold-start cycle bins from cycle 1 of onboarding.
    cold_rows: list[dict[str, Any]] = []
    seq_idx = np.arange(1, n + 1, dtype=np.int64)
    for lo_c, hi_c in COLD_START_CYCLE_BINS:
        m_bin = (seq_idx >= lo_c) & (seq_idx <= hi_c) if hi_c is not None else (seq_idx >= lo_c)
        b_label = f"{lo_c}-{hi_c}" if hi_c is not None else f"{lo_c}+"
        bn_norm = int(np.sum(m_bin & norm_m))
        bn_sc = int(np.sum(m_bin & norm_m & decisions.scorable))
        bn_fp = int(np.sum(m_bin & norm_m & decisions.alarm))
        bn_first = int(np.sum(m_bin & first_m))
        bn_fhit = int(np.sum(m_bin & first_m & decisions.alarm))
        cold_rows.append(
            {
                "machine": label_store.machine,
                "policy_id": decisions.policy_id,
                "config_id": decisions.config_id,
                "scenario": decisions.scenario,
                "cycle_bin": b_label,
                "n_cycles": int(np.sum(m_bin)),
                "norm_n": bn_norm,
                "norm_scorable": bn_sc,
                "scorable_rate": round(bn_sc / float(bn_norm), 4) if bn_norm > 0 else float("nan"),
                "fp": bn_fp,
                "fp_per_1000": round(1000.0 * bn_fp / float(bn_sc), 4) if bn_sc > 0 else float("nan"),
                "first_tires": bn_first,
                "first_hit": bn_fhit,
                "first_missed": bn_first - bn_fhit,
            }
        )

    # Weekly breakdown.
    weekly_rows: list[dict[str, Any]] = []
    for w_name, d_lo, d_hi in WEEKLY_WINDOWS_V3:
        m_w = (days >= d_lo) & (days < d_hi) if d_hi is not None else (days >= d_lo)
        wn_sc = int(np.sum(m_w & norm_m & decisions.scorable))
        wn_fp = int(np.sum(m_w & norm_m & decisions.alarm))
        w_first = int(np.sum(m_w & first_m))
        w_fhit = int(np.sum(m_w & first_m & decisions.alarm))
        weekly_rows.append(
            {
                "machine": label_store.machine,
                "policy_id": decisions.policy_id,
                "config_id": decisions.config_id,
                "scenario": decisions.scenario,
                "window": w_name,
                "norm_scorable": wn_sc,
                "fp": wn_fp,
                "fp_per_1000": round(1000.0 * wn_fp / float(wn_sc), 4) if wn_sc > 0 else float("nan"),
                "first_tires": w_first,
                "first_hit": w_fhit,
            }
        )

    # Continuous vs restart breakdown.
    restart_m = eval_cycles_df["long_stop_flag"].to_numpy(dtype=bool) if "long_stop_flag" in eval_cycles_df.columns else np.zeros(n, dtype=bool)
    cont_sc = int(np.sum((~restart_m) & norm_m & decisions.scorable))
    cont_fp = int(np.sum((~restart_m) & norm_m & decisions.alarm))
    rest_sc = int(np.sum(restart_m & norm_m & decisions.scorable))
    rest_fp = int(np.sum(restart_m & norm_m & decisions.alarm))

    # First ready / scorable cycle index from onboarding.
    ready_ix = np.flatnonzero(decisions.ready)
    sc_ix = np.flatnonzero(decisions.scorable)
    first_ready_seq = int(ready_ix[0] + 1) if ready_ix.size > 0 else -1
    first_scorable_seq = int(sc_ix[0] + 1) if sc_ix.size > 0 else -1

    summary = {
        "machine": label_store.machine,
        "state_key": decisions.state_key,
        "policy_id": decisions.policy_id,
        "config_id": decisions.config_id,
        "scenario": decisions.scenario,
        "onboarding_start_day": int(onboarding_start_day) if onboarding_start_day is not None else int(days[0]) if n > 0 else -1,
        "eval_cycles": n,
        "first_hit": first_hit,
        "first_tires": n_first,
        "first_hit_ci_lo": round(fh_lo, 4) if math.isfinite(fh_lo) else float("nan"),
        "first_hit_ci_hi": round(fh_hi, 4) if math.isfinite(fh_hi) else float("nan"),
        "first_missed_waiting": first_missed_wait,
        "first_missed_unscorable": first_missed_unsc,
        "detection_status": "unknown_no_events" if n_first == 0 else "evaluated",
        "events_hit": events_hit,
        "events": n_events,
        "detected": detected,
        "positive": pos_n,
        "cross_boundary_subseq_tires": int(np.sum(cross_subseq)),
        "cross_boundary_subseq_hit": int(np.sum(cross_subseq & decisions.alarm)),
        "fp": fp,
        "norm_scorable": norm_sc,
        "norm_total": norm_n,
        "norm_waiting": norm_wait,
        "norm_unscorable": norm_unsc,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_lo_per_1000": round(1000.0 * fp_lo, 4) if math.isfinite(fp_lo) else float("nan"),
        "fp_ci_hi_per_1000": round(1000.0 * fp_hi, 4) if math.isfinite(fp_hi) else float("nan"),
        "meets_fp_budget": bool(norm_sc > 0 and math.isfinite(fp_rate) and fp_rate <= target_fp),
        "o_hit": o_hit,
        "o_total": o_total,
        "cont_fp": cont_fp,
        "cont_scorable": cont_sc,
        "restart_fp": rest_fp,
        "restart_scorable": rest_sc,
        "first_ready_cycle_seq": first_ready_seq,
        "first_scorable_cycle_seq": first_scorable_seq,
        "paired_first_hit_n": paired_n,
        "median_earlier_vs_ref_s": med_earlier_s,
        "worst_regression_vs_ref_s": worst_regress_s,
        "gained_first_event_ids": gained_first_ids,
        "lost_first_event_ids": lost_first_ids,
        "common_scorable_norm_n": common_sc_n,
        "common_scorable_fp": common_sc_fp,
        "common_scorable_ref_fp": common_sc_ref_fp,
        **boot_stats,
    }
    return {
        "summary": summary,
        "cold_start_bins": pd.DataFrame(cold_rows),
        "weekly": pd.DataFrame(weekly_rows),
    }


# ---------------------------------------------------------------------------
# Zero-Real-Data Synthetic Fixtures & Truncated Sample Factory (for B, C, D)
# ---------------------------------------------------------------------------


@dataclass
class TransferV3Fixture:
    """Zero-real-data synthetic fixture covering all F0/F1/W/D edge-case archetypes."""

    state_key: str
    cfg: dict[str, Any]
    transfer_cfg: dict[str, Any]
    telemetry: MachineTelemetry
    blind_telemetry: MachineTelemetry
    label_store: LabelStoreV3
    fit_ref: FitJointReference
    full_input: TransferInputV3
    fit_input: TransferInputV3
    cal_input: TransferInputV3
    eval_input: TransferInputV3
    fit_mask: np.ndarray
    cal_mask: np.ndarray
    eval_mask: np.ndarray
    archetype_cycle_idx: dict[str, list[int]]
    late_arrival_offsets_by_cycle: dict[int, dict[int, float]]
    rel_start_arrival_delays_by_cycle: dict[int, dict[int, float]]
    a_rt_fit_scores: np.ndarray
    a_rt_cal_scores: np.ndarray
    sequence_fit_df: pd.DataFrame
    sequence_eval_df: pd.DataFrame


@dataclass
class F1SyntheticWorldV3:
    """Three-machine synthetic F1 world (zero real data) for testing H / Z / Z2 and G0-G3."""

    transfer_cfg: dict[str, Any]
    core_cfg: dict[str, Any]
    fixtures: dict[str, TransferV3Fixture]
    source_keys: tuple[str, str]
    target_key: str
    source_summaries_a_rt: list[SourceReferenceSummaryV3]
    target_h_history: TargetHistorySeedV3
    target_h_input: TransferInputV3
    target_z_input: TransferInputV3
    target_label_store: LabelStoreV3


def _default_transfer_v3_config() -> dict[str, Any]:
    """In-memory default transfer_v3 config mirroring configs/transfer_v3.yaml."""
    return {
        "version": 3,
        "study": "transfer_weak_leak_v3",
        "interface_version": INTERFACE_VERSION_V3,
        "seed": 42,
        "scope": {
            "dev_machines": list(ALLOWED_DEV_MACHINES),
            "disabled_machines": list(DISABLED_V3_MACHINES),
            "holdout_machine": HOLDOUT_MACHINE,
            "holdout_requires_freeze": True,
            "holdout_requires_independent_review": True,
        },
        "f0_contract": {
            "frozen_cycle_key": list(FROZEN_CYCLE_KEY),
            "arrival_delay_s": 0.0,
            "arrival_time_mode": "simulated_zero_delay_device_time",
            "arrival_time_is_simulated": True,
            "has_site_deadline_clock": False,
            "disable_machine_id_branching": True,
            "hold_stages": ["P2A", "P2B", "P3B"],
            "p4a_main_max_tau_s": 20,
            "p4a_late_max_tau_s": 30,
            "p4a_report_cutoffs_s": [10, 20, 30],
            "prefix_cutoffs_s": [0, 5, 10, 15, 20, 25, 30],
            "resolution_min_floor": 0.05,
        },
        "f1_splits": {
            "fit_start_day": 0,
            "fit_end_day": 3,
            "cal_start_day": 3,
            "cal_end_day": 6,
            "eval_start_day": 6,
            "z2_start_days": list(Z2_START_DAYS),
            "auto_local_fit_complete_days": 3,
            "auto_local_min_cal_n": 199,
        },
        "f3_evaluation": {
            "target_fp_per_1000": 5.0,
            "event_gap_sec": 21600.0,
            "wilson_z": 1.959963984540054,
            "day_block_bootstrap_iters": 500,
            "min_repeat_gain_weeks": 2,
            "capacity_state_counts": [100, 500],
        },
    }


def make_transfer_v3_fixture(
    *,
    state_key: str = "SYN_PRESS_A",
    n_fit: int = 36,
    n_cal: int = 204,
    n_eval: int = 72,
    valve_active: bool = True,
    valve_constant: bool = False,
    sparse_temp: bool = False,
    temp_offset_c: float = 0.0,
    temp_scale: float = 1.0,
    capsule_identity_verified: bool = True,
    recipe_verified: bool = True,
    seed: int = 42,
    core_cfg: Mapping[str, Any] | None = None,
    transfer_cfg: Mapping[str, Any] | None = None,
) -> TransferV3Fixture:
    """Create deterministic, zero-real-data v3 fixture covering all F0/F1/W/D archetypes."""
    use_core = dict(_default_fixture_config()) if core_cfg is None else dict(core_cfg)
    use_tr = _default_transfer_v3_config() if transfer_cfg is None else dict(transfer_cfg)
    if n_fit < 12 or n_cal < 10 or n_eval < 60:
        raise ValueError("TransferV3Fixture requires n_fit >= 12, n_cal >= 10, n_eval >= 60")

    base_fx = make_minimal_joint_fixture(
        machine="CU109",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=(valve_active and not valve_constant),
        sparse_temp=sparse_temp,
        include_cluster_event=True,
        bump_tau=24,
        p4b_warm_c=4.5,
        seed=seed,
        cfg=use_core,
    )
    rng = np.random.default_rng(seed + 777)
    n_total = int(n_fit) + int(n_cal) + int(n_eval)
    eval_start_pos = int(n_fit) + int(n_cal)

    # Spread eval days smoothly across days 6..29 so W1..W4 and Z2 start days (13, 20, 27) are all covered.
    fit_days = np.linspace(0, 2, n_fit, dtype=np.int64)
    cal_days = np.linspace(3, 5, n_cal, dtype=np.int64)
    eval_days = np.linspace(6, 29, n_eval, dtype=np.int64)
    # Place a cross-week boundary 2-tire event straddling day 26 -> day 27 (eval offsets +56, +57).
    pos_cross_1 = eval_start_pos + 56
    pos_cross_2 = eval_start_pos + 57
    eval_days[56] = 26
    eval_days[57] = 27
    if 58 < n_eval:
        eval_days[58:] = np.maximum(eval_days[58:], 27)
    days = np.concatenate([fit_days, cal_days, eval_days]).astype(np.int64)

    tcfg = use_core["timing"]
    epoch_ts = pd.Timestamp(tcfg["epoch_iso"], tz=tcfg["timezone"])
    dates = np.array(
        [(epoch_ts + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days],
        dtype=object,
    )

    pressure = base_fx.telemetry.pressure.copy()
    temp = base_fx.telemetry.temp.copy()
    if temp_offset_c != 0.0 or temp_scale != 1.0:
        fin_t = np.isfinite(temp)
        temp[fin_t] = 35.0 + temp_offset_c + (temp[fin_t] - 35.0) * float(temp_scale)
    valve = base_fx.telemetry.valve.copy() if base_fx.telemetry.valve is not None else None
    if valve_constant:
        valve = np.zeros_like(pressure, dtype=np.float64)
    starts = base_fx.telemetry.starts.copy()
    y = base_fx.telemetry.y.copy()

    # Archetype eval positions.
    pos_miss_p4a = eval_start_pos + 1
    pos_late2 = eval_start_pos + 2
    pos_broken = eval_start_pos + 3
    pos_early_unload = eval_start_pos + 4
    pos_restart = eval_start_pos + 5
    pos_pos_delay = eval_start_pos + 6
    pos_valve_spike_ctrl = eval_start_pos + 7
    pos_o_class = eval_start_pos + 8
    pos_press_outage = eval_start_pos + 9
    pos_single_leak = eval_start_pos + 10
    pos_ooo = eval_start_pos + 11
    pos_bladder_change = eval_start_pos + 15
    cluster_start = eval_start_pos + 24

    # Add realistic hold-stage valve actions + pressure recovery across all normal cycles when valve is active.
    if valve is not None and valve_active and not valve_constant:
        for c_i in range(n_total):
            if c_i == pos_broken:
                continue
            s_i = int(starts[c_i])
            # Regular small hold-stage valve control pulse in P3B around s+430 and s+510.
            for act_off in (430, 510):
                t_a = s_i + act_off
                if t_a + 12 < len(pressure):
                    dv = float(1.4 + rng.normal(0.0, 0.25))
                    pressure[t_a - 3 : t_a + 1] -= 0.14
                    valve[t_a : t_a + 3] += max(0.5, dv)
                    pressure[t_a + 5 : t_a + 10] += 0.12 + rng.normal(0.0, 0.015, 5)

        # Normal single-point valve spike control (tests W1 peak vs 30s integral).
        s_sp = int(starts[pos_valve_spike_ctrl])
        if s_sp + 460 < len(valve):
            valve[s_sp + 450] += 8.5

        # CU119-like 4-tire cluster: Tires 1-3 have zero early temp rise in 0..20s,
        # PLUS repeated hold-stage valve compensation actions with weak 5-7s pressure recovery.
        for offset_cl in range(3):
            c_cl = cluster_start + offset_cl
            s_cl = int(starts[c_cl])
            mk_cl = s_cl + 600
            ref_cl = float(np.nanmedian(temp[mk_cl - 30 : mk_cl]))
            if math.isfinite(ref_cl):
                temp[mk_cl : mk_cl + 21] = ref_cl + rng.normal(0.0, 0.04, 21)
            for act_off in (390, 415, 440, 465, 490):
                t_a = s_cl + act_off
                if t_a + 12 < len(pressure):
                    pressure[t_a - 2 : t_a + 1] -= 0.22
                    valve[t_a : t_a + 10] += 5.2 + 0.5 * offset_cl
                    # Degraded pressure recovery after valve action (drops further instead of recovering).
                    pressure[t_a + 5 : t_a + 10] -= 0.18

    # Missing temp in P4A [0, 20].
    s_m = int(starts[pos_miss_p4a]) + 600
    temp[s_m : s_m + 21] = np.nan
    temp[s_m + 24] = float(temp[s_m - 10]) + 0.5 if math.isfinite(float(temp[s_m - 10])) else 35.5

    # Late 2nd temp point (tau=5 and tau=24).
    s_l2 = int(starts[pos_late2]) + 600
    ref_l2 = float(temp[s_l2 - 10]) if math.isfinite(float(temp[s_l2 - 10])) else 35.0
    temp[s_l2 : s_l2 + 31] = np.nan
    temp[s_l2 + 5] = ref_l2 + 0.35
    temp[s_l2 + 24] = ref_l2 + 0.55

    # Early unload at tau=14.
    s_eu = int(starts[pos_early_unload]) + 600
    pressure[s_eu + 10 : s_eu + 14] = 0.15
    pressure[s_eu + 14 : s_eu + 18] = 0.85
    if valve is not None and valve_active and not valve_constant:
        valve[s_eu + 14 : s_eu + 19] = 12.0

    # Pressure outage mid-cycle inside P3B (keeps pre-exhaust plateau valid).
    s_po = int(starts[pos_press_outage])
    pressure[s_po + 400 : s_po + 440] = np.nan

    # Cross-week 2-tire event straddling day 26 -> day 27 (separated > 6h from earlier cluster).
    y[pos_cross_1] = 1
    y[pos_cross_2] = 1
    if int(starts[pos_cross_1] - starts[cluster_start + 3]) <= 21600:
        # Ensure cross-week event is its own event (> 21600s after previous event) without breaking signal indices:
        # shift only label event check via realistic spacing when starts allow; base_fx already has ~29 cycles * 920s = 26680s > 21600s!
        pass
    for c_cw in (pos_cross_1, pos_cross_2):
        mk_cw = int(starts[c_cw]) + 600
        temp[mk_cw + 8 : mk_cw + 21] += np.linspace(4.0, 9.0, 13)

    eps = float(use_core["stages"]["value_change_eps"])
    temp_is_fresh = np.isfinite(temp) if sparse_temp else _detect_value_change_fresh(temp, eps)
    temp_is_fresh[s_l2 + 5] = True
    temp_is_fresh[s_l2 + 24] = True
    temp_is_fresh[s_m + 24] = True

    tel = MachineTelemetry(
        machine=str(state_key),
        starts=starts,
        cycle_idx=np.arange(n_total, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=temp_is_fresh,
        valve=valve,
        valve_source="synthetic_constant" if valve_constant else ("synthetic_valve" if valve is not None else "unavailable"),
        temp_source_type="event_timestamp_fresh" if sparse_temp else "held_1hz_export",
        epoch_sec=float(epoch_ts.timestamp()),
    )

    blind_tel, label_store = split_telemetry_and_labels_v3(tel, state_key=str(state_key), core_cfg=use_core)
    fit_mask = base_fx.fit_mask.copy()
    cal_mask = base_fx.cal_mask.copy()
    eval_mask = base_fx.eval_mask.copy()

    # Capsule & recipe metadata with an explicit bladder change at pos_bladder_change.
    cap_ids = np.full(n_total, "CAP_01" if capsule_identity_verified else "UNKNOWN", dtype=object)
    blad_flags = np.zeros(n_total, dtype=bool)
    if capsule_identity_verified:
        cap_ids[pos_bladder_change:] = "CAP_02"
        blad_flags[pos_bladder_change] = True
    rec_ids = np.full(n_total, "RCP_A" if recipe_verified else "UNKNOWN", dtype=object)

    late_arr_map: dict[int, dict[int, float]] = {
        int(tel.cycle_idx[pos_pos_delay]): {8: 10.0},
        int(tel.cycle_idx[pos_ooo]): {4: 12.0},
    }
    rel_start_delay_map: dict[int, dict[int, float]] = {
        int(tel.cycle_idx[pos_ooo]): {420: 15.0},
    }

    fit_ref = fit_transfer_reference_v3(blind_tel, fit_mask, use_core, state_key=str(state_key))
    full_input = build_transfer_input_v3(
        blind_tel,
        fit_ref,
        use_core,
        state_key=str(state_key),
        split_role="full",
        fold_id=0,
        include_observations=True,
        late_arrival_offsets_by_cycle=late_arr_map,
        rel_start_arrival_delays_by_cycle=rel_start_delay_map,
        capsule_ids=cap_ids,
        capsule_id_verified=capsule_identity_verified,
        bladder_change_flags=blad_flags,
        recipe_ids=rec_ids,
        recipe_verified=recipe_verified,
    )
    fit_input = full_input.subset(fit_mask, split_role="fit", fold_id=0)
    cal_input = full_input.subset(cal_mask, split_role="cal", fold_id=0)
    eval_input = full_input.subset(eval_mask, split_role="eval", fold_id=0)

    rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
    rt_cfg = rt.list_configs()[0]
    rt_fit = rt.fit(fit_input, rt_cfg, seed=seed)
    a_fit_sc, _ = compute_whole_cycle_max_scores_v3(rt.score(fit_input, rt_fit), fit_input)
    a_cal_sc, _ = compute_whole_cycle_max_scores_v3(rt.score(cal_input, rt_fit), cal_input)

    # Build ready-to-use synthetic sequence input tables for Group D W4 self-tests.
    def _make_seq_df(inp: TransferInputV3, rng_local: np.random.Generator) -> pd.DataFrame:
        m = inp.n_cycles
        vals = rng_local.normal(0.0, 0.4, m)
        cids_i = inp.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        # Elevate hold_resid_summary on synthetic 4-tire cluster tires 1-3 so W4 can test multi-tire drift.
        cl_cids = set(int(tel.cycle_idx[cluster_start + k]) for k in range(4))
        for j, cid_v in enumerate(cids_i.tolist()):
            if cid_v in cl_cids:
                vals[j] = 1.6 + 0.3 * (cid_v - int(tel.cycle_idx[cluster_start]))
        return pd.DataFrame(
            {
                "state_key": inp.cycles["state_key"].to_numpy(dtype=object),
                "cycle_idx": cids_i,
                "start_sec": inp.cycles["start_sec"].to_numpy(dtype=np.int64),
                "day": inp.cycles["day"].to_numpy(dtype=np.int64),
                "hold_resid_summary": vals,
                "hold_scorable": np.ones(m, dtype=bool),
                "capsule_id": inp.cycles["capsule_id"].to_numpy(dtype=object),
                "capsule_id_verified": inp.cycles["capsule_id_verified"].to_numpy(dtype=bool),
                "bladder_change_flag": inp.cycles["bladder_change_flag"].to_numpy(dtype=bool),
                "recipe_id": inp.cycles["recipe_id"].to_numpy(dtype=object),
                "recipe_verified": inp.cycles["recipe_verified"].to_numpy(dtype=bool),
                "long_stop_flag": inp.cycles["long_stop_flag"].to_numpy(dtype=bool),
                "evidence_time_s": inp.cycles["start_sec"].to_numpy(dtype=np.float64) + 550.0,
            },
            columns=list(SEQUENCE_INPUT_COLUMNS_V3),
        )

    seq_fit_df = _make_seq_df(fit_input, np.random.default_rng(seed + 901))
    seq_eval_df = _make_seq_df(eval_input, np.random.default_rng(seed + 902))

    archetypes = {
        "normal_continuous": [int(tel.cycle_idx[eval_start_pos + 0])],
        "missing_temp_p4a": [int(tel.cycle_idx[pos_miss_p4a])],
        "late_second_temp_point": [int(tel.cycle_idx[pos_late2])],
        "broken_anchor": [int(tel.cycle_idx[pos_broken])],
        "early_unload": [int(tel.cycle_idx[pos_early_unload])],
        "restart_cycle": [int(tel.cycle_idx[pos_restart])],
        "positive_arrival_delay": [int(tel.cycle_idx[pos_pos_delay])],
        "high_score_valve_normal_control": [int(tel.cycle_idx[pos_valve_spike_ctrl])],
        "o_class": [int(tel.cycle_idx[pos_o_class])],
        "pressure_outage": [int(tel.cycle_idx[pos_press_outage])],
        "single_early_leak": [int(tel.cycle_idx[pos_single_leak])],
        "out_of_order_arrival": [int(tel.cycle_idx[pos_ooo])],
        "bladder_change": [int(tel.cycle_idx[pos_bladder_change])],
        "four_tire_cluster": [int(tel.cycle_idx[cluster_start + k]) for k in range(4)],
        "cross_week_boundary_event": [int(tel.cycle_idx[pos_cross_1]), int(tel.cycle_idx[pos_cross_2])],
    }

    return TransferV3Fixture(
        state_key=str(state_key),
        cfg=use_core,
        transfer_cfg=use_tr,
        telemetry=tel,
        blind_telemetry=blind_tel,
        label_store=label_store,
        fit_ref=fit_ref,
        full_input=full_input,
        fit_input=fit_input,
        cal_input=cal_input,
        eval_input=eval_input,
        fit_mask=fit_mask,
        cal_mask=cal_mask,
        eval_mask=eval_mask,
        archetype_cycle_idx=archetypes,
        late_arrival_offsets_by_cycle=late_arr_map,
        rel_start_arrival_delays_by_cycle=rel_start_delay_map,
        a_rt_fit_scores=a_fit_sc,
        a_rt_cal_scores=a_cal_sc,
        sequence_fit_df=seq_fit_df,
        sequence_eval_df=seq_eval_df,
    )


def make_f1_synthetic_fold_fixture(
    *,
    seed: int = 42,
    core_cfg: Mapping[str, Any] | None = None,
    transfer_cfg: Mapping[str, Any] | None = None,
) -> F1SyntheticWorldV3:
    """Create a 3-machine synthetic F1 world with distinct scales/channels for B/C/D tests."""
    use_core = dict(_default_fixture_config()) if core_cfg is None else dict(core_cfg)
    use_tr = _default_transfer_v3_config() if transfer_cfg is None else dict(transfer_cfg)

    fx_s1 = make_transfer_v3_fixture(
        state_key="SYN_SRC1",
        valve_active=True,
        sparse_temp=False,
        temp_offset_c=0.0,
        temp_scale=1.0,
        seed=seed,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    fx_s2 = make_transfer_v3_fixture(
        state_key="SYN_SRC2",
        valve_active=False,
        valve_constant=True,
        sparse_temp=True,
        temp_offset_c=-1.5,
        temp_scale=0.65,
        seed=seed + 1,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    fx_tgt = make_transfer_v3_fixture(
        state_key="SYN_TGT",
        valve_active=True,
        sparse_temp=False,
        temp_offset_c=2.0,
        temp_scale=1.35,
        seed=seed + 2,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )

    src_summaries = [
        SourceReferenceSummaryV3(
            source_key=fx.state_key,
            fit_scores=fx.a_rt_fit_scores.copy(),
            cal_scores=fx.a_rt_cal_scores.copy(),
            fit_resolution_floor=estimate_measurement_resolution(
                fx.a_rt_fit_scores,
                min_floor=float(use_tr["f0_contract"]["resolution_min_floor"]),
            ),
            fit_days=3,
            cal_days=3,
        )
        for fx in (fx_s1, fx_s2)
    ]

    prior_fref = build_source_prior_fit_reference(
        [fx_s1.fit_ref, fx_s2.fit_ref],
        fx_tgt.state_key,
        temp_source_type=fx_tgt.blind_telemetry.temp_source_type,
        valve_source=fx_tgt.blind_telemetry.valve_source,
    )
    target_z_input = build_transfer_input_v3(
        fx_tgt.blind_telemetry,
        prior_fref,
        use_core,
        state_key=fx_tgt.state_key,
        cycle_mask=fx_tgt.eval_mask,
        split_role="target_eval_z",
        fold_id=1,
        include_observations=True,
        late_arrival_offsets_by_cycle=fx_tgt.late_arrival_offsets_by_cycle,
        rel_start_arrival_delays_by_cycle=fx_tgt.rel_start_arrival_delays_by_cycle,
    )

    target_h_history = TargetHistorySeedV3(
        fit_scores=fx_tgt.a_rt_fit_scores.copy(),
        cal_scores=fx_tgt.a_rt_cal_scores.copy(),
        fit_days=fx_tgt.fit_input.cycles["day"].to_numpy(dtype=np.int64),
        cal_days=fx_tgt.cal_input.cycles["day"].to_numpy(dtype=np.int64),
        fit_resolution_floor=estimate_measurement_resolution(
            fx_tgt.a_rt_fit_scores,
            min_floor=float(use_tr["f0_contract"]["resolution_min_floor"]),
        ),
    )
    return F1SyntheticWorldV3(
        transfer_cfg=use_tr,
        core_cfg=use_core,
        fixtures={"SYN_SRC1": fx_s1, "SYN_SRC2": fx_s2, "SYN_TGT": fx_tgt},
        source_keys=("SYN_SRC1", "SYN_SRC2"),
        target_key="SYN_TGT",
        source_summaries_a_rt=src_summaries,
        target_h_history=target_h_history,
        target_h_input=fx_tgt.eval_input,
        target_z_input=target_z_input,
        target_label_store=fx_tgt.label_store,
    )


def make_truncated_transfer_samples(
    eval_input: TransferInputV3,
    *,
    cutoffs: Sequence[int] = (10, 20, 30),
) -> dict[int, TransferInputV3]:
    """Create causally truncated TransferInputV3 snapshots at specified P4A device-time offsets."""
    return {int(tau): eval_input.truncate_p4a(int(tau)) for tau in cutoffs}


def export_synthetic_transfer_samples(
    out_dir: Path,
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Export strictly synthetic (zero real data) truncated archetype samples for B, C, and D."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fx = make_transfer_v3_fixture(state_key="SYN_SHOWCASE", seed=seed, core_cfg=core_cfg, transfer_cfg=transfer_cfg)

    showcase_cids: list[int] = []
    cid_to_arch: dict[int, str] = {}
    for arch, cids in fx.archetype_cycle_idx.items():
        for c in cids:
            if c not in cid_to_arch:
                cid_to_arch[c] = arch
                showcase_cids.append(c)

    eval_cids = fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    sel_mask = np.isin(eval_cids, showcase_cids)
    showcase_in = fx.eval_input.subset(sel_mask, split_role="truncated_sample_eval", fold_id=0)

    cyc_df = showcase_in.cycles.copy()
    cyc_df["archetype"] = [cid_to_arch[int(c)] for c in cyc_df["cycle_idx"].to_numpy(dtype=np.int64)]
    obs_full = showcase_in.require_observations()
    trunc_10 = showcase_in.truncate_p4a(10).require_observations()
    trunc_20 = showcase_in.truncate_p4a(20).require_observations()

    rt = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
    rt_cfg = rt.list_configs()[0]
    rt_fit = rt.fit(fx.fit_input, rt_cfg, seed=seed)
    a_rt_scores = rt.score(showcase_in, rt_fit)
    seq_df = fx.sequence_eval_df.loc[fx.sequence_eval_df["cycle_idx"].isin(showcase_cids)].reset_index(drop=True)

    cyc_df.to_parquet(out_dir / "synthetic_cycles.parquet", index=False)
    obs_full.to_parquet(out_dir / "synthetic_observations_full.parquet", index=False)
    trunc_10.to_parquet(out_dir / "synthetic_observations_cut_tau10.parquet", index=False)
    trunc_20.to_parquet(out_dir / "synthetic_observations_cut_tau20.parquet", index=False)
    a_rt_scores.to_parquet(out_dir / "synthetic_a_rt_scores_eval.parquet", index=False)
    seq_df.to_parquet(out_dir / "synthetic_sequence_inputs.parquet", index=False)

    manifest = {
        "synthetic_only": True,
        "contains_real_data": False,
        "interface_version": INTERFACE_VERSION_V3,
        "seed": int(seed),
        "n_showcase_cycles": int(showcase_in.n_cycles),
        "archetypes_covered": list(fx.archetype_cycle_idx.keys()),
        "archetype_counts": {k: len(v) for k, v in fx.archetype_cycle_idx.items()},
        "files": {
            "cycles": "synthetic_cycles.parquet",
            "observations_full": "synthetic_observations_full.parquet",
            "observations_cut_tau10": "synthetic_observations_cut_tau10.parquet",
            "observations_cut_tau20": "synthetic_observations_cut_tau20.parquet",
            "a_rt_scores": "synthetic_a_rt_scores_eval.parquet",
            "sequence_inputs": "synthetic_sequence_inputs.parquet",
        },
        "row_counts": {
            "cycles": int(len(cyc_df)),
            "observations_full": int(len(obs_full)),
            "observations_cut_tau10": int(len(trunc_10)),
            "observations_cut_tau20": int(len(trunc_20)),
            "a_rt_scores": int(len(a_rt_scores)),
            "sequence_inputs": int(len(seq_df)),
        },
        "causal_obs_columns_v3": list(CAUSAL_OBS_COLUMNS_V3),
        "per_time_score_columns_v3": list(PER_TIME_SCORE_COLUMNS_V3),
        "sequence_input_columns_v3": list(SEQUENCE_INPUT_COLUMNS_V3),
    }
    (out_dir / "truncated_samples_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# F0 / F1 Invariance Verification Helpers & Contract Check Runner
# ---------------------------------------------------------------------------


def verify_transfer_prefix_invariance(
    model: CausalScorerV3,
    config: RouteConfigSpec,
    fit_res: RouteFitResult,
    eval_input: TransferInputV3,
    *,
    cutoffs: Sequence[int] = (0, 5, 10, 15, 20, 25, 30),
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify bit-for-bit prefix invariance across P4A + arrival truncation cutoffs."""
    full_sc = model.score(eval_input, fit_res)
    validate_per_time_scores_v3(full_sc, eval_input, config)

    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anch_map = {
        int(c): float(a)
        for c, av, a in zip(cids, anch_valid, anch_sec, strict=True)
        if bool(av) and math.isfinite(float(a))
    }

    def _key_map(df: pd.DataFrame, max_tau: int | None = None) -> dict[tuple[int, str, float, float, float], float]:
        sc = df[df["scorable"].to_numpy(dtype=bool)]
        out: dict[tuple[int, str, float, float, float], float] = {}
        for r in sc[["cycle_idx", "branch", "obs_time_s", "arrival_time_s", "evidence_time_s", "raw_score"]].itertuples(index=False):
            cid_i = int(r.cycle_idx)
            obs_f = float(r.obs_time_s)
            arr_f = float(r.arrival_time_s)
            ev_f = float(r.evidence_time_s)
            if max_tau is not None and cid_i in anch_map:
                lim = anch_map[cid_i] + float(max_tau) + 1e-9
                if obs_f > lim or arr_f > lim or ev_f > lim:
                    continue
            out[(cid_i, str(r.branch), round(obs_f, 6), round(arr_f, 6), round(ev_f, 6))] = float(r.raw_score)
        return out

    mismatches = 0
    details: list[dict[str, Any]] = []
    for k in cutoffs:
        trunc_in = eval_input.truncate_p4a(int(k))
        trunc_sc = model.score(trunc_in, fit_res)
        validate_per_time_scores_v3(trunc_sc, trunc_in, config)
        exp_m = _key_map(full_sc, max_tau=int(k))
        got_m = _key_map(trunc_sc, max_tau=None)
        k_diff = len(set(exp_m.keys()) ^ set(got_m.keys()))
        v_diff = sum(
            1
            for key in set(exp_m.keys()) & set(got_m.keys())
            if not math.isclose(exp_m[key], got_m[key], rel_tol=0.0, abs_tol=atol)
        )
        mismatches += k_diff + v_diff
        details.append({"cutoff_s": int(k), "key_diff": k_diff, "value_diff": v_diff})

    return {
        "config_id": config.config_id,
        "n_cycles": eval_input.n_cycles,
        "mismatches": int(mismatches),
        "passed": bool(mismatches == 0),
        "details": details,
    }


def verify_stranger_id_invariance(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    prior: SourcePriorV3 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    stranger_key: str = "STRANGER_UNSEEN_PRESS_999",
    seed: int = 42,
) -> dict[str, Any]:
    """Verify replacing state_key with an unseen machine ID leaves all decisions bit-for-bit identical."""
    res_orig = run_transfer_replay_v3(
        eval_input,
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        seed=seed,
    )
    anon_in = anonymize_transfer_input(eval_input, stranger_key)
    res_anon = run_transfer_replay_v3(
        anon_in,
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        seed=seed,
    )
    d1, d2 = res_orig.decisions, res_anon.decisions
    mismatches = int(
        np.sum(d1.scorable != d2.scorable)
        + np.sum(d1.ready != d2.ready)
        + np.sum(d1.alarm != d2.alarm)
        + int(not np.allclose(d1.max_score, d2.max_score, equal_nan=True))
        + int(not np.allclose(d1.thresholds, d2.thresholds, equal_nan=True))
        + int(not np.allclose(d1.first_alarm_evidence_time_s, d2.first_alarm_evidence_time_s, equal_nan=True))
    )
    return {
        "orig_key": eval_input.state_key,
        "stranger_key": stranger_key,
        "policy_id": policy_spec.policy_id,
        "mismatches": mismatches,
        "passed": bool(mismatches == 0),
    }


def verify_restart_resume_invariance(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    prior: SourcePriorV3 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    split_cycle_k: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify uninterrupted replay matches serialize/deserialize checkpoint resume at cycle k."""
    n = eval_input.n_cycles
    k = max(1, min(n - 1, n // 2 if split_cycle_k is None else int(split_cycle_k)))
    fit_res = scorer.fit(eval_input, scorer_cfg, seed=seed)

    full_res = run_transfer_replay_v3(
        eval_input,
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        fit_result=fit_res,
        seed=seed,
    )
    part1_in = eval_input.subset(np.arange(0, k, dtype=np.int64))
    part2_in = eval_input.subset(np.arange(k, n, dtype=np.int64))

    res1 = run_transfer_replay_v3(
        part1_in,
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        fit_result=fit_res,
        seed=seed,
    )
    # Round-trip strictly through JSON text to ensure zero hidden in-memory references.
    serialized_json = json.dumps(policy.serialize_state(res1.final_state), ensure_ascii=False)
    restored = policy.deserialize_state(json.loads(serialized_json))
    restored.prior = prior

    res2 = run_transfer_replay_v3(
        part2_in,
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        prior=prior,
        target_history=None,
        scenario=scenario,
        fit_result=fit_res,
        initial_state=restored,
        seed=seed,
    )

    df = full_res.decisions
    d1, d2 = res1.decisions, res2.decisions
    comb_sc = np.concatenate([d1.scorable, d2.scorable])
    comb_rd = np.concatenate([d1.ready, d2.ready])
    comb_al = np.concatenate([d1.alarm, d2.alarm])
    comb_thr = np.concatenate([d1.thresholds, d2.thresholds])
    comb_ev = np.concatenate([d1.first_alarm_evidence_time_s, d2.first_alarm_evidence_time_s])

    mismatches = int(
        np.sum(df.scorable != comb_sc)
        + np.sum(df.ready != comb_rd)
        + np.sum(df.alarm != comb_al)
        + int(not np.allclose(df.thresholds, comb_thr, equal_nan=True))
        + int(not np.allclose(df.first_alarm_evidence_time_s, comb_ev, equal_nan=True))
    )
    return {
        "policy_id": policy_spec.policy_id,
        "split_cycle_k": k,
        "n_cycles": n,
        "mismatches": mismatches,
        "passed": bool(mismatches == 0),
    }


def verify_interleaved_state_isolation(
    inputs_by_key: Mapping[str, TransferInputV3],
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    prior: SourcePriorV3 | None = None,
    scenario: str = "Z",
    seed: int = 42,
) -> dict[str, Any]:
    """Verify interleaving cycles across multiple state_keys matches isolated per-machine replay."""
    standalone: dict[str, TransferReplayResultV3] = {}
    score_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sk, inp in inputs_by_key.items():
        fit_r = scorer.fit(inp, scorer_cfg, seed=seed)
        standalone[sk] = run_transfer_replay_v3(
            inp, scorer, scorer_cfg, policy, policy_spec, prior=prior, scenario=scenario, fit_result=fit_r, seed=seed
        )
        score_cache[sk] = compute_whole_cycle_max_scores_v3(scorer.score(inp, fit_r), inp)

    # Interleave across keys in deterministic shuffled cross-machine order preserving within-key chronology.
    rng = np.random.default_rng(seed + 313)
    cursors = {sk: 0 for sk in inputs_by_key}
    limits = {sk: inp.n_cycles for sk, inp in inputs_by_key.items()}
    states = {
        sk: policy.init_target_state(sk, scorer_cfg.config_id, policy_spec, prior=prior, target_history=None, scenario=scenario)
        for sk in inputs_by_key
    }
    interleaved_thr: dict[str, list[float]] = {sk: [] for sk in inputs_by_key}
    interleaved_al: dict[str, list[bool]] = {sk: [] for sk in inputs_by_key}

    keys_list = list(inputs_by_key.keys())
    while True:
        active = [sk for sk in keys_list if cursors[sk] < limits[sk]]
        if not active:
            break
        sk = str(active[int(rng.integers(0, len(active)))])
        i = cursors[sk]
        cursors[sk] += 1
        inp = inputs_by_key[sk]
        dec_i = policy.get_threshold(states[sk])
        raw_max, raw_sc = score_cache[sk]
        sc_ok = bool(raw_sc[i] and math.isfinite(float(raw_max[i])))
        ready_i = bool(dec_i.ready and math.isfinite(float(dec_i.threshold)))
        eff_sc = bool(ready_i and sc_ok)
        al_i = bool(eff_sc and float(raw_max[i]) > float(dec_i.threshold))
        interleaved_thr[sk].append(float(dec_i.threshold))
        interleaved_al[sk].append(al_i)
        states[sk], _ = policy.update_after_cycle(
            states[sk],
            cycle_idx=int(inp.cycles["cycle_idx"].iat[i]),
            day=int(inp.cycles["day"].iat[i]),
            start_sec=float(inp.cycles["start_sec"].iat[i]),
            cycle_score=float(raw_max[i]),
            scorable=eff_sc,
            alarm=al_i,
            quality_valid=sc_ok,
        )

    mismatches = 0
    for sk, ref_res in standalone.items():
        got_thr = np.asarray(interleaved_thr[sk], dtype=np.float64)
        got_al = np.asarray(interleaved_al[sk], dtype=bool)
        if not np.allclose(ref_res.decisions.thresholds, got_thr, equal_nan=True):
            mismatches += 1
        mismatches += int(np.sum(ref_res.decisions.alarm != got_al))

    return {
        "policy_id": policy_spec.policy_id,
        "n_machines": len(inputs_by_key),
        "mismatches": int(mismatches),
        "passed": bool(mismatches == 0),
    }


def verify_future_batch_and_label_invariance(
    fx: TransferV3Fixture,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    prefix_cycles_k: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify deleting future cycles OR mutating/deleting labels leaves prefix decisions unchanged."""
    k = max(5, min(fx.eval_input.n_cycles - 1, int(prefix_cycles_k)))
    fit_res = scorer.fit(fx.fit_input, scorer_cfg, seed=seed)
    t_hist = TargetHistorySeedV3(
        fit_scores=fx.a_rt_fit_scores,
        cal_scores=fx.a_rt_cal_scores,
        fit_days=fx.fit_input.cycles["day"].to_numpy(dtype=np.int64),
        cal_days=fx.cal_input.cycles["day"].to_numpy(dtype=np.int64),
        fit_resolution_floor=estimate_measurement_resolution(fx.a_rt_fit_scores),
    )

    res_full = run_transfer_replay_v3(
        fx.eval_input, scorer, scorer_cfg, policy, policy_spec, target_history=t_hist, scenario="H", fit_result=fit_res, seed=seed
    )
    res_pref = run_transfer_replay_v3(
        fx.eval_input.truncate_before_cycle(k),
        scorer,
        scorer_cfg,
        policy,
        policy_spec,
        target_history=t_hist,
        scenario="H",
        fit_result=fit_res,
        seed=seed,
    )

    # Also build from telemetry with all labels deleted (y=0) and permuted.
    rng = np.random.default_rng(seed + 505)
    y_perm = fx.telemetry.y.copy()
    y_perm = rng.permutation(y_perm)
    tel_perm = MachineTelemetry(
        machine=fx.telemetry.machine,
        starts=fx.telemetry.starts,
        cycle_idx=fx.telemetry.cycle_idx,
        y=y_perm,
        days=fx.telemetry.days,
        dates=fx.telemetry.dates,
        pressure=fx.telemetry.pressure,
        temp=fx.telemetry.temp,
        temp_is_fresh=fx.telemetry.temp_is_fresh,
        valve=fx.telemetry.valve,
        valve_source=fx.telemetry.valve_source,
        temp_source_type=fx.telemetry.temp_source_type,
        epoch_sec=fx.telemetry.epoch_sec,
    )
    blind_perm, _ = split_telemetry_and_labels_v3(tel_perm, fx.state_key, fx.cfg)
    fref_perm = fit_transfer_reference_v3(blind_perm, fx.fit_mask, fx.cfg, state_key=fx.state_key)
    ev_perm = build_transfer_input_v3(
        blind_perm,
        fref_perm,
        fx.cfg,
        state_key=fx.state_key,
        cycle_mask=fx.eval_mask,
        split_role="eval",
        include_observations=True,
        late_arrival_offsets_by_cycle=fx.late_arrival_offsets_by_cycle,
        rel_start_arrival_delays_by_cycle=fx.rel_start_arrival_delays_by_cycle,
    )
    res_perm = run_transfer_replay_v3(
        ev_perm, scorer, scorer_cfg, policy, policy_spec, target_history=t_hist, scenario="H", fit_result=fit_res, seed=seed
    )

    df, dp, dperm = res_full.decisions, res_pref.decisions, res_perm.decisions
    future_diff = int(
        np.sum(df.scorable[:k] != dp.scorable)
        + np.sum(df.alarm[:k] != dp.alarm)
        + int(not np.allclose(df.thresholds[:k], dp.thresholds, equal_nan=True))
        + int(not np.allclose(df.max_score[:k], dp.max_score, equal_nan=True))
    )
    label_diff = int(
        np.sum(df.scorable != dperm.scorable)
        + np.sum(df.alarm != dperm.alarm)
        + int(not np.allclose(df.thresholds, dperm.thresholds, equal_nan=True))
        + int(not np.allclose(df.max_score, dperm.max_score, equal_nan=True))
    )
    return {
        "prefix_cycles_k": k,
        "future_batch_diff_n": future_diff,
        "label_mutation_diff_n": label_diff,
        "passed": bool(future_diff == 0 and label_diff == 0),
    }


def verify_zero_history_target_isolation(
    world: F1SyntheticWorldV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    policy_spec: AutoRefSpecV3,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify Scenario Z is 100% invariant to corrupting or deleting target's days 0..5."""
    prior = policy.fit_source_prior(world.source_summaries_a_rt, policy_spec)
    res_orig = run_transfer_replay_v3(
        world.target_z_input, scorer, scorer_cfg, policy, policy_spec, prior=prior, target_history=None, scenario="Z", seed=seed
    )

    # Corrupt target telemetry on days 0..5 completely and rebuild Scenario Z strictly from source prior.
    fx_tgt = world.fixtures[world.target_key]
    tel_cor = MachineTelemetry(
        machine=fx_tgt.blind_telemetry.machine,
        starts=fx_tgt.blind_telemetry.starts.copy(),
        cycle_idx=fx_tgt.blind_telemetry.cycle_idx.copy(),
        y=np.zeros_like(fx_tgt.blind_telemetry.y),
        days=fx_tgt.blind_telemetry.days.copy(),
        dates=fx_tgt.blind_telemetry.dates.copy(),
        pressure=fx_tgt.blind_telemetry.pressure.copy(),
        temp=fx_tgt.blind_telemetry.temp.copy(),
        temp_is_fresh=fx_tgt.blind_telemetry.temp_is_fresh.copy(),
        valve=fx_tgt.blind_telemetry.valve.copy() if fx_tgt.blind_telemetry.valve is not None else None,
        valve_source=fx_tgt.blind_telemetry.valve_source,
        temp_source_type=fx_tgt.blind_telemetry.temp_source_type,
        epoch_sec=fx_tgt.blind_telemetry.epoch_sec,
    )
    first_eval_pos = int(np.flatnonzero(fx_tgt.eval_mask)[0])
    cut_sec = max(0, int(tel_cor.starts[first_eval_pos]) - 150)
    tel_cor.temp[:cut_sec] = 180.0
    tel_cor.pressure[:cut_sec] = 2.0
    if tel_cor.valve is not None:
        tel_cor.valve[:cut_sec] = 95.0

    src_refs = [world.fixtures[sk].fit_ref for sk in world.source_keys]
    prior_fref = build_source_prior_fit_reference(
        src_refs,
        fx_tgt.state_key,
        temp_source_type=tel_cor.temp_source_type,
        valve_source=tel_cor.valve_source,
    )
    z_cor_in = build_transfer_input_v3(
        tel_cor,
        prior_fref,
        world.core_cfg,
        state_key=fx_tgt.state_key,
        cycle_mask=fx_tgt.eval_mask,
        split_role="target_eval_z_corrupted_hist",
        fold_id=1,
        include_observations=True,
        late_arrival_offsets_by_cycle=fx_tgt.late_arrival_offsets_by_cycle,
        rel_start_arrival_delays_by_cycle=fx_tgt.rel_start_arrival_delays_by_cycle,
    )
    res_cor = run_transfer_replay_v3(
        z_cor_in, scorer, scorer_cfg, policy, policy_spec, prior=prior, target_history=None, scenario="Z", seed=seed
    )
    d1, d2 = res_orig.decisions, res_cor.decisions
    mismatches = int(
        np.sum(d1.scorable != d2.scorable)
        + np.sum(d1.alarm != d2.alarm)
        + int(not np.allclose(d1.max_score, d2.max_score, equal_nan=True))
        + int(not np.allclose(d1.thresholds, d2.thresholds, equal_nan=True))
    )
    return {
        "policy_id": policy_spec.policy_id,
        "mismatches": mismatches,
        "passed": bool(mismatches == 0),
    }


def check_bcd_modules_available(transfer_cfg: Mapping[str, Any]) -> dict[str, bool]:
    """Lazily check whether Group B, C, and D modules are present for Step 2 integration."""
    mods = transfer_cfg.get("modules_v3", {})
    status: dict[str, bool] = {}
    for key, mod_name in mods.items():
        try:
            importlib.import_module(str(mod_name))
            status[str(key)] = True
        except ImportError:
            status[str(key)] = False
    return status


def run_contract_check_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run strictly synthetic F0/F1 contract checks and export synthetic truncated samples."""
    base_out = (
        output_dir
        if output_dir is not None
        else (root / str(transfer_cfg["outputs"]["experiments_dir"]))
    )
    contract_dir = base_out / str(transfer_cfg["outputs"].get("contract_subdir", "contract_check"))
    trunc_dir = base_out / str(transfer_cfg["outputs"].get("truncated_samples_subdir", "truncated_samples"))
    contract_dir.mkdir(parents=True, exist_ok=True)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    seed = int(transfer_cfg.get("seed", 42))
    cutoffs = [int(c) for c in transfer_cfg["f0_contract"]["prefix_cutoffs_s"]]

    # 1. Export strictly synthetic truncated samples (zero real data).
    trunc_manifest = export_synthetic_transfer_samples(trunc_dir, core_cfg, transfer_cfg, seed=seed)

    # 2. Scope & holdout hard-isolation audit.
    audit_rows: list[dict[str, Any]] = []

    def _check_blocked(label: str, fn: Any) -> None:
        blocked = False
        err_msg = ""
        try:
            fn()
        except (ValueError, PermissionError) as exc:
            blocked = True
            err_msg = str(exc)
        audit_rows.append(
            {
                "check": label,
                "scope": "f0_isolation",
                "mismatches": 0 if blocked else 1,
                "passed": blocked,
                "detail": err_msg[:120] if blocked else "UNEXPECTEDLY_ALLOWED",
            }
        )

    _check_blocked("disable_CU412", lambda: assert_v3_dev_scope_allowed(["CU412"], transfer_cfg))
    _check_blocked("disable_CUG02", lambda: assert_v3_dev_scope_allowed(["CUG02"], transfer_cfg))
    _check_blocked("block_CU410_in_dev", lambda: assert_v3_dev_scope_allowed(["CU410"], transfer_cfg))
    _check_blocked(
        "block_CU410_holdout_without_manifest",
        lambda: assert_holdout_gate_satisfied(contract_dir / "nonexistent_freeze_manifest.json", root),
    )

    # 3. Synthetic F0/F1 fixtures, prefix invariance, stranger ID, restart, isolation & zero-history checks.
    world = make_f1_synthetic_fold_fixture(seed=seed, core_cfg=core_cfg, transfer_cfg=transfer_cfg)
    fx_main = world.fixtures[world.target_key]
    rt_model = RealTimeRouteAModelV3(include_fresh_control=True, include_r30_control=True)
    rt_r20_cfg = rt_model.list_configs()[0]
    ref_policy = BaselineG1FixedPolicyV3()
    ref_spec = ref_policy.list_specs()[0]

    for c_spec in rt_model.list_configs():
        fit_r = rt_model.fit(fx_main.fit_input, c_spec, seed=seed)
        p_res = verify_transfer_prefix_invariance(rt_model, c_spec, fit_r, fx_main.eval_input, cutoffs=cutoffs)
        audit_rows.append(
            {
                "check": f"prefix_invariance_{c_spec.config_id}",
                "scope": "f0_causality",
                "mismatches": p_res["mismatches"],
                "passed": p_res["passed"],
                "detail": f"n_cycles={p_res['n_cycles']}",
            }
        )

    fb_res = verify_future_batch_and_label_invariance(
        fx_main, rt_model, rt_r20_cfg, ref_policy, ref_spec, prefix_cycles_k=30, seed=seed
    )
    audit_rows.append(
        {
            "check": "future_batch_and_label_invariance",
            "scope": "f0_isolation",
            "mismatches": fb_res["future_batch_diff_n"] + fb_res["label_mutation_diff_n"],
            "passed": fb_res["passed"],
            "detail": f"future_diff={fb_res['future_batch_diff_n']},label_diff={fb_res['label_mutation_diff_n']}",
        }
    )

    stranger_res = verify_stranger_id_invariance(
        world.target_h_input,
        rt_model,
        rt_r20_cfg,
        ref_policy,
        ref_spec,
        target_history=world.target_h_history,
        scenario="H",
        seed=seed,
    )
    audit_rows.append(
        {
            "check": "stranger_machine_id_invariance",
            "scope": "f0_unmanned",
            "mismatches": stranger_res["mismatches"],
            "passed": stranger_res["passed"],
            "detail": f"{stranger_res['orig_key']}->{stranger_res['stranger_key']}",
        }
    )

    restart_res = verify_restart_resume_invariance(
        world.target_h_input,
        rt_model,
        rt_r20_cfg,
        ref_policy,
        ref_spec,
        target_history=world.target_h_history,
        scenario="H",
        seed=seed,
    )
    audit_rows.append(
        {
            "check": "restart_resume_invariance",
            "scope": "f0_unmanned",
            "mismatches": restart_res["mismatches"],
            "passed": restart_res["passed"],
            "detail": f"split_k={restart_res['split_cycle_k']}/{restart_res['n_cycles']}",
        }
    )

    inter_res = verify_interleaved_state_isolation(
        {k: world.fixtures[k].eval_input for k in ("SYN_SRC1", "SYN_SRC2", "SYN_TGT")},
        rt_model,
        rt_r20_cfg,
        ref_policy,
        ref_spec,
        scenario="Z",
        seed=seed,
    )
    audit_rows.append(
        {
            "check": "interleaved_multi_machine_state_isolation",
            "scope": "f0_unmanned",
            "mismatches": inter_res["mismatches"],
            "passed": inter_res["passed"],
            "detail": f"n_machines={inter_res['n_machines']}",
        }
    )

    zh_res = verify_zero_history_target_isolation(
        world, rt_model, rt_r20_cfg, ref_policy, ref_spec, seed=seed
    )
    audit_rows.append(
        {
            "check": "f1_scenario_z_zero_target_history_isolation",
            "scope": "f1_splits",
            "mismatches": zh_res["mismatches"],
            "passed": zh_res["passed"],
            "detail": "corrupted_days_0_5_vs_clean",
        }
    )

    audit_df = pd.DataFrame(audit_rows)
    all_passed = bool(audit_df["passed"].all()) if not audit_df.empty else False
    bcd_status = check_bcd_modules_available(transfer_cfg)

    audit_df.to_csv(contract_dir / "contract_check_audit.csv", index=False, encoding="utf-8")
    (contract_dir / "new_machine_wiring_spec.json").write_text(
        json.dumps(list(NEW_MACHINE_WIRING_REQUIREMENTS), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    source_files = (
        "configs/transfer_v3.yaml",
        "configs/joint_core.yaml",
        "src/capsule_leak_pred/evaluation/transfer_v3.py",
        "scripts/transfer_v3.py",
    )
    manifest = {
        "mode": "check_contract",
        "interface_version_v3": INTERFACE_VERSION_V3,
        "interface_version_v2": INTERFACE_VERSION_V2,
        "synthetic_only": True,
        "contains_real_data": False,
        "git_head": _read_git_head_readonly(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "seed": seed,
        "source_sha256": {rel: _file_sha256(root / rel) for rel in source_files},
        "authorized_dev_machines": list(transfer_cfg["scope"]["dev_machines"]),
        "disabled_machines": list(transfer_cfg["scope"]["disabled_machines"]),
        "holdout_machine": str(transfer_cfg["scope"]["holdout_machine"]),
        "bcd_modules_available": bcd_status,
        "truncated_samples_manifest": trunc_manifest,
        "all_contract_checks_passed": all_passed,
    }
    (contract_dir / "contract_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "mode": "check_contract",
        "contract_dir": str(contract_dir),
        "truncated_samples_dir": str(trunc_dir),
        "truncated_manifest": trunc_manifest,
        "audit": audit_df,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Step 2 Integration: Fingerprinting, Dynamic B/C/D Loading, FPCA+A & F3/F4
# ---------------------------------------------------------------------------


TRACKED_V3_SOURCE_FILES: tuple[str, ...] = (
    "configs/transfer_v3.yaml",
    "configs/joint_core.yaml",
    "configs/auto_reference_v3.yaml",
    "configs/compensation_v3.yaml",
    "configs/onboarding_v3.yaml",
    "configs/joint_fpca.yaml",
    "src/capsule_leak_pred/evaluation/transfer_v3.py",
    "src/capsule_leak_pred/models/auto_reference_v3.py",
    "src/capsule_leak_pred/features/compensation_v3.py",
    "src/capsule_leak_pred/models/compensation_v3.py",
    "src/capsule_leak_pred/models/sequence_v3.py",
    "src/capsule_leak_pred/evaluation/onboarding_v3.py",
    "scripts/transfer_v3.py",
)

BASELINE_G1_T2_CONFIG = "A_rt_r20"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _hash_blind_telemetry_stream(tel: MachineTelemetry) -> str:
    """Hash anonymous numeric telemetry arrays strictly without reading labels or machine strings."""
    h = hashlib.sha256()
    h.update(f"n={len(tel.starts)}|len={len(tel.pressure)}".encode("utf-8"))
    for arr in (tel.starts, tel.cycle_idx, tel.days, tel.pressure, tel.temp, tel.temp_is_fresh):
        raw = np.ascontiguousarray(arr)
        h.update(str(raw.dtype).encode("utf-8"))
        h.update(hashlib.sha256(raw.tobytes()).digest())
    if tel.valve is not None:
        vraw = np.ascontiguousarray(tel.valve)
        h.update(b"valve1")
        h.update(hashlib.sha256(vraw.tobytes()).digest())
    else:
        h.update(b"valve0")
    return h.hexdigest()


def _hash_label_store(ls: LabelStoreV3) -> str:
    h = hashlib.sha256()
    for arr in (ls.cycle_idx, ls.start_sec, ls.y, ls.event_id, ls.is_first_tire):
        h.update(hashlib.sha256(np.ascontiguousarray(arr).tobytes()).digest())
    return h.hexdigest()


def compute_replay_fingerprint_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    blind_tel_by_machine: Mapping[str, MachineTelemetry] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compute code + config + blind input SHA-256 fingerprint for checkpoint invalidation."""
    use_seed = int(transfer_cfg.get("seed", 42) if seed is None else seed)
    source_hashes = {rel: _file_sha256(root / rel) for rel in TRACKED_V3_SOURCE_FILES}
    input_digests: dict[str, str] = {}
    if blind_tel_by_machine is not None:
        for mc in sorted(blind_tel_by_machine.keys()):
            input_digests[str(mc)] = _hash_blind_telemetry_stream(blind_tel_by_machine[mc])

    payload = {
        "interface_version_v3": INTERFACE_VERSION_V3,
        "seed": use_seed,
        "source_sha256": source_hashes,
        "transfer_cfg": json.loads(json.dumps(dict(transfer_cfg), default=str, sort_keys=True)),
        "core_cfg": json.loads(json.dumps(dict(core_cfg), default=str, sort_keys=True)),
        "input_digests": input_digests,
    }
    fp_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {
        "fingerprint_sha256": fp_sha,
        "seed": use_seed,
        "source_sha256": source_hashes,
        "input_digests": input_digests,
    }


def load_v3_bcd_modules(transfer_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Dynamically import frozen B, C, D modules via importlib (keeps top-level AST decoupled)."""
    mod_map = transfer_cfg.get("modules_v3", {})
    loaded: dict[str, Any] = {}
    for key in ("auto_reference_v3", "compensation_v3", "compensation_features_v3", "sequence_v3", "onboarding_v3"):
        mod_path = str(mod_map.get(key, "")).strip()
        if not mod_path:
            raise ValueError(f"Missing modules_v3 entry for {key!r}")
        loaded[key] = importlib.import_module(mod_path)
    return loaded


class FPCAR20FallbackScorerV3:
    """Causal D_temp_pc3_joint (FPCA) + fallback_A_r20 scorer standardized strictly on fit_input."""

    route: str = "D"

    def __init__(self, core_cfg: Mapping[str, Any]) -> None:
        from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model

        self._core_cfg = dict(core_cfg)
        self._fpca_model = make_fpca_model()
        self._v1_adapter = V1RouteAdapter(self._fpca_model, state_prefix="v3_fpca")

    def list_configs(self) -> list[RouteConfigSpec]:
        cfgs = list(self._v1_adapter.list_configs())
        cfgs.sort(key=lambda c: 0 if c.config_id == "D_temp_pc3_joint" else 1)
        return cfgs

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        tr_v2 = train_input.to_replay_input_v2(p4a_delayed_only=True)
        fpca_fit = self._v1_adapter.fit(tr_v2, config, seed=seed)
        raw_tr = self._v1_adapter.score(tr_v2, fpca_fit)
        fb_tr = resolve_causal_per_time_scores(raw_tr, tr_v2, config, allow_fallback=True)
        branch_scales = fit_branch_scalers(
            fb_tr,
            train_input.bundle,
            self._core_cfg,
            scale_mode="fit_branch_robust",
            extra_fallback_r20=True,
        )
        any_active = any(bool(bp.active) for bp in branch_scales.values())
        app = bool(fpca_fit.applicable or any_active)
        status = "ok" if fpca_fit.applicable else ("fallback_only" if any_active else "not_applicable")
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=app,
            status=status,
            reason=str(fpca_fit.reason if fpca_fit.applicable else f"fpca:{fpca_fit.reason}"),
            state={
                "fpca_fit": fpca_fit,
                "branch_scales": branch_scales,
                "fpca_applicable": bool(fpca_fit.applicable),
            },
            diagnostics={
                "fit_n": int(train_input.n_cycles),
                "fpca_applicable": bool(fpca_fit.applicable),
                "fpca_reason": str(fpca_fit.reason),
                "active_branches": sorted(k for k, bp in branch_scales.items() if bp.active),
            },
        )

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        state = fit_result.state if isinstance(fit_result.state, Mapping) else {}
        fpca_fit = state.get("fpca_fit")
        branch_scales = state.get("branch_scales", {})
        if fpca_fit is None or not isinstance(branch_scales, Mapping):
            return build_not_applicable_score_frame_v3(eval_input, fit_result.config, fit_result.reason)

        ev_v2 = eval_input.to_replay_input_v2(p4a_delayed_only=True)
        raw_v2 = self._v1_adapter.score(ev_v2, fpca_fit)
        fb_v2 = resolve_causal_per_time_scores(raw_v2, ev_v2, fit_result.config, allow_fallback=True)
        u_scores = compute_unified_scores_array_v2(fb_v2, branch_scales)
        v3_df = _upgrade_v2_scores_to_v3(fb_v2, eval_input, ref_mode="fit_branch_robust_z")
        if v3_df.empty:
            return v3_df

        orig_sc = v3_df["scorable"].to_numpy(dtype=bool)
        fin_u = np.isfinite(u_scores)
        new_sc = orig_sc & fin_u
        out_raw = np.where(new_sc, u_scores, np.nan).astype(np.float64)
        reasons = v3_df["reason"].fillna("").astype(str).to_numpy(dtype=object)
        dropped = orig_sc & (~new_sc)
        if np.any(dropped):
            for idx_d in np.flatnonzero(dropped):
                if not str(reasons[idx_d]).strip():
                    reasons[idx_d] = "branch_scaler_inactive"

        v3_df = v3_df.copy()
        v3_df["raw_score"] = out_raw
        v3_df["scorable"] = new_sc
        v3_df["reason"] = reasons
        fpca_app = int(bool(state.get("fpca_applicable", fpca_fit.applicable)))
        v3_df["ref_version"] = (
            f"{INTERFACE_VERSION_V3}|{fit_result.config.config_id}|fb=A_rt_r20|fpca_app={fpca_app}"
        )
        return v3_df


class _MemoizedScorerV3:
    """Thread-safe label-free scorer cache that only reuses identical curves or Z2 slice subsets."""

    def __init__(self, wrapped: CausalScorerV3) -> None:
        self._wrapped = wrapped
        self.route: str = str(wrapped.route)
        self._exact_cache: dict[tuple[Any, ...], pd.DataFrame] = {}
        self._z2_base_entries: dict[tuple[str, str, int], tuple[TransferInputV3, pd.DataFrame, set[int]]] = {}

    def register_exact(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
        scores_df: pd.DataFrame,
        *,
        allow_z2_slicing: bool = False,
    ) -> None:
        key = (
            id(eval_input.curves),
            eval_input.state_key,
            fit_result.config.config_id,
            id(fit_result),
            eval_input.rel_t0_cutoff,
            eval_input.cutoff_abs_time_s,
        )
        self._exact_cache[key] = scores_df
        if allow_z2_slicing and eval_input.rel_t0_cutoff is None and eval_input.cutoff_abs_time_s is None:
            base_cids = set(eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist())
            self._z2_base_entries[(eval_input.state_key, fit_result.config.config_id, id(fit_result))] = (
                eval_input,
                scores_df,
                base_cids,
            )

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._wrapped.list_configs()

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        return self._wrapped.fit(train_input, config, seed=seed)

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        key = (
            id(eval_input.curves),
            eval_input.state_key,
            fit_result.config.config_id,
            id(fit_result),
            eval_input.rel_t0_cutoff,
            eval_input.cutoff_abs_time_s,
        )
        hit = self._exact_cache.get(key)
        if hit is not None:
            return hit

        if (
            eval_input.split_role.startswith("target_eval_z2_")
            and eval_input.rel_t0_cutoff is None
            and eval_input.cutoff_abs_time_s is None
        ):
            z_entry = self._z2_base_entries.get((eval_input.state_key, fit_result.config.config_id, id(fit_result)))
            if z_entry is not None and eval_input.n_cycles > 0:
                base_in, base_df, base_cids = z_entry
                if (
                    eval_input.fit_ref is base_in.fit_ref
                    and not base_df.empty
                ):
                    sub_cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
                    if set(sub_cids.tolist()).issubset(base_cids):
                        sc_cids = base_df["cycle_idx"].to_numpy(dtype=np.int64)
                        return base_df.loc[np.isin(sc_cids, sub_cids)].reset_index(drop=True)

        return self._wrapped.score(eval_input, fit_result)


def _rt_lightweight_input(inp: TransferInputV3) -> TransferInputV3:
    """Drop non-delayed observation DataFrames for pure P4A/curve scorers without changing outputs."""
    obs = inp.observations
    if obs is None or obs.empty:
        return inp
    arr_t = obs["arrival_time_s"].to_numpy(dtype=np.float64)
    obs_t = obs["obs_time_s"].to_numpy(dtype=np.float64)
    if bool(np.any(np.abs(arr_t - obs_t) > 1e-6)):
        return inp
    return TransferInputV3(
        state_key=inp.state_key,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        bundle=inp.bundle,
        metadata=inp.metadata,
        observations=None,
        rel_t0_cutoff=inp.rel_t0_cutoff,
        cutoff_abs_time_s=inp.cutoff_abs_time_s,
    )


class _CompMemoizedScorerV3:
    """Cache HoldCompensationModelV3.score results across W0/W1-W3/W4 within one fold."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self.route: str = str(wrapped.route)
        self._cache: dict[tuple[Any, ...], pd.DataFrame] = {}

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._wrapped.list_configs()

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        return self._wrapped.fit(train_input, config, seed=seed)

    def audit_valve_channel(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> Any:
        return self._wrapped.audit_valve_channel(eval_input, fit_result)

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        key = (
            id(eval_input.curves),
            id(eval_input.observations),
            eval_input.state_key,
            fit_result.config.config_id,
            id(fit_result),
        )
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        df = self._wrapped.score(eval_input, fit_result)
        self._cache[key] = df
        return df


def _merge_two_phase_replay_results_v3(
    phase_a: TransferReplayResultV3,
    phase_b: TransferReplayResultV3 | None,
    switch_after_idx: int | None,
    combined_config_id: str,
) -> TransferReplayResultV3:
    """Concatenate causal Phase A (0..s) and Phase FPCA+A (s+1..N-1) at a cycle boundary."""
    if phase_b is None or switch_after_idx is None:
        return phase_a

    s = int(switch_after_idx)
    da = phase_a.decisions
    db = phase_b.decisions
    n = len(da.cycle_idx)
    k_a = s + 1
    if k_a + len(db.cycle_idx) != n:
        raise ValueError("Two-phase stitch length mismatch")

    dec = CycleDecisionV3(
        state_key=da.state_key,
        route=f"{da.route}+D",
        config_id=combined_config_id,
        policy_id=da.policy_id,
        scenario=da.scenario,
        cycle_idx=np.concatenate([da.cycle_idx[:k_a], db.cycle_idx]),
        start_sec=np.concatenate([da.start_sec[:k_a], db.start_sec]),
        day=np.concatenate([da.day[:k_a], db.day]),
        scorable=np.concatenate([da.scorable[:k_a], db.scorable]),
        ready=np.concatenate([da.ready[:k_a], db.ready]),
        alarm=np.concatenate([da.alarm[:k_a], db.alarm]),
        decision_status=np.concatenate([da.decision_status[:k_a], db.decision_status]).astype(object),
        max_score=np.concatenate([da.max_score[:k_a], db.max_score]),
        thresholds=np.concatenate([da.thresholds[:k_a], db.thresholds]),
        first_alarm_rel_t0_s=np.concatenate([da.first_alarm_rel_t0_s[:k_a], db.first_alarm_rel_t0_s]),
        first_alarm_obs_time_s=np.concatenate([da.first_alarm_obs_time_s[:k_a], db.first_alarm_obs_time_s]),
        first_alarm_arrival_time_s=np.concatenate([da.first_alarm_arrival_time_s[:k_a], db.first_alarm_arrival_time_s]),
        first_alarm_evidence_time_s=np.concatenate([da.first_alarm_evidence_time_s[:k_a], db.first_alarm_evidence_time_s]),
        first_alarm_stage=np.concatenate([da.first_alarm_stage[:k_a], db.first_alarm_stage]).astype(object),
        first_alarm_branch=np.concatenate([da.first_alarm_branch[:k_a], db.first_alarm_branch]).astype(object),
        trigger_source=np.concatenate([da.trigger_source[:k_a], db.trigger_source]).astype(object),
        fallback_used=np.concatenate([da.fallback_used[:k_a], db.fallback_used]),
        unscorable_reason=np.concatenate([da.unscorable_reason[:k_a], db.unscorable_reason]).astype(object),
        ref_modes=np.concatenate([da.ref_modes[:k_a], db.ref_modes]).astype(object),
        ref_versions=np.concatenate([da.ref_versions[:k_a], db.ref_versions]).astype(object),
    )

    keep_a_cids = set(da.cycle_idx[:k_a].tolist())
    keep_b_cids = set(db.cycle_idx.tolist())
    sc_a = phase_a.eval_scores[phase_a.eval_scores["cycle_idx"].isin(keep_a_cids)]
    sc_b = phase_b.eval_scores[phase_b.eval_scores["cycle_idx"].isin(keep_b_cids)]
    comb_sc = pd.concat([sc_a, sc_b], ignore_index=True)

    tl_a = phase_a.threshold_timeline.iloc[:k_a].copy()
    tl_b = phase_b.threshold_timeline.copy()
    if not tl_b.empty:
        tl_b["cycle_seq"] = np.arange(k_a + 1, n + 1, dtype=np.int64)
        if "switched_between_cycles" in tl_b.columns:
            tl_b.iloc[0, tl_b.columns.get_loc("switched_between_cycles")] = True
    comb_tl = pd.concat([tl_a, tl_b], ignore_index=True)

    return TransferReplayResultV3(
        decisions=dec,
        eval_scores=comb_sc,
        threshold_timeline=comb_tl,
        final_state=phase_b.final_state,
        prediction_sha256=_hash_cycle_decisions_v3(dec),
    )


def _run_g3_fpca_with_a_fallback_z_v3(
    eval_input: TransferInputV3,
    a_scorer: CausalScorerV3,
    a_cfg: RouteConfigSpec,
    fpca_scorer: FPCAR20FallbackScorerV3,
    fpca_cfg: RouteConfigSpec,
    policy: AutoReferencePolicyV3,
    g3_spec: AutoRefSpecV3,
    g1_t2_spec: AutoRefSpecV3,
    build_hist_fn: Any,
    *,
    prior_a: SourcePriorV3 | None,
    a_fit_result: RouteFitResult,
    scenario: str = "Z",
    seed: int = 42,
) -> tuple[TransferReplayResultV3, dict[str, Any]]:
    """Causal two-phase G3 + FPCA+A runner: runs A under G3 until local FPCA fit+cal are ready."""
    phase_a = run_transfer_replay_v3(
        eval_input,
        a_scorer,
        a_cfg,
        policy,
        g3_spec,
        prior=prior_a,
        target_history=None,
        scenario=scenario,
        fit_result=a_fit_result,
        seed=seed,
    )
    n = eval_input.n_cycles
    meta_out: dict[str, Any] = {
        "fpca_activated": False,
        "switch_after_cycle_idx": -1,
        "switch_cycle_seq": -1,
        "local_fit_days_req": int(g3_spec.local_fit_complete_days),
        "fpca_applicable": False,
        "local_fpca_cal_n": 0,
        "reason": "local_fit_or_cal_incomplete",
    }
    if n < 5:
        return phase_a, meta_out

    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    da = phase_a.decisions
    fit_days_req = max(1, int(g3_spec.local_fit_complete_days))
    min_cal_n = max(1, int(g3_spec.min_cal_rank_n))

    # Determine earliest strictly past boundary where fit_days_req full production days completed.
    uniq_days_seen: list[int] = []
    fit_end_idx = -1
    for i in range(n):
        d_i = int(days[i])
        if not uniq_days_seen or d_i != uniq_days_seen[-1]:
            if len(uniq_days_seen) >= fit_days_req:
                fit_end_idx = i - 1
                break
            uniq_days_seen.append(d_i)

    if fit_end_idx < 0 or fit_end_idx >= n - 2:
        meta_out["reason"] = "insufficient_completed_fit_days"
        return phase_a, meta_out

    # Fit local FPCA strictly on unlabeled non-alarm scorable cycles within days 0..fit_end_idx.
    clean_fit_mask = np.zeros(n, dtype=bool)
    clean_fit_mask[: fit_end_idx + 1] = da.scorable[: fit_end_idx + 1] & (~da.alarm[: fit_end_idx + 1])
    if int(np.sum(clean_fit_mask)) < 5:
        clean_fit_mask[: fit_end_idx + 1] = da.scorable[: fit_end_idx + 1]
    if int(np.sum(clean_fit_mask)) < 5:
        meta_out["reason"] = "insufficient_clean_fit_cycles"
        return phase_a, meta_out

    local_fit_in = eval_input.subset(np.flatnonzero(clean_fit_mask), split_role="z_local_fpca_fit")
    fpca_fit = fpca_scorer.fit(local_fit_in, fpca_cfg, seed=seed)
    meta_out["fpca_applicable"] = bool(fpca_fit.diagnostics.get("fpca_applicable", fpca_fit.applicable))
    if not bool(fpca_fit.diagnostics.get("fpca_applicable", False)):
        meta_out["reason"] = f"local_fpca_not_applicable:{fpca_fit.reason}"
        return phase_a, meta_out

    # Accumulate clean scorable FPCA+A calibration cycles strictly after fit_end_idx before switching.
    post_fit_end = eval_input.subset(np.arange(fit_end_idx + 1, n, dtype=np.int64), split_role="z_local_fpca_post_fit")
    post_scores = fpca_scorer.score(post_fit_end, fpca_fit)
    post_max, post_sc = compute_whole_cycle_max_scores_v3(post_scores, post_fit_end)

    cal_valid = np.zeros(len(post_max), dtype=bool)
    cal_accum = 0
    rel_switch_idx = -1
    for j in range(len(post_max)):
        g_pos = fit_end_idx + 1 + j
        is_clean = bool(post_sc[j] and math.isfinite(float(post_max[j])) and (~da.alarm[g_pos]))
        if is_clean:
            cal_valid[j] = True
            cal_accum += 1
        if cal_accum >= min_cal_n and g_pos < n - 1:
            # Also wait until A's local_fit_complete_days boundary reached if min_cal_n satisfied.
            rel_switch_idx = j
            break

    meta_out["local_fpca_cal_n"] = int(cal_accum)
    if rel_switch_idx < 0:
        meta_out["reason"] = f"insufficient_local_fpca_cal_n:{cal_accum}<{min_cal_n}"
        return phase_a, meta_out

    switch_idx = fit_end_idx + 1 + rel_switch_idx
    cal_pos_global = (fit_end_idx + 1) + np.flatnonzero(cal_valid[: rel_switch_idx + 1])
    local_cal_in = eval_input.subset(cal_pos_global, split_role="z_local_fpca_cal")

    min_res = float(g1_t2_spec.params.get("resolution_min_floor", 0.05))
    t_hist = build_hist_fn(local_fit_in, local_cal_in, fpca_scorer, fpca_cfg, min_resolution_floor=min_res, seed=seed)
    rem_in = eval_input.subset(np.arange(switch_idx + 1, n, dtype=np.int64), split_role=f"{eval_input.split_role}_fpca_active")
    phase_b = run_transfer_replay_v3(
        rem_in,
        fpca_scorer,
        fpca_cfg,
        policy,
        g1_t2_spec,
        prior=None,
        target_history=t_hist,
        scenario="H",
        fit_result=fpca_fit,
        seed=seed,
    )
    merged = _merge_two_phase_replay_results_v3(
        phase_a,
        phase_b,
        switch_idx,
        combined_config_id=f"{fpca_cfg.config_id}_with_A_startup",
    )
    meta_out["fpca_activated"] = True
    meta_out["switch_after_cycle_idx"] = int(da.cycle_idx[switch_idx])
    meta_out["switch_cycle_seq"] = int(switch_idx + 1)
    meta_out["reason"] = "ok"
    return merged, meta_out


def _freeze_decisions_to_frame(
    records: Sequence[tuple[int, str, str, str, str, str, CycleDecisionV3]],
) -> pd.DataFrame:
    """Serialize frozen CycleDecisionV3 objects to a label-free parquet-ready DataFrame."""
    parts: list[pd.DataFrame] = []
    for fold_id, mc_anon, scenario, policy_id, config_id, branch_mode, dec in records:
        if len(dec.cycle_idx) == 0:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "fold_id": np.full(len(dec.cycle_idx), int(fold_id), dtype=np.int64),
                    "state_key": np.full(len(dec.cycle_idx), str(mc_anon), dtype=object),
                    "scenario": np.full(len(dec.cycle_idx), str(scenario), dtype=object),
                    "policy_id": np.full(len(dec.cycle_idx), str(policy_id), dtype=object),
                    "config_id": np.full(len(dec.cycle_idx), str(config_id), dtype=object),
                    "branch_mode": np.full(len(dec.cycle_idx), str(branch_mode), dtype=object),
                    "cycle_idx": dec.cycle_idx.astype(np.int64),
                    "start_sec": dec.start_sec.astype(np.int64),
                    "day": dec.day.astype(np.int64),
                    "scorable": dec.scorable.astype(bool),
                    "ready": dec.ready.astype(bool),
                    "alarm": dec.alarm.astype(bool),
                    "decision_status": dec.decision_status.astype(object),
                    "max_score": dec.max_score.astype(np.float64),
                    "threshold": dec.thresholds.astype(np.float64),
                    "first_alarm_rel_t0_s": dec.first_alarm_rel_t0_s.astype(np.float64),
                    "first_alarm_evidence_time_s": dec.first_alarm_evidence_time_s.astype(np.float64),
                    "trigger_source": dec.trigger_source.astype(object),
                    "ref_mode": dec.ref_modes.astype(object),
                    "ref_version": dec.ref_versions.astype(object),
                }
            )
        )
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _compute_common_interval_comparison(
    cand_dec: CycleDecisionV3,
    ref_dec: CycleDecisionV3,
    label_store: LabelStoreV3,
    cycles_df: pd.DataFrame,
    transfer_cfg: Mapping[str, Any],
    *,
    window_label: str,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Compare cand_dec vs ref_dec strictly on shared ready cycles (never replaces full window)."""
    if len(cand_dec.cycle_idx) != len(ref_dec.cycle_idx) or len(cand_dec.cycle_idx) == 0:
        return None
    both_ready = cand_dec.ready & ref_dec.ready
    pos = np.flatnonzero(both_ready)
    if pos.size == 0:
        return None

    def _sub_dec(d: CycleDecisionV3) -> CycleDecisionV3:
        return CycleDecisionV3(
            state_key=d.state_key,
            route=d.route,
            config_id=d.config_id,
            policy_id=d.policy_id,
            scenario=d.scenario,
            cycle_idx=d.cycle_idx[pos],
            start_sec=d.start_sec[pos],
            day=d.day[pos],
            scorable=d.scorable[pos],
            ready=d.ready[pos],
            alarm=d.alarm[pos],
            decision_status=d.decision_status[pos],
            max_score=d.max_score[pos],
            thresholds=d.thresholds[pos],
            first_alarm_rel_t0_s=d.first_alarm_rel_t0_s[pos],
            first_alarm_obs_time_s=d.first_alarm_obs_time_s[pos],
            first_alarm_arrival_time_s=d.first_alarm_arrival_time_s[pos],
            first_alarm_evidence_time_s=d.first_alarm_evidence_time_s[pos],
            first_alarm_stage=d.first_alarm_stage[pos],
            first_alarm_branch=d.first_alarm_branch[pos],
            trigger_source=d.trigger_source[pos],
            fallback_used=d.fallback_used[pos],
            unscorable_reason=d.unscorable_reason[pos],
            ref_modes=d.ref_modes[pos],
            ref_versions=d.ref_versions[pos],
        )

    sub_cyc = cycles_df.iloc[pos].reset_index(drop=True)
    c_eval = evaluate_transfer_decisions_v3(_sub_dec(cand_dec), label_store, sub_cyc, transfer_cfg, ref_decisions=_sub_dec(ref_dec), seed=seed)
    row = dict(c_eval["summary"])
    row["eval_window"] = window_label
    return row


_MISSING_TEXT_TOKENS_V3: frozenset[str] = frozenset({"", "nan", "none", "<na>", "null"})


def _normalize_event_ids_str_v3(val: Any) -> str:
    """Normalize event-ID list cell from memory or CSV into clean comma-separated IDs."""
    if val is None:
        return ""
    try:
        if bool(pd.isna(val)):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return ""
        return str(int(fv)) if fv.is_integer() else str(fv)
    tokens: list[str] = []
    for raw_tok in str(val).split(","):
        tok = raw_tok.strip()
        if tok.lower() in _MISSING_TEXT_TOKENS_V3:
            continue
        tokens.append(tok)
    return ",".join(tokens)


def _parse_event_ids_v3(val: Any) -> list[str]:
    """Parse scalar event-ID list cell into non-empty token IDs (ignoring NaN/None/empty)."""
    norm = _normalize_event_ids_str_v3(val)
    return norm.split(",") if norm else []


def _parse_bool_flag_v3(val: Any) -> bool | None:
    """Safely parse optional bool/string flag read from CSV without treating 'False' as True."""
    if val is None:
        return None
    try:
        if bool(pd.isna(val)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return None
        return bool(int(fv))
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _pool_machine_summary_rows_v3(
    rows: Sequence[Mapping[str, Any]],
    transfer_cfg: Mapping[str, Any],
    *,
    label: str = "POOLED_DEV",
) -> dict[str, Any]:
    """Pool post-hoc summary metrics across authorized dev machines."""
    ev_cfg = transfer_cfg["f3_evaluation"]
    z_val = float(ev_cfg["wilson_z"])
    target_fp = float(ev_cfg["target_fp_per_1000"])

    valid_rows = [dict(r) for r in rows]
    first_hit = sum(int(r.get("first_hit", 0)) for r in valid_rows)
    first_tires = sum(int(r.get("first_tires", 0)) for r in valid_rows)
    first_missed_wait = sum(int(r.get("first_missed_waiting", 0)) for r in valid_rows)
    first_missed_unsc = sum(int(r.get("first_missed_unscorable", 0)) for r in valid_rows)
    events_hit = sum(int(r.get("events_hit", 0)) for r in valid_rows)
    events = sum(int(r.get("events", 0)) for r in valid_rows)
    detected = sum(int(r.get("detected", 0)) for r in valid_rows)
    positive = sum(int(r.get("positive", 0)) for r in valid_rows)
    cross_sub = sum(int(r.get("cross_boundary_subseq_tires", 0)) for r in valid_rows)
    cross_hit = sum(int(r.get("cross_boundary_subseq_hit", 0)) for r in valid_rows)
    eval_cycles = sum(int(r.get("eval_cycles", 0)) for r in valid_rows)
    fp = sum(int(r.get("fp", 0)) for r in valid_rows)
    norm_sc = sum(int(r.get("norm_scorable", 0)) for r in valid_rows)
    norm_tot = sum(int(r.get("norm_total", 0)) for r in valid_rows)
    norm_wait = sum(int(r.get("norm_waiting", 0)) for r in valid_rows)
    norm_unsc = sum(int(r.get("norm_unscorable", 0)) for r in valid_rows)
    o_hit = sum(int(r.get("o_hit", 0)) for r in valid_rows)
    o_tot = sum(int(r.get("o_total", 0)) for r in valid_rows)
    cont_fp = sum(int(r.get("cont_fp", 0)) for r in valid_rows)
    cont_sc = sum(int(r.get("cont_scorable", 0)) for r in valid_rows)
    rest_fp = sum(int(r.get("restart_fp", 0)) for r in valid_rows)
    rest_sc = sum(int(r.get("restart_scorable", 0)) for r in valid_rows)
    common_sc_n = sum(int(r.get("common_scorable_norm_n", 0)) for r in valid_rows)
    common_sc_fp = sum(int(r.get("common_scorable_fp", 0)) for r in valid_rows if int(r.get("common_scorable_fp", -1)) >= 0)
    common_sc_ref_fp = sum(int(r.get("common_scorable_ref_fp", 0)) for r in valid_rows if int(r.get("common_scorable_ref_fp", -1)) >= 0)

    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    fp_lo, fp_hi = wilson_ci(fp, norm_sc, z_val)
    fh_lo, fh_hi = wilson_ci(first_hit, first_tires, z_val)

    paired_meds = [float(r["median_earlier_vs_ref_s"]) for r in valid_rows if math.isfinite(float(r.get("median_earlier_vs_ref_s", float("nan"))))]
    worst_regs = [float(r["worst_regression_vs_ref_s"]) for r in valid_rows if math.isfinite(float(r.get("worst_regression_vs_ref_s", float("nan"))))]

    first_row = valid_rows[0] if valid_rows else {}
    every_mc_fp = bool(valid_rows) and all(bool(r.get("meets_fp_budget", False)) for r in valid_rows)

    return {
        "fold_id": 0,
        "machine": label,
        "state_key": label,
        "policy_id": str(first_row.get("policy_id", "")),
        "config_id": str(first_row.get("config_id", "")),
        "scenario": str(first_row.get("scenario", "")),
        "branch_mode": str(first_row.get("branch_mode", "")),
        "eval_window": str(first_row.get("eval_window", "FULL_ONBOARDING")),
        "onboarding_start_day": int(first_row.get("onboarding_start_day", -1)),
        "eval_cycles": eval_cycles,
        "first_hit": first_hit,
        "first_tires": first_tires,
        "first_hit_ci_lo": round(fh_lo, 4) if math.isfinite(fh_lo) else float("nan"),
        "first_hit_ci_hi": round(fh_hi, 4) if math.isfinite(fh_hi) else float("nan"),
        "first_missed_waiting": first_missed_wait,
        "first_missed_unscorable": first_missed_unsc,
        "detection_status": "unknown_no_events" if first_tires == 0 else "evaluated",
        "events_hit": events_hit,
        "events": events,
        "detected": detected,
        "positive": positive,
        "cross_boundary_subseq_tires": cross_sub,
        "cross_boundary_subseq_hit": cross_hit,
        "fp": fp,
        "norm_scorable": norm_sc,
        "norm_total": norm_tot,
        "norm_waiting": norm_wait,
        "norm_unscorable": norm_unsc,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_lo_per_1000": round(1000.0 * fp_lo, 4) if math.isfinite(fp_lo) else float("nan"),
        "fp_ci_hi_per_1000": round(1000.0 * fp_hi, 4) if math.isfinite(fp_hi) else float("nan"),
        "meets_fp_budget": bool(norm_sc > 0 and math.isfinite(fp_rate) and fp_rate <= target_fp and every_mc_fp),
        "every_machine_meets_fp_budget": every_mc_fp,
        "o_hit": o_hit,
        "o_total": o_tot,
        "cont_fp": cont_fp,
        "cont_scorable": cont_sc,
        "restart_fp": rest_fp,
        "restart_scorable": rest_sc,
        "first_ready_cycle_seq": max((int(r.get("first_ready_cycle_seq", -1)) for r in valid_rows), default=-1),
        "first_scorable_cycle_seq": max((int(r.get("first_scorable_cycle_seq", -1)) for r in valid_rows), default=-1),
        "paired_first_hit_n": sum(int(r.get("paired_first_hit_n", 0)) for r in valid_rows),
        "median_earlier_vs_ref_s": round(float(np.median(paired_meds)), 4) if paired_meds else float("nan"),
        "worst_regression_vs_ref_s": round(float(np.min(worst_regs)), 4) if worst_regs else float("nan"),
        "gained_first_event_ids": f"n={sum(len(_parse_event_ids_v3(r.get('gained_first_event_ids', ''))) for r in valid_rows)}",
        "lost_first_event_ids": f"n={sum(len(_parse_event_ids_v3(r.get('lost_first_event_ids', ''))) for r in valid_rows)}",
        "lost_first_count": sum(len(_parse_event_ids_v3(r.get("lost_first_event_ids", ""))) for r in valid_rows),
        "gained_first_count": sum(len(_parse_event_ids_v3(r.get("gained_first_event_ids", ""))) for r in valid_rows),
        "common_scorable_norm_n": common_sc_n,
        "common_scorable_fp": common_sc_fp,
        "common_scorable_ref_fp": common_sc_ref_fp,
    }


def _summarize_w0_posthoc_diag(
    machine: str,
    audit_obj: Any,
    diag_thr_df: pd.DataFrame,
    cal_info: Mapping[str, Any],
    label_store: LabelStoreV3,
    eval_cycles_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Aggregate W0 post-hoc diagnostics for positive clusters vs top-13 normal ref cycles."""
    rows: list[dict[str, Any]] = []
    base_meta = {
        "machine": machine,
        "stage_family": "W0_diag",
        "scenario": "H",
        "policy_id": "G1_local_T2",
        "config_id": "W1_valve_peak",
        "branch_mode": "w0_posthoc_diagnostic_only",
        "semantic_classification": str(audit_obj.semantic_classification),
        "valve_present": bool(audit_obj.valve_present),
        "valve_active": bool(audit_obj.valve_active),
        "value_min": float(audit_obj.value_min) if math.isfinite(float(audit_obj.value_min)) else float("nan"),
        "value_max": float(audit_obj.value_max) if math.isfinite(float(audit_obj.value_max)) else float("nan"),
        "value_std": float(audit_obj.value_std) if math.isfinite(float(audit_obj.value_std)) else float("nan"),
        "fresh_rate_hold": float(audit_obj.fresh_rate_hold) if math.isfinite(float(audit_obj.fresh_rate_hold)) else float("nan"),
        "n_actions_total": int(audit_obj.n_actions_total),
        "median_valid_duration_s": float(audit_obj.median_valid_duration_s) if math.isfinite(float(audit_obj.median_valid_duration_s)) else float("nan"),
        "threshold": float(cal_info.get("threshold", float("nan"))),
        "cal_scorable_n": int(cal_info.get("cal_scorable_n", 0)),
        "cal_rank_sufficient": bool(cal_info.get("rank_sufficient", False)),
        "notes": str(audit_obj.notes),
    }
    if diag_thr_df.empty:
        rows.append({**base_meta, "w0_group": "channel_audit_empty", "n_cycles_in_group": 0})
        return rows

    aligned = label_store.align_to_cycles(eval_cycles_df)
    df = diag_thr_df.copy().reset_index(drop=True)
    df["y"] = aligned.y[: len(df)]
    df["event_id"] = aligned.event_id[: len(df)]
    df["is_first_tire"] = aligned.is_first_tire[: len(df)]

    sc_norm = df[(df["y"] == 0) & df["scorable"] & np.isfinite(df["w1_peak_score"])].copy()
    sc_norm_sorted = sc_norm.sort_values("w1_peak_score", ascending=False)
    top13 = sc_norm_sorted.head(13)
    top13_min_score = float(top13["w1_peak_score"].min()) if not top13.empty else float("inf")

    def _agg_group(gname: str, sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {**base_meta, "w0_group": gname, "n_cycles_in_group": 0}
        wvals = sub["w1_peak_score"].to_numpy(dtype=np.float64)
        fin_w = wvals[np.isfinite(wvals)]
        dists = sub["distance_below_threshold"].to_numpy(dtype=np.float64)
        fin_d = dists[np.isfinite(dists)]
        stages = sub["peak_stage"].fillna("").astype(str).value_counts().to_dict()
        return {
            **base_meta,
            "w0_group": gname,
            "n_cycles_in_group": int(len(sub)),
            "scorable_in_group": int(np.sum(sub["scorable"].to_numpy(dtype=bool))),
            "w1_peak_min": round(float(np.min(fin_w)), 4) if fin_w.size else float("nan"),
            "w1_peak_median": round(float(np.median(fin_w)), 4) if fin_w.size else float("nan"),
            "w1_peak_max": round(float(np.max(fin_w)), 4) if fin_w.size else float("nan"),
            "dist_below_thr_min": round(float(np.min(fin_d)), 4) if fin_d.size else float("nan"),
            "dist_below_thr_median": round(float(np.median(fin_d)), 4) if fin_d.size else float("nan"),
            "single_point_spike_n": int(np.sum(sub["is_single_point"].to_numpy(dtype=bool))),
            "valve_fresh_at_peak_n": int(np.sum(sub["valve_fresh_at_peak"].to_numpy(dtype=bool))),
            "pressure_fresh_at_peak_n": int(np.sum(sub["pressure_fresh_at_peak"].to_numpy(dtype=bool))),
            "pressure_valid_at_peak_n": int(np.sum(sub["pressure_valid_at_peak"].to_numpy(dtype=bool))),
            "above_top13_ref_floor_n": int(np.sum(np.isfinite(wvals) & (wvals >= top13_min_score))) if math.isfinite(top13_min_score) else 0,
            "dominant_stages": json.dumps(stages, sort_keys=True),
        }

    rows.append(_agg_group("top13_normal_ref", top13))
    if len(sc_norm_sorted) > 13:
        mid_start = len(sc_norm_sorted) // 2
        low_ctrl = sc_norm_sorted.iloc[mid_start : mid_start + 13]
        rows.append(_agg_group("matched_low_score_normal_ctrl", low_ctrl))
    pos_sub = df[df["y"] == 1]
    if not pos_sub.empty:
        rows.append(_agg_group("positive_event_tires_all", pos_sub))
        # Aggregate largest multi-tire leak cluster (if any >=2 tires) without printing per-tire IDs.
        ev_counts = pos_sub[pos_sub["event_id"] > 0]["event_id"].value_counts()
        if not ev_counts.empty:
            top_ev = int(ev_counts.index[0])
            top_cluster = pos_sub[pos_sub["event_id"] == top_ev].head(4)
            rows.append(_agg_group(f"largest_cluster_head4_n={len(top_cluster)}", top_cluster))
    return rows


def _run_fold_label_blind_v3(
    fold: F1FoldSpec,
    blind_by_mc: Mapping[str, MachineTelemetry],
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    bcd_mods: Mapping[str, Any],
    *,
    run_capacity: bool,
    seed: int,
) -> dict[str, Any]:
    """Execute one F1 outer fold strictly label-blind across H, Z, Z2, G0-G3, W0-W4."""
    target_mc = fold.target_machine
    state_key_map = {
        fold.source_machines[0]: f"F{fold.fold_id}_SRC1",
        fold.source_machines[1]: f"F{fold.fold_id}_SRC2",
        target_mc: f"F{fold.fold_id}_TGT",
    }
    tgt_skey = state_key_map[target_mc]

    split_h = build_f1_scenario_splits(
        fold, blind_by_mc, core_cfg, transfer_cfg, scenario="H", state_key_map=state_key_map, include_observations=True
    )
    split_z = build_f1_scenario_splits(
        fold, blind_by_mc, core_cfg, transfer_cfg, scenario="Z", state_key_map=state_key_map, include_observations=True
    )

    mod_b = bcd_mods["auto_reference_v3"]
    mod_c = bcd_mods["compensation_v3"]
    mod_seq = bcd_mods["sequence_v3"]
    mod_onb = bcd_mods["onboarding_v3"]

    ref_policy = mod_b.make_auto_reference_policy(ROOT_AUTO_REF_CFG if "ROOT_AUTO_REF_CFG" in globals() else None)
    g_specs = ref_policy.list_specs()
    spec_by_id = {sp.policy_id: sp for sp in g_specs}

    rt_model_raw = RealTimeRouteAModelV3(include_fresh_control=True, include_r30_control=True)
    rt_configs = {c.config_id: c for c in rt_model_raw.list_configs()}
    cfg_a_r20 = rt_configs["A_rt_r20"]

    fpca_raw = FPCAR20FallbackScorerV3(core_cfg)
    fpca_cfg = next(c for c in fpca_raw.list_configs() if c.config_id == str(transfer_cfg["f3_evaluation"].get("fpca_config_id", "D_temp_pc3_joint")))

    min_res_floor = float(transfer_cfg["f0_contract"].get("resolution_min_floor", 0.05))
    first_src_key = next(iter(split_z.source_fit_inputs.keys()))

    # Use observation-free shallow copies whenever arrival_time == obs_time so RT/B/D avoid 1M-row copies.
    h_fit_rt = _rt_lightweight_input(split_h.target_fit_input)
    h_cal_rt = _rt_lightweight_input(split_h.target_cal_input)
    h_eval_rt = _rt_lightweight_input(split_h.target_eval_input)
    z_eval_rt = _rt_lightweight_input(split_z.target_eval_input)
    src_fit_rt = {k: _rt_lightweight_input(v) for k, v in split_z.source_fit_inputs.items()}
    src_cal_rt = {k: _rt_lightweight_input(v) for k, v in split_z.source_cal_inputs.items()}

    a_fit_src = rt_model_raw.fit(src_fit_rt[first_src_key], cfg_a_r20, seed=seed)
    a_fit_h = rt_model_raw.fit(h_fit_rt, cfg_a_r20, seed=seed)

    # Pre-score A_rt_r20 once per eval stream for leak-free memoization across G0-G3 and Z2.
    a_eval_h_scores = rt_model_raw.score(h_eval_rt, a_fit_h)
    a_eval_z_scores = rt_model_raw.score(z_eval_rt, a_fit_src)
    rt_memo = _MemoizedScorerV3(rt_model_raw)
    rt_memo.register_exact(h_eval_rt, a_fit_h, a_eval_h_scores, allow_z2_slicing=False)
    rt_memo.register_exact(z_eval_rt, a_fit_src, a_eval_z_scores, allow_z2_slicing=True)

    # Build source priors and target history seeds strictly on day < 6.
    src_summaries_a = [
        mod_b.build_source_reference_summary_v3(
            src_fit_rt[sk],
            src_cal_rt[sk],
            rt_memo,
            cfg_a_r20,
            min_resolution_floor=min_res_floor,
            seed=seed,
        )
        for sk in src_fit_rt
    ]
    t_hist_a = mod_b.build_target_history_seed_v3(
        h_fit_rt,
        h_cal_rt,
        rt_memo,
        cfg_a_r20,
        min_resolution_floor=min_res_floor,
        seed=seed,
    )

    priors_a: dict[str, SourcePriorV3] = {}
    for sp in g_specs:
        if sp.family in ("G0", "G2", "G3"):
            priors_a[sp.policy_id] = ref_policy.fit_source_prior(src_summaries_a, sp)

    single_g0_priors = mod_b.fit_single_source_g0_priors(src_summaries_a, ref_policy, spec_by_id["G0_source_frozen"])

    replays_h: dict[tuple[str, str, str], TransferReplayResultV3] = {}
    replays_z: dict[tuple[str, str, str], TransferReplayResultV3] = {}
    frozen_records: list[tuple[int, str, str, str, str, str, CycleDecisionV3]] = []

    LOGGER.info("[fold_%d_%s] Running G0-G3 H/Z + FPCA+A", fold.fold_id, target_mc)
    # 1. Run G0-G3 with A_rt_r20 in Scenarios H and Z (reusing memoized scores).
    for sp in g_specs:
        pr = priors_a.get(sp.policy_id)
        res_h = run_transfer_replay_v3(
            h_eval_rt,
            rt_memo,
            cfg_a_r20,
            ref_policy,
            sp,
            prior=pr,
            target_history=t_hist_a,
            scenario="H",
            fit_result=a_fit_h,
            seed=seed,
        )
        replays_h[(sp.policy_id, cfg_a_r20.config_id, "standalone")] = res_h
        frozen_records.append((fold.fold_id, tgt_skey, "H", sp.policy_id, cfg_a_r20.config_id, "standalone", res_h.decisions))

        res_z = run_transfer_replay_v3(
            z_eval_rt,
            rt_memo,
            cfg_a_r20,
            ref_policy,
            sp,
            prior=pr,
            target_history=None,
            scenario="Z",
            fit_result=a_fit_src,
            seed=seed,
        )
        replays_z[(sp.policy_id, cfg_a_r20.config_id, "standalone")] = res_z
        frozen_records.append((fold.fold_id, tgt_skey, "Z", sp.policy_id, cfg_a_r20.config_id, "standalone", res_z.decisions))

    # G0 single-source negative-transfer diagnostics in Scenario Z.
    g0_single_meta: dict[str, dict[str, Any]] = {}
    for src_pos, (src_mc, src_sk) in enumerate(zip(fold.source_machines, src_fit_rt.keys(), strict=True)):
        pr_one = single_g0_priors[src_sk]
        res_s = run_transfer_replay_v3(
            z_eval_rt,
            rt_memo,
            cfg_a_r20,
            ref_policy,
            spec_by_id["G0_source_frozen"],
            prior=pr_one,
            target_history=None,
            scenario="Z",
            fit_result=a_fit_src,
            seed=seed,
        )
        cid_single = f"G0_single_{src_sk}"
        replays_z[(cid_single, cfg_a_r20.config_id, "single_source_diag")] = res_s
        frozen_records.append((fold.fold_id, tgt_skey, "Z", cid_single, cfg_a_r20.config_id, "single_source_diag", res_s.decisions))
        g0_single_meta[cid_single] = {
            "source_slot": f"SRC{src_pos + 1}",
            "source_state_key": src_sk,
            "source_machine_actual": src_mc,
            "prior_raw_threshold": float(pr_one.prior_raw_threshold),
            "prior_std_h": float(pr_one.prior_std_threshold_h),
        }

    # Extra Scenario H controls for A_rt_r20_fresh and A_rt_r30 under G1_local_T2.
    for ctrl_cid in ("A_rt_r20_fresh", "A_rt_r30"):
        if ctrl_cid in rt_configs:
            c_ctrl = rt_configs[ctrl_cid]
            fit_ctrl = rt_memo.fit(h_fit_rt, c_ctrl, seed=seed)
            hist_ctrl = mod_b.build_target_history_seed_v3(
                h_fit_rt, h_cal_rt, rt_memo, c_ctrl, min_resolution_floor=min_res_floor, seed=seed
            )
            res_ctrl = run_transfer_replay_v3(
                h_eval_rt,
                rt_memo,
                c_ctrl,
                ref_policy,
                spec_by_id["G1_local_T2"],
                target_history=hist_ctrl,
                scenario="H",
                fit_result=fit_ctrl,
                seed=seed,
            )
            replays_h[("G1_local_T2", ctrl_cid, "control_only")] = res_ctrl
            frozen_records.append((fold.fold_id, tgt_skey, "H", "G1_local_T2", ctrl_cid, "control_only", res_ctrl.decisions))

    # 2. FPCA + A (`D_temp_pc3_joint` with fallback_A_r20):
    #    - In Scenario H: local days 0..2 fit + days 3..5 cal (exact v2 target calibration).
    #    - In Scenario Z: causal A startup under G3 until local 3-day fit + 199 cal ready.
    fpca_fit_h = fpca_raw.fit(h_fit_rt, fpca_cfg, seed=seed)
    fpca_eval_h_sc = fpca_raw.score(h_eval_rt, fpca_fit_h)
    fpca_memo = _MemoizedScorerV3(fpca_raw)
    fpca_memo.register_exact(h_eval_rt, fpca_fit_h, fpca_eval_h_sc, allow_z2_slicing=False)
    t_hist_fpca_h = mod_b.build_target_history_seed_v3(
        h_fit_rt,
        h_cal_rt,
        fpca_memo,
        fpca_cfg,
        min_resolution_floor=min_res_floor,
        seed=seed,
    )
    res_fpca_h = run_transfer_replay_v3(
        h_eval_rt,
        fpca_memo,
        fpca_cfg,
        ref_policy,
        spec_by_id["G1_local_T2"],
        target_history=t_hist_fpca_h,
        scenario="H",
        fit_result=fpca_fit_h,
        seed=seed,
    )
    replays_h[("G1_local_T2", fpca_cfg.config_id, "fpca_plus_a")] = res_fpca_h
    frozen_records.append((fold.fold_id, tgt_skey, "H", "G1_local_T2", fpca_cfg.config_id, "fpca_plus_a", res_fpca_h.decisions))

    res_g3_fpca_z, g3_fpca_z_meta = _run_g3_fpca_with_a_fallback_z_v3(
        z_eval_rt,
        rt_memo,
        cfg_a_r20,
        fpca_raw,
        fpca_cfg,
        ref_policy,
        spec_by_id["G3_shared_to_local_T2"],
        spec_by_id["G1_local_T2"],
        mod_b.build_target_history_seed_v3,
        prior_a=priors_a["G3_shared_to_local_T2"],
        a_fit_result=a_fit_src,
        scenario="Z",
        seed=seed,
    )
    replays_z[("G3_shared_to_local_T2", fpca_cfg.config_id, "g3_fpca_with_a_startup")] = res_g3_fpca_z
    frozen_records.append((fold.fold_id, tgt_skey, "Z", "G3_shared_to_local_T2", fpca_cfg.config_id, "g3_fpca_with_a_startup", res_g3_fpca_z.decisions))

    # 3. Group D Z2 Multi-Start Sensitivity (days 13, 20, 27) & Unmanned Onboarding Audits.
    LOGGER.info("[fold_%d_%s] Running Z2 cold-start & onboarding audits", fold.fold_id, target_mc)
    z2_start_days = tuple(int(d) for d in transfer_cfg["f1_splits"].get("z2_start_days", Z2_START_DAYS))
    z2_outputs: dict[str, Z2ReplayOutputV3] = {}
    audit_reports: dict[str, OnboardingAuditReportV3] = {}
    peer_slice = [
        sc_in.subset(np.arange(min(60, sc_in.n_cycles), dtype=np.int64), split_role="audit_peer")
        for sc_in in src_cal_rt.values()
        if sc_in.n_cycles > 0
    ]
    for sp in g_specs:
        pr = priors_a.get(sp.policy_id)
        z2_out = mod_onb.run_z2_onboarding_sensitivity(
            z_eval_rt,
            pr,
            ref_policy,
            sp,
            rt_memo,
            cfg_a_r20,
            start_days=z2_start_days,
            fit_result=a_fit_src,
            seed=seed,
        )
        z2_outputs[sp.policy_id] = z2_out
        for sd, z2_rep in z2_out.replays_by_start_day.items():
            frozen_records.append((fold.fold_id, tgt_skey, f"Z2_d{sd}", sp.policy_id, cfg_a_r20.config_id, "standalone", z2_rep.decisions))

        LOGGER.info("[fold_%d_%s] Running audit+pollution for %s", fold.fold_id, target_mc, sp.policy_id)
        aud = mod_onb.run_onboarding_audit_v3(
            z_eval_rt if sp.family in ("G0", "G2", "G3") else h_eval_rt,
            pr,
            ref_policy,
            sp,
            rt_memo,
            cfg_a_r20,
            peer_inputs=peer_slice,
            fit_result=a_fit_src if sp.family in ("G0", "G2", "G3") else a_fit_h,
            target_history=None if sp.family in ("G0", "G2", "G3") else t_hist_a,
            scenario="Z" if sp.family in ("G0", "G2", "G3") else "H",
            seed=seed,
        )
        audit_reports[sp.policy_id] = aud

    # 4. Capacity benchmark on first fold only (real hardware latency/memory on 100/500 states).
    capacity_df = pd.DataFrame(columns=list(CAPACITY_COLUMNS_V3))
    if run_capacity:
        LOGGER.info("[fold_%d_%s] Running 100/500-state capacity benchmarks", fold.fold_id, target_mc)
        cap_counts = tuple(int(c) for c in transfer_cfg["f3_evaluation"].get("capacity_state_counts", [100, 500]))
        cap_n_cyc = int(transfer_cfg["f3_evaluation"].get("capacity_n_cycles_per_state", 20))
        cap_parts: list[pd.DataFrame] = []
        for pid_c, sc_c, s_cfg_c, fit_c, pr_c, th_c, scen_c in (
            ("G1_local_T2", rt_model_raw, cfg_a_r20, a_fit_h, None, t_hist_a, "H"),
            ("G2_shared_blend", rt_model_raw, cfg_a_r20, a_fit_src, priors_a["G2_shared_blend"], None, "Z"),
            ("G3_shared_to_local_T2", rt_model_raw, cfg_a_r20, a_fit_src, priors_a["G3_shared_to_local_T2"], None, "Z"),
            ("G1_local_T2", fpca_raw, fpca_cfg, fpca_fit_h, None, t_hist_fpca_h, "H"),
        ):
            LOGGER.info("[fold_%d_%s] Capacity benchmark: %s | %s", fold.fold_id, target_mc, pid_c, s_cfg_c.config_id)
            cdf = mod_onb.run_capacity_benchmark_v3(
                h_eval_rt if scen_c == "H" else z_eval_rt,
                pr_c,
                ref_policy,
                spec_by_id[pid_c],
                sc_c,
                s_cfg_c,
                state_counts=cap_counts,
                n_cycles_per_state=cap_n_cyc,
                seed=seed,
                fit_result=fit_c,
                target_history=th_c,
                scenario=scen_c,
            )
            cap_parts.append(cdf)
        if cap_parts:
            capacity_df = pd.concat(cap_parts, ignore_index=True)

    # 5. Group C W0-W3 Hold-Stage Valve & Pressure Compensation.
    LOGGER.info("[fold_%d_%s] Running Group C W0-W3 & Group D W4", fold.fold_id, target_mc)
    comp_raw = mod_c.make_compensation_model()
    comp_model = _CompMemoizedScorerV3(comp_raw)
    comp_cfgs = {c.config_id: c for c in comp_model.list_configs()}
    alpha_w = float(transfer_cfg["g_reference_defaults"].get("alpha", 0.005))
    min_cal_n_w = int(transfer_cfg["g_reference_defaults"].get("min_cal_rank_n", 199))
    scale_floor_w = float(transfer_cfg["w_compensation_defaults"].get("scale_floor", 0.25))

    primary_h_a_res = replays_h[("G1_local_T2", "A_rt_r20", "standalone")]
    primary_z_g3_res = replays_z[("G3_shared_to_local_T2", "A_rt_r20", "standalone")]

    w_bundles_h: dict[str, dict[str, Any]] = {}
    w_bundles_z_transfer: dict[str, dict[str, Any]] = {}
    allow_w_z = bool(transfer_cfg["f3_evaluation"].get("allow_w_zero_history_transfer", True))

    w_fits_h: dict[str, RouteFitResult] = {}
    w_eval_scores_h_map: dict[str, pd.DataFrame] = {}
    w_cal_scores_h_map: dict[str, pd.DataFrame] = {}

    for w_cid, w_cfg in comp_cfgs.items():
        LOGGER.info("[fold_%d_%s] W branch H+Z eval: %s", fold.fold_id, target_mc, w_cid)
        w_fit = comp_model.fit(split_h.target_fit_input, w_cfg, seed=seed)
        w_fits_h[w_cid] = w_fit
        bundle_w = mod_c.evaluate_supplement_branch_bundle_v3(
            primary_h_a_res.decisions,
            t_hist_a.fit_scores,
            t_hist_a.cal_scores,
            primary_h_a_res.decisions.max_score,
            split_h.target_fit_input,
            split_h.target_cal_input,
            split_h.target_eval_input,
            comp_model,
            w_fit,
            alpha=alpha_w,
            min_cal_rank_n=min_cal_n_w,
            scale_floor=scale_floor_w,
        )
        w_bundles_h[w_cid] = {
            "fit_applicable": bool(w_fit.applicable),
            "fit_status": str(w_fit.status),
            "fit_reason": str(w_fit.reason),
            "cal_info": {k: v for k, v in bundle_w["cal_info"].items() if k not in ("cal_scores_df", "cal_cycle_max", "cal_cycle_scorable")},
            "cal_scores_df": bundle_w["cal_info"]["cal_scores_df"],
            "eval_scores_df": bundle_w["eval_scores_df"],
            "eval_counts": bundle_w["eval_counts"],
            "merged": bundle_w["merged"],
            "supplement_only": bundle_w["supplement_only"],
            "branch_off_control": bundle_w["branch_off_control"],
            "joint_max_ablation": bundle_w["joint_max_ablation"],
            "joint_max_meta": bundle_w["joint_max_meta"],
        }
        w_eval_scores_h_map[w_cid] = bundle_w["eval_scores_df"]
        w_cal_scores_h_map[w_cid] = bundle_w["cal_info"]["cal_scores_df"]

        for bmode, d_obj in (
            ("A_plus_W_strong_first", bundle_w["merged"]),
            ("W_supplement_only", bundle_w["supplement_only"]),
            ("W_joint_max_ablation", bundle_w["joint_max_ablation"]),
        ):
            frozen_records.append((fold.fold_id, tgt_skey, "H", "G1_local_T2", f"A_rt_r20+{w_cid}", bmode, d_obj))

        if allow_w_z:
            # Optional zero-history W transfer from frozen source regressors + standardized source tail.
            z_w_fit = comp_raw.fit_from_sources(list(split_z.source_fit_inputs.values()), w_cfg, seed=seed)
            if z_w_fit.applicable:
                z_w_sc_ev = comp_model.score(split_z.target_eval_input, z_w_fit)
                src_h_cands: list[float] = []
                for sc_in in split_z.source_cal_inputs.values():
                    sc_df_s = comp_model.score(sc_in, z_w_fit)
                    m_s, s_ok = compute_whole_cycle_max_scores_v3(sc_df_s, sc_in)
                    thr_s, _, _, suff_s = calibrate_order_stat_threshold(m_s[s_ok], alpha_w, min_cal_n_w)
                    if suff_s and math.isfinite(thr_s):
                        src_h_cands.append(float(thr_s))
                z_thr = float(max(src_h_cands)) if src_h_cands else float("nan")
                z_ready = bool(src_h_cands and math.isfinite(z_thr))
            else:
                z_w_sc_ev = build_not_applicable_score_frame_v3(split_z.target_eval_input, w_cfg, z_w_fit.reason)
                z_thr = float("nan")
                z_ready = False
            z_merge = merge_supplement_branch_decisions_v3(
                primary_z_g3_res.decisions,
                z_w_sc_ev,
                split_z.target_eval_input,
                supp_threshold=z_thr,
                supp_ready=z_ready,
                supp_branch_label=f"{w_cid}_src_transfer",
            )
            w_bundles_z_transfer[w_cid] = {
                "fit_applicable": bool(z_w_fit.applicable),
                "fit_status": str(z_w_fit.status),
                "fit_reason": str(z_w_fit.reason),
                "supp_threshold": z_thr,
                "supp_ready": z_ready,
                "merged": z_merge["merged"],
                "supplement_only": z_merge["supplement_only"],
            }
            frozen_records.append((fold.fold_id, tgt_skey, "Z", "G3_shared_to_local_T2", f"A_rt_r20+{w_cid}_src", "Z_optional_src_transfer", z_merge["merged"]))

    w0_fit_h = w_fits_h["W1_valve_peak"]
    w0_audit = comp_model.audit_valve_channel(split_h.target_eval_input, w0_fit_h)
    w0_cal_info = w_bundles_h["W1_valve_peak"]["cal_info"]
    w0_diag_thr_df = mod_c.summarize_w0_distance_to_threshold(w0_audit, float(w0_cal_info["threshold"]), score_col="w1_peak_score")

    # 6. Group D W4 Cross-Cycle CUSUM vs prev1 (identity gate audit + bounded exploratory comparison).
    seq_model = mod_seq.make_sequence_model()
    hold_stages_w = tuple(transfer_cfg["f0_contract"].get("hold_stages", ["P2A", "P2B", "P3B"]))
    w4_source_cid = "W1_valve_cost_30s"
    w4_fit_scores = comp_model.score(split_h.target_fit_input, w_fits_h[w4_source_cid])
    w4_cal_scores = w_cal_scores_h_map[w4_source_cid]
    w4_eval_scores = w_eval_scores_h_map[w4_source_cid]

    seq_fit_df = extract_sequence_input_from_scores_v3(split_h.target_fit_input, w4_fit_scores, hold_stages=hold_stages_w)
    seq_cal_df = extract_sequence_input_from_scores_v3(split_h.target_cal_input, w4_cal_scores, hold_stages=hold_stages_w)
    seq_eval_df = extract_sequence_input_from_scores_v3(split_h.target_eval_input, w4_eval_scores, hold_stages=hold_stages_w)

    seq_fit_res = seq_model.fit(seq_fit_df, seed=seed)
    seq_formal = seq_model.score_stream(seq_eval_df, seq_fit_res, allow_unverified_exploratory=False)
    w4_results: dict[str, Any] = {
        "source_config_id": w4_source_cid,
        "formal_claim_allowed": bool(seq_formal.formal_claim_allowed),
        "formal_status": str(seq_formal.status),
        "formal_reason": str(seq_formal.reason),
        "formal_diagnostics": dict(seq_formal.diagnostics),
        "variants": {},
    }
    if bool(transfer_cfg["f3_evaluation"].get("w4_exploratory_enabled", True)):
        seq_cal_expl = seq_model.score_stream(seq_cal_df, seq_fit_res, allow_unverified_exploratory=True)
        seq_eval_expl = seq_model.score_stream(seq_eval_df, seq_fit_res, allow_unverified_exploratory=True)
        seq_cal_thrs = mod_seq.calibrate_sequence_thresholds_v3(seq_cal_expl, alpha=alpha_w, min_cal_rank_n=min_cal_n_w)
        for var_name in ("W4_cusum_k05", "W4_prev1_ctrl"):
            cinfo = seq_cal_thrs[var_name]
            pt_df = mod_seq.sequence_result_to_per_time_scores_v3(
                seq_eval_expl,
                split_h.target_eval_input,
                variant=var_name,
                threshold=float(cinfo["threshold"]),
            )
            dec_w4 = aggregate_cycle_decisions_v3(
                pt_df,
                split_h.target_eval_input,
                route="W4_AUX",
                config_id=var_name,
                policy_id="W4_stop_loss_exploratory",
                scenario="H",
                thresholds_by_cycle=np.full(split_h.target_eval_input.n_cycles, float(cinfo["threshold"]), dtype=np.float64),
                ready_by_cycle=np.full(split_h.target_eval_input.n_cycles, bool(cinfo["ready"]), dtype=bool),
                ref_modes_by_cycle=np.full(split_h.target_eval_input.n_cycles, "w4_exploratory", dtype=object),
                ref_versions_by_cycle=np.full(split_h.target_eval_input.n_cycles, f"{INTERFACE_VERSION_V3}|{var_name}|expl", dtype=object),
            )
            w4_results["variants"][var_name] = {
                "cal_info": cinfo,
                "segment_breaks_n": int(seq_eval_expl.segment_breaks_n),
                "diagnostics": dict(seq_eval_expl.diagnostics),
                "decisions": dec_w4,
            }
            frozen_records.append((fold.fold_id, tgt_skey, "H", "W4_stop_loss_exploratory", var_name, "exploratory_only", dec_w4))

    pred_parquet_df = _freeze_decisions_to_frame(frozen_records)
    return {
        "fold": {"fold_id": fold.fold_id, "source_machines": list(fold.source_machines), "target_machine": target_mc},
        "eval_cycles_h": split_h.target_eval_input.cycles,
        "eval_cycles_z": split_z.target_eval_input.cycles,
        "replays_h": replays_h,
        "replays_z": replays_z,
        "g0_single_meta": g0_single_meta,
        "g3_fpca_z_meta": g3_fpca_z_meta,
        "z2_outputs": z2_outputs,
        "audit_reports": audit_reports,
        "capacity_df": capacity_df,
        "w0_audit": w0_audit,
        "w0_cal_info": {k: v for k, v in w0_cal_info.items() if k not in ("cal_scores_df", "cal_cycle_max", "cal_cycle_scorable")},
        "w0_diag_thr_df": w0_diag_thr_df,
        "w_bundles_h": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("cal_scores_df", "eval_scores_df")}
            for k, v in w_bundles_h.items()
        },
        "w_bundles_z_transfer": w_bundles_z_transfer,
        "w4_results": w4_results,
        "pred_parquet_df": pred_parquet_df,
        "label_blind_complete": True,
    }


def _evaluate_fold_posthoc_v3(
    blind_state: Mapping[str, Any],
    label_store: LabelStoreV3,
    transfer_cfg: Mapping[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Strictly post-hoc join of frozen predictions against Group A's LabelStoreV3."""
    fold_info = blind_state["fold"]
    fold_id = int(fold_info["fold_id"])
    mc = str(fold_info["target_machine"])
    cyc_h: pd.DataFrame = blind_state["eval_cycles_h"]
    cyc_z: pd.DataFrame = blind_state["eval_cycles_z"]

    replays_h: Mapping[tuple[str, str, str], TransferReplayResultV3] = blind_state["replays_h"]
    replays_z: Mapping[tuple[str, str, str], TransferReplayResultV3] = blind_state["replays_z"]

    ref_h_t2 = replays_h[("G1_local_T2", "A_rt_r20", "standalone")].decisions
    ref_z_t2 = replays_z[("G1_local_T2", "A_rt_r20", "standalone")].decisions

    metric_rows: list[dict[str, Any]] = []
    cold_rows: list[dict[str, Any]] = []
    onboard_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    weak_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    def _rec_eval(
        res_dec: CycleDecisionV3,
        cyc_df: pd.DataFrame,
        ref_dec: CycleDecisionV3 | None,
        *,
        scenario_lbl: str,
        branch_mode: str,
        onboard_day: int = 6,
        tl_df: pd.DataFrame | None = None,
        audit_rep: OnboardingAuditReportV3 | None = None,
        extra_meta: Mapping[str, Any] | None = None,
        append_cold: bool = True,
        append_weekly: bool = True,
    ) -> dict[str, Any]:
        ev = evaluate_transfer_decisions_v3(
            res_dec,
            label_store,
            cyc_df,
            transfer_cfg,
            ref_decisions=ref_dec,
            onboarding_start_day=onboard_day,
            seed=seed,
        )
        s = dict(ev["summary"])
        s["fold_id"] = fold_id
        s["scenario"] = scenario_lbl
        s["onboarding_start_day"] = int(onboard_day)
        s["branch_mode"] = branch_mode
        s["eval_window"] = "FULL_ONBOARDING"
        if extra_meta:
            s.update(extra_meta)
        metric_rows.append(s)

        if append_weekly:
            aligned_w = label_store.align_to_cycles(cyc_df)
            days_w = aligned_w.day
            for w_name, d_lo, d_hi in WEEKLY_WINDOWS_V3:
                w_m = (days_w >= d_lo) & (days_w < d_hi) if d_hi is not None else (days_w >= d_lo)
                w_idx = np.flatnonzero(w_m)
                if w_idx.size == 0:
                    continue
                sub_cyc_w = cyc_df.iloc[w_idx].reset_index(drop=True)
                sub_ref_w = None
                if ref_dec is not None and len(ref_dec.cycle_idx) == len(res_dec.cycle_idx):
                    sub_ref_w = CycleDecisionV3(
                        state_key=ref_dec.state_key,
                        route=ref_dec.route,
                        config_id=ref_dec.config_id,
                        policy_id=ref_dec.policy_id,
                        scenario=ref_dec.scenario,
                        cycle_idx=ref_dec.cycle_idx[w_idx],
                        start_sec=ref_dec.start_sec[w_idx],
                        day=ref_dec.day[w_idx],
                        scorable=ref_dec.scorable[w_idx],
                        ready=ref_dec.ready[w_idx],
                        alarm=ref_dec.alarm[w_idx],
                        decision_status=ref_dec.decision_status[w_idx],
                        max_score=ref_dec.max_score[w_idx],
                        thresholds=ref_dec.thresholds[w_idx],
                        first_alarm_rel_t0_s=ref_dec.first_alarm_rel_t0_s[w_idx],
                        first_alarm_obs_time_s=ref_dec.first_alarm_obs_time_s[w_idx],
                        first_alarm_arrival_time_s=ref_dec.first_alarm_arrival_time_s[w_idx],
                        first_alarm_evidence_time_s=ref_dec.first_alarm_evidence_time_s[w_idx],
                        first_alarm_stage=ref_dec.first_alarm_stage[w_idx],
                        first_alarm_branch=ref_dec.first_alarm_branch[w_idx],
                        trigger_source=ref_dec.trigger_source[w_idx],
                        fallback_used=ref_dec.fallback_used[w_idx],
                        unscorable_reason=ref_dec.unscorable_reason[w_idx],
                        ref_modes=ref_dec.ref_modes[w_idx],
                        ref_versions=ref_dec.ref_versions[w_idx],
                    )
                sub_cand_w = CycleDecisionV3(
                    state_key=res_dec.state_key,
                    route=res_dec.route,
                    config_id=res_dec.config_id,
                    policy_id=res_dec.policy_id,
                    scenario=res_dec.scenario,
                    cycle_idx=res_dec.cycle_idx[w_idx],
                    start_sec=res_dec.start_sec[w_idx],
                    day=res_dec.day[w_idx],
                    scorable=res_dec.scorable[w_idx],
                    ready=res_dec.ready[w_idx],
                    alarm=res_dec.alarm[w_idx],
                    decision_status=res_dec.decision_status[w_idx],
                    max_score=res_dec.max_score[w_idx],
                    thresholds=res_dec.thresholds[w_idx],
                    first_alarm_rel_t0_s=res_dec.first_alarm_rel_t0_s[w_idx],
                    first_alarm_obs_time_s=res_dec.first_alarm_obs_time_s[w_idx],
                    first_alarm_arrival_time_s=res_dec.first_alarm_arrival_time_s[w_idx],
                    first_alarm_evidence_time_s=res_dec.first_alarm_evidence_time_s[w_idx],
                    first_alarm_stage=res_dec.first_alarm_stage[w_idx],
                    first_alarm_branch=res_dec.first_alarm_branch[w_idx],
                    trigger_source=res_dec.trigger_source[w_idx],
                    fallback_used=res_dec.fallback_used[w_idx],
                    unscorable_reason=res_dec.unscorable_reason[w_idx],
                    ref_modes=res_dec.ref_modes[w_idx],
                    ref_versions=res_dec.ref_versions[w_idx],
                )
                ew = evaluate_transfer_decisions_v3(
                    sub_cand_w, label_store, sub_cyc_w, transfer_cfg, ref_decisions=sub_ref_w, onboarding_start_day=onboard_day, seed=seed
                )
                ws = dict(ew["summary"])
                ws["fold_id"] = fold_id
                ws["scenario"] = scenario_lbl
                ws["onboarding_start_day"] = int(onboard_day)
                ws["branch_mode"] = branch_mode
                ws["eval_window"] = w_name
                if extra_meta:
                    ws.update(extra_meta)
                metric_rows.append(ws)

        if append_cold and not ev["cold_start_bins"].empty:
            cdf = ev["cold_start_bins"].copy()
            cdf["fold_id"] = fold_id
            cdf["scenario"] = scenario_lbl
            cdf["branch_mode"] = branch_mode
            cdf["onboarding_start_day"] = onboard_day
            cold_rows.extend(cdf.to_dict(orient="records"))

        # Coverage row (counts partitioned strictly without double-counting).
        n_tot = int(s["eval_cycles"])
        n_wait = int(np.sum(~res_dec.ready))
        n_ready_unsc = int(np.sum(res_dec.ready & (~res_dec.scorable)))
        n_sc_all = int(np.sum(res_dec.scorable))
        coverage_rows.append(
            {
                "fold_id": fold_id,
                "machine": mc,
                "scenario": scenario_lbl,
                "policy_id": res_dec.policy_id,
                "config_id": res_dec.config_id,
                "branch_mode": branch_mode,
                "onboarding_start_day": onboard_day,
                "total_cycles": n_tot,
                "waiting_cycles": n_wait,
                "not_applicable_or_missing_cycles": n_ready_unsc,
                "scorable_cycles": n_sc_all,
                "scorable_rate": round(n_sc_all / float(n_tot), 4) if n_tot > 0 else float("nan"),
                "norm_total": int(s["norm_total"]),
                "norm_scorable": int(s["norm_scorable"]),
                "norm_waiting": int(s["norm_waiting"]),
                "norm_unscorable": int(s["norm_unscorable"]),
                "first_tires": int(s["first_tires"]),
                "first_missed_waiting": int(s["first_missed_waiting"]),
                "first_missed_unscorable": int(s["first_missed_unscorable"]),
                "o_total": int(s["o_total"]),
                "o_scorable": int(np.sum((label_store.align_to_cycles(cyc_df).y == -1) & res_dec.scorable)),
                "cont_scorable": int(s["cont_scorable"]),
                "restart_scorable": int(s["restart_scorable"]),
            }
        )

        # Onboarding row if applicable.
        if scenario_lbl in ("H", "Z") and branch_mode in ("standalone", "single_source_diag", "g3_fpca_with_a_startup"):
            bdiv_max = float("nan")
            switch_seq = -1
            if tl_df is not None and not tl_df.empty:
                if "bootstrap_divergence" in tl_df.columns:
                    bv = tl_df["bootstrap_divergence"].to_numpy(dtype=np.float64)
                    if np.any(np.isfinite(bv)):
                        bdiv_max = round(float(np.max(bv[np.isfinite(bv)])), 6)
                if "switched_between_cycles" in tl_df.columns and bool(tl_df["switched_between_cycles"].any()):
                    switch_seq = int(np.flatnonzero(tl_df["switched_between_cycles"].to_numpy(dtype=bool))[0] + 1)

            pol_max_lift = float("nan")
            pol_max_rec = -1
            pol_blk = 0
            if audit_rep is not None and not audit_rep.pollution_stress_df.empty:
                inj_sub = audit_rep.pollution_stress_df[audit_rep.pollution_stress_df["burst_len"].astype(int) > 0]
                if not inj_sub.empty:
                    ml_vals = inj_sub["max_threshold_lift"].to_numpy(dtype=np.float64)
                    if np.any(np.isfinite(ml_vals)):
                        pol_max_lift = round(float(np.max(ml_vals[np.isfinite(ml_vals)])), 6)
                    rc_vals = inj_sub["recovery_cycles"].to_numpy(dtype=np.int64)
                    pol_max_rec = int(np.min(rc_vals)) if np.any(rc_vals < 0) else int(np.max(rc_vals))
                    pol_blk = int(np.sum(inj_sub["blocked_original_alarms_n"].to_numpy(dtype=np.int64)))

            onboard_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "state_key": res_dec.state_key,
                    "scenario": scenario_lbl,
                    "policy_id": res_dec.policy_id,
                    "config_id": res_dec.config_id,
                    "branch_mode": branch_mode,
                    "start_day": onboard_day,
                    "eval_window": "FULL_ONBOARDING",
                    "eval_cycles": n_tot,
                    "first_ready_cycle_seq": int(s["first_ready_cycle_seq"]),
                    "first_scorable_cycle_seq": int(s["first_scorable_cycle_seq"]),
                    "switch_to_local_cycle_seq": switch_seq,
                    "bootstrap_max_divergence": bdiv_max,
                    "first_hit": int(s["first_hit"]),
                    "first_tires": int(s["first_tires"]),
                    "first_missed_waiting": int(s["first_missed_waiting"]),
                    "first_missed_unscorable": int(s["first_missed_unscorable"]),
                    "fp": int(s["fp"]),
                    "norm_scorable": int(s["norm_scorable"]),
                    "fp_per_1000": s["fp_per_1000"],
                    "meets_fp_budget": bool(s["meets_fp_budget"]),
                    "paired_first_hit_n": int(s["paired_first_hit_n"]),
                    "median_earlier_vs_ref_s": s["median_earlier_vs_ref_s"],
                    "manual_intervention_count": int(audit_rep.manual_intervention_count) if audit_rep else -1,
                    "stranger_id_invariant": bool(audit_rep.stranger_id_invariant) if audit_rep else None,
                    "restart_resume_invariant": bool(audit_rep.restart_resume_invariant) if audit_rep else None,
                    "interleaved_isolation_passed": bool(audit_rep.interleaved_isolation_passed) if audit_rep else None,
                    "audit_all_passed": bool(audit_rep.all_passed) if audit_rep else None,
                    "pollution_max_threshold_lift": pol_max_lift,
                    "pollution_max_recovery_cycles": pol_max_rec,
                    "pollution_blocked_orig_alarms": pol_blk,
                    "notes": json.dumps(dict(extra_meta), sort_keys=True) if extra_meta else "",
                }
            )
        return s

    audit_reports: Mapping[str, OnboardingAuditReportV3] = blind_state["audit_reports"]
    for (pid, cid, bmode), rep_h in replays_h.items():
        ref_use = ref_h_t2 if (pid, cid, bmode) != ("G1_local_T2", "A_rt_r20", "standalone") else None
        _rec_eval(
            rep_h.decisions,
            cyc_h,
            ref_use,
            scenario_lbl="H",
            branch_mode=bmode,
            onboard_day=int(transfer_cfg["f1_splits"]["eval_start_day"]),
            tl_df=rep_h.threshold_timeline,
            audit_rep=audit_reports.get(pid),
        )

    g0_single_meta = blind_state["g0_single_meta"]
    g3_fpca_z_meta = blind_state["g3_fpca_z_meta"]
    for (pid, cid, bmode), rep_z in replays_z.items():
        ref_use = ref_h_t2
        extra_m: dict[str, Any] = {}
        if pid in g0_single_meta:
            extra_m = dict(g0_single_meta[pid])
        elif bmode == "g3_fpca_with_a_startup":
            extra_m = dict(g3_fpca_z_meta)
        _rec_eval(
            rep_z.decisions,
            cyc_z,
            ref_use,
            scenario_lbl="Z",
            branch_mode=bmode,
            onboard_day=int(transfer_cfg["f1_splits"]["eval_start_day"]),
            tl_df=rep_z.threshold_timeline,
            audit_rep=audit_reports.get(pid),
            extra_meta=extra_m,
        )
        # Common-interval post-ready comparison against synchronized H G1-T2 (never replaces full window).
        comm_vs_h = _compute_common_interval_comparison(
            rep_z.decisions, ref_h_t2, label_store, cyc_z, transfer_cfg, window_label="COMMON_READY_VS_H_G1_T2", seed=seed
        )
        if comm_vs_h is not None:
            comm_vs_h["fold_id"] = fold_id
            comm_vs_h["branch_mode"] = bmode
            if extra_m:
                comm_vs_h.update(extra_m)
            metric_rows.append(comm_vs_h)
            onboard_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "state_key": rep_z.decisions.state_key,
                    "scenario": "Z",
                    "policy_id": rep_z.decisions.policy_id,
                    "config_id": rep_z.decisions.config_id,
                    "branch_mode": bmode,
                    "start_day": int(transfer_cfg["f1_splits"]["eval_start_day"]),
                    "eval_window": "COMMON_READY_VS_H_G1_T2",
                    "eval_cycles": int(comm_vs_h["eval_cycles"]),
                    "first_hit": int(comm_vs_h["first_hit"]),
                    "first_tires": int(comm_vs_h["first_tires"]),
                    "first_missed_waiting": int(comm_vs_h["first_missed_waiting"]),
                    "first_missed_unscorable": int(comm_vs_h["first_missed_unscorable"]),
                    "fp": int(comm_vs_h["fp"]),
                    "norm_scorable": int(comm_vs_h["norm_scorable"]),
                    "fp_per_1000": comm_vs_h["fp_per_1000"],
                    "meets_fp_budget": bool(comm_vs_h["meets_fp_budget"]),
                    "paired_first_hit_n": int(comm_vs_h["paired_first_hit_n"]),
                    "median_earlier_vs_ref_s": comm_vs_h["median_earlier_vs_ref_s"],
                }
            )
        # Also record Z vs Z:G1_local_T2 comparison cleanly in metric_rows under eval_window="FULL_VS_Z_G1_T2".
        if pid not in ("G1_local_T2",) and bmode == "standalone":
            ev_vz = evaluate_transfer_decisions_v3(
                rep_z.decisions,
                label_store,
                cyc_z,
                transfer_cfg,
                ref_decisions=ref_z_t2,
                onboarding_start_day=int(transfer_cfg["f1_splits"]["eval_start_day"]),
                seed=seed,
            )
            sz_ref = dict(ev_vz["summary"])
            sz_ref["fold_id"] = fold_id
            sz_ref["branch_mode"] = bmode
            sz_ref["eval_window"] = "FULL_VS_Z_G1_T2"
            metric_rows.append(sz_ref)

    # Z2 cold-start post-hoc evaluation (with onboarding_start_day=start_d + synchronized H reference!).
    z2_outputs: Mapping[str, Z2ReplayOutputV3] = blind_state["z2_outputs"]
    cyc_z_days = cyc_z["day"].to_numpy(dtype=np.int64)
    for pid, z2_out in z2_outputs.items():
        z2_sum_map = {int(r["start_day"]): dict(r) for r in z2_out.summary_df.to_dict(orient="records")} if not z2_out.summary_df.empty else {}
        for sd, rep_sd in z2_out.replays_by_start_day.items():
            sub_mask = cyc_z_days >= int(sd)
            sub_cyc = cyc_z.loc[sub_mask].reset_index(drop=True)
            if sub_cyc.empty:
                continue
            ref_h_sd_pos = np.flatnonzero(sub_mask)
            ref_h_sd = CycleDecisionV3(
                state_key=ref_h_t2.state_key,
                route=ref_h_t2.route,
                config_id=ref_h_t2.config_id,
                policy_id="H_G1_local_T2",
                scenario=f"H_sync_d{sd}",
                cycle_idx=ref_h_t2.cycle_idx[ref_h_sd_pos],
                start_sec=ref_h_t2.start_sec[ref_h_sd_pos],
                day=ref_h_t2.day[ref_h_sd_pos],
                scorable=ref_h_t2.scorable[ref_h_sd_pos],
                ready=ref_h_t2.ready[ref_h_sd_pos],
                alarm=ref_h_t2.alarm[ref_h_sd_pos],
                decision_status=ref_h_t2.decision_status[ref_h_sd_pos],
                max_score=ref_h_t2.max_score[ref_h_sd_pos],
                thresholds=ref_h_t2.thresholds[ref_h_sd_pos],
                first_alarm_rel_t0_s=ref_h_t2.first_alarm_rel_t0_s[ref_h_sd_pos],
                first_alarm_obs_time_s=ref_h_t2.first_alarm_obs_time_s[ref_h_sd_pos],
                first_alarm_arrival_time_s=ref_h_t2.first_alarm_arrival_time_s[ref_h_sd_pos],
                first_alarm_evidence_time_s=ref_h_t2.first_alarm_evidence_time_s[ref_h_sd_pos],
                first_alarm_stage=ref_h_t2.first_alarm_stage[ref_h_sd_pos],
                first_alarm_branch=ref_h_t2.first_alarm_branch[ref_h_sd_pos],
                trigger_source=ref_h_t2.trigger_source[ref_h_sd_pos],
                fallback_used=ref_h_t2.fallback_used[ref_h_sd_pos],
                unscorable_reason=ref_h_t2.unscorable_reason[ref_h_sd_pos],
                ref_modes=ref_h_t2.ref_modes[ref_h_sd_pos],
                ref_versions=ref_h_t2.ref_versions[ref_h_sd_pos],
            )
            z2_meta = z2_sum_map.get(int(sd), {})
            _rec_eval(
                rep_sd.decisions,
                sub_cyc,
                ref_h_sd,
                scenario_lbl=f"Z2_d{sd}",
                branch_mode="cold_start_z2",
                onboard_day=int(sd),
                append_cold=True,
                append_weekly=False,
                extra_meta={
                    "first_local_ready_cycle_seq": z2_meta.get("first_local_ready_cycle_seq", -1),
                    "first_local_ready_elapsed_s": z2_meta.get("first_local_ready_elapsed_s", float("nan")),
                    "switched_to_local_n": z2_meta.get("switched_to_local_n", 0),
                },
            )
            if pid == "G1_local_T2":
                # Also emit synchronized H G1-T2 comparator for exact same start_day in cold_start.csv.
                _rec_eval(
                    ref_h_sd,
                    sub_cyc,
                    None,
                    scenario_lbl=f"H_sync_d{sd}",
                    branch_mode="cold_start_h_sync_ref",
                    onboard_day=int(sd),
                    append_cold=True,
                    append_weekly=False,
                )

    # W0 diagnostics.
    w0_diag_rows = _summarize_w0_posthoc_diag(
        mc,
        blind_state["w0_audit"],
        blind_state["w0_diag_thr_df"],
        blind_state["w0_cal_info"],
        label_store,
        cyc_h,
    )
    weak_rows.extend(w0_diag_rows)

    # W1-W3 ablations in Scenario H + optional zero-history Z transfer.
    for w_cid, binfo in blind_state["w_bundles_h"].items():
        cal_info = binfo["cal_info"]
        ev_counts = binfo["eval_counts"]
        for bmode_key, dec_key in (
            ("A_plus_W_strong_first", "merged"),
            ("branch_off_control", "branch_off_control"),
            ("W_supplement_only", "supplement_only"),
            ("W_joint_max_ablation", "joint_max_ablation"),
        ):
            dec_obj = binfo[dec_key]
            rec_bmode = f"branch_off_control_{w_cid}" if bmode_key == "branch_off_control" else bmode_key
            s_w = _rec_eval(
                dec_obj,
                cyc_h,
                ref_h_t2,
                scenario_lbl="H",
                branch_mode=rec_bmode,
                onboard_day=int(transfer_cfg["f1_splits"]["eval_start_day"]),
                append_cold=False,
                append_weekly=(bmode_key == "A_plus_W_strong_first"),
            )
            weak_rows.append(
                {
                    "machine": mc,
                    "fold_id": fold_id,
                    "stage_family": "W1_W3",
                    "scenario": "H",
                    "policy_id": "G1_local_T2",
                    "config_id": w_cid,
                    "branch_mode": bmode_key,
                    "fit_applicable": bool(binfo["fit_applicable"]),
                    "fit_status": str(binfo["fit_status"]),
                    "fit_reason": str(binfo["fit_reason"]),
                    "cal_scorable_n": int(cal_info.get("cal_scorable_n", 0)),
                    "cal_rank_sufficient": bool(cal_info.get("rank_sufficient", False)),
                    "threshold": float(cal_info.get("threshold", float("nan"))),
                    "not_applicable_cycles": int(ev_counts.get("not_applicable_cycles", 0)),
                    "no_action_cycles": int(ev_counts.get("no_action_cycles", 0)),
                    "no_response_cycles": int(ev_counts.get("no_response_cycles", 0)),
                    "insufficient_duration_cycles": int(ev_counts.get("insufficient_duration_cycles", 0)),
                    "missing_input_cycles": int(ev_counts.get("missing_prediction_or_input_cycles", 0)),
                    "first_hit": int(s_w["first_hit"]),
                    "first_tires": int(s_w["first_tires"]),
                    "gained_first_event_ids": str(s_w["gained_first_event_ids"]),
                    "lost_first_event_ids": str(s_w["lost_first_event_ids"]),
                    "fp": int(s_w["fp"]),
                    "norm_scorable": int(s_w["norm_scorable"]),
                    "fp_per_1000": s_w["fp_per_1000"],
                    "meets_fp_budget": bool(s_w["meets_fp_budget"]),
                    "paired_first_hit_n": int(s_w["paired_first_hit_n"]),
                    "median_earlier_vs_ref_s": s_w["median_earlier_vs_ref_s"],
                    "formal_claim_allowed": True,
                    "exploratory_only": False,
                    "notes": f"joint_ready={binfo['joint_max_meta'].get('joint_ready', False)}",
                }
            )
            if not bool(binfo["fit_applicable"]):
                failure_rows.append(
                    {
                        "fold_id": fold_id,
                        "machine": mc,
                        "scenario": "H",
                        "policy_id": "G1_local_T2",
                        "config_id": w_cid,
                        "branch_mode": bmode_key,
                        "failure_category": "weak_branch_not_applicable",
                        "count": int(ev_counts.get("not_applicable_cycles", 0)),
                        "detail": str(binfo["fit_reason"]),
                        "recommendation": "Safely fallback to Route A; do not invent valve semantics",
                    }
                )

    for w_cid, zinfo in blind_state["w_bundles_z_transfer"].items():
        s_wz = _rec_eval(
            zinfo["merged"],
            cyc_z,
            replays_z[("G3_shared_to_local_T2", "A_rt_r20", "standalone")].decisions,
            scenario_lbl="Z",
            branch_mode="Z_optional_src_transfer",
            onboard_day=int(transfer_cfg["f1_splits"]["eval_start_day"]),
            append_cold=False,
            append_weekly=False,
        )
        weak_rows.append(
            {
                "machine": mc,
                "fold_id": fold_id,
                "stage_family": "W_zero_history_transfer",
                "scenario": "Z",
                "policy_id": "G3_shared_to_local_T2",
                "config_id": f"{w_cid}_src_transfer",
                "branch_mode": "Z_optional_src_transfer",
                "fit_applicable": bool(zinfo["fit_applicable"]),
                "fit_status": str(zinfo["fit_status"]),
                "fit_reason": str(zinfo["fit_reason"]),
                "threshold": float(zinfo["supp_threshold"]),
                "first_hit": int(s_wz["first_hit"]),
                "first_tires": int(s_wz["first_tires"]),
                "gained_first_event_ids": str(s_wz["gained_first_event_ids"]),
                "lost_first_event_ids": str(s_wz["lost_first_event_ids"]),
                "fp": int(s_wz["fp"]),
                "norm_scorable": int(s_wz["norm_scorable"]),
                "fp_per_1000": s_wz["fp_per_1000"],
                "meets_fp_budget": bool(s_wz["meets_fp_budget"]),
                "formal_claim_allowed": bool(zinfo["supp_ready"]),
                "exploratory_only": False,
                "notes": "Optional source-frozen standardized transfer; falls back to A when unsupported",
            }
        )

    # W4 identity audit & exploratory comparison vs continuous normal FP increment.
    w4_res = blind_state["w4_results"]
    weak_rows.append(
        {
            "machine": mc,
            "fold_id": fold_id,
            "stage_family": "W4_formal_identity_gate",
            "scenario": "H",
            "policy_id": "W4_stop_loss",
            "config_id": str(w4_res["source_config_id"]),
            "branch_mode": "formal_gate_blocked",
            "fit_applicable": False,
            "fit_status": str(w4_res["formal_status"]),
            "fit_reason": str(w4_res["formal_reason"]),
            "formal_claim_allowed": bool(w4_res["formal_claim_allowed"]),
            "exploratory_only": False,
            "notes": json.dumps(w4_res["formal_diagnostics"], sort_keys=True),
        }
    )
    failure_rows.append(
        {
            "fold_id": fold_id,
            "machine": mc,
            "scenario": "H",
            "policy_id": "W4_stop_loss",
            "config_id": str(w4_res["source_config_id"]),
            "branch_mode": "formal_gate",
            "failure_category": "w4_unverified_capsule_recipe_identity",
            "count": int(w4_res["formal_diagnostics"].get("eval_unverified_rows_n", 0)),
            "detail": str(w4_res["formal_reason"]),
            "recommendation": "Wire verified capsule_id and recipe_id before enabling formal W4 claims",
        }
    )
    aligned_h = label_store.align_to_cycles(cyc_h)
    for var_name, vinfo in w4_res["variants"].items():
        dec_w4: CycleDecisionV3 = vinfo["decisions"]
        ev_w4 = evaluate_transfer_decisions_v3(dec_w4, label_store, cyc_h, transfer_cfg, onboarding_start_day=int(transfer_cfg["f1_splits"]["eval_start_day"]), seed=seed)
        sw4 = ev_w4["summary"]
        # Check multi-tire cluster trigger offset (if any >= 4-tire cluster exists in eval).
        before_4th = 0
        cluster_ev_n = 0
        if np.any(aligned_h.y == 1):
            for ev_v in np.unique(aligned_h.event_id[(aligned_h.y == 1) & (aligned_h.event_id > 0)]).tolist():
                em = (aligned_h.event_id == int(ev_v)) & (aligned_h.y == 1)
                if int(np.sum(em)) >= 4:
                    cluster_ev_n += 1
                    hit_pos = np.flatnonzero(em & dec_w4.alarm)
                    if hit_pos.size > 0:
                        seq_within = int(aligned_h.pos_seq[hit_pos[0]])
                        if seq_within < 4:
                            before_4th += 1
        weak_rows.append(
            {
                "machine": mc,
                "fold_id": fold_id,
                "stage_family": "W4_exploratory",
                "scenario": "H",
                "policy_id": "W4_stop_loss_exploratory",
                "config_id": var_name,
                "branch_mode": "exploratory_only_not_for_first_tire_ranking",
                "fit_applicable": bool(vinfo["cal_info"]["ready"]),
                "cal_scorable_n": int(vinfo["cal_info"]["cal_n"]),
                "threshold": float(vinfo["cal_info"]["threshold"]),
                "first_hit": int(sw4["first_hit"]),
                "first_tires": int(sw4["first_tires"]),
                "fp": int(sw4["fp"]),
                "norm_scorable": int(sw4["norm_scorable"]),
                "fp_per_1000": sw4["fp_per_1000"],
                "cont_fp": int(sw4["cont_fp"]),
                "cont_scorable": int(sw4["cont_scorable"]),
                "w4_segment_breaks_n": int(vinfo["segment_breaks_n"]),
                "w4_cluster_events_ge4": cluster_ev_n,
                "w4_triggered_before_4th_tire": before_4th,
                "formal_claim_allowed": False,
                "exploratory_only": True,
                "notes": "Excluded from formal first-tire ranking; capsule/recipe unverified",
            }
        )

    # Record failure summary buckets for wait/unscorable misses, G0 negative transfer, G3 switch/pollution.
    for row_m in metric_rows:
        if row_m.get("eval_window") != "FULL_ONBOARDING":
            continue
        if int(row_m.get("first_missed_waiting", 0)) > 0:
            failure_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "scenario": str(row_m["scenario"]),
                    "policy_id": str(row_m["policy_id"]),
                    "config_id": str(row_m["config_id"]),
                    "branch_mode": str(row_m["branch_mode"]),
                    "failure_category": "first_tire_missed_waiting",
                    "count": int(row_m["first_missed_waiting"]),
                    "detail": f"first_ready_seq={row_m.get('first_ready_cycle_seq', -1)}",
                    "recommendation": "Do not count as zero-history available; report cold-start blind window explicitly",
                }
            )
        if not bool(row_m.get("meets_fp_budget", True)) and int(row_m.get("norm_scorable", 0)) > 0:
            failure_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "scenario": str(row_m["scenario"]),
                    "policy_id": str(row_m["policy_id"]),
                    "config_id": str(row_m["config_id"]),
                    "branch_mode": str(row_m["branch_mode"]),
                    "failure_category": "fp_budget_exceeded",
                    "count": int(row_m.get("fp", 0)),
                    "detail": f"fp_per_1000={row_m.get('fp_per_1000')}",
                    "recommendation": "Investigate cross-machine location/scale mismatch or negative source transfer",
                }
            )

    return {
        "fold_id": fold_id,
        "machine": mc,
        "metric_rows": metric_rows,
        "cold_rows": cold_rows,
        "onboard_rows": onboard_rows,
        "coverage_rows": coverage_rows,
        "weak_rows": weak_rows,
        "failure_rows": failure_rows,
    }


def _build_v2_repro_check(
    machine_df: pd.DataFrame,
    transfer_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, bool]:
    """Compare Scenario H G1_local_T2 A_rt_r20 and FPCA+A metrics against v2_repro_expected."""
    exp = transfer_cfg.get("f3_evaluation", {}).get("v2_repro_expected", {})
    rows: list[dict[str, Any]] = []
    full_h = machine_df[(machine_df["scenario"] == "H") & (machine_df["eval_window"] == "FULL_ONBOARDING")] if not machine_df.empty else pd.DataFrame()

    for mc, exp_mc in exp.get("G1_T2_A_rt", {}).items():
        sub = full_h[(full_h["machine"] == str(mc)) & (full_h["policy_id"] == "G1_local_T2") & (full_h["config_id"] == "A_rt_r20") & (full_h["branch_mode"] == "standalone")]
        if sub.empty:
            rows.append({"check": f"H_G1_T2_A_rt_{mc}", "expected": json.dumps(exp_mc), "actual": "missing", "exact_match": False})
            continue
        r = sub.iloc[0]
        act = {
            "first_hit": int(r["first_hit"]),
            "first_tires": int(r["first_tires"]),
            "fp": int(r["fp"]),
            "scorable": int(r["norm_scorable"]),
        }
        match = all(int(act[k]) == int(exp_mc[k]) for k in ("first_hit", "first_tires", "fp", "scorable"))
        rows.append({"check": f"H_G1_T2_A_rt_{mc}", "expected": json.dumps(exp_mc, sort_keys=True), "actual": json.dumps(act, sort_keys=True), "exact_match": bool(match)})

    exp_fpca = exp.get("G1_T2_FPCA_plus_A", {})
    if exp_fpca:
        sub_f = full_h[(full_h["machine"] == "POOLED_DEV") & (full_h["policy_id"] == "G1_local_T2") & (full_h["config_id"] == "D_temp_pc3_joint") & (full_h["branch_mode"] == "fpca_plus_a")]
        if sub_f.empty:
            rows.append({"check": "H_G1_T2_FPCA_plus_A_POOLED", "expected": json.dumps(exp_fpca), "actual": "missing", "exact_match": False})
        else:
            rf = sub_f.iloc[0]
            act_f = {
                "pooled_first_hit": int(rf["first_hit"]),
                "pooled_first_tires": int(rf["first_tires"]),
                "pooled_fp": int(rf["fp"]),
                "pooled_scorable": int(rf["norm_scorable"]),
            }
            match_f = all(int(act_f[k]) == int(exp_fpca[k]) for k in ("pooled_first_hit", "pooled_first_tires", "pooled_fp", "pooled_scorable"))
            rows.append({"check": "H_G1_T2_FPCA_plus_A_POOLED", "expected": json.dumps(exp_fpca, sort_keys=True), "actual": json.dumps(act_f, sort_keys=True), "exact_match": bool(match_f)})

    repro_df = pd.DataFrame(rows)
    all_ok = bool(repro_df["exact_match"].all()) if not repro_df.empty else False
    return repro_df, all_ok


def _evaluate_f3_selection_gates(
    machine_df: pd.DataFrame,
    onboard_df: pd.DataFrame,
    weak_df: pd.DataFrame,
    repro_ok: bool,
    transfer_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly evaluate F3 selection and exit rules without tuning or threshold relaxation."""
    f3_cfg = transfer_cfg["f3_evaluation"]
    min_weeks = int(f3_cfg.get("min_repeat_gain_weeks", 2))
    target_fp = float(f3_cfg.get("target_fp_per_1000", 5.0))
    dev_mcs = [str(m) for m in transfer_cfg["scope"]["dev_machines"]]

    def _audit_candidate(
        *,
        candidate_id: str,
        scenario: str,
        policy_id: str,
        config_id: str,
        branch_mode: str,
        ref_scenario: str,
        ref_policy: str,
        ref_config: str,
        ref_branch_mode: str,
        is_w_branch: bool,
        is_zero_history_g: bool,
        is_baseline_ctrl: bool = False,
    ) -> dict[str, Any]:
        sub_all = machine_df[
            (machine_df["scenario"] == scenario)
            & (machine_df["policy_id"] == policy_id)
            & (machine_df["config_id"] == config_id)
            & (machine_df["branch_mode"] == branch_mode)
        ]
        ref_all = machine_df[
            (machine_df["scenario"] == ref_scenario)
            & (machine_df["policy_id"] == ref_policy)
            & (machine_df["config_id"] == ref_config)
            & (machine_df["branch_mode"] == ref_branch_mode)
        ]
        full_mc = sub_all[(sub_all["eval_window"] == "FULL_ONBOARDING") & (sub_all["machine"].isin(dev_mcs))]
        ref_full_mc = ref_all[(ref_all["eval_window"] == "FULL_ONBOARDING") & (ref_all["machine"].isin(dev_mcs))]
        reasons: list[str] = []

        if len(full_mc) < len(dev_mcs) or len(ref_full_mc) < len(dev_mcs):
            reasons.append("incomplete_dev_machine_coverage")
            return {
                "candidate_id": candidate_id,
                "scenario": scenario,
                "policy_id": policy_id,
                "config_id": config_id,
                "branch_mode": branch_mode,
                "is_baseline_ctrl": is_baseline_ctrl,
                "passed_all_gates": False,
                "rejection_reasons": reasons,
            }

        mc_map = {str(r["machine"]): r for r in full_mc.to_dict(orient="records")}
        ref_map = {str(r["machine"]): r for r in ref_full_mc.to_dict(orient="records")}

        # 1. Deployment / unmanned audit gate on policy_id.
        aud_sub = onboard_df[
            (onboard_df["scenario"] == ("H" if scenario == "H" else "Z"))
            & (onboard_df["policy_id"] == policy_id)
            & (onboard_df["eval_window"] == "FULL_ONBOARDING")
            & (onboard_df["machine"].isin(dev_mcs))
        ]
        if not aud_sub.empty and "audit_all_passed" in aud_sub.columns:
            aud_flags = [v for v in (_parse_bool_flag_v3(x) for x in aud_sub["audit_all_passed"].tolist()) if v is not None]
            manual_vals = aud_sub["manual_intervention_count"].dropna()
            if (aud_flags and not all(aud_flags)) or (
                not manual_vals.empty and int(manual_vals.astype(int).max()) > 0
            ):
                reasons.append("unmanned_deployment_audit_failed")

        # 2. Check applicability if W branch.
        if is_w_branch and not weak_df.empty:
            w_sub = weak_df[
                (weak_df["scenario"] == scenario)
                & (weak_df["config_id"] == config_id.replace("A_rt_r20+", ""))
                & (weak_df["branch_mode"] == branch_mode)
                & (weak_df["machine"].isin(dev_mcs))
            ]
            w_flags = [_parse_bool_flag_v3(x) for x in w_sub["fit_applicable"].tolist()] if not w_sub.empty else []
            if w_sub.empty or not w_flags or not all(v is True for v in w_flags):
                reasons.append("w_branch_not_applicable_on_all_dev_machines")

        # 3. Every dev machine safety: FP <= target_fp, no lost first tires vs ref, coverage not degraded.
        worst_fp_rate = 0.0
        gain_machines = 0
        lost_total = 0
        gained_total = 0
        missed_wait_total = 0
        med_leads: list[float] = []
        for mc in dev_mcs:
            rc = mc_map[mc]
            rr = ref_map[mc]
            raw_mw = rc.get("first_missed_waiting", 0)
            missed_wait_total += 0 if (raw_mw is None or pd.isna(raw_mw)) else int(raw_mw)
            fp_r = float(rc["fp_per_1000"])
            if math.isfinite(fp_r):
                worst_fp_rate = max(worst_fp_rate, fp_r)
            else:
                worst_fp_rate = float("inf")
            if not math.isfinite(fp_r) or fp_r > target_fp:
                reasons.append(f"fp_budget_failed:{mc}={fp_r}")

            if int(rc["first_hit"]) < int(rr["first_hit"]):
                reasons.append(f"lost_first_hit_vs_ref:{mc}({rc['first_hit']}<{rr['first_hit']})")
            lost_mc = len(_parse_event_ids_v3(rc.get("lost_first_event_ids", "")))
            lost_total += lost_mc
            if lost_mc > 0:
                reasons.append(f"lost_paired_first_event:{mc}")
            gain_mc = len(_parse_event_ids_v3(rc.get("gained_first_event_ids", "")))
            gained_total += gain_mc
            if int(rc["norm_scorable"]) < int(rr["norm_scorable"]):
                reasons.append(f"coverage_drop:{mc}({rc['norm_scorable']}<{rr['norm_scorable']})")

            lead_mc = float(rc.get("median_earlier_vs_ref_s", float("nan")))
            if math.isfinite(lead_mc):
                med_leads.append(lead_mc)

            # Machine improved on hit, FP, or paired median lead.
            imp_hit = int(rc["first_hit"]) > int(rr["first_hit"])
            imp_fp = float(rc["fp_per_1000"]) < float(rr["fp_per_1000"]) and int(rc["fp"]) < int(rr["fp"])
            imp_lead = math.isfinite(lead_mc) and lead_mc > 0.0
            if imp_hit or imp_fp or imp_lead:
                gain_machines += 1

        if is_w_branch and gained_total > 0:
            # Rule: if improvement exists ONLY on CU119, treat as clue only and reject selection.
            gained_on = [mc for mc in dev_mcs if _parse_event_ids_v3(mc_map[mc].get("gained_first_event_ids", ""))]
            if gained_on == ["CU119"] and gain_machines < 2:
                reasons.append("cu119_single_machine_clue_only")

        if is_zero_history_g and not is_w_branch:
            # Also check post-ready common interval vs H:G1_local_T2 does not lose post-ready first tires.
            comm_h = sub_all[(sub_all["eval_window"] == "COMMON_READY_VS_H_G1_T2") & (sub_all["machine"].isin(dev_mcs))]
            for cr in comm_h.to_dict(orient="records"):
                if _parse_event_ids_v3(cr.get("lost_first_event_ids", "")):
                    reasons.append(f"post_ready_lost_first_vs_H:{cr['machine']}")

        # 4. Weekly repeatability across non-overlapping windows W1..W4.
        clean_gain_weeks = 0
        week_details: list[dict[str, Any]] = []
        for w_name, _, _ in WEEKLY_WINDOWS_V3:
            wc = sub_all[(sub_all["eval_window"] == w_name) & (sub_all["machine"].isin(dev_mcs))]
            wr = ref_all[(ref_all["eval_window"] == w_name) & (ref_all["machine"].isin(dev_mcs))]
            if len(wc) < len(dev_mcs) or len(wr) < len(dev_mcs):
                continue
            w_lost = 0
            w_cov_drop = 0
            w_fp_fail = 0
            wc_sum_fh = int(wc["first_hit"].sum())
            wr_sum_fh = int(wr["first_hit"].sum())
            wc_sum_fp = int(wc["fp"].sum())
            wr_sum_fp = int(wr["fp"].sum())
            wc_sum_sc = int(wc["norm_scorable"].sum())
            wr_sum_sc = int(wr["norm_scorable"].sum())
            for r_c, r_r in zip(
                wc.sort_values("machine").to_dict(orient="records"),
                wr.sort_values("machine").to_dict(orient="records"),
                strict=True,
            ):
                if int(r_c["first_hit"]) < int(r_r["first_hit"]):
                    w_lost += 1
                if int(r_c["norm_scorable"]) < int(r_r["norm_scorable"]):
                    w_cov_drop += 1
                if int(r_c["norm_scorable"]) > 0 and float(r_c["fp_per_1000"]) > target_fp:
                    w_fp_fail += 1
            w_rate_c = (1000.0 * wc_sum_fp / float(wc_sum_sc)) if wc_sum_sc > 0 else float("nan")
            w_rate_r = (1000.0 * wr_sum_fp / float(wr_sum_sc)) if wr_sum_sc > 0 else float("nan")
            w_leads = [float(v) for v in wc["median_earlier_vs_ref_s"].to_numpy(dtype=np.float64) if math.isfinite(float(v))]
            w_med_lead = float(np.median(w_leads)) if w_leads else float("nan")

            strictly_better = (
                (wc_sum_fh > wr_sum_fh)
                or (wc_sum_fp < wr_sum_fp and math.isfinite(w_rate_c) and math.isfinite(w_rate_r) and w_rate_c < w_rate_r)
                or (math.isfinite(w_med_lead) and w_med_lead > 0.0)
            )
            week_ok = bool(w_lost == 0 and w_cov_drop == 0 and w_fp_fail == 0 and strictly_better)
            if week_ok:
                clean_gain_weeks += 1
            week_details.append({"window": w_name, "clean_gain": week_ok, "fh_delta": wc_sum_fh - wr_sum_fh, "fp_delta": wc_sum_fp - wr_sum_fp})

        if clean_gain_weeks < min_weeks:
            reasons.append(f"weekly_repeat_gain_insufficient:{clean_gain_weeks}<{min_weeks}")

        if not repro_ok and not is_baseline_ctrl:
            reasons.append("v2_repro_baseline_mismatch")

        pool_fp_tot = sum(int(mc_map[m]["fp"]) for m in dev_mcs)
        pool_sc_tot = sum(int(mc_map[m]["norm_scorable"]) for m in dev_mcs)
        pool_fp_rate = (1000.0 * pool_fp_tot / float(pool_sc_tot)) if pool_sc_tot > 0 else float("nan")

        return {
            "candidate_id": candidate_id,
            "scenario": scenario,
            "policy_id": policy_id,
            "config_id": config_id,
            "branch_mode": branch_mode,
            "is_baseline_ctrl": is_baseline_ctrl,
            "passed_all_gates": bool(len(reasons) == 0),
            "rejection_reasons": reasons,
            "clean_gain_weeks": int(clean_gain_weeks),
            "gain_machines": int(gain_machines),
            "pooled_first_hit": sum(int(mc_map[m]["first_hit"]) for m in dev_mcs),
            "pooled_first_tires": sum(int(mc_map[m]["first_tires"]) for m in dev_mcs),
            "pooled_fp": int(pool_fp_tot),
            "pooled_norm_scorable": int(pool_sc_tot),
            "pooled_fp_per_1000": round(pool_fp_rate, 4) if math.isfinite(pool_fp_rate) else float("nan"),
            "worst_machine_fp_per_1000": round(worst_fp_rate, 4) if math.isfinite(worst_fp_rate) else float("nan"),
            "missed_waiting_first_tires": int(missed_wait_total),
            "median_earlier_vs_ref_s": round(float(np.median(med_leads)), 4) if med_leads else float("nan"),
            "week_details": week_details,
        }

    audits: list[dict[str, Any]] = []
    # Fixed v2 reference comparison (H: FPCA+A vs H: A_rt_r20).
    audits.append(
        _audit_candidate(
            candidate_id="H|G1_local_T2|D_temp_pc3_joint",
            scenario="H",
            policy_id="G1_local_T2",
            config_id="D_temp_pc3_joint",
            branch_mode="fpca_plus_a",
            ref_scenario="H",
            ref_policy="G1_local_T2",
            ref_config="A_rt_r20",
            ref_branch_mode="standalone",
            is_w_branch=False,
            is_zero_history_g=False,
            is_baseline_ctrl=True,
        )
    )
    # G-line v3 zero-history candidates compared against synchronized zero-history G1_local_T2.
    for pid_g in ("G0_source_frozen", "G2_shared_blend", "G3_shared_to_local_T2"):
        audits.append(
            _audit_candidate(
                candidate_id=f"Z|{pid_g}|A_rt_r20",
                scenario="Z",
                policy_id=pid_g,
                config_id="A_rt_r20",
                branch_mode="standalone",
                ref_scenario="Z",
                ref_policy="G1_local_T2",
                ref_config="A_rt_r20",
                ref_branch_mode="standalone",
                is_w_branch=False,
                is_zero_history_g=True,
            )
        )
    audits.append(
        _audit_candidate(
            candidate_id="Z|G3_shared_to_local_T2|D_temp_pc3_joint_with_A_startup",
            scenario="Z",
            policy_id="G3_shared_to_local_T2",
            config_id="D_temp_pc3_joint_with_A_startup",
            branch_mode="g3_fpca_with_a_startup",
            ref_scenario="Z",
            ref_policy="G1_local_T2",
            ref_config="A_rt_r20",
            ref_branch_mode="standalone",
            is_w_branch=False,
            is_zero_history_g=True,
        )
    )
    # W-line v3 candidates in H compared against H: G1_local_T2 A_rt_r20.
    for w_cid in ("W1_valve_peak", "W1_valve_cost_30s", "W2_press_recovery", "W3_joint_w1_w2"):
        audits.append(
            _audit_candidate(
                candidate_id=f"H|G1_local_T2|A_rt_r20+{w_cid}",
                scenario="H",
                policy_id="G1_local_T2",
                config_id=f"A_rt_r20+{w_cid}",
                branch_mode="A_plus_W_strong_first",
                ref_scenario="H",
                ref_policy="G1_local_T2",
                ref_config="A_rt_r20",
                ref_branch_mode="standalone",
                is_w_branch=True,
                is_zero_history_g=False,
            )
        )

    qualifying_v3 = [a for a in audits if (not a["is_baseline_ctrl"]) and bool(a["passed_all_gates"])]
    qualifying_v3.sort(
        key=lambda a: (
            int(a.get("missed_waiting_first_tires", 999999)),
            float(a.get("worst_machine_fp_per_1000", 999999.0)),
            -(float(a["median_earlier_vs_ref_s"]) if math.isfinite(float(a.get("median_earlier_vs_ref_s", float("nan")))) else 0.0),
        )
    )
    selected = qualifying_v3[0] if qualifying_v3 else None
    gate_passed = bool(selected is not None and repro_ok)
    return {
        "f3_selection_gate_passed": gate_passed,
        "frozen_candidate_id": str(selected["candidate_id"]) if gate_passed and selected is not None else "NONE",
        "repro_ok": bool(repro_ok),
        "qualifying_v3_candidates": [a["candidate_id"] for a in qualifying_v3],
        "candidate_audits": audits,
    }


def _resolve_run_dir(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> Path:
    base_dir = output_dir if output_dir is not None else (root / str(transfer_cfg["outputs"]["experiments_dir"]))
    if run_id is not None and str(run_id).strip():
        return base_dir / str(run_id).strip()
    if output_dir is not None:
        return output_dir
    cfg_run_id = str(transfer_cfg.get("f3_evaluation", {}).get("run_id", "default_v3")).strip() or "default_v3"
    return base_dir / cfg_run_id


def run_dev_replay_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run F1+F3 3-machine development integration with fingerprinted checkpoints & save-before-join."""
    t_wall0 = time.perf_counter()
    dev_machines = [str(m).strip().upper() for m in transfer_cfg["scope"]["dev_machines"]]
    assert_v3_dev_scope_allowed(dev_machines, transfer_cfg)
    seed = int(transfer_cfg.get("seed", 42))

    run_dir = _resolve_run_dir(root, transfer_cfg, output_dir=output_dir, run_id=run_id)
    out_cfg = transfer_cfg["outputs"]
    ckpt_root = run_dir / str(out_cfg.get("checkpoints_subdir", "checkpoints"))
    pred_root = run_dir / str(out_cfg.get("predictions_subdir", "predictions"))
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pred_root.mkdir(parents=True, exist_ok=True)

    # Load dev telemetries and strip truth labels strictly upfront into LabelStoreV3.
    blind_by_mc: dict[str, MachineTelemetry] = {}
    labels_by_mc: dict[str, LabelStoreV3] = {}
    for mc in dev_machines:
        raw_tel = load_dev_telemetry_v3(mc, root, transfer_cfg, core_cfg)
        b_tel, l_store = split_telemetry_and_labels_v3(raw_tel, mc, core_cfg)
        blind_by_mc[mc] = b_tel
        labels_by_mc[mc] = l_store
        del raw_tel
    gc.collect()

    fp_info = compute_replay_fingerprint_v3(
        root, transfer_cfg, core_cfg, blind_tel_by_machine=blind_by_mc, seed=seed
    )
    fp_sha = str(fp_info["fingerprint_sha256"])
    bcd_mods = load_v3_bcd_modules(transfer_cfg)

    folds = [
        F1FoldSpec(
            fold_id=int(f["fold_id"]),
            source_machines=tuple(str(s) for s in f["source_machines"]),
            target_machine=str(f["target_machine"]),
        )
        for f in transfer_cfg["f1_splits"]["outer_folds"]
    ]

    all_metrics: list[dict[str, Any]] = []
    all_cold: list[dict[str, Any]] = []
    all_onboard: list[dict[str, Any]] = []
    all_cov: list[dict[str, Any]] = []
    all_weak: list[dict[str, Any]] = []
    all_fail: list[dict[str, Any]] = []
    cap_parts: list[pd.DataFrame] = []
    pred_parquet_paths: list[str] = []
    resumed_folds: list[int] = []

    for idx_f, fold in enumerate(folds):
        f_tag = f"fold_{fold.fold_id}_{fold.target_machine}"
        f_dir = ckpt_root / f_tag
        f_dir.mkdir(parents=True, exist_ok=True)
        blind_pkl = f_dir / "stage_blind.pkl"
        blind_done = f_dir / "stage_blind.done.json"
        eval_pkl = f_dir / "stage_eval.pkl"
        eval_done = f_dir / "stage_eval.done.json"
        pred_pq = pred_root / f"{f_tag}_decisions_before_labels.parquet"

        label_digest = _hash_label_store(labels_by_mc[fold.target_machine])
        blind_ok = False
        blind_state: dict[str, Any] | None = None
        if resume:
            meta_b = _read_json_safe(blind_done)
            if (
                meta_b is not None
                and str(meta_b.get("fingerprint_sha256", "")) == fp_sha
                and bool(meta_b.get("label_blind_complete", False))
                and blind_pkl.exists()
                and pred_pq.exists()
            ):
                with blind_pkl.open("rb") as fh:
                    blind_state = pickle.load(fh)
                blind_ok = True
                LOGGER.info("[%s] Resumed label-blind checkpoint (fingerprint match)", f_tag)

        if not blind_ok or blind_state is None:
            LOGGER.info("[%s] Computing label-blind F1/F3 pipeline (sources=%s)", f_tag, fold.source_machines)
            blind_state = _run_fold_label_blind_v3(
                fold,
                blind_by_mc,
                core_cfg,
                transfer_cfg,
                bcd_mods,
                run_capacity=(idx_f == 0),
                seed=seed,
            )
            # Save predictions strictly BEFORE label joining.
            _atomic_to_parquet(blind_state["pred_parquet_df"], pred_pq)
            blind_save = {k: v for k, v in blind_state.items() if k != "pred_parquet_df"}
            _atomic_write_pickle(blind_save, blind_pkl)
            _atomic_write_text(
                blind_done,
                json.dumps(
                    {
                        "fold_id": fold.fold_id,
                        "fingerprint_sha256": fp_sha,
                        "label_blind_complete": True,
                        "predictions_saved_before_labels": True,
                        "n_pred_rows": int(len(blind_state["pred_parquet_df"])),
                    },
                    indent=2,
                ),
            )
            blind_state = blind_save

        pred_parquet_paths.append(str(pred_pq))
        cdf = blind_state.get("capacity_df")
        if isinstance(cdf, pd.DataFrame) and not cdf.empty:
            cap_parts.append(cdf)

        eval_ok = False
        eval_state: dict[str, Any] | None = None
        if resume and blind_ok:
            meta_e = _read_json_safe(eval_done)
            if (
                meta_e is not None
                and str(meta_e.get("fingerprint_sha256", "")) == fp_sha
                and str(meta_e.get("label_digest", "")) == label_digest
                and bool(meta_e.get("eval_complete", False))
                and eval_pkl.exists()
            ):
                with eval_pkl.open("rb") as fh:
                    eval_state = pickle.load(fh)
                eval_ok = True
                resumed_folds.append(fold.fold_id)
                LOGGER.info("[%s] Resumed post-hoc eval checkpoint", f_tag)

        if not eval_ok or eval_state is None:
            eval_state = _evaluate_fold_posthoc_v3(
                blind_state,
                labels_by_mc[fold.target_machine],
                transfer_cfg,
                seed=seed,
            )
            _atomic_write_pickle(eval_state, eval_pkl)
            _atomic_write_text(
                eval_done,
                json.dumps(
                    {
                        "fold_id": fold.fold_id,
                        "fingerprint_sha256": fp_sha,
                        "label_digest": label_digest,
                        "eval_complete": True,
                    },
                    indent=2,
                ),
            )

        all_metrics.extend(eval_state["metric_rows"])
        all_cold.extend(eval_state["cold_rows"])
        all_onboard.extend(eval_state["onboard_rows"])
        all_cov.extend(eval_state["coverage_rows"])
        all_weak.extend(eval_state["weak_rows"])
        all_fail.extend(eval_state["failure_rows"])
        del blind_state, eval_state
        gc.collect()

    # Pool dev machine metrics by (scenario, policy_id, config_id, branch_mode, eval_window, onboarding_start_day).
    # Exclude heterogeneous single_source_diag rows whose source pairs differ across folds and would double-count target tires.
    pool_groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in all_metrics:
        if str(row.get("branch_mode", "")) == "single_source_diag":
            continue
        if str(row.get("machine", "")) in dev_machines:
            k_p = (
                str(row.get("scenario", "")),
                str(row.get("policy_id", "")),
                str(row.get("config_id", "")),
                str(row.get("branch_mode", "")),
                str(row.get("eval_window", "")),
                str(row.get("onboarding_start_day", "")),
            )
            pool_groups.setdefault(k_p, []).append(row)

    pooled_rows = [_pool_machine_summary_rows_v3(grp, transfer_cfg, label="POOLED_DEV") for grp in pool_groups.values() if grp]
    all_metrics.extend(pooled_rows)

    # Also pool onboarding summary rows on FULL_ONBOARDING / COMMON_READY (excluding single_source_diag).
    onb_groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in all_onboard:
        if str(row.get("branch_mode", "")) == "single_source_diag":
            continue
        if str(row.get("machine", "")) in dev_machines:
            k_o = (
                str(row.get("scenario", "")),
                str(row.get("policy_id", "")),
                str(row.get("config_id", "")),
                str(row.get("branch_mode", "")),
                str(row.get("eval_window", "")),
                str(row.get("onboarding_start_day", row.get("start_day", ""))),
            )
            onb_groups.setdefault(k_o, []).append(row)
    for grp in onb_groups.values():
        p_o = _pool_machine_summary_rows_v3(grp, transfer_cfg, label="POOLED_DEV")
        p_o["onboarding_start_day"] = int(grp[0].get("onboarding_start_day", grp[0].get("start_day", -1)))
        p_o["start_day"] = int(grp[0].get("start_day", grp[0].get("onboarding_start_day", -1)))
        p_o["audit_all_passed"] = all(bool(r.get("audit_all_passed", False)) for r in grp if r.get("audit_all_passed") is not None)
        p_o["manual_intervention_count"] = max((int(r.get("manual_intervention_count", 0)) for r in grp), default=0)
        all_onboard.append(p_o)

    machine_df = pd.DataFrame(all_metrics)
    cold_df = pd.DataFrame(all_cold)
    onboard_df = pd.DataFrame(all_onboard)
    coverage_df = pd.DataFrame(all_cov)
    weak_df = pd.DataFrame(all_weak)
    failure_df = pd.DataFrame(all_fail)
    capacity_df = pd.concat(cap_parts, ignore_index=True) if cap_parts else pd.DataFrame(columns=list(CAPACITY_COLUMNS_V3))
    repro_df, repro_ok = _build_v2_repro_check(machine_df, transfer_cfg)
    f3_gate = _evaluate_f3_selection_gates(machine_df, onboard_df, weak_df, repro_ok, transfer_cfg)

    for ca in f3_gate.get("candidate_audits", []):
        if (not ca.get("is_baseline_ctrl")) and (not ca.get("passed_all_gates")):
            failure_df = pd.concat(
                [
                    failure_df,
                    pd.DataFrame(
                        [
                            {
                                "fold_id": 0,
                                "machine": "POOLED_DEV",
                                "scenario": ca["scenario"],
                                "policy_id": ca["policy_id"],
                                "config_id": ca["config_id"],
                                "branch_mode": ca["branch_mode"],
                                "failure_category": "f3_selection_gate_rejected",
                                "count": int(len(ca.get("rejection_reasons", []))),
                                "detail": "; ".join(ca.get("rejection_reasons", [])),
                                "recommendation": "Retain simpler G1-T2 or inspect root cause before freeze promotion",
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    _atomic_to_csv(onboard_df, run_dir / "onboarding.csv")
    _atomic_to_csv(machine_df, run_dir / "machine_metrics.csv")
    _atomic_to_csv(cold_df, run_dir / "cold_start.csv")
    _atomic_to_csv(weak_df, run_dir / "weak_signal_ablation.csv")
    _atomic_to_csv(coverage_df, run_dir / "coverage.csv")
    _atomic_to_csv(capacity_df, run_dir / "capacity.csv")
    _atomic_to_csv(failure_df, run_dir / "failure_cases.csv")
    _atomic_to_csv(repro_df, run_dir / "v2_repro_check.csv")

    replay_manifest = {
        "mode": "replay_dev",
        "interface_version_v3": INTERFACE_VERSION_V3,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "git_head": _read_git_head_readonly(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "seed": seed,
        "fingerprint_sha256": fp_sha,
        "source_sha256": fp_info["source_sha256"],
        "input_digests": fp_info["input_digests"],
        "dev_machines": dev_machines,
        "resumed_folds": resumed_folds,
        "predictions_before_labels_parquets": pred_parquet_paths,
        "v2_repro_ok": repro_ok,
        "v2_repro_rows": repro_df.to_dict(orient="records"),
        "f3_gate": f3_gate,
        "wall_elapsed_s": round(time.perf_counter() - t_wall0, 3),
    }
    _atomic_write_text(run_dir / "replay_manifest.json", json.dumps(replay_manifest, indent=2, ensure_ascii=False, default=str))

    return {
        "mode": "replay_dev",
        "run_dir": str(run_dir),
        "onboarding": onboard_df,
        "machine_metrics": machine_df,
        "cold_start": cold_df,
        "weak_signal_ablation": weak_df,
        "coverage": coverage_df,
        "capacity": capacity_df,
        "failure_cases": failure_df,
        "v2_repro_check": repro_df,
        "manifest": replay_manifest,
    }


def _read_csv_preserving_event_ids_v3(path: Path) -> pd.DataFrame:
    """Read CSV deliverable while preserving lost/gained event-ID columns as cleaned strings."""
    id_cols = ("lost_first_event_ids", "gained_first_event_ids")
    hdr = list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)
    col_dtype = {c: object for c in id_cols if c in hdr}
    df = pd.read_csv(path, encoding="utf-8", dtype=col_dtype)
    for col in id_cols:
        if col in df.columns:
            df[col] = df[col].map(_normalize_event_ids_str_v3)
    return df


def _read_replay_deliverables_v3(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read freeze-audit CSV deliverables cleanly for F3 exit gate verification."""
    return (
        _read_csv_preserving_event_ids_v3(run_dir / "machine_metrics.csv"),
        _read_csv_preserving_event_ids_v3(run_dir / "onboarding.csv"),
        _read_csv_preserving_event_ids_v3(run_dir / "weak_signal_ablation.csv"),
    )


def run_freeze_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate F3 exit rules over finished dev replay and freeze artifact manifest for F4 review."""
    run_dir = _resolve_run_dir(root, transfer_cfg, output_dir=output_dir, run_id=run_id)
    replay_manifest_path = run_dir / "replay_manifest.json"
    if not replay_manifest_path.exists():
        raise FileNotFoundError(f"Cannot freeze before --replay-dev completes: missing {replay_manifest_path}")
    replay_manifest = json.loads(replay_manifest_path.read_text(encoding="utf-8"))

    # Verify source/config hash consistency with the completed replay.
    dev_machines = [str(m).strip().upper() for m in transfer_cfg["scope"]["dev_machines"]]
    assert_v3_dev_scope_allowed(dev_machines, transfer_cfg)
    blind_by_mc: dict[str, MachineTelemetry] = {}
    for mc in dev_machines:
        raw_tel = load_dev_telemetry_v3(mc, root, transfer_cfg, core_cfg)
        b_tel, _ = split_telemetry_and_labels_v3(raw_tel, mc, core_cfg)
        blind_by_mc[mc] = b_tel
        del raw_tel
    seed = int(transfer_cfg.get("seed", 42))
    cur_fp = compute_replay_fingerprint_v3(root, transfer_cfg, core_cfg, blind_tel_by_machine=blind_by_mc, seed=seed)
    if str(cur_fp["fingerprint_sha256"]) != str(replay_manifest.get("fingerprint_sha256", "")):
        raise RuntimeError(
            "Workspace/config/input fingerprint changed after --replay-dev; re-run --replay-dev before --freeze"
        )

    req_csvs = ("onboarding.csv", "machine_metrics.csv", "cold_start.csv", "weak_signal_ablation.csv", "coverage.csv", "capacity.csv", "failure_cases.csv")
    missing_csvs = [f for f in req_csvs if not (run_dir / f).exists()]
    if missing_csvs:
        raise FileNotFoundError(f"Missing required dev replay deliverables before freeze: {missing_csvs}")

    machine_df, onboard_df, weak_df = _read_replay_deliverables_v3(run_dir)
    repro_df, repro_ok = _build_v2_repro_check(machine_df, transfer_cfg)
    f3_gate = _evaluate_f3_selection_gates(machine_df, onboard_df, weak_df, repro_ok, transfer_cfg)

    gate_passed = bool(f3_gate["f3_selection_gate_passed"])
    frozen_cand = str(f3_gate["frozen_candidate_id"])

    # Build fixed baseline summary snapshot from POOLED_DEV / per-machine Scenario H.
    fixed_baselines: dict[str, Any] = {}
    full_h = machine_df[(machine_df["scenario"] == "H") & (machine_df["eval_window"] == "FULL_ONBOARDING")]
    for pid_b, cid_b, bm_b, lbl_b in (
        ("G1_local_T0", "A_rt_r20", "standalone", "H_G1_local_T0_A_rt_r20"),
        ("G1_local_T2", "A_rt_r20", "standalone", "H_G1_local_T2_A_rt_r20"),
        ("G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a", "H_G1_local_T2_FPCA_plus_A"),
    ):
        sub_b = full_h[(full_h["machine"] == "POOLED_DEV") & (full_h["policy_id"] == pid_b) & (full_h["config_id"] == cid_b) & (full_h["branch_mode"] == bm_b)]
        if not sub_b.empty:
            rb = sub_b.iloc[0]
            fixed_baselines[lbl_b] = {
                "first_hit": int(rb["first_hit"]),
                "first_tires": int(rb["first_tires"]),
                "fp": int(rb["fp"]),
                "norm_scorable": int(rb["norm_scorable"]),
                "fp_per_1000": float(rb["fp_per_1000"]),
                "meets_fp_budget": bool(rb["meets_fp_budget"]),
            }

    manifest = {
        "mode": "freeze",
        "interface_version_v3": INTERFACE_VERSION_V3,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "git_head": _read_git_head_readonly(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "seed": seed,
        "fingerprint_sha256": cur_fp["fingerprint_sha256"],
        "source_sha256": cur_fp["source_sha256"],
        "input_digests": cur_fp["input_digests"],
        "config_snapshot": {
            "transfer_cfg": json.loads(json.dumps(dict(transfer_cfg), default=str)),
            "core_cfg": json.loads(json.dumps(dict(core_cfg), default=str)),
        },
        "completed_steps": ["check_contract", "replay_dev", "freeze"],
        "fixed_baselines": fixed_baselines,
        "v2_repro_ok": repro_ok,
        "v2_repro_rows": repro_df.to_dict(orient="records"),
        "f3_selection_gate_passed": gate_passed,
        "frozen_candidate_id": frozen_cand,
        "independent_review_passed": False,
        "independent_review_signoff": "",
        "holdout_machine": str(transfer_cfg["scope"]["holdout_machine"]),
        "holdout_status": (
            "AWAITING_GROUP_E_INDEPENDENT_REVIEW"
            if gate_passed
            else "RETAIN_CU410_UNTOUCHED_F3_GATE_NOT_MET"
        ),
        "f3_gate_audit": f3_gate,
        "deliverables": {f: str(run_dir / f) for f in req_csvs},
    }
    manifest_path = run_dir / "freeze_manifest.json"
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    # Also mirror freeze_manifest.json at base experiments_dir so default `--holdout` checks find it cleanly.
    base_exp = root / str(transfer_cfg["outputs"]["experiments_dir"])
    if run_dir.resolve() != base_exp.resolve():
        _atomic_write_text(base_exp / "freeze_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, default=str))

    return {
        "mode": "freeze",
        "run_dir": str(run_dir),
        "freeze_manifest_path": str(manifest_path),
        "manifest": manifest,
    }


def run_holdout_v3(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    freeze_manifest_path: Path,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Hard-gated F4 CU410 one-shot holdout evaluation (blocked until F3 gate + Group E review)."""
    req_review = bool(transfer_cfg["scope"].get("holdout_requires_independent_review", True))
    manifest = assert_holdout_gate_satisfied(
        freeze_manifest_path,
        root,
        require_independent_review=req_review,
    )
    seed = int(manifest.get("seed", transfer_cfg.get("seed", 42)))
    frozen_cand = str(manifest["frozen_candidate_id"])
    cand_parts = frozen_cand.split("|")
    if len(cand_parts) != 3:
        raise ValueError(f"Invalid frozen_candidate_id format in manifest: {frozen_cand!r}")
    _, cand_pid, cand_cid = cand_parts

    # Load 3 dev sources (strictly day < 6 unlabeled) and CU410 holdout stream.
    dev_mcs = [str(m).strip().upper() for m in transfer_cfg["scope"]["dev_machines"]]
    assert_v3_dev_scope_allowed(dev_mcs, transfer_cfg)
    raw_hold = load_holdout_telemetry_v3(
        root,
        transfer_cfg,
        core_cfg,
        freeze_manifest_path,
        require_independent_review=req_review,
    )
    blind_hold, hold_labels = split_telemetry_and_labels_v3(raw_hold, "CU410_TGT", core_cfg)
    del raw_hold

    f1_cfg = transfer_cfg["f1_splits"]
    fit_end = int(f1_cfg["fit_end_day"])
    cal_end = int(f1_cfg["cal_end_day"])
    eval_start = int(f1_cfg["eval_start_day"])
    min_res_floor = float(transfer_cfg["f0_contract"].get("resolution_min_floor", 0.05))

    src_fit_ins: dict[str, TransferInputV3] = {}
    src_cal_ins: dict[str, TransferInputV3] = {}
    src_refs: list[FitJointReference] = []
    for idx_s, mc_s in enumerate(dev_mcs, start=1):
        sk_s = f"F4_SRC{idx_s}"
        rtel_s = load_dev_telemetry_v3(mc_s, root, transfer_cfg, core_cfg)
        btel_s, _ = split_telemetry_and_labels_v3(rtel_s, sk_s, core_cfg)
        del rtel_s
        fm = btel_s.days < fit_end
        cm = (btel_s.days >= fit_end) & (btel_s.days < cal_end)
        fref_s = fit_transfer_reference_v3(btel_s, fm, core_cfg, state_key=sk_s)
        src_refs.append(fref_s)
        src_fit_ins[sk_s] = build_transfer_input_v3(btel_s, fref_s, core_cfg, state_key=sk_s, cycle_mask=fm, split_role="source_fit", fold_id=4, include_observations=True)
        src_cal_ins[sk_s] = build_transfer_input_v3(btel_s, fref_s, core_cfg, state_key=sk_s, cycle_mask=cm, split_role="source_cal", fold_id=4, include_observations=True)

    sk_t = "F4_TGT"
    ev_m = blind_hold.days >= eval_start
    h_fm = blind_hold.days < fit_end
    h_cm = (blind_hold.days >= fit_end) & (blind_hold.days < cal_end)
    h_fref = fit_transfer_reference_v3(blind_hold, h_fm, core_cfg, state_key=sk_t)
    z_fref = build_source_prior_fit_reference(src_refs, sk_t, temp_source_type=blind_hold.temp_source_type, valve_source=blind_hold.valve_source)

    h_fit_in = build_transfer_input_v3(blind_hold, h_fref, core_cfg, state_key=sk_t, cycle_mask=h_fm, split_role="hold_fit_h", fold_id=4, include_observations=True)
    h_cal_in = build_transfer_input_v3(blind_hold, h_fref, core_cfg, state_key=sk_t, cycle_mask=h_cm, split_role="hold_cal_h", fold_id=4, include_observations=True)
    h_ev_in = build_transfer_input_v3(blind_hold, h_fref, core_cfg, state_key=sk_t, cycle_mask=ev_m, split_role="hold_eval_h", fold_id=4, include_observations=True)
    z_ev_in = build_transfer_input_v3(blind_hold, z_fref, core_cfg, state_key=sk_t, cycle_mask=ev_m, split_role="hold_eval_z", fold_id=4, include_observations=True)

    bcd_mods = load_v3_bcd_modules(transfer_cfg)
    mod_b = bcd_mods["auto_reference_v3"]
    ref_policy = mod_b.make_auto_reference_policy()
    spec_map = {sp.policy_id: sp for sp in ref_policy.list_specs()}

    rt_model = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
    cfg_a_r20 = rt_model.list_configs()[0]
    a_fit_src = rt_model.fit(next(iter(src_fit_ins.values())), cfg_a_r20, seed=seed)
    a_fit_h = rt_model.fit(h_fit_in, cfg_a_r20, seed=seed)
    src_sums = [mod_b.build_source_reference_summary_v3(src_fit_ins[k], src_cal_ins[k], rt_model, cfg_a_r20, min_resolution_floor=min_res_floor, seed=seed) for k in src_fit_ins]
    t_hist_a = mod_b.build_target_history_seed_v3(h_fit_in, h_cal_in, rt_model, cfg_a_r20, min_resolution_floor=min_res_floor, seed=seed)

    hold_dir = (output_dir if output_dir is not None else (Path(manifest["run_dir"]) / str(transfer_cfg["outputs"].get("holdout_subdir", "holdout_cu410"))))
    hold_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = hold_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    frozen_recs: list[tuple[int, str, str, str, str, str, CycleDecisionV3]] = []
    runs: list[tuple[str, CycleDecisionV3, pd.DataFrame]] = []

    for pid in ("G1_local_T0", "G1_local_T2"):
        sp = spec_map[pid]
        rh = run_transfer_replay_v3(h_ev_in, rt_model, cfg_a_r20, ref_policy, sp, target_history=t_hist_a, scenario="H", fit_result=a_fit_h, seed=seed)
        rz = run_transfer_replay_v3(z_ev_in, rt_model, cfg_a_r20, ref_policy, sp, target_history=None, scenario="Z", fit_result=a_fit_src, seed=seed)
        frozen_recs.append((4, sk_t, "H", pid, cfg_a_r20.config_id, "fixed_control", rh.decisions))
        frozen_recs.append((4, sk_t, "Z", pid, cfg_a_r20.config_id, "fixed_control", rz.decisions))
        runs.extend([("H", rh.decisions, h_ev_in.cycles), ("Z", rz.decisions, z_ev_in.cycles)])

    if cand_pid in spec_map and cand_cid == "A_rt_r20":
        sp_c = spec_map[cand_pid]
        pr_c = ref_policy.fit_source_prior(src_sums, sp_c) if sp_c.family in ("G0", "G2", "G3") else None
        rz_c = run_transfer_replay_v3(z_ev_in, rt_model, cfg_a_r20, ref_policy, sp_c, prior=pr_c, scenario="Z", fit_result=a_fit_src, seed=seed)
        frozen_recs.append((4, sk_t, "Z", cand_pid, cand_cid, "frozen_candidate", rz_c.decisions))
        runs.append(("Z", rz_c.decisions, z_ev_in.cycles))
    elif cand_pid in spec_map and cand_cid in ("D_temp_pc3_joint", "D_temp_pc3_joint_with_A_startup"):
        fpca_hold = FPCAR20FallbackScorerV3(core_cfg)
        d_cfg_h = fpca_hold.list_configs()[0]
        fpca_fit_hh = fpca_hold.fit(h_fit_in, d_cfg_h, seed=seed)
        t_hist_hh = mod_b.build_target_history_seed_v3(h_fit_in, h_cal_in, fpca_hold, d_cfg_h, min_resolution_floor=min_res_floor, seed=seed)
        rh_c = run_transfer_replay_v3(h_ev_in, fpca_hold, d_cfg_h, ref_policy, spec_map["G1_local_T2"], target_history=t_hist_hh, scenario="H", fit_result=fpca_fit_hh, seed=seed)
        frozen_recs.append((4, sk_t, "H", cand_pid, cand_cid, "frozen_candidate", rh_c.decisions))
        runs.append(("H", rh_c.decisions, h_ev_in.cycles))
        if spec_map[cand_pid].family == "G3":
            rz_c, _ = _run_g3_fpca_with_a_fallback_z_v3(
                z_ev_in, rt_model, cfg_a_r20, fpca_hold, d_cfg_h, ref_policy, spec_map["G3_shared_to_local_T2"], spec_map["G1_local_T2"],
                mod_b.build_target_history_seed_v3, prior_a=ref_policy.fit_source_prior(src_sums, spec_map["G3_shared_to_local_T2"]),
                a_fit_result=a_fit_src, scenario="Z", seed=seed,
            )
            frozen_recs.append((4, sk_t, "Z", cand_pid, cand_cid, "frozen_candidate", rz_c.decisions))
            runs.append(("Z", rz_c.decisions, z_ev_in.cycles))

    elif cand_cid.startswith("A_rt_r20+W"):
        w_cid = cand_cid.split("+", 1)[1]
        mod_c = bcd_mods["compensation_v3"]
        comp_m = mod_c.make_compensation_model()
        w_cfg_map = {c.config_id: c for c in comp_m.list_configs()}
        if w_cid in w_cfg_map:
            alpha_w = float(transfer_cfg["g_reference_defaults"].get("alpha", 0.005))
            min_cal_n_w = int(transfer_cfg["g_reference_defaults"].get("min_cal_rank_n", 199))
            scale_fl = float(transfer_cfg["w_compensation_defaults"].get("scale_floor", 0.25))
            w_fit_h = comp_m.fit(h_fit_in, w_cfg_map[w_cid], seed=seed)
            rh_base = run_transfer_replay_v3(h_ev_in, rt_model, cfg_a_r20, ref_policy, spec_map["G1_local_T2"], target_history=t_hist_a, scenario="H", fit_result=a_fit_h, seed=seed)
            bun_w = mod_c.evaluate_supplement_branch_bundle_v3(
                rh_base.decisions, t_hist_a.fit_scores, t_hist_a.cal_scores, rh_base.decisions.max_score,
                h_fit_in, h_cal_in, h_ev_in, comp_m, w_fit_h, alpha=alpha_w, min_cal_rank_n=min_cal_n_w, scale_floor=scale_fl,
            )
            frozen_recs.append((4, sk_t, "H", cand_pid, cand_cid, "frozen_candidate", bun_w["merged"]))
            runs.append(("H", bun_w["merged"], h_ev_in.cycles))

    pred_df = _freeze_decisions_to_frame(frozen_recs)
    _atomic_to_parquet(pred_df, pred_dir / "cu410_predictions_before_labels.parquet")

    eval_rows: list[dict[str, Any]] = []
    for sc_lbl, dec_o, cyc_o in runs:
        s_o = dict(evaluate_transfer_decisions_v3(dec_o, hold_labels, cyc_o, transfer_cfg, onboarding_start_day=eval_start, seed=seed)["summary"])
        s_o["scenario"] = sc_lbl
        s_o["holdout_events_not_tire_count"] = True
        eval_rows.append(s_o)

    hold_df = pd.DataFrame(eval_rows)
    _atomic_to_csv(hold_df, hold_dir / "holdout_metrics.csv")
    hold_manifest = {
        "mode": "holdout",
        "holdout_machine": "CU410",
        "frozen_candidate_id": frozen_cand,
        "predictions_before_labels_parquet": str(pred_dir / "cu410_predictions_before_labels.parquet"),
        "rows": eval_rows,
    }
    _atomic_write_text(hold_dir / "holdout_manifest.json", json.dumps(hold_manifest, indent=2, ensure_ascii=False, default=str))
    return {"mode": "holdout", "holdout_dir": str(hold_dir), "metrics": hold_df, "manifest": hold_manifest}


__all__ = [
    "ALLOWED_DEV_MACHINES",
    "ARCHETYPE_NAMES_V3",
    "CAPACITY_COLUMNS_V3",
    "CAUSAL_OBS_COLUMNS_V3",
    "COLD_START_CYCLE_BINS",
    "DISABLED_V3_MACHINES",
    "F1_OUTER_FOLDS",
    "FORBIDDEN_INPUT_LABEL_COLS_V3",
    "FROZEN_CYCLE_KEY",
    "HOLDOUT_MACHINE",
    "INTERFACE_VERSION_V3",
    "NEW_MACHINE_WIRING_REQUIREMENTS",
    "OPTIONAL_SCORE_COLUMNS_V3",
    "PER_TIME_SCORE_COLUMNS_V3",
    "SEQUENCE_INPUT_COLUMNS_V3",
    "TRANSFER_CYCLE_META_COLUMNS_V3",
    "WEEKLY_WINDOWS_V3",
    "Z2_START_DAYS",
    "AutoRefDecisionV3",
    "AutoRefSpecV3",
    "AutoRefStateV3",
    "AutoRefUpdateRecordV3",
    "AutoReferencePolicyV3",
    "BaselineG1FixedPolicyV3",
    "CausalScorerV3",
    "ChannelMetadataV3",
    "CrossCycleSequenceModelV3",
    "CycleDecisionV3",
    "F1FoldSpec",
    "F1ScenarioSplitV3",
    "F1SyntheticWorldV3",
    "LabelStoreV3",
    "OnboardingAuditReportV3",
    "RealTimeRouteAModelV3",
    "SequenceFitResultV3",
    "SequenceScoreResultV3",
    "SourcePriorV3",
    "SourceReferenceSummaryV3",
    "TargetHistorySeedV3",
    "TransferInputV3",
    "TransferReplayResultV3",
    "TransferV3Fixture",
    "TransferableScorerV3",
    "V2ScorerAdapterV3",
    "ValveAuditProviderV3",
    "ValveChannelAuditV3",
    "Z2ReplayOutputV3",
    "aggregate_cycle_decisions_v3",
    "anonymize_transfer_input",
    "assert_holdout_gate_satisfied",
    "assert_v3_dev_scope_allowed",
    "build_causal_observation_frame_v3",
    "build_f1_scenario_splits",
    "build_not_applicable_score_frame_v3",
    "build_per_time_score_frame_v3",
    "build_source_prior_fit_reference",
    "build_transfer_input_v3",
    "check_bcd_modules_available",
    "compute_day_block_bootstrap_fp",
    "compute_whole_cycle_max_scores_v3",
    "estimate_measurement_resolution",
    "evaluate_transfer_decisions_v3",
    "export_synthetic_transfer_samples",
    "extract_sequence_input_from_scores_v3",
    "fit_transfer_reference_v3",
    "load_dev_telemetry_v3",
    "load_holdout_telemetry_v3",
    "load_transfer_v3_config",
    "make_f1_synthetic_fold_fixture",
    "make_transfer_v3_fixture",
    "make_truncated_transfer_samples",
    "merge_supplement_branch_decisions_v3",
    "run_contract_check_v3",
    "run_transfer_replay_v3",
    "split_telemetry_and_labels_v3",
    "validate_per_time_scores_v3",
    "FPCAR20FallbackScorerV3",
    "TRACKED_V3_SOURCE_FILES",
    "compute_replay_fingerprint_v3",
    "load_v3_bcd_modules",
    "run_dev_replay_v3",
    "run_freeze_v3",
    "run_holdout_v3",
    "validate_telemetry_temporal_consistency",
    "verify_future_batch_and_label_invariance",
    "verify_interleaved_state_isolation",
    "verify_restart_resume_invariance",
    "verify_stranger_id_invariance",
    "verify_transfer_prefix_invariance",
    "verify_zero_history_target_isolation",
]
