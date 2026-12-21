"""Fourth-round (v4) cross-machine reference, P4A TP-link weak-leak, and regime-stress contracts.

依赖方向与隔离铁律（B / C / D 必读）
--------------------------------------
1. 单向依赖有向无环图（DAG）：
   - 本模块（A：`evaluation/transfer_v4.py`）仅导入既有基础与 v3 契约模块
     （``evaluation/transfer_v3.py``、``evaluation/replay_v2.py``、``evaluation/joint_selection.py``、
     ``features/joint_inputs.py``、``models/stage_selection.py``），顶层严禁静态导入任何 B/C/D 模块
     （仅在第三步联调加载器 ``load_v4_bcd_modules`` 中按需延迟 ``importlib`` 导入）。
   - B（``models/reference_v4.py``）、C（``features/weak_leak_v4.py``、``models/weak_leak_v4.py``）、
     D（``models/regime_guard_v4.py``、``evaluation/regime_stress_v4.py``）仅可从本模块及
     ``transfer_v3`` / ``joint_inputs`` / ``replay_v2`` / ``stage_selection`` 导入共享数据结构、
     常量、Protocol 与校验器，三方之间严禁互相导入。
2. 标签、机号与数据隔离：
   - 传给 B/C/D 的输入严格为无标签、匿名 ``anon_machine_key``（即 ``state_key``）的
     ``TransferInputV3``；禁止包含 ``FORBIDDEN_INPUT_LABEL_COLS_V4``，禁止按真实机号做条件分支。
   - 真实标签仅由 A 在离线评估阶段通过 ``LabelStoreV3`` 事后关联，先落盘预测与哈希再评价。
   - 授权开发机仅限 ``CU109``、``CU119``、``CU308``；``CU412``、``CUG02``/``G02`` 禁用；
     ``CU410`` 始终封存硬隔离。严禁在算法或测试中读取真实数据文件。

沿用的 v3 无标签输入/输出、唯一键与前缀到达时钟
----------------------------------------------
1. 沿用 v3 无标签容器与基础列集：
   - 复用 ``TransferInputV3``（含 ``cycles`` 含 ``TRANSFER_CYCLE_META_COLUMNS_V3``、
     ``observations`` 含 ``CAUSAL_OBS_COLUMNS_V3``、``curves`` 含 ``JointPrefixCurves``、
     ``metadata`` 含 ``ChannelMetadataV3``）、``CycleDecisionV3``（作为基础字段对照）与
     ``LabelStoreV3``（仅限 A 持有）。
   - 通过 ``upgrade_transfer_input_v3_to_v4`` 为 ``cycles`` 补齐 v4 扩展列
     ``V4_EXTRA_CYCLE_META_COLUMNS``（``acquisition_version``、``collection_anomaly_flag``、
     ``pre_exhaust_steady_ok``），不破坏 v3 兼容。
2. 冻结唯一键：
   - ``FROZEN_CYCLE_KEY_V4 = ("anon_machine_key", "cycle_idx", "start_sec")``，
     其中 ``anon_machine_key == state_key``，与 v3 键 ``("machine", "cycle_idx", "start_sec")`` 一一对应。
3. 前缀与双到达时钟（严格因果）：
   - ``t_obs``（``obs_time_s``）：设备观测秒。
   - ``t_arr``（``arrival_time_s``）：系统到达秒，恒满足 ``t_arr >= t_obs``。
   - ``t_cut``：当前决策截断时刻（``cutoff_abs_time_s`` 或 ``t0 + rel_t0_cutoff``；未截断时为 ``NaN``）。
   - ``t0``（``anchor_sec``）：因果确认的 6 bar 排气起点；在到达 ``t0`` 前 ``rel_t0_s`` 严格为 ``NaN``。
   - ``evidence_time``（``evidence_time_s``）：触发该分值/证据所依赖全部观测到达时刻与阶段确认到达时刻的最晚值，
     恒满足 ``evidence_time >= t_arr >= t_obs``，且在可评分行上受 ``t_cut`` 约束（``evidence_time <= t_cut``）。
   - ``ref_accept_time``：当前生效参照快照的因果接纳时刻（未就绪/未接纳时为 ``NaN``；有限时必须
     ``<= cycle start_sec``，严格下胎生效，绝不从未来接纳）。
   - 使用 ``TransferInputV3.truncate_p4a(k)`` 与 ``TransferInputV3.truncate_at_arrival_time(cut)``
     检验前缀截断不变性。

v4 统一契约字段（10 项输入要素 + 13 项输出必含列）
--------------------------------------------------
1. 统一输入映射（``V4_UNIFIED_INPUT_FIELDS``，由 ``build_v4_unified_input_view(inp)`` 导出校验）：
   - ``anon_machine_key``: ``inp.state_key``
   - ``cycle_idx``: ``inp.cycles["cycle_idx"]``（联合 ``start_sec`` 构成唯一键）
   - ``stage``: ``inp.observations["stage"]``（``P0|P1|P2A|P2B|P3A|P3B|P4A|B_P4B``）
   - ``t_obs``: ``inp.observations["obs_time_s"]``
   - ``t_arr``: ``inp.observations["arrival_time_s"]``
   - ``t_cut``: ``inp.cutoff_abs_time_s`` 或 ``anchor_sec + inp.rel_t0_cutoff``
   - ``t0``: ``inp.cycles["anchor_sec"]``（仅在 ``rel_t0_s >= 0`` 后因果可见）
   - ``channels``: ``temp``（``temp_c``）、``press``（``pressure_bar``）、``valve``（``valve_pct``）、
     事前设定（``pressure_setpoint_bar``、``pressure_setpoint_valid`` 及排气前稳态列 ``R1_STEADY_CHANNEL_COLS_V4``）
   - ``quality_flags``: ``fresh_temp``（``temp_fresh``）、``fresh_press``（``pressure_fresh``）及 ``*_valid`` / ``before_unload``
   - ``pre_exhaust_meta``: ``acquisition_version``、``collection_anomaly_flag``、``pre_exhaust_steady_ok``、
     ``capsule_id``、``capsule_id_verified``、``bladder_change_flag``、``recipe_id``、``recipe_verified``、``long_stop_flag``
2. 统一输出列（``V4_UNIFIED_OUTPUT_COLUMNS``，包含于 ``PER_TIME_SCORE_COLUMNS_V4``）：
   - ``config_hash`` (str): 配置规范化 SHA-256 摘要（非空，使用 ``compute_config_hash_v4``）
   - ``branch_id`` (str): 发射分支标识（非空，如 ``a_rt_r20``、``p4a_tp_link_3pt``、``r1_matched_src``）
   - ``evidence_time`` (float64): 因果可发时刻（有限，``>= arrival_time_s``）
   - ``raw_score`` (float64): 原始分值（``scorable=True`` 必有限，``False`` 严格 ``NaN``）
   - ``norm_score`` (float64): 统一尺度后分值（未标定或不可评分时允许 ``NaN``）
   - ``threshold`` (float64): 胎前冻结门槛（未就绪/未加门槛时为 ``NaN``）
   - ``margin`` (float64): 同模型内越线余量（得分减门槛；仅在 ``scorable=True`` 且 ``threshold`` 有限时有限）
   - ``scorable_status`` (str): 必属 ``SCORABLE_STATUS_VALUES_V4``
     （``scorable|fallback_scorable|waiting|insufficient_info|rejected|not_applicable``）
   - ``reject_or_fallback_reason`` (str): 不可评分、回退或拒判时必须非空
   - ``ref_version`` (str): 当前参照快照版本（非空）
   - ``ref_accept_time`` (float64): 参照接纳时刻（有限时必须 ``<= cycle start_sec``）
   - ``segment_tag`` (str): 必属 ``SEGMENT_TAG_VALUES_V4``（``shared|waiting|switch|stable|unknown``）
   - ``regime_prompt`` (str): 独立工况提示，必属 ``REGIME_PROMPT_VALUES_V4``，严禁压制泄漏报警
   使用 ``build_v4_score_frame`` / ``upgrade_v3_scores_to_v4`` 构造，并以 ``validate_v4_score_frame`` 验收。

三组独立开发入口签名、分工与合成小样例
--------------------------------------
一、组 B（``src/capsule_leak_pred/models/reference_v4.py``，配置 ``configs/reference_v4.yaml``）
    分工：配对归因表（label-free 逐胎段别/信号/余量/版本/参照时钟）、五项反事实（CF1-CF5 窗口与对比）、
    R1（仅用排气前稳态温压通道与双方均有效时才加入设定值；拟合期分辨率作 IQR 下限、删常量通道、
    95% 支持域剔除、``|d1-d2|<=1e-9``/无合格/缺核心通道退至原 G3 否则 ``insufficient_info``）、
    R2（G3 本机拟合后按顺序取两段连续 199 有效参考胎、严禁合并短块、``T_floor=max(T0_1,T0_2)``、
    实时阈值 ``max(T_floor, T2)`` 仅影子运行）及固定 6 组对照
    （``Z_G3_T2_orig``、``Z_wait_T2_orig``、``Z_G3_T2_delayed_unprotected``、``Z_R1_T2_orig``、
    ``Z_G3_R2_guarded``、``Z_R1_R2_combo``；其中延后无保护 T2 与 R2 单改必须共享截至切换点的同一状态副本）。
    须实现入口签名：
    - ``make_reference_policy_v4(cfg: Mapping[str, Any] | None = None) -> ReferencePolicyV4``
    - ``build_paired_attribution_table_v4(eval_input: TransferInputV3, scores_df: pd.DataFrame, replay_result: ReferenceReplayResultV4, *, feedback_arrived_mask: np.ndarray | None = None) -> pd.DataFrame``
    - ``run_reference_6arm_comparison_v4(target_z_input: TransferInputV3, source_fit_inputs: Sequence[TransferInputV3], source_cal_inputs: Sequence[TransferInputV3], scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, policy: ReferencePolicyV4, *, prior_bundles: Mapping[str, Any] | None = None, seed: int = 42) -> Reference6ArmResultV4``
    - ``run_reference_counterfactuals_v4(fold_split: F1ScenarioSplitV3, scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, policy: ReferencePolicyV4, *, cf_ids: Sequence[str] = ("CF1", "CF2", "CF3", "CF4", "CF5"), weak_scorer: CausalScorerV3 | None = None, regime_guard: RegimeGuardV4 | None = None, seed: int = 42) -> CounterfactualSuiteResultV4``
    合成小样例::

        from capsule_leak_pred.evaluation.transfer_v4 import (
            RealTimeRouteAModelV3, make_f1_synthetic_world_v4, run_reference_replay_v4,
        )
        world = make_f1_synthetic_world_v4(seed=42)
        policy = make_reference_policy_v4()
        spec = policy.list_specs()[0]
        scorer = RealTimeRouteAModelV3()
        sc_cfg = scorer.list_configs()[0]
        prior = policy.fit_source_prior(world.source_fit_inputs, world.source_cal_inputs, scorer, sc_cfg, spec)
        res = run_reference_replay_v4(world.target_z_input, scorer, sc_cfg, policy, spec, prior=prior, scenario="Z")

二、组 C（``src/capsule_leak_pred/features/weak_leak_v4.py`` + ``src/capsule_leak_pred/models/weak_leak_v4.py``，配置 ``configs/weak_leak_v4.yaml``）
    分工：P4A ``0-20s`` 动作前同工况正常匹配、以因果确认排气起点可见温度为 ``Delta T`` 基点、
    按相对秒 ``tau in [0,20]``（1s 整数箱）与压降比例 ``r(tau)``（0.1 宽箱、邻域 ``>=10`` 不同参考周期）
    算中位数 ``mu_dT`` 与 ``MAD``、正残差 ``z(tau)=max(0,dT-mu)/max(1.4826*MAD, eps_T)``、
    最近三个连续有效新鲜（温+压均刷新）点 ``z`` 的最小值与 ``0-20s`` 滚动最大、稀疏/不足三点回退并标记
    ``insufficient_info``、五组受控对照（含同门槛关分支与滞后因果负对照）、两组指定 Z 叠加（``R1+R2`` 与 ``G3+FPCA``）、
    物理不可分反例（温升为 0 且同压降正常亦平缓）立即停机与缺失证据清单。
    须实现入口签名：
    - ``features/weak_leak_v4.py``:
      ``fit_p4a_tp_bin_reference_v4(fit_input: TransferInputV3, *, max_tau_s: int = 20, press_bin_width: float = 0.1, min_bin_cycles: int = 10, resolution_min_floor: float = 0.05) -> TPLinkBinReferenceV4``
      ``extract_p4a_tp_link_features_v4(eval_input: TransferInputV3, ref_table: TPLinkBinReferenceV4 | None = None, *, max_tau_s: int = 20, press_bin_width: float = 0.1, min_bin_cycles: int = 10, min_consecutive_fresh: int = 3, lag_neg_control: bool = False) -> TPLinkFeatureBundleV4``
    - ``models/weak_leak_v4.py``:
      ``make_weak_leak_model_v4(cfg: Mapping[str, Any] | None = None) -> WeakLeakProtocolV4``
      ``evaluate_weak_leak_5way_v4(primary_fit_scores: pd.DataFrame, primary_cal_scores: pd.DataFrame, primary_eval_scores: pd.DataFrame, fit_input: TransferInputV3, cal_input: TransferInputV3, eval_input: TransferInputV3, tp_fit_result: RouteFitResult, *, alpha: float = 0.005, min_cal_rank_n: int = 199, seed: int = 42) -> WeakLeak5WayResultV4``
      ``audit_physical_counterexample_v4(eval_input: TransferInputV3, tp_scores_df: pd.DataFrame, fit_result: RouteFitResult, *, suspect_cycle_idx: Sequence[int] | None = None) -> PhysicalCounterexampleAuditV4``
    合成小样例::

        from capsule_leak_pred.evaluation.transfer_v4 import (
            make_weak_leak_counterexample_fixture_v4, validate_v4_score_frame, verify_v4_prefix_invariance,
        )
        cx = make_weak_leak_counterexample_fixture_v4(seed=42)
        model = make_weak_leak_model_v4()
        cfg_tp = model.list_configs()[0]
        fit_tp = model.fit(cx.fit_input, cfg_tp, seed=42)
        sc_tp = model.score(cx.eval_input, fit_tp)
        validate_v4_score_frame(sc_tp, cx.eval_input, cfg_tp)
        assert verify_v4_prefix_invariance(model, cfg_tp, fit_tp, cx.eval_input)["passed"]

三、组 D（``src/capsule_leak_pred/models/regime_guard_v4.py`` + ``src/capsule_leak_pred/evaluation/regime_stress_v4.py``，配置 ``configs/regime_stress_v4.yaml``）
    分工：六类工况场景（停工复产、已知工况回归、未知换工、新机冷启动、采集改变、切换恰逢泄漏）双路隔离、
    保护旧快照与候选静默、独立反馈延迟确认正常后先评分后更新且下胎生效、``1/5/6`` 高分及延迟/无反馈与切换期泄漏注入压力测试、
    污染/吞警/覆盖下滑立即回退判负，实测与受控模拟严格分列。
    须实现入口签名：
    - ``models/regime_guard_v4.py``:
      ``make_regime_guard_v4(cfg: Mapping[str, Any] | None = None) -> RegimeGuardV4``
      （协议含 ``init_guard_state``、``assess_pre_exhaust_cycle``、``step_post_cycle_feedback``、
      ``rollback_to_verified_snapshot``、``serialize_guard_state``、``deserialize_guard_state``）
    - ``evaluation/regime_stress_v4.py``:
      ``run_regime_stress_suite_v4(base_input: TransferInputV3, scorer: CausalScorerV3, scorer_cfg: RouteConfigSpec, guard: RegimeGuardV4, *, ref_policy: ReferencePolicyV4 | None = None, ref_spec: ReferenceSpecV4 | None = None, prior: SourcePriorV4 | None = None, scenarios: Sequence[str] = REGIME_SCENARIO_IDS_V4, burst_lengths: Sequence[int] = (1, 5, 6), feedback_delay_days: float = 7.0, seed: int = 42) -> RegimeStressReportV4``
    合成小样例::

        from capsule_leak_pred.evaluation.transfer_v4 import (
            RealTimeRouteAModelV3, make_regime_stress_fixture_v4,
        )
        rx = make_regime_stress_fixture_v4(seed=42)
        guard = make_regime_guard_v4()
        scorer = RealTimeRouteAModelV3()
        sc_cfg = scorer.list_configs()[0]
        rep = run_regime_stress_suite_v4(rx.eval_input, scorer, sc_cfg, guard, seed=42)
        assert bool(rep.summary_df["is_simulated"].all())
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
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pyarrow as pa

from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    RealTimeRouteAModel,
)
from capsule_leak_pred.evaluation.transfer_v3 import (
    ALLOWED_DEV_MACHINES as ALLOWED_DEV_MACHINES_V3,
    CAUSAL_OBS_COLUMNS_V3,
    COLD_START_CYCLE_BINS,
    DISABLED_V3_MACHINES,
    F1_OUTER_FOLDS,
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    HOLDOUT_MACHINE as HOLDOUT_MACHINE_V3,
    INTERFACE_VERSION_V3,
    OPTIONAL_SCORE_COLUMNS_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    SEQUENCE_INPUT_COLUMNS_V3,
    TRANSFER_CYCLE_META_COLUMNS_V3,
    WEEKLY_WINDOWS_V3,
    Z2_START_DAYS,
    AutoRefSpecV3,
    BaselineG1FixedPolicyV3,
    CausalScorerV3,
    ChannelMetadataV3,
    CycleDecisionV3,
    F1FoldSpec,
    F1ScenarioSplitV3,
    FPCAR20FallbackScorerV3,
    LabelStoreV3,
    RealTimeRouteAModelV3,
    SourcePriorV3,
    SourceReferenceSummaryV3,
    TargetHistorySeedV3,
    TransferInputV3,
    TransferReplayResultV3,
    TransferV3Fixture,
    _atomic_to_csv,
    _atomic_to_parquet,
    _atomic_write_pickle,
    _atomic_write_text,
    _default_transfer_v3_config,
    _file_sha256,
    _hash_blind_telemetry_stream,
    _hash_label_store,
    _normalize_event_ids_str_v3,
    _parse_bool_flag_v3,
    _parse_event_ids_v3,
    _pool_machine_summary_rows_v3,
    _read_csv_preserving_event_ids_v3,
    _read_git_head_readonly,
    _read_json_safe,
    _rt_lightweight_input,
    anonymize_transfer_input,
    assert_holdout_gate_satisfied,
    assert_v3_dev_scope_allowed,
    build_causal_observation_frame_v3,
    build_f1_scenario_splits,
    build_not_applicable_score_frame_v3,
    build_per_time_score_frame_v3,
    build_source_prior_fit_reference,
    build_transfer_input_v3,
    compute_day_block_bootstrap_fp,
    compute_whole_cycle_max_scores_v3,
    estimate_measurement_resolution,
    evaluate_transfer_decisions_v3,
    fit_transfer_reference_v3,
    load_dev_telemetry_v3,
    make_f1_synthetic_fold_fixture,
    make_transfer_v3_fixture,
    make_truncated_transfer_samples,
    split_telemetry_and_labels_v3,
    validate_per_time_scores_v3,
    validate_telemetry_temporal_consistency,
    wilson_ci,
)
from capsule_leak_pred.features.joint_inputs import (
    FitJointReference,
    JointInputBundle,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    _default_fixture_config,
    load_joint_config,
)
from capsule_leak_pred.features.stage_selection import _detect_value_change_fresh
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frozen v4 Constants, Keys, Enumerations & Schemas
# ---------------------------------------------------------------------------

INTERFACE_VERSION_V4 = "transfer_v4.0"
FROZEN_CYCLE_KEY_V4: tuple[str, ...] = ("anon_machine_key", "cycle_idx", "start_sec")
ALLOWED_DEV_MACHINES: tuple[str, ...] = tuple(ALLOWED_DEV_MACHINES_V3)
DISABLED_V4_MACHINES: tuple[str, ...] = tuple(DISABLED_V3_MACHINES)
HOLDOUT_MACHINE: str = HOLDOUT_MACHINE_V3

FORBIDDEN_INPUT_LABEL_COLS_V4: frozenset[str] = frozenset(
    set(FORBIDDEN_INPUT_LABEL_COLS_V3) | {"feedback_y", "true_label"}
)

V4_EXTRA_CYCLE_META_COLUMNS: tuple[str, ...] = (
    "acquisition_version",
    "collection_anomaly_flag",
    "pre_exhaust_steady_ok",
)

V4_UNIFIED_INPUT_FIELDS: tuple[str, ...] = (
    "anon_machine_key",
    "cycle_idx",
    "stage",
    "t_obs",
    "t_arr",
    "t_cut",
    "t0",
    "channels",
    "quality_flags",
    "pre_exhaust_meta",
)

V4_UNIFIED_OUTPUT_COLUMNS: tuple[str, ...] = (
    "config_hash",
    "branch_id",
    "evidence_time",
    "raw_score",
    "norm_score",
    "threshold",
    "margin",
    "scorable_status",
    "reject_or_fallback_reason",
    "ref_version",
    "ref_accept_time",
    "segment_tag",
    "regime_prompt",
)

PER_TIME_SCORE_COLUMNS_V4: tuple[str, ...] = (
    "anon_machine_key",
    "state_key",
    "cycle_idx",
    "start_sec",
    "config_id",
    "config_hash",
    "branch",
    "branch_id",
    "obs_time_s",
    "arrival_time_s",
    "evidence_time_s",
    "evidence_time",
    "rel_t0_s",
    "stage",
    "raw_score",
    "norm_score",
    "threshold",
    "margin",
    "scorable",
    "scorable_status",
    "reason",
    "reject_or_fallback_reason",
    "ref_version",
    "ref_accept_time",
    "segment_tag",
    "regime_prompt",
)

SCORABLE_STATUS_VALUES_V4: tuple[str, ...] = (
    "scorable",
    "fallback_scorable",
    "waiting",
    "insufficient_info",
    "rejected",
    "not_applicable",
)
SCORABLE_TRUE_STATUSES_V4: frozenset[str] = frozenset({"scorable", "fallback_scorable"})

SEGMENT_TAG_VALUES_V4: tuple[str, ...] = (
    "shared",
    "waiting",
    "switch",
    "stable",
    "unknown",
)

REGIME_PROMPT_VALUES_V4: tuple[str, ...] = (
    "normal",
    "restart_warmup",
    "known_regime_recall",
    "unknown_regime_shift",
    "cold_start_new_machine",
    "acquisition_or_identity_suspect",
    "insufficient_info",
)

R1_STEADY_CHANNEL_COLS_V4: tuple[str, ...] = (
    "p0_init_temp_c",
    "p1_pressurize_dur_s",
    "p1_plateau_pressure_bar",
    "p3b_hold_pressure_bar",
    "p3b_pre_temp_at_t0_c",
    "p3b_pre_slope_at_t0_c",
)

REFERENCE_6ARM_IDS_V4: tuple[str, ...] = (
    "Z_G3_T2_orig",
    "Z_wait_T2_orig",
    "Z_G3_T2_delayed_unprotected",
    "Z_R1_T2_orig",
    "Z_G3_R2_guarded",
    "Z_R1_R2_combo",
)

COUNTERFACTUAL_IDS_V4: tuple[str, ...] = (
    "CF1_cal_window",
    "CF2_history_window",
    "CF3_switch_handling",
    "CF4_feedback_delay",
    "CF5_cu119_visibility",
)

WEAK_LEAK_5WAY_IDS_V4: tuple[str, ...] = (
    "W_ctrl_orig",
    "W_tp_only",
    "W_merged_joint",
    "W_branch_off_same_thr",
    "W_causal_lag_neg_ctrl",
)

WEAK_LEAK_Z_OVERLAY_IDS_V4: tuple[str, ...] = (
    "Z_R1_R2_plus_TP",
    "Z_G3_FPCA_plus_TP",
)

REGIME_SCENARIO_IDS_V4: tuple[str, ...] = (
    "S1_stop_restart",
    "S2_known_regime_return",
    "S3_unknown_regime_switch",
    "S4_new_machine_cold_start",
    "S5_acquisition_change",
    "S6_switch_with_leak",
)

PAIRED_ATTRIBUTION_COLUMNS_V4: tuple[str, ...] = (
    "anon_machine_key",
    "cycle_idx",
    "start_sec",
    "day",
    "date",
    "pair_group_id",
    "segment_tag",
    "temp_fresh_rate",
    "press_fresh_rate",
    "valve_fresh_rate",
    "max_temp_gap_s",
    "max_press_gap_s",
    "held_value_ratio",
    "p4a_anchor_valid",
    "scorable_status",
    "raw_score",
    "norm_score",
    "threshold",
    "margin",
    "alarm",
    "first_alarm_rel_t0_s",
    "first_alarm_evidence_time",
    "ref_version",
    "ref_accept_time",
    "feedback_arrival_status",
    "regime_prompt",
    "reject_or_fallback_reason",
)

COUNTERFACTUAL_WINDOW_COLUMNS_V4: tuple[str, ...] = (
    "cf_id",
    "variant_id",
    "anon_machine_key",
    "segment_tag",
    "n_cycles",
    "n_scorable",
    "n_alarms",
    "first_ready_cycle_seq",
    "ref_version",
    "detail",
)

REGIME_STRESS_COLUMNS_V4: tuple[str, ...] = (
    "scenario_id",
    "is_simulated",
    "evidence_origin",
    "real_shift_calendar_verified",
    "burst_len",
    "feedback_delay_days",
    "n_cycles",
    "n_scorable",
    "scorable_coverage",
    "n_regime_prompts",
    "n_leak_alarms",
    "swallowed_leak_alarms",
    "snapshot_contaminations",
    "auto_rollbacks",
    "passed",
    "failure_reason",
)

FOUR_LINE_IDS_V4: tuple[str, ...] = (
    "H_adaptation",
    "Z_onboarding",
    "regime_switching",
    "weak_leak_p4a_tp",
)

TRACKED_V4_SOURCE_FILES: tuple[str, ...] = (
    "configs/transfer_v4.yaml",
    "configs/joint_core.yaml",
    "configs/reference_v4.yaml",
    "configs/weak_leak_v4.yaml",
    "configs/regime_stress_v4.yaml",
    "src/capsule_leak_pred/evaluation/transfer_v4.py",
    "src/capsule_leak_pred/models/reference_v4.py",
    "src/capsule_leak_pred/features/weak_leak_v4.py",
    "src/capsule_leak_pred/models/weak_leak_v4.py",
    "src/capsule_leak_pred/models/regime_guard_v4.py",
    "src/capsule_leak_pred/evaluation/regime_stress_v4.py",
    "scripts/transfer_v4.py",
)


# ---------------------------------------------------------------------------
# Shared v4 Dataclasses & B / C / D Frozen Protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreExhaustMetaV4:
    """Strictly causal pre-exhaust acquisition & identity verification metadata for one cycle."""

    anon_machine_key: str
    cycle_idx: int
    start_sec: int
    acquisition_version: str
    collection_anomaly_flag: bool
    pre_exhaust_steady_ok: bool
    capsule_id: str
    capsule_id_verified: bool
    bladder_change_flag: bool
    recipe_id: str
    recipe_verified: bool
    long_stop_flag: bool


@dataclass
class CycleDecisionV4:
    """Whole-cycle irreversible v4 decision table aligned 1:1 with eval_input.cycles."""

    state_key: str
    route: str
    config_id: str
    config_hash: str
    policy_id: str
    scenario: str
    cycle_idx: np.ndarray
    start_sec: np.ndarray
    day: np.ndarray
    scorable: np.ndarray
    scorable_status: np.ndarray
    ready: np.ndarray
    alarm: np.ndarray
    decision_status: np.ndarray
    max_score: np.ndarray
    norm_score: np.ndarray
    thresholds: np.ndarray
    margin: np.ndarray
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
    ref_accept_times: np.ndarray
    segment_tags: np.ndarray
    regime_prompts: np.ndarray

    def to_v3_decision(self) -> CycleDecisionV3:
        """Project into CycleDecisionV3 for post-hoc LabelStoreV3 evaluation."""
        return CycleDecisionV3(
            state_key=self.state_key,
            route=self.route,
            config_id=self.config_id,
            policy_id=self.policy_id,
            scenario=self.scenario,
            cycle_idx=self.cycle_idx,
            start_sec=self.start_sec,
            day=self.day,
            scorable=self.scorable,
            ready=self.ready,
            alarm=self.alarm,
            decision_status=self.decision_status,
            max_score=self.max_score,
            thresholds=self.thresholds,
            first_alarm_rel_t0_s=self.first_alarm_rel_t0_s,
            first_alarm_obs_time_s=self.first_alarm_obs_time_s,
            first_alarm_arrival_time_s=self.first_alarm_arrival_time_s,
            first_alarm_evidence_time_s=self.first_alarm_evidence_time_s,
            first_alarm_stage=self.first_alarm_stage,
            first_alarm_branch=self.first_alarm_branch,
            trigger_source=self.trigger_source,
            fallback_used=self.fallback_used,
            unscorable_reason=self.unscorable_reason,
            ref_modes=self.ref_modes,
            ref_versions=self.ref_versions,
        )


@dataclass
class ReferenceReplayResultV4:
    """Frozen label-free v4 replay result before post-hoc label joining."""

    decisions: CycleDecisionV4
    eval_scores: pd.DataFrame
    threshold_timeline: pd.DataFrame
    final_state: Any
    prediction_sha256: str


# ---- Group B (models/reference_v4.py) Types & Protocol ----


@dataclass(frozen=True)
class ReferenceSpecV4:
    """Declarative pre-registered specification for v4 reference policies (G0/G1/G3/R1/R2)."""

    policy_id: str
    family: str  # "G0"|"G1_T0"|"G1_T2"|"G3"|"WAIT_T2"|"G3_DELAYED_T2"|"R1_T2"|"G3_R2"|"R1_R2"
    alpha: float = 0.005
    min_cal_rank_n: int = 199
    rolling_window_w: int = 200
    local_fit_complete_days: int = 3
    r1_steady_channels: tuple[str, ...] = R1_STEADY_CHANNEL_COLS_V4
    r1_support_quantile: float = 0.95
    r1_tie_tol: float = 1e-9
    r2_block1_n: int = 199
    r2_block2_n: int = 199
    r2_allow_short_block_merge: bool = False
    r2_shadow_only: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class SourceR1ProfileV4:
    """Unlabeled source fit-period pre-exhaust steady distribution & 95% support radius."""

    source_key: str
    active_channels: tuple[str, ...]
    channel_medians: dict[str, float]
    channel_iqrs: dict[str, float]
    channel_resolutions: dict[str, float]
    setpoint_valid: bool
    setpoint_median: float
    setpoint_iqr: float
    setpoint_resolution: float
    fit_distance_q95: float
    calibrated_threshold: float
    fit_n: int
    cal_n: int
    applicable: bool
    reason: str


@dataclass(frozen=True)
class SourcePriorV4:
    """Frozen multi-source prior bundle combining v3 G3 prior and v4 R1 profiles."""

    policy_id: str
    family: str
    g3_prior: SourcePriorV3
    r1_profiles: dict[str, SourceR1ProfileV4]
    prior_version: str
    prior_accept_time: float
    applicable: bool
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceDecisionV4:
    """Cycle-start frozen v4 reference, threshold, segment, and R1/R2 status decision."""

    state_key: str
    policy_id: str
    ready: bool
    threshold: float
    status: str
    active_mode: str
    segment_tag: str
    ref_version: str
    ref_accept_time: float
    reason: str
    selected_source_key: str = ""
    r1_fallback_used: bool = False
    r2_floor_threshold: float = float("nan")
    r2_block1_n: int = 0
    r2_block2_n: int = 0
    target_valid_n: int = 0
    local_cal_n: int = 0
    local_ready: bool = False
    m_active: float = float("nan")
    s_active: float = float("nan")


@dataclass(frozen=True)
class ReferenceUpdateRecordV4:
    """Post-cycle reference admission, R2 block progress, switch, and rollback record."""

    state_key: str
    cycle_idx: int
    day: int
    policy_id: str
    action: str
    admitted: bool
    switched_between_cycles: bool
    segment_before: str
    segment_after: str
    threshold_before: float
    threshold_after: float
    ref_version_after: str
    ref_accept_time_after: float
    reason: str


@dataclass
class ReferenceStateV4:
    """Serializable per-state-key v4 reference state supporting clone, restart, and rollback."""

    state_key: str
    config_id: str
    spec: ReferenceSpecV4
    prior: SourcePriorV4 | None
    scenario: str
    active_mode: str
    segment_tag: str
    ready: bool
    ref_version: str
    ref_accept_time: float = float("nan")
    step_count: int = 0
    onboarding_start_day: int | None = None
    onboarding_start_sec: float = float("nan")
    completed_days: tuple[int, ...] = ()
    local_fit_scores: tuple[float, ...] = ()
    local_cal_scores: tuple[float, ...] = ()
    update_queue: tuple[float, ...] = ()
    r2_block1_scores: tuple[float, ...] = ()
    r2_block2_scores: tuple[float, ...] = ()
    r2_t0_block1: float = float("nan")
    r2_t0_block2: float = float("nan")
    r2_floor_threshold: float = float("nan")
    r2_ready: bool = False
    local_h0_threshold: float = float("nan")
    local_ready: bool = False
    quarantined_count: int = 0
    admitted_count: int = 0
    last_verified_snapshot: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Reference6ArmResultV4:
    """Container returned by Group B's fixed 6-arm Z reference comparison."""

    state_key: str
    replays_by_arm: dict[str, ReferenceReplayResultV4]
    shared_switch_cycle_idx: int | None
    shared_switch_seq: int | None
    summary_df: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CounterfactualSuiteResultV4:
    """Container returned by Group B's 5 pre-registered counterfactual experiments."""

    state_key: str
    replays_by_variant: dict[str, ReferenceReplayResultV4]
    window_summary_df: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ReferencePolicyV4(Protocol):
    """Frozen protocol implemented by Group B (models/reference_v4.py)."""

    def list_specs(self) -> list[ReferenceSpecV4]:
        ...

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
        ...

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
        ...

    def get_decision(
        self,
        state: ReferenceStateV4,
        *,
        pre_exhaust: Mapping[str, float] | None = None,
    ) -> ReferenceDecisionV4:
        ...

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
        ...

    def clone_state(self, state: ReferenceStateV4) -> ReferenceStateV4:
        ...

    def serialize_state(self, state: ReferenceStateV4) -> dict[str, Any]:
        ...

    def deserialize_state(self, payload: Mapping[str, Any]) -> ReferenceStateV4:
        ...

    def rollback_to_last_verified(
        self,
        state: ReferenceStateV4,
        *,
        reason: str = "rollback",
    ) -> ReferenceStateV4:
        ...


# ---- Group C (features/weak_leak_v4.py & models/weak_leak_v4.py) Types & Protocol ----


@dataclass(frozen=True)
class TPLinkBinReferenceV4:
    """Fit-period P4A 0-20s (tau_bin, press_drop_bin) normal reference statistics."""

    state_key: str
    max_tau_s: int
    tau_bin_edges: np.ndarray
    press_bin_edges: np.ndarray
    min_bin_cycles: int
    median_dt: np.ndarray  # shape (n_tau_bins, n_press_bins)
    mad_dt: np.ndarray  # shape (n_tau_bins, n_press_bins)
    support_cycles: np.ndarray  # shape (n_tau_bins, n_press_bins) int64
    temp_resolution_eps: float
    press_resolution_eps: float
    pre_exhaust_medians: dict[str, float]
    pre_exhaust_iqrs: dict[str, float]
    ref_accept_time: float
    applicable: bool
    reason: str


@dataclass(frozen=True)
class TPLinkFeatureBundleV4:
    """Causal per-cycle and per-time P4A 0-20s TP-link residual and 3pt persistent scores."""

    state_key: str
    cycle_idx: np.ndarray  # (N,) int64
    offsets_s: np.ndarray  # (T,) int64
    delta_t_matrix: np.ndarray  # (N, T) float64
    press_drop_ratio_matrix: np.ndarray  # (N, T) float64
    z_point_matrix: np.ndarray  # (N, T) float64
    persistent_3pt_matrix: np.ndarray  # (N, T) float64
    running_max_matrix: np.ndarray  # (N, T) float64
    valid_fresh_tp_mask: np.ndarray  # (N, T) bool
    bin_support_n_matrix: np.ndarray  # (N, T) int64
    evidence_time_matrix: np.ndarray  # (N, T) float64
    scorable_mask: np.ndarray  # (N, T) bool
    reasons: np.ndarray  # (N, T) object


@dataclass(frozen=True)
class WeakLeak5WayResultV4:
    """Label-free outputs for the 5 pre-registered P4A TP-link controlled comparisons."""

    state_key: str
    fit_applicable: bool
    joint_threshold: float
    joint_ready: bool
    decisions_by_arm: dict[str, CycleDecisionV4]
    scores_by_arm: dict[str, pd.DataFrame]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhysicalCounterexampleAuditV4:
    """Physical separability and counterexample stop audit for P4A 0-20s weak leak."""

    state_key: str
    separable: bool
    stop_triggered: bool
    failure_categories: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    flat_temp_zero_rise_count: int
    thermal_inertia_lag_count: int
    pressure_outage_count: int
    lt3_fresh_tp_count: int
    early_vacuum_count: int
    summary_df: pd.DataFrame
    reason: str


@runtime_checkable
class WeakLeakProtocolV4(CausalScorerV3, Protocol):
    """Frozen protocol implemented by Group C (models/weak_leak_v4.py)."""

    def fit_from_sources(
        self,
        source_inputs: Sequence[TransferInputV3],
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        ...

    def evaluate_weak_leak_5way_v4(
        self,
        primary_fit_scores: pd.DataFrame,
        primary_cal_scores: pd.DataFrame,
        primary_eval_scores: pd.DataFrame,
        fit_input: TransferInputV3,
        cal_input: TransferInputV3,
        eval_input: TransferInputV3,
        tp_fit_result: RouteFitResult,
        *,
        alpha: float = 0.005,
        min_cal_rank_n: int = 199,
        seed: int = 42,
    ) -> WeakLeak5WayResultV4:
        ...

    def audit_physical_counterexample_v4(
        self,
        eval_input: TransferInputV3,
        tp_scores_df: pd.DataFrame,
        fit_result: RouteFitResult,
        *,
        suspect_cycle_idx: Sequence[int] | None = None,
    ) -> PhysicalCounterexampleAuditV4:
        ...


# ---- Group D (models/regime_guard_v4.py & evaluation/regime_stress_v4.py) Types & Protocol ----


@dataclass(frozen=True)
class FeedbackEventV4:
    """Delayed independent quality confirmation event for score-first next-cycle updates."""

    state_key: str
    cycle_idx: int
    start_sec: int
    feedback_arrival_time: float
    confirmed_normal: bool | None  # None when feedback missing/pending
    feedback_source: str = "independent_qc"


@dataclass(frozen=True)
class RegimeGuardDecisionV4:
    """Independent pre-scoring regime prompt and snapshot write gate (never masks leak alarms)."""

    state_key: str
    cycle_idx: int
    regime_prompt: str  # REGIME_PROMPT_VALUES_V4
    segment_tag: str  # SEGMENT_TAG_VALUES_V4
    active_snapshot_id: str
    ref_version: str
    ref_accept_time: float
    allow_snapshot_write: bool
    allow_candidate_promotion: bool
    freeze_updates: bool
    shadow_only: bool
    suspect_channels: tuple[str, ...]
    local_reject_applied: bool
    rollback_recommended: bool
    reason: str
    alarm_threshold: float = float("nan")


@dataclass
class RegimeGuardStateV4:
    """Isolated per-machine regime guard state maintaining verified snapshot & delayed buffer."""

    state_key: str
    active_snapshot_id: str
    ref_version: str
    ref_accept_time: float
    freeze_updates: bool = False
    shadow_only: bool = True
    step_count: int = 0
    known_snapshots: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_feedback_buffer: dict[int, dict[str, Any]] = field(default_factory=dict)
    admitted_feedback_cycles: tuple[int, ...] = ()
    quarantined_cycles: tuple[int, ...] = ()
    rollback_count: int = 0
    last_verified_snapshot: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RegimeFeedbackUpdateRecordV4:
    """Post-cycle delayed-feedback update & rollback audit record (takes effect next cycle)."""

    state_key: str
    cycle_idx: int
    eval_clock_s: float
    action: str
    admitted_cycle_indices: tuple[int, ...]
    quarantined_this_cycle: bool
    rollback_triggered: bool
    freeze_updates_after: bool
    ref_version_after: str
    ref_accept_time_after: float
    reason: str


@dataclass(frozen=True)
class RegimeStressReportV4:
    """Controlled 6-scenario & 1/5/6 burst stress report (observed vs simulated strictly split)."""

    state_key: str
    all_passed: bool
    real_shift_calendar_verified: bool
    summary_df: pd.DataFrame
    timeline_df: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RegimeGuardV4(Protocol):
    """Frozen protocol implemented by Group D (models/regime_guard_v4.py)."""

    def init_guard_state(
        self,
        state_key: str,
        *,
        initial_snapshot: Mapping[str, Any] | None = None,
        known_regime_snapshots: Mapping[str, Mapping[str, Any]] | None = None,
        scenario_hint: str = "normal",
    ) -> RegimeGuardStateV4:
        ...

    def assess_pre_exhaust_cycle(
        self,
        state: RegimeGuardStateV4,
        cycle_meta: Mapping[str, Any],
        pre_exhaust_channels: Mapping[str, float],
        quality_flags: Mapping[str, bool],
        pre_exhaust_meta: Mapping[str, Any],
    ) -> RegimeGuardDecisionV4:
        ...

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
        ...

    def rollback_to_verified_snapshot(
        self,
        state: RegimeGuardStateV4,
        *,
        reason: str = "rollback",
    ) -> RegimeGuardStateV4:
        ...

    def serialize_guard_state(self, state: RegimeGuardStateV4) -> dict[str, Any]:
        ...

    def deserialize_guard_state(self, payload: Mapping[str, Any]) -> RegimeGuardStateV4:
        ...


# ---------------------------------------------------------------------------
# Config Loading, Scope Guards, Hashing & Unified Input/Output Helpers
# ---------------------------------------------------------------------------


def _default_transfer_v4_config() -> dict[str, Any]:
    """Return built-in default transfer_v4 configuration matching configs/transfer_v4.yaml."""
    base = _default_transfer_v3_config()
    base["version"] = 4
    base["study"] = "reference_weak_leak_v4"
    base["interface_version"] = INTERFACE_VERSION_V4
    base["f0_contract"]["frozen_cycle_key"] = list(FROZEN_CYCLE_KEY_V4)
    base["f0_contract"]["v3_cycle_key_alias"] = ["machine", "cycle_idx", "start_sec"]
    base["reference_v4"] = {
        "alpha": 0.005,
        "min_cal_rank_n": 199,
        "rolling_window_w": 200,
        "local_fit_complete_days": 3,
        "r1_steady_channels": list(R1_STEADY_CHANNEL_COLS_V4),
        "r1_optional_setpoint_col": "pressure_setpoint_bar",
        "r1_require_both_sources_and_target_setpoint": True,
        "r1_support_quantile": 0.95,
        "r1_tie_tol": 1e-9,
        "r1_iqr_to_sigma_divisor": 1.349,
        "r2_block1_n": 199,
        "r2_block2_n": 199,
        "r2_allow_short_block_merge": False,
        "r2_shadow_only": True,
        "arms_6way": list(REFERENCE_6ARM_IDS_V4),
        "counterfactuals_5way": list(COUNTERFACTUAL_IDS_V4),
    }
    base["weak_leak_v4"] = {
        "p4a_max_tau_s": 20,
        "tau_bin_width_s": 1,
        "pressure_drop_bin_width": 0.1,
        "min_ref_cycles_per_bin": 10,
        "min_consecutive_fresh_points": 3,
        "mad_scale_factor": 1.4826,
        "require_fresh_temp_and_press": True,
        "joint_recalibration_alpha": 0.005,
        "min_cal_rank_n": 199,
        "comparisons_5way": list(WEAK_LEAK_5WAY_IDS_V4),
        "z_overlays_2way": list(WEAK_LEAK_Z_OVERLAY_IDS_V4),
    }
    base["regime_stress_v4"] = {
        "scenarios_6way": list(REGIME_SCENARIO_IDS_V4),
        "stress_inject_bursts": [1, 5, 6],
        "feedback_delay_days": 7.0,
        "effective_next_cycle": True,
        "two_channel_strict_isolation": True,
        "separate_observed_vs_simulated": True,
    }
    base["f4_evaluation"] = {
        "run_id": "default_v4",
        "target_fp_per_1000": 5.0,
        "wilson_z": 1.959963984540054,
        "day_block_bootstrap_iters": 500,
        "event_gap_sec": 21600.0,
        "baseline_policy_id": "G1_local_T2",
        "baseline_config_id": "A_rt_r20",
        "fpca_config_id": "D_temp_pc3_joint",
        "cu109_full_max_fp": 14,
        "cu109_w3_max_fp": 3,
        "z_min_first_hit": 19,
        "min_repeat_gain_weeks": 2,
        "h_repro_expected": {
            "A_rt_r20_pooled_first_hit": 19,
            "A_rt_r20_pooled_first_tires": 20,
            "A_rt_r20_pooled_fp": 5,
            "A_rt_r20_pooled_scorable": 7642,
            "per_machine_A_rt_r20": {
                "CU109": {"first_hit": 8, "first_tires": 8, "fp": 4, "scorable": 2914},
                "CU119": {"first_hit": 5, "first_tires": 6, "fp": 1, "scorable": 2787},
                "CU308": {"first_hit": 6, "first_tires": 6, "fp": 0, "scorable": 1941},
            },
            "D_temp_pc3_joint_pooled_first_hit": 19,
            "D_temp_pc3_joint_pooled_first_tires": 20,
            "D_temp_pc3_joint_pooled_fp": 3,
            "D_temp_pc3_joint_pooled_scorable": 7642,
        },
        "four_lines": list(FOUR_LINE_IDS_V4),
    }
    base["outputs"] = {
        "experiments_dir": "experiments/reference_weak_leak_v4",
        "checkpoints_subdir": "checkpoints",
        "predictions_subdir": "predictions",
        "configs_snapshot_subdir": "configs",
        "required_formal_files": [
            "paired_attribution.csv",
            "machine_metrics.csv",
            "cu109_diag_w3.csv",
            "counterfactual_windows.csv",
            "reference_2x2.csv",
            "weak_leak_p4a_tp.csv",
            "regime_stress.csv",
            "coverage.csv",
            "failure_cases.csv",
            "freeze_manifest.json",
        ],
    }
    base["modules_v4"] = {
        "reference_v4": "capsule_leak_pred.models.reference_v4",
        "weak_leak_features_v4": "capsule_leak_pred.features.weak_leak_v4",
        "weak_leak_v4": "capsule_leak_pred.models.weak_leak_v4",
        "regime_guard_v4": "capsule_leak_pred.models.regime_guard_v4",
        "regime_stress_v4": "capsule_leak_pred.evaluation.regime_stress_v4",
    }
    return base


def load_transfer_v4_config(path: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load transfer_v4 YAML and its linked joint_core YAML configuration."""
    if path is None:
        cfg_path = Path(__file__).resolve().parents[3] / "configs" / "transfer_v4.yaml"
    else:
        cfg_path = Path(path)
    transfer_cfg = load_joint_config(cfg_path)
    core_rel = Path(str(transfer_cfg.get("core_config_path", "configs/joint_core.yaml")))
    if core_rel.is_absolute():
        core_path = core_rel
    else:
        repo_root = cfg_path.resolve().parents[1] if cfg_path.parent.name == "configs" else cfg_path.resolve().parent
        cand = repo_root / core_rel
        core_path = cand if cand.exists() else core_rel
    core_cfg = load_joint_config(core_path)
    return transfer_cfg, core_cfg


def assert_v4_dev_scope_allowed(
    machines: Sequence[str],
    transfer_cfg: Mapping[str, Any] | None = None,
) -> None:
    """Enforce v4 scope isolation: CU109/CU119/CU308 only; CU412/CUG02 disabled; CU410 locked."""
    cfg = _default_transfer_v4_config() if transfer_cfg is None else transfer_cfg
    assert_v3_dev_scope_allowed(machines, cfg)


def assert_v4_holdout_gate_satisfied(
    freeze_manifest_path: Path,
    root: Path,
    *,
    require_independent_review: bool = True,
) -> dict[str, Any]:
    """Verify CU410 holdout hard gate against v4 freeze manifest and source hashes."""
    return assert_holdout_gate_satisfied(
        freeze_manifest_path,
        root,
        require_independent_review=require_independent_review,
    )


def _to_json_canonical(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_canonical(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_json_canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_json_canonical(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_canonical(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else round(val, 12)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def compute_config_hash_v4(config_obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest for a configuration object or mapping."""
    canon = _to_json_canonical(config_obj)
    payload = json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def upgrade_transfer_input_v3_to_v4(
    inp: TransferInputV3,
    *,
    acquisition_version: str | Sequence[str] = "v4_acq_1",
    collection_anomaly_flags: Sequence[bool] | bool = False,
    pre_exhaust_steady_ok: Sequence[bool] | bool = True,
) -> TransferInputV3:
    """Ensure TransferInputV3 carries explicit v4 pre-exhaust meta columns without mutating inp."""
    n = inp.n_cycles
    cyc = inp.cycles.copy()

    def _fill_col(name: str, val: Any, dtype: Any) -> None:
        if name in cyc.columns:
            return
        if isinstance(val, (str, bool)):
            cyc[name] = np.full(n, val, dtype=dtype)
        else:
            arr = np.asarray(val, dtype=dtype)
            if arr.size != n:
                raise ValueError(f"Column {name} length {arr.size} != n_cycles {n}")
            cyc[name] = arr.copy()

    _fill_col("acquisition_version", acquisition_version, object)
    _fill_col("collection_anomaly_flag", collection_anomaly_flags, bool)
    _fill_col("pre_exhaust_steady_ok", pre_exhaust_steady_ok, bool)

    new_bundle = JointInputBundle(
        machine=inp.state_key,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        cycles=cyc,
        curves=inp.curves,
        fit_ref=inp.fit_ref,
        rel_t0_cutoff=inp.rel_t0_cutoff,
    )
    return TransferInputV3(
        state_key=inp.state_key,
        split_role=inp.split_role,
        fold_id=inp.fold_id,
        bundle=new_bundle,
        metadata=inp.metadata,
        observations=inp.observations.copy() if inp.observations is not None else None,
        rel_t0_cutoff=inp.rel_t0_cutoff,
        cutoff_abs_time_s=inp.cutoff_abs_time_s,
    )


_OBS_SETPOINT_CACHE: dict[tuple[int, int], tuple[pd.DataFrame, dict[int, float]]] = {}


def _lookup_pressure_setpoint_medians_v4(obs: pd.DataFrame | None) -> dict[int, float]:
    """Build or fetch cycle_idx -> pre-exhaust median pressure_setpoint_bar map in one vectorized pass."""
    if obs is None or obs.empty or "pressure_setpoint_bar" not in obs.columns:
        return {}
    key = (id(obs), len(obs))
    cached = _OBS_SETPOINT_CACHE.get(key)
    if cached is not None and cached[0] is obs:
        return cached[1]
    sp_vals = obs["pressure_setpoint_bar"].to_numpy(dtype=np.float64)
    m = (
        obs["stage"].isin(["P2A", "P2B", "P3A", "P3B"]).to_numpy(dtype=bool)
        & obs["pressure_setpoint_valid"].to_numpy(dtype=bool)
        & np.isfinite(sp_vals)
    )
    if not np.any(m):
        sp_map: dict[int, float] = {}
    else:
        sub = pd.DataFrame(
            {
                "cycle_idx": obs["cycle_idx"].to_numpy(dtype=np.int64)[m],
                "sp": sp_vals[m],
            }
        )
        sp_map = {
            int(k): float(v)
            for k, v in sub.groupby("cycle_idx", sort=False)["sp"].median().items()
            if math.isfinite(float(v))
        }
    if len(_OBS_SETPOINT_CACHE) >= 16:
        _OBS_SETPOINT_CACHE.clear()
    _OBS_SETPOINT_CACHE[key] = (obs, sp_map)
    return sp_map


def _extract_pre_exhaust_batch_v4(
    inp: TransferInputV3,
) -> tuple[list[dict[str, float]], list[PreExhaustMetaV4]]:
    """Vectorized extraction of pre-exhaust steady dicts and PreExhaustMetaV4 rows for all cycles."""
    cyc = inp.cycles
    n = int(inp.n_cycles)
    if n == 0:
        return [], []
    sp_map = _lookup_pressure_setpoint_medians_v4(inp.observations)
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64).tolist()
    starts = cyc["start_sec"].to_numpy(dtype=np.int64).tolist()

    col_vecs: dict[str, list[float]] = {}
    for col in R1_STEADY_CHANNEL_COLS_V4:
        if col in cyc.columns:
            arr = cyc[col].to_numpy(dtype=np.float64)
            col_vecs[col] = [float(x) if math.isfinite(float(x)) else float("nan") for x in arr.tolist()]
        else:
            col_vecs[col] = [float("nan")] * n

    pre_ex_list: list[dict[str, float]] = []
    for i in range(n):
        d: dict[str, float] = {col: col_vecs[col][i] for col in R1_STEADY_CHANNEL_COLS_V4}
        d["pressure_setpoint_bar"] = sp_map.get(cids[i], float("nan"))
        pre_ex_list.append(d)

    def _str_col(name: str, default: str) -> list[str]:
        if name in cyc.columns:
            return [str(x) for x in cyc[name].tolist()]
        return [str(default)] * n

    def _bool_col(name: str, default: bool) -> list[bool]:
        if name in cyc.columns:
            return [bool(x) for x in cyc[name].to_numpy(dtype=bool).tolist()]
        return [bool(default)] * n

    acq_v = _str_col("acquisition_version", str(inp.metadata.temp_source_type))
    col_anom = _bool_col("collection_anomaly_flag", False)
    steady_ok = _bool_col("pre_exhaust_steady_ok", True)
    cap_id = _str_col("capsule_id", "")
    cap_ver = _bool_col("capsule_id_verified", False)
    blad_chg = _bool_col("bladder_change_flag", False)
    rec_id = _str_col("recipe_id", "")
    rec_ver = _bool_col("recipe_verified", False)
    long_stop = _bool_col("long_stop_flag", False)

    sk = str(inp.state_key)
    meta_list = [
        PreExhaustMetaV4(
            anon_machine_key=sk,
            cycle_idx=int(cids[i]),
            start_sec=int(starts[i]),
            acquisition_version=acq_v[i],
            collection_anomaly_flag=col_anom[i],
            pre_exhaust_steady_ok=steady_ok[i],
            capsule_id=cap_id[i],
            capsule_id_verified=cap_ver[i],
            bladder_change_flag=blad_chg[i],
            recipe_id=rec_id[i],
            recipe_verified=rec_ver[i],
            long_stop_flag=long_stop[i],
        )
        for i in range(n)
    ]
    return pre_ex_list, meta_list


def extract_pre_exhaust_steady_row_v4(
    inp: TransferInputV3,
    row_idx: int,
) -> dict[str, float]:
    """Extract causally available pre-exhaust steady channels for cycle row_idx (R1/C/D safe)."""
    row = inp.cycles.iloc[int(row_idx)]
    out: dict[str, float] = {}
    for col in R1_STEADY_CHANNEL_COLS_V4:
        val = float(row[col]) if col in inp.cycles.columns else float("nan")
        out[col] = val if math.isfinite(val) else float("nan")
    # Optional setpoint: strictly from pre-exhaust observations if available, never imputed.
    cid = int(row["cycle_idx"])
    sp_map = _lookup_pressure_setpoint_medians_v4(inp.observations)
    out["pressure_setpoint_bar"] = sp_map.get(cid, float("nan"))
    return out


def extract_pre_exhaust_meta_row_v4(
    inp: TransferInputV3,
    row_idx: int,
) -> PreExhaustMetaV4:
    """Extract PreExhaustMetaV4 for cycle row_idx without reading labels or post-exhaust data."""
    row = inp.cycles.iloc[int(row_idx)]
    return PreExhaustMetaV4(
        anon_machine_key=str(inp.state_key),
        cycle_idx=int(row["cycle_idx"]),
        start_sec=int(row["start_sec"]),
        acquisition_version=str(row.get("acquisition_version", inp.metadata.temp_source_type)),
        collection_anomaly_flag=bool(row.get("collection_anomaly_flag", False)),
        pre_exhaust_steady_ok=bool(row.get("pre_exhaust_steady_ok", True)),
        capsule_id=str(row["capsule_id"]),
        capsule_id_verified=bool(row["capsule_id_verified"]),
        bladder_change_flag=bool(row["bladder_change_flag"]),
        recipe_id=str(row["recipe_id"]),
        recipe_verified=bool(row["recipe_verified"]),
        long_stop_flag=bool(row["long_stop_flag"]),
    )


def build_v4_unified_input_view(inp: TransferInputV3) -> dict[str, Any]:
    """Build explicit unified-field view exposing all 10 V4_UNIFIED_INPUT_FIELDS."""
    obs = inp.require_observations()
    cyc = inp.cycles
    cids_cyc = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    anch_sec_map = dict(
        zip(
            cids_cyc.tolist(),
            np.where(
                cyc["anchor_valid"].to_numpy(dtype=bool),
                cyc["anchor_sec"].to_numpy(dtype=np.float64),
                float("nan"),
            ).tolist(),
            strict=True,
        )
    )
    obs_cids = obs["cycle_idx"].to_numpy(dtype=np.int64)
    rel_t0 = obs["rel_t0_s"].to_numpy(dtype=np.float64)
    # Causally reveal t0 strictly at/after exhaust onset (rel_t0_s finite).
    t0_obs = np.where(
        np.isfinite(rel_t0),
        np.array([anch_sec_map.get(int(c), float("nan")) for c in obs_cids], dtype=np.float64),
        float("nan"),
    )
    if inp.cutoff_abs_time_s is not None:
        t_cut = np.full(len(obs), float(inp.cutoff_abs_time_s), dtype=np.float64)
    elif inp.rel_t0_cutoff is not None:
        t_cut = np.where(np.isfinite(t0_obs), t0_obs + float(inp.rel_t0_cutoff), float("nan"))
    else:
        t_cut = np.full(len(obs), float("nan"), dtype=np.float64)

    pre_meta_rows = [asdict(extract_pre_exhaust_meta_row_v4(inp, i)) for i in range(inp.n_cycles)]
    return {
        "anon_machine_key": str(inp.state_key),
        "cycle_idx": cids_cyc.copy(),
        "stage": obs["stage"].to_numpy(dtype=object),
        "t_obs": obs["obs_time_s"].to_numpy(dtype=np.float64),
        "t_arr": obs["arrival_time_s"].to_numpy(dtype=np.float64),
        "t_cut": t_cut,
        "t0": t0_obs,
        "channels": {
            "temp": obs["temp_c"].to_numpy(dtype=np.float64),
            "press": obs["pressure_bar"].to_numpy(dtype=np.float64),
            "valve": obs["valve_pct"].to_numpy(dtype=np.float64),
            "pressure_setpoint": obs["pressure_setpoint_bar"].to_numpy(dtype=np.float64),
            "pre_exhaust_steady": cyc[
                [c for c in R1_STEADY_CHANNEL_COLS_V4 if c in cyc.columns]
            ].copy(),
        },
        "quality_flags": {
            "fresh_temp": obs["temp_fresh"].to_numpy(dtype=bool),
            "fresh_press": obs["pressure_fresh"].to_numpy(dtype=bool),
            "temp_valid": obs["temp_valid"].to_numpy(dtype=bool),
            "pressure_valid": obs["pressure_valid"].to_numpy(dtype=bool),
            "valve_valid": obs["valve_valid"].to_numpy(dtype=bool),
            "valve_fresh": obs["valve_fresh"].to_numpy(dtype=bool),
            "pressure_setpoint_valid": obs["pressure_setpoint_valid"].to_numpy(dtype=bool),
            "before_unload": obs["before_unload"].to_numpy(dtype=bool),
            "late_gate_ok": obs["late_gate_ok"].to_numpy(dtype=bool),
        },
        "pre_exhaust_meta": pd.DataFrame(pre_meta_rows),
    }


def validate_v4_unified_input(inp: TransferInputV3) -> None:
    """Strictly validate v4 label isolation, unique frozen cycle key, and clock causality."""
    forbidden_c = FORBIDDEN_INPUT_LABEL_COLS_V4.intersection(inp.cycles.columns)
    if forbidden_c:
        raise ValueError(f"v4 cycles must not contain label columns: {sorted(forbidden_c)}")

    cyc = inp.cycles
    if inp.n_cycles > 0:
        cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
        starts = cyc["start_sec"].to_numpy(dtype=np.int64)
        days = cyc["day"].to_numpy(dtype=np.int64)
        keys = list(zip([inp.state_key] * inp.n_cycles, cids.tolist(), starts.tolist(), strict=True))
        if len(set(keys)) != inp.n_cycles:
            raise ValueError(f"Duplicate frozen cycle keys {FROZEN_CYCLE_KEY_V4} detected")
        if np.any(np.diff(starts) < 0):
            raise ValueError("Non-monotonic start_sec in TransferInputV3.cycles")
        if np.any(np.diff(days) < 0):
            raise ValueError("Non-monotonic day in TransferInputV3.cycles")

    if inp.observations is not None:
        obs = inp.observations
        forbidden_o = FORBIDDEN_INPUT_LABEL_COLS_V4.intersection(obs.columns)
        if forbidden_o:
            raise ValueError(f"v4 observations must not contain label columns: {sorted(forbidden_o)}")
        missing_o = [c for c in CAUSAL_OBS_COLUMNS_V3 if c not in obs.columns]
        if missing_o:
            raise ValueError(f"v4 observations missing columns: {missing_o}")
        if not obs.empty:
            obs_t = obs["obs_time_s"].to_numpy(dtype=np.float64)
            arr_t = obs["arrival_time_s"].to_numpy(dtype=np.float64)
            if np.any(arr_t + 1e-9 < obs_t):
                raise ValueError("v4 input causality violation: t_arr < t_obs")
            pre_m = ~obs["stage"].isin(["P4A", "B_P4B"]).to_numpy(dtype=bool)
            rel_t0 = obs["rel_t0_s"].to_numpy(dtype=np.float64)
            if np.any(pre_m & np.isfinite(rel_t0)):
                raise ValueError("v4 input causality violation: finite rel_t0_s prior to exhaust")
            if inp.cutoff_abs_time_s is not None:
                cut = float(inp.cutoff_abs_time_s)
                if np.any(arr_t > cut + 1e-9) or np.any(obs_t > cut + 1e-9):
                    raise ValueError("v4 input cutoff violation: observation past cutoff_abs_time_s")


def upgrade_v3_scores_to_v4(
    scores_v3_df: pd.DataFrame,
    eval_input: TransferInputV3,
    config_obj: Any,
    *,
    norm_scores: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
    threshold_on_norm: bool = False,
    scorable_statuses: Sequence[str] | None = None,
    ref_accept_times: np.ndarray | float = float("nan"),
    segment_tags: Sequence[str] | str = "unknown",
    regime_prompts: Sequence[str] | str = "normal",
) -> pd.DataFrame:
    """Upgrade a PER_TIME_SCORE_COLUMNS_V3 DataFrame to canonical PER_TIME_SCORE_COLUMNS_V4."""
    cfg_hash = compute_config_hash_v4(config_obj)
    n_rows = len(scores_v3_df)
    if n_rows == 0:
        empty_cols = list(PER_TIME_SCORE_COLUMNS_V4) + [
            c for c in OPTIONAL_SCORE_COLUMNS_V3 if c not in PER_TIME_SCORE_COLUMNS_V4
        ]
        return pd.DataFrame(columns=empty_cols)

    cid_to_start = dict(
        zip(
            eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
            eval_input.cycles["start_sec"].to_numpy(dtype=np.int64).tolist(),
            strict=True,
        )
    )
    cids = scores_v3_df["cycle_idx"].to_numpy(dtype=np.int64)
    starts = np.array([cid_to_start[int(c)] for c in cids.tolist()], dtype=np.int64)
    sc = scores_v3_df["scorable"].to_numpy(dtype=bool)
    raw = scores_v3_df["raw_score"].to_numpy(dtype=np.float64)
    ev_t = scores_v3_df["evidence_time_s"].to_numpy(dtype=np.float64)
    fb = (
        scores_v3_df["fallback_used"].to_numpy(dtype=bool)
        if "fallback_used" in scores_v3_df.columns
        else np.zeros(n_rows, dtype=bool)
    )
    reasons = scores_v3_df["reason"].fillna("").astype(str).to_numpy(dtype=object)

    norm_arr = (
        np.asarray(norm_scores, dtype=np.float64)
        if norm_scores is not None
        else np.full(n_rows, np.nan, dtype=np.float64)
    )
    thr_arr = (
        np.asarray(thresholds, dtype=np.float64)
        if thresholds is not None
        else scores_v3_df["threshold"].to_numpy(dtype=np.float64)
    )
    basis = norm_arr if threshold_on_norm else raw
    margin_arr = np.where(
        sc & np.isfinite(basis) & np.isfinite(thr_arr),
        basis - thr_arr,
        np.nan,
    ).astype(np.float64)

    if scorable_statuses is not None:
        st_arr = np.asarray(scorable_statuses, dtype=object)
    else:
        st_arr = np.where(
            sc,
            np.where(fb, "fallback_scorable", "scorable"),
            np.where(
                scores_v3_df["stage"].astype(str) == "NOT_APPLICABLE",
                "not_applicable",
                "insufficient_info",
            ),
        ).astype(object)

    # Ensure fallback_scorable or non-scorable rows always retain a non-empty reason.
    blank_r = np.asarray([not str(x).strip() for x in reasons.tolist()], dtype=bool)
    need_unsc = (~sc) & blank_r
    need_fb = sc & (st_arr == "fallback_scorable") & blank_r
    if np.any(need_unsc):
        reasons[need_unsc] = "unscorable"
    if np.any(need_fb):
        reasons[need_fb] = "fallback_used"

    if np.ndim(ref_accept_times) == 0:
        acc_arr = np.full(n_rows, float(ref_accept_times), dtype=np.float64)
    else:
        acc_arr = np.asarray(ref_accept_times, dtype=np.float64)

    seg_arr = (
        np.full(n_rows, str(segment_tags), dtype=object)
        if isinstance(segment_tags, str)
        else np.asarray(segment_tags, dtype=object)
    )
    reg_arr = (
        np.full(n_rows, str(regime_prompts), dtype=object)
        if isinstance(regime_prompts, str)
        else np.asarray(regime_prompts, dtype=object)
    )

    out = scores_v3_df.copy()
    out["anon_machine_key"] = np.full(n_rows, eval_input.state_key, dtype=object)
    out["start_sec"] = starts
    out["config_hash"] = np.full(n_rows, cfg_hash, dtype=object)
    out["branch_id"] = out["branch"].astype(str).to_numpy(dtype=object)
    out["evidence_time"] = ev_t.copy()
    out["norm_score"] = norm_arr
    out["threshold"] = thr_arr
    out["margin"] = margin_arr
    out["scorable_status"] = st_arr
    out["reason"] = reasons
    out["reject_or_fallback_reason"] = reasons.copy()
    out["ref_accept_time"] = acc_arr
    out["segment_tag"] = seg_arr
    out["regime_prompt"] = reg_arr

    ordered = list(PER_TIME_SCORE_COLUMNS_V4) + [
        c for c in out.columns if c not in PER_TIME_SCORE_COLUMNS_V4
    ]
    return out[ordered]


def build_v4_score_frame(
    eval_input: TransferInputV3,
    config_spec: RouteConfigSpec,
    branch_id: str,
    score_matrix: np.ndarray,
    scorable_mask: np.ndarray,
    *,
    offsets_s: np.ndarray | None = None,
    stage: str | np.ndarray = "P4A",
    ref_version: str = INTERFACE_VERSION_V4,
    ref_accept_time: float = float("nan"),
    segment_tag: str = "unknown",
    regime_prompt: str = "normal",
    unscorable_reasons: Sequence[str] | str = "missing_branch_input",
    timing_label: str = "causal_online_p4a",
    fallback_used: np.ndarray | bool = False,
    support_n: np.ndarray | float = float("nan"),
    is_applicable: bool = True,
    ref_mode: str = "raw_uncalibrated",
    threshold: float = float("nan"),
    norm_matrix: np.ndarray | None = None,
    arrival_delay_s: float = 0.0,
    arrival_times_matrix: np.ndarray | None = None,
    evidence_times_matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build canonical PER_TIME_SCORE_COLUMNS_V4 DataFrame from an (N, T) tensor."""
    v3_df = build_per_time_score_frame_v3(
        eval_input,
        config_spec.config_id,
        branch_id,
        score_matrix,
        scorable_mask,
        offsets_s=offsets_s,
        stage=stage,
        ref_version=ref_version,
        unscorable_reasons=unscorable_reasons,
        timing_label=timing_label,
        fallback_used=fallback_used,
        support_n=support_n,
        is_applicable=is_applicable,
        ref_mode=ref_mode,
        threshold=threshold,
        arrival_delay_s=arrival_delay_s,
        arrival_times_matrix=arrival_times_matrix,
        evidence_times_matrix=evidence_times_matrix,
    )
    norm_flat: np.ndarray | None = None
    if norm_matrix is not None and not v3_df.empty:
        # Match row expansion order used by build_per_time_score_frame_v2.
        eff_sc = (
            np.asarray(scorable_mask, dtype=bool)
            & np.isfinite(score_matrix)
            & eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)[:, None]
            & np.isfinite(eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64))[:, None]
        )
        r_ix, c_ix = np.nonzero(eff_sc)
        norm_flat = np.full(len(v3_df), np.nan, dtype=np.float64)
        if r_ix.size > 0:
            norm_flat[: r_ix.size] = norm_matrix[r_ix, c_ix]
    return upgrade_v3_scores_to_v4(
        v3_df,
        eval_input,
        config_spec,
        norm_scores=norm_flat,
        ref_accept_times=ref_accept_time,
        segment_tags=segment_tag,
        regime_prompts=regime_prompt,
    )


def build_not_applicable_score_frame_v4(
    eval_input: TransferInputV3,
    config: RouteConfigSpec,
    reason: str,
    *,
    branch_id: str = "not_applicable",
    scorable_status: str = "not_applicable",
    ref_version: str = INTERFACE_VERSION_V4,
    ref_accept_time: float = float("nan"),
    segment_tag: str = "unknown",
    regime_prompt: str = "normal",
    arrival_delay_s: float = 0.0,
) -> pd.DataFrame:
    """Build explicit unscorable PER_TIME_SCORE_COLUMNS_V4 frame when branch cannot run."""
    v3_df = build_not_applicable_score_frame_v3(
        eval_input,
        config,
        reason,
        branch=branch_id,
        ref_version=ref_version,
        arrival_delay_s=arrival_delay_s,
    )
    st_arr = [str(scorable_status)] * len(v3_df)
    return upgrade_v3_scores_to_v4(
        v3_df,
        eval_input,
        config,
        scorable_statuses=st_arr,
        ref_accept_times=ref_accept_time,
        segment_tags=segment_tag,
        regime_prompts=regime_prompt,
    )


def validate_v4_score_frame(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    config: RouteConfigSpec,
    *,
    require_all_cycles: bool = True,
) -> None:
    """Strictly validate PER_TIME_SCORE_COLUMNS_V4, dual/prefix clocks, NaN rules & unified enums."""
    validate_per_time_scores_v3(
        scores_df,
        eval_input,
        config,
        require_all_cycles=require_all_cycles,
    )
    missing = [c for c in PER_TIME_SCORE_COLUMNS_V4 if c not in scores_df.columns]
    if missing:
        raise ValueError(f"Missing required v4 unified output columns: {missing}")
    if scores_df.empty:
        return

    bad_ak = {str(x) for x in pd.unique(scores_df["anon_machine_key"])} - {eval_input.state_key}
    if bad_ak:
        raise ValueError(f"Unexpected anon_machine_key in v4 score frame: {sorted(bad_ak)}")

    for col in ("config_hash", "branch_id", "scorable_status", "segment_tag", "regime_prompt"):
        ser = scores_df[col]
        if ser.isna().any() or bool((ser.astype(str).str.strip() == "").any()):
            raise ValueError(f"v4 score frame requires non-empty {col}")

    bad_st = {str(x) for x in pd.unique(scores_df["scorable_status"])} - set(SCORABLE_STATUS_VALUES_V4)
    if bad_st:
        raise ValueError(f"Invalid scorable_status values: {sorted(bad_st)}")
    bad_seg = {str(x) for x in pd.unique(scores_df["segment_tag"])} - set(SEGMENT_TAG_VALUES_V4)
    if bad_seg:
        raise ValueError(f"Invalid segment_tag values: {sorted(bad_seg)}")
    bad_reg = {str(x) for x in pd.unique(scores_df["regime_prompt"])} - set(REGIME_PROMPT_VALUES_V4)
    if bad_reg:
        raise ValueError(f"Invalid regime_prompt values: {sorted(bad_reg)}")

    sc = scores_df["scorable"].to_numpy(dtype=bool)
    st = scores_df["scorable_status"].astype(str).to_numpy(dtype=object)
    st_true = np.isin(st, list(SCORABLE_TRUE_STATUSES_V4))
    if not np.array_equal(sc, st_true):
        raise ValueError("scorable boolean inconsistent with scorable_status enum")

    ev_v4 = scores_df["evidence_time"].to_numpy(dtype=np.float64)
    ev_v3 = scores_df["evidence_time_s"].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(ev_v4)) or not np.allclose(ev_v4, ev_v3, rtol=0.0, atol=1e-9):
        raise ValueError("evidence_time must be finite and equal evidence_time_s")

    # Enforce cutoff_abs_time_s and rel_t0_cutoff on all scorable rows.
    sc_idx = np.flatnonzero(sc)
    if sc_idx.size > 0:
        if eval_input.cutoff_abs_time_s is not None:
            cut_abs = float(eval_input.cutoff_abs_time_s)
            if np.any(ev_v4[sc_idx] > cut_abs + 1e-9):
                raise ValueError("Causality violation: scorable row evidence_time > cutoff_abs_time_s")
        if eval_input.rel_t0_cutoff is not None:
            cid_to_anch = dict(
                zip(
                    eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                    eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64).tolist(),
                    strict=True,
                )
            )
            sc_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)[sc_idx]
            sc_stages = scores_df["stage"].astype(str).to_numpy(dtype=object)[sc_idx]
            for pos_r, cid_v, stg_v in zip(sc_idx.tolist(), sc_cids.tolist(), sc_stages.tolist(), strict=True):
                if stg_v in ("P4A", "B_P4B"):
                    anch = float(cid_to_anch.get(int(cid_v), float("nan")))
                    if math.isfinite(anch) and ev_v4[pos_r] > anch + float(eval_input.rel_t0_cutoff) + 1e-9:
                        raise ValueError("Causality violation: P4A scorable row evidence_time > t0 + rel_t0_cutoff")

    # Verify cycle start_sec alignment and ref_accept_time <= cycle start_sec when finite.
    cid_to_start = dict(
        zip(
            eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
            eval_input.cycles["start_sec"].to_numpy(dtype=np.int64).tolist(),
            strict=True,
        )
    )
    row_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
    exp_starts = np.array([cid_to_start[int(c)] for c in row_cids.tolist()], dtype=np.int64)
    got_starts = scores_df["start_sec"].to_numpy(dtype=np.int64)
    if not np.array_equal(got_starts, exp_starts):
        raise ValueError("v4 score frame start_sec mismatch against eval_input.cycles")

    acc_t = scores_df["ref_accept_time"].to_numpy(dtype=np.float64)
    acc_fin = np.isfinite(acc_t)
    if np.any(acc_fin & (acc_t > exp_starts.astype(np.float64) + 1e-9)):
        raise ValueError("Causality violation: ref_accept_time > cycle start_sec (must take effect next cycle)")

    # Verify margin consistency and non-empty reject_or_fallback_reason when required.
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    norm = scores_df["norm_score"].to_numpy(dtype=np.float64)
    thr = scores_df["threshold"].to_numpy(dtype=np.float64)
    margin = scores_df["margin"].to_numpy(dtype=np.float64)
    m_fin = np.isfinite(margin)
    if np.any(m_fin & ((~sc) | (~np.isfinite(thr)))):
        raise ValueError("margin can only be finite when scorable=True and threshold is finite")
    if np.any(m_fin):
        idx_m = np.flatnonzero(m_fin)
        diff_raw = np.abs(margin[idx_m] - (raw[idx_m] - thr[idx_m]))
        diff_norm = np.abs(margin[idx_m] - (norm[idx_m] - thr[idx_m]))
        ok_m = (np.isfinite(diff_raw) & (diff_raw <= 1e-9)) | (np.isfinite(diff_norm) & (diff_norm <= 1e-9))
        if not np.all(ok_m):
            raise ValueError("Finite margin must equal raw_score - threshold or norm_score - threshold")

    need_reason = (~sc) | (st == "fallback_scorable")
    if np.any(need_reason):
        rr = scores_df["reject_or_fallback_reason"].iloc[np.flatnonzero(need_reason)]
        if rr.isna().any() or bool((rr.astype(str).str.strip() == "").any()):
            raise ValueError("Rows with non-scorable or fallback status must carry reject_or_fallback_reason")


def validate_v4_cycle_decisions(dec: CycleDecisionV4, eval_input: TransferInputV3) -> None:
    """Validate 1:1 cycle alignment and enum invariants on CycleDecisionV4."""
    n = eval_input.n_cycles
    if dec.state_key != eval_input.state_key:
        raise ValueError(f"CycleDecisionV4.state_key {dec.state_key!r} != {eval_input.state_key!r}")
    if not np.array_equal(dec.cycle_idx, eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)):
        raise ValueError("CycleDecisionV4.cycle_idx mismatch against eval_input.cycles")
    if not np.array_equal(dec.start_sec, eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)):
        raise ValueError("CycleDecisionV4.start_sec mismatch against eval_input.cycles")
    if n == 0:
        return
    bad_seg = set(dec.segment_tags.astype(str).tolist()) - set(SEGMENT_TAG_VALUES_V4)
    if bad_seg:
        raise ValueError(f"Invalid segment_tags in CycleDecisionV4: {sorted(bad_seg)}")
    bad_reg = set(dec.regime_prompts.astype(str).tolist()) - set(REGIME_PROMPT_VALUES_V4)
    if bad_reg:
        raise ValueError(f"Invalid regime_prompts in CycleDecisionV4: {sorted(bad_reg)}")
    bad_st = set(dec.scorable_status.astype(str).tolist()) - set(SCORABLE_STATUS_VALUES_V4)
    if bad_st:
        raise ValueError(f"Invalid scorable_status in CycleDecisionV4: {sorted(bad_st)}")
    if np.any(dec.alarm & (~dec.scorable)):
        raise ValueError("CycleDecisionV4 cannot emit alarm=True when scorable=False")
    acc_fin = np.isfinite(dec.ref_accept_times)
    if np.any(acc_fin & (dec.ref_accept_times > dec.start_sec.astype(np.float64) + 1e-9)):
        raise ValueError("CycleDecisionV4 ref_accept_times > cycle start_sec")


# ---------------------------------------------------------------------------
# Reference Step 1 Policy Adapter & Causal v4 Replay Runner
# ---------------------------------------------------------------------------


class BaselineG1PolicyAdapterV4:
    """Reference ReferencePolicyV4 wrapping BaselineG1FixedPolicyV3 for Step 1 checks."""

    def __init__(self) -> None:
        self._v3 = BaselineG1FixedPolicyV3()

    def list_specs(self) -> list[ReferenceSpecV4]:
        return [
            ReferenceSpecV4(
                policy_id="G1_local_T0",
                family="G1_T0",
                alpha=0.005,
                min_cal_rank_n=199,
                rolling_window_w=0,
                local_fit_complete_days=3,
                description="Step 1 reference adapter wrapping G1_local_T0.",
            )
        ]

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
        summaries: list[SourceReferenceSummaryV3] = []
        r1_profiles: dict[str, SourceR1ProfileV4] = {}
        max_start = 0.0
        for f_in, c_in in zip(source_fit_inputs, source_cal_inputs, strict=True):
            fit_r = scorer.fit(f_in, scorer_cfg, seed=seed)
            f_max, f_sc = compute_whole_cycle_max_scores_v3(scorer.score(f_in, fit_r), f_in)
            c_max, c_sc = compute_whole_cycle_max_scores_v3(scorer.score(c_in, fit_r), c_in)
            f_vals = f_max[f_sc]
            c_vals = c_max[c_sc]
            res_floor = estimate_measurement_resolution(f_vals, min_floor=0.05)
            summaries.append(
                SourceReferenceSummaryV3(
                    source_key=f_in.state_key,
                    fit_scores=f_vals,
                    cal_scores=c_vals,
                    fit_resolution_floor=res_floor,
                )
            )
            r1_profiles[f_in.state_key] = SourceR1ProfileV4(
                source_key=f_in.state_key,
                active_channels=(),
                channel_medians={},
                channel_iqrs={},
                channel_resolutions={},
                setpoint_valid=False,
                setpoint_median=float("nan"),
                setpoint_iqr=float("nan"),
                setpoint_resolution=0.05,
                fit_distance_q95=float("nan"),
                calibrated_threshold=float("nan"),
                fit_n=int(f_in.n_cycles),
                cal_n=int(c_in.n_cycles),
                applicable=False,
                reason="baseline_g1_adapter_no_r1",
            )
            if c_in.n_cycles > 0:
                max_start = max(max_start, float(c_in.cycles["start_sec"].max()))
        v3_spec = AutoRefSpecV3(
            policy_id=spec.policy_id,
            family=spec.family,
            alpha=spec.alpha,
            min_cal_rank_n=spec.min_cal_rank_n,
            rolling_window_w=spec.rolling_window_w,
            local_fit_complete_days=spec.local_fit_complete_days,
        )
        g3_pr = self._v3.fit_source_prior(summaries, v3_spec)
        return SourcePriorV4(
            policy_id=spec.policy_id,
            family=spec.family,
            g3_prior=g3_pr,
            r1_profiles=r1_profiles,
            prior_version=g3_pr.prior_version,
            prior_accept_time=max_start,
            applicable=g3_pr.applicable,
            reason=g3_pr.reason,
        )

    def _to_v3_spec(self, spec: ReferenceSpecV4) -> AutoRefSpecV3:
        return AutoRefSpecV3(
            policy_id=spec.policy_id,
            family=spec.family,
            alpha=spec.alpha,
            min_cal_rank_n=spec.min_cal_rank_n,
            rolling_window_w=spec.rolling_window_w,
            local_fit_complete_days=spec.local_fit_complete_days,
        )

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
        v3_st = self._v3.init_target_state(
            state_key,
            config_id,
            self._to_v3_spec(spec),
            prior=prior.g3_prior if prior is not None else None,
            target_history=target_history,
            scenario=scenario,
        )
        seg = "stable" if v3_st.ready else "waiting"
        acc_t = (
            float(init_accept_time)
            if math.isfinite(float(init_accept_time))
            else (0.0 if v3_st.ready else float("nan"))
        )
        st = ReferenceStateV4(
            state_key=v3_st.state_key,
            config_id=v3_st.config_id,
            spec=spec,
            prior=prior,
            scenario=v3_st.scenario,
            active_mode=v3_st.active_mode,
            segment_tag=seg,
            ready=v3_st.ready,
            ref_version=v3_st.ref_version,
            ref_accept_time=acc_t,
            step_count=v3_st.step_count,
            onboarding_start_day=v3_st.onboarding_start_day,
            onboarding_start_sec=v3_st.onboarding_start_sec,
            completed_days=v3_st.completed_days,
            local_fit_scores=v3_st.local_fit_scores,
            local_cal_scores=v3_st.local_cal_scores,
            local_h0_threshold=v3_st.local_h0_threshold,
            local_ready=v3_st.local_ready,
            extra={"v3_state": self._v3.serialize_state(v3_st)},
        )
        if st.ready:
            st.last_verified_snapshot = self.serialize_state(st)
        return st

    def get_decision(
        self,
        state: ReferenceStateV4,
        *,
        pre_exhaust: Mapping[str, float] | None = None,
    ) -> ReferenceDecisionV4:
        del pre_exhaust
        v3_st = self._v3.deserialize_state(state.extra["v3_state"])
        dec = self._v3.get_threshold(v3_st)
        seg = "stable" if dec.ready else "waiting"
        return ReferenceDecisionV4(
            state_key=dec.state_key,
            policy_id=dec.policy_id,
            ready=dec.ready,
            threshold=dec.threshold,
            status=dec.status,
            active_mode=dec.active_mode,
            segment_tag=seg,
            ref_version=dec.ref_version,
            ref_accept_time=state.ref_accept_time if dec.ready else float("nan"),
            reason=dec.reason,
            target_valid_n=dec.target_valid_n,
            local_cal_n=dec.local_cal_n,
            local_ready=dec.local_ready,
            m_active=dec.m_active,
            s_active=dec.s_active,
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
        v3_st = self._v3.deserialize_state(state.extra["v3_state"])
        before = self.get_decision(state)
        eff_q = bool(quality_valid and not quarantine_updates)
        nxt_v3, rec_v3 = self._v3.update_after_cycle(
            v3_st,
            cycle_idx=cycle_idx,
            day=day,
            start_sec=start_sec,
            cycle_score=cycle_score,
            scorable=scorable,
            alarm=alarm,
            quality_valid=eff_q,
            suspected_switch=suspected_switch,
        )
        seg_after = "stable" if nxt_v3.ready else "waiting"
        acc_after = state.ref_accept_time
        if rec_v3.switched_between_cycles and nxt_v3.ready:
            acc_after = float(start_sec)
        nxt = ReferenceStateV4(
            state_key=nxt_v3.state_key,
            config_id=nxt_v3.config_id,
            spec=state.spec,
            prior=state.prior,
            scenario=nxt_v3.scenario,
            active_mode=nxt_v3.active_mode,
            segment_tag=seg_after,
            ready=nxt_v3.ready,
            ref_version=nxt_v3.ref_version,
            ref_accept_time=acc_after,
            step_count=nxt_v3.step_count,
            onboarding_start_day=nxt_v3.onboarding_start_day,
            onboarding_start_sec=nxt_v3.onboarding_start_sec,
            completed_days=nxt_v3.completed_days,
            local_fit_scores=nxt_v3.local_fit_scores,
            local_cal_scores=nxt_v3.local_cal_scores,
            local_h0_threshold=nxt_v3.local_h0_threshold,
            local_ready=nxt_v3.local_ready,
            quarantined_count=state.quarantined_count + int(not rec_v3.admitted_to_update_queue),
            admitted_count=state.admitted_count + int(rec_v3.admitted_to_update_queue),
            last_verified_snapshot=state.last_verified_snapshot,
            extra={"v3_state": self._v3.serialize_state(nxt_v3)},
        )
        if rec_v3.switched_between_cycles and nxt.ready:
            nxt.last_verified_snapshot = self.serialize_state(nxt)
        after = self.get_decision(nxt)
        rec = ReferenceUpdateRecordV4(
            state_key=state.state_key,
            cycle_idx=int(cycle_idx),
            day=int(day),
            policy_id=state.spec.policy_id,
            action=rec_v3.action,
            admitted=rec_v3.admitted_to_update_queue,
            switched_between_cycles=rec_v3.switched_between_cycles,
            segment_before=before.segment_tag,
            segment_after=after.segment_tag,
            threshold_before=before.threshold,
            threshold_after=after.threshold,
            ref_version_after=after.ref_version,
            ref_accept_time_after=acc_after,
            reason=rec_v3.reason,
        )
        return nxt, rec

    def clone_state(self, state: ReferenceStateV4) -> ReferenceStateV4:
        cloned = self.deserialize_state(self.serialize_state(state))
        cloned.prior = state.prior
        cloned.last_verified_snapshot = (
            json.loads(json.dumps(state.last_verified_snapshot))
            if state.last_verified_snapshot is not None
            else None
        )
        return cloned

    def serialize_state(self, state: ReferenceStateV4) -> dict[str, Any]:
        return {
            "state_key": state.state_key,
            "config_id": state.config_id,
            "spec": asdict(state.spec),
            "scenario": state.scenario,
            "active_mode": state.active_mode,
            "segment_tag": state.segment_tag,
            "ready": state.ready,
            "ref_version": state.ref_version,
            "ref_accept_time": None if not math.isfinite(state.ref_accept_time) else state.ref_accept_time,
            "step_count": state.step_count,
            "onboarding_start_day": state.onboarding_start_day,
            "onboarding_start_sec": None if not math.isfinite(state.onboarding_start_sec) else state.onboarding_start_sec,
            "completed_days": list(state.completed_days),
            "local_fit_scores": list(state.local_fit_scores),
            "local_cal_scores": list(state.local_cal_scores),
            "local_h0_threshold": None if not math.isfinite(state.local_h0_threshold) else state.local_h0_threshold,
            "local_ready": state.local_ready,
            "quarantined_count": state.quarantined_count,
            "admitted_count": state.admitted_count,
            "extra": json.loads(json.dumps(state.extra)),
        }

    def deserialize_state(self, payload: Mapping[str, Any]) -> ReferenceStateV4:
        sp = payload["spec"]
        spec = ReferenceSpecV4(
            policy_id=str(sp["policy_id"]),
            family=str(sp["family"]),
            alpha=float(sp["alpha"]),
            min_cal_rank_n=int(sp["min_cal_rank_n"]),
            rolling_window_w=int(sp["rolling_window_w"]),
            local_fit_complete_days=int(sp["local_fit_complete_days"]),
            r1_steady_channels=tuple(sp["r1_steady_channels"]),
            r1_support_quantile=float(sp["r1_support_quantile"]),
            r1_tie_tol=float(sp["r1_tie_tol"]),
            r2_block1_n=int(sp["r2_block1_n"]),
            r2_block2_n=int(sp["r2_block2_n"]),
            r2_allow_short_block_merge=bool(sp["r2_allow_short_block_merge"]),
            r2_shadow_only=bool(sp["r2_shadow_only"]),
            params=dict(sp.get("params", {})),
            description=str(sp.get("description", "")),
        )
        return ReferenceStateV4(
            state_key=str(payload["state_key"]),
            config_id=str(payload["config_id"]),
            spec=spec,
            prior=None,
            scenario=str(payload["scenario"]),
            active_mode=str(payload["active_mode"]),
            segment_tag=str(payload["segment_tag"]),
            ready=bool(payload["ready"]),
            ref_version=str(payload["ref_version"]),
            ref_accept_time=float("nan") if payload["ref_accept_time"] is None else float(payload["ref_accept_time"]),
            step_count=int(payload["step_count"]),
            onboarding_start_day=payload["onboarding_start_day"],
            onboarding_start_sec=float("nan") if payload["onboarding_start_sec"] is None else float(payload["onboarding_start_sec"]),
            completed_days=tuple(int(d) for d in payload["completed_days"]),
            local_fit_scores=tuple(float(x) for x in payload["local_fit_scores"]),
            local_cal_scores=tuple(float(x) for x in payload["local_cal_scores"]),
            local_h0_threshold=float("nan") if payload["local_h0_threshold"] is None else float(payload["local_h0_threshold"]),
            local_ready=bool(payload["local_ready"]),
            quarantined_count=int(payload["quarantined_count"]),
            admitted_count=int(payload["admitted_count"]),
            extra=dict(payload["extra"]),
        )

    def rollback_to_last_verified(
        self,
        state: ReferenceStateV4,
        *,
        reason: str = "rollback",
    ) -> ReferenceStateV4:
        if state.last_verified_snapshot is not None:
            restored = self.deserialize_state(state.last_verified_snapshot)
            restored.prior = state.prior
            restored.extra["rollback_reason"] = str(reason)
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
            step_count=state.step_count,
            extra={"rollback_reason": str(reason), "v3_state": state.extra.get("v3_state", {})},
        )


def _hash_cycle_decisions_v4(dec: CycleDecisionV4) -> str:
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


def run_reference_replay_v4(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_config: RouteConfigSpec,
    policy: ReferencePolicyV4,
    policy_spec: ReferenceSpecV4,
    *,
    prior: SourcePriorV4 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    fit_result: RouteFitResult | None = None,
    initial_state: ReferenceStateV4 | None = None,
    regime_guard: RegimeGuardV4 | None = None,
    guard_state: RegimeGuardStateV4 | None = None,
    feedback_events_by_cycle: Mapping[int, Sequence[FeedbackEventV4]] | None = None,
    seed: int = 42,
) -> ReferenceReplayResultV4:
    """Run strictly causal score-before-update v4 replay with optional two-channel RegimeGuardV4."""
    validate_v4_unified_input(eval_input)
    if fit_result is None:
        fit_result = scorer.fit(eval_input, scorer_config, seed=seed)

    raw_scores = scorer.score(eval_input, fit_result)
    if all(c in raw_scores.columns for c in PER_TIME_SCORE_COLUMNS_V4):
        eval_scores = raw_scores.copy()
        validate_v4_score_frame(eval_scores, eval_input, scorer_config)
    else:
        validate_per_time_scores_v3(raw_scores, eval_input, scorer_config)
        eval_scores = upgrade_v3_scores_to_v4(raw_scores, eval_input, scorer_config)

    state = (
        initial_state
        if initial_state is not None
        else policy.init_target_state(
            eval_input.state_key,
            scorer_config.config_id,
            policy_spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
        )
    )
    g_state = guard_state
    if regime_guard is not None and g_state is None:
        g_state = regime_guard.init_guard_state(eval_input.state_key)

    n = eval_input.n_cycles
    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)
    days = eval_input.cycles["day"].to_numpy(dtype=np.int64)
    raw_max, raw_scorable = compute_whole_cycle_max_scores_v3(eval_scores, eval_input)

    thr_arr = np.full(n, np.nan, dtype=np.float64)
    ready_arr = np.zeros(n, dtype=bool)
    mode_arr = np.full(n, "waiting", dtype=object)
    rv_arr = np.full(n, state.ref_version, dtype=object)
    acc_arr = np.full(n, np.nan, dtype=np.float64)
    seg_arr = np.full(n, "waiting", dtype=object)
    reg_arr = np.full(n, "normal", dtype=object)
    nr_reasons: list[str] = []
    timeline_rows: list[dict[str, Any]] = []

    pre_ex_all, pre_meta_all = _extract_pre_exhaust_batch_v4(eval_input)
    for i in range(n):
        cid = int(cids[i])
        day_i = int(days[i])
        start_i = float(starts[i])
        pre_ex = pre_ex_all[i]
        pre_meta = pre_meta_all[i]

        guard_dec: RegimeGuardDecisionV4 | None = None
        quarantine_updates = False
        suspected_switch = False
        reg_prompt_i = "normal"
        local_reject_i = False
        if regime_guard is not None and g_state is not None:
            guard_dec = regime_guard.assess_pre_exhaust_cycle(
                g_state,
                {"cycle_idx": cid, "start_sec": start_i, "day": day_i},
                pre_ex,
                {"pre_exhaust_steady_ok": pre_meta.pre_exhaust_steady_ok},
                asdict(pre_meta),
            )
            reg_prompt_i = guard_dec.regime_prompt
            quarantine_updates = bool(guard_dec.freeze_updates or not guard_dec.allow_snapshot_write)
            suspected_switch = reg_prompt_i in (
                "unknown_regime_shift",
                "acquisition_or_identity_suspect",
            )
            local_reject_i = bool(guard_dec.local_reject_applied)

        # 1. Freeze reference threshold strictly BEFORE scoring cycle i.
        dec_i = policy.get_decision(state, pre_exhaust=pre_ex)
        thr_i = float(dec_i.threshold)
        guard_threshold_applied = False
        if guard_dec is not None and dec_i.ready and not local_reject_i:
            guard_thr = float(getattr(guard_dec, "alarm_threshold", float("nan")))
            guard_acc = float(guard_dec.ref_accept_time)
            guard_thr_valid = (
                math.isfinite(guard_thr)
                and math.isfinite(guard_acc)
                and guard_acc <= start_i + 1e-9
            )
            if guard_thr_valid:
                thr_i = guard_thr
                guard_threshold_applied = True
        ready_i = bool(dec_i.ready and math.isfinite(thr_i) and not local_reject_i)
        thr_arr[i] = thr_i if ready_i else float("nan")
        ready_arr[i] = ready_i
        mode_arr[i] = dec_i.active_mode
        rv_arr[i] = (
            f"{dec_i.ref_version}|guard={guard_dec.ref_version}"
            if guard_threshold_applied and guard_dec is not None
            else dec_i.ref_version
        )
        acc_i = float(dec_i.ref_accept_time) if ready_i else float("nan")
        if guard_threshold_applied and guard_dec is not None:
            acc_i = max(acc_i, float(guard_dec.ref_accept_time)) if math.isfinite(acc_i) else float(guard_dec.ref_accept_time)
        acc_arr[i] = acc_i
        seg_arr[i] = guard_dec.segment_tag if guard_dec is not None and guard_dec.segment_tag == "switch" else dec_i.segment_tag
        reg_arr[i] = reg_prompt_i
        nr_reasons.append(
            guard_dec.reason if local_reject_i and guard_dec is not None else (dec_i.reason if not ready_i else "")
        )

        # 2. Score cycle i against frozen threshold (independent of regime_prompt!).
        score_i = float(raw_max[i])
        qual_ok_i = bool(raw_scorable[i] and math.isfinite(score_i))
        eff_sc_i = bool(ready_i and qual_ok_i)
        alarm_i = bool(eff_sc_i and score_i > thr_i)

        # 3. Update state strictly AFTER cycle i finishes (takes effect next cycle).
        state, upd_i = policy.update_after_cycle(
            state,
            cycle_idx=cid,
            day=day_i,
            start_sec=start_i,
            cycle_score=score_i,
            scorable=eff_sc_i,
            alarm=alarm_i,
            quality_valid=qual_ok_i,
            suspected_switch=suspected_switch,
            quarantine_updates=quarantine_updates,
        )
        if regime_guard is not None and g_state is not None and guard_dec is not None:
            fb_evs = feedback_events_by_cycle.get(cid, ()) if feedback_events_by_cycle else ()
            g_state, _ = regime_guard.step_post_cycle_feedback(
                g_state,
                cycle_idx=cid,
                start_sec=start_i,
                cycle_score=score_i,
                leak_alarm=alarm_i,
                scorable=eff_sc_i,
                guard_decision=guard_dec,
                delayed_feedback_events=fb_evs,
            )

        timeline_rows.append(
            {
                "anon_machine_key": eval_input.state_key,
                "config_id": scorer_config.config_id,
                "policy_id": policy_spec.policy_id,
                "scenario": str(scenario),
                "cycle_seq": i + 1,
                "cycle_idx": cid,
                "day": day_i,
                "ready": ready_i,
                "threshold": thr_arr[i],
                "segment_tag": seg_arr[i],
                "regime_prompt": reg_arr[i],
                "ref_version": dec_i.ref_version,
                "ref_accept_time": acc_arr[i],
                "selected_source_key": str(dec_i.selected_source_key),
                "r1_fallback_used": bool(dec_i.r1_fallback_used),
                "guard_alarm_threshold_applied": bool(guard_threshold_applied),
                "update_action": upd_i.action,
                "admitted": upd_i.admitted,
                "switched_between_cycles": upd_i.switched_between_cycles,
                "reason": upd_i.reason,
            }
        )

    from capsule_leak_pred.evaluation.transfer_v3 import aggregate_cycle_decisions_v3

    v3_dec = aggregate_cycle_decisions_v3(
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
    cfg_hash = compute_config_hash_v4({"scorer": scorer_config, "policy": policy_spec})
    margin_cyc = np.where(
        v3_dec.scorable & np.isfinite(v3_dec.max_score) & np.isfinite(thr_arr),
        v3_dec.max_score - thr_arr,
        np.nan,
    ).astype(np.float64)
    sc_status_cyc = np.where(
        v3_dec.scorable,
        np.where(v3_dec.fallback_used, "fallback_scorable", "scorable"),
        np.where(~ready_arr, "waiting", "insufficient_info"),
    ).astype(object)
    dec_v4 = CycleDecisionV4(
        state_key=v3_dec.state_key,
        route=v3_dec.route,
        config_id=v3_dec.config_id,
        config_hash=cfg_hash,
        policy_id=v3_dec.policy_id,
        scenario=v3_dec.scenario,
        cycle_idx=v3_dec.cycle_idx,
        start_sec=v3_dec.start_sec,
        day=v3_dec.day,
        scorable=v3_dec.scorable,
        scorable_status=sc_status_cyc,
        ready=v3_dec.ready,
        alarm=v3_dec.alarm,
        decision_status=v3_dec.decision_status,
        max_score=v3_dec.max_score,
        norm_score=np.full(n, np.nan, dtype=np.float64),
        thresholds=v3_dec.thresholds,
        margin=margin_cyc,
        first_alarm_rel_t0_s=v3_dec.first_alarm_rel_t0_s,
        first_alarm_obs_time_s=v3_dec.first_alarm_obs_time_s,
        first_alarm_arrival_time_s=v3_dec.first_alarm_arrival_time_s,
        first_alarm_evidence_time_s=v3_dec.first_alarm_evidence_time_s,
        first_alarm_stage=v3_dec.first_alarm_stage,
        first_alarm_branch=v3_dec.first_alarm_branch,
        trigger_source=v3_dec.trigger_source,
        fallback_used=v3_dec.fallback_used,
        unscorable_reason=v3_dec.unscorable_reason,
        ref_modes=v3_dec.ref_modes,
        ref_versions=v3_dec.ref_versions,
        ref_accept_times=acc_arr,
        segment_tags=seg_arr,
        regime_prompts=reg_arr,
    )
    validate_v4_cycle_decisions(dec_v4, eval_input)

    stamped = eval_scores.copy()
    if not stamped.empty and n > 0:
        cid_to_i = {int(c): i for i, c in enumerate(cids.tolist())}
        row_i = np.array([cid_to_i[int(c)] for c in stamped["cycle_idx"].to_numpy(dtype=np.int64)], dtype=np.int64)
        sc_rows = stamped["scorable"].to_numpy(dtype=bool)
        raw_rows = stamped["raw_score"].to_numpy(dtype=np.float64)
        row_thr = thr_arr[row_i]
        stamped["config_hash"] = np.full(len(stamped), cfg_hash, dtype=object)
        stamped["threshold"] = row_thr
        stamped["margin"] = np.where(sc_rows & np.isfinite(row_thr), raw_rows - row_thr, np.nan).astype(np.float64)
        stamped["ref_version"] = rv_arr[row_i]
        stamped["ref_accept_time"] = acc_arr[row_i]
        stamped["segment_tag"] = seg_arr[row_i]
        stamped["regime_prompt"] = reg_arr[row_i]

    validate_v4_score_frame(stamped, eval_input, scorer_config)
    return ReferenceReplayResultV4(
        decisions=dec_v4,
        eval_scores=stamped,
        threshold_timeline=pd.DataFrame(timeline_rows),
        final_state=state,
        prediction_sha256=_hash_cycle_decisions_v4(dec_v4),
    )


# ---------------------------------------------------------------------------
# Zero-Real-Data Synthetic Mini-Fixtures (for B, C, D & Contract Checks)
# ---------------------------------------------------------------------------


@dataclass
class TransferV4MiniFixture:
    """Synthetic v4 fixture extending TransferV3Fixture with pre-exhaust meta & v4 archetypes."""

    base: TransferV3Fixture
    state_key: str
    full_input: TransferInputV3
    fit_input: TransferInputV3
    cal_input: TransferInputV3
    eval_input: TransferInputV3
    archetype_cycle_idx: dict[str, list[int]]


@dataclass
class F1SyntheticWorldV4:
    """Three-machine synthetic v4 world with matched vs mismatched pre-exhaust sources."""

    transfer_cfg: dict[str, Any]
    core_cfg: dict[str, Any]
    fixtures: dict[str, TransferV4MiniFixture]
    source_keys: tuple[str, str]
    target_key: str
    source_fit_inputs: list[TransferInputV3]
    source_cal_inputs: list[TransferInputV3]
    target_h_history: TargetHistorySeedV3
    target_h_input: TransferInputV3
    target_z_input: TransferInputV3
    target_label_store: LabelStoreV3


@dataclass
class WeakLeakCounterexampleFixtureV4:
    """Synthetic P4A 0-20s TP-linked weak-leak and physical counterexample mini-fixture."""

    state_key: str
    fit_input: TransferInputV3
    cal_input: TransferInputV3
    eval_input: TransferInputV3
    label_store: LabelStoreV3
    separable_cluster_cids: list[int]
    inseparable_flat_cid: int
    thermal_lag_gt20_cid: int
    pressure_outage_cid: int
    lt3_fresh_tp_cid: int
    early_vacuum_cid: int


@dataclass
class RegimeStressFixtureV4:
    """Synthetic 6-scenario regime-switching and delayed-feedback mini-fixture."""

    state_key: str
    fit_input: TransferInputV3
    eval_input: TransferInputV3
    label_store: LabelStoreV3
    known_snapshot: dict[str, Any]
    feedback_events_by_cycle: dict[int, list[FeedbackEventV4]]
    scenario_cycle_map: dict[str, list[int]]


def make_transfer_v4_mini_fixture(
    *,
    state_key: str = "SYN_V4_A",
    n_fit: int = 24,
    n_cal: int = 202,
    n_eval: int = 64,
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
) -> TransferV4MiniFixture:
    """Build deterministic zero-real-data v4 mini-fixture covering v3 + v4 meta & archetypes."""
    use_core = dict(_default_fixture_config()) if core_cfg is None else dict(core_cfg)
    use_tr = _default_transfer_v4_config() if transfer_cfg is None else dict(transfer_cfg)
    v3_fx = make_transfer_v3_fixture(
        state_key=state_key,
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=valve_active,
        valve_constant=valve_constant,
        sparse_temp=sparse_temp,
        temp_offset_c=temp_offset_c,
        temp_scale=temp_scale,
        capsule_identity_verified=capsule_identity_verified,
        recipe_verified=recipe_verified,
        seed=seed,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    full_v4 = upgrade_transfer_input_v3_to_v4(v3_fx.full_input)
    fit_v4 = upgrade_transfer_input_v3_to_v4(v3_fx.fit_input)
    cal_v4 = upgrade_transfer_input_v3_to_v4(v3_fx.cal_input)
    eval_v4 = upgrade_transfer_input_v3_to_v4(v3_fx.eval_input)
    return TransferV4MiniFixture(
        base=v3_fx,
        state_key=str(state_key),
        full_input=full_v4,
        fit_input=fit_v4,
        cal_input=cal_v4,
        eval_input=eval_v4,
        archetype_cycle_idx=dict(v3_fx.archetype_cycle_idx),
    )


def make_f1_synthetic_world_v4(
    *,
    seed: int = 42,
    n_fit: int = 24,
    n_cal: int = 202,
    n_eval: int = 64,
    core_cfg: Mapping[str, Any] | None = None,
    transfer_cfg: Mapping[str, Any] | None = None,
) -> F1SyntheticWorldV4:
    """Create 3-machine synthetic world where SYN_TGT matches SYN_SRC1 over SYN_SRC2."""
    use_core = dict(_default_fixture_config()) if core_cfg is None else dict(core_cfg)
    use_tr = _default_transfer_v4_config() if transfer_cfg is None else dict(transfer_cfg)

    fx_s1 = make_transfer_v4_mini_fixture(
        state_key="SYN_SRC1",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=True,
        sparse_temp=False,
        temp_offset_c=0.0,
        temp_scale=1.0,
        seed=seed,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    fx_s2 = make_transfer_v4_mini_fixture(
        state_key="SYN_SRC2",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=False,
        valve_constant=True,
        sparse_temp=True,
        temp_offset_c=-4.0,
        temp_scale=2.2,
        seed=seed + 1,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    fx_tgt = make_transfer_v4_mini_fixture(
        state_key="SYN_TGT",
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=True,
        sparse_temp=False,
        temp_offset_c=0.2,
        temp_scale=1.05,
        seed=seed + 2,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    prior_fref = build_source_prior_fit_reference(
        [fx_s1.base.fit_ref, fx_s2.base.fit_ref],
        fx_tgt.state_key,
        temp_source_type=fx_tgt.base.blind_telemetry.temp_source_type,
        valve_source=fx_tgt.base.blind_telemetry.valve_source,
    )
    target_z_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            fx_tgt.base.blind_telemetry,
            prior_fref,
            use_core,
            state_key=fx_tgt.state_key,
            cycle_mask=fx_tgt.base.eval_mask,
            split_role="target_eval_z",
            fold_id=1,
            include_observations=True,
            late_arrival_offsets_by_cycle=fx_tgt.base.late_arrival_offsets_by_cycle,
            rel_start_arrival_delays_by_cycle=fx_tgt.base.rel_start_arrival_delays_by_cycle,
        )
    )
    t_hist = TargetHistorySeedV3(
        fit_scores=fx_tgt.base.a_rt_fit_scores.copy(),
        cal_scores=fx_tgt.base.a_rt_cal_scores.copy(),
        fit_days=fx_tgt.fit_input.cycles["day"].to_numpy(dtype=np.int64),
        cal_days=fx_tgt.cal_input.cycles["day"].to_numpy(dtype=np.int64),
        fit_resolution_floor=estimate_measurement_resolution(
            fx_tgt.base.a_rt_fit_scores,
            min_floor=float(use_tr["f0_contract"]["resolution_min_floor"]),
        ),
    )
    return F1SyntheticWorldV4(
        transfer_cfg=use_tr,
        core_cfg=use_core,
        fixtures={"SYN_SRC1": fx_s1, "SYN_SRC2": fx_s2, "SYN_TGT": fx_tgt},
        source_keys=("SYN_SRC1", "SYN_SRC2"),
        target_key="SYN_TGT",
        source_fit_inputs=[fx_s1.fit_input, fx_s2.fit_input],
        source_cal_inputs=[fx_s1.cal_input, fx_s2.cal_input],
        target_h_history=t_hist,
        target_h_input=fx_tgt.eval_input,
        target_z_input=target_z_in,
        target_label_store=fx_tgt.base.label_store,
    )


def make_weak_leak_counterexample_fixture_v4(
    *,
    state_key: str = "SYN_WEAK_V4",
    seed: int = 42,
) -> WeakLeakCounterexampleFixtureV4:
    """Create synthetic P4A 0-20s TP-link fixture with separable cluster & 5 physical counterexamples."""
    use_core = dict(_default_fixture_config())
    use_tr = _default_transfer_v4_config()
    v3_fx = make_transfer_v3_fixture(
        state_key=state_key,
        n_fit=24,
        n_cal=24,
        n_eval=64,
        valve_active=True,
        sparse_temp=False,
        seed=seed,
        core_cfg=use_core,
        transfer_cfg=use_tr,
    )
    rng = np.random.default_rng(seed + 404)
    tel_src = v3_fx.telemetry
    pressure = tel_src.pressure.copy()
    temp = tel_src.temp.copy()
    y = tel_src.y.copy()
    starts = tel_src.starts.copy()
    eval_base = int(np.flatnonzero(v3_fx.eval_mask)[0])

    # 1. Separable TP-linked weak-leak cluster (ev1..ev2): temp rises +1.8C across tau=6..14 with fresh P+T.
    sep_pos = [eval_base + 24, eval_base + 25]
    for c_i in sep_pos:
        mk = int(starts[c_i]) + 600
        y[c_i] = 1
        ref_t = float(np.nanmedian(temp[mk - 30 : mk]))
        temp[mk : mk + 21] = ref_t + np.linspace(0.2, 2.0, 21) + rng.normal(0.0, 0.03, 21)
        pressure[mk : mk + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.02, 15)

    # 2. Inseparable flat-temp counterexample: y=1 with dT ~ 0 and normal-matched pressure drop.
    pos_flat = eval_base + 30
    y[pos_flat] = 1
    mk_flat = int(starts[pos_flat]) + 600
    ref_flat = float(np.nanmedian(temp[mk_flat - 30 : mk_flat]))
    temp[mk_flat : mk_flat + 21] = ref_flat + rng.normal(0.0, 0.01, 21)
    pressure[mk_flat : mk_flat + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.02, 15)

    # 3. Thermal inertia lag > 20s: flat in 0..20s, rises only at tau=24s.
    pos_lag = eval_base + 31
    y[pos_lag] = 1
    mk_lag = int(starts[pos_lag]) + 600
    ref_lag = float(np.nanmedian(temp[mk_lag - 30 : mk_lag]))
    temp[mk_lag : mk_lag + 21] = ref_lag + rng.normal(0.0, 0.01, 21)
    temp[mk_lag + 24 : mk_lag + 30] = ref_lag + 4.0

    # 4. Pressure outage in P4A [2, 18]: breaks pressure-drop binning.
    pos_p_out = eval_base + 32
    mk_pout = int(starts[pos_p_out]) + 600
    pressure[mk_pout + 2 : mk_pout + 19] = np.nan

    # 5. < 3 consecutive fresh TP points in 0..20s (held/constant values across tau=1..20).
    pos_lt3 = eval_base + 33
    mk_lt3 = int(starts[pos_lt3]) + 600
    temp[mk_lt3 + 2 : mk_lt3 + 21] = float(temp[mk_lt3 + 1])

    # 6. Early vacuum / unload at tau=11 (< 20s).
    pos_vac = eval_base + 34
    mk_vac = int(starts[pos_vac]) + 600
    pressure[mk_vac + 11 : mk_vac + 16] = 0.85

    eps = float(use_core["stages"]["value_change_eps"])
    fresh_t = _detect_value_change_fresh(temp, eps)
    tel_new = MachineTelemetry(
        machine=state_key,
        starts=starts,
        cycle_idx=tel_src.cycle_idx.copy(),
        y=y,
        days=tel_src.days.copy(),
        dates=tel_src.dates.copy(),
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh_t,
        valve=tel_src.valve.copy() if tel_src.valve is not None else None,
        valve_source=tel_src.valve_source,
        temp_source_type="held_1hz_export",
        epoch_sec=tel_src.epoch_sec,
    )
    blind_tel, label_store = split_telemetry_and_labels_v3(tel_new, state_key, use_core)
    fit_ref = fit_transfer_reference_v3(blind_tel, v3_fx.fit_mask, use_core, state_key=state_key)
    full_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fit_ref, use_core, state_key=state_key, include_observations=True)
    )
    return WeakLeakCounterexampleFixtureV4(
        state_key=state_key,
        fit_input=full_in.subset(v3_fx.fit_mask, split_role="fit"),
        cal_input=full_in.subset(v3_fx.cal_mask, split_role="cal"),
        eval_input=full_in.subset(v3_fx.eval_mask, split_role="eval"),
        label_store=label_store,
        separable_cluster_cids=[int(tel_new.cycle_idx[p]) for p in sep_pos],
        inseparable_flat_cid=int(tel_new.cycle_idx[pos_flat]),
        thermal_lag_gt20_cid=int(tel_new.cycle_idx[pos_lag]),
        pressure_outage_cid=int(tel_new.cycle_idx[pos_p_out]),
        lt3_fresh_tp_cid=int(tel_new.cycle_idx[pos_lt3]),
        early_vacuum_cid=int(tel_new.cycle_idx[pos_vac]),
    )


def make_regime_stress_fixture_v4(
    *,
    state_key: str = "SYN_REGIME_V4",
    feedback_delay_days: float = 7.0,
    seed: int = 42,
) -> RegimeStressFixtureV4:
    """Create synthetic fixture covering 6 regime scenarios + delayed feedback + 1/5/6 burst anchors."""
    fx = make_transfer_v4_mini_fixture(state_key=state_key, n_fit=24, n_cal=24, n_eval=64, seed=seed)
    ev = fx.eval_input
    cyc = ev.cycles.copy()
    n = ev.n_cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cyc["start_sec"].to_numpy(dtype=np.int64)

    # Inject explicit regime metadata transitions across eval cycles.
    rec_ids = cyc["recipe_id"].to_numpy(dtype=object).copy()
    rec_ver = cyc["recipe_verified"].to_numpy(dtype=bool).copy()
    acq_ver = cyc["acquisition_version"].to_numpy(dtype=object).copy()
    col_anom = cyc["collection_anomaly_flag"].to_numpy(dtype=bool).copy()

    s1_cids = [int(cids[5])] if n > 5 else []
    s2_cids = [int(cids[12]), int(cids[13])] if n > 13 else []
    s3_cids = [int(cids[18]), int(cids[19]), int(cids[20])] if n > 20 else []
    s4_cids = [int(cids[0]), int(cids[1])] if n > 1 else []
    s5_cids = [int(cids[28]), int(cids[29])] if n > 29 else []
    s6_cids = [int(cids[35]), int(cids[36]), int(cids[37])] if n > 37 else []

    if n > 20:
        rec_ids[12:14] = "RCP_KNOWN_B"
        rec_ids[18:24] = "RCP_NEW_UNKNOWN"
        rec_ver[18:24] = False
    if n > 29:
        acq_ver[28:30] = "v4_acq_changed_unverified"
        col_anom[28:30] = True

    cyc["recipe_id"] = rec_ids
    cyc["recipe_verified"] = rec_ver
    cyc["acquisition_version"] = acq_ver
    cyc["collection_anomaly_flag"] = col_anom

    new_bundle = JointInputBundle(
        machine=ev.state_key,
        split_role=ev.split_role,
        fold_id=ev.fold_id,
        cycles=cyc,
        curves=ev.curves,
        fit_ref=ev.fit_ref,
        rel_t0_cutoff=ev.rel_t0_cutoff,
    )
    ev_v4 = TransferInputV3(
        state_key=ev.state_key,
        split_role=ev.split_role,
        fold_id=ev.fold_id,
        bundle=new_bundle,
        metadata=ev.metadata,
        observations=ev.observations,
        rel_t0_cutoff=ev.rel_t0_cutoff,
        cutoff_abs_time_s=ev.cutoff_abs_time_s,
    )

    delay_sec = float(feedback_delay_days) * 86400.0
    fb_map: dict[int, list[FeedbackEventV4]] = {}
    for i in range(n):
        cid_i = int(cids[i])
        st_i = int(starts[i])
        # Leave S5 & S6 pending/missing feedback to test unconfirmed-feedback update blocking.
        conf: bool | None = None if cid_i in set(s5_cids + s6_cids) else True
        fb_map[cid_i] = [
            FeedbackEventV4(
                state_key=state_key,
                cycle_idx=cid_i,
                start_sec=st_i,
                feedback_arrival_time=float(st_i) + delay_sec,
                confirmed_normal=conf,
            )
        ]

    known_snap = {
        "snapshot_id": "RCP_KNOWN_B_v1",
        "recipe_id": "RCP_KNOWN_B",
        "acquisition_version": "v4_acq_1",
        "threshold": 3.5,
        "ref_accept_time": 0.0,
    }
    return RegimeStressFixtureV4(
        state_key=state_key,
        fit_input=fx.fit_input,
        eval_input=ev_v4,
        label_store=fx.base.label_store,
        known_snapshot=known_snap,
        feedback_events_by_cycle=fb_map,
        scenario_cycle_map={
            "S1_stop_restart": s1_cids,
            "S2_known_regime_return": s2_cids,
            "S3_unknown_regime_switch": s3_cids,
            "S4_new_machine_cold_start": s4_cids,
            "S5_acquisition_change": s5_cids,
            "S6_switch_with_leak": s6_cids,
        },
    )


# ---------------------------------------------------------------------------
# Invariance Verifiers & Zero-Workspace-Write Contract Check
# ---------------------------------------------------------------------------


def verify_v4_prefix_invariance(
    model: CausalScorerV3,
    config: RouteConfigSpec,
    fit_res: RouteFitResult,
    eval_input: TransferInputV3,
    *,
    cutoffs: Sequence[int] = (0, 5, 10, 15, 20, 25, 30),
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify bit-for-bit prefix invariance and v4 contract validity across truncation cutoffs."""
    full_raw = model.score(eval_input, fit_res)
    full_sc = (
        full_raw
        if all(c in full_raw.columns for c in PER_TIME_SCORE_COLUMNS_V4)
        else upgrade_v3_scores_to_v4(full_raw, eval_input, config)
    )
    validate_v4_score_frame(full_sc, eval_input, config)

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
        for r in sc[["cycle_idx", "branch_id", "obs_time_s", "arrival_time_s", "evidence_time", "raw_score"]].itertuples(index=False):
            cid_i = int(r.cycle_idx)
            obs_f = float(r.obs_time_s)
            arr_f = float(r.arrival_time_s)
            ev_f = float(r.evidence_time)
            if max_tau is not None and cid_i in anch_map:
                lim = anch_map[cid_i] + float(max_tau) + 1e-9
                if obs_f > lim or arr_f > lim or ev_f > lim:
                    continue
            out[(cid_i, str(r.branch_id), round(obs_f, 6), round(arr_f, 6), round(ev_f, 6))] = float(r.raw_score)
        return out

    mismatches = 0
    for k in cutoffs:
        trunc_in = eval_input.truncate_p4a(int(k))
        t_raw = model.score(trunc_in, fit_res)
        trunc_sc = (
            t_raw
            if all(c in t_raw.columns for c in PER_TIME_SCORE_COLUMNS_V4)
            else upgrade_v3_scores_to_v4(t_raw, trunc_in, config)
        )
        validate_v4_score_frame(trunc_sc, trunc_in, config)
        exp_m = _key_map(full_sc, max_tau=int(k))
        got_m = _key_map(trunc_sc, max_tau=None)
        k_diff = len(set(exp_m.keys()) ^ set(got_m.keys()))
        v_diff = sum(
            1
            for key in set(exp_m.keys()) & set(got_m.keys())
            if not math.isclose(exp_m[key], got_m[key], rel_tol=0.0, abs_tol=atol)
        )
        mismatches += k_diff + v_diff
    return {"config_id": config.config_id, "mismatches": int(mismatches), "passed": bool(mismatches == 0)}


def verify_v4_stranger_id_invariance(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    policy_spec: ReferenceSpecV4,
    *,
    prior: SourcePriorV4 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    stranger_key: str = "STRANGER_V4_UNSEEN_999",
    seed: int = 42,
) -> dict[str, Any]:
    """Verify replacing anon_machine_key with an unseen ID leaves decisions identical."""
    res1 = run_reference_replay_v4(
        eval_input, scorer, scorer_cfg, policy, policy_spec,
        prior=prior, target_history=target_history, scenario=scenario, seed=seed,
    )
    anon = upgrade_transfer_input_v3_to_v4(anonymize_transfer_input(eval_input, stranger_key))
    res2 = run_reference_replay_v4(
        anon, scorer, scorer_cfg, policy, policy_spec,
        prior=prior, target_history=target_history, scenario=scenario, seed=seed,
    )
    d1, d2 = res1.decisions, res2.decisions
    mismatches = int(
        np.sum(d1.scorable != d2.scorable)
        + np.sum(d1.ready != d2.ready)
        + np.sum(d1.alarm != d2.alarm)
        + int(not np.allclose(d1.max_score, d2.max_score, equal_nan=True))
        + int(not np.allclose(d1.thresholds, d2.thresholds, equal_nan=True))
        + int(not np.array_equal(d1.segment_tags, d2.segment_tags))
    )
    return {"policy_id": policy_spec.policy_id, "mismatches": mismatches, "passed": bool(mismatches == 0)}


def verify_v4_restart_resume_invariance(
    eval_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    policy_spec: ReferenceSpecV4,
    *,
    prior: SourcePriorV4 | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    split_cycle_k: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify uninterrupted v4 replay matches JSON serialize/deserialize checkpoint resume."""
    n = eval_input.n_cycles
    k = max(1, min(n - 1, n // 2 if split_cycle_k is None else int(split_cycle_k)))
    fit_res = scorer.fit(eval_input, scorer_cfg, seed=seed)
    full_res = run_reference_replay_v4(
        eval_input, scorer, scorer_cfg, policy, policy_spec,
        prior=prior, target_history=target_history, scenario=scenario, fit_result=fit_res, seed=seed,
    )
    res1 = run_reference_replay_v4(
        eval_input.subset(np.arange(0, k, dtype=np.int64)), scorer, scorer_cfg, policy, policy_spec,
        prior=prior, target_history=target_history, scenario=scenario, fit_result=fit_res, seed=seed,
    )
    restored = policy.deserialize_state(json.loads(json.dumps(policy.serialize_state(res1.final_state))))
    restored.prior = prior
    res2 = run_reference_replay_v4(
        eval_input.subset(np.arange(k, n, dtype=np.int64)), scorer, scorer_cfg, policy, policy_spec,
        prior=prior, target_history=None, scenario=scenario, fit_result=fit_res, initial_state=restored, seed=seed,
    )
    df, d1, d2 = full_res.decisions, res1.decisions, res2.decisions
    mismatches = int(
        np.sum(df.scorable != np.concatenate([d1.scorable, d2.scorable]))
        + np.sum(df.alarm != np.concatenate([d1.alarm, d2.alarm]))
        + int(not np.allclose(df.thresholds, np.concatenate([d1.thresholds, d2.thresholds]), equal_nan=True))
    )
    return {"policy_id": policy_spec.policy_id, "mismatches": mismatches, "passed": bool(mismatches == 0)}


def verify_v4_future_and_label_invariance(
    fx: TransferV4MiniFixture,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    policy_spec: ReferenceSpecV4,
    *,
    prefix_cycles_k: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify deleting future cycles or permuting labels leaves v4 prefix decisions unchanged."""
    k = max(5, min(fx.eval_input.n_cycles - 1, int(prefix_cycles_k)))
    fit_res = scorer.fit(fx.fit_input, scorer_cfg, seed=seed)
    t_hist = TargetHistorySeedV3(
        fit_scores=fx.base.a_rt_fit_scores,
        cal_scores=fx.base.a_rt_cal_scores,
        fit_days=fx.fit_input.cycles["day"].to_numpy(dtype=np.int64),
        cal_days=fx.cal_input.cycles["day"].to_numpy(dtype=np.int64),
        fit_resolution_floor=estimate_measurement_resolution(fx.base.a_rt_fit_scores),
    )
    res_full = run_reference_replay_v4(
        fx.eval_input, scorer, scorer_cfg, policy, policy_spec,
        target_history=t_hist, scenario="H", fit_result=fit_res, seed=seed,
    )
    res_pref = run_reference_replay_v4(
        fx.eval_input.truncate_before_cycle(k), scorer, scorer_cfg, policy, policy_spec,
        target_history=t_hist, scenario="H", fit_result=fit_res, seed=seed,
    )
    rng = np.random.default_rng(seed + 505)
    tel_perm = MachineTelemetry(
        machine=fx.base.telemetry.machine,
        starts=fx.base.telemetry.starts,
        cycle_idx=fx.base.telemetry.cycle_idx,
        y=rng.permutation(fx.base.telemetry.y.copy()),
        days=fx.base.telemetry.days,
        dates=fx.base.telemetry.dates,
        pressure=fx.base.telemetry.pressure,
        temp=fx.base.telemetry.temp,
        temp_is_fresh=fx.base.telemetry.temp_is_fresh,
        valve=fx.base.telemetry.valve,
        valve_source=fx.base.telemetry.valve_source,
        temp_source_type=fx.base.telemetry.temp_source_type,
        epoch_sec=fx.base.telemetry.epoch_sec,
    )
    blind_perm, _ = split_telemetry_and_labels_v3(tel_perm, fx.state_key, fx.base.cfg)
    fref_perm = fit_transfer_reference_v3(blind_perm, fx.base.fit_mask, fx.base.cfg, state_key=fx.state_key)
    ev_perm = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_perm,
            fref_perm,
            fx.base.cfg,
            state_key=fx.state_key,
            cycle_mask=fx.base.eval_mask,
            split_role="eval",
            include_observations=True,
            late_arrival_offsets_by_cycle=fx.base.late_arrival_offsets_by_cycle,
            rel_start_arrival_delays_by_cycle=fx.base.rel_start_arrival_delays_by_cycle,
        )
    )
    res_perm = run_reference_replay_v4(
        ev_perm, scorer, scorer_cfg, policy, policy_spec,
        target_history=t_hist, scenario="H", fit_result=fit_res, seed=seed,
    )
    df, dp, dperm = res_full.decisions, res_pref.decisions, res_perm.decisions
    future_diff = int(
        np.sum(df.scorable[:k] != dp.scorable)
        + np.sum(df.alarm[:k] != dp.alarm)
        + int(not np.allclose(df.thresholds[:k], dp.thresholds, equal_nan=True))
    )
    label_diff = int(
        np.sum(df.scorable != dperm.scorable)
        + np.sum(df.alarm != dperm.alarm)
        + int(not np.allclose(df.thresholds, dperm.thresholds, equal_nan=True))
    )
    return {
        "prefix_cycles_k": k,
        "future_batch_diff_n": future_diff,
        "label_mutation_diff_n": label_diff,
        "passed": bool(future_diff == 0 and label_diff == 0),
    }


def check_bcd_modules_available_v4(transfer_cfg: Mapping[str, Any] | None = None) -> dict[str, bool]:
    """Lazily check whether Step 2 B, C, and D modules are importable."""
    cfg = _default_transfer_v4_config() if transfer_cfg is None else transfer_cfg
    mods = cfg.get("modules_v4", {})
    status: dict[str, bool] = {}
    for key, mod_name in mods.items():
        try:
            importlib.import_module(str(mod_name))
            status[str(key)] = True
        except ImportError:
            status[str(key)] = False
    return status


def load_v4_bcd_modules(transfer_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Lazily load B, C, and D modules via importlib for Step 3 integration only."""
    cfg = _default_transfer_v4_config() if transfer_cfg is None else transfer_cfg
    mod_map = cfg.get("modules_v4", {})
    loaded: dict[str, Any] = {}
    for key in (
        "reference_v4",
        "weak_leak_features_v4",
        "weak_leak_v4",
        "regime_guard_v4",
        "regime_stress_v4",
    ):
        mod_path = str(mod_map.get(key, "")).strip()
        if not mod_path:
            raise ValueError(f"Missing modules_v4 entry for {key!r}")
        loaded[key] = importlib.import_module(mod_path)
    return loaded


def run_contract_check_v4(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run zero-real-data v4 contract checks strictly in-memory when output_dir is None."""
    seed = int(transfer_cfg.get("seed", 42))
    cutoffs = [int(c) for c in transfer_cfg["f0_contract"]["prefix_cutoffs_s"]]
    audit_rows: list[dict[str, Any]] = []

    def _record_blocked(label: str, fn: Any) -> None:
        blocked = False
        msg = ""
        try:
            fn()
        except (ValueError, PermissionError) as exc:
            blocked = True
            msg = str(exc)
        audit_rows.append(
            {
                "check": label,
                "scope": "f0_isolation",
                "mismatches": 0 if blocked else 1,
                "passed": blocked,
                "detail": msg[:100] if blocked else "UNEXPECTEDLY_ALLOWED",
            }
        )

    _record_blocked("disable_CU412", lambda: assert_v4_dev_scope_allowed(["CU412"], transfer_cfg))
    _record_blocked("disable_CUG02", lambda: assert_v4_dev_scope_allowed(["CUG02"], transfer_cfg))
    _record_blocked("block_CU410_dev", lambda: assert_v4_dev_scope_allowed(["CU410"], transfer_cfg))
    with tempfile.TemporaryDirectory() as tmp:
        _record_blocked(
            "block_CU410_holdout_no_manifest",
            lambda: assert_v4_holdout_gate_satisfied(Path(tmp) / "missing_freeze.json", root),
        )

    world = make_f1_synthetic_world_v4(seed=seed, core_cfg=core_cfg, transfer_cfg=transfer_cfg)
    fx_tgt = world.fixtures[world.target_key]
    validate_v4_unified_input(fx_tgt.eval_input)
    u_view = build_v4_unified_input_view(fx_tgt.eval_input)
    u_ok = set(V4_UNIFIED_INPUT_FIELDS).issubset(u_view.keys())
    audit_rows.append(
        {
            "check": "unified_input_10_fields",
            "scope": "v4_contract",
            "mismatches": 0 if u_ok else 1,
            "passed": u_ok,
            "detail": f"n_cycles={fx_tgt.eval_input.n_cycles}",
        }
    )

    rt_model = RealTimeRouteAModelV3(include_fresh_control=True, include_r30_control=False)
    rt_cfg = rt_model.list_configs()[0]
    for c_spec in rt_model.list_configs():
        fit_r = rt_model.fit(fx_tgt.fit_input, c_spec, seed=seed)
        p_res = verify_v4_prefix_invariance(rt_model, c_spec, fit_r, fx_tgt.eval_input, cutoffs=cutoffs)
        audit_rows.append(
            {
                "check": f"prefix_invariance_{c_spec.config_id}",
                "scope": "f0_causality",
                "mismatches": p_res["mismatches"],
                "passed": p_res["passed"],
                "detail": f"config={c_spec.config_id}",
            }
        )

    ref_policy = BaselineG1PolicyAdapterV4()
    ref_spec = ref_policy.list_specs()[0]

    fb_res = verify_v4_future_and_label_invariance(fx_tgt, rt_model, rt_cfg, ref_policy, ref_spec, seed=seed)
    audit_rows.append(
        {
            "check": "future_batch_and_label_invariance",
            "scope": "f0_isolation",
            "mismatches": fb_res["future_batch_diff_n"] + fb_res["label_mutation_diff_n"],
            "passed": fb_res["passed"],
            "detail": f"k={fb_res['prefix_cycles_k']}",
        }
    )

    st_res = verify_v4_stranger_id_invariance(
        world.target_h_input, rt_model, rt_cfg, ref_policy, ref_spec,
        target_history=world.target_h_history, scenario="H", seed=seed,
    )
    audit_rows.append(
        {
            "check": "stranger_id_invariance",
            "scope": "f0_unmanned",
            "mismatches": st_res["mismatches"],
            "passed": st_res["passed"],
            "detail": "anon_key_invariant",
        }
    )

    rr_res = verify_v4_restart_resume_invariance(
        world.target_h_input, rt_model, rt_cfg, ref_policy, ref_spec,
        target_history=world.target_h_history, scenario="H", seed=seed,
    )
    audit_rows.append(
        {
            "check": "restart_resume_invariance",
            "scope": "f0_unmanned",
            "mismatches": rr_res["mismatches"],
            "passed": rr_res["passed"],
            "detail": "json_roundtrip",
        }
    )

    # Verify weak-leak counterexample & regime stress synthetic mini-fixtures instantiate cleanly.
    cx_fx = make_weak_leak_counterexample_fixture_v4(seed=seed)
    validate_v4_unified_input(cx_fx.eval_input)
    rx_fx = make_regime_stress_fixture_v4(seed=seed)
    validate_v4_unified_input(rx_fx.eval_input)
    audit_rows.append(
        {
            "check": "synthetic_mini_fixtures_bcd",
            "scope": "v4_fixtures",
            "mismatches": 0,
            "passed": True,
            "detail": f"cx_eval={cx_fx.eval_input.n_cycles},rx_eval={rx_fx.eval_input.n_cycles}",
        }
    )

    audit_df = pd.DataFrame(audit_rows)
    all_passed = bool(audit_df["passed"].all()) if not audit_df.empty else False
    bcd_status = check_bcd_modules_available_v4(transfer_cfg)

    manifest = {
        "mode": "check_contract",
        "interface_version_v4": INTERFACE_VERSION_V4,
        "interface_version_v3": INTERFACE_VERSION_V3,
        "interface_version_v2": INTERFACE_VERSION_V2,
        "synthetic_only": True,
        "contains_real_data": False,
        "workspace_written": bool(output_dir is not None),
        "authorized_dev_machines": list(transfer_cfg["scope"]["dev_machines"]),
        "disabled_machines": list(transfer_cfg["scope"]["disabled_machines"]),
        "holdout_machine": str(transfer_cfg["scope"]["holdout_machine"]),
        "frozen_cycle_key_v4": list(FROZEN_CYCLE_KEY_V4),
        "unified_input_fields": list(V4_UNIFIED_INPUT_FIELDS),
        "unified_output_columns": list(V4_UNIFIED_OUTPUT_COLUMNS),
        "bcd_modules_available": bcd_status,
        "all_contract_checks_passed": all_passed,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(out_p / "contract_check_audit_v4.csv", index=False, encoding="utf-8")
        (out_p / "contract_manifest_v4.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "mode": "check_contract",
        "audit": audit_df,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Step 3 Integration: Shared Memoization, Blind Fold Replay, Post-Hoc & Freeze
# ---------------------------------------------------------------------------


class _MemoizedScorerV4A:
    """Thread-safe label-free scorer cache reusing fit/score results and exact subsets."""

    def __init__(self, wrapped: Any, *, strip_obs: bool = False) -> None:
        self._wrapped = wrapped
        self._strip_obs = bool(strip_obs)
        self.route: str = str(wrapped.route)
        self._fit_cache: dict[tuple[Any, ...], tuple[Any, RouteFitResult]] = {}
        self._score_cache: dict[tuple[Any, ...], tuple[Any, Any, pd.DataFrame]] = {}
        self._subset_bases: dict[tuple[str, str, int], tuple[TransferInputV3, RouteFitResult, pd.DataFrame, dict[int, int]]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._wrapped.list_configs()

    @staticmethod
    def _cycles_digest(inp: TransferInputV3) -> str:
        cids = inp.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        starts = inp.cycles["start_sec"].to_numpy(dtype=np.int64)
        h = hashlib.blake2b(digest_size=16)
        h.update(np.ascontiguousarray(cids).tobytes())
        h.update(np.ascontiguousarray(starts).tobytes())
        return h.hexdigest()

    def _fit_key(self, train_input: TransferInputV3, config: RouteConfigSpec, seed: int) -> tuple[Any, ...]:
        return (
            id(train_input.curves),
            self._cycles_digest(train_input),
            train_input.state_key,
            str(config.config_id),
            int(seed),
            int(train_input.n_cycles),
        )

    def _score_key(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> tuple[Any, ...]:
        return (
            id(eval_input.curves),
            self._cycles_digest(eval_input),
            eval_input.state_key,
            str(fit_result.config.config_id),
            id(fit_result),
            eval_input.rel_t0_cutoff,
            eval_input.cutoff_abs_time_s,
            int(eval_input.n_cycles),
        )

    def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
        fk = self._fit_key(train_input, config, int(seed))
        hit = self._fit_cache.get(fk)
        if hit is not None and hit[0] is train_input.curves:
            return hit[1]
        in_arg = _rt_lightweight_input(train_input) if self._strip_obs else train_input
        res = self._wrapped.fit(in_arg, config, seed=int(seed))
        self._fit_cache[fk] = (train_input.curves, res)
        return res

    def register_fit(self, train_input: TransferInputV3, config: RouteConfigSpec, fit_result: RouteFitResult, *, seed: int = 42) -> None:
        self._fit_cache[self._fit_key(train_input, config, int(seed))] = (train_input.curves, fit_result)

    def register_exact(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
        scores_df: pd.DataFrame,
        *,
        allow_subset: bool = False,
    ) -> None:
        self._score_cache[self._score_key(eval_input, fit_result)] = (eval_input.curves, fit_result, scores_df)
        if (
            allow_subset
            and eval_input.rel_t0_cutoff is None
            and eval_input.cutoff_abs_time_s is None
            and eval_input.n_cycles > 0
            and not scores_df.empty
        ):
            cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            cid_to_pos = {int(c): idx for idx, c in enumerate(cids.tolist())}
            self._subset_bases[(eval_input.state_key, str(fit_result.config.config_id), id(fit_result))] = (
                eval_input,
                fit_result,
                scores_df,
                cid_to_pos,
            )

    def score(self, eval_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
        sk = self._score_key(eval_input, fit_result)
        hit = self._score_cache.get(sk)
        if hit is not None and hit[0] is eval_input.curves and hit[1] is fit_result:
            return hit[2]

        role_low = str(eval_input.split_role).lower()
        if (
            eval_input.rel_t0_cutoff is None
            and eval_input.cutoff_abs_time_s is None
            and "stress" not in role_low
            and "burst" not in role_low
            and "inj" not in role_low
            and eval_input.n_cycles > 0
        ):
            sub_entry = self._subset_bases.get(
                (eval_input.state_key, str(fit_result.config.config_id), id(fit_result))
            )
            if sub_entry is not None:
                base_in, base_fit, base_df, cid_to_pos = sub_entry
                if base_fit is fit_result and eval_input.fit_ref is base_in.fit_ref:
                    sub_cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
                    if sub_cids.size > 0 and int(np.min(sub_cids)) >= 0 and all(int(c) in cid_to_pos for c in sub_cids.tolist()):
                        pos = np.asarray([cid_to_pos[int(c)] for c in sub_cids.tolist()], dtype=np.int64)
                        if (
                            np.array_equal(eval_input.curves.pressure, base_in.curves.pressure[pos], equal_nan=True)
                            and np.array_equal(eval_input.curves.temp_rise, base_in.curves.temp_rise[pos], equal_nan=True)
                        ):
                            sc_cids = base_df["cycle_idx"].to_numpy(dtype=np.int64)
                            sliced = base_df.loc[np.isin(sc_cids, sub_cids)].reset_index(drop=True)
                            if len(self._score_cache) > 96:
                                self._score_cache.clear()
                            self._score_cache[sk] = (eval_input.curves, fit_result, sliced)
                            return sliced

        in_arg = _rt_lightweight_input(eval_input) if self._strip_obs else eval_input
        res = self._wrapped.score(in_arg, fit_result)
        if len(self._score_cache) > 96:
            self._score_cache.clear()
        self._score_cache[sk] = (eval_input.curves, fit_result, res)
        return res


def _cfg_with_f3_compat(transfer_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Provide f3_evaluation alias backed by f4_evaluation for v3 post-hoc helpers."""
    compat = dict(transfer_cfg)
    f4 = dict(transfer_cfg.get("f4_evaluation", {}))
    compat["f3_evaluation"] = f4
    return compat


def _build_target_history_seed_v4(
    fit_input: TransferInputV3,
    cal_input: TransferInputV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    fit_result: RouteFitResult | None = None,
    min_resolution_floor: float = 0.05,
    seed: int = 42,
) -> tuple[TargetHistorySeedV3, RouteFitResult]:
    """Build v4 Scenario-H TargetHistorySeedV3 from target fit+cal cycles."""
    eff_fit = scorer.fit(fit_input, scorer_cfg, seed=seed) if fit_result is None else fit_result
    fit_sc_df = scorer.score(fit_input, eff_fit)
    cal_sc_df = scorer.score(cal_input, eff_fit)
    fit_max, fit_ok = compute_whole_cycle_max_scores_v3(fit_sc_df, fit_input)
    cal_max, cal_ok = compute_whole_cycle_max_scores_v3(cal_sc_df, cal_input)

    fit_days = fit_input.cycles["day"].to_numpy(dtype=np.int64)
    cal_days = cal_input.cycles["day"].to_numpy(dtype=np.int64)
    fit_vals = fit_max[fit_ok]
    cal_vals = cal_max[cal_ok]
    res_floor = estimate_measurement_resolution(fit_vals, min_floor=float(min_resolution_floor))

    seed_obj = TargetHistorySeedV3(
        fit_scores=fit_vals.astype(np.float64),
        cal_scores=cal_vals.astype(np.float64),
        fit_days=fit_days[fit_ok].astype(np.int64),
        cal_days=cal_days[cal_ok].astype(np.int64),
        fit_resolution_floor=float(res_floor),
    )
    return seed_obj, eff_fit


def _slice_cycle_decision_v4(
    dec: CycleDecisionV4,
    idx: np.ndarray,
    *,
    scenario: str | None = None,
) -> CycleDecisionV4:
    """Slice all cycle-aligned fields of CycleDecisionV4 by integer position vector."""
    pos = np.asarray(idx, dtype=np.int64)
    return CycleDecisionV4(
        state_key=dec.state_key,
        route=dec.route,
        config_id=dec.config_id,
        config_hash=dec.config_hash,
        policy_id=dec.policy_id,
        scenario=dec.scenario if scenario is None else str(scenario),
        cycle_idx=dec.cycle_idx[pos],
        start_sec=dec.start_sec[pos],
        day=dec.day[pos],
        scorable=dec.scorable[pos],
        scorable_status=dec.scorable_status[pos],
        ready=dec.ready[pos],
        alarm=dec.alarm[pos],
        decision_status=dec.decision_status[pos],
        max_score=dec.max_score[pos],
        norm_score=dec.norm_score[pos],
        thresholds=dec.thresholds[pos],
        margin=dec.margin[pos],
        first_alarm_rel_t0_s=dec.first_alarm_rel_t0_s[pos],
        first_alarm_obs_time_s=dec.first_alarm_obs_time_s[pos],
        first_alarm_arrival_time_s=dec.first_alarm_arrival_time_s[pos],
        first_alarm_evidence_time_s=dec.first_alarm_evidence_time_s[pos],
        first_alarm_stage=dec.first_alarm_stage[pos],
        first_alarm_branch=dec.first_alarm_branch[pos],
        trigger_source=dec.trigger_source[pos],
        fallback_used=dec.fallback_used[pos],
        unscorable_reason=dec.unscorable_reason[pos],
        ref_modes=dec.ref_modes[pos],
        ref_versions=dec.ref_versions[pos],
        ref_accept_times=dec.ref_accept_times[pos],
        segment_tags=dec.segment_tags[pos],
        regime_prompts=dec.regime_prompts[pos],
    )


def _decision_v4_sha256(dec: CycleDecisionV4) -> str:
    """Compute SHA-256 over immutable label-blind v4 CycleDecisionV4 outputs."""
    h = hashlib.sha256()
    for arr in (
        dec.cycle_idx,
        dec.start_sec,
        dec.scorable,
        dec.ready,
        dec.alarm,
        dec.max_score,
        dec.thresholds,
        dec.margin,
    ):
        raw = np.ascontiguousarray(arr)
        h.update(hashlib.sha256(raw.tobytes()).digest())
    for str_arr in (dec.scorable_status, dec.ref_versions, dec.segment_tags, dec.regime_prompts):
        joined = "\x1f".join("" if v is None else str(v) for v in str_arr.tolist())
        h.update(joined.encode("utf-8"))
    return h.hexdigest()


def _check_decision_timing_invariants_v4(
    dec: CycleDecisionV4,
    start_sec_ref: np.ndarray,
) -> list[str]:
    """Verify causal timing invariants (start_sec monotonicity, alarm clocks, ref_accept_time <= start_sec)."""
    errs: list[str] = []
    if dec.cycle_idx.size != start_sec_ref.size:
        errs.append(f"len_mismatch:{dec.cycle_idx.size}!={start_sec_ref.size}")
        return errs
    if start_sec_ref.size > 1 and bool(np.any(np.diff(start_sec_ref) < 0)):
        errs.append("non_monotonic_start_sec")
    alm = np.asarray(dec.alarm, dtype=bool)
    if np.any(alm):
        obs_t = np.asarray(dec.first_alarm_obs_time_s[alm], dtype=np.float64)
        arr_t = np.asarray(dec.first_alarm_arrival_time_s[alm], dtype=np.float64)
        ev_t = np.asarray(dec.first_alarm_evidence_time_s[alm], dtype=np.float64)
        if not (bool(np.all(np.isfinite(obs_t))) and bool(np.all(np.isfinite(arr_t))) and bool(np.all(np.isfinite(ev_t)))):
            errs.append("non_finite_alarm_clock")
        elif bool(np.any(arr_t + 1e-9 < obs_t)) or bool(np.any(ev_t + 1e-9 < arr_t)):
            errs.append("alarm_clock_ordering_violated")
    acc = np.asarray(dec.ref_accept_times, dtype=np.float64)
    fin_acc = np.isfinite(acc)
    if np.any(fin_acc):
        if bool(np.any(acc[fin_acc] > start_sec_ref[fin_acc].astype(np.float64) + 1e-6)):
            errs.append("future_ref_accept_time_leak")
    return errs


def _freeze_decisions_to_v4_frame(
    records: Sequence[tuple[int, str, str, str, str, str, CycleDecisionV4]],
) -> pd.DataFrame:
    """Serialize frozen anonymous label-blind CycleDecisionV4 records into parquet frame."""
    frames: list[pd.DataFrame] = []
    for fold_id, anon_key, scen, pid, cid, bmode, dec in records:
        n = int(len(dec.cycle_idx))
        if n == 0:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "fold_id": np.full(n, int(fold_id), dtype=np.int64),
                    "anon_machine_key": np.full(n, str(anon_key), dtype=object),
                    "scenario": np.full(n, str(scen), dtype=object),
                    "policy_id": np.full(n, str(pid), dtype=object),
                    "config_id": np.full(n, str(cid), dtype=object),
                    "branch_mode": np.full(n, str(bmode), dtype=object),
                    "cycle_idx": dec.cycle_idx.astype(np.int64),
                    "start_sec": dec.start_sec.astype(np.int64),
                    "day": dec.day.astype(np.int64),
                    "scorable": dec.scorable.astype(bool),
                    "scorable_status": dec.scorable_status.astype(object),
                    "ready": dec.ready.astype(bool),
                    "alarm": dec.alarm.astype(bool),
                    "decision_status": dec.decision_status.astype(object),
                    "max_score": dec.max_score.astype(np.float64),
                    "norm_score": dec.norm_score.astype(np.float64),
                    "threshold": dec.thresholds.astype(np.float64),
                    "margin": dec.margin.astype(np.float64),
                    "first_alarm_rel_t0_s": dec.first_alarm_rel_t0_s.astype(np.float64),
                    "first_alarm_obs_time_s": dec.first_alarm_obs_time_s.astype(np.float64),
                    "first_alarm_arrival_time_s": dec.first_alarm_arrival_time_s.astype(np.float64),
                    "first_alarm_evidence_time_s": dec.first_alarm_evidence_time_s.astype(np.float64),
                    "first_alarm_stage": dec.first_alarm_stage.astype(object),
                    "first_alarm_branch": dec.first_alarm_branch.astype(object),
                    "trigger_source": dec.trigger_source.astype(object),
                    "fallback_used": dec.fallback_used.astype(bool),
                    "unscorable_reason": dec.unscorable_reason.astype(object),
                    "ref_mode": dec.ref_modes.astype(object),
                    "ref_version": dec.ref_versions.astype(object),
                    "ref_accept_time": dec.ref_accept_times.astype(np.float64),
                    "segment_tag": dec.segment_tags.astype(object),
                    "regime_prompt": dec.regime_prompts.astype(object),
                }
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _run_z_g3_fpca_with_a_fallback_v4(
    eval_input: TransferInputV3,
    a_scorer: CausalScorerV3,
    a_cfg: RouteConfigSpec,
    fpca_scorer: FPCAR20FallbackScorerV3,
    fpca_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    g3_spec: ReferenceSpecV4,
    g1_t2_spec: ReferenceSpecV4,
    *,
    prior_a: SourcePriorV4 | None,
    a_fit_result: RouteFitResult,
    scenario: str = "Z",
    seed: int = 42,
) -> tuple[ReferenceReplayResultV4, dict[str, Any]]:
    """Causal v4 Z_G3_FPCA_orig runner: A under G3 until local 3-day fit + 199 cal FPCA+A completes."""
    phase_a = run_reference_replay_v4(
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

    post_fit_end = eval_input.subset(np.arange(fit_end_idx + 1, n, dtype=np.int64), split_role="z_local_fpca_post_fit")
    local_fpca_eval_scores = fpca_scorer.score(eval_input, fpca_fit)
    if hasattr(fpca_scorer, "register_exact"):
        fpca_scorer.register_exact(eval_input, fpca_fit, local_fpca_eval_scores, allow_subset=True)
    post_cids = set(post_fit_end.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist())
    post_scores = local_fpca_eval_scores[
        local_fpca_eval_scores["cycle_idx"].isin(post_cids)
    ].reset_index(drop=True)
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
    t_hist, _ = _build_target_history_seed_v4(
        local_fit_in, local_cal_in, fpca_scorer, fpca_cfg, fit_result=fpca_fit, min_resolution_floor=min_res, seed=seed
    )
    local_fit_scores = local_fpca_eval_scores[
        local_fpca_eval_scores["cycle_idx"].isin(set(local_fit_in.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist()))
    ].reset_index(drop=True)
    local_cal_scores = local_fpca_eval_scores[
        local_fpca_eval_scores["cycle_idx"].isin(set(local_cal_in.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist()))
    ].reset_index(drop=True)
    rem_in = eval_input.subset(np.arange(switch_idx + 1, n, dtype=np.int64), split_role=f"{eval_input.split_role}_fpca_active")
    phase_b = run_reference_replay_v4(
        rem_in,
        fpca_scorer,
        fpca_cfg,
        policy,
        g1_t2_spec,
        target_history=t_hist,
        scenario="H",
        fit_result=fpca_fit,
        seed=seed,
    )
    k_a = switch_idx + 1
    db = phase_b.decisions
    dec = CycleDecisionV4(
        state_key=da.state_key,
        route=f"{da.route}+D",
        config_id=fpca_cfg.config_id,
        config_hash=compute_config_hash_v4({"scorer": fpca_cfg, "policy_a": g3_spec, "policy_b": g1_t2_spec}),
        policy_id="Z_G3_FPCA_orig",
        scenario=scenario,
        cycle_idx=np.concatenate([da.cycle_idx[:k_a], db.cycle_idx]),
        start_sec=np.concatenate([da.start_sec[:k_a], db.start_sec]),
        day=np.concatenate([da.day[:k_a], db.day]),
        scorable=np.concatenate([da.scorable[:k_a], db.scorable]),
        scorable_status=np.concatenate([da.scorable_status[:k_a], db.scorable_status]).astype(object),
        ready=np.concatenate([da.ready[:k_a], db.ready]),
        alarm=np.concatenate([da.alarm[:k_a], db.alarm]),
        decision_status=np.concatenate([da.decision_status[:k_a], db.decision_status]).astype(object),
        max_score=np.concatenate([da.max_score[:k_a], db.max_score]),
        norm_score=np.concatenate([da.norm_score[:k_a], db.norm_score]),
        thresholds=np.concatenate([da.thresholds[:k_a], db.thresholds]),
        margin=np.concatenate([da.margin[:k_a], db.margin]),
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
        ref_accept_times=np.concatenate([da.ref_accept_times[:k_a], db.ref_accept_times]),
        segment_tags=np.concatenate([da.segment_tags[:k_a], db.segment_tags]).astype(object),
        regime_prompts=np.concatenate([da.regime_prompts[:k_a], db.regime_prompts]).astype(object),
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
    meta_out.update(
        {
            "fpca_activated": True,
            "switch_after_cycle_idx": int(da.cycle_idx[switch_idx]),
            "switch_cycle_seq": int(k_a),
            "reason": "ok",
        }
    )
    stitched = ReferenceReplayResultV4(
        decisions=dec,
        eval_scores=comb_sc,
        threshold_timeline=comb_tl,
        final_state=phase_b.final_state,
        prediction_sha256=_decision_v4_sha256(dec),
    )
    meta_out["local_fpca_start_cycle_idx"] = int(da.cycle_idx[k_a]) if k_a < n else -1
    meta_out["_runtime_context"] = {
        "fpca_fit_result": fpca_fit,
        "target_history": t_hist,
        "local_fit_input": local_fit_in,
        "local_cal_input": local_cal_in,
        "local_fit_scores": local_fit_scores,
        "local_cal_scores": local_cal_scores,
        "local_eval_scores": local_fpca_eval_scores,
        "switch_prefix_n": int(k_a),
        "switch_cycle_idx": int(da.cycle_idx[k_a]) if k_a < n else -1,
    }
    return stitched, meta_out


def _stitch_z_fpca_parent_arm_v4(
    eval_input: TransferInputV3,
    a_parent: ReferenceReplayResultV4,
    fpca_suffix: ReferenceReplayResultV4,
    *,
    prefix_n: int,
    fpca_cfg: RouteConfigSpec,
    arm_spec: ReferenceSpecV4,
) -> ReferenceReplayResultV4:
    """Keep the selected A-startup prefix and attach one same-scale local-FPCA suffix."""
    n = eval_input.n_cycles
    k = int(prefix_n)
    if not 0 < k < n:
        raise ValueError(f"Invalid local-FPCA prefix length {k} for {n} cycles")
    prefix = _slice_cycle_decision_v4(a_parent.decisions, np.arange(k, dtype=np.int64), scenario="Z")
    suffix = fpca_suffix.decisions
    arrays = {
        name: np.concatenate([getattr(prefix, name), getattr(suffix, name)])
        for name in (
            "cycle_idx", "start_sec", "day", "scorable", "scorable_status", "ready", "alarm",
            "decision_status", "max_score", "norm_score", "thresholds", "margin",
            "first_alarm_rel_t0_s", "first_alarm_obs_time_s", "first_alarm_arrival_time_s",
            "first_alarm_evidence_time_s", "first_alarm_stage", "first_alarm_branch", "trigger_source",
            "fallback_used", "unscorable_reason", "ref_modes", "ref_versions", "ref_accept_times",
            "segment_tags", "regime_prompts",
        )
    }
    cfg_hash = compute_config_hash_v4({"scorer": fpca_cfg, "policy": arm_spec, "startup": "A_then_local_FPCA"})
    dec = CycleDecisionV4(
        state_key=prefix.state_key,
        route=f"{prefix.route}+D",
        config_id=fpca_cfg.config_id,
        config_hash=cfg_hash,
        policy_id=arm_spec.policy_id,
        scenario="Z",
        **arrays,
    )
    validate_v4_cycle_decisions(dec, eval_input)

    prefix_cids = set(prefix.cycle_idx.tolist())
    prefix_scores = a_parent.eval_scores[a_parent.eval_scores["cycle_idx"].isin(prefix_cids)].copy()
    eval_scores = pd.concat([prefix_scores, fpca_suffix.eval_scores], ignore_index=True)
    tl_prefix = a_parent.threshold_timeline.iloc[:k].copy()
    tl_suffix = fpca_suffix.threshold_timeline.copy()
    if not tl_suffix.empty:
        tl_suffix["cycle_seq"] = np.arange(k + 1, k + 1 + len(tl_suffix), dtype=np.int64)
    timeline = pd.concat([tl_prefix, tl_suffix], ignore_index=True)
    if not timeline.empty:
        timeline["policy_id"] = arm_spec.policy_id
        timeline["scenario"] = "Z"
    return ReferenceReplayResultV4(
        decisions=dec,
        eval_scores=eval_scores,
        threshold_timeline=timeline,
        final_state=fpca_suffix.final_state,
        prediction_sha256=_decision_v4_sha256(dec),
    )


def _run_z_six_arms_a_then_local_fpca_v4(
    eval_input: TransferInputV3,
    a_result: Any,
    fpca_meta: Mapping[str, Any],
    source_fit_inputs: Sequence[TransferInputV3],
    source_cal_inputs: Sequence[TransferInputV3],
    fpca_scorer: CausalScorerV3,
    fpca_cfg: RouteConfigSpec,
    policy: ReferencePolicyV4,
    spec_map: Mapping[str, ReferenceSpecV4],
    *,
    seed: int = 42,
) -> tuple[dict[str, ReferenceReplayResultV4], dict[str, Any]]:
    """Replay the six Z policies with their A startup prefix and one shared local-FPCA score scale."""
    runtime = fpca_meta.get("_runtime_context")
    prefix_n = int(fpca_meta.get("switch_cycle_seq", -1))
    if not isinstance(runtime, Mapping) or prefix_n <= 0 or prefix_n >= eval_input.n_cycles:
        return {}, {
            "fpca_parent_arms_ready": False,
            "reason": str(fpca_meta.get("reason", "local_fpca_not_ready")),
            "arms": {},
        }

    fpca_fit: RouteFitResult = runtime["fpca_fit_result"]
    target_history: TargetHistorySeedV3 = runtime["target_history"]
    prefix_ids = set(eval_input.cycles["cycle_idx"].iloc[:prefix_n].astype(int).tolist())
    rem_in = eval_input.subset(np.arange(prefix_n, eval_input.n_cycles, dtype=np.int64), split_role="z_six_arm_local_fpca_suffix")

    # Build G3/R1 source priors using this exact local FPCA fit so their raw score scale
    # is the same as the suffix scorer. Cached local scores are reused by the scorer wrapper.
    score_cache: dict[tuple[str, str, tuple[int, ...]], pd.DataFrame] = {}

    class _FixedLocalFPCAScorer:
        route = fpca_cfg.route

        def fit(self, train_input: TransferInputV3, config: RouteConfigSpec, *, seed: int = 42) -> RouteFitResult:
            del train_input, config, seed
            return fpca_fit

        def score(self, score_input: TransferInputV3, fit_result: RouteFitResult) -> pd.DataFrame:
            if fit_result is not fpca_fit:
                raise ValueError("local FPCA prior scoring received a different fit result")
            key = (
                str(score_input.state_key),
                str(score_input.split_role),
                tuple(int(c) for c in score_input.cycles["cycle_idx"].tolist()),
            )
            if key not in score_cache:
                score_cache[key] = fpca_scorer.score(score_input, fpca_fit)
            return score_cache[key].copy()

    fixed_fpca_scorer = _FixedLocalFPCAScorer()
    g3_spec = spec_map["Z_G3_T2_orig"]
    r1_spec = spec_map["Z_R1_R2_combo"]
    guard_spec = spec_map["Z_G3_R2_guarded"]
    delayed_spec = spec_map["Z_G3_T2_delayed_unprotected"]
    g3_prior = policy.fit_source_prior(
        source_fit_inputs, source_cal_inputs, fixed_fpca_scorer, fpca_cfg, g3_spec, seed=seed
    )
    guard_prior = policy.fit_source_prior(
        source_fit_inputs, source_cal_inputs, fixed_fpca_scorer, fpca_cfg, guard_spec, seed=seed
    )
    r1_prior = policy.fit_source_prior(
        source_fit_inputs, source_cal_inputs, fixed_fpca_scorer, fpca_cfg, r1_spec, seed=seed
    )

    arm_priors: dict[str, SourcePriorV4 | None] = {
        "Z_G3_T2_orig": g3_prior,
        "Z_wait_T2_orig": None,
        "Z_G3_T2_delayed_unprotected": guard_prior,
        "Z_R1_T2_orig": r1_prior,
        "Z_G3_R2_guarded": guard_prior,
        "Z_R1_R2_combo": r1_prior,
    }

    # R2 paired arms begin from one cloned local state. The unprotected arm differs
    # only in the final threshold rule after the shared second-block switch.
    guard_initial = policy.init_target_state(
        eval_input.state_key,
        fpca_cfg.config_id,
        guard_spec,
        prior=guard_prior,
        target_history=target_history,
        scenario="H",
    )
    suffix_by_arm: dict[str, ReferenceReplayResultV4] = {}
    for arm_id in REFERENCE_6ARM_IDS_V4:
        if arm_id == "Z_G3_T2_delayed_unprotected":
            continue
        spec = spec_map[arm_id]
        init_state = None
        if arm_id == "Z_G3_R2_guarded":
            init_state = policy.clone_state(guard_initial)
        suffix_by_arm[arm_id] = run_reference_replay_v4(
            rem_in,
            fpca_scorer,
            fpca_cfg,
            policy,
            spec,
            prior=arm_priors[arm_id],
            target_history=target_history,
            scenario="H",
            fit_result=fpca_fit,
            initial_state=init_state,
            seed=seed,
        )

    guard_tail = suffix_by_arm["Z_G3_R2_guarded"]
    guard_tl = guard_tail.threshold_timeline
    sw_pos = -1
    if not guard_tl.empty and "switched_between_cycles" in guard_tl.columns:
        sw_ix = np.flatnonzero(guard_tl["switched_between_cycles"].to_numpy(dtype=bool))
        if sw_ix.size:
            sw_pos = int(sw_ix[0])
    if sw_pos >= 0 and sw_pos < rem_in.n_cycles - 1:
        shared_prefix_in = rem_in.subset(np.arange(sw_pos + 1, dtype=np.int64), split_role="z_fpca_r2_shared_prefix")
        shared_prefix_res = run_reference_replay_v4(
            shared_prefix_in,
            fpca_scorer,
            fpca_cfg,
            policy,
            guard_spec,
            prior=guard_prior,
            target_history=target_history,
            scenario="H",
            fit_result=fpca_fit,
            initial_state=policy.clone_state(guard_initial),
            seed=seed,
        )
        delayed_state = policy.clone_state(shared_prefix_res.final_state)
        delayed_state.spec = delayed_spec
        delayed_state.active_mode = "local_t2"
        delayed_state.segment_tag = "stable"
        delayed_state.ready = True
        delayed_state.local_ready = True
        delayed_state.r2_ready = False
        delayed_state.r2_floor_threshold = float("nan")
        delayed_state.local_h0_threshold = float(delayed_state.r2_t0_block1)
        delayed_state.last_verified_snapshot = policy.serialize_state(delayed_state)
        delayed_suffix_in = rem_in.subset(
            np.arange(sw_pos + 1, rem_in.n_cycles, dtype=np.int64),
            split_role="z_fpca_r2_delayed_unprotected_suffix",
        )
        delayed_suffix_res = run_reference_replay_v4(
            delayed_suffix_in,
            fpca_scorer,
            fpca_cfg,
            policy,
            delayed_spec,
            prior=guard_prior,
            scenario="H",
            fit_result=fpca_fit,
            initial_state=delayed_state,
            seed=seed,
        )
        suffix_by_arm["Z_G3_T2_delayed_unprotected"] = _stitch_z_fpca_parent_arm_v4(
            rem_in,
            shared_prefix_res,
            delayed_suffix_res,
            prefix_n=sw_pos + 1,
            fpca_cfg=fpca_cfg,
            arm_spec=delayed_spec,
        )
    else:
        delayed_state = policy.clone_state(guard_initial)
        delayed_state.spec = delayed_spec
        delayed_state.last_verified_snapshot = policy.serialize_state(delayed_state)
        suffix_by_arm["Z_G3_T2_delayed_unprotected"] = run_reference_replay_v4(
            rem_in,
            fpca_scorer,
            fpca_cfg,
            policy,
            delayed_spec,
            prior=guard_prior,
            target_history=target_history,
            scenario="H",
            fit_result=fpca_fit,
            initial_state=delayed_state,
            seed=seed,
        )

    out: dict[str, ReferenceReplayResultV4] = {}
    for arm_id in REFERENCE_6ARM_IDS_V4:
        a_parent = a_result.replays_by_arm[arm_id]
        out[arm_id] = _stitch_z_fpca_parent_arm_v4(
            eval_input,
            a_parent,
            suffix_by_arm[arm_id],
            prefix_n=prefix_n,
            fpca_cfg=fpca_cfg,
            arm_spec=spec_map[arm_id],
        )

    delayed_local_dec = suffix_by_arm["Z_G3_T2_delayed_unprotected"].decisions
    guard_local_dec = suffix_by_arm["Z_G3_R2_guarded"].decisions
    if sw_pos >= 0:
        r2_shared_state_verified = bool(
            np.array_equal(
                guard_local_dec.thresholds[: sw_pos + 1],
                delayed_local_dec.thresholds[: sw_pos + 1],
                equal_nan=True,
            )
        )
    else:
        r2_shared_state_verified = bool(
            np.array_equal(guard_local_dec.thresholds, delayed_local_dec.thresholds, equal_nan=True)
        )
    diagnostics = {
        "fpca_parent_arms_ready": True,
        "prefix_n_A_rt_r20": prefix_n,
        "local_fpca_start_cycle_idx": int(fpca_meta.get("local_fpca_start_cycle_idx", -1)),
        "same_local_fit_cal_for_all_arms": True,
        "r1_changes_only_startup": True,
        "r2_shared_state_verified": r2_shared_state_verified,
        "arms": {
            arm: {
                "first_scorable_cycle_seq": int(np.flatnonzero(rep.decisions.scorable)[0] + 1)
                if np.any(rep.decisions.scorable) else -1,
                "scorable_n": int(np.sum(rep.decisions.scorable)),
                "alarm_n": int(np.sum(rep.decisions.alarm)),
            }
            for arm, rep in out.items()
        },
    }
    return out, diagnostics


def _build_z_weak_parent_contexts_v4(
    eval_input: TransferInputV3,
    z_g3_fpca_parent: ReferenceReplayResultV4,
    fpca_parent_6arm: Mapping[str, ReferenceReplayResultV4],
    fpca_meta: Mapping[str, Any],
    *,
    source_fit_inputs: Sequence[TransferInputV3],
    source_cal_inputs: Sequence[TransferInputV3],
    source_fit_scores: Sequence[pd.DataFrame],
    source_cal_scores: Sequence[pd.DataFrame],
) -> dict[str, dict[str, Any]]:
    """Supply the exact routed Z parent decisions, score frames, and local FPCA stage to Group C."""
    runtime = fpca_meta.get("_runtime_context")
    if not isinstance(runtime, Mapping) or not fpca_parent_6arm:
        return {}
    source_idx_by_key = {str(s.state_key): i for i, s in enumerate(source_fit_inputs)}
    target_pos = {int(c): i for i, c in enumerate(eval_input.cycles["cycle_idx"].tolist())}

    def _make_context(parent_id: str, rep: ReferenceReplayResultV4) -> dict[str, Any]:
        score_df = rep.eval_scores.copy()
        if "norm_score" not in score_df.columns:
            score_df["norm_score"] = np.nan
        if "raw_score" in score_df.columns:
            nscore = score_df["norm_score"].to_numpy(dtype=np.float64).copy()
            raw = score_df["raw_score"].to_numpy(dtype=np.float64)
            needs_raw = score_df["scorable"].to_numpy(dtype=bool) & (~np.isfinite(nscore)) & np.isfinite(raw)
            nscore[needs_raw] = raw[needs_raw]
            score_df["norm_score"] = nscore
        source_idx = np.full(eval_input.n_cycles, -1, dtype=np.int64)
        tl = rep.threshold_timeline
        if not tl.empty and {"cycle_idx", "selected_source_key"}.issubset(tl.columns):
            for _, row in tl.iterrows():
                pos = target_pos.get(int(row["cycle_idx"]))
                key = str(row.get("selected_source_key", "")).strip()
                if pos is not None and key:
                    source_idx[pos] = int(source_idx_by_key.get(key, -1))
        return {
            "parent_id": str(parent_id),
            "parent_decisions": rep.decisions,
            "parent_eval_scores": score_df,
            "parent_fit_inputs": tuple(source_fit_inputs),
            "parent_cal_inputs": tuple(source_cal_inputs),
            "parent_fit_scores": tuple(source_fit_scores),
            "parent_cal_scores": tuple(source_cal_scores),
            "parent_source_idx_by_cycle": source_idx,
            "local_fpca_fit_input": runtime["local_fit_input"],
            "local_fpca_cal_input": runtime["local_cal_input"],
            "local_fpca_fit_scores": runtime["local_fit_scores"],
            "local_fpca_cal_scores": runtime["local_cal_scores"],
            "local_fpca_eval_scores": runtime["local_eval_scores"],
            "parent_switch_cycle_idx": int(fpca_meta.get("local_fpca_start_cycle_idx", -1)),
        }

    r1r2_parent = fpca_parent_6arm.get("Z_R1_R2_combo")
    if r1r2_parent is None:
        return {}
    return {
        "Z_R1_R2_plus_TP": _make_context("Z_R1_R2_combo", r1r2_parent),
        "Z_G3_FPCA_plus_TP": _make_context("Z_G3_FPCA_orig", z_g3_fpca_parent),
    }


def _build_observed_guard_init_snapshot(
    fit_in: TransferInputV3,
    *,
    snapshot_id: str,
    verified: bool,
    res_floor: float = 0.05,
) -> dict[str, Any]:
    """Build strictly causal pre-exhaust snapshot centers/scales from fit_in cycles."""
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    for col in R1_STEADY_CHANNEL_COLS_V4 + ("pressure_setpoint_bar",):
        if col in fit_in.cycles.columns:
            arr = fit_in.cycles[col].to_numpy(dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            if fin.size > 0:
                centers[col] = float(np.median(fin))
                q75, q25 = np.percentile(fin, [75.0, 25.0])
                scales[col] = float(max((q75 - q25) / 1.349, res_floor))
    starts = fit_in.cycles["start_sec"].to_numpy(dtype=np.float64) if fit_in.n_cycles > 0 else np.zeros(1)
    fin_s = starts[np.isfinite(starts)]
    acc_t = float(np.max(fin_s)) if (verified and fin_s.size > 0) else (float("nan") if not verified else 0.0)
    return {
        "snapshot_id": str(snapshot_id),
        "recipe_id": "OBSERVED_BASE",
        "acquisition_version": "v4_acq_1",
        "ref_accept_time": acc_t,
        "verified": bool(verified),
        "has_verified_fallback": True,
        "channel_center": centers,
        "channel_scale": scales,
    }


def compute_replay_fingerprint_v4(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    blind_tel_by_machine: Mapping[str, MachineTelemetry] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 fingerprint across v4 tracked sources, configs, and blind telemetries."""
    use_seed = int(transfer_cfg.get("seed", 42) if seed is None else seed)
    source_hashes = {rel: _file_sha256(root / rel) for rel in TRACKED_V4_SOURCE_FILES}
    input_digests: dict[str, str] = {}
    if blind_tel_by_machine is not None:
        for mc in sorted(blind_tel_by_machine.keys()):
            input_digests[str(mc)] = _hash_blind_telemetry_stream(blind_tel_by_machine[mc])

    payload = {
        "interface_version_v4": INTERFACE_VERSION_V4,
        "interface_version_v3": INTERFACE_VERSION_V3,
        "seed": use_seed,
        "source_sha256": source_hashes,
        "transfer_cfg": _to_json_canonical(dict(transfer_cfg)),
        "core_cfg": _to_json_canonical(dict(core_cfg)),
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


def _copy_config_snapshot_v4(root: Path, run_dir: Path, transfer_cfg: Mapping[str, Any]) -> str:
    """Copy active v4 and linked core YAML configs into <run_dir>/configs/ cleanly."""
    sub_name = str(transfer_cfg.get("outputs", {}).get("configs_snapshot_subdir", "configs"))
    snap_dir = run_dir / sub_name
    snap_dir.mkdir(parents=True, exist_ok=True)
    cand_paths = [
        "configs/transfer_v4.yaml",
        "configs/joint_core.yaml",
        "configs/reference_v4.yaml",
        "configs/weak_leak_v4.yaml",
        "configs/regime_stress_v4.yaml",
        "configs/transfer_v3.yaml",
    ]
    for rel in cand_paths:
        src = root / rel
        if src.exists():
            shutil.copy2(src, snap_dir / src.name)
    return str(snap_dir)


def _run_fold_label_blind_v4(
    fold: F1FoldSpec,
    blind_by_mc: Mapping[str, MachineTelemetry],
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    bcd_mods: Mapping[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one dev fold strictly label-blind across H, Z 6-arm, CF1-CF5, P4A TP-link, and D stress."""
    target_mc = str(fold.target_machine)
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

    h_fit_in = upgrade_transfer_input_v3_to_v4(split_h.target_fit_input)
    h_cal_in = upgrade_transfer_input_v3_to_v4(split_h.target_cal_input)
    h_eval_in = upgrade_transfer_input_v3_to_v4(split_h.target_eval_input)
    z_eval_in = upgrade_transfer_input_v3_to_v4(split_z.target_eval_input)
    src_fit_list = [upgrade_transfer_input_v3_to_v4(v) for v in split_z.source_fit_inputs.values()]
    src_cal_list = [upgrade_transfer_input_v3_to_v4(v) for v in split_z.source_cal_inputs.values()]
    for ch_in in (h_fit_in, h_cal_in, h_eval_in, z_eval_in, *src_fit_list, *src_cal_list):
        validate_v4_unified_input(ch_in)

    mod_b = bcd_mods["reference_v4"]
    mod_c = bcd_mods["weak_leak_v4"]
    mod_d_guard = bcd_mods["regime_guard_v4"]
    mod_d_stress = bcd_mods["regime_stress_v4"]

    policy_b = mod_b.make_reference_policy_v4(transfer_cfg)
    spec_map = {sp.policy_id: sp for sp in policy_b.list_specs()}
    tp_raw = mod_c.make_weak_leak_model_v4(transfer_cfg)
    tp_memo = _MemoizedScorerV4A(tp_raw, strip_obs=False)
    guard_d = mod_d_guard.make_regime_guard_v4(transfer_cfg)

    rt_raw = RealTimeRouteAModelV3(include_fresh_control=False, include_r30_control=False)
    cfg_a_r20 = next(c for c in rt_raw.list_configs() if c.config_id == str(transfer_cfg["f4_evaluation"].get("baseline_config_id", "A_rt_r20")))
    rt_memo = _MemoizedScorerV4A(rt_raw, strip_obs=True)

    fpca_raw = FPCAR20FallbackScorerV3(core_cfg)
    fpca_cfg = next(c for c in fpca_raw.list_configs() if c.config_id == str(transfer_cfg["f4_evaluation"].get("fpca_config_id", "D_temp_pc3_joint")))
    fpca_memo = _MemoizedScorerV4A(fpca_raw, strip_obs=True)

    min_res_floor = float(transfer_cfg["f0_contract"].get("resolution_min_floor", 0.05))
    alpha = float(transfer_cfg["reference_v4"].get("alpha", 0.005))
    min_cal_n = int(transfer_cfg["reference_v4"].get("min_cal_rank_n", 199))
    fit_days_req = int(transfer_cfg["reference_v4"].get("local_fit_complete_days", 3))
    r2_b1 = int(transfer_cfg["reference_v4"].get("r2_block1_n", 199))
    r2_b2 = int(transfer_cfg["reference_v4"].get("r2_block2_n", 199))

    # 1. Shared read-only fits and score pre-computation.
    LOGGER.info("[fold_%d] Scoring shared H & Z intermediates label-blind", fold.fold_id)
    a_fit_h = rt_memo.fit(h_fit_in, cfg_a_r20, seed=seed)
    h_fit_a_sc = rt_memo.score(h_fit_in, a_fit_h)
    h_cal_a_sc = rt_memo.score(h_cal_in, a_fit_h)
    h_eval_a_sc = rt_memo.score(h_eval_in, a_fit_h)
    rt_memo.register_exact(h_eval_in, a_fit_h, h_eval_a_sc, allow_subset=True)

    a_fit_src = rt_memo.fit(src_fit_list[0], cfg_a_r20, seed=seed)
    src_fit_a_sc = [rt_memo.score(sf, a_fit_src) for sf in src_fit_list]
    src_cal_a_sc = [rt_memo.score(sc, a_fit_src) for sc in src_cal_list]
    z_eval_a_sc = rt_memo.score(z_eval_in, a_fit_src)
    rt_memo.register_exact(z_eval_in, a_fit_src, z_eval_a_sc, allow_subset=True)

    fpca_fit_h = fpca_memo.fit(h_fit_in, fpca_cfg, seed=seed)
    h_fit_fpca_sc = fpca_memo.score(h_fit_in, fpca_fit_h)
    h_cal_fpca_sc = fpca_memo.score(h_cal_in, fpca_fit_h)
    h_eval_fpca_sc = fpca_memo.score(h_eval_in, fpca_fit_h)
    fpca_memo.register_exact(h_eval_in, fpca_fit_h, h_eval_fpca_sc, allow_subset=True)

    fpca_fit_src_list = [fpca_memo.fit(sf, fpca_cfg, seed=seed) for sf in src_fit_list]
    src_fit_fpca_sc = [fpca_memo.score(sf, fpca_fit_src_list[idx]) for idx, sf in enumerate(src_fit_list)]
    src_cal_fpca_sc = [fpca_memo.score(sc, fpca_fit_src_list[idx]) for idx, sc in enumerate(src_cal_list)]
    z_eval_fpca_sc = fpca_memo.score(z_eval_in, fpca_fit_src_list[0])
    fpca_memo.register_exact(z_eval_in, fpca_fit_src_list[0], z_eval_fpca_sc, allow_subset=True)

    tp_cfg = tp_memo.list_configs()[0]
    tp_fit_h = tp_memo.fit(h_fit_in, tp_cfg, seed=seed)
    tp_eval_h_sc = tp_memo.score(h_eval_in, tp_fit_h)
    tp_memo.register_exact(h_eval_in, tp_fit_h, tp_eval_h_sc, allow_subset=True)
    tp_fit_src = tp_raw.fit_from_sources(src_fit_list, tp_cfg, seed=seed)

    t_hist_a_h, _ = _build_target_history_seed_v4(
        h_fit_in, h_cal_in, rt_memo, cfg_a_r20, fit_result=a_fit_h, min_resolution_floor=min_res_floor, seed=seed
    )
    t_hist_fpca_h, _ = _build_target_history_seed_v4(
        h_fit_in, h_cal_in, fpca_memo, fpca_cfg, fit_result=fpca_fit_h, min_resolution_floor=min_res_floor, seed=seed
    )

    replays: dict[tuple[str, str, str, str], ReferenceReplayResultV4] = {}
    frozen_records: list[tuple[int, str, str, str, str, str, CycleDecisionV4]] = []
    uncomputable_logs: list[dict[str, Any]] = []

    def _rec_rep(scen: str, pid: str, cid: str, bmode: str, rep: ReferenceReplayResultV4) -> None:
        replays[(scen, pid, cid, bmode)] = rep
        frozen_records.append((fold.fold_id, tgt_skey, scen, pid, cid, bmode, rep.decisions))

    # 2. Scenario H Baselines and Guarded Replays.
    for pid_h in ("G1_local_T0", "G1_local_T2"):
        rep_a = run_reference_replay_v4(
            h_eval_in, rt_memo, cfg_a_r20, policy_b, spec_map[pid_h],
            target_history=t_hist_a_h, scenario="H", fit_result=a_fit_h, seed=seed,
        )
        _rec_rep("H", pid_h, cfg_a_r20.config_id, "standalone", rep_a)

    rep_fpca_h = run_reference_replay_v4(
        h_eval_in, fpca_memo, fpca_cfg, policy_b, spec_map["G1_local_T2"],
        target_history=t_hist_fpca_h, scenario="H", fit_result=fpca_fit_h, seed=seed,
    )
    _rec_rep("H", "G1_local_T2", fpca_cfg.config_id, "fpca_plus_a", rep_fpca_h)

    snap_h = _build_observed_guard_init_snapshot(h_fit_in, snapshot_id=f"{tgt_skey}_H_OBS", verified=True, res_floor=min_res_floor)
    gstate_h1 = guard_d.init_guard_state(tgt_skey, initial_snapshot=snap_h, scenario_hint="normal")
    rep_h_a_guard = run_reference_replay_v4(
        h_eval_in, rt_memo, cfg_a_r20, policy_b, spec_map["G1_local_T2"],
        target_history=t_hist_a_h, scenario="H", fit_result=a_fit_h, regime_guard=guard_d, guard_state=gstate_h1, seed=seed,
    )
    _rec_rep("H", "G1_local_T2", cfg_a_r20.config_id, "guarded_observed", rep_h_a_guard)

    gstate_h2 = guard_d.init_guard_state(tgt_skey, initial_snapshot=snap_h, scenario_hint="normal")
    rep_h_f_guard = run_reference_replay_v4(
        h_eval_in, fpca_memo, fpca_cfg, policy_b, spec_map["G1_local_T2"],
        target_history=t_hist_fpca_h, scenario="H", fit_result=fpca_fit_h, regime_guard=guard_d, guard_state=gstate_h2, seed=seed,
    )
    _rec_rep("H", "G1_local_T2", fpca_cfg.config_id, "fpca_plus_a_guarded", rep_h_f_guard)

    # 3. Scenario Z 6-arm comparison + Z G1_local_T2 + Z G3+FPCA baseline + Z_R1_R2 guarded.
    LOGGER.info("[fold_%d] Running Z 6-arm reference comparison & G3+FPCA baseline", fold.fold_id)
    prior_g3 = policy_b.fit_source_prior(src_fit_list, src_cal_list, rt_memo, cfg_a_r20, spec_map["Z_G3_T2_orig"], seed=seed)
    prior_r1 = policy_b.fit_source_prior(src_fit_list, src_cal_list, rt_memo, cfg_a_r20, spec_map["Z_R1_R2_combo"], seed=seed)
    priors_by_arm = {
        "Z_G3_T2_orig": prior_g3,
        "Z_G3_T2_delayed_unprotected": prior_g3,
        "Z_G3_R2_guarded": prior_g3,
        "Z_R1_T2_orig": prior_r1,
        "Z_R1_R2_combo": prior_r1,
    }
    res_6arm = mod_b.run_reference_6arm_comparison_v4(
        z_eval_in,
        src_fit_list,
        src_cal_list,
        rt_memo,
        cfg_a_r20,
        policy_b,
        prior_bundles={"fit_result": a_fit_src, "priors_by_arm": priors_by_arm},
        seed=seed,
    )
    for arm_id, arm_rep in res_6arm.replays_by_arm.items():
        _rec_rep("Z", arm_id, cfg_a_r20.config_id, "reference_6arm", arm_rep)

    rep_z_g3_fpca, g3_fpca_meta = _run_z_g3_fpca_with_a_fallback_v4(
        z_eval_in,
        rt_memo,
        cfg_a_r20,
        fpca_memo,
        fpca_cfg,
        policy_b,
        spec_map["Z_G3_T2_orig"],
        spec_map["G1_local_T2"],
        prior_a=prior_g3,
        a_fit_result=a_fit_src,
        scenario="Z",
        seed=seed,
    )
    _rec_rep("Z", "Z_G3_FPCA_orig", fpca_cfg.config_id, "g3_fpca_with_a_startup", rep_z_g3_fpca)
    fpca_parent_6arm, fpca_parent_meta = _run_z_six_arms_a_then_local_fpca_v4(
        z_eval_in,
        res_6arm,
        g3_fpca_meta,
        src_fit_list,
        src_cal_list,
        fpca_memo,
        fpca_cfg,
        policy_b,
        spec_map,
        seed=seed,
    )
    if fpca_parent_6arm:
        for arm_id, arm_rep in fpca_parent_6arm.items():
            _rec_rep("Z", arm_id, fpca_cfg.config_id, "reference_6arm_g3_fpca_parent", arm_rep)
    else:
        uncomputable_logs.append(
            {
                "fold_id": fold.fold_id,
                "anon_machine_key": tgt_skey,
                "line": "Z_onboarding",
                "item": "six_arm_local_fpca_parent_not_ready",
                "count": int(z_eval_in.n_cycles),
                "detail": str(fpca_parent_meta.get("reason", "local_fpca_not_ready")),
            }
        )

    snap_z = _build_observed_guard_init_snapshot(src_fit_list[0], snapshot_id=f"{tgt_skey}_Z_COLD", verified=False, res_floor=min_res_floor)
    gstate_z = guard_d.init_guard_state(tgt_skey, initial_snapshot=snap_z, scenario_hint="cold_start_new_machine")
    rep_z_r1_r2_guard = run_reference_replay_v4(
        z_eval_in, rt_memo, cfg_a_r20, policy_b, spec_map["Z_R1_R2_combo"],
        prior=prior_r1, scenario="Z", fit_result=a_fit_src, regime_guard=guard_d, guard_state=gstate_z, seed=seed,
    )
    _rec_rep("Z", "Z_R1_R2_combo", cfg_a_r20.config_id, "guarded_observed", rep_z_r1_r2_guard)

    # Check if R1 encountered insufficient_info / tie fallbacks in any replay.
    for arm_chk in ("Z_R1_T2_orig", "Z_R1_R2_combo"):
        dec_chk = res_6arm.replays_by_arm[arm_chk].decisions
        insuff_n = int(np.sum(dec_chk.scorable_status.astype(str) == "insufficient_info"))
        if insuff_n > 0:
            uncomputable_logs.append(
                {
                    "fold_id": fold.fold_id,
                    "anon_machine_key": tgt_skey,
                    "line": "Z_onboarding",
                    "item": f"{arm_chk}_insufficient_info",
                    "count": insuff_n,
                    "detail": "Cycles uncomputable under R1 pre-exhaust condition checks",
                }
            )

    # 4. Label-free paired attribution tables (saved strictly locally later).
    attr_specs = [
        ("H", "H_G1_T2_A_rt_r20", h_eval_in, h_eval_a_sc, replays[("H", "G1_local_T2", cfg_a_r20.config_id, "standalone")]),
        ("H", "H_G1_T2_FPCA_plus_A", h_eval_in, h_eval_fpca_sc, replays[("H", "G1_local_T2", fpca_cfg.config_id, "fpca_plus_a")]),
        ("Z", "Z_G3_T2_orig", z_eval_in, z_eval_a_sc, res_6arm.replays_by_arm["Z_G3_T2_orig"]),
        ("Z", "Z_R1_T2_orig", z_eval_in, z_eval_a_sc, res_6arm.replays_by_arm["Z_R1_T2_orig"]),
        ("Z", "Z_G3_R2_guarded", z_eval_in, z_eval_a_sc, res_6arm.replays_by_arm["Z_G3_R2_guarded"]),
        ("Z", "Z_R1_R2_combo", z_eval_in, z_eval_a_sc, res_6arm.replays_by_arm["Z_R1_R2_combo"]),
    ]
    attr_frames: list[pd.DataFrame] = []
    for sc_lbl, arm_lbl, ev_arg, sc_arg, rep_arg in attr_specs:
        pa_df = mod_b.build_paired_attribution_table_v4(ev_arg, sc_arg, rep_arg)
        pa_df.insert(0, "fold_id", int(fold.fold_id))
        pa_df.insert(1, "scenario", sc_lbl)
        pa_df.insert(2, "arm_id", arm_lbl)
        attr_frames.append(pa_df)
    paired_attr_df = pd.concat(attr_frames, ignore_index=True) if attr_frames else pd.DataFrame()

    # 5. Counterfactuals CF1-CF5 (both Scenario H and Scenario Z splits).
    LOGGER.info("[fold_%d] Running CF1-CF5 counterfactuals", fold.fold_id)
    cf_h_res = mod_b.run_reference_counterfactuals_v4(
        split_h, rt_memo, cfg_a_r20, policy_b, weak_scorer=tp_memo, regime_guard=guard_d, seed=seed
    )
    cf_z_res = mod_b.run_reference_counterfactuals_v4(
        split_z, rt_memo, cfg_a_r20, policy_b, weak_scorer=tp_memo, regime_guard=guard_d, seed=seed
    )
    for cf_scope, cf_res in (("H", cf_h_res), ("Z", cf_z_res)):
        for var_id, cf_rep in cf_res.replays_by_variant.items():
            frozen_records.append(
                (fold.fold_id, tgt_skey, f"CF_{cf_scope}", str(cf_rep.decisions.policy_id), str(cf_rep.decisions.config_id), str(var_id), cf_rep.decisions)
            )

    # 6. Group C P4A 0-20s Weak-Leak 5-way (H fixed on FPCA+A baseline) & 2 Z-overlays.
    LOGGER.info("[fold_%d] Running Group C P4A TP-link 5-way and 2 Z overlays", fold.fold_id)
    w_5way_h = tp_raw.evaluate_weak_leak_5way_v4(
        h_fit_fpca_sc, h_cal_fpca_sc, h_eval_fpca_sc,
        h_fit_in, h_cal_in, h_eval_in, tp_fit_h,
        alpha=alpha, min_cal_rank_n=min_cal_n, seed=seed,
    )
    for w_arm, w_dec in w_5way_h.decisions_by_arm.items():
        frozen_records.append((fold.fold_id, tgt_skey, "H", str(w_dec.policy_id), str(w_dec.config_id), f"weak_5way_{w_arm}", w_dec))

    z_parent_contexts = _build_z_weak_parent_contexts_v4(
        z_eval_in,
        rep_z_g3_fpca,
        fpca_parent_6arm,
        g3_fpca_meta,
        source_fit_inputs=src_fit_list,
        source_cal_inputs=src_cal_list,
        source_fit_scores=src_fit_a_sc,
        source_cal_scores=src_cal_a_sc,
    )
    if set(z_parent_contexts) == set(WEAK_LEAK_Z_OVERLAY_IDS_V4):
        w_z_over = tp_raw.evaluate_weak_leak_z_overlays_v4(
            src_fit_a_sc, src_cal_a_sc, z_eval_a_sc,
            src_fit_fpca_sc, src_cal_fpca_sc, z_eval_fpca_sc,
            src_fit_list, src_cal_list, z_eval_in,
            tp_source_fit_result=tp_fit_src,
            alpha=alpha, min_cal_rank_n=min_cal_n,
            local_fit_complete_days=fit_days_req, r2_block1_n=r2_b1, r2_block2_n=r2_b2, seed=seed,
            z_parent_contexts=z_parent_contexts,
        )
    else:
        missing_parent_arms = sorted(set(WEAK_LEAK_Z_OVERLAY_IDS_V4) - set(z_parent_contexts))
        for arm_id in missing_parent_arms:
            uncomputable_logs.append(
                {
                    "fold_id": fold.fold_id,
                    "anon_machine_key": tgt_skey,
                    "line": "weak_leak_p4a_tp",
                    "item": f"{arm_id}_actual_fpca_parent_unavailable",
                    "count": int(z_eval_in.n_cycles),
                    "detail": "Required routed parent replay is unavailable; proxy overlay was not evaluated.",
                }
            )
        w_z_over = SimpleNamespace(
            decisions_by_arm={},
            scores_by_arm={},
            timeline_by_arm={},
            diagnostics={
                "parent_contexts_used": False,
                "tp_availability_by_arm": {
                    arm: {
                        "unavailable_reason": "actual_fpca_parent_unavailable",
                        "parent_fallback_cycle_n": int(z_eval_in.n_cycles),
                        "tp_overlay_scorable_cycle_n": 0,
                    }
                    for arm in missing_parent_arms
                },
            },
        )
    for z_arm, z_dec in w_z_over.decisions_by_arm.items():
        frozen_records.append((fold.fold_id, tgt_skey, "Z", str(z_dec.policy_id), str(z_dec.config_id), f"weak_z_overlay_{z_arm}", z_dec))

    # 7. Group D Observed Unmodified Summaries + Controlled 6-Scenario Stress Tests.
    LOGGER.info("[fold_%d] Running Group D regime stress suite & observed/simulated split", fold.fold_id)
    obs_parts = [
        mod_d_stress.summarize_observed_regime_replay_v4(
            replays[("H", "G1_local_T2", cfg_a_r20.config_id, "standalone")],
            scenario_id="OBSERVED_H_G1_T2_UNMODIFIED",
            real_shift_calendar_verified=False,
        ),
        mod_d_stress.summarize_observed_regime_replay_v4(
            rep_h_a_guard,
            scenario_id="OBSERVED_H_G1_T2_GUARDED",
            real_shift_calendar_verified=False,
        ),
        mod_d_stress.summarize_observed_regime_replay_v4(
            res_6arm.replays_by_arm["Z_R1_R2_combo"],
            scenario_id="OBSERVED_Z_R1_R2_UNMODIFIED",
            real_shift_calendar_verified=False,
        ),
        mod_d_stress.summarize_observed_regime_replay_v4(
            rep_z_r1_r2_guard,
            scenario_id="OBSERVED_Z_R1_R2_GUARDED",
            real_shift_calendar_verified=False,
        ),
    ]
    obs_regime_df = pd.concat(obs_parts, ignore_index=True)

    rs_cfg = transfer_cfg.get("regime_stress_v4", {})
    sim_report = mod_d_stress.run_regime_stress_suite_v4(
        z_eval_in,
        rt_memo,
        cfg_a_r20,
        guard_d,
        scenarios=tuple(rs_cfg.get("scenarios_6way", REGIME_SCENARIO_IDS_V4)),
        burst_lengths=tuple(int(b) for b in rs_cfg.get("stress_inject_bursts", (1, 5, 6))),
        feedback_delay_days=float(rs_cfg.get("feedback_delay_days", 7.0)),
        seed=seed,
    )
    split_reg = mod_d_stress.split_observed_and_simulated_stress_v4(obs_regime_df, sim_report.summary_df)
    regime_combined_df = split_reg["combined_strict_split"]
    regime_combined_df.insert(0, "fold_id", int(fold.fold_id))
    regime_combined_df.insert(1, "anon_machine_key", tgt_skey)

    # 8. Check causal timing invariants across frozen full-length eval decisions.
    timing_violations: list[str] = []
    h_starts = h_eval_in.cycles["start_sec"].to_numpy(dtype=np.int64)
    z_starts = z_eval_in.cycles["start_sec"].to_numpy(dtype=np.int64)
    pred_hashes: dict[str, str] = {}
    for _, _, scen_f, pid_f, cid_f, bmode_f, dec_f in frozen_records:
        key_h = f"F{fold.fold_id}|{scen_f}|{pid_f}|{cid_f}|{bmode_f}"
        pred_hashes[key_h] = _decision_v4_sha256(dec_f)
        if scen_f == "H" and len(dec_f.cycle_idx) == len(h_starts):
            v_list = _check_decision_timing_invariants_v4(dec_f, h_starts)
            for v in v_list:
                timing_violations.append(f"{key_h}:{v}")
        elif scen_f == "Z" and len(dec_f.cycle_idx) == len(z_starts):
            v_list = _check_decision_timing_invariants_v4(dec_f, z_starts)
            for v in v_list:
                timing_violations.append(f"{key_h}:{v}")

    pred_parquet_df = _freeze_decisions_to_v4_frame(frozen_records)
    return {
        "fold_id": int(fold.fold_id),
        "target_machine": target_mc,
        "anon_target_key": tgt_skey,
        "h_eval_cycles": h_eval_in.cycles.copy(),
        "z_eval_cycles": z_eval_in.cycles.copy(),
        "h_eval_input": h_eval_in,
        "replays": replays,
        "res_6arm": res_6arm,
        "fpca_parent_6arm": fpca_parent_6arm,
        "fpca_parent_meta": fpca_parent_meta,
        "g3_fpca_meta": g3_fpca_meta,
        "paired_attr_df": paired_attr_df,
        "cf_h_res": cf_h_res,
        "cf_z_res": cf_z_res,
        "w_5way_h": w_5way_h,
        "w_z_over": w_z_over,
        "tp_fit_h": tp_fit_h,
        "tp_eval_h_sc": tp_eval_h_sc,
        "regime_combined_df": regime_combined_df,
        "sim_stress_all_passed": bool(sim_report.all_passed),
        "sim_stress_sub_audits": dict(sim_report.diagnostics.get("sub_audits", {})),
        "timing_violations": timing_violations,
        "prediction_hashes": pred_hashes,
        "pred_parquet_df": pred_parquet_df,
        "uncomputable_logs": uncomputable_logs,
    }


def _fpca_parent_replays_from_blind_state_v4(
    blind_state: Mapping[str, Any],
) -> Mapping[str, ReferenceReplayResultV4]:
    """Return the saved six-arm local-FPCA parent replays for post-hoc evaluation."""
    replays = blind_state.get("fpca_parent_6arm", {})
    return replays if isinstance(replays, Mapping) else {}


def _evaluate_fold_posthoc_v4(
    blind_state: dict[str, Any],
    label_store: LabelStoreV3,
    transfer_cfg: Mapping[str, Any],
    bcd_mods: Mapping[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Post-hoc evaluate frozen label-blind predictions against LabelStoreV3 with aggregated outputs only."""
    fold_id = int(blind_state["fold_id"])
    mc = str(blind_state["target_machine"])
    cyc_h: pd.DataFrame = blind_state["h_eval_cycles"]
    cyc_z: pd.DataFrame = blind_state["z_eval_cycles"]
    cfg_compat = _cfg_with_f3_compat(transfer_cfg)
    f4_cfg = transfer_cfg["f4_evaluation"]
    eval_start_day = int(transfer_cfg["f1_splits"]["eval_start_day"])
    wilson_z = float(f4_cfg.get("wilson_z", 1.959963984540054))
    boot_iters = int(f4_cfg.get("day_block_bootstrap_iters", 500))
    fpca_cid = str(f4_cfg.get("fpca_config_id", "D_temp_pc3_joint"))
    base_cid = str(f4_cfg.get("baseline_config_id", "A_rt_r20"))

    replays: Mapping[tuple[str, str, str, str], ReferenceReplayResultV4] = blind_state["replays"]
    fpca_parent_6arm = _fpca_parent_replays_from_blind_state_v4(blind_state)
    ref_h_a_dec = replays[("H", "G1_local_T2", base_cid, "standalone")].decisions
    ref_h_fpca_dec = replays[("H", "G1_local_T2", fpca_cid, "fpca_plus_a")].decisions
    ref_h_a_v3 = ref_h_a_dec.to_v3_decision()
    ref_h_fpca_v3 = ref_h_fpca_dec.to_v3_decision()
    ref_z_orig_v3 = replays[("Z", "Z_G3_T2_orig", base_cid, "reference_6arm")].decisions.to_v3_decision()
    ref_z_fpca_rep = replays.get(("Z", "Z_G3_FPCA_orig", fpca_cid, "g3_fpca_with_a_startup"))
    ref_z_fpca_v3 = ref_z_fpca_rep.decisions.to_v3_decision() if ref_z_fpca_rep is not None else None

    metric_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    cf_rows: list[dict[str, Any]] = []
    weak_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for u_item in blind_state.get("uncomputable_logs", []):
        failure_rows.append(
            {
                "fold_id": fold_id,
                "machine": mc,
                "scenario": "Z",
                "line": str(u_item.get("line", "Z_onboarding")),
                "item_id": str(u_item.get("item", "")),
                "failure_category": "uncomputable_cycle_or_fallback",
                "count": int(u_item.get("count", 0)),
                "detail": str(u_item.get("detail", "")),
            }
        )

    def _record_decision_metrics(
        dec_v4: CycleDecisionV4,
        cyc_df: pd.DataFrame,
        ref_v3: CycleDecisionV3 | None,
        *,
        scen_lbl: str,
        bmode: str,
        extra: Mapping[str, Any] | None = None,
        include_weekly: bool = True,
        include_common_ready: bool = True,
    ) -> dict[str, Any]:
        dec_v3 = dec_v4.to_v3_decision()
        ev_full = evaluate_transfer_decisions_v3(
            dec_v3, label_store, cyc_df, cfg_compat, ref_decisions=ref_v3, onboarding_start_day=eval_start_day, seed=seed
        )
        s = dict(ev_full["summary"])
        s["fold_id"] = fold_id
        s["machine"] = mc
        s["scenario"] = scen_lbl
        s["policy_id"] = str(dec_v4.policy_id)
        s["config_id"] = str(dec_v4.config_id)
        s["branch_mode"] = bmode
        s["eval_window"] = "FULL_ONBOARDING"
        s["onboarding_start_day"] = eval_start_day
        aligned = label_store.align_to_cycles(cyc_df)
        s["boot_fp_ci_lo_per_1000"] = s.get("fp_day_boot_ci_lo", float("nan"))
        s["boot_fp_ci_hi_per_1000"] = s.get("fp_day_boot_ci_hi", float("nan"))
        compare_z_fpca_parent = bmode in (
            "g3_fpca_with_a_startup",
            "reference_6arm_g3_fpca_parent",
        )
        if (
            scen_lbl == "Z"
            and compare_z_fpca_parent
            and ref_z_fpca_v3 is not None
            and len(ref_z_fpca_v3.cycle_idx) == len(dec_v4.cycle_idx)
        ):
            ev_z_parent = evaluate_transfer_decisions_v3(
                dec_v3,
                label_store,
                cyc_df,
                cfg_compat,
                ref_decisions=ref_z_fpca_v3,
                onboarding_start_day=eval_start_day,
                seed=seed,
            )
            parent_summary = ev_z_parent["summary"]
            for event_col in ("lost_first_event_ids", "gained_first_event_ids"):
                ids = _parse_event_ids_v3(parent_summary.get(event_col, ""))
                s[f"{event_col}_vs_Z_G3_FPCA_orig"] = ",".join(ids) if ids else "NONE"
            s["lost_first_count_vs_Z_G3_FPCA_orig"] = len(
                _parse_event_ids_v3(parent_summary.get("lost_first_event_ids", ""))
            )
            s["gained_first_count_vs_Z_G3_FPCA_orig"] = len(
                _parse_event_ids_v3(parent_summary.get("gained_first_event_ids", ""))
            )
        elif scen_lbl == "Z" and compare_z_fpca_parent:
            s["lost_first_event_ids_vs_Z_G3_FPCA_orig"] = np.nan
            s["gained_first_event_ids_vs_Z_G3_FPCA_orig"] = np.nan
            s["lost_first_count_vs_Z_G3_FPCA_orig"] = np.nan
            s["gained_first_count_vs_Z_G3_FPCA_orig"] = np.nan
        if extra:
            s.update(extra)
        metric_rows.append(s)

        # Coverage breakdown.
        st_arr = dec_v4.scorable_status.astype(str)
        n_ev = int(len(dec_v4.cycle_idx))
        n_sc = int(np.sum(dec_v4.scorable))
        top_reason = ""
        reasons_non_empty = [str(r) for r in dec_v4.unscorable_reason.tolist() if r is not None and str(r).strip()]
        if reasons_non_empty:
            vc = pd.Series(reasons_non_empty).value_counts()
            top_reason = f"{vc.index[0]}({int(vc.iloc[0])})"
        ref_cov_n = int(np.sum(ref_v3.scorable)) if ref_v3 is not None else n_sc
        coverage_rows.append(
            {
                "fold_id": fold_id,
                "machine": mc,
                "scenario": scen_lbl,
                "policy_id": str(dec_v4.policy_id),
                "config_id": str(dec_v4.config_id),
                "branch_mode": bmode,
                "eval_cycles": n_ev,
                "norm_scorable": int(s["norm_scorable"]),
                "total_scorable": n_sc,
                "scorable_status_scorable": int(np.sum(st_arr == "scorable")),
                "scorable_status_fallback": int(np.sum(st_arr == "fallback_scorable")),
                "scorable_status_waiting": int(np.sum(st_arr == "waiting")),
                "scorable_status_insufficient_info": int(np.sum(st_arr == "insufficient_info")),
                "scorable_status_rejected": int(np.sum(st_arr == "rejected")),
                "scorable_status_not_applicable": int(np.sum(st_arr == "not_applicable")),
                "coverage_ratio": round(float(n_sc) / float(max(1, n_ev)), 6),
                "scorable_delta_vs_ref": int(n_sc - ref_cov_n),
                "top_unscorable_reason": top_reason,
            }
        )

        # Weekly windows W1..W4.
        if include_weekly:
            days_w = aligned.day
            for w_name, d_lo, d_hi in WEEKLY_WINDOWS_V3:
                w_m = (days_w >= d_lo) & (days_w < d_hi) if d_hi is not None else (days_w >= d_lo)
                w_idx = np.flatnonzero(w_m)
                if w_idx.size == 0:
                    continue
                sub_cyc = cyc_df.iloc[w_idx].reset_index(drop=True)
                sub_dec = _slice_cycle_decision_v4(dec_v4, w_idx).to_v3_decision()
                sub_ref = None
                if ref_v3 is not None and len(ref_v3.cycle_idx) == len(dec_v4.cycle_idx):
                    sub_ref = _slice_cycle_decision_v4(
                        CycleDecisionV4(
                            state_key=ref_v3.state_key, route=ref_v3.route, config_id=ref_v3.config_id, config_hash="",
                            policy_id=ref_v3.policy_id, scenario=ref_v3.scenario, cycle_idx=ref_v3.cycle_idx,
                            start_sec=ref_v3.start_sec, day=ref_v3.day, scorable=ref_v3.scorable,
                            scorable_status=np.where(ref_v3.scorable, "scorable", "waiting").astype(object),
                            ready=ref_v3.ready, alarm=ref_v3.alarm, decision_status=ref_v3.decision_status,
                            max_score=ref_v3.max_score, norm_score=ref_v3.max_score, thresholds=ref_v3.thresholds,
                            margin=np.full(len(ref_v3.cycle_idx), np.nan),
                            first_alarm_rel_t0_s=ref_v3.first_alarm_rel_t0_s, first_alarm_obs_time_s=ref_v3.first_alarm_obs_time_s,
                            first_alarm_arrival_time_s=ref_v3.first_alarm_arrival_time_s,
                            first_alarm_evidence_time_s=ref_v3.first_alarm_evidence_time_s,
                            first_alarm_stage=ref_v3.first_alarm_stage, first_alarm_branch=ref_v3.first_alarm_branch,
                            trigger_source=ref_v3.trigger_source, fallback_used=ref_v3.fallback_used,
                            unscorable_reason=ref_v3.unscorable_reason, ref_modes=ref_v3.ref_modes,
                            ref_versions=ref_v3.ref_versions, ref_accept_times=np.full(len(ref_v3.cycle_idx), np.nan),
                            segment_tags=np.full(len(ref_v3.cycle_idx), "stable", dtype=object),
                            regime_prompts=np.full(len(ref_v3.cycle_idx), "normal", dtype=object),
                        ),
                        w_idx,
                    ).to_v3_decision()
                ev_w = evaluate_transfer_decisions_v3(
                    sub_dec, label_store, sub_cyc, cfg_compat, ref_decisions=sub_ref, onboarding_start_day=int(d_lo), seed=seed
                )
                sw = dict(ev_w["summary"])
                sw["fold_id"] = fold_id
                sw["machine"] = mc
                sw["scenario"] = scen_lbl
                sw["policy_id"] = str(dec_v4.policy_id)
                sw["config_id"] = str(dec_v4.config_id)
                sw["branch_mode"] = bmode
                sw["eval_window"] = str(w_name)
                sw["onboarding_start_day"] = int(d_lo)
                metric_rows.append(sw)

        # Common scorable ready interval vs ref_v3.
        if include_common_ready and ref_v3 is not None and len(ref_v3.cycle_idx) == len(dec_v4.cycle_idx):
            common_m = np.asarray(dec_v3.scorable, dtype=bool) & np.asarray(ref_v3.scorable, dtype=bool)
            c_idx = np.flatnonzero(common_m)
            if c_idx.size > 0:
                c_cyc = cyc_df.iloc[c_idx].reset_index(drop=True)
                c_dec = _slice_cycle_decision_v4(dec_v4, c_idx).to_v3_decision()
                c_ref = _slice_cycle_decision_v4(
                    ref_h_a_dec if ref_v3 is ref_h_a_v3 else (ref_h_fpca_dec if ref_v3 is ref_h_fpca_v3 else replays[("Z", "Z_G3_T2_orig", base_cid, "reference_6arm")].decisions),
                    c_idx,
                ).to_v3_decision()
                ev_c = evaluate_transfer_decisions_v3(
                    c_dec, label_store, c_cyc, cfg_compat, ref_decisions=c_ref, onboarding_start_day=eval_start_day, seed=seed
                )
                sc = dict(ev_c["summary"])
                sc["fold_id"] = fold_id
                sc["machine"] = mc
                sc["scenario"] = scen_lbl
                sc["policy_id"] = str(dec_v4.policy_id)
                sc["config_id"] = str(dec_v4.config_id)
                sc["branch_mode"] = bmode
                sc["eval_window"] = "COMMON_READY_VS_H" if ref_v3 is ref_h_a_v3 else "COMMON_READY_VS_REF"
                sc["onboarding_start_day"] = eval_start_day
                metric_rows.append(sc)
        return s

    # Record H & Z primary replays.
    for (scen, pid, cid, bmode), rep_o in replays.items():
        cyc_use = cyc_h if scen == "H" else cyc_z
        ref_use = ref_h_fpca_v3 if (scen == "H" and cid == fpca_cid) else (None if (scen == "H" and pid == "G1_local_T2" and bmode == "standalone") else ref_h_a_v3)
        extra_metrics: dict[str, Any] = {}
        if bmode == "reference_6arm_g3_fpca_parent":
            extra_metrics["r2_shared_state_verified"] = bool(
                blind_state.get("fpca_parent_meta", {}).get("r2_shared_state_verified", False)
            )
        _record_decision_metrics(
            rep_o.decisions,
            cyc_use,
            ref_use,
            scen_lbl=scen,
            bmode=bmode,
            extra=extra_metrics,
        )
        if scen == "Z" and bmode == "reference_6arm":
            # Also record FULL_VS_Z_G3_ORIG to expose gained/lost first events relative to Z_G3_T2_orig.
            ev_zref = evaluate_transfer_decisions_v3(
                rep_o.decisions.to_v3_decision(), label_store, cyc_z, cfg_compat,
                ref_decisions=ref_z_orig_v3, onboarding_start_day=eval_start_day, seed=seed,
            )
            sz_r = dict(ev_zref["summary"])
            sz_r.update({"fold_id": fold_id, "machine": mc, "scenario": "Z", "policy_id": pid, "config_id": cid, "branch_mode": bmode, "eval_window": "FULL_VS_Z_G3_ORIG", "onboarding_start_day": eval_start_day})
            metric_rows.append(sz_r)

    # Record Weak-Leak 5-way (H fixed on FPCA+A) and 2 Z-overlays into BOTH machine_metrics and weak_leak_p4a_tp!
    w_5way_h: WeakLeak5WayResultV4 = blind_state["w_5way_h"]
    w_z_over = blind_state["w_z_over"]
    tp_raw = bcd_mods["weak_leak_v4"].make_weak_leak_model_v4(transfer_cfg)
    tp_audit_all = tp_raw.audit_physical_counterexample_v4(
        blind_state["h_eval_input"], blind_state["tp_eval_h_sc"], blind_state["tp_fit_h"]
    )
    aligned_h = label_store.align_to_cycles(cyc_h)
    pos_h_cids = cyc_h["cycle_idx"].to_numpy(dtype=np.int64)[aligned_h.y]
    # Identify any first-tire missed by H strong baseline (D_temp_pc3_joint).
    h_fpca_ev_sum = evaluate_transfer_decisions_v3(
        ref_h_fpca_v3, label_store, cyc_h, cfg_compat, onboarding_start_day=eval_start_day, seed=seed
    )
    first_mask_h = aligned_h.y & aligned_h.is_first_tire & (aligned_h.day >= eval_start_day)
    first_cids_h = cyc_h["cycle_idx"].to_numpy(dtype=np.int64)[first_mask_h]
    missed_h_first_cids = [
        int(cyc_h["cycle_idx"].iloc[pos])
        for pos in np.flatnonzero(first_mask_h)
        if not bool(ref_h_fpca_v3.alarm[pos])
    ]
    tp_audit_pos = (
        tp_raw.audit_physical_counterexample_v4(
            blind_state["h_eval_input"],
            blind_state["tp_eval_h_sc"],
            blind_state["tp_fit_h"],
            suspect_cycle_idx=missed_h_first_cids if missed_h_first_cids else pos_h_cids.tolist(),
        )
        if (len(missed_h_first_cids) > 0 or len(pos_h_cids) > 0)
        else tp_audit_all
    )
    # Cluster check (>=2 tires event, specifically CU119 4-tire cluster).
    cluster_size = 0
    cluster_ev_id = -1
    if np.any(aligned_h.y & (aligned_h.event_id > 0)):
        ev_vals = aligned_h.event_id[aligned_h.y & (aligned_h.event_id > 0)]
        vc_ev = pd.Series(ev_vals).value_counts()
        cluster_ev_id = int(vc_ev.index[0])
        cluster_size = int(vc_ev.iloc[0])

    def _cluster_stats(dec_c: CycleDecisionV4) -> dict[str, Any]:
        if cluster_ev_id < 0 or cluster_size < 2:
            return {"cluster_size": cluster_size, "cluster_1st_hit": None, "cluster_subseq_hit_n": 0, "cluster_only_subseq_valid": False}
        cm = (aligned_h.event_id == cluster_ev_id) & aligned_h.y
        c_pos = np.flatnonzero(cm)
        first_pos = [int(p) for p in c_pos if bool(aligned_h.is_first_tire[p])]
        sub_pos = [int(p) for p in c_pos if not bool(aligned_h.is_first_tire[p])]
        c_first_hit = bool(any(bool(dec_c.alarm[p]) for p in first_pos)) if first_pos else False
        sub_hits = int(sum(1 for p in sub_pos if bool(dec_c.alarm[p])))
        return {
            "cluster_size": cluster_size,
            "cluster_1st_hit": c_first_hit,
            "cluster_subseq_hit_n": sub_hits,
            "cluster_only_subseq_valid": bool((not c_first_hit) and sub_hits > 0),
        }

    for w_arm in WEAK_LEAK_5WAY_IDS_V4:
        w_dec = w_5way_h.decisions_by_arm[w_arm]
        s_w = _record_decision_metrics(
            w_dec, cyc_h, ref_h_fpca_v3, scen_lbl="H", bmode=f"weak_5way_{w_arm}", include_common_ready=True
        )
        if w_arm == "W_merged_joint":
            ctrl_dec = w_5way_h.decisions_by_arm["W_ctrl_orig"]
            ev_ctrl = evaluate_transfer_decisions_v3(
                w_dec.to_v3_decision(),
                label_store,
                cyc_h,
                cfg_compat,
                ref_decisions=ctrl_dec.to_v3_decision(),
                onboarding_start_day=eval_start_day,
                seed=seed,
            )
            ctrl_lost = _parse_event_ids_v3(ev_ctrl["summary"].get("lost_first_event_ids", ""))
            s_w["lost_first_event_ids_vs_W_ctrl_orig"] = ",".join(ctrl_lost) if ctrl_lost else "NONE"
            s_w["lost_first_count_vs_W_ctrl_orig"] = len(ctrl_lost)
        cl = _cluster_stats(w_dec)
        rescued_h = int(sum(1 for cid in missed_h_first_cids for p in np.flatnonzero(w_dec.cycle_idx == cid) if bool(w_dec.alarm[p]))) if missed_h_first_cids else 0
        # Physical audit applies directly to TP-link variants when positives missed / physical limit hit.
        stop_trig = bool(tp_audit_pos.stop_triggered and rescued_h == 0 and len(missed_h_first_cids) > 0)
        weak_rows.append(
            {
                "fold_id": fold_id,
                "machine": mc,
                "scenario": "H",
                "arm_id": w_arm,
                "policy_id": str(w_dec.policy_id),
                "config_id": str(w_dec.config_id),
                "fit_applicable": bool(w_5way_h.fit_applicable),
                "joint_ready": bool(w_5way_h.joint_ready),
                "joint_threshold": float(w_5way_h.joint_threshold),
                "first_hit": int(s_w["first_hit"]),
                "first_tires": int(s_w["first_tires"]),
                "fp": int(s_w["fp"]),
                "norm_scorable": int(s_w["norm_scorable"]),
                "fp_per_1000": float(s_w["fp_per_1000"]),
                "meets_fp_budget": bool(s_w["meets_fp_budget"]),
                "median_earlier_vs_ref_s": s_w.get("median_earlier_vs_ref_s", float("nan")),
                "missed_h_first_tires_n": len(missed_h_first_cids),
                "rescued_missed_h_first_n": rescued_h,
                "cluster_size": cl["cluster_size"],
                "cluster_1st_hit": cl["cluster_1st_hit"],
                "cluster_subseq_hit_n": cl["cluster_subseq_hit_n"],
                "cluster_only_subseq_valid": cl["cluster_only_subseq_valid"],
                "physical_separable": bool(tp_audit_pos.separable),
                "physical_stop_triggered": stop_trig,
                "flat_temp_zero_rise_count": int(tp_audit_pos.flat_temp_zero_rise_count),
                "thermal_inertia_lag_count": int(tp_audit_pos.thermal_inertia_lag_count),
                "pressure_outage_count": int(tp_audit_pos.pressure_outage_count),
                "lt3_fresh_tp_count": int(tp_audit_pos.lt3_fresh_tp_count),
                "early_vacuum_count": int(tp_audit_pos.early_vacuum_count),
                "failure_categories": ";".join(tp_audit_pos.failure_categories),
                "missing_evidence": ";".join(tp_audit_pos.missing_evidence),
            }
        )
        if stop_trig and w_arm == "W_merged_joint":
            failure_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "scenario": "H",
                    "line": "weak_leak_p4a_tp",
                    "item_id": "W_merged_joint_physical_stop",
                    "failure_category": "physical_counterexample_inseparable_stop",
                    "count": int(max(1, tp_audit_pos.flat_temp_zero_rise_count)),
                    "detail": f"categories={';'.join(tp_audit_pos.failure_categories)}|missing={';'.join(tp_audit_pos.missing_evidence)}",
                }
            )

    for z_arm in WEAK_LEAK_Z_OVERLAY_IDS_V4:
        if z_arm not in w_z_over.decisions_by_arm:
            continue
        z_dec = w_z_over.decisions_by_arm[z_arm]
        parent_rep = (
            fpca_parent_6arm.get("Z_R1_R2_combo")
            if z_arm == "Z_R1_R2_plus_TP"
            else ref_z_fpca_rep
        )
        if parent_rep is None:
            continue
        s_zo = _record_decision_metrics(
            z_dec,
            cyc_z,
            parent_rep.decisions.to_v3_decision(),
            scen_lbl="Z",
            bmode=f"weak_z_overlay_{z_arm}",
            include_common_ready=True,
        )
        h_parent_ev = evaluate_transfer_decisions_v3(
            z_dec.to_v3_decision(),
            label_store,
            cyc_z,
            cfg_compat,
            ref_decisions=ref_h_a_v3,
            onboarding_start_day=eval_start_day,
            seed=seed,
        )
        h_lost_ids = _parse_event_ids_v3(h_parent_ev["summary"].get("lost_first_event_ids", ""))
        s_zo["lost_first_event_ids_vs_H_A"] = ",".join(h_lost_ids) if h_lost_ids else "NONE"
        s_zo["lost_first_count_vs_H_A"] = len(h_lost_ids)
        z_diag = (
            w_z_over.diagnostics.get("tp_availability_by_arm", {}).get(z_arm, {})
            if isinstance(getattr(w_z_over, "diagnostics", None), Mapping)
            else {}
        )
        source_ready = z_diag.get("joint_source_cal_ready")
        local_ready = z_diag.get("joint_local_cal_ready")
        if z_arm == "Z_R1_R2_plus_TP":
            source_flags = z_diag.get("source_joint_cal_ready_by_source", ())
            source_ready_for_arm = any(bool(v) for v in source_flags)
        else:
            source_ready_for_arm = bool(source_ready) if source_ready is not None else False
        try:
            active_tp_value = float(z_diag.get("tp_overlay_scorable_cycle_n", float("nan")))
        except (TypeError, ValueError):
            active_tp_value = float("nan")
        active_tp_n = (
            int(active_tp_value)
            if math.isfinite(active_tp_value) and active_tp_value >= 0 and active_tp_value.is_integer()
            else None
        )
        joint_ready = (
            source_ready_for_arm and bool(local_ready) and active_tp_n is not None and active_tp_n > 0
        )
        # Align cluster & rescued-first stats on Z eval cycles using exact cycle_idx lookup.
        z_cid_to_pos = {int(c): idx for idx, c in enumerate(z_dec.cycle_idx.tolist())}
        rescued_z = len(_parse_event_ids_v3(s_zo.get("gained_first_event_ids", "")))
        cl_z: dict[str, Any] = {"cluster_size": cluster_size, "cluster_1st_hit": None, "cluster_subseq_hit_n": 0, "cluster_only_subseq_valid": False}
        if cluster_ev_id >= 0 and cluster_size >= 2:
            cm_h = (aligned_h.event_id == cluster_ev_id) & aligned_h.y
            f_cids = [int(cyc_h["cycle_idx"].iloc[p]) for p in np.flatnonzero(cm_h) if bool(aligned_h.is_first_tire[p])]
            s_cids = [int(cyc_h["cycle_idx"].iloc[p]) for p in np.flatnonzero(cm_h) if not bool(aligned_h.is_first_tire[p])]
            z_first_hit = bool(any(c in z_cid_to_pos and bool(z_dec.alarm[z_cid_to_pos[c]]) for c in f_cids)) if f_cids else False
            z_sub_hits = int(sum(1 for c in s_cids if c in z_cid_to_pos and bool(z_dec.alarm[z_cid_to_pos[c]])))
            cl_z = {
                "cluster_size": cluster_size,
                "cluster_1st_hit": z_first_hit,
                "cluster_subseq_hit_n": z_sub_hits,
                "cluster_only_subseq_valid": bool((not z_first_hit) and z_sub_hits > 0),
            }
        stop_z = bool(tp_audit_pos.stop_triggered and rescued_z == 0 and len(missed_h_first_cids) > 0)
        weak_rows.append(
            {
                "fold_id": fold_id,
                "machine": mc,
                "scenario": "Z",
                "arm_id": z_arm,
                "policy_id": str(z_dec.policy_id),
                "config_id": str(z_dec.config_id),
                "fit_applicable": bool(
                    int(z_diag.get("tp_source_fit_scorable_n", 0) or 0)
                    + int(z_diag.get("tp_local_fit_scorable_n", 0) or 0)
                    > 0
                ),
                "joint_ready": joint_ready,
                "joint_threshold": float("nan"),
                "first_hit": int(s_zo["first_hit"]),
                "first_tires": int(s_zo["first_tires"]),
                "fp": int(s_zo["fp"]),
                "norm_scorable": int(s_zo["norm_scorable"]),
                "fp_per_1000": float(s_zo["fp_per_1000"]),
                "meets_fp_budget": bool(s_zo["meets_fp_budget"]),
                "median_earlier_vs_ref_s": s_zo.get("median_earlier_vs_ref_s", float("nan")),
                "missed_h_first_tires_n": len(missed_h_first_cids),
                "rescued_missed_h_first_n": rescued_z,
                "cluster_size": cl_z["cluster_size"],
                "cluster_1st_hit": cl_z["cluster_1st_hit"],
                "cluster_subseq_hit_n": cl_z["cluster_subseq_hit_n"],
                "cluster_only_subseq_valid": cl_z["cluster_only_subseq_valid"],
                "physical_separable": bool(tp_audit_pos.separable),
                "physical_stop_triggered": stop_z,
                "flat_temp_zero_rise_count": int(tp_audit_pos.flat_temp_zero_rise_count),
                "thermal_inertia_lag_count": int(tp_audit_pos.thermal_inertia_lag_count),
                "pressure_outage_count": int(tp_audit_pos.pressure_outage_count),
                "lt3_fresh_tp_count": int(tp_audit_pos.lt3_fresh_tp_count),
                "early_vacuum_count": int(tp_audit_pos.early_vacuum_count),
                "failure_categories": ";".join(tp_audit_pos.failure_categories),
                "missing_evidence": ";".join(tp_audit_pos.missing_evidence),
                "tp_source_fit_scorable_n": z_diag.get("tp_source_fit_scorable_n", np.nan),
                "tp_source_cal_scorable_n": z_diag.get("tp_source_cal_scorable_n", np.nan),
                "tp_local_fit_scorable_n": z_diag.get("tp_local_fit_scorable_n", np.nan),
                "tp_local_cal_scorable_n": z_diag.get("tp_local_cal_scorable_n", np.nan),
                "tp_eval_scorable_n": z_diag.get("tp_eval_scorable_n", np.nan),
                "joint_source_cal_scorable_n": z_diag.get("joint_source_cal_scorable_n", np.nan),
                "joint_source_cal_ready": z_diag.get("joint_source_cal_ready", False),
                "joint_local_cal_scorable_n": z_diag.get("joint_local_cal_scorable_n", np.nan),
                "joint_local_cal_ready": z_diag.get("joint_local_cal_ready", False),
                "source_joint_cal_ready_by_source": json.dumps(z_diag.get("source_joint_cal_ready_by_source", [])),
                "parent_fallback_cycle_n": z_diag.get("parent_fallback_cycle_n", np.nan),
                "tp_overlay_scorable_cycle_n": z_diag.get("tp_overlay_scorable_cycle_n", 0),
                "unavailable_reason": str(z_diag.get("unavailable_reason", "actual_parent_or_TP_calibration_unavailable")),
            }
        )

    # Counterfactual CF1-CF5 post-hoc evaluation (filtering negative synthetic burst IDs).
    for cf_scope, cf_res, base_cyc in (("H", blind_state["cf_h_res"], cyc_h), ("Z", blind_state["cf_z_res"], cyc_z)):
        win_df = cf_res.window_summary_df
        if win_df is None or win_df.empty:
            continue
        base_cid_to_idx = {int(c): i for i, c in enumerate(base_cyc["cycle_idx"].to_numpy(dtype=np.int64).tolist())}

        def _eval_cf_subset(dec_v: CycleDecisionV4, pos_arr: np.ndarray) -> tuple[int, int, int, int, float, int, int]:
            if pos_arr.size == 0:
                return 0, 0, 0, 0, float("nan"), 0, 0
            dec_o = _slice_cycle_decision_v4(dec_v, pos_arr)
            cyc_pos = [base_cid_to_idx[int(c)] for c in dec_o.cycle_idx.tolist() if int(c) in base_cid_to_idx]
            if len(cyc_pos) != len(dec_o.cycle_idx):
                return 0, 0, 0, 0, float("nan"), 0, 0
            sub_cyc = base_cyc.iloc[cyc_pos].reset_index(drop=True)
            min_d = int(sub_cyc["day"].min()) if not sub_cyc.empty else eval_start_day
            ev_cf = evaluate_transfer_decisions_v3(
                dec_o.to_v3_decision(), label_store, sub_cyc, cfg_compat, onboarding_start_day=max(eval_start_day, min_d), seed=seed
            )
            s_cf = ev_cf["summary"]
            al_cf = label_store.align_to_cycles(sub_cyc)
            w3_m = (al_cf.day >= 20) & (al_cf.day < 27) & (~al_cf.y) & np.asarray(dec_o.scorable, dtype=bool)
            return (
                int(s_cf["first_hit"]),
                int(s_cf["first_tires"]),
                int(s_cf["fp"]),
                int(s_cf["norm_scorable"]),
                float(s_cf["fp_per_1000"]),
                int(np.sum(w3_m & np.asarray(dec_o.alarm, dtype=bool))),
                int(np.sum(w3_m)),
            )

        # Emit an aggregate "ALL" row per (cf_id, variant_id) plus every segment breakdown row.
        seen_vars: list[tuple[str, str, dict[str, Any]]] = []
        for row_c in win_df.to_dict(orient="records"):
            cf_id_s = str(row_c["cf_id"])
            var_id_s = str(row_c["variant_id"])
            seg_s = str(row_c["segment_tag"])
            rep_v = cf_res.replays_by_variant.get(var_id_s)
            fh_v, ft_v, fp_v, sc_v, fp_rate_v, w3_fp_v, w3_sc_v, inj_alarms_v = 0, 0, 0, 0, float("nan"), 0, 0, 0
            if rep_v is not None and len(rep_v.decisions.cycle_idx) > 0:
                dec_v = rep_v.decisions
                seg_match = dec_v.segment_tags.astype(str) == seg_s
                orig_seg_pos = np.flatnonzero((dec_v.cycle_idx >= 0) & seg_match)
                inj_seg_pos = np.flatnonzero((dec_v.cycle_idx < 0) & seg_match)
                inj_alarms_v = int(np.sum(dec_v.alarm[inj_seg_pos])) if inj_seg_pos.size > 0 else 0
                fh_v, ft_v, fp_v, sc_v, fp_rate_v, w3_fp_v, w3_sc_v = _eval_cf_subset(dec_v, orig_seg_pos)
            cf_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "cf_scope": cf_scope,
                    "cf_id": cf_id_s,
                    "variant_id": var_id_s,
                    "segment_tag": seg_s,
                    "n_cycles": int(row_c.get("n_cycles", 0)),
                    "n_scorable": int(row_c.get("n_scorable", 0)),
                    "n_alarms": int(row_c.get("n_alarms", 0)),
                    "first_ready_cycle_seq": int(row_c.get("first_ready_cycle_seq", -1)),
                    "ref_version": str(row_c.get("ref_version", "")),
                    "detail": str(row_c.get("detail", "")),
                    "first_hit": fh_v,
                    "first_tires": ft_v,
                    "fp": fp_v,
                    "norm_scorable": sc_v,
                    "fp_per_1000": fp_rate_v,
                    "w3_fp": w3_fp_v,
                    "w3_scorable": w3_sc_v,
                    "injected_burst_alarms": inj_alarms_v,
                }
            )
            if not any(x[0] == cf_id_s and x[1] == var_id_s for x in seen_vars):
                seen_vars.append((cf_id_s, var_id_s, dict(row_c)))

        for cf_id_s, var_id_s, meta_c in seen_vars:
            rep_v = cf_res.replays_by_variant.get(var_id_s)
            fh_v, ft_v, fp_v, sc_v, fp_rate_v, w3_fp_v, w3_sc_v, inj_alarms_v = 0, 0, 0, 0, float("nan"), 0, 0, 0
            n_c_tot, n_s_tot, n_a_tot = 0, 0, 0
            if rep_v is not None and len(rep_v.decisions.cycle_idx) > 0:
                dec_v = rep_v.decisions
                n_c_tot = int(len(dec_v.cycle_idx))
                n_s_tot = int(np.sum(dec_v.scorable))
                n_a_tot = int(np.sum(dec_v.alarm))
                orig_pos = np.flatnonzero(dec_v.cycle_idx >= 0)
                inj_pos = np.flatnonzero(dec_v.cycle_idx < 0)
                inj_alarms_v = int(np.sum(dec_v.alarm[inj_pos])) if inj_pos.size > 0 else 0
                fh_v, ft_v, fp_v, sc_v, fp_rate_v, w3_fp_v, w3_sc_v = _eval_cf_subset(dec_v, orig_pos)
            cf_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "cf_scope": cf_scope,
                    "cf_id": cf_id_s,
                    "variant_id": var_id_s,
                    "segment_tag": "ALL",
                    "n_cycles": n_c_tot,
                    "n_scorable": n_s_tot,
                    "n_alarms": n_a_tot,
                    "first_ready_cycle_seq": int(meta_c.get("first_ready_cycle_seq", -1)),
                    "ref_version": str(meta_c.get("ref_version", "")),
                    "detail": str(meta_c.get("detail", "")),
                    "first_hit": fh_v,
                    "first_tires": ft_v,
                    "fp": fp_v,
                    "norm_scorable": sc_v,
                    "fp_per_1000": fp_rate_v,
                    "w3_fp": w3_fp_v,
                    "w3_scorable": w3_sc_v,
                    "injected_burst_alarms": inj_alarms_v,
                }
            )

    # Aggregated CU109 (FULL & W3), CU308, and CU119 attribution summaries from local paired_attr_df.
    paired_df: pd.DataFrame = blind_state["paired_attr_df"]
    if not paired_df.empty:
        al_z = label_store.align_to_cycles(cyc_z)
        lbl_map = {
            int(c): (bool(y), bool(ft), int(eid), int(d))
            for c, y, ft, eid, d in zip(
                cyc_z["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                al_z.y.tolist(),
                al_z.is_first_tire.tolist(),
                al_z.event_id.tolist(),
                al_z.day.tolist(),
                strict=True,
            )
        }
        p_eval = paired_df.copy()
        p_cids = p_eval["cycle_idx"].to_numpy(dtype=np.int64)
        p_eval["_y"] = [lbl_map[int(c)][0] for c in p_cids]
        p_eval["_is_first"] = [lbl_map[int(c)][1] for c in p_cids]
        p_eval["_event_id"] = [lbl_map[int(c)][2] for c in p_cids]

        def _agg_diag_slice(scope_name: str, arm_name: str, seg_name: str, group_name: str, sub: pd.DataFrame) -> None:
            if sub.empty:
                return
            sc_m = sub["scorable_status"].isin(list(SCORABLE_TRUE_STATUSES_V4)).to_numpy(dtype=bool)
            al_m = sub["alarm"].to_numpy(dtype=bool)
            top_rv = ""
            rvs = sub["ref_version"].dropna().astype(str)
            if not rvs.empty:
                vc_r = rvs.value_counts()
                top_rv = f"{vc_r.index[0]}({int(vc_r.iloc[0])})"
            for metric_col in ("raw_score", "threshold", "margin", "temp_fresh_rate", "press_fresh_rate", "valve_fresh_rate", "held_value_ratio"):
                _ = metric_col

            def _med(col: str) -> float:
                vals = sub[col].to_numpy(dtype=np.float64)
                fin = vals[np.isfinite(vals)]
                return round(float(np.median(fin)), 4) if fin.size > 0 else float("nan")

            def _mx(col: str) -> float:
                vals = sub[col].to_numpy(dtype=np.float64)
                fin = vals[np.isfinite(vals)]
                return round(float(np.max(fin)), 4) if fin.size > 0 else float("nan")

            diag_rows.append(
                {
                    "fold_id": fold_id,
                    "machine": mc,
                    "diag_scope": scope_name,
                    "arm_id": arm_name,
                    "segment_tag": seg_name,
                    "eval_group": group_name,
                    "n_cycles": int(len(sub)),
                    "n_scorable": int(np.sum(sc_m)),
                    "n_alarms": int(np.sum(sc_m & al_m)),
                    "raw_score_med": _med("raw_score"),
                    "raw_score_max": _mx("raw_score"),
                    "threshold_med": _med("threshold"),
                    "margin_med": _med("margin"),
                    "margin_max": _mx("margin"),
                    "temp_fresh_med": _med("temp_fresh_rate"),
                    "press_fresh_med": _med("press_fresh_rate"),
                    "valve_fresh_med": _med("valve_fresh_rate"),
                    "held_ratio_med": _med("held_value_ratio"),
                    "max_temp_gap_s_max": _mx("max_temp_gap_s"),
                    "top_ref_version": top_rv,
                }
            )

        for arm_id, grp_arm in p_eval.groupby("arm_id", sort=False):
            # CU109 (and other machines for uniform structure): FULL and W3 FP vs normal controls + segment splits.
            norm_onb = grp_arm[(~grp_arm["_y"]) & (grp_arm["day"] >= eval_start_day)]
            _agg_diag_slice("FULL_NORM_ALL", str(arm_id), "ALL", "normal_all", norm_onb)
            _agg_diag_slice("FULL_NORM_FP", str(arm_id), "ALL", "fp_normal_alarms", norm_onb[norm_onb["alarm"].to_numpy(dtype=bool)])
            _agg_diag_slice("FULL_NORM_CTRL", str(arm_id), "ALL", "normal_non_alarm_ctrl", norm_onb[~norm_onb["alarm"].to_numpy(dtype=bool)])
            for seg_v, seg_sub in norm_onb.groupby("segment_tag", sort=False):
                _agg_diag_slice("FULL_NORM_BY_SEG", str(arm_id), str(seg_v), "fp_vs_seg", seg_sub)

            w3_norm = norm_onb[(norm_onb["day"] >= 20) & (norm_onb["day"] < 27)]
            _agg_diag_slice("W3_NORM_ALL", str(arm_id), "ALL", "w3_normal_all", w3_norm)
            _agg_diag_slice("W3_NORM_FP", str(arm_id), "ALL", "w3_fp_normal_alarms", w3_norm[w3_norm["alarm"].to_numpy(dtype=bool)])
            _agg_diag_slice("W3_NORM_CTRL", str(arm_id), "ALL", "w3_normal_non_alarm_ctrl", w3_norm[~w3_norm["alarm"].to_numpy(dtype=bool)])
            for seg_v, seg_sub in w3_norm.groupby("segment_tag", sort=False):
                _agg_diag_slice("W3_NORM_BY_SEG", str(arm_id), str(seg_v), "w3_fp_vs_seg", seg_sub)

            # First-tire attribution (critical for CU308 and CU119 missed-first attribution!).
            first_sub = grp_arm[grp_arm["_y"] & grp_arm["_is_first"] & (grp_arm["day"] >= eval_start_day)]
            _agg_diag_slice("FIRST_TIRES_ALL", str(arm_id), "ALL", "first_tires_all", first_sub)
            _agg_diag_slice("FIRST_TIRES_MISSED", str(arm_id), "ALL", "first_tires_missed", first_sub[~first_sub["alarm"].to_numpy(dtype=bool)])
            for seg_v, seg_sub in first_sub.groupby("segment_tag", sort=False):
                _agg_diag_slice("FIRST_TIRES_BY_SEG", str(arm_id), str(seg_v), "first_tires_seg", seg_sub)

    regime_df = blind_state["regime_combined_df"].copy()
    regime_df["machine"] = mc
    return {
        "fold_id": fold_id,
        "machine": mc,
        "metric_rows": metric_rows,
        "coverage_rows": coverage_rows,
        "cf_rows": cf_rows,
        "weak_rows": weak_rows,
        "diag_rows": diag_rows,
        "regime_df": regime_df,
        "failure_rows": failure_rows,
    }


def _build_h_baseline_repro_check_v4(
    machine_df: pd.DataFrame,
    timing_violations: Sequence[str],
    transfer_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, bool]:
    """Verify exact H baselines, the Z G3-to-FPCA baseline, and causal timing before any ranking."""
    exp = transfer_cfg["f4_evaluation"].get("h_repro_expected", {})
    rows: list[dict[str, Any]] = []
    full_h = machine_df[(machine_df["scenario"] == "H") & (machine_df["eval_window"] == "FULL_ONBOARDING")] if not machine_df.empty else pd.DataFrame()
    full_z = machine_df[(machine_df["scenario"] == "Z") & (machine_df["eval_window"] == "FULL_ONBOARDING")] if not machine_df.empty else pd.DataFrame()

    def _extract_integer_metrics(row: Mapping[str, Any], fields: Mapping[str, str]) -> dict[str, int] | None:
        values: dict[str, int] = {}
        for output_key, source_key in fields.items():
            try:
                value = float(row[source_key])
            except (KeyError, TypeError, ValueError):
                return None
            if not math.isfinite(value) or value < 0 or not value.is_integer():
                return None
            values[output_key] = int(value)
        return values

    for mc, exp_mc in exp.get("per_machine_A_rt_r20", {}).items():
        sub = full_h[(full_h["machine"] == str(mc)) & (full_h["policy_id"] == "G1_local_T2") & (full_h["config_id"] == "A_rt_r20") & (full_h["branch_mode"] == "standalone")]
        if len(sub) != 1:
            rows.append({"check": f"H_G1_T2_A_rt_{mc}", "expected": json.dumps(exp_mc), "actual": "missing_or_duplicate", "exact_match": False})
        else:
            r = sub.iloc[0]
            act = _extract_integer_metrics(
                r,
                {"first_hit": "first_hit", "first_tires": "first_tires", "fp": "fp", "scorable": "norm_scorable"},
            )
            match = act is not None and all(int(act[k]) == int(exp_mc[k]) for k in exp_mc)
            rows.append({"check": f"H_G1_T2_A_rt_{mc}", "expected": json.dumps(exp_mc, sort_keys=True), "actual": json.dumps(act, sort_keys=True) if act is not None else "missing_or_nonfinite_metrics", "exact_match": bool(match)})

    for pid_b, cid_b, bm_b, prefix_k, chk_lbl in (
        ("G1_local_T2", "A_rt_r20", "standalone", "A_rt_r20", "H_G1_T2_A_rt_POOLED"),
        ("G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a", "D_temp_pc3_joint", "H_G1_T2_FPCA_plus_A_POOLED"),
    ):
        sub_p = full_h[(full_h["machine"] == "POOLED_DEV") & (full_h["policy_id"] == pid_b) & (full_h["config_id"] == cid_b) & (full_h["branch_mode"] == bm_b)]
        exp_p = {
            "pooled_first_hit": int(exp.get(f"{prefix_k}_pooled_first_hit", 19)),
            "pooled_first_tires": int(exp.get(f"{prefix_k}_pooled_first_tires", 20)),
            "pooled_fp": int(exp.get(f"{prefix_k}_pooled_fp", 5)),
            "pooled_scorable": int(exp.get(f"{prefix_k}_pooled_scorable", 7642)),
        }
        if len(sub_p) != 1:
            rows.append({"check": chk_lbl, "expected": json.dumps(exp_p), "actual": "missing_or_duplicate", "exact_match": False})
        else:
            rp = sub_p.iloc[0]
            act_p = _extract_integer_metrics(
                rp,
                {"pooled_first_hit": "first_hit", "pooled_first_tires": "first_tires", "pooled_fp": "fp", "pooled_scorable": "norm_scorable"},
            )
            match_p = act_p is not None and all(int(act_p[k]) == int(exp_p[k]) for k in exp_p)
            rows.append({"check": chk_lbl, "expected": json.dumps(exp_p, sort_keys=True), "actual": json.dumps(act_p, sort_keys=True) if act_p is not None else "missing_or_nonfinite_metrics", "exact_match": bool(match_p)})

    z_exp = transfer_cfg["f4_evaluation"].get("z_fpca_repro_expected", {})
    expected_z_mcs = {str(m) for m in transfer_cfg["scope"]["dev_machines"]}
    actual_z_mcs = {str(m) for m in z_exp.get("per_machine", {})}
    if actual_z_mcs != expected_z_mcs:
        rows.append(
            {
                "check": "Z_G3_FPCA_expected_machine_coverage",
                "expected": json.dumps(sorted(expected_z_mcs)),
                "actual": json.dumps(sorted(actual_z_mcs)),
                "exact_match": False,
            }
        )
    z_fields = {"first_hit": "first_hit", "first_tires": "first_tires", "fp": "fp", "scorable": "norm_scorable"}
    for mc, exp_mc in z_exp.get("per_machine", {}).items():
        sub = full_z[
            (full_z["machine"] == str(mc))
            & (full_z["policy_id"] == "Z_G3_FPCA_orig")
            & (full_z["config_id"] == "D_temp_pc3_joint")
            & (full_z["branch_mode"] == "g3_fpca_with_a_startup")
        ]
        if len(sub) != 1:
            rows.append(
                {
                    "check": f"Z_G3_FPCA_{mc}",
                    "expected": json.dumps(exp_mc, sort_keys=True),
                    "actual": "missing_or_duplicate",
                    "exact_match": False,
                }
            )
            continue
        r_z = sub.iloc[0]
        act_z = _extract_integer_metrics(r_z, z_fields)
        rows.append(
            {
                "check": f"Z_G3_FPCA_{mc}",
                "expected": json.dumps(exp_mc, sort_keys=True),
                "actual": json.dumps(act_z, sort_keys=True) if act_z is not None else "missing_or_nonfinite_metrics",
                "exact_match": act_z is not None and all(int(act_z[k]) == int(exp_mc[k]) for k in z_fields),
            }
        )

    exp_z_pool = z_exp.get("pooled", {})
    sub_z_pool = full_z[
        (full_z["machine"] == "POOLED_DEV")
        & (full_z["policy_id"] == "Z_G3_FPCA_orig")
        & (full_z["config_id"] == "D_temp_pc3_joint")
        & (full_z["branch_mode"] == "g3_fpca_with_a_startup")
    ]
    if not exp_z_pool or len(sub_z_pool) != 1:
        rows.append(
            {
                "check": "Z_G3_FPCA_POOLED",
                "expected": json.dumps(exp_z_pool, sort_keys=True),
                "actual": "missing_or_duplicate",
                "exact_match": False,
            }
        )
    else:
        rz = sub_z_pool.iloc[0]
        act_z_pool = _extract_integer_metrics(rz, z_fields)
        rows.append(
            {
                "check": "Z_G3_FPCA_POOLED",
                "expected": json.dumps(exp_z_pool, sort_keys=True),
                "actual": json.dumps(act_z_pool, sort_keys=True) if act_z_pool is not None else "missing_or_nonfinite_metrics",
                "exact_match": act_z_pool is not None and all(int(act_z_pool[k]) == int(exp_z_pool[k]) for k in z_fields),
            }
        )

    rows.append(
        {
            "check": "causal_timing_invariants_all_folds",
            "expected": "0 violations",
            "actual": f"{len(timing_violations)} violations",
            "exact_match": bool(len(timing_violations) == 0),
        }
    )
    repro_df = pd.DataFrame(rows)
    all_ok = bool(repro_df["exact_match"].all()) if not repro_df.empty else False
    return repro_df, all_ok


def _evaluate_f4_four_lines_v4(
    machine_df: pd.DataFrame,
    weak_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    sim_stress_ok_by_fold: Mapping[int, bool],
    h_repro_ok: bool,
    transfer_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate the 4 research lines independently and construct reference_2x2 table."""
    f4_cfg = transfer_cfg["f4_evaluation"]
    dev_mcs = [str(m) for m in transfer_cfg["scope"]["dev_machines"]]
    target_fp = float(f4_cfg.get("target_fp_per_1000", 5.0))
    cu109_full_max = int(f4_cfg.get("cu109_full_max_fp", 14))
    cu109_w3_max = int(f4_cfg.get("cu109_w3_max_fp", 3))
    z_min_hit = int(f4_cfg.get("z_min_first_hit", 19))
    min_weeks = int(f4_cfg.get("min_repeat_gain_weeks", 2))

    full_df = machine_df[machine_df["eval_window"] == "FULL_ONBOARDING"] if not machine_df.empty else pd.DataFrame()
    w3_df = machine_df[machine_df["eval_window"] == "W3_Nov21_27"] if not machine_df.empty else pd.DataFrame()
    weekly_df = (
        machine_df[machine_df["eval_window"].isin([w[0] for w in WEEKLY_WINDOWS_V3])]
        if not machine_df.empty else pd.DataFrame()
    )

    def _get_row(df: pd.DataFrame, mc: str, scen: str, pid: str, cid: str, bm: str) -> dict[str, Any] | None:
        required = {"machine", "scenario", "policy_id", "config_id", "branch_mode"}
        if df.empty or not required.issubset(df.columns):
            return None
        sub = df[
            (df["machine"] == mc)
            & (df["scenario"] == scen)
            & (df["policy_id"] == pid)
            & (df["config_id"] == cid)
            & (df["branch_mode"] == bm)
        ]
        return dict(sub.iloc[0]) if len(sub) == 1 else None

    def _finite_count(row: Mapping[str, Any] | None, name: str) -> int | None:
        if row is None or name not in row:
            return None
        try:
            val = float(row[name])
        except (TypeError, ValueError):
            return None
        return int(val) if math.isfinite(val) and val >= 0 and val.is_integer() else None

    def _event_ids_known_empty(row: Mapping[str, Any] | None, name: str) -> bool:
        if row is None or name not in row or pd.isna(row[name]):
            return False
        return len(_parse_event_ids_v3(row[name])) == 0

    def _paired_arm_gate(
        df: pd.DataFrame,
        *,
        candidate: tuple[str, str, str, str],
        baseline: tuple[str, str, str, str],
        machines: Sequence[str] = tuple(dev_mcs),
        lost_id_column: str = "lost_first_event_ids",
    ) -> dict[str, Any]:
        cand_scen, cand_pid, cand_cid, cand_bm = candidate
        base_scen, base_pid, base_cid, base_bm = baseline
        machine_details: dict[str, Any] = {}
        failures: list[str] = []
        for mc in machines:
            c_row = _get_row(df, mc, cand_scen, cand_pid, cand_cid, cand_bm)
            b_row = _get_row(df, mc, base_scen, base_pid, base_cid, base_bm)
            miss: list[str] = []
            if c_row is None:
                miss.append("candidate_missing_or_duplicate")
            if b_row is None:
                miss.append("baseline_missing_or_duplicate")
            if miss:
                machine_details[mc] = {"passed": False, "failures": miss}
                failures.extend(f"{mc}:{v}" for v in miss)
                continue
            c_sc = _finite_count(c_row, "norm_scorable")
            b_sc = _finite_count(b_row, "norm_scorable")
            c_fp = _finite_count(c_row, "fp")
            c_fh = _finite_count(c_row, "first_hit")
            b_fh = _finite_count(b_row, "first_hit")
            c_ft = _finite_count(c_row, "first_tires")
            b_ft = _finite_count(b_row, "first_tires")
            c_total = _finite_count(c_row, "norm_total")
            b_total = _finite_count(b_row, "norm_total")
            c_cycles = _finite_count(c_row, "eval_cycles")
            b_cycles = _finite_count(b_row, "eval_cycles")
            checks = {
                "finite_counts": all(v is not None for v in (c_sc, b_sc, c_fp, c_fh, b_fh, c_ft, b_ft, c_total, b_total, c_cycles, b_cycles)),
                "same_eval_cycles": c_cycles is not None and b_cycles is not None and c_cycles == b_cycles,
                "same_normal_total": c_total is not None and b_total is not None and c_total == b_total,
                "same_first_tire_denominator": c_ft is not None and b_ft is not None and c_ft == b_ft,
                "coverage_non_regressed": c_sc is not None and b_sc is not None and c_sc >= b_sc,
                "first_hit_non_regressed": c_fh is not None and b_fh is not None and c_fh >= b_fh,
                "first_event_ids_preserved": _event_ids_known_empty(c_row, lost_id_column),
                "per_machine_fp_budget": c_fp is not None and c_sc is not None and c_sc > 0 and 1000.0 * c_fp / c_sc <= target_fp,
            }
            if cand_bm == "reference_6arm_g3_fpca_parent" and cand_pid in {
                "Z_G3_T2_delayed_unprotected", "Z_G3_R2_guarded", "Z_R1_R2_combo"
            }:
                state_ok = _parse_bool_flag_v3(c_row.get("r2_shared_state_verified"))
                checks["r2_shared_state_verified"] = state_ok is True
            bad = [name for name, ok in checks.items() if not ok]
            machine_details[mc] = {"passed": not bad, "checks": checks, "failures": bad}
            failures.extend(f"{mc}:{v}" for v in bad)
        return {"passed": not failures and len(machine_details) == len(machines), "machines": machine_details, "failures": failures}

    def _weekly_gain_gate(
        *,
        candidate: tuple[str, str, str, str],
        baseline: tuple[str, str, str, str],
    ) -> dict[str, Any]:
        cand_scen, cand_pid, cand_cid, cand_bm = candidate
        base_scen, base_pid, base_cid, base_bm = baseline
        gains: list[str] = []
        pairs: list[str] = []
        missing: list[str] = []
        for window, _, _ in WEEKLY_WINDOWS_V3:
            c_rows = weekly_df[
                (weekly_df["machine"] == "POOLED_DEV")
                & (weekly_df["scenario"] == cand_scen)
                & (weekly_df["policy_id"] == cand_pid)
                & (weekly_df["config_id"] == cand_cid)
                & (weekly_df["branch_mode"] == cand_bm)
                & (weekly_df["eval_window"] == window)
            ] if not weekly_df.empty else pd.DataFrame()
            b_rows = weekly_df[
                (weekly_df["machine"] == "POOLED_DEV")
                & (weekly_df["scenario"] == base_scen)
                & (weekly_df["policy_id"] == base_pid)
                & (weekly_df["config_id"] == base_cid)
                & (weekly_df["branch_mode"] == base_bm)
                & (weekly_df["eval_window"] == window)
            ] if not weekly_df.empty else pd.DataFrame()
            if len(c_rows) != 1 or len(b_rows) != 1:
                missing.append(window)
                continue
            c = dict(c_rows.iloc[0])
            b = dict(b_rows.iloc[0])
            c_fp, b_fp = _finite_count(c, "fp"), _finite_count(b, "fp")
            c_fh, b_fh = _finite_count(c, "first_hit"), _finite_count(b, "first_hit")
            c_ft, b_ft = _finite_count(c, "first_tires"), _finite_count(b, "first_tires")
            c_sc, b_sc = _finite_count(c, "norm_scorable"), _finite_count(b, "norm_scorable")
            c_tot, b_tot = _finite_count(c, "norm_total"), _finite_count(b, "norm_total")
            c_n, b_n = _finite_count(c, "eval_cycles"), _finite_count(b, "eval_cycles")
            if any(v is None for v in (c_fp, b_fp, c_fh, b_fh, c_ft, b_ft, c_sc, b_sc, c_tot, b_tot, c_n, b_n)):
                missing.append(window)
                continue
            if c_tot != b_tot or c_n != b_n or c_ft != b_ft or c_sc < b_sc:
                missing.append(window)
                continue
            pairs.append(window)
            if c_fh > b_fh or (c_fh == b_fh and c_fp < b_fp):
                gains.append(window)
        return {
            "passed": len(pairs) >= min_weeks and len(gains) >= min_weeks,
            "paired_windows": pairs,
            "gain_windows": gains,
            "missing_or_unpaired_windows": missing,
            "required_gain_windows": min_weeks,
        }

    # Build reference_2x2.csv across fixed 6 Z arms + Z_G3_FPCA_orig + H baselines.
    arm_specs_2x2 = [
        ("H", "G1_local_T2", "A_rt_r20", "standalone", "H_G1_T2_A_rt_r20"),
        ("H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a", "H_G1_T2_FPCA_plus_A"),
        ("Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup", "Z_G3_FPCA_orig"),
        ("Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm", "Z_G3_T2_orig"),
        ("Z", "Z_wait_T2_orig", "A_rt_r20", "reference_6arm", "Z_wait_T2_orig"),
        ("Z", "Z_G3_T2_delayed_unprotected", "A_rt_r20", "reference_6arm", "Z_G3_T2_delayed_unprotected"),
        ("Z", "Z_R1_T2_orig", "A_rt_r20", "reference_6arm", "Z_R1_T2_orig"),
        ("Z", "Z_G3_R2_guarded", "A_rt_r20", "reference_6arm", "Z_G3_R2_guarded"),
        ("Z", "Z_R1_R2_combo", "A_rt_r20", "reference_6arm", "Z_R1_R2_combo"),
        ("Z", "Z_G3_T2_orig", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_G3_T2_orig_G3_FPCA_parent"),
        ("Z", "Z_wait_T2_orig", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_wait_T2_orig_G3_FPCA_parent"),
        ("Z", "Z_G3_T2_delayed_unprotected", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_G3_T2_delayed_unprotected_G3_FPCA_parent"),
        ("Z", "Z_R1_T2_orig", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_R1_T2_orig_G3_FPCA_parent"),
        ("Z", "Z_G3_R2_guarded", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_G3_R2_guarded_G3_FPCA_parent"),
        ("Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent", "Z_R1_R2_combo_G3_FPCA_parent"),
    ]
    base_z_orig = _get_row(full_df, "POOLED_DEV", "Z", "Z_G3_T2_orig", "A_rt_r20", "reference_6arm")
    base_z_fpca = _get_row(full_df, "POOLED_DEV", "Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup")

    ref_2x2_rows: list[dict[str, Any]] = []
    z_arm_audits: dict[str, dict[str, Any]] = {}

    for scen_a, pid_a, cid_a, bm_a, label_a in arm_specs_2x2:
        p_row = _get_row(full_df, "POOLED_DEV", scen_a, pid_a, cid_a, bm_a)
        if p_row is None:
            missing_row = {
                "arm_id": label_a,
                "scenario": scen_a,
                "policy_id": pid_a,
                "config_id": cid_a,
                "branch_mode": bm_a,
                "pooled_first_hit": np.nan,
                "pooled_first_tires": np.nan,
                "pooled_fp": np.nan,
                "pooled_scorable": np.nan,
                "pooled_fp_per_1000": np.nan,
                "cu109_fp": np.nan,
                "cu109_scorable": np.nan,
                "cu109_fp_per_1000": np.nan,
                "cu109_w3_fp": np.nan,
                "cu109_w3_scorable": np.nan,
                "cu109_w3_fp_per_1000": np.nan,
                "cu119_first_hit": np.nan,
                "cu119_fp": np.nan,
                "cu308_first_hit": np.nan,
                "cu308_fp": np.nan,
                "diagnostic_only": bm_a == "reference_6arm" or label_a == "Z_G3_FPCA_orig",
                "every_machine_le_5pm": False,
                "coverage_non_regressed": False,
                "cu308_specified_first_tire_restored": False if bm_a == "reference_6arm_g3_fpca_parent" else np.nan,
                "all_z_gates_passed": False,
                "veto_reasons": "missing_pooled_summary",
            }
            ref_2x2_rows.append(missing_row)
            if label_a.endswith("_G3_FPCA_parent"):
                z_arm_audits[label_a] = missing_row
            continue
        mc_rows = {mc: _get_row(full_df, mc, scen_a, pid_a, cid_a, bm_a) for mc in dev_mcs}
        cu109_f = mc_rows.get("CU109")
        cu119_f = mc_rows.get("CU119")
        cu308_f = mc_rows.get("CU308")
        cu109_w3 = _get_row(w3_df, "CU109", scen_a, pid_a, cid_a, bm_a)
        get_count = lambda row, key: _finite_count(row, key) if row is not None else None
        cu109_fp = get_count(cu109_f, "fp")
        cu109_sc = get_count(cu109_f, "norm_scorable")
        w3_fp = get_count(cu109_w3, "fp")
        w3_sc = get_count(cu109_w3, "norm_scorable")
        cu119_fh = get_count(cu119_f, "first_hit")
        cu119_fp = get_count(cu119_f, "fp")
        cu308_fh = get_count(cu308_f, "first_hit")
        cu308_fp = get_count(cu308_f, "fp")

        diagnostic_only = bm_a == "reference_6arm" or label_a == "Z_G3_FPCA_orig"
        veto: list[str] = []
        parent_gate: dict[str, Any] = {"passed": False, "failures": ["diagnostic_only_or_non_candidate"]}
        h_gate: dict[str, Any] = {"passed": False, "failures": ["diagnostic_only_or_non_candidate"]}
        weekly_gate: dict[str, Any] = {"passed": False, "gain_windows": [], "missing_or_unpaired_windows": []}
        cu308_rescue_ok: bool | None = None
        if not diagnostic_only:
            candidate = (scen_a, pid_a, cid_a, bm_a)
            fpca_baseline = ("Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup")
            h_a_baseline = ("H", "G1_local_T2", "A_rt_r20", "standalone")
            parent_gate = _paired_arm_gate(
                full_df,
                candidate=candidate,
                baseline=fpca_baseline,
                lost_id_column="lost_first_event_ids_vs_Z_G3_FPCA_orig",
            )
            h_gate = _paired_arm_gate(
                full_df,
                candidate=candidate,
                baseline=h_a_baseline,
                lost_id_column="lost_first_event_ids",
            )
            weekly_gate = _weekly_gain_gate(candidate=candidate, baseline=fpca_baseline)
            cu308_base = _get_row(full_df, "CU308", *fpca_baseline)
            cu308_gain_ids = _parse_event_ids_v3(
                cu308_f.get("gained_first_event_ids_vs_Z_G3_FPCA_orig") if cu308_f is not None else None
            )
            cu308_rescue_ok = bool(
                cu308_f is not None
                and cu308_base is not None
                and get_count(cu308_base, "first_hit") == 5
                and cu308_fh is not None
                and cu308_fh >= 6
                and len(cu308_gain_ids) >= 1
            )
            if not h_repro_ok:
                veto.append("exact_H_and_Z_baseline_reproduction_failed")
            if get_count(p_row, "first_hit") is None or int(p_row["first_hit"]) < z_min_hit:
                veto.append("pooled_first_hit_below_19_or_missing")
            if not parent_gate["passed"]:
                veto.append("paired_per_machine_Z_FPCA_parent_gate_failed")
            if not h_gate["passed"]:
                veto.append("H_matched_event_or_per_machine_gate_failed")
            if not weekly_gate["passed"]:
                veto.append("fewer_than_two_paired_weekly_gains_vs_Z_FPCA_parent")
            if not cu308_rescue_ok:
                veto.append("CU308_missed_FPCA_parent_first_tire_not_restored")
            if cu109_fp is None or cu109_fp > cu109_full_max:
                veto.append("CU109_full_fp_missing_or_above_14")
            if w3_fp is None or w3_fp > cu109_w3_max:
                veto.append("CU109_W3_fp_missing_or_above_3")

        pooled_first_hit = get_count(p_row, "first_hit")
        pooled_first_tires = get_count(p_row, "first_tires")
        pooled_fp = get_count(p_row, "fp")
        pooled_scorable = get_count(p_row, "norm_scorable")
        base_orig_fp = get_count(base_z_orig, "fp")
        base_fpca_fp = get_count(base_z_fpca, "fp")
        delta_fp_vs_orig = pooled_fp - base_orig_fp if pooled_fp is not None and base_orig_fp is not None else float("nan")
        delta_fp_vs_fpca = pooled_fp - base_fpca_fp if pooled_fp is not None and base_fpca_fp is not None else float("nan")
        every_mc_5pm = bool(parent_gate.get("passed", False)) if not diagnostic_only else False
        cov_vs_fpca_ok = bool(parent_gate.get("passed", False)) if not diagnostic_only else False
        passed_z_gates = bool(not veto and not diagnostic_only)

        row_2x2 = {
            "arm_id": label_a,
            "scenario": scen_a,
            "policy_id": pid_a,
            "config_id": cid_a,
            "branch_mode": bm_a,
            "pooled_first_hit": pooled_first_hit,
            "pooled_first_tires": pooled_first_tires,
            "pooled_fp": pooled_fp,
            "pooled_scorable": pooled_scorable,
            "pooled_fp_per_1000": float(p_row["fp_per_1000"]) if pd.notna(p_row.get("fp_per_1000")) else float("nan"),
            "boot_fp_ci_lo_per_1000": p_row.get("boot_fp_ci_lo_per_1000", float("nan")),
            "boot_fp_ci_hi_per_1000": p_row.get("boot_fp_ci_hi_per_1000", float("nan")),
            "cu109_fp": cu109_fp if cu109_fp is not None else np.nan,
            "cu109_scorable": cu109_sc if cu109_sc is not None else np.nan,
            "cu109_fp_per_1000": float(cu109_f["fp_per_1000"]) if cu109_f else float("nan"),
            "cu109_w3_fp": w3_fp if w3_fp is not None else np.nan,
            "cu109_w3_scorable": w3_sc if w3_sc is not None else np.nan,
            "cu109_w3_fp_per_1000": float(cu109_w3["fp_per_1000"]) if cu109_w3 else float("nan"),
            "cu119_first_hit": cu119_fh if cu119_fh is not None else np.nan,
            "cu119_fp": cu119_fp if cu119_fp is not None else np.nan,
            "cu308_first_hit": cu308_fh if cu308_fh is not None else np.nan,
            "cu308_fp": cu308_fp if cu308_fp is not None else np.nan,
            "lost_vs_H_matched_n": sum(
                len(_parse_event_ids_v3(r.get("lost_first_event_ids", ""))) for r in mc_rows.values() if r is not None
            ) if scen_a == "Z" else np.nan,
            "delta_fp_vs_Z_G3_T2_orig": delta_fp_vs_orig,
            "delta_fp_vs_Z_G3_FPCA_orig": delta_fp_vs_fpca,
            "every_machine_le_5pm": every_mc_5pm,
            "cu109_full_le_14": cu109_fp is not None and cu109_fp <= cu109_full_max,
            "cu109_w3_le_3": w3_fp is not None and w3_fp <= cu109_w3_max,
            "coverage_non_regressed": cov_vs_fpca_ok,
            "diagnostic_only": diagnostic_only,
            "paired_gate_vs_Z_G3_FPCA_orig": json.dumps(parent_gate, ensure_ascii=False, sort_keys=True),
            "paired_gate_vs_H_A": json.dumps(h_gate, ensure_ascii=False, sort_keys=True),
            "weekly_gain_gate_vs_Z_G3_FPCA_orig": json.dumps(weekly_gate, ensure_ascii=False, sort_keys=True),
            "cu308_specified_first_tire_restored": cu308_rescue_ok,
            "all_z_gates_passed": passed_z_gates,
            "veto_reasons": "; ".join(veto),
        }
        ref_2x2_rows.append(row_2x2)
        if label_a.endswith("_G3_FPCA_parent"):
            z_arm_audits[label_a] = row_2x2
        elif not diagnostic_only:
            z_arm_audits[label_a] = row_2x2

    ref_2x2_df = pd.DataFrame(ref_2x2_rows)

    # ---- Line 1: H_adaptation ----
    h_guard_p = _get_row(full_df, "POOLED_DEV", "H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a_guarded")
    h_base_p = _get_row(full_df, "POOLED_DEV", "H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a")
    h_verdict: dict[str, Any] = {
        "line_id": "H_adaptation",
        "retained_baseline": "G1_local_T2+D_temp_pc3_joint",
        "frozen_candidate_id": "NONE",
        "conclusion_level": "保留旧版并列未解",
        "passed_all_gates": False,
        "veto_reasons": [] if h_repro_ok else ["h_repro_failed_ranking_stopped"],
        "details": h_base_p or {},
    }
    if h_repro_ok and h_guard_p is not None and h_base_p is not None:
        h_candidate = ("H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a_guarded")
        h_baseline = ("H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a")
        h_pair_gate = _paired_arm_gate(full_df, candidate=h_candidate, baseline=h_baseline)
        h_week_gate = _weekly_gain_gate(candidate=h_candidate, baseline=h_baseline)
        h_verdict["details"] = {
            "candidate": h_guard_p,
            "baseline": h_base_p,
            "paired_gate": h_pair_gate,
            "weekly_gain_gate": h_week_gate,
        }
        if h_pair_gate["passed"] and h_week_gate["passed"]:
            h_verdict["conclusion_level"] = "允许替换"
            h_verdict["frozen_candidate_id"] = "G1_local_T2+D_temp_pc3_joint_guarded"
            h_verdict["passed_all_gates"] = True
        else:
            h_verdict["veto_reasons"] = [
                "paired_per_machine_budget_coverage_event_or_weekly_gate_failed"
            ]

    # ---- Line 2: Z_onboarding ----
    z_passing = [v for v in z_arm_audits.values() if bool(v["all_z_gates_passed"])]
    z_passing.sort(key=lambda r: (-int(r["pooled_first_hit"]), int(r["pooled_fp"]), -int(r["pooled_scorable"])))
    if not h_repro_ok:
        z_verdict = {
            "line_id": "Z_onboarding",
            "retained_baseline": "Z_G3_FPCA_orig",
            "frozen_candidate_id": "NONE",
            "conclusion_level": "保留旧版并列未解",
            "passed_all_gates": False,
            "veto_reasons": ["h_repro_failed_ranking_stopped"],
            "details": z_arm_audits.get("Z_R1_R2_combo_G3_FPCA_parent", {}),
        }
    elif z_passing:
        best_z = z_passing[0]
        z_verdict = {
            "line_id": "Z_onboarding",
            "retained_baseline": "Z_G3_FPCA_orig",
            "frozen_candidate_id": str(best_z["arm_id"]),
            "conclusion_level": "问题解决",
            "passed_all_gates": True,
            "veto_reasons": [],
            "details": best_z,
        }
    else:
        combo = z_arm_audits.get("Z_R1_R2_combo_G3_FPCA_parent", {})
        orig_fp = int(base_z_orig["fp"]) if base_z_orig else 999999
        fpca_fp = int(base_z_fpca["fp"]) if base_z_fpca else 999999
        improved = bool(combo) and (int(combo.get("pooled_fp", 999999)) < min(orig_fp, fpca_fp)) and int(combo.get("pooled_first_hit", 0)) >= int(base_z_fpca.get("first_hit", 0) if base_z_fpca else 0)
        z_verdict = {
            "line_id": "Z_onboarding",
            "retained_baseline": "Z_G3_FPCA_orig",
            "frozen_candidate_id": "NONE",
            "conclusion_level": "部分改善" if improved else "保留旧版并列未解",
            "passed_all_gates": False,
            "veto_reasons": [str(combo.get("veto_reasons", "z_hard_gates_not_met"))] if combo else ["missing_z_arms"],
            "details": combo,
        }

    # ---- Line 3: regime_switching ----
    all_sim_passed = bool(sim_stress_ok_by_fold) and all(sim_stress_ok_by_fold.values())
    obs_rows = regime_df[~regime_df["is_simulated"].astype(bool)] if not regime_df.empty else pd.DataFrame()
    obs_ok = (
        (not obs_rows.empty)
        and int(obs_rows["swallowed_leak_alarms"].sum()) == 0
        and int(obs_rows["snapshot_contaminations"].sum()) == 0
        and bool(obs_rows["passed"].all())
    )
    h_guard_a = _get_row(full_df, "POOLED_DEV", "H", "G1_local_T2", "A_rt_r20", "guarded_observed")
    h_base_a = _get_row(full_df, "POOLED_DEV", "H", "G1_local_T2", "A_rt_r20", "standalone")
    guard_non_regress = bool(
        h_guard_a is not None and h_base_a is not None
        and int(h_guard_a["first_hit"]) >= int(h_base_a["first_hit"])
        and int(h_guard_a["fp"]) <= int(h_base_a["fp"])
        and int(h_guard_a["norm_scorable"]) >= int(h_base_a["norm_scorable"])
    )
    if not h_repro_ok:
        reg_lvl, reg_freeze, reg_veto = "保留旧版并列未解", "NONE", ["h_repro_failed_ranking_stopped"]
    elif all_sim_passed and obs_ok:
        reg_lvl = "部分改善"
        reg_freeze = "NONE"
        reg_veto = ["real_shift_calendar_unverified_controlled_stress_passed_pending_CU410_recheck"]
        if not guard_non_regress:
            reg_veto.append("observed_guarded_unlabeled_freeze_changed_H_metrics_due_to_missing_recipe_calendar")
    else:
        reg_lvl, reg_freeze = "保留旧版并列未解", "NONE"
        reg_veto = ["controlled_stress_or_observed_invariant_failed"]
    reg_verdict = {
        "line_id": "regime_switching",
        "retained_baseline": "none_unverified_shift_calendar",
        "frozen_candidate_id": reg_freeze,
        "conclusion_level": reg_lvl,
        "passed_all_gates": False,
        "veto_reasons": reg_veto,
        "details": {
            "all_simulated_stress_passed": all_sim_passed,
            "observed_zero_swallow_zero_contam": obs_ok,
            "real_shift_calendar_verified": False,
            "observed_guarded_h_non_regressive": guard_non_regress,
        },
    }

    # ---- Line 4: weak_leak_p4a_tp ----
    def _pool_weak(arm_n: str) -> dict[str, Any]:
        sub = weak_df[(weak_df["arm_id"] == arm_n) & (weak_df["machine"].isin(dev_mcs))] if not weak_df.empty else pd.DataFrame()
        if sub.empty:
            return {}
        fh = int(sub["first_hit"].sum())
        ft = int(sub["first_tires"].sum())
        fp = int(sub["fp"].sum())
        sc = int(sub["norm_scorable"].sum())
        fp_rate = round(1000.0 * fp / float(sc), 4) if sc > 0 else float("nan")
        every_5 = all(math.isfinite(float(r["fp_per_1000"])) and float(r["fp_per_1000"]) <= target_fp for _, r in sub.iterrows())
        stop_any = bool(sub["physical_stop_triggered"].astype(bool).any())
        rescued_sum = int(sub["rescued_missed_h_first_n"].sum())
        subseq_only_any = bool(sub["cluster_only_subseq_valid"].astype(bool).any())
        return {
            "arm_id": arm_n,
            "pooled_first_hit": fh,
            "pooled_first_tires": ft,
            "pooled_fp": fp,
            "pooled_scorable": sc,
            "pooled_fp_per_1000": fp_rate,
            "every_machine_le_5pm": every_5,
            "physical_stop_triggered": stop_any,
            "rescued_missed_h_first_n": rescued_sum,
            "cluster_only_subseq_valid": subseq_only_any,
        }

    w_ctrl_p = _pool_weak("W_ctrl_orig")
    w_tp_p = _pool_weak("W_tp_only")
    w_mrg_p = _pool_weak("W_merged_joint")
    w_boff_p = _pool_weak("W_branch_off_same_thr")
    w_lag_p = _pool_weak("W_causal_lag_neg_ctrl")

    def _metric_spec(scen: str, pid: str, bmode: str) -> tuple[str, str, str, str] | None:
        if full_df.empty:
            return None
        sub = full_df[
            (full_df["scenario"] == scen)
            & (full_df["policy_id"] == pid)
            & (full_df["branch_mode"] == bmode)
        ]
        configs = sorted(str(v) for v in sub["config_id"].dropna().unique())
        return (scen, pid, configs[0], bmode) if len(configs) == 1 else None

    weak_h_candidate = _metric_spec("H", "W_merged_joint", "weak_5way_W_merged_joint")
    weak_h_control = _metric_spec("H", "W_ctrl_orig", "weak_5way_W_ctrl_orig")
    weak_h_parent = ("H", "G1_local_T2", "D_temp_pc3_joint", "fpca_plus_a")
    weak_h_pair = (
        _paired_arm_gate(
            full_df,
            candidate=weak_h_candidate,
            baseline=weak_h_control,
            lost_id_column="lost_first_event_ids_vs_W_ctrl_orig",
        )
        if weak_h_candidate is not None and weak_h_control is not None
        else {"passed": False, "failures": ["H_candidate_or_control_missing"], "machines": {}}
    )
    weak_h_parent_pair = (
        _paired_arm_gate(full_df, candidate=weak_h_candidate, baseline=weak_h_parent)
        if weak_h_candidate is not None
        else {"passed": False, "failures": ["H_candidate_missing"], "machines": {}}
    )
    weak_h_weekly = (
        _weekly_gain_gate(candidate=weak_h_candidate, baseline=weak_h_control)
        if weak_h_candidate is not None and weak_h_control is not None
        else {"passed": False, "gain_windows": [], "missing_or_unpaired_windows": ["candidate_or_control_missing"]}
    )
    w_veto: list[str] = []
    if not h_repro_ok:
        w_veto.append("exact_H_and_Z_baseline_reproduction_failed")
    if not w_mrg_p or not w_ctrl_p:
        w_veto.append("missing_weak_leak_results")
    if bool(w_mrg_p.get("physical_stop_triggered", False)):
        w_veto.append("physical_counterexample_inseparable_stop_triggered")
    if bool(w_mrg_p.get("cluster_only_subseq_valid", False)):
        w_veto.append("cluster_only_subseq_tires_valid_not_first_tire")
    if not weak_h_pair.get("passed", False):
        w_veto.append("paired_H_control_per_machine_gate_failed")
    if not weak_h_parent_pair.get("passed", False):
        w_veto.append("H_baseline_event_or_per_machine_gate_failed")
    if not weak_h_weekly.get("passed", False):
        w_veto.append("fewer_than_two_paired_weekly_gains_vs_H_control")

    z_overlay_gates: dict[str, Any] = {}
    for arm_id, parent_spec in (
        ("Z_R1_R2_plus_TP", ("Z", "Z_R1_R2_combo", "D_temp_pc3_joint", "reference_6arm_g3_fpca_parent")),
        ("Z_G3_FPCA_plus_TP", ("Z", "Z_G3_FPCA_orig", "D_temp_pc3_joint", "g3_fpca_with_a_startup")),
    ):
        mode = f"weak_z_overlay_{arm_id}"
        candidate_spec = _metric_spec("Z", arm_id, mode)
        paired = (
            _paired_arm_gate(full_df, candidate=candidate_spec, baseline=parent_spec)
            if candidate_spec is not None
            else {"passed": False, "failures": ["overlay_candidate_missing"], "machines": {}}
        )
        weekly = (
            _weekly_gain_gate(candidate=candidate_spec, baseline=parent_spec)
            if candidate_spec is not None
            else {"passed": False, "gain_windows": [], "missing_or_unpaired_windows": ["overlay_candidate_missing"]}
        )
        diag_rows = (
            weak_df[(weak_df["scenario"] == "Z") & (weak_df["arm_id"] == arm_id)]
            if not weak_df.empty and {"scenario", "arm_id"}.issubset(weak_df.columns)
            else pd.DataFrame()
        )
        availability: dict[str, Any] = {"passed": False, "failures": ["missing_TP_availability_rows"]}
        if len(diag_rows) == len(dev_mcs) and set(diag_rows["machine"].astype(str)) == set(dev_mcs):
            per_mc: dict[str, Any] = {}
            for _, drow in diag_rows.iterrows():
                mc = str(drow["machine"])
                active_n = _finite_count(drow.to_dict(), "tp_overlay_scorable_cycle_n")
                local_ready = _parse_bool_flag_v3(drow.get("joint_local_cal_ready"))
                reason = str(drow.get("unavailable_reason", "")).strip()
                passed = active_n is not None and active_n > 0 and local_ready is True and not reason
                per_mc[mc] = {"passed": passed, "tp_overlay_scorable_cycle_n": active_n, "joint_local_cal_ready": local_ready, "unavailable_reason": reason}
            availability = {"passed": all(v["passed"] for v in per_mc.values()), "machines": per_mc}
        z_overlay_gates[arm_id] = {
            "parent_spec": parent_spec,
            "candidate_spec": candidate_spec,
            "paired_per_machine_parent_gate": paired,
            "weekly_gain_gate": weekly,
            "TP_availability_gate": availability,
            "eligible_for_ranking": bool(paired.get("passed") and weekly.get("passed") and availability.get("passed")),
        }

    rep_gain_wks = len(weak_h_weekly.get("gain_windows", []))
    pass_w = bool(
        h_repro_ok
        and not w_veto
        and weak_h_pair.get("passed")
        and weak_h_parent_pair.get("passed")
        and weak_h_weekly.get("passed")
        and w_mrg_p
    )
    freeze_w = "W_merged_joint" if pass_w else "NONE"
    lvl_w = "允许替换" if pass_w else "保留旧版并列未解"
    weak_verdict = {
        "line_id": "weak_leak_p4a_tp",
        "retained_baseline": "G1_local_T2+D_temp_pc3_joint",
        "frozen_candidate_id": freeze_w,
        "conclusion_level": lvl_w,
        "passed_all_gates": pass_w,
        "veto_reasons": w_veto,
        "details": {
            "W_ctrl_orig": w_ctrl_p,
            "W_tp_only": w_tp_p,
            "W_merged_joint": w_mrg_p,
            "W_branch_off_same_thr": w_boff_p,
            "W_causal_lag_neg_ctrl": w_lag_p,
            "repeated_gain_weeks": rep_gain_wks,
            "H_merged_vs_control_gate": weak_h_pair,
            "H_merged_vs_FPCA_parent_gate": weak_h_parent_pair,
            "H_weekly_gain_gate": weak_h_weekly,
            "Z_overlay_gates": z_overlay_gates,
        },
    }

    line_verdicts = {
        "H_adaptation": h_verdict,
        "Z_onboarding": z_verdict,
        "regime_switching": reg_verdict,
        "weak_leak_p4a_tp": weak_verdict,
    }
    return ref_2x2_df, line_verdicts


def _resolve_v4_run_dir(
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
    cfg_run_id = str(transfer_cfg.get("f4_evaluation", {}).get("run_id", "default_v4")).strip() or "default_v4"
    return base_dir / cfg_run_id


def run_dev_replay_v4(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run formal 3-machine v4 dev replay with strict save-before-join and independent 4-line evaluation."""
    t_wall0 = time.perf_counter()
    dev_machines = [str(m).strip().upper() for m in transfer_cfg["scope"]["dev_machines"]]
    assert_v4_dev_scope_allowed(dev_machines, transfer_cfg)
    seed = int(transfer_cfg.get("seed", 42))

    run_dir = _resolve_v4_run_dir(root, transfer_cfg, output_dir=output_dir, run_id=run_id)
    out_cfg = transfer_cfg["outputs"]
    ckpt_root = run_dir / str(out_cfg.get("checkpoints_subdir", "checkpoints"))
    pred_root = run_dir / str(out_cfg.get("predictions_subdir", "predictions"))
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pred_root.mkdir(parents=True, exist_ok=True)
    cfg_snap_dir = _copy_config_snapshot_v4(root, run_dir, transfer_cfg)

    # Load authorized dev telemetries and strip truth labels strictly upfront into LabelStoreV3.
    blind_by_mc: dict[str, MachineTelemetry] = {}
    labels_by_mc: dict[str, LabelStoreV3] = {}
    for mc in dev_machines:
        raw_tel = load_dev_telemetry_v3(mc, root, transfer_cfg, core_cfg)
        b_tel, l_store = split_telemetry_and_labels_v3(raw_tel, mc, core_cfg)
        blind_by_mc[mc] = b_tel
        labels_by_mc[mc] = l_store
        del raw_tel
    gc.collect()

    fp_info = compute_replay_fingerprint_v4(
        root, transfer_cfg, core_cfg, blind_tel_by_machine=blind_by_mc, seed=seed
    )
    fp_sha = str(fp_info["fingerprint_sha256"])
    bcd_mods = load_v4_bcd_modules(transfer_cfg)

    folds = [
        F1FoldSpec(
            fold_id=int(f["fold_id"]),
            source_machines=tuple(str(s) for s in f["source_machines"]),
            target_machine=str(f["target_machine"]),
        )
        for f in transfer_cfg["f1_splits"]["outer_folds"]
    ]

    all_metrics: list[dict[str, Any]] = []
    all_cov: list[dict[str, Any]] = []
    all_cf: list[dict[str, Any]] = []
    all_weak: list[dict[str, Any]] = []
    all_diag: list[dict[str, Any]] = []
    all_fail: list[dict[str, Any]] = []
    paired_attr_parts: list[pd.DataFrame] = []
    regime_parts: list[pd.DataFrame] = []
    sim_stress_ok_by_fold: dict[int, bool] = {}
    all_timing_violations: list[str] = []
    all_pred_hashes: dict[str, str] = {}
    pred_parquet_paths: list[str] = []
    resumed_folds: list[int] = []

    compat_cfg = _cfg_with_f3_compat(transfer_cfg)

    for fold in folds:
        f_tag = f"fold_{fold.fold_id}_{fold.target_machine}"
        ckpt_dir = ckpt_root / f_tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        blind_done = ckpt_dir / "blind_done.json"
        blind_pkl = ckpt_dir / "blind_state.pkl"
        eval_done = ckpt_dir / "eval_done.json"
        eval_pkl = ckpt_dir / "eval_state.pkl"
        pred_pq = pred_root / f"{f_tag}_predictions_before_labels.parquet"
        label_digest = _hash_label_store(labels_by_mc[fold.target_machine])

        blind_ok = False
        blind_state: dict[str, Any] | None = None
        if resume:
            meta_b = _read_json_safe(blind_done)
            if (
                meta_b is not None
                and str(meta_b.get("fingerprint_sha256", "")) == fp_sha
                and bool(meta_b.get("blind_complete", False))
                and blind_pkl.exists()
                and pred_pq.exists()
            ):
                with blind_pkl.open("rb") as fh:
                    blind_state = pickle.load(fh)
                blind_ok = True
                LOGGER.info("[%s] Resumed label-blind checkpoint", f_tag)

        if not blind_ok or blind_state is None:
            blind_state = _run_fold_label_blind_v4(
                fold, blind_by_mc, core_cfg, transfer_cfg, bcd_mods, seed=seed
            )
            _atomic_to_parquet(blind_state["pred_parquet_df"], pred_pq)
            blind_save = dict(blind_state)
            blind_save.pop("pred_parquet_df", None)
            _atomic_write_pickle(blind_save, blind_pkl)
            _atomic_write_text(
                blind_done,
                json.dumps(
                    {
                        "fold_id": int(fold.fold_id),
                        "fingerprint_sha256": fp_sha,
                        "blind_complete": True,
                        "pred_parquet": str(pred_pq),
                        "prediction_hashes": blind_state["prediction_hashes"],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
            blind_state = blind_save

        pred_parquet_paths.append(str(pred_pq))
        all_timing_violations.extend(blind_state.get("timing_violations", []))
        all_pred_hashes.update(blind_state.get("prediction_hashes", {}))
        sim_stress_ok_by_fold[int(fold.fold_id)] = bool(blind_state.get("sim_stress_all_passed", False))
        p_attr = blind_state.get("paired_attr_df")
        if isinstance(p_attr, pd.DataFrame) and not p_attr.empty:
            paired_attr_parts.append(p_attr)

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
                LOGGER.info("[%s] Resumed post-hoc evaluation checkpoint", f_tag)

        if not eval_ok or eval_state is None:
            eval_state = _evaluate_fold_posthoc_v4(
                blind_state, labels_by_mc[fold.target_machine], transfer_cfg, bcd_mods, seed=seed
            )
            _atomic_write_pickle(eval_state, eval_pkl)
            _atomic_write_text(
                eval_done,
                json.dumps(
                    {
                        "fold_id": int(fold.fold_id),
                        "fingerprint_sha256": fp_sha,
                        "label_digest": label_digest,
                        "eval_complete": True,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )

        all_metrics.extend(eval_state["metric_rows"])
        all_cov.extend(eval_state["coverage_rows"])
        all_cf.extend(eval_state["cf_rows"])
        all_weak.extend(eval_state["weak_rows"])
        all_diag.extend(eval_state["diag_rows"])
        all_fail.extend(eval_state["failure_rows"])
        reg_f = eval_state.get("regime_df")
        if isinstance(reg_f, pd.DataFrame) and not reg_f.empty:
            regime_parts.append(reg_f)
        del blind_state, eval_state
        gc.collect()

    # Pool dev machine metrics across authorized dev machines.
    pool_groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in all_metrics:
        if str(row.get("machine", "")) in dev_machines:
            k_p = (
                str(row.get("scenario", "")),
                str(row.get("policy_id", "")),
                str(row.get("config_id", "")),
                str(row.get("branch_mode", "")),
                str(row.get("eval_window", "")),
            )
            pool_groups.setdefault(k_p, []).append(row)
    for grp in pool_groups.values():
        p_row = _pool_machine_summary_rows_v3(grp, compat_cfg, label="POOLED_DEV")
        all_metrics.append(p_row)

    machine_df = pd.DataFrame(all_metrics)
    paired_attr_df = pd.concat(paired_attr_parts, ignore_index=True) if paired_attr_parts else pd.DataFrame(columns=("fold_id", "scenario", "arm_id") + PAIRED_ATTRIBUTION_COLUMNS_V4)
    cu109_diag_df = pd.DataFrame(all_diag)
    cf_df = pd.DataFrame(all_cf)
    weak_df = pd.DataFrame(all_weak)
    regime_df = pd.concat(regime_parts, ignore_index=True) if regime_parts else pd.DataFrame(columns=("fold_id", "anon_machine_key", "machine") + REGIME_STRESS_COLUMNS_V4)
    coverage_df = pd.DataFrame(all_cov)
    failure_df = pd.DataFrame(all_fail)

    h_repro_df, h_repro_ok = _build_h_baseline_repro_check_v4(machine_df, all_timing_violations, transfer_cfg)
    z_fpca_repro_rows = h_repro_df[h_repro_df["check"].astype(str).str.startswith("Z_G3_FPCA_")]
    z_fpca_repro_ok = bool(len(z_fpca_repro_rows) == len(transfer_cfg["scope"]["dev_machines"]) + 1 and z_fpca_repro_rows["exact_match"].all())
    ref_2x2_df, line_verdicts = _evaluate_f4_four_lines_v4(
        machine_df, weak_df, regime_df, sim_stress_ok_by_fold, h_repro_ok, transfer_cfg
    )

    for line_id, vd in line_verdicts.items():
        if str(vd["frozen_candidate_id"]) == "NONE":
            failure_df = pd.concat(
                [
                    failure_df,
                    pd.DataFrame(
                        [
                            {
                                "fold_id": 0,
                                "machine": "POOLED_DEV",
                                "scenario": line_id,
                                "line": line_id,
                                "item_id": f"{line_id}_not_frozen",
                                "failure_category": str(vd["conclusion_level"]),
                                "count": int(len(vd.get("veto_reasons", []))),
                                "detail": "; ".join(str(x) for x in vd.get("veto_reasons", [])),
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    _atomic_to_csv(paired_attr_df, run_dir / "paired_attribution.csv")
    _atomic_to_csv(machine_df, run_dir / "machine_metrics.csv")
    _atomic_to_csv(cu109_diag_df, run_dir / "cu109_diag_w3.csv")
    _atomic_to_csv(cf_df, run_dir / "counterfactual_windows.csv")
    _atomic_to_csv(ref_2x2_df, run_dir / "reference_2x2.csv")
    _atomic_to_csv(weak_df, run_dir / "weak_leak_p4a_tp.csv")
    _atomic_to_csv(regime_df, run_dir / "regime_stress.csv")
    _atomic_to_csv(coverage_df, run_dir / "coverage.csv")
    _atomic_to_csv(failure_df, run_dir / "failure_cases.csv")
    _atomic_to_csv(h_repro_df, run_dir / "h_repro_check.csv")

    replay_manifest = {
        "mode": "replay_dev",
        "interface_version_v4": INTERFACE_VERSION_V4,
        "interface_version_v3": INTERFACE_VERSION_V3,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "configs_snapshot_dir": cfg_snap_dir,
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
        "prediction_sha256_count": len(all_pred_hashes),
        "prediction_sha256": all_pred_hashes,
        "h_repro_ok": bool(h_repro_ok),
        "z_fpca_repro_ok": z_fpca_repro_ok,
        "exact_baseline_repro_ok": bool(h_repro_ok),
        "ranking_stopped": not bool(h_repro_ok),
        "h_repro_rows": h_repro_df.to_dict(orient="records"),
        "line_verdicts": line_verdicts,
        "sim_stress_all_passed_by_fold": sim_stress_ok_by_fold,
        "wall_elapsed_s": round(time.perf_counter() - t_wall0, 3),
    }
    _atomic_write_text(
        run_dir / "replay_manifest.json",
        json.dumps(replay_manifest, indent=2, ensure_ascii=False, default=str),
    )

    return {
        "mode": "replay_dev",
        "run_dir": str(run_dir),
        "machine_metrics": machine_df,
        "cu109_diag_w3": cu109_diag_df,
        "counterfactual_windows": cf_df,
        "reference_2x2": ref_2x2_df,
        "weak_leak_p4a_tp": weak_df,
        "regime_stress": regime_df,
        "coverage": coverage_df,
        "failure_cases": failure_df,
        "h_repro_check": h_repro_df,
        "manifest": replay_manifest,
    }


def run_freeze_v4(
    root: Path,
    transfer_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Verify completed dev replay fingerprint, aggregate 4-line verdicts, and write freeze_manifest.json."""
    run_dir = _resolve_v4_run_dir(root, transfer_cfg, output_dir=output_dir, run_id=run_id)
    replay_manifest_path = run_dir / "replay_manifest.json"
    if not replay_manifest_path.exists():
        raise FileNotFoundError(f"Cannot freeze before --replay-dev completes: missing {replay_manifest_path}")
    replay_manifest = json.loads(replay_manifest_path.read_text(encoding="utf-8"))

    dev_machines = [str(m).strip().upper() for m in transfer_cfg["scope"]["dev_machines"]]
    assert_v4_dev_scope_allowed(dev_machines, transfer_cfg)
    blind_by_mc: dict[str, MachineTelemetry] = {}
    for mc in dev_machines:
        raw_tel = load_dev_telemetry_v3(mc, root, transfer_cfg, core_cfg)
        b_tel, _ = split_telemetry_and_labels_v3(raw_tel, mc, core_cfg)
        blind_by_mc[mc] = b_tel
        del raw_tel
    seed = int(transfer_cfg.get("seed", 42))
    cur_fp = compute_replay_fingerprint_v4(
        root, transfer_cfg, core_cfg, blind_tel_by_machine=blind_by_mc, seed=seed
    )
    if str(cur_fp["fingerprint_sha256"]) != str(replay_manifest.get("fingerprint_sha256", "")):
        raise RuntimeError(
            "Workspace/config/input fingerprint changed after --replay-dev; re-run --replay-dev before --freeze"
        )

    req_csvs = (
        "paired_attribution.csv",
        "machine_metrics.csv",
        "cu109_diag_w3.csv",
        "counterfactual_windows.csv",
        "reference_2x2.csv",
        "weak_leak_p4a_tp.csv",
        "regime_stress.csv",
        "coverage.csv",
        "failure_cases.csv",
    )
    missing = [f for f in req_csvs if not (run_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required dev replay deliverables before freeze: {missing}")

    def _read_csv_safe(p: Path) -> pd.DataFrame:
        try:
            return pd.read_csv(p, encoding="utf-8")
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    machine_df = _read_csv_preserving_event_ids_v3(run_dir / "machine_metrics.csv")
    weak_df = _read_csv_safe(run_dir / "weak_leak_p4a_tp.csv")
    regime_df = _read_csv_safe(run_dir / "regime_stress.csv")
    failure_df = _read_csv_safe(run_dir / "failure_cases.csv")
    timing_violations: list[str] = []
    h_repro_df, h_repro_ok = _build_h_baseline_repro_check_v4(machine_df, timing_violations, transfer_cfg)
    z_fpca_repro_rows = h_repro_df[h_repro_df["check"].astype(str).str.startswith("Z_G3_FPCA_")]
    z_fpca_repro_ok = bool(len(z_fpca_repro_rows) == len(transfer_cfg["scope"]["dev_machines"]) + 1 and z_fpca_repro_rows["exact_match"].all())
    # Also enforce timing parity recorded in replay_manifest.
    replay_timing_row = [r for r in replay_manifest.get("h_repro_rows", []) if r.get("check") == "causal_timing_invariants_all_folds"]
    if replay_timing_row and not bool(replay_timing_row[0].get("exact_match", False)):
        h_repro_ok = False
    sim_ok_map = {int(k): bool(v) for k, v in replay_manifest.get("sim_stress_all_passed_by_fold", {}).items()}

    ref_2x2_df, line_verdicts = _evaluate_f4_four_lines_v4(
        machine_df, weak_df, regime_df, sim_ok_map, h_repro_ok, transfer_cfg
    )
    _atomic_to_csv(ref_2x2_df, run_dir / "reference_2x2.csv")

    frozen_by_line = {k: str(v["frozen_candidate_id"]) for k, v in line_verdicts.items()}
    any_line_passed = any(val != "NONE" for val in frozen_by_line.values())

    manifest = {
        "mode": "freeze",
        "interface_version_v4": INTERFACE_VERSION_V4,
        "interface_version_v3": INTERFACE_VERSION_V3,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "configs_snapshot_dir": _copy_config_snapshot_v4(root, run_dir, transfer_cfg),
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
            "transfer_cfg": _to_json_canonical(dict(transfer_cfg)),
            "core_cfg": _to_json_canonical(dict(core_cfg)),
        },
        "completed_steps": ["check_contract", "replay_dev", "freeze"],
        "predictions_before_labels_parquets": replay_manifest.get("predictions_before_labels_parquets", []),
        "prediction_sha256_count": replay_manifest.get("prediction_sha256_count", 0),
        "h_repro_ok": bool(h_repro_ok),
        "z_fpca_repro_ok": z_fpca_repro_ok,
        "exact_baseline_repro_ok": bool(h_repro_ok),
        "ranking_stopped": not bool(h_repro_ok),
        "h_repro_rows": h_repro_df.to_dict(orient="records"),
        "line_verdicts": line_verdicts,
        "frozen_candidates_by_line": frozen_by_line,
        "f4_selection_gate_passed": bool(h_repro_ok and any_line_passed),
        "frozen_candidate_id": json.dumps(frozen_by_line, ensure_ascii=False, sort_keys=True),
        "uncomputable_items_count": int(len(failure_df)),
        "independent_review_passed": False,
        "independent_review_signoff": "",
        "holdout_machine": str(transfer_cfg["scope"]["holdout_machine"]),
        "holdout_status": (
            "RETAIN_CU410_UNTOUCHED_AWAITING_INDEPENDENT_REVIEW"
            if (h_repro_ok and any_line_passed)
            else "RETAIN_CU410_UNTOUCHED_F4_GATES_NOT_MET"
        ),
        "cu412_cug02_isolated": True,
        "required_files_present": {f: (run_dir / f).exists() for f in req_csvs},
    }

    manifest_txt = json.dumps(manifest, indent=2, ensure_ascii=False, default=str)
    _atomic_write_text(run_dir / "freeze_manifest.json", manifest_txt)
    # Mirror freeze_manifest.json at experiments/reference_weak_leak_v4/freeze_manifest.json when nested in <run_id>.
    if output_dir is None and run_dir.parent.name == Path(str(transfer_cfg["outputs"]["experiments_dir"])).name:
        _atomic_write_text(run_dir.parent / "freeze_manifest.json", manifest_txt)
    elif output_dir is not None and run_id is not None:
        _atomic_write_text(Path(output_dir) / "freeze_manifest.json", manifest_txt)

    manifest["required_files_present"]["freeze_manifest.json"] = (run_dir / "freeze_manifest.json").exists()
    return {
        "mode": "freeze",
        "run_dir": str(run_dir),
        "freeze_manifest_path": str(run_dir / "freeze_manifest.json"),
        "reference_2x2": ref_2x2_df,
        "h_repro_check": h_repro_df,
        "manifest": manifest,
    }


__all__ = [
    "ALLOWED_DEV_MACHINES",
    "CAUSAL_OBS_COLUMNS_V3",
    "COLD_START_CYCLE_BINS",
    "COUNTERFACTUAL_IDS_V4",
    "COUNTERFACTUAL_WINDOW_COLUMNS_V4",
    "DISABLED_V4_MACHINES",
    "F1_OUTER_FOLDS",
    "FORBIDDEN_INPUT_LABEL_COLS_V4",
    "FOUR_LINE_IDS_V4",
    "FROZEN_CYCLE_KEY_V4",
    "HOLDOUT_MACHINE",
    "INTERFACE_VERSION_V3",
    "INTERFACE_VERSION_V4",
    "OPTIONAL_SCORE_COLUMNS_V3",
    "PAIRED_ATTRIBUTION_COLUMNS_V4",
    "PER_TIME_SCORE_COLUMNS_V3",
    "PER_TIME_SCORE_COLUMNS_V4",
    "R1_STEADY_CHANNEL_COLS_V4",
    "REFERENCE_6ARM_IDS_V4",
    "REGIME_PROMPT_VALUES_V4",
    "REGIME_SCENARIO_IDS_V4",
    "REGIME_STRESS_COLUMNS_V4",
    "SCORABLE_STATUS_VALUES_V4",
    "SCORABLE_TRUE_STATUSES_V4",
    "SEGMENT_TAG_VALUES_V4",
    "SEQUENCE_INPUT_COLUMNS_V3",
    "TRACKED_V4_SOURCE_FILES",
    "TRANSFER_CYCLE_META_COLUMNS_V3",
    "V4_EXTRA_CYCLE_META_COLUMNS",
    "V4_UNIFIED_INPUT_FIELDS",
    "V4_UNIFIED_OUTPUT_COLUMNS",
    "WEAK_LEAK_5WAY_IDS_V4",
    "WEAK_LEAK_Z_OVERLAY_IDS_V4",
    "WEEKLY_WINDOWS_V3",
    "Z2_START_DAYS",
    "BaselineG1PolicyAdapterV4",
    "CausalScorerV3",
    "ChannelMetadataV3",
    "CounterfactualSuiteResultV4",
    "CycleDecisionV3",
    "CycleDecisionV4",
    "F1FoldSpec",
    "F1ScenarioSplitV3",
    "F1SyntheticWorldV4",
    "FPCAR20FallbackScorerV3",
    "FeedbackEventV4",
    "LabelStoreV3",
    "PhysicalCounterexampleAuditV4",
    "PreExhaustMetaV4",
    "RealTimeRouteAModelV3",
    "Reference6ArmResultV4",
    "ReferenceDecisionV4",
    "ReferencePolicyV4",
    "ReferenceReplayResultV4",
    "ReferenceSpecV4",
    "ReferenceStateV4",
    "ReferenceUpdateRecordV4",
    "RegimeFeedbackUpdateRecordV4",
    "RegimeGuardDecisionV4",
    "RegimeGuardStateV4",
    "RegimeGuardV4",
    "RegimeStressFixtureV4",
    "RegimeStressReportV4",
    "SourcePriorV3",
    "SourcePriorV4",
    "SourceR1ProfileV4",
    "SourceReferenceSummaryV3",
    "TPLinkBinReferenceV4",
    "TPLinkFeatureBundleV4",
    "TargetHistorySeedV3",
    "TransferInputV3",
    "TransferReplayResultV3",
    "TransferV4MiniFixture",
    "WeakLeak5WayResultV4",
    "WeakLeakCounterexampleFixtureV4",
    "WeakLeakProtocolV4",
    "anonymize_transfer_input",
    "assert_v4_dev_scope_allowed",
    "assert_v4_holdout_gate_satisfied",
    "build_f1_scenario_splits",
    "build_not_applicable_score_frame_v4",
    "build_v4_score_frame",
    "build_v4_unified_input_view",
    "check_bcd_modules_available_v4",
    "compute_config_hash_v4",
    "compute_replay_fingerprint_v4",
    "compute_whole_cycle_max_scores_v3",
    "estimate_measurement_resolution",
    "evaluate_transfer_decisions_v3",
    "extract_pre_exhaust_meta_row_v4",
    "extract_pre_exhaust_steady_row_v4",
    "load_transfer_v4_config",
    "load_v4_bcd_modules",
    "make_f1_synthetic_world_v4",
    "make_regime_stress_fixture_v4",
    "make_transfer_v4_mini_fixture",
    "make_truncated_transfer_samples",
    "make_weak_leak_counterexample_fixture_v4",
    "run_contract_check_v4",
    "run_dev_replay_v4",
    "run_freeze_v4",
    "run_reference_replay_v4",
    "split_telemetry_and_labels_v3",
    "upgrade_transfer_input_v3_to_v4",
    "upgrade_v3_scores_to_v4",
    "validate_v4_cycle_decisions",
    "validate_v4_score_frame",
    "validate_v4_unified_input",
    "verify_v4_future_and_label_invariance",
    "verify_v4_prefix_invariance",
    "verify_v4_restart_resume_invariance",
    "verify_v4_stranger_id_invariance",
]
