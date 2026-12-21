"""Phase 4 Round 2 (v2) causal online replay, real-time Route A, E0 verification, and B/C/D contracts.

模块依存与标签隔离铁律
------------------------
1. 依赖方向：B（``models/threshold_v2.py``）、C（``features/residual_v2.py``、``models/residual_v2.py``）
   与 D（``models/regime_v2.py``）仅可从本模块及 ``capsule_leak_pred.features.joint_inputs``
   导入共享接口、数据结构、校验器与截断样例工厂。本模块在顶层导入阶段严禁导入 B/C/D 模块
   （仅在后续 E5 联调加载器中按需懒加载）。
2. 标签隔离：所有传递至模型、门槛策略与工况状态机的输入对象（``ReplayInputV2``、``JointInputBundle``、
   ``observations``、``cycles``）均严格剥离 ``FORBIDDEN_INPUT_LABEL_COLS``（``y``, ``target_leak``,
   ``event_id``, ``is_first_tire``, ``pos_seq``, ``meta_qc_class``）。评价端（本模块）独立持有标签，
   仅在输出指标汇总阶段关联标签。
3. 时钟与因果性：``obs_time_s`` 为设备观测时钟，``arrival_time_s`` 为系统到达时钟（若本地数据缺传输日志，
   默认按 ``arrival_time_s = obs_time_s + arrival_delay_s`` 模拟并显式标记 ``arrival_time_is_simulated=True``）。
   任何时刻 ``t`` 仅可见 ``arrival_time_s <= t`` 的观测；迟到样本只影响后续时刻，早期已发出的报警不可撤销。
   在主实验全过程屏蔽目标机质量标签的前提下，删除或打乱未来标签，预测与状态更新记录必须保持完全一致。

三组调用契约（B / C / D 独立开发入口）
--------------------------------------

一、共享输入表 ``CAUSAL_OBS_COLUMNS``（``ReplayInputV2.observations``）
    每行对应一个设备观测秒 ``(machine, cycle_idx, obs_time_s)``：
    - 身份与时钟：``machine`` (str), ``cycle_idx`` (int64), ``obs_time_s`` (float64),
      ``arrival_time_s`` (float64), ``rel_start_s`` (float64),
      ``rel_t0_s`` (float64, 排气起点 t0 发生前严格为 NaN), ``arrival_is_simulated`` (bool)
    - 因果阶段：``stage`` (str: ``P0|P1|P2A|P2B|P3A|P3B|P4A|B_P4B``),
      ``stage_elapsed_s`` (float64), ``stage_progress`` (float64)
    - 信号与有效性：``temp_c`` (float64), ``temp_valid`` (bool), ``temp_fresh`` (bool),
      ``pressure_bar`` (float64), ``pressure_valid`` (bool), ``pressure_fresh`` (bool),
      ``valve_pct`` (float64), ``valve_valid`` (bool), ``valve_fresh`` (bool),
      ``before_unload`` (bool), ``late_gate_ok`` (bool)
    注：``ReplayInputV2.bundle`` 同时保留 v1 ``JointInputBundle``（含 ``cycles`` 周期表与 ``curves`` 张量）。

二、共享逐时刻输出表 ``PER_TIME_SCORE_COLUMNS_V2``（所有路线通用）
    必需列：
    - ``machine`` (str), ``cycle_idx`` (int64), ``config_id`` (str), ``branch`` (str)
    - ``obs_time_s`` (float64), ``arrival_time_s`` (float64), ``rel_t0_s`` (float64), ``stage`` (str)
    - ``raw_score`` (float64: ``scorable=True`` 时必须有限，``scorable=False`` 时必须为 NaN)
    - ``scorable`` (bool), ``reason`` (str: ``scorable=False`` 时必须非空), ``state_version`` (str: 必须非空)
    可选诊断列 ``OPTIONAL_SCORE_COLUMNS_V2``：
    - ``abs_time_s`` (float64), ``timing_label`` (str), ``fallback_used`` (bool), ``support_n`` (float64),
      ``is_applicable`` (bool), ``regime_state`` (str), ``regime_hint`` (bool), ``quarantine_recommended`` (bool)
    规则：输入 ``eval_input.cycles`` 中的每一个 ``cycle_idx`` 至少出现一行；不可评分周期也须显式留痕。
    推荐使用 :func:`build_per_time_score_frame_v2` / :func:`build_not_applicable_score_frame_v2` 构建，
    并用 :func:`validate_per_time_scores_v2` 验收。

三、哈基米 B（E1 动态门槛，``models/threshold_v2.py``）契约
    实现 :class:`AdaptiveThresholdPolicy` 协议：
    1. ``list_policies() -> list[ThresholdPolicySpec]``
       返回 ``T0``（固定 H0）、``T1``（全入库滑动窗，污染对照）、``T2``（报警与不可评分隔离滑动窗，W=200 主候选及 W=50/100 敏感性）。
    2. ``init_state(machine, config_id, cal_scores, init_history_scores, version_key, policy_spec, *, prior_valid_state=None) -> ThresholdState``
       按 ``ceil(0.995 * (n + 1))`` 确定 ``H0``（``n < 199`` 时仅可沿用同版本已验证旧状态或标记证据不足）。
    3. ``get_threshold(state: ThresholdState) -> ThresholdDecision``
       在每条胎开始前调用，返回该胎冻结门槛 ``threshold``、``status``、``state_version`` 及 ``M / Q`` 诊断；整胎内不变。
    4. ``update(state: ThresholdState, cycle_score: float, scorable: bool, alarm: bool, *, cycle_idx: int = -1, quarantine_override: bool | None = None) -> ThresholdState``
       在每条胎结束后调用（严格只读无标签的评分与报警状态）；``T2`` 隔离 ``alarm=True`` 或 ``scorable=False`` 周期。
    自测调用样例::

        from capsule_leak_pred.evaluation.replay_v2 import (
            make_replay_v2_fixture, RealTimeRouteAModel, run_online_replay_v2,
        )
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        policy = MyThresholdPolicy()
        spec = policy.list_policies()[0]
        res = run_online_replay_v2(
            fx.fit_input, fx.cal_input, fx.eval_input,
            RealTimeRouteAModel(), RealTimeRouteAModel().list_configs()[0],
            fx.cfg, threshold_policy=policy, threshold_spec=spec,
        )

四、哈基米 C（E2/E3 正常响应残差与累积偏差，``features/residual_v2.py`` + ``models/residual_v2.py``）契约
    实现 :class:`CausalScorerModel` 协议：
    1. ``route: str`` 与 ``list_configs() -> list[RouteConfigSpec]``（温度、压力、阀门、温压关系及 CUSUM 消融配置）。
    2. ``fit(train_input: ReplayInputV2, config: RouteConfigSpec, seed: int = 42) -> RouteFitResult``
       仅在 ``train_input`` 上估计分阶段参考曲线、回归权重、方向残差尺度与阀门/通道可用性；缺通道或常量显式返回 ``applicable=False``。
    3. ``score(eval_input: ReplayInputV2, fit_result: RouteFitResult) -> pd.DataFrame``
       基于 ``eval_input.observations``（``CAUSAL_OBS_COLUMNS``）严格因果计算预测残差与单侧 CUSUM，
       返回符合 ``PER_TIME_SCORE_COLUMNS_V2`` 的逐时刻表。严禁以预测目标自身作为输入，保持值不可作独立新证据（须检查 ``temp_fresh`` / ``pressure_fresh``）。
    自测调用样例::

        from capsule_leak_pred.evaluation.replay_v2 import (
            make_replay_v2_fixture, make_truncated_replay_samples, validate_per_time_scores_v2,
        )
        fx = make_replay_v2_fixture(machine="CU119", seed=42)
        model = MyResidualModel()
        cfg_spec = model.list_configs()[0]
        fit_res = model.fit(fx.fit_input, cfg_spec, seed=42)
        scores_df = model.score(fx.eval_input, fit_res)
        validate_per_time_scores_v2(scores_df, fx.eval_input, cfg_spec)
        trunc_map = make_truncated_replay_samples(fx.eval_input, cutoffs=(10, 20))

五、哈基米 D（E4 长短期参照与工况识别，``models/regime_v2.py``）契约
    实现 :class:`StreamingRegimeModel` 协议：
    1. ``route: str`` 与 ``list_configs() -> list[RouteConfigSpec]``。
    2. ``fit_long_term(train_input: ReplayInputV2, config: RouteConfigSpec, seed: int = 42) -> RegimeModelState``
       冻结长期正常参照及按复机分层的拟合段第 1–99 百分位边界（``p1_pressurize_dur_s``、``p1_plateau_pressure_bar``、``p3b_hold_pressure_bar``）。
    3. ``score_cycle(cycle_input: ReplayInputV2, state: RegimeModelState) -> tuple[pd.DataFrame, RegimeCycleMeta]``
       对单胎输入先评分，返回长期分支分数与短期/工况分支分数（含 ``state_version``），并在 ``RegimeCycleMeta`` 与可选列 ``regime_state`` / ``regime_hint`` 中单列工况偏离提示；短期判定绝不能压掉长期强泄漏分数。
    4. ``update_after_cycle(state: RegimeModelState, cycle_input: ReplayInputV2, cycle_decision: CycleDecisionV2, *, visible_feedback_y: int | None = None) -> tuple[RegimeModelState, RegimeUpdateRecord]``
       主实验 ``visible_feedback_y=None`` 时仅依据无标签报警/有效性隔离异常胎；延迟/即时反馈模拟另列敏感性对照。
    自测调用样例::

        from capsule_leak_pred.evaluation.replay_v2 import (
            make_replay_v2_fixture, run_online_replay_v2,
        )
        fx = make_replay_v2_fixture(machine="CU109", seed=42)
        regime_model = MyRegimeModel()
        cfg_spec = regime_model.list_configs()[0]
        res = run_online_replay_v2(
            fx.fit_input, fx.cal_input, fx.eval_input,
            regime_model, cfg_spec, fx.cfg,
        )
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pyarrow as pa

from capsule_leak_pred.evaluation.joint_selection import (
    NON_SELECTABLE_CONTROL_CONFIG_IDS,
    BranchScaleParams,
    CycleDecisionTable,
    JointCalibrationState,
    RouteABaselineModel,
    _resolve_scale_mode,
    compare_paired_lead_time,
    compute_phase4_metrics,
    compute_regime_stability,
    evaluate_config_on_split,
    fit_branch_scalers,
    make_r20_config,
    make_r30_config,
    pool_phase4_metrics,
    strip_internal_metric_fields,
    verify_a0_baselines,
)
from capsule_leak_pred.evaluation.stage_selection import (
    assign_leak_events,
    build_rolling_fold_assignments,
)
from capsule_leak_pred.features.joint_inputs import (
    EARLY_BRANCH_FEATURE_COLS,
    FORBIDDEN_INPUT_LABEL_COLS,
    INTERFACE_VERSION,
    PER_TIME_SCORE_COLUMNS,
    PROCESS_FEATURE_COLS,
    THERMAL_STATE_FEATURE_COLS,
    ChannelAvailability,
    FitJointReference,
    JointInputBundle,
    JointPrefixCurves,
    JointRouteModel,
    MachineTelemetry,
    RouteConfigSpec,
    RouteFitResult,
    assert_scope_allowed,
    extract_joint_bundle,
    fit_joint_reference,
    load_joint_config,
    load_machine_telemetry,
    make_minimal_joint_fixture,
    validate_per_time_scores,
)
from capsule_leak_pred.features.stage_selection import (
    _detect_causal_b_p4b_stop,
    _detect_causal_exhaust_anchor,
    _detect_causal_p1_and_pre_stages,
    _detect_value_change_fresh,
    _safe_slice,
    _safe_slice_bool,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

INTERFACE_VERSION_V2 = "joint_v2.0"

CAUSAL_OBS_COLUMNS: tuple[str, ...] = (
    "machine",
    "cycle_idx",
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
    "valve_pct",
    "valve_valid",
    "valve_fresh",
    "before_unload",
    "late_gate_ok",
    "arrival_is_simulated",
)

PER_TIME_SCORE_COLUMNS_V2: tuple[str, ...] = (
    "machine",
    "cycle_idx",
    "config_id",
    "branch",
    "obs_time_s",
    "arrival_time_s",
    "rel_t0_s",
    "stage",
    "raw_score",
    "scorable",
    "reason",
    "state_version",
)

OPTIONAL_SCORE_COLUMNS_V2: tuple[str, ...] = (
    "abs_time_s",
    "timing_label",
    "fallback_used",
    "support_n",
    "is_applicable",
    "regime_state",
    "regime_hint",
    "quarantine_recommended",
)

ARCHETYPE_NAMES: tuple[str, ...] = (
    "normal_continuous",
    "missing_temp_p4a",
    "broken_anchor",
    "early_unload",
    "restart_cycle",
    "late_second_temp_point",
    "late_arrival_sample",
    "four_tire_cluster",
    "single_early_leak",
    "o_class",
)


# ---------------------------------------------------------------------------
# Shared v2 Input, Decision, Threshold, Scorer, and Regime Contracts
# ---------------------------------------------------------------------------


@dataclass
class ReplayInputV2:
    """Label-free causal input bundle and optional per-second observation stream for v2."""

    machine: str
    split_role: str
    fold_id: int
    bundle: JointInputBundle
    observations: pd.DataFrame | None = None
    arrival_time_mode: str = "simulated_zero_delay_device_time"
    arrival_time_is_simulated: bool = True
    rel_t0_cutoff: int | None = None
    cutoff_abs_time_s: float | None = None

    def __post_init__(self) -> None:
        if self.bundle.machine != self.machine:
            raise ValueError(
                f"ReplayInputV2 machine {self.machine!r} != bundle machine {self.bundle.machine!r}"
            )
        forbidden_cyc = FORBIDDEN_INPUT_LABEL_COLS.intersection(self.bundle.cycles.columns)
        if forbidden_cyc:
            raise ValueError(
                f"ReplayInputV2.bundle.cycles must not contain label columns: {sorted(forbidden_cyc)}"
            )
        if self.observations is not None:
            forbidden = FORBIDDEN_INPUT_LABEL_COLS.intersection(self.observations.columns)
            if forbidden:
                raise ValueError(
                    f"ReplayInputV2.observations must not contain label columns: {sorted(forbidden)}"
                )
            missing = [c for c in CAUSAL_OBS_COLUMNS if c not in self.observations.columns]
            if missing:
                raise ValueError(f"ReplayInputV2.observations missing columns: {missing}")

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
            raise ValueError("ReplayInputV2.observations is None; build with include_observations=True")
        return self.observations

    def subset(
        self,
        mask_or_idx: np.ndarray,
        *,
        split_role: str | None = None,
        fold_id: int | None = None,
    ) -> ReplayInputV2:
        """Slice bundle and observations consistently onto selected cycles."""
        sub_bundle = self.bundle.subset(mask_or_idx, split_role=split_role, fold_id=fold_id)
        sub_obs: pd.DataFrame | None = None
        if self.observations is not None:
            keep_cids = set(sub_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist())
            obs_cids = self.observations["cycle_idx"].to_numpy(dtype=np.int64)
            mask = np.isin(obs_cids, list(keep_cids)) if keep_cids else np.zeros(len(self.observations), dtype=bool)
            sub_obs = self.observations.loc[mask].reset_index(drop=True)
        return ReplayInputV2(
            machine=self.machine,
            split_role=sub_bundle.split_role,
            fold_id=sub_bundle.fold_id,
            bundle=sub_bundle,
            observations=sub_obs,
            arrival_time_mode=self.arrival_time_mode,
            arrival_time_is_simulated=self.arrival_time_is_simulated,
            rel_t0_cutoff=self.rel_t0_cutoff,
            cutoff_abs_time_s=self.cutoff_abs_time_s,
        )

    def iter_single_cycle_inputs(
        self,
        *,
        split_role: str | None = None,
        fold_id: int | None = None,
    ) -> list[ReplayInputV2]:
        """Slice into single-cycle ReplayInputV2 items in O(N + M) without O(N*M) scans."""
        n = self.n_cycles
        if n == 0:
            return []
        obs_by_cid: dict[int, pd.DataFrame] | None = None
        if self.observations is not None:
            if self.observations.empty:
                empty_obs = self.observations.copy()
                obs_by_cid = {}
            else:
                empty_obs = self.observations.iloc[0:0].copy()
                obs_by_cid = {
                    int(cid): grp.reset_index(drop=True)
                    for cid, grp in self.observations.groupby("cycle_idx", sort=False)
                }
        else:
            empty_obs = None

        cids = self.bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        out: list[ReplayInputV2] = []
        role = split_role or self.split_role
        fid = self.fold_id if fold_id is None else int(fold_id)
        for i in range(n):
            sub_b = self.bundle.subset(np.array([i], dtype=np.int64), split_role=role, fold_id=fid)
            sub_obs = obs_by_cid.get(int(cids[i]), empty_obs) if obs_by_cid is not None else None
            out.append(
                ReplayInputV2(
                    machine=self.machine,
                    split_role=sub_b.split_role,
                    fold_id=sub_b.fold_id,
                    bundle=sub_b,
                    observations=sub_obs,
                    arrival_time_mode=self.arrival_time_mode,
                    arrival_time_is_simulated=self.arrival_time_is_simulated,
                    rel_t0_cutoff=self.rel_t0_cutoff,
                    cutoff_abs_time_s=self.cutoff_abs_time_s,
                )
            )
        return out

    @staticmethod
    def _mask_curves_after_arrival(
        sub_bundle: JointInputBundle,
        obs: pd.DataFrame,
        cutoff_by_row: np.ndarray,
    ) -> None:
        """Mask curve entries whose arrival_time_s or obs_time_s exceeds per-cycle cutoff."""
        if obs.empty or sub_bundle.n_cycles == 0:
            return
        obs_arr = obs["arrival_time_s"].to_numpy(dtype=np.float64)
        obs_dev = obs["obs_time_s"].to_numpy(dtype=np.float64)
        if not np.any(np.abs(obs_arr - obs_dev) > 1e-6) and np.all(np.isinf(cutoff_by_row)):
            return

        cids = sub_bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        anch_valid = sub_bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        anch_sec = sub_bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)

        obs_arr_lookup = {
            (int(r.cycle_idx), round(float(r.obs_time_s), 6)): float(r.arrival_time_s)
            for r in obs[["cycle_idx", "obs_time_s", "arrival_time_s"]].itertuples(index=False)
        }
        curves = sub_bundle.curves
        any_masked = False
        for i in range(sub_bundle.n_cycles):
            if not bool(anch_valid[i]) or not math.isfinite(float(anch_sec[i])):
                continue
            cut_i = float(cutoff_by_row[i])
            cid = int(cids[i])
            t0 = float(anch_sec[i])
            for tau_i, tau in enumerate(curves.p4a_offsets_s):
                obs_t = round(t0 + float(tau), 6)
                arr_t = obs_arr_lookup.get((cid, obs_t), t0 + float(tau))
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

    def truncate_p4a(self, max_tau: int) -> ReplayInputV2:
        """Return a causally truncated copy at P4A offset max_tau (excluding unarrived points)."""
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
                self._mask_curves_after_arrival(sub_bundle, obs, cut_by_row)
        return ReplayInputV2(
            machine=self.machine,
            split_role=self.split_role,
            fold_id=self.fold_id,
            bundle=sub_bundle,
            observations=sub_obs,
            arrival_time_mode=self.arrival_time_mode,
            arrival_time_is_simulated=self.arrival_time_is_simulated,
            rel_t0_cutoff=k,
            cutoff_abs_time_s=self.cutoff_abs_time_s,
        )

    def truncate_at_arrival_time(self, cutoff_arrival_s: float) -> ReplayInputV2:
        """Return a causally truncated copy keeping only rows with arrival_time_s <= cut and obs_time_s <= cut."""
        cut = float(cutoff_arrival_s)
        obs = self.require_observations()
        if obs.empty:
            return ReplayInputV2(
                machine=self.machine,
                split_role=self.split_role,
                fold_id=self.fold_id,
                bundle=self.bundle.subset(np.arange(self.n_cycles, dtype=np.int64)),
                observations=obs.copy(),
                arrival_time_mode=self.arrival_time_mode,
                arrival_time_is_simulated=self.arrival_time_is_simulated,
                rel_t0_cutoff=self.rel_t0_cutoff,
                cutoff_abs_time_s=cut,
            )

        keep_mask = (
            (obs["arrival_time_s"].to_numpy(dtype=np.float64) <= cut + 1e-9)
            & (obs["obs_time_s"].to_numpy(dtype=np.float64) <= cut + 1e-9)
        )
        keep_obs = obs[keep_mask].reset_index(drop=True)
        sub_bundle = self.bundle.subset(np.arange(self.n_cycles, dtype=np.int64))
        self._mask_curves_after_arrival(sub_bundle, obs, np.full(sub_bundle.n_cycles, cut, dtype=np.float64))

        return ReplayInputV2(
            machine=self.machine,
            split_role=self.split_role,
            fold_id=self.fold_id,
            bundle=sub_bundle,
            observations=keep_obs,
            arrival_time_mode=self.arrival_time_mode,
            arrival_time_is_simulated=self.arrival_time_is_simulated,
            rel_t0_cutoff=self.rel_t0_cutoff,
            cutoff_abs_time_s=cut,
        )


@dataclass(frozen=True)
class ThresholdPolicySpec:
    """Declarative configuration for one adaptive or fixed E1 threshold policy."""

    policy_id: str
    mode: str  # "fixed_h0" | "rolling_all" | "rolling_quarantine"
    window_w: int = 200
    alpha: float = 0.005
    min_cal_rank_n: int = 199
    upper_quantile: float = 0.95
    quantile_method: str = "linear"
    quarantine_alarms: bool = True
    quarantine_unscorable: bool = True
    description: str = ""


@dataclass(frozen=True)
class ThresholdDecision:
    """Cycle-start frozen threshold decision returned before evaluating a cycle."""

    policy_id: str
    threshold: float
    status: str  # "calibrated" | "warmup_h0" | "adaptive_active" | "carried_forward" | "insufficient_calibration_samples"
    state_version: str
    reason: str
    history_len: int
    h0_threshold: float
    rolling_median: float = float("nan")
    rolling_q_upper: float = float("nan")


@dataclass(frozen=True)
class ThresholdState:
    """Pure state passed across cycles in E1 adaptive thresholding."""

    machine: str
    config_id: str
    policy_spec: ThresholdPolicySpec
    version_key: str
    h0_threshold: float
    h0_cal_n: int
    h0_cal_rank: int
    h0_rank_sufficient: bool
    h0_status: str
    history_scores: tuple[float, ...]
    state_version: str
    step_count: int = 0
    quarantined_alarm_count: int = 0
    quarantined_unscorable_count: int = 0
    admitted_count: int = 0
    carried_from_fold_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CycleDecisionV2:
    """Cycle-level decision table aligned 1:1 with bundle.cycles and compatible with v1 metrics."""

    machine: str
    route: str
    config_id: str
    cycle_idx: np.ndarray
    scorable: np.ndarray
    alarm: np.ndarray
    decision_status: np.ndarray
    max_score: np.ndarray
    first_alarm_rel_t0_s: np.ndarray
    first_alarm_obs_time_s: np.ndarray
    first_alarm_arrival_time_s: np.ndarray
    first_alarm_abs_time_s: np.ndarray
    first_alarm_stage: np.ndarray
    first_alarm_branch: np.ndarray
    first_alarm_timing_label: np.ndarray
    trigger_source: np.ndarray
    fallback_used: np.ndarray
    unscorable_reason: np.ndarray
    thresholds: np.ndarray
    threshold: float
    state_versions: np.ndarray
    calibration_status: str
    rank_resolution_sufficient: bool


@runtime_checkable
class AdaptiveThresholdPolicy(Protocol):
    """Protocol implemented by Group B (E1) and integrated by Group A (E5)."""

    def list_policies(self) -> list[ThresholdPolicySpec]:
        ...

    def init_state(
        self,
        machine: str,
        config_id: str,
        cal_scores: np.ndarray,
        init_history_scores: np.ndarray,
        version_key: str,
        policy_spec: ThresholdPolicySpec,
        *,
        prior_valid_state: ThresholdState | None = None,
    ) -> ThresholdState:
        ...

    def get_threshold(self, state: ThresholdState) -> ThresholdDecision:
        ...

    def update(
        self,
        state: ThresholdState,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        *,
        cycle_idx: int = -1,
        quarantine_override: bool | None = None,
    ) -> ThresholdState:
        ...


@runtime_checkable
class CausalScorerModel(Protocol):
    """Protocol implemented by Group A (A_rt), Group C (E2/E3), and adapted v1 routes."""

    route: str

    def list_configs(self) -> list[RouteConfigSpec]:
        ...

    def fit(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        ...

    def score(
        self,
        eval_input: ReplayInputV2,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        ...


@dataclass(frozen=True)
class RegimeCycleMeta:
    """Label-free per-cycle regime metadata emitted separately from leak alarms (Group D)."""

    machine: str
    cycle_idx: int
    config_id: str
    regime_status: str  # "known_normal" | "candidate_shift" | "confirmed_shift" | "unknown"
    regime_hint: bool
    active_ref_mode: str  # "long_term" | "dual_parallel" | "short_term_sim"
    deviating_metrics: tuple[str, ...]
    n_deviating_metrics: int
    recent_deviations_in_5: int
    short_queue_len: int
    state_version: str
    reason: str = ""


@dataclass(frozen=True)
class RegimeUpdateRecord:
    """Explicit post-cycle admission/quarantine/rollback audit record for Group D."""

    cycle_idx: int
    action: str  # "admitted_short" | "quarantined_alarm" | "quarantined_unscorable" | "quarantined_feedback" | "skipped_unapplicable" | "rollback_to_long"
    admitted_to_short: bool
    short_queue_len_after: int
    state_version_after: str
    reason: str = ""


@dataclass
class RegimeModelState:
    """Streaming state maintained across chronological cycles by Group D (E4)."""

    machine: str
    config_id: str
    applicable: bool
    status: str
    reason: str
    state_version: str
    long_term_state: Any = None
    short_queue: list[Any] = field(default_factory=list)
    recent_deviation_flags: list[bool] = field(default_factory=list)
    step_count: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class StreamingRegimeModel(Protocol):
    """Protocol implemented by Group D (E4) and integrated by Group A (E5)."""

    route: str

    def list_configs(self) -> list[RouteConfigSpec]:
        ...

    def fit_long_term(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RegimeModelState:
        ...

    def score_cycle(
        self,
        cycle_input: ReplayInputV2,
        state: RegimeModelState,
    ) -> tuple[pd.DataFrame, RegimeCycleMeta]:
        ...

    def update_after_cycle(
        self,
        state: RegimeModelState,
        cycle_input: ReplayInputV2,
        cycle_decision: CycleDecisionV2,
        *,
        visible_feedback_y: int | None = None,
    ) -> tuple[RegimeModelState, RegimeUpdateRecord]:
        ...


# ---------------------------------------------------------------------------
# Config Loading & Causal Observation Stream Builders
# ---------------------------------------------------------------------------


def load_replay_v2_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load replay_v2 YAML and its linked joint_core YAML configuration."""
    replay_cfg = load_joint_config(path)
    core_rel = Path(str(replay_cfg.get("core_config_path", "configs/joint_core.yaml")))
    if core_rel.is_absolute():
        core_path = core_rel
    else:
        repo_root = path.resolve().parents[1] if path.parent.name == "configs" else path.resolve().parent
        cand = repo_root / core_rel
        core_path = cand if cand.exists() else core_rel
    core_cfg = load_joint_config(core_path)
    return replay_cfg, core_cfg


def _infer_stage_from_row(obs_t: float, row: pd.Series, cfg: Mapping[str, Any]) -> tuple[str, float, float]:
    """Infer causal stage, stage_elapsed_s, and stage_progress from cycle bounds strictly <= obs_t."""
    p2a_dur = float(cfg["stages"]["p2a_duration_s"])
    if bool(row.get("anchor_valid", False)) and math.isfinite(float(row.get("anchor_sec", float("nan")))):
        t0 = float(row["anchor_sec"])
        tau_stop = float(row.get("p4a_tau_stop_s", 31.0))
        if obs_t >= t0:
            tau = obs_t - t0
            if math.isfinite(tau_stop) and tau >= tau_stop:
                return "B_P4B", max(0.0, tau - tau_stop), 1.0
            return "P4A", max(0.0, tau), min(1.0, max(0.0, tau) / 30.0)

    t_p3b = float(row.get("t_p3b_start_s", float("nan")))
    if math.isfinite(t_p3b) and obs_t >= t_p3b:
        return "P3B", obs_t - t_p3b, min(1.0, (obs_t - t_p3b) / max(1.0, float(cfg["stages"]["p3b_hold_window_s"])))

    t_p3a_s = float(row.get("t_p3a_start_s", float("nan")))
    if math.isfinite(t_p3a_s) and obs_t >= t_p3a_s:
        return "P3A", obs_t - t_p3a_s, min(1.0, (obs_t - t_p3a_s) / max(1.0, float(cfg["stages"]["p3a_max_dur_s"])))

    t_p1_end = float(row.get("t_p1_end_s", float("nan")))
    if math.isfinite(t_p1_end) and obs_t >= t_p1_end:
        if obs_t < t_p1_end + p2a_dur:
            return "P2A", obs_t - t_p1_end, min(1.0, (obs_t - t_p1_end) / max(1.0, p2a_dur))
        p2b_start = t_p1_end + p2a_dur
        return "P2B", obs_t - p2b_start, min(1.0, (obs_t - p2b_start) / max(1.0, float(cfg["stages"]["p2b_max_dur_s"])))

    start_s = float(row.get("start_sec", obs_t))
    return "P1" if obs_t > start_s else "P0", max(0.0, obs_t - start_s), 0.0


def build_causal_observation_frame(
    telemetry: MachineTelemetry,
    bundle: JointInputBundle,
    cfg: Mapping[str, Any],
    *,
    rel_t0_cutoff: int | None = None,
    cutoff_abs_time_s: float | None = None,
    arrival_delay_s: float = 0.0,
    late_arrival_offsets_by_cycle: Mapping[int, Mapping[int, float]] | None = None,
) -> pd.DataFrame:
    """Build strictly causal CAUSAL_OBS_COLUMNS stream aligned with telemetry & bundle.cycles."""
    if bundle.n_cycles == 0:
        return pd.DataFrame({c: pd.Series(dtype=object if c in ("machine", "stage") else np.float64) for c in CAUSAL_OBS_COLUMNS})

    tcfg = cfg["timing"]
    scfg = cfg["stages"]
    max_tau = int(tcfg["p4a_max_tau_s"])
    cross_max = int(tcfg["cross_max_s"])
    p1_max_dur = max(1.0, float(scfg["p1_max_dur_s"]))
    p2a_dur = int(scfg["p2a_duration_s"])
    p2b_max = max(1.0, float(scfg["p2b_max_dur_s"]))
    p3b_hold_w = max(1.0, float(scfg["p3b_hold_window_s"]))
    p3a_min_mid = float(scfg["p3a_min_mid_bar"])
    eps = float(scfg["value_change_eps"])
    require_pre510 = telemetry.machine in ("CU109", "CU119")

    p_is_fresh = _detect_value_change_fresh(telemetry.pressure, eps)
    v_is_fresh = (
        _detect_value_change_fresh(telemetry.valve, eps)
        if telemetry.valve is not None
        else None
    )
    p_high_ref = float(bundle.fit_ref.stage_ref.p_high_ref)
    cap_s = int(bundle.channel_availability.p4a_conservative_cap_s)
    unload_rel = bool(bundle.channel_availability.unload_boundary_reliable_in_fit)
    valve_active_p4a = bool(bundle.channel_availability.valve_active_p4a)

    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.int64)
    n_total = len(telemetry.starts)
    start_to_pos = {int(telemetry.cycle_idx[k]): k for k in range(n_total)}

    chunks: list[dict[str, np.ndarray]] = []
    delay_val = float(arrival_delay_s)

    for row_i in range(bundle.n_cycles):
        cid = int(cids[row_i])
        orig_pos = start_to_pos[cid]
        s = int(starts[row_i])
        s_next = int(telemetry.starts[orig_pos + 1]) if orig_pos + 1 < n_total else None

        hard_end = len(telemetry.pressure) - 1
        if cutoff_abs_time_s is not None:
            hard_end = min(hard_end, int(math.floor(float(cutoff_abs_time_s))))
        if s > hard_end:
            continue

        t_cut: int | None = None
        if rel_t0_cutoff is not None:
            ok_a, mk_a, _, _ = _detect_causal_exhaust_anchor(
                telemetry.pressure,
                s,
                s_next,
                hard_end,
                cfg,
                require_pre510=require_pre510,
                check_tail_margin=False,
            )
            if ok_a and mk_a is not None:
                t_cut = int(mk_a) + int(rel_t0_cutoff)
                hard_end = min(hard_end, t_cut)

        cycle_end = hard_end if s_next is None else min(hard_end, s_next - 1)
        if cycle_end < s:
            continue

        # Causal exhaust anchor up to hard_end (same rule as extract_joint_bundle).
        valid_anchor, mark, p_pre_med, _ = _detect_causal_exhaust_anchor(
            telemetry.pressure,
            s,
            s_next,
            hard_end,
            cfg,
            require_pre510=require_pre510,
            check_tail_margin=(rel_t0_cutoff is None and cutoff_abs_time_s is None),
        )
        if valid_anchor and mark is not None:
            obs_end = min(cycle_end, int(mark) + max_tau)
        else:
            obs_end = min(cycle_end, s + cross_max + max_tau)
        if obs_end < s:
            continue

        length = obs_end - s + 1
        t_grid = np.arange(s, obs_end + 1, dtype=np.int64)
        obs_t = t_grid.astype(np.float64)
        arr_t = obs_t + delay_val
        arr_sim = np.ones(length, dtype=bool)
        if late_arrival_offsets_by_cycle and cid in late_arrival_offsets_by_cycle and valid_anchor and mark is not None:
            for tau_off, extra_delay in late_arrival_offsets_by_cycle[cid].items():
                loc = (int(mark) + int(tau_off)) - s
                if 0 <= loc < length:
                    arr_t[loc] += float(extra_delay)

        p_seq = telemetry.pressure[s : obs_end + 1].astype(np.float64)
        t_seq = telemetry.temp[s : obs_end + 1].astype(np.float64)
        tf_seq = telemetry.temp_is_fresh[s : obs_end + 1].astype(bool)
        pf_seq = p_is_fresh[s : obs_end + 1].astype(bool)
        if telemetry.valve is not None:
            v_seq = telemetry.valve[s : obs_end + 1].astype(np.float64)
            assert v_is_fresh is not None
            vf_seq = v_is_fresh[s : obs_end + 1].astype(bool)
        else:
            v_seq = np.full(length, np.nan, dtype=np.float64)
            vf_seq = np.zeros(length, dtype=bool)

        p_valid = np.isfinite(p_seq)
        t_valid = np.isfinite(t_seq)
        v_valid = np.isfinite(v_seq)

        # Strictly causal pre-exhaust stage assignment without future lookahead.
        st = _detect_causal_p1_and_pre_stages(telemetry.pressure, s, obs_end, p_high_ref, cfg)
        stage_arr = np.full(length, "P0", dtype=object)
        stage_start = np.full(length, s, dtype=np.int64)
        stage_prog = np.zeros(length, dtype=np.float64)

        t_cure_on = st["t_cure_on"]
        t_p1_end = st["t_p1_end"]
        t_p3a_start = st["t_p3a_start"]
        t_p3a_end = st["t_p3a_end"]

        if t_cure_on is not None and int(t_cure_on) <= obs_end:
            p1_s = int(t_cure_on)
            p1_loc = max(0, p1_s - s)
            if t_p1_end is None or int(t_p1_end) > obs_end:
                stage_arr[p1_loc:] = "P1"
                stage_start[p1_loc:] = p1_s
                stage_prog[p1_loc:] = np.clip((t_grid[p1_loc:] - p1_s) / p1_max_dur, 0.0, 1.0)
            else:
                t1 = int(t_p1_end)
                p1_end_loc = max(p1_loc, t1 - s)
                stage_arr[p1_loc:p1_end_loc] = "P1"
                stage_start[p1_loc:p1_end_loc] = p1_s
                stage_prog[p1_loc:p1_end_loc] = np.clip((t_grid[p1_loc:p1_end_loc] - p1_s) / p1_max_dur, 0.0, 1.0)

                p2b_abs = t1 + p2a_dur
                p2a_end_loc = min(length, max(p1_end_loc, p2b_abs - s))
                stage_arr[p1_end_loc:p2a_end_loc] = "P2A"
                stage_start[p1_end_loc:p2a_end_loc] = t1
                stage_prog[p1_end_loc:p2a_end_loc] = np.clip(
                    (t_grid[p1_end_loc:p2a_end_loc] - t1) / max(1.0, float(p2a_dur)), 0.0, 1.0
                )

                if p2b_abs <= obs_end:
                    if t_p3a_start is not None and int(t_p3a_start) <= obs_end:
                        p3a_s = int(t_p3a_start)
                        p3a_loc = min(length, max(p2a_end_loc, p3a_s - s))
                        stage_arr[p2a_end_loc:p3a_loc] = "P2B"
                        stage_start[p2a_end_loc:p3a_loc] = p2b_abs
                        stage_prog[p2a_end_loc:p3a_loc] = np.clip(
                            (t_grid[p2a_end_loc:p3a_loc] - p2b_abs) / p2b_max, 0.0, 1.0
                        )
                        if t_p3a_end is not None and int(t_p3a_end) <= obs_end:
                            p3b_s = int(t_p3a_end)
                            p3b_loc = min(length, max(p3a_loc, p3b_s - s))
                            stage_arr[p3a_loc:p3b_loc] = "P3A"
                            stage_start[p3a_loc:p3b_loc] = p3a_s
                            denom_3a = max(1.0, p_high_ref - p3a_min_mid)
                            stage_prog[p3a_loc:p3b_loc] = np.where(
                                p_valid[p3a_loc:p3b_loc],
                                np.clip((p_high_ref - p_seq[p3a_loc:p3b_loc]) / denom_3a, 0.0, 1.0),
                                0.0,
                            )
                            stage_arr[p3b_loc:] = "P3B"
                            stage_start[p3b_loc:] = p3b_s
                            stage_prog[p3b_loc:] = np.clip((t_grid[p3b_loc:] - p3b_s) / p3b_hold_w, 0.0, 1.0)
                        else:
                            stage_arr[p3a_loc:] = "P3A"
                            stage_start[p3a_loc:] = p3a_s
                            denom_3a = max(1.0, p_high_ref - p3a_min_mid)
                            stage_prog[p3a_loc:] = np.where(
                                p_valid[p3a_loc:],
                                np.clip((p_high_ref - p_seq[p3a_loc:]) / denom_3a, 0.0, 1.0),
                                0.0,
                            )
                    else:
                        stage_arr[p2a_end_loc:] = "P2B"
                        stage_start[p2a_end_loc:] = p2b_abs
                        stage_prog[p2a_end_loc:] = np.clip(
                            (t_grid[p2a_end_loc:] - p2b_abs) / p2b_max, 0.0, 1.0
                        )

        rel_t0 = np.full(length, np.nan, dtype=np.float64)
        before_unload = np.zeros(length, dtype=bool)
        late_gate = np.zeros(length, dtype=bool)

        if valid_anchor and mark is not None and int(mark) <= obs_end:
            mk = int(mark)
            mk_loc = mk - s
            if 0 <= mk_loc < length:
                p4a_len = obs_end - mk + 1
                p_p4a = p_seq[mk_loc : mk_loc + p4a_len]
                v_p4a = v_seq[mk_loc : mk_loc + p4a_len] if telemetry.valve is not None else None
                tau_stop, _, _ = _detect_causal_b_p4b_stop(p_p4a, v_p4a, p_pre_med, valve_active_p4a, cfg)
                stop_loc = min(length, mk_loc + int(tau_stop))

                taus_loc = t_grid[mk_loc:] - mk
                rel_t0[mk_loc:] = taus_loc.astype(np.float64)
                stage_arr[mk_loc:stop_loc] = "P4A"
                stage_start[mk_loc:stop_loc] = mk
                if math.isfinite(p_pre_med) and p_pre_med > 1.0:
                    stage_prog[mk_loc:stop_loc] = np.where(
                        np.isfinite(p_seq[mk_loc:stop_loc]),
                        np.clip((p_pre_med - p_seq[mk_loc:stop_loc]) / p_pre_med, 0.0, 1.0),
                        0.0,
                    )
                before_unload[mk_loc:stop_loc] = True
                late_mask_loc = (
                    (taus_loc >= 21)
                    & (taus_loc < int(tau_stop))
                    & (unload_rel | (taus_loc < cap_s))
                )
                late_gate[mk_loc:] = late_mask_loc

                if stop_loc < length:
                    stage_arr[stop_loc:] = "B_P4B"
                    stage_start[stop_loc:] = mk + int(tau_stop)
                    stage_prog[stop_loc:] = 1.0

        chunks.append(
            {
                "machine": np.full(length, telemetry.machine, dtype=object),
                "cycle_idx": np.full(length, cid, dtype=np.int64),
                "obs_time_s": obs_t,
                "arrival_time_s": arr_t,
                "rel_start_s": (t_grid - s).astype(np.float64),
                "rel_t0_s": rel_t0,
                "stage": stage_arr,
                "stage_elapsed_s": (t_grid - stage_start).astype(np.float64),
                "stage_progress": stage_prog,
                "temp_c": t_seq,
                "temp_valid": t_valid,
                "temp_fresh": tf_seq & t_valid,
                "pressure_bar": p_seq,
                "pressure_valid": p_valid,
                "pressure_fresh": pf_seq & p_valid,
                "valve_pct": v_seq,
                "valve_valid": v_valid,
                "valve_fresh": vf_seq & v_valid,
                "before_unload": before_unload,
                "late_gate_ok": late_gate,
                "arrival_is_simulated": arr_sim,
            }
        )

    if not chunks:
        return pd.DataFrame({c: pd.Series(dtype=object if c in ("machine", "stage") else np.float64) for c in CAUSAL_OBS_COLUMNS})

    merged: dict[str, np.ndarray] = {}
    for col in CAUSAL_OBS_COLUMNS:
        merged[col] = np.concatenate([ch[col] for ch in chunks])
    return pd.DataFrame(merged, columns=list(CAUSAL_OBS_COLUMNS))


def build_replay_input_v2(
    telemetry: MachineTelemetry,
    fit_ref: FitJointReference,
    cfg: Mapping[str, Any],
    *,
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
) -> ReplayInputV2:
    """Build a label-free ReplayInputV2 wrapping JointInputBundle and causal observation stream."""
    if cutoff_abs_time_s is not None and rel_t0_cutoff is not None:
        raise ValueError("Specify at most one of rel_t0_cutoff and cutoff_abs_time_s")
    bundle = extract_joint_bundle(
        telemetry,
        fit_ref,
        cfg,
        cycle_mask=cycle_mask,
        split_role=split_role,
        fold_id=fold_id,
        rel_t0_cutoff=rel_t0_cutoff,
    )
    obs_df: pd.DataFrame | None = None
    if include_observations:
        obs_df = build_causal_observation_frame(
            telemetry,
            bundle,
            cfg,
            rel_t0_cutoff=rel_t0_cutoff,
            cutoff_abs_time_s=cutoff_abs_time_s,
            arrival_delay_s=arrival_delay_s,
            late_arrival_offsets_by_cycle=late_arrival_offsets_by_cycle,
        )
    inp = ReplayInputV2(
        machine=telemetry.machine,
        split_role=split_role,
        fold_id=int(fold_id),
        bundle=bundle,
        observations=obs_df,
        arrival_time_mode=arrival_time_mode,
        arrival_time_is_simulated=bool(arrival_time_is_simulated),
        rel_t0_cutoff=rel_t0_cutoff,
        cutoff_abs_time_s=cutoff_abs_time_s,
    )
    if cutoff_abs_time_s is not None and include_observations:
        inp = inp.truncate_at_arrival_time(float(cutoff_abs_time_s))
    elif rel_t0_cutoff is not None and include_observations:
        inp = inp.truncate_p4a(int(rel_t0_cutoff))
    return inp


# ---------------------------------------------------------------------------
# Per-Timestamp v2 Score Frame Builders, Validators, and v1 Adapter
# ---------------------------------------------------------------------------


def build_per_time_score_frame_v2(
    eval_input: ReplayInputV2 | JointInputBundle,
    config_id: str,
    branch: str,
    score_matrix: np.ndarray,
    scorable_mask: np.ndarray,
    *,
    offsets_s: np.ndarray | None = None,
    stage: str | np.ndarray = "P4A",
    state_version: str = INTERFACE_VERSION_V2,
    unscorable_reasons: Sequence[str] | str = "missing_branch_input",
    timing_label: str = "causal_online_p4a",
    fallback_used: np.ndarray | bool = False,
    support_n: np.ndarray | float = float("nan"),
    is_applicable: bool = True,
    arrival_delay_s: float = 0.0,
    arrival_times_matrix: np.ndarray | None = None,
    regime_state: str | np.ndarray = "not_applicable",
    regime_hint: np.ndarray | bool = False,
    quarantine_recommended: np.ndarray | bool = False,
) -> pd.DataFrame:
    """Construct canonical PER_TIME_SCORE_COLUMNS_V2 DataFrame from an (N, T) score tensor."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    n, t_len = score_matrix.shape
    if n != bundle.n_cycles:
        raise ValueError(f"score_matrix rows {n} != bundle.n_cycles {bundle.n_cycles}")
    if scorable_mask.shape != (n, t_len):
        raise ValueError(f"scorable_mask shape {scorable_mask.shape} != {(n, t_len)}")

    offs = (
        bundle.curves.p4a_offsets_s[:t_len].astype(np.float64)
        if offsets_s is None
        else np.asarray(offsets_s, dtype=np.float64)
    )
    if offs.shape != (t_len,):
        raise ValueError(f"offsets_s shape {offs.shape} != {(t_len,)}")

    cycle_ids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)

    eff_scorable = np.asarray(scorable_mask, dtype=bool) & np.isfinite(score_matrix) & anchor_valid[:, None]
    eff_scorable &= np.isfinite(anchors)[:, None]

    row_ix, col_ix = np.nonzero(eff_scorable)
    n_ok = int(row_ix.size)
    has_any = np.any(eff_scorable, axis=1)
    unsc_ix = np.flatnonzero(~has_any)
    n_unsc = int(unsc_ix.size)
    total = n_ok + n_unsc

    out_cycle = np.empty(total, dtype=np.int64)
    out_obs = np.empty(total, dtype=np.float64)
    out_arr = np.empty(total, dtype=np.float64)
    out_rel = np.empty(total, dtype=np.float64)
    out_stage = np.empty(total, dtype=object)
    out_raw = np.empty(total, dtype=np.float64)
    out_sc = np.empty(total, dtype=bool)
    out_reason = np.empty(total, dtype=object)
    out_fb = np.empty(total, dtype=bool)
    out_sup = np.empty(total, dtype=np.float64)
    out_reg_st = np.empty(total, dtype=object)
    out_reg_hint = np.empty(total, dtype=bool)
    out_quar = np.empty(total, dtype=bool)

    if n_ok > 0:
        obs_ok = anchors[row_ix] + offs[col_ix]
        out_cycle[:n_ok] = cycle_ids[row_ix]
        out_rel[:n_ok] = offs[col_ix]
        out_obs[:n_ok] = obs_ok
        if arrival_times_matrix is not None:
            out_arr[:n_ok] = arrival_times_matrix[row_ix, col_ix]
        else:
            out_arr[:n_ok] = obs_ok + float(arrival_delay_s)
        if isinstance(stage, np.ndarray):
            out_stage[:n_ok] = stage[row_ix, col_ix] if stage.ndim == 2 else stage[row_ix]
        else:
            out_stage[:n_ok] = str(stage)
        out_raw[:n_ok] = score_matrix[row_ix, col_ix]
        out_sc[:n_ok] = True
        out_reason[:n_ok] = ""
        out_fb[:n_ok] = (
            fallback_used[row_ix, col_ix]
            if isinstance(fallback_used, np.ndarray) and fallback_used.ndim == 2
            else (fallback_used[row_ix] if isinstance(fallback_used, np.ndarray) else bool(fallback_used))
        )
        out_sup[:n_ok] = (
            support_n[row_ix, col_ix]
            if isinstance(support_n, np.ndarray) and support_n.ndim == 2
            else (support_n[row_ix] if isinstance(support_n, np.ndarray) else float(support_n))
        )
        out_reg_st[:n_ok] = (
            regime_state[row_ix] if isinstance(regime_state, np.ndarray) else str(regime_state)
        )
        out_reg_hint[:n_ok] = (
            regime_hint[row_ix] if isinstance(regime_hint, np.ndarray) else bool(regime_hint)
        )
        out_quar[:n_ok] = (
            quarantine_recommended[row_ix]
            if isinstance(quarantine_recommended, np.ndarray)
            else bool(quarantine_recommended)
        )

    if n_unsc > 0:
        starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
        anchor_reasons = bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
        base_obs = np.where(np.isfinite(anchors[unsc_ix]), anchors[unsc_ix], starts[unsc_ix])
        out_cycle[n_ok:] = cycle_ids[unsc_ix]
        out_rel[n_ok:] = np.nan
        out_obs[n_ok:] = base_obs
        out_arr[n_ok:] = base_obs + float(arrival_delay_s)
        out_stage[n_ok:] = "UNSCORABLE"
        out_raw[n_ok:] = np.nan
        out_sc[n_ok:] = False
        out_fb[n_ok:] = False
        out_sup[n_ok:] = np.nan
        out_reg_st[n_ok:] = (
            regime_state[unsc_ix] if isinstance(regime_state, np.ndarray) else str(regime_state)
        )
        out_reg_hint[n_ok:] = (
            regime_hint[unsc_ix] if isinstance(regime_hint, np.ndarray) else bool(regime_hint)
        )
        out_quar[n_ok:] = (
            quarantine_recommended[unsc_ix]
            if isinstance(quarantine_recommended, np.ndarray)
            else True
        )
        if isinstance(unscorable_reasons, str):
            reasons_arr = []
            for i in unsc_ix:
                if not anchor_valid[i] and anchor_reasons[i]:
                    reasons_arr.append(f"anchor:{anchor_reasons[i]}")
                else:
                    reasons_arr.append(unscorable_reasons or "missing_branch_input")
            out_reason[n_ok:] = reasons_arr
        else:
            out_reason[n_ok:] = [
                str(unscorable_reasons[i]) if str(unscorable_reasons[i]) else "missing_branch_input"
                for i in unsc_ix
            ]

    sv_str = str(state_version).strip() or INTERFACE_VERSION_V2
    # Dict insertion order strictly matches PER_TIME_SCORE_COLUMNS_V2 + OPTIONAL_SCORE_COLUMNS_V2.
    return pd.DataFrame(
        {
            "machine": np.full(total, bundle.machine, dtype=object),
            "cycle_idx": out_cycle,
            "config_id": np.full(total, str(config_id), dtype=object),
            "branch": np.full(total, str(branch), dtype=object),
            "obs_time_s": out_obs,
            "arrival_time_s": out_arr,
            "rel_t0_s": out_rel,
            "stage": out_stage,
            "raw_score": out_raw,
            "scorable": out_sc,
            "reason": out_reason,
            "state_version": np.full(total, sv_str, dtype=object),
            "abs_time_s": out_obs.copy(),
            "timing_label": np.full(total, str(timing_label), dtype=object),
            "fallback_used": out_fb,
            "support_n": out_sup,
            "is_applicable": np.full(total, bool(is_applicable), dtype=bool),
            "regime_state": out_reg_st,
            "regime_hint": out_reg_hint,
            "quarantine_recommended": out_quar,
        }
    )


def build_not_applicable_score_frame_v2(
    eval_input: ReplayInputV2 | JointInputBundle,
    config: RouteConfigSpec,
    reason: str,
    *,
    branch: str = "not_applicable",
    state_version: str = INTERFACE_VERSION_V2,
    arrival_delay_s: float = 0.0,
) -> pd.DataFrame:
    """Return explicit unscorable PER_TIME_SCORE_COLUMNS_V2 frame when config is not applicable."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    n = bundle.n_cycles
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
    clean_reason = str(reason).strip() or "not_applicable"
    sv_str = str(state_version).strip() or INTERFACE_VERSION_V2
    cols = list(PER_TIME_SCORE_COLUMNS_V2) + list(OPTIONAL_SCORE_COLUMNS_V2)
    return pd.DataFrame(
        {
            "machine": np.full(n, bundle.machine, dtype=object),
            "cycle_idx": bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": np.full(n, config.config_id, dtype=object),
            "branch": np.full(n, branch, dtype=object),
            "obs_time_s": starts,
            "arrival_time_s": starts + float(arrival_delay_s),
            "rel_t0_s": np.full(n, np.nan, dtype=np.float64),
            "stage": np.full(n, "NOT_APPLICABLE", dtype=object),
            "raw_score": np.full(n, np.nan, dtype=np.float64),
            "scorable": np.zeros(n, dtype=bool),
            "reason": np.full(n, clean_reason, dtype=object),
            "state_version": np.full(n, sv_str, dtype=object),
            "abs_time_s": starts.copy(),
            "timing_label": np.full(n, "not_applicable", dtype=object),
            "fallback_used": np.zeros(n, dtype=bool),
            "support_n": np.full(n, np.nan, dtype=np.float64),
            "is_applicable": np.zeros(n, dtype=bool),
            "regime_state": np.full(n, "not_applicable", dtype=object),
            "regime_hint": np.zeros(n, dtype=bool),
            "quarantine_recommended": np.zeros(n, dtype=bool),
        },
        columns=cols,
    )


def _map_cycle_idx_to_pos(bundle_cids: np.ndarray, query_cids: np.ndarray) -> np.ndarray:
    """Map query cycle_idx array to 0-based positions in bundle_cids via vectorized searchsorted."""
    n = int(bundle_cids.size)
    if query_cids.size == 0:
        return np.empty(0, dtype=np.int64)
    if n == 0:
        raise KeyError(f"Unknown cycle_idx in empty bundle: {int(query_cids[0])}")
    if n == 1 or np.all(bundle_cids[1:] > bundle_cids[:-1]):
        pos = np.searchsorted(bundle_cids, query_cids)
        bad = (pos < 0) | (pos >= n)
        if np.any(bad) or not np.all(bundle_cids[pos] == query_cids):
            chk = bad | (bundle_cids[np.clip(pos, 0, n - 1)] != query_cids)
            raise KeyError(f"Unknown cycle_idx in score frame: {int(query_cids[chk][0])}")
        return pos.astype(np.int64, copy=False)
    order = np.argsort(bundle_cids, kind="mergesort")
    sorted_c = bundle_cids[order]
    s_pos = np.searchsorted(sorted_c, query_cids)
    bad = (s_pos < 0) | (s_pos >= n)
    if np.any(bad):
        raise KeyError(f"Unknown cycle_idx in score frame: {int(query_cids[bad][0])}")
    pos = order[s_pos]
    mismatch = bundle_cids[pos] != query_cids
    if np.any(mismatch):
        raise KeyError(f"Unknown cycle_idx in score frame: {int(query_cids[mismatch][0])}")
    return pos.astype(np.int64, copy=False)


def _pair_key_array(cids: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Build packed structured keys (cycle_idx: int64, round(time_s * 1e6): int64) for vectorized np.isin."""
    t_us = np.round(times_s * 1e6).astype(np.int64)
    out = np.empty(cids.size, dtype=np.dtype([("c", np.int64), ("t", np.int64)]))
    out["c"] = cids
    out["t"] = t_us
    return out


def validate_per_time_scores_v2(
    scores_df: pd.DataFrame,
    eval_input: ReplayInputV2 | JointInputBundle,
    config: RouteConfigSpec,
    *,
    require_all_cycles: bool = True,
) -> None:
    """Strictly validate PER_TIME_SCORE_COLUMNS_V2 schema, cycle identity, NaNs, and causality."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    missing = [c for c in PER_TIME_SCORE_COLUMNS_V2 if c not in scores_df.columns]
    if missing:
        raise ValueError(f"Missing required v2 score columns: {missing}")

    if scores_df.empty:
        if bundle.n_cycles > 0 and require_all_cycles:
            raise ValueError("Empty score frame for non-empty ReplayInputV2")
        return

    if bundle.n_cycles == 1 and len(scores_df) <= 128:
        exp_cid = int(bundle.cycles["cycle_idx"].iat[0])
        mc_arr = scores_df["machine"].to_numpy()
        cfg_arr = scores_df["config_id"].to_numpy()
        cidx_arr = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
        if bool(np.all(mc_arr == bundle.machine)) and bool(np.all(cfg_arr == config.config_id)) and bool(np.all(cidx_arr == exp_cid)):
            sc = scores_df["scorable"].to_numpy(dtype=bool)
            raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
            obs_t = scores_df["obs_time_s"].to_numpy(dtype=np.float64)
            arr_t = scores_df["arrival_time_s"].to_numpy(dtype=np.float64)
            if np.any(~np.isfinite(obs_t)):
                raise ValueError("All rows in v2 score frame must have finite obs_time_s")
            if np.any(~np.isfinite(arr_t)):
                raise ValueError("All rows in v2 score frame must have finite arrival_time_s")
            if np.any(arr_t + 1e-9 < obs_t):
                raise ValueError("Causality violation: arrival_time_s < obs_time_s detected")
            for x in scores_df["stage"].to_numpy().tolist():
                if x is None or x == "" or (isinstance(x, float) and math.isnan(x)):
                    raise ValueError("All rows in v2 score frame must provide a non-empty stage")
            for x in scores_df["state_version"].to_numpy().tolist():
                if x is None or x == "" or (isinstance(x, float) and math.isnan(x)):
                    raise ValueError("All rows in v2 score frame must provide a non-empty state_version")
            if np.any(sc & (~np.isfinite(raw))):
                raise ValueError("Rows with scorable=True must have finite raw_score")
            if np.any((~sc) & np.isfinite(raw)):
                raise ValueError("Rows with scorable=False must have NaN raw_score (never 0.0)")
            if np.any(~sc):
                for x in scores_df["reason"].to_numpy()[~sc].tolist():
                    if x is None or x == "" or (isinstance(x, float) and math.isnan(x)):
                        raise ValueError("Rows with scorable=False must provide a non-empty reason string")
            return

    mc_u = pd.unique(scores_df["machine"])
    bad_mc = {str(x) for x in mc_u} - {bundle.machine}
    if bad_mc:
        raise ValueError(f"Unexpected machine values in v2 score frame: {sorted(bad_mc)}")

    cfg_u = pd.unique(scores_df["config_id"])
    bad_cfg = {str(x) for x in cfg_u} - {config.config_id}
    if bad_cfg:
        raise ValueError(f"Unexpected config_id values in v2 score frame: {sorted(bad_cfg)}")

    exp_c = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    got_u = np.unique(scores_df["cycle_idx"].to_numpy(dtype=np.int64))
    exp_u = np.sort(exp_c) if exp_c.size > 1 and not np.all(exp_c[1:] > exp_c[:-1]) else exp_c
    if got_u.size != exp_u.size or not np.array_equal(got_u, exp_u):
        expected_cycles = set(exp_u.tolist())
        got_cycles = set(got_u.tolist())
        extra_cycles = got_cycles - expected_cycles
        if extra_cycles:
            raise ValueError(f"Score frame contains unknown cycle_idx values: {sorted(extra_cycles)[:5]}")
        if require_all_cycles:
            dropped = expected_cycles - got_cycles
            if dropped:
                raise ValueError(
                    f"Score frame omitted {len(dropped)} cycle(s) from bundle (sample: {sorted(dropped)[:5]})"
                )

    sc = scores_df["scorable"].to_numpy(dtype=bool)
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    obs_t = scores_df["obs_time_s"].to_numpy(dtype=np.float64)
    arr_t = scores_df["arrival_time_s"].to_numpy(dtype=np.float64)

    if np.any(~np.isfinite(obs_t)):
        raise ValueError("All rows in v2 score frame must have finite obs_time_s")
    if np.any(~np.isfinite(arr_t)):
        raise ValueError("All rows in v2 score frame must have finite arrival_time_s")
    if np.any(arr_t + 1e-9 < obs_t):
        raise ValueError("Causality violation: arrival_time_s < obs_time_s detected")

    stage_col = scores_df["stage"]
    if stage_col.isna().any() or bool((stage_col == "").any()):
        raise ValueError("All rows in v2 score frame must provide a non-empty stage")

    sv_col = scores_df["state_version"]
    if sv_col.isna().any() or bool((sv_col == "").any()):
        raise ValueError("All rows in v2 score frame must provide a non-empty state_version")

    if np.any(sc & (~np.isfinite(raw))):
        raise ValueError("Rows with scorable=True must have finite raw_score")
    if np.any((~sc) & np.isfinite(raw)):
        raise ValueError("Rows with scorable=False must have NaN raw_score (never 0.0)")

    unsc_mask = ~sc
    if np.any(unsc_mask):
        r_sub = scores_df["reason"].iloc[np.flatnonzero(unsc_mask)]
        if r_sub.isna().any() or bool((r_sub == "").any()):
            raise ValueError("Rows with scorable=False must provide a non-empty reason string")


def adapt_v1_scores_to_v2(
    scores_df: pd.DataFrame,
    eval_input: ReplayInputV2 | JointInputBundle,
    *,
    state_version: str = "v1_compat",
    arrival_delay_s: float = 0.0,
) -> pd.DataFrame:
    """Upgrade a v1 PER_TIME_SCORE_COLUMNS DataFrame to PER_TIME_SCORE_COLUMNS_V2."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    df = scores_df.copy()
    if df.empty:
        cols = list(PER_TIME_SCORE_COLUMNS_V2) + list(OPTIONAL_SCORE_COLUMNS_V2)
        return pd.DataFrame(columns=cols)

    # Map causal arrival_time_s from ReplayInputV2.observations when available.
    obs_t = (
        df["obs_time_s"].to_numpy(dtype=np.float64)
        if "obs_time_s" in df.columns
        else df["abs_time_s"].to_numpy(dtype=np.float64)
    )
    arr_t = obs_t + float(arrival_delay_s)
    if isinstance(eval_input, ReplayInputV2) and eval_input.observations is not None and not eval_input.observations.empty:
        obs_df = eval_input.observations
        arr_map = {
            (int(r.cycle_idx), round(float(r.obs_time_s), 6)): (float(r.arrival_time_s), str(r.stage))
            for r in obs_df[["cycle_idx", "obs_time_s", "arrival_time_s", "stage"]].itertuples(index=False)
        }
        cids_arr = df["cycle_idx"].to_numpy(dtype=np.int64)
        stages_list: list[str] = []
        sc_arr = df["scorable"].to_numpy(dtype=bool)
        rel_arr = df["rel_t0_s"].to_numpy(dtype=np.float64)
        br_arr = df["branch"].astype(str).to_numpy(dtype=object)
        tl_arr = (
            df["timing_label"].fillna("").astype(str).to_numpy(dtype=object)
            if "timing_label" in df.columns
            else np.full(len(df), "", dtype=object)
        )
        for i in range(len(df)):
            hit = arr_map.get((int(cids_arr[i]), round(float(obs_t[i]), 6)))
            if hit is not None:
                arr_t[i] = hit[0]
                stages_list.append(hit[1] if sc_arr[i] else "UNSCORABLE")
            elif not sc_arr[i]:
                stages_list.append("UNSCORABLE")
            elif str(br_arr[i]) == "early_p2_p3" or str(tl_arr[i]) == "causal_online_pre_t0":
                stages_list.append("P2_P3")
            elif math.isfinite(float(rel_arr[i])) and float(rel_arr[i]) >= 0.0:
                stages_list.append("P4A")
            else:
                stages_list.append("P4A")
        stage_arr = np.asarray(stages_list, dtype=object)
    else:
        sc_arr = df["scorable"].to_numpy(dtype=bool)
        rel_arr = df["rel_t0_s"].to_numpy(dtype=np.float64)
        br_arr = df["branch"].astype(str).to_numpy(dtype=object)
        stage_arr = np.where(
            ~sc_arr,
            "UNSCORABLE",
            np.where(
                (br_arr == "early_p2_p3") | (np.isfinite(rel_arr) & (rel_arr < 0.0)),
                "P2_P3",
                "P4A",
            ),
        ).astype(object)

    df["obs_time_s"] = obs_t
    if "arrival_time_s" not in df.columns:
        df["arrival_time_s"] = arr_t
    if "stage" not in df.columns:
        df["stage"] = stage_arr
    if "state_version" not in df.columns:
        df["state_version"] = str(state_version)
    if "abs_time_s" not in df.columns:
        df["abs_time_s"] = obs_t
    if "timing_label" not in df.columns:
        df["timing_label"] = np.where(df["stage"] == "P2_P3", "causal_online_pre_t0", "causal_online_p4a")
    if "fallback_used" not in df.columns:
        df["fallback_used"] = False
    if "support_n" not in df.columns:
        df["support_n"] = float("nan")
    if "is_applicable" not in df.columns:
        df["is_applicable"] = True
    if "regime_state" not in df.columns:
        df["regime_state"] = "not_applicable"
    if "regime_hint" not in df.columns:
        df["regime_hint"] = False
    if "quarantine_recommended" not in df.columns:
        df["quarantine_recommended"] = False
    return df


# ---------------------------------------------------------------------------
# Real-Time Route A Reference (A_rt) & Adapted v1 Route Wrapper
# ---------------------------------------------------------------------------


def make_rt_r20_config(
    config_id: str = "A_rt_r20",
    *,
    obs_mode: str = "all_valid_obs",
    is_default_start: bool = True,
) -> RouteConfigSpec:
    """Create canonical real-time 0..20s temperature-rise Route A configuration."""
    return RouteConfigSpec(
        route="A",
        config_id=config_id,
        input_group="rt_r20",
        is_default_start=is_default_start,
        complexity_dim=1,
        params={"max_tau_s": 20, "obs_mode": obs_mode, "scale_mode": "identity"},
        description=f"Real-time causal running max temp rise over [0, 20]s (obs_mode={obs_mode})",
    )


def make_rt_r30_config(config_id: str = "A_rt_r30") -> RouteConfigSpec:
    """Create non-selectable real-time 0..30s late control Route A configuration."""
    return RouteConfigSpec(
        route="A",
        config_id=config_id,
        input_group="rt_r30",
        is_default_start=False,
        complexity_dim=1,
        params={"max_tau_s": 30, "obs_mode": "all_valid_obs", "scale_mode": "identity", "control_only": True},
        description="Real-time causal running max temp rise over [0, 30]s (late control only)",
    )


class RealTimeRouteAModel:
    """Causal real-time Route A baseline implementing CausalScorerModel.

    At every new valid temperature observation in [0, max_tau_s], updates the running max
    ``T(t0 + tau) - ref_t0`` strictly in arrival order (``arrival_time_s, obs_time_s``) so
    late-arriving telemetry affects only future decision timestamps and never leaks backward.
    """

    route: str = "A"

    def __init__(self, include_fresh_control: bool = True, include_r30_control: bool = True) -> None:
        self._include_fresh = bool(include_fresh_control)
        self._include_r30 = bool(include_r30_control)

    def list_configs(self) -> list[RouteConfigSpec]:
        cfgs = [make_rt_r20_config("A_rt_r20", obs_mode="all_valid_obs", is_default_start=True)]
        if self._include_fresh:
            cfgs.append(make_rt_r20_config("A_rt_r20_fresh", obs_mode="fresh_or_t0", is_default_start=False))
        if self._include_r30:
            cfgs.append(make_rt_r30_config("A_rt_r30"))
        return cfgs

    def fit(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        del seed
        bundle = train_input.bundle
        max_tau = int(config.params.get("max_tau_s", 20))
        obs_mode = str(config.params.get("obs_mode", "all_valid_obs"))
        if max_tau < 0 or max_tau >= bundle.curves.temp_rise.shape[1]:
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_max_tau_{max_tau}",
            )
        if obs_mode not in ("all_valid_obs", "fresh_or_t0"):
            return RouteFitResult(
                route=self.route,
                config=config,
                applicable=False,
                status="not_applicable",
                reason=f"invalid_obs_mode_{obs_mode}",
            )
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=True,
            status="ok",
            reason="ok",
            state={"max_tau_s": max_tau, "obs_mode": obs_mode},
            diagnostics={
                "fit_n": int(bundle.n_cycles),
                "max_tau_s": max_tau,
                "obs_mode": obs_mode,
                "p4a_temp_obs_rate_20": bundle.channel_availability.p4a_temp_obs_rate_20,
            },
        )

    def score(
        self,
        eval_input: ReplayInputV2,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        bundle = eval_input.bundle
        if not fit_result.applicable:
            return build_not_applicable_score_frame_v2(
                eval_input,
                fit_result.config,
                fit_result.reason,
            )

        max_tau = int(fit_result.state["max_tau_s"])
        obs_mode = str(fit_result.state["obs_mode"])
        n = bundle.n_cycles
        width = max_tau + 1
        taus = bundle.curves.p4a_offsets_s[:width]

        obs_mask = bundle.curves.temp_obs_mask[:, :width].copy()
        if obs_mode == "fresh_or_t0":
            fresh_mask = bundle.curves.temp_fresh_mask[:, :width]
            obs_mask &= fresh_mask | (taus[None, :] == 0)

        temp_rise_sl = bundle.curves.temp_rise[:, :width]
        anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
        anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
        cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)

        # Build arrival-time matrix from ReplayInputV2.observations if delayed arrivals exist.
        arrival_mat: np.ndarray | None = None
        has_delayed_arrivals = False
        if eval_input.observations is not None and not eval_input.observations.empty:
            obs_df = eval_input.observations
            arr_s = obs_df["arrival_time_s"].to_numpy(dtype=np.float64)
            obs_s = obs_df["obs_time_s"].to_numpy(dtype=np.float64)
            if np.any(np.abs(arr_s - obs_s) > 1e-6):
                has_delayed_arrivals = True
                arr_lookup = {
                    (int(r.cycle_idx), round(float(r.obs_time_s), 6)): float(r.arrival_time_s)
                    for r in obs_df[["cycle_idx", "obs_time_s", "arrival_time_s"]].itertuples(index=False)
                }
                arrival_mat = anchors[:, None] + taus[None, :].astype(np.float64)
                for i in range(n):
                    if not bool(anchor_valid[i]) or not math.isfinite(float(anchors[i])):
                        continue
                    cid = int(cids[i])
                    for j in range(width):
                        arrival_mat[i, j] = arr_lookup.get(
                            (cid, round(float(anchors[i] + taus[j]), 6)),
                            float(anchors[i] + taus[j]),
                        )

        if has_delayed_arrivals and arrival_mat is not None:
            # Compute causal running max strictly in arrival order (late samples cannot pre-raise earlier ticks).
            score_mat = np.full((n, width), np.nan, dtype=np.float64)
            for i in range(n):
                cols = np.flatnonzero(obs_mask[i] & np.isfinite(temp_rise_sl[i]))
                if cols.size == 0:
                    continue
                order = cols[np.lexsort((taus[cols], arrival_mat[i, cols]))]
                cur_max = -np.inf
                for j in order:
                    val = float(temp_rise_sl[i, j])
                    if val > cur_max:
                        cur_max = val
                    score_mat[i, j] = cur_max
        else:
            # Fast path when arrival_time_s matches device clock obs_time_s.
            if obs_mode == "all_valid_obs":
                score_mat = bundle.curves.running_max_temp_rise[:, :width].copy()
            else:
                score_mat = np.full((n, width), np.nan, dtype=np.float64)
                cur = np.full(n, -np.inf, dtype=np.float64)
                seen = np.zeros(n, dtype=bool)
                for j in range(width):
                    use = obs_mask[:, j] & np.isfinite(temp_rise_sl[:, j])
                    seen |= use
                    cur = np.where(use & (temp_rise_sl[:, j] > cur), temp_rise_sl[:, j], cur)
                    score_mat[use, j] = cur[use]

        anchor_reasons = bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
        ref_temps = bundle.cycles["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64)
        reasons: list[str] = []
        for i in range(n):
            if not anchor_valid[i]:
                ar = str(anchor_reasons[i])
                reasons.append(f"anchor:{ar}" if ar else "anchor:invalid")
            elif not math.isfinite(ref_temps[i]):
                reasons.append("missing_ref_temp")
            else:
                reasons.append(f"missing_temp_in_0_{max_tau}")

        sv = f"{INTERFACE_VERSION_V2}|{fit_result.config.config_id}|obs={obs_mode}"
        return build_per_time_score_frame_v2(
            eval_input,
            fit_result.config.config_id,
            f"p4a_rt_r{max_tau}",
            score_mat,
            obs_mask,
            offsets_s=taus,
            stage="P4A",
            state_version=sv,
            unscorable_reasons=reasons,
            timing_label="causal_online_p4a",
            fallback_used=False,
            support_n=float(fit_result.diagnostics.get("fit_n", float("nan"))),
            is_applicable=True,
            arrival_times_matrix=arrival_mat,
        )


class V1RouteAdapter:
    """Adapter wrapping any v1 JointRouteModel into the v2 CausalScorerModel protocol."""

    def __init__(self, v1_model: JointRouteModel, state_prefix: str = "v1") -> None:
        self._v1 = v1_model
        self.route: str = str(v1_model.route)
        self._state_prefix = str(state_prefix)

    def list_configs(self) -> list[RouteConfigSpec]:
        return self._v1.list_configs()

    def fit(
        self,
        train_input: ReplayInputV2,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        return self._v1.fit(train_input.bundle, config, seed=seed)

    def score(
        self,
        eval_input: ReplayInputV2,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        v1_df = self._v1.score(eval_input.bundle, fit_result)
        validate_per_time_scores(v1_df, eval_input.bundle, fit_result.config)
        sv = f"{self._state_prefix}|{fit_result.config.config_id}|app={int(fit_result.applicable)}"
        return adapt_v1_scores_to_v2(v1_df, eval_input, state_version=sv)


# ---------------------------------------------------------------------------
# Causal Per-Timestamp Fallback Resolution, Scaling, and Aggregation (E0.3)
# ---------------------------------------------------------------------------


def resolve_causal_per_time_scores(
    native_scores_df: pd.DataFrame,
    eval_input: ReplayInputV2,
    config: RouteConfigSpec,
    *,
    allow_fallback: bool = True,
    fallback_max_tau_s: int = 20,
    fallback_obs_mode: str = "all_valid_obs",
) -> pd.DataFrame:
    """Select native vs fallback_A_r20 strictly per timestamp using only current visibility.

    For each cycle and arrival timestamp t:
      - If the primary model has >=1 scorable row at t, emit primary model row(s) only.
      - Else if allow_fallback and 0 <= rel_t0_s <= fallback_max_tau_s and real-time A has
        valid temperature evidence at t, emit fallback_A_r20 row at t.
    Cycles with zero scorable timestamps across both native and fallback emit one explicit
    scorable=False diagnostic row. Fit, calibration, and evaluation execute this exact function.
    """
    nat_v2 = (
        native_scores_df.copy()
        if all(c in native_scores_df.columns for c in PER_TIME_SCORE_COLUMNS_V2)
        else adapt_v1_scores_to_v2(native_scores_df, eval_input)
    )
    if not allow_fallback:
        return nat_v2

    if eval_input.n_cycles == 0:
        return nat_v2

    rt_model = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
    fb_cfg = make_rt_r20_config("A_rt_r20", obs_mode=fallback_obs_mode, is_default_start=True)
    if fallback_max_tau_s != 20:
        fb_cfg = RouteConfigSpec(
            route="A",
            config_id="A_rt_r20",
            input_group="rt_r20",
            is_default_start=True,
            complexity_dim=1,
            params={"max_tau_s": int(fallback_max_tau_s), "obs_mode": fallback_obs_mode, "scale_mode": "identity"},
        )
    fb_fit = rt_model.fit(eval_input, fb_cfg)
    fb_df = rt_model.score(eval_input, fb_fit)
    fb_df["config_id"] = config.config_id
    fb_df["branch"] = "fallback_A_r20"
    fb_df["fallback_used"] = True

    nat_sc_mask = nat_v2["scorable"].to_numpy(dtype=bool)
    nat_sc = nat_v2.loc[nat_sc_mask].copy()
    fb_sc_mask = fb_df["scorable"].to_numpy(dtype=bool)
    fb_sc = fb_df.loc[fb_sc_mask].copy()

    if not nat_sc.empty and not fb_sc.empty:
        nat_keys = _pair_key_array(
            nat_sc["cycle_idx"].to_numpy(dtype=np.int64),
            nat_sc["arrival_time_s"].to_numpy(dtype=np.float64),
        )
        fb_keys = _pair_key_array(
            fb_sc["cycle_idx"].to_numpy(dtype=np.int64),
            fb_sc["arrival_time_s"].to_numpy(dtype=np.float64),
        )
        keep_fb = ~np.isin(fb_keys, nat_keys)
        fb_sc = fb_sc.loc[keep_fb].copy()

    scorable_parts = [p for p in (nat_sc, fb_sc) if not p.empty]
    scorable_df = pd.concat(scorable_parts, ignore_index=True) if scorable_parts else pd.DataFrame(columns=nat_v2.columns)
    scorable_cids = np.unique(scorable_df["cycle_idx"].to_numpy(dtype=np.int64)) if not scorable_df.empty else np.empty(0, dtype=np.int64)

    all_cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    unsc_mask = ~np.isin(all_cids, scorable_cids)

    if not np.any(unsc_mask):
        return scorable_df.sort_values(
            ["cycle_idx", "arrival_time_s", "obs_time_s", "branch"], kind="mergesort"
        ).reset_index(drop=True)

    nat_reason_map: dict[int, str] = {}
    nat_sv_map: dict[int, str] = {}
    for row in nat_v2.loc[~nat_sc_mask, ["cycle_idx", "reason", "state_version"]].itertuples(index=False):
        cid_i = int(row.cycle_idx)
        if cid_i not in nat_reason_map and str(row.reason):
            nat_reason_map[cid_i] = str(row.reason)
        if cid_i not in nat_sv_map and str(row.state_version):
            nat_sv_map[cid_i] = str(row.state_version)

    fb_reason_map: dict[int, str] = {}
    for row in fb_df.loc[~fb_sc_mask, ["cycle_idx", "reason"]].itertuples(index=False):
        cid_i = int(row.cycle_idx)
        if cid_i not in fb_reason_map and str(row.reason):
            fb_reason_map[cid_i] = str(row.reason)

    sub_unsc = eval_input.subset(unsc_mask, split_role=eval_input.split_role, fold_id=eval_input.fold_id)
    sub_cids = sub_unsc.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    sub_starts = sub_unsc.cycles["start_sec"].to_numpy(dtype=np.float64)
    sub_anchors = sub_unsc.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    base_obs = np.where(np.isfinite(sub_anchors), sub_anchors, sub_starts)
    delay_s = 0.0
    if eval_input.observations is not None and not eval_input.observations.empty:
        first_obs = eval_input.observations.drop_duplicates("cycle_idx")
        delay_map = dict(
            zip(
                first_obs["cycle_idx"].to_numpy(dtype=np.int64).tolist(),
                (
                    first_obs["arrival_time_s"].to_numpy(dtype=np.float64)
                    - first_obs["obs_time_s"].to_numpy(dtype=np.float64)
                ).tolist(),
                strict=True,
            )
        )
        arr_vals = np.array([delay_map.get(int(c), delay_s) for c in sub_cids], dtype=np.float64)
    else:
        arr_vals = np.zeros(len(sub_cids), dtype=np.float64)

    comb_reasons = [
        f"{nat_reason_map.get(int(c), 'native_unscorable')}|fallback_A_r20:{fb_reason_map.get(int(c), 'unscorable')}"
        for c in sub_cids
    ]
    svs = [f"{nat_sv_map.get(int(c), INTERFACE_VERSION_V2)}|fb=A_rt_r20" for c in sub_cids]
    n_u = len(sub_cids)
    cols = list(PER_TIME_SCORE_COLUMNS_V2) + list(OPTIONAL_SCORE_COLUMNS_V2)
    unsc_df = pd.DataFrame(
        {
            "machine": np.full(n_u, eval_input.machine, dtype=object),
            "cycle_idx": sub_cids,
            "config_id": np.full(n_u, config.config_id, dtype=object),
            "branch": np.full(n_u, "fallback_A_r20", dtype=object),
            "obs_time_s": base_obs,
            "arrival_time_s": base_obs + arr_vals,
            "rel_t0_s": np.full(n_u, np.nan, dtype=np.float64),
            "stage": np.full(n_u, "UNSCORABLE", dtype=object),
            "raw_score": np.full(n_u, np.nan, dtype=np.float64),
            "scorable": np.zeros(n_u, dtype=bool),
            "reason": np.asarray(comb_reasons, dtype=object),
            "state_version": np.asarray(svs, dtype=object),
            "abs_time_s": base_obs.copy(),
            "timing_label": np.full(n_u, "causal_online_p4a", dtype=object),
            "fallback_used": np.zeros(n_u, dtype=bool),
            "support_n": np.full(n_u, np.nan, dtype=np.float64),
            "is_applicable": np.full(n_u, True, dtype=bool),
            "regime_state": np.full(n_u, "not_applicable", dtype=object),
            "regime_hint": np.zeros(n_u, dtype=bool),
            "quarantine_recommended": np.ones(n_u, dtype=bool),
        },
        columns=cols,
    )
    out = pd.concat([scorable_df, unsc_df], ignore_index=True) if not scorable_df.empty else unsc_df
    return out.sort_values(
        ["cycle_idx", "arrival_time_s", "obs_time_s", "branch"], kind="mergesort"
    ).reset_index(drop=True)


def compute_unified_scores_array_v2(
    scores_df: pd.DataFrame,
    branch_scales: Mapping[str, BranchScaleParams],
) -> np.ndarray:
    """Map raw_score -> unified_score via frozen fit-only branch scalers."""
    n_rows = len(scores_df)
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0:
        return out
    sc = scores_df["scorable"].to_numpy(dtype=bool)
    raw = scores_df["raw_score"].to_numpy(dtype=np.float64)
    br_s = scores_df["branch"]
    br_arr = br_s.to_numpy(dtype=object) if br_s.dtype == object else br_s.astype(str).to_numpy(dtype=object)
    for br_name, bp in branch_scales.items():
        if not bp.active:
            continue
        m = (br_arr == br_name) & sc & np.isfinite(raw)
        if np.any(m):
            out[m] = raw[m] if bp.mode == "identity" else ((raw[m] - bp.center) / bp.scale)
    return out


def compute_whole_cycle_max_scores_v2(
    scores_df: pd.DataFrame,
    eval_input: ReplayInputV2 | JointInputBundle,
    branch_scales: Mapping[str, BranchScaleParams],
) -> np.ndarray:
    """Compute per-cycle maximum unified score across all scorable timestamps and branches."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    n = bundle.n_cycles
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or scores_df.empty:
        return out
    u_score = compute_unified_scores_array_v2(scores_df, branch_scales)
    ok = np.isfinite(u_score)
    if not np.any(ok):
        return out
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    sc_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
    pos = _map_cycle_idx_to_pos(cids, sc_cids[ok])
    buf = np.full(n, -np.inf, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    np.maximum.at(buf, pos, u_score[ok])
    seen[pos] = True
    out[seen] = buf[seen]
    return out


def calibrate_joint_scores_v2(
    fit_scores_df: pd.DataFrame,
    cal_scores_df: pd.DataFrame,
    fit_input: ReplayInputV2 | JointInputBundle,
    cal_input: ReplayInputV2 | JointInputBundle,
    config: RouteConfigSpec,
    cfg: Mapping[str, Any],
    *,
    fit_applicable: bool = True,
    with_fallback: bool = False,
    prior_valid_calibration: JointCalibrationState | None = None,
    fold_id: int = 0,
) -> JointCalibrationState:
    """Fit per-branch scaling on fit_input and calibrate H0 order-statistic threshold on cal_input."""
    fit_b = fit_input.bundle if isinstance(fit_input, ReplayInputV2) else fit_input
    cal_b = cal_input.bundle if isinstance(cal_input, ReplayInputV2) else cal_input
    ccfg = cfg["calibration"]
    alpha = float(ccfg["alpha"])
    min_cal_n = int(ccfg["min_cal_rank_n"])
    allow_carry = bool(ccfg.get("allow_prior_threshold_carryforward", True))

    scale_mode = _resolve_scale_mode(config, with_fallback, fit_scores_df)
    version_key = f"{fit_b.machine}|{config.route}|{config.config_id}|{scale_mode}|fb={int(with_fallback)}"

    if not fit_applicable and not with_fallback:
        return JointCalibrationState(
            machine=fit_b.machine,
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
        fit_b,
        cfg,
        scale_mode=scale_mode,
        extra_fallback_r20=with_fallback,
    )
    cal_max = compute_whole_cycle_max_scores_v2(cal_scores_df, cal_b, branch_scales)
    thr, n_cal, rank, suff = calibrate_order_stat_threshold(cal_max, alpha, min_cal_n)

    if suff and math.isfinite(thr):
        return JointCalibrationState(
            machine=fit_b.machine,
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
            machine=fit_b.machine,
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
        machine=fit_b.machine,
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


@dataclass(frozen=True)
class PreparedScoreFrameV2:
    """Pre-extracted vectorized column arrays avoiding repeated DataFrame scans across policies/cutoffs."""

    empty: bool
    pos: np.ndarray
    u_score: np.ndarray
    rel_t0: np.ndarray
    obs_t: np.ndarray
    arr_t: np.ndarray
    stages: np.ndarray
    branches: np.ndarray
    sv_rows: np.ndarray
    sv_constant: str | None
    tlbl: np.ndarray
    fb_row: np.ndarray
    reasons: np.ndarray | None
    raw_df: pd.DataFrame


def prepare_score_frame_v2(
    scores_df: pd.DataFrame,
    eval_input: ReplayInputV2 | JointInputBundle,
    branch_scales: Mapping[str, BranchScaleParams],
) -> PreparedScoreFrameV2:
    """Extract and index v2 score columns ONCE for repeated threshold/cutoff aggregation."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    v2_df = (
        scores_df
        if all(c in scores_df.columns for c in PER_TIME_SCORE_COLUMNS_V2)
        else adapt_v1_scores_to_v2(scores_df, eval_input)
    )
    if v2_df.empty or bundle.n_cycles == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        empty_o = np.empty(0, dtype=object)
        return PreparedScoreFrameV2(
            empty=True,
            pos=np.empty(0, dtype=np.int64),
            u_score=empty_f,
            rel_t0=empty_f,
            obs_t=empty_f,
            arr_t=empty_f,
            stages=empty_o,
            branches=empty_o,
            sv_rows=empty_o,
            sv_constant=None,
            tlbl=empty_o,
            fb_row=empty_b,
            reasons=None,
            raw_df=v2_df,
        )
    sc_cids = v2_df["cycle_idx"].to_numpy(dtype=np.int64)
    pos = _map_cycle_idx_to_pos(cids, sc_cids)
    u_score = compute_unified_scores_array_v2(v2_df, branch_scales)
    rel_t0 = v2_df["rel_t0_s"].to_numpy(dtype=np.float64)
    obs_t = v2_df["obs_time_s"].to_numpy(dtype=np.float64)
    arr_t = v2_df["arrival_time_s"].to_numpy(dtype=np.float64)
    stages = v2_df["stage"].to_numpy(dtype=object)
    branches = v2_df["branch"].to_numpy(dtype=object)
    sv_u = pd.unique(v2_df["state_version"])
    sv_constant = str(sv_u[0]) if len(sv_u) == 1 else None
    sv_rows = np.empty(0, dtype=object) if sv_constant is not None else v2_df["state_version"].to_numpy(dtype=object)
    tlbl = (
        v2_df["timing_label"].fillna("").to_numpy(dtype=object)
        if "timing_label" in v2_df.columns
        else np.where(np.isfinite(rel_t0) & (rel_t0 < 0.0), "causal_online_pre_t0", "causal_online_p4a")
    )
    fb_row = branches == "fallback_A_r20"
    return PreparedScoreFrameV2(
        empty=False,
        pos=pos,
        u_score=u_score,
        rel_t0=rel_t0,
        obs_t=obs_t,
        arr_t=arr_t,
        stages=stages,
        branches=branches,
        sv_rows=sv_rows,
        sv_constant=sv_constant,
        tlbl=tlbl,
        fb_row=fb_row,
        reasons=None,
        raw_df=v2_df,
    )


def aggregate_cycle_decisions_v2(
    scores_df: pd.DataFrame,
    eval_input: ReplayInputV2 | JointInputBundle,
    calibration: JointCalibrationState,
    *,
    max_rel_t0_s: float | None = None,
    max_arrival_rel_t0_s: float | None = None,
    thresholds_by_cycle: np.ndarray | None = None,
    state_versions_by_cycle: np.ndarray | None = None,
    _prepared: PreparedScoreFrameV2 | None = None,
) -> CycleDecisionV2:
    """Aggregate v2 per-timestamp scores into irreversible chronological cycle decisions."""
    bundle = eval_input.bundle if isinstance(eval_input, ReplayInputV2) else eval_input
    n = bundle.n_cycles
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    if thresholds_by_cycle is not None:
        thr_arr = np.asarray(thresholds_by_cycle, dtype=np.float64)
        if thr_arr.shape != (n,):
            raise ValueError(f"thresholds_by_cycle shape {thr_arr.shape} != ({n},)")
        scalar_thr = float(thr_arr[-1]) if n > 0 and np.all(thr_arr == thr_arr[0]) else float("nan")
    else:
        scalar_thr = float(calibration.threshold)
        thr_arr = np.full(n, scalar_thr, dtype=np.float64)

    sv_arr = (
        np.asarray(state_versions_by_cycle, dtype=object)
        if state_versions_by_cycle is not None
        else np.full(n, INTERFACE_VERSION_V2, dtype=object)
    )

    max_score = np.full(n, np.nan, dtype=np.float64)
    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    first_rel = np.full(n, np.nan, dtype=np.float64)
    first_obs = np.full(n, np.nan, dtype=np.float64)
    first_arr = np.full(n, np.nan, dtype=np.float64)
    first_stage = np.full(n, "none", dtype=object)
    first_branch = np.full(n, "none", dtype=object)
    first_tlbl = np.full(n, "none", dtype=object)
    trigger_src = np.full(n, "none", dtype=object)
    cycle_fb = np.zeros(n, dtype=bool)
    unsc_reason = np.full(n, "", dtype=object)

    if n == 0:
        return CycleDecisionV2(
            machine=bundle.machine,
            route=calibration.route,
            config_id=calibration.config_id,
            cycle_idx=cids,
            scorable=scorable,
            alarm=alarm,
            decision_status=np.empty(0, dtype=object),
            max_score=max_score,
            first_alarm_rel_t0_s=first_rel,
            first_alarm_obs_time_s=first_obs,
            first_alarm_arrival_time_s=first_arr,
            first_alarm_abs_time_s=first_obs,
            first_alarm_stage=first_stage,
            first_alarm_branch=first_branch,
            first_alarm_timing_label=first_tlbl,
            trigger_source=trigger_src,
            fallback_used=cycle_fb,
            unscorable_reason=unsc_reason,
            thresholds=thr_arr,
            threshold=scalar_thr,
            state_versions=sv_arr,
            calibration_status=calibration.calibration_status,
            rank_resolution_sufficient=calibration.rank_resolution_sufficient,
        )

    if n == 1 and _prepared is None:
        v2_df = (
            scores_df
            if all(c in scores_df.columns for c in PER_TIME_SCORE_COLUMNS_V2)
            else adapt_v1_scores_to_v2(scores_df, eval_input)
        )
        if not v2_df.empty:
            sc_cids = v2_df["cycle_idx"].to_numpy(dtype=np.int64)
            bad_cid = sc_cids != cids[0]
            if np.any(bad_cid):
                raise KeyError(f"Unknown cycle_idx in score frame: {int(sc_cids[bad_cid][0])}")
            u_score = compute_unified_scores_array_v2(v2_df, calibration.branch_scales)
            valid_sc = np.isfinite(u_score)
            anch0 = float(anchors[0])
            anch0_fin = math.isfinite(anch0)
            rel_t0 = v2_df["rel_t0_s"].to_numpy(dtype=np.float64)
            obs_t = v2_df["obs_time_s"].to_numpy(dtype=np.float64)
            arr_t = v2_df["arrival_time_s"].to_numpy(dtype=np.float64)
            stages = v2_df["stage"].to_numpy(dtype=object)
            branches = v2_df["branch"].to_numpy(dtype=object)

            if max_rel_t0_s is not None:
                cut = float(max_rel_t0_s)
                if anch0_fin:
                    in_cut = (np.isfinite(rel_t0) & (rel_t0 <= cut)) | (obs_t <= anch0 + cut)
                else:
                    in_cut = (np.isfinite(rel_t0) & (rel_t0 <= cut)) | ((stages != "P4A") & (stages != "B_P4B"))
                valid_sc &= in_cut
            if max_arrival_rel_t0_s is not None:
                cut_a = float(max_arrival_rel_t0_s)
                if anch0_fin:
                    in_arr_cut = arr_t <= anch0 + cut_a
                else:
                    in_arr_cut = (stages != "P4A") & (stages != "B_P4B")
                valid_sc &= in_arr_cut

            ok_idx = np.flatnonzero(valid_sc)
            if ok_idx.size > 0:
                scorable[0] = True
                max_score[0] = float(np.max(u_score[ok_idx]))
                if np.any(branches[ok_idx] == "fallback_A_r20"):
                    cycle_fb[0] = True
                sv_rows = v2_df["state_version"].to_numpy(dtype=object) if state_versions_by_cycle is None else None
                if sv_rows is not None:
                    sv_arr[0] = str(sv_rows[ok_idx[-1]])
                t0_thr = float(thr_arr[0])
                if math.isfinite(t0_thr):
                    hit_sub = u_score[ok_idx] > t0_thr
                    if np.any(hit_sub):
                        h_idx = ok_idx[hit_sub]
                        if h_idx.size == 1:
                            chosen = int(h_idx[0])
                        else:
                            h_arr = np.nan_to_num(arr_t[h_idx], nan=1e18)
                            h_obs = np.nan_to_num(obs_t[h_idx], nan=1e18)
                            h_rel = np.nan_to_num(rel_t0[h_idx], nan=-1e9)
                            h_br = branches[h_idx].astype(str)
                            chosen = int(h_idx[np.lexsort((h_br, h_rel, h_obs, h_arr))[0]])
                        alarm[0] = True
                        first_rel[0] = rel_t0[chosen]
                        first_obs[0] = obs_t[chosen]
                        first_arr[0] = arr_t[chosen]
                        first_stage[0] = stages[chosen]
                        first_branch[0] = branches[chosen]
                        first_tlbl[0] = (
                            v2_df["timing_label"].fillna("").to_numpy(dtype=object)[chosen]
                            if "timing_label" in v2_df.columns
                            else ("causal_online_pre_t0" if (math.isfinite(float(rel_t0[chosen])) and float(rel_t0[chosen]) < 0.0) else "causal_online_p4a")
                        )
                        if sv_rows is not None:
                            sv_arr[0] = sv_rows[chosen]
                        trigger_src[0] = "fallback_A_r20" if branches[chosen] == "fallback_A_r20" else "native"
            else:
                sub_reasons = v2_df["reason"].fillna("").astype(str).to_numpy(dtype=object)
                non_empty_m = sub_reasons != ""
                if np.any(non_empty_m):
                    ne_rows = np.flatnonzero(non_empty_m)
                    if ne_rows.size == 1:
                        unsc_reason[0] = str(sub_reasons[ne_rows[0]])
                    else:
                        ne_arr = np.nan_to_num(arr_t[ne_rows], nan=1e18)
                        ne_obs = np.nan_to_num(obs_t[ne_rows], nan=1e18)
                        ne_br = branches[ne_rows].astype(str)
                        chosen_r = int(ne_rows[np.lexsort((ne_br, ne_obs, ne_arr))[0]])
                        unsc_reason[0] = str(sub_reasons[chosen_r])
        if not scorable[0] and not unsc_reason[0]:
            unsc_reason[0] = "no_observation_by_cutoff" if (max_rel_t0_s is not None or max_arrival_rel_t0_s is not None) else "unscorable"
        status0 = np.array(["suspected_leak" if alarm[0] else ("normal" if scorable[0] else "insufficient_info")], dtype=object)
        return CycleDecisionV2(
            machine=bundle.machine,
            route=calibration.route,
            config_id=calibration.config_id,
            cycle_idx=cids,
            scorable=scorable,
            alarm=alarm,
            decision_status=status0,
            max_score=max_score,
            first_alarm_rel_t0_s=first_rel,
            first_alarm_obs_time_s=first_obs,
            first_alarm_arrival_time_s=first_arr,
            first_alarm_abs_time_s=first_obs,
            first_alarm_stage=first_stage,
            first_alarm_branch=first_branch,
            first_alarm_timing_label=first_tlbl,
            trigger_source=trigger_src,
            fallback_used=cycle_fb,
            unscorable_reason=unsc_reason,
            thresholds=thr_arr,
            threshold=scalar_thr,
            state_versions=sv_arr,
            calibration_status=calibration.calibration_status,
            rank_resolution_sufficient=calibration.rank_resolution_sufficient,
        )

    prep = (
        _prepared
        if _prepared is not None
        else prepare_score_frame_v2(scores_df, eval_input, calibration.branch_scales)
    )
    if not prep.empty:
        pos = prep.pos
        u_score = prep.u_score
        rel_t0 = prep.rel_t0
        obs_t = prep.obs_t
        arr_t = prep.arr_t
        stages = prep.stages
        branches = prep.branches
        sv_rows = prep.sv_rows
        tlbl = prep.tlbl
        fb_row = prep.fb_row

        valid_sc = np.isfinite(u_score)
        row_anchor = anchors[pos]
        if max_rel_t0_s is not None:
            cut = float(max_rel_t0_s)
            in_cut = (
                (np.isfinite(rel_t0) & (rel_t0 <= cut))
                | (np.isfinite(row_anchor) & (obs_t <= row_anchor + cut))
                | ((~np.isfinite(row_anchor)) & (stages != "P4A") & (stages != "B_P4B"))
            )
            valid_sc &= in_cut
        if max_arrival_rel_t0_s is not None:
            cut_a = float(max_arrival_rel_t0_s)
            in_arr_cut = (
                (np.isfinite(row_anchor) & (arr_t <= row_anchor + cut_a))
                | ((~np.isfinite(row_anchor)) & (stages != "P4A") & (stages != "B_P4B"))
            )
            valid_sc &= in_arr_cut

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
            if state_versions_by_cycle is None:
                if prep.sv_constant is not None:
                    sv_arr[p_ok] = prep.sv_constant
                else:
                    u_p, last_rev = np.unique(p_ok[::-1], return_index=True)
                    orig_pos = ok_idx[ok_idx.size - 1 - last_rev]
                    sv_arr[u_p] = sv_rows[orig_pos]

            row_thr = thr_arr[p_ok]
            hit_mask = np.isfinite(row_thr) & (u_score[ok_idx] > row_thr)
            hit_idx = ok_idx[hit_mask]
            if hit_idx.size > 0:
                h_pos = pos[hit_idx]
                h_arr = np.nan_to_num(arr_t[hit_idx], nan=1e18)
                h_obs = np.nan_to_num(obs_t[hit_idx], nan=1e18)
                h_rel = np.nan_to_num(rel_t0[hit_idx], nan=-1e9)
                h_br = branches[hit_idx].astype(str)
                # Irreversible chronological first crossing sorted by (cycle, arrival_time, obs_time, rel_t0, branch).
                order = np.lexsort((h_br, h_rel, h_obs, h_arr, h_pos))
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
                first_stage[chosen_pos] = stages[chosen_rows]
                first_branch[chosen_pos] = branches[chosen_rows]
                first_tlbl[chosen_pos] = tlbl[chosen_rows]
                if state_versions_by_cycle is None and prep.sv_constant is None:
                    sv_arr[chosen_pos] = sv_rows[chosen_rows]
                is_fb_trig = branches[chosen_rows] == "fallback_A_r20"
                trigger_src[chosen_pos] = np.where(is_fb_trig, "fallback_A_r20", "native")

        unsc_pos_arr = np.flatnonzero(~scorable)
        if unsc_pos_arr.size > 0:
            in_unsc_rows = np.flatnonzero(np.isin(pos, unsc_pos_arr))
            if in_unsc_rows.size > 0:
                sub_reasons = prep.raw_df["reason"].iloc[in_unsc_rows].fillna("").astype(str).to_numpy(dtype=object)
                non_empty_m = sub_reasons != ""
                if np.any(non_empty_m):
                    ne_rows = in_unsc_rows[non_empty_m]
                    ne_pos = pos[ne_rows]
                    ne_arr = np.nan_to_num(arr_t[ne_rows], nan=1e18)
                    ne_obs = np.nan_to_num(obs_t[ne_rows], nan=1e18)
                    ne_br = branches[ne_rows].astype(str)
                    ne_ord = np.lexsort((ne_br, ne_obs, ne_arr, ne_pos))
                    for pi_val, r_val in zip(ne_pos[ne_ord].tolist(), sub_reasons[non_empty_m][ne_ord].tolist(), strict=True):
                        if r_val and not unsc_reason[pi_val]:
                            unsc_reason[pi_val] = str(r_val)

    default_unsc = "no_observation_by_cutoff" if (max_rel_t0_s is not None or max_arrival_rel_t0_s is not None) else "unscorable"
    for i in np.flatnonzero(~scorable):
        if not unsc_reason[i]:
            unsc_reason[i] = default_unsc

    status = np.where(alarm, "suspected_leak", np.where(scorable, "normal", "insufficient_info"))
    return CycleDecisionV2(
        machine=bundle.machine,
        route=calibration.route,
        config_id=calibration.config_id,
        cycle_idx=cids,
        scorable=scorable,
        alarm=alarm,
        decision_status=status.astype(object),
        max_score=max_score,
        first_alarm_rel_t0_s=first_rel,
        first_alarm_obs_time_s=first_obs,
        first_alarm_arrival_time_s=first_arr,
        first_alarm_abs_time_s=first_obs,
        first_alarm_stage=first_stage,
        first_alarm_branch=first_branch,
        first_alarm_timing_label=first_tlbl,
        trigger_source=trigger_src,
        fallback_used=cycle_fb,
        unscorable_reason=unsc_reason,
        thresholds=thr_arr,
        threshold=scalar_thr,
        state_versions=sv_arr,
        calibration_status=calibration.calibration_status,
        rank_resolution_sufficient=calibration.rank_resolution_sufficient,
    )


class FixedThresholdPolicy:
    """Default T0 fixed-H0 threshold policy implementing AdaptiveThresholdPolicy (reference for B)."""

    def list_policies(self) -> list[ThresholdPolicySpec]:
        return [
            ThresholdPolicySpec(
                policy_id="T0_fixed_h0",
                mode="fixed_h0",
                window_w=0,
                alpha=0.005,
                min_cal_rank_n=199,
                quarantine_alarms=True,
                quarantine_unscorable=True,
                description="Fixed order-statistic H0 baseline threshold policy.",
            )
        ]

    def init_state(
        self,
        machine: str,
        config_id: str,
        cal_scores: np.ndarray,
        init_history_scores: np.ndarray,
        version_key: str,
        policy_spec: ThresholdPolicySpec,
        *,
        prior_valid_state: ThresholdState | None = None,
    ) -> ThresholdState:
        del init_history_scores
        thr, n_cal, rank, suff = calibrate_order_stat_threshold(
            np.asarray(cal_scores, dtype=np.float64),
            float(policy_spec.alpha),
            int(policy_spec.min_cal_rank_n),
        )
        carried_from = None
        if suff and math.isfinite(thr):
            h0_status = "calibrated"
        elif (
            prior_valid_state is not None
            and prior_valid_state.version_key == version_key
            and prior_valid_state.h0_rank_sufficient
            and math.isfinite(prior_valid_state.h0_threshold)
        ):
            thr = prior_valid_state.h0_threshold
            h0_status = "carried_forward"
            carried_from = prior_valid_state.extra.get("fold_id")
        else:
            thr = float("nan")
            h0_status = "insufficient_calibration_samples"

        sv = f"{INTERFACE_VERSION_V2}|{policy_spec.policy_id}|{h0_status}|n={n_cal}"
        return ThresholdState(
            machine=machine,
            config_id=config_id,
            policy_spec=policy_spec,
            version_key=version_key,
            h0_threshold=thr,
            h0_cal_n=n_cal,
            h0_cal_rank=rank,
            h0_rank_sufficient=suff,
            h0_status=h0_status,
            history_scores=(),
            state_version=sv,
            carried_from_fold_id=carried_from,
        )

    def get_threshold(self, state: ThresholdState) -> ThresholdDecision:
        return ThresholdDecision(
            policy_id=state.policy_spec.policy_id,
            threshold=state.h0_threshold,
            status=state.h0_status,
            state_version=state.state_version,
            reason=state.h0_status,
            history_len=len(state.history_scores),
            h0_threshold=state.h0_threshold,
        )

    def update(
        self,
        state: ThresholdState,
        cycle_score: float,
        scorable: bool,
        alarm: bool,
        *,
        cycle_idx: int = -1,
        quarantine_override: bool | None = None,
    ) -> ThresholdState:
        del cycle_score, cycle_idx, quarantine_override
        return ThresholdState(
            machine=state.machine,
            config_id=state.config_id,
            policy_spec=state.policy_spec,
            version_key=state.version_key,
            h0_threshold=state.h0_threshold,
            h0_cal_n=state.h0_cal_n,
            h0_cal_rank=state.h0_cal_rank,
            h0_rank_sufficient=state.h0_rank_sufficient,
            h0_status=state.h0_status,
            history_scores=state.history_scores,
            state_version=state.state_version,
            step_count=state.step_count + 1,
            quarantined_alarm_count=state.quarantined_alarm_count + int(bool(alarm)),
            quarantined_unscorable_count=state.quarantined_unscorable_count + int(not bool(scorable)),
            admitted_count=state.admitted_count,
            carried_from_fold_id=state.carried_from_fold_id,
            extra=dict(state.extra),
        )


def run_online_replay_v2(
    train_input: ReplayInputV2,
    cal_input: ReplayInputV2,
    eval_input: ReplayInputV2,
    model: CausalScorerModel | StreamingRegimeModel,
    config: RouteConfigSpec,
    cfg: Mapping[str, Any],
    *,
    threshold_policy: AdaptiveThresholdPolicy | None = None,
    threshold_spec: ThresholdPolicySpec | None = None,
    with_fallback: bool = False,
    seed: int = 42,
    fold_id: int = 0,
    prior_valid_calibration: JointCalibrationState | None = None,
    prior_threshold_state: ThresholdState | None = None,
    init_history_scores: np.ndarray | None = None,
    visible_feedback_by_cycle: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """Run causal online replay across train -> cal -> eval for any v2 CausalScorer or StreamingRegimeModel."""
    if threshold_policy is None:
        threshold_policy = FixedThresholdPolicy()
    if threshold_spec is None:
        threshold_spec = threshold_policy.list_policies()[0]

    is_streaming = isinstance(model, StreamingRegimeModel) and not isinstance(model, CausalScorerModel)
    regime_timeline_rows: list[dict[str, Any]] = []
    threshold_timeline_rows: list[dict[str, Any]] = []

    if not is_streaming:
        assert isinstance(model, CausalScorerModel)
        fit_res = model.fit(train_input, config, seed=seed)
        train_sc = model.score(train_input, fit_res)
        validate_per_time_scores_v2(train_sc, train_input, config)
        cal_sc = model.score(cal_input, fit_res)
        validate_per_time_scores_v2(cal_sc, cal_input, config)
        eval_sc = model.score(eval_input, fit_res)
        validate_per_time_scores_v2(eval_sc, eval_input, config)

        if with_fallback and config.route != "A":
            train_sc = resolve_causal_per_time_scores(train_sc, train_input, config, allow_fallback=True)
            cal_sc = resolve_causal_per_time_scores(cal_sc, cal_input, config, allow_fallback=True)
            eval_sc = resolve_causal_per_time_scores(eval_sc, eval_input, config, allow_fallback=True)
            validate_per_time_scores_v2(eval_sc, eval_input, config)

        cal_state = calibrate_joint_scores_v2(
            train_sc,
            cal_sc,
            train_input,
            cal_input,
            config,
            cfg,
            fit_applicable=fit_res.applicable,
            with_fallback=with_fallback,
            prior_valid_calibration=prior_valid_calibration,
            fold_id=fold_id,
        )
        cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_input, cal_state.branch_scales)
        if init_history_scores is None:
            tr_max = compute_whole_cycle_max_scores_v2(train_sc, train_input, cal_state.branch_scales)
            hist_init = np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])
        else:
            hist_init = np.asarray(init_history_scores, dtype=np.float64)

        t_state = threshold_policy.init_state(
            eval_input.machine,
            config.config_id,
            cal_max,
            hist_init,
            cal_state.version_key,
            threshold_spec,
            prior_valid_state=prior_threshold_state,
        )

        n_eval = eval_input.n_cycles
        if threshold_spec.mode == "fixed_h0":
            td = threshold_policy.get_threshold(t_state)
            thr_arr = np.full(n_eval, td.threshold, dtype=np.float64)
            sv_arr = np.full(n_eval, td.state_version, dtype=object)
            dec = aggregate_cycle_decisions_v2(
                eval_sc,
                eval_input,
                cal_state,
                thresholds_by_cycle=thr_arr,
                state_versions_by_cycle=sv_arr,
            )
            for i in range(n_eval):
                cid = int(dec.cycle_idx[i])
                td_i = threshold_policy.get_threshold(t_state)
                threshold_timeline_rows.append(
                    {
                        "machine": eval_input.machine,
                        "config_id": config.config_id,
                        "policy_id": threshold_spec.policy_id,
                        "cycle_idx": cid,
                        "threshold": td_i.threshold,
                        "status": td_i.status,
                        "history_len": td_i.history_len,
                        "state_version": td_i.state_version,
                        "reason": td_i.reason,
                    }
                )
                t_state = threshold_policy.update(
                    t_state,
                    float(dec.max_score[i]),
                    bool(dec.scorable[i]),
                    bool(dec.alarm[i]),
                    cycle_idx=cid,
                )
        else:
            pre_dec = aggregate_cycle_decisions_v2(eval_sc, eval_input, cal_state)
            eval_cids = pre_dec.cycle_idx
            thr_arr = np.full(n_eval, np.nan, dtype=np.float64)
            sv_arr = np.full(n_eval, "", dtype=object)
            for i in range(n_eval):
                cid = int(eval_cids[i])
                td_i = threshold_policy.get_threshold(t_state)
                thr_i = float(td_i.threshold)
                thr_arr[i] = thr_i
                sv_arr[i] = td_i.state_version
                threshold_timeline_rows.append(
                    {
                        "machine": eval_input.machine,
                        "config_id": config.config_id,
                        "policy_id": threshold_spec.policy_id,
                        "cycle_idx": cid,
                        "threshold": thr_i,
                        "status": td_i.status,
                        "history_len": td_i.history_len,
                        "state_version": td_i.state_version,
                        "reason": td_i.reason,
                    }
                )
                sc_i = bool(pre_dec.scorable[i])
                max_i = float(pre_dec.max_score[i])
                al_i = bool(sc_i and math.isfinite(thr_i) and max_i > thr_i)
                t_state = threshold_policy.update(
                    t_state,
                    max_i,
                    sc_i,
                    al_i,
                    cycle_idx=cid,
                )
            dec = aggregate_cycle_decisions_v2(
                eval_sc,
                eval_input,
                cal_state,
                thresholds_by_cycle=thr_arr,
                state_versions_by_cycle=sv_arr,
            )

        return {
            "fit_result": fit_res,
            "calibration": cal_state,
            "decisions": dec,
            "eval_scores": eval_sc,
            "threshold_state": t_state,
            "threshold_timeline": pd.DataFrame(threshold_timeline_rows),
            "regime_timeline": pd.DataFrame(regime_timeline_rows),
        }

    # StreamingRegimeModel path (Group D / E4 integration).
    assert isinstance(model, StreamingRegimeModel)
    r_state = model.fit_long_term(train_input, config, seed=seed)
    tr_frames: list[pd.DataFrame] = []
    for one_tr in train_input.iter_single_cycle_inputs(split_role="fit", fold_id=fold_id):
        sc_df, _ = model.score_cycle(one_tr, r_state)
        validate_per_time_scores_v2(sc_df, one_tr, config)
        tr_frames.append(sc_df)
    train_sc = pd.concat(tr_frames, ignore_index=True) if tr_frames else build_not_applicable_score_frame_v2(train_input, config, "empty_train")

    cal_frames: list[pd.DataFrame] = []
    for one_cal in cal_input.iter_single_cycle_inputs(split_role="cal", fold_id=fold_id):
        sc_df, _ = model.score_cycle(one_cal, r_state)
        validate_per_time_scores_v2(sc_df, one_cal, config)
        cal_frames.append(sc_df)
    cal_sc = pd.concat(cal_frames, ignore_index=True) if cal_frames else build_not_applicable_score_frame_v2(cal_input, config, "empty_cal")

    if with_fallback and config.route != "A":
        train_sc = resolve_causal_per_time_scores(train_sc, train_input, config, allow_fallback=True)
        cal_sc = resolve_causal_per_time_scores(cal_sc, cal_input, config, allow_fallback=True)

    cal_state = calibrate_joint_scores_v2(
        train_sc,
        cal_sc,
        train_input,
        cal_input,
        config,
        cfg,
        fit_applicable=r_state.applicable,
        with_fallback=with_fallback,
        prior_valid_calibration=prior_valid_calibration,
        fold_id=fold_id,
    )
    cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_input, cal_state.branch_scales)
    if init_history_scores is None:
        tr_max = compute_whole_cycle_max_scores_v2(train_sc, train_input, cal_state.branch_scales)
        hist_init = np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])
    else:
        hist_init = np.asarray(init_history_scores, dtype=np.float64)

    t_state = threshold_policy.init_state(
        eval_input.machine,
        config.config_id,
        cal_max,
        hist_init,
        cal_state.version_key,
        threshold_spec,
        prior_valid_state=prior_threshold_state,
    )

    n_eval = eval_input.n_cycles
    eval_frames: list[pd.DataFrame] = []
    thr_arr = np.full(n_eval, np.nan, dtype=np.float64)
    sv_arr = np.full(n_eval, "", dtype=object)
    for i, one_ev in enumerate(eval_input.iter_single_cycle_inputs(split_role="eval", fold_id=fold_id)):
        cid = int(one_ev.cycles["cycle_idx"].iloc[0])
        td_i = threshold_policy.get_threshold(t_state)
        thr_arr[i] = td_i.threshold

        sc_df, r_meta = model.score_cycle(one_ev, r_state)
        validate_per_time_scores_v2(sc_df, one_ev, config)
        if with_fallback and config.route != "A":
            sc_df = resolve_causal_per_time_scores(sc_df, one_ev, config, allow_fallback=True)
        eval_frames.append(sc_df)
        sv_arr[i] = f"{td_i.state_version}|{r_meta.state_version}"

        one_dec = aggregate_cycle_decisions_v2(
            sc_df,
            one_ev,
            cal_state,
            thresholds_by_cycle=np.array([td_i.threshold], dtype=np.float64),
            state_versions_by_cycle=np.array([sv_arr[i]], dtype=object),
        )
        vis_y = visible_feedback_by_cycle.get(cid) if visible_feedback_by_cycle is not None else None
        r_state, r_upd = model.update_after_cycle(r_state, one_ev, one_dec, visible_feedback_y=vis_y)
        t_state = threshold_policy.update(
            t_state,
            float(one_dec.max_score[0]),
            bool(one_dec.scorable[0]),
            bool(one_dec.alarm[0]),
            cycle_idx=cid,
        )
        threshold_timeline_rows.append(
            {
                "machine": eval_input.machine,
                "config_id": config.config_id,
                "policy_id": threshold_spec.policy_id,
                "cycle_idx": cid,
                "threshold": td_i.threshold,
                "status": td_i.status,
                "history_len": td_i.history_len,
                "state_version": td_i.state_version,
                "reason": td_i.reason,
            }
        )
        regime_timeline_rows.append(
            {
                "machine": eval_input.machine,
                "config_id": config.config_id,
                "cycle_idx": cid,
                "regime_status": r_meta.regime_status,
                "regime_hint": r_meta.regime_hint,
                "active_ref_mode": r_meta.active_ref_mode,
                "n_deviating_metrics": r_meta.n_deviating_metrics,
                "recent_deviations_in_5": r_meta.recent_deviations_in_5,
                "update_action": r_upd.action,
                "admitted_to_short": r_upd.admitted_to_short,
                "short_queue_len": r_upd.short_queue_len_after,
                "state_version": r_upd.state_version_after,
                "reason": r_upd.reason,
            }
        )

    eval_sc = pd.concat(eval_frames, ignore_index=True) if eval_frames else build_not_applicable_score_frame_v2(eval_input, config, "empty_eval")
    dec = aggregate_cycle_decisions_v2(
        eval_sc,
        eval_input,
        cal_state,
        thresholds_by_cycle=thr_arr,
        state_versions_by_cycle=sv_arr,
    )
    return {
        "fit_result": r_state,
        "calibration": cal_state,
        "decisions": dec,
        "eval_scores": eval_sc,
        "threshold_state": t_state,
        "threshold_timeline": pd.DataFrame(threshold_timeline_rows),
        "regime_timeline": pd.DataFrame(regime_timeline_rows),
    }


# ---------------------------------------------------------------------------
# Data-Free Synthetic Fixtures & Truncated Samples (for B, C, D & Tests)
# ---------------------------------------------------------------------------


@dataclass
class ReplayV2Fixture:
    """Data-free synthetic fixture with all 6 E0 edge-case archetypes and A_rt reference."""

    machine: str
    cfg: dict[str, Any]
    telemetry: MachineTelemetry
    fit_ref: FitJointReference
    full_input: ReplayInputV2
    fit_input: ReplayInputV2
    cal_input: ReplayInputV2
    eval_input: ReplayInputV2
    y_full: np.ndarray
    y_eval: np.ndarray
    fit_mask: np.ndarray
    cal_mask: np.ndarray
    eval_mask: np.ndarray
    event_ids_full: np.ndarray
    is_first_tire_full: np.ndarray
    pos_seq_full: np.ndarray
    cluster_event_id: int
    archetype_cycle_idx: dict[str, list[int]]
    late_arrival_offsets_by_cycle: dict[int, dict[int, float]]
    a_rt_cal_scores: np.ndarray
    a_rt_eval_decisions: CycleDecisionV2


def make_replay_v2_fixture(
    *,
    machine: str = "CU109",
    n_fit: int = 45,
    n_cal: int = 205,
    n_eval: int = 60,
    valve_active: bool = True,
    sparse_temp: bool = False,
    seed: int = 42,
    cfg: Mapping[str, Any] | None = None,
) -> ReplayV2Fixture:
    """Create deterministic synthetic fixture covering all E0 edge archetypes and A_rt scores."""
    base_fx = make_minimal_joint_fixture(
        machine=machine,
        n_fit=n_fit,
        n_cal=n_cal,
        n_eval=n_eval,
        valve_active=valve_active,
        sparse_temp=sparse_temp,
        include_cluster_event=True,
        bump_tau=24,
        p4b_warm_c=4.5,
        seed=seed,
        cfg=cfg,
    )
    tel = MachineTelemetry(
        machine=base_fx.telemetry.machine,
        starts=base_fx.telemetry.starts.copy(),
        cycle_idx=base_fx.telemetry.cycle_idx.copy(),
        y=base_fx.telemetry.y.copy(),
        days=base_fx.telemetry.days.copy(),
        dates=base_fx.telemetry.dates.copy(),
        pressure=base_fx.telemetry.pressure.copy(),
        temp=base_fx.telemetry.temp.copy(),
        temp_is_fresh=base_fx.telemetry.temp_is_fresh.copy(),
        valve=base_fx.telemetry.valve.copy() if base_fx.telemetry.valve is not None else None,
        valve_source=base_fx.telemetry.valve_source,
        temp_source_type=base_fx.telemetry.temp_source_type,
        epoch_sec=base_fx.telemetry.epoch_sec,
    )
    use_cfg = base_fx.cfg
    eval_start_pos = int(n_fit) + int(n_cal)

    # Known archetype positions inside eval:
    # +0: normal_continuous
    # +1: missing_temp_p4a (valid anchor, no temp obs in 0..20)
    # +2: late_second_temp_point (1st temp at tau=5, 2nd temp at tau=24)
    # +3: broken_anchor (already constructed in base_fx)
    # +4: early_unload (B/P4B unload at tau=14)
    # +5: restart_cycle (already restart in base_fx)
    # +6: late_arrival_sample (tau=8 observation arrives late at t0+18)
    # +8: o_class (y == -1)
    # +10: single_early_leak (y == 1)
    # +24..+27: four_tire_cluster (y == 1)
    pos_miss_p4a = eval_start_pos + 1
    pos_late2 = eval_start_pos + 2
    pos_early_unload = eval_start_pos + 4
    pos_late_arr = eval_start_pos + 6
    eps = float(use_cfg["stages"]["value_change_eps"])

    # Modify pos_miss_p4a: clear P4A temp in [0, 20], keep valid pressure & pre-t0.
    s_m = int(tel.starts[pos_miss_p4a]) + 600
    tel.temp[s_m : s_m + 21] = np.nan
    tel.temp[s_m + 24] = float(tel.temp[s_m - 10]) + 0.5 if math.isfinite(float(tel.temp[s_m - 10])) else 35.5

    # Modify pos_late2: keep exactly 1st temp at tau=5 and 2nd temp at tau=24.
    s_l2 = int(tel.starts[pos_late2]) + 600
    ref_val = float(tel.temp[s_l2 - 10]) if math.isfinite(float(tel.temp[s_l2 - 10])) else 35.0
    tel.temp[s_l2 : s_l2 + 31] = np.nan
    tel.temp[s_l2 + 5] = ref_val + 0.35
    tel.temp[s_l2 + 24] = ref_val + 0.55

    # Modify pos_early_unload: pressure rebound at tau=14 (and valve lift if valve_active).
    s_eu = int(tel.starts[pos_early_unload]) + 600
    tel.pressure[s_eu + 10 : s_eu + 14] = 0.15
    tel.pressure[s_eu + 14 : s_eu + 18] = 0.85
    if tel.valve is not None and valve_active:
        tel.valve[s_eu + 14 : s_eu + 19] = 12.0

    # Recompute temp_is_fresh consistently after telemetry archetype overrides.
    tel.temp_is_fresh = np.isfinite(tel.temp) if sparse_temp else _detect_value_change_fresh(tel.temp, eps)
    tel.temp_is_fresh[s_l2 + 5] = True
    tel.temp_is_fresh[s_l2 + 24] = True
    tel.temp_is_fresh[s_m + 24] = True

    late_arr_map: dict[int, dict[int, float]] = {
        int(tel.cycle_idx[pos_late_arr]): {8: 10.0}
    }

    fit_ref = fit_joint_reference(tel, base_fx.fit_mask, use_cfg)
    full_input = build_replay_input_v2(
        tel,
        fit_ref,
        use_cfg,
        split_role="full",
        fold_id=0,
        include_observations=True,
        late_arrival_offsets_by_cycle=late_arr_map,
    )
    fit_input = full_input.subset(base_fx.fit_mask, split_role="fit", fold_id=0)
    cal_input = full_input.subset(base_fx.cal_mask, split_role="cal", fold_id=0)
    eval_input = full_input.subset(base_fx.eval_mask, split_role="eval", fold_id=0)

    rt_model = RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
    rt_cfg = rt_model.list_configs()[0]
    rt_res = run_online_replay_v2(
        fit_input,
        cal_input,
        eval_input,
        rt_model,
        rt_cfg,
        use_cfg,
        with_fallback=False,
        seed=seed,
        fold_id=0,
    )
    cal_sc = rt_model.score(cal_input, rt_res["fit_result"])
    a_rt_cal = compute_whole_cycle_max_scores_v2(
        cal_sc, cal_input, rt_res["calibration"].branch_scales
    )

    cluster_cids = [
        int(tel.cycle_idx[i])
        for i in np.flatnonzero(base_fx.event_ids_full == base_fx.cluster_event_id)
    ]
    archetype_map = {
        "normal_continuous": [int(tel.cycle_idx[eval_start_pos + 0])],
        "missing_temp_p4a": [int(tel.cycle_idx[pos_miss_p4a])],
        "late_second_temp_point": [int(tel.cycle_idx[pos_late2])],
        "broken_anchor": [int(tel.cycle_idx[eval_start_pos + 3])],
        "early_unload": [int(tel.cycle_idx[pos_early_unload])],
        "restart_cycle": [int(tel.cycle_idx[eval_start_pos + 5])],
        "late_arrival_sample": [int(tel.cycle_idx[pos_late_arr])],
        "o_class": [int(tel.cycle_idx[eval_start_pos + 8])],
        "single_early_leak": [int(tel.cycle_idx[eval_start_pos + 10])],
        "four_tire_cluster": cluster_cids,
    }

    return ReplayV2Fixture(
        machine=machine,
        cfg=use_cfg,
        telemetry=tel,
        fit_ref=fit_ref,
        full_input=full_input,
        fit_input=fit_input,
        cal_input=cal_input,
        eval_input=eval_input,
        y_full=tel.y.copy(),
        y_eval=tel.y[base_fx.eval_mask].copy(),
        fit_mask=base_fx.fit_mask.copy(),
        cal_mask=base_fx.cal_mask.copy(),
        eval_mask=base_fx.eval_mask.copy(),
        event_ids_full=base_fx.event_ids_full.copy(),
        is_first_tire_full=base_fx.is_first_tire_full.copy(),
        pos_seq_full=base_fx.pos_seq_full.copy(),
        cluster_event_id=int(base_fx.cluster_event_id),
        archetype_cycle_idx=archetype_map,
        late_arrival_offsets_by_cycle=late_arr_map,
        a_rt_cal_scores=a_rt_cal,
        a_rt_eval_decisions=rt_res["decisions"],
    )


def make_truncated_replay_samples(
    eval_input: ReplayInputV2,
    *,
    cutoffs: Sequence[int] = (10, 20, 30),
) -> dict[int, ReplayInputV2]:
    """Create causally truncated ReplayInputV2 snapshots at specified P4A device-time offsets."""
    return {int(tau): eval_input.truncate_p4a(int(tau)) for tau in cutoffs}


def export_synthetic_truncated_samples(
    out_dir: Path,
    cfg: Mapping[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Export strictly synthetic (zero real data) truncated archetype samples for B, C, and D."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fx = make_replay_v2_fixture(machine="CU109", seed=seed, cfg=cfg)

    showcase_cids: list[int] = []
    cid_to_archetype: dict[int, str] = {}
    for arch, cids in fx.archetype_cycle_idx.items():
        for c in cids:
            if c not in cid_to_archetype:
                cid_to_archetype[c] = arch
                showcase_cids.append(c)

    eval_cids = fx.eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    sel_mask = np.isin(eval_cids, showcase_cids)
    showcase_in = fx.eval_input.subset(sel_mask, split_role="truncated_sample_eval", fold_id=0)

    cyc_df = showcase_in.cycles.copy()
    cyc_df["archetype"] = [cid_to_archetype[int(c)] for c in cyc_df["cycle_idx"].to_numpy(dtype=np.int64)]

    obs_full = showcase_in.require_observations()
    trunc_10 = showcase_in.truncate_p4a(10).require_observations()
    trunc_20 = showcase_in.truncate_p4a(20).require_observations()

    rt_model = RealTimeRouteAModel(include_fresh_control=True, include_r30_control=False)
    rt_cfg = rt_model.list_configs()[0]
    rt_fit = rt_model.fit(fx.fit_input, rt_cfg, seed=seed)
    a_rt_scores = rt_model.score(showcase_in, rt_fit)

    cyc_df.to_parquet(out_dir / "synthetic_cycles.parquet", index=False)
    obs_full.to_parquet(out_dir / "synthetic_observations_full.parquet", index=False)
    trunc_10.to_parquet(out_dir / "synthetic_observations_cut_tau10.parquet", index=False)
    trunc_20.to_parquet(out_dir / "synthetic_observations_cut_tau20.parquet", index=False)
    a_rt_scores.to_parquet(out_dir / "synthetic_a_rt_scores_eval.parquet", index=False)

    manifest = {
        "synthetic_only": True,
        "contains_real_data": False,
        "interface_version": INTERFACE_VERSION_V2,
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
        },
        "row_counts": {
            "cycles": int(len(cyc_df)),
            "observations_full": int(len(obs_full)),
            "observations_cut_tau10": int(len(trunc_10)),
            "observations_cut_tau20": int(len(trunc_20)),
            "a_rt_scores": int(len(a_rt_scores)),
        },
        "causal_obs_columns": list(CAUSAL_OBS_COLUMNS),
        "per_time_score_columns_v2": list(PER_TIME_SCORE_COLUMNS_V2),
    }
    (out_dir / "truncated_samples_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# Prefix-Invariance, Delayed-Arrival, and Label-Isolation Verification Helpers
# ---------------------------------------------------------------------------


def verify_scorer_prefix_invariance(
    model: CausalScorerModel,
    config: RouteConfigSpec,
    fit_res: RouteFitResult,
    eval_input: ReplayInputV2,
    *,
    cutoffs: Sequence[int] = (0, 5, 10, 15, 20, 25, 30),
    with_fallback: bool = False,
    cal_state: JointCalibrationState | None = None,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify bit-for-bit prefix invariance across bundle truncation cutoffs."""
    full_sc = model.score(eval_input, fit_res)
    validate_per_time_scores_v2(full_sc, eval_input, config)
    if with_fallback and config.route != "A":
        full_sc = resolve_causal_per_time_scores(full_sc, eval_input, config, allow_fallback=True)
        validate_per_time_scores_v2(full_sc, eval_input, config)

    cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anch_map = {
        int(c): float(a)
        for c, av, a in zip(cids, anch_valid, anch_sec, strict=True)
        if bool(av) and math.isfinite(float(a))
    }

    score_mismatches = 0
    decision_mismatches = 0
    cutoff_details: list[dict[str, Any]] = []

    def _key_map(df: pd.DataFrame, max_tau: int | None = None) -> dict[tuple[int, str, float, float], float]:
        sc = df[df["scorable"].to_numpy(dtype=bool)]
        out: dict[tuple[int, str, float, float], float] = {}
        for row in sc[["cycle_idx", "branch", "obs_time_s", "arrival_time_s", "raw_score"]].itertuples(index=False):
            cid_i = int(row.cycle_idx)
            obs_f = float(row.obs_time_s)
            arr_f = float(row.arrival_time_s)
            if max_tau is not None and cid_i in anch_map:
                lim = anch_map[cid_i] + float(max_tau) + 1e-9
                if obs_f > lim or arr_f > lim:
                    continue
            out[(cid_i, str(row.branch), round(obs_f, 6), round(arr_f, 6))] = float(row.raw_score)
        return out

    for tau in cutoffs:
        k = int(tau)
        trunc_in = eval_input.truncate_p4a(k)
        trunc_sc = model.score(trunc_in, fit_res)
        validate_per_time_scores_v2(trunc_sc, trunc_in, config)
        if with_fallback and config.route != "A":
            trunc_sc = resolve_causal_per_time_scores(trunc_sc, trunc_in, config, allow_fallback=True)
            validate_per_time_scores_v2(trunc_sc, trunc_in, config)

        exp_map = _key_map(full_sc, max_tau=k)
        got_map = _key_map(trunc_sc, max_tau=None)
        key_diff = len(set(exp_map.keys()) ^ set(got_map.keys()))
        val_diff = 0
        for key in set(exp_map.keys()) & set(got_map.keys()):
            if not math.isclose(exp_map[key], got_map[key], rel_tol=0.0, abs_tol=atol):
                val_diff += 1

        dec_diff = 0
        if cal_state is not None:
            dec_full_cut = aggregate_cycle_decisions_v2(
                full_sc,
                eval_input,
                cal_state,
                max_rel_t0_s=float(k),
                max_arrival_rel_t0_s=float(k),
            )
            dec_trunc_cut = aggregate_cycle_decisions_v2(
                trunc_sc,
                trunc_in,
                cal_state,
                max_rel_t0_s=float(k),
                max_arrival_rel_t0_s=float(k),
            )
            dec_diff = int(
                np.sum(dec_full_cut.scorable != dec_trunc_cut.scorable)
                + np.sum(dec_full_cut.alarm != dec_trunc_cut.alarm)
                + np.sum(
                    dec_full_cut.alarm
                    & dec_trunc_cut.alarm
                    & (
                        np.abs(
                            np.nan_to_num(dec_full_cut.first_alarm_rel_t0_s, nan=-9999.0)
                            - np.nan_to_num(dec_trunc_cut.first_alarm_rel_t0_s, nan=-9999.0)
                        )
                        > 1e-6
                    )
                )
                + np.sum(dec_full_cut.first_alarm_branch != dec_trunc_cut.first_alarm_branch)
            )

        score_mismatches += key_diff + val_diff
        decision_mismatches += dec_diff
        cutoff_details.append(
            {
                "cutoff_s": k,
                "expected_scorable_rows": len(exp_map),
                "trunc_scorable_rows": len(got_map),
                "key_diff_n": key_diff,
                "value_diff_n": val_diff,
                "decision_diff_n": dec_diff,
            }
        )

    return {
        "config_id": config.config_id,
        "with_fallback": bool(with_fallback),
        "n_cycles": int(eval_input.n_cycles),
        "total_score_mismatches": int(score_mismatches),
        "total_decision_mismatches": int(decision_mismatches),
        "passed": bool(score_mismatches == 0 and decision_mismatches == 0),
        "cutoffs": cutoff_details,
    }


def verify_raw_telemetry_corruption_invariance(
    telemetry: MachineTelemetry,
    fit_ref: FitJointReference,
    cfg: Mapping[str, Any],
    cycle_indices: Sequence[int],
    model: CausalScorerModel,
    config: RouteConfigSpec,
    fit_res: RouteFitResult,
    *,
    cutoffs: Sequence[int] = (0, 10, 20, 25),
    with_fallback: bool = False,
    cal_state: JointCalibrationState | None = None,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Corrupt raw telemetry strictly after anchor_sec + cutoff and verify exact prefix invariance."""
    n_total = len(telemetry.starts)
    sel_mask = np.zeros(n_total, dtype=bool)
    sel_mask[list(cycle_indices)] = True
    full_in = build_replay_input_v2(
        telemetry, fit_ref, cfg, cycle_mask=sel_mask, split_role="eval", fold_id=0, include_observations=True
    )
    full_sc = model.score(full_in, fit_res)
    if with_fallback and config.route != "A":
        full_sc = resolve_causal_per_time_scores(full_sc, full_in, config, allow_fallback=True)
    full_obs = full_in.require_observations()

    cids = full_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = full_in.cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = full_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anch_reasons = full_in.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
    tail_trunc_n = int(np.sum(anch_reasons == "tail_truncated"))

    score_mismatches = 0
    obs_mismatches = 0
    dec_mismatches = 0
    for k in cutoffs:
        corrupted = MachineTelemetry(
            machine=telemetry.machine,
            starts=telemetry.starts,
            cycle_idx=telemetry.cycle_idx,
            y=telemetry.y,
            days=telemetry.days,
            dates=telemetry.dates,
            pressure=telemetry.pressure.copy(),
            temp=telemetry.temp.copy(),
            temp_is_fresh=telemetry.temp_is_fresh.copy(),
            valve=telemetry.valve.copy() if telemetry.valve is not None else None,
            valve_source=telemetry.valve_source,
            temp_source_type=telemetry.temp_source_type,
            epoch_sec=telemetry.epoch_sec,
        )
        for pos_i in range(len(cids)):
            if not bool(anch_valid[pos_i]) or not math.isfinite(float(anch_sec[pos_i])):
                continue
            cid_i = int(cids[pos_i])
            orig_pos = int(np.flatnonzero(telemetry.cycle_idx == cid_i)[0])
            next_s = int(telemetry.starts[orig_pos + 1]) if orig_pos + 1 < n_total else len(corrupted.pressure)
            t_cut = min(len(corrupted.pressure), next_s, int(anch_sec[pos_i]) + int(k) + 1)
            hi = min(len(corrupted.pressure), next_s)
            if t_cut < hi:
                corrupted.pressure[t_cut:hi] = 999.0
                corrupted.temp[t_cut:hi] = 195.0
                corrupted.temp_is_fresh[t_cut:hi] = True
                if corrupted.valve is not None:
                    corrupted.valve[t_cut:hi] = 100.0

        cut_in = build_replay_input_v2(
            corrupted,
            fit_ref,
            cfg,
            cycle_mask=sel_mask,
            split_role="eval",
            fold_id=0,
            rel_t0_cutoff=int(k),
            include_observations=True,
        )
        cut_obs = cut_in.require_observations()
        # Compare causal observations on shared (cycle_idx, obs_time_s) <= anchor + k.
        anch_map = {
            int(c): float(a)
            for c, av, a in zip(cids, anch_valid, anch_sec, strict=True)
            if bool(av) and math.isfinite(float(a))
        }
        exp_obs = {
            (int(r.cycle_idx), round(float(r.obs_time_s), 6)): (str(r.stage), float(r.temp_c), float(r.pressure_bar))
            for r in full_obs[["cycle_idx", "obs_time_s", "arrival_time_s", "stage", "temp_c", "pressure_bar"]].itertuples(index=False)
            if int(r.cycle_idx) not in anch_map
            or (
                float(r.obs_time_s) <= anch_map[int(r.cycle_idx)] + float(k) + 1e-9
                and float(r.arrival_time_s) <= anch_map[int(r.cycle_idx)] + float(k) + 1e-9
            )
        }
        got_obs = {
            (int(r.cycle_idx), round(float(r.obs_time_s), 6)): (str(r.stage), float(r.temp_c), float(r.pressure_bar))
            for r in cut_obs[["cycle_idx", "obs_time_s", "stage", "temp_c", "pressure_bar"]].itertuples(index=False)
        }
        if set(exp_obs.keys()) != set(got_obs.keys()):
            obs_mismatches += len(set(exp_obs.keys()) ^ set(got_obs.keys()))
        else:
            for ok_k, (st_e, tc_e, pb_e) in exp_obs.items():
                st_g, tc_g, pb_g = got_obs[ok_k]
                if st_e != st_g:
                    obs_mismatches += 1
                if (math.isfinite(tc_e) != math.isfinite(tc_g)) or (math.isfinite(tc_e) and not math.isclose(tc_e, tc_g, abs_tol=atol)):
                    obs_mismatches += 1
                if (math.isfinite(pb_e) != math.isfinite(pb_g)) or (math.isfinite(pb_e) and not math.isclose(pb_e, pb_g, abs_tol=atol)):
                    obs_mismatches += 1

        cut_sc = model.score(cut_in, fit_res)
        if with_fallback and config.route != "A":
            cut_sc = resolve_causal_per_time_scores(cut_sc, cut_in, config, allow_fallback=True)

        exp_sc = {
            (int(r.cycle_idx), str(r.branch), round(float(r.obs_time_s), 6)): float(r.raw_score)
            for r in full_sc[full_sc["scorable"].to_numpy(dtype=bool)][
                ["cycle_idx", "branch", "obs_time_s", "arrival_time_s", "raw_score"]
            ].itertuples(index=False)
            if int(r.cycle_idx) not in anch_map
            or (
                float(r.obs_time_s) <= anch_map[int(r.cycle_idx)] + float(k) + 1e-9
                and float(r.arrival_time_s) <= anch_map[int(r.cycle_idx)] + float(k) + 1e-9
            )
        }
        got_sc = {
            (int(r.cycle_idx), str(r.branch), round(float(r.obs_time_s), 6)): float(r.raw_score)
            for r in cut_sc[cut_sc["scorable"].to_numpy(dtype=bool)][
                ["cycle_idx", "branch", "obs_time_s", "raw_score"]
            ].itertuples(index=False)
        }
        score_mismatches += len(set(exp_sc.keys()) ^ set(got_sc.keys()))
        for key in set(exp_sc.keys()) & set(got_sc.keys()):
            if not math.isclose(exp_sc[key], got_sc[key], abs_tol=atol):
                score_mismatches += 1

        if cal_state is not None:
            d_full = aggregate_cycle_decisions_v2(
                full_sc, full_in, cal_state, max_rel_t0_s=float(k), max_arrival_rel_t0_s=float(k)
            )
            d_cut = aggregate_cycle_decisions_v2(
                cut_sc, cut_in, cal_state, max_rel_t0_s=float(k), max_arrival_rel_t0_s=float(k)
            )
            dec_mismatches += int(
                np.sum(d_full.scorable != d_cut.scorable)
                + np.sum(d_full.alarm != d_cut.alarm)
                + np.sum(d_full.first_alarm_branch != d_cut.first_alarm_branch)
            )

    return {
        "machine": telemetry.machine,
        "config_id": config.config_id,
        "with_fallback": bool(with_fallback),
        "n_sampled_cycles": int(len(cycle_indices)),
        "tail_truncated_excluded_n": tail_trunc_n,
        "obs_mismatches": int(obs_mismatches),
        "score_mismatches": int(score_mismatches),
        "decision_mismatches": int(dec_mismatches),
        "passed": bool(obs_mismatches == 0 and score_mismatches == 0 and dec_mismatches == 0),
    }


def verify_future_label_mutation_invariance(
    telemetry: MachineTelemetry,
    cfg: Mapping[str, Any],
    model: CausalScorerModel,
    config: RouteConfigSpec,
    *,
    with_fallback: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify deleting or permuting target-machine quality labels leaves inputs, scores, and decisions identical."""
    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])

    # In label-blind v2 mode, historical fit/cal selection uses day boundaries only (or pre-mask without peeking at eval y).
    fit_mask = (telemetry.days < fit_end) & (telemetry.y == 0)
    cal_mask = (telemetry.days >= fit_end) & (telemetry.days < cal_end) & (telemetry.y == 0)
    eval_mask = telemetry.days >= eval_start

    def _run_with_eval_y(y_override: np.ndarray) -> tuple[ReplayInputV2, pd.DataFrame, CycleDecisionV2]:
        t_mod = MachineTelemetry(
            machine=telemetry.machine,
            starts=telemetry.starts,
            cycle_idx=telemetry.cycle_idx,
            y=y_override,
            days=telemetry.days,
            dates=telemetry.dates,
            pressure=telemetry.pressure,
            temp=telemetry.temp,
            temp_is_fresh=telemetry.temp_is_fresh,
            valve=telemetry.valve,
            valve_source=telemetry.valve_source,
            temp_source_type=telemetry.temp_source_type,
            epoch_sec=telemetry.epoch_sec,
        )
        fref = fit_joint_reference(t_mod, fit_mask, cfg)
        full_in = build_replay_input_v2(t_mod, fref, cfg, split_role="full", fold_id=0, include_observations=False)
        f_in = full_in.subset(fit_mask, split_role="fit", fold_id=0)
        c_in = full_in.subset(cal_mask, split_role="cal", fold_id=0)
        e_in = full_in.subset(eval_mask, split_role="eval", fold_id=0)
        out = run_online_replay_v2(
            f_in, c_in, e_in, model, config, cfg, with_fallback=with_fallback, seed=seed, fold_id=0
        )
        return e_in, out["eval_scores"], out["decisions"]

    y_zero = telemetry.y.copy()
    y_zero[eval_mask] = 0
    rng = np.random.default_rng(seed + 101)
    y_perm = telemetry.y.copy()
    y_perm[eval_mask] = rng.permutation(y_perm[eval_mask])

    in_orig, sc_orig, dec_orig = _run_with_eval_y(telemetry.y)
    in_zero, sc_zero, dec_zero = _run_with_eval_y(y_zero)
    in_perm, sc_perm, dec_perm = _run_with_eval_y(y_perm)

    def _diff_count(in_a: ReplayInputV2, sc_a: pd.DataFrame, dec_a: CycleDecisionV2, in_b: ReplayInputV2, sc_b: pd.DataFrame, dec_b: CycleDecisionV2) -> int:
        d = 0
        if not np.array_equal(dec_a.scorable, dec_b.scorable):
            d += int(np.sum(dec_a.scorable != dec_b.scorable))
        if not np.array_equal(dec_a.alarm, dec_b.alarm):
            d += int(np.sum(dec_a.alarm != dec_b.alarm))
        if not np.allclose(dec_a.max_score, dec_b.max_score, equal_nan=True):
            d += 1
        if not np.allclose(dec_a.first_alarm_rel_t0_s, dec_b.first_alarm_rel_t0_s, equal_nan=True):
            d += 1
        if len(sc_a) != len(sc_b):
            d += abs(len(sc_a) - len(sc_b))
        elif not np.allclose(sc_a["raw_score"].to_numpy(dtype=np.float64), sc_b["raw_score"].to_numpy(dtype=np.float64), equal_nan=True):
            d += 1
        if not np.allclose(in_a.curves.temp_rise, in_b.curves.temp_rise, equal_nan=True):
            d += 1
        return d

    d_zero = _diff_count(in_orig, sc_orig, dec_orig, in_zero, sc_zero, dec_zero)
    d_perm = _diff_count(in_orig, sc_orig, dec_orig, in_perm, sc_perm, dec_perm)
    return {
        "machine": telemetry.machine,
        "config_id": config.config_id,
        "with_fallback": bool(with_fallback),
        "eval_n": int(np.sum(eval_mask)),
        "zero_label_diff_n": int(d_zero),
        "permuted_label_diff_n": int(d_perm),
        "passed": bool(d_zero == 0 and d_perm == 0),
    }


# ---------------------------------------------------------------------------
# E0 Verification Suite: v1 Read-Only Audit, CU308 Old-Bug Repro, A_rt Control
# ---------------------------------------------------------------------------


def _read_git_head_no_subprocess(root: Path) -> str:
    """Read git HEAD SHA directly from .git without spawning external subprocesses."""
    git_dir = root / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.exists():
        return "unknown"
    try:
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref:"):
            ref_path = git_dir / head_txt.split(":", 1)[1].strip()
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()
        return head_txt
    except Exception:
        return "unknown"


def _collect_v2_manifest_meta(
    root: Path,
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    source_files: Sequence[str],
) -> dict[str, Any]:
    hashes = {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in source_files
        if (root / rel).exists()
    }
    return {
        "interface_version_v1": INTERFACE_VERSION,
        "interface_version_v2": INTERFACE_VERSION_V2,
        "git_head": _read_git_head_no_subprocess(root),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "source_sha256": hashes,
        "replay_v2_config": dict(replay_cfg),
        "core_config_study": str(core_cfg.get("study", "")),
    }


def _audit_v1_baseline_readonly(
    root: Path,
    tel_by_mc: Mapping[str, MachineTelemetry],
    fixed_bundles: Mapping[str, JointInputBundle],
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Read-only alignment audit against v1 baseline_cycle_scores.parquet and expected counts."""
    dev_machines = [str(m) for m in core_cfg["scope"]["dev_machines"]]
    shift_machines = [str(m) for m in core_cfg["scope"]["shift_stress_machines"]]
    all_machines = dev_machines + shift_machines
    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])
    shift_day = int(core_cfg["splits"]["cu412_shift_day"])
    gap_sec = float(core_cfg["splits"]["event_gap_sec"])
    seed = int(core_cfg.get("seed", 42))

    model_a = RouteABaselineModel(include_r30=True)
    cfg_a0_r20 = make_r20_config("A0_r20", is_default_start=True)
    cfg_a0_r30 = make_r30_config("A0_r30")

    a0_dev_metrics: dict[str, dict[str, Any]] = {}
    a0_r30_metrics: dict[str, dict[str, Any]] = {}
    cu412_shift_row: dict[str, Any] = {}
    cu119_cluster_audit: dict[str, Any] = {}
    fresh_eval_parts: list[pd.DataFrame] = []
    a0_r20_dec_by_mc: dict[str, CycleDecisionTable] = {}
    a0_r30_dec_by_mc: dict[str, CycleDecisionTable] = {}
    a0_metric_rows: list[dict[str, Any]] = []
    a0_stability_rows: list[dict[str, Any]] = []

    for mc in all_machines:
        tel = tel_by_mc[mc]
        full_b = fixed_bundles[mc]
        fit_mask = (tel.days < fit_end) & (tel.y == 0)
        cal_mask = (tel.days >= fit_end) & (tel.days < cal_end) & (tel.y == 0)
        eval_mask = tel.days >= eval_start
        ev_ids, is_first, pos_seq = assign_leak_events(tel.starts, tel.y, gap_sec)

        fit_b = full_b.subset(fit_mask, split_role="fit", fold_id=0)
        cal_b = full_b.subset(cal_mask, split_role="cal", fold_id=0)
        eval_b = full_b.subset(eval_mask, split_role="eval", fold_id=0)
        y_ev = tel.y[eval_mask]
        ev_ev = ev_ids[eval_mask]
        first_ev = is_first[eval_mask]
        pseq_ev = pos_seq[eval_mask]

        res20 = evaluate_config_on_split(
            model_a, cfg_a0_r20, fit_b, cal_b, eval_b, y_ev, ev_ev, first_ev, pseq_ev,
            core_cfg, fold_id=0, seed=seed, include_fallback=False, include_cutoffs=True,
        )["variants"]["native"]
        res30 = evaluate_config_on_split(
            model_a, cfg_a0_r30, fit_b, cal_b, eval_b, y_ev, ev_ev, first_ev, pseq_ev,
            core_cfg, fold_id=0, seed=seed, ref_decisions=res20["decisions"], include_fallback=False, include_cutoffs=True,
        )["variants"]["native"]

        dec20: CycleDecisionTable = res20["decisions"]
        dec30: CycleDecisionTable = res30["decisions"]
        a0_r20_dec_by_mc[mc] = dec20
        a0_r30_dec_by_mc[mc] = dec30
        a0_metric_rows.append(strip_internal_metric_fields(res20["metrics"]))
        a0_metric_rows.append(strip_internal_metric_fields(res30["metrics"]))
        a0_stability_rows.append(res20["restart_stability"])
        a0_stability_rows.append(res30["restart_stability"])

        if mc in dev_machines:
            a0_dev_metrics[mc] = res20["metrics"]
            a0_r30_metrics[mc] = res30["metrics"]

        if mc == "CU119":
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
                y_ev, dec20, ev_days < shift_day, ev_days >= shift_day, first_ev,
                core_cfg, regime_name="cu412_dec4_shift", pre_label="pre_dec4", post_label="post_dec4",
            )
            a0_stability_rows.append(cu412_shift_row)

        fresh_eval_parts.append(
            pd.DataFrame(
                {
                    "machine": eval_b.cycles["machine"].astype(str),
                    "cycle_idx": eval_b.cycles["cycle_idx"].to_numpy(dtype=np.int64),
                    "start_sec": eval_b.cycles["start_sec"].to_numpy(dtype=np.int64),
                    "day": eval_b.cycles["day"].to_numpy(dtype=np.int64),
                    "y": y_ev.astype(np.int64),
                    "a0_r20_scorable": dec20.scorable.astype(bool),
                    "a0_r20_alarm": dec20.alarm.astype(bool),
                    "a0_r20_score": dec20.max_score.astype(np.float64),
                    "a0_r20_threshold": np.full(len(y_ev), dec20.threshold, dtype=np.float64),
                    "a0_r20_rel_t0_s": dec20.first_alarm_rel_t0_s.astype(np.float64),
                    "a0_r30_scorable": dec30.scorable.astype(bool),
                    "a0_r30_alarm": dec30.alarm.astype(bool),
                    "a0_r30_score": dec30.max_score.astype(np.float64),
                }
            )
        )

    a0_pooled = pool_phase4_metrics([a0_dev_metrics[m] for m in dev_machines], core_cfg, label="POOLED_DEV")
    a0_pooled_r30 = pool_phase4_metrics([a0_r30_metrics[m] for m in dev_machines], core_cfg, label="POOLED_DEV")
    a0_metric_rows.extend([a0_pooled, a0_pooled_r30])
    verify_df = verify_a0_baselines(a0_dev_metrics, a0_pooled, a0_r30_metrics, cu412_shift_row, cu119_cluster_audit, core_cfg)

    fresh_df = pd.concat(fresh_eval_parts, ignore_index=True)
    v1_rel = Path(str(replay_cfg["v1_outputs"]["baseline_cycle_scores_parquet"]))
    v1_path = v1_rel if v1_rel.is_absolute() else (root / v1_rel)
    v1_align_row: dict[str, Any] = {
        "check": "v1_baseline_cycle_scores_parquet_alignment",
        "machine": "ALL_4",
        "status": "MISSING_V1_FILE",
        "deviations": f"not_found:{v1_path}",
        "summary": "{}",
    }
    if v1_path.exists():
        v1_df = pd.read_parquet(v1_path)
        merged = fresh_df.merge(
            v1_df,
            on=["machine", "cycle_idx", "start_sec", "day"],
            how="outer",
            suffixes=("_fresh", "_v1"),
            indicator=True,
        )
        n_fresh = int(len(fresh_df))
        n_v1 = int(len(v1_df))
        n_both = int((merged["_merge"] == "both").sum())
        n_only_fresh = int((merged["_merge"] == "left_only").sum())
        n_only_v1 = int((merged["_merge"] == "right_only").sum())
        both = merged[merged["_merge"] == "both"]

        sc_diff = int((both["a0_r20_scorable_fresh"] != both["a0_r20_scorable_v1"]).sum())
        al_diff = int((both["a0_r20_alarm_fresh"] != both["a0_r20_alarm_v1"]).sum())
        t0_diff = int(
            (
                both["a0_r20_alarm_fresh"]
                & both["a0_r20_alarm_v1"]
                & (~np.isclose(both["a0_r20_rel_t0_s_fresh"], both["a0_r20_rel_t0_s_v1"], atol=1e-6, equal_nan=True))
            ).sum()
        )
        thr_diff = int((~np.isclose(both["a0_r20_threshold_fresh"], both["a0_r20_threshold_v1"], atol=1e-6, equal_nan=True)).sum())
        r30_sc_diff = int((both["a0_r30_scorable_fresh"] != both["a0_r30_scorable_v1"]).sum())
        r30_al_diff = int((both["a0_r30_alarm_fresh"] != both["a0_r30_alarm_v1"]).sum())
        devs: list[str] = []
        if n_fresh != 10758 or n_v1 != 10758 or n_only_fresh > 0 or n_only_v1 > 0:
            devs.append(f"count_or_id:fresh={n_fresh},v1={n_v1},both={n_both}")
        for label_d, val_d in (
            ("r20_scorable", sc_diff),
            ("r20_alarm", al_diff),
            ("r20_rel_t0", t0_diff),
            ("r20_thr", thr_diff),
            ("r30_scorable", r30_sc_diff),
            ("r30_alarm", r30_al_diff),
        ):
            if val_d > 0:
                devs.append(f"{label_d}_diff={val_d}")
        v1_align_row = {
            "check": "v1_baseline_cycle_scores_parquet_alignment",
            "machine": "ALL_4",
            "status": "EXACT_MATCH" if not devs else "DEVIATION",
            "deviations": ";".join(devs) if devs else "none",
            "summary": json.dumps(
                {
                    "n_fresh": n_fresh,
                    "n_v1": n_v1,
                    "n_matched": n_both,
                    "r20_scorable_diff": sc_diff,
                    "r20_alarm_diff": al_diff,
                    "r20_rel_t0_diff": t0_diff,
                    "r20_thr_diff": thr_diff,
                    "r30_scorable_diff": r30_sc_diff,
                    "r30_alarm_diff": r30_al_diff,
                },
                ensure_ascii=False,
            ),
        }

    verify_df = pd.concat([verify_df, pd.DataFrame([v1_align_row])], ignore_index=True)
    return {
        "verification": verify_df,
        "a0_metrics_rows": a0_metric_rows,
        "a0_stability_rows": a0_stability_rows,
        "a0_r20_dec_by_mc": a0_r20_dec_by_mc,
        "a0_r30_dec_by_mc": a0_r30_dec_by_mc,
        "cu119_cluster_audit": cu119_cluster_audit,
    }


def _reproduce_cu308_fallback_bug_and_fix(
    root: Path,
    tel_cu308: MachineTelemetry,
    fixed_bundle_cu308: JointInputBundle,
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce CU308 D_temp_pc3_joint fallback bug (5/6 vs 6/6 at 20s) and verify v2 per-time fix."""
    from capsule_leak_pred.evaluation.joint_selection import (
        aggregate_cycle_decisions,
        build_a_r20_fallback_scores,
        calibrate_joint_scores,
    )
    from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model

    bug_cfg = replay_cfg["replay_v2"]["cu308_bug_check"]
    cfg_id = str(bug_cfg["config_id"])
    cutoffs = [int(c) for c in bug_cfg["cutoffs_s"]]
    expected_v1 = bug_cfg.get("expected_v1", {})

    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])
    gap_sec = float(core_cfg["splits"]["event_gap_sec"])
    seed = int(core_cfg.get("seed", 42))

    fit_mask = (tel_cu308.days < fit_end) & (tel_cu308.y == 0)
    cal_mask = (tel_cu308.days >= fit_end) & (tel_cu308.days < cal_end) & (tel_cu308.y == 0)
    eval_mask = tel_cu308.days >= eval_start
    ev_ids, is_first, pos_seq = assign_leak_events(tel_cu308.starts, tel_cu308.y, gap_sec)

    fit_b = fixed_bundle_cu308.subset(fit_mask, split_role="fit", fold_id=0)
    cal_b = fixed_bundle_cu308.subset(cal_mask, split_role="cal", fold_id=0)
    eval_b = fixed_bundle_cu308.subset(eval_mask, split_role="eval", fold_id=0)
    y_ev = tel_cu308.y[eval_mask]
    ev_ev = ev_ids[eval_mask]
    first_ev = is_first[eval_mask]
    pseq_ev = pos_seq[eval_mask]
    eval_mask_all = np.ones(eval_b.n_cycles, dtype=bool)

    fpca_model = make_fpca_model()
    c_spec = next(c for c in fpca_model.list_configs() if c.config_id == cfg_id)
    fit_res = fpca_model.fit(fit_b, c_spec, seed=seed)
    fit_sc_v1 = fpca_model.score(fit_b, fit_res)
    cal_sc_v1 = fpca_model.score(cal_b, fit_res)
    eval_sc_v1 = fpca_model.score(eval_b, fit_res)

    # Exact v1 calibration with whole-cycle fallback.
    f_fb_v1 = build_a_r20_fallback_scores(fit_sc_v1, fit_b, c_spec)
    c_fb_v1 = build_a_r20_fallback_scores(cal_sc_v1, cal_b, c_spec)
    e_fb_v1_buggy = build_a_r20_fallback_scores(eval_sc_v1, eval_b, c_spec)
    cal_v1 = calibrate_joint_scores(
        f_fb_v1, c_fb_v1, fit_b, cal_b, c_spec, core_cfg,
        fit_applicable=fit_res.applicable, with_fallback=True, fold_id=0,
    )

    # Check v1 attribution parquet alignment at full window (cut=30) if present.
    attr_rel = Path(str(replay_cfg["v1_outputs"]["attribution_cycle_decisions_parquet"]))
    attr_path = attr_rel if attr_rel.is_absolute() else (root / attr_rel)
    v1_attr_match = "missing_file"
    if attr_path.exists():
        attr_df = pd.read_parquet(attr_path)
        sub_attr = attr_df[
            (attr_df["machine"] == "CU308")
            & (attr_df["config_id"] == cfg_id)
            & (attr_df["eval_variant"] == "with_a_r20_fallback")
        ].sort_values("cycle_idx")
        dec_bug_30 = aggregate_cycle_decisions(e_fb_v1_buggy, eval_b, cal_v1, max_rel_t0_s=30.0)
        if len(sub_attr) == len(dec_bug_30.alarm) and np.array_equal(sub_attr["alarm"].to_numpy(dtype=bool), dec_bug_30.alarm):
            v1_attr_match = "exact_match"
        else:
            v1_attr_match = "mismatch"

    # Build v2 ReplayInputV2 bundles for per-timestamp causal fallback.
    fit_in = ReplayInputV2("CU308", "fit", 0, fit_b, observations=None)
    cal_in = ReplayInputV2("CU308", "cal", 0, cal_b, observations=None)
    eval_in = ReplayInputV2("CU308", "eval", 0, eval_b, observations=None)

    fit_sc_v2_causal = resolve_causal_per_time_scores(fit_sc_v1, fit_in, c_spec, allow_fallback=True)
    cal_sc_v2_causal = resolve_causal_per_time_scores(cal_sc_v1, cal_in, c_spec, allow_fallback=True)
    eval_sc_v2_causal = resolve_causal_per_time_scores(eval_sc_v1, eval_in, c_spec, allow_fallback=True)

    # v2 recalibrated state where fit, cal, and eval ALL execute identical per-timestamp fallback logic.
    cal_v2_recal = calibrate_joint_scores_v2(
        fit_sc_v2_causal,
        cal_sc_v2_causal,
        fit_in,
        cal_in,
        c_spec,
        core_cfg,
        fit_applicable=fit_res.applicable,
        with_fallback=True,
        fold_id=0,
    )

    rows: list[dict[str, Any]] = []
    all_v1_repro_ok = True
    all_v2_causal_exact = True

    for cut in cutoffs:
        # 1. v1 buggy whole-cycle fallback then cutoff.
        dec_bug = aggregate_cycle_decisions(e_fb_v1_buggy, eval_b, cal_v1, max_rel_t0_s=float(cut))
        m_bug = compute_phase4_metrics(
            eval_b.cycles, y_ev, dec_bug, eval_mask_all, ev_ev, first_ev, pseq_ev, core_cfg, calibration=cal_v1
        )

        # 2. v1 truncate-first then whole-cycle fallback (same frozen v1 cal).
        eval_b_cut = eval_b.truncate_p4a(cut)
        eval_sc_cut_v1 = fpca_model.score(eval_b_cut, fit_res)
        e_fb_cut_v1 = build_a_r20_fallback_scores(eval_sc_cut_v1, eval_b_cut, c_spec)
        dec_tr_v1 = aggregate_cycle_decisions(e_fb_cut_v1, eval_b_cut, cal_v1, max_rel_t0_s=float(cut))
        m_tr_v1 = compute_phase4_metrics(
            eval_b_cut.cycles, y_ev, dec_tr_v1, eval_mask_all, ev_ev, first_ev, pseq_ev, core_cfg, calibration=cal_v1
        )

        # 3. v2 causal per-timestamp fallback under frozen v1 cal (full-then-cut vs truncate-first).
        eval_in_cut = eval_in.truncate_p4a(cut)
        eval_sc_cut_v2 = resolve_causal_per_time_scores(eval_sc_cut_v1, eval_in_cut, c_spec, allow_fallback=True)
        dec_v2_full_froz = aggregate_cycle_decisions_v2(
            eval_sc_v2_causal, eval_in, cal_v1, max_rel_t0_s=float(cut), max_arrival_rel_t0_s=float(cut)
        )
        dec_v2_trunc_froz = aggregate_cycle_decisions_v2(
            eval_sc_cut_v2, eval_in_cut, cal_v1, max_rel_t0_s=float(cut), max_arrival_rel_t0_s=float(cut)
        )
        diff_froz = int(
            np.sum(dec_v2_full_froz.alarm != dec_v2_trunc_froz.alarm)
            + np.sum(dec_v2_full_froz.scorable != dec_v2_trunc_froz.scorable)
            + np.sum(dec_v2_full_froz.first_alarm_branch != dec_v2_trunc_froz.first_alarm_branch)
        )
        m_v2_froz = compute_phase4_metrics(
            eval_b.cycles, y_ev, dec_v2_full_froz, eval_mask_all, ev_ev, first_ev, pseq_ev, core_cfg, calibration=cal_v1
        )

        # 4. v2 causal per-timestamp fallback with consistent v2 fit/cal/eval recalibration.
        dec_v2_full_recal = aggregate_cycle_decisions_v2(
            eval_sc_v2_causal, eval_in, cal_v2_recal, max_rel_t0_s=float(cut), max_arrival_rel_t0_s=float(cut)
        )
        dec_v2_trunc_recal = aggregate_cycle_decisions_v2(
            eval_sc_cut_v2, eval_in_cut, cal_v2_recal, max_rel_t0_s=float(cut), max_arrival_rel_t0_s=float(cut)
        )
        diff_recal = int(
            np.sum(dec_v2_full_recal.alarm != dec_v2_trunc_recal.alarm)
            + np.sum(dec_v2_full_recal.scorable != dec_v2_trunc_recal.scorable)
            + np.sum(dec_v2_full_recal.first_alarm_branch != dec_v2_trunc_recal.first_alarm_branch)
        )
        m_v2_recal = compute_phase4_metrics(
            eval_b.cycles, y_ev, dec_v2_full_recal, eval_mask_all, ev_ev, first_ev, pseq_ev, core_cfg, calibration=cal_v2_recal
        )

        exp_c = expected_v1.get(str(cut), {})
        if exp_c:
            repro_ok = (
                int(m_bug["first_hit"]) == int(exp_c["buggy_full_first_hit"])
                and int(m_bug["scorable"]) == int(exp_c["buggy_full_scorable_norm"])
                and int(m_tr_v1["first_hit"]) == int(exp_c["trunc_first_hit"])
                and int(m_tr_v1["scorable"]) == int(exp_c["trunc_scorable_norm"])
            )
        else:
            repro_ok = True
        all_v1_repro_ok = all_v1_repro_ok and repro_ok
        all_v2_causal_exact = all_v2_causal_exact and (diff_froz == 0) and (diff_recal == 0)

        for mode_lbl, m_obj, diff_n in (
            ("v1_buggy_full_then_cut", m_bug, -1),
            ("v1_truncate_first_then_fallback", m_tr_v1, 0),
            ("v2_causal_per_time_frozen_v1_cal", m_v2_froz, diff_froz),
            ("v2_causal_per_time_recalibrated", m_v2_recal, diff_recal),
        ):
            rows.append(
                {
                    "machine": "CU308",
                    "config_id": cfg_id,
                    "cutoff_s": int(cut),
                    "mode": mode_lbl,
                    "threshold": m_obj["threshold"],
                    "first_hit": int(m_obj["first_hit"]),
                    "first_tires": int(m_obj["first_tires"]),
                    "fp": int(m_obj["fp"]),
                    "scorable": int(m_obj["scorable"]),
                    "fp_per_1000": m_obj["fp_per_1000"],
                    "fallback_first_hit": int(m_obj["fallback_first_hit"]),
                    "fallback_scorable_norm": int(m_obj["fallback_scorable_norm"]),
                    "full_vs_trunc_diff_n": int(diff_n),
                    "v1_expected_repro_ok": bool(repro_ok) if "v1_" in mode_lbl else True,
                    "v1_attribution_parquet_match_30s": v1_attr_match,
                }
            )

    summary = {
        "all_v1_bug_reproduced": bool(all_v1_repro_ok),
        "all_v2_causal_prefix_exact": bool(all_v2_causal_exact),
        "v1_threshold": float(cal_v1.threshold),
        "v2_recalibrated_threshold": float(cal_v2_recal.threshold),
        "v1_attribution_parquet_match_30s": v1_attr_match,
    }
    return pd.DataFrame(rows), summary


def _pick_stratified_real_cycles(
    tel: MachineTelemetry,
    bundle: JointInputBundle,
    eval_mask: np.ndarray,
    max_per_bucket: int = 2,
) -> list[int]:
    """Select compact stratified real cycle positions covering all edge-case archetypes without exposing raw data."""
    eval_pos = np.flatnonzero(eval_mask)
    if eval_pos.size != bundle.n_cycles:
        raise ValueError(f"eval_mask count {eval_pos.size} != bundle.n_cycles {bundle.n_cycles}")
    cids = bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
    anch_reason = bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)
    restart_flag = bundle.cycles["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
    tau_stop = bundle.cycles["p4a_tau_stop_s"].to_numpy(dtype=np.float64)
    exp20 = bundle.cycles["p4a_export_n_20"].to_numpy(dtype=np.int64)
    exp30 = bundle.cycles["p4a_export_n_30"].to_numpy(dtype=np.int64)
    y_ev = tel.y[eval_pos]

    not_tail = anch_reason != "tail_truncated"
    buckets: dict[str, np.ndarray] = {
        "normal_continuous": eval_pos[(y_ev == 0) & anch_valid & (~restart_flag) & (exp20 > 0) & not_tail],
        "missing_temp_p4a": eval_pos[(y_ev == 0) & anch_valid & (exp20 == 0) & not_tail],
        "broken_anchor": eval_pos[(~anch_valid) & not_tail],
        "early_unload": eval_pos[anch_valid & np.isfinite(tau_stop) & (tau_stop < 25.0) & not_tail],
        "restart_cycle": eval_pos[(y_ev == 0) & anch_valid & restart_flag & not_tail],
        "late_second_temp": eval_pos[anch_valid & (exp20 == 1) & (exp30 >= 2) & not_tail],
        "leak_cycle": eval_pos[(y_ev == 1) & not_tail],
    }
    chosen: list[int] = []
    seen: set[int] = set()
    for arr in buckets.values():
        cnt = 0
        for p in arr.tolist():
            if p not in seen:
                seen.add(p)
                chosen.append(int(p))
                cnt += 1
            if cnt >= max_per_bucket:
                break
    return chosen


def run_e0_and_prefix_checks(
    root: Path,
    replay_cfg: Mapping[str, Any],
    core_cfg: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    fixture_only: bool = False,
) -> dict[str, Any]:
    """Execute complete E0 verification: synthetic truncated fixtures, v1 audit, CU308 bug repro, A_rt, and prefix/label isolation."""
    base_out = (
        output_dir
        if output_dir is not None
        else (root / str(replay_cfg["outputs"]["experiments_dir"]))
    )
    e0_dir = base_out / str(replay_cfg["outputs"].get("e0_subdir", "e0_check"))
    trunc_dir = base_out / str(replay_cfg["outputs"].get("truncated_samples_subdir", "truncated_samples"))
    e0_dir.mkdir(parents=True, exist_ok=True)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    seed = int(replay_cfg.get("seed", core_cfg.get("seed", 42)))
    cutoffs = [int(c) for c in replay_cfg["replay_v2"]["prefix_cutoffs_s"]]

    # 1. Export zero-real-data truncated synthetic samples for B, C, and D.
    trunc_manifest = export_synthetic_truncated_samples(trunc_dir, core_cfg, seed=seed)

    # 2. Synthetic fixture prefix-invariance, delayed-arrival, and label-mutation checks.
    audit_rows: list[dict[str, Any]] = []
    fx_cu109 = make_replay_v2_fixture(machine="CU109", seed=seed, cfg=core_cfg)
    fx_cu308 = make_replay_v2_fixture(machine="CU308", sparse_temp=True, seed=seed + 1, cfg=core_cfg)

    rt_model = RealTimeRouteAModel(include_fresh_control=True, include_r30_control=True)
    for c_spec in rt_model.list_configs():
        out_syn = run_online_replay_v2(
            fx_cu109.fit_input, fx_cu109.cal_input, fx_cu109.eval_input,
            rt_model, c_spec, core_cfg, with_fallback=False, seed=seed,
        )
        p_res = verify_scorer_prefix_invariance(
            rt_model, c_spec, out_syn["fit_result"], fx_cu109.eval_input,
            cutoffs=cutoffs, with_fallback=False, cal_state=out_syn["calibration"],
        )
        audit_rows.append(
            {
                "scope": "synthetic_fixture",
                "machine": "CU109_SYNTH",
                "check_type": "prefix_truncate_p4a",
                "config_id": c_spec.config_id,
                "with_fallback": False,
                "n_cycles": p_res["n_cycles"],
                "mismatches": p_res["total_score_mismatches"] + p_res["total_decision_mismatches"],
                "passed": p_res["passed"],
            }
        )

    from capsule_leak_pred.models.joint_fpca import make_model as make_fpca_model

    fpca_adapter = V1RouteAdapter(make_fpca_model(), state_prefix="v1_fpca")
    d_pc3_spec = next(c for c in fpca_adapter.list_configs() if c.config_id == "D_temp_pc3_joint")
    out_syn_d = run_online_replay_v2(
        fx_cu308.fit_input, fx_cu308.cal_input, fx_cu308.eval_input,
        fpca_adapter, d_pc3_spec, core_cfg, with_fallback=True, seed=seed,
    )
    p_res_d = verify_scorer_prefix_invariance(
        fpca_adapter, d_pc3_spec, out_syn_d["fit_result"], fx_cu308.eval_input,
        cutoffs=cutoffs, with_fallback=True, cal_state=out_syn_d["calibration"],
    )
    audit_rows.append(
        {
            "scope": "synthetic_fixture",
            "machine": "CU308_SYNTH",
            "check_type": "prefix_truncate_p4a_with_causal_fallback",
            "config_id": d_pc3_spec.config_id,
            "with_fallback": True,
            "n_cycles": p_res_d["n_cycles"],
            "mismatches": p_res_d["total_score_mismatches"] + p_res_d["total_decision_mismatches"],
            "passed": p_res_d["passed"],
        }
    )

    if fixture_only:
        audit_df = pd.DataFrame(audit_rows)
        audit_df.to_csv(e0_dir / "e0_prefix_and_isolation_audit.csv", index=False, encoding="utf-8")
        manifest = {
            **_collect_v2_manifest_meta(root, replay_cfg, core_cfg, ("configs/replay_v2.yaml", "src/capsule_leak_pred/evaluation/replay_v2.py", "scripts/replay_v2.py")),
            "mode": "fixture_only",
            "truncated_samples_manifest": trunc_manifest,
            "all_audit_passed": bool(audit_df["passed"].all()),
        }
        (e0_dir / "e0_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "mode": "fixture_only",
            "e0_dir": str(e0_dir),
            "truncated_samples_dir": str(trunc_dir),
            "truncated_manifest": trunc_manifest,
            "audit": audit_df,
            "verification": pd.DataFrame(),
            "a_rt_metrics": pd.DataFrame(),
            "a_rt_cutoffs": pd.DataFrame(),
            "a_rt_stability": pd.DataFrame(),
            "a_rt_rolling_pooled": pd.DataFrame(),
            "cu308_bug_repro": pd.DataFrame(),
            "cu308_summary": {},
            "manifest": manifest,
        }

    # 3. Full Local Data E0 Verification (CU109, CU119, CU308, CU412; CU410 & CUG02 blocked).
    dev_machines = [str(m) for m in core_cfg["scope"]["dev_machines"]]
    shift_machines = [str(m) for m in core_cfg["scope"]["shift_stress_machines"]]
    all_machines = dev_machines + shift_machines
    assert_scope_allowed(all_machines, core_cfg)

    tel_by_mc = {mc: load_machine_telemetry(mc, root, core_cfg) for mc in all_machines}
    fit_end = int(core_cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(core_cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(core_cfg["splits"]["fixed"]["eval_start_day"])
    shift_day = int(core_cfg["splits"]["cu412_shift_day"])
    gap_sec = float(core_cfg["splits"]["event_gap_sec"])

    fixed_bundles: dict[str, JointInputBundle] = {}
    fixed_inputs_no_obs: dict[str, ReplayInputV2] = {}
    for mc in all_machines:
        tel = tel_by_mc[mc]
        fit_mask = (tel.days < fit_end) & (tel.y == 0)
        fref = fit_joint_reference(tel, fit_mask, core_cfg)
        b_full = extract_joint_bundle(tel, fref, core_cfg, split_role="full", fold_id=0)
        fixed_bundles[mc] = b_full
        fixed_inputs_no_obs[mc] = ReplayInputV2(
            mc, "full", 0, b_full, observations=None,
            arrival_time_mode=str(replay_cfg["replay_v2"]["arrival_time_mode"]),
            arrival_time_is_simulated=bool(replay_cfg["replay_v2"]["arrival_time_is_simulated"]),
        )

    # 3a. Read-only v1 audit on 10,758 eval cycles.
    v1_audit = _audit_v1_baseline_readonly(root, tel_by_mc, fixed_bundles, replay_cfg, core_cfg)
    verify_rows_df = v1_audit["verification"]

    # 3b. CU308 D_temp_pc3_joint fallback bug reproduction and v2 per-timestamp fix verification.
    cu308_df, cu308_summary = _reproduce_cu308_fallback_bug_and_fix(
        root, tel_by_mc["CU308"], fixed_bundles["CU308"], replay_cfg, core_cfg
    )
    extra_checks = [
        {
            "check": "CU308_D_pc3_joint_v1_bug_reproduction",
            "machine": "CU308",
            "status": "EXACT_MATCH" if cu308_summary["all_v1_bug_reproduced"] else "DEVIATION",
            "deviations": "none" if cu308_summary["all_v1_bug_reproduced"] else "count_mismatch",
            "summary": json.dumps(cu308_summary, ensure_ascii=False),
        },
        {
            "check": "CU308_D_pc3_joint_v2_causal_fallback_prefix_exact",
            "machine": "CU308",
            "status": "EXACT_MATCH" if cu308_summary["all_v2_causal_prefix_exact"] else "DEVIATION",
            "deviations": "none" if cu308_summary["all_v2_causal_prefix_exact"] else "prefix_mismatch",
            "summary": json.dumps(cu308_summary, ensure_ascii=False),
        },
    ]

    # 3c. Real-time Route A (A_rt_r20, A_rt_r20_fresh, A_rt_r30) fixed split + comparison vs historical A0_r20.
    a_rt_metric_rows: list[dict[str, Any]] = list(v1_audit["a0_metrics_rows"])
    a_rt_cutoff_rows: list[dict[str, Any]] = []
    a_rt_stab_rows: list[dict[str, Any]] = list(v1_audit["a0_stability_rows"])
    a_rt_by_mc_cfg: dict[str, dict[str, dict[str, Any]]] = {mc: {} for mc in dev_machines}
    rt_configs = rt_model.list_configs()
    cfg_rt_r20 = rt_configs[0]

    a_rt_vs_a0_diffs: dict[str, dict[str, int]] = {}
    fresh_vs_obs_diffs: dict[str, dict[str, int]] = {}
    tail_truncated_counts: dict[str, int] = {}

    for mc in all_machines:
        tel = tel_by_mc[mc]
        fit_mask = (tel.days < fit_end) & (tel.y == 0)
        cal_mask = (tel.days >= fit_end) & (tel.days < cal_end) & (tel.y == 0)
        eval_mask = tel.days >= eval_start
        ev_ids, is_first, pos_seq = assign_leak_events(tel.starts, tel.y, gap_sec)

        full_in = fixed_inputs_no_obs[mc]
        fit_in = full_in.subset(fit_mask, split_role="fit", fold_id=0)
        cal_in = full_in.subset(cal_mask, split_role="cal", fold_id=0)
        eval_in = full_in.subset(eval_mask, split_role="eval", fold_id=0)
        y_ev = tel.y[eval_mask]
        ev_ev = ev_ids[eval_mask]
        first_ev = is_first[eval_mask]
        pseq_ev = pos_seq[eval_mask]
        eval_mask_all = np.ones(eval_in.n_cycles, dtype=bool)
        tail_truncated_counts[mc] = int(
            (eval_in.cycles["anchor_reason"].fillna("").astype(str) == "tail_truncated").sum()
        )

        a0_ref_dec = v1_audit["a0_r20_dec_by_mc"][mc]
        mc_out_map: dict[str, dict[str, Any]] = {}
        for c_spec in rt_configs:
            out_r = run_online_replay_v2(
                fit_in, cal_in, eval_in, rt_model, c_spec, core_cfg, with_fallback=False, seed=seed, fold_id=0
            )
            dec_r: CycleDecisionV2 = out_r["decisions"]
            cal_r: JointCalibrationState = out_r["calibration"]
            met_r = compute_phase4_metrics(
                eval_in.cycles, y_ev, dec_r, eval_mask_all, ev_ev, first_ev, pseq_ev,
                core_cfg, calibration=cal_r, ref_decisions=a0_ref_dec,
            )
            a_rt_metric_rows.append(strip_internal_metric_fields(met_r))
            restart_flag = eval_in.cycles["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
            a_rt_stab_rows.append(
                compute_regime_stability(
                    y_ev, dec_r, ~restart_flag, restart_flag, first_ev, core_cfg,
                    regime_name="restart_vs_continuous", pre_label="continuous", post_label="restart",
                )
            )
            if mc == "CU412":
                ev_days = eval_in.cycles["day"].to_numpy(dtype=np.int64)
                a_rt_stab_rows.append(
                    compute_regime_stability(
                        y_ev, dec_r, ev_days < shift_day, ev_days >= shift_day, first_ev, core_cfg,
                        regime_name="cu412_dec4_shift", pre_label="pre_dec4", post_label="post_dec4",
                    )
                )
            for cut in (10, 20, 30):
                dec_cut = aggregate_cycle_decisions_v2(
                    out_r["eval_scores"],
                    eval_in,
                    cal_r,
                    max_rel_t0_s=float(cut),
                    max_arrival_rel_t0_s=float(cut),
                )
                cm = strip_internal_metric_fields(
                    compute_phase4_metrics(
                        eval_in.cycles, y_ev, dec_cut, eval_mask_all, ev_ev, first_ev, pseq_ev,
                        core_cfg, calibration=cal_r,
                    )
                )
                cm["cutoff_s"] = int(cut)
                a_rt_cutoff_rows.append(cm)

            mc_out_map[c_spec.config_id] = {"metrics": met_r, "decisions": dec_r, "fit_result": out_r["fit_result"], "calibration": cal_r}
            if mc in dev_machines:
                a_rt_by_mc_cfg[mc][c_spec.config_id] = mc_out_map[c_spec.config_id]

            # Real-data truncate_p4a invariance on ALL eval cycles of this machine.
            p_mc = verify_scorer_prefix_invariance(
                rt_model, c_spec, out_r["fit_result"], eval_in,
                cutoffs=cutoffs, with_fallback=False, cal_state=cal_r,
            )
            audit_rows.append(
                {
                    "scope": "real_eval_full",
                    "machine": mc,
                    "check_type": "prefix_truncate_p4a",
                    "config_id": c_spec.config_id,
                    "with_fallback": False,
                    "n_cycles": p_mc["n_cycles"],
                    "mismatches": p_mc["total_score_mismatches"] + p_mc["total_decision_mismatches"],
                    "passed": p_mc["passed"],
                }
            )

        # Compare A_rt_r20 vs historical A0_r20 and A_rt_r20_fresh vs A_rt_r20.
        d_rt: CycleDecisionV2 = mc_out_map["A_rt_r20"]["decisions"]
        d_fr: CycleDecisionV2 = mc_out_map["A_rt_r20_fresh"]["decisions"]
        a_rt_vs_a0_diffs[mc] = {
            "scorable_diff": int(np.sum(d_rt.scorable != a0_ref_dec.scorable)),
            "alarm_diff": int(np.sum(d_rt.alarm != a0_ref_dec.alarm)),
            "rel_t0_diff": int(
                np.sum(
                    d_rt.alarm
                    & a0_ref_dec.alarm
                    & (~np.isclose(d_rt.first_alarm_rel_t0_s, a0_ref_dec.first_alarm_rel_t0_s, atol=1e-6, equal_nan=True))
                )
            ),
        }
        fresh_vs_obs_diffs[mc] = {
            "scorable_diff": int(np.sum(d_fr.scorable != d_rt.scorable)),
            "alarm_diff": int(np.sum(d_fr.alarm != d_rt.alarm)),
            "rel_t0_diff": int(
                np.sum(
                    d_fr.alarm
                    & d_rt.alarm
                    & (~np.isclose(d_fr.first_alarm_rel_t0_s, d_rt.first_alarm_rel_t0_s, atol=1e-6, equal_nan=True))
                )
            ),
        }

        # Stratified raw-telemetry future-corruption check for A_rt_r20 (and D_temp_pc3_joint on CU308).
        strat_pos = _pick_stratified_real_cycles(
            tel, eval_in.bundle, eval_mask, max_per_bucket=int(replay_cfg["replay_v2"].get("raw_corruption_sample_per_archetype", 2))
        )
        if strat_pos:
            raw_res_a = verify_raw_telemetry_corruption_invariance(
                tel,
                eval_in.fit_ref,
                core_cfg,
                strat_pos,
                rt_model,
                cfg_rt_r20,
                mc_out_map["A_rt_r20"]["fit_result"],
                cutoffs=(0, 10, 20),
                with_fallback=False,
                cal_state=mc_out_map["A_rt_r20"]["calibration"],
            )
            audit_rows.append(
                {
                    "scope": "real_raw_telemetry_stratified",
                    "machine": mc,
                    "check_type": "raw_telemetry_future_corruption",
                    "config_id": cfg_rt_r20.config_id,
                    "with_fallback": False,
                    "n_cycles": raw_res_a["n_sampled_cycles"],
                    "mismatches": raw_res_a["obs_mismatches"] + raw_res_a["score_mismatches"] + raw_res_a["decision_mismatches"],
                    "passed": raw_res_a["passed"],
                }
            )
            if mc == "CU308":
                fit_d_308 = fpca_adapter.fit(fit_in, d_pc3_spec, seed=seed)
                raw_res_d = verify_raw_telemetry_corruption_invariance(
                    tel,
                    eval_in.fit_ref,
                    core_cfg,
                    strat_pos,
                    fpca_adapter,
                    d_pc3_spec,
                    fit_d_308,
                    cutoffs=(0, 10, 20, 25),
                    with_fallback=True,
                )
                audit_rows.append(
                    {
                        "scope": "real_raw_telemetry_stratified",
                        "machine": mc,
                        "check_type": "raw_telemetry_future_corruption_with_fallback",
                        "config_id": d_pc3_spec.config_id,
                        "with_fallback": True,
                        "n_cycles": raw_res_d["n_sampled_cycles"],
                        "mismatches": raw_res_d["obs_mismatches"] + raw_res_d["score_mismatches"] + raw_res_d["decision_mismatches"],
                        "passed": raw_res_d["passed"],
                    }
                )

        # Label deletion & permutation invariance on real eval data.
        lbl_res = verify_future_label_mutation_invariance(
            tel, core_cfg, rt_model, cfg_rt_r20, with_fallback=False, seed=seed
        )
        audit_rows.append(
            {
                "scope": "real_eval_full",
                "machine": mc,
                "check_type": "eval_label_delete_and_permute_invariance",
                "config_id": cfg_rt_r20.config_id,
                "with_fallback": False,
                "n_cycles": lbl_res["eval_n"],
                "mismatches": lbl_res["zero_label_diff_n"] + lbl_res["permuted_label_diff_n"],
                "passed": lbl_res["passed"],
            }
        )

    # Pooled dev metrics for real-time Route A configs.
    for c_spec in rt_configs:
        p_row = pool_phase4_metrics(
            [a_rt_by_mc_cfg[mc][c_spec.config_id]["metrics"] for mc in dev_machines],
            core_cfg,
            label="POOLED_DEV",
        )
        a_rt_metric_rows.append(p_row)

    # Check A_rt_r20 == A0_r20 on all 10,758 cycles.
    a_rt_exact = all(
        d["scorable_diff"] == 0 and d["alarm_diff"] == 0 and d["rel_t0_diff"] == 0
        for d in a_rt_vs_a0_diffs.values()
    )
    extra_checks.append(
        {
            "check": "A_rt_r20_vs_historical_A0_r20_equivalence",
            "machine": "ALL_4",
            "status": "EXACT_MATCH" if a_rt_exact else "DEVIATION",
            "deviations": "none" if a_rt_exact else json.dumps(a_rt_vs_a0_diffs, ensure_ascii=False),
            "summary": json.dumps({"vs_a0": a_rt_vs_a0_diffs, "fresh_vs_obs": fresh_vs_obs_diffs}, ensure_ascii=False),
        }
    )

    # 3d. Rolling-fold A_rt_r20 across feedback modes on dev machines.
    a_rt_rolling_rows: list[dict[str, Any]] = []
    for fb_spec in core_cfg["splits"]["feedback_modes"]:
        fb_name = str(fb_spec["name"])
        fb_kind = str(fb_spec["kind"])
        fb_delay = int(fb_spec.get("delay_days", 0))
        mc_pooled_list: list[dict[str, Any]] = []
        for mc in dev_machines:
            tel = tel_by_mc[mc]
            _, ev_ids, is_first, pos_seq, outer_folds = build_rolling_fold_assignments(
                tel.starts, tel.days, tel.y, core_cfg
            )
            n_c = len(tel.starts)
            stitched = CycleDecisionV2(
                machine=mc,
                route="A",
                config_id="A_rt_r20",
                cycle_idx=tel.cycle_idx.copy(),
                scorable=np.zeros(n_c, dtype=bool),
                alarm=np.zeros(n_c, dtype=bool),
                decision_status=np.full(n_c, "insufficient_info", dtype=object),
                max_score=np.full(n_c, np.nan, dtype=np.float64),
                first_alarm_rel_t0_s=np.full(n_c, np.nan, dtype=np.float64),
                first_alarm_obs_time_s=np.full(n_c, np.nan, dtype=np.float64),
                first_alarm_arrival_time_s=np.full(n_c, np.nan, dtype=np.float64),
                first_alarm_abs_time_s=np.full(n_c, np.nan, dtype=np.float64),
                first_alarm_stage=np.full(n_c, "none", dtype=object),
                first_alarm_branch=np.full(n_c, "none", dtype=object),
                first_alarm_timing_label=np.full(n_c, "none", dtype=object),
                trigger_source=np.full(n_c, "none", dtype=object),
                fallback_used=np.zeros(n_c, dtype=bool),
                unscorable_reason=np.full(n_c, "", dtype=object),
                thresholds=np.full(n_c, np.nan, dtype=np.float64),
                threshold=float("nan"),
                state_versions=np.full(n_c, INTERFACE_VERSION_V2, dtype=object),
                calibration_status="pooled",
                rank_resolution_sufficient=True,
            )
            all_ev_m = np.zeros(n_c, dtype=bool)
            prior_cal: JointCalibrationState | None = None
            for fs in outer_folds:
                fid = int(fs["fold_id"])
                ev_m = fs["eval_mask"]
                if not np.any(ev_m):
                    continue
                all_ev_m |= ev_m
                fit_m = fs["fit_frozen"] if fb_kind == "frozen_initial" else (
                    fs["fit_ideal"] if fb_kind == "ideal_historical_labels" else (
                        (tel.days < int(fs["cal_start_day"])) & np.where(tel.days < int(fs["eval_start_day"]) - fb_delay, tel.y == 0, True)
                    )
                )
                cal_m = fs["cal_frozen"] if fb_kind == "frozen_initial" else (
                    fs["cal_ideal"] if fb_kind == "ideal_historical_labels" else (
                        (tel.days >= int(fs["cal_start_day"])) & (tel.days < int(fs["eval_start_day"])) & np.where(tel.days < int(fs["eval_start_day"]) - fb_delay, tel.y == 0, True)
                    )
                )
                if fb_kind == "frozen_initial":
                    base_in = fixed_inputs_no_obs[mc]
                    fit_in = base_in.subset(fit_m, split_role="fit", fold_id=fid)
                    cal_in = base_in.subset(cal_m, split_role="cal", fold_id=fid)
                    ev_in = base_in.subset(ev_m, split_role="eval", fold_id=fid)
                else:
                    fref = fit_joint_reference(tel, fit_m, core_cfg) if int(np.sum(fit_m)) >= 10 else fixed_bundles[mc].fit_ref
                    need_m = fit_m | cal_m | ev_m
                    fold_b = extract_joint_bundle(tel, fref, core_cfg, cycle_mask=need_m, split_role="fold", fold_id=fid)
                    fold_in = ReplayInputV2(mc, "fold", fid, fold_b, observations=None)
                    need_pos = np.flatnonzero(need_m)
                    fit_in = fold_in.subset(fit_m[need_pos], split_role="fit", fold_id=fid)
                    cal_in = fold_in.subset(cal_m[need_pos], split_role="cal", fold_id=fid)
                    ev_in = fold_in.subset(ev_m[need_pos], split_role="eval", fold_id=fid)

                out_f = run_online_replay_v2(
                    fit_in, cal_in, ev_in, rt_model, cfg_rt_r20, core_cfg,
                    with_fallback=False, seed=seed, fold_id=fid, prior_valid_calibration=prior_cal,
                )
                c_f: JointCalibrationState = out_f["calibration"]
                if c_f.rank_resolution_sufficient and math.isfinite(c_f.threshold):
                    prior_cal = c_f
                d_f: CycleDecisionV2 = out_f["decisions"]
                stitched.scorable[ev_m] = d_f.scorable
                stitched.alarm[ev_m] = d_f.alarm
                stitched.decision_status[ev_m] = d_f.decision_status
                stitched.max_score[ev_m] = d_f.max_score
                stitched.first_alarm_rel_t0_s[ev_m] = d_f.first_alarm_rel_t0_s
                stitched.first_alarm_obs_time_s[ev_m] = d_f.first_alarm_obs_time_s
                stitched.first_alarm_arrival_time_s[ev_m] = d_f.first_alarm_arrival_time_s
                stitched.first_alarm_abs_time_s[ev_m] = d_f.first_alarm_abs_time_s
                stitched.first_alarm_stage[ev_m] = d_f.first_alarm_stage
                stitched.first_alarm_branch[ev_m] = d_f.first_alarm_branch
                stitched.first_alarm_timing_label[ev_m] = d_f.first_alarm_timing_label
                stitched.trigger_source[ev_m] = d_f.trigger_source
                stitched.fallback_used[ev_m] = d_f.fallback_used
                stitched.unscorable_reason[ev_m] = d_f.unscorable_reason
                stitched.thresholds[ev_m] = d_f.thresholds
                stitched.state_versions[ev_m] = d_f.state_versions
                stitched.rank_resolution_sufficient = bool(stitched.rank_resolution_sufficient and d_f.rank_resolution_sufficient)

            pm = compute_phase4_metrics(
                fixed_bundles[mc].cycles, tel.y, stitched, all_ev_m, ev_ids, is_first, pos_seq, core_cfg
            )
            mc_pooled_list.append(pm)
            pm_clean = strip_internal_metric_fields(pm)
            pm_clean["feedback_mode"] = fb_name
            a_rt_rolling_rows.append(pm_clean)
        pooled_fb = pool_phase4_metrics(mc_pooled_list, core_cfg, label="POOLED_DEV")
        pooled_fb["feedback_mode"] = fb_name
        a_rt_rolling_rows.append(pooled_fb)

    verify_all_df = pd.concat([verify_rows_df, pd.DataFrame(extra_checks)], ignore_index=True)
    a_rt_metrics_df = pd.DataFrame(a_rt_metric_rows)
    a_rt_cutoffs_df = pd.DataFrame(a_rt_cutoff_rows)
    a_rt_stability_df = pd.DataFrame(a_rt_stab_rows)
    a_rt_rolling_df = pd.DataFrame(a_rt_rolling_rows)
    audit_df = pd.DataFrame(audit_rows)

    exports = {
        "e0_verification_checks.csv": verify_all_df,
        "e0_a_rt_four_metrics.csv": a_rt_metrics_df,
        "e0_a_rt_cutoffs_10_20_30.csv": a_rt_cutoffs_df,
        "e0_a_rt_stability.csv": a_rt_stability_df,
        "e0_a_rt_rolling_pooled.csv": a_rt_rolling_df,
        "e0_cu308_fallback_bug_repro.csv": cu308_df,
        "e0_prefix_and_isolation_audit.csv": audit_df,
    }
    for fname, frame in exports.items():
        frame.to_csv(e0_dir / fname, index=False, float_format="%.6g", encoding="utf-8")

    all_ver_exact = bool((verify_all_df["status"] == "EXACT_MATCH").all()) if not verify_all_df.empty else False
    all_audit_ok = bool(audit_df["passed"].all()) if not audit_df.empty else False

    manifest = {
        **_collect_v2_manifest_meta(
            root,
            replay_cfg,
            core_cfg,
            (
                "configs/joint_core.yaml",
                "configs/replay_v2.yaml",
                "src/capsule_leak_pred/features/joint_inputs.py",
                "src/capsule_leak_pred/evaluation/joint_selection.py",
                "src/capsule_leak_pred/evaluation/replay_v2.py",
                "scripts/replay_v2.py",
            ),
        ),
        "mode": "e0_check_prefix",
        "authorized_machines_loaded": all_machines,
        "excluded_frozen_machines": list(core_cfg["scope"]["excluded_frozen_machines"]),
        "input_cycle_counts": {mc: int(len(tel_by_mc[mc].starts)) for mc in all_machines},
        "tail_truncated_eval_cycles": tail_truncated_counts,
        "a_rt_vs_a0_diffs": a_rt_vs_a0_diffs,
        "a_rt_fresh_vs_obs_diffs": fresh_vs_obs_diffs,
        "cu308_bug_repro_summary": cu308_summary,
        "truncated_samples_manifest": trunc_manifest,
        "all_verification_exact": all_ver_exact,
        "all_prefix_and_isolation_passed": all_audit_ok,
    }
    (e0_dir / "e0_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "mode": "e0_check_prefix",
        "e0_dir": str(e0_dir),
        "truncated_samples_dir": str(trunc_dir),
        "truncated_manifest": trunc_manifest,
        "verification": verify_all_df,
        "a_rt_metrics": a_rt_metrics_df,
        "a_rt_cutoffs": a_rt_cutoffs_df,
        "a_rt_stability": a_rt_stability_df,
        "a_rt_rolling_pooled": a_rt_rolling_df,
        "cu308_bug_repro": cu308_df,
        "cu308_summary": cu308_summary,
        "audit": audit_df,
        "manifest": manifest,
    }


__all__ = [
    "ARCHETYPE_NAMES",
    "CAUSAL_OBS_COLUMNS",
    "INTERFACE_VERSION_V2",
    "OPTIONAL_SCORE_COLUMNS_V2",
    "PER_TIME_SCORE_COLUMNS_V2",
    "AdaptiveThresholdPolicy",
    "CausalScorerModel",
    "CycleDecisionV2",
    "FixedThresholdPolicy",
    "PreparedScoreFrameV2",
    "RealTimeRouteAModel",
    "RegimeCycleMeta",
    "RegimeModelState",
    "RegimeUpdateRecord",
    "ReplayInputV2",
    "ReplayV2Fixture",
    "StreamingRegimeModel",
    "ThresholdDecision",
    "ThresholdPolicySpec",
    "ThresholdState",
    "V1RouteAdapter",
    "adapt_v1_scores_to_v2",
    "aggregate_cycle_decisions_v2",
    "build_causal_observation_frame",
    "build_not_applicable_score_frame_v2",
    "build_per_time_score_frame_v2",
    "build_replay_input_v2",
    "calibrate_joint_scores_v2",
    "compute_unified_scores_array_v2",
    "compute_whole_cycle_max_scores_v2",
    "export_synthetic_truncated_samples",
    "load_replay_v2_config",
    "make_replay_v2_fixture",
    "make_rt_r20_config",
    "make_rt_r30_config",
    "make_truncated_replay_samples",
    "prepare_score_frame_v2",
    "resolve_causal_per_time_scores",
    "run_e0_and_prefix_checks",
    "run_online_replay_v2",
    "validate_per_time_scores_v2",
    "verify_future_label_mutation_invariance",
    "verify_raw_telemetry_corruption_invariance",
    "verify_scorer_prefix_invariance",
]
