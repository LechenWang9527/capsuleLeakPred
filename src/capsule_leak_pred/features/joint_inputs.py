"""Shared causal inputs, minimal fixtures, and unified B/C/D model contracts for Phase 4.

Module Dependency Rule (Anti-Circular-Import Contract)
------------------------------------------------------
Route implementations in ``src/capsule_leak_pred/models/joint_md.py`` (Route B),
``src/capsule_leak_pred/models/joint_gmm.py`` (Route C), and
``src/capsule_leak_pred/models/joint_fpca.py`` (Route D) MUST import all shared
input types, protocol definitions, and score builders ONLY from this module
(``capsule_leak_pred.features.joint_inputs``). They must NEVER import
``capsule_leak_pred.evaluation.joint_selection``.

Unified Route Interface (Routes A, B, C, D)
-------------------------------------------
Every route implements :class:`JointRouteModel`:

1. ``list_configs() -> list[RouteConfigSpec]``
   Returns pre-registered candidate configurations (at most 12 per machine/fold for
   Routes B, C, and D). Exactly one configuration per route should set
   ``is_default_start=True`` for folds with insufficient prior inner history.
2. ``fit(train_bundle: JointInputBundle, config: RouteConfigSpec, seed: int = 42) -> RouteFitResult``
   Fits strictly on ``train_bundle`` (historical fit-fold normal cycles only; NO label
   columns exist in ``JointInputBundle.cycles``). When a required sensor channel is
   unavailable in ``train_bundle.channel_availability`` or the fit fails/is degenerate,
   return ``RouteFitResult(applicable=False, status="not_applicable"|"fit_failed"|"degenerate", ...)``
   rather than silently imputing zeros or dropping records.
3. ``score(eval_bundle: JointInputBundle, fit_result: RouteFitResult) -> pd.DataFrame``
   Returns per-timestamp raw anomaly scores (higher = more anomalous) with exact
   required columns :data:`PER_TIME_SCORE_COLUMNS`:
   - ``machine`` (str): Machine ID matching ``eval_bundle.machine``.
   - ``cycle_idx`` (int64): Exact cycle ID from ``eval_bundle.cycles["cycle_idx"]``.
   - ``config_id`` (str): Matches ``fit_result.config.config_id``.
   - ``branch`` (str): Branch name within this config (e.g., ``"p4a_main"``, ``"early_p2_p3"``,
     ``"p4a_late"``, ``"gmr_p4a"``, ``"fpca_p4a"``).
   - ``rel_t0_s`` (float64): Decision timestamp in seconds relative to exhaust anchor ``t0``
     (``0..30`` during P4A; negative for causal pre-exhaust checkpoints when ``t0`` is known;
     ``NaN`` if cycle has no valid ``t0``).
   - ``abs_time_s`` (float64): Absolute machine clock second (causally observable even when
     ``anchor_valid`` is False; for P4A, ``anchor_sec + rel_t0_s``).
   - ``raw_score`` (float64): Uncalibrated anomaly score; finite iff ``scorable`` is True,
     ``NaN`` iff ``scorable`` is False.
   - ``scorable`` (bool): Whether a valid causal score was computed at this timestamp.
   - ``reason`` (str): ``""`` or ``"ok"`` when ``scorable`` is True; non-empty diagnostic code
     when ``scorable`` is False or config is not applicable.
   Optional diagnostic columns (:data:`OPTIONAL_SCORE_COLUMNS`):
   - ``timing_label`` (str): e.g., ``"causal_online_p4a"``, ``"causal_online_pre_t0"``.
   - ``fallback_used`` (bool): True if an internal model fallback was used.
   - ``support_n`` (float): Fit support count (e.g. GMM cluster size or valid fit N).
   - ``is_applicable`` (bool): Whether the fitted configuration was applicable.

   Every ``cycle_idx`` in ``eval_bundle.cycles`` MUST appear at least once in the output
   DataFrame (unscorable cycles emit at least one row with ``scorable=False``,
   ``raw_score=NaN``, and non-empty ``reason``). Route A owns all whole-cycle scaling,
   order-statistic thresholding, first-alarm resolution, A_r20 fallback simulation, and
   evaluation labels.

Input Field Dictionary (``JointInputBundle``)
---------------------------------------------
``bundle.cycles`` (DataFrame, 1:1 with input cycles, strictly NO label columns):
- Identity & boundaries:
  - ``machine``, ``cycle_idx``, ``start_sec``, ``day``, ``date``
  - ``anchor_valid`` (bool): Causal 6-bar exhaust drop with >=8 bar pre-exhaust plateau.
  - ``anchor_sec`` (float): Exhaust zero-point ``t0`` in machine seconds (``NaN`` if invalid).
  - ``anchor_rel_start_s`` (float): ``anchor_sec - start_sec``.
  - ``anchor_reason`` (str): Reason code when ``anchor_valid`` is False.
  - ``t_p1_end_s``, ``t_p2a_end_s``, ``t_p2b_end_s``, ``p2b_confirm_abs_s``,
    ``t_p3a_start_s``, ``t_p3a_end_s``, ``t_p3b_start_s``, ``t_p3b_online_end_s``,
    ``p3b_online_peak_abs_s``: Strictly causal absolute timestamps (machine seconds).
  - ``p4a_tau_stop_s`` (float): Causal unload stop offset in ``[10, 31]`` (``31`` if not hit).
  - ``p4a_stop_reason`` (str): ``"valve_lift"``, ``"pressure_rebound"``, ``"cap_30s"``, ``"no_anchor"``.
  - ``p4a_boundary_uncertain`` (bool): End-of-window diagnostic flag (do NOT use at ``tau < 30``;
    use causal ``curves.before_unload_mask`` and ``curves.late_gate_ok_mask`` instead).
  - ``p4a_first_temp_tau_s``, ``p4a_fresh_n_20``, ``p4a_fresh_n_30``, ``p4a_export_n_20``,
    ``p4a_export_n_30``: Sparsity / refresh diagnostics.
- Route C process covariates (:data:`PROCESS_FEATURE_COLS`):
  - ``p0_restart_flag`` (0/1): 1 if start gap from previous cycle > 1800 s.
  - ``p1_pressurize_dur_s`` (s): Causal P1 pressurization duration.
  - ``p1_plateau_pressure_bar`` (bar): High-pressure P1 plateau median.
  - ``p3b_hold_pressure_bar`` (bar): Mid-pressure P3B hold median pressure (prior to exhaust).
  - ``p3b_hold_valve_pct`` (%): Mid-pressure P3B mean valve opening (``NaN`` if valve inactive in fit).
- Route C pre-exhaust thermal covariates (:data:`THERMAL_STATE_FEATURE_COLS`):
  - ``p0_init_temp_c`` (C): Median temperature in ``[start - 30, start]``.
  - ``p3b_pre_temp_at_t0_c`` (C): Pre-exhaust baseline temperature ``ref_t0`` in ``[t0 - 30, t0)``
    (fallback ``[t0 - 60, t0)``).
  - ``p3b_pre_slope_at_t0_c`` (C): ``ref_t0 - median(T[t0 - 120, t0 - 90))``.
- Route B early-stage P2/P3 residual features (:data:`EARLY_BRANCH_FEATURE_COLS`):
  - ``p2a_temp_dev_med_c`` (C): Median P2A cooling temperature residual (confirmed at ``t_p2a_end_s``).
  - ``p2b_temp_resid_med_c`` (C): Median P2B steady temperature residual (confirmed at ``p2b_confirm_abs_s``).
  - ``p3a_temp_dev_at_p_c`` (C): Median P3A ramp temperature residual at matched pressure
    (confirmed at ``t_p3a_end_s``).
  - ``p3b_online_slope_c`` (C): Causal online P3B warming slope (confirmed at ``p3b_online_peak_abs_s``).

``bundle.curves`` (:class:`JointPrefixCurves`, aligned row-for-row with ``bundle.cycles``):
- P4A grid ``p4a_offsets_s = [0, 1, ..., 30]`` (shape ``(N, 31)``):
  - ``temp_rise``: ``T(t0 + tau) - ref_t0`` (``NaN`` when unobserved).
  - ``temp_raw``: ``T(t0 + tau)``.
  - ``traj_dev``: ``temp_rise - fit_ref.stage_ref.p4a_delta_time_med``.
  - ``pprog_dev``: ``temp_rise - mu_phi(pressure_progress)``.
  - ``running_max_temp_rise``: Strictly causal cumulative max of ``temp_rise`` over ``[0, tau]``.
  - ``running_max_traj_dev``: Strictly causal cumulative max of ``traj_dev`` over ``[0, tau]``.
  - ``pressure``: Actual bladder pressure ``P(t0 + tau)`` in bar.
  - ``pressure_norm``: ``P(t0 + tau) / p4a_p_pre_bar``.
  - ``pressure_progress``: ``clip((p4a_p_pre_bar - P) / p4a_p_pre_bar, 0, 1)``.
  - ``press_pos_dev_signed``: ``P(t0 + tau) - fit_ref.p4a_pressure_time_med[tau]``.
  - ``press_pos_dev_abs``: ``abs(press_pos_dev_signed)``.
  - ``valve``: Control valve opening (%) (``NaN`` if unavailable).
  - ``valve_pprog_dev_signed``: ``V(t0 + tau) - mu_valve(pressure_progress)`` (``NaN`` if P4A valve inactive).
  - ``valve_pprog_dev_abs``: ``abs(valve_pprog_dev_signed)``.
  - ``valve_comp_resid``: ``traj_dev - beta_v * max(0, V - v_base)`` (``NaN`` if P4A valve inactive).
  - ``temp_obs_mask``, ``temp_fresh_mask``, ``pressure_obs_mask``, ``pressure_fresh_mask``,
    ``valve_obs_mask``: Boolean availability / genuine value-change masks.
  - ``before_unload_mask``: Strictly causal ``tau < p4a_tau_stop_s``.
  - ``late_gate_ok_mask``: Strictly causal late-window permission for ``tau in 21..30``.
  - ``decision_change_mask``: True at ``tau == 0`` (when anchor valid) or sensor value change.
- Pre-exhaust P3B-to-t0 prefix grid ``pre_offsets_s = [-60, ..., -1]`` (shape ``(N, 60)``):
  - ``pre_temp_rise``, ``pre_temp_raw``, ``pre_pressure``, ``pre_pressure_norm``
  - ``pre_temp_obs_mask``, ``pre_temp_fresh_mask``, ``pre_pressure_obs_mask``
  At any exhaust time ``tau >= 0``, concatenating ``pre_*`` with ``p4a_*[:, :tau + 1]`` yields a
  strictly causal, elapsed-time-aligned prefix from online mid-pressure hold through ``t0 + tau``.

Minimal Call Example for B/C/D Self-Tests
-----------------------------------------
::

    from capsule_leak_pred.features.joint_inputs import (
        build_per_time_score_frame,
        make_minimal_joint_fixture,
        validate_per_time_scores,
    )

    fx = make_minimal_joint_fixture(machine="CU109", seed=42)
    cfg_spec = my_model.list_configs()[0]
    fit_res = my_model.fit(fx.fit_bundle, cfg_spec, seed=42)
    scores_df = my_model.score(fx.eval_bundle, fit_res)
    validate_per_time_scores(scores_df, fx.eval_bundle, cfg_spec)
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from capsule_leak_pred.features.stage_selection import (
    FitStageReference,
    MachineTelemetry,
    _detect_causal_b_p4b_stop,
    _detect_causal_exhaust_anchor,
    _detect_causal_p1_and_pre_stages,
    _detect_value_change_fresh,
    _finite_mean,
    _finite_median,
    _lookup_bin_curve,
    _safe_slice,
    _safe_slice_bool,
    assert_scope_allowed,
    extract_cycle_causal_features,
    fit_stage_reference,
    load_machine_telemetry,
    load_stage_config,
)

LOGGER = logging.getLogger(__name__)

INTERFACE_VERSION = "joint_v1.0"

FORBIDDEN_INPUT_LABEL_COLS: frozenset[str] = frozenset(
    {
        "y",
        "target_leak",
        "event_id",
        "is_first_tire",
        "pos_seq",
        "meta_qc_class",
    }
)

CYCLE_IDENTITY_COLS: tuple[str, ...] = (
    "machine",
    "cycle_idx",
    "start_sec",
    "day",
    "date",
)

PROCESS_FEATURE_COLS: tuple[str, ...] = (
    "p0_restart_flag",
    "p1_pressurize_dur_s",
    "p1_plateau_pressure_bar",
    "p3b_hold_pressure_bar",
    "p3b_hold_valve_pct",
)

PROCESS_NO_RESTART_COLS: tuple[str, ...] = (
    "p1_pressurize_dur_s",
    "p1_plateau_pressure_bar",
    "p3b_hold_pressure_bar",
    "p3b_hold_valve_pct",
)

THERMAL_STATE_FEATURE_COLS: tuple[str, ...] = (
    "p0_init_temp_c",
    "p3b_pre_temp_at_t0_c",
    "p3b_pre_slope_at_t0_c",
)

EARLY_BRANCH_FEATURE_COLS: tuple[str, ...] = (
    "p2a_temp_dev_med_c",
    "p2b_temp_resid_med_c",
    "p3a_temp_dev_at_p_c",
    "p3b_online_slope_c",
)

EARLY_BRANCH_TIME_COLS: dict[str, str] = {
    "p2a_temp_dev_med_c": "t_p2a_end_s",
    "p2b_temp_resid_med_c": "p2b_confirm_abs_s",
    "p3a_temp_dev_at_p_c": "t_p3a_end_s",
    "p3b_online_slope_c": "p3b_online_peak_abs_s",
}

PER_TIME_SCORE_COLUMNS: tuple[str, ...] = (
    "machine",
    "cycle_idx",
    "config_id",
    "branch",
    "rel_t0_s",
    "abs_time_s",
    "raw_score",
    "scorable",
    "reason",
)

OPTIONAL_SCORE_COLUMNS: tuple[str, ...] = (
    "timing_label",
    "fallback_used",
    "support_n",
    "is_applicable",
)

JOINT_INPUT_FIELD_DOCS: dict[str, str] = {
    "machine": "Machine identifier (CU109, CU119, CU308, or CU412).",
    "cycle_idx": "0-based cycle index preserving 1:1 identity with raw telemetry.",
    "start_sec": "Cycle start timestamp in seconds since 2026-11-01T00:00:00 Asia/Singapore.",
    "day": "Integer calendar day offset since 2026-11-01 (day 0 = Nov 1, day 6 = Nov 7).",
    "date": "ISO date string YYYY-MM-DD in plant local timezone.",
    "anchor_valid": "True iff causal 6-bar exhaust drop and pre-exhaust >=8 bar plateau confirmed.",
    "anchor_sec": "Exhaust zero-point t0 in machine seconds (NaN when anchor_valid is False).",
    "p0_restart_flag": "1.0 if gap since previous cycle start > 1800 s, else 0.0.",
    "p0_init_temp_c": "Median temperature in [start_sec - 30, start_sec].",
    "p1_pressurize_dur_s": "Causal P1 pressurization duration t_p1_end - t_cure_on (seconds).",
    "p1_plateau_pressure_bar": "High-pressure P1 steady plateau median pressure (bar).",
    "p2a_temp_dev_med_c": "P2A post-peak cooling temperature residual median (C); confirmed at t_p2a_end_s.",
    "p2b_temp_resid_med_c": "P2B steady temperature residual median (C); confirmed at p2b_confirm_abs_s.",
    "p3a_temp_dev_at_p_c": "P3A ramp-down temperature deviation at matched pressure (C); confirmed at t_p3a_end_s.",
    "p3b_online_slope_c": "Causal online P3B temperature slope (C); confirmed at p3b_online_peak_abs_s.",
    "p3b_hold_pressure_bar": "Causal P3B mid-pressure hold median pressure (bar).",
    "p3b_hold_valve_pct": "Causal P3B mid-pressure hold mean valve opening (%); NaN if P3B valve inactive in fit.",
    "p3b_pre_temp_at_t0_c": "Pre-exhaust reference temperature ref_t0 in [t0-30, t0) fallback [t0-60, t0) (C).",
    "p3b_pre_slope_at_t0_c": "Pre-exhaust temperature change ref_t0 - median(T[t0-120, t0-90)) (C).",
    "p4a_p_pre_bar": "Median pressure in [t0 - 30, t0 - 10) bar.",
    "p4a_tau_stop_s": "First causal unload stop offset in [10, 31] (31 if not triggered by 30 s).",
    "p4a_stop_reason": "Unload stop trigger reason: valve_lift, pressure_rebound, cap_30s, or no_anchor.",
    "temp_rise": "(N, 31) P4A temperature rise T(t0 + tau) - ref_t0 (C).",
    "traj_dev": "(N, 31) Signed trajectory deviation temp_rise - fit_median(tau) (C).",
    "pprog_dev": "(N, 31) Signed pressure-progress temperature deviation temp_rise - mu_phi(phi) (C).",
    "running_max_temp_rise": "(N, 31) Strictly causal cumulative max of temp_rise over 0..tau (C).",
    "running_max_traj_dev": "(N, 31) Strictly causal cumulative max of traj_dev over 0..tau (C).",
    "press_pos_dev_signed": "(N, 31) Signed pressure deviation P(t0 + tau) - fit_median_P(tau) (bar).",
    "press_pos_dev_abs": "(N, 31) Unsigned |P(t0 + tau) - fit_median_P(tau)| (bar).",
    "valve_pprog_dev_signed": "(N, 31) Signed valve deviation V(tau) - mu_V(phi) (%); NaN if P4A valve inactive.",
    "valve_pprog_dev_abs": "(N, 31) Unsigned |V(tau) - mu_V(phi)| (%); NaN if P4A valve inactive.",
    "valve_comp_resid": "(N, 31) Valve-compensated temperature residual (C); NaN if P4A valve inactive.",
    "before_unload_mask": "(N, 31) Causal bool mask: tau < p4a_tau_stop_s.",
    "late_gate_ok_mask": "(N, 31) Causal bool mask permitting late-window scoring in tau 21..30.",
    "pre_temp_rise": "(N, 60) Pre-exhaust P3B prefix T(t0 + off) - ref_t0 for off in -60..-1 (C).",
    "pre_pressure": "(N, 60) Pre-exhaust P3B prefix pressure P(t0 + off) for off in -60..-1 (bar).",
}


@dataclass(frozen=True)
class ChannelAvailability:
    """Fit-fold-only sensor and boundary availability flags for one machine/fold."""

    machine: str
    temp_source_type: str
    valve_source: str
    valve_active_p3b: bool
    valve_active_p4a: bool
    unload_boundary_reliable_in_fit: bool
    fit_unload_detected_rate: float
    p4a_conservative_cap_s: int
    p4a_temp_obs_rate_20: float
    p4a_temp_fresh_rate_20: float
    p4a_temp_obs_rate_30: float
    fit_n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine": self.machine,
            "temp_source_type": self.temp_source_type,
            "valve_source": self.valve_source,
            "valve_active_p3b": bool(self.valve_active_p3b),
            "valve_active_p4a": bool(self.valve_active_p4a),
            "unload_boundary_reliable_in_fit": bool(self.unload_boundary_reliable_in_fit),
            "fit_unload_detected_rate": round(float(self.fit_unload_detected_rate), 6),
            "p4a_conservative_cap_s": int(self.p4a_conservative_cap_s),
            "p4a_temp_obs_rate_20": round(float(self.p4a_temp_obs_rate_20), 6),
            "p4a_temp_fresh_rate_20": round(float(self.p4a_temp_fresh_rate_20), 6),
            "p4a_temp_obs_rate_30": round(float(self.p4a_temp_obs_rate_30), 6),
            "fit_n": int(self.fit_n),
        }


@dataclass(frozen=True)
class FitJointReference:
    """Fit-fold-only normal references extending FitStageReference for Routes B, C, and D."""

    stage_ref: FitStageReference
    p4a_pressure_time_med: np.ndarray  # shape (31,)
    p4a_pressure_time_iqr: np.ndarray  # shape (31,)
    p4a_valve_by_pprog_med: np.ndarray  # shape (n_prog_bins,)
    p4a_valve_by_pprog_iqr: np.ndarray  # shape (n_prog_bins,)
    p3b_hold_pressure_med: float
    p3b_hold_valve_med: float
    channel_availability: ChannelAvailability

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_ref": self.stage_ref.to_dict(),
            "p3b_hold_pressure_med": float(self.p3b_hold_pressure_med)
            if math.isfinite(self.p3b_hold_pressure_med)
            else None,
            "p3b_hold_valve_med": float(self.p3b_hold_valve_med)
            if math.isfinite(self.p3b_hold_valve_med)
            else None,
            "channel_availability": self.channel_availability.to_dict(),
        }


@dataclass
class JointPrefixCurves:
    """Row-aligned causal P4A (0..30 s) and pre-exhaust P3B (-60..-1 s) curve tensors."""

    p4a_offsets_s: np.ndarray  # (31,)
    pre_offsets_s: np.ndarray  # (60,)
    temp_rise: np.ndarray  # (N, 31)
    temp_raw: np.ndarray  # (N, 31)
    traj_dev: np.ndarray  # (N, 31)
    pprog_dev: np.ndarray  # (N, 31)
    running_max_temp_rise: np.ndarray  # (N, 31)
    running_max_traj_dev: np.ndarray  # (N, 31)
    pressure: np.ndarray  # (N, 31)
    pressure_norm: np.ndarray  # (N, 31)
    pressure_progress: np.ndarray  # (N, 31)
    press_pos_dev_signed: np.ndarray  # (N, 31)
    press_pos_dev_abs: np.ndarray  # (N, 31)
    valve: np.ndarray  # (N, 31)
    valve_pprog_dev_signed: np.ndarray  # (N, 31)
    valve_pprog_dev_abs: np.ndarray  # (N, 31)
    valve_comp_resid: np.ndarray  # (N, 31)
    temp_obs_mask: np.ndarray  # (N, 31) bool
    temp_fresh_mask: np.ndarray  # (N, 31) bool
    pressure_obs_mask: np.ndarray  # (N, 31) bool
    pressure_fresh_mask: np.ndarray  # (N, 31) bool
    valve_obs_mask: np.ndarray  # (N, 31) bool
    before_unload_mask: np.ndarray  # (N, 31) bool
    late_gate_ok_mask: np.ndarray  # (N, 31) bool
    decision_change_mask: np.ndarray  # (N, 31) bool
    pre_temp_rise: np.ndarray  # (N, 60)
    pre_temp_raw: np.ndarray  # (N, 60)
    pre_pressure: np.ndarray  # (N, 60)
    pre_pressure_norm: np.ndarray  # (N, 60)
    pre_temp_obs_mask: np.ndarray  # (N, 60) bool
    pre_temp_fresh_mask: np.ndarray  # (N, 60) bool
    pre_pressure_obs_mask: np.ndarray  # (N, 60) bool

    def subset(self, mask_or_idx: np.ndarray) -> JointPrefixCurves:
        """Slice all per-cycle curve tensors consistently using boolean mask or index array."""
        return JointPrefixCurves(
            p4a_offsets_s=self.p4a_offsets_s.copy(),
            pre_offsets_s=self.pre_offsets_s.copy(),
            temp_rise=self.temp_rise[mask_or_idx].copy(),
            temp_raw=self.temp_raw[mask_or_idx].copy(),
            traj_dev=self.traj_dev[mask_or_idx].copy(),
            pprog_dev=self.pprog_dev[mask_or_idx].copy(),
            running_max_temp_rise=self.running_max_temp_rise[mask_or_idx].copy(),
            running_max_traj_dev=self.running_max_traj_dev[mask_or_idx].copy(),
            pressure=self.pressure[mask_or_idx].copy(),
            pressure_norm=self.pressure_norm[mask_or_idx].copy(),
            pressure_progress=self.pressure_progress[mask_or_idx].copy(),
            press_pos_dev_signed=self.press_pos_dev_signed[mask_or_idx].copy(),
            press_pos_dev_abs=self.press_pos_dev_abs[mask_or_idx].copy(),
            valve=self.valve[mask_or_idx].copy(),
            valve_pprog_dev_signed=self.valve_pprog_dev_signed[mask_or_idx].copy(),
            valve_pprog_dev_abs=self.valve_pprog_dev_abs[mask_or_idx].copy(),
            valve_comp_resid=self.valve_comp_resid[mask_or_idx].copy(),
            temp_obs_mask=self.temp_obs_mask[mask_or_idx].copy(),
            temp_fresh_mask=self.temp_fresh_mask[mask_or_idx].copy(),
            pressure_obs_mask=self.pressure_obs_mask[mask_or_idx].copy(),
            pressure_fresh_mask=self.pressure_fresh_mask[mask_or_idx].copy(),
            valve_obs_mask=self.valve_obs_mask[mask_or_idx].copy(),
            before_unload_mask=self.before_unload_mask[mask_or_idx].copy(),
            late_gate_ok_mask=self.late_gate_ok_mask[mask_or_idx].copy(),
            decision_change_mask=self.decision_change_mask[mask_or_idx].copy(),
            pre_temp_rise=self.pre_temp_rise[mask_or_idx].copy(),
            pre_temp_raw=self.pre_temp_raw[mask_or_idx].copy(),
            pre_pressure=self.pre_pressure[mask_or_idx].copy(),
            pre_pressure_norm=self.pre_pressure_norm[mask_or_idx].copy(),
            pre_temp_obs_mask=self.pre_temp_obs_mask[mask_or_idx].copy(),
            pre_temp_fresh_mask=self.pre_temp_fresh_mask[mask_or_idx].copy(),
            pre_pressure_obs_mask=self.pre_pressure_obs_mask[mask_or_idx].copy(),
        )

    def truncate_p4a(self, max_tau: int) -> JointPrefixCurves:
        """Return a copy where all P4A observations strictly after max_tau are masked out."""
        k = int(max_tau)
        if k < 0:
            raise ValueError(f"max_tau must be >= 0, got {k}")
        copy = self.subset(np.arange(self.temp_rise.shape[0], dtype=np.int64))
        if k + 1 < copy.temp_rise.shape[1]:
            sl = slice(k + 1, None)
            for arr in (
                copy.temp_rise,
                copy.temp_raw,
                copy.traj_dev,
                copy.pprog_dev,
                copy.running_max_temp_rise,
                copy.running_max_traj_dev,
                copy.pressure,
                copy.pressure_norm,
                copy.pressure_progress,
                copy.press_pos_dev_signed,
                copy.press_pos_dev_abs,
                copy.valve,
                copy.valve_pprog_dev_signed,
                copy.valve_pprog_dev_abs,
                copy.valve_comp_resid,
            ):
                arr[:, sl] = np.nan
            for marr in (
                copy.temp_obs_mask,
                copy.temp_fresh_mask,
                copy.pressure_obs_mask,
                copy.pressure_fresh_mask,
                copy.valve_obs_mask,
                copy.before_unload_mask,
                copy.late_gate_ok_mask,
                copy.decision_change_mask,
            ):
                marr[:, sl] = False
        return copy


@dataclass
class JointInputBundle:
    """Label-free causal input bundle passed into Route A/B/C/D fit() and score()."""

    machine: str
    split_role: str
    fold_id: int
    cycles: pd.DataFrame
    curves: JointPrefixCurves
    fit_ref: FitJointReference
    rel_t0_cutoff: int | None = None

    def __post_init__(self) -> None:
        forbidden = FORBIDDEN_INPUT_LABEL_COLS.intersection(self.cycles.columns)
        if forbidden:
            raise ValueError(
                f"JointInputBundle must not contain label columns: {sorted(forbidden)}"
            )
        n_rows = len(self.cycles)
        if self.curves.temp_rise.shape[0] != n_rows:
            raise ValueError(
                f"Curve row count {self.curves.temp_rise.shape[0]} != cycles count {n_rows}"
            )

    @property
    def channel_availability(self) -> ChannelAvailability:
        return self.fit_ref.channel_availability

    @property
    def n_cycles(self) -> int:
        return len(self.cycles)

    def subset(
        self,
        mask_or_idx: np.ndarray,
        *,
        split_role: str | None = None,
        fold_id: int | None = None,
    ) -> JointInputBundle:
        """Create a row-aligned subset bundle preserving 0-based contiguous row indices."""
        arr = np.asarray(mask_or_idx)
        if arr.dtype == bool:
            pos = np.flatnonzero(arr)
        else:
            pos = arr.astype(np.int64)
        sub_df = self.cycles.iloc[pos].reset_index(drop=True)
        sub_curves = self.curves.subset(pos)
        return JointInputBundle(
            machine=self.machine,
            split_role=self.split_role if split_role is None else split_role,
            fold_id=self.fold_id if fold_id is None else int(fold_id),
            cycles=sub_df,
            curves=sub_curves,
            fit_ref=self.fit_ref,
            rel_t0_cutoff=self.rel_t0_cutoff,
        )

    def truncate_p4a(self, max_tau: int) -> JointInputBundle:
        """Return a causally truncated copy of the bundle at P4A offset max_tau."""
        k = int(max_tau)
        sub_curves = self.curves.truncate_p4a(k)
        df = self.cycles.copy()
        if k < 10 and "p4a_r10_max_c" in df.columns:
            df["p4a_r10_max_c"] = _row_finite_max(sub_curves.temp_rise[:, : min(11, k + 1)])
        if k < 20 and "p4a_r20_max_c" in df.columns:
            df["p4a_r20_max_c"] = _row_finite_max(sub_curves.temp_rise[:, : min(21, k + 1)])
        if k < 30 and "p4a_r30_max_c" in df.columns:
            df["p4a_r30_max_c"] = _row_finite_max(sub_curves.temp_rise[:, : k + 1])
        return JointInputBundle(
            machine=self.machine,
            split_role=self.split_role,
            fold_id=self.fold_id,
            cycles=df,
            curves=sub_curves,
            fit_ref=self.fit_ref,
            rel_t0_cutoff=k,
        )


@dataclass(frozen=True)
class RouteConfigSpec:
    """Declarative specification for one pre-registered candidate configuration."""

    route: str
    config_id: str
    input_group: str
    is_default_start: bool
    complexity_dim: int
    requires_valve_p4a: bool = False
    requires_valve_p3b: bool = False
    uses_early_branch: bool = False
    uses_late_branch: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "config_id": self.config_id,
            "input_group": self.input_group,
            "is_default_start": bool(self.is_default_start),
            "complexity_dim": int(self.complexity_dim),
            "requires_valve_p4a": bool(self.requires_valve_p4a),
            "requires_valve_p3b": bool(self.requires_valve_p3b),
            "uses_early_branch": bool(self.uses_early_branch),
            "uses_late_branch": bool(self.uses_late_branch),
            "params": dict(self.params),
            "description": self.description,
        }


@dataclass
class RouteFitResult:
    """Fitted state and applicability/audit metadata returned by JointRouteModel.fit()."""

    route: str
    config: RouteConfigSpec
    applicable: bool
    status: str  # "ok", "not_applicable", "fit_failed", "degenerate"
    reason: str
    state: Any = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class JointRouteModel(Protocol):
    """Unified protocol implemented by Route A, B (MD), C (GMM/GMR), and D (FPCA)."""

    route: str

    def list_configs(self) -> list[RouteConfigSpec]:
        """Return pre-registered candidate configs (<= 12 for Routes B/C/D)."""
        ...

    def fit(
        self,
        train_bundle: JointInputBundle,
        config: RouteConfigSpec,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit strictly on fit-fold normal cycles (label-free train_bundle)."""
        ...

    def score(
        self,
        eval_bundle: JointInputBundle,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Return per-timestamp raw scores with columns PER_TIME_SCORE_COLUMNS."""
        ...


@dataclass
class MinimalJointFixture:
    """Data-free synthetic fixture for independent testing of Routes A, B, C, and D."""

    machine: str
    cfg: dict[str, Any]
    telemetry: MachineTelemetry
    fit_ref: FitJointReference
    full_bundle: JointInputBundle
    fit_bundle: JointInputBundle
    cal_bundle: JointInputBundle
    eval_bundle: JointInputBundle
    y_full: np.ndarray
    y_eval: np.ndarray
    fit_mask: np.ndarray
    cal_mask: np.ndarray
    eval_mask: np.ndarray
    event_ids_full: np.ndarray
    is_first_tire_full: np.ndarray
    pos_seq_full: np.ndarray
    cluster_event_id: int


def load_joint_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration for Phase 4 joint selection."""
    return load_stage_config(path)


def _row_finite_max(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or mat.shape[1] == 0:
        return out
    any_fin = np.any(np.isfinite(mat), axis=1)
    if np.any(any_fin):
        out[any_fin] = np.nanmax(mat[any_fin], axis=1)
    return out


def _causal_running_max(mat: np.ndarray) -> np.ndarray:
    """Compute strictly causal running maximum across columns, preserving leading NaNs."""
    out = np.full(mat.shape, np.nan, dtype=np.float64)
    if mat.size == 0:
        return out
    cur = np.full(mat.shape[0], -np.inf, dtype=np.float64)
    seen = np.zeros(mat.shape[0], dtype=bool)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        fin = np.isfinite(col)
        seen |= fin
        cur = np.where(fin & (col > cur), col, cur)
        out[seen, j] = cur[seen]
    return out


def _col_median_and_iqr(
    rows: list[np.ndarray],
    length: int,
    min_count: int,
    fallback_med: float,
    iqr_floor: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return (
            np.full(length, fallback_med, dtype=np.float64),
            np.full(length, iqr_floor, dtype=np.float64),
        )
    mat = np.vstack(rows)
    med = np.full(length, np.nan, dtype=np.float64)
    iqr = np.full(length, np.nan, dtype=np.float64)
    eff_min = min(min_count, max(1, len(rows) // 4))
    for j in range(length):
        fin = mat[:, j]
        fin = fin[np.isfinite(fin)]
        if fin.size >= eff_min:
            med[j] = float(np.median(fin))
            q_spread = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25)) if fin.size >= 4 else iqr_floor
            iqr[j] = max(q_spread, iqr_floor)

    for arr, fb in ((med, fallback_med), (iqr, iqr_floor)):
        valid_ix = np.flatnonzero(np.isfinite(arr))
        if valid_ix.size == 0:
            arr[:] = fb
        elif valid_ix.size < length:
            grid = np.arange(length, dtype=np.float64)
            arr[:] = np.interp(grid, valid_ix.astype(np.float64), arr[valid_ix])
    return med, iqr


def fit_joint_reference(
    telemetry: MachineTelemetry,
    fit_mask: np.ndarray,
    cfg: Mapping[str, Any],
) -> FitJointReference:
    """Fit all Phase 4 normal references and channel availability strictly on fit_mask."""
    stage_ref = fit_stage_reference(telemetry, fit_mask, cfg)
    fit_indices = np.flatnonzero(fit_mask)
    scfg = cfg["stages"]
    tcfg = cfg["timing"]
    max_tau = int(tcfg["p4a_max_tau_s"])
    n_prog_bins = int(scfg["p4a_pprog_bins"])
    min_bin = int(scfg["p4a_min_bin_samples"])
    require_pre510 = telemetry.machine in ("CU109", "CU119")
    reliable_min_rate = float(scfg.get("unload_reliable_min_fit_rate", 0.25))

    p_rows: list[np.ndarray] = []
    valve_phi_list: list[np.ndarray] = []
    valve_val_list: list[np.ndarray] = []
    valid_anchor_n = 0
    unload_detected_n = 0
    obs20_n = 0
    fresh20_n = 0
    obs30_n = 0

    for i in fit_indices:
        s = int(telemetry.starts[i])
        s_next = int(telemetry.starts[i + 1]) if i + 1 < len(telemetry.starts) else None
        valid_anchor, mark, p_pre_med, _ = _detect_causal_exhaust_anchor(
            telemetry.pressure,
            s,
            s_next,
            len(telemetry.pressure) - 1,
            cfg,
            require_pre510=require_pre510,
            check_tail_margin=True,
        )
        if not valid_anchor or mark is None:
            continue
        valid_anchor_n += 1
        p_seq = _safe_slice(telemetry.pressure, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
        t_seq = _safe_slice(telemetry.temp, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
        f_seq = _safe_slice_bool(telemetry.temp_is_fresh, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
        v_seq = (
            _safe_slice(telemetry.valve, mark, mark + max_tau + 1, len(telemetry.pressure) - 1)
            if telemetry.valve is not None
            else None
        )
        p_rows.append(p_seq)

        if np.any(np.isfinite(t_seq[:21])):
            obs20_n += 1
        if np.any(f_seq[:21] & np.isfinite(t_seq[:21])):
            fresh20_n += 1
        if np.any(np.isfinite(t_seq)):
            obs30_n += 1

        _, stop_reason, _ = _detect_causal_b_p4b_stop(
            p_seq,
            v_seq,
            p_pre_med,
            stage_ref.valve_active_p4a,
            cfg,
        )
        if stop_reason != "cap_30s":
            unload_detected_n += 1

        if stage_ref.valve_active_p4a and v_seq is not None and math.isfinite(p_pre_med) and p_pre_med > 1.0:
            phi = np.clip((p_pre_med - p_seq) / p_pre_med, 0.0, 1.0)
            ok = np.isfinite(phi) & np.isfinite(v_seq)
            if np.any(ok):
                valve_phi_list.append(phi[ok])
                valve_val_list.append(v_seq[ok])

    p4a_p_med, p4a_p_iqr = _col_median_and_iqr(
        p_rows,
        max_tau + 1,
        min_count=min_bin,
        fallback_med=float("nan"),
        iqr_floor=0.1,
    )

    valve_pprog_med = np.full(n_prog_bins, np.nan, dtype=np.float64)
    valve_pprog_iqr = np.full(n_prog_bins, np.nan, dtype=np.float64)
    if stage_ref.valve_active_p4a and valve_phi_list:
        all_phi = np.concatenate(valve_phi_list)
        all_v = np.concatenate(valve_val_list)
        b_ix = np.clip(np.digitize(all_phi, stage_ref.p4a_pprog_edges) - 1, 0, n_prog_bins - 1)
        eff_min = min(min_bin, max(3, len(all_v) // 50))
        for b in range(n_prog_bins):
            vals = all_v[b_ix == b]
            if vals.size >= eff_min:
                valve_pprog_med[b] = float(np.median(vals))
                spread = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)) if vals.size >= 4 else 0.5
                valve_pprog_iqr[b] = max(spread, 0.5)
        for arr, fb in ((valve_pprog_med, 0.0), (valve_pprog_iqr, 0.5)):
            ok_b = np.flatnonzero(np.isfinite(arr))
            if ok_b.size == 0:
                arr[:] = fb
            elif ok_b.size < n_prog_bins:
                arr[:] = np.interp(
                    np.arange(n_prog_bins, dtype=np.float64),
                    ok_b.astype(np.float64),
                    arr[ok_b],
                )

    unload_rate = float(unload_detected_n / valid_anchor_n) if valid_anchor_n > 0 else 0.0
    unload_reliable = bool(valid_anchor_n >= 10 and unload_rate >= reliable_min_rate)
    denom_all = max(1, int(fit_indices.size))
    availability = ChannelAvailability(
        machine=telemetry.machine,
        temp_source_type=telemetry.temp_source_type,
        valve_source=telemetry.valve_source,
        valve_active_p3b=bool(stage_ref.valve_active_p3b),
        valve_active_p4a=bool(stage_ref.valve_active_p4a),
        unload_boundary_reliable_in_fit=unload_reliable,
        fit_unload_detected_rate=unload_rate,
        p4a_conservative_cap_s=int(stage_ref.p4a_conservative_cap_s),
        p4a_temp_obs_rate_20=float(obs20_n / denom_all),
        p4a_temp_fresh_rate_20=float(fresh20_n / denom_all),
        p4a_temp_obs_rate_30=float(obs30_n / denom_all),
        fit_n=int(fit_indices.size),
    )

    return FitJointReference(
        stage_ref=stage_ref,
        p4a_pressure_time_med=p4a_p_med,
        p4a_pressure_time_iqr=p4a_p_iqr,
        p4a_valve_by_pprog_med=valve_pprog_med,
        p4a_valve_by_pprog_iqr=valve_pprog_iqr,
        p3b_hold_pressure_med=float(stage_ref.p3b_pressure_med),
        p3b_hold_valve_med=float(stage_ref.p3b_valve_med) if stage_ref.valve_active_p3b else float("nan"),
        channel_availability=availability,
    )


def extract_joint_bundle(
    telemetry: MachineTelemetry,
    fit_ref: FitJointReference,
    cfg: Mapping[str, Any],
    *,
    cycle_mask: np.ndarray | None = None,
    split_role: str = "full",
    fold_id: int = 0,
    rel_t0_cutoff: int | None = None,
) -> JointInputBundle:
    """Extract label-free causal cycle features and prefix curves for Routes A, B, C, and D.

    When ``rel_t0_cutoff`` is provided (non-negative int), raw telemetry strictly after
    ``anchor_sec + rel_t0_cutoff`` is inaccessible during extraction for each anchored cycle,
    providing end-to-end prefix-invariance verification.
    """
    tcfg = cfg["timing"]
    scfg = cfg["stages"]
    max_tau = int(tcfg["p4a_max_tau_s"])
    pre_win = int(tcfg.get("pre_p3b_window_s", 60))
    hold_w = int(scfg["p3b_hold_window_s"])
    eps = float(scfg["value_change_eps"])
    require_pre510 = telemetry.machine in ("CU109", "CU119")

    n_total = len(telemetry.starts)
    if cycle_mask is None:
        sel_indices = np.arange(n_total, dtype=np.int64)
    else:
        arr = np.asarray(cycle_mask)
        sel_indices = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)
    n = int(sel_indices.size)

    p_is_fresh = _detect_value_change_fresh(telemetry.pressure, eps)
    stage_ref = fit_ref.stage_ref
    avail = fit_ref.channel_availability

    rows: list[dict[str, Any]] = []
    width = max_tau + 1
    temp_rise = np.full((n, width), np.nan, dtype=np.float64)
    temp_raw = np.full((n, width), np.nan, dtype=np.float64)
    traj_dev = np.full((n, width), np.nan, dtype=np.float64)
    pprog_dev = np.full((n, width), np.nan, dtype=np.float64)
    pressure = np.full((n, width), np.nan, dtype=np.float64)
    pressure_norm = np.full((n, width), np.nan, dtype=np.float64)
    pressure_progress = np.full((n, width), np.nan, dtype=np.float64)
    press_pos_dev_signed = np.full((n, width), np.nan, dtype=np.float64)
    press_pos_dev_abs = np.full((n, width), np.nan, dtype=np.float64)
    valve = np.full((n, width), np.nan, dtype=np.float64)
    valve_pprog_dev_signed = np.full((n, width), np.nan, dtype=np.float64)
    valve_pprog_dev_abs = np.full((n, width), np.nan, dtype=np.float64)
    valve_comp_resid = np.full((n, width), np.nan, dtype=np.float64)

    temp_obs_mask = np.zeros((n, width), dtype=bool)
    temp_fresh_mask = np.zeros((n, width), dtype=bool)
    pressure_obs_mask = np.zeros((n, width), dtype=bool)
    pressure_fresh_mask = np.zeros((n, width), dtype=bool)
    valve_obs_mask = np.zeros((n, width), dtype=bool)
    before_unload_mask = np.zeros((n, width), dtype=bool)
    late_gate_ok_mask = np.zeros((n, width), dtype=bool)
    decision_change_mask = np.zeros((n, width), dtype=bool)

    pre_temp_rise = np.full((n, pre_win), np.nan, dtype=np.float64)
    pre_temp_raw = np.full((n, pre_win), np.nan, dtype=np.float64)
    pre_pressure = np.full((n, pre_win), np.nan, dtype=np.float64)
    pre_pressure_norm = np.full((n, pre_win), np.nan, dtype=np.float64)
    pre_temp_obs_mask = np.zeros((n, pre_win), dtype=bool)
    pre_temp_fresh_mask = np.zeros((n, pre_win), dtype=bool)
    pre_pressure_obs_mask = np.zeros((n, pre_win), dtype=bool)

    taus = np.arange(width, dtype=np.int64)
    cap_s = int(avail.p4a_conservative_cap_s)
    unload_rel = bool(avail.unload_boundary_reliable_in_fit)

    for out_i, orig_i in enumerate(sel_indices):
        idx = int(orig_i)
        s = int(telemetry.starts[idx])
        s_next = int(telemetry.starts[idx + 1]) if idx + 1 < n_total else None

        t_cut: int | None = None
        if rel_t0_cutoff is not None:
            if int(rel_t0_cutoff) < 0:
                raise ValueError(f"rel_t0_cutoff must be >= 0, got {rel_t0_cutoff}")
            ok_a, mk_a, _, _ = _detect_causal_exhaust_anchor(
                telemetry.pressure,
                s,
                s_next,
                len(telemetry.pressure) - 1,
                cfg,
                require_pre510=require_pre510,
                check_tail_margin=False,
            )
            if ok_a and mk_a is not None:
                t_cut = int(mk_a) + int(rel_t0_cutoff)

        rec, tr = extract_cycle_causal_features(telemetry, idx, stage_ref, cfg, t_cutoff=t_cut)
        # Strip label immediately so JointInputBundle never carries labels.
        rec.pop("y", None)

        hard_end = len(telemetry.pressure) - 1 if t_cut is None else min(len(telemetry.pressure) - 1, t_cut)
        cycle_end = hard_end if s_next is None else min(hard_end, s_next - 1)
        st = _detect_causal_p1_and_pre_stages(telemetry.pressure, s, cycle_end, stage_ref.p_high_ref, cfg)
        rec["t_p1_end_s"] = float(st["t_p1_end"]) if st["t_p1_end"] is not None else float("nan")
        rec["t_p3a_start_s"] = float(st["t_p3a_start"]) if st["t_p3a_start"] is not None else float("nan")
        rec["t_p3a_end_s"] = float(st["t_p3a_end"]) if st["t_p3a_end"] is not None else float("nan")
        rec["t_p3b_start_s"] = float(st["t_p3b_start"]) if st.get("t_p3b_start") is not None else float("nan")

        p3b_e = st.get("t_p3b_end")
        p3b_s = st.get("t_p3b_start")
        p3b_hold_p = float("nan")
        p3b_hold_v = float("nan")
        p3b_online_t = float("nan")
        if p3b_s is not None and p3b_e is not None and p3b_e >= p3b_s:
            p3b_hold_p = _finite_median(_safe_slice(telemetry.pressure, int(p3b_e) - hold_w, int(p3b_e) + 1, cycle_end))
            p3b_online_t = _finite_median(_safe_slice(telemetry.temp, int(p3b_e) - 30, int(p3b_e) + 1, cycle_end))
            if stage_ref.valve_active_p3b and telemetry.valve is not None:
                p3b_hold_v = _finite_mean(_safe_slice(telemetry.valve, int(p3b_e) - hold_w, int(p3b_e) + 1, cycle_end))
        rec["p3b_hold_pressure_bar"] = p3b_hold_p
        rec["p3b_hold_valve_pct"] = p3b_hold_v
        rec["p3b_online_temp_level_c"] = p3b_online_t

        rows.append(rec)

        temp_rise[out_i, :] = tr["temp_rise"]
        traj_dev[out_i, :] = tr["traj_dev"]
        pprog_dev[out_i, :] = tr["pprog_dev"]
        pressure[out_i, :] = tr["pressure"]
        valve[out_i, :] = tr["valve"]
        valve_comp_resid[out_i, :] = tr["valve_comp"]

        if bool(rec["anchor_valid"]) and math.isfinite(float(rec["anchor_sec"])):
            mark = int(rec["anchor_sec"])
            p_pre = float(rec["p4a_p_pre_bar"])
            ref_t = float(rec["p3b_pre_temp_at_t0_c"])
            tau_stop = int(rec["p4a_tau_stop_s"]) if math.isfinite(float(rec["p4a_tau_stop_s"])) else width

            t_raw_seq = _safe_slice(telemetry.temp, mark, mark + width, hard_end)
            tf_seq = _safe_slice_bool(telemetry.temp_is_fresh, mark, mark + width, hard_end)
            pf_seq = _safe_slice_bool(p_is_fresh, mark, mark + width, hard_end)

            temp_raw[out_i, :] = t_raw_seq
            temp_obs_mask[out_i, :] = np.isfinite(temp_rise[out_i, :])
            temp_fresh_mask[out_i, :] = tf_seq & np.isfinite(temp_rise[out_i, :])
            pressure_obs_mask[out_i, :] = np.isfinite(pressure[out_i, :])
            pressure_fresh_mask[out_i, :] = pf_seq & np.isfinite(pressure[out_i, :])
            valve_obs_mask[out_i, :] = np.isfinite(valve[out_i, :])

            p_dev = pressure[out_i, :] - fit_ref.p4a_pressure_time_med
            press_pos_dev_signed[out_i, :] = p_dev
            press_pos_dev_abs[out_i, :] = np.abs(p_dev)

            if math.isfinite(p_pre) and p_pre > 1.0:
                pressure_norm[out_i, :] = pressure[out_i, :] / p_pre
                phi = np.clip((p_pre - pressure[out_i, :]) / p_pre, 0.0, 1.0)
                pressure_progress[out_i, :] = phi
                if stage_ref.valve_active_p4a:
                    mu_v = _lookup_bin_curve(phi, stage_ref.p4a_pprog_edges, fit_ref.p4a_valve_by_pprog_med)
                    v_dev = valve[out_i, :] - mu_v
                    valve_pprog_dev_signed[out_i, :] = v_dev
                    valve_pprog_dev_abs[out_i, :] = np.abs(v_dev)

            valid_upto = (mark + taus) <= hard_end
            before_unload = valid_upto & (taus < tau_stop)
            before_unload_mask[out_i, :] = before_unload
            late_gate_ok_mask[out_i, :] = (
                (taus >= 21) & before_unload & (unload_rel | (taus < cap_s))
            )
            dc = temp_fresh_mask[out_i, :] | pressure_fresh_mask[out_i, :]
            if valid_upto[0] and (temp_obs_mask[out_i, 0] or pressure_obs_mask[out_i, 0]):
                dc[0] = True
            decision_change_mask[out_i, :] = dc

            # Pre-exhaust P3B prefix [-pre_win, 0) strictly <= hard_end.
            pre_t = _safe_slice(telemetry.temp, mark - pre_win, mark, hard_end)
            pre_tf = _safe_slice_bool(telemetry.temp_is_fresh, mark - pre_win, mark, hard_end)
            pre_p = _safe_slice(telemetry.pressure, mark - pre_win, mark, hard_end)
            pre_temp_raw[out_i, :] = pre_t
            if math.isfinite(ref_t):
                pre_temp_rise[out_i, :] = pre_t - ref_t
            pre_pressure[out_i, :] = pre_p
            if math.isfinite(p_pre) and p_pre > 1.0:
                pre_pressure_norm[out_i, :] = pre_p / p_pre
            pre_temp_obs_mask[out_i, :] = np.isfinite(pre_temp_rise[out_i, :])
            pre_temp_fresh_mask[out_i, :] = pre_tf & np.isfinite(pre_temp_rise[out_i, :])
            pre_pressure_obs_mask[out_i, :] = np.isfinite(pre_p)

    running_max_temp_rise = _causal_running_max(temp_rise)
    running_max_traj_dev = _causal_running_max(traj_dev)

    curves = JointPrefixCurves(
        p4a_offsets_s=taus.copy(),
        pre_offsets_s=np.arange(-pre_win, 0, dtype=np.int64),
        temp_rise=temp_rise,
        temp_raw=temp_raw,
        traj_dev=traj_dev,
        pprog_dev=pprog_dev,
        running_max_temp_rise=running_max_temp_rise,
        running_max_traj_dev=running_max_traj_dev,
        pressure=pressure,
        pressure_norm=pressure_norm,
        pressure_progress=pressure_progress,
        press_pos_dev_signed=press_pos_dev_signed,
        press_pos_dev_abs=press_pos_dev_abs,
        valve=valve,
        valve_pprog_dev_signed=valve_pprog_dev_signed,
        valve_pprog_dev_abs=valve_pprog_dev_abs,
        valve_comp_resid=valve_comp_resid,
        temp_obs_mask=temp_obs_mask,
        temp_fresh_mask=temp_fresh_mask,
        pressure_obs_mask=pressure_obs_mask,
        pressure_fresh_mask=pressure_fresh_mask,
        valve_obs_mask=valve_obs_mask,
        before_unload_mask=before_unload_mask,
        late_gate_ok_mask=late_gate_ok_mask,
        decision_change_mask=decision_change_mask,
        pre_temp_rise=pre_temp_rise,
        pre_temp_raw=pre_temp_raw,
        pre_pressure=pre_pressure,
        pre_pressure_norm=pre_pressure_norm,
        pre_temp_obs_mask=pre_temp_obs_mask,
        pre_temp_fresh_mask=pre_temp_fresh_mask,
        pre_pressure_obs_mask=pre_pressure_obs_mask,
    )

    frame = pd.DataFrame(rows)
    return JointInputBundle(
        machine=telemetry.machine,
        split_role=split_role,
        fold_id=int(fold_id),
        cycles=frame,
        curves=curves,
        fit_ref=fit_ref,
        rel_t0_cutoff=rel_t0_cutoff,
    )


def build_per_time_score_frame(
    bundle: JointInputBundle,
    config_id: str,
    branch: str,
    score_matrix: np.ndarray,
    scorable_mask: np.ndarray,
    *,
    offsets_s: np.ndarray | None = None,
    unscorable_reasons: Sequence[str] | str = "missing_branch_input",
    timing_label: str = "causal_online_p4a",
    fallback_used: np.ndarray | bool = False,
    support_n: np.ndarray | float = float("nan"),
    is_applicable: bool = True,
) -> pd.DataFrame:
    """Convert an (N, T) P4A score matrix into the canonical PER_TIME_SCORE_COLUMNS frame.

    Emits one row per scorable (cycle, tau) cell, plus one explicit unscorable row for any
    cycle that has zero scorable cells in this branch so cycle identity is never dropped.
    """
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
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    anchor_valid = bundle.cycles["anchor_valid"].to_numpy(dtype=bool)
    anchor_reasons = bundle.cycles["anchor_reason"].fillna("").astype(str).to_numpy(dtype=object)

    eff_scorable = np.asarray(scorable_mask, dtype=bool) & np.isfinite(score_matrix) & anchor_valid[:, None]
    eff_scorable &= np.isfinite(anchors)[:, None]

    row_ix, col_ix = np.nonzero(eff_scorable)
    n_ok = int(row_ix.size)

    # Identify cycles with zero scorable timestamps so every cycle has >= 1 explicit row.
    has_any = np.any(eff_scorable, axis=1)
    unsc_ix = np.flatnonzero(~has_any)
    n_unsc = int(unsc_ix.size)

    total = n_ok + n_unsc
    out_cycle = np.empty(total, dtype=np.int64)
    out_rel = np.empty(total, dtype=np.float64)
    out_abs = np.empty(total, dtype=np.float64)
    out_raw = np.empty(total, dtype=np.float64)
    out_sc = np.empty(total, dtype=bool)
    out_reason = np.empty(total, dtype=object)
    out_fb = np.empty(total, dtype=bool)
    out_sup = np.empty(total, dtype=np.float64)

    if n_ok > 0:
        out_cycle[:n_ok] = cycle_ids[row_ix]
        out_rel[:n_ok] = offs[col_ix]
        out_abs[:n_ok] = anchors[row_ix] + offs[col_ix]
        out_raw[:n_ok] = score_matrix[row_ix, col_ix]
        out_sc[:n_ok] = True
        out_reason[:n_ok] = ""
        if isinstance(fallback_used, np.ndarray):
            out_fb[:n_ok] = (
                fallback_used[row_ix, col_ix]
                if fallback_used.ndim == 2
                else fallback_used[row_ix]
            )
        else:
            out_fb[:n_ok] = bool(fallback_used)
        if isinstance(support_n, np.ndarray):
            out_sup[:n_ok] = support_n[row_ix, col_ix] if support_n.ndim == 2 else support_n[row_ix]
        else:
            out_sup[:n_ok] = float(support_n)

    if n_unsc > 0:
        out_cycle[n_ok:] = cycle_ids[unsc_ix]
        out_rel[n_ok:] = np.nan
        out_abs[n_ok:] = np.where(np.isfinite(anchors[unsc_ix]), anchors[unsc_ix], starts[unsc_ix])
        out_raw[n_ok:] = np.nan
        out_sc[n_ok:] = False
        out_fb[n_ok:] = False
        out_sup[n_ok:] = np.nan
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

    return pd.DataFrame(
        {
            "machine": np.full(total, bundle.machine, dtype=object),
            "cycle_idx": out_cycle,
            "config_id": np.full(total, str(config_id), dtype=object),
            "branch": np.full(total, str(branch), dtype=object),
            "rel_t0_s": out_rel,
            "abs_time_s": out_abs,
            "raw_score": out_raw,
            "scorable": out_sc,
            "reason": out_reason,
            "timing_label": np.full(total, str(timing_label), dtype=object),
            "fallback_used": out_fb,
            "support_n": out_sup,
            "is_applicable": np.full(total, bool(is_applicable), dtype=bool),
        }
    )


def build_cycle_point_score_frame(
    bundle: JointInputBundle,
    config_id: str,
    branch: str,
    raw_scores: np.ndarray,
    abs_times_s: np.ndarray,
    *,
    unscorable_reasons: Sequence[str] | str = "missing_stage_feature",
    timing_label: str = "causal_online_pre_t0",
    fallback_used: np.ndarray | bool = False,
    support_n: np.ndarray | float = float("nan"),
    is_applicable: bool = True,
) -> pd.DataFrame:
    """Build canonical PER_TIME_SCORE_COLUMNS frame for a single-checkpoint branch (e.g. P2/P3)."""
    n = bundle.n_cycles
    scores = np.asarray(raw_scores, dtype=np.float64)
    abs_t = np.asarray(abs_times_s, dtype=np.float64)
    if scores.shape != (n,) or abs_t.shape != (n,):
        raise ValueError(f"Expected 1D arrays of length {n}, got {scores.shape} and {abs_t.shape}")

    anchors = bundle.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
    scorable = np.isfinite(scores) & np.isfinite(abs_t)
    clean_scores = np.where(scorable, scores, np.nan)
    clean_abs = np.where(np.isfinite(abs_t), abs_t, starts)
    rel_t0 = np.where(scorable & np.isfinite(anchors), clean_abs - anchors, np.nan)

    if isinstance(unscorable_reasons, str):
        default_r = unscorable_reasons or "missing_stage_feature"
        reasons = np.where(scorable, "", default_r)
    else:
        reasons = np.array(
            ["" if scorable[i] else (str(unscorable_reasons[i]) or "missing_stage_feature") for i in range(n)],
            dtype=object,
        )

    fb_arr = (
        np.asarray(fallback_used, dtype=bool)
        if isinstance(fallback_used, np.ndarray)
        else np.full(n, bool(fallback_used), dtype=bool)
    )
    sup_arr = (
        np.asarray(support_n, dtype=np.float64)
        if isinstance(support_n, np.ndarray)
        else np.full(n, float(support_n), dtype=np.float64)
    )

    return pd.DataFrame(
        {
            "machine": np.full(n, bundle.machine, dtype=object),
            "cycle_idx": bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": np.full(n, str(config_id), dtype=object),
            "branch": np.full(n, str(branch), dtype=object),
            "rel_t0_s": rel_t0,
            "abs_time_s": clean_abs,
            "raw_score": clean_scores,
            "scorable": scorable,
            "reason": reasons,
            "timing_label": np.full(n, str(timing_label), dtype=object),
            "fallback_used": fb_arr,
            "support_n": sup_arr,
            "is_applicable": np.full(n, bool(is_applicable), dtype=bool),
        }
    )


def build_not_applicable_score_frame(
    bundle: JointInputBundle,
    config: RouteConfigSpec,
    reason: str,
    *,
    branch: str = "not_applicable",
) -> pd.DataFrame:
    """Return an explicit unscorable frame when a route config is not applicable on this fold."""
    n = bundle.n_cycles
    starts = bundle.cycles["start_sec"].to_numpy(dtype=np.float64)
    clean_reason = str(reason).strip() or "not_applicable"
    return pd.DataFrame(
        {
            "machine": np.full(n, bundle.machine, dtype=object),
            "cycle_idx": bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64),
            "config_id": np.full(n, config.config_id, dtype=object),
            "branch": np.full(n, branch, dtype=object),
            "rel_t0_s": np.full(n, np.nan, dtype=np.float64),
            "abs_time_s": starts,
            "raw_score": np.full(n, np.nan, dtype=np.float64),
            "scorable": np.zeros(n, dtype=bool),
            "reason": np.full(n, clean_reason, dtype=object),
            "timing_label": np.full(n, "not_applicable", dtype=object),
            "fallback_used": np.zeros(n, dtype=bool),
            "support_n": np.full(n, np.nan, dtype=np.float64),
            "is_applicable": np.zeros(n, dtype=bool),
        }
    )


def validate_per_time_scores(
    scores_df: pd.DataFrame,
    bundle: JointInputBundle,
    config: RouteConfigSpec,
    *,
    require_all_cycles: bool = True,
) -> None:
    """Strictly validate per-timestamp score DataFrame returned by any JointRouteModel."""
    missing = [c for c in PER_TIME_SCORE_COLUMNS if c not in scores_df.columns]
    if missing:
        raise ValueError(f"Missing required per-time score columns: {missing}")

    if scores_df.empty:
        if bundle.n_cycles > 0 and require_all_cycles:
            raise ValueError("Empty score frame for non-empty JointInputBundle")
        return

    bad_mc = set(scores_df["machine"].astype(str).unique()) - {bundle.machine}
    if bad_mc:
        raise ValueError(f"Unexpected machine values in score frame: {sorted(bad_mc)}")

    bad_cfg = set(scores_df["config_id"].astype(str).unique()) - {config.config_id}
    if bad_cfg:
        raise ValueError(f"Unexpected config_id values in score frame: {sorted(bad_cfg)}")

    expected_cycles = set(bundle.cycles["cycle_idx"].to_numpy(dtype=np.int64).tolist())
    got_cycles = set(scores_df["cycle_idx"].to_numpy(dtype=np.int64).tolist())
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
    abs_t = scores_df["abs_time_s"].to_numpy(dtype=np.float64)
    reasons = scores_df["reason"].fillna("").astype(str).to_numpy(dtype=object)

    if np.any(sc & (~np.isfinite(raw))):
        raise ValueError("Rows with scorable=True must have finite raw_score")
    if np.any(sc & (~np.isfinite(abs_t))):
        raise ValueError("Rows with scorable=True must have finite abs_time_s")
    if np.any((~sc) & np.isfinite(raw)):
        raise ValueError("Rows with scorable=False must have NaN raw_score (never 0.0)")
    if np.any((~sc) & (reasons == "")):
        raise ValueError("Rows with scorable=False must provide a non-empty reason string")


def _default_fixture_config() -> dict[str, Any]:
    """Build a self-contained in-memory config matching configs/joint_core.yaml."""
    return {
        "version": 1,
        "study": "joint_selection_v1_fixture",
        "seed": 42,
        "scope": {
            "dev_machines": ["CU109", "CU119", "CU308"],
            "shift_stress_machines": ["CU412"],
            "excluded_frozen_machines": ["CU410", "CUG02", "G02"],
        },
        "timing": {
            "epoch_iso": "2026-11-01T00:00:00",
            "timezone": "Asia/Singapore",
            "cross_min_s": 450,
            "cross_max_s": 800,
            "pressure_drop_bar": 6.0,
            "plateau_min_bar": 8.0,
            "plateau_offset_start_s": -30,
            "plateau_offset_end_s": -10,
            "ref_window_start_s": -30,
            "ref_window_end_s": 0,
            "ref_fallback_start_s": -60,
            "ref_fallback_end_s": 0,
            "valid_temp_min_c": 0.0,
            "valid_temp_max_c": 200.0,
            "pre_p3b_window_s": 60,
            "p4a_cutoffs_s": [10, 20, 30],
            "p4a_max_tau_s": 30,
            "tail_margin_s": 35,
        },
        "stages": {
            "p0_init_window_s": 30,
            "p0_restart_start_gap_s": 1800.0,
            "p1_search_pre_s": 60,
            "p1_search_post_s": 180,
            "p1_anchor_ratio": 0.15,
            "p1_high_ratio": 0.90,
            "p1_steady_min_ratio": 0.88,
            "p1_steady_window_s": 5,
            "p1_steady_ptp_ratio": 0.08,
            "p1_max_dur_s": 150,
            "p2a_duration_s": 85,
            "p2a_skip_initial_peak_s": 30,
            "p2b_min_dur_s": 40,
            "p2b_max_dur_s": 520,
            "p2b_drop_ratio": 0.985,
            "p2b_drop_delta_bar": 0.15,
            "p2b_confirm_s": 3,
            "p2b_persist_quantile": 0.95,
            "p3a_min_dur_s": 10,
            "p3a_max_dur_s": 150,
            "p3a_settle_delta_bar": 0.25,
            "p3a_min_mid_bar": 8.0,
            "p3a_pressure_bins": 12,
            "p3b_online_min_offset_from_p1_s": 150,
            "p3b_online_step_s": 5,
            "p3b_online_recent_window_s": 30,
            "p3b_online_base_start_s": -120,
            "p3b_online_base_end_s": -90,
            "p3b_online_min_pressure_bar": 8.0,
            "p3b_online_break_ratio": 0.92,
            "p3b_hold_window_s": 60,
            "p4a_pprog_bins": 20,
            "p4a_min_bin_samples": 10,
            "p4a_local_peak_drop_c": 0.3,
            "p4a_tp_low_pressure_ratio": 0.15,
            "p4a_tp_onset_min_c": 2.5,
            "p4a_tp_onset_fit_quantile": 0.95,
            "p4a_press_resid_start_s": 8,
            "p4a_press_resid_end_s": 18,
            "p4a_press_weight_floor": 0.20,
            "bump_min_tau_s": 10,
            "bump_low_pressure_bar": 1.0,
            "bump_low_pressure_ratio": 0.08,
            "bump_rebound_delta_bar": 0.35,
            "bump_rebound_confirm_s": 2,
            "valve_lift_pct": 3.0,
            "valve_active_min_std": 0.1,
            "valve_active_min_p99": 1.0,
            "unload_reliable_min_fit_rate": 0.25,
            "value_change_eps": 1.0e-6,
        },
        "splits": {
            "fixed": {"fit_end_day": 3, "cal_end_day": 6, "eval_start_day": 6},
            "rolling": {
                "eval_start_days": [6, 13, 20, 27],
                "cal_days": 3,
                "inner_week_days": 7,
                "min_inner_weeks_for_selection": 2,
            },
            "feedback_modes": [
                {"name": "frozen_initial", "kind": "frozen_initial", "delay_days": 0},
                {"name": "ideal_historical_labels", "kind": "ideal_historical_labels", "delay_days": 0},
                {"name": "delayed_feedback_7d", "kind": "delayed_feedback", "delay_days": 7},
            ],
            "event_gap_sec": 21600.0,
            "cu412_shift_day": 33,
        },
        "calibration": {
            "alpha": 0.005,
            "target_fp_per_1000": 5.0,
            "min_cal_rank_n": 199,
            "wilson_z": 1.959963984540054,
            "scale_floor": 0.5,
            "scale_upper_quantile": 0.95,
            "allow_prior_threshold_carryforward": True,
        },
        "selection": {
            "max_configs_per_route": 12,
            "min_repeat_windows_for_promotion": 2,
            "min_feature_std": 1.0e-8,
        },
    }


def _assign_events_local(
    starts: np.ndarray,
    y: np.ndarray,
    gap_sec: float = 21600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    event_ids = np.zeros(n, dtype=np.int64)
    is_first = np.zeros(n, dtype=bool)
    pos_seq = np.zeros(n, dtype=np.int64)
    pos_idx = np.flatnonzero(y == 1)
    if pos_idx.size == 0:
        return event_ids, is_first, pos_seq
    order = pos_idx[np.argsort(starts[pos_idx], kind="mergesort")]
    cur_ev = 0
    prev_t: float | None = None
    for seq, idx in enumerate(order, start=1):
        t = float(starts[idx])
        if prev_t is None or (t - prev_t) > gap_sec:
            cur_ev += 1
            is_first[idx] = True
        event_ids[idx] = cur_ev
        pos_seq[idx] = seq
        prev_t = t
    return event_ids, is_first, pos_seq


def make_minimal_joint_fixture(
    *,
    machine: str = "CU109",
    n_fit: int = 45,
    n_cal: int = 205,
    n_eval: int = 60,
    valve_active: bool = True,
    sparse_temp: bool = False,
    include_cluster_event: bool = True,
    bump_tau: int = 24,
    p4b_warm_c: float = 4.5,
    seed: int = 42,
    cfg: Mapping[str, Any] | None = None,
) -> MinimalJointFixture:
    """Create a fast, zero-external-data synthetic fixture for Routes A, B, C, and D.

    Default parameters provide ``n_cal = 205 >= 199`` so order-statistic calibration passes
    the rank-resolution guard out of the box, plus:
      - Normal continuous and restart cycles (with distinct thermal baseline),
      - One isolated single-tire early-onset leak event (Event 1),
      - One 4-tire cluster leak event (Event 2, when ``include_cluster_event=True``) where
        Tires 1..3 have late/weak warming and Tire 4 has strong early warming,
      - One ``O/`` cycle (``y = -1``),
      - One missing-anchor unscorable cycle and (when ``sparse_temp=True``) sparse early temp.
    """
    use_cfg = dict(_default_fixture_config()) if cfg is None else dict(cfg)
    assert_scope_allowed([machine], use_cfg)
    rng = np.random.default_rng(seed)

    n_total = int(n_fit) + int(n_cal) + int(n_eval)
    if n_fit < 12 or n_cal < 5 or n_eval < 15:
        raise ValueError("Fixture requires n_fit >= 12, n_cal >= 5, n_eval >= 15")

    # Assign monotonic days across fit (0..2), cal (3..5), eval (6..12).
    fit_days = np.linspace(0, 2, n_fit, dtype=np.int64)
    cal_days = np.linspace(3, 5, n_cal, dtype=np.int64)
    eval_days = np.linspace(6, 12, n_eval, dtype=np.int64)
    days = np.concatenate([fit_days, cal_days, eval_days]).astype(np.int64)

    # Compact cycle starts with realistic spacing, restart gaps (> 1800 s), and > 6 h event separation.
    restart_positions = {int(n_fit // 2), int(n_fit + n_cal // 3), int(n_fit + n_cal + 5)}
    eval_start_pos = n_fit + n_cal
    ev1_pos = eval_start_pos + 10
    cluster_start_pos = eval_start_pos + 24
    has_cluster = bool(include_cluster_event and (cluster_start_pos + 3 < n_total))
    o_pos = eval_start_pos + 8
    broken_anchor_pos = eval_start_pos + 3

    starts_list: list[int] = []
    cur = 600
    for c in range(n_total):
        if c in restart_positions:
            cur += 2200
        elif has_cluster and c == cluster_start_pos:
            # Ensure Event 2 is separated from Event 1 by > 6 h (21600 s).
            cur += 24000
        starts_list.append(cur)
        cur += 920
    total_len = cur + 200

    pressure = np.zeros(total_len, dtype=np.float64)
    temp = np.full(total_len, np.nan if sparse_temp else 35.0, dtype=np.float64)
    valve = np.zeros(total_len, dtype=np.float64)
    y = np.zeros(n_total, dtype=np.int64)
    y[o_pos] = -1
    y[ev1_pos] = 1
    if has_cluster:
        y[cluster_start_pos : cluster_start_pos + 4] = 1

    for c, s in enumerate(starts_list):
        if c == broken_anchor_pos:
            pressure[s : s + 700] = 2.0
            continue

        is_restart = c in restart_positions
        p_high = 16.0 + rng.normal(0.0, 0.15)
        p_mid = 11.0 + rng.normal(0.0, 0.12)
        p1_dur = int(np.clip(round(30 + rng.normal(0.0, 2.0)), 22, 42))
        t_base = (38.5 if is_restart else 35.0) + rng.normal(0.0, 0.25)

        pressure[s : s + p1_dur] = np.linspace(0.5, p_high, p1_dur)
        pressure[s + p1_dur : s + 320] = p_high + rng.normal(0.0, 0.04, 320 - p1_dur)
        pressure[s + 320 : s + 360] = np.linspace(p_high, p_mid, 40)
        pressure[s + 360 : s + 600] = p_mid + rng.normal(0.0, 0.04, 240)
        mark = s + 600
        pressure[mark : mark + 15] = np.linspace(5.2, 0.12, 15) + rng.normal(0.0, 0.03, 15)
        pressure[mark + 15 : mark + 40] = 0.12 + rng.normal(0.0, 0.02, 25)
        if bump_tau <= 30:
            pressure[mark + bump_tau : mark + bump_tau + 4] = 0.85
            if valve_active:
                valve[mark + bump_tau : mark + bump_tau + 5] = 11.5 + rng.normal(0.0, 0.4, 5)
        if valve_active:
            valve[s + 360 : mark] = 2.0 + rng.normal(0.0, 0.25, 240)

        t_seg_pre = t_base + rng.normal(0.0, 0.08, 60)
        t_seg_p2a = t_base + np.linspace(3.0, 0.0, 85) + rng.normal(0.0, 0.08, 85)
        t_seg_mid = t_base + rng.normal(0.0, 0.1, mark - (s + p1_dur + 85))
        # Mild normal exhaust curve (slight warming near 20..30 s).
        normal_p4a = np.linspace(0.0, 0.6, 35) + rng.normal(0.0, 0.08, 35)
        if is_restart:
            normal_p4a += np.linspace(0.0, 0.4, 35)
        if p4b_warm_c > 0.0 and bump_tau <= 30:
            normal_p4a[bump_tau + 1 :] += p4b_warm_c
        t_seg_p4a = t_base + normal_p4a

        # Inject leak patterns.
        if c == ev1_pos:
            # Clear early leak onset at tau=8..30.
            t_seg_p4a[8:31] += np.linspace(3.5, 9.5, 23)
        elif has_cluster and cluster_start_pos <= c <= cluster_start_pos + 3:
            offset_in_cluster = c - cluster_start_pos
            if offset_in_cluster < 3:
                # Tires 1..3: late weak warming starting at tau=23 (overlaps normal late warming).
                t_seg_p4a[23:31] += 2.0
            else:
                # Tire 4: clear early leak onset at tau=6..30.
                t_seg_p4a[6:31] += np.linspace(4.5, 11.5, 25)

        temp[s - 30 : s + 30] = t_seg_pre
        temp[s + p1_dur : s + p1_dur + 85] = t_seg_p2a
        if mark > s + p1_dur + 85:
            temp[s + p1_dur + 85 : mark] = t_seg_mid
        temp[mark : mark + 35] = t_seg_p4a

        if sparse_temp:
            # Simulate sparse event-timestamp updates in P4A: keep every 5th second; drop 0..20 on 2 normal eval cycles.
            keep_mask = np.zeros(35, dtype=bool)
            keep_mask[::5] = True
            if c in (eval_start_pos + 1, eval_start_pos + 2):
                keep_mask[:21] = False
                keep_mask[24] = True
            p4a_slice = temp[mark : mark + 35].copy()
            p4a_slice[~keep_mask] = np.nan
            temp[mark : mark + 35] = p4a_slice

    starts = np.asarray(starts_list, dtype=np.int64)
    dates = np.array([f"2026-11-{int(d) + 1:02d}" for d in days], dtype=object)
    eps = float(use_cfg["stages"]["value_change_eps"])
    fresh = np.isfinite(temp) if sparse_temp else _detect_value_change_fresh(temp, eps)

    tel = MachineTelemetry(
        machine=machine,
        starts=starts,
        cycle_idx=np.arange(n_total, dtype=np.int64),
        y=y,
        days=days,
        dates=dates,
        pressure=pressure,
        temp=temp,
        temp_is_fresh=fresh,
        valve=valve,
        valve_source="synthetic_active" if valve_active else "synthetic_zero",
        temp_source_type="event_timestamp_fresh" if sparse_temp else "held_1hz_export",
        epoch_sec=0.0,
    )

    fit_mask = np.zeros(n_total, dtype=bool)
    fit_mask[:n_fit] = y[:n_fit] == 0
    cal_mask = np.zeros(n_total, dtype=bool)
    cal_mask[n_fit : n_fit + n_cal] = y[n_fit : n_fit + n_cal] == 0
    eval_mask = np.zeros(n_total, dtype=bool)
    eval_mask[n_fit + n_cal :] = True

    fit_ref = fit_joint_reference(tel, fit_mask, use_cfg)
    full_bundle = extract_joint_bundle(tel, fit_ref, use_cfg, split_role="full", fold_id=0)
    fit_bundle = full_bundle.subset(fit_mask, split_role="fit", fold_id=0)
    cal_bundle = full_bundle.subset(cal_mask, split_role="cal", fold_id=0)
    eval_bundle = full_bundle.subset(eval_mask, split_role="eval", fold_id=0)

    ev_ids, is_first, pos_seq = _assign_events_local(starts, y, float(use_cfg["splits"]["event_gap_sec"]))
    cluster_ev_id = int(ev_ids[cluster_start_pos]) if has_cluster else 0

    return MinimalJointFixture(
        machine=machine,
        cfg=use_cfg,
        telemetry=tel,
        fit_ref=fit_ref,
        full_bundle=full_bundle,
        fit_bundle=fit_bundle,
        cal_bundle=cal_bundle,
        eval_bundle=eval_bundle,
        y_full=y,
        y_eval=y[eval_mask].copy(),
        fit_mask=fit_mask,
        cal_mask=cal_mask,
        eval_mask=eval_mask,
        event_ids_full=ev_ids,
        is_first_tire_full=is_first,
        pos_seq_full=pos_seq,
        cluster_event_id=cluster_ev_id,
    )


__all__ = [
    "CYCLE_IDENTITY_COLS",
    "EARLY_BRANCH_FEATURE_COLS",
    "EARLY_BRANCH_TIME_COLS",
    "FORBIDDEN_INPUT_LABEL_COLS",
    "INTERFACE_VERSION",
    "JOINT_INPUT_FIELD_DOCS",
    "OPTIONAL_SCORE_COLUMNS",
    "PER_TIME_SCORE_COLUMNS",
    "PROCESS_FEATURE_COLS",
    "PROCESS_NO_RESTART_COLS",
    "THERMAL_STATE_FEATURE_COLS",
    "ChannelAvailability",
    "FitJointReference",
    "JointInputBundle",
    "JointPrefixCurves",
    "JointRouteModel",
    "MachineTelemetry",
    "MinimalJointFixture",
    "RouteConfigSpec",
    "RouteFitResult",
    "assert_scope_allowed",
    "build_cycle_point_score_frame",
    "build_not_applicable_score_frame",
    "build_per_time_score_frame",
    "extract_joint_bundle",
    "fit_joint_reference",
    "load_joint_config",
    "load_machine_telemetry",
    "make_minimal_joint_fixture",
    "validate_per_time_scores",
]
