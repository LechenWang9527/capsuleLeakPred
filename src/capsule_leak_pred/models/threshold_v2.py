"""Phase 4 Round 2 (E1) label-free adaptive thresholding, v1 diagnostic reproduction, and stress tests.

Dependency Boundary
-------------------
This module imports shared contracts and replay helpers only from
``capsule_leak_pred.evaluation.replay_v2`` and ``capsule_leak_pred.features.joint_inputs``.
All threshold initialization, selection, and rolling-window admission strictly avoid
inspecting target-machine quality labels (``y``, ``event_id``, ``is_first_tire``, etc.).
Label columns are joined strictly post-hoc in evaluation helper functions only after all
cycle predictions and threshold timelines are frozen.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.replay_v2 import (
    INTERFACE_VERSION_V2,
    AdaptiveThresholdPolicy,
    CausalScorerModel,
    CycleDecisionV2,
    RealTimeRouteAModel,
    ReplayInputV2,
    ThresholdDecision,
    ThresholdPolicySpec,
    ThresholdState,
    compute_whole_cycle_max_scores_v2,
    run_online_replay_v2,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec

LOGGER = logging.getLogger(__name__)

VALID_POLICY_MODES: frozenset[str] = frozenset({"fixed_h0", "rolling_all", "rolling_quarantine"})

DEFAULT_THRESHOLD_V2_CONFIG: dict[str, Any] = {
    "version": 2,
    "study": "joint_selection_v2",
    "defaults": {
        "alpha": 0.005,
        "min_cal_rank_n": 199,
        "window_w": 200,
        "sensitivity_windows": [50, 100],
        "upper_quantile": 0.95,
        "quantile_method": "linear",
        "quarantine_alarms": True,
        "quarantine_unscorable": True,
    },
    "stress_tests": {
        "remove_top_k": [0, 1, 2, 3],
        "leave_one_cal_day_out": True,
        "inject_burst_lengths": [1, 5, 6],
        "inject_score_temp_c": 40.9,
        "inject_score_fallback_multiplier": 5.0,
        "inject_position": 0,
        "recovery_atol": 1.0e-9,
    },
    "v1_diagnostic": {
        "score_col": "p4a_r20_max_c",
        "machine_col": "machine",
        "day_col": "day",
        "start_col": "start_sec",
        "cycle_idx_col": "cycle_idx",
        "fit_end_day": 3,
        "cal_end_day": 6,
        "eval_start_day": 6,
        "cu412_shift_day": 33,
        "event_gap_sec": 21600.0,
    },
}


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_threshold_v2_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load E1 threshold_v2 YAML configuration merged over safe defaults."""
    if path is None:
        default_path = Path(__file__).resolve().parents[3] / "configs" / "threshold_v2.yaml"
        if not default_path.exists():
            return _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, {})
        cfg_path = default_path
    else:
        cfg_path = Path(path)
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected mapping in threshold config {cfg_path}")
    return _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, loaded)


def make_t0_policy_spec(
    *,
    policy_id: str = "T0_fixed_h0",
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
) -> ThresholdPolicySpec:
    """Create fixed order-statistic H0 baseline policy spec (T0)."""
    return ThresholdPolicySpec(
        policy_id=policy_id,
        mode="fixed_h0",
        window_w=0,
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
        upper_quantile=0.95,
        quantile_method="linear",
        quarantine_alarms=True,
        quarantine_unscorable=True,
        description="Fixed order-statistic H0 baseline threshold policy.",
    )


def make_t1_policy_spec(
    window_w: int = 200,
    *,
    policy_id: str | None = None,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
    upper_quantile: float = 0.95,
    quantile_method: str = "linear",
) -> ThresholdPolicySpec:
    """Create rolling-all contamination control policy spec (T1)."""
    w = int(window_w)
    if w <= 0:
        raise ValueError(f"T1 rolling window_w must be positive, got {w}")
    pid = policy_id or f"T1_rolling_all_w{w}"
    return ThresholdPolicySpec(
        policy_id=pid,
        mode="rolling_all",
        window_w=w,
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
        upper_quantile=float(upper_quantile),
        quantile_method=str(quantile_method),
        quarantine_alarms=False,
        quarantine_unscorable=True,
        description=f"Rolling W={w} window admitting all scorable cycles (contamination control).",
    )


def make_t2_policy_spec(
    window_w: int = 200,
    *,
    policy_id: str | None = None,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
    upper_quantile: float = 0.95,
    quantile_method: str = "linear",
) -> ThresholdPolicySpec:
    """Create rolling alarm-quarantine policy spec (T2)."""
    w = int(window_w)
    if w <= 0:
        raise ValueError(f"T2 rolling window_w must be positive, got {w}")
    pid = policy_id or f"T2_quarantine_w{w}"
    return ThresholdPolicySpec(
        policy_id=pid,
        mode="rolling_quarantine",
        window_w=w,
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
        upper_quantile=float(upper_quantile),
        quantile_method=str(quantile_method),
        quarantine_alarms=True,
        quarantine_unscorable=True,
        description=f"Rolling W={w} window quarantining alarm and unscorable cycles.",
    )


def build_e1_policy_specs(
    cfg: Mapping[str, Any] | None = None,
    *,
    include_t1_sensitivity: bool = False,
) -> list[ThresholdPolicySpec]:
    """Construct ordered E1 ThresholdPolicySpec list from config or defaults."""
    use_cfg = _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, cfg or {})
    dcfg = use_cfg["defaults"]
    alpha = float(dcfg["alpha"])
    min_cal_n = int(dcfg["min_cal_rank_n"])
    main_w = int(dcfg["window_w"])
    sens_ws = [int(w) for w in dcfg.get("sensitivity_windows", [50, 100])]
    uq = float(dcfg["upper_quantile"])
    qm = str(dcfg["quantile_method"])

    specs: list[ThresholdPolicySpec] = [
        make_t0_policy_spec(alpha=alpha, min_cal_rank_n=min_cal_n),
        make_t1_policy_spec(main_w, alpha=alpha, min_cal_rank_n=min_cal_n, upper_quantile=uq, quantile_method=qm),
        make_t2_policy_spec(main_w, alpha=alpha, min_cal_rank_n=min_cal_n, upper_quantile=uq, quantile_method=qm),
    ]
    for sw in sens_ws:
        if sw != main_w:
            specs.append(
                make_t2_policy_spec(sw, alpha=alpha, min_cal_rank_n=min_cal_n, upper_quantile=uq, quantile_method=qm)
            )
    if include_t1_sensitivity:
        for sw in sens_ws:
            if sw != main_w:
                specs.append(
                    make_t1_policy_spec(sw, alpha=alpha, min_cal_rank_n=min_cal_n, upper_quantile=uq, quantile_method=qm)
                )
    return specs


def calibrate_h0_order_stat(
    cal_scores: np.ndarray,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
) -> tuple[float, int, int, bool]:
    """Compute initial H0 order-statistic threshold ceil((1 - alpha) * (n + 1)) with rank guard."""
    arr = np.asarray(cal_scores, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    n_cal = int(fin.size)
    if n_cal == 0:
        return float("nan"), 0, 0, False
    rank = int(math.ceil((1.0 - float(alpha)) * (n_cal + 1)))
    sufficient = (n_cal >= int(min_cal_rank_n)) and (rank <= n_cal)
    if rank < 1 or rank > n_cal:
        return float("nan"), n_cal, rank, False
    thr = float(np.sort(fin)[rank - 1])
    return thr, n_cal, rank, sufficient


def _format_state_version(
    policy_spec: ThresholdPolicySpec,
    h0_status: str,
    h0_cal_n: int,
    history_len: int,
    step_count: int,
) -> str:
    return (
        f"{INTERFACE_VERSION_V2}|{policy_spec.policy_id}|{h0_status}"
        f"|n={int(h0_cal_n)}|w={int(policy_spec.window_w)}|hist={int(history_len)}|step={int(step_count)}"
    )


def _can_carry_forward_h0(
    prior_valid_state: ThresholdState | None,
    machine: str,
    config_id: str,
    version_key: str,
    policy_spec: ThresholdPolicySpec,
) -> bool:
    if prior_valid_state is None:
        return False
    return (
        prior_valid_state.machine == machine
        and prior_valid_state.config_id == config_id
        and prior_valid_state.version_key == version_key
        and math.isclose(float(prior_valid_state.policy_spec.alpha), float(policy_spec.alpha), rel_tol=0.0, abs_tol=1e-12)
        and int(prior_valid_state.policy_spec.min_cal_rank_n) == int(policy_spec.min_cal_rank_n)
        and bool(prior_valid_state.h0_rank_sufficient)
        and math.isfinite(float(prior_valid_state.h0_threshold))
    )


class E1ThresholdPolicy:
    """E1 label-free fixed and rolling adaptive threshold policy implementing AdaptiveThresholdPolicy."""

    def __init__(
        self,
        cfg: Mapping[str, Any] | None = None,
        *,
        include_t1_sensitivity: bool = False,
    ) -> None:
        self._cfg = _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, cfg or {})
        self._specs = build_e1_policy_specs(self._cfg, include_t1_sensitivity=include_t1_sensitivity)

    def list_policies(self) -> list[ThresholdPolicySpec]:
        return list(self._specs)

    def get_policy(self, policy_id: str) -> ThresholdPolicySpec:
        for spec in self._specs:
            if spec.policy_id == policy_id:
                return spec
        raise KeyError(f"Unknown threshold policy_id {policy_id!r}")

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
        """Initialize H0 order-statistic threshold and rolling history queue without labels."""
        if policy_spec.mode not in VALID_POLICY_MODES:
            raise ValueError(f"Unsupported threshold mode {policy_spec.mode!r}")
        if policy_spec.mode != "fixed_h0" and int(policy_spec.window_w) <= 0:
            raise ValueError(f"Rolling policy {policy_spec.policy_id!r} requires window_w > 0")

        thr, n_cal, rank, suff = calibrate_h0_order_stat(
            cal_scores,
            alpha=float(policy_spec.alpha),
            min_cal_rank_n=int(policy_spec.min_cal_rank_n),
        )
        carried_from: int | None = None
        if suff and math.isfinite(thr):
            h0_status = "calibrated"
        elif _can_carry_forward_h0(prior_valid_state, machine, config_id, version_key, policy_spec):
            assert prior_valid_state is not None
            thr = float(prior_valid_state.h0_threshold)
            h0_status = "carried_forward"
            raw_cf = prior_valid_state.extra.get("fold_id", prior_valid_state.carried_from_fold_id)
            carried_from = int(raw_cf) if raw_cf is not None else None
        else:
            thr = float("nan")
            h0_status = "insufficient_calibration_samples"

        if policy_spec.mode == "fixed_h0":
            hist_tuple: tuple[float, ...] = ()
        else:
            hist_arr = np.asarray(init_history_scores, dtype=np.float64).ravel()
            fin_hist = hist_arr[np.isfinite(hist_arr)]
            w = int(policy_spec.window_w)
            if fin_hist.size > w:
                fin_hist = fin_hist[-w:]
            hist_tuple = tuple(float(x) for x in fin_hist.tolist())

        sv = _format_state_version(policy_spec, h0_status, n_cal, len(hist_tuple), 0)
        return ThresholdState(
            machine=str(machine),
            config_id=str(config_id),
            policy_spec=policy_spec,
            version_key=str(version_key),
            h0_threshold=float(thr),
            h0_cal_n=n_cal,
            h0_cal_rank=rank,
            h0_rank_sufficient=suff,
            h0_status=h0_status,
            history_scores=hist_tuple,
            state_version=sv,
            step_count=0,
            quarantined_alarm_count=0,
            quarantined_unscorable_count=0,
            admitted_count=0,
            carried_from_fold_id=carried_from,
            extra={"last_action": "init", "init_history_len": len(hist_tuple)},
        )

    def get_threshold(self, state: ThresholdState) -> ThresholdDecision:
        """Compute frozen cycle-start threshold max(H0, Q + (Q - M)) from current state."""
        spec = state.policy_spec
        h0 = float(state.h0_threshold)
        n_hist = len(state.history_scores)

        if not math.isfinite(h0):
            return ThresholdDecision(
                policy_id=spec.policy_id,
                threshold=float("nan"),
                status="insufficient_calibration_samples",
                state_version=state.state_version,
                reason=f"insufficient_calibration_samples:cal_n={state.h0_cal_n}<{spec.min_cal_rank_n}",
                history_len=n_hist,
                h0_threshold=h0,
            )

        if spec.mode == "fixed_h0":
            return ThresholdDecision(
                policy_id=spec.policy_id,
                threshold=h0,
                status=state.h0_status,
                state_version=state.state_version,
                reason=state.h0_status,
                history_len=n_hist,
                h0_threshold=h0,
            )

        w = int(spec.window_w)
        if n_hist < w:
            status = "carried_forward" if state.h0_status == "carried_forward" else "warmup_h0"
            return ThresholdDecision(
                policy_id=spec.policy_id,
                threshold=h0,
                status=status,
                state_version=state.state_version,
                reason=f"{status}:hist={n_hist}<{w}|h0={state.h0_status}",
                history_len=n_hist,
                h0_threshold=h0,
            )

        arr = np.asarray(state.history_scores[-w:], dtype=np.float64)
        med = float(np.median(arr))
        q_up = float(np.quantile(arr, float(spec.upper_quantile), method=str(spec.quantile_method)))
        cand = q_up + (q_up - med)
        thr = max(h0, cand)
        reason = "adaptive_raised" if cand > h0 else "adaptive_floored_h0"
        return ThresholdDecision(
            policy_id=spec.policy_id,
            threshold=thr,
            status="adaptive_active",
            state_version=state.state_version,
            reason=reason,
            history_len=n_hist,
            h0_threshold=h0,
            rolling_median=med,
            rolling_q_upper=q_up,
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
        """Update post-cycle state strictly using label-free score, scorable, and alarm status."""
        spec = state.policy_spec
        new_step = state.step_count + 1
        score_f = float(cycle_score)
        is_valid = bool(scorable) and math.isfinite(score_f)

        new_hist = state.history_scores
        new_adm = state.admitted_count
        new_qa = state.quarantined_alarm_count
        new_qu = state.quarantined_unscorable_count

        if spec.mode == "fixed_h0":
            new_qa += int(bool(alarm))
            new_qu += int(not is_valid)
            action = "fixed_no_update"
        elif not is_valid:
            new_qu += 1
            action = "skipped_unscorable"
        else:
            if quarantine_override is not None:
                should_quarantine = bool(quarantine_override)
            else:
                should_quarantine = bool(alarm) and bool(spec.quarantine_alarms)

            if should_quarantine:
                new_qa += 1
                action = "quarantined_override" if quarantine_override is True else "quarantined_alarm"
            else:
                w = int(spec.window_w)
                new_hist = (state.history_scores + (score_f,))[-w:]
                new_adm += 1
                action = "admitted"

        new_extra = dict(state.extra)
        new_extra["last_cycle_idx"] = int(cycle_idx)
        new_extra["last_action"] = action
        new_extra["last_score"] = score_f if is_valid else float("nan")
        sv = _format_state_version(spec, state.h0_status, state.h0_cal_n, len(new_hist), new_step)

        return ThresholdState(
            machine=state.machine,
            config_id=state.config_id,
            policy_spec=spec,
            version_key=state.version_key,
            h0_threshold=state.h0_threshold,
            h0_cal_n=state.h0_cal_n,
            h0_cal_rank=state.h0_cal_rank,
            h0_rank_sufficient=state.h0_rank_sufficient,
            h0_status=state.h0_status,
            history_scores=new_hist,
            state_version=sv,
            step_count=new_step,
            quarantined_alarm_count=new_qa,
            quarantined_unscorable_count=new_qu,
            admitted_count=new_adm,
            carried_from_fold_id=state.carried_from_fold_id,
            extra=new_extra,
        )


def make_threshold_policy(
    cfg: Mapping[str, Any] | None = None,
    *,
    include_t1_sensitivity: bool = False,
) -> E1ThresholdPolicy:
    """Factory returning an AdaptiveThresholdPolicy instance for E1/E5 integration."""
    use_cfg = load_threshold_v2_config() if cfg is None else cfg
    return E1ThresholdPolicy(use_cfg, include_t1_sensitivity=include_t1_sensitivity)


# ---------------------------------------------------------------------------
# Chronological Cycle-Score Stream Replay (Strictly Label-Free)
# ---------------------------------------------------------------------------


def replay_cycle_score_stream(
    machine: str,
    config_id: str,
    cal_scores: np.ndarray,
    init_history_scores: np.ndarray,
    eval_scores: np.ndarray,
    policy_spec: ThresholdPolicySpec,
    *,
    policy: AdaptiveThresholdPolicy | None = None,
    version_key: str | None = None,
    eval_scorable: np.ndarray | None = None,
    eval_cycle_idx: np.ndarray | None = None,
    prior_valid_state: ThresholdState | None = None,
    quarantine_overrides: np.ndarray | None = None,
    is_injected_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run strictly chronological cycle-level threshold replay on precomputed cycle scores.

    No quality labels enter this function. Each cycle freezes its threshold before scoring
    and updates the rolling window only after the cycle completes.
    """
    pol = policy if policy is not None else make_threshold_policy()
    vkey = version_key or f"{machine}|{config_id}"

    scores_arr = np.asarray(eval_scores, dtype=np.float64).ravel()
    n = int(scores_arr.size)
    if eval_scorable is None:
        sc_arr = np.isfinite(scores_arr)
    else:
        sc_arr = np.asarray(eval_scorable, dtype=bool).ravel() & np.isfinite(scores_arr)
        if sc_arr.shape != (n,):
            raise ValueError(f"eval_scorable shape {sc_arr.shape} != ({n},)")

    cids = (
        np.arange(n, dtype=np.int64)
        if eval_cycle_idx is None
        else np.asarray(eval_cycle_idx, dtype=np.int64).ravel()
    )
    if cids.shape != (n,):
        raise ValueError(f"eval_cycle_idx shape {cids.shape} != ({n},)")

    if quarantine_overrides is not None:
        q_ovr = np.asarray(quarantine_overrides, dtype=object).ravel()
        if q_ovr.shape != (n,):
            raise ValueError(f"quarantine_overrides shape {q_ovr.shape} != ({n},)")
    else:
        q_ovr = None

    if is_injected_mask is not None:
        inj_arr = np.asarray(is_injected_mask, dtype=bool).ravel()
        if inj_arr.shape != (n,):
            raise ValueError(f"is_injected_mask shape {inj_arr.shape} != ({n},)")
    else:
        inj_arr = np.zeros(n, dtype=bool)

    state = pol.init_state(
        machine=machine,
        config_id=config_id,
        cal_scores=np.asarray(cal_scores, dtype=np.float64),
        init_history_scores=np.asarray(init_history_scores, dtype=np.float64),
        version_key=vkey,
        policy_spec=policy_spec,
        prior_valid_state=prior_valid_state,
    )

    # Parallel provenance queue tracking how many active window items came from synthetic injections.
    w = max(1, int(policy_spec.window_w)) if policy_spec.mode != "fixed_h0" else 1
    init_len = len(state.history_scores)
    inj_window: deque[bool] = deque([False] * init_len, maxlen=w)

    thr_out = np.full(n, np.nan, dtype=np.float64)
    h0_out = np.full(n, np.nan, dtype=np.float64)
    alarm_out = np.zeros(n, dtype=bool)
    alarm_h0_out = np.zeros(n, dtype=bool)
    blocked_out = np.zeros(n, dtype=bool)
    admitted_out = np.zeros(n, dtype=bool)
    inj_win_counts = np.zeros(n, dtype=np.int64)
    rows: list[dict[str, Any]] = []

    for i in range(n):
        td = pol.get_threshold(state)
        cid = int(cids[i])
        val = float(scores_arr[i])
        sc_i = bool(sc_arr[i])
        inj_i = bool(inj_arr[i])
        inj_in_win = int(sum(inj_window)) if policy_spec.mode != "fixed_h0" else 0

        al_i = bool(sc_i and math.isfinite(td.threshold) and (val > td.threshold))
        al_h0_i = bool(sc_i and math.isfinite(td.h0_threshold) and (val > td.h0_threshold))
        blk_i = bool(sc_i and al_h0_i and (not al_i))

        ovr_val = None if q_ovr is None or q_ovr[i] is None else bool(q_ovr[i])
        prev_adm = state.admitted_count
        next_state = pol.update(
            state,
            val if sc_i else float("nan"),
            sc_i,
            al_i,
            cycle_idx=cid,
            quarantine_override=ovr_val,
        )
        adm_i = next_state.admitted_count > prev_adm
        if adm_i and policy_spec.mode != "fixed_h0":
            inj_window.append(inj_i)

        thr_out[i] = td.threshold
        h0_out[i] = td.h0_threshold
        alarm_out[i] = al_i
        alarm_h0_out[i] = al_h0_i
        blocked_out[i] = blk_i
        admitted_out[i] = adm_i
        inj_win_counts[i] = inj_in_win

        rows.append(
            {
                "machine": machine,
                "config_id": config_id,
                "policy_id": policy_spec.policy_id,
                "step": i,
                "cycle_idx": cid,
                "is_injected": inj_i,
                "score": val if sc_i else float("nan"),
                "scorable": sc_i,
                "threshold": td.threshold,
                "h0_threshold": td.h0_threshold,
                "status": td.status,
                "history_len": td.history_len,
                "rolling_median": td.rolling_median,
                "rolling_q_upper": td.rolling_q_upper,
                "injected_in_window_n": inj_in_win,
                "alarm": al_i,
                "alarm_at_h0": al_h0_i,
                "blocked_by_raised_h": blk_i,
                "admitted": adm_i,
                "update_action": str(next_state.extra.get("last_action", "")),
                "state_version": td.state_version,
                "reason": td.reason,
            }
        )
        state = next_state

    return {
        "machine": machine,
        "config_id": config_id,
        "policy_id": policy_spec.policy_id,
        "policy_spec": policy_spec,
        "initial_h0": float(state.h0_threshold),
        "initial_h0_status": state.h0_status,
        "initial_h0_cal_n": int(state.h0_cal_n),
        "initial_h0_rank_sufficient": bool(state.h0_rank_sufficient),
        "final_state": state,
        "cycle_idx": cids,
        "scores": np.where(sc_arr, scores_arr, np.nan),
        "scorable": sc_arr,
        "thresholds": thr_out,
        "h0_thresholds": h0_out,
        "alarm": alarm_out,
        "alarm_at_h0": alarm_h0_out,
        "blocked_by_raised_h": blocked_out,
        "admitted": admitted_out,
        "is_injected": inj_arr,
        "injected_in_window_n": inj_win_counts,
        "timeline": pd.DataFrame(rows),
    }


# ---------------------------------------------------------------------------
# Post-Hoc Evaluation & Blocked First-Tire Reporting (Strictly Post-Freeze)
# ---------------------------------------------------------------------------


def assign_leak_events_from_starts(
    starts: np.ndarray,
    y: np.ndarray,
    gap_sec: float = 21600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign leak event IDs and first-tire flags strictly post-hoc using gap_sec separation."""
    starts_arr = np.asarray(starts, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    n = int(y_arr.size)
    event_ids = np.zeros(n, dtype=np.int64)
    is_first = np.zeros(n, dtype=bool)
    pos_seq = np.zeros(n, dtype=np.int64)
    pos_idx = np.flatnonzero(y_arr == 1)
    if pos_idx.size == 0:
        return event_ids, is_first, pos_seq

    order = pos_idx[np.argsort(starts_arr[pos_idx], kind="mergesort")]
    cur_ev = 0
    prev_t: float | None = None
    for seq, idx in enumerate(order, start=1):
        t = float(starts_arr[idx])
        if prev_t is None or (t - prev_t) > float(gap_sec):
            cur_ev += 1
            is_first[idx] = True
        event_ids[idx] = cur_ev
        pos_seq[idx] = seq
        prev_t = t
    return event_ids, is_first, pos_seq


def summarize_blocked_first_tires(
    *,
    machine: str,
    config_id: str,
    policy_id: str,
    cycle_idx: np.ndarray,
    scores: np.ndarray,
    scorable: np.ndarray,
    alarm: np.ndarray,
    thresholds: np.ndarray,
    h0_thresholds: np.ndarray,
    y: np.ndarray,
    event_ids: np.ndarray,
    is_first_tire: np.ndarray,
    timeline_df: pd.DataFrame | None = None,
    ref_t0_alarm: np.ndarray | None = None,
    is_injected_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """List first tires blocked by raised adaptive threshold or lost relative to fixed T0."""
    cols = [
        "machine",
        "config_id",
        "policy_id",
        "cycle_idx",
        "event_id",
        "score",
        "scorable",
        "h0_threshold",
        "threshold",
        "rolling_median",
        "rolling_q_upper",
        "alarm",
        "would_alarm_at_h0",
        "ref_t0_alarm",
        "blocked_by_own_raised_h",
        "lost_vs_t0",
        "margin_below_threshold",
        "status",
    ]
    n = int(len(cycle_idx))
    if n == 0:
        return pd.DataFrame(columns=cols)

    inj = np.zeros(n, dtype=bool) if is_injected_mask is None else np.asarray(is_injected_mask, dtype=bool)
    real = ~inj
    y_arr = np.asarray(y, dtype=np.int64)
    ev_arr = np.asarray(event_ids, dtype=np.int64)
    first_arr = np.asarray(is_first_tire, dtype=bool)
    sc_arr = np.asarray(scorable, dtype=bool)
    al_arr = np.asarray(alarm, dtype=bool)
    s_arr = np.asarray(scores, dtype=np.float64)
    thr_arr = np.asarray(thresholds, dtype=np.float64)
    h0_arr = np.asarray(h0_thresholds, dtype=np.float64)

    would_h0 = sc_arr & np.isfinite(s_arr) & np.isfinite(h0_arr) & (s_arr > h0_arr)
    own_blocked = sc_arr & would_h0 & (~al_arr)
    if ref_t0_alarm is not None:
        ref_al = np.asarray(ref_t0_alarm, dtype=bool)
        lost_t0 = ref_al & (~al_arr)
    else:
        ref_al = np.zeros(n, dtype=bool)
        lost_t0 = np.zeros(n, dtype=bool)

    first_mask = real & (y_arr == 1) & first_arr
    report_mask = first_mask & (own_blocked | lost_t0)
    if not np.any(report_mask):
        return pd.DataFrame(columns=cols)

    med_arr = (
        timeline_df["rolling_median"].to_numpy(dtype=np.float64)
        if timeline_df is not None and "rolling_median" in timeline_df.columns and len(timeline_df) == n
        else np.full(n, np.nan, dtype=np.float64)
    )
    q_arr = (
        timeline_df["rolling_q_upper"].to_numpy(dtype=np.float64)
        if timeline_df is not None and "rolling_q_upper" in timeline_df.columns and len(timeline_df) == n
        else np.full(n, np.nan, dtype=np.float64)
    )
    st_arr = (
        timeline_df["status"].astype(str).to_numpy(dtype=object)
        if timeline_df is not None and "status" in timeline_df.columns and len(timeline_df) == n
        else np.full(n, "", dtype=object)
    )

    out_rows: list[dict[str, Any]] = []
    for idx in np.flatnonzero(report_mask):
        s_i = float(s_arr[idx])
        t_i = float(thr_arr[idx])
        out_rows.append(
            {
                "machine": machine,
                "config_id": config_id,
                "policy_id": policy_id,
                "cycle_idx": int(cycle_idx[idx]),
                "event_id": int(ev_arr[idx]),
                "score": s_i,
                "scorable": bool(sc_arr[idx]),
                "h0_threshold": float(h0_arr[idx]),
                "threshold": t_i,
                "rolling_median": float(med_arr[idx]),
                "rolling_q_upper": float(q_arr[idx]),
                "alarm": bool(al_arr[idx]),
                "would_alarm_at_h0": bool(would_h0[idx]),
                "ref_t0_alarm": bool(ref_al[idx]),
                "blocked_by_own_raised_h": bool(own_blocked[idx]),
                "lost_vs_t0": bool(lost_t0[idx]),
                "margin_below_threshold": (t_i - s_i) if (math.isfinite(t_i) and math.isfinite(s_i)) else float("nan"),
                "status": str(st_arr[idx]),
            }
        )
    return pd.DataFrame(out_rows, columns=cols)


def evaluate_threshold_stream_metrics(
    stream_res: Mapping[str, Any],
    y_eval: np.ndarray,
    event_ids_eval: np.ndarray,
    is_first_eval: np.ndarray,
    *,
    eval_days: np.ndarray | None = None,
    shift_day: int | None = None,
    ref_t0_alarm: np.ndarray | None = None,
    ref_label: str = "t0",
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any]:
    """Evaluate post-hoc metrics strictly on non-injected cycles from a frozen stream replay."""
    timeline_df: pd.DataFrame = stream_res["timeline"]
    is_inj = np.asarray(stream_res["is_injected"], dtype=bool)
    real_idx = np.flatnonzero(~is_inj)

    scores = np.asarray(stream_res["scores"], dtype=np.float64)[real_idx]
    scorable = np.asarray(stream_res["scorable"], dtype=bool)[real_idx]
    alarm = np.asarray(stream_res["alarm"], dtype=bool)[real_idx]
    thr = np.asarray(stream_res["thresholds"], dtype=np.float64)[real_idx]
    h0 = np.asarray(stream_res["h0_thresholds"], dtype=np.float64)[real_idx]
    blocked_h = np.asarray(stream_res["blocked_by_raised_h"], dtype=bool)[real_idx]
    cids = np.asarray(stream_res["cycle_idx"], dtype=np.int64)[real_idx]
    real_tl = timeline_df.iloc[real_idx].reset_index(drop=True) if not timeline_df.empty else timeline_df

    y_arr = np.asarray(y_eval, dtype=np.int64).ravel()
    ev_arr = np.asarray(event_ids_eval, dtype=np.int64).ravel()
    first_arr = np.asarray(is_first_eval, dtype=bool).ravel()
    if y_arr.shape != scores.shape or ev_arr.shape != scores.shape or first_arr.shape != scores.shape:
        raise ValueError(
            f"Label length {y_arr.shape} must match non-injected eval cycles {scores.shape}"
        )

    pos = y_arr == 1
    norm = y_arr == 0
    o_cls = y_arr == -1

    eval_ev_ids = np.unique(ev_arr[pos & (ev_arr > 0)])
    hit_ev_ids = np.unique(ev_arr[pos & alarm & (ev_arr > 0)])
    first_mask = pos & first_arr
    n_first = int(np.sum(first_mask))
    first_hit = int(np.sum(first_mask & alarm))
    missed_first_evs = [int(ev_arr[i]) for i in np.flatnonzero(first_mask & (~alarm))]

    norm_n = int(np.sum(norm))
    norm_sc = int(np.sum(norm & scorable))
    fp = int(np.sum(norm & alarm))
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    meets_budget = bool(norm_sc > 0 and math.isfinite(fp_rate) and fp_rate <= float(target_fp_per_1000))

    blocked_df = summarize_blocked_first_tires(
        machine=str(stream_res["machine"]),
        config_id=str(stream_res["config_id"]),
        policy_id=str(stream_res["policy_id"]),
        cycle_idx=cids,
        scores=scores,
        scorable=scorable,
        alarm=alarm,
        thresholds=thr,
        h0_thresholds=h0,
        y=y_arr,
        event_ids=ev_arr,
        is_first_tire=first_arr,
        timeline_df=real_tl,
        ref_t0_alarm=ref_t0_alarm,
    )

    if ref_t0_alarm is not None:
        ref_al = np.asarray(ref_t0_alarm, dtype=bool).ravel()
        lost_ev = sorted({int(ev_arr[i]) for i in np.flatnonzero(first_mask & ref_al & (~alarm))})
        gained_ev = sorted({int(ev_arr[i]) for i in np.flatnonzero(first_mask & (~ref_al) & alarm)})
    else:
        lost_ev = []
        gained_ev = []

    fin_thr = thr[np.isfinite(thr)]
    metrics: dict[str, Any] = {
        "machine": str(stream_res["machine"]),
        "config_id": str(stream_res["config_id"]),
        "policy_id": str(stream_res["policy_id"]),
        "h0_threshold": float(stream_res["initial_h0"]),
        "h0_status": str(stream_res["initial_h0_status"]),
        "h0_cal_n": int(stream_res["initial_h0_cal_n"]),
        "h0_rank_sufficient": bool(stream_res["initial_h0_rank_sufficient"]),
        "eval_threshold_min": float(np.min(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_median": float(np.median(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_max": float(np.max(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_last": float(fin_thr[-1]) if fin_thr.size else float("nan"),
        "first_hit": first_hit,
        "first_tires": n_first,
        "first_hit_rate": round(first_hit / float(n_first), 4) if n_first > 0 else float("nan"),
        "events_hit": int(hit_ev_ids.size),
        "events": int(eval_ev_ids.size),
        "detected": int(np.sum(pos & alarm)),
        "positive": int(np.sum(pos)),
        "fp": fp,
        "scorable": norm_sc,
        "normal": norm_n,
        "unscorable": norm_n - norm_sc,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "meets_fp_budget": meets_budget,
        "eval_o_total": int(np.sum(o_cls)),
        "eval_o_hit": int(np.sum(o_cls & alarm)),
        "blocked_by_raised_h_normal_n": int(np.sum(norm & blocked_h)),
        "blocked_first_tires_n": int(len(blocked_df)),
        "missed_first_event_ids": ",".join(str(x) for x in missed_first_evs),
        f"lost_vs_{ref_label}_first_event_ids": ",".join(str(x) for x in lost_ev),
        f"gained_vs_{ref_label}_first_event_ids": ",".join(str(x) for x in gained_ev),
    }

    if eval_days is not None and shift_day is not None:
        days_arr = np.asarray(eval_days, dtype=np.int64).ravel()
        pre_m = days_arr < int(shift_day)
        post_m = days_arr >= int(shift_day)
        for pfx, seg_m in (("pre_shift", pre_m), ("post_shift", post_m)):
            seg_sc = int(np.sum(seg_m & norm & scorable))
            seg_fp = int(np.sum(seg_m & norm & alarm))
            seg_rate = (1000.0 * seg_fp / float(seg_sc)) if seg_sc > 0 else float("nan")
            metrics[f"{pfx}_fp"] = seg_fp
            metrics[f"{pfx}_scorable"] = seg_sc
            metrics[f"{pfx}_fp_per_1000"] = round(seg_rate, 4) if math.isfinite(seg_rate) else float("nan")
            metrics[f"{pfx}_first_hit"] = int(np.sum(seg_m & first_mask & alarm))
            metrics[f"{pfx}_first_tires"] = int(np.sum(seg_m & first_mask))

    return {
        "metrics": metrics,
        "blocked_first_tires": blocked_df,
    }


def pool_e1_machine_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str = "POOLED_DEV",
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any]:
    """Pool raw numerators and denominators across machines per policy_id."""
    if not rows:
        return {}
    first_hit = sum(int(r["first_hit"]) for r in rows)
    first_tires = sum(int(r["first_tires"]) for r in rows)
    events_hit = sum(int(r["events_hit"]) for r in rows)
    events = sum(int(r["events"]) for r in rows)
    detected = sum(int(r["detected"]) for r in rows)
    positive = sum(int(r["positive"]) for r in rows)
    fp = sum(int(r["fp"]) for r in rows)
    scorable = sum(int(r["scorable"]) for r in rows)
    normal = sum(int(r["normal"]) for r in rows)
    unscorable = sum(int(r["unscorable"]) for r in rows)
    fp_rate = (1000.0 * fp / float(scorable)) if scorable > 0 else float("nan")
    every_ok = all(bool(r["meets_fp_budget"]) for r in rows)
    r0 = rows[0]
    return {
        "machine": label,
        "config_id": str(r0.get("config_id", "")),
        "policy_id": str(r0.get("policy_id", "")),
        "first_hit": first_hit,
        "first_tires": first_tires,
        "first_hit_rate": round(first_hit / float(first_tires), 4) if first_tires > 0 else float("nan"),
        "events_hit": events_hit,
        "events": events,
        "detected": detected,
        "positive": positive,
        "fp": fp,
        "scorable": scorable,
        "normal": normal,
        "unscorable": unscorable,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "meets_fp_budget": bool(every_ok and math.isfinite(fp_rate) and fp_rate <= float(target_fp_per_1000)),
        "blocked_by_raised_h_normal_n": sum(int(r.get("blocked_by_raised_h_normal_n", 0)) for r in rows),
        "blocked_first_tires_n": sum(int(r.get("blocked_first_tires_n", 0)) for r in rows),
    }


# ---------------------------------------------------------------------------
# V1 Old-Score Diagnostic Reproduction (v1-results.md)
# ---------------------------------------------------------------------------


def reproduce_v1_threshold_diagnostic(
    audit_df: pd.DataFrame,
    *,
    cfg: Mapping[str, Any] | None = None,
    policy: AdaptiveThresholdPolicy | None = None,
    policy_specs: Sequence[ThresholdPolicySpec] | None = None,
    score_col: str | None = None,
    machine_col: str | None = None,
    day_col: str | None = None,
    start_col: str | None = None,
    cycle_idx_col: str | None = None,
    y_col: str | None = "y",
    event_id_col: str | None = "event_id",
    is_first_col: str | None = "is_first_tire",
    machines: Sequence[str] | None = None,
    dev_machines: Sequence[str] = ("CU109", "CU119", "CU308"),
    shift_machine: str = "CU412",
) -> dict[str, Any]:
    """Reproduce E1 label-free rolling threshold diagnostic on v1 per-cycle score tables.

    Threshold calibration, initial history selection, and rolling updates inspect ONLY
    cycle scores and day/time order. Labels (if present) are joined strictly post-hoc.
    """
    use_cfg = _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, cfg or {})
    vcfg = use_cfg["v1_diagnostic"]
    s_col = str(score_col or vcfg["score_col"])
    m_col = str(machine_col or vcfg["machine_col"])
    d_col = str(day_col or vcfg["day_col"])
    t_col = str(start_col or vcfg["start_col"])
    cid_col = str(cycle_idx_col or vcfg["cycle_idx_col"])
    fit_end_day = int(vcfg["fit_end_day"])
    cal_end_day = int(vcfg["cal_end_day"])
    eval_start_day = int(vcfg["eval_start_day"])
    cu412_shift_day = int(vcfg["cu412_shift_day"])
    gap_sec = float(vcfg["event_gap_sec"])
    target_fp = float(use_cfg["defaults"].get("target_fp_per_1000", 5.0))

    pol = policy if policy is not None else make_threshold_policy(use_cfg, include_t1_sensitivity=True)
    specs = list(policy_specs) if policy_specs is not None else pol.list_policies()

    req_cols = [m_col, d_col, t_col, cid_col, s_col]
    missing = [c for c in req_cols if c not in audit_df.columns]
    if missing:
        raise ValueError(f"audit_df missing required columns: {missing}")

    target_machines = (
        list(machines)
        if machines is not None
        else [str(m) for m in pd.unique(audit_df[m_col].astype(str))]
    )

    per_machine_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    blocked_frames: list[pd.DataFrame] = []
    timeline_frames: list[pd.DataFrame] = []
    dev_set = set(dev_machines)
    by_policy_dev: dict[str, list[dict[str, Any]]] = {sp.policy_id: [] for sp in specs}

    for mc in target_machines:
        sub = audit_df[audit_df[m_col].astype(str) == mc].sort_values(
            [t_col, cid_col], kind="mergesort"
        ).reset_index(drop=True)
        if sub.empty:
            continue

        # Strip label columns before any score/threshold processing.
        days = sub[d_col].to_numpy(dtype=np.int64)
        starts = sub[t_col].to_numpy(dtype=np.float64)
        cids = sub[cid_col].to_numpy(dtype=np.int64)
        scores = sub[s_col].to_numpy(dtype=np.float64)

        cal_mask = (days >= fit_end_day) & (days < cal_end_day)
        hist_mask = days < cal_end_day
        eval_mask = days >= eval_start_day

        cal_scores = scores[cal_mask]
        init_hist = scores[hist_mask]
        eval_scores = scores[eval_mask]
        eval_cids = cids[eval_mask]
        eval_days = days[eval_mask]

        has_labels = bool(y_col and y_col in sub.columns)
        if has_labels:
            y_all = sub[y_col].to_numpy(dtype=np.int64)
            if event_id_col and event_id_col in sub.columns and is_first_col and is_first_col in sub.columns:
                ev_all = sub[event_id_col].to_numpy(dtype=np.int64)
                first_all = sub[is_first_col].to_numpy(dtype=bool)
            else:
                ev_all, first_all, _ = assign_leak_events_from_starts(starts, y_all, gap_sec=gap_sec)
            y_eval = y_all[eval_mask]
            ev_eval = ev_all[eval_mask]
            first_eval = first_all[eval_mask]
        else:
            y_eval = ev_eval = first_eval = None

        t0_alarm_ref: np.ndarray | None = None
        for sp in specs:
            s_res = replay_cycle_score_stream(
                machine=mc,
                config_id=f"v1_{s_col}",
                cal_scores=cal_scores,
                init_history_scores=init_hist,
                eval_scores=eval_scores,
                policy_spec=sp,
                policy=pol,
                version_key=f"{mc}|v1|{s_col}",
                eval_cycle_idx=eval_cids,
            )
            if sp.mode == "fixed_h0" and t0_alarm_ref is None:
                t0_alarm_ref = np.asarray(s_res["alarm"], dtype=bool)
            timeline_frames.append(s_res["timeline"])

            if has_labels:
                assert y_eval is not None and ev_eval is not None and first_eval is not None
                ev_out = evaluate_threshold_stream_metrics(
                    s_res,
                    y_eval,
                    ev_eval,
                    first_eval,
                    eval_days=eval_days,
                    shift_day=cu412_shift_day if mc == shift_machine else None,
                    ref_t0_alarm=t0_alarm_ref,
                    target_fp_per_1000=target_fp,
                )
                met = ev_out["metrics"]
                per_machine_rows.append(met)
                if mc in dev_set:
                    by_policy_dev[sp.policy_id].append(met)
                if mc == shift_machine:
                    shift_rows.append(met)
                if not ev_out["blocked_first_tires"].empty:
                    blocked_frames.append(ev_out["blocked_first_tires"])
            else:
                fin_thr = s_res["thresholds"][np.isfinite(s_res["thresholds"])]
                per_machine_rows.append(
                    {
                        "machine": mc,
                        "config_id": f"v1_{s_col}",
                        "policy_id": sp.policy_id,
                        "h0_threshold": float(s_res["initial_h0"]),
                        "h0_status": str(s_res["initial_h0_status"]),
                        "h0_cal_n": int(s_res["initial_h0_cal_n"]),
                        "eval_threshold_min": float(np.min(fin_thr)) if fin_thr.size else float("nan"),
                        "eval_threshold_max": float(np.max(fin_thr)) if fin_thr.size else float("nan"),
                        "eval_alarm_n": int(np.sum(s_res["alarm"])),
                        "eval_scorable_n": int(np.sum(s_res["scorable"])),
                    }
                )

    pooled_rows: list[dict[str, Any]] = []
    for sp in specs:
        if by_policy_dev[sp.policy_id]:
            pooled_rows.append(pool_e1_machine_metrics(by_policy_dev[sp.policy_id], label="POOLED_DEV", target_fp_per_1000=target_fp))

    return {
        "per_machine": pd.DataFrame(per_machine_rows),
        "pooled_dev": pd.DataFrame(pooled_rows),
        "shift_machine": pd.DataFrame(shift_rows),
        "blocked_first_tires": pd.concat(blocked_frames, ignore_index=True) if blocked_frames else pd.DataFrame(),
        "timelines": pd.concat(timeline_frames, ignore_index=True) if timeline_frames else pd.DataFrame(),
    }


# ---------------------------------------------------------------------------
# E1 Three Stress Tests: Top-k Removal, Leave-One-Cal-Day-Out, Burst Injection
# ---------------------------------------------------------------------------


def _build_stress_row(
    stream_res: Mapping[str, Any],
    *,
    stress_name: str,
    y_eval: np.ndarray | None,
    event_ids_eval: np.ndarray | None,
    is_first_eval: np.ndarray | None,
    eval_days: np.ndarray | None = None,
    shift_day: int | None = None,
    ref_alarm: np.ndarray | None = None,
    target_fp_per_1000: float = 5.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if y_eval is not None and event_ids_eval is not None and is_first_eval is not None:
        ev = evaluate_threshold_stream_metrics(
            stream_res,
            y_eval,
            event_ids_eval,
            is_first_eval,
            eval_days=eval_days,
            shift_day=shift_day,
            ref_t0_alarm=ref_alarm,
            ref_label="baseline",
            target_fp_per_1000=target_fp_per_1000,
        )
        row = dict(ev["metrics"])
        row["stress_test"] = stress_name
        return row, ev["blocked_first_tires"]

    thr = np.asarray(stream_res["thresholds"], dtype=np.float64)
    is_inj = np.asarray(stream_res["is_injected"], dtype=bool)
    real_thr = thr[~is_inj]
    fin_thr = real_thr[np.isfinite(real_thr)]
    row = {
        "stress_test": stress_name,
        "machine": str(stream_res["machine"]),
        "config_id": str(stream_res["config_id"]),
        "policy_id": str(stream_res["policy_id"]),
        "h0_threshold": float(stream_res["initial_h0"]),
        "h0_status": str(stream_res["initial_h0_status"]),
        "h0_cal_n": int(stream_res["initial_h0_cal_n"]),
        "h0_rank_sufficient": bool(stream_res["initial_h0_rank_sufficient"]),
        "eval_threshold_min": float(np.min(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_median": float(np.median(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_max": float(np.max(fin_thr)) if fin_thr.size else float("nan"),
        "eval_threshold_last": float(fin_thr[-1]) if fin_thr.size else float("nan"),
        "real_alarm_n": int(np.sum(np.asarray(stream_res["alarm"], dtype=bool)[~is_inj])),
        "real_scorable_n": int(np.sum(np.asarray(stream_res["scorable"], dtype=bool)[~is_inj])),
    }
    return row, pd.DataFrame()


def stress_remove_top_cal_scores(
    machine: str,
    config_id: str,
    cal_scores: np.ndarray,
    eval_scores: np.ndarray,
    policy_spec: ThresholdPolicySpec,
    *,
    policy: AdaptiveThresholdPolicy | None = None,
    fit_history_scores: np.ndarray | None = None,
    eval_scorable: np.ndarray | None = None,
    eval_cycle_idx: np.ndarray | None = None,
    version_key: str | None = None,
    remove_top_k: Sequence[int] = (0, 1, 2, 3),
    prior_valid_state: ThresholdState | None = None,
    y_eval: np.ndarray | None = None,
    event_ids_eval: np.ndarray | None = None,
    is_first_eval: np.ndarray | None = None,
    eval_days: np.ndarray | None = None,
    shift_day: int | None = None,
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any]:
    """Stress Test 1: Sequentially remove top-k highest finite calibration scores and measure H0/eval impact."""
    pol = policy if policy is not None else make_threshold_policy()
    cal_arr = np.asarray(cal_scores, dtype=np.float64).ravel()
    fin_pos = np.flatnonzero(np.isfinite(cal_arr))
    sort_order = fin_pos[np.lexsort((fin_pos, cal_arr[fin_pos]))] if fin_pos.size else np.empty(0, dtype=np.int64)
    fit_arr = (
        np.asarray(fit_history_scores, dtype=np.float64).ravel()
        if fit_history_scores is not None
        else np.empty(0, dtype=np.float64)
    )

    summary_rows: list[dict[str, Any]] = []
    blocked_frames: list[pd.DataFrame] = []
    runs_by_k: dict[int, dict[str, Any]] = {}
    base_alarm: np.ndarray | None = None

    for k_raw in remove_top_k:
        k = max(0, int(k_raw))
        drop_n = min(k, int(sort_order.size))
        drop_idx = sort_order[-drop_n:] if drop_n > 0 else np.empty(0, dtype=np.int64)
        removed_vals = sorted((float(cal_arr[i]) for i in drop_idx), reverse=True)
        keep_mask = np.ones(len(cal_arr), dtype=bool)
        if drop_idx.size > 0:
            keep_mask[drop_idx] = False
        cal_k = cal_arr[keep_mask]
        hist_k = np.concatenate([fit_arr, cal_k]) if fit_arr.size else cal_k

        s_res = replay_cycle_score_stream(
            machine=machine,
            config_id=config_id,
            cal_scores=cal_k,
            init_history_scores=hist_k,
            eval_scores=eval_scores,
            policy_spec=policy_spec,
            policy=pol,
            version_key=version_key,
            eval_scorable=eval_scorable,
            eval_cycle_idx=eval_cycle_idx,
            prior_valid_state=prior_valid_state,
        )
        if k == 0 and base_alarm is None:
            base_alarm = np.asarray(s_res["alarm"], dtype=bool)

        row, blk_df = _build_stress_row(
            s_res,
            stress_name="remove_top_cal_scores",
            y_eval=y_eval,
            event_ids_eval=event_ids_eval,
            is_first_eval=is_first_eval,
            eval_days=eval_days,
            shift_day=shift_day,
            ref_alarm=base_alarm,
            target_fp_per_1000=target_fp_per_1000,
        )
        row["remove_k"] = k
        row["removed_top_scores"] = ",".join(f"{v:.6g}" for v in removed_vals)
        summary_rows.append(row)
        if not blk_df.empty:
            blk_df = blk_df.copy()
            blk_df["remove_k"] = k
            blocked_frames.append(blk_df)
        runs_by_k[k] = s_res

    return {
        "summary": pd.DataFrame(summary_rows),
        "blocked_first_tires": pd.concat(blocked_frames, ignore_index=True) if blocked_frames else pd.DataFrame(),
        "runs_by_k": runs_by_k,
    }


def stress_leave_one_cal_day_out(
    machine: str,
    config_id: str,
    cal_scores: np.ndarray,
    cal_days: np.ndarray,
    eval_scores: np.ndarray,
    policy_spec: ThresholdPolicySpec,
    *,
    policy: AdaptiveThresholdPolicy | None = None,
    fit_history_scores: np.ndarray | None = None,
    eval_scorable: np.ndarray | None = None,
    eval_cycle_idx: np.ndarray | None = None,
    version_key: str | None = None,
    prior_valid_state: ThresholdState | None = None,
    y_eval: np.ndarray | None = None,
    event_ids_eval: np.ndarray | None = None,
    is_first_eval: np.ndarray | None = None,
    eval_days: np.ndarray | None = None,
    shift_day: int | None = None,
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any]:
    """Stress Test 2: Leave one entire calibration day out at a time and apply insufficiency rules."""
    pol = policy if policy is not None else make_threshold_policy()
    cal_arr = np.asarray(cal_scores, dtype=np.float64).ravel()
    days_arr = np.asarray(cal_days, dtype=np.int64).ravel()
    if cal_arr.shape != days_arr.shape:
        raise ValueError(f"cal_scores shape {cal_arr.shape} != cal_days shape {days_arr.shape}")
    fit_arr = (
        np.asarray(fit_history_scores, dtype=np.float64).ravel()
        if fit_history_scores is not None
        else np.empty(0, dtype=np.float64)
    )

    day_cases: list[int | None] = [None] + sorted(int(d) for d in np.unique(days_arr).tolist())
    summary_rows: list[dict[str, Any]] = []
    blocked_frames: list[pd.DataFrame] = []
    runs_by_day: dict[str, dict[str, Any]] = {}
    base_alarm: np.ndarray | None = None

    for drop_day in day_cases:
        if drop_day is None:
            keep = np.ones(len(cal_arr), dtype=bool)
            day_key = "none"
        else:
            keep = days_arr != drop_day
            day_key = str(drop_day)

        cal_sub = cal_arr[keep]
        removed_finite_n = int(np.sum(np.isfinite(cal_arr[~keep])))
        hist_sub = np.concatenate([fit_arr, cal_sub]) if fit_arr.size else cal_sub

        s_res = replay_cycle_score_stream(
            machine=machine,
            config_id=config_id,
            cal_scores=cal_sub,
            init_history_scores=hist_sub,
            eval_scores=eval_scores,
            policy_spec=policy_spec,
            policy=pol,
            version_key=version_key,
            eval_scorable=eval_scorable,
            eval_cycle_idx=eval_cycle_idx,
            prior_valid_state=prior_valid_state,
        )
        if drop_day is None:
            base_alarm = np.asarray(s_res["alarm"], dtype=bool)

        row, blk_df = _build_stress_row(
            s_res,
            stress_name="leave_one_cal_day_out",
            y_eval=y_eval,
            event_ids_eval=event_ids_eval,
            is_first_eval=is_first_eval,
            eval_days=eval_days,
            shift_day=shift_day,
            ref_alarm=base_alarm,
            target_fp_per_1000=target_fp_per_1000,
        )
        row["left_out_day"] = day_key
        row["cal_n_removed_finite"] = removed_finite_n
        summary_rows.append(row)
        if not blk_df.empty:
            blk_df = blk_df.copy()
            blk_df["left_out_day"] = day_key
            blocked_frames.append(blk_df)
        runs_by_day[day_key] = s_res

    return {
        "summary": pd.DataFrame(summary_rows),
        "blocked_first_tires": pd.concat(blocked_frames, ignore_index=True) if blocked_frames else pd.DataFrame(),
        "runs_by_day": runs_by_day,
    }


def stress_inject_consecutive_high_scores(
    machine: str,
    config_id: str,
    cal_scores: np.ndarray,
    init_history_scores: np.ndarray,
    eval_scores: np.ndarray,
    policy_spec: ThresholdPolicySpec,
    *,
    policy: AdaptiveThresholdPolicy | None = None,
    eval_scorable: np.ndarray | None = None,
    eval_cycle_idx: np.ndarray | None = None,
    version_key: str | None = None,
    burst_lengths: Sequence[int] = (1, 5, 6),
    injected_score: float | None = None,
    inject_pos: int = 0,
    prior_valid_state: ThresholdState | None = None,
    quarantine_injected: bool | None = None,
    recovery_atol: float = 1.0e-9,
    y_eval: np.ndarray | None = None,
    event_ids_eval: np.ndarray | None = None,
    is_first_eval: np.ndarray | None = None,
    eval_days: np.ndarray | None = None,
    shift_day: int | None = None,
    target_fp_per_1000: float = 5.0,
) -> dict[str, Any]:
    """Stress Test 3: Inject 1, 5, 6 consecutive high scores into update stream and trace recovery.

    Artificial injected steps are strictly excluded from all real-cycle detection and FP counts.
    """
    pol = policy if policy is not None else make_threshold_policy()
    scores_arr = np.asarray(eval_scores, dtype=np.float64).ravel()
    n = int(scores_arr.size)
    sc_arr = (
        np.isfinite(scores_arr)
        if eval_scorable is None
        else (np.asarray(eval_scorable, dtype=bool).ravel() & np.isfinite(scores_arr))
    )
    cids = (
        np.arange(n, dtype=np.int64)
        if eval_cycle_idx is None
        else np.asarray(eval_cycle_idx, dtype=np.int64).ravel()
    )
    pos = max(0, min(int(inject_pos), n))

    # Run unperturbed baseline (burst=0) first.
    base_res = replay_cycle_score_stream(
        machine=machine,
        config_id=config_id,
        cal_scores=cal_scores,
        init_history_scores=init_history_scores,
        eval_scores=scores_arr,
        policy_spec=policy_spec,
        policy=pol,
        version_key=version_key,
        eval_scorable=sc_arr,
        eval_cycle_idx=cids,
        prior_valid_state=prior_valid_state,
    )
    base_thr = np.asarray(base_res["thresholds"], dtype=np.float64)
    base_alarm = np.asarray(base_res["alarm"], dtype=bool)
    h0_val = float(base_res["initial_h0"])
    if injected_score is None:
        inj_val = max(40.9, 5.0 * h0_val) if math.isfinite(h0_val) else 40.9
    else:
        inj_val = float(injected_score)

    burst_cases = [0] + [int(b) for b in burst_lengths if int(b) > 0]
    summary_rows: list[dict[str, Any]] = []
    timeline_frames: list[pd.DataFrame] = []
    blocked_frames: list[pd.DataFrame] = []
    runs_by_burst: dict[int, dict[str, Any]] = {}

    for burst_len in burst_cases:
        if burst_len == 0:
            s_res = base_res
        else:
            inj_scores = np.full(burst_len, inj_val, dtype=np.float64)
            inj_sc = np.ones(burst_len, dtype=bool)
            inj_cids = np.array([-100000 - j for j in range(burst_len)], dtype=np.int64)
            inj_mask_part = np.ones(burst_len, dtype=bool)

            comb_scores = np.concatenate([scores_arr[:pos], inj_scores, scores_arr[pos:]])
            comb_sc = np.concatenate([sc_arr[:pos], inj_sc, sc_arr[pos:]])
            comb_cids = np.concatenate([cids[:pos], inj_cids, cids[pos:]])
            comb_inj = np.concatenate([np.zeros(pos, dtype=bool), inj_mask_part, np.zeros(n - pos, dtype=bool)])

            if quarantine_injected is not None:
                q_ovr = np.empty(len(comb_scores), dtype=object)
                q_ovr[:] = None
                q_ovr[pos : pos + burst_len] = bool(quarantine_injected)
            else:
                q_ovr = None

            s_res = replay_cycle_score_stream(
                machine=machine,
                config_id=config_id,
                cal_scores=cal_scores,
                init_history_scores=init_history_scores,
                eval_scores=comb_scores,
                policy_spec=policy_spec,
                policy=pol,
                version_key=version_key,
                eval_scorable=comb_sc,
                eval_cycle_idx=comb_cids,
                prior_valid_state=prior_valid_state,
                quarantine_overrides=q_ovr,
                is_injected_mask=comb_inj,
            )

        tl = s_res["timeline"].copy()
        tl["burst_len"] = burst_len
        base_thr_aligned = np.full(len(tl), float("nan"), dtype=np.float64)
        real_mask = ~np.asarray(s_res["is_injected"], dtype=bool)
        base_thr_aligned[real_mask] = base_thr
        tl["baseline_threshold"] = base_thr_aligned
        timeline_frames.append(tl)

        inj_mask = np.asarray(s_res["is_injected"], dtype=bool)
        real_thr = np.asarray(s_res["thresholds"], dtype=np.float64)[real_mask]
        real_adm = np.asarray(s_res["admitted"], dtype=bool)[real_mask]
        inj_adm = int(np.sum(np.asarray(s_res["admitted"], dtype=bool)[inj_mask])) if burst_len > 0 else 0
        inj_quar = burst_len - inj_adm
        inj_win_real = np.asarray(s_res["injected_in_window_n"], dtype=np.int64)[real_mask]
        inj_win_all = np.asarray(s_res["injected_in_window_n"], dtype=np.int64)

        pre_thr = (
            float(base_thr[pos])
            if pos < n
            else float(pol.get_threshold(base_res["final_state"]).threshold)
        )
        post_thr = real_thr[pos:]
        fin_post = post_thr[np.isfinite(post_thr)]
        if fin_post.size:
            peak_thr = float(np.max(fin_post))
        else:
            peak_thr = float(pol.get_threshold(s_res["final_state"]).threshold)
        thr_jump = (peak_thr - pre_thr) if (math.isfinite(peak_thr) and math.isfinite(pre_thr)) else float("nan")

        # Recovery diagnostics over post-injection real cycles [pos:].
        if pos >= n or burst_len == 0:
            rec_ok = True
            rec_cycles: int | None = 0
            evict_ok = True
            evict_cycles: int | None = 0
            evict_admitted: int | None = 0
            rem_end = 0
        else:
            post_base = base_thr[pos:]
            both_nan = (~np.isfinite(post_thr)) & (~np.isfinite(post_base))
            both_fin = np.isfinite(post_thr) & np.isfinite(post_base)
            same_thr = both_nan | (both_fin & (np.abs(post_thr - post_base) <= float(recovery_atol)))
            diverged = ~same_thr
            if not np.any(diverged):
                rec_ok = True
                rec_cycles = 0
            else:
                last_div = int(np.flatnonzero(diverged)[-1])
                if last_div + 1 < len(post_thr):
                    rec_ok = True
                    rec_cycles = last_div + 1
                else:
                    rec_ok = False
                    rec_cycles = None

            post_win = inj_win_real[pos:]
            if inj_adm == 0:
                evict_ok = True
                evict_cycles = 0
                evict_admitted = 0
                rem_end = 0
            else:
                zero_pos = np.flatnonzero(post_win == 0)
                if zero_pos.size > 0:
                    first_zero = int(zero_pos[0])
                    evict_ok = True
                    evict_cycles = first_zero
                    evict_admitted = int(np.sum(real_adm[pos : pos + first_zero]))
                    rem_end = int(post_win[-1])
                else:
                    evict_ok = False
                    evict_cycles = None
                    evict_admitted = None
                    rem_end = int(post_win[-1]) if post_win.size else inj_adm

        row, blk_df = _build_stress_row(
            s_res,
            stress_name="inject_consecutive_high_scores",
            y_eval=y_eval,
            event_ids_eval=event_ids_eval,
            is_first_eval=is_first_eval,
            eval_days=eval_days,
            shift_day=shift_day,
            ref_alarm=base_alarm,
            target_fp_per_1000=target_fp_per_1000,
        )
        row.update(
            {
                "burst_len": burst_len,
                "inject_pos": pos,
                "injected_score": inj_val if burst_len > 0 else float("nan"),
                "admitted_injected_n": inj_adm,
                "quarantined_injected_n": inj_quar,
                "pre_inject_threshold": pre_thr,
                "peak_post_inject_threshold": peak_thr,
                "threshold_jump": thr_jump,
                "peak_injected_in_window_n": int(np.max(inj_win_all)) if inj_win_all.size else 0,
                "recovered_threshold_within_eval": rec_ok,
                "eval_cycles_to_threshold_recovery": rec_cycles,
                "full_eviction_within_eval": evict_ok,
                "eval_cycles_to_full_eviction": evict_cycles,
                "admitted_cycles_to_full_eviction": evict_admitted,
                "injected_remaining_at_end": rem_end,
            }
        )
        summary_rows.append(row)
        if not blk_df.empty:
            blk_df = blk_df.copy()
            blk_df["burst_len"] = burst_len
            blocked_frames.append(blk_df)
        runs_by_burst[burst_len] = s_res

    return {
        "summary": pd.DataFrame(summary_rows),
        "recovery_timelines": pd.concat(timeline_frames, ignore_index=True) if timeline_frames else pd.DataFrame(),
        "blocked_first_tires": pd.concat(blocked_frames, ignore_index=True) if blocked_frames else pd.DataFrame(),
        "runs_by_burst": runs_by_burst,
    }


# ---------------------------------------------------------------------------
# End-to-End E1 Integration Helpers on ReplayInputV2
# ---------------------------------------------------------------------------


def extract_cycle_score_arrays_for_e1(
    fit_input: ReplayInputV2,
    cal_input: ReplayInputV2,
    eval_input: ReplayInputV2,
    model: CausalScorerModel,
    config: RouteConfigSpec,
    cfg: Mapping[str, Any],
    *,
    with_fallback: bool = False,
    use_cal_only_init_history: bool = False,
    seed: int = 42,
    fold_id: int = 0,
) -> dict[str, Any]:
    """Run causal fit/score/cal via run_online_replay_v2(T0) and extract cycle arrays for E1 stress tests."""
    pol = make_threshold_policy(cfg)
    t0_spec = pol.list_policies()[0]
    base_res = run_online_replay_v2(
        fit_input,
        cal_input,
        eval_input,
        model,
        config,
        cfg,
        threshold_policy=pol,
        threshold_spec=t0_spec,
        with_fallback=with_fallback,
        seed=seed,
        fold_id=fold_id,
    )
    fit_res = base_res["fit_result"]
    cal_state = base_res["calibration"]
    fit_sc = model.score(fit_input, fit_res)
    cal_sc = model.score(cal_input, fit_res)
    tr_max = compute_whole_cycle_max_scores_v2(fit_sc, fit_input, cal_state.branch_scales)
    cal_max = compute_whole_cycle_max_scores_v2(cal_sc, cal_input, cal_state.branch_scales)
    init_hist = (
        cal_max[np.isfinite(cal_max)]
        if use_cal_only_init_history
        else np.concatenate([tr_max[np.isfinite(tr_max)], cal_max[np.isfinite(cal_max)]])
    )
    dec: CycleDecisionV2 = base_res["decisions"]
    return {
        "machine": eval_input.machine,
        "config_id": config.config_id,
        "version_key": cal_state.version_key,
        "fit_history_scores": None if use_cal_only_init_history else tr_max,
        "cal_scores": cal_max,
        "cal_days": cal_input.cycles["day"].to_numpy(dtype=np.int64),
        "init_history_scores": init_hist,
        "eval_scores": dec.max_score.astype(np.float64),
        "eval_scorable": dec.scorable.astype(bool),
        "eval_cycle_idx": dec.cycle_idx.astype(np.int64),
        "eval_days": eval_input.cycles["day"].to_numpy(dtype=np.int64),
        "base_replay_t0": base_res,
    }


def run_e1_replay_suite(
    fit_input: ReplayInputV2,
    cal_input: ReplayInputV2,
    eval_input: ReplayInputV2,
    cfg: Mapping[str, Any],
    *,
    model: CausalScorerModel | None = None,
    config: RouteConfigSpec | None = None,
    threshold_cfg: Mapping[str, Any] | None = None,
    policy_specs: Sequence[ThresholdPolicySpec] | None = None,
    with_fallback: bool = False,
    use_cal_only_init_history: bool = False,
    include_stress_tests: bool = True,
    seed: int = 42,
    fold_id: int = 0,
    prior_threshold_state_by_policy: Mapping[str, ThresholdState] | None = None,
    y_eval: np.ndarray | None = None,
    event_ids_eval: np.ndarray | None = None,
    is_first_eval: np.ndarray | None = None,
    shift_day: int | None = None,
) -> dict[str, Any]:
    """Execute complete E1 replay (T0, T1, T2_w200, T2_w50, T2_w100) plus all 3 stress tests.

    Labels (`y_eval`, `event_ids_eval`, `is_first_eval`) are optional and are inspected ONLY
    after all online replay runs and stress-test predictions are frozen.
    """
    use_tcfg = load_threshold_v2_config() if threshold_cfg is None else _deep_merge_dicts(DEFAULT_THRESHOLD_V2_CONFIG, threshold_cfg)
    pol = make_threshold_policy(use_tcfg)
    specs = list(policy_specs) if policy_specs is not None else pol.list_policies()

    use_model = model if model is not None else RealTimeRouteAModel(include_fresh_control=False, include_r30_control=False)
    use_config = config if config is not None else use_model.list_configs()[0]

    extracted = extract_cycle_score_arrays_for_e1(
        fit_input,
        cal_input,
        eval_input,
        use_model,
        use_config,
        cfg,
        with_fallback=with_fallback,
        use_cal_only_init_history=use_cal_only_init_history,
        seed=seed,
        fold_id=fold_id,
    )
    init_hist_arg = extracted["init_history_scores"] if use_cal_only_init_history else None
    target_fp = float(cfg.get("calibration", {}).get("target_fp_per_1000", 5.0))

    replay_results: dict[str, dict[str, Any]] = {}
    timeline_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    blocked_frames: list[pd.DataFrame] = []
    t0_alarm_ref: np.ndarray | None = None

    for sp in specs:
        prior_st = (
            prior_threshold_state_by_policy.get(sp.policy_id)
            if prior_threshold_state_by_policy is not None
            else None
        )
        r_out = run_online_replay_v2(
            fit_input,
            cal_input,
            eval_input,
            use_model,
            use_config,
            cfg,
            threshold_policy=pol,
            threshold_spec=sp,
            with_fallback=with_fallback,
            seed=seed,
            fold_id=fold_id,
            prior_threshold_state=prior_st,
            init_history_scores=init_hist_arg,
        )
        replay_results[sp.policy_id] = r_out
        tl_df = r_out["threshold_timeline"].copy()
        timeline_frames.append(tl_df)

        dec: CycleDecisionV2 = r_out["decisions"]
        if sp.mode == "fixed_h0" and t0_alarm_ref is None:
            t0_alarm_ref = dec.alarm.astype(bool)

        t_state: ThresholdState = r_out["threshold_state"]
        h0_arr = np.full(eval_input.n_cycles, float(t_state.h0_threshold), dtype=np.float64)
        thr_arr = dec.thresholds.astype(np.float64)
        blk_h = dec.scorable & np.isfinite(dec.max_score) & np.isfinite(h0_arr) & (dec.max_score > h0_arr) & (~dec.alarm)

        if y_eval is not None and event_ids_eval is not None and is_first_eval is not None:
            stream_proxy = {
                "machine": eval_input.machine,
                "config_id": use_config.config_id,
                "policy_id": sp.policy_id,
                "initial_h0": float(t_state.h0_threshold),
                "initial_h0_status": t_state.h0_status,
                "initial_h0_cal_n": int(t_state.h0_cal_n),
                "initial_h0_rank_sufficient": bool(t_state.h0_rank_sufficient),
                "cycle_idx": dec.cycle_idx,
                "scores": dec.max_score,
                "scorable": dec.scorable,
                "alarm": dec.alarm,
                "thresholds": thr_arr,
                "h0_thresholds": h0_arr,
                "blocked_by_raised_h": blk_h,
                "is_injected": np.zeros(eval_input.n_cycles, dtype=bool),
                "timeline": tl_df,
            }
            ev = evaluate_threshold_stream_metrics(
                stream_proxy,
                y_eval,
                event_ids_eval,
                is_first_eval,
                eval_days=extracted["eval_days"],
                shift_day=shift_day,
                ref_t0_alarm=t0_alarm_ref,
                target_fp_per_1000=target_fp,
            )
            metric_rows.append(ev["metrics"])
            if not ev["blocked_first_tires"].empty:
                blocked_frames.append(ev["blocked_first_tires"])

    stress_out: dict[str, Any] = {}
    if include_stress_tests:
        scfg = use_tcfg["stress_tests"]
        stress_specs = [
            sp for sp in specs
            if sp.policy_id in ("T0_fixed_h0", "T1_rolling_all_w200", "T2_quarantine_w200")
        ]
        if not stress_specs:
            stress_specs = specs[:1]

        inj_score_default = (
            float(scfg["inject_score_temp_c"])
            if use_config.route == "A"
            else None
        )
        top_k_frames: list[pd.DataFrame] = []
        lodo_frames: list[pd.DataFrame] = []
        inj_frames: list[pd.DataFrame] = []
        inj_tl_frames: list[pd.DataFrame] = []

        for sp in stress_specs:
            tk = stress_remove_top_cal_scores(
                extracted["machine"],
                extracted["config_id"],
                extracted["cal_scores"],
                extracted["eval_scores"],
                sp,
                policy=pol,
                fit_history_scores=extracted["fit_history_scores"],
                eval_scorable=extracted["eval_scorable"],
                eval_cycle_idx=extracted["eval_cycle_idx"],
                version_key=extracted["version_key"],
                remove_top_k=scfg["remove_top_k"],
                y_eval=y_eval,
                event_ids_eval=event_ids_eval,
                is_first_eval=is_first_eval,
                eval_days=extracted["eval_days"],
                shift_day=shift_day,
                target_fp_per_1000=target_fp,
            )
            top_k_frames.append(tk["summary"])

            lo = stress_leave_one_cal_day_out(
                extracted["machine"],
                extracted["config_id"],
                extracted["cal_scores"],
                extracted["cal_days"],
                extracted["eval_scores"],
                sp,
                policy=pol,
                fit_history_scores=extracted["fit_history_scores"],
                eval_scorable=extracted["eval_scorable"],
                eval_cycle_idx=extracted["eval_cycle_idx"],
                version_key=extracted["version_key"],
                y_eval=y_eval,
                event_ids_eval=event_ids_eval,
                is_first_eval=is_first_eval,
                eval_days=extracted["eval_days"],
                shift_day=shift_day,
                target_fp_per_1000=target_fp,
            )
            lodo_frames.append(lo["summary"])

            inj = stress_inject_consecutive_high_scores(
                extracted["machine"],
                extracted["config_id"],
                extracted["cal_scores"],
                extracted["init_history_scores"],
                extracted["eval_scores"],
                sp,
                policy=pol,
                eval_scorable=extracted["eval_scorable"],
                eval_cycle_idx=extracted["eval_cycle_idx"],
                version_key=extracted["version_key"],
                burst_lengths=scfg["inject_burst_lengths"],
                injected_score=inj_score_default,
                inject_pos=int(scfg["inject_position"]),
                recovery_atol=float(scfg["recovery_atol"]),
                y_eval=y_eval,
                event_ids_eval=event_ids_eval,
                is_first_eval=is_first_eval,
                eval_days=extracted["eval_days"],
                shift_day=shift_day,
                target_fp_per_1000=target_fp,
            )
            inj_frames.append(inj["summary"])
            inj_tl_frames.append(inj["recovery_timelines"])

        stress_out = {
            "remove_top_cal_scores": pd.concat(top_k_frames, ignore_index=True) if top_k_frames else pd.DataFrame(),
            "leave_one_cal_day_out": pd.concat(lodo_frames, ignore_index=True) if lodo_frames else pd.DataFrame(),
            "inject_consecutive_high_scores": pd.concat(inj_frames, ignore_index=True) if inj_frames else pd.DataFrame(),
            "inject_recovery_timelines": pd.concat(inj_tl_frames, ignore_index=True) if inj_tl_frames else pd.DataFrame(),
        }

    return {
        "machine": eval_input.machine,
        "config_id": use_config.config_id,
        "replay_results": replay_results,
        "threshold_timelines": pd.concat(timeline_frames, ignore_index=True) if timeline_frames else pd.DataFrame(),
        "metrics": pd.DataFrame(metric_rows),
        "blocked_first_tires": pd.concat(blocked_frames, ignore_index=True) if blocked_frames else pd.DataFrame(),
        "stress_tests": stress_out,
    }


__all__ = [
    "DEFAULT_THRESHOLD_V2_CONFIG",
    "VALID_POLICY_MODES",
    "E1ThresholdPolicy",
    "assign_leak_events_from_starts",
    "build_e1_policy_specs",
    "calibrate_h0_order_stat",
    "evaluate_threshold_stream_metrics",
    "extract_cycle_score_arrays_for_e1",
    "load_threshold_v2_config",
    "make_t0_policy_spec",
    "make_t1_policy_spec",
    "make_t2_policy_spec",
    "make_threshold_policy",
    "pool_e1_machine_metrics",
    "replay_cycle_score_stream",
    "reproduce_v1_threshold_diagnostic",
    "run_e1_replay_suite",
    "stress_inject_consecutive_high_scores",
    "stress_leave_one_cal_day_out",
    "stress_remove_top_cal_scores",
    "summarize_blocked_first_tires",
]
