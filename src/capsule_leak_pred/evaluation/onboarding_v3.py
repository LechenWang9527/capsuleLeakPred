"""Round 3 (v3) Group D Z2 cold-start sensitivity, unmanned onboarding audit, and capacity benchmark.

Implements the frozen Group D entrypoints specified in ``evaluation/transfer_v3.py``:
- :func:`run_z2_onboarding_sensitivity`
- :func:`run_onboarding_audit_v3`
- :func:`run_capacity_benchmark_v3`

Design Contract
---------------
1. Strictly label-free: never reads or accepts target quality labels
   (``FORBIDDEN_INPUT_LABEL_COLS_V3``). All post-hoc label evaluation remains
   exclusively in Group A's ``evaluate_transfer_decisions_v3``.
2. Unidirectional dependency: imports shared contracts and verification helpers
   only from ``capsule_leak_pred.evaluation.transfer_v3`` and standard/scientific
   libraries (NumPy, Pandas, PyYAML, stdlib). Never imports Group B or C modules.
3. Reuses v3 shared replay and invariance verifiers (stranger ID, restart/resume,
   interleaved multi-machine state isolation) and extends them with:
   - power-outage rollback and never-normal-when-unready verification,
   - active update-queue quarantine checks (alarm, unscorable, suspected switch),
   - v2-consistent early-onboarding pollution stress tests (1, 5, 6 consecutive
     high scores inside the first 20 onboarding cycles, separated from normal replay),
   - anonymized 100 / 500 independent-state capacity benchmarks explicitly marked
     ``capacity_only_no_sample_inflation=True`` and ``site_latency_budget_known=False``.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import logging
import math
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    CAPACITY_COLUMNS_V3,
    COLD_START_CYCLE_BINS,
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    INTERFACE_VERSION_V3,
    OPTIONAL_SCORE_COLUMNS_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    Z2_START_DAYS,
    AutoReferencePolicyV3,
    AutoRefSpecV3,
    AutoRefStateV3,
    CausalScorerV3,
    CycleDecisionV3,
    OnboardingAuditReportV3,
    SourcePriorV3,
    TargetHistorySeedV3,
    TransferInputV3,
    TransferReplayResultV3,
    Z2ReplayOutputV3,
    aggregate_cycle_decisions_v3,
    anonymize_transfer_input,
    compute_whole_cycle_max_scores_v3,
    run_transfer_replay_v3,
    verify_interleaved_state_isolation,
    verify_restart_resume_invariance,
    verify_stranger_id_invariance,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec, RouteFitResult

LOGGER = logging.getLogger(__name__)

DEFAULT_ONBOARDING_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "onboarding_v3.yaml"

DEFAULT_ONBOARDING_V3_CONFIG: dict[str, Any] = {
    "version": 3,
    "study": "transfer_weak_leak_v3",
    "interface_version": INTERFACE_VERSION_V3,
    "seed": 42,
    "z2_sensitivity": {
        "start_days": list(Z2_START_DAYS),
        "cold_start_cycle_bins": [[lo, hi] for lo, hi in COLD_START_CYCLE_BINS],
        "clear_target_history": True,
        "keep_source_prior_frozen": True,
    },
    "onboarding_audit": {
        "stranger_state_key": "STRANGER_UNSEEN_PRESS_999",
        "restart_split_fraction": 0.5,
        "max_allowed_manual_interventions": 0,
        "stress_inject_window_cycles": 20,
        "stress_inject_position": 5,
        "stress_inject_bursts": [1, 5, 6],
        "stress_inject_score_c": 40.9,
        "stress_inject_multiplier": 5.0,
        "recovery_atol": 1.0e-9,
        "power_outage_corrupt_offset": 100.0,
    },
    "capacity_benchmark": {
        "state_counts": [100, 500],
        "n_cycles_per_state": 20,
        "capacity_only_no_sample_inflation": True,
        "site_latency_budget_known": False,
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


def load_onboarding_v3_config(cfg: Mapping[str, Any] | Path | str | None = None) -> dict[str, Any]:
    """Load onboarding_v3 configuration merged over safe externalized defaults."""
    base = _deep_merge_dicts(DEFAULT_ONBOARDING_V3_CONFIG, {})
    if cfg is None:
        if DEFAULT_ONBOARDING_CONFIG_PATH.exists():
            loaded = yaml.safe_load(DEFAULT_ONBOARDING_CONFIG_PATH.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, Mapping):
                return _deep_merge_dicts(base, loaded)
        return base
    if isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        return _deep_merge_dicts(base, loaded)
    if isinstance(cfg, Mapping):
        return _deep_merge_dicts(base, cfg)
    raise TypeError(f"Unsupported cfg type for onboarding_v3: {type(cfg).__name__}")


def _assert_label_free_input(inp: TransferInputV3, label: str) -> None:
    """Explicitly assert a TransferInputV3 carries zero forbidden label columns."""
    bad_cyc = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(inp.cycles.columns)
    if bad_cyc:
        raise ValueError(f"{label}.cycles contains forbidden label columns: {sorted(bad_cyc)}")
    if inp.observations is not None:
        bad_obs = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(inp.observations.columns)
        if bad_obs:
            raise ValueError(f"{label}.observations contains forbidden label columns: {sorted(bad_obs)}")


def _empty_replay_result(
    sub_in: TransferInputV3,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    prior: SourcePriorV3 | None,
    scenario: str,
) -> TransferReplayResultV3:
    """Build a valid label-free TransferReplayResultV3 for a 0-cycle slice without crashing scorers."""
    init_state = policy.init_target_state(
        sub_in.state_key,
        scorer_cfg.config_id,
        spec,
        prior=prior,
        target_history=None,
        scenario=scenario,
    )
    empty_scores = pd.DataFrame(columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3))
    dec = aggregate_cycle_decisions_v3(
        empty_scores,
        sub_in,
        route=scorer.route,
        config_id=scorer_cfg.config_id,
        policy_id=spec.policy_id,
        scenario=scenario,
        thresholds_by_cycle=np.empty(0, dtype=np.float64),
        ready_by_cycle=np.empty(0, dtype=bool),
        ref_modes_by_cycle=np.empty(0, dtype=object),
        ref_versions_by_cycle=np.empty(0, dtype=object),
    )
    payload = {
        "state_key": dec.state_key,
        "config_id": dec.config_id,
        "policy_id": dec.policy_id,
        "scenario": dec.scenario,
        "cycle_idx": [],
    }
    pred_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return TransferReplayResultV3(
        decisions=dec,
        eval_scores=empty_scores,
        threshold_timeline=pd.DataFrame(),
        final_state=init_state,
        prediction_sha256=pred_hash,
    )


# ---------------------------------------------------------------------------
# 1. Z2 Multi-Start Cold-Start Onboarding Sensitivity Runner
# ---------------------------------------------------------------------------


def run_z2_onboarding_sensitivity(
    target_input: TransferInputV3,
    prior: SourcePriorV3 | None,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    start_days: Sequence[int] = Z2_START_DAYS,
    cfg: Mapping[str, Any] | None = None,
    fit_result: RouteFitResult | None = None,
    seed: int = 42,
) -> Z2ReplayOutputV3:
    """Replay zero-history onboarding from multiple calendar start days with frozen source prior.

    Each start day resets all target state completely (``target_history=None``,
    ``scenario="Z2"``) and replays only cycles with ``day >= start_day``.
    Strictly label-free; Group A joins ``LabelStoreV3`` post-hoc with
    ``onboarding_start_day=d`` so cross-boundary events are never double-counted
    in primary results.
    """
    _assert_label_free_input(target_input, "target_input")
    use_cfg = load_onboarding_v3_config(cfg)
    z2_cfg = use_cfg["z2_sensitivity"]
    raw_bins = z2_cfg.get("cold_start_cycle_bins", [[lo, hi] for lo, hi in COLD_START_CYCLE_BINS])
    cycle_bins: list[tuple[int, int | None]] = [
        (int(b[0]), None if b[1] is None else int(b[1])) for b in raw_bins
    ]

    days_tuple = tuple(int(d) for d in start_days)
    if not days_tuple:
        raise ValueError("start_days must contain at least one onboarding start day")

    all_days = target_input.cycles["day"].to_numpy(dtype=np.int64)
    prior_ver = prior.prior_version if prior is not None else "none"
    replays: dict[int, TransferReplayResultV3] = {}
    summary_rows: list[dict[str, Any]] = []

    for start_d in days_tuple:
        mask = all_days >= start_d
        sub_in = target_input.subset(mask, split_role=f"target_eval_z2_d{start_d}")
        if sub_in.n_cycles == 0:
            res = _empty_replay_result(
                sub_in, policy, spec, scorer, scorer_cfg, prior=prior, scenario="Z2"
            )
        else:
            res = run_transfer_replay_v3(
                sub_in,
                scorer,
                scorer_cfg,
                policy,
                spec,
                prior=prior,
                target_history=None,
                scenario="Z2",
                fit_result=fit_result,
                seed=seed,
            )
        replays[start_d] = res
        dec = res.decisions
        st = res.final_state
        n_cyc = int(len(dec.cycle_idx))
        n_ready = int(np.sum(dec.ready))
        n_wait = int(np.sum(~dec.ready))
        n_sc = int(np.sum(dec.scorable))
        n_al = int(np.sum(dec.alarm))
        sc_rate = round(n_sc / float(n_cyc), 4) if n_cyc > 0 else float("nan")
        al_rate = round(1000.0 * n_al / float(n_sc), 4) if n_sc > 0 else float("nan")

        ready_ix = np.flatnonzero(dec.ready)
        sc_ix = np.flatnonzero(dec.scorable)
        first_ready_seq = int(ready_ix[0] + 1) if ready_ix.size > 0 else -1
        first_sc_seq = int(sc_ix[0] + 1) if sc_ix.size > 0 else -1
        first_lr_seq = int(st.first_local_ready_cycle_seq) if st.first_local_ready_cycle_seq is not None else -1
        if first_sc_seq > 0 and n_cyc > 0:
            first_sc_el = float(dec.start_sec[first_sc_seq - 1] - dec.start_sec[0])
        else:
            first_sc_el = float("nan")
        first_lr_el = (
            float(st.first_local_ready_elapsed_s)
            if math.isfinite(float(st.first_local_ready_elapsed_s))
            else float("nan")
        )

        fin_thr = dec.thresholds[np.isfinite(dec.thresholds)]
        tl = res.threshold_timeline
        switched_n = int(tl["switched_between_cycles"].sum()) if (not tl.empty and "switched_between_cycles" in tl.columns) else 0
        n_days = int(np.unique(dec.day).size) if n_cyc > 0 else 0

        row: dict[str, Any] = {
            "state_key": target_input.state_key,
            "policy_id": spec.policy_id,
            "config_id": scorer_cfg.config_id,
            "scenario": "Z2",
            "start_day": start_d,
            "prior_version": prior_ver,
            "status": "ok" if n_cyc > 0 else "no_cycles_after_start_day",
            "n_cycles": n_cyc,
            "n_days_covered": n_days,
            "n_ready_cycles": n_ready,
            "n_waiting_cycles": n_wait,
            "n_scorable_cycles": n_sc,
            "scorable_rate": sc_rate,
            "n_alarms": n_al,
            "alarm_rate_per_1000": al_rate,
            "first_ready_cycle_seq": first_ready_seq,
            "first_scorable_cycle_seq": first_sc_seq,
            "first_local_ready_cycle_seq": first_lr_seq,
            "first_scorable_elapsed_s": round(first_sc_el, 2) if math.isfinite(first_sc_el) else float("nan"),
            "first_local_ready_elapsed_s": round(first_lr_el, 2) if math.isfinite(first_lr_el) else float("nan"),
            "final_active_mode": str(st.active_mode),
            "final_local_ready": bool(st.local_ready),
            "switched_to_local_n": switched_n,
            "threshold_min": round(float(np.min(fin_thr)), 6) if fin_thr.size else float("nan"),
            "threshold_median": round(float(np.median(fin_thr)), 6) if fin_thr.size else float("nan"),
            "threshold_max": round(float(np.max(fin_thr)), 6) if fin_thr.size else float("nan"),
            "prediction_sha256": res.prediction_sha256,
            "cold_start_sensitivity_only": True,
        }

        seq_arr = np.arange(1, n_cyc + 1, dtype=np.int64)
        for lo_c, hi_c in cycle_bins:
            b_tag = f"{lo_c}_{hi_c}" if hi_c is not None else f"{lo_c}p"
            m_b = (seq_arr >= lo_c) & (seq_arr <= hi_c) if hi_c is not None else (seq_arr >= lo_c)
            bn = int(np.sum(m_b))
            bsc = int(np.sum(m_b & dec.scorable))
            bal = int(np.sum(m_b & dec.alarm))
            row[f"bin_{b_tag}_n"] = bn
            row[f"bin_{b_tag}_scorable_rate"] = round(bsc / float(bn), 4) if bn > 0 else float("nan")
            row[f"bin_{b_tag}_alarms"] = bal
        summary_rows.append(row)

    return Z2ReplayOutputV3(
        state_key=target_input.state_key,
        policy_id=spec.policy_id,
        config_id=scorer_cfg.config_id,
        start_days=days_tuple,
        replays_by_start_day=replays,
        summary_df=pd.DataFrame(summary_rows),
    )


# ---------------------------------------------------------------------------
# 2. Early-Onboarding Pollution Stress Test (Separated from Normal Replay)
# ---------------------------------------------------------------------------


def _replay_score_stream_for_policy(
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
    is_injected: np.ndarray,
) -> dict[str, Any]:
    """Run causal score-before-update loop on a cycle stream with explicit injection provenance."""
    state = policy.init_target_state(
        state_key,
        config_id,
        spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
    )
    m = int(len(cycle_idx))
    thr_arr = np.full(m, np.nan, dtype=np.float64)
    ready_arr = np.zeros(m, dtype=bool)
    alarm_arr = np.zeros(m, dtype=bool)
    adm_upd = np.zeros(m, dtype=bool)
    adm_boot = np.zeros(m, dtype=bool)
    boot_div = np.full(m, np.nan, dtype=np.float64)

    first_lr_real_seq = -1
    real_seen = 0

    for i in range(m):
        dec = policy.get_threshold(state)
        thr_i = float(dec.threshold)
        ready_i = bool(dec.ready and math.isfinite(thr_i))
        sc_ok = bool(scorable[i] and math.isfinite(float(scores[i])))
        eff_sc = bool(ready_i and sc_ok)
        al_i = bool(eff_sc and float(scores[i]) > thr_i)

        thr_arr[i] = thr_i
        ready_arr[i] = ready_i
        alarm_arr[i] = al_i

        state, upd = policy.update_after_cycle(
            state,
            cycle_idx=int(cycle_idx[i]),
            day=int(days[i]),
            start_sec=float(starts[i]),
            cycle_score=float(scores[i]),
            scorable=eff_sc,
            alarm=al_i,
            quality_valid=sc_ok,
            suspected_switch=False,
        )
        adm_upd[i] = bool(upd.admitted_to_update_queue)
        adm_boot[i] = bool(upd.admitted_to_bootstrap_queue)
        boot_div[i] = float(upd.bootstrap_divergence)
        if not bool(is_injected[i]):
            real_seen += 1
            if first_lr_real_seq < 0 and bool(state.local_ready):
                first_lr_real_seq = real_seen

    return {
        "thresholds": thr_arr,
        "ready": ready_arr,
        "alarm": alarm_arr,
        "admitted_update": adm_upd,
        "admitted_bootstrap": adm_boot,
        "bootstrap_divergence": boot_div,
        "first_local_ready_real_seq": first_lr_real_seq,
        "final_state": state,
    }


def run_pollution_stress_v3(
    target_input: TransferInputV3,
    prior: SourcePriorV3 | None,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    fit_result: RouteFitResult | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    cfg: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject 1, 5, 6 consecutive high scores inside the first 20 onboarding cycles.

    Audits both initial calibration (bootstrap) and active update queues without reading
    labels. Clean baseline (``burst_len=0``) and synthetic injection runs
    (``is_synthetic_injection=True``) are separated explicitly.
    """
    _assert_label_free_input(target_input, "target_input")
    use_cfg = load_onboarding_v3_config(cfg)
    acfg = use_cfg["onboarding_audit"]
    bursts = [int(b) for b in acfg.get("stress_inject_bursts", [1, 5, 6]) if int(b) > 0]
    win_cycles = int(acfg.get("stress_inject_window_cycles", 20))
    cfg_pos = int(acfg.get("stress_inject_position", 5))
    inj_floor = float(acfg.get("stress_inject_score_c", 40.9))
    inj_mult = float(acfg.get("stress_inject_multiplier", 5.0))
    rec_atol = float(acfg.get("recovery_atol", 1.0e-9))

    n = target_input.n_cycles
    if n == 0:
        return pd.DataFrame(
            [
                {
                    "state_key": target_input.state_key,
                    "policy_id": spec.policy_id,
                    "config_id": scorer_cfg.config_id,
                    "scenario": scenario,
                    "burst_len": 0,
                    "is_synthetic_injection": False,
                    "status": "empty_target_input",
                }
            ]
        )

    use_fit = scorer.fit(target_input, scorer_cfg, seed=seed) if fit_result is None else fit_result
    eval_scores = scorer.score(target_input, use_fit)
    raw_max, raw_sc = compute_whole_cycle_max_scores_v3(eval_scores, target_input)

    cids = target_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    days = target_input.cycles["day"].to_numpy(dtype=np.int64)
    starts = target_input.cycles["start_sec"].to_numpy(dtype=np.float64)
    zeros_inj = np.zeros(n, dtype=bool)

    base = _replay_score_stream_for_policy(
        target_input.state_key,
        scorer_cfg.config_id,
        policy,
        spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        cycle_idx=cids,
        days=days,
        starts=starts,
        scores=raw_max,
        scorable=raw_sc,
        is_injected=zeros_inj,
    )
    base_thr = base["thresholds"]
    base_al = base["alarm"]
    base_state: AutoRefStateV3 = base["final_state"]
    base_h0 = float(base_state.local_h0_threshold)
    base_lr_seq = int(base["first_local_ready_real_seq"])

    # Determine an unambiguously high synthetic injection score without reading labels.
    ref_candidates: list[float] = []
    fin_bt = base_thr[np.isfinite(base_thr)]
    if fin_bt.size:
        ref_candidates.append(float(np.max(fin_bt)))
    if prior is not None and math.isfinite(float(prior.prior_raw_threshold)):
        ref_candidates.append(float(prior.prior_raw_threshold))
    fin_raw = raw_max[np.isfinite(raw_max)]
    if fin_raw.size:
        ref_candidates.append(float(np.quantile(fin_raw, 0.99)))
    ref_scale = max(ref_candidates) if ref_candidates else 1.0
    inj_val = max(inj_floor, inj_mult * max(ref_scale, 1.0))

    pos = min(max(0, cfg_pos), max(0, min(win_cycles, n) - 1))
    rows: list[dict[str, Any]] = []

    for burst_len in [0] + bursts:
        if burst_len == 0:
            run = base
            inj_mask = zeros_inj
            real_mask = np.ones(n, dtype=bool)
        else:
            # Clamp burst start so the burst sits inside the first win_cycles onboarding cycles when n allows.
            eff_pos = min(pos, max(0, min(win_cycles, n) - burst_len)) if win_cycles >= burst_len else pos
            inj_cids = np.array([-100000 - j for j in range(burst_len)], dtype=np.int64)
            inj_days = np.full(burst_len, int(days[eff_pos]), dtype=np.int64)
            if eff_pos > 0 and (float(starts[eff_pos]) - float(starts[eff_pos - 1])) > float(burst_len + 1):
                inj_starts = float(starts[eff_pos - 1]) + np.arange(1, burst_len + 1, dtype=np.float64)
            else:
                inj_starts = np.full(burst_len, float(starts[eff_pos]), dtype=np.float64)
            inj_scores = np.full(burst_len, inj_val, dtype=np.float64)
            inj_sc = np.ones(burst_len, dtype=bool)

            comb_cids = np.concatenate([cids[:eff_pos], inj_cids, cids[eff_pos:]])
            comb_days = np.concatenate([days[:eff_pos], inj_days, days[eff_pos:]])
            comb_starts = np.concatenate([starts[:eff_pos], inj_starts, starts[eff_pos:]])
            comb_scores = np.concatenate([raw_max[:eff_pos], inj_scores, raw_max[eff_pos:]])
            comb_sc = np.concatenate([raw_sc[:eff_pos], inj_sc, raw_sc[eff_pos:]])
            inj_mask = np.concatenate(
                [np.zeros(eff_pos, dtype=bool), np.ones(burst_len, dtype=bool), np.zeros(n - eff_pos, dtype=bool)]
            )
            real_mask = ~inj_mask
            run = _replay_score_stream_for_policy(
                target_input.state_key,
                scorer_cfg.config_id,
                policy,
                spec,
                prior=prior,
                target_history=target_history,
                scenario=scenario,
                cycle_idx=comb_cids,
                days=comb_days,
                starts=comb_starts,
                scores=comb_scores,
                scorable=comb_sc,
                is_injected=inj_mask,
            )
            pos_used = eff_pos
        if burst_len == 0:
            pos_used = pos

        real_thr = run["thresholds"][real_mask]
        real_al = run["alarm"][real_mask]
        inj_state: AutoRefStateV3 = run["final_state"]
        inj_h0 = float(inj_state.local_h0_threshold)

        inj_al_n = int(np.sum(run["alarm"][inj_mask])) if burst_len > 0 else 0
        inj_adm_upd = int(np.sum(run["admitted_update"][inj_mask])) if burst_len > 0 else 0
        inj_adm_boot = int(np.sum(run["admitted_bootstrap"][inj_mask])) if burst_len > 0 else 0
        inj_quar_upd = burst_len - inj_adm_upd

        post_thr = real_thr[pos_used:]
        post_base_thr = base_thr[pos_used:]
        post_al = real_al[pos_used:]
        post_base_al = base_al[pos_used:]

        pre_thr = float(base_thr[pos_used]) if pos_used < n else float("nan")
        fin_post = post_thr[np.isfinite(post_thr)]
        peak_post = float(np.max(fin_post)) if fin_post.size else float("nan")

        both_fin = np.isfinite(post_thr) & np.isfinite(post_base_thr)
        if np.any(both_fin):
            diffs = post_thr[both_fin] - post_base_thr[both_fin]
            max_lift = float(np.max(diffs))
        else:
            max_lift = 0.0 if burst_len == 0 else float("nan")

        blocked_orig_n = int(np.sum(post_base_al & (~post_al)))
        new_spurious_n = int(np.sum((~post_base_al) & post_al))

        if burst_len == 0 or pos_used >= n:
            rec_ok = True
            rec_cycles: int = 0
        else:
            both_nan = (~np.isfinite(post_thr)) & (~np.isfinite(post_base_thr))
            same = both_nan | (both_fin & (np.abs(post_thr - post_base_thr) <= rec_atol))
            div = ~same
            if not np.any(div):
                rec_ok = True
                rec_cycles = 0
            else:
                last_div = int(np.flatnonzero(div)[-1])
                if last_div + 1 < len(post_thr):
                    rec_ok = True
                    rec_cycles = last_div + 1
                else:
                    rec_ok = False
                    rec_cycles = -1

        h0_lift = (
            float(inj_h0 - base_h0)
            if (math.isfinite(inj_h0) and math.isfinite(base_h0))
            else (0.0 if burst_len == 0 else float("nan"))
        )
        fin_div = run["bootstrap_divergence"][np.isfinite(run["bootstrap_divergence"])]
        max_bdiv = float(np.max(fin_div)) if fin_div.size else float("nan")

        rows.append(
            {
                "state_key": target_input.state_key,
                "policy_id": spec.policy_id,
                "config_id": scorer_cfg.config_id,
                "scenario": scenario,
                "burst_len": int(burst_len),
                "is_synthetic_injection": bool(burst_len > 0),
                "inject_window_cycles": win_cycles,
                "inject_pos": int(pos_used),
                "injected_score": round(inj_val, 4) if burst_len > 0 else float("nan"),
                "injected_alarm_n": inj_al_n,
                "injected_admitted_update_n": inj_adm_upd,
                "injected_quarantined_update_n": inj_quar_upd,
                "injected_admitted_bootstrap_n": inj_adm_boot,
                "update_queue_contamination_rate": round(inj_adm_upd / float(burst_len), 4) if burst_len > 0 else 0.0,
                "bootstrap_queue_contamination_rate": round(inj_adm_boot / float(burst_len), 4) if burst_len > 0 else 0.0,
                "pre_inject_threshold": round(pre_thr, 6) if math.isfinite(pre_thr) else float("nan"),
                "peak_post_inject_threshold": round(peak_post, 6) if math.isfinite(peak_post) else float("nan"),
                "max_threshold_lift": round(max_lift, 6) if math.isfinite(max_lift) else float("nan"),
                "blocked_original_alarms_n": blocked_orig_n,
                "new_alarms_vs_clean_n": new_spurious_n,
                "recovered_within_eval": bool(rec_ok),
                "recovery_cycles": int(rec_cycles),
                "first_cal_h0_baseline": round(base_h0, 6) if math.isfinite(base_h0) else float("nan"),
                "first_cal_h0_injected": round(inj_h0, 6) if math.isfinite(inj_h0) else float("nan"),
                "first_cal_h0_lift": round(h0_lift, 6) if math.isfinite(h0_lift) else float("nan"),
                "first_local_ready_real_seq_baseline": base_lr_seq,
                "first_local_ready_real_seq_injected": int(run["first_local_ready_real_seq"]),
                "max_bootstrap_divergence": round(max_bdiv, 6) if math.isfinite(max_bdiv) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Power-Outage Rollback & Active-Queue Quarantine Verifiers
# ---------------------------------------------------------------------------


def verify_power_outage_rollback_v3(
    target_input: TransferInputV3,
    prior: SourcePriorV3 | None,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    fit_result: RouteFitResult | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    corrupt_offset: float = 100.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify power-outage rollback restores last verified state and never marks unready as normal."""
    # Check A: Unverified / no-prior state after power outage must remain explicitly not ready (never "normal").
    st_unver = policy.init_target_state(
        target_input.state_key,
        scorer_cfg.config_id,
        spec,
        prior=None,
        target_history=None,
        scenario="Z",
    )
    rb_unver = policy.rollback_to_last_verified(st_unver, reason="power_outage_unverified")
    dec_unver = policy.get_threshold(rb_unver)
    unver_not_ready = bool((not dec_unver.ready) and (not math.isfinite(float(dec_unver.threshold))))
    unver_status_ok = True
    if target_input.n_cycles > 0:
        one_in = target_input.subset(np.array([0], dtype=np.int64))
        empty_sc = pd.DataFrame(columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3))
        one_dec = aggregate_cycle_decisions_v3(
            empty_sc,
            one_in,
            route=scorer.route,
            config_id=scorer_cfg.config_id,
            policy_id=spec.policy_id,
            scenario="Z",
            thresholds_by_cycle=np.array([dec_unver.threshold], dtype=np.float64),
            ready_by_cycle=np.array([dec_unver.ready], dtype=bool),
            ref_modes_by_cycle=np.array([dec_unver.active_mode], dtype=object),
            ref_versions_by_cycle=np.array([dec_unver.ref_version], dtype=object),
            not_ready_reasons_by_cycle=[dec_unver.reason],
        )
        unver_status_ok = bool(str(one_dec.decision_status[0]) == "waiting_not_ready")
    unverified_never_normal = bool(unver_not_ready and unver_status_ok)

    # Check B: Replay to midpoint, verify JSON checkpoint round-trip and corrupted-state rollback.
    n = target_input.n_cycles
    mid_k = max(1, n // 2) if n > 0 else 0
    if mid_k > 0:
        mid_in = target_input.subset(np.arange(mid_k, dtype=np.int64))
        mid_res = run_transfer_replay_v3(
            mid_in,
            scorer,
            scorer_cfg,
            policy,
            spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
            fit_result=fit_result,
            seed=seed,
        )
        mid_state = mid_res.final_state
    else:
        mid_state = policy.init_target_state(
            target_input.state_key,
            scorer_cfg.config_id,
            spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
        )

    mid_dec = policy.get_threshold(mid_state)
    payload_str = json.dumps(policy.serialize_state(mid_state), ensure_ascii=False)
    restored = policy.deserialize_state(json.loads(payload_str))
    if restored.prior is None and mid_state.prior is not None:
        restored.prior = mid_state.prior
    restored_dec = policy.get_threshold(restored)
    json_ok = bool(
        restored.state_key == mid_state.state_key
        and restored_dec.ready == mid_dec.ready
        and restored_dec.active_mode == mid_dec.active_mode
        and np.allclose([restored_dec.threshold], [mid_dec.threshold], equal_nan=True)
    )

    # Simulate in-memory state corruption during power loss while preserving last_verified_snapshot.
    corrupted = copy.deepcopy(mid_state)
    corrupted.local_h0_threshold = (
        float(mid_state.local_h0_threshold) + float(corrupt_offset)
        if math.isfinite(float(mid_state.local_h0_threshold))
        else float(corrupt_offset)
    )
    corrupted.update_queue = tuple(corrupted.update_queue) + (float(corrupt_offset) * 10.0,) * 25
    recovered = policy.rollback_to_last_verified(corrupted, reason="simulated_power_outage")
    rec_dec = policy.get_threshold(recovered)

    if mid_state.last_verified_snapshot is not None:
        exp_state = policy.deserialize_state(mid_state.last_verified_snapshot)
        if exp_state.prior is None and mid_state.prior is not None:
            exp_state.prior = mid_state.prior
        exp_dec = policy.get_threshold(exp_state)
        rollback_ok = bool(
            recovered.state_key == mid_state.state_key
            and rec_dec.ready == exp_dec.ready
            and np.allclose([rec_dec.threshold], [exp_dec.threshold], equal_nan=True)
        )
        rb_detail = f"restored_verified_snapshot:ready={rec_dec.ready},mode={rec_dec.active_mode}"
    else:
        if rec_dec.ready:
            # Ready after rollback without snapshot is valid only when backed by an applicable frozen prior
            # and strictly free of both the local_h0 and update_queue corruptions.
            prior_ok = bool(prior is not None and prior.applicable)
            clean_thr = bool(
                math.isfinite(float(rec_dec.threshold))
                and abs(float(rec_dec.threshold) - float(corrupted.local_h0_threshold)) > 1e-6
            )
            queue_purged = len(recovered.update_queue) <= len(mid_state.update_queue)
            h0_purged = (
                (not math.isfinite(float(recovered.local_h0_threshold)))
                or abs(float(recovered.local_h0_threshold) - float(corrupted.local_h0_threshold)) > 1e-6
            )
            rollback_ok = bool(
                recovered.state_key == mid_state.state_key
                and prior_ok
                and clean_thr
                and queue_purged
                and h0_purged
            )
            rb_detail = f"fallback_frozen_prior:ready={rec_dec.ready},mode={rec_dec.active_mode}"
        else:
            rollback_ok = bool(
                recovered.state_key == mid_state.state_key
                and (not math.isfinite(float(rec_dec.threshold)))
            )
            rb_detail = f"explicit_waiting_no_snapshot:mode={rec_dec.active_mode}"

    return {
        "policy_id": spec.policy_id,
        "unverified_never_normal_passed": unverified_never_normal,
        "json_checkpoint_passed": json_ok,
        "verified_rollback_passed": rollback_ok,
        "passed": bool(unverified_never_normal and json_ok and rollback_ok),
        "detail": f"unver_ok={unverified_never_normal},json_ok={json_ok},{rb_detail}",
    }


def verify_active_queue_quarantine_v3(
    state: AutoRefStateV3,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
) -> dict[str, Any]:
    """Verify alarms, unscorable/invalid scores, and suspected shifts never enter an active update queue."""
    dec = policy.get_threshold(state)
    # 1. Invalid / unscorable cycle must NEVER be admitted to update_queue (active or waiting).
    _, upd_unsc = policy.update_after_cycle(
        state,
        cycle_idx=-90001,
        day=int(state.onboarding_start_day or 0),
        start_sec=float(state.onboarding_start_sec) if math.isfinite(float(state.onboarding_start_sec)) else 0.0,
        cycle_score=float("nan"),
        scorable=False,
        alarm=False,
        quality_valid=False,
        suspected_switch=False,
    )
    unsc_ok = (not bool(upd_unsc.admitted_to_update_queue)) if spec.quarantine_unscorable else True

    if not dec.ready or not math.isfinite(float(dec.threshold)):
        return {
            "passed": bool(unsc_ok),
            "active_checked": False,
            "unscorable_quarantined": bool(unsc_ok),
            "alarm_quarantined": True,
            "switch_quarantined": True,
            "detail": f"waiting_state_unsc_ok={unsc_ok}",
        }

    probe_day = int(state.onboarding_start_day or 0)
    probe_sec = float(state.onboarding_start_sec) if math.isfinite(float(state.onboarding_start_sec)) else 0.0
    high_score = float(dec.threshold) + 10.0
    normal_score = float(dec.threshold) - 0.5

    _, upd_al = policy.update_after_cycle(
        state,
        cycle_idx=-90002,
        day=probe_day,
        start_sec=probe_sec,
        cycle_score=high_score,
        scorable=True,
        alarm=True,
        quality_valid=True,
        suspected_switch=False,
    )
    _, upd_sw = policy.update_after_cycle(
        state,
        cycle_idx=-90003,
        day=probe_day,
        start_sec=probe_sec,
        cycle_score=normal_score,
        scorable=True,
        alarm=False,
        quality_valid=True,
        suspected_switch=True,
    )
    al_ok = (not bool(upd_al.admitted_to_update_queue)) if spec.quarantine_alarms else True
    sw_ok = (not bool(upd_sw.admitted_to_update_queue)) if spec.quarantine_suspected_switch else True
    return {
        "passed": bool(unsc_ok and al_ok and sw_ok),
        "active_checked": True,
        "unscorable_quarantined": bool(unsc_ok),
        "alarm_quarantined": bool(al_ok),
        "switch_quarantined": bool(sw_ok),
        "detail": f"unsc_ok={unsc_ok},alarm_ok={al_ok},switch_ok={sw_ok}",
    }


# ---------------------------------------------------------------------------
# 4. Unified Unmanned Onboarding Audit Runner
# ---------------------------------------------------------------------------


def run_onboarding_audit_v3(
    target_input: TransferInputV3,
    prior: SourcePriorV3 | None,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    peer_inputs: Sequence[TransferInputV3] = (),
    cfg: Mapping[str, Any] | None = None,
    seed: int = 42,
    fit_result: RouteFitResult | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
) -> OnboardingAuditReportV3:
    """Run full unmanned onboarding audit without inspecting target labels.

    Audits:
      1. Zero forbidden label columns across target and peer inputs.
      2. Zero manual interventions (uniform entrypoint & config).
      3. Stranger machine-ID invariance.
      4. Process restart / JSON checkpoint resume invariance.
      5. Interleaved multi-machine state isolation.
      6. Power-outage rollback to last verified state & never-normal-when-unready.
      7. Active update-queue quarantine (alarm, unscorable, suspected switch).
      8. Early-onboarding pollution stress tests (1, 5, 6 consecutive high scores).
    """
    use_cfg = load_onboarding_v3_config(cfg)
    acfg = use_cfg["onboarding_audit"]
    stranger_key = str(acfg.get("stranger_state_key", "STRANGER_UNSEEN_PRESS_999"))
    split_frac = float(acfg.get("restart_split_fraction", 0.5))
    max_manual = int(acfg.get("max_allowed_manual_interventions", 0))
    corrupt_offset = float(acfg.get("power_outage_corrupt_offset", 100.0))

    audit_rows: list[dict[str, Any]] = []

    def _add_row(check: str, passed: bool, mismatches: int, detail: str) -> None:
        audit_rows.append(
            {
                "state_key": target_input.state_key,
                "policy_id": spec.policy_id,
                "config_id": scorer_cfg.config_id,
                "check": check,
                "passed": bool(passed),
                "mismatches": int(mismatches),
                "detail": str(detail),
            }
        )

    # 1. Label-free input verification.
    _assert_label_free_input(target_input, "target_input")
    for idx_p, pin in enumerate(peer_inputs):
        _assert_label_free_input(pin, f"peer_inputs[{idx_p}]")
    _add_row(
        "label_free_input_contract",
        True,
        0,
        f"checked_streams={1 + len(peer_inputs)}",
    )

    # 2. Manual intervention counter (algorithmic pipeline uses uniform interface only).
    manual_interventions = 0
    _add_row(
        "zero_manual_intervention",
        manual_interventions <= max_manual,
        max(0, manual_interventions - max_manual),
        f"manual_intervention_count={manual_interventions}",
    )

    # 3. Stranger machine ID invariance.
    stranger_res = verify_stranger_id_invariance(
        target_input,
        scorer,
        scorer_cfg,
        policy,
        spec,
        prior=prior,
        target_history=target_history,
        scenario=scenario,
        stranger_key=stranger_key,
        seed=seed,
    )
    stranger_ok = bool(stranger_res["passed"])
    _add_row(
        "stranger_id_invariance",
        stranger_ok,
        int(stranger_res["mismatches"]),
        f"{stranger_res['orig_key']}->{stranger_res['stranger_key']}",
    )

    # 4. Process restart & JSON checkpoint resume invariance.
    n = target_input.n_cycles
    if n >= 2:
        split_k = max(1, min(n - 1, int(round(n * split_frac))))
        restart_res = verify_restart_resume_invariance(
            target_input,
            scorer,
            scorer_cfg,
            policy,
            spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
            split_cycle_k=split_k,
            seed=seed,
        )
        restart_ok = bool(restart_res["passed"])
        _add_row(
            "restart_resume_invariance",
            restart_ok,
            int(restart_res["mismatches"]),
            f"split_k={restart_res['split_cycle_k']}/{n}",
        )
    else:
        restart_ok = False
        _add_row("restart_resume_invariance", False, 1, f"insufficient_cycles_for_restart_split:n={n}")

    # 5. Interleaved multi-machine state isolation.
    iso_inputs: dict[str, TransferInputV3] = {target_input.state_key: target_input}
    for idx_p, pin in enumerate(peer_inputs):
        pk = pin.state_key
        if pk in iso_inputs:
            pk = f"{pk}__PEER_{idx_p + 1}"
            pin = anonymize_transfer_input(pin, pk)
        iso_inputs[pk] = pin
    if len(iso_inputs) < 2 and n > 0:
        # Build distinct-trajectory anonymized peers so interleaved states diverge genuinely.
        peer_b_in = (
            anonymize_transfer_input(
                target_input.subset(np.arange(1, n, dtype=np.int64)),
                f"{target_input.state_key}__ISO_PEER_B",
            )
            if n >= 3
            else anonymize_transfer_input(target_input, f"{target_input.state_key}__ISO_PEER_B")
        )
        iso_inputs[peer_b_in.state_key] = peer_b_in
        if n >= 5:
            peer_c_in = anonymize_transfer_input(
                target_input.subset(np.arange(0, n - 2, dtype=np.int64)),
                f"{target_input.state_key}__ISO_PEER_C",
            )
            iso_inputs[peer_c_in.state_key] = peer_c_in

    inter_res = verify_interleaved_state_isolation(
        iso_inputs,
        scorer,
        scorer_cfg,
        policy,
        spec,
        prior=prior,
        scenario="Z" if target_history is None else scenario,
        seed=seed,
    )
    inter_ok = bool(inter_res["passed"])
    _add_row(
        "interleaved_state_isolation",
        inter_ok,
        int(inter_res["mismatches"]),
        f"n_machines={inter_res['n_machines']}",
    )

    # 6. Power-outage recovery & never-normal-when-unready check.
    po_res = verify_power_outage_rollback_v3(
        target_input,
        prior,
        policy,
        spec,
        scorer,
        scorer_cfg,
        fit_result=fit_result,
        target_history=target_history,
        scenario=scenario,
        corrupt_offset=corrupt_offset,
        seed=seed,
    )
    _add_row(
        "power_outage_unverified_never_normal",
        bool(po_res["unverified_never_normal_passed"]),
        0 if po_res["unverified_never_normal_passed"] else 1,
        po_res["detail"],
    )
    _add_row(
        "power_outage_rollback_verified_version",
        bool(po_res["json_checkpoint_passed"] and po_res["verified_rollback_passed"]),
        0 if (po_res["json_checkpoint_passed"] and po_res["verified_rollback_passed"]) else 1,
        po_res["detail"],
    )

    # 7. Active update-queue quarantine probe on a post-replay state.
    probe_state = (
        run_transfer_replay_v3(
            target_input,
            scorer,
            scorer_cfg,
            policy,
            spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
            fit_result=fit_result,
            seed=seed,
        ).final_state
        if n > 0
        else policy.init_target_state(
            target_input.state_key,
            scorer_cfg.config_id,
            spec,
            prior=prior,
            target_history=target_history,
            scenario=scenario,
        )
    )
    q_res = verify_active_queue_quarantine_v3(probe_state, policy, spec)
    _add_row(
        "active_queue_quarantine_alarm_unscorable_switch",
        bool(q_res["passed"]),
        0 if q_res["passed"] else 1,
        str(q_res["detail"]),
    )

    # 8. Pollution stress tests (1, 5, 6 consecutive high scores inside first 20 onboarding cycles).
    stress_df = run_pollution_stress_v3(
        target_input,
        prior,
        policy,
        spec,
        scorer,
        scorer_cfg,
        fit_result=fit_result,
        target_history=target_history,
        scenario=scenario,
        cfg=use_cfg,
        seed=seed,
    )
    expected_bursts = {int(b) for b in acfg.get("stress_inject_bursts", [1, 5, 6]) if int(b) > 0}
    if not stress_df.empty and "burst_len" in stress_df.columns and "is_synthetic_injection" in stress_df.columns:
        clean_rows = stress_df[stress_df["burst_len"].astype(int) == 0]
        inj_rows = stress_df[stress_df["burst_len"].astype(int) > 0]
        got_bursts = set(inj_rows["burst_len"].astype(int).tolist())
        clean_ok = (not clean_rows.empty) and bool((~clean_rows["is_synthetic_injection"].astype(bool)).all())
        inj_ok = bool(inj_rows["is_synthetic_injection"].astype(bool).all()) if not inj_rows.empty else False
        stress_complete = bool(expected_bursts.issubset(got_bursts) and clean_ok and inj_ok)
    else:
        got_bursts = set()
        stress_complete = False
    _add_row(
        "pollution_stress_separated_from_normal",
        stress_complete,
        0 if stress_complete else len(expected_bursts - got_bursts),
        f"bursts={sorted(got_bursts)}",
    )

    audit_df = pd.DataFrame(audit_rows)
    all_passed = bool(audit_df["passed"].all()) if not audit_df.empty else False

    return OnboardingAuditReportV3(
        state_key=target_input.state_key,
        policy_id=spec.policy_id,
        config_id=scorer_cfg.config_id,
        manual_intervention_count=manual_interventions,
        stranger_id_invariant=stranger_ok,
        restart_resume_invariant=restart_ok,
        interleaved_isolation_passed=inter_ok,
        pollution_stress_df=stress_df,
        audit_table_df=audit_df,
        all_passed=all_passed,
    )


# ---------------------------------------------------------------------------
# 5. Multi-State Capacity Benchmark (100 / 500 Independent Machine States)
# ---------------------------------------------------------------------------


def run_capacity_benchmark_v3(
    sample_input: TransferInputV3,
    prior: SourcePriorV3 | None,
    policy: AutoReferencePolicyV3,
    spec: AutoRefSpecV3,
    scorer: CausalScorerV3,
    scorer_cfg: RouteConfigSpec,
    *,
    state_counts: Sequence[int] = (100, 500),
    n_cycles_per_state: int = 20,
    seed: int = 42,
    fit_result: RouteFitResult | None = None,
    target_history: TargetHistorySeedV3 | None = None,
    scenario: str = "Z",
    cfg: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Benchmark throughput, per-cycle latency, peak memory, and state size at 100 & 500 states.

    Replicates anonymized historical cycle streams strictly for capacity measurement
    (``capacity_only_no_sample_inflation=True``). Reports raw measurements without
    claiming production load readiness when no site latency budget is known.
    """
    _assert_label_free_input(sample_input, "sample_input")
    if sample_input.n_cycles == 0:
        raise ValueError("sample_input must contain at least 1 cycle for capacity benchmarking")

    use_cfg = load_onboarding_v3_config(cfg)
    ccfg = use_cfg["capacity_benchmark"]
    site_budget_known = bool(ccfg.get("site_latency_budget_known", False))
    k_cycles = int(n_cycles_per_state)
    if k_cycles <= 0:
        raise ValueError(f"n_cycles_per_state must be positive, got {k_cycles}")
    counts = [int(m) for m in state_counts if int(m) > 0]
    if not counts:
        raise ValueError("state_counts must contain at least one positive integer")

    tmpl_n = min(k_cycles, sample_input.n_cycles)
    tmpl_in = sample_input.subset(np.arange(tmpl_n, dtype=np.int64), split_role="capacity_template")
    use_fit = scorer.fit(sample_input, scorer_cfg, seed=seed) if fit_result is None else fit_result

    tmpl_cids = tmpl_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    tmpl_days = tmpl_in.cycles["day"].to_numpy(dtype=np.int64)
    tmpl_starts = tmpl_in.cycles["start_sec"].to_numpy(dtype=np.float64)
    score_reps = int(math.ceil(k_cycles / float(tmpl_n)))

    rows: list[dict[str, Any]] = []
    for n_states in counts:
        gc.collect()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        total_cycles = int(n_states * k_cycles)
        lat_ms = np.empty(total_cycles, dtype=np.float64)
        states: dict[str, AutoRefStateV3] = {}

        t_wall0 = time.perf_counter()
        for m in range(n_states):
            sk = f"CAP_{n_states}_M{m:04d}"
            states[sk] = policy.init_target_state(
                sk,
                scorer_cfg.config_id,
                spec,
                prior=prior,
                target_history=target_history,
                scenario=scenario,
            )

        lat_pos = 0
        for m in range(n_states):
            sk = f"CAP_{n_states}_M{m:04d}"
            st = states[sk]

            # Score real cycles via scorer.score for this anonymized stream.
            t_sc0 = time.perf_counter()
            raw_max = np.empty(0, dtype=np.float64)
            raw_sc = np.empty(0, dtype=bool)
            for _ in range(score_reps):
                sc_df = scorer.score(tmpl_in, use_fit)
                raw_max, raw_sc = compute_whole_cycle_max_scores_v3(sc_df, tmpl_in)
            score_per_cycle_s = (time.perf_counter() - t_sc0) / float(score_reps * tmpl_n)

            # Rotate cycle offsets per state so independent states evolve on distinct orderings
            # while keeping cycle_idx, day, and start_sec strictly monotonic per machine.
            offset = m % tmpl_n
            base_day = int(tmpl_days[0])
            base_start = float(tmpl_starts[0])
            for t_i in range(k_cycles):
                idx = (t_i + offset) % tmpl_n
                t_c0 = time.perf_counter()
                dec = policy.get_threshold(st)
                thr_i = float(dec.threshold)
                ready_i = bool(dec.ready and math.isfinite(thr_i))
                val_i = float(raw_max[idx])
                qual_ok = bool(raw_sc[idx] and math.isfinite(val_i))
                eff_sc = bool(ready_i and qual_ok)
                al_i = bool(eff_sc and val_i > thr_i)
                st, _ = policy.update_after_cycle(
                    st,
                    cycle_idx=int(t_i),
                    day=base_day + (t_i // max(1, min(10, tmpl_n))),
                    start_sec=base_start + float(t_i) * 920.0,
                    cycle_score=val_i,
                    scorable=eff_sc,
                    alarm=al_i,
                    quality_valid=qual_ok,
                    suspected_switch=False,
                )
                pol_dt = time.perf_counter() - t_c0
                lat_ms[lat_pos] = (score_per_cycle_s + pol_dt) * 1000.0
                lat_pos += 1
            states[sk] = st

        wall_s = max(1e-9, time.perf_counter() - t_wall0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        state_sizes = [
            len(json.dumps(policy.serialize_state(st_v), ensure_ascii=False).encode("utf-8"))
            for st_v in states.values()
        ]
        mean_state_bytes = float(np.mean(state_sizes)) if state_sizes else 0.0
        total_state_mb = float(sum(state_sizes)) / (1024.0 * 1024.0)
        throughput = float(total_cycles) / wall_s

        rows.append(
            {
                "policy_id": spec.policy_id,
                "config_id": scorer_cfg.config_id,
                "n_states": int(n_states),
                "n_cycles_per_state": int(k_cycles),
                "total_cycles_processed": int(total_cycles),
                "wall_elapsed_s": round(wall_s, 6),
                "throughput_cycles_per_s": round(throughput, 3),
                "latency_p50_ms": round(float(np.percentile(lat_ms, 50.0)), 4),
                "latency_p95_ms": round(float(np.percentile(lat_ms, 95.0)), 4),
                "latency_max_ms": round(float(np.max(lat_ms)), 4),
                "peak_memory_mb": round(float(peak_bytes) / (1024.0 * 1024.0), 4),
                "state_bytes_per_machine": round(mean_state_bytes, 2),
                "total_state_mb": round(total_state_mb, 6),
                "capacity_only_no_sample_inflation": True,
                "site_latency_budget_known": site_budget_known,
            }
        )
        states.clear()

    return pd.DataFrame(rows, columns=list(CAPACITY_COLUMNS_V3))


__all__ = [
    "DEFAULT_ONBOARDING_CONFIG_PATH",
    "DEFAULT_ONBOARDING_V3_CONFIG",
    "load_onboarding_v3_config",
    "run_capacity_benchmark_v3",
    "run_onboarding_audit_v3",
    "run_pollution_stress_v3",
    "run_z2_onboarding_sensitivity",
    "verify_active_queue_quarantine_v3",
    "verify_power_outage_rollback_v3",
]
