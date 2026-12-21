"""Dual-machine (CU308 + CU412) online P4A leak detection and operating-regime evaluation pipeline.

Reuses p4a_md/dual_p4 read-only channel caches, chronological splits, causal depressurization
timing, and frozen 2D baseline. Runs machine-isolated fit/cal/eval evaluation for:
  1. Fit-only retrospective diagnosis of old 2D false alarms (especially CU412 around Dec 4)
     contrasted against candidate leak events on both machines.
  2. Six-group (A-F) controlled replay for P4A-only and separately calibrated Joint (P4A + Early).
  3. Anti-leakage perturbation invariance, future-truncation spot verification, and privacy scan.
"""

from __future__ import annotations

import logging
import math
import platform
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow
import yaml

from capsule_leak_pred.evaluation.dual_p4 import (
    _canonical_json_sha256,
    _configure_file_logger,
    _format_local_dt,
    _max_nested_diff,
    _read_git_head,
    _resolve,
    _scan_output_privacy,
    _slice_channels_strictly_before,
    _write_json,
    load_machine_dataset,
)
from capsule_leak_pred.models.dual_p4 import (
    BranchDecision,
    CausalCycleTrace,
    NominalTimingParams,
    _extract_channel_arrays,
    extract_causal_cycle_trace,
    fit_nominal_timing,
    wilson_ci,
)
from capsule_leak_pred.models.online_p4a import (
    GROUP_SPECS,
    OnlineP4ACycleRecord,
    OnlineP4ADecision,
    PendingRegimeRecord,
    extract_online_p4a_record,
    fit_and_calibrate_online_suite,
    fit_online_p4a_cap_tau,
    replay_online_suite,
    score_online_cycle,
)
from capsule_leak_pred.models.p4a_md import (
    P4ATrajectoryReference,
    compute_p4a_features_matrix,
    extract_p4a_cycle_record,
    fit_and_calibrate_p4a_detector,
    fit_p4a_trajectory_reference,
    score_p4a_detector,
)

LOGGER = logging.getLogger(__name__)


def _extract_machine_traces_and_records(
    df: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    proxy_is_setpoint: bool,
    timing: NominalTimingParams,
    online_p4a_cap_tau_s: float,
    cfg: Mapping[str, Any],
) -> tuple[list[CausalCycleTrace], list[OnlineP4ACycleRecord]]:
    """Extract causal cycle traces and online P4A records for a chronological split."""
    t_t, t_v, v_t, v_v, p_t, p_v = _extract_channel_arrays(channels, proxy_tag)
    traces: list[CausalCycleTrace] = []
    records: list[OnlineP4ACycleRecord] = []
    for row in df.itertuples(index=False):
        tr = extract_causal_cycle_trace(
            int(row.anon_cycle_idx),
            float(row.meta_t_cure_start),
            t_t,
            t_v,
            v_t,
            v_v,
            p_t,
            p_v,
            timing,
            cfg,
        )
        traces.append(tr)
        records.append(
            extract_online_p4a_record(
                tr,
                t_t,
                t_v,
                v_t,
                v_v,
                p_t,
                p_v,
                proxy_is_setpoint=proxy_is_setpoint,
                online_p4a_cap_tau_s=online_p4a_cap_tau_s,
                cfg=cfg,
            )
        )
    return traces, records


def _extract_fit_traces_and_cap(
    fit_df: pd.DataFrame,
    fit_channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    proxy_is_setpoint: bool,
    timing: NominalTimingParams,
    cfg: Mapping[str, Any],
) -> tuple[list[CausalCycleTrace], list[OnlineP4ACycleRecord], float]:
    """Extract fit traces, estimate causal online P4A duration cap strictly on fit, and build records."""
    t_t, t_v, v_t, v_v, p_t, p_v = _extract_channel_arrays(fit_channels, proxy_tag)
    traces: list[CausalCycleTrace] = []
    p4a_end_recs = []
    for row in fit_df.itertuples(index=False):
        tr = extract_causal_cycle_trace(
            int(row.anon_cycle_idx),
            float(row.meta_t_cure_start),
            t_t,
            t_v,
            v_t,
            v_v,
            p_t,
            p_v,
            timing,
            cfg,
        )
        traces.append(tr)
        p4a_end_recs.append(extract_p4a_cycle_record(tr, t_t, t_v, cfg))

    cap_tau = fit_online_p4a_cap_tau(p4a_end_recs, cfg)
    records = [
        extract_online_p4a_record(
            tr,
            t_t,
            t_v,
            v_t,
            v_v,
            p_t,
            p_v,
            proxy_is_setpoint=proxy_is_setpoint,
            online_p4a_cap_tau_s=cap_tau,
            cfg=cfg,
        )
        for tr in traces
    ]
    return traces, records, cap_tau


def _branch_to_online_decision(
    dec: BranchDecision,
    rec: OnlineP4ACycleRecord,
) -> OnlineP4ADecision:
    """Adapt dual_p4 early_only BranchDecision for unified joint comparison reporting."""
    sec_before = (
        float(rec.t_p4a_end_reported - dec.first_alarm_t_sec)
        if (dec.alarm and dec.first_alarm_t_sec is not None and rec.t_p4a_end_reported is not None)
        else None
    )
    return OnlineP4ADecision(
        group="EARLY",
        method="dual_p4_early_only",
        scorable=dec.scorable,
        alarm=dec.alarm,
        first_alarm_t_sec=dec.first_alarm_t_sec,
        first_alarm_rel_cure_s=dec.first_alarm_rel_cure_s,
        first_alarm_rel_dep_s=dec.first_alarm_rel_dep_s,
        sec_before_p4a_end=sec_before,
        trigger_phase=dec.trigger_phase,
        trigger_signal=dec.trigger_signal,
        cycle_score=dec.cycle_score,
        threshold=dec.threshold,
        n_p4a_samples=len(rec.online_p4a_samples),
        samples_until_alarm=dec.fresh_samples_until_alarm,
        regime_cluster=None,
        regime_unknown=False,
        regime_fallback=False,
        regime_reason="not_applicable",
        regime_log_density=float("nan"),
        unconfirmed_weak_signal=False,
        review_flag=False,
        review_reasons="",
        recent_shift_applied=False,
        recent_history_used_n=0,
        frozen_global_cycle_score=float("nan"),
        miss_or_unscorable_reason=dec.miss_or_unscorable_reason,
        step_results=(),
    )


def _diagnose_old_false_alarms(
    wc: str,
    fit_records: Sequence[OnlineP4ACycleRecord],
    eval_df: pd.DataFrame,
    eval_records: Sequence[OnlineP4ACycleRecord],
    eval_group_a: Sequence[OnlineP4ADecision],
    is_post_shift: np.ndarray | None,
    tz_name: str,
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build fit-only cross-tabulation of pre-P4A level vs P4A relative rise for old FPs & events.

    Criteria are estimated strictly from fit normal cycles. Dates are used for reporting only.
    """
    dcfg = cfg["online_p4a"]["diagnosis"]
    pre_lo_q = float(dcfg["pre_level_low_q"])
    pre_hi_q = float(dcfg["pre_level_high_q"])
    rise_hi_q = float(dcfg["rel_rise_high_q"])

    diag_feats = ["t_pre_temp_c", "mean_rise_c", "traj_delta_dev_max_c", "traj_abs_dev_max_c", "max_rise_c"]
    fit_end_recs = [r.p4a_end_record for r in fit_records]
    eval_end_recs = [r.p4a_end_record for r in eval_records]
    traj_ref = fit_p4a_trajectory_reference(fit_end_recs, cfg)

    fit_mat = compute_p4a_features_matrix(fit_end_recs, traj_ref, diag_feats, cfg)
    eval_mat = compute_p4a_features_matrix(eval_end_recs, traj_ref, diag_feats, cfg)

    fit_t_pre = fit_mat[:, 0][np.isfinite(fit_mat[:, 0])]
    fit_mean_rise = fit_mat[:, 1][np.isfinite(fit_mat[:, 1])]
    fit_traj_dev = fit_mat[:, 2][np.isfinite(fit_mat[:, 2])]
    fit_traj_abs = fit_mat[:, 3][np.isfinite(fit_mat[:, 3])]
    fit_max_rise = fit_mat[:, 4][np.isfinite(fit_mat[:, 4])]

    t_pre_p01 = float(np.quantile(fit_t_pre, pre_lo_q))
    t_pre_p50 = float(np.median(fit_t_pre))
    t_pre_p99 = float(np.quantile(fit_t_pre, pre_hi_q))
    t_pre_mad = max(1e-6, 1.4826 * float(np.median(np.abs(fit_t_pre - t_pre_p50))))

    mean_rise_p50 = float(np.median(fit_mean_rise))
    mean_rise_p99 = float(np.quantile(fit_mean_rise, rise_hi_q))
    traj_dev_p50 = float(np.median(fit_traj_dev))
    traj_dev_p99 = float(np.quantile(fit_traj_dev, rise_hi_q))
    traj_abs_p50 = float(np.median(fit_traj_abs))
    traj_abs_p99 = float(np.quantile(fit_traj_abs, rise_hi_q))
    max_rise_p99 = float(np.quantile(fit_max_rise, rise_hi_q))

    fit_bounds = {
        "pre_level_low_q": pre_lo_q,
        "pre_level_high_q": pre_hi_q,
        "rel_rise_high_q": rise_hi_q,
        "t_pre_fit_p01": round(t_pre_p01, 4),
        "t_pre_fit_p50": round(t_pre_p50, 4),
        "t_pre_fit_p99": round(t_pre_p99, 4),
        "t_pre_fit_mad": round(t_pre_mad, 4),
        "mean_rise_fit_p50": round(mean_rise_p50, 4),
        "mean_rise_fit_p99": round(mean_rise_p99, 4),
        "traj_dev_fit_p50": round(traj_dev_p50, 4),
        "traj_dev_fit_p99": round(traj_dev_p99, 4),
        "traj_abs_dev_fit_p50": round(traj_abs_p50, 4),
        "traj_abs_dev_fit_p99": round(traj_abs_p99, 4),
        "max_rise_fit_p99": round(max_rise_p99, 4),
    }

    per_cycle: list[dict[str, Any]] = []
    for i, (row, rec, dec_a) in enumerate(zip(eval_df.itertuples(index=False), eval_records, eval_group_a, strict=True)):
        er = rec.p4a_end_record
        t_pre = float(eval_mat[i, 0]) if math.isfinite(eval_mat[i, 0]) else float(rec.t_pre_temp_c)
        m_rise = float(eval_mat[i, 1])
        t_dev = float(eval_mat[i, 2])
        t_abs = float(eval_mat[i, 3])
        mx_rise = float(eval_mat[i, 4])
        sc = bool(dec_a.scorable)

        if math.isfinite(t_pre):
            if t_pre < t_pre_p01:
                pre_dir = "below_fit_p01"
                pre_dev = True
            elif t_pre > t_pre_p99:
                pre_dir = "above_fit_p99"
                pre_dev = True
            else:
                pre_dir = "in_fit_p01_p99"
                pre_dev = False
        else:
            pre_dir = "missing"
            pre_dev = False

        rise_abn = bool(
            sc
            and (
                (math.isfinite(m_rise) and m_rise > mean_rise_p99)
                or (math.isfinite(t_dev) and t_dev > traj_dev_p99)
            )
        )
        if not sc:
            cell = "unscorable"
        elif (not pre_dev) and (not rise_abn):
            cell = "pre_normal__rise_normal"
        elif (not pre_dev) and rise_abn:
            cell = "pre_normal__rise_abnormal"
        elif pre_dev and (not rise_abn):
            cell = "pre_deviated__rise_normal"
        else:
            cell = "pre_deviated__rise_abnormal"

        first_tau = float(er.p4a_samples[0].rel_s) if er.p4a_samples else float("nan")
        last_tau = float(er.p4a_samples[-1].rel_s) if er.p4a_samples else float("nan")
        period = (
            ("post_dec04" if bool(is_post_shift[i]) else "pre_dec04")
            if is_post_shift is not None
            else "all"
        )
        per_cycle.append(
            {
                "idx": i,
                "machine": wc,
                "period": period,
                "target_leak": int(row.target_leak),
                "event_id": int(row.event_id),
                "anon_cycle_idx": int(row.anon_cycle_idx),
                "start_dt": str(row.meta_start_dt),
                "confirm_dt": _format_local_dt(er.t_p4a_confirm, tz_name),
                "scorable": sc,
                "unscorable_reason": "" if sc else (er.unscorable_base_reason or dec_a.miss_or_unscorable_reason),
                "depress_detected": bool(er.depress_detected),
                "p4a_confirmed": bool(er.p4a_confirmed),
                "n_p4a_samples": int(len(er.p4a_samples)),
                "pre30_fresh_n": int(er.pre30_fresh_n),
                "t_pre_age_s": round(float(er.t_pre_age_s), 3) if math.isfinite(er.t_pre_age_s) else None,
                "first_sample_tau_s": round(first_tau, 3) if math.isfinite(first_tau) else None,
                "last_sample_tau_s": round(last_tau, 3) if math.isfinite(last_tau) else None,
                "p4a_duration_s": round(float(er.p4a_duration_s), 3) if er.p4a_duration_s is not None else None,
                "t_pre_temp_c": round(t_pre, 3) if math.isfinite(t_pre) else None,
                "t_pre_robust_z": round((t_pre - t_pre_p50) / t_pre_mad, 3) if math.isfinite(t_pre) else None,
                "pre_level_dir": pre_dir,
                "pre_level_deviated": bool(pre_dev),
                "mean_rise_c": round(m_rise, 4) if math.isfinite(m_rise) else None,
                "traj_delta_dev_max_c": round(t_dev, 4) if math.isfinite(t_dev) else None,
                "traj_abs_dev_max_c": round(t_abs, 4) if math.isfinite(t_abs) else None,
                "max_rise_c": round(mx_rise, 4) if math.isfinite(mx_rise) else None,
                "p4a_rel_rise_abnormal": bool(rise_abn),
                "crosstab_cell": cell,
                "group_a_score": round(float(dec_a.cycle_score), 6) if math.isfinite(dec_a.cycle_score) else None,
                "group_a_threshold": round(float(dec_a.threshold), 6) if dec_a.threshold is not None else None,
                "group_a_alarm": bool(dec_a.alarm),
                "is_post_downtime": bool(row.meta_is_post_downtime),
                "is_post_recording_break": bool(row.meta_is_post_recording_break),
            }
        )

    def _agg_subset(subset_name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        tot = len(items)
        sc_items = [x for x in items if x["scorable"]]
        unsc_items = [x for x in items if not x["scorable"]]
        cells = Counter(x["crosstab_cell"] for x in sc_items)
        pre_dirs = Counter(x["pre_level_dir"] for x in sc_items)
        unsc_reasons = Counter(x["unscorable_reason"] for x in unsc_items)
        ns = [int(x["n_p4a_samples"]) for x in items]

        def _med(key: str) -> float | None:
            vals = [float(x[key]) for x in sc_items if x[key] is not None and math.isfinite(float(x[key]))]
            return round(float(np.median(vals)), 3) if vals else None

        return {
            "machine": wc,
            "subset": subset_name,
            "total_cycles": int(tot),
            "scorable_n": int(len(sc_items)),
            "unscorable_n": int(len(unsc_items)),
            "cell_pre_norm_rise_norm": int(cells["pre_normal__rise_normal"]),
            "cell_pre_norm_rise_abn": int(cells["pre_normal__rise_abnormal"]),
            "cell_pre_dev_rise_norm": int(cells["pre_deviated__rise_normal"]),
            "cell_pre_dev_rise_abn": int(cells["pre_deviated__rise_abnormal"]),
            "pre_below_p01_n": int(pre_dirs["below_fit_p01"]),
            "pre_above_p99_n": int(pre_dirs["above_fit_p99"]),
            "missing_depress_n": int(unsc_reasons["depress_start_not_detected"]),
            "missing_bump_n": int(unsc_reasons["p4a_bump_not_detected"]),
            "missing_t_pre_n": int(unsc_reasons["missing_t_pre"]),
            "zero_p4a_samples_n": int(unsc_reasons["zero_p4a_fresh_samples"]),
            "p4a_n0_count": int(sum(1 for v in ns if v == 0)),
            "p4a_n1_count": int(sum(1 for v in ns if v == 1)),
            "p4a_n2_count": int(sum(1 for v in ns if v == 2)),
            "p4a_n3_count": int(sum(1 for v in ns if v == 3)),
            "p4a_n4plus_count": int(sum(1 for v in ns if v >= 4)),
            "t_pre_p50": _med("t_pre_temp_c"),
            "mean_rise_p50": _med("mean_rise_c"),
            "traj_dev_p50": _med("traj_delta_dev_max_c"),
            "traj_abs_dev_p50": _med("traj_abs_dev_max_c"),
            "first_sample_tau_p50": _med("first_sample_tau_s"),
            "last_sample_tau_p50": _med("last_sample_tau_s"),
            "p4a_dur_p50": _med("p4a_duration_s"),
        }

    crosstab_rows: list[dict[str, Any]] = []
    if is_post_shift is not None:
        crosstab_rows.append(
            _agg_subset("eval_normal_pre_dec04", [x for x in per_cycle if x["target_leak"] == 0 and x["period"] == "pre_dec04"])
        )
        crosstab_rows.append(
            _agg_subset("eval_normal_post_dec04", [x for x in per_cycle if x["target_leak"] == 0 and x["period"] == "post_dec04"])
        )
        crosstab_rows.append(
            _agg_subset(
                "old_fp_pre_dec04",
                [x for x in per_cycle if x["target_leak"] == 0 and x["period"] == "pre_dec04" and x["group_a_alarm"]],
            )
        )
        crosstab_rows.append(
            _agg_subset(
                "old_fp_post_dec04",
                [x for x in per_cycle if x["target_leak"] == 0 and x["period"] == "post_dec04" and x["group_a_alarm"]],
            )
        )
    else:
        crosstab_rows.append(_agg_subset("eval_normal_all", [x for x in per_cycle if x["target_leak"] == 0]))
        crosstab_rows.append(
            _agg_subset("old_fp_all", [x for x in per_cycle if x["target_leak"] == 0 and x["group_a_alarm"]])
        )
    crosstab_rows.append(_agg_subset("candidate_events", [x for x in per_cycle if x["target_leak"] == 1]))

    detail_rows = [
        {k: v for k, v in x.items() if k != "idx"}
        for x in per_cycle
        if (x["target_leak"] == 1) or (x["target_leak"] == 0 and x["group_a_alarm"])
    ]
    return crosstab_rows, detail_rows, fit_bounds


def _summarize_online_method_row(
    *,
    wc: str,
    mode: str,
    group: str,
    method: str,
    fit_n: int,
    cal_decisions: Sequence[OnlineP4ADecision],
    eval_decisions: Sequence[OnlineP4ADecision],
    eval_df: pd.DataFrame,
    is_post_shift: np.ndarray | None,
    threshold: float | None,
    b_p4b_intrusions: int,
    next_tire_intrusions: int,
    wilson_z: float,
    target_fa: float,
) -> dict[str, Any]:
    """Summarize one P4A-only or Joint method with both all and scorable denominators."""
    cal_n = len(cal_decisions)
    cal_sc = np.array([d.scorable for d in cal_decisions], dtype=bool)
    cal_al = np.array([d.alarm for d in cal_decisions], dtype=bool)
    if int(np.sum(cal_al & (~cal_sc))) > 0:
        raise RuntimeError(f"{wc}/{method}: unscorable cal cycle emitted alarm")
    cal_sc_n = int(np.sum(cal_sc))
    cal_unsc_n = cal_n - cal_sc_n
    cal_fp = int(np.sum(cal_al & cal_sc))

    eval_n = len(eval_decisions)
    eval_sc = np.array([d.scorable for d in eval_decisions], dtype=bool)
    eval_al = np.array([d.alarm for d in eval_decisions], dtype=bool)
    if int(np.sum(eval_al & (~eval_sc))) > 0:
        raise RuntimeError(f"{wc}/{method}: unscorable eval cycle emitted alarm")
    eval_sc_n = int(np.sum(eval_sc))
    eval_unsc_n = eval_n - eval_sc_n

    norm_mask = (eval_df["target_leak"] == 0).to_numpy()
    pos_mask = (eval_df["target_leak"] == 1).to_numpy()
    event_ids = eval_df["event_id"].to_numpy(dtype=np.int64)
    unique_events = sorted(int(e) for e in np.unique(event_ids[pos_mask]) if e > 0)

    norm_n = int(np.sum(norm_mask))
    norm_sc_n = int(np.sum(eval_sc & norm_mask))
    norm_unsc_n = norm_n - norm_sc_n
    eval_fp = int(np.sum(eval_al & eval_sc & norm_mask))

    fa_all = 1000.0 * eval_fp / norm_n if norm_n > 0 else float("nan")
    fa_sc = 1000.0 * eval_fp / norm_sc_n if norm_sc_n > 0 else float("nan")
    ci_lo_all, ci_hi_all = wilson_ci(eval_fp, norm_n, z=wilson_z)
    ci_lo_sc, ci_hi_sc = wilson_ci(eval_fp, norm_sc_n, z=wilson_z)

    pos_sc_n = int(np.sum(eval_sc & pos_mask))
    ev_hits = 0
    event_first_dep_s: list[float] = []
    event_lead_s: list[float] = []
    for eid in unique_events:
        ev_indices = np.flatnonzero(event_ids == eid)
        hit_decs = [eval_decisions[int(i)] for i in ev_indices if eval_decisions[int(i)].alarm]
        if hit_decs:
            ev_hits += 1
            first_d = min(
                hit_decs,
                key=lambda d: float(d.first_alarm_t_sec) if d.first_alarm_t_sec is not None else float("inf"),
            )
            if first_d.first_alarm_rel_dep_s is not None and math.isfinite(first_d.first_alarm_rel_dep_s):
                event_first_dep_s.append(float(first_d.first_alarm_rel_dep_s))
            if first_d.sec_before_p4a_end is not None and math.isfinite(first_d.sec_before_p4a_end):
                event_lead_s.append(float(first_d.sec_before_p4a_end))
    ev_total = len(unique_events)
    ev_misses = ev_total - ev_hits
    ev_recall = float(ev_hits) / float(ev_total) if ev_total > 0 else float("nan")

    rev_flag = np.array([d.review_flag for d in eval_decisions], dtype=bool)
    reg_unk = np.array([d.regime_unknown for d in eval_decisions], dtype=bool)
    unconf_w = np.array([d.unconfirmed_weak_signal for d in eval_decisions], dtype=bool)

    eval_rev_n = int(np.sum(rev_flag))
    eval_reg_unk_n = int(np.sum(reg_unk))
    eval_unconf_n = int(np.sum(unconf_w))
    eval_al_and_unk_n = int(np.sum(eval_al & reg_unk))

    if is_post_shift is not None:
        n_pre = int(np.sum(norm_mask & (~is_post_shift)))
        n_pre_sc = int(np.sum(eval_sc & norm_mask & (~is_post_shift)))
        fp_pre = int(np.sum(eval_al & eval_sc & norm_mask & (~is_post_shift)))
        fa_pre_sc = round(1000.0 * fp_pre / n_pre_sc, 4) if n_pre_sc > 0 else None
        rev_pre = int(np.sum(rev_flag & norm_mask & (~is_post_shift)))

        n_post = int(np.sum(norm_mask & is_post_shift))
        n_post_sc = int(np.sum(eval_sc & norm_mask & is_post_shift))
        fp_post = int(np.sum(eval_al & eval_sc & norm_mask & is_post_shift))
        fa_post_sc = round(1000.0 * fp_post / n_post_sc, 4) if n_post_sc > 0 else None
        rev_post = int(np.sum(rev_flag & norm_mask & is_post_shift))
    else:
        n_pre = n_pre_sc = fp_pre = rev_pre = None
        fa_pre_sc = None
        n_post = n_post_sc = fp_post = rev_post = None
        fa_post_sc = None

    return {
        "machine": wc,
        "mode": mode,
        "group": group,
        "method": method,
        "fit_n": int(fit_n),
        "cal_n": int(cal_n),
        "cal_scorable_n": int(cal_sc_n),
        "cal_unscorable_n": int(cal_unsc_n),
        "cal_coverage": round(float(cal_sc_n) / float(cal_n), 6) if cal_n else 0.0,
        "cal_fp": int(cal_fp),
        "cal_fa_per_1000_all": round(1000.0 * cal_fp / cal_n, 4) if cal_n else None,
        "cal_fa_per_1000_scorable": round(1000.0 * cal_fp / cal_sc_n, 4) if cal_sc_n else None,
        "eval_total_n": int(eval_n),
        "eval_scorable_n": int(eval_sc_n),
        "eval_unscorable_n": int(eval_unsc_n),
        "eval_coverage": round(float(eval_sc_n) / float(eval_n), 6) if eval_n else 0.0,
        "eval_normal_n": int(norm_n),
        "eval_normal_scorable_n": int(norm_sc_n),
        "eval_normal_unscorable_n": int(norm_unsc_n),
        "eval_fp": int(eval_fp),
        "eval_fa_per_1000_all": round(fa_all, 4) if math.isfinite(fa_all) else None,
        "eval_fa_per_1000_scorable": round(fa_sc, 4) if math.isfinite(fa_sc) else None,
        "eval_fa_ci95_lo_per_1000_all": round(1000.0 * ci_lo_all, 4) if math.isfinite(ci_lo_all) else None,
        "eval_fa_ci95_hi_per_1000_all": round(1000.0 * ci_hi_all, 4) if math.isfinite(ci_hi_all) else None,
        "eval_fa_ci95_lo_per_1000_scorable": round(1000.0 * ci_lo_sc, 4) if math.isfinite(ci_lo_sc) else None,
        "eval_fa_ci95_hi_per_1000_scorable": round(1000.0 * ci_hi_sc, 4) if math.isfinite(ci_hi_sc) else None,
        "target_le_5_per_1000_scorable": bool(math.isfinite(fa_sc) and fa_sc <= target_fa),
        "eval_pos_cycles": int(np.sum(pos_mask)),
        "eval_pos_scorable_cycles": int(pos_sc_n),
        "eval_pos_events": int(ev_total),
        "event_hits": int(ev_hits),
        "event_misses": int(ev_misses),
        "event_recall": round(ev_recall, 6) if math.isfinite(ev_recall) else None,
        "median_event_first_alarm_rel_dep_s": (
            round(float(np.median(event_first_dep_s)), 3) if event_first_dep_s else None
        ),
        "median_event_sec_before_p4a_end": (
            round(float(np.median(event_lead_s)), 3) if event_lead_s else None
        ),
        "eval_norm_pre_shift_n": n_pre,
        "eval_norm_pre_shift_scorable_n": n_pre_sc,
        "eval_fp_pre_shift": fp_pre,
        "eval_fa_pre_shift_scorable": fa_pre_sc,
        "eval_norm_post_shift_n": n_post,
        "eval_norm_post_shift_scorable_n": n_post_sc,
        "eval_fp_post_shift": fp_post,
        "eval_fa_post_shift_scorable": fa_post_sc,
        "eval_review_total_n": int(eval_rev_n),
        "eval_review_rate_all": round(float(eval_rev_n) / float(eval_n), 6) if eval_n else 0.0,
        "eval_review_rate_scorable": round(float(eval_rev_n) / float(eval_sc_n), 6) if eval_sc_n else 0.0,
        "eval_regime_unknown_n": int(eval_reg_unk_n),
        "eval_unconfirmed_weak_n": int(eval_unconf_n),
        "eval_alarm_with_regime_unknown_n": int(eval_al_and_unk_n),
        "eval_norm_review_pre_shift_n": rev_pre,
        "eval_norm_review_post_shift_n": rev_post,
        "threshold": round(float(threshold), 6) if (threshold is not None and math.isfinite(threshold)) else None,
        "b_p4b_intrusions": int(b_p4b_intrusions),
        "next_tire_intrusions": int(next_tire_intrusions),
    }


def _audit_online_intrusions(
    df: pd.DataFrame,
    records: Sequence[OnlineP4ACycleRecord],
) -> dict[str, Any]:
    """Audit B/P4B intrusions, next-tire intrusions, and missing-bump counts on online records."""
    b_p4b = sum(int(r.b_p4b_intrusion_count) for r in records)
    next_intrusions = 0
    min_margin = float("inf")
    bump_missing_n = 0
    bump_missing_scorable_n = 0
    for row, rec in zip(df.itertuples(index=False), records, strict=True):
        if rec.depress_detected and not rec.p4a_confirmed:
            bump_missing_n += 1
            if rec.unscorable_online_reason == "":
                bump_missing_scorable_n += 1
        nxt = float(row.audit_next_cycle_start)
        if rec.t_online_done is not None and math.isfinite(nxt):
            margin = nxt - float(rec.t_online_done)
            if margin < min_margin:
                min_margin = margin
            if float(rec.t_online_done) >= nxt:
                next_intrusions += 1
    return {
        "b_p4b_intrusions": int(b_p4b),
        "next_tire_intrusions": int(next_intrusions),
        "min_margin_before_next_cure_s": round(min_margin, 3) if math.isfinite(min_margin) else None,
        "bump_missing_n": int(bump_missing_n),
        "bump_missing_online_scorable_n": int(bump_missing_scorable_n),
    }


def _check_online_eval_perturbation_invariance(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    proxy_is_setpoint: bool,
    frozen_suite: Mapping[str, Any],
    cfg: Mapping[str, Any],
    seed: int,
) -> float:
    """Perturb all eval channels (+55 C) and verify fitted/calibrated online suite is bit-for-bit identical."""
    fit_cut = float(cal_df["meta_t_cure_start"].min())
    dev_cut = float(eval_df["meta_t_cure_start"].min())
    pert_ch: dict[str, pd.DataFrame] = {}
    for tag, frame in channels.items():
        cp = frame.copy()
        if tag != "Barcode_Actual":
            mask = cp["t_sec"] >= dev_cut
            cp.loc[mask, "val"] = cp.loc[mask, "val"].to_numpy(dtype=np.float64) + 55.0
        pert_ch[tag] = cp

    fit_ch = _slice_channels_strictly_before(pert_ch, fit_cut)
    dev_ch = _slice_channels_strictly_before(pert_ch, dev_cut)
    _, _, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_ch, proxy_tag)
    _, _, _, _, dp_t, dp_v = _extract_channel_arrays(dev_ch, proxy_tag)
    timing = fit_nominal_timing(
        fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
        fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
        fp_t,
        fp_v,
        fv_t,
        fv_v,
        cfg,
    )
    fit_traces, fit_recs, cap_tau = _extract_fit_traces_and_cap(
        fit_df, fit_ch, proxy_tag, proxy_is_setpoint, timing, cfg
    )
    cal_traces, cal_recs = _extract_machine_traces_and_records(
        cal_df, dev_ch, proxy_tag, proxy_is_setpoint, timing, cap_tau, cfg
    )
    re_frozen, _, _, _, _ = fit_and_calibrate_online_suite(
        fit_recs, cal_recs, fit_traces, cal_traces, dp_t, dp_v, timing, cap_tau, cfg, seed=seed
    )
    return _max_nested_diff(frozen_suite, re_frozen)


def _check_future_truncation_spotcheck(
    eval_df: pd.DataFrame,
    eval_records: Sequence[OnlineP4ACycleRecord],
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    proxy_is_setpoint: bool,
    timing: NominalTimingParams,
    frozen_suite: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> float:
    """Spot-check future-truncation invariance on real eval cycles (events + normal samples)."""
    global_traj = P4ATrajectoryReference.from_dict(frozen_suite["global_traj_ref"])
    global_bank_2d = frozen_suite["global_bank_2d"]
    global_bank_exp = frozen_suite["global_bank_exp"]
    gmm_model = frozen_suite["gmm_model"]
    cl_trajs = {int(k): P4ATrajectoryReference.from_dict(v) for k, v in frozen_suite["cluster_traj_refs"].items()}
    cl_banks = {int(k): v for k, v in frozen_suite["cluster_banks_2d"].items()}
    cap_tau = float(frozen_suite["online_p4a_cap_tau_s"])

    pos_idx = [int(i) for i in np.flatnonzero((eval_df["target_leak"] == 1).to_numpy())]
    norm_idx = [int(i) for i in np.flatnonzero((eval_df["target_leak"] == 0).to_numpy())]
    sample_indices = pos_idx[:5] + norm_idx[:5]

    max_diff = 0.0
    for idx in sample_indices:
        rec = eval_records[idx]
        if rec.unscorable_online_reason != "" or not rec.online_p4a_samples:
            continue
        first_s = rec.online_p4a_samples[0]
        t_cut = float(first_s.t_sec)
        trunc_ch = {
            tag: df.loc[df["t_sec"] <= t_cut].reset_index(drop=True)
            for tag, df in channels.items()
        }
        t_t, t_v, v_t, v_v, p_t, p_v = _extract_channel_arrays(trunc_ch, proxy_tag)
        tr_trunc = extract_causal_cycle_trace(
            rec.cycle_idx, rec.t_cure_start, t_t, t_v, v_t, v_v, p_t, p_v, timing, cfg
        )
        rec_trunc = extract_online_p4a_record(
            tr_trunc,
            t_t,
            t_v,
            v_t,
            v_v,
            p_t,
            p_v,
            proxy_is_setpoint=proxy_is_setpoint,
            online_p4a_cap_tau_s=cap_tau,
            cfg=cfg,
        )
        if not rec_trunc.online_p4a_samples:
            return float("inf")

        for g, allow_exp, use_gmm in (("B", False, False), ("C", True, False), ("D", False, True)):
            d_full = score_online_cycle(
                rec,
                group=g,
                method=g,
                global_traj_ref=global_traj,
                global_bank=global_bank_exp if allow_exp else global_bank_2d,
                cfg=cfg,
                allow_expanded_dim=allow_exp,
                gmm_model=gmm_model if use_gmm else None,
                cluster_traj_refs=cl_trajs if use_gmm else None,
                cluster_banks=cl_banks if use_gmm else None,
            )
            d_trunc = score_online_cycle(
                rec_trunc,
                group=g,
                method=g,
                global_traj_ref=global_traj,
                global_bank=global_bank_exp if allow_exp else global_bank_2d,
                cfg=cfg,
                allow_expanded_dim=allow_exp,
                gmm_model=gmm_model if use_gmm else None,
                cluster_traj_refs=cl_trajs if use_gmm else None,
                cluster_banks=cl_banks if use_gmm else None,
            )
            s_full = float(d_full.step_results[0].combined_step_score)
            s_trunc = float(d_trunc.step_results[0].combined_step_score)
            if not (math.isfinite(s_full) and math.isfinite(s_trunc)):
                return float("inf")
            diff = abs(s_full - s_trunc)
            if diff > max_diff:
                max_diff = diff
            if d_full.regime_cluster != d_trunc.regime_cluster or d_full.regime_unknown != d_trunc.regime_unknown:
                return float("inf")
    return float(max_diff)


def _build_regime_coverage_rows(
    wc: str,
    eval_df: pd.DataFrame,
    eval_records: Sequence[OnlineP4ACycleRecord],
    eval_p4a_by_group: Mapping[str, Sequence[OnlineP4ADecision]],
    is_post_shift: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Build per-machine, per-group coverage, missingness, cluster, and review-load table."""
    periods: list[tuple[str, np.ndarray]] = [("all", np.ones(len(eval_df), dtype=bool))]
    if is_post_shift is not None:
        periods.append(("pre_dec04", ~is_post_shift))
        periods.append(("post_dec04", is_post_shift))

    rows: list[dict[str, Any]] = []
    for g, mname in GROUP_SPECS:
        decs = eval_p4a_by_group[g]
        for pname, pmask in periods:
            idxs = np.flatnonzero(pmask)
            tot = len(idxs)
            sc_n = sum(1 for i in idxs if decs[int(i)].scorable)
            unsc_n = tot - sc_n
            unsc_reasons = Counter(decs[int(i)].miss_or_unscorable_reason for i in idxs if not decs[int(i)].scorable)
            reg_unk_n = sum(1 for i in idxs if decs[int(i)].regime_unknown)
            reg_fb_n = sum(1 for i in idxs if decs[int(i)].regime_fallback)
            unconf_n = sum(1 for i in idxs if decs[int(i)].unconfirmed_weak_signal)
            rev_n = sum(1 for i in idxs if decs[int(i)].review_flag)
            al_n = sum(1 for i in idxs if decs[int(i)].alarm)
            al_and_unk_n = sum(1 for i in idxs if decs[int(i)].alarm and decs[int(i)].regime_unknown)
            shift_n = sum(1 for i in idxs if decs[int(i)].recent_shift_applied)
            cl_counts = Counter(
                str(decs[int(i)].regime_cluster) if decs[int(i)].regime_cluster is not None else "fallback_or_na"
                for i in idxs
            )
            rows.append(
                {
                    "machine": wc,
                    "group": g,
                    "method": mname,
                    "period": pname,
                    "total_cycles": int(tot),
                    "scorable_n": int(sc_n),
                    "unscorable_n": int(unsc_n),
                    "coverage": round(float(sc_n) / float(tot), 6) if tot else 0.0,
                    "alarm_n": int(al_n),
                    "review_total_n": int(rev_n),
                    "review_rate_all": round(float(rev_n) / float(tot), 6) if tot else 0.0,
                    "review_rate_scorable": round(float(rev_n) / float(sc_n), 6) if sc_n else 0.0,
                    "regime_unknown_n": int(reg_unk_n),
                    "regime_fallback_n": int(reg_fb_n),
                    "unconfirmed_weak_n": int(unconf_n),
                    "alarm_with_regime_unknown_n": int(al_and_unk_n),
                    "recent_shift_applied_n": int(shift_n),
                    "unscorable_depress_missing_n": int(unsc_reasons["depress_start_not_detected"]),
                    "unscorable_bump_missing_n": int(unsc_reasons["p4a_bump_not_detected"]),
                    "unscorable_t_pre_missing_n": int(unsc_reasons["missing_t_pre"]),
                    "unscorable_zero_p4a_n": int(unsc_reasons["zero_p4a_fresh_samples"]),
                    "cluster_counts_json": str(dict(sorted(cl_counts.items()))),
                }
            )
    return rows


def run_online_p4a_experiment(cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Run complete dual-machine old-FP diagnosis, six-group online replay, and artifact export."""
    out_dir = _resolve(root, cfg["outputs"]["experiments_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = _configure_file_logger(out_dir / "verify.log")
    try:
        LOGGER.info("Starting dual-machine (CU308 + CU412) online P4A detection and regime study")
        tz_name = str(cfg["splits"]["plant_timezone"])
        wilson_z = float(cfg["calibration"]["wilson_z"])
        target_fa = float(cfg["calibration"]["target_fa_per_1000"])
        seed = int(cfg["seed"])

        all_forbidden_barcodes: set[str] = set()
        comparison_p4a_rows: list[dict[str, Any]] = []
        comparison_joint_rows: list[dict[str, Any]] = []
        events_p4a_rows: list[dict[str, Any]] = []
        events_joint_rows: list[dict[str, Any]] = []
        diag_crosstab_rows: list[dict[str, Any]] = []
        diag_detail_rows: list[dict[str, Any]] = []
        false_alarm_rows: list[dict[str, Any]] = []
        regime_cov_rows: list[dict[str, Any]] = []
        pending_regime_rows: list[dict[str, Any]] = []
        machine_metadata: dict[str, Any] = {}

        for m_idx, machine_key in enumerate(("cu308", "cu412")):
            df, channels, data_audit, bcs = load_machine_dataset(machine_key, cfg, root)
            all_forbidden_barcodes.update(bcs)
            wc = str(data_audit["workcenter"])
            proxy_tag = str(data_audit["proxy_pressure_tag"])
            proxy_is_sp = bool(data_audit["proxy_is_setpoint"])

            fit_df = df[df["split"] == "fit"].reset_index(drop=True)
            cal_df = df[df["split"] == "cal"].reset_index(drop=True)
            eval_df = df[df["split"] == "eval"].reset_index(drop=True)

            fit_cut = float(cal_df["meta_t_cure_start"].min())
            dev_cut = float(eval_df["meta_t_cure_start"].min())
            fit_channels = _slice_channels_strictly_before(channels, fit_cut)
            dev_channels = _slice_channels_strictly_before(channels, dev_cut)

            _, _, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_channels, proxy_tag)
            _, _, _, _, dp_t, dp_v = _extract_channel_arrays(dev_channels, proxy_tag)
            _, _, _, _, ep_t, ep_v = _extract_channel_arrays(channels, proxy_tag)

            timing = fit_nominal_timing(
                fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
                fp_t,
                fp_v,
                fv_t,
                fv_v,
                cfg,
            )

            fit_traces, fit_recs, cap_tau = _extract_fit_traces_and_cap(
                fit_df, fit_channels, proxy_tag, proxy_is_sp, timing, cfg
            )
            cal_traces, cal_recs = _extract_machine_traces_and_records(
                cal_df, dev_channels, proxy_tag, proxy_is_sp, timing, cap_tau, cfg
            )
            eval_traces, eval_recs = _extract_machine_traces_and_records(
                eval_df, channels, proxy_tag, proxy_is_sp, timing, cap_tau, cfg
            )

            fit_intr = _audit_online_intrusions(fit_df, fit_recs)
            cal_intr = _audit_online_intrusions(cal_df, cal_recs)
            eval_intr = _audit_online_intrusions(eval_df, eval_recs)
            if fit_intr["b_p4b_intrusions"] > 0 or cal_intr["b_p4b_intrusions"] > 0 or eval_intr["b_p4b_intrusions"] > 0:
                raise RuntimeError(f"{wc}: B/P4B intrusion detected inside online P4A records")

            m_seed = seed + 1009 * m_idx
            frozen_suite, cal_p4a, cal_joint, cal_early, cal_pending = fit_and_calibrate_online_suite(
                fit_recs,
                cal_recs,
                fit_traces,
                cal_traces,
                dp_t,
                dp_v,
                timing,
                cap_tau,
                cfg,
                seed=m_seed,
            )

            eval_inv_diff = _check_online_eval_perturbation_invariance(
                fit_df, cal_df, eval_df, channels, proxy_tag, proxy_is_sp, frozen_suite, cfg, m_seed
            )
            if eval_inv_diff != 0.0:
                raise RuntimeError(f"{wc}: eval perturbation invariance failed (diff={eval_inv_diff})")

            trunc_diff = _check_future_truncation_spotcheck(
                eval_df, eval_recs, channels, proxy_tag, proxy_is_sp, timing, frozen_suite, cfg
            )
            if trunc_diff > 1e-12:
                raise RuntimeError(f"{wc}: future truncation invariance spotcheck failed (diff={trunc_diff})")

            eval_p4a, eval_joint, eval_early, eval_pending = replay_online_suite(
                eval_recs, eval_traces, ep_t, ep_v, timing, frozen_suite, cfg
            )

            # Verify exact parity of Group A with direct p4a_md selected_pos_rise (mean_rise_c + traj_abs_dev_max_c).
            group_a_feats = [str(x) for x in cfg["online_p4a"]["group_a_features"]]
            ref_a_model, _ = fit_and_calibrate_p4a_detector(
                [r.p4a_end_record for r in fit_recs],
                [r.p4a_end_record for r in cal_recs],
                group_a_feats,
                "pos_rise",
                cfg,
            )
            ref_a_eval = score_p4a_detector([r.p4a_end_record for r in eval_recs], ref_a_model, cfg)
            group_a_parity_diff = max(
                _max_nested_diff(frozen_suite["group_a_frozen"], ref_a_model),
                _max_nested_diff(
                    [(d.scorable, d.alarm, d.cycle_score, d.threshold) for d in eval_p4a["A"]],
                    [(d.scorable, d.alarm, d.cycle_score, d.threshold) for d in ref_a_eval],
                ),
            )
            if group_a_parity_diff != 0.0:
                raise RuntimeError(f"{wc}: Group A parity check against p4a_md failed (diff={group_a_parity_diff})")

            post_shift_cutoff = cfg["splits"][machine_key].get("post_shift_cutoff")
            if post_shift_cutoff:
                cut_ts = pd.Timestamp(str(post_shift_cutoff), tz=ZoneInfo(tz_name))
                is_post_shift = (eval_df["start_dt_tz"] >= cut_ts).to_numpy()
            else:
                is_post_shift = None

            # 1. Old FP diagnosis (Group A frozen 2D baseline, strictly fit-only criteria).
            ct_rows, det_rows, diag_fit_bounds = _diagnose_old_false_alarms(
                wc, fit_recs, eval_df, eval_recs, eval_p4a["A"], is_post_shift, tz_name, cfg
            )
            diag_crosstab_rows.extend(ct_rows)
            diag_detail_rows.extend(det_rows)

            # 2. P4A-only comparison rows (Groups A-F).
            for g, mname in GROUP_SPECS:
                thr_g = float(frozen_suite["p4a_calibration"][g]["threshold"])
                comparison_p4a_rows.append(
                    _summarize_online_method_row(
                        wc=wc,
                        mode="p4a_only",
                        group=g,
                        method=mname,
                        fit_n=len(fit_df),
                        cal_decisions=cal_p4a[g],
                        eval_decisions=eval_p4a[g],
                        eval_df=eval_df,
                        is_post_shift=is_post_shift,
                        threshold=thr_g,
                        b_p4b_intrusions=eval_intr["b_p4b_intrusions"],
                        next_tire_intrusions=eval_intr["next_tire_intrusions"],
                        wilson_z=wilson_z,
                        target_fa=target_fa,
                    )
                )

            # 3. Joint (P4A + Early, separately calibrated) + early_only reference rows.
            cal_early_ad = [_branch_to_online_decision(d, r) for d, r in zip(cal_early, cal_recs, strict=True)]
            eval_early_ad = [_branch_to_online_decision(d, r) for d, r in zip(eval_early, eval_recs, strict=True)]
            comparison_joint_rows.append(
                _summarize_online_method_row(
                    wc=wc,
                    mode="early_only_ref",
                    group="EARLY",
                    method="dual_p4_early_only",
                    fit_n=len(fit_df),
                    cal_decisions=cal_early_ad,
                    eval_decisions=eval_early_ad,
                    eval_df=eval_df,
                    is_post_shift=is_post_shift,
                    threshold=float(frozen_suite["early_calibration"]["threshold_early_only"]),
                    b_p4b_intrusions=0,
                    next_tire_intrusions=0,
                    wilson_z=wilson_z,
                    target_fa=target_fa,
                )
            )
            for g, mname in GROUP_SPECS:
                j_thr = float(frozen_suite["joint_calibration"][g]["joint_threshold"])
                comparison_joint_rows.append(
                    _summarize_online_method_row(
                        wc=wc,
                        mode="joint_early_calibrated",
                        group=g,
                        method=f"{mname}_joint_early",
                        fit_n=len(fit_df),
                        cal_decisions=cal_joint[g],
                        eval_decisions=eval_joint[g],
                        eval_df=eval_df,
                        is_post_shift=is_post_shift,
                        threshold=j_thr,
                        b_p4b_intrusions=eval_intr["b_p4b_intrusions"],
                        next_tire_intrusions=eval_intr["next_tire_intrusions"],
                        wilson_z=wilson_z,
                        target_fa=target_fa,
                    )
                )

            # 4. Per-event tables (P4A-only and Joint).
            pos_indices = np.flatnonzero((eval_df["target_leak"] == 1).to_numpy())

            def _append_event_row(
                target_list: list[dict[str, Any]],
                row_p: pd.Series,
                rec_p: OnlineP4ACycleRecord,
                dec_p: OnlineP4ADecision,
            ) -> None:
                target_list.append(
                    {
                        "machine": wc,
                        "event_id": int(row_p["event_id"]),
                        "anon_cycle_idx": int(row_p["anon_cycle_idx"]),
                        "start_dt": str(row_p["meta_start_dt"]),
                        "p4a_confirmed": int(rec_p.p4a_confirmed),
                        "p4a_duration_s": round(float(rec_p.p4a_duration_s), 3)
                        if rec_p.p4a_duration_s is not None
                        else None,
                        "n_p4a_samples": int(len(rec_p.online_p4a_samples)),
                        "t_pre_temp_c": round(float(rec_p.t_pre_temp_c), 3)
                        if math.isfinite(rec_p.t_pre_temp_c)
                        else None,
                        "group": dec_p.group,
                        "method": dec_p.method,
                        "scorable": int(dec_p.scorable),
                        "hit": int(dec_p.alarm),
                        "trigger_phase": dec_p.trigger_phase,
                        "trigger_signal": dec_p.trigger_signal,
                        "first_alarm_rel_cure_s": round(float(dec_p.first_alarm_rel_cure_s), 3)
                        if dec_p.first_alarm_rel_cure_s is not None
                        else None,
                        "first_alarm_rel_dep_s": round(float(dec_p.first_alarm_rel_dep_s), 3)
                        if dec_p.first_alarm_rel_dep_s is not None
                        else None,
                        "sec_before_p4a_end": round(float(dec_p.sec_before_p4a_end), 3)
                        if dec_p.sec_before_p4a_end is not None
                        else None,
                        "samples_until_alarm": dec_p.samples_until_alarm,
                        "actual_observable_dt": _format_local_dt(dec_p.first_alarm_t_sec, tz_name)
                        if dec_p.alarm
                        else "",
                        "cycle_score": round(float(dec_p.cycle_score), 6)
                        if math.isfinite(dec_p.cycle_score)
                        else None,
                        "threshold": round(float(dec_p.threshold), 6) if dec_p.threshold is not None else None,
                        "regime_cluster": dec_p.regime_cluster,
                        "regime_unknown": int(dec_p.regime_unknown),
                        "unconfirmed_weak_signal": int(dec_p.unconfirmed_weak_signal),
                        "review_reasons": dec_p.review_reasons,
                        "miss_or_unscorable_reason": dec_p.miss_or_unscorable_reason,
                    }
                )

            for pos_i in pos_indices:
                ii = int(pos_i)
                row_p = eval_df.iloc[ii]
                rec_p = eval_recs[ii]
                for g, _ in GROUP_SPECS:
                    _append_event_row(events_p4a_rows, row_p, rec_p, eval_p4a[g][ii])
                _append_event_row(events_joint_rows, row_p, rec_p, eval_early_ad[ii])
                for g, _ in GROUP_SPECS:
                    _append_event_row(events_joint_rows, row_p, rec_p, eval_joint[g][ii])

            # 5. False alarm details across all groups (P4A-only + Joint + early_only).
            norm_indices = np.flatnonzero((eval_df["target_leak"] == 0).to_numpy())
            fa_series: list[tuple[str, Sequence[OnlineP4ADecision]]] = [("p4a_only", eval_p4a[g]) for g, _ in GROUP_SPECS]
            fa_series.append(("early_only_ref", eval_early_ad))
            fa_series.extend([("joint_early_calibrated", eval_joint[g]) for g, _ in GROUP_SPECS])
            for mode_lbl, decs in fa_series:
                for ni in norm_indices:
                    ii = int(ni)
                    d_i = decs[ii]
                    if not d_i.alarm:
                        continue
                    r_i = eval_df.iloc[ii]
                    period = (
                        ("post_dec04" if bool(is_post_shift[ii]) else "pre_dec04")
                        if is_post_shift is not None
                        else "all"
                    )
                    false_alarm_rows.append(
                        {
                            "machine": wc,
                            "mode": mode_lbl,
                            "group": d_i.group,
                            "method": d_i.method,
                            "period": period,
                            "anon_cycle_idx": int(r_i["anon_cycle_idx"]),
                            "start_dt": str(r_i["meta_start_dt"]),
                            "trigger_phase": d_i.trigger_phase,
                            "trigger_signal": d_i.trigger_signal,
                            "first_alarm_rel_cure_s": round(float(d_i.first_alarm_rel_cure_s), 3)
                            if d_i.first_alarm_rel_cure_s is not None
                            else None,
                            "first_alarm_rel_dep_s": round(float(d_i.first_alarm_rel_dep_s), 3)
                            if d_i.first_alarm_rel_dep_s is not None
                            else None,
                            "sec_before_p4a_end": round(float(d_i.sec_before_p4a_end), 3)
                            if d_i.sec_before_p4a_end is not None
                            else None,
                            "n_p4a_samples": int(d_i.n_p4a_samples),
                            "samples_until_alarm": d_i.samples_until_alarm,
                            "cycle_score": round(float(d_i.cycle_score), 6),
                            "threshold": round(float(d_i.threshold), 6) if d_i.threshold is not None else None,
                            "regime_cluster": d_i.regime_cluster,
                            "regime_unknown": int(d_i.regime_unknown),
                            "regime_reason": d_i.regime_reason,
                            "recent_shift_applied": int(d_i.recent_shift_applied),
                            "is_post_downtime": bool(r_i["meta_is_post_downtime"]),
                            "is_post_recording_break": bool(r_i["meta_is_post_recording_break"]),
                        }
                    )

            # 6. Regime review load and coverage table.
            regime_cov_rows.extend(
                _build_regime_coverage_rows(wc, eval_df, eval_recs, eval_p4a, is_post_shift)
            )

            # 7. Pending candidate regimes (never auto-promoted).
            for split_lbl, pend_map in (("cal", cal_pending), ("eval", eval_pending)):
                for grp_lbl, precs in pend_map.items():
                    for pr in precs:
                        pending_regime_rows.append(
                            {
                                "machine": wc,
                                "split": split_lbl,
                                "group": grp_lbl,
                                "pending_id": int(pr.pending_id),
                                "start_anon_cycle_idx": int(pr.start_cycle_idx),
                                "end_anon_cycle_idx": int(pr.end_cycle_idx),
                                "start_dt": _format_local_dt(pr.start_t_sec, tz_name),
                                "end_dt": _format_local_dt(pr.end_t_sec, tz_name),
                                "n_cycles": int(pr.n_cycles),
                                "trigger_reason": pr.trigger_reason,
                                "mean_t_pre_c": round(pr.mean_t_pre_c, 3) if math.isfinite(pr.mean_t_pre_c) else None,
                                "mean_depress_rel_s": round(pr.mean_depress_rel_s, 3)
                                if math.isfinite(pr.mean_depress_rel_s)
                                else None,
                                "auto_promoted": bool(pr.auto_promoted),
                                "requires_process_change_record": bool(pr.requires_process_change_record),
                                "requires_independent_leak_check": bool(pr.requires_independent_leak_check),
                                "status": pr.status,
                            }
                        )

            gmm = frozen_suite["gmm_model"]
            machine_metadata[wc] = {
                "data_audit": data_audit,
                "nominal_timing": timing.to_dict(),
                "online_p4a_cap_tau_s": round(float(cap_tau), 3),
                "group_a_features": list(frozen_suite["group_a_frozen"]["feature_names"]),
                "online_base_2d_features": [str(x) for x in cfg["online_p4a"]["base_2d_features"]],
                "group_a_p4a_md_parity_max_abs_diff": float(group_a_parity_diff),
                "diagnosis_fit_bounds": diag_fit_bounds,
                "gmm_summary": {
                    "active_features": gmm["active_features"],
                    "constant_guards": gmm["constant_guards"],
                    "dropped_features": gmm["dropped_features"],
                    "selected_k": int(gmm["selected_k"]),
                    "cluster_fit_counts": gmm["cluster_fit_counts"],
                    "valid_cluster_banks": sorted(int(k) for k in frozen_suite["cluster_banks_2d"].keys()),
                    "log_density_threshold": round(float(gmm["log_density_threshold"]), 6),
                    "bic_table": gmm["bic_table"],
                },
                "group_c_fitted_buckets": sorted(frozen_suite["global_bank_exp"]["buckets"].keys()),
                "two_tier_scales_f": frozen_suite["two_tier_scales_f"],
                "early_calibration": frozen_suite["early_calibration"],
                "p4a_calibration": frozen_suite["p4a_calibration"],
                "joint_calibration": frozen_suite["joint_calibration"],
                "intrusions": {
                    "fit": fit_intr,
                    "cal": cal_intr,
                    "eval": eval_intr,
                },
                "anti_leakage": {
                    "fit_positive_count": 0,
                    "cal_positive_count": 0,
                    "eval_perturbation_max_abs_diff": float(eval_inv_diff),
                    "future_truncation_spotcheck_max_abs_diff": float(trunc_diff),
                },
            }

        # Export all CSV, YAML, and JSON artifacts.
        pd.DataFrame(comparison_p4a_rows).to_csv(out_dir / "comparison_p4a.csv", index=False, encoding="utf-8")
        pd.DataFrame(comparison_joint_rows).to_csv(out_dir / "comparison_joint.csv", index=False, encoding="utf-8")
        pd.DataFrame(events_p4a_rows).to_csv(out_dir / "events_p4a.csv", index=False, encoding="utf-8")
        pd.DataFrame(events_joint_rows).to_csv(out_dir / "events_joint.csv", index=False, encoding="utf-8")
        pd.DataFrame(diag_crosstab_rows).to_csv(
            out_dir / "false_alarm_diagnosis_crosstab.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(
            diag_detail_rows,
            columns=[
                "machine",
                "period",
                "target_leak",
                "event_id",
                "anon_cycle_idx",
                "start_dt",
                "confirm_dt",
                "scorable",
                "unscorable_reason",
                "depress_detected",
                "p4a_confirmed",
                "n_p4a_samples",
                "pre30_fresh_n",
                "t_pre_age_s",
                "first_sample_tau_s",
                "last_sample_tau_s",
                "p4a_duration_s",
                "t_pre_temp_c",
                "t_pre_robust_z",
                "pre_level_dir",
                "pre_level_deviated",
                "mean_rise_c",
                "traj_delta_dev_max_c",
                "traj_abs_dev_max_c",
                "max_rise_c",
                "p4a_rel_rise_abnormal",
                "crosstab_cell",
                "group_a_score",
                "group_a_threshold",
                "group_a_alarm",
                "is_post_downtime",
                "is_post_recording_break",
            ],
        ).to_csv(out_dir / "false_alarm_diagnosis_details.csv", index=False, encoding="utf-8")
        pd.DataFrame(
            false_alarm_rows,
            columns=[
                "machine",
                "mode",
                "group",
                "method",
                "period",
                "anon_cycle_idx",
                "start_dt",
                "trigger_phase",
                "trigger_signal",
                "first_alarm_rel_cure_s",
                "first_alarm_rel_dep_s",
                "sec_before_p4a_end",
                "n_p4a_samples",
                "samples_until_alarm",
                "cycle_score",
                "threshold",
                "regime_cluster",
                "regime_unknown",
                "regime_reason",
                "recent_shift_applied",
                "is_post_downtime",
                "is_post_recording_break",
            ],
        ).to_csv(out_dir / "false_alarms_online.csv", index=False, encoding="utf-8")
        pd.DataFrame(regime_cov_rows).to_csv(out_dir / "regime_review_coverage.csv", index=False, encoding="utf-8")
        pd.DataFrame(
            pending_regime_rows,
            columns=[
                "machine",
                "split",
                "group",
                "pending_id",
                "start_anon_cycle_idx",
                "end_anon_cycle_idx",
                "start_dt",
                "end_dt",
                "n_cycles",
                "trigger_reason",
                "mean_t_pre_c",
                "mean_depress_rel_s",
                "auto_promoted",
                "requires_process_change_record",
                "requires_independent_leak_check",
                "status",
            ],
        ).to_csv(out_dir / "pending_regimes.csv", index=False, encoding="utf-8")

        (out_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

        metadata = {
            "experiment": "online_p4a_v1",
            "study_positioning": "retrospective_offline_replay_only",
            "git_head": _read_git_head(root),
            "config_sha256": _canonical_json_sha256(cfg),
            "versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pyarrow.__version__,
                "pyyaml": yaml.__version__,
            },
            "pending_regimes_total": int(len(pending_regime_rows)),
            "machines": machine_metadata,
        }
        _write_json(out_dir / "run_metadata.json", metadata)

        privacy = _scan_output_privacy(out_dir, all_forbidden_barcodes)
        metadata["privacy_scan"] = privacy
        _write_json(out_dir / "run_metadata.json", metadata)
        if privacy["barcode_file_hits"] > 0 or privacy["xlsx_filename_file_hits"] > 0:
            raise RuntimeError(f"Privacy scan failed on exported artifacts: {privacy}")

        # Log concise, structured, plain-text summaries for verification.
        LOGGER.info("=== OLD FP DIAGNOSIS CROSSTAB (FIT-ONLY CRITERIA) ===")
        for r in diag_crosstab_rows:
            LOGGER.info(
                "%s %-22s tot=%4d sc=%4d unsc=%3d | PN_RN=%4d PN_RA=%3d PD_RN=%3d PD_RA=%3d | pre<p01=%3d pre>p99=%3d | n0=%2d n1=%3d n2=%3d n3=%3d n4+=%3d | tpre_p50=%s mr_p50=%s td_p50=%s ta_p50=%s",
                r["machine"],
                r["subset"],
                r["total_cycles"],
                r["scorable_n"],
                r["unscorable_n"],
                r["cell_pre_norm_rise_norm"],
                r["cell_pre_norm_rise_abn"],
                r["cell_pre_dev_rise_norm"],
                r["cell_pre_dev_rise_abn"],
                r["pre_below_p01_n"],
                r["pre_above_p99_n"],
                r["p4a_n0_count"],
                r["p4a_n1_count"],
                r["p4a_n2_count"],
                r["p4a_n3_count"],
                r["p4a_n4plus_count"],
                r["t_pre_p50"],
                r["mean_rise_p50"],
                r["traj_dev_p50"],
                r["traj_abs_dev_p50"],
            )

        LOGGER.info("=== OLD FP & EVENT DIAGNOSIS DETAILS ===")
        for dr in diag_detail_rows:
            LOGGER.info(
                "%s %-10s leak=%d ev=%d cyc=%4d dt=%s sc=%d n=%d pre30=%d dur=%s t1=%s tN=%s tpre=%s(%s) mr=%s td=%s ta=%s mx=%s cell=%-28s score=%s thr=%s al=%d pdt=%d prb=%d",
                dr["machine"],
                dr["period"],
                dr["target_leak"],
                dr["event_id"],
                dr["anon_cycle_idx"],
                dr["start_dt"],
                int(dr["scorable"]),
                dr["n_p4a_samples"],
                dr["pre30_fresh_n"],
                dr["p4a_duration_s"],
                dr["first_sample_tau_s"],
                dr["last_sample_tau_s"],
                dr["t_pre_temp_c"],
                dr["pre_level_dir"],
                dr["mean_rise_c"],
                dr["traj_delta_dev_max_c"],
                dr["traj_abs_dev_max_c"],
                dr["max_rise_c"],
                dr["crosstab_cell"],
                dr["group_a_score"],
                dr["group_a_threshold"],
                int(dr["group_a_alarm"]),
                int(dr["is_post_downtime"]),
                int(dr["is_post_recording_break"]),
            )

        LOGGER.info("=== REGIME REVIEW & COVERAGE BREAKDOWN ===")
        for rc in regime_cov_rows:
            if rc["period"] != "all" or rc["group"] in ("A", "B", "D", "E", "F"):
                LOGGER.info(
                    "%s %-10s %-22s tot=%4d sc=%4d cov=%.4f rev=%4d(%.4f) unk=%4d fb=%4d wk=%3d al=%3d al+unk=%3d sh=%4d cl=%s",
                    rc["machine"],
                    rc["period"],
                    rc["method"],
                    rc["total_cycles"],
                    rc["scorable_n"],
                    rc["coverage"],
                    rc["review_total_n"],
                    rc["review_rate_all"],
                    rc["regime_unknown_n"],
                    rc["regime_fallback_n"],
                    rc["unconfirmed_weak_n"],
                    rc["alarm_n"],
                    rc["alarm_with_regime_unknown_n"],
                    rc["recent_shift_applied_n"],
                    rc["cluster_counts_json"],
                )

        LOGGER.info("=== GMM & CALIBRATION SUMMARY ===")
        for wc, mm in machine_metadata.items():
            gs = mm["gmm_summary"]
            LOGGER.info(
                "%s group_a=%s parity=%.1e cap_tau=%.2fs gmm_k=%d clusters=%s active=%s const_guards=%s ld_thr=%.4f inv=%.1e trunc=%.1e intr_eval=%s",
                wc,
                mm["group_a_features"],
                mm["group_a_p4a_md_parity_max_abs_diff"],
                mm["online_p4a_cap_tau_s"],
                gs["selected_k"],
                gs["cluster_fit_counts"],
                gs["active_features"],
                list(gs["constant_guards"].keys()),
                gs["log_density_threshold"],
                mm["anti_leakage"]["eval_perturbation_max_abs_diff"],
                mm["anti_leakage"]["future_truncation_spotcheck_max_abs_diff"],
                mm["intrusions"]["eval"],
            )
            LOGGER.info("%s diag_fit_bounds=%s", wc, mm["diagnosis_fit_bounds"])
            LOGGER.info("%s group_c_buckets=%s", wc, mm["group_c_fitted_buckets"])
            LOGGER.info("%s two_tier_scales_f=%s", wc, mm["two_tier_scales_f"])

        LOGGER.info("=== P4A-ONLY COMPARISON (GROUPS A-F) ===")
        for r in comparison_p4a_rows:
            LOGGER.info(
                "%s %-22s cov=%.4f cal_fp=%d/%d eval_fp=%3d/%4d (all=%6.2f sc=%6.2f /1000) pre=%s post=%s hits=%d/%d rev=%d(unk=%d,wk=%d,al+unk=%d) med_dep=%s med_lead=%s thr=%s",
                r["machine"],
                r["method"],
                r["eval_coverage"],
                r["cal_fp"],
                r["cal_scorable_n"],
                r["eval_fp"],
                r["eval_normal_scorable_n"],
                r["eval_fa_per_1000_all"] if r["eval_fa_per_1000_all"] is not None else float("nan"),
                r["eval_fa_per_1000_scorable"] if r["eval_fa_per_1000_scorable"] is not None else float("nan"),
                f"{r['eval_fp_pre_shift']}/{r['eval_norm_pre_shift_scorable_n']}" if r["eval_fp_pre_shift"] is not None else "n/a",
                f"{r['eval_fp_post_shift']}/{r['eval_norm_post_shift_scorable_n']}" if r["eval_fp_post_shift"] is not None else "n/a",
                r["event_hits"],
                r["eval_pos_events"],
                r["eval_review_total_n"],
                r["eval_regime_unknown_n"],
                r["eval_unconfirmed_weak_n"],
                r["eval_alarm_with_regime_unknown_n"],
                r["median_event_first_alarm_rel_dep_s"],
                r["median_event_sec_before_p4a_end"],
                r["threshold"],
            )

        LOGGER.info("=== JOINT (P4A + EARLY, SEPARATELY CALIBRATED) COMPARISON ===")
        for r in comparison_joint_rows:
            LOGGER.info(
                "%s %-34s cov=%.4f cal_fp=%d/%d eval_fp=%3d/%4d (all=%6.2f sc=%6.2f /1000) pre=%s post=%s hits=%d/%d rev=%d med_lead=%s thr=%s",
                r["machine"],
                r["method"],
                r["eval_coverage"],
                r["cal_fp"],
                r["cal_scorable_n"],
                r["eval_fp"],
                r["eval_normal_scorable_n"],
                r["eval_fa_per_1000_all"] if r["eval_fa_per_1000_all"] is not None else float("nan"),
                r["eval_fa_per_1000_scorable"] if r["eval_fa_per_1000_scorable"] is not None else float("nan"),
                f"{r['eval_fp_pre_shift']}/{r['eval_norm_pre_shift_scorable_n']}" if r["eval_fp_pre_shift"] is not None else "n/a",
                f"{r['eval_fp_post_shift']}/{r['eval_norm_post_shift_scorable_n']}" if r["eval_fp_post_shift"] is not None else "n/a",
                r["event_hits"],
                r["eval_pos_events"],
                r["eval_review_total_n"],
                r["median_event_sec_before_p4a_end"],
                r["threshold"],
            )

        LOGGER.info("=== PER-EVENT P4A TIMING (GROUPS A-F) ===")
        for er in events_p4a_rows:
            LOGGER.info(
                "%s ev=%d cyc=%4d dt=%s dur=%s n=%d %-22s sc=%d hit=%d dep_s=%s lead_s=%s sig=%s unk=%d wk=%d score=%s thr=%s",
                er["machine"],
                er["event_id"],
                er["anon_cycle_idx"],
                er["start_dt"],
                er["p4a_duration_s"],
                er["n_p4a_samples"],
                er["method"],
                er["scorable"],
                er["hit"],
                er["first_alarm_rel_dep_s"],
                er["sec_before_p4a_end"],
                er["trigger_signal"],
                er["regime_unknown"],
                er["unconfirmed_weak_signal"],
                er["cycle_score"],
                er["threshold"],
            )

        LOGGER.info("=== PER-EVENT JOINT TIMING (EARLY + A-F) ===")
        for er in events_joint_rows:
            LOGGER.info(
                "%s ev=%d cyc=%4d %-34s hit=%d phase=%-10s cure_s=%s dep_s=%s lead_s=%s sig=%s score=%s thr=%s",
                er["machine"],
                er["event_id"],
                er["anon_cycle_idx"],
                er["method"],
                er["hit"],
                er["trigger_phase"],
                er["first_alarm_rel_cure_s"],
                er["first_alarm_rel_dep_s"],
                er["sec_before_p4a_end"],
                er["trigger_signal"],
                er["cycle_score"],
                er["threshold"],
            )

        LOGGER.info("=== PENDING CANDIDATE REGIMES (NEVER AUTO-PROMOTED) ===")
        for pr in pending_regime_rows:
            LOGGER.info(
                "%s %s grp=%s id=%d cyc=%d..%d n=%d reason=%s tpre=%s auto=%s status=%s",
                pr["machine"],
                pr["split"],
                pr["group"],
                pr["pending_id"],
                pr["start_anon_cycle_idx"],
                pr["end_anon_cycle_idx"],
                pr["n_cycles"],
                pr["trigger_reason"],
                pr["mean_t_pre_c"],
                pr["auto_promoted"],
                pr["status"],
            )

        LOGGER.info("Completed online_p4a experiment cleanly; privacy_scan=%s", privacy)
        return {
            "output_dir": str(out_dir),
            "comparison_p4a": comparison_p4a_rows,
            "comparison_joint": comparison_joint_rows,
            "events_p4a": events_p4a_rows,
            "events_joint": events_joint_rows,
            "diagnosis_crosstab": diag_crosstab_rows,
            "diagnosis_details": diag_detail_rows,
            "regime_coverage": regime_cov_rows,
            "pending_regimes": pending_regime_rows,
            "metadata": metadata,
        }
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()
