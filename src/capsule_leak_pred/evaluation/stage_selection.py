"""End-to-end A-E stage feature selection evaluation, rolling folds, diagnostics, and export.

Implements exact baseline verification (Group A), segmented temperature (Group B),
causal early P2/P3 branches (Group C), pressure/valve alignment and timing (Group D),
dimensionality/cone-MD verification (Group E), matched-denominator & identical-cutoff
ablations, rolling time-forward walk-forward folds with event isolation, CU412 shift
stress tests, and transparent frozen primary policy selection.
"""

from __future__ import annotations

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

from capsule_leak_pred.features.stage_selection import (
    ExtractedStageData,
    MachineTelemetry,
    STAGE_FEATURE_SPECS,
    assert_scope_allowed,
    build_feature_registry,
    extract_machine_features,
    fit_stage_reference,
    load_machine_telemetry,
    run_decimation_sensitivity,
)
from capsule_leak_pred.models.stage_selection import (
    FittedVariantDetector,
    ScoredCyclesResult,
    fit_and_calibrate_variant,
    prune_redundant_features_fit_only,
    score_variant_cycles,
)

LOGGER = logging.getLogger(__name__)


def assign_leak_events(
    starts: np.ndarray,
    y: np.ndarray,
    gap_sec: float = 21600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster positive cycles (y == 1) into events separated by > gap_sec.

    Returns ``(event_ids, is_first_tire, pos_seq)`` aligned with input rows.
    Non-positive rows receive ``event_id = 0``, ``is_first_tire = False``, ``pos_seq = 0``.
    """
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    return max(0.0, center - half), min(1.0, center + half)


def compute_eval_metrics(
    df: pd.DataFrame,
    scored: ScoredCyclesResult,
    eval_mask: np.ndarray,
    event_ids: np.ndarray,
    is_first_tire: np.ndarray,
    pos_seq: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    detector: FittedVariantDetector | None = None,
) -> dict[str, Any]:
    """Compute complete operational, event-level, timing, and uncertainty metrics on eval_mask."""
    z = float(cfg["calibration"]["wilson_z"])
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    y = df["y"].to_numpy(dtype=np.int64)
    days = df["day"].to_numpy(dtype=np.int64)
    dates = df["date"].to_numpy(dtype=object)
    restart = df["p0_restart_flag"].to_numpy(dtype=np.float64) == 1.0
    uncertain = (df["p4a_boundary_uncertain"].to_numpy(dtype=bool)) | (
        df["p1_abnormal_dur_flag"].to_numpy(dtype=np.float64) == 1.0
    )

    pos = eval_mask & (y == 1)
    norm = eval_mask & (y == 0)
    o_cls = eval_mask & (y == -1)

    norm_n = int(np.sum(norm))
    norm_sc = int(np.sum(norm & scored.scorable))
    norm_unsc = norm_n - norm_sc
    fp = int(np.sum(norm & scored.alarm))
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    ci_lo, ci_hi = wilson_ci(fp, norm_sc, z)

    pos_n = int(np.sum(pos))
    pos_sc = int(np.sum(pos & scored.scorable))
    det = int(np.sum(pos & scored.alarm))
    pos_miss_unsc = int(np.sum(pos & (~scored.scorable)))
    missed_seqs = [int(pos_seq[i]) for i in np.flatnonzero(pos & (~scored.alarm))]

    eval_ev_ids = np.unique(event_ids[pos & (event_ids > 0)])
    n_events = int(eval_ev_ids.size)
    hit_ev_ids = np.unique(event_ids[pos & scored.alarm & (event_ids > 0)])
    events_hit = int(hit_ev_ids.size)
    first_mask = pos & is_first_tire
    n_first = int(np.sum(first_mask))
    first_hit = int(np.sum(first_mask & scored.alarm))
    fh_lo, fh_hi = wilson_ci(first_hit, n_first, z)

    o_n = int(np.sum(o_cls))
    o_sc = int(np.sum(o_cls & scored.scorable))
    o_hit = int(np.sum(o_cls & scored.alarm))

    restart_norm = int(np.sum(norm & restart))
    restart_fp = int(np.sum(norm & restart & scored.alarm))
    steady_norm = int(np.sum(norm & (~restart)))
    steady_fp = int(np.sum(norm & (~restart) & scored.alarm))

    # Worst calendar day among normal scorable cycles.
    worst_day = -1
    worst_date = ""
    worst_day_fp = 0
    worst_day_sc = 0
    worst_day_rate = 0.0
    for d in np.unique(days[norm]):
        m_d = norm & (days == d)
        sc_d = int(np.sum(m_d & scored.scorable))
        fp_d = int(np.sum(m_d & scored.alarm))
        rate_d = (1000.0 * fp_d / float(sc_d)) if sc_d > 0 else 0.0
        if (fp_d, rate_d) > (worst_day_fp, worst_day_rate) or worst_day < 0:
            worst_day = int(d)
            worst_date = str(dates[np.flatnonzero(m_d)[0]])
            worst_day_fp = fp_d
            worst_day_sc = sc_d
            worst_day_rate = rate_d

    # Timing metrics on detected positives.
    hit_pos_idx = np.flatnonzero(pos & scored.alarm)
    rel_t0_vals = scored.first_alarm_rel_t0_s[hit_pos_idx]
    rel_t0_fin = rel_t0_vals[np.isfinite(rel_t0_vals)]
    lead_vals = scored.lead_to_p4a_end_s[hit_pos_idx]
    lead_fin = lead_vals[np.isfinite(lead_vals)]
    hit_labels = [str(scored.timing_label[i]) for i in hit_pos_idx]
    early_pre_t0_hits = sum(1 for lbl in hit_labels if lbl == "causal_online_pre_t0")
    delayed_or_retro_hits = sum(
        1 for lbl in hit_labels if lbl.startswith("delayed") or lbl.startswith("retrospective")
    )
    if hit_labels:
        vals_u, cnts_u = np.unique(hit_labels, return_counts=True)
        dom_timing = str(vals_u[int(np.argmax(cnts_u))])
    else:
        dom_timing = "none"

    sc_eval = eval_mask & scored.scorable
    fb_rate = float(np.sum(sc_eval & scored.fallback_used) / float(np.sum(sc_eval))) if np.any(sc_eval) else 0.0
    rank_ok = bool(scored.rank_resolution_sufficient)
    meets_budget = bool(rank_ok and math.isfinite(fp_rate) and fp_rate <= target_fp)

    return {
        "cal_n_scorable": int(detector.cal_n_scorable) if detector is not None else 0,
        "cal_rank": int(detector.cal_rank) if detector is not None else 0,
        "rank_resolution_sufficient": rank_ok,
        "threshold": round(float(scored.threshold), 6) if math.isfinite(scored.threshold) else float("nan"),
        "positive": pos_n,
        "pos_scorable": pos_sc,
        "detected": det,
        "pos_missing": pos_miss_unsc,
        "events": n_events,
        "events_hit": events_hit,
        "first_tires": n_first,
        "first_hit": first_hit,
        "first_hit_rate": round(first_hit / float(n_first), 4) if n_first else float("nan"),
        "first_hit_ci_low": round(fh_lo, 4) if math.isfinite(fh_lo) else float("nan"),
        "first_hit_ci_high": round(fh_hi, 4) if math.isfinite(fh_hi) else float("nan"),
        "missed_pos_seqs": ",".join(str(x) for x in missed_seqs),
        "normal": norm_n,
        "scorable": norm_sc,
        "unscorable": norm_unsc,
        "fp": fp,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_low_per_1000": round(1000.0 * ci_lo, 4) if math.isfinite(ci_lo) else float("nan"),
        "fp_ci_high_per_1000": round(1000.0 * ci_hi, 4) if math.isfinite(ci_hi) else float("nan"),
        "meets_fp_budget": meets_budget,
        "review_burden": int(fp + det + o_hit),
        "context_uncertain_n": int(np.sum(eval_mask & uncertain)),
        "restart_normal": restart_norm,
        "restart_fp": restart_fp,
        "steady_normal": steady_norm,
        "steady_fp": steady_fp,
        "eval_o_total": o_n,
        "eval_o_scorable": o_sc,
        "eval_o_hit": o_hit,
        "worst_day": worst_day,
        "worst_date": worst_date,
        "worst_day_fp": worst_day_fp,
        "worst_day_scorable": worst_day_sc,
        "worst_day_fp_per_1000": round(worst_day_rate, 4),
        "median_alarm_rel_t0_s": round(float(np.median(rel_t0_fin)), 3) if rel_t0_fin.size else float("nan"),
        "median_lead_to_p4a_end_s": round(float(np.median(lead_fin)), 3) if lead_fin.size else float("nan"),
        "early_pre_t0_hits": int(early_pre_t0_hits),
        "delayed_or_retro_hits": int(delayed_or_retro_hits),
        "dominant_timing_label": dom_timing,
        "fallback_rate": round(fb_rate, 6),
    }


def compute_identical_cutoff_ablation(
    extracted: ExtractedStageData,
    detector: FittedVariantDetector,
    full_scored: ScoredCyclesResult,
    base_independent_scored: ScoredCyclesResult | None,
    eval_mask: np.ndarray,
    event_ids: np.ndarray,
    is_first_tire: np.ndarray,
    cfg: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Test whether added branch(es) provide genuine incremental evidence beyond threshold shift."""
    if detector.base_branch_count is None:
        return None
    df = extracted.frame
    y = df["y"].to_numpy(dtype=np.int64)
    pos = eval_mask & (y == 1)
    norm = eval_mask & (y == 0)
    first_pos = pos & is_first_tire

    ablated = score_variant_cycles(
        extracted,
        detector,
        cfg,
        threshold_override=detector.threshold,
        max_active_branches=detector.base_branch_count,
    )

    # Check 2: exact identical-cutoff comparison (full vs base-only at shared threshold).
    full_pos = int(np.sum(pos & full_scored.alarm))
    abl_pos = int(np.sum(pos & ablated.alarm))
    full_first = int(np.sum(first_pos & full_scored.alarm))
    abl_first = int(np.sum(first_pos & ablated.alarm))
    full_fp = int(np.sum(norm & full_scored.alarm))
    abl_fp = int(np.sum(norm & ablated.alarm))

    # Common scorable intersection vs coverage-only added cycles.
    common_norm = norm & full_scored.scorable & ablated.scorable
    added_cov_norm = norm & full_scored.scorable & (~ablated.scorable)
    common_pos = pos & full_scored.scorable & ablated.scorable
    added_cov_pos = pos & full_scored.scorable & (~ablated.scorable)

    common_pos_delta = int(np.sum(common_pos & full_scored.alarm)) - int(np.sum(common_pos & ablated.alarm))
    cov_only_pos_hits = int(np.sum(added_cov_pos & full_scored.alarm))
    common_fp_delta = int(np.sum(common_norm & full_scored.alarm)) - int(np.sum(common_norm & ablated.alarm))
    cov_only_fp = int(np.sum(added_cov_norm & full_scored.alarm))

    # Timing gain on commonly detected positives at shared cutoff.
    both_hit = pos & full_scored.alarm & ablated.alarm
    if np.any(both_hit):
        dt = ablated.first_alarm_rel_t0_s[both_hit] - full_scored.first_alarm_rel_t0_s[both_hit]
        dt_fin = dt[np.isfinite(dt)]
        med_time_gain = float(np.median(dt_fin)) if dt_fin.size else 0.0
        n_earlier = int(np.sum(dt_fin > 0.5))
    else:
        med_time_gain = 0.0
        n_earlier = 0

    alarms_identical = bool(
        np.array_equal(full_scored.alarm[eval_mask], ablated.alarm[eval_mask])
        and n_earlier == 0
    )
    has_beneficial_evidence = bool(
        (not alarms_identical)
        and (
            (full_pos - abl_pos > 0)
            or (n_earlier > 0 and med_time_gain > 0.0)
        )
    )
    has_coverage_only_gain = bool(
        alarms_identical and int(np.sum(added_cov_norm)) > 0 and cov_only_fp == 0
    )

    # Check 1: matched-denominator comparison against independent baseline (A_r20).
    ind_common_norm = 0
    ind_base_fp_common = 0
    ind_ext_fp_common = 0
    ind_base_pos_common = 0
    ind_ext_pos_common = 0
    if base_independent_scored is not None:
        m_n = norm & full_scored.scorable & base_independent_scored.scorable
        m_p = pos & full_scored.scorable & base_independent_scored.scorable
        ind_common_norm = int(np.sum(m_n))
        ind_base_fp_common = int(np.sum(m_n & base_independent_scored.alarm))
        ind_ext_fp_common = int(np.sum(m_n & full_scored.alarm))
        ind_base_pos_common = int(np.sum(m_p & base_independent_scored.alarm))
        ind_ext_pos_common = int(np.sum(m_p & full_scored.alarm))

    return {
        "machine": extracted.machine,
        "variant": detector.name,
        "group": detector.group,
        "scorer": detector.scorer,
        "base_branch_count": int(detector.base_branch_count),
        "shared_threshold": round(float(detector.threshold), 6) if math.isfinite(detector.threshold) else float("nan"),
        "full_pos_hits": full_pos,
        "ablated_pos_hits_shared_cut": abl_pos,
        "delta_pos_hits_shared_cut": full_pos - abl_pos,
        "full_first_hits": full_first,
        "ablated_first_hits_shared_cut": abl_first,
        "delta_first_hits_shared_cut": full_first - abl_first,
        "full_fp": full_fp,
        "ablated_fp_shared_cut": abl_fp,
        "delta_fp_shared_cut": full_fp - abl_fp,
        "common_norm_n": int(np.sum(common_norm)),
        "added_cov_norm_n": int(np.sum(added_cov_norm)),
        "common_pos_delta_shared_cut": common_pos_delta,
        "cov_only_pos_hits_shared_cut": cov_only_pos_hits,
        "common_fp_delta_shared_cut": common_fp_delta,
        "cov_only_fp_shared_cut": cov_only_fp,
        "median_timing_gain_s_shared_cut": round(med_time_gain, 3),
        "n_pos_earlier_shared_cut": n_earlier,
        "alarms_identical_at_shared_cut": alarms_identical,
        "has_genuine_incremental_evidence": has_beneficial_evidence,
        "has_coverage_only_gain": has_coverage_only_gain,
        "matched_vs_r20_common_norm": ind_common_norm,
        "matched_vs_r20_base_fp": ind_base_fp_common,
        "matched_vs_r20_ext_fp": ind_ext_fp_common,
        "matched_vs_r20_base_pos": ind_base_pos_common,
        "matched_vs_r20_ext_pos": ind_ext_pos_common,
    }


def run_case_diagnostics(
    extracted_by_mc: Mapping[str, ExtractedStageData],
    fixed_scored_by_mc: Mapping[str, Mapping[str, ScoredCyclesResult]],
    fixed_det_by_mc: Mapping[str, Mapping[str, FittedVariantDetector]],
    cfg: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Generate CU109 FP anatomy, CU119 4-tire cluster vs 729 normals, and CU308 coverage splits."""
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])
    valve_lift = float(cfg["stages"]["valve_lift_pct"])

    # 1. CU109 r30 266-FP anatomy.
    cu109_rows: list[dict[str, Any]] = []
    if "CU109" in extracted_by_mc:
        ext = extracted_by_mc["CU109"]
        df = ext.frame
        r30_sc = fixed_scored_by_mc["CU109"]["A_r30"]
        r30_thr = float(r30_sc.threshold)
        eval_norm = (df["day"].to_numpy() >= eval_start) & (df["y"].to_numpy() == 0)
        fp_mask = eval_norm & r30_sc.alarm
        fp_idx = np.flatnonzero(fp_mask)
        tr_rise = ext.p4a_traces["temp_rise"]
        tr_valve = ext.p4a_traces["valve"]

        sec_counts = {s: 0 for s in range(31)}
        valve_ge3_before_or_at = 0
        for i in fp_idx:
            hits = np.flatnonzero(np.isfinite(tr_rise[i]) & (tr_rise[i] > r30_thr))
            if hits.size:
                u0 = int(hits[0])
                sec_counts[u0] += 1
                v_pre = tr_valve[i, : u0 + 1]
                if np.any(np.isfinite(v_pre) & (v_pre >= valve_lift)):
                    valve_ge3_before_or_at += 1

        cu109_rows.append(
            {
                "metric": "A_r30_eval_norm_fp_total",
                "value": int(fp_idx.size),
                "detail": f"threshold={r30_thr:.4f}C",
            }
        )
        cu109_rows.append(
            {
                "metric": "A_r30_fp_sec25_to_30_counts",
                "value": int(sum(sec_counts[s] for s in range(25, 31))),
                "detail": ",".join(f"s{s}:{sec_counts[s]}" for s in range(25, 31)),
            }
        )
        cu109_rows.append(
            {
                "metric": "A_r30_fp_valve_ge3_at_or_before_cross",
                "value": int(valve_ge3_before_or_at),
                "detail": f"frac={valve_ge3_before_or_at / max(1, fp_idx.size):.4f}",
            }
        )
        for vname in ("A_r20", "B_r30_traj", "B_r30_gated_max", "B_r30_gated_traj", "D_pprog_gated", "D_plus_valve_comp", "E_2d_cone_md"):
            if vname in fixed_scored_by_mc["CU109"]:
                sc = fixed_scored_by_mc["CU109"][vname]
                rem_fp = int(np.sum(fp_mask & sc.alarm))
                tot_fp = int(np.sum(eval_norm & sc.alarm))
                cu109_rows.append(
                    {
                        "metric": f"variant_{vname}_fp_on_r30_fp_set",
                        "value": rem_fp,
                        "detail": f"total_eval_fp={tot_fp},eliminated_of_r30_fp={int(fp_idx.size) - rem_fp}",
                    }
                )

    # 2. CU119 Nov 14 cluster vs 729 similar normal tires.
    cu119_rows: list[dict[str, Any]] = []
    if "CU119" in extracted_by_mc:
        ext = extracted_by_mc["CU119"]
        df = ext.frame
        y = df["y"].to_numpy()
        days = df["day"].to_numpy()
        ev_ids, is_first, pos_seq = assign_leak_events(df["start_sec"].to_numpy(), y, gap_sec)
        eval_valid = (days >= eval_start) & df["anchor_valid"].to_numpy(dtype=bool)
        eval_norm = (days >= eval_start) & (y == 0) & df["anchor_valid"].to_numpy(dtype=bool)
        tr_rise = ext.p4a_traces["temp_rise"]
        tr_valve = ext.p4a_traces["valve"]

        # Valve >= 3% in [0, 30] across valid eval cycles.
        v_ge3_eval = int(np.sum(eval_valid & np.any(np.isfinite(tr_valve) & (tr_valve >= valve_lift), axis=1)))

        # First second reaching >= 5 C.
        first_5c = np.full(len(df), np.nan, dtype=np.float64)
        for i in np.flatnonzero(df["anchor_valid"].to_numpy(dtype=bool)):
            hits = np.flatnonzero(np.isfinite(tr_rise[i]) & (tr_rise[i] >= 5.0))
            if hits.size:
                first_5c[i] = float(hits[0])

        sim_norm = eval_norm & np.isfinite(first_5c) & (first_5c >= 22.0) & (first_5c <= 24.0)
        sim_norm_n = int(np.sum(sim_norm))

        # Summary row for the 729 similar normal tires.
        cu119_rows.append(
            {
                "cohort": "similar_normal_5c_sec22_24",
                "pos_seq": 0,
                "date": "eval_all",
                "event_id": 0,
                "is_first_tire": False,
                "n_cycles": sim_norm_n,
                "eval_valid_n": int(np.sum(eval_valid)),
                "eval_valve_ge3_n": v_ge3_eval,
                "r20_c": round(float(np.nanmedian(df.loc[sim_norm, "p4a_r20_max_c"])), 3) if sim_norm_n else float("nan"),
                "r30_c": round(float(np.nanmedian(df.loc[sim_norm, "p4a_r30_max_c"])), 3) if sim_norm_n else float("nan"),
                "first_5c_tau_s": round(float(np.nanmedian(first_5c[sim_norm])), 2) if sim_norm_n else float("nan"),
                "r30_traj_dev_c": round(float(np.nanmedian(df.loc[sim_norm, "p4a_r30_traj_dev_max_c"])), 3) if sim_norm_n else float("nan"),
                "pprog_30_dev_c": round(float(np.nanmedian(df.loc[sim_norm, "p4a_pprog_dev_max_30_c"])), 3) if sim_norm_n else float("nan"),
                "pprog_30_p95_c": round(float(np.nanquantile(df.loc[sim_norm, "p4a_pprog_dev_max_30_c"].dropna(), 0.95)), 3) if sim_norm_n else float("nan"),
                "tp_lead_s": round(float(np.nanmedian(df.loc[sim_norm, "p4a_tp_lead_s"])), 3) if sim_norm_n else float("nan"),
                "tp_lead_p95_s": round(float(np.nanquantile(df.loc[sim_norm, "p4a_tp_lead_s"].dropna(), 0.95)), 3) if df.loc[sim_norm, "p4a_tp_lead_s"].notna().sum() else float("nan"),
                "press_at_onset_ratio": round(float(np.nanmedian(df.loc[sim_norm, "p4a_press_at_t_onset_ratio"])), 4) if df.loc[sim_norm, "p4a_press_at_t_onset_ratio"].notna().sum() else float("nan"),
                "press_weighted_c": round(float(np.nanmedian(df.loc[sim_norm, "p4a_press_weighted_rise_30_c"])), 3) if sim_norm_n else float("nan"),
                "p2b_resid_med_c": round(float(np.nanmedian(df.loc[sim_norm, "p2b_temp_resid_med_c"])), 3) if df.loc[sim_norm, "p2b_temp_resid_med_c"].notna().sum() else float("nan"),
                "p3b_online_slope_c": round(float(np.nanmedian(df.loc[sim_norm, "p3b_online_slope_c"])), 3) if df.loc[sim_norm, "p3b_online_slope_c"].notna().sum() else float("nan"),
                "hit_by_A_r20": int(np.sum(sim_norm & fixed_scored_by_mc["CU119"]["A_r20"].alarm)),
                "hit_by_D_pprog_gated": int(np.sum(sim_norm & fixed_scored_by_mc["CU119"]["D_pprog_gated"].alarm)),
                "hit_by_C_p2_only": int(np.sum(sim_norm & fixed_scored_by_mc["CU119"]["C_p2_only"].alarm)),
            }
        )

        for i in np.flatnonzero((days >= eval_start) & (y == 1)):
            cu119_rows.append(
                {
                    "cohort": "eval_positive",
                    "pos_seq": int(pos_seq[i]),
                    "date": str(df.at[i, "date"]),
                    "event_id": int(ev_ids[i]),
                    "is_first_tire": bool(is_first[i]),
                    "n_cycles": 1,
                    "eval_valid_n": int(np.sum(eval_valid)),
                    "eval_valve_ge3_n": v_ge3_eval,
                    "r20_c": round(float(df.at[i, "p4a_r20_max_c"]), 3),
                    "r30_c": round(float(df.at[i, "p4a_r30_max_c"]), 3),
                    "first_5c_tau_s": float(first_5c[i]),
                    "r30_traj_dev_c": round(float(df.at[i, "p4a_r30_traj_dev_max_c"]), 3),
                    "pprog_30_dev_c": round(float(df.at[i, "p4a_pprog_dev_max_30_c"]), 3),
                    "pprog_30_p95_c": float("nan"),
                    "tp_lead_s": float(df.at[i, "p4a_tp_lead_s"]),
                    "tp_lead_p95_s": float("nan"),
                    "press_at_onset_ratio": round(float(df.at[i, "p4a_press_at_t_onset_ratio"]), 4)
                    if math.isfinite(float(df.at[i, "p4a_press_at_t_onset_ratio"]))
                    else float("nan"),
                    "press_weighted_c": round(float(df.at[i, "p4a_press_weighted_rise_30_c"]), 3)
                    if math.isfinite(float(df.at[i, "p4a_press_weighted_rise_30_c"]))
                    else float("nan"),
                    "p2b_resid_med_c": round(float(df.at[i, "p2b_temp_resid_med_c"]), 3)
                    if math.isfinite(float(df.at[i, "p2b_temp_resid_med_c"]))
                    else float("nan"),
                    "p3b_online_slope_c": round(float(df.at[i, "p3b_online_slope_c"]), 3)
                    if math.isfinite(float(df.at[i, "p3b_online_slope_c"]))
                    else float("nan"),
                    "hit_by_A_r20": int(fixed_scored_by_mc["CU119"]["A_r20"].alarm[i]),
                    "hit_by_D_pprog_gated": int(fixed_scored_by_mc["CU119"]["D_pprog_gated"].alarm[i]),
                    "hit_by_C_p2_only": int(fixed_scored_by_mc["CU119"]["C_p2_only"].alarm[i]),
                }
            )

    # 3. CU308 early vs waiting-for-first-temp coverage split.
    cu308_rows: list[dict[str, Any]] = []
    if "CU308" in extracted_by_mc:
        ext = extracted_by_mc["CU308"]
        df = ext.frame
        y = df["y"].to_numpy()
        days = df["day"].to_numpy()
        eval_norm = (days >= eval_start) & (y == 0)
        eval_pos = (days >= eval_start) & (y == 1)
        has_r20 = df["p4a_r20_max_c"].notna().to_numpy(dtype=bool)
        has_r30 = df["p4a_r30_max_c"].notna().to_numpy(dtype=bool)
        cohorts = [
            ("early_temp_0_20", has_r20),
            ("late_only_temp_21_30", (~has_r20) & has_r30),
            ("no_temp_0_30_or_no_anchor", ~has_r30),
        ]
        for vname in ("A_r20", "A_r30", "A_split", "A_split_trend", "B_r20_late_cov_fallback", "B_split_r20_gated_traj", "D_split_r20_pprog_gated", "E_2d_cone_md"):
            if vname not in fixed_scored_by_mc["CU308"]:
                continue
            sc = fixed_scored_by_mc["CU308"][vname]
            for cname, cmask in cohorts:
                n_norm = int(np.sum(eval_norm & cmask))
                n_sc = int(np.sum(eval_norm & cmask & sc.scorable))
                n_fp = int(np.sum(eval_norm & cmask & sc.alarm))
                n_pos = int(np.sum(eval_pos & cmask))
                n_det = int(np.sum(eval_pos & cmask & sc.alarm))
                cu308_rows.append(
                    {
                        "variant": vname,
                        "cohort": cname,
                        "normal_total": n_norm,
                        "normal_scorable": n_sc,
                        "normal_fp": n_fp,
                        "positive_total": n_pos,
                        "positive_detected": n_det,
                    }
                )

    return {
        "cu109_fp_diagnostic": pd.DataFrame(cu109_rows),
        "cu119_cluster_diagnostic": pd.DataFrame(cu119_rows),
        "cu308_coverage_diagnostic": pd.DataFrame(cu308_rows),
    }


def verify_group_a_baselines(
    fixed_metrics_df: pd.DataFrame,
    diagnostics: Mapping[str, pd.DataFrame],
    root: Path,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Verify exact reproduction of documented Group A baselines and report any deviations."""
    exp_cfg = cfg["baseline_expected"]
    name_map = {"r20": "A_r20", "r30": "A_r30", "split": "A_split", "split_trend": "A_split_trend"}
    rows: list[dict[str, Any]] = []

    for mc in ("CU109", "CU119", "CU308"):
        mc_exp = exp_cfg.get(mc, {})
        for short_name, exp_vals in mc_exp.items():
            vname = name_map[short_name]
            sub = fixed_metrics_df[(fixed_metrics_df["machine"] == mc) & (fixed_metrics_df["variant"] == vname)]
            if sub.empty:
                rows.append(
                    {
                        "machine": mc,
                        "baseline": short_name,
                        "status": "MISSING",
                        "deviations": "variant_not_found",
                    }
                )
                continue
            r = sub.iloc[0]
            devs: list[str] = []
            for key, expected_v in exp_vals.items():
                actual_v = int(r[key])
                if actual_v != int(expected_v):
                    devs.append(f"{key}:actual={actual_v}_vs_exp={expected_v}")
            rows.append(
                {
                    "machine": mc,
                    "baseline": short_name,
                    "detected": int(r["detected"]),
                    "positive": int(r["positive"]),
                    "fp": int(r["fp"]),
                    "scorable": int(r["scorable"]),
                    "normal": int(r["normal"]),
                    "threshold": float(r["threshold"]),
                    "status": "EXACT_MATCH" if not devs else "DEVIATION",
                    "deviations": ";".join(devs) if devs else "none",
                }
            )

    # Check CU109 and CU119 documented diagnostic checks.
    d109 = diagnostics["cu109_fp_diagnostic"]
    if not d109.empty:
        row_sec = d109[d109["metric"] == "A_r30_fp_sec25_to_30_counts"]
        row_v = d109[d109["metric"] == "A_r30_fp_valve_ge3_at_or_before_cross"]
        exp_sec = ",".join(f"s{25+k}:{v}" for k, v in enumerate(exp_cfg["cu109_r30_fp_sec25_30_counts"]))
        act_sec = str(row_sec.iloc[0]["detail"]) if not row_sec.empty else ""
        act_v = int(row_v.iloc[0]["value"]) if not row_v.empty else -1
        exp_v = int(exp_cfg["cu109_r30_fp_valve_ge3_count"])
        devs_d: list[str] = []
        if act_sec != exp_sec:
            devs_d.append(f"sec25_30:{act_sec}_vs_{exp_sec}")
        if act_v != exp_v:
            devs_d.append(f"valve_ge3:{act_v}_vs_{exp_v}")
        rows.append(
            {
                "machine": "CU109",
                "baseline": "r30_fp_anatomy",
                "detected": act_v,
                "positive": exp_v,
                "fp": int(row_sec.iloc[0]["value"]) if not row_sec.empty else 0,
                "scorable": 266,
                "normal": 2914,
                "threshold": float("nan"),
                "status": "EXACT_MATCH" if not devs_d else "DEVIATION",
                "deviations": ";".join(devs_d) if devs_d else "none",
            }
        )

    d119 = diagnostics["cu119_cluster_diagnostic"]
    if not d119.empty:
        sim = d119[d119["cohort"] == "similar_normal_5c_sec22_24"].iloc[0]
        pos_d = d119[d119["cohort"] == "eval_positive"]
        nov14 = pos_d[pos_d["date"] == "2026-11-14"]
        act_5c = [int(x) for x in nov14["first_5c_tau_s"].iloc[:3].tolist() if math.isfinite(x)]
        exp_5c = [int(x) for x in exp_cfg["cu119_cluster_5c_seconds"]]
        devs_119: list[str] = []
        if act_5c != exp_5c:
            devs_119.append(f"cluster_5c:{act_5c}_vs_{exp_5c}")
        if int(sim["n_cycles"]) != int(exp_cfg["cu119_norm_5c_22_24_count"]):
            devs_119.append(f"norm_5c_22_24:{int(sim['n_cycles'])}_vs_{exp_cfg['cu119_norm_5c_22_24_count']}")
        if int(sim["eval_valve_ge3_n"]) != int(exp_cfg["cu119_eval_valve_ge3_count"]):
            devs_119.append(f"valve_ge3:{int(sim['eval_valve_ge3_n'])}_vs_{exp_cfg['cu119_eval_valve_ge3_count']}")
        rows.append(
            {
                "machine": "CU119",
                "baseline": "cluster_5c_anatomy",
                "detected": int(sim["n_cycles"]),
                "positive": int(exp_cfg["cu119_norm_5c_22_24_count"]),
                "fp": int(sim["eval_valve_ge3_n"]),
                "scorable": int(sim["eval_valid_n"]),
                "normal": 2787,
                "threshold": float("nan"),
                "status": "EXACT_MATCH" if not devs_119 else "DEVIATION",
                "deviations": ";".join(devs_119) if devs_119 else "none",
            }
        )

    return pd.DataFrame(rows)


def build_rolling_fold_assignments(
    starts: np.ndarray,
    days: np.ndarray,
    y: np.ndarray,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Assign every cycle with day >= first_eval to exactly one rolling fold with event isolation.

    Cross-boundary leak events (consecutive positives within event_gap_sec spanning a fold edge)
    are assigned intact to the fold containing their first tire, preventing event splitting,
    preventing double counting, and excluding ongoing event windows from later folds' fit/cal.
    """
    eval_starts = [int(d) for d in cfg["splits"]["rolling"]["eval_start_days"]]
    cal_days = int(cfg["splits"]["rolling"]["cal_days"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])
    event_ids, is_first, pos_seq = assign_leak_events(starts, y, gap_sec)

    n = len(days)
    cycle_fold = np.full(n, -1, dtype=np.int64)
    n_folds = len(eval_starts)

    def _calendar_fold(day_val: int) -> int:
        if day_val < eval_starts[0]:
            return -1
        for k in range(n_folds - 1):
            if eval_starts[k] <= day_val < eval_starts[k + 1]:
                return k
        return n_folds - 1

    for i in range(n):
        cycle_fold[i] = _calendar_fold(int(days[i]))

    # Re-assign any cross-boundary leak event intact to its first tire's fold.
    cross_boundary_events: set[int] = set()
    event_fold_map: dict[int, int] = {}
    event_span_sec: dict[int, tuple[int, int]] = {}
    for ev in np.unique(event_ids[event_ids > 0]):
        idx = np.flatnonzero(event_ids == ev)
        f_first = _calendar_fold(int(days[idx[0]]))
        f_all = {_calendar_fold(int(days[j])) for j in idx}
        event_fold_map[int(ev)] = f_first
        event_span_sec[int(ev)] = (int(np.min(starts[idx])), int(np.max(starts[idx])))
        if len(f_all) > 1:
            cross_boundary_events.add(int(ev))
            cycle_fold[idx] = f_first

    fold_specs: list[dict[str, Any]] = []
    for k, ev_start in enumerate(eval_starts):
        ev_end = eval_starts[k + 1] if k + 1 < n_folds else 999999
        cal_start = ev_start - cal_days
        # Identify any event assigned to fold >= k whose window overlaps pre-eval.
        blocked_pre = np.zeros(n, dtype=bool)
        isolated_cnt = 0
        for ev, ev_f in event_fold_map.items():
            if ev_f >= k:
                lo_s, hi_s = event_span_sec[ev]
                in_ev = (event_ids == ev) | ((starts >= lo_s) & (starts <= hi_s))
                if np.any(in_ev & (days < ev_start)):
                    isolated_cnt += 1
                blocked_pre |= in_ev
            elif ev in cross_boundary_events:
                lo_s, hi_s = event_span_sec[ev]
                blocked_pre |= (event_ids == ev) | ((starts >= lo_s) & (starts <= hi_s))

        fit_ideal = (days < cal_start) & (y == 0) & (~blocked_pre)
        cal_ideal = (days >= cal_start) & (days < ev_start) & (y == 0) & (~blocked_pre)
        fit_frozen = (days < int(cfg["splits"]["fixed"]["fit_end_day"])) & (y == 0)
        cal_frozen = (
            (days >= int(cfg["splits"]["fixed"]["fit_end_day"]))
            & (days < int(cfg["splits"]["fixed"]["cal_end_day"]))
            & (y == 0)
        )
        eval_mask = cycle_fold == k

        fold_specs.append(
            {
                "fold_id": k + 1,
                "eval_start_day": ev_start,
                "eval_end_day": ev_end,
                "cal_start_day": cal_start,
                "fit_ideal": fit_ideal,
                "cal_ideal": cal_ideal,
                "fit_frozen": fit_frozen,
                "cal_frozen": cal_frozen,
                "eval_mask": eval_mask,
                "cross_boundary_events_isolated": isolated_cnt,
            }
        )

    return cycle_fold, event_ids, is_first, pos_seq, fold_specs


def run_rolling_walk_forward(
    telemetry_by_mc: Mapping[str, MachineTelemetry],
    fixed_extracted_by_mc: Mapping[str, ExtractedStageData],
    variants: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run rolling time-forward development folds in frozen_baseline_fit and ideal_historical_labels modes."""
    dev_machines = [str(m) for m in cfg["scope"]["dev_machines"]]
    fold_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    hist_sel_rows: list[dict[str, Any]] = []

    # Cache pooled per-mode per-machine per-variant stitched predictions (unique cycles!).
    for mode in ("frozen_baseline_fit", "ideal_historical_labels"):
        per_fold_variant_metrics: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}

        for mc in dev_machines:
            tel = telemetry_by_mc[mc]
            cycle_fold, event_ids, is_first, pos_seq, fold_specs = build_rolling_fold_assignments(
                tel.starts, tel.days, tel.y, cfg
            )
            n = len(tel.starts)
            # Pre-extract per-fold features once per fold (strictly fit-fold reference!).
            fold_ext: dict[int, ExtractedStageData] = {}
            for fs in fold_specs:
                fid = int(fs["fold_id"])
                if mode == "frozen_baseline_fit":
                    fold_ext[fid] = fixed_extracted_by_mc[mc]
                else:
                    fit_m = fs["fit_ideal"]
                    if int(np.sum(fit_m)) < 10:
                        fold_ext[fid] = fixed_extracted_by_mc[mc]
                    else:
                        fref = fit_stage_reference(tel, fit_m, cfg)
                        fold_ext[fid] = extract_machine_features(tel, fref, cfg)

            for vcfg in variants:
                vname = str(vcfg["name"])
                vgroup = str(vcfg["group"])
                # Stitched unique-cycle arrays across all rolling eval folds.
                stitched_scores = np.full(n, np.nan, dtype=np.float64)
                stitched_scorable = np.zeros(n, dtype=bool)
                stitched_alarm = np.zeros(n, dtype=bool)
                stitched_fb = np.zeros(n, dtype=bool)
                stitched_branch = np.full(n, "none", dtype=object)
                stitched_stage = np.full(n, "none", dtype=object)
                stitched_rel_t0 = np.full(n, np.nan, dtype=np.float64)
                stitched_rel_start = np.full(n, np.nan, dtype=np.float64)
                stitched_lead = np.full(n, np.nan, dtype=np.float64)
                stitched_tlbl = np.full(n, "none", dtype=object)
                stitched_unsc = np.full(n, "", dtype=object)
                all_eval_mask = np.zeros(n, dtype=bool)
                min_cal_n = 10**9
                all_rank_ok = True
                fold_thresholds: list[float] = []

                for fs in fold_specs:
                    fid = int(fs["fold_id"])
                    ev_mask = fs["eval_mask"]
                    if not np.any(ev_mask):
                        continue
                    all_eval_mask |= ev_mask
                    fit_m = fs["fit_frozen"] if mode == "frozen_baseline_fit" else fs["fit_ideal"]
                    cal_m = fs["cal_frozen"] if mode == "frozen_baseline_fit" else fs["cal_ideal"]
                    ext = fold_ext[fid]
                    det = fit_and_calibrate_variant(ext, fit_m, cal_m, vcfg, cfg)
                    sc = score_variant_cycles(ext, det, cfg)
                    met = compute_eval_metrics(
                        ext.frame,
                        sc,
                        ev_mask,
                        event_ids,
                        is_first,
                        pos_seq,
                        cfg,
                        detector=det,
                    )
                    row = {
                        "mode": mode,
                        "machine": mc,
                        "fold_id": fid,
                        "eval_start_day": int(fs["eval_start_day"]),
                        "cross_boundary_isolated": int(fs["cross_boundary_events_isolated"]),
                        "variant": vname,
                        "group": vgroup,
                        "scorer": str(vcfg["scorer"]),
                        **met,
                    }
                    fold_rows.append(row)
                    per_fold_variant_metrics.setdefault(fid, {}).setdefault(vname, {})[mc] = row

                    # Stitch strictly non-overlapping eval_mask entries (every cycle counted once!).
                    stitched_scores[ev_mask] = sc.scores[ev_mask]
                    stitched_scorable[ev_mask] = sc.scorable[ev_mask]
                    stitched_alarm[ev_mask] = sc.alarm[ev_mask]
                    stitched_fb[ev_mask] = sc.fallback_used[ev_mask]
                    stitched_branch[ev_mask] = sc.first_alarm_branch[ev_mask]
                    stitched_stage[ev_mask] = sc.first_alarm_stage[ev_mask]
                    stitched_rel_t0[ev_mask] = sc.first_alarm_rel_t0_s[ev_mask]
                    stitched_rel_start[ev_mask] = sc.first_alarm_rel_start_s[ev_mask]
                    stitched_lead[ev_mask] = sc.lead_to_p4a_end_s[ev_mask]
                    stitched_tlbl[ev_mask] = sc.timing_label[ev_mask]
                    stitched_unsc[ev_mask] = sc.unscorable_reason[ev_mask]
                    min_cal_n = min(min_cal_n, int(det.cal_n_scorable))
                    all_rank_ok = all_rank_ok and bool(det.rank_resolution_sufficient)
                    if math.isfinite(det.threshold):
                        fold_thresholds.append(float(det.threshold))

                pooled_sc = ScoredCyclesResult(
                    scores=stitched_scores,
                    scorable=stitched_scorable,
                    alarm=stitched_alarm,
                    fallback_used=stitched_fb,
                    first_alarm_branch=stitched_branch,
                    first_alarm_stage=stitched_stage,
                    first_alarm_rel_t0_s=stitched_rel_t0,
                    first_alarm_rel_start_s=stitched_rel_start,
                    lead_to_p4a_end_s=stitched_lead,
                    timing_label=stitched_tlbl,
                    unscorable_reason=stitched_unsc,
                    threshold=float(np.median(fold_thresholds)) if fold_thresholds else float("nan"),
                    rank_resolution_sufficient=all_rank_ok,
                )
                pooled_met = compute_eval_metrics(
                    fixed_extracted_by_mc[mc].frame,
                    pooled_sc,
                    all_eval_mask,
                    event_ids,
                    is_first,
                    pos_seq,
                    cfg,
                    detector=None,
                )
                pooled_met["cal_n_scorable"] = int(min_cal_n) if min_cal_n < 10**9 else 0
                pooled_met["rank_resolution_sufficient"] = all_rank_ok
                pooled_rows.append(
                    {
                        "mode": mode,
                        "machine": mc,
                        "variant": vname,
                        "group": vgroup,
                        "scorer": str(vcfg["scorer"]),
                        **pooled_met,
                    }
                )

        # Strictly causal per-fold historical selection: Fold k inspects ONLY folds 1..k-1!
        fold_ids = sorted(per_fold_variant_metrics.keys())
        for fid in fold_ids:
            if fid == 1:
                chosen = "A_r20"
                reason = "fold_1_no_prior_leak_labels_prefixed_baseline"
            else:
                prior_fids = [f for f in fold_ids if f < fid]
                prior_only_metrics = {f: per_fold_variant_metrics[f] for f in prior_fids}
                chosen, reason = select_variant_from_prior_folds(
                    prior_only_metrics,
                    prior_fids,
                    dev_machines,
                    variants,
                    cfg,
                )
            # Record out-of-sample performance of the historically selected variant on Fold fid.
            for mc in dev_machines:
                m_row = per_fold_variant_metrics[fid].get(chosen, {}).get(mc)
                if m_row is not None:
                    hist_sel_rows.append(
                        {
                            "mode": mode,
                            "eval_fold_id": fid,
                            "selected_from_prior_folds": chosen,
                            "selection_reason": reason,
                            "machine": mc,
                            "detected": m_row["detected"],
                            "positive": m_row["positive"],
                            "first_hit": m_row["first_hit"],
                            "first_tires": m_row["first_tires"],
                            "fp": m_row["fp"],
                            "scorable": m_row["scorable"],
                            "fp_per_1000": m_row["fp_per_1000"],
                        }
                    )

    return pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows), pd.DataFrame(hist_sel_rows)


def select_variant_from_prior_folds(
    per_fold_metrics: Mapping[int, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    prior_fold_ids: Sequence[int],
    dev_machines: Sequence[str],
    variants: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[str, str]:
    """Select best variant strictly using pooled metrics from prior_fold_ids (< current fold)."""
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    if not prior_fold_ids:
        return "A_r20", "no_prior_folds_baseline"

    def _agg(vname: str) -> dict[str, Any]:
        tot_first = 0
        tot_ev = 0
        tot_det = 0
        worst_fp = 0.0
        rank_ok = True
        leads: list[float] = []
        per_mc_first: dict[str, int] = {}
        for mc in dev_machines:
            fp_sum = 0
            sc_sum = 0
            fh_sum = 0
            for fid in prior_fold_ids:
                r = per_fold_metrics.get(fid, {}).get(vname, {}).get(mc)
                if r is None:
                    continue
                fp_sum += int(r["fp"])
                sc_sum += int(r["scorable"])
                fh_sum += int(r["first_hit"])
                tot_ev += int(r["events_hit"])
                tot_det += int(r["detected"])
                rank_ok = rank_ok and bool(r["rank_resolution_sufficient"])
                if math.isfinite(float(r["median_lead_to_p4a_end_s"])):
                    leads.append(float(r["median_lead_to_p4a_end_s"]))
            per_mc_first[mc] = fh_sum
            tot_first += fh_sum
            rate = (1000.0 * fp_sum / float(sc_sum)) if sc_sum > 0 else float("inf")
            worst_fp = max(worst_fp, rate)
        return {
            "tot_first": tot_first,
            "tot_ev": tot_ev,
            "tot_det": tot_det,
            "worst_fp": worst_fp,
            "rank_ok": rank_ok,
            "med_lead": float(np.median(leads)) if leads else -999.0,
            "per_mc_first": per_mc_first,
        }

    base = _agg("A_r20")
    best_name = "A_r20"
    best_key = (
        base["tot_first"],
        base["tot_ev"],
        base["tot_det"],
        -round(base["worst_fp"], 1),
        round(base["med_lead"], 1),
        -1,
    )
    for vcfg in variants:
        vname = str(vcfg["name"])
        if vname == "A_r20":
            continue
        # Exclude retrospective_at_t0_anchor-only or delayed-only diagnostic variants from online primary.
        if vname in ("B_local_peak_delayed", "C_p3_at_t0_ref_only", "A_split_trend", "A_split_pre"):
            continue
        st = _agg(vname)
        if not st["rank_ok"] or st["worst_fp"] > target_fp:
            continue
        if any(st["per_mc_first"][mc] < base["per_mc_first"][mc] for mc in dev_machines):
            continue
        n_dim = sum(len(b) for b in vcfg["branches"])
        # Require non-trivial FP or hit improvement before paying extra dimensionality complexity.
        key = (
            st["tot_first"],
            st["tot_ev"],
            st["tot_det"],
            -round(st["worst_fp"], 1),
            round(st["med_lead"], 1),
            -n_dim,
        )
        if key > best_key:
            best_key = key
            best_name = vname
    reason = f"prior_folds_{list(prior_fold_ids)}_winner" if best_name != "A_r20" else "prior_folds_retained_baseline_A_r20"
    return best_name, reason


def choose_frozen_primary_policy(
    rolling_fold_df: pd.DataFrame,
    rolling_pooled_df: pd.DataFrame,
    ablations_df: pd.DataFrame,
    variants: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the frozen primary policy using strict cross-fold repeatability and incremental rules.

    Never optimizes on fixed evaluation; checks:
      1. Rank resolution sufficient & pooled FP/1000 <= 5.0 on every dev machine under frozen_baseline_fit.
      2. Zero first-tire regression on every dev machine vs A_r20.
      3. Non-artifactual incremental evidence at shared cutoff (when multi-branch).
      4. Repeated benefit (hits, FP reduction, or coverage rescue without FP/hit penalty) across >= 2 folds.
    Retains A_r20 baseline if no extended variant satisfies all criteria.
    """
    dev_machines = [str(m) for m in cfg["scope"]["dev_machines"]]
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    min_rep_folds = int(cfg["selection"]["min_repeat_folds_for_promotion"])

    frz = rolling_pooled_df[rolling_pooled_df["mode"] == "frozen_baseline_fit"]
    ideal = rolling_pooled_df[rolling_pooled_df["mode"] == "ideal_historical_labels"]
    frz_f = rolling_fold_df[rolling_fold_df["mode"] == "frozen_baseline_fit"]
    base_map = {
        mc: frz[(frz["variant"] == "A_r20") & (frz["machine"] == mc)].iloc[0]
        for mc in dev_machines
    }
    base_ideal_map = {
        mc: ideal[(ideal["variant"] == "A_r20") & (ideal["machine"] == mc)].iloc[0]
        for mc in dev_machines
    }

    ledger: list[dict[str, Any]] = []
    eligible: list[tuple[tuple[Any, ...], str, dict[str, Any]]] = []

    for vcfg in variants:
        vname = str(vcfg["name"])
        vgroup = str(vcfg["group"])
        sub = frz[frz["variant"] == vname]
        sub_i = ideal[ideal["variant"] == vname]
        if len(sub) < len(dev_machines) or len(sub_i) < len(dev_machines):
            ledger.append({"variant": vname, "group": vgroup, "decision": "REJECT", "reason": "incomplete_machines"})
            continue

        by_mc = {str(r["machine"]): r for _, r in sub.iterrows()}
        by_mc_i = {str(r["machine"]): r for _, r in sub_i.iterrows()}
        rank_ok = all(bool(by_mc[mc]["rank_resolution_sufficient"]) for mc in dev_machines)
        worst_fp = max(float(by_mc[mc]["fp_per_1000"]) for mc in dev_machines)
        worst_fp_ideal = max(float(by_mc_i[mc]["fp_per_1000"]) for mc in dev_machines)
        base_worst_fp_ideal = max(float(base_ideal_map[mc]["fp_per_1000"]) for mc in dev_machines)
        tot_fp = sum(int(by_mc[mc]["fp"]) for mc in dev_machines)
        tot_sc = sum(int(by_mc[mc]["scorable"]) for mc in dev_machines)
        tot_first = sum(int(by_mc[mc]["first_hit"]) for mc in dev_machines)
        tot_ev = sum(int(by_mc[mc]["events_hit"]) for mc in dev_machines)
        tot_det = sum(int(by_mc[mc]["detected"]) for mc in dev_machines)
        base_first = sum(int(base_map[mc]["first_hit"]) for mc in dev_machines)
        base_det = sum(int(base_map[mc]["detected"]) for mc in dev_machines)
        base_fp = sum(int(base_map[mc]["fp"]) for mc in dev_machines)
        base_sc = sum(int(base_map[mc]["scorable"]) for mc in dev_machines)
        first_degraded = [mc for mc in dev_machines if int(by_mc[mc]["first_hit"]) < int(base_map[mc]["first_hit"])]
        det_degraded = [mc for mc in dev_machines if int(by_mc[mc]["detected"]) < int(base_map[mc]["detected"])]
        ideal_first_degraded = [mc for mc in dev_machines if int(by_mc_i[mc]["first_hit"]) < int(base_ideal_map[mc]["first_hit"])]
        ideal_fp_blowup = [
            mc
            for mc in dev_machines
            if float(by_mc_i[mc]["fp_per_1000"]) > max(target_fp, float(base_ideal_map[mc]["fp_per_1000"]) + 2.0)
        ]

        # Check identical-cutoff incremental evidence if multi-branch (must change positive hits or timing!).
        abl_sub = ablations_df[ablations_df["variant"] == vname] if not ablations_df.empty else pd.DataFrame()
        has_inc = True if abl_sub.empty else bool(abl_sub["has_genuine_incremental_evidence"].any())
        has_cov_only = False if abl_sub.empty else bool(abl_sub["has_coverage_only_gain"].any())
        # Check if any alarm is purely retrospective/delayed diagnostic.
        is_diag_only = vname in ("B_local_peak_delayed", "C_p3_at_t0_ref_only", "A_split_trend", "A_split_pre")

        # Count how many rolling folds show strict non-coverage-padding improvement over A_r20.
        improved_folds = 0
        for fid in sorted(frz_f["fold_id"].unique()):
            f_v = frz_f[(frz_f["fold_id"] == fid) & (frz_f["variant"] == vname)]
            f_b = frz_f[(frz_f["fold_id"] == fid) & (frz_f["variant"] == "A_r20")]
            if len(f_v) < len(dev_machines) or len(f_b) < len(dev_machines):
                continue
            v_hit_f = int(f_v["detected"].sum())
            b_hit_f = int(f_b["detected"].sum())
            v_fp_f = int(f_v["fp"].sum())
            b_fp_f = int(f_b["fp"].sum())
            no_worse = (v_hit_f >= b_hit_f) and (v_fp_f <= b_fp_f)
            strictly_better = (v_hit_f > b_hit_f) or (v_fp_f < b_fp_f)
            if no_worse and strictly_better:
                improved_folds += 1

        leads = [float(by_mc[mc]["median_lead_to_p4a_end_s"]) for mc in dev_machines if math.isfinite(float(by_mc[mc]["median_lead_to_p4a_end_s"]))]
        med_lead = float(np.median(leads)) if leads else -999.0
        n_dim = sum(len(b) for b in vcfg["branches"])

        reasons: list[str] = []
        if not rank_ok:
            reasons.append("insufficient_cal_rank_resolution")
        if not math.isfinite(worst_fp) or worst_fp > target_fp:
            reasons.append(f"worst_fp_per1000={worst_fp:.2f}_gt_{target_fp:.1f}")
        if first_degraded:
            reasons.append(f"first_hit_degraded:{','.join(first_degraded)}")
        if det_degraded:
            reasons.append(f"detected_degraded:{','.join(det_degraded)}")
        if ideal_first_degraded:
            reasons.append(f"ideal_rolling_first_degraded:{','.join(ideal_first_degraded)}")
        if vname != "A_r20" and ideal_fp_blowup:
            reasons.append(f"ideal_rolling_fp_unstable:{','.join(ideal_fp_blowup)}")
        if not has_inc:
            reasons.append("coverage_only_no_shared_cutoff_alarm_gain" if has_cov_only else "no_incremental_evidence_at_shared_cutoff")
        if is_diag_only:
            reasons.append("diagnostic_or_retrospective_anchor_branch")
        if vname != "A_r20" and improved_folds < min_rep_folds:
            reasons.append(f"gain_not_repeated_across_folds({improved_folds}<{min_rep_folds})")

        summary_stats = {
            "variant": vname,
            "group": vgroup,
            "scorer": str(vcfg["scorer"]),
            "tot_first_hit": tot_first,
            "tot_events_hit": tot_ev,
            "tot_detected": tot_det,
            "tot_fp": tot_fp,
            "tot_scorable": tot_sc,
            "worst_dev_fp_per_1000": round(worst_fp, 4) if math.isfinite(worst_fp) else float("nan"),
            "worst_ideal_fp_per_1000": round(worst_fp_ideal, 4) if math.isfinite(worst_fp_ideal) else float("nan"),
            "median_lead_s": round(med_lead, 3),
            "improved_folds_vs_r20": improved_folds,
            "has_incremental_evidence": has_inc,
            "has_coverage_only_gain": has_cov_only,
            "delta_first_vs_r20": tot_first - base_first,
            "delta_det_vs_r20": tot_det - base_det,
            "delta_fp_vs_r20": tot_fp - base_fp,
            "delta_scorable_vs_r20": tot_sc - base_sc,
            "complexity_dim": n_dim,
        }

        if not reasons or vname == "A_r20":
            status = "BASELINE_ELIGIBLE" if vname == "A_r20" else "CANDIDATE_ELIGIBLE"
            ledger.append({**summary_stats, "decision": status, "reason": "passed_all_promotion_gates" if not reasons else ";".join(reasons)})
            if not reasons:
                rank_key = (
                    tot_first,
                    tot_ev,
                    tot_det,
                    -tot_fp,
                    tot_sc,
                    med_lead,
                    -n_dim,
                )
                eligible.append((rank_key, vname, summary_stats))
        else:
            ledger.append({**summary_stats, "decision": "REJECT", "reason": ";".join(reasons)})

    if eligible:
        eligible.sort(key=lambda item: item[0], reverse=True)
        winner_name = eligible[0][1]
        winner_stats = eligible[0][2]
        rationale = (
            f"Promoted {winner_name} over baseline A_r20: passed <=5/1000 FP on all dev machines, "
            f"zero first-tire regression, genuine incremental evidence at shared cutoff, "
            f"and repeated benefit across {winner_stats['improved_folds_vs_r20']}/4 rolling folds."
            if winner_name != "A_r20"
            else "Retained baseline A_r20 as frozen primary policy: no extended variant delivered repeated cross-fold gains without violating FP budget, first-tire protection, or shared-cutoff evidence rules."
        )
    else:
        winner_name = "A_r20"
        winner_stats = next(row for row in ledger if row["variant"] == "A_r20")
        rationale = "Retained baseline A_r20 as frozen primary policy by fallback rule."

    for row in ledger:
        if row["variant"] == winner_name:
            row["decision"] = "FROZEN_PRIMARY"

    return {
        "frozen_primary_variant": winner_name,
        "rationale": rationale,
        "winner_summary": winner_stats,
        "variant_ledger": ledger,
    }


def run_cu412_shift_stress(
    cu412_extracted: ExtractedStageData,
    primary_vcfg: Mapping[str, Any],
    variants: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate frozen primary and key variants on CU412 pre/post Dec 4 plus shift recalibration."""
    df = cu412_extracted.frame
    days = df["day"].to_numpy(dtype=np.int64)
    y = df["y"].to_numpy(dtype=np.int64)
    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    shift_day = int(cfg["splits"]["cu412_shift_day"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])

    fit_mask = (days < fit_end) & (y == 0)
    cal_mask = (days >= fit_end) & (days < cal_end) & (y == 0)
    event_ids, is_first, pos_seq = assign_leak_events(df["start_sec"].to_numpy(), y, gap_sec)

    key_names = {
        str(primary_vcfg["name"]),
        "A_r20",
        "A_r30",
        "A_split",
        "A_split_trend",
        "B_r30_traj",
        "B_r30_gated_traj",
        "B_split_r20_gated_traj",
        "B_r20_late_cov_fallback",
        "C_B_plus_p2",
        "D_pprog_gated",
        "D_split_r20_pprog_gated",
        "E_2d_cone_md",
    }
    eval_variants = [v for v in variants if str(v["name"]) in key_names]

    stress_rows: list[dict[str, Any]] = []
    recal_rows: list[dict[str, Any]] = []

    for vcfg in eval_variants:
        vname = str(vcfg["name"])
        det = fit_and_calibrate_variant(cu412_extracted, fit_mask, cal_mask, vcfg, cfg)
        sc = score_variant_cycles(cu412_extracted, det, cfg)
        for seg_name, seg_mask in (
            ("pre_dec4", (days >= eval_start) & (days < shift_day)),
            ("post_dec4", days >= shift_day),
            ("all_eval", days >= eval_start),
        ):
            met = compute_eval_metrics(df, sc, seg_mask, event_ids, is_first, pos_seq, cfg, detector=det)
            stress_rows.append(
                {
                    "machine": "CU412",
                    "segment": seg_name,
                    "variant": vname,
                    "is_frozen_primary": vname == str(primary_vcfg["name"]),
                    **met,
                }
            )

        # Post-Dec-4 pilot short-window and contamination stress for A_split and frozen primary.
        if vname in ("A_split", str(primary_vcfg["name"])):
            post_mask = (days >= shift_day) & sc.scorable
            post_idx = np.flatnonzero(post_mask)
            scores_post = sc.scores[post_idx]
            y_post = y[post_idx]

            # Short-window pilot N in [0, 20, 50, 100] evaluated on post_idx[100:].
            if post_idx.size > 100:
                check_idx = post_idx[100:]
                check_scores = sc.scores[check_idx]
                check_y = y[check_idx]
                for n_pil in [int(x) for x in cfg["splits"]["cu412_pilot_ns"]]:
                    limit = float(det.threshold) if n_pil == 0 else float(np.max(scores_post[:n_pil]))
                    recal_rows.append(
                        {
                            "machine": "CU412",
                            "variant": vname,
                            "test_type": "pilot_short_window",
                            "rule": f"pilot_N_{n_pil}",
                            "threshold": round(limit, 6),
                            "common_normal": int(np.sum(check_y == 0)),
                            "common_fp": int(np.sum((check_y == 0) & (check_scores > limit))),
                            "common_positive": int(np.sum(check_y == 1)),
                            "common_detected": int(np.sum((check_y == 1) & (check_scores > limit))),
                            "leaks_in_cal_window": int(np.sum(y_post[:n_pil] == 1)) if n_pil > 0 else 0,
                        }
                    )

            # Contamination stress: first 200 unchecked vs first 200 verified normal.
            shift_n = int(cfg["splits"]["cu412_shift_n"])
            norm_post_idx = post_idx[y_post == 0]
            if post_idx.size > shift_n and norm_post_idx.size > shift_n:
                unchecked_idx = post_idx[:shift_n]
                verified_idx = norm_post_idx[:shift_n]
                common_start = int(max(unchecked_idx[-1], verified_idx[-1]))
                common_idx = norm_post_idx[norm_post_idx > common_start]
                common_scores = sc.scores[common_idx]
                for rule_name, limit, leak_cnt in (
                    ("frozen", float(det.threshold), 0),
                    ("first_200_unchecked", float(np.max(sc.scores[unchecked_idx])), int(np.sum(y[unchecked_idx] == 1))),
                    ("first_200_tag_negative", float(np.max(sc.scores[verified_idx])), 0),
                ):
                    recal_rows.append(
                        {
                            "machine": "CU412",
                            "variant": vname,
                            "test_type": "contamination_stress",
                            "rule": rule_name,
                            "threshold": round(limit, 6),
                            "common_normal": int(common_idx.size),
                            "common_fp": int(np.sum(common_scores > limit)),
                            "common_positive": 0,
                            "common_detected": 0,
                            "leaks_in_cal_window": leak_cnt,
                        }
                    )

    return pd.DataFrame(stress_rows), pd.DataFrame(recal_rows)


def run_stage_selection_study(root: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the full A-E stage feature selection study and export artifacts."""
    dev_machines = [str(m) for m in cfg["scope"]["dev_machines"]]
    shift_machines = [str(m) for m in cfg["scope"]["shift_stress_machines"]]
    all_machines = dev_machines + shift_machines
    assert_scope_allowed(all_machines, cfg)

    fit_end = int(cfg["splits"]["fixed"]["fit_end_day"])
    cal_end = int(cfg["splits"]["fixed"]["cal_end_day"])
    eval_start = int(cfg["splits"]["fixed"]["eval_start_day"])
    gap_sec = float(cfg["splits"]["event_gap_sec"])
    variants = list(cfg["variants"])

    # 1. Load local telemetry and extract fixed-split fit-only references & causal features.
    telemetry_by_mc: dict[str, MachineTelemetry] = {}
    fixed_extracted_by_mc: dict[str, ExtractedStageData] = {}
    registry_parts: list[pd.DataFrame] = []
    decimation_parts: list[pd.DataFrame] = []
    redundancy_audit_rows: list[dict[str, Any]] = []
    redundancy_corr_rows: list[dict[str, Any]] = []

    candidate_features = list(STAGE_FEATURE_SPECS.keys())

    for mc in all_machines:
        tel = load_machine_telemetry(mc, root, cfg)
        telemetry_by_mc[mc] = tel
        fit_mask = (tel.days < fit_end) & (tel.y == 0)
        fit_ref = fit_stage_reference(tel, fit_mask, cfg)
        ext = extract_machine_features(tel, fit_ref, cfg)
        fixed_extracted_by_mc[mc] = ext

        registry_parts.append(build_feature_registry(ext, tel, cfg))
        if mc in dev_machines:
            dec_df = run_decimation_sensitivity(tel, cfg)
            if not dec_df.empty:
                decimation_parts.append(dec_df)
            fit_df = ext.frame.loc[fit_mask]
            _, aud_rows, c_rows = prune_redundant_features_fit_only(fit_df, candidate_features, cfg)
            for r in aud_rows:
                redundancy_audit_rows.append({"machine": mc, **r})
            for r in c_rows:
                redundancy_corr_rows.append({"machine": mc, **r})

    # 2. Run Groups A-E on fixed split (dev machines) + identical-cutoff ablations.
    fixed_variant_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    fixed_scored_by_mc: dict[str, dict[str, ScoredCyclesResult]] = {mc: {} for mc in dev_machines}
    fixed_det_by_mc: dict[str, dict[str, FittedVariantDetector]] = {mc: {} for mc in dev_machines}

    for mc in dev_machines:
        ext = fixed_extracted_by_mc[mc]
        df = ext.frame
        days = df["day"].to_numpy(dtype=np.int64)
        y = df["y"].to_numpy(dtype=np.int64)
        fit_mask = (days < fit_end) & (y == 0)
        cal_mask = (days >= fit_end) & (days < cal_end) & (y == 0)
        eval_mask = days >= eval_start
        event_ids, is_first, pos_seq = assign_leak_events(df["start_sec"].to_numpy(), y, gap_sec)

        for vcfg in variants:
            vname = str(vcfg["name"])
            det = fit_and_calibrate_variant(ext, fit_mask, cal_mask, vcfg, cfg)
            sc = score_variant_cycles(ext, det, cfg)
            fixed_det_by_mc[mc][vname] = det
            fixed_scored_by_mc[mc][vname] = sc
            met = compute_eval_metrics(df, sc, eval_mask, event_ids, is_first, pos_seq, cfg, detector=det)
            fixed_variant_rows.append(
                {
                    "machine": mc,
                    "variant": vname,
                    "group": str(vcfg["group"]),
                    "scorer": str(vcfg["scorer"]),
                    **met,
                }
            )

        base_r20_sc = fixed_scored_by_mc[mc]["A_r20"]
        for vcfg in variants:
            vname = str(vcfg["name"])
            abl = compute_identical_cutoff_ablation(
                ext,
                fixed_det_by_mc[mc][vname],
                fixed_scored_by_mc[mc][vname],
                base_r20_sc,
                eval_mask,
                event_ids,
                is_first,
                cfg,
            )
            if abl is not None:
                ablation_rows.append(abl)

    fixed_variants_df = pd.DataFrame(fixed_variant_rows)
    ablations_df = pd.DataFrame(ablation_rows)

    # 3. Case diagnostics & Group A baseline verification.
    diagnostics = run_case_diagnostics(fixed_extracted_by_mc, fixed_scored_by_mc, fixed_det_by_mc, cfg)
    baseline_verify_df = verify_group_a_baselines(fixed_variants_df, diagnostics, root, cfg)

    # 4. Rolling time-forward development folds (frozen_baseline_fit & ideal_historical_labels).
    rolling_fold_df, rolling_pooled_df, hist_sel_df = run_rolling_walk_forward(
        telemetry_by_mc,
        fixed_extracted_by_mc,
        variants,
        cfg,
    )

    # 5. Select frozen primary policy strictly from rolling historical criteria.
    primary_decision = choose_frozen_primary_policy(
        rolling_fold_df,
        rolling_pooled_df,
        ablations_df,
        variants,
        cfg,
    )
    primary_name = str(primary_decision["frozen_primary_variant"])
    primary_vcfg = next(v for v in variants if str(v["name"]) == primary_name)

    # 6. CU412 distribution-shift stress test.
    cu412_stress_df, cu412_recal_df = run_cu412_shift_stress(
        fixed_extracted_by_mc["CU412"],
        primary_vcfg,
        variants,
        cfg,
    )

    # 7. Build complete identity-preserving cycle-level audit across all 4 authorized machines.
    audit_parts: list[pd.DataFrame] = []
    for mc in all_machines:
        ext = fixed_extracted_by_mc[mc]
        df = ext.frame
        days = df["day"].to_numpy(dtype=np.int64)
        y = df["y"].to_numpy(dtype=np.int64)
        fit_mask = (days < fit_end) & (y == 0)
        cal_mask = (days >= fit_end) & (days < cal_end) & (y == 0)
        event_ids, is_first, pos_seq = assign_leak_events(df["start_sec"].to_numpy(), y, gap_sec)

        if mc in dev_machines:
            sc_prim = fixed_scored_by_mc[mc][primary_name]
            sc_r20 = fixed_scored_by_mc[mc]["A_r20"]
            sc_r30 = fixed_scored_by_mc[mc]["A_r30"]
        else:
            det_p = fit_and_calibrate_variant(ext, fit_mask, cal_mask, primary_vcfg, cfg)
            sc_prim = score_variant_cycles(ext, det_p, cfg)
            det_r20 = fit_and_calibrate_variant(ext, fit_mask, cal_mask, next(v for v in variants if v["name"] == "A_r20"), cfg)
            sc_r20 = score_variant_cycles(ext, det_r20, cfg)
            det_r30 = fit_and_calibrate_variant(ext, fit_mask, cal_mask, next(v for v in variants if v["name"] == "A_r30"), cfg)
            sc_r30 = score_variant_cycles(ext, det_r30, cfg)

        part = pd.DataFrame(
            {
                "machine": df["machine"],
                "cycle_idx": df["cycle_idx"],
                "start_sec": df["start_sec"],
                "day": df["day"],
                "date": df["date"],
                "y": df["y"],
                "event_id": event_ids,
                "is_first_tire": is_first,
                "pos_seq": pos_seq,
                "anchor_valid": df["anchor_valid"],
                "anchor_reason": df["anchor_reason"],
                "p0_restart_flag": df["p0_restart_flag"],
                "p4a_tau_stop_s": df["p4a_tau_stop_s"],
                "p4a_stop_reason": df["p4a_stop_reason"],
                "p4a_boundary_uncertain": df["p4a_boundary_uncertain"],
                "p4a_r20_max_c": df["p4a_r20_max_c"],
                "p4a_r30_max_c": df["p4a_r30_max_c"],
                "p4a_r30_gated_traj_dev_max_c": df["p4a_r30_gated_traj_dev_max_c"],
                "p4a_pprog_dev_max_gated_c": df["p4a_pprog_dev_max_gated_c"],
                "primary_variant": primary_name,
                "primary_scorable": sc_prim.scorable,
                "primary_alarm": sc_prim.alarm,
                "primary_score": sc_prim.scores,
                "primary_threshold": sc_prim.threshold,
                "primary_stage": sc_prim.first_alarm_stage,
                "primary_branch": sc_prim.first_alarm_branch,
                "primary_rel_t0_s": sc_prim.first_alarm_rel_t0_s,
                "primary_lead_end_s": sc_prim.lead_to_p4a_end_s,
                "primary_timing_label": sc_prim.timing_label,
                "primary_unscorable_reason": sc_prim.unscorable_reason,
                "baseline_r20_scorable": sc_r20.scorable,
                "baseline_r20_alarm": sc_r20.alarm,
                "baseline_r20_rel_t0_s": sc_r20.first_alarm_rel_t0_s,
                "baseline_r30_alarm": sc_r30.alarm,
            }
        )
        audit_parts.append(part)

    cycle_audit_df = pd.concat(audit_parts, ignore_index=True)

    # 8. Export all artifacts under experiments/stage_feature_selection_v1/.
    out_dir = root / cfg["outputs"]["experiments_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_registry_df = pd.concat(registry_parts, ignore_index=True)
    decimation_df = pd.concat(decimation_parts, ignore_index=True) if decimation_parts else pd.DataFrame()
    redundancy_audit_df = pd.DataFrame(redundancy_audit_rows)
    redundancy_corr_df = pd.DataFrame(redundancy_corr_rows)
    variant_ledger_df = pd.DataFrame(primary_decision["variant_ledger"])

    csv_exports = {
        "feature_dictionary.csv": feature_registry_df,
        "decimation_sensitivity.csv": decimation_df,
        "fit_redundancy_audit.csv": redundancy_audit_df,
        "fit_spearman_pairs.csv": redundancy_corr_df,
        "group_a_baseline_verification.csv": baseline_verify_df,
        "fixed_split_variants.csv": fixed_variants_df,
        "identical_cutoff_ablations.csv": ablations_df,
        "rolling_fold_variants.csv": rolling_fold_df,
        "rolling_pooled_variants.csv": rolling_pooled_df,
        "rolling_historical_selection.csv": hist_sel_df,
        "variant_selection_ledger.csv": variant_ledger_df,
        "cu109_fp_diagnostic.csv": diagnostics["cu109_fp_diagnostic"],
        "cu119_cluster_diagnostic.csv": diagnostics["cu119_cluster_diagnostic"],
        "cu308_coverage_diagnostic.csv": diagnostics["cu308_coverage_diagnostic"],
        "cu412_shift_stress.csv": cu412_stress_df,
        "cu412_shift_recal.csv": cu412_recal_df,
    }
    for fname, frame in csv_exports.items():
        frame.to_csv(out_dir / fname, index=False, float_format="%.6g", encoding="utf-8")

    cycle_audit_df.to_parquet(out_dir / "cycle_level_audit.parquet", index=False)

    (out_dir / "primary_policy_decision.json").write_text(
        json.dumps(primary_decision, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        git_head = "unknown"

    src_hashes = {}
    for rel in (
        "configs/stage_selection.yaml",
        "src/capsule_leak_pred/features/stage_selection.py",
        "src/capsule_leak_pred/models/stage_selection.py",
        "src/capsule_leak_pred/evaluation/stage_selection.py",
        "scripts/run_stage_selection.py",
    ):
        p = root / rel
        if p.exists():
            src_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        "study": "stage_feature_selection_v1",
        "git_head": git_head,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "authorized_machines_loaded": all_machines,
        "excluded_frozen_machines": list(cfg["scope"]["excluded_frozen_machines"]),
        "input_cycle_counts": {mc: int(len(telemetry_by_mc[mc].starts)) for mc in all_machines},
        "audit_row_counts": {mc: int((cycle_audit_df["machine"] == mc).sum()) for mc in all_machines},
        "fit_references": {mc: fixed_extracted_by_mc[mc].fit_ref.to_dict() for mc in all_machines if fixed_extracted_by_mc[mc].fit_ref is not None},
        "frozen_primary_variant": primary_name,
        "source_sha256": src_hashes,
        "config": dict(cfg),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "manifest": manifest,
        "baseline_verify": baseline_verify_df,
        "fixed_variants": fixed_variants_df,
        "ablations": ablations_df,
        "rolling_fold": rolling_fold_df,
        "rolling_pooled": rolling_pooled_df,
        "hist_sel": hist_sel_df,
        "primary_decision": primary_decision,
        "diagnostics": diagnostics,
        "decimation": decimation_df,
        "redundancy_audit": redundancy_audit_df,
        "cu412_stress": cu412_stress_df,
        "cu412_recal": cu412_recal_df,
        "feature_registry": feature_registry_df,
        "cycle_audit": cycle_audit_df,
    }
