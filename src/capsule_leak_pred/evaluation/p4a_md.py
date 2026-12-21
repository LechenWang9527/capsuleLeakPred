"""Dual-machine (CU308 + CU412) P4A-only shrinkage Mahalanobis evaluation and selection pipeline.

Reuses dual_p4 chronological splits, read-only channel caches, causal depressurization timing,
fresh temperature samples, and original early_only baseline (kept strictly for an independent
OR appendix). Freezes feature/dimensionality selection exclusively on fit-period normal data
via time-forward CV before independent per-machine calibration on cal and frozen replay on eval.
"""

from __future__ import annotations

import json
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

from capsule_leak_pred.data.raw_io import TAG_TEMP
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
    NominalTimingParams,
    _extract_channel_arrays,
    extract_causal_cycle_trace,
    fit_and_calibrate_machine,
    fit_nominal_timing,
    replay_machine_eval,
    wilson_ci,
)
from capsule_leak_pred.models.p4a_md import (
    P4ACycleRecord,
    P4ADecision,
    combine_p4a_with_early,
    compute_p4a_features_matrix,
    extract_p4a_cycle_record,
    fit_and_calibrate_p4a_detector,
    fit_p4a_trajectory_reference,
    run_fit_only_feature_selection,
    score_p4a_detector,
)

LOGGER = logging.getLogger(__name__)


def _extract_machine_p4a_records(
    df: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    timing: NominalTimingParams,
    cfg: Mapping[str, Any],
) -> list[P4ACycleRecord]:
    """Extract causal traces and strict pre-unload P4A records for a DataFrame split."""
    t_t, t_v, v_t, v_v, p_t, p_v = _extract_channel_arrays(channels, proxy_tag)
    records: list[P4ACycleRecord] = []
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
        records.append(extract_p4a_cycle_record(tr, t_t, t_v, cfg))
    return records


def _audit_p4a_records(
    wc: str,
    split_name: str,
    df: pd.DataFrame,
    records: Sequence[P4ACycleRecord],
) -> dict[str, Any]:
    """Summarize fresh sample counts, missingness, P4A duration, and zero-intrusion checks."""
    n_total = len(records)
    dep_n = sum(1 for r in records if r.depress_detected)
    conf_n = sum(1 for r in records if r.p4a_confirmed)
    bump_miss_n = sum(1 for r in records if r.depress_detected and not r.p4a_confirmed)
    pre30_zero_n = sum(1 for r in records if r.depress_detected and r.pre30_fresh_n == 0)
    t_pre_fb_n = sum(1 for r in records if r.t_pre_used_fallback)
    t_pre_miss_n = sum(1 for r in records if r.p4a_confirmed and not math.isfinite(r.t_pre_temp_c))

    n_counts = [len(r.p4a_samples) for r in records if r.p4a_confirmed]
    n0 = sum(1 for c in n_counts if c == 0)
    n1 = sum(1 for c in n_counts if c == 1)
    n2 = sum(1 for c in n_counts if c == 2)
    n3 = sum(1 for c in n_counts if c == 3)
    n4p = sum(1 for c in n_counts if c >= 4)

    base_sc_1 = sum(1 for r in records if r.unscorable_base_reason == "" and len(r.p4a_samples) >= 1)
    base_sc_2 = sum(1 for r in records if r.unscorable_base_reason == "" and len(r.p4a_samples) >= 2)

    durs = [float(r.p4a_duration_s) for r in records if r.p4a_duration_s is not None and math.isfinite(r.p4a_duration_s)]
    gaps = [float(r.p4a_max_gap_s) for r in records if r.p4a_confirmed and math.isfinite(r.p4a_max_gap_s)]

    b_p4b_intrusions = sum(int(r.b_p4b_intrusion_count) for r in records)
    next_intrusions = 0
    min_next_margin = float("inf")
    for row, rec in zip(df.itertuples(index=False), records, strict=True):
        nxt = float(row.audit_next_cycle_start)
        if rec.t_p4a_confirm is not None and math.isfinite(nxt):
            margin = nxt - float(rec.t_p4a_confirm)
            if margin < min_next_margin:
                min_next_margin = margin
            if float(rec.t_p4a_confirm) >= nxt:
                next_intrusions += 1

    def _q(vals: Sequence[float], q: float) -> float | None:
        return round(float(np.quantile(vals, q)), 3) if vals else None

    return {
        "machine": wc,
        "split": split_name,
        "total_cycles": int(n_total),
        "depress_detected_n": int(dep_n),
        "p4a_confirmed_n": int(conf_n),
        "bump_missing_n": int(bump_miss_n),
        "pre30_zero_sample_n": int(pre30_zero_n),
        "t_pre_fallback_60s_n": int(t_pre_fb_n),
        "t_pre_missing_n": int(t_pre_miss_n),
        "p4a_n0_count": int(n0),
        "p4a_n1_count": int(n1),
        "p4a_n2_count": int(n2),
        "p4a_n3_count": int(n3),
        "p4a_n4plus_count": int(n4p),
        "scorable_ge1_n": int(base_sc_1),
        "scorable_ge1_frac": round(float(base_sc_1) / float(n_total), 6) if n_total else 0.0,
        "scorable_ge2_n": int(base_sc_2),
        "scorable_ge2_frac": round(float(base_sc_2) / float(n_total), 6) if n_total else 0.0,
        "p4a_dur_p05_s": _q(durs, 0.05),
        "p4a_dur_p50_s": _q(durs, 0.50),
        "p4a_dur_p95_s": _q(durs, 0.95),
        "p4a_dur_min_s": round(float(min(durs)), 3) if durs else None,
        "p4a_dur_max_s": round(float(max(durs)), 3) if durs else None,
        "p4a_max_gap_p50_s": _q(gaps, 0.50),
        "p4a_max_gap_p95_s": _q(gaps, 0.95),
        "p4a_max_gap_max_s": round(float(max(gaps)), 3) if gaps else None,
        "b_p4b_intrusions": int(b_p4b_intrusions),
        "next_tire_intrusions": int(next_intrusions),
        "min_margin_before_next_cure_s": round(min_next_margin, 3) if math.isfinite(min_next_margin) else None,
    }


def _branch_to_p4a_decision(dec: BranchDecision, n_p4a_samples: int) -> P4ADecision:
    """Adapt a dual_p4 BranchDecision into the unified reporting decision structure."""
    return P4ADecision(
        scorable=dec.scorable,
        alarm=dec.alarm,
        confirm_t_sec=dec.first_alarm_t_sec,
        confirm_rel_cure_s=dec.first_alarm_rel_cure_s,
        confirm_rel_dep_s=dec.first_alarm_rel_dep_s,
        confirm_phase=dec.trigger_phase,
        trigger_signal=dec.trigger_signal,
        cycle_score=dec.cycle_score,
        threshold=dec.threshold,
        n_p4a_samples=n_p4a_samples,
        z_scores=(),
        direction_class="n/a",
        miss_or_unscorable_reason=dec.miss_or_unscorable_reason,
    )


def _summarize_method_row(
    *,
    table_group: str,
    wc: str,
    method: str,
    direction_mode: str,
    dim: int | None,
    features: Sequence[str],
    is_frozen_primary: bool,
    fit_n: int,
    cal_decisions: Sequence[P4ADecision],
    eval_decisions: Sequence[P4ADecision],
    eval_df: pd.DataFrame,
    is_post_shift: np.ndarray | None,
    threshold: float | None,
    threshold_early: float | None,
    shrinkage_lambda: float | None,
    cov_cond_number: float | None,
    b_p4b_intrusions: int,
    next_tire_intrusions: int,
    wilson_z: float,
    target_fa: float,
) -> dict[str, Any]:
    """Build one metrics row for comparison.csv; missing cycles are never treated as true negatives."""
    cal_n = len(cal_decisions)
    cal_sc = np.array([d.scorable for d in cal_decisions], dtype=bool)
    cal_al = np.array([d.alarm for d in cal_decisions], dtype=bool)
    cal_sc_n = int(np.sum(cal_sc))
    cal_unsc_n = cal_n - cal_sc_n
    cal_fp = int(np.sum(cal_al & cal_sc))

    eval_n = len(eval_decisions)
    eval_sc = np.array([d.scorable for d in eval_decisions], dtype=bool)
    eval_al = np.array([d.alarm for d in eval_decisions], dtype=bool)
    eval_sc_n = int(np.sum(eval_sc))
    eval_unsc_n = eval_n - eval_sc_n

    norm_mask = (eval_df["target_leak"] == 0).to_numpy()
    pos_mask = (eval_df["target_leak"] == 1).to_numpy()
    event_ids = eval_df["event_id"].to_numpy(dtype=np.int64)
    unique_events = sorted(int(e) for e in np.unique(event_ids[pos_mask]) if e > 0)

    norm_n = int(np.sum(norm_mask))
    norm_sc_n = int(np.sum(eval_sc & norm_mask))
    norm_unsc_n = norm_n - norm_sc_n
    # Strict invariant: an unscorable cycle must NEVER alarm or count as true negative.
    if int(np.sum(eval_al & (~eval_sc))) > 0:
        raise RuntimeError(f"{wc}/{method}: unscorable cycle emitted alarm")

    eval_fp = int(np.sum(eval_al & eval_sc & norm_mask))
    fa_all = 1000.0 * eval_fp / norm_n if norm_n > 0 else float("nan")
    fa_sc = 1000.0 * eval_fp / norm_sc_n if norm_sc_n > 0 else float("nan")
    ci_lo_all, ci_hi_all = wilson_ci(eval_fp, norm_n, z=wilson_z)
    ci_lo_sc, ci_hi_sc = wilson_ci(eval_fp, norm_sc_n, z=wilson_z)

    pos_sc_n = int(np.sum(eval_sc & pos_mask))
    ev_hits = 0
    for eid in unique_events:
        ev_m = event_ids == eid
        if bool(np.any(eval_al & eval_sc & ev_m)):
            ev_hits += 1
    ev_total = len(unique_events)
    ev_misses = ev_total - ev_hits
    ev_recall = float(ev_hits) / float(ev_total) if ev_total > 0 else float("nan")

    if is_post_shift is not None:
        n_pre = int(np.sum(norm_mask & (~is_post_shift)))
        n_pre_sc = int(np.sum(eval_sc & norm_mask & (~is_post_shift)))
        fp_pre = int(np.sum(eval_al & eval_sc & norm_mask & (~is_post_shift)))
        n_post = int(np.sum(norm_mask & is_post_shift))
        n_post_sc = int(np.sum(eval_sc & norm_mask & is_post_shift))
        fp_post = int(np.sum(eval_al & eval_sc & norm_mask & is_post_shift))
    else:
        n_pre = n_pre_sc = fp_pre = n_post = n_post_sc = fp_post = None

    return {
        "table_group": table_group,
        "machine": wc,
        "method": method,
        "direction_mode": direction_mode,
        "dim": dim,
        "features": ";".join(features),
        "is_frozen_primary": bool(is_frozen_primary),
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
        "eval_pos_cycles": int(np.sum(pos_mask)),
        "eval_pos_scorable_cycles": int(pos_sc_n),
        "eval_pos_events": int(ev_total),
        "event_hits": int(ev_hits),
        "event_misses": int(ev_misses),
        "event_recall": round(ev_recall, 6) if math.isfinite(ev_recall) else None,
        "threshold": round(float(threshold), 6) if threshold is not None and math.isfinite(threshold) else None,
        "threshold_early": (
            round(float(threshold_early), 6)
            if threshold_early is not None and math.isfinite(threshold_early)
            else None
        ),
        "shrinkage_lambda": (
            round(float(shrinkage_lambda), 6)
            if shrinkage_lambda is not None and math.isfinite(shrinkage_lambda)
            else None
        ),
        "cov_cond_number": (
            round(float(cov_cond_number), 4)
            if cov_cond_number is not None and math.isfinite(cov_cond_number)
            else None
        ),
        "target_le_5_per_1000_scorable": bool(math.isfinite(fa_sc) and fa_sc <= target_fa),
        "eval_norm_pre_shift_n": n_pre,
        "eval_norm_pre_shift_scorable_n": n_pre_sc,
        "eval_fp_pre_shift": fp_pre,
        "eval_norm_post_shift_n": n_post,
        "eval_norm_post_shift_scorable_n": n_post_sc,
        "eval_fp_post_shift": fp_post,
        "b_p4b_intrusions": int(b_p4b_intrusions),
        "next_tire_intrusions": int(next_tire_intrusions),
    }


def _summarize_direction_distribution(
    decisions_two: Sequence[P4ADecision],
    decisions_pos: Sequence[P4ADecision],
    eval_df: pd.DataFrame,
) -> dict[str, Any]:
    """Audit empirical direction breakdown on normal cycles, top-1% two-sided tails, FPs, and leaks."""
    norm_mask = (eval_df["target_leak"] == 0).to_numpy()
    pos_mask = (eval_df["target_leak"] == 1).to_numpy()

    norm_idx = np.flatnonzero(norm_mask)
    pos_idx = np.flatnonzero(pos_mask)

    all_norm_counts = Counter(decisions_two[int(i)].direction_class for i in norm_idx)
    sc_norm_scores = np.array(
        [decisions_two[int(i)].cycle_score for i in norm_idx if decisions_two[int(i)].scorable],
        dtype=np.float64,
    )
    q99_two = float(np.quantile(sc_norm_scores, 0.99)) if len(sc_norm_scores) else float("nan")
    top1pct_counts = Counter(
        decisions_two[int(i)].direction_class
        for i in norm_idx
        if decisions_two[int(i)].scorable and math.isfinite(q99_two) and decisions_two[int(i)].cycle_score >= q99_two
    )
    fp_two_counts = Counter(
        decisions_two[int(i)].direction_class for i in norm_idx if decisions_two[int(i)].alarm
    )
    fp_pos_counts = Counter(
        decisions_pos[int(i)].direction_class for i in norm_idx if decisions_pos[int(i)].alarm
    )
    pos_event_counts = Counter(decisions_two[int(i)].direction_class for i in pos_idx)

    return {
        "eval_normal_all_direction_counts": dict(all_norm_counts),
        "eval_normal_two_sided_q99_score": round(q99_two, 6) if math.isfinite(q99_two) else None,
        "eval_normal_top1pct_two_sided_direction_counts": dict(top1pct_counts),
        "eval_fp_two_sided_direction_counts": dict(fp_two_counts),
        "eval_fp_pos_rise_direction_counts": dict(fp_pos_counts),
        "eval_positive_events_direction_counts": dict(pos_event_counts),
    }


def _check_fit_selection_invariance(
    machine_bundle: Mapping[str, Mapping[str, Any]],
    original_selection: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> float:
    """Perturb cal and eval channels (+55 C) and verify fit-only selection is bit-for-bit identical."""
    perturbed_fit_recs: dict[str, list[P4ACycleRecord]] = {}
    for wc, b in machine_bundle.items():
        fit_cut = float(b["cal_df"]["meta_t_cure_start"].min())
        pert_ch: dict[str, pd.DataFrame] = {}
        for tag, frame in b["channels"].items():
            cp = frame.copy()
            if tag != "Barcode_Actual":
                mask = cp["t_sec"] >= fit_cut
                cp.loc[mask, "val"] = cp.loc[mask, "val"].to_numpy(dtype=np.float64) + 55.0
            pert_ch[tag] = cp
        fit_ch = _slice_channels_strictly_before(pert_ch, fit_cut)
        ft_t, ft_v, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_ch, b["proxy_tag"])
        timing = fit_nominal_timing(
            b["fit_df"]["meta_t_cure_start"].to_numpy(dtype=np.float64),
            b["fit_df"]["meta_t_cure_end"].to_numpy(dtype=np.float64),
            fp_t,
            fp_v,
            fv_t,
            fv_v,
            cfg,
        )
        perturbed_fit_recs[wc] = _extract_machine_p4a_records(b["fit_df"], fit_ch, b["proxy_tag"], timing, cfg)

    re_sel = run_fit_only_feature_selection(perturbed_fit_recs, cfg)
    if (
        re_sel["primary_features"] != original_selection["primary_features"]
        or re_sel["selected_mv_features"] != original_selection["selected_mv_features"]
        or re_sel["surviving_candidates"] != original_selection["surviving_candidates"]
    ):
        return float("inf")
    return _max_nested_diff(original_selection["dimension_selection"], re_sel["dimension_selection"])


def _check_p4a_eval_invariance(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    proxy_tag: str,
    specs: Sequence[tuple[str, Sequence[str], str]],
    frozen_models: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> float:
    """Perturb all eval waveforms (+55 C) and verify fitted P4A models & cal thresholds are invariant."""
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
    timing = fit_nominal_timing(
        fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
        fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
        fp_t,
        fp_v,
        fv_t,
        fv_v,
        cfg,
    )
    fit_recs = _extract_machine_p4a_records(fit_df, fit_ch, proxy_tag, timing, cfg)
    cal_recs = _extract_machine_p4a_records(cal_df, dev_ch, proxy_tag, timing, cfg)

    max_diff = 0.0
    for name, feats, dmode in specs:
        re_frozen, _ = fit_and_calibrate_p4a_detector(fit_recs, cal_recs, feats, dmode, cfg)
        diff = _max_nested_diff(frozen_models[name], re_frozen)
        if diff > max_diff:
            max_diff = diff
    return max_diff


def run_p4a_md_experiment(cfg: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Run complete dual-machine P4A feature selection, shrinkage MD evaluation, and export."""
    out_dir = _resolve(root, cfg["outputs"]["experiments_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = _configure_file_logger(out_dir / "verify.log")
    try:
        LOGGER.info("Starting dual-machine (CU308 + CU412) P4A shrinkage Mahalanobis study")
        tz_name = str(cfg["splits"]["plant_timezone"])
        wilson_z = float(cfg["calibration"]["wilson_z"])
        target_fa = float(cfg["calibration"]["target_fa_per_1000"])
        all_candidates = [str(x) for x in cfg["p4a_features"]["candidates"]]

        all_forbidden_barcodes: set[str] = set()
        machine_bundle: dict[str, dict[str, Any]] = {}
        fit_records_by_wc: dict[str, list[P4ACycleRecord]] = {}
        quality_rows: list[dict[str, Any]] = []

        # Phase 1: Load read-only caches and extract FIT-ONLY P4A records for both machines.
        for machine_key in ("cu308", "cu412"):
            df, channels, data_audit, bcs = load_machine_dataset(machine_key, cfg, root)
            all_forbidden_barcodes.update(bcs)
            wc = str(data_audit["workcenter"])
            proxy_tag = str(data_audit["proxy_pressure_tag"])

            fit_df = df[df["split"] == "fit"].reset_index(drop=True)
            cal_df = df[df["split"] == "cal"].reset_index(drop=True)
            eval_df = df[df["split"] == "eval"].reset_index(drop=True)

            fit_cut = float(cal_df["meta_t_cure_start"].min())
            dev_cut = float(eval_df["meta_t_cure_start"].min())
            fit_channels = _slice_channels_strictly_before(channels, fit_cut)
            dev_channels = _slice_channels_strictly_before(channels, dev_cut)

            _, _, fv_t, fv_v, fp_t, fp_v = _extract_channel_arrays(fit_channels, proxy_tag)
            timing = fit_nominal_timing(
                fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
                fp_t,
                fp_v,
                fv_t,
                fv_v,
                cfg,
            )
            fit_recs = _extract_machine_p4a_records(fit_df, fit_channels, proxy_tag, timing, cfg)
            fit_records_by_wc[wc] = fit_recs
            quality_rows.append(_audit_p4a_records(wc, "fit", fit_df, fit_recs))

            machine_bundle[wc] = {
                "machine_key": machine_key,
                "data_audit": data_audit,
                "proxy_tag": proxy_tag,
                "df": df,
                "fit_df": fit_df,
                "cal_df": cal_df,
                "eval_df": eval_df,
                "channels": channels,
                "fit_channels": fit_channels,
                "dev_channels": dev_channels,
                "timing": timing,
                "fit_recs": fit_recs,
            }
            LOGGER.info(
                "Loaded %s fit-only P4A records: fit=%d (scorable>=1: %d, scorable>=2: %d)",
                wc,
                len(fit_recs),
                quality_rows[-1]["scorable_ge1_n"],
                quality_rows[-1]["scorable_ge2_n"],
            )

        # Phase 2: Freeze feature & dimensionality selection strictly on FIT splits only.
        selection = run_fit_only_feature_selection(fit_records_by_wc, cfg)
        sel_inv_diff = _check_fit_selection_invariance(machine_bundle, selection, cfg)
        if sel_inv_diff != 0.0:
            raise RuntimeError(f"Fit-only selection invariance check failed: max_abs_diff={sel_inv_diff}")

        primary_dim = int(selection["primary_dim"])
        primary_features = list(selection["primary_features"])
        selected_mv_dim = int(selection["selected_mv_dim"])
        selected_mv_features = list(selection["selected_mv_features"])
        sweep_subsets: dict[int, list[str]] = selection["sweep_subsets"]

        LOGGER.info(
            "Frozen fit-only selection: primary_dim=%d (%s); selected_mv_dim=%d (%s); surviving=%d/%d",
            primary_dim,
            ",".join(primary_features),
            selected_mv_dim,
            ",".join(selected_mv_features),
            len(selection["surviving_candidates"]),
            len(all_candidates),
        )

        # Phase 3: Independent calibration on CAL and frozen replay on EVAL per machine.
        comparison_rows: list[dict[str, Any]] = []
        early_or_rows: list[dict[str, Any]] = []
        event_rows: list[dict[str, Any]] = []
        false_alarm_rows: list[dict[str, Any]] = []
        machine_metadata: dict[str, Any] = {}

        # Primary P4A model specs to evaluate and detail on events/FAs.
        primary_specs: list[tuple[str, list[str], str, bool]] = [
            (
                "single_dim_pos_rise",
                ["max_rise_c"],
                "pos_rise",
                bool(primary_dim == 1 and primary_features == ["max_rise_c"]),
            ),
        ]
        if primary_dim == 1 and primary_features != ["max_rise_c"]:
            primary_specs.append(("p4a_primary_1d_pos_rise", primary_features, "pos_rise", True))
        primary_specs.extend(
            [
                ("p4a_md_selected_two_sided", selected_mv_features, "two_sided", False),
                ("p4a_md_selected_pos_rise", selected_mv_features, "pos_rise", bool(primary_dim >= 2)),
            ]
        )

        for wc in ("CU308", "CU412"):
            b = machine_bundle[wc]
            machine_key = b["machine_key"]
            fit_df = b["fit_df"]
            cal_df = b["cal_df"]
            eval_df = b["eval_df"]
            channels = b["channels"]
            fit_channels = b["fit_channels"]
            dev_channels = b["dev_channels"]
            proxy_tag = b["proxy_tag"]
            timing = b["timing"]
            fit_recs = b["fit_recs"]

            cal_recs = _extract_machine_p4a_records(cal_df, dev_channels, proxy_tag, timing, cfg)
            eval_recs = _extract_machine_p4a_records(eval_df, channels, proxy_tag, timing, cfg)
            q_cal = _audit_p4a_records(wc, "cal", cal_df, cal_recs)
            q_eval = _audit_p4a_records(wc, "eval", eval_df, eval_recs)
            quality_rows.extend([q_cal, q_eval])

            if q_cal["b_p4b_intrusions"] > 0 or q_eval["b_p4b_intrusions"] > 0:
                raise RuntimeError(f"{wc}: detected B/P4B intrusion inside P4A records")

            # Original dual_p4 baseline (identical code/config, zero retuning).
            dual_frozen, dual_cal_decs = fit_and_calibrate_machine(
                fit_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                fit_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                fit_df["meta_t_cure_end"].to_numpy(dtype=np.float64),
                fit_df["target_leak"].to_numpy(dtype=np.int64),
                cal_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                cal_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                cal_df["target_leak"].to_numpy(dtype=np.int64),
                fit_channels,
                dev_channels,
                proxy_tag,
                cfg,
            )
            dual_eval_decs = replay_machine_eval(
                eval_df["anon_cycle_idx"].to_numpy(dtype=np.int64),
                eval_df["meta_t_cure_start"].to_numpy(dtype=np.float64),
                channels,
                proxy_tag,
                dual_frozen,
                cfg,
            )
            thr_early = float(dual_frozen["calibration"]["threshold_early"])
            thr_tail = float(dual_frozen["calibration"]["threshold_tail"])

            post_shift_cutoff = cfg["splits"][machine_key].get("post_shift_cutoff")
            if post_shift_cutoff:
                cut_ts = pd.Timestamp(str(post_shift_cutoff), tz=ZoneInfo(tz_name))
                is_post_shift = (eval_df["start_dt_tz"] >= cut_ts).to_numpy()
            else:
                is_post_shift = None

            # Compute full candidate matrix on eval (strictly using fit-only trajectory reference) for event diagnostics.
            full_fit_tref = fit_p4a_trajectory_reference(fit_recs, cfg)
            eval_all_feat_mat = compute_p4a_features_matrix(eval_recs, full_fit_tref, all_candidates, cfg)
            cand_col = {name: idx for idx, name in enumerate(all_candidates)}

            # Fit, calibrate, and replay primary P4A methods.
            frozen_primary_models: dict[str, dict[str, Any]] = {}
            cal_primary_decs: dict[str, list[P4ADecision]] = {}
            eval_primary_decs: dict[str, list[P4ADecision]] = {}

            for mname, feats, dmode, is_prim in primary_specs:
                fmod, c_decs = fit_and_calibrate_p4a_detector(fit_recs, cal_recs, feats, dmode, cfg)
                e_decs = score_p4a_detector(eval_recs, fmod, cfg)
                frozen_primary_models[mname] = fmod
                cal_primary_decs[mname] = c_decs
                eval_primary_decs[mname] = e_decs

                row = _summarize_method_row(
                    table_group="primary_p4a",
                    wc=wc,
                    method=mname,
                    direction_mode=dmode,
                    dim=len(feats),
                    features=feats,
                    is_frozen_primary=is_prim,
                    fit_n=len(fit_df),
                    cal_decisions=c_decs,
                    eval_decisions=e_decs,
                    eval_df=eval_df,
                    is_post_shift=is_post_shift,
                    threshold=float(fmod["calibration"]["threshold"]),
                    threshold_early=None,
                    shrinkage_lambda=float(fmod["md_model"]["shrinkage_used"]),
                    cov_cond_number=float(fmod["md_model"]["cond_number"]),
                    b_p4b_intrusions=int(q_eval["b_p4b_intrusions"]),
                    next_tire_intrusions=int(q_eval["next_tire_intrusions"]),
                    wilson_z=wilson_z,
                    target_fa=target_fa,
                )
                comparison_rows.append(row)

            # Verify eval perturbation invariance for primary P4A models.
            eval_inv_diff = _check_p4a_eval_invariance(
                fit_df,
                cal_df,
                eval_df,
                channels,
                proxy_tag,
                [(m, f, d) for m, f, d, _ in primary_specs],
                frozen_primary_models,
                cfg,
            )
            if eval_inv_diff != 0.0:
                raise RuntimeError(f"{wc}: P4A eval perturbation invariance failed (diff={eval_inv_diff})")

            # Dimension sweep evaluation (all constrained dims + all-surviving ref, pos_rise & two_sided).
            for d_val in sorted(sweep_subsets.keys()):
                feats = sweep_subsets[d_val]
                for dmode in ("pos_rise", "two_sided"):
                    fmod, c_decs = fit_and_calibrate_p4a_detector(fit_recs, cal_recs, feats, dmode, cfg)
                    e_decs = score_p4a_detector(eval_recs, fmod, cfg)
                    comparison_rows.append(
                        _summarize_method_row(
                            table_group="dimension_sweep_p4a",
                            wc=wc,
                            method=f"p4a_md_d{d_val}_{dmode}",
                            direction_mode=dmode,
                            dim=len(feats),
                            features=feats,
                            is_frozen_primary=bool(d_val == primary_dim and dmode == "pos_rise"),
                            fit_n=len(fit_df),
                            cal_decisions=c_decs,
                            eval_decisions=e_decs,
                            eval_df=eval_df,
                            is_post_shift=is_post_shift,
                            threshold=float(fmod["calibration"]["threshold"]),
                            threshold_early=None,
                            shrinkage_lambda=float(fmod["md_model"]["shrinkage_used"]),
                            cov_cond_number=float(fmod["md_model"]["cond_number"]),
                            b_p4b_intrusions=int(q_eval["b_p4b_intrusions"]),
                            next_tire_intrusions=int(q_eval["next_tire_intrusions"]),
                            wilson_z=wilson_z,
                            target_fa=target_fa,
                        )
                    )

            # Original dual_p4 baseline rows.
            cal_early_adapted = [
                _branch_to_p4a_decision(d.early, len(r.p4a_samples))
                for d, r in zip(dual_cal_decs, cal_recs, strict=True)
            ]
            eval_early_adapted = [
                _branch_to_p4a_decision(d.early, len(r.p4a_samples))
                for d, r in zip(dual_eval_decs, eval_recs, strict=True)
            ]
            cal_tail_adapted = [
                _branch_to_p4a_decision(d.tail, len(r.p4a_samples))
                for d, r in zip(dual_cal_decs, cal_recs, strict=True)
            ]
            eval_tail_adapted = [
                _branch_to_p4a_decision(d.tail, len(r.p4a_samples))
                for d, r in zip(dual_eval_decs, eval_recs, strict=True)
            ]
            cal_comb_adapted = [
                _branch_to_p4a_decision(d.combined, len(r.p4a_samples))
                for d, r in zip(dual_cal_decs, cal_recs, strict=True)
            ]
            eval_comb_adapted = [
                _branch_to_p4a_decision(d.combined, len(r.p4a_samples))
                for d, r in zip(dual_eval_decs, eval_recs, strict=True)
            ]

            for bname, c_ad, e_ad, b_thr, e_thr in (
                ("dual_p4_early_only", cal_early_adapted, eval_early_adapted, thr_early, thr_early),
                ("dual_p4_tail_only", cal_tail_adapted, eval_tail_adapted, thr_tail, None),
                ("dual_p4_combined", cal_comb_adapted, eval_comb_adapted, 1.0, thr_early),
            ):
                base_row = _summarize_method_row(
                    table_group="dual_p4_baseline",
                    wc=wc,
                    method=bname,
                    direction_mode="two_sided" if "tail" in bname else ("pos_rise" if "early" in bname else "combined"),
                    dim=None,
                    features=[],
                    is_frozen_primary=False,
                    fit_n=len(fit_df),
                    cal_decisions=c_ad,
                    eval_decisions=e_ad,
                    eval_df=eval_df,
                    is_post_shift=is_post_shift,
                    threshold=b_thr,
                    threshold_early=e_thr,
                    shrinkage_lambda=None,
                    cov_cond_number=None,
                    b_p4b_intrusions=0,
                    next_tire_intrusions=0,
                    wilson_z=wilson_z,
                    target_fa=target_fa,
                )
                comparison_rows.append(base_row)
                if bname in ("dual_p4_early_only", "dual_p4_combined"):
                    early_or_rows.append(dict(base_row))

            # Independent Early OR Appendix: P4A primary methods OR dual_p4 early_only.
            or_eval_decs_map: dict[str, list[P4ADecision]] = {}
            for mname, feats, dmode, is_prim in primary_specs:
                or_name = f"{mname}_or_early"
                c_or = [
                    combine_p4a_with_early(pd_c, dd_c.early)
                    for pd_c, dd_c in zip(cal_primary_decs[mname], dual_cal_decs, strict=True)
                ]
                e_or = [
                    combine_p4a_with_early(pd_e, dd_e.early)
                    for pd_e, dd_e in zip(eval_primary_decs[mname], dual_eval_decs, strict=True)
                ]
                or_eval_decs_map[or_name] = e_or
                or_row = _summarize_method_row(
                    table_group="early_or_appendix",
                    wc=wc,
                    method=or_name,
                    direction_mode=dmode,
                    dim=len(feats),
                    features=feats,
                    is_frozen_primary=is_prim,
                    fit_n=len(fit_df),
                    cal_decisions=c_or,
                    eval_decisions=e_or,
                    eval_df=eval_df,
                    is_post_shift=is_post_shift,
                    threshold=float(frozen_primary_models[mname]["calibration"]["threshold"]),
                    threshold_early=thr_early,
                    shrinkage_lambda=float(frozen_primary_models[mname]["md_model"]["shrinkage_used"]),
                    cov_cond_number=float(frozen_primary_models[mname]["md_model"]["cond_number"]),
                    b_p4b_intrusions=int(q_eval["b_p4b_intrusions"]),
                    next_tire_intrusions=int(q_eval["next_tire_intrusions"]),
                    wilson_z=wilson_z,
                    target_fa=target_fa,
                )
                comparison_rows.append(or_row)
                early_or_rows.append(dict(or_row))

            # Empirical direction audit on selected multivariate MD (two_sided vs pos_rise).
            dir_audit = _summarize_direction_distribution(
                eval_primary_decs["p4a_md_selected_two_sided"],
                eval_primary_decs["p4a_md_selected_pos_rise"],
                eval_df,
            )

            # Export per-event breakdown across all key methods.
            event_method_series: list[tuple[str, list[P4ADecision], list[str]]] = [
                (mname, eval_primary_decs[mname], feats) for mname, feats, _, _ in primary_specs
            ]
            event_method_series.extend(
                [
                    ("dual_p4_early_only", eval_early_adapted, []),
                    ("dual_p4_tail_only", eval_tail_adapted, []),
                    ("dual_p4_combined", eval_comb_adapted, []),
                ]
            )
            for mname, feats, _, _ in primary_specs:
                or_name = f"{mname}_or_early"
                event_method_series.append((or_name, or_eval_decs_map[or_name], feats))

            pos_indices = np.flatnonzero((eval_df["target_leak"] == 1).to_numpy())
            for pos_i in pos_indices:
                idx_i = int(pos_i)
                row_p = eval_df.iloc[idx_i]
                rec_p = eval_recs[idx_i]
                fvals = eval_all_feat_mat[idx_i]

                def _fv(cname: str) -> float | None:
                    v = float(fvals[cand_col[cname]])
                    return round(v, 4) if math.isfinite(v) else None

                for mname, dec_list, feat_list in event_method_series:
                    dec_p = dec_list[idx_i]
                    z_map = (
                        {
                            fn: (round(float(zv), 4) if math.isfinite(float(zv)) else None)
                            for fn, zv in zip(feat_list, dec_p.z_scores, strict=True)
                        }
                        if feat_list and len(dec_p.z_scores) == len(feat_list)
                        else {}
                    )
                    ratio = (
                        round(float(dec_p.cycle_score) / float(dec_p.threshold), 4)
                        if (
                            math.isfinite(dec_p.cycle_score)
                            and dec_p.threshold is not None
                            and dec_p.threshold > 0.0
                        )
                        else None
                    )
                    event_rows.append(
                        {
                            "machine": wc,
                            "event_id": int(row_p["event_id"]),
                            "anon_cycle_idx": int(row_p["anon_cycle_idx"]),
                            "start_dt": str(row_p["meta_start_dt"]),
                            "p4a_duration_s": round(float(rec_p.p4a_duration_s), 2)
                            if rec_p.p4a_duration_s is not None
                            else None,
                            "n_p4a_samples": int(len(rec_p.p4a_samples)),
                            "pre30_fresh_n": int(rec_p.pre30_fresh_n),
                            "t_pre_temp_c": round(float(rec_p.t_pre_temp_c), 3)
                            if math.isfinite(rec_p.t_pre_temp_c)
                            else None,
                            "max_rise_c": _fv("max_rise_c"),
                            "net_rise_c": _fv("net_rise_c"),
                            "mean_rise_c": _fv("mean_rise_c"),
                            "p4a_internal_delta_c": _fv("p4a_internal_delta_c"),
                            "robust_slope_c_per_s": _fv("robust_slope_c_per_s"),
                            "max_adj_rise_rate_c_per_s": _fv("max_adj_rise_rate_c_per_s"),
                            "pos_excess_area_cs": _fv("pos_excess_area_cs"),
                            "pos_excess_dur_s": _fv("pos_excess_dur_s"),
                            "persist_second_rise_c": _fv("persist_second_rise_c"),
                            "traj_delta_dev_max_c": _fv("traj_delta_dev_max_c"),
                            "method": mname,
                            "scorable": int(dec_p.scorable),
                            "hit": int(dec_p.alarm),
                            "confirm_phase": dec_p.confirm_phase,
                            "trigger_signal": dec_p.trigger_signal,
                            "confirm_rel_cure_s": (
                                round(float(dec_p.confirm_rel_cure_s), 3)
                                if dec_p.confirm_rel_cure_s is not None
                                else None
                            ),
                            "confirm_rel_dep_s": (
                                round(float(dec_p.confirm_rel_dep_s), 3)
                                if dec_p.confirm_rel_dep_s is not None
                                else None
                            ),
                            "actual_observable_dt": _format_local_dt(dec_p.confirm_t_sec, tz_name)
                            if dec_p.alarm
                            else "",
                            "cycle_score": (
                                round(float(dec_p.cycle_score), 6) if math.isfinite(dec_p.cycle_score) else None
                            ),
                            "threshold": (
                                round(float(dec_p.threshold), 6) if dec_p.threshold is not None else None
                            ),
                            "score_to_threshold_ratio": ratio,
                            "direction_class": dec_p.direction_class,
                            "z_vector_json": json.dumps(z_map, ensure_ascii=False) if z_map else "",
                            "miss_or_unscorable_reason": dec_p.miss_or_unscorable_reason,
                        }
                    )

            # Export anonymized eval normal false alarms for primary P4A methods and dual_p4 baselines.
            norm_mask = (eval_df["target_leak"] == 0).to_numpy()
            fa_methods: list[tuple[str, list[P4ADecision], list[str]]] = [
                (mname, eval_primary_decs[mname], feats) for mname, feats, _, _ in primary_specs
            ]
            fa_methods.extend(
                [
                    ("dual_p4_tail_only", eval_tail_adapted, []),
                    ("dual_p4_early_only", eval_early_adapted, []),
                ]
            )
            for mname, dec_list, feat_list in fa_methods:
                for idx_i in np.flatnonzero(norm_mask):
                    ii = int(idx_i)
                    dec_i = dec_list[ii]
                    if not dec_i.alarm:
                        continue
                    row_i = eval_df.iloc[ii]
                    rec_i = eval_recs[ii]
                    mr = float(eval_all_feat_mat[ii, cand_col["max_rise_c"]])
                    z_map = (
                        {
                            fn: (round(float(zv), 4) if math.isfinite(float(zv)) else None)
                            for fn, zv in zip(feat_list, dec_i.z_scores, strict=True)
                        }
                        if feat_list and len(dec_i.z_scores) == len(feat_list)
                        else {}
                    )
                    false_alarm_rows.append(
                        {
                            "machine": wc,
                            "method": mname,
                            "anon_cycle_idx": int(row_i["anon_cycle_idx"]),
                            "start_dt": str(row_i["meta_start_dt"]),
                            "confirm_phase": dec_i.confirm_phase,
                            "trigger_signal": dec_i.trigger_signal,
                            "confirm_rel_cure_s": (
                                round(float(dec_i.confirm_rel_cure_s), 3)
                                if dec_i.confirm_rel_cure_s is not None
                                else None
                            ),
                            "confirm_rel_dep_s": (
                                round(float(dec_i.confirm_rel_dep_s), 3)
                                if dec_i.confirm_rel_dep_s is not None
                                else None
                            ),
                            "actual_observable_dt": _format_local_dt(dec_i.confirm_t_sec, tz_name),
                            "n_p4a_samples": int(len(rec_i.p4a_samples)),
                            "max_rise_c": round(mr, 4) if math.isfinite(mr) else None,
                            "cycle_score": round(float(dec_i.cycle_score), 6),
                            "threshold": round(float(dec_i.threshold), 6) if dec_i.threshold is not None else None,
                            "direction_class": dec_i.direction_class,
                            "z_vector_json": json.dumps(z_map, ensure_ascii=False) if z_map else "",
                            "is_post_downtime": bool(row_i["meta_is_post_downtime"]),
                            "is_post_recording_break": bool(row_i["meta_is_post_recording_break"]),
                        }
                    )

            machine_metadata[wc] = {
                "data_audit": b["data_audit"],
                "nominal_timing": timing.to_dict(),
                "p4a_primary_models": {
                    mname: {
                        "feature_names": fmod["feature_names"],
                        "direction_mode": fmod["direction_mode"],
                        "calibration": fmod["calibration"],
                        "md_spectrum": {
                            "shrinkage_lw_raw": fmod["md_model"]["shrinkage_lw_raw"],
                            "shrinkage_used": fmod["md_model"]["shrinkage_used"],
                            "min_eigenvalue": fmod["md_model"]["min_eigenvalue"],
                            "max_eigenvalue": fmod["md_model"]["max_eigenvalue"],
                            "cond_number": fmod["md_model"]["cond_number"],
                            "fit_valid_n": fmod["md_model"]["fit_valid_n"],
                            "mean": fmod["md_model"]["mean"],
                            "std": fmod["md_model"]["std"],
                        },
                    }
                    for mname, fmod in frozen_primary_models.items()
                },
                "dual_p4_calibration": dual_frozen["calibration"],
                "empirical_direction_audit": dir_audit,
                "anti_leakage": {
                    "fit_positive_count": 0,
                    "cal_positive_count": 0,
                    "eval_perturbation_max_abs_diff": float(eval_inv_diff),
                    "cal_b_p4b_intrusions": int(q_cal["b_p4b_intrusions"]),
                    "eval_b_p4b_intrusions": int(q_eval["b_p4b_intrusions"]),
                    "cal_next_tire_intrusions": int(q_cal["next_tire_intrusions"]),
                    "eval_next_tire_intrusions": int(q_eval["next_tire_intrusions"]),
                },
            }

        # Export all tables and frozen config/metadata.
        pd.DataFrame(comparison_rows).to_csv(out_dir / "comparison.csv", index=False, encoding="utf-8")
        pd.DataFrame(early_or_rows).to_csv(out_dir / "early_or_comparison.csv", index=False, encoding="utf-8")
        pd.DataFrame(event_rows).to_csv(out_dir / "events.csv", index=False, encoding="utf-8")
        pd.DataFrame(selection["candidate_audit"]).to_csv(
            out_dir / "candidate_audit.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(selection["correlation_audit"]).to_csv(
            out_dir / "candidate_correlation.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(selection["dimension_selection"]).to_csv(
            out_dir / "dimension_selection.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(quality_rows).to_csv(out_dir / "p4a_data_quality.csv", index=False, encoding="utf-8")
        pd.DataFrame(
            false_alarm_rows,
            columns=[
                "machine",
                "method",
                "anon_cycle_idx",
                "start_dt",
                "confirm_phase",
                "trigger_signal",
                "confirm_rel_cure_s",
                "confirm_rel_dep_s",
                "actual_observable_dt",
                "n_p4a_samples",
                "max_rise_c",
                "cycle_score",
                "threshold",
                "direction_class",
                "z_vector_json",
                "is_post_downtime",
                "is_post_recording_break",
            ],
        ).to_csv(out_dir / "false_alarms.csv", index=False, encoding="utf-8")

        (out_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

        metadata = {
            "experiment": "p4a_md_v1",
            "study_positioning": "retrospective_exploratory",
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
            "selection_summary": {
                "surviving_candidates": selection["surviving_candidates"],
                "primary_dim": primary_dim,
                "primary_features": primary_features,
                "selected_mv_dim": selected_mv_dim,
                "selected_mv_features": selected_mv_features,
                "fit_only_selection_invariance_max_abs_diff": float(sel_inv_diff),
            },
            "machines": machine_metadata,
        }
        _write_json(out_dir / "run_metadata.json", metadata)

        privacy = _scan_output_privacy(out_dir, all_forbidden_barcodes)
        metadata["privacy_scan"] = privacy
        _write_json(out_dir / "run_metadata.json", metadata)
        if privacy["barcode_file_hits"] > 0 or privacy["xlsx_filename_file_hits"] > 0:
            raise RuntimeError(f"Privacy scan failed on exported artifacts: {privacy}")

        for row in comparison_rows:
            if row["table_group"] in ("primary_p4a", "dual_p4_baseline", "early_or_appendix"):
                LOGGER.info(
                    "%s %-32s cov=%.4f eval_fp=%d/%d (all=%.2f sc=%.2f /1000) hits=%d/%d",
                    row["machine"],
                    row["method"],
                    row["eval_coverage"],
                    row["eval_fp"],
                    row["eval_normal_n"],
                    row["eval_fa_per_1000_all"] if row["eval_fa_per_1000_all"] is not None else float("nan"),
                    row["eval_fa_per_1000_scorable"]
                    if row["eval_fa_per_1000_scorable"] is not None
                    else float("nan"),
                    row["event_hits"],
                    row["eval_pos_events"],
                )
        LOGGER.info("Completed p4a_md experiment cleanly; privacy_scan=%s", privacy)
        return {
            "output_dir": str(out_dir),
            "selection": selection,
            "comparison": comparison_rows,
            "events": event_rows,
            "metadata": metadata,
        }
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()
