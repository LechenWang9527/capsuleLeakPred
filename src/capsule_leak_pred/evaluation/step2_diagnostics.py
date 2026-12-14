"""Step 2 causal evaluation: false-alarm phenotyping, drift defense, and P4B audit."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

LOGGER = logging.getLogger(__name__)

PHENOTYPE_PRIORITY: Tuple[str, ...] = (
    "MAD_FLOOR_COLLAPSE",
    "COLD_START_WARMUP",
    "POST_1204_REGIME_SHIFT",
    "QUANTIZATION_STEP_NOISE",
    "STOP_OR_NO_BUMP_BOUNDARY",
    "P4B_OR_LOCAL_SPIKE",
    "SUSTAINED_CANDIDATE_DRIFT",
)


def load_step2_config(path: Path) -> Dict[str, Any]:
    """Load Step 2 evaluation YAML configuration using explicit UTF-8."""
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in Step 2 config: {path}")
    return cfg


def build_scale_floor_lookup(schema: Mapping[str, Any]) -> Dict[str, float]:
    """Extract per-base-feature MAD scale floors from `feature_schema.json`."""
    group_floors: Mapping[str, float] = schema.get("rolling", {}).get("mad_floor_by_group", {})
    lookup: Dict[str, float] = {}
    for col in schema.get("columns", []):
        base = col.get("base_feature")
        grp = col.get("scale_floor_group")
        if base and grp and grp in group_floors:
            lookup[str(base)] = float(group_floors[grp])
    return lookup


def _default_floor_for_feature(feat: str, floor_lookup: Mapping[str, float]) -> float:
    if feat in floor_lookup:
        return float(floor_lookup[feat])
    if feat.startswith("temp_"):
        return 0.03
    if feat.startswith("valve_"):
        return 0.02
    if feat.startswith("pressure_"):
        return 0.0005
    return 0.001


def split_temporal_regimes(
    df: pd.DataFrame,
    *,
    december_cutoff: str,
    post_shift_cutoff: str,
    warmup_min_history: int,
    early_run_max_cycles: int,
) -> Dict[str, pd.Series]:
    """Build non-leaking temporal calibration/holdout masks and operational sub-strata.

    Calibration (`cal_nov`) strictly contains pre-cutoff nominal-normal rows (`target_leak == 0`).
    Raises `ValueError` if calibration is empty or contains any positive leak label (`target_leak == 1`).
    """
    required = {
        "meta_start_dt",
        "meta_cycle_idx",
        "meta_cycles_in_run",
        "meta_is_post_downtime",
        "meta_is_post_recording_break",
        "meta_has_unload_bump",
        "meta_vacuum_capped_by_stop",
        "target_leak",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required metadata columns for regime split: {missing}")

    dt = pd.to_datetime(df["meta_start_dt"], errors="raise")
    dec_cut = pd.Timestamp(december_cutoff)
    post04_cut = pd.Timestamp(post_shift_cutoff)

    if int(((dt < dec_cut) & (df["target_leak"] == 1)).sum()) > 0:
        raise ValueError("Leakage check failed: target_leak == 1 found inside calibration window.")

    is_norm = df["target_leak"] == 0
    is_leak = df["target_leak"] == 1
    cal_nov = (dt < dec_cut) & is_norm
    if int(cal_nov.sum()) == 0:
        raise ValueError(f"Empty pre-cutoff calibration window before {december_cutoff}.")

    eval_dec_pre04 = (dt >= dec_cut) & (dt < post04_cut) & is_norm
    eval_dec_post04 = (dt >= post04_cut) & is_norm
    eval_dec_all = (dt >= dec_cut) & is_norm

    cycles_in_run = df["meta_cycles_in_run"].astype(int)
    post_reset = df["meta_is_post_downtime"].astype(bool) | df["meta_is_post_recording_break"].astype(bool)
    warmup_blind = cycles_in_run < int(warmup_min_history)
    early_run = (cycles_in_run >= int(warmup_min_history)) & (cycles_in_run < int(early_run_max_cycles))
    steady_run = cycles_in_run >= int(early_run_max_cycles)
    no_bump = ~df["meta_has_unload_bump"].astype(bool)
    vac_capped = df["meta_vacuum_capped_by_stop"].astype(bool)

    return {
        "cal_nov": cal_nov,
        "eval_dec_pre04": eval_dec_pre04,
        "eval_dec_post04": eval_dec_post04,
        "eval_dec_all": eval_dec_all,
        "eval_leak": is_leak,
        "norm_all": is_norm,
        "post_reset": post_reset,
        "warmup_blind": warmup_blind,
        "early_run": early_run,
        "steady_run": steady_run,
        "no_bump": no_bump,
        "vac_capped": vac_capped,
        "no_bump_or_capped": no_bump | vac_capped,
    }


def _rate_pct(flagged: np.ndarray, mask: np.ndarray) -> float:
    denom = int(mask.sum())
    if denom == 0:
        return float("nan")
    return float(np.sum(flagged & mask) / denom * 100.0)


def _calibrate_series(
    values: np.ndarray,
    cal_mask: np.ndarray,
    *,
    primary_q: float,
    tail_q: float,
    low_q: float,
    high_q: float,
) -> Dict[str, float]:
    """Calibrate quantiles and robust center/scale strictly on `cal_mask`."""
    cal_vals = values[cal_mask & np.isfinite(values)]
    if cal_vals.size == 0:
        raise ValueError("Calibration slice has zero finite observations.")
    med = float(np.median(cal_vals))
    mad = float(np.median(np.abs(cal_vals - med)))
    return {
        "nov_med": med,
        "nov_mad": mad,
        "nov_q99": float(np.quantile(cal_vals, primary_q)),
        "nov_q995": float(np.quantile(cal_vals, tail_q)),
        "nov_q005": float(np.quantile(cal_vals, low_q)),
        "nov_q995_upper": float(np.quantile(cal_vals, high_q)),
        "nov_max": float(np.max(cal_vals)),
    }


def _score_alert_series(
    values: np.ndarray,
    flagged: np.ndarray,
    masks: Mapping[str, pd.Series],
    *,
    two_sided: bool,
    cal_stats: Mapping[str, float],
) -> Dict[str, Any]:
    """Compute coverage, stratified FA rates, and space-consistent separation metrics."""
    finite = np.isfinite(values)
    cal_m = masks["cal_nov"].to_numpy() & finite
    pre04_m = masks["eval_dec_pre04"].to_numpy() & finite
    post04_m = masks["eval_dec_post04"].to_numpy() & finite
    early_m = masks["early_run"].to_numpy() & masks["norm_all"].to_numpy() & finite
    steady_dec04_m = masks["steady_run"].to_numpy() & post04_m
    norm_all_m = masks["norm_all"].to_numpy() & finite
    leak_m = masks["eval_leak"].to_numpy() & finite

    valid_pct = float(finite.mean() * 100.0)
    med = cal_stats["nov_med"]

    # Unified evaluation space: absolute deviation from Nov median for two-sided, raw values for one-sided
    score_arr = np.abs(values - med) if two_sided else values
    norm_scores = score_arr[norm_all_m]
    dec04_scores = score_arr[post04_m]
    norm_max = float(np.max(norm_scores)) if norm_scores.size > 0 else float("nan")
    dec04_max = float(np.max(dec04_scores)) if dec04_scores.size > 0 else float("nan")

    if int(leak_m.sum()) > 0:
        leak_raw = float(values[leak_m][0])
        leak_score = float(score_arr[leak_m][0])
        leak_rank = int(1 + np.sum(score_arr[finite] > leak_score))
        leak_detected = bool(flagged[leak_m][0])
    else:
        leak_raw = float("nan")
        leak_score = float("nan")
        leak_rank = -1
        leak_detected = False

    if np.isfinite(leak_score) and np.isfinite(norm_max):
        margin_abs = float(leak_score - norm_max)
        ref_center = 0.0 if two_sided else med
        denom = abs(norm_max - ref_center)
        margin_ratio = float((leak_score - ref_center) / max(denom, 1e-6))
    else:
        margin_abs = float("nan")
        margin_ratio = float("nan")

    return {
        "valid_count": int(finite.sum()),
        "total_count": int(values.size),
        "valid_coverage_pct": valid_pct,
        "two_sided": bool(two_sided),
        "nov_med": float(med),
        "nov_q99": float(cal_stats["nov_q99"]),
        "nov_q005": float(cal_stats["nov_q005"]),
        "nov_q995": float(cal_stats["nov_q995_upper"]),
        "fa_nov_pct": _rate_pct(flagged, cal_m),
        "fa_dec_pre04_pct": _rate_pct(flagged, pre04_m),
        "fa_dec_post04_pct": _rate_pct(flagged, post04_m),
        "fa_early_run_pct": _rate_pct(flagged, early_m),
        "fa_steady_dec04_pct": _rate_pct(flagged, steady_dec04_m),
        "norm_max": norm_max,
        "dec04_max": dec04_max,
        "leak_value": leak_raw,
        "leak_eval_score": leak_score,
        "leak_detected": leak_detected,
        "leak_rank": leak_rank,
        "leak_margin_vs_norm_max": margin_abs,
        "leak_margin_ratio": margin_ratio,
    }


def evaluate_causal_vs_absolute(
    df: pd.DataFrame,
    schema: Mapping[str, Any],
    masks: Mapping[str, pd.Series],
    cfg: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare ABS, ROBUST_Z(K), DELTA(K), and strict DUAL_GATE(K) across K in {5, 10, 20}."""
    cal_cfg = cfg["calibration"]
    primary_q = float(cal_cfg["primary_quantile"])
    tail_q = float(cal_cfg["tail_quantile"])
    low_q = float(cal_cfg["two_sided_low_quantile"])
    high_q = float(cal_cfg["two_sided_high_quantile"])
    dg_delta_q = float(cal_cfg["dual_gate_nov_delta_quantile"])

    windows = [int(w) for w in cfg["rolling"]["windows"]]
    delta_bases: List[str] = list(schema.get("rolling", {}).get("delta_features", []))
    two_sided_set = set(cfg["features"].get("two_sided_features", []))
    min_deltas: Mapping[str, float] = cfg["features"].get("dual_gate_min_delta", {})
    floor_lookup = build_scale_floor_lookup(schema)
    tol_factor = float(cfg.get("phenotyping", {}).get("mad_floor_tolerance_factor", 1.25))

    cal_nov_mask = masks["cal_nov"].to_numpy()
    norm_all_mask = masks["norm_all"].to_numpy()
    rows: List[Dict[str, Any]] = []

    for base in delta_bases:
        if base not in df.columns:
            LOGGER.warning("Configured delta base missing from table: %s", base)
            continue
        is_two_sided = base in two_sided_set

        # 1) ABS baseline
        abs_vals = pd.to_numeric(df[base], errors="coerce").to_numpy(dtype=np.float64)
        abs_cal = _calibrate_series(
            abs_vals, cal_nov_mask, primary_q=primary_q, tail_q=tail_q, low_q=low_q, high_q=high_q
        )
        abs_flag = (
            (abs_vals < abs_cal["nov_q005"]) | (abs_vals > abs_cal["nov_q995_upper"])
            if is_two_sided
            else (abs_vals > abs_cal["nov_q99"])
        ) & np.isfinite(abs_vals)
        abs_desc = (
            f"x<{abs_cal['nov_q005']:.3g} or x>{abs_cal['nov_q995_upper']:.3g}"
            if is_two_sided
            else f"x>{abs_cal['nov_q99']:.4g}"
        )
        rec = _score_alert_series(abs_vals, abs_flag, masks, two_sided=is_two_sided, cal_stats=abs_cal)
        rows.append(
            {
                "feature": base,
                "mode": "ABS",
                "window_k": 0,
                "threshold_desc": abs_desc,
                "tau_delta_used": float("nan"),
                "tau_delta_source": "n/a",
                "norm_floor_collapse_alerts": 0,
                **rec,
            }
        )

        # 2) Causal rolling families over K in {5, 10, 20}
        floor_min = float(min_deltas.get(base, 0.0))
        schema_floor = _default_floor_for_feature(base, floor_lookup)
        for k in windows:
            rz_col = f"{base}__robust_z_k{k}"
            dl_col = f"{base}__delta_k{k}"
            if rz_col not in df.columns or dl_col not in df.columns:
                continue

            rz_vals = pd.to_numeric(df[rz_col], errors="coerce").to_numpy(dtype=np.float64)
            dl_vals = pd.to_numeric(df[dl_col], errors="coerce").to_numpy(dtype=np.float64)
            rz_cal = _calibrate_series(
                rz_vals, cal_nov_mask, primary_q=primary_q, tail_q=tail_q, low_q=low_q, high_q=high_q
            )
            dl_cal = _calibrate_series(
                dl_vals, cal_nov_mask, primary_q=primary_q, tail_q=tail_q, low_q=low_q, high_q=high_q
            )

            finite_both = np.isfinite(rz_vals) & np.isfinite(dl_vals)
            # Detect scale-floor bound observations via exact identity implied_scale = |delta| / |robust_z|
            with np.errstate(divide="ignore", invalid="ignore"):
                implied_scale = np.where(np.abs(rz_vals) > 1e-12, np.abs(dl_vals) / np.abs(rz_vals), np.inf)
            is_floor_bound = finite_both & (implied_scale <= tol_factor * schema_floor) & (np.abs(rz_vals) > 1e-6)

            rz_flag = (
                (rz_vals < rz_cal["nov_q005"]) | (rz_vals > rz_cal["nov_q995_upper"])
                if is_two_sided
                else (rz_vals > rz_cal["nov_q99"])
            ) & np.isfinite(rz_vals)
            rz_desc = (
                f"rz<{rz_cal['nov_q005']:.2f} or rz>{rz_cal['nov_q995_upper']:.2f}"
                if is_two_sided
                else f"rz>{rz_cal['nov_q99']:.3g}"
            )
            rz_rec = _score_alert_series(rz_vals, rz_flag, masks, two_sided=is_two_sided, cal_stats=rz_cal)
            rows.append(
                {
                    "feature": base,
                    "mode": "ROBUST_Z",
                    "window_k": k,
                    "threshold_desc": rz_desc,
                    "tau_delta_used": float("nan"),
                    "tau_delta_source": "n/a",
                    "norm_floor_collapse_alerts": int(np.sum(rz_flag & norm_all_mask & is_floor_bound)),
                    **rz_rec,
                }
            )

            dl_flag = (
                (dl_vals < dl_cal["nov_q005"]) | (dl_vals > dl_cal["nov_q995_upper"])
                if is_two_sided
                else (dl_vals > dl_cal["nov_q99"])
            ) & np.isfinite(dl_vals)
            dl_desc = (
                f"dl<{dl_cal['nov_q005']:.3g} or dl>{dl_cal['nov_q995_upper']:.3g}"
                if is_two_sided
                else f"dl>{dl_cal['nov_q99']:.3g}"
            )
            dl_rec = _score_alert_series(dl_vals, dl_flag, masks, two_sided=is_two_sided, cal_stats=dl_cal)
            rows.append(
                {
                    "feature": base,
                    "mode": "DELTA",
                    "window_k": k,
                    "threshold_desc": dl_desc,
                    "tau_delta_used": float("nan"),
                    "tau_delta_source": "n/a",
                    "norm_floor_collapse_alerts": 0,
                    **dl_rec,
                }
            )

            # Strict planned DUAL_GATE: delta > max(Cal-Nov q95, practical floor) AND robust_z tail exceedance
            dl_cal_finite = dl_vals[cal_nov_mask & np.isfinite(dl_vals)]
            cal_dl_q95 = float(np.quantile(np.abs(dl_cal_finite) if is_two_sided else dl_cal_finite, dg_delta_q))
            tau_delta = max(cal_dl_q95, floor_min)
            tau_src = "nov_q95" if cal_dl_q95 > floor_min else "config_floor"
            if is_two_sided:
                gate_pass = np.abs(dl_vals) > tau_delta
                dg_flag = rz_flag & gate_pass
                dg_score = np.where(gate_pass, rz_vals, rz_cal["nov_med"])
                dg_desc = f"(rz<{rz_cal['nov_q005']:.2f}|rz>{rz_cal['nov_q995_upper']:.2f}) & |dl|>{tau_delta:.3g}"
            else:
                gate_pass = dl_vals > tau_delta
                dg_flag = rz_flag & gate_pass
                dg_score = np.where(gate_pass, rz_vals, 0.0)
                dg_desc = f"rz>{rz_cal['nov_q99']:.2f} & dl>{tau_delta:.3g}"
            dg_score = np.where(finite_both, dg_score, np.nan)
            dg_rec = _score_alert_series(dg_score, dg_flag, masks, two_sided=is_two_sided, cal_stats=rz_cal)
            rows.append(
                {
                    "feature": base,
                    "mode": "DUAL_GATE",
                    "window_k": k,
                    "threshold_desc": dg_desc,
                    "tau_delta_used": tau_delta,
                    "tau_delta_source": tau_src,
                    "norm_floor_collapse_alerts": int(np.sum(dg_flag & norm_all_mask & is_floor_bound)),
                    **dg_rec,
                }
            )

    comp_df = pd.DataFrame(rows)

    # Aggregate window summary across modes cleanly
    summary_rows: List[Dict[str, Any]] = []
    for (mode, k), grp in comp_df.groupby(["mode", "window_k"], sort=False):
        temp_grp = grp[grp["feature"].str.startswith("temp_")]
        summary_rows.append(
            {
                "mode": mode,
                "window_k": int(k),
                "feature_count": int(len(grp)),
                "mean_coverage_pct": float(grp["valid_coverage_pct"].mean()),
                "mean_fa_nov_pct": float(grp["fa_nov_pct"].mean()),
                "mean_fa_dec_pre04_pct": float(grp["fa_dec_pre04_pct"].mean()),
                "max_fa_dec_post04_pct": float(grp["fa_dec_post04_pct"].max()),
                "mean_fa_dec_post04_pct": float(grp["fa_dec_post04_pct"].mean()),
                "mean_fa_early_run_pct": float(grp["fa_early_run_pct"].mean()),
                "rank1_leak_features_all": int((grp["leak_rank"] == 1).sum()),
                "rank1_leak_features_temp": int((temp_grp["leak_rank"] == 1).sum()),
                "total_floor_collapse_alerts": int(grp["norm_floor_collapse_alerts"].sum()),
                "median_temp_leak_margin_ratio": float(temp_grp["leak_margin_ratio"].median()),
            }
        )
    window_df = pd.DataFrame(summary_rows)
    return comp_df, window_df


def _classify_outlier_flags(
    row: pd.Series,
    *,
    probes: Sequence[str],
    step_probes: Sequence[str],
    stop_probes: Sequence[str],
    p4b_probes: Sequence[str],
    floor_lookup: Mapping[str, float],
    tol_factor: float,
    quant_steady_delta_c: float,
    two_sided_set: set[str],
    cal_abs: Mapping[str, Mapping[str, float]],
    cal_rz: Mapping[str, Mapping[str, float]],
    cal_dl: Mapping[str, Mapping[str, float]],
) -> Tuple[str, bool, bool, bool, bool, bool]:
    """Classify each flagged normal cycle using exact planned priority and verified triggers."""
    any_abs_hit = False
    any_dl_hit = False
    any_rz_hit = False
    mad_collapse_verified = False
    step_probe_hit = False
    stop_probe_hit = False
    p4b_probe_hit = False
    non_p4b_steady_hit = False

    step_set = set(step_probes)
    stop_set = set(stop_probes)
    p4b_set = set(p4b_probes)

    for c in probes:
        two_sided = c in two_sided_set
        av = row.get(c)
        rv = row.get(f"{c}__robust_z_k10")
        dv = row.get(f"{c}__delta_k10")

        a_hit = pd.notna(av) and (
            (float(av) < cal_abs[c]["nov_q005"] or float(av) > cal_abs[c]["nov_q995_upper"])
            if two_sided
            else (float(av) > cal_abs[c]["nov_q99"])
        )
        r_hit = pd.notna(rv) and (
            (float(rv) < cal_rz[c]["nov_q005"] or float(rv) > cal_rz[c]["nov_q995_upper"])
            if two_sided
            else (float(rv) > cal_rz[c]["nov_q99"])
        )
        d_hit = pd.notna(dv) and (
            (float(dv) < cal_dl[c]["nov_q005"] or float(dv) > cal_dl[c]["nov_q995_upper"])
            if two_sided
            else (float(dv) > cal_dl[c]["nov_q99"])
        )

        any_abs_hit |= a_hit
        any_rz_hit |= r_hit
        any_dl_hit |= d_hit

        if r_hit and (not a_hit) and (not d_hit) and pd.notna(dv) and abs(float(rv)) > 1e-6:
            implied_scale = abs(float(dv)) / abs(float(rv))
            schema_floor = _default_floor_for_feature(c, floor_lookup)
            if implied_scale <= tol_factor * schema_floor:
                mad_collapse_verified = True

        trig = a_hit or r_hit or d_hit
        if trig:
            if c in step_set:
                step_probe_hit = True
            if c in stop_set:
                stop_probe_hit = True
            if c in p4b_set:
                p4b_probe_hit = True
            else:
                non_p4b_steady_hit = True

    # Strictly require ABS non-exceedance overall too so ABS-high spikes do not masquerade as MAD artifacts
    flag_mad = bool(mad_collapse_verified and (not any_abs_hit))
    flag_cold = bool(
        int(row["meta_cycles_in_run"]) < 10
        or bool(row["meta_is_post_downtime"])
        or bool(row["meta_is_post_recording_break"])
    )
    flag_shift = bool((str(row["meta_start_dt"]) >= "2026-12-04") and any_abs_hit and (not any_dl_hit))
    flag_stop = bool(((not bool(row["meta_has_unload_bump"])) or bool(row["meta_vacuum_capped_by_stop"])) and stop_probe_hit)

    p2b_dl = float(row["temp_P2B_mean_c__delta_k10"]) if pd.notna(row.get("temp_P2B_mean_c__delta_k10")) else 0.0
    p4a_dl = float(row["temp_P4A_rise_c__delta_k10"]) if pd.notna(row.get("temp_P4A_rise_c__delta_k10")) else 0.0
    steady_mild = abs(p2b_dl) <= quant_steady_delta_c and abs(p4a_dl) <= quant_steady_delta_c
    flag_step = bool(step_probe_hit and steady_mild)

    # Priority aligned with planned taxonomy: MAD collapse -> Cold start -> 12/04 shift -> Step noise -> Stop boundary -> P4B local -> Sustained drift
    if flag_mad:
        primary = "MAD_FLOOR_COLLAPSE"
    elif flag_cold:
        primary = "COLD_START_WARMUP"
    elif flag_shift:
        primary = "POST_1204_REGIME_SHIFT"
    elif flag_step:
        primary = "QUANTIZATION_STEP_NOISE"
    elif flag_stop:
        primary = "STOP_OR_NO_BUMP_BOUNDARY"
    elif p4b_probe_hit and (not non_p4b_steady_hit) and steady_mild:
        primary = "P4B_OR_LOCAL_SPIKE"
    else:
        primary = "SUSTAINED_CANDIDATE_DRIFT"

    return primary, flag_mad, flag_cold, flag_shift, flag_step, flag_stop


def audit_normal_outliers(
    df: pd.DataFrame,
    schema: Mapping[str, Any],
    masks: Mapping[str, pd.Series],
    cfg: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Identify and phenotype normal-tire false-alarm candidates across ABS, ROBUST_Z(10), and DELTA(10)."""
    ph_cfg = cfg["phenotyping"]
    probes: List[str] = [c for c in ph_cfg["outlier_probe_features"] if c in df.columns]
    two_sided_set = set(cfg["features"].get("two_sided_features", []))
    floor_lookup = build_scale_floor_lookup(schema)
    cal_nov_mask = masks["cal_nov"].to_numpy()
    cal_cfg = cfg["calibration"]
    q_p = float(cal_cfg["primary_quantile"])
    low_q = float(cal_cfg["two_sided_low_quantile"])
    high_q = float(cal_cfg["two_sided_high_quantile"])

    cal_abs: Dict[str, Dict[str, float]] = {}
    cal_rz: Dict[str, Dict[str, float]] = {}
    cal_dl: Dict[str, Dict[str, float]] = {}

    norm_df = df[masks["norm_all"]].copy()
    score_abs = np.zeros(len(norm_df), dtype=np.float64)
    score_rz = np.zeros(len(norm_df), dtype=np.float64)
    score_dl = np.zeros(len(norm_df), dtype=np.float64)
    any_flagged = np.zeros(len(norm_df), dtype=bool)

    for c in probes:
        two_sided = c in two_sided_set
        abs_v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        ca = _calibrate_series(abs_v, cal_nov_mask, primary_q=q_p, tail_q=0.995, low_q=low_q, high_q=high_q)
        cal_abs[c] = ca
        norm_abs = pd.to_numeric(norm_df[c], errors="coerce").to_numpy(dtype=np.float64)
        if two_sided:
            dev_norm = np.abs(norm_abs - ca["nov_med"])
            ref_dev = max(abs(ca["nov_q995_upper"] - ca["nov_med"]), abs(ca["nov_med"] - ca["nov_q005"]), 1e-6)
            ratio_abs = np.where(np.isfinite(norm_abs), dev_norm / ref_dev, 0.0)
            any_flagged |= np.isfinite(norm_abs) & ((norm_abs < ca["nov_q005"]) | (norm_abs > ca["nov_q995_upper"]))
        else:
            ratio_abs = np.where(
                np.isfinite(norm_abs), (norm_abs - ca["nov_med"]) / max(ca["nov_q99"] - ca["nov_med"], 1e-6), 0.0
            )
            any_flagged |= np.isfinite(norm_abs) & (norm_abs > ca["nov_q99"])
        score_abs = np.maximum(score_abs, ratio_abs)

        rz_col = f"{c}__robust_z_k10"
        if rz_col in df.columns:
            rz_v = pd.to_numeric(df[rz_col], errors="coerce").to_numpy(dtype=np.float64)
            cr = _calibrate_series(rz_v, cal_nov_mask, primary_q=q_p, tail_q=0.995, low_q=low_q, high_q=high_q)
            cal_rz[c] = cr
            norm_rz = pd.to_numeric(norm_df[rz_col], errors="coerce").to_numpy(dtype=np.float64)
            score_rz = np.maximum(
                score_rz,
                np.where(np.isfinite(norm_rz), np.abs(norm_rz) if two_sided else norm_rz, 0.0),
            )
            if two_sided:
                any_flagged |= np.isfinite(norm_rz) & ((norm_rz < cr["nov_q005"]) | (norm_rz > cr["nov_q995_upper"]))
            else:
                any_flagged |= np.isfinite(norm_rz) & (norm_rz > cr["nov_q99"])

        dl_col = f"{c}__delta_k10"
        if dl_col in df.columns:
            dl_v = pd.to_numeric(df[dl_col], errors="coerce").to_numpy(dtype=np.float64)
            cd = _calibrate_series(dl_v, cal_nov_mask, primary_q=q_p, tail_q=0.995, low_q=low_q, high_q=high_q)
            cal_dl[c] = cd
            norm_dl = pd.to_numeric(norm_df[dl_col], errors="coerce").to_numpy(dtype=np.float64)
            if two_sided:
                ref_d = max(abs(cd["nov_q995_upper"]), abs(cd["nov_q005"]), 1e-6)
                ratio_dl = np.where(np.isfinite(norm_dl), np.abs(norm_dl) / ref_d, 0.0)
                any_flagged |= np.isfinite(norm_dl) & ((norm_dl < cd["nov_q005"]) | (norm_dl > cd["nov_q995_upper"]))
            else:
                ratio_dl = np.where(np.isfinite(norm_dl), norm_dl / max(cd["nov_q99"], 1e-6), 0.0)
                any_flagged |= np.isfinite(norm_dl) & (norm_dl > cd["nov_q99"])
            score_dl = np.maximum(score_dl, ratio_dl)

    norm_df["lens_score_abs_norm"] = score_abs
    norm_df["lens_score_rz_k10"] = score_rz
    norm_df["lens_score_delta_norm"] = score_dl
    norm_df["flagged_any_probe"] = any_flagged

    flagged_df = norm_df[norm_df["flagged_any_probe"]].copy()
    flag_tuples = flagged_df.apply(
        _classify_outlier_flags,
        axis=1,
        probes=probes,
        step_probes=ph_cfg.get("step_noise_probes", []),
        stop_probes=ph_cfg.get("stop_boundary_probes", []),
        p4b_probes=ph_cfg.get("p4b_local_probes", []),
        floor_lookup=floor_lookup,
        tol_factor=float(ph_cfg.get("mad_floor_tolerance_factor", 1.25)),
        quant_steady_delta_c=float(ph_cfg["quantization_steady_delta_c"]),
        two_sided_set=two_sided_set,
        cal_abs=cal_abs,
        cal_rz=cal_rz,
        cal_dl=cal_dl,
    )
    flagged_df["phenotype"] = [t[0] for t in flag_tuples]
    flagged_df["flag_mad_collapse"] = [t[1] for t in flag_tuples]
    flagged_df["flag_cold_start"] = [t[2] for t in flag_tuples]
    flagged_df["flag_post1204_shift"] = [t[3] for t in flag_tuples]
    flagged_df["flag_step_noise"] = [t[4] for t in flag_tuples]
    flagged_df["flag_stop_boundary"] = [t[5] for t in flag_tuples]
    flagged_df["regime_window"] = np.where(flagged_df["meta_start_dt"] < cfg["temporal_split"]["december_cutoff"], "NOV", "DEC")

    breakdown_rows: List[Dict[str, Any]] = []
    total_flagged = len(flagged_df)
    for ph in PHENOTYPE_PRIORITY:
        sub = flagged_df[flagged_df["phenotype"] == ph]
        cnt = len(sub)
        breakdown_rows.append(
            {
                "phenotype": ph,
                "flagged_count": cnt,
                "share_of_flagged_pct": float(cnt / total_flagged * 100.0) if total_flagged > 0 else 0.0,
                "nov_count": int((sub["regime_window"] == "NOV").sum()),
                "dec_count": int((sub["regime_window"] == "DEC").sum()),
                "mean_max_rz_k10": float(sub["lens_score_rz_k10"].mean()) if cnt > 0 else float("nan"),
                "max_p2b_delta_k10": float(sub["temp_P2B_mean_c__delta_k10"].max())
                if cnt > 0 and "temp_P2B_mean_c__delta_k10" in sub.columns
                else float("nan"),
            }
        )
    breakdown_df = pd.DataFrame(breakdown_rows)

    # Full union export without silent truncation (unless export limit set below union size explicitly)
    top_n = int(ph_cfg["top_n_per_lens"])
    top_idx = (
        set(flagged_df.nlargest(top_n, "lens_score_rz_k10").index)
        | set(flagged_df.nlargest(top_n, "lens_score_delta_norm").index)
        | set(flagged_df.nlargest(top_n, "lens_score_abs_norm").index)
    )
    export_cols = [
        "meta_cycle_idx",
        "meta_start_dt",
        "regime_window",
        "phenotype",
        "flag_mad_collapse",
        "flag_cold_start",
        "flag_post1204_shift",
        "flag_step_noise",
        "flag_stop_boundary",
        "meta_cycles_in_run",
        "meta_is_post_downtime",
        "meta_is_post_recording_break",
        "meta_has_unload_bump",
        "meta_vacuum_capped_by_stop",
        "lens_score_abs_norm",
        "lens_score_rz_k10",
        "lens_score_delta_norm",
        "temp_P2B_mean_c",
        "temp_P2B_mean_c__delta_k10",
        "temp_P2B_mean_c__robust_z_k10",
        "temp_P4A_rise_c",
        "temp_P4A_rise_c__delta_k10",
        "temp_P4A_rise_c__robust_z_k10",
        "temp_P4B_mean_c",
        "temp_P4B_mean_c__delta_k10",
        "temp_P4B_mean_c__robust_z_k10",
    ]
    export_cols = [c for c in export_cols if c in flagged_df.columns]
    audit_df = (
        flagged_df.loc[sorted(top_idx), export_cols]
        .sort_values(["lens_score_delta_norm", "lens_score_rz_k10"], ascending=False)
        .head(int(ph_cfg["audit_export_limit"]))
        .reset_index(drop=True)
    )
    audit_meta = {
        "probe_count": len(probes),
        "total_flagged_normal_cycles": total_flagged,
        "top_union_count": len(top_idx),
        "exported_audit_rows": len(audit_df),
        "overlap_mad_and_cold_start": int((flagged_df["flag_mad_collapse"] & flagged_df["flag_cold_start"]).sum()),
    }
    return breakdown_df, audit_df, audit_meta


def _classify_p4b_role(row: Mapping[str, Any], *, common_in_dec04: bool) -> str:
    """Assign physical role for each B/P4B predictor cleanly without fabricated constancy or z-artifacts."""
    if bool(row["is_truly_constant"]):
        return "Constant_Zero_Floor"
    rank_val = row["leak_rank_abs"]
    rank = int(rank_val) if pd.notna(rank_val) else 999999
    fa_dec04 = float(row["fa_dec_post04_abs_pct"])
    z_nov = float(row["leak_z_nov"])
    if rank <= 3 and fa_dec04 < 10.0 and abs(z_nov) >= 10.0 and not common_in_dec04:
        return "Confirmatory_Carryover" if str(row["feature"]).startswith("temp_B_") else "Primary"
    if z_nov <= -3.0 and (not common_in_dec04) and fa_dec04 < 30.0:
        return "Inversion_Sensitive"
    if fa_dec04 >= 20.0:
        return "Drift_Prone_Noisy"
    if abs(z_nov) < 2.0 and rank > 200:
        return "Low_Discrimination"
    return "Secondary_Weak"


def evaluate_p4b_vacuum_features(
    df: pd.DataFrame,
    schema: Mapping[str, Any],
    masks: Mapping[str, pd.Series],
    cfg: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Audit all B/P4B features with schema scale floors, month-stratified capping, and clean missing sorting."""
    bases = [
        c["name"]
        for c in schema.get("columns", [])
        if c.get("group") == "phase_sensor" and ("_P4B_" in c["name"] or "_B_" in c["name"])
    ]
    floor_lookup = build_scale_floor_lookup(schema)
    cal_nov_mask = masks["cal_nov"].to_numpy()
    post04_mask = masks["eval_dec_post04"].to_numpy()
    no_bump_mask = masks["no_bump"].to_numpy()
    vac_cap_mask = masks["vac_capped"].to_numpy() & masks["norm_all"].to_numpy()
    nov_uncapped_m = cal_nov_mask & (~masks["vac_capped"].to_numpy())
    nov_capped_m = cal_nov_mask & masks["vac_capped"].to_numpy()
    dec04_uncapped_m = post04_mask & (~masks["vac_capped"].to_numpy())
    dec04_capped_m = post04_mask & masks["vac_capped"].to_numpy()
    leak_mask = masks["eval_leak"].to_numpy()

    two_sided_set = set(cfg["features"].get("two_sided_features", []))
    q_p = float(cfg["calibration"]["primary_quantile"])
    low_q = float(cfg["calibration"]["two_sided_low_quantile"])
    high_q = float(cfg["calibration"]["two_sided_high_quantile"])

    ranking_rows: List[Dict[str, Any]] = []
    for feat in bases:
        if feat not in df.columns:
            continue
        vals = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        valid_vals = vals[finite]
        is_constant = bool(valid_vals.size == 0 or np.unique(valid_vals).size <= 1)
        is_two_sided = feat in two_sided_set

        nov_vals = vals[cal_nov_mask & finite]
        post04_vals = vals[post04_mask & finite]
        no_bump_finite = int(np.sum(finite & no_bump_mask))

        nov_med = float(np.median(nov_vals)) if nov_vals.size > 0 else float("nan")
        nov_iqr = float(np.quantile(nov_vals, 0.75) - np.quantile(nov_vals, 0.25)) if nov_vals.size > 0 else float("nan")
        nov_mad = float(np.median(np.abs(nov_vals - nov_med))) if nov_vals.size > 0 else float("nan")
        practical_floor = _default_floor_for_feature(feat, floor_lookup)
        scale = max(1.4826 * nov_mad, practical_floor) if np.isfinite(nov_mad) else float("nan")
        nov_q99 = float(np.quantile(nov_vals, q_p)) if nov_vals.size > 0 else float("nan")
        nov_q005 = float(np.quantile(nov_vals, low_q)) if nov_vals.size > 0 else float("nan")
        nov_q995 = float(np.quantile(nov_vals, high_q)) if nov_vals.size > 0 else float("nan")

        if is_two_sided and np.isfinite(nov_q005):
            flagged = ((vals < nov_q005) | (vals > nov_q995)) & finite
        elif np.isfinite(nov_q99):
            flagged = (vals > nov_q99) & finite
        else:
            flagged = np.zeros_like(finite, dtype=bool)

        fa_dec04 = _rate_pct(flagged, post04_mask & finite)
        dec04_med = float(np.median(post04_vals)) if post04_vals.size > 0 else float("nan")

        if int(leak_mask.sum()) > 0 and finite[leak_mask][0]:
            leak_val = float(vals[leak_mask][0])
            leak_z = float((leak_val - nov_med) / scale) if np.isfinite(scale) else float("nan")
            if is_constant:
                leak_rank: Optional[int] = int(finite.sum())
            elif is_two_sided and np.isfinite(nov_med):
                leak_rank = int(1 + np.sum(np.abs(valid_vals - nov_med) > abs(leak_val - nov_med)))
            else:
                leak_rank = int(1 + np.sum(valid_vals > leak_val))
            dec04_equal_share = (
                float(np.mean(np.isclose(post04_vals, leak_val, atol=1e-9))) if post04_vals.size > 0 else 0.0
            )
            common_in_dec04 = bool(dec04_equal_share >= 0.25 or (np.isfinite(dec04_med) and abs(leak_val - dec04_med) <= practical_floor))
        else:
            leak_val = float("nan")
            leak_z = float("nan")
            leak_rank = None
            common_in_dec04 = False

        # Compute normal robust-z Dec04 FA% regardless of leak missingness
        rz_col = f"{feat}__robust_z_k10"
        rz_vals = pd.to_numeric(df[rz_col], errors="coerce").to_numpy(dtype=np.float64) if rz_col in df.columns else None
        if rz_vals is not None:
            rz_nov = rz_vals[cal_nov_mask & np.isfinite(rz_vals)]
            rz_post04_m = post04_mask & np.isfinite(rz_vals)
            if rz_nov.size > 0 and rz_post04_m.any():
                rz_q99 = float(np.quantile(rz_nov, q_p))
                rz_fa_dec04 = _rate_pct(
                    ((rz_vals < float(np.quantile(rz_nov, low_q))) | (rz_vals > float(np.quantile(rz_nov, high_q))))
                    if is_two_sided
                    else (rz_vals > rz_q99),
                    rz_post04_m,
                )
            else:
                rz_fa_dec04 = float("nan")
            leak_rz_k10 = (
                float(rz_vals[leak_mask][0])
                if int(leak_mask.sum()) > 0 and np.isfinite(rz_vals[leak_mask][0])
                else float("nan")
            )
        else:
            rz_fa_dec04 = float("nan")
            leak_rz_k10 = float("nan")

        row_dict: Dict[str, Any] = {
            "feature": feat,
            "is_truly_constant": is_constant,
            "missing_count": int(vals.size - finite.sum()),
            "no_bump_finite_count": no_bump_finite,
            "nov_med": nov_med,
            "nov_iqr": nov_iqr,
            "nov_q99": nov_q99,
            "dec04_med": dec04_med,
            "nov_uncapped_med": float(np.median(vals[nov_uncapped_m & finite])) if np.any(nov_uncapped_m & finite) else float("nan"),
            "nov_capped_med": float(np.median(vals[nov_capped_m & finite])) if np.any(nov_capped_m & finite) else float("nan"),
            "dec04_uncapped_med": float(np.median(vals[dec04_uncapped_m & finite])) if np.any(dec04_uncapped_m & finite) else float("nan"),
            "dec04_capped_med": float(np.median(vals[dec04_capped_m & finite])) if np.any(dec04_capped_m & finite) else float("nan"),
            "fa_dec_post04_abs_pct": fa_dec04,
            "fa_dec_post04_rz10_pct": rz_fa_dec04,
            "leak_value": leak_val,
            "leak_z_nov": leak_z,
            "leak_rz_k10": leak_rz_k10,
            "leak_rank_abs": leak_rank,
            "valid_count": int(finite.sum()),
        }
        row_dict["role_classification"] = _classify_p4b_role(row_dict, common_in_dec04=common_in_dec04)
        ranking_rows.append(row_dict)

    ranking_df = pd.DataFrame(ranking_rows).sort_values(
        by=["leak_rank_abs", "feature"], ascending=[True, True], na_position="last"
    ).reset_index(drop=True)

    leak_indices = np.where(leak_mask)[0]
    pred_cols = [
        "meta_cycle_idx",
        "meta_start_dt",
        "meta_cycle_duration_sec",
        "target_leak",
        "temp_P4A_rise_c",
        "temp_P4A_peak_c",
        "temp_B_min_c",
        "temp_P4B_mean_c",
        "temp_P4B_early_rise_c",
        "temp_P4B_early_rise_slope_c_per_s",
        "pressure_P4B_mean_bar",
        "valve_P4B_mean_pct",
    ]
    pred_cols = [c for c in pred_cols if c in df.columns]
    if leak_indices.size > 0:
        lp = int(leak_indices[0])
        take = [i for i in range(max(0, lp - 3), lp + 1)]
        pred_df = df.iloc[take][pred_cols].copy()
        offsets = [f"t{i - lp}" if i < lp else "LEAK_t0" for i in take]
        pred_df.insert(0, "rel_position", offsets)
        pred_df = pred_df.reset_index(drop=True)
    else:
        pred_df = pd.DataFrame(columns=["rel_position"] + pred_cols)

    return ranking_df, pred_df


def summarize_exploratory_window_tradeoff(
    comp_df: pd.DataFrame,
    window_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Summarize window K=5/10/20 trade-offs explicitly as exploratory without consuming Step 3 holdout status."""
    dg = window_df[window_df["mode"] == "DUAL_GATE"].copy()
    rz = window_df[window_df["mode"] == "ROBUST_Z"].copy()
    if dg.empty:
        return {"exploratory_status": "no_rolling_modes", "candidate_windows_retained_for_step3": []}

    # Check survival of Cycle 3 & Cycle 1955 under strict DUAL_GATE
    survival_examples: List[Dict[str, Any]] = []
    for k in sorted(dg["window_k"].unique()):
        dg_k = comp_df[(comp_df["mode"] == "DUAL_GATE") & (comp_df["window_k"] == k)]
        rz_k = comp_df[(comp_df["mode"] == "ROBUST_Z") & (comp_df["window_k"] == k)]
        survival_examples.append(
            {
                "window_k": int(k),
                "robust_z_floor_collapse_alerts": int(rz_k["norm_floor_collapse_alerts"].sum()),
                "dual_gate_floor_collapse_alerts": int(dg_k["norm_floor_collapse_alerts"].sum()),
                "dual_gate_mean_fa_dec_post04_pct": float(dg_k["fa_dec_post04_pct"].mean()),
                "robust_z_mean_fa_dec_post04_pct": float(rz_k["fa_dec_post04_pct"].mean()),
                "dual_gate_rank1_temp_features": int(
                    dg_k[dg_k["feature"].str.startswith("temp_")]["leak_rank"].eq(1).sum()
                ),
            }
        )

    return {
        "exploratory_status": "exploratory_diagnostics_only_keep_all_K_for_step3",
        "candidate_windows_retained_for_step3": [int(k) for k in sorted(dg["window_k"].unique())],
        "december_holdout_leakage_guard_note": (
            "Cal-Nov calibration is zero-leakage, whereas any post-12/04 comparison uses December outcomes. "
            "Therefore Step 2 does NOT lock K=5 as a pre-registered blind winner; K in {5, 10, 20} are all retained "
            "for Step 3 or independent machine evaluation."
        ),
        "collapse_and_fa_by_k": survival_examples,
    }


def run_step2_evaluation(cfg: Mapping[str, Any], project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Run full Step 2 diagnostic pipeline and persist sanitized CSV/JSON summaries."""
    root = project_root or Path(__file__).resolve().parents[3]
    pq_path = root / str(cfg["inputs"]["parquet_path"])
    sc_path = root / str(cfg["inputs"]["schema_path"])
    exp_dir = root / str(cfg["outputs"]["experiments_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(pq_path)
    schema = json.loads(sc_path.read_text(encoding="utf-8"))

    ts_cfg = cfg["temporal_split"]
    masks = split_temporal_regimes(
        df,
        december_cutoff=str(ts_cfg["december_cutoff"]),
        post_shift_cutoff=str(ts_cfg["post_shift_cutoff"]),
        warmup_min_history=int(ts_cfg["warmup_min_history"]),
        early_run_max_cycles=int(ts_cfg["early_run_max_cycles"]),
    )
    comp_df, window_df = evaluate_causal_vs_absolute(df, schema, masks, cfg)
    breakdown_df, audit_df, audit_meta = audit_normal_outliers(df, schema, masks, cfg)
    p4b_df, pred_df = evaluate_p4b_vacuum_features(df, schema, masks, cfg)
    exp_note = summarize_exploratory_window_tradeoff(comp_df, window_df)

    # Check Cycle 3 & Cycle 1955 explicit survival under strict DUAL_GATE(K=5,10)
    dg_survivors: List[Dict[str, Any]] = []
    for cyc_idx, feat_name in ((3, "temp_P2B_mean_c"), (1955, "temp_P4B_mean_c")):
        sub_c = df[df["meta_cycle_idx"] == cyc_idx]
        if sub_c.empty:
            continue
        r = sub_c.iloc[0]
        for k in (5, 10):
            row_dg = comp_df[(comp_df["feature"] == feat_name) & (comp_df["mode"] == "DUAL_GATE") & (comp_df["window_k"] == k)]
            if row_dg.empty:
                continue
            tau_used = float(row_dg.iloc[0]["tau_delta_used"])
            rz_thresh = float(row_dg.iloc[0]["nov_q99"])
            dl_v = float(r[f"{feat_name}__delta_k{k}"])
            rz_v = float(r[f"{feat_name}__robust_z_k{k}"])
            dg_survivors.append(
                {
                    "meta_cycle_idx": cyc_idx,
                    "feature": feat_name,
                    "window_k": k,
                    "delta": dl_v,
                    "robust_z": rz_v,
                    "tau_delta_used": tau_used,
                    "rz_q99_thresh": rz_thresh,
                    "passes_dual_gate": bool((dl_v > tau_used) and (rz_v > rz_thresh)),
                }
            )

    comp_df.to_csv(exp_dir / "abs_vs_causal_comparison.csv", index=False, encoding="utf-8")
    window_df.to_csv(exp_dir / "window_mode_summary.csv", index=False, encoding="utf-8")
    breakdown_df.to_csv(exp_dir / "false_alarm_phenotype_breakdown.csv", index=False, encoding="utf-8")
    audit_df.to_csv(exp_dir / "top_normal_outliers_audit.csv", index=False, encoding="utf-8")
    p4b_df.to_csv(exp_dir / "p4b_feature_ranking.csv", index=False, encoding="utf-8")
    pred_df.to_csv(exp_dir / "leak_predecessors_p4b.csv", index=False, encoding="utf-8")

    strata_counts = {k: int(v.sum()) for k, v in masks.items()}
    summary: Dict[str, Any] = {
        "step": "step2_false_alarm_and_p4b_analysis",
        "source_parquet": str(cfg["inputs"]["parquet_path"]),
        "strata_counts": strata_counts,
        "exploratory_window_note": exp_note,
        "mad_floor_collapse_survivors": dg_survivors,
        "outlier_audit_meta": audit_meta,
        "window_mode_summary": window_df.to_dict(orient="records"),
        "phenotype_breakdown": breakdown_df.to_dict(orient="records"),
        "p4b_role_counts": p4b_df["role_classification"].value_counts().to_dict(),
        "top_p4b_features": p4b_df.head(12).to_dict(orient="records"),
        "leak_predecessors": pred_df.to_dict(orient="records"),
    }
    (exp_dir / "step2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info("Saved remediated Step 2 artifacts under %s", exp_dir)
    return {
        "summary": summary,
        "df": df,
        "masks": masks,
        "comp_df": comp_df,
        "window_df": window_df,
        "breakdown_df": breakdown_df,
        "audit_df": audit_df,
        "p4b_df": p4b_df,
        "pred_df": pred_df,
    }
