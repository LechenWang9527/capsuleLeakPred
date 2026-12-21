"""P4A 0-20s TP-link weak-leak model, 5-way controls, Z overlays, and counterexample audit (v4).

Implements frozen Group C interfaces from ``transfer_v4.py`` and Section 5 of
the Round-4 reference/weak-leak design plan:
- ``WeakLeakModelV4`` and ``make_weak_leak_model_v4`` (implementing ``WeakLeakProtocolV4``).
- ``evaluate_weak_leak_5way_v4`` covering ``W_ctrl_orig``, ``W_tp_only``,
  ``W_merged_joint``, ``W_branch_off_same_thr``, and ``W_causal_lag_neg_ctrl``
  under fit-only standardization and independent ``cal`` order-stat calibration.
- ``evaluate_weak_leak_z_overlays_v4`` covering ``Z_R1_R2_plus_TP`` and
  ``Z_G3_FPCA_plus_TP`` via strictly causal score-first next-cycle local updaters
  without peeking target history/labels or importing Group B internals.
- ``audit_physical_counterexample_v4`` with physical stop triggers on
  inseparable flat-temperature clusters and explicit missing-evidence inventories.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    OPTIONAL_SCORE_COLUMNS_V3,
    TransferInputV3,
    aggregate_cycle_decisions_v3,
    compute_whole_cycle_max_scores_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    CycleDecisionV4,
    INTERFACE_VERSION_V4,
    PER_TIME_SCORE_COLUMNS_V4,
    PhysicalCounterexampleAuditV4,
    TPLinkBinReferenceV4,
    TPLinkFeatureBundleV4,
    WEAK_LEAK_5WAY_IDS_V4,
    WEAK_LEAK_Z_OVERLAY_IDS_V4,
    WeakLeak5WayResultV4,
    WeakLeakProtocolV4,
    build_not_applicable_score_frame_v4,
    build_v4_score_frame,
    compute_config_hash_v4,
    validate_v4_cycle_decisions,
    validate_v4_score_frame,
)
from capsule_leak_pred.features.joint_inputs import RouteConfigSpec, RouteFitResult
from capsule_leak_pred.features.weak_leak_v4 import (
    PreExhaustProfileV4,
    extract_p4a_tp_link_features_v4,
    extract_pre_exhaust_steady_matrix_v4,
    fit_p4a_tp_bin_reference_v4,
    fit_pre_exhaust_profile_v4,
    match_pre_exhaust_sources_v4,
)
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "weak_leak_v4.yaml"

_DEFAULT_MODEL_CFG: dict[str, Any] = {
    "p4a_max_tau_s": 20,
    "tau_bin_width_s": 1,
    "pressure_drop_bin_width": 0.1,
    "min_ref_cycles_per_bin": 10,
    "min_consecutive_fresh_points": 3,
    "max_fresh_gap_s": 5.0,
    "mad_scale_factor": 1.4826,
    "resolution_min_floor": 0.05,
    "scale_floor": 0.25,
    "require_fresh_temp_and_press": True,
    "enforce_before_unload": True,
    "r1_support_quantile": 0.95,
    "r1_tie_tol": 1.0e-9,
    "r1_iqr_to_sigma_divisor": 1.349,
    "r1_require_both_sources_and_target_setpoint": True,
    "joint_recalibration_alpha": 0.005,
    "min_cal_rank_n": 199,
    "local_fit_complete_days": 3,
    "r2_block1_n": 199,
    "r2_block2_n": 199,
    "r2_allow_short_block_merge": False,
    "flat_temp_delta_c_tol": 0.25,
    "flat_temp_tp_z_tol": 2.0,
    "thermal_lag_gt20_delta_c_tol": 0.50,
    "pressure_outage_min_gap_s": 3,
}


@dataclass(frozen=True)
class WeakLeakZOverlayResultV4:
    """Z-scenario 2-arm TP-link overlay result (`Z_R1_R2_plus_TP`, `Z_G3_FPCA_plus_TP`)."""

    state_key: str
    arms: tuple[str, ...]
    decisions_by_arm: dict[str, CycleDecisionV4]
    scores_by_arm: dict[str, pd.DataFrame]
    timeline_by_arm: dict[str, pd.DataFrame]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def load_weak_leak_v4_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load weak-leak v4 configuration dictionary cleanly with safe defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {"route": "P4A_TP_V4", "model": dict(_DEFAULT_MODEL_CFG), "configs": []}
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    return dict(loaded) if isinstance(loaded, Mapping) else {}


def _resolve_model_cfg(cfg: Mapping[str, Any] | None) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Normalize YAML / nested / flat weak_leak_v4 config dictionaries."""
    base = load_weak_leak_v4_config()
    raw_full = dict(base)
    model_cfg = dict(_DEFAULT_MODEL_CFG)
    if isinstance(base.get("model"), Mapping):
        model_cfg.update(dict(base["model"]))

    if cfg is not None:
        if isinstance(cfg.get("weak_leak_v4"), Mapping):
            sub = dict(cfg["weak_leak_v4"])
            raw_full.update(sub)
            model_cfg.update(sub)
        elif isinstance(cfg.get("model"), Mapping):
            raw_full.update(dict(cfg))
            model_cfg.update(dict(cfg["model"]))
        else:
            raw_full.update(dict(cfg))
            model_cfg.update({k: v for k, v in cfg.items() if not isinstance(v, (list, dict))})

    route = str(raw_full.get("route", "P4A_TP_V4"))
    return route, model_cfg, raw_full


def _fit_robust_center_scale(
    values: np.ndarray,
    *,
    floor: float = 0.25,
    iqr_divisor: float = 1.349,
) -> tuple[float, float]:
    """Estimate robust median center and IQR/MAD scale with strict scale floor."""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(fin))
    iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25)) if fin.size >= 4 else 0.0
    mad = float(np.median(np.abs(fin - med))) * 1.4826
    scale = max(iqr / max(float(iqr_divisor), 1e-6), mad, float(floor))
    return med, scale


def _extract_verified_recipes(inp: TransferInputV3) -> set[str]:
    """Collect verified recipe strings strictly from fit/source metadata."""
    cyc = inp.cycles
    if cyc.empty or "recipe_id" not in cyc.columns:
        return set()
    rec_ids = cyc["recipe_id"].astype(str).to_numpy(dtype=object)
    rec_ver = (
        cyc["recipe_verified"].to_numpy(dtype=bool)
        if "recipe_verified" in cyc.columns
        else np.zeros(len(cyc), dtype=bool)
    )
    return {str(r) for r, v in zip(rec_ids.tolist(), rec_ver.tolist(), strict=True) if bool(v) and str(r).strip()}


def _dominant_cycle_unscorable_reason(
    row_reasons: np.ndarray,
    default_reason: str = "insufficient_tp_evidence",
) -> str:
    """Choose deterministic diagnostic reason string for an unscorable cycle."""
    priority = (
        "invalid_anchor",
        "collection_anomaly_flag",
        "pre_exhaust_unsteady",
        "missing_pre_temp_t0",
        "missing_pre_pressure",
        "missing_tp_reference",
        "tp_reference_not_applicable",
        "sparse_tp_bin_support",
        "after_unload_cutoff",
        "held_or_non_fresh_tp",
        "lt3_fresh_tp_points",
        "stale_out_of_order_sample",
        "missing_or_unarrived_p4a_point",
    )
    vals = {str(x).strip() for x in row_reasons.tolist() if str(x).strip() and str(x).strip() != "ok"}
    for cand in priority:
        if cand in vals:
            return cand
    if vals:
        return sorted(vals)[0]
    return default_reason


def _extract_cycle_arrival_grid(
    inp: TransferInputV3,
    offsets_s: np.ndarray,
) -> np.ndarray:
    """Build `(N, T)` causal arrival timestamp grid matching offsets_s cleanly."""
    n = inp.n_cycles
    t_len = int(offsets_s.size)
    cyc = inp.cycles
    anch_valid = cyc["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = cyc["anchor_sec"].to_numpy(dtype=np.float64)
    starts = cyc["start_sec"].to_numpy(dtype=np.float64)
    fallback_t = np.where(anch_valid & np.isfinite(anch_sec), anch_sec, starts)
    arr_mat = fallback_t[:, None] + offsets_s[None, :].astype(np.float64)

    if n == 0 or t_len == 0 or inp.observations is None or inp.observations.empty:
        return arr_mat

    obs = inp.observations
    rel = obs["rel_t0_s"].to_numpy(dtype=np.float64)
    max_tau = float(offsets_s[-1]) if t_len > 0 else -1.0
    m = np.isfinite(rel) & (rel >= -1e-6) & (rel <= max_tau + 1e-6)
    if not np.any(m):
        return arr_mat

    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    cid_to_row = {int(c): idx for idx, c in enumerate(cids.tolist())}
    tau_to_col = {int(t): col for col, t in enumerate(offsets_s.tolist())}
    sub = obs.loc[m, ["cycle_idx", "rel_t0_s", "arrival_time_s"]]
    for row in sub.itertuples(index=False):
        r_idx = cid_to_row.get(int(row.cycle_idx))
        c_idx = tau_to_col.get(int(round(float(row.rel_t0_s))))
        if r_idx is not None and c_idx is not None and math.isfinite(float(row.arrival_time_s)):
            arr_mat[r_idx, c_idx] = float(row.arrival_time_s)
    return arr_mat


def _build_synthetic_tp_fit_score_result(
    fit_input: TransferInputV3,
    ref_table: TPLinkBinReferenceV4,
    *,
    max_tau_s: int,
    press_bin_width: float,
    min_bin_cycles: int,
    min_consecutive_fresh: int,
    max_fresh_gap_s: float,
    mad_scale_factor: float,
    scale_floor: float,
    require_fresh_temp_and_press: bool,
    enforce_before_unload: bool,
    lag_neg_control: bool,
) -> tuple[TPLinkFeatureBundleV4, float, float]:
    """Evaluate causal TP-link features on fit_input to determine fit center & scale."""
    bundle = extract_p4a_tp_link_features_v4(
        fit_input,
        ref_table,
        max_tau_s=max_tau_s,
        press_bin_width=press_bin_width,
        min_bin_cycles=min_bin_cycles,
        min_consecutive_fresh=min_consecutive_fresh,
        lag_neg_control=lag_neg_control,
        max_fresh_gap_s=max_fresh_gap_s,
        mad_scale_factor=mad_scale_factor,
        require_fresh_temp_and_press=require_fresh_temp_and_press,
        enforce_before_unload=enforce_before_unload,
    )
    cyc_sc = np.any(bundle.scorable_mask & np.isfinite(bundle.running_max_matrix), axis=1)
    cyc_max = np.full(fit_input.n_cycles, np.nan, dtype=np.float64)
    if np.any(cyc_sc):
        masked = np.where(bundle.scorable_mask, bundle.running_max_matrix, -np.inf)
        cyc_max[cyc_sc] = np.max(masked[cyc_sc], axis=1)
    center, scale = _fit_robust_center_scale(cyc_max[cyc_sc], floor=scale_floor)
    return bundle, center, scale


def _normalize_per_time_df(
    df: pd.DataFrame,
    eval_input: TransferInputV3,
    *,
    center: float | np.ndarray,
    scale: float | np.ndarray,
    default_branch: str,
) -> pd.DataFrame:
    """Attach standardized scores aligned by cycle row index without mutating source df."""
    out = df.copy()
    raw = out["raw_score"].to_numpy(dtype=np.float64)
    sc = out["scorable"].to_numpy(dtype=bool)
    cids_eval = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    cid_to_idx = {int(c): idx for idx, c in enumerate(cids_eval.tolist())}
    row_cids = out["cycle_idx"].to_numpy(dtype=np.int64)

    if np.ndim(center) == 0:
        c_arr = np.full(len(out), float(center), dtype=np.float64)
        s_arr = np.full(len(out), float(scale), dtype=np.float64)
    else:
        c_vec = np.asarray(center, dtype=np.float64)
        s_vec = np.asarray(scale, dtype=np.float64)
        r_idx = np.array([cid_to_idx[int(c)] for c in row_cids.tolist()], dtype=np.int64)
        c_arr = c_vec[r_idx]
        s_arr = s_vec[r_idx]

    valid = sc & np.isfinite(raw) & np.isfinite(c_arr) & np.isfinite(s_arr) & (s_arr > 0.0)
    z_arr = np.full(len(out), np.nan, dtype=np.float64)
    z_arr[valid] = (raw[valid] - c_arr[valid]) / s_arr[valid]
    out["norm_score"] = z_arr
    if "evidence_time" in out.columns and "evidence_time_s" in out.columns:
        ev_v4 = out["evidence_time"].to_numpy(dtype=np.float64)
        ev_v3 = out["evidence_time_s"].to_numpy(dtype=np.float64)
        ev_clean = np.where(np.isfinite(ev_v4), ev_v4, ev_v3)
        out["evidence_time"] = ev_clean
        out["evidence_time_s"] = ev_clean
    elif "evidence_time_s" in out.columns:
        out["evidence_time"] = out["evidence_time_s"].to_numpy(dtype=np.float64)
    elif "evidence_time" in out.columns:
        out["evidence_time_s"] = out["evidence_time"].to_numpy(dtype=np.float64)

    if "branch_id" not in out.columns:
        out["branch_id"] = (
            out["branch"].astype(str)
            if "branch" in out.columns
            else np.full(len(out), default_branch, dtype=object)
        )
    return out


def _empty_v4_score_frame(eval_input: TransferInputV3, config: RouteConfigSpec) -> pd.DataFrame:
    """Return correctly columned empty v4 score frame for empty inputs."""
    cols = list(PER_TIME_SCORE_COLUMNS_V4) + [
        c for c in OPTIONAL_SCORE_COLUMNS_V3 if c not in PER_TIME_SCORE_COLUMNS_V4
    ]
    return pd.DataFrame(columns=cols)


def _assemble_arm_score_frame(
    eval_input: TransferInputV3,
    arm_cfg: RouteConfigSpec,
    primary_norm_df: pd.DataFrame,
    tp_norm_df: pd.DataFrame | None,
    *,
    arm_id: str,
    use_primary: bool,
    use_tp: bool,
    thresholds_by_cycle: np.ndarray,
    ready_by_cycle: np.ndarray,
    ref_versions_by_cycle: Sequence[str],
    ref_accept_by_cycle: np.ndarray,
    segment_tags_by_cycle: Sequence[str],
    regime_prompts_by_cycle: Sequence[str],
    not_ready_reasons_by_cycle: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build strictly v4-valid canonical per-time score frame for any 5-way / Z arm."""
    if eval_input.n_cycles == 0:
        return _empty_v4_score_frame(eval_input, arm_cfg)

    cfg_hash = compute_config_hash_v4(arm_cfg)
    cyc = eval_input.cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cyc["start_sec"].to_numpy(dtype=np.int64)
    n = eval_input.n_cycles

    # Group normalized scorable rows and fallback unscorable reasons by cycle_idx.
    p_groups: dict[int, pd.DataFrame] = {}
    p_unsc_reason: dict[int, str] = {}
    if use_primary and not primary_norm_df.empty:
        for cid_v, grp in primary_norm_df.groupby("cycle_idx", sort=False):
            c_i = int(cid_v)
            sc_m = grp["scorable"].to_numpy(dtype=bool) & np.isfinite(grp["norm_score"].to_numpy(dtype=np.float64))
            if np.any(sc_m):
                p_groups[c_i] = grp.loc[sc_m]
            else:
                rr_col = "reject_or_fallback_reason" if "reject_or_fallback_reason" in grp.columns else "reason"
                rs = [str(x).strip() for x in grp[rr_col].tolist() if str(x).strip()]
                p_unsc_reason[c_i] = rs[0] if rs else "primary_unscorable"

    t_groups: dict[int, pd.DataFrame] = {}
    t_unsc_reason: dict[int, str] = {}
    if use_tp and tp_norm_df is not None and not tp_norm_df.empty:
        for cid_v, grp in tp_norm_df.groupby("cycle_idx", sort=False):
            c_i = int(cid_v)
            sc_m = grp["scorable"].to_numpy(dtype=bool) & np.isfinite(grp["norm_score"].to_numpy(dtype=np.float64))
            if np.any(sc_m):
                t_groups[c_i] = grp.loc[sc_m]
            else:
                rr_col = "reject_or_fallback_reason" if "reject_or_fallback_reason" in grp.columns else "reason"
                rs = [str(x).strip() for x in grp[rr_col].tolist() if str(x).strip()]
                t_unsc_reason[c_i] = rs[0] if rs else "tp_unscorable"

    rows_chunks: list[dict[str, Any]] = []
    for i in range(n):
        cid_i = int(cids[i])
        st_sec_i = int(starts[i])
        thr_i = float(thresholds_by_cycle[i])
        rdy_i = bool(ready_by_cycle[i])
        rv_i = str(ref_versions_by_cycle[i]).strip() or INTERFACE_VERSION_V4
        acc_raw = float(ref_accept_by_cycle[i])
        acc_i = acc_raw if (math.isfinite(acc_raw) and acc_raw <= float(st_sec_i) + 1e-9) else float("nan")
        seg_i = str(segment_tags_by_cycle[i])
        reg_i = str(regime_prompts_by_cycle[i])
        nr_i = (
            str(not_ready_reasons_by_cycle[i]).strip()
            if not_ready_reasons_by_cycle is not None
            else ""
        )

        pg = p_groups.get(cid_i)
        tg = t_groups.get(cid_i)
        selected_frames: list[pd.DataFrame] = []
        fb_flag = False
        cycle_reason = ""
        cycle_status = "scorable"

        if use_primary and use_tp:
            if pg is not None and tg is not None:
                selected_frames = [pg, tg]
            elif pg is not None and tg is None:
                selected_frames = [pg]
                fb_flag = True
                cycle_status = "fallback_scorable"
                cycle_reason = f"fallback_to_primary:{t_unsc_reason.get(cid_i, 'tp_unscorable')}"
            elif pg is None and tg is not None:
                selected_frames = [tg]
                fb_flag = True
                cycle_status = "fallback_scorable"
                cycle_reason = f"fallback_to_tp:{p_unsc_reason.get(cid_i, 'primary_unscorable')}"
            else:
                cycle_status = "waiting" if not rdy_i else "insufficient_info"
                cycle_reason = nr_i or f"{p_unsc_reason.get(cid_i, 'p_unsc')};{t_unsc_reason.get(cid_i, 'tp_unsc')}"
        elif use_primary:
            if pg is not None:
                selected_frames = [pg]
            else:
                cycle_status = "waiting" if not rdy_i else "insufficient_info"
                cycle_reason = nr_i or p_unsc_reason.get(cid_i, "primary_unscorable")
        elif use_tp:
            if tg is not None:
                selected_frames = [tg]
            else:
                cycle_status = "waiting" if not rdy_i else "insufficient_info"
                cycle_reason = nr_i or t_unsc_reason.get(cid_i, "tp_unscorable")

        if selected_frames and rdy_i:
            comb = pd.concat(selected_frames, ignore_index=True)
            ev_s = comb["evidence_time_s"].to_numpy(dtype=np.float64) if "evidence_time_s" in comb.columns else np.full(len(comb), np.nan)
            ev_4 = comb["evidence_time"].to_numpy(dtype=np.float64) if "evidence_time" in comb.columns else np.full(len(comb), np.nan)
            ev_vals = np.where(np.isfinite(ev_4), ev_4, ev_s)
            arr_vals = comb["arrival_time_s"].to_numpy(dtype=np.float64)
            obs_vals = comb["obs_time_s"].to_numpy(dtype=np.float64)
            order = np.lexsort((obs_vals, arr_vals, ev_vals))
            comb = comb.iloc[order].reset_index(drop=True)
            ev_sorted = ev_vals[order]
            arr_sorted = arr_vals[order]
            obs_sorted = obs_vals[order]
            k_len = len(comb)
            z_vals = comb["norm_score"].to_numpy(dtype=np.float64)
            thr_col = np.full(k_len, thr_i, dtype=np.float64)
            margin_col = np.where(np.isfinite(thr_i) & np.isfinite(z_vals), z_vals - thr_i, np.nan)
            branch_vals = comb["branch_id"].astype(str).to_numpy(dtype=object) if "branch_id" in comb.columns else comb["branch"].astype(str).to_numpy(dtype=object)
            st_col = np.full(k_len, cycle_status, dtype=object)
            rs_col = np.full(k_len, cycle_reason if fb_flag else "ok", dtype=object)
            sup_col = comb["support_n"].to_numpy(dtype=np.float64) if "support_n" in comb.columns else np.full(k_len, np.nan, dtype=np.float64)
            rel_col = comb["rel_t0_s"].to_numpy(dtype=np.float64) if "rel_t0_s" in comb.columns else np.full(k_len, np.nan, dtype=np.float64)
            stg_col = comb["stage"].astype(str).to_numpy(dtype=object)

            for r_k in range(k_len):
                ev_r = float(ev_sorted[r_k])
                arr_r = float(arr_sorted[r_k])
                obs_r = float(obs_sorted[r_k])
                rows_chunks.append(
                    {
                        "state_key": eval_input.state_key,
                        "anon_machine_key": eval_input.state_key,
                        "cycle_idx": cid_i,
                        "start_sec": st_sec_i,
                        "config_id": arm_cfg.config_id,
                        "config_hash": cfg_hash,
                        "branch": str(branch_vals[r_k]),
                        "branch_id": str(branch_vals[r_k]),
                        "obs_time_s": obs_r,
                        "arrival_time_s": arr_r,
                        "evidence_time_s": ev_r,
                        "evidence_time": ev_r,
                        "rel_t0_s": float(rel_col[r_k]),
                        "stage": str(stg_col[r_k]),
                        "raw_score": float(z_vals[r_k]),
                        "norm_score": float(z_vals[r_k]),
                        "threshold": float(thr_col[r_k]),
                        "margin": float(margin_col[r_k]),
                        "scorable": True,
                        "scorable_status": str(st_col[r_k]),
                        "reason": str(rs_col[r_k]),
                        "reject_or_fallback_reason": str(rs_col[r_k]),
                        "ref_version": rv_i,
                        "ref_accept_time": acc_i,
                        "segment_tag": seg_i,
                        "regime_prompt": reg_i,
                        "machine": eval_input.state_key,
                        "abs_time_s": ev_r,
                        "timing_label": "causal_online_p4a",
                        "fallback_used": fb_flag,
                        "is_applicable": True,
                        "ref_mode": arm_id,
                        "support_n": float(sup_col[r_k]),
                        "action_id": -1,
                        "action_time_s": float("nan"),
                        "quarantine_recommended": False,
                    }
                )
        else:
            unsc_st = "waiting" if not rdy_i else "insufficient_info"
            unsc_rs = (nr_i or cycle_reason or ("not_ready" if not rdy_i else "insufficient_info")).strip()
            t_stub = float(st_sec_i)
            rows_chunks.append(
                {
                    "state_key": eval_input.state_key,
                    "anon_machine_key": eval_input.state_key,
                    "cycle_idx": cid_i,
                    "start_sec": st_sec_i,
                    "config_id": arm_cfg.config_id,
                    "config_hash": cfg_hash,
                    "branch": arm_id,
                    "branch_id": arm_id,
                    "obs_time_s": t_stub,
                    "arrival_time_s": t_stub,
                    "evidence_time_s": t_stub,
                    "evidence_time": t_stub,
                    "rel_t0_s": float("nan"),
                    "stage": "P4A",
                    "raw_score": float("nan"),
                    "norm_score": float("nan"),
                    "threshold": float(thr_i),
                    "margin": float("nan"),
                    "scorable": False,
                    "scorable_status": unsc_st,
                    "reason": unsc_rs,
                    "reject_or_fallback_reason": unsc_rs,
                    "ref_version": rv_i,
                    "ref_accept_time": acc_i,
                    "segment_tag": seg_i,
                    "regime_prompt": reg_i,
                    "machine": eval_input.state_key,
                    "abs_time_s": t_stub,
                    "timing_label": "causal_online_p4a",
                    "fallback_used": False,
                    "is_applicable": True,
                    "ref_mode": arm_id,
                    "support_n": float("nan"),
                    "action_id": -1,
                    "action_time_s": float("nan"),
                    "quarantine_recommended": False,
                }
            )

    cols = list(PER_TIME_SCORE_COLUMNS_V4) + [
        c for c in OPTIONAL_SCORE_COLUMNS_V3 if c not in PER_TIME_SCORE_COLUMNS_V4
    ]
    out_df = pd.DataFrame(rows_chunks, columns=cols)
    validate_v4_score_frame(out_df, eval_input, arm_cfg, require_all_cycles=True)
    return out_df


def _build_cycle_decision_v4(
    scores_df: pd.DataFrame,
    eval_input: TransferInputV3,
    arm_cfg: RouteConfigSpec,
    *,
    policy_id: str,
    scenario: str,
    thresholds_by_cycle: np.ndarray,
    ready_by_cycle: np.ndarray,
    ref_modes_by_cycle: Sequence[str],
    ref_versions_by_cycle: Sequence[str],
    ref_accept_by_cycle: np.ndarray,
    segment_tags_by_cycle: Sequence[str],
    regime_prompts_by_cycle: Sequence[str],
    not_ready_reasons_by_cycle: Sequence[str],
) -> CycleDecisionV4:
    """Aggregate v4 per-time scores strictly into CycleDecisionV4 and validate."""
    v3_dec = aggregate_cycle_decisions_v3(
        scores_df,
        eval_input,
        route=arm_cfg.route,
        config_id=arm_cfg.config_id,
        policy_id=policy_id,
        scenario=scenario,
        thresholds_by_cycle=np.asarray(thresholds_by_cycle, dtype=np.float64),
        ready_by_cycle=np.asarray(ready_by_cycle, dtype=bool),
        ref_modes_by_cycle=list(ref_modes_by_cycle),
        ref_versions_by_cycle=list(ref_versions_by_cycle),
        not_ready_reasons_by_cycle=list(not_ready_reasons_by_cycle),
    )
    n = eval_input.n_cycles
    cfg_hash = compute_config_hash_v4(arm_cfg)
    starts = eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)
    thr_arr = np.asarray(thresholds_by_cycle, dtype=np.float64)
    rdy_arr = np.asarray(ready_by_cycle, dtype=bool)
    acc_in = np.asarray(ref_accept_by_cycle, dtype=np.float64)
    acc_out = np.where(np.isfinite(acc_in) & (acc_in <= starts.astype(np.float64) + 1e-9), acc_in, np.nan)
    margin = np.where(
        v3_dec.scorable & np.isfinite(v3_dec.max_score) & np.isfinite(thr_arr),
        v3_dec.max_score - thr_arr,
        np.nan,
    ).astype(np.float64)
    fb_cyc = v3_dec.fallback_used.copy()
    unsc_cyc = v3_dec.unscorable_reason.copy()
    if n > 0 and not scores_df.empty and "fallback_used" in scores_df.columns:
        cid_to_pos = {int(c): idx for idx, c in enumerate(v3_dec.cycle_idx.tolist())}
        fb_rows = scores_df["fallback_used"].to_numpy(dtype=bool)
        if "scorable_status" in scores_df.columns:
            fb_rows = fb_rows | (scores_df["scorable_status"].astype(str).to_numpy(dtype=object) == "fallback_scorable")
        sc_rows = scores_df["scorable"].to_numpy(dtype=bool)
        hit_fb = np.flatnonzero(fb_rows & sc_rows)
        if hit_fb.size > 0:
            rr_col = "reject_or_fallback_reason" if "reject_or_fallback_reason" in scores_df.columns else "reason"
            rr_vals = scores_df[rr_col].astype(str).to_numpy(dtype=object)
            row_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
            for idx_r in hit_fb.tolist():
                pos_c = cid_to_pos.get(int(row_cids[idx_r]))
                if pos_c is not None:
                    fb_cyc[pos_c] = True
                    if not str(unsc_cyc[pos_c]).strip() and str(rr_vals[idx_r]).strip():
                        unsc_cyc[pos_c] = str(rr_vals[idx_r])

    sc_st = np.where(
        v3_dec.scorable,
        np.where(fb_cyc, "fallback_scorable", "scorable"),
        np.where(~rdy_arr, "waiting", "insufficient_info"),
    ).astype(object)
    dec = CycleDecisionV4(
        state_key=eval_input.state_key,
        route=arm_cfg.route,
        config_id=arm_cfg.config_id,
        config_hash=cfg_hash,
        policy_id=policy_id,
        scenario=scenario,
        cycle_idx=v3_dec.cycle_idx,
        start_sec=starts,
        day=v3_dec.day,
        scorable=v3_dec.scorable,
        scorable_status=sc_st,
        ready=v3_dec.ready,
        alarm=v3_dec.alarm,
        decision_status=v3_dec.decision_status,
        max_score=v3_dec.max_score,
        norm_score=v3_dec.max_score.copy(),
        thresholds=thr_arr,
        margin=margin,
        first_alarm_rel_t0_s=v3_dec.first_alarm_rel_t0_s,
        first_alarm_obs_time_s=v3_dec.first_alarm_obs_time_s,
        first_alarm_arrival_time_s=v3_dec.first_alarm_arrival_time_s,
        first_alarm_evidence_time_s=v3_dec.first_alarm_evidence_time_s,
        first_alarm_stage=v3_dec.first_alarm_stage,
        first_alarm_branch=v3_dec.first_alarm_branch,
        trigger_source=v3_dec.trigger_source,
        fallback_used=fb_cyc,
        unscorable_reason=unsc_cyc,
        ref_modes=v3_dec.ref_modes,
        ref_versions=v3_dec.ref_versions,
        ref_accept_times=acc_out,
        segment_tags=np.asarray(list(segment_tags_by_cycle), dtype=object),
        regime_prompts=np.asarray(list(regime_prompts_by_cycle), dtype=object),
    )
    validate_v4_cycle_decisions(dec, eval_input)
    return dec


class WeakLeakModelV4:
    """P4A 0-20s TP-link weak-leak scorer and evaluation protocol implementation."""

    def __init__(self, cfg: Mapping[str, Any] | None = None) -> None:
        route, model_cfg, raw_full = _resolve_model_cfg(cfg)
        self.route: str = route
        self._model_cfg: dict[str, Any] = model_cfg
        self._raw_cfg: dict[str, Any] = raw_full

    def list_configs(self) -> list[RouteConfigSpec]:
        """Declare primary TP-link config and causal lagged negative-control variant."""
        base_params = {
            "max_tau_s": int(self._model_cfg["p4a_max_tau_s"]),
            "press_bin_width": float(self._model_cfg["pressure_drop_bin_width"]),
            "min_bin_cycles": int(self._model_cfg["min_ref_cycles_per_bin"]),
            "min_consecutive_fresh": int(self._model_cfg["min_consecutive_fresh_points"]),
            "max_fresh_gap_s": float(self._model_cfg["max_fresh_gap_s"]),
            "mad_scale_factor": float(self._model_cfg["mad_scale_factor"]),
            "resolution_min_floor": float(self._model_cfg["resolution_min_floor"]),
            "scale_floor": float(self._model_cfg["scale_floor"]),
            "require_fresh_temp_and_press": bool(self._model_cfg["require_fresh_temp_and_press"]),
            "enforce_before_unload": bool(self._model_cfg["enforce_before_unload"]),
        }
        return [
            RouteConfigSpec(
                route=self.route,
                config_id="P4A_TP_link_3pt",
                input_group="P4A_TP_bin_3pt",
                is_default_start=True,
                complexity_dim=3,
                params={**base_params, "lag_neg_control": False},
                description="P4A 0-20s TP-link residual with 3-pt persistent min & running max.",
            ),
            RouteConfigSpec(
                route=self.route,
                config_id="P4A_TP_link_lag_neg_ctrl",
                input_group="P4A_TP_bin_lag_neg_ctrl",
                is_default_start=False,
                complexity_dim=3,
                params={**base_params, "lag_neg_control": True},
                description="Causal lagged previous pressure-bin negative control for P4A TP-link.",
            ),
        ]

    def _params_from_config(self, config: RouteConfigSpec) -> dict[str, Any]:
        params = dict(self._model_cfg)
        if config.params:
            params.update(dict(config.params))
        return {
            "max_tau_s": int(params.get("max_tau_s", params.get("p4a_max_tau_s", 20))),
            "press_bin_width": float(params.get("press_bin_width", params.get("pressure_drop_bin_width", 0.1))),
            "min_bin_cycles": int(params.get("min_bin_cycles", params.get("min_ref_cycles_per_bin", 10))),
            "min_consecutive_fresh": int(params.get("min_consecutive_fresh", params.get("min_consecutive_fresh_points", 3))),
            "max_fresh_gap_s": float(params.get("max_fresh_gap_s", 5.0)),
            "mad_scale_factor": float(params.get("mad_scale_factor", 1.4826)),
            "resolution_min_floor": float(params.get("resolution_min_floor", 0.05)),
            "scale_floor": float(params.get("scale_floor", 0.25)),
            "require_fresh_temp_and_press": bool(params.get("require_fresh_temp_and_press", True)),
            "enforce_before_unload": bool(params.get("enforce_before_unload", True)),
            "lag_neg_control": bool(params.get("lag_neg_control", config.config_id == "P4A_TP_link_lag_neg_ctrl")),
        }

    def fit(
        self,
        train_input: TransferInputV3,
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit single-machine P4A TP-link reference strictly on fit cycles."""
        if config.route != self.route:
            raise ValueError(f"Route mismatch: expected {self.route!r}, got {config.route!r}")
        p = self._params_from_config(config)
        ref_table = fit_p4a_tp_bin_reference_v4(
            train_input,
            max_tau_s=p["max_tau_s"],
            press_bin_width=p["press_bin_width"],
            min_bin_cycles=p["min_bin_cycles"],
            resolution_min_floor=p["resolution_min_floor"],
            require_fresh_temp_and_press=p["require_fresh_temp_and_press"],
            enforce_before_unload=p["enforce_before_unload"],
        )
        pre_prof = fit_pre_exhaust_profile_v4(
            train_input,
            iqr_divisor=float(self._model_cfg["r1_iqr_to_sigma_divisor"]),
            support_quantile=float(self._model_cfg["r1_support_quantile"]),
            require_both_sources_and_target_setpoint=bool(
                self._model_cfg["r1_require_both_sources_and_target_setpoint"]
            ),
        )
        fit_bundle, fit_center, fit_scale = _build_synthetic_tp_fit_score_result(
            train_input,
            ref_table,
            max_tau_s=p["max_tau_s"],
            press_bin_width=p["press_bin_width"],
            min_bin_cycles=p["min_bin_cycles"],
            min_consecutive_fresh=p["min_consecutive_fresh"],
            max_fresh_gap_s=p["max_fresh_gap_s"],
            mad_scale_factor=p["mad_scale_factor"],
            scale_floor=p["scale_floor"],
            require_fresh_temp_and_press=p["require_fresh_temp_and_press"],
            enforce_before_unload=p["enforce_before_unload"],
            lag_neg_control=p["lag_neg_control"],
        )
        bu_mask = np.asarray(
            train_input.curves.before_unload_mask[:, : min(p["max_tau_s"] + 1, train_input.curves.before_unload_mask.shape[1])],
            dtype=bool,
        )
        norm_bu_count = (
            float(np.median(np.sum(bu_mask, axis=1)))
            if bu_mask.shape[0] > 0 and bu_mask.shape[1] > 0
            else float(p["max_tau_s"] + 1)
        )
        recipes = _extract_verified_recipes(train_input)
        applicable = bool(ref_table.applicable and np.any(fit_bundle.scorable_mask))
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=applicable,
            status="ok" if applicable else "not_applicable",
            reason="ok" if applicable else ref_table.reason,
            state={
                "mode": "single_fit",
                "params": p,
                "ref_table": ref_table,
                "pre_profile": pre_prof,
                "fit_center": float(fit_center),
                "fit_scale": float(fit_scale),
                "fit_bundle_applicable": applicable,
                "normal_before_unload_count": norm_bu_count,
                "source_refs": [ref_table],
                "source_profiles": [pre_prof],
                "source_recipes": [recipes],
                "source_centers": [float(fit_center)],
                "source_scales": [float(fit_scale)],
                "source_bu_counts": [norm_bu_count],
                "ref_accept_time": float(ref_table.ref_accept_time),
            },
            diagnostics={
                "machine": train_input.state_key,
                "fit_n": int(train_input.n_cycles),
                "seed": int(seed),
            },
        )

    def fit_from_sources(
        self,
        source_inputs: Sequence[TransferInputV3],
        config: RouteConfigSpec,
        *,
        seed: int = 42,
    ) -> RouteFitResult:
        """Fit isolated per-source TP-link reference tables for zero-history Z scoring."""
        if not source_inputs:
            raise ValueError("source_inputs must be non-empty for fit_from_sources")
        if config.route != self.route:
            raise ValueError(f"Route mismatch: expected {self.route!r}, got {config.route!r}")
        p = self._params_from_config(config)

        src_refs: list[TPLinkBinReferenceV4] = []
        src_profs: list[PreExhaustProfileV4] = []
        src_recipes: list[set[str]] = []
        src_centers: list[float] = []
        src_scales: list[float] = []
        src_bu_counts: list[float] = []
        accept_times: list[float] = []
        total_n = 0

        for src_in in source_inputs:
            single = self.fit(src_in, config, seed=seed)
            st = single.state
            ref_t: TPLinkBinReferenceV4 = st["ref_table"]
            src_refs.append(ref_t)
            src_profs.append(st["pre_profile"])
            src_recipes.extend(st["source_recipes"])
            src_centers.append(float(st["fit_center"]))
            src_scales.append(float(st["fit_scale"]))
            src_bu_counts.append(float(st["normal_before_unload_count"]))
            if math.isfinite(float(ref_t.ref_accept_time)):
                accept_times.append(float(ref_t.ref_accept_time))
            total_n += int(src_in.n_cycles)

        global_accept = max(accept_times) if accept_times else float("nan")
        any_app = any(r.applicable for r in src_refs)
        return RouteFitResult(
            route=self.route,
            config=config,
            applicable=any_app,
            status="ok" if any_app else "not_applicable",
            reason="ok" if any_app else "no_applicable_source_reference",
            state={
                "mode": "multi_source",
                "params": p,
                "source_refs": src_refs,
                "source_profiles": src_profs,
                "source_recipes": src_recipes,
                "source_centers": src_centers,
                "source_scales": src_scales,
                "source_bu_counts": src_bu_counts,
                "normal_before_unload_count": float(np.median(src_bu_counts)) if src_bu_counts else 21.0,
                "ref_accept_time": global_accept,
            },
            diagnostics={
                "source_count": len(source_inputs),
                "fit_n": total_n,
                "seed": int(seed),
            },
        )

    def _extract_matched_bundle_and_scales(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> tuple[TPLinkFeatureBundleV4, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract features per cycle against fitted or pre-exhaust-matched source TP tables."""
        st = fit_result.state
        p = dict(st["params"])
        src_refs: list[TPLinkBinReferenceV4] = list(st["source_refs"])
        src_profs: list[PreExhaustProfileV4] = list(st["source_profiles"])
        src_recipes: list[set[str]] = list(st["source_recipes"])
        src_centers = np.asarray(st["source_centers"], dtype=np.float64)
        src_scales = np.asarray(st["source_scales"], dtype=np.float64)

        n = eval_input.n_cycles
        if st["mode"] == "single_fit" or len(src_refs) == 1:
            matched_idx = np.zeros(n, dtype=np.int64)
        else:
            matched_idx, _, _, _ = match_pre_exhaust_sources_v4(
                eval_input,
                src_profs,
                source_recipes=src_recipes,
                require_both_sources_and_target_setpoint=bool(
                    self._model_cfg["r1_require_both_sources_and_target_setpoint"]
                ),
                tie_tol=float(self._model_cfg["r1_tie_tol"]),
            )

        cids = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64).copy()
        all_offsets = eval_input.curves.p4a_offsets_s.astype(np.int64)
        sel_cols = np.flatnonzero((all_offsets >= 0) & (all_offsets <= p["max_tau_s"]))
        offsets_s = all_offsets[sel_cols].copy()
        t_len = int(offsets_s.size)

        dt_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        r_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        z_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        p3_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        rmax_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        v_mask = np.zeros((n, t_len), dtype=bool)
        sup_mat = np.zeros((n, t_len), dtype=np.int64)
        ev_mat = np.full((n, t_len), np.nan, dtype=np.float64)
        sc_mask = np.zeros((n, t_len), dtype=bool)
        reasons = np.full((n, t_len), "unmatched_source_reference", dtype=object)

        centers_row = np.full(n, np.nan, dtype=np.float64)
        scales_row = np.full(n, np.nan, dtype=np.float64)
        acc_row = np.full(n, np.nan, dtype=np.float64)

        for s_idx in np.unique(matched_idx).tolist():
            rows = np.flatnonzero(matched_idx == s_idx)
            if rows.size == 0 or s_idx < 0:
                continue
            ref_t = src_refs[int(s_idx)]
            sub_in = eval_input.subset(rows) if rows.size < n else eval_input
            sub_b = extract_p4a_tp_link_features_v4(
                sub_in,
                ref_t,
                max_tau_s=p["max_tau_s"],
                press_bin_width=p["press_bin_width"],
                min_bin_cycles=p["min_bin_cycles"],
                min_consecutive_fresh=p["min_consecutive_fresh"],
                lag_neg_control=p["lag_neg_control"],
                max_fresh_gap_s=p["max_fresh_gap_s"],
                scale_floor=p["scale_floor"],
                mad_scale_factor=p["mad_scale_factor"],
                require_fresh_temp_and_press=p["require_fresh_temp_and_press"],
                enforce_before_unload=p["enforce_before_unload"],
            )
            dt_mat[rows] = sub_b.delta_t_matrix
            r_mat[rows] = sub_b.press_drop_ratio_matrix
            z_mat[rows] = sub_b.z_point_matrix
            p3_mat[rows] = sub_b.persistent_3pt_matrix
            rmax_mat[rows] = sub_b.running_max_matrix
            v_mask[rows] = sub_b.valid_fresh_tp_mask
            sup_mat[rows] = sub_b.bin_support_n_matrix
            ev_mat[rows] = sub_b.evidence_time_matrix
            sc_mask[rows] = sub_b.scorable_mask
            reasons[rows] = sub_b.reasons

            centers_row[rows] = float(src_centers[int(s_idx)])
            scales_row[rows] = float(src_scales[int(s_idx)])
            acc_row[rows] = float(ref_t.ref_accept_time)

        bundle = TPLinkFeatureBundleV4(
            state_key=eval_input.state_key,
            cycle_idx=cids,
            offsets_s=offsets_s,
            delta_t_matrix=dt_mat,
            press_drop_ratio_matrix=r_mat,
            z_point_matrix=z_mat,
            persistent_3pt_matrix=p3_mat,
            running_max_matrix=rmax_mat,
            valid_fresh_tp_mask=v_mask,
            bin_support_n_matrix=sup_mat,
            evidence_time_matrix=ev_mat,
            scorable_mask=sc_mask,
            reasons=reasons,
        )
        return bundle, matched_idx, centers_row, scales_row, acc_row, np.asarray(
            [bool(src_refs[int(s)].applicable) if s >= 0 else False for s in matched_idx.tolist()],
            dtype=bool,
        )

    def score(
        self,
        eval_input: TransferInputV3,
        fit_result: RouteFitResult,
    ) -> pd.DataFrame:
        """Emit strictly causal v4 P4A 0-20s TP-link per-time score DataFrame."""
        if fit_result.config.route != self.route:
            raise ValueError(f"Route mismatch: expected {self.route!r}, got {fit_result.config.route!r}")
        p = self._params_from_config(fit_result.config)
        branch_id = "p4a_tp_link_lag_neg_ctrl" if p["lag_neg_control"] else "p4a_tp_link_3pt"

        if eval_input.n_cycles == 0:
            return build_not_applicable_score_frame_v4(
                eval_input,
                fit_result.config,
                "empty_eval_input",
                branch_id=branch_id,
                scorable_status="not_applicable",
            )

        bundle, _, centers_row, scales_row, acc_row, ref_app = self._extract_matched_bundle_and_scales(
            eval_input,
            fit_result,
        )
        n = eval_input.n_cycles
        arr_mat = _extract_cycle_arrival_grid(eval_input, bundle.offsets_s)

        norm_mat = np.full_like(bundle.running_max_matrix, np.nan, dtype=np.float64)
        valid_n = (
            bundle.scorable_mask
            & np.isfinite(bundle.running_max_matrix)
            & np.isfinite(centers_row)[:, None]
            & np.isfinite(scales_row)[:, None]
            & (scales_row > 0.0)[:, None]
        )
        norm_mat[valid_n] = (bundle.running_max_matrix[valid_n] - centers_row[:, None].repeat(norm_mat.shape[1], axis=1)[valid_n]) / scales_row[:, None].repeat(norm_mat.shape[1], axis=1)[valid_n]

        unsc_reasons = [_dominant_cycle_unscorable_reason(bundle.reasons[i]) for i in range(n)]
        sup_cycle = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            sc_i = bundle.scorable_mask[i]
            if np.any(sc_i):
                sup_cycle[i] = float(np.median(bundle.bin_support_n_matrix[i, sc_i]))

        scores_df = build_v4_score_frame(
            eval_input,
            fit_result.config,
            branch_id,
            bundle.running_max_matrix,
            bundle.scorable_mask,
            offsets_s=bundle.offsets_s,
            stage="P4A",
            ref_version=f"{INTERFACE_VERSION_V4}|{fit_result.config.config_id}",
            ref_accept_time=float("nan"),
            segment_tag="shared" if fit_result.state.get("mode") == "multi_source" else "stable",
            regime_prompt="normal",
            unscorable_reasons=unsc_reasons,
            timing_label="causal_online_p4a",
            fallback_used=False,
            support_n=sup_cycle,
            is_applicable=bool(np.any(ref_app)),
            ref_mode="raw_uncalibrated",
            threshold=float("nan"),
            norm_matrix=norm_mat,
            arrival_times_matrix=arr_mat,
            evidence_times_matrix=bundle.evidence_time_matrix,
        )

        if not scores_df.empty:
            cids_eval = eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
            starts_eval = eval_input.cycles["start_sec"].to_numpy(dtype=np.int64)
            cid_to_idx = {int(c): idx for idx, c in enumerate(cids_eval.tolist())}
            anom = (
                eval_input.cycles["collection_anomaly_flag"].to_numpy(dtype=bool)
                if "collection_anomaly_flag" in eval_input.cycles.columns
                else np.zeros(n, dtype=bool)
            )
            steady_ok = (
                eval_input.cycles["pre_exhaust_steady_ok"].to_numpy(dtype=bool)
                if "pre_exhaust_steady_ok" in eval_input.cycles.columns
                else np.ones(n, dtype=bool)
            )
            row_cids = scores_df["cycle_idx"].to_numpy(dtype=np.int64)
            row_idx = np.array([cid_to_idx[int(c)] for c in row_cids.tolist()], dtype=np.int64)
            row_acc = acc_row[row_idx]
            row_st = starts_eval[row_idx].astype(np.float64)
            scores_df["ref_accept_time"] = np.where(
                np.isfinite(row_acc) & (row_acc <= row_st + 1e-9),
                row_acc,
                np.nan,
            )
            seg_per_row = np.where(
                ref_app[row_idx] & np.isfinite(scores_df["ref_accept_time"].to_numpy(dtype=np.float64)),
                "shared" if fit_result.state.get("mode") == "multi_source" else "stable",
                "unknown",
            ).astype(object)
            reg_per_row = np.where(
                anom[row_idx],
                "acquisition_or_identity_suspect",
                np.where(steady_ok[row_idx], "normal", "insufficient_info"),
            ).astype(object)
            scores_df["segment_tag"] = seg_per_row
            scores_df["regime_prompt"] = reg_per_row

            # Populate exact per-cell bin support_n on scorable rows matching matrix flattening order.
            eff_sc = (
                bundle.scorable_mask
                & np.isfinite(bundle.running_max_matrix)
                & eval_input.cycles["anchor_valid"].to_numpy(dtype=bool)[:, None]
                & np.isfinite(eval_input.cycles["anchor_sec"].to_numpy(dtype=np.float64))[:, None]
            )
            r_ix, c_ix = np.nonzero(eff_sc)
            if r_ix.size > 0:
                sup_col = scores_df["support_n"].to_numpy(dtype=np.float64).copy()
                sup_col[: r_ix.size] = bundle.bin_support_n_matrix[r_ix, c_ix].astype(np.float64)
                scores_df["support_n"] = sup_col

        validate_v4_score_frame(scores_df, eval_input, fit_result.config, require_all_cycles=True)
        return scores_df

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
        """Evaluate H-scenario 5-way TP-link comparison under fixed joint 0.5% calibration."""
        scale_floor = float(self._model_cfg["scale_floor"])
        cfgs = {c.config_id: c for c in self.list_configs()}
        tp_cfg = cfgs["P4A_TP_link_3pt"]
        lag_cfg = cfgs["P4A_TP_link_lag_neg_ctrl"]

        # Ensure standard (non-lagged) TP fit and separate causal-lag negative control fit.
        if bool(self._params_from_config(tp_fit_result.config)["lag_neg_control"]):
            tp_std_fit = self.fit(fit_input, tp_cfg, seed=seed)
        else:
            tp_std_fit = tp_fit_result
        lag_fit = self.fit(fit_input, lag_cfg, seed=seed)

        tp_fit_df = self.score(fit_input, tp_std_fit)
        tp_cal_df = self.score(cal_input, tp_std_fit)
        tp_eval_df = self.score(eval_input, tp_std_fit)

        lag_fit_df = self.score(fit_input, lag_fit)
        lag_cal_df = self.score(cal_input, lag_fit)
        lag_eval_df = self.score(eval_input, lag_fit)

        # Primary whole-cycle max & fit-only robust standardization.
        p_fit_max, p_fit_sc = compute_whole_cycle_max_scores_v3(primary_fit_scores, fit_input)
        p_cal_max, p_cal_sc = compute_whole_cycle_max_scores_v3(primary_cal_scores, cal_input)
        p_eval_max, p_eval_sc = compute_whole_cycle_max_scores_v3(primary_eval_scores, eval_input)
        m_p, s_p = _fit_robust_center_scale(p_fit_max[p_fit_sc], floor=scale_floor)

        # TP whole-cycle max & fit-only robust standardization.
        tp_fit_max, tp_fit_sc = compute_whole_cycle_max_scores_v3(tp_fit_df, fit_input)
        tp_cal_max, tp_cal_sc = compute_whole_cycle_max_scores_v3(tp_cal_df, cal_input)
        tp_eval_max, tp_eval_sc = compute_whole_cycle_max_scores_v3(tp_eval_df, eval_input)
        m_tp, s_tp = _fit_robust_center_scale(tp_fit_max[tp_fit_sc], floor=scale_floor)

        # Causal-lag neg-ctrl whole-cycle max & fit-only robust standardization.
        lag_fit_max, lag_fit_sc = compute_whole_cycle_max_scores_v3(lag_fit_df, fit_input)
        lag_cal_max, lag_cal_sc = compute_whole_cycle_max_scores_v3(lag_cal_df, cal_input)
        m_lag, s_lag = _fit_robust_center_scale(lag_fit_max[lag_fit_sc], floor=scale_floor)

        p_app = bool(np.any(p_fit_sc) and math.isfinite(m_p) and math.isfinite(s_p))
        tp_app = bool(np.any(tp_fit_sc) and math.isfinite(m_tp) and math.isfinite(s_tp))
        fit_applicable = bool(p_app and tp_app)

        z_p_cal = np.where(p_cal_sc & p_app, (p_cal_max - m_p) / s_p, np.nan)
        z_tp_cal = np.where(tp_cal_sc & tp_app, (tp_cal_max - m_tp) / s_tp, np.nan)
        z_lag_cal = np.where(lag_cal_sc & np.isfinite(m_lag) & np.isfinite(s_lag), (lag_cal_max - m_lag) / s_lag, np.nan)

        # Independent calibration per arm.
        thr_orig, n_cal_orig, _, rdy_orig = calibrate_order_stat_threshold(z_p_cal[np.isfinite(z_p_cal)], float(alpha), int(min_cal_rank_n))
        thr_tp, n_cal_tp, _, rdy_tp = calibrate_order_stat_threshold(z_tp_cal[np.isfinite(z_tp_cal)], float(alpha), int(min_cal_rank_n))

        joint_cal = np.where(
            p_cal_sc & tp_cal_sc & tp_app & p_app,
            np.maximum(z_p_cal, z_tp_cal),
            np.where(p_cal_sc & p_app, z_p_cal, np.where(tp_cal_sc & tp_app, z_tp_cal, np.nan)),
        )
        joint_thr, n_cal_joint, rank_joint, joint_ready = calibrate_order_stat_threshold(
            joint_cal[np.isfinite(joint_cal)],
            float(alpha),
            int(min_cal_rank_n),
        )

        lag_joint_cal = np.where(
            p_cal_sc & lag_cal_sc & np.isfinite(z_lag_cal) & p_app,
            np.maximum(z_p_cal, z_lag_cal),
            np.where(p_cal_sc & p_app, z_p_cal, np.where(np.isfinite(z_lag_cal), z_lag_cal, np.nan)),
        )
        lag_thr, n_cal_lag, _, rdy_lag = calibrate_order_stat_threshold(
            lag_joint_cal[np.isfinite(lag_joint_cal)],
            float(alpha),
            int(min_cal_rank_n),
        )

        # Normalize per-time eval frames under fit-only center/scale.
        p_eval_norm = _normalize_per_time_df(primary_eval_scores, eval_input, center=m_p, scale=s_p, default_branch="primary")
        tp_eval_norm = _normalize_per_time_df(tp_eval_df, eval_input, center=m_tp, scale=s_tp, default_branch="p4a_tp_link_3pt")
        lag_eval_norm = _normalize_per_time_df(lag_eval_df, eval_input, center=m_lag, scale=s_lag, default_branch="p4a_tp_link_lag_neg_ctrl")

        n_eval = eval_input.n_cycles
        starts_cal = cal_input.cycles["start_sec"].to_numpy(dtype=np.float64)
        cal_acc_time = float(np.nanmax(starts_cal)) if np.any(np.isfinite(starts_cal)) else float(tp_std_fit.state.get("ref_accept_time", float("nan")))

        arm_specs = {
            "W_ctrl_orig": ("primary_only", True, False, float(thr_orig) if rdy_orig else float("nan"), bool(rdy_orig and p_app), p_eval_norm, None, n_cal_orig),
            "W_tp_only": ("tp_only", False, True, float(thr_tp) if rdy_tp else float("nan"), bool(rdy_tp and tp_app), p_eval_norm, tp_eval_norm, n_cal_tp),
            "W_merged_joint": ("merged_joint", True, True, float(joint_thr) if joint_ready else float("nan"), bool(joint_ready and p_app), p_eval_norm, tp_eval_norm, n_cal_joint),
            "W_branch_off_same_thr": ("branch_off_same_thr", True, False, float(joint_thr) if joint_ready else float("nan"), bool(joint_ready and p_app), p_eval_norm, None, n_cal_joint),
            "W_causal_lag_neg_ctrl": ("causal_lag_neg_ctrl", True, True, float(lag_thr) if rdy_lag else float("nan"), bool(rdy_lag and p_app), p_eval_norm, lag_eval_norm, n_cal_lag),
        }

        decisions_by_arm: dict[str, CycleDecisionV4] = {}
        scores_by_arm: dict[str, pd.DataFrame] = {}

        for arm_id in WEAK_LEAK_5WAY_IDS_V4:
            mode_label, u_p, u_t, thr_val, is_rdy, p_df_arm, t_df_arm, n_c_arm = arm_specs[arm_id]
            arm_cfg = RouteConfigSpec(
                route=self.route,
                config_id=f"{tp_std_fit.config.config_id}__{arm_id}",
                input_group="P4A_TP_5way",
                is_default_start=(arm_id == "W_merged_joint"),
                complexity_dim=4,
                params={"arm_id": arm_id, "alpha": float(alpha), "min_cal_rank_n": int(min_cal_rank_n)},
                description=f"Weak-leak 5-way arm {arm_id}",
            )
            thr_vec = np.full(n_eval, thr_val if is_rdy else float("nan"), dtype=np.float64)
            rdy_vec = np.full(n_eval, is_rdy, dtype=bool)
            rv_vec = [f"{INTERFACE_VERSION_V4}|{arm_id}"] * n_eval
            seg_vec = ["stable" if is_rdy else "waiting"] * n_eval
            reg_vec = ["normal"] * n_eval
            acc_vec = np.full(n_eval, cal_acc_time if is_rdy else float("nan"), dtype=np.float64)
            nr_msg = "" if is_rdy else f"insufficient_cal_rank_n:{n_c_arm}<{min_cal_rank_n}"
            nr_vec = [nr_msg] * n_eval

            sc_df = _assemble_arm_score_frame(
                eval_input,
                arm_cfg,
                p_df_arm,
                t_df_arm,
                arm_id=arm_id,
                use_primary=u_p,
                use_tp=u_t,
                thresholds_by_cycle=thr_vec,
                ready_by_cycle=rdy_vec,
                ref_versions_by_cycle=rv_vec,
                ref_accept_by_cycle=acc_vec,
                segment_tags_by_cycle=seg_vec,
                regime_prompts_by_cycle=reg_vec,
                not_ready_reasons_by_cycle=nr_vec,
            )
            dec = _build_cycle_decision_v4(
                sc_df,
                eval_input,
                arm_cfg,
                policy_id=arm_id,
                scenario="H",
                thresholds_by_cycle=thr_vec,
                ready_by_cycle=rdy_vec,
                ref_modes_by_cycle=[mode_label] * n_eval,
                ref_versions_by_cycle=rv_vec,
                ref_accept_by_cycle=acc_vec,
                segment_tags_by_cycle=seg_vec,
                regime_prompts_by_cycle=reg_vec,
                not_ready_reasons_by_cycle=nr_vec,
            )
            scores_by_arm[arm_id] = sc_df
            decisions_by_arm[arm_id] = dec

        return WeakLeak5WayResultV4(
            state_key=eval_input.state_key,
            fit_applicable=fit_applicable,
            joint_threshold=float(joint_thr) if joint_ready else float("nan"),
            joint_ready=bool(joint_ready),
            decisions_by_arm=decisions_by_arm,
            scores_by_arm=scores_by_arm,
            diagnostics={
                "primary_fit_center": m_p,
                "primary_fit_scale": s_p,
                "tp_fit_center": m_tp,
                "tp_fit_scale": s_tp,
                "lag_fit_center": m_lag,
                "lag_fit_scale": s_lag,
                "n_cal_orig": int(n_cal_orig),
                "n_cal_tp": int(n_cal_tp),
                "n_cal_joint": int(n_cal_joint),
                "rank_joint": int(rank_joint),
                "n_cal_lag": int(n_cal_lag),
                "thr_orig": float(thr_orig) if rdy_orig else float("nan"),
                "thr_tp": float(thr_tp) if rdy_tp else float("nan"),
                "thr_joint": float(joint_thr) if joint_ready else float("nan"),
                "thr_lag": float(lag_thr) if rdy_lag else float("nan"),
                "tp_fallback_eval_count": int(np.sum(decisions_by_arm["W_merged_joint"].fallback_used)),
                "p_eval_scorable_count": int(np.sum(p_eval_sc)),
                "tp_eval_scorable_count": int(np.sum(tp_eval_sc)),
            },
        )

    def evaluate_weak_leak_z_overlays_v4(
        self,
        primary_source_fit_scores: Sequence[pd.DataFrame],
        primary_source_cal_scores: Sequence[pd.DataFrame],
        primary_target_eval_scores: pd.DataFrame,
        fpca_source_fit_scores: Sequence[pd.DataFrame] | None,
        fpca_source_cal_scores: Sequence[pd.DataFrame] | None,
        fpca_target_eval_scores: pd.DataFrame | None,
        source_fit_inputs: Sequence[TransferInputV3],
        source_cal_inputs: Sequence[TransferInputV3],
        target_eval_input: TransferInputV3,
        *,
        tp_source_fit_result: RouteFitResult | None = None,
        z_parent_contexts: Mapping[str, Mapping[str, Any]] | None = None,
        alpha: float = 0.005,
        min_cal_rank_n: int = 199,
        local_fit_complete_days: int | None = None,
        r2_block1_n: int | None = None,
        r2_block2_n: int | None = None,
        seed: int = 42,
    ) -> WeakLeakZOverlayResultV4:
        """Evaluate Z-scenario 2-arm TP overlays strictly with zero target history peek.

        - ``Z_R1_R2_plus_TP``: R1 pre-exhaust source matching + TP-link joint score,
          transitioning causally via independent double-block R2 local update on clean
          target cycles (effective next cycle).
        - ``Z_G3_FPCA_plus_TP``: Multi-source G3 pooled prior + FPCA/primary baseline
          and TP-link joint score, transitioning causally after local 3-day fit + cal.
        """
        n_src = len(source_fit_inputs)
        if n_src == 0 or len(source_cal_inputs) != n_src:
            raise ValueError("source_fit_inputs and source_cal_inputs must be aligned and non-empty")

        scale_floor = float(self._model_cfg["scale_floor"])
        fit_days_req = int(self._model_cfg["local_fit_complete_days"] if local_fit_complete_days is None else local_fit_complete_days)
        blk1_n = int(self._model_cfg["r2_block1_n"] if r2_block1_n is None else r2_block1_n)
        blk2_n = int(self._model_cfg["r2_block2_n"] if r2_block2_n is None else r2_block2_n)
        tp_cfg = self.list_configs()[0]
        src_fit_res = tp_source_fit_result if tp_source_fit_result is not None else self.fit_from_sources(source_fit_inputs, tp_cfg, seed=seed)

        if z_parent_contexts is not None:
            return self._evaluate_weak_leak_z_overlays_with_parents_v4(
                source_fit_inputs,
                source_cal_inputs,
                target_eval_input,
                src_fit_res,
                z_parent_contexts,
                alpha=float(alpha),
                min_cal_rank_n=int(min_cal_rank_n),
                scale_floor=scale_floor,
                seed=int(seed),
            )

        # Build source-only reference tables, centers/scales, and joint thresholds for Primary & FPCA.
        fpca_fallback_used = fpca_target_eval_scores is None or fpca_source_fit_scores is None or fpca_source_cal_scores is None
        eff_fpca_fit_scores = primary_source_fit_scores if fpca_source_fit_scores is None else fpca_source_fit_scores
        eff_fpca_cal_scores = primary_source_cal_scores if fpca_source_cal_scores is None else fpca_source_cal_scores
        eff_fpca_tgt_scores = primary_target_eval_scores if fpca_target_eval_scores is None else fpca_target_eval_scores

        src_refs: list[TPLinkBinReferenceV4] = list(src_fit_res.state["source_refs"])
        src_profs: list[PreExhaustProfileV4] = list(src_fit_res.state["source_profiles"])
        src_recipes: list[set[str]] = list(src_fit_res.state["source_recipes"])
        src_tp_centers = np.asarray(src_fit_res.state["source_centers"], dtype=np.float64)
        src_tp_scales = np.asarray(src_fit_res.state["source_scales"], dtype=np.float64)

        src_p_centers = np.zeros(n_src, dtype=np.float64)
        src_p_scales = np.zeros(n_src, dtype=np.float64)
        src_p_joint_thr = np.full(n_src, np.nan, dtype=np.float64)
        src_p_joint_ready = np.zeros(n_src, dtype=bool)
        src_p_accept = np.full(n_src, np.nan, dtype=np.float64)

        src_f_centers = np.zeros(n_src, dtype=np.float64)
        src_f_scales = np.zeros(n_src, dtype=np.float64)
        pool_fpca_cal_vals: list[np.ndarray] = []

        for s_idx in range(n_src):
            sf_in = source_fit_inputs[s_idx]
            sc_in = source_cal_inputs[s_idx]
            src_single_fit = RouteFitResult(
                route=self.route,
                config=tp_cfg,
                applicable=bool(src_refs[s_idx].applicable),
                status="ok" if src_refs[s_idx].applicable else "not_applicable",
                reason=src_refs[s_idx].reason,
                state={
                    "mode": "single_fit",
                    "params": src_fit_res.state["params"],
                    "ref_table": src_refs[s_idx],
                    "pre_profile": src_profs[s_idx],
                    "fit_center": float(src_tp_centers[s_idx]),
                    "fit_scale": float(src_tp_scales[s_idx]),
                    "source_refs": [src_refs[s_idx]],
                    "source_profiles": [src_profs[s_idx]],
                    "source_recipes": [src_recipes[s_idx]],
                    "source_centers": [float(src_tp_centers[s_idx])],
                    "source_scales": [float(src_tp_scales[s_idx])],
                },
                diagnostics={"machine": sf_in.state_key, "fit_n": sf_in.n_cycles, "seed": int(seed)},
            )
            tp_sc_df = self.score(sc_in, src_single_fit)
            tp_cal_max, tp_cal_sc = compute_whole_cycle_max_scores_v3(tp_sc_df, sc_in)
            z_tp_sc = (tp_cal_max - float(src_tp_centers[s_idx])) / max(float(src_tp_scales[s_idx]), scale_floor)

            # Primary stats on source s_idx.
            pm_f, psc_f = compute_whole_cycle_max_scores_v3(primary_source_fit_scores[s_idx], sf_in)
            mp, sp = _fit_robust_center_scale(pm_f[psc_f], floor=scale_floor)
            src_p_centers[s_idx] = mp
            src_p_scales[s_idx] = sp
            pm_c, psc_c = compute_whole_cycle_max_scores_v3(primary_source_cal_scores[s_idx], sc_in)
            z_p_c = np.where(psc_c & math.isfinite(mp) & math.isfinite(sp), (pm_c - mp) / sp, np.nan)
            j_c = np.where(psc_c & tp_cal_sc, np.maximum(z_p_c, z_tp_sc), np.where(psc_c, z_p_c, np.nan))
            thr_s, _, _, rdy_s = calibrate_order_stat_threshold(j_c[np.isfinite(j_c)], float(alpha), int(min_cal_rank_n))
            src_p_joint_thr[s_idx] = float(thr_s) if rdy_s else float("nan")
            src_p_joint_ready[s_idx] = bool(rdy_s)

            # FPCA stats on source s_idx.
            fm_f, fsc_f = compute_whole_cycle_max_scores_v3(eff_fpca_fit_scores[s_idx], sf_in)
            mf, sf = _fit_robust_center_scale(fm_f[fsc_f], floor=scale_floor)
            src_f_centers[s_idx] = mf
            src_f_scales[s_idx] = sf
            fm_c, fsc_c = compute_whole_cycle_max_scores_v3(eff_fpca_cal_scores[s_idx], sc_in)
            z_f_c = np.where(fsc_c & math.isfinite(mf) & math.isfinite(sf), (fm_c - mf) / sf, np.nan)
            j_fc = np.where(fsc_c & tp_cal_sc, np.maximum(z_f_c, z_tp_sc), np.where(fsc_c, z_f_c, np.nan))
            pool_fpca_cal_vals.append(j_fc[np.isfinite(j_fc)])

            cal_st = sc_in.cycles["start_sec"].to_numpy(dtype=np.float64)
            src_p_accept[s_idx] = float(np.nanmax(cal_st)) if np.any(np.isfinite(cal_st)) else float(src_refs[s_idx].ref_accept_time)

        # R1 nearest source matching for target_eval_input (strictly pre-exhaust features).
        matched_src_idx, matched_dist, matched_in_sup, matched_rec_ok = match_pre_exhaust_sources_v4(
            target_eval_input,
            src_profs,
            source_recipes=src_recipes,
            require_both_sources_and_target_setpoint=bool(
                self._model_cfg["r1_require_both_sources_and_target_setpoint"]
            ),
            tie_tol=float(self._model_cfg["r1_tie_tol"]),
        )
        tgt_tp_df = self.score(target_eval_input, src_fit_res)
        tp_t_max, tp_t_sc = compute_whole_cycle_max_scores_v3(tgt_tp_df, target_eval_input)
        p_t_max, p_t_sc = compute_whole_cycle_max_scores_v3(primary_target_eval_scores, target_eval_input)
        f_t_max, f_t_sc = compute_whole_cycle_max_scores_v3(eff_fpca_tgt_scores, target_eval_input)

        n_eval = target_eval_input.n_cycles
        cyc = target_eval_input.cycles
        cids_t = cyc["cycle_idx"].to_numpy(dtype=np.int64)
        starts_t = cyc["start_sec"].to_numpy(dtype=np.int64)
        days_t = cyc["day"].to_numpy(dtype=np.int64)

        decisions_by_arm: dict[str, CycleDecisionV4] = {}
        scores_by_arm: dict[str, pd.DataFrame] = {}
        timeline_by_arm: dict[str, pd.DataFrame] = {}

        # Pooled source prior for G3+FPCA+TP (no R1 per-cycle routing).
        pool_f_all = np.concatenate(pool_fpca_cal_vals) if pool_fpca_cal_vals else np.array([], dtype=np.float64)
        pool_f_thr, _, _, pool_f_rdy = calibrate_order_stat_threshold(pool_f_all, float(alpha), int(min_cal_rank_n))
        g3_fpca_c = float(np.nanmedian(src_f_centers)) if np.any(np.isfinite(src_f_centers)) else 0.0
        g3_fpca_s = float(np.nanmedian(src_f_scales)) if np.any(np.isfinite(src_f_scales)) else scale_floor
        g3_tp_c = float(np.nanmedian(src_tp_centers)) if np.any(np.isfinite(src_tp_centers)) else 0.0
        g3_tp_s = float(np.nanmedian(src_tp_scales)) if np.any(np.isfinite(src_tp_scales)) else scale_floor
        global_acc = float(np.nanmax(src_p_accept)) if np.any(np.isfinite(src_p_accept)) else float("nan")

        for arm_id in WEAK_LEAK_Z_OVERLAY_IDS_V4:
            is_r1_r2 = arm_id == "Z_R1_R2_plus_TP"
            thr_vec = np.full(n_eval, np.nan, dtype=np.float64)
            rdy_vec = np.zeros(n_eval, dtype=bool)
            mode_vec: list[str] = []
            rv_vec: list[str] = []
            seg_vec: list[str] = []
            reg_vec: list[str] = []
            acc_vec = np.full(n_eval, np.nan, dtype=np.float64)
            nr_vec: list[str] = []
            base_c_vec = np.zeros(n_eval, dtype=np.float64)
            base_s_vec = np.full(n_eval, scale_floor, dtype=np.float64)
            tp_c_vec = np.zeros(n_eval, dtype=np.float64)
            tp_s_vec = np.full(n_eval, scale_floor, dtype=np.float64)

            # Local causal onboarding state (mutated ONLY after scoring each cycle).
            local_mode = False
            local_b_raw: list[float] = []
            local_t_raw: list[float] = []
            local_days: set[int] = set()
            local_cal_joint: list[float] = []
            local_c_b, local_s_b = float("nan"), float("nan")
            local_c_t, local_s_t = float("nan"), float("nan")
            local_thr = float("nan")
            local_acc = float("nan")
            tl_rows: list[dict[str, Any]] = []

            for i in range(n_eval):
                cid_i = int(cids_t[i])
                st_i = int(starts_t[i])
                day_i = int(days_t[i])
                s_idx = int(matched_src_idx[i])

                if local_mode:
                    c_b_i, s_b_i = local_c_b, local_s_b
                    c_t_i, s_t_i = local_c_t, local_s_t
                    thr_i = local_thr
                    rdy_i = True
                    mode_i = "local_r2" if is_r1_r2 else "local_g3"
                    seg_i = "stable"
                    acc_i = local_acc
                    nr_i = ""
                else:
                    if is_r1_r2:
                        c_b_i = float(src_p_centers[s_idx]) if s_idx >= 0 else 0.0
                        s_b_i = float(src_p_scales[s_idx]) if s_idx >= 0 else scale_floor
                        c_t_i = float(src_tp_centers[s_idx]) if s_idx >= 0 else 0.0
                        s_t_i = float(src_tp_scales[s_idx]) if s_idx >= 0 else scale_floor
                        rdy_i = bool(s_idx >= 0 and src_p_joint_ready[s_idx])
                        thr_i = float(src_p_joint_thr[s_idx]) if rdy_i else float("nan")
                        acc_i = float(src_p_accept[s_idx]) if (s_idx >= 0 and rdy_i) else float("nan")
                        mode_i = "source_prior_r1"
                    else:
                        c_b_i, s_b_i = g3_fpca_c, g3_fpca_s
                        c_t_i, s_t_i = g3_tp_c, g3_tp_s
                        rdy_i = bool(pool_f_rdy)
                        thr_i = float(pool_f_thr) if rdy_i else float("nan")
                        acc_i = global_acc if rdy_i else float("nan")
                        mode_i = "source_prior_g3"
                    seg_i = "shared" if rdy_i else "waiting"
                    nr_i = "" if rdy_i else "waiting_source_or_local_calibration"

                base_c_vec[i] = c_b_i
                base_s_vec[i] = max(s_b_i, 1e-6)
                tp_c_vec[i] = c_t_i
                tp_s_vec[i] = max(s_t_i, 1e-6)
                thr_vec[i] = thr_i
                rdy_vec[i] = rdy_i
                mode_vec.append(mode_i)
                rv_vec.append(f"{INTERFACE_VERSION_V4}|{arm_id}|{mode_i}")
                seg_vec.append(seg_i)
                reg_vec.append("normal")
                acc_vec[i] = acc_i
                nr_vec.append(nr_i)

                # Compute cycle score strictly using pre-cycle parameters before next-cycle update.
                b_raw = float(f_t_max[i] if not is_r1_r2 else p_t_max[i])
                b_sc = bool(f_t_sc[i] if not is_r1_r2 else p_t_sc[i])
                t_raw = float(tp_t_max[i])
                t_sc = bool(tp_t_sc[i])
                z_b = (b_raw - base_c_vec[i]) / base_s_vec[i] if (b_sc and math.isfinite(b_raw)) else float("nan")
                z_t = (t_raw - tp_c_vec[i]) / tp_s_vec[i] if (t_sc and math.isfinite(t_raw)) else float("nan")
                j_score = max(z_b, z_t) if (math.isfinite(z_b) and math.isfinite(z_t)) else (z_b if math.isfinite(z_b) else z_t)
                alarm_i = bool(rdy_i and math.isfinite(j_score) and math.isfinite(thr_i) and j_score > thr_i)

                # Next-cycle local onboarding update strictly after scoring cycle i.
                switched_after = False
                if not alarm_i and math.isfinite(j_score):
                    if not local_mode:
                        if not (math.isfinite(local_c_b) and math.isfinite(local_s_b)):
                            if b_sc and math.isfinite(b_raw):
                                local_b_raw.append(b_raw)
                            if t_sc and math.isfinite(t_raw):
                                local_t_raw.append(t_raw)
                            local_days.add(day_i)
                            fit_ready = (
                                (len(local_b_raw) >= blk1_n and len(local_days) >= fit_days_req)
                                if is_r1_r2
                                else (len(local_days) >= fit_days_req and len(local_b_raw) >= 12)
                            )
                            if fit_ready:
                                local_c_b, local_s_b = _fit_robust_center_scale(np.asarray(local_b_raw), floor=scale_floor)
                                if len(local_t_raw) >= 6:
                                    local_c_t, local_s_t = _fit_robust_center_scale(np.asarray(local_t_raw), floor=scale_floor)
                                else:
                                    local_c_t, local_s_t = float(c_t_i), max(float(s_t_i), scale_floor)
                        else:
                            zb_loc = (b_raw - local_c_b) / local_s_b if (b_sc and math.isfinite(b_raw)) else float("nan")
                            zt_loc = (t_raw - local_c_t) / local_s_t if (t_sc and math.isfinite(t_raw)) else float("nan")
                            jl = max(zb_loc, zt_loc) if (math.isfinite(zb_loc) and math.isfinite(zt_loc)) else zb_loc
                            if math.isfinite(jl):
                                local_cal_joint.append(float(jl))
                            req_cal = max(int(min_cal_rank_n), blk2_n if is_r1_r2 else int(min_cal_rank_n))
                            if len(local_cal_joint) >= req_cal:
                                l_thr, _, _, l_rdy = calibrate_order_stat_threshold(
                                    np.asarray(local_cal_joint, dtype=np.float64),
                                    float(alpha),
                                    int(min_cal_rank_n),
                                )
                                if l_rdy and math.isfinite(l_thr):
                                    local_thr = float(l_thr)
                                    local_acc = float(st_i)
                                    local_mode = True
                                    switched_after = True

                tl_rows.append(
                    {
                        "anon_machine_key": target_eval_input.state_key,
                        "arm_id": arm_id,
                        "cycle_idx": cid_i,
                        "day": day_i,
                        "start_sec": st_i,
                        "matched_src_idx": s_idx,
                        "ready": rdy_i,
                        "threshold": thr_i,
                        "segment_tag": seg_i,
                        "switched_between_cycles": switched_after,
                    }
                )

            base_df = primary_target_eval_scores if is_r1_r2 else eff_fpca_tgt_scores
            base_norm_df = _normalize_per_time_df(base_df, target_eval_input, center=base_c_vec, scale=base_s_vec, default_branch="primary")
            tp_norm_df = _normalize_per_time_df(tgt_tp_df, target_eval_input, center=tp_c_vec, scale=tp_s_vec, default_branch="p4a_tp_link_3pt")

            arm_cfg = RouteConfigSpec(
                route=self.route,
                config_id=f"{tp_cfg.config_id}__{arm_id}",
                input_group="P4A_TP_Z_overlay",
                is_default_start=is_r1_r2,
                complexity_dim=4,
                params={"arm_id": arm_id, "alpha": float(alpha), "min_cal_rank_n": int(min_cal_rank_n)},
                description=f"Weak-leak Z overlay arm {arm_id}",
            )
            sc_df = _assemble_arm_score_frame(
                target_eval_input,
                arm_cfg,
                base_norm_df,
                tp_norm_df,
                arm_id=arm_id,
                use_primary=True,
                use_tp=True,
                thresholds_by_cycle=thr_vec,
                ready_by_cycle=rdy_vec,
                ref_versions_by_cycle=rv_vec,
                ref_accept_by_cycle=acc_vec,
                segment_tags_by_cycle=seg_vec,
                regime_prompts_by_cycle=reg_vec,
                not_ready_reasons_by_cycle=nr_vec,
            )
            dec = _build_cycle_decision_v4(
                sc_df,
                target_eval_input,
                arm_cfg,
                policy_id=arm_id,
                scenario="Z",
                thresholds_by_cycle=thr_vec,
                ready_by_cycle=rdy_vec,
                ref_modes_by_cycle=mode_vec,
                ref_versions_by_cycle=rv_vec,
                ref_accept_by_cycle=acc_vec,
                segment_tags_by_cycle=seg_vec,
                regime_prompts_by_cycle=reg_vec,
                not_ready_reasons_by_cycle=nr_vec,
            )
            scores_by_arm[arm_id] = sc_df
            decisions_by_arm[arm_id] = dec
            timeline_by_arm[arm_id] = pd.DataFrame(tl_rows)

        return WeakLeakZOverlayResultV4(
            state_key=target_eval_input.state_key,
            arms=WEAK_LEAK_Z_OVERLAY_IDS_V4,
            decisions_by_arm=decisions_by_arm,
            scores_by_arm=scores_by_arm,
            timeline_by_arm=timeline_by_arm,
            diagnostics={
                "source_keys": [s.state_key for s in source_fit_inputs],
                "matched_source_idx_by_cycle": matched_src_idx.tolist(),
                "matched_source_dist": matched_dist.tolist(),
                "matched_in_95_support_rate": float(np.mean(matched_in_sup)) if n_eval > 0 else 0.0,
                "matched_verified_recipe_rate": float(np.mean(matched_rec_ok)) if n_eval > 0 else 0.0,
                "fpca_fallback_to_primary": bool(fpca_fallback_used),
            },
        )

    def _evaluate_weak_leak_z_overlays_with_parents_v4(
        self,
        source_fit_inputs: Sequence[TransferInputV3],
        source_cal_inputs: Sequence[TransferInputV3],
        target_eval_input: TransferInputV3,
        tp_fit_result: RouteFitResult,
        z_parent_contexts: Mapping[str, Mapping[str, Any]],
        *,
        alpha: float,
        min_cal_rank_n: int,
        scale_floor: float,
        seed: int,
    ) -> WeakLeakZOverlayResultV4:
        """Join TP only to the supplied real Z parents and retain parent output on fallback."""
        arm_ids = tuple(WEAK_LEAK_Z_OVERLAY_IDS_V4)
        if set(z_parent_contexts) != set(arm_ids):
            raise ValueError(f"z_parent_contexts must contain exactly {arm_ids!r}")

        n_src = len(source_fit_inputs)
        n_eval = target_eval_input.n_cycles
        target_cids = target_eval_input.cycles["cycle_idx"].to_numpy(dtype=np.int64)
        src_refs: list[TPLinkBinReferenceV4] = list(tp_fit_result.state["source_refs"])
        src_profs: list[PreExhaustProfileV4] = list(tp_fit_result.state["source_profiles"])
        src_recipes: list[set[str]] = list(tp_fit_result.state["source_recipes"])
        tp_cfg = tp_fit_result.config

        def cycle_max(df: pd.DataFrame, inp: TransferInputV3) -> tuple[np.ndarray, np.ndarray]:
            return compute_whole_cycle_max_scores_v3(df, inp)

        def center_scale(df: pd.DataFrame, inp: TransferInputV3) -> tuple[float, float, int]:
            vals, sc = cycle_max(df, inp)
            n_sc = int(np.sum(sc))
            if n_sc == 0:
                return float("nan"), float("nan"), 0
            c, s = _fit_robust_center_scale(vals[sc], floor=scale_floor)
            return float(c), float(s), n_sc

        def single_source_fit(s_idx: int) -> RouteFitResult:
            ref = src_refs[s_idx]
            profile = src_profs[s_idx]
            center = float(tp_fit_result.state["source_centers"][s_idx])
            scale = float(tp_fit_result.state["source_scales"][s_idx])
            return RouteFitResult(
                route=self.route,
                config=tp_cfg,
                applicable=bool(ref.applicable),
                status="ok" if ref.applicable else "not_applicable",
                reason=ref.reason,
                state={
                    "mode": "single_fit",
                    "params": tp_fit_result.state["params"],
                    "ref_table": ref,
                    "pre_profile": profile,
                    "fit_center": center,
                    "fit_scale": scale,
                    "source_refs": [ref],
                    "source_profiles": [profile],
                    "source_recipes": [src_recipes[s_idx]],
                    "source_centers": [center],
                    "source_scales": [scale],
                },
                diagnostics={"machine": source_fit_inputs[s_idx].state_key, "seed": int(seed)},
            )

        # TP source scores and fit-only scales are shared by both parent overlays.
        tp_source_fit_scores: list[pd.DataFrame] = []
        tp_source_cal_scores: list[pd.DataFrame] = []
        tp_source_fit_stats: list[tuple[float, float, int]] = []
        tp_source_cal_stats: list[tuple[np.ndarray, np.ndarray]] = []
        source_single_fits: list[RouteFitResult] = []
        for s_idx in range(n_src):
            s_fit = single_source_fit(s_idx)
            source_single_fits.append(s_fit)
            fit_df = self.score(source_fit_inputs[s_idx], s_fit)
            cal_df = self.score(source_cal_inputs[s_idx], s_fit)
            tp_source_fit_scores.append(fit_df)
            tp_source_cal_scores.append(cal_df)
            tp_source_fit_stats.append(center_scale(fit_df, source_fit_inputs[s_idx]))
            tp_source_cal_stats.append(cycle_max(cal_df, source_cal_inputs[s_idx]))

        tp_target_pool_df = self.score(target_eval_input, tp_fit_result)
        tp_target_pool_max, tp_target_pool_sc = cycle_max(tp_target_pool_df, target_eval_input)
        tp_target_source_frames = [self.score(target_eval_input, s_fit) for s_fit in source_single_fits]
        tp_target_source_stats = [cycle_max(df, target_eval_input) for df in tp_target_source_frames]

        # Cache target-local TP scores because both parents use the same local FPCA fit/cal inputs.
        local_tp_cache: dict[int, tuple[pd.DataFrame, tuple[float, float, int], tuple[np.ndarray, np.ndarray]]] = {}

        decisions_by_arm: dict[str, CycleDecisionV4] = {}
        scores_by_arm: dict[str, pd.DataFrame] = {}
        timeline_by_arm: dict[str, pd.DataFrame] = {}
        diagnostics_by_arm: dict[str, dict[str, Any]] = {}

        for arm_id in arm_ids:
            ctx = z_parent_contexts[arm_id]
            parent_dec = ctx.get("parent_decisions")
            parent_eval_df = ctx.get("parent_eval_scores")
            if not isinstance(parent_dec, CycleDecisionV4) or not isinstance(parent_eval_df, pd.DataFrame):
                raise TypeError(f"{arm_id}: parent_decisions and parent_eval_scores are required")
            if not np.array_equal(parent_dec.cycle_idx, target_cids):
                raise ValueError(f"{arm_id}: parent decisions are not aligned to target_eval_input")
            required_score_cols = {"cycle_idx", "raw_score", "scorable", "rel_t0_s", "evidence_time_s"}
            if not required_score_cols.issubset(parent_eval_df.columns):
                raise ValueError(f"{arm_id}: parent_eval_scores missing {sorted(required_score_cols - set(parent_eval_df.columns))}")

            parent_fit_inputs = list(ctx.get("parent_fit_inputs", source_fit_inputs))
            parent_cal_inputs = list(ctx.get("parent_cal_inputs", source_cal_inputs))
            parent_fit_scores = ctx.get("parent_fit_scores")
            parent_cal_scores = ctx.get("parent_cal_scores")
            if (
                len(parent_fit_inputs) != n_src
                or len(parent_cal_inputs) != n_src
                or not isinstance(parent_fit_scores, Sequence)
                or not isinstance(parent_cal_scores, Sequence)
                or len(parent_fit_scores) != n_src
                or len(parent_cal_scores) != n_src
                or any(not isinstance(v, pd.DataFrame) for v in (*parent_fit_scores, *parent_cal_scores))
            ):
                raise ValueError(f"{arm_id}: source parent fit/cal inputs and scores must align with source folds")

            is_r1_r2 = arm_id == "Z_R1_R2_plus_TP"
            src_idx_by_cycle = np.asarray(
                ctx.get("parent_source_idx_by_cycle", np.full(n_eval, -1, dtype=np.int64)),
                dtype=np.int64,
            )
            if src_idx_by_cycle.shape != (n_eval,):
                raise ValueError(f"{arm_id}: parent_source_idx_by_cycle must align to target cycles")
            if is_r1_r2 and "parent_source_idx_by_cycle" not in ctx:
                raise ValueError("Z_R1_R2_plus_TP requires parent_source_idx_by_cycle for source-specific thresholds")
            switch_raw = ctx.get("parent_switch_cycle_idx")
            switch_cid = int(switch_raw) if switch_raw is not None else int(np.iinfo(np.int64).max)

            src_base_fit_stats = [center_scale(parent_fit_scores[s], parent_fit_inputs[s]) for s in range(n_src)]
            src_joint_cal_values: list[np.ndarray] = []
            src_joint_cal_counts: list[int] = []
            src_joint_thresholds = np.full(n_src, np.nan, dtype=np.float64)
            src_joint_ready = np.zeros(n_src, dtype=bool)
            src_reasons: list[str] = []

            for s_idx in range(n_src):
                b_c, b_s, b_fit_n = src_base_fit_stats[s_idx]
                t_c, t_s, t_fit_n = tp_source_fit_stats[s_idx]
                b_cal, b_cal_sc = cycle_max(parent_cal_scores[s_idx], parent_cal_inputs[s_idx])
                t_cal, t_cal_sc = tp_source_cal_stats[s_idx]
                paired = (
                    b_cal_sc
                    & t_cal_sc
                    & math.isfinite(b_c)
                    & math.isfinite(b_s)
                    & math.isfinite(t_c)
                    & math.isfinite(t_s)
                )
                joint_cal = np.maximum((b_cal - b_c) / b_s, (t_cal - t_c) / t_s)
                joint_cal = joint_cal[paired & np.isfinite(joint_cal)]
                src_joint_cal_values.append(joint_cal)
                n_joint = int(joint_cal.size)
                src_joint_cal_counts.append(n_joint)
                thr_s, _, _, ready_s = calibrate_order_stat_threshold(
                    joint_cal, float(alpha), int(min_cal_rank_n)
                )
                src_joint_thresholds[s_idx] = float(thr_s) if ready_s else np.nan
                src_joint_ready[s_idx] = bool(ready_s and b_fit_n > 0 and t_fit_n > 0)
                if b_fit_n == 0:
                    src_reasons.append("parent_source_fit_unscorable")
                elif t_fit_n == 0:
                    src_reasons.append("tp_source_fit_unscorable")
                elif n_joint < int(min_cal_rank_n):
                    src_reasons.append(f"insufficient_source_joint_cal_n:{n_joint}<{int(min_cal_rank_n)}")
                else:
                    src_reasons.append("ready")

            src_joint_all = np.concatenate([v for v in src_joint_cal_values if v.size > 0]) if any(v.size > 0 for v in src_joint_cal_values) else np.array([], dtype=np.float64)
            pool_thr, pool_n, _, pool_ready = calibrate_order_stat_threshold(
                src_joint_all, float(alpha), int(min_cal_rank_n)
            )
            pool_b_c = float(np.nanmedian([v[0] for v in src_base_fit_stats if math.isfinite(v[0])])) if any(math.isfinite(v[0]) for v in src_base_fit_stats) else float("nan")
            pool_b_s = float(np.nanmedian([v[1] for v in src_base_fit_stats if math.isfinite(v[1])])) if any(math.isfinite(v[1]) for v in src_base_fit_stats) else float("nan")
            pool_t_c = float(np.nanmedian([v[0] for v in tp_source_fit_stats if math.isfinite(v[0])])) if any(math.isfinite(v[0]) for v in tp_source_fit_stats) else float("nan")
            pool_t_s = float(np.nanmedian([v[1] for v in tp_source_fit_stats if math.isfinite(v[1])])) if any(math.isfinite(v[1]) for v in tp_source_fit_stats) else float("nan")
            pool_ready = bool(pool_ready and any(v[2] > 0 for v in src_base_fit_stats) and any(v[2] > 0 for v in tp_source_fit_stats))

            # Local FPCA suffix is calibrated only from the parent's supplied target fit/cal prefix.
            local_fit_in = ctx.get("local_fpca_fit_input")
            local_cal_in = ctx.get("local_fpca_cal_input")
            local_fit_df = ctx.get("local_fpca_fit_scores")
            local_cal_df = ctx.get("local_fpca_cal_scores")
            local_context_ok = (
                isinstance(local_fit_in, TransferInputV3)
                and isinstance(local_cal_in, TransferInputV3)
                and isinstance(local_fit_df, pd.DataFrame)
                and isinstance(local_cal_df, pd.DataFrame)
            )
            local_b_c = local_b_s = local_t_c = local_t_s = float("nan")
            local_joint_thr = float("nan")
            local_joint_n = 0
            local_joint_ready = False
            local_tp_fit_n = local_tp_cal_n = 0
            if local_context_ok:
                local_key = id(local_fit_in.curves)
                if local_key not in local_tp_cache:
                    local_tp_fit_df = self.score(local_fit_in, tp_fit_result)
                    local_tp_fit_stats = center_scale(local_tp_fit_df, local_fit_in)
                    local_tp_cal_df = self.score(local_cal_in, tp_fit_result)
                    local_tp_cal_stats = cycle_max(local_tp_cal_df, local_cal_in)
                    local_tp_cache[local_key] = (local_tp_fit_df, local_tp_fit_stats, local_tp_cal_stats)
                local_tp_fit_df, local_tp_fit_stats, local_tp_cal_stats = local_tp_cache[local_key]
                local_b_c, local_b_s, local_b_fit_n = center_scale(local_fit_df, local_fit_in)
                local_t_c, local_t_s, local_tp_fit_n = local_tp_fit_stats
                local_b_cal, local_b_cal_sc = cycle_max(local_cal_df, local_cal_in)
                local_t_cal, local_t_cal_sc = local_tp_cal_stats
                local_tp_cal_n = int(np.sum(local_t_cal_sc))
                local_joint_mask = (
                    local_b_cal_sc
                    & local_t_cal_sc
                    & math.isfinite(local_b_c)
                    & math.isfinite(local_b_s)
                    & math.isfinite(local_t_c)
                    & math.isfinite(local_t_s)
                )
                local_joint_values = np.maximum(
                    (local_b_cal - local_b_c) / local_b_s,
                    (local_t_cal - local_t_c) / local_t_s,
                )
                local_joint_values = local_joint_values[local_joint_mask & np.isfinite(local_joint_values)]
                local_joint_n = int(local_joint_values.size)
                local_joint_thr, _, _, local_thr_ready = calibrate_order_stat_threshold(
                    local_joint_values, float(alpha), int(min_cal_rank_n)
                )
                local_joint_ready = bool(
                    local_thr_ready and local_b_fit_n > 0 and local_tp_fit_n > 0
                )
                if not local_joint_ready:
                    local_joint_thr = float("nan")

            parent_max, parent_sc = cycle_max(parent_eval_df, target_eval_input)
            is_local = target_cids >= switch_cid
            base_center_by_cycle = np.full(n_eval, np.nan, dtype=np.float64)
            base_scale_by_cycle = np.full(n_eval, np.nan, dtype=np.float64)
            tp_center_by_cycle = np.full(n_eval, np.nan, dtype=np.float64)
            tp_scale_by_cycle = np.full(n_eval, np.nan, dtype=np.float64)
            joint_thr_by_cycle = np.full(n_eval, np.nan, dtype=np.float64)
            joint_ready_by_cycle = np.zeros(n_eval, dtype=bool)
            source_for_cycle = np.full(n_eval, -1, dtype=np.int64)
            phase_by_cycle = np.where(is_local, "local_fpca_suffix", "source_prefix").astype(object)

            for i in range(n_eval):
                if is_local[i]:
                    if local_joint_ready:
                        base_center_by_cycle[i] = local_b_c
                        base_scale_by_cycle[i] = local_b_s
                        tp_center_by_cycle[i] = local_t_c
                        tp_scale_by_cycle[i] = local_t_s
                        joint_thr_by_cycle[i] = float(local_joint_thr)
                        joint_ready_by_cycle[i] = True
                    continue

                s_idx = int(src_idx_by_cycle[i])
                if is_r1_r2:
                    if s_idx < 0 or s_idx >= n_src or not src_joint_ready[s_idx]:
                        continue
                    source_for_cycle[i] = s_idx
                    base_center_by_cycle[i], base_scale_by_cycle[i], _ = src_base_fit_stats[s_idx]
                    tp_center_by_cycle[i], tp_scale_by_cycle[i], _ = tp_source_fit_stats[s_idx]
                    joint_thr_by_cycle[i] = src_joint_thresholds[s_idx]
                    joint_ready_by_cycle[i] = True
                else:
                    if not pool_ready:
                        continue
                    source_for_cycle[i] = -1
                    base_center_by_cycle[i] = pool_b_c
                    base_scale_by_cycle[i] = pool_b_s
                    tp_center_by_cycle[i] = pool_t_c
                    tp_scale_by_cycle[i] = pool_t_s
                    joint_thr_by_cycle[i] = float(pool_thr)
                    joint_ready_by_cycle[i] = True

            # Enforce the parent's own per-cycle enablement and scoring before using TP as gain.
            parent_ready = np.asarray(parent_dec.ready, dtype=bool)
            parent_cycle_sc = np.asarray(parent_dec.scorable, dtype=bool) & parent_sc
            base_valid = (
                np.isfinite(base_center_by_cycle)
                & np.isfinite(base_scale_by_cycle)
                & (base_scale_by_cycle > 0.0)
            )
            tp_valid = (
                np.isfinite(tp_center_by_cycle)
                & np.isfinite(tp_scale_by_cycle)
                & (tp_scale_by_cycle > 0.0)
            )
            tp_cycle_sc = np.zeros(n_eval, dtype=bool)
            r1_prefix = (~is_local) & is_r1_r2
            g3_or_local = (~r1_prefix)
            for s_idx, (_, sc_by_cycle) in enumerate(tp_target_source_stats):
                pick = r1_prefix & (src_idx_by_cycle == s_idx)
                tp_cycle_sc[pick] = sc_by_cycle[pick]
            tp_cycle_sc[g3_or_local] = tp_target_pool_sc[g3_or_local]
            active_joint = (
                parent_ready
                & parent_cycle_sc
                & joint_ready_by_cycle
                & base_valid
                & tp_valid
                & tp_cycle_sc
                & np.isfinite(joint_thr_by_cycle)
            )

            parent_cfg = RouteConfigSpec(
                route=self.route,
                config_id=f"{tp_cfg.config_id}__{arm_id}",
                input_group="P4A_TP_Z_overlay",
                is_default_start=(arm_id == "Z_R1_R2_plus_TP"),
                complexity_dim=4,
                params={"arm_id": arm_id, "alpha": float(alpha), "min_cal_rank_n": int(min_cal_rank_n)},
                description=f"Weak-leak Z overlay arm {arm_id}",
            )
            base_norm_df = _normalize_per_time_df(
                parent_eval_df,
                target_eval_input,
                center=base_center_by_cycle,
                scale=base_scale_by_cycle,
                default_branch="parent_route",
            )
            active_cids = set(int(c) for c in target_cids[active_joint].tolist())
            base_norm_df = base_norm_df.loc[base_norm_df["cycle_idx"].isin(active_cids)].copy()

            tp_parts: list[pd.DataFrame] = []
            local_active_cids = set(int(c) for c in target_cids[active_joint & is_local].tolist())
            if local_active_cids:
                local_tp_norm = _normalize_per_time_df(
                    tp_target_pool_df,
                    target_eval_input,
                    center=local_t_c,
                    scale=local_t_s,
                    default_branch="p4a_tp_link_3pt",
                )
                tp_parts.append(local_tp_norm.loc[local_tp_norm["cycle_idx"].isin(local_active_cids)])

            if is_r1_r2:
                for s_idx, tp_df in enumerate(tp_target_source_frames):
                    selected_cids = set(
                        int(c)
                        for c in target_cids[active_joint & (~is_local) & (src_idx_by_cycle == s_idx)].tolist()
                    )
                    if not selected_cids:
                        continue
                    t_c, t_s, _ = tp_source_fit_stats[s_idx]
                    t_norm = _normalize_per_time_df(
                        tp_df,
                        target_eval_input,
                        center=t_c,
                        scale=t_s,
                        default_branch="p4a_tp_link_3pt",
                    )
                    tp_parts.append(t_norm.loc[t_norm["cycle_idx"].isin(selected_cids)])
            else:
                pool_active_cids = set(
                    int(c) for c in target_cids[active_joint & (~is_local)].tolist()
                )
                if pool_active_cids:
                    pool_tp_norm = _normalize_per_time_df(
                        tp_target_pool_df,
                        target_eval_input,
                        center=pool_t_c,
                        scale=pool_t_s,
                        default_branch="p4a_tp_link_3pt",
                    )
                    tp_parts.append(pool_tp_norm.loc[pool_tp_norm["cycle_idx"].isin(pool_active_cids)])
            tp_norm_df = pd.concat(tp_parts, ignore_index=True) if tp_parts else tp_target_pool_df.iloc[0:0].copy()

            sc_df_candidate = _assemble_arm_score_frame(
                target_eval_input,
                parent_cfg,
                base_norm_df,
                tp_norm_df,
                arm_id=arm_id,
                use_primary=True,
                use_tp=True,
                thresholds_by_cycle=joint_thr_by_cycle,
                ready_by_cycle=active_joint,
                ref_versions_by_cycle=[f"{v}|tp_joint" if active_joint[i] else str(v) for i, v in enumerate(parent_dec.ref_versions)],
                ref_accept_by_cycle=np.asarray(parent_dec.ref_accept_times, dtype=np.float64),
                segment_tags_by_cycle=[str(v) for v in parent_dec.segment_tags],
                regime_prompts_by_cycle=[str(v) for v in parent_dec.regime_prompts],
                not_ready_reasons_by_cycle=[
                    "" if active_joint[i] else ("tp_joint_not_calibrated_or_unscorable;parent_route_retained")
                    for i in range(n_eval)
                ],
            )
            overlay_dec = _build_cycle_decision_v4(
                sc_df_candidate,
                target_eval_input,
                parent_cfg,
                policy_id=arm_id,
                scenario="Z",
                thresholds_by_cycle=joint_thr_by_cycle,
                ready_by_cycle=active_joint,
                ref_modes_by_cycle=["tp_joint" if active_joint[i] else str(parent_dec.ref_modes[i]) for i in range(n_eval)],
                ref_versions_by_cycle=[f"{v}|tp_joint" if active_joint[i] else str(v) for i, v in enumerate(parent_dec.ref_versions)],
                ref_accept_by_cycle=np.asarray(parent_dec.ref_accept_times, dtype=np.float64),
                segment_tags_by_cycle=[str(v) for v in parent_dec.segment_tags],
                regime_prompts_by_cycle=[str(v) for v in parent_dec.regime_prompts],
                not_ready_reasons_by_cycle=[
                    "" if active_joint[i] else "tp_joint_not_calibrated_or_unscorable;parent_route_retained"
                    for i in range(n_eval)
                ],
            )

            # The overlay is only considered a TP gain on jointly scorable cycles; all other cycles
            # retain every parent decision field and its actual per-time score/threshold rows.
            merged_values = {
                "state_key": overlay_dec.state_key,
                "route": self.route,
                "config_id": parent_cfg.config_id,
                "config_hash": overlay_dec.config_hash,
                "policy_id": arm_id,
                "scenario": "Z",
            }
            for field_name in (
                "cycle_idx", "start_sec", "day", "scorable", "scorable_status", "ready", "alarm",
                "decision_status", "max_score", "norm_score", "thresholds", "margin",
                "first_alarm_rel_t0_s", "first_alarm_obs_time_s", "first_alarm_arrival_time_s",
                "first_alarm_evidence_time_s", "first_alarm_stage", "first_alarm_branch", "trigger_source",
                "fallback_used", "unscorable_reason", "ref_modes", "ref_versions", "ref_accept_times",
                "segment_tags", "regime_prompts",
            ):
                merged = np.asarray(getattr(overlay_dec, field_name)).copy()
                merged[~active_joint] = np.asarray(getattr(parent_dec, field_name))[~active_joint]
                merged_values[field_name] = merged
            merged_dec = CycleDecisionV4(**merged_values)
            validate_v4_cycle_decisions(merged_dec, target_eval_input)

            active_rows = sc_df_candidate.loc[sc_df_candidate["cycle_idx"].isin(active_cids)].copy()
            parent_fallback_rows = parent_eval_df.loc[~parent_eval_df["cycle_idx"].isin(active_cids)].copy()
            if not parent_fallback_rows.empty:
                parent_fallback_rows["config_id"] = parent_cfg.config_id
                parent_fallback_rows["config_hash"] = parent_cfg.config_hash if hasattr(parent_cfg, "config_hash") else compute_config_hash_v4(parent_cfg)
            scores_df = pd.concat([active_rows, parent_fallback_rows], ignore_index=True, sort=False)

            source_fit_n = int(sum(v[2] for v in tp_source_fit_stats))
            source_cal_n = int(sum(int(np.sum(v[1])) for v in tp_source_cal_stats))
            local_needed = bool(np.any(is_local))
            if not local_context_ok and local_needed:
                reason = "local_parent_fpca_fit_cal_context_missing"
            elif source_fit_n == 0:
                reason = "no_tp_source_fit_scorable_cycles"
            elif int(pool_n) < int(min_cal_rank_n) and not local_joint_ready:
                reason = f"insufficient_joint_cal_n:{int(pool_n)}<{int(min_cal_rank_n)}"
            elif not np.any(active_joint):
                reason = "no_jointly_scorable_parent_cycles"
            else:
                reason = ""
            diagnostics_by_arm[arm_id] = {
                "parent_id": str(ctx.get("parent_id", "")),
                "tp_source_fit_scorable_n": source_fit_n,
                "tp_source_cal_scorable_n": source_cal_n,
                "tp_local_fit_scorable_n": int(local_tp_fit_n),
                "tp_local_cal_scorable_n": int(local_tp_cal_n),
                "tp_eval_scorable_n": int(np.sum(tp_target_pool_sc)),
                "joint_source_cal_scorable_n": int(pool_n),
                "joint_source_cal_ready": bool(pool_ready),
                "joint_local_cal_scorable_n": int(local_joint_n),
                "joint_local_cal_ready": bool(local_joint_ready),
                "parent_fallback_cycle_n": int(np.sum(~active_joint)),
                "tp_overlay_scorable_cycle_n": int(np.sum(active_joint)),
                "unavailable_reason": reason,
                "source_joint_cal_scorable_n_by_source": src_joint_cal_counts,
                "source_joint_cal_ready_by_source": src_joint_ready.tolist(),
                "source_joint_unavailable_reason_by_source": src_reasons,
            }
            decisions_by_arm[arm_id] = merged_dec
            scores_by_arm[arm_id] = scores_df
            timeline_by_arm[arm_id] = pd.DataFrame(
                {
                    "arm_id": arm_id,
                    "parent_id": str(ctx.get("parent_id", "")),
                    "cycle_idx": target_cids,
                    "parent_switch_cycle_idx": switch_cid,
                    "parent_source_idx": src_idx_by_cycle,
                    "segment": phase_by_cycle,
                    "parent_ready": parent_ready,
                    "parent_scorable": parent_cycle_sc,
                    "parent_threshold": np.asarray(parent_dec.thresholds, dtype=np.float64),
                    "joint_threshold": joint_thr_by_cycle,
                    "joint_calibration_ready": joint_ready_by_cycle,
                    "tp_eval_scorable": tp_cycle_sc,
                    "tp_joint_used": active_joint,
                    "fallback_to_parent": ~active_joint,
                }
            )

        return WeakLeakZOverlayResultV4(
            state_key=target_eval_input.state_key,
            arms=arm_ids,
            decisions_by_arm=decisions_by_arm,
            scores_by_arm=scores_by_arm,
            timeline_by_arm=timeline_by_arm,
            diagnostics={
                "parent_contexts_used": True,
                "tp_availability_by_arm": diagnostics_by_arm,
                "source_keys": [s.state_key for s in source_fit_inputs],
            },
        )

    def audit_physical_counterexample_v4(
        self,
        eval_input: TransferInputV3,
        tp_scores_df: pd.DataFrame,
        fit_result: RouteFitResult,
        *,
        suspect_cycle_idx: Sequence[int] | None = None,
    ) -> PhysicalCounterexampleAuditV4:
        """Classify inseparable physical boundary failures and produce stop verdict & gap list."""
        st = fit_result.state
        p = dict(st["params"])
        max_tau = int(p["max_tau_s"])
        norm_bu_len = float(st.get("normal_before_unload_count", float(max_tau + 1)))
        flat_tol = float(self._model_cfg["flat_temp_delta_c_tol"])
        z_tol = float(self._model_cfg["flat_temp_tp_z_tol"])
        lag_tol = float(self._model_cfg["thermal_lag_gt20_delta_c_tol"])
        p_gap_min = int(self._model_cfg["pressure_outage_min_gap_s"])
        min_fresh_req = int(p["min_consecutive_fresh"])

        bundle, _, _, _, _, _ = self._extract_matched_bundle_and_scales(eval_input, fit_result)
        tp_max, tp_sc = compute_whole_cycle_max_scores_v3(tp_scores_df, eval_input)

        cyc = eval_input.cycles
        n = eval_input.n_cycles
        cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
        suspect_set = {int(c) for c in suspect_cycle_idx} if suspect_cycle_idx is not None else None

        curves = eval_input.curves
        all_offsets = curves.p4a_offsets_s.astype(np.int64)
        sel_0_20 = np.flatnonzero((all_offsets >= 0) & (all_offsets <= max_tau))
        sel_gt20 = np.flatnonzero(all_offsets > max_tau)

        pressure_0_20 = np.asarray(curves.pressure[:, sel_0_20], dtype=np.float64)
        temp_raw_0_20 = np.asarray(curves.temp_raw[:, sel_0_20], dtype=np.float64)
        temp_rise_0_20 = np.asarray(curves.temp_rise[:, sel_0_20], dtype=np.float64)
        temp_fresh_0_20 = np.asarray(curves.temp_fresh_mask[:, sel_0_20], dtype=bool)
        press_fresh_0_20 = np.asarray(curves.pressure_fresh_mask[:, sel_0_20], dtype=bool)
        bu_0_20 = np.asarray(curves.before_unload_mask[:, sel_0_20], dtype=bool)
        dt_0_20 = np.where(np.isfinite(bundle.delta_t_matrix), bundle.delta_t_matrix, temp_rise_0_20)
        z_0_20 = bundle.z_point_matrix
        v_tp_0_20 = bundle.valid_fresh_tp_mask

        # Map >20s excess thermal rise (subtracting fit-period normal B_P4B warmup curve when present).
        gt20_fit_med = np.asarray(eval_input.bundle.fit_ref.stage_ref.p4a_delta_time_med, dtype=np.float64)
        gt20_max_dt = np.full(n, np.nan, dtype=np.float64)
        if sel_gt20.size > 0:
            tr_gt = np.asarray(curves.temp_rise[:, sel_gt20], dtype=np.float64)
            td_gt = np.asarray(curves.traj_dev[:, sel_gt20], dtype=np.float64)
            for j_col_idx, col_k in enumerate(sel_gt20.tolist()):
                tau_k = int(all_offsets[col_k])
                base_k = (
                    float(gt20_fit_med[tau_k])
                    if (0 <= tau_k < gt20_fit_med.size and math.isfinite(float(gt20_fit_med[tau_k])))
                    else 0.0
                )
                use_excess = abs(base_k) > float(lag_tol)
                vals_k = td_gt[:, j_col_idx] if use_excess else tr_gt[:, j_col_idx]
                for i in range(n):
                    v_i = float(vals_k[i])
                    if math.isfinite(v_i) and (not math.isfinite(gt20_max_dt[i]) or v_i > gt20_max_dt[i]):
                        gt20_max_dt[i] = v_i
        if eval_input.observations is not None and not eval_input.observations.empty and "p3b_pre_temp_at_t0_c" in cyc.columns:
            t0_base = cyc["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64)
            cid_to_row = {int(c): idx for idx, c in enumerate(cids.tolist())}
            obs = eval_input.observations
            rel = obs["rel_t0_s"].to_numpy(dtype=np.float64)
            m_late = np.isfinite(rel) & (rel > float(max_tau) + 1e-6)
            if np.any(m_late):
                sub_l = obs.loc[m_late, ["cycle_idx", "rel_t0_s", "temp_c"]]
                for row in sub_l.itertuples(index=False):
                    r_i = cid_to_row.get(int(row.cycle_idx))
                    if r_i is None or not math.isfinite(float(row.temp_c)) or not math.isfinite(float(t0_base[r_i])):
                        continue
                    tau_l = int(round(float(row.rel_t0_s)))
                    base_l = (
                        float(gt20_fit_med[tau_l])
                        if (0 <= tau_l < gt20_fit_med.size and math.isfinite(float(gt20_fit_med[tau_l])) and abs(float(gt20_fit_med[tau_l])) > float(lag_tol))
                        else 0.0
                    )
                    dt_l = (float(row.temp_c) - float(t0_base[r_i])) - base_l
                    if not math.isfinite(gt20_max_dt[r_i]) or dt_l > gt20_max_dt[r_i]:
                        gt20_max_dt[r_i] = dt_l

        flat_count = 0
        lag_gt20_count = 0
        p_outage_count = 0
        lt3_fresh_count = 0
        early_vac_count = 0
        summary_rows: list[dict[str, Any]] = []

        for i in range(n):
            cid_i = int(cids[i])
            is_suspect = (cid_i in suspect_set) if suspect_set is not None else False
            p_miss = ~np.isfinite(pressure_0_20[i])
            # Longest contiguous NaN run in 0-20s pressure.
            cur_run = 0
            max_p_gap = 0
            for flag in p_miss.tolist():
                if flag:
                    cur_run += 1
                    if cur_run > max_p_gap:
                        max_p_gap = cur_run
                else:
                    cur_run = 0
            has_p_outage = bool(max_p_gap >= p_gap_min)

            raw_valid_tp_cnt = int(np.sum(temp_fresh_0_20[i] & press_fresh_0_20[i] & bu_0_20[i] & np.isfinite(pressure_0_20[i]) & np.isfinite(dt_0_20[i])))
            eff_tp_cnt = max(raw_valid_tp_cnt, int(np.sum(v_tp_0_20[i])))
            bu_cnt = int(np.sum(bu_0_20[i]))

            # Detect early vacuum / unload rebound or premature cutoff (without flagging normal >=12s blowdown).
            has_early_vac = False
            if not has_p_outage:
                if bu_cnt <= min(11, max(3, int(round(norm_bu_len)) - 6)):
                    has_early_vac = True
                elif pressure_0_20.shape[1] >= 16:
                    p_seg = pressure_0_20[i]
                    if np.sum(np.isfinite(p_seg[11:16])) >= 4:
                        seg_m = p_seg[11:16]
                        fin_seg = seg_m[np.isfinite(seg_m)]
                        if fin_seg.size >= 4 and float(np.ptp(fin_seg)) <= 0.05 and float(np.median(fin_seg)) >= 0.4:
                            has_early_vac = True

            t_tail = temp_raw_0_20[i, 2:] if temp_raw_0_20.shape[1] > 2 else temp_raw_0_20[i]
            fin_tail = t_tail[np.isfinite(t_tail)]
            is_frozen_held_temp = bool(fin_tail.size >= 4 and float(np.ptp(fin_tail)) <= 1e-6)
            has_lt3_fresh = bool((not has_p_outage) and eff_tp_cnt < min_fresh_req)

            fin_dt = dt_0_20[i][np.isfinite(dt_0_20[i])]
            max_abs_dt_0_20 = float(np.max(np.abs(fin_dt))) if fin_dt.size > 0 else float("nan")
            max_pos_dt_0_20 = float(np.max(fin_dt)) if fin_dt.size > 0 else float("nan")
            is_flat_0_20 = bool(
                math.isfinite(max_abs_dt_0_20)
                and max_abs_dt_0_20 <= flat_tol
            )
            has_gt20_lag = bool(
                is_flat_0_20
                and math.isfinite(gt20_max_dt[i])
                and float(gt20_max_dt[i]) >= lag_tol
            )

            # Classify mutually prioritized physical category for audited / flagged cycles.
            category = "normal_or_separable"
            if has_p_outage:
                category = "pressure_outage"
                p_outage_count += 1
            elif has_early_vac:
                category = "early_vacuum"
                early_vac_count += 1
            elif is_frozen_held_temp and has_lt3_fresh:
                category = "lt3_fresh_tp"
                lt3_fresh_count += 1
            elif has_gt20_lag:
                category = "thermal_inertia_lag_gt20s"
                lag_gt20_count += 1
            elif is_suspect and is_flat_0_20 and not is_frozen_held_temp:
                category = "flat_temp_zero_rise_inseparable"
                flat_count += 1
            elif has_lt3_fresh:
                category = "lt3_fresh_tp"
                lt3_fresh_count += 1

            if is_suspect or category != "normal_or_separable":
                summary_rows.append(
                    {
                        "cycle_idx": cid_i,
                        "is_suspect": is_suspect,
                        "category": category,
                        "tp_scorable": bool(tp_sc[i]),
                        "tp_max_score": float(tp_max[i]),
                        "max_dt_0_20_c": max_pos_dt_0_20,
                        "max_dt_gt20_c": float(gt20_max_dt[i]),
                        "valid_fresh_tp_count": eff_tp_cnt,
                        "before_unload_count": bu_cnt,
                        "max_pressure_gap_s": max_p_gap,
                    }
                )

        failure_cats: list[str] = []
        if flat_count > 0:
            failure_cats.append("flat_temp_zero_rise_with_normal_tp_drop")
        if lag_gt20_count > 0:
            failure_cats.append("thermal_inertia_lag_gt20s")
        if p_outage_count > 0:
            failure_cats.append("pressure_outage_p4a")
        if lt3_fresh_count > 0:
            failure_cats.append("lt3_fresh_tp_points")
        if early_vac_count > 0:
            failure_cats.append("early_vacuum_cutoff")

        # Assemble dynamic missing-evidence inventory grounded strictly in telemetry/metadata completeness.
        missing_ev: list[str] = []
        if flat_count > 0:
            missing_ev.append("in_situ_internal_bladder_or_subsurface_leak_signal")
        cap_ver_rate = float(np.mean(cyc["capsule_id_verified"].to_numpy(dtype=bool))) if "capsule_id_verified" in cyc.columns and n > 0 else 0.0
        rec_ver_rate = float(np.mean(cyc["recipe_verified"].to_numpy(dtype=bool))) if "recipe_verified" in cyc.columns and n > 0 else 0.0
        if cap_ver_rate < 1.0:
            missing_ev.append("high_precision_verified_capsule_id_binding")
        if rec_ver_rate < 1.0:
            missing_ev.append("verified_recipe_identity_binding")
        valve_src = str(getattr(eval_input.metadata, "valve_source", "unknown"))
        if not bool(eval_input.bundle.channel_availability.valve_active_p4a) or valve_src in ("unknown", "none", "absent"):
            missing_ev.append("calibrated_valve_semantic_state_truth")
        temp_src = str(getattr(eval_input.metadata, "temp_source_type", "unknown"))
        if temp_src != "sync_high_freq" or lt3_fresh_count > 0 or p_outage_count > 0:
            missing_ev.append("high_frequency_synchronized_temp_pressure_sampling")
        if bool(getattr(eval_input.metadata, "arrival_time_is_simulated", True)) or str(getattr(eval_input.metadata, "arrival_time_mode", "")) != "hardware_clock":
            missing_ev.append("native_site_deadline_clock_and_arrival_delay_calibration")
        if lag_gt20_count > 0:
            missing_ev.append("extended_post_20s_causality_window_with_real_deadline_clock")
        if not missing_ev:
            missing_ev.append("independent_post_cycle_physical_inspection_and_ground_truth")

        stop_triggered = bool(flat_count > 0)
        separable = not stop_triggered
        reason = (
            f"physical_stop_triggered:inseparable_flat_temp_count={flat_count}"
            if stop_triggered
            else (
                "separable_cluster_or_attributed_data_gaps"
                if not failure_cats
                else f"separable_with_attributed_boundary_gaps:{','.join(failure_cats)}"
            )
        )
        summary_df = pd.DataFrame(
            summary_rows,
            columns=[
                "cycle_idx",
                "is_suspect",
                "category",
                "tp_scorable",
                "tp_max_score",
                "max_dt_0_20_c",
                "max_dt_gt20_c",
                "valid_fresh_tp_count",
                "before_unload_count",
                "max_pressure_gap_s",
            ],
        )
        return PhysicalCounterexampleAuditV4(
            state_key=eval_input.state_key,
            separable=separable,
            stop_triggered=stop_triggered,
            failure_categories=tuple(failure_cats),
            missing_evidence=tuple(missing_ev),
            flat_temp_zero_rise_count=int(flat_count),
            thermal_inertia_lag_count=int(lag_gt20_count),
            pressure_outage_count=int(p_outage_count),
            lt3_fresh_tp_count=int(lt3_fresh_count),
            early_vacuum_count=int(early_vac_count),
            summary_df=summary_df,
            reason=reason,
        )


def make_weak_leak_model_v4(cfg: Mapping[str, Any] | None = None) -> WeakLeakProtocolV4:
    """Factory returning canonical Group C ``WeakLeakProtocolV4`` implementation."""
    return WeakLeakModelV4(cfg)


def evaluate_weak_leak_5way_v4(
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
    """Module-level frozen entrypoint delegating to ``WeakLeakModelV4.evaluate_weak_leak_5way_v4``."""
    model = WeakLeakModelV4()
    return model.evaluate_weak_leak_5way_v4(
        primary_fit_scores,
        primary_cal_scores,
        primary_eval_scores,
        fit_input,
        cal_input,
        eval_input,
        tp_fit_result,
        alpha=alpha,
        min_cal_rank_n=min_cal_rank_n,
        seed=seed,
    )


def evaluate_weak_leak_z_overlays_v4(
    primary_source_fit_scores: Sequence[pd.DataFrame],
    primary_source_cal_scores: Sequence[pd.DataFrame],
    primary_target_eval_scores: pd.DataFrame,
    fpca_source_fit_scores: Sequence[pd.DataFrame] | None,
    fpca_source_cal_scores: Sequence[pd.DataFrame] | None,
    fpca_target_eval_scores: pd.DataFrame | None,
    source_fit_inputs: Sequence[TransferInputV3],
    source_cal_inputs: Sequence[TransferInputV3],
    target_eval_input: TransferInputV3,
    *,
    tp_source_fit_result: RouteFitResult | None = None,
    z_parent_contexts: Mapping[str, Mapping[str, Any]] | None = None,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
    local_fit_complete_days: int | None = None,
    r2_block1_n: int | None = None,
    r2_block2_n: int | None = None,
    seed: int = 42,
) -> WeakLeakZOverlayResultV4:
    """Module-level Z 2-overlay entrypoint delegating to ``WeakLeakModelV4.evaluate_weak_leak_z_overlays_v4``."""
    model = WeakLeakModelV4()
    return model.evaluate_weak_leak_z_overlays_v4(
        primary_source_fit_scores,
        primary_source_cal_scores,
        primary_target_eval_scores,
        fpca_source_fit_scores,
        fpca_source_cal_scores,
        fpca_target_eval_scores,
        source_fit_inputs,
        source_cal_inputs,
        target_eval_input,
        tp_source_fit_result=tp_source_fit_result,
        z_parent_contexts=z_parent_contexts,
        alpha=alpha,
        min_cal_rank_n=min_cal_rank_n,
        local_fit_complete_days=local_fit_complete_days,
        r2_block1_n=r2_block1_n,
        r2_block2_n=r2_block2_n,
        seed=seed,
    )


def audit_physical_counterexample_v4(
    eval_input: TransferInputV3,
    tp_scores_df: pd.DataFrame,
    fit_result: RouteFitResult,
    *,
    suspect_cycle_idx: Sequence[int] | None = None,
) -> PhysicalCounterexampleAuditV4:
    """Module-level frozen entrypoint delegating to ``WeakLeakModelV4.audit_physical_counterexample_v4``."""
    model = WeakLeakModelV4()
    return model.audit_physical_counterexample_v4(
        eval_input,
        tp_scores_df,
        fit_result,
        suspect_cycle_idx=suspect_cycle_idx,
    )
