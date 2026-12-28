"""B03-R2 full 8-machine step-by-step single-factor ablation (M0 -> S1 -> S2 -> S3 -> S4)
plus 4 counterfactual stress tests under all 7 pre-registered metrics.

Arms evaluated strictly causally on ALL 8 machines (CU109, CU119, CU308 + CU914, CU920, CU214, CU421, CU511):
  0. M0_frozen_H0                : Frozen 12/19 H0 baseline ([450,800], 0..30s w/ late_gate, G1_local_T2)
  1. S1_CleanChassis             : SegB + Fit-set truncated-head gate + strict [0, 20s] window
  2. S2a_RecipeBucket            : S1 + per-Recipe-ID threshold buckets + robust spike guard
  3. S2b_RecipeMeanRecenter      : S2a + bounded causal per-recipe shrinkage mean recentering mu_r(tau)
  4. S3a_DriftShadow_NoMean      : S2a + pure drift-only trigger + 7d Cal + shadow anti-collapse (NO RF)
  5. S3b_DriftShadow_WithMean    : S2b + pure drift-only trigger + 7d Cal + shadow anti-collapse (NO RF)
  6. S4a_Full_RF2p0C             : S3b + physical 2.0C rise floor double insurance
  7. S4b_Full_RF2p5C             : S3b + physical 2.5C rise floor double insurance
  8. S4c_NoMean_RF2p5C           : S3a + physical 2.5C rise floor (clean attribution vs S4b)

Outputs strictly under experiments/b03_recipe_id_v2/results/. Zero edits to src/, configs/, or snapshots.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B03_V1_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1"
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"
OUT_DIR = EXP_DIR / "results"

for p in (str(EXP_DIR), str(B03_V1_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
import run_benchmark as bm  # noqa: E402
import run_regression_and_ablation as ra  # noqa: E402
from policy_v2 import (  # noqa: E402
    RecipeBucketPolicyV2,
    apply_fit_head_integrity_gate,
    evaluate_shadow_promotion_gate,
    extract_fpca_runtime_context,
    restrict_window_to_primary_20s,
    score_single_cycle_fpca_recentered,
    should_trigger_drift_refit,
    summarize_v2_metrics,
)
from capsule_leak_pred.evaluation.h_timely_v5 import (  # noqa: E402
    _h0_matrix_max,
    _score_df_to_matrices,
    validate_v5_timing_config,
)
from capsule_leak_pred.evaluation.transfer_v3 import (  # noqa: E402
    FPCAR20FallbackScorerV3,
    _rt_lightweight_input,
    build_transfer_input_v3,
    fit_transfer_reference_v3,
    split_telemetry_and_labels_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import upgrade_transfer_input_v3_to_v4  # noqa: E402
from capsule_leak_pred.models.joint_fpca import DEFAULT_CONFIG_PATH as FPCA_CFG_PATH  # noqa: E402
from capsule_leak_pred.features.joint_inputs import load_joint_config  # noqa: E402

LOGGER = logging.getLogger("b03_v2_ablation")
SECONDS_PER_DAY = 86400


def fit_and_score_with_curves(
    blind_tel: Any,
    anon_key: str,
    fold_id: int,
    fit_mask: np.ndarray,
    target_mask: np.ndarray,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
    fpca_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit frozen FPCA+A on fit_mask and return score matrices + curves + FPCA runtime context."""
    orig_max_tau, _, _ = validate_v5_timing_config(v5_cfg)
    seed = int(v5_cfg["seed"])
    base_config_id = str(v5_cfg["baseline"]["config_id"])

    fref = fit_transfer_reference_v3(blind_tel, fit_mask, core_cfg, state_key=anon_key)
    fit_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=fit_mask,
            split_role="fit", fold_id=fold_id, include_observations=False,
        )
    )
    scorer = FPCAR20FallbackScorerV3(core_cfg)
    cfg_spec = next(c for c in scorer.list_configs() if c.config_id == base_config_id)
    fit_res = scorer.fit(_rt_lightweight_input(fit_in), cfg_spec, seed=seed)
    if not bool(fit_res.applicable):
        raise RuntimeError(f"FPCA fit not applicable: {fit_res.reason}")

    tgt_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=target_mask,
            split_role="eval", fold_id=fold_id, include_observations=False,
        )
    )
    sc_df = scorer.score(_rt_lightweight_input(tgt_in), fit_res)
    cids = tgt_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch = tgt_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    sc_mat, val_mat, br_mat, _, _ = _score_df_to_matrices(sc_df, cids, anch, max_tau=orig_max_tau)
    ctx = extract_fpca_runtime_context(fit_res, fpca_cfg)
    curves = tgt_in.bundle.curves
    return {
        "cids": cids,
        "anch": anch,
        "sc_mat": sc_mat,
        "val_mat": val_mat,
        "br_mat": br_mat,
        "ctx": ctx,
        "pre_temp_rise": curves.pre_temp_rise.copy(),
        "pre_temp_obs": curves.pre_temp_obs_mask.copy(),
        "p4a_temp_rise": curves.temp_rise[:, :21].copy(),
        "p4a_temp_obs": (curves.temp_obs_mask[:, :21] & curves.before_unload_mask[:, :21]).copy(),
    }


def verify_single_cycle_equivalence(pkg: dict[str, Any], n_check: int = 50) -> float:
    """Assert exact <=1e-10 numerical match between our fast single-cycle scorer (delta_mu=0)
    and frozen FPCAR20FallbackScorerV3 on fpca_p4a entries in [0, 20s]."""
    ctx = pkg["ctx"]
    sc20, vm20, bm20 = restrict_window_to_primary_20s(pkg["sc_mat"], pkg["val_mat"], pkg["br_mat"], max_tau_s=20)
    max_diff = 0.0
    checked = 0
    for i in range(min(len(pkg["cids"]), n_check)):
        row_s, row_v = score_single_cycle_fpca_recentered(
            ctx,
            pre_temp_rise=pkg["pre_temp_rise"][i],
            pre_obs_mask=pkg["pre_temp_obs"][i],
            p4a_temp_rise=pkg["p4a_temp_rise"][i],
            p4a_obs_mask=pkg["p4a_temp_obs"][i],
            delta_mu_p4a=None,
            max_tau_s=20,
        )
        m_fpca = vm20[i] & (bm20[i] == "fpca_p4a") & np.isfinite(sc20[i])
        if np.any(m_fpca):
            assert np.all(row_v[m_fpca]), f"Scorable mismatch at cycle {i}"
            diff = float(np.max(np.abs(row_s[m_fpca] - sc20[i, m_fpca])))
            max_diff = max(max_diff, diff)
            checked += 1
    assert checked > 0, "No fpca_p4a cycles checked in equivalence test"
    assert max_diff <= 1e-10, f"Single-cycle FPCA equivalence violated: max_diff={max_diff}"
    return max_diff


def replay_causal_v2(
    pol: RecipeBucketPolicyV2,
    *,
    cids: np.ndarray,
    recipes: np.ndarray,
    sc_mat: np.ndarray,
    val_mat: np.ndarray,
    br_mat: np.ndarray,
    fpca_ctx: dict[str, Any] | None = None,
    pre_temp_rise: np.ndarray | None = None,
    pre_temp_obs: np.ndarray | None = None,
    p4a_temp_rise: np.ndarray | None = None,
    p4a_temp_obs: np.ndarray | None = None,
    phys_allow_mask: np.ndarray | None = None,
    max_tau_s: int = 20,
) -> dict[str, np.ndarray]:
    """Strictly causal cycle-by-cycle replay supporting optional per-recipe mean recentering."""
    n = len(cids)
    scorable = np.zeros(n, dtype=bool)
    max_score = np.full(n, np.nan, dtype=np.float64)
    thresholds = np.full(n, np.nan, dtype=np.float64)
    alarms = np.zeros(n, dtype=bool)
    first_tau = np.full(n, np.nan, dtype=np.float64)
    first_branch = np.full(n, "", dtype=object)
    modes = np.full(n, "", dtype=object)

    use_recenter = (
        pol.enable_mean_recenter
        and fpca_ctx is not None
        and pre_temp_rise is not None
        and p4a_temp_rise is not None
    )

    for i in range(n):
        rec = str(recipes[i]) if i < len(recipes) else ""
        thr, mode, _ = pol.get_threshold(rec)
        thresholds[i] = thr
        modes[i] = mode

        row_v = val_mat[i]
        row_s = sc_mat[i]
        row_b = br_mat[i]

        if use_recenter:
            dmu = pol.get_delta_mu_p4a(rec)
            if dmu is not None and np.any(row_v & (row_b == "fpca_p4a")):
                rs_new, rv_new = score_single_cycle_fpca_recentered(
                    fpca_ctx,
                    pre_temp_rise=pre_temp_rise[i],
                    pre_obs_mask=pre_temp_obs[i],
                    p4a_temp_rise=p4a_temp_rise[i],
                    p4a_obs_mask=p4a_temp_obs[i],
                    delta_mu_p4a=dmu,
                    max_tau_s=max_tau_s,
                )
                row_s = row_s.copy()
                row_v = row_v.copy()
                fpca_mask = (row_b == "fpca_p4a") & row_v
                row_s[fpca_mask] = np.where(rv_new[fpca_mask], rs_new[fpca_mask], np.nan)
                row_v[fpca_mask] = rv_new[fpca_mask] & np.isfinite(row_s[fpca_mask])

        fin = row_s[row_v & np.isfinite(row_s)]
        if fin.size == 0:
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        scorable[i] = True
        ms = float(np.max(fin))
        max_score[i] = ms
        allow_pos = True if phys_allow_mask is None else bool(phys_allow_mask[i])
        al = False
        if allow_pos and math.isfinite(thr):
            hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr))
            if hits.size > 0:
                al = True
                th = int(hits[0])
                first_tau[i] = float(th)
                first_branch[i] = str(row_b[th])
        alarms[i] = al
        pol.update_after_cycle(
            recipe_id=rec,
            cycle_score=ms,
            scorable=True,
            alarm=al,
            p4a_trace_21=None if p4a_temp_rise is None else p4a_temp_rise[i],
            p4a_mask_21=None if p4a_temp_obs is None else p4a_temp_obs[i],
        )

    return {
        "cycle_idx": np.asarray(cids, dtype=np.int64),
        "scorable": scorable,
        "max_score": max_score,
        "threshold": thresholds,
        "alarm": alarms,
        "first_tau": first_tau,
        "first_branch": first_branch,
        "mode": modes,
    }


def run_drift_shadow_arm(
    *,
    bundle: dict[str, Any],
    fold_id: int,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
    fpca_cfg: dict[str, Any],
    seg_b: Any,
    init_pkg: dict[str, Any],
    cal_submask: np.ndarray,
    eval_submask: np.ndarray,
    enable_mean_recenter: bool,
    cool_guard: bool,
    rise_floor_c: float | None,
    qc_delay_days: int = 3,
    w_train_days: int = 14,
    cal_pool_days: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, int], list[dict[str, Any]]]:
    """S3 / S4 strictly causal online engine:
    - ZERO periodic blind refits (drift-only trigger using strictly <= d - 3d QC-verified cycles)
    - 14d Fit + up to 7d Large Clean Cal Pool (strictly disjoint & head-gated)
    - Champion-Challenger Shadow Anti-Collapse Gate (rejects collapse or healthy-champion swaps)
    """
    tel = bundle["tel"]
    days = tel.days
    cal_end = int(bundle["mcfg"]["cal_end_day"])
    anon_key = f"V2F{fold_id}_TGT"
    blind_tel, _ = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
    seconds = len(blind_tel.pressure)

    sc20_all, vm20_all, bm20_all = restrict_window_to_primary_20s(
        init_pkg["sc_mat"], init_pkg["val_mat"], init_pkg["br_mat"], max_tau_s=20
    )
    cal_cids = init_pkg["cids"][cal_submask]
    cal_max = _h0_matrix_max(sc20_all[cal_submask], vm20_all[cal_submask])
    eval_cids = init_pkg["cids"][eval_submask]
    eval_days = days[eval_cids]
    eval_anch = init_pkg["anch"][eval_submask].copy()

    cur_sc = sc20_all[eval_submask].copy()
    cur_vm = vm20_all[eval_submask].copy()
    cur_bm = bm20_all[eval_submask].copy()
    cur_ctx = init_pkg["ctx"]
    cur_pre_r = init_pkg["pre_temp_rise"][eval_submask].copy()
    cur_pre_m = init_pkg["pre_temp_obs"][eval_submask].copy()
    cur_p4a_r = init_pkg["p4a_temp_rise"][eval_submask].copy()
    cur_p4a_m = init_pkg["p4a_temp_obs"][eval_submask].copy()

    pre_len = int(cur_ctx["pre_len"])
    pol = RecipeBucketPolicyV2(
        enable_recipe_buckets=True,
        robust_cal_floor=True,
        enable_mean_recenter=enable_mean_recenter,
        mu_global_p4a=cur_ctx["mu_T"][pre_len : pre_len + 21],
    )
    pol.seed_from_calibration(
        cal_max,
        bundle["recipes"][cal_cids],
        init_pkg["p4a_temp_rise"][cal_submask],
        init_pkg["p4a_temp_obs"][cal_submask],
    )

    rise20_ev, predrop_ev = bm.compute_cycle_phys_features(tel.temp, eval_anch)
    allow_ev = ra.make_phys_allow_mask(rise20_ev, predrop_ev, cool_guard=cool_guard, rise_floor_c=rise_floor_c) if (cool_guard or rise_floor_c is not None) else np.ones(len(eval_cids), dtype=bool)

    n_ev = len(eval_cids)
    scorable = np.zeros(n_ev, dtype=bool)
    max_score = np.full(n_ev, np.nan, dtype=np.float64)
    thresholds = np.full(n_ev, np.nan, dtype=np.float64)
    alarms = np.zeros(n_ev, dtype=bool)
    first_tau = np.full(n_ev, np.nan, dtype=np.float64)
    first_branch = np.full(n_ev, "", dtype=object)
    modes = np.full(n_ev, "", dtype=object)

    cid_to_pos = {int(c): idx for idx, c in enumerate(eval_cids)}
    eval_cid_mask = np.isin(np.arange(len(days)), eval_cids)
    is_ref_ev = bundle["is_ref"][eval_cids]

    last_attempt_day = cal_end
    refit_stats = {"triggered": 0, "promoted": 0, "rejected": 0}
    refit_logs: list[dict[str, Any]] = []

    def _exclude_straddling(mask: np.ndarray, boundary_day: int) -> np.ndarray:
        out_m = mask.copy()
        bsec = int(boundary_day) * SECONDS_PER_DAY
        for i in np.flatnonzero(out_m):
            st, _ = b02_run._cycle_straddles_boundary(
                blind_tel.pressure, blind_tel.starts, int(i), bsec, seconds, core_cfg
            )
            if st:
                out_m[i] = False
        return out_m

    for d in sorted(set(eval_days.tolist())):
        qc_cutoff = int(d) - int(qc_delay_days)
        # Check sustained drift STRICTLY on past QC-verified 3-day window [qc_cutoff - 3, qc_cutoff)
        recent_mask = (eval_days >= (qc_cutoff - 3)) & (eval_days < qc_cutoff) & is_ref_ev & scorable
        rec_sc_n = int(np.sum(recent_mask))
        rec_fa_n = int(np.sum(recent_mask & alarms))
        rec_scores = max_score[recent_mask]

        trig, trig_rsn = should_trigger_drift_refit(
            day=int(d),
            last_attempt_day=last_attempt_day,
            recent_qc_ref_scorable=rec_sc_n,
            recent_qc_ref_fa=rec_fa_n,
            recent_qc_ref_scores=rec_scores,
            init_cal_p95=pol.init_cal_p95,
        )

        if trig and qc_cutoff >= 10:
            last_attempt_day = int(d)
            refit_stats["triggered"] += 1
            try:
                # 1) Build chronologically disjoint Challenger Fit (<=14d) + Large Cal (up to 7d)
                #    leaving latest 2 QC days as strictly out-of-sample Shadow window when history >= 18d;
                #    if earlier (10 <= qc_cutoff < 15), use [qc_cutoff - 3, qc_cutoff) overlap-free Cal+Shadow fallback.
                clean_global = bundle["is_ref"]
                if qc_cutoff >= 15:
                    sh_hi = qc_cutoff
                    sh_lo = qc_cutoff - 2
                    cal_hi = sh_lo
                    cal_lo = max(3, cal_hi - int(cal_pool_days))
                    while cal_lo > 2 and int(np.sum(clean_global & (days >= cal_lo) & (days < cal_hi))) < 240:
                        cal_lo -= 1
                else:
                    sh_hi = qc_cutoff
                    sh_lo = qc_cutoff - 3
                    cal_hi = qc_cutoff
                    cal_lo = max(4, cal_hi - 5)

                fit_hi = cal_lo
                fit_lo = max(0, fit_hi - int(w_train_days))
                new_fit_m = _exclude_straddling(clean_global & (days >= fit_lo) & (days < fit_hi), fit_hi)
                new_fit_m, _ = apply_fit_head_integrity_gate(new_fit_m, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg)
                new_cal_m = _exclude_straddling(clean_global & (days >= cal_lo) & (days < cal_hi), cal_hi)
                sh_m = clean_global & (days >= sh_lo) & (days < sh_hi)

                if int(np.sum(new_fit_m)) >= 180 and int(np.sum(new_cal_m)) >= 205:
                    rem_m = new_cal_m | sh_m | ((days >= d) & eval_cid_mask)
                    chal_pkg = fit_and_score_with_curves(
                        blind_tel, anon_key, fold_id, new_fit_m, rem_m, core_cfg, v5_cfg, fpca_cfg
                    )
                    csc20, cvm20, cbm20 = restrict_window_to_primary_20s(
                        chal_pkg["sc_mat"], chal_pkg["val_mat"], chal_pkg["br_mat"], max_tau_s=20
                    )
                    is_nc = np.isin(chal_pkg["cids"], np.flatnonzero(new_cal_m))
                    nc_max = _h0_matrix_max(csc20[is_nc], cvm20[is_nc])
                    nc_fin = np.isfinite(nc_max)

                    if int(np.sum(nc_fin)) >= 199:
                        c_pre_len = int(chal_pkg["ctx"]["pre_len"])
                        cand_pol = RecipeBucketPolicyV2(
                            enable_recipe_buckets=True,
                            robust_cal_floor=True,
                            enable_mean_recenter=enable_mean_recenter,
                            mu_global_p4a=chal_pkg["ctx"]["mu_T"][c_pre_len : c_pre_len + 21],
                        )
                        cand_pol.seed_from_calibration(
                            nc_max[nc_fin],
                            bundle["recipes"][chal_pkg["cids"][is_nc][nc_fin]],
                            chal_pkg["p4a_temp_rise"][is_nc][nc_fin],
                            chal_pkg["p4a_temp_obs"][is_nc][nc_fin],
                        )

                        # Shadow evaluation on sh_m (compare Champion vs Challenger on identical QC window)
                        is_sh = np.isin(chal_pkg["cids"], np.flatnonzero(sh_m))
                        sh_cids = chal_pkg["cids"][is_sh]
                        sh_r20, sh_pd = bm.compute_cycle_phys_features(tel.temp, chal_pkg["anch"][is_sh])
                        sh_allow = (
                            ra.make_phys_allow_mask(sh_r20, sh_pd, cool_guard=cool_guard, rise_floor_c=rise_floor_c)
                            if (cool_guard or rise_floor_c is not None)
                            else np.ones(len(sh_cids), dtype=bool)
                        )
                        # Copy candidate policy for dry-run shadow replay (do not mutate seeded policy!)
                        sh_pol = RecipeBucketPolicyV2(
                            enable_recipe_buckets=True,
                            robust_cal_floor=True,
                            enable_mean_recenter=enable_mean_recenter,
                            mu_global_p4a=chal_pkg["ctx"]["mu_T"][c_pre_len : c_pre_len + 21],
                        )
                        sh_pol.seed_from_calibration(
                            nc_max[nc_fin],
                            bundle["recipes"][chal_pkg["cids"][is_nc][nc_fin]],
                            chal_pkg["p4a_temp_rise"][is_nc][nc_fin],
                            chal_pkg["p4a_temp_obs"][is_nc][nc_fin],
                        )
                        sh_out = replay_causal_v2(
                            sh_pol,
                            cids=sh_cids,
                            recipes=bundle["recipes"][sh_cids],
                            sc_mat=csc20[is_sh],
                            val_mat=cvm20[is_sh],
                            br_mat=cbm20[is_sh],
                            fpca_ctx=chal_pkg["ctx"],
                            pre_temp_rise=chal_pkg["pre_temp_rise"][is_sh],
                            pre_temp_obs=chal_pkg["pre_temp_obs"][is_sh],
                            p4a_temp_rise=chal_pkg["p4a_temp_rise"][is_sh],
                            p4a_temp_obs=chal_pkg["p4a_temp_obs"][is_sh],
                            phys_allow_mask=sh_allow,
                            max_tau_s=20,
                        )
                        chal_sh_fa = int(np.sum(sh_out["scorable"] & sh_out["alarm"]))
                        chal_sh_sc = sh_out["max_score"][sh_out["scorable"]]
                        chal_sh_med = float(np.median(chal_sh_sc)) if chal_sh_sc.size else float("nan")

                        champ_sh_mask = np.isin(eval_cids, sh_cids) & is_ref_ev & scorable
                        champ_sh_fa = int(np.sum(champ_sh_mask & alarms))
                        champ_sh_n = int(np.sum(champ_sh_mask))
                        champ_sh_med = float(np.median(max_score[champ_sh_mask])) if champ_sh_n else float("nan")

                        promote, gate_rsn = evaluate_shadow_promotion_gate(
                            champion_recent_fa=champ_sh_fa,
                            champion_recent_n=champ_sh_n,
                            challenger_cal_scores=nc_max[nc_fin],
                            challenger_floor=cand_pol.machine_floor_h0,
                            challenger_shadow_fa=chal_sh_fa,
                            champion_shadow_med=champ_sh_med,
                            challenger_shadow_med=chal_sh_med,
                            trigger_reason=trig_rsn,
                        )

                        log_entry = {
                            "day": int(d),
                            "trigger": trig_rsn,
                            "window": f"fit[{fit_lo},{fit_hi})_cal[{cal_lo},{cal_hi})_sh[{sh_lo},{sh_hi})",
                            "fit_n": int(np.sum(new_fit_m)),
                            "cal_n": int(np.sum(nc_fin)),
                            "champ_sh_fa": champ_sh_fa,
                            "chal_sh_fa": chal_sh_fa,
                            "new_floor": round(float(cand_pol.machine_floor_h0), 3),
                            "decision": gate_rsn,
                            "promoted": bool(promote),
                        }
                        refit_logs.append(log_entry)

                        if promote:
                            refit_stats["promoted"] += 1
                            pol = cand_pol
                            cur_ctx = chal_pkg["ctx"]
                            for j, rc_id in enumerate(chal_pkg["cids"]):
                                pos = cid_to_pos.get(int(rc_id))
                                if pos is not None and days[int(rc_id)] >= d:
                                    cur_sc[pos] = csc20[j]
                                    cur_vm[pos] = cvm20[j]
                                    cur_bm[pos] = cbm20[j]
                                    cur_pre_r[pos] = chal_pkg["pre_temp_rise"][j]
                                    cur_pre_m[pos] = chal_pkg["pre_temp_obs"][j]
                                    cur_p4a_r[pos] = chal_pkg["p4a_temp_rise"][j]
                                    cur_p4a_m[pos] = chal_pkg["p4a_temp_obs"][j]
                        else:
                            refit_stats["rejected"] += 1
                    else:
                        refit_stats["rejected"] += 1
                else:
                    refit_stats["rejected"] += 1
            except Exception as exc:
                refit_stats["rejected"] += 1
                refit_logs.append({"day": int(d), "trigger": trig_rsn, "promoted": False, "decision": f"error:{exc}"})

        # Score all cycles on day d causally
        for pos in np.flatnonzero(eval_days == d):
            cid = int(eval_cids[pos])
            rec = str(bundle["recipes"][cid])
            thr, mode, _ = pol.get_threshold(rec)
            thresholds[pos] = thr
            modes[pos] = mode

            row_v = cur_vm[pos]
            row_s = cur_sc[pos]
            row_b = cur_bm[pos]
            if enable_mean_recenter:
                dmu = pol.get_delta_mu_p4a(rec)
                if dmu is not None and np.any(row_v & (row_b == "fpca_p4a")):
                    rs_new, rv_new = score_single_cycle_fpca_recentered(
                        cur_ctx,
                        pre_temp_rise=cur_pre_r[pos],
                        pre_obs_mask=cur_pre_m[pos],
                        p4a_temp_rise=cur_p4a_r[pos],
                        p4a_obs_mask=cur_p4a_m[pos],
                        delta_mu_p4a=dmu,
                        max_tau_s=20,
                    )
                    row_s = row_s.copy()
                    row_v = row_v.copy()
                    fm = (row_b == "fpca_p4a") & row_v
                    row_s[fm] = np.where(rv_new[fm], rs_new[fm], np.nan)
                    row_v[fm] = rv_new[fm] & np.isfinite(row_s[fm])

            fin = row_s[row_v & np.isfinite(row_s)]
            if fin.size == 0:
                pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
                continue

            scorable[pos] = True
            ms = float(np.max(fin))
            max_score[pos] = ms
            al = False
            if bool(allow_ev[pos]) and math.isfinite(thr):
                hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr))
                if hits.size > 0:
                    al = True
                    th = int(hits[0])
                    first_tau[pos] = float(th)
                    first_branch[pos] = str(row_b[th])
            alarms[pos] = al
            pol.update_after_cycle(
                recipe_id=rec,
                cycle_score=ms,
                scorable=True,
                alarm=al,
                p4a_trace_21=cur_p4a_r[pos],
                p4a_mask_21=cur_p4a_m[pos],
            )

    return (
        {
            "cycle_idx": eval_cids,
            "scorable": scorable,
            "max_score": max_score,
            "threshold": thresholds,
            "alarm": alarms,
            "first_tau": first_tau,
            "first_branch": first_branch,
            "mode": modes,
        },
        refit_stats,
        refit_logs,
    )


def run_v2_stress_tests(
    bundles_by_name: dict[str, dict[str, Any]],
    s1_pkgs: dict[str, dict[str, Any]],
    s1_cals: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run all 4 counterfactual stress tests verifying B03-R2 (with mean recentering ON)."""
    out: dict[str, Any] = {}

    # Stress 1 & 2 on CU914: Clean 138574 -> High-noise 164045 -> Return 138574
    b914 = bundles_by_name["CU914"]
    pkg914 = s1_pkgs["CU914"]
    cal914 = s1_cals["CU914"]
    sc20, vm20, bm20 = restrict_window_to_primary_20s(pkg914["sc_mat"], pkg914["val_mat"], pkg914["br_mat"], max_tau_s=20)
    cal_m = cal914["cal_submask"]
    ev_m = cal914["eval_submask"]
    ev_cids = pkg914["cids"][ev_m]
    ev_recs = b914["recipes"][ev_cids]
    ev_ref = b914["is_ref"][ev_cids]
    idx_138 = np.flatnonzero((ev_recs == "138574") & ev_ref)[:250]
    idx_164 = np.flatnonzero((ev_recs == "164045") & ev_ref)
    idx_ret = np.flatnonzero((ev_recs == "138574") & ev_ref)[250:370]

    seq_s1 = np.concatenate([idx_138, idx_164])
    seq_s2 = np.concatenate([idx_138, idx_164, idx_ret])
    pre_len = int(pkg914["ctx"]["pre_len"])

    def _run_seq(seq_idx: np.ndarray, use_rb: bool, use_mean: bool, cold_mult: float) -> dict[str, np.ndarray]:
        pol = RecipeBucketPolicyV2(
            enable_recipe_buckets=use_rb, robust_cal_floor=use_rb,
            enable_mean_recenter=use_mean, cold_start_floor_mult=cold_mult,
            mu_global_p4a=pkg914["ctx"]["mu_T"][pre_len : pre_len + 21],
        )
        cal_max = _h0_matrix_max(sc20[cal_m], vm20[cal_m])
        pol.seed_from_calibration(
            cal_max, b914["recipes"][pkg914["cids"][cal_m]] if use_rb else None,
            pkg914["p4a_temp_rise"][cal_m], pkg914["p4a_temp_obs"][cal_m],
        )
        sub_ev = np.flatnonzero(ev_m)[seq_idx]
        return replay_causal_v2(
            pol, cids=pkg914["cids"][sub_ev], recipes=b914["recipes"][pkg914["cids"][sub_ev]],
            sc_mat=sc20[sub_ev], val_mat=vm20[sub_ev], br_mat=bm20[sub_ev],
            fpca_ctx=pkg914["ctx"],
            pre_temp_rise=pkg914["pre_temp_rise"][sub_ev], pre_temp_obs=pkg914["pre_temp_obs"][sub_ev],
            p4a_temp_rise=pkg914["p4a_temp_rise"][sub_ev], p4a_temp_obs=pkg914["p4a_temp_obs"][sub_ev],
            max_tau_s=20,
        )

    s1_m0 = _run_seq(seq_s1, False, False, 1.0)
    s1_v2 = _run_seq(seq_s1, True, True, 2.0)
    n138 = len(idx_138)
    out["stress1_low_to_high_shock"] = {
        "n_164045": int(len(idx_164)),
        "M0_first50_fa": int(np.sum(s1_m0["alarm"][n138 : n138 + 50])),
        "M0_total_fa": int(np.sum(s1_m0["alarm"][n138:])),
        "V2_cold2x_mean_first50_fa": int(np.sum(s1_v2["alarm"][n138 : n138 + 50])),
        "V2_cold2x_mean_total_fa": int(np.sum(s1_v2["alarm"][n138:])),
    }

    s2_m0 = _run_seq(seq_s2, False, False, 1.0)
    s2_v2 = _run_seq(seq_s2, True, True, 2.0)
    n_ret_start = len(idx_138) + len(idx_164)
    out["stress2_aba_instant_restore"] = {
        "M0_thr_before": round(float(s2_m0["threshold"][n_ret_start - 1]), 3),
        "M0_thr_return_c1": round(float(s2_m0["threshold"][n_ret_start]), 3),
        "V2_thr_before": round(float(s2_v2["threshold"][n_ret_start - 1]), 3),
        "V2_thr_return_c1": round(float(s2_v2["threshold"][n_ret_start]), 3),
        "V2_return_mode": str(s2_v2["mode"][n_ret_start]),
        "V2_return_fa": int(np.sum(s2_v2["alarm"][n_ret_start:])),
    }

    # Stress 3: Weak-leak sensitivity on CU920 (158301/160071) & CU214 (165778)
    s3_res: dict[str, Any] = {}
    for m_name, rec_name in [("CU920", "158301"), ("CU920", "160071"), ("CU214", "165778")]:
        b = bundles_by_name[m_name]
        pkg = s1_pkgs[m_name]
        cal = s1_cals[m_name]
        sc_m, vm_m, bm_m = restrict_window_to_primary_20s(pkg["sc_mat"], pkg["val_mat"], pkg["br_mat"], max_tau_s=20)
        cm, em = cal["cal_submask"], cal["eval_submask"]
        cmax = _h0_matrix_max(sc_m[cm], vm_m[cm])
        pl = int(pkg["ctx"]["pre_len"])
        pol0 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
        pol0.seed_from_calibration(cmax, None)
        o0 = replay_causal_v2(pol0, cids=pkg["cids"][em], recipes=b["recipes"][pkg["cids"][em]], sc_mat=sc_m[em], val_mat=vm_m[em], br_mat=bm_m[em])
        pol2 = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=True, mu_global_p4a=pkg["ctx"]["mu_T"][pl : pl + 21])
        pol2.seed_from_calibration(cmax, b["recipes"][pkg["cids"][cm]], pkg["p4a_temp_rise"][cm], pkg["p4a_temp_obs"][cm])
        o2 = replay_causal_v2(
            pol2, cids=pkg["cids"][em], recipes=b["recipes"][pkg["cids"][em]],
            sc_mat=sc_m[em], val_mat=vm_m[em], br_mat=bm_m[em],
            fpca_ctx=pkg["ctx"], pre_temp_rise=pkg["pre_temp_rise"][em], pre_temp_obs=pkg["pre_temp_obs"][em],
            p4a_temp_rise=pkg["p4a_temp_rise"][em], p4a_temp_obs=pkg["p4a_temp_obs"][em],
        )
        rm = (b["recipes"][pkg["cids"][em]] == rec_name) & b["is_ref"][pkg["cids"][em]] & o2["scorable"]
        t0_arr, t2_arr = o0["threshold"][rm], o2["threshold"][rm]
        s3_res[f"{m_name}_{rec_name}"] = {
            "S1_thr_med": round(float(np.nanmedian(t0_arr)), 3),
            "V2_thr_med": round(float(np.nanmedian(t2_arr)), 3),
            "S1_detect_pct": {f"score_{s}": round(100.0 * float(np.mean(s > t0_arr)), 1) for s in (3.0, 5.0, 10.0)},
            "V2_detect_pct": {f"score_{s}": round(100.0 * float(np.mean(s > t2_arr)), 1) for s in (3.0, 5.0, 10.0)},
        }
    out["stress3_weak_leak_sensitivity"] = s3_res

    # Stress 4: Post-switch 5 consecutive leaks anti-masking on CU920 new recipe 163525 (with mean recentering ON!)
    b920 = bundles_by_name["CU920"]
    pkg920 = s1_pkgs["CU920"]
    cal920 = s1_cals["CU920"]
    sc_9, vm_9, bm_9 = restrict_window_to_primary_20s(pkg920["sc_mat"], pkg920["val_mat"], pkg920["br_mat"], max_tau_s=20)
    cm9, em9 = cal920["cal_submask"], cal920["eval_submask"]
    pl9 = int(pkg920["ctx"]["pre_len"])
    pol4 = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=True, mu_global_p4a=pkg920["ctx"]["mu_T"][pl9 : pl9 + 21])
    pol4.seed_from_calibration(
        _h0_matrix_max(sc_9[cm9], vm_9[cm9]), b920["recipes"][pkg920["cids"][cm9]],
        pkg920["p4a_temp_rise"][cm9], pkg920["p4a_temp_obs"][cm9],
    )
    ev9_idx = np.flatnonzero(em9)
    idx_163 = ev9_idx[b920["recipes"][pkg920["cids"][ev9_idx]] == "163525"][:40]
    sc_inj = sc_9[idx_163].copy()
    vm_inj = vm_9[idx_163].copy()
    bm_inj = bm_9[idx_163].copy()
    p4a_inj = pkg920["p4a_temp_rise"][idx_163].copy()
    # Inject 5 consecutive real-strength leaks (+25C warming, score=35) at cycles 5..9
    sc_inj[5:10, 10:21] = 35.0
    vm_inj[5:10, 10:21] = True
    p4a_inj[5:10, 10:21] += 25.0
    o4 = replay_causal_v2(
        pol4, cids=pkg920["cids"][idx_163], recipes=b920["recipes"][pkg920["cids"][idx_163]],
        sc_mat=sc_inj, val_mat=vm_inj, br_mat=bm_inj,
        fpca_ctx=pkg920["ctx"], pre_temp_rise=pkg920["pre_temp_rise"][idx_163], pre_temp_obs=pkg920["pre_temp_obs"][idx_163],
        p4a_temp_rise=p4a_inj, p4a_temp_obs=pkg920["p4a_temp_obs"][idx_163],
    )
    b163 = pol4.buckets["163525"]
    out["stress4_anti_masking_mean_and_bucket"] = {
        "injected_5_hit": int(np.sum(o4["alarm"][5:10])),
        "quarantined_n": int(b163.quarantined_n),
        "max_admitted_score": round(float(max(b163.clean_scores)), 3) if b163.clean_scores else None,
        "mean_n_cycles_admitted": int(b163.mean_n_cycles),
        "passed": bool(int(np.sum(o4["alarm"][5:10])) == 5 and b163.quarantined_n >= 5 and max(b163.clean_scores) < 5.0),
    }
    return out


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs, _ = b02_run.load_snapshot_configs(B02_DIR / "snapshot")
    core_cfg = cfgs["joint_core.yaml"]
    v5_cfg = cfgs["h_timely_v5.yaml"]
    fpca_cfg = load_joint_config(FPCA_CFG_PATH)
    seg_b = bm.load_existing_seg_b_detector()

    all_bundles: list[tuple[str, dict[str, Any]]] = []
    for mc in ra.LEGACY_MACHINES:
        all_bundles.append(("legacy_3", ra.load_legacy_bundle(mc, core_cfg)))
    for mc in bm.MACHINE_CONFIGS:
        all_bundles.append(("new_5_multi_recipe", bm.load_machine_bundle(mc, core_cfg)))

    rows_all: list[dict[str, Any]] = []
    refit_logs_all: dict[str, dict[str, Any]] = {}
    bundles_by_name: dict[str, dict[str, Any]] = {}
    s1_pkgs: dict[str, dict[str, Any]] = {}
    s1_cals: dict[str, dict[str, Any]] = {}
    equiv_verified = False

    for fold_id, (cohort, b) in enumerate(all_bundles, start=1):
        m = b["machine"]
        bundles_by_name[m] = b
        tel = b["tel"]
        days = tel.days
        fit_end = int(b["mcfg"]["fit_end_day"])
        cal_end = int(b["mcfg"]["cal_end_day"])
        anon = f"R2M{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
        LOGGER.info("=== B03-R2 Machine %d/8: %s (%s) ===", fold_id, m, cohort)

        # 0. Frozen M0_frozen_H0 (exact 12/19 [450,800] anchor + 0..30s)
        with bm.bind_exhaust_detector(None):
            fit_m0, _, post_m0, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            pkg0 = fit_and_score_with_curves(blind_tel, anon, fold_id, fit_m0, post_m0, core_cfg, v5_cfg, fpca_cfg)
            pmax0 = _h0_matrix_max(pkg0["sc_mat"], pkg0["val_mat"])
            cs0 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, pkg0["cids"], pmax0,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            ev0 = cs0["eval_submask"]
            ec0 = pkg0["cids"][ev0]
            pol0 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
            pol0.seed_from_calibration(pmax0[cs0["cal_submask"]], None)
            o0 = replay_causal_v2(
                pol0, cids=ec0, recipes=b["recipes"][ec0],
                sc_mat=pkg0["sc_mat"][ev0], val_mat=pkg0["val_mat"][ev0], br_mat=pkg0["br_mat"][ev0],
                max_tau_s=30,
            )
            r0, m0_taus = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="M0_frozen_H0", bundle=b,
                eval_cids=ec0, out=o0, anch_eval=pkg0["anch"][ev0],
            )
            m0_fa = int(r0["ref_fa"])
            rows_all.append(r0)

        # 1..8. SegB + Fit Head Gate + Strict [0, 20s] Primary Window
        with bm.bind_exhaust_detector(seg_b):
            fit_sb, _, post_sb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            fit_clean, excl_head = apply_fit_head_integrity_gate(
                fit_sb, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg, min_fit_t0_s=450
            )
            if excl_head:
                LOGGER.info("  [%s] Fit head-integrity gate excluded truncated cycles: %s", m, excl_head)

            pkg1 = fit_and_score_with_curves(blind_tel, anon, fold_id, fit_clean, post_sb, core_cfg, v5_cfg, fpca_cfg)
            if not equiv_verified:
                md = verify_single_cycle_equivalence(pkg1, n_check=60)
                LOGGER.info("  Verified single-cycle FPCA equivalence on %s: max_diff=%.3e <= 1e-10", m, md)
                equiv_verified = True

            sc20, vm20, bm20 = restrict_window_to_primary_20s(pkg1["sc_mat"], pkg1["val_mat"], pkg1["br_mat"], max_tau_s=20)
            pmax1 = _h0_matrix_max(sc20, vm20)
            cs1 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, pkg1["cids"], pmax1,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            cal1 = cs1["cal_submask"]
            ev1 = cs1["eval_submask"]
            ec1 = pkg1["cids"][ev1]
            anch1 = pkg1["anch"][ev1]
            s1_pkgs[m] = pkg1
            s1_cals[m] = cs1
            pre_len = int(pkg1["ctx"]["pre_len"])

            # S1_CleanChassis (no recipe buckets, no mean recenter, no refit)
            pol_s1 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
            pol_s1.seed_from_calibration(pmax1[cal1], None)
            o_s1 = replay_causal_v2(
                pol_s1, cids=ec1, recipes=b["recipes"][ec1],
                sc_mat=sc20[ev1], val_mat=vm20[ev1], br_mat=bm20[ev1], max_tau_s=20,
            )
            r_s1, _ = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="S1_CleanChassis", bundle=b,
                eval_cids=ec1, out=o_s1, anch_eval=anch1,
                m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa,
            )
            rows_all.append(r_s1)

            # S2a_RecipeBucket (no mean recenter)
            pol_s2a = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=False)
            pol_s2a.seed_from_calibration(pmax1[cal1], b["recipes"][pkg1["cids"][cal1]])
            o_s2a = replay_causal_v2(
                pol_s2a, cids=ec1, recipes=b["recipes"][ec1],
                sc_mat=sc20[ev1], val_mat=vm20[ev1], br_mat=bm20[ev1], max_tau_s=20,
            )
            r_s2a, _ = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="S2a_RecipeBucket", bundle=b,
                eval_cids=ec1, out=o_s2a, anch_eval=anch1,
                m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa,
            )
            rows_all.append(r_s2a)

            # S2b_RecipeMeanRecenter (S2a + bounded causal shrinkage per-recipe mean recentering)
            pol_s2b = RecipeBucketPolicyV2(
                enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=True,
                mu_global_p4a=pkg1["ctx"]["mu_T"][pre_len : pre_len + 21],
            )
            pol_s2b.seed_from_calibration(
                pmax1[cal1], b["recipes"][pkg1["cids"][cal1]],
                pkg1["p4a_temp_rise"][cal1], pkg1["p4a_temp_obs"][cal1],
            )
            o_s2b = replay_causal_v2(
                pol_s2b, cids=ec1, recipes=b["recipes"][ec1],
                sc_mat=sc20[ev1], val_mat=vm20[ev1], br_mat=bm20[ev1],
                fpca_ctx=pkg1["ctx"],
                pre_temp_rise=pkg1["pre_temp_rise"][ev1], pre_temp_obs=pkg1["pre_temp_obs"][ev1],
                p4a_temp_rise=pkg1["p4a_temp_rise"][ev1], p4a_temp_obs=pkg1["p4a_temp_obs"][ev1],
                max_tau_s=20,
            )
            r_s2b, _ = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="S2b_RecipeMeanRecenter", bundle=b,
                eval_cids=ec1, out=o_s2b, anch_eval=anch1,
                m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa,
            )
            rows_all.append(r_s2b)

            # S3 & S4: Pure Drift-Only Trigger + 7d Cal + Shadow Anti-Collapse Gate
            refit_logs_all[m] = {}
            drift_specs = [
                ("S3a_DriftShadow_NoMean", False, False, None),
                ("S3b_DriftShadow_WithMean", True, False, None),
                ("S4a_Full_RF2p0C", True, True, 2.0),
                ("S4b_Full_RF2p5C", True, True, 2.5),
                ("S4c_NoMean_RF2p5C", False, True, 2.5),
            ]
            for arm_name, use_mean, cg, rf in drift_specs:
                o_d, r_st, r_lg = run_drift_shadow_arm(
                    bundle=b, fold_id=fold_id, core_cfg=core_cfg, v5_cfg=v5_cfg, fpca_cfg=fpca_cfg,
                    seg_b=seg_b, init_pkg=pkg1, cal_submask=cal1, eval_submask=ev1,
                    enable_mean_recenter=use_mean, cool_guard=cg, rise_floor_c=rf,
                )
                r_d, _ = summarize_v2_metrics(
                    machine=m, cohort=cohort, arm=arm_name, bundle=b,
                    eval_cids=ec1, out=o_d, anch_eval=anch1,
                    m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa, refit_stats=r_st,
                )
                rows_all.append(r_d)
                refit_logs_all[m][arm_name] = r_lg

                # Save per-cycle traces for S4b on CU421, CU920, CU214 for plotting
                if arm_name == "S4b_Full_RF2p5C" and m in ("CU421", "CU920", "CU214"):
                    pd.DataFrame({
                        "cycle_idx": ec1,
                        "day": days[ec1],
                        "recipe": b["recipes"][ec1],
                        "is_ref": b["is_ref"][ec1],
                        "is_leak": b["is_leak"][ec1],
                        "s4b_score": o_d["max_score"],
                        "s4b_thr": o_d["threshold"],
                        "s4b_alarm": o_d["alarm"],
                        "s2b_thr": o_s2b["threshold"],
                        "s1_thr": o_s1["threshold"],
                    }).to_csv(OUT_DIR / f"{m}_v2_trace.csv", index=False)

    df_out = pd.DataFrame(rows_all)
    df_out.to_csv(OUT_DIR / "b03_v2_8machine_ablation.csv", index=False)
    (OUT_DIR / "b03_v2_refit_logs.json").write_text(json.dumps(refit_logs_all, indent=2, ensure_ascii=False), encoding="utf-8")

    # Run all 4 stress tests on B03-R2
    LOGGER.info("=== Running B03-R2 4 Counterfactual Stress Tests ===")
    stress_v2 = run_v2_stress_tests(bundles_by_name, s1_pkgs, s1_cals)
    (OUT_DIR / "b03_v2_stress_tests.json").write_text(json.dumps(stress_v2, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print compact summary to stdout
    print("\n================ B03-R2 8-MACHINE ABLATION SUMMARY ================")
    for arm in df_out["arm"].unique():
        sub = df_out[df_out["arm"] == arm]
        leg = sub[sub["cohort"] == "legacy_3"]
        nw = sub[sub["cohort"] == "new_5_multi_recipe"]
        leg_fa = {r.machine: int(r.ref_fa) for r in leg.itertuples()}
        nw_str = " | ".join(f"{r.machine}:{r.ref_fa_per_1000:.2f}({int(r.ref_fa)})" for r in nw.itertuples())
        leg_pass = (leg_fa["CU109"] <= 2 and leg_fa["CU119"] <= 1 and leg_fa["CU308"] == 0)
        n_pass5 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        tot_refits = int(sub["refit_promoted"].sum())
        tot_rej = int(sub["refit_rejected_shadow"].sum())
        print(
            f"{arm:26s} | Leg={leg_fa} (0-reg:{'PASS' if leg_pass else 'FAIL'}) "
            f"| New5(sum={int(nw['ref_fa'].sum()):3d}): {nw_str} | <=5pm:{n_pass5}/8 | refit(ok/rej)={tot_refits}/{tot_rej}"
        )
    print("\nStress tests:", json.dumps(stress_v2, indent=2, ensure_ascii=False))
    LOGGER.info("B03-R2 finished in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
