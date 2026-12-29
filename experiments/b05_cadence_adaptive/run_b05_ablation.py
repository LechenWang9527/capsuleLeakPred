"""B05 8-Machine Development Single-Factor Ablation & Stress-Test Engine.

Strictly operates ONLY on the 8 development machines:
  - Legacy 3 stable machines: CU109, CU119, CU308 (20 historical events)
  - New 5 multi-recipe machines: CU914, CU920, CU214, CU421, CU511 (7 non-pinhole events)

NEVER touches B04 machines (CU512, CU809, CU215, CU107) or sealed CU410 during design/ablation.
Outputs all results cleanly under experiments/b05_cadence_adaptive/results/.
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
B03_V2_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v2"
B03_V1_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1"
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"
OUT_DIR = EXP_DIR / "results"

for p in (str(EXP_DIR), str(B03_V2_DIR), str(B03_V1_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
import run_benchmark as bm  # noqa: E402
import run_regression_and_ablation as ra  # noqa: E402
from policy_v2 import (  # noqa: E402
    RecipeBucketPolicyV2,
    apply_fit_head_integrity_gate,
    evaluate_shadow_promotion_gate,
    should_trigger_drift_refit,
    summarize_v2_metrics,
)
from core_b05 import (  # noqa: E402
    B05Config,
    BranchNormalizer,
    CausalThermalProfileTracker,
    cadence_to_phase_tolerance_s,
    compute_causal_phys_allow_curve,
    compute_local_deviation_curve,
    compute_refit_day_windows,
    estimate_temp_cadence_s,
    extract_extended_p4a_traces,
)
from capsule_leak_pred.evaluation.h_timely_v5 import _h0_matrix_max  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v3 import split_telemetry_and_labels_v3  # noqa: E402

LOGGER = logging.getLogger("b05_ablation")
SECONDS_PER_DAY = 86400


def _score_cal_and_build_state(
    *,
    fit_traces: dict[str, np.ndarray],
    fit_recipes: np.ndarray,
    cal_traces: dict[str, np.ndarray],
    cal_recipes: np.ndarray,
    cal_smat: np.ndarray,
    cal_vmat: np.ndarray,
    cal_bmat: np.ndarray,
    cfg: B05Config,
    phase_shift_s: int,
) -> tuple[CausalThermalProfileTracker, BranchNormalizer, RecipeBucketPolicyV2, np.ndarray]:
    """Strictly causal Fit -> Cal seeding without peeking at Eval.

    1. Seed thermal profile tracker on Fit cycles only.
    2. Walk Cal cycles strictly causally to collect out-of-sample (fpca_max, loc_max).
    3. Fit BranchNormalizer on Cal (fpca_max, loc_max).
    4. Compute unified fused Cal cycle max scores and seed RecipeBucketPolicyV2.
    """
    tracker = CausalThermalProfileTracker(cfg, phase_shift_s=phase_shift_s)
    tracker.seed_from_fit(fit_traces["rise"], fit_traces["post_len"], fit_recipes)

    n_cal = len(cal_recipes)
    fpca_max = _h0_matrix_max(cal_smat, cal_vmat)
    loc_max = np.full(n_cal, np.nan, dtype=np.float64)
    cal_z_list: list[tuple[np.ndarray | None, np.ndarray | None, int]] = []

    for i in range(n_cal):
        rec = str(cal_recipes[i])
        prof = tracker.get_profile(rec)
        t_eff = int(prof["t_eff"])
        if cfg.enable_local_profile:
            zl, zv = compute_local_deviation_curve(
                cal_traces["rise"][i], cal_traces["valid"][i], prof, t_eff=t_eff
            )
            fin = zl[zv & np.isfinite(zl)]
            if fin.size > 0:
                loc_max[i] = float(np.max(fin))
            cal_z_list.append((zl, zv, t_eff))
        else:
            cal_z_list.append((None, None, int(cfg.base_max_tau_s)))
        tracker.admit_clean_cycle(cal_traces["rise"][i], int(cal_traces["post_len"][i]), rec)

    normalizer = BranchNormalizer.fit_from_cal(fpca_max, loc_max)
    fused_cal_max = np.full(n_cal, np.nan, dtype=np.float64)
    for i in range(n_cal):
        zl, zv, t_eff = cal_z_list[i]
        u_sc, u_vm, _ = normalizer.fuse_cycle_curve(
            cal_smat[i],
            cal_vmat[i],
            cal_bmat[i],
            zl,
            zv,
            t_eff=t_eff,
            enable_local=cfg.enable_local_profile,
            local_weight=cfg.local_score_weight,
        )
        fin = u_sc[u_vm & np.isfinite(u_sc)]
        if fin.size > 0:
            fused_cal_max[i] = float(np.max(fin))

    pol = RecipeBucketPolicyV2(
        enable_recipe_buckets=True,
        robust_cal_floor=True,
        enable_mean_recenter=False,
    )
    pol.seed_from_calibration(fused_cal_max, cal_recipes)
    return tracker, normalizer, pol, fused_cal_max


def run_b05_arm_on_bundle(
    *,
    bundle: dict[str, Any],
    fold_id: int,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
    seg_b: Any,
    fit_cids: np.ndarray,
    fit_anch: np.ndarray,
    post_cids: np.ndarray,
    post_anch: np.ndarray,
    post_smat: np.ndarray,
    post_vmat: np.ndarray,
    post_bmat: np.ndarray,
    cal_submask: np.ndarray,
    eval_submask: np.ndarray,
    cfg: B05Config,
    legacy_guard_mode: bool = False,
    enable_refit: bool = True,
    qc_delay_days: int = 3,
    w_train_days: int = 14,
    cal_pool_days: int = 7,
    pre_traces: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    """Run one causal B05 arm on a single machine bundle with optional delayed drift refit."""
    tel = bundle["tel"]
    days = tel.days
    cal_end = int(bundle["mcfg"]["cal_end_day"])
    fit_end = int(bundle["mcfg"]["fit_end_day"])
    anon = f"B05F{fold_id}_TGT"
    blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
    seconds = len(blind_tel.pressure)

    # Automatic cadence estimation strictly from Fit period temperature series
    fit_end_sec = min(seconds, int(fit_end) * SECONDS_PER_DAY)
    cadence_s = estimate_temp_cadence_s(tel.temp[:fit_end_sec])
    auto_shift_s = cadence_to_phase_tolerance_s(cadence_s)
    phase_shift_s = (
        int(cfg.phase_shift_override_s)
        if cfg.phase_shift_override_s is not None
        else (auto_shift_s if cfg.enable_phase_tolerance else 0)
    )

    cal_cids = post_cids[cal_submask]
    cal_anch = post_anch[cal_submask]
    eval_cids = post_cids[eval_submask]
    eval_anch = post_anch[eval_submask].copy()
    eval_days = days[eval_cids]

    if pre_traces is not None:
        fit_traces = pre_traces["fit"]
        cal_traces = pre_traces["cal"]
        eval_traces = pre_traces["eval"]
    else:
        fit_traces = extract_extended_p4a_traces(
            tel.temp, tel.pressure, tel.starts, fit_anch, fit_cids
        )
        cal_traces = extract_extended_p4a_traces(
            tel.temp, tel.pressure, tel.starts, cal_anch, cal_cids
        )
        eval_traces = extract_extended_p4a_traces(
            tel.temp, tel.pressure, tel.starts, eval_anch, eval_cids
        )

    tracker, normalizer, pol, _ = _score_cal_and_build_state(
        fit_traces=fit_traces,
        fit_recipes=bundle["recipes"][fit_cids],
        cal_traces=cal_traces,
        cal_recipes=bundle["recipes"][cal_cids],
        cal_smat=post_smat[cal_submask],
        cal_vmat=post_vmat[cal_submask],
        cal_bmat=post_bmat[cal_submask],
        cfg=cfg,
        phase_shift_s=phase_shift_s,
    )

    cur_sc = post_smat[eval_submask].copy()
    cur_vm = post_vmat[eval_submask].copy()
    cur_bm = post_bmat[eval_submask].copy()

    # Legacy physical mask strictly for A0 exact B03-R2 reproduction
    if legacy_guard_mode:
        rise20_ev, predrop_ev = bm.compute_cycle_phys_features(tel.temp, eval_anch)
        legacy_allow = ra.make_phys_allow_mask(
            rise20_ev,
            predrop_ev,
            cool_guard=cfg.cool_guard,
            rise_floor_c=cfg.abs_rise_floor_c if cfg.abs_rise_floor_c > 0 else None,
        )
    else:
        legacy_allow = None

    n_ev = len(eval_cids)
    scorable = np.zeros(n_ev, dtype=bool)
    max_score = np.full(n_ev, np.nan, dtype=np.float64)
    thresholds = np.full(n_ev, np.nan, dtype=np.float64)
    alarms = np.zeros(n_ev, dtype=bool)
    raw_stat_alarms = np.zeros(n_ev, dtype=bool)
    first_tau = np.full(n_ev, np.nan, dtype=np.float64)
    first_branch = np.full(n_ev, "", dtype=object)
    modes = np.full(n_ev, "", dtype=object)
    t_eff_arr = np.full(n_ev, int(cfg.base_max_tau_s), dtype=np.int64)

    cid_to_pos = {int(c): idx for idx, c in enumerate(eval_cids)}
    eval_cid_mask = np.isin(np.arange(len(days)), eval_cids)
    is_ref_ev = bundle["is_ref"][eval_cids]

    last_attempt_day = cal_end
    refit_stats: dict[str, Any] = {
        "triggered": 0,
        "promoted": 0,
        "rejected": 0,
        "cadence_s": round(cadence_s, 2),
        "phase_shift_s": int(phase_shift_s),
    }
    refit_logs: list[dict[str, Any]] = []

    clean_global = bundle["is_ref"]
    clean_day_counts: dict[int, int] = {}
    for dv in np.unique(days[clean_global]):
        clean_day_counts[int(dv)] = int(np.sum(clean_global & (days == dv)))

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
        if enable_refit:
            qc_cutoff = int(d) - int(qc_delay_days)
            recent_mask = (eval_days >= (qc_cutoff - 3)) & (eval_days < qc_cutoff) & is_ref_ev & scorable
            rec_sc_n = int(np.sum(recent_mask))
            rec_raw_fa = int(np.sum(recent_mask & raw_stat_alarms))
            rec_scores = max_score[recent_mask]

            trig, trig_rsn = should_trigger_drift_refit(
                day=int(d),
                last_attempt_day=last_attempt_day,
                recent_qc_ref_scorable=rec_sc_n,
                recent_qc_ref_fa=rec_raw_fa,
                recent_qc_ref_scores=rec_scores,
                init_cal_p95=pol.init_cal_p95,
                min_recent_fa=5,
                fa_rate_trigger_per_1000=15.0,
            )
            win = (
                compute_refit_day_windows(
                    qc_cutoff,
                    w_train_days=w_train_days,
                    cal_pool_days=cal_pool_days,
                    shadow_days=2,
                    min_fit_days=4,
                    min_cal_days=3,
                    min_cal_cycles=240,
                    clean_day_counts=clean_day_counts,
                )
                if trig
                else None
            )
            if trig and win is not None:
                last_attempt_day = int(d)
                refit_stats["triggered"] += 1
                try:
                    fit_lo, fit_hi = win["fit_lo"], win["fit_hi"]
                    cal_lo, cal_hi = win["cal_lo"], win["cal_hi"]
                    sh_lo, sh_hi = win["sh_lo"], win["sh_hi"]

                    new_fit_m = _exclude_straddling(clean_global & (days >= fit_lo) & (days < fit_hi), fit_hi)
                    new_fit_m, _ = apply_fit_head_integrity_gate(
                        new_fit_m, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg
                    )
                    new_cal_m = _exclude_straddling(clean_global & (days >= cal_lo) & (days < cal_hi), cal_hi)
                    sh_m = clean_global & (days >= sh_lo) & (days < sh_hi)

                    if int(np.sum(new_fit_m)) >= 180 and int(np.sum(new_cal_m)) >= 205:
                        rem_m = new_fit_m | new_cal_m | sh_m | ((days >= d) & eval_cid_mask)
                        _, r_cids, r_anch, r_smat, r_vmat, r_bmat = bm.score_cycles_with_fit(
                            blind_tel, anon, fold_id, new_fit_m, rem_m, core_cfg, v5_cfg
                        )
                        is_nf = np.isin(r_cids, np.flatnonzero(new_fit_m))
                        is_nc = np.isin(r_cids, np.flatnonzero(new_cal_m))
                        is_sh = np.isin(r_cids, np.flatnonzero(sh_m))

                        nf_traces = extract_extended_p4a_traces(
                            tel.temp, tel.pressure, tel.starts, r_anch[is_nf], r_cids[is_nf]
                        )
                        nc_traces = extract_extended_p4a_traces(
                            tel.temp, tel.pressure, tel.starts, r_anch[is_nc], r_cids[is_nc]
                        )
                        sh_traces = extract_extended_p4a_traces(
                            tel.temp, tel.pressure, tel.starts, r_anch[is_sh], r_cids[is_sh]
                        )

                        cand_tr, cand_norm, cand_pol, cand_cal_max = _score_cal_and_build_state(
                            fit_traces=nf_traces,
                            fit_recipes=bundle["recipes"][r_cids[is_nf]],
                            cal_traces=nc_traces,
                            cal_recipes=bundle["recipes"][r_cids[is_nc]],
                            cal_smat=r_smat[is_nc],
                            cal_vmat=r_vmat[is_nc],
                            cal_bmat=r_bmat[is_nc],
                            cfg=cfg,
                            phase_shift_s=phase_shift_s,
                        )
                        nc_fin = np.isfinite(cand_cal_max)
                        if int(np.sum(nc_fin)) >= 199:
                            # Shadow dry-run comparing unblindfolded RAW statistical FA reduction
                            sh_cids = r_cids[is_sh]
                            sh_smat = r_smat[is_sh]
                            sh_vmat = r_vmat[is_sh]
                            sh_bmat = r_bmat[is_sh]
                            sh_pol = RecipeBucketPolicyV2(
                                enable_recipe_buckets=True,
                                robust_cal_floor=True,
                                enable_mean_recenter=False,
                            )
                            sh_pol.seed_from_calibration(
                                cand_cal_max[nc_fin], bundle["recipes"][r_cids[is_nc][nc_fin]]
                            )
                            # Clone tracker lightly via refitting on nf+nc for pure shadow check
                            sh_raw_fa = 0
                            sh_sc_scores: list[float] = []
                            for j in range(len(sh_cids)):
                                srec = str(bundle["recipes"][sh_cids[j]])
                                sthr, _, _ = sh_pol.get_threshold(srec)
                                sprof = cand_tr.get_profile(srec)
                                steff = int(sprof["t_eff"])
                                if cfg.enable_local_profile:
                                    szl, szv = compute_local_deviation_curve(
                                        sh_traces["rise"][j], sh_traces["valid"][j], sprof, t_eff=steff
                                    )
                                else:
                                    szl, szv = None, None
                                usc, uvm, _ = cand_norm.fuse_cycle_curve(
                                    sh_smat[j],
                                    sh_vmat[j],
                                    sh_bmat[j],
                                    szl,
                                    szv,
                                    t_eff=steff,
                                    enable_local=cfg.enable_local_profile,
                                    local_weight=cfg.local_score_weight,
                                )
                                sfin = usc[uvm & np.isfinite(usc)]
                                if sfin.size == 0:
                                    sh_pol.update_after_cycle(
                                        recipe_id=srec, cycle_score=float("nan"), scorable=False, alarm=False
                                    )
                                    continue
                                sms = float(np.max(sfin))
                                sh_sc_scores.append(sms)
                                sraw_al = bool(math.isfinite(sthr) and np.any(uvm & np.isfinite(usc) & (usc > sthr)))
                                if sraw_al:
                                    sh_raw_fa += 1
                                sh_pol.update_after_cycle(
                                    recipe_id=srec, cycle_score=sms, scorable=True, alarm=sraw_al
                                )

                            chal_sh_med = float(np.median(sh_sc_scores)) if sh_sc_scores else float("nan")
                            champ_sh_mask = np.isin(eval_cids, sh_cids) & is_ref_ev & scorable
                            champ_sh_raw_fa = int(np.sum(champ_sh_mask & raw_stat_alarms))
                            champ_sh_n = int(np.sum(champ_sh_mask))
                            champ_sh_med = float(np.median(max_score[champ_sh_mask])) if champ_sh_n else float("nan")

                            promote, gate_rsn = evaluate_shadow_promotion_gate(
                                champion_recent_fa=champ_sh_raw_fa,
                                champion_recent_n=champ_sh_n,
                                challenger_cal_scores=cand_cal_max[nc_fin],
                                challenger_floor=cand_pol.machine_floor_h0,
                                challenger_shadow_fa=sh_raw_fa,
                                champion_shadow_med=champ_sh_med,
                                challenger_shadow_med=chal_sh_med,
                                trigger_reason=trig_rsn,
                                min_champ_fa_to_replace=4,
                            )
                            # Cross-recipe floor-collapse protection: do not allow a refit
                            # calibrated ONLY on older recipes to slash machine_floor_h0 < 35%
                            # while the machine has already switched to an unseen recipe.
                            day_pos = np.flatnonzero(eval_days == d)
                            cur_day_rec = (
                                str(bundle["recipes"][int(eval_cids[day_pos[0]])])
                                if day_pos.size > 0
                                else ""
                            )
                            cal_rec_set = set(str(x) for x in bundle["recipes"][r_cids[is_nc][nc_fin]].tolist())
                            if (
                                promote
                                and cur_day_rec
                                and (cur_day_rec not in cal_rec_set)
                                and math.isfinite(pol.machine_floor_h0)
                                and float(cand_pol.machine_floor_h0) < 0.35 * float(pol.machine_floor_h0)
                            ):
                                promote = False
                                gate_rsn = (
                                    f"reject:unseen_cur_recipe_floor_drop("
                                    f"rec={cur_day_rec},floor={pol.machine_floor_h0:.2f}->{cand_pol.machine_floor_h0:.2f})"
                                )
                            refit_logs.append(
                                {
                                    "day": int(d),
                                    "trigger": trig_rsn,
                                    "window": f"fit[{fit_lo},{fit_hi})_cal[{cal_lo},{cal_hi})_sh[{sh_lo},{sh_hi})",
                                    "fit_n": int(np.sum(new_fit_m)),
                                    "cal_n": int(np.sum(nc_fin)),
                                    "champ_sh_raw_fa": champ_sh_raw_fa,
                                    "chal_sh_raw_fa": sh_raw_fa,
                                    "new_floor": round(float(cand_pol.machine_floor_h0), 3),
                                    "decision": gate_rsn,
                                    "promoted": bool(promote),
                                }
                            )
                            if promote:
                                refit_stats["promoted"] += 1
                                # Preserve already-accumulated thermal profiles for recipes unseen in old refit window
                                for rk_old, pool_old in tracker.recipe_pools.items():
                                    if rk_old not in cand_tr.recipe_pools and pool_old.total_admitted > 0:
                                        cand_tr.recipe_pools[rk_old] = pool_old
                                cand_tr._profile_cache.clear()
                                pol = cand_pol
                                tracker = cand_tr
                                normalizer = cand_norm
                                for j, rc_id in enumerate(r_cids):
                                    pos = cid_to_pos.get(int(rc_id))
                                    if pos is not None and days[int(rc_id)] >= d:
                                        cur_sc[pos] = r_smat[j]
                                        cur_vm[pos] = r_vmat[j]
                                        cur_bm[pos] = r_bmat[j]
                            else:
                                refit_stats["rejected"] += 1
                        else:
                            refit_stats["rejected"] += 1
                    else:
                        refit_stats["rejected"] += 1
                except Exception as exc:
                    refit_stats["rejected"] += 1
                    refit_logs.append({"day": int(d), "trigger": trig_rsn, "promoted": False, "decision": f"error:{exc}"})

        # Strictly causal daily evaluation loop
        for pos in np.flatnonzero(eval_days == d):
            cid = int(eval_cids[pos])
            rec = str(bundle["recipes"][cid])
            thr, mode, _ = pol.get_threshold(rec)
            thresholds[pos] = thr
            modes[pos] = mode

            prof = tracker.get_profile(rec)
            t_eff = int(prof["t_eff"])
            t_eff_arr[pos] = t_eff

            if cfg.enable_local_profile:
                z_loc, z_val = compute_local_deviation_curve(
                    eval_traces["rise"][pos], eval_traces["valid"][pos], prof, t_eff=t_eff
                )
            else:
                z_loc, z_val = None, None

            u_sc, u_vm, u_bm = normalizer.fuse_cycle_curve(
                cur_sc[pos],
                cur_vm[pos],
                cur_bm[pos],
                z_loc,
                z_val,
                t_eff=t_eff,
                enable_local=cfg.enable_local_profile,
                local_weight=cfg.local_score_weight,
            )
            fin = u_sc[u_vm & np.isfinite(u_sc)]
            if fin.size == 0:
                pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
                continue

            scorable[pos] = True
            ms = float(np.max(fin))
            max_score[pos] = ms
            raw_exceed = u_vm & np.isfinite(u_sc) & (u_sc > thr) if math.isfinite(thr) else np.zeros_like(u_vm)
            raw_hits = np.flatnonzero(raw_exceed)
            raw_al = raw_hits.size > 0
            raw_stat_alarms[pos] = raw_al

            if legacy_guard_mode:
                assert legacy_allow is not None
                al = bool(raw_al and bool(legacy_allow[pos]))
                if al:
                    th = int(raw_hits[0])
                    first_tau[pos] = float(th)
                    first_branch[pos] = str(u_bm[th])
            else:
                phys_ok = compute_causal_phys_allow_curve(
                    eval_traces["rise"][pos],
                    eval_traces["valid"][pos],
                    float(eval_traces["predrop"][pos]),
                    prof,
                    cfg,
                    t_eff=t_eff,
                )
                both_hits = np.flatnonzero(raw_exceed & phys_ok)
                al = both_hits.size > 0
                if al:
                    th = int(both_hits[0])
                    first_tau[pos] = float(th)
                    first_branch[pos] = str(u_bm[th])

            alarms[pos] = al
            pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)
            if not al:
                tracker.admit_clean_cycle(eval_traces["rise"][pos], int(eval_traces["post_len"][pos]), rec)

    out = {
        "cycle_idx": eval_cids,
        "scorable": scorable,
        "max_score": max_score,
        "threshold": thresholds,
        "alarm": alarms,
        "raw_stat_alarm": raw_stat_alarms,
        "first_tau": first_tau,
        "first_branch": first_branch,
        "mode": modes,
        "t_eff": t_eff_arr,
    }
    return out, refit_stats, refit_logs


def build_ablation_arms() -> list[tuple[str, B05Config, bool]]:
    """Single-factor ablation ladder (arm_name, B05Config, legacy_guard_mode)."""
    return [
        (
            "B05_A0_Base_S4b",
            B05Config(
                enable_aligned_guard=False,
                enable_adaptive_window=False,
                enable_local_profile=False,
                enable_phase_tolerance=False,
                cool_guard=True,
                abs_rise_floor_c=2.5,
            ),
            True,
        ),
        (
            "B05_A1_AlignedGuard",
            B05Config(
                enable_aligned_guard=True,
                enable_adaptive_window=False,
                enable_local_profile=False,
                enable_phase_tolerance=False,
                cool_guard=True,
                abs_rise_floor_c=2.5,
                excess_rise_floor_c=2.0,
            ),
            False,
        ),
        (
            "B05_A2_Aligned_PhaseTol",
            B05Config(
                enable_aligned_guard=True,
                enable_adaptive_window=False,
                enable_local_profile=False,
                enable_phase_tolerance=True,
                cool_guard=True,
                abs_rise_floor_c=2.5,
                excess_rise_floor_c=2.0,
            ),
            False,
        ),
        (
            "B05_A3_PlusLocal1D",
            B05Config(
                enable_aligned_guard=True,
                enable_adaptive_window=False,
                enable_local_profile=True,
                enable_phase_tolerance=True,
                cool_guard=True,
                abs_rise_floor_c=2.5,
                excess_rise_floor_c=2.0,
            ),
            False,
        ),
        (
            "B05_A4_Full_AdaptiveWin",
            B05Config(
                enable_aligned_guard=True,
                enable_adaptive_window=True,
                enable_local_profile=True,
                enable_phase_tolerance=True,
                cool_guard=True,
                abs_rise_floor_c=2.5,
                excess_rise_floor_c=2.0,
            ),
            False,
        ),
        (
            "B05_A4_NoPhaseTol",
            B05Config(
                enable_aligned_guard=True,
                enable_adaptive_window=True,
                enable_local_profile=True,
                enable_phase_tolerance=False,
                cool_guard=True,
                abs_rise_floor_c=2.5,
                excess_rise_floor_c=2.0,
            ),
            False,
        ),
    ]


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
    seg_b = bm.load_existing_seg_b_detector()

    all_bundles: list[tuple[str, dict[str, Any]]] = []
    for mc in ra.LEGACY_MACHINES:
        all_bundles.append(("legacy_3", ra.load_legacy_bundle(mc, core_cfg)))
    for mc in bm.MACHINE_CONFIGS:
        all_bundles.append(("new_5_multi_recipe", bm.load_machine_bundle(mc, core_cfg)))

    arms = build_ablation_arms()
    rows: list[dict[str, Any]] = []
    diag_meta: dict[str, Any] = {}

    for fold_id, (cohort, b) in enumerate(all_bundles, start=1):
        m = b["machine"]
        tel = b["tel"]
        days = tel.days
        fit_end = int(b["mcfg"]["fit_end_day"])
        cal_end = int(b["mcfg"]["cal_end_day"])
        anon = f"B05M{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
        LOGGER.info("=== B05 Dev Machine %d/8: %s (%s) ===", fold_id, m, cohort)

        # Reference M0_frozen_H0 timing & FA baseline
        with bm.bind_exhaust_detector(None):
            fit_m0, _, post_m0, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, pc0, pa0, sm0, vm0, bm0 = bm.score_cycles_with_fit(
                blind_tel, anon, fold_id, fit_m0, post_m0, core_cfg, v5_cfg
            )
            pmax0 = _h0_matrix_max(sm0, vm0)
            cs0 = b02_run.select_calibration_split(
                blind_tel.pressure,
                blind_tel.starts,
                days,
                pc0,
                pmax0,
                cal_end,
                len(blind_tel.pressure),
                core_cfg,
                int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            ev0 = cs0["eval_submask"]
            ec0 = pc0[ev0]
            pol0 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
            pol0.seed_from_calibration(pmax0[cs0["cal_submask"]], None)
            from run_v2_refined import replay_matrix_30s  # noqa: E402

            o0 = replay_matrix_30s(
                pol0, cids=ec0, recipes=b["recipes"][ec0], sc_mat=sm0[ev0], val_mat=vm0[ev0], br_mat=bm0[ev0]
            )
            r0, m0_taus = summarize_v2_metrics(
                machine=m,
                cohort=cohort,
                arm="M0_frozen_H0",
                bundle=b,
                eval_cids=ec0,
                out=o0,
                anch_eval=pa0[ev0],
            )
            m0_fa = int(r0["ref_fa"])
            rows.append(r0)

        # Shared SegB + HeadGate FPCA precomputation (done once per machine!)
        with bm.bind_exhaust_detector(seg_b):
            fit_sb, _, post_sb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            fit_clean, _ = apply_fit_head_integrity_gate(
                fit_sb, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg, min_fit_t0_s=450
            )
            both_mask = fit_clean | post_sb
            _, all_cids, all_anch, all_sm, all_vm, all_bm = bm.score_cycles_with_fit(
                blind_tel, anon, fold_id, fit_clean, both_mask, core_cfg, v5_cfg
            )
            is_f = np.isin(all_cids, np.flatnonzero(fit_clean))
            is_p = np.isin(all_cids, np.flatnonzero(post_sb))
            fit_cids, fit_anch = all_cids[is_f], all_anch[is_f]
            pc1, pa1 = all_cids[is_p], all_anch[is_p]
            sm1, vm1, bm1 = all_sm[is_p], all_vm[is_p], all_bm[is_p]

            pmax1 = _h0_matrix_max(sm1, vm1)
            cs1 = b02_run.select_calibration_split(
                blind_tel.pressure,
                blind_tel.starts,
                days,
                pc1,
                pmax1,
                cal_end,
                len(blind_tel.pressure),
                core_cfg,
                int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            cal1 = cs1["cal_submask"]
            ev1 = cs1["eval_submask"]
            ec1 = pc1[ev1]
            anch1 = pa1[ev1]
            pre_traces = {
                "fit": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, fit_anch, fit_cids),
                "cal": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, pa1[cal1], pc1[cal1]),
                "eval": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, anch1, ec1),
            }

            diag_meta[m] = {}
            for arm_name, cfg, leg_mode in arms:
                out, r_st, r_lg = run_b05_arm_on_bundle(
                    bundle=b,
                    fold_id=fold_id,
                    core_cfg=core_cfg,
                    v5_cfg=v5_cfg,
                    seg_b=seg_b,
                    fit_cids=fit_cids,
                    fit_anch=fit_anch,
                    post_cids=pc1,
                    post_anch=pa1,
                    post_smat=sm1,
                    post_vmat=vm1,
                    post_bmat=bm1,
                    cal_submask=cal1,
                    eval_submask=ev1,
                    cfg=cfg,
                    legacy_guard_mode=leg_mode,
                    pre_traces=pre_traces,
                )
                row, _ = summarize_v2_metrics(
                    machine=m,
                    cohort=cohort,
                    arm=arm_name,
                    bundle=b,
                    eval_cids=ec1,
                    out=out,
                    anch_eval=anch1,
                    m0_ref_first_taus=m0_taus,
                    m0_ref_fa=m0_fa,
                    refit_stats=r_st,
                )
                row["cadence_s"] = r_st["cadence_s"]
                row["phase_shift_s"] = r_st["phase_shift_s"]
                row["t_eff_med_s"] = int(np.median(out["t_eff"]))
                row["t_eff_max_s"] = int(np.max(out["t_eff"]))
                rows.append(row)
                diag_meta[m][arm_name] = {
                    "cadence_s": r_st["cadence_s"],
                    "phase_shift_s": r_st["phase_shift_s"],
                    "t_eff_med_s": int(np.median(out["t_eff"])),
                    "t_eff_max_s": int(np.max(out["t_eff"])),
                    "refit_logs": r_lg,
                }

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "b05_dev8_ablation.csv", index=False)
    (OUT_DIR / "b05_dev8_diag.json").write_text(
        json.dumps(diag_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n================ B05 8-MACHINE DEV ABLATION SUMMARY ================")
    for arm in df["arm"].unique():
        sub = df[df["arm"] == arm]
        leg = sub[sub["cohort"] == "legacy_3"]
        nw = sub[sub["cohort"] == "new_5_multi_recipe"]
        leg_fa = {r.machine: int(r.ref_fa) for r in leg.itertuples()}
        leg_pass = leg_fa["CU109"] <= 2 and leg_fa["CU119"] <= 1 and leg_fa["CU308"] == 0
        ft_hits = sum(int(str(x).split("/")[0]) for x in sub["first_tire_hit"] if "/" in str(x))
        ft_tot = sum(int(str(x).split("/")[1]) for x in sub["first_tire_hit"] if "/" in str(x))
        ev_hits = sum(int(str(x).split("/")[0]) for x in sub["event_hit"] if "/" in str(x))
        ev_tot = sum(int(str(x).split("/")[1]) for x in sub["event_hit"] if "/" in str(x))
        tr_hits = sum(int(str(x).split("/")[0]) for x in sub["tire_hit"] if "/" in str(x))
        tr_tot = sum(int(str(x).split("/")[1]) for x in sub["tire_hit"] if "/" in str(x))
        nw_str = " | ".join(f"{r.machine}:{r.ref_fa_per_1000:.2f}({int(r.ref_fa)})" for r in nw.itertuples())
        n_pass5 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        max_consec = int(sub["max_consec_fa"].max())
        sw50 = int(sub["switch_first50_fa"].sum())
        dtau_vals = [float(x) for x in sub["paired_dtau_vs_m0_s"] if pd.notna(x)]
        dtau_med = float(np.median(dtau_vals)) if dtau_vals else 0.0
        print(
            f"{arm:24s} | FT={ft_hits}/{ft_tot} EV={ev_hits}/{ev_tot} T={tr_hits}/{tr_tot} "
            f"| dTau={dtau_med:+.1f}s | Leg={leg_fa}({'OK' if leg_pass else 'FAIL'}) "
            f"| New5(sum={int(nw['ref_fa'].sum()):3d}): {nw_str} "
            f"| <=5pm:{n_pass5}/8 | sw50={sw50} maxC={max_consec}"
        )
    LOGGER.info("B05 8-machine ablation finished in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
