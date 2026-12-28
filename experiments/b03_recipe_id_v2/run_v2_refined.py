"""B03-R2 Refined Ablation (keeping all earlier rejected S1-S4 rows intact in b03_v2_8machine_ablation.csv):

Applies the two empirical lessons discovered from the initial B03-R2 ablation:
1. Keep H0's verified [0, 30s] scoring window (do NOT drop 21..30s, which collapsed CU308's
   sparse-temp Cal floor from 6.73 to 1.63); keep SegB + Fit truncated-head integrity gate
   (which restores CU119 to 1 FA and CU308 to 0 FAs — 100% legacy zero-regression).
2. Drop S2b_RecipeMeanRecenter (ablation showed 0 gain on CU914/CU214/CU511 and +2 FAs on CU920).
3. Unblindfold the drift detector: monitor raw statistical drift (score > thr on QC-confirmed
   non-leak cycles BEFORE physical RiseFloor masking) so CU421's day-13 drift triggers Challenger
   promptly on day 17 even when RF2.0C/2.5C is active; Shadow Gate evaluates raw statistical
   FA reduction (>=50%) + anti-collapse floor guard.

Evaluates 5 clean arms across all 8 machines and writes b03_v2_refined_8machine.csv + traces.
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
    should_trigger_drift_refit,
    summarize_v2_metrics,
)
from capsule_leak_pred.evaluation.h_timely_v5 import _h0_matrix_max  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v3 import split_telemetry_and_labels_v3  # noqa: E402

LOGGER = logging.getLogger("b03_v2_refined")
SECONDS_PER_DAY = 86400


def replay_matrix_30s(
    pol: RecipeBucketPolicyV2,
    *,
    cids: np.ndarray,
    recipes: np.ndarray,
    sc_mat: np.ndarray,
    val_mat: np.ndarray,
    br_mat: np.ndarray,
    phys_allow_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n = len(cids)
    scorable = np.zeros(n, dtype=bool)
    max_score = np.full(n, np.nan, dtype=np.float64)
    thresholds = np.full(n, np.nan, dtype=np.float64)
    alarms = np.zeros(n, dtype=bool)
    raw_stat_alarms = np.zeros(n, dtype=bool)
    first_tau = np.full(n, np.nan, dtype=np.float64)
    first_branch = np.full(n, "", dtype=object)
    modes = np.full(n, "", dtype=object)

    for i in range(n):
        rec = str(recipes[i]) if i < len(recipes) else ""
        thr, mode, _ = pol.get_threshold(rec)
        thresholds[i] = thr
        modes[i] = mode
        row_v = val_mat[i]
        row_s = sc_mat[i]
        fin = row_s[row_v & np.isfinite(row_s)]
        if fin.size == 0:
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue
        scorable[i] = True
        ms = float(np.max(fin))
        max_score[i] = ms
        raw_hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr)) if math.isfinite(thr) else np.empty(0, dtype=int)
        raw_al = raw_hits.size > 0
        raw_stat_alarms[i] = raw_al
        allow_pos = True if phys_allow_mask is None else bool(phys_allow_mask[i])
        al = bool(raw_al and allow_pos)
        if al:
            th = int(raw_hits[0])
            first_tau[i] = float(th)
            first_branch[i] = str(br_mat[i, th])
        alarms[i] = al
        pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    return {
        "cycle_idx": np.asarray(cids, dtype=np.int64),
        "scorable": scorable,
        "max_score": max_score,
        "threshold": thresholds,
        "alarm": alarms,
        "raw_stat_alarm": raw_stat_alarms,
        "first_tau": first_tau,
        "first_branch": first_branch,
        "mode": modes,
    }


def run_unblindfolded_drift_shadow_30s(
    *,
    bundle: dict[str, Any],
    fold_id: int,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
    seg_b: Any,
    post_cids: np.ndarray,
    post_anch: np.ndarray,
    post_smat: np.ndarray,
    post_vmat: np.ndarray,
    post_bmat: np.ndarray,
    cal_submask: np.ndarray,
    eval_submask: np.ndarray,
    cool_guard: bool,
    rise_floor_c: float | None,
    qc_delay_days: int = 3,
    w_train_days: int = 14,
    cal_pool_days: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, int], list[dict[str, Any]]]:
    """Unblindfolded pure-drift shadow-gated refit on verified [0, 30s] window.

    Key principle: Drift monitor & shadow validation inspect RAW statistical threshold crossings
    (score > thr on QC-confirmed non-leak cycles) so RiseFloor never blindfolds drift detection.
    """
    tel = bundle["tel"]
    days = tel.days
    cal_end = int(bundle["mcfg"]["cal_end_day"])
    anon = f"RF2F{fold_id}_TGT"
    blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
    seconds = len(blind_tel.pressure)

    cal_cids = post_cids[cal_submask]
    cal_max = _h0_matrix_max(post_smat[cal_submask], post_vmat[cal_submask])
    eval_cids = post_cids[eval_submask]
    eval_days = days[eval_cids]
    eval_anch = post_anch[eval_submask].copy()

    cur_sc = post_smat[eval_submask].copy()
    cur_vm = post_vmat[eval_submask].copy()
    cur_bm = post_bmat[eval_submask].copy()

    pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=False)
    pol.seed_from_calibration(cal_max, bundle["recipes"][cal_cids])

    rise20_ev, predrop_ev = bm.compute_cycle_phys_features(tel.temp, eval_anch)
    allow_ev = (
        ra.make_phys_allow_mask(rise20_ev, predrop_ev, cool_guard=cool_guard, rise_floor_c=rise_floor_c)
        if (cool_guard or rise_floor_c is not None)
        else np.ones(len(eval_cids), dtype=bool)
    )

    n_ev = len(eval_cids)
    scorable = np.zeros(n_ev, dtype=bool)
    max_score = np.full(n_ev, np.nan, dtype=np.float64)
    thresholds = np.full(n_ev, np.nan, dtype=np.float64)
    alarms = np.zeros(n_ev, dtype=bool)
    raw_stat_alarms = np.zeros(n_ev, dtype=bool)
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
        # Unblindfolded statistical drift check on strictly past 3-day QC-verified non-leak window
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

        if trig and qc_cutoff >= 10:
            last_attempt_day = int(d)
            refit_stats["triggered"] += 1
            try:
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
                    _, r_cids, _, r_smat, r_vmat, r_bmat = bm.score_cycles_with_fit(
                        blind_tel, anon, fold_id, new_fit_m, rem_m, core_cfg, v5_cfg
                    )
                    is_nc = np.isin(r_cids, np.flatnonzero(new_cal_m))
                    nc_max = _h0_matrix_max(r_smat[is_nc], r_vmat[is_nc])
                    nc_fin = np.isfinite(nc_max)

                    if int(np.sum(nc_fin)) >= 199:
                        cand_pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=False)
                        cand_pol.seed_from_calibration(nc_max[nc_fin], bundle["recipes"][r_cids[is_nc][nc_fin]])

                        # Shadow dry-run comparing RAW statistical FA reduction on sh_m
                        is_sh = np.isin(r_cids, np.flatnonzero(sh_m))
                        sh_cids = r_cids[is_sh]
                        sh_pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True, enable_mean_recenter=False)
                        sh_pol.seed_from_calibration(nc_max[nc_fin], bundle["recipes"][r_cids[is_nc][nc_fin]])
                        sh_out = replay_matrix_30s(
                            sh_pol, cids=sh_cids, recipes=bundle["recipes"][sh_cids],
                            sc_mat=r_smat[is_sh], val_mat=r_vmat[is_sh], br_mat=r_bmat[is_sh],
                            phys_allow_mask=None,  # unblindfolded raw statistical comparison
                        )
                        chal_sh_raw_fa = int(np.sum(sh_out["scorable"] & sh_out["raw_stat_alarm"]))
                        chal_sh_sc = sh_out["max_score"][sh_out["scorable"]]
                        chal_sh_med = float(np.median(chal_sh_sc)) if chal_sh_sc.size else float("nan")

                        champ_sh_mask = np.isin(eval_cids, sh_cids) & is_ref_ev & scorable
                        champ_sh_raw_fa = int(np.sum(champ_sh_mask & raw_stat_alarms))
                        champ_sh_n = int(np.sum(champ_sh_mask))
                        champ_sh_med = float(np.median(max_score[champ_sh_mask])) if champ_sh_n else float("nan")

                        promote, gate_rsn = evaluate_shadow_promotion_gate(
                            champion_recent_fa=champ_sh_raw_fa,
                            champion_recent_n=champ_sh_n,
                            challenger_cal_scores=nc_max[nc_fin],
                            challenger_floor=cand_pol.machine_floor_h0,
                            challenger_shadow_fa=chal_sh_raw_fa,
                            champion_shadow_med=champ_sh_med,
                            challenger_shadow_med=chal_sh_med,
                            trigger_reason=trig_rsn,
                            min_champ_fa_to_replace=4,
                        )
                        refit_logs.append({
                            "day": int(d),
                            "trigger": trig_rsn,
                            "window": f"fit[{fit_lo},{fit_hi})_cal[{cal_lo},{cal_hi})_sh[{sh_lo},{sh_hi})",
                            "fit_n": int(np.sum(new_fit_m)),
                            "cal_n": int(np.sum(nc_fin)),
                            "champ_sh_raw_fa": champ_sh_raw_fa,
                            "chal_sh_raw_fa": chal_sh_raw_fa,
                            "champ_sh_med": round(champ_sh_med, 2) if math.isfinite(champ_sh_med) else None,
                            "chal_sh_med": round(chal_sh_med, 2) if math.isfinite(chal_sh_med) else None,
                            "new_floor": round(float(cand_pol.machine_floor_h0), 3),
                            "decision": gate_rsn,
                            "promoted": bool(promote),
                        })
                        if promote:
                            refit_stats["promoted"] += 1
                            pol = cand_pol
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

        # Causal daily scoring
        for pos in np.flatnonzero(eval_days == d):
            cid = int(eval_cids[pos])
            rec = str(bundle["recipes"][cid])
            thr, mode, _ = pol.get_threshold(rec)
            thresholds[pos] = thr
            modes[pos] = mode
            row_v = cur_vm[pos]
            row_s = cur_sc[pos]
            fin = row_s[row_v & np.isfinite(row_s)]
            if fin.size == 0:
                pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
                continue
            scorable[pos] = True
            ms = float(np.max(fin))
            max_score[pos] = ms
            raw_hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr)) if math.isfinite(thr) else np.empty(0, dtype=int)
            raw_al = raw_hits.size > 0
            raw_stat_alarms[pos] = raw_al
            al = bool(raw_al and bool(allow_ev[pos]))
            if al:
                th = int(raw_hits[0])
                first_tau[pos] = float(th)
                first_branch[pos] = str(cur_bm[pos, th])
            alarms[pos] = al
            pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    return (
        {
            "cycle_idx": eval_cids,
            "scorable": scorable,
            "max_score": max_score,
            "threshold": thresholds,
            "alarm": alarms,
            "raw_stat_alarm": raw_stat_alarms,
            "first_tau": first_tau,
            "first_branch": first_branch,
            "mode": modes,
        },
        refit_stats,
        refit_logs,
    )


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

    rows: list[dict[str, Any]] = []
    refit_logs_all: dict[str, dict[str, Any]] = {}

    for fold_id, (cohort, b) in enumerate(all_bundles, start=1):
        m = b["machine"]
        tel = b["tel"]
        days = tel.days
        fit_end = int(b["mcfg"]["fit_end_day"])
        cal_end = int(b["mcfg"]["cal_end_day"])
        anon = f"RF2M{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
        LOGGER.info("=== B03-R2 Refined Machine %d/8: %s (%s) ===", fold_id, m, cohort)

        # 0. M0_frozen_H0
        with bm.bind_exhaust_detector(None):
            fit_m0, _, post_m0, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, pc0, pa0, sm0, vm0, bm0 = bm.score_cycles_with_fit(blind_tel, anon, fold_id, fit_m0, post_m0, core_cfg, v5_cfg)
            pmax0 = _h0_matrix_max(sm0, vm0)
            cs0 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, pc0, pmax0,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            ev0 = cs0["eval_submask"]
            ec0 = pc0[ev0]
            pol0 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
            pol0.seed_from_calibration(pmax0[cs0["cal_submask"]], None)
            o0 = replay_matrix_30s(pol0, cids=ec0, recipes=b["recipes"][ec0], sc_mat=sm0[ev0], val_mat=vm0[ev0], br_mat=bm0[ev0])
            r0, m0_taus = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="M0_frozen_H0", bundle=b,
                eval_cids=ec0, out=o0, anch_eval=pa0[ev0],
            )
            m0_fa = int(r0["ref_fa"])
            rows.append(r0)

        # 1..5. SegB + Fit Head-Integrity Gate (KEEP [0, 30s]!)
        with bm.bind_exhaust_detector(seg_b):
            fit_sb, _, post_sb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            fit_clean, excl = apply_fit_head_integrity_gate(fit_sb, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg, min_fit_t0_s=450)
            if excl:
                LOGGER.info("  [%s] Head-gate excluded: %s", m, excl)
            _, pc1, pa1, sm1, vm1, bm1 = bm.score_cycles_with_fit(blind_tel, anon, fold_id, fit_clean, post_sb, core_cfg, v5_cfg)
            pmax1 = _h0_matrix_max(sm1, vm1)
            cs1 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, pc1, pmax1,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            cal1 = cs1["cal_submask"]
            ev1 = cs1["eval_submask"]
            ec1 = pc1[ev1]
            anch1 = pa1[ev1]

            # R2_S1: SegB + Fit Head Gate (keeping [0, 30s])
            pol_s1 = RecipeBucketPolicyV2(enable_recipe_buckets=False, robust_cal_floor=False)
            pol_s1.seed_from_calibration(pmax1[cal1], None)
            o_s1 = replay_matrix_30s(pol_s1, cids=ec1, recipes=b["recipes"][ec1], sc_mat=sm1[ev1], val_mat=vm1[ev1], br_mat=bm1[ev1])
            r_s1, _ = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="R2_S1_SegB_HeadGate", bundle=b,
                eval_cids=ec1, out=o_s1, anch_eval=anch1, m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa,
            )
            rows.append(r_s1)

            # R2_S2: + RecipeBucket + Robust Spike Guard
            pol_s2 = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True)
            pol_s2.seed_from_calibration(pmax1[cal1], b["recipes"][pc1[cal1]])
            o_s2 = replay_matrix_30s(pol_s2, cids=ec1, recipes=b["recipes"][ec1], sc_mat=sm1[ev1], val_mat=vm1[ev1], br_mat=bm1[ev1])
            r_s2, _ = summarize_v2_metrics(
                machine=m, cohort=cohort, arm="R2_S2_RecipeBucket", bundle=b,
                eval_cids=ec1, out=o_s2, anch_eval=anch1, m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa,
            )
            rows.append(r_s2)

            # R2_S3 / R2_S4a / R2_S4b: Unblindfolded DriftOnly + Shadow Gate (+ None / RF2.0C / RF2.5C)
            refit_logs_all[m] = {}
            for arm_name, cg, rf in [
                ("R2_S3_DriftShadow_NoRF", False, None),
                ("R2_S4a_DriftShadow_RF2p0C", True, 2.0),
                ("R2_S4b_DriftShadow_RF2p5C", True, 2.5),
            ]:
                o_d, r_st, r_lg = run_unblindfolded_drift_shadow_30s(
                    bundle=b, fold_id=fold_id, core_cfg=core_cfg, v5_cfg=v5_cfg, seg_b=seg_b,
                    post_cids=pc1, post_anch=pa1, post_smat=sm1, post_vmat=vm1, post_bmat=bm1,
                    cal_submask=cal1, eval_submask=ev1, cool_guard=cg, rise_floor_c=rf,
                )
                r_d, _ = summarize_v2_metrics(
                    machine=m, cohort=cohort, arm=arm_name, bundle=b,
                    eval_cids=ec1, out=o_d, anch_eval=anch1,
                    m0_ref_first_taus=m0_taus, m0_ref_fa=m0_fa, refit_stats=r_st,
                )
                rows.append(r_d)
                refit_logs_all[m][arm_name] = r_lg

                if arm_name == "R2_S4b_DriftShadow_RF2p5C" and m in ("CU421", "CU920", "CU214"):
                    pd.DataFrame({
                        "cycle_idx": ec1,
                        "day": days[ec1],
                        "recipe": b["recipes"][ec1],
                        "is_ref": b["is_ref"][ec1],
                        "is_leak": b["is_leak"][ec1],
                        "r2_score": o_d["max_score"],
                        "r2_thr": o_d["threshold"],
                        "r2_alarm": o_d["alarm"],
                        "s2_thr": o_s2["threshold"],
                        "s1_thr": o_s1["threshold"],
                    }).to_csv(OUT_DIR / f"{m}_r2_refined_trace.csv", index=False)

    df_ref = pd.DataFrame(rows)
    df_ref.to_csv(OUT_DIR / "b03_v2_refined_8machine.csv", index=False)
    (OUT_DIR / "b03_v2_refined_refit_logs.json").write_text(json.dumps(refit_logs_all, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ B03-R2 REFINED 8-MACHINE SUMMARY ================")
    for arm in df_ref["arm"].unique():
        sub = df_ref[df_ref["arm"] == arm]
        leg = sub[sub["cohort"] == "legacy_3"]
        nw = sub[sub["cohort"] == "new_5_multi_recipe"]
        leg_fa = {r.machine: int(r.ref_fa) for r in leg.itertuples()}
        leg_pass = (leg_fa["CU109"] <= 2 and leg_fa["CU119"] <= 1 and leg_fa["CU308"] == 0)
        nw_str = " | ".join(f"{r.machine}:{r.ref_fa_per_1000:.2f}({int(r.ref_fa)})" for r in nw.itertuples())
        n_pass5 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        max_nw = float(nw["ref_fa_per_1000"].max())
        tot_ref = int(sub["refit_promoted"].sum())
        tot_rej = int(sub["refit_rejected_shadow"].sum())
        print(
            f"{arm:26s} | Leg={leg_fa} (0-reg:{'PASS' if leg_pass else 'FAIL'}) "
            f"| New5(sum={int(nw['ref_fa'].sum()):3d}, max={max_nw:.2f}): {nw_str} | <=5pm:{n_pass5}/8 | refit(ok/rej)={tot_ref}/{tot_rej}"
        )
    LOGGER.info("B03-R2 Refined finished in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
