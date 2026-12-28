"""8-machine anti-regression & clean ablation verification for B03.

Covers:
- Legacy 3 stable machines (CU109, CU119, CU308; 20 historical confirmed leak events)
- New 5 multi-recipe machines (CU914, CU920, CU214, CU421, CU511; 7 non-pinhole events)

Tests exact physical rise20_c of every leak first-tire and compares:
  1. M0_frozen_H0
  2. M0_SegB_RiseFloor2p0C / 2p5C           (ablation: RiseFloor WITHOUT RecipeBucket/Rolling)
  3. R1_SegB_RecipeBucket_RiseFloor2p0C/2p5C (ablation: SegB + RecipeBucket + RiseFloor, NO Rolling)
  4. R3_Drift14d_RiseFloor2p0C / 2p5C       (full combo: SegB + RecipeBucket + Drift/14d(W=14d) + RiseFloor)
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
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"
OUT_DIR = EXP_DIR / "results"

for p in (str(EXP_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
import run_benchmark as bm  # noqa: E402
from recipe_policy import RecipeBucketThresholdPolicy, replay_score_matrices_causal  # noqa: E402
from capsule_leak_pred.evaluation.h_timely_v5 import _h0_matrix_max  # noqa: E402
from capsule_leak_pred.evaluation.stage_selection import assign_leak_events  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v3 import split_telemetry_and_labels_v3  # noqa: E402
from capsule_leak_pred.features.stage_selection import load_machine_telemetry  # noqa: E402

LOGGER = logging.getLogger("b03_8machine_ablation")

LEGACY_MACHINES = [
    {"machine": "CU109", "recipe": "165782", "fit_end_day": 3, "cal_end_day": 6},
    {"machine": "CU119", "recipe": "175173", "fit_end_day": 3, "cal_end_day": 6},
    {"machine": "CU308", "recipe": "164045", "fit_end_day": 3, "cal_end_day": 6},
]


def load_legacy_bundle(mcfg: dict[str, Any], core_cfg: dict[str, Any]) -> dict[str, Any]:
    m = mcfg["machine"]
    tel = load_machine_telemetry(m, PROJECT_ROOT, core_cfg)
    y = np.asarray(tel.y, dtype=np.int64)
    ev_num, _, _ = assign_leak_events(tel.starts, y, gap_sec=21600.0)
    event_ids = np.array([f"{m}_E{int(e)}" if int(e) > 0 else "" for e in ev_num], dtype=object)
    is_leak = event_ids != ""
    is_pin = np.zeros(len(y), dtype=bool)
    is_ref = ~is_leak
    recipes = np.full(len(y), mcfg["recipe"], dtype=object)
    return {
        "machine": m,
        "mcfg": {
            "machine": m,
            "epoch_iso": core_cfg["timing"]["epoch_iso"],
            "fit_end_day": mcfg["fit_end_day"],
            "cal_end_day": mcfg["cal_end_day"],
        },
        "tel": tel,
        "barcodes": np.array([f"LEG_{m}_{i}" for i in range(len(y))], dtype=object),
        "recipes": recipes,
        "event_ids": event_ids,
        "is_leak": is_leak,
        "is_pin": is_pin,
        "is_ref": is_ref,
    }


def make_phys_allow_mask(
    rise20: np.ndarray,
    predrop: np.ndarray,
    *,
    cool_guard: bool,
    rise_floor_c: float | None,
) -> np.ndarray:
    n = len(rise20)
    allow = np.ones(n, dtype=bool)
    for i in range(n):
        r20 = rise20[i]
        pdv = predrop[i]
        if cool_guard and np.isfinite(r20):
            if r20 <= 0.5 or (np.isfinite(pdv) and pdv >= 4.0 and r20 < 3.0):
                allow[i] = False
        if rise_floor_c is not None and np.isfinite(r20):
            if r20 < float(rise_floor_c):
                allow[i] = False
    return allow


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
    for mc in LEGACY_MACHINES:
        all_bundles.append(("legacy_3", load_legacy_bundle(mc, core_cfg)))
    for mc in bm.MACHINE_CONFIGS:
        all_bundles.append(("new_5_multi_recipe", bm.load_machine_bundle(mc, core_cfg)))

    rows_8m: list[dict[str, Any]] = []
    first_tire_audit: list[dict[str, Any]] = []

    for fold_id, (cohort, b) in enumerate(all_bundles, start=1):
        m = b["machine"]
        mcfg = b["mcfg"]
        tel = b["tel"]
        days = tel.days
        fit_end = int(mcfg["fit_end_day"])
        cal_end = int(mcfg["cal_end_day"])
        anon_key = f"G{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
        LOGGER.info("=== 8-Machine Audit: %s (%s) ===", m, cohort)

        # 1. Original M0_frozen_H0 (with original [450,800] anchor)
        with bm.bind_exhaust_detector(None):
            fit_m0, _, post_m0, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, post_cids0, post_anch0, post_smat0, post_vmat0, post_bmat0 = bm.score_cycles_with_fit(
                blind_tel, anon_key, fold_id, fit_m0, post_m0, core_cfg, v5_cfg
            )
            post_max0 = _h0_matrix_max(post_smat0, post_vmat0)
            cal_sel0 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, post_cids0, post_max0,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            ev0 = cal_sel0["eval_submask"]
            ec0 = post_cids0[ev0]
            p0 = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
            p0.seed_from_calibration(post_max0[cal_sel0["cal_submask"]], None)
            o0 = replay_score_matrices_causal(
                p0, cycle_idx=ec0, recipes=b["recipes"][ec0],
                score_mat=post_smat0[ev0], valid_mat=post_vmat0[ev0], branch_mat=post_bmat0[ev0],
            )
            r0, _ = bm.summarize_eval(m, "M0_frozen_H0", b, ec0, o0, b["recipes"][ec0])
            r0["cohort"] = cohort
            rows_8m.append(r0)

        # 2. SegB single-fit base + all clean ablations
        with bm.bind_exhaust_detector(seg_b):
            fit_mb, _, post_mb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, post_cidsb, post_anchb, post_smatb, post_vmatb, post_bmatb = bm.score_cycles_with_fit(
                blind_tel, anon_key, fold_id, fit_mb, post_mb, core_cfg, v5_cfg
            )
            post_maxb = _h0_matrix_max(post_smatb, post_vmatb)
            cal_selb = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, post_cidsb, post_maxb,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            calb = cal_selb["cal_submask"]
            evb = cal_selb["eval_submask"]
            ecb = post_cidsb[evb]
            smat_ev = post_smatb[evb]
            vmat_ev = post_vmatb[evb]
            bmat_ev = post_bmatb[evb]
            anch_ev = post_anchb[evb]
            rise20_ev, predrop_ev = bm.compute_cycle_phys_features(tel.temp, anch_ev)

            # Audit every confirmed leak first tire on this machine!
            ev_ids = b["event_ids"][ecb]
            is_lk = b["is_leak"][ecb]
            starts_ev = tel.starts[ecb]
            for eid in sorted(set(ev_ids[is_lk].tolist())):
                idx = np.flatnonzero(ev_ids == eid)
                idx = idx[np.argsort(starts_ev[idx])]
                pos0 = int(idx[0])
                cid0 = int(ecb[pos0])
                # Also get M0 alarm status on same cid0
                m0_pos = np.flatnonzero(ec0 == cid0)
                m0_hit = bool(o0["alarm"][m0_pos[0]]) if m0_pos.size else False
                m0_sc = float(o0["max_score"][m0_pos[0]]) if m0_pos.size else np.nan
                first_tire_audit.append({
                    "cohort": cohort,
                    "machine": m,
                    "event_id": eid,
                    "n_tires": int(len(idx)),
                    "cycle_idx": cid0,
                    "day": int(days[cid0]),
                    "recipe": str(b["recipes"][cid0]),
                    "rise20_c": None if not np.isfinite(rise20_ev[pos0]) else round(float(rise20_ev[pos0]), 2),
                    "predrop_c": None if not np.isfinite(predrop_ev[pos0]) else round(float(predrop_ev[pos0]), 2),
                    "m0_hit": m0_hit,
                    "m0_score": None if not np.isfinite(m0_sc) else round(m0_sc, 2),
                })

            init_cache = {
                "cal_cids": post_cidsb[calb],
                "cal_max": post_maxb[calb],
                "eval_cids": ecb,
                "eval_smat": smat_ev,
                "eval_vmat": vmat_ev,
                "eval_bmat": bmat_ev,
                "eval_anch": anch_ev,
            }

            # Fast memory ablations on SegB static model
            ablation_specs = [
                ("M0_SegB_RiseFloor2p0C", False, False, True, 2.0),
                ("M0_SegB_RiseFloor2p5C", False, False, True, 2.5),
                ("R1_RecipeBucket_only", True, True, False, None),
                ("R1_RecipeBucket_RiseFloor1p5C", True, True, True, 1.5),
                ("R1_RecipeBucket_RiseFloor2p0C", True, True, True, 2.0),
                ("R1_RecipeBucket_RiseFloor2p5C", True, True, True, 2.5),
            ]
            for arm_name, use_rb, use_rob, cg, rf in ablation_specs:
                pol = RecipeBucketThresholdPolicy(enable_recipe_buckets=use_rb, robust_cal_floor=use_rob)
                pol.seed_from_calibration(post_maxb[calb], b["recipes"][post_cidsb[calb]] if use_rb else None)
                allow_m = make_phys_allow_mask(rise20_ev, predrop_ev, cool_guard=cg, rise_floor_c=rf) if (cg or rf is not None) else None
                out = replay_score_matrices_causal(
                    pol, cycle_idx=ecb, recipes=b["recipes"][ecb],
                    score_mat=smat_ev, valid_mat=vmat_ev, branch_mat=bmat_ev,
                    phys_allow_mask=allow_m,
                )
                row, _ = bm.summarize_eval(m, arm_name, b, ecb, out, b["recipes"][ecb])
                row["cohort"] = cohort
                rows_8m.append(row)

            # Full Drift/14d (W=14d) rolling refit + RiseFloor None / 2.0C / 2.5C
            for rf_lbl, rf_val in [("None", None), ("2p0C", 2.0), ("2p5C", 2.5)]:
                arm_name = f"R3_Drift14d_W14d_RF_{rf_lbl}"
                ec_r, out_r, _ = bm.run_rolling_refit_arm(
                    b, fold_id, core_cfg, v5_cfg, init_cache,
                    w_train_days=14, refit_every_days=14, qc_delay_days=3,
                    drift_trigger_mult=2.0, cool_guard=(rf_val is not None), rise_floor_c=rf_val,
                )
                row, _ = bm.summarize_eval(m, arm_name, b, ec_r, out_r, b["recipes"][ec_r])
                row["cohort"] = cohort
                rows_8m.append(row)

    df8 = pd.DataFrame(rows_8m)
    df_ft = pd.DataFrame(first_tire_audit)
    df8.to_csv(OUT_DIR / "b03_8machine_ablation.csv", index=False, encoding="utf-8-sig")
    df_ft.to_csv(OUT_DIR / "b03_27events_first_tire_rise20.csv", index=False, encoding="utf-8-sig")

    print("\n=== ALL 27 CONFIRMED EVENTS FIRST-TIRE PHYSICAL RISE20 AUDIT ===")
    print(df_ft.sort_values(["cohort", "rise20_c"], na_position="first").to_string(index=False))

    print("\n=== 8-MACHINE CLEAN ABLATION SUMMARY (BY ARM) ===")
    # Pivot key metrics neatly per arm across all 8 machines
    for arm in df8["arm"].unique():
        sub = df8.loc[df8["arm"] == arm]
        leg = sub.loc[sub["cohort"] == "legacy_3"]
        new5 = sub.loc[sub["cohort"] == "new_5_multi_recipe"]
        leg_fh = sum(int(x.split("/")[0]) for x in leg["first_tire_hit"] if "/" in x)
        leg_ev = sum(int(x.split("/")[1]) for x in leg["first_tire_hit"] if "/" in x)
        new_fh = sum(int(x.split("/")[0]) for x in new5["first_tire_hit"] if "/" in x)
        new_ev = sum(int(x.split("/")[1]) for x in new5["first_tire_hit"] if "/" in x)
        max_fa_leg = leg["ref_fa_per_1000"].max()
        max_fa_new = new5["ref_fa_per_1000"].max()
        tot_fa_leg = int(leg["ref_fa"].sum())
        tot_fa_new = int(new5["ref_fa"].sum())
        pass_8 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        min_cov = sub["cov_pct"].min()
        print(
            f"  {arm:32s} | Leg3 first={leg_fh:2d}/{leg_ev} FA={tot_fa_leg:3d}(max={max_fa_leg:5.2f}‰) "
            f"| New5 first={new_fh}/{new_ev} FA={tot_fa_new:3d}(max={max_fa_new:6.2f}‰) "
            f"| <=5‰:{pass_8}/8 | min_cov={min_cov:5.2f}%"
        )

    print("\n=== PER-MACHINE DETAIL FOR TOP ARMS ===")
    top_arms = [
        "M0_frozen_H0",
        "M0_SegB_RiseFloor2p5C",
        "R1_RecipeBucket_RiseFloor2p0C",
        "R1_RecipeBucket_RiseFloor2p5C",
        "R3_Drift14d_W14d_RF_2p0C",
        "R3_Drift14d_W14d_RF_2p5C",
    ]
    print(df8.loc[df8["arm"].isin(top_arms), ["cohort", "machine", "arm", "first_tire_hit", "tire_hit", "cov_pct", "ref_fa", "ref_fa_per_1000", "thr_med", "thr_p95_ratio_med"]].to_string(index=False))
    LOGGER.info("Finished 8-machine ablation in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
