"""Gate 2 Frozen Exposed-Counterexample Diagnostic Replay on B04 4 Machines.

STRICT GOVERNANCE NOTICE:
- This script MUST ONLY be run AFTER Gate 1 (8 dev machines) passes all pre-registered criteria
  and freezes its winning B05Config verbatim (ZERO hyperparameter edits allowed here!).
- Because CU512, CU809, CU215, and CU107 were already exposed in B04 failure analysis,
  results here are strictly labeled "Exposed-Counterexample Diagnostic Check (NOT a new blind test)".
- True promotion to replace frozen H0 or unseal CU410 requires Gate 3 on fresh unseen machines/months.
- Runs BOTH no-feedback replay (enable_refit=False, matching B04 main blind01/02) AND delayed 3-day
  QC-feedback simulation (enable_refit=True, using strictly past confirmed non-FC60/non-pending cycles).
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
from policy_v2 import (  # noqa: E402
    apply_fit_head_integrity_gate,
    compute_max_consecutive_fa,
    compute_switch_first50_fa,
)
from core_b05 import B05Config, extract_extended_p4a_traces  # noqa: E402
from run_b05_ablation import run_b05_arm_on_bundle  # noqa: E402
from capsule_leak_pred.evaluation.h_timely_v5 import _h0_matrix_max  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v3 import split_telemetry_and_labels_v3  # noqa: E402

LOGGER = logging.getLogger("b05_gate2_b04_check")

B04_SPECS = [
    {
        "batch": "B04_batch01",
        "machine": "CU512",
        "epoch_iso": "2026-11-15T00:00:00",
        "fit_end_day": 5,
        "cal_end_day": 8,
        "npz": PROJECT_ROOT / "data" / "interim" / "b04_intake_20261228" / "CU512.npz",
        "cycles_csv": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "cycles.csv",
    },
    {
        "batch": "B04_batch01",
        "machine": "CU809",
        "epoch_iso": "2026-11-15T00:00:00",
        "fit_end_day": 5,
        "cal_end_day": 8,
        "npz": PROJECT_ROOT / "data" / "interim" / "b04_intake_20261228" / "CU809.npz",
        "cycles_csv": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "cycles.csv",
    },
    {
        "batch": "B04_batch02",
        "machine": "CU215",
        "epoch_iso": "2026-08-13T00:00:00",
        "fit_end_day": 5,
        "cal_end_day": 8,
        "npz": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "batch02" / "inputs" / "CU215.npz",
        "cycles_csv": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "batch02" / "results" / "cycles.csv",
    },
    {
        "batch": "B04_batch02",
        "machine": "CU107",
        "epoch_iso": "2026-10-20T00:00:00",
        "fit_end_day": 5,
        "cal_end_day": 8,
        "npz": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "batch02" / "inputs" / "CU107.npz",
        "cycles_csv": PROJECT_ROOT / "experiments" / "b04_independent_blind_test" / "batch02" / "results" / "cycles.csv",
    },
]


def load_b04_machine_bundle(spec: dict[str, Any], core_cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load untouched B04 machine .npz and locked evaluation outcome labels."""
    m = spec["machine"]
    arrs = np.load(spec["npz"])
    h0_ch = {
        "barcode": arrs["barcode"],
        "temp": arrs["temp"],
        "pressure": arrs["pressure"],
        "valve": arrs["valve"],
    }
    tel, cyc_bcs_int, _ = b02_run.build_telemetry_from_h0_channels(m, h0_ch, core_cfg, epoch_iso=spec["epoch_iso"])
    barcodes = np.array([f"{int(x):010d}" for x in cyc_bcs_int], dtype=object)

    rec_raw = arrs["recipe"]
    cyc_rec = []
    last_r = ""
    for s in tel.starts:
        rv = int(rec_raw[int(s)]) if int(s) < len(rec_raw) else 0
        if rv > 0:
            last_r = str(rv)
            cyc_rec.append(last_r)
        else:
            cyc_rec.append(last_r)
    recipes = np.array(cyc_rec, dtype=object)

    df_all = pd.read_csv(spec["cycles_csv"], low_memory=False)
    df_m = df_all[(df_all["machine"] == m) & (df_all["arm"] == "S4b")].copy()
    df_m = df_m.sort_values("cycle_idx").reset_index(drop=True)

    n_c = len(tel.starts)
    category = np.full(n_c, "reference", dtype=object)
    event_ids = np.full(n_c, "", dtype=object)
    is_leak = np.zeros(n_c, dtype=bool)
    is_pin = np.zeros(n_c, dtype=bool)
    is_pending = np.zeros(n_c, dtype=bool)

    if spec["batch"] == "B04_batch01":
        for r in df_m.itertuples():
            cid = int(r.cycle_idx)
            if bool(r.pin):
                category[cid] = "pinhole"
                is_pin[cid] = True
    else:
        for r in df_m.itertuples():
            cid = int(r.cycle_idx)
            cat = str(r.category)
            category[cid] = cat
            if cat in ("non_pinhole", "leak", "confirmed", "target") or (pd.notna(r.event) and str(r.event) != "" and cat != "pending" and cat != "pinhole"):
                is_leak[cid] = True
                event_ids[cid] = str(r.event)
            elif cat == "pinhole":
                is_pin[cid] = True
            elif cat == "pending":
                is_pending[cid] = True

    is_ref = (~is_leak) & (~is_pin) & (~is_pending)
    bundle = {
        "machine": m,
        "mcfg": {
            "machine": m,
            "epoch_iso": spec["epoch_iso"],
            "fit_end_day": spec["fit_end_day"],
            "cal_end_day": spec["cal_end_day"],
        },
        "tel": tel,
        "barcodes": barcodes,
        "recipes": recipes,
        "event_ids": event_ids,
        "category": category,
        "is_leak": is_leak,
        "is_pin": is_pin,
        "is_pending": is_pending,
        "is_ref": is_ref,
    }
    return bundle, df_m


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

    # FROZEN Gate 1 winner configuration (ZERO edits on B04!)
    frozen_arms = [
        (
            "B05_A0_S4b_Check",
            B05Config(
                enable_aligned_guard=False,
                enable_adaptive_window=False,
                enable_local_profile=False,
                enable_phase_tolerance=False,
                cool_guard=True,
                abs_rise_floor_c=2.5,
            ),
            True,
            False,
        ),
        (
            "B05_A4_Frozen_NoRefit",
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
            False,
        ),
        (
            "B05_A4_Frozen_Delayed3d",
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
            True,
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    tire_rows: list[dict[str, Any]] = []

    for fold_id, spec in enumerate(B04_SPECS, start=1):
        m = spec["machine"]
        bundle, df_locked = load_b04_machine_bundle(spec, core_cfg)
        tel = bundle["tel"]
        days = tel.days
        fit_end = int(spec["fit_end_day"])
        cal_end = int(spec["cal_end_day"])
        anon = f"G2B{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
        LOGGER.info("=== Gate 2 Frozen Diagnostic: %s (%s) ===", m, spec["batch"])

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

            # Sanity verify eval cycle set matches locked B04 S4b cycles exactly
            locked_cids = df_locked["cycle_idx"].to_numpy(dtype=np.int64)
            assert np.array_equal(ec1, locked_cids), f"{m}: eval cycle_idx mismatch vs locked B04!"

            pre_traces = {
                "fit": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, fit_anch, fit_cids),
                "cal": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, pa1[cal1], pc1[cal1]),
                "eval": extract_extended_p4a_traces(tel.temp, tel.pressure, tel.starts, anch1, ec1),
            }

            for arm_name, cfg, leg_mode, en_refit in frozen_arms:
                out, r_st, r_lg = run_b05_arm_on_bundle(
                    bundle=bundle,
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
                    enable_refit=en_refit,
                    pre_traces=pre_traces,
                )

                is_ref = bundle["is_ref"][ec1]
                is_leak = bundle["is_leak"][ec1]
                is_pin = bundle["is_pin"][ec1]
                is_pend = bundle["is_pending"][ec1]
                ev_ids = bundle["event_ids"][ec1]
                recs = bundle["recipes"][ec1]
                sc = out["scorable"]
                al = out["alarm"]
                ft = out["first_tau"]
                fb = out["first_branch"]
                te = out["t_eff"]

                ref_tot = int(np.sum(is_ref))
                ref_sc = int(np.sum(is_ref & sc))
                ref_fa = int(np.sum(is_ref & sc & al))
                fa_rate = round(1000.0 * ref_fa / max(ref_sc, 1), 4)
                max_c = compute_max_consecutive_fa(is_ref & sc, al)
                n_sw, sw50 = compute_switch_first50_fa(recs.tolist(), is_ref, sc, al)

                uniq_evs = sorted(set(ev_ids[is_leak].tolist()))
                ft_hits = 0
                ev_hits = 0
                tire_hits = int(np.sum(is_leak & al))
                leak_n = int(np.sum(is_leak))
                starts_all = tel.starts

                for eid in uniq_evs:
                    idxs = np.flatnonzero(ev_ids == eid)
                    idxs = idxs[np.argsort(starts_all[ec1[idxs]])]
                    p0 = int(idxs[0])
                    hit_first = bool(al[p0])
                    if hit_first:
                        ft_hits += 1
                    hit_any = bool(np.any(al[idxs]))
                    if hit_any:
                        ev_hits += 1
                    hits_in_ev = [int(k) for k in idxs if bool(al[k])]
                    first_hit_pos = hits_in_ev[0] if hits_in_ev else None
                    event_rows.append(
                        {
                            "batch": spec["batch"],
                            "machine": m,
                            "arm": arm_name,
                            "event": eid,
                            "n_tires": int(len(idxs)),
                            "hits": int(len(hits_in_ev)),
                            "first_hit": hit_first,
                            "event_hit": hit_any,
                            "first_hit_tire_no": (int(np.where(idxs == first_hit_pos)[0][0]) + 1) if first_hit_pos is not None else None,
                            "first_hit_tau_s": float(ft[first_hit_pos]) if first_hit_pos is not None else None,
                            "first_hit_branch": str(fb[first_hit_pos]) if first_hit_pos is not None else "",
                            "t_eff_at_first": int(te[p0]),
                        }
                    )
                    for rank_i, pos_i in enumerate(idxs, start=1):
                        cid_i = int(ec1[pos_i])
                        lead_s = (
                            float(starts_all[cid_i + 1]) - (float(anch1[pos_i]) + float(ft[pos_i]))
                            if (bool(al[pos_i]) and np.isfinite(anch1[pos_i]) and np.isfinite(ft[pos_i]) and cid_i + 1 < len(starts_all))
                            else np.nan
                        )
                        tire_rows.append(
                            {
                                "machine": m,
                                "arm": arm_name,
                                "event": eid,
                                "tire_no": rank_i,
                                "cycle_idx": cid_i,
                                "recipe": str(recs[pos_i]),
                                "t_eff": int(te[pos_i]),
                                "alarm": bool(al[pos_i]),
                                "raw_stat_alarm": bool(out["raw_stat_alarm"][pos_i]),
                                "first_tau_s": float(ft[pos_i]) if np.isfinite(ft[pos_i]) else None,
                                "branch": str(fb[pos_i]),
                                "lead_to_next_s": round(lead_s, 1) if np.isfinite(lead_s) else None,
                                "max_score": round(float(out["max_score"][pos_i]), 3) if np.isfinite(out["max_score"][pos_i]) else None,
                                "threshold": round(float(out["threshold"][pos_i]), 3) if np.isfinite(out["threshold"][pos_i]) else None,
                            }
                        )

                summary_rows.append(
                    {
                        "batch": spec["batch"],
                        "machine": m,
                        "arm": arm_name,
                        "eval_cycles": int(len(ec1)),
                        "ref_scorable": ref_sc,
                        "ref_total": ref_tot,
                        "ref_fa": ref_fa,
                        "ref_fa_per_1000": fa_rate,
                        "max_consec_fa": max_c,
                        "n_switches": n_sw,
                        "switch_first50_fa": sw50,
                        "first_tire_hit": f"{ft_hits}/{len(uniq_evs)}" if uniq_evs else "-",
                        "event_hit": f"{ev_hits}/{len(uniq_evs)}" if uniq_evs else "-",
                        "tire_hit": f"{tire_hits}/{leak_n}" if leak_n else "-",
                        "pinhole_hits": f"{int(np.sum(is_pin & al))}/{int(np.sum(is_pin))}" if np.any(is_pin) else "-",
                        "pending_hits": f"{int(np.sum(is_pend & al))}/{int(np.sum(is_pend))}" if np.any(is_pend) else "-",
                        "cadence_s": r_st["cadence_s"],
                        "phase_shift_s": r_st["phase_shift_s"],
                        "t_eff_med_s": int(np.median(te)),
                        "t_eff_max_s": int(np.max(te)),
                        "refit_trig": r_st["triggered"],
                        "refit_prom": r_st["promoted"],
                        "refit_rej": r_st["rejected"],
                        "refit_logs": json.dumps(r_lg, ensure_ascii=False),
                    }
                )

    df_sum = pd.DataFrame(summary_rows)
    df_ev = pd.DataFrame(event_rows)
    df_tr = pd.DataFrame(tire_rows)
    df_sum.to_csv(OUT_DIR / "b05_gate2_b04_summary.csv", index=False)
    df_ev.to_csv(OUT_DIR / "b05_gate2_b04_events.csv", index=False)
    df_tr.to_csv(OUT_DIR / "b05_gate2_b04_tires.csv", index=False)

    print("\n================ GATE 2 EXPOSED-COUNTEREXAMPLE DIAGNOSTIC (ZERO TUNING) ================")
    cols = [
        "batch", "machine", "arm", "ref_fa", "ref_scorable", "ref_fa_per_1000",
        "max_consec_fa", "switch_first50_fa", "first_tire_hit", "event_hit", "tire_hit",
        "t_eff_med_s", "t_eff_max_s", "refit_prom",
    ]
    print(df_sum[cols].to_string(index=False))
    print("\n--- Per-Event Breakdown (B04 Batch 02) ---")
    print(df_ev.to_string(index=False))
    LOGGER.info("Gate 2 diagnostic completed in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
