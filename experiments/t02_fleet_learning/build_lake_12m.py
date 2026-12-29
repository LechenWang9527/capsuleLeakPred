"""T02 / B01: Build Unified 12-Machine Causal Multi-Channel Residual Lake & Physical Ceiling Audit.

Covers ALL 12 locally verified non-pinhole machines (43,118 total cycles, 36 events / 59 tires):
  - Legacy 3: CU109, CU119, CU308 (all November events verified non-pinhole in daily ledger)
  - New 5 multi-recipe: CU914, CU920, CU214, CU421, CU511
  - B04 4 machines: CU512, CU809, CU215, CU107
Excludes sealed CU410, isolated CU412, all confirmed pinhole tires, and CU215 pending #3356.

Saves compressed per-machine causal feature + waveform lake under data/interim/t02_dataset/
and writes a comprehensive physical observability ceiling audit to experiments/t02_fleet_learning/results/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B05_DIR = PROJECT_ROOT / "experiments" / "b05_cadence_adaptive"
B03_V2_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v2"
B03_V1_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1"
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"

for p in (str(EXP_DIR), str(B05_DIR), str(B03_V2_DIR), str(B03_V1_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
import run_benchmark as bm  # noqa: E402
import run_regression_and_ablation as ra  # noqa: E402
from policy_v2 import apply_fit_head_integrity_gate  # noqa: E402
from run_b05_gate2_b04_check import B04_SPECS, load_b04_machine_bundle  # noqa: E402
from features_t02 import build_machine_causal_feature_table  # noqa: E402
from capsule_leak_pred.evaluation.h_timely_v5 import _h0_matrix_max  # noqa: E402
from capsule_leak_pred.evaluation.transfer_v3 import split_telemetry_and_labels_v3  # noqa: E402

LOGGER = logging.getLogger("t02_b01_lake")
LAKE_DIR = PROJECT_ROOT / "data" / "interim" / "t02_dataset"
OUT_DIR = EXP_DIR / "results"
SECONDS_PER_DAY = 86400


def _load_setpoint_if_available(machine: str, expected_len: int) -> np.ndarray | None:
    npz_path = bm.CACHE_DIR / f"{machine}.npz"
    if npz_path.is_file():
        z = np.load(npz_path)
        if "setpoint" in z.files and len(z["setpoint"]) == expected_len:
            return z["setpoint"].astype(np.float64)
    return None


def load_all_12_bundles(core_cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    bundles: list[tuple[str, dict[str, Any]]] = []
    for mc in ra.LEGACY_MACHINES:
        b = ra.load_legacy_bundle(mc, core_cfg)
        b["is_pending"] = np.zeros(len(b["tel"].starts), dtype=bool)
        bundles.append(("legacy_3", b))
    for mc in bm.MACHINE_CONFIGS:
        b = bm.load_machine_bundle(mc, core_cfg)
        b["is_pending"] = np.zeros(len(b["tel"].starts), dtype=bool)
        bundles.append(("new_5_multi_recipe", b))
    for spec in B04_SPECS:
        b, _ = load_b04_machine_bundle(spec, core_cfg)
        bundles.append((spec["batch"], b))
    return bundles


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    LAKE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfgs, _ = b02_run.load_snapshot_configs(B02_DIR / "snapshot")
    core_cfg = cfgs["joint_core.yaml"]
    v5_cfg = cfgs["h_timely_v5.yaml"]
    seg_b = bm.load_existing_seg_b_detector()

    bundles = load_all_12_bundles(core_cfg)
    manifest: list[dict[str, Any]] = []
    ceiling_rows: list[dict[str, Any]] = []
    feature_names_ref: list[str] | None = None

    for fold_id, (cohort, b) in enumerate(bundles, start=1):
        m = b["machine"]
        tel = b["tel"]
        days = tel.days
        starts = tel.starts
        n_c = len(starts)
        fit_end = int(b["mcfg"]["fit_end_day"])
        cal_end = int(b["mcfg"]["cal_end_day"])
        anon = f"T02L{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon, core_cfg)
        LOGGER.info("=== T02/B01 Machine %d/12: %s (%s, cycles=%d) ===", fold_id, m, cohort, n_c)

        with bm.bind_exhaust_detector(seg_b):
            fit_sb, _, post_sb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            fit_clean, _ = apply_fit_head_integrity_gate(
                fit_sb, blind_tel.starts, blind_tel.pressure, seg_b, core_cfg, min_fit_t0_s=450
            )
            all_mask = np.ones(n_c, dtype=bool)
            _, all_cids, all_anch, all_sm, all_vm, _ = bm.score_cycles_with_fit(
                blind_tel, anon, fold_id, fit_clean, all_mask, core_cfg, v5_cfg
            )
            # Align to full 0..n_c-1 cycle array
            anch_full = np.full(n_c, np.nan, dtype=np.float64)
            smat_full = np.full((n_c, all_sm.shape[1]), np.nan, dtype=np.float64)
            vmat_full = np.zeros((n_c, all_vm.shape[1]), dtype=bool)
            anch_full[all_cids] = all_anch
            smat_full[all_cids] = all_sm
            vmat_full[all_cids] = all_vm

            # Reproduce exact cal/eval split boundary from T01 for apples-to-apples comparison
            is_p = np.isin(all_cids, np.flatnonzero(post_sb))
            pc1 = all_cids[is_p]
            pmax1 = _h0_matrix_max(all_sm[is_p], all_vm[is_p])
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
            cal_cids = pc1[cs1["cal_submask"]]
            eval_cids = pc1[cs1["eval_submask"]]

        split_role = np.full(n_c, "excluded", dtype=object)
        split_role[fit_clean] = "fit"
        split_role[cal_cids] = "cal"
        split_role[eval_cids] = "eval"

        # Mark +/-6h buffer around confirmed leaks so negative training pool stays uncontaminated
        is_leak = np.asarray(b["is_leak"], dtype=bool)
        is_pin = np.asarray(b["is_pin"], dtype=bool)
        is_pend = np.asarray(b["is_pending"], dtype=bool)
        is_ref = np.asarray(b["is_ref"], dtype=bool)
        near_leak_buf = np.zeros(n_c, dtype=bool)
        for lc in np.flatnonzero(is_leak | is_pin | is_pend):
            t_lc = int(starts[int(lc)])
            near_leak_buf |= (~is_leak) & (np.abs(starts - t_lc) <= 6 * 3600)

        sp = _load_setpoint_if_available(m, len(tel.temp))
        tbl = build_machine_causal_feature_table(
            machine=m,
            temp=tel.temp,
            pressure=tel.pressure,
            valve=tel.valve,
            starts=starts,
            days=days,
            anchor_sec=anch_full,
            recipes=b["recipes"],
            fpca_smat=smat_full,
            fpca_vmat=vmat_full,
            fit_end_day=fit_end,
            setpoint=sp,
        )
        if feature_names_ref is None:
            feature_names_ref = tbl["feature_names"]
        else:
            assert feature_names_ref == tbl["feature_names"]

        # Save per-machine lake .npz cleanly
        np.savez_compressed(
            LAKE_DIR / f"{m}_t02_lake.npz",
            row_cycle_idx=tbl["cycle_idx"],
            row_checkpoint_s=tbl["checkpoint_s"],
            X=tbl["X"],
            W=tbl["W"],
            cycle_starts=starts,
            cycle_days=days,
            cycle_anchor_sec=anch_full,
            cycle_recipes=np.asarray(b["recipes"], dtype=str),
            cycle_event_ids=np.asarray(b["event_ids"], dtype=str),
            cycle_is_leak=is_leak,
            cycle_is_pin=is_pin,
            cycle_is_pending=is_pend,
            cycle_is_ref=is_ref,
            cycle_near_leak_buf=near_leak_buf,
            cycle_split_role=np.asarray(split_role, dtype=str),
            cycle_t_quiet=tbl["cycle_t_quiet"],
            cadence_s=np.array([tbl["cadence_s"]], dtype=np.float64),
            phase_shift_s=np.array([tbl["phase_shift_s"]], dtype=np.int64),
        )

        # Physical Observability Ceiling Audit on EVERY confirmed leak tire in eval
        fn = tbl["feature_names"]
        X_df = pd.DataFrame(tbl["X"], columns=fn)
        X_df["cycle_idx"] = tbl["cycle_idx"]
        X_df["cp"] = tbl["checkpoint_s"]

        eval_leaks = np.flatnonzero(is_leak & (split_role == "eval"))
        eval_refs = set(np.flatnonzero(is_ref & (split_role == "eval")).tolist())
        # Max feature per cycle across checkpoints <= 60s for ceiling check
        audit_feats = [
            "z_loc_max", "excess_max_q95env", "z_short_max", "fpca_z_long",
            "p2_v_z_short", "p2_p_z_short", "p3_v_z_short", "p_at_15s_z_short", "ramp_v_z_short",
        ]
        # Aggregate per-cycle max absolute/positive signal for quick observability check
        by_c = X_df.groupby("cycle_idx")[audit_feats].max()
        ref_pool = by_c.loc[by_c.index.isin(eval_refs)]

        for lc in eval_leaks:
            eid = str(b["event_ids"][lc])
            ev_all = np.flatnonzero(b["event_ids"] == eid)
            ev_all = ev_all[np.argsort(starts[ev_all])]
            t_no = int(np.where(ev_all == lc)[0][0]) + 1
            if lc not in by_c.index:
                ceiling_rows.append({"machine": m, "event": eid, "tire_no": t_no, "cycle_idx": int(lc), "scorable": False})
                continue
            r_lc = by_c.loc[lc]
            row_a: dict[str, Any] = {
                "machine": m,
                "cohort": cohort,
                "event": eid,
                "tire_no": t_no,
                "cycle_idx": int(lc),
                "t_quiet_s": int(tbl["cycle_t_quiet"][lc]),
                "scorable": True,
            }
            best_pct = 1.0
            best_feat = ""
            for f_name in audit_feats:
                v = float(r_lc[f_name]) if np.isfinite(r_lc[f_name]) else np.nan
                col = ref_pool[f_name].dropna()
                if np.isfinite(v) and len(col) >= 50:
                    # Two-sided for pressure/valve, upper-sided for temp/fpca
                    if f_name in ("z_loc_max", "excess_max_q95env", "z_short_max", "fpca_z_long"):
                        p_val = float((col >= v).sum() + 1) / float(len(col) + 1)
                    else:
                        p_hi = float((col >= v).sum() + 1) / float(len(col) + 1)
                        p_lo = float((col <= v).sum() + 1) / float(len(col) + 1)
                        p_val = 2.0 * min(p_hi, p_lo)
                    row_a[f"{f_name}_val"] = round(v, 2)
                    row_a[f"{f_name}_p"] = round(p_val, 5)
                    if p_val < best_pct:
                        best_pct = p_val
                        best_feat = f_name
            row_a["best_univar_p"] = round(best_pct, 5)
            row_a["best_univar_feat"] = best_feat
            row_a["observable_at_5pm"] = bool(best_pct <= 0.005)
            ceiling_rows.append(row_a)

        manifest.append(
            {
                "machine": m,
                "cohort": cohort,
                "total_cycles": n_c,
                "fit_cycles": int(np.sum(split_role == "fit")),
                "cal_cycles": int(np.sum(split_role == "cal")),
                "eval_cycles": int(np.sum(split_role == "eval")),
                "eval_ref_cycles": int(np.sum(is_ref & (split_role == "eval"))),
                "eval_leak_events": int(len(set(b["event_ids"][eval_leaks].tolist()))),
                "eval_leak_tires": int(len(eval_leaks)),
                "isolated_pinhole": int(np.sum(is_pin)),
                "isolated_pending": int(np.sum(is_pend)),
                "lake_rows": int(len(tbl["cycle_idx"])),
                "cadence_s": round(float(tbl["cadence_s"]), 2),
                "phase_shift_s": int(tbl["phase_shift_s"]),
                "t_quiet_med_s": int(np.median(tbl["cycle_t_quiet"][eval_cids])),
                "has_setpoint": bool(sp is not None),
            }
        )

    meta = {
        "feature_names": feature_names_ref,
        "n_features": len(feature_names_ref or []),
        "machines": manifest,
    }
    (LAKE_DIR / "lake_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    df_man = pd.DataFrame(manifest)
    df_man.to_csv(OUT_DIR / "t02_b01_12m_manifest.csv", index=False)
    df_ceil = pd.DataFrame(ceiling_rows)
    df_ceil.to_csv(OUT_DIR / "t02_b01_ceiling_audit.csv", index=False)

    print("\n================ T02/B01 12-MACHINE LAKE SUMMARY ================")
    print(df_man[["machine", "cohort", "total_cycles", "eval_cycles", "eval_leak_events", "eval_leak_tires", "lake_rows", "t_quiet_med_s", "has_setpoint"]].to_string(index=False))
    print(f"\nTOTAL across 12 machines: cycles={int(df_man['total_cycles'].sum())}, eval={int(df_man['eval_cycles'].sum())}, events={int(df_man['eval_leak_events'].sum())}, tires={int(df_man['eval_leak_tires'].sum())}, lake_rows={int(df_man['lake_rows'].sum())}")

    print("\n================ PHYSICAL OBSERVABILITY CEILING AUDIT (59 LEAK TIRES) ================")
    n_obs = int(df_ceil["observable_at_5pm"].sum())
    print(f"Tires with >=1 causal feature at p <= 5‰ (univariate): {n_obs}/{len(df_ceil)}")
    non_obs = df_ceil[~df_ceil["observable_at_5pm"]]
    print(f"\nTires NOT reaching p <= 5‰ on any single causal channel ({len(non_obs)} tires):")
    show_c = ["machine", "event", "tire_no", "cycle_idx", "t_quiet_s", "best_univar_p", "best_univar_feat", "z_loc_max_val", "fpca_z_long_val", "p2_v_z_short_val"]
    print(non_obs[[c for c in show_c if c in non_obs.columns]].to_string(index=False))
    LOGGER.info("T02/B01 lake built in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
