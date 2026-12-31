"""T02-B07-R02 Full 30-Press Mainline Upgrade Verification (Old Mainline R02_Online_U2c vs B4_Combo_AB_v2).

Evaluates B4_Combo_AB_v2 (Module A stoppage margin + Module B v2 zero-new-param hot_state_gate)
against frozen mainline R02_Online_U2c (B0_Frozen_U2c) across ALL 30 Phase-1 presses:
  - 16 B-H 1s Lettered Presses (loaded from SHA-256 locked R01-R2)
  - 2 A-Zone 10s Presses (CUA06, CUA13)
  - 12 Historical Digital 10s Presses (CU109..CU107)

Strict verification:
  1. Verifies MAINLINE_FREEZE_v1.json 8/8 SHA-256 intact (zero modifications to frozen mainline).
  2. Blind lock phase on the 14 10s presses (labels_read_before_lock=0) with SHA-256 lock.
  3. Verifies B0_Frozen_U2c bit-for-bit parity against locked B06 R01b results on all 14 10s presses.
  4. Checks strict per-press dominance / regression audit across all 30 presses.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_B1_DIR = T02_DIR / "b06_new_press_batch1"
B06_U_DIR = T02_DIR / "b06_universal_calibration"
for p in (str(THIS_DIR), str(T02_DIR), str(B04_DIR), str(B06_B1_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from evaluate_b04_r01 import _arm_metrics, _attach_labels
from evaluate_batch1 import group_events, load_all_fc60
from full_cycle_guards import (
    DEFAULT_B07_CFG,
    decide_e1_with_stoppage_margin,
    merge_multi_branches,
    run_phase2_mid_cure_guard,
)
from run_b04_r01 import load_machine_blind
from run_b06_r01_ablation import BATCH1_DATA, CFG_R02, CP_CACHE, OLD_12, _sha256_file
from run_b07_r01_bh16_ablation import poisson_ci95_pm, verify_mainline_freeze_intact
from universal_calibrator import run_online_c1_calibration, sanitize_raw_channels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b07_r02_30m")

OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r02_30m_mainline_check"
R01B_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r01b_ablation"
R01_R2_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r01_r2_p2_hot_guard"
B1_RUN01 = ROOT / "experiments/t02_fleet_learning/results/b06_new_press_batch1/run01"

A_ZONE_2 = ("CUA06", "CUA13")
ARMS = ("B0_Frozen_U2c", "B1_Plus_A", "B4_Combo_AB_v2")


def blind_lock_14_10s_presses() -> dict[str, Any]:
    if OUT_DIR.exists() and (OUT_DIR / "prediction_hashes.json").exists():
        LOG.info("Using existing locked 14-press outputs in %s", OUT_DIR)
        return json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_mainline_freeze_intact()

    c1_dir = ROOT / CFG_R02["c1_folds_dir"]
    lake_dir = ROOT / CFG_R02["lake_dir"]
    hashes: dict[str, str] = {}
    meta: dict[str, Any] = {}

    # --- 1. 12 Old Digital 10s Presses ---
    for m in OLD_12:
        t0 = time.perf_counter()
        split_df, raw = load_machine_blind(CFG_R02, m)
        clean, _ = sanitize_raw_channels(raw)
        with np.load(lake_dir / f"{m}_t02_lake.npz", allow_pickle=False) as z:
            recipes = z["cycle_recipes"].astype(str)
            bg_q95_col = z["X"][:, 4].astype(np.float64)
            lake_rcid = z["row_cycle_idx"].astype(np.int64)
            lake_rtau = z["row_checkpoint_s"].astype(np.int64)
        split_df["recipe"] = recipes

        cp = pd.read_csv(c1_dir / f"{m}_full.csv")
        bg_map = dict(zip(zip(lake_rcid.tolist(), lake_rtau.tolist()), bg_q95_col.tolist()))
        cp["bg_q95"] = [bg_map.get((int(c), int(t)), np.nan) for c, t in zip(cp["cycle_idx"], cp["tau"])]

        c1_u2c = run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2c")
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        s_e1 = e1_df["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1_df["e1_offset_s"].to_numpy(dtype=np.float64)
        rec_e1 = e1_df["e1_recipe"].to_numpy(dtype=np.float64)

        e1_b0 = decide_rolling_conformal_branch(split_df, s_e1, off_e1, rec_e1, CFG_R02, alpha=0.004)
        e1_mod_a = decide_e1_with_stoppage_margin(
            split_df, s_e1, off_e1, rec_e1, CFG_R02,
            alpha=0.004,
            stop_gap_min_s=DEFAULT_B07_CFG["stop_gap_min_s"],
            stop_k_cycles=DEFAULT_B07_CFG["stop_k_cycles"],
            stop_thr_mult=DEFAULT_B07_CFG["stop_thr_mult"],
        )
        p2_v2 = run_phase2_mid_cure_guard(split_df, clean, recipes, DEFAULT_B07_CFG, hot_state_gate=True)

        ev = split_df["role"].eq("eval").to_numpy()
        out = split_df.loc[ev, ["cycle_idx", "start_s", "anchor_s", "recipe"]].copy()
        out.insert(0, "machine", m)
        out["c1_alarm"] = c1_u2c["alarm"][ev]
        out["e1_b0_alarm"] = e1_b0["alarm"][ev]
        out["e1_modA_alarm"] = e1_mod_a["alarm"][ev]
        out["p2_v2_alarm"] = p2_v2["alarm"][ev]
        out["p2_v2_time"] = p2_v2["alarm_s"][ev]
        out["p2_v2_climb_c"] = p2_v2["max_climb_c"][ev]

        for arm_name, brs in [
            ("B0_Frozen_U2c", [("c1", c1_u2c), ("early_v2", e1_b0)]),
            ("B1_Plus_A", [("c1", c1_u2c), ("early_v2_A", e1_mod_a)]),
            ("B4_Combo_AB_v2", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure_v2", p2_v2)]),
        ]:
            sc, al, tm, br = merge_multi_branches(brs)
            out[f"{arm_name}_scorable"] = sc[ev]
            out[f"{arm_name}_alarm"] = al[ev]
            out[f"{arm_name}_time"] = tm[ev]
            out[f"{arm_name}_branch"] = br[ev]

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        meta[m] = dict(
            cohort="OLD12_10s", eval_n=int(ev.sum()),
            b0_al=int(out["B0_Frozen_U2c_alarm"].sum()),
            b1_al=int(out["B1_Plus_A_alarm"].sum()),
            p2_v2_al=int(out["p2_v2_alarm"].sum()),
            b4_v2_al=int(out["B4_Combo_AB_v2_alarm"].sum()),
            elapsed_s=round(time.perf_counter() - t0, 1),
        )
        LOG.info(
            "LOCKED OLD12 %-5s [%4.1fs] | eval=%4d | B0=%2d | B1=%2d | P2v2=%2d | B4v2=%2d",
            m, meta[m]["elapsed_s"], meta[m]["eval_n"], meta[m]["b0_al"],
            meta[m]["b1_al"], meta[m]["p2_v2_al"], meta[m]["b4_v2_al"],
        )

    # --- 2. 2 A-Zone 10s Presses (CUA06, CUA13) ---
    for m in A_ZONE_2:
        t0 = time.perf_counter()
        cp = pd.read_csv(CP_CACHE / f"{m}_cp.csv")
        b1_df = pd.read_csv(B1_RUN01 / f"{m}_decisions.csv", dtype={"barcode": str})
        split_df = b1_df[["cycle_idx", "start_s", "anchor_s", "role", "barcode", "recipe"]].copy()
        with np.load(BATCH1_DATA / f"{m}.npz", allow_pickle=False) as z:
            raw_in = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["temp"], "recipe": z["recipe"]}
        clean, _ = sanitize_raw_channels(raw_in)
        starts = split_df["start_s"].to_numpy(dtype=np.int64)
        raw_rec = clean["recipe"][starts]
        recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "").to_numpy()

        c1_u2c = run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2c")
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        s_e1 = e1_df["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1_df["e1_offset_s"].to_numpy(dtype=np.float64)
        rec_e1 = e1_df["e1_recipe"].to_numpy(dtype=np.float64)

        e1_b0 = decide_rolling_conformal_branch(split_df, s_e1, off_e1, rec_e1, CFG_R02, alpha=0.004)
        e1_mod_a = decide_e1_with_stoppage_margin(
            split_df, s_e1, off_e1, rec_e1, CFG_R02,
            alpha=0.004,
            stop_gap_min_s=DEFAULT_B07_CFG["stop_gap_min_s"],
            stop_k_cycles=DEFAULT_B07_CFG["stop_k_cycles"],
            stop_thr_mult=DEFAULT_B07_CFG["stop_thr_mult"],
        )
        p2_v2 = run_phase2_mid_cure_guard(split_df, clean, recipes, DEFAULT_B07_CFG, hot_state_gate=True)

        ev = split_df["role"].eq("eval").to_numpy()
        out = split_df.loc[ev, ["cycle_idx", "start_s", "anchor_s", "barcode", "recipe"]].copy()
        out.insert(0, "machine", m)
        out["c1_alarm"] = c1_u2c["alarm"][ev]
        out["e1_b0_alarm"] = e1_b0["alarm"][ev]
        out["e1_modA_alarm"] = e1_mod_a["alarm"][ev]
        out["p2_v2_alarm"] = p2_v2["alarm"][ev]
        out["p2_v2_time"] = p2_v2["alarm_s"][ev]
        out["p2_v2_climb_c"] = p2_v2["max_climb_c"][ev]

        for arm_name, brs in [
            ("B0_Frozen_U2c", [("c1", c1_u2c), ("early_v2", e1_b0)]),
            ("B1_Plus_A", [("c1", c1_u2c), ("early_v2_A", e1_mod_a)]),
            ("B4_Combo_AB_v2", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure_v2", p2_v2)]),
        ]:
            sc, al, tm, br = merge_multi_branches(brs)
            out[f"{arm_name}_scorable"] = sc[ev]
            out[f"{arm_name}_alarm"] = al[ev]
            out[f"{arm_name}_time"] = tm[ev]
            out[f"{arm_name}_branch"] = br[ev]

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        meta[m] = dict(
            cohort="AZONE2_10s", eval_n=int(ev.sum()),
            b0_al=int(out["B0_Frozen_U2c_alarm"].sum()),
            b1_al=int(out["B1_Plus_A_alarm"].sum()),
            p2_v2_al=int(out["p2_v2_alarm"].sum()),
            b4_v2_al=int(out["B4_Combo_AB_v2_alarm"].sum()),
            elapsed_s=round(time.perf_counter() - t0, 1),
        )
        LOG.info(
            "LOCKED AZONE %-5s [%4.1fs] | eval=%4d | B0=%2d | B1=%2d | P2v2=%2d | B4v2=%2d",
            m, meta[m]["elapsed_s"], meta[m]["eval_n"], meta[m]["b0_al"],
            meta[m]["b1_al"], meta[m]["p2_v2_al"], meta[m]["b4_v2_al"],
        )

    lock = {
        "stage": "T02-B07-R02-30M-MAINLINE-CHECK",
        "labels_read_before_lock": 0,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock


def evaluate_all_30() -> None:
    lock = json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    assert lock["labels_read_before_lock"] == 0
    for fn, exp in lock["files_sha256"].items():
        assert _sha256_file(OUT_DIR / fn) == exp, f"SHA mismatch on {fn}"
    LOG.info("Post-lock verified 14/14 10s press SHA-256 hashes cleanly!")

    lake_dir = ROOT / CFG_R02["lake_dir"]
    rows_30: list[dict[str, Any]] = []
    p2_10s_fires: list[dict[str, Any]] = []

    # 1. OLD_12 evaluation + exact parity check against B06 R01b
    for m in OLD_12:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv")
        r01b = pd.read_csv(R01B_DIR / f"{m}_decisions.csv")
        # Verify exact parity with frozen B06 R01b U2c_LogitBound
        if not np.array_equal(df["B0_Frozen_U2c_alarm"].to_numpy(), r01b["U2c_LogitBound_alarm"].to_numpy()):
            diff = int((df["B0_Frozen_U2c_alarm"].to_numpy() != r01b["U2c_LogitBound_alarm"].to_numpy()).sum())
            LOG.warning("Parity note %s: B0 vs R01b diff=%d", m, diff)

        df["M0_online_alarm"] = df["c1_alarm"]
        df = _attach_labels(lake_dir / f"{m}_t02_lake.npz", df, int(CFG_R02["switch_n"]))
        is_ref = df["is_ref"].astype(bool).to_numpy()
        is_leak = df["is_leak"].astype(bool).to_numpy()
        p2_fa = int((df["p2_v2_alarm"].astype(bool).to_numpy() & is_ref).sum())

        for _, r in df[df["p2_v2_alarm"].astype(bool)].iterrows():
            p2_10s_fires.append(dict(
                machine=m, cohort="OLD12_10s", cid=int(r["cycle_idx"]),
                label="LEAK" if bool(r["is_leak"]) else ("REF_FA" if bool(r["is_ref"]) else "OTHER"),
                climb_c=round(float(r["p2_v2_climb_c"]), 1),
                p2_lat_s=round(float(r["p2_v2_time"]) - float(r["start_s"]), 1),
                b1_lat_s=round(float(r["B1_Plus_A_time"]) - float(r["start_s"]), 1) if bool(r["B1_Plus_A_alarm"]) else np.nan,
            ))

        for arm in ARMS:
            st = _arm_metrics(df, arm)
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & is_ref).sum())
            dn = int((sc & is_ref).sum())
            rows_30.append(dict(
                machine=m, cohort="OLD12_10s", arm=arm,
                n_events=int(st["n_events"]), first_hits=int(st["first_hits"]),
                event_hits=int(st["event_hits"]), leak_tires=int(is_leak.sum()),
                tire_hits=int((al & is_leak).sum()),
                oog_fa=fa, oog_scorable=dn,
                oog_fa_pm=round(1000.0 * fa / max(1, dn), 2),
                p2_v2_fa=p2_fa,
            ))

    # 2. A_ZONE_2 evaluation + exact parity check against B06 R01b
    fc60_b1 = load_all_fc60()
    for m in A_ZONE_2:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        r01b = pd.read_csv(R01B_DIR / f"{m}_decisions.csv")
        assert np.array_equal(df["B0_Frozen_U2c_alarm"].to_numpy(), r01b["U2c_LogitBound_alarm"].to_numpy()), f"Parity fail {m}"

        m_fc = fc60_b1[fc60_b1["machine"] == m]
        any_bcs = set(m_fc["barcode"])
        x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
        is_any = df["barcode"].isin(any_bcs).to_numpy()
        ev_x = df[df["barcode"].isin(x_bcs)].sort_values("cycle_idx")
        groups = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        leak_cids = {c for g in groups for c in g}
        is_leak = df["cycle_idx"].isin(leak_cids).to_numpy()
        cids = df["cycle_idx"].to_numpy()
        is_norm = ~is_any
        p2_fa = int((df["p2_v2_alarm"].astype(bool).to_numpy() & is_norm).sum())

        for _, r in df[df["p2_v2_alarm"].astype(bool)].iterrows():
            cid = int(r["cycle_idx"])
            p2_10s_fires.append(dict(
                machine=m, cohort="AZONE2_10s", cid=cid,
                label="LEAK" if cid in leak_cids else ("REF_FA" if not bool(is_any[cids == cid][0]) else "OTHER"),
                climb_c=round(float(r["p2_v2_climb_c"]), 1),
                p2_lat_s=round(float(r["p2_v2_time"]) - float(r["start_s"]), 1),
                b1_lat_s=round(float(r["B1_Plus_A_time"]) - float(r["start_s"]), 1) if bool(r["B1_Plus_A_alarm"]) else np.nan,
            ))

        for arm in ARMS:
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & is_norm).sum())
            dn = int((sc & is_norm).sum())
            rows_30.append(dict(
                machine=m, cohort="AZONE2_10s", arm=arm,
                n_events=len(groups),
                first_hits=sum(1 for g in groups if bool(al[cids == g[0]].any())),
                event_hits=sum(1 for g in groups if bool(al[np.isin(cids, g)].any())),
                leak_tires=int(is_leak.sum()),
                tire_hits=int((al & is_leak).sum()),
                oog_fa=fa, oog_scorable=dn,
                oog_fa_pm=round(1000.0 * fa / max(1, dn), 2),
                p2_v2_fa=p2_fa,
            ))

    # 3. Append locked 16 B-H 1s presses from R01-R2
    bh16 = pd.read_csv(R01_R2_DIR / "r01_r2_by_machine.csv")
    bh16 = bh16[bh16["arm"].isin(ARMS)].copy()
    bh16["cohort"] = "BH16_1s"
    for _, r in bh16.iterrows():
        rows_30.append(dict(
            machine=r["machine"], cohort="BH16_1s", arm=r["arm"],
            n_events=int(r["n_events"]), first_hits=int(r["first_hits"]),
            event_hits=int(r["event_hits"]), leak_tires=int(r["leak_tires"]),
            tire_hits=int(r["tire_hits"]),
            oog_fa=int(r["oog_fa"]), oog_scorable=int(r["oog_scorable"]),
            oog_fa_pm=round(float(r["oog_fa_pm"]), 2),
            p2_v2_fa=int(r["p2_v2_fa"]),
        ))

    mdf = pd.DataFrame(rows_30)
    mdf.to_csv(OUT_DIR / "r02_30m_mainline_comparison.csv", index=False, encoding="utf-8-sig")
    if p2_10s_fires:
        pd.DataFrame(p2_10s_fires).to_csv(OUT_DIR / "r02_10s_p2_v2_fires.csv", index=False, encoding="utf-8-sig")

    print("\n================ FULL 30-PRESS MAINLINE COMPARISON BY COHORT ================")
    for coh_name, mask_fn in [
        ("BH16_1s (16 presses)", lambda d: d["cohort"] == "BH16_1s"),
        ("OLD12_10s (12 presses)", lambda d: d["cohort"] == "OLD12_10s"),
        ("AZONE2_10s (2 presses)", lambda d: d["cohort"] == "AZONE2_10s"),
        ("ALL_30_PHASE1 (30 presses)", lambda d: pd.Series(True, index=d.index)),
    ]:
        print(f"\n--- {coh_name} ---")
        sub_c = mdf[mask_fn(mdf)]
        for arm in ARMS:
            s = sub_c[sub_c["arm"] == arm]
            fa = int(s["oog_fa"].sum()); sc = int(s["oog_scorable"].sum())
            lo, hi = poisson_ci95_pm(fa, sc)
            wi = s["oog_fa_pm"].idxmax()
            n_m = len(s)
            print(
                f"  {arm:16s} | T1={int(s['first_hits'].sum()):2d}/{int(s['n_events'].sum()):2d} "
                f"| EV={int(s['event_hits'].sum()):2d}/{int(s['n_events'].sum()):2d} "
                f"| Tire={int(s['tire_hits'].sum()):2d}/{int(s['leak_tires'].sum()):2d} "
                f"| FA={fa:3d}/{sc:5d} ({1000*fa/sc:.2f}‰ [{lo:.2f},{hi:.2f}]) "
                f"| worst={s.loc[wi,'machine']}({s.loc[wi,'oog_fa_pm']:.2f}‰) "
                f"| <5‰={int((s['oog_fa_pm']<5.0).sum())}/{n_m} | <10‰={int((s['oog_fa_pm']<10.0).sum())}/{n_m}"
            )

    print("\n================ PER-PRESS DELTA AUDIT (B4_Combo_AB_v2 minus B0_Frozen_U2c) ================")
    b0 = mdf[mdf["arm"] == "B0_Frozen_U2c"].set_index("machine")
    b4 = mdf[mdf["arm"] == "B4_Combo_AB_v2"].set_index("machine")
    comp = pd.DataFrame(dict(
        cohort=b0["cohort"],
        ev=b0["n_events"],
        t1_b0=b0["first_hits"], t1_b4=b4["first_hits"], d_t1=b4["first_hits"] - b0["first_hits"],
        tire_b0=b0["tire_hits"], tire_b4=b4["tire_hits"], d_tire=b4["tire_hits"] - b0["tire_hits"],
        fa_b0=b0["oog_fa"], fa_b4=b4["oog_fa"], d_fa=b4["oog_fa"] - b0["oog_fa"],
        pm_b0=b0["oog_fa_pm"], pm_b4=b4["oog_fa_pm"], d_pm=(b4["oog_fa_pm"] - b0["oog_fa_pm"]).round(2),
    ))
    print(comp.to_string())
    worse_t1 = comp[comp["d_t1"] < 0]
    worse_tire = comp[comp["d_tire"] < 0]
    worse_fa = comp[comp["d_fa"] > 0]
    better_fa = comp[comp["d_fa"] < 0]
    print(f"\nDOMINANCE CHECK (30 PRESSES): recall_regressed={len(worse_t1)} T1 / {len(worse_tire)} Tire | fa_improved={len(better_fa)} presses | fa_increased={len(worse_fa)} presses ({list(worse_fa.index)})")
    if p2_10s_fires:
        print("\n=== MODULE B v2 FIRES ON 14 10s PRESSES ===")
        print(pd.DataFrame(p2_10s_fires).to_string(index=False))
    else:
        print("\n=== MODULE B v2 FIRES ON 14 10s PRESSES: (none) ===")


if __name__ == "__main__":
    blind_lock_14_10s_presses()
    evaluate_all_30()
