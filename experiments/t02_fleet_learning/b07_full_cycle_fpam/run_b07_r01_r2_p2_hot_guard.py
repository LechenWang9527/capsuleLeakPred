"""T02-B07-R01-R2 Blind Validation of Module B v2 (Zero-New-Hyperparameter Hot-State Gate).

Strictly isolated under experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r01_r2_p2_hot_guard/
(never touches frozen MAINLINE_FREEZE_v1.json or locked R01 outputs).

Protocol:
  1. Verifies MAINLINE_FREEZE_v1.json 8/8 SHA-256 intact.
  2. Blind lock phase (labels_read_before_lock = 0):
     - Runs B0_Frozen_U2c, B1_Plus_A, B4_Combo_AB_v1 (R01 parity check),
       B2_Plus_B_v2 (hot_state_gate=True), and B4_Combo_AB_v2 (Module A + Module B v2)
       across all 16 B-H 1s lettered presses.
     - Persists 16/16 per-machine decision CSVs and prediction_hashes.json.
  3. Post-lock evaluation:
     - Verifies 16/16 SHA-256 lock hashes AND bit-for-bit parity of B0/B1/B4_v1 against R01.
     - Evaluates 16-press totals, 11-press exact head-to-head vs Factory FAW,
       standalone Module B v2 FA rate, and mid-cure early-warning lead times.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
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
from evaluate_batch1 import group_events
from full_cycle_guards import (
    DEFAULT_B07_CFG,
    decide_e1_with_stoppage_margin,
    merge_multi_branches,
    run_phase2_mid_cure_guard,
)
from read_case_curves import MODEL, RUN
from run_b06_r01_ablation import CFG_R02, _sha256_file
from run_b06_r03_batch2_blind import load_fc60_for_batch2, load_small_hole_table
from run_b07_r01_bh16_ablation import (
    BH_16,
    OUT_DIR as R01_OUT_DIR,
    get_bh16_specs,
    poisson_ci95_pm,
    verify_mainline_freeze_intact,
)
from run_batch1_blind import _cycle_faw_stats
from universal_calibrator import run_online_c1_calibration, sanitize_raw_channels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b07_r01_r2")

OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r01_r2_p2_hot_guard"
CACHE_DIR = ROOT / "data/interim/t02_dataset/b07_bh16_lomo_cache"

ARMS = (
    "B0_Frozen_U2c",
    "B1_Plus_A",
    "B4_Combo_AB_v1",
    "B2_Plus_B_v2",
    "B4_Combo_AB_v2",
)


def _load_cached_blind_bundle(
    machine: str,
    spec: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Load strictly label-free blind cache (already generated in R01 with 0 label reads)."""
    cnpz = np.load(CACHE_DIR / f"{machine}_blind_c1_features.npz", allow_pickle=False)
    n = len(cnpz["cycle_starts"])
    split_df = pd.DataFrame(dict(
        cycle_idx=np.arange(n, dtype=np.int64),
        start_s=cnpz["cycle_starts"].astype(np.int64),
        anchor_s=cnpz["cycle_anchor_s"].astype(np.float64),
        role=cnpz["cycle_role"].astype(str),
        barcode=cnpz["cycle_barcode"].astype(str),
        recipe=cnpz["cycle_recipe"].astype(str),
    ))
    cp = pd.DataFrame(dict(
        cycle_idx=cnpz["row_cycle_idx"].astype(np.int64),
        tau=cnpz["row_checkpoint_s"].astype(np.int64),
        score=cnpz["row_c1_10s_score"].astype(np.float64),
        eligible=cnpz["row_eligible"].astype(bool),
        physical=cnpz["row_physical"].astype(bool),
        rise=cnpz["row_rise"].astype(np.float64),
        excess=cnpz["row_excess"].astype(np.float64),
        bg_q95=cnpz["row_bg_q95"].astype(np.float64),
    ))
    recipes = cnpz["cycle_recipe"].astype(str)

    with np.load(spec["npz"], allow_pickle=False) as z:
        raw_in = {
            "barcode": z["barcode"],
            "pressure": z["pressure"],
            "temp": z[spec["tkey"]],
            "recipe": z["recipe"] if "recipe" in z.files else None,
            "setpoint": z["setpoint"] if "setpoint" in z.files else None,
        }
    clean, _ = sanitize_raw_channels(raw_in)
    return split_df, cp, recipes, clean


def blind_lock_phase() -> dict[str, Any]:
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite locked R01-R2 dir: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_mainline_freeze_intact()

    # Double-check frozen c1.model SHA-256
    assert hashlib.sha256((MODEL / "c1.model").read_bytes()).hexdigest() == RUN["model_sha256"]

    specs = get_bh16_specs()
    hashes: dict[str, str] = {}
    meta: dict[str, Any] = {}

    for m in BH_16:
        t0 = time.perf_counter()
        split_df, cp, recipes, clean = _load_cached_blind_bundle(m, specs[m])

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

        p2_v1 = run_phase2_mid_cure_guard(split_df, clean, recipes, DEFAULT_B07_CFG, hot_state_gate=False)
        p2_v2 = run_phase2_mid_cure_guard(split_df, clean, recipes, DEFAULT_B07_CFG, hot_state_gate=True)

        ev = split_df["role"].eq("eval").to_numpy()
        out = split_df.loc[ev, ["cycle_idx", "start_s", "anchor_s", "barcode", "recipe"]].copy()
        out.insert(0, "machine", m)
        out["c1_alarm"] = c1_u2c["alarm"][ev]
        out["e1_modA_alarm"] = e1_mod_a["alarm"][ev]
        out["p2_v1_alarm"] = p2_v1["alarm"][ev]
        out["p2_v2_alarm"] = p2_v2["alarm"][ev]
        out["p2_v2_time"] = p2_v2["alarm_s"][ev]
        out["p2_v2_climb_c"] = p2_v2["max_climb_c"][ev]
        out["p2_v2_hot_thr_c"] = p2_v2["hot_thr_c"][ev]

        arm_defs = [
            ("B0_Frozen_U2c", [("c1", c1_u2c), ("early_v2", e1_b0)]),
            ("B1_Plus_A", [("c1", c1_u2c), ("early_v2_A", e1_mod_a)]),
            ("B4_Combo_AB_v1", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure_v1", p2_v1)]),
            ("B2_Plus_B_v2", [("c1", c1_u2c), ("early_v2", e1_b0), ("mid_cure_v2", p2_v2)]),
            ("B4_Combo_AB_v2", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure_v2", p2_v2)]),
        ]
        for arm_name, brs in arm_defs:
            sc, al, tm, br = merge_multi_branches(brs)
            out[f"{arm_name}_scorable"] = sc[ev]
            out[f"{arm_name}_alarm"] = al[ev]
            out[f"{arm_name}_time"] = tm[ev]
            out[f"{arm_name}_branch"] = br[ev]

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        meta[m] = {
            "batch": specs[m]["batch"],
            "eval_n": int(ev.sum()),
            "p2_v1_al": int(out["p2_v1_alarm"].sum()),
            "p2_v2_al": int(out["p2_v2_alarm"].sum()),
            "b4_v2_al": int(out["B4_Combo_AB_v2_alarm"].sum()),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        LOG.info(
            "LOCKED %-5s [%4.1fs] | eval=%4d | P2_v1=%2d -> P2_v2=%2d | B4_v2_tot=%2d",
            m, meta[m]["elapsed_s"], meta[m]["eval_n"],
            meta[m]["p2_v1_al"], meta[m]["p2_v2_al"], meta[m]["b4_v2_al"],
        )

    lock = {
        "stage": "T02-B07-R01-R2",
        "scope": "16 B-H 1s lettered presses",
        "hot_state_gate": True,
        "new_hyperparameters_added": 0,
        "labels_read_before_lock": 0,
        "frozen_c1_sha256": RUN["model_sha256"],
        "b07_cfg": DEFAULT_B07_CFG,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Locked 16/16 R01-R2 blind decisions cleanly (labels_read_before_lock=0)")
    return lock


def evaluate_post_lock() -> None:
    lock = json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    assert lock["labels_read_before_lock"] == 0
    for fn, exp in lock["files_sha256"].items():
        assert _sha256_file(OUT_DIR / fn) == exp, f"SHA mismatch on {fn}"
    LOG.info("Post-lock verified 16/16 SHA-256 hashes cleanly!")

    specs = get_bh16_specs()
    fc60 = load_fc60_for_batch2(BH_16)
    sh_map = load_small_hole_table(BH_16)
    tgt_pt = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()

    m_rows: list[dict[str, Any]] = []
    lead_rows: list[dict[str, Any]] = []
    p2_v1_fa_tot = 0
    p2_v2_fa_tot = 0
    norm_tot = 0

    for m in BH_16:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        # Bit-for-bit parity verification against locked R01
        r01_df = pd.read_csv(R01_OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        assert np.array_equal(df["B0_Frozen_U2c_alarm"].to_numpy(), r01_df["B0_Frozen_U2c_alarm"].to_numpy()), f"B0 mismatch {m}"
        assert np.array_equal(df["B1_Plus_A_alarm"].to_numpy(), r01_df["B1_Plus_A_alarm"].to_numpy()), f"B1 mismatch {m}"
        assert np.array_equal(df["B4_Combo_AB_v1_alarm"].to_numpy(), r01_df["B4_Combo_AB_alarm"].to_numpy()), f"B4_v1 mismatch {m}"

        ep = pd.Timestamp(specs[m]["epoch"])
        df["date"] = (ep + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d")

        if m in ("CUG07", "CUF02", "CUC02"):
            tsub = tgt_pt[tgt_pt["machine"] == m].sort_values("order")
            t_all = set(tsub["cycle_idx"].astype(int))
            is_any = df["cycle_idx"].isin(t_all).to_numpy()
            groups = [tsub["cycle_idx"].astype(int).tolist()]
        else:
            m_fc = fc60[fc60["machine"] == m]
            any_bcs = set(m_fc["barcode"])
            x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
            is_any = df["barcode"].isin(any_bcs).to_numpy()
            ev_x = df[df["barcode"].isin(x_bcs)].sort_values("cycle_idx")
            all_grps = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
            sh_notes = sh_map.get(m, [])
            groups = []
            for g in all_grps:
                d0 = df.loc[df["cycle_idx"] == g[0], "date"].iloc[0]
                is_pin = any(x["date"] and abs((pd.Timestamp(d0) - pd.Timestamp(x["date"])).days) <= 1 for x in sh_notes)
                if not is_pin:
                    groups.append(g)

        nonpin_cids = {c for g in groups for c in g}
        is_nonpin = df["cycle_idx"].isin(nonpin_cids).to_numpy()
        cids = df["cycle_idx"].to_numpy()
        is_norm = ~is_any

        # Check FAW if present
        with np.load(specs[m]["npz"], allow_pickle=False) as z:
            has_faw = "faw" in z.files
            if has_faw:
                faw_arr = z["faw"].astype(np.float32)
                cnpz = np.load(CACHE_DIR / f"{m}_blind_c1_features.npz", allow_pickle=False)
                faw_al_all, faw_t_all = _cycle_faw_stats(faw_arr, cnpz["cycle_starts"], len(faw_arr))
                faw_al = faw_al_all[cids]
                faw_t = faw_t_all[cids]
            else:
                faw_al = faw_t = None

        p2_v1_fa = int((df["p2_v1_alarm"].astype(bool).to_numpy() & is_norm).sum())
        p2_v2_fa = int((df["p2_v2_alarm"].astype(bool).to_numpy() & is_norm).sum())
        p2_v1_fa_tot += p2_v1_fa
        p2_v2_fa_tot += p2_v2_fa
        norm_tot += int(is_norm.sum())

        # Log every cycle where p2_v2 fired (to audit real hits & early-warning lead time!)
        p2_hits = df[df["p2_v2_alarm"].astype(bool)]
        for _, r in p2_hits.iterrows():
            cid = int(r["cycle_idx"])
            s0 = float(r["start_s"])
            p2_lat = float(r["p2_v2_time"]) - s0
            b1_lat = (float(r["B1_Plus_A_time"]) - s0) if bool(r["B1_Plus_A_alarm"]) else np.nan
            idx_local = int(np.flatnonzero(cids == cid)[0])
            faw_lat = (float(faw_t[idx_local]) - s0) if (has_faw and bool(faw_al[idx_local])) else np.nan
            lbl = "LEAK_NONPIN" if cid in nonpin_cids else ("PRECURSOR_1179" if (m == "CUH12" and cid == 1179) else ("OTHER_FC60" if bool(is_any[idx_local]) else "FA"))
            lead_rows.append(dict(
                machine=m, cid=cid, label=lbl,
                climb_c=round(float(r["p2_v2_climb_c"]), 1),
                hot_thr_c=round(float(r["p2_v2_hot_thr_c"]), 1),
                p2_v2_lat_s=round(p2_lat, 1),
                b1_lat_s=round(b1_lat, 1) if np.isfinite(b1_lat) else np.nan,
                faw_lat_s=round(faw_lat, 1) if np.isfinite(faw_lat) else np.nan,
                gain_vs_b1_s=round(b1_lat - p2_lat, 1) if np.isfinite(b1_lat) else np.nan,
                gain_vs_faw_s=round(faw_lat - p2_lat, 1) if np.isfinite(faw_lat) else np.nan,
            ))

        for arm in ARMS:
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & is_norm).sum())
            denom = int((sc & is_norm).sum())
            lo, hi = poisson_ci95_pm(fa, denom)
            t1_h = sum(1 for g in groups if bool(al[cids == g[0]].any()))
            ev_h = sum(1 for g in groups if bool(al[np.isin(cids, g)].any()))
            tire_h = int((al & is_nonpin).sum())
            m_rows.append(dict(
                machine=m, batch=specs[m]["batch"], has_faw=has_faw, arm=arm,
                n_events=len(groups), first_hits=t1_h, event_hits=ev_h,
                leak_tires=int(is_nonpin.sum()), tire_hits=tire_h,
                oog_fa=fa, oog_scorable=denom,
                oog_fa_pm=round(1000.0 * fa / max(1, denom), 2),
                ci95_lo=lo, ci95_hi=hi,
                p2_v2_fa=p2_v2_fa,
            ))

    LOG.info("Verified 16/16 bit-for-bit parity with locked R01 for B0_Frozen_U2c, B1_Plus_A, and B4_Combo_AB_v1!")

    mdf = pd.DataFrame(m_rows)
    ldf = pd.DataFrame(lead_rows)
    mdf.to_csv(OUT_DIR / "r01_r2_by_machine.csv", index=False, encoding="utf-8-sig")
    ldf.to_csv(OUT_DIR / "r01_r2_p2_v2_all_fires.csv", index=False, encoding="utf-8-sig")

    print("\n================ T02-B07-R01-R2: 16 B-H PRESSES COMPARISON ================")
    agg = []
    for arm in ARMS:
        sub = mdf[mdf["arm"] == arm]
        fa = int(sub["oog_fa"].sum()); sc = int(sub["oog_scorable"].sum())
        lo, hi = poisson_ci95_pm(fa, sc)
        wi = sub["oog_fa_pm"].idxmax()
        agg.append(dict(
            arm=arm,
            T1=f"{int(sub['first_hits'].sum())}/{int(sub['n_events'].sum())}",
            EV=f"{int(sub['event_hits'].sum())}/{int(sub['n_events'].sum())}",
            Tire=f"{int(sub['tire_hits'].sum())}/{int(sub['leak_tires'].sum())}",
            FA=fa,
            FA_pm=round(1000.0 * fa / max(1, sc), 2),
            CI95=f"[{lo:.2f}, {hi:.2f}]",
            worst=f"{sub.loc[wi, 'machine']}({sub.loc[wi, 'oog_fa_pm']:.2f}‰)",
            lt5=f"{int((sub['oog_fa_pm'] < 5.0).sum())}/16",
            lt10=f"{int((sub['oog_fa_pm'] < 10.0).sum())}/16",
        ))
    print(pd.DataFrame(agg).to_string(index=False))

    print(f"\nSTANDALONE MODULE B FA: v1={p2_v1_fa_tot}/{norm_tot} ({1000*p2_v1_fa_tot/norm_tot:.2f}‰) -> v2={p2_v2_fa_tot}/{norm_tot} ({1000*p2_v2_fa_tot/norm_tot:.2f}‰)")

    print("\n================ 11 PRESSES WITH FAW CHANNEL (EXACT HEAD-TO-HEAD) ================")
    sub11 = mdf[mdf["has_faw"]]
    for arm in ("B0_Frozen_U2c", "B1_Plus_A", "B4_Combo_AB_v1", "B4_Combo_AB_v2"):
        s = sub11[sub11["arm"] == arm]
        fa = int(s["oog_fa"].sum()); sc = int(s["oog_scorable"].sum())
        wi = s["oog_fa_pm"].idxmax()
        print(
            f"  {arm:16s} | T1={int(s['first_hits'].sum()):2d}/{int(s['n_events'].sum())} | "
            f"EV={int(s['event_hits'].sum()):2d}/{int(s['n_events'].sum())} | "
            f"Tire={int(s['tire_hits'].sum()):2d}/{int(s['leak_tires'].sum())} | "
            f"FA={fa:2d}/{sc} ({1000*fa/sc:.2f}‰) | worst={s.loc[wi, 'machine']}({s.loc[wi, 'oog_fa_pm']:.2f}‰)"
        )

    print("\n================ ALL CYCLES WHERE MODULE B v2 FIRED (EARLY-WARNING AUDIT) ================")
    print(ldf.to_string(index=False) if len(ldf) else "  (none)")


def main() -> int:
    if "--eval-only" not in sys.argv:
        blind_lock_phase()
    evaluate_post_lock()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
