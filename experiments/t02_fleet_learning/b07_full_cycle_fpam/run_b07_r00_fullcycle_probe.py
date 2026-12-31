"""T02-B07-R00 Pure Read-Only Full-Cycle 30-Machine Physical Probe.

Strictly read-only diagnostic (zero new models, zero parameter tuning, strictly
causal preceding reference windows). Audits ALL 30 admitted Phase-1 presses
(12 Old Digital 10s + 2 A-Zone 10s + 16 B-H 1s = 71,138 normal eval cycles,
55+ confirmed non-pinhole leak events) to answer 4 concrete questions:
  Q1. Exact C1 vs early_v2 FA breakdown & stoppage transient decay curve (k=1..25).
  Q2. Phase II (mid/late curing L1+60s..L2-10s) smooth upward climb distribution
      on steady vs post-stoppage normal cycles & strictly causal rank of all leaks.
  Q3. Phase IV (fixed causal horizon L2+30..L2+90/120s, NEVER using L3 or
      dropping stoppages) peak excess noise & strictly causal rank of all leaks.
  Q4. Cross-phase empirical correlation matrix across normal cycles (testing
      whether phases are independent or positively correlated under drift).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict, deque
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
for p in (str(T02_DIR), str(B04_DIR), str(B06_B1_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate_batch1 import group_events
from run_b04_r01 import load_machine_blind
from run_b06_r01_ablation import CFG_R02
from run_b06_r03_batch2_blind import load_fc60_for_batch2, load_small_hole_table
from universal_calibrator import sanitize_raw_channels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b07_r00")

OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r00_probe"
LAKE_DIR = ROOT / CFG_R02["lake_dir"]
R01B_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r01b_ablation"
R02_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r02_unseen5_blind"
R03_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r03_batch2_blind"
B1_DIR = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"
PT_DIR = ROOT / "data/interim/t02_dataset/case_replay_20261230"
U5_DIR = ROOT / "data/interim/t02_dataset/b06_unseen_bh"
B2_DIR = ROOT / "data/interim/t02_dataset/new_press_batch2_bh_20261231"
B04_R02_DIR = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm/r02_run01"

OLD_12 = list(CFG_R02["machines"].keys())
PT100_3 = ("CUG07", "CUF02", "CUC02")
BATCH1_4 = ("CUB22", "CUC11", "CUA06", "CUA13")
UNSEEN_5 = ("CUB03", "CUD04", "CUH15", "CUF18", "CUG09")
BATCH2_6 = ("CUF06", "CUG04", "CUD20", "CUG15", "CUB06", "CUH12")


def _rolling_median_1d(arr: np.ndarray, win: int) -> np.ndarray:
    """Fast causal trailing median filter (handles NaNs gracefully)."""
    s = pd.Series(arr)
    return s.rolling(window=win, min_periods=max(1, win // 2)).median().to_numpy(dtype=np.float64)


def load_press_bundle(machine: str) -> dict[str, Any]:
    """Load unified (split_df, clean_raw, eval_dec_df, leak_mask, any_fc_mask, event_map, cohort)."""
    if machine in OLD_12:
        split_df, raw = load_machine_blind(CFG_R02, machine)
        clean, meta = sanitize_raw_channels(raw)
        dec = pd.read_csv(R01B_DIR / f"{machine}_decisions.csv")
        r02_b04 = pd.read_csv(B04_R02_DIR / f"{machine}_decisions.csv")
        with np.load(LAKE_DIR / f"{machine}_t02_lake.npz", allow_pickle=False) as z:
            is_leak_all = z["cycle_is_leak"].astype(bool)
            is_ref_all = z["cycle_is_ref"].astype(bool)
            ev_ids_all = z["cycle_event_ids"].astype(str)
            rec_all = z["cycle_recipes"].astype(str)
        split_df["recipe"] = rec_all
        # Align eval labels
        ev_cids = dec["cycle_idx"].to_numpy(dtype=np.int64)
        dec["is_leak"] = is_leak_all[ev_cids]
        dec["is_any_nonnorm"] = ~is_ref_all[ev_cids]
        dec["event_id"] = ev_ids_all[ev_cids]
        dec["u2c_alarm"] = dec["U2c_LogitBound_alarm"].astype(bool)
        dec["u2c_c1_alarm"] = dec["U2c_LogitBound_c1_alarm"].astype(bool)
        dec["u2c_e1_alarm"] = r02_b04["R02_E1v2_Only4pm_alarm"].astype(bool).to_numpy()
        dec["u2c_branch"] = dec["U2c_LogitBound_branch"].fillna("").astype(str)
        dec["e1_score"] = r02_b04["e1_score"].to_numpy(dtype=np.float64) if "e1_score" in r02_b04.columns else np.nan
        return dict(machine=machine, cohort="OLD12_10s", split=split_df, raw=clean, dec=dec, meta=meta)

    if machine in PT100_3:
        pt_base = ROOT / CFG_R02["pt100_baseline_dir"]
        split_df = pd.read_csv(pt_base / f"{machine}_split.csv")
        with np.load(PT_DIR / f"{machine}.npz", allow_pickle=False) as z:
            raw = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["pt100"], "recipe": z["recipe"]}
        clean, meta = sanitize_raw_channels(raw)
        starts = split_df["start_s"].to_numpy(dtype=np.int64)
        rec = pd.Series(clean["recipe"][starts]).where(clean["recipe"][starts] > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "")
        split_df["recipe"] = rec.to_numpy()
        dec = pd.read_csv(R01B_DIR / f"{machine}_decisions.csv")
        r02_b04 = pd.read_csv(B04_R02_DIR / f"pt100_{machine}_decisions.csv")
        r02_b04_ev = r02_b04[r02_b04["cycle_idx"].isin(dec["cycle_idx"])].reset_index(drop=True)
        tgt = pd.read_csv(ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv")
        tsub = tgt[tgt["machine"] == machine][["cycle_idx", "order"]].drop_duplicates()
        t_all = set(tsub["cycle_idx"].astype(int))
        dec["is_leak"] = dec["cycle_idx"].isin(t_all)
        dec["is_any_nonnorm"] = dec["is_leak"]
        dec["event_id"] = np.where(dec["is_leak"], f"{machine}-E01", "")
        dec["u2c_alarm"] = dec["U2c_LogitBound_alarm"].astype(bool)
        dec["u2c_c1_alarm"] = dec["U2c_LogitBound_c1_alarm"].astype(bool)
        dec["u2c_branch"] = dec["U2c_LogitBound_branch"].fillna("").astype(str)
        dec["u2c_e1_alarm"] = dec["u2c_alarm"] & (dec["u2c_branch"] == "early_v2")
        dec["e1_score"] = r02_b04_ev["e1_score"].to_numpy(dtype=np.float64) if "e1_score" in r02_b04_ev.columns else np.nan
        return dict(machine=machine, cohort="BH_1s", split=split_df, raw=clean, dec=dec, meta=meta)

    if machine in BATCH1_4:
        b1_run = ROOT / "experiments/t02_fleet_learning/results/b06_new_press_batch1/run01"
        b1_full = pd.read_csv(b1_run / f"{machine}_decisions.csv", dtype={"barcode": str})
        split_df = b1_full[["cycle_idx", "start_s", "anchor_s", "role", "barcode", "recipe"]].copy()
        split_df["recipe"] = split_df["recipe"].fillna(0).astype(float).astype("int64").astype(str).replace("0", "")
        with np.load(B1_DIR / f"{machine}.npz", allow_pickle=False) as z:
            raw = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["temp"], "recipe": z["recipe"]}
        clean, meta = sanitize_raw_channels(raw)
        dec = pd.read_csv(R01B_DIR / f"{machine}_decisions.csv", dtype={"barcode": str})
        dec["barcode"] = dec["barcode"].fillna("").astype(str).str.strip()
        fc = load_fc60_for_batch2((machine,))
        x_bcs = set(fc.loc[fc["cls"] == "X/", "barcode"])
        any_bcs = set(fc["barcode"])
        dec["is_leak"] = dec["barcode"].isin(x_bcs)
        dec["is_any_nonnorm"] = dec["barcode"].isin(any_bcs)
        ev_x = dec[dec["is_leak"]].sort_values("cycle_idx")
        grps = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        cid2ev = {c: f"{machine}-E{gi:02d}" for gi, g in enumerate(grps, 1) for c in g}
        dec["event_id"] = dec["cycle_idx"].map(cid2ev).fillna("")
        b1_ev = b1_full[b1_full["role"] == "eval"].reset_index(drop=True)
        dec["u2c_alarm"] = dec["U2c_LogitBound_alarm"].astype(bool)
        dec["u2c_c1_alarm"] = dec["U2c_LogitBound_c1_alarm"].astype(bool)
        dec["u2c_e1_alarm"] = b1_ev["R02_E1v2_Only4pm_alarm"].astype(bool).to_numpy()
        dec["u2c_branch"] = dec["U2c_LogitBound_branch"].fillna("").astype(str)
        dec["e1_score"] = b1_ev["e1_score"].to_numpy(dtype=np.float64)
        cohort = "BH_1s" if machine in ("CUB22", "CUC11") else "A2_10s"
        return dict(machine=machine, cohort=cohort, split=split_df, raw=clean, dec=dec, meta=meta)

    if machine in UNSEEN_5:
        u5_sum = json.loads((U5_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
        with np.load(U5_DIR / f"{machine}.npz", allow_pickle=False) as z:
            raw = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["temp"], "recipe": z["recipe"]}
        clean, meta = sanitize_raw_channels(raw)
        dec = pd.read_csv(R02_DIR / f"{machine}_decisions.csv", dtype={"barcode": str})
        dec["barcode"] = dec["barcode"].fillna("").astype(str).str.strip()
        # Reconstruct full split starts from barcode/pressure or use eval-only? Better: detect all cycles from dec + warmup!
        # Wait: R02 decisions CSV only saved eval cycles; we can build full cycle starts via build_telemetry_from_h0_channels or prepend from raw!
        import build_lake_12m as bl
        cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
        core = cfgs["joint_core.yaml"]
        h0 = {"barcode": clean["barcode"], "pressure": clean["pressure"].astype(np.float32),
              "temp": clean["temp"].astype(np.float32), "valve": np.full(len(clean["pressure"]), np.nan, dtype=np.float32)}
        tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(machine, h0, core, epoch_iso=u5_sum[machine]["epoch_local"])
        starts = tel.starts
        n = len(starts)
        # Fast causal SegB exhaust anchor for warmup cycles; exact anchor for eval cycles from dec
        det = bl.bm.load_existing_seg_b_detector()
        anchors = np.full(n, np.nan)
        max_idx = len(clean["pressure"]) - 1
        for i in range(n):
            s0 = int(starts[i]); s1 = int(starts[i + 1]) if i + 1 < n else None
            ok, a_abs, _, _ = det(clean["pressure"], s0, s1, max_idx, core)
            if ok and a_abs is not None:
                anchors[i] = float(a_abs)
        anchors[dec["cycle_idx"].to_numpy(dtype=np.int64)] = dec["anchor_s"].to_numpy(dtype=np.float64)
        rec = pd.Series(clean["recipe"][starts]).where(clean["recipe"][starts] > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "")
        roles = np.full(n, "warmup", dtype=object)
        roles[dec["cycle_idx"].to_numpy(dtype=np.int64)] = "eval"
        split_df = pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=starts, anchor_s=anchors, role=roles, recipe=rec.to_numpy()))

        fc = load_fc60_for_batch2((machine,))
        sh = load_small_hole_table((machine,)).get(machine, [])
        ep = pd.Timestamp(u5_sum[machine]["epoch_local"])
        dec["date"] = (ep + pd.to_timedelta(dec["start_s"], unit="s")).dt.strftime("%Y-%m-%d")
        any_bcs = set(fc["barcode"])
        x_bcs = set(fc.loc[fc["cls"] == "X/", "barcode"])
        dec["is_any_nonnorm"] = dec["barcode"].isin(any_bcs)
        ev_x = dec[dec["barcode"].isin(x_bcs)].sort_values("cycle_idx")
        grps = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        nonpin_cids = set()
        cid2ev = {}
        for gi, g in enumerate(grps, 1):
            d0 = dec.loc[dec["cycle_idx"] == g[0], "date"].iloc[0]
            is_pin = any(x["date"] and abs((pd.Timestamp(d0) - pd.Timestamp(x["date"])).days) <= 1 for x in sh)
            if not is_pin:
                for c in g:
                    nonpin_cids.add(c)
                    cid2ev[c] = f"{machine}-E{gi:02d}"
        dec["is_leak"] = dec["cycle_idx"].isin(nonpin_cids)
        dec["event_id"] = dec["cycle_idx"].map(cid2ev).fillna("")
        # Repaired missing-recipe contract for CUG09/CUF18
        if not meta["recipe_present"]:
            dec["u2c_c1_alarm"] = dec["Winner_U2c_c1_alarm"].astype(bool)
            dec["u2c_e1_alarm"] = False
            dec["u2c_alarm"] = dec["u2c_c1_alarm"]
            dec["u2c_branch"] = np.where(dec["u2c_alarm"], "c1", "")
        else:
            dec["u2c_c1_alarm"] = dec["Winner_U2c_c1_alarm"].astype(bool)
            dec["u2c_alarm"] = dec["Winner_U2c_alarm"].astype(bool)
            dec["u2c_branch"] = dec["Winner_U2c_branch"].fillna("").astype(str)
            dec["u2c_e1_alarm"] = dec["u2c_alarm"] & (dec["u2c_branch"] == "early_v2")
        dec["e1_score"] = np.nan
        return dict(machine=machine, cohort="BH_1s", split=split_df, raw=clean, dec=dec, meta=meta)

    if machine in BATCH2_6:
        b2_sum = json.loads((B2_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
        with np.load(B2_DIR / f"{machine}.npz", allow_pickle=False) as z:
            raw = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["temp"], "recipe": z["recipe"]}
        clean, meta = sanitize_raw_channels(raw)
        full_df = pd.read_csv(R03_DIR / f"{machine}_decisions.csv", dtype={"barcode": str})
        full_df["barcode"] = full_df["barcode"].fillna("").astype(str).str.strip()
        full_df["recipe"] = full_df["recipe"].fillna(0).astype(float).astype("int64").astype(str).replace("0", "")
        split_df = full_df[["cycle_idx", "start_s", "anchor_s", "role", "barcode", "recipe"]].copy()
        dec = full_df[full_df["role"] == "eval"].copy().reset_index(drop=True)
        fc = load_fc60_for_batch2((machine,))
        any_bcs = set(fc["barcode"])
        x_bcs = set(fc.loc[fc["cls"] == "X/", "barcode"])
        dec["is_leak"] = dec["barcode"].isin(x_bcs)
        dec["is_any_nonnorm"] = dec["barcode"].isin(any_bcs)
        ev_x = dec[dec["is_leak"]].sort_values("cycle_idx")
        grps = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        cid2ev = {c: f"{machine}-E{gi:02d}" for gi, g in enumerate(grps, 1) for c in g}
        dec["event_id"] = dec["cycle_idx"].map(cid2ev).fillna("")
        dec["u2c_alarm"] = dec["Winner_U2c_alarm"].astype(bool)
        dec["u2c_c1_alarm"] = dec["U2c_c1_alarm"].astype(bool)
        dec["u2c_e1_alarm"] = dec["U2c_e1_alarm"].astype(bool)
        dec["u2c_branch"] = dec["Winner_U2c_branch"].fillna("").astype(str)
        return dict(machine=machine, cohort="BH_1s", split=split_df, raw=clean, dec=dec, meta=meta)

    raise ValueError(f"Unknown machine: {machine}")


def analyze_press(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute strictly causal 4-phase physical features, FA breakdown, and leak ranks."""
    m = bundle["machine"]
    cohort = bundle["cohort"]
    split = bundle["split"]
    raw = bundle["raw"]
    dec = bundle["dec"]
    temp = raw["temp"].astype(np.float64)
    pres = raw["pressure"].astype(np.float64)
    n_sec = len(temp)

    starts = split["start_s"].to_numpy(dtype=np.int64)
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    recs = split["recipe"].fillna("").astype(str).to_numpy()
    n = len(starts)

    # Pre-compute per-cycle raw physical observables (strictly causal within each horizon!)
    gap_s = np.zeros(n, dtype=np.float64)
    k_since_stop15 = np.full(n, 999, dtype=np.int64)
    k_since_stop30 = np.full(n, 999, dtype=np.int64)

    p1_drop = np.full(n, np.nan)         # T_init - T_later (charging cooling drop)
    p2_climb = np.full(n, np.nan)        # smooth 15s-median max climb during [L1+60 .. L2-10]
    p2_net = np.full(n, np.nan)          # smooth end - start during curing plateau
    p2_max_abs = np.full(n, np.nan)      # max smooth temp during curing plateau
    p3_exh20 = np.full(n, np.nan)        # max(T[L2..L2+20] - T_pre)
    p3_exh29 = np.full(n, np.nan)        # max(T[L2..L2+29] - T_pre)
    p4_pk90 = np.full(n, np.nan)         # FIXED causal horizon max(T_med5[L2+30..L2+90] - T_pre)
    p4_pk120 = np.full(n, np.nan)        # FIXED causal horizon max(T_med5[L2+30..L2+120] - T_pre)
    open_pause_flag = np.zeros(n, dtype=bool)  # True if next cycle starts > L2+180s (operator stoppage/pause)

    ks15 = 999
    ks30 = 999
    for i in range(n):
        s0 = int(starts[i])
        s_next = int(starts[i + 1]) if i + 1 < n else n_sec
        a = int(anchors[i]) if np.isfinite(anchors[i]) else -1
        if i > 0:
            prev_a = int(anchors[i - 1]) if np.isfinite(anchors[i - 1]) else int(starts[i - 1]) + 700
            g = max(0.0, float(s0 - (prev_a + 120)))
            gap_s[i] = g
            ks15 = 1 if g >= 900.0 else min(999, ks15 + 1)
            ks30 = 1 if g >= 1800.0 else min(999, ks30 + 1)
        k_since_stop15[i] = ks15
        k_since_stop30[i] = ks30

        # L1: first P >= 12 bar within first 180s
        p_head = pres[s0 : min(s_next, s0 + 181)]
        rc12 = np.flatnonzero(p_head >= 12.0)
        h12 = int(rc12[0]) if rc12.size else -1

        # Phase I (adaptive pre-charging drop)
        rc16 = np.flatnonzero(p_head >= 16.0)
        h16 = int(rc16[0]) if rc16.size else h12
        if h16 >= 8 and s0 + h16 + 40 <= s_next:
            w0 = min(15, h16)
            seg_i = temp[s0 : s0 + w0]
            seg_l = temp[s0 + h16 : s0 + h16 + 40]
            if np.any(np.isfinite(seg_i)) and np.any(np.isfinite(seg_l)):
                ti = float(np.nanmedian(seg_i))
                tl = float(np.nanmedian(seg_l))
                p1_drop[i] = ti - tl

        if a > s0 + 180 and a < n_sec:
            # Phase II: [L1+60 .. L2-10] with 15s trailing median filter (glitch-resistant!)
            c_start = s0 + (h12 if h12 >= 8 else 50) + 60
            c_end = a - 10
            if c_end - c_start >= 60:
                seg = temp[c_start:c_end]
                if np.isfinite(seg).mean() >= 0.8:
                    sm = _rolling_median_1d(seg, 15)
                    # Skip first 14s warmup of rolling median
                    sm_v = sm[14:]
                    fin = sm_v[np.isfinite(sm_v)]
                    if len(fin) >= 30:
                        run_min = np.minimum.accumulate(fin)
                        p2_climb[i] = float(np.max(fin - run_min))
                        p2_net[i] = float(fin[-1] - fin[0])
                        p2_max_abs[i] = float(np.max(fin))

            # Pre-exhaust baseline
            pre_seg = temp[max(s0, a - 60) : max(s0 + 1, a - 10)]
            tpre = float(np.nanmedian(pre_seg)) if np.any(np.isfinite(pre_seg)) else np.nan
            if np.isfinite(tpre):
                # Phase III
                e20 = temp[a : min(n_sec, a + 21)] - tpre
                e29 = temp[a : min(n_sec, a + 30)] - tpre
                if np.any(np.isfinite(e20)):
                    p3_exh20[i] = float(np.nanmax(e20))
                if np.any(np.isfinite(e29)):
                    p3_exh29[i] = float(np.nanmax(e29))

                # Phase IV: STRICTLY CAUSAL FIXED HORIZON [a+30 .. min(a+H, s_next)] with 5s median smoothing!
                # NEVER excludes stoppages or conditions on L3!
                open_pause_flag[i] = (s_next - a) > 180
                for H, target_arr in ((90, p4_pk90), (120, p4_pk120)):
                    e_end = min(n_sec, s_next, a + H + 1)
                    if e_end - (a + 30) >= 15:
                        seg4 = temp[a + 30 : e_end] - tpre
                        if np.isfinite(seg4).mean() >= 0.7:
                            sm4 = _rolling_median_1d(seg4, 5)
                            fin4 = sm4[np.isfinite(sm4)]
                            if len(fin4):
                                target_arr[i] = float(np.max(fin4))

    # Strictly causal preceding-200 same-recipe empirical ranks & z-scores!
    # (Higher score = more anomalous: for p1_drop, SMALLER drop is more anomalous -> negate p1_drop!)
    feats_dir = {
        "p1_neg_drop": -p1_drop,
        "p2_climb": p2_climb,
        "p3_exh29": p3_exh29,
        "p4_pk90": p4_pk90,
        "p4_pk120": p4_pk120,
    }
    ranks = {k: np.full(n, np.nan) for k in feats_dir}
    zscores = {k: np.full(n, np.nan) for k in feats_dir}
    hist: dict[str, dict[str, deque[float]]] = {k: defaultdict(lambda: deque(maxlen=200)) for k in feats_dir}
    hist_all: dict[str, deque[float]] = {k: deque(maxlen=200) for k in feats_dir}

    for i in range(n):
        rk = recs[i] if recs[i] else "__DEF__"
        for k, arr in feats_dir.items():
            v = arr[i]
            if not np.isfinite(v):
                continue
            q = hist[k][rk] if len(hist[k][rk]) >= 50 else hist_all[k]
            if len(q) >= 50:
                ref = np.fromiter(q, dtype=np.float64, count=len(q))
                # Strictly causal upper empirical p-value: (1 + count(ref >= v)) / (N + 1)
                ranks[k][i] = float(1 + np.sum(ref >= v)) / float(len(ref) + 1)
                med = float(np.median(ref))
                mad = float(np.median(np.abs(ref - med)))
                sc = max(1.4826 * mad, 0.25)
                zscores[k][i] = float((v - med) / sc)
            # Only update with clean non-extreme cycles (or all preceding cycles in pure unsupervised audit?
            # Use raw preceding cycles except huge >15C spikes so audit stays strictly causal & zero-label!)
            if k == "p3_exh29" and v > 15.0:
                continue
            if k == "p2_climb" and v > 15.0:
                continue
            hist[k][rk].append(v)
            hist_all[k].append(v)

    # Align to eval rows
    ev_cids = dec["cycle_idx"].to_numpy(dtype=np.int64)
    is_leak = dec["is_leak"].astype(bool).to_numpy()
    is_any = dec["is_any_nonnorm"].astype(bool).to_numpy()
    is_norm = ~is_any

    u2c_al = dec["u2c_alarm"].astype(bool).to_numpy()
    c1_al = dec["u2c_c1_alarm"].astype(bool).to_numpy()
    e1_al = dec["u2c_e1_alarm"].astype(bool).to_numpy()

    ev_ks15 = k_since_stop15[ev_cids]
    ev_ks30 = k_since_stop30[ev_cids]
    ev_pause = open_pause_flag[ev_cids]

    # Q1: FA attribution
    fa_tot = int((u2c_al & is_norm).sum())
    fa_c1 = int((c1_al & is_norm).sum())
    fa_e1_only = int((e1_al & ~c1_al & is_norm).sum())
    fa_e1_all = int((e1_al & is_norm).sum())
    fa_e1_stop15_k10 = int((e1_al & is_norm & (ev_ks15 <= 10)).sum())
    fa_e1_stop15_k20 = int((e1_al & is_norm & (ev_ks15 <= 20)).sum())
    fa_c1_stop30_k20 = int((c1_al & is_norm & (ev_ks30 <= 20)).sum())
    n_norm = int(is_norm.sum())

    # Collect per-k decay records after stoppages (normal cycles only)
    decay_recs = []
    for k_idx in range(1, 26):
        mask_k = is_norm & (ev_ks15 == k_idx)
        if mask_k.any():
            decay_recs.append(dict(
                machine=m, cohort=cohort, k=k_idx, n=int(mask_k.sum()),
                e1_fa=int((e1_al & mask_k).sum()),
                c1_fa=int((c1_al & mask_k).sum()),
                p1_z_med=float(np.nanmedian(zscores["p1_neg_drop"][ev_cids[mask_k]])) if np.any(np.isfinite(zscores["p1_neg_drop"][ev_cids[mask_k]])) else np.nan,
                p2_climb_p95=float(np.nanpercentile(p2_climb[ev_cids[mask_k]], 95)) if np.any(np.isfinite(p2_climb[ev_cids[mask_k]])) else np.nan,
            ))

    # Q2: Phase II normal quantiles (Steady vs Post-Stoppage k<=10)
    p2_norm_steady = p2_climb[ev_cids[is_norm & (ev_ks15 > 10)]]
    p2_norm_steady = p2_norm_steady[np.isfinite(p2_norm_steady)]
    p2_norm_stop = p2_climb[ev_cids[is_norm & (ev_ks15 <= 10)]]
    p2_norm_stop = p2_norm_stop[np.isfinite(p2_norm_stop)]
    p2_all = p2_climb[ev_cids[is_norm]]
    p2_all = p2_all[np.isfinite(p2_all)]

    def _qstats(a: np.ndarray) -> dict[str, float]:
        if len(a) < 5:
            return dict(n=len(a), med=np.nan, p95=np.nan, p99=np.nan, p995=np.nan, mx=np.nan)
        return dict(
            n=len(a),
            med=round(float(np.median(a)), 2),
            p95=round(float(np.percentile(a, 95)), 2),
            p99=round(float(np.percentile(a, 99)), 2),
            p995=round(float(np.percentile(a, 99.5)), 2),
            mx=round(float(np.max(a)), 2),
        )

    p2_st = _qstats(p2_norm_steady)
    p2_sp = _qstats(p2_norm_stop)

    # Q3: Phase IV fixed-horizon normal FA check at rank <= 0.005 (purely causal, including pauses!)
    p4_90_r = ranks["p4_pk90"][ev_cids[is_norm]]
    p4_120_r = ranks["p4_pk120"][ev_cids[is_norm]]
    p4_120_z = zscores["p4_pk120"][ev_cids[is_norm]]
    p4_pause = ev_pause[is_norm]
    p4_90_fa005 = int(np.nansum(p4_90_r <= 0.005))
    p4_120_fa005 = int(np.nansum(p4_120_r <= 0.005))
    p4_120_fa005_pause = int(np.nansum((p4_120_r <= 0.005) & p4_pause))
    p4_120_z_p995 = round(float(np.nanpercentile(p4_120_z[np.isfinite(p4_120_z)], 99.5)), 2) if np.any(np.isfinite(p4_120_z)) else np.nan
    p2_r_norm = ranks["p2_climb"][ev_cids[is_norm]]
    p2_fa005 = int(np.nansum(p2_r_norm <= 0.005))

    # Q4: Cross-phase Spearman correlation on normal cycles
    corr_df = pd.DataFrame({
        "P1": zscores["p1_neg_drop"][ev_cids[is_norm]],
        "P2": zscores["p2_climb"][ev_cids[is_norm]],
        "P3": zscores["p3_exh29"][ev_cids[is_norm]],
        "P4": zscores["p4_pk120"][ev_cids[is_norm]],
    }).corr(method="spearman")

    # Leak tire table (every confirmed non-pinhole leak tire!)
    leak_rows = []
    # Also include CUH12 cid=1179 explicitly as noted mid-cure blowout precursor!
    extra_cids = {1179} if m == "CUH12" else set()
    ev_ids = dec["event_id"].fillna("").astype(str).to_numpy()
    # Order within each event
    ev_order: dict[int, int] = {}
    for eid in sorted(set(x for x in ev_ids if x)):
        sub_c = sorted(dec.loc[dec["event_id"] == eid, "cycle_idx"].tolist())
        for oi, c in enumerate(sub_c, 1):
            ev_order[c] = oi

    for idx_row in range(len(dec)):
        cid = int(ev_cids[idx_row])
        if not (is_leak[idx_row] or cid in extra_cids):
            continue
        eid = ev_ids[idx_row] if is_leak[idx_row] else f"{m}-PRECURSOR_1179"
        ord_i = ev_order.get(cid, 0)
        leak_rows.append(dict(
            machine=m, cohort=cohort, event_id=eid, order=ord_i, cycle_idx=cid,
            u2c_hit=bool(u2c_al[idx_row]), u2c_branch=dec["u2c_branch"].iloc[idx_row],
            k_stop15=int(ev_ks15[idx_row]),
            p1_z=round(float(zscores["p1_neg_drop"][cid]), 2) if np.isfinite(zscores["p1_neg_drop"][cid]) else np.nan,
            p1_p=round(float(ranks["p1_neg_drop"][cid]), 4) if np.isfinite(ranks["p1_neg_drop"][cid]) else np.nan,
            p2_climb_c=round(float(p2_climb[cid]), 2) if np.isfinite(p2_climb[cid]) else np.nan,
            p2_z=round(float(zscores["p2_climb"][cid]), 2) if np.isfinite(zscores["p2_climb"][cid]) else np.nan,
            p2_p=round(float(ranks["p2_climb"][cid]), 4) if np.isfinite(ranks["p2_climb"][cid]) else np.nan,
            p3_exh29_c=round(float(p3_exh29[cid]), 2) if np.isfinite(p3_exh29[cid]) else np.nan,
            p3_p=round(float(ranks["p3_exh29"][cid]), 4) if np.isfinite(ranks["p3_exh29"][cid]) else np.nan,
            p4_pk90_c=round(float(p4_pk90[cid]), 2) if np.isfinite(p4_pk90[cid]) else np.nan,
            p4_pk90_p=round(float(ranks["p4_pk90"][cid]), 4) if np.isfinite(ranks["p4_pk90"][cid]) else np.nan,
            p4_pk120_c=round(float(p4_pk120[cid]), 2) if np.isfinite(p4_pk120[cid]) else np.nan,
            p4_pk120_z=round(float(zscores["p4_pk120"][cid]), 2) if np.isfinite(zscores["p4_pk120"][cid]) else np.nan,
            p4_pk120_p=round(float(ranks["p4_pk120"][cid]), 4) if np.isfinite(ranks["p4_pk120"][cid]) else np.nan,
        ))

    summary_row = dict(
        machine=m, cohort=cohort, n_norm=n_norm,
        u2c_fa=fa_tot, u2c_fa_pm=round(1000.0 * fa_tot / max(1, n_norm), 2),
        c1_fa=fa_c1, c1_fa_pm=round(1000.0 * fa_c1 / max(1, n_norm), 2),
        e1_only_fa=fa_e1_only, e1_all_fa=fa_e1_all,
        e1_fa_stop15_k10=fa_e1_stop15_k10, e1_fa_stop15_k20=fa_e1_stop15_k20,
        c1_fa_stop30_k20=fa_c1_stop30_k20,
        p2_steady_p99=p2_st["p99"], p2_steady_p995=p2_st["p995"], p2_steady_max=p2_st["mx"],
        p2_stop_n=p2_sp["n"], p2_stop_p99=p2_sp["p99"], p2_stop_max=p2_sp["mx"],
        p2_causal_p005_pm=round(1000.0 * p2_fa005 / max(1, n_norm), 2),
        p4_90_causal_p005_pm=round(1000.0 * p4_90_fa005 / max(1, n_norm), 2),
        p4_120_causal_p005_pm=round(1000.0 * p4_120_fa005 / max(1, n_norm), 2),
        p4_120_p005_in_pause=p4_120_fa005_pause,
        p4_120_z_p995=p4_120_z_p995,
        corr_P1_P2=round(float(corr_df.loc["P1", "P2"]), 3),
        corr_P1_P3=round(float(corr_df.loc["P1", "P3"]), 3),
        corr_P1_P4=round(float(corr_df.loc["P1", "P4"]), 3),
        corr_P2_P3=round(float(corr_df.loc["P2", "P3"]), 3),
        corr_P2_P4=round(float(corr_df.loc["P2", "P4"]), 3),
        corr_P3_P4=round(float(corr_df.loc["P3", "P4"]), 3),
    )
    return dict(summary=summary_row, decay=decay_recs, leaks=leak_rows)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_machines = OLD_12 + list(PT100_3) + list(BATCH1_4) + list(UNSEEN_5) + list(BATCH2_6)
    assert len(all_machines) == 30

    sum_rows, decay_rows, leak_rows = [], [], []
    for m in all_machines:
        tm = time.perf_counter()
        b = load_press_bundle(m)
        res = analyze_press(b)
        sum_rows.append(res["summary"])
        decay_rows.extend(res["decay"])
        leak_rows.extend(res["leaks"])
        LOG.info(
            "Probed %-5s (%9s) in %4.1fs | norm=%4d | U2c_FA=%2d (C1=%2d, E1=%2d, E1_stop20=%2d) | P2_p995=%.2fC (stop_p99=%.2fC) | P4_120_p005=%.2f‰ (pause=%d)",
            m, res["summary"]["cohort"], time.perf_counter() - tm,
            res["summary"]["n_norm"], res["summary"]["u2c_fa"], res["summary"]["c1_fa"],
            res["summary"]["e1_all_fa"], res["summary"]["e1_fa_stop15_k20"],
            res["summary"]["p2_steady_p995"], res["summary"]["p2_stop_p99"] if np.isfinite(res["summary"]["p2_stop_p99"]) else -1,
            res["summary"]["p4_120_causal_p005_pm"], res["summary"]["p4_120_p005_in_pause"],
        )

    sdf = pd.DataFrame(sum_rows)
    ddf = pd.DataFrame(decay_rows)
    ldf = pd.DataFrame(leak_rows)

    sdf.to_csv(OUT_DIR / "r00_30m_summary.csv", index=False, encoding="utf-8-sig")
    ddf.to_csv(OUT_DIR / "r00_stoppage_decay_30m.csv", index=False, encoding="utf-8-sig")
    ldf.to_csv(OUT_DIR / "r00_leaks_4phase_map.csv", index=False, encoding="utf-8-sig")

    print("\n================ Q1. 30-PRESS FA ATTRIBUTION (C1 vs early_v2) ================")
    for coh in ("BH_1s", "A2_10s", "OLD12_10s", "ALL_30"):
        sub = sdf if coh == "ALL_30" else sdf[sdf["cohort"] == coh]
        nn = int(sub["n_norm"].sum())
        u = int(sub["u2c_fa"].sum()); c1 = int(sub["c1_fa"].sum())
        e1 = int(sub["e1_all_fa"].sum()); e1_only = int(sub["e1_only_fa"].sum())
        e1_s10 = int(sub["e1_fa_stop15_k10"].sum()); e1_s20 = int(sub["e1_fa_stop15_k20"].sum())
        print(
            f"{coh:10s} ({len(sub):2d}m, {nn:5d} norm) | Total={u:3d} ({1000*u/nn:.2f}‰) | "
            f"C1={c1:3d} ({1000*c1/nn:.2f}‰) | E1_only={e1_only:3d} ({1000*e1_only/nn:.2f}‰) | "
            f"E1_all={e1:3d} [k<=10 after >15m stop: {e1_s10} ({100*e1_s10/max(1,e1):.1f}%), k<=20: {e1_s20} ({100*e1_s20/max(1,e1):.1f}%)]"
        )

    print("\n================ Q1b. STOPPAGE (>15m) RECOVERY DECAY CURVE (ALL 30 PRESSES) ================")
    dec_agg = ddf.groupby("k").agg(n=("n", "sum"), e1_fa=("e1_fa", "sum"), c1_fa=("c1_fa", "sum")).reset_index()
    dec_agg["e1_fa_pm"] = (1000.0 * dec_agg["e1_fa"] / dec_agg["n"]).round(2)
    dec_agg["c1_fa_pm"] = (1000.0 * dec_agg["c1_fa"] / dec_agg["n"]).round(2)
    print(dec_agg.to_string(index=False))

    print("\n================ Q2 & Q3. PHASE II & PHASE IV NORMAL NOISE SUMMARY ================")
    for coh in ("BH_1s", "A2_10s", "OLD12_10s"):
        sub = sdf[sdf["cohort"] == coh]
        print(
            f"{coh:10s} | P2 steady P99.5 median={sub['p2_steady_p995'].median():.2f}C (max={sub['p2_steady_p995'].max():.2f}C) "
            f"| P2 post-stop P99 median={sub['p2_stop_p99'].median():.2f}C (max={sub['p2_stop_p99'].max():.2f}C) "
            f"| P2 p<=0.005 FA={sub['p2_causal_p005_pm'].mean():.2f}‰ "
            f"| P4_90 p<=0.005 FA={sub['p4_90_causal_p005_pm'].mean():.2f}‰ "
            f"| P4_120 p<=0.005 FA={sub['p4_120_causal_p005_pm'].mean():.2f}‰ (pause hits={int(sub['p4_120_p005_in_pause'].sum())})"
        )

    print("\n================ Q4. CROSS-PHASE NORMAL SPEARMAN CORRELATION (MEDIAN / MAX ACROSS 30m) ================")
    for col in ("corr_P1_P2", "corr_P1_P3", "corr_P1_P4", "corr_P2_P3", "corr_P2_P4", "corr_P3_P4"):
        print(f"  {col}: median={sdf[col].median():+.3f} | p90={sdf[col].quantile(0.9):+.3f} | max={sdf[col].max():+.3f} | min={sdf[col].min():+.3f}")

    print("\n================ ALL MISSED LEAK TIRES BY FROZEN U2c (STRICTLY CAUSAL 4-PHASE RANKS!) ================")
    miss = ldf[~ldf["u2c_hit"]].copy()
    cols_m = ["cohort", "machine", "event_id", "order", "cycle_idx", "p1_p", "p2_climb_c", "p2_p", "p3_exh29_c", "p3_p", "p4_pk90_p", "p4_pk120_c", "p4_pk120_p"]
    print(miss[cols_m].to_string(index=False))

    # Count how many U2c-missed leaks are cleanly rescued at causal p <= 0.005 (or p <= 0.01) by Phase II or Phase IV!
    print("\n================ POTENTIAL RESCUE COUNT AMONG U2c-MISSED TIRES (CAUSAL p <= 0.005) ================")
    for label, mask in [
        ("ALL U2c-missed tires", np.ones(len(miss), dtype=bool)),
        ("U2c-missed T1 only (order==1)", miss["order"].to_numpy() == 1),
        ("BH_1s U2c-missed tires", miss["cohort"].to_numpy() == "BH_1s"),
        ("OLD12 U2c-missed tires", miss["cohort"].to_numpy() == "OLD12_10s"),
    ]:
        sub = miss[mask]
        r_p2 = int((sub["p2_p"] <= 0.005).sum())
        r_p4_90 = int((sub["p4_pk90_p"] <= 0.005).sum())
        r_p4_120 = int((sub["p4_pk120_p"] <= 0.005).sum())
        r_any = int(((sub["p2_p"] <= 0.005) | (sub["p4_pk120_p"] <= 0.005)).sum())
        print(f"  {label:32s}: n={len(sub):2d} | P2<=0.005: {r_p2:2d} | P4_90<=0.005: {r_p4_90:2d} | P4_120<=0.005: {r_p4_120:2d} | P2|P4_120: {r_any:2d}")

    LOG.info("T02-B07-R00 30-press probe completed in %.1fs -> %s", time.perf_counter() - t0, OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
