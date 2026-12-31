"""T02-B05 Fast Probe Analysis: New PLC Channels Normal vs Leak Discriminability Audit.

Audits all 13 newly exported PLC tags across CU215, CU107, CU214, CU421 (5 previously
blind first-tire leak events + all subsequent leaked tires vs normal cycles) AND CUK19
(3-day PT100InBladder + 5 FC60 X/ leaked tires).

Strictly verifies:
  1. SHA-256 checksums of raw intake files.
  2. QualityState == 'Good' filtering (explicitly handling CU421 Bad-Uncertain booleans).
  3. Exact timestamp & 100% barcode alignment against locked t02_dataset cycles.
  4. True refresh cadence & update timing (in-cycle vs end-of-cycle).
  5. Robust effect size (MAD z-score), empirical normal tail rank, and Mann-Whitney U
     significance comparing Normal vs First-Tire Leak (T1) and Normal vs All-Leak Tires.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from scipy.stats import mannwhitneyu

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOG = logging.getLogger("t02_b05_probe")

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/raw/fast_probe_20261230"
LAKE_DIR = ROOT / "data/interim/t02_dataset"
OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b05_plc_probe"

CFG_R01 = json.loads((ROOT / "experiments/t02_fleet_learning/b04_high_recall_10pm/config_r01.json").read_text(encoding="utf-8"))

SLICES: dict[str, list[tuple[str, str, str, str]]] = {
    "CU215": [
        ("normal", "CU215/CU215_normal_20260907_000000-20260907_235959.csv", "2026-09-07 00:00:00", "2026-09-08 00:00:00"),
        ("abnormal1", "CU215/CU215_abnormal1_20260908_180000-20260909_055959.csv", "2026-09-08 18:00:00", "2026-09-09 06:00:00"),
        ("abnormal2", "CU215/CU215_abnormal2_20260923_060000-20260923_195959.csv", "2026-09-23 06:00:00", "2026-09-23 20:00:00"),
    ],
    "CU107": [
        ("normal", "CU107/CU107_normal_20261121_000000-20261121_235959.csv", "2026-11-21 00:00:00", "2026-11-22 00:00:00"),
        ("abnormal1", "CU107/CU107_abnormal1_20261122_140000-20261123_015959.csv", "2026-11-22 14:00:00", "2026-11-23 02:00:00"),
    ],
    "CU214": [
        ("normal", "CU214/CU214_normal_20261215_000000-20261215_235959.csv", "2026-12-15 00:00:00", "2026-12-16 00:00:00"),
        ("abnormal1", "CU214/CU214_abnormal1_20261216_000000-20261216_115959.csv", "2026-12-16 00:00:00", "2026-12-16 12:00:00"),
    ],
    "CU421": [
        ("normal", "CU421/CU421_normal_20261215_120000-20261216_115959.csv", "2026-12-15 12:00:00", "2026-12-16 12:00:00"),
        ("abnormal1", "CU421/CU421_abnormal1_20261216_180000-20261217_055959.csv", "2026-12-16 18:00:00", "2026-12-17 06:00:00"),
    ],
}

TAG_SUFFIXES = [
    "CU_CU_DurationCycle_Actual",
    "CU_CU_PressureInBladderOutOfTolerance_Actual",
    "CU_CU_StatusValveDrainMain_Actual",
    "CU_CU_StatusValveHighPressureOpen_Actual",
    "CU_CU_TemperatureADTT_Actual",
    "CU_CU_TemperatureEST_Actual",
    "CU_CU_TemperatureMoldSegment_Actual",
    "CU_CU_TemperaturePT100T_Actual",
    "CU_CU_TimeCorrectionCTC_Actual",
    "CU_DM_DurationDrain_Actual",
    "CU_DM_DurationPressUp_Actual",
    "CU_FAW_FaultPT100DeltaT_Actual",
    "CU_FAW_FaultPT100NEST_Actual",
    "CU_INF_Barcode_Actual",
]

BOOL_TAGS = {
    "CU_CU_PressureInBladderOutOfTolerance_Actual",
    "CU_CU_StatusValveDrainMain_Actual",
    "CU_CU_StatusValveHighPressureOpen_Actual",
    "CU_FAW_FaultPT100DeltaT_Actual",
    "CU_FAW_FaultPT100NEST_Actual",
}


def verify_sha256() -> int:
    sums_path = RAW_DIR / "SHA256SUMS.txt"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        exp_h, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        fp = RAW_DIR / rel
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest().lower() != exp_h:
            raise ValueError(f"SHA-256 mismatch on {rel}")
        checked += 1
    LOG.info("SHA-256 verified cleanly for %d raw intake files", checked)
    return checked


def read_probe_csv(path: Path, machine: str, n_sec: int) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Read long-format DataMiner CSV into per-tag 1Hz float64 arrays (Good-only!)."""
    tbl = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=1, block_size=16 << 20),
        convert_options=pacsv.ConvertOptions(
            include_columns=["Tag", "QualityState", "Value"],
            column_types={"Tag": pa.string(), "QualityState": pa.string(), "Value": pa.string()},
        ),
    )
    tag_col = tbl["Tag"]
    qual_col = tbl["QualityState"]
    val_col = tbl["Value"]
    is_good = pc.equal(qual_col, "Good")

    out: dict[str, np.ndarray] = {}
    stats: dict[str, dict[str, Any]] = {}
    prefix = f"{machine}_"
    unique_tags = pc.unique(tag_col).to_pylist()
    for full_tag in unique_tags:
        suf = full_tag[len(prefix):] if full_tag.startswith(prefix) else full_tag
        m = pc.equal(tag_col, full_tag)
        sub_v = pc.filter(val_col, m)
        sub_g = pc.filter(is_good, m)
        if len(sub_v) != n_sec:
            raise ValueError(f"{path.name} tag {suf}: len {len(sub_v)} != expected {n_sec}")
        good_np = sub_g.to_numpy(zero_copy_only=False).astype(bool)
        # Vectorized conversion handling True/False/numeric/empty cleanly
        low_v = pc.utf8_lower(pc.utf8_trim_whitespace(sub_v))
        is_t = pc.equal(low_v, "true")
        is_f = pc.equal(low_v, "false")
        is_empty = pc.or_(pc.is_null(low_v), pc.equal(low_v, ""))
        norm_v = pc.if_else(is_t, "1.0", pc.if_else(is_f, "0.0", pc.if_else(is_empty, None, low_v)))
        ok_v = pc.if_else(sub_g, norm_v, None)
        arr = ok_v.cast(pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64)
        out[suf] = arr
        fin = arr[np.isfinite(arr)]
        chg = np.flatnonzero(np.isfinite(arr[:-1]) & np.isfinite(arr[1:]) & (np.abs(np.diff(arr)) > 1e-9))
        gaps = np.diff(chg) if len(chg) > 1 else np.array([])
        stats[suf] = {
            "n_good": int(good_np.sum()),
            "good_pct": round(100.0 * float(good_np.sum()) / n_sec, 2),
            "n_finite": int(fin.size),
            "n_unique": int(np.unique(fin).size) if fin.size else 0,
            "vmin": float(np.min(fin)) if fin.size else np.nan,
            "vmax": float(np.max(fin)) if fin.size else np.nan,
            "n_changes": int(len(chg)),
            "med_gap_s": float(np.median(gaps)) if len(gaps) else np.nan,
            "min_gap_s": float(np.min(gaps)) if len(gaps) else np.nan,
        }
    return out, stats


def analyze_four_presses() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    quality_rows: list[dict[str, Any]] = []
    feat_summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for m, slice_list in SLICES.items():
        epoch_str, npz_rel = CFG_R01["machines"][m]
        epoch_ts = pd.Timestamp(epoch_str)
        with np.load(LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=True) as lk:
            starts = lk["cycle_starts"].astype(np.int64)
            anchors = lk["cycle_anchor_sec"].astype(np.float64)
            roles = lk["cycle_split_role"].astype(str)
            recipes = lk["cycle_recipes"].astype(np.float64)
            is_ref = lk["cycle_is_ref"].astype(bool)
            is_leak = lk["cycle_is_leak"].astype(bool)
            is_pin = lk["cycle_is_pin"].astype(bool)
            is_pend = lk["cycle_is_pending"].astype(bool)
            eids = lk["cycle_event_ids"].astype(str)
        with np.load(ROOT / npz_rel / f"{m}.npz", allow_pickle=True) as old_z:
            old_bc = old_z["barcode"].astype(np.float64)
            old_p = old_z["pressure"].astype(np.float64)
            old_t = old_z["temp"].astype(np.float64)

        # Identify first tire of every non-pinhole event
        first_cids: set[int] = set()
        for eid in set(eids[is_leak].tolist()):
            c_ev = np.flatnonzero(is_leak & (eids == eid))
            c_ev = c_ev[np.argsort(starts[c_ev])]
            first_cids.add(int(c_ev[0]))

        # Collect all aligned cycles across this machine's probe slices
        cyc_rows: list[dict[str, Any]] = []
        raw_slices_by_cid: dict[int, tuple[dict[str, np.ndarray], int, int, int]] = {}

        for s_kind, rel_csv, t0_s, t1_s in slice_list:
            t0 = pd.Timestamp(t0_s)
            t1 = pd.Timestamp(t1_s)
            off0 = int((t0 - epoch_ts).total_seconds())
            n_sec = int((t1 - t0).total_seconds())
            ch, st = read_probe_csv(RAW_DIR / rel_csv, m, n_sec)

            # Verify 100% barcode alignment with existing npz!
            bc_new = ch["CU_INF_Barcode_Actual"]
            bc_old = old_bc[off0 : off0 + n_sec]
            both_fin = np.isfinite(bc_new) & np.isfinite(bc_old)
            bc_match = float(np.mean(bc_new[both_fin] == bc_old[both_fin])) if both_fin.any() else 0.0
            LOG.info("%s [%s]: offset=%d..%d (%ds), barcode_match=%.4f%% (%d pts)", m, s_kind, off0, off0 + n_sec, n_sec, 100.0 * bc_match, int(both_fin.sum()))
            if bc_match < 0.999:
                raise ValueError(f"Barcode alignment mismatch on {m} {s_kind}: {bc_match:.4f}")

            for suf, sdict in st.items():
                quality_rows.append({"machine": m, "slice": s_kind, "tag": suf, **sdict})

            # Find all complete cycles fully inside [off0, off0 + n_sec]
            for cid in range(len(starts)):
                s0 = int(starts[cid])
                s1 = int(starts[cid + 1]) if cid + 1 < len(starts) else len(old_p)
                a_f = anchors[cid]
                if not np.isfinite(a_f):
                    continue
                a = int(a_f)
                # Require [s0, min(a+60, s1)] fully inside slice
                e_req = min(a + 60, s1)
                if s0 < off0 or e_req > off0 + n_sec:
                    continue
                if is_pin[cid] or is_pend[cid]:
                    continue

                ls0 = s0 - off0
                la = a - off0
                ls1 = min(s1 - off0, n_sec)
                le60 = min(la + 60, ls1)

                # Pressure crossing h16 for charging alignment
                pp = old_p[s0 : min(s0 + 130, s1)]
                hit16 = np.flatnonzero(pp >= 16.0)
                h16 = int(hit16[0]) if len(hit16) else -1

                row: dict[str, Any] = {
                    "machine": m,
                    "slice": s_kind,
                    "cycle_idx": cid,
                    "recipe": float(recipes[cid]),
                    "is_ref": bool(is_ref[cid]),
                    "is_leak": bool(is_leak[cid]),
                    "is_t1": cid in first_cids,
                    "event_id": str(eids[cid]) if is_leak[cid] else "",
                    "dur_s": float(a - s0),
                    "h16_s": float(h16),
                }

                # Extract comprehensive per-cycle features for EVERY new tag!
                for suf in TAG_SUFFIXES:
                    if suf == "CU_INF_Barcode_Actual" or suf not in ch:
                        continue
                    arr = ch[suf]
                    seg_all = arr[ls0:le60]
                    if int(np.isfinite(seg_all).sum()) < 10:
                        continue
                    short = suf.replace("CU_CU_", "").replace("CU_DM_", "DM_").replace("CU_FAW_", "FAW_").replace("_Actual", "")

                    if suf in BOOL_TAGS:
                        seg_cure = arr[ls0:la]
                        seg_exh = arr[la:le60]
                        row[f"{short}__cure_on_s"] = float(np.nansum(seg_cure > 0.5))
                        row[f"{short}__exh_on_s"] = float(np.nansum(seg_exh > 0.5))
                        row[f"{short}__all_on_s"] = float(np.nansum(seg_all > 0.5))
                        # Hold mid-curing open [h16+60 .. la-10]
                        if h16 >= 0 and la - 10 > ls0 + h16 + 60:
                            seg_hold = arr[ls0 + h16 + 60 : la - 10]
                            row[f"{short}__hold_on_s"] = float(np.nansum(seg_hold > 0.5))
                        # First ON timing during charging (0..120s) and exhaust (la..le60)
                        on_exh = np.flatnonzero(seg_exh > 0.5)
                        row[f"{short}__exh_first_on_s"] = float(on_exh[0]) if len(on_exh) else np.nan
                        on_chg = np.flatnonzero(arr[ls0 : min(ls0 + 120, la)] > 0.5)
                        row[f"{short}__chg_on_s"] = float(len(on_chg))
                        row[f"{short}__chg_last_on_s"] = float(on_chg[-1]) if len(on_chg) else np.nan
                        continue

                    # Continuous / scalar PLC tags
                    fin_all = seg_all[np.isfinite(seg_all)]
                    row[f"{short}__mean"] = float(np.mean(fin_all))
                    row[f"{short}__med"] = float(np.median(fin_all))
                    row[f"{short}__min"] = float(np.min(fin_all))
                    row[f"{short}__max"] = float(np.max(fin_all))
                    row[f"{short}__std"] = float(np.std(fin_all))
                    row[f"{short}__range"] = float(np.max(fin_all) - np.min(fin_all))
                    # Value at key cycle landmarks: start, mid-hold, pre-exhaust, end-of-cycle (post-exhaust)
                    row[f"{short}__start15"] = float(np.nanmedian(arr[ls0 : min(ls0 + 15, la)]))
                    row[f"{short}__pre_exh"] = float(np.nanmedian(arr[max(ls0, la - 30) : la]))
                    row[f"{short}__end_val"] = float(np.nanmedian(arr[max(la, le60 - 15) : le60]))
                    row[f"{short}__exh_delta"] = float(np.nanmax(arr[la:le60]) - row[f"{short}__pre_exh"])
                    row[f"{short}__exh_min_delta"] = float(np.nanmin(arr[la:le60]) - row[f"{short}__pre_exh"])

                    # Hold & early-cooling dynamics (critical for PT100T, EST, ADTT, MoldSegment!)
                    if h16 >= 8 and ls0 + h16 + 30 <= la:
                        t_i = float(np.nanmedian(arr[ls0 : ls0 + min(15, h16)]))
                        t_l = float(np.nanmedian(arr[ls0 + h16 : ls0 + h16 + 30]))
                        row[f"{short}__early_drop30"] = t_i - t_l
                        row[f"{short}__at_h16_plus30"] = t_l
                    h0 = (ls0 + h16 + 60) if h16 >= 0 else (ls0 + 120)
                    h1 = la - 30
                    if h1 - h0 >= 60:
                        seg_h = arr[h0:h1]
                        row[f"{short}__hold_mean"] = float(np.nanmean(seg_h))
                        row[f"{short}__hold_min"] = float(np.nanmin(seg_h))
                        row[f"{short}__hold_max"] = float(np.nanmax(seg_h))
                        row[f"{short}__hold_slope"] = float(np.nanmedian(seg_h[-60:]) - np.nanmedian(seg_h[:60]))
                        row[f"{short}__hold_std"] = float(np.nanstd(seg_h))
                        # Mid-cure dip or surge relative to start of hold
                        row[f"{short}__hold_rise_max"] = float(np.nanmax(seg_h) - np.nanmedian(seg_h[:30]))
                        row[f"{short}__hold_drop_max"] = float(np.nanmedian(seg_h[:30]) - np.nanmin(seg_h))

                    # Also check live update timing inside cycle (for cycle-summary tags like CTC, DurationDrain, DurationPressUp)
                    ch_in = np.flatnonzero(np.isfinite(seg_all[:-1]) & np.isfinite(seg_all[1:]) & (np.abs(np.diff(seg_all)) > 1e-9))
                    row[f"{short}__n_step_in_cyc"] = float(len(ch_in))
                    row[f"{short}__first_chg_rel_s"] = float(ch_in[0]) if len(ch_in) else np.nan
                    # Value at end of curing (just before exhaust) vs post-exhaust (to check causality!)
                    if ls1 > la + 5:
                        row[f"{short}__post_exh_final"] = float(arr[ls1 - 1]) if np.isfinite(arr[ls1 - 1]) else np.nan

                # Also compute cross-channel physics combos!
                if "CU_CU_TemperaturePT100T_Actual" in ch and "CU_CU_TemperatureEST_Actual" in ch:
                    pt = ch["CU_CU_TemperaturePT100T_Actual"]
                    es = ch["CU_CU_TemperatureEST_Actual"]
                    h0 = (ls0 + h16 + 60) if h16 >= 0 else (ls0 + 120)
                    h1 = la - 30
                    if h1 - h0 >= 60:
                        diff_pe = pt[h0:h1] - es[h0:h1]
                        if np.isfinite(diff_pe).sum() >= 30:
                            row["COMBO_PT100T_minus_EST__hold_mean"] = float(np.nanmean(diff_pe))
                            row["COMBO_PT100T_minus_EST__hold_min"] = float(np.nanmin(diff_pe))
                            row["COMBO_PT100T_minus_EST__hold_max"] = float(np.nanmax(diff_pe))
                            row["COMBO_PT100T_minus_EST__hold_slope"] = float(np.nanmedian(diff_pe[-60:]) - np.nanmedian(diff_pe[:60]))
                if "CU_CU_TemperaturePT100T_Actual" in ch and "CU_CU_TemperatureMoldSegment_Actual" in ch:
                    pt = ch["CU_CU_TemperaturePT100T_Actual"]
                    ms = ch["CU_CU_TemperatureMoldSegment_Actual"]
                    h0 = (ls0 + h16 + 60) if h16 >= 0 else (ls0 + 120)
                    h1 = la - 30
                    if h1 - h0 >= 60:
                        diff_pm = pt[h0:h1] - ms[h0:h1]
                        if np.isfinite(diff_pm).sum() >= 30:
                            row["COMBO_PT100T_minus_Mold__hold_mean"] = float(np.nanmean(diff_pm))
                            row["COMBO_PT100T_minus_Mold__hold_min"] = float(np.nanmin(diff_pm))

                cyc_rows.append(row)
                if is_leak[cid]:
                    raw_slices_by_cid[cid] = (ch, ls0, la, ls1)

        df = pd.DataFrame(cyc_rows).sort_values("cycle_idx").reset_index(drop=True)
        # Add inter-cycle delta (current - previous cycle of same recipe inside slice)
        meta_cols = {"machine", "slice", "cycle_idx", "recipe", "is_ref", "is_leak", "is_t1", "event_id", "dur_s", "h16_s"}
        base_fcols = [c for c in df.columns if c not in meta_cols]
        # Only compute d1 when cycle_idx is strictly consecutive (cid - prev_cid == 1 and same recipe)
        prev_cid = df["cycle_idx"].shift(1)
        prev_rec = df["recipe"].shift(1)
        consec = (df["cycle_idx"] - prev_cid == 1) & (df["recipe"] == prev_rec)
        d1_dict = {}
        for c in base_fcols:
            if "__n_step" in c or "__first_chg" in c:
                continue
            d1_dict[f"d1__{c}"] = np.where(consec, df[c] - df[c].shift(1), np.nan)
        df = pd.concat([df, pd.DataFrame(d1_dict, index=df.index)], axis=1)
        df.to_csv(OUT_DIR / f"{m}_probe_cycles.csv", index=False, encoding="utf-8-sig")

        fcols = [c for c in df.columns if c not in meta_cols]
        ev_list = sorted(set(df.loc[df["is_leak"], "event_id"].tolist()))
        LOG.info("%s aligned cycles: total=%d, ref=%d, leak_tires=%d, events=%s", m, len(df), int(df["is_ref"].sum()), int(df["is_leak"].sum()), ev_list)

        # Evaluate EACH event (specifically comparing same-recipe normal cycles vs T1 AND vs All leak tires!)
        for eid in ev_list:
            ev_df = df[df["event_id"] == eid].sort_values("cycle_idx")
            rec0 = float(ev_df.iloc[0]["recipe"])
            t1_row = ev_df.iloc[0]
            t1_cid = int(t1_row["cycle_idx"])
            norm_same = df[df["is_ref"] & (df["recipe"] == rec0)]
            norm_pool = norm_same if len(norm_same) >= 20 else df[df["is_ref"]]
            pool_tag = f"same_rec({len(norm_same)})" if len(norm_same) >= 20 else f"all_ref({len(norm_pool)})"

            for col in fcols:
                nv = norm_pool[col].dropna().to_numpy(dtype=np.float64)
                lv = ev_df[col].dropna().to_numpy(dtype=np.float64)
                v1 = float(t1_row[col]) if pd.notna(t1_row[col]) else np.nan
                if len(nv) < 20 or not np.isfinite(v1):
                    continue
                med = float(np.median(nv))
                mad = float(np.median(np.abs(nv - med)))
                std = float(np.std(nv))
                sc = max(mad / 0.6745, std * 0.25, 1e-6)
                if std < 1e-9 and abs(v1 - med) < 1e-9 and (len(lv) == 0 or np.max(np.abs(lv - med)) < 1e-9):
                    continue
                z_t1 = (v1 - med) / sc
                rk_hi = 100.0 * float(np.mean(nv >= v1))
                rk_lo = 100.0 * float(np.mean(nv <= v1))
                side = "HI" if rk_hi <= rk_lo else "LO"
                tail_pct = min(rk_hi, rk_lo)
                n_extreme = int(np.sum(nv >= v1)) if side == "HI" else int(np.sum(nv <= v1))

                # Also Mann-Whitney U on all leak tires of this event vs normal pool
                if len(lv) >= 2:
                    try:
                        _, mwu_p = mannwhitneyu(lv, nv, alternative="two-sided")
                        mwu_p = float(mwu_p)
                    except ValueError:
                        mwu_p = 1.0
                    med_l = float(np.median(lv))
                    z_all = (med_l - med) / sc
                    # Worst / best tire z across event
                    z_ev_max = float(np.max(np.abs((lv - med) / sc)))
                else:
                    mwu_p = np.nan
                    med_l = v1
                    z_all = z_t1
                    z_ev_max = abs(z_t1)

                feat_summary_rows.append(
                    {
                        "machine": m,
                        "event_id": eid,
                        "t1_cid": t1_cid,
                        "n_leak_tires": len(ev_df),
                        "norm_pool": pool_tag,
                        "n_norm": len(nv),
                        "feature": col,
                        "tag_base": col.replace("d1__", "").split("__")[0],
                        "side": side,
                        "t1_val": v1,
                        "norm_med": med,
                        "norm_q05": float(np.quantile(nv, 0.05)),
                        "norm_q95": float(np.quantile(nv, 0.95)),
                        "z_t1": z_t1,
                        "tail_pct_t1": tail_pct,
                        "n_norm_more_extreme_t1": n_extreme,
                        "leak_all_med": med_l,
                        "z_leak_all": z_all,
                        "z_ev_max": z_ev_max,
                        "mwu_p_all": mwu_p,
                    }
                )

            # Save neighbor comparison for key channels around T1
            idx_t1 = int(df.index[df["cycle_idx"] == t1_cid][0])
            nb = df.iloc[max(0, idx_t1 - 3) : min(len(df), idx_t1 + len(ev_df) + 2)].copy()
            nb["ref_event"] = eid
            detail_rows.append(nb)

    q_df = pd.DataFrame(quality_rows)
    s_df = pd.DataFrame(feat_summary_rows)
    d_df = pd.concat(detail_rows, ignore_index=True) if detail_rows else pd.DataFrame()
    q_df.to_csv(OUT_DIR / "tag_quality_and_cadence.csv", index=False, encoding="utf-8-sig")
    s_df.to_csv(OUT_DIR / "normal_vs_leak_feature_audit.csv", index=False, encoding="utf-8-sig")
    d_df.to_csv(OUT_DIR / "event_neighbor_traces.csv", index=False, encoding="utf-8-sig")
    return q_df, s_df, d_df


def analyze_cuk19() -> pd.DataFrame:
    """Analyze CUK19 3-day PT100InBladder + Pressure + 5 FC60 X/ leaked tires."""
    fc = pd.read_csv(RAW_DIR / "CUK19/CUK19_FC60_20261222-20261224.csv", dtype=str)
    # Find barcode column
    bc_col = [c for c in fc.columns if "bar" in c.lower() or "code" in c.lower() or "id" in c.lower()]
    LOG.info("CUK19 FC60 cols=%s, rows=%d", list(fc.columns), len(fc))
    n_sec = 3 * 86400
    ch, st = read_probe_csv(RAW_DIR / "CUK19/CUK19_FC60_20261222_000000-20261224_235959.csv", "CUK19", n_sec)
    bc = ch["CU_INF_Barcode_Actual"]
    pt = ch["CU_CU_TemperaturePT100InBladder_Actual"]
    pr = ch["CU_CU_PressureInBladder_Actual"]
    rec = ch["CU_INF_IDRecipe_Actual"]

    # Segment cycles by contiguous non-NaN barcode blocks >= 300s
    # Match FC60 barcodes
    fc_bcs = set()
    for col in fc.columns:
        vals = fc[col].dropna().astype(str).str.strip().tolist()
        if any(v.isdigit() and len(v) >= 8 for v in vals):
            fc_bcs.update(float(v) for v in vals if v.isdigit())
    LOG.info("CUK19 FC60 matched numeric barcodes: %s", sorted(fc_bcs))

    # Build cycles where barcode is valid & constant for >= 400s
    starts = []
    ends = []
    bcs = []
    i = 0
    while i < n_sec:
        if not np.isfinite(bc[i]) or bc[i] <= 0:
            i += 1
            continue
        cur = bc[i]
        j = i + 1
        while j < n_sec and bc[j] == cur:
            j += 1
        if j - i >= 350:
            starts.append(i)
            ends.append(j)
            bcs.append(cur)
        i = j

    rows = []
    for k, (s0, s1, bval) in enumerate(zip(starts, ends, bcs)):
        p_seg = pr[s0:s1]
        t_seg = pt[s0:s1]
        hit16 = np.flatnonzero(p_seg >= 16.0)
        h16 = int(hit16[0]) if len(hit16) else -1
        # Find exhaust anchor: first drop below 8 bar after peak > 14 bar and > 300s
        a_rel = -1
        if h16 >= 0 and len(p_seg) > h16 + 200:
            post_p = p_seg[h16 + 200 :]
            drop = np.flatnonzero(post_p < 8.0)
            if len(drop):
                a_rel = h16 + 200 + int(drop[0])
        is_lk = bval in fc_bcs
        t_init = float(np.nanmedian(t_seg[: min(15, max(1, h16))])) if h16 >= 8 else np.nan
        t_lat30 = float(np.nanmedian(t_seg[h16 : h16 + 30])) if (h16 >= 8 and h16 + 30 <= len(t_seg)) else np.nan
        cool30 = t_init - t_lat30 if (np.isfinite(t_init) and np.isfinite(t_lat30)) else np.nan
        exh_rise30 = np.nan
        if a_rel > 60 and a_rel + 30 <= len(t_seg):
            tpre = float(np.nanmedian(t_seg[a_rel - 40 : a_rel - 10]))
            exh_rise30 = float(np.nanmax(t_seg[a_rel : a_rel + 30]) - tpre)
        rows.append(
            {
                "cycle_k": k,
                "start_s": s0,
                "dur_s": s1 - s0,
                "barcode": int(bval),
                "recipe": float(np.nanmedian(rec[s0:s1])) if np.isfinite(rec[s0:s1]).any() else np.nan,
                "is_fc60_leak": is_lk,
                "h16_s": h16,
                "t_init": t_init,
                "t_lat30": t_lat30,
                "cool30": cool30,
                "exh_rise30": exh_rise30,
                "pt_hold_med": float(np.nanmedian(t_seg[h16 + 60 : a_rel - 30])) if (h16 >= 0 and a_rel - 30 > h16 + 120) else np.nan,
                "pt_hold_min": float(np.nanmin(t_seg[h16 + 60 : a_rel - 30])) if (h16 >= 0 and a_rel - 30 > h16 + 120) else np.nan,
            }
        )
    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT_DIR / "cuk19_pt100_cycles.csv", index=False, encoding="utf-8-sig")
    return cdf


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_sha256()

    q_df, s_df, _ = analyze_four_presses()
    cuk_df = analyze_cuk19()

    print("\n================ 1. NEW PLC TAGS DATA QUALITY & TRUE REFRESH CADENCE ================")
    q_agg = (
        q_df[q_df["slice"] == "normal"]
        .groupby("tag", as_index=False)
        .agg(
            machines=("machine", "count"),
            min_good_pct=("good_pct", "min"),
            med_unique=("n_unique", "median"),
            med_changes_24h=("n_changes", "median"),
            med_gap_s=("med_gap_s", "median"),
            min_gap_s=("min_gap_s", "min"),
        )
    )
    print(q_agg.to_string(index=False))

    print("\n================ 2. TOP SIGNIFICANT FEATURES PER BLIND EVENT (T1 FIRST TIRE) ================")
    for (m, eid), grp in s_df.groupby(["machine", "event_id"]):
        # Best feature per tag_base for T1
        g_t1 = grp.sort_values(["tail_pct_t1", "z_t1"], ascending=[True, False])
        # Keep top 12 distinct tag/feature combos with tail_pct <= 5.0% or |z_t1| >= 2.5
        sig = g_t1[(g_t1["tail_pct_t1"] <= 5.0) | (g_t1["z_t1"].abs() >= 2.5)].drop_duplicates(subset=["tag_base", "side"]).head(10)
        print(f"\n--- {m} | {eid} (T1=c{int(grp['t1_cid'].iloc[0])}, n_leak={int(grp['n_leak_tires'].iloc[0])}, pool={grp['norm_pool'].iloc[0]}) ---")
        if len(sig) == 0:
            print("  [NO feature reached tail<=5% or |z|>=2.5 on T1!]")
        else:
            for _, r in sig.iterrows():
                print(
                    f"  {r['feature']:40s} {r['side']:2s} | T1={r['t1_val']:9.3f} vs NormMed={r['norm_med']:9.3f} [{r['norm_q05']:.2f},{r['norm_q95']:.2f}] | "
                    f"z_T1={r['z_t1']:+6.2f} | tail={r['tail_pct_t1']:5.2f}% ({int(r['n_norm_more_extreme_t1'])}/{int(r['n_norm'])}) | "
                    f"AllLeakMed={r['leak_all_med']:8.3f} (MWU p={r['mwu_p_all']:.4g})"
                )

    print("\n================ 3. CROSS-EVENT CONSISTENT SIGNIFICANT FEATURES (NORMAL vs ALL LEAK TIRES, MWU p<0.05) ================")
    sig_all = s_df[s_df["mwu_p_all"] < 0.05].copy()
    if len(sig_all):
        cross = (
            sig_all.groupby(["feature", "side"], as_index=False)
            .agg(
                n_events_sig=("event_id", "nunique"),
                events=("event_id", lambda x: ",".join(sorted(set(x)))),
                med_tail_t1=("tail_pct_t1", "median"),
                med_z_t1=("z_t1", "median"),
                med_z_all=("z_leak_all", "median"),
                min_mwu_p=("mwu_p_all", "min"),
            )
            .sort_values(["n_events_sig", "med_tail_t1"], ascending=[False, True])
        )
        print(cross.head(25).to_string(index=False))
    else:
        print("  None reached MWU p < 0.05")

    print("\n================ 4. CUK19 (PT100InBladder) 3-DAY AUDIT ================")
    n_tot = len(cuk_df)
    lk_df = cuk_df[cuk_df["is_fc60_leak"]].sort_values("cycle_k")
    nm_df = cuk_df[~cuk_df["is_fc60_leak"]]
    print(f"CUK19 cycles={n_tot}, normal={len(nm_df)}, FC60_leak={len(lk_df)} (factory FAW=0/5!)")
    for col in ("cool30", "exh_rise30", "t_lat30", "pt_hold_med", "pt_hold_min"):
        nv = nm_df[col].dropna().to_numpy()
        lv = lk_df[col].dropna().to_numpy()
        if len(nv) and len(lv):
            _, p = mannwhitneyu(lv, nv, alternative="two-sided")
            print(f"  {col:14s}: norm_med={np.median(nv):6.2f} [q05={np.quantile(nv,0.05):6.2f}, q95={np.quantile(nv,0.95):6.2f}] | leak_vals={np.round(lv,2).tolist()} | MWU p={p:.5g}")
    print("\nCUK19 5 leaked tires + 2 preceding normal cycles:")
    if len(lk_df):
        k0 = int(lk_df["cycle_k"].min())
        k1 = int(lk_df["cycle_k"].max())
        print(cuk_df[(cuk_df["cycle_k"] >= k0 - 2) & (cuk_df["cycle_k"] <= k1 + 1)][["cycle_k", "barcode", "recipe", "is_fc60_leak", "h16_s", "t_init", "t_lat30", "cool30", "exh_rise30", "pt_hold_med"]].to_string(index=False))

    LOG.info("Completed T02-B05 fast probe audit in %.2fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
