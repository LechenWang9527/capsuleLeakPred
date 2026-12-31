"""T02-B06-R02 One-Shot Zero-Tuning Blind Stress Test on 5 Never-Seen 1s B-H Presses.

Presses (189 machine-days across B/D/F/G/H zones, June-December 2026):
  - Full 5-channel (with IDRecipe): CUB03 (Nov-Dec), CUD04 (Jul-Sep), CUH15 (Jun-Jul)
  - Missing-IDRecipe resilience test: CUF18 (Jun-Jul), CUG09 (Aug-Sep)

Strict protocol:
  1. Ingests read-only from F:/WangLechen/PIN8_V1_含CUH15.zip (zero label reads).
  2. Runs frozen R01 winner (--winner-mode) plus locked B0_StaticRef reference strictly blind.
  3. Persists SHA-256 lock (labels_read_before_lock = 0).
  4. Post-lock verifies 5/5 hashes, then loads June-Dec FC60 & SmallHole tables for audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_B1_DIR = T02_DIR / "b06_new_press_batch1"
for p in (str(THIS_DIR), str(T02_DIR), str(B04_DIR), str(B06_B1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engines import reproduce_c1_branch
from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from evaluate_batch1 import FC60_CSV_SOURCES, FC60_XLSX_SOURCES, SMALL_HOLE_XLSX, _read_xlsx_rows, group_events
from read_case_curves import MODEL, RUN
from run_b06_r01_ablation import CFG_R02, _sha256_file, extract_c1_checkpoints_blind
from universal_calibrator import merge_c1_and_e1, run_online_c1_calibration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b06_r02")

ZIP_PATH = Path("F:/WangLechen/PIN8_V1_含CUH15.zip")
INTERIM_DIR = ROOT / "data/interim/t02_dataset/b06_unseen_bh"
OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r02_unseen5_blind"

UNSEEN_5 = ("CUB03", "CUD04", "CUH15", "CUF18", "CUG09")

TAG_MAP = {
    "CU_INF_Barcode_Actual": "barcode",
    "CU_INF_IDRecipe_Actual": "recipe",
    "CU_CU_TemperaturePT100InBladder_Actual": "temp",
    "CU_CU_PressureInBladder_Actual": "pressure",
    "CU_CU_PressureInBladder_Setpoint": "setpoint",
}


def ingest_unseen5_from_zip() -> dict[str, dict[str, Any]]:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = INTERIM_DIR / "ingest_summary.json"
    if sum_path.exists() and all((INTERIM_DIR / f"{m}.npz").exists() for m in UNSEEN_5):
        LOG.info("Reusing cached blind npz arrays in %s", INTERIM_DIR)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    summary: dict[str, dict[str, Any]] = {}
    fields = ["Workcenter", "Tag", "TimeStamp", "QualityState", "Value"]

    with zipfile.ZipFile(ZIP_PATH) as zf:
        by_m: dict[str, list[str]] = {m: [] for m in UNSEEN_5}
        for n in sorted(zf.namelist()):
            if not n.endswith(".csv"):
                continue
            bn = Path(n).name
            m = bn.split("_")[0]
            if m in by_m:
                by_m[m].append(n)

        for m in UNSEEN_5:
            t0 = time.perf_counter()
            files = sorted(by_m[m])
            # First pass on filenames to determine exact [start, end) span; verify from actual timestamps
            ts_chunks: dict[str, list[np.ndarray]] = {}
            val_chunks: dict[str, list[np.ndarray]] = {}
            for fn in files:
                with zf.open(fn) as fp:
                    reader = pacsv.open_csv(
                        fp,
                        read_options=pacsv.ReadOptions(skip_rows=1, block_size=16 << 20),
                        convert_options=pacsv.ConvertOptions(
                            include_columns=fields,
                            column_types={f: pa.string() for f in fields},
                        ),
                    )
                    for block in reader:
                        wc, col, ts, quality, val = block.columns
                        for tag in col.unique().to_pylist():
                            suf = tag[len(m) + 1 :] if tag.startswith(m + "_") else tag
                            if suf not in TAG_MAP:
                                continue
                            key = TAG_MAP[suf]
                            mask = pc.equal(col, tag)
                            t_sec = (
                                pc.strptime(
                                    pc.utf8_slice_codeunits(pc.filter(ts, mask), 0, 19),
                                    format="%m/%d/%Y %H:%M:%S",
                                    unit="s",
                                )
                                .cast(pa.int64())
                                .to_numpy()
                            )
                            good = pc.equal(pc.filter(quality, mask), "Good")
                            v = pc.utf8_trim_whitespace(pc.filter(val, mask))
                            if key == "barcode":
                                v = pc.utf8_trim(v, "'")
                            valid = pc.and_(good, pc.not_equal(v, ""))
                            dtype = pa.float64() if key == "barcode" else pa.float32()
                            x = pc.cast(pc.if_else(valid, v, None), dtype).to_numpy(zero_copy_only=False)
                            ts_chunks.setdefault(key, []).append(t_sec)
                            val_chunks.setdefault(key, []).append(x)

            t_min = min(int(np.min(np.concatenate(v))) for v in ts_chunks.values())
            t_max = max(int(np.max(np.concatenate(v))) for v in ts_chunks.values())
            n_sec = t_max - t_min + 1
            epoch_iso = str(np.datetime64(t_min, "s"))
            end_iso = str(np.datetime64(t_max + 1, "s"))

            arrays: dict[str, np.ndarray] = {}
            for key in ("barcode", "recipe", "temp", "pressure", "setpoint"):
                dt = np.float64 if key == "barcode" else np.float32
                arr = np.full(n_sec, np.nan, dtype=dt)
                if key in ts_chunks:
                    tt = np.concatenate(ts_chunks[key]) - t_min
                    vv = np.concatenate(val_chunks[key])
                    arr[tt] = vv
                arrays[key] = arr

            # Mask PT100 sentinels cleanly
            t_arr = arrays["temp"]
            sent = np.isfinite(t_arr) & ((t_arr <= 0.0) | (t_arr >= 300.0))
            n_sent = int(sent.sum())
            if n_sent:
                t_arr = t_arr.copy()
                t_arr[sent] = np.nan
                arrays["temp"] = t_arr

            prod = np.isfinite(arrays["barcode"]) & np.isfinite(arrays["pressure"]) & (arrays["pressure"] > 10.0)
            pt_ok = arrays["temp"][prod & np.isfinite(arrays["temp"])]
            t_med = float(np.median(pt_ok))
            rec_present = bool(np.any(np.isfinite(arrays["recipe"]) & (arrays["recipe"] > 0)))

            np.savez(INTERIM_DIR / f"{m}.npz", **arrays)
            summary[m] = {
                "machine": m,
                "epoch_local": epoch_iso,
                "end_local": end_iso,
                "days": round(n_sec / 86400.0, 2),
                "n_sec": n_sec,
                "n_files": len(files),
                "recipe_present": rec_present,
                "n_sentinel_masked": n_sent,
                "prod_temp_med": round(t_med, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            LOG.info(
                "Ingested %s: %.1f days (%s .. %s) | med=%.1fC | recipe=%s | sentinels=%d | %.1fs",
                m, summary[m]["days"], epoch_iso[:10], end_iso[:10], t_med, rec_present, n_sent, summary[m]["elapsed_s"],
            )

    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def load_fc60_for_machines(machines: tuple[str, ...]) -> pd.DataFrame:
    recs: list[dict[str, str]] = []
    tset = set(machines)
    for p in FC60_XLSX_SOURCES:
        if not p.exists():
            continue
        rows = _read_xlsx_rows(p)
        hdr_idx = -1
        for i, r in enumerate(rows[:10]):
            if "BC" in [x.strip() for x in r] and "Cav." in [x.strip() for x in r]:
                hdr_idx = i
                break
        if hdr_idx < 0:
            continue
        hdr = [x.strip() for x in rows[hdr_idx]]
        i_bc, i_cav = hdr.index("BC"), hdr.index("Cav.")
        i_cls = hdr.index("Cls.") if "Cls." in hdr else -1
        i_ct = hdr.index("Curing Time") if "Curing Time" in hdr else -1
        i_an = hdr.index("Anom.c.") if "Anom.c." in hdr else -1
        for r in rows[hdr_idx + 1 :]:
            if len(r) <= max(i_bc, i_cav):
                continue
            cav = r[i_cav].strip()
            if cav not in tset:
                continue
            an = r[i_an].strip() if (i_an >= 0 and i_an < len(r)) else "60"
            if an and an not in ("60", "60.0"):
                continue
            bc = r[i_bc].strip().strip("'").split(".")[0]
            if not bc.isdigit():
                continue
            cls = r[i_cls].strip() if (i_cls >= 0 and i_cls < len(r)) else ""
            ct = r[i_ct].strip() if (i_ct >= 0 and i_ct < len(r)) else ""
            recs.append({"machine": cav, "barcode": bc, "cls": cls, "curing_time": ct, "source": p.name})
    for p in FC60_CSV_SOURCES:
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype=str).fillna("")
        for _, r in df.iterrows():
            cav = str(r.get("Cav.", "")).strip()
            if cav not in tset:
                continue
            bc = str(r.get("BC", "")).strip().strip("'").split(".")[0]
            if not bc.isdigit():
                continue
            recs.append({
                "machine": cav, "barcode": bc,
                "cls": str(r.get("Cls.", "")).strip(),
                "curing_time": str(r.get("Curing Time", "")).strip(),
                "source": p.name,
            })
    if not recs:
        return pd.DataFrame(columns=["machine", "barcode", "cls", "curing_time", "source"])
    df_all = pd.DataFrame(recs)
    df_all["cls_prio"] = df_all["cls"].map({"X/": 0, "O/": 1, "R/": 2}).fillna(3)
    return df_all.sort_values(["machine", "barcode", "cls_prio"]).drop_duplicates(["machine", "barcode"]).drop(columns=["cls_prio"]).reset_index(drop=True)


def load_small_hole_dates(machines: tuple[str, ...]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {m: set() for m in machines}
    if not SMALL_HOLE_XLSX.exists():
        return out
    rows = _read_xlsx_rows(SMALL_HOLE_XLSX)
    hdr = [x.strip() for x in rows[0]]
    for r in rows[1:]:
        if len(r) < 10:
            continue
        m = r[hdr.index("机台")].strip() if "机台" in hdr else ""
        if m in out:
            d_raw = r[hdr.index("Date")].strip() if "Date" in hdr else ""
            if d_raw.replace(".", "", 1).isdigit():
                dt = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(d_raw), unit="D")
                out[m].add(dt.strftime("%Y-%m-%d"))
    return out


def compute_max_consec(mask_norm: np.ndarray, alarms: np.ndarray) -> int:
    best = cur = 0
    for ok, al in zip(mask_norm, alarms):
        if ok and al:
            cur += 1
            best = max(best, cur)
        elif ok:
            cur = 0
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner-mode", required=True, choices=["U1", "U2a", "U2b", "U2c", "U3"])
    args = parser.parse_args()
    wmode = args.winner_mode

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite one-shot blind dir: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = ingest_unseen5_from_zip()

    weights = (MODEL / "c1.model").read_bytes()
    assert hashlib.sha256(weights).hexdigest() == RUN["model_sha256"]
    model = lgb.Booster(model_str=weights.decode("utf-8"))

    # --- BLIND LOCK PHASE (labels_read_before_lock = 0) ---
    hashes: dict[str, str] = {}
    for m in UNSEEN_5:
        t0 = time.perf_counter()
        info = summary[m]
        split_df, cp, recipes, clean = extract_c1_checkpoints_blind(
            m, INTERIM_DIR / f"{m}.npz", "temp", info["epoch_local"], model
        )
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        e1_dec = decide_rolling_conformal_branch(
            split_df,
            e1_df["e1_score"].to_numpy(dtype=np.float64),
            e1_df["e1_offset_s"].to_numpy(dtype=np.float64),
            e1_df["e1_recipe"].to_numpy(dtype=np.float64),
            CFG_R02,
            alpha=0.004,
        )
        b0_c1 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.005, relax_gate=False)
        win_c1 = run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode=wmode)

        ev = split_df["role"].eq("eval").to_numpy()
        out = split_df.loc[ev, ["cycle_idx", "start_s", "anchor_s", "barcode", "recipe"]].copy()
        out.insert(0, "machine", m)
        for tag, c1_res in [("B0_StaticRef", b0_c1), (f"Winner_{wmode}", win_c1)]:
            sc, al, tm, br = merge_c1_and_e1(c1_res, e1_dec)
            out[f"{tag}_scorable"] = sc[ev]
            out[f"{tag}_alarm"] = al[ev]
            out[f"{tag}_time"] = tm[ev]
            out[f"{tag}_branch"] = br[ev]
            out[f"{tag}_c1_alarm"] = c1_res["alarm"][ev]
        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        LOG.info(
            "UNSEEN5 %s locked in %.1fs | eval=%d | recipe=%s | B0_al=%d | Win(%s)_al=%d",
            m, time.perf_counter() - t0, len(out), info["recipe_present"],
            int(out["B0_StaticRef_alarm"].sum()), wmode, int(out[f"Winner_{wmode}_alarm"].sum()),
        )

    lock = {
        "stage": "T02-B06-R02",
        "winner_mode": wmode,
        "labels_read_before_lock": 0,
        "frozen_c1_sha256": RUN["model_sha256"],
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    LOG.info("Locked 5/5 unseen B-H blind predictions (labels_read_before_lock=0)")

    # --- POST-LOCK AUDIT ---
    for fn, exp in hashes.items():
        assert _sha256_file(OUT_DIR / fn) == exp
    fc60 = load_fc60_for_machines(UNSEEN_5)
    sh_dates = load_small_hole_dates(UNSEEN_5)
    LOG.info("Post-lock loaded %d FC60 records across unseen 5 presses", len(fc60))

    rows = []
    ev_rows = []
    for m in UNSEEN_5:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        ep = pd.Timestamp(summary[m]["epoch_local"])
        df["date"] = (ep + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d")
        m_fc = fc60[fc60["machine"] == m]
        any_bcs = set(m_fc["barcode"])
        x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
        is_any = df["barcode"].isin(any_bcs).to_numpy()
        is_x = df["barcode"].isin(x_bcs).to_numpy()

        # Split X/ events into pinhole (date matches Small Hole Data +-1d) vs non-pinhole
        ev_x = df[is_x].sort_values("cycle_idx")
        groups = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        sh_d = sh_dates[m]
        nonpin_groups = []
        pin_groups = []
        for gi, g in enumerate(groups, 1):
            sub = df[df["cycle_idx"].isin(g)].sort_values("cycle_idx")
            d0 = sub.iloc[0]["date"]
            is_pin = any(abs((pd.Timestamp(d0) - pd.Timestamp(sd)).days) <= 1 for sd in sh_d)
            (pin_groups if is_pin else nonpin_groups).append(g)
            ev_rows.append(dict(
                machine=m, event_id=f"{m}-E{gi:02d}", date=d0, is_pinhole=is_pin,
                n_tires=len(sub), t1_bc=sub.iloc[0]["barcode"],
                B0_t1=bool(sub.iloc[0]["B0_StaticRef_alarm"]),
                Win_t1=bool(sub.iloc[0][f"Winner_{wmode}_alarm"]),
                Win_tires=f"{int(sub[f'Winner_{wmode}_alarm'].sum())}/{len(sub)}",
                Win_branch=str(sub.iloc[0][f"Winner_{wmode}_branch"]),
            ))

        for tag in ("B0_StaticRef", f"Winner_{wmode}"):
            al = df[f"{tag}_alarm"].astype(bool).to_numpy()
            sc = df[f"{tag}_scorable"].astype(bool).to_numpy()
            fa = int((al & ~is_any).sum())
            denom = int((sc & ~is_any).sum())
            np_t1 = sum(1 for g in nonpin_groups if bool(al[df["cycle_idx"].to_numpy() == g[0]].any()))
            p_t1 = sum(1 for g in pin_groups if bool(al[df["cycle_idx"].to_numpy() == g[0]].any()))
            rows.append(dict(
                machine=m, zone=m[2], span=f"{summary[m]['epoch_local'][:10]}..{summary[m]['end_local'][:10]}",
                recipe=summary[m]["recipe_present"], arm=tag,
                eval_cycles=len(df), cov_pct=round(100.0 * sc.mean(), 2),
                nonpin_T1=f"{np_t1}/{len(nonpin_groups)}",
                pin_T1=f"{p_t1}/{len(pin_groups)}",
                oog_fa=fa, oog_scorable=denom,
                oog_fa_pm=round(1000.0 * fa / max(1, denom), 2),
                max_consec_fa=compute_max_consec(sc & ~is_any, al),
            ))

    res_df = pd.DataFrame(rows)
    ev_df = pd.DataFrame(ev_rows)
    res_df.to_csv(OUT_DIR / "r02_unseen5_summary.csv", index=False, encoding="utf-8-sig")
    ev_df.to_csv(OUT_DIR / "r02_unseen5_events.csv", index=False, encoding="utf-8-sig")
    print("\n================ T02-B06-R02 UNSEEN 5 PRESSES BLIND STRESS TEST ================")
    print(res_df.to_string(index=False))
    if len(ev_df):
        print("\n=== UNSEEN 5 MATCHED FC60 X/ EVENTS ===")
        print(ev_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
