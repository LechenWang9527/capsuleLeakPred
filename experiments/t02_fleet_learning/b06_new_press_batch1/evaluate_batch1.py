"""Post-lock independent evaluator for Batch-1 5 new presses (T02-B06).

Strictly verifies 5/5 SHA-256 prediction lock hashes BEFORE loading any FC60 /
pinhole label files. Aggregates all FC60 sources (Oct-Dec 2026), deduplicates
by (machine, barcode), aligns every FC60 record (X/ and O/R separately) to
eval cycles, groups consecutive/nearby leak tires into events (<=12 cycles or <=3h),
and compares Factory FAW vs frozen M0_5pm vs frozen R02_Online_Main.
"""
from __future__ import annotations

import hashlib
import json
import logging
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("evaluate_batch1")

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"
RUN_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_new_press_batch1/run01"

TARGET_MACHINES = ("CUB22", "CUA06", "CUC11", "CUA13", "CUK19")

FC60_XLSX_SOURCES = [
    ROOT / "data/raw/batch_20261225_b03_recipe_cases/03_FC60_Mainhall_20261115_to_20261130_allcls.xlsx",
    ROOT / "data/raw/labels_20261221/Y2026 12.01-12.20 Mainhall FC60.xlsx",
    ROOT / "data/raw/batch_20261225_cu914_cu920/01_FC60_Mainhall_20261210_to_20261220_allcls.xlsx",
    ROOT / "data/raw/labels_20261225_fc60_hh1_01/02_FC60_Mainhall_20261205.xlsx",
    ROOT / "data/raw/labels_20261225_fc60_hh1_01/01_FC60_Mainhall_20261220_to_now.xlsx",
    ROOT / "data/raw/labels_20261225/FC60_X means Scrap (1).xlsx",
    ROOT / "data/raw/labels_20261225/FC60 Mainhall 2026.06-2026.10 (1).xlsx",
    Path("C:/Users/WangLC/.gemini/antigravity/brain/78c214fa-151a-47ac-9041-386849e6f701/.user_uploaded/media_1798533189409_f07a4401.xlsx"),
]
FC60_CSV_SOURCES = [
    ROOT / "data/raw/new_press_batch1_20261230/CUA06_FC60_20261025-20261115.csv",
    ROOT / "data/raw/new_press_batch1_20261230/Mainhall_FC60_20261225-20261230.csv",
    ROOT / "data/raw/fast_probe_20261230/CUK19/CUK19_FC60_20261222-20261224.csv",
]
SMALL_HOLE_XLSX = ROOT / "data/raw/labels_20261225/Y2026 Small Hole Data.xlsx"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_xlsx_rows(path: Path, sheet_idx: int = 0) -> list[list[str]]:
    with zipfile.ZipFile(path) as z:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheets = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        root = ET.fromstring(z.read(sheets[sheet_idx]))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows: list[list[str]] = []
        for row in root.findall(".//s:sheetData/s:row", ns):
            vals: dict[int, str] = {}
            for c in row.findall("s:c", ns):
                ref = c.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                ci = 0
                for ch in col:
                    ci = ci * 26 + (ord(ch) - ord("A") + 1)
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                isel = c.find("s:is", ns)
                val = ""
                if t == "s" and v is not None:
                    val = ss[int(v.text)]
                elif t == "inlineStr" and isel is not None:
                    val = "".join(x.text or "" for x in isel.findall(".//s:t", ns))
                elif v is not None:
                    val = v.text or ""
                vals[ci - 1] = val
            if vals:
                mx = max(vals) + 1
                rows.append([vals.get(i, "") for i in range(mx)])
        return rows


def load_all_fc60() -> pd.DataFrame:
    recs: list[dict[str, str]] = []
    tset = set(TARGET_MACHINES)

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
        i_bc = hdr.index("BC")
        i_cav = hdr.index("Cav.")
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
            an = str(r.get("Anom.c.", "60")).strip()
            if an and an not in ("60", "60.0"):
                continue
            bc = str(r.get("BC", "")).strip().strip("'").split(".")[0]
            if not bc.isdigit():
                continue
            recs.append({
                "machine": cav,
                "barcode": bc,
                "cls": str(r.get("Cls.", "")).strip(),
                "curing_time": str(r.get("Curing Time", "")).strip(),
                "source": p.name,
            })

    if not recs:
        return pd.DataFrame(columns=["machine", "barcode", "cls", "curing_time", "source"])
    df_all = pd.DataFrame(recs)
    # Prioritize X/ over O/ if same barcode appears with different annotations, keep earliest curing_time
    df_all["cls_prio"] = df_all["cls"].map({"X/": 0, "O/": 1, "R/": 2}).fillna(3)
    df_all = df_all.sort_values(["machine", "barcode", "cls_prio"]).drop_duplicates(["machine", "barcode"]).drop(columns=["cls_prio"])
    return df_all.reset_index(drop=True)


def load_small_hole_notes() -> pd.DataFrame:
    if not SMALL_HOLE_XLSX.exists():
        return pd.DataFrame()
    rows = _read_xlsx_rows(SMALL_HOLE_XLSX)
    hdr = [x.strip() for x in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) < 10:
            continue
        m = r[hdr.index("机台")].strip() if "机台" in hdr else ""
        if m in TARGET_MACHINES:
            d_raw = r[hdr.index("Date")].strip() if "Date" in hdr else ""
            d_str = ""
            if d_raw.replace(".", "", 1).isdigit():
                dt = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(d_raw), unit="D")
                d_str = dt.strftime("%Y-%m-%d")
            else:
                d_str = d_raw
            note = r[hdr.index("原因及措施")].strip() if "原因及措施" in hdr else ""
            out.append({"machine": m, "date": d_str, "note": note})
    return pd.DataFrame(out)


def group_events(cycle_indices: list[int], starts_s: list[float], max_gap_cycles: int = 12, max_gap_s: float = 10800.0) -> list[list[int]]:
    if not cycle_indices:
        return []
    pairs = sorted(zip(cycle_indices, starts_s))
    groups = [[pairs[0][0]]]
    last_c, last_s = pairs[0]
    for c, s in pairs[1:]:
        if (c - last_c) <= max_gap_cycles or (s - last_s) <= max_gap_s:
            groups[-1].append(c)
        else:
            groups.append([c])
        last_c, last_s = c, s
    return groups


def main() -> int:
    # 1. Verify SHA-256 lock hashes strictly before reading labels
    lock = json.loads((RUN_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    if lock.get("labels_read_before_lock") != 0:
        raise ValueError("Lock violation: labels_read_before_lock != 0")
    for fname, exp in lock["files_sha256"].items():
        act = _sha256_file(RUN_DIR / fname)
        if act != exp:
            raise ValueError(f"SHA-256 mismatch on {fname}: {act} != {exp}")
    LOG.info("Verified %d/5 SHA-256 blind lock hashes cleanly!", len(lock["files_sha256"]))

    summary = json.loads((DATA_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
    fc60 = load_all_fc60()
    sh = load_small_hole_notes()
    LOG.info("Loaded %d unique FC60 records across Batch-1 presses; SmallHole hits=%d", len(fc60), len(sh))
    if len(sh):
        print("\n=== SMALL HOLE SHEET NOTES FOR BATCH-1 ===")
        print(sh.to_string(index=False))

    machine_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for m in TARGET_MACHINES:
        df = pd.read_csv(RUN_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        info = summary[m]
        epoch = pd.Timestamp(info["epoch_local"])

        m_fc = fc60[fc60["machine"] == m].copy()
        bc_to_cls = dict(zip(m_fc["barcode"], m_fc["cls"]))
        bc_to_ct = dict(zip(m_fc["barcode"], m_fc["curing_time"]))

        # Check all barcodes in full window & in eval window
        df["fc60_cls"] = df["barcode"].map(bc_to_cls).fillna("")
        df["is_fc60_any"] = df["fc60_cls"] != ""
        df["is_fc60_x"] = df["fc60_cls"] == "X/"
        df["curing_dt"] = (epoch + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d %H:%M")

        matched_bcs = set(df.loc[df["is_fc60_any"], "barcode"])
        unmatched = m_fc[~m_fc["barcode"].isin(matched_bcs)]
        # Filter unmatched that actually fall inside [epoch_local, end_local)
        unm_in_win = []
        t_start = pd.Timestamp(info["epoch_local"])
        t_end = pd.Timestamp(info["end_local"])
        for _, ur in unmatched.iterrows():
            ct = pd.to_datetime(ur["curing_time"], errors="coerce")
            if pd.notna(ct) and t_start <= ct < t_end:
                unm_in_win.append((ur["barcode"], ur["cls"], ur["curing_time"]))

        ev = df[df["role"] == "eval"].copy()
        # Any FC60 in fit/cal?
        fc_in_warmup = df[(df["role"] != "eval") & df["is_fc60_any"]]
        if len(fc_in_warmup):
            LOG.warning("%s has %d FC60 records in fit/cal warmup!", m, len(fc_in_warmup))

        # Group ALL FC60 (X/ + O/) into events, AND also X/-only events
        ev_fc = ev[ev["is_fc60_any"]].sort_values("cycle_idx")
        groups = group_events(ev_fc["cycle_idx"].tolist(), ev_fc["start_s"].tolist())

        # Determine arms available for this machine
        regime = info["auto_regime"]
        arms = ["FAW", "M0_5pm", "R02_E1v2_Only4pm", "R02_Online_Main", "R02_NP10_Split64"] if regime == "external_60c" else [
            "FAW", "Int200_Charge4pm", "Int200_Exh4pm", "R02_Online_Main"
        ]

        # Build event-level table & buffer mask (+-3 cycles around any FC60 for clean out-of-group FA, plus raw OOG)
        fc_cids = set(ev_fc["cycle_idx"].tolist())
        buf_cids = set()
        for c in fc_cids:
            for d in range(-3, 4):
                buf_cids.add(c + d)

        for gi, g in enumerate(groups, 1):
            sub = ev[ev["cycle_idx"].isin(g)].sort_values("cycle_idx")
            t1 = sub.iloc[0]
            cls_summary = ",".join(f"{k}:{v}" for k, v in sub["fc60_cls"].value_counts().items())
            er: dict[str, Any] = {
                "machine": m,
                "regime": regime,
                "event_id": f"{m}-E{gi:02d}",
                "date_t1": t1["curing_dt"],
                "n_tires": len(sub),
                "cls": cls_summary,
                "t1_cycle": int(t1["cycle_idx"]),
                "t1_barcode": t1["barcode"],
                "t1_recipe": int(t1["recipe"]) if pd.notna(t1["recipe"]) else -1,
            }
            for a in arms:
                if a == "FAW":
                    al = sub["faw_alarm"].astype(bool).to_numpy()
                    t_al = sub["faw_time"].to_numpy(dtype=float)
                    br = np.where(al, "faw", "")
                else:
                    al = sub[f"{a}_alarm"].astype(bool).to_numpy()
                    t_al = sub[f"{a}_time"].to_numpy(dtype=float)
                    br = sub[f"{a}_branch"].fillna("").astype(str).to_numpy()
                er[f"{a}_t1"] = bool(al[0])
                er[f"{a}_ev"] = bool(al.any())
                er[f"{a}_tires"] = f"{int(al.sum())}/{len(sub)}"
                if a in ("FAW", "R02_Online_Main"):
                    lat = float(t_al[0] - float(t1["start_s"])) if al[0] and np.isfinite(t_al[0]) else np.nan
                    er[f"{a}_t1_lat_s"] = round(lat, 0) if np.isfinite(lat) else np.nan
                    if a == "R02_Online_Main":
                        er["R02_t1_branch"] = br[0]
            event_rows.append(er)

        # Per-machine summary per arm
        for a in arms:
            if a == "FAW":
                sc = np.ones(len(ev), dtype=bool)
                al = ev["faw_alarm"].astype(bool).to_numpy()
            else:
                sc = ev[f"{a}_scorable"].astype(bool).to_numpy()
                al = ev[f"{a}_alarm"].astype(bool).to_numpy()
            is_fc = ev["is_fc60_any"].to_numpy()
            is_buf = ev["cycle_idx"].isin(buf_cids).to_numpy()
            # Out-of-group (strictly excluding FC60 cycles, matching CUG07/CUF02/CUC02 exact definition!)
            oog_fa = int((al & ~is_fc).sum())
            oog_sc = int((sc & ~is_fc).sum())
            # Also clean non-buffer OOG
            clean_fa = int((al & ~is_buf).sum())
            clean_sc = int((sc & ~is_buf).sum())

            t1_hits = sum(1 for g in groups if bool(al[ev["cycle_idx"].to_numpy() == g[0]].any()))
            ev_hits = sum(1 for g in groups if bool(al[ev["cycle_idx"].isin(g).to_numpy()].any()))
            tire_hits = int((al & is_fc).sum())
            machine_rows.append({
                "machine": m,
                "regime": regime,
                "temp_tag": info["temp_tag"].split("_")[-2],
                "cadence_s": info["temp_cadence"]["median_gap_s"],
                "arm": a,
                "eval_cycles": len(ev),
                "n_events": len(groups),
                "first_hits": t1_hits,
                "event_hits": ev_hits,
                "tire_hits": tire_hits,
                "leak_tires": int(is_fc.sum()),
                "oog_fa": oog_fa,
                "oog_scorable": oog_sc,
                "oog_fa_pm": round(1000.0 * oog_fa / max(1, oog_sc), 2),
                "clean_fa_pm": round(1000.0 * clean_fa / max(1, clean_sc), 2),
                "warmup_fc60": len(fc_in_warmup),
                "unmatched_in_win": len(unm_in_win),
            })

    mdf = pd.DataFrame(machine_rows)
    edf = pd.DataFrame(event_rows)
    mdf.to_csv(RUN_DIR / "batch1_machine_summary.csv", index=False, encoding="utf-8-sig")
    edf.to_csv(RUN_DIR / "batch1_event_audit.csv", index=False, encoding="utf-8-sig")

    print("\n=== BATCH-1 PER-MACHINE SUMMARY (FAW vs M0_5pm vs R02_Online_Main) ===")
    show = mdf[mdf["arm"].isin(["FAW", "M0_5pm", "R02_Online_Main", "Int200_Charge4pm", "Int200_Exh4pm"])]
    print(show[["machine", "regime", "temp_tag", "cadence_s", "arm", "n_events", "first_hits", "event_hits", "tire_hits", "leak_tires", "oog_fa", "oog_scorable", "oog_fa_pm", "warmup_fc60", "unmatched_in_win"]].to_string(index=False))

    print("\n=== BATCH-1 EVENT-BY-EVENT AUDIT ===")
    cols = [c for c in ["machine", "event_id", "date_t1", "n_tires", "cls", "t1_barcode", "FAW_t1", "FAW_tires", "FAW_t1_lat_s", "M0_5pm_t1", "R02_Online_Main_t1", "R02_Online_Main_ev", "R02_Online_Main_tires", "R02_Online_Main_t1_lat_s", "R02_t1_branch"] if c in edf.columns]
    print(edf[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
