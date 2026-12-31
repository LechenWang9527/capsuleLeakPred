"""T02-B06-R03 One-Shot Zero-Tuning Blind Validation on Batch-2 8 B-H Presses.

Strict protocol:
  1. Blind ingestion from data/raw/new_press_batch2_bh_20261231/ (zero label reads):
     - Verifies 0 missing/duplicate seconds across all 5 tags per press.
     - Masks hardware sentinels (<= 0C or >= 300C -> NaN).
     - Measures true refresh cadence (median gap + 10s-multiple share) per press.
     - Applies blind hardware/warmup admission gate (valid temp in fit 5d & cal 3d).
  2. Blind lock phase (labels_read_before_lock = 0):
     - Verifies frozen 12-machine C1 booster SHA-256.
     - Runs frozen universal champion R02_Online_U2c (mode='U2c', alpha_c1=0.005,
       alpha_e1=0.004) + locked B0_StaticRef + aligned Factory FAW on every admitted press.
     - Persists per-machine decisions CSVs and prediction_hashes.json (SHA-256 lock).
  3. Post-lock independent evaluation:
     - Re-verifies 100% of SHA-256 lock hashes BEFORE loading any FC60 / SmallHole file.
     - Parses both string and Excel-serial Curing Time values cleanly.
     - Audits matched/unmatched/warmup FC60 records, pinhole vs non-pinhole events,
       and apples-to-apples Factory FAW vs B0_StaticRef vs Winner_U2c performance.
"""
from __future__ import annotations

import argparse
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
from evaluate_batch1 import (
    FC60_CSV_SOURCES,
    FC60_XLSX_SOURCES,
    SMALL_HOLE_XLSX,
    _read_xlsx_rows,
    group_events,
)
from read_case_curves import MODEL, RUN
from run_b06_r01_ablation import CFG_R02, _sha256_file, extract_c1_checkpoints_blind
from run_batch1_blind import _cycle_faw_stats
from universal_calibrator import merge_c1_and_e1, run_unified_r02_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b06_r03")

RAW_DIR = ROOT / "data/raw/new_press_batch2_bh_20261231"
INTERIM_DIR = ROOT / "data/interim/t02_dataset/new_press_batch2_bh_20261231"
OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r03_batch2_blind"

FIT_END_DAY = 5
CAL_END_DAY = 8

MACHINES: dict[str, tuple[str, str]] = {
    "CUF06": ("2026-08-09T00:00:00", "2026-08-30T00:00:00"),
    "CUG04": ("2026-06-14T00:00:00", "2026-07-30T00:00:00"),
    "CUD20": ("2026-09-08T00:00:00", "2026-09-24T00:00:00"),
    "CUG15": ("2026-07-25T00:00:00", "2026-08-10T00:00:00"),
    "CUB06": ("2026-11-10T00:00:00", "2026-11-26T00:00:00"),
    "CUH12": ("2026-07-24T00:00:00", "2026-08-09T00:00:00"),
    "CUE24": ("2026-12-10T00:00:00", "2026-12-30T00:00:00"),
    "CUE26": ("2026-06-25T00:00:00", "2026-07-24T00:00:00"),
}

TAG_MAP = {
    "CU_INF_Barcode_Actual": "barcode",
    "CU_INF_IDRecipe_Actual": "recipe",
    "CU_CU_TemperaturePT100InBladder_Actual": "temp",
    "CU_INF_TemperatureLeakyBladder_Actual": "temp",
    "CU_CU_PressureInBladder_Actual": "pressure",
    "CU_FAW_FaultBladderLeakage_Actual": "faw",
}


def estimate_cadence_detailed(arr: np.ndarray, prod_mask: np.ndarray) -> dict[str, float]:
    """Measure true per-channel refresh interval & 10s-multiple share during production."""
    idx = np.flatnonzero(prod_mask & np.isfinite(arr))
    if len(idx) < 1000:
        return {
            "median_gap_s": float("nan"),
            "p10_gap_s": float("nan"),
            "p90_gap_s": float("nan"),
            "pct_1s": float("nan"),
            "pct_10s_mult": float("nan"),
            "n_changes": 0,
        }
    vals = arr[idx]
    is_contig = np.diff(idx) == 1
    changed = is_contig & (np.abs(np.diff(vals)) > 1e-6)
    ch_pos = idx[1:][changed]
    gaps = np.diff(ch_pos)
    gaps = gaps[(gaps >= 1) & (gaps <= 120)]
    if len(gaps) < 50:
        return {
            "median_gap_s": float("nan"),
            "p10_gap_s": float("nan"),
            "p90_gap_s": float("nan"),
            "pct_1s": float("nan"),
            "pct_10s_mult": float("nan"),
            "n_changes": int(len(gaps)),
        }
    return {
        "median_gap_s": round(float(np.median(gaps)), 2),
        "p10_gap_s": round(float(np.percentile(gaps, 10)), 2),
        "p90_gap_s": round(float(np.percentile(gaps, 90)), 2),
        "pct_1s": round(100.0 * float(np.mean(gaps <= 2)), 2),
        "pct_10s_mult": round(100.0 * float(np.mean((gaps >= 9) & ((gaps % 10 == 0) | (gaps % 10 == 9) | (gaps % 10 == 1)))), 2),
        "n_changes": int(len(gaps)),
    }


def ingest_batch2() -> dict[str, dict[str, Any]]:
    """Strictly blind ingestion of all 8 Batch-2 presses."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = INTERIM_DIR / "ingest_summary.json"
    if sum_path.exists() and all((INTERIM_DIR / f"{m}.npz").exists() for m in MACHINES):
        LOG.info("Reusing cached blind Batch-2 npz arrays in %s", INTERIM_DIR)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    summary: dict[str, dict[str, Any]] = {}
    fields = ["Workcenter", "Tag", "TimeStamp", "QualityState", "Value", "Aggregate"]

    for machine, (start_iso, end_iso) in MACHINES.items():
        t0 = time.perf_counter()
        epoch_s = int(np.datetime64(start_iso, "s").astype(np.int64))
        end_s = int(np.datetime64(end_iso, "s").astype(np.int64))
        n_sec = end_s - epoch_s

        parts = sorted((RAW_DIR / machine).glob("*.csv"))
        if not parts:
            raise FileNotFoundError(f"No CSVs for {machine} under {RAW_DIR}")

        arrays = {
            "barcode": np.full(n_sec, np.nan, dtype=np.float64),
            "recipe": np.full(n_sec, np.nan, dtype=np.float32),
            "temp": np.full(n_sec, np.nan, dtype=np.float32),
            "pressure": np.full(n_sec, np.nan, dtype=np.float32),
            "faw": np.full(n_sec, np.nan, dtype=np.float32),
        }
        filled = {k: np.zeros(n_sec, dtype=bool) for k in arrays}
        temp_tag_name = ""

        for part in parts:
            reader = pacsv.open_csv(
                part,
                read_options=pacsv.ReadOptions(skip_rows=1, block_size=16 << 20),
                convert_options=pacsv.ConvertOptions(
                    include_columns=fields,
                    column_types={f: pa.string() for f in fields},
                ),
            )
            for block in reader:
                wc, col, ts, quality, val, _ = block.columns
                if wc.unique().to_pylist() != [machine]:
                    raise ValueError(f"{part.name}: unexpected Workcenter {wc.unique().to_pylist()}")
                for tag in col.unique().to_pylist():
                    suf = tag[len(machine) + 1 :] if tag.startswith(machine + "_") else tag
                    if suf not in TAG_MAP:
                        raise ValueError(f"{part.name}: unexpected tag {tag}")
                    key = TAG_MAP[suf]
                    if key == "temp":
                        temp_tag_name = tag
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
                    rel = t_sec - epoch_s
                    if rel.min() < 0 or rel.max() >= n_sec:
                        raise ValueError(f"{part.name} {key}: timestamp out of [{start_iso}, {end_iso})")
                    if np.any(filled[key][rel]):
                        raise ValueError(f"{part.name} {key}: duplicate timestamps detected")
                    filled[key][rel] = True

                    good = pc.equal(pc.filter(quality, mask), "Good")
                    v = pc.utf8_trim_whitespace(pc.filter(val, mask))
                    if key == "barcode":
                        v = pc.utf8_trim(v, "'")
                    elif key == "faw":
                        vl = pc.utf8_lower(v)
                        v = pc.if_else(
                            pc.equal(vl, "true"),
                            "1",
                            pc.if_else(pc.equal(vl, "false"), "0", v),
                        )
                    valid = pc.and_(good, pc.not_equal(v, ""))
                    dtype = pa.float64() if key == "barcode" else pa.float32()
                    x = pc.cast(pc.if_else(valid, v, None), dtype).to_numpy(zero_copy_only=False)
                    arrays[key][rel] = x

        for key, fmask in filled.items():
            missing = int((~fmask).sum())
            if missing != 0:
                raise ValueError(f"{machine} {key}: {missing} missing seconds")

        # Mask hardware PT100 fault sentinels (<= 0 or >= 300 C)
        t_arr = arrays["temp"]
        sentinel_mask = np.isfinite(t_arr) & ((t_arr <= 0.0) | (t_arr >= 300.0))
        n_sentinel = int(sentinel_mask.sum())
        if n_sentinel > 0:
            t_arr = t_arr.copy()
            t_arr[sentinel_mask] = np.nan
            arrays["temp"] = t_arr

        prod = np.isfinite(arrays["barcode"]) & np.isfinite(arrays["pressure"]) & (arrays["pressure"] > 10.0)
        valid_t = np.isfinite(arrays["temp"])
        prod_valid_t = prod & valid_t
        n_prod_sec = int(prod.sum())
        n_prod_valid_t = int(prod_valid_t.sum())

        fit_end_s = min(n_sec, FIT_END_DAY * 86400)
        cal_end_s = min(n_sec, CAL_END_DAY * 86400)
        fit_valid_t = int(prod_valid_t[:fit_end_s].sum())
        cal_valid_t = int(prod_valid_t[fit_end_s:cal_end_s].sum())

        first_valid_idx = int(np.flatnonzero(valid_t)[0]) if np.any(valid_t) else -1
        first_valid_iso = str(np.datetime64(epoch_s + first_valid_idx, "s")) if first_valid_idx >= 0 else ""

        if n_prod_valid_t > 0:
            pt = arrays["temp"][prod_valid_t]
            t_p05 = round(float(np.percentile(pt, 5)), 2)
            t_med = round(float(np.median(pt)), 2)
            t_p95 = round(float(np.percentile(pt, 95)), 2)
        else:
            t_p05 = t_med = t_p95 = float("nan")

        if fit_valid_t > 0:
            fit_t_med = round(float(np.median(arrays["temp"][:fit_end_s][prod_valid_t[:fit_end_s]])), 2)
        else:
            fit_t_med = float("nan")

        # Blind hardware & warmup admission gate (zero label knowledge)
        if n_prod_valid_t == 0:
            gate_status = "EXCLUDED_NO_TEMP_SENSOR"
        elif fit_valid_t < 3600 or cal_valid_t < 3600:
            gate_status = "EXCLUDED_INCOMPLETE_WARMUP"
        elif fit_t_med >= 150.0:
            gate_status = "EXCLUDED_INTERNAL_200C"
        else:
            gate_status = "ADMITTED_PHASE1_60C"

        cad_t = estimate_cadence_detailed(arrays["temp"], prod)
        cad_p = estimate_cadence_detailed(arrays["pressure"], prod)
        rec_present = bool(np.any(np.isfinite(arrays["recipe"]) & (arrays["recipe"] > 0)))

        np.savez(
            INTERIM_DIR / f"{machine}.npz",
            barcode=arrays["barcode"],
            recipe=arrays["recipe"],
            temp=arrays["temp"],
            pressure=arrays["pressure"],
            faw=arrays["faw"],
            setpoint=np.full(n_sec, np.nan, dtype=np.float32),
        )

        info = {
            "machine": machine,
            "epoch_local": start_iso,
            "end_local": end_iso,
            "days": round(n_sec / 86400.0, 2),
            "n_sec": n_sec,
            "n_parts": len(parts),
            "temp_tag": temp_tag_name,
            "recipe_present": rec_present,
            "n_temp_sentinel_masked": n_sentinel,
            "prod_sec": n_prod_sec,
            "prod_valid_temp_sec": n_prod_valid_t,
            "prod_valid_temp_pct": round(100.0 * n_prod_valid_t / max(1, n_prod_sec), 2),
            "fit5d_valid_temp_sec": fit_valid_t,
            "cal3d_valid_temp_sec": cal_valid_t,
            "first_valid_temp_local": first_valid_iso,
            "prod_temp_p05": t_p05,
            "prod_temp_med": t_med,
            "prod_temp_p95": t_p95,
            "fit5d_temp_med": fit_t_med,
            "gate_status": gate_status,
            "temp_cadence": cad_t,
            "pressure_cadence": cad_p,
            "faw_true_sec": int(np.nansum(arrays["faw"] > 0.5)),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        summary[machine] = info
        LOG.info(
            "Ingest %s [%.1fs] | gate=%s | tag=%s | valid_t=%.1f%% | med=%sC | t_cad=%ss (1s=%.1f%%, 10s=%.1f%%) | sent=%d | faw_s=%d",
            machine, info["elapsed_s"], gate_status, temp_tag_name.split("_")[-2],
            info["prod_valid_temp_pct"], t_med, cad_t["median_gap_s"],
            cad_t["pct_1s"], cad_t["pct_10s_mult"], n_sentinel, info["faw_true_sec"],
        )

    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _parse_curing_time(raw: str) -> pd.Timestamp:
    s = str(raw).strip()
    if not s:
        return pd.NaT
    try:
        v = float(s)
        if 40000.0 < v < 55000.0:
            return pd.Timestamp("1899-12-30") + pd.to_timedelta(v, unit="D")
    except ValueError:
        pass
    return pd.to_datetime(s, errors="coerce")


def load_fc60_for_batch2(machines: tuple[str, ...]) -> pd.DataFrame:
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
            ct_raw = r[i_ct].strip() if (i_ct >= 0 and i_ct < len(r)) else ""
            ct_ts = _parse_curing_time(ct_raw)
            ct_iso = ct_ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(ct_ts) else ct_raw
            recs.append({"machine": cav, "barcode": bc, "cls": cls, "curing_time": ct_iso, "source": p.name})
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
            ct_ts = _parse_curing_time(str(r.get("Curing Time", "")))
            ct_iso = ct_ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(ct_ts) else ""
            recs.append({
                "machine": cav,
                "barcode": bc,
                "cls": str(r.get("Cls.", "")).strip(),
                "curing_time": ct_iso,
                "source": p.name,
            })
    if not recs:
        return pd.DataFrame(columns=["machine", "barcode", "cls", "curing_time", "source"])
    df_all = pd.DataFrame(recs)
    df_all["cls_prio"] = df_all["cls"].map({"X/": 0, "O/": 1, "R/": 2}).fillna(3)
    return (
        df_all.sort_values(["machine", "barcode", "cls_prio"])
        .drop_duplicates(["machine", "barcode"])
        .drop(columns=["cls_prio"])
        .reset_index(drop=True)
    )


def load_small_hole_table(machines: tuple[str, ...]) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {m: [] for m in machines}
    if not SMALL_HOLE_XLSX.exists():
        return out
    rows = _read_xlsx_rows(SMALL_HOLE_XLSX)
    hdr = [x.strip() for x in rows[0]]
    i_m = hdr.index("机台") if "机台" in hdr else -1
    i_d = hdr.index("Date") if "Date" in hdr else -1
    i_n = hdr.index("原因及措施") if "原因及措施" in hdr else -1
    if i_m < 0 or i_d < 0:
        return out
    for r in rows[1:]:
        if len(r) <= max(i_m, i_d):
            continue
        m = r[i_m].strip()
        if m not in out:
            continue
        ts = _parse_curing_time(r[i_d])
        d_str = ts.strftime("%Y-%m-%d") if pd.notna(ts) else r[i_d].strip()
        note = r[i_n].strip() if (i_n >= 0 and i_n < len(r)) else ""
        out[m].append({"date": d_str, "note": note})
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


def blind_lock_phase(summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run frozen U2c + B0_StaticRef strictly blind on all admitted presses and SHA-256 lock."""
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite one-shot blind dir: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    weights = (MODEL / "c1.model").read_bytes()
    actual_sha = hashlib.sha256(weights).hexdigest()
    if actual_sha != RUN["model_sha256"]:
        raise ValueError(f"Frozen C1 model SHA mismatch: {actual_sha}")
    model = lgb.Booster(model_str=weights.decode("utf-8"))
    LOG.info("Verified frozen 12-machine C1 model SHA-256: %s", actual_sha[:16])

    admitted = [m for m, info in summary.items() if info["gate_status"] == "ADMITTED_PHASE1_60C"]
    excluded = {m: info["gate_status"] for m, info in summary.items() if info["gate_status"] != "ADMITTED_PHASE1_60C"}
    LOG.info("Blind hardware/warmup gate: admitted=%s | excluded=%s", admitted, excluded)

    hashes: dict[str, str] = {}
    run_meta: dict[str, Any] = {}

    for m in admitted:
        t0 = time.perf_counter()
        info = summary[m]
        npz_path = INTERIM_DIR / f"{m}.npz"
        split_df, cp, recipes, clean = extract_c1_checkpoints_blind(
            m, npz_path, "temp", info["epoch_local"], model, fit_end_day=FIT_END_DAY, cal_end_day=CAL_END_DAY
        )
        with np.load(npz_path, allow_pickle=False) as z:
            faw_arr = z["faw"].astype(np.float64)
            n_sec = len(faw_arr)

        # Frozen universal champion R02_Online_U2c (single unified entry point)
        u2c_res = run_unified_r02_pipeline(
            split_df, cp, clean, recipes, CFG_R02, c1_mode="U2c", alpha_c1=0.005, alpha_e1=0.004
        )
        # Locked static-C1 reference B0_StaticRef + identical E1v2
        b0_c1 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.005, relax_gate=False)
        b0_sc, b0_al, b0_tm, b0_br = merge_c1_and_e1(b0_c1, u2c_res["e1_dec"])

        starts = split_df["start_s"].to_numpy(dtype=np.int64)
        faw_al, faw_t = _cycle_faw_stats(faw_arr, starts, n_sec)

        out = split_df.copy()
        out.insert(0, "machine", m)
        out["faw_alarm"] = faw_al
        out["faw_time"] = faw_t
        out["e1_score"] = u2c_res["e1_df"]["e1_score"].to_numpy()
        out["e1_drop_c"] = u2c_res["e1_df"]["e1_drop_c"].to_numpy()
        out["e1_gate_pass"] = u2c_res["e1_df"]["e1_gate_pass"].to_numpy()
        out["U2c_c1_thr"] = u2c_res["c1"]["threshold"]
        out["U2c_c1_alarm"] = u2c_res["c1"]["alarm"]
        out["U2c_e1_alarm"] = u2c_res["e1_dec"]["alarm"]

        out["B0_StaticRef_scorable"] = b0_sc
        out["B0_StaticRef_alarm"] = b0_al
        out["B0_StaticRef_time"] = b0_tm
        out["B0_StaticRef_branch"] = b0_br

        out["Winner_U2c_scorable"] = u2c_res["scorable"]
        out["Winner_U2c_alarm"] = u2c_res["alarm"]
        out["Winner_U2c_time"] = u2c_res["alarm_s"]
        out["Winner_U2c_branch"] = u2c_res["branch"]

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)

        ev = split_df["role"].eq("eval").to_numpy()
        run_meta[m] = {
            "machine": m,
            "temp_tag": info["temp_tag"],
            "temp_cadence_s": info["temp_cadence"]["median_gap_s"],
            "pct_1s": info["temp_cadence"]["pct_1s"],
            "pct_10s_mult": info["temp_cadence"]["pct_10s_mult"],
            "cycles_total": len(split_df),
            "fit": int((split_df["role"] == "fit").sum()),
            "cal": int((split_df["role"] == "cal").sum()),
            "eval": int(ev.sum()),
            "c1_cal_n": int(u2c_res["c1"]["cal_n"]),
            "c1_cal_iqr": round(float(u2c_res["c1"]["cal_iqr"]), 4),
            "c1_floor_h0": round(float(u2c_res["c1"]["machine_floor_h0"]), 4),
            "c1_mild_admitted": int(u2c_res["c1"]["mild_admitted_count"]),
            "c1_quarantined": int(u2c_res["c1"]["quarantined_true_count"]),
            "e1_active": bool(u2c_res["e1_dec"]["active"]),
            "e1_cal_n": int(u2c_res["e1_dec"]["n_cal"]),
            "eval_faw_alarms": int(faw_al[ev].sum()),
            "eval_b0_alarms": int(b0_al[ev].sum()),
            "eval_u2c_alarms": int(u2c_res["alarm"][ev].sum()),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        LOG.info(
            "LOCKED %s [%.1fs] | fit=%d cal=%d eval=%d | FAW=%d | B0=%d | U2c=%d (mild_adm=%d, quar=%d)",
            m, run_meta[m]["elapsed_s"], run_meta[m]["fit"], run_meta[m]["cal"], run_meta[m]["eval"],
            run_meta[m]["eval_faw_alarms"], run_meta[m]["eval_b0_alarms"], run_meta[m]["eval_u2c_alarms"],
            run_meta[m]["c1_mild_admitted"], run_meta[m]["c1_quarantined"],
        )

    lock = {
        "stage": "T02-B06-R03",
        "winner_mode": "U2c",
        "alpha_c1": 0.005,
        "alpha_e1": 0.004,
        "fit_end_day": FIT_END_DAY,
        "cal_end_day": CAL_END_DAY,
        "labels_read_before_lock": 0,
        "frozen_c1_sha256": actual_sha,
        "admitted_machines": admitted,
        "excluded_by_gate": excluded,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "run_meta.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Locked %d/%d admitted Batch-2 predictions cleanly (labels_read_before_lock=0)", len(hashes), len(admitted))
    return lock


def evaluate_post_lock(summary: dict[str, dict[str, Any]]) -> None:
    """Strictly verify SHA-256 locks first, then evaluate against FC60 + Small Hole Data."""
    lock = json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    if lock.get("labels_read_before_lock") != 0:
        raise ValueError("Lock violation: labels_read_before_lock != 0")
    for fn, exp in lock["files_sha256"].items():
        act = _sha256_file(OUT_DIR / fn)
        if act != exp:
            raise ValueError(f"SHA-256 mismatch on {fn}: {act} != {exp}")
    LOG.info("Post-lock verified %d/%d SHA-256 hashes cleanly!", len(lock["files_sha256"]), len(lock["files_sha256"]))

    admitted = tuple(lock["admitted_machines"])
    fc60 = load_fc60_for_batch2(tuple(MACHINES.keys()))
    sh_map = load_small_hole_table(tuple(MACHINES.keys()))
    LOG.info("Loaded %d unique FC60 records across Batch-2 presses", len(fc60))

    sum_rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []

    for m in admitted:
        info = summary[m]
        ep = pd.Timestamp(info["epoch_local"])
        t_start = pd.Timestamp(info["epoch_local"])
        t_end = pd.Timestamp(info["end_local"])

        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        df["curing_dt"] = (ep + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d %H:%M")
        df["date"] = (ep + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d")

        m_fc = fc60[fc60["machine"] == m].copy()
        bc_to_cls = dict(zip(m_fc["barcode"], m_fc["cls"]))
        df["fc60_cls"] = df["barcode"].map(bc_to_cls).fillna("")
        df["is_fc60_any"] = df["fc60_cls"] != ""
        df["is_fc60_x"] = df["fc60_cls"] == "X/"

        # Check unmatched & warmup FC60 inside [t_start, t_end)
        matched_bcs = set(df.loc[df["is_fc60_any"], "barcode"])
        unm_in_win = []
        for _, ur in m_fc[~m_fc["barcode"].isin(matched_bcs)].iterrows():
            ct = _parse_curing_time(ur["curing_time"])
            if pd.notna(ct) and t_start <= ct < t_end:
                unm_in_win.append((ur["barcode"], ur["cls"], ur["curing_time"]))

        warmup_fc = df[(df["role"] != "eval") & df["is_fc60_any"]]
        if len(warmup_fc):
            LOG.warning("%s has %d FC60 records in fit/cal warmup!", m, len(warmup_fc))

        ev = df[df["role"] == "eval"].copy().reset_index(drop=True)
        ev_x = ev[ev["is_fc60_x"]].sort_values("cycle_idx")
        groups = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())

        # Also check any O/R FC60 records in eval
        ev_other = ev[ev["is_fc60_any"] & ~ev["is_fc60_x"]]
        sh_notes = sh_map.get(m, [])

        nonpin_groups: list[list[int]] = []
        pin_groups: list[list[int]] = []

        for gi, g in enumerate(groups, 1):
            sub = ev[ev["cycle_idx"].isin(g)].sort_values("cycle_idx")
            t1 = sub.iloc[0]
            d0 = t1["date"]
            matched_sh = [
                x for x in sh_notes
                if x["date"] and abs((pd.Timestamp(d0) - pd.Timestamp(x["date"])).days) <= 1
            ]
            is_pin = len(matched_sh) > 0
            (pin_groups if is_pin else nonpin_groups).append(g)

            er: dict[str, Any] = {
                "machine": m,
                "temp_tag": info["temp_tag"].split("_")[-2],
                "cadence_s": info["temp_cadence"]["median_gap_s"],
                "event_id": f"{m}-E{gi:02d}",
                "date_t1": t1["curing_dt"],
                "is_pinhole": is_pin,
                "sh_note": "; ".join(x["note"] for x in matched_sh)[:60] if matched_sh else "",
                "n_tires": len(sub),
                "t1_cycle": int(t1["cycle_idx"]),
                "t1_barcode": t1["barcode"],
                "all_barcodes": ",".join(sub["barcode"].tolist()),
            }
            for tag, al_col, tm_col, br_col in [
                ("FAW", "faw_alarm", "faw_time", None),
                ("B0", "B0_StaticRef_alarm", "B0_StaticRef_time", "B0_StaticRef_branch"),
                ("U2c", "Winner_U2c_alarm", "Winner_U2c_time", "Winner_U2c_branch"),
            ]:
                al = sub[al_col].astype(bool).to_numpy()
                tm = sub[tm_col].to_numpy(dtype=float)
                er[f"{tag}_t1"] = bool(al[0])
                er[f"{tag}_ev"] = bool(al.any())
                er[f"{tag}_tires"] = f"{int(al.sum())}/{len(sub)}"
                lat = float(tm[0] - float(t1["start_s"])) if (al[0] and np.isfinite(tm[0])) else np.nan
                er[f"{tag}_t1_lat_s"] = round(lat, 0) if np.isfinite(lat) else np.nan
                if br_col:
                    er[f"{tag}_t1_branch"] = str(sub.iloc[0][br_col]) if pd.notna(sub.iloc[0][br_col]) else ""
            ev_rows.append(er)

        # Out-of-group FA buffer (+-3 cycles around any FC60)
        fc_cids = set(ev.loc[ev["is_fc60_any"], "cycle_idx"].tolist())
        buf_cids = {c + d for c in fc_cids for d in range(-3, 4)}
        is_any = ev["is_fc60_any"].to_numpy()
        is_buf = ev["cycle_idx"].isin(buf_cids).to_numpy()
        ev_cids = ev["cycle_idx"].to_numpy()

        nonpin_cids = {c for g in nonpin_groups for c in g}
        is_nonpin = ev["cycle_idx"].isin(nonpin_cids).to_numpy()

        for arm, sc_col, al_col in [
            ("FAW", None, "faw_alarm"),
            ("B0_StaticRef", "B0_StaticRef_scorable", "B0_StaticRef_alarm"),
            ("Winner_U2c", "Winner_U2c_scorable", "Winner_U2c_alarm"),
        ]:
            al = ev[al_col].astype(bool).to_numpy()
            sc = np.ones(len(ev), dtype=bool) if sc_col is None else ev[sc_col].astype(bool).to_numpy()
            oog_fa = int((al & ~is_any).sum())
            oog_sc = int((sc & ~is_any).sum())
            clean_fa = int((al & ~is_buf).sum())
            clean_sc = int((sc & ~is_buf).sum())
            np_t1 = sum(1 for g in nonpin_groups if bool(al[ev_cids == g[0]].any()))
            np_ev = sum(1 for g in nonpin_groups if bool(al[np.isin(ev_cids, g)].any()))
            np_tire = int((al & is_nonpin).sum())
            p_t1 = sum(1 for g in pin_groups if bool(al[ev_cids == g[0]].any()))
            sum_rows.append({
                "machine": m,
                "zone": m[2],
                "span": f"{info['epoch_local'][:10]}..{info['end_local'][:10]}",
                "temp_tag": info["temp_tag"].split("_")[-2],
                "cadence_s": info["temp_cadence"]["median_gap_s"],
                "pct_1s": info["temp_cadence"]["pct_1s"],
                "pct_10s_mult": info["temp_cadence"]["pct_10s_mult"],
                "arm": arm,
                "eval_cycles": len(ev),
                "cov_pct": round(100.0 * sc.mean(), 2),
                "nonpin_events": len(nonpin_groups),
                "nonpin_t1": np_t1,
                "nonpin_ev": np_ev,
                "nonpin_tires": int(is_nonpin.sum()),
                "nonpin_tire_hits": np_tire,
                "pin_events": len(pin_groups),
                "pin_t1": p_t1,
                "other_fc60_eval": len(ev_other),
                "warmup_fc60": len(warmup_fc),
                "unmatched_in_win": len(unm_in_win),
                "oog_fa": oog_fa,
                "oog_scorable": oog_sc,
                "oog_fa_pm": round(1000.0 * oog_fa / max(1, oog_sc), 2),
                "clean_fa_pm": round(1000.0 * clean_fa / max(1, clean_sc), 2),
                "max_consec_fa": compute_max_consec(sc & ~is_any, al),
            })

    sdf = pd.DataFrame(sum_rows)
    edf = pd.DataFrame(ev_rows)
    sdf.to_csv(OUT_DIR / "r03_batch2_summary.csv", index=False, encoding="utf-8-sig")
    edf.to_csv(OUT_DIR / "r03_batch2_events.csv", index=False, encoding="utf-8-sig")

    print("\n================ T02-B06-R03 BATCH-2 BLIND SUMMARY (6 ADMITTED PRESSES) ================")
    cols_s = [
        "machine", "temp_tag", "cadence_s", "arm", "eval_cycles", "cov_pct",
        "nonpin_t1", "nonpin_events", "nonpin_ev", "nonpin_tire_hits", "nonpin_tires",
        "oog_fa", "oog_scorable", "oog_fa_pm", "max_consec_fa", "warmup_fc60", "unmatched_in_win",
    ]
    print(sdf[cols_s].to_string(index=False))

    print("\n================ COHORT TOTALS (6 ADMITTED PRESSES) ================")
    for arm in ("FAW", "B0_StaticRef", "Winner_U2c"):
        sub = sdf[sdf["arm"] == arm]
        fa = int(sub["oog_fa"].sum())
        sc = int(sub["oog_scorable"].sum())
        print(
            f"{arm:14s} | T1={int(sub['nonpin_t1'].sum())}/{int(sub['nonpin_events'].sum())} "
            f"| EV={int(sub['nonpin_ev'].sum())}/{int(sub['nonpin_events'].sum())} "
            f"| Tire={int(sub['nonpin_tire_hits'].sum())}/{int(sub['nonpin_tires'].sum())} "
            f"| FA={fa}/{sc} ({1000.0*fa/max(1,sc):.2f}‰) | <5‰={int((sub['oog_fa_pm']<5.0).sum())}/{len(sub)} "
            f"| <10‰={int((sub['oog_fa_pm']<10.0).sum())}/{len(sub)}"
        )

    print("\n================ EVENT-BY-EVENT AUDIT (ALL MATCHED X/ EVENTS) ================")
    cols_e = [
        "machine", "temp_tag", "cadence_s", "event_id", "date_t1", "is_pinhole", "n_tires", "t1_barcode",
        "FAW_t1", "FAW_tires", "FAW_t1_lat_s", "B0_t1", "U2c_t1", "U2c_tires", "U2c_t1_lat_s", "U2c_t1_branch",
    ]
    print(edf[cols_e].to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    summary = ingest_batch2()
    if not args.eval_only:
        blind_lock_phase(summary)
    evaluate_post_lock(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
