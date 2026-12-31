"""Blind ingestion of Batch-1 5 lettered new presses (CUB22, CUA06, CUC11, CUA13, CUK19).

Strictly blind: reads zero FC60 or label files. Verifies 1s time continuity,
masks hardware PT100 fault sentinels (<=0C or >=300C), measures true per-channel
refresh cadence, and persists per-machine .npz arrays to data/interim/.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("ingest_batch1")

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/raw/new_press_batch1_20261230"
OUT_DIR = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"

MACHINES = {
    "CUB22": ("2026-12-01T00:00:00", "2026-12-26T00:00:00"),
    "CUA06": ("2026-10-25T00:00:00", "2026-11-20T00:00:00"),
    "CUC11": ("2026-11-10T00:00:00", "2026-12-15T00:00:00"),
    "CUA13": ("2026-12-01T00:00:00", "2026-12-26T00:00:00"),
    "CUK19": ("2026-11-20T00:00:00", "2026-12-26T00:00:00"),
}

TAG_MAP = {
    "CU_INF_Barcode_Actual": "barcode",
    "CU_INF_IDRecipe_Actual": "recipe",
    "CU_CU_TemperaturePT100InBladder_Actual": "temp",
    "CU_INF_TemperatureLeakyBladder_Actual": "temp",
    "CU_CU_PressureInBladder_Actual": "pressure",
    "CU_FAW_FaultBladderLeakage_Actual": "faw",
}


def estimate_cadence(arr: np.ndarray, prod_mask: np.ndarray) -> dict[str, float]:
    """Estimate true refresh interval (seconds between value changes) during production."""
    idx = np.flatnonzero(prod_mask & np.isfinite(arr))
    if len(idx) < 1000:
        return {"median_gap_s": float("nan"), "p10_gap_s": float("nan"), "p90_gap_s": float("nan"), "change_rate": 0.0}
    # Use contiguous production runs only
    vals = arr[idx]
    is_contig = np.diff(idx) == 1
    changed = is_contig & (np.abs(np.diff(vals)) > 1e-6)
    ch_pos = idx[1:][changed]
    gaps = np.diff(ch_pos)
    gaps = gaps[(gaps >= 1) & (gaps <= 60)]
    if len(gaps) < 50:
        return {"median_gap_s": float("nan"), "p10_gap_s": float("nan"), "p90_gap_s": float("nan"), "change_rate": 0.0}
    return {
        "median_gap_s": float(np.median(gaps)),
        "p10_gap_s": float(np.percentile(gaps, 10)),
        "p90_gap_s": float(np.percentile(gaps, 90)),
        "mean_gap_s": float(np.mean(gaps)),
        "change_rate": float(changed.mean()),
    }


def ingest_machine(machine: str, start_iso: str, end_iso: str) -> dict:
    t0 = time.perf_counter()
    epoch_s = int(np.datetime64(start_iso, "s").astype(np.int64))
    end_s = int(np.datetime64(end_iso, "s").astype(np.int64))
    n_sec = end_s - epoch_s

    parts = sorted((RAW_DIR / machine).glob("*.csv"))
    if not parts:
        raise FileNotFoundError(f"No CSVs for {machine}")

    arrays = {
        "barcode": np.full(n_sec, np.nan, dtype=np.float64),
        "recipe": np.full(n_sec, np.nan, dtype=np.float32),
        "temp": np.full(n_sec, np.nan, dtype=np.float32),
        "pressure": np.full(n_sec, np.nan, dtype=np.float32),
        "faw": np.full(n_sec, np.nan, dtype=np.float32),
    }
    filled = {k: np.zeros(n_sec, dtype=bool) for k in arrays}
    temp_tag_name = ""

    fields = ["Workcenter", "Tag", "TimeStamp", "QualityState", "Value", "Aggregate"]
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
            wc, col, ts, quality, val, agg = block.columns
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
                    pc.strptime(pc.utf8_slice_codeunits(pc.filter(ts, mask), 0, 19), format="%m/%d/%Y %H:%M:%S", unit="s")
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
                    v = pc.if_else(pc.equal(vl, "true"), "1", pc.if_else(pc.equal(vl, "false"), "0", v))
                valid = pc.and_(good, pc.not_equal(v, ""))
                dtype = pa.float64() if key == "barcode" else pa.float32()
                x = pc.cast(pc.if_else(valid, v, None), dtype).to_numpy(zero_copy_only=False)
                arrays[key][rel] = x

    for key, fmask in filled.items():
        missing = int((~fmask).sum())
        if missing != 0:
            raise ValueError(f"{machine} {key}: {missing} missing seconds")

    # Mask hardware PT100 fault sentinels (-999.9, 850.0, etc.: <= 0 or >= 300 C)
    t_arr = arrays["temp"]
    sentinel_mask = np.isfinite(t_arr) & ((t_arr <= 0.0) | (t_arr >= 300.0))
    n_sentinel = int(sentinel_mask.sum())
    if n_sentinel > 0:
        t_arr = t_arr.copy()
        t_arr[sentinel_mask] = np.nan
        arrays["temp"] = t_arr

    prod = np.isfinite(arrays["barcode"]) & np.isfinite(arrays["pressure"]) & (arrays["pressure"] > 10.0)
    prod_t = arrays["temp"][prod & np.isfinite(arrays["temp"])]
    t_med = float(np.median(prod_t))
    t_p05 = float(np.percentile(prod_t, 5))
    t_p95 = float(np.percentile(prod_t, 95))

    # Fit-only (first 5 days) production median for strictly causal regime routing
    fit_end_s = min(n_sec, 5 * 86400)
    fit_prod = prod[:fit_end_s] & np.isfinite(arrays["temp"][:fit_end_s])
    fit_t_med = float(np.median(arrays["temp"][:fit_end_s][fit_prod]))
    regime = "internal_200c" if fit_t_med >= 150.0 else "external_60c"

    cad_t = estimate_cadence(arrays["temp"], prod)
    cad_p = estimate_cadence(arrays["pressure"], prod)

    out_npz = OUT_DIR / f"{machine}.npz"
    np.savez(
        out_npz,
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
        "n_temp_sentinel_masked": n_sentinel,
        "prod_temp_p05": round(t_p05, 2),
        "prod_temp_med": round(t_med, 2),
        "prod_temp_p95": round(t_p95, 2),
        "fit5d_temp_med": round(fit_t_med, 2),
        "auto_regime": regime,
        "temp_cadence": cad_t,
        "pressure_cadence": cad_p,
        "faw_true_sec": int(np.nansum(arrays["faw"] > 0.5)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    LOG.info(
        "%s done in %.1fs | tag=%s | med=%.1fC (regime=%s) | temp_cad=%.1fs (p10=%.0f,p90=%.0f) | p_cad=%.1fs | sentinels=%d | faw_s=%d",
        machine, info["elapsed_s"], temp_tag_name.split("_")[-2], t_med, regime,
        cad_t["median_gap_s"], cad_t["p10_gap_s"], cad_t["p90_gap_s"], cad_p["median_gap_s"],
        n_sentinel, info["faw_true_sec"],
    )
    return info


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m, (s, e) in MACHINES.items():
        summary[m] = ingest_machine(m, s, e)
    out_json = OUT_DIR / "ingest_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Saved %s", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
