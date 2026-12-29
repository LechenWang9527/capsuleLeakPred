"""Rebuild 5 multi-recipe development machine caches (CU914, CU920, CU214, CU421, CU511)
into data/interim/b03_cache/ strictly from read-only data/raw/ archives.

Preserves exact B02/B03 channel names, dtypes, trim_start_days (CU920=10d), and
strict 1-second timestamp continuity checks, while also storing setpoint for optional
pressure/valve screening. Never touches data/raw/.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
CACHE_DIR = Path(
    os.environ.get(
        "B03_CACHE_DIR",
        str(PROJECT_ROOT / "data" / "interim" / "b03_cache"),
    )
)

sys.path.insert(0, str(B02_DIR))
import run as b02_run  # noqa: E402

LOGGER = logging.getLogger("b05_build_dev_cache")
SECONDS_PER_DAY = 86400

SPECS = [
    {
        "machine": "CU914",
        "zip": PROJECT_ROOT / "data" / "raw" / "batch_20261225_cu914_cu920" / "03_Curves.zip",
        "slices": [
            "03_Curves/CU914/CU914_20261115-20261128.csv",
            "03_Curves/CU914/CU914_20261129-20261212.csv",
            "03_Curves/CU914/CU914_20261213-20261225.csv",
        ],
        "trim_start_days": 0,
    },
    {
        "machine": "CU920",
        "zip": PROJECT_ROOT / "data" / "raw" / "batch_20261225_cu914_cu920" / "03_Curves.zip",
        "slices": [
            "03_Curves/CU920/CU920_20261115-20261128.csv",
            "03_Curves/CU920/CU920_20261129-20261212.csv",
            "03_Curves/CU920/CU920_20261213-20261225.csv",
        ],
        "trim_start_days": 10,
    },
    {
        "machine": "CU214",
        "zip": PROJECT_ROOT / "data" / "raw" / "batch_20261225_b03_recipe_cases" / "02_Cases3_Curves.zip",
        "slices": [
            "CU214/CU214_20261115-20261128.csv",
            "CU214/CU214_20261129-20261212.csv",
            "CU214/CU214_20261213-20261225.csv",
        ],
        "trim_start_days": 0,
    },
    {
        "machine": "CU421",
        "zip": PROJECT_ROOT / "data" / "raw" / "batch_20261225_b03_recipe_cases" / "02_Cases3_Curves.zip",
        "slices": [
            "CU421/CU421_20261115-20261128.csv",
            "CU421/CU421_20261129-20261212.csv",
            "CU421/CU421_20261213-20261225.csv",
        ],
        "trim_start_days": 0,
    },
    {
        "machine": "CU511",
        "zip": PROJECT_ROOT / "data" / "raw" / "batch_20261225_b03_recipe_cases" / "02_Cases3_Curves.zip",
        "slices": [
            "CU511/CU511_20261115-20261128.csv",
            "CU511/CU511_20261129-20261212.csv",
            "CU511/CU511_20261213-20261225.csv",
        ],
        "trim_start_days": 0,
    },
]

KEEP_MAP = {
    "INF_Barcode_Actual": ("barcode", "f8"),
    "INF_TemperatureLeakyBladder_Actual": ("temp", "f4"),
    "CU_PressureInBladder_Actual": ("pressure", "f4"),
    "CU_PercentageControlValveOpenPressureInBladder_Actual": ("valve", "f4"),
    "INF_IDRecipe_Actual": ("recipe", "i4"),
    "FAW_FaultBladderLeakage_Actual": ("faw", "i1"),
    "CU_PressureInBladder_Setpoint": ("setpoint", "f4"),
}


def build_one(spec: dict) -> dict:
    m = spec["machine"]
    out_path = CACHE_DIR / f"{m}.npz"
    t0 = time.perf_counter()
    tag_map = {f"{m}_CU_{sfx}": info for sfx, info in KEEP_MAP.items()}
    bc_tag = f"{m}_CU_INF_Barcode_Actual"
    pieces: dict[str, list[np.ndarray]] = {k: [] for k, _ in KEEP_MAP.values()}
    prev_last_sec: int | None = None
    first_ts_iso = ""
    last_ts_iso = ""

    read_opts = pacsv.ReadOptions(skip_rows=1, block_size=16 << 20)
    conv_opts = pacsv.ConvertOptions(
        include_columns=["Tag", "TimeStamp", "QualityState", "Value"],
        column_types={c: pa.string() for c in ("Tag", "TimeStamp", "QualityState", "Value")},
    )

    with zipfile.ZipFile(spec["zip"], "r") as zf:
        for sname in spec["slices"]:
            LOGGER.info("Reading %s :: %s", m, sname)
            ts_parts: list[np.ndarray] = []
            with zf.open(sname) as f:
                reader = pacsv.open_csv(f, read_options=read_opts, convert_options=conv_opts)
                for block in reader:
                    tag_col, ts_col, qual_col, val_col = (
                        block.column(0),
                        block.column(1),
                        block.column(2),
                        block.column(3),
                    )
                    for tag in tag_col.unique().to_pylist():
                        if tag not in tag_map:
                            continue
                        key, dt = tag_map[tag]
                        mask = pc.equal(tag_col, tag)
                        q_sub = pc.filter(qual_col, mask)
                        v_sub = pc.filter(val_col, mask)
                        if tag == bc_tag:
                            ts_sub = pc.filter(ts_col, mask)
                            ts_sec = pc.strptime(
                                pc.utf8_slice_codeunits(ts_sub, 0, 19),
                                format="%m/%d/%Y %H:%M:%S",
                                unit="s",
                            ).cast(pa.int64())
                            ts_parts.append(ts_sec.to_numpy(zero_copy_only=False))
                        valid = pc.and_(pc.equal(q_sub, "Good"), pc.not_equal(v_sub, ""))
                        if key == "recipe":
                            clean = pc.if_else(valid, v_sub, "0")
                            arr = pc.cast(clean, pa.int32()).to_numpy(zero_copy_only=False)
                        elif key == "faw":
                            is_true = pc.and_(
                                valid,
                                pc.is_in(v_sub, value_set=pa.array(["1", "True", "true", "1.0"])),
                            )
                            arr = np.asarray(is_true.to_pylist(), dtype=np.int8)
                        else:
                            clean = pc.if_else(valid, v_sub, None)
                            pa_dt = pa.float64() if dt == "f8" else pa.float32()
                            arr = pc.cast(clean, pa_dt).to_numpy(zero_copy_only=False)
                        pieces[key].append(arr)
            s_ts = np.concatenate(ts_parts)
            diffs = np.diff(s_ts)
            assert diffs.size == 0 or bool(np.all(diffs == 1)), f"{m} {sname} non-1s step"
            if prev_last_sec is not None:
                assert int(s_ts[0]) == prev_last_sec + 1, f"{m} {sname} stitch gap"
            else:
                first_ts_iso = pd.Timestamp(int(s_ts[0]), unit="s").isoformat()
            prev_last_sec = int(s_ts[-1])
            last_ts_iso = pd.Timestamp(int(s_ts[-1]), unit="s").isoformat()

    arrays = {k: np.concatenate(v) for k, v in pieces.items()}
    lens = {k: len(a) for k, a in arrays.items()}
    assert len(set(lens.values())) == 1, f"{m} mismatched channel lengths: {lens}"
    full_len = next(iter(lens.values()))
    trim_sec = int(spec["trim_start_days"]) * SECONDS_PER_DAY
    if trim_sec > 0:
        arrays = {k: a[trim_sec:] for k, a in arrays.items()}
    np.savez(out_path, **arrays)
    elapsed = time.perf_counter() - t0
    info = {
        "machine": m,
        "full_seconds": full_len,
        "trim_start_days": int(spec["trim_start_days"]),
        "saved_seconds": len(arrays["barcode"]),
        "first_ts_raw": first_ts_iso,
        "last_ts_raw": last_ts_iso,
        "elapsed_s": round(elapsed, 1),
    }
    LOGGER.info("Saved %s (%d s) in %.1fs", out_path.name, info["saved_seconds"], elapsed)
    return info


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for spec in SPECS:
        summary.append(build_one(spec))
    (CACHE_DIR / "rebuild_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("All 5 dev caches rebuilt cleanly into %s", CACHE_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
