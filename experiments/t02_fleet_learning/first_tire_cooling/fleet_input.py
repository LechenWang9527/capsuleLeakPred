"""T02-B03-R04. Adapt historical leak-temperature channels to the frozen two-window test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import yaml


def read_tag(folder: Path, glob: str, tag: str) -> np.ndarray:
    """Stream one actual channel in the validated one-second legacy export."""
    path, = folder.glob(glob)
    fields = ["Tag", "QualityState", "Value"]
    reader = csv.open_csv(
        path, read_options=csv.ReadOptions(skip_rows=1, block_size=8 << 20),
        convert_options=csv.ConvertOptions(include_columns=fields,
                                           column_types={f: pa.string() for f in fields}))
    chunks = []
    for block in reader:
        part = block.filter(pc.equal(block[0], tag))
        if len(part):
            ok = pc.and_(pc.equal(part[1], "Good"), pc.not_equal(part[2], ""))
            chunks.append(pc.if_else(ok, part[2], None).cast(pa.float64()).to_numpy(False))
    if not chunks:
        raise ValueError(f"Missing {tag}")
    return np.concatenate(chunks)


def cu308(root: Path, cfg: dict) -> dict[str, np.ndarray]:
    """Use measured pressure and the original fresh-only temperature sampling convention."""
    core = yaml.safe_load((root / cfg["cu308_core"]).read_text(encoding="utf-8"))
    timing = core["timing"]
    cache = root / cfg["cu308_cache"]
    base = cache / (cache / "CURRENT").read_text(encoding="utf-8").strip()
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    tags = {e["tag"]: e["file"] for e in manifest["channels"] if e["workcenter"] == "CU308"}
    p = read_tag(root / cfg["raw_legacy"] / "CU308", "*.csv", "CU308_CU_CU_" + cfg["pressure"])
    if len(p) != core["inputs"]["cu308"]["expected_pressure_len"]:
        raise ValueError("CU308: pressure length mismatch")
    epoch = pd.Timestamp(timing["epoch_iso"], tz=timing["timezone"]).timestamp()
    grid = epoch + np.arange(len(p)) + 0.001
    result = {"pressure": p}
    for tag, name in [(cfg["temperature"], "temp"), ("Barcode_Actual", "barcode")]:
        frame = pd.read_parquet(base / tags[tag], columns=["t_sec", "val"])
        t = frame.t_sec.to_numpy()
        idx = np.searchsorted(t, grid, side="right") - 1
        valid = idx >= 0
        if name == "temp":
            valid &= (grid - t[np.maximum(idx, 0)]) < 1.
        values = np.where(valid, frame.val.to_numpy(dtype=float)[idx], np.nan)
        if name == "temp":
            values[(values <= timing["valid_temp_min_c"]) |
                   (values >= timing["valid_temp_max_c"])] = np.nan
        result[name] = values
    return result


def read_machine(root: Path, cfg: dict, m: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load split and waveform only. Keep absent recipes absent on the early branch."""
    with np.load(root / cfg["lake"] / f"{m}_t02_lake.npz") as lake:
        starts = lake["cycle_starts"].astype(int)
        recipes = lake["cycle_recipes"].astype(float)
        split = pd.DataFrame(dict(cycle_idx=np.arange(len(starts)), start_s=starts,
                                  anchor_s=lake["cycle_anchor_sec"], role=lake["cycle_split_role"]))
    _, source = cfg["machines"][m]
    if source == "fresh":
        raw = cu308(root, cfg)
    else:
        with np.load(root / source / f"{m}.npz") as arrays:
            raw = {k: arrays[k] for k in ("temp", "pressure", "barcode", "recipe") if k in arrays}
            if "starts" in arrays:
                np.testing.assert_array_equal(arrays["starts"], starts)
        if "barcode" not in raw:
            raw["barcode"] = read_tag(root / cfg["raw_legacy"] / m, "*tags*.csv",
                                      f"{m}_CU_INF_Barcode_Actual")
    if "recipe" not in raw:
        if len(np.unique(recipes)) != 1:
            raise ValueError(f"{m}: no second-level recipe for multiple recipes")
        raw["recipe"] = np.broadcast_to(recipes[0], len(raw["pressure"]))
    if len({len(v) for v in raw.values()}) != 1 or not np.all(np.diff(starts) > 0):
        raise ValueError(f"{m}: timeline mismatch")
    observed = raw["recipe"][starts]
    valid = observed > 0
    np.testing.assert_array_equal(observed[valid], recipes[valid])
    if not np.all(raw["barcode"][starts] > 0):
        raise ValueError(f"{m}: barcode missing at cycle start")
    # This is the input key of the archived function, not a change of sensor identity.
    raw["pt100"] = raw.pop("temp")
    return split, raw
