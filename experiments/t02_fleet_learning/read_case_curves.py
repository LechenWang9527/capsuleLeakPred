"""Read the four HH1 exports on independent second grids, without accessing labels."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from check_case_channels import CHANNELS

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "case_intake.json").read_text(encoding="utf-8"))
DATA = ROOT.parents[1] / CFG["directory"]
MODEL = ROOT / CFG["model_dir"]
RUN = json.loads((MODEL / "run.json").read_text(encoding="utf-8"))
EPOCH = np.datetime64(CFG["epoch_local"], "s")
N = int((np.datetime64(CFG["last_local"]) - EPOCH) / np.timedelta64(1, "s")) + 1
LOG = logging.getLogger("case_curves")


def read_machine(z: ZipFile, machine: str) -> dict[str, np.ndarray]:
    """Check every tag, time step and part boundary. Keep bad samples as NaN."""
    tags = {f"{machine}_CU_{suffix}": key for suffix, key in CHANNELS.items()}
    fields = ["Workcenter", "Tag", "TimeStamp", "QualityState", "Value", "Aggregate"]
    parts = sorted(s for s in z.namelist() if s.startswith(machine + "/") and s.endswith(".csv"))
    pos: dict[str, int] = {}
    arrays: dict[str, np.ndarray] = {}
    for part in parts:
        with z.open(part) as fp:
            reader = csv.open_csv(
                fp, read_options=csv.ReadOptions(skip_rows=1, block_size=8 << 20),
                convert_options=csv.ConvertOptions(include_columns=fields,
                                                   column_types={f: pa.string() for f in fields}),
            )
            for block in reader:
                wc, col, ts, quality, val, agg = block.columns
                if wc.unique().to_pylist() != [machine] or agg.unique().to_pylist() != ["None"]:
                    raise ValueError(f"{part}: unexpected machine or aggregate")
                for tag in col.unique().to_pylist():
                    key = tags[tag]
                    mask = pc.equal(col, tag)
                    t = pc.strptime(pc.utf8_slice_codeunits(pc.filter(ts, mask), 0, 19),
                                    format="%m/%d/%Y %H:%M:%S", unit="s").cast(pa.int64()).to_numpy()
                    a = pos.get(key, 0)
                    b = a + len(t)
                    if t[0] != int(EPOCH.astype(int)) + a or b > N or not np.all(np.diff(t) == 1):
                        raise ValueError(f"{part} {key} time discontinuity or out of range at {a}")
                    good = pc.equal(pc.filter(quality, mask), "Good")
                    v = pc.utf8_trim_whitespace(pc.filter(val, mask))
                    if key == "barcode":
                        v = pc.utf8_trim(v, "'")
                    if key == "faw":
                        v = pc.if_else(pc.equal(pc.utf8_lower(v), "true"), "1", v)
                        v = pc.if_else(pc.equal(pc.utf8_lower(v), "false"), "0", v)
                    valid = pc.and_(good, pc.not_equal(v, ""))
                    dtype = pa.float64() if key == "barcode" else pa.float32()
                    x = pc.cast(pc.if_else(valid, v, None), dtype).to_numpy(zero_copy_only=False)
                    if key not in arrays:
                        arrays[key] = np.empty(N, dtype=x.dtype)
                    arrays[key][a:b] = x
                    pos[key] = b
        if len(set(pos.values())) != 1:
            raise ValueError(f"{part}: misaligned channels {pos}")
    if set(pos.values()) != {N} or not {"barcode", "recipe", "pressure", "faw"} <= arrays.keys():
        raise ValueError(f"{machine} incomplete {pos}")
    return arrays


def main() -> None:
    """Store per-second arrays in the ignored local case directory, separate from intake."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    archive = DATA / CFG["archive"]
    with archive.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != CFG["sha256"]:
            raise ValueError("Unexpected archive")
    with ZipFile(archive) as z:
        for machine in sorted(RUN["case_machines"]):
            arrays = read_machine(z, machine)
            np.savez(DATA / f"{machine}.npz", **arrays)
            LOG.info("%s %d seconds, Good nonempty %s", machine, N,
                     {k: int(np.isfinite(v).sum()) for k, v in arrays.items()})


if __name__ == "__main__":
    main()
