"""Read one machine export and detect phase entries within barcode bounds."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from capsule_leak_pred.features.adaptive_nine_phase_v1 import detect_cycle


def read_export(path: Path, machine: str, tags: dict[str, str]) -> tuple[pd.Timestamp, dict]:
    """Validate aligned 1 Hz tag streams in a historian CSV with a site header."""
    names = {f"{machine}_CU_{suffix}": key for key, suffix in tags.items()}
    columns = ["Tag", "TimeStamp", "QualityState", "Value"]
    stream = csv.open_csv(
        path, read_options=csv.ReadOptions(skip_rows=1),
        convert_options=csv.ConvertOptions(
            include_columns=columns, column_types={k: pa.string() for k in columns}
        ),
    )
    pieces = {}
    origin = None
    lengths = {}
    for block in stream:
        for tag in block[0].unique().to_pylist():
            if tag not in names:
                continue
            key = names[tag]
            part = block.filter(pc.equal(block[0], tag))
            times = pc.strptime(pc.utf8_slice_codeunits(part[1], 0, 19),
                                format="%m/%d/%Y %H:%M:%S", unit="s")
            seconds = times.cast(pa.int64()).to_numpy()
            if origin is None:
                origin = int(seconds[0])
            offset = lengths.get(key, 0)
            if seconds[0] != origin + offset or np.any(np.diff(seconds) != 1):
                raise ValueError(f"{key}: expected aligned, continuous 1 Hz samples")
            lengths[key] = offset + len(part)
            valid = pc.and_(pc.equal(part[2], "Good"), pc.not_equal(part[3], ""))
            values = pc.cast(pc.if_else(valid, part[3], None), pa.float64())
            pieces.setdefault(key, []).append(values.to_numpy(zero_copy_only=False))
    if not {"pressure", "barcode"}.issubset(pieces):
        raise ValueError(f"{machine}: required pressure or barcode tag missing in {path}")
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{machine}: unequal channel lengths")
    return pd.Timestamp(origin, unit="s"), {k: np.concatenate(v) for k, v in pieces.items()}


def segment_machine(machine: str, origin: pd.Timestamp, channels: dict,
                    prefix_seconds: int) -> pd.DataFrame:
    """Emit one row per distinct positive barcode, with seconds relative to its start."""
    codes = channels["barcode"]
    valid = np.flatnonzero(np.isfinite(codes) & (codes > 0) & (codes == np.floor(codes)))
    if not valid.size:
        raise ValueError(f"{machine}: no valid barcode starts")
    _, first = np.unique(codes[valid], return_index=True)
    starts = np.sort(valid[first])
    rows = []
    for index, start in enumerate(starts):
        last = index + 1 == len(starts)
        stop = len(codes) if last else starts[index + 1]
        begin = max(0, start - prefix_seconds)
        signals = {k: v[begin:stop] for k, v in channels.items() if k != "barcode"}
        events = detect_cycle(**signals, start=int(start - begin))
        row = dict(machine=machine, cycle_idx=index, barcode=int(codes[start]),
                   start_time=origin + pd.Timedelta(seconds=int(start)),
                   ends_at_file_boundary=last)
        for phase in ("p0", "p1", "p2a", "p2b", "p3a", "p3b", "p4a", "b", "p4b"):
            for key in ("at", "confirmed", "reason"):
                row[f"{phase}_{key}"] = events[phase][key]
        rows.append(row)
    return pd.DataFrame(rows)
