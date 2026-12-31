"""Inventory HH1 temperature channels by exact tag, before extracting model inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

LOG = logging.getLogger("case_channels")
CHANNELS = {
    "INF_TemperatureLeakyBladder_Actual": "leak_temp",
    "CU_TemperaturePT100InBladder_Actual": "pt100",
    "INF_Barcode_Actual": "barcode",
    "CU_PressureInBladder_Actual": "pressure",
    "CU_PercentageControlValveOpenPressureInBladder_Actual": "valve",
    "INF_IDRecipe_Actual": "recipe",
    "CU_PressureInBladder_Setpoint": "setpoint",
    "FAW_FaultBladderLeakage_Actual": "faw",
}


def inspect_csv(stream: BinaryIO, machines: list[str]) -> Counter[tuple[str, str]]:
    """Count nonempty Good samples. This inventory does not validate timestamps or units."""
    first = stream.readline().decode("utf-8-sig").strip()
    if first == "Hefei HH1":
        first = stream.readline().decode("utf-8-sig").strip()
    fields = ["Workcenter", "Tag", "QualityState", "Value"]
    header = first.split(",")
    if not set(fields).issubset(header):
        raise ValueError("Expected an HH1 export with Workcenter, Tag, QualityState and Value")
    reader = csv.open_csv(
        stream, read_options=csv.ReadOptions(column_names=header, block_size=8 << 20),
        convert_options=csv.ConvertOptions(include_columns=fields,
                                            column_types={k: pa.string() for k in fields}),
    )
    counts: Counter[tuple[str, str]] = Counter()
    for block in reader:
        wc, tag, quality, value = block.columns
        for m in wc.unique().to_pylist():
            if m not in machines:
                raise ValueError(f"Unexpected machine: {m}")
        valid = pc.and_(pc.equal(quality, "Good"),
                        pc.not_equal(pc.utf8_trim_whitespace(value), ""))
        for key in tag.unique().to_pylist():
            machine, sep, suffix = key.partition("_CU_")
            mask = pc.equal(tag, key)
            if not sep or not pc.all(pc.equal(pc.filter(wc, mask), machine)).as_py():
                raise ValueError(f"Tag does not match its Workcenter: {key}")
            if suffix in CHANNELS:
                counts[machine, CHANNELS[suffix]] += pc.sum(pc.and_(mask, valid)).as_py()
    return counts


def route(counts: Counter[tuple[str, str]], machine: str) -> str:
    """Identify the sensor family. Never infer it from the machine number."""
    leak = counts[machine, "leak_temp"] > 0
    pt100 = counts[machine, "pt100"] > 0
    if leak and pt100:
        return "both_review_separately"
    if pt100:
        return "pt100_separate"
    return "leak_temp" if leak else "no_temperature"


def main() -> None:
    """Scan the requested ZIPs or raw CSVs in place without joining any labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    paths = parser.parse_args().paths
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = json.loads(Path(__file__).with_name("case_replay.json").read_text(encoding="utf-8"))
    machines = cfg["case_machines"]
    counts: Counter[tuple[str, str]] = Counter()
    for path in paths:
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as z:
                for item in z.infolist():
                    if item.filename.lower().endswith(".csv"):
                        with z.open(item) as fp:
                            counts.update(inspect_csv(fp, machines))
        else:
            with path.open("rb") as fp:
                counts.update(inspect_csv(fp, machines))
    for m in machines:
        LOG.info("%s %s Good nonempty samples %s", m, route(counts, m),
                 {name: counts[m, name] for name in CHANNELS.values()})


if __name__ == "__main__":
    main()
