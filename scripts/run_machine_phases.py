"""Segment all barcode cycles of one machine export."""

import argparse
import logging
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from capsule_leak_pred.features.machine_phases import read_export, segment_machine


def main() -> None:
    """Locate one raw export and save its phase table without overwriting results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machine", type=str.upper)
    parser.add_argument("--input", type=Path, help="Original machine historian CSV")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Z0-9]+", args.machine):
        parser.error("Expected a machine ID such as CU109")
    cfg = yaml.safe_load((ROOT / "configs/machine_phases.yaml").read_text(encoding="utf-8"))
    folder = ROOT / cfg["batch"] / args.machine
    paths = [args.input] if args.input else sorted(folder.glob("*.csv"))
    if len(paths) != 1:
        parser.error(f"Found {len(paths)} CSV files in {folder}. Select one with --input FILE")
    try:
        origin, channels = read_export(paths[0], args.machine, cfg["tags"])
        table = segment_machine(args.machine, origin, channels, cfg["prefix_seconds"])
        out = ROOT / cfg["output"] / f"{args.machine}_{origin:%Y%m%d_%H%M%S}_phases.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, mode="x", index=False, encoding="utf-8-sig")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    logging.info("%d cycles saved to %s", len(table), out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    main()
