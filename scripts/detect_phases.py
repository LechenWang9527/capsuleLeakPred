"""Report nine phase boundaries for a single 1 Hz curing cycle."""

import argparse
import csv
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from capsule_leak_pred.features.adaptive_nine_phase_v1 import detect_cycle


def main() -> None:
    """Read one barcode-bounded CSV and emit relative times in seconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 CSV: pressure (bar), optional temperature (C), valve (0/1)")
    parser.add_argument("-o", "--output", type=Path, help="New CSV file (default: stdout)")
    args = parser.parse_args()
    try:
        frame = pd.read_csv(args.input, encoding="utf-8-sig", skip_blank_lines=False)
        if "pressure" not in frame or frame.empty:
            parser.error("expected a pressure column and at least one sample")
        channels = {
            name: frame[name].to_numpy(dtype=float)
            for name in ("pressure", "temperature", "valve")
            if name in frame
        }
        events = detect_cycle(**channels)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    rows = [["phase", "at", "confirmed", "reason"]]
    for phase in ("p0", "p1", "p2a", "p2b", "p3a", "p3b", "p4a", "b", "p4b"):
        event = events[phase]
        rows.append([phase, event["at"], event["confirmed"], event["reason"]])
    if args.output is None:
        csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
    else:
        try:
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(rows)
        except OSError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
