"""Replay either physical calibration (R02) or recipe screening (R03) against D."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from cooling import combine, early_series
from review import evaluate


def main() -> None:
    """Reproduce D first. Save predictions for all machines before label review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--screening", action="store_true", help="Use R03 instead of R02")
    args = parser.parse_args()
    run = args.run
    root = Path(__file__).resolve().parents[1]
    prior = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if prior["status"] != "complete" or prior["config"]["stage"] != "T02-B03-R01":
        raise ValueError("R01 results required")
    baseline = run.parent / prior["baseline"]
    frozen = json.loads((baseline / "run.json").read_text(encoding="utf-8"))
    cfg = prior["config"]
    data = root.parents[1] / frozen["directory"]
    patch = Path(__file__).with_name("r03.json")
    if args.screening:
        proposal = cfg | json.loads(patch.read_text(encoding="utf-8"))
        change = "same-recipe MAD screening with joint calibration"
    else:
        proposal = cfg | {"stage": "T02-B03-R02"}
        change = "physical gate on calibration checkpoints only"
    suffix = "_screening" if args.screening else "_calibration"
    out = run.parent / (time.strftime("%Y%m%d_%H%M%S") + suffix)
    out.mkdir(exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    logging.info("Run %s", out)
    with ZipFile(out / "source.zip", "x", ZIP_DEFLATED) as archive:
        for f in Path(__file__).parent.glob("*.py"):
            archive.write(f, f.name)
        archive.write(run / "run.json", "r01.json")
        if args.screening:
            archive.write(patch, patch.name)
    metadata = dict(stage=proposal["stage"], parent=run.name, config=proposal,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    change=change, machines={})
    for m in cfg["machines"]:
        split = pd.read_csv(baseline / f"{m}_split.csv")
        cp = pd.read_csv(baseline / f"{m}_full.csv")
        old = pd.read_csv(run / f"{m}_predictions.csv")
        with np.load(data / f"{m}.npz") as f:
            raw = {k: f[k] for k in ("pressure", "pt100", "barcode", "recipe")}
        early = early_series(split, raw, cfg, True)
        d, before = combine(split, cp, early, cfg)
        cols = ["cycle_idx", "start_s", "scorable", "alarm", "alarm_s", "early_z", "late_z", "threshold"]
        pd.testing.assert_frame_equal(old.loc[old.arm == "D", cols].reset_index(drop=True),
                                      d[cols].reset_index(drop=True), atol=1e-12, rtol=1e-12)
        if before["threshold"] != prior["calibration"][m + "_D"]["threshold"]:
            raise ValueError(f"{m}: D calibration mismatch")
        if args.screening:
            screened = early_series(split, raw, proposal, True)
            test, after = combine(split, cp, screened, proposal)
            if after.get("late_cut") != prior["calibration"][m + "_B"]["threshold"]:
                raise ValueError(f"{m}: baseline B threshold changed")
        else:
            test, after = combine(split, cp, early, proposal, match_physical=True)
        if test.empty or before["n"] != after["n"] or before["k"] != after["k"]:
            raise ValueError(f"{m}: calibration unavailable")
        threshold = after["threshold"]
        if not args.screening and threshold > before["threshold"]:
            raise ValueError("Removing ineligible scores cannot raise the threshold")
        for top in before["highest"]:
            i = top["cycle_idx"]
            top["recipe"] = float(early.at[i, "recipe"])
            top["start_s"] = int(split.at[i, "start_s"])
        metadata["machines"][m] = dict(realized=before, comparison=after)
        test["arm"], test["machine"] = ("F" if args.screening else "E"), m
        pd.concat([old[old.arm.isin(["A", "D"])], test], ignore_index=True).to_csv(
            out / f"{m}_predictions.csv", index=False, encoding="utf-8")
        logging.info("%s D reproduced, n=%d D threshold %.4f, comparison threshold %.4f", m, after["n"],
                     before["threshold"], threshold)
    evaluate(out, root / cfg["reference"], data, cfg["machines"], frozen["epoch_local"])
    metadata["status"] = "complete"
    (out / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    logging.info("Finished %s", out)


if __name__ == "__main__":
    main()
