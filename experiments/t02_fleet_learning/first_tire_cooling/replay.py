"""Run the four preregistered comparisons, then open the outcome tables."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from cooling import combine, early_series
from review import evaluate

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
LOG = logging.getLogger("first_tire_cooling")


def read_json(path: Path) -> dict:
    """Read a frozen UTF-8 manifest."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    """Fingerprint a local dependency without copying private data."""
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def main() -> None:
    """Require exact agreement with the archived R05 decisions before any new comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="R05 output from --pt100 --export-history")
    past = parser.parse_args().baseline
    cfg = read_json(HOME / "r01.json")
    ref = ROOT / cfg["reference"]
    old, new = read_json(ref / "run.json"), read_json(past / "run.json")
    for key in ("sensor", "sha256", "model_sha256", "epoch_local", "fit_end_day", "cal_end_day"):
        if old[key] != new[key]:
            raise ValueError(f"Mismatch: {key}")
    data = ROOT.parents[1] / new["directory"]
    training = read_json(ROOT / new["model_dir"] / "run.json")
    if cfg["alpha"] != training["alpha"] or sha(data / new["archive"]) != new["sha256"]:
        raise ValueError("Changed risk or input")
    hashes = {}
    for m in cfg["machines"]:
        if old["results"][m] != new["results"][m]:
            raise ValueError(f"Changed split or metrics: {m}")
        for part in ("predictions", "checkpoints"):
            name = f"{m}_{part}.csv"
            if sha(ref / name) != sha(past / name):
                raise ValueError(f"Baseline trace differs: {name}")
        hashes[m] = sha(data / f"{m}.npz")
    out = ROOT / cfg["output"] / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Run %s, R05 checkpoint and prediction files identical", out)
    with ZipFile(out / "source.zip", "x", ZIP_DEFLATED) as archive:
        for path in [*HOME.glob("*.py"), HOME / "r01.json", ROOT / "score_case_curves.py"]:
            archive.write(path, path.name)
    metadata = dict(config=cfg, git=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=ROOT, text=True).strip(), baseline=past.name, model_sha256=new["model_sha256"],
                    seed=training["seed"], input_sha256=hashes, archive_sha256=new["sha256"],
                    baseline_source_sha256=sha(past / "source.zip"), command=sys.argv,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    calibration={}, status="predicting")
    manifest = out / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for m in cfg["machines"]:
        split = pd.read_csv(past / f"{m}_split.csv")
        np.testing.assert_array_equal(split.cycle_idx, split.index)
        cp = pd.read_csv(past / f"{m}_full.csv")
        original = pd.read_csv(past / f"{m}_predictions.csv")
        np.testing.assert_array_equal(original.start_s, split.loc[split.role == "eval", "start_s"])
        original["alarm_s"] = original.anchor_s + original.first_tau_s
        original["branch"] = np.where(original.alarm, "late", "")
        original["arm"] = "A"
        records = [original]
        with np.load(data / f"{m}.npz") as f:
            raw = {k: f[k] for k in ("barcode", "pressure", "recipe", "pt100")}
        for arm in ("B", "C", "D"):
            early = None if arm == "B" else early_series(split, raw, cfg, aligned=arm == "D")
            decisions, params = combine(split, cp, early, cfg)
            for top in params["highest"]:
                i = top["cycle_idx"]
                top["recipe"] = float(raw["recipe"][int(split.at[i, "start_s"])])
                top["start_s"] = int(split.at[i, "start_s"])
            if decisions.empty:
                params["fallback"] = "original"
                decisions = original.copy()
            decisions["arm"] = arm
            records.append(decisions)
            metadata["calibration"][m + "_" + arm] = params
        frame = pd.concat(records, ignore_index=True)
        frame["machine"] = m
        frame.to_csv(out / f"{m}_predictions.csv", index=False, encoding="utf-8")
        LOG.info("%s predictions saved, %d rows", m, len(frame))
    metadata["status"] = "predictions_saved"
    manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    evaluate(out, ref, data, cfg["machines"], new["epoch_local"])
    metadata["status"] = "complete"
    manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LOG.info("Finished %s", out)


if __name__ == "__main__":
    main()
