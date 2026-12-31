"""T02-B03-R04. Frozen R03 comparison on the original 12 leave-one-machine-out folds."""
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
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from cooling import combine, early_series
from fleet_input import read_machine
from fleet_metrics import evaluate

HOME = Path(__file__).resolve().parent
EXP = HOME.parent
ROOT = EXP.parents[1]
LOG = logging.getLogger("fleet_transfer")


def load(path: Path) -> dict:
    """Load a local UTF-8 experiment manifest."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    """Record the exact on-disk inputs of the comparison."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict(split: pd.DataFrame, early: pd.DataFrame, cp: pd.DataFrame,
            base: pd.DataFrame, frozen: dict) -> tuple[pd.DataFrame, dict]:
    """Preserve the old decisions, isolate recalibration, and score the exact R03 rule."""
    decision = split[split.role == "eval"].copy()
    np.testing.assert_array_equal(decision.index, base.cycle_idx)
    base = base.set_index("cycle_idx")
    decision["A_scorable"] = base.scorable
    decision["A_alarm"] = base.alarm
    decision["A_time"] = decision.anchor_s + base.first_tau_s
    decision["A_threshold"] = base.threshold
    decision = decision.join(early)
    cal = {}
    # B uses the original continuous late score scale and its single calibration line.
    late_only = {k: v for k, v in frozen.items() if k not in ("mad_factor", "screening_level")}
    for key, series, params in (("B", None, late_only), ("F", early, frozen)):
        result, info = combine(split, cp, series, params)
        cal[key] = info
        if result.empty:
            decision[key + "_scorable"] = False
            decision[key + "_alarm"] = False
            decision[key + "_time"] = np.nan
            decision[key + "_branch"] = ""
            continue
        np.testing.assert_array_equal(decision.index, result.cycle_idx)
        decision[key + "_scorable"] = result.scorable
        decision[key + "_alarm"] = result.alarm
        decision[key + "_time"] = result.alarm_s
        decision[key + "_branch"] = result.branch
        if key == "F":
            if info["late_cut"] != cal["B"]["threshold"]:
                raise ValueError("Late branch does not match B calibration")
            decision["early_cut"] = info["early_cut"] + info["threshold"]
            decision["F_early_hit"] = result.early_z > result.threshold
            decision["F_late_margin"] = result.late_z - result.threshold
    for arm in ("A", "B", "F"):
        if not decision[arm + "_alarm"].equals(decision[arm + "_time"].notna()):
            raise ValueError(f"{arm}: missing or unexpected alarm time")
        if (decision[arm + "_time"] < decision.start_s).any():
            raise ValueError(f"{arm}: alarm before cycle start")
    return decision, cal


def prepare(out: Path, cfg: dict, frozen: dict) -> dict:
    """Score raw early intervals without reading evaluation outcomes."""
    counts = {}
    for machine in cfg["machines"]:
        split, raw = read_machine(ROOT, cfg, machine)
        early = early_series(split, raw, frozen, True)
        keys = split.join(early)
        path = out / f"{machine}_history.csv"
        keys.to_csv(path, index=False, encoding="utf-8")
        group = keys[keys.role == "eval"]
        counts[machine] = dict(all_cycles=len(keys), eval_cycles=len(group), sha256=sha(path),
                               reasons=group.reason.value_counts().to_dict())
        LOG.info("%s: %d cycles, early reference available for %d/%d evaluation cycles",
                 machine, len(keys), group.early_raw.notna().sum(), len(group))
    return counts


def compare(out: Path, cfg: dict, frozen: dict, manifest: dict) -> None:
    """Read only the original leave-one-out scores, then save all three decision sets."""
    lake = ROOT / cfg["lake"]
    folds = out.parent / cfg["folds"]
    trained = load(folds / "run.json")
    if not trained.get("verification", {}).get("overall_ok"):
        raise ValueError("Original model reproduction has not passed")
    manifest["fold_sha256"] = sha(folds / "run.json")
    manifest["calibration"] = {}
    for m in cfg["machines"]:
        path = out / f"{m}_history.csv"
        if sha(path) != manifest["inputs"][m]["sha256"]:
            raise ValueError(f"{m}: changed early inputs")
        history = pd.read_csv(path, float_precision="round_trip")
        split = history[["cycle_idx", "start_s", "anchor_s", "role"]]
        early = history.drop(columns=split.columns)
        cp = pd.read_csv(folds / f"{m}_full.csv", float_precision="round_trip")
        base = pd.read_csv(folds / f"{m}_baseline.csv", float_precision="round_trip")
        with np.load(lake / f"{m}_t02_lake.npz") as src:
            np.testing.assert_array_equal(src["row_cycle_idx"], cp.cycle_idx)
            np.testing.assert_array_equal(src["row_checkpoint_s"], cp.tau)
        decision, cal = predict(split, early, cp, base, frozen)
        decision.insert(0, "machine", m)
        decision.to_csv(out / f"{m}_decisions.csv", index=False, encoding="utf-8")
        manifest["calibration"][m] = cal
        LOG.info("%s: n=%d, joint margin=%s", m, cal["F"]["n"], cal["F"]["threshold"])
    manifest["status"] = "predicted"
    (out / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    old = pd.read_csv(EXP / cfg["baseline"])
    baseline = old[old.arm == cfg["arm"]].set_index("machine")
    if set(baseline.index) != set(cfg["machines"]) or not baseline.index.is_unique:
        raise ValueError("Baseline scope mismatch")
    evaluate(out, lake, baseline, cfg)


def main() -> None:
    """Create a new immutable-input run, optionally pausing before the fold export is ready."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = load(HOME / "r04.json")
    parent = EXP / cfg["output"]
    previous = parent / cfg["source"]
    source = load(previous / "run.json")
    frozen = source["config"]
    with ZipFile(previous / "source.zip") as archive:
        if (archive.read("cooling.py") != (HOME / "cooling.py").read_bytes()
                or archive.read("r03.json") != (HOME / "r03.json").read_bytes()
                or frozen != (json.loads(archive.read("r01.json"))["config"] |
                              json.loads(archive.read("r03.json")))):
            raise ValueError("Frozen source or configuration changed")
    if args.resume:
        out = args.resume.resolve()
        if out.parent != parent or not out.name.endswith("_fleet"):
            raise ValueError("Not a fleet run")
        manifest = load(out / "run.json")
        if manifest["status"] != "prepared" or manifest["config"] != cfg or manifest["frozen"] != frozen:
            raise ValueError("Expected an unfinished R04 history with the same configuration")
        with ZipFile(out / "source.zip") as archive:
            for name in ("fleet_input.py", "cooling.py"):
                if archive.read(name) != (HOME / name).read_bytes():
                    raise ValueError("Preprocessing changed")
    else:
        out = parent / (time.strftime("%Y%m%d_%H%M%S") + "_fleet")
        out.mkdir(exist_ok=False)
        manifest = dict(config=cfg, frozen=frozen, git=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
            original=sha(previous / "source.zip"), baseline_sha256=sha(EXP / cfg["baseline"]),
            commands=[], status="started")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Run %s", out)
    manifest["commands"].append(sys.argv)
    bundle = "review_source.zip" if args.resume else "source.zip"
    with ZipFile(out / bundle, "x", ZIP_DEFLATED) as archive:
        for path in [*HOME.glob("*.py"), *HOME.glob("*.json")]:
            archive.write(path, path.name)
    if not args.resume:
        manifest["inputs"] = prepare(out, cfg, frozen)
        manifest["status"] = "prepared"
        (out / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.prepare:
        compare(out, cfg, frozen, manifest)
        manifest["status"] = "complete"
        (out / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    LOG.info("%s %s", out, manifest["status"])


if __name__ == "__main__":
    main()
