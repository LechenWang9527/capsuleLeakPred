"""Run the first-batch frozen routes on two separate calendars, without label access."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
import pyarrow
import yaml

from prepare2 import BASE, SPEC, CACHE, SRC, ZIP, CFG, ROOT, B, LOG, digest, r
import replay as frozen


def settings(machine: str) -> dict:
    """Override only the intake and time axis, keeping frozen scoring policies."""
    date,days = SPEC[machine]
    parts = [x.split("_10tags_")[1][:-4] for x in
             (SRC/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
             if f"  {machine}/" in x]
    return dict(CFG, machines=list(SPEC), epoch_iso=date+"T00:00:00", days=days,
                cache=str(CACHE.relative_to(ROOT)),zip=str(ZIP.relative_to(ROOT)),
                zip_sha256=digest(ZIP),parts=parts)


def manifest() -> dict:
    """Verify archived checksums, then freeze code, data and opaque outcome hashes."""
    prior = BASE.parent/"blind02"
    frozen.verify(prior)
    old = json.loads((prior/"inputs.json").read_text(encoding="utf-8"))
    paths = [ROOT/name for name in old["inputs"] if not name.startswith("data")]
    for path in paths:
        assert digest(path)==old["inputs"][str(path.relative_to(ROOT))],path.name
    snap = BASE.parents[1]/"h0_snapshot_20261219/manifest.json"
    files = json.loads(snap.read_text(encoding="utf-8"))["files"]
    assert all(digest(frozen.SNAP/k)==v for k,v in files.items())
    for k,h in json.loads((CACHE/"verified.json").read_text(encoding="utf-8")).items():
        assert digest(CACHE/k)==h
    paths.extend([Path(__file__),BASE/"prepare2.py",BASE/"settings2.json",
                  SRC/"SHA256SUMS.txt",ZIP,*sorted(CACHE.iterdir())])
    outcomes = sorted((ROOT/"data/raw").glob("*/*FC60*.xlsx"))
    outcomes += sorted((SRC/"03_FC60").rglob("*.xlsx"))
    outcomes += [next((ROOT/"data/raw").rglob(g)) for g in ("Bladder Performance*.xlsx","*Small Hole*.xlsx")]
    return dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                pyarrow=pyarrow.__version__,yaml=yaml.__version__,snapshot_verified=len(files),
                settings={m:settings(m) for m in SPEC},
                inputs={str(p.relative_to(ROOT)):digest(p) for p in paths},
                label_hashes=[digest(p) for p in outcomes])


def run(dest: Path, prior: Path | None) -> None:
    """Generate immutable route predictions before joining outcomes."""
    if prior:
        frozen.verify(prior)
        assert digest(prior/"feedback.csv")==json.loads((prior/"feedback_lock.json").read_text(
            encoding="utf-8"))["feedback.csv"]
    record = manifest()
    dest.mkdir(exist_ok=False)
    B._write_json(dest/"inputs.json",record)
    if prior:
        assert digest(prior/"inputs.json")==digest(dest/"inputs.json")
    frozen.CACHE = CACHE
    r.bm.CACHE_DIR = CACHE
    for fold,m in enumerate(SPEC,1):
        frozen.CFG = record["settings"][m]
        assert m not in r.bm.NON_PINHOLE_EVENTS and m not in r.bm.PINHOLE_ISOLATED
        frozen.replay(m,fold,dest,prior)
        idx = pd.read_csv(dest/f"{m}_index.csv")
        assert idx.start_sec.max()<SPEC[m][1]*86400
        assert np.array_equal(idx.cycle_idx,np.arange(len(idx)))
    B._write_json(dest/"lock.json",{p.name:digest(p) for p in sorted(dest.iterdir())})
    frozen.verify(dest)
    LOG.info("Locked %s %s",dest.name,digest(dest/"lock.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--delayed-from")
    args = parser.parse_args()
    run(BASE/args.name, BASE/args.delayed_from if args.delayed_from else None)
