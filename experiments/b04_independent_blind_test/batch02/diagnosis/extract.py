"""Reconstruct frozen score traces and retain the recorded pressure setpoint for diagnosis."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run2 import BASE, ROOT, SPEC, LOG, digest, frozen, r, B, CACHE
from prepare2 import ZIP, CORE, CFG

BLIND = BASE/"blind01"
REC = json.loads((BLIND/"inputs.json").read_text(encoding="utf-8"))
OUT = HERE/"evidence"


def cohort() -> pd.DataFrame:
    """Restrict to the frozen primary arm, keeping the pending row separate."""
    return pd.read_csv(BASE/"primary/cycles.csv",low_memory=False).query(
        'arm=="S4b"').reset_index(drop=True)


def extract(m: str, fold: int) -> None:
    """Reproduce score and branch at each second on the original split."""
    mc = dict(REC["settings"][m],machine=m)
    cache = CACHE/f"{m}.npz"
    assert digest(cache)==REC["inputs"][str(cache.relative_to(ROOT))]
    orig = pd.read_csv(BLIND/f"{m}_S4b.csv")
    r.bm.CACHE_DIR = CACHE
    b = r.bm.load_machine_bundle(mc,CORE)
    anon = f"RF2M{fold}_TGT"
    t,_ = r.split_telemetry_and_labels_v3(b["tel"],anon,CORE)
    seg = frozen.SEG
    with r.bm.bind_exhaust_detector(seg):
        fit,_,post,_ = B.partition_fit_and_post_fit(t.pressure,t.starts,t.days,
                                                     mc["fit_end_day"],len(t.temp),CORE)
        fit,_ = r.apply_fit_head_integrity_gate(fit,t.starts,t.pressure,seg,CORE)
        _,ids,anchors,sm,vm,br = r.bm.score_cycles_with_fit(t,anon,fold,fit,post,CORE,frozen.V5)
    ev = np.isin(ids,orig.cycle_idx)
    assert np.array_equal(ids[ev],orig.cycle_idx)
    assert np.allclose(anchors[ev],orig.anchor_sec,equal_nan=True)
    score = np.where(vm[ev],sm[ev],np.nan)
    assert np.allclose(pd.DataFrame(score).max(axis=1),orig.max_score,equal_nan=True)
    assert np.array_equal((score>orig.threshold.to_numpy()[:,None]).any(axis=1),orig.raw_stat_alarm)
    np.savez(OUT/f"{m}_scores.npz",score=score,branch=np.asarray(br[ev],dtype=str))
    LOG.info("%s scores verified %s",m,score.shape)


def process(m: str) -> None:
    """Read archived channels, checking all copies used to align extra tags."""
    mc = REC["settings"][m]
    paths = [f"{m}/{m}_10tags_{s}.csv" for s in mc["parts"]]
    ch,diag,_ = B.read_machine_channels_from_zip(ZIP,m,paths,mc["days"]*86400)
    raw = np.load(CACHE/f"{m}.npz")
    for name in ("barcode","temp","pressure","valve"):
        assert np.array_equal(ch[name],raw[name],equal_nan=True)
    np.savez(OUT/f"{m}_extra.npz",**{k:diag[k] for k in ("setpoint","dm_delta","dm_minmax","dm_avg")})
    LOG.info("%s channels verified",m)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    assert not list(OUT.glob("*.npz"))
    frozen.verify(BLIND)
    assert digest(ZIP)==REC["inputs"][str(ZIP.relative_to(ROOT))]
    for fold,m in enumerate(SPEC,1):
        extract(m,fold)
    for m in SPEC:
        process(m)
