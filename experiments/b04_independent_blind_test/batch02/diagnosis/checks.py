"""Audit cadence, initialization-only thermal context and failed cases independently."""
import json
import numpy as np
import pandas as pd

from extract import BASE, BLIND, CACHE, B, LOG, CORE, CFG, SPEC, OUT, frozen, r, REC, digest


def initial(m: str, fold: int) -> dict:
    """Measure background conditions before the evaluation period with no FC60 filter."""
    r.bm.CACHE_DIR = CACHE
    mc = dict(REC["settings"][m],machine=m)
    tel = r.bm.load_machine_bundle(mc,CORE)["tel"]
    anon = f"RF2M{fold}_TGT"
    t,_ = r.split_telemetry_and_labels_v3(tel,anon,CORE)
    with r.bm.bind_exhaust_detector(frozen.SEG):
        fit,_,post,_ = B.partition_fit_and_post_fit(t.pressure,t.starts,t.days,
                                                     mc["fit_end_day"],len(t.temp),CORE)
        fit,_ = r.apply_fit_head_integrity_gate(fit,t.starts,t.pressure,frozen.SEG,CORE)
        ref = r.bm.fit_transfer_reference_v3(t,fit,CORE,state_key=anon)
        ds = r.bm.build_transfer_input_v3(t,ref,CORE,state_key=anon,cycle_mask=fit,
                                        split_role="fit",fold_id=fold,include_observations=False)
        anchors = ds.cycles.anchor_sec.dropna().to_numpy(dtype=int)
    rows = []
    for a in anchors:
        win = t.temp[a-15:a+31]
        if len(win)==46 and np.isfinite(win).all():
            rows.append(np.max(win[15:])-np.median(win[:11]))
    s = np.array(rows)
    return dict(machine=m,fit_tires=int(fit.sum()),complete=len(s),
                above_floor=int((s>=CFG["frozen_arms"]["S4b"]).sum()),median=float(np.median(s)),
                p95=float(np.quantile(s,.95)))


def cadence(m: str) -> list[dict]:
    """Count changes between consecutive finite raw readings, splitting at data gaps."""
    out = []
    raw = np.load(CACHE/f"{m}.npz")
    for k in ["temp","pressure","valve"]:
        a = raw[k]
        changes = np.flatnonzero(np.isfinite(a[1:]) & np.isfinite(a[:-1]) & (a[1:]!=a[:-1]))+1
        invalid = np.cumsum(~np.isfinite(a))
        gaps = np.diff(changes)[np.diff(invalid[changes])==0]
        out.append(dict(machine=m,signal=k,n=len(gaps),median=np.median(gaps),
                        one=int((gaps==1).sum()),ten=int((gaps==10).sum()),
                        multiples_of_ten=int((gaps%10==0).sum())))
    return out


def verify_tables() -> None:
    """Reconcile independent counts, complete cohorts and unchanged pre-decision scores."""
    frozen.verify(BLIND)
    d = pd.read_csv(OUT/"measures.csv")
    s = pd.read_csv(BASE/"results/summary.csv").query('arm=="S4b"')
    g = pd.read_csv(OUT/"gate_attribution.csv").query('condition=="alarm"')
    for m in SPEC:
        x,y = s[s.machine==m].iloc[0],g[g.machine==m].iloc[0]
        assert (x.scored,x.fa,x.tire_hit,x.first_hit)==(y.refs,y.fa,y.hits,y.first_hits)
        q = d[d.machine==m]
        assert q.complete60.all() and q.complete20.all() and q.complete30.all()
        assert q.score_tau30.isna().all()
        assert q.gate20.equals(q.alarm)
    t = d.query("category=='target' and not alarm")
    assert len(t)==14 and t.raw_stat_alarm.sum()==2 and (t.rise20<=.21).all()
    assert set(t.loc[t.raw_stat_alarm,"cycle_idx"])=={1895,1896}
    assert len(d.query("category=='pending'"))==1
    for n in (50,200):
        c=pd.read_csv(OUT/f"controls{n}.csv")
        assert (c[c.metric=="rise30"].n==n).all()
    LOG.info("Frozen results and diagnostic denominators verified")


if __name__=="__main__":
    verify_tables()
    df = pd.DataFrame([initial(m,i) for i,m in enumerate(SPEC,1)])
    df.to_csv(OUT/"initial.csv",index=False)
    intervals = pd.DataFrame([row for m in SPEC for row in cadence(m)])
    intervals.to_csv(OUT/"cadence.csv",index=False)
    LOG.info("Initial background\n%s\nCadence\n%s",df.to_string(index=False),intervals.to_string(index=False))
