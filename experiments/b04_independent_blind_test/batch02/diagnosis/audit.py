"""Post-lock diagnosis. No policy fitting, threshold search or changes to blind outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from extract import BASE, HERE, OUT, BLIND, B, CACHE, CORE, CFG, SPEC, LOG, cohort, digest, frozen, r

METRICS = ["rise20","rise29","rise30","rise45","rise60","temp_base","temp_start",
           "high_err","high_mae","high_valve","ramp_err","ramp_mae","ramp_valve",
           "late_err","late_mae","late_valve","dt_exhaust","temp_changes30"]


def block(values: np.ndarray, at: np.ndarray, start: int, end: int) -> np.ndarray:
    """Extract a half-open fixed grid, indexed by relative second."""
    return values[at[:,None]+np.arange(start,end)].astype(float)


def case_table(m: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Measure identical windows on every scorable tire with a common time origin."""
    data = np.load(CACHE/f"{m}.npz")
    extra = np.load(OUT/f"{m}_extra.npz")
    temp = B._clean_temperature(data["temp"],CORE)
    p,v,sp = data["pressure"],data["valve"],extra["setpoint"]
    g = frame[frame.machine==m].reset_index(drop=True)
    trace = np.load(OUT/f"{m}_scores.npz")
    scores = trace["score"]
    assert np.array_equal(g.scorable,np.isfinite(scores).any(axis=1))
    assert np.allclose(pd.DataFrame(scores).max(axis=1),g.max_score,equal_nan=True)
    d = g.loc[g.scorable].copy()
    scores = scores[d.index]
    st = d.start_sec.to_numpy(dtype=int)
    a = d.anchor_sec.to_numpy(dtype=int)
    nxt = d.next_sec.fillna(len(temp)).to_numpy(dtype=int)
    assert np.all(a>=st+60) and np.all(a+30<nxt)
    before = block(temp,a,-15,-4)
    base = np.nanmedian(before,axis=1)
    d["temp_base"] = base
    d["temp_start"] = temp[st]
    rise = block(np.r_[temp,np.full(61,np.nan)],a,0,61)-base[:,None]
    rise[a[:,None]+np.arange(61)>=nxt[:,None]] = np.nan
    d["dt_exhaust"] = a-st
    d["temp_changes30"] = (np.diff(rise[:,:31],axis=1)!=0).sum(axis=1)
    for z in (20,29,30,45,60):
        valid = np.isfinite(rise[:,:z+1]).all(axis=1)
        d[f"complete{z}"] = valid
        value = np.nanmax(rise[:,:z+1],axis=1)
        if z==20:
            assert np.allclose(value,d.rise20,equal_nan=True)
        else:
            d[f"rise{z}"] = np.where(valid,value,np.nan)
    d["temp_tau30"] = rise[:,30]
    d["first_rise"] = np.where((rise>=2.5).any(axis=1),(rise>=2.5).argmax(axis=1),np.nan)
    d["score_tau29"] = scores[:,29]
    d["score_tau30"] = scores[:,30]
    hits = scores>d.threshold.to_numpy()[:,None]
    d["first_raw"] = np.where(hits.any(axis=1),hits.argmax(axis=1),np.nan)
    assert np.array_equal(hits.any(axis=1),d.raw_stat_alarm.astype(bool))
    d["branch29"] = trace["branch"][d.index,29]
    for span in (20,29,30):
        allowed = r.ra.make_phys_allow_mask(d[f"rise{span}"].to_numpy(),d.cool_drop.to_numpy(),
                                             cool_guard=True,rise_floor_c=CFG["frozen_arms"]["S4b"])
        d[f"gate{span}"] = hits.any(axis=1)&allowed
        if span!=20:
            d.loc[~d[f"complete{span}"],f"gate{span}"] = d.loc[~d[f"complete{span}"],"alarm"]
    assert d.gate20.equals(d.alarm)
    faw = data["faw"]
    d["faw_seen"] = [bool(faw[s:e].any()) for s,e in zip(st,nxt)]
    dm = extra["dm_delta"]
    d["dm_max"] = [np.nanmax(dm[s:e+1]) for s,e in zip(st,a+30)]
    # Central setpoint plateaus and ramp; reject cross-cycle or missing records.
    for key,origin,lo,hi in [("high",st,120,280),("ramp",st,350,550),("late",a,-80,-20)]:
        rows = (origin+lo>=st)&(origin+hi<=a)
        offsets = origin[:,None]+np.arange(lo,hi)
        rows &= offsets[:,-1]<len(p)
        ix = offsets.clip(0,len(p)-1)
        target = sp[ix]
        err = p[ix]-target
        valid = rows & np.isfinite(err).all(axis=1)&np.isfinite(v[ix]).all(axis=1)
        if key!="ramp":
            level = 16.5 if key=="high" else 12.0
            valid &= (np.abs(target-level)<0.05).all(axis=1)
        for name,values in [("err",err),("mae",np.abs(err)),("valve",v[ix]),("sp",target)]:
            d[f"{key}_{name}"] = np.where(valid,values.mean(axis=1),np.nan)
    return d.reset_index(drop=True)


def compare(d: pd.DataFrame, n: int) -> pd.DataFrame:
    """Retrospectively compare to prior same-machine same-recipe references only."""
    out = []
    for row in d[d.category!="reference"].itertuples():
        refs = d[(d.recipe==row.recipe)&(d.category=="reference")&(d.cycle_idx<row.cycle_idx)].tail(n)
        assert len(refs)>0 and refs.start_sec.max()<row.start_sec
        for name in METRICS:
            x = refs[name].dropna()
            val = getattr(row,name)
            out.append(dict(machine=row.machine,cycle_idx=row.cycle_idx,category=row.category,
                            event=row.event,tire_no=row.tire_no,metric=name,obs=val,n=len(x),
                            p05=x.quantile(.05),p50=x.median(),p95=x.quantile(.95),
                            ge=(x>=val).sum() if np.isfinite(val) else None,
                            le=(x<=val).sum() if np.isfinite(val) else None))
    return pd.DataFrame(out)


def counts(d: pd.DataFrame) -> pd.DataFrame:
    """Local fixed-score attribution only. Do not feed decisions back to the model."""
    rows = []
    for name,group in d.groupby("machine"):
        ref = group.category.eq("reference")
        leak = group.category.eq("target")
        for flag in ("alarm","raw_stat_alarm","gate29","gate30"):
            al = group[flag].astype(bool)
            rows.append(dict(machine=name,condition=flag,refs=ref.sum(),fa=(ref&al).sum(),
                             per_mille=1000*(ref&al).sum()/ref.sum(),target=leak.sum(),
                             hits=(leak&al).sum(),first_hits=(leak&al&group["first"]).sum(),
                             events=group.loc[leak&al,"event"].nunique()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    frozen.verify(BLIND)
    frame = cohort()
    all_rows = pd.concat([case_table(m,frame) for m in SPEC],ignore_index=True)
    keys = ["machine","cycle_idx","category","event","tire_no","first","recipe","segment",
            "start_time","anchor_sec","alarm","threshold","max_score","margin","raw_stat_alarm",
            "first_raw","gate20","gate29","gate30","first_rise","branch29","score_tau29",
            "score_tau30","complete20","complete30","complete60","temp_tau30","faw_seen","dm_max"]
    all_rows[keys+METRICS].to_csv(OUT/"measures.csv",index=False)
    for n in (50,200):
        compare(all_rows,n).to_csv(OUT/f"controls{n}.csv",index=False)
    summary = counts(all_rows)
    summary.to_csv(OUT/"gate_attribution.csv",index=False)
    LOG.info("\n%s",summary.to_string(index=False))
