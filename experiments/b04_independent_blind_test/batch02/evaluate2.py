"""Evaluate marked events on the same cycle inventory as the frozen replay."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from join2 import BASE, SPEC, LOG, digest, index_table, verify
from prepare2 import CFG, CORE, CACHE, B, r


def stats(g: pd.DataFrame) -> dict:
    """Report denominators per tire, with the full coverage obligation retained."""
    ref = g.category.eq("reference")
    scored = ref & g.scorable
    false = ref & g.alarm
    bad = g.category.eq("target")
    first = bad & g.first
    return dict(n=len(g),covered=int(g.scorable.sum()),ref=int(ref.sum()),scored=int(scored.sum()),
                fa=int(false.sum()),rate=1000*false.sum()/scored.sum() if scored.any() else np.nan,
                first=int(first.sum()),first_hit=int((first&g.alarm).sum()),tires=int(bad.sum()),
                tire_hit=int((bad&g.alarm).sum()),pending=int(g.category.eq("pending").sum()),
                longest=int(false.groupby((~false).cumsum()).sum().max()) if len(g) else 0)


def event_rows(g: pd.DataFrame) -> list[dict]:
    """Summarize in calendar order without reassigning a missed first tire."""
    out = []
    for key,e in g[g.category.eq("target")].groupby("event"):
        first = e.iloc[0]
        hits = e[e.alarm]
        hit = hits.iloc[0] if len(hits) else None
        out.append(dict(machine=first.machine,arm=first.arm,event=key,
                        factory=first.factory_alarm,start=first.curing,n=len(e),
                        scored=e.scorable.sum(),hits=len(hits),first=first.first and first.alarm,
                        hit_no=hit.tire_no if hit is not None else None,
                        first_alarm=hit.alarm_time if hit is not None else None,
                        rel=hit.alarm_rel_t0_s if hit is not None else None,
                        start_rel=first.alarm_rel_t0_s if first.first and first.alarm else None,
                        first_alarm_sec=first.actual_sec if first.first and first.alarm else None))
    return out


def add_features(idx: pd.DataFrame, pred: pd.DataFrame, m: str, arm: str,
                 temp: np.ndarray) -> pd.DataFrame:
    """Keep score/guard timing and the physical observations separate."""
    keys = ["cycle_idx","start_sec"]
    d = idx.merge(pred.drop(columns=["day","machine"],errors="ignore"),on=keys,validate="one_to_one")
    assert d[keys].equals(pred[keys]) and len(d)==len(idx)-d.cycle_idx.min()
    assert not (d.alarm & ~d.scorable).any()
    d["arm"] = arm
    d["actual_sec"] = (d.anchor_sec+d.alarm_rel_t0_s).where(d.alarm)
    if "alarm_time_s" in d:
        assert np.allclose(d.actual_sec,d.alarm_time_s,equal_nan=True)
    d["alarm_time"] = pd.Timestamp(SPEC[m][0])+pd.to_timedelta(d.actual_sec,unit="s")
    assert d.alarm_time.notna().equals(d.alarm)
    assert d.loc[d.alarm,"alarm_rel_t0_s"].between(0,30).all()
    assert not (d.actual_sec>=d.next_sec).any()
    d["reason"] = d.get("unscorable_reason",d.anchor_reason).where(~d.scorable,"").fillna("no_score")
    d["rise20"],d["cool_drop"] = r.bm.compute_cycle_phys_features(temp,d.anchor_sec.to_numpy())
    d["margin"] = d.max_score-d.threshold
    d["guard_block"] = d["raw_stat_alarm"] & ~d.alarm if "raw_stat_alarm" in d else False
    return d


def evaluate(blind: Path, delayed: Path | None, dest: Path) -> None:
    """Rebuild all summary tables from the immutable inputs and score ledgers."""
    verify(blind)
    lock = json.loads((blind/"feedback_lock.json").read_text(encoding="utf-8"))
    assert digest(blind/"lock.json")==lock["predictions"]
    assert digest(blind/"feedback.csv")==lock["feedback.csv"]
    fc = pd.read_csv(blind/"feedback.csv",dtype={"barcode":str},parse_dates=["curing"])
    if delayed:
        verify(delayed)
        assert digest(blind/"inputs.json")==digest(delayed/"inputs.json")
    idx = index_table(blind)
    idx = idx.merge(fc[["machine","barcode","curing","category","event","factory_alarm"]],
                    on=["machine","barcode"],how="left",validate="one_to_one")
    assert idx.category.notna().sum()==len(fc)
    idx["category"] = idx.category.fillna("reference")
    target = idx.category.eq("target")
    idx.loc[target,"tire_no"] = idx[target].groupby(["machine","event"]).cumcount()+1
    idx["first"] = idx.tire_no.eq(1)
    sums,events,segments,changes,pairs,cycles = [],[],[],[],[],[]
    for m in SPEC:
        machine = idx[idx.machine==m].copy()
        temp = B._clean_temperature(np.load(CACHE/f"{m}.npz")["temp"],CORE)
        arms = {}
        tasks = [(blind,name,name) for name in ["H0","A20","S4b","S4a"]]
        if delayed:
            tasks += [(delayed,name,"delay_"+name) for name in CFG["frozen_arms"]]
        for folder,name,arm in tasks:
            df = pd.read_csv(folder/f"{m}_{name}.csv")
            g = add_features(machine,df,m,arm,temp)
            tag = dict(machine=m,arm=arm)
            assert g.category.ne("reference").sum()==machine.category.ne("reference").sum()
            if arms:
                assert g.cycle_idx.equals(arms["H0"].cycle_idx)
            arms[arm] = g
            cycles.append(g)
            rows = event_rows(g)
            events.extend(rows)
            sums.append(dict(**tag,**stats(g),events=len(rows),event_hit=sum(e["hits"]>0 for e in rows),
                             warmup=len(machine)-len(g),guard_blocks=int(g.guard_block.sum()),
                             fallback=int(g.fallback_used.sum() if "fallback_used" in g
                                          else g["mode"].eq("machine_fallback").sum()),
                             reasons=str(g.loc[~g.scorable,"reason"].value_counts().to_dict())))
            h = arms["H0"]
            shared = g.scorable & h.scorable & g.category.eq("reference")
            for kind,mask in [("both",shared),("same_t0",shared&g.anchor_sec.eq(h.anchor_sec))]:
                pairs.append(dict(**tag,kind=kind,n=mask.sum(),h0=h[mask].alarm.sum(),
                                  fa=g[mask].alarm.sum()))
            for s,part in g.groupby("segment"):
                segments.append(dict(**tag,segment=s,coverage=part.scorable.mean(),**stats(part)))
            for kind,indices in [("switch",g.index[g.segment.diff().gt(0)]),
                                 ("gap_proxy",g.index[g.gap.gt(CFG["event_gap_h"]*3600)])]:
                for pos in indices:
                    n = CFG["switch_window"]
                    for side,part in [("pre",g.iloc[max(pos-n,0):pos]),("post",g.iloc[pos:pos+n])]:
                        changes.append(dict(**tag,kind=kind,at=int(g.at[pos,"cycle_idx"]),
                                            side=side,**stats(part)))
    dest.mkdir(exist_ok=False)
    for name,rows in [("summary",sums),("events",events),("segments",segments),
                      ("transitions",changes),("paired",pairs),("cycles",pd.concat(cycles,ignore_index=True))]:
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)
    LOG.info("Results\n%s",pd.DataFrame(sums).iloc[:,:19].to_string(index=False))


if __name__=="__main__":
    evaluate(BASE/"blind01",BASE/"delayed01",BASE/"results")
