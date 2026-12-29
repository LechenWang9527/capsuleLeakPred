"""Count pressure anchors and check the time overlap of 850 C readings."""
import pandas as pd
import numpy as np
from replay import B, CFG, CORE, SEG, CACHE, HERE, LOG, r


def sensor_runs(machine: str, temp: np.ndarray) -> pd.DataFrame:
    """Keep exact abnormal time ranges with the two bordering observations."""
    mask = temp == CFG["temp_check_c"]
    boundaries = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    epoch = pd.Timestamp(CFG["epoch_iso"])
    return pd.DataFrame([
        dict(machine=machine,start=epoch+pd.Timedelta(seconds=int(s)),
             last=epoch+pd.Timedelta(seconds=int(e-1)),seconds=int(e-s),
             before_c=temp[s-1] if s else np.nan,
             after_c=temp[e] if e<len(temp) else np.nan)
        for s,e in boundaries
    ])


def audit(machine: str) -> None:
    """Compare original and SegB pressure detectors on identical early cycles."""
    t = r.bm.load_machine_bundle(dict(CFG,machine=machine),CORE)["tel"]
    raw = np.load(CACHE / f"{machine}.npz")
    bad = np.flatnonzero(raw["temp"] == CFG["temp_check_c"])
    runs = sensor_runs(machine,raw["temp"])
    assert runs.seconds.sum()==len(bad)
    runs.to_csv(HERE / f"{machine}_850.csv",index=False,float_format="%.1f")
    fit,_,_,_ = B.partition_fit_and_post_fit(t.pressure,t.starts,t.days,CFG["fit_end_day"],len(t.temp),CORE)
    LOG.info("%s missing seconds during fit span %d, old search %s", machine,
             np.isnan(t.temp[:CFG["fit_end_day"]*86400]).sum(),CORE["timing"]["cross_max_s"])
    rows = []
    for i,s in enumerate(t.starts):
        nxt = int(t.starts[i+1]) if i+1<len(t.starts) else None
        for name,detect in [("H0",B._detect_causal_exhaust_anchor),("R2",SEG)]:
            valid,a,_,reason = detect(t.pressure,int(s),nxt,len(t.pressure)-1,CORE)
            rows.append(dict(machine=machine,cycle_idx=i,fit=fit[i],route=name,valid=valid,
                             reason=reason,offset=(a-s if valid else None),
                             bad_pre60_to_post30=(int(((bad>=a-60)&(bad<=a+30)).sum()) if valid else None)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"{machine}_windows.csv",index=False)
    for key,g in df.groupby("route"):
        f = g[g.fit]
        LOG.info("%s %s fit %s, median offset %s, beyond old search %s, total overlap %s",
                 machine,key,f.reason.value_counts().to_dict(),f.offset.median(),
                 (f.offset>CORE["timing"]["cross_max_s"]).sum(),g.bad_pre60_to_post30.sum())


if __name__ == "__main__":
    for m in CFG["machines"]:
        audit(m)
