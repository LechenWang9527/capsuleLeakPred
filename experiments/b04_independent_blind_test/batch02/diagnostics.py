"""Measure the recorded physical support and check all anchor differences by cycle."""
import numpy as np
import pandas as pd

from prepare2 import CACHE, BASE, CORE, SPEC, B, LOG


def diagnose(folder: str = "results") -> None:
    """Use recorded samples only; keep diagnostic observations out of the replay."""
    dest = BASE/folder
    cycles = pd.read_csv(dest/"cycles.csv",low_memory=False)
    rows = []
    paired = []
    for m in SPEC:
        raw = np.load(CACHE/f"{m}.npz")
        temp = B._clean_temperature(raw["temp"],CORE)
        pressure = raw["pressure"]
        base = cycles[cycles.machine.eq(m)]
        h = base[base.arm.eq("H0")].set_index("cycle_idx")
        g = base[base.arm.eq("S4b")].set_index("cycle_idx")
        assert h.index.equals(g.index)
        same = g.scorable & h.scorable & g.anchor_sec.eq(h.anchor_sec)
        paired.append(dict(machine=m,both=int((g.scorable & h.scorable).sum()),
                           identical=int(same.sum()),h_only=int((h.scorable & ~g.scorable).sum()),
                           candidate_only=int((g.scorable & ~h.scorable).sum()),
                           neither=int((~h.scorable & ~g.scorable).sum())))
        for i,r in g.iterrows():
            a = r.anchor_sec
            s = int(r.start_sec)
            end = int(r.next_sec) if np.isfinite(r.next_sec) else len(temp)
            p = pressure[s:end]
            stats = dict(machine=m,cycle_idx=i,category=r.category,start_time=r.start_time,
                         seconds=end-s,pressure_missing=int(np.isnan(p).sum()),
                         pmax=float(np.nanmax(p)) if np.isfinite(p).any() else np.nan,
                         plast=p[-1],alarm=r.alarm,scorable=r.scorable,
                         h0_alarm=h.loc[i,"alarm"],h0_scorable=h.loc[i,"scorable"],
                         raw_crossing=r.raw_stat_alarm,margin=r.margin,rise20=r.rise20)
            if np.isfinite(a):
                k = int(a)
                assert s<=k and k+30<end
                before = temp[k-15:k-4]
                after = temp[k:k+31]
                stats.update(offset=k-s,missing91=int(np.isnan(temp[k-60:k+31]).sum()),
                             rise30=float(np.nanmax(after)-np.nanmedian(before))
                             if np.isfinite(before).any() and np.isfinite(after).any() else np.nan)
            rows.append(stats)
        LOG.info("%s paired %s",m,paired[-1])
    pd.DataFrame(rows).to_csv(dest/"diagnostics.csv",index=False)
    pd.DataFrame(paired).to_csv(dest/"alignment.csv",index=False)


if __name__=="__main__":
    diagnose()
