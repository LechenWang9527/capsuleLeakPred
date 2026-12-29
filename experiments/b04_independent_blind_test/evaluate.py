"""Audit each denominator and each contiguous recipe segment after the B04 lock."""
import json
from pathlib import Path

import pandas as pd

from outcomes import reconcile
from replay import HERE, CFG, verify, LOG, digest


def rate(g: pd.DataFrame) -> dict:
    """Count once per tire. Only unflagged cycles form the reference denominator."""
    normal = g[~g.pin]
    scored = normal[normal.scorable]
    fa = int(scored.alarm.sum())
    return dict(n=len(g),covered=int(g.scorable.sum()),ref=len(normal),scored=len(scored),
                fa=fa,per1000=1000*fa/len(scored) if len(scored) else None,
                pin=int(g.pin.sum()),pin_alarm=int((g.pin & g.alarm).sum()))


def evaluate(blind: Path, delayed: Path) -> None:
    """Summarize blind and feedback diagnostics without imputing any failed baseline."""
    verify(delayed)
    feedback = reconcile(blind)
    assert feedback.to_csv(index=False)==(blind/"feedback.csv").read_bytes().decode("utf-8")
    summaries, segments, transitions, rows, paired = [], [], [], [], []
    for m in CFG["machines"]:
        idx = pd.read_csv(blind/f"{m}_index.csv",dtype={"barcode":str})
        win = pd.read_csv(HERE/f"{m}_windows.csv")
        idx["pin"] = idx.barcode.isin(feedback.barcode)
        idx["segment"] = idx.recipe.ne(idx.recipe.shift()).cumsum()
        idx["gap"] = idx.start_sec.diff()
        keys = ["cycle_idx","start_sec"]
        arms = {}
        for folder,names in [(blind,["S4b","S4a","H0","A20"]),(delayed,["S4b","S4a"])]:
            for name in names:
                path = folder/f"{m}_{name}.csv"
                if not path.exists():
                    assert folder==blind and name in ("H0","A20")
                    assert "failure" in json.loads((blind/f"{m}_baseline.json").read_text(encoding="utf-8"))
                    continue
                arm = name if folder==blind else "delay_"+name
                pred = pd.read_csv(path).drop(columns=["machine","day"],errors="ignore")
                df = idx.merge(pred,on=keys,validate="one_to_one")
                assert df[keys].equals(pred[keys]) and len(df)==len(idx)-df.cycle_idx.min()
                assert df.pin.sum()==idx.pin.sum() and not (df.alarm & ~df.scorable).any()
                if arms:
                    assert df[keys].equals(arms["S4b"][keys])
                w = win[win.route==("R2" if name.startswith("S") else "H0")]
                df = df.merge(w[["cycle_idx","bad_pre60_to_post30"]],validate="one_to_one")
                df["arm"] = arm
                df["alarm_time"] = pd.Timestamp(CFG["epoch_iso"])+pd.to_timedelta(
                    (df.anchor_sec+df.alarm_rel_t0_s).where(df.alarm),unit="s")
                assert df.alarm_time.notna().sum()==df.alarm.sum()
                df["reason"] = df.get("unscorable_reason",df.anchor_reason)
                df.loc[~df.scorable & df.reason.isna(),"reason"] = "no_score"
                df.loc[~df.scorable & df.bad_pre60_to_post30.eq(91),"reason"] = "missing_temperature_850"
                arms[arm] = df
                rows.append(df)
                tag = dict(machine=m,arm=arm)
                fa = df.alarm & ~df.pin
                summary = dict(**tag,**rate(df),max_run=int(fa.groupby((~fa).cumsum()).sum().max()),
                               warm_up=len(idx)-len(df),mode_counts=str(df["mode"].value_counts().to_dict())
                               if "mode" in df else str(df.fallback_used.value_counts().to_dict()),
                               unscored=str(df[~df.scorable].reason.value_counts().to_dict()))
                summaries.append(summary)
                for sid,g in df.groupby("segment"):
                    segments.append(dict(**tag,segment=sid,**rate(g)))
                for i in df.index:
                    kind = []
                    if i>0 and df.at[i,"segment"]!=df.at[i-1,"segment"]:
                        kind.append("switch")
                    if df.at[i,"gap"]>3600*CFG["event_gap_h"]:
                        kind.append("gap_proxy")
                    for k in kind:
                        n = CFG["switch_window"]
                        for side,g in [("pre",df.iloc[max(0,i-n):i]),("post",df.iloc[i:i+n])]:
                            transitions.append(dict(**tag,kind=k,side=side,at=df.at[i,"cycle_idx"],**rate(g)))
        if "H0" in arms:
            for name,d in arms.items():
                mask = arms["H0"].scorable & d.scorable & ~d.pin
                paired.append(dict(machine=m,arm=name,n=int(mask.sum()),fa=int(d[mask].alarm.sum()),
                                   h0_fa=int(arms["H0"][mask].alarm.sum())))
    for name,table in [("summary",summaries),("segments",segments),("transitions",transitions),
                       ("paired",paired),("cycles",pd.concat(rows,ignore_index=True))]:
        pd.DataFrame(table).to_csv(HERE/f"{name}.csv",index=False)
    LOG.info("summaries\n%s",pd.DataFrame(summaries).to_string(index=False))
    LOG.info("feedback SHA-256 %s",digest(blind/"feedback.csv"))


if __name__=="__main__":
    evaluate(HERE/"blind02",HERE/"delayed01")
