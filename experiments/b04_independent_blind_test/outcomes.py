"""Reconcile the two target machines only, after verifying locked predictions."""
import json
import zipfile
from pathlib import Path

import pandas as pd

from replay import CFG, HERE, ROOT, LOG, digest, verify
from capsule_leak_pred.data import raw_io as io


def reconcile(base: Path) -> pd.DataFrame:
    """Require same machine and barcode, then corroborate whole events by date and count."""
    verify(base)
    hashes = json.loads((base/"inputs.json").read_text(encoding="utf-8"))["label_hashes"]
    sources = sorted((ROOT/"data/raw").glob("*/*FC60*.xlsx"))
    holes = sorted((ROOT/"data/raw/labels_20261225").glob("*Small Hole*.xlsx"))
    assert len(holes)==1 and [digest(f) for f in sources+holes]==hashes
    start = pd.Timestamp(CFG["epoch_iso"])
    stop = start + pd.Timedelta(days=CFG["days"])
    idx = pd.concat([pd.read_csv(base/f"{m}_index.csv",dtype={"barcode":str})
                     for m in CFG["machines"]], ignore_index=True)
    assert idx.barcode.is_unique
    ids = set(idx.barcode)
    records, pins = [], []
    for f in sources+holes:
        with zipfile.ZipFile(f) as z:
            strings = io.parse_shared_strings(z)
            for sheet in io._workbook_sheet_paths(z):
                it = io._iter_worksheet_rows(z,sheet,strings)
                hdr = next(it)[1]
                if f in holes:
                    assert hdr[8]=="Date" and hdr[14]=="Cavity2"
                    for n,v in it:
                        m = v.get(14,"").strip()
                        if m in CFG["machines"] or v.get(5,"").strip() in CFG["machines"]:
                            date = pd.Timestamp("1899-12-30")+pd.Timedelta(days=float(v[8]))
                            if start <= date < stop:
                                assert m==v[5].strip() and v[10].strip()=="Small Hole" and v[4]=="60"
                                assert int(v[6])==int(v[12])
                                pins.append((m,date,int(v[6]),n))
                    continue
                assert [hdr[k] for k in (0,6,8,16)]==["BC","Cls.","Cav.","Curing Time"]
                for n,v in it:
                    m = v.get(8,"").strip()
                    bc = v.get(0,"").strip().zfill(10)
                    if m not in CFG["machines"] and bc not in ids:
                        continue
                    when = pd.Timestamp(v[16])
                    assert pd.notna(when)
                    if start <= when < stop or bc in ids:
                        assert v[5].strip()=="60" and start <= when < stop
                        records.append((m,bc,when,v[6].strip()))
    fc = pd.DataFrame(records,columns=["machine","barcode","curing","cls"])
    LOG.info("FC60 %s source rows, %s unique, pinhole ledger %s",len(fc),len(fc.drop_duplicates()),pins)
    fc = fc.drop_duplicates().sort_values(["machine","curing"])
    assert fc.barcode.is_unique
    fc = fc.merge(idx,how="left",validate="one_to_one",on=["machine","barcode"])
    assert fc.cycle_idx.notna().all() and fc.cls.eq("X/").all()
    fc["start_time"] = start+pd.to_timedelta(fc.start_sec,unit="s")
    fc["time_diff_s"] = (fc.curing-fc.start_time).dt.total_seconds()
    assert (fc.time_diff_s.abs()<120).all()
    fc["date"] = fc.curing.dt.normalize()
    fc["event"] = fc.groupby("machine").curing.diff().fillna(pd.Timedelta(days=1)).gt(
        pd.Timedelta(hours=CFG["event_gap_h"])).cumsum()
    for (m,date),g in fc.groupby(["machine","date"]):
        hits = [p for p in pins if p[:2]==(m,date)]
        assert g.event.nunique()==1 and len(hits)==1 and hits[0][2]==len(g)
    assert len(pins)==fc.event.nunique()
    fc["category"] = "pinhole"
    return fc


if __name__=="__main__":
    base = HERE/"blind02"
    results = reconcile(base)
    results.to_csv(base/"feedback.csv",index=False)
    LOG.info("feedback hash %s",digest(base/"feedback.csv"))
