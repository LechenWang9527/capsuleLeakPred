"""Open only hashed outcomes after locking both machines' first predictions."""
import json
from pathlib import Path

import pandas as pd

from prepare2 import BASE, SPEC, ROOT, LOG, B, digest
from replay import verify


def index_table(folder: Path) -> pd.DataFrame:
    """Keep the full inventory, including warm-up and excluded cycles."""
    tables = []
    for m,(date,_) in SPEC.items():
        df = pd.read_csv(folder/f"{m}_index.csv",dtype={"barcode":str,"recipe":str})
        assert df.machine.eq(m).all() and df.barcode.is_unique and df.barcode.notna().all()
        df["start_time"] = pd.Timestamp(date)+pd.to_timedelta(df.start_sec,unit="s")
        df["segment"] = df.recipe.fillna("").ne(df.recipe.fillna("").shift()).cumsum()
        df["gap"] = df.start_sec.diff()
        df["next_sec"] = df.start_sec.shift(-1)
        tables.append(df)
    return pd.concat(tables,ignore_index=True)


def join(blind: Path) -> None:
    """Stop on incomplete linkage before producing reference eligibility."""
    verify(blind)
    from labels2 import reconcile, sources
    record = json.loads((blind/"inputs.json").read_text(encoding="utf-8"))
    assert all(digest(f) in record["label_hashes"] for f in sources(ROOT))
    idx = index_table(blind)
    fc = reconcile(ROOT,idx)
    assert not fc.duplicated(["machine","barcode"]).any()
    keys = ["machine","barcode"]
    audit = fc.merge(idx[keys+["cycle_idx","start_time"]],on=keys,how="left",
                     validate="one_to_one",suffixes=("","_index"))
    assert len(fc)==20 and audit.cycle_idx.notna().all()
    assert fc.category.isin(["target","pending","pinhole","other"]).all()
    assert fc.time_diff_s.abs().max()<=3600
    assert fc.loc[fc.category=="target","event"].notna().all()
    LOG.info("matched %s, max time difference %.0f seconds\n%s",len(fc),
             fc.time_diff_s.abs().max(),fc.groupby(["machine","category"]).size())
    fc.to_csv(blind/"feedback.csv",index=False,mode="x")
    B._write_json(blind/"feedback_lock.json",{"feedback.csv":digest(blind/"feedback.csv"),
        "labels2.py":digest(BASE/"labels2.py"),"join2.py":digest(Path(__file__)),
        "predictions":digest(blind/"lock.json")})


if __name__=="__main__":
    join(BASE/"blind01")
