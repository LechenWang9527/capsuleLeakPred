"""Verify the second archive and build timestamp-checked telemetry without FC60."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from prepare import B, CFG, CORE, ROOT, LOG, digest, r

SPEC = json.loads((BASE/"settings2.json").read_text(encoding="utf-8"))
SRC = ROOT/"data/interim/b04_intake_20261228_02"
ZIP = SRC/"01_Curves2.zip"
CACHE = BASE/"inputs"
r.bm.CACHE_DIR = CACHE


class CheckedStream(io.RawIOBase):
    """Hash the actual bytes parsed by Arrow."""

    def __init__(self, fp: io.BufferedIOBase):
        self.fp = fp
        self.sha = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, buf: bytearray) -> int:
        part = self.fp.read(len(buf))
        self.sha.update(part)
        buf[:len(part)] = part
        return len(part)


def read_machine(m: str, z: zipfile.ZipFile, hashes: dict) -> None:
    """Check uniqueness, timestamp continuity and quality on each independent channel."""
    start, days = SPEC[m]
    tags = {f"{m}_CU_{suffix}":key for suffix,key in
            {**B.H0_TAG_SUFFIXES,**B.DIAG_TAG_SUFFIXES}.items()}
    fields = ["Workcenter","Tag","TimeStamp","QualityState","Value"]
    n = days*86400
    epoch = int(pd.Timestamp(start).value//10**9)
    data = {key:np.empty(n,dtype=dt) for key,dt in
            dict(temp="f4",pressure="f4",valve="f4",barcode="f8",recipe="i4",faw="i1").items()}
    pos = dict.fromkeys(tags.values(),0)
    audit = []
    for name in sorted(s for s in hashes if s.startswith(m+"/")):
        counts = {key:[0,0,0] for key in pos}
        with z.open(name) as fp:
            stream = CheckedStream(fp)
            reader = csv.open_csv(io.BufferedReader(stream,1<<20),
                read_options=csv.ReadOptions(skip_rows=1,block_size=16<<20),
                convert_options=csv.ConvertOptions(include_columns=fields,
                    column_types={f:pa.string() for f in fields}))
            for block in reader:
                wc,col,ts,qual,val = block.columns
                assert wc.unique().to_pylist()==[m]
                for tag in col.unique().to_pylist():
                    k = tags[tag]
                    mask = pc.equal(col,tag)
                    t = pc.strptime(pc.utf8_slice_codeunits(pc.filter(ts,mask),0,19),
                                    format="%m/%d/%Y %H:%M:%S",unit="s").cast(pa.int64()).to_numpy()
                    a,b = pos[k],pos[k]+len(t)
                    assert t[0]==epoch+a and (np.diff(t)==1).all() and b<=n,(name,k,a,b)
                    pos[k] = b
                    good = pc.equal(pc.filter(qual,mask),"Good")
                    v = pc.filter(val,mask)
                    empty = pc.equal(v,"")
                    counts[k][0] += len(t)
                    counts[k][1] += len(t)-pc.sum(good).as_py()
                    counts[k][2] += pc.sum(empty).as_py()
                    if k not in data:
                        continue
                    ok = pc.and_(good,pc.invert(empty))
                    if k=="recipe":
                        x = pc.cast(pc.if_else(ok,v,"0"),pa.int32())
                    elif k=="faw":
                        x = pc.and_(ok,pc.is_in(v,value_set=pa.array(["1","True","true","1.0"])))
                    else:
                        x = pc.cast(pc.if_else(ok,v,None),pa.float64() if k=="barcode" else pa.float32())
                    data[k][a:b] = x.to_numpy(zero_copy_only=False)
            assert stream.sha.hexdigest()==hashes[name]
        assert len(set(pos.values()))==1
        audit.append(counts)
        LOG.info("%s complete %s/%s seconds",m,pos["barcode"],n)
    assert set(pos.values())=={n} and len(audit)==4 and len(pos)==10
    np.savez(CACHE/f"{m}.npz",**data)
    B._write_json(CACHE/f"{m}.json",dict(counts_rows_non_good_empty=audit,
        temp850=int((data["temp"]==CFG["temp_check_c"]).sum()),seconds=n))


if __name__=="__main__":
    CACHE.mkdir(exist_ok=False)
    lines=(SRC/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    hashes={name:h for h,name in (line.split(maxsplit=1) for line in lines)}
    assert len(hashes)==len(lines)==14
    with zipfile.ZipFile(ZIP) as z:
        names=[x.filename for x in z.infolist() if not x.is_dir()]
        assert len(names)==8 and set(names)=={x for x in hashes if x.endswith(".csv")}
        for name,h in hashes.items():
            if name not in names:
                assert (SRC/name).resolve().is_relative_to(SRC) and digest(SRC/name)==h
        for machine in SPEC:
            read_machine(machine,z,hashes)
    B._write_json(CACHE/"verified.json",{p.name:digest(p) for p in CACHE.iterdir()})
    LOG.info("14/14 verified")
