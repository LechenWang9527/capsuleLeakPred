"""B04: run locked historical routes first, then a separate delayed-feedback diagnostic."""
import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import yaml

from prepare import B, CACHE, CFG, CONFIGS, CORE, HERE, LOG, ROOT, SNAP, digest, r

V5 = CONFIGS["h_timely_v5.yaml"]
SEG = r.bm.load_existing_seg_b_detector()
r.bm.CACHE_DIR = CACHE


def freeze_inputs(dest: Path) -> None:
    """Record versions and opaque file digests before opening any outcomes."""
    manifest = HERE.parent / "h0_snapshot_20261219/manifest.json"
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    assert all(digest(SNAP / k) == v for k, v in files.items())
    paths = [manifest, HERE / "settings.json", HERE / "prepare.py", Path(__file__),
             ROOT / "src/capsule_leak_pred/features/pressure_exhaust_v1.py",
             ROOT / "configs/pressure_exhaust_v1.yaml", ROOT / CFG["zip"],
             *[CACHE / f"{m}.npz" for m in CFG["machines"]]]
    for folder in (r.EXP_DIR, r.B03_V1_DIR, r.B02_DIR):
        paths.extend(sorted(folder.glob("*.py")))
    record = dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  pyarrow=pyarrow.__version__, yaml=yaml.__version__, snapshot_verified=len(files),
                  settings=CFG, inputs={str(f.relative_to(ROOT)):digest(f) for f in paths})
    labels = sorted((ROOT / "data/raw").glob("*/*FC60*.xlsx"))
    labels += sorted((ROOT / "data/raw/labels_20261225").glob("*Small Hole*.xlsx"))
    record["label_hashes"] = [digest(f) for f in labels]
    B._write_json(dest / "inputs.json", record)


def earliest_guard(temp: np.ndarray, anchor: int, floor: float) -> int:
    """Earliest second that passes the fixed physical gate, waiting to 20 for missing data."""
    window = CFG["guard_seconds"]
    base = temp[anchor-15:anchor-4]
    past = temp[anchor-60:anchor-29]
    if not np.isfinite(base).any():
        return window
    drop = np.nanmedian(past) - temp[anchor] if np.isfinite(past).any() else np.nan
    rises = temp[anchor:anchor+window+1] - np.nanmedian(base)
    allowed = r.ra.make_phys_allow_mask(rises, np.full_like(rises, drop),
                                        cool_guard=True, rise_floor_c=floor)
    hits = np.flatnonzero(np.isfinite(rises) & allowed)
    return int(hits[0]) if hits.size else window


def replay(m: str, fold: int, dest: Path, blind: Path | None) -> None:
    """Use the same chronological cycle keys across arms without label-based selection."""
    mc = dict(CFG, machine=m)
    b = r.bm.load_machine_bundle(mc, CORE)
    tel = b["tel"]
    sec = len(tel.temp)
    assert not np.any(tel.y)
    raw = np.load(CACHE / f"{m}.npz")
    mask = raw["temp"] == CFG["temp_check_c"]
    compare = B._clean_temperature(np.where(mask, np.nan, raw["temp"]), CORE)
    assert np.array_equal(compare, tel.temp, equal_nan=True) and np.isnan(tel.temp[mask]).all()
    index = pd.DataFrame(dict(machine=m,cycle_idx=tel.cycle_idx,start_sec=tel.starts,
                              day=tel.days,barcode=b["barcodes"],recipe=b["recipes"]))
    index["bad850"] = np.isin(b["barcodes"],[str(int(x)) for x in np.unique(
        raw["barcode"][mask]) if np.isfinite(x) and x>0])
    assert index.barcode.is_unique and np.all(np.diff(tel.starts)>0)
    index.to_csv(dest / f"{m}_index.csv",index=False)
    b["is_ref"] = np.zeros(len(index), dtype=bool)
    if blind is None:
        try:
            h0, thermal, summary = B.run_frozen_h0_on_telemetry(
                machine=m,fold_id=fold,tel=tel,fit_end_day=mc["fit_end_day"],
                cal_end_day=mc["cal_end_day"],epoch_iso=mc["epoch_iso"],core_cfg=CORE,
                transfer_cfg=CONFIGS["transfer_v4.yaml"],v5_cfg=V5)
        except RuntimeError as exc:
            if "H0 FPCA fit not applicable: fpca:insufficient_fit_temp_obs_rate_" not in str(exc):
                raise
            h0 = None
            summary = {"failure": str(exc), "A20": "not run by combined baseline"}
            LOG.warning("%s", exc)
        else:
            for name,df in [("H0",h0),("A20",thermal)]:
                df.to_csv(dest / f"{m}_{name}.csv",index=False)
        B._write_json(dest / f"{m}_baseline.json",summary)
    else:
        h0 = pd.read_csv(blind / f"{m}_S4b.csv")
        feedback = pd.read_csv(blind / "feedback.csv",dtype={"barcode":str})
        b["is_ref"] = ~np.isin(b["barcodes"],feedback.loc[feedback.machine==m,"barcode"])
    anon = f"RF2M{fold}_TGT"
    t,_ = r.split_telemetry_and_labels_v3(tel,anon,CORE)
    with r.bm.bind_exhaust_detector(SEG):
        fit,_,post,_ = B.partition_fit_and_post_fit(t.pressure,t.starts,t.days,mc["fit_end_day"],sec,CORE)
        fit,excluded = r.apply_fit_head_integrity_gate(fit,t.starts,t.pressure,SEG,CORE)
        cyc,ids,anchors,sm,vm,br = r.bm.score_cycles_with_fit(t,anon,fold,fit,post,CORE,V5)
        split = B.select_calibration_split(t.pressure,t.starts,t.days,ids,r._h0_matrix_max(sm,vm),
                                          mc["cal_end_day"],sec,CORE,V5["calibration"]["min_cal_rank_n"])
        assert split["cal_rank_sufficient"]
        mc["cal_end_day"] = split["cal_end_day_effective"]
        ev = split["eval_submask"]
        if h0 is not None:
            assert np.array_equal(ids[ev],h0.cycle_idx) and np.array_equal(t.starts[ids[ev]],h0.start_sec)
        info = dict(head_excluded=excluded,calibration=split["attempts"],fit_n=int(fit.sum()),
                    missing850=int(mask.sum()),overlap=int(index.bad850.sum()),arms={})
        for name,floor in CFG["frozen_arms"].items():
            out,stats,logs = r.run_unblindfolded_drift_shadow_30s(
                bundle=b,fold_id=fold,core_cfg=CORE,v5_cfg=V5,seg_b=SEG,
                post_cids=ids,post_anch=anchors,post_smat=sm,post_vmat=vm,post_bmat=br,
                cal_submask=split["cal_submask"],eval_submask=ev,cool_guard=True,
                rise_floor_c=floor,qc_delay_days=CFG["qc_lag_days"])
            assert not any(str(x["decision"]).startswith("error:") for x in logs)
            df = pd.DataFrame(out)
            df["start_sec"] = tel.starts[ids[ev]]
            df["anchor_sec"] = anchors[ev]
            df["anchor_reason"] = cyc.loc[ev,"anchor_reason"].to_numpy()
            df["alarm_rel_t0_s"] = df.first_tau
            for i in df.index[df.alarm]:
                wait = earliest_guard(tel.temp,int(df.at[i,"anchor_sec"]),floor)
                df.at[i,"alarm_rel_t0_s"] = max(wait,df.at[i,"first_tau"])
            assert np.array_equal(df.cycle_idx,ids[ev])
            df.to_csv(dest / f"{m}_{name}.csv",index=False)
            info["arms"][name] = dict(stats=stats,logs=logs)
        B._write_json(dest / f"{m}_audit.json",info)
        LOG.info("%s finished, %s evaluation cycles",m,ev.sum())


def verify(folder: Path) -> None:
    """Refuse to join labels to predictions with a mismatched digest."""
    hashes = json.loads((folder/"lock.json").read_text(encoding="utf-8"))
    assert all(digest(folder/name)==h for name,h in hashes.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name")
    parser.add_argument("--delayed-from")
    args = parser.parse_args()
    prior = HERE / args.delayed_from if args.delayed_from else None
    if prior:
        verify(prior)
    target = HERE / args.run_name
    target.mkdir(exist_ok=False)
    freeze_inputs(target)
    if prior:
        assert digest(target/"inputs.json")==digest(prior/"inputs.json")
    for i,machine in enumerate(CFG["machines"],1):
        replay(machine,i,target,prior)
    B._write_json(target/"lock.json",{f.name:digest(f) for f in target.iterdir()})
    verify(target)
    LOG.info("Verified locked outputs %s",target.name)
