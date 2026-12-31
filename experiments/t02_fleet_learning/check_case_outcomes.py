"""Match candidate barcodes and FAW transitions only after writing the frozen predictions."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

import build_lake_12m as bl
from features_t02 import exhaust_baseline
from read_case_curves import CFG, DATA, EPOCH, RUN

LOG = logging.getLogger("case_outcomes")


def local(sec: float | None) -> str:
    """Format an offset as a plant-local timestamp on the one-second grid."""
    if sec is None or not np.isfinite(sec):
        return ""
    return str(EPOCH + np.timedelta64(int(sec), "s"))


def find_segments(bc: np.ndarray, target: int) -> list[tuple[int, int]]:
    """Count disjoint runs independently. Endpoints are inclusive."""
    mask = bc == target
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [(int(a), int(b - 1)) for a, b in bounds]


def rising_edges(faw: np.ndarray) -> np.ndarray:
    """A reset-to-alarm transition needs two consecutive valid seconds."""
    return np.flatnonzero((faw[:-1] == 0) & (faw[1:] == 1)) + 1


def prior_levels(starts: np.ndarray, a: int, p: np.ndarray, temp: np.ndarray,
                 recipes: np.ndarray) -> dict:
    """Describe prior same-recipe readings, without assigning any normal labels."""
    detector = bl.bm.load_existing_seg_b_detector()
    history = []
    for j in range(int(np.searchsorted(starts, a)) - 1, -1, -1):
        if recipes[starts[j]] != recipes[a]:
            continue
        ok, t, _, _ = detector(p, starts[j], starts[j+1], len(p)-1, {})
        if ok and t + 20 < starts[j+1]:
            base = exhaust_baseline(temp, t)
            rise = np.max(temp[t:t+21]) - base
            if np.isfinite(base) and np.isfinite(rise):
                history.append((base, rise))
        if len(history) == 300:
            break
    if not history:
        return {"prior_n": 0}
    med, hi = np.round(np.percentile(history, [50, 95], axis=0), 2)
    return dict(prior_n=len(history), prior_base_median_c=med[0],
                prior_base_p95_c=hi[0], prior_rise20_p95_c=hi[1])


def main() -> None:
    """Keep the four known cases separate from additional alarms in the same period."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    out = parser.parse_args().run
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if record["model_sha256"] != RUN["model_sha256"] or record["sha256"] != CFG["sha256"]:
        raise ValueError("Predictions do not match this batch")
    preds = {m: pd.read_csv(out / f"{m}_predictions.csv").set_index("start_s")
             for m, status in record["results"].items() if "evaluation" in status}
    labels = pd.read_csv(DATA / "candidate_labels.csv", dtype={"barcode": str})
    if labels.duplicated(["machine", "barcode"]).any() or set(labels.machine) != set(RUN["case_machines"]):
        raise ValueError("Unexpected candidate keys")
    labels = labels[labels.machine.isin(record["results"])]
    historical = pd.read_csv(DATA.parents[1] / "fc60_20261221" / "labels.csv", dtype={"barcode": str})
    ncm = pd.read_csv(DATA.parents[1] / "labels_20261225_v3" / "ncm354.csv",
                      usecols=["machine", "barcode", "fc60_link", "source_row"], dtype={"barcode": str})
    ncm = ncm[ncm.fc60_link == "matched_fc60"]
    detector = bl.bm.load_existing_seg_b_detector()
    rows, alarms = [], []
    for m, group in labels.groupby("machine", sort=False):
        with np.load(DATA / f"{m}.npz") as f:
            bc, faw, p = f["barcode"], f["faw"], f["pressure"].astype(float)
            sensor = "leak_temp" if "leak_temp" in f.files else "pt100"
            temp = f[sensor].astype(float)
            recipes = f["recipe"]
        edges = rising_edges(faw)
        starts, _, _ = bl.b02_run.build_cycles_from_barcode(bc)
        cp_path = out / f"{m}_checkpoints.csv"
        checks = pd.read_csv(cp_path) if cp_path.exists() else None
        matched = set()
        previous_end = None
        for r in group.sort_values("order_in_group").itertuples():
            segments = find_segments(bc, int(r.barcode))
            row = dict(machine=m, order=r.order_in_group, source_row=r.source_row, sensor=sensor,
                       segments=len(segments), label_status=r.status, model="not_scored")
            rows.append(row)
            if len(segments) != 1:
                continue
            a, b = segments[0]
            matched.add(a)
            if previous_end is not None and a <= previous_end:
                raise ValueError(f"{m}: sequence conflicts with labels")
            gap = faw[previous_end + 1:a] if previous_end is not None else np.empty(0)
            previous_end = b
            hits = edges[(edges >= a) & (edges <= b)]
            if r.order_in_group == 1:
                prior = edges[(edges >= a - 6*3600) & (edges < a)]
                row.update(prior_levels(starts, a, p, temp, recipes))
                row["faw_prior_6h"] = ",".join(local(s) for s in prior)
            delay = (pd.Timestamp(local(a)) - pd.Timestamp(r.curing_local)).total_seconds()
            row.update(start=local(a), end=local(b), offset_s=int(delay), recipe=int(recipes[a]),
                       temp_valid_s=int(np.isfinite(temp[a:b+1]).sum()),
                       faw_first=local(hits[0]) if len(hits) else "", faw_edges=len(hits),
                       faw_on_s=int((faw[a:b+1] == 1).sum()), gap_faw_on_s=int((gap == 1).sum()),
                       faw_missing_s=int(np.isnan(faw[a:b+1]).sum() + np.isnan(gap).sum()))
            ok, anchor, _, _ = detector(p, a, None, b, {})
            if ok and anchor + 20 <= b:
                base = exhaust_baseline(temp, anchor)
                rise = float(np.max(temp[anchor:anchor+21]) - base)
                row.update(anchor=local(anchor), base_c=round(base, 2), rise20_c=round(rise, 2))
            if m in preds and a in preds[m].index:
                pred = preds[m].loc[a]
                row["model"] = "clear" if pred.scorable else "unscorable"
                if checks is not None and pred.scorable:
                    valid = checks[(checks.cycle_idx == pred.cycle_idx) & checks.eligible]
                    passed = valid[valid.physical]
                    row.update(eligible_n=len(valid), physical_n=len(passed),
                               eligible_max_rise_c=valid.rise.max(), eligible_max_excess_c=valid.excess.max(),
                               max_eligible_score=valid.score.max(), max_passing_score=passed.score.max(),
                               threshold=pred.threshold)
                    if bool((passed.score > pred.threshold).any()) != pred.alarm:
                        raise ValueError(f"{m} {a} inconsistent checkpoint trace")
                if pred.alarm:
                    when = pred.anchor_s + pred.first_tau_s
                    row.update(model="alarm", first_tau_s=pred.first_tau_s, model_time=local(when),
                               faw_minus_model_s=int(hits[0]-when) if len(hits) else None)
        if m in preds:
            for a, pred in preds[m].query("alarm").iterrows():
                idx = np.searchsorted(starts, a)
                stop = starts[idx+1] if idx+1 < len(starts) else len(bc)
                hits = edges[(edges >= a) & (edges < stop)]
                when = pred.anchor_s + pred.first_tau_s
                old = historical[(historical.machine == m) & (historical.barcode == str(int(bc[a])))]
                linked = ncm[(ncm.machine == m) & (ncm.barcode == str(int(bc[a])))]
                alarms.append(dict(machine=m, cycle_idx=pred.cycle_idx, candidate=a in matched,
                                   historical_fc60_rows=",".join(old.source_row.astype(str)),
                                   ncm_fc60_rows=",".join(linked.source_row.astype(str)),
                                   barcode_segments=len(find_segments(bc, int(bc[a]))),
                                   start=local(a), model_time=local(when),
                                   faw_first=local(hits[0]) if len(hits) else "",
                                   faw_minus_model_s=int(hits[0]-when) if len(hits) else None))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "matches.csv", encoding="utf-8", index=False)
    pd.DataFrame(alarms).to_csv(out / "alarm_review.csv", encoding="utf-8", index=False)
    copyfile(__file__, out / "check_case_outcomes.py")
    LOG.info("Unique %d, ambiguous %d, missing %d, model alarms %d",
             (frame.segments == 1).sum(), (frame.segments > 1).sum(),
             (frame.segments == 0).sum(), len(alarms))


if __name__ == "__main__":
    main()
