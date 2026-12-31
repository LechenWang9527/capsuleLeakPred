"""Compare saved decisions on the same tires. FAW and outcome data are review-only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(out: Path, reference: Path, data: Path, machines: list[str], epoch: str) -> None:
    """Match original event keys and audit changes without inferring negative labels."""
    zero = pd.Timestamp(epoch)
    old = pd.read_csv(reference / "pre_exhaust_ranks.csv")
    labels = pd.read_csv(reference / "matches.csv", parse_dates=["start", "faw_first"])
    if len(labels) != 8 or not labels.segments.eq(1).all():
        raise ValueError("Expected all eight unique matches")
    known = pd.read_csv(data.parents[1] / "labels_20261225_v3" / "ncm354.csv",
                        dtype={"barcode": str}, usecols=["machine", "barcode", "fc60_link"])
    details, summaries = [], []
    for m in machines:
        trace = pd.read_csv(out / f"{m}_predictions.csv")
        base = old[old.machine == m].copy().sort_values("start_s")
        with np.load(data / f"{m}.npz") as source:
            faw, bc, recipe = source["faw"], source["barcode"], source["recipe"]
        base["recipe_id"] = recipe[base.start_s]
        base["switch50"] = base.groupby(base.recipe_id.ne(base.recipe_id.shift()).cumsum()).cumcount() < 50
        base.loc[base.index[:50], "switch50"] = False
        base["next_s"] = base.start_s.shift(-1)
        base["at"] = zero + pd.to_timedelta(base.start_s, unit="s")
        reviewed = labels[labels.machine == m]
        base = base.merge(reviewed[["start", "order", "faw_first"]].rename(columns={"order":"target"}),
                          left_on="at", right_on="start", how="left", validate="1:1",
                          suffixes=("", "_label"))
        np.testing.assert_allclose(base.order, base.target, equal_nan=True)
        if base.order.count() != len(reviewed):
            raise ValueError(f"Unmatched target on {m}")
        trace = trace.merge(base[["start_s", "order", "rare", "alarm", "switch50", "at", "next_s"]]
                            .rename(columns={"alarm":"original", "rare":"high_temp"}),
                            on="start_s", how="left", validate="m:1")
        if trace.original.isna().any() or trace.duplicated(["arm", "start_s"]).any():
            raise ValueError(f"Bad comparison keys on {m}")
        trace["reported"] = zero + pd.to_timedelta(trace.alarm_s, unit="s")
        trace["lead_to_next_s"] = trace.next_s - trace.alarm_s
        trace["added"] = trace.alarm & ~trace.original
        trace["lost"] = ~trace.alarm & trace.original
        trace["faw"] = pd.NaT
        trace["fc60_link"] = False
        trace["faw_missing_s"] = np.nan
        family = set(known[(known.machine == m) & (known.fc60_link == "matched_fc60")].barcode)
        edges = np.flatnonzero((faw[:-1] == 0) & (faw[1:] == 1)) + 1
        focus = trace.alarm | trace.original | trace.order.notna() | trace.high_temp
        for start in trace.loc[focus, "start_s"].unique():
            rows = trace.start_s == start
            stop = int(np.searchsorted(base.start_s, start, side="right"))
            end = int(base.start_s.iloc[stop]) if stop < len(base) else len(bc)
            # Stop at the first barcode change, including the blank interval.
            changed = np.flatnonzero(bc[start:end] != bc[start])
            if len(changed):
                end = start + changed[0]
            onsets = edges[(edges >= start) & (edges < end)]
            if len(onsets):
                trace.loc[rows, "faw"] = zero + pd.Timedelta(seconds=int(onsets[0]))
            trace.loc[rows, "faw_missing_s"] = int(np.isnan(faw[start:end]).sum())
            trace.loc[rows, "fc60_link"] = str(int(bc[start])) in family
        trace["faw_minus_model_s"] = (trace.faw - trace.reported).dt.total_seconds()
        for arm, group in trace.groupby("arm"):
            if len(group) != len(base):
                raise ValueError(f"{m} {arm} inconsistent evaluation size")
            hit = group.alarm & group.order.notna()
            other = group.order.isna()
            summaries.append(dict(machine=m, arm=arm, evaluated=len(group),
                scorable=int(group.scorable.sum()), early_available=int(group.early_z.notna().sum()),
                alarms=int(group.alarm.sum()), first=int((hit & group.order.eq(1)).sum()),
                event=int(hit.any()), targets=int(hit.sum()), outside=int((group.alarm & other).sum()),
                old_fc60=int((group.alarm & other & group.fc60_link).sum()),
                new_outside=int((group.added & other).sum()), lost_outside=int((group.lost & other).sum()),
                switch50_alarms=int((group.switch50 & group.alarm).sum()),
                longest_alarm_run=int(group.alarm.groupby((~group.alarm).cumsum()).sum().max())))
        details.append(trace)
    all_rows = pd.concat(details, ignore_index=True)
    all_rows[all_rows.order.notna()].to_csv(out / "targets.csv", index=False, encoding="utf-8")
    a = all_rows[all_rows.arm == "A"]
    keys = pd.MultiIndex.from_frame(a.loc[a.high_temp | a.original, ["machine", "start_s"]])
    keep = pd.MultiIndex.from_frame(all_rows[["machine", "start_s"]]).isin(keys)
    any_alarm = all_rows.groupby(["machine", "start_s"]).alarm.transform("any")
    all_rows[keep | any_alarm].to_csv(out / "alarm_review.csv", index=False, encoding="utf-8")
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False, encoding="utf-8")
