"""Post-hoc PT100 diagnostic, separate from frozen predictions and their thresholds."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import build_lake_12m as bl
from features_t02 import exhaust_baseline
from read_case_curves import DATA, EPOCH, RUN

LOG = logging.getLogger("pt100_history")


def past_ranks(values: np.ndarray, recipes: np.ndarray, window: int = 300) -> np.ndarray:
    """Return upper-tail ranks including ties, before appending the current tire."""
    buffers = defaultdict(lambda: deque(maxlen=window))
    ranks = np.full((len(values), 2), np.nan)
    for i, (value, recipe) in enumerate(zip(values, recipes)):
        if not np.isfinite(value) or not np.isfinite(recipe) or recipe <= 0:
            continue
        past = buffers[recipe]
        ranks[i] = len(past), (1 + sum(v >= value for v in past)) / (1 + len(past))
        past.append(value)
    return ranks


def audit(machine: str, out: Path) -> pd.DataFrame:
    """Use prior same-recipe readings, including the history before evaluation."""
    pred = pd.read_csv(out / f"{machine}_predictions.csv")
    with np.load(DATA / f"{machine}.npz") as f:
        starts, _, _ = bl.b02_run.build_cycles_from_barcode(f["barcode"])
        p, t = f["pressure"].astype(float), f["pt100"].astype(float)
        recipes = f["recipe"][starts]
    detect = bl.bm.load_existing_seg_b_detector()
    anchors = np.full(len(starts), np.nan)
    base = np.full(len(starts), np.nan)
    for i, a in enumerate(starts):
        stop = starts[i+1] if i+1 < len(starts) else len(p)
        ok, anchor, _, _ = detect(p, a, stop, len(p)-1, {})
        if ok and anchor >= a + 15:
            anchors[i] = anchor
            base[i] = exhaust_baseline(t, anchor)
    ids = pred.cycle_idx.to_numpy()
    np.testing.assert_array_equal(starts[ids], pred.start_s)
    np.testing.assert_array_equal(anchors[ids], pred.anchor_s)
    ranks = past_ranks(base, recipes)
    pred["base_c"] = base[ids]
    pred["recipe_id"] = recipes[ids]
    pred["prior_n"], pred["upper_rank"] = ranks[ids].T
    pred["available"] = pred.prior_n >= np.ceil(1 / RUN["alpha"]) - 1
    pred["rare"] = pred.available & (pred.upper_rank <= RUN["alpha"])
    pred["machine"] = machine
    return pred


def main() -> None:
    """Compare each candidate against the other cycles without choosing a temperature cutoff."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    out = parser.parse_args().run
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if record["sensor"] != "pt100" or record["model_sha256"] != RUN["model_sha256"]:
        raise ValueError("Expected the separate PT100 replay")
    frame = pd.concat([audit(m, out) for m in record["results"]], ignore_index=True)
    frame["start"] = pd.Timestamp(EPOCH) + pd.to_timedelta(frame.start_s, unit="s")
    labels = pd.read_csv(out / "matches.csv", parse_dates=["start"])
    frame = frame.merge(labels[["machine", "start", "order"]], on=["machine", "start"],
                        how="left", validate="1:1")
    if frame.order.count() != len(labels):
        raise ValueError("Missing candidate")
    rows = []
    for m, x in frame.groupby("machine"):
        first = x[x.order == 1].iloc[0]
        other = x[x.order.isna()]
        same = other[other.recipe_id == first.recipe_id]
        row = dict(machine=m, eval_n=len(x), available=int(x.available.sum()),
                   first_c=round(first.base_c, 2), same_recipe_other=len(same),
                   other_max_c=round(same.base_c.max(), 2),
                   at_least_as_hot=int((same.base_c >= first.base_c).sum()),
                   first_prior_n=int(first.prior_n), first_upper_rank=round(first.upper_rank, 6),
                   first_rare=bool(first.rare), case_rare=int(x[x.order.notna()].rare.sum()),
                   other_rare=int(other.rare.sum()), extra_other=int((other.rare & ~other.alarm).sum()))
        LOG.info("%s", row)
        rows.append(row)
    frame.to_csv(out / "pre_exhaust_ranks.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "pre_exhaust_summary.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
