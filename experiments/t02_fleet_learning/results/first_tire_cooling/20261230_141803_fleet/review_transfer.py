"""Read-only analysis of a completed R04 run. No changes to decisions or thresholds."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


def missed_first(frame: pd.DataFrame) -> pd.DataFrame:
    """Show where each missed first ranks among same-recipe references after prediction."""
    rows = []
    for _, r in frame[frame["first"] & ~frame.A_alarm].iterrows():
        ref = frame[(frame.machine == r.machine) & frame.is_ref & frame.early_raw.notna()]
        local = ref[ref.recipes == r.recipes]
        rows.append({"机台": r.machine, "周期号": r.cycle_idx, "首胎起点": r.start, "配方": r.recipes,
                     "历史胎数": r.prior_n, "历史温降中位数℃": r.median_c, "首胎温降℃": r.drop_c,
                     "前段分数": r.early_raw, "报警线": r.early_cut, "本轮检出": int(r.F_alarm),
                     "同配方分数不低于首胎的参考胎": (local.early_raw >= r.early_raw).sum(),
                     "同配方前段可评参考胎": len(local),
                     "全机分数不低于首胎的参考胎": (ref.early_raw >= r.early_raw).sum(),
                     "全机前段可评参考胎": len(ref)})
    return pd.DataFrame(rows)


def by_machine(summary: pd.DataFrame) -> pd.DataFrame:
    """Place three paired estimates and each machine's complete reference count side by side."""
    a, b, f = [summary[summary.arm == name].set_index("machine") for name in "ABF"]
    return pd.DataFrame({"机台": f.index, "首胎总数": f.n_events, "原版首胎检出": a.first_hits,
                         "新方案首胎检出": f.first_hits, "前段可评首胎": f.early_first,
                         "原版可评参考胎": a.ref_scorable, "原版误报": a.ref_fa,
                         "仅重标排气误报": b.ref_fa, "新方案可评参考胎": f.ref_scorable,
                         "新方案误报": f.ref_fa, "其中前段新增误报": f.ref_fa - b.ref_fa,
                         "新方案千胎误报": f.ref_fa_per_1000, "单机超过千分之五": f.ref_fa_per_1000 > 5,
                         "最长连续误报": f.max_consec_fa, "换方前50胎误报": f.switch_first50_fa,
                         "共同可评参考胎": f.common_ref, "新方案共同集误报": f.common_fa,
                         "前段可评胎": f.early_scored, "评价胎": f.eval_cycles})


def segments(frame: pd.DataFrame, config: dict, window: int) -> pd.DataFrame:
    """Inspect the longest early false-alarm sequence on each machine exceeding the limit."""
    rows = []
    root = Path(__file__).resolve().parents[3]
    for machine, group in frame.groupby("machine"):
        group = group.reset_index(drop=True)
        ref = group.is_ref & group.F_scorable
        if group.loc[ref, "F_alarm"].mean() <= 0.005:
            continue
        hit = ref & group.F_branch.eq("early")
        streak = max((part for _, part in group[hit].groupby((~hit).cumsum())), key=len)
        i, j = streak.index[[0, -1]]
        near = group.loc[max(i-1, 0):j+1].copy()
        with np.load(root / config["machines"][machine][1] / f"{machine}.npz") as src:
            t, p = src["temp"], src["pressure"]
        start = near.start_s.to_numpy(dtype=int)
        high = start + near.offset_s.to_numpy(dtype=int) - window + 1
        offset = np.arange(window)
        near["initial_c"] = np.nanmedian(t[start[:, None] + offset], axis=1)
        near["after_c"] = np.nanmedian(t[high[:, None] + offset], axis=1)
        near["after_bar"] = np.nanmedian(p[high[:, None] + offset], axis=1)
        np.testing.assert_allclose(near.initial_c - near.after_c, near.drop_c, atol=1e-5)
        rows.append(near[["machine", "start", "cycle_idx", "recipes", "initial_c", "after_c",
                          "after_bar", "drop_c", "median_c", "early_raw", "early_cut", "F_alarm"]])
    return pd.concat(rows) if rows else pd.DataFrame()


def main() -> None:
    """Write diagnostic tables alongside the locked original decisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    out = parser.parse_args().run
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete" or meta["config"]["stage"] != "T02-B03-R04":
        raise ValueError("Need completed R04 run")
    summary = pd.read_csv(out / "summary.csv")
    paired = pd.read_csv(out / "paired.csv.gz", low_memory=False)
    if (paired.B_alarm & ~paired.F_alarm).any() or (paired.A_alarm & ~paired.B_alarm).any():
        raise ValueError("Non-nested alarms, count additions and removals separately")
    tables = {"machine_comparison_zh": by_machine(summary), "six_cases_zh": missed_first(paired),
              "alarm_segments": segments(paired, meta["config"], meta["frozen"]["window"])}
    for name, df in tables.items():
        df.to_csv(out / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.4f")
    shutil.copyfile(__file__, out / "review_transfer.py")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.info("Review rows per table: %s", {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
