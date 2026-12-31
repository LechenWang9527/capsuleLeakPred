"""Label review of already saved decisions from the old 12-machine fleet."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def review_labels(path: Path, frame: pd.DataFrame, switch_n: int) -> pd.DataFrame:
    """Require exact cycle membership before attaching outcomes and identifying first tires."""
    with np.load(path) as data:
        ids = np.flatnonzero(data["cycle_split_role"] == "eval")
        np.testing.assert_array_equal(ids, frame.cycle_idx)
        np.testing.assert_array_equal(data["cycle_starts"][ids], frame.start_s)
        for key in ("is_ref", "is_leak", "is_pin", "is_pending", "event_ids", "recipes"):
            frame[key] = data["cycle_" + key][ids]
    if (frame.is_ref & (frame.is_leak | frame.is_pin | frame.is_pending)).any():
        raise ValueError("Reference overlaps positive or excluded labels")
    if (frame.is_leak & (frame.is_pin | frame.is_pending | frame.event_ids.eq(""))).any():
        raise ValueError("Ambiguous event label")
    first = frame.loc[frame.is_leak].groupby("event_ids").start_s.idxmin()
    frame["first"] = frame.index.isin(first)
    groups = frame.recipes.ne(frame.recipes.shift()).cumsum()
    frame["switch"] = (groups > 1) & (frame.groupby(groups).cumcount() < switch_n)
    return frame


def metrics(df: pd.DataFrame, arm: str) -> dict:
    """Compute original event, reference and switch-window metrics with paired changes."""
    alarm = df[arm + "_alarm"]
    valid = df[arm + "_scorable"]
    if (alarm & ~valid).any():
        raise ValueError("Alarm without a usable score")
    ref = df.is_ref & valid
    common = ref & df.A_scorable
    fa = alarm & ref
    base = df.A_alarm
    run = alarm[ref]
    longest = run.groupby((~run).cumsum()).sum().max() if len(run) else 0
    return dict(machine=df.machine.iloc[0], arm=arm, eval_cycles=len(df),
                scorable=int(valid.sum()), ref_total=int(df.is_ref.sum()), ref_scorable=int(ref.sum()),
                ref_fa=int(fa.sum()), ref_fa_per_1000=1000*fa.sum()/ref.sum() if ref.any() else np.nan,
                max_consec_fa=int(longest), switch_first50_fa=int((fa & df.switch).sum()),
                n_events=int(df["first"].sum()), first_hits=int((df["first"] & alarm).sum()),
                event_hits=int(df.loc[df.is_leak & alarm, "event_ids"].nunique()),
                tire_hits=int((df.is_leak & alarm).sum()), leak_tires=int(df.is_leak.sum()),
                first_gained=int((df["first"] & alarm & ~base).sum()),
                first_lost=int((df["first"] & ~alarm & base).sum()),
                first_later=int((df["first"] & (df[arm + "_time"] > df.A_time)).sum()),
                fa_added=int((fa & ~base).sum()), fa_removed=int((df.is_ref & base & ~alarm).sum()),
                common_ref=int(common.sum()), common_fa=int((common & alarm).sum()),
                common_A_fa=int((common & base).sum()),
                early_scored=int(df.early_raw.notna().sum()),
                early_ref=int((df.early_raw.notna() & df.is_ref).sum()),
                early_first=int((df.early_raw.notna() & df["first"]).sum()),
                unclassified=int((~(df.is_ref | df.is_leak)).sum()),
                other_alarms=int((alarm & ~(df.is_ref | df.is_leak)).sum()))


def evaluate(out: Path, lake: Path, baseline: pd.DataFrame, cfg: dict) -> None:
    """Validate original per-machine outcomes, then report all variants on the same keys."""
    rows, details = [], []
    for m, (epoch, _) in cfg["machines"].items():
        df = pd.read_csv(out / f"{m}_decisions.csv", float_precision="round_trip")
        df = review_labels(lake / f"{m}_t02_lake.npz", df, cfg["switch_n"])
        if not df.machine.eq(m).all() or not df.start_s.is_unique:
            raise ValueError(f"{m}: duplicate or inconsistent identifiers")
        df["start"] = pd.Timestamp(epoch) + pd.to_timedelta(df.start_s, unit="s")
        for arm in ("A", "B", "F"):
            stats = metrics(df, arm)
            rows.append(stats)
            if arm == "A":
                for key in ("eval_cycles", "ref_total", "ref_scorable", "ref_fa", "first_hits",
                            "n_events", "event_hits", "tire_hits", "leak_tires", "max_consec_fa",
                            "switch_first50_fa"):
                    if stats[key] != baseline.at[m, key]:
                        raise ValueError(f"{m} {key}: reproduced {stats[key]}, expected {baseline.at[m, key]}")
            df[arm + "_reported"] = pd.Timestamp(epoch) + pd.to_timedelta(df[arm + "_time"], unit="s")
        details.append(df)
    frame = pd.concat(details, ignore_index=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    frame.to_csv(out / "paired.csv.gz", index=False, encoding="utf-8")
    frame.loc[frame["first"]].to_csv(out / "first.csv", index=False, encoding="utf-8-sig")
    changed = frame.A_alarm | frame.B_alarm | frame.F_alarm
    frame.loc[changed].to_csv(out / "alarms.csv", index=False, encoding="utf-8-sig")
    frame.loc[frame["first"] & ~frame.A_alarm].to_csv(
        out / "missed_six.csv", index=False, encoding="utf-8-sig")
