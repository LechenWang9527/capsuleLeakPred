"""First-tire add-ons, using only telemetry available by the fixed checkpoint."""
from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

import build_lake_12m as lake
from run_t02_b02_fa_control import (
    compute_cliff_free_eligibility, compute_physical_plausibility,
)

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "first_tire.json"
LOG = logging.getLogger("first_tire")
Config = dict[str, Any]


def plateau_means(p: np.ndarray, v: np.ndarray, starts: np.ndarray,
                  exhaust: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    """Align each pre-exhaust window within its own cycle. Use paired observations."""
    n = len(starts)
    high = np.full(n, -1, dtype=int)
    ends = np.r_[starts[1:], len(p)]
    good = np.isfinite(exhaust) & (exhaust > starts) & (exhaust < ends)
    t0 = np.where(good, exhaust, -1).astype(int)
    for i in np.flatnonzero(good):
        idx = np.flatnonzero(p[starts[i]:t0[i]] >= cfg["pressure_anchor"])
        if len(idx):
            high[i] = starts[i] + idx[-1]

    means = {}
    for key, (left, right) in cfg["windows"].items():
        anchor = t0 if key == "hold" else high
        ids = np.flatnonzero(good & (anchor + left >= starts) & (anchor + right <= t0))
        t = anchor[ids, None] + np.arange(left, right)
        pp, vv = p[t], v[t]
        lo, hi = cfg["bands"][key]
        valid = (pp >= lo) & (pp <= hi) & np.isfinite(vv)
        count = valid.sum(axis=1)
        ok = count >= (right - left) * cfg["min_valid_fraction"]
        pair = np.full((n, 2), np.nan)
        for j, vals in enumerate((pp, vv)):
            pair[ids[ok], j] = np.where(valid, vals, 0.).sum(axis=1)[ok] / count[ok]
        means[key] = pair
    return means


def valve_residuals(pair: np.ndarray, recipes: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Compare the valve with same-pressure peers from earlier cycles of this recipe."""
    groups = defaultdict(list)
    for i, rec in enumerate(recipes):
        if str(rec).strip().lower() not in ("", "none", "nan"):
            groups[rec].append(i)

    out = np.full((len(pair), 6), np.nan)
    for indices in groups.values():
        ids = np.array(indices)
        p, v = pair[ids].T
        for j in np.flatnonzero(np.isfinite(v)):
            start = max(0, j - cfg["history"])
            match = np.abs(p[start:j] - p[j]) <= cfg["pressure_tolerance"]
            prior = v[start:j][match]
            i = ids[j]
            out[i, 0] = len(prior)
            if len(prior) < cfg["min_matches"]:
                continue
            base = np.median(prior)
            long = v[j] - base
            recent = v[j] - np.median(prior[-cfg["recent"]:])
            scale = max(1.4826 * np.median(np.abs(prior - base)), cfg["valve_scale_floor"])
            out[i, 1:] = (p[j], v[j], long, recent, min(long, recent) / scale)
    return pd.DataFrame(out, columns=["n", "p", "v", "delta", "recent", "z"])


def first_mask(ids: np.ndarray, leak: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Mark the earliest labelled tire once per machine-event, before row filtering."""
    first = np.zeros(len(ids), dtype=bool)
    for event in np.unique(ids[leak]):
        seq = np.flatnonzero(leak & (ids == event))
        first[seq[np.argmin(starts[seq])]] = True
    return first


def prepare(bundle: dict[str, Any], names: list[str], cfg: Config) -> pd.DataFrame:
    """Join original decision rows, raw telemetry and event identities by cycle index."""
    m = bundle["machine"]
    tel = bundle["tel"]
    with np.load(lake.LAKE_DIR / f"{m}_t02_lake.npz") as f:
        a = {k: f[k] for k in f.files if k != "W"}
    starts, role = a["cycle_starts"], a["cycle_split_role"]
    np.testing.assert_array_equal(tel.starts, starts)
    assert np.all(np.diff(starts) > 0)
    ids, x = a["row_cycle_idx"], a["X"]
    ok = compute_cliff_free_eligibility(x, names)
    phys = compute_physical_plausibility(x, names)
    n = len(starts)
    valid = np.bincount(ids[ok], minlength=n) > 0
    possible = np.bincount(ids[ok & phys], minlength=n) > 0
    at = ok & (a["row_checkpoint_s"] == cfg["checkpoint"])
    assert len(np.unique(ids[at])) == at.sum()
    leak, events = a["cycle_is_leak"], a["cycle_event_ids"]
    first = first_mask(events, leak, starts)
    df = pd.DataFrame(dict(
        machine=m, cycle=np.arange(n), role=role, recipe=a["cycle_recipes"],
        event=events, first=first, leak=leak, ref=a["cycle_is_ref"],
        negative=a["cycle_is_ref"] & ~a["cycle_near_leak_buf"],
        valid=valid, possible=possible, at20=np.bincount(ids[at], minlength=n) > 0,
    ))
    assert not (df.ref & (leak | a["cycle_is_pin"] | a["cycle_is_pending"])).any()
    df.loc[ids[at], cfg["features"]] = x[at][:, [names.index(k) for k in cfg["features"]]]
    means = plateau_means(tel.pressure, tel.valve, starts, a["cycle_anchor_sec"], cfg)
    for stage, pair in means.items():
        result = valve_residuals(pair, a["cycle_recipes"], cfg)
        df = df.join(result.add_prefix(stage + "_"))
    df["valve"] = df[[s + "_z" for s in means]].max(axis=1).where(df.at20)
    LOG.info("%s cycles=%d usable=%d", m, n, df.valve.notna().sum())
    return df


def leave_machine_out(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Pool all other machines. Keep one positive row per event and no later leak tires."""
    features = [k + "_z" for k in cfg["windows"]] + cfg["features"]
    bound = cfg["z_clip"]
    x = df[features].fillna(0).clip(-bound, bound).to_numpy()
    valid = df.valve.notna() & df.role.ne("excluded")
    scores = np.full(len(df), np.nan)
    for m in df.machine.unique():
        test = df.machine.eq(m)
        train = ~test & valid & (df.negative | df["first"])
        y = df.loc[train, "first"].astype(int)
        model = LogisticRegression(C=cfg["logistic_C"], class_weight="balanced",
                                   random_state=cfg["seed"])
        model.fit(x[train], y)
        scores[test & valid] = model.decision_function(x[test & valid])
    return scores


def threshold(scores: pd.Series, role: pd.Series, minimum: int) -> float:
    """Only unlabeled historical scores may determine the local cutoff."""
    past = scores[role.isin(["fit", "cal"])].dropna()
    return float(past.max()) if len(past) >= minimum else float("inf")


def evaluate(df: pd.DataFrame, cfg: Config, baseline: pd.DataFrame) -> pd.DataFrame:
    """Compute first-tire gains and the union of false alarms, bounding unknown overlap."""
    rows = []
    for m, sub in df.groupby("machine", sort=False):
        base = baseline.loc[m]
        ev = sub.role.eq("eval")
        ref = ev & sub.ref & sub.valid
        ft = ev & sub["first"]
        assert (ev & sub.ref).sum() == base.ref_total and ref.sum() == base.ref_scorable
        assert ft.sum() == base.n_events and (ft & sub.possible).sum() == base.first_hits
        assert (ev & sub.leak).sum() == base.leak_tires
        assert (ev & sub.leak & ~sub.valid).sum() == 0
        for arm in ("valve", "trained"):
            score = sub[arm]
            cut = threshold(score, sub.role, cfg["min_calibration"])
            hit = ev & score.gt(cut)
            df.loc[sub.index, arm + "_cut"] = cut
            df.loc[sub.index, arm + "_hit"] = hit
            added = int((hit & ft & ~sub.possible).sum())
            # C1 must have passed the temperature gate. It saved counts, not individual flags.
            extra = int((hit & ref).sum())
            overlap_max = min(int(base.ref_fa), int((hit & ref & sub.possible).sum()))
            overlap_min = max(0, int(base.ref_fa) - int((~hit & ref & sub.possible).sum()))
            assert overlap_min <= overlap_max
            rows.append(dict(machine=m, arm=arm, calibration=int((sub.role.isin(["fit","cal"]) &
                             score.notna()).sum()), cutoff=cut, eval_ref=int(ref.sum()),
                             scored_ref=int((ref & score.notna()).sum()),
                             all_first=int(ft.sum()), scored_first=int((ft & score.notna()).sum()),
                             base_first=int(base.first_hits), added_first=added,
                             union_first=int(base.first_hits) + added,
                             base_fa=int(base.ref_fa), supplement_fa=extra,
                             union_fa_min=int(base.ref_fa) + extra - overlap_max,
                             union_fa_max=int(base.ref_fa) + extra - overlap_min))
            for i in sub.index[ft & score.notna()]:
                peers = score[ref & score.notna() & sub.recipe.eq(sub.at[i, "recipe"])]
                df.loc[i, arm + "_peers"] = len(peers)
                df.loc[i, arm + "_peers_ge"] = int((peers >= score[i]).sum())
    return pd.DataFrame(rows)


def main() -> None:
    """Run only the fixed two comparisons and save the diagnostic evidence."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    out = HERE / "results" / "first_tire" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Results %s", out)
    manifest = lake.LAKE_DIR / "lake_manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    base = pd.read_csv(HERE / cfg["baseline"])
    base = base[base.arm.eq(cfg["arm"])].set_index("machine", verify_integrity=True)
    version = dict(config=cfg, git=subprocess.check_output(["git", "rev-parse", "HEAD"],
                   cwd=HERE, text=True).strip(), python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    (out / "run.json").write_text(json.dumps(version, indent=2), encoding="utf-8")
    with ZipFile(out / "source.zip", "x", ZIP_DEFLATED) as z:
        for file in [*HERE.glob("*.py"), CONFIG, manifest, HERE / cfg["baseline"]]:
            z.write(file, file.name)
    core = lake.b02_run.load_snapshot_configs(lake.B02_DIR / "snapshot")[0]["joint_core.yaml"]
    bundles = lake.load_all_12_bundles(core)
    df = pd.concat([prepare(b, meta["feature_names"], cfg) for _, b in bundles], ignore_index=True)
    assert not df.duplicated(["machine", "cycle"]).any()
    assert set(df.machine) == set(base.index) and len(df) == 43118
    df["trained"] = leave_machine_out(df, cfg)
    summary = evaluate(df, cfg, base)
    summary.to_csv(out / "summary.csv", index=False)
    first = df.loc[df["first"] & df.role.eq("eval")]
    first.to_csv(out / "first.csv", index=False)
    df[["machine", "cycle", "role", "valid", "possible", "valve", "trained",
        "valve_hit", "trained_hit"]].to_csv(out / "scores.csv.gz", index=False)
    LOG.info("First-tire diagnostics\n%s", first.loc[~first.possible, [
        "event", "high_early_delta", "high_late_delta", "hold_delta",
        "valve", "valve_cut", "trained", "trained_cut"]].round(3).to_string(index=False))
    LOG.info("Totals\n%s", summary.groupby("arm")[["union_first", "all_first", "base_fa",
             "supplement_fa", "union_fa_min", "union_fa_max", "eval_ref"]].sum().to_string())


if __name__ == "__main__":
    main()
