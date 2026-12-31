"""Causal, label-free PT100 windows and single-budget per-cycle decisions."""
from __future__ import annotations

from collections import defaultdict, deque
from math import ceil
from typing import Any

import numpy as np
import pandas as pd


def measure(temp: np.ndarray, pressure: np.ndarray, cfg: dict, aligned: bool
            ) -> tuple[float, int, str]:
    """Return temperature drop, decision offset, and reason using only the observed prefix."""
    w = cfg["window"]
    h = cfg["clock"]
    if aligned:
        prefix = pressure[:cfg["last_crossing_s"] + 1]
        reached = np.flatnonzero(prefix >= cfg["crossing_bar"])
        if not reached.size:
            return np.nan, -1, "no_crossing"
        h = int(reached[0])
        if h < w or not np.isfinite(prefix[h-1]):
            return np.nan, -1, "early_or_missing_crossing"
    if h + w > len(temp):
        return np.nan, -1, "incomplete"
    initial, later = temp[:w], temp[h:h+w]
    if min(np.isfinite(x).sum() for x in (initial, later)) < cfg["min_valid"]:
        return np.nan, -1, "bad_temperature"
    return float(np.nanmedian(initial) - np.nanmedian(later)), h + w - 1, "valid"


def early_series(split: pd.DataFrame, raw: dict[str, np.ndarray], cfg: dict,
                 aligned: bool) -> pd.DataFrame:
    """Update the same-recipe history after the score. No retrospective label exclusion."""
    temp, pressure = raw["pt100"], raw["pressure"]
    recipe, barcode = raw["recipe"], raw["barcode"]
    history = defaultdict(lambda: deque(maxlen=cfg["history"]))
    starts = split.start_s.to_numpy(dtype=int)
    rows = []
    for i, start in enumerate(starts):
        rid = recipe[start]
        # The stream stops at a new cycle. Its duration is never a predictor.
        end = min(start + cfg["last_crossing_s"] + cfg["window"],
                  starts[i+1] if i+1 < len(starts) else len(temp))
        drop, offset, reason = measure(temp[start:end], pressure[start:end], cfg, aligned)
        if not np.isfinite(rid) or rid <= 0:
            reason = "no_recipe"
        if reason == "valid":
            at = slice(start, start + offset + 1)
            if not np.all(barcode[at] == barcode[start]) or not np.all(recipe[at] == rid):
                reason = "interrupted"
        hist = history[rid] if np.isfinite(rid) and rid > 0 else ()
        score = med = scale = age = np.nan
        count = len(hist)
        if count:
            age = start - hist[-1][0]
        if reason == "valid":
            if count >= cfg["min_history"]:
                q1, med, q3 = np.percentile([v for _, v in hist], [25, 50, 75])
                if "mad_factor" in cfg:
                    mad = np.median([abs(v - med) for _, v in hist])
                    scale = max(cfg["floor_c"], mad / cfg["mad_factor"])
                else:
                    scale = max(cfg["floor_c"], (q3-q1) / cfg["iqr_factor"])
                score = (med-drop) / scale
            else:
                reason = "cold_start"
            hist.append((start, drop))
        rows.append((rid, count, age, drop, med, scale, score, offset, reason))
    return pd.DataFrame(rows, columns=["recipe", "prior_n", "age_s", "drop_c", "median_c",
                                       "scale_c", "early_raw", "offset_s", "reason"])


def fit_scale(scores: np.ndarray, fit: np.ndarray, cfg: dict) -> tuple[float, float] | None:
    """Learn a fixed location and scale from fit rows alone."""
    sample = scores[fit & np.isfinite(scores)]
    if len(sample) < cfg["min_fit"]:
        return None
    q1, med, q3 = np.percentile(sample, [25, 50, 75])
    if q3 <= q1:
        return None
    return float(med), float((q3-q1)/cfg["iqr_factor"])


def normalize(x: np.ndarray, scale: tuple[float, float] | None) -> np.ndarray:
    """A disabled branch has no score."""
    if scale is None:
        return np.full(len(x), np.nan)
    return (x-scale[0])/scale[1]


def calibrate(maxima: np.ndarray, cal: np.ndarray, cfg: dict) -> dict[str, Any]:
    """One maximum per calibration tire, with a strict upper-tail comparison."""
    idx = np.flatnonzero(cal & np.isfinite(maxima))
    ids = idx[np.argsort(maxima[idx], kind="stable")]
    n = len(ids)
    k = ceil((n+1)*(1-cfg["alpha"]))
    return dict(n=n, k=k, threshold=(float(maxima[ids[k-1]])
                                    if n >= cfg["min_cal"] and k <= n else None),
                highest=[dict(cycle_idx=int(i), value=float(maxima[i])) for i in ids[-2:][::-1]])


def combine(split: pd.DataFrame, cp: pd.DataFrame, early: pd.DataFrame | None,
            cfg: dict, *, match_physical: bool = False) -> tuple[pd.DataFrame, dict]:
    """Calibrate on ungated eligible maxima. Use physical gating only for late alarms."""
    n = len(split)
    fit = split.role.eq("fit").to_numpy()
    cal = split.role.eq("cal").to_numpy()
    eligible = cp[cp.eligible & np.isfinite(cp.score)]
    ids = eligible.cycle_idx.to_numpy(int)
    scores = eligible.score.to_numpy(float)
    late_raw = np.full(n, np.nan)
    np.fmax.at(late_raw, ids, scores)
    late_scale = fit_scale(late_raw, fit, cfg)
    late = normalize(late_raw, late_scale)
    early_raw = early.early_raw.to_numpy() if early is not None else np.full(n, np.nan)
    early_scale = fit_scale(early_raw, fit, cfg)
    z = normalize(early_raw, early_scale)
    # R03 compares excess above the two predeclared screening levels in one budget.
    margin = "screening_level" in cfg
    branch_cut = 0.0
    if margin:
        if match_physical:
            raise ValueError("R02 and R03 cannot be combined")
        late_cal = calibrate(late, cal, cfg)
        if late_cal["threshold"] is None:
            return pd.DataFrame(), late_cal
        branch_cut = late_cal["threshold"]
        late = late - branch_cut
        early_scale = (cfg["screening_level"], 1.)
        z = normalize(early_raw, early_scale)
    maxima = np.fmax(late, z)
    calibration = calibrate(maxima, cal, cfg)
    if match_physical:
        eligible_late = np.full(n, np.nan)
        passed = eligible.physical.to_numpy(bool)
        np.fmax.at(eligible_late, ids[passed], normalize(scores[passed], late_scale))
        support = cal & np.isfinite(maxima)
        possible = np.fmax(eligible_late, z)
        possible[~support] = np.nan
        # Keep the original order statistic and number of cycles, including never-triggering tires.
        empty = int(np.sum(support & ~np.isfinite(possible)))
        ordered = np.sort(possible[np.isfinite(possible)])
        k = calibration["k"] - empty
        threshold = float(ordered[k-1]) if calibration["threshold"] is not None and k > 0 else None
        calibration.update(threshold=threshold, empty=empty,
                           physical_cycles=int(np.sum(support & np.isfinite(eligible_late))))
    for top in calibration["highest"]:
        idx = top["cycle_idx"]
        top["late_raw_z"] = float(late[idx]) if np.isfinite(late[idx]) else None
        top["early_z"] = float(z[idx]) if np.isfinite(z[idx]) else None
        top["physical_at_max"] = bool(np.any((ids == idx) & eligible.physical.to_numpy(bool)
                                              & (scores == late_raw[idx])))
    if margin and calibration["threshold"] is not None:
        calibration["threshold"] = max(0., calibration["threshold"])
        calibration["late_cut"] = branch_cut
        calibration["early_cut"] = cfg["screening_level"]
    info = dict(late_fit=late_scale, early_fit=early_scale, **calibration)
    if calibration["threshold"] is None:
        return pd.DataFrame(), info
    threshold = calibration["threshold"]
    hits = eligible.physical.to_numpy(bool) & (normalize(scores, late_scale) - branch_cut > threshold)
    late_time = np.full(n, np.inf)
    anchors = split.anchor_s.to_numpy()
    np.minimum.at(late_time, ids[hits], anchors[ids[hits]] + eligible.tau.to_numpy()[hits])
    early_time = np.full(n, np.inf)
    if early is not None:
        early_time = np.where(z > threshold, split.start_s.to_numpy() + early.offset_s.to_numpy(),
                              np.inf)
    first = np.fmin(early_time, late_time)
    alarm = np.isfinite(first)
    decisions = split.copy()
    decisions["early_z"], decisions["late_z"] = z, late
    decisions["threshold"] = threshold
    decisions["scorable"] = np.isfinite(z) | np.isfinite(late)
    decisions["alarm"] = alarm
    decisions["alarm_s"] = np.where(alarm, first, np.nan)
    decisions["branch"] = np.where(alarm, np.where(early_time < late_time, "early", "late"), "")
    if early is not None:
        decisions = decisions.join(early)
    return decisions[decisions.role == "eval"].copy(), info
