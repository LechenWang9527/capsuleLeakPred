"""T02-B06 Universal Drift-Resilient Online Calibration & Unified Inference Module.

Provides one unified, strictly causal, machine-agnostic online calibration layer
for frozen C1 + Engine 1 v2 across all Phase-1 presses (1s B-H lettered presses
and 10s legacy digital + A-zone presses), with native handling of:
  - Hardware PT100 fault sentinels (<= 0C or >= 300C -> NaN)
  - Missing or all-NaN IDRecipe channels (graceful single-bucket fallback)
  - U1: Unified online RecipeBucketPolicyV2 (200-cycle rolling Mondrian conformal)
  - U2a: Pure dual-scale rolling conformal (W_slow=200 + W_fast=48, strict quarantine)
  - U2b: Dual-scale rolling conformal with anti-masking bounded mild-drift admission
  - U3: U2b + unified checkpoint quiet-background eligibility (closes cp <= 20s gap)
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B03_DIR = ROOT / "experiments/b03_recipe_id_v2"
for p in (str(T02_DIR), str(B04_DIR), str(B03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from policy_v2 import RecipeBucketPolicyV2, compute_t2_from_queue

DEFAULT_RECIPE_ID = 999999.0
DEFAULT_RECIPE_STR = "__DEFAULT__"


def sanitize_raw_channels(raw: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Blindly sanitize hardware sensor sentinels and missing IDRecipe channels.

    Returns a clean copy dict (never mutates caller arrays) and diagnostic metadata.
    """
    temp = np.asarray(raw["temp"], dtype=np.float64).copy()
    pressure = np.asarray(raw["pressure"], dtype=np.float64).copy()
    barcode = np.asarray(raw["barcode"], dtype=np.float64).copy()

    sentinel_mask = np.isfinite(temp) & ((temp <= 0.0) | (temp >= 300.0))
    n_sentinel = int(sentinel_mask.sum())
    if n_sentinel > 0:
        temp[sentinel_mask] = np.nan

    has_recipe_key = "recipe" in raw and raw["recipe"] is not None
    if has_recipe_key:
        recipe = np.asarray(raw["recipe"], dtype=np.float64).copy()
        valid_rec = np.isfinite(recipe) & (recipe > 0.0)
        recipe_present = bool(np.any(valid_rec))
    else:
        recipe = np.full(len(temp), np.nan, dtype=np.float64)
        recipe_present = False

    if not recipe_present:
        # Leave numeric recipe as NaN so within-recipe Engine 1 v2 gracefully disables
        # instead of mixing unannounced recipe switches into one dummy bucket!
        # (C1 online calibrator handles missing recipe cleanly via single-bucket DEFAULT_RECIPE_STR.)
        recipe = np.full(len(temp), np.nan, dtype=np.float64)

    clean = {
        "temp": temp,
        "pressure": pressure,
        "barcode": barcode,
        "recipe": recipe,
    }
    if "faw" in raw and raw["faw"] is not None:
        clean["faw"] = np.asarray(raw["faw"], dtype=np.float64)
    if "setpoint" in raw and raw["setpoint"] is not None:
        clean["setpoint"] = np.asarray(raw["setpoint"], dtype=np.float64)
    else:
        clean["setpoint"] = np.full(len(temp), np.nan, dtype=np.float64)

    meta = {
        "n_sentinel_masked": n_sentinel,
        "recipe_present": recipe_present,
    }
    return clean, meta


def _fast_t2_candidate(
    q_fast: deque[float],
    min_fast_n: int,
    upper_quantile: float = 0.95,
    damping: float = 1.0,
) -> float:
    """Compute damped T2 upper bound from fast rolling queue if warmed up."""
    if len(q_fast) < min_fast_n:
        return -math.inf
    arr = np.fromiter(q_fast, dtype=np.float64, count=len(q_fast))
    med = float(np.median(arr))
    q_up = float(np.quantile(arr, upper_quantile, method="linear"))
    return float(q_up + damping * (q_up - med))


def run_online_c1_calibration(
    split: pd.DataFrame,
    cp: pd.DataFrame,
    recipes: np.ndarray,
    *,
    alpha: float = 0.005,
    mode: str = "U1",
    w_slow: int = 200,
    w_fast: int = 48,
    min_fast_n: int = 30,
    fast_damping: float = 1.0,
    mild_rise_cap_c: float = 6.0,
    mild_score_iqr_mult: float = 1.5,
    u3_bg_q95_max_c: float = 3.5,
) -> dict[str, Any]:
    """Strictly causal online C1 calibration supporting U1 / U2a / U2b / U3.

    Args:
        split: DataFrame with columns [cycle_idx, start_s, anchor_s, role].
        cp: Checkpoint DataFrame with [cycle_idx, tau, score, eligible, physical, rise, excess]
            (and optional `bg_q95` for U3).
        recipes: Per-cycle recipe strings (len == len(split)).
        mode:
            - "U1": Exact RecipeBucketPolicyV2 (200-cycle slow rolling conformal).
            - "U2a": U1 + fast 48-cycle rolling queue (strict alarm quarantine).
            - "U2b": U2a + anti-masking bounded mild-drift admission (cal_iqr scale).
            - "U2c": U2a + scale-invariant Bayes-boundary mild-drift admission (ms < 0.0 & rise < 6C).
            - "U3": U2b + unified quiet-background check for cp >= 15s.
    """
    if mode not in ("U1", "U2a", "U2b", "U2c", "U3"):
        raise ValueError(f"Unsupported mode: {mode}")

    n = len(split)
    roles = split["role"].astype(str).to_numpy()
    anchors = split["anchor_s"].to_numpy(dtype=np.float64)
    rec_arr = np.asarray(recipes, dtype=object)

    cp_cids = cp["cycle_idx"].to_numpy(dtype=np.int64)
    cp_taus = cp["tau"].to_numpy(dtype=np.float64)
    cp_scores = cp["score"].to_numpy(dtype=np.float64)
    cp_elig = cp["eligible"].astype(bool).to_numpy().copy()
    cp_phys = cp["physical"].astype(bool).to_numpy()
    cp_rise = cp["rise"].to_numpy(dtype=np.float64)

    if mode == "U3":
        if "bg_q95" in cp.columns:
            bg_q95 = cp["bg_q95"].to_numpy(dtype=np.float64)
        else:
            # Conservative causal proxy when bg_q95 column not pre-stored: rise - excess
            bg_q95 = cp_rise - cp["excess"].to_numpy(dtype=np.float64)
        # Close cp <= 20s blind spot: only cp <= 10s is unconditionally eligible;
        # cp in (10, 20] also requires non-cliff background (bg_q95 < u3_bg_q95_max_c).
        mid_mask = (cp_taus > 10.0) & (cp_taus <= 20.0)
        mid_quiet = (~np.isfinite(bg_q95)) | (bg_q95 < float(u3_bg_q95_max_c))
        cp_elig = cp_elig & ((~mid_mask) | mid_quiet)

    by_cid: dict[int, list[int]] = {}
    for ri in range(len(cp_cids)):
        if cp_elig[ri] and np.isfinite(cp_scores[ri]):
            by_cid.setdefault(int(cp_cids[ri]), []).append(ri)

    cal_cids = np.flatnonzero(roles == "cal")
    eval_cids = np.flatnonzero(roles == "eval")

    cal_scores: list[float] = []
    cal_recs: list[str] = []
    for c in cal_cids:
        idxs = by_cid.get(int(c))
        if not idxs:
            continue
        ms = float(np.max(cp_scores[idxs]))
        cal_scores.append(ms)
        r_str = str(rec_arr[int(c)]).strip()
        cal_recs.append(r_str if r_str and r_str != "0" and r_str.lower() != "nan" else DEFAULT_RECIPE_STR)

    if len(cal_scores) < 50:
        raise ValueError(f"Insufficient cal scores for C1: {len(cal_scores)}")

    q25, q75 = np.percentile(cal_scores, [25.0, 75.0])
    cal_iqr = max(float(q75 - q25), 0.25)

    pol = RecipeBucketPolicyV2(
        alpha=float(alpha),
        min_cal_n=min(199, max(50, len(cal_scores))),
        rolling_window_w=int(w_slow),
        robust_cal_floor=True,
        enable_recipe_buckets=True,
    )
    pol.seed_from_calibration(cal_scores, cal_recs)

    # Fast rolling queues (seeded strictly from tail of cal_scores)
    use_fast = mode in ("U2a", "U2b", "U2c", "U3")
    use_bounded_admit = mode in ("U2b", "U2c", "U3")
    fast_machine: deque[float] = deque(cal_scores[-w_fast:], maxlen=int(w_fast))
    fast_by_rec: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=int(w_fast)))
    for sc_v, rk_v in zip(cal_scores, cal_recs):
        fast_by_rec[rk_v].append(sc_v)

    scorable = np.zeros(n, dtype=bool)
    alarm = np.zeros(n, dtype=bool)
    alarm_s = np.full(n, np.nan, dtype=np.float64)
    thr_arr = np.full(n, np.nan, dtype=np.float64)
    mild_admitted_count = 0
    quarantined_true_count = 0

    for c in eval_cids:
        cid = int(c)
        r_raw = str(rec_arr[cid]).strip()
        rk = r_raw if (r_raw and r_raw != "0" and r_raw.lower() != "nan") else DEFAULT_RECIPE_STR

        thr_slow, _, _ = pol.get_threshold(rk)
        thr_eff = float(thr_slow)
        if use_fast and math.isfinite(thr_eff):
            # Use recipe fast queue when populated, else machine fast queue
            qf = fast_by_rec[rk] if len(fast_by_rec[rk]) >= min_fast_n else fast_machine
            cand_fast = _fast_t2_candidate(qf, min_fast_n, upper_quantile=0.95, damping=fast_damping)
            if cand_fast > thr_eff:
                thr_eff = cand_fast
        thr_arr[cid] = thr_eff

        idxs = by_cid.get(cid)
        if not idxs:
            pol.update_after_cycle(recipe_id=rk, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        idx_arr = np.asarray(idxs, dtype=np.int64)
        sv = cp_scores[idx_arr]
        tv = cp_taus[idx_arr]
        pv = cp_phys[idx_arr]
        rv = cp_rise[idx_arr]

        scorable[cid] = True
        ms = float(np.max(sv))
        hits = np.flatnonzero(pv & (sv > thr_eff)) if math.isfinite(thr_eff) else np.empty(0, dtype=int)
        al = hits.size > 0
        if al:
            h0 = int(hits[0])
            alarm[cid] = True
            alarm_s[cid] = float(anchors[cid] + tv[h0])

        # Strictly causal post-decision update
        pol.update_after_cycle(recipe_id=rk, cycle_score=ms, scorable=True, alarm=al)

        if use_fast:
            if not al:
                fast_machine.append(ms)
                fast_by_rec[rk].append(ms)
            elif use_bounded_admit:
                # Anti-masking guard: check peak physical rise among firing checkpoints
                hit_rise_max = float(np.nanmax(rv[hits]))
                if mode == "U2c":
                    # Scale-invariant Bayes boundary: fleet classifier still rates p < 0.50 (logit < 0.0)
                    # AND physical rise is mild (< 6.0C). Admit actual negative logit (<= 0.0) ONLY to fast queue.
                    is_mild = np.isfinite(hit_rise_max) and (hit_rise_max < float(mild_rise_cap_c)) and (ms < 0.0)
                    admit_val = min(ms, 0.0)
                else:
                    is_mild = (
                        np.isfinite(hit_rise_max)
                        and (hit_rise_max < float(mild_rise_cap_c))
                        and (ms <= thr_eff + float(mild_score_iqr_mult) * cal_iqr)
                    )
                    admit_val = min(ms, thr_eff)
                if is_mild:
                    fast_machine.append(admit_val)
                    fast_by_rec[rk].append(admit_val)
                    mild_admitted_count += 1
                else:
                    quarantined_true_count += 1

    return {
        "scorable": scorable,
        "alarm": alarm,
        "alarm_s": alarm_s,
        "threshold": thr_arr,
        "cal_n": len(cal_scores),
        "cal_iqr": cal_iqr,
        "machine_floor_h0": float(pol.machine_floor_h0),
        "mild_admitted_count": mild_admitted_count,
        "quarantined_true_count": quarantined_true_count,
    }


def merge_c1_and_e1(
    c1: dict[str, Any],
    e1: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Earliest-alarm causal OR fusion of online C1 and Engine 1 v2."""
    sc = c1["scorable"] | e1["scorable"]
    t_c1 = np.where(c1["alarm"], c1["alarm_s"], np.inf)
    t_e1 = np.where(e1["alarm"], e1["alarm_s"], np.inf)
    al = c1["alarm"] | e1["alarm"]
    e1_first = e1["alarm"] & (t_e1 < t_c1)
    tm = np.where(al, np.fmin(t_c1, t_e1), np.nan)
    br = np.where(e1_first, "early_v2", np.where(c1["alarm"], "c1", ""))
    return sc, al, tm, br


def run_unified_r02_pipeline(
    split: pd.DataFrame,
    cp: pd.DataFrame,
    raw: dict[str, np.ndarray],
    recipes: np.ndarray,
    cfg_r02: dict[str, Any],
    *,
    c1_mode: str = "U2b",
    alpha_c1: float = 0.005,
    alpha_e1: float = 0.004,
) -> dict[str, Any]:
    """Single unified blind inference entry point for any Phase-1 press (1s or 10s)."""
    clean_raw, san_meta = sanitize_raw_channels(raw)
    c1 = run_online_c1_calibration(split, cp, recipes, alpha=alpha_c1, mode=c1_mode)
    e1_df = hot_start_early_cooling_v2(split, clean_raw, cfg_r02)
    e1_dec = decide_rolling_conformal_branch(
        split,
        e1_df["e1_score"].to_numpy(dtype=np.float64),
        e1_df["e1_offset_s"].to_numpy(dtype=np.float64),
        e1_df["e1_recipe"].to_numpy(dtype=np.float64),
        cfg_r02,
        alpha=alpha_e1,
    )
    sc, al, tm, br = merge_c1_and_e1(c1, e1_dec)
    return {
        "scorable": sc,
        "alarm": al,
        "alarm_s": tm,
        "branch": br,
        "c1": c1,
        "e1_df": e1_df,
        "e1_dec": e1_dec,
        "san_meta": san_meta,
    }
