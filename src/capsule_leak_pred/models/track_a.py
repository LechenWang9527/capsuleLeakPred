"""Cycle-level thermal and mechanical alarm rules with Cal-Nov limits."""

import numpy as np
import pandas as pd

THERMAL = ["temp_P2B_mean_c", "temp_P3B_mean_c"]
MECHANICAL = [
    "pressure_P2B_mean_bar", "pressure_P2B_trend_bar_per_s",
    "valve_P2B_mean_pct", "valve_steady_std_pct",
]
SINGLE = "single_feature_ref"
MULTI = "multi_stage_and_causal"
HYBRID = "hybrid_guarded_and_or"


def check_calibration(frame: pd.DataFrame, cfg: dict) -> None:
    """Reject non-normal or out-of-period rows at each fit entry point."""
    cutoff = pd.Timestamp(cfg["split"]["december_cutoff"])
    if not (frame.target_leak.eq(0) & pd.to_datetime(frame.meta_start_dt).lt(cutoff)).all():
        raise ValueError("Calibration requires exclusively pre-December normal cycles")


def predictors(frame: pd.DataFrame, k: int, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use absolute temperatures during reset or missing history, deltas otherwise."""
    delta = frame[[f"{name}__delta_k{k}" for name in THERMAL]].to_numpy()
    cold = (frame.meta_cycles_in_run.to_numpy() < cfg["split"]["warmup_min_history"])
    cold |= ~np.isfinite(delta).all(axis=1)
    temp = np.where(cold[:, None], frame[THERMAL].to_numpy(), delta)
    return np.asarray_chkfinite(np.column_stack((temp, frame[MECHANICAL]))), cold


def fit_rules(frame: pd.DataFrame, k: int, cfg: dict) -> dict:
    """Fit directional limits in physical units with explicit minimum excursions."""
    check_calibration(frame, cfg)
    x, cold = predictors(frame, k, cfg)
    rules = cfg["rules"]
    q = rules["extreme"]
    delta = np.quantile(x[~cold, :2], q, axis=0)
    absolute = np.quantile(frame[THERMAL], q, axis=0)
    center = np.median(x[:, 2:], axis=0)
    adverse = (x[:, 2:] - center) * [-1, -1, 1, 1]
    floors = [rules["pressure_drop_bar"], rules["decay_bar_per_s"],
              rules["valve_mean_pp"], rules["valve_std_pp"]]
    return {
        "reference": np.quantile(x[~cold, 0], cfg["tails"][-1]),
        "delta": np.maximum(delta, rules["delta_floor_c"]),
        "absolute": absolute + rules["warm_buffer_c"],
        "center": center,
        "limits": np.maximum(np.quantile(adverse, q, axis=0), floors),
        "severe": rules["severe_drop_bar"],
    }


def rule_scores(x: np.ndarray, cold: np.ndarray, fit: dict) -> dict[str, np.ndarray]:
    """Min encodes AND, max encodes OR. Strict scores above unity fire."""
    limits = np.where(cold[:, None], fit["absolute"], fit["delta"])
    single = x[:, 0] / np.where(cold, limits[:, 0], fit["reference"])
    thermal = (x[:, :2] / limits).min(axis=1)
    adverse = (x[:, 2:] - fit["center"]) * [-1, -1, 1, 1]
    drop, decay, mean, std = (adverse / fit["limits"]).T
    pressure = np.maximum(np.minimum(drop, decay), adverse[:, 0] / fit["severe"])
    valve = np.minimum(mean, std)
    return {SINGLE: single, MULTI: thermal, "pressure": pressure, "valve": valve,
            HYBRID: np.maximum.reduce([thermal, pressure, valve])}
