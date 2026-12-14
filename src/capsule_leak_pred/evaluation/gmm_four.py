"""Retrospective CU412 comparisons with frozen November models and thresholds."""
import json
import logging
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import yaml

from ..models.gmm_four import fit_gmm, scores
from ..models.track_a import predictors
from ..models.track_b import distances, fit_boundary
from .step3_benchmark import read_features

LOG = logging.getLogger(__name__)


def fit(train: pd.DataFrame, k: int, cfg: dict) -> tuple[list, dict]:
    """Fit the original reference models and one steady-state mixture."""
    split = cfg["split"]
    if not train.meta_start_dt.between(split["start"], split["calibration"], inclusive="left").all():
        raise ValueError("Training rows outside the fit period")
    base = fit_boundary(train, k, cfg)
    x, cold = predictors(train, k, cfg)
    z = (x[~cold] - base[0]["mean"]) / base[0]["scale"]
    mix = fit_gmm(z, **cfg["gmm"])
    if not mix["converged"]:
        raise RuntimeError(f"GMM did not converge for K={k}")
    return base, mix


def evaluate(x: np.ndarray, cold: np.ndarray, base: list, mix: dict) -> dict:
    """Score six physical inputs. Cold cycles retain their own single reference."""
    baseline = distances(x, cold, base)
    mixture = baseline.copy()
    grouped = np.empty_like(baseline)
    combined = np.empty_like(baseline)
    for i, mask in enumerate((~cold, cold)):
        if not mask.any():
            continue
        ref = base[i]
        z = (x[mask] - ref["mean"]) / ref["scale"]
        means, covs = np.zeros((1, x.shape[1])), ref["covariance"][None]
        grouped[mask] = scores(z, means, covs, True, False)
        if i == 0:
            means, covs = mix["means"], mix["covs"]
            mixture[mask] = scores(z, means, covs, False, False)
        combined[mask] = scores(z, means, covs, True, True)
    return dict(baseline=baseline, gmm=mixture, grouped=grouped, combined=combined)


def calibrate(frame: pd.DataFrame, k: int, cfg: dict, model: tuple) -> dict:
    """Calibrate one global score threshold per method on later November normals."""
    s = cfg["split"]
    dates = frame.meta_start_dt.between(s["calibration"], s["december_cutoff"], inclusive="left")
    if not (dates & frame.target_leak.eq(0)).all():
        raise ValueError("Calibration requires held-out November normals")
    values = evaluate(*predictors(frame, k, cfg), *model)
    return {key: float(np.quantile(arr, cfg["threshold_quantile"])) for key, arr in values.items()}


def stress(x: np.ndarray, cold: np.ndarray, leak: np.ndarray, model: tuple,
           limits: dict, cfg: dict, k: int) -> list[dict]:
    """Inject Step 3 feature offsets into independent copies with frozen histories."""
    s = cfg["stress"]
    rows = []
    for mode in ("thermal", "pressure", "valve"):
        for level in s[mode]:
            changed = x.copy()
            if mode == "thermal":
                changed[:, :2] += level * leak[:2]
            elif mode == "pressure":
                changed[:, 2] += level
                changed[:, 3] += level / s["decay_interval_s"]
            else:
                changed[:, 2] += s["valve_sag_bar"]
                changed[:, 4] += level
                changed[:, 5] += level * s["valve_std_fraction"]
            for method, values in evaluate(changed, cold, *model).items():
                hits = values > limits[method]
                rows.append(dict(K=k, method=method, mode=mode, level=level,
                                 n=len(x), hits=hits.sum(), recall=hits.mean()))
    return rows


def run(root: Path, cfg: dict) -> None:
    """Write anonymized comparisons, paired stress results and run metadata."""
    d = read_features(cfg, root)
    t, s = d.meta_start_dt, cfg["split"]
    train = t.between(s["start"], s["calibration"], inclusive="left").to_numpy()
    cal = t.between(s["calibration"], s["december_cutoff"], inclusive="left").to_numpy()
    dec = t.between(s["december_cutoff"], s["end"], inclusive="left").to_numpy()
    normal = d.target_leak.eq(0).to_numpy()
    pre = dec & normal & t.lt(s["post_shift_cutoff"]).to_numpy()
    post = dec & normal & ~pre
    steady = post & d.meta_cycles_in_run.ge(s["early_run_max_cycles"]).to_numpy()
    positive, = np.flatnonzero(dec & d.target_leak.eq(1).to_numpy())
    masks = dict(train=train, cal=cal, pre=pre, post=post)
    comparisons, injections, flags = [], [], []
    metadata = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                                text=True).strip(),
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    pyarrow=pyarrow.__version__, yaml=yaml.__version__, em={})
    for k in cfg["windows"]:
        model = fit(d.loc[train], k, cfg)
        limits = calibrate(d.loc[cal], k, cfg, model)
        x, cold = predictors(d, k, cfg)
        mix = model[1]
        metadata["em"][k] = {key: np.asarray(mix[key]).tolist() for key in
                             ("weights", "iterations", "converged", "loglik")}
        for method, values in evaluate(x, cold, *model).items():
            alarm = np.asarray_chkfinite(values) > limits[method]
            row = dict(K=k, method=method, threshold=limits[method])
            for label, mask in masks.items():
                row[label + "_n"] = mask.sum()
                row[label + "_fp"] = alarm[mask].sum()
            fp = alarm & dec & normal
            row.update(dec_fp=fp.sum(), fp_per_1000=1000 * fp.sum() / (pre | post).sum(),
                       leak_hit=int(alarm[positive]), leak_score=values[positive],
                       dec_rank=1 + (values[dec] > values[positive]).sum())
            comparisons.append(row)
            flags.extend(dict(K=k, method=method, cycle=int(idx))
                         for idx in d.loc[fp, "meta_cycle_idx"])
        injections.extend(stress(x[steady], cold[steady], x[positive], model, limits, cfg, k))
    out = root / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("comparison", comparisons), ("stress", injections), ("flags", flags)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LOG.info("Wrote %d comparisons and %d stress results to %s", len(comparisons), len(injections), out)
