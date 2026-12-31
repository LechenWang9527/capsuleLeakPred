"""Prepare one fixed C1 model for the four case machines without reading their data."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_t02_b02_feature_study as study

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("case_replay")
Lake = dict[str, np.ndarray]


def rich_lake(tel: Any, data: Lake, names: list[str]) -> Lake:
    """Add R03 features and the original FPCA horizon mask to an aligned base lake."""
    np.testing.assert_array_equal(tel.starts, data["cycle_starts"])
    extra = study.extract_exhaust_extra_features(
        pressure=tel.pressure, temp=tel.temp, starts=data["cycle_starts"],
        anchor_sec=data["cycle_anchor_sec"], recipes=data["cycle_recipes"],
        row_cycle_idx=data["row_cycle_idx"], row_checkpoint_s=data["row_checkpoint_s"],
        X_base=data["X"], W_base=data["W"], base_feature_names=names,
    )
    fixed = study.apply_fpca_horizon_fix(data["X"], names, fpca_horizon_s=29.0)
    return {**data, "X": np.hstack((fixed, extra)).astype(np.float32)}


def train(parts: dict, machines: list[str], names: list[str], k: int,
          seed: int) -> tuple[lgb.Booster, np.ndarray]:
    """Choose columns and refit strictly within the supplied source machines."""
    x, y, w = (np.concatenate([parts[m][i] for m in machines]) for i in range(3))
    full = study.fit_lgbm(x, y, w, names, seed=seed)
    gain = full.booster_.feature_importance(importance_type="gain")
    idx = np.sort(np.argsort(gain)[::-1][:k])
    selected = [names[i] for i in idx]
    return study.fit_lgbm(x[:, idx], y, w, selected, seed=seed).booster_, idx


def main() -> None:
    """Verify a historical fold, then persist the 12-machine fit and its schema."""
    settings = json.loads((ROOT / "case_replay.json").read_text(encoding="utf-8"))
    source = ROOT / settings["reference"]
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    seed, alpha = run["seed"], run["alpha"]
    table = pd.read_csv(source / "t02_b02_r3_feature_study_summary.csv")
    rows = table[table.arm.eq(settings["arm"])].set_index("machine")
    holdout = settings["check_machine"]
    k = int(rows.loc[holdout, "n_feats"])
    manifest = study.LAKE_DIR / "lake_manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    machines = [item["machine"] for item in meta["machines"]]
    if (machines != rows.index.tolist() or len(set(machines)) != 12
            or set(machines).intersection(settings["case_machines"])):
        raise ValueError("Development machines changed or overlap with the case machines")
    out = ROOT / "results" / "case_replay" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Run directory %s", out)
    with ZipFile(out / "source.zip", "x", ZIP_DEFLATED) as archive:
        for file in [*ROOT.glob("*.py"), ROOT / "case_replay.json", manifest,
                     ROOT / "requirements_t02.txt", source / "run.json"]:
            archive.write(file, file.name)
    core = study.b02_run.load_snapshot_configs(study.B02_DIR / "snapshot")[0]["joint_core.yaml"]
    bundles = study.load_all_12_bundles(core)
    base = meta["feature_names"]
    names = base + list(study.EXTRA_FEATURE_NAMES)
    parts = {}
    for _, bundle in bundles:
        m = bundle["machine"]
        if m not in machines or m in parts:
            raise ValueError(f"Unexpected development input: {m}")
        with np.load(study.LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=False) as f:
            lake = rich_lake(bundle["tel"], dict(f), base)
        del lake["W"]
        parts[m] = study.build_fast_training_dataset(
            {m: lake}, [m], names, np.arange(len(names)), cliff_free_only=False,
            enable_cliff_aug=True, seed=seed,
        )
        if m == holdout:
            check = lake
        LOG.info("Loaded %s, %d cycles", m, len(lake["cycle_starts"]))
    model, idx = train(parts, [m for m in machines if m != holdout], names, k, seed)
    scores = model.predict(check["X"][:, idx], raw_score=True)
    result, _ = study.evaluate_gated_scores(check, scores, names, alpha=alpha,
                                           apply_cliff_free_gate=True, apply_physical_gate=True)
    for key in ("ref_scorable", "ref_fa", "first_hits", "event_hits", "tire_hits",
                "n_events", "leak_tires", "switch_first50_fa", "max_consec_fa"):
        if result[key] != rows.loc[holdout, key]:
            raise ValueError(f"Reference fold mismatch for {key}: {result[key]} vs {rows.loc[holdout, key]}")
    LOG.info("Matched %s historical fold: %s", holdout, result)
    model, idx = train(parts, machines, names, k, seed)
    path = out / "c1.model"
    # Keep Unicode Windows paths in Python instead of LightGBM's native file API.
    path.write_text(model.model_to_string(), encoding="utf-8", newline="\n")
    restored = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
    # Serialization check on development inputs only. This is not an accuracy estimate.
    probe = check["X"][:, idx]
    np.testing.assert_allclose(restored.predict(probe, raw_score=True),
                               model.predict(probe, raw_score=True), rtol=0, atol=1e-12)
    report = {
        **settings, "seed": seed, "alpha": alpha, "cliff_gate": True, "physical_gate": True,
        "train_machines": machines, "reference_check": result,
        "feature_names": [names[i] for i in idx], "all_columns": names,
        "lightgbm": lgb.__version__, "numpy": np.__version__,
        "git_base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256((out / "source.zip").read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Saved %d features. Model SHA-256 %s", k, report["model_sha256"])


if __name__ == "__main__":
    main()
