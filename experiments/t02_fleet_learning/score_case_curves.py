"""Replay frozen C1, keeping the optional PT100 transfer experiment separate."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

import build_lake_12m as bl
from prepare_case_replay import rich_lake, study
from read_case_curves import CFG, DATA, MODEL, ROOT, RUN
from run_t02_b02_fa_control import compute_cliff_free_eligibility, compute_physical_plausibility

LOG = logging.getLogger("score_case_curves")


def replay(machine: str, inputs: dict[str, np.ndarray], model: lgb.Booster,
           out: Path, sensor: str, *, export_history: bool = False) -> dict:
    """Use the historical B04 fit/calibration split, FPCA, and R03 rolling gates."""
    cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
    core, v5 = cfgs["joint_core.yaml"], cfgs["h_timely_v5.yaml"]
    h0 = {k: inputs[k] for k in ("barcode", "pressure")}
    h0["temp"] = inputs[sensor]
    # The frozen joint input contract represents an unavailable valve by NaN.
    h0["valve"] = inputs["valve"] if "valve" in inputs else np.full(len(h0["pressure"]), np.nan)
    tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(
        machine, h0, core, epoch_iso=CFG["epoch_local"])
    starts, days = tel.starts, tel.days
    n, seconds = len(starts), len(tel.pressure)
    raw = inputs["recipe"][starts]
    recipes = pd.Series(raw).where(raw > 0).ffill().fillna(0).astype("int64").astype(str)
    recipes = recipes.replace("0", "").to_numpy()
    detector = bl.bm.load_existing_seg_b_detector()
    blind, _ = bl.split_telemetry_and_labels_v3(tel, "R05", core)
    with bl.bm.bind_exhaust_detector(detector):
        head, _, post, _ = bl.b02_run.partition_fit_and_post_fit(
            blind.pressure, starts, days, CFG["fit_end_day"], seconds, core)
        fit, _ = bl.apply_fit_head_integrity_gate(
            head, starts, blind.pressure, detector, core, min_fit_t0_s=450)
        _, ids, anchors, sm, vm, _ = bl.bm.score_cycles_with_fit(
            blind, "R05", 1, fit, np.ones(n, dtype=bool), core, v5)
        use = post[ids]
        post_ids = ids[use]
        split = bl.b02_run.select_calibration_split(
            blind.pressure, starts, days, post_ids, bl._h0_matrix_max(sm[use], vm[use]),
            CFG["cal_end_day"], seconds, core, int(v5["calibration"]["min_cal_rank_n"]))
    if not split["cal_rank_sufficient"]:
        raise ValueError(f"{machine}: insufficient calibration")
    role = np.full(n, "excluded", dtype="<U8")
    role[fit] = "fit"
    role[post_ids[split["cal_submask"]]] = "cal"
    role[post_ids[split["eval_submask"]]] = "eval"
    anchor = np.full(n, np.nan)
    scores = np.full((n, sm.shape[1]), np.nan)
    valid = np.zeros((n, vm.shape[1]), dtype=bool)
    anchor[ids], scores[ids], valid[ids] = anchors, sm, vm
    table = bl.build_machine_causal_feature_table(
        machine=machine, temp=tel.temp, pressure=tel.pressure, valve=tel.valve,
        starts=starts, days=days, anchor_sec=anchor, recipes=recipes, fpca_smat=scores,
        fpca_vmat=valid, fit_end_day=CFG["fit_end_day"], setpoint=inputs["setpoint"])
    names = table["feature_names"]
    if names + list(study.EXTRA_FEATURE_NAMES) != RUN["all_columns"]:
        raise ValueError("Feature schema changed")
    lake = rich_lake(tel, dict(
        row_cycle_idx=table["cycle_idx"], row_checkpoint_s=table["checkpoint_s"],
        X=table["X"], W=table["W"], cycle_starts=starts, cycle_anchor_sec=anchor,
        cycle_recipes=recipes, cycle_split_role=role, cycle_is_ref=np.zeros(n, bool),
        cycle_is_leak=np.zeros(n, bool), cycle_event_ids=np.full(n, "")), names)
    cols = [RUN["all_columns"].index(f) for f in RUN["feature_names"]]
    raw_scores = model.predict(lake["X"][:, cols], raw_score=True)
    trace: dict[str, np.ndarray] = {}
    study.evaluate_gated_scores(
        lake, raw_scores, RUN["all_columns"], alpha=RUN["alpha"],
        apply_cliff_free_gate=RUN["cliff_gate"], apply_physical_gate=RUN["physical_gate"],
        cycle_trace=trace)
    frame = pd.DataFrame(trace)
    frame["start_s"] = starts[trace["cycle_idx"]]
    frame["anchor_s"] = anchor[trace["cycle_idx"]]
    frame.to_csv(out / f"{machine}_predictions.csv", index=False, encoding="utf-8")
    if sensor == "pt100":
        names = RUN["all_columns"]
        checkpoints = pd.DataFrame(dict(
            cycle_idx=lake["row_cycle_idx"], tau=lake["row_checkpoint_s"], score=raw_scores,
            eligible=compute_cliff_free_eligibility(lake["X"], names),
            physical=compute_physical_plausibility(lake["X"], names),
            rise=lake["X"][:, names.index("rise_max_upto_tau")],
            excess=lake["X"][:, names.index("excess_max_q95env")]))
        checkpoints[role[lake["row_cycle_idx"]] == "eval"].to_csv(
            out / f"{machine}_checkpoints.csv", index=False, encoding="utf-8")
        if export_history:
            pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=starts, anchor_s=anchor,
                              role=role)).to_csv(out / f"{machine}_split.csv", index=False)
            checkpoints.to_csv(out / f"{machine}_full.csv", index=False, encoding="utf-8")
    return dict(sensor=sensor, valve_observed=bool(np.isfinite(h0["valve"]).any()),
                cycles=n, fit=int(fit.sum()), cal=int((role == "cal").sum()),
                cal_h0_valid=int(split["cal_n_scorable"]), cal_end=split["cal_end_day_effective"],
                evaluation=len(frame), scorable=int(frame.scorable.sum()),
                alarms=int(frame.alarm.sum()), cadence_s=float(table["cadence_s"]))


def main() -> None:
    """Archive a new run and explicitly account for machines outside the input contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt100", action="store_true", help="Separate PT100-only transfer replay")
    parser.add_argument("--export-history", action="store_true",
                        help="Include fit and calibration scores for the PT100 comparison")
    args = parser.parse_args()
    pt100 = args.pt100
    if args.export_history and not pt100:
        parser.error("--export-history requires --pt100")
    sensor = "pt100" if pt100 else "leak_temp"
    weights = (MODEL / "c1.model").read_bytes()
    if hashlib.sha256(weights).hexdigest() != RUN["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    model = lgb.Booster(model_str=weights.decode("utf-8"))
    # The NumPy fit saved positional Column_i names. The frozen manifest holds the mapping.
    ordered = [f for f in RUN["all_columns"] if f in RUN["feature_names"]]
    if (model.num_feature() != len(ordered) or ordered != RUN["feature_names"]
            or set(RUN["case_machines"]) & set(RUN["train_machines"])):
        raise ValueError("Invalid frozen schema or overlapping machines")
    out = MODEL.parent / (time.strftime("%Y%m%d_%H%M%S") + ("_pt100" if pt100 else ""))
    if args.export_history:
        out = MODEL.parent.parent / "first_tire_cooling" / (out.name + "_baseline")
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    LOG.info("Run directory %s", out)
    with ZipFile(out / "source.zip", "x", ZIP_DEFLATED) as archive:
        for p in [*ROOT.glob("*.py"), ROOT / "case_intake.json", MODEL / "run.json"]:
            archive.write(p, p.name)
    results = {}
    for machine in RUN["case_machines"]:
        with np.load(DATA / f"{machine}.npz") as f:
            if pt100 and sensor not in f.files:
                continue
            required = {"barcode", sensor, "pressure", "recipe", "setpoint"}
            if not pt100 or "valve" in f.files:
                required.add("valve")
            missing = sorted(required.difference(f.files))
            if missing or ("leak_temp" if pt100 else "pt100") in f.files:
                results[machine] = dict(missing=missing, pt100_separate="pt100" in f.files)
            else:
                results[machine] = replay(machine, {k: f[k] for k in required}, model, out, sensor,
                                          export_history=args.export_history)
        LOG.info("%s %s", machine, results[machine])
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    record = dict(**CFG, git_base=base, model_sha256=RUN["model_sha256"], sensor=sensor, results=results)
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
