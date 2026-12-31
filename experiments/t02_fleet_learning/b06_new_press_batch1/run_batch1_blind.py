"""Strictly blind zero-retraining transfer & 200C-regime runner for Batch-1 5 new presses.

Iron rule: labels_read_before_lock = 0.
- External 60C presses (fit5d_temp_med < 120C): exact frozen 12-machine C1 model
  (SHA-256 verified) + frozen T02-B04-R02 Engine 1 v2 (R02_Online_Main, M0_5pm,
  R02_E1v2_Only4pm, R02_NP10_Split64). Zero retraining, zero threshold tuning.
- Internal 200C presses (fit5d_temp_med >= 150C): strictly causal internal-deficit
  branch (charging thermal deficit + exhaust blowdown fast-cooling) with blind
  downtime-restart guard and CausalRollingConformal.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
for p in (str(T02_DIR), str(B04_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_lake_12m as bl
from engines import _robust_med_mad, reproduce_c1_branch
from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from prepare_case_replay import rich_lake, study
from read_case_curves import MODEL, RUN
from run_t02_b02_fa_control import compute_cliff_free_eligibility, compute_physical_plausibility

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("run_batch1_blind")

DATA_DIR = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"
OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_new_press_batch1/run01"
CFG_R02 = json.loads((B04_DIR / "config_r02.json").read_text(encoding="utf-8"))

FIT_END_DAY = 5
CAL_END_DAY = 8


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_two(
    c1_sc: np.ndarray, c1_al: np.ndarray, c1_t: np.ndarray,
    e1_sc: np.ndarray, e1_al: np.ndarray, e1_t: np.ndarray,
    name_a: str = "c1", name_b: str = "early_v2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc = c1_sc | e1_sc
    t_a = np.where(c1_al, c1_t, np.inf)
    t_b = np.where(e1_al, e1_t, np.inf)
    al = c1_al | e1_al
    b_first = e1_al & (t_b < t_a)
    tm = np.where(al, np.fmin(t_a, t_b), np.nan)
    br = np.where(b_first, name_b, np.where(c1_al, name_a, ""))
    return sc, al, tm, br


def _cycle_faw_stats(faw: np.ndarray, starts: np.ndarray, total_len: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(starts)
    has_faw = np.zeros(n, dtype=bool)
    first_faw = np.full(n, np.nan)
    for i, s0 in enumerate(starts):
        s1 = int(starts[i + 1]) if i + 1 < n else total_len
        seg = faw[int(s0) : s1]
        hit = np.flatnonzero(seg > 0.5)
        if hit.size:
            has_faw[i] = True
            first_faw[i] = float(int(s0) + int(hit[0]))
    return has_faw, first_faw


def _cycle_barcodes_and_recipes(barcode: np.ndarray, recipe: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bc_arr = np.empty(len(starts), dtype=object)
    rec_arr = np.empty(len(starts), dtype=np.float64)
    for i, s0 in enumerate(starts):
        s0 = int(s0)
        b = barcode[s0]
        bc_arr[i] = str(int(round(b))) if np.isfinite(b) else ""
        rec_arr[i] = float(recipe[s0]) if np.isfinite(recipe[s0]) else np.nan
    return bc_arr, rec_arr


def run_external_60c(machine: str, info: dict, model: lgb.Booster, out_dir: Path) -> dict[str, Any]:
    """Exact zero-retraining blind transfer of frozen C1 + R02_Online_Main."""
    t0 = time.perf_counter()
    with np.load(DATA_DIR / f"{machine}.npz", allow_pickle=False) as z:
        inputs = {k: z[k] for k in z.files}

    cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
    core, v5 = cfgs["joint_core.yaml"], cfgs["h_timely_v5.yaml"]
    n_sec = len(inputs["pressure"])
    h0 = {
        "barcode": inputs["barcode"],
        "pressure": inputs["pressure"],
        "temp": inputs["temp"],
        "valve": np.full(n_sec, np.nan, dtype=np.float32),
    }
    tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(
        machine, h0, core, epoch_iso=info["epoch_local"]
    )
    starts, days = tel.starts, tel.days
    n = len(starts)
    raw_rec = inputs["recipe"][starts]
    recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str)
    recipes = recipes.replace("0", "").to_numpy()

    detector = bl.bm.load_existing_seg_b_detector()
    blind, _ = bl.split_telemetry_and_labels_v3(tel, "R05", core)
    with bl.bm.bind_exhaust_detector(detector):
        head, _, post, _ = bl.b02_run.partition_fit_and_post_fit(
            blind.pressure, starts, days, FIT_END_DAY, n_sec, core
        )
        fit, _ = bl.apply_fit_head_integrity_gate(
            head, starts, blind.pressure, detector, core, min_fit_t0_s=450
        )
        _, ids, anchors, sm, vm, _ = bl.bm.score_cycles_with_fit(
            blind, "R05", 1, fit, np.ones(n, dtype=bool), core, v5
        )
        use = post[ids]
        post_ids = ids[use]
        split_res = bl.b02_run.select_calibration_split(
            blind.pressure, starts, days, post_ids, bl._h0_matrix_max(sm[use], vm[use]),
            CAL_END_DAY, n_sec, core, int(v5["calibration"]["min_cal_rank_n"]),
        )
    if not split_res["cal_rank_sufficient"]:
        raise ValueError(f"{machine}: insufficient calibration ({split_res})")

    role = np.full(n, "excluded", dtype="<U8")
    role[fit] = "fit"
    role[post_ids[split_res["cal_submask"]]] = "cal"
    role[post_ids[split_res["eval_submask"]]] = "eval"

    anchor = np.full(n, np.nan)
    scores = np.full((n, sm.shape[1]), np.nan)
    valid = np.zeros((n, vm.shape[1]), dtype=bool)
    anchor[ids], scores[ids], valid[ids] = anchors, sm, vm

    table = bl.build_machine_causal_feature_table(
        machine=machine, temp=tel.temp, pressure=tel.pressure, valve=tel.valve,
        starts=starts, days=days, anchor_sec=anchor, recipes=recipes,
        fpca_smat=scores, fpca_vmat=valid, fit_end_day=FIT_END_DAY,
        setpoint=inputs["setpoint"],
    )
    names = table["feature_names"]
    if names + list(study.EXTRA_FEATURE_NAMES) != RUN["all_columns"]:
        raise ValueError("Feature schema mismatch against frozen C1 model")

    lake = rich_lake(tel, dict(
        row_cycle_idx=table["cycle_idx"], row_checkpoint_s=table["checkpoint_s"],
        X=table["X"], W=table["W"], cycle_starts=starts, cycle_anchor_sec=anchor,
        cycle_recipes=recipes, cycle_split_role=role, cycle_is_ref=np.zeros(n, bool),
        cycle_is_leak=np.zeros(n, bool), cycle_event_ids=np.full(n, ""),
    ), names)
    cols = [RUN["all_columns"].index(f) for f in RUN["feature_names"]]
    raw_scores = model.predict(lake["X"][:, cols], raw_score=True)

    all_names = RUN["all_columns"]
    cp = pd.DataFrame(dict(
        cycle_idx=lake["row_cycle_idx"],
        tau=lake["row_checkpoint_s"],
        score=raw_scores,
        eligible=compute_cliff_free_eligibility(lake["X"], all_names),
        physical=compute_physical_plausibility(lake["X"], all_names),
        rise=lake["X"][:, all_names.index("rise_max_upto_tau")],
        excess=lake["X"][:, all_names.index("excess_max_q95env")],
    ))
    split_df = pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=starts, anchor_s=anchor, role=role))

    # Frozen Engine 1 v2
    raw_e1 = {
        "temp": inputs["temp"].astype(np.float64),
        "pressure": inputs["pressure"].astype(np.float64),
        "barcode": inputs["barcode"].astype(np.float64),
        "recipe": inputs["recipe"].astype(np.float64),
    }
    e1 = hot_start_early_cooling_v2(split_df, raw_e1, CFG_R02)
    s_e1 = e1["e1_score"].to_numpy(dtype=np.float64)
    off_e1 = e1["e1_offset_s"].to_numpy(dtype=np.float64)
    rec_e1 = e1["e1_recipe"].to_numpy(dtype=np.float64)

    m0_5 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.005, relax_gate=False)
    c1_6 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.006, relax_gate=False)
    e1_4 = decide_rolling_conformal_branch(split_df, s_e1, off_e1, rec_e1, CFG_R02, alpha=0.004)

    f_main = _merge_two(m0_5["scorable"], m0_5["alarm"], m0_5["alarm_s"], e1_4["scorable"], e1_4["alarm"], e1_4["alarm_s"])
    f_64 = _merge_two(c1_6["scorable"], c1_6["alarm"], c1_6["alarm_s"], e1_4["scorable"], e1_4["alarm"], e1_4["alarm_s"])

    bc_arr, rec_num = _cycle_barcodes_and_recipes(inputs["barcode"], inputs["recipe"], starts)
    faw_al, faw_t = _cycle_faw_stats(inputs["faw"], starts, n_sec)

    out_df = split_df.copy()
    out_df.insert(0, "machine", machine)
    out_df["day"] = days
    out_df["barcode"] = bc_arr
    out_df["recipe"] = rec_num
    out_df["faw_alarm"] = faw_al
    out_df["faw_time"] = faw_t
    out_df["e1_t_init"] = e1["e1_t_init"].to_numpy()
    out_df["e1_t_later"] = e1["e1_t_later"].to_numpy()
    out_df["e1_drop_c"] = e1["e1_drop_c"].to_numpy()
    out_df["e1_gate_pass"] = e1["e1_gate_pass"].to_numpy()
    out_df["e1_score"] = s_e1
    out_df["e1_thr_4pm"] = e1_4["threshold"]

    for tag, (sc_a, al_a, tm_a, br_a) in [
        ("M0_5pm", (m0_5["scorable"], m0_5["alarm"], m0_5["alarm_s"], np.where(m0_5["alarm"], "c1", ""))),
        ("R02_E1v2_Only4pm", (e1_4["scorable"], e1_4["alarm"], e1_4["alarm_s"], np.where(e1_4["alarm"], "early_v2", ""))),
        ("R02_Online_Main", f_main),
        ("R02_NP10_Split64", f_64),
    ]:
        out_df[f"{tag}_scorable"] = sc_a
        out_df[f"{tag}_alarm"] = al_a
        out_df[f"{tag}_time"] = tm_a
        out_df[f"{tag}_branch"] = br_a

    p_out = out_dir / f"{machine}_decisions.csv"
    out_df.to_csv(p_out, index=False, encoding="utf-8")
    ev = role == "eval"
    meta = {
        "machine": machine,
        "regime": "external_60c",
        "temp_tag": info["temp_tag"],
        "temp_cadence_s": info["temp_cadence"]["median_gap_s"],
        "cycles_total": n,
        "fit": int((role == "fit").sum()),
        "cal": int((role == "cal").sum()),
        "eval": int(ev.sum()),
        "cal_end_day_eff": float(split_res["cal_end_day_effective"]),
        "e1_active": bool(e1_4["active"]),
        "e1_cal_n": int(e1_4["n_cal"]),
        "c1_thr_5pm": float(m0_5["threshold"]),
        "eval_faw_alarms": int(faw_al[ev].sum()),
        "eval_m0_alarms": int(m0_5["alarm"][ev].sum()),
        "eval_r02_alarms": int(f_main[1][ev].sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "file": p_out.name,
        "sha256": _sha256_file(p_out),
    }
    LOG.info(
        "%s [external_60c] done in %.1fs | eval=%d | FAW=%d | M0=%d | R02=%d (e1_active=%s, cal_n=%d)",
        machine, meta["elapsed_s"], meta["eval"], meta["eval_faw_alarms"],
        meta["eval_m0_alarms"], meta["eval_r02_alarms"], meta["e1_active"], meta["e1_cal_n"],
    )
    return meta


def run_internal_200c(machine: str, info: dict, out_dir: Path) -> dict[str, Any]:
    """Strictly causal 200C internal-medium thermal-deficit branch (e.g. CUK19)."""
    t0 = time.perf_counter()
    with np.load(DATA_DIR / f"{machine}.npz", allow_pickle=False) as z:
        inputs = {k: z[k] for k in z.files}

    cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
    core = cfgs["joint_core.yaml"]
    n_sec = len(inputs["pressure"])
    h0 = {
        "barcode": inputs["barcode"],
        "pressure": inputs["pressure"],
        "temp": inputs["temp"],
        "valve": np.full(n_sec, np.nan, dtype=np.float32),
    }
    tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(
        machine, h0, core, epoch_iso=info["epoch_local"]
    )
    starts, days = tel.starts, tel.days
    n = len(starts)
    temp = inputs["temp"].astype(np.float64)
    pressure = inputs["pressure"].astype(np.float64)
    recipe = inputs["recipe"].astype(np.float64)
    barcode = inputs["barcode"].astype(np.float64)

    # Chronological split: day < 5 = fit, 5 <= day < 8 = cal, day >= 8 = eval (exact same contract!)
    role = np.where(days < FIT_END_DAY, "fit", np.where(days < CAL_END_DAY, "cal", "eval"))

    mad_factor = float(CFG_R02["mad_factor"])
    hist_lat: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=300))
    hist_init: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=300))
    hist_exh: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=300))
    hist_pre: dict[float, deque[float]] = defaultdict(lambda: deque(maxlen=300))

    s_chg = np.full(n, np.nan)
    off_chg = np.full(n, np.nan)
    s_exh = np.full(n, np.nan)
    off_exh = np.full(n, np.nan)
    anchor_arr = np.full(n, np.nan)
    t_lat30_arr = np.full(n, np.nan)
    exh_drop_arr = np.full(n, np.nan)
    gap_prev_arr = np.full(n, np.nan)

    prev_end_s = -1
    for i, s0 in enumerate(starts):
        s0 = int(s0)
        s1 = int(starts[i + 1]) if i + 1 < n else n_sec
        # Estimate actual active cycle end (last high-pressure + 90s) for true downtime gap
        seg_p = pressure[s0:s1]
        seg_t = temp[s0:s1]
        rid = float(recipe[s0]) if np.isfinite(recipe[s0]) else np.nan
        gap_s = float(s0 - prev_end_s) if prev_end_s >= 0 else 0.0
        gap_prev_arr[i] = gap_s
        # Update prev_end_s to last pressure > 2 bar + 60s (or s1 if short)
        hp = np.flatnonzero(seg_p > 2.0)
        cur_active_end = (s0 + int(hp[-1]) + 60) if hp.size else s0
        prev_end_s = min(s1, cur_active_end)

        if not np.isfinite(rid) or rid <= 0.0:
            continue

        # 1) Charging thermal deficit at P >= 16 bar + [0..30s]
        h_arr = np.flatnonzero(seg_p[: min(len(seg_p), 150)] >= 16.0)
        h16 = int(h_arr[0]) if h_arr.size else -1
        if h16 >= 10 and h16 + 30 <= len(seg_t):
            w_init = min(15, h16)
            t_init = float(np.nanmedian(seg_t[:w_init]))
            lat_seg = seg_t[h16 : h16 + 30]
            if np.isfinite(t_init) and int(np.isfinite(lat_seg).sum()) >= 27:
                t_lat30 = float(np.nanmedian(lat_seg))
                t_lat30_arr[i] = t_lat30
                off_chg[i] = float(h16 + 29)
                cnt = len(hist_lat[rid])
                if cnt >= 20:
                    arr_l = np.fromiter(hist_lat[rid], dtype=np.float64, count=cnt)
                    arr_i = np.fromiter(hist_init[rid], dtype=np.float64, count=cnt)
                    med_l, sc_l = _robust_med_mad(arr_l, mad_factor, 0.25)
                    med_i, sc_i = _robust_med_mad(arr_i, mad_factor, 3.0)
                    # Blind downtime / cold-restart guard: ignore restarts after >30 min stoppage or severe cold initial mold
                    cold_restart = (gap_s > 1800.0) or (t_init < med_i - 3.5 * sc_i)
                    if cold_restart:
                        s_chg[i] = 0.0
                    else:
                        s_chg[i] = max(0.0, float((med_l - t_lat30) / sc_l))
                # Only update clean normal history (skip extreme cold restarts)
                if gap_s <= 1800.0 and t_lat30 > 185.0:
                    hist_lat[rid].append(t_lat30)
                    hist_init[rid].append(t_init)

        # 2) Exhaust blowdown fast-cooling deficit at P < 8 bar + [15..26s]
        if h16 >= 10 and len(seg_p) > h16 + 220:
            drop_arr = np.flatnonzero(seg_p[h16 + 200 :] < 8.0)
            if drop_arr.size:
                a = h16 + 200 + int(drop_arr[0])
                anchor_arr[i] = float(s0 + a)
                if a >= 45 and a + 26 <= len(seg_t):
                    pre_seg = seg_t[a - 40 : a - 10]
                    post_seg = seg_t[a + 15 : a + 26]
                    if int(np.isfinite(pre_seg).sum()) >= 20 and int(np.isfinite(post_seg).sum()) >= 9:
                        t_pre = float(np.nanmedian(pre_seg))
                        e_drop = float(np.nanmean(post_seg) - t_pre)  # negative, e.g. -60C
                        exh_drop_arr[i] = e_drop
                        off_exh[i] = float(a + 25)
                        cnt_e = len(hist_exh[rid])
                        if cnt_e >= 20:
                            arr_e = np.fromiter(hist_exh[rid], dtype=np.float64, count=cnt_e)
                            arr_p = np.fromiter(hist_pre[rid], dtype=np.float64, count=cnt_e)
                            med_e, sc_e = _robust_med_mad(arr_e, mad_factor, 1.5)
                            med_p, sc_p = _robust_med_mad(arr_p, mad_factor, 0.5)
                            cold_pre = (gap_s > 1800.0) or (t_pre < med_p - 3.5 * sc_p)
                            if cold_pre:
                                s_exh[i] = 0.0
                            else:
                                # More negative e_drop than med_e => positive anomaly score
                                s_exh[i] = max(0.0, float((med_e - e_drop) / sc_e))
                        if gap_s <= 1800.0 and t_pre > 180.0:
                            hist_exh[rid].append(e_drop)
                            hist_pre[rid].append(t_pre)

    split_df = pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=starts, anchor_s=anchor_arr, role=role))
    rec_num = np.array([float(recipe[int(s)]) if np.isfinite(recipe[int(s)]) else np.nan for s in starts])

    chg_4 = decide_rolling_conformal_branch(split_df, s_chg, off_chg, rec_num, CFG_R02, alpha=0.004)
    exh_4 = decide_rolling_conformal_branch(split_df, s_exh, off_exh, rec_num, CFG_R02, alpha=0.004)
    chg_25 = decide_rolling_conformal_branch(split_df, s_chg, off_chg, rec_num, CFG_R02, alpha=0.0025)
    exh_25 = decide_rolling_conformal_branch(split_df, s_exh, off_exh, rec_num, CFG_R02, alpha=0.0025)
    dual_5 = _merge_two(
        chg_25["scorable"], chg_25["alarm"], chg_25["alarm_s"],
        exh_25["scorable"], exh_25["alarm"], exh_25["alarm_s"],
        name_a="int200_chg", name_b="int200_exh",
    )

    bc_arr, _ = _cycle_barcodes_and_recipes(inputs["barcode"], inputs["recipe"], starts)
    faw_al, faw_t = _cycle_faw_stats(inputs["faw"], starts, n_sec)

    out_df = split_df.copy()
    out_df.insert(0, "machine", machine)
    out_df["day"] = days
    out_df["barcode"] = bc_arr
    out_df["recipe"] = rec_num
    out_df["faw_alarm"] = faw_al
    out_df["faw_time"] = faw_t
    out_df["gap_prev_s"] = gap_prev_arr
    out_df["t_lat30"] = t_lat30_arr
    out_df["exh_drop_e15_25"] = exh_drop_arr
    out_df["z_chg"] = s_chg
    out_df["z_exh"] = s_exh
    out_df["thr_chg_4pm"] = chg_4["threshold"]
    out_df["thr_exh_4pm"] = exh_4["threshold"]

    for tag, (sc_a, al_a, tm_a, br_a) in [
        ("Int200_Charge4pm", (chg_4["scorable"], chg_4["alarm"], chg_4["alarm_s"], np.where(chg_4["alarm"], "int200_chg", ""))),
        ("Int200_Exh4pm", (exh_4["scorable"], exh_4["alarm"], exh_4["alarm_s"], np.where(exh_4["alarm"], "int200_exh", ""))),
        ("R02_Online_Main", dual_5),
    ]:
        out_df[f"{tag}_scorable"] = sc_a
        out_df[f"{tag}_alarm"] = al_a
        out_df[f"{tag}_time"] = tm_a
        out_df[f"{tag}_branch"] = br_a

    p_out = out_dir / f"{machine}_decisions.csv"
    out_df.to_csv(p_out, index=False, encoding="utf-8")
    ev = role == "eval"
    meta = {
        "machine": machine,
        "regime": "internal_200c",
        "temp_tag": info["temp_tag"],
        "temp_cadence_s": info["temp_cadence"]["median_gap_s"],
        "cycles_total": n,
        "fit": int((role == "fit").sum()),
        "cal": int((role == "cal").sum()),
        "eval": int(ev.sum()),
        "chg_active": bool(chg_4["active"]),
        "exh_active": bool(exh_4["active"]),
        "eval_faw_alarms": int(faw_al[ev].sum()),
        "eval_chg_alarms": int(chg_4["alarm"][ev].sum()),
        "eval_exh_alarms": int(exh_4["alarm"][ev].sum()),
        "eval_r02_alarms": int(dual_5[1][ev].sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "file": p_out.name,
        "sha256": _sha256_file(p_out),
    }
    LOG.info(
        "%s [internal_200c] done in %.1fs | eval=%d | FAW=%d | Chg4=%d | Exh4=%d | Dual5=%d",
        machine, meta["elapsed_s"], meta["eval"], meta["eval_faw_alarms"],
        meta["eval_chg_alarms"], meta["eval_exh_alarms"], meta["eval_r02_alarms"],
    )
    return meta


def main() -> int:
    summary = json.loads((DATA_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run dir: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and SHA-256 verify frozen 12-machine C1 model
    weights = (MODEL / "c1.model").read_bytes()
    actual_sha = hashlib.sha256(weights).hexdigest()
    if actual_sha != RUN["model_sha256"]:
        raise ValueError(f"Frozen C1 model checksum mismatch: {actual_sha}")
    model = lgb.Booster(model_str=weights.decode("utf-8"))
    LOG.info("Verified frozen 12-machine C1 model SHA-256: %s", actual_sha[:16])

    hashes: dict[str, str] = {}
    all_meta: dict[str, Any] = {}
    for machine, info in summary.items():
        if info["auto_regime"] == "external_60c":
            m = run_external_60c(machine, info, model, OUT_DIR)
        else:
            m = run_internal_200c(machine, info, OUT_DIR)
        hashes[m["file"]] = m["sha256"]
        all_meta[machine] = m

    lock = {
        "stage": "T02-B06-Batch1",
        "labels_read_before_lock": 0,
        "frozen_c1_model_sha256": actual_sha,
        "fit_end_day": FIT_END_DAY,
        "cal_end_day": CAL_END_DAY,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    (OUT_DIR / "run_meta.json").write_text(json.dumps(all_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Locked %d blind prediction CSVs at %s (labels_read_before_lock=0)", len(hashes), OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
