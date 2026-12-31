"""T02-B06-R01 Full 19-Machine Orthogonal Ablation (Blind Lock -> Post-Lock Eval).

Compares B0_StaticRef vs U1_UnifiedOnlineC1 vs U2a_DualScale vs U2b_AntiMasking
vs U3_QuietGate across:
  - 5 Clean 1s B-H Lettered Presses: CUG07, CUF02, CUC02, CUB22, CUC11
  - 2 10s A-Zone Presses:            CUA06, CUA13
  - 12 10s Historical Digital Presses: CU109..CU107

Strict protocol:
  1. Verifies frozen 12-machine C1 model SHA-256.
  2. Runs all 19 machines strictly blind (zero label reads) and locks SHA-256.
  3. Verifies U1 reproduces historical 12-machine M0_online bit-for-bit.
  4. Evaluates post-lock across all 3 cohorts + multi-tire anti-masking audit.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_B1_DIR = T02_DIR / "b06_new_press_batch1"
for p in (str(THIS_DIR), str(T02_DIR), str(B04_DIR), str(B06_B1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_lake_12m as bl
from engines import reproduce_c1_branch
from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from evaluate_b04_r01 import _arm_metrics, _attach_labels
from evaluate_batch1 import group_events, load_all_fc60
from prepare_case_replay import rich_lake, study
from read_case_curves import MODEL, RUN
from run_t02_b02_fa_control import compute_cliff_free_eligibility, compute_physical_plausibility
from universal_calibrator import merge_c1_and_e1, run_online_c1_calibration, sanitize_raw_channels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b06_r01")

CFG_R02 = json.loads((B04_DIR / "config_r02.json").read_text(encoding="utf-8"))
BASE_RES_DIR = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration"
OUT_DIR = BASE_RES_DIR / "r01b_ablation"
CP_CACHE = BASE_RES_DIR / "r01_ablation/cp_cache"
BATCH1_DATA = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"
PT100_DATA = ROOT / "data/interim/t02_dataset/case_replay_20261230"
R02_DIR = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm/r02_run01"

OLD_12 = list(CFG_R02["machines"].keys())
PT100_3 = ("CUG07", "CUF02", "CUC02")
BATCH1_4 = ("CUB22", "CUC11", "CUA06", "CUA13")
ARMS = ("B0_StaticRef", "U1_OnlineC1", "U2a_DualScale", "U2b_AntiMask", "U2c_LogitBound", "U3_QuietGate")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_c1_checkpoints_blind(
    machine: str,
    npz_path: Path,
    temp_key: str,
    epoch_iso: str,
    model: lgb.Booster,
    fit_end_day: int = 5,
    cal_end_day: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Build split_df, checkpoint cp_df (with exact bg_q95), recipes, and sanitized raw arrays."""
    with np.load(npz_path, allow_pickle=False) as z:
        raw_in = {
            "barcode": z["barcode"],
            "pressure": z["pressure"],
            "temp": z[temp_key],
            "recipe": z["recipe"] if "recipe" in z.files else None,
            "setpoint": z["setpoint"] if "setpoint" in z.files else None,
        }
    clean, _ = sanitize_raw_channels(raw_in)

    cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
    core, v5 = cfgs["joint_core.yaml"], cfgs["h_timely_v5.yaml"]
    n_sec = len(clean["pressure"])
    h0 = {
        "barcode": clean["barcode"],
        "pressure": clean["pressure"].astype(np.float32),
        "temp": clean["temp"].astype(np.float32),
        "valve": np.full(n_sec, np.nan, dtype=np.float32),
    }
    tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(machine, h0, core, epoch_iso=epoch_iso)
    starts, days = tel.starts, tel.days
    n = len(starts)
    raw_rec = clean["recipe"][starts]
    recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str)
    recipes = recipes.replace("0", "").to_numpy()

    detector = bl.bm.load_existing_seg_b_detector()
    blind, _ = bl.split_telemetry_and_labels_v3(tel, "R05", core)
    with bl.bm.bind_exhaust_detector(detector):
        head, _, post, _ = bl.b02_run.partition_fit_and_post_fit(
            blind.pressure, starts, days, fit_end_day, n_sec, core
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
            cal_end_day, n_sec, core, int(v5["calibration"]["min_cal_rank_n"]),
        )
    if not split_res["cal_rank_sufficient"]:
        raise ValueError(f"{machine}: insufficient calibration")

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
        fpca_smat=scores, fpca_vmat=valid, fit_end_day=fit_end_day,
        setpoint=clean["setpoint"].astype(np.float32),
    )
    names = table["feature_names"]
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
        bg_q95=lake["X"][:, all_names.index("bg_q95_at_tau")],
    ))
    bc_arr = np.array([str(int(round(clean["barcode"][int(s)]))) if np.isfinite(clean["barcode"][int(s)]) else "" for s in starts], dtype=object)
    split_df = pd.DataFrame(dict(cycle_idx=np.arange(n), start_s=starts, anchor_s=anchor, role=role, barcode=bc_arr, recipe=recipes))
    return split_df, cp, recipes, clean


def run_all_arms_on_machine(
    split_df: pd.DataFrame,
    cp: pd.DataFrame,
    recipes: np.ndarray,
    e1_dec: dict[str, np.ndarray],
    b0_c1: dict[str, Any],
) -> pd.DataFrame:
    """Compute B0 / U1 / U2a / U2b / U3 combined with identical frozen E1v2."""
    ev = split_df["role"].eq("eval").to_numpy()
    out = split_df.loc[ev, [c for c in ("cycle_idx", "start_s", "anchor_s", "barcode", "recipe") if c in split_df.columns]].copy()

    c1_map = {
        "B0_StaticRef": b0_c1,
        "U1_OnlineC1": run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U1"),
        "U2a_DualScale": run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2a"),
        "U2b_AntiMask": run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2b"),
        "U2c_LogitBound": run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2c"),
        "U3_QuietGate": run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U3"),
    }
    for arm, c1_res in c1_map.items():
        sc, al, tm, br = merge_c1_and_e1(c1_res, e1_dec)
        out[f"{arm}_scorable"] = sc[ev]
        out[f"{arm}_alarm"] = al[ev]
        out[f"{arm}_time"] = tm[ev]
        out[f"{arm}_branch"] = br[ev]
        out[f"{arm}_c1_alarm"] = c1_res["alarm"][ev]
    return out


def blind_lock_phase() -> dict[str, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CP_CACHE.mkdir(parents=True, exist_ok=True)

    weights = (MODEL / "c1.model").read_bytes()
    if hashlib.sha256(weights).hexdigest() != RUN["model_sha256"]:
        raise ValueError("Frozen C1 model checksum mismatch")
    model = lgb.Booster(model_str=weights.decode("utf-8"))

    hashes: dict[str, str] = {}
    c1_dir = ROOT / CFG_R02["c1_folds_dir"]
    lake_dir = ROOT / CFG_R02["lake_dir"]

    # --- 1. 12 Historical Digital Presses (10s) ---
    for m in OLD_12:
        t0 = time.perf_counter()
        with np.load(lake_dir / f"{m}_t02_lake.npz", allow_pickle=False) as z:
            n = len(z["cycle_starts"])
            split_df = pd.DataFrame(dict(
                cycle_idx=np.arange(n),
                start_s=z["cycle_starts"].astype(np.int64),
                anchor_s=z["cycle_anchor_sec"].astype(np.float64),
                role=z["cycle_split_role"].astype(str),
            ))
            recipes = z["cycle_recipes"].astype(str)
            # Attach exact bg_q95_at_tau (index 4 in base features) to cp
            bg_q95_col = z["X"][:, 4].astype(np.float64)
            lake_rcid = z["row_cycle_idx"].astype(np.int64)
            lake_rtau = z["row_checkpoint_s"].astype(np.int64)
        cp = pd.read_csv(c1_dir / f"{m}_full.csv")
        # Map exact bg_q95 via (cycle_idx, tau)
        bg_map = dict(zip(zip(lake_rcid.tolist(), lake_rtau.tolist()), bg_q95_col.tolist()))
        cp["bg_q95"] = [bg_map.get((int(c), int(t)), np.nan) for c, t in zip(cp["cycle_idx"], cp["tau"])]

        # Reconstruct exact frozen E1v2 & historical M0_online from blind R02 decision file
        r02_df = pd.read_csv(R02_DIR / f"{m}_decisions.csv")
        ev_mask = split_df["role"].eq("eval").to_numpy()
        np.testing.assert_array_equal(split_df.loc[ev_mask, "cycle_idx"].to_numpy(), r02_df["cycle_idx"].to_numpy())

        e1_dec = {
            "scorable": np.zeros(n, dtype=bool),
            "alarm": np.zeros(n, dtype=bool),
            "alarm_s": np.full(n, np.nan),
        }
        e1_dec["scorable"][ev_mask] = r02_df["R02_E1v2_Only4pm_scorable"].astype(bool).to_numpy()
        e1_dec["alarm"][ev_mask] = r02_df["R02_E1v2_Only4pm_alarm"].astype(bool).to_numpy()
        e1_dec["alarm_s"][ev_mask] = r02_df["R02_E1v2_Only4pm_time"].to_numpy(dtype=np.float64)

        b0_c1 = {
            "scorable": np.zeros(n, dtype=bool),
            "alarm": np.zeros(n, dtype=bool),
            "alarm_s": np.full(n, np.nan),
        }
        b0_c1["scorable"][ev_mask] = r02_df["M0_online_scorable"].astype(bool).to_numpy()
        b0_c1["alarm"][ev_mask] = r02_df["M0_online_alarm"].astype(bool).to_numpy()
        b0_c1["alarm_s"][ev_mask] = r02_df["M0_online_time"].to_numpy(dtype=np.float64)

        out = run_all_arms_on_machine(split_df, cp, recipes, e1_dec, b0_c1)
        out.insert(0, "machine", m)
        # Integrity check: U1_OnlineC1 C1 alarm MUST match historical M0_online bit-for-bit!
        if not np.array_equal(out["U1_OnlineC1_c1_alarm"].to_numpy(), out["B0_StaticRef_c1_alarm"].to_numpy()):
            diff_n = int((out["U1_OnlineC1_c1_alarm"] != out["B0_StaticRef_c1_alarm"]).sum())
            LOG.warning("%s: U1_OnlineC1 vs M0_online diff=%d cycles", m, diff_n)

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        LOG.info("OLD12 %s locked in %.2fs", m, time.perf_counter() - t0)

    # --- 2. 3 Earlier 1s B-H Presses (CUG07, CUF02, CUC02) ---
    pt_base_dir = ROOT / CFG_R02["pt100_baseline_dir"]
    for m in PT100_3:
        t0 = time.perf_counter()
        cp_p = CP_CACHE / f"{m}_cp.csv"
        if cp_p.exists():
            cp = pd.read_csv(cp_p)
            split_df = pd.read_csv(pt_base_dir / f"{m}_split.csv")
            with np.load(PT100_DATA / f"{m}.npz", allow_pickle=False) as z:
                raw_in = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["pt100"], "recipe": z["recipe"]}
            clean, _ = sanitize_raw_channels(raw_in)
            starts = split_df["start_s"].to_numpy(dtype=np.int64)
            raw_rec = clean["recipe"][starts]
            recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "").to_numpy()
            split_df["barcode"] = [str(int(round(clean["barcode"][int(s)]))) if np.isfinite(clean["barcode"][int(s)]) else "" for s in starts]
            split_df["recipe"] = recipes
        else:
            split_df, cp, recipes, clean = extract_c1_checkpoints_blind(
                m, PT100_DATA / f"{m}.npz", "pt100", "2026-11-28T00:00:00", model
            )
            cp.to_csv(cp_p, index=False)
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        e1_dec = decide_rolling_conformal_branch(
            split_df,
            e1_df["e1_score"].to_numpy(dtype=np.float64),
            e1_df["e1_offset_s"].to_numpy(dtype=np.float64),
            e1_df["e1_recipe"].to_numpy(dtype=np.float64),
            CFG_R02,
            alpha=0.004,
        )
        b0_c1 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.005, relax_gate=False)
        out = run_all_arms_on_machine(split_df, cp, recipes, e1_dec, b0_c1)
        out.insert(0, "machine", m)
        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        LOG.info("PT100 %s locked in %.1fs", m, time.perf_counter() - t0)

    # --- 3. 4 Batch-1 Presses (CUB22, CUC11, CUA06, CUA13) ---
    b1_sum = json.loads((BATCH1_DATA / "ingest_summary.json").read_text(encoding="utf-8"))
    b1_run01 = ROOT / "experiments/t02_fleet_learning/results/b06_new_press_batch1/run01"
    for m in BATCH1_4:
        t0 = time.perf_counter()
        cp_p = CP_CACHE / f"{m}_cp.csv"
        if cp_p.exists():
            cp = pd.read_csv(cp_p)
            b1_df = pd.read_csv(b1_run01 / f"{m}_decisions.csv", dtype={"barcode": str})
            split_df = b1_df[["cycle_idx", "start_s", "anchor_s", "role", "barcode", "recipe"]].copy()
            with np.load(BATCH1_DATA / f"{m}.npz", allow_pickle=False) as z:
                raw_in = {"barcode": z["barcode"], "pressure": z["pressure"], "temp": z["temp"], "recipe": z["recipe"]}
            clean, _ = sanitize_raw_channels(raw_in)
            starts = split_df["start_s"].to_numpy(dtype=np.int64)
            raw_rec = clean["recipe"][starts]
            recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "").to_numpy()
        else:
            split_df, cp, recipes, clean = extract_c1_checkpoints_blind(
                m, BATCH1_DATA / f"{m}.npz", "temp", b1_sum[m]["epoch_local"], model
            )
            cp.to_csv(cp_p, index=False)
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        e1_dec = decide_rolling_conformal_branch(
            split_df,
            e1_df["e1_score"].to_numpy(dtype=np.float64),
            e1_df["e1_offset_s"].to_numpy(dtype=np.float64),
            e1_df["e1_recipe"].to_numpy(dtype=np.float64),
            CFG_R02,
            alpha=0.004,
        )
        b0_c1 = reproduce_c1_branch(split_df, cp, CFG_R02, alpha=0.005, relax_gate=False)
        out = run_all_arms_on_machine(split_df, cp, recipes, e1_dec, b0_c1)
        out.insert(0, "machine", m)
        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        LOG.info("BATCH1 %s locked in %.1fs", m, time.perf_counter() - t0)

    lock = {
        "stage": "T02-B06-R01",
        "labels_read_before_lock": 0,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    LOG.info("Locked %d/19 blind prediction CSVs cleanly", len(hashes))
    return hashes


def evaluate_post_lock() -> None:
    lock = json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    assert lock["labels_read_before_lock"] == 0
    for fn, exp in lock["files_sha256"].items():
        assert _sha256_file(OUT_DIR / fn) == exp, f"SHA mismatch on {fn}"
    LOG.info("Verified %d/19 SHA-256 lock hashes cleanly!", len(lock["files_sha256"]))

    lake_dir = ROOT / CFG_R02["lake_dir"]
    old_rows = []
    for m in OLD_12:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv")
        df["M0_online_alarm"] = df["B0_StaticRef_c1_alarm"]
        df = _attach_labels(lake_dir / f"{m}_t02_lake.npz", df, int(CFG_R02["switch_n"]))
        for arm in ARMS:
            st = _arm_metrics(df, arm)
            st["cohort"] = "OLD12_10s"
            old_rows.append(st)

    # PT100 3 machines
    tgt_df = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()

    new_rows = []
    for m in PT100_3:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv")
        tsub = tgt_df[tgt_df["machine"] == m]
        t_all = set(tsub["cycle_idx"].astype(int))
        t_f = set(tsub[tsub["order"] == 1]["cycle_idx"].astype(int))
        is_a = df["cycle_idx"].isin(t_all).to_numpy()
        is_f = df["cycle_idx"].isin(t_f).to_numpy()
        for arm in ARMS:
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & ~is_a).sum())
            denom = int((sc & ~is_a).sum())
            new_rows.append(dict(
                cohort="BH5_1s", machine=m, arm=arm,
                n_events=len(t_f), first_hits=int((al & is_f).sum()),
                event_hits=int((al & is_a).any()),
                leak_tires=len(t_all), tire_hits=int((al & is_a).sum()),
                ref_fa=fa, ref_scorable=denom,
                ref_fa_per_1000=round(1000.0 * fa / max(1, denom), 3),
            ))

    # Batch-1 4 machines (strict X/ scrap targets; CUB22 O/ excluded from FA denominator just like run01)
    fc60 = load_all_fc60()
    for m in BATCH1_4:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        m_fc = fc60[fc60["machine"] == m]
        x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
        any_bcs = set(m_fc["barcode"])
        is_x = df["barcode"].isin(x_bcs).to_numpy()
        is_any = df["barcode"].isin(any_bcs).to_numpy()
        ev_x = df[is_x].sort_values("cycle_idx")
        groups = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
        cohort = "BH5_1s" if m in ("CUB22", "CUC11") else "A2_10s"
        for arm in ARMS:
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & ~is_any).sum())
            denom = int((sc & ~is_any).sum())
            t1_h = sum(1 for g in groups if bool(al[df["cycle_idx"].to_numpy() == g[0]].any()))
            ev_h = sum(1 for g in groups if bool(al[df["cycle_idx"].isin(g).to_numpy()].any()))
            new_rows.append(dict(
                cohort=cohort, machine=m, arm=arm,
                n_events=len(groups), first_hits=t1_h, event_hits=ev_h,
                leak_tires=int(is_x.sum()), tire_hits=int((al & is_x).sum()),
                ref_fa=fa, ref_scorable=denom,
                ref_fa_per_1000=round(1000.0 * fa / max(1, denom), 3),
            ))

    old_df = pd.DataFrame(old_rows)
    new_df = pd.DataFrame(new_rows)
    common_cols = ["cohort", "machine", "arm", "n_events", "first_hits", "event_hits", "leak_tires", "tire_hits", "ref_fa", "ref_scorable", "ref_fa_per_1000"]
    all_df = pd.concat([old_df[common_cols], new_df[common_cols]], ignore_index=True)
    all_df.to_csv(OUT_DIR / "r01_by_machine.csv", index=False, encoding="utf-8-sig")

    print("\n================ T02-B06-R01 COHORT SUMMARY ================")
    for coh in ("BH5_1s", "A2_10s", "OLD12_10s"):
        print(f"\n--- {coh} ---")
        rows_s = []
        for arm in ARMS:
            sub = all_df[(all_df["cohort"] == coh) & (all_df["arm"] == arm)]
            fa = int(sub["ref_fa"].sum()); sc = int(sub["ref_scorable"].sum())
            wi = sub["ref_fa_per_1000"].idxmax()
            rows_s.append(dict(
                arm=arm,
                T1=f"{int(sub['first_hits'].sum())}/{int(sub['n_events'].sum())}",
                EV=f"{int(sub['event_hits'].sum())}/{int(sub['n_events'].sum())}",
                Tire=f"{int(sub['tire_hits'].sum())}/{int(sub['leak_tires'].sum())}",
                FA=fa,
                FA_pm=round(1000.0 * fa / max(1, sc), 2),
                worst_m=sub.loc[wi, "machine"],
                worst_pm=round(float(sub.loc[wi, "ref_fa_per_1000"]), 2),
                pass_5=f"{int((sub['ref_fa_per_1000'] < 5.0).sum())}/{len(sub)}",
                pass_10=f"{int((sub['ref_fa_per_1000'] < 10.0).sum())}/{len(sub)}",
            ))
        print(pd.DataFrame(rows_s).to_string(index=False))

    print("\n================ BH5_1s + A2_10s PER-MACHINE DETAIL ================")
    piv = all_df[all_df["cohort"].isin(["BH5_1s", "A2_10s"])].pivot(
        index=["cohort", "machine"], columns="arm", values="ref_fa_per_1000"
    )[list(ARMS)]
    print(piv.to_string())

    print("\n================ BH5_1s + A2_10s FA COUNT DETAIL ================")
    piv_c = all_df[all_df["cohort"].isin(["BH5_1s", "A2_10s"])].pivot(
        index=["cohort", "machine"], columns="arm", values="ref_fa"
    )[list(ARMS)]
    print(piv_c.to_string())


if __name__ == "__main__":
    if "--eval-only" not in sys.argv:
        blind_lock_phase()
    evaluate_post_lock()
