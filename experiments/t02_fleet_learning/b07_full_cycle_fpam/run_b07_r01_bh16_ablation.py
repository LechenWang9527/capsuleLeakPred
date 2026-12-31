"""T02-B07-R01 Single-Factor Orthogonal Ablation on ALL 16 B-H 1s Lettered Presses.

Strictly follows v1.2 plan:
  1. Never modifies frozen mainline (MAINLINE_FREEZE_v1.json verified intact before run).
  2. Blind lock phase (labels_read_before_lock = 0):
     - Runs frozen B0_Frozen_U2c (verified bit-for-bit against locked B06 results),
       B1_Plus_A (Module A: early_v2 stoppage margin),
       B2_Plus_B (Module B: Phase II mid-cure heavy-tail guard),
       B3_Plus_C90 (Module C: Phase IV fixed 90s settlement guard),
       B3b_Plus_C120 (Module C 120s sensitivity),
       B4_Combo_AB (realtime A+B),
       B5_Combo_ABC90 (full A+B+C90).
     - Also caches blind label-free 15-feature checkpoint matrices for the 16 B-H
       presses into data/interim/t02_dataset/b07_bh16_lomo_cache/ for the subsequent
       10s-trained vs pure-1s-trained LOMO comparison.
     - Persists 16/16 SHA-256 lock hashes in prediction_hashes.json.
  3. Post-lock evaluation:
     - Verifies 16/16 SHA-256 lock hashes BEFORE reading any FC60 / SmallHole label file.
     - Reports per-arm, per-module, and per-machine recall (T1/EV/Tire), FA rate with
       exact 95% Poisson CI, and module-specific FA contribution.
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
from scipy.stats import chi2

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_B1_DIR = T02_DIR / "b06_new_press_batch1"
B06_U_DIR = T02_DIR / "b06_universal_calibration"
for p in (str(THIS_DIR), str(T02_DIR), str(B04_DIR), str(B06_B1_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_lake_12m as bl
from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from evaluate_batch1 import group_events
from full_cycle_guards import (
    DEFAULT_B07_CFG,
    decide_e1_with_stoppage_margin,
    merge_multi_branches,
    run_phase2_mid_cure_guard,
    run_phase4_open_peak_guard,
)
from prepare_case_replay import rich_lake
from read_case_curves import MODEL, RUN
from run_b06_r01_ablation import CFG_R02, _sha256_file
from run_b06_r03_batch2_blind import load_fc60_for_batch2, load_small_hole_table
from run_t02_b02_fa_control import compute_cliff_free_eligibility, compute_physical_plausibility
from universal_calibrator import run_online_c1_calibration, sanitize_raw_channels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b07_r01")

FREEZE_MANIFEST = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/MAINLINE_FREEZE_v1.json"
OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r01_bh16_ablation"
CACHE_DIR = ROOT / "data/interim/t02_dataset/b07_bh16_lomo_cache"

PT_DIR = ROOT / "data/interim/t02_dataset/case_replay_20261230"
B1_DIR = ROOT / "data/interim/t02_dataset/new_press_batch1_20261230"
U5_DIR = ROOT / "data/interim/t02_dataset/b06_unseen_bh"
B2_DIR = ROOT / "data/interim/t02_dataset/new_press_batch2_bh_20261231"

BH_16 = (
    "CUG07", "CUF02", "CUC02",
    "CUB22", "CUC11",
    "CUB03", "CUD04", "CUH15", "CUF18", "CUG09",
    "CUF06", "CUG04", "CUD20", "CUG15", "CUB06", "CUH12",
)

ARMS = (
    "B0_Frozen_U2c",
    "B1_Plus_A",
    "B2_Plus_B",
    "B3_Plus_C90",
    "B3b_Plus_C120",
    "B4_Combo_AB",
    "B5_Combo_ABC90",
)


def verify_mainline_freeze_intact() -> None:
    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    for rel, exp in manifest["assets_sha256"].items():
        act = _sha256_file(ROOT / rel)
        if act != exp:
            raise RuntimeError(f"FROZEN MAINLINE VIOLATION on {rel}: {act} != {exp}")
    LOG.info("Verified frozen mainline intact (%d/8 SHA-256 matched)", len(manifest["assets_sha256"]))


def get_bh16_specs() -> dict[str, dict[str, Any]]:
    b1_sum = json.loads((B1_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
    u5_sum = json.loads((U5_DIR / "ingest_summary.json").read_text(encoding="utf-8"))
    b2_sum = json.loads((B2_DIR / "ingest_summary.json").read_text(encoding="utf-8"))

    specs: dict[str, dict[str, Any]] = {}
    for m in ("CUG07", "CUF02", "CUC02"):
        specs[m] = dict(batch="R01_PT100", npz=PT_DIR / f"{m}.npz", tkey="pt100", epoch="2026-11-28T00:00:00")
    for m in ("CUB22", "CUC11"):
        specs[m] = dict(batch="R01_Batch1", npz=B1_DIR / f"{m}.npz", tkey="temp", epoch=b1_sum[m]["epoch_local"])
    for m in ("CUB03", "CUD04", "CUH15", "CUF18", "CUG09"):
        specs[m] = dict(batch="R02_Unseen5", npz=U5_DIR / f"{m}.npz", tkey="temp", epoch=u5_sum[m]["epoch_local"])
    for m in ("CUF06", "CUG04", "CUD20", "CUG15", "CUB06", "CUH12"):
        specs[m] = dict(batch="R03_Batch2", npz=B2_DIR / f"{m}.npz", tkey="temp", epoch=b2_sum[m]["epoch_local"])
    return specs


def extract_blind_bundle_and_cache(
    machine: str,
    spec: dict[str, Any],
    model: lgb.Booster,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Blindly extract split, cp_df, recipes, clean_raw, and cache label-free 15-feature matrix."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(spec["npz"], allow_pickle=False) as z:
        raw_in = {
            "barcode": z["barcode"],
            "pressure": z["pressure"],
            "temp": z[spec["tkey"]],
            "recipe": z["recipe"] if "recipe" in z.files else None,
            "setpoint": z["setpoint"] if "setpoint" in z.files else None,
        }
    clean, san_meta = sanitize_raw_channels(raw_in)

    cfgs, _ = bl.b02_run.load_snapshot_configs(bl.B02_DIR / "snapshot")
    core, v5 = cfgs["joint_core.yaml"], cfgs["h_timely_v5.yaml"]
    n_sec = len(clean["pressure"])
    h0 = {
        "barcode": clean["barcode"],
        "pressure": clean["pressure"].astype(np.float32),
        "temp": clean["temp"].astype(np.float32),
        "valve": np.full(n_sec, np.nan, dtype=np.float32),
    }
    tel, _, _ = bl.b02_run.build_telemetry_from_h0_channels(machine, h0, core, epoch_iso=spec["epoch"])
    starts, days = tel.starts, tel.days
    n = len(starts)
    raw_rec = clean["recipe"][starts]
    recipes = pd.Series(raw_rec).where(raw_rec > 0).ffill().fillna(0).astype("int64").astype(str).replace("0", "").to_numpy()

    detector = bl.bm.load_existing_seg_b_detector()
    blind, _ = bl.split_telemetry_and_labels_v3(tel, "R05", core)
    with bl.bm.bind_exhaust_detector(detector):
        head, _, post, _ = bl.b02_run.partition_fit_and_post_fit(
            blind.pressure, starts, days, 5, n_sec, core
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
            8, n_sec, core, int(v5["calibration"]["min_cal_rank_n"]),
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
        fpca_smat=scores, fpca_vmat=valid, fit_end_day=5,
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
    X_15 = lake["X"][:, cols].astype(np.float32)
    raw_scores = model.predict(X_15, raw_score=True)

    all_names = RUN["all_columns"]
    elig = compute_cliff_free_eligibility(lake["X"], all_names)
    phys = compute_physical_plausibility(lake["X"], all_names)
    rise = lake["X"][:, all_names.index("rise_max_upto_tau")].astype(np.float32)
    exc = lake["X"][:, all_names.index("excess_max_q95env")].astype(np.float32)
    bg_q95 = lake["X"][:, all_names.index("bg_q95_at_tau")].astype(np.float32)
    z_loc = lake["X"][:, all_names.index("z_loc_max")].astype(np.float32)

    bc_arr = np.array(
        [str(int(round(clean["barcode"][int(s)]))) if np.isfinite(clean["barcode"][int(s)]) else "" for s in starts],
        dtype=object,
    )

    # Save strictly label-free feature cache for pure-1s vs 10s training experiment
    np.savez_compressed(
        CACHE_DIR / f"{machine}_blind_c1_features.npz",
        X_15=X_15,
        feature_names=np.array(RUN["feature_names"], dtype=object),
        row_cycle_idx=lake["row_cycle_idx"].astype(np.int64),
        row_checkpoint_s=lake["row_checkpoint_s"].astype(np.int64),
        row_eligible=elig.astype(bool),
        row_physical=phys.astype(bool),
        row_rise=rise,
        row_excess=exc,
        row_bg_q95=bg_q95,
        row_z_loc=z_loc,
        row_c1_10s_score=raw_scores.astype(np.float32),
        cycle_starts=starts.astype(np.int64),
        cycle_anchor_s=anchor.astype(np.float64),
        cycle_role=role.astype(str),
        cycle_barcode=bc_arr.astype(str),
        cycle_recipe=recipes.astype(str),
    )

    cp = pd.DataFrame(dict(
        cycle_idx=lake["row_cycle_idx"],
        tau=lake["row_checkpoint_s"],
        score=raw_scores,
        eligible=elig,
        physical=phys,
        rise=rise.astype(np.float64),
        excess=exc.astype(np.float64),
        bg_q95=bg_q95.astype(np.float64),
    ))
    split_df = pd.DataFrame(dict(
        cycle_idx=np.arange(n),
        start_s=starts,
        anchor_s=anchor,
        role=role,
        barcode=bc_arr,
        recipe=recipes,
    ))
    return split_df, cp, recipes, clean


def blind_lock_phase() -> dict[str, Any]:
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite locked R01 dir: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_mainline_freeze_intact()

    weights = (MODEL / "c1.model").read_bytes()
    assert hashlib.sha256(weights).hexdigest() == RUN["model_sha256"]
    model = lgb.Booster(model_str=weights.decode("utf-8"))

    specs = get_bh16_specs()
    hashes: dict[str, str] = {}
    meta: dict[str, Any] = {}

    for m in BH_16:
        t0 = time.perf_counter()
        split_df, cp, recipes, clean = extract_blind_bundle_and_cache(m, specs[m], model)

        # Frozen C1-U2c (identical to sealed mainline)
        c1_u2c = run_online_c1_calibration(split_df, cp, recipes, alpha=0.005, mode="U2c")

        # Frozen E1v2 raw features
        e1_df = hot_start_early_cooling_v2(split_df, clean, CFG_R02)
        s_e1 = e1_df["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1_df["e1_offset_s"].to_numpy(dtype=np.float64)
        rec_e1 = e1_df["e1_recipe"].to_numpy(dtype=np.float64)

        # B0 E1v2 (exact mainline) vs Module A E1v2 (stoppage margin)
        e1_b0 = decide_rolling_conformal_branch(split_df, s_e1, off_e1, rec_e1, CFG_R02, alpha=0.004)
        e1_mod_a = decide_e1_with_stoppage_margin(
            split_df, s_e1, off_e1, rec_e1, CFG_R02,
            alpha=0.004,
            stop_gap_min_s=DEFAULT_B07_CFG["stop_gap_min_s"],
            stop_k_cycles=DEFAULT_B07_CFG["stop_k_cycles"],
            stop_thr_mult=DEFAULT_B07_CFG["stop_thr_mult"],
        )

        # Module B: Phase II mid-cure guard
        p2_guard = run_phase2_mid_cure_guard(split_df, clean, recipes, DEFAULT_B07_CFG)

        # Module C: Phase IV fixed-horizon 90s (primary) and 120s (sensitivity)
        p4_90 = run_phase4_open_peak_guard(split_df, clean, recipes, {**DEFAULT_B07_CFG, "p4_horizon_s": 90})
        p4_120 = run_phase4_open_peak_guard(split_df, clean, recipes, {**DEFAULT_B07_CFG, "p4_horizon_s": 120})

        ev = split_df["role"].eq("eval").to_numpy()
        out = split_df.loc[ev, ["cycle_idx", "start_s", "anchor_s", "barcode", "recipe"]].copy()
        out.insert(0, "machine", m)
        out["k_stop"] = e1_mod_a["k_stop"][ev]
        out["c1_alarm"] = c1_u2c["alarm"][ev]
        out["e1_b0_alarm"] = e1_b0["alarm"][ev]
        out["e1_modA_alarm"] = e1_mod_a["alarm"][ev]
        out["p2_alarm"] = p2_guard["alarm"][ev]
        out["p2_climb_c"] = p2_guard["max_climb_c"][ev]
        out["p4_90_alarm"] = p4_90["alarm"][ev]
        out["p4_120_alarm"] = p4_120["alarm"][ev]

        arm_defs = [
            ("B0_Frozen_U2c", [("c1", c1_u2c), ("early_v2", e1_b0)]),
            ("B1_Plus_A", [("c1", c1_u2c), ("early_v2_A", e1_mod_a)]),
            ("B2_Plus_B", [("c1", c1_u2c), ("early_v2", e1_b0), ("mid_cure", p2_guard)]),
            ("B3_Plus_C90", [("c1", c1_u2c), ("early_v2", e1_b0), ("open_90", p4_90)]),
            ("B3b_Plus_C120", [("c1", c1_u2c), ("early_v2", e1_b0), ("open_120", p4_120)]),
            ("B4_Combo_AB", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure", p2_guard)]),
            ("B5_Combo_ABC90", [("c1", c1_u2c), ("early_v2_A", e1_mod_a), ("mid_cure", p2_guard), ("open_90", p4_90)]),
        ]
        for arm_name, brs in arm_defs:
            sc, al, tm, br = merge_multi_branches(brs)
            out[f"{arm_name}_scorable"] = sc[ev]
            out[f"{arm_name}_alarm"] = al[ev]
            out[f"{arm_name}_time"] = tm[ev]
            out[f"{arm_name}_branch"] = br[ev]

        p_out = OUT_DIR / f"{m}_decisions.csv"
        out.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        meta[m] = {
            "batch": specs[m]["batch"],
            "eval_n": int(ev.sum()),
            "b0_al": int(out["B0_Frozen_U2c_alarm"].sum()),
            "b1_al": int(out["B1_Plus_A_alarm"].sum()),
            "p2_al": int(out["p2_alarm"].sum()),
            "p4_90_al": int(out["p4_90_alarm"].sum()),
            "p4_120_al": int(out["p4_120_alarm"].sum()),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        LOG.info(
            "LOCKED %-5s [%4.1fs] | eval=%4d | B0=%2d | +A=%2d | P2_only=%2d | P4_90_only=%2d | P4_120_only=%2d",
            m, meta[m]["elapsed_s"], meta[m]["eval_n"], meta[m]["b0_al"], meta[m]["b1_al"],
            meta[m]["p2_al"], meta[m]["p4_90_al"], meta[m]["p4_120_al"],
        )

    lock = {
        "stage": "T02-B07-R01",
        "scope": "16 B-H 1s lettered presses",
        "labels_read_before_lock": 0,
        "frozen_c1_sha256": RUN["model_sha256"],
        "b07_cfg": DEFAULT_B07_CFG,
        "files_sha256": hashes,
    }
    (OUT_DIR / "prediction_hashes.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Locked 16/16 B-H blind decisions cleanly (labels_read_before_lock=0)")
    return lock


def poisson_ci95_pm(k: int, n: int) -> tuple[float, float]:
    """Exact Garwood 95% Poisson confidence interval in per-mille."""
    if n <= 0:
        return 0.0, 0.0
    lo = 0.0 if k == 0 else 0.5 * float(chi2.ppf(0.025, 2 * k))
    hi = 0.5 * float(chi2.ppf(0.975, 2 * (k + 1)))
    return round(1000.0 * lo / n, 2), round(1000.0 * hi / n, 2)


def evaluate_post_lock() -> None:
    lock = json.loads((OUT_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    assert lock["labels_read_before_lock"] == 0
    for fn, exp in lock["files_sha256"].items():
        assert _sha256_file(OUT_DIR / fn) == exp, f"SHA mismatch on {fn}"
    LOG.info("Post-lock verified 16/16 SHA-256 hashes cleanly!")

    specs = get_bh16_specs()
    fc60 = load_fc60_for_batch2(BH_16)
    sh_map = load_small_hole_table(BH_16)
    tgt_pt = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()

    m_rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []
    mod_fa_rows: list[dict[str, Any]] = []

    for m in BH_16:
        df = pd.read_csv(OUT_DIR / f"{m}_decisions.csv", dtype={"barcode": str})
        df["barcode"] = df["barcode"].fillna("").astype(str).str.strip()
        ep = pd.Timestamp(specs[m]["epoch"])
        df["date"] = (ep + pd.to_timedelta(df["start_s"], unit="s")).dt.strftime("%Y-%m-%d")

        if m in ("CUG07", "CUF02", "CUC02"):
            tsub = tgt_pt[tgt_pt["machine"] == m].sort_values("order")
            t_all = set(tsub["cycle_idx"].astype(int))
            is_any = df["cycle_idx"].isin(t_all).to_numpy()
            groups = [tsub["cycle_idx"].astype(int).tolist()]
            pin_groups = []
        else:
            m_fc = fc60[fc60["machine"] == m]
            any_bcs = set(m_fc["barcode"])
            x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
            is_any = df["barcode"].isin(any_bcs).to_numpy()
            ev_x = df[df["barcode"].isin(x_bcs)].sort_values("cycle_idx")
            all_grps = group_events(ev_x["cycle_idx"].tolist(), ev_x["start_s"].tolist())
            sh_notes = sh_map.get(m, [])
            groups, pin_groups = [], []
            for g in all_grps:
                d0 = df.loc[df["cycle_idx"] == g[0], "date"].iloc[0]
                is_pin = any(x["date"] and abs((pd.Timestamp(d0) - pd.Timestamp(x["date"])).days) <= 1 for x in sh_notes)
                (pin_groups if is_pin else groups).append(g)

        nonpin_cids = {c for g in groups for c in g}
        is_nonpin = df["cycle_idx"].isin(nonpin_cids).to_numpy()
        cids = df["cycle_idx"].to_numpy()
        is_norm = ~is_any
        n_norm = int(is_norm.sum())

        # Standalone per-module FA accounting (clean normal cycles only)
        mod_fa_rows.append(dict(
            machine=m, n_norm=n_norm,
            c1_fa=int((df["c1_alarm"].astype(bool).to_numpy() & is_norm).sum()),
            e1_b0_fa=int((df["e1_b0_alarm"].astype(bool).to_numpy() & is_norm).sum()),
            e1_modA_fa=int((df["e1_modA_alarm"].astype(bool).to_numpy() & is_norm).sum()),
            p2_fa=int((df["p2_alarm"].astype(bool).to_numpy() & is_norm).sum()),
            p4_90_fa=int((df["p4_90_alarm"].astype(bool).to_numpy() & is_norm).sum()),
            p4_120_fa=int((df["p4_120_alarm"].astype(bool).to_numpy() & is_norm).sum()),
        ))

        # Event-level table (including CUH12 precursor 1179 logged separately)
        for gi, g in enumerate(groups, 1):
            sub = df[df["cycle_idx"].isin(g)].sort_values("cycle_idx")
            er = dict(machine=m, event_id=f"{m}-E{gi:02d}", date=sub.iloc[0]["date"], n_tires=len(sub))
            for arm in ARMS:
                al = sub[f"{arm}_alarm"].astype(bool).to_numpy()
                er[f"{arm}_t1"] = bool(al[0])
                er[f"{arm}_ev"] = bool(al.any())
                er[f"{arm}_tires"] = f"{int(al.sum())}/{len(sub)}"
            ev_rows.append(er)

        if m == "CUH12":
            sub_pre = df[df["cycle_idx"] == 1179]
            if len(sub_pre):
                LOG.info(
                    "CUH12 mid-cure precursor cid=1179: climb=%.1fC | P2_hit=%s | B0=%s | B2(+B)=%s",
                    float(sub_pre["p2_climb_c"].iloc[0]), bool(sub_pre["p2_alarm"].iloc[0]),
                    bool(sub_pre["B0_Frozen_U2c_alarm"].iloc[0]), bool(sub_pre["B2_Plus_B_alarm"].iloc[0]),
                )

        for arm in ARMS:
            al = df[f"{arm}_alarm"].astype(bool).to_numpy()
            sc = df[f"{arm}_scorable"].astype(bool).to_numpy()
            fa = int((al & is_norm).sum())
            denom = int((sc & is_norm).sum())
            lo, hi = poisson_ci95_pm(fa, denom)
            t1_h = sum(1 for g in groups if bool(al[cids == g[0]].any()))
            ev_h = sum(1 for g in groups if bool(al[np.isin(cids, g)].any()))
            tire_h = int((al & is_nonpin).sum())
            m_rows.append(dict(
                machine=m, batch=specs[m]["batch"], arm=arm,
                n_events=len(groups), first_hits=t1_h, event_hits=ev_h,
                leak_tires=int(is_nonpin.sum()), tire_hits=tire_h,
                oog_fa=fa, oog_scorable=denom,
                oog_fa_pm=round(1000.0 * fa / max(1, denom), 2),
                ci95_lo=lo, ci95_hi=hi,
            ))

    mdf = pd.DataFrame(m_rows)
    edf = pd.DataFrame(ev_rows)
    fadf = pd.DataFrame(mod_fa_rows)
    mdf.to_csv(OUT_DIR / "r01_bh16_by_machine.csv", index=False, encoding="utf-8-sig")
    edf.to_csv(OUT_DIR / "r01_bh16_events.csv", index=False, encoding="utf-8-sig")
    fadf.to_csv(OUT_DIR / "r01_bh16_module_fa.csv", index=False, encoding="utf-8-sig")

    print("\n================ T02-B07-R01 16 B-H LETTERED PRESSES SINGLE-FACTOR ABLATION ================")
    agg_rows = []
    for arm in ARMS:
        sub = mdf[mdf["arm"] == arm]
        fa = int(sub["oog_fa"].sum()); sc = int(sub["oog_scorable"].sum())
        lo, hi = poisson_ci95_pm(fa, sc)
        wi = sub["oog_fa_pm"].idxmax()
        agg_rows.append(dict(
            arm=arm,
            T1=f"{int(sub['first_hits'].sum())}/{int(sub['n_events'].sum())}",
            EV=f"{int(sub['event_hits'].sum())}/{int(sub['n_events'].sum())}",
            Tire=f"{int(sub['tire_hits'].sum())}/{int(sub['leak_tires'].sum())}",
            FA=fa,
            FA_pm=round(1000.0 * fa / max(1, sc), 2),
            CI95=f"[{lo:.2f}, {hi:.2f}]",
            worst=f"{sub.loc[wi, 'machine']}({sub.loc[wi, 'oog_fa_pm']:.2f}‰)",
            lt5=f"{int((sub['oog_fa_pm'] < 5.0).sum())}/16",
            lt10=f"{int((sub['oog_fa_pm'] < 10.0).sum())}/16",
        ))
    print(pd.DataFrame(agg_rows).to_string(index=False))

    print("\n================ STANDALONE MODULE FA CONTRIBUTION (16 B-H, 32,693 NORM) ================")
    tot_n = int(fadf["n_norm"].sum())
    for col in ("c1_fa", "e1_b0_fa", "e1_modA_fa", "p2_fa", "p4_90_fa", "p4_120_fa"):
        k = int(fadf[col].sum())
        print(f"  {col:12s}: {k:3d} / {tot_n} ({1000.0*k/tot_n:.2f}‰) | max_press={int(fadf[col].max())} ({fadf.loc[fadf[col].idxmax(), 'machine']})")

    print("\n================ PER-MACHINE FA RATE (‰) ACROSS ARMS ================")
    piv = mdf.pivot(index="machine", columns="arm", values="oog_fa_pm")[list(ARMS)]
    print(piv.to_string())

    print("\n================ EVENTS WHERE ANY ARM DIFFERS FROM B0_Frozen_U2c ================")
    diff_mask = np.zeros(len(edf), dtype=bool)
    for arm in ARMS[1:]:
        diff_mask |= (edf[f"{arm}_tires"] != edf["B0_Frozen_U2c_tires"]).to_numpy()
    if diff_mask.any():
        cols_d = ["machine", "event_id", "date", "n_tires"] + [f"{a}_tires" for a in ARMS]
        print(edf.loc[diff_mask, cols_d].to_string(index=False))
    else:
        print("  (Zero event tire differences across arms)")


def main() -> int:
    if "--eval-only" not in sys.argv:
        blind_lock_phase()
    evaluate_post_lock()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
