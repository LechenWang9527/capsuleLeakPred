"""Export frozen 12-machine LOMO C1_NestedTop15_from71 checkpoint scores and baseline traces.

Reuses the repaired T02/B02-R3 pipeline in run_t02_b02_feature_study.py and
run_t02_b02_fa_control.py without modifying any existing source files. Only runs
B4_Full71_AllExhRich (for in-fold gain ranking) and C1_NestedTop15_from71 under
strict 12-fold Leave-One-Machine-Out CV with seed 2026.

Outputs are written strictly to:
  experiments/t02_fleet_learning/results/first_tire_cooling/r04_c1_01/
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
EXP_DIR = HOME.parent
PROJECT_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_t02_b02_fa_control as fc  # noqa: E402
import run_t02_b02_feature_study as fs  # noqa: E402

LOGGER = logging.getLogger("export_c1")

SEED = 2026
ALPHA = 0.005
FPCA_HORIZON_S = 29.0
NESTED_K = 15
SELECTOR_ARM = "B4_Full71_AllExhRich"
TARGET_ARM = "C1_NestedTop15_from71"
EXCLUDED_MACHINES = frozenset({"CU410", "CU412"})

LAKE_DIR = fs.LAKE_DIR
BENCHMARK_DIR = EXP_DIR / "results" / "b02_r3_repair" / "20261229_194336"
BENCHMARK_SUMMARY_CSV = BENCHMARK_DIR / "t02_b02_r3_feature_study_summary.csv"
BENCHMARK_PRESSURE_CSV = BENCHMARK_DIR / "pressure_pool.csv"
OUT_DIR = EXP_DIR / "results" / "first_tire_cooling" / "r04_c1_02"

FULL_REQUIRED_COLS = ("cycle_idx", "tau", "score", "eligible", "physical")
BASELINE_REQUIRED_COLS = ("cycle_idx", "scorable", "alarm", "first_tau_s")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest for local provenance tracking."""
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _normalize_cell(val: Any) -> Any:
    if pd.isna(val):
        return None
    if isinstance(val, (np.floating, float)):
        v = float(val)
        return None if math.isnan(v) else v
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def compare_summary_rows(
    actual_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    arm_name: str,
) -> dict[str, Any]:
    """Compare 12-machine summary rows strictly against frozen benchmark CSV."""
    ref_arm = ref_df[ref_df["arm"] == arm_name].reset_index(drop=True)
    act_arm = actual_df[actual_df["arm"] == arm_name].reset_index(drop=True)

    order_match = list(act_arm["machine"]) == list(ref_arm["machine"])
    col_match = list(act_arm.columns) == list(ref_arm.columns)
    mismatches: list[dict[str, Any]] = []

    if set(act_arm["machine"]) != set(ref_arm["machine"]) or len(act_arm) != len(ref_arm):
        return {
            "arm": arm_name,
            "exact_match": False,
            "order_match": order_match,
            "col_match": col_match,
            "n_rows_actual": int(len(act_arm)),
            "n_rows_ref": int(len(ref_arm)),
            "mismatches": [{"error": "row_set_or_count_mismatch"}],
        }

    ref_by_m = {str(r["machine"]): r for _, r in ref_arm.iterrows()}
    common_cols = [c for c in ref_arm.columns if c in act_arm.columns]
    for _, row in act_arm.iterrows():
        m = str(row["machine"])
        rref = ref_by_m[m]
        for col in common_cols:
            av = _normalize_cell(row[col])
            rv = _normalize_cell(rref[col])
            if av is None and rv is None:
                continue
            if isinstance(av, float) and isinstance(rv, float):
                ok = math.isclose(av, rv, rel_tol=0.0, abs_tol=1e-12)
            elif isinstance(av, (int, float)) and isinstance(rv, (int, float)):
                ok = math.isclose(float(av), float(rv), rel_tol=0.0, abs_tol=1e-12)
            else:
                ok = av == rv
            if not ok:
                mismatches.append({"machine": m, "column": col, "actual": av, "ref": rv})

    return {
        "arm": arm_name,
        "exact_match": (len(mismatches) == 0) and order_match and col_match,
        "order_match": order_match,
        "col_match": col_match,
        "n_rows_actual": int(len(act_arm)),
        "n_rows_ref": int(len(ref_arm)),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
    }


def audit_machine_outputs(
    machine: str,
    lk: dict[str, Any],
    full_names: list[str],
    full_path: Path,
    base_path: Path,
) -> dict[str, Any]:
    """Re-read saved CSV artifacts and verify schema, uniqueness, replay consistency, and samples."""
    full_df = pd.read_csv(full_path)
    base_df = pd.read_csv(base_path)

    full_cols_ok = all(c in full_df.columns for c in FULL_REQUIRED_COLS)
    base_cols_ok = all(c in base_df.columns for c in BASELINE_REQUIRED_COLS)

    rcid_exp = lk["row_cycle_idx"].astype(np.int64)
    rcp_exp = lk["row_checkpoint_s"].astype(np.int64)
    role = lk["cycle_split_role"]
    is_ref = lk["cycle_is_ref"].astype(bool)
    is_leak = lk["cycle_is_leak"].astype(bool)
    eval_cids_exp = np.flatnonzero(role == "eval").astype(np.int64)

    full_row_match = (
        len(full_df) == len(rcid_exp)
        and np.array_equal(full_df["cycle_idx"].to_numpy(dtype=np.int64), rcid_exp)
        and np.array_equal(full_df["tau"].to_numpy(dtype=np.int64), rcp_exp)
    )
    dup_pairs = int(full_df.duplicated(subset=["cycle_idx", "tau"]).sum())
    score_arr = full_df["score"].to_numpy(dtype=np.float64)
    score_nonfinite = int((~np.isfinite(score_arr)).sum())
    elig_arr = full_df["eligible"].to_numpy(dtype=bool)
    phys_arr = full_df["physical"].to_numpy(dtype=bool)
    elig_na = int(full_df["eligible"].isna().sum())
    phys_na = int(full_df["physical"].isna().sum())

    # Role coverage inside {machine}_full.csv
    row_roles = role[full_df["cycle_idx"].to_numpy(dtype=np.int64)]
    role_rows = {
        r: int(np.sum(row_roles == r))
        for r in ("fit", "cal", "eval", "excluded")
    }
    role_cycles = {
        r: int(len(set(full_df.loc[row_roles == r, "cycle_idx"].to_numpy(dtype=np.int64).tolist())))
        for r in ("fit", "cal", "eval", "excluded")
    }

    # Eval key set and order check in {machine}_baseline.csv
    base_cids = base_df["cycle_idx"].to_numpy(dtype=np.int64)
    base_dup = int(base_df.duplicated(subset=["cycle_idx"]).sum())
    eval_key_exact = np.array_equal(base_cids, eval_cids_exp)
    eval_key_set_equal = set(base_cids.tolist()) == set(eval_cids_exp.tolist())

    # Reconstruct replay decision consistency directly from saved CSVs
    cp_by_cid: dict[int, list[int]] = {}
    for ri, c in enumerate(full_df["cycle_idx"].to_numpy(dtype=np.int64)):
        cp_by_cid.setdefault(int(c), []).append(ri)

    tau_arr = full_df["tau"].to_numpy(dtype=np.float64)
    scorable_col = base_df["scorable"].to_numpy(dtype=bool)
    alarm_col = base_df["alarm"].to_numpy(dtype=bool)
    first_tau_col = base_df["first_tau_s"].to_numpy(dtype=np.float64)
    thr_col = base_df["threshold"].to_numpy(dtype=np.float64)

    replay_mismatches = 0
    exact_ties = 0
    no_cp_eval = 0
    no_elig_eval = 0

    normal_sample: dict[str, Any] | None = None
    unscorable_samples: list[dict[str, Any]] = []
    near_below: list[dict[str, Any]] = []
    near_above: list[dict[str, Any]] = []
    missed_leaks: list[dict[str, Any]] = []

    for pos, cid_np in enumerate(base_cids):
        cid = int(cid_np)
        thr = float(thr_col[pos])
        sc_b = bool(scorable_col[pos])
        al_b = bool(alarm_col[pos])
        ft_b = float(first_tau_col[pos])

        rows = cp_by_cid.get(cid, [])
        elig_rows = [ri for ri in rows if elig_arr[ri] and math.isfinite(score_arr[ri])]
        ep_rows = [ri for ri in elig_rows if phys_arr[ri]]
        if not rows:
            no_cp_eval += 1
        elif not elig_rows:
            no_elig_eval += 1

        exp_sc = len(elig_rows) > 0
        hits = (
            [ri for ri in ep_rows if score_arr[ri] > thr]
            if (exp_sc and math.isfinite(thr))
            else []
        )
        exp_al = len(hits) > 0
        exp_ft = float(tau_arr[hits[0]]) if exp_al else float("nan")
        ft_ok = (math.isnan(ft_b) and math.isnan(exp_ft)) or (
            math.isfinite(ft_b) and math.isfinite(exp_ft) and ft_b == exp_ft
        )
        if sc_b != exp_sc or al_b != exp_al or not ft_ok:
            replay_mismatches += 1

        if math.isfinite(thr):
            for ri in ep_rows:
                if score_arr[ri] == thr:
                    exact_ties += 1

        max_elig = float(max(score_arr[ri] for ri in elig_rows)) if elig_rows else None
        max_ep = float(max(score_arr[ri] for ri in ep_rows)) if ep_rows else None
        margin_elig = (max_elig - thr) if (max_elig is not None and math.isfinite(thr)) else None
        margin_ep = (max_ep - thr) if (max_ep is not None and math.isfinite(thr)) else None

        if (not sc_b) and len(unscorable_samples) < 3:
            unscorable_samples.append({
                "machine": machine,
                "cycle_idx": cid,
                "is_ref": bool(is_ref[cid]),
                "is_leak": bool(is_leak[cid]),
                "n_rows": len(rows),
                "n_elig": len(elig_rows),
                "scorable": sc_b,
                "alarm": al_b,
            })

        if normal_sample is None and is_ref[cid] and sc_b and (not al_b) and len(ep_rows) > 0:
            normal_sample = {
                "machine": machine,
                "cycle_idx": cid,
                "n_rows": len(rows),
                "n_elig": len(elig_rows),
                "n_elig_phys": len(ep_rows),
                "max_ep_score": round(max_ep, 6) if max_ep is not None else None,
                "threshold": round(thr, 6) if math.isfinite(thr) else None,
                "margin_ep": round(margin_ep, 6) if margin_ep is not None else None,
                "scorable": sc_b,
                "alarm": al_b,
            }

        if sc_b and ep_rows and math.isfinite(thr) and margin_ep is not None:
            rec = {
                "machine": machine,
                "cycle_idx": cid,
                "is_ref": bool(is_ref[cid]),
                "is_leak": bool(is_leak[cid]),
                "alarm": al_b,
                "first_tau_s": float(ft_b) if math.isfinite(ft_b) else None,
                "max_ep_score": round(max_ep, 6),
                "threshold": round(thr, 6),
                "margin_ep": round(margin_ep, 6),
            }
            if not al_b:
                near_below.append(rec)
            else:
                near_above.append(rec)

        if is_leak[cid] and (not al_b):
            if not rows:
                reason = "no_checkpoint_rows"
            elif not elig_rows:
                reason = "no_eligible_finite_rows"
            elif not ep_rows:
                reason = "blocked_by_physical_gate"
            elif not math.isfinite(thr):
                reason = "nonfinite_threshold"
            else:
                reason = "below_or_equal_threshold"
            missed_leaks.append({
                "machine": machine,
                "cycle_idx": cid,
                "scorable": sc_b,
                "n_rows": len(rows),
                "n_elig": len(elig_rows),
                "n_elig_phys": len(ep_rows),
                "max_elig_score": round(max_elig, 6) if max_elig is not None else None,
                "max_ep_score": round(max_ep, 6) if max_ep is not None else None,
                "threshold": round(thr, 6) if math.isfinite(thr) else None,
                "margin_elig": round(margin_elig, 6) if margin_elig is not None else None,
                "margin_ep": round(margin_ep, 6) if margin_ep is not None else None,
                "reason": reason,
            })

    near_below.sort(key=lambda d: abs(d["margin_ep"]))
    near_above.sort(key=lambda d: abs(d["margin_ep"]))

    return {
        "machine": machine,
        "full_rows": int(len(full_df)),
        "full_cols_ok": full_cols_ok,
        "full_row_order_match": full_row_match,
        "full_dup_cycle_tau": dup_pairs,
        "full_score_nonfinite": score_nonfinite,
        "full_elig_na": elig_na,
        "full_phys_na": phys_na,
        "role_rows": role_rows,
        "role_cycles": role_cycles,
        "base_rows": int(len(base_df)),
        "base_cols_ok": base_cols_ok,
        "base_dup_cycle_idx": base_dup,
        "eval_key_exact_order": eval_key_exact,
        "eval_key_set_equal": eval_key_set_equal,
        "replay_mismatches": replay_mismatches,
        "exact_threshold_ties": exact_ties,
        "eval_no_checkpoint_rows": no_cp_eval,
        "eval_no_eligible_rows": no_elig_eval,
        "eval_scorable": int(scorable_col.sum()),
        "eval_alarms": int(alarm_col.sum()),
        "missed_leak_tires": len(missed_leaks),
        "samples": {
            "normal": normal_sample,
            "unscorable": unscorable_samples,
            "near_below": near_below[:2],
            "near_above": near_above[:2],
            "missed_leaks": missed_leaks,
        },
        "full_sha256": sha256_file(full_path),
        "baseline_sha256": sha256_file(base_path),
        "all_checks_pass": (
            full_cols_ok
            and base_cols_ok
            and full_row_match
            and dup_pairs == 0
            and score_nonfinite == 0
            and elig_na == 0
            and phys_na == 0
            and base_dup == 0
            and eval_key_exact
            and eval_key_set_equal
            and replay_mismatches == 0
        ),
    }


def write_source_snapshot(archive_path: Path, config_payload: dict[str, Any]) -> None:
    """Snapshot code and config metadata without touching raw data or barcodes."""
    sources = [
        HOME / "export_c1.py",
        EXP_DIR / "run_t02_b02_feature_study.py",
        EXP_DIR / "run_t02_b02_fa_control.py",
        EXP_DIR / "exhaust_features_extra.py",
        EXP_DIR / "features_t02.py",
        EXP_DIR / "cliff_negatives.py",
        EXP_DIR / "build_lake_12m.py",
        EXP_DIR / "requirements_t02.txt",
        PROJECT_ROOT / "experiments" / "b03_recipe_id_v2" / "policy_v2.py",
        LAKE_DIR / "lake_manifest.json",
    ]
    with ZipFile(archive_path, "x", ZIP_DEFLATED) as archive:
        for path in sources:
            if path.is_file():
                rel = path.relative_to(PROJECT_ROOT).as_posix()
                archive.write(path, rel)
        archive.writestr("config_snapshot.json", json.dumps(config_payload, indent=2))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(OUT_DIR / "run.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    LOGGER.info("Output directory: %s", OUT_DIR)

    meta_path = LAKE_DIR / "lake_manifest.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base_names: list[str] = list(meta["feature_names"])
    machines_info: list[dict[str, Any]] = meta["machines"]
    all_machines = [m["machine"] for m in machines_info]
    cohort_map = {m["machine"]: m["cohort"] for m in machines_info}

    if len(all_machines) != 12 or (set(all_machines) & EXCLUDED_MACHINES):
        raise ValueError(f"Unexpected machine list: {all_machines}")

    full_names = list(base_names) + list(fs.EXTRA_FEATURE_NAMES)
    base_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()

    config_snapshot = {
        "stage": "T02-B03-R04-C1",
        "selector_arm": SELECTOR_ARM,
        "target_arm": TARGET_ARM,
        "seed": SEED,
        "alpha": ALPHA,
        "fpca_horizon_s": FPCA_HORIZON_S,
        "nested_top_k": NESTED_K,
        "train_cliff_free_only": False,
        "enable_cliff_aug": True,
        "apply_cliff_free_gate": True,
        "apply_physical_gate": True,
        "machines": all_machines,
        "benchmark_summary_csv": BENCHMARK_SUMMARY_CSV.relative_to(PROJECT_ROOT).as_posix(),
        "benchmark_summary_sha256": sha256_file(BENCHMARK_SUMMARY_CSV),
        "benchmark_pressure_csv": BENCHMARK_PRESSURE_CSV.relative_to(PROJECT_ROOT).as_posix(),
        "benchmark_pressure_sha256": sha256_file(BENCHMARK_PRESSURE_CSV),
        "lake_manifest_sha256": sha256_file(meta_path),
    }
    write_source_snapshot(OUT_DIR / "source.zip", config_snapshot)

    run_info: dict[str, Any] = {
        **config_snapshot,
        "status": "running",
        "command": sys.argv,
        "base_commit": base_commit,
        "python": platform.python_version(),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "all_columns": full_names,
        "lake_sha256": {},
        "fold_train_machines": {},
        "fold_selected_features": {},
    }
    run_json_path = OUT_DIR / "run.json"
    run_json_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    # 1. Load 12 bundles and cached lakes, then build enriched 71-column lakes
    t_load = time.perf_counter()
    cfgs, _ = fs.b02_run.load_snapshot_configs(fs.B02_DIR / "snapshot")
    bundles = fs.load_all_12_bundles(cfgs["joint_core.yaml"])
    telemetry = {b["machine"]: b["tel"] for _, b in bundles}
    if set(telemetry.keys()) != set(all_machines):
        raise ValueError("Loaded telemetry machines do not match lake_manifest.json")

    lakes_rich: dict[str, dict[str, Any]] = {}
    pressure_audit: list[dict[str, Any]] = []
    i_rise_max = base_names.index("rise_max_upto_tau")
    p_miss_cols = ("p_at_tau_z_short", "p_min_upto_tau_z_short", "p_rebound_upto_tau_z_short")

    for m in all_machines:
        lake_path = LAKE_DIR / f"{m}_t02_lake.npz"
        run_info["lake_sha256"][m] = sha256_file(lake_path)
        with np.load(lake_path, allow_pickle=False) as z:
            lk = {k: z[k] for k in z.files if k != "W"}
            W_m = z["W"]
        X_extra, p_stats = fs.extract_exhaust_extra_features(
            pressure=telemetry[m].pressure,
            temp=telemetry[m].temp,
            starts=lk["cycle_starts"],
            anchor_sec=lk["cycle_anchor_sec"],
            recipes=lk["cycle_recipes"],
            row_cycle_idx=lk["row_cycle_idx"],
            row_checkpoint_s=lk["row_checkpoint_s"],
            X_base=lk["X"],
            W_base=W_m,
            base_feature_names=base_names,
            return_stats=True,
        )
        LOGGER.info(
            "%s exhaust pressure pool admission: %d/%d (%.1f%%)",
            m, p_stats["admitted_cycles"], p_stats["eligible_cycles"], p_stats["admit_pct"],
        )
        ids = lk["row_cycle_idx"]
        eval_mask = lk["cycle_split_role"][ids] == "eval"
        peak = np.full(len(lk["cycle_starts"]), np.nan)
        np.fmax.at(peak, ids, lk["X"][:, i_rise_max])
        pressure_audit.append({
            "machine": m,
            "cycles": len(peak),
            "old_gate_rows_present": int((peak < 15).sum()),
            **p_stats,
            "eval_rows": int(eval_mask.sum()),
            **{
                name + "_missing": int(np.isnan(X_extra[eval_mask, fs.EXTRA_FEATURE_NAMES.index(name)]).sum())
                for name in p_miss_cols
            },
        })
        lk_r = dict(lk)
        X_fix = fs.apply_fpca_horizon_fix(lk["X"], base_names, fpca_horizon_s=FPCA_HORIZON_S)
        lk_r["X"] = np.hstack([X_fix, X_extra]).astype(np.float32)
        lakes_rich[m] = lk_r

    pd.DataFrame(pressure_audit).to_csv(OUT_DIR / "pressure_pool.csv", index=False, encoding="utf-8")
    LOGGER.info("Loaded 12 lakes and built 71-column features in %.1fs", time.perf_counter() - t_load)

    # 2. Pre-cache per-machine training slices identically to run_t02_b02_feature_study.py
    all_idx = np.arange(len(full_names), dtype=np.int64)
    parts_map = {
        m: fs.build_fast_training_dataset(
            lakes_rich,
            [m],
            full_names,
            all_idx,
            cliff_free_only=False,
            enable_cliff_aug=True,
            seed=SEED,
        )
        for m in all_machines
    }

    # 3. Run B4_Full71_AllExhRich strictly LOMO to obtain per-fold gain rankings
    t_b4 = time.perf_counter()
    fold_imp_b4: dict[str, np.ndarray] = {}
    b4_rows: list[dict[str, Any]] = []
    for test_m in all_machines:
        tr_ms = [m for m in all_machines if m != test_m]
        lk_te = lakes_rich[test_m]
        X_tr = np.vstack([parts_map[m][0][:, all_idx] for m in tr_ms])
        y_tr = np.concatenate([parts_map[m][1] for m in tr_ms])
        w_tr = np.concatenate([parts_map[m][2] for m in tr_ms])
        sc_te, imp = fs.fit_predict_lgbm_fast(
            X_tr, y_tr, w_tr, lk_te["X"][:, all_idx], full_names, seed=SEED
        )
        fold_imp_b4[test_m] = imp.copy()
        srow, _ = fs.evaluate_gated_scores(
            lk_te, sc_te, full_names, alpha=ALPHA,
            apply_cliff_free_gate=True, apply_physical_gate=True,
        )
        srow["arm"] = SELECTOR_ARM
        srow["n_feats"] = len(full_names)
        srow["machine"] = test_m
        srow["cohort"] = cohort_map[test_m]
        b4_rows.append(srow)
    LOGGER.info("Done %s in %.1fs", SELECTOR_ARM, time.perf_counter() - t_b4)

    # 4. Run C1_NestedTop15_from71 strictly LOMO and export full/baseline CSVs
    t_c1 = time.perf_counter()
    c1_rows: list[dict[str, Any]] = []
    fold_feat_rows: list[dict[str, Any]] = []
    i_rise_rich = full_names.index("rise_max_upto_tau")
    i_exc_rich = full_names.index("excess_max_q95env")

    for test_m in all_machines:
        tr_ms = [m for m in all_machines if m != test_m]
        lk_te = lakes_rich[test_m]
        X_te_full = lk_te["X"]

        imp_fold = fold_imp_b4[test_m]
        gain_desc = np.argsort(imp_fold)[::-1][:NESTED_K]
        gain_rank_map = {int(ci): rank for rank, ci in enumerate(gain_desc, start=1)}
        top_idx = np.sort(gain_desc)
        use_names = [full_names[int(i)] for i in top_idx]

        run_info["fold_train_machines"][test_m] = tr_ms
        run_info["fold_selected_features"][test_m] = use_names

        X_tr = np.vstack([parts_map[m][0][:, top_idx] for m in tr_ms])
        y_tr = np.concatenate([parts_map[m][1] for m in tr_ms])
        w_tr = np.concatenate([parts_map[m][2] for m in tr_ms])

        sc_te, imp_c1 = fs.fit_predict_lgbm_fast(
            X_tr, y_tr, w_tr, X_te_full[:, top_idx], use_names, seed=SEED
        )
        for col_order, (ci_np, fname, g_c1) in enumerate(zip(top_idx, use_names, imp_c1), start=1):
            ci = int(ci_np)
            fold_feat_rows.append({
                "test_machine": test_m,
                "col_order": col_order,
                "gain_rank_b4": gain_rank_map[ci],
                "col_idx": ci,
                "feature": fname,
                "b4_gain": float(imp_fold[ci]),
                "c1_gain": float(g_c1),
            })

        trace: dict[str, np.ndarray] = {}
        srow, _ = fs.evaluate_gated_scores(
            lk_te, sc_te, full_names, alpha=ALPHA,
            apply_cliff_free_gate=True, apply_physical_gate=True,
            cycle_trace=trace,
        )
        srow["arm"] = TARGET_ARM
        srow["n_feats"] = len(use_names)
        srow["machine"] = test_m
        srow["cohort"] = cohort_map[test_m]
        c1_rows.append(srow)

        elig = fc.compute_cliff_free_eligibility(X_te_full, full_names)
        phys = fc.compute_physical_plausibility(X_te_full, full_names)
        full_df = pd.DataFrame({
            "cycle_idx": lk_te["row_cycle_idx"],
            "tau": lk_te["row_checkpoint_s"],
            "score": sc_te,
            "eligible": elig,
            "physical": phys,
            "rise": X_te_full[:, i_rise_rich],
            "excess": X_te_full[:, i_exc_rich],
        })
        full_df.to_csv(OUT_DIR / f"{test_m}_full.csv", index=False, encoding="utf-8")

        base_df = pd.DataFrame(trace)
        base_df.to_csv(OUT_DIR / f"{test_m}_baseline.csv", index=False, encoding="utf-8")
        LOGGER.info(
            "Exported %s | full_rows=%d eval_rows=%d scorable=%d ref_fa=%d/%d FT=%s EV=%s T=%s",
            test_m, len(full_df), len(base_df), int(base_df["scorable"].sum()),
            int(srow["ref_fa"]), int(srow["ref_scorable"]),
            srow["first_tire_hit"], srow["event_hit"], srow["tire_hit"],
        )

    LOGGER.info("Done %s in %.1fs", TARGET_ARM, time.perf_counter() - t_c1)

    ref_sum_df = pd.read_csv(BENCHMARK_SUMMARY_CSV)
    ref_cols = list(ref_sum_df.columns)
    b4_df = pd.DataFrame(b4_rows)[ref_cols]
    c1_df = pd.DataFrame(c1_rows)[ref_cols]
    c1_df.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(fold_feat_rows).to_csv(OUT_DIR / "fold_features.csv", index=False, encoding="utf-8")

    # 5. Disk-level verification & benchmark comparison (preserve all outputs even on mismatch)
    summary_reloaded = pd.read_csv(OUT_DIR / "summary.csv")
    c1_cmp = compare_summary_rows(summary_reloaded, ref_sum_df, TARGET_ARM)
    b4_cmp = compare_summary_rows(b4_df, ref_sum_df, SELECTOR_ARM)

    ref_pool = pd.read_csv(BENCHMARK_PRESSURE_CSV)
    cur_pool = pd.read_csv(OUT_DIR / "pressure_pool.csv")
    pool_match = ref_pool.equals(cur_pool)

    machine_audits: dict[str, dict[str, Any]] = {}
    all_machines_ok = True
    for m in all_machines:
        aud = audit_machine_outputs(
            m, lakes_rich[m], full_names,
            OUT_DIR / f"{m}_full.csv",
            OUT_DIR / f"{m}_baseline.csv",
        )
        machine_audits[m] = aud
        if not aud["all_checks_pass"]:
            all_machines_ok = False

    fold_feat_df = pd.read_csv(OUT_DIR / "fold_features.csv")
    fold_feat_ok = (
        len(fold_feat_df) == len(all_machines) * NESTED_K
        and all(
            int(g["feature"].nunique()) == NESTED_K
            and list(g["feature"]) == run_info["fold_selected_features"][str(m)]
            for m, g in fold_feat_df.groupby("test_machine", sort=False)
        )
    )

    overall_ok = (
        c1_cmp["exact_match"]
        and b4_cmp["exact_match"]
        and pool_match
        and all_machines_ok
        and fold_feat_ok
    )

    run_info["status"] = "complete" if overall_ok else "mismatch"
    run_info["elapsed_s"] = round(time.perf_counter() - t0, 2)
    run_info["verification"] = {
        "overall_ok": overall_ok,
        "pressure_pool_exact_match": pool_match,
        "b4_benchmark_check": b4_cmp,
        "c1_benchmark_check": c1_cmp,
        "fold_features_ok": fold_feat_ok,
        "machines_all_checks_pass": all_machines_ok,
        "machines": machine_audits,
    }
    run_json_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    LOGGER.info(
        "Verification | overall_ok=%s pool_match=%s b4_match=%s c1_match=%s fold_feat_ok=%s machines_ok=%s elapsed=%.1fs",
        overall_ok, pool_match, b4_cmp["exact_match"], c1_cmp["exact_match"],
        fold_feat_ok, all_machines_ok, run_info["elapsed_s"],
    )
    if not c1_cmp["exact_match"]:
        LOGGER.error("C1 benchmark mismatches: %s", c1_cmp["mismatches"])
    if not b4_cmp["exact_match"]:
        LOGGER.error("B4 benchmark mismatches: %s", b4_cmp["mismatches"])

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
