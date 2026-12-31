"""T02 / B02-R3: Systematic Feature Group Ablation, Exhaust-Phase Enrichment &
Strictly Nested LOMO-CV Feature Selection Study.

Answers three concrete engineering questions strictly by 12-fold LOMO-CV evidence
(ZERO target-machine leakage, ZERO per-machine tuning, identical F1 universal gate):
  1. Group Leave-One-Group-Out (LOGO) ablation on the current 59 features:
     which groups genuinely improve cross-machine generalization vs add noise?
  2. Exhaust-phase (P4A/P4B) feature enrichment + >29s FPCA horizon fix:
     do finer depressurization, vacuum rebound, temp-pressure lag, and 10s step/area
     features improve detection or false-alarm margin?
  3. Strictly nested LOMO-CV feature pruning (Top-K selected strictly inside each
     11-machine training fold): does a leaner curated feature set beat the full set?
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B05_DIR = PROJECT_ROOT / "experiments" / "b05_cadence_adaptive"
B03_V2_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v2"
B03_V1_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1"
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"

for p in (str(EXP_DIR), str(B05_DIR), str(B03_V2_DIR), str(B03_V1_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
from build_lake_12m import load_all_12_bundles  # noqa: E402
from exhaust_features_extra import (  # noqa: E402
    EXTRA_FEATURE_NAMES,
    apply_fpca_horizon_fix,
    extract_exhaust_extra_features,
)
from run_t02_b02_fa_control import (  # noqa: E402
    build_fast_training_dataset,
    evaluate_gated_scores,
)

LOGGER = logging.getLogger("t02_feat_study")
LAKE_DIR = PROJECT_ROOT / "data" / "interim" / "t02_dataset"
OUT_DIR = EXP_DIR / "results" / "b02_r3_repair" / time.strftime("%Y%m%d_%H%M%S")

# Feature groups of the 59 base features
G_CONTEXT = {
    "tau_cp", "cadence_s", "t_quiet_s", "tau_minus_t_quiet",
    "bg_q95_at_tau", "bg_q95_at_29s", "bg_q95_look10", "bg_scale_at_tau",
    "is_recipe_mature", "log1p_n_recipe",
}
G_TEMP = {
    "rise_max_upto_tau", "rise_at_tau", "rise_max_0_20", "rise_max_21_tau",
    "excess_max_q95env", "excess_at_q95env", "excess_max_0_20",
    "z_loc_max", "z_loc_at_tau", "z_loc_0_20", "z_loc_21_tau", "z_loc_mean_last5",
    "z_short_max", "z_short_at_tau", "temp_slope_last10s",
    "onset_tau_exc2c", "frac_tau_exc2c", "pre_cool_drop", "pre_t_slope60",
}
G_FPCA = {"fpca_max_upto_tau", "fpca_at_tau", "fpca_z_long", "fpca_valid_flag"}
G_POST_PRESS = {"p_at_15s_z_long", "p_at_15s_z_short", "p_drop_0_15_z_short", "v_post_0_15_z_short"}
G_PREV_TIRE = {"prev1_z_loc_max", "prev2_z_loc_max", "prev1_excess_max", "prev1_fpca_z"}
G_PRE_PRESS = {
    "t0_rel_z_long", "t0_rel_z_short", "ramp_v_z_long", "ramp_v_z_short", "ramp_dur_z_short",
    "p2_p_z_short", "p2_v_z_long", "p2_v_z_short", "p2_t_z_long", "p2_t_z_short", "p2_t_slope_z_short",
    "p3_p_z_short", "p3_v_z_short", "p3_t_z_short", "pre_t_z_long", "pre_t_z_short",
    "p2_sp_err_z_short", "has_setpoint",
}
G_EXTRA_TEMP = {"z_area_upto_tau", "z_max_step_jump", "z_accel_last10s", "z_short_ratio_to_long", "late_rise_gain_20_tau"}
G_EXTRA_EXH_P = {
    "p_slope_0_10_z_short", "t_depress_6to1_z_short", "p_at_tau_z_short",
    "p_min_upto_tau_z_short", "p_rebound_upto_tau_z_short", "p_tail_above_1bar_frac", "temp_press_lag_s",
}

POS_MONO = {
    "excess_max_q95env", "excess_at_q95env", "excess_max_0_20",
    "z_loc_max", "z_loc_at_tau", "z_loc_0_20", "z_loc_21_tau",
    "z_short_max", "fpca_z_long", "z_area_upto_tau", "z_max_step_jump", "late_rise_gain_20_tau",
}


def fit_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    sub_names: list[str],
    *,
    seed: int = 2026,
) -> lgb.LGBMClassifier:
    """Fit the same weighted model for feature comparisons and saved case tests."""
    mono = [1 if fn in POS_MONO else 0 for fn in sub_names]
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=11,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=8.0,
        monotone_constraints=mono,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    return clf


def fit_predict_lgbm_fast(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    sub_names: list[str],
    *,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw scores and training gain in the supplied column order."""
    clf = fit_lgbm(X_tr, y_tr, w_tr, sub_names, seed=seed)
    raw_te = clf.predict(X_te, raw_score=True).astype(np.float64)
    imp = clf.booster_.feature_importance(importance_type="gain").astype(np.float64)
    return raw_te, imp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exhaust-only", action="store_true", help="Run only B and C arms.")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    log_file = logging.FileHandler(OUT_DIR / "study.log", encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    LOGGER.addHandler(log_file)
    LOGGER.info("Results folder %s", OUT_DIR)
    meta = json.loads((LAKE_DIR / "lake_manifest.json").read_text(encoding="utf-8"))
    with ZipFile(OUT_DIR / "source.zip", "x", ZIP_DEFLATED) as archive:
        for path in [*EXP_DIR.glob("*.py"), EXP_DIR / "requirements_t02.txt", LAKE_DIR / "lake_manifest.json"]:
            archive.write(path, path.name)
    run_info = {
        "stage": "T02-B02-R3", "seed": 2026, "alpha": 0.005, "folds": "LOMO",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "augmentation": "measured_cliff_rows",
        "exhaust_only": args.exhaust_only,
    }
    (OUT_DIR / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    base_names: list[str] = meta["feature_names"]
    machines_info = meta["machines"]
    all_machines = [m["machine"] for m in machines_info]
    cohort_map = {m["machine"]: m["cohort"] for m in machines_info}

    # 1. Load 12 cached lakes + raw 1s pressure to compute the 12 new exhaust-phase features
    cfgs, _ = b02_run.load_snapshot_configs(B02_DIR / "snapshot")
    bundles = load_all_12_bundles(cfgs["joint_core.yaml"])
    telemetry = {b["machine"]: b["tel"] for _, b in bundles}
    audit = []

    full_names = list(base_names) + list(EXTRA_FEATURE_NAMES)
    lakes_orig: dict[str, dict[str, Any]] = {}
    lakes_rich: dict[str, dict[str, Any]] = {}

    t_ex = time.perf_counter()
    for m in all_machines:
        z = np.load(LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=False)
        lk = {k: z[k] for k in z.files if k != "W"}
        W_m = z["W"]
        X_extra, p_stats = extract_exhaust_extra_features(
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
            "  %s exhaust pressure pool admission: %d/%d (%.1f%%)",
            m, p_stats["admitted_cycles"], p_stats["eligible_cycles"], p_stats["admit_pct"],
        )
        ids = lk["row_cycle_idx"]
        eval_mask = lk["cycle_split_role"][ids] == "eval"
        peak = np.full(len(lk["cycle_starts"]), np.nan)
        np.fmax.at(peak, ids, lk["X"][:, base_names.index("rise_max_upto_tau")])
        audit.append({
            "machine": m, "cycles": len(peak), "old_gate_rows_present": int((peak < 15).sum()),
            **p_stats, "eval_rows": int(eval_mask.sum()),
            **{name + "_missing": int(np.isnan(X_extra[eval_mask, EXTRA_FEATURE_NAMES.index(name)]).sum())
               for name in ("p_at_tau_z_short", "p_min_upto_tau_z_short", "p_rebound_upto_tau_z_short")},
        })
        # Keep original lake (59 cols) and enriched + FPCA-horizon-fixed lake (71 cols)
        lakes_orig[m] = lk
        lk_r = dict(lk)
        X_fix = apply_fpca_horizon_fix(lk["X"], base_names, fpca_horizon_s=29.0)
        lk_r["X"] = np.hstack([X_fix, X_extra]).astype(np.float32)
        lakes_rich[m] = lk_r
    pd.DataFrame(audit).to_csv(OUT_DIR / "pressure_pool.csv", index=False)
    LOGGER.info("Loaded 12 lakes + extracted 12 extra exhaust features in %.1fs", time.perf_counter() - t_ex)

    def idx_of(name_list: list[str], keep_set: set[str]) -> tuple[np.ndarray, list[str]]:
        sub = [fn for fn in name_list if fn in keep_set]
        return np.array([name_list.index(fn) for fn in sub], dtype=np.int64), sub

    # Define systematic experimental arms (all strictly 12-fold LOMO-CV under identical F1 universal gate!)
    # (arm_name, lake_tag, master_names, keep_set, nested_top_k, enable_cliff_aug)
    arms_spec: list[tuple[str, str, list[str], set[str], int | None, bool]] = [
        # --- Part 1: Leave-One-Group-Out (LOGO) Ablation on Current 59 Features (with coherent cliff-aug) ---
        ("A0_Base59_F1", "orig", base_names, set(base_names), None, True),
        ("A0b_Base59_NoCliffAug", "orig", base_names, set(base_names), None, False),
        ("A1_Drop_PrePressValve_41", "orig", base_names, set(base_names) - G_PRE_PRESS, None, True),
        ("A2_Drop_PostPress_55", "orig", base_names, set(base_names) - G_POST_PRESS, None, True),
        ("A3_Drop_PrevTire_55", "orig", base_names, set(base_names) - G_PREV_TIRE, None, True),
        ("A4_Drop_FPCA_55", "orig", base_names, set(base_names) - G_FPCA, None, True),
        ("A5_CoreOnly_TempFpcaCtx_33", "orig", base_names, G_TEMP | G_FPCA | G_CONTEXT, None, True),
        # --- Part 2: Exhaust Enrichment (Fixed Pressure Pool!) + >29s FPCA Horizon Fix ---
        ("B1_Base59_FPCAFixOnly", "rich", full_names, set(base_names), None, True),
        ("B2_Plus_ExhTempShape_64", "rich", full_names, set(base_names) | G_EXTRA_TEMP, None, True),
        ("B3_Plus_ExhPressDyn_66", "rich", full_names, set(base_names) | G_EXTRA_EXH_P, None, True),
        ("B4_Full71_AllExhRich", "rich", full_names, set(full_names), None, True),
        ("B4b_Full71_NoCliffAug", "rich", full_names, set(full_names), None, False),
        ("B5_LeanExhOnly_42", "rich", full_names, (G_TEMP | G_FPCA | G_CONTEXT | G_EXTRA_TEMP | G_EXTRA_EXH_P) - {"cadence_s", "is_recipe_mature", "fpca_valid_flag"}, None, True),
        # --- Part 3: Strictly Nested In-Fold Top-K Feature Pruning (Zero Target Peeking!) ---
        ("C1_NestedTop15_from71", "rich", full_names, set(full_names), 15, True),
        ("C2_NestedTop25_from71", "rich", full_names, set(full_names), 25, True),
        ("C3_NestedTop35_from71", "rich", full_names, set(full_names), 35, True),
        ("C4_NestedTop25_NoCliffAug", "rich", full_names, set(full_names), 25, False),
    ]

    if args.exhaust_only:
        arms_spec = [arm for arm in arms_spec if arm[1] == "rich"]
    summary_rows: list[dict[str, Any]] = []
    imp_71 = np.zeros(len(full_names), dtype=np.float64)
    imp_71_noaug = np.zeros(len(full_names), dtype=np.float64)
    selected_counts_top25: dict[str, int] = {fn: 0 for fn in full_names}
    selected_counts_top25_noaug: dict[str, int] = {fn: 0 for fn in full_names}

    # Pre-cache PER-MACHINE training slices once (12x less RAM & instant fold assembly!)
    def build_per_machine_parts(
        lk_dict: dict[str, dict[str, Any]], m_names: list[str], *, cliff_aug: bool
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        all_idx = np.arange(len(m_names), dtype=np.int64)
        parts = {}
        for m in all_machines:
            parts[m] = build_fast_training_dataset(
                lk_dict, [m], m_names, all_idx, cliff_free_only=False, enable_cliff_aug=cliff_aug, seed=2026
            )
        return parts

    parts_lookup = {}
    for tag, lake, names in (("orig", lakes_orig, base_names), ("rich", lakes_rich, full_names)):
        if args.exhaust_only and tag == "orig":
            continue
        for aug in (True, False):
            parts_lookup[tag, aug] = build_per_machine_parts(lake, names, cliff_aug=aug)
    fold_imp_71: dict[bool, dict[str, np.ndarray]] = {True: {}, False: {}}

    for arm_name, lk_tag, m_names, keep_set, nested_k, use_aug in arms_spec:
        ta = time.perf_counter()
        lk_dict = lakes_orig if lk_tag == "orig" else lakes_rich
        parts_map = parts_lookup[(lk_tag, use_aug)]
        col_idx, sub_names = idx_of(m_names, keep_set)

        if arm_name.startswith("B5_") and len(sub_names) != int(arm_name.rsplit("_", 1)[1]):
            raise ValueError("B5 feature count does not match its name")
        for test_m in all_machines:
            tr_ms = [m for m in all_machines if m != test_m]
            lk_te = lk_dict[test_m]
            X_te_full = lk_te["X"]

            if nested_k is not None:
                imp_fold = fold_imp_71[use_aug][test_m]
                top_idx = np.sort(np.argsort(imp_fold)[::-1][: int(nested_k)])
                use_idx = top_idx
                use_names = [m_names[int(i)] for i in use_idx]
                if nested_k == 25 and use_aug:
                    for nm in use_names:
                        selected_counts_top25[nm] += 1
                elif nested_k == 25 and (not use_aug):
                    for nm in use_names:
                        selected_counts_top25_noaug[nm] += 1
            else:
                use_idx = col_idx
                use_names = sub_names

            X_tr_sub = np.vstack([parts_map[m][0][:, use_idx] for m in tr_ms])
            y_tr = np.concatenate([parts_map[m][1] for m in tr_ms])
            w_tr = np.concatenate([parts_map[m][2] for m in tr_ms])

            sc_te, imp = fit_predict_lgbm_fast(
                X_tr_sub, y_tr, w_tr, X_te_full[:, use_idx], use_names, seed=2026
            )
            if arm_name == "B4_Full71_AllExhRich":
                imp_71 += imp
                fold_imp_71[True][test_m] = imp.copy()
            elif arm_name == "B4b_Full71_NoCliffAug":
                imp_71_noaug += imp
                fold_imp_71[False][test_m] = imp.copy()

            srow, _ = evaluate_gated_scores(
                lk_te, sc_te, m_names, alpha=0.005,
                apply_cliff_free_gate=True, apply_physical_gate=True,
            )
            srow["arm"] = arm_name
            srow["n_feats"] = len(use_names)
            srow["machine"] = test_m
            srow["cohort"] = cohort_map[test_m]
            summary_rows.append(srow)

        df_sum = pd.DataFrame(summary_rows)
        df_sum.to_csv(OUT_DIR / "t02_b02_r3_feature_study_summary.csv", index=False)
        sub_df = df_sum[df_sum["arm"] == arm_name]
        LOGGER.info(
            "Done %-28s (p=%2d, %.1fs) | FT=%2d/36 EV=%2d/36 T=%2d/59 | <=5pm=%2d/12 totFA=%2d max=%.2f(%s) leg3=%s",
            arm_name,
            int(sub_df["n_feats"].iloc[0]),
            time.perf_counter() - ta,
            int(sub_df["first_hits"].sum()),
            int(sub_df["event_hits"].sum()),
            int(sub_df["tire_hits"].sum()),
            int((sub_df["ref_fa_per_1000"] <= 5.0).sum()),
            int(sub_df["ref_fa"].sum()),
            float(sub_df["ref_fa_per_1000"].max()),
            str(sub_df.loc[sub_df["ref_fa_per_1000"].idxmax(), "machine"]),
            "/".join(str(int(x)) for x in sub_df[sub_df["cohort"] == "legacy_3"]["ref_fa"]),
        )

    df_imp = pd.DataFrame(
        {
            "feature": full_names,
            "gain_sum_12folds": imp_71,
            "gain_sum_noaug": imp_71_noaug,
            "top25_fold_freq": [selected_counts_top25[fn] for fn in full_names],
            "top25_noaug_freq": [selected_counts_top25_noaug[fn] for fn in full_names],
        }
    ).sort_values("gain_sum_12folds", ascending=False)
    df_imp.to_csv(OUT_DIR / "t02_b02_r3_feature_importance_71.csv", index=False)

    agg_rows = []
    for arm_name, *_ in arms_spec:
        sub = df_sum[df_sum["arm"] == arm_name]
        cu215 = sub[sub["machine"] == "CU215"].iloc[0]
        cu107 = sub[sub["machine"] == "CU107"].iloc[0]
        leg = sub[sub["cohort"] == "legacy_3"]
        row = {
            "arm": arm_name,
            "p": int(sub["n_feats"].iloc[0]),
            "FT": f"{int(sub['first_hits'].sum())}/36",
            "EV": f"{int(sub['event_hits'].sum())}/36",
            "T": f"{int(sub['tire_hits'].sum())}/59",
            "pass5": f"{int((sub['ref_fa_per_1000'] <= 5.0).sum())}/12",
            "totFA": int(sub["ref_fa"].sum()),
            "maxFA": f"{float(sub['ref_fa_per_1000'].max()):.2f}({sub.loc[sub['ref_fa_per_1000'].idxmax(), 'machine']})",
            "consec": int(sub["max_consec_fa"].max()),
            "sw50": int(sub["switch_first50_fa"].sum()),
            "leg3": "/".join(str(int(x)) for x in leg["ref_fa"]),
            "CU215_pm": f"{float(cu215['ref_fa_per_1000']):.2f}",
            "CU107_T": str(cu107["tire_hit"]),
        }
        agg_rows.append(row)
    pd.DataFrame(agg_rows).to_csv(OUT_DIR / "comparison.csv", index=False)
    LOGGER.info("Finished full feature study in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
