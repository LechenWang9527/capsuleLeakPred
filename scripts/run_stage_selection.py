"""Thin CLI entry script for the A-E stage feature selection study.

Run from repository root:
    python -B scripts/run_stage_selection.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capsule_leak_pred.evaluation.stage_selection import run_stage_selection_study
from capsule_leak_pred.features.stage_selection import load_stage_config


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    _configure_logging()
    cfg_path = ROOT / "configs" / "stage_selection.yaml"
    cfg = load_stage_config(cfg_path)
    results = run_stage_selection_study(ROOT, cfg)

    manifest = results["manifest"]
    _print_section("SCOPE AND IDENTITY PRESERVATION")
    print(f"authorized_machines: {manifest['authorized_machines_loaded']}")
    print(f"excluded_frozen_machines: {manifest['excluded_frozen_machines']}")
    print(f"input_cycle_counts: {manifest['input_cycle_counts']}")
    print(f"audit_row_counts: {manifest['audit_row_counts']}")
    for mc, ref in manifest["fit_references"].items():
        print(
            f"fit_ref[{mc}]: fit_n={ref['fit_n']} p_high={ref['p_high_ref']:.2f} "
            f"valve_p3b={ref['valve_active_p3b']} valve_p4a={ref['valve_active_p4a']} "
            f"beta_v={ref['valve_p4a_beta_c_per_pct']:.4f} theta_t={ref['p4a_theta_t_onset']:.2f} "
            f"cap_s={ref['p4a_conservative_cap_s']}"
        )

    _print_section("GROUP A BASELINE VERIFICATION")
    bv = results["baseline_verify"]
    print(bv.to_string(index=False))

    _print_section("DECIMATION AND HELD-VALUE SENSITIVITY")
    dec = results["decimation"]
    if not dec.empty:
        print(
            dec[
                [
                    "machine",
                    "sampling_mode",
                    "feature",
                    "cal_n_scorable",
                    "threshold",
                    "eval_detected",
                    "eval_positive",
                    "eval_fp",
                    "eval_normal_scorable",
                    "eval_fp_per_1000",
                ]
            ].to_string(index=False)
        )

    _print_section("FIT-ONLY REDUNDANCY AUDIT SUMMARY")
    red = results["redundancy_audit"]
    for mc, part in red.groupby("machine"):
        counts = part["status"].value_counts().to_dict()
        kept = part[part["status"] == "KEPT"]["feature"].tolist()
        dropped_r = part[part["status"] == "DROPPED_REDUNDANT"][["feature", "paired_with", "abs_spearman"]].to_dict("records")
        dropped_d = part[part["status"] == "DROPPED_DEGENERATE"]["feature"].tolist()
        print(f"{mc} status_counts={counts}")
        print(f"  kept({len(kept)}): {kept}")
        print(f"  dropped_degenerate({len(dropped_d)}): {dropped_d}")
        print(f"  dropped_redundant({len(dropped_r)}): {dropped_r}")

    _print_section("FIXED SPLIT GROUPS A-E (DEV MACHINES)")
    fv = results["fixed_variants"]
    cols_fv = [
        "machine",
        "group",
        "variant",
        "cal_n_scorable",
        "threshold",
        "detected",
        "positive",
        "first_hit",
        "first_tires",
        "fp",
        "scorable",
        "unscorable",
        "fp_per_1000",
        "worst_day_fp",
        "restart_fp",
        "eval_o_hit",
        "median_alarm_rel_t0_s",
        "median_lead_to_p4a_end_s",
        "early_pre_t0_hits",
        "dominant_timing_label",
    ]
    print(fv[cols_fv].to_string(index=False))

    _print_section("IDENTICAL-CUTOFF ABLATIONS")
    ab = results["ablations"]
    cols_ab = [
        "machine",
        "variant",
        "shared_threshold",
        "full_pos_hits",
        "ablated_pos_hits_shared_cut",
        "delta_pos_hits_shared_cut",
        "full_fp",
        "ablated_fp_shared_cut",
        "added_cov_norm_n",
        "cov_only_fp_shared_cut",
        "median_timing_gain_s_shared_cut",
        "alarms_identical_at_shared_cut",
        "has_genuine_incremental_evidence",
        "has_coverage_only_gain",
        "matched_vs_r20_common_norm",
        "matched_vs_r20_base_fp",
        "matched_vs_r20_ext_fp",
        "matched_vs_r20_base_pos",
        "matched_vs_r20_ext_pos",
    ]
    print(ab[cols_ab].to_string(index=False))

    _print_section("ROLLING POOLED RESULTS (IDEAL VS FROZEN BASELINE FIT)")
    rp = results["rolling_pooled"]
    key_vars = [
        "A_r20",
        "A_r30",
        "A_split",
        "A_split_trend",
        "B_r30_traj",
        "B_r30_gated_max",
        "B_r30_gated_traj",
        "B_split_r20_gated_traj",
        "B_split_r20_late_traj",
        "B_r20_late_cov_fallback",
        "C_p2_only",
        "C_p3a_only",
        "C_p3_online_only",
        "C_B_plus_p2",
        "C_B_plus_p3_online",
        "D_pprog_gated",
        "D_split_r20_pprog_gated",
        "D_plus_tp_weighted",
        "D_plus_tp_lead",
        "D_plus_valve_comp",
        "D_plus_press_resid",
        "E_2d_cone_md",
        "E_2d_cone_md_early_late",
        "E_3d_cone_md",
        "E_2d_cone_md_r20_tp",
    ]
    rp_sub = rp[rp["variant"].isin(key_vars)]
    print(
        rp_sub[
            [
                "mode",
                "machine",
                "variant",
                "cal_n_scorable",
                "rank_resolution_sufficient",
                "detected",
                "positive",
                "first_hit",
                "first_tires",
                "fp",
                "scorable",
                "fp_per_1000",
                "median_alarm_rel_t0_s",
            ]
        ].to_string(index=False)
    )

    _print_section("ROLLING PER-FOLD CALIBRATION AND HISTORICAL SELECTION")
    rf = results["rolling_fold"]
    rf_r20 = rf[rf["variant"].isin(["A_r20", "B_r20_late_cov_fallback", "B_r30_gated_traj", "D_pprog_gated", "E_2d_cone_md"])]
    print(
        rf_r20[
            [
                "mode",
                "machine",
                "fold_id",
                "variant",
                "cal_n_scorable",
                "rank_resolution_sufficient",
                "cross_boundary_isolated",
                "detected",
                "positive",
                "first_hit",
                "fp",
                "scorable",
                "fp_per_1000",
            ]
        ].to_string(index=False)
    )
    hs = results["hist_sel"]
    print("\n-- Out-of-sample rolling historical selection --")
    print(hs.to_string(index=False))

    _print_section("CASE DIAGNOSTICS: CU109, CU119, CU308")
    print("-- CU109 r30 FP anatomy --")
    print(results["diagnostics"]["cu109_fp_diagnostic"].to_string(index=False))
    print("\n-- CU119 cluster vs 729 similar normals --")
    print(results["diagnostics"]["cu119_cluster_diagnostic"].to_string(index=False))
    print("\n-- CU308 early vs late coverage split --")
    print(results["diagnostics"]["cu308_coverage_diagnostic"].to_string(index=False))

    _print_section("FROZEN PRIMARY POLICY DECISION")
    pd_dec = results["primary_decision"]
    print(f"frozen_primary_variant: {pd_dec['frozen_primary_variant']}")
    print(f"rationale: {pd_dec['rationale']}")
    import pandas as pd

    print(
        pd.DataFrame(pd_dec["variant_ledger"])[
            [
                "variant",
                "group",
                "decision",
                "tot_first_hit",
                "tot_detected",
                "tot_fp",
                "tot_scorable",
                "worst_dev_fp_per_1000",
                "worst_ideal_fp_per_1000",
                "improved_folds_vs_r20",
                "has_incremental_evidence",
                "has_coverage_only_gain",
                "reason",
            ]
        ].to_string(index=False)
    )

    _print_section("CU412 SHIFT STRESS (PRE/POST DEC 4 AND RECALIBRATION)")
    print(
        results["cu412_stress"][
            [
                "segment",
                "variant",
                "is_frozen_primary",
                "detected",
                "positive",
                "first_hit",
                "fp",
                "scorable",
                "fp_per_1000",
                "eval_o_hit",
            ]
        ].to_string(index=False)
    )
    print("\n-- CU412 shift recalibration stress --")
    print(results["cu412_recal"].to_string(index=False))

    _print_section("FEATURE REGISTRY COVERAGE SNAPSHOT")
    freg = results["feature_registry"]
    piv = freg.pivot(index="feature", columns="machine", values="eval_coverage")
    print(piv.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
