"""CLI entrypoint for Phase 4 Round 2 (v2) E0 causal verification and online replay."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.joint_study_v2 import run_joint_selection_study_v2
from capsule_leak_pred.evaluation.replay_v2 import (
    load_replay_v2_config,
    run_e0_and_prefix_checks,
)

LOGGER = logging.getLogger("replay_v2_cli")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _format_table(df: pd.DataFrame, cols: list[str], title: str) -> str:
    if df is None or df.empty:
        return f"[{title}] (empty)"
    keep = [c for c in cols if c in df.columns]
    if not keep:
        keep = list(df.columns)
    sub = df[keep].copy()
    return f"[{title}]\n{sub.to_string(index=False)}"


def _print_e0_summary(res: dict[str, Any]) -> None:
    manifest = res.get("manifest", {})
    trunc_manifest = res.get("truncated_manifest", {})
    print(f"mode={res.get('mode')} e0_dir={res.get('e0_dir')} truncated_samples_dir={res.get('truncated_samples_dir')}")
    print(
        "truncated_samples: "
        f"synthetic_only={trunc_manifest.get('synthetic_only')} "
        f"contains_real_data={trunc_manifest.get('contains_real_data')} "
        f"n_showcase_cycles={trunc_manifest.get('n_showcase_cycles')} "
        f"archetypes={len(trunc_manifest.get('archetypes_covered', []))}"
    )

    if res.get("mode") == "fixture_only":
        audit_df = res.get("audit", pd.DataFrame())
        print(
            _format_table(
                audit_df,
                ["scope", "machine", "check_type", "config_id", "with_fallback", "n_cycles", "mismatches", "passed"],
                "PREFIX_AND_ISOLATION_AUDIT",
            )
        )
        print(f"all_audit_passed={manifest.get('all_audit_passed')}")
        return

    print(
        "scope_meta: "
        f"authorized_machines={manifest.get('authorized_machines_loaded')} "
        f"excluded={manifest.get('excluded_frozen_machines')} "
        f"input_cycles={manifest.get('input_cycle_counts')} "
        f"tail_truncated_eval={manifest.get('tail_truncated_eval_cycles')}"
    )
    print(
        _format_table(
            res.get("verification", pd.DataFrame()),
            ["check", "machine", "status", "deviations"],
            "V1_AND_EQUIVALENCE_VERIFICATION",
        )
    )
    print(
        _format_table(
            res.get("cu308_bug_repro", pd.DataFrame()),
            [
                "cutoff_s",
                "mode",
                "threshold",
                "first_hit",
                "first_tires",
                "fp",
                "scorable",
                "fp_per_1000",
                "full_vs_trunc_diff_n",
                "v1_expected_repro_ok",
            ],
            "CU308_D_PC3_FALLBACK_BUG_VS_V2",
        )
    )
    a_rt_df = res.get("a_rt_metrics", pd.DataFrame())
    if not a_rt_df.empty and "config_id" in a_rt_df.columns:
        focus = a_rt_df[a_rt_df["config_id"].isin(["A0_r20", "A_rt_r20", "A_rt_r20_fresh", "A_rt_r30", "A0_r30"])]
    else:
        focus = a_rt_df
    print(
        _format_table(
            focus,
            ["machine", "config_id", "eval_n", "scorable", "first_hit", "first_tires", "fp", "fp_per_1000", "paired_delta_med_s"],
            "FIXED_SPLIT_A0_VS_A_RT_METRICS",
        )
    )
    roll_df = res.get("a_rt_rolling_pooled", pd.DataFrame())
    if not roll_df.empty and "machine" in roll_df.columns:
        roll_pooled = roll_df[roll_df["machine"] == "POOLED_DEV"]
    else:
        roll_pooled = roll_df
    print(
        _format_table(
            roll_pooled,
            ["feedback_mode", "machine", "config_id", "first_hit", "first_tires", "fp", "scorable", "fp_per_1000"],
            "ROLLING_POOLED_A_RT_R20",
        )
    )
    print(
        _format_table(
            res.get("audit", pd.DataFrame()),
            ["scope", "machine", "check_type", "config_id", "with_fallback", "n_cycles", "mismatches", "passed"],
            "PREFIX_AND_ISOLATION_AUDIT",
        )
    )
    print(
        f"all_verification_exact={manifest.get('all_verification_exact')} "
        f"all_prefix_and_isolation_passed={manifest.get('all_prefix_and_isolation_passed')}"
    )


def _print_replay_summary(res: dict[str, Any]) -> None:
    manifest = res.get("manifest", {})
    print(f"mode=e5_replay_v2 out_dir={res.get('out_dir')}")
    print(
        "isolation_meta: "
        f"authorized_machines={manifest.get('authorized_machines_loaded')} "
        f"excluded={manifest.get('excluded_frozen_machines')} "
        f"routes={manifest.get('routes_executed')} "
        f"label_blind={manifest.get('label_blind_main_fit_cal')} "
        f"saved_before_labels={manifest.get('predictions_saved_before_label_join')} "
        f"label_iso_passed={manifest.get('integrated_label_isolation_check', {}).get('passed')} "
        f"n_frozen_pred_rows={manifest.get('n_frozen_prediction_rows')}"
    )

    v1_diag = res.get("v1_diagnostic", pd.DataFrame())
    if not v1_diag.empty:
        sub_v1 = v1_diag[v1_diag["machine"].isin(["POOLED_DEV", "CU412"])]
        print(
            _format_table(
                sub_v1 if not sub_v1.empty else v1_diag.head(12),
                ["v1_source", "machine", "policy_id", "first_hit", "first_tires", "fp", "scorable", "fp_per_1000", "cu412_post_fp_per_1000"],
                "E1_V1_DIAGNOSTIC_REPRO",
            )
        )

    e1_pol = res.get("e1_policy", pd.DataFrame())
    print(
        _format_table(
            e1_pol,
            ["machine", "policy_id", "first_hit", "first_tires", "fp", "scorable", "fp_per_1000", "cu412_post_fp_per_1000", "blocked_first_tires_n", "meets_fp_budget"],
            "E1_A_RT_R20_STATIC_VS_DYNAMIC",
        )
    )

    for tag_name, key_df, cols in (
        ("E1_STRESS_REMOVE_TOP_K", "e1_stress_topk", ["machine", "policy_id", "remove_k", "initial_h0", "first_hit", "first_tires", "fp", "fp_per_1000", "blocked_first_tires_n"]),
        ("E1_STRESS_INJECT_BURST", "e1_stress_inject", ["machine", "policy_id", "burst_len", "admitted_injected_n", "quarantined_injected_n", "threshold_jump", "eval_cycles_to_full_eviction", "first_hit", "fp"]),
        ("E2_E3_CU119_CLUSTER_RANKING", "cu119_ranking", ["route", "config_id", "branch_mode", "first_tire_scorable", "first_tire_alarm", "cluster_any_tire_alarm", "n_norm_ge_first_tire", "n_scorable_norm", "rank_percentile", "other_cu119_first_lost"]),
        ("E4_CONTAMINATION_AUDIT", "e4_contamination", ["machine", "config_id", "k_consecutive_leaks", "detected_n", "absorbed_n", "admitted_leak_n", "non_absorption_passed"]),
        ("E4_FEEDBACK_SENSITIVITY", "e4_feedback", ["machine", "config_id", "feedback_mode", "initial_shift_fp", "initial_shift_norm_scorable", "after_promote_fp", "after_promote_norm_scorable", "leak_detected_n", "rollback_count"]),
    ):
        frame = res.get(key_df, pd.DataFrame())
        if key_df == "e1_stress_topk" and not frame.empty:
            frame = frame[frame["machine"].isin(["CU119", "CU412"]) & frame["policy_id"].isin(["T0_fixed_h0", "T2_quarantine_w200"])]
        elif key_df == "e1_stress_inject" and not frame.empty:
            frame = frame[frame["machine"].isin(["CU109", "CU412"]) & frame["policy_id"].isin(["T1_rolling_all_w200", "T2_quarantine_w200"])]
        elif key_df == "cu119_ranking" and not frame.empty:
            frame = frame.sort_values(["within_5pm_rank_budget", "n_norm_ge_first_tire"], ascending=[False, True]).head(20)
        elif key_df == "e4_contamination" and not frame.empty:
            frame = frame[frame["k_consecutive_leaks"].isin([1, 6, 10]) & frame["machine"].isin(["CU109", "CU412"])]
        print(_format_table(frame, cols, tag_name))

    main_df = res.get("main_ledger", pd.DataFrame())
    if not main_df.empty:
        pooled_sub = main_df[main_df["machine"].isin(["POOLED_DEV", "CU412"]) & (main_df["branch_mode"] == "standalone")]
        print(
            _format_table(
                pooled_sub,
                ["machine", "route", "config_id", "policy_id", "eval_variant", "first_hit", "first_tires", "fp", "scorable", "fp_per_1000", "coverage_delta_vs_ref", "median_earlier_vs_ref_s", "meets_fp_budget"],
                "E5_POOLED_DEV_AND_CU412_STANDALONE",
            )
        )

    ab_df = res.get("ablation_ledger", pd.DataFrame())
    if not ab_df.empty:
        ab_pooled = ab_df[ab_df["machine"].isin(["POOLED_DEV", "CU412"])]
        print(
            _format_table(
                ab_pooled if not ab_pooled.empty else ab_df.head(20),
                ["machine", "config_id", "policy_id", "branch_mode", "first_hit", "first_tires", "fp", "scorable", "fp_per_1000", "a_rt_fp_headroom_left", "meets_fp_budget"],
                "E5_ABLATION_AND_PRIORITY_SUMMARY",
            )
        )

    acc_df = res.get("acceptance_summary", pd.DataFrame())
    print(
        _format_table(
            acc_df.head(25) if not acc_df.empty else acc_df,
            ["route", "config_id", "policy_id", "eval_variant", "branch_mode", "dev_first_hit", "dev_first_tires", "dev_fp_per_1000", "repeat_gain_windows", "cu412_pre_fp_per_1000", "cu412_post_fp_per_1000", "passes_all_acceptance_gates", "failure_reasons"],
            "E5_ACCEPTANCE_SUMMARY",
        )
    )
    perf = manifest.get("performance_summary", {})
    print(
        "performance_summary: "
        f"wall_elapsed_s={perf.get('wall_elapsed_s')} "
        f"executed={manifest.get('executed_machines')} "
        f"resumed={manifest.get('resumed_machines')} "
        f"by_route_s={perf.get('by_route_s')}"
    )
    slowest_df = pd.DataFrame(perf.get("top_slowest_steps", []))
    if not slowest_df.empty:
        print(
            _format_table(
                slowest_df.head(10),
                ["machine", "phase", "route", "config_id", "detail", "elapsed_s", "rows_eval"],
                "PERFORMANCE_TOP_STEPS",
            )
        )
    print(
        f"any_non_baseline_candidate_passed_all_gates={manifest.get('any_non_baseline_candidate_passed_all_gates')} "
        f"conclusion={manifest.get('conclusion_retain_baseline_reason')}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 Round 2 (v2) causal E0 checks and online replay CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "replay_v2.yaml",
        help="Path to configs/replay_v2.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output base directory (default from replay_v2.yaml)",
    )
    parser.add_argument(
        "--check-prefix",
        action="store_true",
        help="Run E0 verification, synthetic truncated sample export, and prefix/isolation checks.",
    )
    parser.add_argument(
        "--fixture-only",
        action="store_true",
        help="Run only synthetic fixture checks without loading local data.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Run full E1-E5 integrated multi-route online replay and evaluation.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Subdirectory name under experiments/joint_selection_v2/ for --replay outputs.",
    )
    parser.add_argument(
        "--routes",
        nargs="+",
        default=None,
        help="Subset of routes to run under --replay (default all: A B C D RESID E4).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing per-machine checkpoints and recompute --replay from scratch.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_logging(bool(args.verbose))
    replay_cfg, core_cfg = load_replay_v2_config(args.config)

    if args.replay:
        LOGGER.info("Starting full E1-E5 integrated multi-route online replay")
        res = run_joint_selection_study_v2(
            ROOT,
            replay_cfg,
            core_cfg,
            output_dir=args.output_dir,
            run_id=args.run_id,
            routes=args.routes,
            resume=not bool(args.no_resume),
        )
        _print_replay_summary(res)
        manifest = res.get("manifest", {})
        label_ok = bool(manifest.get("integrated_label_isolation_check", {}).get("passed", False))
        return 0 if label_ok else 1

    run_prefix = bool(args.check_prefix or args.fixture_only or not args.replay)
    if run_prefix:
        LOGGER.info("Starting E0 & prefix invariance checks (fixture_only=%s)", bool(args.fixture_only))
        res = run_e0_and_prefix_checks(
            ROOT,
            replay_cfg,
            core_cfg,
            output_dir=args.output_dir,
            fixture_only=bool(args.fixture_only),
        )
        _print_e0_summary(res)
        manifest = res.get("manifest", {})
        if res.get("mode") == "fixture_only":
            return 0 if bool(manifest.get("all_audit_passed", False)) else 1
        ok = bool(manifest.get("all_verification_exact", False)) and bool(
            manifest.get("all_prefix_and_isolation_passed", False)
        )
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
