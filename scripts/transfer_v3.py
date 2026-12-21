"""CLI entrypoint for Phase 4/5 Round 3 (v3) cross-machine transfer and weak-leak study."""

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

from capsule_leak_pred.evaluation.transfer_v3 import (
    assert_holdout_gate_satisfied,
    check_bcd_modules_available,
    load_transfer_v3_config,
    run_contract_check_v3,
    run_dev_replay_v3,
    run_freeze_v3,
    run_holdout_v3,
)

LOGGER = logging.getLogger("transfer_v3_cli")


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
    sub = df[keep] if keep else df
    return f"[{title}]\n{sub.to_string(index=False)}"


def _print_contract_summary(res: dict[str, Any]) -> None:
    manifest = res.get("manifest", {})
    trunc_m = res.get("truncated_manifest", {})
    print(
        f"mode={res.get('mode')} contract_dir={res.get('contract_dir')} "
        f"truncated_samples_dir={res.get('truncated_samples_dir')}"
    )
    print(
        "scope: "
        f"dev={manifest.get('authorized_dev_machines')} "
        f"disabled={manifest.get('disabled_machines')} "
        f"holdout={manifest.get('holdout_machine')}"
    )
    print(
        "truncated_samples: "
        f"synthetic_only={trunc_m.get('synthetic_only')} "
        f"contains_real_data={trunc_m.get('contains_real_data')} "
        f"n_showcase_cycles={trunc_m.get('n_showcase_cycles')} "
        f"archetypes={len(trunc_m.get('archetypes_covered', []))}"
    )
    print(f"bcd_modules_available={manifest.get('bcd_modules_available')}")
    print(
        _format_table(
            res.get("audit", pd.DataFrame()),
            ["check", "scope", "mismatches", "passed", "detail"],
            "TRANSFER_V3_CONTRACT_AUDIT",
        )
    )
    print(f"all_contract_checks_passed={manifest.get('all_contract_checks_passed')}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Round 3 (v3) cross-machine transfer and weak-leak contract/replay/freeze/holdout CLI."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "transfer_v3.yaml",
        help="Path to configs/transfer_v3.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override base experiments output directory.",
    )
    parser.add_argument(
        "--check-contract",
        action="store_true",
        help="Run zero-real-data F0/F1 contract checks and export synthetic truncated samples.",
    )
    parser.add_argument(
        "--replay-dev",
        action="store_true",
        help="Run integrated F1/F3 development-machine replay (requires B, C, D modules).",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze qualifying F3 candidate manifest (requires completed --replay-dev run).",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Run gated F4 CU410 holdout evaluation (requires freeze manifest and Group E review).",
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=None,
        help="Path to freeze_manifest.json for --holdout gate verification.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run_id subdirectory under experiments/transfer_weak_leak_v3/.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable checkpoint resume and force full recomputation.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def _print_replay_summary(res: dict[str, Any]) -> None:
    manifest = res.get("manifest", {})
    print(f"mode={res.get('mode')} run_dir={res.get('run_dir')} fingerprint={str(manifest.get('fingerprint_sha256', ''))[:16]}")
    print(f"resumed_folds={manifest.get('resumed_folds')} wall_elapsed_s={manifest.get('wall_elapsed_s')}")

    repro_df = res.get("v2_repro_check", pd.DataFrame())
    print(
        _format_table(
            repro_df,
            ["check", "expected", "actual", "exact_match"],
            "F3_V2_BASELINE_REPRODUCTION",
        )
    )
    print(f"v2_repro_ok={manifest.get('v2_repro_ok')}")

    m_df = res.get("machine_metrics", pd.DataFrame())
    if not m_df.empty:
        full_m = m_df[m_df["eval_window"] == "FULL_ONBOARDING"].copy()
        print(
            _format_table(
                full_m,
                [
                    "machine",
                    "scenario",
                    "policy_id",
                    "config_id",
                    "branch_mode",
                    "first_hit",
                    "first_tires",
                    "first_missed_waiting",
                    "fp",
                    "norm_scorable",
                    "fp_per_1000",
                    "meets_fp_budget",
                    "median_earlier_vs_ref_s",
                ],
                "F3_MACHINE_AND_POOLED_SUMMARY",
            )
        )

    onb_df = res.get("onboarding", pd.DataFrame())
    if not onb_df.empty:
        onb_pool = onb_df[(onb_df["eval_window"] == "FULL_ONBOARDING") & (onb_df["machine"] == "POOLED_DEV")]
        if onb_pool.empty:
            onb_pool = onb_df[onb_df["eval_window"] == "FULL_ONBOARDING"]
        print(
            _format_table(
                onb_pool,
                [
                    "machine",
                    "scenario",
                    "policy_id",
                    "config_id",
                    "first_hit",
                    "first_tires",
                    "first_missed_waiting",
                    "fp",
                    "norm_scorable",
                    "fp_per_1000",
                    "manual_intervention_count",
                    "audit_all_passed",
                ],
                "G_ONBOARDING_SUMMARY",
            )
        )

    w_df = res.get("weak_signal_ablation", pd.DataFrame())
    if not w_df.empty:
        print(
            _format_table(
                w_df,
                [
                    "machine",
                    "stage_family",
                    "scenario",
                    "config_id",
                    "branch_mode",
                    "fit_applicable",
                    "first_hit",
                    "first_tires",
                    "fp",
                    "norm_scorable",
                    "fp_per_1000",
                    "formal_claim_allowed",
                ],
                "W_WEAK_SIGNAL_SUMMARY",
            )
        )

    cap_df = res.get("capacity", pd.DataFrame())
    print(
        _format_table(
            cap_df,
            [
                "policy_id",
                "config_id",
                "n_states",
                "total_cycles_processed",
                "throughput_cycles_per_s",
                "latency_p50_ms",
                "latency_p95_ms",
                "peak_memory_mb",
                "total_state_mb",
            ],
            "D_CAPACITY_BENCHMARK",
        )
    )
    f3_gate = manifest.get("f3_gate", {})
    print(
        f"f3_selection_gate_passed={f3_gate.get('f3_selection_gate_passed')} "
        f"frozen_candidate_id={f3_gate.get('frozen_candidate_id')}"
    )


def _print_freeze_summary(res: dict[str, Any]) -> None:
    manifest = res.get("manifest", {})
    print(
        f"mode={res.get('mode')} freeze_manifest={res.get('freeze_manifest_path')} "
        f"git_head={manifest.get('git_head')}"
    )
    print(
        f"v2_repro_ok={manifest.get('v2_repro_ok')} "
        f"f3_selection_gate_passed={manifest.get('f3_selection_gate_passed')} "
        f"frozen_candidate_id={manifest.get('frozen_candidate_id')} "
        f"independent_review_passed={manifest.get('independent_review_passed')} "
        f"holdout_status={manifest.get('holdout_status')}"
    )
    audits = manifest.get("f3_gate_audit", {}).get("candidate_audits", [])
    if audits:
        a_df = pd.DataFrame(audits)
        print(
            _format_table(
                a_df,
                [
                    "candidate_id",
                    "is_baseline_ctrl",
                    "passed_all_gates",
                    "clean_gain_weeks",
                    "pooled_first_hit",
                    "pooled_first_tires",
                    "pooled_fp",
                    "pooled_fp_per_1000",
                    "worst_machine_fp_per_1000",
                    "rejection_reasons",
                ],
                "F3_SELECTION_GATE_AUDIT",
            )
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_logging(bool(args.verbose))
    transfer_cfg, core_cfg = load_transfer_v3_config(args.config)

    if args.holdout:
        base_out = args.output_dir or (ROOT / str(transfer_cfg["outputs"]["experiments_dir"]))
        run_id = args.run_id or str(transfer_cfg.get("f3_evaluation", {}).get("run_id", "default_v3"))
        cand_run_manifest = base_out / run_id / "freeze_manifest.json"
        manifest_path = args.freeze_manifest or (cand_run_manifest if cand_run_manifest.exists() else (base_out / "freeze_manifest.json"))
        try:
            res = run_holdout_v3(
                ROOT,
                transfer_cfg,
                core_cfg,
                manifest_path,
                output_dir=args.output_dir,
            )
        except PermissionError as exc:
            LOGGER.error("Holdout gate blocked: %s", exc)
            print(f"holdout_blocked={exc}")
            return 2
        print(
            _format_table(
                res.get("metrics", pd.DataFrame()),
                ["machine", "scenario", "policy_id", "config_id", "events_hit", "events", "first_hit", "first_tires", "fp", "norm_scorable", "fp_per_1000"],
                "F4_CU410_HOLDOUT_SUMMARY",
            )
        )
        return 0

    if args.replay_dev or args.freeze:
        bcd = check_bcd_modules_available(transfer_cfg)
        missing = [k for k, ok in bcd.items() if not ok]
        if missing:
            LOGGER.error(
                "Cannot run %s before B/C/D handoff; missing modules: %s",
                "--replay-dev" if args.replay_dev else "--freeze",
                missing,
            )
            print(f"missing_bcd_modules={missing}")
            return 2

    if args.replay_dev:
        LOGGER.info("Starting F1/F3 3-machine development integration replay")
        res = run_dev_replay_v3(
            ROOT,
            transfer_cfg,
            core_cfg,
            output_dir=args.output_dir,
            run_id=args.run_id,
            resume=not bool(args.no_resume),
        )
        _print_replay_summary(res)
        return 0

    if args.freeze:
        LOGGER.info("Evaluating F3 exit rules and generating freeze_manifest.json")
        res = run_freeze_v3(
            ROOT,
            transfer_cfg,
            core_cfg,
            output_dir=args.output_dir,
            run_id=args.run_id,
        )
        _print_freeze_summary(res)
        return 0

    # Default or explicit --check-contract
    LOGGER.info("Starting v3 F0/F1 synthetic contract checks and sample export")
    res = run_contract_check_v3(ROOT, transfer_cfg, core_cfg, output_dir=args.output_dir)
    _print_contract_summary(res)
    return 0 if bool(res["manifest"].get("all_contract_checks_passed", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
