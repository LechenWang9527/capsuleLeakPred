"""CLI entrypoint for Phase 4/5 Round 4 (v4) contract checks, dev replay, and independent 4-line freeze."""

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

from capsule_leak_pred.evaluation.transfer_v4 import (
    FOUR_LINE_IDS_V4,
    load_transfer_v4_config,
    run_contract_check_v4,
    run_dev_replay_v4,
    run_freeze_v4,
)

LOGGER = logging.getLogger("transfer_v4_cli")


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
    print(
        f"mode={res.get('mode')} interface={manifest.get('interface_version_v4')} "
        f"synthetic_only={manifest.get('synthetic_only')} "
        f"contains_real_data={manifest.get('contains_real_data')} "
        f"workspace_written={manifest.get('workspace_written')}"
    )
    print(
        "scope: "
        f"dev={manifest.get('authorized_dev_machines')} "
        f"disabled={manifest.get('disabled_machines')} "
        f"holdout={manifest.get('holdout_machine')}"
    )
    print(f"frozen_cycle_key={manifest.get('frozen_cycle_key_v4')}")
    print(f"bcd_modules_available={manifest.get('bcd_modules_available')}")
    print(
        _format_table(
            res.get("audit", pd.DataFrame()),
            ["check", "scope", "mismatches", "passed", "detail"],
            "TRANSFER_V4_CONTRACT_AUDIT",
        )
    )
    print(f"all_contract_checks_passed={manifest.get('all_contract_checks_passed')}")


def _rel_path_str(p: str | Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def _print_replay_summary(res: dict[str, Any]) -> None:
    m = res.get("manifest", {})
    print(
        f"mode={res.get('mode')} run_id={m.get('run_id')} run_dir={_rel_path_str(m.get('run_dir', ''))} "
        f"h_repro_ok={m.get('h_repro_ok')} ranking_stopped={m.get('ranking_stopped')} "
        f"wall_s={m.get('wall_elapsed_s')}"
    )
    print(f"git_head={m.get('git_head')} fingerprint_sha256={m.get('fingerprint_sha256')}")
    print(
        _format_table(
            res.get("h_repro_check", pd.DataFrame()),
            ["check", "exact_match", "actual"],
            "H_REPRO_AND_TIMING_CHECK",
        )
    )
    ref_2x2 = res.get("reference_2x2", pd.DataFrame())
    print(
        _format_table(
            ref_2x2,
            [
                "arm_id",
                "pooled_first_hit",
                "pooled_first_tires",
                "pooled_fp",
                "pooled_scorable",
                "pooled_fp_per_1000",
                "cu109_fp",
                "cu109_w3_fp",
                "cu119_first_hit",
                "cu308_first_hit",
                "lost_vs_H_matched_n",
                "all_z_gates_passed",
            ],
            "REFERENCE_2X2_AGGREGATE",
        )
    )
    weak_df = res.get("weak_leak_p4a_tp", pd.DataFrame())
    if isinstance(weak_df, pd.DataFrame) and not weak_df.empty:
        w_agg = (
            weak_df.groupby(["scenario", "arm_id"], as_index=False, sort=False)
            .agg(
                first_hit=("first_hit", "sum"),
                first_tires=("first_tires", "sum"),
                fp=("fp", "sum"),
                norm_scorable=("norm_scorable", "sum"),
                rescued_first_n=("rescued_missed_h_first_n", "sum"),
                stop_triggered=("physical_stop_triggered", "max"),
                subseq_only=("cluster_only_subseq_valid", "max"),
            )
        )
        print(
            _format_table(
                w_agg,
                ["scenario", "arm_id", "first_hit", "first_tires", "fp", "norm_scorable", "rescued_first_n", "stop_triggered", "subseq_only"],
                "WEAK_LEAK_P4A_POOLED",
            )
        )
    reg_df = res.get("regime_stress", pd.DataFrame())
    if isinstance(reg_df, pd.DataFrame) and not reg_df.empty:
        r_agg = (
            reg_df.groupby(["is_simulated", "scenario_id", "burst_len"], as_index=False, sort=False)
            .agg(
                n_runs=("passed", "count"),
                passed_all=("passed", "all"),
                swallowed=("swallowed_leak_alarms", "sum"),
                contaminations=("snapshot_contaminations", "sum"),
                rollbacks=("auto_rollbacks", "sum"),
            )
        )
        print(
            _format_table(
                r_agg,
                ["is_simulated", "scenario_id", "burst_len", "n_runs", "passed_all", "swallowed", "contaminations", "rollbacks"],
                "REGIME_STRESS_AGGREGATE",
            )
        )
    line_rows = [
        {
            "line_id": lid,
            "conclusion_level": m.get("line_verdicts", {}).get(lid, {}).get("conclusion_level"),
            "frozen_candidate_id": m.get("line_verdicts", {}).get(lid, {}).get("frozen_candidate_id"),
            "retained_baseline": m.get("line_verdicts", {}).get(lid, {}).get("retained_baseline"),
            "veto_reasons": "; ".join(str(x) for x in m.get("line_verdicts", {}).get(lid, {}).get("veto_reasons", [])),
        }
        for lid in FOUR_LINE_IDS_V4
    ]
    print(
        _format_table(
            pd.DataFrame(line_rows),
            ["line_id", "conclusion_level", "frozen_candidate_id", "retained_baseline", "veto_reasons"],
            "FOUR_LINE_VERDICTS",
        )
    )


def _print_freeze_summary(res: dict[str, Any]) -> None:
    m = res.get("manifest", {})
    print(
        f"mode={res.get('mode')} run_id={m.get('run_id')} "
        f"freeze_manifest={_rel_path_str(res.get('freeze_manifest_path', ''))} "
        f"h_repro_ok={m.get('h_repro_ok')} "
        f"f4_selection_gate_passed={m.get('f4_selection_gate_passed')}"
    )
    print(
        f"frozen_by_line={m.get('frozen_candidates_by_line')} "
        f"holdout_status={m.get('holdout_status')} "
        f"independent_review_passed={m.get('independent_review_passed')} "
        f"independent_review_signoff={m.get('independent_review_signoff')!r}"
    )
    line_rows = [
        {
            "line_id": lid,
            "conclusion_level": m.get("line_verdicts", {}).get(lid, {}).get("conclusion_level"),
            "frozen_candidate_id": m.get("line_verdicts", {}).get(lid, {}).get("frozen_candidate_id"),
            "retained_baseline": m.get("line_verdicts", {}).get(lid, {}).get("retained_baseline"),
        }
        for lid in FOUR_LINE_IDS_V4
    ]
    print(
        _format_table(
            pd.DataFrame(line_rows),
            ["line_id", "conclusion_level", "frozen_candidate_id", "retained_baseline"],
            "FREEZE_FOUR_LINE_SUMMARY",
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Round 4 (v4) transfer, P4A TP-link, and regime-stress evaluation CLI."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "transfer_v4.yaml",
        help="Path to configs/transfer_v4.yaml",
    )
    parser.add_argument(
        "--check-contract",
        action="store_true",
        help="Run zero-real-data, zero-workspace-write v4 contract checks.",
    )
    parser.add_argument(
        "--replay-dev",
        action="store_true",
        help="Run full 3-machine v4 dev replay with save-before-join and 4-line evaluation.",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Audit finished dev replay deliverables and emit freeze_manifest.json.",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Reserved CU410 holdout gate (strictly blocked pending freeze and independent review).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override base output experiments directory.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Override run identifier inside output directory.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoints and run dev replay fresh from step 0.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_logging(bool(args.verbose))
    transfer_cfg, core_cfg = load_transfer_v4_config(args.config)

    if args.holdout:
        LOGGER.error("CU410 holdout is strictly sealed until formal freeze and independent review signoff.")
        print("holdout_blocked=CU410_LOCKED_AWAITING_REVIEW")
        return 2

    if args.replay_dev:
        LOGGER.info("Running Round 4 3-machine dev replay (resume=%s)", not bool(args.no_resume))
        res = run_dev_replay_v4(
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
        LOGGER.info("Running Round 4 4-line freeze verification")
        res = run_freeze_v4(
            ROOT,
            transfer_cfg,
            core_cfg,
            output_dir=args.output_dir,
            run_id=args.run_id,
        )
        _print_freeze_summary(res)
        return 0

    LOGGER.info("Running v4 Step 1 in-memory synthetic contract check (no workspace writes)")
    res = run_contract_check_v4(ROOT, transfer_cfg, core_cfg, output_dir=None)
    _print_contract_summary(res)
    return 0 if bool(res["manifest"].get("all_contract_checks_passed", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
