"""Thin CLI entrypoint for Round 5 (V5-H) timely-warning offline replay."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.h_timely_v5 import load_v5_config, run_h_timely_v5

LOGGER = logging.getLogger("h_timely_v5_cli")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _print_table(title: str, df: pd.DataFrame, cols: list[str]) -> None:
    if df is None or df.empty:
        print(f"[{title}] (empty)")
        return
    keep = [c for c in cols if c in df.columns]
    print(f"[{title}]")
    print((df[keep] if keep else df).to_string(index=False))


def _print_summary(result: dict[str, Any], elapsed_s: float) -> None:
    summary = result["summary"]
    print(
        f"interface={summary['interface_version']} "
        f"frozen_v4_exact_match={summary['frozen_v4_exact_match']} "
        f"baseline_parity_all_passed={summary['baseline_parity_all_passed']} "
        f"production_enable_allowed={summary['production_enable_allowed']} "
        f"elapsed_s={elapsed_s:.2f}"
    )
    print(f"output_dir={summary['output_dir']}")
    print(f"local_h0_replay_parity={json.dumps(summary['local_h0_replay_parity'], ensure_ascii=False)}")
    print(f"h0_recal_replay_parity={json.dumps(summary['h0_recal_replay_parity'], ensure_ascii=False)}")
    print(f"mechanism_support_by_machine={json.dumps(summary['mechanism_support_by_machine'], ensure_ascii=False)}")
    print(f"replace_candidate_eligible_arms={summary['replace_candidate_eligible_arms']}")

    mdf = result["metrics_df"]
    pooled = mdf[mdf["machine"] == "POOLED_DEV"]
    _print_table(
        "POOLED_DEV_ARMS",
        pooled,
        [
            "arm_id",
            "mode",
            "orig_win_first_hit",
            "first_any_alarm",
            "first_tires",
            "offline_before_next_start_hit",
            "offline_late_hit",
            "site_clock_unknown_hit",
            "events_hit",
            "fp",
            "norm_scorable",
            "norm_unscorable",
            "fp_per_1000",
            "fp_delta_vs_h0",
            "fp_removed_scorable_vs_h0",
            "fp_removed_to_unscorable_vs_h0",
            "lost_orig_first_count",
            "gained_first_count",
            "delayed_hit_count",
            "became_insufficient_vs_h0",
            "active_h3_branch_count",
            "h3_actually_enabled",
            "h3_late_coverage_ratio",
            "replace_candidate_eligible",
        ],
    )
    _print_table(
        "CHANNEL_COVERAGE_FUNNEL",
        result["funnel_df"],
        [
            "machine",
            "mechanism",
            "eval_cycles",
            "raw_temp_n",
            "raw_press_n",
            "anchor_valid_n",
            "fresh_temp_n",
            "fresh_press_n",
            "curr_fresh_temp_n",
            "curr_fresh_press_n",
            "joint_fresh_tp_n",
            "computable_n",
            "cal_scorable_n",
            "cal_rank_sufficient",
            "actually_active_n",
            "first_zero_reason",
        ],
    )
    _print_table(
        "H3_STAGE_BRANCH_DIAGNOSTICS",
        result["h3_diag_df"],
        [
            "machine",
            "branch_id",
            "stage",
            "fit_applicable",
            "fit_n",
            "cal_scorable_n",
            "cal_rank_sufficient",
            "active_in_joint_h3",
            "eval_scorable_norm_n",
            "standalone_fp",
            "standalone_first_hit",
            "standalone_pos_hit",
        ],
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Round 5 (V5-H) timely-warning offline replay CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "h_timely_v5.yaml",
        help="Path to configs/h_timely_v5.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: experiments/h_timely_v5).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_logging(bool(args.verbose))
    t0 = time.perf_counter()
    cfg = load_v5_config(args.config)
    result = run_h_timely_v5(ROOT, cfg, output_dir=args.output_dir)
    elapsed_s = time.perf_counter() - t0
    _print_summary(result, elapsed_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
