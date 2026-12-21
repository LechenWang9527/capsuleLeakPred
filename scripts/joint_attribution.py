"""CLI entry script for Phase 4 Section 3.3 attribution and minimal-temp controls.

Usage from repository root:
    python -B scripts/joint_attribution.py
    python -B scripts/joint_attribution.py --fixture-demo

Writes outputs strictly to experiments/joint_selection_v1/attribution/ without modifying
existing source, config, or main replay files. Prints aggregate tables only; raw data,
barcodes, and per-tire detail rows are never printed to stdout.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capsule_leak_pred.evaluation.joint_attribution import (
    DEFAULT_ATTRIBUTION_CONFIG,
    run_joint_attribution_study,
    run_machine_attribution,
)
from capsule_leak_pred.evaluation.joint_selection import load_route_models
from capsule_leak_pred.features.joint_inputs import (
    load_joint_config,
    make_minimal_joint_fixture,
)


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4 Section 3.3 attribution, timelines, and minimal-temp controls."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ATTRIBUTION_CONFIG,
        help="Path to joint_attribution YAML configuration.",
    )
    parser.add_argument(
        "--core-config",
        type=Path,
        default=None,
        help="Optional override path to joint_core.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override output directory (defaults to experiments/joint_selection_v1/attribution).",
    )
    parser.add_argument(
        "--routes",
        type=str,
        default="A,B,C,D",
        help="Comma-separated route list (default: A,B,C,D).",
    )
    parser.add_argument(
        "--fixture-demo",
        action="store_true",
        help="Run end-to-end attribution smoke check on data-free synthetic fixture.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser.parse_args(argv)


def _print_aggregate_summary(res: dict) -> None:
    manifest = res["manifest"]
    _print_section("ATTRIBUTION SCOPE AND ROUTE STATUS")
    print(f"output_dir: {res['output_dir']}")
    print(f"split_mode: {manifest['split_mode']}")
    print(f"route_status: {manifest['route_status']}")
    for mc, info in manifest["machines"].items():
        av = info["channel_availability"]
        print(
            f"machine[{mc}]: input_cycles={info['input_cycle_count']} "
            f"eval_cycles={info['eval_cycle_count']} "
            f"valve_p4a={av['valve_active_p4a']} valve_p3b={av['valve_active_p3b']}"
        )

    _print_section("MINIMAL-TEMP SIMPLIFIED CONTROLS (NON-SEARCH, 0..20s TEMP ONLY)")
    mt = res["minimal_temp_controls"]
    if not mt.empty:
        cols_mt = [
            "machine",
            "route",
            "config_id",
            "eval_variant",
            "applicable",
            "control_status",
            "first_hit",
            "first_tires",
            "fp",
            "scorable",
            "fp_per_1000",
            "median_first_hit_rel_t0_s",
            "reason",
        ]
        avail_cols = [c for c in cols_mt if c in mt.columns]
        print(mt[avail_cols].to_string(index=False))

    _print_section("PAIRED INFORMATION-BLOCK ATTRIBUTION SUMMARY")
    pa_df = res["paired_attribution"]
    if not pa_df.empty:
        cols_pa = [
            "machine",
            "route",
            "block_name",
            "comparison_mode",
            "full_config_id",
            "reduced_config_id",
            "status",
            "delta_first_hit",
            "masked_positive_count",
            "delta_fp",
            "delta_fp_common",
            "delta_restart_fp",
            "coverage_delta",
            "median_earlier_full_vs_reduced_s",
        ]
        print(pa_df[cols_pa].to_string(index=False))

    _print_section("SAME-SCALE ROUTE B BRANCH ABLATION SUMMARY")
    ss_df = res["same_scale_ablation"]
    if not ss_df.empty:
        cols_ss = [
            "machine",
            "full_config_id",
            "removed_branch",
            "status",
            "shared_threshold",
            "delta_first_hit_same_cut",
            "delta_detected_same_cut",
            "delta_fp_same_cut",
            "added_cov_norm_n",
            "n_pos_earlier_same_cut",
            "median_timing_gain_s_same_cut",
            "alarms_identical_at_same_cut",
            "has_genuine_incremental_evidence",
            "has_coverage_only_gain",
        ]
        print(ss_df[cols_ss].to_string(index=False))

    _print_section("FROZEN CONFIG APPLICABILITY AND TIMELINE COUNTS")
    m_df = res["metrics"]
    if not m_df.empty:
        nat = m_df[m_df["eval_variant"] == "native"]
        agg = (
            nat.groupby(["machine", "route"], as_index=False)
            .agg(
                configs=("config_id", "count"),
                applicable=("applicable", "sum"),
                max_first_hit=("first_hit", "max"),
                min_fp_per_1000=("fp_per_1000", "min"),
            )
        )
        print(agg.to_string(index=False))
    print(f"first_tire_timeline_rows_saved: {len(res['first_tire_timeline'])}")
    print(f"positive_cluster_timeline_rows_saved: {len(res['positive_timeline'])}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.verbose)
    attr_cfg = load_joint_config(args.config)
    core_path = (
        args.core_config
        if args.core_config is not None
        else (ROOT / str(attr_cfg.get("core_config_path", "configs/joint_core.yaml")))
    )
    core_cfg = load_joint_config(core_path)
    route_list = [r.strip().upper() for r in args.routes.split(",") if r.strip()]

    if args.fixture_demo:
        models, status = load_route_models(route_list, core_cfg, strict=True)
        fx = make_minimal_joint_fixture(machine="CU109", seed=int(core_cfg.get("seed", 42)), cfg=core_cfg)
        m_res = run_machine_attribution(fx.telemetry, models, core_cfg, attr_cfg)
        _print_section("FIXTURE ATTRIBUTION DEMO")
        print(f"route_status: {status}")
        print(f"metrics_rows: {len(m_res['metrics_rows'])}")
        print(f"paired_rows: {len(m_res['paired_rows'])}")
        print(f"same_scale_rows: {len(m_res['same_scale_rows'])}")
        print(f"min_temp_rows: {len(m_res['min_temp_rows'])}")
        return 0

    res = run_joint_attribution_study(
        ROOT,
        core_cfg,
        attr_cfg,
        routes=route_list,
        strict_routes=True,
        output_dir=args.output_dir,
    )
    _print_aggregate_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
