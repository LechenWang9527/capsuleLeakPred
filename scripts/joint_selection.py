"""CLI entry script for Phase 4 joint model-feature baseline verification and full replay.

Usage from repository root:
    python -B scripts/joint_selection.py --baseline
    python -B scripts/joint_selection.py --routes A,B,C,D
    python -B scripts/joint_selection.py --fixture-demo --routes A,B,C,D

Stdout prints aggregate metrics, verification status, and ledger counts only;
raw telemetry, barcodes, and per-cycle details are never printed to stdout.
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

from capsule_leak_pred.evaluation.joint_selection import (
    evaluate_config_on_split,
    load_route_models,
    run_joint_baseline_check,
    run_joint_selection_study,
    strip_internal_metric_fields,
)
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
        description="Phase 4 joint model-feature baseline verification and replay."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "joint_core.yaml",
        help="Path to joint_core YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output directory (defaults to config outputs.experiments_dir).",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run Step-1 A0 exact reproduction, 4-metric verification, CU412 shift, and A1 rolling baseline only.",
    )
    parser.add_argument(
        "--fixture-demo",
        action="store_true",
        help="Run data-free synthetic fixture smoke test for requested routes.",
    )
    parser.add_argument(
        "--routes",
        type=str,
        default="A,B,C,D",
        help="Comma-separated route list to run in full or fixture-demo mode (subset of A,B,C,D).",
    )
    parser.add_argument(
        "--feedback-modes",
        type=str,
        default=None,
        help="Optional comma-separated subset of feedback modes from config.",
    )
    parser.add_argument(
        "--strict-routes",
        action="store_true",
        help="Fail immediately if any requested route module B/C/D is missing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser.parse_args(argv)


def _print_baseline_summary(res: dict) -> None:
    manifest = res["manifest"]
    _print_section("SCOPE AND CHANNEL AVAILABILITY")
    print(f"authorized_machines: {manifest['authorized_machines_loaded']}")
    print(f"excluded_frozen_machines: {manifest['excluded_frozen_machines']}")
    print(f"input_cycle_counts: {manifest['input_cycle_counts']}")
    for mc, av in manifest["channel_availability"].items():
        print(
            f"avail[{mc}]: fit_n={av['fit_n']} temp={av['temp_source_type']} "
            f"valve_p3b={av['valve_active_p3b']} valve_p4a={av['valve_active_p4a']} "
            f"unload_rel={av['unload_boundary_reliable_in_fit']} "
            f"unload_rate={av['fit_unload_detected_rate']:.3f} cap_s={av['p4a_conservative_cap_s']}"
        )

    _print_section("A0 BASELINE VERIFICATION")
    vdf = res["verification"]
    print(vdf[["check", "machine", "status", "deviations"]].to_string(index=False))
    print(f"a0_verification_all_exact: {manifest['a0_verification_all_exact']}")

    _print_section("A0 FOUR-METRIC SUMMARY (DEV + CU412 + POOLED)")
    mdf = res["a0_metrics"]
    cols_m = [
        "machine",
        "config_id",
        "threshold",
        "first_hit",
        "first_tires",
        "events_hit",
        "events",
        "detected",
        "positive",
        "fp",
        "scorable",
        "unscorable",
        "fp_per_1000",
        "median_first_hit_rel_t0_s",
        "eval_o_hit",
    ]
    print(mdf[cols_m].to_string(index=False))

    _print_section("A0 REGIME STABILITY (CU412 PRE/POST DEC 4 AND RESTART)")
    sdf = res["a0_stability"]
    cols_s = [
        "machine",
        "config_id",
        "regime_name",
        "pre_fp",
        "pre_scorable",
        "pre_fp_per_1000",
        "post_fp",
        "post_scorable",
        "post_fp_per_1000",
        "delta_fp_per_1000",
        "both_regimes_meet_budget",
    ]
    print(sdf[cols_s].to_string(index=False))

    _print_section("A1 ROLLING POOLED SUMMARY BY FEEDBACK MODE")
    pdf = res["a1_pooled"]
    cols_p = [
        "feedback_mode",
        "machine",
        "config_id",
        "first_hit",
        "first_tires",
        "detected",
        "positive",
        "fp",
        "scorable",
        "unscorable",
        "fp_per_1000",
        "median_first_hit_rel_t0_s",
        "meets_fp_budget",
    ]
    print(pdf[cols_p].to_string(index=False))


def _run_fixture_demo(routes: list[str], cfg: dict, strict_routes: bool) -> int:
    loaded, status = load_route_models(routes, cfg, strict=strict_routes)
    _print_section("FIXTURE DEMO ROUTE LOADING")
    print(f"route_status: {status}")

    fx = make_minimal_joint_fixture(machine="CU109", seed=int(cfg.get("seed", 42)), cfg=cfg)
    ev_eval = fx.event_ids_full[fx.eval_mask]
    first_eval = fx.is_first_tire_full[fx.eval_mask]
    pseq_eval = fx.pos_seq_full[fx.eval_mask]

    rows = []
    for r_name, model in loaded.items():
        for c_spec in model.list_configs()[:2]:
            out = evaluate_config_on_split(
                model,
                c_spec,
                fx.fit_bundle,
                fx.cal_bundle,
                fx.eval_bundle,
                fx.y_eval,
                ev_eval,
                first_eval,
                pseq_eval,
                cfg,
                fold_id=0,
                seed=int(cfg.get("seed", 42)),
                include_fallback=True,
                include_cutoffs=False,
            )
            for eval_var, vpayload in out["variants"].items():
                row = strip_internal_metric_fields(vpayload["metrics"])
                row["eval_variant"] = eval_var
                row["fit_status"] = out["fit_result"].status
                rows.append(row)

    import pandas as pd

    df = pd.DataFrame(rows)
    cols = [
        "route",
        "config_id",
        "eval_variant",
        "fit_status",
        "calibration_status",
        "first_hit",
        "first_tires",
        "events_hit",
        "events",
        "fp",
        "scorable",
        "fp_per_1000",
        "median_first_hit_rel_t0_s",
    ]
    _print_section("FIXTURE DEMO METRICS")
    print(df[cols].to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _configure_logging(args.verbose)
    cfg = load_joint_config(args.config)
    route_list = [r.strip().upper() for r in args.routes.split(",") if r.strip()]

    if args.fixture_demo:
        return _run_fixture_demo(route_list, cfg, args.strict_routes)

    if args.baseline:
        res = run_joint_baseline_check(ROOT, cfg, output_dir=args.output_dir)
        _print_baseline_summary(res)
        return 0 if res["manifest"]["a0_verification_all_exact"] else 1

    fb_modes = (
        [m.strip() for m in args.feedback_modes.split(",") if m.strip()]
        if args.feedback_modes
        else None
    )
    res = run_joint_selection_study(
        ROOT,
        cfg,
        routes=route_list,
        feedback_modes=fb_modes,
        strict_routes=args.strict_routes,
        output_dir=args.output_dir,
    )
    _print_baseline_summary(res["baseline"])
    if res.get("halted_before_ranking"):
        _print_section("HALTED BEFORE RANKING")
        print("A0 baseline verification failed; candidate ranking aborted per Section 3.3.")
        return 1

    _print_section("FULL REPLAY ROUTE STATUS")
    print(f"route_status: {res['route_status']}")

    _print_section("INNER SELECTION LOG SUMMARY")
    sel_df = res["selection_log"]
    if not sel_df.empty:
        print(sel_df.to_string(index=False))

    _print_section("OUTER POOLED STRATEGIES (INNER-SELECTED + BASELINE)")
    op = res["outer_pooled"]
    if not op.empty:
        sub = op[(op["policy_type"] == "inner_selected_strategy") | (op["config_id"] == "A_r20")]
        cols = [
            "feedback_mode",
            "machine",
            "route",
            "config_id",
            "eval_variant",
            "first_hit",
            "first_tires",
            "detected",
            "positive",
            "fp",
            "scorable",
            "fp_per_1000",
            "median_first_hit_rel_t0_s",
            "median_earlier_vs_ref_s",
            "meets_fp_budget",
        ]
        print(sub[cols].to_string(index=False))

    _print_section("CU412 FROZEN SHIFT STABILITY")
    c412 = res["cu412_shift"]
    if not c412.empty:
        cols4 = [
            "route",
            "config_id",
            "eval_variant",
            "pre_fp",
            "pre_scorable",
            "pre_fp_per_1000",
            "post_fp",
            "post_scorable",
            "post_fp_per_1000",
            "delta_fp_per_1000",
            "both_regimes_meet_budget",
        ]
        print(c412[cols4].to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
