"""Thin CLI entrypoint for Step 2 false-alarm, causal baseline, and P4B diagnostics."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation import load_step2_config, run_step2_evaluation  # noqa: E402
from capsule_leak_pred.evaluation.step2_figures import render_step2_figures  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 2 false-alarm & P4B diagnostic analysis.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "evaluation_step2.yaml",
        help="Path to Step 2 evaluation YAML configuration.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = parse_args()
    cfg = load_step2_config(args.config)
    results = run_step2_evaluation(cfg, project_root=PROJECT_ROOT)
    figs = render_step2_figures(results, cfg, project_root=PROJECT_ROOT)
    exp_note = results["summary"]["exploratory_window_note"]
    logging.getLogger("run_step2_analysis").info(
        "Completed Step 2 diagnostics: status=%s candidates=%s figs=%s",
        exp_note["exploratory_status"],
        exp_note["candidate_windows_retained_for_step3"],
        list(figs.values()),
    )


if __name__ == "__main__":
    main()
