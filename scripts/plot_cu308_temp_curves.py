"""Generate CU308 6-leak vs normal temperature comparison figure."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.evaluation.cu308_figures import (  # noqa: E402
    generate_cu308_all_phases_figures,
    generate_cu308_temp_comparison,
)

LOGGER = logging.getLogger("plot_cu308_temp_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-cycle", type=int, default=1376)
    parser.add_argument(
        "--out",
        default="reports/figures/cu308_6leaks_vs_normal_temp_curves.png",
    )
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    saved = generate_cu308_temp_comparison(
        PROJECT_ROOT, out_path, normal_cycle_idx=args.normal_cycle, dpi=args.dpi
    )
    out_3ch = PROJECT_ROOT / "reports/figures/cu308_all_9_phases_3channels.png"
    out_grid = PROJECT_ROOT / "reports/figures/cu308_all_9_phases_each_leak_vs_normal.png"
    generate_cu308_all_phases_figures(
        PROJECT_ROOT, out_3ch, out_grid, normal_cycle_idx=args.normal_cycle, dpi=args.dpi
    )
    LOGGER.info("Saved figures: %s, %s, %s", saved, out_3ch, out_grid)


if __name__ == "__main__":
    main()
