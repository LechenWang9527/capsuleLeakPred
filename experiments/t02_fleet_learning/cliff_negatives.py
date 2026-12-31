"""T02 training-only resampling of measured unloading-cliff negatives."""

from __future__ import annotations

import numpy as np


def sample_cliff_rows(
    negatives: np.ndarray,
    names: list[str],
    rng: np.random.Generator,
    *,
    cliff_free_only: bool,
    min_excess: float = 1.0,
) -> np.ndarray:
    """Sample complete rows within the original perturbation band, never edit features.

    The caller has already excluded non-reference, near-leak and out-of-fold rows.
    Use the observed excess at the checkpoint, not a peak from an earlier phase.
    """
    cp = negatives[:, names.index("tau_cp")]
    look = negatives[:, names.index("bg_q95_look10")]
    excess = negatives[:, names.index("excess_at_q95env")]
    if cliff_free_only:
        boundary = (cp >= 15) & (look >= 2.0)
        low, high = 0.7, 2.1
    else:
        quiet = negatives[:, names.index("t_quiet_s")]
        bg = negatives[:, names.index("bg_q95_at_tau")]
        boundary = (cp > quiet) & (look >= 5.0) & (bg >= 1.5)
        low, high = min_excess, 4.5
    candidates = np.flatnonzero(
        boundary & np.isfinite(look) & (excess >= low) & (excess <= high)
    )
    return rng.choice(candidates, size=min(1500, len(candidates)), replace=False)
