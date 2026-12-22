"""Pressure-only exhaust anchor detectors for the PRESS-A comparison.

The factory returns a callable compatible with the frozen H0 detector. Arm A
reproduces the frozen window; arms B and C search from the cycle start and use
the causal pressure rules registered in ``configs/pressure_exhaust_v1.yaml``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


Detector = Callable[..., tuple[bool, int | None, float, str]]


def _load_config(cfg_path: str | Path | None) -> Mapping[str, Any]:
    """Load the standalone detector configuration from UTF-8 YAML."""
    path = (
        Path(cfg_path)
        if cfg_path is not None
        else Path(__file__).resolve().parents[3] / "configs" / "pressure_exhaust_v1.yaml"
    )
    import yaml

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, Mapping):
        raise ValueError(f"Detector configuration must be a mapping: {path}")
    return config


def _detect_h0(
    pressure: np.ndarray,
    start_s: int,
    next_start_s: int | None,
    max_idx: int,
    cfg: Mapping[str, Any],
    *,
    require_pre510: bool,
    check_tail_margin: bool,
) -> tuple[bool, int | None, float, str]:
    """Reproduce the frozen H0 pressure detector without package imports."""
    tcfg = cfg["timing"]
    cross_min = int(tcfg["cross_min_s"])
    cross_max = int(tcfg["cross_max_s"])
    p_cut = float(tcfg["pressure_drop_bar"])
    plat_min = float(tcfg["plateau_min_bar"])
    plat_lo = int(tcfg["plateau_offset_start_s"])
    plat_hi = int(tcfg["plateau_offset_end_s"])
    tail_margin = int(tcfg["tail_margin_s"])

    search_lo = max(1, start_s + cross_min)
    search_hi = min(max_idx, start_s + cross_max)
    if next_start_s is not None:
        search_hi = min(search_hi, next_start_s - 1)
    if search_hi < search_lo:
        return False, None, float("nan"), "no_search_window"

    prev_p = pressure[search_lo - 1 : search_hi]
    curr_p = pressure[search_lo : search_hi + 1]
    cross = np.flatnonzero((prev_p >= p_cut) & (curr_p < p_cut))
    if cross.size == 0:
        return False, None, float("nan"), "no_6bar_crossing"

    mark = int(search_lo + int(cross[0]))
    if require_pre510 and mark < 510:
        return False, mark, float("nan"), "mark_before_510"
    if check_tail_margin and (mark + tail_margin >= len(pressure)):
        return False, mark, float("nan"), "tail_truncated"

    p_plat = pressure[max(0, mark + plat_lo) : min(max_idx + 1, mark + plat_hi)]
    if p_plat.size == 0 or not np.all(np.isfinite(p_plat)) or float(np.min(p_plat)) <= plat_min:
        return False, mark, float("nan"), "plateau_below_8bar"

    return True, mark, float(np.median(p_plat)), ""


def _plateau(
    pressure: np.ndarray,
    mark: int,
    start_s: int,
    cycle_hi: int,
    max_idx: int,
    config: Mapping[str, Any],
) -> tuple[bool, float]:
    """Check the 20 pressure reads in [t0 - 30, t0 - 10)."""
    timing = config["timing"]
    offsets = timing["plateau_offsets_s"]
    lo = mark + int(offsets[0])
    hi = mark + int(offsets[1])
    if lo < start_s or hi > cycle_hi + 1 or hi > max_idx + 1:
        return False, float("nan")
    values = pressure[lo:hi]
    expected_n = int(offsets[1]) - int(offsets[0])
    if values.size != expected_n or not np.all(np.isfinite(values)):
        return False, float("nan")
    if float(np.min(values)) <= float(timing["plateau_min_bar"]):
        return False, float("nan")
    return True, float(np.median(values))


def _detect_pressure_ordered(
    pressure: np.ndarray,
    start_s: int,
    next_start_s: int | None,
    max_idx: int,
    config: Mapping[str, Any],
    *,
    confirm: bool,
) -> tuple[bool, int | None, float, str]:
    """Find the first valid full-period crossing, with optional C confirmation."""
    values = np.asarray(pressure, dtype=np.float64)
    if values.size == 0 or max_idx < 0:
        return False, None, float("nan"), "no_search_window"

    timing = config["timing"]
    cut = float(timing["exhaust_below_bar"])
    cycle_hi = min(int(max_idx), len(values) - 1)
    if next_start_s is not None:
        cycle_hi = min(cycle_hi, int(next_start_s) - 1)
    search_lo = max(1, int(start_s) + 1)
    if cycle_hi < search_lo:
        return False, None, float("nan"), "no_search_window"

    # Enumerate only visible adjacent-sample crossings. This keeps the legacy
    # replay fast while making gaps and cycle boundaries explicit.
    previous = values[search_lo - 1 : cycle_hi]
    current = values[search_lo : cycle_hi + 1]
    crosses = search_lo + np.flatnonzero(
        np.isfinite(previous)
        & np.isfinite(current)
        & (previous >= cut)
        & (current < cut)
    )
    rearm_after: int | None = None
    last_plateau_failure: int | None = None
    last_unconfirmed: int | None = None
    confirm_n = int(timing["confirmation_samples"])
    for raw_mark in crosses:
        mark = int(raw_mark)
        if confirm and rearm_after is not None and mark <= rearm_after:
            continue
        passed, pre_med = _plateau(values, mark, int(start_s), cycle_hi, cycle_hi, config)
        if not passed:
            last_plateau_failure = mark
            continue
        if not confirm:
            return True, mark, pre_med, ""

        confirm_stop = min(mark + confirm_n, cycle_hi + 1)
        confirmation = values[mark:confirm_stop]
        lows = np.isfinite(confirmation) & (confirmation < cut)
        if confirmation.size == confirm_n and bool(np.all(lows)):
            return True, mark, pre_med, ""

        last_unconfirmed = mark
        invalid = np.flatnonzero(~lows)
        if invalid.size == 0:
            # The visible stream ended before confirmation. There can be no
            # later crossing within this call's max_idx boundary.
            break

        cancel_at = mark + int(invalid[0])
        if np.isfinite(values[cancel_at]) and values[cancel_at] > float(timing["plateau_min_bar"]):
            rearm_after = cancel_at
            continue
        rearm_start = cancel_at + 1
        if rearm_start <= cycle_hi:
            rearm_values = values[rearm_start : cycle_hi + 1]
            high = np.flatnonzero(
                np.isfinite(rearm_values) & (rearm_values > float(timing["plateau_min_bar"]))
            )
            rearm_after = rearm_start + int(high[0]) if high.size else cycle_hi
        else:
            rearm_after = cycle_hi

    if last_unconfirmed is not None:
        return False, last_unconfirmed, float("nan"), "candidate_unconfirmed"
    if last_plateau_failure is not None:
        return False, last_plateau_failure, float("nan"), "plateau_below_8bar"
    return False, None, float("nan"), "no_6bar_crossing"


def make_detector(arm: str, cfg_path: str | Path | None = None) -> Detector:
    """Return an H0-compatible detector for comparison arm A, B, or C.

    The returned callable has the same parameters and four-value result as
    ``stage_selection._detect_causal_exhaust_anchor``. Arms B and C use the
    standalone config and intentionally ignore the frozen time window and
    ``require_pre510`` flag. ``check_tail_margin`` only performs the original
    offline completeness check for arm A; B and C lock when their visible
    pressure evidence is complete.
    """
    arm = str(arm).upper()
    if arm not in {"A", "B", "C"}:
        raise ValueError("arm must be 'A', 'B', or 'C'")
    config = {} if arm == "A" else _load_config(cfg_path)

    def detector(
        pressure: np.ndarray,
        start_s: int,
        next_start_s: int | None,
        max_idx: int,
        cfg: Mapping[str, Any],
        *,
        require_pre510: bool = False,
        check_tail_margin: bool = True,
    ) -> tuple[bool, int | None, float, str]:
        if arm == "A":
            return _detect_h0(
                pressure,
                start_s,
                next_start_s,
                max_idx,
                cfg,
                require_pre510=require_pre510,
                check_tail_margin=check_tail_margin,
            )
        return _detect_pressure_ordered(
            pressure,
            start_s,
            next_start_s,
            max_idx,
            config,
            confirm=arm == "C",
        )

    detector.__name__ = f"detect_causal_exhaust_anchor_{arm.lower()}"
    return detector
