"""Dynamic 9-phase physical lifecycle segmentation and 3x2 validation plot for CU412.

Reuses raw Historian parsing and complete-cycle detection from
`scripts/plot_release_phase_zoom.py` without duplicating XML parsing logic.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_release_phase_zoom as base  # noqa: E402

LOGGER = logging.getLogger("cu412_single_tire_phases")

OUT_FIG = Path("reports/cu412_eda_v1/figures/cu412_eda_v1_fig6_single_tire_phase_validation.png")
OUT_JSON = Path("data/interim/cu412_single_tire_phases_demo.json")

GRID_MIN = -65
GRID_MAX = 860
T_GRID = np.arange(GRID_MIN, GRID_MAX + 1, dtype=np.int32)

PHASE_DEFS: List[Tuple[str, str, str, str]] = [
    ("P0_Shaping", "Low-P Shaping", "P0", "#f8fafc"),
    ("P1_Pressurize", "Fast Pressurize", "P1", "#eff6ff"),
    ("P2A_HighP_Cool", "High-P Thermal Decay", "P2A", "#f1f5f9"),
    ("P2B_HighP_Steady", "High-P Steady Hold", "P2B", "#e0f2fe"),
    ("P3A_RampDown", "Controlled Ramp-Down", "P3A", "#f8fafc"),
    ("P3B_MidP_Hold", "Mid-P Steady Hold", "P3B", "#eef2ff"),
    ("P4A_Exhaust", "Primary Exhaust", "P4A", "#fefce8"),
    ("Bump_Unload", "Unload Assist Bump", "B", "#ffedd5"),
    ("P4B_Vacuum", "Vacuum & Open Hold", "P4B", "#ecfdf5"),
]

@dataclass
class PhaseSegment:
    """Represents one dynamically segmented physical phase of a single tire cycle."""

    code: str
    name: str
    short_code: str
    fill: str
    start_s: float
    end_s: float
    duration_s: float
    press_mean: float
    press_max: float
    valve_mean: float
    valve_max: float
    temp_start: float
    temp_end: float
    temp_mean: float

def zoh_resample_single(
    t_anchor: float,
    t_arr: np.ndarray,
    v_arr: np.ndarray,
    grid: np.ndarray = T_GRID,
) -> np.ndarray:
    """Resample a single channel onto `t_anchor + grid` using Zero-Order Hold."""
    query_t = t_anchor + grid.astype(np.float64)
    idx = np.searchsorted(t_arr, query_t, side="right") - 1
    idx = np.clip(idx, 0, len(v_arr) - 1)
    return v_arr[idx].astype(np.float64)

def segment_nine_phases(
    p_1s: np.ndarray,
    v_1s: np.ndarray,
    t_1s: np.ndarray,
    t_exhaust_target: float,
    grid: np.ndarray = T_GRID,
) -> Optional[List[PhaseSegment]]:
    """Dynamically detect 9 contiguous non-overlapping physical phase boundaries."""
    g_min = int(grid[0])

    def idx_at(sec: int) -> int:
        return int(np.clip(sec - g_min, 0, len(grid) - 1))

    # 1. P0_Shaping: [-65s, -15s] first valve >= 40% up to t = 0s
    w0_lo, w0_hi = idx_at(-65), idx_at(-15)
    hits_p0 = np.where(v_1s[w0_lo : w0_hi + 1] >= 40.0)[0]
    t_shape_start = float(grid[w0_lo + int(hits_p0[0])]) if len(hits_p0) > 0 else -50.0
    if t_shape_start >= -5.0:
        return None

    # 2. P1_Pressurize: 0s to t_high_start (first P >= 16.2 bar)
    w1_lo, w1_hi = idx_at(0), idx_at(120)
    hits_high = np.where(p_1s[w1_lo : w1_hi + 1] >= 16.2)[0]
    if len(hits_high) == 0:
        return None
    t_high_start = float(grid[w1_lo + int(hits_high[0])])

    # 4. P2B_HighP_Steady end -> t_ramp_start:
    # Sustained drop below (high-pressure median - 0.30 bar) after t > t_high_start + 60s
    hp_probe_lo = idx_at(int(t_high_start) + 20)
    hp_probe_hi = idx_at(min(int(t_high_start) + 180, int(t_exhaust_target) - 200))
    if hp_probe_hi <= hp_probe_lo + 10:
        return None
    hp_median = float(np.median(p_1s[hp_probe_lo : hp_probe_hi + 1]))
    hp_thresh = hp_median - 0.30

    ramp_search_lo = idx_at(int(t_high_start) + 60)
    ramp_search_hi = idx_at(min(int(t_exhaust_target) - 150, int(grid[-1]) - 30))
    t_ramp_start: Optional[float] = None
    for k in range(ramp_search_lo, ramp_search_hi + 1):
        if k + 5 < len(p_1s) and np.all(p_1s[k : k + 6] < hp_thresh):
            t_ramp_start = float(grid[k])
            break
    if t_ramp_start is None:
        return None

    # 3. P2A_HighP_Cool end -> t_high_steady = min(t_high_start + 85s, t_ramp_start - 20s)
    t_high_steady = min(t_high_start + 85.0, t_ramp_start - 20.0)

    # 5. P3A_RampDown end -> t_mid_start:
    # First second where P <= 12.2 bar and subsequent 15s pressure drop < 0.25 bar
    mid_search_lo = idx_at(int(t_ramp_start) + 30)
    mid_search_hi = idx_at(int(t_exhaust_target) - 30)
    t_mid_start: Optional[float] = None
    for k in range(mid_search_lo, mid_search_hi + 1):
        if p_1s[k] <= 12.2 and k + 15 < len(p_1s):
            if (p_1s[k] - p_1s[k + 15]) < 0.25 and p_1s[k + 15] >= 10.8:
                t_mid_start = float(grid[k])
                break
    if t_mid_start is None:
        return None

    # 6. P3B_MidP_Hold end -> t_exhaust_start (t_rel_0 - t_cure_start)
    t_exhaust_start = float(round(t_exhaust_target))

    # 7. P4A_Exhaust end -> t_bump_start:
    # First unload valve pulse >= 5% within [t_exhaust_start + 20s, t_exhaust_start + 65s]
    exh_int = int(round(t_exhaust_start))
    b_lo = idx_at(exh_int + 20)
    b_hi = idx_at(exh_int + 65)
    hits_bump = np.where(v_1s[b_lo : b_hi + 1] >= 5.0)[0]
    if len(hits_bump) == 0:
        return None
    t_bump_start = float(grid[b_lo + int(hits_bump[0])])

    # 8. Bump_Unload end -> t_vacuum_start:
    # After the mini-bump peak following unload pulse, first second P drops back <= 0.005 bar
    bump_int = int(round(t_bump_start))
    pk_lo = idx_at(bump_int)
    pk_hi = idx_at(bump_int + 12)
    if pk_hi <= pk_lo:
        return None
    pk_rel = int(np.argmax(p_1s[pk_lo : pk_hi + 1]))
    pk_idx = pk_lo + pk_rel

    vac_search_hi = idx_at(bump_int + 22)
    t_vacuum_start: Optional[float] = None
    for k in range(pk_idx + 1, vac_search_hi + 1):
        if p_1s[k] <= 0.005:
            t_vacuum_start = float(grid[k])
            break
    if t_vacuum_start is None:
        t_vacuum_start = float(grid[min(idx_at(bump_int + 6), len(grid) - 2)])

    # 9. P4B_Vacuum end -> t_next_shape:
    # First second >= t_vacuum_start + 15s where next tire valve >= 40%, minus 1 second
    vac_int = int(round(t_vacuum_start))
    ns_lo = idx_at(vac_int + 15)
    ns_hi = idx_at(min(vac_int + 95, int(grid[-1])))
    hits_next = np.where(v_1s[ns_lo : ns_hi + 1] >= 40.0)[0]
    if len(hits_next) == 0:
        return None
    t_next_shape = float(grid[ns_lo + int(hits_next[0])] - 1)

    boundaries = [
        (t_shape_start, 0.0),
        (0.0, t_high_start),
        (t_high_start, t_high_steady),
        (t_high_steady, t_ramp_start),
        (t_ramp_start, t_mid_start),
        (t_mid_start, t_exhaust_start),
        (t_exhaust_start, t_bump_start),
        (t_bump_start, t_vacuum_start),
        (t_vacuum_start, t_next_shape),
    ]

    for b_start, b_end in boundaries:
        if not (b_start < b_end):
            return None

    segments: List[PhaseSegment] = []
    for (code, name, short_code, fill), (s_sec, e_sec) in zip(PHASE_DEFS, boundaries):
        i0 = idx_at(int(round(s_sec)))
        i1 = idx_at(int(round(e_sec)))
        sl = slice(i0, max(i0 + 1, i1 + 1))
        p_seg = p_1s[sl]
        v_seg = v_1s[sl]
        t_seg = t_1s[sl]
        segments.append(
            PhaseSegment(
                code=code,
                name=name,
                short_code=short_code,
                fill=fill,
                start_s=round(s_sec, 1),
                end_s=round(e_sec, 1),
                duration_s=round(e_sec - s_sec, 1),
                press_mean=round(float(np.mean(p_seg)), 4),
                press_max=round(float(np.max(p_seg)), 4),
                valve_mean=round(float(np.mean(v_seg)), 3),
                valve_max=round(float(np.max(v_seg)), 3),
                temp_start=round(float(t_seg[0]), 2),
                temp_end=round(float(t_seg[-1]), 2),
                temp_mean=round(float(np.mean(t_seg)), 2),
            )
        )
    return segments

def _polyline_points(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))

def build_validation_svg(
    sample_label: str,
    p_1s: np.ndarray,
    v_1s: np.ndarray,
    t_1s: np.ndarray,
    phases: List[PhaseSegment],
    batch_ok: int,
    batch_total: int,
) -> str:
    """Build 3x2 publication-grade SVG (1360x880) with full cycle on left and release zoom on right."""
    w, h = 1360, 880

    p0_start = phases[0].start_s
    t_exhaust_start = phases[6].start_s
    t_bump_start = phases[7].start_s
    t_vacuum_start = phases[8].start_s
    t_next_shape = phases[8].end_s

    left_tmin = min(-65.0, p0_start - 5.0)
    left_tmax = t_next_shape + 15.0
    lx0, lx1 = 76.0, 886.0
    lw = lx1 - lx0

    right_tmin = t_exhaust_start - 12.0
    right_tmax = t_next_shape + 12.0
    rx0, rx1 = 944.0, 1336.0
    rw = rx1 - rx0

    def map_lx(tv: float) -> float:
        return lx0 + (tv - left_tmin) / (left_tmax - left_tmin) * lw

    def map_rx(tv: float) -> float:
        return rx0 + (tv - right_tmin) / (right_tmax - right_tmin) * rw

    def map_y(val: float, y0: float, y1: float, ymin: float, ymax: float) -> float:
        clamped = max(ymin, min(ymax, val))
        return y1 - (clamped - ymin) / (ymax - ymin) * (y1 - y0)

    row_specs = [
        {
            "key": "P",
            "y0": 98.0,
            "y1": 318.0,
            "l_ymin": -0.8,
            "l_ymax": 18.2,
            "l_ticks": [0, 4, 8, 12, 16],
            "r_ymin": -0.05,
            "r_ymax": 0.42,
            "r_ticks": [0.0, 0.1, 0.2, 0.3, 0.4],
            "l_title": "Panel A1: Bladder Pressure Full Cycle (bar)",
            "r_title": "Panel A2: Release Tail & Bump Zoom (bar)",
            "y_label": "Pressure (bar)",
            "color": "#1f6aa5",
        },
        {
            "key": "V",
            "y0": 344.0,
            "y1": 544.0,
            "l_ymin": -5.0,
            "l_ymax": 86.0,
            "l_ticks": [0, 20, 40, 60, 80],
            "r_ymin": -5.0,
            "r_ymax": 86.0,
            "r_ticks": [0, 20, 40, 60, 80],
            "l_title": "Panel B1: Control Valve Opening (%)",
            "r_title": "Panel B2: Release & Unload Valve (%)",
            "y_label": "Valve (%)",
            "color": "#1b8a5a",
        },
        {
            "key": "T",
            "y0": 570.0,
            "y1": 782.0,
            "l_ymin": 50.0,
            "l_ymax": 116.0,
            "l_ticks": [55, 70, 85, 100, 115],
            "r_ymin": 50.0,
            "r_ymax": 116.0,
            "r_ticks": [55, 70, 85, 100, 115],
            "l_title": "Panel C1: Leaky-Bladder Temperature (deg C)",
            "r_title": "Panel C2: Release Temp Inflection (deg C)",
            "y_label": "Temp (deg C)",
            "color": "#c45a11",
        },
    ]

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: Georgia, "Times New Roman", serif; fill: #1e293b; }',
        "  .title { font-size: 17px; font-weight: bold; fill: #0f172a; }",
        "  .subtitle { font-size: 11.5px; fill: #475569; }",
        "  .panel-title { font-size: 12px; font-weight: bold; fill: #0f172a; }",
        "  .axis-label { font-size: 11.5px; fill: #334155; }",
        "  .tick-label { font-size: 10.5px; fill: #475569; }",
        "  .band-code { font-size: 10.5px; font-weight: bold; fill: #1e293b; }",
        "  .annot { font-size: 10px; fill: #1e293b; }",
        "  .annot-bold { font-size: 10px; font-weight: bold; fill: #0f172a; }",
        "  .summary-text { font-size: 10.5px; fill: #1e293b; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    rate_pct = 100.0 * batch_ok / max(1, batch_total)
    svg.append(
        '<text x="76" y="28" class="title">'
        "CU412 Dynamic 9-Phase Lifecycle Segmentation &amp; Release Boundary Validation"
        "</text>"
    )
    svg.append(
        f'<text x="76" y="47" class="subtitle">'
        f"Sample: {escape(sample_label)} | Aligned at t = 0 s (P crossing 2.0 bar) | "
        f"Batch monotonic 9-phase pass rate: {batch_ok}/{batch_total} ({rate_pct:.1f}%)"
        "</text>"
    )

    # Top phase header strip for Left column
    for idx_ph, ph in enumerate(phases):
        bx0 = map_lx(ph.start_s)
        bx1 = map_lx(ph.end_s)
        bw = max(1.0, bx1 - bx0)
        svg.append(
            f'<rect x="{bx0:.2f}" y="66" width="{bw:.2f}" height="22" '
            f'fill="{ph.fill}" stroke="#cbd5e1" stroke-width="0.8"/>'
        )
        cx = 0.5 * (bx0 + bx1)
        if ph.short_code == "B":
            # Narrow unload bump band: place label slightly above with leader line to prevent overlap
            svg.append(
                f'<line x1="{cx:.2f}" y1="66" x2="{cx:.2f}" y2="59" stroke="#9a3412" stroke-width="0.9"/>'
            )
            svg.append(
                f'<text x="{cx:.2f}" y="57" text-anchor="middle" class="band-code" fill="#9a3412">B</text>'
            )
        else:
            svg.append(
                f'<text x="{cx:.2f}" y="81" text-anchor="middle" class="band-code">{escape(ph.short_code)}</text>'
            )

        for row in row_specs:
            svg.append(
                f'<rect x="{bx0:.2f}" y="{row["y0"]:.2f}" width="{bw:.2f}" '
                f'height="{row["y1"] - row["y0"]:.2f}" fill="{ph.fill}" opacity="0.72"/>'
            )

    # Top phase header strip for Right column (zoomed release phases: P3B tail, P4A, B, P4B, Next P0)
    right_bands = [
        (right_tmin, t_exhaust_start, "#eef2ff", "P3B"),
        (t_exhaust_start, t_bump_start, "#fefce8", "P4A Exhaust"),
        (t_bump_start, t_vacuum_start, "#ffedd5", "Bump"),
        (t_vacuum_start, t_next_shape, "#ecfdf5", "P4B Vacuum"),
        (t_next_shape, right_tmax, "#f8fafc", "Next"),
    ]
    for rb0, rb1, rfill, rlbl in right_bands:
        rbx0 = max(rx0, map_rx(rb0))
        rbx1 = min(rx1, map_rx(rb1))
        rbw = max(1.0, rbx1 - rbx0)
        svg.append(
            f'<rect x="{rbx0:.2f}" y="66" width="{rbw:.2f}" height="22" '
            f'fill="{rfill}" stroke="#cbd5e1" stroke-width="0.8"/>'
        )
        rcx = 0.5 * (rbx0 + rbx1)
        if rlbl == "Bump":
            svg.append(
                f'<line x1="{rcx:.2f}" y1="66" x2="{rcx:.2f}" y2="59" stroke="#9a3412" stroke-width="0.9"/>'
            )
            svg.append(
                f'<text x="{rcx:.2f}" y="57" text-anchor="middle" class="band-code" fill="#9a3412">Bump</text>'
            )
        else:
            svg.append(
                f'<text x="{rcx:.2f}" y="81" text-anchor="middle" class="band-code">{escape(rlbl)}</text>'
            )
        for row in row_specs:
            svg.append(
                f'<rect x="{rbx0:.2f}" y="{row["y0"]:.2f}" width="{rbw:.2f}" '
                f'height="{row["y1"] - row["y0"]:.2f}" fill="{rfill}" opacity="0.72"/>'
            )

    # Left grid lines & phase dashed boundaries
    l_xticks = [-50, 0, 100, 200, 300, 400, 500, 600, 700]
    for xt in l_xticks:
        if left_tmin <= xt <= left_tmax:
            xp = map_lx(float(xt))
            for row in row_specs:
                svg.append(
                    f'<line x1="{xp:.2f}" y1="{row["y0"]:.2f}" x2="{xp:.2f}" y2="{row["y1"]:.2f}" '
                    'stroke="#e2e8f0" stroke-width="0.7"/>'
                )

    boundary_times = [phases[0].start_s] + [ph.end_s for ph in phases]
    for bt in boundary_times:
        xp = map_lx(bt)
        for row in row_specs:
            svg.append(
                f'<line x1="{xp:.2f}" y1="{row["y0"]:.2f}" x2="{xp:.2f}" y2="{row["y1"]:.2f}" '
                'stroke="#64748b" stroke-width="0.85" stroke-dasharray="3,3"/>'
            )

    # Right grid lines & release phase dashed boundaries
    r_start_tick = int(np.ceil(right_tmin / 10.0) * 10)
    r_xticks = list(range(r_start_tick, int(right_tmax) + 1, 10))
    for xt in r_xticks:
        xp = map_rx(float(xt))
        for row in row_specs:
            svg.append(
                f'<line x1="{xp:.2f}" y1="{row["y0"]:.2f}" x2="{xp:.2f}" y2="{row["y1"]:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.7"/>'
            )

    for bt in (t_exhaust_start, t_bump_start, t_vacuum_start, t_next_shape):
        xp = map_rx(bt)
        for row in row_specs:
            svg.append(
                f'<line x1="{xp:.2f}" y1="{row["y0"]:.2f}" x2="{xp:.2f}" y2="{row["y1"]:.2f}" '
                'stroke="#475569" stroke-width="1.0" stroke-dasharray="4,3"/>'
            )

    # Data slices for Left and Right columns
    l_mask = (T_GRID >= int(np.floor(left_tmin))) & (T_GRID <= int(np.ceil(left_tmax)))
    l_t = T_GRID[l_mask].astype(np.float64)
    l_xs = np.array([map_lx(float(t)) for t in l_t], dtype=np.float64)

    r_mask = (T_GRID >= int(np.floor(right_tmin))) & (T_GRID <= int(np.ceil(right_tmax)))
    r_t = T_GRID[r_mask].astype(np.float64)
    r_xs = np.array([map_rx(float(t)) for t in r_t], dtype=np.float64)

    series_map = {"P": p_1s, "V": v_1s, "T": t_1s}

    for row in row_specs:
        y0, y1 = float(row["y0"]), float(row["y1"])
        col = str(row["color"])
        arr_full = series_map[str(row["key"])]

        # Left Panel Y ticks and polyline
        lymin, lymax = float(row["l_ymin"]), float(row["l_ymax"])
        for yt in row["l_ticks"]:
            yp = map_y(float(yt), y0, y1, lymin, lymax)
            svg.append(
                f'<line x1="{lx0:.2f}" y1="{yp:.2f}" x2="{lx1:.2f}" y2="{yp:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.7"/>'
            )
            svg.append(
                f'<text x="{lx0 - 7:.2f}" y="{yp + 3.5:.2f}" text-anchor="end" class="tick-label">{yt}</text>'
            )

        l_ys = np.array([map_y(float(v), y0, y1, lymin, lymax) for v in arr_full[l_mask]], dtype=np.float64)
        svg.append(
            f'<polyline points="{_polyline_points(l_xs, l_ys)}" fill="none" '
            f'stroke="{col}" stroke-width="1.9" stroke-linejoin="round"/>'
        )
        svg.append(
            f'<rect x="{lx0:.2f}" y="{y0:.2f}" width="{lw:.2f}" height="{y1 - y0:.2f}" '
            'fill="none" stroke="#94a3b8" stroke-width="1.0"/>'
        )
        ymid = 0.5 * (y0 + y1)
        svg.append(
            f'<text x="22" y="{ymid:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 22 {ymid:.2f})" class="axis-label">{escape(str(row["y_label"]))}</text>'
        )
        svg.append(
            f'<rect x="{lx0 + 8:.2f}" y="{y0 + 6:.2f}" width="286" height="19" rx="2" '
            'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.6"/>'
        )
        svg.append(
            f'<text x="{lx0 + 14:.2f}" y="{y0 + 19:.2f}" class="panel-title">{escape(str(row["l_title"]))}</text>'
        )

        # Release Zoom highlight box on Left panels
        zx0 = map_lx(right_tmin)
        zx1 = map_lx(right_tmax)
        svg.append(
            f'<rect x="{zx0:.2f}" y="{y0 + 2:.2f}" width="{zx1 - zx0:.2f}" height="{y1 - y0 - 4:.2f}" '
            'fill="none" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,2"/>'
        )
        if row["key"] == "P":
            svg.append(
                f'<text x="{zx0 - 6:.2f}" y="{y0 + 18:.2f}" text-anchor="end" class="annot-bold" fill="#475569">'
                "Release Zoom -&gt;</text>"
            )

        # Right Panel Y ticks and polyline
        rymin, rymax = float(row["r_ymin"]), float(row["r_ymax"])
        for yt in row["r_ticks"]:
            yp = map_y(float(yt), y0, y1, rymin, rymax)
            svg.append(
                f'<line x1="{rx0:.2f}" y1="{yp:.2f}" x2="{rx1:.2f}" y2="{yp:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.7"/>'
            )
            lbl_str = f"{yt:.1f}" if isinstance(yt, float) else str(yt)
            svg.append(
                f'<text x="{rx0 - 6:.2f}" y="{yp + 3.5:.2f}" text-anchor="end" class="tick-label">{lbl_str}</text>'
            )

        r_ys = np.array([map_y(float(v), y0, y1, rymin, rymax) for v in arr_full[r_mask]], dtype=np.float64)
        svg.append(
            f'<polyline points="{_polyline_points(r_xs, r_ys)}" fill="none" '
            f'stroke="{col}" stroke-width="2.1" stroke-linejoin="round"/>'
        )
        svg.append(
            f'<rect x="{rx0:.2f}" y="{y0:.2f}" width="{rw:.2f}" height="{y1 - y0:.2f}" '
            'fill="none" stroke="#94a3b8" stroke-width="1.0"/>'
        )
        svg.append(
            f'<rect x="{rx0 + 8:.2f}" y="{y0 + 6:.2f}" width="268" height="19" rx="2" '
            'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.6"/>'
        )
        svg.append(
            f'<text x="{rx0 + 14:.2f}" y="{y0 + 19:.2f}" class="panel-title">{escape(str(row["r_title"]))}</text>'
        )

    # Right Panel A2 specific annotations (bump peak + flat 0.000 bar vacuum)
    rA = row_specs[0]
    y0A, y1A, ryminA, rymaxA = float(rA["y0"]), float(rA["y1"]), float(rA["r_ymin"]), float(rA["r_ymax"])
    bump_phase = phases[7]
    vac_phase = phases[8]
    bump_pk_bar = bump_phase.press_max
    # Find exact second of bump peak within Bump_Unload
    b_idx0 = int(round(bump_phase.start_s)) - GRID_MIN
    b_idx1 = int(round(bump_phase.end_s)) - GRID_MIN
    pk_sec = float(T_GRID[b_idx0 + int(np.argmax(p_1s[b_idx0 : b_idx1 + 1]))])
    bx_pt = map_rx(pk_sec)
    by_pt = map_y(bump_pk_bar, y0A, y1A, ryminA, rymaxA)
    svg.append(f'<circle cx="{bx_pt:.2f}" cy="{by_pt:.2f}" r="3.4" fill="#1f6aa5"/>')
    svg.append(
        f'<line x1="{bx_pt:.2f}" y1="{by_pt:.2f}" x2="{bx_pt - 16:.2f}" y2="{by_pt - 28:.2f}" '
        'stroke="#334155" stroke-width="0.95"/>'
    )
    svg.append(
        f'<text x="{bx_pt - 18:.2f}" y="{by_pt - 31:.2f}" text-anchor="end" class="annot-bold">'
        f"Unload bump peak {bump_pk_bar:.2f} bar</text>"
    )

    vx_flat = map_rx(0.5 * (vac_phase.start_s + vac_phase.end_s))
    vy_flat = map_y(0.0, y0A, y1A, ryminA, rymaxA)
    svg.append(
        f'<line x1="{vx_flat:.2f}" y1="{vy_flat:.2f}" x2="{vx_flat:.2f}" y2="{vy_flat - 34:.2f}" '
        'stroke="#334155" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{vx_flat:.2f}" y="{vy_flat - 37:.2f}" text-anchor="middle" class="annot">'
        "Flat 0.000 bar vacuum</text>"
    )

    # Right Panel B2 annotations
    rB = row_specs[1]
    y0B, y1B, ryminB, rymaxB = float(rB["y0"]), float(rB["y1"]), float(rB["r_ymin"]), float(rB["r_ymax"])
    ex_x = map_rx(t_exhaust_start)
    ex_y = map_y(0.0, y0B, y1B, ryminB, rymaxB)
    svg.append(
        f'<line x1="{ex_x:.2f}" y1="{ex_y:.2f}" x2="{ex_x + 12:.2f}" y2="{ex_y - 44:.2f}" '
        'stroke="#334155" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{ex_x + 15:.2f}" y="{ex_y - 46:.2f}" class="annot">'
        "Valve -&gt; 0% (Exhaust)</text>"
    )

    bp_x = map_rx(t_bump_start)
    bp_v = bump_phase.valve_max
    bp_y = map_y(bp_v, y0B, y1B, ryminB, rymaxB)
    svg.append(
        f'<line x1="{bp_x:.2f}" y1="{bp_y:.2f}" x2="{bp_x - 10:.2f}" y2="{bp_y - 26:.2f}" '
        'stroke="#334155" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{bp_x - 12:.2f}" y="{bp_y - 29:.2f}" text-anchor="end" class="annot-bold">'
        f"Unload assist pulse ({bp_v:.0f}%)</text>"
    )

    vc_x = map_rx(0.5 * (vac_phase.start_s + vac_phase.end_s))
    vc_y = map_y(0.0, y0B, y1B, ryminB, rymaxB)
    svg.append(
        f'<text x="{vc_x:.2f}" y="{vc_y - 12:.2f}" text-anchor="middle" class="annot">'
        "Valve = 0% (Vacuum)</text>"
    )

    ns_x = map_rx(t_next_shape + 1.0)
    ns_y = map_y(75.0, y0B, y1B, ryminB, rymaxB)
    svg.append(
        f'<line x1="{ns_x:.2f}" y1="{ns_y:.2f}" x2="{ns_x - 16:.2f}" y2="{ns_y + 20:.2f}" '
        'stroke="#334155" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{ns_x - 19:.2f}" y="{ns_y + 23:.2f}" text-anchor="end" class="annot">'
        "Next tire 75% shaping</text>"
    )

    # Right Panel C2 annotations
    rC = row_specs[2]
    y0C, y1C, ryminC, rymaxC = float(rC["y0"]), float(rC["y1"]), float(rC["r_ymin"]), float(rC["r_ymax"])
    exh_ph = phases[6]
    tx_exh = map_rx(0.5 * (exh_ph.start_s + exh_ph.end_s))
    ty_exh = map_y(exh_ph.temp_mean, y0C, y1C, ryminC, rymaxC)
    svg.append(
        f'<text x="{tx_exh:.2f}" y="{ty_exh - 14:.2f}" text-anchor="middle" class="annot">'
        f"Exhaust flat ({exh_ph.temp_mean:.1f} C)</text>"
    )

    tx_vac = map_rx(t_vacuum_start)
    ty_vac = map_y(vac_phase.temp_start, y0C, y1C, ryminC, rymaxC)
    svg.append(f'<circle cx="{tx_vac:.2f}" cy="{ty_vac:.2f}" r="3.4" fill="#c45a11"/>')
    svg.append(
        f'<line x1="{tx_vac:.2f}" y1="{ty_vac:.2f}" x2="{tx_vac - 10:.2f}" y2="{ty_vac - 66:.2f}" '
        'stroke="#334155" stroke-width="0.95"/>'
    )
    svg.append(
        f'<text x="{rx1 - 8:.2f}" y="{ty_vac - 70:.2f}" text-anchor="end" class="annot-bold">'
        f"P4B Vacuum sharp rise ({vac_phase.temp_start:.1f} -&gt; {vac_phase.temp_end:.1f} C)</text>"
    )

    # X-axis ticks and titles for both columns
    y_bot = float(row_specs[2]["y1"])
    for xt in l_xticks:
        if left_tmin <= xt <= left_tmax:
            xp = map_lx(float(xt))
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y_bot:.2f}" x2="{xp:.2f}" y2="{y_bot + 4:.2f}" '
                'stroke="#475569" stroke-width="1.0"/>'
            )
            svg.append(
                f'<text x="{xp:.2f}" y="{y_bot + 16:.2f}" text-anchor="middle" class="tick-label">{xt}</text>'
            )
    svg.append(
        f'<text x="{0.5 * (lx0 + lx1):.2f}" y="{y_bot + 31:.2f}" text-anchor="middle" class="axis-label">'
        "Time Since 2.0 bar Crossing t (s) — Full Lifecycle"
        "</text>"
    )

    for xt in r_xticks:
        xp = map_rx(float(xt))
        svg.append(
            f'<line x1="{xp:.2f}" y1="{y_bot:.2f}" x2="{xp:.2f}" y2="{y_bot + 4:.2f}" '
            'stroke="#475569" stroke-width="1.0"/>'
        )
        svg.append(
            f'<text x="{xp:.2f}" y="{y_bot + 16:.2f}" text-anchor="middle" class="tick-label">{xt}</text>'
        )
    svg.append(
        f'<text x="{0.5 * (rx0 + rx1):.2f}" y="{y_bot + 31:.2f}" text-anchor="middle" class="axis-label">'
        "Release Zoom t (s)"
        "</text>"
    )

    # Bottom clean 2-row phase summary box
    box_x0, box_y0, box_w, box_h = 76.0, 822.0, 1260.0, 46.0
    svg.append(
        f'<rect x="{box_x0:.2f}" y="{box_y0:.2f}" width="{box_w:.2f}" height="{box_h:.2f}" rx="3" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/>'
    )

    short_names = {
        "P0_Shaping": "Shaping",
        "P1_Pressurize": "Pressurize",
        "P2A_HighP_Cool": "High-P Cool",
        "P2B_HighP_Steady": "High-P Hold",
        "P3A_RampDown": "Ramp-Down",
        "P3B_MidP_Hold": "Mid-P Hold",
        "P4A_Exhaust": "Exhaust",
        "Bump_Unload": "Unload Bump",
        "P4B_Vacuum": "Vacuum",
    }
    row1_items = [
        f"{ph.short_code} {short_names.get(ph.code, ph.name)}: {ph.start_s:.0f}..{ph.end_s:.0f}s ({ph.duration_s:.0f}s)"
        for ph in phases[:5]
    ]
    row2_items = [
        f"{ph.short_code} {short_names.get(ph.code, ph.name)}: {ph.start_s:.0f}..{ph.end_s:.0f}s ({ph.duration_s:.0f}s)"
        for ph in phases[5:]
    ]

    for idx_i, txt in enumerate(row1_items):
        tx = box_x0 + 16.0 + idx_i * 248.0
        svg.append(f'<text x="{tx:.2f}" y="{box_y0 + 17.5:.2f}" class="summary-text">{escape(txt)}</text>')

    for idx_i, txt in enumerate(row2_items):
        tx = box_x0 + 16.0 + idx_i * 310.0
        svg.append(f'<text x="{tx:.2f}" y="{box_y0 + 36.5:.2f}" class="summary-text">{escape(txt)}</text>')

    svg.append("</svg>")
    return "\n".join(svg)

def select_typical_cycle(
    complete_cycles: Sequence[base.CompleteCycle],
    release_cycles: Sequence[base.CompleteCycle],
    p_t: np.ndarray,
    p_v: np.ndarray,
    v_t: np.ndarray,
    v_v: np.ndarray,
    t_t: np.ndarray,
    t_v: np.ndarray,
) -> Tuple[base.CompleteCycle, np.ndarray, np.ndarray, np.ndarray, List[PhaseSegment]]:
    """Select a standard hot-state 2026-12-01 cycle near median ~652s with a clear ~0.16 bar unload bump."""
    durations = np.array([c.t_cure_end - c.t_cure_start for c in complete_cycles], dtype=np.float64)
    med_dur = float(np.median(durations))
    LOGGER.info("Complete cycles median duration = %.2f s.", med_dur)

    best_score = float("inf")
    best_bundle: Optional[Tuple[base.CompleteCycle, np.ndarray, np.ndarray, np.ndarray, List[PhaseSegment]]] = None

    for idx_c, cyc in enumerate(release_cycles):
        # Require continuous hot-state operation (short gap from previous cycle)
        if cyc.cycle_idx > 0:
            prev_c = complete_cycles[cyc.cycle_idx - 1]
            if (cyc.t_cure_start - prev_c.t_cure_end) > 300.0:
                continue

        dur = cyc.t_cure_end - cyc.t_cure_start
        if not (645.0 <= dur <= 662.0):
            continue

        p_1s = zoh_resample_single(cyc.t_cure_start, p_t, p_v)
        v_1s = zoh_resample_single(cyc.t_cure_start, v_t, v_v)
        t_1s = zoh_resample_single(cyc.t_cure_start, t_t, t_v)

        t_exh_rel = cyc.t_rel_0 - cyc.t_cure_start
        phases = segment_nine_phases(p_1s, v_1s, t_1s, t_exh_rel)
        if phases is None:
            continue

        bump_pk = phases[7].press_max
        if not (0.10 <= bump_pk <= 0.26):
            continue

        is_dec01 = 1 if cyc.start_dt_str.startswith("2026-12-01") else 0
        # Prefer 2026-12-01, duration close to 652s, and unload bump peak close to 0.16 bar
        score = (0.0 if is_dec01 else 100.0) + abs(dur - 652.2) + 25.0 * abs(bump_pk - 0.16)
        if score < best_score:
            best_score = score
            best_bundle = (cyc, p_1s, v_1s, t_1s, phases)

    if best_bundle is None:
        raise RuntimeError("Failed to find a valid typical cycle matching all physical phase criteria.")
    return best_bundle

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    LOGGER.info("Starting CU412 dynamic 9-phase single-tire validation pipeline.")

    channels = base.load_raw_channels(base.RAW_DIR)
    df_p = channels[base.TAG_PRESSURE]
    df_v = channels[base.TAG_VALVE]
    df_t = channels[base.TAG_TEMP]
    df_bc = channels[base.TAG_BARCODE]

    complete_cycles, release_cycles = base.segment_complete_cycles(df_p, df_v, df_bc)

    p_t = df_p["t_sec"].to_numpy(dtype=np.float64)
    p_v = df_p["val"].to_numpy(dtype=np.float64)
    v_t = df_v["t_sec"].to_numpy(dtype=np.float64)
    v_v = df_v["val"].to_numpy(dtype=np.float64)
    t_t = df_t["t_sec"].to_numpy(dtype=np.float64)
    t_v = df_t["val"].to_numpy(dtype=np.float64)

    batch_total = len(release_cycles)
    batch_ok = 0
    for cyc in release_cycles:
        p_1s = zoh_resample_single(cyc.t_cure_start, p_t, p_v)
        v_1s = zoh_resample_single(cyc.t_cure_start, v_t, v_v)
        t_1s = zoh_resample_single(cyc.t_cure_start, t_t, t_v)
        phases_i = segment_nine_phases(p_1s, v_1s, t_1s, cyc.t_rel_0 - cyc.t_cure_start)
        if phases_i is not None and len(phases_i) == 9:
            mono = all(phases_i[j].start_s < phases_i[j].end_s for j in range(9)) and all(
                abs(phases_i[j].end_s - phases_i[j + 1].start_s) <= 1.0 for j in range(8)
            )
            if mono:
                batch_ok += 1

    batch_rate = round(batch_ok / max(1, batch_total), 4)
    LOGGER.info("Batch 9-phase dynamic segmentation pass: %d / %d (%.2f%%)", batch_ok, batch_total, batch_rate * 100.0)

    sel_cyc, sel_p, sel_v, sel_t, sel_phases = select_typical_cycle(
        complete_cycles, release_cycles, p_t, p_v, v_t, v_v, t_t, t_v
    )
    dt_start = datetime.fromtimestamp(sel_cyc.t_cure_start)
    sample_label = f"Typical Normal Tire ({dt_start.strftime('%Y-%m-%d %H:%M')})"
    LOGGER.info("Selected %s (cure duration = %.1f s).", sample_label, sel_cyc.t_cure_end - sel_cyc.t_cure_start)

    out_payload = {
        "selected_cycle_start": sample_label,
        "batch_total": batch_total,
        "batch_success_count": batch_ok,
        "batch_success_rate": batch_rate,
        "phases": [
            {
                "code": ph.code,
                "name": ph.name,
                "start_s": ph.start_s,
                "end_s": ph.end_s,
                "duration_s": ph.duration_s,
                "press_mean": ph.press_mean,
                "press_max": ph.press_max,
                "valve_mean": ph.valve_mean,
                "valve_max": ph.valve_max,
                "temp_start": ph.temp_start,
                "temp_end": ph.temp_end,
                "temp_mean": ph.temp_mean,
            }
            for ph in sel_phases
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved 9-phase verification JSON to %s", OUT_JSON)

    svg_text = build_validation_svg(
        sample_label=sample_label,
        p_1s=sel_p,
        v_1s=sel_v,
        t_1s=sel_t,
        phases=sel_phases,
        batch_ok=batch_ok,
        batch_total=batch_total,
    )
    px_w, px_h = base.render_svg_to_png(svg_text, OUT_FIG, dpi=180)
    LOGGER.info("Rendered 3x2 validation figure to %s (%dx%d px).", OUT_FIG, px_w, px_h)

if __name__ == "__main__":
    main()