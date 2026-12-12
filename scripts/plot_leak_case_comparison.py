"""Generate Fig 8: Confirmed bladder leak case vs. Post-12/04 normal baseline comparison.

Calls formal modules in `src/capsule_leak_pred/data/` to:
1. Load raw Historian channels (`load_raw_channels`) and segmentation config (`load_segmentation_config`).
2. Detect complete barcode-bound curing cycles (`detect_complete_cycles`).
3. Resample each cycle via Zero-Order Hold (`zoh_resample_single`) and segment into 9 physical
   phases (`segment_cycle_phases`).
4. Isolate the confirmed bladder leak cycle nearest to 2026-12-07 01:45, its 3 immediately
   preceding cycles (t-3, t-2, t-1), and the Post-12/04 steady-state normal baseline
   (t_start >= 2026-12-04 12:38, duration <= 680s, has_next_tire=True, excluding the leak cycle).
5. Output publication-grade 4-row comparison figure (SVG 1440x1040 -> 3600x2600 PNG at 180 dpi)
   and phase-by-phase quantitative deviation JSON.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.data import (  # noqa: E402
    PHASE_METADATA,
    TAG_PRESSURE,
    TAG_TEMP,
    TAG_VALVE,
    CompleteCycle,
    CycleSegmentationResult,
    build_dynamic_grid,
    detect_complete_cycles,
    load_raw_channels,
    load_segmentation_config,
    segment_cycle_phases,
    zoh_resample_single,
)

LOGGER = logging.getLogger("plot_leak_case_comparison")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CFG_PATH = PROJECT_ROOT / "configs" / "segmentation.yaml"
OUT_FIG = (
    PROJECT_ROOT
    / "reports"
    / "cu412_eda_v1"
    / "figures"
    / "cu412_eda_v1_fig8_leak_case_comparison.png"
)
OUT_JSON = PROJECT_ROOT / "data" / "interim" / "cu412_leak_vs_normal_diff.json"

TARGET_LEAK_DT = datetime(2026, 12, 7, 1, 45, 0)
POST1204_CUTOFF_DT = datetime(2026, 12, 4, 12, 38, 0)
MAX_NORMAL_DURATION_SEC = 680.0

FULL_T_MIN = -55
FULL_T_MAX = 745
FULL_GRID = np.arange(FULL_T_MIN, FULL_T_MAX + 1, dtype=np.int32)

ZOOM_T_MIN = -15
ZOOM_T_MAX = 100
ZOOM_GRID = np.arange(ZOOM_T_MIN, ZOOM_T_MAX + 1, dtype=np.int32)

PHASE_FILLS: Dict[str, str] = {
    "P0_Shaping": "#f8fafc",
    "P1_Pressurize": "#eff6ff",
    "P2A_HighP_Cool": "#f1f5f9",
    "P2B_HighP_Steady": "#e0f2fe",
    "P3A_RampDown": "#f8fafc",
    "P3B_MidP_Hold": "#eef2ff",
    "P4A_Exhaust": "#fefce8",
    "Bump_Unload": "#ffedd5",
    "P4B_Vacuum": "#ecfdf5",
}

TABLE_PHASE_LABELS: Tuple[str, ...] = (
    "P0",
    "P1",
    "P2A",
    "P2B",
    "P3A",
    "P3B",
    "P4A Exhaust",
    "Bump",
    "P4B Vacuum",
)

@dataclass
class SegmentedCycleRecord:
    """Bundled cycle metadata, 9-phase segmentation, and aligned 1-second arrays."""

    cycle: CompleteCycle
    seg: CycleSegmentationResult
    p_full: np.ndarray
    v_full: np.ndarray
    t_full: np.ndarray
    p_zoom: np.ndarray
    v_zoom: np.ndarray
    t_zoom: np.ndarray
    t_exhaust_rel: float
    exhaust_decay_to_zero_s: float
    p4a_temp_rise_c: float
    p4a_temp_peak_c: float

def _compute_stats(leak_val: float, baseline_vals: np.ndarray) -> Dict[str, float]:
    """Compute leak vs. baseline median, IQR, std, delta, and z-score."""
    med = float(np.median(baseline_vals))
    q25 = float(np.percentile(baseline_vals, 25.0))
    q75 = float(np.percentile(baseline_vals, 75.0))
    iqr = q75 - q25
    std = float(np.std(baseline_vals, ddof=1)) if len(baseline_vals) > 1 else 0.0
    delta = float(leak_val - med)
    z_score = float(delta / std) if std > 1e-9 else 0.0
    return {
        "leak_val": round(float(leak_val), 4),
        "normal_median": round(med, 4),
        "normal_iqr": round(iqr, 4),
        "normal_std": round(std, 4),
        "delta": round(delta, 4),
        "z_score": round(z_score, 3),
    }

def _extract_cycle_record(
    cycle: CompleteCycle,
    p_t: np.ndarray,
    p_v: np.ndarray,
    v_t: np.ndarray,
    v_v: np.ndarray,
    temp_t: np.ndarray,
    temp_v: np.ndarray,
    cfg: Dict[str, Any],
) -> Optional[SegmentedCycleRecord]:
    """Resample and segment one cycle; return None if segmentation fails."""
    dyn_grid = build_dynamic_grid(cycle.cycle_duration_sec, cfg)
    p_dyn = zoh_resample_single(cycle.t_cure_start, p_t, p_v, dyn_grid)
    v_dyn = zoh_resample_single(cycle.t_cure_start, v_t, v_v, dyn_grid)
    t_dyn = zoh_resample_single(cycle.t_cure_start, temp_t, temp_v, dyn_grid)

    seg = segment_cycle_phases(
        p_1s=p_dyn,
        v_1s=v_dyn,
        t_1s=t_dyn,
        grid=dyn_grid,
        cycle_dur_s=cycle.cycle_duration_sec,
        has_next_tire=cycle.has_next_tire,
        cfg=cfg,
    )
    if seg is None:
        return None

    pmap = seg.phase_map()
    p4a = pmap["P4A_Exhaust"]
    t_exh_rel = float(p4a.start_s)
    t_exh_abs = cycle.t_cure_start + t_exh_rel

    # Full-lifecycle grid aligned to t_cure_start
    p_full = zoh_resample_single(cycle.t_cure_start, p_t, p_v, FULL_GRID)
    v_full = zoh_resample_single(cycle.t_cure_start, v_t, v_v, FULL_GRID)
    t_full = zoh_resample_single(cycle.t_cure_start, temp_t, temp_v, FULL_GRID)

    # Release-phase zoom grid aligned to t_exhaust_start
    p_zoom = zoh_resample_single(t_exh_abs, p_t, p_v, ZOOM_GRID)
    v_zoom = zoh_resample_single(t_exh_abs, v_t, v_v, ZOOM_GRID)
    t_zoom = zoh_resample_single(t_exh_abs, temp_t, temp_v, ZOOM_GRID)

    # Exhaust decay time from t_exhaust_start until p <= zero_floor_ratio * p_high
    zero_floor_ratio = float(cfg["phases"]["p4a_exhaust"]["zero_floor_ratio"])
    p_zero_thresh = zero_floor_ratio * seg.p_high
    zero_idx_in_zoom = int(-ZOOM_T_MIN)
    p_after_exh = p_zoom[zero_idx_in_zoom:]
    hits = np.where(p_after_exh <= p_zero_thresh)[0]
    decay_s = float(hits[0]) if len(hits) > 0 else float(p4a.duration_s)

    # P4A exhaust temperature rise & peak
    g_min = int(dyn_grid[0])
    i0 = int(np.clip(int(round(p4a.start_s)) - g_min, 0, len(dyn_grid) - 1))
    i1 = int(np.clip(int(round(p4a.end_s)) - g_min, i0 + 1, len(dyn_grid)))
    t_p4a = t_dyn[i0:i1]
    p4a_peak = float(np.max(t_p4a))
    p4a_rise = float(p4a_peak - float(t_p4a[0]))

    return SegmentedCycleRecord(
        cycle=cycle,
        seg=seg,
        p_full=p_full,
        v_full=v_full,
        t_full=t_full,
        p_zoom=p_zoom,
        v_zoom=v_zoom,
        t_zoom=t_zoom,
        t_exhaust_rel=t_exh_rel,
        exhaust_decay_to_zero_s=decay_s,
        p4a_temp_rise_c=p4a_rise,
        p4a_temp_peak_c=p4a_peak,
    )

def _polyline(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))

def _band_polygon(xs: np.ndarray, y_hi: np.ndarray, y_lo: np.ndarray) -> str:
    top = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, y_hi))
    bot = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs[::-1], y_lo[::-1]))
    return f"{top} {bot}"

def _build_svg(
    leak_rec: SegmentedCycleRecord,
    prec_recs: List[Tuple[str, SegmentedCycleRecord]],
    normal_recs: List[SegmentedCycleRecord],
    summary: Dict[str, Any],
) -> str:
    """Render 4-row academic comparison figure (1440x1040 SVG) with zero text overlap."""
    w, h = 1440, 1040
    n_norm = len(normal_recs)

    # Precompute Post-12/04 normal percentile envelopes
    def _percentiles(arr_list: List[np.ndarray]) -> Dict[str, np.ndarray]:
        mat = np.vstack(arr_list)
        return {
            "p02": np.percentile(mat, 2.0, axis=0),
            "p10": np.percentile(mat, 10.0, axis=0),
            "p50": np.percentile(mat, 50.0, axis=0),
            "p90": np.percentile(mat, 90.0, axis=0),
            "p98": np.percentile(mat, 98.0, axis=0),
        }

    p_full_env = _percentiles([r.p_full for r in normal_recs])
    v_full_env = _percentiles([r.v_full for r in normal_recs])
    t_full_env = _percentiles([r.t_full for r in normal_recs])

    p_zoom_env = _percentiles([r.p_zoom for r in normal_recs])
    v_zoom_env = _percentiles([r.v_zoom for r in normal_recs])
    t_zoom_env = _percentiles([r.t_zoom for r in normal_recs])

    prec_map = {label: rec for label, rec in prec_recs}
    rec_t1 = prec_map["t-1"]
    rec_t2 = prec_map["t-2"]

    # Layout coordinates
    lx0, lx1 = 68.0, 940.0
    rx0, rx1 = 1012.0, 1412.0
    row_boxes: List[Tuple[float, float]] = [
        (88.0, 282.0),   # Row 1: Pressure
        (332.0, 526.0),  # Row 2: Valve
        (576.0, 770.0),  # Row 3: Temp
    ]

    def map_x_left(t_val: np.ndarray | float) -> np.ndarray | float:
        return lx0 + (t_val - FULL_T_MIN) / (FULL_T_MAX - FULL_T_MIN) * (lx1 - lx0)

    def map_x_right(t_val: np.ndarray | float) -> np.ndarray | float:
        return rx0 + (t_val - ZOOM_T_MIN) / (ZOOM_T_MAX - ZOOM_T_MIN) * (rx1 - rx0)

    def map_y(val: np.ndarray | float, y0: float, y1: float, vmin: float, vmax: float) -> np.ndarray | float:
        clipped = np.clip(val, vmin, vmax)
        return y1 - (clipped - vmin) / (vmax - vmin) * (y1 - y0)

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: Georgia, "Times New Roman", serif; fill: #1e293b; }',
        "  .title { font-size: 17px; font-weight: bold; fill: #0f172a; }",
        "  .subtitle { font-size: 11px; fill: #475569; }",
        "  .panel-title { font-size: 11.5px; font-weight: bold; fill: #0f172a; }",
        "  .axis-label { font-size: 10.5px; fill: #334155; }",
        "  .tick-label { font-size: 9.5px; fill: #475569; }",
        "  .phase-code { font-size: 9px; font-weight: bold; fill: #334155; }",
        "  .annot { font-size: 9.5px; fill: #0f172a; }",
        "  .annot-red { font-size: 9.5px; font-weight: bold; fill: #991b1b; }",
        "  .legend-text { font-size: 10px; fill: #1e293b; }",
        "  .tbl-hdr { font-size: 10px; font-weight: bold; fill: #0f172a; }",
        "  .tbl-val { font-size: 10px; font-weight: bold; fill: #0f172a; }",
        "  .tbl-val-sig { font-size: 10px; font-weight: bold; fill: #991b1b; }",
        "  .tbl-z { font-size: 9px; fill: #475569; }",
        "  .tbl-z-sig { font-size: 9px; font-weight: bold; fill: #991b1b; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" />',
    ]

    # Header
    svg.append(
        '<text x="40" y="27" class="title">'
        "CU412 Confirmed Bladder Leak Case vs. Post-12/04 Normal Baseline"
        "</text>"
    )
    svg.append(
        f'<text x="40" y="45" class="subtitle">'
        f"Leak Cycle ({escape(leak_rec.cycle.start_dt_str)}) vs. Post-12/04 Steady-State Normal Baseline "
        f"(N={n_norm}, dur &lt;= 680 s, post-PLC change) and Preceding Cycles (t-1, t-2)"
        f"</text>"
    )

    # Top-right compact legend
    leg_y = 26.0
    leg_items = [
        (715.0, "#b22222", "2.2", "", "Confirmed Leak Case"),
        (880.0, "#1f6aa5", "1.8", "", "Normal Median (P10-P90 / P02-P98)"),
        (1145.0, "#6b21a8", "1.4", "5,3", "t-1 Preceding"),
        (1285.0, "#475569", "1.3", "2,3", "t-2 (Temp)"),
    ]
    for lx, col, sw, dash, label in leg_items:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(
            f'<line x1="{lx:.1f}" y1="{leg_y - 3:.1f}" x2="{lx + 20:.1f}" y2="{leg_y - 3:.1f}" '
            f'stroke="{col}" stroke-width="{sw}"{dash_attr} />'
        )
        svg.append(
            f'<text x="{lx + 25:.1f}" y="{leg_y:.1f}" class="legend-text">{escape(label)}</text>'
        )

    # Phase boundaries for background bands (from leak cycle)
    leak_pmap = leak_rec.seg.phase_map()
    t_exh_leak = leak_rec.t_exhaust_rel
    zoom_phases = [
        ("P3B_MidP_Hold", "P3B", ZOOM_T_MIN, 0.0),
        (
            "P4A_Exhaust",
            "P4A Exhaust",
            0.0,
            leak_pmap["P4A_Exhaust"].end_s - t_exh_leak,
        ),
        (
            "Bump_Unload",
            "Bump",
            leak_pmap["Bump_Unload"].start_s - t_exh_leak,
            leak_pmap["Bump_Unload"].end_s - t_exh_leak,
        ),
        (
            "P4B_Vacuum",
            "P4B Vacuum",
            leak_pmap["P4B_Vacuum"].start_s - t_exh_leak,
            float(ZOOM_T_MAX),
        ),
    ]

    xs_left = map_x_left(FULL_GRID.astype(np.float64))
    xs_right = map_x_right(ZOOM_GRID.astype(np.float64))

    # Determine valve right-panel y-max cleanly
    v_zoom_max = max(
        float(np.max(leak_rec.v_zoom)),
        float(np.max(v_zoom_env["p98"])),
        float(np.max(rec_t1.v_zoom)),
        18.0,
    )
    v_zoom_ymax = float(np.ceil(v_zoom_max / 5.0) * 5.0)
    v_zoom_ticks = list(np.linspace(0.0, v_zoom_ymax, 5))

    row_specs = [
        {
            "idx": 0,
            "left_title": "Row 1A: PressureInBladder (bar) - Full Lifecycle [-55 s, +745 s]",
            "right_title": "Row 1B: Release Zoom (bar) - Exhaust, Bump & Vacuum",
            "y_label": "Pressure (bar)",
            "l_ylim": (-0.5, 22.0),
            "l_yticks": [0.0, 5.0, 10.0, 15.0, 20.0],
            "r_ylim": (-0.03, 0.45),
            "r_yticks": [0.0, 0.1, 0.2, 0.3, 0.4],
            "l_env": p_full_env,
            "r_env": p_zoom_env,
            "l_leak": leak_rec.p_full,
            "r_leak": leak_rec.p_zoom,
            "l_t1": rec_t1.p_full,
            "r_t1": rec_t1.p_zoom,
            "l_t2": None,
            "r_t2": None,
            "band_outer": "#dbeafe",
            "band_inner": "#93c5fd",
            "med_col": "#1f6aa5",
            "t1_col": "#475569",
        },
        {
            "idx": 1,
            "left_title": "Row 2A: ControlValveOpen (%) - Full Lifecycle [-55 s, +745 s]",
            "right_title": "Row 2B: Release Zoom (%) - Unload Pulse & Vacuum",
            "y_label": "Valve Open (%)",
            "l_ylim": (-3.0, 105.0),
            "l_yticks": [0.0, 25.0, 50.0, 75.0, 100.0],
            "r_ylim": (-0.8, v_zoom_ymax),
            "r_yticks": v_zoom_ticks,
            "l_env": v_full_env,
            "r_env": v_zoom_env,
            "l_leak": leak_rec.v_full,
            "r_leak": leak_rec.v_zoom,
            "l_t1": rec_t1.v_full,
            "r_t1": rec_t1.v_zoom,
            "l_t2": None,
            "r_t2": None,
            "band_outer": "#d1fae5",
            "band_inner": "#6ee7b7",
            "med_col": "#1b8a5a",
            "t1_col": "#475569",
        },
        {
            "idx": 2,
            "left_title": "Row 3A: TemperatureLeakyBladder (deg C) - Full Lifecycle [-55 s, +745 s]",
            "right_title": "Row 3B: Release Zoom (deg C) - Exhaust Thermal Spike",
            "y_label": "Temp (deg C)",
            "l_ylim": (46.0, 128.0),
            "l_yticks": [50.0, 70.0, 90.0, 110.0, 125.0],
            "r_ylim": (46.0, 128.0),
            "r_yticks": [50.0, 70.0, 90.0, 110.0, 125.0],
            "l_env": t_full_env,
            "r_env": t_zoom_env,
            "l_leak": leak_rec.t_full,
            "r_leak": leak_rec.t_zoom,
            "l_t1": rec_t1.t_full,
            "r_t1": rec_t1.t_zoom,
            "l_t2": rec_t2.t_full,
            "r_t2": rec_t2.t_zoom,
            "band_outer": "#ffedd5",
            "band_inner": "#fdba74",
            "med_col": "#c45a11",
            "t1_col": "#6b21a8",
        },
    ]

    l_xticks = [-50, 0, 100, 200, 300, 400, 500, 600, 700]
    r_xticks = [-15, 0, 20, 40, 60, 80, 100]

    for spec in row_specs:
        r_idx = spec["idx"]
        y0, y1 = row_boxes[r_idx]
        ly_min, ly_max = spec["l_ylim"]
        ry_min, ry_max = spec["r_ylim"]

        # Panel titles
        svg.append(
            f'<text x="{lx0:.1f}" y="{y0 - 8:.1f}" class="panel-title">{escape(spec["left_title"])}</text>'
        )
        svg.append(
            f'<text x="{rx0:.1f}" y="{y0 - 8:.1f}" class="panel-title">{escape(spec["right_title"])}</text>'
        )

        # ---- LEFT PANEL ----
        svg.append(
            f'<rect x="{lx0:.1f}" y="{y0:.1f}" width="{lx1 - lx0:.1f}" height="{y1 - y0:.1f}" '
            f'fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />'
        )
        # 9-phase background bands
        for seg in leak_rec.seg.phases:
            s_c = max(float(FULL_T_MIN), seg.start_s)
            e_c = min(float(FULL_T_MAX), seg.end_s)
            if e_c <= s_c:
                continue
            bx0 = float(map_x_left(s_c))
            bx1 = float(map_x_left(e_c))
            fill_col = PHASE_FILLS.get(seg.code, "#f8fafc")
            svg.append(
                f'<rect x="{bx0:.2f}" y="{y0 + 0.5:.2f}" width="{bx1 - bx0:.2f}" '
                f'height="{y1 - y0 - 1.0:.2f}" fill="{fill_col}" opacity="0.85" />'
            )
            if seg.start_s > FULL_T_MIN:
                svg.append(
                    f'<line x1="{bx0:.2f}" y1="{y0:.1f}" x2="{bx0:.2f}" y2="{y1:.1f}" '
                    f'stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="3,3" />'
                )
            if r_idx == 0 and (bx1 - bx0) >= 14.0:
                svg.append(
                    f'<text x="{(bx0 + bx1) / 2.0:.2f}" y="{y0 + 12.0:.1f}" '
                    f'text-anchor="middle" class="phase-code">{escape(seg.short_code)}</text>'
                )

        # Horizontal gridlines & Y ticks (Left)
        for yt in spec["l_yticks"]:
            yp = float(map_y(yt, y0, y1, ly_min, ly_max))
            svg.append(
                f'<line x1="{lx0:.1f}" y1="{yp:.2f}" x2="{lx1:.1f}" y2="{yp:.2f}" '
                f'stroke="#e2e8f0" stroke-width="0.7" />'
            )
            lbl = f"{yt:.0f}" if abs(yt - round(yt)) < 1e-6 else f"{yt:.1f}"
            svg.append(
                f'<text x="{lx0 - 7:.1f}" y="{yp + 3.2:.2f}" text-anchor="end" class="tick-label">{lbl}</text>'
            )

        # Y-axis label
        svg.append(
            f'<text x="{lx0 - 44:.1f}" y="{(y0 + y1) / 2.0:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {lx0 - 44:.1f} {(y0 + y1) / 2.0:.1f})" '
            f'class="axis-label">{escape(spec["y_label"])}</text>'
        )

        # Normal bands & median (Left)
        l_env = spec["l_env"]
        svg.append(
            f'<polygon points="{_band_polygon(xs_left, map_y(l_env["p98"], y0, y1, ly_min, ly_max), map_y(l_env["p02"], y0, y1, ly_min, ly_max))}" '
            f'fill="{spec["band_outer"]}" opacity="0.60" />'
        )
        svg.append(
            f'<polygon points="{_band_polygon(xs_left, map_y(l_env["p90"], y0, y1, ly_min, ly_max), map_y(l_env["p10"], y0, y1, ly_min, ly_max))}" '
            f'fill="{spec["band_inner"]}" opacity="0.45" />'
        )
        svg.append(
            f'<polyline fill="none" stroke="{spec["med_col"]}" stroke-width="1.6" '
            f'points="{_polyline(xs_left, map_y(l_env["p50"], y0, y1, ly_min, ly_max))}" />'
        )
        if spec["l_t2"] is not None:
            svg.append(
                f'<polyline fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2,3" '
                f'points="{_polyline(xs_left, map_y(spec["l_t2"], y0, y1, ly_min, ly_max))}" />'
            )
        svg.append(
            f'<polyline fill="none" stroke="{spec["t1_col"]}" stroke-width="1.3" stroke-dasharray="5,3" '
            f'points="{_polyline(xs_left, map_y(spec["l_t1"], y0, y1, ly_min, ly_max))}" />'
        )
        svg.append(
            f'<polyline fill="none" stroke="#b22222" stroke-width="2.1" '
            f'points="{_polyline(xs_left, map_y(spec["l_leak"], y0, y1, ly_min, ly_max))}" />'
        )

        # X ticks (Left)
        for xt in l_xticks:
            xp = float(map_x_left(float(xt)))
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y1:.1f}" x2="{xp:.2f}" y2="{y1 + 4:.1f}" '
                f'stroke="#64748b" stroke-width="0.9" />'
            )
            if r_idx == 2:
                svg.append(
                    f'<text x="{xp:.2f}" y="{y1 + 16:.1f}" text-anchor="middle" class="tick-label">{xt}</text>'
                )
        if r_idx == 2:
            svg.append(
                f'<text x="{(lx0 + lx1) / 2.0:.1f}" y="{y1 + 31:.1f}" text-anchor="middle" '
                f'class="axis-label">Cycle Relative Time t (s, aligned to curing pressure onset t = 0)</text>'
            )

        # ---- RIGHT PANEL (RELEASE ZOOM) ----
        svg.append(
            f'<rect x="{rx0:.1f}" y="{y0:.1f}" width="{rx1 - rx0:.1f}" height="{y1 - y0:.1f}" '
            f'fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />'
        )
        for pcode, plabel, zs, ze in zoom_phases:
            zs_c = max(float(ZOOM_T_MIN), zs)
            ze_c = min(float(ZOOM_T_MAX), ze)
            if ze_c <= zs_c:
                continue
            bx0 = float(map_x_right(zs_c))
            bx1 = float(map_x_right(ze_c))
            svg.append(
                f'<rect x="{bx0:.2f}" y="{y0 + 0.5:.2f}" width="{bx1 - bx0:.2f}" '
                f'height="{y1 - y0 - 1.0:.2f}" fill="{PHASE_FILLS.get(pcode, "#f8fafc")}" opacity="0.85" />'
            )
            if zs_c > ZOOM_T_MIN:
                svg.append(
                    f'<line x1="{bx0:.2f}" y1="{y0:.1f}" x2="{bx0:.2f}" y2="{y1:.1f}" '
                    f'stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="3,3" />'
                )
            if r_idx == 0 and (bx1 - bx0) >= 24.0:
                svg.append(
                    f'<text x="{(bx0 + bx1) / 2.0:.2f}" y="{y0 + 12.0:.1f}" '
                    f'text-anchor="middle" class="phase-code">{escape(plabel)}</text>'
                )

        # Horizontal gridlines & Y ticks (Right)
        for yt in spec["r_yticks"]:
            yp = float(map_y(yt, y0, y1, ry_min, ry_max))
            svg.append(
                f'<line x1="{rx0:.1f}" y1="{yp:.2f}" x2="{rx1:.1f}" y2="{yp:.2f}" '
                f'stroke="#e2e8f0" stroke-width="0.7" />'
            )
            lbl = f"{yt:.1f}" if ry_max <= 2.0 else f"{yt:.0f}"
            svg.append(
                f'<text x="{rx0 - 6:.1f}" y="{yp + 3.2:.2f}" text-anchor="end" class="tick-label">{lbl}</text>'
            )

        # Normal bands & median (Right)
        r_env = spec["r_env"]
        svg.append(
            f'<polygon points="{_band_polygon(xs_right, map_y(r_env["p98"], y0, y1, ry_min, ry_max), map_y(r_env["p02"], y0, y1, ry_min, ry_max))}" '
            f'fill="{spec["band_outer"]}" opacity="0.60" />'
        )
        svg.append(
            f'<polygon points="{_band_polygon(xs_right, map_y(r_env["p90"], y0, y1, ry_min, ry_max), map_y(r_env["p10"], y0, y1, ry_min, ry_max))}" '
            f'fill="{spec["band_inner"]}" opacity="0.45" />'
        )
        svg.append(
            f'<polyline fill="none" stroke="{spec["med_col"]}" stroke-width="1.6" '
            f'points="{_polyline(xs_right, map_y(r_env["p50"], y0, y1, ry_min, ry_max))}" />'
        )
        if spec["r_t2"] is not None:
            svg.append(
                f'<polyline fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2,3" '
                f'points="{_polyline(xs_right, map_y(spec["r_t2"], y0, y1, ry_min, ry_max))}" />'
            )
        svg.append(
            f'<polyline fill="none" stroke="{spec["t1_col"]}" stroke-width="1.3" stroke-dasharray="5,3" '
            f'points="{_polyline(xs_right, map_y(spec["r_t1"], y0, y1, ry_min, ry_max))}" />'
        )
        svg.append(
            f'<polyline fill="none" stroke="#b22222" stroke-width="2.1" '
            f'points="{_polyline(xs_right, map_y(spec["r_leak"], y0, y1, ry_min, ry_max))}" />'
        )

        # X ticks (Right)
        for xt in r_xticks:
            xp = float(map_x_right(float(xt)))
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y1:.1f}" x2="{xp:.2f}" y2="{y1 + 4:.1f}" '
                f'stroke="#64748b" stroke-width="0.9" />'
            )
            if r_idx == 2:
                svg.append(
                    f'<text x="{xp:.2f}" y="{y1 + 16:.1f}" text-anchor="middle" class="tick-label">{xt:+d}</text>'
                )
        if r_idx == 2:
            svg.append(
                f'<text x="{(rx0 + rx1) / 2.0:.1f}" y="{y1 + 31:.1f}" text-anchor="middle" '
                f'class="axis-label">Release Time Relative to P4A Exhaust Start (s)</text>'
            )

    # Row 3 Thermal Annotations (clean, non-overlapping)
    y0_t, y1_t = row_boxes[2]
    p2b_stat = summary["phase_comparison"]["P2B_HighP_Steady"]["temp"]
    p3b_stat = summary["phase_comparison"]["P3B_MidP_Hold"]["temp"]

    # Left panel P2B annotation
    p2b_mid_t = 0.5 * (leak_pmap["P2B_HighP_Steady"].start_s + leak_pmap["P2B_HighP_Steady"].end_s)
    ax_p2b = float(map_x_left(p2b_mid_t))
    ay_p2b = float(map_y(p2b_stat["leak_val"], y0_t, y1_t, 46.0, 128.0))
    svg.append(
        f'<rect x="{ax_p2b - 68:.1f}" y="{y0_t + 16:.1f}" width="136" height="28" rx="3" '
        f'fill="#ffffff" fill-opacity="0.90" stroke="#cbd5e1" stroke-width="0.8" />'
    )
    svg.append(
        f'<text x="{ax_p2b:.1f}" y="{y0_t + 28:.1f}" text-anchor="middle" class="annot-red">'
        f'P2B Steady: {p2b_stat["delta"]:+.1f} C (z={p2b_stat["z_score"]:+.1f})</text>'
    )
    svg.append(
        f'<text x="{ax_p2b:.1f}" y="{y0_t + 40:.1f}" text-anchor="middle" class="annot">'
        f'Leak {p2b_stat["leak_val"]:.1f} vs Med {p2b_stat["normal_median"]:.1f} C</text>'
    )
    svg.append(
        f'<line x1="{ax_p2b:.1f}" y1="{y0_t + 44:.1f}" x2="{ax_p2b:.1f}" y2="{ay_p2b - 4:.1f}" '
        f'stroke="#991b1b" stroke-width="0.9" stroke-dasharray="2,2" />'
    )

    # Left panel P3B annotation (shifted left to stay clear of Exhaust Peak 122.6 C)
    p3b_mid_t = 0.5 * (leak_pmap["P3B_MidP_Hold"].start_s + leak_pmap["P3B_MidP_Hold"].end_s)
    ax_p3b = float(map_x_left(p3b_mid_t))
    box_p3b_cx = ax_p3b - 46.0
    ay_p3b = float(map_y(p3b_stat["leak_val"], y0_t, y1_t, 46.0, 128.0))
    svg.append(
        f'<rect x="{box_p3b_cx - 72:.1f}" y="{y0_t + 16:.1f}" width="144" height="28" rx="3" '
        f'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8" />'
    )
    svg.append(
        f'<text x="{box_p3b_cx:.1f}" y="{y0_t + 28:.1f}" text-anchor="middle" class="annot-red">'
        f'P3B Mid-P: {p3b_stat["delta"]:+.1f} C (z={p3b_stat["z_score"]:+.1f})</text>'
    )
    svg.append(
        f'<text x="{box_p3b_cx:.1f}" y="{y0_t + 40:.1f}" text-anchor="middle" class="annot">'
        f'Leak {p3b_stat["leak_val"]:.1f} vs Med {p3b_stat["normal_median"]:.1f} C</text>'
    )
    svg.append(
        f'<line x1="{box_p3b_cx + 30:.1f}" y1="{y0_t + 44:.1f}" x2="{ax_p3b:.1f}" y2="{ay_p3b - 4:.1f}" '
        f'stroke="#991b1b" stroke-width="0.9" stroke-dasharray="2,2" />'
    )

    # Left panel exhaust peak callout
    peak_idx_l = int(np.argmax(leak_rec.t_full))
    peak_t_l = float(FULL_GRID[peak_idx_l])
    peak_v_l = float(leak_rec.t_full[peak_idx_l])
    px_l = float(map_x_left(peak_t_l))
    py_l = float(map_y(peak_v_l, y0_t, y1_t, 46.0, 128.0))
    svg.append(f'<circle cx="{px_l:.1f}" cy="{py_l:.1f}" r="3.2" fill="#b22222" />')
    svg.append(
        f'<text x="{min(px_l + 6, lx1 - 6):.1f}" y="{py_l + 4:.1f}" text-anchor="start" class="annot-red">'
        f"Peak {peak_v_l:.1f} C</text>"
    )

    # Right panel exhaust peak callout (placed cleanly below peak line in open space)
    peak_idx_r = int(np.argmax(leak_rec.t_zoom))
    peak_t_r = float(ZOOM_GRID[peak_idx_r])
    peak_v_r = float(leak_rec.t_zoom[peak_idx_r])
    px_r = float(map_x_right(peak_t_r))
    py_r = float(map_y(peak_v_r, y0_t, y1_t, 46.0, 128.0))
    svg.append(f'<circle cx="{px_r:.1f}" cy="{py_r:.1f}" r="3.5" fill="#b22222" />')
    lbl_x_r = min(px_r + 18.0, rx1 - 134.0)
    lbl_y_r = py_r + 42.0
    svg.append(
        f'<line x1="{px_r:.1f}" y1="{py_r + 4:.1f}" x2="{lbl_x_r + 20:.1f}" y2="{lbl_y_r:.1f}" '
        f'stroke="#991b1b" stroke-width="0.9" stroke-dasharray="2,2" />'
    )
    svg.append(
        f'<rect x="{lbl_x_r:.1f}" y="{lbl_y_r:.1f}" width="126" height="22" rx="3" '
        f'fill="#fee2e2" fill-opacity="0.94" stroke="#b22222" stroke-width="0.8" />'
    )
    svg.append(
        f'<text x="{lbl_x_r + 63:.1f}" y="{lbl_y_r + 14.5:.1f}" text-anchor="middle" class="annot-red">'
        f"Exhaust Peak {peak_v_r:.1f} C</text>"
    )

    # ---- ROW 4: PHASE-BY-PHASE QUANTITATIVE DEVIATION TABLE ----
    ty_title = 834.0
    tx0 = 40.0
    tx1 = 1412.0
    tw = tx1 - tx0
    ty0 = 844.0
    hdr_h = 30.0
    row_h = 46.0
    ty1 = ty0 + hdr_h + 3 * row_h

    svg.append(
        f'<text x="{tx0:.1f}" y="{ty_title:.1f}" class="panel-title">'
        "Row 4: Phase-by-Phase Quantitative Deviation Summary "
        "(Leak Case minus Post-12/04 Normal Median; Shaded Cells: |z| &gt;= 3.0)"
        "</text>"
    )
    svg.append(
        f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{tw:.1f}" height="{ty1 - ty0:.1f}" '
        f'fill="#ffffff" stroke="#94a3b8" stroke-width="1" />'
    )

    metric_col_w = 166.0
    phase_col_w = (tw - metric_col_w) / 9.0

    # Table header background
    svg.append(
        f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{tw:.1f}" height="{hdr_h:.1f}" fill="#f1f5f9" />'
    )
    svg.append(
        f'<text x="{tx0 + metric_col_w / 2.0:.1f}" y="{ty0 + 19:.1f}" text-anchor="middle" '
        f'class="tbl-hdr">Channel Delta / z-score</text>'
    )
    for ci, plbl in enumerate(TABLE_PHASE_LABELS):
        cx = tx0 + metric_col_w + (ci + 0.5) * phase_col_w
        svg.append(
            f'<text x="{cx:.1f}" y="{ty0 + 19:.1f}" text-anchor="middle" class="tbl-hdr">{escape(plbl)}</text>'
        )

    metric_rows = [
        ("pressure", "Delta P (bar)", "{:+.3f}"),
        ("valve", "Delta Valve (%)", "{:+.2f}"),
        ("temp", "Delta Temp (deg C)", "{:+.2f}"),
    ]

    for ri, (m_key, m_label, fmt) in enumerate(metric_rows):
        ry = ty0 + hdr_h + ri * row_h
        row_bg = "#ffffff" if ri % 2 == 0 else "#f8fafc"
        svg.append(
            f'<rect x="{tx0:.1f}" y="{ry:.1f}" width="{metric_col_w:.1f}" height="{row_h:.1f}" fill="{row_bg}" />'
        )
        svg.append(
            f'<text x="{tx0 + metric_col_w / 2.0:.1f}" y="{ry + 27:.1f}" text-anchor="middle" '
            f'class="tbl-hdr">{escape(m_label)}</text>'
        )
        for ci, (pcode, _, _) in enumerate(PHASE_METADATA):
            cx0 = tx0 + metric_col_w + ci * phase_col_w
            cx_mid = cx0 + 0.5 * phase_col_w
            st = summary["phase_comparison"][pcode][m_key]
            delta_val = st["delta"]
            z_val = st["z_score"]
            is_sig = abs(z_val) >= 3.0
            cell_bg = "#fee2e2" if is_sig else row_bg
            svg.append(
                f'<rect x="{cx0:.2f}" y="{ry:.1f}" width="{phase_col_w:.2f}" height="{row_h:.1f}" '
                f'fill="{cell_bg}" />'
            )
            val_cls = "tbl-val-sig" if is_sig else "tbl-val"
            z_cls = "tbl-z-sig" if is_sig else "tbl-z"
            svg.append(
                f'<text x="{cx_mid:.2f}" y="{ry + 20:.1f}" text-anchor="middle" class="{val_cls}">'
                f"{fmt.format(delta_val)}</text>"
            )
            svg.append(
                f'<text x="{cx_mid:.2f}" y="{ry + 35:.1f}" text-anchor="middle" class="{z_cls}">'
                f"z = {z_val:+.1f}</text>"
            )

    # Table gridlines
    for ri in range(4):
        gy = ty0 + hdr_h + ri * row_h
        svg.append(
            f'<line x1="{tx0:.1f}" y1="{gy:.1f}" x2="{tx1:.1f}" y2="{gy:.1f}" '
            f'stroke="#cbd5e1" stroke-width="0.9" />'
        )
    svg.append(
        f'<line x1="{tx0 + metric_col_w:.1f}" y1="{ty0:.1f}" x2="{tx0 + metric_col_w:.1f}" y2="{ty1:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.0" />'
    )
    for ci in range(1, 9):
        gx = tx0 + metric_col_w + ci * phase_col_w
        svg.append(
            f'<line x1="{gx:.2f}" y1="{ty0:.1f}" x2="{gx:.2f}" y2="{ty1:.1f}" '
            f'stroke="#cbd5e1" stroke-width="0.8" />'
        )

    svg.append("</svg>")
    return "\n".join(svg)

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    cfg = load_segmentation_config(CFG_PATH)
    channels = load_raw_channels(RAW_DIR)
    cycles = detect_complete_cycles(channels, cfg)
    if not cycles:
        raise RuntimeError("No complete curing cycles detected.")

    p_t = channels[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
    p_v = channels[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
    v_t = channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    v_v = channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    temp_t = channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    temp_v = channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64)

    # Locate confirmed leak cycle nearest to 2026-12-07 01:45:00
    target_ts = TARGET_LEAK_DT.timestamp()
    leak_pos = min(range(len(cycles)), key=lambda i: abs(cycles[i].t_cure_start - target_ts))
    leak_cycle = cycles[leak_pos]
    LOGGER.info(
        "Located confirmed leak cycle: idx=%d, start=%s, dur=%.1fs",
        leak_cycle.cycle_idx,
        leak_cycle.start_dt_str,
        leak_cycle.cycle_duration_sec,
    )

    leak_rec = _extract_cycle_record(leak_cycle, p_t, p_v, v_t, v_v, temp_t, temp_v, cfg)
    if leak_rec is None:
        raise RuntimeError("Failed to segment confirmed leak cycle.")

    # Extract preceding 3 cycles (t-3, t-2, t-1)
    if leak_pos < 3:
        raise RuntimeError("Fewer than 3 preceding cycles available before leak cycle.")
    prec_recs: List[Tuple[str, SegmentedCycleRecord]] = []
    for offset in (-3, -2, -1):
        c_prec = cycles[leak_pos + offset]
        rec = _extract_cycle_record(c_prec, p_t, p_v, v_t, v_v, temp_t, temp_v, cfg)
        if rec is None:
            raise RuntimeError(f"Failed to segment preceding cycle t{offset}.")
        prec_recs.append((f"t{offset}", rec))

    # Build Post-12/04 steady-state normal baseline
    cutoff_ts = POST1204_CUTOFF_DT.timestamp()
    normal_recs: List[SegmentedCycleRecord] = []
    for c in cycles:
        if c.cycle_idx == leak_cycle.cycle_idx:
            continue
        if c.t_cure_start < cutoff_ts:
            continue
        if c.cycle_duration_sec > MAX_NORMAL_DURATION_SEC:
            continue
        if not c.has_next_tire:
            continue
        rec = _extract_cycle_record(c, p_t, p_v, v_t, v_v, temp_t, temp_v, cfg)
        if rec is not None:
            normal_recs.append(rec)

    LOGGER.info(
        "Post-12/04 steady-state normal baseline count: %d cycles.",
        len(normal_recs),
    )

    # Compute phase-by-phase quantitative comparison
    phase_comparison: Dict[str, Any] = {}
    leak_pmap = leak_rec.seg.phase_map()
    for pcode, pname, pshort in PHASE_METADATA:
        l_seg = leak_pmap[pcode]
        n_press = np.array([r.seg.phase_map()[pcode].press_mean for r in normal_recs], dtype=np.float64)
        n_valve = np.array([r.seg.phase_map()[pcode].valve_mean for r in normal_recs], dtype=np.float64)
        n_temp = np.array([r.seg.phase_map()[pcode].temp_mean for r in normal_recs], dtype=np.float64)
        phase_comparison[pcode] = {
            "name": pname,
            "short_code": pshort,
            "pressure": _compute_stats(l_seg.press_mean, n_press),
            "valve": _compute_stats(l_seg.valve_mean, n_valve),
            "temp": _compute_stats(l_seg.temp_mean, n_temp),
        }

    exhaust_decay_stats = _compute_stats(
        leak_rec.exhaust_decay_to_zero_s,
        np.array([r.exhaust_decay_to_zero_s for r in normal_recs], dtype=np.float64),
    )
    p4a_temp_rise_stats = _compute_stats(
        leak_rec.p4a_temp_rise_c,
        np.array([r.p4a_temp_rise_c for r in normal_recs], dtype=np.float64),
    )

    preceding_summary: List[Dict[str, Any]] = []
    for label, rec in prec_recs:
        pm = rec.seg.phase_map()
        phase_metrics = {}
        for pcode in ("P2B_HighP_Steady", "P3B_MidP_Hold", "P4A_Exhaust", "P4B_Vacuum"):
            seg_p = pm[pcode]
            phase_metrics[pcode] = {
                "press_mean": seg_p.press_mean,
                "valve_mean": seg_p.valve_mean,
                "temp_mean": seg_p.temp_mean,
            }
        preceding_summary.append(
            {
                "offset": label,
                "cycle_start": rec.cycle.start_dt_str,
                "cycle_duration_sec": round(rec.cycle.cycle_duration_sec, 2),
                "p4a_temp_peak_c": round(rec.p4a_temp_peak_c, 3),
                "p4a_temp_rise_c": round(rec.p4a_temp_rise_c, 3),
                "exhaust_decay_time_to_zero_s": round(rec.exhaust_decay_to_zero_s, 2),
                "phases": phase_metrics,
            }
        )

    summary: Dict[str, Any] = {
        "leak_cycle_start": leak_cycle.start_dt_str,
        "leak_cycle_duration_sec": round(leak_cycle.cycle_duration_sec, 2),
        "post1204_cutoff": POST1204_CUTOFF_DT.strftime("%Y-%m-%d %H:%M:%S"),
        "post1204_normal_count": len(normal_recs),
        "exhaust_decay_time_to_zero_s": exhaust_decay_stats,
        "p4a_temp_rise_c": p4a_temp_rise_stats,
        "p4a_temp_peak_c_leak": round(leak_rec.p4a_temp_peak_c, 3),
        "preceding_cycles": preceding_summary,
        "phase_comparison": phase_comparison,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved quantitative diff JSON: %s", OUT_JSON)

    svg_text = _build_svg(leak_rec, prec_recs, normal_recs, summary)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
    pix = doc[0].get_pixmap(dpi=180, alpha=False)
    pix.save(str(OUT_FIG))
    doc.close()
    LOGGER.info("Rendered Fig 8 PNG (%dx%d): %s", pix.width, pix.height, OUT_FIG)

if __name__ == "__main__":
    main()