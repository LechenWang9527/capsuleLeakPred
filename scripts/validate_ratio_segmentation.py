"""Audit dimensionless 9-phase segmentation across all 665 CU412 cycles and generate Fig 7."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.data.raw_io import (  # noqa: E402
    TAG_PRESSURE,
    TAG_TEMP,
    TAG_VALVE,
    load_raw_channels,
)
from capsule_leak_pred.data.segmentation import (  # noqa: E402
    CompleteCycle,
    CycleSegmentationResult,
    build_dynamic_grid,
    detect_complete_cycles,
    load_segmentation_config,
    segment_cycle_phases,
    zoh_resample_single,
)

LOGGER = logging.getLogger("validate_ratio_segmentation")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CFG_PATH = PROJECT_ROOT / "configs" / "segmentation.yaml"
OUT_JSON = PROJECT_ROOT / "data" / "interim" / "cu412_ratio_segmentation_audit.json"
OUT_FIG = (
    PROJECT_ROOT
    / "reports"
    / "cu412_eda_v1"
    / "figures"
    / "cu412_eda_v1_fig7_ratio_segmentation_validation.png"
)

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

@dataclass
class CaseSnapshot:
    """Data bundle for rendering one hard-case row in Fig 7."""

    row_title: str
    subtitle: str
    cycle: CompleteCycle
    grid: np.ndarray
    p_1s: np.ndarray
    v_1s: np.ndarray
    t_1s: np.ndarray
    result: CycleSegmentationResult

def _polyline_points(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))

def _compute_real_tire_scale_invariance(
    snap: CaseSnapshot,
    cfg: Dict[str, Any],
) -> float:
    """Measure max boundary drift (seconds) when scaling a real tire by 0.65x and 1.40x."""
    max_err = 0.0
    for p_scale in (0.65, 1.40):
        scaled_res = segment_cycle_phases(
            p_1s=snap.p_1s * p_scale,
            v_1s=snap.v_1s,
            t_1s=snap.t_1s,
            grid=snap.grid,
            cycle_dur_s=snap.cycle.cycle_duration_sec,
            has_next_tire=snap.cycle.has_next_tire,
            cfg=cfg,
        )
        if scaled_res is None:
            return float("inf")
        for base_seg, sc_seg in zip(snap.result.phases, scaled_res.phases):
            max_err = max(
                max_err,
                abs(base_seg.start_s - sc_seg.start_s),
                abs(base_seg.end_s - sc_seg.end_s),
            )
    return round(float(max_err), 4)

def build_fig7_svg(cases: List[CaseSnapshot], audit: Dict[str, Any]) -> str:
    """Construct 3-row x 2-column academic validation SVG (1360x960) with zero text overlap."""
    w, h = 1360, 960

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: Georgia, "Times New Roman", serif; fill: #1e293b; }',
        "  .title { font-size: 16.5px; font-weight: bold; fill: #0f172a; }",
        "  .subtitle { font-size: 11px; fill: #475569; }",
        "  .row-hdr { font-size: 11.5px; font-weight: bold; fill: #0f172a; }",
        "  .row-sub { font-size: 10.5px; fill: #475569; }",
        "  .axis-label { font-size: 10.5px; fill: #334155; }",
        "  .tick-label { font-size: 9.8px; fill: #475569; }",
        "  .band-code { font-size: 9.8px; font-weight: bold; fill: #1e293b; }",
        "  .annot { font-size: 9.5px; fill: #1e293b; }",
        "  .annot-bold { font-size: 9.5px; font-weight: bold; fill: #0f172a; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    pass_pct = 100.0 * audit["n_passed"] / max(1, audit["n_complete_cycles"])
    svg.append(
        '<text x="68" y="26" class="title">'
        "CU412 Dimensionless Relative-Ratio 9-Phase Segmentation: Hard-Case Audit"
        "</text>"
    )
    svg.append(
        f'<text x="68" y="44" class="subtitle">'
        f"Full pass: {audit['n_passed']}/{audit['n_complete_cycles']} ({pass_pct:.2f}%) | "
        f"Warmup long (&gt;700s): {audit['n_warmup_long_passed']}/{audit['n_warmup_long_total']} | "
        f"Pre-downtime: {audit['n_pre_downtime_passed']}/{audit['n_pre_downtime_total']} | "
        f"Real-tire 0.65x/1.40x scale err: {audit['scale_invariance_real_tire_max_err_s']:.2f} s"
        "</text>"
    )

    # Legend strip at top-right
    leg_items = [
        ("#1f6aa5", "Pressure (bar)", False),
        ("#c45a11", "Temp (deg C)", False),
        ("#1b8a5a", "Valve (%)", True),
    ]
    lx_cur = 1005.0
    for lcol, llbl, is_dashed in leg_items:
        dash_attr = ' stroke-dasharray="3,2"' if is_dashed else ""
        svg.append(
            f'<line x1="{lx_cur:.1f}" y1="22" x2="{lx_cur + 22:.1f}" y2="22" '
            f'stroke="{lcol}" stroke-width="2.0"{dash_attr}/>'
        )
        svg.append(f'<text x="{lx_cur + 26:.1f}" y="25.5" class="tick-label">{escape(llbl)}</text>')
        lx_cur += 116.0

    # Three rows stacked vertically
    row_tops = [64.0, 364.0, 664.0]
    strip_h = 20.0
    plot_h = 224.0

    lx0, lx1 = 68.0, 824.0
    lw = lx1 - lx0
    rx0, rx1 = 892.0, 1292.0
    rw = rx1 - rx0

    for r_idx, (case, top_y) in enumerate(zip(cases, row_tops)):
        phases = case.result.phases
        pmap = case.result.phase_map()
        p0_start = pmap["P0_Shaping"].start_s
        t_ramp = pmap["P2B_HighP_Steady"].end_s
        t_exh = pmap["P4A_Exhaust"].start_s
        t_bump = pmap["Bump_Unload"].start_s
        t_vac = pmap["P4B_Vacuum"].start_s
        t_end_vac = pmap["P4B_Vacuum"].end_s

        # Row header line
        svg.append(
            f'<text x="{lx0:.1f}" y="{top_y + 12:.1f}" class="row-hdr">{escape(case.row_title)}</text>'
        )
        svg.append(
            f'<text x="{rx1:.1f}" y="{top_y + 12:.1f}" text-anchor="end" class="row-sub">'
            f"{escape(case.subtitle)}</text>"
        )

        band_y0 = top_y + 18.0
        y0 = band_y0 + strip_h
        y1 = y0 + plot_h

        left_tmin = min(-65.0, p0_start - 5.0)
        left_tmax = t_end_vac + 14.0

        def map_lx(tv: float) -> float:
            return lx0 + (tv - left_tmin) / (left_tmax - left_tmin) * lw

        right_tmin = t_exh - 10.0
        right_tmax = t_end_vac + 10.0

        def map_rx(tv: float) -> float:
            return rx0 + (tv - right_tmin) / (right_tmax - right_tmin) * rw

        def map_y(val: float, ymin: float, ymax: float) -> float:
            clamped = max(ymin, min(ymax, val))
            return y1 - (clamped - ymin) / (ymax - ymin) * (y1 - y0)

        # Left phase bands + header strip
        for ph in phases:
            bx0 = map_lx(ph.start_s)
            bx1 = map_lx(ph.end_s)
            bw = max(1.0, bx1 - bx0)
            fill_c = PHASE_FILLS.get(ph.code, "#f8fafc")
            svg.append(
                f'<rect x="{bx0:.2f}" y="{band_y0:.2f}" width="{bw:.2f}" height="{strip_h:.2f}" '
                f'fill="{fill_c}" stroke="#cbd5e1" stroke-width="0.75"/>'
            )
            svg.append(
                f'<rect x="{bx0:.2f}" y="{y0:.2f}" width="{bw:.2f}" height="{plot_h:.2f}" '
                f'fill="{fill_c}" opacity="0.72"/>'
            )
            cx = 0.5 * (bx0 + bx1)
            if ph.short_code == "B":
                if bw >= 11.0:
                    svg.append(
                        f'<text x="{cx:.2f}" y="{band_y0 + 13.5:.2f}" text-anchor="middle" '
                        'class="band-code" fill="#9a3412">B</text>'
                    )
            elif bw >= 16.0:
                svg.append(
                    f'<text x="{cx:.2f}" y="{band_y0 + 13.5:.2f}" text-anchor="middle" '
                    f'class="band-code">{escape(ph.short_code)}</text>'
                )

        # Left X grid & ticks
        max_tick = int(np.floor(left_tmax / 100.0) * 100)
        for xt in [-50] + list(range(0, max_tick + 1, 100)):
            if left_tmin <= xt <= left_tmax:
                xp = map_lx(float(xt))
                svg.append(
                    f'<line x1="{xp:.2f}" y1="{y0:.2f}" x2="{xp:.2f}" y2="{y1:.2f}" '
                    'stroke="#e2e8f0" stroke-width="0.65"/>'
                )
                svg.append(
                    f'<text x="{xp:.2f}" y="{y1 + 13.0:.2f}" text-anchor="middle" class="tick-label">{xt}s</text>'
                )

        # Left phase dashed boundaries
        for bt in [phases[0].start_s] + [ph.end_s for ph in phases]:
            xp = map_lx(bt)
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y0:.2f}" x2="{xp:.2f}" y2="{y1:.2f}" '
                'stroke="#64748b" stroke-width="0.8" stroke-dasharray="3,2"/>'
            )

        # Left Y ticks (Pressure bar)
        p_ymax = max(18.5, float(np.ceil(case.result.p_high * 1.12)))
        for yt in [0, 4, 8, 12, 16]:
            yp = map_y(float(yt), -0.6, p_ymax)
            svg.append(
                f'<line x1="{lx0:.2f}" y1="{yp:.2f}" x2="{lx1:.2f}" y2="{yp:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.65"/>'
            )
            svg.append(
                f'<text x="{lx0 - 6.0:.2f}" y="{yp + 3.2:.2f}" text-anchor="end" class="tick-label">{yt}</text>'
            )

        # Left polylines: Pressure (solid blue) + Valve scaled to [0, 16] (dashed green)
        l_mask = (case.grid >= int(np.floor(left_tmin))) & (case.grid <= int(np.ceil(left_tmax)))
        l_t = case.grid[l_mask].astype(np.float64)
        l_xs = np.array([map_lx(float(t)) for t in l_t], dtype=np.float64)
        l_p_ys = np.array([map_y(float(v), -0.6, p_ymax) for v in case.p_1s[l_mask]], dtype=np.float64)
        l_v_ys = np.array(
            [map_y(float(v) / 100.0 * 16.0, -0.6, p_ymax) for v in case.v_1s[l_mask]],
            dtype=np.float64,
        )
        svg.append(
            f'<polyline points="{_polyline_points(l_xs, l_v_ys)}" fill="none" '
            'stroke="#1b8a5a" stroke-width="1.15" stroke-dasharray="3,2" opacity="0.85"/>'
        )
        svg.append(
            f'<polyline points="{_polyline_points(l_xs, l_p_ys)}" fill="none" '
            'stroke="#1f6aa5" stroke-width="1.85" stroke-linejoin="round"/>'
        )

        # Highlight P2B -> P3A ramp inflection point on Left panel
        ramp_idx = int(np.clip(int(round(t_ramp)) - int(case.grid[0]), 0, len(case.grid) - 1))
        rx_pt = map_lx(t_ramp)
        ry_pt = map_y(float(case.p_1s[ramp_idx]), -0.6, p_ymax)
        svg.append(
            f'<circle cx="{rx_pt:.2f}" cy="{ry_pt:.2f}" r="3.6" fill="#0f172a" stroke="#ffffff" stroke-width="1.0"/>'
        )
        svg.append(
            f'<text x="{rx_pt + 6.0:.2f}" y="{ry_pt - 5.0:.2f}" class="annot-bold">'
            f"P2B-&gt;P3A: {t_ramp:.0f}s (P_high={case.result.p_high:.2f} bar)</text>"
        )

        # Left border & Y-axis label
        svg.append(
            f'<rect x="{lx0:.2f}" y="{y0:.2f}" width="{lw:.2f}" height="{plot_h:.2f}" '
            'fill="none" stroke="#94a3b8" stroke-width="0.95"/>'
        )
        ymid = 0.5 * (y0 + y1)
        svg.append(
            f'<text x="20" y="{ymid:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 20 {ymid:.2f})" class="axis-label">Pressure (bar)</text>'
        )

        # Right panel: Release phase dual-axis zoom (Pressure + Valve on left axis, Temperature on right axis)
        right_bands = [
            (right_tmin, t_exh, "#eef2ff", "P3B"),
            (t_exh, t_bump, "#fefce8", "P4A Exhaust"),
            (t_bump, t_vac, "#ffedd5", "Bump"),
            (t_vac, t_end_vac, "#ecfdf5", "P4B Vacuum"),
            (t_end_vac, right_tmax, "#f8fafc", "Tail"),
        ]
        for rb0, rb1, rfill, rlbl in right_bands:
            rbx0 = max(rx0, map_rx(rb0))
            rbx1 = min(rx1, map_rx(rb1))
            rbw = max(1.0, rbx1 - rbx0)
            svg.append(
                f'<rect x="{rbx0:.2f}" y="{band_y0:.2f}" width="{rbw:.2f}" height="{strip_h:.2f}" '
                f'fill="{rfill}" stroke="#cbd5e1" stroke-width="0.75"/>'
            )
            svg.append(
                f'<rect x="{rbx0:.2f}" y="{y0:.2f}" width="{rbw:.2f}" height="{plot_h:.2f}" '
                f'fill="{rfill}" opacity="0.72"/>'
            )
            rcx = 0.5 * (rbx0 + rbx1)
            if rlbl == "Bump":
                show_lbl = "Bump" if rbw >= 38.0 else ("B" if rbw >= 12.0 else "")
                if show_lbl:
                    svg.append(
                        f'<text x="{rcx:.2f}" y="{band_y0 + 13.5:.2f}" text-anchor="middle" '
                        f'class="band-code" fill="#9a3412">{show_lbl}</text>'
                    )
            elif rbw >= 24.0:
                svg.append(
                    f'<text x="{rcx:.2f}" y="{band_y0 + 13.5:.2f}" text-anchor="middle" '
                    f'class="band-code">{escape(rlbl)}</text>'
                )

        # Right X ticks
        r_tick_start = int(np.ceil(right_tmin / 15.0) * 15)
        for xt in range(r_tick_start, int(right_tmax) + 1, 15):
            xp = map_rx(float(xt))
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y0:.2f}" x2="{xp:.2f}" y2="{y1:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.65"/>'
            )
            svg.append(
                f'<text x="{xp:.2f}" y="{y1 + 13.0:.2f}" text-anchor="middle" class="tick-label">{xt}s</text>'
            )

        for bt in (t_exh, t_bump, t_vac, t_end_vac):
            xp = map_rx(bt)
            svg.append(
                f'<line x1="{xp:.2f}" y1="{y0:.2f}" x2="{xp:.2f}" y2="{y1:.2f}" '
                'stroke="#475569" stroke-width="0.9" stroke-dasharray="3,2"/>'
            )

        # Right Y-axis left ticks (Pressure 0..0.4 bar) & right ticks (Temperature 95..125 deg C)
        r_pmin, r_pmax = -0.03, 0.42
        for yt in [0.0, 0.1, 0.2, 0.3, 0.4]:
            yp = map_y(yt, r_pmin, r_pmax)
            svg.append(
                f'<line x1="{rx0:.2f}" y1="{yp:.2f}" x2="{rx1:.2f}" y2="{yp:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.65"/>'
            )
            svg.append(
                f'<text x="{rx0 - 5.0:.2f}" y="{yp + 3.2:.2f}" text-anchor="end" '
                f'class="tick-label" fill="#1f6aa5">{yt:.1f}</text>'
            )

        r_tmin, r_tmax = 48.0, 126.0
        for tt in [50, 75, 100, 125]:
            yp = map_y(float(tt), r_tmin, r_tmax)
            svg.append(
                f'<text x="{rx1 + 5.0:.2f}" y="{yp + 3.2:.2f}" text-anchor="start" '
                f'class="tick-label" fill="#c45a11">{tt}</text>'
            )

        r_mask = (case.grid >= int(np.floor(right_tmin))) & (case.grid <= int(np.ceil(right_tmax)))
        r_t = case.grid[r_mask].astype(np.float64)
        r_xs = np.array([map_rx(float(t)) for t in r_t], dtype=np.float64)
        r_p_ys = np.array([map_y(float(v), r_pmin, r_pmax) for v in case.p_1s[r_mask]], dtype=np.float64)
        r_v_ys = np.array(
            [map_y(float(v) / 100.0 * 0.40, r_pmin, r_pmax) for v in case.v_1s[r_mask]],
            dtype=np.float64,
        )
        r_t_ys = np.array([map_y(float(v), r_tmin, r_tmax) for v in case.t_1s[r_mask]], dtype=np.float64)

        svg.append(
            f'<polyline points="{_polyline_points(r_xs, r_v_ys)}" fill="none" '
            'stroke="#1b8a5a" stroke-width="1.35" stroke-dasharray="3,2"/>'
        )
        svg.append(
            f'<polyline points="{_polyline_points(r_xs, r_p_ys)}" fill="none" '
            'stroke="#1f6aa5" stroke-width="1.9" stroke-linejoin="round"/>'
        )
        svg.append(
            f'<polyline points="{_polyline_points(r_xs, r_t_ys)}" fill="none" '
            'stroke="#c45a11" stroke-width="1.8" stroke-linejoin="round"/>'
        )

        # Right panel peak temperature & release summary callout
        p4a_seg = pmap["P4A_Exhaust"]
        bump_seg = pmap["Bump_Unload"]
        p4b_seg = pmap["P4B_Vacuum"]
        rel_slice = slice(
            int(np.clip(int(round(t_exh)) - int(case.grid[0]), 0, len(case.grid) - 1)),
            int(np.clip(int(round(t_end_vac)) - int(case.grid[0]) + 1, 1, len(case.grid))),
        )
        rel_t_max = float(np.max(case.t_1s[rel_slice]))
        cap_tag = " [stop]" if case.result.vacuum_capped_by_stop else ""
        callout = (
            f"P4A {p4a_seg.duration_s:.0f}s | B {bump_seg.duration_s:.0f}s "
            f"({bump_seg.press_max:.2f}b) | P4B {p4b_seg.duration_s:.0f}s{cap_tag} | Tmax {rel_t_max:.1f}C"
        )
        svg.append(
            f'<rect x="{rx0 + 6.0:.2f}" y="{y1 - 21.0:.2f}" width="{rw - 12.0:.2f}" height="16.5" rx="2" '
            'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.6"/>'
        )
        svg.append(
            f'<text x="{0.5 * (rx0 + rx1):.2f}" y="{y1 - 9.5:.2f}" text-anchor="middle" '
            f'font-size="9.2" font-weight="bold" fill="#0f172a">{escape(callout)}</text>'
        )

        svg.append(
            f'<rect x="{rx0:.2f}" y="{y0:.2f}" width="{rw:.2f}" height="{plot_h:.2f}" '
            'fill="none" stroke="#94a3b8" stroke-width="0.95"/>'
        )
        svg.append(
            f'<text x="{rx0 - 31.0:.2f}" y="{ymid:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 {rx0 - 31.0:.2f} {ymid:.2f})" class="axis-label" fill="#1f6aa5">P (bar)</text>'
        )
        svg.append(
            f'<text x="{rx1 + 36.0:.2f}" y="{ymid:.2f}" text-anchor="middle" '
            f'transform="rotate(90 {rx1 + 36.0:.2f} {ymid:.2f})" class="axis-label" fill="#c45a11">Temp (deg C)</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)

def render_svg_to_png(svg_text: str, out_png: Path, dpi: int = 180) -> Tuple[int, int]:
    """Rasterize SVG string to high-resolution PNG via PyMuPDF."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
    try:
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(str(out_png))
        return int(pix.width), int(pix.height)
    finally:
        doc.close()

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    cfg = load_segmentation_config(CFG_PATH)
    channels = load_raw_channels(
        RAW_DIR,
        good_quality_tokens=cfg["channels"]["good_quality_tokens"],
    )
    cycles = detect_complete_cycles(channels, cfg)

    p_t = channels[TAG_PRESSURE]["t_sec"].to_numpy(dtype=np.float64)
    p_v = channels[TAG_PRESSURE]["val"].to_numpy(dtype=np.float64)
    v_t = channels[TAG_VALVE]["t_sec"].to_numpy(dtype=np.float64)
    v_v = channels[TAG_VALVE]["val"].to_numpy(dtype=np.float64)
    t_t = channels[TAG_TEMP]["t_sec"].to_numpy(dtype=np.float64)
    t_v = channels[TAG_TEMP]["val"].to_numpy(dtype=np.float64)

    n_complete = len(cycles)
    n_passed = 0
    n_warmup_total = 0
    n_warmup_passed = 0
    n_pre_stop_total = 0
    n_pre_stop_passed = 0

    p2b_ends_std: List[float] = []
    p4a_durs: List[float] = []
    bump_durs: List[float] = []
    p4b_durs: List[float] = []
    failed_cases: List[Dict[str, Any]] = []

    snapshots: Dict[int, CaseSnapshot] = {}

    for cyc in cycles:
        is_warmup = cyc.cycle_duration_sec > 700.0
        is_pre_stop = not cyc.has_next_tire
        if is_warmup:
            n_warmup_total += 1
        if is_pre_stop:
            n_pre_stop_total += 1

        grid = build_dynamic_grid(cyc.cycle_duration_sec, cfg)
        p_1s = zoh_resample_single(cyc.t_cure_start, p_t, p_v, grid)
        v_1s = zoh_resample_single(cyc.t_cure_start, v_t, v_v, grid)
        t_1s = zoh_resample_single(cyc.t_cure_start, t_t, t_v, grid)

        res = segment_cycle_phases(
            p_1s=p_1s,
            v_1s=v_1s,
            t_1s=t_1s,
            grid=grid,
            cycle_dur_s=cyc.cycle_duration_sec,
            has_next_tire=cyc.has_next_tire,
            cfg=cfg,
        )

        if res is None:
            failed_cases.append(
                {
                    "cycle_idx": cyc.cycle_idx,
                    "start_dt": cyc.start_dt_str,
                    "duration_sec": round(cyc.cycle_duration_sec, 2),
                    "is_post_downtime": cyc.is_post_downtime,
                    "has_next_tire": cyc.has_next_tire,
                    "reason": "segment_cycle_phases returned None",
                }
            )
            continue

        n_passed += 1
        if is_warmup:
            n_warmup_passed += 1
        if is_pre_stop:
            n_pre_stop_passed += 1

        pmap = res.phase_map()
        if not is_warmup:
            p2b_ends_std.append(pmap["P2B_HighP_Steady"].end_s)
        p4a_durs.append(pmap["P4A_Exhaust"].duration_s)
        bump_durs.append(pmap["Bump_Unload"].duration_s)
        p4b_durs.append(pmap["P4B_Vacuum"].duration_s)

        snapshots[cyc.cycle_idx] = CaseSnapshot(
            row_title="",
            subtitle="",
            cycle=cyc,
            grid=grid,
            p_1s=p_1s,
            v_1s=v_1s,
            t_1s=t_1s,
            result=res,
        )

    LOGGER.info(
        "Segmentation summary before figure selection: passed=%d/%d, failed=%d",
        n_passed,
        n_complete,
        len(failed_cases),
    )
    if failed_cases:
        for fc in failed_cases[:15]:
            LOGGER.warning("Failed cycle: %s", fc)

    # Select 3 representative hard cases for Fig 7:
    # Row 1: Standard hot-state cycle (~652s)
    std_candidates = [
        s for s in snapshots.values() if 645.0 <= s.cycle.cycle_duration_sec <= 665.0 and s.cycle.has_next_tire
    ] or [s for s in snapshots.values() if s.cycle.has_next_tire] or list(snapshots.values())
    std_candidates.sort(key=lambda s: abs(s.cycle.cycle_duration_sec - 652.0))
    case_std = std_candidates[0]
    case_std.row_title = (
        f"Row 1: Standard Hot-State Cycle (dur={case_std.cycle.cycle_duration_sec:.1f}s, {case_std.cycle.start_dt_str[:16]})"
    )
    case_std.subtitle = (
        f"P_high={case_std.result.p_high:.2f} bar | p_mid_ratio={case_std.result.p_mid_ratio:.3f} | "
        f"V_shape={case_std.result.v_shape:.0f}%"
    )

    # Row 2: Post-downtime warmup long cycle (~755s)
    warmup_candidates = [s for s in snapshots.values() if s.cycle.cycle_duration_sec > 700.0]
    warmup_candidates.sort(key=lambda s: abs(s.cycle.cycle_duration_sec - 755.0))
    case_warmup = warmup_candidates[0]
    case_warmup.row_title = (
        f"Row 2: Post-Downtime Warmup Long Cycle (dur={case_warmup.cycle.cycle_duration_sec:.1f}s, {case_warmup.cycle.start_dt_str[:16]})"
    )
    case_warmup.subtitle = (
        f"Dynamic grid [-90s, {int(case_warmup.grid[-1])}s] | P_high={case_warmup.result.p_high:.2f} bar | "
        f"p_mid_ratio={case_warmup.result.p_mid_ratio:.3f}"
    )

    # Row 3: Pre-stop high-temp anomalous cycle (2026-12-07 01:45 [pre-stop], fallback to max release temp pre-stop)
    pre_stop_candidates = [s for s in snapshots.values() if not s.cycle.has_next_tire]
    target_pre = [s for s in pre_stop_candidates if s.cycle.start_dt_str.startswith("2026-12-07 01:4")]
    if target_pre:
        case_pre = target_pre[0]
    else:
        pre_stop_candidates.sort(
            key=lambda s: float(np.max(s.t_1s[s.grid >= int(round(s.result.phase_map()["P4A_Exhaust"].start_s))])),
            reverse=True,
        )
        case_pre = pre_stop_candidates[0]
    case_pre.row_title = (
        f"Row 3: Pre-Downtime High-Temp Cycle [pre-stop] (dur={case_pre.cycle.cycle_duration_sec:.1f}s, {case_pre.cycle.start_dt_str[:16]})"
    )
    case_pre.subtitle = (
        f"vacuum_capped_by_stop={case_pre.result.vacuum_capped_by_stop} | "
        f"P_high={case_pre.result.p_high:.2f} bar | p_mid_ratio={case_pre.result.p_mid_ratio:.3f}"
    )

    scale_err = _compute_real_tire_scale_invariance(case_std, cfg)

    audit: Dict[str, Any] = {
        "n_complete_cycles": n_complete,
        "n_passed": n_passed,
        "pass_rate": round(n_passed / max(1, n_complete), 6),
        "n_warmup_long_total": n_warmup_total,
        "n_warmup_long_passed": n_warmup_passed,
        "n_pre_downtime_total": n_pre_stop_total,
        "n_pre_downtime_passed": n_pre_stop_passed,
        "p2b_end_median_standard_s": round(float(np.median(p2b_ends_std)), 2) if p2b_ends_std else None,
        "p4a_dur_median_s": round(float(np.median(p4a_durs)), 2) if p4a_durs else None,
        "bump_dur_median_s": round(float(np.median(bump_durs)), 2) if bump_durs else None,
        "p4b_dur_median_s": round(float(np.median(p4b_durs)), 2) if p4b_durs else None,
        "scale_invariance_real_tire_max_err_s": scale_err,
        "failed_cases": failed_cases,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Wrote audit JSON to %s: pass_rate=%.4f (%d/%d)", OUT_JSON, audit["pass_rate"], n_passed, n_complete)

    svg_text = build_fig7_svg([case_std, case_warmup, case_pre], audit)
    w_px, h_px = render_svg_to_png(svg_text, OUT_FIG, dpi=180)
    LOGGER.info("Rendered Fig 7 to %s (%dx%d px).", OUT_FIG, w_px, h_px)

if __name__ == "__main__":
    main()