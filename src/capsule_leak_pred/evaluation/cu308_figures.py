"""Publication-grade CU308 temperature comparison figures (SVG -> PyMuPDF PNG)."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from capsule_leak_pred.evaluation.step2_figures import _render_svg_to_png, _svg_header

NORMAL_COLOR = "#1E293B"
BAND_FILL = "#E2E8F0"
LEAK_COLORS = (
    "#0072B2",  # c916
    "#D55E00",  # c1377
    "#009E73",  # c1245
    "#CC79A7",  # c2400
    "#E69F00",  # c1507
    "#56B4E9",  # c783 (non-surging)
)


def _polyline(pts: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def build_cu308_temp_svg(
    summary_rows: Sequence[dict[str, Any]],
    traces_full: dict[int, tuple[np.ndarray, np.ndarray]],
    traces_rel: dict[int, tuple[np.ndarray, np.ndarray]],
    band_full: tuple[np.ndarray, np.ndarray, np.ndarray],
    band_rel: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    normal_cycle_idx: int,
    stats: Mapping[str, Any],
) -> str:
    """Build 2-panel full-cycle + pre-bump zoom SVG with aligned metrics table."""
    w, h = 1480, 920
    lines = _svg_header(w, h, "#FFFFFF")
    lines.extend([
        "<style>",
        "  .mono { font-family: Consolas, 'Courier New', monospace; font-size: 11px; fill: #1e293b; }",
        "  .hdr { font-family: Consolas, 'Courier New', monospace; font-size: 11px; font-weight: 700; fill: #0f172a; }",
        "</style>",
        '<text x="48" y="38" class="title">CU308: 6 Confirmed Leaks (FC60 X/) vs Representative Normal Cycle</text>',
        '<text x="48" y="60" class="subtitle">'
        f'Channel: TemperatureLeakyBladder_Actual (Nov 2026; N_normal={stats["n_normal"]}, N_leak={stats["n_leak"]}). '
        '5/6 leaks surge 93.3-101.7 C before the +33 s unload bump; Cycle 783 shows no thermal spike.'
        "</text>",
    ])

    # Panel A: Full Curing Cycle [0, 725 s]
    ax0, ay0, aw, ah = 82, 118, 995, 310
    x_min_a, x_max_a = 0.0, 725.0
    y_min, y_max = 45.0, 112.0
    lines.append('<text x="48" y="96" class="panel-title">A. Full Cycle Temperature Trajectory (Aligned to Cycle Start t = 0 s)</text>')

    def map_a(tx: float, ty: float) -> tuple[float, float]:
        return ax0 + ((tx - x_min_a) / (x_max_a - x_min_a)) * aw, ay0 + ah - ((ty - y_min) / (y_max - y_min)) * ah

    # Grid A
    for yt in (50, 60, 70, 80, 90, 100, 110):
        _, py = map_a(x_min_a, float(yt))
        lines.append(f'<line x1="{ax0}" y1="{py:.1f}" x2="{ax0 + aw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{ax0 - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    for xt in range(0, 750, 100):
        px, _ = map_a(float(xt), y_min)
        lines.append(f'<line x1="{px:.1f}" y1="{ay0}" x2="{px:.1f}" y2="{ay0 + ah}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{ay0 + ah + 18}" text-anchor="middle" class="tick">{xt}</text>')

    # Shaded zoom region around release [643, 680]
    zx0, _ = map_a(643.0, y_min)
    zx1, _ = map_a(680.0, y_min)
    lines.append(f'<rect x="{zx0:.1f}" y="{ay0}" width="{zx1 - zx0:.1f}" height="{ah}" fill="#FEF3C7" opacity="0.55"/>')
    lines.append(f'<text x="{(zx0 + zx1) / 2:.1f}" y="{ay0 + 32}" text-anchor="middle" class="val" fill="#92400E">Zoom (B)</text>')

    # Normal P5-P95 band A
    gt, q05, q95 = band_full
    upper = [map_a(float(t), float(v)) for t, v in zip(gt, q95, strict=True)]
    lower = [map_a(float(t), float(v)) for t, v in zip(gt[::-1], q05[::-1], strict=True)]
    poly_a = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper + lower))
    lines.append(f'<polygon points="{poly_a}" fill="{BAND_FILL}" opacity="0.80"/>')

    # Reference vertical curing-end line
    cx_end, _ = map_a(645.0, y_min)
    lines.append(f'<line x1="{cx_end:.1f}" y1="{ay0}" x2="{cx_end:.1f}" y2="{ay0 + ah}" stroke="#64748B" stroke-width="1.1" stroke-dasharray="4,4"/>')
    lines.append(f'<text x="{cx_end - 8:.1f}" y="{ay0 + 16}" text-anchor="end" class="tick">Nominal Cure End (~645 s)</text>')

    # Plot 6 leaks + 1 normal ref
    cycle_styles: dict[int, tuple[str, str, str]] = {}
    cycle_styles[normal_cycle_idx] = (NORMAL_COLOR, "3.0", "8,4")
    leak_rows = [r for r in summary_rows if not r["is_normal"]]
    for row, col in zip(leak_rows, LEAK_COLORS, strict=True):
        dash = "6,3" if row["cycle_idx"] == 783 else ""
        cycle_styles[row["cycle_idx"]] = (col, "2.0", dash)

    for row in leak_rows:
        cidx = row["cycle_idx"]
        col, sw, dash = cycle_styles[cidx]
        tt, tv = traces_full[cidx]
        mask = (tt >= x_min_a) & (tt <= x_max_a)
        pts = [map_a(float(x), float(y)) for x, y in zip(tt[mask], tv[mask], strict=True)]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{_polyline(pts)}"/>')

    nt, nv = traces_full[normal_cycle_idx]
    nmask = (nt >= x_min_a) & (nt <= x_max_a)
    npts = [map_a(float(x), float(y)) for x, y in zip(nt[nmask], nv[nmask], strict=True)]
    lines.append(f'<polyline fill="none" stroke="{NORMAL_COLOR}" stroke-width="3.0" stroke-dasharray="8,4" points="{_polyline(npts)}"/>')

    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="none" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<text x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 38}" text-anchor="middle" class="axis-label">Elapsed Time from Cycle Start (s)</text>')
    lines.append(f'<text x="26" y="{ay0 + ah / 2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 26 {ay0 + ah / 2:.1f})">Bladder Leak Temp (degC)</text>')

    # Legend box right of Panel A
    lx, ly = 1102, 126
    lines.append(f'<rect x="{lx}" y="{ly}" width="346" height="294" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
    lines.append(f'<text x="{lx + 14}" y="{ly + 24}" class="panel-title">Curves Legend</text>')
    lines.append(f'<rect x="{lx + 14}" y="{ly + 40}" width="24" height="12" fill="{BAND_FILL}"/>')
    lines.append(f'<text x="{lx + 46}" y="{ly + 50}" class="legend">Normal P5-P95 Band (N={stats["n_normal"]})</text>')

    curr_y = ly + 76
    for row in summary_rows:
        cidx = row["cycle_idx"]
        col, sw, dash = cycle_styles[cidx]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx + 14}" y1="{curr_y - 4}" x2="{lx + 38}" y2="{curr_y - 4}" stroke="{col}" stroke-width="{sw}"{d_attr}/>')
        label = (
            f'Normal Ref c{cidx} ({row["date_short"]})'
            if row["is_normal"]
            else f'Leak c{cidx} ({row["date_short"]}, {row["tag_short"]})'
        )
        lines.append(f'<text x="{lx + 46}" y="{curr_y}" class="legend">{escape(label)}</text>')
        curr_y += 28

    lines.append(f'<line x1="{lx + 14}" y1="{curr_y + 4}" x2="{lx + 38}" y2="{curr_y + 4}" stroke="#DC2626" stroke-width="1.3" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{lx + 46}" y="{curr_y + 8}" class="legend">70.0 degC Pre-Bump Cutoff (0 normal FP)</text>')

    # Panel B: High-res release zoom [-30, +75 s] relative to curing end
    bx0, by0, bw, bh = 82, 515, 650, 340
    x_min_b, x_max_b = -30.0, 75.0
    lines.append('<text x="48" y="492" class="panel-title">B. Release-Phase Zoom Aligned to Curing End (t - t_cure_end)</text>')

    def map_b(tx: float, ty: float) -> tuple[float, float]:
        return bx0 + ((tx - x_min_b) / (x_max_b - x_min_b)) * bw, by0 + bh - ((ty - y_min) / (y_max - y_min)) * bh

    for yt in (50, 60, 70, 80, 90, 100, 110):
        _, py = map_b(x_min_b, float(yt))
        lines.append(f'<line x1="{bx0}" y1="{py:.1f}" x2="{bx0 + bw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{bx0 - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    for xt in (-30, -15, 0, 15, 33, 45, 60, 75):
        px, _ = map_b(float(xt), y_min)
        lines.append(f'<line x1="{px:.1f}" y1="{by0}" x2="{px:.1f}" y2="{by0 + bh}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{by0 + bh + 18}" text-anchor="middle" class="tick">{xt:+d}</text>')

    # Pre-bump shaded zone [0, +33.1]
    pz0, _ = map_b(0.0, y_min)
    pz1, _ = map_b(stats["median_bump_s"], y_min)
    lines.append(f'<rect x="{pz0:.1f}" y="{by0}" width="{pz1 - pz0:.1f}" height="{bh}" fill="#FEF3C7" opacity="0.50"/>')

    # Normal band B
    bt, b05, b95 = band_rel
    b_up = [map_b(float(t), float(v)) for t, v in zip(bt, b95, strict=True)]
    b_lo = [map_b(float(t), float(v)) for t, v in zip(bt[::-1], b05[::-1], strict=True)]
    poly_b = " ".join(f"{x:.1f},{y:.1f}" for x, y in (b_up + b_lo))
    lines.append(f'<polygon points="{poly_b}" fill="{BAND_FILL}" opacity="0.80"/>')

    # Threshold & vertical markers
    _, py_cut = map_b(x_min_b, 70.0)
    lines.append(f'<line x1="{bx0}" y1="{py_cut:.1f}" x2="{bx0 + bw}" y2="{py_cut:.1f}" stroke="#DC2626" stroke-width="1.3" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{bx0 + 8}" y="{py_cut - 18:.1f}" class="val" fill="#B91C1C">70 C Cutoff</text>')
    lines.append(f'<text x="{bx0 + 8}" y="{py_cut - 6:.1f}" class="val" fill="#B91C1C">(Max norm 0..35s: {stats["max_norm_0_35"]:.1f} C)</text>')

    for xv, lbl, col_v, offx, y_off in (
        (0.0, "Cure End (0s)", "#334155", -4, 16),
        (stats["median_bump_s"], f'Bump (~+{stats["median_bump_s"]:.0f}s)', "#92400E", -4, 16),
        (stats["earliest_norm_75_s"], f'Norm min 75C (+{stats["earliest_norm_75_s"]:.1f}s)', "#0369A1", 4, 16),
    ):
        pxv, _ = map_b(xv, y_min)
        anch = "end" if offx < 0 else "start"
        lines.append(f'<line x1="{pxv:.1f}" y1="{by0}" x2="{pxv:.1f}" y2="{by0 + bh}" stroke="{col_v}" stroke-width="1.1" stroke-dasharray="4,3"/>')
        lines.append(f'<text x="{pxv + offx:.1f}" y="{by0 + y_off}" text-anchor="{anch}" class="val" fill="{col_v}">{escape(lbl)}</text>')

    # Plot curves + raw sensor dots in Panel B
    for row in leak_rows:
        cidx = row["cycle_idx"]
        col, sw, dash = cycle_styles[cidx]
        tt, tv = traces_rel[cidx]
        mask = (tt >= x_min_b) & (tt <= x_max_b)
        pts = [map_b(float(x), float(y)) for x, y in zip(tt[mask], tv[mask], strict=True)]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{_polyline(pts)}"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{col}"/>')

    nt_r, nv_r = traces_rel[normal_cycle_idx]
    nmask_r = (nt_r >= x_min_b) & (nt_r <= x_max_b)
    npts_r = [map_b(float(x), float(y)) for x, y in zip(nt_r[nmask_r], nv_r[nmask_r], strict=True)]
    lines.append(f'<polyline fill="none" stroke="{NORMAL_COLOR}" stroke-width="3.0" stroke-dasharray="8,4" points="{_polyline(npts_r)}"/>')
    for px, py in npts_r:
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="{NORMAL_COLOR}"/>')

    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="none" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{by0 + bh + 38}" text-anchor="middle" class="axis-label">Time Relative to Curing End t_cure_end (s)</text>')
    lines.append(f'<text x="26" y="{by0 + bh / 2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 26 {by0 + bh / 2:.1f})">Bladder Leak Temp (degC)</text>')

    # Panel C: Per-Cycle Metrics Summary Table
    tx0, ty0, tw, th = 760, 515, 688, 340
    lines.append('<text x="760" y="492" class="panel-title">C. Cycle-by-Cycle Temperature &amp; Post-Cure Surge Metrics</text>')
    lines.append(f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="{th}" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
    headers = ("Cycle / Date", "Class", "Dur(s)", "P2B(C)", "0..35s Max", "t>=75C(s)", "NextGap(m)")
    col_x = (tx0 + 16, tx0 + 186, tx0 + 262, tx0 + 328, tx0 + 398, tx0 + 492, tx0 + 584)
    for cx, htxt in zip(col_x, headers, strict=True):
        lines.append(f'<text x="{cx}" y="{ty0 + 28}" class="hdr">{escape(htxt)}</text>')
    lines.append(f'<line x1="{tx0 + 12}" y1="{ty0 + 38}" x2="{tx0 + tw - 12}" y2="{ty0 + 38}" stroke="#94A3B8" stroke-width="1"/>')

    ry = ty0 + 64
    for row in summary_rows:
        cidx = row["cycle_idx"]
        col, _, _ = cycle_styles[cidx]
        if row["is_normal"]:
            lines.append(f'<rect x="{tx0 + 10}" y="{ry - 16}" width="{tw - 20}" height="28" fill="#E2E8F0" opacity="0.55"/>')
        lines.append(f'<circle cx="{tx0 + 22}" cy="{ry - 4}" r="4.5" fill="{col}"/>')
        vals = (
            f'c{cidx} {row["date_short"]}',
            "Normal" if row["is_normal"] else "X/ Leak",
            f'{row["dur_s"]:.1f}',
            f'{row["p2b_mean"]:.1f}',
            f'{row["peak_0_35"]:.1f}',
            f'+{row["t_ge75"]:.1f}' if np.isfinite(row["t_ge75"]) else "NA",
            f'{row["next_gap_min"]:.1f}',
        )
        for j, (cx, val) in enumerate(zip(col_x, vals, strict=True)):
            x_draw = cx + 16 if j == 0 else cx
            bold = ' font-weight="700"' if (j == 4 and row["peak_0_35"] >= 70.0) else ""
            fill_attr = ' fill="#B91C1C"' if (j == 4 and row["peak_0_35"] >= 70.0) else ""
            lines.append(f'<text x="{x_draw}" y="{ry}" class="mono"{bold}{fill_attr}>{escape(val)}</text>')
        ry += 35

    lines.append(f'<line x1="{tx0 + 12}" y1="{ty0 + th - 48}" x2="{tx0 + tw - 12}" y2="{ty0 + th - 48}" stroke="#CBD5E1" stroke-width="1"/>')
    lines.append(
        f'<text x="{tx0 + 16}" y="{ty0 + th - 28}" class="tick">'
        f'All {stats["n_normal"]} normals stay &lt;= {stats["max_norm_0_35"]:.1f} C in [0, +35s] (earliest 75 C = +{stats["earliest_norm_75_s"]:.2f}s).'
        "</text>"
    )
    lines.append(
        f'<text x="{tx0 + 16}" y="{ty0 + th - 12}" class="tick">'
        "All 6 leaks show NextGap 29-81 min (post-tire bladder replacement downtime)."
        "</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_cu308_temp_comparison(project_root: Path, out_path: Path, normal_cycle_idx: int = 1376, dpi: int = 150) -> Path:
    """Compute CU308 normal envelope, extract 6 leak + 1 normal temp traces, and save PNG."""
    interim = project_root / "data/interim/cu308"
    idx = pd.read_parquet(interim / "cu308_cycle_index.parquet")
    tp = pd.read_parquet(interim / "channels/TemperatureLeakyBladder_Actual.parquet")
    vl = pd.read_parquet(interim / "channels/PercentageControlValveOpenPressureInBladder_Actual.parquet")
    sp = pd.read_parquet(interim / "channels/PressureInBladder_Setpoint.parquet")

    tp_t, tp_v = tp["t_sec"].to_numpy(dtype=np.float64), tp["val"].to_numpy(dtype=np.float64)
    vl_t, vl_v = vl["t_sec"].to_numpy(dtype=np.float64), vl["val"].to_numpy(dtype=np.float64)
    sp_t, sp_v = sp["t_sec"].to_numpy(dtype=np.float64), sp["val"].to_numpy(dtype=np.float64)

    grid_full = np.arange(0.0, 726.0, 5.0)
    grid_rel = np.arange(-30.0, 76.0, 2.0)
    norm_full_mat = []
    norm_rel_mat = []
    bump_times = []
    norm_0_35_max = []
    norm_r75 = []

    next_starts = idx["meta_t_cure_start"].iloc[1:].tolist() + [float("inf")]
    norm_df = idx.loc[idx["target_leak"] == 0]
    for row in norm_df.itertuples():
        pos_idx = int(row.Index)
        cap = min(row.meta_t_cure_end + 80.0, next_starts[pos_idx] - 2.0)
        lo, hi = np.searchsorted(tp_t, row.meta_t_cure_start - 15.0), np.searchsorted(tp_t, cap + 15.0)
        tt, tv = tp_t[lo:hi], tp_v[lo:hi]
        if len(tt) >= 2:
            q_full = row.meta_t_cure_start + grid_full
            v_full = np.interp(q_full, tt, tv, left=np.nan, right=np.nan)
            v_full[q_full > cap] = np.nan
            norm_full_mat.append(v_full)
            q_rel = row.meta_t_cure_end + grid_rel
            v_rel = np.interp(q_rel, tt, tv, left=np.nan, right=np.nan)
            v_rel[q_rel > cap] = np.nan
            norm_rel_mat.append(v_rel)
        lo0, hi0 = np.searchsorted(tp_t, row.meta_t_cure_end), np.searchsorted(tp_t, min(row.meta_t_cure_end + 35.0, cap))
        if hi0 > lo0:
            norm_0_35_max.append(float(np.nanmax(tp_v[lo0:hi0])))
        lo_r, hi_r = np.searchsorted(tp_t, row.meta_t_cure_end), np.searchsorted(tp_t, min(row.meta_t_cure_end + 120.0, cap))
        r_hits = np.flatnonzero(tp_v[lo_r:hi_r] >= 75.0)
        if len(r_hits):
            norm_r75.append(float(tp_t[lo_r + r_hits[0]] - row.meta_t_cure_end))
        lv, hv = np.searchsorted(vl_t, row.meta_t_cure_end + 10.0), np.searchsorted(vl_t, row.meta_t_cure_end + 60.0)
        bhits = np.flatnonzero(vl_v[lv:hv] >= 5.0)
        if len(bhits):
            bump_times.append(float(vl_t[lv + bhits[0]] - row.meta_t_cure_end))

    band_full = (
        grid_full,
        np.nanpercentile(np.vstack(norm_full_mat), 5, axis=0),
        np.nanpercentile(np.vstack(norm_full_mat), 95, axis=0),
    )
    band_rel = (
        grid_rel,
        np.nanpercentile(np.vstack(norm_rel_mat), 5, axis=0),
        np.nanpercentile(np.vstack(norm_rel_mat), 95, axis=0),
    )

    leak_ids = idx.loc[idx["target_leak"] == 1, "meta_cycle_idx"].tolist()
    leak_order = [c for c in (916, 1377, 1245, 2400, 1507, 783) if c in leak_ids]
    target_cycles = [normal_cycle_idx] + leak_order

    traces_full: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    traces_rel: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []
    for cidx in target_cycles:
        row = idx.loc[idx["meta_cycle_idx"] == cidx].iloc[0]
        pos_idx = int(row.name)
        cap = min(row.meta_t_cure_end + 80.0, next_starts[pos_idx] - 2.0)
        lo, hi = np.searchsorted(tp_t, row.meta_t_cure_start), np.searchsorted(tp_t, cap)
        tt, tv = tp_t[lo:hi], tp_v[lo:hi]
        traces_full[cidx] = (tt - row.meta_t_cure_start, tv)
        traces_rel[cidx] = (tt - row.meta_t_cure_end, tv)

        lo_s, hi_s = np.searchsorted(sp_t, row.meta_t_cure_start), np.searchsorted(sp_t, row.meta_t_cure_end)
        sp_rel = sp_t[lo_s:hi_s] - row.meta_t_cure_start
        sp_sub = sp_v[lo_s:hi_s]
        high_ix = np.flatnonzero(sp_sub >= 16.0)
        t_high = float(sp_rel[high_ix[0]]) if len(high_ix) else 95.0
        ramp_ix = np.flatnonzero((sp_rel >= t_high + 85.0) & (sp_sub < 16.4) & (sp_rel <= row.meta_cycle_duration_sec - 30.0))
        t_ramp = float(sp_rel[ramp_ix[0]]) if len(ramp_ix) else row.meta_cycle_duration_sec - 120.0
        t_rel_s = tt - row.meta_t_cure_start
        p2b_mask = (t_rel_s >= t_high + 85.0) & (t_rel_s < t_ramp)

        lo0, hi0 = np.searchsorted(tp_t, row.meta_t_cure_end), np.searchsorted(tp_t, min(row.meta_t_cure_end + 35.0, cap))
        peak_0_35 = float(np.nanmax(tp_v[lo0:hi0])) if hi0 > lo0 else float("nan")
        r_hits = np.flatnonzero(tp_v[np.searchsorted(tp_t, row.meta_t_cure_end):hi] >= 75.0)
        t_ge75 = float(tp_t[np.searchsorted(tp_t, row.meta_t_cure_end) + r_hits[0]] - row.meta_t_cure_end) if len(r_hits) else float("nan")
        summary_rows.append({
            "cycle_idx": int(cidx),
            "is_normal": bool(cidx == normal_cycle_idx),
            "date_short": str(row.meta_start_dt)[5:16],
            "tag_short": "normal" if cidx == normal_cycle_idx else (f"+{t_ge75:.1f}s" if t_ge75 < 35 else "no early surge"),
            "dur_s": float(row.meta_cycle_duration_sec),
            "p2b_mean": float(np.nanmean(tv[p2b_mask])) if p2b_mask.any() else float("nan"),
            "peak_0_35": peak_0_35,
            "t_ge75": t_ge75,
            "next_gap_min": float(row.meta_next_gap_sec) / 60.0 if pd.notna(row.meta_next_gap_sec) else float("nan"),
        })

    stats = {
        "n_normal": int(len(norm_df)),
        "n_leak": len(leak_order),
        "median_bump_s": float(np.median(bump_times)),
        "max_norm_0_35": float(np.max(norm_0_35_max)),
        "earliest_norm_75_s": float(np.min(norm_r75)),
    }
    svg_text = build_cu308_temp_svg(
        summary_rows, traces_full, traces_rel, band_full, band_rel,
        normal_cycle_idx=normal_cycle_idx, stats=stats,
    )
    _render_svg_to_png(svg_text, out_path, dpi=dpi)
    return out_path


PHASES_9 = (
    ("P0", -43.0, 0.0, "#F1F5F9", "P0"),
    ("P1", 0.0, 26.0, "#E0F2FE", "P1"),
    ("P2A", 26.0, 111.0, "#F1F5F9", "P2A"),
    ("P2B", 111.0, 273.0, "#DBEAFE", "P2B High-P"),
    ("P3A", 273.0, 525.0, "#F1F5F9", "P3A RampDown"),
    ("P3B", 525.0, 645.0, "#DBEAFE", "P3B Mid-P"),
    ("P4A", 645.0, 679.0, "#FEF3C7", "P4A"),
    ("B", 679.0, 685.0, "#FDE68A", "B"),
    ("P4B", 685.0, 735.0, "#E2E8F0", "P4B"),
)


def _zoh_smooth(t_arr: np.ndarray, v_arr: np.ndarray, t0: float, grid: np.ndarray, cap: float, win: int = 10) -> np.ndarray:
    pos = np.searchsorted(t_arr, t0 + grid, side="right") - 1
    ok = (pos >= 0) & (t0 + grid >= t_arr[0]) & (t0 + grid <= min(t_arr[-1], cap))
    raw = np.full(len(grid), np.nan, dtype=np.float64)
    raw[ok] = v_arr[pos[ok]]
    if win <= 1:
        return raw
    return pd.Series(raw).rolling(win, min_periods=1, center=True).mean().to_numpy()


def build_all_phases_3ch_svg(
    summary_rows: Sequence[dict[str, Any]],
    traces: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    valve_band: tuple[np.ndarray, np.ndarray, np.ndarray],
    temp_band: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    normal_cycle_idx: int,
) -> str:
    """Build synchronized 9-phase full-cycle stacked figure (Pressure, Valve, Temp)."""
    w, h = 1520, 1020
    lines = _svg_header(w, h, "#FFFFFF")
    lines.extend([
        '<text x="48" y="38" class="title">CU308 Full 9-Phase Lifecycle Comparison: Pressure Setpoint, Valve Open &amp; Leak Temp</text>',
        '<text x="48" y="60" class="subtitle">'
        'All 9 phases (P0 Shaping through P4B Vacuum) aligned from t = -50 s to +735 s relative to curing start (t = 0 s); '
        '5/6 X/ leaks surge specifically inside P4A Exhaust.'
        "</text>",
    ])

    px0, pw = 88, 1060
    x_min, x_max = -50.0, 735.0
    def mx(tx: float) -> float:
        return px0 + ((tx - x_min) / (x_max - x_min)) * pw

    # Top phase ribbon
    ry0, rh = 86, 36
    for code, a, b, bg, title in PHASES_9:
        xa, xb = mx(a), mx(b)
        lines.append(f'<rect x="{xa:.1f}" y="{ry0}" width="{xb - xa:.1f}" height="{rh}" fill="{bg}" stroke="#94A3B8" stroke-width="0.9"/>')
        if xb - xa >= 34:
            lines.append(f'<text x="{(xa + xb)/2:.1f}" y="{ry0 + 22}" text-anchor="middle" class="val">{escape(title)}</text>')
        elif code in ("P0", "P1", "P4A"):
            lines.append(f'<text x="{(xa + xb)/2:.1f}" y="{ry0 + 22}" text-anchor="middle" class="val">{escape(code)}</text>')
    lines.append(f'<text x="{mx(682):.1f}" y="{ry0 - 6}" text-anchor="middle" class="val" fill="#92400E">P4A (645-679) | B | P4B (685+)</text>')

    panels = [
        ("A. Pressure Setpoint (bar) -- Recipe Stage Reference", "sp", 146, 210, 0.0, 18.0, (0, 5, 10, 15), None),
        ("B. Actual Valve Opening (%, 10 s moving mean) -- Normal P5-P95 Band", "vl", 412, 240, 0.0, 100.0, (0, 25, 50, 75, 100), valve_band),
        ("C. Actual Bladder Leak Temperature (degC) -- Normal P5-P95 Band", "tp", 708, 255, 45.0, 112.0, (50, 60, 70, 80, 90, 100, 110), temp_band),
    ]
    cycle_styles: dict[int, tuple[str, str, str]] = {normal_cycle_idx: (NORMAL_COLOR, "3.0", "8,4")}
    leak_rows = [r for r in summary_rows if not r["is_normal"]]
    for row, col in zip(leak_rows, LEAK_COLORS, strict=True):
        cycle_styles[row["cycle_idx"]] = (col, "2.0", "6,3" if row["cycle_idx"] == 783 else "")

    for title, ch_key, py0, ph, ymin, ymax, yticks, band in panels:
        lines.append(f'<text x="48" y="{py0 - 10}" class="panel-title">{escape(title)}</text>')
        for _, a, b, bg, _ in PHASES_9:
            xa, xb = mx(a), mx(b)
            lines.append(f'<rect x="{xa:.1f}" y="{py0}" width="{xb - xa:.1f}" height="{ph}" fill="{bg}" opacity="0.42"/>')
            lines.append(f'<line x1="{xa:.1f}" y1="{py0}" x2="{xa:.1f}" y2="{py0 + ph}" stroke="#CBD5E1" stroke-width="0.9"/>')
        for yt in yticks:
            py = py0 + ph - ((yt - ymin) / (ymax - ymin)) * ph
            lines.append(f'<line x1="{px0}" y1="{py:.1f}" x2="{px0 + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
            lines.append(f'<text x="{px0 - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')
        for xt in range(0, 750, 100):
            px = mx(float(xt))
            lines.append(f'<text x="{px:.1f}" y="{py0 + ph + 16}" text-anchor="middle" class="tick">{xt}</text>')
        if band is not None:
            gt, q05, q95 = band
            m = (gt >= x_min) & (gt <= x_max)
            up = [(mx(float(t)), py0 + ph - ((float(v) - ymin) / (ymax - ymin)) * ph) for t, v in zip(gt[m], q95[m], strict=True)]
            lo = [(mx(float(t)), py0 + ph - ((float(v) - ymin) / (ymax - ymin)) * ph) for t, v in zip(gt[m][::-1], q05[m][::-1], strict=True)]
            lines.append(f'<polygon points="{_polyline(up + lo)}" fill="{BAND_FILL}" opacity="0.80"/>')

        for row in leak_rows:
            cidx = row["cycle_idx"]
            col, sw, dash = cycle_styles[cidx]
            tt, vv = traces[cidx][ch_key]
            mask = (tt >= x_min) & (tt <= x_max) & np.isfinite(vv)
            pts = [(mx(float(t)), py0 + ph - ((float(v) - ymin) / (ymax - ymin)) * ph) for t, v in zip(tt[mask], vv[mask], strict=True)]
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{_polyline(pts)}"/>')

        nt, nv = traces[normal_cycle_idx][ch_key]
        nmask = (nt >= x_min) & (nt <= x_max) & np.isfinite(nv)
        npts = [(mx(float(t)), py0 + ph - ((float(v) - ymin) / (ymax - ymin)) * ph) for t, v in zip(nt[nmask], nv[nmask], strict=True)]
        lines.append(f'<polyline fill="none" stroke="{NORMAL_COLOR}" stroke-width="2.8" stroke-dasharray="8,4" points="{_polyline(npts)}"/>')
        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.2"/>')

    lines.append(f'<text x="{px0 + pw / 2:.1f}" y="996" text-anchor="middle" class="axis-label">Elapsed Time Relative to Pressurize Start (s)</text>')

    # Legend + 9-Phase Legend Box on the right
    lx, ly = 1172, 146
    lines.append(f'<rect x="{lx}" y="{ly}" width="320" height="817" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
    lines.append(f'<text x="{lx + 16}" y="{ly + 28}" class="panel-title">Curves</text>')
    lines.append(f'<rect x="{lx + 16}" y="{ly + 44}" width="24" height="12" fill="{BAND_FILL}"/>')
    lines.append(f'<text x="{lx + 48}" y="{ly + 54}" class="legend">Normal P5-P95 (N=2,692)</text>')
    cy = ly + 82
    for row in summary_rows:
        cidx = row["cycle_idx"]
        col, sw, dash = cycle_styles[cidx]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx + 16}" y1="{cy - 4}" x2="{lx + 40}" y2="{cy - 4}" stroke="{col}" stroke-width="{sw}"{d_attr}/>')
        lbl = f'Normal c{cidx} ({row["date_short"]})' if row["is_normal"] else f'Leak c{cidx} ({row["date_short"]}, {row["tag_short"]})'
        lines.append(f'<text x="{lx + 48}" y="{cy}" class="legend">{escape(lbl)}</text>')
        cy += 30

    cy += 18
    lines.append(f'<line x1="{lx + 14}" y1="{cy}" x2="{lx + 306}" y2="{cy}" stroke="#CBD5E1" stroke-width="1"/>')
    cy += 30
    lines.append(f'<text x="{lx + 16}" y="{cy}" class="panel-title">9 Curing Phases Guide</text>')
    cy += 26
    phase_desc = [
        ("P0 (-43..0 s)", "Shaping (valve burst)"),
        ("P1 (0..26 s)", "Pressurize (0.5->16.5)"),
        ("P2A (26..111 s)", "High-P Cool (85s)"),
        ("P2B (111..273 s)", "High-P Hold (16.5 bar)"),
        ("P3A (273..525 s)", "Ramp (16.5->12.1 bar)"),
        ("P3B (525..645 s)", "Mid-P Hold (12.1 bar)"),
        ("P4A (645..679 s)", "Exhaust (5 leaks!)"),
        ("B (679..685 s)", "Unload Bump (10%)"),
        ("P4B (685..735 s)", "Vacuum (normal rises)"),
    ]
    for p_code, p_txt in phase_desc:
        highlight = ' fill="#B91C1C" font-weight="700"' if p_code.startswith("P4A") else ""
        lines.append(f'<text x="{lx + 16}" y="{cy}" class="legend"{highlight}>{escape(p_code)}: {escape(p_txt)}</text>')
        cy += 26
    lines.append("</svg>")
    return "\n".join(lines)


def build_each_leak_vs_normal_svg(
    summary_rows: Sequence[dict[str, Any]],
    traces: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    normal_cycle_idx: int,
) -> str:
    """Build 3x2 individual small-multiples comparing each of 6 leaks vs normal across all 9 phases."""
    w, h = 1520, 960
    lines = _svg_header(w, h, "#FFFFFF")
    lines.extend([
        '<text x="48" y="38" class="title">CU308: Each Bad Tire vs Normal Ref (c1376) Across All 9 Curing Phases</text>',
        '<text x="48" y="60" class="subtitle">'
        'Solid colored line: X/ leak Temp (degC); black dashed: Normal Ref c1376 Temp; faint blue fill/line: Pressure Setpoint (0-18 bar).'
        "</text>",
    ])

    leak_rows = [r for r in summary_rows if not r["is_normal"]]
    x_min, x_max = -50.0, 735.0
    y_min, y_max = 45.0, 112.0
    pw, ph = 435, 345
    xs = (78, 560, 1042)
    ys = (122, 548)
    for idx_i, (row, col) in enumerate(zip(leak_rows, LEAK_COLORS, strict=True)):
        cidx = row["cycle_idx"]
        px0 = xs[idx_i % 3]
        py0 = ys[idx_i // 3]
        def mpx(tx: float) -> float:
            return px0 + ((tx - x_min) / (x_max - x_min)) * pw
        def mpy(ty: float) -> float:
            return py0 + ph - ((ty - y_min) / (y_max - y_min)) * ph

        lbl = f'Leak c{cidx} ({row["date_short"]}) -- P4A 0..35s Max: {row["peak_0_35"]:.1f} C'
        lines.append(f'<text x="{px0}" y="{py0 - 26}" class="panel-title">{escape(lbl)}</text>')
        for code, a, b, bg, short in PHASES_9:
            xa, xb = mpx(a), mpx(b)
            lines.append(f'<rect x="{xa:.1f}" y="{py0}" width="{xb - xa:.1f}" height="{ph}" fill="{bg}" opacity="0.50"/>')
            lines.append(f'<line x1="{xa:.1f}" y1="{py0}" x2="{xa:.1f}" y2="{py0 + ph}" stroke="#CBD5E1" stroke-width="0.8"/>')
            if code in ("P0", "P2A", "P2B", "P3A", "P3B"):
                lines.append(f'<text x="{(xa + xb)/2:.1f}" y="{py0 - 8}" text-anchor="middle" class="val">{escape(code)}</text>')
            elif code == "P4A":
                lines.append(f'<text x="{(xa + xb)/2:.1f}" y="{py0 - 8}" text-anchor="middle" class="val" fill="#B91C1C">P4A</text>')
            elif code == "P4B":
                lines.append(f'<text x="{(xa + xb)/2:.1f}" y="{py0 + 14}" text-anchor="middle" class="val">P4B</text>')
        for yt in (50, 70, 90, 110):
            py = mpy(float(yt))
            lines.append(f'<line x1="{px0}" y1="{py:.1f}" x2="{px0 + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
            if idx_i % 3 == 0:
                lines.append(f'<text x="{px0 - 8}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')
        for xt in (0, 200, 400, 645):
            px = mpx(float(xt))
            lines.append(f'<text x="{px:.1f}" y="{py0 + ph + 16}" text-anchor="middle" class="tick">{xt}</text>')

        # Faint Pressure Setpoint curve scaled 0..18 bar onto 45..105 range for visual stage context
        st, sv = traces[cidx]["sp"]
        sm = (st >= x_min) & (st <= x_max) & np.isfinite(sv)
        spts = [(mpx(float(t)), py0 + ph - (float(v) / 18.0) * (ph * 0.72)) for t, v in zip(st[sm], sv[sm], strict=True)]
        lines.append(f'<polyline fill="none" stroke="#93C5FD" stroke-width="1.3" opacity="0.85" points="{_polyline(spts)}"/>')

        # Normal Temp black dashed
        nt, nv = traces[normal_cycle_idx]["tp"]
        nm = (nt >= x_min) & (nt <= x_max) & np.isfinite(nv)
        npts = [(mpx(float(t)), mpy(float(v))) for t, v in zip(nt[nm], nv[nm], strict=True)]
        lines.append(f'<polyline fill="none" stroke="{NORMAL_COLOR}" stroke-width="2.2" stroke-dasharray="6,3" points="{_polyline(npts)}"/>')

        # This Leak Temp solid colored
        lt, lv = traces[cidx]["tp"]
        lm = (lt >= x_min) & (lt <= x_max) & np.isfinite(lv)
        lpts = [(mpx(float(t)), mpy(float(v))) for t, v in zip(lt[lm], lv[lm], strict=True)]
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{_polyline(lpts)}"/>')

        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.1"/>')
        if idx_i // 3 == 1:
            lines.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 34}" text-anchor="middle" class="axis-label">Time from Cure Start (s)</text>')
        if idx_i % 3 == 0:
            lines.append(f'<text x="24" y="{py0 + ph / 2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 24 {py0 + ph / 2:.1f})">Leak Temp (degC)</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def generate_cu308_all_phases_figures(
    project_root: Path,
    out_3ch: Path,
    out_grid: Path,
    normal_cycle_idx: int = 1376,
    dpi: int = 150,
) -> tuple[Path, Path]:
    """Generate both 9-phase synchronized 3-channel overview and 3x2 leak-vs-normal grid."""
    interim = project_root / "data/interim/cu308"
    idx = pd.read_parquet(interim / "cu308_cycle_index.parquet")
    tp = pd.read_parquet(interim / "channels/TemperatureLeakyBladder_Actual.parquet")
    vl = pd.read_parquet(interim / "channels/PercentageControlValveOpenPressureInBladder_Actual.parquet")
    sp = pd.read_parquet(interim / "channels/PressureInBladder_Setpoint.parquet")

    tp_t, tp_v = tp["t_sec"].to_numpy(dtype=np.float64), tp["val"].to_numpy(dtype=np.float64)
    vl_t, vl_v = vl["t_sec"].to_numpy(dtype=np.float64), vl["val"].to_numpy(dtype=np.float64)
    sp_t, sp_v = sp["t_sec"].to_numpy(dtype=np.float64), sp["val"].to_numpy(dtype=np.float64)

    grid = np.arange(-50.0, 736.0, 2.0)
    next_starts = idx["meta_t_cure_start"].iloc[1:].tolist() + [float("inf")]
    norm_df = idx.loc[idx["target_leak"] == 0]
    tp_mat, vl_mat = [], []
    for row in norm_df.itertuples():
        pos_idx = int(row.Index)
        cap = min(row.meta_t_cure_end + 90.0, next_starts[pos_idx] - 2.0)
        lo, hi = np.searchsorted(tp_t, row.meta_t_cure_start - 60.0), np.searchsorted(tp_t, cap + 15.0)
        tt, tv = tp_t[lo:hi], tp_v[lo:hi]
        if len(tt) >= 2:
            q = row.meta_t_cure_start + grid
            interp_t = np.interp(q, tt, tv, left=np.nan, right=np.nan)
            interp_t[q > cap] = np.nan
            tp_mat.append(interp_t)
        vl_mat.append(_zoh_smooth(vl_t, vl_v, row.meta_t_cure_start, grid, cap, win=5))

    temp_band = (grid, np.nanpercentile(np.vstack(tp_mat), 5, axis=0), np.nanpercentile(np.vstack(tp_mat), 95, axis=0))
    valve_band = (grid, np.nanpercentile(np.vstack(vl_mat), 5, axis=0), np.nanpercentile(np.vstack(vl_mat), 95, axis=0))

    leak_ids = idx.loc[idx["target_leak"] == 1, "meta_cycle_idx"].tolist()
    leak_order = [c for c in (916, 1377, 1245, 2400, 1507, 783) if c in leak_ids]
    target_cycles = [normal_cycle_idx] + leak_order

    traces: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    summary_rows: list[dict[str, Any]] = []
    for cidx in target_cycles:
        row = idx.loc[idx["meta_cycle_idx"] == cidx].iloc[0]
        pos_idx = int(row.name)
        cap = min(row.meta_t_cure_end + 90.0, next_starts[pos_idx] - 2.0)
        lo_t, hi_t = np.searchsorted(tp_t, row.meta_t_cure_start - 50.0), np.searchsorted(tp_t, cap)
        tt, tv = tp_t[lo_t:hi_t] - row.meta_t_cure_start, tp_v[lo_t:hi_t]
        traces[cidx] = {
            "tp": (tt, tv),
            "sp": (grid, _zoh_smooth(sp_t, sp_v, row.meta_t_cure_start, grid, cap, win=1)),
            "vl": (grid, _zoh_smooth(vl_t, vl_v, row.meta_t_cure_start, grid, cap, win=5)),
        }
        lo0, hi0 = np.searchsorted(tp_t, row.meta_t_cure_end), np.searchsorted(tp_t, min(row.meta_t_cure_end + 35.0, cap))
        peak_0_35 = float(np.nanmax(tp_v[lo0:hi0])) if hi0 > lo0 else float("nan")
        r_hits = np.flatnonzero(tp_v[np.searchsorted(tp_t, row.meta_t_cure_end):hi_t] >= 75.0)
        t_ge75 = float(tp_t[np.searchsorted(tp_t, row.meta_t_cure_end) + r_hits[0]] - row.meta_t_cure_end) if len(r_hits) else float("nan")
        summary_rows.append({
            "cycle_idx": int(cidx),
            "is_normal": bool(cidx == normal_cycle_idx),
            "date_short": str(row.meta_start_dt)[5:16],
            "tag_short": "normal" if cidx == normal_cycle_idx else (f"+{t_ge75:.1f}s" if t_ge75 < 35 else "no P4A surge"),
            "peak_0_35": peak_0_35,
        })

    _render_svg_to_png(build_all_phases_3ch_svg(summary_rows, traces, valve_band, temp_band, normal_cycle_idx=normal_cycle_idx), out_3ch, dpi=dpi)
    _render_svg_to_png(build_each_leak_vs_normal_svg(summary_rows, traces, normal_cycle_idx=normal_cycle_idx), out_grid, dpi=dpi)
    return out_3ch, out_grid
