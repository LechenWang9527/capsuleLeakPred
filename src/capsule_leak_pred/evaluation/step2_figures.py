"""Publication-grade SVG -> PyMuPDF PNG figures for Step 2 evaluation."""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import pymupdf


def _render_svg_to_png(svg_text: str, out_path: Path, dpi: int) -> Tuple[int, int]:
    """Rasterize SVG markup onto a crisp white background PNG using PyMuPDF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(out_path))
    dims = (int(pix.width), int(pix.height))
    doc.close()
    return dims


def _svg_header(width: int, height: int, bg: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{bg}"/>',
        "<style>",
        '  text { font-family: Arial, Helvetica, "Microsoft YaHei", sans-serif; fill: #0f172a; }',
        "  .title { font-size: 20px; font-weight: 700; }",
        "  .subtitle { font-size: 13px; fill: #475569; }",
        "  .panel-title { font-size: 15px; font-weight: 700; }",
        "  .axis-label { font-size: 12px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 11px; fill: #475569; }",
        "  .legend { font-size: 11px; fill: #1e293b; }",
        "  .val { font-size: 10px; font-weight: 600; }",
        "</style>",
    ]


def build_fig1_shift_and_causal(
    comp_df: pd.DataFrame,
    window_df: pd.DataFrame,
    pal: Mapping[str, str],
) -> str:
    """Figure 1: Post-12/04 false-alarm suppression and window K sensitivity."""
    w, h = 1360, 620
    lines = _svg_header(w, h, pal["bg"])
    lines.append(
        '<text x="48" y="42" class="title">CU412 Step 2: Post-12/04 Shift False-Alarm Suppression &amp; Window K Sensitivity</text>'
    )
    lines.append(
        '<text x="48" y="64" class="subtitle">All thresholds calibrated strictly on pre-December cycles (N = 2,836); evaluated out-of-sample on Dec 04-09 normal cycles (N = 404)</text>'
    )

    # Panel A: Grouped bar chart of Dec-Post04 FA% for top 6 shift-sensitive features
    px0, py0, pw, ph = 225, 160, 470, 375
    lines.append('<text x="48" y="98" class="panel-title">A. Dec 04-09 False-Alarm Exceedance (&gt; Nov q99)</text>')
    target_feats = [
        ("temp_P4B_mean_c", "P4B Mean Temp"),
        ("temp_P4A_rise_c", "P4A Exhaust Rise"),
        ("temp_B_min_c", "Bump Min Temp"),
        ("temp_P4A_peak_c", "P4A Peak Temp"),
        ("pressure_P4A_decay_to_zero_floor_s", "P4A Decay Time"),
        ("temp_P2B_mean_c", "P2B Steady Temp"),
    ]
    modes = [
        ("ABS", "Absolute (Raw)", pal["vermilion"]),
        ("ROBUST_Z", "Causal Robust-Z (K=10)", pal["sky"]),
        ("DELTA", "Causal Delta (K=10)", pal["orange"]),
        ("DUAL_GATE", "Dual-Gate (K=10)", pal["bluish_green"]),
    ]
    x_max = 80.0
    for tick in (0, 20, 40, 60, 80):
        tx = px0 + (tick / x_max) * pw
        lines.append(f'<line x1="{tx:.1f}" y1="{py0}" x2="{tx:.1f}" y2="{py0 + ph}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="tick">{tick}%</text>')
    lines.append(f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{px0 + pw / 2}" y="{py0 + ph + 42}" text-anchor="middle" class="axis-label">Dec 04-09 Nominal Normal Cycles Exceeding Nov q99 (%)</text>')

    group_h = ph / len(target_feats)
    bar_h = 11.0
    for gi, (feat_key, label) in enumerate(target_feats):
        gy = py0 + gi * group_h + 10.0
        lines.append(f'<text x="{px0 - 10}" y="{gy + 27:.1f}" text-anchor="end" class="axis-label">{escape(label)}</text>')
        for mi, (m_key, _, col) in enumerate(modes):
            sub = comp_df[(comp_df["feature"] == feat_key) & (comp_df["mode"] == m_key) & (comp_df["window_k"].isin([0, 10]))]
            val = float(sub["fa_dec_post04_pct"].iloc[0]) if not sub.empty else 0.0
            bw = max(1.0, (min(val, x_max) / x_max) * pw)
            by = gy + mi * (bar_h + 2.5)
            lines.append(f'<rect x="{px0}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{col}" rx="1.5"/>')
            lines.append(f'<text x="{px0 + bw + 5:.1f}" y="{by + 9:.1f}" class="val">{val:.2f}%</text>')

    # Legend for Panel A (clean 2x2 grid below title)
    lx, ly = 165, 114
    for mi, (_, m_lbl, col) in enumerate(modes):
        col_i = mi % 2
        row_i = mi // 2
        cx_l = lx + col_i * 225
        cy_l = ly + row_i * 19
        lines.append(f'<rect x="{cx_l}" y="{cy_l}" width="11" height="11" fill="{col}" rx="1.5"/>')
        lines.append(f'<text x="{cx_l + 16}" y="{cy_l + 10}" class="legend">{escape(m_lbl)}</text>')

    # Panel B: Window K sensitivity (Mean Dec04 FA% vs Rank-1 Temp Features)
    bx0, by0, bw_p, bh_p = 820, 160, 485, 375
    lines.append('<text x="765" y="98" class="panel-title">B. Rolling Window K &amp; Mode Comparison (16 Delta Bases)</text>')
    lines.append('<text x="765" y="118" class="subtitle">Valid coverage = 92.15% identically for K=5/10/20 (275 cycles in k&lt;3 blind zone)</text>')

    cat_specs = [
        ("ABS", 0, "ABS"),
        ("ROBUST_Z", 5, "RZ-5"),
        ("ROBUST_Z", 10, "RZ-10"),
        ("ROBUST_Z", 20, "RZ-20"),
        ("DUAL_GATE", 5, "DG-5"),
        ("DUAL_GATE", 10, "DG-10"),
        ("DUAL_GATE", 20, "DG-20"),
    ]
    y_max_fa = 15.0
    for tick in (0, 3, 6, 9, 12, 15):
        ty = by0 + bh_p - (tick / y_max_fa) * bh_p
        lines.append(f'<line x1="{bx0}" y1="{ty:.1f}" x2="{bx0 + bw_p}" y2="{ty:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{bx0 - 8}" y="{ty + 4:.1f}" text-anchor="end" class="tick">{tick}%</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0 + bh_p}" x2="{bx0 + bw_p}" y2="{by0 + bh_p}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh_p}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{bx0 - 46}" y="{by0 + bh_p / 2}" text-anchor="middle" transform="rotate(-90 {bx0 - 46} {by0 + bh_p / 2})" class="axis-label">Mean Dec 04-09 False-Alarm Rate (%)</text>')

    slot_w = bw_p / len(cat_specs)
    for ci, (m_key, k_val, lbl) in enumerate(cat_specs):
        sub = window_df[(window_df["mode"] == m_key) & (window_df["window_k"] == k_val)]
        fa_val = float(sub["mean_fa_dec_post04_pct"].iloc[0]) if not sub.empty else 0.0
        rk1 = int(sub["rank1_leak_features_temp"].iloc[0]) if not sub.empty else 0
        col = pal["vermilion"] if m_key == "ABS" else (pal["sky"] if m_key == "ROBUST_Z" else pal["bluish_green"])
        bar_w = 34.0
        cx = bx0 + ci * slot_w + slot_w / 2
        bar_height = max(2.0, (min(fa_val, y_max_fa) / y_max_fa) * bh_p)
        top_y = by0 + bh_p - bar_height
        lines.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top_y:.1f}" width="{bar_w}" height="{bar_height:.1f}" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{top_y - 16:.1f}" text-anchor="middle" class="val">{fa_val:.2f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{top_y - 4:.1f}" text-anchor="middle" class="tick">R1:{rk1}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by0 + bh_p + 18}" text-anchor="middle" class="tick">{escape(lbl)}</text>')

    lines.append(f'<text x="{bx0 + bw_p / 2}" y="{by0 + bh_p + 42}" text-anchor="middle" class="axis-label">Mode / Window K (R1: Leak Rank #1 Count; ABS N=3,501, Rolling N=3,225-3,226)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_fig2_outlier_phenotypes(
    df: pd.DataFrame,
    breakdown_df: pd.DataFrame,
    pal: Mapping[str, str],
) -> str:
    """Figure 2: MAD-floor collapse vs genuine drift scatter + phenotype breakdown."""
    w, h = 1360, 620
    lines = _svg_header(w, h, pal["bg"])
    lines.append('<text x="48" y="42" class="title">CU412 Step 2: Normal Outlier Phenotypes &amp; Scale-Floor Collapse Diagnostics</text>')
    lines.append('<text x="48" y="64" class="subtitle">Physical delta isolates true leak cleanly, while 0.03 C MAD-floor collapse inflates z-scores (Cycle 3 survives fixed Dual-Gate)</text>')

    # Panel A: Scatter of temp_P2B_mean_c__delta_k10 (x) vs temp_P2B_mean_c__robust_z_k10 (y)
    px0, py0, pw, ph = 110, 120, 560, 410
    lines.append('<text x="48" y="102" class="panel-title">A. Physical Delta vs Robust-Z on P2B Steady Temperature (K=10)</text>')
    x_min, x_max = -5.0, 30.0
    y_min, y_max = -24.0, 105.0

    def _map_xy(xv: float, yv: float) -> Tuple[float, float]:
        sx = px0 + (max(x_min, min(x_max, xv)) - x_min) / (x_max - x_min) * pw
        sy = py0 + ph - (max(y_min, min(y_max, yv)) - y_min) / (y_max - y_min) * ph
        return sx, sy

    for xt in (-5, 0, 5, 10, 15, 20, 25, 30):
        sx, _ = _map_xy(float(xt), y_min)
        lines.append(f'<line x1="{sx:.1f}" y1="{py0}" x2="{sx:.1f}" y2="{py0 + ph}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{sx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="tick">{xt}</text>')
    for yt in (-20, 0, 20, 40, 60, 80, 100):
        _, sy = _map_xy(x_min, float(yt))
        lines.append(f'<line x1="{px0}" y1="{sy:.1f}" x2="{px0 + pw}" y2="{sy:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{px0 - 8}" y="{sy + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')

    lines.append(f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{px0 + pw / 2}" y="{py0 + ph + 42}" text-anchor="middle" class="axis-label">temp_P2B_mean_c__delta_k10 (deg C vs Past-10 Median)</text>')
    lines.append(f'<text x="{px0 - 44}" y="{py0 + ph / 2}" text-anchor="middle" transform="rotate(-90 {px0 - 44} {py0 + ph / 2})" class="axis-label">temp_P2B_mean_c__robust_z_k10</text>')

    # Highlight dual-gate delta cutoff line at tau_delta = max(Nov q95, floor)
    nov_dl = df.loc[(pd.to_datetime(df["meta_start_dt"]) < "2026-12-01") & (df["target_leak"] == 0), "temp_P2B_mean_c__delta_k10"].dropna()
    tau_p2b = max(float(np.quantile(nov_dl, 0.95)), 1.0)
    gx, _ = _map_xy(tau_p2b, 0.0)
    lines.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{pal["orange"]}" stroke-dasharray="5,4" stroke-width="1.4"/>')
    lines.append(f'<text x="{gx + 6:.1f}" y="{py0 + 18}" class="tick" style="fill:{pal["orange"]}">Dual-Gate floor (+{tau_p2b:.2f} C)</text>')

    sub_df = df.dropna(subset=["temp_P2B_mean_c__delta_k10", "temp_P2B_mean_c__robust_z_k10"])
    norm_sub = sub_df[sub_df["target_leak"] == 0]
    # Subsample steady dense core deterministically for clean SVG size while plotting all top outliers
    outlier_mask = (norm_sub["temp_P2B_mean_c__robust_z_k10"].abs() >= 4.0) | (norm_sub["temp_P2B_mean_c__delta_k10"].abs() >= 1.8)
    core_sub = norm_sub[~outlier_mask].iloc[::5]
    for _, r in core_sub.iterrows():
        sx, sy = _map_xy(float(r["temp_P2B_mean_c__delta_k10"]), float(r["temp_P2B_mean_c__robust_z_k10"]))
        lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.1" fill="{pal["navy"]}" fill-opacity="0.28"/>')
    for _, r in norm_sub[outlier_mask].iterrows():
        sx, sy = _map_xy(float(r["temp_P2B_mean_c__delta_k10"]), float(r["temp_P2B_mean_c__robust_z_k10"]))
        col = pal["orange"] if float(r["temp_P2B_mean_c__robust_z_k10"]) >= 8.2 else pal["sky"]
        lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.4" fill="{col}" fill-opacity="0.78" stroke="#ffffff" stroke-width="0.5"/>')

    # Annotate top normal MAD collapse spike and confirmed leak
    top_norm = norm_sub.loc[norm_sub["temp_P2B_mean_c__robust_z_k10"].idxmax()]
    tx, ty = _map_xy(float(top_norm["temp_P2B_mean_c__delta_k10"]), float(top_norm["temp_P2B_mean_c__robust_z_k10"]))
    lines.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5.5" fill="none" stroke="{pal["orange"]}" stroke-width="1.8"/>')
    lines.append(f'<text x="{tx + 10:.1f}" y="{ty + 4:.1f}" class="val">Cycle {int(top_norm["meta_cycle_idx"])} (scale=0.03 C: z={float(top_norm["temp_P2B_mean_c__robust_z_k10"]):.1f}, dl=+{float(top_norm["temp_P2B_mean_c__delta_k10"]):.2f} C, survives Dual-Gate)</text>')

    leak_sub = sub_df[sub_df["target_leak"] == 1]
    if not leak_sub.empty:
        lr = leak_sub.iloc[0]
        lx_p, ly_p = _map_xy(float(lr["temp_P2B_mean_c__delta_k10"]), float(lr["temp_P2B_mean_c__robust_z_k10"]))
        lines.append(f'<polygon points="{lx_p:.1f},{ly_p - 7:.1f} {lx_p + 7:.1f},{ly_p + 5:.1f} {lx_p - 7:.1f},{ly_p + 5:.1f}" fill="{pal["vermilion"]}" stroke="#0f172a" stroke-width="0.9"/>')
        lines.append(f'<text x="{lx_p - 12:.1f}" y="{ly_p - 12:.1f}" text-anchor="end" class="val" style="fill:{pal["vermilion"]}">X/ Leak (+{float(lr["temp_P2B_mean_c__delta_k10"]):.2f} C, z={float(lr["temp_P2B_mean_c__robust_z_k10"]):.1f})</text>')

    # Panel B: Phenotype Breakdown horizontal bars (NOV vs DEC)
    bx0, by0, bw_p, bh_p = 930, 152, 360, 380
    lines.append('<text x="740" y="98" class="panel-title">B. Flagged Normal Cycle Root-Cause Breakdown (All 16 Probes)</text>')
    max_cnt = max(10, int(breakdown_df["flagged_count"].max() * 1.15))
    for tick_i in range(5):
        val = int(round(max_cnt * tick_i / 4))
        tx = bx0 + (val / max_cnt) * bw_p
        lines.append(f'<line x1="{tx:.1f}" y1="{by0}" x2="{tx:.1f}" y2="{by0 + bh_p}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{by0 + bh_p + 18}" text-anchor="middle" class="tick">{val}</text>')
    lines.append(f'<line x1="{bx0}" y1="{by0 + bh_p}" x2="{bx0 + bw_p}" y2="{by0 + bh_p}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh_p}" stroke="{pal["slate"]}" stroke-width="1.2"/>')

    row_h = bh_p / max(1, len(breakdown_df))
    for idx, r in breakdown_df.reset_index(drop=True).iterrows():
        ry = by0 + idx * row_h + 16.0
        nov_c = int(r["nov_count"])
        dec_c = int(r["dec_count"])
        tot_c = int(r["flagged_count"])
        sh = float(r["share_of_flagged_pct"])
        nw = (nov_c / max_cnt) * bw_p
        dw = (dec_c / max_cnt) * bw_p
        lines.append(f'<text x="{bx0 - 10}" y="{ry + 16:.1f}" text-anchor="end" class="axis-label">{escape(str(r["phenotype"]))}</text>')
        if nw > 0:
            lines.append(f'<rect x="{bx0}" y="{ry:.1f}" width="{nw:.1f}" height="22" fill="{pal["navy"]}" rx="1.5"/>')
        if dw > 0:
            lines.append(f'<rect x="{bx0 + nw:.1f}" y="{ry:.1f}" width="{dw:.1f}" height="22" fill="{pal["orange"]}" rx="1.5"/>')
        lines.append(f'<text x="{bx0 + nw + dw + 6:.1f}" y="{ry + 15:.1f}" class="val">{tot_c} ({sh:.1f}%)</text>')

    lines.append(f'<rect x="{bx0}" y="{by0 - 30}" width="11" height="11" fill="{pal["navy"]}"/>')
    lines.append(f'<text x="{bx0 + 16}" y="{by0 - 20}" class="legend">November (Cal-Nov)</text>')
    lines.append(f'<rect x="{bx0 + 175}" y="{by0 - 30}" width="11" height="11" fill="{pal["orange"]}"/>')
    lines.append(f'<text x="{bx0 + 191}" y="{by0 - 20}" class="legend">December (Incl. Post-12/04)</text>')
    lines.append(f'<text x="{bx0 + bw_p / 2}" y="{by0 + bh_p + 42}" text-anchor="middle" class="axis-label">Flagged Normal Cycles (Count &amp; Share)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_fig3_p4b_and_rank(
    df: pd.DataFrame,
    comp_df: pd.DataFrame,
    p4b_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    pal: Mapping[str, str],
) -> str:
    """Figure 3: P4B vacuum drift/inversion trajectory & Leak Rank across stages."""
    w, h = 1360, 620
    lines = _svg_header(w, h, pal["bg"])
    lines.append('<text x="48" y="42" class="title">CU412 Step 2: P4B (Vacuum) Behavior, Regime Inversion &amp; Stage-Wise Leak Rank</text>')
    lines.append('<text x="48" y="64" class="subtitle">P4A and steady high/mid pressure stages isolate the leak at Rank #1; P4B exhibits post-12/04 upward drift and downward early-rise inversion</text>')

    # Panel A: Trajectory across Nov median, Dec-Post04 median, t-3, t-2, t-1, LEAK_t0
    px0, py0, pw, ph = 105, 155, 520, 375
    lines.append('<text x="48" y="98" class="panel-title">A. Temperature Trajectory into Vacuum Phase (B &amp; P4B)</text>')
    dt = pd.to_datetime(df["meta_start_dt"])
    nov = df[(dt < "2026-12-01") & (df["target_leak"] == 0)]
    dec04 = df[(dt >= "2026-12-04") & (df["target_leak"] == 0)]
    x_labels = ["Nov Med", "Dec04 Med", "t-3", "t-2", "t-1", "LEAK t0"]

    series_specs = [
        ("temp_B_min_c", "temp_B_min_c (B Start / Carryover)", pal["vermilion"]),
        ("temp_P4B_mean_c", "temp_P4B_mean_c (Vacuum Mean)", pal["navy"]),
        ("temp_P4B_early_rise_c", "temp_P4B_early_rise_c (First 30s Rise)", pal["bluish_green"]),
    ]
    y_min, y_max = -5.0, 125.0
    for yt in (0, 25, 50, 75, 100, 120):
        sy = py0 + ph - (yt - y_min) / (y_max - y_min) * ph
        lines.append(f'<line x1="{px0}" y1="{sy:.1f}" x2="{px0 + pw}" y2="{sy:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{px0 - 8}" y="{sy + 4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    lines.append(f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{px0 - 44}" y="{py0 + ph / 2}" text-anchor="middle" transform="rotate(-90 {px0 - 44} {py0 + ph / 2})" class="axis-label">Temperature / Rise Magnitude (deg C)</text>')

    xs = [px0 + 40 + i * ((pw - 80) / (len(x_labels) - 1)) for i in range(len(x_labels))]
    for xi, xl in zip(xs, x_labels):
        lines.append(f'<text x="{xi:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="tick">{escape(xl)}</text>')

    for si, (col_name, leg_label, color) in enumerate(series_specs):
        pts_y = [float(nov[col_name].median()), float(dec04[col_name].median())]
        for pos in ("t-3", "t-2", "t-1", "LEAK_t0"):
            sub_p = pred_df[pred_df["rel_position"] == pos]
            pts_y.append(float(sub_p[col_name].iloc[0]) if not sub_p.empty else float("nan"))
        coord_pts: List[Tuple[float, float, float]] = []
        for xi, yv in zip(xs, pts_y):
            if math.isfinite(yv):
                sy = py0 + ph - (max(y_min, min(y_max, yv)) - y_min) / (y_max - y_min) * ph
                coord_pts.append((xi, sy, yv))
        poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _ in coord_pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
        for idx_p, (cx, cy, yv) in enumerate(coord_pts):
            r = 5.5 if idx_p == len(coord_pts) - 1 else 3.8
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            if idx_p in (0, 1, len(coord_pts) - 1):
                if idx_p == len(coord_pts) - 1 and si == 0:
                    lines.append(f'<text x="{cx - 12:.1f}" y="{cy + 16:.1f}" text-anchor="end" class="val" style="fill:{color}">{yv:.1f} (B min)</text>')
                elif idx_p == len(coord_pts) - 1 and si == 1:
                    lines.append(f'<text x="{cx:.1f}" y="{cy - 11:.1f}" text-anchor="middle" class="val" style="fill:{color}">{yv:.1f} (P4B)</text>')
                elif idx_p == 1 and si == 1:
                    lines.append(f'<text x="{cx + 22:.1f}" y="{cy + 14:.1f}" text-anchor="middle" class="val" style="fill:{color}">{yv:.1f}</text>')
                else:
                    lines.append(f'<text x="{cx:.1f}" y="{cy - 10:.1f}" text-anchor="middle" class="val" style="fill:{color}">{yv:.1f}</text>')

        lx = px0 + si * 185
        lines.append(f'<line x1="{lx}" y1="{py0 - 30}" x2="{lx + 18}" y2="{py0 - 30}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 22}" y="{py0 - 26}" class="legend">{escape(col_name)}</text>')

    # Panel B: Log-scale Leak Rank across key stage features (1 = Best)
    rx0, ry0, rw, rh = 890, 155, 410, 375
    lines.append('<text x="700" y="98" class="panel-title">B. Leak Separation Rank Among Valid Cycles</text>')
    stage_feats = [
        ("temp_P2B_mean_c", "P2B Steady Temp"),
        ("temp_P3B_mean_c", "P3B Mid Temp"),
        ("temp_P4A_rise_c", "P4A Exhaust Rise"),
        ("temp_P4A_peak_c", "P4A Exhaust Peak"),
        ("temp_B_min_c", "B Entry Min Temp"),
        ("temp_P4B_mean_c", "P4B Vacuum Mean"),
        ("temp_P4B_early_rise_c", "P4B 30s Rise (2-sided)"),
    ]
    log_max = math.log10(3501.0)
    for rk_t in (1, 10, 100, 1000, 3500):
        tx = rx0 + (math.log10(max(1.0, float(rk_t))) / log_max) * rw
        lines.append(f'<line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0 + rh}" stroke="{pal["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ry0 + rh + 18}" text-anchor="middle" class="tick">#{rk_t}</text>')
    lines.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0 + rh}" stroke="{pal["slate"]}" stroke-width="1.2"/>')
    lines.append(f'<text x="{rx0 + rw / 2}" y="{ry0 + rh + 42}" text-anchor="middle" class="axis-label">Leak Descending Rank (ABS N=3,499-3,501; Rolling N=3,225-3,226)</text>')

    row_step = rh / len(stage_feats)
    rank_modes = [
        ("ABS", "ABS", pal["vermilion"]),
        ("ROBUST_Z", "Robust-Z (K=10)", pal["sky"]),
        ("DELTA", "Delta (K=10)", pal["bluish_green"]),
    ]
    for fi, (f_key, f_lbl) in enumerate(stage_feats):
        fy = ry0 + fi * row_step + 8.0
        lines.append(f'<text x="{rx0 - 10}" y="{fy + 22:.1f}" text-anchor="end" class="axis-label">{escape(f_lbl)}</text>')
        for mi, (m_key, _, col) in enumerate(rank_modes):
            sub = comp_df[(comp_df["feature"] == f_key) & (comp_df["mode"] == m_key) & (comp_df["window_k"].isin([0, 10]))]
            rk = int(sub["leak_rank"].iloc[0]) if not sub.empty else 1
            bw = max(6.0, (math.log10(max(1, rk)) / log_max) * rw) if rk > 1 else 8.0
            by = fy + mi * 11.5
            lines.append(f'<rect x="{rx0}" y="{by:.1f}" width="{bw:.1f}" height="9.5" fill="{col}" rx="1.5"/>')
            lines.append(f'<text x="{rx0 + bw + 5:.1f}" y="{by + 8:.1f}" class="val">#{rk}</text>')

    for mi, (_, m_lbl, col) in enumerate(rank_modes):
        off = mi * 140
        lines.append(f'<rect x="{rx0 + off}" y="{ry0 - 30}" width="11" height="11" fill="{col}" rx="1.5"/>')
        lines.append(f'<text x="{rx0 + off + 15}" y="{ry0 - 20}" class="legend">{escape(m_lbl)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def render_step2_figures(
    results: Mapping[str, Any],
    cfg: Mapping[str, Any],
    project_root: Path,
) -> Dict[str, str]:
    """Render all three Step 2 PNG figures under reports/figures/."""
    fig_dir = project_root / str(cfg["outputs"]["figures_dir"])
    dpi = int(cfg["plotting"]["dpi"])
    pal = cfg["plotting"]["palette"]

    f1 = fig_dir / "cu412_step2_v1_fig1_shift_and_causal_comparison.png"
    f2 = fig_dir / "cu412_step2_v1_fig2_normal_outlier_phenotypes.png"
    f3 = fig_dir / "cu412_step2_v1_fig3_p4b_vacuum_and_delta_separation.png"

    _render_svg_to_png(build_fig1_shift_and_causal(results["comp_df"], results["window_df"], pal), f1, dpi)
    _render_svg_to_png(build_fig2_outlier_phenotypes(results["df"], results["breakdown_df"], pal), f2, dpi)
    _render_svg_to_png(
        build_fig3_p4b_and_rank(results["df"], results["comp_df"], results["p4b_df"], results["pred_df"], pal),
        f3,
        dpi,
    )
    return {
        "fig1": str(f1.relative_to(project_root)).replace("\\", "/"),
        "fig2": str(f2.relative_to(project_root)).replace("\\", "/"),
        "fig3": str(f3.relative_to(project_root)).replace("\\", "/"),
    }
