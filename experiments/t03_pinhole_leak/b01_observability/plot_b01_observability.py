"""Generate publication-grade T03-B01 First-Tire (T1) Observability Heatmap (SVG + PyMuPDF PNG).

Usage:
    python experiments/t03_pinhole_leak/b01_observability/plot_b01_observability.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "experiments" / "t03_pinhole_leak" / "results" / "b01" / "b01_first_tire_diagnosis.csv"
FIG_DIR = ROOT / "reports" / "figures" / "t03" / "b01"

COLS = [
    ("G1:p2_v_mean", "G1", "P2 Valve"),
    ("G1:t_to_10bar", "G1", "PressUp s"),
    ("G2:p3_std", "G2", "P3 Fluct"),
    ("G3:dt_max_20", "G3", "Exh 20s"),
    ("G3:dt_max_60", "G3", "Exh 60s"),
    ("G4:p4_min", "G4", "P4B Vac"),
    ("G4:dm_temp_avg", "G4", "DM AvgT"),
    ("Route:U1_FDI_Joint", "U1", "FDI"),
    ("Route:U2_Exh_SPE30", "U2", "SPE30"),
    ("Route:U2_Exh_SPE60", "U2", "SPE60"),
    ("Route:U2_Vac_SPE", "U2", "VacSPE"),
    ("Route:U2_Multi_Qplus", "U2", "Q+"),
    ("Route:U3_Conformal_Tippett", "U3", "MinP"),
]


def _interp_blue(v: float) -> str:
    """Map v in [0, 3.0] (-log10 top fraction) to restrained academic blue-slate palette."""
    t = max(0.0, min(1.0, v / 3.0))
    # White (#F8FAFC) -> Soft Blue (#93C5FD) -> Deep Navy (#1E3A8A)
    if t < 0.5:
        u = t * 2.0
        r = int(248 + u * (147 - 248))
        g = int(250 + u * (197 - 250))
        b = int(252 + u * (253 - 252))
    else:
        u = (t - 0.5) * 2.0
        r = int(147 + u * (30 - 147))
        g = int(197 + u * (58 - 197))
        b = int(253 + u * (138 - 253))
    return f"#{r:02X}{g:02X}{b:02X}"


def build_svg(rows: list[dict[str, str]]) -> str:
    left_w = 340
    cell_w = 88
    cell_h = 48
    top_h = 122
    bot_h = 58
    sum_w = 195
    right_w = 24
    grid_w = len(COLS) * cell_w
    width = left_w + grid_w + sum_w + right_w
    height = top_h + len(rows) * cell_h + bot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        '<style>',
        'text { font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }',
        '.title { font-size: 17px; font-weight: 700; fill: #0F172A; }',
        '.sub { font-size: 12px; fill: #475569; }',
        '.band { font-size: 11px; font-weight: 700; fill: #334155; }',
        '.hdr1 { font-size: 10px; font-weight: 700; fill: #64748B; }',
        '.hdr2 { font-size: 11px; font-weight: 600; fill: #0F172A; }',
        '.rowlbl { font-size: 11.5px; fill: #1E293B; }',
        '.sumlbl { font-size: 11px; fill: #334155; }',
        '.cell { font-size: 10.5px; }',
        '.hit { font-size: 9.5px; font-weight: 700; }',
        '</style>',
        '<text x="20" y="30" class="title">T03-B01 First-Tire (T1) Causal Observability Across 7 Local Presses (10 Pinhole Events)</text>',
        '<text x="20" y="50" class="sub">Zero-label blind streaming audit (21,454 cycles) | Cell = Full-Month Normal Top-% (lower = stronger) | [HIT] = Causal Single-Tire Alarm at alpha=0.005</text>',
    ]

    # Top group banners
    g14_x = left_w
    g14_w = 7 * cell_w
    u13_x = left_w + g14_w
    u13_w = 6 * cell_w
    parts.append(f'<rect x="{g14_x + 2}" y="64" width="{g14_w - 6}" height="20" fill="#F1F5F9" rx="3"/>')
    parts.append(f'<text x="{g14_x + g14_w / 2:.1f}" y="78" text-anchor="middle" class="band">Single Physical Channels (G1-G4)</text>')
    parts.append(f'<rect x="{u13_x + 4}" y="64" width="{u13_w - 6}" height="20" fill="#EFF6FF" rx="3"/>')
    parts.append(f'<text x="{u13_x + u13_w / 2:.1f}" y="78" text-anchor="middle" class="band">Zero-Label Unsupervised Routes (U1-U3)</text>')
    parts.append(f'<rect x="{left_w + grid_w + 10}" y="64" width="{sum_w - 10}" height="20" fill="#F8FAFC" rx="3"/>')
    parts.append(f'<text x="{left_w + grid_w + 10 + (sum_w - 10) / 2:.1f}" y="78" text-anchor="middle" class="band">Strongest T1 Signal</text>')

    # Two-line column headers
    for j, (_, grp, lbl) in enumerate(COLS):
        cx = left_w + j * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{top_h - 22}" text-anchor="middle" class="hdr1">{grp}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{top_h - 8}" text-anchor="middle" class="hdr2">{lbl}</text>')

    # Group separator line between physical channels (0..6) and routes (7..12)
    sep_x = left_w + 7 * cell_w
    parts.append(
        f'<line x1="{sep_x}" y1="64" x2="{sep_x}" y2="{top_h + len(rows) * cell_h + 4}" '
        f'stroke="#64748B" stroke-width="1.5" stroke-dasharray="4,3"/>'
    )

    # Rows
    for i, r in enumerate(rows):
        y0 = top_h + i * cell_h
        lbl = f"{r['event_id']}  ({r['loc']}, n={r['n_tires']}, al={r['plant_alarm']})"
        parts.append(f'<text x="{left_w - 12}" y="{y0 + cell_h / 2 + 4:.1f}" text-anchor="end" class="rowlbl">{lbl}</text>')

        for j, (ck, _, _) in enumerate(COLS):
            x0 = left_w + j * cell_w
            raw_p = r.get(f"{ck}__top_pct", "")
            hit = str(r.get(f"{ck}__hit5", "")).strip().lower() == "true"
            try:
                pv = float(raw_p)
                valid = math.isfinite(pv)
            except Exception:
                pv = float("nan")
                valid = False

            if valid:
                score_v = -math.log10(max(pv / 100.0, 1e-4))
                fill = _interp_blue(score_v)
                txt_col = "#FFFFFF" if score_v >= 1.85 else "#0F172A"
                stroke = "#D97706" if hit else "#E2E8F0"
                sw = "2.2" if hit else "0.8"
            else:
                fill = "#F1F5F9"
                txt_col = "#94A3B8"
                stroke = "#E2E8F0"
                sw = "0.8"

            parts.append(
                f'<rect x="{x0 + 1.5}" y="{y0 + 1.5}" width="{cell_w - 3}" height="{cell_h - 3}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="2"/>'
            )
            cx = x0 + cell_w / 2
            if valid:
                if hit:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 20}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 36}" text-anchor="middle" fill="#FEF08A" class="hit">[HIT]</text>')
                else:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
            else:
                parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">NA</text>')

        # Right-side summary column (strongest overall channel or route)
        bc = r.get("best_channel", "")
        bcp = r.get("best_channel_top_pct", "")
        br = r.get("best_route", "").replace("Route:", "")
        brp = r.get("best_route_top_pct", "")
        try:
            bcp_f = float(bcp)
            brp_f = float(brp)
            if brp_f < bcp_f:
                sum_txt = f"{br} ({brp_f:.2f}%)"
            else:
                sum_txt = f"{bc} ({bcp_f:.2f}%)"
        except Exception:
            sum_txt = f"{bc} ({bcp}%)"
        parts.append(f'<text x="{left_w + grid_w + 14}" y="{y0 + cell_h / 2 + 4:.1f}" text-anchor="start" class="sumlbl">{sum_txt}</text>')

    # Legend bar at bottom
    ly = top_h + len(rows) * cell_h + 24
    parts.append(f'<text x="20" y="{ly + 10}" class="sub">Shading: white (&gt;20% normal) to deep navy (&lt;=0.5% top tail); amber [HIT] = causal single-tire alarm at alpha=0.005; NA = sensor absent/clipped (A: 0-bar clipped, B/C: no prop. valve).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    svg_text = build_svg(rows)
    svg_path = FIG_DIR / "b01_first_tire_observability.svg"
    png_path = FIG_DIR / "b01_first_tire_observability.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    try:
        import pymupdf  # type: ignore[import-not-found]
        doc = pymupdf.open(str(svg_path))
        page = doc[0]
        pix = page.get_pixmap(dpi=200)
        pix.save(str(png_path))
        doc.close()
        print(f"Saved SVG + PNG: {png_path} ({pix.width}x{pix.height})")
    except Exception as exc:
        print(f"Saved SVG only ({svg_path}); PNG render skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
