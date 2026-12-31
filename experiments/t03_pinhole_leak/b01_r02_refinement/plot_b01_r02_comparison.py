"""Generate publication-grade T03-B01 R01 vs R02 First-Tire (T1) Comparison Heatmap (SVG + PyMuPDF PNG).

Usage:
    python experiments/t03_pinhole_leak/b01_r02_refinement/plot_b01_r02_comparison.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R01_CSV = ROOT / "experiments" / "t03_pinhole_leak" / "results" / "b01" / "b01_first_tire_diagnosis.csv"
R02_CSV = ROOT / "experiments" / "t03_pinhole_leak" / "results" / "b01_r02" / "b01_r02_first_tire_diagnosis.csv"
FIG_DIR = ROOT / "reports" / "figures" / "t03" / "b01_r02"

R01_COLS = [
    ("Route:U2_Multi_Qplus", "R01", "Q+"),
    ("Route:U2_Exh_SPE30", "R01", "SPE30"),
    ("Route:U2_Exh_SPE60", "R01", "SPE60"),
    ("Route:U3_Conformal_Tippett", "R01", "U3 MinP"),
]

R02_COLS = [
    ("R2_M1_DetrExh_RMS", "M1", "DetrRMS"),
    ("R2_M1_DetrExh_Peak", "M1", "DetrPeak"),
    ("R2_M1_DetrExh_FPCA", "M1", "DetrFPCA"),
    ("R2_TrackB_DetrExh", "M1", "TrackB"),
    ("R2_M2_Clean_Tippett", "M2+M3", "Tippett"),
    ("R2_M2_Clean_TruncFisher", "M2+M3", "TruncF"),
    ("R2_M2_Clean_Qplus", "M2+M3", "CleanQ+"),
]


def _interp_blue(v: float) -> str:
    t = max(0.0, min(1.0, v / 3.0))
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


def build_svg(r01_rows: list[dict[str, str]], r02_rows: list[dict[str, str]]) -> str:
    r01_map = {r["event_id"]: r for r in r01_rows}
    left_w = 340
    cell_w = 88
    cell_h = 48
    top_h = 122
    bot_h = 58
    sum_w = 210
    right_w = 24
    n_cols = len(R01_COLS) + len(R02_COLS)
    grid_w = n_cols * cell_w
    width = left_w + grid_w + sum_w + right_w
    height = top_h + len(r02_rows) * cell_h + bot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        "<style>",
        'text { font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }',
        ".title { font-size: 17px; font-weight: 700; fill: #0F172A; }",
        ".sub { font-size: 12px; fill: #475569; }",
        ".band { font-size: 11px; font-weight: 700; fill: #334155; }",
        ".hdr1 { font-size: 10px; font-weight: 700; fill: #64748B; }",
        ".hdr2 { font-size: 11px; font-weight: 600; fill: #0F172A; }",
        ".rowlbl { font-size: 11.5px; fill: #1E293B; }",
        ".sumlbl { font-size: 11px; fill: #1E293B; }",
        ".cell { font-size: 10.5px; }",
        ".hit { font-size: 9.5px; font-weight: 700; }",
        "</style>",
        '<text x="20" y="30" class="title">T03-B01 First-Tire (T1) Causal Observability: R01 Baseline vs R02 Refinement (M1 + M2 + M3)</text>',
        '<text x="20" y="50" class="sub">Zero-label blind streaming (7 presses, 21,454 cycles) | Cell = Normal Top-% (lower = stronger) | [HIT] = Causal Single-Tire Alarm at alpha=0.005</text>',
    ]

    r01_w = len(R01_COLS) * cell_w
    r02_w = len(R02_COLS) * cell_w
    parts.append(f'<rect x="{left_w + 2}" y="64" width="{r01_w - 6}" height="20" fill="#F1F5F9" rx="3"/>')
    parts.append(f'<text x="{left_w + r01_w / 2:.1f}" y="78" text-anchor="middle" class="band">R01 Baseline (Frozen)</text>')
    parts.append(f'<rect x="{left_w + r01_w + 4}" y="64" width="{r02_w - 6}" height="20" fill="#EFF6FF" rx="3"/>')
    parts.append(f'<text x="{left_w + r01_w + r02_w / 2:.1f}" y="78" text-anchor="middle" class="band">R02 Refined Zero-Label Routes (M3 RegimeNorm Cal)</text>')
    parts.append(f'<rect x="{left_w + grid_w + 10}" y="64" width="{sum_w - 10}" height="20" fill="#F8FAFC" rx="3"/>')
    parts.append(f'<text x="{left_w + grid_w + 10 + (sum_w - 10) / 2:.1f}" y="78" text-anchor="middle" class="band">Best Route Shift (R01 -&gt; R02)</text>')

    all_hdrs = [(g, l) for _, g, l in R01_COLS] + [(g, l) for _, g, l in R02_COLS]
    for j, (grp, lbl) in enumerate(all_hdrs):
        cx = left_w + j * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{top_h - 22}" text-anchor="middle" class="hdr1">{grp}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{top_h - 8}" text-anchor="middle" class="hdr2">{lbl}</text>')

    sep_x = left_w + r01_w
    parts.append(
        f'<line x1="{sep_x}" y1="64" x2="{sep_x}" y2="{top_h + len(r02_rows) * cell_h + 4}" '
        f'stroke="#475569" stroke-width="1.6" stroke-dasharray="4,3"/>'
    )

    for i, r2 in enumerate(r02_rows):
        y0 = top_h + i * cell_h
        ev_id = r2["event_id"]
        r1 = r01_map.get(ev_id, {})
        lbl = f"{ev_id}  ({r2['loc']}, n={r2['n_tires']}, al={r2['plant_alarm']})"
        parts.append(f'<text x="{left_w - 12}" y="{y0 + cell_h / 2 + 4:.1f}" text-anchor="end" class="rowlbl">{lbl}</text>')

        best_r1 = 100.0
        best_r2 = 100.0
        any_r2_hit = False

        # R01 cells
        for j, (ck, _, _) in enumerate(R01_COLS):
            x0 = left_w + j * cell_w
            raw_p = r1.get(f"{ck}__top_pct", "")
            hit = str(r1.get(f"{ck}__hit5", "")).strip().lower() == "true"
            try:
                pv = float(raw_p)
                valid = math.isfinite(pv)
            except Exception:
                pv = float("nan")
                valid = False
            if valid:
                best_r1 = min(best_r1, pv)
                score_v = -math.log10(max(pv / 100.0, 1e-4))
                fill = _interp_blue(score_v)
                txt_col = "#FFFFFF" if score_v >= 1.85 else "#0F172A"
                stroke = "#D97706" if hit else "#E2E8F0"
                sw = "2.2" if hit else "0.8"
            else:
                fill, txt_col, stroke, sw = "#F1F5F9", "#94A3B8", "#E2E8F0", "0.8"
            parts.append(f'<rect x="{x0 + 1.5}" y="{y0 + 1.5}" width="{cell_w - 3}" height="{cell_h - 3}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="2"/>')
            cx = x0 + cell_w / 2
            if valid:
                if hit:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 20}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 36}" text-anchor="middle" fill="#FEF08A" class="hit">[HIT]</text>')
                else:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
            else:
                parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">NA</text>')

        # R02 cells (M3 RegimeNorm Cal)
        for j2, (rk, _, _) in enumerate(R02_COLS):
            x0 = left_w + (len(R01_COLS) + j2) * cell_w
            raw_p = r2.get(f"{rk}__M3_pct", "")
            hit = str(r2.get(f"{rk}__M3_hit5", "")).strip().lower() == "true"
            try:
                pv = float(raw_p)
                valid = math.isfinite(pv)
            except Exception:
                pv = float("nan")
                valid = False
            if valid:
                best_r2 = min(best_r2, pv)
                if hit:
                    any_r2_hit = True
                score_v = -math.log10(max(pv / 100.0, 1e-4))
                fill = _interp_blue(score_v)
                txt_col = "#FFFFFF" if score_v >= 1.85 else "#0F172A"
                stroke = "#D97706" if hit else "#E2E8F0"
                sw = "2.2" if hit else "0.8"
            else:
                fill, txt_col, stroke, sw = "#F1F5F9", "#94A3B8", "#E2E8F0", "0.8"
            parts.append(f'<rect x="{x0 + 1.5}" y="{y0 + 1.5}" width="{cell_w - 3}" height="{cell_h - 3}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="2"/>')
            cx = x0 + cell_w / 2
            if valid:
                if hit:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 20}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 36}" text-anchor="middle" fill="#FEF08A" class="hit">[HIT]</text>')
                else:
                    parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">{pv:.2f}%</text>')
            else:
                parts.append(f'<text x="{cx:.1f}" y="{y0 + 28}" text-anchor="middle" fill="{txt_col}" class="cell">NA</text>')

        tag = " [R02 HIT]" if any_r2_hit else ""
        sum_txt = f"{best_r1:.2f}% -&gt; {best_r2:.2f}%{tag}"
        parts.append(f'<text x="{left_w + grid_w + 14}" y="{y0 + cell_h / 2 + 4:.1f}" text-anchor="start" class="sumlbl">{sum_txt}</text>')

    ly = top_h + len(r02_rows) * cell_h + 24
    parts.append('<text x="20" y="' + str(ly + 10) + '" class="sub">Shading: white (&gt;20% normal) to deep navy (&lt;=0.5% top tail); amber [HIT] = causal single-tire alarm at alpha=0.005 (M3 RegimeNorm Cal for R02).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with R01_CSV.open("r", encoding="utf-8") as f:
        r01_rows = list(csv.DictReader(f))
    with R02_CSV.open("r", encoding="utf-8") as f:
        r02_rows = list(csv.DictReader(f))
    svg_text = build_svg(r01_rows, r02_rows)
    svg_path = FIG_DIR / "b01_r02_vs_r01_first_tire.svg"
    png_path = FIG_DIR / "b01_r02_vs_r01_first_tire.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    try:
        import pymupdf  # type: ignore[import-not-found]
        doc = pymupdf.open(str(svg_path))
        pix = doc[0].get_pixmap(dpi=200)
        pix.save(str(png_path))
        doc.close()
        print(f"Saved SVG + PNG: {png_path} ({pix.width}x{pix.height})")
    except Exception as exc:
        print(f"Saved SVG only ({svg_path}); PNG render skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
