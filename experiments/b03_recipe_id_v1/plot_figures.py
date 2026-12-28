"""Generate publication-grade SVG + PNG figures for B03 (8-machine ablation,
recipe threshold dynamics, 27-event physical safety margin & 4 stress tests).

Strict academic/engineering style per AGENTS.md:
- White background, muted Okabe-Ito colorblind-safe palette, zero decorative clutter.
- Outputs SVG and 2x PNG via PyMuPDF to reports/figures/b03_recipe_id_v1/.
"""

from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pymupdf

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
RES_DIR = EXP_DIR / "results"
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "b03_recipe_id_v1"

C_DARK = "#0F172A"
C_SLATE = "#475569"
C_GRID = "#E2E8F0"
C_FRAME = "#CBD5E1"
C_GRAY = "#94A3B8"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_RED = "#B91C1C"

RECIPE_BANDS = ["#F8FAFC", "#EFF6FF", "#FEFCE8", "#F0FDF4"]


def _poly(pts: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _render(svg_text: str, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_p = OUT_DIR / f"{stem}.svg"
    png_p = OUT_DIR / f"{stem}.png"
    svg_p.write_text(svg_text, encoding="utf-8")
    doc = pymupdf.open(str(svg_p))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(png_p))
    doc.close()
    print(f"Saved {svg_p.name} + {png_p.name} ({pix.width}x{pix.height} px)")


def _header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        "<style>",
        '  text { font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif; fill: #0F172A; }',
        "  .title { font-size: 20px; font-weight: 700; }",
        "  .sub { font-size: 12.5px; fill: #475569; }",
        "  .ptitle { font-size: 13.5px; font-weight: 700; fill: #0F172A; }",
        "  .axlbl { font-size: 11.5px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 10.5px; fill: #475569; }",
        "  .anno { font-size: 10.5px; fill: #1E293B; }",
        "  .anno-sm { font-size: 9.8px; fill: #334155; }",
        "  .legend { font-size: 11px; fill: #0F172A; }",
        "</style>",
        f'<text x="48" y="34" class="title">{escape(title)}</text>',
        f'<text x="48" y="55" class="sub">{escape(subtitle)}</text>',
    ]


def build_fig1_8machine_ablation() -> str:
    df8 = pd.read_csv(RES_DIR / "b03_8machine_ablation.csv")
    df5 = pd.read_csv(RES_DIR / "b03_5machine_comparison.csv")

    W, H = 1600, 1080
    lines = _header(
        W, H,
        "B03 八台机单因子消融总览：配方分桶门槛 + 滚动换血重训 + 物理温升守卫",
        "老三机（CU109/119/308，20 起历史真漏）+ 新五多配方机（CU914/920/214/421/511，7 起新非沙眼真漏）；四件套首次实现 8/8 全部压进 <= 2.64‰ 且零丢首胎",
    )

    # ===== Panel A (Top, full width): 8-machine FA rate comparison =====
    ax0, ay0, aw, ah = 88, 122, 1464, 372
    ax1, ay1 = ax0 + aw, ay0 + ah
    lines.append(f'<text x="{ax0}" y="{ay0-10}" class="ptitle">A. 八台机正常参考误报率单因子消融对照（‰；纵轴封顶 15‰，超顶柱体标明真实值）</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    machines = ["CU109", "CU119", "CU308", "CU914", "CU920", "CU214", "CU421", "CU511"]
    arms_a = [
        ("M0_frozen_H0", C_GRAY, "M0 冻结 H0（老基线）"),
        ("M0_SegB_RiseFloor2p5C", C_ORANGE, "M0+SegB+RF2.5（无配方桶/无换血）"),
        ("R1_RecipeBucket_RiseFloor2p5C", C_BLUE, "R1 配方分桶+RF2.5（无换血）"),
        ("R3_Drift14d_W14d_RF_2p5C", C_TEAL, "R3 四件套（SegB+配方桶+漂移/14d+RF2.5）"),
    ]
    y_max_a = 15.0
    def mya(v: float) -> float:
        return ay1 - (min(v, y_max_a) / y_max_a) * ah

    # Cohort subtle background split
    split_x = ax0 + (3.0 / 8.0) * aw
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{split_x-ax0:.1f}" height="{ah}" fill="#F8FAFC"/>')
    lines.append(f'<line x1="{split_x:.1f}" y1="{ay0}" x2="{split_x:.1f}" y2="{ay1}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{(ax0+split_x)/2:.1f}" y="{ay0+18}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_SLATE}">老三机防退化回归（均单一配方，首胎均稳保 19/20）</text>')
    lines.append(f'<text x="{split_x + 260:.1f}" y="{ay0+18}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_BLUE}">新五台真实多配方切换机（12 次换配方，首胎稳保 5/7、事件 7/7）</text>')

    for yt in [0, 2.5, 5, 7.5, 10, 12.5, 15]:
        yy = mya(yt)
        lines.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt:g}</text>')
    y5 = mya(5.0)
    lines.append(f'<line x1="{ax0}" y1="{y5:.1f}" x2="{ax1}" y2="{y5:.1f}" stroke="{C_RED}" stroke-width="1.5" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{ax1-8}" y="{y5-6:.1f}" text-anchor="end" class="anno-sm" font-weight="700" style="fill:{C_RED}">{escape("单机红线 <= 5.0‰")}</text>')
    lines.append(f'<text x="32" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(ay0+ay1)/2:.1f})">正常参考误报率 (‰)</text>')

    gw = aw / len(machines)
    bw = 26.0
    for i, m in enumerate(machines):
        gx = ax0 + (i + 0.5) * gw
        for j, (ak, col, _) in enumerate(arms_a):
            sub = df8.loc[(df8["machine"] == m) & (df8["arm"] == ak)]
            val = float(sub["ref_fa_per_1000"].iloc[0]) if len(sub) else 0.0
            bx = gx + (j - 1.5) * (bw + 2.5)
            bh = max(ay1 - mya(val), 1.5 if val > 0 else 0.0)
            if bh > 0:
                lines.append(f'<rect x="{bx-bw/2:.1f}" y="{mya(val):.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}"/>')
            if val > y_max_a:
                lines.append(f'<rect x="{bx-24:.1f}" y="{ay0+4}" width="48" height="16" fill="#FFFFFF" fill-opacity="0.92"/>')
                lines.append(f'<text x="{bx:.1f}" y="{ay0+16}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_RED}">{val:.1f}‰↑</text>')
            elif j == 3 or val >= 4.0:
                tc = C_TEAL if j == 3 else (C_RED if val > 5.0 else C_SLATE)
                lbl_a = f"{val:.1f}" if (m == "CU421" and j in (1, 2)) else f"{val:.2f}"
                lines.append(f'<text x="{bx:.1f}" y="{mya(val)-5:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{tc}">{lbl_a}</text>')
        cov_m0 = float(df8.loc[(df8["machine"] == m) & (df8["arm"] == "M0_frozen_H0"), "cov_pct"].iloc[0])
        cov_r3 = float(df8.loc[(df8["machine"] == m) & (df8["arm"] == "R3_Drift14d_W14d_RF_2p5C"), "cov_pct"].iloc[0])
        lines.append(f'<text x="{gx:.1f}" y="{ay1+18}" text-anchor="middle" class="anno" font-weight="700">{m}</text>')
        cov_txt = f"覆盖 {cov_m0:.1f}%→{cov_r3:.1f}%" if abs(cov_r3 - cov_m0) > 0.3 else f"覆盖 {cov_r3:.1f}%"
        cov_col = C_TEAL if cov_r3 > cov_m0 + 1.0 else C_SLATE
        lines.append(f'<text x="{gx:.1f}" y="{ay1+33}" text-anchor="middle" class="anno-sm" style="fill:{cov_col}">{cov_txt}</text>')

    # Legend for Panel A evenly spaced with zero overlap
    leg_xs = [88, 345, 710, 1020]
    ly = 82
    for lx, (_, col, txt) in zip(leg_xs, arms_a):
        lines.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx+17}" y="{ly-1}" class="legend">{escape(txt)}</text>')

    # ===== Panel B (Bottom Left): Training Window Length (5d vs 7d vs 14d vs Drift/14d) =====
    bx0, by0, bw_p, bh_p = 88, 590, 700, 420
    bx1, by1 = bx0 + bw_p, by0 + bh_p
    lines.append(f'<text x="{bx0}" y="{by0-10}" class="ptitle">B. 滚动重训窗长与频率对比（无物理守卫纯对照：14 天稳胜 5/7 天，漂移触发稳胜每周硬重训）</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    win_arms = [
        ("R3_Roll5d_every7d", C_VERM, "5天窗 / 每7天硬重训"),
        ("R3_Roll7d_every7d", C_ORANGE, "7天窗 / 每7天硬重训"),
        ("R3_Roll14d_every7d", C_BLUE, "14天窗 / 每7天硬重训"),
        ("R3_Drift_or_14d_W14d", C_TEAL, "14天窗 / 漂移或14天兜底"),
    ]
    new4 = ["CU914", "CU920", "CU214", "CU511"]  # CU421 shown in text callout (123.7 -> 62.0) so scale stays clear
    y_max_b = 26.0
    def myb(v: float) -> float:
        return by1 - (min(v, y_max_b) / y_max_b) * bh_p

    for yt in [0, 5, 10, 15, 20, 25]:
        yy = myb(yt)
        lines.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{bx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    lines.append(f'<line x1="{bx0}" y1="{myb(5.0):.1f}" x2="{bx1}" y2="{myb(5.0):.1f}" stroke="{C_RED}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="32" y="{(by0+by1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(by0+by1)/2:.1f})">正常参考误报率 (‰)</text>')

    gwb = bw_p / len(new4)
    bwb = 28.0
    for i, m in enumerate(new4):
        gx = bx0 + (i + 0.5) * gwb
        for j, (ak, col, _) in enumerate(win_arms):
            val = float(df5.loc[(df5["machine"] == m) & (df5["arm"] == ak), "ref_fa_per_1000"].iloc[0])
            bx = gx + (j - 1.5) * (bwb + 3.0)
            bh = max(by1 - myb(val), 1.5 if val > 0 else 0.0)
            lines.append(f'<rect x="{bx-bwb/2:.1f}" y="{myb(val):.1f}" width="{bwb:.1f}" height="{bh:.1f}" fill="{col}"/>')
            lines.append(f'<text x="{bx:.1f}" y="{myb(val)-5:.1f}" text-anchor="middle" class="anno-sm" style="fill:{col}">{val:.1f}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{by1+18}" text-anchor="middle" class="anno" font-weight="700">{m}</text>')

    # Legend + CU421 note inside Panel B top-right (widened for crisp padding)
    lines.append(f'<rect x="{bx1-314}" y="{by0+12}" width="304" height="108" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_FRAME}" stroke-width="0.8"/>')
    for idx_l, (_, col, txt) in enumerate(win_arms):
        ly_l = by0 + 30 + idx_l * 19
        lines.append(f'<rect x="{bx1-304}" y="{ly_l-9}" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{bx1-286}" y="{ly_l}" class="anno-sm">{escape(txt)}</text>')
    lines.append(f'<text x="{bx1-304}" y="{by0+110}" class="anno-sm" font-weight="600" style="fill:{C_SLATE}">CU421: 5d 124→14d 120→漂移 62‰</text>')

    # ===== Panel C (Bottom Right): Threshold Tightness Liberation across 5 multi-recipe machines =====
    cx0, cy0, cw_p, ch_p = 862, 590, 690, 420
    cx1, cy1 = cx0 + cw_p, cy0 + ch_p
    lines.append(f'<text x="{cx0}" y="{cy0-10}" class="ptitle">C. 门槛虚高解放对比（中位门槛值，对数坐标；老版锁死高门槛被全面释放）</text>')
    lines.append(f'<rect x="{cx0}" y="{cy0}" width="{cw_p}" height="{ch_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    # Log10 scale from 0.8 to 120
    lo_l, hi_l = math.log10(0.8), math.log10(130.0)
    def myc(v: float) -> float:
        lv = math.log10(max(v, 0.8))
        return cy1 - ((lv - lo_l) / (hi_l - lo_l)) * ch_p

    for yt in [1, 2, 5, 10, 20, 50, 100]:
        yy = myc(yt)
        lines.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{cx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    lines.append(f'<text x="{cx0-46}" y="{(cy0+cy1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 {cx0-46} {(cy0+cy1)/2:.1f})">中位动态门槛（对数尺度）</text>')

    new5 = ["CU914", "CU920", "CU214", "CU421", "CU511"]
    thr_arms = [
        ("M0_frozen_H0", C_GRAY, "M0 冻结 H0"),
        ("R1_RecipeBucket_RiseFloor2p5C", C_BLUE, "R1 配方分桶+RF2.5"),
        ("R3_Drift14d_W14d_RF_2p5C", C_TEAL, "R3 四件套完整版"),
    ]
    gwc = cw_p / len(new5)
    bwc = 30.0
    for i, m in enumerate(new5):
        gx = cx0 + (i + 0.5) * gwc
        for j, (ak, col, _) in enumerate(thr_arms):
            val = float(df8.loc[(df8["machine"] == m) & (df8["arm"] == ak), "thr_med"].iloc[0])
            bx = gx + (j - 1.0) * (bwc + 4.0)
            bh = max(cy1 - myc(val), 2.0)
            lines.append(f'<rect x="{bx-bwc/2:.1f}" y="{myc(val):.1f}" width="{bwc:.1f}" height="{bh:.1f}" fill="{col}"/>')
            lbl = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
            lines.append(f'<text x="{bx:.1f}" y="{myc(val)-5:.1f}" text-anchor="middle" class="anno-sm" font-weight="600" style="fill:{col}">{lbl}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{cy1+18}" text-anchor="middle" class="anno" font-weight="700">{m}</text>')

    # Legend top-right of Panel C
    lines.append(f'<rect x="{cx1-196}" y="{cy0+12}" width="184" height="68" fill="#FFFFFF" fill-opacity="0.94" stroke="{C_FRAME}" stroke-width="0.8"/>')
    for idx_l, (_, col, txt) in enumerate(thr_arms):
        ly_l = cy0 + 29 + idx_l * 19
        lines.append(f'<rect x="{cx1-186}" y="{ly_l-9}" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{cx1-168}" y="{ly_l}" class="anno-sm">{escape(txt)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig2_threshold_dynamics() -> str:
    """3-row trajectory comparison on CU214, CU920, CU421 showing M0 vs R1 vs R3."""
    tr214 = pd.read_csv(RES_DIR / "CU214_r1_vs_m0_trace.csv", dtype={"recipe": str})
    tr920 = pd.read_csv(RES_DIR / "CU920_r1_vs_m0_trace.csv", dtype={"recipe": str})
    tr421_r1 = pd.read_csv(RES_DIR / "CU421_r1_vs_m0_trace.csv", dtype={"recipe": str})
    tr421_r3 = pd.read_csv(RES_DIR / "CU421_R3_Roll14d_RiseFloor2p5C_trace.csv", dtype={"recipe": str})

    W, H = 1600, 1100
    lines = _header(
        W, H,
        "B03 典型机台动态门槛与评分演变：配方分桶解放虚高门槛 + 滚动换血根治 CU421 误报风暴",
        "背景色块为真实配方段 INF_IDRecipe_Actual；虚线为老基线 M0+SegB 门槛，橙线为 R1 配方分桶门槛，绿线为 R3 滚动换血+物理守卫门槛",
    )

    # Top Legend
    leg = [
        (90, "dot", C_BLUE, "正常胎得分"),
        (255, "dash", C_GRAY, "M0+SegB 原门槛（锁死/虚高）"),
        (540, "line", C_ORANGE, "R1 配方分桶门槛（跨配方降虚高）"),
        (865, "line", C_TEAL, "R3 滚动换血+物理守卫门槛"),
        (1140, "diamond", C_RED, "R3 剩余误报（极少）"),
    ]
    ly0 = 78
    for lx, kind, col, txt in leg:
        if kind == "dot":
            lines.append(f'<circle cx="{lx+5}" cy="{ly0-4}" r="3.5" fill="{col}" opacity="0.6"/>')
        elif kind == "dash":
            lines.append(f'<line x1="{lx}" y1="{ly0-4}" x2="{lx+18}" y2="{ly0-4}" stroke="{col}" stroke-width="2.2" stroke-dasharray="5,3"/>')
        elif kind == "line":
            lines.append(f'<line x1="{lx}" y1="{ly0-4}" x2="{lx+18}" y2="{ly0-4}" stroke="{col}" stroke-width="2.4"/>')
        else:
            lines.append(f'<polygon points="{lx+6},{ly0-9} {lx+11},{ly0-4} {lx+6},{ly0+1} {lx+1},{ly0-4}" fill="{col}"/>')
        lines.append(f'<text x="{lx+22}" y="{ly0}" class="legend">{escape(txt)}</text>')

    def draw_row(
        y0: int, h: int, title: str, df_base: pd.DataFrame, df_r3: pd.DataFrame | None,
        y_hi: float, y_ticks: list[float], note: str,
    ) -> None:
        x0, x1 = 88, 1552
        pw = x1 - x0
        y1 = y0 + h
        n = len(df_base)
        def mx(idx: float) -> float:
            return x0 + (idx / max(n - 1, 1)) * pw
        def my(v: float) -> float:
            vc = max(-0.8, min(y_hi, v))
            return y1 - ((vc - (-0.8)) / (y_hi - (-0.8))) * h

        # Recipe bands (two-pass: backgrounds + dividers first, then labels on top to prevent overlap clipping)
        recs = df_base["recipe"].astype(str).tolist()
        segs: list[tuple[int, int, str]] = []
        seg_start = 0
        for i in range(1, n + 1):
            if i == n or recs[i] != recs[seg_start]:
                segs.append((seg_start, i, recs[seg_start]))
                seg_start = i
        for seg_idx, (s0, s1, _) in enumerate(segs):
            rx0, rx1 = mx(s0), mx(s1 - 1)
            lines.append(f'<rect x="{rx0:.1f}" y="{y0}" width="{max(rx1-rx0,2):.1f}" height="{h}" fill="{RECIPE_BANDS[seg_idx%len(RECIPE_BANDS)]}"/>')
            if seg_idx > 0:
                lines.append(f'<line x1="{rx0:.1f}" y1="{y0}" x2="{rx0:.1f}" y2="{y1}" stroke="#64748B" stroke-width="1.2" stroke-dasharray="4,3"/>')
        for seg_idx, (s0, s1, rname) in enumerate(segs):
            rx0, rx1 = mx(s0), mx(s1 - 1)
            band_w = rx1 - rx0
            if band_w < 115:
                lbl_s = f"{rname} ({s1-s0})"
                if seg_idx == 0:
                    pill_w = max(len(lbl_s) * 6.4 + 10, 74)
                    lines.append(f'<rect x="{rx0+3:.1f}" y="{y0+3}" width="{pill_w:.1f}" height="16" rx="2" fill="#FFFFFF" fill-opacity="0.92" stroke="{C_FRAME}" stroke-width="0.6"/>')
                    lines.append(f'<text x="{rx0+7:.1f}" y="{y0+15}" text-anchor="start" class="anno-sm" font-weight="700" style="fill:#334155">{escape(lbl_s)}</text>')
                else:
                    lines.append(f'<text x="{rx1-4:.1f}" y="{y0+15}" text-anchor="end" class="anno-sm" font-weight="700" style="fill:#334155">{escape(lbl_s)}</text>')
            else:
                lines.append(f'<text x="{(rx0+rx1)/2:.1f}" y="{y0+15}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:#334155">配方 {escape(rname)} (n={s1-s0})</text>')

        lines.append(f'<text x="{x0}" y="{y0-8}" class="ptitle">{escape(title)}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{h}" fill="none" stroke="{C_FRAME}" stroke-width="1"/>')
        for yt in y_ticks:
            yy = my(yt)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt:g}</text>')
        lines.append(f'<text x="32" y="{(y0+y1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(y0+y1)/2:.1f})">分数 / 门槛</text>')

        # Normal scores (decimated lightly if >2000 for crispness)
        sc_col = "score" if (df_r3 is not None) else "r1_score"
        src_sc = df_r3 if df_r3 is not None else df_base
        step = 2 if n > 2500 else 1
        for i in range(0, n, step):
            v = float(src_sc[sc_col].iloc[i])
            if np.isfinite(v) and not bool(src_sc["is_leak"].iloc[i]):
                lines.append(f'<circle cx="{mx(i):.1f}" cy="{my(v):.1f}" r="1.4" fill="{C_BLUE}" opacity="0.32"/>')

        # M0+SegB threshold (dashed gray)
        pts_m0 = [(mx(i), my(float(df_base["m0_sb_thr"].iloc[i]))) for i in range(0, n, 4) if np.isfinite(df_base["m0_sb_thr"].iloc[i])]
        lines.append(f'<polyline points="{_poly(pts_m0)}" fill="none" stroke="{C_GRAY}" stroke-width="2.1" stroke-dasharray="6,4"/>')

        # R1 threshold (orange)
        pts_r1 = [(mx(i), my(float(df_base["r1_thr"].iloc[i]))) for i in range(0, n, 4) if np.isfinite(df_base["r1_thr"].iloc[i])]
        lines.append(f'<polyline points="{_poly(pts_r1)}" fill="none" stroke="{C_ORANGE}" stroke-width="2.2"/>')

        # Optional R3 threshold (teal) & R3 alarms
        if df_r3 is not None:
            pts_r3 = [(mx(i), my(float(df_r3["thr"].iloc[i]))) for i in range(0, n, 4) if np.isfinite(df_r3["thr"].iloc[i])]
            lines.append(f'<polyline points="{_poly(pts_r3)}" fill="none" stroke="{C_TEAL}" stroke-width="2.3"/>')
            fa_idx = np.flatnonzero(df_r3["is_ref"].to_numpy(dtype=bool) & df_r3["alarm"].to_numpy(dtype=bool))
            for idx_f in fa_idx:
                cx, cy = mx(idx_f), my(float(df_r3["score"].iloc[idx_f]))
                lines.append(f'<polygon points="{cx:.1f},{cy-5.5:.1f} {cx+5:.1f},{cy:.1f} {cx:.1f},{cy+5.5:.1f} {cx-5:.1f},{cy:.1f}" fill="{C_RED}" stroke="#FFFFFF" stroke-width="0.8"/>')

        # Clean note box placed cleanly in top-right (or upper-left clear space for Row C)
        nw = min(len(note) * 11.4 + 34, 560)
        if df_r3 is not None:
            nx = x0 + 280
            ny = y0 + 28
            lines.append(f'<rect x="{nx:.1f}" y="{ny}" width="{nw:.1f}" height="24" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_FRAME}" stroke-width="0.8"/>')
            lines.append(f'<text x="{nx+nw/2:.1f}" y="{ny+16}" text-anchor="middle" class="anno-sm" font-weight="600" style="fill:{C_DARK}">{escape(note)}</text>')
        else:
            lines.append(f'<rect x="{x1-nw-10:.1f}" y="{y0+26}" width="{nw:.1f}" height="24" fill="#FFFFFF" fill-opacity="0.95" stroke="{C_FRAME}" stroke-width="0.8"/>')
            lines.append(f'<text x="{x1-18}" y="{y0+42}" text-anchor="end" class="anno-sm" font-weight="600" style="fill:{C_DARK}">{escape(note)}</text>')

        # X ticks (cycle index in eval)
        for frac in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            idx_t = int(round(frac * (n - 1)))
            xx = mx(idx_t)
            lines.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1+5}" stroke="{C_SLATE}" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{y1+17}" text-anchor="middle" class="tick">第 {idx_t+1} 胎</text>')

    draw_row(
        118, 255,
        "A. CU214（3,537 胎）：老基线因标定期单点冷跌将门槛锁死在 60.7/88.8，R1 配方分桶+抗飞值守卫将其解放回 3.4~4.8（降幅 94%）",
        tr214, None, y_hi=65.0, y_ticks=[0, 10, 20, 40, 60],
        note="M0 锁死在 60.7（中等漏胎将失明）；R1 降至 3.4（4 起真漏全保）",
    )
    draw_row(
        448, 255,
        "B. CU920（1,895 胎，跨 4 配方）：老基线被首配方锁死在 3.01，R1 配方分桶随安静配方平滑降至 1.21~1.39（弱漏灵敏度大幅提升）",
        tr920, None, y_hi=3.8, y_ticks=[0, 1, 2, 3],
        note="158301 门槛降 54%（3.01→1.39），160071 降 60%（3.01→1.21）",
    )
    draw_row(
        778, 255,
        "C. CU421（3,168 胎，跨 4 配方）：仅改门槛无法阻止 11/28 254 次误报风暴；叠加 R3 滚动换血+物理守卫后压至 1~3 次（0.32~0.95‰）",
        tr421_r1, tr421_r3, y_hi=36.0, y_ticks=[0, 10, 20, 30],
        note="M0 误报 254 次(80.6‰) → 绿线 R3 定期版 1 次(0.32‰) / 漂移版 3 次(0.95‰)",
    )

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig3_margin_and_stress() -> str:
    df_ft = pd.read_csv(RES_DIR / "b03_27events_first_tire_rise20.csv")
    stress = json.loads((RES_DIR / "b03_stress_tests.json").read_text(encoding="utf-8"))

    W, H = 1600, 960
    lines = _header(
        W, H,
        "B03 物理温升守卫安全余量验证（27 起真漏首胎）与四项反事实压力测试汇总",
        "左侧展示全部 8 台机 27 起确认泄漏事件首胎在排气 0~20s 内的真实温升；右侧汇总四项反事实压力测试结果（低→高冲击、老配方切回、弱漏灵敏度、抗污染）",
    )

    # ===== Panel A (Left): All 27 confirmed leak events first-tire rise20 =====
    ax0, ay0, aw, ah = 136, 110, 692, 770
    ax1, ay1 = ax0 + aw, ay0 + ah
    lines.append(f'<text x="{ax0}" y="{ay0-10}" class="ptitle">A. 八台机全部 27 起确认事件首胎 0~20s 物理温升分布（℃）</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    df_s = df_ft.sort_values("rise20_c", ascending=True, na_position="last").reset_index(drop=True)
    x_lo, x_hi = -3.0, 82.0
    def mxa(v: float) -> float:
        return ax0 + ((max(x_lo, min(x_hi, v)) - x_lo) / (x_hi - x_lo)) * aw

    # Shaded safe separation band [2.5, 8.1]
    lines.append(f'<rect x="{mxa(2.5):.1f}" y="{ay0}" width="{mxa(8.1)-mxa(2.5):.1f}" height="{ah}" fill="#ECFDF5"/>')
    lines.append(f'<line x1="{mxa(2.5):.1f}" y1="{ay0}" x2="{mxa(2.5):.1f}" y2="{ay1}" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="5,3"/>')
    lines.append(f'<line x1="{mxa(8.1):.1f}" y1="{ay0}" x2="{mxa(8.1):.1f}" y2="{ay1}" stroke="{C_BLUE}" stroke-width="1.4" stroke-dasharray="3,3"/>')
    lines.append(f'<rect x="{mxa(10.5):.1f}" y="{ay0+8}" width="435" height="40" fill="#FFFFFF" fill-opacity="0.94" stroke="{C_TEAL}" stroke-width="0.8"/>')
    lines.append(f'<line x1="{mxa(5.3):.1f}" y1="{ay0+24}" x2="{mxa(10.5):.1f}" y2="{ay0+24}" stroke="{C_TEAL}" stroke-width="1.1"/>')
    lines.append(f'<text x="{mxa(11.5):.1f}" y="{ay0+23}" class="anno-sm" font-weight="700" style="fill:{C_TEAL}">3.2× 安全隔离带：守卫线 2.5℃ vs 最低命中首胎 8.1℃</text>')
    lines.append(f'<text x="{mxa(11.5):.1f}" y="{ay0+40}" class="anno-sm" style="fill:{C_SLATE}">24 起可检首胎 0 误杀；3 起漏检首胎前 20s 温升均为 0.0℃</text>')

    for xt in [0, 10, 20, 30, 40, 50, 60, 70, 80]:
        xx = mxa(xt)
        lines.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{xx:.1f}" y="{ay1+18}" text-anchor="middle" class="tick">{xt}℃</text>')
    lines.append(f'<text x="{(ax0+ax1)/2:.1f}" y="{ay1+38}" text-anchor="middle" class="axlbl">首胎排气 0~20s 物理最大温升 ΔT_20s (℃)</text>')

    row_h = (ah - 65) / len(df_s)
    for i, r in enumerate(df_s.itertuples(index=False)):
        yy = ay0 + 58 + (i + 0.5) * row_h
        ev_lbl = f"{r.event_id}"
        lines.append(f'<text x="{ax0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="anno-sm">{escape(ev_lbl)}</text>')
        if pd.isna(r.rise20_c):
            lines.append(f'<text x="{mxa(2.5)+12:.1f}" y="{yy+3.5:.1f}" class="anno-sm" font-weight="600" style="fill:{C_PURPLE}">稀疏采样无 20s 读数（守卫自动放行，保持命中）</text>')
            continue
        val = float(r.rise20_c)
        hit = bool(r.m0_hit)
        col = C_BLUE if hit else C_RED
        xx = mxa(val)
        lines.append(f'<line x1="{mxa(0):.1f}" y1="{yy:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="3.0" opacity="0.75"/>')
        lines.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="{col}"/>')
        suffix = f" {val:+.1f}℃（前20s无起温）" if not hit else f" +{val:.1f}℃"
        lines.append(f'<text x="{xx+7:.1f}" y="{yy+3.5:.1f}" class="anno-sm" style="fill:{col}">{escape(suffix)}</text>')

    # ===== Panel B (Top Right): Stress 1 (Low->High Shock) + Stress 2 (A->B->A Return) =====
    bx0, by0, bw_p, bh_p = 890, 110, 662, 350
    bx1, by1 = bx0 + bw_p, by0 + bh_p
    lines.append(f'<text x="{bx0}" y="{by0-10}" class="ptitle">{escape("B. 压力测试 1 & 2：低→高配方冷冲击（左）与老配方切回秒恢复（右）")}</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    # Left half of Panel B: Stress 1 FA count
    s1 = stress["stress1_low_to_high_shock_CU914_138574_to_164045"]
    mid_b = bx0 + bw_p * 0.52
    lines.append(f'<line x1="{mid_b:.1f}" y1="{by0+12}" x2="{mid_b:.1f}" y2="{by1-12}" stroke="{C_FRAME}" stroke-width="1" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{(bx0+mid_b)/2:.1f}" y="{by0+24}" text-anchor="middle" class="anno" font-weight="700">压力 1：低门槛 1.23 直切高噪 164045</text>')
    s1_items = [
        ("M0 老基线", s1["M0_total_fa"], C_GRAY),
        ("R1 无冷保护", s1["R1_total_fa"], C_ORANGE),
        ("R1+2x冷保护", s1["R1_coldguard2x_total_fa"], C_TEAL),
    ]
    def my_s1(v: float) -> float:
        return (by1 - 45) - (v / 68.0) * (bh_p - 95)
    for k, (lbl, v, col) in enumerate(s1_items):
        cx = bx0 + 58 + k * 112
        bh = max((by1 - 45) - my_s1(v), 2.0 if v > 0 else 0.0)
        if bh > 0:
            lines.append(f'<rect x="{cx-26:.1f}" y="{my_s1(v):.1f}" width="52" height="{bh:.1f}" fill="{col}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{my_s1(v)-7:.1f}" text-anchor="middle" class="anno" font-weight="700" style="fill:{col}">{v} 次误报</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by1-25}" text-anchor="middle" class="anno-sm">{escape(lbl)}</text>')

    # Right half of Panel B: Stress 2 A->B->A instant threshold restore
    s2 = stress["stress2_ABA_return_CU914"]
    lines.append(f'<text x="{(mid_b+bx1)/2:.1f}" y="{by0+24}" text-anchor="middle" class="anno" font-weight="700">压力 2：切回老配方 138574 首胎门槛</text>')
    s2_items = [
        ("切回前 164045", s2["R1_thr_before_return"], C_SLATE),
        ("M0 切回首胎", s2["M0_thr_at_return_cycle1"], C_GRAY),
        ("R1 切回首胎", s2["R1_thr_at_return_cycle1"], C_TEAL),
    ]
    def my_s2(v: float) -> float:
        return (by1 - 45) - (v / 6.0) * (bh_p - 95)
    for k, (lbl, v, col) in enumerate(s2_items):
        cx = mid_b + 54 + k * 105
        bh = max((by1 - 45) - my_s2(v), 2.0)
        lines.append(f'<rect x="{cx-24:.1f}" y="{my_s2(v):.1f}" width="48" height="{bh:.1f}" fill="{col}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{my_s2(v)-7:.1f}" text-anchor="middle" class="anno" font-weight="700" style="fill:{col}">{v:.2f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{by1-25}" text-anchor="middle" class="anno-sm">{escape(lbl)}</text>')

    # ===== Panel C (Bottom Right): Stress 3 (Quiet-Recipe Weak-Leak Sensitivity) + Stress 4 Badge =====
    cx0, cy0, cw_p, ch_p = 890, 520, 662, 360
    cx1, cy1 = cx0 + cw_p, cy0 + ch_p
    lines.append(f'<text x="{cx0}" y="{cy0-10}" class="ptitle">C. 压力测试 3（安静配方弱异常检出率提升）与压力测试 4（抗污染通过）</text>')
    lines.append(f'<rect x="{cx0}" y="{cy0}" width="{cw_p}" height="{ch_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    s3 = stress["stress3_quiet_recipe_weak_leak_sensitivity"]
    s3_cases = [
        ("CU920 158301\n(注入分=3.0)", s3["CU920_158301"]["M0_detect_pct"]["score_3.0"], s3["CU920_158301"]["R1_detect_pct"]["score_3.0"]),
        ("CU920 160071\n(注入分=3.0)", s3["CU920_160071"]["M0_detect_pct"]["score_3.0"], s3["CU920_160071"]["R1_detect_pct"]["score_3.0"]),
        ("CU214 165778\n(注入分=5.0)", s3["CU214_165778"]["M0_detect_pct"]["score_5.0"], s3["CU214_165778"]["R1_detect_pct"]["score_5.0"]),
        ("CU214 165778\n(注入分=10.0)", s3["CU214_165778"]["M0_detect_pct"]["score_10.0"], s3["CU214_165778"]["R1_detect_pct"]["score_10.0"]),
    ]
    def my_s3(v: float) -> float:
        return (cy1 - 85) - (v / 115.0) * (ch_p - 125)
    for yt in [0, 25, 50, 75, 100]:
        yy = my_s3(yt)
        lines.append(f'<line x1="{cx0+42}" y1="{yy:.1f}" x2="{cx1-16}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{cx0+36}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}%</text>')

    gwc3 = (cw_p - 64) / len(s3_cases)
    for k, (lbl, m0_p, r1_p) in enumerate(s3_cases):
        gx = cx0 + 48 + (k + 0.5) * gwc3
        for off, val, col in [(-18, m0_p, C_GRAY), (18, r1_p, C_TEAL)]:
            bh = max((cy1 - 85) - my_s3(val), 2.0 if val > 0 else 0.0)
            if bh > 0:
                lines.append(f'<rect x="{gx+off-15:.1f}" y="{my_s3(val):.1f}" width="30" height="{bh:.1f}" fill="{col}"/>')
            lines.append(f'<text x="{gx+off:.1f}" y="{my_s3(val)-5:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{col}">{val:.0f}%</text>')
        parts = lbl.split("\n")
        lines.append(f'<text x="{gx:.1f}" y="{cy1-66}" text-anchor="middle" class="anno-sm" font-weight="600">{escape(parts[0])}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{cy1-52}" text-anchor="middle" class="tick">{escape(parts[1])}</text>')

    # Legend inside Panel C top-left
    lines.append(f'<rect x="{cx0+52}" y="{cy0+10}" width="12" height="10" fill="{C_GRAY}"/>')
    lines.append(f'<text x="{cx0+68}" y="{cy0+19}" class="anno-sm">M0 老基线检出率</text>')
    lines.append(f'<rect x="{cx0+196}" y="{cy0+10}" width="12" height="10" fill="{C_TEAL}"/>')
    lines.append(f'<text x="{cx0+212}" y="{cy0+19}" class="anno-sm">R1 配方分桶检出率</text>')

    # Stress 4 Pass Banner cleanly inside bottom of Panel C
    s4 = stress["stress4_anti_masking_CU920_new_recipe_163525"]
    lines.append(f'<rect x="{cx0+14}" y="{cy1-38}" width="{cw_p-28}" height="28" fill="#ECFDF5" stroke="{C_TEAL}" stroke-width="1"/>')
    lines.append(
        f'<text x="{(cx0+cx1)/2:.1f}" y="{cy1-20}" text-anchor="middle" font-size="9.4px" font-weight="700" style="fill:{C_TEAL}">'
        f'压力 4 抗污染通过：新配方 163525 注入 5 连漏 → {s4["injected_5_tires_hit"]}/5 命中、{s4["quarantined_in_bucket"]}/5 隔离、桶内最高接纳 {s4["max_admitted_score_in_bucket"]:.3f}（零污染）</text>'
    )

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    _render(build_fig1_8machine_ablation(), "fig1_8machine_ablation_comparison")
    _render(build_fig2_threshold_dynamics(), "fig2_threshold_and_recipe_dynamics")
    _render(build_fig3_margin_and_stress(), "fig3_stress_tests_and_27events_margin")


if __name__ == "__main__":
    main()
