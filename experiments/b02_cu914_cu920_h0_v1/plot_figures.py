"""Generate publication-grade SVG + PNG diagnostic figures for B02 (CU914 & CU920).

Strict academic/engineering style per AGENTS.md:
- White background, muted Okabe-Ito colorblind-safe palette, no decorative clutter.
- Outputs SVG and 2x-rendered PNG via PyMuPDF to reports/figures/b02_cu914_cu920_h0_v1/.
"""

from __future__ import annotations

from html import escape
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pymupdf

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
EVAL_DIR = EXP_DIR / "evaluation"
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "b02_cu914_cu920_h0_v1"
CURVE_JSON = Path(
    os.environ.get(
        "B02_FORENSIC_CURVES_JSON",
        str(PROJECT_ROOT / "data" / "interim" / "b02_forensic_curves.json"),
    )
)

# Okabe-Ito colorblind-safe palette
C_SLATE = "#475569"
C_DARK = "#0F172A"
C_GRID = "#E2E8F0"
C_FRAME = "#CBD5E1"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_RED = "#B91C1C"
C_GRAY_BAR = "#94A3B8"

RECIPE_BANDS = [
    "#F8FAFC",
    "#EFF6FF",
    "#FEFCE8",
    "#F0FDF4",
]


def _poly(pts: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _render_svg_and_png(svg_text: str, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f"{stem}.svg"
    png_path = OUT_DIR / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    doc = pymupdf.open(str(svg_path))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(png_path))
    doc.close()
    print(f"Saved {svg_path.name} + {png_path.name} ({pix.width}x{pix.height} px)")


def _svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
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


def build_fig1_timeline() -> str:
    """Figure 1: CU914 & CU920 score/threshold trajectories across recipes + daily alarm comparison."""
    df914 = pd.read_csv(EVAL_DIR / "CU914_merged_eval.csv", dtype={"recipe_effective": str})
    df920 = pd.read_csv(EVAL_DIR / "CU920_merged_eval.csv", dtype={"recipe_effective": str})
    daily = pd.read_csv(EVAL_DIR / "daily_comparison.csv")

    W, H = 1600, 1140
    lines = _svg_header(
        W, H,
        "B02 冻结 H0 全期评分、动态门槛与逐日误报对比（CU914 & CU920）",
        "H0 仅输入冻结 4 通道（条码/温度/压力/阀位），不读取配方与原厂报警；背景色块为事后叠加的真实配方段 INF_IDRecipe_Actual",
    )

    def draw_machine_block(
        df: pd.DataFrame,
        d_sub: pd.DataFrame,
        machine: str,
        y_top: int,
        y_score_h: int,
        y_bar_h: int,
        y_max_score: float,
        panel_lbl_top: str,
        panel_lbl_bot: str,
        outage_iso: str | None = None,
    ) -> None:
        x0, x1 = 92, 1552
        pw = x1 - x0
        # Parse timestamps to numeric days from start
        ts = pd.to_datetime(df["cycle_start_time_iso"].str.slice(0, 19))
        t_min = ts.min().floor("D")
        t_max = ts.max().ceil("D")
        span_s = max((t_max - t_min).total_seconds(), 1.0)

        def mx(t_val: pd.Timestamp) -> float:
            return x0 + ((t_val - t_min).total_seconds() / span_s) * pw

        py0, py1 = y_top, y_top + y_score_h
        by0, by1 = py1 + 48, py1 + 48 + y_bar_h

        def my_sc(v: float) -> float:
            vc = max(-1.0, min(y_max_score, v))
            return py1 - ((vc - (-1.0)) / (y_max_score - (-1.0))) * y_score_h

        # Recipe bands across BOTH top and bottom panels
        runs = df.groupby(["recipe_run_id", "recipe_effective"], sort=True)
        run_list = list(runs)
        for idx, ((_, rec), grp) in enumerate(run_list):
            gts = pd.to_datetime(grp["cycle_start_time_iso"].str.slice(0, 19))
            rx0 = mx(gts.min())
            rx1 = mx(gts.max())
            col = RECIPE_BANDS[idx % len(RECIPE_BANDS)]
            lines.append(f'<rect x="{rx0:.1f}" y="{py0}" width="{max(rx1-rx0, 2):.1f}" height="{y_score_h}" fill="{col}"/>')
            lines.append(f'<rect x="{rx0:.1f}" y="{by0}" width="{max(rx1-rx0, 2):.1f}" height="{y_bar_h}" fill="{col}"/>')
            if idx > 0:
                lines.append(f'<line x1="{rx0:.1f}" y1="{py0}" x2="{rx0:.1f}" y2="{by1}" stroke="#64748B" stroke-width="1.2" stroke-dasharray="4,3"/>')
            rmid = 0.5 * (rx0 + rx1)
            # Keep CU914 138574 banner shifted slightly right so 11/25 and 11/28 callouts on left have full headroom
            banner_x = (rx0 + 0.65 * (rx1 - rx0)) if (machine == "CU914" and rec == "138574") else rmid
            lines.append(
                f'<text x="{banner_x:.1f}" y="{py0+16}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:#334155">配方 {escape(rec)} (n={len(grp)})</text>'
            )

        # Outage vertical marker if any
        if outage_iso:
            ox = mx(pd.Timestamp(outage_iso))
            lines.append(f'<line x1="{ox:.1f}" y1="{py0+20}" x2="{ox:.1f}" y2="{by1}" stroke="{C_PURPLE}" stroke-width="1.3" stroke-dasharray="3,2"/>')
            lines.append(f'<text x="{ox-6:.1f}" y="{py0+38}" text-anchor="end" class="anno-sm" font-weight="600" style="fill:{C_PURPLE}">12/19 中断 3.25h 恢复（0误报）</text>')

        # Score panel frame, grid, ticks
        lines.append(f'<text x="{x0}" y="{py0-8}" class="ptitle">{escape(panel_lbl_top)}</text>')
        lines.append(f'<rect x="{x0}" y="{py0}" width="{pw}" height="{y_score_h}" fill="none" stroke="{C_FRAME}" stroke-width="1"/>')
        y_ticks = [0, 2, 4, 6, 8, 10] if y_max_score >= 10 else [0, 1, 2, 3, 4]
        for yt in y_ticks:
            yy = my_sc(yt)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
        lines.append(f'<text x="32" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(py0+py1)/2:.1f})">H0 最高分 / 动态门槛</text>')

        # Plot normal scorable dots
        sc_norm = df.loc[df["scorable"] & (~df["is_confirmed_leak"]) & (~df["alarm"])]
        for r in sc_norm.itertuples(index=False):
            cx = mx(pd.Timestamp(str(r.cycle_start_time_iso)[:19]))
            cy = my_sc(float(r.max_score))
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.6" fill="{C_BLUE}" opacity="0.38"/>')

        # Plot threshold curve (decimated lightly on transitions)
        sc_all = df.loc[df["scorable"]].reset_index(drop=True)
        thr_pts = []
        for idx in range(0, len(sc_all), 2):
            r = sc_all.iloc[idx]
            thr_pts.append((mx(pd.Timestamp(str(r["cycle_start_time_iso"])[:19])), my_sc(float(r["threshold"]))))
        if len(sc_all) > 0:
            r_last = sc_all.iloc[-1]
            thr_pts.append((mx(pd.Timestamp(str(r_last["cycle_start_time_iso"])[:19])), my_sc(float(r_last["threshold"]))))
        lines.append(f'<polyline points="{_poly(thr_pts)}" fill="none" stroke="{C_ORANGE}" stroke-width="2.2"/>')

        # Plot H0 false alarms
        fa_df = df.loc[(~df["is_confirmed_leak"]) & df["alarm"]]
        for r in fa_df.itertuples(index=False):
            cx = mx(pd.Timestamp(str(r.cycle_start_time_iso)[:19]))
            sc_v = float(r.max_score)
            cy = my_sc(sc_v)
            lines.append(
                f'<polygon points="{cx:.1f},{cy-5.5:.1f} {cx+5.0:.1f},{cy:.1f} {cx:.1f},{cy+5.5:.1f} {cx-5.0:.1f},{cy:.1f}" '
                f'fill="{C_VERM}" stroke="#FFFFFF" stroke-width="0.9"/>'
            )
        # Single clean callout for the two Nov 28 clipped cold-dip / cooling alarms
        fa_clip = fa_df.loc[fa_df["max_score"] > y_max_score]
        if len(fa_clip):
            cx_c = mx(pd.Timestamp(str(fa_clip.iloc[0]["cycle_start_time_iso"])[:19]))
            cy_c = my_sc(y_max_score)
            lines.append(f'<line x1="{cx_c:.1f}" y1="{cy_c+6:.1f}" x2="{cx_c+10:.1f}" y2="{py0+64:.1f}" stroke="{C_VERM}" stroke-width="1.0"/>')
            lines.append(
                f'<text x="{cx_c+14:.1f}" y="{py0+68:.1f}" class="anno-sm" font-weight="600" style="fill:{C_VERM}">'
                f'11/28 冷跌/降温 2 例（22.1 / 14.4，超图顶）</text>'
            )

        # Plot confirmed leak tires (CU914 Nov 25)
        lk_df = df.loc[df["is_confirmed_leak"]]
        if len(lk_df):
            lx = mx(pd.Timestamp(str(lk_df.iloc[0]["cycle_start_time_iso"])[:19]))
            ly = my_sc(y_max_score)
            lines.append(f'<line x1="{lx:.1f}" y1="{py0+16}" x2="{lx:.1f}" y2="{py1}" stroke="{C_RED}" stroke-width="1.3" stroke-dasharray="2,2"/>')
            lines.append(f'<polygon points="{lx:.1f},{ly+2:.1f} {lx-6:.1f},{ly+13:.1f} {lx+6:.1f},{ly+13:.1f}" fill="{C_RED}"/>')
            lines.append(
                f'<text x="{lx+10:.1f}" y="{py0+38:.1f}" class="anno-sm" font-weight="700" style="fill:{C_RED}">'
                f'11/25 真泄漏 5/5 命中（首胎 28.0，峰值 53.2，超图顶）</text>'
            )

        # Bottom panel: daily alarm count comparison (Field FAW vs A_rt_r20 vs Frozen H0)
        lines.append(f'<text x="{x0}" y="{by0-8}" class="ptitle">{escape(panel_lbl_bot)}</text>')
        lines.append(f'<rect x="{x0}" y="{by0}" width="{pw}" height="{y_bar_h}" fill="none" stroke="{C_FRAME}" stroke-width="1"/>')
        max_bar = max(int(d_sub["faw_ref_fa"].max()), int(d_sub["r20_ref_fa"].max()), 5)
        y_bar_top = int(math.ceil(max_bar / 5.0) * 5)

        def my_bar(v: float) -> float:
            return by1 - (v / max(y_bar_top, 1)) * y_bar_h

        for bt in range(0, y_bar_top + 1, 5):
            yy = my_bar(bt)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{bt}</text>')
        lines.append(f'<text x="32" y="{(by0+by1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(by0+by1)/2:.1f})">逐日误报胎数</text>')

        day_px = pw / max((t_max - t_min).days, 1)
        bw = max(min(day_px * 0.27, 11.0), 4.0)
        for r in d_sub.itertuples(index=False):
            dt = pd.Timestamp(str(r.date))
            cx_d = mx(dt + pd.Timedelta(hours=12))
            # Gray: Field FAW, Teal: A_rt_r20, Vermilion: Frozen H0
            for offset, val, col in [
                (-bw, int(r.faw_ref_fa), C_GRAY_BAR),
                (0.0, int(r.r20_ref_fa), C_TEAL),
                (bw, int(r.h0_ref_fa), C_VERM),
            ]:
                if val > 0:
                    bh = by1 - my_bar(val)
                    lines.append(
                        f'<rect x="{cx_d + offset - bw/2:.1f}" y="{my_bar(val):.1f}" '
                        f'width="{bw-0.6:.1f}" height="{bh:.1f}" fill="{col}"/>'
                    )

        # Date X-axis ticks every 2 days
        cur_d = t_min
        idx_d = 0
        while cur_d <= t_max:
            xx = mx(cur_d)
            lines.append(f'<line x1="{xx:.1f}" y1="{by1}" x2="{xx:.1f}" y2="{by1+5}" stroke="{C_SLATE}" stroke-width="1"/>')
            if idx_d % 2 == 0:
                lines.append(f'<text x="{xx:.1f}" y="{by1+18}" text-anchor="middle" class="tick">{cur_d.strftime("%m-%d")}</text>')
            cur_d += pd.Timedelta(days=1)
            idx_d += 1

    # Legend bar evenly spaced across full top width (zero overlap)
    ly0 = 78
    legend_items = [
        (92, "circle", C_BLUE, "H0 正常胎最高分"),
        (300, "line", C_ORANGE, "H0 动态门槛 (G1_local_T2)"),
        (575, "diamond", C_VERM, "H0 正常参考误报"),
        (795, "bar", C_GRAY_BAR, "现场原厂 FAW 日误报"),
        (1045, "bar", C_TEAL, "A_rt_r20 对照日误报"),
        (1295, "bar", C_VERM, "冻结 H0 日误报"),
    ]
    for cx_leg, kind, col, txt in legend_items:
        if kind == "circle":
            lines.append(f'<circle cx="{cx_leg+5}" cy="{ly0-4}" r="3.5" fill="{col}" opacity="0.7"/>')
        elif kind == "line":
            lines.append(f'<line x1="{cx_leg}" y1="{ly0-4}" x2="{cx_leg+14}" y2="{ly0-4}" stroke="{col}" stroke-width="2.5"/>')
        elif kind == "diamond":
            lines.append(f'<polygon points="{cx_leg+6},{ly0-9} {cx_leg+11},{ly0-4} {cx_leg+6},{ly0+1} {cx_leg+1},{ly0-4}" fill="{col}"/>')
        else:
            lines.append(f'<rect x="{cx_leg+1}" y="{ly0-9}" width="10" height="10" fill="{col}"/>')
        lines.append(f'<text x="{cx_leg+18}" y="{ly0}" class="legend">{escape(txt)}</text>')

    draw_machine_block(
        df914, daily.loc[daily["machine"] == "CU914"], "CU914",
        y_top=110, y_score_h=230, y_bar_h=145, y_max_score=10.5,
        panel_lbl_top="A1. CU914 冻结 H0 逐胎评分与动态门槛（全期 2,938 胎：11/25 真泄漏 5/5 命中；正常参考误报 13/2,922 = 4.45‰）",
        panel_lbl_bot="A2. CU914 逐日正常参考误报胎数对照（原厂 FAW 329 次 [112.17‰] vs A_rt_r20 47 次 [16.08‰] vs 冻结 H0 13 次 [4.45‰]，降幅 96.0%）",
    )

    draw_machine_block(
        df920, daily.loc[daily["machine"] == "CU920"], "CU920",
        y_top=640, y_score_h=215, y_bar_h=145, y_max_score=4.2,
        panel_lbl_top="B1. CU920 冻结 H0 逐胎评分与动态门槛（全期 1,895 胎，跨 4 配方与 12/19 中断恢复：正常参考误报 0/1,883 = 0.00‰，门槛稳态 3.011）",
        panel_lbl_bot="B2. CU920 逐日正常参考误报胎数对照（原厂 FAW 51 次 [26.91‰] vs A_rt_r20 1 次 [0.53‰] vs 冻结 H0 0 次 [0.00‰]，降幅 100.0%）",
        outage_iso="2026-12-19T13:38:48",
    )

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig2_nov25_event() -> str:
    """Figure 2: CU914 2026-11-25 5-tire confirmed Separation event (H0 vs Field FAW)."""
    t3 = pd.read_csv(EVAL_DIR / "table3_cu914_nov25_event.csv", dtype={"barcode": str})
    curves = json.loads(CURVE_JSON.read_text(encoding="utf-8"))["CU914"]["nov25_event"]
    # Keep cycles 865..873 (2 pre-leak + 5 leak + 2 post-change)
    t3_sub = t3.loc[(t3["cycle_idx"] >= 865) & (t3["cycle_idx"] <= 873)].reset_index(drop=True)

    W, H = 1600, 1020
    lines = _svg_header(
        W, H,
        "CU914 2026-11-25 五连胎确认非沙眼泄漏（上胎肩脱层）：冻结 H0 vs 现场原厂 FAW 逐胎审计",
        "胶囊日报第 1681 行与历史 FC60 双源确证：5 条 X/ 报废胎（00:28–01:23）；冻结 H0 实现 5/5 命中且前两模正常胎零误报，原厂误报前两模并漏报第 4 胎",
    )

    # ===== Panel A (Top): Cycle-by-cycle H0 max_score bars + Field FAW badges =====
    ax0, ax1, ay0, ay1 = 92, 1552, 108, 415
    aw, ah = ax1 - ax0, ay1 - ay0
    lines.append(f'<text x="{ax0}" y="{ay0-10}" class="ptitle">A. 连续 9 胎 H0 最高分与报警结果对照（前 2 正常胎 → 5 连胎确认泄漏 → 换囊后 2 正常胎）</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    y_top_a = 60.0
    def my_a(v: float) -> float:
        vc = max(-2.0, min(y_top_a, v))
        return ay1 - ((vc - (-2.0)) / (y_top_a - (-2.0))) * ah

    for yt in [0, 10, 20, 30, 40, 50, 60]:
        yy = my_a(yt)
        lines.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    lines.append(f'<text x="34" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 34 {(ay0+ay1)/2:.1f})">H0 最高分 (max_score)</text>')

    # Shaded leak band across cycles 867..871 (indices 2..6)
    slot_w = aw / len(t3_sub)
    lines.append(
        f'<rect x="{ax0 + 2*slot_w:.1f}" y="{ay0}" width="{5*slot_w:.1f}" height="{ah}" fill="#FEF2F2" opacity="0.7"/>'
    )
    # Threshold horizontal dashed line (1.225) with clean elevated callout above #872/#873
    y_thr = my_a(1.225)
    lines.append(f'<line x1="{ax0}" y1="{y_thr:.1f}" x2="{ax1}" y2="{y_thr:.1f}" stroke="{C_ORANGE}" stroke-width="2" stroke-dasharray="6,4"/>')
    lines.append(f'<line x1="{ax1-90}" y1="{y_thr-34:.1f}" x2="{ax1-65}" y2="{y_thr-2:.1f}" stroke="#B45309" stroke-width="1"/>')
    lines.append(f'<text x="{ax1-14}" y="{y_thr-38:.1f}" text-anchor="end" class="anno" font-weight="700" style="fill:#B45309">H0 冻结动态门槛 = 1.225</text>')

    y_zero = my_a(0.0)
    for i, r in enumerate(t3_sub.itertuples(index=False)):
        cx = ax0 + (i + 0.5) * slot_w
        val = float(r.h0_max_score)
        is_lk = int(r.leak_seq) > 0
        bar_col = C_RED if is_lk else C_BLUE
        bw = 62.0
        if val >= 0:
            lines.append(f'<rect x="{cx-bw/2:.1f}" y="{my_a(val):.1f}" width="{bw:.1f}" height="{max(y_zero-my_a(val), 2):.1f}" fill="{bar_col}" opacity="0.88"/>')
            lines.append(f'<text x="{cx:.1f}" y="{my_a(val)-7:.1f}" text-anchor="middle" class="anno" font-weight="700" style="fill:{bar_col}">{val:.2f}</text>')
        else:
            lines.append(f'<rect x="{cx-bw/2:.1f}" y="{y_zero:.1f}" width="{bw:.1f}" height="{max(my_a(val)-y_zero, 2):.1f}" fill="{C_SLATE}" opacity="0.7"/>')
            lines.append(f'<text x="{cx:.1f}" y="{y_zero-7:.1f}" text-anchor="middle" class="anno" style="fill:{C_SLATE}">{val:.2f}</text>')

        # Cycle role & time labels cleanly below x-axis
        role_txt = f"泄漏第{int(r.leak_seq)}胎" if is_lk else ("正常对照" if i < 2 else "换囊后正常")
        t_hm = str(r.cycle_start_iso)[11:16]
        lines.append(f'<text x="{cx:.1f}" y="{ay1+17}" text-anchor="middle" class="anno" font-weight="700" style="fill:{C_RED if is_lk else C_DARK}">{role_txt}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{ay1+32}" text-anchor="middle" class="tick">{t_hm} | #{int(r.cycle_idx)}</text>')

        # H0 status badge
        if bool(r.h0_alarm):
            h0_txt = f"H0: 命中 (t0+{int(r.h0_rel_t0_s)}s)"
            h0_col = C_TEAL
        else:
            h0_txt = "H0: 正常放行"
            h0_col = C_SLATE
        lines.append(f'<text x="{cx:.1f}" y="{ay1+48}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{h0_col}">{h0_txt}</text>')

        # Field FAW status badge
        faw_on = bool(r.faw_alarm)
        if is_lk and faw_on:
            f_txt, f_col = f"FAW: 报 (Δ={r.dm_delta:+.1f})", C_BLUE
        elif is_lk and not faw_on:
            f_txt, f_col = f"FAW: 漏报! (Δ={r.dm_delta:+.1f})", C_RED
        elif (not is_lk) and faw_on:
            f_txt, f_col = f"FAW: 误报! (Δ={r.dm_delta:+.1f})", C_VERM
        else:
            f_txt, f_col = "FAW: 正常", C_SLATE
        lines.append(f'<text x="{cx:.1f}" y="{ay1+63}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{f_col}">{escape(f_txt)}</text>')

    # ===== Panel B (Bottom Left): Exhaust-aligned temperature curves =====
    bx0, bx1, by0, by1 = 92, 855, 535, 955
    bw_p, bh_p = bx1 - bx0, by1 - by0
    lines.append(f'<text x="{bx0}" y="{by0-10}" class="ptitle">B. 排气对齐温度曲线 T(τ)（τ=0 为排气过 6 bar 时刻，阴影为 H0 0~20s 评分窗）</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    t_lo, t_hi = 48.0, 104.0
    tau_lo, tau_hi = -20.0, 35.0
    def mxb(tau: float) -> float:
        return bx0 + ((tau - tau_lo) / (tau_hi - tau_lo)) * bw_p
    def myb(val: float) -> float:
        return by1 - ((val - t_lo) / (t_hi - t_lo)) * bh_p

    # Shaded [0, 20] scoring window
    lines.append(f'<rect x="{mxb(0):.1f}" y="{by0}" width="{mxb(20)-mxb(0):.1f}" height="{bh_p}" fill="#EFF6FF" opacity="0.8"/>')
    lines.append(f'<line x1="{mxb(0):.1f}" y1="{by0}" x2="{mxb(0):.1f}" y2="{by1}" stroke="{C_SLATE}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    for yt in [50, 60, 70, 80, 90, 100]:
        yy = myb(yt)
        lines.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{bx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    for xt in [-20, -10, 0, 10, 20, 30]:
        xx = mxb(xt)
        lines.append(f'<line x1="{xx:.1f}" y1="{by1}" x2="{xx:.1f}" y2="{by1+5}" stroke="{C_SLATE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{by1+18}" text-anchor="middle" class="tick">{xt:+d}s</text>')
    lines.append(f'<text x="34" y="{(by0+by1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 34 {(by0+by1)/2:.1f})">检漏温度 (℃)</text>')
    lines.append(f'<text x="{(bx0+bx1)/2:.1f}" y="{by1+38}" text-anchor="middle" class="axlbl">相对排气起点 τ (s)</text>')

    leak_cols = [C_BLUE, C_ORANGE, C_VERM, C_RED, C_PURPLE]
    leg_b = []
    for item in curves:
        cid = item["cycle_idx"]
        seq = item["leak_seq"]
        pts = []
        for tau_v, tv in zip(item["tau"], item["temp"]):
            if tv is not None and tau_lo <= tau_v <= tau_hi:
                pts.append((mxb(tau_v), myb(tv)))
        if seq == 0:
            if cid in (865, 866):
                lines.append(f'<polyline points="{_poly(pts)}" fill="none" stroke="{C_SLATE}" stroke-width="1.6" stroke-dasharray="5,3"/>')
                if cid == 865:
                    leg_b.append((C_SLATE, "dashed", "前 2 正常胎 (#865/#866, FAW误报)"))
            elif cid == 872:
                lines.append(f'<polyline points="{_poly(pts)}" fill="none" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="2,3"/>')
                leg_b.append((C_TEAL, "dotted", "换囊后正常胎 (#872)"))
        else:
            col = leak_cols[(seq - 1) % len(leak_cols)]
            lines.append(f'<polyline points="{_poly(pts)}" fill="none" stroke="{col}" stroke-width="2.2"/>')
            # First alarm dot
            rt = item["h0_rel_t0_s"]
            if rt is not None and rt in item["tau"]:
                tv_al = item["temp"][item["tau"].index(int(rt))]
                if tv_al is not None:
                    lines.append(f'<circle cx="{mxb(rt):.1f}" cy="{myb(tv_al):.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
            suffix = " [FAW漏报]" if seq == 4 else ""
            leg_b.append((col, "solid", f"泄漏第{seq}胎 (#{cid}, H0@{int(rt)}s){suffix}"))

    # Clean legend box inside Panel B top-left (open area around tau=-20..+5, T=72..102)
    ly_b = by0 + 18
    lines.append(f'<rect x="{bx0+10}" y="{by0+8}" width="268" height="{len(leg_b)*19+12}" fill="#FFFFFF" fill-opacity="0.92" stroke="{C_FRAME}" stroke-width="0.8"/>')
    for col, style, txt in leg_b:
        dash = ' stroke-dasharray="5,3"' if style == "dashed" else (' stroke-dasharray="2,3"' if style == "dotted" else "")
        lines.append(f'<line x1="{bx0+18}" y1="{ly_b+5}" x2="{bx0+40}" y2="{ly_b+5}" stroke="{col}" stroke-width="2.2"{dash}/>')
        lines.append(f'<text x="{bx0+46}" y="{ly_b+9}" class="anno-sm">{escape(txt)}</text>')
        ly_b += 19

    # ===== Panel C (Bottom Right): Why Field FAW false-alarms & misses Tire 4 =====
    cx0, cx1, cy0, cy1 = 930, 1552, 535, 955
    cw_p, ch_p = cx1 - cx0, cy1 - cy0
    lines.append(f'<text x="{cx0}" y="{cy0-10}" class="ptitle">C. 现场原厂特征 DM_Avg / DM_Delta 掩盖机理（与 CU511 同源）</text>')
    lines.append(f'<rect x="{cx0}" y="{cy0}" width="{cw_p}" height="{ch_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    # Dual visual: bars for DM_Delta (signed) + line/points for DM_MinMax
    d_lo, d_hi = -32.0, 52.0
    def myc(v: float) -> float:
        return cy1 - ((v - d_lo) / (d_hi - d_lo)) * ch_p

    for yt in [-30, -20, -10, 0, 10, 20, 30, 40, 50]:
        yy = myc(yt)
        sw = "1.2" if yt == 0 else "0.8"
        sc = C_SLATE if yt == 0 else C_GRID
        lines.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{sc}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{cx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt:+d}</text>')
    lines.append(f'<text x="886" y="{(cy0+cy1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 886 {(cy0+cy1)/2:.1f})">温度特征值 (℃)</text>')

    c_slot = cw_p / len(t3_sub)
    y0_c = myc(0.0)
    mm_pts = []
    for i, r in enumerate(t3_sub.itertuples(index=False)):
        xc = cx0 + (i + 0.5) * c_slot
        dd = float(r.dm_delta)
        mm = float(r.dm_minmax)
        mm_pts.append((xc, myc(mm)))
        bcol = C_VERM if (int(r.leak_seq) == 4) else (C_BLUE if dd >= 0 else C_SLATE)
        if dd >= 0:
            lines.append(f'<rect x="{xc-14:.1f}" y="{myc(dd):.1f}" width="28" height="{max(y0_c-myc(dd), 2):.1f}" fill="{bcol}" opacity="0.8"/>')
        else:
            lines.append(f'<rect x="{xc-14:.1f}" y="{y0_c:.1f}" width="28" height="{max(myc(dd)-y0_c, 2):.1f}" fill="{bcol}" opacity="0.8"/>')
        lbl = f"漏{int(r.leak_seq)}" if int(r.leak_seq) > 0 else f"#{int(r.cycle_idx)}"
        lines.append(f'<text x="{xc:.1f}" y="{cy1+18}" text-anchor="middle" class="tick">{lbl}</text>')
        if int(r.leak_seq) == 4:
            lines.append(f'<text x="{xc:.1f}" y="{myc(dd)+16:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_RED}">Δ=-4.89℃</text>')
            lines.append(f'<text x="{xc:.1f}" y="{myc(dd)+29:.1f}" text-anchor="middle" class="anno-sm" style="fill:{C_RED}">FAW 漏报!</text>')

    lines.append(f'<polyline points="{_poly(mm_pts)}" fill="none" stroke="{C_RED}" stroke-width="2.2"/>')
    for (px, py), r in zip(mm_pts, t3_sub.itertuples(index=False)):
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{C_RED}" stroke="#FFFFFF" stroke-width="1"/>')
        if int(r.leak_seq) in (1, 4):
            lines.append(f'<text x="{px:.1f}" y="{py-9:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_RED}">MinMax={r.dm_minmax:.1f}℃</text>')

    # Legend in Panel C bottom-left (open negative space under #865-#869)
    lines.append(f'<rect x="{cx0+12}" y="{cy1-62}" width="262" height="50" fill="#FFFFFF" fill-opacity="0.94" stroke="{C_FRAME}" stroke-width="0.8"/>')
    lines.append(f'<rect x="{cx0+20}" y="{cy1-53}" width="14" height="10" fill="{C_BLUE}" opacity="0.8"/>')
    lines.append(f'<text x="{cx0+40}" y="{cy1-44}" class="anno-sm">DM_Delta = 本模均温 - 上模均温（柱）</text>')
    lines.append(f'<line x1="{cx0+20}" y1="{cy1-27}" x2="{cx0+34}" y2="{cy1-27}" stroke="{C_RED}" stroke-width="2.2"/>')
    lines.append(f'<circle cx="{cx0+27}" cy="{cy1-27}" r="3.5" fill="{C_RED}"/>')
    lines.append(f'<text x="{cx0+40}" y="{cy1-23}" class="anno-sm">DM_MinMax = 模内峰谷温差（折线）</text>')
    lines.append(f'<text x="{(cx0+cx1)/2:.1f}" y="{cy1+38}" text-anchor="middle" class="axlbl">连续周期序号（#865~#873）</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def build_fig3_attribution() -> str:
    """Figure 3: 2x2 L4 attribution — H0 false alarms vs Field-only FAW false alarms + per-recipe summary."""
    cdata = json.loads(CURVE_JSON.read_text(encoding="utf-8"))
    t2 = pd.read_csv(EVAL_DIR / "table2_recipe_and_switch_stability.csv", dtype={"recipe": str})
    t2_all = t2.loc[t2["segment"] == "all_in_recipe"].reset_index(drop=True)

    W, H = 1600, 1040
    lines = _svg_header(
        W, H,
        "B02 L4 机理归因与分配方对比：冻结 H0 误报形态 vs 现场原厂误报形态",
        "所有排气曲线按 τ ∈ [-25s, +35s] 对齐；A/B 揭示 CU914 全部 13 起 H0 误报根因，C 揭示原厂 264 起误报根因，D 对比 7 个机台-配方稳态表现",
    )

    def draw_curve_panel(
        x0: int, y0: int, w: int, h: int, title: str, y_lo: float, y_hi: float,
        y_label: str, series_list: list[tuple[str, str, str, list[int], list[float | None]]],
        y_ticks: list[float],
    ) -> None:
        x1, y1 = x0 + w, y0 + h
        lines.append(f'<text x="{x0}" y="{y0-10}" class="ptitle">{escape(title)}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')
        tau_lo, tau_hi = -25.0, 35.0
        def mx(tv: float) -> float:
            return x0 + ((tv - tau_lo) / (tau_hi - tau_lo)) * w
        def my(vv: float) -> float:
            vc = max(y_lo, min(y_hi, vv))
            return y1 - ((vc - y_lo) / (y_hi - y_lo)) * h

        lines.append(f'<rect x="{mx(0):.1f}" y="{y0}" width="{mx(20)-mx(0):.1f}" height="{h}" fill="#EFF6FF" opacity="0.75"/>')
        lines.append(f'<line x1="{mx(0):.1f}" y1="{y0}" x2="{mx(0):.1f}" y2="{y1}" stroke="{C_SLATE}" stroke-width="1.1" stroke-dasharray="4,3"/>')
        for yt in y_ticks:
            yy = my(yt)
            sw = "1.1" if yt == 0 else "0.7"
            sc = C_SLATE if yt == 0 else C_GRID
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{sc}" stroke-width="{sw}"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt:g}</text>')
        for xt in [-20, -10, 0, 10, 20, 30]:
            xx = mx(xt)
            lines.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1+5}" stroke="{C_SLATE}" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{y1+17}" text-anchor="middle" class="tick">{xt:+d}s</text>')
        lines.append(f'<text x="{x0-48}" y="{(y0+y1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 {x0-48} {(y0+y1)/2:.1f})">{escape(y_label)}</text>')
        lines.append(f'<text x="{(x0+x1)/2:.1f}" y="{y1+35}" text-anchor="middle" class="axlbl">相对排气起点 τ (s)</text>')

        for lbl, col, style, taus, vals in series_list:
            pts = [(mx(t), my(v)) for t, v in zip(taus, vals) if v is not None and tau_lo <= t <= tau_hi]
            dash = ' stroke-dasharray="5,3"' if style == "dashed" else (' stroke-dasharray="2,3"' if style == "dotted" else "")
            sw = "2.2" if style == "solid" else "1.7"
            lines.append(f'<polyline points="{_poly(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')

        # Legend box top-left
        lw = max(len(s[0]) for s in series_list) * 9.5 + 44
        lw = min(max(lw, 220), w - 24)
        lh = len(series_list) * 18 + 10
        lines.append(f'<rect x="{x0+10}" y="{y0+8}" width="{lw:.0f}" height="{lh}" fill="#FFFFFF" fill-opacity="0.92" stroke="{C_FRAME}" stroke-width="0.8"/>')
        ly = y0 + 21
        for lbl, col, style, _, _ in series_list:
            dash = ' stroke-dasharray="5,3"' if style == "dashed" else (' stroke-dasharray="2,3"' if style == "dotted" else "")
            lines.append(f'<line x1="{x0+18}" y1="{ly-3}" x2="{x0+38}" y2="{ly-3}" stroke="{col}" stroke-width="2.1"{dash}/>')
            lines.append(f'<text x="{x0+44}" y="{ly+1}" class="anno-sm">{escape(lbl)}</text>')
            ly += 18

    # Panel A: CU914 Nov 28 cold dip / monotonic cooling (absolute temp T(tau))
    fa914 = {x["cycle_idx"]: x for x in cdata["CU914"]["h0_false_alarms"]}
    rm914 = cdata["CU914"]["recipe_medians"]
    s_a = [
        ("138574 早期正常中位 (11/23-27)", C_SLATE, "dashed", rm914["138574_early_nov23_27"]["tau"], rm914["138574_early_nov23_27"]["temp_med"]),
        ("#1228 冷跌回弹 (fallback_A_r20, 分=22.1)", C_VERM, "solid", fa914[1228]["tau"], fa914[1228]["temp"]),
        ("#1230 停机后持续降温 (fpca_p4a, 分=14.4)", C_BLUE, "solid", fa914[1230]["tau"], fa914[1230]["temp"]),
    ]
    draw_curve_panel(
        86, 108, 670, 360,
        "A. CU914 11/28 冷跌回弹与单调降温误报（2/13 例，峰值仍低于常温）",
        30.0, 74.0, "检漏绝对温度 T (℃)", s_a, [35, 45, 55, 65, 70],
    )

    # Panel B: CU914 Dec 03-09 micro-bump false alarms (Delta T relative to t0-15..t0-5)
    def to_dt(item: dict) -> list[float | None]:
        base_vals = [v for t, v in zip(item["tau"], item["temp"]) if v is not None and -15 <= t <= -5]
        b = float(np.median(base_vals)) if base_vals else 0.0
        return [None if v is None else round(v - b, 3) for v in item["temp"]]

    s_b = [
        ("138574 早期正常中位 (11/23-27)", C_SLATE, "dashed", rm914["138574_early_nov23_27"]["tau"], rm914["138574_early_nov23_27"]["dt_med"]),
        ("138574 后期正常中位 (12/06-09)", C_TEAL, "dotted", rm914["138574_late_dec06_09"]["tau"], rm914["138574_late_dec06_09"]["dt_med"]),
        ("#1884 (12/04, +2.1℃, 分=2.63/2.00)", C_BLUE, "solid", fa914[1884]["tau"], to_dt(fa914[1884])),
        ("#1912 (12/06, +1.8℃, 分=2.54/2.10)", C_ORANGE, "solid", fa914[1912]["tau"], to_dt(fa914[1912])),
        ("#1995 (12/07, +1.3℃, 30s开模热)", C_VERM, "solid", fa914[1995]["tau"], to_dt(fa914[1995])),
        ("#2182 (12/09, +2.5℃, 分=4.99/4.24)", C_PURPLE, "solid", fa914[2182]["tau"], to_dt(fa914[2182])),
    ]
    draw_curve_panel(
        878, 108, 670, 360,
        "B. CU914 138574 基线微移型误报（10/13 例，0~20s 仅升 1.3~2.7℃）",
        -3.0, 16.0, "相对排气前温升 ΔT (℃)", s_b, [-2, 0, 2, 4, 8, 12, 16],
    )

    # Panel C: Field-only FAW false alarms (H0 passed!) on CU914 & CU920
    s_c = []
    faw914 = cdata["CU914"]["faw_only_samples"]
    faw920 = cdata["CU920"]["faw_only_samples"]
    cols_c = [C_BLUE, C_VERM, C_TEAL, C_ORANGE]
    picks_c = []
    if len(faw914) >= 2:
        picks_c.append(("CU914 原厂误报中位样", faw914[0], C_BLUE, "solid"))
        picks_c.append(("CU914 原厂误报高分位样", faw914[-1], C_VERM, "solid"))
    if len(faw920) >= 2:
        picks_c.append(("CU920 原厂误报中位样", faw920[0], C_TEAL, "dashed"))
        picks_c.append(("CU920 原厂误报高分位样", faw920[-1], C_ORANGE, "dashed"))
    for tag, item, col, st in picks_c:
        mm_s = f"{item['dm_minmax']:.1f}℃" if item["dm_minmax"] is not None else "NA"
        lbl = f"{tag} (#{item['cycle_idx']}, MinMax={mm_s}, H0分={item['h0_score']:.2f})"
        s_c.append((lbl, col, st, item["tau"], to_dt(item)))

    draw_curve_panel(
        86, 575, 670, 390,
        "C. 仅现场原厂 FAW 误报、冻结 H0 正常放行的典型排气曲线（12 月窗）",
        -3.0, 10.0, "相对排气前温升 ΔT (℃)", s_c, [-2, 0, 2, 4, 6, 8, 10],
    )

    # Panel D: Per-recipe FA rate comparison across all 7 machine-recipe regimes + t0 warning
    dx0, dy0, dw, dh = 878, 575, 670, 390
    dx1, dy1 = dx0 + dw, dy0 + dh
    lines.append(f'<text x="{dx0}" y="{dy0-10}" class="ptitle">D. 全 7 个机台-配方段正常参考误报率对比（‰）与排气时刻 t0</text>')
    lines.append(f'<rect x="{dx0}" y="{dy0}" width="{dw}" height="{dh}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    y_max_d = 185.0
    def myd(v: float) -> float:
        return dy1 - (min(v, y_max_d) / y_max_d) * dh

    for yt in [0, 25, 50, 75, 100, 125, 150, 175]:
        yy = myd(yt)
        lines.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{dx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    # 5 per 1000 target line (label placed cleanly above-right with white halo)
    y5 = myd(5.0)
    lines.append(f'<line x1="{dx0}" y1="{y5:.1f}" x2="{dx1}" y2="{y5:.1f}" stroke="{C_RED}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    lines.append(f'<rect x="{dx1-100}" y="{y5-25:.1f}" width="94" height="16" fill="#FFFFFF" fill-opacity="0.9"/>')
    lines.append(f'<text x="{dx1-6}" y="{y5-13:.1f}" text-anchor="end" class="anno-sm" font-weight="600" style="fill:{C_RED}">目标上限 5‰</text>')
    lines.append(f'<text x="{dx0-48}" y="{(dy0+dy1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 {dx0-48} {(dy0+dy1)/2:.1f})">正常参考误报率 (‰)</text>')

    t0_map = {
        ("CU914", "138574"): "t0=670s",
        ("CU914", "164045"): "t0=698s",
        ("CU914", "158984"): "t0=689s",
        ("CU920", "160580"): "t0=672s",
        ("CU920", "158301"): "t0=686s",
        ("CU920", "163525"): "t0=729s",
        ("CU920", "160071"): "t0=772s*",
    }
    n_reg = len(t2_all)
    g_w = dw / n_reg
    bw_d = 21.0
    for i, r in enumerate(t2_all.itertuples(index=False)):
        gx = dx0 + (i + 0.5) * g_w
        vals_d = [
            (-bw_d, float(r.faw_fa_per_1000), C_GRAY_BAR),
            (0.0, float(r.r20_fa_per_1000), C_TEAL),
            (bw_d, float(r.h0_fa_per_1000), C_VERM),
        ]
        for off, v, col in vals_d:
            bh = max(dy1 - myd(v), 1.5 if v > 0 else 0.0)
            if bh > 0:
                lines.append(f'<rect x="{gx+off-bw_d/2:.1f}" y="{myd(v):.1f}" width="{bw_d-2:.1f}" height="{bh:.1f}" fill="{col}"/>')
            if col == C_GRAY_BAR and v > 0:
                lines.append(f'<text x="{gx+off:.1f}" y="{myd(v)-4:.1f}" text-anchor="middle" class="anno-sm" style="fill:{C_SLATE}">{v:.1f}</text>')
            elif col == C_TEAL and v >= 15.0:
                lines.append(f'<text x="{gx+off:.1f}" y="{myd(v)-4:.1f}" text-anchor="middle" class="anno-sm" style="fill:{C_TEAL}">{v:.1f}</text>')
            elif col == C_VERM:
                y_lbl_v = myd(v) - 5.0 if v > 5.0 else (y5 - 4.0 if i < 6 else dy1 - 16.0)
                if v == 0.0:
                    y_lbl_v = dy1 - 2.5
                lines.append(f'<text x="{gx+off:.1f}" y="{y_lbl_v:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_VERM}">{v:.1f}</text>')

        lines.append(f'<text x="{gx:.1f}" y="{dy1+16}" text-anchor="middle" class="anno-sm" font-weight="700">{r.machine}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{dy1+30}" text-anchor="middle" class="tick">{r.recipe}</text>')
        t0_txt = t0_map.get((r.machine, r.recipe), "")
        t0_col = C_RED if "*" in t0_txt else C_SLATE
        lines.append(f'<text x="{gx:.1f}" y="{dy1+43}" text-anchor="middle" class="anno-sm" style="fill:{t0_col}">{t0_txt}</text>')

    # Legend top-right of Panel D
    lines.append(f'<rect x="{dx1-225}" y="{dy0+10}" width="215" height="72" fill="#FFFFFF" fill-opacity="0.94" stroke="{C_FRAME}" stroke-width="0.8"/>')
    for idx_l, (col, txt) in enumerate([
        (C_GRAY_BAR, "现场原厂 FAW 误报率"),
        (C_TEAL, "A_rt_r20 同折对照误报率"),
        (C_VERM, "冻结 H0 误报率 (数字标红)"),
    ]):
        ly = dy0 + 26 + idx_l * 18
        lines.append(f'<rect x="{dx1-215}" y="{ly-9}" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{dx1-197}" y="{ly}" class="anno-sm">{escape(txt)}</text>')
    lines.append(f'<text x="{dx1-6}" y="{dy0+97}" text-anchor="end" class="anno-sm" style="fill:{C_RED}">*CU920-160071 t0=772s 逼近800s窗顶</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    _render_svg_and_png(build_fig1_timeline(), "fig1_score_threshold_recipe_timeline")
    _render_svg_and_png(build_fig2_nov25_event(), "fig2_cu914_nov25_5tire_leak_audit")
    _render_svg_and_png(build_fig3_attribution(), "fig3_h0_vs_field_false_alarms_attribution")


if __name__ == "__main__":
    main()
