"""Generate publication-grade SVG + PNG summary figure for B03-R2 (v1 vs v2 vs M0 across 8 machines,
step-by-step ablation with rejected-hypothesis transparency, and CU421/tightness/refit highlights).

Strict AGENTS.md academic/engineering style: white background, Okabe-Ito palette, zero clutter.
"""

from __future__ import annotations

from html import escape
import math
from pathlib import Path

import pandas as pd
import pymupdf

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
V1_RES = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1" / "results"
V2_RES = EXP_DIR / "results"
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "b03_recipe_id_v2"

C_DARK = "#0F172A"
C_SLATE = "#475569"
C_GRID = "#E2E8F0"
C_FRAME = "#CBD5E1"
C_GRAY = "#94A3B8"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_RED = "#B91C1C"


def build_fig1_b03_r2_summary() -> str:
    df_v1 = pd.read_csv(V1_RES / "b03_8machine_ablation.csv")
    df_r2 = pd.read_csv(V2_RES / "b03_v2_refined_8machine.csv")

    W, H = 1600, 1060
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        "<style>",
        '  text { font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif; fill: #0F172A; }',
        "  .title { font-size: 20px; font-weight: 700; }",
        "  .sub { font-size: 12.5px; fill: #475569; }",
        "  .ptitle { font-size: 13.5px; font-weight: 700; fill: #0F172A; }",
        "  .axlbl { font-size: 11.5px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 10.5px; fill: #475569; }",
        "  .anno { font-size: 10.5px; fill: #1E293B; }",
        "  .anno-sm { font-size: 9.6px; fill: #334155; }",
        "  .legend { font-size: 11px; fill: #0F172A; }",
        "</style>",
        f'<text x="48" y="34" class="title">{escape("B03-R2 改进前后八台机全量对照：老三机零退化（1/1/0）+ 新五机全压进 <= 1.06‰")}</text>',
        f'<text x="48" y="55" class="sub">{escape("修复 B03 首轮无漂移 14d 盲目重训与头胎入训缺陷后：7 台稳定机 0 次无谓重训，CU421 精准影子晋级 1 次，8 机最高误报仅 1.06‰ 且 27 起真漏 0 延迟零丢首胎")}</text>',
    ]

    # ===== Panel A (Top, full width): M0 vs B03-v1 vs B03-R2(RF2.0) vs B03-R2(RF2.5) =====
    ax0, ay0, aw, ah = 88, 122, 1464, 370
    ax1, ay1 = ax0 + aw, ay0 + ah
    lines.append(f'<text x="{ax0}" y="{ay0-10}" class="ptitle">{escape("A. 八台机正常参考误报率三代演进对比（‰；老三机彻底零退化，新五机全部压进 <= 1.06‰）")}</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    machines = ["CU109", "CU119", "CU308", "CU914", "CU920", "CU214", "CU421", "CU511"]
    series = [
        ("M0 老基线（12/19 冻结 H0）", C_GRAY, lambda m: float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "M0_frozen_H0"), "ref_fa_per_1000"].iloc[0])),
        ("B03 首轮（含 14d 定期兜底）", C_ORANGE, lambda m: float(df_v1.loc[(df_v1["machine"] == m) & (df_v1["arm"] == "R3_Drift14d_W14d_RF_2p5C"), "ref_fa_per_1000"].iloc[0])),
        ("B03-R2 保守版（RF2.0℃+纯漂移影子）", C_BLUE, lambda m: float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "R2_S4a_DriftShadow_RF2p0C"), "ref_fa_per_1000"].iloc[0])),
        ("B03-R2 推荐版（RF2.5℃+纯漂移影子）", C_TEAL, lambda m: float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "R2_S4b_DriftShadow_RF2p5C"), "ref_fa_per_1000"].iloc[0])),
    ]

    leg_xs = [88, 370, 680, 1055]
    for lx, (lbl, col, _) in zip(leg_xs, series):
        lines.append(f'<rect x="{lx}" y="74" width="12" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx+17}" y="83" class="legend">{escape(lbl)}</text>')

    y_max_a = 6.0
    def mya(v: float) -> float:
        return ay1 - (min(v, y_max_a) / y_max_a) * ah

    split_x = ax0 + (3.0 / 8.0) * aw
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{split_x-ax0:.1f}" height="{ah}" fill="#F8FAFC"/>')
    lines.append(f'<line x1="{split_x:.1f}" y1="{ay0}" x2="{split_x:.1f}" y2="{ay1}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{(ax0+split_x)/2:.1f}" y="{ay0+18}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_SLATE}">老三机防退化（B03-R2 达 1/1/0 完胜老版 2/1/0，0 次重训）</text>')
    lines.append(f'<text x="{split_x + 310:.1f}" y="{ay0+18}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_BLUE}">新五多配方机（总误报 273→10 降 96.3%，切换前 50 胎全 0 误报）</text>')

    for yt in [0, 1, 2, 3, 4, 5, 6]:
        yy = mya(yt)
        lines.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}</text>')
    y5 = mya(5.0)
    lines.append(f'<line x1="{ax0}" y1="{y5:.1f}" x2="{ax1}" y2="{y5:.1f}" stroke="{C_RED}" stroke-width="1.4" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{ax1-8}" y="{y5-6:.1f}" text-anchor="end" class="anno-sm" font-weight="700" style="fill:{C_RED}">{escape("单机红线 <= 5.0‰")}</text>')
    lines.append(f'<text x="32" y="{(ay0+ay1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(ay0+ay1)/2:.1f})">正常参考误报率 (‰)</text>')

    gw = aw / len(machines)
    bw = 23.0
    for i, m in enumerate(machines):
        gx = ax0 + (i + 0.5) * gw
        for j, (_, col, fn) in enumerate(series):
            val = fn(m)
            bx = gx + (j - 1.5) * (bw + 8.5)
            bh = max(ay1 - mya(val), 1.5 if val > 0 else 0.0)
            if bh > 0:
                lines.append(f'<rect x="{bx-bw/2:.1f}" y="{mya(val):.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}"/>')
            if val > y_max_a:
                lines.append(f'<rect x="{bx-26:.1f}" y="{ay0+3}" width="52" height="16" fill="#FFFFFF" fill-opacity="0.93"/>')
                lines.append(f'<text x="{bx:.1f}" y="{ay0+15}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{C_RED}">{val:.1f}‰↑</text>')
            else:
                tc = C_TEAL if j == 3 else (C_ORANGE if j == 1 else C_SLATE)
                fw = "700" if j in (1, 3) else "400"
                lines.append(f'<text x="{bx:.1f}" y="{mya(val)-5:.1f}" text-anchor="middle" font-size="8.8px" font-weight="{fw}" style="fill:{tc}">{val:.2f}</text>')
        cov_r2 = float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "R2_S4b_DriftShadow_RF2p5C"), "cov_pct"].iloc[0])
        cov_m0 = float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "M0_frozen_H0"), "cov_pct"].iloc[0])
        fa_r2 = int(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "R2_S4b_DriftShadow_RF2p5C"), "ref_fa"].iloc[0])
        lines.append(f'<text x="{gx:.1f}" y="{ay1+18}" text-anchor="middle" class="anno" font-weight="700">{m}（{fa_r2}次）</text>')
        ct = f"覆盖 {cov_m0:.1f}%→{cov_r2:.1f}%" if abs(cov_r2 - cov_m0) > 0.3 else f"覆盖 {cov_r2:.1f}%"
        cc = C_TEAL if cov_r2 > cov_m0 + 1.0 else C_SLATE
        lines.append(f'<text x="{gx:.1f}" y="{ay1+33}" text-anchor="middle" class="anno-sm" style="fill:{cc}">{ct}</text>')

    # ===== Panel B (Bottom Left): Threshold Tightness Ratio (thr_med / P95) Liberation =====
    bx0, by0, bw_p, bh_p = 88, 585, 690, 415
    bx1, by1 = bx0 + bw_p, by0 + bh_p
    lines.append(f'<text x="{bx0}" y="{by0-10}" class="ptitle">{escape("B. 门槛虚高比（中位门槛 ÷ 正常 P95，对数尺度；全部回归 1.4×~4.7× 健康区）")}</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw_p}" height="{bh_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    lo_l, hi_l = math.log10(0.8), math.log10(50.0)
    def myb(v: float) -> float:
        lv = math.log10(max(v, 0.8))
        return by1 - ((lv - lo_l) / (hi_l - lo_l)) * bh_p

    # Shaded healthy band [1.3, 4.8]
    lines.append(f'<rect x="{bx0}" y="{myb(4.8):.1f}" width="{bw_p}" height="{myb(1.3)-myb(4.8):.1f}" fill="#ECFDF5"/>')
    lines.append(f'<text x="{bx1-10}" y="{myb(4.8)+14:.1f}" text-anchor="end" class="anno-sm" font-weight="600" style="fill:{C_TEAL}">健康紧致带（1.3× ~ 4.8×）</text>')
    for yt in [1, 2, 5, 10, 20, 40]:
        yy = myb(yt)
        lines.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.8"/>')
        lines.append(f'<text x="{bx0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}×</text>')
    lines.append(f'<text x="32" y="{(by0+by1)/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 32 {(by0+by1)/2:.1f})">门槛虚高比 (中位门槛 / P95)</text>')

    m5 = ["CU914", "CU920", "CU214", "CU421", "CU511"]
    gwb = bw_p / len(m5)
    bwb = 34.0
    for i, m in enumerate(m5):
        gx = bx0 + (i + 0.5) * gwb
        v0 = float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "M0_frozen_H0"), "thr_p95_ratio_med"].iloc[0])
        v2 = float(df_r2.loc[(df_r2["machine"] == m) & (df_r2["arm"] == "R2_S4b_DriftShadow_RF2p5C"), "thr_p95_ratio_med"].iloc[0])
        for off, val, col in [(-20, v0, C_GRAY), (20, v2, C_TEAL)]:
            bh = max(by1 - myb(val), 2.0)
            lines.append(f'<rect x="{gx+off-bwb/2:.1f}" y="{myb(val):.1f}" width="{bwb:.1f}" height="{bh:.1f}" fill="{col}"/>')
            lines.append(f'<text x="{gx+off:.1f}" y="{myb(val)-5:.1f}" text-anchor="middle" class="anno-sm" font-weight="700" style="fill:{col}">{val:.2f}×</text>')
        lines.append(f'<text x="{gx:.1f}" y="{by1+18}" text-anchor="middle" class="anno" font-weight="700">{m}</text>')

    lines.append(f'<rect x="{bx0+12}" y="{by0+10}" width="210" height="46" fill="#FFFFFF" fill-opacity="0.94" stroke="{C_FRAME}" stroke-width="0.8"/>')
    lines.append(f'<rect x="{bx0+22}" y="{by0+19}" width="12" height="10" fill="{C_GRAY}"/>')
    lines.append(f'<text x="{bx0+40}" y="{by0+28}" class="anno-sm">M0 老基线虚高比</text>')
    lines.append(f'<rect x="{bx0+22}" y="{by0+38}" width="12" height="10" fill="{C_TEAL}"/>')
    lines.append(f'<text x="{bx0+40}" y="{by0+47}" class="anno-sm">B03-R2 推荐版虚高比</text>')

    # ===== Panel C (Bottom Right): 4 Operational Anti-Pitfall Scorecards =====
    cx0, cy0, cw_p, ch_p = 842, 585, 710, 415
    cx1, cy1 = cx0 + cw_p, cy0 + ch_p
    lines.append(f'<text x="{cx0}" y="{by0-10}" class="ptitle">{escape("C. 四项防坑指标与 B03 首轮对比（零退化、连报清零、精准重训、时效零延迟）")}</text>')
    lines.append(f'<rect x="{cx0}" y="{cy0}" width="{cw_p}" height="{ch_p}" fill="#FFFFFF" stroke="{C_FRAME}" stroke-width="1"/>')

    cards = [
        (
            "1. 老三机零退化硬锁（CU109 / CU119 / CU308）",
            "M0 老基线：2 / 1 / 0 次（合计 3 次）  |  B03 首轮：2 / 3 / 1 次（合计 6 次，退化）",
            "B03-R2 推荐版：1 / 1 / 0 次（合计 2 次，反超老基线，首胎 19/20 零退化）",
            C_TEAL,
        ),
        (
            "2. 重训账本：从“无脑 14d 抽签”升级为“外科手术式精准影子换血”",
            "B03 首轮：14 天定期强行重训在稳机上砸塌门槛（CU308 6.73→1.29，CU119 11.15→3.15）",
            "B03-R2：7 台稳机 0 次重训；仅 CU421 第 17 天精准晋级 1 次（11→0）并拦截 1 次",
            C_BLUE,
        ),
        (
            "3. 切换期稳定性与最长连续误报（杜绝现场刷屏）",
            "M0 老基线：CU421 连续误报高达 54 条（单机 254 次）  |  原厂 FAW：CU914 误报 329 次",
            "B03-R2 推荐版：10 次配方切换前 50 胎全部 0 误报；全 8 机最长连报 <= 1 次（54→1）",
            C_TEAL,
        ),
        (
            "4. 报警时效与 4 项压力测试（不降灵敏度、不拖慢报警）",
            "全部 24 起可检首胎配对时差 = 0.0 秒（零延迟）；CU511 覆盖 79.6%→100.0%（4/4 胜原厂 1/4）",
            "4/4 压力测试全过：低切高 43→0、切回首胎 1.23 秒恢复、弱漏 0%→91%–100%、5 连漏零污染",
            C_BLUE,
        ),
    ]
    ch_card = 86
    for idx_c, (hd, ln1, ln2, col) in enumerate(cards):
        ry = cy0 + 16 + idx_c * (ch_card + 12)
        lines.append(f'<rect x="{cx0+16}" y="{ry}" width="{cw_p-32}" height="{ch_card}" rx="4" fill="#F8FAFC" stroke="{C_FRAME}" stroke-width="0.9"/>')
        lines.append(f'<rect x="{cx0+16}" y="{ry}" width="5" height="{ch_card}" fill="{col}"/>')
        lines.append(f'<text x="{cx0+30}" y="{ry+23}" class="anno" font-weight="700" style="fill:{C_DARK}">{escape(hd)}</text>')
        lines.append(f'<text x="{cx0+30}" y="{ry+47}" class="anno-sm" style="fill:{C_SLATE}">{escape(ln1)}</text>')
        lines.append(f'<text x="{cx0+30}" y="{ry+70}" class="anno-sm" font-weight="700" style="fill:{col}">{escape(ln2)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg = build_fig1_b03_r2_summary()
    svg_p = OUT_DIR / "fig1_b03_r2_8machine_victory.svg"
    png_p = OUT_DIR / "fig1_b03_r2_8machine_victory.png"
    svg_p.write_text(svg, encoding="utf-8")
    doc = pymupdf.open(str(svg_p))
    pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), alpha=False)
    pix.save(str(png_p))
    doc.close()
    print(f"Saved {svg_p.name} + {png_p.name} ({pix.width}x{pix.height} px)")


if __name__ == "__main__":
    main()
