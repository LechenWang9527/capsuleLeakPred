"""Generate publication-grade T02-B04-R01 ablation & physical ceiling figure (SVG -> PNG)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES_DIR = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm/r01_run01"
OUT_DIR = ROOT / "reports/figures/t02/b04"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    arm_df = pd.read_csv(RES_DIR / "summary_arms.csv").set_index("arm")
    W, H = 1520, 860
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        "<style>",
        'text { font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif; }',
        ".title { font-size: 20px; font-weight: 700; fill: #0F172A; }",
        ".sub { font-size: 12.5px; fill: #475569; }",
        ".sec { font-size: 14.5px; font-weight: 700; fill: #0F172A; }",
        ".ax { font-size: 11px; fill: #334155; }",
        ".note { font-size: 11px; fill: #64748B; }",
        "</style>",
        '<text x="36" y="38" class="title">T02-B04-R01：10‰ 误报预算下 12 机算法极限消融与老三通道物理上限验证</text>',
        '<text x="36" y="61" class="sub">先锁后评 15/15 SHA-256 核验 | 全部 8 个消融臂在老 3 通道上首胎均锁死 30/36 (83.3%)，M2 热起温门控根治冷起步误报并保住 PT100 3/3</text>',
    ]

    # --- Left Panel: 8-Arm Ablation Table + Worst-Machine FA Bar ---
    lx, ly, lw, lh = 36, 82, 820, 728
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    parts.append(f'<text x="{lx + 20}" y="{ly + 30}" class="sec">{_esc("一、12 台机 8 臂同口径单因子消融（目标：首胎 >= 95%，单机误报 < 10‰）")}</text>')

    arm_labels = [
        ("M0_online", "M0 基线 C1 (5‰ 在线)"),
        ("M1a", "M1a 仅放宽 10‰ 标定"),
        ("M1b", "M1b 10‰ + 降门限 1.5°C"),
        ("M2", "M2 热起温前段降温 + C1"),
        ("M3", "M3 相位对齐 0–45s 宽窗"),
        ("M4", "M4 保压段压-阀平衡"),
        ("M5", "M5 三引擎 NP 融合"),
        ("D1", "D1 诊断：M5 + 2连弱偏离"),
    ]

    px0, py0, pw, ph = lx + 210, ly + 72, 370, 560
    # X scale 0..45‰ (clamped at 45 for M4=84.5 with break mark)
    xmax = 45.0
    for xv in (0.0, 5.0, 10.0, 20.0, 30.0, 40.0):
        gx = px0 + xv / xmax * pw
        col = "#DC2626" if xv == 10.0 else ("#2563EB" if xv == 5.0 else "#E2E8F0")
        sw = "1.8" if xv == 10.0 else ("1.3" if xv == 5.0 else "0.9")
        dash = ' stroke-dasharray="5,3"' if xv in (5.0, 10.0) else ""
        parts.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        parts.append(f'<text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="ax">{xv:.0f}‰</text>')
    parts.append(f'<text x="{px0 + 5.0/xmax*pw:.1f}" y="{py0 - 10}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#2563EB">5‰</text>')
    parts.append(f'<text x="{px0 + 10.0/xmax*pw:.1f}" y="{py0 - 10}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#DC2626">10‰ 红线</text>')
    parts.append(f'<text x="{px0 + pw/2:.1f}" y="{py0 + ph + 40}" text-anchor="middle" class="ax" font-weight="600">单机最差误报率（‰，超过 10‰ 即淘汰）</text>')

    # Right summary columns inside left panel: First-Tire | Event | Pass(<10‰)
    cx_t1, cx_ev, cx_ps = lx + 640, lx + 712, lx + 776
    parts.append(f'<text x="{cx_t1}" y="{py0 - 10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">首胎命中</text>')
    parts.append(f'<text x="{cx_ev}" y="{py0 - 10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">事件命中</text>')
    parts.append(f'<text x="{cx_ps}" y="{py0 - 10}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">达标机数</text>')

    rh = ph / len(arm_labels)
    for idx, (ak, albl) in enumerate(arm_labels):
        r = arm_df.loc[ak]
        cy = py0 + idx * rh + rh * 0.5
        if idx % 2 == 1:
            parts.append(f'<rect x="{lx + 14}" y="{py0 + idx * rh:.1f}" width="{lw - 28}" height="{rh:.1f}" fill="#F8FAFC"/>')
        w_fa = float(r["worst_fa_per_1000"])
        wm = str(r["worst_machine"])
        ok10 = w_fa < 10.0
        bcol = "#0F766E" if w_fa <= 5.0 else ("#2563EB" if ok10 else "#DC2626")
        bw = max(4.0, min(xmax, w_fa) / xmax * pw)
        bh = 24.0
        parts.append(f'<text x="{px0 - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="{"700" if ak in ("M0_online","M1a","M2") else "400"}" fill="#0F172A">{_esc(albl)}</text>')
        parts.append(f'<rect x="{px0}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{bcol}" fill-opacity="0.86"/>')
        vtxt = f"{w_fa:.2f}‰ ({wm})" + (" [截断]" if w_fa > xmax else "")
        vx = min(px0 + bw + 6.0, px0 + pw - 90.0) if w_fa > xmax else (px0 + bw + 6.0)
        vfill = "#FFFFFF" if w_fa > xmax else bcol
        if w_fa > xmax:
            vx = px0 + pw - 135.0
        parts.append(f'<rect x="{vx - 2:.1f}" y="{cy - 8:.1f}" width="{len(vtxt)*6.5 + 8:.1f}" height="16" rx="2" fill="{"#DC2626" if w_fa > xmax else "#FFFFFF"}" fill-opacity="0.90"/>')
        parts.append(f'<text x="{vx:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="700" fill="{vfill}">{vtxt}</text>')

        t1_s = f"{int(r['first_hits'])}/36"
        ev_s = f"{int(r['event_hits'])}/36"
        ps_s = f"{int(r['pass_lt_10pm'])}/12"
        parts.append(f'<text x="{cx_t1}" y="{cy + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1E3A8A">{t1_s}</text>')
        parts.append(f'<text x="{cx_ev}" y="{cy + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{"#0F766E" if int(r["event_hits"]) >= 34 else "#334155"}">{ev_s}</text>')
        parts.append(f'<text x="{cx_ps}" y="{cy + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{"#0F766E" if int(r["pass_lt_10pm"]) == 12 else "#DC2626"}">{ps_s}</text>')

    parts.append(f'<text x="{lx + 20}" y="{ly + lh - 18}" font-size="11" fill="#64748B">注：老 3 通道上 8 臂首胎均为 30/36 (83.3%)；M1a 事件 34/36 (94.4%)、误报 0.87‰；M3/M4 证伪淘汰。</text>')

    # --- Right Top Panel: Cold-Start Fix Proof (R04-F vs B04-M2 on CU914 & CU512) ---
    rx, ry1, rw, rh1 = 876, 82, 608, 344
    parts.append(f'<rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx + 20}" y="{ry1 + 30}" class="sec">二、引擎 1 热起温双门控：根治 R04 冷起步连环误报</text>')
    parts.append(f'<text x="{rx + 20}" y="{ry1 + 52}" font-size="11" fill="#64748B">旧版 R04-F（5‰）在 CU914/512 爆冷起步误报；新版 M2（10‰）反全员压回 5‰ 内</text>')

    bx0, by0, bpw, bph = rx + 96, ry1 + 84, 440, 198
    bxmax = 10.0
    for xv in (0, 2, 5, 8, 10):
        gx = bx0 + xv / bxmax * bpw
        is5 = (xv == 5)
        parts.append(f'<line x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0 + bph}" stroke="{"#2563EB" if is5 else "#E2E8F0"}" stroke-width="{"1.5" if is5 else "0.9"}"{" stroke-dasharray=\"5,3\"" if is5 else ""}/>')
        parts.append(f'<text x="{gx:.1f}" y="{by0 + bph + 18}" text-anchor="middle" class="ax">{xv}‰</text>')

    fix_cases = [
        ("CU914", 8.19, 0.34, "24 -> 1 次 (灭23连报)"),
        ("CU512", 5.87, 4.40, "16 -> 12 次 (<5‰)"),
        ("12机最差", 8.19, 4.76, "10/12 -> 12/12 <=5‰"),
    ]
    gh = bph / len(fix_cases)
    for i, (ml, old_v, new_v, note_s) in enumerate(fix_cases):
        gy = by0 + i * gh
        parts.append(f'<text x="{bx0 - 10}" y="{gy + gh * 0.56:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0F172A">{ml}</text>')
        w_old = old_v / bxmax * bpw
        w_new = max(4.0, new_v / bxmax * bpw)
        parts.append(f'<rect x="{bx0}" y="{gy + 10:.1f}" width="{w_old:.1f}" height="17" rx="2.5" fill="#EF4444" fill-opacity="0.78"/>')
        parts.append(f'<text x="{bx0 + w_old + 6:.1f}" y="{gy + 22.5:.1f}" font-size="10.5" font-weight="700" fill="#B91C1C">旧 R04-F: {old_v:.2f}‰</text>')
        parts.append(f'<rect x="{bx0}" y="{gy + 32:.1f}" width="{w_new:.1f}" height="17" rx="2.5" fill="#0F766E"/>')
        parts.append(f'<text x="{bx0 + w_new + 6:.1f}" y="{gy + 44.5:.1f}" font-size="10.5" font-weight="700" fill="#0F766E">{_esc(f"新 B04-M2: {new_v:.2f}‰ ({note_s})")}</text>')

    parts.append(f'<text x="{rx + 20}" y="{ry1 + rh1 - 16}" font-size="11" fill="#64748B">热力学双门控（高起温 + 升压后高于常态 + 降温配方）零标签全自动阻断冷起步误报。</text>')

    # --- Right Bottom Panel: Sensor Physics Contrast (Old 3-Channel vs PT100InBladder) ---
    ry2, rh2 = 446, 364
    parts.append(f'<rect x="{rx}" y="{ry2}" width="{rw}" height="{rh2}" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    parts.append(f'<text x="{rx + 20}" y="{ry2 + 30}" class="sec">三、突破首胎 95% 关键结论：老外置温控盲区 vs 胶囊内 PT100</text>')
    parts.append(f'<text x="{rx + 20}" y="{ry2 + 52}" font-size="11" fill="#64748B">同一套 B04-M2 引擎在不同主测温点上的首胎实测对比（两池独立核算，不合并）</text>')

    sx0, sy0, spw, sph = rx + 160, ry2 + 86, 390, 195
    for xv in (0, 25, 50, 75, 95, 100):
        gx = sx0 + xv / 100.0 * spw
        is95 = (xv == 95)
        parts.append(f'<line x1="{gx:.1f}" y1="{sy0}" x2="{gx:.1f}" y2="{sy0 + sph}" stroke="{"#DC2626" if is95 else "#E2E8F0"}" stroke-width="{"1.8" if is95 else "0.9"}"{" stroke-dasharray=\"5,3\"" if is95 else ""}/>')
        if not is95:
            parts.append(f'<text x="{gx:.1f}" y="{sy0 + sph + 18}" text-anchor="middle" font-size="10.5" fill="#475569">{xv}%</text>')
    parts.append(f'<text x="{sx0 + 0.95*spw:.1f}" y="{sy0 - 8}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#DC2626">95% 目标线</text>')

    s_bars = [
        ("老12机 · 外置检漏温\n(M0~D1 全部8臂)", 83.3, "30/36 (物理天花板)", "#64748B"),
        ("新3机 · 胶囊内 PT100\n(仅用排气 M0 基线)", 33.3, "1/3 (仅排气漏2起)", "#94A3B8"),
        ("新3机 · 胶囊内 PT100\n(启用 B04-M2 引擎1)", 100.0, "3/3 首胎 · 8/8 胎全中!", "#0F766E"),
    ]
    sgh = sph / len(s_bars)
    for i, (slbl, pct, vtxt, scol) in enumerate(s_bars):
        cy = sy0 + i * sgh + sgh * 0.5
        lines = slbl.split("\n")
        parts.append(f'<text x="{sx0 - 10}" y="{cy - 3:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#0F172A">{_esc(lines[0])}</text>')
        parts.append(f'<text x="{sx0 - 10}" y="{cy + 13:.1f}" text-anchor="end" font-size="10" fill="#64748B">{_esc(lines[1])}</text>')
        bw = pct / 100.0 * spw
        parts.append(f'<rect x="{sx0}" y="{cy - 14:.1f}" width="{bw:.1f}" height="28" rx="4" fill="{scol}"/>')
        tx = sx0 + bw - 8.0 if pct > 65 else sx0 + bw + 8.0
        anc = "end" if pct > 65 else "start"
        tcol = "#FFFFFF" if pct > 65 else scol
        parts.append(f'<text x="{tx:.1f}" y="{cy + 4:.1f}" text-anchor="{anc}" font-size="11.5" font-weight="700" fill="{tcol}">{pct:.1f}% · {vtxt}</text>')

    parts.append(f'<text x="{rx + 20}" y="{ry2 + rh2 - 18}" font-size="11" fill="#64748B">结论：老 3 通道已穷尽极限，立即进入 T02-B05 扩导 PT100/CTC/EST 通道冲刺 95%！</text>')

    parts.append(f'<text x="36" y="{H - 16}" font-size="11" fill="#64748B">来源：experiments/t02_fleet_learning/results/b04_high_recall_10pm/r01_run01/（11/11 单测通过，M0_online 132/132 项零误差复现）。</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_p = OUT_DIR / "fig1_b04_r01_ablation_and_ceiling.svg"
    svg_p.write_text(build_svg(), encoding="utf-8")
    print("Wrote", svg_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
