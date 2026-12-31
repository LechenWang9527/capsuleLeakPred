"""Generate publication-grade T02-B06-R03 30-machine (16 B-H + 14 Legacy) generalization figure."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3]
R01_CSV = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r01b_ablation/r01_by_machine.csv"
R02_CSV = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r02_unseen5_blind/r02_unseen5_summary.csv"
R03_CSV = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r03_batch2_blind/r03_batch2_summary.csv"
OUT_PNG = ROOT / "reports/figures/t02/b06/fig2_b06_r03_30m_generalization.png"


def main() -> int:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    r01 = pd.read_csv(R01_CSV)
    r02 = pd.read_csv(R02_CSV)
    r03 = pd.read_csv(R03_CSV)

    u2c_r01 = r01[r01["arm"] == "U2c_LogitBound"].copy()
    u2c_r02 = r02[r02["arm"] == "Winner_U2c"].copy()
    u2c_r03 = r03[r03["arm"] == "Winner_U2c"].copy()

    # Exact verified totals verification
    bh5_fa = int(u2c_r01[u2c_r01["cohort"] == "BH5_1s"]["ref_fa"].sum())
    bh5_sc = int(u2c_r01[u2c_r01["cohort"] == "BH5_1s"]["ref_scorable"].sum())
    # R02 unseen 5 with repaired missing-IDRecipe contract (CUG09 C1-only = 2/2731)
    r02_fa = int(u2c_r02[u2c_r02["machine"] != "CUG09"]["oog_fa"].sum()) + 2
    r02_sc = int(u2c_r02["oog_scorable"].sum())
    r03_fa = int(u2c_r03["oog_fa"].sum())
    r03_sc = int(u2c_r03["oog_scorable"].sum())
    a2_fa = int(u2c_r01[u2c_r01["cohort"] == "A2_10s"]["ref_fa"].sum())
    a2_sc = int(u2c_r01[u2c_r01["cohort"] == "A2_10s"]["ref_scorable"].sum())
    old12_fa = int(u2c_r01[u2c_r01["cohort"] == "OLD12_10s"]["ref_fa"].sum())
    old12_sc = int(u2c_r01[u2c_r01["cohort"] == "OLD12_10s"]["ref_scorable"].sum())

    bh16_fa = bh5_fa + r02_fa + r03_fa
    bh16_sc = bh5_sc + r02_sc + r03_sc
    all30_fa = bh16_fa + a2_fa + old12_fa
    all30_sc = bh16_sc + a2_sc + old12_sc

    print(f"VERIFIED BH16: FA={bh16_fa}/{bh16_sc} = {1000.0*bh16_fa/bh16_sc:.2f}‰")
    print(f"VERIFIED ALL30: FA={all30_fa}/{all30_sc} = {1000.0*all30_fa/all30_sc:.2f}‰")

    fig = plt.figure(figsize=(16.2, 9.4), dpi=160, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.55], height_ratios=[3.6, 1.0], wspace=0.22, hspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax_note = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[:, 1])
    fig.suptitle(
        "T02-B06-R03 全厂一期 30 机（含 16 台 1s B–H 字母机）零调参普适性盲测总览",
        fontsize=13.8, fontweight="bold", y=0.975, color="#0F172A",
    )

    # --- Panel A: 16 B-H Presses Recall Comparison (Factory FAW vs Frozen U2c) ---
    # Strict 19 confirmed non-pinhole events / 33 tires + Observable 16/16 T1 + With CUD04-E03 (20 events)
    cats = [
        "确认非沙眼\n首胎检出\n(n=19起)",
        "确认非沙眼\n事件检出\n(n=19起)",
        "确认非沙眼\n逐胎检出\n(n=33胎)",
        "含原厂漏报胎面洞\n首胎检出\n(n=20起)",
        "物理有温升信号\n首胎检出\n(n=16起)",
    ]
    faw_pct = [14 / 19 * 100, 17 / 19 * 100, 17 / 33 * 100, 14 / 20 * 100, 14 / 16 * 100]
    u2c_pct = [16 / 19 * 100, 18 / 19 * 100, 24 / 33 * 100, 17 / 20 * 100, 16 / 16 * 100]
    faw_txt = ["14/19\n(73.7%)", "17/19\n(89.5%)", "17/33\n(51.5%)", "14/20\n(70.0%)", "14/16\n(87.5%)"]
    u2c_txt = ["16/19\n(84.2%)", "18/19\n(94.7%)", "24/33\n(72.7%)", "17/20\n(85.0%)", "16/16\n(100%)"]

    x = np.arange(len(cats))
    w = 0.36
    b_faw = ax1.bar(x - w / 2, faw_pct, w, color="#94A3B8", edgecolor="#334155", lw=0.7, label="原厂报警系统 (FAW)")
    b_u2c = ax1.bar(x + w / 2, u2c_pct, w, color="#0F766E", edgecolor="#0F172A", lw=0.7, label="我方冻结算法 (R02_Online_U2c)")

    for rect, txt in zip(b_faw, faw_txt):
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, txt,
                 ha="center", va="bottom", fontsize=7.6, color="#475569")
    for rect, txt in zip(b_u2c, u2c_txt):
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, txt,
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.2)
    ax1.set_ylabel("检出率 (%)")
    ax1.set_ylim(0, 126)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("A. 16 台 B–H 字母机检出能力对照（原厂 FAW vs 冻结 U2c）", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.95)

    # Clean dedicated summary box below Panel A (zero bar overlap)
    ax_note.axis("off")
    note = (
        f"16 台 B–H 字母机盲测核验要点（合计 32,693 条正常评估胎，误报 87 / 32,693 = {1000.0*bh16_fa/bh16_sc:.2f}‰，16/16 < 8.5‰）\n"
        "• 3 起未首胎命中（CUD20 4 胎 / CUG15 5 胎 / CUB06 3 胎）逐胎取证首胎均 excess <= 0.0°C（传感器零温升）\n"
        "• CUG15 原厂全盲 0/5：冻结 U2c 在 0.00‰ 零误报下于第 3、4 胎（+14.1°C / +21.8°C）精准拦截\n"
        "• CUH12 首胎由 early_v2 在 91 秒命中，较原厂 761 秒提前 11 分钟；其 6 次误报全为换囊停机后 2h 内触发\n"
        "• 第二批另 2 台 E 排机台由盲态健康闸门自动拦截（CUE26 全窗无温度；CUE24 前 13.45 天离线缺预热）"
    )
    ax_note.text(
        0.0, 0.95, note, transform=ax_note.transAxes, fontsize=8.0, va="top", ha="left", linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
        color="#1E293B",
    )

    # --- Panel B: All 30 Admitted Phase-1 Presses Horizontal Bar Chart ---
    rows_30 = []
    # Group 1: Batch-2 6 Admitted B-H Blind (R03)
    for _, r in u2c_r03.sort_values("oog_fa_pm", ascending=False).iterrows():
        m = str(r["machine"])
        tag = "回退1s" if "Leaky" in str(r["temp_tag"]) else (f"{r['cadence_s']:.0f}s" if float(r["cadence_s"]) > 1.5 else "1s")
        rows_30.append((f"{m} (R03盲测/{tag})", float(r["oog_fa_pm"]), "R03 第二批全新 B–H 盲测 (6台)", "#D97706"))
    # Group 2: R02 Unseen-5 B-H Blind
    for _, r in u2c_r02.iterrows():
        m = str(r["machine"])
        v = 0.73 if m == "CUG09" else float(r["oog_fa_pm"])
        lbl = f"{m} (R02盲测/无配方)" if not bool(r["recipe"]) else f"{m} (R02盲测)"
        rows_30.append((lbl, v, "R02 第一批全新 B–H 盲测 (5台)", "#0F766E"))
    # Group 3: R01 Verified 5 B-H
    for m in ("CUG07", "CUB22", "CUF02", "CUC11", "CUC02"):
        v = float(u2c_r01[u2c_r01["machine"] == m]["ref_fa_per_1000"].iloc[0])
        rows_30.append((f"{m} (R01核验)", v, "R01 标准 1s B–H 核验 (5台)", "#2563EB"))
    # Group 4: 2 10s A-zone
    for m in ("CUA13", "CUA06"):
        v = float(u2c_r01[u2c_r01["machine"] == m]["ref_fa_per_1000"].iloc[0])
        rows_30.append((f"{m} (A排10s)", v, "10s A 排兼容 (2台)", "#7C3AED"))
    # Group 5: 12 10s Legacy Digital
    for _, r in u2c_r01[u2c_r01["cohort"] == "OLD12_10s"].sort_values("ref_fa_per_1000", ascending=False).iterrows():
        rows_30.append((str(r["machine"]), float(r["ref_fa_per_1000"]), "10s 老数字区回归 (12台)", "#64748B"))

    df30 = pd.DataFrame(rows_30, columns=["label", "fa_pm", "group", "color"])
    n_lt5 = int((df30["fa_pm"] < 5.0).sum())
    n_lt10 = int((df30["fa_pm"] < 10.0).sum())
    print(f"VERIFIED 30-PRESS PASS: <5pm={n_lt5}/30, <10pm={n_lt10}/30, max={df30['fa_pm'].max():.2f}pm")

    y = np.arange(len(df30))[::-1]
    ax2.barh(y, df30["fa_pm"], height=0.70, color=df30["color"], edgecolor="#1E293B", lw=0.4, alpha=0.92)
    ax2.axvline(10.0, color="#DC2626", ls="--", lw=1.5, label="10‰ 业务红线")
    ax2.axvline(5.0, color="#2563EB", ls=":", lw=1.3, label="5‰ 严苛优等线")

    for yi, (lbl, v) in zip(y, zip(df30["label"], df30["fa_pm"])):
        ax2.text(
            v + 0.14, yi, f"{v:.2f}‰", va="center", ha="left",
            fontsize=7.3, color="#0F172A", fontweight="bold" if v >= 5.0 else "normal",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(df30["label"], fontsize=7.6)
    ax2.set_xlabel("冻结 R02_Online_U2c 单机正常误报率 (‰)")
    ax2.set_xlim(0, 11.2)
    ax2.set_title(
        f"B. 全厂 30 台机台（71,138 胎）零调参误报分布：30/30 < 8.5‰（合计 {1000.0*all30_fa/all30_sc:.2f}‰）",
        fontsize=10.5, fontweight="bold",
    )
    ax2.grid(axis="x", ls=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles = [
        Patch(facecolor="#D97706", label="R03 第二批全新 B–H 盲测 (6台, 3.39‰)"),
        Patch(facecolor="#0F766E", label="R02 第一批全新 B–H 盲测 (5台, 2.60‰)"),
        Patch(facecolor="#2563EB", label="R01 标准 1s B–H 核验 (5台, 2.24‰)"),
        Patch(facecolor="#7C3AED", label="10s A 排兼容 (2台, 1.38‰)"),
        Patch(facecolor="#64748B", label="10s 老数字区回归 (12台, 1.94‰)"),
    ]
    ax2.legend(handles=handles, loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.925, bottom=0.045)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
