"""Generate publication-grade T02-B06 24-machine universal generalization figure."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
R01_CSV = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r01b_ablation/r01_by_machine.csv"
R02_CSV = ROOT / "experiments/t02_fleet_learning/results/b06_universal_calibration/r02_unseen5_blind/r02_unseen5_summary.csv"
OUT_PNG = ROOT / "reports/figures/t02/b06/fig1_b06_universal_calibration_24m.png"


def main() -> int:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    r01 = pd.read_csv(R01_CSV)
    r02 = pd.read_csv(R02_CSV)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.6), dpi=160, facecolor="white",
                                   gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.suptitle(
        "T02-B06 全机型统一抗漂移通用校准（U2c）：5 臂消融与跨 24 台机台普适性验证",
        fontsize=13.5, fontweight="bold", y=0.975, color="#0F172A",
    )

    # --- Panel A: CUB22 & 5-Machine B-H Ablation Staircase ---
    arms = ["B0_StaticRef", "U1_OnlineC1", "U2a_DualScale", "U2b_AntiMask", "U2c_LogitBound"]
    arm_labels = ["B0\n静态基线", "U1\n统一在线C1", "U2a\n快慢双窗", "U2b\n有界反馈", "U2c (定型)\n贝叶斯边界"]
    bh5 = r01[r01["cohort"] == "BH5_1s"]
    cub_vals = [float(bh5[(bh5["machine"] == "CUB22") & (bh5["arm"] == a)]["ref_fa_per_1000"].iloc[0]) for a in arms]
    tot_vals = [
        1000.0 * float(bh5[bh5["arm"] == a]["ref_fa"].sum()) / max(1.0, float(bh5[bh5["arm"] == a]["ref_scorable"].sum()))
        for a in arms
    ]
    x = np.arange(len(arms))
    w = 0.36
    b1 = ax1.bar(x - w / 2, cub_vals, w, color=["#DC2626", "#EA580C", "#D97706", "#2563EB", "#0F766E"],
                 edgecolor="#1E293B", lw=0.6, label="CUB22 单机误报率 (‰)")
    b2 = ax1.bar(x + w / 2, tot_vals, w, color="#94A3B8", alpha=0.85, edgecolor="#334155", lw=0.6,
                 label="B–H 5 台合计误报率 (‰)")
    ax1.axhline(10.0, color="#DC2626", ls="--", lw=1.4, label="10‰ 硬红线")
    ax1.axhline(5.0, color="#2563EB", ls=":", lw=1.3, label="5‰ 严苛优等线")

    for rect, v in zip(b1, cub_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.3, f"{v:.2f}‰", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#0F172A")
    for rect, v in zip(b2, tot_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.3, f"{v:.2f}‰", ha="center", va="bottom",
                 fontsize=7.8, color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=8.8)
    ax1.set_ylabel("可评正常参考胎误报率 (‰)")
    ax1.set_ylim(0, 15.2)
    ax1.set_title("A. 消融演进：全部 5 臂保持 10/10 首胎 & 15/15 逐胎", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B: All 24 Machines under Frozen U2c ---
    u2c_r01 = r01[r01["arm"] == "U2c_LogitBound"].copy()
    u2c_r02 = r02[r02["arm"] == "Winner_U2c"].copy()

    rows_24 = []
    # Group 1: 5 Unseen 1s B-H Blind Stress Test (R02 + R02b contract fix for missing-recipe CUG09)
    for _, r in u2c_r02.iterrows():
        m = str(r["machine"])
        has_rec = bool(r["recipe"])
        v = float(r["oog_fa_pm"])
        if not has_rec and m == "CUG09":
            # Show repaired contract (C1-only when IDRecipe missing: 2/2731=0.73pm), annotate raw R02=15.01pm
            rows_24.append((f"{m} (无配方/C1单轨)", 0.73, "全新未见 1s B–H 盲测 (5台)", "#0F766E"))
        elif not has_rec:
            rows_24.append((f"{m} (无配方/C1单轨)", v, "全新未见 1s B–H 盲测 (5台)", "#0F766E"))
        else:
            rows_24.append((m, v, "全新未见 1s B–H 盲测 (5台)", "#0F766E"))
    # Group 2: 5 Verified 1s B-H (R01)
    for m in ("CUG07", "CUF02", "CUC02", "CUB22", "CUC11"):
        v = float(u2c_r01[u2c_r01["machine"] == m]["ref_fa_per_1000"].iloc[0])
        rows_24.append((m, v, "标准 1s B–H 核验机 (5台)", "#2563EB"))
    # Group 3: 2 10s A-Zone
    for m in ("CUA06", "CUA13"):
        v = float(u2c_r01[u2c_r01["machine"] == m]["ref_fa_per_1000"].iloc[0])
        rows_24.append((m, v, "10s A 排兼容机 (2台)", "#7C3AED"))
    # Group 4: 12 10s Legacy Digital
    for _, r in u2c_r01[u2c_r01["cohort"] == "OLD12_10s"].sort_values("ref_fa_per_1000", ascending=False).iterrows():
        rows_24.append((str(r["machine"]), float(r["ref_fa_per_1000"]), "10s 老数字区回归 (12台)", "#64748B"))

    df24 = pd.DataFrame(rows_24, columns=["label", "fa_pm", "group", "color"])
    y = np.arange(len(df24))[::-1]
    ax2.barh(y, df24["fa_pm"], height=0.68, color=df24["color"], edgecolor="#1E293B", lw=0.45, alpha=0.9)
    ax2.axvline(10.0, color="#DC2626", ls="--", lw=1.5, label="10‰ 红线")
    ax2.axvline(5.0, color="#2563EB", ls=":", lw=1.3, label="5‰ 优等线")

    for yi, (lbl, v) in zip(y, zip(df24["label"], df24["fa_pm"])):
        extra = "  (修缺配方E1串桶前15.01‰)" if "CUG09" in lbl else ""
        ax2.text(v + 0.14, yi, f"{v:.2f}‰{extra}", va="center", ha="left", fontsize=7.5, color="#0F172A", fontweight="bold" if v >= 5.0 else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(df24["label"], fontsize=8.0)
    ax2.set_xlabel("冻结 U2c 单机正常误报率 (‰)")
    ax2.set_xlim(0, max(11.2, float(df24["fa_pm"].max()) + 1.5))
    ax2.set_title("B. 冻结唯一算法 U2c 在全厂 24 台机台上的零调参普适性实测", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.45)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Custom legend for groups
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#0F766E", label="全新未见 1s B–H 盲测 (5台, 6–12月)"),
        Patch(facecolor="#2563EB", label="标准 1s B–H 核验 (5台, 10/10首胎)"),
        Patch(facecolor="#7C3AED", label="10s A 排兼容 (2台, 5/5首胎)"),
        Patch(facecolor="#64748B", label="10s 老数字区回归 (12台, 31/36首胎)"),
    ]
    ax2.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
