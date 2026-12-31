"""Side-by-side comparison: CUK19 (200C internal probe) vs regular 60C external-probe presses (CUG07 / CUC02)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
CUK_RAW = ROOT / "data/raw/fast_probe_20261230/CUK19/CUK19_FC60_20261222_000000-20261224_235959.csv"
CUK_CYC = ROOT / "experiments/t02_fleet_learning/results/b05_plc_probe/cuk19_pt100_cycles.csv"
NPZ_DIR = ROOT / "data/interim/t02_dataset/case_replay_20261230"
DEC_DIR = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm/r02_run01"
OUT_PNG = ROOT / "reports/figures/t02/b05/cuk19_vs_normal_60c_comparison.png"


def load_pt100_case(machine: str, c0: int, n_lookback: int = 150, t_len: int = 720):
    z = np.load(NPZ_DIR / f"{machine}.npz", allow_pickle=True)
    df = pd.read_csv(DEC_DIR / f"pt100_{machine}_decisions.csv")
    pt, rec = z["pt100"], z["recipe"]
    r0 = df[df["cycle_idx"] == c0].iloc[0]
    s0, a0 = int(r0["start_s"]), int(r0["anchor_s"])
    rec0 = float(rec[s0 + 100])
    prev = df[(df["cycle_idx"] < c0) & (df["cycle_idx"] >= c0 - n_lookback)]
    nm_full, nm_exh = [], []
    for _, r in prev.iterrows():
        s, a = int(r["start_s"]), r["anchor_s"]
        if np.isnan(a):
            continue
        a = int(a)
        if abs(float(rec[s + 100]) - rec0) > 0.5:
            continue
        if a - s < 550 or s + t_len > len(pt) or a + 45 > len(pt):
            continue
        nm_full.append(pt[s : s + t_len])
        tpre = float(np.nanmedian(pt[a - 40 : a - 10]))
        nm_exh.append(pt[a - 15 : a + 45] - tpre)
    nm_full = np.asarray(nm_full)
    nm_exh = np.asarray(nm_exh)
    lk_full = pt[s0 : s0 + t_len]
    lk_tpre = float(np.nanmedian(pt[a0 - 40 : a0 - 10]))
    lk_exh = pt[a0 - 15 : a0 + 45] - lk_tpre
    return {
        "nm_full": nm_full,
        "lk_full": lk_full,
        "nm_exh": nm_exh,
        "lk_exh": lk_exh,
        "a_rel": a0 - s0,
        "rec": int(rec0),
    }


def load_cuk19():
    tbl = pacsv.read_csv(
        CUK_RAW,
        read_options=pacsv.ReadOptions(skip_rows=1, block_size=16 << 20),
        convert_options=pacsv.ConvertOptions(
            include_columns=["Tag", "Value"],
            column_types={"Tag": pa.string(), "Value": pa.string()},
        ),
    )

    def get_col(suf: str) -> np.ndarray:
        m = pc.equal(tbl["Tag"], "CUK19_" + suf)
        v = pc.filter(tbl["Value"], m)
        v = pc.if_else(pc.equal(v, ""), None, v)
        return v.cast(pa.float64()).to_numpy(zero_copy_only=False)

    pt = get_col("CU_CU_TemperaturePT100InBladder_Actual")
    pr = get_col("CU_CU_PressureInBladder_Actual")
    cuk = pd.read_csv(CUK_CYC)
    lk = cuk[cuk["is_fc60_leak"]].sort_values("cycle_k").reset_index(drop=True)
    rec0 = float(lk.iloc[0]["recipe"])
    k0 = int(lk.iloc[0]["cycle_k"])
    nm = cuk[(~cuk["is_fc60_leak"]) & (cuk["recipe"] == rec0) & (cuk["cycle_k"] < k0) & (cuk["t_lat30"] > 198.0)]

    def find_anchor(s0: int, dur: int, h16: int) -> int:
        seg = pr[s0 : s0 + dur]
        if h16 < 0 or dur <= h16 + 220:
            return -1
        d = np.flatnonzero(seg[h16 + 200 :] < 8.0)
        return (h16 + 200 + int(d[0])) if len(d) else -1

    T_FULL = 860
    nm_full, nm_chg, nm_exh = [], [], []
    for _, r in nm.iterrows():
        s0, dur, h16 = int(r["start_s"]), int(r["dur_s"]), int(r["h16_s"])
        if dur < T_FULL or h16 < 35:
            continue
        nm_full.append(pt[s0 : s0 + T_FULL])
        if s0 + h16 + 95 <= len(pt):
            nm_chg.append(pt[s0 + h16 - 10 : s0 + h16 + 95])
        a = find_anchor(s0, dur, h16)
        if a > 50 and s0 + a + 45 <= len(pt):
            tpre = float(np.nanmedian(pt[s0 + a - 40 : s0 + a - 10]))
            nm_exh.append(pt[s0 + a - 15 : s0 + a + 45] - tpre)

    lk_full, lk_chg, lk_exh = [], [], []
    for _, r in lk.iterrows():
        s0, dur, h16 = int(r["start_s"]), int(r["dur_s"]), int(r["h16_s"])
        lk_full.append(pt[s0 : s0 + T_FULL])
        lk_chg.append(pt[s0 + h16 - 10 : s0 + h16 + 95])
        a = find_anchor(s0, dur, h16)
        tpre = float(np.nanmedian(pt[s0 + a - 40 : s0 + a - 10]))
        lk_exh.append(pt[s0 + a - 15 : s0 + a + 45] - tpre)

    return {
        "nm_full": np.asarray(nm_full),
        "nm_chg": np.asarray(nm_chg),
        "nm_exh": np.asarray(nm_exh),
        "lk_full": np.asarray(lk_full),
        "lk_chg": np.asarray(lk_chg),
        "lk_exh": np.asarray(lk_exh),
        "rec": int(rec0),
    }


def main() -> int:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    g07 = load_pt100_case("CUG07", 3200, n_lookback=150, t_len=720)
    c02 = load_pt100_case("CUC02", 3113, n_lookback=150, t_len=700)
    k19 = load_cuk19()

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=160, facecolor="white")
    fig.suptitle(
        "同名 PT100InBladder 两种物理体系直观对比：CUK19（200°C 胶囊内置探头）vs 常规 60°C 外置探头（CUG07 / CUC02）",
        fontsize=13, fontweight="bold", y=0.978, color="#0F172A",
    )

    c_blue = "#1D4ED8"
    c_blue_band = "#BFDBFE"
    c_teal = "#0F766E"
    c_teal_band = "#CCFBF1"
    c_red = "#DC2626"
    c_orange = "#D97706"
    c_gray = "#374151"
    c_gray_band = "#CBD5E1"

    # === Panel A: Same-Axis Full-Cycle Overlay (45..215°C) ===
    ax = axes[0, 0]
    xk = np.arange(k19["nm_full"].shape[1])
    xg = np.arange(g07["nm_full"].shape[1])

    # CUK19 (200°C internal)
    ax.fill_between(xk, np.nanpercentile(k19["nm_full"], 5, axis=0), np.nanpercentile(k19["nm_full"], 95, axis=0),
                    color=c_blue_band, alpha=0.8)
    ax.plot(xk, np.nanmedian(k19["nm_full"], axis=0), color=c_blue, lw=2.2, label="CUK19 正常胎 (200°C 内置：两头低、中间高)")
    ax.plot(xk, k19["lk_full"][0], color="#7C3AED", lw=1.6, ls="--", label="CUK19 漏气首胎 T1 (充压/排气往下掉)")

    # CUG07 (60°C external)
    ax.fill_between(xg, np.nanpercentile(g07["nm_full"], 5, axis=0), np.nanpercentile(g07["nm_full"], 95, axis=0),
                    color=c_teal_band, alpha=0.9)
    ax.plot(xg, np.nanmedian(g07["nm_full"], axis=0), color=c_teal, lw=2.2, label="常规机台 CUG07 正常胎 (60°C 外置：两头高、中间低)")
    ax.plot(xg, g07["lk_full"], color=c_red, lw=2.1, label="常规机台 CUG07 漏气首胎 T1 (一路往上飙至 100°C)")

    # Double-headed gap arrow between 191°C and 55°C cleanly placed at x=560
    ax.annotate("", xy=(560, 190), xytext=(560, 56),
                arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.6, ls="--"))
    ax.text(576, 144, "稳态温差 ~140°C！\n同名字段，形状倒置：\n• CUK19 胶囊内测蒸汽\n• 常规机台外侧测温升",
            fontsize=8.2, color="#1E293B", fontweight="bold", va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", lw=0.9))

    ax.set_title("A. 同一温度坐标轴下全周期直接对比（45–215°C）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("周期内时间 (秒)")
    ax.set_ylabel("PT100InBladder (°C)")
    ax.set_xlim(0, 860)
    ax.set_ylim(45, 218)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.105, 0.80), fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # === Panel B: Regular 60°C External Probe (CUG07) Zoom ===
    ax = axes[0, 1]
    ax.fill_between(xg, np.nanpercentile(g07["nm_full"], 5, axis=0), np.nanpercentile(g07["nm_full"], 95, axis=0),
                    color=c_gray_band, alpha=0.85, label=f"正常胎 5%–95% 区间 (n={len(g07['nm_full'])})")
    ax.plot(xg, np.nanmedian(g07["nm_full"], axis=0), color=c_gray, lw=2.0, label="常规正常胎中位数 (合模后冷却至 54°C)")
    ax.plot(xg, g07["lk_full"], color=c_red, lw=2.3, label="常规漏气首胎 T1 (热蒸汽窜出，飙升至 100°C)")
    ax.fill_between(xg, np.nanmedian(g07["nm_full"], axis=0), g07["lk_full"],
                    where=(g07["lk_full"] > np.nanmedian(g07["nm_full"], axis=0)),
                    color="#FECACA", alpha=0.45)
    ax.annotate("常规 60°C 探头漏气特征：向上猛飙 (↑)\n保压段比正常高出 +37 ~ +45.7°C！",
                xy=(450, 97.5), xytext=(220, 74.5),
                arrowprops=dict(arrowstyle="->", color=c_red, lw=1.6),
                fontsize=8.6, fontweight="bold", color=c_red,
                bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=c_red, lw=0.9))
    ax.set_title("B. 常规 60°C 外置探头代表（CUG07）：漏气 = 温度往上飙", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("周期内时间 (秒)")
    ax.set_ylabel("PT100InBladder (°C)")
    ax.set_xlim(0, 720)
    ax.set_ylim(48, 106)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    # === Panel C: CUK19 (200°C Internal Probe) Charging Zoom ===
    ax = axes[1, 0]
    xc = np.arange(-10, 95)
    ax.axvline(0, color="#2563EB", ls="--", lw=1.2, label="内压达 16 bar (t=0s)")
    ax.fill_between(xc, np.nanpercentile(k19["nm_chg"], 1, axis=0), np.nanpercentile(k19["nm_chg"], 99, axis=0),
                    color=c_blue_band, alpha=0.85, label=f"CUK19 正常胎 1%–99% 区间 (n={len(k19['nm_chg'])})")
    ax.plot(xc, np.nanmedian(k19["nm_chg"], axis=0), color=c_gray, lw=2.0, label="CUK19 正常胎中位数 (峰值 205.2°C)")
    ax.plot(xc, k19["lk_chg"][0], color=c_blue, lw=2.4, label="CUK19 漏气首胎 T1 (充压 0–30s 均值低 1.65°C)")
    for i in range(1, len(k19["lk_chg"])):
        ax.plot(xc, k19["lk_chg"][i], color=c_orange, lw=1.2, ls="--", alpha=0.85,
                label="CUK19 后续报废 T2–T5" if i == 1 else None)
    ax.annotate("CUK19 200°C 内置探头漏气特征：向下掉温 (↓)\n蒸汽外泄导致内温偏低 -1.65°C (0.5% 极值)\n方向与常规 60°C 探头完全相反！",
                xy=(18, 202.0), xytext=(23, 197.8),
                arrowprops=dict(arrowstyle="->", color=c_blue, lw=1.6),
                fontsize=8.4, fontweight="bold", color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=c_blue, lw=0.9))
    ax.set_title("C. CUK19 200°C 内置探头充压放大：漏气 = 温度往下掉", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对内压达到 16 bar 的时间 (秒)")
    ax.set_ylabel("PT100InBladder (°C)")
    ax.set_xlim(-5, 94)
    ax.set_ylim(192, 206.5)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # === Panel D: Exhaust Deviation ΔT = Leak - Normal Median (Head-to-Head!) ===
    ax = axes[1, 1]
    xe = np.arange(-15, 45)
    ax.axhline(0, color="#111827", lw=1.3, ls="-", alpha=0.75)
    ax.axvline(0, color="#64748B", lw=1.1, ls="--", label="开始排气泄压 (E=0s)")
    ax.axhspan(0, 38, color="#FEF2F2", alpha=0.45)
    ax.axhspan(-22, 0, color="#EFF6FF", alpha=0.55)

    c02_diff = c02["lk_exh"] - np.nanmedian(c02["nm_exh"], axis=0)
    k19_nm_exh_med = np.nanmedian(k19["nm_exh"], axis=0)
    k19_diffs = k19["lk_exh"] - k19_nm_exh_med
    c02_pk = float(np.nanmax(c02_diff))
    t1_min = float(np.nanmin(k19_diffs[0]))
    t25_lo = float(np.nanmin(k19_diffs[1:]))
    t25_hi = float(np.nanmax(np.nanmin(k19_diffs[1:], axis=1)))

    ax.plot(xe, c02_diff, color=c_red, lw=2.4, label=f"常规 60°C (CUC02 首胎)：排气向上暴涨 (+{c02_pk:.1f}°C ↑)")
    ax.plot(xe, k19_diffs[0], color=c_blue, lw=2.3, label=f"CUK19 200°C (首胎 T1)：排气向下速降 ({t1_min:.1f}°C ↓)")
    for i in range(1, len(k19_diffs)):
        ax.plot(xe, k19_diffs[i], color="#60A5FA", lw=1.3, ls="--", alpha=0.9,
                label=f"CUK19 200°C (T2–T5)：全员向下掉 ({t25_hi:.1f} ~ {t25_lo:.1f}°C ↓)" if i == 1 else None)

    ax.text(-13.8, 32.5, "▲ 正向升温区（常规 60°C 外置探头）", fontsize=8.4, fontweight="bold", color=c_red)
    ax.text(-13.8, -19.8, "▼ 负向降温区（CUK19 200°C 内置探头）", fontsize=8.4, fontweight="bold", color=c_blue)

    ax.set_title("D. 排气段“漏气胎 − 正常胎”温差 ΔT 正面对撞（符号完全相反）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对开始排气泄压时间 (秒)")
    ax.set_ylabel("相对正常胎偏离量 ΔT (°C)")
    ax.set_xlim(-15, 44)
    ax.set_ylim(-22, 38)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.952])
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")
    print(f"CUC02 max exh diff: +{np.nanmax(c02_diff):.1f}C | CUK19 T1 min exh diff: {np.nanmin(k19_diffs[0]):.1f}C | T2-5 min: {np.nanmin(k19_diffs[1:]):.1f}C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
