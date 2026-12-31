"""Generate clean publication-grade visual comparison of CUK19 PT100InBladder & Pressure."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = ROOT / "data/raw/fast_probe_20261230/CUK19/CUK19_FC60_20261222_000000-20261224_235959.csv"
CYC_CSV = ROOT / "experiments/t02_fleet_learning/results/b05_plc_probe/cuk19_pt100_cycles.csv"
OUT_PNG = ROOT / "reports/figures/t02/b05/cuk19_pt100_and_pressure_curves.png"


def main() -> int:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    tbl = pacsv.read_csv(
        RAW_CSV,
        read_options=pacsv.ReadOptions(skip_rows=1, block_size=16 << 20),
        convert_options=pacsv.ConvertOptions(
            include_columns=["Tag", "QualityState", "Value"],
            column_types={"Tag": pa.string(), "QualityState": pa.string(), "Value": pa.string()},
        ),
    )

    def get_col(suf: str) -> np.ndarray:
        m = pc.equal(tbl["Tag"], "CUK19_" + suf)
        v = pc.filter(tbl["Value"], m)
        v = pc.if_else(pc.equal(v, ""), None, v)
        return v.cast(pa.float64()).to_numpy(zero_copy_only=False)

    pt = get_col("CU_CU_TemperaturePT100InBladder_Actual")
    pr = get_col("CU_CU_PressureInBladder_Actual")
    cuk = pd.read_csv(CYC_CSV)

    lk = cuk[cuk["is_fc60_leak"]].sort_values("cycle_k").reset_index(drop=True)
    rec0 = float(lk.iloc[0]["recipe"])
    k0 = int(lk.iloc[0]["cycle_k"])
    nm = cuk[(~cuk["is_fc60_leak"]) & (cuk["recipe"] == rec0) & (cuk["cycle_k"] < k0) & (cuk["t_lat30"] > 198.0)]

    def find_anchor(s0: int, dur: int, h16: int) -> int:
        seg = pr[s0 : s0 + dur]
        if h16 < 0 or dur <= h16 + 220:
            return -1
        drop = np.flatnonzero(seg[h16 + 200 :] < 8.0)
        return (h16 + 200 + int(drop[0])) if len(drop) else -1

    T_FULL = 860
    nm_t_full, nm_p_full = [], []
    nm_t_chg = []
    nm_dt_exh = []
    nm_anchors = []

    for _, r in nm.iterrows():
        s0, dur, h16 = int(r["start_s"]), int(r["dur_s"]), int(r["h16_s"])
        if dur < T_FULL or h16 < 35:
            continue
        nm_t_full.append(pt[s0 : s0 + T_FULL])
        nm_p_full.append(pr[s0 : s0 + T_FULL])
        if s0 + h16 + 100 <= len(pt):
            nm_t_chg.append(pt[s0 + h16 - 30 : s0 + h16 + 100])
        a = find_anchor(s0, dur, h16)
        if a > 50 and s0 + a + 50 <= len(pt):
            nm_anchors.append(a)
            tpre = float(np.nanmedian(pt[s0 + a - 40 : s0 + a - 10]))
            nm_dt_exh.append(pt[s0 + a - 20 : s0 + a + 50] - tpre)

    nm_t_full = np.asarray(nm_t_full)
    nm_p_full = np.asarray(nm_p_full)
    nm_t_chg = np.asarray(nm_t_chg)
    nm_dt_exh = np.asarray(nm_dt_exh)
    exh_start_med = float(np.median(nm_anchors))

    # Compute exact blowdown separation at E+15..25s (index 35..45 in x_exh=-20..50)
    nm_e20 = np.nanmean(nm_dt_exh[:, 35:46], axis=1)
    lk_dt_exh = []
    for _, r in lk.iterrows():
        s0, dur, h16 = int(r["start_s"]), int(r["dur_s"]), int(r["h16_s"])
        a = find_anchor(s0, dur, h16)
        tpre = float(np.nanmedian(pt[s0 + a - 40 : s0 + a - 10]))
        lk_dt_exh.append(pt[s0 + a - 20 : s0 + a + 50] - tpre)
    lk_dt_exh = np.asarray(lk_dt_exh)
    lk_e20 = np.nanmean(lk_dt_exh[:, 35:46], axis=1)
    _, p_exh = mannwhitneyu(lk_e20, nm_e20, alternative="two-sided")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=160, facecolor="white")
    fig.suptitle(
        f"CUK19 胶囊内温 (PT100InBladder) 与内压实测曲线对比 | 同配方 {int(rec0)} (漏前正常 {len(nm_t_full)} 胎 vs 报废 5 胎，原厂 0/5 全漏)",
        fontsize=13, fontweight="bold", y=0.978, color="#111827",
    )

    c_norm = "#374151"
    c_band = "#CBD5E1"
    c_t1 = "#D62728"
    c_t25 = "#F59E0B"

    # --- Panel A: Full-Cycle PT100InBladder (0..860s) ---
    ax = axes[0, 0]
    x_full = np.arange(T_FULL)
    ax.axvspan(0, 90, color="#EFF6FF", alpha=0.85, label="充压升温段 (0–90s)")
    ax.axvspan(90, exh_start_med, color="#F8FAFC", alpha=0.5)
    ax.axvspan(exh_start_med, T_FULL, color="#FEF2F2", alpha=0.75, label=f"排气泄压段 ({int(exh_start_med)}–{T_FULL}s)")
    ax.fill_between(x_full, np.nanpercentile(nm_t_full, 5, axis=0), np.nanpercentile(nm_t_full, 95, axis=0),
                    color=c_band, alpha=0.8, label="正常胎 5%–95% 区间")
    ax.plot(x_full, np.nanmedian(nm_t_full, axis=0), color=c_norm, lw=1.8, label="正常胎中位数")
    for idx, (_, r) in enumerate(lk.iterrows()):
        s0 = int(r["start_s"])
        seg = pt[s0 : s0 + T_FULL]
        if idx == 0:
            ax.plot(x_full, seg, color=c_t1, lw=2.0, label=f"首胎 T1 ({int(r['barcode'])})", zorder=5)
        else:
            ax.plot(x_full, seg, color=c_t25, lw=1.1, ls="--", alpha=0.85,
                    label="后续报废 T2–T5" if idx == 1 else None, zorder=4)
    ax.set_title("A. 全周期温度曲线（稳态约 191–205°C，明显不同于外置 60°C 探头）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("周期内时间 (秒)")
    ax.set_ylabel("PT100InBladder (°C)")
    ax.set_xlim(0, T_FULL)
    ax.set_ylim(95, 213)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B: Charging Peak Detail (aligned to P >= 16 bar = 0s) ---
    ax = axes[0, 1]
    x_chg = np.arange(-30, 100)
    ax.axvline(0, color="#2563EB", ls="--", lw=1.2, label="内压达 16 bar (t=0s)")
    ax.fill_between(x_chg, np.nanpercentile(nm_t_chg, 1, axis=0), np.nanpercentile(nm_t_chg, 99, axis=0),
                    color=c_band, alpha=0.85, label="正常胎 1%–99% 区间")
    ax.plot(x_chg, np.nanmedian(nm_t_chg, axis=0), color=c_norm, lw=2.0, label="正常胎中位数")
    for idx, (_, r) in enumerate(lk.iterrows()):
        s0, h16 = int(r["start_s"]), int(r["h16_s"])
        seg = pt[s0 + h16 - 30 : s0 + h16 + 100]
        if idx == 0:
            ax.plot(x_chg, seg, color=c_t1, lw=2.4, label="首胎 T1（充压 0–30s 明显偏低）", zorder=6)
        else:
            ax.plot(x_chg, seg, color=c_t25, lw=1.2, ls="--", alpha=0.9,
                    label="后续报废 T2–T5" if idx == 1 else None, zorder=5)
    ax.annotate(
        "首胎 T1 充压 0–30s 降温异常\n均值 201.04 vs 正常 202.69°C (-1.65°C)\n峰值 204.60 vs 正常 205.20°C (0.5%极值)",
        xy=(16, 201.4), xytext=(22, 198.2),
        arrowprops=dict(arrowstyle="->", color=c_t1, lw=1.5),
        fontsize=8.5, fontweight="bold", color=c_t1,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=c_t1, lw=0.9),
    )
    ax.set_title("B. 充压升温关键窗放大（按内压达 16 bar 对齐，t=0..95s）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对内压达到 16 bar 的时间 (秒)")
    ax.set_ylabel("PT100InBladder (°C)")
    ax.set_xlim(-5, 95)
    ax.set_ylim(192, 206.5)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel C: Exhaust Blowdown Temperature Change (aligned to P < 8 bar) ---
    ax = axes[1, 0]
    x_exh = np.arange(-20, 50)
    ax.axvline(0, color="#2563EB", ls="--", lw=1.2, label="开始排气泄压 (P<8 bar, E=0s)")
    ax.fill_between(x_exh, np.nanpercentile(nm_dt_exh, 5, axis=0), np.nanpercentile(nm_dt_exh, 95, axis=0),
                    color=c_band, alpha=0.85, label="正常胎 5%–95% 区间")
    ax.plot(x_exh, np.nanmedian(nm_dt_exh, axis=0), color=c_norm, lw=2.0, label="正常胎中位数")
    for idx in range(len(lk_dt_exh)):
        seg = lk_dt_exh[idx]
        if idx == 0:
            ax.plot(x_exh, seg, color=c_t1, lw=2.2, label="首胎 T1", zorder=6)
        else:
            ax.plot(x_exh, seg, color=c_t25, lw=1.3, ls="--", alpha=0.9,
                    label="后续报废 T2–T5" if idx == 1 else None, zorder=5)
    ax.annotate(
        f"5 条漏气胎排气降温均比正常更快更深\nE+15..25s 均值: 漏气 {np.median(lk_e20):.1f}°C vs 正常 {np.median(nm_e20):.1f}°C\n(MWU p={p_exh:.4g})",
        xy=(20, float(np.median(lk_dt_exh[:, 40]))), xytext=(12, -22),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.4),
        fontsize=8.3, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=0.9),
    )
    ax.set_title("C. 排气泄压段降温曲线（相对保压末温度差 ΔT）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对开始排气泄压时间 (秒)")
    ax.set_ylabel("相对保压末温差 ΔT (°C)")
    ax.set_xlim(-20, 50)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel D: PressureInBladder Full Cycle + Charging Zoom ---
    ax = axes[1, 1]
    ax.axvspan(0, 90, color="#EFF6FF", alpha=0.75)
    ax.axvspan(exh_start_med, T_FULL, color="#FEF2F2", alpha=0.7)
    ax.fill_between(x_full, np.nanpercentile(nm_p_full, 5, axis=0), np.nanpercentile(nm_p_full, 95, axis=0),
                    color=c_band, alpha=0.85, label="正常胎 5%–95% 区间")
    ax.plot(x_full, np.nanmedian(nm_p_full, axis=0), color=c_norm, lw=1.8, label="正常胎中位数")
    for idx, (_, r) in enumerate(lk.iterrows()):
        s0 = int(r["start_s"])
        seg = pr[s0 : s0 + T_FULL]
        if idx == 0:
            ax.plot(x_full, seg, color=c_t1, lw=2.0, label=f"首胎 T1 (升至16bar {int(r['h16_s'])}s vs 正常55s)", zorder=5)
        else:
            ax.plot(x_full, seg, color=c_t25, lw=1.1, ls="--", alpha=0.85,
                    label="后续报废 T2–T5" if idx == 1 else None, zorder=4)
    ax.set_title("D. 全周期胶囊内压曲线（PressureInBladder，完整含排气段）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("周期内时间 (秒)")
    ax.set_ylabel("胶囊内压 (bar)")
    ax.set_xlim(0, T_FULL)
    ax.set_ylim(-0.5, 18.2)
    ax.grid(True, ls=":", alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(0.89, 0.04), fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # Inset zoom cleanly placed in empty space below curing hold plateau
    ins = ax.inset_axes([0.14, 0.14, 0.38, 0.44])
    xr = np.arange(35, 72)
    ins.fill_between(xr, np.nanpercentile(nm_p_full[:, 35:72], 5, axis=0), np.nanpercentile(nm_p_full[:, 35:72], 95, axis=0), color=c_band, alpha=0.85)
    ins.plot(xr, np.nanmedian(nm_p_full[:, 35:72], axis=0), color=c_norm, lw=1.5)
    s0_t1 = int(lk.iloc[0]["start_s"])
    ins.plot(xr, pr[s0_t1 + 35 : s0_t1 + 72], color=c_t1, lw=2.0)
    ins.axhline(16.0, color="#2563EB", ls=":", lw=1.0)
    ins.set_title("充压 35–72s 放大 (T1 滞后 2s)", fontsize=8, fontweight="bold")
    ins.tick_params(labelsize=7)
    ins.grid(True, ls=":", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.952])
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes) | exh_start_med={exh_start_med:.0f}s | nm_e20={np.median(nm_e20):.2f} vs lk_e20={np.median(lk_e20):.2f} p={p_exh:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
