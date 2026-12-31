"""T03-B01: Strictly causal full-cycle physical feature & waveform extractor for pinhole observability.

Every feature and curve extracted for cycle `c` uses ONLY sensor samples at or before its
declared availability timestamp (never peeks past `tau`, never reads `starts[c+1]` or
`cycle_duration` to avoid any future-cycle / downtime leakage).

Hardware families supported cleanly with automatic capability masking:
  - Family A (Digital CU1-9): 1Hz P (>=0 clipped, no vacuum), 1Hz proportional valve V (%), 10s LBDS temp, Recipe ID.
  - Family B (Letter PT100):  1Hz P (with negative vacuum), 1Hz PT100 temp, per-cycle DM_TempAvg (from raw CSV).
  - Family C (Letter 1s LBDS): 1Hz P (with negative vacuum), 1Hz LBDS temp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata for a single oriented physical pinhole diagnostic feature."""

    name: str
    group: str  # G1_ValvePressUp | G2_HoldDecay | G3_ExhaustThermal | G4_VacuumDM
    leak_sign: float  # +1.0: higher indicates leak; -1.0: lower indicates leak
    timing_bucket: str  # P0_P3_Early | P4A_Exhaust_30s | P4B_EndOfCycle
    scale_floor: float  # Physical quantization / engineering floor for robust scaling
    requires_valve: bool = False
    requires_vacuum: bool = False
    requires_dm: bool = False


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # --- G1: Press-Up & Closed-Loop Proportional Valve Effort (Available BEFORE Exhaust!) ---
    FeatureSpec("t_to_10bar", "G1_ValvePressUp", +1.0, "P0_P3_Early", 1.5),
    FeatureSpec("p1_v_mean", "G1_ValvePressUp", +1.0, "P0_P3_Early", 1.0, requires_valve=True),
    FeatureSpec("p1_v_int", "G1_ValvePressUp", +1.0, "P0_P3_Early", 30.0, requires_valve=True),
    FeatureSpec("p2_v_mean", "G1_ValvePressUp", +1.0, "P0_P3_Early", 0.5, requires_valve=True),
    FeatureSpec("p2_v_std", "G1_ValvePressUp", +1.0, "P0_P3_Early", 0.25, requires_valve=True),
    FeatureSpec("p2_v_gt5", "G1_ValvePressUp", +1.0, "P0_P3_Early", 0.03, requires_valve=True),
    FeatureSpec("p3_v_mean", "G1_ValvePressUp", +1.0, "P0_P3_Early", 0.35, requires_valve=True),
    FeatureSpec("p2_sp_err", "G1_ValvePressUp", -1.0, "P0_P3_Early", 0.03),  # P - SP lower => leak
    # --- G2: High/Mid-Pressure Hold Decay & Fluctuation (Available BEFORE Exhaust!) ---
    FeatureSpec("p2_dp100s", "G2_HoldDecay", -1.0, "P0_P3_Early", 0.015),  # steeper negative slope => leak
    FeatureSpec("p2_std", "G2_HoldDecay", +1.0, "P0_P3_Early", 0.015),
    FeatureSpec("p3_dp100s", "G2_HoldDecay", -1.0, "P0_P3_Early", 0.025),
    FeatureSpec("p3_std", "G2_HoldDecay", +1.0, "P0_P3_Early", 0.015),
    # --- G3: Wide-Window Exhaust Thermal & Depressurization Dynamics (P4A 0..60s) ---
    FeatureSpec("dt_max_20", "G3_ExhaustThermal", +1.0, "P4A_Exhaust_30s", 0.35),
    FeatureSpec("dt_max_30", "G3_ExhaustThermal", +1.0, "P4A_Exhaust_30s", 0.50),
    FeatureSpec("dt_max_45", "G3_ExhaustThermal", +1.0, "P4B_EndOfCycle", 0.80),
    FeatureSpec("dt_max_60", "G3_ExhaustThermal", +1.0, "P4B_EndOfCycle", 1.00),
    FeatureSpec("dt_slope_15_30", "G3_ExhaustThermal", +1.0, "P4A_Exhaust_30s", 0.04),
    FeatureSpec("dt_slope_20_45", "G3_ExhaustThermal", +1.0, "P4B_EndOfCycle", 0.05),
    FeatureSpec("t_6to1", "G3_ExhaustThermal", +1.0, "P4A_Exhaust_30s", 1.0),
    FeatureSpec("p_tail_gt1", "G3_ExhaustThermal", +1.0, "P4A_Exhaust_30s", 0.03),
    # --- G4: P4B Vacuum Integrity & Native Per-Cycle DM_TempAvg (End of T1, Pre-T2!) ---
    FeatureSpec("p4_min", "G4_VacuumDM", +1.0, "P4B_EndOfCycle", 0.03, requires_vacuum=True),
    FeatureSpec("p4b_vac_med", "G4_VacuumDM", +1.0, "P4B_EndOfCycle", 0.02, requires_vacuum=True),
    FeatureSpec("p4b_vac_rebound", "G4_VacuumDM", +1.0, "P4B_EndOfCycle", 0.03, requires_vacuum=True),
    FeatureSpec("dm_temp_avg", "G4_VacuumDM", +1.0, "P4B_EndOfCycle", 0.30, requires_dm=True),
)

FEATURE_NAMES: tuple[str, ...] = tuple(sp.name for sp in FEATURE_SPECS)
FEAT_IDX: dict[str, int] = {sp.name: i for i, sp in enumerate(FEATURE_SPECS)}
EXH_CURVE_LEN = 61  # tau = 0..60s relative to exhaust anchor E
VAC_CURVE_LEN = 61  # tau = 15..75s relative to exhaust anchor E


def detect_hardware_capabilities(
    pressure: np.ndarray,
    valve: np.ndarray | None,
    dm_temp: np.ndarray | None,
) -> dict[str, bool]:
    """Automatically detect true sensor capabilities without hardcoding press names."""
    p_fin = pressure[np.isfinite(pressure)]
    has_vacuum = bool(p_fin.size > 100 and float(np.quantile(p_fin, 0.005)) < -0.05)

    has_valve = False
    if valve is not None:
        v_fin = valve[np.isfinite(valve)]
        if v_fin.size > 100:
            # Continuous proportional valve (0..100%) has >5% values strictly inside (1, 99)
            mid_frac = float(np.mean((v_fin > 1.0) & (v_fin < 99.0)))
            has_valve = bool(mid_frac > 0.01 and float(np.max(v_fin)) > 5.0)

    has_dm = bool(dm_temp is not None and int(np.sum(np.isfinite(dm_temp))) > 100)
    return {"has_vacuum": has_vacuum, "has_valve": has_valve, "has_dm": has_dm}


def find_causal_exhaust_anchor(
    pressure: np.ndarray,
    start_sec: int,
    *,
    max_search_s: int = 1500,
    min_high_s: int = 150,
) -> int:
    """Strictly causal 6-bar exhaust crossing search using ONLY samples >= start_sec.

    Never reads `starts[c+1]`: stops as soon as the first valid 6-bar downward crossing
    after >=20s of >=8 bar pressure occurs within `max_search_s`. Returns -1 if not found.
    """
    L = len(pressure)
    s = int(start_sec)
    if s < 0 or s >= L - 30:
        return -1
    end_lim = min(L, s + max_search_s)
    ps = pressure[s:end_lim]
    above8 = np.flatnonzero(np.isfinite(ps) & (ps >= 8.0))
    if above8.size < 30:
        return -1
    first_h = int(above8[0])
    k0 = max(first_h + min_high_s, 200)
    for k in range(k0, len(ps)):
        p_prev = ps[k - 1]
        p_cur = ps[k]
        if np.isfinite(p_prev) and np.isfinite(p_cur) and p_prev >= 6.0 and p_cur < 6.0:
            pre = ps[max(0, k - 30) : max(1, k - 10)]
            if int(np.sum(np.isfinite(pre) & (pre > 8.0))) >= 10:
                return s + k
    return -1


def extract_single_cycle_physics(
    *,
    pressure: np.ndarray,
    temp: np.ndarray,
    valve: np.ndarray | None,
    setpoint: np.ndarray | None,
    dm_temp: np.ndarray | None,
    start_sec: int,
    anchor_sec: int,
    caps: dict[str, bool],
    max_post_s: int = 90,
    repress_bar: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Extract 24 causal physical features + exhaust temp curve + vacuum curve for ONE cycle.

    Strictly causal guarantee:
    - Reads ONLY indices <= anchor_sec + max_post_s, truncated immediately upon
      repressurization (`P >= repress_bar` at tau >= 15s). NEVER reads `starts[c+1]`!
    """
    feats = np.full(len(FEATURE_SPECS), np.nan, dtype=np.float64)
    w_exh = np.full(EXH_CURVE_LEN, np.nan, dtype=np.float64)
    w_vac = np.full(VAC_CURVE_LEN, np.nan, dtype=np.float64)
    aux: dict[str, float] = {
        "dur_to_e": np.nan,
        "p2_med": np.nan,
        "p3_med": np.nan,
        "pre_t": np.nan,
        "p0_med": np.nan,
        "p4_p30": np.nan,
        "dm_updated_post_e": 0.0,
        "dm_update_rel_e": np.nan,
        "eff_post_s": 0.0,
    }

    L = len(pressure)
    s = int(start_sec)
    a = int(anchor_sec)
    if s < 0 or a <= s + 100 or a >= L - 5:
        return feats, w_exh, w_vac, aux

    dur_e = a - s
    aux["dur_to_e"] = float(dur_e)
    ps = pressure[s:a].astype(np.float64)
    vs = valve[s:a].astype(np.float64) if (caps["has_valve"] and valve is not None) else None
    sps = setpoint[s:a].astype(np.float64) if setpoint is not None else None
    n_pre = len(ps)

    # --- Pre-exhaust P0 / P1 / P2 / P3 ---
    above10 = np.flatnonzero(np.isfinite(ps) & (ps >= 10.0))
    if above10.size > 0:
        h = int(above10[0])
        feats[FEAT_IDX["t_to_10bar"]] = float(h)
        if h > 25:
            p0 = ps[: h - 15]
            p0f = p0[np.isfinite(p0)]
            if p0f.size >= 5:
                aux["p0_med"] = float(np.median(p0f))
        if vs is not None:
            p1_a = max(0, h - 30)
            p1_b = min(n_pre, h + 15)
            v1 = vs[p1_a:p1_b]
            v1f = v1[np.isfinite(v1)]
            if v1f.size >= 5:
                feats[FEAT_IDX["p1_v_mean"]] = float(np.mean(v1f))
                feats[FEAT_IDX["p1_v_int"]] = float(np.sum(v1f))

        # P2 high-pressure steady plateau: [h + 30, min(h + 220, n_pre - 80)]
        p2_a = h + 30
        p2_b = min(h + 220, n_pre - 80)
        if p2_b > p2_a + 40:
            p2 = ps[p2_a:p2_b]
            fin = np.isfinite(p2)
            if int(np.sum(fin)) >= 30:
                tx = np.arange(len(p2), dtype=np.float64)[fin]
                aux["p2_med"] = float(np.median(p2[fin]))
                feats[FEAT_IDX["p2_std"]] = float(np.std(p2[fin]))
                feats[FEAT_IDX["p2_dp100s"]] = float(np.polyfit(tx, p2[fin], 1)[0] * 100.0)
                if sps is not None:
                    sp2 = sps[p2_a:p2_b]
                    ok_sp = fin & np.isfinite(sp2) & (sp2 > 5.0)
                    if int(np.sum(ok_sp)) >= 20:
                        feats[FEAT_IDX["p2_sp_err"]] = float(np.median(p2[ok_sp] - sp2[ok_sp]))
            if vs is not None:
                v2 = vs[p2_a:p2_b]
                v2f = v2[np.isfinite(v2)]
                if v2f.size >= 30:
                    feats[FEAT_IDX["p2_v_mean"]] = float(np.mean(v2f))
                    feats[FEAT_IDX["p2_v_std"]] = float(np.std(v2f))
                    feats[FEAT_IDX["p2_v_gt5"]] = float(np.mean(v2f > 5.0))

        # P3 mid-pressure hold: [max(p2_b, n_pre - 160), n_pre - 15]
        p3_a = max(p2_b, n_pre - 160)
        p3_b = n_pre - 15
        if p3_b > p3_a + 30:
            p3 = ps[p3_a:p3_b]
            fin = np.isfinite(p3)
            if int(np.sum(fin)) >= 25:
                tx = np.arange(len(p3), dtype=np.float64)[fin]
                aux["p3_med"] = float(np.median(p3[fin]))
                feats[FEAT_IDX["p3_std"]] = float(np.std(p3[fin]))
                feats[FEAT_IDX["p3_dp100s"]] = float(np.polyfit(tx, p3[fin], 1)[0] * 100.0)
            if vs is not None:
                v3 = vs[p3_a:p3_b]
                v3f = v3[np.isfinite(v3)]
                if v3f.size >= 25:
                    feats[FEAT_IDX["p3_v_mean"]] = float(np.mean(v3f))

    # --- Pre-exhaust baseline temperature (H0 convention: median of [a-30, a)) ---
    t_pre_seg = temp[max(s, a - 30) : a].astype(np.float64)
    t_pre_f = t_pre_seg[np.isfinite(t_pre_seg)]
    if t_pre_f.size < 3:
        t_pre_seg = temp[max(s, a - 60) : a].astype(np.float64)
        t_pre_f = t_pre_seg[np.isfinite(t_pre_seg)]
    t0 = float(np.median(t_pre_f)) if t_pre_f.size > 0 else np.nan
    aux["pre_t"] = t0

    # --- Post-exhaust P4A + P4B strictly truncated by causal repressurization ---
    raw_end = min(L, a + max_post_s + 1)
    pp = pressure[a:raw_end].astype(np.float64)
    tt = temp[a:raw_end].astype(np.float64)
    rep = len(pp)
    for k in range(15, len(pp)):
        if np.isfinite(pp[k]) and pp[k] >= repress_bar:
            rep = k
            break
    pp = pp[:rep]
    tt = tt[:rep]
    aux["eff_post_s"] = float(rep)

    # P4A depressurization & residual pressure
    if rep >= 15:
        b1 = np.flatnonzero(np.isfinite(pp[: min(rep, 31)]) & (pp[: min(rep, 31)] <= 1.0))
        feats[FEAT_IDX["t_6to1"]] = float(b1[0]) if b1.size > 0 else float(min(rep, 30))
        p_win30 = pp[: min(rep, 31)]
        p_win30_f = p_win30[np.isfinite(p_win30)]
        if p_win30_f.size >= 10:
            feats[FEAT_IDX["p_tail_gt1"]] = float(np.mean(p_win30_f > 1.0))
        if rep > 30 and np.isfinite(pp[30]):
            aux["p4_p30"] = float(pp[30])

    # P4A / P4B exhaust temperature curve & summary features
    if np.isfinite(t0) and rep >= 10:
        dt = tt - t0
        k_fill = min(EXH_CURVE_LEN, len(dt))
        w_exh[:k_fill] = dt[:k_fill]
        for w, fname in ((20, "dt_max_20"), (30, "dt_max_30"), (45, "dt_max_45"), (60, "dt_max_60")):
            if rep > w:
                sub = dt[: w + 1]
                subf = sub[np.isfinite(sub)]
                if subf.size >= 3:
                    feats[FEAT_IDX[fname]] = float(np.max(subf))
        if rep > 30 and np.isfinite(dt[15]) and np.isfinite(dt[30]):
            feats[FEAT_IDX["dt_slope_15_30"]] = float((dt[30] - dt[15]) / 15.0)
        if rep > 45 and np.isfinite(dt[20]) and np.isfinite(dt[45]):
            feats[FEAT_IDX["dt_slope_20_45"]] = float((dt[45] - dt[20]) / 25.0)

    # P4B vacuum integrity (ONLY when machine has true negative vacuum transducer!)
    if caps["has_vacuum"] and rep >= 25:
        v_end = min(rep, 15 + VAC_CURVE_LEN)
        p_vac_seg = pp[15:v_end]
        w_vac[: len(p_vac_seg)] = p_vac_seg
        ppf = pp[10 : min(rep, 81)]
        ppf_ok = ppf[np.isfinite(ppf)]
        if ppf_ok.size >= 15:
            p_min = float(np.min(ppf_ok))
            i_min = int(np.argmin(np.where(np.isfinite(ppf), ppf, 999.0)))
            feats[FEAT_IDX["p4_min"]] = p_min
            vh = pp[25 : min(rep, 80)]
            vhf = vh[np.isfinite(vh)]
            if vhf.size >= 10:
                feats[FEAT_IDX["p4b_vac_med"]] = float(np.median(vhf))
            # Vacuum rebound: pressure rise from p_min to end of available P4B window (within 20s after min)
            after_min = ppf[i_min : min(len(ppf), i_min + 21)]
            am_ok = after_min[np.isfinite(after_min)]
            if am_ok.size >= 3:
                feats[FEAT_IDX["p4b_vac_rebound"]] = float(am_ok[-1] - p_min)

    # Native PLC per-cycle DM_TemperatureAverageLeakyBladder_Actual (strictly <= a + rep - 1)
    if caps["has_dm"] and dm_temp is not None and rep >= 10:
        dm_seg = dm_temp[s : a + rep].astype(np.float64)
        dm_start_val = float(dm_seg[0]) if np.isfinite(dm_seg[0]) else np.nan
        dm_post = dm_temp[a : a + rep].astype(np.float64)
        dm_post_f = dm_post[np.isfinite(dm_post)]
        if dm_post_f.size > 0:
            if np.isfinite(dm_start_val):
                chg = np.flatnonzero(np.isfinite(dm_seg) & (np.abs(dm_seg - dm_start_val) > 1e-5))
                if chg.size > 0:
                    aux["dm_updated_post_e"] = 1.0
                    aux["dm_update_rel_e"] = float(chg[0] - (a - s))
            feats[FEAT_IDX["dm_temp_avg"]] = float(dm_post_f[-1])

    return feats, w_exh, w_vac, aux


def extract_machine_physics(
    *,
    pressure: np.ndarray,
    temp: np.ndarray,
    starts: np.ndarray,
    anchor_sec: np.ndarray | None = None,
    valve: np.ndarray | None = None,
    setpoint: np.ndarray | None = None,
    dm_temp: np.ndarray | None = None,
    recipes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract full-month causal feature matrix and curves for one machine (labels_read=0)."""
    caps = detect_hardware_capabilities(pressure, valve, dm_temp)
    n_c = len(starts)
    X_raw = np.full((n_c, len(FEATURE_SPECS)), np.nan, dtype=np.float64)
    W_exh = np.full((n_c, EXH_CURVE_LEN), np.nan, dtype=np.float64)
    W_vac = np.full((n_c, VAC_CURVE_LEN), np.nan, dtype=np.float64)
    anchors = np.full(n_c, -1, dtype=np.int64)
    aux_keys = ("dur_to_e", "p2_med", "p3_med", "pre_t", "p0_med", "p4_p30", "dm_updated_post_e", "dm_update_rel_e", "eff_post_s")
    aux_mat = {k: np.full(n_c, np.nan, dtype=np.float64) for k in aux_keys}

    for c in range(n_c):
        s = int(starts[c])
        if anchor_sec is not None and np.isfinite(anchor_sec[c]) and int(anchor_sec[c]) > s:
            a = int(anchor_sec[c])
        else:
            a = find_causal_exhaust_anchor(pressure, s)
        anchors[c] = a
        if a < 0:
            continue
        f_c, we_c, wv_c, ax_c = extract_single_cycle_physics(
            pressure=pressure,
            temp=temp,
            valve=valve,
            setpoint=setpoint,
            dm_temp=dm_temp,
            start_sec=s,
            anchor_sec=a,
            caps=caps,
        )
        X_raw[c] = f_c
        W_exh[c] = we_c
        W_vac[c] = wv_c
        for k in aux_keys:
            aux_mat[k][c] = ax_c[k]

    # Build strictly causal regime key (Recipe ID when present, else coarse physical process signature)
    regime_keys: list[str] = []
    has_rec = recipes is not None and len(recipes) == n_c and any(
        str(r).strip() not in ("", "0", "nan", "None", "UNKNOWN") for r in recipes
    )
    for c in range(n_c):
        if has_rec and recipes is not None:
            rk = str(recipes[c]).strip()
            regime_keys.append(rk if rk not in ("", "0", "nan", "None", "UNKNOWN") else "UNK_REC")
        else:
            # Coarse physical process signature known causally at anchor E:
            # 25s duration bucket + 0.5 bar P2/P3 buckets cleanly separate recipe shifts without V1 IQR=0.008 collapse!
            dur = aux_mat["dur_to_e"][c]
            p2m = aux_mat["p2_med"][c]
            p3m = aux_mat["p3_med"][c]
            if np.isfinite(dur) and np.isfinite(p2m) and np.isfinite(p3m):
                db = int(round(dur / 25.0) * 25)
                p2b = round(p2m * 2.0) / 2.0
                p3b = round(p3m * 2.0) / 2.0
                regime_keys.append(f"SIG_D{db}_P{p2b:.1f}_{p3b:.1f}")
            else:
                regime_keys.append("UNK_SIG")

    return {
        "caps": caps,
        "anchors": anchors,
        "X_raw": X_raw,
        "W_exh": W_exh,
        "W_vac": W_vac,
        "aux": aux_mat,
        "regime_keys": np.asarray(regime_keys, dtype=object),
        "has_recipe_id": has_rec,
    }
