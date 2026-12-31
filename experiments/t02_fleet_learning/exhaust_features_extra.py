"""Strictly causal exhaust-phase (P4A / P4B) dynamic features & >29s FPCA horizon fix.

Designed for T02 / B02-R3 systematic feature engineering and nested LOMO-CV selection.
Every feature at checkpoint `tau` strictly uses ONLY samples <= t0 + tau (never peeks
past `cp`, never uses `dur` or `next_sec`, and updates rolling LongRef/ShortRef pools
strictly AFTER cycle i is scored).

Use the lake's 0..29 s temperature gate after scoring. A cycle with no feature
rows cannot seed the pressure pool. Missing observations are never filled with zero.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from features_t02 import CHECKPOINTS, admit_early_rise, exhaust_baseline

EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    # Exhaust temperature shape & 10s-step dynamics (strictly causal <= cp)
    "z_area_upto_tau",
    "z_max_step_jump",
    "z_accel_last10s",
    "z_short_ratio_to_long",
    "late_rise_gain_20_tau",
    # Exhaust P4A / P4B pressure & depressurization dynamics (strictly causal <= cp)
    "p_slope_0_10_z_short",
    "t_depress_6to1_z_short",
    "p_at_tau_z_short",
    "p_min_upto_tau_z_short",
    "p_rebound_upto_tau_z_short",
    "p_tail_above_1bar_frac",
    "temp_press_lag_s",
)

_EXH_P_FLOORS: dict[str, float] = {
    "p_slope_0_10": 0.15,
    "t_depress_6to1": 2.0,
    "p_at_tau": 0.10,
    "p_min": 0.08,
    "p_rebound": 0.08,
}


def _norm_rec(r: Any) -> str:
    if r is None:
        return ""
    s = str(r).strip()
    return "" if (not s or s == "0" or s.upper() == "UNKNOWN" or s.lower() == "nan") else s


def extract_exhaust_extra_features(
    *,
    pressure: np.ndarray,
    temp: np.ndarray,
    starts: np.ndarray,
    anchor_sec: np.ndarray,
    recipes: Sequence[Any],
    row_cycle_idx: np.ndarray,
    row_checkpoint_s: np.ndarray,
    X_base: np.ndarray,
    W_base: np.ndarray,
    base_feature_names: list[str],
    next_cycle_pressure_bar: float = 2.0,
    pre_curve_len: int = 30,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Compute 12 strictly causal exhaust-phase extra features aligned row-for-row with X_base.

    Anti-leakage guarantee:
    - For every row (cid, cp), reads pressure strictly in [t0, min(t0 + cp, eff_end))
      where eff_end stops at next cycle start or repressurization >= 2.0 bar after tau >= 15s.
    - Rolling per-recipe & machine pressure stats update strictly AFTER cycle cid finishes.
    """
    n_rows = len(row_cycle_idx)
    n_c = len(starts)
    L = len(pressure)
    out = np.full((n_rows, len(EXTRA_FEATURE_NAMES)), np.nan, dtype=np.float32)

    i_rmax = base_feature_names.index("rise_max_upto_tau")
    i_r020 = base_feature_names.index("rise_max_0_20")
    i_zloc = base_feature_names.index("z_loc_max")
    i_zsh = base_feature_names.index("z_short_max")
    i_onset = base_feature_names.index("onset_tau_exc2c")

    by_cid: dict[int, list[int]] = {}
    for ri, c in enumerate(row_cycle_idx):
        by_cid.setdefault(int(c), []).append(ri)

    cps_list = CHECKPOINTS
    cp_to_j = {cp: j for j, cp in enumerate(cps_list)}
    n_cp = len(cps_list)

    vec_dim = 2 + 3 * n_cp
    m_buf: deque[np.ndarray] = deque(maxlen=200)
    r_bufs: dict[str, deque[np.ndarray]] = {}
    m_cache: dict[str, Any] = {"n": 0, "short_med": None, "scale": None, "scale_n": 0}
    r_caches: dict[str, dict[str, Any]] = {}

    floors_vec = np.empty(vec_dim, dtype=np.float64)
    floors_vec[0] = _EXH_P_FLOORS["p_slope_0_10"]
    floors_vec[1] = _EXH_P_FLOORS["t_depress_6to1"]
    floors_vec[2 : 2 + n_cp] = _EXH_P_FLOORS["p_at_tau"]
    floors_vec[2 + n_cp : 2 + 2 * n_cp] = _EXH_P_FLOORS["p_min"]
    floors_vec[2 + 2 * n_cp :] = _EXH_P_FLOORS["p_rebound"]

    def _refresh_pool_cache(buf: deque[np.ndarray], cache: dict[str, Any]) -> None:
        cache["n"] += 1
        nb = cache["n"]
        if nb < 5:
            return
        tail5 = np.asarray(list(buf)[-5:], dtype=np.float64)
        cnt5 = np.sum(np.isfinite(tail5), axis=0)
        sm = np.full(vec_dim, np.nan, dtype=np.float64)
        ok5 = cnt5 >= 3
        if np.any(ok5):
            sm[ok5] = np.nanmedian(tail5[:, ok5], axis=0)
        cache["short_med"] = sm

        if cache["scale"] is None or (nb - cache["scale_n"]) >= 20 or (nb <= 20 and nb != cache["scale_n"]):
            tail60 = np.asarray(list(buf)[-60:], dtype=np.float64)
            cnt60 = np.sum(np.isfinite(tail60), axis=0)
            iqr_sc = floors_vec.copy()
            ok60 = cnt60 >= 10
            if np.any(ok60):
                q75 = np.nanquantile(tail60[:, ok60], 0.75, axis=0)
                q25 = np.nanquantile(tail60[:, ok60], 0.25, axis=0)
                iqr_sc[ok60] = np.maximum((q75 - q25) / 1.349, floors_vec[ok60])
            cache["scale"] = iqr_sc
            cache["scale_n"] = nb

    def _get_short_ref(r_key: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        rc = r_caches.get(r_key) if r_key else None
        if rc is not None and rc["n"] >= 5:
            return rc["short_med"], rc["scale"]
        if m_cache["n"] >= 5:
            return m_cache["short_med"], m_cache["scale"]
        return None, None

    def _z_from_ref(val: float, idx: int, sm: np.ndarray | None, sc: np.ndarray | None) -> float:
        if sm is None or sc is None or (not np.isfinite(val)):
            return np.nan
        mv = float(sm[idx])
        sv = float(sc[idx])
        return float((val - mv) / sv) if (np.isfinite(mv) and np.isfinite(sv) and sv > 0.0) else np.nan

    admitted_count = 0
    eligible_cycles = 0

    for cid in range(n_c):
        r_idxs = by_cid.get(cid)
        if not r_idxs:
            continue
        rk = _norm_rec(recipes[cid])
        a = anchor_sec[cid]

        p_seg = None
        eff_k = 0
        if np.isfinite(a):
            t0 = int(a)
            s_next = int(starts[cid + 1]) if (cid + 1) < n_c else L
            avail = min(L, s_next) - t0
            if avail > 0 and 0 <= t0 < L:
                k_max = min(61, avail)
                raw_p = pressure[t0 : t0 + k_max]
                rep = k_max
                for tau in range(15, k_max):
                    if np.isfinite(raw_p[tau]) and float(raw_p[tau]) >= float(next_cycle_pressure_bar):
                        rep = tau
                        break
                eff_k = min(k_max, rep)
                if eff_k > 0:
                    p_seg = raw_p[:eff_k].astype(np.float64)

        cyc_vec = np.full(vec_dim, np.nan, dtype=np.float64)
        slope_0_10_raw = np.nan
        if p_seg is not None:
            if eff_k > 10 and np.isfinite(p_seg[0]) and np.isfinite(p_seg[10]):
                slope_0_10_raw = float((p_seg[0] - p_seg[10]) / 10.0)
                cyc_vec[0] = slope_0_10_raw
            below1 = np.flatnonzero(np.isfinite(p_seg) & (p_seg <= 1.0))
            if below1.size > 0:
                cyc_vec[1] = float(below1[0])
            for j_c, cp_c in enumerate(cps_list):
                if cp_c < eff_k:
                    p_sub = p_seg[: cp_c + 1]
                    fin_sub = p_sub[np.isfinite(p_sub)]
                    if fin_sub.size > 0:
                        pn = float(p_sub[-1]) if np.isfinite(p_sub[-1]) else float(fin_sub[-1])
                        pm = float(np.min(fin_sub))
                        cyc_vec[2 + j_c] = pn
                        cyc_vec[2 + n_cp + j_c] = pm
                        cyc_vec[2 + 2 * n_cp + j_c] = pn - pm

        sm_ref, sc_ref = _get_short_ref(rk)
        for ri in r_idxs:
            cp = int(row_checkpoint_s[ri])
            j_cp = cp_to_j.get(cp)

            z_curve = W_base[ri, pre_curve_len : pre_curve_len + cp + 1].astype(np.float64)
            z_area = float(np.sum(np.maximum(0.0, z_curve)))
            if len(z_curve) >= 11:
                z_jump = float(np.max(z_curve[10:] - z_curve[:-10]))
            elif len(z_curve) >= 2:
                z_jump = float(np.max(np.diff(z_curve)))
            else:
                z_jump = 0.0

            if cp >= 20 and len(z_curve) > 20:
                z_accel = float((z_curve[cp] - z_curve[cp - 10]) - (z_curve[cp - 10] - z_curve[cp - 20]))
            else:
                z_accel = 0.0

            zl_m = float(X_base[ri, i_zloc]) if np.isfinite(X_base[ri, i_zloc]) else np.nan
            zs_m = float(X_base[ri, i_zsh]) if np.isfinite(X_base[ri, i_zsh]) else np.nan
            z_ratio = float(zs_m / max(zl_m, 0.5)) if (np.isfinite(zl_m) and np.isfinite(zs_m)) else np.nan

            rm = float(X_base[ri, i_rmax]) if np.isfinite(X_base[ri, i_rmax]) else np.nan
            r020 = float(X_base[ri, i_r020]) if np.isfinite(X_base[ri, i_r020]) else np.nan
            late_gain = max(0.0, rm - r020) if (np.isfinite(rm) and np.isfinite(r020) and cp > 20) else 0.0
            p_sl_z = _z_from_ref(slope_0_10_raw, 0, sm_ref, sc_ref) if cp >= 10 else np.nan
            if p_seg is not None and cp < eff_k:
                p_cp = p_seg[: cp + 1]
                b1_cp = np.flatnonzero(np.isfinite(p_cp) & (p_cp <= 1.0))
                t61_cp = float(b1_cp[0]) if b1_cp.size > 0 else float(cp)
                t61_z = _z_from_ref(t61_cp, 1, sm_ref, sc_ref)

                fin_p = p_cp[np.isfinite(p_cp)]
                p_now = float(p_cp[-1]) if np.isfinite(p_cp[-1]) else (float(fin_p[-1]) if fin_p.size > 0 else np.nan)
                p_min = float(np.min(fin_p)) if fin_p.size > 0 else np.nan
                p_reb = float(p_now - p_min) if (np.isfinite(p_now) and np.isfinite(p_min)) else np.nan
                p_tail_frac = float(np.mean(fin_p > 1.0)) if fin_p.size > 0 else np.nan

                if j_cp is not None:
                    p_now_z = _z_from_ref(p_now, 2 + j_cp, sm_ref, sc_ref)
                    p_min_z = _z_from_ref(p_min, 2 + n_cp + j_cp, sm_ref, sc_ref)
                    p_reb_z = _z_from_ref(p_reb, 2 + 2 * n_cp + j_cp, sm_ref, sc_ref)
                else:
                    p_now_z = p_min_z = p_reb_z = np.nan

                onset_v = float(X_base[ri, i_onset]) if np.isfinite(X_base[ri, i_onset]) else 99.0
                tp_lag = float(onset_v - t61_cp) if onset_v <= float(cp) else 99.0
            else:
                t61_z = p_now_z = p_min_z = p_reb_z = p_tail_frac = tp_lag = np.nan

            out[ri, :] = np.array(
                [
                    z_area,
                    z_jump,
                    z_accel,
                    z_ratio,
                    late_gain,
                    p_sl_z,
                    t61_z,
                    p_now_z,
                    p_min_z,
                    p_reb_z,
                    p_tail_frac,
                    tp_lag,
                ],
                dtype=np.float32,
            )

        # Match the base lake exactly, including second 29 and excluding second 30.
        if p_seg is not None and eff_k >= 15 and np.isfinite(cyc_vec[0]):
            eligible_cycles += 1
            early = temp[t0 : t0 + min(eff_k, 30)] - exhaust_baseline(temp, t0)
            if admit_early_rise(early):
                admitted_count += 1
                m_buf.append(cyc_vec)
                _refresh_pool_cache(m_buf, m_cache)
                if rk:
                    rb = r_bufs.get(rk)
                    if rb is None:
                        rb = deque(maxlen=200)
                        r_bufs[rk] = rb
                        r_caches[rk] = {"n": 0, "short_med": None, "scale": None, "scale_n": 0}
                    rb.append(cyc_vec)
                    _refresh_pool_cache(rb, r_caches[rk])

    if return_stats:
        admit_pct = round(100.0 * admitted_count / max(eligible_cycles, 1), 2)
        return out, {"eligible_cycles": eligible_cycles, "admitted_cycles": admitted_count, "admit_pct": admit_pct}
    return out


def apply_fpca_horizon_fix(X: np.ndarray, fnames: list[str], *, fpca_horizon_s: float = 29.0) -> np.ndarray:
    """Fix post-29s FPCA blindness: when tau_cp > 29s, fpca_at_tau cannot observe current
    temperature (H0 FPCA stops at 29s), so set fpca_at_tau to NaN instead of stale/zero value."""
    X_new = X.copy()
    icp = fnames.index("tau_cp")
    ifat = fnames.index("fpca_at_tau")
    late = X_new[:, icp] > float(fpca_horizon_s)
    X_new[late, ifat] = np.nan
    return X_new
