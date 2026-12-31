"""T03-B01: Zero-label, strictly causal unsupervised primary routes (U1, U2, U3) & empirical calibration.

Core design principles (T03 Methodology v2.0):
  1. ZERO pinhole labels used anywhere in fitting, background removal, pre-whitening, or calibration.
  2. Mandatory L=4 cycle blind gap (`[c-1 .. c-4]` NEVER enter cycle `c`'s ShortRef/LongRef/PCA/Ridge
     or calibration pools), preventing an emerging multi-tire pinhole from silently poisoning its own baseline.
  3. Physical one-sided clamping (`max(0, leak_sign * z)` and `SPE_+`) so normal cooling or quieter
     operating states NEVER trigger false alarms (directly fixing V2 Q2's 375.6pm explosion).
  4. Exact forward-causal empirical order-statistic calibration for BOTH single-tire (`T1` primary!)
     AND consecutive-pair `2-of-2` (`min(S_{c-1}, S_c)` secondary diagnostic — immune to lag-1 autocorrelation!).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from pinhole_physics_features import (
    EXH_CURVE_LEN,
    FEAT_IDX,
    FEATURE_NAMES,
    FEATURE_SPECS,
    VAC_CURVE_LEN,
)

BLIND_GAP_CYCLES = 4
MIN_CAL_SAMPLES = 199
MAX_CAL_WINDOW = 2500
DOWNTIME_RESET_S = 3600.0


def causal_order_stat_threshold(hist_vals: np.ndarray, alpha: float) -> float:
    """Exact finite-sample conformal order-statistic threshold: ceil((n+1)*(1-alpha)) (1-indexed)."""
    v = hist_vals[np.isfinite(hist_vals)]
    n = v.size
    if n < MIN_CAL_SAMPLES:
        return np.nan
    s = np.sort(v)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def estimate_ar1_phi(vals: np.ndarray, adj_mask: np.ndarray) -> float:
    """Causal lag-1 autocorrelation estimator clipped to [0.0, 0.85]."""
    if vals.size < 25:
        return 0.0
    a = vals[:-1]
    b = vals[1:]
    ok = adj_mask & np.isfinite(a) & np.isfinite(b)
    if int(np.sum(ok)) < 20:
        return 0.0
    aa = a[ok] - np.mean(a[ok])
    bb = b[ok] - np.mean(b[ok])
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if denom <= 1e-12:
        return 0.0
    phi = float(np.sum(aa * bb) / denom)
    return float(np.clip(phi, 0.0, 0.85))


def _fit_curve_fpca(curves: np.ndarray, n_comp: int = 3, floor: float = 0.25) -> dict[str, Any] | None:
    """Fit simple, deterministic, strictly-causal FPCA on normal historical curves [N, T]."""
    if curves.shape[0] < 35:
        return None
    T = curves.shape[1]
    col_cnt = np.sum(np.isfinite(curves), axis=0)
    valid_cols = col_cnt >= 25
    if int(np.sum(valid_cols)) < 8:
        return None
    mu = np.zeros(T, dtype=np.float64)
    sigma = np.full(T, floor, dtype=np.float64)
    sub = curves[:, valid_cols]
    mu_v = np.nanmedian(sub, axis=0)
    q75 = np.nanquantile(sub, 0.75, axis=0)
    q25 = np.nanquantile(sub, 0.25, axis=0)
    sig_v = np.maximum((q75 - q25) / 1.349, floor)
    mu[valid_cols] = mu_v
    sigma[valid_cols] = sig_v

    # Center and fill rare interior NaNs with 0 (mean) strictly on valid_cols
    C = sub - mu_v[None, :]
    C = np.where(np.isfinite(C), C, 0.0)
    # Clip extreme +/-5 sigma outliers during normal fit for robustness
    C = np.clip(C, -5.0 * sig_v[None, :], 5.0 * sig_v[None, :])
    _, s_vals, vt = np.linalg.svd(C, full_matrices=False)
    k = min(n_comp, vt.shape[0], int(np.sum(s_vals > 1e-6)))
    if k < 1:
        return None
    basis = vt[:k]  # [k, T_valid]
    return {
        "valid_cols": valid_cols,
        "mu": mu,
        "sigma": sigma,
        "basis": basis,
    }


def _score_one_sided_fpca_spe(
    curve: np.ndarray,
    model: dict[str, Any] | None,
    *,
    t_end: int | None = None,
    reg_lam: float = 0.25,
) -> float:
    """Compute strictly one-sided positive reconstruction residual SPE_+ for a single curve.

    Crucial anti-FPCA-explosion guarantee:
    - Reconstructs curve using only observed valid points up to `t_end` (strictly causal).
    - Keeps ONLY positive (leak-direction) residuals `max(0, obs - recon)` weighted by `1/sigma`.
    - Normal cooling or quieter curves (`obs <= recon`) score strictly 0.0!
    """
    if model is None:
        return np.nan
    vc = model["valid_cols"].copy()
    if t_end is not None:
        vc[t_end:] = False
    obs_ok = vc & np.isfinite(curve)
    if int(np.sum(obs_ok)) < 6:
        return np.nan

    # Map obs_ok into the model's valid_cols coordinate system
    full_valid = model["valid_cols"]
    local_mask = obs_ok[full_valid]
    y = (curve[obs_ok] - model["mu"][obs_ok])
    B = model["basis"][:, local_mask]  # [k, m]
    sig = model["sigma"][obs_ok]
    # Regularized ridge projection onto normal PC basis
    A = B @ B.T + reg_lam * np.eye(B.shape[0], dtype=np.float64)
    coef = np.linalg.solve(A, B @ y)
    recon = coef @ B
    # Strictly one-sided physical leak residual: ONLY count points that are BOTH above normal mean (y > 0)
    # AND above reconstruction (y - recon > 0), capped by y so negative PC overshoot never creates false spikes!
    pos_res = np.where(y > 0.0, np.maximum(0.0, np.minimum(y, y - recon)), 0.0) / sig
    # Blend full-window RMS and tail-5s peak RMS (analogous to H0, strictly one-sided)
    rms_all = float(np.sqrt(np.mean(pos_res * pos_res)))
    tail = pos_res[-min(5, pos_res.size) :]
    rms_tail = float(np.sqrt(np.mean(tail * tail)))
    return float(0.5 * rms_all + 0.5 * rms_tail)


def run_blind_unsupervised_machine(
    *,
    starts: np.ndarray,
    X_raw: np.ndarray,
    W_exh: np.ndarray,
    W_vac: np.ndarray,
    aux: dict[str, np.ndarray],
    regime_keys: np.ndarray,
    caps: dict[str, bool],
    blind_gap: int = BLIND_GAP_CYCLES,
) -> dict[str, Any]:
    """Run strictly blind, forward-causal unsupervised scoring on ONE machine (labels_read = 0).

    Produces:
      - Per-feature oriented ShortRef & LongRef z-scores + AR(1) innovations + causal conformal thresholds
      - Route U1 (FDI Closed-Loop Input-Output Parity Residual)
      - Route U2 (Directional Multi-Regime FPCA SPE_+ [30s, 60s, P4B Vac] + Multi-Channel Q_+)
      - Route U3 (Parameter-Free Conformal p-value Fusion: Tippett Min-P & Truncated Fisher)
      - Exact causal single-tire alarms (`T1` primary!) AND empirical pair-calibrated `2-of-2` diagnostics.
    """
    n_c, n_f = X_raw.shape
    leak_signs = np.array([sp.leak_sign for sp in FEATURE_SPECS], dtype=np.float64)
    floors = np.array([sp.scale_floor for sp in FEATURE_SPECS], dtype=np.float64)

    # Active feature mask by hardware capability
    active_feat = np.ones(n_f, dtype=bool)
    for j, sp in enumerate(FEATURE_SPECS):
        if sp.requires_valve and not caps["has_valve"]:
            active_feat[j] = False
        if sp.requires_vacuum and not caps["has_vacuum"]:
            active_feat[j] = False
        if sp.requires_dm and not caps["has_dm"]:
            active_feat[j] = False

    # Outputs: oriented directional scores (strictly one-sided >= 0 for single-feature & route scores)
    Z_short = np.full((n_c, n_f), np.nan, dtype=np.float64)
    Z_long = np.full((n_c, n_f), np.nan, dtype=np.float64)
    Z_innov = np.full((n_c, n_f), np.nan, dtype=np.float64)
    Z_pos = np.full((n_c, n_f), np.nan, dtype=np.float64)  # max(0, Z_short) — primary single-channel score

    route_names = (
        "U1_FDI_ValveParity",
        "U1_FDI_ThermalParity",
        "U1_FDI_Joint",
        "U2_Exh_SPE30",
        "U2_Exh_SPE60",
        "U2_Vac_SPE",
        "U2_Multi_Qplus",
        "U2_Joint_Max",
        "U3_Conformal_Tippett",
        "U3_Conformal_TruncFisher",
    )
    route_scores: dict[str, np.ndarray] = {rn: np.full(n_c, np.nan, dtype=np.float64) for rn in route_names}
    route_scores_pw: dict[str, np.ndarray] = {rn: np.full(n_c, np.nan, dtype=np.float64) for rn in route_names}

    # Causal rolling pools keyed by regime (ONLY updated from delayed queue `c - blind_gap`!)
    reg_x_hist: dict[str, deque[np.ndarray]] = {}
    reg_we_hist: dict[str, deque[np.ndarray]] = {}
    reg_wv_hist: dict[str, deque[np.ndarray]] = {}
    reg_aux_hist: dict[str, deque[tuple[float, float, float, float]]] = {}
    reg_z_hist: dict[str, deque[np.ndarray]] = {}
    reg_z_adj: dict[str, deque[bool]] = {}
    reg_last_added_c: dict[str, int] = {}

    # Cached per-regime models (refitted lazily every 100 clean cycles strictly on `<= c - blind_gap`!)
    reg_stats_cache: dict[str, dict[str, Any]] = {}
    reg_fpca_exh_cache: dict[str, dict[str, Any] | None] = {}
    reg_fpca_vac_cache: dict[str, dict[str, Any] | None] = {}
    reg_lw_cache: dict[str, dict[str, Any] | None] = {}
    reg_u1_valve_cache: dict[str, dict[str, Any] | None] = {}
    reg_u1_therm_cache: dict[str, dict[str, Any] | None] = {}
    reg_model_fit_n: dict[str, int] = {}
    reg_phi_cache: dict[str, np.ndarray] = {}

    # Machine-wide fallback pool (only used when regime pool < 20)
    mach_x_hist: deque[np.ndarray] = deque(maxlen=250)
    mach_stats_cache: dict[str, Any] = {"n": 0, "m_long": None, "m_short": None, "s_long": None}

    # Per-group causal score histories for U3 parameter-free conformal p-values
    groups = ("G1_ValvePressUp", "G2_HoldDecay", "G3_ExhaustThermal", "G4_VacuumDM")
    grp_cols = {
        g: [j for j, sp in enumerate(FEATURE_SPECS) if sp.group == g and active_feat[j]]
        for g in groups
    }
    grp_cal_pool: dict[str, deque[float]] = {g: deque(maxlen=MAX_CAL_WINDOW) for g in groups}

    # Pending delay queue to enforce strict `L = blind_gap` separation!
    pending_queue: deque[tuple[int, str, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float], np.ndarray, dict[str, float]]] = deque()

    def _compute_stats(buf: deque[np.ndarray]) -> dict[str, Any]:
        arr = np.asarray(list(buf), dtype=np.float64)
        n_b = arr.shape[0]
        cnt = np.sum(np.isfinite(arr), axis=0)
        m_long = np.full(n_f, np.nan, dtype=np.float64)
        s_long = floors.copy()
        ok = cnt >= 12
        if np.any(ok):
            m_long[ok] = np.nanmedian(arr[:, ok], axis=0)
            q75 = np.nanquantile(arr[:, ok], 0.75, axis=0)
            q25 = np.nanquantile(arr[:, ok], 0.25, axis=0)
            s_long[ok] = np.maximum((q75 - q25) / 1.349, floors[ok])
        tail30 = arr[-min(30, n_b) :]
        cnt30 = np.sum(np.isfinite(tail30), axis=0)
        m_short = m_long.copy()
        ok30 = cnt30 >= 8
        if np.any(ok30):
            m_short[ok30] = np.nanmedian(tail30[:, ok30], axis=0)
        return {"n": n_b, "m_long": m_long, "m_short": m_short, "s_long": s_long}

    def _maybe_refit_regime_models(rk: str) -> None:
        buf_x = reg_x_hist[rk]
        nb = len(buf_x)
        prev_n = reg_model_fit_n.get(rk, 0)
        if nb < 35 or (prev_n > 0 and (nb - prev_n) < 100 and nb >= 80):
            return
        if prev_n > 0 and nb < 80 and (nb - prev_n) < 25:
            return
        reg_model_fit_n[rk] = nb

        # 1. FPCA on exhaust curves (0..60s) & vacuum curves (15..75s)
        we_arr = np.asarray(list(reg_we_hist[rk]), dtype=np.float64)
        reg_fpca_exh_cache[rk] = _fit_curve_fpca(we_arr, n_comp=3, floor=0.35)
        if caps["has_vacuum"]:
            wv_arr = np.asarray(list(reg_wv_hist[rk]), dtype=np.float64)
            reg_fpca_vac_cache[rk] = _fit_curve_fpca(wv_arr, n_comp=2, floor=0.03)

        # 2. Multi-channel directional covariance (Ledoit-Wolf on historical Z_short)
        zb = reg_z_hist[rk]
        if len(zb) >= 35:
            Z_arr = np.asarray(list(zb), dtype=np.float64)
            act_cols = [j for j in range(n_f) if active_feat[j] and int(np.sum(np.isfinite(Z_arr[:, j]))) >= 25]
            if len(act_cols) >= 3:
                Zs = Z_arr[:, act_cols]
                # Clip +/-4 sigma and impute rare NaNs with 0 for robust normal covariance
                Zs = np.where(np.isfinite(Zs), np.clip(Zs, -4.0, 4.0), 0.0)
                lw = LedoitWolf(assume_centered=True).fit(Zs)
                reg_lw_cache[rk] = {"cols": act_cols, "prec": lw.precision_}
            # AR(1) phi per feature strictly on historical Z_long/Z_short
            adj_arr = np.asarray(list(reg_z_adj[rk])[1:], dtype=bool)
            phis = np.zeros(n_f, dtype=np.float64)
            for j in range(n_f):
                if active_feat[j]:
                    phis[j] = estimate_ar1_phi(Z_arr[:, j], adj_arr)
            reg_phi_cache[rk] = phis

        # 3. Route U1: Closed-Loop FDI Parity Equations (Ridge on normal history!)
        X_arr = np.asarray(list(buf_x), dtype=np.float64)
        aux_arr = np.asarray(list(reg_aux_hist[rk]), dtype=np.float64)  # [p2_med, p3_med, pre_t, p4_p30]
        if caps["has_valve"]:
            # Predict p2_v_mean from [p2_med, p2_dp100s, pre_t, p3_med]
            y_v = X_arr[:, FEAT_IDX["p2_v_mean"]]
            X_v = np.column_stack([aux_arr[:, 0], X_arr[:, FEAT_IDX["p2_dp100s"]], aux_arr[:, 2], aux_arr[:, 1]])
            ok = np.isfinite(y_v) & np.all(np.isfinite(X_v), axis=1)
            if int(np.sum(ok)) >= 35:
                xm = np.median(X_v[ok], axis=0)
                xs = np.maximum(np.std(X_v[ok], axis=0), 1e-4)
                Xs = (X_v[ok] - xm) / xs
                mdl = Ridge(alpha=5.0).fit(Xs, y_v[ok])
                res = y_v[ok] - mdl.predict(Xs)
                r_sc = max(float((np.quantile(res, 0.75) - np.quantile(res, 0.25)) / 1.349), 0.35)
                reg_u1_valve_cache[rk] = {"mdl": mdl, "xm": xm, "xs": xs, "r_med": float(np.median(res)), "r_sc": r_sc}
        # Thermal parity: predict dt_max_30 from [t_6to1, p3_med, pre_t, dt_max_20_free -> use pre-exhaust + t_6to1]
        y_t = X_arr[:, FEAT_IDX["dt_max_30"]]
        X_t = np.column_stack([X_arr[:, FEAT_IDX["t_6to1"]], aux_arr[:, 1], aux_arr[:, 2], aux_arr[:, 3]])
        ok_t = np.isfinite(y_t) & np.all(np.isfinite(X_t), axis=1)
        if int(np.sum(ok_t)) >= 35:
            xm = np.median(X_t[ok_t], axis=0)
            xs = np.maximum(np.std(X_t[ok_t], axis=0), 1e-4)
            Xs = (X_t[ok_t] - xm) / xs
            mdl = Ridge(alpha=5.0).fit(Xs, y_t[ok_t])
            res = y_t[ok_t] - mdl.predict(Xs)
            r_sc = max(float((np.quantile(res, 0.75) - np.quantile(res, 0.25)) / 1.349), 0.40)
            reg_u1_therm_cache[rk] = {"mdl": mdl, "xm": xm, "xs": xs, "r_med": float(np.median(res)), "r_sc": r_sc}

    def _release_delayed_to_pools(cur_c: int) -> None:
        """Promote ONLY cycles with index <= cur_c - (blind_gap + 1) into causal pools."""
        while pending_queue and pending_queue[0][0] <= cur_c - (blind_gap + 1):
            pc, prk, px, pwe, pwv, paux, pz_short, p_grp_scores = pending_queue.popleft()
            if np.any(np.isfinite(px)):
                mach_x_hist.append(px)
                if len(mach_x_hist) >= 15 and (len(mach_x_hist) <= 40 or len(mach_x_hist) % 10 == 0):
                    mach_stats_cache.update(_compute_stats(mach_x_hist))
                if prk not in ("UNK_REC", "UNK_SIG"):
                    if prk not in reg_x_hist:
                        reg_x_hist[prk] = deque(maxlen=200)
                        reg_we_hist[prk] = deque(maxlen=200)
                        reg_wv_hist[prk] = deque(maxlen=200)
                        reg_aux_hist[prk] = deque(maxlen=200)
                        reg_z_hist[prk] = deque(maxlen=200)
                        reg_z_adj[prk] = deque(maxlen=200)
                    reg_x_hist[prk].append(px)
                    reg_we_hist[prk].append(pwe)
                    reg_wv_hist[prk].append(pwv)
                    reg_aux_hist[prk].append(paux)
                    is_adj = (prk in reg_last_added_c) and (pc - reg_last_added_c[prk] == 1)
                    reg_last_added_c[prk] = pc
                    reg_z_hist[prk].append(pz_short)
                    reg_z_adj[prk].append(is_adj)
                    nb = len(reg_x_hist[prk])
                    if nb >= 15 and (nb <= 40 or nb % 5 == 0):
                        reg_stats_cache[prk] = _compute_stats(reg_x_hist[prk])
                    _maybe_refit_regime_models(prk)
                for g, gv in p_grp_scores.items():
                    if np.isfinite(gv):
                        grp_cal_pool[g].append(gv)

    # --- Main strictly-causal streaming pass over all cycles 0 .. n_c - 1 ---
    for c in range(n_c):
        _release_delayed_to_pools(c)
        rk = str(regime_keys[c])
        x = X_raw[c]
        we = W_exh[c]
        wv = W_vac[c]
        ax_tup = (
            float(aux["p2_med"][c]),
            float(aux["p3_med"][c]),
            float(aux["pre_t"][c]),
            float(aux["p4_p30"][c]),
        )

        # Fetch strictly causal baseline (regime pool if n>=20, else machine fallback)
        st = reg_stats_cache.get(rk)
        if st is None or st["n"] < 20:
            st = mach_stats_cache if mach_stats_cache["n"] >= 20 else None

        z_sh = np.full(n_f, np.nan, dtype=np.float64)
        z_lg = np.full(n_f, np.nan, dtype=np.float64)
        if st is not None:
            m_sh = st["m_short"]
            m_lg = st["m_long"]
            sc = st["s_long"]
            ok = active_feat & np.isfinite(x) & np.isfinite(m_sh) & np.isfinite(sc) & (sc > 0.0)
            z_sh[ok] = leak_signs[ok] * (x[ok] - m_sh[ok]) / sc[ok]
            ok_l = active_feat & np.isfinite(x) & np.isfinite(m_lg) & np.isfinite(sc) & (sc > 0.0)
            z_lg[ok_l] = leak_signs[ok_l] * (x[ok_l] - m_lg[ok_l]) / sc[ok_l]

        Z_short[c] = z_sh
        Z_long[c] = z_lg
        Z_pos[c] = np.where(np.isfinite(z_sh), np.maximum(0.0, z_sh), np.nan)

        # Causal AR(1) innovation (only when c-1 is same-regime and gap <= 3600s)
        phis = reg_phi_cache.get(rk, np.zeros(n_f, dtype=np.float64))
        same_prev = (
            c > 0
            and str(regime_keys[c - 1]) == rk
            and (float(starts[c] - starts[c - 1]) <= DOWNTIME_RESET_S)
        )
        if same_prev:
            prev_z = Z_short[c - 1]
            ok_in = np.isfinite(z_sh) & np.isfinite(prev_z)
            Z_innov[c, ok_in] = z_sh[ok_in] - phis[ok_in] * prev_z[ok_in]
            ok_only = np.isfinite(z_sh) & (~np.isfinite(prev_z))
            Z_innov[c, ok_only] = z_sh[ok_only]
        else:
            Z_innov[c] = z_sh

        # --- Route U1: FDI Closed-Loop Input-Output Parity Residuals ---
        u1_v = np.nan
        u1_vm = reg_u1_valve_cache.get(rk)
        if caps["has_valve"] and u1_vm is not None:
            yv = x[FEAT_IDX["p2_v_mean"]]
            xv = np.array([ax_tup[0], x[FEAT_IDX["p2_dp100s"]], ax_tup[2], ax_tup[1]], dtype=np.float64)
            if np.isfinite(yv) and np.all(np.isfinite(xv)):
                pred_v = float(u1_vm["mdl"].predict(((xv - u1_vm["xm"]) / u1_vm["xs"]).reshape(1, -1))[0])
                u1_v = max(0.0, (yv - pred_v - u1_vm["r_med"]) / u1_vm["r_sc"])
                # Combine with press-up time / p1 valve excess if available
                z_t10 = Z_pos[c, FEAT_IDX["t_to_10bar"]]
                z_v1 = Z_pos[c, FEAT_IDX["p1_v_mean"]]
                extras = [v for v in (u1_v, z_t10, z_v1) if np.isfinite(v)]
                u1_v = float(max(extras)) if extras else u1_v
        route_scores["U1_FDI_ValveParity"][c] = u1_v

        u1_t = np.nan
        u1_tm = reg_u1_therm_cache.get(rk)
        if u1_tm is not None:
            yt = x[FEAT_IDX["dt_max_30"]]
            xt = np.array([x[FEAT_IDX["t_6to1"]], ax_tup[1], ax_tup[2], ax_tup[3]], dtype=np.float64)
            if np.isfinite(yt) and np.all(np.isfinite(xt)):
                pred_t = float(u1_tm["mdl"].predict(((xt - u1_tm["xm"]) / u1_tm["xs"]).reshape(1, -1))[0])
                u1_t = max(0.0, (yt - pred_t - u1_tm["r_med"]) / u1_tm["r_sc"])
        route_scores["U1_FDI_ThermalParity"][c] = u1_t

        u1_parts = [v for v in (u1_v, u1_t) if np.isfinite(v)]
        if u1_parts:
            route_scores["U1_FDI_Joint"][c] = float(max(u1_parts))

        # --- Route U2: Directional Multi-Regime FPCA SPE_+ & Multi-Channel Q_+ ---
        exh_mdl = reg_fpca_exh_cache.get(rk)
        spe30 = _score_one_sided_fpca_spe(we, exh_mdl, t_end=31)
        spe60 = _score_one_sided_fpca_spe(we, exh_mdl, t_end=61)
        route_scores["U2_Exh_SPE30"][c] = spe30
        route_scores["U2_Exh_SPE60"][c] = spe60

        vac_spe = np.nan
        if caps["has_vacuum"]:
            vac_mdl = reg_fpca_vac_cache.get(rk)
            vac_spe = _score_one_sided_fpca_spe(wv, vac_mdl, t_end=VAC_CURVE_LEN)
        route_scores["U2_Vac_SPE"][c] = vac_spe

        q_plus = np.nan
        lw_info = reg_lw_cache.get(rk)
        if lw_info is not None:
            cols = lw_info["cols"]
            zv = np.array([Z_pos[c, j] if np.isfinite(Z_pos[c, j]) else 0.0 for j in cols], dtype=np.float64)
            if int(np.sum(np.isfinite(Z_pos[c, cols]))) >= 3:
                quad = float(zv @ lw_info["prec"] @ zv)
                q_plus = float(np.sqrt(max(0.0, quad) / float(len(cols))))
        route_scores["U2_Multi_Qplus"][c] = q_plus

        u2_parts = [v for v in (spe30, spe60, vac_spe, q_plus) if np.isfinite(v)]
        if u2_parts:
            route_scores["U2_Joint_Max"][c] = float(max(u2_parts))

        # --- Route U3: Parameter-Free Conformal p-value Fusion across Physical Groups ---
        grp_raw: dict[str, float] = {}
        grp_pvals: list[float] = []
        for g in groups:
            gcols = grp_cols[g]
            if not gcols:
                continue
            vals = [Z_pos[c, j] for j in gcols if np.isfinite(Z_pos[c, j])]
            if not vals:
                continue
            gs = float(max(vals))
            grp_raw[g] = gs
            pool = grp_cal_pool[g]
            if len(pool) >= 40:
                p_arr = np.asarray(list(pool), dtype=np.float64)
                pv = float((1 + int(np.sum(p_arr >= gs))) / (p_arr.size + 1))
                grp_pvals.append(pv)

        if grp_pvals:
            route_scores["U3_Conformal_Tippett"][c] = float(-np.log10(min(grp_pvals)))
            # Truncated Fisher: combine only mildly-elevated groups (p < 0.05) to avoid dilution by noise groups
            sig_ps = [p for p in grp_pvals if p < 0.05]
            route_scores["U3_Conformal_TruncFisher"][c] = (
                float(-2.0 * np.sum(np.log(sig_ps))) if sig_ps else 0.0
            )

        # Queue cycle c into delayed buffer (will NEVER become visible until cycle c + blind_gap + 1!)
        pending_queue.append((c, rk, x.copy(), we.copy(), wv.copy(), ax_tup, z_sh.copy(), grp_raw))

    # --- Pre-whitened route scores (strictly causal AR(1) on route score stream) ---
    for rn in route_names:
        sc_arr = route_scores[rn]
        pw = np.full(n_c, np.nan, dtype=np.float64)
        hist_s: deque[float] = deque(maxlen=400)
        hist_adj: deque[bool] = deque(maxlen=400)
        for c in range(n_c):
            if c - (blind_gap + 1) >= 0:
                pc = c - (blind_gap + 1)
                if np.isfinite(sc_arr[pc]):
                    adj_p = (
                        pc > 0
                        and str(regime_keys[pc]) == str(regime_keys[pc - 1])
                        and float(starts[pc] - starts[pc - 1]) <= DOWNTIME_RESET_S
                    )
                    hist_s.append(float(sc_arr[pc]))
                    hist_adj.append(adj_p)
            phi_r = estimate_ar1_phi(np.asarray(list(hist_s)), np.asarray(list(hist_adj)[1:], dtype=bool)) if len(hist_s) >= 40 else 0.0
            same_prev = c > 0 and str(regime_keys[c]) == str(regime_keys[c - 1]) and float(starts[c] - starts[c - 1]) <= DOWNTIME_RESET_S
            if np.isfinite(sc_arr[c]):
                if same_prev and np.isfinite(sc_arr[c - 1]):
                    pw[c] = max(0.0, float(sc_arr[c] - phi_r * sc_arr[c - 1]))
                else:
                    pw[c] = float(sc_arr[c])
        route_scores_pw[rn] = pw

    return {
        "active_feat": active_feat,
        "Z_short": Z_short,
        "Z_long": Z_long,
        "Z_innov": Z_innov,
        "Z_pos": Z_pos,
        "route_scores": route_scores,
        "route_scores_pw": route_scores_pw,
    }


def apply_causal_conformal_alarms(
    scores: np.ndarray,
    starts: np.ndarray,
    regime_keys: np.ndarray,
    *,
    alpha: float = 0.005,
    blind_gap: int = BLIND_GAP_CYCLES,
    min_cal: int = MIN_CAL_SAMPLES,
    max_cal: int = MAX_CAL_WINDOW,
) -> dict[str, np.ndarray]:
    """Strictly forward-causal conformal alarm calibration for BOTH:
      1. Single-tire alarms (`T1` primary!): empirical order stat over past non-alarmed cycles (<= c - blind_gap - 1)
      2. Empirical pair-calibrated `2-of-2` alarms (`M2(c) = min(S(c-1), S(c))` secondary diagnostic):
         threshold calibrated empirically on REAL past consecutive normal pairs (immune to autocorrelation!).
    """
    n = len(scores)
    thr_1 = np.full(n, np.nan, dtype=np.float64)
    al_1 = np.zeros(n, dtype=bool)
    ready_1 = np.zeros(n, dtype=bool)

    m2_score = np.full(n, np.nan, dtype=np.float64)
    thr_2 = np.full(n, np.nan, dtype=np.float64)
    al_2 = np.zeros(n, dtype=bool)
    ready_2 = np.zeros(n, dtype=bool)

    cal1: deque[float] = deque(maxlen=max_cal)
    cal2: deque[float] = deque(maxlen=max_cal)
    pend1: deque[tuple[int, float, float]] = deque()
    pend2: deque[tuple[int, float, float]] = deque()

    for c in range(n):
        # Release cycles strictly past the blind gap.
        # Anti-tail-censoring guarantee (caught by test_07): NEVER drop mild threshold-crossing normal
        # realizations (which causes a left-truncation threshold death spiral!); only block extreme
        # runaway spikes (> 2.5x current threshold) from polluting the rolling pool.
        while pend1 and pend1[0][0] <= c - (blind_gap + 1):
            _, pv, p_thr = pend1.popleft()
            if np.isfinite(pv):
                is_extreme_spike = np.isfinite(p_thr) and (p_thr > 0.0) and (pv > 2.5 * p_thr)
                if not is_extreme_spike:
                    cal1.append(pv)
        while pend2 and pend2[0][0] <= c - (blind_gap + 1):
            _, pv2, p_thr2 = pend2.popleft()
            if np.isfinite(pv2):
                is_extreme_spike2 = np.isfinite(p_thr2) and (p_thr2 > 0.0) and (pv2 > 2.5 * p_thr2)
                if not is_extreme_spike2:
                    cal2.append(pv2)

        # Single-tire causal threshold & alarm
        s_c = float(scores[c]) if np.isfinite(scores[c]) else np.nan
        t1 = np.nan
        if len(cal1) >= min_cal and np.isfinite(s_c):
            ready_1[c] = True
            t1 = causal_order_stat_threshold(np.asarray(list(cal1), dtype=np.float64), alpha)
            thr_1[c] = t1
            al_1[c] = bool(s_c > t1)
        pend1.append((c, s_c, t1))

        # Pair score M2(c): STRICTLY resets on regime change or downtime > 3600s!
        same_cont = (
            c > 0
            and str(regime_keys[c]) == str(regime_keys[c - 1])
            and float(starts[c] - starts[c - 1]) <= DOWNTIME_RESET_S
            and np.isfinite(scores[c])
            and np.isfinite(scores[c - 1])
        )
        mv = float(min(scores[c - 1], scores[c])) if same_cont else np.nan
        m2_score[c] = mv
        t2 = np.nan
        if len(cal2) >= min_cal and np.isfinite(mv):
            ready_2[c] = True
            t2 = causal_order_stat_threshold(np.asarray(list(cal2), dtype=np.float64), alpha)
            thr_2[c] = t2
            al_2[c] = bool(mv > t2)
        pend2.append((c, mv, t2))

    return {
        "thr_1": thr_1,
        "alarm_1": al_1,
        "ready_1": ready_1,
        "m2_score": m2_score,
        "thr_2": thr_2,
        "alarm_2": al_2,
        "ready_2": ready_2,
    }
