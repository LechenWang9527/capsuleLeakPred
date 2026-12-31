"""T03-B01-R02: Strictly causal, zero-label refined unsupervised pinhole engine (M1 + M2 + M3).

All design constants are locked in `PLAN_R02.md` BEFORE execution (zero event-driven tuning):
  - BLIND_GAP_CYCLES = 4 (`[c-1..c-4]` NEVER enter cycle `c` baseline, FPCA, covariance, or calibration)
  - SHORT_REF_WINDOW = 30 cycles (same-regime preferred when >=12, machine fallback otherwise)
  - EXH_SCALE_FLOOR = 0.35 degC; VAC_SCALE_FLOOR = 0.03 bar; VAC_ONSET_BAR = -0.10 bar
  - M1: ShortRef-detrended strictly one-sided exhaust waveform engine (RMS, Peak, Detrended FPCA SPE_+)
  - M2: Pruned hardware-adaptive 3-track clean architecture (Track A PreExh, Track B Exhaust, Track C Aligned P4B Vac)
  - M3: Regime-normalized causal conformal calibration (with smooth fallback for regimes < 40 cycles)
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

# Reuse R01 low-level causal primitives strictly read-only
_B01_DIR = Path(__file__).resolve().parents[1] / "b01_observability"
if str(_B01_DIR) not in sys.path:
    sys.path.insert(0, str(_B01_DIR))

from pinhole_physics_features import (  # noqa: E402
    EXH_CURVE_LEN,
    FEAT_IDX,
    extract_machine_physics,
)
from unsupervised_routes import (  # noqa: E402
    BLIND_GAP_CYCLES,
    DOWNTIME_RESET_S,
    MAX_CAL_WINDOW,
    MIN_CAL_SAMPLES,
    _fit_curve_fpca,
    _score_one_sided_fpca_spe,
    apply_causal_conformal_alarms,
    causal_order_stat_threshold,
    estimate_ar1_phi,
)

SHORT_REF_WIN = 30
MIN_REG_SHORT = 12
EXH_FLOOR = 0.35
VAC_FLOOR = 0.03
VAC_ONSET_BAR = -0.10
VAC_AL_LEN = 41  # 0..40s starting from causal P < -0.10 bar crossing
MAX_POST_VAC_S = 140
MIN_REG_NORM = 40


@dataclass(frozen=True)
class CleanFeatSpec:
    name: str
    track: str  # TrackA_PreExh | TrackB_Exhaust | TrackC_Vacuum
    leak_sign: float
    floor: float
    already_detrended: bool = False
    requires_valve: bool = False
    requires_vacuum: bool = False


CLEAN_FEATS: tuple[CleanFeatSpec, ...] = (
    # Track A: Pre-Exhaust Early (P0-P2, ~10 min before exhaust!)
    CleanFeatSpec("t_to_10bar", "TrackA_PreExh", +1.0, 1.5),
    CleanFeatSpec("p0_mean", "TrackA_PreExh", -1.0, 0.05),
    CleanFeatSpec("p1_v_mean", "TrackA_PreExh", +1.0, 1.0, requires_valve=True),
    CleanFeatSpec("p2_v_mean", "TrackA_PreExh", +1.0, 0.5, requires_valve=True),
    # Track B: Exhaust Thermal (P4A 0..30s, ShortRef-detrended + 20s anchor)
    CleanFeatSpec("detr_exh30_rms", "TrackB_Exhaust", +1.0, 0.25, already_detrended=True),
    CleanFeatSpec("detr_exh20_peak", "TrackB_Exhaust", +1.0, 0.35, already_detrended=True),
    CleanFeatSpec("dt_max_20", "TrackB_Exhaust", +1.0, 0.35),
    # Track C: Causal Vacuum-Onset-Aligned P4B (B/C presses with negative vacuum only)
    CleanFeatSpec("vac_al_min", "TrackC_Vacuum", +1.0, 0.02, requires_vacuum=True),
    CleanFeatSpec("vac_al_med30", "TrackC_Vacuum", +1.0, 0.02, requires_vacuum=True),
    CleanFeatSpec("vac_al_rebound", "TrackC_Vacuum", +1.0, 0.02, requires_vacuum=True),
    CleanFeatSpec("detr_vac_rms", "TrackC_Vacuum", +1.0, 0.25, already_detrended=True, requires_vacuum=True),
)
CLEAN_IDX: dict[str, int] = {sp.name: i for i, sp in enumerate(CLEAN_FEATS)}


def _fast_col_med_iqr(mat: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Fast column-wise nanmedian and robust IQR/1.349 with floor on small [N<=30, T] matrices."""
    t_dim = mat.shape[1]
    med = np.full(t_dim, np.nan, dtype=np.float64)
    sig = np.full(t_dim, floor, dtype=np.float64)
    cnt = np.sum(np.isfinite(mat), axis=0)
    ok = cnt >= 8
    if np.any(ok):
        sub = mat[:, ok]
        q25, q50, q75 = np.nanpercentile(sub, [25.0, 50.0, 75.0], axis=0)
        med[ok] = q50
        sig[ok] = np.maximum((q75 - q25) / 1.349, floor)
    return med, sig


def extract_r02_machine_inputs(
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
    """Extract R01 base curves + R02 causal P0 shaping & vacuum-onset-aligned P4B features."""
    base = extract_machine_physics(
        pressure=pressure,
        temp=temp,
        starts=starts,
        anchor_sec=anchor_sec,
        valve=valve,
        setpoint=setpoint,
        dm_temp=dm_temp,
        recipes=recipes,
    )
    caps = base["caps"]
    anchors = base["anchors"]
    X_r01 = base["X_raw"]
    W_exh = base["W_exh"]
    n_c = len(starts)
    L = len(pressure)

    p0_mean = np.full(n_c, np.nan, dtype=np.float64)
    vac_al_min = np.full(n_c, np.nan, dtype=np.float64)
    vac_al_med30 = np.full(n_c, np.nan, dtype=np.float64)
    vac_al_rebound = np.full(n_c, np.nan, dtype=np.float64)
    W_vac_al = np.full((n_c, VAC_AL_LEN), np.nan, dtype=np.float64)

    for c in range(n_c):
        s = int(starts[c])
        a = int(anchors[c])
        if a <= s + 100 or a >= L - 5:
            continue
        ps = pressure[s:a]
        ab10 = np.flatnonzero(np.isfinite(ps) & (ps >= 10.0))
        if ab10.size > 0:
            h = int(ab10[0])
            if h > 10:
                seg = ps[: max(1, h - 5)]
                seg = seg[np.isfinite(seg)]
                if seg.size >= 5:
                    p0_mean[c] = float(np.mean(seg))

        if caps["has_vacuum"]:
            end_lim = min(L, a + MAX_POST_VAC_S + 1)
            pp = pressure[a:end_lim].astype(np.float64)
            rep = len(pp)
            for k in range(15, len(pp)):
                if np.isfinite(pp[k]) and pp[k] >= 2.0:
                    rep = k
                    break
            pp = pp[:rep]
            if rep >= 20:
                vcross = np.flatnonzero(np.isfinite(pp[5:]) & (pp[5:] < VAC_ONSET_BAR))
                if vcross.size > 0:
                    v0 = int(vcross[0]) + 5
                    v_seg = pp[v0 : min(rep, v0 + VAC_AL_LEN)]
                    W_vac_al[c, : len(v_seg)] = v_seg
                    v50 = pp[v0 : min(rep, v0 + 50)]
                    vf = v50[np.isfinite(v50)]
                    if vf.size >= 8:
                        vac_al_min[c] = float(np.min(vf))
                        vac_al_med30[c] = float(np.median(vf[: min(30, vf.size)]))
                        if vf.size >= 12:
                            vac_al_rebound[c] = float(np.median(vf[-5:]) - np.min(vf[:10]))

    # Causally detect temperature cadence (1 Hz vs 10s hold) from valid exhaust curves (unlabeled)
    sample_w = W_exh[: min(n_c, 300), :31]
    diffs = np.abs(np.diff(sample_w, axis=1))
    fin_d = diffs[np.isfinite(diffs)]
    is_high_freq_temp = bool(fin_d.size > 100 and float(np.mean(fin_d > 1e-4)) > 0.25)

    # Assemble scalar raw matrix for non-waveform clean features (detr_* filled online in streaming engine)
    X_clean_raw = np.full((n_c, len(CLEAN_FEATS)), np.nan, dtype=np.float64)
    X_clean_raw[:, CLEAN_IDX["t_to_10bar"]] = X_r01[:, FEAT_IDX["t_to_10bar"]]
    X_clean_raw[:, CLEAN_IDX["p0_mean"]] = p0_mean
    X_clean_raw[:, CLEAN_IDX["p1_v_mean"]] = X_r01[:, FEAT_IDX["p1_v_mean"]]
    X_clean_raw[:, CLEAN_IDX["p2_v_mean"]] = X_r01[:, FEAT_IDX["p2_v_mean"]]
    X_clean_raw[:, CLEAN_IDX["dt_max_20"]] = X_r01[:, FEAT_IDX["dt_max_20"]]
    X_clean_raw[:, CLEAN_IDX["vac_al_min"]] = vac_al_min
    X_clean_raw[:, CLEAN_IDX["vac_al_med30"]] = vac_al_med30
    X_clean_raw[:, CLEAN_IDX["vac_al_rebound"]] = vac_al_rebound

    return {
        "caps": caps,
        "anchors": anchors,
        "regime_keys": base["regime_keys"],
        "has_recipe_id": base["has_recipe_id"],
        "is_high_freq_temp": is_high_freq_temp,
        "W_exh": W_exh,
        "W_vac_al": W_vac_al,
        "X_clean_raw": X_clean_raw,
    }


class _SlidingSortedWindow:
    """Exact bit-for-bit O(log N) sliding order-statistic & tail-count window (replaces O(N log N) per-step sort)."""

    __slots__ = ("maxlen", "fifo", "ordered")

    def __init__(self, maxlen: int) -> None:
        self.maxlen = int(maxlen)
        self.fifo: deque[float] = deque()
        self.ordered: list[float] = []

    def __len__(self) -> int:
        return len(self.ordered)

    def append(self, val: float) -> None:
        v = float(val)
        if len(self.fifo) >= self.maxlen:
            old = self.fifo.popleft()
            idx = bisect_left(self.ordered, old)
            del self.ordered[idx]
        self.fifo.append(v)
        insort(self.ordered, v)

    def count_ge(self, val: float) -> int:
        return len(self.ordered) - bisect_left(self.ordered, float(val))

    def order_stat_threshold(self, alpha: float, min_cal: int) -> float:
        n = len(self.ordered)
        if n < min_cal:
            return np.nan
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        k = min(max(k, 1), n)
        return float(self.ordered[k - 1])


def apply_causal_conformal_fast(
    scores: np.ndarray,
    starts: np.ndarray,
    regime_keys: np.ndarray,
    *,
    alpha: float = 0.005,
    blind_gap: int = BLIND_GAP_CYCLES,
    min_cal: int = MIN_CAL_SAMPLES,
    max_cal: int = MAX_CAL_WINDOW,
) -> dict[str, np.ndarray]:
    """Bit-for-bit identical O(log N) sliding-window version of R01 apply_causal_conformal_alarms."""
    n = len(scores)
    thr_1 = np.full(n, np.nan, dtype=np.float64)
    al_1 = np.zeros(n, dtype=bool)
    ready_1 = np.zeros(n, dtype=bool)

    m2_score = np.full(n, np.nan, dtype=np.float64)
    thr_2 = np.full(n, np.nan, dtype=np.float64)
    al_2 = np.zeros(n, dtype=bool)
    ready_2 = np.zeros(n, dtype=bool)

    cal1 = _SlidingSortedWindow(max_cal)
    cal2 = _SlidingSortedWindow(max_cal)
    pend1: deque[tuple[int, float, float]] = deque()
    pend2: deque[tuple[int, float, float]] = deque()

    for c in range(n):
        while pend1 and pend1[0][0] <= c - (blind_gap + 1):
            _, pv, p_thr = pend1.popleft()
            if np.isfinite(pv):
                if not (np.isfinite(p_thr) and (p_thr > 0.0) and (pv > 2.5 * p_thr)):
                    cal1.append(pv)
        while pend2 and pend2[0][0] <= c - (blind_gap + 1):
            _, pv2, p_thr2 = pend2.popleft()
            if np.isfinite(pv2):
                if not (np.isfinite(p_thr2) and (p_thr2 > 0.0) and (pv2 > 2.5 * p_thr2)):
                    cal2.append(pv2)

        s_c = float(scores[c]) if np.isfinite(scores[c]) else np.nan
        t1 = np.nan
        if len(cal1) >= min_cal and np.isfinite(s_c):
            ready_1[c] = True
            t1 = cal1.order_stat_threshold(alpha, min_cal)
            thr_1[c] = t1
            al_1[c] = bool(s_c > t1)
        pend1.append((c, s_c, t1))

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
            t2 = cal2.order_stat_threshold(alpha, min_cal)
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


def apply_regime_norm_conformal_alarms(
    scores: np.ndarray,
    starts: np.ndarray,
    regime_keys: np.ndarray,
    *,
    alpha: float = 0.005,
    blind_gap: int = BLIND_GAP_CYCLES,
    min_cal: int = MIN_CAL_SAMPLES,
    max_cal: int = MAX_CAL_WINDOW,
    min_reg_norm: int = MIN_REG_NORM,
) -> dict[str, np.ndarray]:
    """Module M3: Regime-normalized strictly forward-causal conformal calibration.

    Before entering the rolling conformal threshold pool (`cal1`), each cycle's score `S(c)` is
    aligned onto a common per-regime tail scale `(S(c) - q50(rk)) / w95(rk)` estimated strictly from
    delayed cycles `<= c - blind_gap - 1`. Cold-start regimes (`n_rk < min_reg_norm`) smoothly fall
    back to the machine-wide causal `q50 / w95` scale to avoid small-sample tail instability.
    """
    n = len(scores)
    norm_scores = np.full(n, np.nan, dtype=np.float64)
    reg_raw: dict[str, deque[float]] = {}
    reg_params: dict[str, tuple[float, float]] = {}
    glob_raw: deque[float] = deque(maxlen=max_cal)
    glob_params: tuple[float, float] = (0.0, 1.0)
    pend_raw: deque[tuple[int, str, float]] = deque()

    for c in range(n):
        while pend_raw and pend_raw[0][0] <= c - (blind_gap + 1):
            _, prk, pv = pend_raw.popleft()
            if not np.isfinite(pv):
                continue
            glob_raw.append(pv)
            ng = len(glob_raw)
            if ng >= min_reg_norm and (ng <= 120 or ng % 20 == 0):
                ga = np.asarray(list(glob_raw), dtype=np.float64)
                gq50, gq95 = np.percentile(ga, [50.0, 95.0])
                glob_params = (float(gq50), max(float(gq95 - gq50), 0.10))
            if prk not in ("UNK_REC", "UNK_SIG"):
                if prk not in reg_raw:
                    reg_raw[prk] = deque(maxlen=1000)
                reg_raw[prk].append(pv)
                nr = len(reg_raw[prk])
                if nr >= min_reg_norm and (nr <= 100 or nr % 10 == 0):
                    ra = np.asarray(list(reg_raw[prk]), dtype=np.float64)
                    rq50, rq95 = np.percentile(ra, [50.0, 95.0])
                    floor_w = max(0.10, 0.25 * glob_params[1])
                    reg_params[prk] = (float(rq50), max(float(rq95 - rq50), floor_w))

        rk = str(regime_keys[c])
        sc = float(scores[c]) if np.isfinite(scores[c]) else np.nan
        if np.isfinite(sc):
            if rk in reg_params:
                q50, w = reg_params[rk]
                norm_scores[c] = max(0.0, (sc - q50) / w)
            elif len(glob_raw) >= min_reg_norm:
                q50, w = glob_params
                norm_scores[c] = max(0.0, (sc - q50) / w)
            else:
                norm_scores[c] = sc
        pend_raw.append((c, rk, sc))

    out = apply_causal_conformal_fast(
        norm_scores,
        starts,
        regime_keys,
        alpha=alpha,
        blind_gap=blind_gap,
        min_cal=min_cal,
        max_cal=max_cal,
    )
    out["norm_scores"] = norm_scores
    return out


def run_r02_clean_machine(
    *,
    starts: np.ndarray,
    X_clean_raw: np.ndarray,
    W_exh: np.ndarray,
    W_vac_al: np.ndarray,
    regime_keys: np.ndarray,
    caps: dict[str, bool],
    is_high_freq_temp: bool,
    blind_gap: int = BLIND_GAP_CYCLES,
) -> dict[str, Any]:
    """Run strictly blind, forward-causal R02 engine (M1 + M2) on ONE press (labels_read = 0)."""
    n_c, n_f = X_clean_raw.shape
    signs = np.array([sp.leak_sign for sp in CLEAN_FEATS], dtype=np.float64)
    floors = np.array([sp.floor for sp in CLEAN_FEATS], dtype=np.float64)

    active = np.ones(n_f, dtype=bool)
    for j, sp in enumerate(CLEAN_FEATS):
        if sp.requires_valve and not caps["has_valve"]:
            active[j] = False
        if sp.requires_vacuum and not caps["has_vacuum"]:
            active[j] = False

    tracks = ("TrackA_PreExh", "TrackB_Exhaust", "TrackC_Vacuum")
    track_cols = {
        tk: [j for j, sp in enumerate(CLEAN_FEATS) if sp.track == tk and active[j]]
        for tk in tracks
    }
    active_tracks = [tk for tk in tracks if len(track_cols[tk]) > 0]

    # Online scores
    S_feat = np.full((n_c, n_f), np.nan, dtype=np.float64)  # One-sided clean scores for all 11 features
    route_names = (
        "R2_M1_DetrExh_RMS",
        "R2_M1_DetrExh_Peak",
        "R2_M1_DetrExh_FPCA",
        "R2_TrackB_DetrExh",
        "R2_M2_Clean_Tippett",
        "R2_M2_Clean_TruncFisher",
        "R2_M2_Clean_Qplus",
    )
    route_scores: dict[str, np.ndarray] = {rn: np.full(n_c, np.nan, dtype=np.float64) for rn in route_names}
    route_scores_pw: dict[str, np.ndarray] = {rn: np.full(n_c, np.nan, dtype=np.float64) for rn in route_names}
    track_pvals_out: dict[str, np.ndarray] = {tk: np.full(n_c, np.nan, dtype=np.float64) for tk in tracks}

    # Strictly delayed pools (ONLY populated from cycles <= c - blind_gap - 1)
    reg_x: dict[str, deque[np.ndarray]] = {}
    reg_x_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mach_x: deque[np.ndarray] = deque(maxlen=200)
    mach_x_stats: tuple[np.ndarray, np.ndarray] | None = None

    reg_we: dict[str, deque[np.ndarray]] = {}
    reg_we_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mach_we: deque[np.ndarray] = deque(maxlen=SHORT_REF_WIN)
    mach_we_stats: tuple[np.ndarray, np.ndarray] | None = None

    reg_dwe: dict[str, deque[np.ndarray]] = {}  # Detrended exhaust curves for M1 FPCA
    reg_dfpca: dict[str, dict[str, Any] | None] = {}
    reg_dfpca_n: dict[str, int] = {}

    reg_wva: dict[str, deque[np.ndarray]] = {}
    reg_wva_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mach_wva: deque[np.ndarray] = deque(maxlen=SHORT_REF_WIN)
    mach_wva_stats: tuple[np.ndarray, np.ndarray] | None = None

    # Clean signed ShortRef z-history for M2 Ledoit-Wolf Q_+
    reg_z_lw: dict[str, deque[np.ndarray]] = {}
    reg_lw_mdl: dict[str, dict[str, Any] | None] = {}
    reg_lw_n: dict[str, int] = {}

    # Per-feature & per-track conformal pools (strictly delayed by blind_gap, exact O(log N) bisect!)
    feat_cal: list[_SlidingSortedWindow] = [_SlidingSortedWindow(MAX_CAL_WINDOW) for _ in range(n_f)]
    track_cal: dict[str, _SlidingSortedWindow] = {tk: _SlidingSortedWindow(MAX_CAL_WINDOW) for tk in tracks}

    # Pending delay queue: (c, rk, x_raw, we, dwe, wva, s_feat, z_signed, tk_raw)
    pend: deque[Any] = deque()

    def _stats_x(buf: deque[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(list(buf), dtype=np.float64)
        cnt = np.sum(np.isfinite(arr), axis=0)
        med = np.full(n_f, np.nan, dtype=np.float64)
        sc = floors.copy()
        ok = cnt >= 12
        if np.any(ok):
            q25, q50, q75 = np.nanpercentile(arr[:, ok], [25.0, 50.0, 75.0], axis=0)
            sc[ok] = np.maximum((q75 - q25) / 1.349, floors[ok])
            tail = arr[-min(SHORT_REF_WIN, arr.shape[0]) :, ok]
            cnt_t = np.sum(np.isfinite(tail), axis=0)
            m_t = np.where(cnt_t >= 8, np.nanmedian(tail, axis=0), q50)
            med[ok] = m_t
        return med, sc

    def _release(cur_c: int) -> None:
        nonlocal mach_x_stats, mach_we_stats, mach_wva_stats
        while pend and pend[0][0] <= cur_c - (blind_gap + 1):
            _, prk, px, pwe, pdwe, pwva, psf, pz_sgn, ptk_raw = pend.popleft()
            if np.any(np.isfinite(px)):
                mach_x.append(px)
                if len(mach_x) >= 12 and (len(mach_x) <= 40 or len(mach_x) % 5 == 0):
                    mach_x_stats = _stats_x(mach_x)
            if np.sum(np.isfinite(pwe[:31])) >= 8:
                mach_we.append(pwe)
                if len(mach_we) >= MIN_REG_SHORT:
                    mach_we_stats = _fast_col_med_iqr(np.asarray(list(mach_we), dtype=np.float64), EXH_FLOOR)
            if caps["has_vacuum"] and np.sum(np.isfinite(pwva)) >= 8:
                mach_wva.append(pwva)
                if len(mach_wva) >= MIN_REG_SHORT:
                    mach_wva_stats = _fast_col_med_iqr(np.asarray(list(mach_wva), dtype=np.float64), VAC_FLOOR)

            if prk not in ("UNK_REC", "UNK_SIG"):
                if np.any(np.isfinite(px)):
                    reg_x.setdefault(prk, deque(maxlen=200)).append(px)
                    nx = len(reg_x[prk])
                    if nx >= 12 and (nx <= 40 or nx % 5 == 0):
                        reg_x_stats[prk] = _stats_x(reg_x[prk])
                if np.sum(np.isfinite(pwe[:31])) >= 8:
                    reg_we.setdefault(prk, deque(maxlen=SHORT_REF_WIN)).append(pwe)
                    if len(reg_we[prk]) >= MIN_REG_SHORT:
                        reg_we_stats[prk] = _fast_col_med_iqr(
                            np.asarray(list(reg_we[prk]), dtype=np.float64), EXH_FLOOR
                        )
                if pdwe is not None and np.sum(np.isfinite(pdwe[:31])) >= 8:
                    reg_dwe.setdefault(prk, deque(maxlen=200)).append(pdwe)
                    nd = len(reg_dwe[prk])
                    prev_nd = reg_dfpca_n.get(prk, 0)
                    if nd >= 35 and (prev_nd == 0 or (nd - prev_nd) >= 80 or (nd < 80 and nd - prev_nd >= 20)):
                        reg_dfpca_n[prk] = nd
                        reg_dfpca[prk] = _fit_curve_fpca(
                            np.asarray(list(reg_dwe[prk]), dtype=np.float64), n_comp=3, floor=EXH_FLOOR
                        )
                if caps["has_vacuum"] and np.sum(np.isfinite(pwva)) >= 8:
                    reg_wva.setdefault(prk, deque(maxlen=SHORT_REF_WIN)).append(pwva)
                    if len(reg_wva[prk]) >= MIN_REG_SHORT:
                        reg_wva_stats[prk] = _fast_col_med_iqr(
                            np.asarray(list(reg_wva[prk]), dtype=np.float64), VAC_FLOOR
                        )
                if np.any(np.isfinite(pz_sgn)):
                    reg_z_lw.setdefault(prk, deque(maxlen=200)).append(pz_sgn)
                    nl = len(reg_z_lw[prk])
                    prev_nl = reg_lw_n.get(prk, 0)
                    if nl >= 35 and (prev_nl == 0 or (nl - prev_nl) >= 80 or (nl < 80 and nl - prev_nl >= 20)):
                        reg_lw_n[prk] = nl
                        z_arr = np.asarray(list(reg_z_lw[prk]), dtype=np.float64)
                        acols = [j for j in range(n_f) if active[j] and int(np.sum(np.isfinite(z_arr[:, j]))) >= 25]
                        if len(acols) >= 3:
                            zs = z_arr[:, acols]
                            zs = np.where(np.isfinite(zs), np.clip(zs, -4.0, 4.0), 0.0)
                            lw = LedoitWolf(assume_centered=True).fit(zs)
                            reg_lw_mdl[prk] = {"cols": acols, "prec": lw.precision_}

            for j in range(n_f):
                if active[j] and np.isfinite(psf[j]):
                    feat_cal[j].append(float(psf[j]))
            for tk, tv in ptk_raw.items():
                if np.isfinite(tv):
                    track_cal[tk].append(float(tv))

    # --- Main strictly-causal streaming pass ---
    for c in range(n_c):
        _release(c)
        rk = str(regime_keys[c])
        x = X_clean_raw[c]
        we = W_exh[c]
        wva = W_vac_al[c]

        sf = np.full(n_f, np.nan, dtype=np.float64)
        z_sgn = np.full(n_f, np.nan, dtype=np.float64)

        # 1. Scalar clean features via causal L=4 ShortRef
        st_x = reg_x_stats.get(rk)
        if st_x is None:
            st_x = mach_x_stats
        if st_x is not None:
            med_x, sc_x = st_x
            for j, sp in enumerate(CLEAN_FEATS):
                if not active[j] or sp.already_detrended:
                    continue
                if np.isfinite(x[j]) and np.isfinite(med_x[j]) and np.isfinite(sc_x[j]) and sc_x[j] > 0.0:
                    zv = sp.leak_sign * (x[j] - med_x[j]) / sc_x[j]
                    z_sgn[j] = zv
                    sf[j] = max(0.0, zv)

        # 2. Module M1: ShortRef-detrended one-sided exhaust waveform engine
        dwe_c: np.ndarray | None = None
        st_we = reg_we_stats.get(rk)
        if st_we is None:
            st_we = mach_we_stats
        detr_rms30 = np.nan
        detr_peak20 = np.nan
        detr_fpca30 = np.nan
        if st_we is not None and np.sum(np.isfinite(we[:31])) >= 8:
            m_we, s_we = st_we
            dwe_c = we - m_we
            r_pos = np.where(np.isfinite(dwe_c) & np.isfinite(s_we), np.maximum(0.0, dwe_c / s_we), np.nan)
            r30 = r_pos[:31]
            r30_f = r30[np.isfinite(r30)]
            if r30_f.size >= 8:
                detr_rms30 = float(np.sqrt(np.mean(r30_f * r30_f)))
            r20 = r_pos[:21]
            r20_f = r20[np.isfinite(r20)]
            if r20_f.size >= 6:
                if is_high_freq_temp:
                    top3 = np.sort(r20_f)[-min(3, r20_f.size) :]
                    detr_peak20 = float(np.mean(top3))
                else:
                    detr_peak20 = float(np.max(r20_f))
            # Detrended one-sided FPCA SPE_+ on dwe_c
            dfpca_mdl = reg_dfpca.get(rk)
            if dfpca_mdl is not None:
                detr_fpca30 = _score_one_sided_fpca_spe(dwe_c, dfpca_mdl, t_end=31)

        sf[CLEAN_IDX["detr_exh30_rms"]] = detr_rms30
        sf[CLEAN_IDX["detr_exh20_peak"]] = detr_peak20
        z_sgn[CLEAN_IDX["detr_exh30_rms"]] = detr_rms30
        z_sgn[CLEAN_IDX["detr_exh20_peak"]] = detr_peak20
        route_scores["R2_M1_DetrExh_RMS"][c] = detr_rms30
        route_scores["R2_M1_DetrExh_Peak"][c] = detr_peak20
        route_scores["R2_M1_DetrExh_FPCA"][c] = detr_fpca30

        # 3. Module M2 (Track C): ShortRef-detrended vacuum-onset-aligned curve RMS
        detr_vac = np.nan
        if caps["has_vacuum"]:
            st_wv = reg_wva_stats.get(rk)
            if st_wv is None:
                st_wv = mach_wva_stats
            if st_wv is not None and np.sum(np.isfinite(wva)) >= 8:
                m_wv, s_wv = st_wv
                dv = wva - m_wv
                rv = np.where(np.isfinite(dv) & np.isfinite(s_wv), np.maximum(0.0, dv / s_wv), np.nan)
                rv_f = rv[np.isfinite(rv)]
                if rv_f.size >= 8:
                    detr_vac = float(np.sqrt(np.mean(rv_f * rv_f)))
            sf[CLEAN_IDX["detr_vac_rms"]] = detr_vac
            z_sgn[CLEAN_IDX["detr_vac_rms"]] = detr_vac

        S_feat[c] = sf

        # 4. Per-feature conformal p-values -> Per-track raw & uniform-calibrated p-values (zero dilution!)
        tk_raw: dict[str, float] = {}
        tk_pvals: list[float] = []
        trackb_only_val = np.nan
        for tk in active_tracks:
            feat_neglogs: list[float] = []
            for j in track_cols[tk]:
                if not np.isfinite(sf[j]):
                    continue
                pool = feat_cal[j]
                if len(pool) >= 40:
                    pv = float((1 + pool.count_ge(sf[j])) / (len(pool) + 1))
                    feat_neglogs.append(float(-np.log10(pv)))
            if feat_neglogs:
                t_val = float(max(feat_neglogs))
                tk_raw[tk] = t_val
                if tk == "TrackB_Exhaust":
                    trackb_only_val = t_val
                tpool = track_cal[tk]
                if len(tpool) >= 40:
                    tpv = float((1 + tpool.count_ge(t_val)) / (len(tpool) + 1))
                    track_pvals_out[tk][c] = tpv
                    tk_pvals.append(tpv)

        route_scores["R2_TrackB_DetrExh"][c] = trackb_only_val
        if tk_pvals:
            min_p = float(min(tk_pvals))
            route_scores["R2_M2_Clean_Tippett"][c] = float(-np.log10(min_p))
            sig_ps = [p for p in tk_pvals if p < 0.05]
            if sig_ps:
                route_scores["R2_M2_Clean_TruncFisher"][c] = float(-2.0 * np.sum(np.log(sig_ps)))
            else:
                route_scores["R2_M2_Clean_TruncFisher"][c] = float(-2.0 * np.log(max(min_p, 1e-6)))

        # 5. Clean pruned Ledoit-Wolf Q_+ (direct apples-to-apples upgrade of R01 U2_Multi_Qplus)
        lw_mdl = reg_lw_mdl.get(rk)
        if lw_mdl is not None:
            cols = lw_mdl["cols"]
            zv = np.array([sf[j] if np.isfinite(sf[j]) else 0.0 for j in cols], dtype=np.float64)
            if int(np.sum(np.isfinite(sf[cols]))) >= 3:
                quad = float(zv @ lw_mdl["prec"] @ zv)
                route_scores["R2_M2_Clean_Qplus"][c] = float(np.sqrt(max(0.0, quad) / float(len(cols))))

        pend.append((c, rk, x.copy(), we.copy(), None if dwe_c is None else dwe_c.copy(), wva.copy(), sf.copy(), z_sgn.copy(), tk_raw))

    # --- Causal AR(1) pre-whitened route streams ---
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
            phi_r = (
                estimate_ar1_phi(np.asarray(list(hist_s)), np.asarray(list(hist_adj)[1:], dtype=bool))
                if len(hist_s) >= 40
                else 0.0
            )
            same_prev = (
                c > 0
                and str(regime_keys[c]) == str(regime_keys[c - 1])
                and float(starts[c] - starts[c - 1]) <= DOWNTIME_RESET_S
            )
            if np.isfinite(sc_arr[c]):
                if same_prev and np.isfinite(sc_arr[c - 1]):
                    pw[c] = max(0.0, float(sc_arr[c] - phi_r * sc_arr[c - 1]))
                else:
                    pw[c] = float(sc_arr[c])
        route_scores_pw[rn] = pw

    return {
        "active": active,
        "active_tracks": active_tracks,
        "S_feat": S_feat,
        "track_pvals": track_pvals_out,
        "route_scores": route_scores,
        "route_scores_pw": route_scores_pw,
    }
