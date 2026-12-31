"""T02 Layer 1: Strictly Causal Dual-Scale Machine-Invariant Multi-Channel Residual Extractor.

Strictly isolated under experiments/t02_fleet_learning/; zero edits to src/, configs/,
frozen H0 snapshots, T01 locked artifacts, or data/raw/.

Anti-leakage guarantees:
1. NEVER uses total cycle duration (`dur`), `next_sec`, post-cycle downtime, or future labels.
2. Every feature at checkpoint `tau` uses strictly timestamps `<= t0 + tau` (and stops before
   next cycle start or pressure re-pressurization >= 2.0 bar after tau >= 15s).
3. Both LongRef (per-recipe rolling 300-cycle baseline with cadence-adaptive causal phase
   envelope) and ShortRef (last 5 admitted same-recipe cycles) update strictly AFTER cycle i
   is scored (zero current-cycle or future-cycle peeking).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B05_DIR = PROJECT_ROOT / "experiments" / "b05_cadence_adaptive"
if str(B05_DIR) not in sys.path:
    sys.path.insert(0, str(B05_DIR))

from core_b05 import (  # noqa: E402
    cadence_to_phase_tolerance_s,
    estimate_temp_cadence_s,
    _shift_envelope_max,
)

CHECKPOINTS: tuple[int, ...] = (10, 15, 20, 25, 30, 40, 50, 60)
MAX_TAU_S = 60
CLIFF_LOOKAHEAD_S = 10
TRACE_LEN = MAX_TAU_S + CLIFF_LOOKAHEAD_S + 1  # tau = 0..70 inclusive
PRE_CURVE_LEN = 30  # t0 - 30 .. t0 - 1 for MiniROCKET residual waveform

# Pre-exhaust & early-exhaust scalar channels tracked in LongRef and ShortRef
SCALAR_KEYS: tuple[str, ...] = (
    "t0_rel",
    "ramp_v_mean",
    "ramp_dur_s",
    "p2_p_mean",
    "p2_p_std",
    "p2_v_mean",
    "p2_v_std",
    "p2_t_med",
    "p2_t_slope",
    "p3_p_mean",
    "p3_v_mean",
    "p3_t_med",
    "pre_t_med",
    "p_at_15s",
    "p_drop_0_15",
    "v_post_0_15",
    "p2_sp_err",
)

SCALAR_SCALE_FLOORS: dict[str, float] = {
    "t0_rel": 5.0,
    "ramp_v_mean": 1.0,
    "ramp_dur_s": 3.0,
    "p2_p_mean": 0.10,
    "p2_p_std": 0.05,
    "p2_v_mean": 0.50,
    "p2_v_std": 0.25,
    "p2_t_med": 0.50,
    "p2_t_slope": 0.30,
    "p3_p_mean": 0.15,
    "p3_v_mean": 0.50,
    "p3_t_med": 0.50,
    "pre_t_med": 0.50,
    "p_at_15s": 0.08,
    "p_drop_0_15": 0.50,
    "v_post_0_15": 0.50,
    "p2_sp_err": 0.15,
}

# Explicit banned feature names (enforced in unit tests)
BANNED_FEATURE_NAMES: frozenset[str] = frozenset(
    {"dur", "total_dur", "next_sec", "gap", "cycle_idx", "start_sec", "machine", "barcode"}
)


def exhaust_baseline(temp: np.ndarray, t0: int) -> float:
    """Return the pre-exhaust temperature used for both rolling pools."""
    for seconds in (15, 60):
        segment = temp[max(0, t0 - seconds) : max(0, t0 - 4)]
        if np.any(np.isfinite(segment)):
            return float(np.nanmedian(segment))
    return np.nan


def admit_early_rise(rise: np.ndarray, max_rise_c: float = 15.0) -> bool:
    """Admit a completed cycle only for a measured rise below the limit at 0..29 s."""
    early = rise[:30]
    valid = early[np.isfinite(early)]
    return bool(valid.size and np.max(valid) < max_rise_c)


def extract_cycle_causal_raw(
    temp: np.ndarray,
    pressure: np.ndarray,
    valve: np.ndarray,
    starts: np.ndarray,
    anchor_sec: np.ndarray,
    *,
    setpoint: np.ndarray | None = None,
    next_cycle_pressure_bar: float = 2.0,
) -> dict[str, Any]:
    """Extract strictly causal raw cycle arrays (pre-exhaust scalars + post-exhaust curves).

    NEVER uses total cycle duration (`s_next - s0`) as a feature; `s_next` is used ONLY
    as the online barcode-change stopping boundary so post-exhaust reading never crosses
    into the next tire.
    """
    n = len(starts)
    L = len(temp)
    scalars = {k: np.full(n, np.nan, dtype=np.float64) for k in SCALAR_KEYS}
    pre_cool_drop = np.full(n, np.nan, dtype=np.float64)
    pre_t_slope60 = np.full(n, np.nan, dtype=np.float64)
    rise = np.full((n, TRACE_LEN), np.nan, dtype=np.float64)
    rise_valid = np.zeros((n, TRACE_LEN), dtype=bool)
    pre_rise = np.full((n, PRE_CURVE_LEN), np.nan, dtype=np.float64)
    p_post = np.full((n, MAX_TAU_S + 1), np.nan, dtype=np.float64)
    v_post = np.full((n, MAX_TAU_S + 1), np.nan, dtype=np.float64)
    eff_post_len = np.zeros(n, dtype=np.int64)
    has_sp = setpoint is not None

    for cid in range(n):
        a = anchor_sec[cid]
        if not np.isfinite(a):
            continue
        t0 = int(a)
        s0 = int(starts[cid])
        if t0 <= s0 + 30 or t0 < 15 or t0 >= L:
            continue
        s_next = int(starts[cid + 1]) if (cid + 1) < n else L
        avail_end = min(L, s_next)
        if avail_end <= t0:
            continue

        tb = exhaust_baseline(temp, t0)
        if not np.isfinite(tb):
            continue
        scalars["pre_t_med"][cid] = tb
        scalars["t0_rel"][cid] = float(t0 - s0)

        p60 = temp[max(0, t0 - 60) : max(0, t0 - 29)]
        if np.any(np.isfinite(p60)) and np.isfinite(temp[t0]):
            pre_cool_drop[cid] = float(np.nanmedian(p60) - float(temp[t0]))
        p45 = temp[max(0, t0 - 60) : max(0, t0 - 44)]
        if np.any(np.isfinite(p45)) and np.isfinite(temp[t0]):
            pre_t_slope60[cid] = float(temp[t0]) - float(np.nanmedian(p45))

        # Pre-exhaust curve t0-30..t0-1 relative to tb
        if t0 >= PRE_CURVE_LEN:
            pt = temp[t0 - PRE_CURVE_LEN : t0]
            pre_rise[cid] = np.where(np.isfinite(pt), pt - tb, np.nan)

        # Pre-exhaust multi-channel segments strictly in [s0, t0)
        p_pre = pressure[s0:t0]
        v_pre = valve[s0:t0]
        t_pre = temp[s0:t0]

        # P1 ramp-up (first 200s where 2 <= P <= 14 bar)
        ramp_hi = min(len(p_pre), 200)
        pr = p_pre[:ramp_hi]
        vr = v_pre[:ramp_hi]
        rm = np.isfinite(pr) & (pr >= 2.0) & (pr <= 14.0)
        if np.sum(rm) >= 5:
            scalars["ramp_dur_s"][cid] = float(np.sum(rm))
            vf = vr[rm]
            vf = vf[np.isfinite(vf)]
            if vf.size >= 5:
                scalars["ramp_v_mean"][cid] = float(np.mean(vf))

        # P2 high-pressure plateau (P >= 14 bar)
        hi_m = np.isfinite(p_pre) & (p_pre >= 14.0)
        if np.sum(hi_m) >= 20:
            hi_idx = np.flatnonzero(hi_m)
            scalars["p2_p_mean"][cid] = float(np.mean(p_pre[hi_idx]))
            scalars["p2_p_std"][cid] = float(np.std(p_pre[hi_idx]))
            vf = v_pre[hi_idx]
            vf = vf[np.isfinite(vf)]
            if vf.size >= 10:
                scalars["p2_v_mean"][cid] = float(np.mean(vf))
                scalars["p2_v_std"][cid] = float(np.std(vf))
            tf = t_pre[hi_idx]
            tf_ok = tf[np.isfinite(tf)]
            if tf_ok.size >= 10:
                scalars["p2_t_med"][cid] = float(np.median(tf_ok))
            if hi_idx.size >= 120:
                t_head = t_pre[hi_idx[:60]]
                t_tail = t_pre[hi_idx[-60:]]
                if np.any(np.isfinite(t_head)) and np.any(np.isfinite(t_tail)):
                    scalars["p2_t_slope"][cid] = float(np.nanmedian(t_tail) - np.nanmedian(t_head))
            if has_sp and setpoint is not None:
                sp_pre = setpoint[s0:t0]
                sp_hi = sp_pre[hi_idx]
                ok_sp = np.isfinite(sp_hi)
                if np.sum(ok_sp) >= 10:
                    scalars["p2_sp_err"][cid] = float(np.mean(sp_hi[ok_sp] - p_pre[hi_idx[ok_sp]]))

            # P3 mid-pressure hold strictly AFTER end of P2 high-pressure peak
            p2_end = int(hi_idx[-1])
            if p2_end + 10 < len(p_pre):
                p_aft = p_pre[p2_end:]
                v_aft = v_pre[p2_end:]
                t_aft = t_pre[p2_end:]
                mid_m = np.isfinite(p_aft) & (p_aft >= 6.0) & (p_aft < 14.0)
                if np.sum(mid_m) >= 10:
                    scalars["p3_p_mean"][cid] = float(np.mean(p_aft[mid_m]))
                    vm = v_aft[mid_m]
                    vm = vm[np.isfinite(vm)]
                    if vm.size >= 5:
                        scalars["p3_v_mean"][cid] = float(np.mean(vm))
                    tm = t_aft[mid_m]
                    tm = tm[np.isfinite(tm)]
                    if tm.size >= 5:
                        scalars["p3_t_med"][cid] = float(np.median(tm))

        # Post-exhaust causal window [t0, t0 + eff_k) stopping on repressurization >= 2.0 bar
        k_max = min(TRACE_LEN, avail_end - t0)
        p_seg_full = pressure[t0 : t0 + k_max]
        repress_tau = k_max
        for tau in range(15, k_max):
            pv = p_seg_full[tau]
            if np.isfinite(pv) and pv >= float(next_cycle_pressure_bar):
                repress_tau = tau
                break
        eff_k = min(k_max, repress_tau)
        eff_post_len[cid] = int(eff_k)
        if eff_k <= 0:
            continue

        t_seg = temp[t0 : t0 + eff_k]
        fin = np.isfinite(t_seg)
        rise[cid, :eff_k] = np.where(fin, t_seg - tb, np.nan)
        rise_valid[cid, :eff_k] = fin

        kp = min(MAX_TAU_S + 1, eff_k)
        p_post[cid, :kp] = pressure[t0 : t0 + kp]
        v_post[cid, :kp] = valve[t0 : t0 + kp]

        if kp > 15 and np.isfinite(p_post[cid, 15]):
            scalars["p_at_15s"][cid] = float(p_post[cid, 15])
            if np.isfinite(p_post[cid, 0]):
                scalars["p_drop_0_15"][cid] = float(p_post[cid, 0] - p_post[cid, 15])
        v15 = v_post[cid, : min(16, kp)]
        v15 = v15[np.isfinite(v15)]
        if v15.size >= 5:
            scalars["v_post_0_15"][cid] = float(np.mean(v15))

    return {
        "scalars": scalars,
        "pre_cool_drop": pre_cool_drop,
        "pre_t_slope60": pre_t_slope60,
        "rise": rise,
        "rise_valid": rise_valid,
        "pre_rise": pre_rise,
        "p_post": p_post,
        "v_post": v_post,
        "eff_post_len": eff_post_len,
    }


@dataclass
class _DualPool:
    long_max: int = 300
    short_max: int = 5
    rise_buf: deque[np.ndarray] = field(default_factory=deque)
    scalar_buf: deque[np.ndarray] = field(default_factory=deque)
    fpca_buf: deque[float] = field(default_factory=deque)
    post_len_buf: deque[int] = field(default_factory=deque)
    total_admitted: int = 0
    since_refresh: int = 0
    long_stats: dict[str, Any] | None = None

    def add(self, rise_vec: np.ndarray, sc_vec: np.ndarray, fpca_val: float, post_len: int) -> None:
        self.rise_buf.append(rise_vec.copy())
        self.scalar_buf.append(sc_vec.copy())
        self.fpca_buf.append(float(fpca_val))
        self.post_len_buf.append(int(post_len))
        if len(self.rise_buf) > self.long_max:
            self.rise_buf.popleft()
            self.scalar_buf.popleft()
            self.fpca_buf.popleft()
            self.post_len_buf.popleft()
        self.total_admitted += 1
        self.since_refresh += 1


def _summarize_long_pool(pool: _DualPool, *, min_col_n: int = 10) -> dict[str, Any] | None:
    if len(pool.rise_buf) < int(min_col_n):
        return None
    rmat = np.asarray(pool.rise_buf, dtype=np.float64)
    n_rows = rmat.shape[0]
    counts = np.sum(np.isfinite(rmat), axis=0)
    obs_frac = counts.astype(np.float64) / float(max(n_rows, 1))
    med = np.full(TRACE_LEN, np.nan, dtype=np.float64)
    q95 = np.full(TRACE_LEN, np.nan, dtype=np.float64)
    scale = np.full(TRACE_LEN, np.nan, dtype=np.float64)
    ok = counts >= int(min_col_n)
    if np.any(ok):
        sub = rmat[:, ok]
        if bool(np.all(np.isfinite(sub))):
            mv = np.median(sub, axis=0)
            qv = np.quantile(sub, 0.95, axis=0, method="linear")
        else:
            mv = np.nanmedian(sub, axis=0)
            qv = np.nanquantile(sub, 0.95, axis=0, method="linear")
        med[ok] = mv
        q95[ok] = qv
        scale[ok] = np.maximum(qv - mv, 0.50)

    smat = np.asarray(pool.scalar_buf, dtype=np.float64)  # (n, len(SCALAR_KEYS))
    s_med = np.full(len(SCALAR_KEYS), np.nan, dtype=np.float64)
    s_sc = np.full(len(SCALAR_KEYS), np.nan, dtype=np.float64)
    for j, k in enumerate(SCALAR_KEYS):
        col = smat[:, j]
        fin = col[np.isfinite(col)]
        if fin.size >= int(min_col_n):
            s_med[j] = float(np.median(fin))
            iqr = float(np.quantile(fin, 0.75) - np.quantile(fin, 0.25))
            s_sc[j] = max(iqr / 1.349, SCALAR_SCALE_FLOORS[k])

    fp = np.asarray(pool.fpca_buf, dtype=np.float64)
    fp = fp[np.isfinite(fp)]
    if fp.size >= int(min_col_n):
        fp_med = float(np.median(fp))
        fp_sc = max(float(np.quantile(fp, 0.95) - fp_med), 0.50)
    else:
        fp_med, fp_sc = 0.0, 1.0

    pl = np.asarray(pool.post_len_buf, dtype=np.float64)
    pl_p10 = float(np.quantile(pl, 0.10)) if pl.size > 0 else 0.0

    return {
        "n": int(n_rows),
        "med": med,
        "q95": q95,
        "scale": scale,
        "obs_frac": obs_frac,
        "s_med": s_med,
        "s_sc": s_sc,
        "fp_med": fp_med,
        "fp_sc": fp_sc,
        "post_len_p10": pl_p10,
    }


def _short_median(pool: _DualPool, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Robust median over the immediately preceding <=k admitted clean cycles."""
    m = len(pool.rise_buf)
    if m < 2:
        return np.full(TRACE_LEN, np.nan), np.full(len(SCALAR_KEYS), np.nan)
    tail_r = np.asarray(list(pool.rise_buf)[-k:], dtype=np.float64)
    tail_s = np.asarray(list(pool.scalar_buf)[-k:], dtype=np.float64)
    rm = np.full(tail_r.shape[1], np.nan)
    sm = np.full(tail_s.shape[1], np.nan)
    for tail, med in ((tail_r, rm), (tail_s, sm)):
        valid = np.isfinite(tail).any(axis=0)
        if valid.any():
            med[valid] = np.nanmedian(tail[:, valid], axis=0)
    return rm, sm


def _norm_recipe(recipe_id: Any) -> str:
    if recipe_id is None:
        return ""
    s = str(recipe_id).strip()
    if not s or s == "0" or s.upper() == "UNKNOWN" or s.lower() == "nan":
        return ""
    return s


def compute_quiet_horizon_s(
    q95_env: np.ndarray,
    q95_raw: np.ndarray,
    obs_frac: np.ndarray,
    post_len_p10: float,
    *,
    quiet_cap_c: float = 2.0,
    cliff_cap_c: float = 3.0,
    cliff_buf_s: int = CLIFF_LOOKAHEAD_S,
) -> int:
    """Continuous cliff-free quiet horizon T_quiet in [10, 60] seconds.

    Returns the largest tau in [10, min(60, post_len_p10-10)] where BOTH q95_env[tau] <= 2.0C
    AND q95_raw[tau + cliff_buf_s] <= 3.0C. On early-warming presses (CU215/CU109/CU119),
    T_quiet stays <= 15-20s; on quiet cold presses (CU107), T_quiet opens to 53-60s!
    """
    cap = min(MAX_TAU_S, max(10, int(math.floor(post_len_p10)) - 10))
    best = 10
    for tau in range(11, cap + 1):
        qv = q95_env[tau]
        look = tau + int(cliff_buf_s)
        cliff_ok = (
            look < len(q95_raw)
            and np.isfinite(q95_raw[look])
            and float(q95_raw[look]) <= float(cliff_cap_c)
        )
        if np.isfinite(qv) and float(qv) <= float(quiet_cap_c) and cliff_ok and float(obs_frac[tau]) >= 0.80:
            best = tau
        else:
            break
    return int(best)


def build_machine_causal_feature_table(
    *,
    machine: str,
    temp: np.ndarray,
    pressure: np.ndarray,
    valve: np.ndarray,
    starts: np.ndarray,
    days: np.ndarray,
    anchor_sec: np.ndarray,
    recipes: Sequence[Any],
    fpca_smat: np.ndarray,
    fpca_vmat: np.ndarray,
    fit_end_day: int,
    setpoint: np.ndarray | None = None,
    checkpoints: Sequence[int] = CHECKPOINTS,
    phase_shift_override_s: int | None = None,
    max_admit_rise_c: float = 15.0,
) -> dict[str, Any]:
    """Chronologically walk ALL cycles on one machine and build strictly causal features.

    Returns:
      - rows_dict: dict of numpy arrays (one row per valid (cycle_idx, checkpoint_tau))
      - feature_names: ordered list of strictly machine-invariant numeric feature names
      - residual_waveforms: (n_rows, PRE_CURVE_LEN + MAX_TAU_S + 1) standardized causal
        temperature residual curves (zero-masked strictly after checkpoint tau) for MiniROCKET
      - cycle_meta: per-cycle metadata (cadence_s, phase_shift_s, t_quiet_s)
    """
    n_c = len(starts)
    fit_end_sec = min(len(temp), int(fit_end_day) * 86400)
    cadence_s = estimate_temp_cadence_s(temp[:fit_end_sec])
    phase_shift_s = (
        int(phase_shift_override_s)
        if phase_shift_override_s is not None
        else cadence_to_phase_tolerance_s(cadence_s)
    )

    raw = extract_cycle_causal_raw(
        temp, pressure, valve, starts, anchor_sec, setpoint=setpoint
    )
    sc_mat_all = np.column_stack([raw["scalars"][k] for k in SCALAR_KEYS])  # (n_c, n_sc)

    m_pool = _DualPool()
    r_pools: dict[str, _DualPool] = {}
    prev_cycle_zloc: deque[float] = deque(maxlen=3)
    prev_cycle_exc: deque[float] = deque(maxlen=3)
    prev_cycle_fpca: deque[float] = deque(maxlen=3)

    feature_names = [
        # Checkpoint & regime context (machine-invariant)
        "tau_cp",
        "cadence_s",
        "t_quiet_s",
        "tau_minus_t_quiet",
        "bg_q95_at_tau",
        "bg_q95_at_29s",
        "bg_q95_look10",
        "bg_scale_at_tau",
        "is_recipe_mature",
        "log1p_n_recipe",
        # Exhaust temperature residual features up to checkpoint tau (strictly causal)
        "rise_max_upto_tau",
        "rise_at_tau",
        "rise_max_0_20",
        "rise_max_21_tau",
        "excess_max_q95env",
        "excess_at_q95env",
        "excess_max_0_20",
        "z_loc_max",
        "z_loc_at_tau",
        "z_loc_0_20",
        "z_loc_21_tau",
        "z_loc_mean_last5",
        "z_short_max",
        "z_short_at_tau",
        "temp_slope_last10s",
        "onset_tau_exc2c",
        "frac_tau_exc2c",
        "pre_cool_drop",
        "pre_t_slope60",
        # Unsupervised FPCA base features (XGBOD augmentation)
        "fpca_max_upto_tau",
        "fpca_at_tau",
        "fpca_z_long",
        "fpca_valid_flag",
        # Pre-exhaust & early-exhaust multi-channel dual-scale residuals
        "t0_rel_z_long",
        "t0_rel_z_short",
        "ramp_v_z_long",
        "ramp_v_z_short",
        "ramp_dur_z_short",
        "p2_p_z_short",
        "p2_v_z_long",
        "p2_v_z_short",
        "p2_t_z_long",
        "p2_t_z_short",
        "p2_t_slope_z_short",
        "p3_p_z_short",
        "p3_v_z_short",
        "p3_t_z_short",
        "pre_t_z_long",
        "pre_t_z_short",
        "p_at_15s_z_long",
        "p_at_15s_z_short",
        "p_drop_0_15_z_short",
        "v_post_0_15_z_short",
        "p2_sp_err_z_short",
        "has_setpoint",
        # Strictly past cross-tire escalation context (completed previous cycles only)
        "prev1_z_loc_max",
        "prev2_z_loc_max",
        "prev1_excess_max",
        "prev1_fpca_z",
    ]
    assert BANNED_FEATURE_NAMES.isdisjoint(set(feature_names))
    sc_idx = {k: j for j, k in enumerate(SCALAR_KEYS)}

    out_cids: list[int] = []
    out_cps: list[int] = []
    out_feats: list[np.ndarray] = []
    out_waves: list[np.ndarray] = []
    cycle_t_quiet = np.full(n_c, 20, dtype=np.int64)

    def _get_blended_profile(rk: str) -> dict[str, Any] | None:
        m_st = m_pool.long_stats
        if m_st is None and len(m_pool.rise_buf) >= 10:
            m_pool.long_stats = _summarize_long_pool(m_pool)
            m_st = m_pool.long_stats
        if m_st is None:
            return None

        r_pool = r_pools.get(rk) if rk else None
        r_st = r_pool.long_stats if r_pool is not None else None
        if r_pool is not None and r_st is None and len(r_pool.rise_buf) >= 10:
            r_pool.long_stats = _summarize_long_pool(r_pool)
            r_st = r_pool.long_stats
        n_r = int(r_pool.total_admitted) if r_pool is not None else 0

        if r_st is not None and n_r >= 25:
            w = 1.0 if n_r >= 100 else float(n_r - 15) / 85.0
            w = min(max(w, 0.0), 1.0)
            med_raw = np.where(np.isfinite(r_st["med"]), (1.0 - w) * m_st["med"] + w * r_st["med"], m_st["med"])
            q95_raw = np.where(np.isfinite(r_st["q95"]), (1.0 - w) * m_st["q95"] + w * r_st["q95"], m_st["q95"])
            sc_raw = np.where(np.isfinite(r_st["scale"]), (1.0 - w) * m_st["scale"] + w * r_st["scale"], m_st["scale"])
            s_med = np.where(np.isfinite(r_st["s_med"]), (1.0 - w) * m_st["s_med"] + w * r_st["s_med"], m_st["s_med"])
            s_sc = np.where(np.isfinite(r_st["s_sc"]), (1.0 - w) * m_st["s_sc"] + w * r_st["s_sc"], m_st["s_sc"])
            fp_med = (1.0 - w) * m_st["fp_med"] + w * r_st["fp_med"]
            fp_sc = (1.0 - w) * m_st["fp_sc"] + w * r_st["fp_sc"]
            obs_frac = r_st["obs_frac"]
            post_p10 = float(r_st["post_len_p10"])
        else:
            med_raw = m_st["med"]
            q95_raw = m_st["q95"]
            sc_raw = m_st["scale"]
            s_med = m_st["s_med"]
            s_sc = m_st["s_sc"]
            fp_med = m_st["fp_med"]
            fp_sc = m_st["fp_sc"]
            obs_frac = m_st["obs_frac"]
            post_p10 = float(m_st["post_len_p10"])

        med_env = _shift_envelope_max(med_raw, phase_shift_s, MAX_TAU_S + 1)
        q95_env = _shift_envelope_max(q95_raw, phase_shift_s, MAX_TAU_S + 1)
        sc_env = _shift_envelope_max(sc_raw, phase_shift_s, MAX_TAU_S + 1)
        sc_env = np.where(np.isfinite(sc_env), np.maximum(sc_env, 0.50), 0.50)

        t_quiet = compute_quiet_horizon_s(q95_env, q95_raw, obs_frac, post_p10)
        sh_pool = r_pool if (r_pool is not None and len(r_pool.rise_buf) >= 2) else m_pool
        sh_rise, sh_sc = _short_median(sh_pool, k=5)

        return {
            "med_env": med_env,
            "q95_env": q95_env,
            "q95_raw": q95_raw,
            "sc_env": sc_env,
            "s_med": s_med,
            "s_sc": s_sc,
            "fp_med": float(fp_med),
            "fp_sc": float(max(fp_sc, 0.50)),
            "t_quiet": int(t_quiet),
            "n_r": int(n_r),
            "sh_rise": sh_rise,
            "sh_sc": sh_sc,
        }

    for cid in range(n_c):
        rk = _norm_recipe(recipes[cid])
        eff_k = int(raw["eff_post_len"][cid])
        r_vec = raw["rise"][cid]
        v_vec = raw["rise_valid"][cid]
        sc_vec = sc_mat_all[cid]
        fp_row = fpca_smat[cid]
        fp_val = fpca_vmat[cid]
        fp_fin_all = fp_row[fp_val & np.isfinite(fp_row)]
        fp_cycle_max = float(np.max(fp_fin_all)) if fp_fin_all.size > 0 else float("nan")

        prof = _get_blended_profile(rk)
        cyc_best_zloc = 0.0
        cyc_best_exc = 0.0
        cyc_fpca_z = 0.0

        if prof is not None and eff_k > 0 and np.any(v_vec[: min(eff_k, MAX_TAU_S + 1)]):
            t_q = int(prof["t_quiet"])
            cycle_t_quiet[cid] = t_q
            med_env = prof["med_env"]
            q95_env = prof["q95_env"]
            q95_raw = prof["q95_raw"]
            sc_env = prof["sc_env"]
            s_med = prof["s_med"]
            s_sc = prof["s_sc"]
            sh_rise = prof["sh_rise"]
            sh_sc = prof["sh_sc"]
            n_r = int(prof["n_r"])
            fp_med = float(prof["fp_med"])
            fp_sc = float(prof["fp_sc"])

            # Precompute full 0..60s residual curves for this cycle (sliced strictly <= cp below!)
            k_lim = min(MAX_TAU_S + 1, eff_k)
            r_sub = r_vec[:k_lim]
            v_sub = v_vec[:k_lim] & np.isfinite(r_sub)
            exc_curve = np.where(v_sub & np.isfinite(q95_env[:k_lim]), r_sub - np.maximum(0.0, q95_env[:k_lim]), np.nan)
            z_loc_curve = np.where(v_sub & np.isfinite(med_env[:k_lim]), np.maximum(0.0, r_sub - med_env[:k_lim]) / sc_env[:k_lim], np.nan)
            z_sh_curve = np.where(v_sub & np.isfinite(sh_rise[:k_lim]), (r_sub - sh_rise[:k_lim]) / sc_env[:k_lim], np.nan)

            # Pre-exhaust & early-exhaust standardized scalars
            def _z_long(name: str) -> float:
                j = sc_idx[name]
                val, m0, s0 = sc_vec[j], s_med[j], s_sc[j]
                return float((val - m0) / s0) if (np.isfinite(val) and np.isfinite(m0) and np.isfinite(s0) and s0 > 0) else np.nan

            def _z_short(name: str) -> float:
                j = sc_idx[name]
                val, m0, s0 = sc_vec[j], sh_sc[j], s_sc[j]
                sc_eff = s0 if (np.isfinite(s0) and s0 > 0) else SCALAR_SCALE_FLOORS[name]
                return float((val - m0) / sc_eff) if (np.isfinite(val) and np.isfinite(m0)) else np.nan

            t0_zl, t0_zs = _z_long("t0_rel"), _z_short("t0_rel")
            rv_zl, rv_zs = _z_long("ramp_v_mean"), _z_short("ramp_v_mean")
            rd_zs = _z_short("ramp_dur_s")
            p2p_zs = _z_short("p2_p_mean")
            p2v_zl, p2v_zs = _z_long("p2_v_mean"), _z_short("p2_v_mean")
            p2t_zl, p2t_zs = _z_long("p2_t_med"), _z_short("p2_t_med")
            p2ts_zs = _z_short("p2_t_slope")
            p3p_zs, p3v_zs, p3t_zs = _z_short("p3_p_mean"), _z_short("p3_v_mean"), _z_short("p3_t_med")
            pret_zl, pret_zs = _z_long("pre_t_med"), _z_short("pre_t_med")
            p15_zl_raw, p15_zs_raw = _z_long("p_at_15s"), _z_short("p_at_15s")
            pd15_zs_raw = _z_short("p_drop_0_15")
            v15_zs_raw = _z_short("v_post_0_15")
            sp_zs = _z_short("p2_sp_err")
            has_sp_flag = 1.0 if np.isfinite(sc_vec[sc_idx["p2_sp_err"]]) else 0.0

            p1_z = float(prev_cycle_zloc[-1]) if len(prev_cycle_zloc) >= 1 else 0.0
            p2_z = float(prev_cycle_zloc[-2]) if len(prev_cycle_zloc) >= 2 else 0.0
            p1_e = float(prev_cycle_exc[-1]) if len(prev_cycle_exc) >= 1 else 0.0
            p1_f = float(prev_cycle_fpca[-1]) if len(prev_cycle_fpca) >= 1 else 0.0

            # Pre-exhaust standardized curve (-30..-1)
            pre_std = np.where(np.isfinite(raw["pre_rise"][cid]), raw["pre_rise"][cid] / 1.0, 0.0)
            pre_std = np.clip(pre_std, -10.0, 30.0)

            for cp in checkpoints:
                cp_i = int(cp)
                if cp_i >= eff_k:
                    # Strictly stop: cannot score checkpoints past next cycle or repressurization
                    continue
                sl = slice(0, cp_i + 1)
                r_cp = r_sub[sl]
                v_cp = v_sub[sl]
                if not np.any(v_cp):
                    continue

                e_cp = exc_curve[sl]
                z_cp = z_loc_curve[sl]
                zs_cp = z_sh_curve[sl]

                rise_max_cp = float(np.nanmax(r_cp))
                rise_at_cp = float(r_cp[-1]) if np.isfinite(r_cp[-1]) else float(r_cp[v_cp][-1])
                r0_20_sub = r_cp[: min(21, len(r_cp))]
                rise_max_0_20 = float(np.nanmax(r0_20_sub)) if np.any(np.isfinite(r0_20_sub)) else np.nan
                rise_max_21 = float(np.nanmax(r_cp[21:])) if (len(r_cp) > 21 and np.any(np.isfinite(r_cp[21:]))) else 0.0

                e_fin = e_cp[np.isfinite(e_cp)]
                exc_max = float(np.max(e_fin)) if e_fin.size else np.nan
                exc_at = float(e_cp[-1]) if np.isfinite(e_cp[-1]) else (float(e_fin[-1]) if e_fin.size else np.nan)
                e0_20 = e_cp[: min(21, len(e_cp))]
                exc_0_20 = float(np.nanmax(e0_20)) if np.any(np.isfinite(e0_20)) else np.nan

                z_fin = z_cp[np.isfinite(z_cp)]
                z_max = float(np.max(z_fin)) if z_fin.size else np.nan
                z_at = float(z_cp[-1]) if np.isfinite(z_cp[-1]) else (float(z_fin[-1]) if z_fin.size else np.nan)
                z0_20 = z_cp[: min(21, len(z_cp))]
                z_0_20 = float(np.nanmax(z0_20)) if np.any(np.isfinite(z0_20)) else np.nan
                z_21 = float(np.nanmax(z_cp[21:])) if (len(z_cp) > 21 and np.any(np.isfinite(z_cp[21:]))) else 0.0
                z_last5 = float(np.nanmean(z_cp[max(0, cp_i - 4) : cp_i + 1])) if np.any(np.isfinite(z_cp[max(0, cp_i - 4) : cp_i + 1])) else np.nan

                zs_fin = zs_cp[np.isfinite(zs_cp)]
                z_sh_max = float(np.max(zs_fin)) if zs_fin.size else np.nan
                z_sh_at = float(zs_cp[-1]) if np.isfinite(zs_cp[-1]) else (float(zs_fin[-1]) if zs_fin.size else np.nan)

                # Slope over last 10s strictly causal
                t_lo = max(0, cp_i - 10)
                r_lo_seg = r_cp[t_lo : min(t_lo + 3, len(r_cp))]
                slope10 = (
                    (rise_at_cp - float(np.nanmedian(r_lo_seg))) / max(float(cp_i - t_lo), 1.0)
                    if np.any(np.isfinite(r_lo_seg))
                    else np.nan
                )

                # Onset & fraction above +2.0C excess
                exc_hits = np.flatnonzero(np.isfinite(e_cp) & (e_cp >= 2.0))
                onset_exc2 = float(exc_hits[0]) if exc_hits.size > 0 else 99.0
                frac_exc2 = float(exc_hits.size) / float(max(int(np.sum(np.isfinite(e_cp))), 1))

                # Strictly causal FPCA slice up to min(cp_i, 29)
                fp_hi = min(cp_i + 1, len(fp_row))
                fp_sl_v = fp_val[:fp_hi] & np.isfinite(fp_row[:fp_hi])
                if np.any(fp_sl_v):
                    fp_max_cp = float(np.max(fp_row[:fp_hi][fp_sl_v]))
                    fp_at_cp = float(fp_row[fp_hi - 1]) if fp_sl_v[-1] else float(fp_row[:fp_hi][fp_sl_v][-1])
                    fp_z_cp = (fp_max_cp - fp_med) / fp_sc
                    fp_ok = 1.0
                else:
                    fp_max_cp, fp_at_cp, fp_z_cp, fp_ok = np.nan, np.nan, np.nan, 0.0

                # Post-15s pressure/valve features ONLY visible once cp >= 15 (strictly causal!)
                p15_zl = p15_zl_raw if cp_i >= 15 else np.nan
                p15_zs = p15_zs_raw if cp_i >= 15 else np.nan
                pd15_zs = pd15_zs_raw if cp_i >= 15 else np.nan
                v15_zs = v15_zs_raw if cp_i >= 15 else np.nan

                bg_q95_cp = float(q95_env[cp_i]) if np.isfinite(q95_env[cp_i]) else np.nan
                bg_q95_29 = float(q95_env[29]) if np.isfinite(q95_env[29]) else np.nan
                look_i = min(TRACE_LEN - 1, cp_i + CLIFF_LOOKAHEAD_S)
                bg_q95_lk = float(q95_raw[look_i]) if np.isfinite(q95_raw[look_i]) else np.nan
                bg_sc_cp = float(sc_env[cp_i]) if np.isfinite(sc_env[cp_i]) else 0.50

                feat_vec = np.array(
                    [
                        float(cp_i),
                        float(cadence_s),
                        float(t_q),
                        float(cp_i - t_q),
                        bg_q95_cp,
                        bg_q95_29,
                        bg_q95_lk,
                        bg_sc_cp,
                        1.0 if n_r >= 100 else 0.0,
                        math.log1p(float(n_r)),
                        rise_max_cp,
                        rise_at_cp,
                        rise_max_0_20,
                        rise_max_21,
                        exc_max,
                        exc_at,
                        exc_0_20,
                        z_max,
                        z_at,
                        z_0_20,
                        z_21,
                        z_last5,
                        z_sh_max,
                        z_sh_at,
                        slope10,
                        onset_exc2,
                        frac_exc2,
                        float(raw["pre_cool_drop"][cid]),
                        float(raw["pre_t_slope60"][cid]),
                        fp_max_cp,
                        fp_at_cp,
                        fp_z_cp,
                        fp_ok,
                        t0_zl,
                        t0_zs,
                        rv_zl,
                        rv_zs,
                        rd_zs,
                        p2p_zs,
                        p2v_zl,
                        p2v_zs,
                        p2t_zl,
                        p2t_zs,
                        p2ts_zs,
                        p3p_zs,
                        p3v_zs,
                        p3t_zs,
                        pret_zl,
                        pret_zs,
                        p15_zl,
                        p15_zs,
                        pd15_zs,
                        v15_zs,
                        sp_zs,
                        has_sp_flag,
                        p1_z,
                        p2_z,
                        p1_e,
                        p1_f,
                    ],
                    dtype=np.float32,
                )
                assert len(feat_vec) == len(feature_names)
                out_cids.append(cid)
                out_cps.append(cp_i)
                out_feats.append(feat_vec)

                # Strictly causal residual waveform (tau <= cp_i filled, tau > cp_i zero-masked)
                wave = np.zeros(PRE_CURVE_LEN + MAX_TAU_S + 1, dtype=np.float32)
                wave[:PRE_CURVE_LEN] = pre_std.astype(np.float32)
                w_post = np.where(np.isfinite(z_cp), np.clip(z_cp, -5.0, 30.0), 0.0)
                wave[PRE_CURVE_LEN : PRE_CURVE_LEN + cp_i + 1] = w_post.astype(np.float32)
                out_waves.append(wave)

                if np.isfinite(z_max):
                    cyc_best_zloc = max(cyc_best_zloc, z_max)
                if np.isfinite(exc_max):
                    cyc_best_exc = max(cyc_best_exc, exc_max)
                if np.isfinite(fp_z_cp):
                    cyc_fpca_z = max(cyc_fpca_z, fp_z_cp)

        # Strictly causal post-cycle update (ZERO future label peeking!)
        prev_cycle_zloc.append(cyc_best_zloc)
        prev_cycle_exc.append(cyc_best_exc)
        prev_cycle_fpca.append(cyc_fpca_z)

        admit = eff_k >= 15 and admit_early_rise(r_vec, max_admit_rise_c)
        if admit:
            m_pool.add(r_vec, sc_vec, fp_cycle_max, eff_k)
            step_m = 10 if m_pool.total_admitted <= 100 else 25
            if m_pool.since_refresh >= step_m or m_pool.long_stats is None:
                m_pool.long_stats = _summarize_long_pool(m_pool)
                m_pool.since_refresh = 0
            if rk:
                rp = r_pools.get(rk)
                if rp is None:
                    rp = _DualPool()
                    r_pools[rk] = rp
                rp.add(r_vec, sc_vec, fp_cycle_max, eff_k)
                step_r = 10 if rp.total_admitted <= 100 else 25
                if rp.since_refresh >= step_r or rp.long_stats is None:
                    rp.long_stats = _summarize_long_pool(rp)
                    rp.since_refresh = 0

    X = np.vstack(out_feats) if out_feats else np.empty((0, len(feature_names)), dtype=np.float32)
    W = np.vstack(out_waves) if out_waves else np.empty((0, PRE_CURVE_LEN + MAX_TAU_S + 1), dtype=np.float32)
    return {
        "cycle_idx": np.asarray(out_cids, dtype=np.int64),
        "checkpoint_s": np.asarray(out_cps, dtype=np.int32),
        "X": X,
        "W": W,
        "feature_names": feature_names,
        "cadence_s": float(cadence_s),
        "phase_shift_s": int(phase_shift_s),
        "cycle_t_quiet": cycle_t_quiet,
    }
