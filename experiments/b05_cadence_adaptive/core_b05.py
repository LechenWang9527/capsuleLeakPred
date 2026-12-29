"""B05 Cadence-Aware & Thermal-Type Adaptive Monitoring Core Modules.

Strictly isolated under experiments/b05_cadence_adaptive/; zero edits to src/, configs/,
frozen H0 snapshots, or B03/B04 locked artifacts.

Core causal mechanisms:
  M0: Fix B03-R2 delayed-refit shadow/calibration overlap (enforce cal_hi <= sh_lo).
  M1: Trigger-time aligned excess-rise physical guard:
      requires BOTH rise(tau) >= abs_floor_c AND rise(tau) - q95_bg(r, tau) >= excess_floor_c,
      evaluated strictly causally at scoring time tau (zero post-hoc peeking).
  M2: Auto-discovered per-machine / per-recipe quiet effective window T_eff(m, r) in [29, 60s],
      extending past 29s ONLY when causal background q95 <= quiet_q95_cap_c and historical
      P10 post-exhaust duration leaves >= post_safety_margin_s headroom.
  M3: Lightweight 1D per-recipe locally-adaptive functional deviation score Z_loc(tau)
      (inspired by locally adaptive conformal functional bands) fused with shared early FPCA
      via a single unified whole-cycle score calibrated once at alpha=0.005.
  M4: Cadence-adaptive causal phase-tolerance envelope: estimates effective temperature refresh
      cadence Delta_t_hat from Fit history (10s legacy presses -> delta_phi=5s; 1s presses ->
      delta_phi=1s) and shifts ONLY past reference templates forward by [0, delta_phi],
      never peeking at future timestamps of the current test cycle.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


MAX_EXT_TAU_S = 60
MAX_PHASE_SHIFT_S = 5
CLIFF_BUFFER_S = 10
TEMPLATE_LEN = MAX_EXT_TAU_S + max(MAX_PHASE_SHIFT_S, CLIFF_BUFFER_S) + 1  # tau = 0..70 inclusive


# ---------------------------------------------------------------------------
# M0: Strict Non-Overlapping Refit / Calibration / Shadow Window Partition
# ---------------------------------------------------------------------------


def compute_refit_day_windows(
    qc_cutoff: int,
    *,
    w_train_days: int = 14,
    cal_pool_days: int = 7,
    shadow_days: int = 2,
    min_fit_days: int = 4,
    min_cal_days: int = 3,
    min_cal_cycles: int = 240,
    clean_day_counts: Mapping[int, int] | None = None,
) -> dict[str, int] | None:
    """Compute strictly disjoint [fit_lo, fit_hi), [cal_lo, cal_hi), [sh_lo, sh_hi) day bounds.

    Invariant guaranteed whenever not None:
        0 <= fit_lo < fit_hi <= cal_lo < cal_hi <= sh_lo < sh_hi <= qc_cutoff
    Fixes B03-R2 defect where 10 <= qc_cutoff < 15 placed shadow inside calibration.
    """
    q = int(qc_cutoff)
    sh_days = max(1, int(shadow_days))
    sh_hi = q
    sh_lo = sh_hi - sh_days
    cal_hi = sh_lo
    min_needed = int(min_fit_days) + int(min_cal_days) + sh_days
    if q < min_needed or cal_hi <= int(min_fit_days):
        return None

    cal_lo = max(int(min_fit_days), cal_hi - int(cal_pool_days))
    if clean_day_counts is not None:
        def _sum_days(lo: int, hi: int) -> int:
            return sum(int(clean_day_counts.get(d, 0)) for d in range(lo, hi))

        while cal_lo > int(min_fit_days) and _sum_days(cal_lo, cal_hi) < int(min_cal_cycles):
            cal_lo -= 1

    if (cal_hi - cal_lo) < int(min_cal_days):
        return None

    fit_hi = cal_lo
    fit_lo = max(0, fit_hi - int(w_train_days))
    if (fit_hi - fit_lo) < int(min_fit_days):
        return None

    assert 0 <= fit_lo < fit_hi <= cal_lo < cal_hi <= sh_lo < sh_hi <= q
    return {
        "fit_lo": int(fit_lo),
        "fit_hi": int(fit_hi),
        "cal_lo": int(cal_lo),
        "cal_hi": int(cal_hi),
        "sh_lo": int(sh_lo),
        "sh_hi": int(sh_hi),
    }


# ---------------------------------------------------------------------------
# M4 Helper: Automatic Temperature Refresh Cadence & Phase Tolerance Estimator
# ---------------------------------------------------------------------------


def estimate_temp_cadence_s(
    temp_fit_series: np.ndarray,
    *,
    min_change_c: float = 1e-4,
    max_gap_s: int = 30,
    min_gaps: int = 20,
    default_cadence_s: float = 10.0,
) -> float:
    """Estimate effective temperature sensor refresh step (seconds) from Fit history.

    Uses the 25th percentile of consecutive non-trivial change intervals in [1, max_gap_s]:
    - 10s-polled presses (even with occasional 20s/30s flat plateaus) -> ~10.0s
    - 1s-polled presses (e.g. CUG02 / PT100 or upgraded links) -> ~1.0s
    """
    arr = np.asarray(temp_fit_series, dtype=np.float64)
    if arr.size < 3:
        return float(default_cadence_s)
    fin = np.isfinite(arr)
    valid_pair = fin[:-1] & fin[1:]
    diffs = np.abs(arr[1:] - arr[:-1])
    chg_idx = np.flatnonzero(valid_pair & (diffs > float(min_change_c))) + 1
    if chg_idx.size < 2:
        return float(default_cadence_s)
    gaps = np.diff(chg_idx)
    gaps = gaps[(gaps >= 1) & (gaps <= int(max_gap_s))]
    if gaps.size < int(min_gaps):
        return float(default_cadence_s)
    return float(np.quantile(gaps, 0.25))


def cadence_to_phase_tolerance_s(cadence_s: float, *, max_shift_s: int = MAX_PHASE_SHIFT_S) -> int:
    """Map observed refresh cadence (s) to causal reference-envelope right-shift tolerance (s).

    10s cadence -> 5s (half scan period); 1s cadence -> 1s (anchor quantization jitter).
    """
    if not math.isfinite(float(cadence_s)) or float(cadence_s) <= 0.0:
        return int(max_shift_s)
    half = int(round(0.5 * float(cadence_s)))
    return int(min(max(half, 1), int(max_shift_s)))


# ---------------------------------------------------------------------------
# Causal Extended Post-Exhaust Trace Extractor (tau = 0..65s)
# ---------------------------------------------------------------------------


def extract_extended_p4a_traces(
    temp: np.ndarray,
    pressure: np.ndarray,
    starts: np.ndarray,
    anchor_sec: np.ndarray,
    cids: np.ndarray,
    *,
    template_len: int = TEMPLATE_LEN,
    next_cycle_pressure_bar: float = 2.0,
) -> dict[str, np.ndarray]:
    """Extract strictly causal post-exhaust temperature rise curves & pre-drop features.

    For cycle i anchored at t0:
    - Baseline T_base = median(T[t0-15 : t0-4]), falling back to T[t0-60 : t0-4] if empty.
    - Pre-exhaust cooling drop = median(T[t0-60 : t0-29]) - T[t0].
    - Valid mask at tau requires:
        1) t = t0 + tau < next_cycle_start (online: same barcode)
        2) t < len(temp) and temp[t] is finite
        3) pressure has not re-pressurized above next_cycle_pressure_bar after tau >= 15s
           (strictly causal guard against entering next curing cycle even if barcode stalls).
    """
    n = len(cids)
    L = len(temp)
    n_all = len(starts)
    rise = np.full((n, template_len), np.nan, dtype=np.float64)
    valid = np.zeros((n, template_len), dtype=bool)
    predrop = np.full(n, np.nan, dtype=np.float64)
    post_len = np.zeros(n, dtype=np.int64)
    t_base = np.full(n, np.nan, dtype=np.float64)

    for idx in range(n):
        a = anchor_sec[idx]
        if not np.isfinite(a):
            continue
        t0 = int(a)
        if t0 < 15 or t0 >= L:
            continue
        cid = int(cids[idx])
        s_next = int(starts[cid + 1]) if (cid + 1) < n_all else L
        avail_end = min(L, s_next)
        if avail_end <= t0:
            continue
        post_len[idx] = int(avail_end - t0)

        b_seg = temp[max(0, t0 - 15) : max(0, t0 - 4)]
        if not np.any(np.isfinite(b_seg)):
            b_seg = temp[max(0, t0 - 60) : max(0, t0 - 4)]
        if not np.any(np.isfinite(b_seg)):
            continue
        tb = float(np.nanmedian(b_seg))
        t_base[idx] = tb

        p60 = temp[max(0, t0 - 60) : max(0, t0 - 29)]
        if np.any(np.isfinite(p60)) and np.isfinite(temp[t0]):
            predrop[idx] = float(np.nanmedian(p60) - float(temp[t0]))

        # Find causal end of depressurized exhaust phase (stop if pressure climbs back up)
        k_max = min(template_len, avail_end - t0)
        repress_tau = k_max
        p_seg = pressure[t0 : t0 + k_max]
        for tau in range(15, k_max):
            pv = p_seg[tau]
            if np.isfinite(pv) and pv >= float(next_cycle_pressure_bar):
                repress_tau = tau
                break
        eff_k = min(k_max, repress_tau)
        if eff_k <= 0:
            continue
        t_seg = temp[t0 : t0 + eff_k]
        fin = np.isfinite(t_seg)
        rise[idx, :eff_k] = np.where(fin, t_seg - tb, np.nan)
        valid[idx, :eff_k] = fin

    return {
        "rise": rise,
        "valid": valid,
        "predrop": predrop,
        "post_len": post_len,
        "t_base": t_base,
    }


# ---------------------------------------------------------------------------
# M1 / M2 / M3 / M4: Causal Per-Recipe Thermal Profile & Local Scorer
# ---------------------------------------------------------------------------


def _shift_envelope_max(vec: np.ndarray, shift_s: int, out_len: int) -> np.ndarray:
    """Compute causal forward-template envelope max_{u in [0, shift_s]} vec[tau + u].

    Strictly operates on PAST historical reference statistics, never current test cycle data.
    """
    arr = np.asarray(vec, dtype=np.float64)
    sh = max(0, int(shift_s))
    n = len(arr)
    if sh == 0:
        out = np.full(out_len, np.nan, dtype=np.float64)
        k = min(n, out_len)
        out[:k] = arr[:k]
        return out
    pad_len = max(n, out_len + sh)
    padded = np.full(pad_len, np.nan, dtype=np.float64)
    padded[:n] = arr
    windows = np.lib.stride_tricks.sliding_window_view(padded, sh + 1)[:out_len]
    all_nan = ~np.any(np.isfinite(windows), axis=1)
    safe = np.where(np.isfinite(windows), windows, -np.inf)
    out = np.max(safe, axis=1)
    out[all_nan] = np.nan
    return out


def _compute_pool_stats(
    traces: Sequence[np.ndarray],
    post_lens: Sequence[int],
    *,
    template_len: int = TEMPLATE_LEN,
    min_col_n: int = 10,
    scale_floor_c: float = 0.50,
) -> dict[str, Any] | None:
    if len(traces) < int(min_col_n):
        return None
    mat = np.asarray(traces, dtype=np.float64)  # (n, template_len)
    n_rows = mat.shape[0]
    fin = np.isfinite(mat)
    counts = np.sum(fin, axis=0)
    obs_frac = counts.astype(np.float64) / float(max(n_rows, 1))
    med = np.full(template_len, np.nan, dtype=np.float64)
    q95 = np.full(template_len, np.nan, dtype=np.float64)
    scale = np.full(template_len, np.nan, dtype=np.float64)

    ok_cols = counts >= int(min_col_n)
    if np.any(ok_cols):
        sub = mat[:, ok_cols]
        # Vectorized median and 0.95 quantile across valid columns
        if bool(np.all(np.isfinite(sub))):
            m_vals = np.median(sub, axis=0)
            q_vals = np.quantile(sub, 0.95, axis=0, method="linear")
        else:
            m_vals = np.nanmedian(sub, axis=0)
            q_vals = np.nanquantile(sub, 0.95, axis=0, method="linear")
        med[ok_cols] = m_vals
        q95[ok_cols] = q_vals
        scale[ok_cols] = np.maximum(q_vals - m_vals, float(scale_floor_c))

    pl = np.asarray(post_lens, dtype=np.float64)
    pl_p10 = float(np.quantile(pl, 0.10)) if pl.size > 0 else 0.0
    return {
        "n": int(n_rows),
        "med": med,
        "q95": q95,
        "scale": scale,
        "obs_frac": obs_frac,
        "post_len_p10": pl_p10,
    }


@dataclass
class _RecipePool:
    max_len: int
    traces: deque[np.ndarray] = field(default_factory=deque)
    post_lens: deque[int] = field(default_factory=deque)
    total_admitted: int = 0
    dirty: bool = True
    cached_stats: dict[str, Any] | None = None

    def add(self, trace: np.ndarray, post_len: int) -> None:
        self.traces.append(np.asarray(trace, dtype=np.float64).copy())
        self.post_lens.append(int(post_len))
        if len(self.traces) > self.max_len:
            self.traces.popleft()
            self.post_lens.popleft()
        self.total_admitted += 1
        self.dirty = True


@dataclass(frozen=True)
class B05Config:
    """Explicit configuration for single-factor ablation arms in B05."""

    enable_aligned_guard: bool = False
    enable_adaptive_window: bool = False
    enable_local_profile: bool = False
    enable_phase_tolerance: bool = False
    cool_guard: bool = True
    abs_rise_floor_c: float = 2.5
    excess_rise_floor_c: float = 2.0
    base_max_tau_s: int = 29
    ext_max_tau_s: int = MAX_EXT_TAU_S
    quiet_q95_cap_c: float = 2.0
    cliff_buffer_s: int = CLIFF_BUFFER_S
    cliff_q95_cap_c: float = 3.0
    post_safety_margin_s: int = 10
    min_quiet_obs_frac: float = 0.80
    scale_floor_c: float = 0.50
    pool_window_n: int = 300
    profile_min_n: int = 25
    profile_full_trust_n: int = 100
    local_ready_n: int = 50
    local_score_weight: float = 1.0
    refresh_every_n: int = 10
    steady_refresh_every_n: int = 25
    max_admit_rise_c: float = 15.0  # Exclude huge extreme spikes from normal thermal profile
    phase_shift_override_s: int | None = None  # None = auto from Fit cadence


class CausalThermalProfileTracker:
    """Strictly causal per-machine and per-recipe thermal background & window estimator.

    All queries at cycle i see ONLY strictly past admitted clean reference cycles (0..i-1).
    """

    def __init__(self, cfg: B05Config, *, phase_shift_s: int = 0) -> None:
        self.cfg = cfg
        self.phase_shift_s = int(phase_shift_s) if cfg.enable_phase_tolerance else 0
        self.machine_pool = _RecipePool(max_len=int(cfg.pool_window_n))
        self.recipe_pools: dict[str, _RecipePool] = {}
        self._updates_since_recompute: dict[str, int] = {}
        self._profile_cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _norm_recipe(recipe_id: str | int | None) -> str:
        if recipe_id is None:
            return ""
        s = str(recipe_id).strip()
        if not s or s == "0" or s.upper() == "UNKNOWN" or s.lower() == "nan":
            return ""
        return s

    def seed_from_fit(
        self,
        fit_rise: np.ndarray,
        fit_post_len: np.ndarray,
        fit_recipes: Sequence[str | int | None] | None = None,
    ) -> None:
        n = len(fit_rise)
        for i in range(n):
            rec = None if fit_recipes is None else fit_recipes[i]
            self.admit_clean_cycle(fit_rise[i], int(fit_post_len[i]), rec, force_refresh=False)
        self._force_refresh_all()

    def _force_refresh_all(self) -> None:
        self.machine_pool.cached_stats = _compute_pool_stats(
            self.machine_pool.traces,
            self.machine_pool.post_lens,
            scale_floor_c=self.cfg.scale_floor_c,
        )
        self.machine_pool.dirty = False
        for rk, pool in self.recipe_pools.items():
            pool.cached_stats = _compute_pool_stats(
                pool.traces,
                pool.post_lens,
                scale_floor_c=self.cfg.scale_floor_c,
            )
            pool.dirty = False
            self._updates_since_recompute[rk] = 0
        self._profile_cache.clear()

    def admit_clean_cycle(
        self,
        rise_vec: np.ndarray,
        post_len: int,
        recipe_id: str | int | None,
        *,
        force_refresh: bool = False,
    ) -> None:
        arr = np.asarray(rise_vec, dtype=np.float64)
        fin = arr[:30][np.isfinite(arr[:30])]
        if fin.size == 0:
            return
        # Protect thermal profile from extreme unflagged blowouts during Fit/Cal
        if float(np.max(fin)) >= float(self.cfg.max_admit_rise_c):
            return
        self.machine_pool.add(arr, int(post_len))
        rk = self._norm_recipe(recipe_id)
        if rk:
            pool = self.recipe_pools.get(rk)
            if pool is None:
                pool = _RecipePool(max_len=int(self.cfg.pool_window_n))
                self.recipe_pools[rk] = pool
                self._updates_since_recompute[rk] = 0
            pool.add(arr, int(post_len))
            self._updates_since_recompute[rk] = self._updates_since_recompute.get(rk, 0) + 1
            step_r = (
                int(self.cfg.refresh_every_n)
                if pool.total_admitted <= int(self.cfg.profile_full_trust_n)
                else int(self.cfg.steady_refresh_every_n)
            )
            if force_refresh or self._updates_since_recompute[rk] >= step_r or pool.cached_stats is None:
                pool.cached_stats = _compute_pool_stats(
                    pool.traces, pool.post_lens, scale_floor_c=self.cfg.scale_floor_c
                )
                pool.dirty = False
                self._updates_since_recompute[rk] = 0
                self._profile_cache.pop(rk, None)
        step_m = (
            int(self.cfg.refresh_every_n)
            if self.machine_pool.total_admitted <= int(self.cfg.profile_full_trust_n)
            else int(self.cfg.steady_refresh_every_n)
        )
        if force_refresh or self.machine_pool.cached_stats is None or (self.machine_pool.total_admitted % step_m == 0):
            self.machine_pool.cached_stats = _compute_pool_stats(
                self.machine_pool.traces,
                self.machine_pool.post_lens,
                scale_floor_c=self.cfg.scale_floor_c,
            )
            self.machine_pool.dirty = False
            self._profile_cache.clear()

    def _get_pool_stats(self, pool: _RecipePool) -> dict[str, Any] | None:
        if pool.dirty and pool.cached_stats is None and len(pool.traces) >= 10:
            pool.cached_stats = _compute_pool_stats(
                pool.traces, pool.post_lens, scale_floor_c=self.cfg.scale_floor_c
            )
            pool.dirty = False
        return pool.cached_stats

    def get_profile(self, recipe_id: str | int | None) -> dict[str, Any]:
        """Return causal reference profile (med, q95, scale, t_eff, local_ready) for recipe_id."""
        rk = self._norm_recipe(recipe_id)
        cached = self._profile_cache.get(rk)
        if cached is not None:
            r_pool_chk = self.recipe_pools.get(rk) if rk else None
            cur_nr = int(r_pool_chk.total_admitted) if r_pool_chk is not None else 0
            if cur_nr == cached["n_recipe"]:
                return cached

        base_max = int(self.cfg.base_max_tau_s)
        ext_max = int(self.cfg.ext_max_tau_s)
        out_len = ext_max + 1

        m_st = self._get_pool_stats(self.machine_pool)
        if m_st is None:
            return {
                "ready": False,
                "local_ready": False,
                "med_env": np.zeros(out_len, dtype=np.float64),
                "q95_env": np.zeros(out_len, dtype=np.float64),
                "scale_env": np.full(out_len, self.cfg.scale_floor_c, dtype=np.float64),
                "t_eff": base_max,
                "n_recipe": 0,
                "w_recipe": 0.0,
            }

        r_pool = self.recipe_pools.get(rk) if rk else None
        r_st = self._get_pool_stats(r_pool) if r_pool is not None else None
        n_r = int(r_pool.total_admitted) if r_pool is not None else 0

        # Empirical-Bayes shrinkage reaching full trust (w_r=1.0) at profile_full_trust_n
        # Eliminates persistent bias from heterogeneous prior recipes once recipe has >=100 clean cycles
        if r_st is not None and n_r >= int(self.cfg.profile_min_n):
            full_n = max(int(self.cfg.profile_full_trust_n), int(self.cfg.profile_min_n) + 1)
            if n_r >= full_n:
                w_r = 1.0
            else:
                w_r = float(n_r - int(self.cfg.profile_min_n) + 10) / float(full_n - int(self.cfg.profile_min_n) + 10)
                w_r = min(max(w_r, 0.0), 1.0)
            med_raw = np.where(np.isfinite(r_st["med"]), (1.0 - w_r) * m_st["med"] + w_r * r_st["med"], m_st["med"])
            q95_raw = np.where(np.isfinite(r_st["q95"]), (1.0 - w_r) * m_st["q95"] + w_r * r_st["q95"], m_st["q95"])
            sc_raw = np.where(np.isfinite(r_st["scale"]), (1.0 - w_r) * m_st["scale"] + w_r * r_st["scale"], m_st["scale"])
            obs_frac = r_st["obs_frac"]
            post_p10 = float(r_st["post_len_p10"])
        else:
            w_r = 0.0
            med_raw = m_st["med"]
            q95_raw = m_st["q95"]
            sc_raw = m_st["scale"]
            obs_frac = m_st["obs_frac"]
            post_p10 = float(m_st["post_len_p10"])

        # Apply M4 causal right-shift envelope to reference template ONLY
        sh = int(self.phase_shift_s) if self.cfg.enable_phase_tolerance else 0
        med_env = _shift_envelope_max(med_raw, sh, out_len)
        q95_env = _shift_envelope_max(q95_raw, sh, out_len)
        scale_env = _shift_envelope_max(sc_raw, sh, out_len)
        scale_env = np.where(np.isfinite(scale_env), np.maximum(scale_env, float(self.cfg.scale_floor_c)), float(self.cfg.scale_floor_c))

        # Determine whether local profile scoring is safe (either recipe is warm, or no recipe ID exists)
        if not rk:
            local_ready = self.machine_pool.total_admitted >= int(self.cfg.local_ready_n)
        else:
            local_ready = (r_st is not None) and (n_r >= int(self.cfg.local_ready_n))

        # M2: Auto-discovered quiet effective window T_eff(m, r) with pre-cliff buffer
        # Requires BOTH tau to be quiet (q95_env[tau] <= quiet_q95_cap_c) AND a full cadence
        # lookahead buffer (q95_raw[tau + cliff_buffer_s] <= cliff_q95_cap_c) so the window
        # never creeps onto the unstable edge of normal unloading warm-up cliffs (e.g. CU511@35s).
        t_eff = base_max
        if self.cfg.enable_adaptive_window and local_ready:
            max_by_post = int(math.floor(post_p10)) - int(self.cfg.post_safety_margin_s)
            cap = min(ext_max, max_by_post)
            buf = max(0, int(self.cfg.cliff_buffer_s))
            if cap > base_max:
                cur = base_max
                for tau in range(base_max + 1, cap + 1):
                    q_val = q95_env[tau]
                    look_idx = tau + buf
                    cliff_ok = (
                        look_idx < len(q95_raw)
                        and np.isfinite(q95_raw[look_idx])
                        and float(q95_raw[look_idx]) <= float(self.cfg.cliff_q95_cap_c)
                    )
                    if (
                        np.isfinite(q_val)
                        and float(q_val) <= float(self.cfg.quiet_q95_cap_c)
                        and cliff_ok
                        and float(obs_frac[tau]) >= float(self.cfg.min_quiet_obs_frac)
                    ):
                        cur = tau
                    else:
                        break
                t_eff = cur

        res = {
            "ready": True,
            "local_ready": bool(local_ready),
            "med_env": med_env,
            "q95_env": q95_env,
            "scale_env": scale_env,
            "t_eff": int(t_eff),
            "n_recipe": n_r,
            "w_recipe": float(w_r),
        }
        self._profile_cache[rk] = res
        return res


def compute_local_deviation_curve(
    rise_vec: np.ndarray,
    valid_vec: np.ndarray,
    profile: Mapping[str, Any],
    *,
    t_eff: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal 1D locally-adaptive upward deviation Z_loc(tau) for tau=0..t_eff."""
    k = int(t_eff) + 1
    z_out = np.full(k, np.nan, dtype=np.float64)
    v_out = np.zeros(k, dtype=bool)
    if not bool(profile.get("local_ready", False)):
        return z_out, v_out

    med = profile["med_env"][:k]
    sc = profile["scale_env"][:k]
    r = rise_vec[:k]
    ok = np.asarray(valid_vec[:k], dtype=bool) & np.isfinite(r) & np.isfinite(med) & np.isfinite(sc) & (sc > 0.0)
    if np.any(ok):
        z_out[ok] = np.maximum(0.0, r[ok] - med[ok]) / sc[ok]
        v_out[ok] = True
    return z_out, v_out


def compute_causal_phys_allow_curve(
    rise_vec: np.ndarray,
    valid_vec: np.ndarray,
    predrop: float,
    profile: Mapping[str, Any],
    cfg: B05Config,
    *,
    t_eff: int,
) -> np.ndarray:
    """Compute strictly causal per-second physical guard allow(tau) for tau=0..t_eff.

    - When enable_aligned_guard is False: reproduces legacy fixed [0, 20s] rise floor
      (applied causally as max rise up to min(tau, 20s) >= abs_rise_floor_c).
    - When enable_aligned_guard is True (M1):
        * During cold-start of an unseen new recipe (not profile['local_ready']), its
          normal 21..60s unloading warmup is unknown; conservatively guard using [0, 20s]
          until local thermal profile is ready (prevents cold->early-warm switch burst FAs
          while preserving immediate 0..20s blowout detection).
        * Once local_ready is True, at each tau checks:
            1) cumulative max rise up to tau >= abs_rise_floor_c (default 2.5C)
            2) cumulative max excess rise (rise(s) - max(0, q95_env(s))) >= excess_rise_floor_c
            3) cool-drop protection: rejects cooling rebounds (predrop >= 4.0C and cum_max < 3.0C).
    """
    k = int(t_eff) + 1
    allow = np.zeros(k, dtype=bool)
    if not cfg.cool_guard and cfg.abs_rise_floor_c <= 0.0 and not cfg.enable_aligned_guard:
        allow[:] = True
        return allow

    use_aligned = bool(cfg.enable_aligned_guard and profile.get("local_ready", False))
    q95 = profile["q95_env"][:k]
    cum_rise = -np.inf
    cum_excess = -np.inf
    has_obs = False
    pd_bad = bool(cfg.cool_guard and np.isfinite(predrop) and float(predrop) >= 4.0)

    for tau in range(k):
        if bool(valid_vec[tau]) and np.isfinite(rise_vec[tau]):
            rv = float(rise_vec[tau])
            if use_aligned:
                if rv > cum_rise:
                    cum_rise = rv
                bg = float(q95[tau]) if np.isfinite(q95[tau]) else 0.0
                ex = rv - max(0.0, bg)
                if ex > cum_excess:
                    cum_excess = ex
                has_obs = True
            else:
                # Conservative [0, 20s] window (legacy or cold-start unseen recipe)
                if tau <= 20:
                    if rv > cum_rise:
                        cum_rise = rv
                    has_obs = True

        if not has_obs:
            allow[tau] = False
            continue

        if pd_bad and cum_rise < 3.0:
            allow[tau] = False
            continue
        if cfg.cool_guard and cum_rise <= 0.5:
            allow[tau] = False
            continue
        if cum_rise < float(cfg.abs_rise_floor_c):
            allow[tau] = False
            continue
        if use_aligned and cum_excess < float(cfg.excess_rise_floor_c):
            allow[tau] = False
            continue
        allow[tau] = True

    return allow


# ---------------------------------------------------------------------------
# Unified Single-Budget Score Fusion (FPCA + Optional 1D Local Profile)
# ---------------------------------------------------------------------------


@dataclass
class BranchNormalizer:
    """Affine scaling calibrated strictly on independent Cal set to unify FPCA and Z_loc."""

    fpca_center: float = 0.0
    fpca_scale: float = 1.0
    loc_center: float = 0.0
    loc_scale: float = 1.0

    @classmethod
    def fit_from_cal(
        cls,
        fpca_max_scores: Sequence[float],
        loc_max_scores: Sequence[float],
        *,
        min_fpca_scale: float = 0.25,
        min_loc_scale: float = 0.50,
    ) -> "BranchNormalizer":
        f_arr = np.asarray(fpca_max_scores, dtype=np.float64)
        f_fin = f_arr[np.isfinite(f_arr)]
        if f_fin.size >= 10:
            fc = float(np.median(f_fin))
            fq = float(np.quantile(f_fin, 0.95, method="linear"))
            fs = max(fq - fc, float(min_fpca_scale))
        else:
            fc, fs = 0.0, 1.0

        l_arr = np.asarray(loc_max_scores, dtype=np.float64)
        l_fin = l_arr[np.isfinite(l_arr)]
        if l_fin.size >= 10:
            lc = float(np.median(l_fin))
            lq = float(np.quantile(l_fin, 0.95, method="linear"))
            ls = max(lq - lc, float(min_loc_scale))
        else:
            lc, ls = 0.0, 1.0
        return cls(fpca_center=fc, fpca_scale=fs, loc_center=lc, loc_scale=ls)

    def fuse_cycle_curve(
        self,
        fpca_row: np.ndarray,
        fpca_valid: np.ndarray,
        fpca_branch: np.ndarray,
        z_loc: np.ndarray | None,
        z_valid: np.ndarray | None,
        *,
        t_eff: int,
        enable_local: bool,
        local_weight: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fuse FPCA [0..29] and optional Z_loc [0..t_eff] into one causal score curve."""
        k = int(t_eff) + 1
        k_f = min(k, len(fpca_row))
        sc = np.full(k, np.nan, dtype=np.float64)
        vm = np.zeros(k, dtype=bool)
        bm = np.full(k, "", dtype=object)

        if not enable_local:
            # Exact monotonic identity on FPCA scale when local branch is disabled
            sc[:k_f] = fpca_row[:k_f]
            vm[:k_f] = fpca_valid[:k_f]
            bm[:k_f] = fpca_branch[:k_f]
            return sc, vm, bm

        for tau in range(k):
            has_f = (tau < k_f) and bool(fpca_valid[tau]) and np.isfinite(fpca_row[tau])
            has_l = (
                z_loc is not None
                and z_valid is not None
                and tau < len(z_loc)
                and bool(z_valid[tau])
                and np.isfinite(z_loc[tau])
            )
            if has_f and has_l:
                sf = (float(fpca_row[tau]) - self.fpca_center) / self.fpca_scale
                sl = float(local_weight) * (float(z_loc[tau]) - self.loc_center) / self.loc_scale
                if sl > sf:
                    sc[tau] = sl
                    bm[tau] = "local_ext" if tau >= 30 else "local_1d"
                else:
                    sc[tau] = sf
                    bm[tau] = str(fpca_branch[tau])
                vm[tau] = True
            elif has_f:
                sc[tau] = (float(fpca_row[tau]) - self.fpca_center) / self.fpca_scale
                bm[tau] = str(fpca_branch[tau])
                vm[tau] = True
            elif has_l:
                sc[tau] = float(local_weight) * (float(z_loc[tau]) - self.loc_center) / self.loc_scale
                bm[tau] = "local_ext" if tau >= 30 else "local_1d"
                vm[tau] = True
        return sc, vm, bm
