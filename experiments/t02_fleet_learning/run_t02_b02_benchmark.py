"""T02 / B02: 12-Machine Strict Leave-One-Machine-Out (LOMO-CV) Grand Benchmark
+ Single-Machine Long-History Chronological Control.

Strictly enforces ZERO target-machine leakage:
- In every LOMO fold k, machine m_k is 100% excluded from model training and feature/hyperparam fitting.
- Target machine m_k uses ONLY its own strictly causal pre-eval unlabeled normal cycles (`cal` split)
  for Layer 3 Mondrian Conformal / Neyman-Pearson per-recipe threshold calibration (alpha = 0.005).
- Compares Route A (XGBOD-Fleet LightGBM + ablations), Regularized Linear, Route B (MiniROCKET),
  and Single-Machine Long-History vs Fleet+OwnPast on exact same evaluation splits.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B03_V2_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v2"
for p in (str(EXP_DIR), str(B03_V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy_v2 import (  # noqa: E402
    RecipeBucketPolicyV2,
    compute_max_consecutive_fa,
    compute_switch_first50_fa,
)

LOGGER = logging.getLogger("t02_b02_lomo")
LAKE_DIR = PROJECT_ROOT / "data" / "interim" / "t02_dataset"
OUT_DIR = EXP_DIR / "results"


# ---------------------------------------------------------------------------
# Deterministic MiniROCKET-Style Fixed Random Dilated Convolutional Transform
# ---------------------------------------------------------------------------


class DeterministicMiniRocket1D:
    """Fast, deterministic MiniROCKET-style PPV feature bank for 1D causal residual waveforms.

    Uses fixed length-9 {-1, +2} kernels (84 canonical MiniROCKET weight combinations) across
    multiple dilations and quantile biases fit strictly on the training fold (never test!).
    """

    def __init__(self, n_biases_per_kernel: int = 3, dilations: tuple[int, ...] = (1, 2, 4, 8), seed: int = 2026) -> None:
        self.n_biases = int(n_biases_per_kernel)
        self.dilations = tuple(int(d) for d in dilations)
        self.seed = int(seed)
        # All 84 combinations of 3 positions with +2 and 6 positions with -1 (zero-sum kernels)
        kernels = []
        for i in range(9):
            for j in range(i + 1, 9):
                for k in range(j + 1, 9):
                    w = np.full(9, -1.0, dtype=np.float32)
                    w[i] = 2.0
                    w[j] = 2.0
                    w[k] = 2.0
                    kernels.append(w)
        self.kernels = np.asarray(kernels, dtype=np.float32)  # (84, 9)
        self.biases_: list[np.ndarray] = []

    def _conv_batch(self, W: np.ndarray, d: int) -> np.ndarray:
        """Convolve (N, L) with all 84 kernels at dilation d -> (N, 84, L_out)."""
        N, L = W.shape
        span = 8 * d + 1
        L_out = L - span + 1
        if L_out <= 0:
            return np.zeros((N, len(self.kernels), 1), dtype=np.float32)
        # Gather 9 strided views: (N, L_out, 9)
        idx = np.arange(L_out)[:, None] + np.arange(9)[None, :] * d
        patches = W[:, idx]  # (N, L_out, 9)
        # Einsum (N, L_out, 9) x (84, 9) -> (N, 84, L_out)
        return np.einsum("nlk,mk->nml", patches, self.kernels, optimize=True)

    def fit(self, W_train: np.ndarray, max_fit_samples: int = 4000) -> "DeterministicMiniRocket1D":
        rng = np.random.default_rng(self.seed)
        if len(W_train) > max_fit_samples:
            pick = rng.choice(len(W_train), size=max_fit_samples, replace=False)
            Ws = W_train[pick].astype(np.float32)
        else:
            Ws = W_train.astype(np.float32)
        qs = np.linspace(0.25, 0.90, self.n_biases)
        self.biases_ = []
        for d in self.dilations:
            c = self._conv_batch(Ws, d)  # (Ns, 84, L_out)
            # Per-kernel quantile biases over sampled training outputs
            flat = c.transpose(1, 0, 2).reshape(len(self.kernels), -1)
            b = np.quantile(flat, qs, axis=1).T.astype(np.float32)  # (84, n_biases)
            self.biases_.append(b)
        return self

    def transform(self, W: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        n = len(W)
        n_feat = len(self.dilations) * len(self.kernels) * self.n_biases
        out = np.empty((n, n_feat), dtype=np.float32)
        for lo in range(0, n, batch_size):
            hi = min(n, lo + batch_size)
            Wb = W[lo:hi].astype(np.float32)
            col = 0
            for d, b in zip(self.dilations, self.biases_):
                c = self._conv_batch(Wb, d)  # (B, 84, L_out)
                # PPV: proportion of positive values above each bias threshold
                for bi in range(self.n_biases):
                    ppv = np.mean(c > b[None, :, bi, None], axis=2)  # (B, 84)
                    out[lo:hi, col : col + 84] = ppv
                    col += 84
        return out


# ---------------------------------------------------------------------------
# Layer 3: Distribution-Free Per-Machine Mondrian Conformal / NP Evaluator
# ---------------------------------------------------------------------------


def evaluate_scores_on_target_machine(
    lake: dict[str, Any],
    row_scores: np.ndarray,
    *,
    alpha: float = 0.005,
    cal_cids_override: np.ndarray | None = None,
    eval_cids_override: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, float]]:
    """Run strictly causal Layer 3 per-machine Mondrian conformal calibration & online replay.

    ZERO target-machine labels used in calibration or thresholding.
    Returns (summary_row, per_event_rows, cycle_max_score_map).
    """
    rcid = lake["row_cycle_idx"]
    rcp = lake["row_checkpoint_s"]
    split_role = lake["cycle_split_role"]
    recipes = lake["cycle_recipes"]
    is_ref = lake["cycle_is_ref"]
    is_leak = lake["cycle_is_leak"]
    ev_ids = lake["cycle_event_ids"]
    starts = lake["cycle_starts"]
    anch = lake["cycle_anchor_sec"]

    # Group row indices by cycle_idx (rows are already chronologically ordered by checkpoint)
    by_cid: dict[int, list[int]] = {}
    for r_i, c in enumerate(rcid):
        by_cid.setdefault(int(c), []).append(r_i)

    if cal_cids_override is not None:
        cal_cids = np.asarray(cal_cids_override, dtype=np.int64)
    else:
        cal_cids = np.flatnonzero(split_role == "cal")

    if eval_cids_override is not None:
        eval_cids = np.asarray(eval_cids_override, dtype=np.int64)
    else:
        eval_cids = np.flatnonzero(split_role == "eval")

    # 1. Calibrate per-recipe Mondrian conformal thresholds strictly on unlabeled `cal` split
    cal_scores: list[float] = []
    cal_recs: list[str] = []
    for c in cal_cids:
        idxs = by_cid.get(int(c))
        if not idxs:
            continue
        sc_vals = row_scores[idxs]
        fin = sc_vals[np.isfinite(sc_vals)]
        if fin.size == 0:
            continue
        cal_scores.append(float(np.max(fin)))
        cal_recs.append(str(recipes[int(c)]))

    pol = RecipeBucketPolicyV2(
        alpha=alpha,
        min_cal_n=min(199, max(50, len(cal_scores))),
        rolling_window_w=200,
        robust_cal_floor=True,
        enable_recipe_buckets=True,
    )
    pol.seed_from_calibration(cal_scores, cal_recs)

    # 2. Strictly causal online evaluation over `eval` split
    n_ev = len(eval_cids)
    scorable = np.zeros(n_ev, dtype=bool)
    alarms = np.zeros(n_ev, dtype=bool)
    first_tau = np.full(n_ev, np.nan, dtype=np.float64)
    max_sc_arr = np.full(n_ev, np.nan, dtype=np.float64)
    thr_arr = np.full(n_ev, np.nan, dtype=np.float64)
    cyc_max_map: dict[int, float] = {}

    for pos, c in enumerate(eval_cids):
        cid = int(c)
        rec = str(recipes[cid])
        thr, _, _ = pol.get_threshold(rec)
        thr_arr[pos] = thr
        idxs = by_cid.get(cid)
        if not idxs:
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue
        sc_vals = row_scores[idxs]
        cp_vals = rcp[idxs]
        fin_mask = np.isfinite(sc_vals)
        if not np.any(fin_mask):
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        scorable[pos] = True
        ms = float(np.max(sc_vals[fin_mask]))
        max_sc_arr[pos] = ms
        cyc_max_map[cid] = ms

        hits = np.flatnonzero(fin_mask & (sc_vals > thr)) if math.isfinite(thr) else np.empty(0, dtype=int)
        al = hits.size > 0
        if al:
            first_tau[pos] = float(cp_vals[hits[0]])
        alarms[pos] = al
        pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    # 3. Compute exact T01/T02 unified metrics
    ev_ref = is_ref[eval_cids]
    ev_leak = is_leak[eval_cids]
    ev_eids = ev_ids[eval_cids]
    ev_recs = recipes[eval_cids]

    ref_tot = int(np.sum(ev_ref))
    ref_sc = int(np.sum(ev_ref & scorable))
    ref_fa = int(np.sum(ev_ref & scorable & alarms))
    fa_rate = round(1000.0 * ref_fa / max(ref_sc, 1), 4)
    cov_pct = round(100.0 * ref_sc / max(ref_tot, 1), 2)
    max_consec = compute_max_consecutive_fa(ev_ref & scorable, alarms)
    n_sw, sw50 = compute_switch_first50_fa(ev_recs.tolist(), ev_ref, scorable, alarms)

    uniq_evs = sorted(set(ev_eids[ev_leak].tolist()))
    ft_hits = 0
    ev_hits = 0
    tire_hits = int(np.sum(ev_leak & alarms))
    leak_n = int(np.sum(ev_leak))
    ev_rows: list[dict[str, Any]] = []
    ft_taus: list[float] = []

    for eid in uniq_evs:
        idxs = np.flatnonzero(ev_eids == eid)
        idxs = idxs[np.argsort(starts[eval_cids[idxs]])]
        p0 = int(idxs[0])
        h0 = bool(alarms[p0])
        if h0:
            ft_hits += 1
            ft_taus.append(float(first_tau[p0]))
        ha = bool(np.any(alarms[idxs]))
        if ha:
            ev_hits += 1
        hit_pos = [int(k) for k in idxs if bool(alarms[k])]
        first_hit_p = hit_pos[0] if hit_pos else None
        lead_s = np.nan
        if first_hit_p is not None:
            c_hit = int(eval_cids[first_hit_p])
            if np.isfinite(anch[c_hit]) and c_hit + 1 < len(starts):
                lead_s = float(starts[c_hit + 1]) - (float(anch[c_hit]) + float(first_tau[first_hit_p]))
        ev_rows.append(
            {
                "event": eid,
                "n_tires": int(len(idxs)),
                "hits": int(len(hit_pos)),
                "first_hit": h0,
                "event_hit": ha,
                "first_hit_tire_no": (int(np.where(idxs == first_hit_p)[0][0]) + 1) if first_hit_p is not None else None,
                "first_hit_tau_s": float(first_tau[first_hit_p]) if first_hit_p is not None else None,
                "lead_to_next_s": round(lead_s, 1) if np.isfinite(lead_s) else None,
            }
        )

    summary = {
        "eval_cycles": n_ev,
        "ref_total": ref_tot,
        "ref_scorable": ref_sc,
        "cov_pct": cov_pct,
        "ref_fa": ref_fa,
        "ref_fa_per_1000": fa_rate,
        "max_consec_fa": max_consec,
        "n_switches": n_sw,
        "switch_first50_fa": sw50,
        "n_events": len(uniq_evs),
        "first_hits": ft_hits,
        "event_hits": ev_hits,
        "tire_hits": tire_hits,
        "leak_tires": leak_n,
        "first_tire_hit": f"{ft_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "event_hit": f"{ev_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "tire_hit": f"{tire_hits}/{leak_n}" if leak_n else "-",
        "first_tau_med_s": round(float(np.median(ft_taus)), 1) if ft_taus else None,
    }
    return summary, ev_rows, cyc_max_map


# ---------------------------------------------------------------------------
# Training Fold Data Builder with Event-Balanced Weights & 10s Cliff Augmentation
# ---------------------------------------------------------------------------


def build_training_fold_dataset(
    lakes: dict[str, dict[str, Any]],
    train_machines: list[str],
    feature_names: list[str],
    col_indices: np.ndarray,
    *,
    enable_cliff_aug: bool = True,
    allowed_cids_by_machine: dict[str, set[int]] | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble clean training rows (X, W, y, sample_weight) strictly from training machines.

    - Positive checkpoints of confirmed leak tires: active rise checkpoints (excess >= 1.5C
      or z_loc >= 3.0 or fpca_z >= 3.0) OR the last available checkpoint of that tire.
    - Event-balanced positive weights: each unique leak event gets total weight = 100.0
      (distributed across its positive checkpoints) so multi-tire events don't dominate.
    - Machine-balanced negative weights: each machine gets equal negative weight mass.
    - Optional 10s unloading-cliff hard-negative augmentation for rows just before normal warmups.
    """
    rng = np.random.default_rng(seed)
    i_exc = feature_names.index("excess_max_q95env")
    i_zloc = feature_names.index("z_loc_max")
    i_fpz = feature_names.index("fpca_z_long")
    i_rmax = feature_names.index("rise_max_upto_tau")
    i_rat = feature_names.index("rise_at_tau")
    i_bg95 = feature_names.index("bg_q95_at_tau")
    i_lk10 = feature_names.index("bg_q95_look10")
    i_tq = feature_names.index("t_quiet_s")
    i_cp = feature_names.index("tau_cp")

    X_parts: list[np.ndarray] = []
    W_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    for m in train_machines:
        lk = lakes[m]
        rcid = lk["row_cycle_idx"]
        rcp = lk["row_checkpoint_s"]
        X_all = lk["X"]
        W_all = lk["W"]
        is_leak = lk["cycle_is_leak"]
        is_ref = lk["cycle_is_ref"]
        near_buf = lk["cycle_near_leak_buf"]
        role = lk["cycle_split_role"]
        eids = lk["cycle_event_ids"]

        if allowed_cids_by_machine is not None and m in allowed_cids_by_machine:
            allow_set = allowed_cids_by_machine[m]
            cid_ok = np.array([int(c) in allow_set for c in rcid], dtype=bool)
        else:
            cid_ok = np.ones(len(rcid), dtype=bool)

        # Clean negative rows (exclude +/-6h buffer around leaks, pinholes, pending, excluded)
        neg_mask = cid_ok & is_ref[rcid] & (~near_buf[rcid]) & (role[rcid] != "excluded")
        n_neg = int(np.sum(neg_mask))
        if n_neg > 0:
            Xn = X_all[neg_mask]
            Wn = W_all[neg_mask]
            # Equal negative mass per machine (total 5000.0 per machine)
            wn = np.full(n_neg, 5000.0 / float(n_neg), dtype=np.float64)
            X_parts.append(Xn[:, col_indices])
            W_parts.append(Wn)
            y_parts.append(np.zeros(n_neg, dtype=np.int32))
            w_parts.append(wn)

            # 10s unloading-cliff phase-jitter hard-negative augmentation
            if enable_cliff_aug:
                cliff_cand = np.flatnonzero(
                    (Xn[:, i_cp] > Xn[:, i_tq])
                    & np.isfinite(Xn[:, i_lk10])
                    & (Xn[:, i_lk10] >= 5.0)
                    & (Xn[:, i_bg95] >= 1.5)
                )
                if cliff_cand.size > 0:
                    n_aug = min(1500, cliff_cand.size)
                    pick = rng.choice(cliff_cand, size=n_aug, replace=False)
                    Xa = Xn[pick].copy()
                    Wa = Wn[pick].copy()
                    # Simulate 4-8s early unloading phase jitter on cliff rows
                    jitter = rng.uniform(1.5, 4.5, size=n_aug).astype(np.float32)
                    Xa[:, i_rmax] = np.maximum(Xa[:, i_rmax], Xa[:, i_bg95] + jitter)
                    Xa[:, i_rat] = np.maximum(Xa[:, i_rat], Xa[:, i_bg95] + jitter)
                    Xa[:, i_exc] = np.maximum(Xa[:, i_exc], jitter)
                    Xa[:, i_zloc] = np.maximum(Xa[:, i_zloc], jitter * 1.5)
                    X_parts.append(Xa[:, col_indices])
                    W_parts.append(Wa)
                    y_parts.append(np.zeros(n_aug, dtype=np.int32))
                    w_parts.append(np.full(n_aug, 1000.0 / float(n_aug), dtype=np.float64))

        # Positive rows grouped by event for exact event-level balancing
        pos_cids_all = np.flatnonzero(is_leak & (role != "excluded"))
        if allowed_cids_by_machine is not None and m in allowed_cids_by_machine:
            pos_cids_all = np.array([c for c in pos_cids_all if int(c) in allowed_cids_by_machine[m]], dtype=np.int64)
        ev_to_rows: dict[str, list[int]] = {}
        for c in pos_cids_all:
            r_idxs = np.flatnonzero(rcid == int(c))
            if r_idxs.size == 0:
                continue
            eid = f"{m}::{eids[int(c)]}"
            # Active checkpoints OR final checkpoint of this leak tire
            active_hits = []
            for ri in r_idxs:
                exc_v = float(X_all[ri, i_exc]) if np.isfinite(X_all[ri, i_exc]) else -99.0
                z_v = float(X_all[ri, i_zloc]) if np.isfinite(X_all[ri, i_zloc]) else -99.0
                fp_v = float(X_all[ri, i_fpz]) if np.isfinite(X_all[ri, i_fpz]) else -99.0
                if exc_v >= 1.5 or z_v >= 3.0 or fp_v >= 3.0:
                    active_hits.append(int(ri))
            if not active_hits:
                active_hits = [int(r_idxs[-1])]
            ev_to_rows.setdefault(eid, []).extend(active_hits)

        for eid, r_list in ev_to_rows.items():
            idx_arr = np.asarray(r_list, dtype=np.int64)
            X_parts.append(X_all[idx_arr][:, col_indices])
            W_parts.append(W_all[idx_arr])
            y_parts.append(np.ones(len(idx_arr), dtype=np.int32))
            # Each unique leak event gets fixed balanced mass = 250.0
            w_parts.append(np.full(len(idx_arr), 250.0 / float(len(idx_arr)), dtype=np.float64))

    return (
        np.vstack(X_parts),
        np.vstack(W_parts),
        np.concatenate(y_parts),
        np.concatenate(w_parts),
    )


def train_and_predict_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    feat_sub_names: list[str],
    *,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Train conservative regularized LightGBM designed for cross-machine generalization."""
    # Monotonic constraints: positive thermal excess/z-scores only increase leak risk
    pos_mono = {
        "excess_max_q95env", "excess_at_q95env", "excess_max_0_20",
        "z_loc_max", "z_loc_at_tau", "z_loc_0_20", "z_loc_21_tau",
        "z_short_max", "fpca_z_long",
    }
    mono = [1 if fn in pos_mono else 0 for fn in feat_sub_names]

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=11,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=8.0,
        monotone_constraints=mono,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    # Return raw log-odds margin (monotonically equivalent to probability, better tail resolution!)
    raw_margin = clf.predict(X_te, raw_score=True).astype(np.float64)
    imp = clf.booster_.feature_importance(importance_type="gain").astype(np.float64)
    return raw_margin, imp


def train_and_predict_linear(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Regularized L2 Logistic Regression baseline on clipped/median-imputed standardized features."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr_i = np.where(np.isfinite(X_tr), X_tr, med[None, :])
    X_te_i = np.where(np.isfinite(X_te), X_te, med[None, :])
    X_tr_i = np.clip(X_tr_i, -25.0, 50.0)
    X_te_i = np.clip(X_te_i, -25.0, 50.0)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr_i)
    X_te_s = sc.transform(X_te_i)
    lr = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
    lr.fit(X_tr_s, y_tr, sample_weight=w_tr)
    return lr.decision_function(X_te_s).astype(np.float64)


def train_and_predict_minirocket(
    W_tr: np.ndarray,
    X_tr_ctx: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    W_te: np.ndarray,
    X_te_ctx: np.ndarray,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Route B: Deterministic MiniROCKET fixed random conv PPV + regime context + L2 Logistic."""
    mr = DeterministicMiniRocket1D(n_biases_per_kernel=2, dilations=(1, 2, 4, 8), seed=seed)
    mr.fit(W_tr, max_fit_samples=4000)
    F_tr = mr.transform(W_tr)
    F_te = mr.transform(W_te)
    # Concatenate minimal regime context (tau_cp, t_quiet_s, bg_q95_at_tau, bg_q95_look10)
    med_c = np.nanmedian(X_tr_ctx, axis=0)
    med_c = np.where(np.isfinite(med_c), med_c, 0.0)
    C_tr = np.clip(np.where(np.isfinite(X_tr_ctx), X_tr_ctx, med_c[None, :]), -25.0, 50.0)
    C_te = np.clip(np.where(np.isfinite(X_te_ctx), X_te_ctx, med_c[None, :]), -25.0, 50.0)
    Z_tr = np.hstack([F_tr, C_tr])
    Z_te = np.hstack([F_te, C_te])
    sc = StandardScaler()
    Z_tr_s = sc.fit_transform(Z_tr)
    Z_te_s = sc.transform(Z_te)
    lr = LogisticRegression(C=0.05, max_iter=500, random_state=seed)
    lr.fit(Z_tr_s, y_tr, sample_weight=w_tr)
    return lr.decision_function(Z_te_s).astype(np.float64)


# ---------------------------------------------------------------------------
# Main 12-Machine LOMO-CV + Single-Machine Long-History Control
# ---------------------------------------------------------------------------


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((LAKE_DIR / "lake_manifest.json").read_text(encoding="utf-8"))
    feature_names: list[str] = meta["feature_names"]
    machines_info: list[dict[str, Any]] = meta["machines"]
    all_machines = [m["machine"] for m in machines_info]
    cohort_map = {m["machine"]: m["cohort"] for m in machines_info}

    lakes: dict[str, dict[str, Any]] = {}
    for m in all_machines:
        z = np.load(LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=False)
        lakes[m] = {k: z[k] for k in z.files}
    LOGGER.info("Loaded %d machine lakes (%d features)", len(lakes), len(feature_names))

    # Feature subsets for clean ablation
    temp_only_names = [
        fn for fn in feature_names
        if fn in {
            "tau_cp", "cadence_s", "t_quiet_s", "tau_minus_t_quiet",
            "bg_q95_at_tau", "bg_q95_at_29s", "bg_q95_look10", "bg_scale_at_tau",
            "is_recipe_mature", "log1p_n_recipe",
            "rise_max_upto_tau", "rise_at_tau", "rise_max_0_20", "rise_max_21_tau",
            "excess_max_q95env", "excess_at_q95env", "excess_max_0_20",
            "z_loc_max", "z_loc_at_tau", "z_loc_0_20", "z_loc_21_tau", "z_loc_mean_last5",
            "z_short_max", "z_short_at_tau", "temp_slope_last10s",
            "onset_tau_exc2c", "frac_tau_exc2c", "pre_cool_drop", "pre_t_slope60",
            "prev1_z_loc_max", "prev2_z_loc_max", "prev1_excess_max",
        }
    ]
    no_fpca_names = [fn for fn in feature_names if "fpca" not in fn]
    all_names = list(feature_names)
    ctx_names = ["tau_cp", "t_quiet_s", "tau_minus_t_quiet", "bg_q95_at_tau", "bg_q95_look10", "is_recipe_mature"]

    idx_temp = np.array([feature_names.index(n) for n in temp_only_names], dtype=np.int64)
    idx_nofpca = np.array([feature_names.index(n) for n in no_fpca_names], dtype=np.int64)
    idx_all = np.arange(len(feature_names), dtype=np.int64)
    idx_ctx = np.array([feature_names.index(n) for n in ctx_names], dtype=np.int64)

    summary_rows: list[dict[str, Any]] = []
    event_detail_rows: list[dict[str, Any]] = []
    feat_imp_accum = np.zeros(len(feature_names), dtype=np.float64)

    arms_spec = [
        ("T02_A1_LGBM_TempOnly", "lgbm", idx_temp, temp_only_names, True),
        ("T02_A2_LGBM_MultiCh_NoFPCA", "lgbm", idx_nofpca, no_fpca_names, True),
        ("T02_A3_XGBOD_Fleet_LOMO", "lgbm", idx_all, all_names, True),
        ("T02_A3b_XGBOD_NoCliffAug", "lgbm", idx_all, all_names, False),
        ("T02_A4_Linear_LOMO", "linear", idx_all, all_names, True),
        ("T02_B1_MiniROCKET_LOMO", "minirocket", idx_ctx, ctx_names, True),
    ]

    for arm_name, model_kind, col_idx, sub_names, cliff_aug in arms_spec:
        t_arm = time.perf_counter()
        LOGGER.info("=== Running 12-Fold Strict LOMO-CV: %s ===", arm_name)
        for test_m in all_machines:
            train_ms = [m for m in all_machines if m != test_m]
            X_tr, W_tr, y_tr, w_tr = build_training_fold_dataset(
                lakes, train_ms, feature_names, col_idx, enable_cliff_aug=cliff_aug, seed=2026
            )
            lk_te = lakes[test_m]
            X_te = lk_te["X"][:, col_idx]
            W_te = lk_te["W"]

            if model_kind == "lgbm":
                scores_te, imp = train_and_predict_lgbm(X_tr, y_tr, w_tr, X_te, sub_names, seed=2026)
                if arm_name == "T02_A3_XGBOD_Fleet_LOMO":
                    feat_imp_accum += imp
            elif model_kind == "linear":
                scores_te = train_and_predict_linear(X_tr, y_tr, w_tr, X_te, seed=2026)
            elif model_kind == "minirocket":
                scores_te = train_and_predict_minirocket(W_tr, X_tr, y_tr, w_tr, W_te, X_te, seed=2026)
            else:
                raise ValueError(model_kind)

            srow, erows, _ = evaluate_scores_on_target_machine(lk_te, scores_te, alpha=0.005)
            srow["arm"] = arm_name
            srow["machine"] = test_m
            srow["cohort"] = cohort_map[test_m]
            summary_rows.append(srow)
            for er in erows:
                er["arm"] = arm_name
                er["machine"] = test_m
                event_detail_rows.append(er)

        LOGGER.info("  Finished %s in %.1fs", arm_name, time.perf_counter() - t_arm)

    # -----------------------------------------------------------------------
    # Single-Machine Long-History Chronological Control vs Fleet LOMO vs Hybrid
    # (On all 6 multi-event machines: CU109, CU119, CU308, CU214, CU215, CU107)
    # -----------------------------------------------------------------------
    LOGGER.info("=== Running Single-Machine Long-History Chronological Control ===")
    multi_ev_machines = ["CU109", "CU119", "CU308", "CU214", "CU215", "CU107"]
    ctrl_rows: list[dict[str, Any]] = []

    for m in multi_ev_machines:
        lk = lakes[m]
        days = lk["cycle_days"]
        is_leak = lk["cycle_is_leak"]
        eids = lk["cycle_event_ids"]
        starts = lk["cycle_starts"]
        role = lk["cycle_split_role"]

        # Find chronological event start days and split strictly between earlier & later events
        ev_days = []
        for eid in sorted(set(eids[is_leak & (role == "eval")].tolist())):
            c0 = int(np.flatnonzero(eids == eid)[0])
            ev_days.append((int(days[c0]), eid))
        ev_days.sort()
        split_k = len(ev_days) // 2  # earlier half events -> train; later half events -> OOT test
        train_end_day = ev_days[split_k - 1][0] + 1  # strictly AFTER earlier half ends
        cal_end_day = train_end_day + 3
        # Ensure cal split has >= 199 scorable cycles before later half events
        while cal_end_day < ev_days[split_k][0] and int(np.sum((days >= train_end_day) & (days < cal_end_day) & (~is_leak))) < 220:
            cal_end_day += 1
        if cal_end_day > ev_days[split_k][0]:
            # Put cal strictly before split_k event using last 3 days of train window
            cal_end_day = ev_days[split_k][0]
            train_end_day = max(5, cal_end_day - 3)

        own_tr_cids = set(np.flatnonzero((days < train_end_day) & (role != "excluded")).tolist())
        cal_cids_oot = np.flatnonzero((days >= train_end_day) & (days < cal_end_day) & (~is_leak))
        eval_cids_oot = np.flatnonzero((days >= cal_end_day) & (role == "eval"))
        if len(cal_cids_oot) < 100 or int(np.sum(is_leak[eval_cids_oot])) == 0:
            continue

        # 1) Single-Machine Long-History ONLY (trained strictly on THIS machine's days < train_end_day)
        X_s, _, y_s, w_s = build_training_fold_dataset(
            lakes, [m], feature_names, idx_all, enable_cliff_aug=True,
            allowed_cids_by_machine={m: own_tr_cids}, seed=2026,
        )
        sc_single, _ = train_and_predict_lgbm(X_s, y_s, w_s, lk["X"], all_names, seed=2026)
        r_single, _, _ = evaluate_scores_on_target_machine(
            lk, sc_single, alpha=0.005, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot
        )

        # 2) Fleet LOMO ONLY (trained strictly on OTHER 11 machines, 0 leaks from m)
        other_ms = [om for om in all_machines if om != m]
        X_f, _, y_f, w_f = build_training_fold_dataset(
            lakes, other_ms, feature_names, idx_all, enable_cliff_aug=True, seed=2026,
        )
        sc_fleet, _ = train_and_predict_lgbm(X_f, y_f, w_f, lk["X"], all_names, seed=2026)
        r_fleet, _, _ = evaluate_scores_on_target_machine(
            lk, sc_fleet, alpha=0.005, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot
        )

        # 3) Combined Fleet + Own Past History (other 11 machines + m's own days < train_end_day)
        allow_comb = {om: set(range(len(lakes[om]["cycle_starts"]))) for om in other_ms}
        allow_comb[m] = own_tr_cids
        X_c, _, y_c, w_c = build_training_fold_dataset(
            lakes, all_machines, feature_names, idx_all, enable_cliff_aug=True,
            allowed_cids_by_machine=allow_comb, seed=2026,
        )
        sc_comb, _ = train_and_predict_lgbm(X_c, y_c, w_c, lk["X"], all_names, seed=2026)
        r_comb, _, _ = evaluate_scores_on_target_machine(
            lk, sc_comb, alpha=0.005, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot
        )

        for tag, rr in [
            ("SingleMachine_OwnLongHist", r_single),
            ("Fleet_LOMO_ZeroOwnLeaks", r_fleet),
            ("Fleet_Plus_OwnPast", r_comb),
        ]:
            rr["machine"] = m
            rr["arm"] = tag
            rr["split_days"] = f"tr<{train_end_day}|cal[{train_end_day},{cal_end_day})|ev>={cal_end_day}"
            rr["own_tr_pos_events"] = int(len(set(eids[is_leak & (days < train_end_day)].tolist())))
            ctrl_rows.append(rr)

    # Save all CSVs & feature importance
    df_sum = pd.DataFrame(summary_rows)
    df_ev = pd.DataFrame(event_detail_rows)
    df_ctrl = pd.DataFrame(ctrl_rows)
    df_imp = pd.DataFrame({"feature": feature_names, "gain_sum_12folds": feat_imp_accum}).sort_values(
        "gain_sum_12folds", ascending=False
    )

    df_sum.to_csv(OUT_DIR / "t02_b02_lomo_12m_summary.csv", index=False)
    df_ev.to_csv(OUT_DIR / "t02_b02_lomo_12m_events.csv", index=False)
    df_ctrl.to_csv(OUT_DIR / "t02_b02_single_vs_fleet_oot.csv", index=False)
    df_imp.to_csv(OUT_DIR / "t02_b02_feature_importance.csv", index=False)

    print("\n================ T02/B02 12-MACHINE STRICT LOMO-CV SUMMARY ================")
    for arm in df_sum["arm"].unique():
        sub = df_sum[df_sum["arm"] == arm]
        ft_h, ft_t = int(sub["first_hits"].sum()), int(sub["n_events"].sum())
        ev_h = int(sub["event_hits"].sum())
        tr_h, tr_t = int(sub["tire_hits"].sum()), int(sub["leak_tires"].sum())
        n_pass5 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        tot_fa = int(sub["ref_fa"].sum())
        max_fa_r = float(sub["ref_fa_per_1000"].max())
        max_c = int(sub["max_consec_fa"].max())
        sw50 = int(sub["switch_first50_fa"].sum())
        b04_sub = sub[sub["machine"].isin(["CU215", "CU107"])]
        b04_ft = f"{int(b04_sub['first_hits'].sum())}/{int(b04_sub['n_events'].sum())}"
        b04_ev = f"{int(b04_sub['event_hits'].sum())}/{int(b04_sub['n_events'].sum())}"
        b04_tr = f"{int(b04_sub['tire_hits'].sum())}/{int(b04_sub['leak_tires'].sum())}"
        cu215_r = float(sub[sub["machine"] == "CU215"]["ref_fa_per_1000"].iloc[0])
        cu107_r = float(sub[sub["machine"] == "CU107"]["ref_fa_per_1000"].iloc[0])
        print(
            f"{arm:26s} | 12m FT={ft_h:2d}/{ft_t} EV={ev_h:2d}/{ft_t} T={tr_h:2d}/{tr_t} "
            f"| <=5pm:{n_pass5:2d}/12 max={max_fa_r:5.2f}pm totFA={tot_fa:3d} maxC={max_c:2d} sw50={sw50:2d} "
            f"| B04_02(FT={b04_ft} EV={b04_ev} T={b04_tr} 215={cu215_r:.2f} 107={cu107_r:.2f})"
        )

    print("\n--- Per-Machine Detail for Primary Route A (T02_A3_XGBOD_Fleet_LOMO) ---")
    p3 = df_sum[df_sum["arm"] == "T02_A3_XGBOD_Fleet_LOMO"]
    print(
        p3[
            [
                "cohort", "machine", "first_tire_hit", "event_hit", "tire_hit",
                "ref_fa", "ref_scorable", "ref_fa_per_1000", "cov_pct", "max_consec_fa", "switch_first50_fa", "first_tau_med_s",
            ]
        ].to_string(index=False)
    )

    print("\n================ SINGLE-MACHINE LONG HISTORY vs FLEET LOMO (SAME OOT TEST) ================")
    if not df_ctrl.empty:
        print(
            df_ctrl[
                ["machine", "arm", "split_days", "own_tr_pos_events", "first_tire_hit", "event_hit", "tire_hit", "ref_fa", "ref_fa_per_1000"]
            ].to_string(index=False)
        )
        print("\nTotals across 6 multi-event machines (same OOT test windows):")
        for arm in df_ctrl["arm"].unique():
            sc = df_ctrl[df_ctrl["arm"] == arm]
            print(
                f"  {arm:28s}: FT={int(sc['first_hits'].sum())}/{int(sc['n_events'].sum())} "
                f"EV={int(sc['event_hits'].sum())}/{int(sc['n_events'].sum())} "
                f"T={int(sc['tire_hits'].sum())}/{int(sc['leak_tires'].sum())} "
                f"totFA={int(sc['ref_fa'].sum())} maxRate={float(sc['ref_fa_per_1000'].max()):.2f}pm"
            )

    print("\n--- Top 15 Feature Importance (T02_A3_XGBOD_Fleet_LOMO) ---")
    print(df_imp.head(15).to_string(index=False))
    LOGGER.info("T02/B02 completed in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
