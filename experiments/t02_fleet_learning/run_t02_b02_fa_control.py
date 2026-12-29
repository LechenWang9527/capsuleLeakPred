"""T02 / B02-R2: Cliff-Free Eligibility, Universal Physical Plausibility & Dual-Bound
Conformal FA Control under Strict 12-Fold LOMO-CV + 6-Machine OOT Control.

Motivated directly by the B02 read-only FA diagnostic (2026-12-29), which proved that
over 95% of T02_A3_XGBOD_Fleet_LOMO false alarms arose from two structural causes:
  1. Sub-physical deep-negative log-odds noise (cal_max collapsing to -5.2..-4.5 where
     non-thermal tree jitter triggers alarms on cycles with rise < 2.5C or excess < 1.5C);
  2. Scoring checkpoints deep inside an early-warming machine's normal unloading cliff
     (cp > 20s when bg_q95_at_tau >= 2.5C or bg_q95_look10 >= 5.0C), which also taught
     LightGBM a raw `tau_cp` shortcut that penalized quiet cold presses at 50-60s.

Zero machine-specific tuning. Zero target-machine leak labels in LOMO arms (F0-F3).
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

LOGGER = logging.getLogger("t02_b02_fa_ctrl")
LAKE_DIR = PROJECT_ROOT / "data" / "interim" / "t02_dataset"
OUT_DIR = EXP_DIR / "results"

# Universal pre-registered physical invariants (shared across all machines, zero per-machine tuning)
CLIFF_BG_Q95_MAX_C = 2.5
CLIFF_LOOK10_MAX_C = 5.0
PHYS_RISE_MIN_C = 2.5
PHYS_EXCESS_MIN_C = 1.5
UNLABELED_FIT_SPIKE_EXCLUDE_C = 15.0

# Drop raw clock shortcuts when training clock-invariant cliff-free fleet model
CLOCK_SHORTCUT_FEATURES: frozenset[str] = frozenset({"tau_cp", "t_quiet_s", "tau_minus_t_quiet"})


def compute_cliff_free_eligibility(X: np.ndarray, fnames: list[str]) -> np.ndarray:
    """Universal causal checkpoint eligibility: always allow cp <= 20s; for cp > 20s allow
    iff the machine's own rolling normal background has NOT entered an unloading cliff."""
    icp = fnames.index("tau_cp")
    ibg = fnames.index("bg_q95_at_tau")
    ilk = fnames.index("bg_q95_look10")
    cp = X[:, icp]
    bg = X[:, ibg]
    lk = X[:, ilk]
    quiet_late = np.isfinite(bg) & (bg < CLIFF_BG_Q95_MAX_C) & np.isfinite(lk) & (lk < CLIFF_LOOK10_MAX_C)
    return (cp <= 20.0) | quiet_late


def compute_physical_plausibility(X: np.ndarray, fnames: list[str]) -> np.ndarray:
    """Universal thermodynamic plausibility floor: steam/water leak cannot register <2.5C rise or <1.5C excess."""
    irm = fnames.index("rise_max_upto_tau")
    iex = fnames.index("excess_max_q95env")
    rm = X[:, irm]
    ex = X[:, iex]
    return np.isfinite(rm) & (rm >= PHYS_RISE_MIN_C) & np.isfinite(ex) & (ex >= PHYS_EXCESS_MIN_C)


def build_fast_training_dataset(
    lakes: dict[str, dict[str, Any]],
    train_machines: list[str],
    feature_names: list[str],
    col_indices: np.ndarray,
    *,
    cliff_free_only: bool = True,
    enable_cliff_aug: bool = True,
    allowed_cids_by_machine: dict[str, set[int]] | None = None,
    unlabeled_fit_target_machine: str | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast memory-lean training set builder (no W waveform copying).

    If `unlabeled_fit_target_machine` is set, adds ONLY that machine's strictly causal
    unlabeled `fit` split (`role == 'fit'`, ZERO label usage, excluding extreme spikes
    `rise_max_upto_tau >= 15C` so any unlabeled leak during fit does not poison negatives).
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
    y_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    for m in train_machines:
        lk = lakes[m]
        rcid = lk["row_cycle_idx"]
        X_all = lk["X"]
        is_leak = lk["cycle_is_leak"]
        is_ref = lk["cycle_is_ref"]
        near_buf = lk["cycle_near_leak_buf"]
        role = lk["cycle_split_role"]
        eids = lk["cycle_event_ids"]

        if allowed_cids_by_machine is not None and m in allowed_cids_by_machine:
            allow_set = allowed_cids_by_machine[m]
            cid_ok = np.fromiter((int(c) in allow_set for c in rcid), dtype=bool, count=len(rcid))
        else:
            cid_ok = np.ones(len(rcid), dtype=bool)

        elig_mask = compute_cliff_free_eligibility(X_all, feature_names) if cliff_free_only else np.ones(len(rcid), dtype=bool)

        neg_mask = cid_ok & elig_mask & is_ref[rcid] & (~near_buf[rcid]) & (role[rcid] != "excluded")
        n_neg = int(np.sum(neg_mask))
        if n_neg > 0:
            Xn = X_all[neg_mask]
            X_parts.append(Xn[:, col_indices])
            y_parts.append(np.zeros(n_neg, dtype=np.int32))
            w_parts.append(np.full(n_neg, 5000.0 / float(n_neg), dtype=np.float64))

            if enable_cliff_aug:
                # Near-boundary phase-jitter hard negatives inside eligible regime (15-20s boundary or cliff edge)
                if cliff_free_only:
                    cand = np.flatnonzero((Xn[:, i_cp] >= 15.0) & np.isfinite(Xn[:, i_lk10]) & (Xn[:, i_lk10] >= 2.0))
                else:
                    cand = np.flatnonzero(
                        (Xn[:, i_cp] > Xn[:, i_tq])
                        & np.isfinite(Xn[:, i_lk10])
                        & (Xn[:, i_lk10] >= 5.0)
                        & (Xn[:, i_bg95] >= 1.5)
                    )
                if cand.size > 0:
                    n_aug = min(1500, cand.size)
                    pick = rng.choice(cand, size=n_aug, replace=False)
                    Xa = Xn[pick].copy()
                    jit = rng.uniform(1.0, 3.0 if cliff_free_only else 4.5, size=n_aug).astype(np.float32)
                    Xa[:, i_rmax] = np.maximum(Xa[:, i_rmax], np.maximum(0.0, Xa[:, i_bg95]) + jit)
                    Xa[:, i_rat] = np.maximum(Xa[:, i_rat], np.maximum(0.0, Xa[:, i_bg95]) + jit)
                    Xa[:, i_exc] = np.maximum(Xa[:, i_exc], jit * 0.7 if cliff_free_only else jit)
                    Xa[:, i_zloc] = np.maximum(Xa[:, i_zloc], jit * 1.2)
                    X_parts.append(Xa[:, col_indices])
                    y_parts.append(np.zeros(n_aug, dtype=np.int32))
                    w_parts.append(np.full(n_aug, 800.0 / float(n_aug), dtype=np.float64))

        # Positive rows grouped by event (fast single pass)
        pos_cids = np.flatnonzero(is_leak & (role != "excluded"))
        if allowed_cids_by_machine is not None and m in allowed_cids_by_machine:
            allow_set = allowed_cids_by_machine[m]
            pos_cids = np.array([c for c in pos_cids if int(c) in allow_set], dtype=np.int64)
        pos_set = set(pos_cids.tolist())
        by_c: dict[int, list[int]] = {}
        for ri, c in enumerate(rcid):
            ci = int(c)
            if ci in pos_set and elig_mask[ri]:
                by_c.setdefault(ci, []).append(ri)

        ev_to_rows: dict[str, list[int]] = {}
        for c in pos_cids:
            r_idxs = by_c.get(int(c))
            if not r_idxs:
                continue
            eid = f"{m}::{eids[int(c)]}"
            act = [
                ri
                for ri in r_idxs
                if (np.isfinite(X_all[ri, i_exc]) and X_all[ri, i_exc] >= 1.5)
                or (np.isfinite(X_all[ri, i_zloc]) and X_all[ri, i_zloc] >= 3.0)
                or (np.isfinite(X_all[ri, i_fpz]) and X_all[ri, i_fpz] >= 3.0)
            ]
            if not act:
                act = [r_idxs[-1]]
            ev_to_rows.setdefault(eid, []).extend(act)

        for r_list in ev_to_rows.values():
            arr = np.asarray(r_list, dtype=np.int64)
            X_parts.append(X_all[arr][:, col_indices])
            y_parts.append(np.ones(len(arr), dtype=np.int32))
            w_parts.append(np.full(len(arr), 250.0 / float(len(arr)), dtype=np.float64))

    # Optional: target machine's own strictly-past UNLABELED fit split as negatives (ZERO target labels!)
    if unlabeled_fit_target_machine is not None:
        if unlabeled_fit_target_machine in train_machines:
            raise ValueError("unlabeled_fit_target_machine must NOT already be in train_machines")
        lk_t = lakes[unlabeled_fit_target_machine]
        rcid_t = lk_t["row_cycle_idx"]
        Xt = lk_t["X"]
        role_t = lk_t["cycle_split_role"]
        elig_t = compute_cliff_free_eligibility(Xt, feature_names) if cliff_free_only else np.ones(len(rcid_t), dtype=bool)
        # Strictly unlabeled: NEVER inspect is_leak / is_ref! Only exclude obvious extreme spikes >= 15C.
        rm_t = Xt[:, i_rmax]
        not_extreme = (~np.isfinite(rm_t)) | (rm_t < UNLABELED_FIT_SPIKE_EXCLUDE_C)
        fit_mask = (role_t[rcid_t] == "fit") & elig_t & not_extreme
        n_fit = int(np.sum(fit_mask))
        if n_fit > 0:
            X_parts.append(Xt[fit_mask][:, col_indices])
            y_parts.append(np.zeros(n_fit, dtype=np.int32))
            # Give target unlabeled fit split strong negative representation (same 5000.0 mass as 1 fleet machine)
            w_parts.append(np.full(n_fit, 5000.0 / float(n_fit), dtype=np.float64))

    return np.vstack(X_parts), np.concatenate(y_parts), np.concatenate(w_parts)


def train_lgbm_with_fleet_floor(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_te: np.ndarray,
    feat_sub_names: list[str],
    *,
    fleet_floor_quantile: float | None = 0.995,
    seed: int = 2026,
) -> tuple[np.ndarray, float]:
    """Train conservative regularized LightGBM and optionally compute a fleet-derived
    minimum score floor strictly on training negatives (zero target-machine leakage)."""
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
    raw_te = clf.predict(X_te, raw_score=True).astype(np.float64)

    floor_val = -math.inf
    if fleet_floor_quantile is not None:
        neg_scores = clf.predict(X_tr[y_tr == 0], raw_score=True).astype(np.float64)
        fin = neg_scores[np.isfinite(neg_scores)]
        if fin.size > 0:
            floor_val = float(np.quantile(fin, fleet_floor_quantile))
    return raw_te, floor_val


def evaluate_gated_scores(
    lake: dict[str, Any],
    row_scores: np.ndarray,
    feature_names: list[str],
    *,
    alpha: float = 0.005,
    apply_cliff_free_gate: bool = True,
    apply_physical_gate: bool = True,
    fleet_score_floor: float = -math.inf,
    cal_cids_override: np.ndarray | None = None,
    eval_cids_override: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Layer 3 per-machine Mondrian conformal replay with optional universal cliff-free
    eligibility, thermodynamic plausibility floor, and conservative dual-bound floor."""
    rcid = lake["row_cycle_idx"]
    rcp = lake["row_checkpoint_s"]
    X_all = lake["X"]
    split_role = lake["cycle_split_role"]
    recipes = lake["cycle_recipes"]
    is_ref = lake["cycle_is_ref"]
    is_leak = lake["cycle_is_leak"]
    ev_ids = lake["cycle_event_ids"]
    starts = lake["cycle_starts"]
    anch = lake["cycle_anchor_sec"]

    elig = compute_cliff_free_eligibility(X_all, feature_names) if apply_cliff_free_gate else np.ones(len(rcid), dtype=bool)
    phys = compute_physical_plausibility(X_all, feature_names) if apply_physical_gate else np.ones(len(rcid), dtype=bool)

    by_cid: dict[int, list[int]] = {}
    for ri, c in enumerate(rcid):
        if elig[ri]:
            by_cid.setdefault(int(c), []).append(ri)

    cal_cids = np.asarray(cal_cids_override, dtype=np.int64) if cal_cids_override is not None else np.flatnonzero(split_role == "cal")
    eval_cids = np.asarray(eval_cids_override, dtype=np.int64) if eval_cids_override is not None else np.flatnonzero(split_role == "eval")

    # 1. Calibrate Mondrian conformal threshold strictly on unlabeled `cal` eligible rows
    # Keep full continuous scores (NOT clamped by phys!) so cal quantile stays well-resolved.
    cal_scores: list[float] = []
    cal_recs: list[str] = []
    for c in cal_cids:
        idxs = by_cid.get(int(c))
        if not idxs:
            continue
        sv = row_scores[idxs]
        fin = sv[np.isfinite(sv)]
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

    # 2. Strictly causal online replay
    n_ev = len(eval_cids)
    scorable = np.zeros(n_ev, dtype=bool)
    alarms = np.zeros(n_ev, dtype=bool)
    first_tau = np.full(n_ev, np.nan, dtype=np.float64)

    for pos, c in enumerate(eval_cids):
        cid = int(c)
        rec = str(recipes[cid])
        thr_cal, _, _ = pol.get_threshold(rec)
        thr_eff = max(thr_cal, fleet_score_floor) if math.isfinite(thr_cal) else fleet_score_floor

        idxs = by_cid.get(cid)
        if not idxs:
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        sv = row_scores[idx_arr]
        cpv = rcp[idx_arr]
        pv = phys[idx_arr]
        fin_mask = np.isfinite(sv)
        if not np.any(fin_mask):
            pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
            continue

        scorable[pos] = True
        ms = float(np.max(sv[fin_mask]))

        hits = np.flatnonzero(fin_mask & pv & (sv > thr_eff)) if math.isfinite(thr_eff) else np.empty(0, dtype=int)
        al = hits.size > 0
        if al:
            first_tau[pos] = float(cpv[hits[0]])
        alarms[pos] = al
        pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    # 3. Metrics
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
    ft_hits = ev_hits = 0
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
    return summary, ev_rows


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((LAKE_DIR / "lake_manifest.json").read_text(encoding="utf-8"))
    fnames: list[str] = meta["feature_names"]
    machines_info = meta["machines"]
    all_machines = [m["machine"] for m in machines_info]
    cohort_map = {m["machine"]: m["cohort"] for m in machines_info}

    lakes: dict[str, dict[str, Any]] = {}
    for m in all_machines:
        z = np.load(LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=False)
        lakes[m] = {k: z[k] for k in z.files if k != "W"}

    idx_all = np.arange(len(fnames), dtype=np.int64)
    noclock_names = [fn for fn in fnames if fn not in CLOCK_SHORTCUT_FEATURES]
    idx_noclock = np.array([fnames.index(fn) for fn in noclock_names], dtype=np.int64)

    # Arms specification:
    # (name, col_idx, sub_names, train_cliff_free, eval_cliff_free, eval_phys, fleet_q, add_own_unlab_fit)
    arms = [
        ("F0_A3_Raw_Baseline", idx_all, fnames, False, False, False, None, False),
        ("F1_A3_InfGateOnly", idx_all, fnames, False, True, True, None, False),
        ("F2a_CliffFree_NoClock_FrozenLOMO", idx_noclock, noclock_names, True, True, True, None, False),
        ("F2b_CliffFree_DualBound_FrozenLOMO", idx_noclock, noclock_names, True, True, True, 0.995, False),
        ("F3_CliffFree_PlusOwnUnlabFit", idx_noclock, noclock_names, True, True, True, 0.995, True),
    ]

    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for arm_name, col_idx, sub_names, tr_cf, ev_cf, ev_phys, fl_q, use_own_fit in arms:
        ta = time.perf_counter()
        LOGGER.info("=== 12-Fold Strict LOMO-CV: %s ===", arm_name)
        for test_m in all_machines:
            tr_ms = [m for m in all_machines if m != test_m]
            X_tr, y_tr, w_tr = build_fast_training_dataset(
                lakes,
                tr_ms,
                fnames,
                col_idx,
                cliff_free_only=tr_cf,
                enable_cliff_aug=True,
                unlabeled_fit_target_machine=(test_m if use_own_fit else None),
                seed=2026,
            )
            lk_te = lakes[test_m]
            sc_te, fl_floor = train_lgbm_with_fleet_floor(
                X_tr, y_tr, w_tr, lk_te["X"][:, col_idx], sub_names,
                fleet_floor_quantile=fl_q, seed=2026,
            )
            srow, erows = evaluate_gated_scores(
                lk_te,
                sc_te,
                fnames,
                alpha=0.005,
                apply_cliff_free_gate=ev_cf,
                apply_physical_gate=ev_phys,
                fleet_score_floor=fl_floor,
            )
            srow["arm"] = arm_name
            srow["machine"] = test_m
            srow["cohort"] = cohort_map[test_m]
            srow["fleet_floor"] = round(fl_floor, 3) if math.isfinite(fl_floor) else None
            summary_rows.append(srow)
            for er in erows:
                er["arm"] = arm_name
                er["machine"] = test_m
                event_rows.append(er)
        LOGGER.info("  Done %s in %.1fs", arm_name, time.perf_counter() - ta)

    # 6-Machine OOT Control with the EXACT SAME CliffFree DualBound architecture
    LOGGER.info("=== 6-Machine Chronological OOT Control (CliffFree DualBound) ===")
    multi_ev_machines = ["CU109", "CU119", "CU308", "CU214", "CU215", "CU107"]
    oot_rows: list[dict[str, Any]] = []
    for m in multi_ev_machines:
        lk = lakes[m]
        days = lk["cycle_days"]
        is_leak = lk["cycle_is_leak"]
        eids = lk["cycle_event_ids"]
        role = lk["cycle_split_role"]

        ev_days = []
        for eid in sorted(set(eids[is_leak & (role == "eval")].tolist())):
            c0 = int(np.flatnonzero(eids == eid)[0])
            ev_days.append((int(days[c0]), eid))
        ev_days.sort()
        split_k = len(ev_days) // 2
        train_end_day = ev_days[split_k - 1][0] + 1
        cal_end_day = train_end_day + 3
        while cal_end_day < ev_days[split_k][0] and int(np.sum((days >= train_end_day) & (days < cal_end_day) & (~is_leak))) < 220:
            cal_end_day += 1
        if cal_end_day > ev_days[split_k][0]:
            cal_end_day = ev_days[split_k][0]
            train_end_day = max(5, cal_end_day - 3)

        own_tr_cids = set(np.flatnonzero((days < train_end_day) & (role != "excluded")).tolist())
        cal_cids_oot = np.flatnonzero((days >= train_end_day) & (days < cal_end_day) & (~is_leak))
        eval_cids_oot = np.flatnonzero((days >= cal_end_day) & (role == "eval"))
        if len(cal_cids_oot) < 100 or int(np.sum(is_leak[eval_cids_oot])) == 0:
            continue

        other_ms = [om for om in all_machines if om != m]

        # 1) Single-Machine Own Long History (with same CliffFree DualBound architecture)
        X_s, y_s, w_s = build_fast_training_dataset(
            lakes, [m], fnames, idx_noclock, cliff_free_only=True, enable_cliff_aug=True,
            allowed_cids_by_machine={m: own_tr_cids}, seed=2026,
        )
        sc_s, fl_s = train_lgbm_with_fleet_floor(X_s, y_s, w_s, lk["X"][:, idx_noclock], noclock_names, fleet_floor_quantile=0.995, seed=2026)
        r_s, _ = evaluate_gated_scores(lk, sc_s, fnames, alpha=0.005, apply_cliff_free_gate=True, apply_physical_gate=True, fleet_score_floor=fl_s, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot)

        # 2) Frozen Fleet LOMO (ZERO own leaks, ZERO own training rows)
        X_f, y_f, w_f = build_fast_training_dataset(
            lakes, other_ms, fnames, idx_noclock, cliff_free_only=True, enable_cliff_aug=True, seed=2026,
        )
        sc_f, fl_f = train_lgbm_with_fleet_floor(X_f, y_f, w_f, lk["X"][:, idx_noclock], noclock_names, fleet_floor_quantile=0.995, seed=2026)
        r_f, _ = evaluate_gated_scores(lk, sc_f, fnames, alpha=0.005, apply_cliff_free_gate=True, apply_physical_gate=True, fleet_score_floor=fl_f, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot)

        # 3) Fleet + Own Past History (labeled past events of m)
        allow_c = {om: set(range(len(lakes[om]["cycle_starts"]))) for om in other_ms}
        allow_c[m] = own_tr_cids
        X_c, y_c, w_c = build_fast_training_dataset(
            lakes, all_machines, fnames, idx_noclock, cliff_free_only=True, enable_cliff_aug=True,
            allowed_cids_by_machine=allow_c, seed=2026,
        )
        sc_c, fl_c = train_lgbm_with_fleet_floor(X_c, y_c, w_c, lk["X"][:, idx_noclock], noclock_names, fleet_floor_quantile=0.995, seed=2026)
        r_c, _ = evaluate_gated_scores(lk, sc_c, fnames, alpha=0.005, apply_cliff_free_gate=True, apply_physical_gate=True, fleet_score_floor=fl_c, cal_cids_override=cal_cids_oot, eval_cids_override=eval_cids_oot)

        for tag, rr in [
            ("SingleMachine_OwnLongHist_CF", r_s),
            ("Fleet_FrozenLOMO_CF", r_f),
            ("Fleet_Plus_OwnPast_CF", r_c),
        ]:
            rr["machine"] = m
            rr["arm"] = tag
            rr["split_days"] = f"tr<{train_end_day}|cal[{train_end_day},{cal_end_day})|ev>={cal_end_day}"
            rr["own_tr_pos_events"] = split_k
            oot_rows.append(rr)

    df_sum = pd.DataFrame(summary_rows)
    df_ev = pd.DataFrame(event_rows)
    df_oot = pd.DataFrame(oot_rows)
    df_sum.to_csv(OUT_DIR / "t02_b02_r2_fa_control_summary.csv", index=False)
    df_ev.to_csv(OUT_DIR / "t02_b02_r2_fa_control_events.csv", index=False)
    df_oot.to_csv(OUT_DIR / "t02_b02_r2_single_vs_fleet_oot.csv", index=False)

    print("\n================ 12-MACHINE STRICT LOMO-CV FA CONTROL ABLATION ================")
    for arm_name, *_ in arms:
        sub = df_sum[df_sum["arm"] == arm_name]
        ft = int(sub["first_hits"].sum())
        ev = int(sub["event_hits"].sum())
        ne = int(sub["n_events"].sum())
        th = int(sub["tire_hits"].sum())
        lt = int(sub["leak_tires"].sum())
        pass5 = int((sub["ref_fa_per_1000"] <= 5.0).sum())
        tot_fa = int(sub["ref_fa"].sum())
        max_fa = float(sub["ref_fa_per_1000"].max())
        worst_m = str(sub.loc[sub["ref_fa_per_1000"].idxmax(), "machine"])
        max_consec = int(sub["max_consec_fa"].max())
        sw50_tot = int(sub["switch_first50_fa"].sum())
        leg = sub[sub["cohort"] == "legacy_3"]
        leg_str = "/".join(str(int(x)) for x in leg["ref_fa"])
        b04 = sub[sub["cohort"] == "B04_batch02"]
        b04_ev = f"{int(b04['event_hits'].sum())}/{int(b04['n_events'].sum())}"
        b04_t = f"{int(b04['tire_hits'].sum())}/{int(b04['leak_tires'].sum())}"
        print(
            f"{arm_name:34s} | FT={ft:2d}/{ne} EV={ev:2d}/{ne} T={th:2d}/{lt} | "
            f"<=5pm={pass5:2d}/12 totFA={tot_fa:3d} max={max_fa:5.2f}({worst_m}) consec={max_consec:2d} sw50={sw50_tot:2d} | "
            f"leg3={leg_str:7s} B04b2={b04_ev},{b04_t}"
        )

    print("\n--- Per-Machine Detail: F2a & F2b & F3 ---")
    for arm_name in ["F2a_CliffFree_NoClock_FrozenLOMO", "F2b_CliffFree_DualBound_FrozenLOMO", "F3_CliffFree_PlusOwnUnlabFit"]:
        print(f"\n[{arm_name}]")
        sub = df_sum[df_sum["arm"] == arm_name]
        for _, r in sub.iterrows():
            print(
                f"  {r['machine']:5s} ({r['cohort']:18s}) FA={int(r['ref_fa']):2d}/{int(r['ref_scorable']):4d} "
                f"({r['ref_fa_per_1000']:5.2f}pm, cov={r['cov_pct']:5.2f}%, consec={int(r['max_consec_fa'])}, sw50={int(r['switch_first50_fa'])}) | "
                f"FT={r['first_tire_hit']:4s} EV={r['event_hit']:4s} T={r['tire_hit']:5s} tau={r['first_tau_med_s']}"
            )

    print("\n================ 6-MACHINE OOT CONTROL (CLIFF-FREE DUAL-BOUND) ================")
    for tag in ["SingleMachine_OwnLongHist_CF", "Fleet_FrozenLOMO_CF", "Fleet_Plus_OwnPast_CF"]:
        sub = df_oot[df_oot["arm"] == tag]
        print(
            f"{tag:30s} | FT={int(sub['first_hits'].sum()):2d}/{int(sub['n_events'].sum())} "
            f"EV={int(sub['event_hits'].sum()):2d}/{int(sub['n_events'].sum())} "
            f"T={int(sub['tire_hits'].sum()):2d}/{int(sub['leak_tires'].sum())} | "
            f"<=5pm={int((sub['ref_fa_per_1000'] <= 5.0).sum())}/{len(sub)} "
            f"totFA={int(sub['ref_fa'].sum()):3d} max={float(sub['ref_fa_per_1000'].max()):6.2f}pm"
        )
    print(df_oot[["machine", "arm", "ref_fa", "ref_fa_per_1000", "max_consec_fa", "first_tire_hit", "event_hit", "tire_hit"]].to_string(index=False))
    LOGGER.info("Completed all FA-control ablations in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
