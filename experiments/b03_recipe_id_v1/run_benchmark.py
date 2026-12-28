"""Comprehensive 5-machine B03 benchmark:
- Reuses existing 12/22 dynamic pressure exhaust anchor (pressure_exhaust_v1 Scheme B)
- Single-factor ablations across ALL 5 multi-recipe machines (CU914, CU920, CU214, CU421, CU511):
    M0               : Frozen H0 baseline ([450,800] anchor, single Fit, G1_local_T2)
    M0_SegB          : M0 + existing pressure_exhaust_v1 Scheme B ONLY
    R1_RecipeBucket  : M0_SegB + per-Recipe-ID dynamic threshold buckets + shrinkage + robust floor
    R2_Roll5d        : R1 + periodic 7-day QC-delayed (3d lag) sliding-window model refit (W_train=5d)
    R2_Roll7d        : R1 + periodic 7-day QC-delayed sliding-window model refit (W_train=7d)
    R2_Roll14d       : R1 + periodic 7-day QC-delayed sliding-window model refit (W_train=14d)
    R2_Drift14d      : R1 + drift-triggered / 14d-fallback QC-delayed model refit (W_train=14d)
    R2_Roll14d_Cool  : R2_Roll14d + strict cooling-drop guard (rejects non-warming cooling drops)
    R2_Roll14d_Floor : R2_Roll14d + physical 2.5C exhaust-rise guard
- Plus 4 pre-registered real-curve stress tests (Low->High shock, A->B->A restore,
  Quiet-recipe weak-leak sensitivity +3/+5/+8C, and Post-switch 5-tire leak anti-masking).

Strictly isolated under experiments/b03_recipe_id_v1/; zero modifications to src/, configs/, or snapshots.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"
CACHE_DIR = Path(
    os.environ.get(
        "B03_CACHE_DIR",
        str(PROJECT_ROOT / "data" / "interim" / "b03_cache"),
    )
)
OUT_DIR = EXP_DIR / "results"

for p in (str(EXP_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
from recipe_policy import RecipeBucketThresholdPolicy, replay_score_matrices_causal  # noqa: E402
from capsule_leak_pred.evaluation.h_timely_v5 import (  # noqa: E402
    _h0_matrix_max,
    _score_df_to_matrices,
    validate_v5_timing_config,
)
from capsule_leak_pred.evaluation.transfer_v3 import (  # noqa: E402
    FPCAR20FallbackScorerV3,
    _rt_lightweight_input,
    build_transfer_input_v3,
    fit_transfer_reference_v3,
    split_telemetry_and_labels_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import upgrade_transfer_input_v3_to_v4  # noqa: E402
import capsule_leak_pred.features.joint_inputs as snap_joint_inputs  # noqa: E402
import capsule_leak_pred.features.stage_selection as snap_stage_selection  # noqa: E402

LOGGER = logging.getLogger("b03_benchmark")
SECONDS_PER_DAY = 86400

MACHINE_CONFIGS = [
    {"machine": "CU914", "epoch_iso": "2026-11-15T00:00:00", "fit_end_day": 5, "cal_end_day": 8},
    {"machine": "CU920", "epoch_iso": "2026-11-25T00:00:00", "fit_end_day": 3, "cal_end_day": 6},
    {"machine": "CU214", "epoch_iso": "2026-11-15T00:00:00", "fit_end_day": 5, "cal_end_day": 8},
    {"machine": "CU421", "epoch_iso": "2026-11-15T00:00:00", "fit_end_day": 5, "cal_end_day": 8},
    {"machine": "CU511", "epoch_iso": "2026-11-15T00:00:00", "fit_end_day": 5, "cal_end_day": 8},
]

NON_PINHOLE_EVENTS: dict[str, dict[str, str]] = {
    "CU914": {
        "8545975314": "CU914_E1_1125",
        "8545975222": "CU914_E1_1125",
        "8545071012": "CU914_E1_1125",
        "8545071015": "CU914_E1_1125",
        "8545071014": "CU914_E1_1125",
    },
    "CU920": {},
    "CU214": {
        "8546450237": "CU214_E1_1203",
        "8547412768": "CU214_E2_1208",
        "8547418029": "CU214_E3_1212",
        "8547224463": "CU214_E4_1215",
        "8547224470": "CU214_E4_1215",
    },
    "CU421": {
        "8547193392": "CU421_E1_1216",
        "8547225307": "CU421_E1_1216",
        "8547193326": "CU421_E1_1216",
    },
    "CU511": {
        "8547560940": "CU511_E1_1214",
        "8547560936": "CU511_E1_1214",
        "8547560937": "CU511_E1_1214",
        "8547560935": "CU511_E1_1214",
    },
}

PINHOLE_ISOLATED: dict[str, set[str]] = {
    "CU511": {"8546592057"},
}


def load_existing_seg_b_detector() -> Any:
    """Load the verified 12/22 pressure_exhaust_v1 Scheme B detector directly from src/."""
    det_path = PROJECT_ROOT / "src" / "capsule_leak_pred" / "features" / "pressure_exhaust_v1.py"
    cfg_path = PROJECT_ROOT / "configs" / "pressure_exhaust_v1.yaml"
    spec = importlib.util.spec_from_file_location("b03_reused_pressure_exhaust_v1", det_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["b03_reused_pressure_exhaust_v1"] = mod
    spec.loader.exec_module(mod)
    return mod.make_detector("B", cfg_path=cfg_path)


@contextmanager
def bind_exhaust_detector(detector: Any | None) -> Iterator[None]:
    if detector is None:
        yield
        return
    old_s = snap_stage_selection._detect_causal_exhaust_anchor
    old_j = snap_joint_inputs._detect_causal_exhaust_anchor
    old_r = b02_run._detect_causal_exhaust_anchor
    snap_stage_selection._detect_causal_exhaust_anchor = detector
    snap_joint_inputs._detect_causal_exhaust_anchor = detector
    b02_run._detect_causal_exhaust_anchor = detector
    try:
        yield
    finally:
        snap_stage_selection._detect_causal_exhaust_anchor = old_s
        snap_joint_inputs._detect_causal_exhaust_anchor = old_j
        b02_run._detect_causal_exhaust_anchor = old_r


def load_machine_bundle(mcfg: dict[str, Any], core_cfg: dict[str, Any]) -> dict[str, Any]:
    m = mcfg["machine"]
    arrs = np.load(CACHE_DIR / f"{m}.npz")
    h0_ch = {
        "barcode": arrs["barcode"],
        "temp": arrs["temp"],
        "pressure": arrs["pressure"],
        "valve": arrs["valve"],
    }
    tel, cyc_bcs_int, _ = b02_run.build_telemetry_from_h0_channels(m, h0_ch, core_cfg, epoch_iso=mcfg["epoch_iso"])
    barcodes = np.array([f"{int(x):010d}" for x in cyc_bcs_int], dtype=object)

    # Extract prior-visible recipe at cycle start (forward-fill only from valid past non-zero recipe)
    rec_raw = arrs["recipe"]
    cyc_rec = []
    last_r = ""
    for s in tel.starts:
        rv = int(rec_raw[int(s)]) if int(s) < len(rec_raw) else 0
        if rv > 0:
            last_r = str(rv)
            cyc_rec.append(last_r)
        else:
            cyc_rec.append(last_r)
    recipes = np.array(cyc_rec, dtype=object)

    lk_map = NON_PINHOLE_EVENTS.get(m, {})
    pin_set = PINHOLE_ISOLATED.get(m, set())
    event_ids = np.array([lk_map.get(b, "") for b in barcodes], dtype=object)
    is_leak = event_ids != ""
    is_pin = np.array([b in pin_set for b in barcodes], dtype=bool)
    is_ref = (~is_leak) & (~is_pin)

    return {
        "machine": m,
        "mcfg": mcfg,
        "tel": tel,
        "barcodes": barcodes,
        "recipes": recipes,
        "event_ids": event_ids,
        "is_leak": is_leak,
        "is_pin": is_pin,
        "is_ref": is_ref,
        "faw": arrs["faw"],
    }


def score_cycles_with_fit(
    blind_tel: Any,
    anon_key: str,
    fold_id: int,
    fit_mask: np.ndarray,
    target_mask: np.ndarray,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit frozen FPCA+A strictly on fit_mask and return causal score matrices on target_mask."""
    orig_max_tau, _, _ = validate_v5_timing_config(v5_cfg)
    seed = int(v5_cfg["seed"])
    base_config_id = str(v5_cfg["baseline"]["config_id"])

    fref = fit_transfer_reference_v3(blind_tel, fit_mask, core_cfg, state_key=anon_key)
    fit_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=fit_mask,
            split_role="fit", fold_id=fold_id, include_observations=False,
        )
    )
    scorer = FPCAR20FallbackScorerV3(core_cfg)
    cfg_spec = next(c for c in scorer.list_configs() if c.config_id == base_config_id)
    fit_res = scorer.fit(_rt_lightweight_input(fit_in), cfg_spec, seed=seed)
    if not bool(fit_res.applicable):
        raise RuntimeError(f"FPCA fit not applicable: {fit_res.reason}")

    tgt_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(
            blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=target_mask,
            split_role="eval", fold_id=fold_id, include_observations=False,
        )
    )
    sc_df = scorer.score(_rt_lightweight_input(tgt_in), fit_res)
    cids = tgt_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    anch = tgt_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)
    sc_mat, val_mat, br_mat, _, _ = _score_df_to_matrices(sc_df, cids, anch, max_tau=orig_max_tau)
    return tgt_in.cycles, cids, anch, sc_mat, val_mat, br_mat


def compute_cycle_phys_features(temp: np.ndarray, anchor_sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal exhaust-window physical features per cycle:
    - rise20_c: max(T[t0..t0+20]) - median(T[t0-15..t0-5])
    - cool_drop_c: median(T[t0-60..t0-30]) - T[t0]
    """
    n = len(anchor_sec)
    rise20 = np.full(n, np.nan, dtype=np.float64)
    pre_drop = np.full(n, np.nan, dtype=np.float64)
    L = len(temp)
    for i, a in enumerate(anchor_sec):
        if not np.isfinite(a):
            continue
        t0 = int(a)
        if t0 < 15 or t0 >= L:
            continue
        b_seg = temp[max(0, t0 - 15) : max(0, t0 - 4)]
        p_seg = temp[t0 : min(L, t0 + 21)]
        if np.any(np.isfinite(b_seg)) and np.any(np.isfinite(p_seg)):
            tb = float(np.nanmedian(b_seg))
            rise20[i] = float(np.nanmax(p_seg) - tb)
        p60 = temp[max(0, t0 - 60) : max(0, t0 - 29)]
        if np.any(np.isfinite(p60)) and np.isfinite(temp[t0]):
            pre_drop[i] = float(np.nanmedian(p60) - float(temp[t0]))
    return rise20, pre_drop


def summarize_eval(
    machine: str,
    arm: str,
    bundle: dict[str, Any],
    eval_cids: np.ndarray,
    out: dict[str, np.ndarray],
    recipes_eval: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    is_leak = bundle["is_leak"][eval_cids]
    is_ref = bundle["is_ref"][eval_cids]
    ev_ids = bundle["event_ids"][eval_cids]
    starts = bundle["tel"].starts[eval_cids]

    sc = out["scorable"]
    al = out["alarm"]
    thr = out["threshold"]
    ms = out["max_score"]

    ref_total = int(np.sum(is_ref))
    ref_sc = int(np.sum(is_ref & sc))
    ref_fa = int(np.sum(is_ref & sc & al))
    fa_rate = round(1000.0 * ref_fa / max(ref_sc, 1), 4)
    cov_pct = round(100.0 * ref_sc / max(ref_total, 1), 2)

    uniq_evs = sorted(set(ev_ids[is_leak].tolist()))
    first_hits, ev_hits = 0, 0
    tire_hits = int(np.sum(is_leak & al))
    leak_tires = int(np.sum(is_leak))
    for eid in uniq_evs:
        idx = np.flatnonzero(ev_ids == eid)
        idx = idx[np.argsort(starts[idx])]
        if bool(al[idx[0]]):
            first_hits += 1
        if bool(np.any(al[idx])):
            ev_hits += 1

    # Median threshold tightness ratio across ref scorable cycles: median(thr) / max(P95(score), 0.1)
    rec_rows = []
    tight_ratios = []
    for rec in pd.unique(recipes_eval):
        rm = is_ref & (recipes_eval == rec)
        rm_sc = rm & sc
        if int(np.sum(rm)) == 0:
            continue
        r_fa = int(np.sum(rm_sc & al))
        r_sc_n = int(np.sum(rm_sc))
        p95 = float(np.nanquantile(ms[rm_sc], 0.95)) if r_sc_n >= 10 else np.nan
        t_med = float(np.nanmedian(thr[rm_sc])) if r_sc_n > 0 else np.nan
        ratio = round(t_med / max(p95, 0.2), 2) if (np.isfinite(p95) and np.isfinite(t_med)) else None
        if ratio is not None and r_sc_n >= 50:
            tight_ratios.append(ratio)
        rec_rows.append({
            "machine": machine,
            "arm": arm,
            "recipe": str(rec),
            "ref_total": int(np.sum(rm)),
            "ref_scorable": r_sc_n,
            "ref_fa": r_fa,
            "ref_fa_per_1000": round(1000.0 * r_fa / max(r_sc_n, 1), 3) if r_sc_n else None,
            "sc_p95": round(p95, 3) if np.isfinite(p95) else None,
            "thr_med": round(t_med, 3) if np.isfinite(t_med) else None,
            "thr_to_p95_ratio": ratio,
        })

    row = {
        "machine": machine,
        "arm": arm,
        "eval_cycles": len(eval_cids),
        "events": len(uniq_evs),
        "first_tire_hit": f"{first_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "event_hit": f"{ev_hits}/{len(uniq_evs)}" if uniq_evs else "-",
        "tire_hit": f"{tire_hits}/{leak_tires}" if leak_tires else "-",
        "ref_total": ref_total,
        "ref_scorable": ref_sc,
        "cov_pct": cov_pct,
        "ref_fa": ref_fa,
        "ref_fa_per_1000": fa_rate,
        "thr_med": round(float(np.nanmedian(thr[is_ref & sc])), 3) if ref_sc else None,
        "thr_p95_ratio_med": round(float(np.median(tight_ratios)), 2) if tight_ratios else None,
    }
    return row, rec_rows


def run_rolling_refit_arm(
    bundle: dict[str, Any],
    fold_id: int,
    core_cfg: dict[str, Any],
    v5_cfg: dict[str, Any],
    init_cache: dict[str, Any],
    *,
    w_train_days: int,
    refit_every_days: int,
    qc_delay_days: int = 3,
    drift_trigger_mult: float | None = None,
    cool_guard: bool = False,
    rise_floor_c: float | None = None,
    per_recipe_fit_only: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    """Strictly causal rolling fresh-blood model refit with QC-delay + Fit/Cal separation.

    Zero future label leakage: BOTH new_fit and new_cal are restricted strictly to
    days < (D - qc_delay_days), where FC60 QC results have already arrived in reality.
    Boundary-straddling cycles across fit_hi and cal_hi are strictly excluded.
    """
    mcfg = bundle["mcfg"]
    tel = bundle["tel"]
    days = tel.days
    cal_end = int(mcfg["cal_end_day"])
    anon_key = f"F{fold_id}_TGT"
    blind_tel, _ = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
    seconds = len(blind_tel.pressure)

    eval_cids_all = init_cache["eval_cids"]
    eval_days_all = days[eval_cids_all]

    # Active model state initialized identically from pre-registered initial Fit + Cal
    cur_eval_smat = init_cache["eval_smat"].copy()
    cur_eval_vmat = init_cache["eval_vmat"].copy()
    cur_eval_bmat = init_cache["eval_bmat"].copy()
    cur_eval_anch = init_cache["eval_anch"].copy()

    pol = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
    pol.seed_from_calibration(init_cache["cal_max"], bundle["recipes"][init_cache["cal_cids"]])
    init_floor = pol.machine_floor_h0

    n_ev = len(eval_cids_all)
    scorable = np.zeros(n_ev, dtype=bool)
    max_score = np.full(n_ev, np.nan, dtype=np.float64)
    thresholds = np.full(n_ev, np.nan, dtype=np.float64)
    alarms = np.zeros(n_ev, dtype=bool)
    first_tau = np.full(n_ev, np.nan, dtype=np.float64)
    first_branch = np.full(n_ev, "", dtype=object)
    modes = np.full(n_ev, "", dtype=object)

    refit_log: list[dict[str, Any]] = []
    last_refit_day = cal_end
    fitted_recipes: set[str] = set()
    init_recs = bundle["recipes"][init_cache["cal_cids"]]
    if len(init_recs):
        fitted_recipes.add(str(pd.Series(init_recs).mode().iloc[0]))

    rise20_all, predrop_all = compute_cycle_phys_features(tel.temp, cur_eval_anch)
    cid_to_pos = {int(c): idx for idx, c in enumerate(eval_cids_all)}
    eval_cid_mask = np.isin(np.arange(len(days)), eval_cids_all)

    def _exclude_straddling(mask: np.ndarray, boundary_day: int) -> np.ndarray:
        out_m = mask.copy()
        bsec = int(boundary_day) * SECONDS_PER_DAY
        for i in np.flatnonzero(out_m):
            st, _ = b02_run._cycle_straddles_boundary(
                blind_tel.pressure, blind_tel.starts, int(i), bsec, seconds, core_cfg
            )
            if st:
                out_m[i] = False
        return out_m

    uniq_days = sorted(set(eval_days_all.tolist()))
    for d in uniq_days:
        qc_cutoff = d - int(qc_delay_days)
        do_refit = False
        trig_reason = ""
        new_fit_m = np.zeros(len(days), dtype=bool)
        new_cal_m = np.zeros(len(days), dtype=bool)
        fit_desc = ""

        if per_recipe_fit_only:
            # Check if today's active recipe has NOT yet got its own dedicated FPCA model,
            # AND has >= 420 QC-verified clean cycles strictly before qc_cutoff (fit >= 210 + cal >= 210)
            day_pos_peek = np.flatnonzero(eval_days_all == d)
            if day_pos_peek.size > 0:
                cur_rec = str(bundle["recipes"][int(eval_cids_all[day_pos_peek[0]])])
                if cur_rec and cur_rec not in fitted_recipes and qc_cutoff > 0:
                    cand_idx = np.flatnonzero(
                        bundle["is_ref"] & (bundle["recipes"] == cur_rec) & (days < qc_cutoff)
                    )
                    if cand_idx.size >= 420:
                        # Split strictly chronologically: earlier half for Fit, latest 220 for disjoint Cal
                        cal_idx = cand_idx[-220:]
                        fit_idx = cand_idx[:-220]
                        if fit_idx.size >= 200:
                            new_fit_m[fit_idx] = True
                            new_cal_m[cal_idx] = True
                            do_refit = True
                            trig_reason = f"new_recipe_dedicated_fit:{cur_rec}"
                            fit_desc = f"rec={cur_rec}[n_fit={fit_idx.size},n_cal={cal_idx.size}]"
        else:
            do_periodic = (d - last_refit_day) >= int(refit_every_days)
            do_drift = False
            if drift_trigger_mult is not None and (d - last_refit_day) >= 4:
                cur_thr = pol._machine_prior_threshold()
                if math.isfinite(cur_thr) and math.isfinite(init_floor) and init_floor > 0:
                    if cur_thr > float(drift_trigger_mult) * init_floor:
                        do_drift = True
            if (do_periodic or do_drift) and qc_cutoff >= 6:
                cal_hi = qc_cutoff
                cal_lo = cal_hi - 3
                clean_global = bundle["is_ref"]
                while cal_lo > 2 and int(np.sum(clean_global & (days >= cal_lo) & (days < cal_hi))) < 215:
                    cal_lo -= 1
                fit_hi = cal_lo
                fit_lo = max(0, fit_hi - int(w_train_days))
                new_fit_m = _exclude_straddling(clean_global & (days >= fit_lo) & (days < fit_hi), fit_hi)
                new_cal_m = _exclude_straddling(clean_global & (days >= cal_lo) & (days < cal_hi), cal_hi)
                if int(np.sum(new_fit_m)) >= 180 and int(np.sum(new_cal_m)) >= 205:
                    do_refit = True
                    trig_reason = "drift" if do_drift else "periodic"
                    fit_desc = f"fit[{fit_lo},{fit_hi})_cal[{cal_lo},{cal_hi})"

        if do_refit:
            try:
                rem_m = new_cal_m | ((days >= d) & eval_cid_mask)
                _, r_cids, r_anch, r_smat, r_vmat, r_bmat = score_cycles_with_fit(
                    blind_tel, anon_key, fold_id, new_fit_m, rem_m, core_cfg, v5_cfg
                )
                r_max = _h0_matrix_max(r_smat, r_vmat)
                is_nc = np.isin(r_cids, np.flatnonzero(new_cal_m))
                nc_scores = r_max[is_nc]
                nc_fin = np.isfinite(nc_scores)
                if int(np.sum(nc_fin)) >= 199:
                    new_pol = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
                    new_pol.seed_from_calibration(nc_scores[nc_fin], bundle["recipes"][r_cids[is_nc][nc_fin]])
                    pol = new_pol
                    init_floor = pol.machine_floor_h0
                    last_refit_day = d
                    if per_recipe_fit_only and ":" in trig_reason:
                        fitted_recipes.add(trig_reason.split(":", 1)[1])
                    for j, rc_id in enumerate(r_cids):
                        pos = cid_to_pos.get(int(rc_id))
                        if pos is not None and days[int(rc_id)] >= d:
                            cur_eval_smat[pos] = r_smat[j]
                            cur_eval_vmat[pos] = r_vmat[j]
                            cur_eval_bmat[pos] = r_bmat[j]
                            cur_eval_anch[pos] = r_anch[j]
                    refit_log.append({
                        "day": int(d),
                        "trigger": trig_reason,
                        "window": fit_desc,
                        "fit_n": int(np.sum(new_fit_m)),
                        "cal_n": int(np.sum(nc_fin)),
                        "new_floor": round(float(pol.machine_floor_h0), 3),
                    })
            except Exception as exc:
                refit_log.append({"day": int(d), "trigger": f"failed:{trig_reason}", "reason": str(exc)})

        # Score all cycles on day d causally
        day_pos = np.flatnonzero(eval_days_all == d)
        for pos in day_pos:
            cid = int(eval_cids_all[pos])
            rec = bundle["recipes"][cid]
            thr, mode, _ = pol.get_threshold(rec)
            thresholds[pos] = thr
            modes[pos] = mode

            row_v = cur_eval_vmat[pos]
            row_s = cur_eval_smat[pos]
            fin_vals = row_s[row_v & np.isfinite(row_s)]
            if fin_vals.size == 0:
                scorable[pos] = False
                pol.update_after_cycle(recipe_id=rec, cycle_score=float("nan"), scorable=False, alarm=False)
                continue

            scorable[pos] = True
            ms = float(np.max(fin_vals))
            max_score[pos] = ms

            allow = True
            r20 = rise20_all[pos]
            pd_v = predrop_all[pos]
            if cool_guard and np.isfinite(r20):
                if r20 <= 0.5 or (np.isfinite(pd_v) and pd_v >= 4.0 and r20 < 3.0):
                    allow = False
            if rise_floor_c is not None and np.isfinite(r20):
                if r20 < float(rise_floor_c):
                    allow = False

            al = False
            if allow and math.isfinite(thr):
                hits = np.flatnonzero(row_v & np.isfinite(row_s) & (row_s > thr))
                if hits.size > 0:
                    al = True
                    th = int(hits[0])
                    first_tau[pos] = float(th)
                    first_branch[pos] = str(cur_eval_bmat[pos, th])
            alarms[pos] = al
            pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)

    return eval_cids_all, {
        "cycle_idx": eval_cids_all,
        "scorable": scorable,
        "max_score": max_score,
        "threshold": thresholds,
        "alarm": alarms,
        "first_tau": first_tau,
        "first_branch": first_branch,
        "mode": modes,
    }, refit_log


def run_stress_tests(
    bundles: dict[str, dict[str, Any]],
    segb_eval_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run all 4 pre-registered real-curve counterfactual stress tests from B03/PLAN.md."""
    stress: dict[str, Any] = {}

    # --- Stress 1: Low->High Cold Shock (CU914 early clean 138574 thr=1.23 -> 164045) ---
    b914 = bundles["CU914"]
    c914 = segb_eval_cache["CU914"]
    cal_sc_914 = c914["cal_max"]
    cal_rec_914 = b914["recipes"][c914["cal_cids"]]
    ev_cids = c914["eval_cids"]
    ev_recs = b914["recipes"][ev_cids]
    idx_164 = np.flatnonzero((ev_recs == "164045") & b914["is_ref"][ev_cids])
    smat_164 = c914["eval_smat"][idx_164]
    vmat_164 = c914["eval_vmat"][idx_164]

    p_m0 = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
    p_m0.seed_from_calibration(cal_sc_914, None)
    o_m0 = replay_score_matrices_causal(p_m0, cycle_idx=ev_cids[idx_164], recipes=["164045"] * len(idx_164), score_mat=smat_164, valid_mat=vmat_164)

    p_r1 = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
    p_r1.seed_from_calibration(cal_sc_914, cal_rec_914)
    o_r1 = replay_score_matrices_causal(p_r1, cycle_idx=ev_cids[idx_164], recipes=["164045"] * len(idx_164), score_mat=smat_164, valid_mat=vmat_164)

    # Also test R1 with conservative cold-start guard (cold_start_floor_mult=2.0) to show anti-deadlock effect
    p_r1g = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True, cold_start_floor_mult=2.0)
    p_r1g.seed_from_calibration(cal_sc_914, cal_rec_914)
    o_r1g = replay_score_matrices_causal(p_r1g, cycle_idx=ev_cids[idx_164], recipes=["164045"] * len(idx_164), score_mat=smat_164, valid_mat=vmat_164)

    stress["stress1_low_to_high_shock_CU914_138574_to_164045"] = {
        "n_164045_scorable": int(np.sum(o_m0["scorable"])),
        "M0_first50_fa": int(np.sum(o_m0["alarm"][:50])),
        "M0_total_fa": int(np.sum(o_m0["alarm"])),
        "M0_end_thr": round(float(o_m0["threshold"][-1]), 3),
        "R1_first50_fa": int(np.sum(o_r1["alarm"][:50])),
        "R1_total_fa": int(np.sum(o_r1["alarm"])),
        "R1_end_thr": round(float(o_r1["threshold"][-1]), 3),
        "R1_coldguard2x_first50_fa": int(np.sum(o_r1g["alarm"][:50])),
        "R1_coldguard2x_total_fa": int(np.sum(o_r1g["alarm"])),
        "R1_coldguard2x_end_thr": round(float(o_r1g["threshold"][-1]), 3),
    }

    # --- Stress 2: A -> B -> A Recurring Recipe Return (CU914: 138574 -> 164045 -> early clean 138574) ---
    idx_138_clean = np.flatnonzero((ev_recs == "138574") & b914["is_ref"][ev_cids])[:200]
    comb_idx = np.concatenate([idx_164, idx_138_clean])
    comb_recs = ["164045"] * len(idx_164) + ["138574"] * len(idx_138_clean)
    smat_c = c914["eval_smat"][comb_idx]
    vmat_c = c914["eval_vmat"][comb_idx]

    p_m0_aba = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
    p_m0_aba.seed_from_calibration(cal_sc_914, None)
    # Pre-push M0 threshold high via late 164045/158984 scores
    o_m0_aba = replay_score_matrices_causal(p_m0_aba, cycle_idx=np.arange(len(comb_idx)), recipes=comb_recs, score_mat=smat_c, valid_mat=vmat_c)

    p_r1_aba = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True, cold_start_floor_mult=2.0)
    p_r1_aba.seed_from_calibration(cal_sc_914, cal_rec_914)
    o_r1_aba = replay_score_matrices_causal(p_r1_aba, cycle_idx=np.arange(len(comb_idx)), recipes=comb_recs, score_mat=smat_c, valid_mat=vmat_c)

    ret_start = len(idx_164)
    stress["stress2_ABA_return_CU914"] = {
        "M0_thr_before_return": round(float(o_m0_aba["threshold"][ret_start - 1]), 3),
        "M0_thr_at_return_cycle1": round(float(o_m0_aba["threshold"][ret_start]), 3),
        "M0_return_fa": int(np.sum(o_m0_aba["alarm"][ret_start:])),
        "R1_thr_before_return": round(float(o_r1_aba["threshold"][ret_start - 1]), 3),
        "R1_thr_at_return_cycle1": round(float(o_r1_aba["threshold"][ret_start]), 3),
        "R1_return_mode": str(o_r1_aba["mode"][ret_start]),
        "R1_return_fa": int(np.sum(o_r1_aba["alarm"][ret_start:])),
    }

    # --- Stress 3: Quiet-Recipe Weak-Leak Sensitivity (CU920 158301/160071 & CU214 165778) ---
    # Check what score level (+1.5, +3.0, +5.0, +10.0) gets detected under M0 vs R1 threshold!
    weak_res = {}
    for m, rec_tgt in [("CU920", "158301"), ("CU920", "160071"), ("CU214", "165778")]:
        b = bundles[m]
        c = segb_eval_cache[m]
        ec = c["eval_cids"]
        er = b["recipes"][ec]
        # Get M0 and R1 thresholds on that recipe
        pm0 = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
        pm0.seed_from_calibration(c["cal_max"], None)
        om0 = replay_score_matrices_causal(pm0, cycle_idx=ec, recipes=er, score_mat=c["eval_smat"], valid_mat=c["eval_vmat"])

        pr1 = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
        pr1.seed_from_calibration(c["cal_max"], b["recipes"][c["cal_cids"]])
        or1 = replay_score_matrices_causal(pr1, cycle_idx=ec, recipes=er, score_mat=c["eval_smat"], valid_mat=c["eval_vmat"])

        mask = (er == rec_tgt) & b["is_ref"][ec] & om0["scorable"]
        t_m0 = float(np.nanmedian(om0["threshold"][mask]))
        t_r1 = float(np.nanmedian(or1["threshold"][mask]))
        # Compare against injected anomaly scores [1.5, 3.0, 5.0, 10.0, 25.0]
        hits_m0 = {f"score_{s}": round(100.0 * float(np.mean(s > om0["threshold"][mask])), 1) for s in (1.5, 3.0, 5.0, 10.0, 25.0)}
        hits_r1 = {f"score_{s}": round(100.0 * float(np.mean(s > or1["threshold"][mask])), 1) for s in (1.5, 3.0, 5.0, 10.0, 25.0)}
        weak_res[f"{m}_{rec_tgt}"] = {
            "M0_thr_med": round(t_m0, 3),
            "R1_thr_med": round(t_r1, 3),
            "thr_reduction_pct": round(100.0 * (1.0 - t_r1 / max(t_m0, 1e-6)), 1),
            "M0_detect_pct": hits_m0,
            "R1_detect_pct": hits_r1,
        }
    stress["stress3_quiet_recipe_weak_leak_sensitivity"] = weak_res

    # --- Stress 4: Anti-Masking 5 Consecutive Leaks Right After New Recipe Switch ---
    b920 = bundles["CU920"]
    c920 = segb_eval_cache["CU920"]
    ec920 = c920["eval_cids"]
    er920 = b920["recipes"][ec920]
    idx_163 = np.flatnonzero(er920 == "163525")[:60]
    smat_inj = c920["eval_smat"][idx_163].copy()
    vmat_inj = c920["eval_vmat"][idx_163].copy()
    # Inject 5 consecutive leaks (score=25..35) at cycles 5..9 of brand-new recipe 163525
    for k, val in enumerate([25.0, 32.0, 28.0, 35.0, 22.0], start=5):
        smat_inj[k, 10] = val
        vmat_inj[k, 10] = True
    pr1_am = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
    pr1_am.seed_from_calibration(c920["cal_max"], b920["recipes"][c920["cal_cids"]])
    o_am = replay_score_matrices_causal(
        pr1_am, cycle_idx=ec920[idx_163], recipes=["163525"] * len(idx_163), score_mat=smat_inj, valid_mat=vmat_inj
    )
    stress["stress4_anti_masking_CU920_new_recipe_163525"] = {
        "injected_5_tires_hit": int(np.sum(o_am["alarm"][5:10])),
        "quarantined_in_bucket": int(pr1_am.buckets["163525"].quarantined_n),
        "max_admitted_score_in_bucket": round(max(pr1_am.buckets["163525"].clean_scores), 3),
        "passed": bool(np.sum(o_am["alarm"][5:10]) == 5 and max(pr1_am.buckets["163525"].clean_scores) < 5.0),
    }

    return stress


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs, _ = b02_run.load_snapshot_configs(B02_DIR / "snapshot")
    core_cfg = cfgs["joint_core.yaml"]
    v5_cfg = cfgs["h_timely_v5.yaml"]
    seg_b = load_existing_seg_b_detector()

    bundles = {m["machine"]: load_machine_bundle(m, core_cfg) for m in MACHINE_CONFIGS}
    all_summary_rows = []
    all_recipe_rows = []
    segb_eval_cache: dict[str, dict[str, Any]] = {}
    refit_logs: dict[str, Any] = {}

    for fold_id, mcfg in enumerate(MACHINE_CONFIGS, start=1):
        m = mcfg["machine"]
        b = bundles[m]
        tel = b["tel"]
        days = tel.days
        fit_end = int(mcfg["fit_end_day"])
        cal_end = int(mcfg["cal_end_day"])
        anon_key = f"F{fold_id}_TGT"
        blind_tel, _ = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
        LOGGER.info("=== Benchmarking %s ===", m)

        # ---- Arm 1: M0 (Frozen H0 old [450,800] anchor) ----
        with bind_exhaust_detector(None):
            fit_m0, _, post_m0, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, post_cids0, _, post_smat0, post_vmat0, post_bmat0 = score_cycles_with_fit(
                blind_tel, anon_key, fold_id, fit_m0, post_m0, core_cfg, v5_cfg
            )
            post_max0 = _h0_matrix_max(post_smat0, post_vmat0)
            cal_sel0 = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, post_cids0, post_max0,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            ev_sub0 = cal_sel0["eval_submask"]
            ec0 = post_cids0[ev_sub0]
            pol_m0 = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
            pol_m0.seed_from_calibration(post_max0[cal_sel0["cal_submask"]], None)
            out_m0 = replay_score_matrices_causal(
                pol_m0, cycle_idx=ec0, recipes=b["recipes"][ec0],
                score_mat=post_smat0[ev_sub0], valid_mat=post_vmat0[ev_sub0], branch_mat=post_bmat0[ev_sub0],
            )
            row, rrows = summarize_eval(m, "M0_frozen_H0", b, ec0, out_m0, b["recipes"][ec0])
            all_summary_rows.append(row)
            all_recipe_rows.extend(rrows)

        # ---- Arms 2 & 3: SegB (reusing existing 12/22 pressure_exhaust_v1 Scheme B) ----
        with bind_exhaust_detector(seg_b):
            fit_mb, _, post_mb, _ = b02_run.partition_fit_and_post_fit(
                blind_tel.pressure, blind_tel.starts, days, fit_end, len(blind_tel.pressure), core_cfg
            )
            _, post_cidsb, post_anchb, post_smatb, post_vmatb, post_bmatb = score_cycles_with_fit(
                blind_tel, anon_key, fold_id, fit_mb, post_mb, core_cfg, v5_cfg
            )
            post_maxb = _h0_matrix_max(post_smatb, post_vmatb)
            cal_selb = b02_run.select_calibration_split(
                blind_tel.pressure, blind_tel.starts, days, post_cidsb, post_maxb,
                cal_end, len(blind_tel.pressure), core_cfg, int(v5_cfg["calibration"]["min_cal_rank_n"]),
            )
            cal_subb = cal_selb["cal_submask"]
            ev_subb = cal_selb["eval_submask"]
            ecb = post_cidsb[ev_subb]
            segb_eval_cache[m] = {
                "cal_cids": post_cidsb[cal_subb],
                "cal_max": post_maxb[cal_subb],
                "eval_cids": ecb,
                "eval_smat": post_smatb[ev_subb],
                "eval_vmat": post_vmatb[ev_subb],
                "eval_bmat": post_bmatb[ev_subb],
                "eval_anch": post_anchb[ev_subb],
            }

            # Arm 2: M0 + SegB ONLY
            pol_sb = RecipeBucketThresholdPolicy(enable_recipe_buckets=False, robust_cal_floor=False)
            pol_sb.seed_from_calibration(post_maxb[cal_subb], None)
            out_sb = replay_score_matrices_causal(
                pol_sb, cycle_idx=ecb, recipes=b["recipes"][ecb],
                score_mat=post_smatb[ev_subb], valid_mat=post_vmatb[ev_subb], branch_mat=post_bmatb[ev_subb],
            )
            row, rrows = summarize_eval(m, "M0_plus_SegB", b, ecb, out_sb, b["recipes"][ecb])
            all_summary_rows.append(row)
            all_recipe_rows.extend(rrows)

            # Arm 3: R1 (SegB + RecipeBucketThresholdPolicy + robust cal floor)
            pol_r1 = RecipeBucketThresholdPolicy(enable_recipe_buckets=True, robust_cal_floor=True)
            pol_r1.seed_from_calibration(post_maxb[cal_subb], b["recipes"][post_cidsb[cal_subb]])
            out_r1 = replay_score_matrices_causal(
                pol_r1, cycle_idx=ecb, recipes=b["recipes"][ecb],
                score_mat=post_smatb[ev_subb], valid_mat=post_vmatb[ev_subb], branch_mat=post_bmatb[ev_subb],
            )
            row, rrows = summarize_eval(m, "R1_SegB_RecipeBucket", b, ecb, out_r1, b["recipes"][ecb])
            all_summary_rows.append(row)
            all_recipe_rows.extend(rrows)

            # Save R1 per-cycle trace for plotting
            pd.DataFrame({
                "machine": m,
                "cycle_idx": ecb,
                "day": days[ecb],
                "recipe": b["recipes"][ecb],
                "is_leak": b["is_leak"][ecb],
                "is_ref": b["is_ref"][ecb],
                "m0_sb_thr": out_sb["threshold"],
                "m0_sb_alarm": out_sb["alarm"],
                "r1_score": out_r1["max_score"],
                "r1_thr": out_r1["threshold"],
                "r1_alarm": out_r1["alarm"],
                "r1_mode": out_r1["mode"],
            }).to_csv(OUT_DIR / f"{m}_r1_vs_m0_trace.csv", index=False, encoding="utf-8-sig")

            # ---- Arms 4–10: Dedicated Per-Recipe FPCA + Rolling Fresh-Blood Model Refit + Guards ----
            refit_specs = [
                ("R2_PerRecipeFPCA", dict(w_train_days=7, refit_every_days=999, per_recipe_fit_only=True)),
                ("R3_Roll5d_every7d", dict(w_train_days=5, refit_every_days=7, drift_trigger_mult=None)),
                ("R3_Roll7d_every7d", dict(w_train_days=7, refit_every_days=7, drift_trigger_mult=None)),
                ("R3_Roll14d_every7d", dict(w_train_days=14, refit_every_days=7, drift_trigger_mult=None)),
                ("R3_Drift_or_14d_W14d", dict(w_train_days=14, refit_every_days=14, drift_trigger_mult=2.0)),
                ("R3_Roll14d_CoolGuard", dict(w_train_days=14, refit_every_days=7, cool_guard=True)),
                ("R3_Roll14d_RiseFloor2p5C", dict(w_train_days=14, refit_every_days=7, cool_guard=True, rise_floor_c=2.5)),
            ]
            refit_logs[m] = {}
            for arm_name, kw in refit_specs:
                ec_r, out_r, rlog = run_rolling_refit_arm(b, fold_id, core_cfg, v5_cfg, segb_eval_cache[m], **kw)
                row, rrows = summarize_eval(m, arm_name, b, ec_r, out_r, b["recipes"][ec_r])
                all_summary_rows.append(row)
                all_recipe_rows.extend(rrows)
                refit_logs[m][arm_name] = rlog
                if arm_name in ("R2_PerRecipeFPCA", "R3_Roll14d_every7d", "R3_Roll14d_RiseFloor2p5C"):
                    pd.DataFrame({
                        "machine": m,
                        "cycle_idx": ec_r,
                        "day": days[ec_r],
                        "recipe": b["recipes"][ec_r],
                        "is_leak": b["is_leak"][ec_r],
                        "is_ref": b["is_ref"][ec_r],
                        "score": out_r["max_score"],
                        "thr": out_r["threshold"],
                        "alarm": out_r["alarm"],
                        "mode": out_r["mode"],
                    }).to_csv(OUT_DIR / f"{m}_{arm_name}_trace.csv", index=False, encoding="utf-8-sig")

    # ---- Counterfactual Stress Tests ----
    stress = run_stress_tests(bundles, segb_eval_cache)

    df_sum = pd.DataFrame(all_summary_rows)
    df_rec = pd.DataFrame(all_recipe_rows)
    df_sum.to_csv(OUT_DIR / "b03_5machine_comparison.csv", index=False, encoding="utf-8-sig")
    df_rec.to_csv(OUT_DIR / "b03_by_recipe_comparison.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "b03_stress_tests.json").write_text(json.dumps(stress, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "b03_refit_logs.json").write_text(json.dumps(refit_logs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== B03 5-MACHINE SINGLE-FACTOR ABLATION SUMMARY ===")
    print(df_sum.to_string(index=False))
    print("\n=== B03 STRESS TESTS ===")
    print(json.dumps(stress, indent=2, ensure_ascii=False))
    LOGGER.info("Finished full 5-machine B03 benchmark in %.1fs", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
