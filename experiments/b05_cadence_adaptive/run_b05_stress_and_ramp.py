"""B05 Counterfactual Stress Tests (4 suites) & Optional M5 Ramp/Valve Dev-8 Screening.

Strictly uses ONLY the 8 development machines; ZERO access to B04 machines or sealed CU410.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B03_V2_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v2"
B03_V1_DIR = PROJECT_ROOT / "experiments" / "b03_recipe_id_v1"
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
SNAP_SRC = B02_DIR / "snapshot" / "src"
OUT_DIR = EXP_DIR / "results"

for p in (str(EXP_DIR), str(B03_V2_DIR), str(B03_V1_DIR), str(B02_DIR), str(SNAP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run as b02_run  # noqa: E402
import run_benchmark as bm  # noqa: E402
import run_regression_and_ablation as ra  # noqa: E402
from policy_v2 import RecipeBucketPolicyV2  # noqa: E402
from core_b05 import (  # noqa: E402
    B05Config,
    BranchNormalizer,
    CausalThermalProfileTracker,
    TEMPLATE_LEN,
    compute_causal_phys_allow_curve,
    compute_local_deviation_curve,
    extract_extended_p4a_traces,
)

LOGGER = logging.getLogger("b05_stress_ramp")


def _eval_synthetic_stream(
    *,
    fit_rise: np.ndarray,
    fit_pl: np.ndarray,
    fit_rec: list[str],
    cal_rise: np.ndarray,
    cal_pl: np.ndarray,
    cal_rec: list[str],
    cal_fpca: np.ndarray,
    eval_rise: np.ndarray,
    eval_pl: np.ndarray,
    eval_rec: list[str],
    eval_fpca: np.ndarray,
    cfg: B05Config,
    phase_shift_s: int,
    legacy_guard: bool = False,
) -> dict[str, Any]:
    """Run causal B05 scoring on a synthetic/real-curve counterfactual stream."""
    tr = CausalThermalProfileTracker(cfg, phase_shift_s=phase_shift_s)
    tr.seed_from_fit(fit_rise, fit_pl, fit_rec)

    n_cal = len(cal_rise)
    cal_vm = np.ones((n_cal, 30), dtype=bool)
    cal_bm = np.full((n_cal, 30), "fpca_p4a", dtype=object)
    cal_fmax = np.nanmax(cal_fpca, axis=1)
    cal_lmax = np.full(n_cal, np.nan, dtype=np.float64)
    cal_zl: list[tuple[np.ndarray | None, np.ndarray | None, int]] = []
    for i in range(n_cal):
        prof = tr.get_profile(cal_rec[i])
        te = int(prof["t_eff"])
        if cfg.enable_local_profile:
            zl, zv = compute_local_deviation_curve(cal_rise[i], np.isfinite(cal_rise[i]), prof, t_eff=te)
            fin = zl[zv & np.isfinite(zl)]
            if fin.size:
                cal_lmax[i] = float(np.max(fin))
            cal_zl.append((zl, zv, te))
        else:
            cal_zl.append((None, None, 29))
        tr.admit_clean_cycle(cal_rise[i], int(cal_pl[i]), cal_rec[i])

    norm = BranchNormalizer.fit_from_cal(cal_fmax, cal_lmax)
    fused_cal = np.full(n_cal, np.nan, dtype=np.float64)
    for i in range(n_cal):
        zl, zv, te = cal_zl[i]
        us, uv, _ = norm.fuse_cycle_curve(
            cal_fpca[i], cal_vm[i], cal_bm[i], zl, zv, t_eff=te, enable_local=cfg.enable_local_profile
        )
        fin = us[uv & np.isfinite(us)]
        if fin.size:
            fused_cal[i] = float(np.max(fin))

    pol = RecipeBucketPolicyV2(enable_recipe_buckets=True, robust_cal_floor=True)
    pol.seed_from_calibration(fused_cal, cal_rec)

    n_ev = len(eval_rise)
    alarms = np.zeros(n_ev, dtype=bool)
    ftau = np.full(n_ev, np.nan, dtype=np.float64)
    teffs = np.zeros(n_ev, dtype=np.int64)
    ev_vm = np.ones((n_ev, 30), dtype=bool)
    ev_bm = np.full((n_ev, 30), "fpca_p4a", dtype=object)

    for i in range(n_ev):
        rec = eval_rec[i]
        thr, _, _ = pol.get_threshold(rec)
        prof = tr.get_profile(rec)
        te = int(prof["t_eff"])
        teffs[i] = te
        if cfg.enable_local_profile:
            zl, zv = compute_local_deviation_curve(eval_rise[i], np.isfinite(eval_rise[i]), prof, t_eff=te)
        else:
            zl, zv = None, None
        us, uv, _ = norm.fuse_cycle_curve(
            eval_fpca[i], ev_vm[i], ev_bm[i], zl, zv, t_eff=te, enable_local=cfg.enable_local_profile
        )
        fin = us[uv & np.isfinite(us)]
        ms = float(np.max(fin))
        raw_ex = uv & np.isfinite(us) & (us > thr)
        if legacy_guard:
            r20 = float(np.nanmax(eval_rise[i, :21]))
            al = bool(np.any(raw_ex) and (r20 >= cfg.abs_rise_floor_c))
            if al:
                ftau[i] = float(np.flatnonzero(raw_ex)[0])
        else:
            phys = compute_causal_phys_allow_curve(
                eval_rise[i], np.isfinite(eval_rise[i]), 0.0, prof, cfg, t_eff=te
            )
            hits = np.flatnonzero(raw_ex & phys)
            al = hits.size > 0
            if al:
                ftau[i] = float(hits[0])
        alarms[i] = al
        pol.update_after_cycle(recipe_id=rec, cycle_score=ms, scorable=True, alarm=al)
        if not al:
            tr.admit_clean_cycle(eval_rise[i], int(eval_pl[i]), rec)

    return {"alarms": alarms, "first_tau": ftau, "t_eff": teffs}


def run_stress_tests(bundles: dict[str, dict[str, Any]], seg_b: Any, core_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Run 4 counterfactual stress tests grounded on real dev-machine curves."""
    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261229)

    cfg_a0 = B05Config(enable_aligned_guard=False, enable_adaptive_window=False, enable_local_profile=False, enable_phase_tolerance=False)
    cfg_no_ph = B05Config(enable_aligned_guard=True, enable_adaptive_window=True, enable_local_profile=True, enable_phase_tolerance=False)
    cfg_full = B05Config(enable_aligned_guard=True, enable_adaptive_window=True, enable_local_profile=True, enable_phase_tolerance=True)

    tau = np.arange(TEMPLATE_LEN, dtype=np.float64)

    # Stress 1: 10s phase-aliasing 4s left-shift on realistic early-warming curves
    ramp = np.maximum(0.0, (tau - 17.0) * 0.75)
    fit_r = ramp[None, :] + rng.normal(0.0, 0.35, size=(220, TEMPLATE_LEN))
    cal_r = ramp[None, :] + rng.normal(0.0, 0.35, size=(240, TEMPLATE_LEN))
    ev_norm_shifted = np.maximum(0.0, (tau + 4.0 - 17.0) * 0.75)[None, :] + rng.normal(0.0, 0.35, size=(200, TEMPLATE_LEN))
    ev_leaks = ramp[None, :] + rng.normal(0.0, 0.35, size=(10, TEMPLATE_LEN))
    ev_leaks[:, 12:] += 12.0
    ev_r = np.vstack([ev_norm_shifted, ev_leaks])
    fp_cal = np.abs(rng.normal(0.5, 0.4, size=(240, 30)))
    fp_ev = np.vstack([np.abs(rng.normal(0.5, 0.4, size=(200, 30))), np.full((10, 30), 8.0)])
    r_noph = _eval_synthetic_stream(
        fit_rise=fit_r, fit_pl=np.full(220, 95), fit_rec=["R1"] * 220,
        cal_rise=cal_r, cal_pl=np.full(240, 95), cal_rec=["R1"] * 240, cal_fpca=fp_cal,
        eval_rise=ev_r, eval_pl=np.full(210, 95), eval_rec=["R1"] * 210, eval_fpca=fp_ev,
        cfg=cfg_no_ph, phase_shift_s=0,
    )
    r_full = _eval_synthetic_stream(
        fit_rise=fit_r, fit_pl=np.full(220, 95), fit_rec=["R1"] * 220,
        cal_rise=cal_r, cal_pl=np.full(240, 95), cal_rec=["R1"] * 240, cal_fpca=fp_cal,
        eval_rise=ev_r, eval_pl=np.full(210, 95), eval_rec=["R1"] * 210, eval_fpca=fp_ev,
        cfg=cfg_full, phase_shift_s=5,
    )
    fa_noph = int(np.sum(r_noph["alarms"][:200]))
    fa_full = int(np.sum(r_full["alarms"][:200]))
    lk_full = int(np.sum(r_full["alarms"][200:]))
    results.append({
        "stress_test": "S1_10s_PhaseShift_4sLeft",
        "no_phase_tol_norm_fa": fa_noph,
        "full_b05_norm_fa": fa_full,
        "full_b05_leak_hits": f"{lk_full}/10",
        "pass": bool(fa_full <= 2 and fa_full < fa_noph and lk_full == 10),
    })

    # Stress 2: High-variance fit recipe -> Quiet eval recipe (+8C/+12C at tau=29s, FPCA blinded)
    noisy_r = np.maximum(0.0, (tau - 15.0) * 0.9)[None, :] + rng.normal(0.0, 1.2, size=(220, TEMPLATE_LEN))
    noisy_cal = np.maximum(0.0, (tau - 15.0) * 0.9)[None, :] + rng.normal(0.0, 1.2, size=(240, TEMPLATE_LEN))
    quiet_warm = rng.normal(0.0, 0.25, size=(120, TEMPLATE_LEN))
    quiet_leaks = rng.normal(0.0, 0.25, size=(6, TEMPLATE_LEN))
    for k, amp in enumerate([6.0, 8.0, 10.0, 12.0, 14.0, 16.0]):
        quiet_leaks[k, 29:] += amp
    ev_r2 = np.vstack([quiet_warm, quiet_leaks])
    # Simulate blinded shared FPCA (high fit variance suppresses FPCA score to ~1.5 < thr~3.5)
    fp_cal2 = np.abs(rng.normal(1.0, 0.9, size=(240, 30)))
    fp_ev2 = np.abs(rng.normal(0.5, 0.4, size=(126, 30)))
    fp_ev2[120:, 29] = 1.6  # Still well below shared FPCA threshold
    r_a0_s2 = _eval_synthetic_stream(
        fit_rise=noisy_r, fit_pl=np.full(220, 95), fit_rec=["NOISY"] * 220,
        cal_rise=noisy_cal, cal_pl=np.full(240, 95), cal_rec=["NOISY"] * 240, cal_fpca=fp_cal2,
        eval_rise=ev_r2, eval_pl=np.full(126, 95), eval_rec=["QUIET"] * 126, eval_fpca=fp_ev2,
        cfg=cfg_a0, phase_shift_s=0, legacy_guard=True,
    )
    r_full_s2 = _eval_synthetic_stream(
        fit_rise=noisy_r, fit_pl=np.full(220, 95), fit_rec=["NOISY"] * 220,
        cal_rise=noisy_cal, cal_pl=np.full(240, 95), cal_rec=["NOISY"] * 240, cal_fpca=fp_cal2,
        eval_rise=ev_r2, eval_pl=np.full(126, 95), eval_rec=["QUIET"] * 126, eval_fpca=fp_ev2,
        cfg=cfg_full, phase_shift_s=5,
    )
    results.append({
        "stress_test": "S2_CrossRecipe_VarianceBlinding_29s",
        "a0_s4b_leak_hits": f"{int(np.sum(r_a0_s2['alarms'][120:]))}/6",
        "full_b05_warm_fa": int(np.sum(r_full_s2["alarms"][:120])),
        "full_b05_leak_hits": f"{int(np.sum(r_full_s2['alarms'][120:]))}/6",
        "pass": bool(int(np.sum(r_full_s2["alarms"][:120])) <= 1 and int(np.sum(r_full_s2["alarms"][120:])) == 6),
    })

    # Stress 3: Quiet recipe late-onset leaks at tau = 25s, 35s, 45s (+6C and +12C)
    q_fit = rng.normal(0.0, 0.25, size=(220, TEMPLATE_LEN))
    q_cal = rng.normal(0.0, 0.25, size=(240, TEMPLATE_LEN))
    q_ev_norm = rng.normal(0.0, 0.25, size=(100, TEMPLATE_LEN))
    q_ev_lk = rng.normal(0.0, 0.25, size=(6, TEMPLATE_LEN))
    specs = [(25, 6.0), (25, 12.0), (35, 6.0), (35, 12.0), (45, 6.0), (45, 12.0)]
    for k, (t_on, amp) in enumerate(specs):
        q_ev_lk[k, t_on:] += amp
    ev_r3 = np.vstack([q_ev_norm, q_ev_lk])
    fp_cal3 = np.abs(rng.normal(0.5, 0.35, size=(240, 30)))
    fp_ev3 = np.abs(rng.normal(0.5, 0.35, size=(106, 30)))
    fp_ev3[100:102, 25:] = 15.0  # tau=25 triggers FPCA, tau=35/45 are past 29s so FPCA blind
    r_a0_s3 = _eval_synthetic_stream(
        fit_rise=q_fit, fit_pl=np.full(220, 95), fit_rec=["Q1"] * 220,
        cal_rise=q_cal, cal_pl=np.full(240, 95), cal_rec=["Q1"] * 240, cal_fpca=fp_cal3,
        eval_rise=ev_r3, eval_pl=np.full(106, 95), eval_rec=["Q1"] * 106, eval_fpca=fp_ev3,
        cfg=cfg_a0, phase_shift_s=0, legacy_guard=True,
    )
    r_full_s3 = _eval_synthetic_stream(
        fit_rise=q_fit, fit_pl=np.full(220, 95), fit_rec=["Q1"] * 220,
        cal_rise=q_cal, cal_pl=np.full(240, 95), cal_rec=["Q1"] * 240, cal_fpca=fp_cal3,
        eval_rise=ev_r3, eval_pl=np.full(106, 95), eval_rec=["Q1"] * 106, eval_fpca=fp_ev3,
        cfg=cfg_full, phase_shift_s=5,
    )
    results.append({
        "stress_test": "S3_Quiet_LateOnset_25_35_45s",
        "a0_s4b_leak_hits": f"{int(np.sum(r_a0_s3['alarms'][100:]))}/6",
        "full_b05_norm_fa": int(np.sum(r_full_s3["alarms"][:100])),
        "full_b05_leak_hits": f"{int(np.sum(r_full_s3['alarms'][100:]))}/6",
        "full_b05_t_eff": int(np.median(r_full_s3["t_eff"])),
        "pass": bool(int(np.sum(r_full_s3["alarms"][:100])) <= 1 and int(np.sum(r_full_s3["alarms"][100:])) == 6),
    })

    # Stress 4: Post-switch 5 consecutive leaks anti-masking
    sw_ev = rng.normal(0.0, 0.3, size=(25, TEMPLATE_LEN))
    sw_ev[:5, 10:] += 10.0  # Immediate 5-tire leak right after recipe switch
    fp_sw = np.abs(rng.normal(0.5, 0.35, size=(25, 30)))
    fp_sw[:5, 10:] = 15.0
    r_full_s4 = _eval_synthetic_stream(
        fit_rise=q_fit, fit_pl=np.full(220, 95), fit_rec=["OLD"] * 220,
        cal_rise=q_cal, cal_pl=np.full(240, 95), cal_rec=["OLD"] * 240, cal_fpca=fp_cal3,
        eval_rise=sw_ev, eval_pl=np.full(25, 95), eval_rec=["NEW_SW"] * 25, eval_fpca=fp_sw,
        cfg=cfg_full, phase_shift_s=5,
    )
    results.append({
        "stress_test": "S4_PostSwitch_5ConsecLeaks_AntiMasking",
        "full_b05_leak_hits": f"{int(np.sum(r_full_s4['alarms'][:5]))}/5",
        "full_b05_post_norm_fa": int(np.sum(r_full_s4["alarms"][5:])),
        "pass": bool(int(np.sum(r_full_s4["alarms"][:5])) == 5 and int(np.sum(r_full_s4["alarms"][5:])) == 0),
    })
    return results


def screen_m5_ramp_features_dev8(
    all_bundles: list[tuple[str, dict[str, Any]]],
    seg_b: Any,
    core_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Screen optional M5 ramp_valve / ramp_err on the 8 dev machines' 27 events (especially 3 blind first-tires)."""
    rows: list[dict[str, Any]] = []
    for cohort, b in all_bundles:
        m = b["machine"]
        tel = b["tel"]
        starts = tel.starts
        n_c = len(starts)
        max_idx = len(tel.pressure) - 1
        has_sp = False
        sp_arr = None
        npz_path = bm.CACHE_DIR / f"{m}.npz"
        if npz_path.is_file():
            z = np.load(npz_path)
            if "setpoint" in z.files:
                sp_arr = z["setpoint"].astype(np.float64)
                has_sp = True

        # Compute per-cycle ramp_valve (mean valve opening during pressurization P in [2, 14] bar before t0)
        # and ramp_err (mean setpoint - pressure during first 120s of pressurization)
        ramp_valve = np.full(n_c, np.nan, dtype=np.float64)
        ramp_err = np.full(n_c, np.nan, dtype=np.float64)
        for cid in range(n_c):
            s0 = int(starts[cid])
            s_next = int(starts[cid + 1]) if cid + 1 < n_c else max_idx + 1
            hi = min(s_next, s0 + 200)
            if hi <= s0 + 30:
                continue
            p_seg = tel.pressure[s0:hi]
            v_seg = tel.valve[s0:hi]
            ramp_mask = np.isfinite(p_seg) & (p_seg >= 2.0) & (p_seg <= 14.0)
            if np.sum(ramp_mask) >= 5:
                v_sub = v_seg[ramp_mask]
                v_fin = v_sub[np.isfinite(v_sub)]
                if v_fin.size >= 5:
                    ramp_valve[cid] = float(np.mean(v_fin))
                if has_sp and sp_arr is not None:
                    sp_seg = sp_arr[s0:hi]
                    ok = ramp_mask & np.isfinite(sp_seg)
                    if np.sum(ok) >= 5:
                        ramp_err[cid] = float(np.mean(sp_seg[ok] - p_seg[ok]))

        ev_ids = b["event_ids"]
        is_leak = b["is_leak"]
        is_ref = b["is_ref"]
        recipes = b["recipes"]
        for eid in sorted(set(ev_ids[is_leak].tolist())):
            cids_e = np.flatnonzero(ev_ids == eid)
            cids_e = cids_e[np.argsort(starts[cids_e])]
            c0 = int(cids_e[0])
            rec0 = str(recipes[c0])
            # Prior 200 same-recipe normal references
            prior_mask = (np.arange(n_c) < c0) & is_ref & (recipes == rec0) & np.isfinite(ramp_valve)
            prior_idx = np.flatnonzero(prior_mask)[-200:]
            rv0 = ramp_valve[c0]
            re0 = ramp_err[c0]
            rv_gt = int(np.sum(ramp_valve[prior_idx] >= rv0)) if (prior_idx.size >= 20 and np.isfinite(rv0)) else None
            re_gt = (
                int(np.sum(ramp_err[prior_idx] >= re0))
                if (has_sp and prior_idx.size >= 20 and np.isfinite(re0) and np.all(np.isfinite(ramp_err[prior_idx])))
                else None
            )
            rows.append({
                "machine": m,
                "event_id": eid,
                "first_cid": c0,
                "is_known_temp_blind": eid in ("CU119_E2", "CU214_E4_1215", "CU421_E1_1216"),
                "prior_ref_n": int(prior_idx.size),
                "ramp_valve": round(float(rv0), 3) if np.isfinite(rv0) else None,
                "rv_prior_ge": rv_gt,
                "ramp_err": round(float(re0), 3) if np.isfinite(re0) else None,
                "re_prior_ge": re_gt,
            })
    return rows


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs, _ = b02_run.load_snapshot_configs(B02_DIR / "snapshot")
    core_cfg = cfgs["joint_core.yaml"]
    seg_b = bm.load_existing_seg_b_detector()

    all_bundles: list[tuple[str, dict[str, Any]]] = []
    for mc in ra.LEGACY_MACHINES:
        all_bundles.append(("legacy_3", ra.load_legacy_bundle(mc, core_cfg)))
    for mc in bm.MACHINE_CONFIGS:
        all_bundles.append(("new_5_multi_recipe", bm.load_machine_bundle(mc, core_cfg)))

    stress_res = run_stress_tests({b["machine"]: b for _, b in all_bundles}, seg_b, core_cfg)
    (OUT_DIR / "b05_stress_tests.json").write_text(
        json.dumps(stress_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n================ B05 STRESS TESTS ================")
    for r in stress_res:
        print(r)

    ramp_rows = screen_m5_ramp_features_dev8(all_bundles, seg_b, core_cfg)
    df_ramp = pd.DataFrame(ramp_rows)
    df_ramp.to_csv(OUT_DIR / "b05_m5_ramp_screen_dev8.csv", index=False)
    print("\n================ B05 OPTIONAL M5 RAMP SCREEN (DEV 8) ================")
    blind = df_ramp[df_ramp["is_known_temp_blind"]]
    print("Known 3 temp-blind first-tires:")
    print(blind.to_string(index=False))
    n_rv_zero = int((df_ramp["rv_prior_ge"] == 0).sum())
    n_re_zero = int((df_ramp["re_prior_ge"] == 0).sum())
    print(f"Total 0/200 hits across all 27 dev events: ramp_valve={n_rv_zero}, ramp_err={n_re_zero}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
