"""T03-B01-R02 Execution Runner: Full-Month Blind Streaming Refinement Audit (M1 + M2 + M3).

Strict anti-leakage execution order:
  Stage A (ZERO labels read): Extract R02 causal features + ShortRef-detrended curves + aligned vacuum,
          run M1/M2 zero-label routes, calibrate under BOTH Global_Cal (R01 control) and RegimeNorm_Cal (M3),
          and lock all predictions to `results/b01_r02/locked_predictions_r02.npz` with SHA-256.
  Stage B (Post-lock evaluation): Join 10 pinhole events (39 tires) and compare apples-to-apples against R01:
          1. b01_r02_route_ablation.csv (Stepwise M1 -> M1+M2 -> M1+M2+M3 across 7 presses @ <=5pm & <=2.5pm)
          2. b01_r02_first_tire_diagnosis.csv (All 10 T1 ranks & causal hits across R02 routes)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

_R02_DIR = Path(__file__).resolve().parent
_R01_DIR = _R02_DIR.parent / "b01_observability"
for p in (str(_R02_DIR), str(_R01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from r02_clean_engine import (  # noqa: E402
    CLEAN_FEATS,
    apply_causal_conformal_fast,
    apply_regime_norm_conformal_alarms,
    extract_r02_machine_inputs,
    run_r02_clean_machine,
)
from run_b01_observability_audit import (  # noqa: E402
    ALL_7_MACHINES,
    MACHINE_FAMILY,
    PINHOLE_EVENTS,
    load_machine_blind_inputs,
)
from unsupervised_routes import (  # noqa: E402
    DOWNTIME_RESET_S,
    apply_causal_conformal_alarms,
)

LOGGER = logging.getLogger("t03_b01_r02")
PROJECT_ROOT = _R02_DIR.parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "t03_pinhole_leak" / "results" / "b01_r02"


def _max_consec(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _eval_alarm_stream(
    *,
    al: np.ndarray,
    ready: np.ndarray,
    cids: np.ndarray,
    starts: np.ndarray,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    cmap = {int(c): i for i, c in enumerate(cids)}
    ev_cids = {int(c) for ev in events for c in ev["cids"]}
    ref_mask = np.array([int(c) not in ev_cids for c in cids], dtype=bool) & ready
    n_ref = int(np.sum(ref_mask))
    fa_cnt = int(np.sum(al & ref_mask))
    fa_pm = (1000.0 * fa_cnt / n_ref) if n_ref > 0 else np.nan
    consec_fa = _max_consec(al & ref_mask)

    ft_new = ft_cont = t2_hit = ev_hit = tire_hit = 0
    saved_t1 = saved_t2 = 0
    n_events = len(events)
    n_tires = sum(len(ev["cids"]) for ev in events)

    for ev in events:
        ec = [int(c) for c in ev["cids"]]
        t1_i = cmap.get(ec[0], -1)
        hit_t1 = bool(t1_i >= 0 and al[t1_i])
        prev_al = False
        if t1_i > 0 and (float(starts[t1_i] - starts[t1_i - 1]) <= DOWNTIME_RESET_S):
            prev_al = bool(al[t1_i - 1])
        if hit_t1:
            if prev_al:
                ft_cont += 1
            else:
                ft_new += 1
            saved_t1 += max(0, len(ec) - 1)
        # T2 hit (either T1 or T2 hit)
        hit_t2 = hit_t1
        if len(ec) >= 2:
            t2_i = cmap.get(ec[1], -1)
            if t2_i >= 0 and al[t2_i]:
                hit_t2 = True
        if hit_t2:
            t2_hit += 1
            if hit_t1:
                saved_t2 += max(0, len(ec) - 1)
            elif len(ec) >= 2:
                saved_t2 += max(0, len(ec) - 2)
        h_cnt = sum(1 for c in ec if c in cmap and bool(al[cmap[c]]))
        tire_hit += h_cnt
        if h_cnt > 0:
            ev_hit += 1

    return {
        "n_ref_ready": n_ref,
        "cov_pct": round(100.0 * n_ref / max(1, int(np.sum(np.array([int(c) not in ev_cids for c in cids])))), 2),
        "fa_cnt": fa_cnt,
        "fa_pm": round(fa_pm, 3) if np.isfinite(fa_pm) else "",
        "consec_fa": consec_fa,
        "ft_new": ft_new,
        "ft_cont": ft_cont,
        "ft_any": ft_new + ft_cont,
        "t2_hit": t2_hit,
        "ev_hit": ev_hit,
        "n_events": n_events,
        "tire_hit": tire_hit,
        "n_tires": n_tires,
        "tires_saved_t1": saved_t1,
        "tires_saved_t2": saved_t2,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # =========================================================================
    # STAGE A: 100% BLIND STREAMING EXECUTION (labels_read_before_lock = 0!)
    # =========================================================================
    locked_arrays: dict[str, np.ndarray] = {}
    meta_by_m: dict[str, dict[str, Any]] = {}
    cal_cache: dict[str, dict[str, Any]] = {}

    for m in ALL_7_MACHINES:
        tm = time.perf_counter()
        inp = load_machine_blind_inputs(m)
        ext = extract_r02_machine_inputs(
            pressure=inp["pressure"],
            temp=inp["temp"],
            starts=inp["starts"],
            anchor_sec=inp.get("anchors"),
            valve=inp.get("valve"),
            setpoint=inp.get("setpoint"),
            dm_temp=inp.get("dm_temp"),
            recipes=inp.get("recipes"),
        )
        res = run_r02_clean_machine(
            starts=inp["starts"],
            X_clean_raw=ext["X_clean_raw"],
            W_exh=ext["W_exh"],
            W_vac_al=ext["W_vac_al"],
            regime_keys=ext["regime_keys"],
            caps=ext["caps"],
            is_high_freq_temp=ext["is_high_freq_temp"],
        )

        locked_arrays[f"{m}__cids"] = inp["cycle_ids"]
        locked_arrays[f"{m}__starts"] = inp["starts"]
        locked_arrays[f"{m}__S_feat"] = res["S_feat"]
        for rn, arr in res["route_scores"].items():
            locked_arrays[f"{m}__route__{rn}__raw"] = arr
            locked_arrays[f"{m}__route__{rn}__pw"] = res["route_scores_pw"][rn]

        # Run BOTH Global_Cal (control) and RegimeNorm_Cal (M3) strictly before reading ANY labels!
        m_cal: dict[str, Any] = {"cids": inp["cycle_ids"], "starts": inp["starts"], "S_feat": res["S_feat"], "routes": {}}
        for rn in res["route_scores"]:
            m_cal["routes"][rn] = {}
            for stream_tag, sc_arr in (("raw", res["route_scores"][rn]), ("pw", res["route_scores_pw"][rn])):
                for cal_tag, cal_fn in (
                    ("GlobalCal", apply_causal_conformal_fast),
                    ("RegimeNormM3", apply_regime_norm_conformal_alarms),
                ):
                    for alpha in (0.005, 0.0025):
                        out_c = cal_fn(sc_arr, inp["starts"], ext["regime_keys"], alpha=alpha)
                        m_cal["routes"][rn][(stream_tag, cal_tag, alpha)] = out_c
                        if cal_tag == "RegimeNormM3" and alpha == 0.005 and stream_tag == "raw":
                            locked_arrays[f"{m}__norm__{rn}"] = out_c["norm_scores"]
                            locked_arrays[f"{m}__al5__{rn}"] = out_c["alarm_1"]

        cal_cache[m] = m_cal
        meta_by_m[m] = {
            "family": MACHINE_FAMILY[m],
            "n_cycles": int(len(inp["starts"])),
            "caps": ext["caps"],
            "has_recipe_id": bool(ext["has_recipe_id"]),
            "is_high_freq_temp": bool(ext["is_high_freq_temp"]),
            "n_regimes": int(len(set(str(x) for x in ext["regime_keys"]))),
            "active_tracks": res["active_tracks"],
        }
        LOGGER.info("Blind R02 finished %s (%d cycles, high_freq_T=%s) in %.1fs", m, len(inp["starts"]), ext["is_high_freq_temp"], time.perf_counter() - tm)

    npz_path = OUT_DIR / "locked_predictions_r02.npz"
    np.savez_compressed(npz_path, **locked_arrays)
    sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    manifest = {
        "stage": "T03-B01-R02",
        "labels_read_before_lock": 0,
        "locked_npz": npz_path.name,
        "locked_sha256": sha256,
        "machines": meta_by_m,
    }
    (OUT_DIR / "locked_manifest_r02.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("LOCKED R02 predictions: %s (sha256=%s) in %.1fs", npz_path, sha256[:16], time.perf_counter() - t_all)

    # =========================================================================
    # STAGE B: POST-LOCK EVALUATION AGAINST GROUND-TRUTH 10 EVENTS (39 TIRES)
    # =========================================================================
    ablation_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    for m in ALL_7_MACHINES:
        mc = cal_cache[m]
        cids = mc["cids"]
        starts = mc["starts"]
        evs = PINHOLE_EVENTS[m]
        cmap = {int(c): i for i, c in enumerate(cids)}
        ev_all = {int(c) for ev in evs for c in ev["cids"]}
        norm_mask = np.array([int(c) not in ev_all for c in cids], dtype=bool)

        for rn, rdict in mc["routes"].items():
            for (stream_tag, cal_tag, alpha), out_c in rdict.items():
                for mode_name, al_key, rdy_key in (
                    (f"T1_{stream_tag}", "alarm_1", "ready_1"),
                    (f"Sec2of2_{stream_tag}", "alarm_2", "ready_2"),
                ):
                    st = _eval_alarm_stream(
                        al=out_c[al_key],
                        ready=out_c[rdy_key],
                        cids=cids,
                        starts=starts,
                        events=evs,
                    )
                    ablation_rows.append(
                        {
                            "machine": m,
                            "family": MACHINE_FAMILY[m],
                            "route": rn,
                            "cal": cal_tag,
                            "mode": mode_name,
                            "alpha": alpha,
                            **st,
                        }
                    )

        # Per-event T1 diagnosis on R02 routes (GlobalCal vs RegimeNormM3 @ raw alpha=0.005)
        for ev in evs:
            t1_cid = int(ev["cids"][0])
            i1 = cmap[t1_cid]
            row: dict[str, Any] = {
                "event_id": ev["event_id"],
                "machine": m,
                "family": MACHINE_FAMILY[m],
                "loc": ev["loc"],
                "plant_alarm": ev["plant_alarm"],
                "t1_cid": t1_cid,
                "n_tires": len(ev["cids"]),
            }
            for rn, rdict in mc["routes"].items():
                sc_raw = locked_arrays[f"{m}__route__{rn}__raw"]
                sc_m3 = locked_arrays[f"{m}__norm__{rn}"]
                out_g = rdict[("raw", "GlobalCal", 0.005)]
                out_m3 = rdict[("raw", "RegimeNormM3", 0.005)]
                out_m3_pw = rdict[("pw", "RegimeNormM3", 0.005)]

                nv_g = sc_raw[norm_mask & out_g["ready_1"] & np.isfinite(sc_raw)]
                nv_m3 = sc_m3[norm_mask & out_m3["ready_1"] & np.isfinite(sc_m3)]
                pct_g = (
                    round(100.0 * (1 + int(np.sum(nv_g >= sc_raw[i1]))) / (nv_g.size + 1), 3)
                    if (np.isfinite(sc_raw[i1]) and nv_g.size > 0)
                    else ""
                )
                pct_m3 = (
                    round(100.0 * (1 + int(np.sum(nv_m3 >= sc_m3[i1]))) / (nv_m3.size + 1), 3)
                    if (np.isfinite(sc_m3[i1]) and nv_m3.size > 0)
                    else ""
                )
                row[f"{rn}__G_pct"] = pct_g
                row[f"{rn}__G_hit5"] = bool(out_g["alarm_1"][i1])
                row[f"{rn}__M3_pct"] = pct_m3
                row[f"{rn}__M3_hit5"] = bool(out_m3["alarm_1"][i1])
                row[f"{rn}__M3pw_hit5"] = bool(out_m3_pw["alarm_1"][i1])
            diag_rows.append(row)

    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "b01_r02_route_ablation.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "b01_r02_first_tire_diagnosis.csv", index=False)
    LOGGER.info("Saved R02 CSVs under %s (total %.1fs)", OUT_DIR, time.perf_counter() - t_all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
