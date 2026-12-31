"""T03-B01 Execution Runner: Full-Month Blind Streaming Unsupervised Audit on All 7 Local Pinhole Presses.

Strict anti-leakage execution order:
  Stage A (ZERO labels read): Extract 24 causal physical features + exhaust/vacuum curves + local DM_TempAvg,
          run U1/U2/U3 zero-label unsupervised routes & forward-causal conformal calibration (<=5pm & <=2.5pm),
          and lock all scores/alarms to disk with SHA-256 fingerprint.
  Stage B (Post-lock evaluation): Join ground-truth 10 pinhole events (39 tires) to produce:
          1. b01_channel_falsification.csv (24 physical channels @ <=5pm & <=2.5pm)
          2. b01_route_comparison.csv      (U1/U2/U3 single-tire T1 primary + empirical 2-of-2 secondary)
          3. b01_first_tire_diagnosis.csv  (All 10 T1 full-month normal ranks & 5-category miss attribution)
          4. reports/figures/t03/b01/b01_first_tire_observability.png
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    plt = None  # type: ignore[assignment]
    _HAS_MPL = False
import numpy as np
import pandas as pd

from pinhole_physics_features import (
    FEAT_IDX,
    FEATURE_NAMES,
    FEATURE_SPECS,
    extract_machine_physics,
)
from unsupervised_routes import (
    DOWNTIME_RESET_S,
    apply_causal_conformal_alarms,
    run_blind_unsupervised_machine,
)

LOGGER = logging.getLogger("t03_b01_audit")

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "t03_pinhole_leak" / "results" / "b01"
CACHE_DIR = PROJECT_ROOT / "data" / "interim" / "t03_pinhole"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "t03" / "b01"

# Ground-truth pinhole events (ONLY read in Stage B AFTER predictions are locked!)
PINHOLE_EVENTS: dict[str, list[dict[str, Any]]] = {
    "CU809": [{"event_id": "CU809_1128", "cids": [1129], "loc": "UpperShoulder", "plant_alarm": 1}],
    "CU511": [{"event_id": "CU511_1125", "cids": [822], "loc": "UpperShoulder", "plant_alarm": 1}],
    "CU512": [{"event_id": "CU512_1127", "cids": [718, 719, 720, 721], "loc": "Tread", "plant_alarm": 0}],
    "CUF12": [
        {"event_id": "CUF12_0625", "cids": [1044, 1045, 1046, 1047, 1048, 1049], "loc": "LowerShoulder", "plant_alarm": 0},
        {"event_id": "CUF12_0710", "cids": [1987, 1989], "loc": "UpperShoulder", "plant_alarm": 0},
    ],
    "CUB17": [
        {"event_id": "CUB17_0805", "cids": [1903, 1904, 1905], "loc": "UpperShoulder", "plant_alarm": 0},
        {"event_id": "CUB17_0814", "cids": [2794, 2795, 2796], "loc": "UpperShoulder", "plant_alarm": 0},
    ],
    "CUH23": [
        {"event_id": "CUH23_0921", "cids": [1819, 1820, 1821], "loc": "UpperShoulder", "plant_alarm": 0},
        {"event_id": "CUH23_0927", "cids": [2373, 2374, 2375], "loc": "UpperShoulder", "plant_alarm": 0},
    ],
    "CUG02": [
        {
            "event_id": "CUG02_1110",
            "cids": [838, 839, 840, 841, 842, 843, 844, 846, 847, 848, 849, 850, 851],
            "loc": "Tread",
            "plant_alarm": 0,
        }
    ],
}

MACHINE_FAMILY: dict[str, str] = {
    "CU809": "A_Digital",
    "CU511": "A_Digital",
    "CU512": "A_Digital",
    "CUF12": "B_Letter_PT100",
    "CUB17": "B_Letter_PT100",
    "CUH23": "B_Letter_PT100",
    "CUG02": "C_Letter_1sLBDS",
}

ALL_7_MACHINES = ("CU809", "CU511", "CU512", "CUF12", "CUB17", "CUH23", "CUG02")


def _extract_or_load_dm_temp_avg(machine: str, ts_start: pd.Timestamp, n_sec: int) -> np.ndarray:
    """Stream-extract DM_TemperatureAverageLeakyBladder_Actual from read-only pinhole_v2 CSV
    into an aligned 1Hz float32 array and cache into data/interim/t03_pinhole/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"dm_temp_avg_{machine}.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == n_sec:
            return arr.astype(np.float64)

    csv_dir = PROJECT_ROOT / "data" / "raw" / "batch_20261221_pinhole_v2" / machine
    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No pinhole_v2 CSV found for {machine} under {csv_dir}")
    csv_path = csvs[0]
    target_tag = f"{machine}_CU_DM_TemperatureAverageLeakyBladder_Actual"
    t0_epoch = int(ts_start.floor("s").timestamp())
    out = np.full(n_sec, np.nan, dtype=np.float32)

    t0_clk = time.perf_counter()
    matched = 0
    # Fast line scan: Tag column is col[1], TimeStamp is col[2], Quality is col[3], Value is col[4]
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        _ = f.readline()
        for line in f:
            if target_tag not in line:
                continue
            parts = line.rstrip("\n\r").split(",")
            if len(parts) < 5 or parts[1] != target_tag or parts[3] != "Good":
                continue
            try:
                val = float(parts[4])
                # Format: MM/DD/YYYY HH:mm:ss:fff
                dt_str = parts[2][:19]
                dt = datetime.strptime(dt_str, "%m/%d/%Y %H:%M:%S")
                idx = int(dt.timestamp()) - t0_epoch
                if 0 <= idx < n_sec:
                    out[idx] = np.float32(val)
                    matched += 1
            except Exception:
                continue
    np.save(cache_path, out)
    LOGGER.info("Cached %s DM_TempAvg: %d/%d valid 1Hz samples in %.1fs", machine, matched, n_sec, time.perf_counter() - t0_clk)
    return out.astype(np.float64)


def load_machine_blind_inputs(machine: str) -> dict[str, Any]:
    """Load strictly unlabeled telemetry + cycle starts/anchors/recipes (labels_read = 0!)."""
    fam = MACHINE_FAMILY[machine]
    if fam == "A_Digital":
        npz_path = (
            PROJECT_ROOT / "data" / "interim" / "b03_cache" / f"{machine}.npz"
            if machine == "CU511"
            else PROJECT_ROOT / "data" / "interim" / "b04_intake_20261228" / f"{machine}.npz"
        )
        raw = np.load(npz_path, allow_pickle=True)
        lk = np.load(PROJECT_ROOT / "data" / "interim" / "t02_dataset" / f"{machine}_t02_lake.npz", allow_pickle=False)
        P = raw["pressure"].astype(np.float64)
        T = raw["temp"].astype(np.float64)
        V = raw["valve"].astype(np.float64)
        SP = raw["setpoint"].astype(np.float64) if "setpoint" in raw.files else None
        starts = lk["cycle_starts"].astype(np.int64)
        anchors = lk["cycle_anchor_sec"].astype(np.float64)
        recipes = lk["cycle_recipes"]
        cycle_ids = np.arange(len(starts), dtype=np.int64)
        assert len(P) > int(starts[-1]), f"{machine} start index out of bounds"
        return {
            "machine": machine,
            "family": fam,
            "pressure": P,
            "temp": T,
            "valve": V,
            "setpoint": SP,
            "dm_temp": None,
            "starts": starts,
            "anchors": anchors,
            "recipes": recipes,
            "cycle_ids": cycle_ids,
        }

    if fam == "B_Letter_PT100":
        pq = pd.read_parquet(
            PROJECT_ROOT / "data" / "interim" / "pinhole_pt100_clean_v1" / f"{machine}.parquet",
            columns=["timestamp", "pt100_clean_value", "pressure_clean_value"],
        )
        P = pq["pressure_clean_value"].to_numpy(dtype=np.float64)
        T = pq["pt100_clean_value"].to_numpy(dtype=np.float64)
        dm_temp = _extract_or_load_dm_temp_avg(machine, pq["timestamp"].iloc[0], len(P))
        tl = pd.read_parquet(PROJECT_ROOT / "experiments" / "pinhole_identifiability_v1" / "local" / "timeline.parquet")
        sub = tl[tl["machine"] == machine].sort_values("cycle_idx").reset_index(drop=True)
        starts = sub["start_sec"].to_numpy(dtype=np.int64)
        cycle_ids = sub["cycle_idx"].to_numpy(dtype=np.int64)
        ab_rel = sub["anchor_b_at"].to_numpy(dtype=np.float64)
        anchors = np.where(np.isfinite(ab_rel), starts.astype(np.float64) + ab_rel, np.nan)
        return {
            "machine": machine,
            "family": fam,
            "pressure": P,
            "temp": T,
            "valve": None,
            "setpoint": None,
            "dm_temp": dm_temp,
            "starts": starts,
            "anchors": anchors,
            "recipes": None,
            "cycle_ids": cycle_ids,
        }

    # C_Letter_1sLBDS: CUG02
    cug = np.load(PROJECT_ROOT / "data" / "interim" / "batch_candidates_v1" / "CUG02.npz", allow_pickle=True)
    P = cug["pressure"].astype(np.float64)
    T = cug["temp"].astype(np.float64)
    starts = cug["starts"].astype(np.int64)
    cycle_ids = np.arange(len(starts), dtype=np.int64)
    return {
        "machine": machine,
        "family": fam,
        "pressure": P,
        "temp": T,
        "valve": None,
        "setpoint": None,
        "dm_temp": None,
        "starts": starts,
        "anchors": None,
        "recipes": None,
        "cycle_ids": cycle_ids,
    }


def load_postlock_reference_masks(machine: str, cycle_ids: np.ndarray, starts: np.ndarray) -> dict[str, np.ndarray]:
    """Read ground-truth labels ONLY in Stage B (AFTER all predictions are locked)."""
    n = len(cycle_ids)
    cid_to_pos = {int(c): i for i, c in enumerate(cycle_ids)}
    is_pin = np.zeros(n, dtype=bool)
    for ev in PINHOLE_EVENTS[machine]:
        for c in ev["cids"]:
            if c in cid_to_pos:
                is_pin[cid_to_pos[c]] = True

    fam = MACHINE_FAMILY[machine]
    if fam == "A_Digital":
        lk = np.load(PROJECT_ROOT / "data" / "interim" / "t02_dataset" / f"{machine}_t02_lake.npz", allow_pickle=False)
        is_ref = lk["cycle_is_ref"].astype(bool)
        is_clean_ref = is_ref.copy()
    elif fam == "B_Letter_PT100":
        # Match V1-V3 reference definition: all non-pinhole cycles (excluding CUF12_E2 sandwiched 1988 & CUH23 1824 ambiguous in clean check)
        is_ref = ~is_pin
        is_clean_ref = is_ref.copy()
        if machine == "CUF12" and 1988 in cid_to_pos:
            is_clean_ref[cid_to_pos[1988]] = False
        if machine == "CUH23":
            if 1824 in cid_to_pos:
                is_clean_ref[cid_to_pos[1824]] = False
            # Also exclude post-09-28 uncertain label tail (last 53 cycles) in clean_ref
            tl = pd.read_parquet(PROJECT_ROOT / "experiments" / "pinhole_identifiability_v1" / "local" / "timeline.parquet")
            sub = tl[tl["machine"] == machine].sort_values("cycle_idx").reset_index(drop=True)
            is_clean_ref &= (sub["date"].astype(str).to_numpy() < "2026-09-28")
    else:
        # CUG02: clean pre-Nov-25 window (day <= 23) per PROJECT_ROADMAP.md, plus exclude sandwiched 845
        day_idx = starts // 86400
        is_ref = ~is_pin
        is_clean_ref = (~is_pin) & (day_idx <= 23)
        if 845 in cid_to_pos:
            is_clean_ref[cid_to_pos[845]] = False

    return {"is_pin": is_pin, "is_ref": is_ref, "is_clean_ref": is_clean_ref}


def _max_consec_true(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def evaluate_alarm_stream(
    *,
    machine: str,
    cycle_ids: np.ndarray,
    starts: np.ndarray,
    scores: np.ndarray,
    ready: np.ndarray,
    alarm: np.ndarray,
    ref_mask: np.ndarray,
    is_pin: np.ndarray,
) -> dict[str, Any]:
    """Compute primary First-Tire New-Onset, Continuation, Event, Tire, FA, Coverage, & Rank metrics."""
    cid_to_pos = {int(c): i for i, c in enumerate(cycle_ids)}
    eval_ref = ref_mask & ready
    n_ref_ready = int(np.sum(eval_ref))
    n_ref_total = int(np.sum(ref_mask))
    fa_cnt = int(np.sum(alarm & eval_ref))
    fa_pm = (1000.0 * fa_cnt / n_ref_ready) if n_ref_ready > 0 else np.nan
    consec_fa = _max_consec_true(alarm & eval_ref)
    cov_pct = 100.0 * n_ref_ready / max(n_ref_total, 1)

    ft_new = 0
    ft_cont = 0
    ev_hit = 0
    t2_hit = 0
    tire_hit = 0
    tires_saved_t1 = 0
    tires_saved_t2 = 0
    ev_details: list[dict[str, Any]] = []

    ref_scores_ready = scores[eval_ref]
    ref_scores_ready = ref_scores_ready[np.isfinite(ref_scores_ready)]

    for ev in PINHOLE_EVENTS[machine]:
        cids = ev["cids"]
        poss = [cid_to_pos[c] for c in cids if c in cid_to_pos]
        if not poss:
            continue
        p0 = poss[0]
        t1_al = bool(alarm[p0] and ready[p0])
        # Strict V3 continuity check for "First-Tire New-Onset": prev cycle continuous (<=3600s), ready, and NOT alarmed
        prev_cont_ok = (p0 > 0) and (float(starts[p0] - starts[p0 - 1]) <= DOWNTIME_RESET_S) and bool(ready[p0 - 1])
        prev_was_alarm = bool(prev_cont_ok and alarm[p0 - 1])
        is_new = bool(t1_al and prev_cont_ok and (not prev_was_alarm))
        is_cont = bool(t1_al and prev_was_alarm)
        if is_new:
            ft_new += 1
            tires_saved_t1 += max(0, len(poss) - 1)
        elif is_cont:
            ft_cont += 1
            tires_saved_t1 += max(0, len(poss) - 1)

        hits = [bool(alarm[p] and ready[p]) for p in poss]
        if any(hits):
            ev_hit += 1
        if any(hits[:2]):
            t2_hit += 1
            if hits[0]:
                tires_saved_t2 += max(0, len(poss) - 1)
            elif len(hits) > 1 and hits[1]:
                tires_saved_t2 += max(0, len(poss) - 2)
        tire_hit += int(sum(hits))

        # Full-month normal rank of T1 (1 = highest anomaly in the entire month!)
        s_t1 = float(scores[p0]) if np.isfinite(scores[p0]) else np.nan
        if np.isfinite(s_t1) and ref_scores_ready.size > 0:
            n_ge = int(np.sum(ref_scores_ready >= s_t1))
            rank_t1 = n_ge + 1
            top_pct = 100.0 * (n_ge + 1) / (ref_scores_ready.size + 1)
        else:
            rank_t1 = -1
            top_pct = np.nan

        ev_details.append(
            {
                "event_id": ev["event_id"],
                "t1_cid": cids[0],
                "n_tires": len(poss),
                "t1_alarm": t1_al,
                "t1_new_onset": is_new,
                "t1_continuation": is_cont,
                "any_hit": any(hits),
                "t1_or_t2_hit": any(hits[:2]),
                "tire_hits": int(sum(hits)),
                "t1_score": s_t1,
                "t1_rank_in_month": rank_t1,
                "n_ref_month": int(ref_scores_ready.size),
                "t1_top_pct": top_pct,
                "prev1_alarm": bool(p0 > 0 and alarm[p0 - 1]),
            }
        )

    return {
        "n_ref_ready": n_ref_ready,
        "n_ref_total": n_ref_total,
        "cov_pct": cov_pct,
        "fa_cnt": fa_cnt,
        "fa_pm": fa_pm,
        "consec_fa": consec_fa,
        "ft_new": ft_new,
        "ft_cont": ft_cont,
        "ft_any": ft_new + ft_cont,
        "t2_hit": t2_hit,
        "ev_hit": ev_hit,
        "tire_hit": tire_hit,
        "tires_saved_t1": tires_saved_t1,
        "tires_saved_t2": tires_saved_t2,
        "n_events": len(PINHOLE_EVENTS[machine]),
        "n_tires": sum(len(ev["cids"]) for ev in PINHOLE_EVENTS[machine]),
        "ev_details": ev_details,
    }


def plot_first_tire_observability(diag_df: pd.DataFrame, out_path: Path) -> None:
    """Publication-grade clean heatmap of all 10 First-Tires (T1) full-month rank across physical channels & routes."""
    if not _HAS_MPL or plt is None:
        LOGGER.warning("matplotlib not installed in current interpreter; skipping PNG plot (use plot script with base python).")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        ("G1:p2_v_mean", "G1: P2 Valve"),
        ("G1:t_to_10bar", "G1: PressUp s"),
        ("G2:p3_std", "G2: P3 Fluct"),
        ("G3:dt_max_20", "G3: Exh 20s"),
        ("G3:dt_max_60", "G3: Exh 60s"),
        ("G4:p4_min", "G4: P4B Vac"),
        ("G4:dm_temp_avg", "G4: DM AvgT"),
        ("Route:U1_FDI_Joint", "U1: FDI"),
        ("Route:U2_Exh_SPE30", "U2: SPE30"),
        ("Route:U2_Exh_SPE60", "U2: SPE60"),
        ("Route:U2_Vac_SPE", "U2: VacSPE"),
        ("Route:U2_Multi_Qplus", "U2: Q+"),
        ("Route:U3_Conformal_Tippett", "U3: MinP"),
    ]
    events = diag_df["event_id"].tolist()
    ylabels = [
        f"{r['event_id']} ({r['loc'][:5]}, n={r['n_tires']}, al={r['plant_alarm']})"
        for _, r in diag_df.iterrows()
    ]
    mat = np.full((len(events), len(cols)), np.nan, dtype=np.float64)
    ann: list[list[str]] = []
    for i, (_, r) in enumerate(diag_df.iterrows()):
        row_ann = []
        for j, (ck, _) in enumerate(cols):
            val = r.get(f"{ck}__top_pct", np.nan)
            hit = bool(r.get(f"{ck}__hit5", False))
            if np.isfinite(val):
                # Map top_pct -> -log10(top_pct/100): 0.5% => 2.30, 5% => 1.30, 50% => 0.30
                mat[i, j] = -np.log10(max(val / 100.0, 1e-4))
                txt = f"{val:.2f}%" + ("\n[HIT]" if hit else "")
                row_ann.append(txt)
            else:
                row_ann.append("NA")
        ann.append(row_ann)

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=180)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#F0F0F0")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=3.0)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([lbl for _, lbl in cols], rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(events)))
    ax.set_yticklabels(ylabels, fontsize=8.5)

    for i in range(len(events)):
        for j in range(len(cols)):
            v = mat[i, j]
            color = "white" if (np.isfinite(v) and v >= 1.85) else "#1F2937"
            weight = "bold" if "[HIT]" in ann[i][j] else "normal"
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7.0, color=color, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("-log10(Full-Month Top Fraction)  [2.30 = Top 0.5%]", fontsize=8.5)
    ax.set_title(
        "T03-B01 First-Tire (T1) Causal Observability Across 7 Local Presses (10 Pinhole Events)\n"
        "Cell = Full-Month Normal Top-%; [HIT] = Causal Single-Tire Alarm at <=5.0 per-1000 FA Budget",
        fontsize=10.5,
        pad=10,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="T03-B01 full-month blind unsupervised pinhole observability audit.")
    parser.add_argument("--smoke", type=str, default="", help="Optional single machine name for fast smoke test.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    machines = [args.smoke] if args.smoke else list(ALL_7_MACHINES)

    # ================= STAGE A: STRICTLY BLIND STREAMING RUN (labels_read = 0!) =================
    locked_bundle: dict[str, dict[str, Any]] = {}
    manifest_machines: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for m in machines:
        tm = time.perf_counter()
        inp = load_machine_blind_inputs(m)
        ext = extract_machine_physics(
            pressure=inp["pressure"],
            temp=inp["temp"],
            starts=inp["starts"],
            anchor_sec=inp["anchors"],
            valve=inp["valve"],
            setpoint=inp["setpoint"],
            dm_temp=inp["dm_temp"],
            recipes=inp["recipes"],
        )
        res = run_blind_unsupervised_machine(
            starts=inp["starts"],
            X_raw=ext["X_raw"],
            W_exh=ext["W_exh"],
            W_vac=ext["W_vac"],
            aux=ext["aux"],
            regime_keys=ext["regime_keys"],
            caps=ext["caps"],
        )
        # Run forward-causal conformal alarms (alpha=0.005 and 0.0025) for all 24 features & all 10 routes
        feat_alarms: dict[tuple[str, float], dict[str, np.ndarray]] = {}
        for j, sp in enumerate(FEATURE_SPECS):
            if not res["active_feat"][j]:
                continue
            sc = res["Z_pos"][:, j]
            for alpha in (0.005, 0.0025):
                feat_alarms[(sp.name, alpha)] = apply_causal_conformal_alarms(
                    sc, inp["starts"], ext["regime_keys"], alpha=alpha
                )

        route_alarms: dict[tuple[str, float, str], dict[str, np.ndarray]] = {}
        for rn, sc in res["route_scores"].items():
            for alpha in (0.005, 0.0025):
                route_alarms[(rn, alpha, "raw")] = apply_causal_conformal_alarms(
                    sc, inp["starts"], ext["regime_keys"], alpha=alpha
                )
                route_alarms[(rn, alpha, "pw")] = apply_causal_conformal_alarms(
                    res["route_scores_pw"][rn], inp["starts"], ext["regime_keys"], alpha=alpha
                )

        # DM_TempAvg causality diagnostic (how often did DM update AFTER exhaust E inside cycle c?)
        dm_upd = ext["aux"]["dm_updated_post_e"]
        dm_rel = ext["aux"]["dm_update_rel_e"]
        dm_upd_frac = float(np.nanmean(dm_upd)) if ext["caps"]["has_dm"] else np.nan
        dm_rel_med = float(np.nanmedian(dm_rel[np.isfinite(dm_rel)])) if (ext["caps"]["has_dm"] and np.any(np.isfinite(dm_rel))) else np.nan
        n_regimes = int(len(set(ext["regime_keys"].tolist())))

        manifest_machines[m] = {
            "family": inp["family"],
            "n_cycles": int(len(inp["starts"])),
            "caps": ext["caps"],
            "has_recipe_id": bool(ext["has_recipe_id"]),
            "n_regimes": n_regimes,
            "dm_updated_post_e_frac": None if np.isnan(dm_upd_frac) else round(dm_upd_frac, 4),
            "dm_update_rel_e_med_s": None if np.isnan(dm_rel_med) else round(dm_rel_med, 1),
        }
        locked_bundle[m] = {
            "inp": inp,
            "ext": ext,
            "res": res,
            "feat_alarms": feat_alarms,
            "route_alarms": route_alarms,
        }
        npz_payload[f"{m}__Z_pos"] = res["Z_pos"].astype(np.float32)
        for rn, sc in res["route_scores"].items():
            npz_payload[f"{m}__{rn}"] = sc.astype(np.float32)
        LOGGER.info(
            "Blind-locked %-5s (%-15s): cycles=%4d regimes=%2d caps=%s dm_upd=%.1f%%(med=%.1fs) [%.1fs]",
            m,
            inp["family"],
            len(inp["starts"]),
            n_regimes,
            ext["caps"],
            0.0 if np.isnan(dm_upd_frac) else 100.0 * dm_upd_frac,
            -1.0 if np.isnan(dm_rel_med) else dm_rel_med,
            time.perf_counter() - tm,
        )

    # Lock blind predictions to disk BEFORE reading ANY label!
    lock_npz = OUT_DIR / ("smoke_locked_predictions.npz" if args.smoke else "locked_predictions.npz")
    np.savez_compressed(lock_npz, **npz_payload)
    lock_sha = hashlib.sha256(lock_npz.read_bytes()).hexdigest()
    manifest = {
        "stage": "T03-B01",
        "labels_read_before_lock": 0,
        "locked_npz": lock_npz.name,
        "locked_sha256": lock_sha,
        "machines": manifest_machines,
    }
    (OUT_DIR / ("smoke_manifest.json" if args.smoke else "locked_manifest.json")).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOGGER.info("Locked blind predictions (%s, sha256=%s...); now entering Stage B post-lock evaluation.", lock_npz.name, lock_sha[:12])

    # ================= STAGE B: POST-LOCK LABEL JOIN & AUDIT TABLES =================
    chan_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []
    ev_diag_map: dict[str, dict[str, Any]] = {}

    for m in machines:
        b = locked_bundle[m]
        inp = b["inp"]
        res = b["res"]
        masks = load_postlock_reference_masks(m, inp["cycle_ids"], inp["starts"])
        ref_m = masks["is_clean_ref"]
        is_pin = masks["is_pin"]

        for ev in PINHOLE_EVENTS[m]:
            ev_diag_map[ev["event_id"]] = {
                "event_id": ev["event_id"],
                "machine": m,
                "family": inp["family"],
                "loc": ev["loc"],
                "plant_alarm": ev["plant_alarm"],
                "t1_cid": ev["cids"][0],
                "n_tires": len(ev["cids"]),
            }

        # 1. Per-channel falsification (24 features x 2 alphas)
        for j, sp in enumerate(FEATURE_SPECS):
            if not res["active_feat"][j]:
                continue
            sc = res["Z_pos"][:, j]
            for alpha in (0.005, 0.0025):
                ao = b["feat_alarms"][(sp.name, alpha)]
                ev_m = evaluate_alarm_stream(
                    machine=m,
                    cycle_ids=inp["cycle_ids"],
                    starts=inp["starts"],
                    scores=sc,
                    ready=ao["ready_1"],
                    alarm=ao["alarm_1"],
                    ref_mask=ref_m,
                    is_pin=is_pin,
                )
                chan_rows.append(
                    {
                        "machine": m,
                        "family": inp["family"],
                        "group": sp.group,
                        "feature": sp.name,
                        "timing": sp.timing_bucket,
                        "alpha": alpha,
                        "n_ref_ready": ev_m["n_ref_ready"],
                        "cov_pct": round(ev_m["cov_pct"], 2),
                        "fa_cnt": ev_m["fa_cnt"],
                        "fa_pm": round(ev_m["fa_pm"], 3) if np.isfinite(ev_m["fa_pm"]) else np.nan,
                        "consec_fa": ev_m["consec_fa"],
                        "ft_new": ev_m["ft_new"],
                        "ft_cont": ev_m["ft_cont"],
                        "ft_any": ev_m["ft_any"],
                        "ev_hit": ev_m["ev_hit"],
                        "n_events": ev_m["n_events"],
                        "tire_hit": ev_m["tire_hit"],
                        "n_tires": ev_m["n_tires"],
                        "tires_saved_t1": ev_m["tires_saved_t1"],
                    }
                )
                if alpha == 0.005:
                    for ed in ev_m["ev_details"]:
                        ck = f"{sp.group.split('_')[0]}:{sp.name}"
                        ev_diag_map[ed["event_id"]][f"{ck}__rank"] = f"{ed['t1_rank_in_month']}/{ed['n_ref_month']}"
                        ev_diag_map[ed["event_id"]][f"{ck}__top_pct"] = round(ed["t1_top_pct"], 3) if np.isfinite(ed["t1_top_pct"]) else np.nan
                        ev_diag_map[ed["event_id"]][f"{ck}__hit5"] = bool(ed["t1_alarm"])

        # 2. Primary Routes U1/U2/U3 (Single-tire T1 primary + Secondary 2-of-2 & pre-whitened)
        for rn, sc_raw in res["route_scores"].items():
            for alpha in (0.005, 0.0025):
                for mode_tag, sc_use in (("raw", sc_raw), ("pw", res["route_scores_pw"][rn])):
                    ao = b["route_alarms"][(rn, alpha, mode_tag)]
                    # Single-tire primary evaluation
                    ev1 = evaluate_alarm_stream(
                        machine=m,
                        cycle_ids=inp["cycle_ids"],
                        starts=inp["starts"],
                        scores=sc_use,
                        ready=ao["ready_1"],
                        alarm=ao["alarm_1"],
                        ref_mask=ref_m,
                        is_pin=is_pin,
                    )
                    route_rows.append(
                        {
                            "machine": m,
                            "family": inp["family"],
                            "route": rn,
                            "mode": f"T1_single_{mode_tag}",
                            "alpha": alpha,
                            "n_ref_ready": ev1["n_ref_ready"],
                            "cov_pct": round(ev1["cov_pct"], 2),
                            "fa_cnt": ev1["fa_cnt"],
                            "fa_pm": round(ev1["fa_pm"], 3) if np.isfinite(ev1["fa_pm"]) else np.nan,
                            "consec_fa": ev1["consec_fa"],
                            "ft_new": ev1["ft_new"],
                            "ft_cont": ev1["ft_cont"],
                            "ft_any": ev1["ft_any"],
                            "t2_hit": ev1["t2_hit"],
                            "ev_hit": ev1["ev_hit"],
                            "n_events": ev1["n_events"],
                            "tire_hit": ev1["tire_hit"],
                            "n_tires": ev1["n_tires"],
                            "tires_saved_t1": ev1["tires_saved_t1"],
                            "tires_saved_t2": ev1["tires_saved_t2"],
                        }
                    )
                    if alpha == 0.005 and mode_tag == "raw":
                        for ed in ev1["ev_details"]:
                            ck = f"Route:{rn}"
                            ev_diag_map[ed["event_id"]][f"{ck}__rank"] = f"{ed['t1_rank_in_month']}/{ed['n_ref_month']}"
                            ev_diag_map[ed["event_id"]][f"{ck}__top_pct"] = round(ed["t1_top_pct"], 3) if np.isfinite(ed["t1_top_pct"]) else np.nan
                            ev_diag_map[ed["event_id"]][f"{ck}__hit5"] = bool(ed["t1_alarm"])
                            ev_diag_map[ed["event_id"]][f"{ck}__new5"] = bool(ed["t1_new_onset"])
                            ev_diag_map[ed["event_id"]][f"{ck}__prev1_al"] = bool(ed["prev1_alarm"])
                            ev_diag_map[ed["event_id"]][f"{ck}__any_hit"] = bool(ed["any_hit"])

                    # Empirical pair-calibrated 2-of-2 secondary diagnostic (raw & pre-whitened)
                    ev2 = evaluate_alarm_stream(
                        machine=m,
                        cycle_ids=inp["cycle_ids"],
                        starts=inp["starts"],
                        scores=ao["m2_score"],
                        ready=ao["ready_2"],
                        alarm=ao["alarm_2"],
                        ref_mask=ref_m,
                        is_pin=is_pin,
                    )
                    route_rows.append(
                        {
                            "machine": m,
                            "family": inp["family"],
                            "route": rn,
                            "mode": f"Sec_2of2_{mode_tag}",
                            "alpha": alpha,
                            "n_ref_ready": ev2["n_ref_ready"],
                            "cov_pct": round(ev2["cov_pct"], 2),
                            "fa_cnt": ev2["fa_cnt"],
                            "fa_pm": round(ev2["fa_pm"], 3) if np.isfinite(ev2["fa_pm"]) else np.nan,
                            "consec_fa": ev2["consec_fa"],
                            "ft_new": ev2["ft_new"],
                            "ft_cont": ev2["ft_cont"],
                            "ft_any": ev2["ft_any"],
                            "t2_hit": ev2["t2_hit"],
                            "ev_hit": ev2["ev_hit"],
                            "n_events": ev2["n_events"],
                            "tire_hit": ev2["tire_hit"],
                            "n_tires": ev2["n_tires"],
                            "tires_saved_t1": ev2["tires_saved_t1"],
                            "tires_saved_t2": ev2["tires_saved_t2"],
                        }
                    )

    df_chan = pd.DataFrame(chan_rows)
    df_route = pd.DataFrame(route_rows)
    df_diag = pd.DataFrame(list(ev_diag_map.values()))

    # Add best single-channel & best route summary columns per T1 event
    best_ch_names, best_ch_pcts, best_rt_names, best_rt_pcts = [], [], [], []
    for _, r in df_diag.iterrows():
        c_cands = [(k.replace("__top_pct", ""), float(r[k])) for k in df_diag.columns if k.startswith("G") and k.endswith("__top_pct") and np.isfinite(r[k])]
        r_cands = [(k.replace("__top_pct", ""), float(r[k])) for k in df_diag.columns if k.startswith("Route:") and k.endswith("__top_pct") and np.isfinite(r[k])]
        if c_cands:
            bc = min(c_cands, key=lambda x: x[1])
            best_ch_names.append(bc[0]); best_ch_pcts.append(bc[1])
        else:
            best_ch_names.append("NA"); best_ch_pcts.append(np.nan)
        if r_cands:
            br = min(r_cands, key=lambda x: x[1])
            best_rt_names.append(br[0]); best_rt_pcts.append(br[1])
        else:
            best_rt_names.append("NA"); best_rt_pcts.append(np.nan)
    df_diag["best_channel"] = best_ch_names
    df_diag["best_channel_top_pct"] = best_ch_pcts
    df_diag["best_route"] = best_rt_names
    df_diag["best_route_top_pct"] = best_rt_pcts

    prefix = "smoke_" if args.smoke else "b01_"
    df_chan.to_csv(OUT_DIR / f"{prefix}channel_falsification.csv", index=False)
    df_route.to_csv(OUT_DIR / f"{prefix}route_comparison.csv", index=False)
    df_diag.to_csv(OUT_DIR / f"{prefix}first_tire_diagnosis.csv", index=False)

    if not args.smoke:
        plot_first_tire_observability(df_diag, FIG_DIR / "b01_first_tire_observability.png")

    # ================= CONSOLE SUMMARY REPORT =================
    print("\n================ T03-B01 CHANNEL FALSIFICATION SUMMARY (alpha=0.005, Single-Tire T1) ================")
    c5 = df_chan[df_chan["alpha"] == 0.005]
    agg_c = (
        c5.groupby(["group", "feature", "timing"], as_index=False)
        .agg(
            machines=("machine", "count"),
            n_ev=("n_events", "sum"),
            ft_new=("ft_new", "sum"),
            ft_cont=("ft_cont", "sum"),
            ev_hit=("ev_hit", "sum"),
            tire_hit=("tire_hit", "sum"),
            n_tires=("n_tires", "sum"),
            tot_fa=("fa_cnt", "sum"),
            tot_ref=("n_ref_ready", "sum"),
            max_fa_pm=("fa_pm", "max"),
            pass5=("fa_pm", lambda s: int(np.sum(s <= 5.0))),
        )
    )
    agg_c["tot_fa_pm"] = (1000.0 * agg_c["tot_fa"] / agg_c["tot_ref"]).round(2)
    agg_c["max_fa_pm"] = agg_c["max_fa_pm"].round(2)
    print(agg_c.sort_values(["ft_new", "ft_cont", "ev_hit", "tot_fa_pm"], ascending=[False, False, False, True]).to_string(index=False))

    print("\n================ T03-B01 UNSUPERVISED ROUTES COMPARISON (alpha=0.005, T1 Single-Tire Primary) ================")
    r5 = df_route[(df_route["alpha"] == 0.005) & (df_route["mode"].isin(["T1_single_raw", "T1_single_pw", "Sec_2of2_raw"]))]
    agg_r = (
        r5.groupby(["mode", "route"], as_index=False)
        .agg(
            n_m=("machine", "count"),
            n_ev=("n_events", "sum"),
            ft_new=("ft_new", "sum"),
            ft_cont=("ft_cont", "sum"),
            t2_hit=("t2_hit", "sum"),
            ev_hit=("ev_hit", "sum"),
            tire_hit=("tire_hit", "sum"),
            saved_t1=("tires_saved_t1", "sum"),
            tot_fa=("fa_cnt", "sum"),
            tot_ref=("n_ref_ready", "sum"),
            max_fa_pm=("fa_pm", "max"),
            pass5=("fa_pm", lambda s: int(np.sum(s <= 5.0))),
            max_consec=("consec_fa", "max"),
        )
    )
    agg_r["tot_fa_pm"] = (1000.0 * agg_r["tot_fa"] / agg_r["tot_ref"]).round(2)
    agg_r["max_fa_pm"] = agg_r["max_fa_pm"].round(2)
    print(agg_r.sort_values(["mode", "ft_new", "ev_hit", "tot_fa_pm"], ascending=[True, False, False, True]).to_string(index=False))

    print("\n================ ALL 10 FIRST-TIRES (T1) FULL-MONTH NORMAL RANK DIAGNOSIS ================")
    show_cols = ["event_id", "family", "loc", "plant_alarm", "n_tires", "best_channel", "best_channel_top_pct", "best_route", "best_route_top_pct"]
    print(df_diag[show_cols].to_string(index=False))

    LOGGER.info("Finished T03-B01 audit in %.1fs", time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
