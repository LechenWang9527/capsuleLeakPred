"""T02-B04-R02 Blind Lock Runner (labels_read_before_lock = 0).

Runs Engine 1 v2 (adaptive hot-start early cooling + causal rolling conformal)
alone and fused with C1 (both M0_online 5‰ and distributed NP 10‰ splits) across
all 12 historical machines + 3 separate PT100 presses, locking all 15 CSVs via
SHA-256 BEFORE any label files are read.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engines import reproduce_c1_branch
from engines_r02 import decide_rolling_conformal_branch, hot_start_early_cooling_v2
from run_b04_r01 import load_machine_blind

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b04_r02_run")

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = Path(__file__).with_name("config_r02.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_two(
    c1_sc: np.ndarray, c1_al: np.ndarray, c1_t: np.ndarray,
    e1_sc: np.ndarray, e1_al: np.ndarray, e1_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc = c1_sc | e1_sc
    t_c1 = np.where(c1_al, c1_t, np.inf)
    t_e1 = np.where(e1_al, e1_t, np.inf)
    al = c1_al | e1_al
    e1_first = e1_al & (t_e1 < t_c1)
    tm = np.where(al, np.fmin(t_c1, t_e1), np.nan)
    br = np.where(e1_first, "early_v2", np.where(c1_al, "c1", ""))
    return sc, al, tm, br


def main() -> int:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    run_id = sys.argv[1] if len(sys.argv) > 1 else "r02_run01"
    out_dir = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm" / run_id
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    c1_dir = ROOT / cfg["c1_folds_dir"]
    hashes: dict[str, str] = {}
    all_meta: dict[str, Any] = {"machines": {}, "pt100": {}}

    # 1. All 12 historical machines strictly blind
    for machine in cfg["machines"]:
        t0 = time.perf_counter()
        split, raw = load_machine_blind(cfg, machine)
        cp = pd.read_csv(c1_dir / f"{machine}_full.csv")
        base_ev = pd.read_csv(c1_dir / f"{machine}_baseline.csv")

        ev_mask = split["role"].eq("eval").to_numpy()
        ev_cids = split.loc[ev_mask, "cycle_idx"].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(ev_cids, base_ev["cycle_idx"].to_numpy(dtype=np.int64))

        # Reconstruct full-length M0_online arrays (blind: baseline.csv contains zero labels!)
        n = len(split)
        m0o_sc = np.zeros(n, dtype=bool)
        m0o_al = np.zeros(n, dtype=bool)
        m0o_t = np.full(n, np.nan)
        m0o_sc[ev_mask] = base_ev["scorable"].astype(bool).to_numpy()
        m0o_al[ev_mask] = base_ev["alarm"].astype(bool).to_numpy()
        m0o_t[ev_mask] = split.loc[ev_mask, "anchor_s"].to_numpy(dtype=np.float64) + base_ev["first_tau_s"].to_numpy(dtype=np.float64)

        e1 = hot_start_early_cooling_v2(split, raw, cfg)
        s_e1 = e1["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1["e1_offset_s"].to_numpy(dtype=np.float64)
        rec_e1 = e1["e1_recipe"].to_numpy(dtype=np.float64)

        e1_a4 = decide_rolling_conformal_branch(split, s_e1, off_e1, rec_e1, cfg, alpha=0.004)
        e1_a3 = decide_rolling_conformal_branch(split, s_e1, off_e1, rec_e1, cfg, alpha=0.003)

        c1_a6 = reproduce_c1_branch(split, cp, cfg, alpha=0.006, relax_gate=False)
        c1_a7 = reproduce_c1_branch(split, cp, cfg, alpha=0.007, relax_gate=False)
        c1_a10 = reproduce_c1_branch(split, cp, cfg, alpha=0.010, relax_gate=False)

        out_df = split.loc[ev_mask, ["cycle_idx", "start_s", "anchor_s"]].copy()
        out_df.insert(0, "machine", machine)
        out_df["e1_t_init"] = e1["e1_t_init"].to_numpy()[ev_mask]
        out_df["e1_t_later"] = e1["e1_t_later"].to_numpy()[ev_mask]
        out_df["e1_drop_c"] = e1["e1_drop_c"].to_numpy()[ev_mask]
        out_df["e1_gate_pass"] = e1["e1_gate_pass"].to_numpy()[ev_mask]
        out_df["e1_score"] = s_e1[ev_mask]
        out_df["e1_thr_4pm"] = e1_a4["threshold"][ev_mask]

        arm_specs = {
            "M0_online": (m0o_sc, m0o_al, m0o_t, np.where(m0o_al, "c1", "")),
            "M1a_C1_10pm": (c1_a10["scorable"], c1_a10["alarm"], c1_a10["alarm_s"], np.where(c1_a10["alarm"], "c1", "")),
            "R02_E1v2_Only4pm": (e1_a4["scorable"], e1_a4["alarm"], e1_a4["alarm_s"], np.where(e1_a4["alarm"], "early_v2", "")),
            "R02_Online_Main": _merge_two(m0o_sc, m0o_al, m0o_t, e1_a4["scorable"], e1_a4["alarm"], e1_a4["alarm_s"]),
            "R02_NP10_Split64": _merge_two(c1_a6["scorable"], c1_a6["alarm"], c1_a6["alarm_s"], e1_a4["scorable"], e1_a4["alarm"], e1_a4["alarm_s"]),
            "R02_NP10_Split73": _merge_two(c1_a7["scorable"], c1_a7["alarm"], c1_a7["alarm_s"], e1_a3["scorable"], e1_a3["alarm"], e1_a3["alarm_s"]),
        }
        for aname, (sc_a, al_a, tm_a, br_a) in arm_specs.items():
            out_df[f"{aname}_scorable"] = sc_a[ev_mask]
            out_df[f"{aname}_alarm"] = al_a[ev_mask]
            out_df[f"{aname}_time"] = tm_a[ev_mask]
            out_df[f"{aname}_branch"] = br_a[ev_mask]

        p_out = out_dir / f"{machine}_decisions.csv"
        out_df.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        all_meta["machines"][machine] = {
            "e1_active": e1_a4["active"],
            "e1_cal_n": int(np.sum(split["role"].eq("cal").to_numpy() & np.isfinite(s_e1))),
            "c1_thr_6pm": c1_a6["threshold"],
            "c1_thr_7pm": c1_a7["threshold"],
            "c1_thr_10pm": c1_a10["threshold"],
        }
        LOG.info("Machine %s R02 blind scoring done in %.2fs (e1_cal_n=%d)", machine, time.perf_counter() - t0, all_meta["machines"][machine]["e1_cal_n"])

    # 2. Separate 3-machine PT100 cross-sensor regression
    pt_dir = ROOT / cfg["pt100_dir"]
    pt_base = ROOT / cfg["pt100_baseline_dir"]
    for pm in ("CUG07", "CUF02", "CUC02"):
        split = pd.read_csv(pt_base / f"{pm}_split.csv")
        cp = pd.read_csv(pt_base / f"{pm}_full.csv")
        with np.load(pt_dir / f"{pm}.npz", allow_pickle=True) as z:
            raw = {
                "temp": z["pt100"].astype(np.float64),
                "pressure": z["pressure"].astype(np.float64),
                "barcode": z["barcode"].astype(np.float64),
                "recipe": z["recipe"].astype(np.float64),
            }
        e1 = hot_start_early_cooling_v2(split, raw, cfg)
        s_e1 = e1["e1_score"].to_numpy(dtype=np.float64)
        off_e1 = e1["e1_offset_s"].to_numpy(dtype=np.float64)
        rec_e1 = e1["e1_recipe"].to_numpy(dtype=np.float64)

        m0_pt = reproduce_c1_branch(split, cp, cfg, alpha=0.005, relax_gate=False)
        c1_6 = reproduce_c1_branch(split, cp, cfg, alpha=0.006, relax_gate=False)
        e1_4 = decide_rolling_conformal_branch(split, s_e1, off_e1, rec_e1, cfg, alpha=0.004)
        e1_3 = decide_rolling_conformal_branch(split, s_e1, off_e1, rec_e1, cfg, alpha=0.003)

        f_main = _merge_two(m0_pt["scorable"], m0_pt["alarm"], m0_pt["alarm_s"], e1_4["scorable"], e1_4["alarm"], e1_4["alarm_s"])
        f_64 = _merge_two(c1_6["scorable"], c1_6["alarm"], c1_6["alarm_s"], e1_4["scorable"], e1_4["alarm"], e1_4["alarm_s"])
        f_73 = _merge_two(reproduce_c1_branch(split, cp, cfg, alpha=0.007)["scorable"],
                          reproduce_c1_branch(split, cp, cfg, alpha=0.007)["alarm"],
                          reproduce_c1_branch(split, cp, cfg, alpha=0.007)["alarm_s"],
                          e1_3["scorable"], e1_3["alarm"], e1_3["alarm_s"])

        ev = split["role"].eq("eval").to_numpy()
        pdf = split.loc[ev, ["cycle_idx", "start_s", "anchor_s"]].copy()
        pdf.insert(0, "machine", pm)
        pdf["e1_score"] = s_e1[ev]
        for tag, (sc_a, al_a, tm_a, br_a) in [
            ("M0_5pm", (m0_pt["scorable"], m0_pt["alarm"], m0_pt["alarm_s"], np.where(m0_pt["alarm"], "c1", ""))),
            ("R02_Online_Main", f_main),
            ("R02_NP10_Split64", f_64),
            ("R02_NP10_Split73", f_73),
        ]:
            pdf[f"{tag}_scorable"] = sc_a[ev]
            pdf[f"{tag}_alarm"] = al_a[ev]
            pdf[f"{tag}_time"] = tm_a[ev]
            pdf[f"{tag}_branch"] = br_a[ev]
        p_out = out_dir / f"pt100_{pm}_decisions.csv"
        pdf.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        LOG.info("PT100 %s R02 locked (eval=%d)", pm, len(pdf))

    lock_payload = {
        "stage": cfg["stage"],
        "run_id": run_id,
        "labels_read_before_lock": 0,
        "files_sha256": hashes,
    }
    (out_dir / "prediction_hashes.json").write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    (out_dir / "run_meta.json").write_text(json.dumps(all_meta, indent=2, default=str), encoding="utf-8")
    LOG.info("Locked %d blind prediction files at %s (labels_read_before_lock=0)", len(hashes), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
