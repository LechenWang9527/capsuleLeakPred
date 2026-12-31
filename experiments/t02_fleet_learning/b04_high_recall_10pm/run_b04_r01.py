"""T02-B04-R01 Blind Lock Runner (labels_read_before_lock = 0).

Runs all 7 pre-registered arms + D1 2-of-2 diagnostic on the 12 historical
machines using strictly causal, label-free inputs, plus runs the same locked
Engine 1 / Engine 3 / NP fusion on the 3 separate PT100 presses for regression
verification. Locks all decision CSVs via SHA-256 in prediction_hashes.json
BEFORE any label files are touched.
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
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import yaml

from engines import (
    consec_2of2_diagnostic,
    fuse_distributed_np,
    hot_start_early_cooling,
    mid_cycle_balance,
    phase_aligned_wide_exhaust,
    reproduce_c1_branch,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b04_r01_run")

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = Path(__file__).with_name("config_r01.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_legacy_tag(folder: Path, glob: str, tag: str) -> np.ndarray:
    path, = folder.glob(glob)
    fields = ["Tag", "QualityState", "Value"]
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(skip_rows=1, block_size=8 << 20),
        convert_options=pacsv.ConvertOptions(
            include_columns=fields,
            column_types={f: pa.string() for f in fields},
        ),
    )
    chunks = []
    for block in reader:
        part = block.filter(pc.equal(block[0], tag))
        if len(part):
            ok = pc.and_(pc.equal(part[1], "Good"), pc.not_equal(part[2], ""))
            chunks.append(pc.if_else(ok, part[2], None).cast(pa.float64()).to_numpy(False))
    if not chunks:
        raise ValueError(f"Missing tag {tag} in {path}")
    return np.concatenate(chunks)


def _load_cu308_raw(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    core = yaml.safe_load((ROOT / cfg["cu308_core"]).read_text(encoding="utf-8"))
    timing = core["timing"]
    cache = ROOT / cfg["cu308_cache"]
    base = cache / (cache / "CURRENT").read_text(encoding="utf-8").strip()
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    tags = {e["tag"]: e["file"] for e in manifest["channels"] if e["workcenter"] == "CU308"}
    p = _read_legacy_tag(ROOT / cfg["raw_legacy"] / "CU308", "*.csv", "CU308_CU_CU_" + cfg["pressure"])
    if len(p) != core["inputs"]["cu308"]["expected_pressure_len"]:
        raise ValueError("CU308 pressure length mismatch")
    epoch = pd.Timestamp(timing["epoch_iso"], tz=timing["timezone"]).timestamp()
    grid = epoch + np.arange(len(p)) + 0.001
    out: dict[str, np.ndarray] = {"pressure": p}
    for tag, name in [(cfg["temperature"], "temp"), ("Barcode_Actual", "barcode")]:
        frame = pd.read_parquet(base / tags[tag], columns=["t_sec", "val"])
        t = frame["t_sec"].to_numpy()
        idx = np.searchsorted(t, grid, side="right") - 1
        valid = idx >= 0
        if name == "temp":
            valid &= (grid - t[np.maximum(idx, 0)]) < 1.0
        vals = np.where(valid, frame["val"].to_numpy(dtype=np.float64)[idx], np.nan)
        if name == "temp":
            vals[(vals <= timing["valid_temp_min_c"]) | (vals >= timing["valid_temp_max_c"])] = np.nan
        out[name] = vals
    return out


def load_machine_blind(cfg: dict[str, Any], machine: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load strictly non-label split & waveform arrays for one machine."""
    with np.load(ROOT / cfg["lake_dir"] / f"{machine}_t02_lake.npz", allow_pickle=True) as lake:
        starts = lake["cycle_starts"].astype(np.int64)
        anchors = lake["cycle_anchor_sec"].astype(np.float64)
        roles = lake["cycle_split_role"].astype(str)
        recipes = lake["cycle_recipes"].astype(np.float64)

    split = pd.DataFrame(
        {"cycle_idx": np.arange(len(starts), dtype=np.int64), "start_s": starts, "anchor_s": anchors, "role": roles}
    )
    _, source = cfg["machines"][machine]
    if source == "fresh":
        raw = _load_cu308_raw(cfg)
    else:
        with np.load(ROOT / source / f"{machine}.npz", allow_pickle=True) as arrays:
            raw = {
                k: arrays[k].astype(np.float64)
                for k in ("temp", "pressure", "valve", "barcode", "recipe")
                if k in arrays
            }
            if "starts" in arrays:
                np.testing.assert_array_equal(arrays["starts"].astype(np.int64), starts)
        if "barcode" not in raw:
            raw["barcode"] = _read_legacy_tag(
                ROOT / cfg["raw_legacy"] / machine, "*tags*.csv", f"{machine}_CU_INF_Barcode_Actual"
            )
    if "recipe" not in raw:
        if len(np.unique(recipes)) != 1:
            raise ValueError(f"{machine}: missing second-level recipe for multi-recipe machine")
        raw["recipe"] = np.broadcast_to(recipes[0], len(raw["pressure"])).astype(np.float64)

    lengths = {len(v) for v in raw.values()}
    if len(lengths) != 1 or not np.all(np.diff(starts) > 0):
        raise ValueError(f"{machine}: timeline mismatch {lengths}")
    observed = raw["recipe"][starts]
    valid = observed > 0
    np.testing.assert_array_equal(observed[valid], recipes[valid])
    return split, raw


def _run_all_arms_on_machine(
    machine: str,
    split: pd.DataFrame,
    raw: dict[str, np.ndarray],
    cp: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.perf_counter()
    e1 = hot_start_early_cooling(split, raw, cfg)
    e2 = mid_cycle_balance(split, raw, cfg)
    e3, e3_ev = phase_aligned_wide_exhaust(split, raw, cfg)

    a_base = float(cfg["alpha_base"])
    a_tgt = float(cfg["alpha_target"])
    splits = cfg["np_splits"]

    arms: dict[str, dict[str, Any]] = {}
    # M0: Exact C1 baseline at 5‰
    m0 = reproduce_c1_branch(split, cp, cfg, alpha=a_base, relax_gate=False)
    arms["M0"] = {
        "scorable": m0["scorable"], "alarm": m0["alarm"], "alarm_s": m0["alarm_s"],
        "branch": np.where(m0["alarm"], "c1", ""), "meta": {"thr": m0["threshold"], "n_cal": m0["n_cal"]},
    }
    # M1a: C1 budget relaxed to 10‰ (same physical gate)
    m1a = reproduce_c1_branch(split, cp, cfg, alpha=a_tgt, relax_gate=False)
    arms["M1a"] = {
        "scorable": m1a["scorable"], "alarm": m1a["alarm"], "alarm_s": m1a["alarm_s"],
        "branch": np.where(m1a["alarm"], "c1", ""), "meta": {"thr": m1a["threshold"], "n_cal": m1a["n_cal"]},
    }
    # M1b: C1 at 10‰ + relaxed physical gate (1.5C / 1.0C)
    m1b = reproduce_c1_branch(split, cp, cfg, alpha=a_tgt, relax_gate=True)
    arms["M1b"] = {
        "scorable": m1b["scorable"], "alarm": m1b["alarm"], "alarm_s": m1b["alarm_s"],
        "branch": np.where(m1b["alarm"], "c1", ""), "meta": {"thr": m1b["threshold"], "n_cal": m1b["n_cal"]},
    }
    # M2: Engine 1 (Hot-Start Early Cooling) + C1 under 10‰
    arms["M2"] = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, splits["M2_HotCool_Plus_C1"], a_tgt)
    # M3: Engine 3 (Phase-Aligned Wide Exhaust 0..45s) + C1 under 10‰
    arms["M3"] = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, splits["M3_PhaseWide_Plus_C1"], a_tgt)
    # M4: Engine 2 (Mid-Cycle Balance) + C1 under 10‰
    arms["M4"] = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, splits["M4_MidBalance_Plus_C1"], a_tgt)
    # M5: Tri-Engine NP Fusion (C1 + Engine 1 + Engine 3) under 10‰
    arms["M5"] = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, splits["M5_TriEngine_NP10pm"], a_tgt)

    # Diagnostic D1: M5 OR consecutive 2-of-2 weak signal on (e1_score or e3_score)
    starts = split["start_s"].to_numpy(dtype=np.int64)
    rec_start = raw["recipe"][starts]
    weak_s = np.fmax(
        np.where(np.isfinite(e1["e1_score"]), e1["e1_score"], 0.0),
        np.where(np.isfinite(e3["e3_score"]), e3["e3_score"], 0.0),
    )
    weak_s = np.where(arms["M5"]["scorable"], weak_s, np.nan)
    off_d1 = np.where(
        np.isfinite(split["anchor_s"]),
        split["anchor_s"].to_numpy(dtype=np.float64) - starts + 45.0,
        e1["e1_offset_s"].to_numpy(dtype=np.float64),
    )
    d1_pair_al, d1_pair_s, d1_thr = consec_2of2_diagnostic(split, weak_s, off_d1, rec_start, cfg)
    d1_al = arms["M5"]["alarm"] | d1_pair_al
    d1_t = np.fmin(
        np.where(arms["M5"]["alarm"], arms["M5"]["alarm_s"], np.inf),
        np.where(d1_pair_al, d1_pair_s, np.inf),
    )
    arms["D1"] = {
        "scorable": arms["M5"]["scorable"],
        "alarm": d1_al,
        "alarm_s": np.where(d1_al, d1_t, np.nan),
        "branch": np.where(arms["M5"]["alarm"], arms["M5"]["branch"], np.where(d1_pair_al, "consec_2of2", "")),
        "meta": {"pair_thr": d1_thr},
    }

    # Assemble eval-only decision table
    eval_mask = split["role"].eq("eval").to_numpy()
    out_df = split.loc[eval_mask, ["cycle_idx", "start_s", "anchor_s"]].copy()
    out_df.insert(0, "machine", machine)
    out_df["c1_z_ungated"] = m0["z_ungated"][eval_mask]
    out_df["e1_t_init"] = e1["e1_t_init"].to_numpy()[eval_mask]
    out_df["e1_t_later"] = e1["e1_t_later"].to_numpy()[eval_mask]
    out_df["e1_drop_c"] = e1["e1_drop_c"].to_numpy()[eval_mask]
    out_df["e1_raw_drop_z"] = e1["e1_raw_drop_z"].to_numpy()[eval_mask]
    out_df["e1_gate_pass"] = e1["e1_gate_pass"].to_numpy()[eval_mask]
    out_df["e1_score"] = e1["e1_score"].to_numpy()[eval_mask]
    out_df["e2_score"] = e2["e2_score"].to_numpy()[eval_mask]
    out_df["e3_score"] = e3["e3_score"].to_numpy()[eval_mask]
    out_df["e3_best_tau"] = e3["e3_best_tau"].to_numpy()[eval_mask]
    out_df["e3_best_rise"] = e3["e3_best_rise"].to_numpy()[eval_mask]

    for arm_name, ares in arms.items():
        out_df[f"{arm_name}_scorable"] = ares["scorable"][eval_mask]
        out_df[f"{arm_name}_alarm"] = ares["alarm"][eval_mask]
        out_df[f"{arm_name}_time"] = ares["alarm_s"][eval_mask]
        out_df[f"{arm_name}_branch"] = ares["branch"][eval_mask]

    elapsed = time.perf_counter() - t0
    LOG.info("Machine %s blind scoring finished in %.2fs (eval=%d)", machine, elapsed, len(out_df))
    meta = {k: v["meta"] for k, v in arms.items()}
    return out_df, meta


def main() -> int:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    run_id = sys.argv[1] if len(sys.argv) > 1 else "r01_run01"
    out_dir = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm" / run_id
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save exact config snapshot
    (out_dir / "config_snapshot.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    c1_dir = ROOT / cfg["c1_folds_dir"]
    hashes: dict[str, str] = {}
    all_meta: dict[str, Any] = {"machines": {}, "pt100": {}}

    # 1. Run all 12 historical machines strictly blind
    for machine in cfg["machines"]:
        split, raw = load_machine_blind(cfg, machine)
        cp = pd.read_csv(c1_dir / f"{machine}_full.csv")
        dec_df, meta = _run_all_arms_on_machine(machine, split, raw, cp, cfg)
        p_out = out_dir / f"{machine}_decisions.csv"
        dec_df.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        all_meta["machines"][machine] = meta

    # 2. Run separate cross-sensor regression on the 3 PT100 machines (CUG07, CUF02, CUC02)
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
        e1 = hot_start_early_cooling(split, raw, cfg)
        e2 = mid_cycle_balance(split, raw, cfg)
        e3, e3_ev = phase_aligned_wide_exhaust(split, raw, cfg)

        m0_pt = reproduce_c1_branch(split, cp, cfg, alpha=float(cfg["alpha_base"]), relax_gate=False)
        m2_5pm = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, cfg["np_splits"]["M2_HotCool_Plus_C1"], 0.005)
        m2_10pm = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, cfg["np_splits"]["M2_HotCool_Plus_C1"], 0.010)
        m5_10pm = fuse_distributed_np(split, cp, e1, e2, e3, e3_ev, cfg, cfg["np_splits"]["M5_TriEngine_NP10pm"], 0.010)

        ev = split["role"].eq("eval").to_numpy()
        pdf = split.loc[ev, ["cycle_idx", "start_s", "anchor_s"]].copy()
        pdf.insert(0, "machine", pm)
        pdf["e1_gate_pass"] = e1["e1_gate_pass"].to_numpy()[ev]
        pdf["e1_score"] = e1["e1_score"].to_numpy()[ev]
        pdf["e3_score"] = e3["e3_score"].to_numpy()[ev]
        for tag, res in [("M0_5pm", m0_pt), ("M2_5pm", m2_5pm), ("M2_10pm", m2_10pm), ("M5_10pm", m5_10pm)]:
            pdf[f"{tag}_scorable"] = res["scorable"][ev]
            pdf[f"{tag}_alarm"] = res["alarm"][ev]
            pdf[f"{tag}_time"] = res["alarm_s"][ev]
            if "branch" in res:
                pdf[f"{tag}_branch"] = res["branch"][ev]
        p_out = out_dir / f"pt100_{pm}_decisions.csv"
        pdf.to_csv(p_out, index=False, encoding="utf-8")
        hashes[p_out.name] = _sha256_file(p_out)
        all_meta["pt100"][pm] = {"M2_5pm": m2_5pm["meta"], "M2_10pm": m2_10pm["meta"], "M5_10pm": m5_10pm["meta"]}
        LOG.info("PT100 regression %s locked (eval=%d)", pm, len(pdf))

    # 3. Write SHA-256 lock file BEFORE any labels are ever read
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
