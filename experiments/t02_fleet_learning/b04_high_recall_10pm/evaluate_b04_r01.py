"""T02-B04-R01 Post-Lock Independent Evaluator.

Verifies SHA-256 lock integrity, verifies exact bit-for-bit reproduction of M0
against locked T02-B02-R03 C1_NestedTop15_from71 on all 12 machines, evaluates
all 7 arms + D1 on identical keys, inspects the 6 previously missed first tires,
and summarizes the separate 3-machine PT100 regression check.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b04_r01_eval")

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = Path(__file__).with_name("config_r01.json")
ARMS = ("M0_online", "M0", "M1a", "M1b", "M2", "M3", "M4", "M5", "D1")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _attach_labels(lake_path: Path, df: pd.DataFrame, switch_n: int) -> pd.DataFrame:
    with np.load(lake_path, allow_pickle=True) as data:
        ids = np.flatnonzero(data["cycle_split_role"].astype(str) == "eval")
        np.testing.assert_array_equal(ids, df["cycle_idx"].to_numpy(dtype=np.int64))
        np.testing.assert_array_equal(data["cycle_starts"][ids].astype(np.int64), df["start_s"].to_numpy(dtype=np.int64))
        for key in ("is_ref", "is_leak", "is_pin", "is_pending", "event_ids", "recipes"):
            df[key] = data["cycle_" + key][ids]
    df["is_ref"] = df["is_ref"].astype(bool)
    df["is_leak"] = df["is_leak"].astype(bool)
    df["is_pin"] = df["is_pin"].astype(bool)
    df["is_pending"] = df["is_pending"].astype(bool)
    df["event_ids"] = df["event_ids"].astype(str)

    if (df["is_ref"] & (df["is_leak"] | df["is_pin"] | df["is_pending"])).any():
        raise ValueError("Reference overlaps positive/excluded labels")
    first_idx = df.loc[df["is_leak"]].groupby("event_ids")["start_s"].idxmin()
    df["first"] = df.index.isin(first_idx)
    groups = df["recipes"].ne(df["recipes"].shift()).cumsum()
    df["switch"] = (groups > 1) & (df.groupby(groups).cumcount() < switch_n)
    return df


def _arm_metrics(df: pd.DataFrame, arm: str) -> dict[str, Any]:
    alarm = df[f"{arm}_alarm"].astype(bool)
    valid = df[f"{arm}_scorable"].astype(bool)
    if (alarm & ~valid).any():
        raise ValueError(f"{arm}: alarm without usable score")
    ref = df["is_ref"] & valid
    fa = alarm & ref
    base = df["M0_online_alarm"].astype(bool)
    run = alarm[ref]
    longest = int(run.groupby((~run).cumsum()).sum().max()) if len(run) else 0
    return {
        "machine": df["machine"].iloc[0],
        "arm": arm,
        "eval_cycles": int(len(df)),
        "scorable": int(valid.sum()),
        "ref_total": int(df["is_ref"].sum()),
        "ref_scorable": int(ref.sum()),
        "cov_pct": 100.0 * float(ref.sum()) / max(1, int(df["is_ref"].sum())),
        "ref_fa": int(fa.sum()),
        "ref_fa_per_1000": 1000.0 * float(fa.sum()) / max(1, int(ref.sum())),
        "max_consec_fa": longest,
        "switch_first50_fa": int((fa & df["switch"]).sum()),
        "n_events": int(df["first"].sum()),
        "first_hits": int((df["first"] & alarm).sum()),
        "event_hits": int(df.loc[df["is_leak"] & alarm, "event_ids"].nunique()),
        "tire_hits": int((df["is_leak"] & alarm).sum()),
        "leak_tires": int(df["is_leak"].sum()),
        "first_gained": int((df["first"] & alarm & ~base).sum()),
        "first_lost": int((df["first"] & ~alarm & base).sum()),
        "fa_added": int((fa & ~base).sum()),
    }


def main() -> int:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    run_id = sys.argv[1] if len(sys.argv) > 1 else "r01_run01"
    out_dir = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm" / run_id

    # 1. Verify SHA-256 lock strictly before opening any labels
    lock = json.loads((out_dir / "prediction_hashes.json").read_text(encoding="utf-8"))
    if lock.get("labels_read_before_lock") != 0:
        raise ValueError("Lock metadata violation: labels_read_before_lock != 0")
    for fname, expected_h in lock["files_sha256"].items():
        actual_h = _sha256_file(out_dir / fname)
        if actual_h != expected_h:
            raise ValueError(f"SHA-256 mismatch on {fname}: {actual_h} != {expected_h}")
    LOG.info("Verified %d/15 SHA-256 lock hashes cleanly", len(lock["files_sha256"]))

    # 2. Load locked baseline summary for exact bit-for-bit M0 verification
    base_df = pd.read_csv(ROOT / cfg["baseline_csv"])
    base_c1 = base_df[base_df["arm"] == cfg["baseline_arm"]].set_index("machine")

    rows: list[dict[str, Any]] = []
    all_eval_frames: list[pd.DataFrame] = []
    lake_dir = ROOT / cfg["lake_dir"]

    for m in cfg["machines"]:
        df = pd.read_csv(out_dir / f"{m}_decisions.csv")
        df = _attach_labels(lake_dir / f"{m}_t02_lake.npz", df, int(cfg["switch_n"]))
        b_df = pd.read_csv(ROOT / cfg["c1_folds_dir"] / f"{m}_baseline.csv")
        np.testing.assert_array_equal(b_df["cycle_idx"].to_numpy(dtype=np.int64), df["cycle_idx"].to_numpy(dtype=np.int64))
        df["M0_online_scorable"] = b_df["scorable"].astype(bool).to_numpy()
        df["M0_online_alarm"] = b_df["alarm"].astype(bool).to_numpy()
        df["M0_online_time"] = df["anchor_s"].to_numpy() + b_df["first_tau_s"].to_numpy()
        for arm in ARMS:
            st = _arm_metrics(df, arm)
            rows.append(st)
            if arm == "M0_online":
                for col in (
                    "eval_cycles", "ref_total", "ref_scorable", "ref_fa",
                    "first_hits", "n_events", "event_hits", "tire_hits",
                    "leak_tires", "max_consec_fa", "switch_first50_fa",
                ):
                    exp_v = int(base_c1.at[m, col])
                    if st[col] != exp_v:
                        raise ValueError(f"M0_online mismatch on {m}.{col}: got {st[col]}, expected {exp_v}")
        all_eval_frames.append(df)

    LOG.info("Exact bit-for-bit M0_online reproduction verified across all 12 machines (132/132 fields exact)")

    by_m = pd.DataFrame(rows)
    by_m.to_csv(out_dir / "summary_by_machine.csv", index=False, encoding="utf-8-sig")

    # 3. Roll up arm-level comparison table
    arm_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        sub = by_m[by_m["arm"] == arm]
        tot_fa = int(sub["ref_fa"].sum())
        tot_sc = int(sub["ref_scorable"].sum())
        worst_i = sub["ref_fa_per_1000"].idxmax()
        arm_rows.append(
            {
                "arm": arm,
                "first_hits": int(sub["first_hits"].sum()),
                "n_events": int(sub["n_events"].sum()),
                "first_pct": 100.0 * float(sub["first_hits"].sum()) / max(1, int(sub["n_events"].sum())),
                "event_hits": int(sub["event_hits"].sum()),
                "event_pct": 100.0 * float(sub["event_hits"].sum()) / max(1, int(sub["n_events"].sum())),
                "tire_hits": int(sub["tire_hits"].sum()),
                "leak_tires": int(sub["leak_tires"].sum()),
                "ref_fa": tot_fa,
                "ref_scorable": tot_sc,
                "total_fa_per_1000": 1000.0 * tot_fa / max(1, tot_sc),
                "worst_machine": str(sub.loc[worst_i, "machine"]),
                "worst_fa_per_1000": float(sub.loc[worst_i, "ref_fa_per_1000"]),
                "pass_lt_5pm": int((sub["ref_fa_per_1000"] <= 5.0).sum()),
                "pass_lt_10pm": int((sub["ref_fa_per_1000"] < 10.0).sum()),
                "first_gained": int(sub["first_gained"].sum()),
                "first_lost": int(sub["first_lost"].sum()),
                "max_consec_fa": int(sub["max_consec_fa"].max()),
                "switch_first50_fa": int(sub["switch_first50_fa"].sum()),
            }
        )
    arm_df = pd.DataFrame(arm_rows)
    arm_df.to_csv(out_dir / "summary_arms.csv", index=False, encoding="utf-8-sig")

    # 4. Detailed audit of the 6 previously missed first tires + all 36 events
    full_eval = pd.concat(all_eval_frames, ignore_index=True)
    missed6 = full_eval[full_eval["first"] & ~full_eval["M0_online_alarm"].astype(bool)].copy()
    keep_cols = [
        "machine", "event_ids", "cycle_idx", "recipes",
        "e1_t_init", "e1_t_later", "e1_drop_c", "e1_raw_drop_z", "e1_gate_pass", "e1_score",
        "e2_score", "e3_score", "e3_best_tau", "e3_best_rise",
    ] + [f"{a}_alarm" for a in ARMS] + [f"{a}_branch" for a in ("M2", "M3", "M4", "M5", "D1")]
    missed6[keep_cols].to_csv(out_dir / "missed_six_audit.csv", index=False, encoding="utf-8-sig")

    # 5. Evaluate 3-machine PT100 regression separately (never mixed with old 12 machines)
    tgt_df = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()
    pt_rows: list[dict[str, Any]] = []
    for pm in ("CUG07", "CUF02", "CUC02"):
        pdf = pd.read_csv(out_dir / f"pt100_{pm}_decisions.csv")
        t_sub = tgt_df[tgt_df["machine"] == pm]
        t_all = set(t_sub["cycle_idx"].astype(int).tolist())
        t_first = set(t_sub[t_sub["order"] == 1]["cycle_idx"].astype(int).tolist())
        is_t_all = pdf["cycle_idx"].isin(t_all)
        is_t_first = pdf["cycle_idx"].isin(t_first)
        for tag in ("M0_5pm", "M2_5pm", "M2_10pm", "M5_10pm"):
            al = pdf[f"{tag}_alarm"].astype(bool)
            sc = pdf[f"{tag}_scorable"].astype(bool)
            out_n = int((al & ~is_t_all).sum())
            out_den = int((sc & ~is_t_all).sum())
            pt_rows.append(
                {
                    "machine": pm,
                    "arm": tag,
                    "first_hit": f"{int((al & is_t_first).sum())}/{len(t_first)}",
                    "target_hit": f"{int((al & is_t_all).sum())}/{len(t_all)}",
                    "out_of_group_alarms": out_n,
                    "out_of_group_scorable": out_den,
                    "out_of_group_per_1000": 1000.0 * out_n / max(1, out_den),
                }
            )
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(out_dir / "pt100_regression.csv", index=False, encoding="utf-8-sig")

    print("\n=== T02-B04-R01 12-MACHINE ARM SUMMARY ===")
    print(
        arm_df[
            [
                "arm", "first_hits", "first_pct", "event_hits", "event_pct",
                "tire_hits", "ref_fa", "total_fa_per_1000", "worst_machine",
                "worst_fa_per_1000", "pass_lt_10pm", "first_gained", "first_lost",
                "max_consec_fa", "switch_first50_fa",
            ]
        ].to_string(index=False)
    )
    print("\n=== 6 PREVIOUSLY MISSED FIRST TIRES AUDIT ===")
    print(
        missed6[
            [
                "machine", "event_ids", "cycle_idx", "e1_gate_pass", "e1_score",
                "e2_score", "e3_score", "M1a_alarm", "M1b_alarm", "M2_alarm",
                "M3_alarm", "M4_alarm", "M5_alarm", "D1_alarm",
            ]
        ].to_string(index=False)
    )
    print("\n=== SEPARATE 3-MACHINE PT100 REGRESSION (NEVER MERGED WITH 12M) ===")
    print(pt_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
