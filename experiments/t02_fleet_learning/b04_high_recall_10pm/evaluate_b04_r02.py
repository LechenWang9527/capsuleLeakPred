"""T02-B04-R02 Post-Lock Independent Evaluator."""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluate_b04_r01 import _arm_metrics, _attach_labels

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b04_r02_eval")

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = Path(__file__).with_name("config_r02.json")
ARMS = ("M0_online", "M1a_C1_10pm", "R02_E1v2_Only4pm", "R02_Online_Main", "R02_NP10_Split64", "R02_NP10_Split73")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    run_id = sys.argv[1] if len(sys.argv) > 1 else "r02_run01"
    out_dir = ROOT / "experiments/t02_fleet_learning/results/b04_high_recall_10pm" / run_id

    lock = json.loads((out_dir / "prediction_hashes.json").read_text(encoding="utf-8"))
    if lock.get("labels_read_before_lock") != 0:
        raise ValueError("Lock metadata violation")
    for fname, exp_h in lock["files_sha256"].items():
        act_h = _sha256_file(out_dir / fname)
        if act_h != exp_h:
            raise ValueError(f"SHA-256 mismatch on {fname}")
    LOG.info("Verified %d/15 SHA-256 lock hashes cleanly", len(lock["files_sha256"]))

    base_df = pd.read_csv(ROOT / cfg["baseline_csv"])
    base_c1 = base_df[base_df["arm"] == cfg["baseline_arm"]].set_index("machine")
    lake_dir = ROOT / cfg["lake_dir"]

    rows: list[dict[str, Any]] = []
    all_frames: list[pd.DataFrame] = []
    for m in cfg["machines"]:
        df = pd.read_csv(out_dir / f"{m}_decisions.csv")
        df = _attach_labels(lake_dir / f"{m}_t02_lake.npz", df, int(cfg["switch_n"]))
        for arm in ARMS:
            st = _arm_metrics(df, arm)
            rows.append(st)
            if arm == "M0_online":
                for col in (
                    "eval_cycles", "ref_total", "ref_scorable", "ref_fa",
                    "first_hits", "n_events", "event_hits", "tire_hits",
                    "leak_tires", "max_consec_fa", "switch_first50_fa",
                ):
                    if st[col] != int(base_c1.at[m, col]):
                        raise ValueError(f"M0_online mismatch {m}.{col}: {st[col]} != {int(base_c1.at[m, col])}")
        all_frames.append(df)
    LOG.info("Exact 132/132 M0_online bit-for-bit verification passed across all 12 machines")

    by_m = pd.DataFrame(rows)
    by_m.to_csv(out_dir / "summary_by_machine.csv", index=False, encoding="utf-8-sig")

    arm_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        sub = by_m[by_m["arm"] == arm]
        tot_fa = int(sub["ref_fa"].sum())
        tot_sc = int(sub["ref_scorable"].sum())
        wi = sub["ref_fa_per_1000"].idxmax()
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
                "worst_machine": str(sub.loc[wi, "machine"]),
                "worst_fa_per_1000": float(sub.loc[wi, "ref_fa_per_1000"]),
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

    full_ev = pd.concat(all_frames, ignore_index=True)
    missed6 = full_ev[full_ev["first"] & ~full_ev["M0_online_alarm"].astype(bool)].copy()
    m6_cols = ["machine", "event_ids", "cycle_idx", "e1_t_init", "e1_t_later", "e1_drop_c", "e1_gate_pass", "e1_score", "e1_thr_4pm"] + [f"{a}_alarm" for a in ARMS]
    missed6[m6_cols].to_csv(out_dir / "missed_six_audit.csv", index=False, encoding="utf-8-sig")

    # Separate 3-machine PT100 regression
    tgt_df = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()
    pt_rows: list[dict[str, Any]] = []
    for pm in ("CUG07", "CUF02", "CUC02"):
        pdf = pd.read_csv(out_dir / f"pt100_{pm}_decisions.csv")
        t_sub = tgt_df[tgt_df["machine"] == pm]
        t_all = set(t_sub["cycle_idx"].astype(int).tolist())
        t_f = set(t_sub[t_sub["order"] == 1]["cycle_idx"].astype(int).tolist())
        is_a = pdf["cycle_idx"].isin(t_all)
        is_f = pdf["cycle_idx"].isin(t_f)
        for tag in ("M0_5pm", "R02_Online_Main", "R02_NP10_Split64", "R02_NP10_Split73"):
            al = pdf[f"{tag}_alarm"].astype(bool)
            sc = pdf[f"{tag}_scorable"].astype(bool)
            out_n = int((al & ~is_a).sum())
            out_d = int((sc & ~is_a).sum())
            pt_rows.append(
                {
                    "machine": pm, "arm": tag,
                    "first_hit": f"{int((al & is_f).sum())}/{len(t_f)}",
                    "target_hit": f"{int((al & is_a).sum())}/{len(t_all)}",
                    "out_of_group_alarms": out_n,
                    "out_of_group_scorable": out_d,
                    "out_of_group_per_1000": 1000.0 * out_n / max(1, out_d),
                }
            )
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(out_dir / "pt100_regression.csv", index=False, encoding="utf-8-sig")

    print("\n=== T02-B04-R02 12-MACHINE ARM SUMMARY ===")
    print(arm_df[["arm", "first_hits", "first_pct", "event_hits", "event_pct", "tire_hits", "ref_fa", "total_fa_per_1000", "worst_machine", "worst_fa_per_1000", "pass_lt_5pm", "pass_lt_10pm", "first_gained", "first_lost", "max_consec_fa", "switch_first50_fa"]].to_string(index=False))
    print("\n=== R02_Online_Main PER-MACHINE BREAKDOWN ===")
    print(by_m[by_m["arm"] == "R02_Online_Main"][["machine", "ref_fa", "ref_scorable", "ref_fa_per_1000", "first_hits", "n_events", "event_hits", "first_gained", "max_consec_fa", "switch_first50_fa"]].to_string(index=False))
    print("\n=== 6 PREVIOUSLY MISSED FIRST TIRES AUDIT ===")
    print(missed6[["machine", "event_ids", "cycle_idx", "e1_gate_pass", "e1_score", "e1_thr_4pm", "R02_E1v2_Only4pm_alarm", "R02_Online_Main_alarm", "R02_NP10_Split64_alarm", "R02_NP10_Split73_alarm"]].to_string(index=False))
    print("\n=== SEPARATE 3-MACHINE PT100 REGRESSION ===")
    print(pt_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
