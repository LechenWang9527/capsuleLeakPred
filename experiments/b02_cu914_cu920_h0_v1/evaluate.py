"""Post-hoc evaluation and L1-L5 attribution for B02 (CU914 & CU920 frozen H0 replay).

Strictly verifies prediction_hashes.json before associating locked blind predictions
with FC60 labels, NCM354 logs, INF_IDRecipe_Actual, FAW alarms, and DM_* features.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
RESULTS_DIR = EXP_DIR / "results"
EVAL_DIR = EXP_DIR / "evaluation"

CU914_NOV25_LEAK_BARCODES = {
    "8545975314": 1,  # 2026-11-25 00:29 (first tire, Separation / 上胎肩脱层)
    "8545975222": 2,  # 2026-11-25 00:44
    "8545071012": 3,  # 2026-11-25 00:58
    "8545071015": 4,  # 2026-11-25 01:11
    "8545071014": 5,  # 2026-11-25 01:23
}

NCM_WIN_START = "2026-12-01T08:06:00"
NCM_WIN_END = "2026-12-24T08:00:00"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_locked_predictions() -> dict[str, str]:
    hash_path = RESULTS_DIR / "prediction_hashes.json"
    hashes = json.loads(hash_path.read_text(encoding="utf-8"))
    for fname, exp in hashes.items():
        p = RESULTS_DIR / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing locked file: {p}")
        got = _file_sha256(p)
        if got != exp.lower():
            raise AssertionError(f"Locked file hash mismatch on {fname}: {got} != {exp}")
    return hashes


def load_ncm354_sets() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for m in ("CU914", "CU920"):
        p = PROJECT_ROOT / f"data/interim/labels_20261225_v3/{m}_review.csv"
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            out[m] = {r["barcode"].strip() for r in csv.DictReader(f)}
    return out


def _safe_rate(num: int, den: int) -> float | None:
    return round(1000.0 * float(num) / float(den), 4) if den > 0 else None


def evaluate_machine(machine: str, ncm_set: set[str]) -> dict[str, Any]:
    pred_h0 = pd.read_csv(RESULTS_DIR / f"{machine}_h0_predictions.csv")
    pred_r20 = pd.read_csv(RESULTS_DIR / f"{machine}_r20_predictions.csv")
    ctx = pd.read_csv(RESULTS_DIR / f"{machine}_cycle_context.csv", dtype={"barcode": str, "recipe_at_start": str, "recipe_at_end": str})
    ctx["barcode"] = ctx["barcode"].fillna("").astype(str).str.strip()
    ctx["recipe_at_start"] = ctx["recipe_at_start"].fillna("").astype(str).str.strip()

    # Exact 1-to-1 merge on (machine, cycle_idx, start_sec)
    r20_cols = ["machine", "cycle_idx", "start_sec", "scorable", "alarm", "max_score", "threshold", "alarm_rel_t0_s"]
    r20_sub = pred_r20[r20_cols].rename(columns={
        "scorable": "r20_scorable",
        "alarm": "r20_alarm",
        "max_score": "r20_max_score",
        "threshold": "r20_threshold",
        "alarm_rel_t0_s": "r20_alarm_rel_t0_s",
    })
    df = pred_h0.merge(r20_sub, on=["machine", "cycle_idx", "start_sec"], how="inner", validate="one_to_one")
    df = df.merge(
        ctx.drop(columns=["cycle_start_time_iso"]),
        on=["machine", "cycle_idx", "start_sec"],
        how="left",
        validate="one_to_one",
    )
    assert len(df) == len(pred_h0), f"{machine}: merge row count mismatch"

    # Annotate confirmed non-pinhole leak labels (CU914 11/25 5-tire Separation event)
    if machine == "CU914":
        df["leak_event_seq"] = df["barcode"].map(CU914_NOV25_LEAK_BARCODES).fillna(0).astype(int)
    else:
        df["leak_event_seq"] = 0
    df["is_confirmed_leak"] = df["leak_event_seq"] > 0
    df["in_ncm354"] = df["barcode"].isin(ncm_set)
    df["faw_alarm"] = df["faw_rise_count"].fillna(0).astype(int) > 0
    df["prev_gap_s"] = df["start_sec"].diff()
    df["next_cycle_gap_after_alarm_s"] = np.where(
        df["alarm"] & (df["next_start_sec"] > 0) & np.isfinite(df["alarm_time_s"]),
        df["next_start_sec"] - df["alarm_time_s"],
        np.nan,
    )

    # Track recipe runs & cycle index since recipe switch across full context (including fit/cal!)
    ctx_sorted = ctx.sort_values("cycle_idx").reset_index(drop=True)
    rec_clean = []
    last_valid_rec = ""
    for rv in ctx_sorted["recipe_at_start"].tolist():
        if rv and rv != "0":
            last_valid_rec = rv
            rec_clean.append(rv)
        else:
            rec_clean.append(last_valid_rec if last_valid_rec else "UNKNOWN")
    ctx_sorted["recipe_effective"] = rec_clean
    switch_idx_list = []
    run_id = 0
    pos_in_run = 0
    prev_r = None
    run_ids = []
    for r in rec_clean:
        if r != prev_r:
            run_id += 1
            pos_in_run = 1
            prev_r = r
        else:
            pos_in_run += 1
        run_ids.append(run_id)
        switch_idx_list.append(pos_in_run)
    ctx_sorted["recipe_run_id"] = run_ids
    ctx_sorted["cycle_pos_in_recipe"] = switch_idx_list

    df = df.merge(
        ctx_sorted[["cycle_idx", "recipe_effective", "recipe_run_id", "cycle_pos_in_recipe"]],
        on="cycle_idx",
        how="left",
        validate="one_to_one",
    )

    # Strip timezone suffix for clean ISO comparison
    iso_naive = df["cycle_start_time_iso"].astype(str).str.slice(0, 19)
    df["in_ncm_window"] = (iso_naive >= NCM_WIN_START) & (iso_naive <= NCM_WIN_END)

    # ---- Table 1: Overall comparison (full replay & Dec NCM window) ----
    t1_rows = []
    for win_name, sub in [
        ("full_replay", df),
        ("dec01_24_ncm_window", df.loc[df["in_ncm_window"]]),
    ]:
        ref = sub.loc[~sub["is_confirmed_leak"]]
        leaks = sub.loc[sub["is_confirmed_leak"]].sort_values("leak_event_seq")
        has_event = len(leaks) > 0

        for method, sc_col, al_col in [
            ("H0_frozen_FPCA_plus_A", "scorable", "alarm"),
            ("A_rt_r20_same_split", "r20_scorable", "r20_alarm"),
            ("Field_FAW_alarm", None, "faw_alarm"),
            ("Field_NCM354_log", None, "in_ncm354"),
        ]:
            if sc_col is None:
                ref_sc = ref
                sc_n = len(ref)
                unsc_n = 0
                cov = 1.0 if len(ref) else None
            else:
                ref_sc = ref.loc[ref[sc_col]]
                sc_n = len(ref_sc)
                unsc_n = int((~ref[sc_col]).sum())
                cov = round(float(sc_n) / float(len(ref)), 5) if len(ref) else None

            fa_n = int(ref_sc[al_col].sum())
            fa_rate = _safe_rate(fa_n, sc_n)
            first_hit = int(bool(leaks.iloc[0][al_col])) if has_event else None
            ev_hit = int(bool(leaks[al_col].any())) if has_event else None
            tire_hits = int(leaks[al_col].sum()) if has_event else None

            t1_rows.append({
                "machine": machine,
                "window": win_name,
                "method": method,
                "total_cycles": len(sub),
                "leak_events": 1 if has_event else 0,
                "leak_tires": len(leaks),
                "first_tire_hit": first_hit,
                "event_hit": ev_hit,
                "leak_tires_hit": tire_hits,
                "ref_total": len(ref),
                "ref_scorable": sc_n,
                "ref_unscorable": unsc_n,
                "ref_coverage": cov,
                "ref_false_alarms": fa_n,
                "ref_fa_rate_per_1000": fa_rate,
            })

    # ---- Table 2: Per-recipe & switch-window stability ----
    t2_rows = []
    ref_all = df.loc[~df["is_confirmed_leak"]]
    for (run_id, rec), grp in ref_all.groupby(["recipe_run_id", "recipe_effective"], sort=True):
        is_switched_in_eval = int(grp["cycle_pos_in_recipe"].min()) <= 5
        segments = [("all_in_recipe", grp)]
        if is_switched_in_eval:
            segments.extend([
                ("switch_first_1", grp.loc[grp["cycle_pos_in_recipe"] <= 1]),
                ("switch_first_5", grp.loc[grp["cycle_pos_in_recipe"] <= 5]),
                ("switch_first_20", grp.loc[grp["cycle_pos_in_recipe"] <= 20]),
                ("switch_first_50", grp.loc[grp["cycle_pos_in_recipe"] <= 50]),
                ("stable_after_50", grp.loc[grp["cycle_pos_in_recipe"] > 50]),
            ])
        for seg_name, sgrp in segments:
            if len(sgrp) == 0:
                continue
            sc = sgrp.loc[sgrp["scorable"]]
            r20_sc = sgrp.loc[sgrp["r20_scorable"]]
            h0_fa = int(sc["alarm"].sum())
            r20_fa = int(r20_sc["r20_alarm"].sum())
            faw_fa = int(sgrp["faw_alarm"].sum())
            ncm_fa = int(sgrp["in_ncm354"].sum())
            t2_rows.append({
                "machine": machine,
                "recipe_run_id": int(run_id),
                "recipe": rec,
                "segment": seg_name,
                "start_iso": str(sgrp["cycle_start_time_iso"].iloc[0])[:19],
                "end_iso": str(sgrp["cycle_start_time_iso"].iloc[-1])[:19],
                "ref_cycles": len(sgrp),
                "h0_scorable": len(sc),
                "h0_fa": h0_fa,
                "h0_fa_per_1000": _safe_rate(h0_fa, len(sc)),
                "r20_fa": r20_fa,
                "r20_fa_per_1000": _safe_rate(r20_fa, len(r20_sc)),
                "faw_fa": faw_fa,
                "faw_fa_per_1000": _safe_rate(faw_fa, len(sgrp)),
                "ncm354_count": ncm_fa,
                "h0_score_median": round(float(sc["max_score"].median()), 3) if len(sc) else None,
                "h0_score_p95": round(float(sc["max_score"].quantile(0.95)), 3) if len(sc) else None,
                "h0_thr_median": round(float(sc["threshold"].median()), 3) if len(sc) else None,
            })

    # ---- Table 3: CU914 Nov 25 5-tire event timeline (+-3 neighbor normal tires) ----
    t3_rows = []
    if machine == "CU914":
        leak_cids = df.loc[df["is_confirmed_leak"], "cycle_idx"].tolist()
        if leak_cids:
            lo_c, hi_c = min(leak_cids) - 3, max(leak_cids) + 3
            ev_sub = df.loc[(df["cycle_idx"] >= lo_c) & (df["cycle_idx"] <= hi_c)].sort_values("cycle_idx")
            for row in ev_sub.itertuples(index=False):
                t3_rows.append({
                    "machine": machine,
                    "cycle_idx": int(row.cycle_idx),
                    "barcode": row.barcode,
                    "leak_seq": int(row.leak_event_seq),
                    "cycle_start_iso": str(row.cycle_start_time_iso)[:19],
                    "recipe": row.recipe_effective,
                    "h0_scorable": bool(row.scorable),
                    "h0_alarm": bool(row.alarm),
                    "h0_branch": row.first_alarm_branch if row.alarm else "",
                    "h0_rel_t0_s": None if pd.isna(row.alarm_rel_t0_s) else float(row.alarm_rel_t0_s),
                    "h0_lead_to_next_cycle_s": None if pd.isna(row.next_cycle_gap_after_alarm_s) else round(float(row.next_cycle_gap_after_alarm_s), 1),
                    "h0_max_score": None if pd.isna(row.max_score) else round(float(row.max_score), 3),
                    "h0_threshold": None if pd.isna(row.threshold) else round(float(row.threshold), 3),
                    "r20_alarm": bool(row.r20_alarm),
                    "r20_max_score": None if pd.isna(row.r20_max_score) else round(float(row.r20_max_score), 3),
                    "faw_alarm": bool(row.faw_alarm),
                    "faw_rise_iso": str(row.faw_first_rise_iso)[:19] if pd.notna(row.faw_first_rise_iso) else "",
                    "dm_avg": None if pd.isna(row.dm_avg_at_probe) else round(float(row.dm_avg_at_probe), 2),
                    "dm_delta": None if pd.isna(row.dm_delta_at_probe) else round(float(row.dm_delta_at_probe), 2),
                    "dm_minmax": None if pd.isna(row.dm_minmax_at_probe) else round(float(row.dm_minmax_at_probe), 2),
                })

    # ---- Table 4: Every H0 false alarm audit ----
    t4_rows = []
    fa_sub = df.loc[(~df["is_confirmed_leak"]) & df["alarm"]].sort_values("cycle_idx")
    for row in fa_sub.itertuples(index=False):
        t4_rows.append({
            "machine": machine,
            "cycle_idx": int(row.cycle_idx),
            "barcode": row.barcode,
            "date": str(row.date),
            "cycle_start_iso": str(row.cycle_start_time_iso)[:19],
            "recipe": row.recipe_effective,
            "cycle_pos_in_recipe": int(row.cycle_pos_in_recipe),
            "prev_gap_s": None if pd.isna(row.prev_gap_s) else int(row.prev_gap_s),
            "h0_branch": str(row.first_alarm_branch),
            "h0_rel_t0_s": None if pd.isna(row.alarm_rel_t0_s) else float(row.alarm_rel_t0_s),
            "h0_max_score": round(float(row.max_score), 3),
            "h0_threshold": round(float(row.threshold), 3),
            "h0_margin": round(float(row.margin), 3),
            "r20_alarm": bool(row.r20_alarm),
            "faw_alarm": bool(row.faw_alarm),
            "in_ncm354": bool(row.in_ncm354),
            "dm_delta": None if pd.isna(row.dm_delta_at_probe) else round(float(row.dm_delta_at_probe), 2),
            "dm_minmax": None if pd.isna(row.dm_minmax_at_probe) else round(float(row.dm_minmax_at_probe), 2),
        })

    # Daily comparison
    daily_rows = []
    for d, dgrp in df.groupby("date", sort=True):
        ref_d = dgrp.loc[~dgrp["is_confirmed_leak"]]
        sc_d = ref_d.loc[ref_d["scorable"]]
        daily_rows.append({
            "machine": machine,
            "date": str(d),
            "total_cycles": len(dgrp),
            "leak_tires": int(dgrp["is_confirmed_leak"].sum()),
            "ref_scorable": len(sc_d),
            "ref_unscorable": int((~ref_d["scorable"]).sum()),
            "h0_ref_fa": int(sc_d["alarm"].sum()),
            "r20_ref_fa": int(ref_d.loc[ref_d["r20_scorable"], "r20_alarm"].sum()),
            "faw_ref_fa": int(ref_d["faw_alarm"].sum()),
            "ncm354_count": int(ref_d["in_ncm354"].sum()),
            "recipes": "|".join(sorted(set(dgrp["recipe_effective"].tolist()))),
        })

    unsc_reasons = dict(Counter(df.loc[~df["scorable"], "unscorable_reason"].fillna("unspecified").astype(str).tolist()))
    return {
        "df": df,
        "t1": t1_rows,
        "t2": t2_rows,
        "t3": t3_rows,
        "t4": t4_rows,
        "daily": daily_rows,
        "unscorable_reasons": unsc_reasons,
    }


def main() -> None:
    verify_locked_predictions()
    ncm_sets = load_ncm354_sets()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    all_t1, all_t2, all_t3, all_t4, all_daily = [], [], [], [], []
    unsc_summary = {}
    for m in ("CU914", "CU920"):
        res = evaluate_machine(m, ncm_sets[m])
        all_t1.extend(res["t1"])
        all_t2.extend(res["t2"])
        all_t3.extend(res["t3"])
        all_t4.extend(res["t4"])
        all_daily.extend(res["daily"])
        unsc_summary[m] = res["unscorable_reasons"]
        res["df"].to_csv(EVAL_DIR / f"{m}_merged_eval.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(all_t1).to_csv(EVAL_DIR / "table1_overall_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_t2).to_csv(EVAL_DIR / "table2_recipe_and_switch_stability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_t3).to_csv(EVAL_DIR / "table3_cu914_nov25_event.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_t4).to_csv(EVAL_DIR / "table4_h0_false_alarms_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_daily).to_csv(EVAL_DIR / "daily_comparison.csv", index=False, encoding="utf-8-sig")
    (EVAL_DIR / "unscorable_summary.json").write_text(
        json.dumps(unsc_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== TABLE 1: OVERALL COMPARISON ===")
    print(pd.DataFrame(all_t1).to_string(index=False))
    print("\n=== TABLE 2: RECIPE & SWITCH STABILITY ===")
    print(pd.DataFrame(all_t2).to_string(index=False))
    print("\n=== TABLE 3: CU914 NOV 25 5-TIRE EVENT ===")
    print(pd.DataFrame(all_t3).to_string(index=False))
    print(f"\n=== TABLE 4: H0 FALSE ALARMS AUDIT (total={len(all_t4)}) ===")
    if all_t4:
        print(pd.DataFrame(all_t4).head(40).to_string(index=False))
    print("\n=== UNSCORABLE REASONS ===")
    print(json.dumps(unsc_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
