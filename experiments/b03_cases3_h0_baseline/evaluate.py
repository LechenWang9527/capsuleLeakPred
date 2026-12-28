"""Post-hoc reconciliation & audit for CU214, CU421, CU511 frozen H0 baseline."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
EVAL_DIR = EXP_DIR / "evaluation"

# Confirmed non-pinhole events (event_id, tire_seq_in_event, phenomenon)
NON_PINHOLE_LEAKS = {
    "CU214": {
        "8546450237": ("CU214_E1_1203", 1, "Bottom Crack"),
        "8547412768": ("CU214_E2_1208", 1, "Bottom Crack"),
        "8547418029": ("CU214_E3_1212", 1, "Bottom Crack"),
        "8547224463": ("CU214_E4_1215", 1, "Bottom Crack (2nd mold FAW)"),
        "8547224470": ("CU214_E4_1215", 2, "Bottom Crack (2nd mold FAW)"),
    },
    "CU421": {
        "8547193392": ("CU421_E1_1216", 1, "Bottom Crack (3rd mold FAW)"),
        "8547225307": ("CU421_E1_1216", 2, "Bottom Crack (3rd mold FAW)"),
        "8547193326": ("CU421_E1_1216", 3, "Bottom Crack (3rd mold FAW)"),
    },
    "CU511": {
        "8547560940": ("CU511_E1_1214", 1, "Separation (1st mold FAW)"),
        "8547560936": ("CU511_E1_1214", 2, "Separation (FAW masked)"),
        "8547560937": ("CU511_E1_1214", 3, "Separation (FAW masked)"),
        "8547560935": ("CU511_E1_1214", 4, "Separation (FAW masked)"),
    },
}

# Isolated pinhole (excluded from BOTH non-pinhole positives AND normal reference pool)
PINHOLE_ISOLATED = {
    "CU511": {"8546592057": "CU511_PIN_1125_SmallHole"},
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest().lower()


def _rate(n: int, d: int) -> float | None:
    return round(1000.0 * n / d, 4) if d > 0 else None


def main() -> None:
    hashes = json.loads((RESULTS_DIR / "prediction_hashes.json").read_text(encoding="utf-8"))
    for fn, exp in hashes.items():
        got = _sha256(RESULTS_DIR / fn)
        assert got == exp.lower(), f"Hash mismatch: {fn}"

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    t_overall, t_recipe, t_events, t_fa = [], [], [], []
    unsc_map = {}

    for m in ("CU214", "CU421", "CU511"):
        p_h0 = pd.read_csv(RESULTS_DIR / f"{m}_h0_predictions.csv")
        p_r20 = pd.read_csv(RESULTS_DIR / f"{m}_r20_predictions.csv")
        ctx = pd.read_csv(RESULTS_DIR / f"{m}_cycle_context.csv", dtype={"barcode": str, "recipe_at_start": str})
        ctx["barcode"] = ctx["barcode"].fillna("").astype(str).str.strip()
        ctx["recipe_at_start"] = ctx["recipe_at_start"].fillna("").astype(str).str.strip()

        # Assign effective recipe run across full stream
        ctx_s = ctx.sort_values("cycle_idx").reset_index(drop=True)
        rec_eff, rids, pos_in = [], [], []
        last_r, cur_rid, cur_pos, prev_r = "", 0, 0, None
        for rv in ctx_s["recipe_at_start"].tolist():
            r_use = rv if (rv and rv != "0") else (last_r if last_r else "UNKNOWN")
            if rv and rv != "0":
                last_r = rv
            if r_use != prev_r:
                cur_rid += 1
                cur_pos = 1
                prev_r = r_use
            else:
                cur_pos += 1
            rec_eff.append(r_use)
            rids.append(cur_rid)
            pos_in.append(cur_pos)
        ctx_s["recipe_effective"] = rec_eff
        ctx_s["recipe_run_id"] = rids
        ctx_s["cycle_pos_in_recipe"] = pos_in

        r20_sub = p_r20[["machine", "cycle_idx", "start_sec", "scorable", "alarm", "max_score", "threshold"]].rename(
            columns={"scorable": "r20_scorable", "alarm": "r20_alarm", "max_score": "r20_max_score", "threshold": "r20_threshold"}
        )
        df = p_h0.merge(r20_sub, on=["machine", "cycle_idx", "start_sec"], how="inner", validate="one_to_one")
        df = df.merge(
            ctx_s.drop(columns=["cycle_start_time_iso"]),
            on=["machine", "cycle_idx", "start_sec"],
            how="left",
            validate="one_to_one",
        )
        df["faw_alarm"] = df["faw_rise_count"].fillna(0).astype(int) > 0
        df["next_gap_after_alarm_s"] = np.where(
            df["alarm"] & (df["next_start_sec"] > 0) & np.isfinite(df["alarm_time_s"]),
            df["next_start_sec"] - df["alarm_time_s"],
            np.nan,
        )

        # Tag non-pinhole leaks and isolated pinholes; check chronological order inside each multi-tire event!
        lk_map = NON_PINHOLE_LEAKS.get(m, {})
        pin_map = PINHOLE_ISOLATED.get(m, {})
        df["leak_event_id"] = df["barcode"].map(lambda b: lk_map[b][0] if b in lk_map else "")
        df["is_non_pinhole_leak"] = df["leak_event_id"] != ""
        df["is_pinhole_isolated"] = df["barcode"].isin(pin_map)
        df["is_normal_ref"] = (~df["is_non_pinhole_leak"]) & (~df["is_pinhole_isolated"])

        # Re-index chronological tire sequence within each event by actual start_sec
        df["event_tire_seq"] = 0
        for ev_id, grp in df.loc[df["is_non_pinhole_leak"]].groupby("leak_event_id"):
            ord_idx = grp.sort_values("start_sec").index.tolist()
            for seq_i, row_i in enumerate(ord_idx, start=1):
                df.loc[row_i, "event_tire_seq"] = seq_i

        df.to_csv(EVAL_DIR / f"{m}_merged_eval.csv", index=False, encoding="utf-8-sig")

        # Overall metrics
        ref = df.loc[df["is_normal_ref"]]
        lks = df.loc[df["is_non_pinhole_leak"]]
        ev_ids = sorted(lks["leak_event_id"].unique().tolist())

        for method, sc_col, al_col in [
            ("H0_frozen_FPCA_plus_A", "scorable", "alarm"),
            ("A_rt_r20_same_split", "r20_scorable", "r20_alarm"),
            ("Field_FAW_alarm", None, "faw_alarm"),
        ]:
            ref_sc = ref if sc_col is None else ref.loc[ref[sc_col]]
            fa_n = int(ref_sc[al_col].sum())
            first_hits, ev_hits, tire_hits = 0, 0, int(lks[al_col].sum())
            for ev_id in ev_ids:
                eg = lks.loc[lks["leak_event_id"] == ev_id].sort_values("event_tire_seq")
                if bool(eg.iloc[0][al_col]):
                    first_hits += 1
                if bool(eg[al_col].any()):
                    ev_hits += 1
            t_overall.append({
                "machine": m,
                "method": method,
                "eval_cycles": len(df),
                "events": len(ev_ids),
                "leak_tires": len(lks),
                "first_tire_hit": f"{first_hits}/{len(ev_ids)}",
                "event_hit": f"{ev_hits}/{len(ev_ids)}",
                "tire_hit": f"{tire_hits}/{len(lks)}",
                "ref_total": len(ref),
                "ref_scorable": len(ref_sc),
                "ref_unscorable": len(ref) - len(ref_sc),
                "ref_cov_pct": round(100.0 * len(ref_sc) / max(len(ref), 1), 2),
                "ref_fa": fa_n,
                "ref_fa_per_1000": _rate(fa_n, len(ref_sc)),
            })

        # Per-recipe summary
        for (rid, rec), grp in ref.groupby(["recipe_run_id", "recipe_effective"], sort=True):
            sc = grp.loc[grp["scorable"]]
            r20_sc = grp.loc[grp["r20_scorable"]]
            t0_med = round(float((sc["anchor_sec"] - sc["start_sec"]).median()), 1) if len(sc) else None
            t_recipe.append({
                "machine": m,
                "run_id": int(rid),
                "recipe": rec,
                "ref_cycles": len(grp),
                "h0_scorable": len(sc),
                "t0_med_s": t0_med,
                "h0_fa": int(sc["alarm"].sum()),
                "h0_fa_per_1000": _rate(int(sc["alarm"].sum()), len(sc)),
                "r20_fa": int(r20_sc["r20_alarm"].sum()),
                "faw_fa": int(grp["faw_alarm"].sum()),
                "h0_sc_med": round(float(sc["max_score"].median()), 3) if len(sc) else None,
                "h0_sc_p95": round(float(sc["max_score"].quantile(0.95)), 3) if len(sc) else None,
                "h0_thr_med": round(float(sc["threshold"].median()), 3) if len(sc) else None,
                "h0_thr_max": round(float(sc["threshold"].max()), 3) if len(sc) else None,
            })

        # Per-event tire details (+ isolated pinhole)
        ev_rows = df.loc[df["is_non_pinhole_leak"] | df["is_pinhole_isolated"]].sort_values("start_sec")
        for r in ev_rows.itertuples(index=False):
            ev_lbl = r.leak_event_id if r.is_non_pinhole_leak else pin_map[r.barcode]
            t_events.append({
                "machine": m,
                "event_id": ev_lbl,
                "seq": int(r.event_tire_seq),
                "cycle_idx": int(r.cycle_idx),
                "barcode": r.barcode,
                "start_iso": str(r.cycle_start_time_iso)[:19],
                "recipe": r.recipe_effective,
                "h0_scorable": bool(r.scorable),
                "h0_alarm": bool(r.alarm),
                "h0_branch": r.first_alarm_branch if r.alarm else "",
                "h0_rel_t0_s": None if pd.isna(r.alarm_rel_t0_s) else float(r.alarm_rel_t0_s),
                "h0_lead_s": None if pd.isna(r.next_gap_after_alarm_s) else round(float(r.next_gap_after_alarm_s), 1),
                "h0_score": None if pd.isna(r.max_score) else round(float(r.max_score), 3),
                "h0_thr": None if pd.isna(r.threshold) else round(float(r.threshold), 3),
                "r20_alarm": bool(r.r20_alarm),
                "r20_score": None if pd.isna(r.r20_max_score) else round(float(r.r20_max_score), 2),
                "faw_alarm": bool(r.faw_alarm),
                "dm_delta": None if pd.isna(r.dm_delta_at_probe) else round(float(r.dm_delta_at_probe), 2),
                "dm_minmax": None if pd.isna(r.dm_minmax_at_probe) else round(float(r.dm_minmax_at_probe), 2),
            })

        # H0 False alarms
        for r in ref.loc[ref["alarm"]].sort_values("cycle_idx").itertuples(index=False):
            t_fa.append({
                "machine": m,
                "cycle_idx": int(r.cycle_idx),
                "barcode": r.barcode,
                "start_iso": str(r.cycle_start_time_iso)[:19],
                "recipe": r.recipe_effective,
                "pos_in_rec": int(r.cycle_pos_in_recipe),
                "branch": str(r.first_alarm_branch),
                "rel_t0_s": None if pd.isna(r.alarm_rel_t0_s) else float(r.alarm_rel_t0_s),
                "score": round(float(r.max_score), 3),
                "thr": round(float(r.threshold), 3),
                "r20_alarm": bool(r.r20_alarm),
                "faw_alarm": bool(r.faw_alarm),
                "dm_minmax": None if pd.isna(r.dm_minmax_at_probe) else round(float(r.dm_minmax_at_probe), 2),
            })

        unsc_map[m] = dict(Counter(df.loc[~df["scorable"], "unscorable_reason"].fillna("na").astype(str).tolist()))

    pd.DataFrame(t_overall).to_csv(EVAL_DIR / "table1_overall.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(t_recipe).to_csv(EVAL_DIR / "table2_by_recipe.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(t_events).to_csv(EVAL_DIR / "table3_events_detail.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(t_fa).to_csv(EVAL_DIR / "table4_h0_false_alarms.csv", index=False, encoding="utf-8-sig")
    (EVAL_DIR / "unscorable.json").write_text(json.dumps(unsc_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== TABLE 1: OVERALL (CU214 / CU421 / CU511 FROZEN H0 BASELINE) ===")
    print(pd.DataFrame(t_overall).to_string(index=False))
    print("\n=== TABLE 2: BY RECIPE ===")
    print(pd.DataFrame(t_recipe).to_string(index=False))
    print("\n=== TABLE 3: ALL CONFIRMED LEAK EVENTS (+ ISOLATED PINHOLE) ===")
    print(pd.DataFrame(t_events).to_string(index=False))
    print(f"\n=== TABLE 4: H0 FALSE ALARMS (total={len(t_fa)}) ===")
    if t_fa:
        print(pd.DataFrame(t_fa).head(30).to_string(index=False))
    print("\n=== UNSCORABLE ===")
    print(json.dumps(unsc_map, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
