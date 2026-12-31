"""Independently audit the fixed 12-machine C1 replay after predictions are saved."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("c1_replay_audit")


def sha256(path: Path) -> str:
    """Return the content hash of a local artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    """Check split membership, key coverage, and independently recompute metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    args = parser.parse_args()
    run_dir, lake_dir, prior = args.run_dir, args.lake, args.prior_run
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    old = json.loads((prior / "run.json").read_text(encoding="utf-8"))
    manifest = json.loads((lake_dir / "lake_manifest.json").read_text(encoding="utf-8"))
    assert run["status"] == "complete" and run["verification"]["overall_ok"]
    machines = [m["machine"] for m in manifest["machines"]]
    cohort = {m["machine"]: m["cohort"] for m in manifest["machines"]}
    assert len(machines) == 12 and len(set(machines)) == 12
    assert run["machines"] == old["machines"] == machines
    assert not (set(machines) & {"CU410", "CU412", "CU321", "CUG07", "CUF02", "CUC02"})
    assert run["fold_train_machines"] == old["fold_train_machines"]
    assert run["fold_selected_features"] == old["fold_selected_features"]
    assert run["lake_sha256"] == old["lake_sha256"]
    assert run["benchmark_summary_sha256"] == old["benchmark_summary_sha256"]
    official = pd.read_csv(run_dir / "summary.csv").set_index("machine")
    assert set(official.index) == set(machines) and official.index.is_unique

    machine_rows: list[dict] = []
    event_rows: list[dict] = []
    for m in machines:
        trained = run["fold_train_machines"][m]
        assert len(trained) == 11 and set(trained) == set(machines) - {m}
        assert len(set(run["fold_selected_features"][m])) == 15
        lake_file = lake_dir / f"{m}_t02_lake.npz"
        assert sha256(lake_file) == run["lake_sha256"][m]
        with np.load(lake_file, allow_pickle=False) as data:
            starts = data["cycle_starts"]
            anchor = data["cycle_anchor_sec"]
            role = data["cycle_split_role"]
            ref_all = data["cycle_is_ref"]
            target_all = data["cycle_is_leak"]
            event_all = data["cycle_event_ids"]
            pin_all = data["cycle_is_pin"]
            pending_all = data["cycle_is_pending"]

        assert np.all(np.diff(starts) > 0)
        assert starts[role == "fit"].max() < starts[role == "cal"].min()
        assert starts[role == "cal"].max() < starts[role == "eval"].min()
        assert np.isin(role, ("fit", "cal", "eval", "excluded")).all()
        expected = np.flatnonzero(role == "eval")
        path = run_dir / f"{m}_baseline.csv"
        baseline = pd.read_csv(path)
        ids = baseline["cycle_idx"].to_numpy(dtype=int)
        assert np.array_equal(ids, expected)
        assert baseline["cycle_idx"].is_unique
        score = baseline["scorable"].to_numpy(dtype=bool)
        alarm = baseline["alarm"].to_numpy(dtype=bool)
        tau = baseline["first_tau_s"].to_numpy(dtype=float)
        assert np.all(~alarm | score)
        assert np.array_equal(alarm, np.isfinite(tau))
        ref = ref_all[ids]
        target = target_all[ids]
        other = ~(ref | target)
        assert not np.any(ref & target)
        assert np.all((ref.astype(int) + target.astype(int) + other.astype(int)) == 1)
        assert np.array_equal(other, pin_all[ids] | pending_all[ids])
        event_ids = event_all[ids]
        events = sorted(set(event_ids[target]))
        first_hits = event_hits = 0
        for event in events:
            pos = np.flatnonzero(target & (event_ids == event))
            pos = pos[np.argsort(starts[ids[pos]])]
            hit = pos[alarm[pos]]
            first_hit = bool(alarm[pos[0]])
            first_hits += int(first_hit)
            event_hits += int(hit.size > 0)
            first_alarm_pos = int(hit[0]) if hit.size else None
            lead = np.nan
            alarm_tau = np.nan
            alarm_tire_no = None
            if first_alarm_pos is not None:
                ctx = ids[first_alarm_pos]
                alarm_tau = float(tau[first_alarm_pos])
                alarm_tire_no = int(np.flatnonzero(pos == first_alarm_pos)[0]) + 1
                if ctx + 1 < len(starts) and np.isfinite(anchor[ctx]):
                    lead = float(starts[ctx + 1] - anchor[ctx] - alarm_tau)
            event_rows.append({
                "machine": m,
                "cohort": cohort[m],
                "event_id": str(event),
                "first_cycle_idx": int(ids[pos[0]]),
                "target_tires": int(pos.size),
                "first_hit": first_hit,
                "event_hit": bool(hit.size > 0),
                "tire_hits": int(hit.size),
                "first_alarm_tire_no": alarm_tire_no,
                "first_alarm_after_exhaust_s": alarm_tau,
                "lead_to_next_cycle_s": lead,
            })

        row = {
            "machine": m,
            "cohort": cohort[m],
            "total_cycles": len(starts),
            "eval_cycles": len(ids),
            "events": len(events),
            "first_hits": first_hits,
            "event_hits": event_hits,
            "leak_tires": int(target.sum()),
            "tire_hits": int((target & alarm).sum()),
            "ref_total": int(ref.sum()),
            "ref_scorable": int((ref & score).sum()),
            "ref_fa": int((ref & score & alarm).sum()),
            "other_eval": int(other.sum()),
            "scorable_eval": int(score.sum()),
            "baseline_byte_match": sha256(path) == sha256(prior / path.name),
            "all_score_rows_byte_match": sha256(run_dir / f"{m}_full.csv") == sha256(prior / f"{m}_full.csv"),
        }
        row["ref_fa_per_1000"] = 1000 * row["ref_fa"] / row["ref_scorable"]
        row["ref_coverage_pct"] = 100 * row["ref_scorable"] / row["ref_total"]
        for field, expected_value in (
            ("eval_cycles", row["eval_cycles"]),
            ("n_events", row["events"]),
            ("first_hits", first_hits),
            ("event_hits", event_hits),
            ("leak_tires", row["leak_tires"]),
            ("tire_hits", row["tire_hits"]),
            ("ref_total", row["ref_total"]),
            ("ref_scorable", row["ref_scorable"]),
            ("ref_fa", row["ref_fa"]),
        ):
            assert int(official.loc[m, field]) == expected_value, (m, field)
        machine_rows.append(row)
        LOGGER.info("%s: validated %d eval keys, %d/ %d first hits, %d false alarms",
                    m, len(ids), first_hits, len(events), row["ref_fa"])

    mr = pd.DataFrame(machine_rows)
    er = pd.DataFrame(event_rows)
    assert len(er) == int(mr["events"].sum())
    assert not er.duplicated(["machine", "event_id"]).any()
    assert int(mr["total_cycles"].sum()) == 43118
    assert int(mr["eval_cycles"].sum()) == 35780
    assert int(mr["events"].sum()) == 36
    assert int(mr["leak_tires"].sum()) == 59
    assert int(mr["other_eval"].sum()) == 7
    assert mr["baseline_byte_match"].all()
    assert mr["all_score_rows_byte_match"].all()
    first = er[er["first_hit"]]
    lead = first["lead_to_next_cycle_s"].dropna()
    timing = first["first_alarm_after_exhaust_s"].dropna()
    totals = {k: int(mr[k].sum()) for k in [
        "total_cycles", "eval_cycles", "events", "first_hits", "event_hits",
        "leak_tires", "tire_hits", "ref_total", "ref_scorable", "ref_fa",
        "other_eval", "scorable_eval",
    ]}
    report = {
        "status": "complete",
        "all_12_fold_memberships_verified": True,
        "all_eval_keys_verified": True,
        "all_prior_score_and_decision_files_byte_identical": True,
        "totals": totals,
        "false_alarms_per_1000": 1000 * totals["ref_fa"] / totals["ref_scorable"],
        "ref_coverage_pct": 100 * totals["ref_scorable"] / totals["ref_total"],
        "machines_within_5_per_1000": int((mr["ref_fa_per_1000"] <= 5).sum()),
        "max_machine_fa_per_1000": float(mr["ref_fa_per_1000"].max()),
        "first_hit_alarm_after_exhaust_s": {
            "n": len(timing), "min": float(timing.min()),
            "median": float(timing.median()), "max": float(timing.max()),
        },
        "first_hit_lead_to_next_cycle_s": {
            "n": len(lead), "min": float(lead.min()),
            "median": float(lead.median()), "max": float(lead.max()),
        },
    }
    mr.to_csv(run_dir / "audit_machine_summary.csv", index=False, encoding="utf-8")
    er.to_csv(run_dir / "audit_events.csv", index=False, encoding="utf-8")
    (run_dir / "audit_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    LOGGER.info("Independent audit complete: %s", json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    raise SystemExit(main())
