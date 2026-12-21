"""Round 5 (V5-H) timely-warning evaluation, H0/H1/H2/H3 mechanisms, and audit pipeline.

Strictly causal, machine-ID-free, label-free feature/scoring pipeline reusing
frozen verified_v4 H predictions, V4ReferencePolicy (G1_local_T2), and local
telemetry caches without rerunning the full V4 suite. All labels are joined
strictly offline after decision arrays are frozen. No raw business filenames
or barcodes are emitted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.stage_selection import assign_leak_events, wilson_ci
from capsule_leak_pred.evaluation.transfer_v3 import (
    FPCAR20FallbackScorerV3,
    LabelStoreV3,
    TargetHistorySeedV3,
    _rt_lightweight_input,
    build_transfer_input_v3,
    estimate_measurement_resolution,
    fit_transfer_reference_v3,
    split_telemetry_and_labels_v3,
)
from capsule_leak_pred.evaluation.transfer_v4 import (
    ReferenceSpecV4,
    compute_config_hash_v4,
    run_reference_replay_v4,
    upgrade_transfer_input_v3_to_v4,
)
from capsule_leak_pred.features.stage_selection import (
    MachineTelemetry,
    _detect_value_change_fresh,
    load_machine_telemetry,
)
from capsule_leak_pred.models.reference_v4 import make_reference_policy_v4
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "h_timely_v5.yaml"

ARM_IDS_V5: tuple[str, ...] = (
    "H0_orig",
    "H1_pre_recovery",
    "H2_pprog_timing",
    "H3_full_cycle",
    "H12_pre_plus_pprog",
    "H13_pre_plus_full",
    "H23_pprog_plus_full",
    "H123_all",
)

H3_BRANCH_STAGE_MAP: dict[str, str] = {
    "h3_p2b_press_dev": "P2B",
    "h3_p3a_dur_dev": "P3A",
    "h3_p3b_press_dev": "P3B",
    "h3_p4a_late_time": "P4A_LATE",
    "h3_p4a_late_pprog": "P4A_LATE",
    "h3_unload_temp_resid": "B_P4B_LATE",
    "h3_unload_press_resid": "B_P4B_LATE",
    "h3_tp_resp_slope": "P4A_TP_SLOPE",
}


# ---------------------------------------------------------------------------
# Config, Validation, Scope Guards, and Timing Opportunity Classifier
# ---------------------------------------------------------------------------


def validate_v5_timing_config(cfg: Mapping[str, Any]) -> tuple[int, int, int]:
    """Validate non-overlapping original and H3 late windows from config."""
    orig_max_tau = int(cfg["timing"]["orig_p4a_max_tau_s"])
    h3_cfg = cfg["h3_full_cycle"]
    late_lo = int(h3_cfg["late_tau_start_s"])
    late_hi = int(h3_cfg["late_tau_end_s"])
    if orig_max_tau < 0:
        raise ValueError(f"orig_p4a_max_tau_s must be >= 0, got {orig_max_tau}")
    if late_lo <= orig_max_tau:
        raise ValueError(
            f"h3_full_cycle.late_tau_start_s ({late_lo}) must be strictly greater than "
            f"timing.orig_p4a_max_tau_s ({orig_max_tau})"
        )
    if late_hi < late_lo:
        raise ValueError(
            f"h3_full_cycle.late_tau_end_s ({late_hi}) must be >= late_tau_start_s ({late_lo})"
        )
    return orig_max_tau, late_lo, late_hi


def load_v5_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate V5-H YAML configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    validate_v5_timing_config(data)
    return data


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def assert_v5_scope_allowed(machines: Sequence[str], cfg: Mapping[str, Any]) -> None:
    """Reject disabled or sealed machines (CU410, CU412, CUG02/G02)."""
    scope = cfg.get("scope", {})
    allowed = {str(m).strip().upper() for m in scope.get("dev_machines", ("CU109", "CU119", "CU308"))}
    disabled = {str(m).strip().upper() for m in scope.get("disabled_machines", ("CU412", "CUG02", "G02"))}
    holdout = str(scope.get("holdout_machine", "CU410")).strip().upper()
    for mc in machines:
        norm = str(mc).strip().upper()
        if norm in disabled or "412" in norm or "G02" in norm:
            raise ValueError(f"Machine {mc!r} is disabled in V5-H scope")
        if norm == holdout or "410" in norm:
            raise PermissionError(f"Holdout machine {mc!r} is sealed and forbidden in V5-H")
        if norm not in allowed:
            raise ValueError(f"Machine {mc!r} is outside authorized V5-H dev machines {sorted(allowed)}")


def _as_str(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and not math.isfinite(value)) or pd.isna(value) else str(value)


def _finite_float(val: Any) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _safe_quantile(arr: np.ndarray, q: float, fallback: float = float("nan")) -> float:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return fallback
    return float(np.quantile(fin, q))


def _robust_center_scale(
    arr: np.ndarray,
    *,
    upper_q: float = 0.95,
    mad_factor: float = 1.4826,
    scale_floor: float = 0.25,
) -> tuple[float, float, int]:
    """Compute fit-only median center and robust upper-tail/MAD scale."""
    fin = np.asarray(arr, dtype=np.float64)
    fin = fin[np.isfinite(fin)]
    if fin.size == 0:
        return float("nan"), float("nan"), 0
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med))) * float(mad_factor)
    q_up = float(np.quantile(fin, upper_q)) - med if fin.size >= 4 else 0.0
    scale = max(q_up, mad, float(scale_floor))
    return med, scale, int(fin.size)


def _prediction_hash_v4(frame: pd.DataFrame) -> str:
    """Recompute transfer_v4._decision_v4_sha256 for one frozen arm."""
    h = hashlib.sha256()
    for col, dtype in (
        ("cycle_idx", np.int64),
        ("start_sec", np.int64),
        ("scorable", bool),
        ("ready", bool),
        ("alarm", bool),
        ("max_score", np.float64),
        ("threshold", np.float64),
        ("margin", np.float64),
    ):
        arr = np.ascontiguousarray(frame[col].to_numpy(dtype=dtype))
        h.update(hashlib.sha256(arr.tobytes()).digest())
    for col in ("scorable_status", "ref_version", "segment_tag", "regime_prompt"):
        joined = "\x1f".join(_as_str(v) for v in frame[col].tolist())
        h.update(joined.encode("utf-8"))
    return h.hexdigest()


def _read_git_head(root: Path) -> str:
    head = root / ".git" / "HEAD"
    if not head.exists():
        return "unknown"
    try:
        txt = head.read_text(encoding="utf-8").strip()
        if txt.startswith("ref:"):
            ref = root / ".git" / txt.split(":", 1)[1].strip()
            if ref.exists():
                return ref.read_text(encoding="utf-8").strip()
        return txt
    except OSError:
        return "unknown"


def _week_label(day: int, weekly_windows: Sequence[Mapping[str, Any]]) -> str:
    for w in weekly_windows:
        lo = int(w["start_day"])
        hi = w.get("end_day")
        if day >= lo and (hi is None or day < int(hi)):
            return str(w["name"])
    return "PRE_EVAL"


def classify_timing_opportunity(
    *,
    alarm: bool,
    alarm_arrival_time_s: float,
    completion_time_s: float = float("nan"),
    next_start_time_s: float = float("nan"),
    latest_intercept_time_s: float = float("nan"),
    response_time_s: float = float("nan"),
    site_deadline_override_s: float = float("nan"),
) -> dict[str, Any]:
    """Classify one alarm against the two-opportunity clock model (Methodology v1.3).

    Strict inequalities enforced:
      - Site timely requires ``A < D``; exact equality ``A == D`` counts as ``late``.
      - In-production requires ``A < E``; post-cycle backfill requires ``E <= A < D``.
      - Offline proxy requires ``A < N``; exact equality ``A == N`` counts as ``offline_late``.
      - Missing ``N`` yields ``no_next_cycle`` (never claimed timely).
      - Missing ``D`` yields ``unknown_site_clock`` (never substitutes ``N`` for ``D``).
    """
    a_t = _finite_float(alarm_arrival_time_s)
    e_t = _finite_float(completion_time_s)
    n_t = _finite_float(next_start_time_s)
    l_t = _finite_float(latest_intercept_time_s)
    r_t = _finite_float(response_time_s)
    d_ovr = _finite_float(site_deadline_override_s)

    if math.isfinite(d_ovr):
        d_t = min(d_ovr, n_t) if math.isfinite(n_t) else d_ovr
    elif math.isfinite(r_t) and (math.isfinite(n_t) or math.isfinite(l_t)):
        if math.isfinite(n_t) and math.isfinite(l_t):
            d_t = min(n_t, l_t) - r_t
        else:
            d_t = (n_t if math.isfinite(n_t) else l_t) - r_t
    else:
        d_t = float("nan")

    site_margin = (d_t - a_t) if (alarm and math.isfinite(a_t) and math.isfinite(d_t)) else float("nan")
    offline_margin = (n_t - a_t) if (alarm and math.isfinite(a_t) and math.isfinite(n_t)) else float("nan")

    if not alarm:
        return {
            "site_deadline_s": d_t,
            "site_margin_s": float("nan"),
            "site_status": "no_alarm",
            "offline_proxy_status": "no_alarm",
            "offline_proxy_margin_s": float("nan"),
        }
    if not math.isfinite(a_t):
        return {
            "site_deadline_s": d_t,
            "site_margin_s": float("nan"),
            "site_status": "unknown_arrival_time",
            "offline_proxy_status": "unknown_arrival_time",
            "offline_proxy_margin_s": float("nan"),
        }

    # Strict A < D check (exact A == D is late).
    if math.isfinite(d_t):
        if a_t >= d_t:
            site_status = "late"
        elif math.isfinite(e_t):
            if a_t < e_t:
                site_status = "timely_in_production"
            elif e_t < d_t:
                site_status = "timely_post_cycle_backfill"
            else:
                site_status = "late"
        else:
            site_status = "timely_stage_unknown"
    else:
        site_status = "unknown_site_clock"

    # Offline proxy strictly separated from site clock (exact A == N is offline_late).
    if not math.isfinite(n_t):
        offline_status = "no_next_cycle"
    elif a_t < n_t:
        offline_status = "offline_before_next_start"
    else:
        offline_status = "offline_late"

    return {
        "site_deadline_s": d_t,
        "site_margin_s": site_margin,
        "site_status": site_status,
        "offline_proxy_status": offline_status,
        "offline_proxy_margin_s": offline_margin,
    }


def _machine_labels_from_telemetry(tel: MachineTelemetry, event_gap_sec: float) -> LabelStoreV3:
    ev_ids, is_first, pos_seq = assign_leak_events(tel.starts, tel.y, event_gap_sec)
    return LabelStoreV3(
        machine=tel.machine,
        state_key=tel.machine,
        cycle_idx=tel.cycle_idx.copy(),
        start_sec=tel.starts.copy(),
        day=tel.days.copy(),
        date=tel.dates.copy(),
        y=tel.y.copy(),
        event_id=ev_ids,
        is_first_tire=is_first,
        pos_seq=pos_seq,
    )


def _align_cycle_keys_strict(
    df: pd.DataFrame,
    expected_cycle_idx: np.ndarray,
    expected_start_sec: np.ndarray,
    *,
    context: str,
) -> None:
    """Validate unique exact (cycle_idx, start_sec) keys with zero duplicates or drift."""
    if df.empty:
        raise ValueError(f"Empty frame during key alignment check: {context}")
    if df[["cycle_idx", "start_sec"]].duplicated().any():
        raise ValueError(f"Duplicate (cycle_idx, start_sec) keys found in {context}")
    cids = df["cycle_idx"].to_numpy(dtype=np.int64)
    starts = df["start_sec"].to_numpy(dtype=np.int64)
    if np.any(cids < 0) or np.any(cids >= len(expected_cycle_idx)):
        raise ValueError(f"cycle_idx out of bounds in {context}")
    if not np.array_equal(expected_cycle_idx[cids], cids):
        raise ValueError(f"cycle_idx identity mismatch in {context}")
    if not np.array_equal(expected_start_sec[cids], starts):
        raise ValueError(f"start_sec identity mismatch in {context}")


def _compute_parity(
    frozen_eval_df: pd.DataFrame,
    cycle_idx: np.ndarray,
    start_sec: np.ndarray,
    alarm: np.ndarray,
    scorable: np.ndarray,
    threshold: np.ndarray,
    *,
    machine: str,
    label: str,
    dropped_score_rows_n: int = 0,
    thr_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compare one candidate replay strictly against frozen verified_v4 parquet."""
    f_eval = frozen_eval_df.sort_values(["cycle_idx", "start_sec"]).reset_index(drop=True)
    order = np.lexsort((start_sec, cycle_idx))
    c_s = np.asarray(cycle_idx, dtype=np.int64)[order]
    st_s = np.asarray(start_sec, dtype=np.int64)[order]
    al_s = np.asarray(alarm, dtype=bool)[order]
    sc_s = np.asarray(scorable, dtype=bool)[order]
    thr_s = np.asarray(threshold, dtype=np.float64)[order]

    f_c = f_eval["cycle_idx"].to_numpy(dtype=np.int64)
    f_st = f_eval["start_sec"].to_numpy(dtype=np.int64)
    dup_cand = int(len(c_s) - len({(int(c), int(s)) for c, s in zip(c_s.tolist(), st_s.tolist(), strict=True)}))
    rows_match = bool(len(f_eval) == len(c_s))
    keys_match = bool(rows_match and dup_cand == 0 and np.array_equal(f_c, c_s) and np.array_equal(f_st, st_s))

    if not keys_match:
        return {
            "machine": machine,
            "label": label,
            "rows_match": rows_match,
            "keys_exact_match": False,
            "duplicate_keys_n": dup_cand,
            "dropped_score_rows_n": int(dropped_score_rows_n),
            "alarm_diff_n": None,
            "scorable_diff_n": None,
            "thr_nan_pattern_diff_n": None,
            "max_thr_abs_diff": float("nan"),
            "passed": False,
        }

    f_al = f_eval["alarm"].to_numpy(dtype=bool)
    f_sc = f_eval["scorable"].to_numpy(dtype=bool)
    f_thr = f_eval["threshold"].to_numpy(dtype=np.float64)
    alarm_diff = int(np.sum(f_al != al_s))
    scorable_diff = int(np.sum(f_sc != sc_s))
    f_fin = np.isfinite(f_thr)
    c_fin = np.isfinite(thr_s)
    nan_diff = int(np.sum(f_fin != c_fin))
    both_fin = f_fin & c_fin
    max_diff = float(np.max(np.abs(f_thr[both_fin] - thr_s[both_fin]))) if np.any(both_fin) else 0.0
    passed = bool(
        rows_match
        and keys_match
        and int(dropped_score_rows_n) == 0
        and alarm_diff == 0
        and scorable_diff == 0
        and nan_diff == 0
        and max_diff <= float(thr_tol)
    )
    return {
        "machine": machine,
        "label": label,
        "rows_match": rows_match,
        "keys_exact_match": keys_match,
        "duplicate_keys_n": dup_cand,
        "dropped_score_rows_n": int(dropped_score_rows_n),
        "alarm_diff_n": alarm_diff,
        "scorable_diff_n": scorable_diff,
        "thr_nan_pattern_diff_n": nan_diff,
        "max_thr_abs_diff": max_diff,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Frozen Verified-V4 Baseline Reconciliation
# ---------------------------------------------------------------------------


def reconcile_frozen_v4_baseline(
    root: Path,
    cfg: Mapping[str, Any],
    telemetry_by_machine: Mapping[str, MachineTelemetry],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify frozen verified_v4 H parquet hashes, keys, and published counts.

    Never deserializes large blind_state.pkl payloads.
    """
    verified_dir = root / str(cfg["verified_v4_dir"])
    core_cfg = _read_yaml(verified_dir / "configs/joint_core.yaml")
    transfer_cfg = _read_yaml(verified_dir / "configs/transfer_v4.yaml")
    metrics_df = pd.read_csv(verified_dir / "machine_metrics.csv")
    base_cfg = cfg["baseline"]
    scenario = str(base_cfg["scenario"])
    policy_id = str(base_cfg["policy_id"])
    config_id = str(base_cfg["config_id"])
    branch_mode = str(base_cfg["branch_mode"])
    ctrl_config_id = str(base_cfg["control_config_id"])
    ctrl_branch_mode = str(base_cfg["control_branch_mode"])
    eval_window = str(base_cfg["eval_window"])
    eval_start_day = int(transfer_cfg["f1_splits"]["eval_start_day"])
    event_gap_sec = float(core_cfg.get("splits", {}).get("event_gap_sec", 21600.0))

    frozen_eval_by_machine: dict[str, pd.DataFrame] = {}
    fold_checks: list[dict[str, Any]] = []
    pooled_fp = 0
    pooled_sc = 0
    pooled_unsc = 0
    pooled_fh = 0
    pooled_ft = 0
    pooled_eh = 0
    pooled_ev = 0

    for fold in transfer_cfg["f1_splits"]["outer_folds"]:
        fold_id = int(fold["fold_id"])
        mc = str(fold["target_machine"])
        assert_v5_scope_allowed([mc], cfg)
        tag = f"fold_{fold_id}_{mc}"
        pred_path = verified_dir / f"predictions/{tag}_predictions_before_labels.parquet"
        done_path = verified_dir / f"checkpoints/{tag}/blind_done.json"
        state_path = verified_dir / f"checkpoints/{tag}/blind_state.pkl"
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if not bool(done.get("blind_complete")):
            raise RuntimeError(f"verified_v4 blind_complete is False for {tag}")
        all_preds = pd.read_parquet(pred_path)
        tel = telemetry_by_machine[mc]
        labels = _machine_labels_from_telemetry(tel, event_gap_sec)

        for cid_chk, bm_chk in ((config_id, branch_mode), (ctrl_config_id, ctrl_branch_mode)):
            arm = all_preds[
                (all_preds["scenario"] == scenario)
                & (all_preds["policy_id"] == policy_id)
                & (all_preds["config_id"] == cid_chk)
                & (all_preds["branch_mode"] == bm_chk)
            ].copy()
            _align_cycle_keys_strict(
                arm,
                tel.cycle_idx.astype(np.int64),
                tel.starts.astype(np.int64),
                context=f"verified_v4:{mc}:{cid_chk}:{bm_chk}",
            )
            key_h = f"F{fold_id}|{scenario}|{policy_id}|{cid_chk}|{bm_chk}"
            actual_hash = _prediction_hash_v4(arm)
            expected_hash = str(done["prediction_hashes"][key_h])
            if actual_hash != expected_hash:
                raise RuntimeError(f"Frozen prediction hash mismatch for {key_h}")

            if cid_chk == config_id and bm_chk == branch_mode:
                idx = arm["cycle_idx"].to_numpy(dtype=np.int64)
                arm["machine"] = mc
                arm["label_y"] = labels.y[idx]
                arm["event_id"] = labels.event_id[idx]
                arm["is_first_tire"] = labels.is_first_tire[idx]
                arm["pos_seq"] = labels.pos_seq[idx]
                arm_eval = arm[arm["day"] >= eval_start_day].sort_values("cycle_idx").reset_index(drop=True)
                frozen_eval_by_machine[mc] = arm_eval

                y_ev = arm_eval["label_y"].to_numpy(dtype=np.int64)
                sc_ev = arm_eval["scorable"].to_numpy(dtype=bool)
                al_ev = arm_eval["alarm"].to_numpy(dtype=bool)
                fi_ev = arm_eval["is_first_tire"].to_numpy(dtype=bool)
                ev_ev = arm_eval["event_id"].to_numpy(dtype=np.int64)
                norm_ev = y_ev == 0
                pos_ev = y_ev == 1
                fp = int(np.sum(al_ev & norm_ev & sc_ev))
                norm_sc = int(np.sum(norm_ev & sc_ev))
                norm_unsc = int(np.sum(norm_ev & (~sc_ev)))
                first_tires = int(np.sum(pos_ev & fi_ev))
                first_hit = int(np.sum(pos_ev & fi_ev & al_ev))
                uniq_ev = np.unique(ev_ev[pos_ev & (ev_ev > 0)])
                events = int(uniq_ev.size)
                events_hit = int(sum(bool(np.any(al_ev[ev_ev == e])) for e in uniq_ev))

                exp_row = metrics_df[
                    (metrics_df["machine"] == mc)
                    & (metrics_df["scenario"] == scenario)
                    & (metrics_df["policy_id"] == policy_id)
                    & (metrics_df["config_id"] == config_id)
                    & (metrics_df["branch_mode"] == branch_mode)
                    & (metrics_df["eval_window"] == eval_window)
                ]
                if len(exp_row) != 1:
                    raise RuntimeError(f"Expected 1 published metric row for {mc}")
                exp = exp_row.iloc[0]
                if (
                    fp != int(exp["fp"])
                    or norm_sc != int(exp["norm_scorable"])
                    or norm_unsc != int(exp["norm_unscorable"])
                    or first_hit != int(exp["first_hit"])
                    or first_tires != int(exp["first_tires"])
                    or events_hit != int(exp["events_hit"])
                    or events != int(exp["events"])
                ):
                    raise RuntimeError(f"Frozen reconciliation mismatch for {mc}")

                pooled_fp += fp
                pooled_sc += norm_sc
                pooled_unsc += norm_unsc
                pooled_fh += first_hit
                pooled_ft += first_tires
                pooled_eh += events_hit
                pooled_ev += events
                fold_checks.append(
                    {
                        "fold_id": fold_id,
                        "machine": mc,
                        "anon_machine_key": f"F{fold_id}_TGT",
                        "hash_match": True,
                        "key_unique_match": True,
                        "blind_state_present": bool(state_path.is_file()),
                        "blind_state_deserialized": False,
                        "eval_cycles": int(len(arm_eval)),
                        "fp": fp,
                        "norm_scorable": norm_sc,
                        "norm_unscorable": norm_unsc,
                        "first_hit": first_hit,
                        "first_tires": first_tires,
                        "events_hit": events_hit,
                        "events": events,
                    }
                )

    exp_pool = base_cfg["expected_pooled"]
    pooled_ok = (
        pooled_fp == int(exp_pool["fp"])
        and pooled_sc == int(exp_pool["norm_scorable"])
        and pooled_unsc == int(exp_pool["norm_unscorable"])
        and pooled_fh == int(exp_pool["first_hit"])
        and pooled_ft == int(exp_pool["first_tires"])
        and pooled_eh == int(exp_pool["events_hit"])
        and pooled_ev == int(exp_pool["events"])
    )
    if not pooled_ok:
        raise RuntimeError(
            f"Pooled frozen baseline mismatch: fp={pooled_fp}/{pooled_sc} "
            f"unsc={pooled_unsc} first={pooled_fh}/{pooled_ft} ev={pooled_eh}/{pooled_ev}"
        )

    summary = {
        "verified_v4_exact_match": True,
        "folds": fold_checks,
        "pooled": {
            "fp": pooled_fp,
            "norm_scorable": pooled_sc,
            "norm_unscorable": pooled_unsc,
            "first_hit": pooled_fh,
            "first_tires": pooled_ft,
            "events_hit": pooled_eh,
            "events": pooled_ev,
        },
    }
    return frozen_eval_by_machine, summary


# ---------------------------------------------------------------------------
# Causal V5 Signal Extraction (H1 Pre-Recovery, H2 Dual-Align, H3 Full-Cycle)
# ---------------------------------------------------------------------------


@dataclass
class MachineV5Signals:
    """Strictly causal, label-free per-cycle signal tensors for one split (fit/cal/eval)."""

    state_key: str
    cycle_idx: np.ndarray  # (N,)
    start_sec: np.ndarray  # (N,)
    day: np.ndarray  # (N,)
    anchor_valid: np.ndarray  # (N,) bool
    anchor_sec: np.ndarray  # (N,) float64
    p_pre_bar: np.ndarray  # (N,) float64
    ref_temp_c: np.ndarray  # (N,) float64
    p4a_tau_stop_s: np.ndarray  # (N,) float64
    p4a_stop_reason: np.ndarray  # (N,) object
    # H1 pre-exhaust recovery summaries (strictly <= t0)
    pre_max_drop_c: np.ndarray  # (N,)
    pre_min_tau_s: np.ndarray  # (N,)
    pre_recovery_slope_c_per_s: np.ndarray  # (N,)
    pre_fresh_n: np.ndarray  # (N,) int64
    # P4A extended window [0..late_max_tau] (default 0..60)
    temp_c: np.ndarray  # (N, L)
    temp_rise: np.ndarray  # (N, L)
    temp_fresh: np.ndarray  # (N, L) bool
    press_bar: np.ndarray  # (N, L)
    press_fresh: np.ndarray  # (N, L) bool
    press_progress: np.ndarray  # (N, L)
    temp_rate_c_per_s: np.ndarray  # (N, L)
    cum_press_fresh: np.ndarray  # (N, L) int64
    cum_temp_fresh: np.ndarray  # (N, L) int64
    dp_from_t0_bar: np.ndarray  # (N, L)
    tp_resp_slope: np.ndarray  # (N, L)
    # H3 pre-exhaust stage features (strictly causal confirmation time)
    p2b_hold_press_bar: np.ndarray  # (N,)
    p2b_confirm_abs_s: np.ndarray  # (N,)
    p3a_dur_s: np.ndarray  # (N,)
    p3a_confirm_abs_s: np.ndarray  # (N,)
    p3b_hold_press_bar: np.ndarray  # (N,)
    p3b_confirm_abs_s: np.ndarray  # (N,)
    # H3 unload/vacuum window [0..unload_post_max_s] starting at causal t_unload
    unload_detected: np.ndarray  # (N,) bool
    unload_abs_s: np.ndarray  # (N,) float64
    unload_temp_rise: np.ndarray  # (N, U)
    unload_temp_fresh: np.ndarray  # (N, U) bool
    unload_press_bar: np.ndarray  # (N, U)
    unload_press_fresh: np.ndarray  # (N, U) bool
    # Channel availability stats (for coverage funnel)
    has_raw_temp: np.ndarray  # (N,) bool
    has_raw_press: np.ndarray  # (N,) bool
    has_raw_valve: np.ndarray  # (N,) bool
    has_fresh_temp_tpwin: np.ndarray  # (N,) bool
    has_fresh_press_tpwin: np.ndarray  # (N,) bool
    has_joint_fresh_tp_tpwin: np.ndarray  # (N,) bool
    has_joint_n_tp_tpwin: np.ndarray  # (N,) bool


def extract_v5_signals(
    blind_tel: MachineTelemetry,
    cycles_df: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    eps_fresh: float = 1e-6,
    t_cutoff_by_cycle: np.ndarray | None = None,
    cap_at_next_start: bool = True,
) -> MachineV5Signals:
    """Extract strictly causal H1/H2/H3 signal tensors from label-free telemetry.

    Never reads labels. When ``t_cutoff_by_cycle`` is provided, no sample with
    index strictly greater than ``t_cutoff_by_cycle[i]`` is accessed for cycle i.
    """
    validate_v5_timing_config(cfg)
    n = int(len(cycles_df))
    h1_cfg = cfg["h1_pre_recovery"]
    h3_cfg = cfg["h3_full_cycle"]
    tp_cfg = cfg["tp_funnel_diag"]
    pre_lb = int(h1_cfg["pre_lookback_s"])
    drop_step = int(h1_cfg["drop_step_s"])
    late_max = int(h3_cfg["late_tau_end_s"])
    l_len = late_max + 1
    u_len = int(h3_cfg["unload_post_end_s"]) + 1
    min_dp_slope = float(h3_cfg["min_dp_tp_slope_bar"])
    min_ft_slope = int(h3_cfg["min_fresh_temp_tp_slope"])
    min_fp_slope = int(h3_cfg["min_fresh_press_tp_slope"])
    min_ft_rate = int(cfg["h2_pprog_timing"]["min_temp_fresh_for_rate"])
    tp_max_tau = int(tp_cfg["p4a_max_tau_s"])
    tp_min_consec = int(tp_cfg["min_consecutive_fresh"])

    press = blind_tel.pressure
    temp = blind_tel.temp
    t_fresh = blind_tel.temp_is_fresh.astype(bool)
    valve = blind_tel.valve
    p_fresh = _detect_value_change_fresh(press, eps_fresh)
    tel_len = len(press)

    next_start_map: dict[int, int] = {}
    if cap_at_next_start and len(blind_tel.cycle_idx) > 1:
        for k in range(len(blind_tel.cycle_idx) - 1):
            next_start_map[int(blind_tel.cycle_idx[k])] = int(blind_tel.starts[k + 1])

    cids = cycles_df["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cycles_df["start_sec"].to_numpy(dtype=np.int64)
    days = cycles_df["day"].to_numpy(dtype=np.int64)
    anch_valid = cycles_df["anchor_valid"].to_numpy(dtype=bool)
    anch_sec = cycles_df["anchor_sec"].to_numpy(dtype=np.float64)
    p_pre = cycles_df["p4a_p_pre_bar"].to_numpy(dtype=np.float64) if "p4a_p_pre_bar" in cycles_df.columns else np.full(n, np.nan)
    ref_t = cycles_df["p3b_pre_temp_at_t0_c"].to_numpy(dtype=np.float64) if "p3b_pre_temp_at_t0_c" in cycles_df.columns else np.full(n, np.nan)
    tau_stop = cycles_df["p4a_tau_stop_s"].to_numpy(dtype=np.float64) if "p4a_tau_stop_s" in cycles_df.columns else np.full(n, np.nan)
    stop_reason = cycles_df["p4a_stop_reason"].astype(str).to_numpy(dtype=object) if "p4a_stop_reason" in cycles_df.columns else np.full(n, "no_anchor", dtype=object)

    t_p2a_end = cycles_df["t_p2a_end_s"].to_numpy(dtype=np.float64) if "t_p2a_end_s" in cycles_df.columns else np.full(n, np.nan)
    t_p2b_end = cycles_df["t_p2b_end_s"].to_numpy(dtype=np.float64) if "t_p2b_end_s" in cycles_df.columns else np.full(n, np.nan)
    t_p3a_start = cycles_df["t_p3a_start_s"].to_numpy(dtype=np.float64) if "t_p3a_start_s" in cycles_df.columns else np.full(n, np.nan)
    t_p3a_end = cycles_df["t_p3a_end_s"].to_numpy(dtype=np.float64) if "t_p3a_end_s" in cycles_df.columns else np.full(n, np.nan)
    t_p3b_end = cycles_df["t_p3b_online_end_s"].to_numpy(dtype=np.float64) if "t_p3b_online_end_s" in cycles_df.columns else np.full(n, np.nan)
    p3b_hold_p = cycles_df["p3b_hold_pressure_bar"].to_numpy(dtype=np.float64) if "p3b_hold_pressure_bar" in cycles_df.columns else np.full(n, np.nan)

    pre_max_drop = np.full(n, np.nan, dtype=np.float64)
    pre_min_tau = np.full(n, np.nan, dtype=np.float64)
    pre_rec_slope = np.full(n, np.nan, dtype=np.float64)
    pre_fresh_n = np.zeros(n, dtype=np.int64)

    temp_c = np.full((n, l_len), np.nan, dtype=np.float64)
    temp_rise = np.full((n, l_len), np.nan, dtype=np.float64)
    temp_fresh_m = np.zeros((n, l_len), dtype=bool)
    press_bar = np.full((n, l_len), np.nan, dtype=np.float64)
    press_fresh_m = np.zeros((n, l_len), dtype=bool)
    press_prog = np.full((n, l_len), np.nan, dtype=np.float64)
    temp_rate = np.full((n, l_len), np.nan, dtype=np.float64)
    cum_p_fresh = np.zeros((n, l_len), dtype=np.int64)
    cum_t_fresh = np.zeros((n, l_len), dtype=np.int64)
    dp_from_t0 = np.full((n, l_len), np.nan, dtype=np.float64)
    tp_slope = np.full((n, l_len), np.nan, dtype=np.float64)

    p2b_press = np.full(n, np.nan, dtype=np.float64)
    p2b_conf = np.full(n, np.nan, dtype=np.float64)
    p3a_dur = np.full(n, np.nan, dtype=np.float64)
    p3a_conf = np.full(n, np.nan, dtype=np.float64)
    p3b_press_out = np.full(n, np.nan, dtype=np.float64)
    p3b_conf = np.full(n, np.nan, dtype=np.float64)

    unload_det = np.zeros(n, dtype=bool)
    unload_abs = np.full(n, np.nan, dtype=np.float64)
    unload_t_rise = np.full((n, u_len), np.nan, dtype=np.float64)
    unload_t_fresh = np.zeros((n, u_len), dtype=bool)
    unload_p_bar = np.full((n, u_len), np.nan, dtype=np.float64)
    unload_p_fresh = np.zeros((n, u_len), dtype=bool)

    has_raw_t = np.zeros(n, dtype=bool)
    has_raw_p = np.zeros(n, dtype=bool)
    has_raw_v = np.zeros(n, dtype=bool)
    has_ft_tp = np.zeros(n, dtype=bool)
    has_fp_tp = np.zeros(n, dtype=bool)
    has_jtp_tp = np.zeros(n, dtype=bool)
    has_jntp_tp = np.zeros(n, dtype=bool)

    for i in range(n):
        cid = int(cids[i])
        s0 = int(starts[i])
        hard_end = tel_len - 1
        if cap_at_next_start and cid in next_start_map:
            hard_end = min(hard_end, next_start_map[cid] - 1)
        if t_cutoff_by_cycle is not None:
            cut_i = int(math.floor(float(t_cutoff_by_cycle[i])))
            hard_end = min(hard_end, cut_i)

        if hard_end >= max(0, s0) and max(0, s0) < tel_len:
            sl_hi = min(tel_len, hard_end + 1)
            sl_lo = max(0, s0)
            if sl_hi > sl_lo:
                has_raw_t[i] = bool(np.any(np.isfinite(temp[sl_lo:sl_hi])))
                has_raw_p[i] = bool(np.any(np.isfinite(press[sl_lo:sl_hi])))
                if valve is not None:
                    has_raw_v[i] = bool(np.any(np.isfinite(valve[sl_lo:sl_hi])))

        if math.isfinite(t_p2a_end[i]) and math.isfinite(t_p2b_end[i]):
            a_p2 = int(round(t_p2a_end[i]))
            b_p2 = int(round(t_p2b_end[i]))
            if 0 <= a_p2 <= b_p2 <= hard_end and b_p2 < tel_len:
                seg = press[a_p2 : b_p2 + 1]
                fin = seg[np.isfinite(seg)]
                if fin.size >= 5:
                    p2b_press[i] = float(np.median(fin))
                    p2b_conf[i] = float(b_p2)

        if math.isfinite(t_p3a_start[i]) and math.isfinite(t_p3a_end[i]):
            a_p3 = int(round(t_p3a_start[i]))
            b_p3 = int(round(t_p3a_end[i]))
            if 0 <= a_p3 < b_p3 <= hard_end and b_p3 < tel_len:
                p3a_dur[i] = float(b_p3 - a_p3)
                p3a_conf[i] = float(b_p3)

        if math.isfinite(p3b_hold_p[i]) and math.isfinite(t_p3b_end[i]):
            c_p3b = int(round(t_p3b_end[i]))
            if 0 <= c_p3b <= hard_end:
                p3b_press_out[i] = float(p3b_hold_p[i])
                p3b_conf[i] = float(c_p3b)

        if not bool(anch_valid[i]) or not math.isfinite(anch_sec[i]):
            continue
        t0 = int(round(anch_sec[i]))
        if t0 > hard_end or t0 < 0 or t0 >= tel_len:
            continue

        # H1 pre-exhaust window [t0 - pre_lb, t0] strictly <= t0 (and <= hard_end).
        p_lo = max(0, max(s0 - pre_lb, t0 - pre_lb))
        p_hi = min(hard_end, t0)
        if p_hi >= p_lo:
            pre_t = temp[p_lo : p_hi + 1]
            pre_f = t_fresh[p_lo : p_hi + 1]
            pre_fresh_n[i] = int(np.sum(pre_f & np.isfinite(pre_t)))
            if len(pre_t) > drop_step:
                t_a = pre_t[:-drop_step]
                t_b = pre_t[drop_step:]
                ok_d = np.isfinite(t_a) & np.isfinite(t_b)
                if np.any(ok_d):
                    pre_max_drop[i] = float(np.max(t_a[ok_d] - t_b[ok_d]))
            fin_idx = np.flatnonzero(np.isfinite(pre_t))
            if fin_idx.size >= 1:
                min_rel = int(fin_idx[int(np.argmin(pre_t[fin_idx]))])
                min_pos = p_lo + min_rel
                last_pos = p_lo + int(fin_idx[-1])
                pre_min_tau[i] = float(min_pos - t0)
                if last_pos > min_pos:
                    pre_rec_slope[i] = float((temp[last_pos] - temp[min_pos]) / float(last_pos - min_pos))
                else:
                    pre_rec_slope[i] = 0.0

        # P4A [0..late_max] strictly bounded by hard_end.
        hi_idx = min(tel_len - 1, hard_end, t0 + late_max)
        span = hi_idx - t0 + 1
        if span <= 0:
            continue
        t_seg = temp[t0 : hi_idx + 1]
        tf_seg = t_fresh[t0 : hi_idx + 1] & np.isfinite(t_seg)
        p_seg = press[t0 : hi_idx + 1]
        pf_seg = p_fresh[t0 : hi_idx + 1] & np.isfinite(p_seg)

        temp_c[i, :span] = t_seg
        temp_fresh_m[i, :span] = tf_seg
        press_bar[i, :span] = p_seg
        press_fresh_m[i, :span] = pf_seg
        cum_t_fresh[i, :span] = np.cumsum(tf_seg.astype(np.int64))
        cum_p_fresh[i, :span] = np.cumsum(pf_seg.astype(np.int64))
        if span < l_len:
            cum_t_fresh[i, span:] = cum_t_fresh[i, span - 1]
            cum_p_fresh[i, span:] = cum_p_fresh[i, span - 1]

        ref_i = float(ref_t[i]) if math.isfinite(ref_t[i]) else float("nan")
        if math.isfinite(ref_i):
            temp_rise[i, :span] = t_seg - ref_i

        pp_i = float(p_pre[i]) if math.isfinite(p_pre[i]) else float("nan")
        if math.isfinite(pp_i) and pp_i > 1.0:
            phi = np.clip((pp_i - p_seg) / pp_i, 0.0, 1.0)
            phi[~np.isfinite(p_seg)] = np.nan
            press_prog[i, :span] = phi

        prev_ft_tau: int | None = None
        prev_ft_val = float("nan")
        first_p_val = float(p_seg[0]) if math.isfinite(p_seg[0]) else pp_i
        for u in range(span):
            if tf_seg[u]:
                if prev_ft_tau is not None and cum_t_fresh[i, u] >= min_ft_rate:
                    dt_u = max(1, u - prev_ft_tau)
                    temp_rate[i, u] = (float(t_seg[u]) - prev_ft_val) / float(dt_u)
                prev_ft_tau = u
                prev_ft_val = float(t_seg[u])
            if math.isfinite(first_p_val) and math.isfinite(p_seg[u]):
                dp_u = first_p_val - float(p_seg[u])
                dp_from_t0[i, u] = dp_u
                if (
                    math.isfinite(temp_rise[i, u])
                    and cum_t_fresh[i, u] >= min_ft_slope
                    and cum_p_fresh[i, u] >= min_fp_slope
                    and dp_u >= min_dp_slope
                ):
                    tp_slope[i, u] = float(temp_rise[i, u]) / dp_u

        e_span = min(tp_max_tau + 1, span)
        has_ft_tp[i] = bool(np.any(tf_seg[:e_span]))
        has_fp_tp[i] = bool(np.any(pf_seg[:e_span]))
        joint_tp = tf_seg[:e_span] & pf_seg[:e_span]
        has_jtp_tp[i] = bool(np.any(joint_tp))
        has_jntp_tp[i] = bool(int(np.sum(joint_tp)) >= tp_min_consec)

        sr_i = str(stop_reason[i])
        ts_i = float(tau_stop[i])
        if sr_i not in ("cap_30s", "no_anchor", "nan", "") and math.isfinite(ts_i) and ts_i >= 0:
            tu = int(round(t0 + ts_i))
            if 0 <= tu <= hard_end and tu < tel_len:
                unload_det[i] = True
                unload_abs[i] = float(tu)
                u_hi = min(tel_len - 1, hard_end, tu + u_len - 1)
                u_span = u_hi - tu + 1
                ut = temp[tu : u_hi + 1]
                up = press[tu : u_hi + 1]
                unload_t_fresh[i, :u_span] = t_fresh[tu : u_hi + 1] & np.isfinite(ut)
                unload_p_bar[i, :u_span] = up
                unload_p_fresh[i, :u_span] = p_fresh[tu : u_hi + 1] & np.isfinite(up)
                if math.isfinite(ref_i):
                    unload_t_rise[i, :u_span] = ut - ref_i

    return MachineV5Signals(
        state_key=str(blind_tel.machine),
        cycle_idx=cids,
        start_sec=starts,
        day=days,
        anchor_valid=anch_valid,
        anchor_sec=anch_sec,
        p_pre_bar=p_pre,
        ref_temp_c=ref_t,
        p4a_tau_stop_s=tau_stop,
        p4a_stop_reason=stop_reason,
        pre_max_drop_c=pre_max_drop,
        pre_min_tau_s=pre_min_tau,
        pre_recovery_slope_c_per_s=pre_rec_slope,
        pre_fresh_n=pre_fresh_n,
        temp_c=temp_c,
        temp_rise=temp_rise,
        temp_fresh=temp_fresh_m,
        press_bar=press_bar,
        press_fresh=press_fresh_m,
        press_progress=press_prog,
        temp_rate_c_per_s=temp_rate,
        cum_press_fresh=cum_p_fresh,
        cum_temp_fresh=cum_t_fresh,
        dp_from_t0_bar=dp_from_t0,
        tp_resp_slope=tp_slope,
        p2b_hold_press_bar=p2b_press,
        p2b_confirm_abs_s=p2b_conf,
        p3a_dur_s=p3a_dur,
        p3a_confirm_abs_s=p3a_conf,
        p3b_hold_press_bar=p3b_press_out,
        p3b_confirm_abs_s=p3b_conf,
        unload_detected=unload_det,
        unload_abs_s=unload_abs,
        unload_temp_rise=unload_t_rise,
        unload_temp_fresh=unload_t_fresh,
        unload_press_bar=unload_p_bar,
        unload_press_fresh=unload_p_fresh,
        has_raw_temp=has_raw_t,
        has_raw_press=has_raw_p,
        has_raw_valve=has_raw_v,
        has_fresh_temp_tpwin=has_ft_tp,
        has_fresh_press_tpwin=has_fp_tp,
        has_joint_fresh_tp_tpwin=has_jtp_tp,
        has_joint_n_tp_tpwin=has_jntp_tp,
    )


# ---------------------------------------------------------------------------
# Fit-Only Models: H1 Pre-Recovery, H2 PProg Timing, H3 Full-Cycle Branches
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FittedH1State:
    applicable: bool
    reason: str
    fit_n: int
    drop_thr_c: float
    slope_thr_c_per_s: float
    med_drop_c: float
    med_slope_c_per_s: float
    expected_base_rise: np.ndarray
    ridge_weights: np.ndarray


@dataclass(frozen=True)
class FittedH2State:
    applicable: bool
    reason: str
    bin_edges: np.ndarray
    bin_counts: np.ndarray
    mu_pprog: np.ndarray
    scale_pprog: np.ndarray
    mu_rate: np.ndarray
    scale_rate: np.ndarray
    dual_center: float
    dual_scale: float
    h0_center: float
    h0_scale: float
    h2_len: int


@dataclass(frozen=True)
class FittedH3Branch:
    branch_id: str
    stage: str
    applicable: bool
    reason: str
    fit_n: int
    center: float
    scale: float
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FittedH3State:
    branches: dict[str, FittedH3Branch]
    h0_center: float
    h0_scale: float
    h0_fit_n: int


def _score_df_to_matrices(
    scores_df: pd.DataFrame,
    cycle_idx: np.ndarray,
    anchor_sec: np.ndarray,
    *,
    max_tau: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Project H0 per-timestamp score DataFrame onto (N, max_tau+1) grids aligned by cycle_idx.

    Returns ``(score_mat, valid_mat, branch_mat, ev_time_mat, dropped_scorable_rows_n)``.
    """
    n = len(cycle_idx)
    t_len = int(max_tau) + 1
    sc_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    val_mat = np.zeros((n, t_len), dtype=bool)
    br_mat = np.full((n, t_len), "none", dtype=object)
    ev_mat = np.full((n, t_len), np.nan, dtype=np.float64)
    dropped_n = 0
    if n == 0 or scores_df.empty:
        return sc_mat, val_mat, br_mat, ev_mat, dropped_n

    cid_to_pos = {int(c): i for i, c in enumerate(cycle_idx.tolist())}
    sc_rows = scores_df["scorable"].to_numpy(dtype=bool) & np.isfinite(scores_df["raw_score"].to_numpy(dtype=np.float64))
    sub = scores_df.loc[sc_rows]
    if sub.empty:
        return sc_mat, val_mat, br_mat, ev_mat, dropped_n

    for r in sub[["cycle_idx", "rel_t0_s", "raw_score", "branch", "evidence_time_s"]].itertuples(index=False):
        pos = cid_to_pos.get(int(r.cycle_idx))
        if pos is None:
            dropped_n += 1
            continue
        rel = _finite_float(r.rel_t0_s)
        if not math.isfinite(rel):
            dropped_n += 1
            continue
        tau = int(round(rel))
        if tau < 0 or tau > max_tau:
            dropped_n += 1
            continue
        val = float(r.raw_score)
        if (not val_mat[pos, tau]) or val > sc_mat[pos, tau]:
            val_mat[pos, tau] = True
            sc_mat[pos, tau] = val
            br_mat[pos, tau] = str(r.branch)
            ev_t = _finite_float(r.evidence_time_s)
            ev_mat[pos, tau] = ev_t if math.isfinite(ev_t) else (
                float(anchor_sec[pos]) + float(tau) if math.isfinite(float(anchor_sec[pos])) else float("nan")
            )
    return sc_mat, val_mat, br_mat, ev_mat, dropped_n


def _h0_matrix_max(sc_mat: np.ndarray, val_mat: np.ndarray) -> np.ndarray:
    n = sc_mat.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    ok = np.any(val_mat & np.isfinite(sc_mat), axis=1)
    if np.any(ok):
        masked = np.where(val_mat & np.isfinite(sc_mat), sc_mat, -np.inf)
        out[ok] = np.max(masked[ok], axis=1)
    return out


def fit_h1_pre_recovery(
    fit_sig: MachineV5Signals,
    cfg: Mapping[str, Any],
    *,
    t_len: int | None = None,
) -> FittedH1State:
    """Fit pre-exhaust drop/slope thresholds and expected normal recovery ridge curve."""
    h1_cfg = cfg["h1_pre_recovery"]
    min_fit = int(h1_cfg["min_fit_samples"])
    q_drop = float(h1_cfg["pre_drop_quantile"])
    q_slope = float(h1_cfg["pre_slope_quantile"])
    q_base = float(h1_cfg["min_baseline_rise_q"])
    lam = float(h1_cfg["ridge_lambda"])
    use_t_len = int(h1_cfg["max_trigger_tau_s"]) + 1 if t_len is None else min(int(t_len), int(h1_cfg["max_trigger_tau_s"]) + 1)

    ok = fit_sig.anchor_valid & np.isfinite(fit_sig.pre_max_drop_c) & np.isfinite(fit_sig.pre_recovery_slope_c_per_s)
    fit_n = int(np.sum(ok))
    if fit_n < min_fit:
        return FittedH1State(
            applicable=False,
            reason=f"insufficient_fit_pre_exhaust_{fit_n}_lt_{min_fit}",
            fit_n=fit_n,
            drop_thr_c=float("nan"),
            slope_thr_c_per_s=float("nan"),
            med_drop_c=float("nan"),
            med_slope_c_per_s=float("nan"),
            expected_base_rise=np.zeros(use_t_len, dtype=np.float64),
            ridge_weights=np.zeros((use_t_len, 2), dtype=np.float64),
        )

    drops = fit_sig.pre_max_drop_c[ok]
    slopes = fit_sig.pre_recovery_slope_c_per_s[ok]
    med_drop = float(np.median(drops))
    med_slope = float(np.median(slopes))
    drop_thr = float(np.quantile(drops, q_drop))
    slope_thr = float(np.quantile(slopes, q_slope))

    x_drop = np.maximum(0.0, drops - med_drop)
    x_slope = np.maximum(0.0, slopes - med_slope)
    x_mat = np.column_stack([x_drop, x_slope])

    base_rise = np.zeros(use_t_len, dtype=np.float64)
    weights = np.zeros((use_t_len, 2), dtype=np.float64)
    tr_ok = fit_sig.temp_rise[ok, :use_t_len]
    for tau in range(use_t_len):
        col = tr_ok[:, tau]
        fin = np.isfinite(col)
        if int(np.sum(fin)) >= 5:
            b_val = float(np.quantile(col[fin], q_base))
            base_rise[tau] = b_val
            y_res = col[fin] - b_val
            xf = x_mat[fin]
            if float(np.sum(xf * xf)) > 1e-9:
                xtx_f = xf.T @ xf + lam * np.eye(2, dtype=np.float64)
                w = np.linalg.solve(xtx_f, xf.T @ y_res)
                weights[tau] = np.maximum(0.0, w)
        elif tau > 0:
            base_rise[tau] = base_rise[tau - 1]
    return FittedH1State(
        applicable=True,
        reason="ok",
        fit_n=fit_n,
        drop_thr_c=drop_thr,
        slope_thr_c_per_s=slope_thr,
        med_drop_c=med_drop,
        med_slope_c_per_s=med_slope,
        expected_base_rise=base_rise,
        ridge_weights=weights,
    )


def apply_h1_conflict_gate(
    sig: MachineV5Signals,
    h1_fit: FittedH1State,
    base_score_mat: np.ndarray,
    base_valid_mat: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    override_ref_score_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply strictly causal H1 pre-exhaust recovery conflict-wait transformation.

    Uses single-ratio strong-evidence override algebra so combining H1 with H2
    never squares the override ratio:
      When unresolved recovery conflict holds within ``max_wait_s``, emits
      ``min(base_score, override_ref / strong_override_ratio)``.
      Once ``(tau - wait_start_tau) > max_wait_s`` or a fresh temperature refresh
      exceeds expected recovery, conflict wait ends and ``base_score`` is restored.
    """
    n, t_len = base_score_mat.shape
    out_sc = base_score_mat.copy()
    ref_mat = base_score_mat if override_ref_score_mat is None else override_ref_score_mat
    stats = {
        "conflict_cycles": 0,
        "deferred_points": 0,
        "resolved_fresh_points": 0,
        "wait_expired_points": 0,
        "active_cycles": 0,
    }
    if not h1_fit.applicable or n == 0:
        return out_sc, base_valid_mat.copy(), stats

    h1_cfg = cfg["h1_pre_recovery"]
    min_fresh = int(h1_cfg["min_pre_fresh_n"])
    max_wait = int(h1_cfg["max_wait_s"])
    max_gate_tau = min(t_len - 1, int(h1_cfg["max_trigger_tau_s"]), len(h1_fit.expected_base_rise) - 1)
    override_ratio = max(1.0, float(h1_cfg["strong_override_ratio"]))

    for i in range(n):
        if not bool(sig.anchor_valid[i]):
            continue
        d_i = float(sig.pre_max_drop_c[i])
        s_i = float(sig.pre_recovery_slope_c_per_s[i])
        fn_i = int(sig.pre_fresh_n[i])
        if fn_i < min_fresh or not (math.isfinite(d_i) or math.isfinite(s_i)):
            continue
        pre_flag = (
            (math.isfinite(d_i) and d_i > h1_fit.drop_thr_c)
            or (math.isfinite(s_i) and s_i > h1_fit.slope_thr_c_per_s)
        )
        if not pre_flag:
            continue

        stats["active_cycles"] += 1
        dx = max(0.0, d_i - h1_fit.med_drop_c) if math.isfinite(d_i) else 0.0
        sx = max(0.0, s_i - h1_fit.med_slope_c_per_s) if math.isfinite(s_i) else 0.0

        conflict_started = False
        conflict_resolved = False
        wait_start_tau = -1

        def _gate_val(row_i: int, col_tau: int) -> float:
            b_v = float(base_score_mat[row_i, col_tau])
            r_v = float(ref_mat[row_i, col_tau])
            if math.isfinite(r_v):
                return min(b_v, r_v / override_ratio)
            return b_v / override_ratio

        for tau in range(max_gate_tau + 1):
            if conflict_resolved:
                break
            tr_val = float(sig.temp_rise[i, tau])
            if not math.isfinite(tr_val):
                if conflict_started:
                    if (tau - wait_start_tau) > max_wait:
                        conflict_resolved = True
                        stats["wait_expired_points"] += 1
                    elif base_valid_mat[i, tau] and math.isfinite(float(base_score_mat[i, tau])):
                        out_sc[i, tau] = _gate_val(i, tau)
                        stats["deferred_points"] += 1
                continue
            exp_rise = float(
                h1_fit.expected_base_rise[tau]
                + h1_fit.ridge_weights[tau, 0] * dx
                + h1_fit.ridge_weights[tau, 1] * sx
            )
            is_fresh = bool(sig.temp_fresh[i, tau])
            if not conflict_started:
                if tr_val <= exp_rise:
                    conflict_started = True
                    wait_start_tau = tau
                    stats["conflict_cycles"] += 1
                    if base_valid_mat[i, tau] and math.isfinite(float(base_score_mat[i, tau])):
                        out_sc[i, tau] = _gate_val(i, tau)
                        stats["deferred_points"] += 1
            else:
                if is_fresh and tr_val > exp_rise:
                    conflict_resolved = True
                    stats["resolved_fresh_points"] += 1
                elif (tau - wait_start_tau) > max_wait:
                    conflict_resolved = True
                    stats["wait_expired_points"] += 1
                elif base_valid_mat[i, tau] and math.isfinite(float(base_score_mat[i, tau])):
                    out_sc[i, tau] = _gate_val(i, tau)
                    stats["deferred_points"] += 1
    return out_sc, base_valid_mat.copy(), stats


def fit_h2_pprog_timing(
    fit_sig: MachineV5Signals,
    h0_fit_sc_mat: np.ndarray,
    h0_fit_val_mat: np.ndarray,
    cfg: Mapping[str, Any],
) -> FittedH2State:
    """Fit pressure-progress-aligned normal rise and rate envelopes strictly on fit split."""
    h2_cfg = cfg["h2_pprog_timing"]
    bw = float(h2_cfg["pprog_bin_width"])
    min_bin = int(h2_cfg["min_bin_cycles"])
    min_pf = int(h2_cfg["min_press_fresh_for_align"])
    req_cur_p = bool(h2_cfg.get("require_current_fresh_press", True))
    req_cur_t = bool(h2_cfg.get("require_current_fresh_temp", True))
    w_r = float(h2_cfg["rate_weight"])
    floor_c = float(h2_cfg["scale_floor_c"])
    floor_r = float(h2_cfg["rate_scale_floor_c_per_s"])
    h2_len = min(int(h0_fit_sc_mat.shape[1]), int(h2_cfg["p4a_max_tau_s"]) + 1)
    mad_f = float(cfg["calibration"]["mad_scale_factor"])
    upper_q = float(cfg["calibration"]["scale_upper_quantile"])
    scale_floor = float(cfg["calibration"]["scale_floor"])

    n_bins = max(1, int(round(1.0 / bw)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    mu_p = np.full(n_bins, np.nan, dtype=np.float64)
    sc_p = np.full(n_bins, np.nan, dtype=np.float64)
    mu_r = np.full(n_bins, np.nan, dtype=np.float64)
    sc_r = np.full(n_bins, np.nan, dtype=np.float64)

    n = len(fit_sig.cycle_idx)
    h0_max = _h0_matrix_max(h0_fit_sc_mat, h0_fit_val_mat)
    h0_center, h0_scale, h0_n = _robust_center_scale(h0_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=scale_floor)

    if n == 0 or h0_n < 10 or h2_len <= 0:
        return FittedH2State(
            False, "insufficient_h0_fit_cycles", edges, bin_counts, mu_p, sc_p, mu_r, sc_r,
            float("nan"), float("nan"), h0_center, h0_scale, h2_len,
        )

    phi = fit_sig.press_progress[:, :h2_len]
    tr = fit_sig.temp_rise[:, :h2_len]
    rt = fit_sig.temp_rate_c_per_s[:, :h2_len]
    ok_base = (
        fit_sig.anchor_valid[:, None]
        & (fit_sig.cum_press_fresh[:, :h2_len] >= min_pf)
        & (fit_sig.press_fresh[:, :h2_len] if req_cur_p else True)
        & (fit_sig.temp_fresh[:, :h2_len] if req_cur_t else True)
        & np.isfinite(phi)
        & np.isfinite(tr)
    )
    b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mb = ok_base & (b_idx == b)
        cyc_cnt = int(np.sum(np.any(mb, axis=1)))
        bin_counts[b] = cyc_cnt
        if cyc_cnt >= min_bin:
            m_v, s_v, _ = _robust_center_scale(tr[mb], upper_q=upper_q, mad_factor=mad_f, scale_floor=floor_c)
            mu_p[b] = m_v
            sc_p[b] = s_v
            r_vals = rt[mb & np.isfinite(rt)]
            if r_vals.size >= min_bin:
                mr_v, sr_v, _ = _robust_center_scale(r_vals, upper_q=upper_q, mad_factor=mad_f, scale_floor=floor_r)
                mu_r[b] = mr_v
                sc_r[b] = sr_v

    if int(np.sum(np.isfinite(mu_p))) == 0:
        return FittedH2State(
            False, "no_supported_pprog_bins_with_fresh_pressure", edges, bin_counts, mu_p, sc_p, mu_r, sc_r,
            float("nan"), float("nan"), h0_center, h0_scale, h2_len,
        )

    z_dual_mat = _compute_h2_z_dual(
        fit_sig, edges, mu_p, sc_p, mu_r, sc_r,
        min_pf=min_pf, req_cur_p=req_cur_p, req_cur_t=req_cur_t, w_r=w_r, t_len=h2_len,
    )
    z_max = _h0_matrix_max(z_dual_mat, np.isfinite(z_dual_mat))
    d_center, d_scale, d_n = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=scale_floor)
    if d_n < 10:
        return FittedH2State(
            False, f"insufficient_h2_fit_cycles_{d_n}", edges, bin_counts, mu_p, sc_p, mu_r, sc_r,
            d_center, d_scale, h0_center, h0_scale, h2_len,
        )
    return FittedH2State(
        True, "ok", edges, bin_counts, mu_p, sc_p, mu_r, sc_r,
        d_center, d_scale, h0_center, h0_scale, h2_len,
    )


def _compute_h2_z_dual(
    sig: MachineV5Signals,
    edges: np.ndarray,
    mu_p: np.ndarray,
    sc_p: np.ndarray,
    mu_r: np.ndarray,
    sc_r: np.ndarray,
    *,
    min_pf: int,
    req_cur_p: bool,
    req_cur_t: bool,
    w_r: float,
    t_len: int,
) -> np.ndarray:
    n = len(sig.cycle_idx)
    n_bins = len(mu_p)
    out = np.full((n, t_len), np.nan, dtype=np.float64)
    if n == 0 or t_len <= 0:
        return out
    phi = sig.press_progress[:, :t_len]
    tr = sig.temp_rise[:, :t_len]
    rt = sig.temp_rate_c_per_s[:, :t_len]
    b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
    mp = mu_p[b_idx]
    sp = sc_p[b_idx]
    mr = mu_r[b_idx]
    sr = sc_r[b_idx]
    ok = (
        sig.anchor_valid[:, None]
        & (sig.cum_press_fresh[:, :t_len] >= min_pf)
        & (sig.press_fresh[:, :t_len] if req_cur_p else True)
        & (sig.temp_fresh[:, :t_len] if req_cur_t else True)
        & np.isfinite(phi)
        & np.isfinite(tr)
        & np.isfinite(mp)
        & np.isfinite(sp)
        & (sp > 0.0)
    )
    if not np.any(ok):
        return out
    z_p = np.where(ok, (tr - mp) / np.where(ok, sp, 1.0), np.nan)
    ok_r = ok & np.isfinite(rt) & np.isfinite(mr) & np.isfinite(sr) & (sr > 0.0)
    z_r = np.where(ok_r, (rt - mr) / np.where(ok_r, sr, 1.0), 0.0)
    out[ok] = np.where(ok_r[ok], (1.0 - w_r) * z_p[ok] + w_r * z_r[ok], z_p[ok])
    return out


def apply_h2_pprog_alignment(
    sig: MachineV5Signals,
    h2_fit: FittedH2State,
    base_score_mat: np.ndarray,
    base_valid_mat: np.ndarray,
    cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply strictly causal dual time+pressure-progress alignment within H2 window.

    Falls back to H0 score wherever pressure/temp is not currently fresh or out of support.
    """
    out_sc = base_score_mat.copy()
    stats = {"comparable_points": 0, "comparable_cycles": 0, "fallback_points": 0}
    if not h2_fit.applicable or len(sig.cycle_idx) == 0:
        stats["fallback_points"] = int(np.sum(base_valid_mat))
        return out_sc, base_valid_mat.copy(), stats

    h2_cfg = cfg["h2_pprog_timing"]
    min_pf = int(h2_cfg["min_press_fresh_for_align"])
    req_cur_p = bool(h2_cfg.get("require_current_fresh_press", True))
    req_cur_t = bool(h2_cfg.get("require_current_fresh_temp", True))
    w_r = float(h2_cfg["rate_weight"])
    override_ratio = max(1.0, float(h2_cfg["strong_override_ratio"]))
    h2_len = min(base_score_mat.shape[1], h2_fit.h2_len, int(h2_cfg["p4a_max_tau_s"]) + 1)

    z_dual = _compute_h2_z_dual(
        sig, h2_fit.bin_edges, h2_fit.mu_pprog, h2_fit.scale_pprog,
        h2_fit.mu_rate, h2_fit.scale_rate,
        min_pf=min_pf, req_cur_p=req_cur_p, req_cur_t=req_cur_t, w_r=w_r, t_len=h2_len,
    )
    z_aligned = h2_fit.h0_center + ((z_dual - h2_fit.dual_center) / h2_fit.dual_scale) * h2_fit.h0_scale
    b_sub = base_score_mat[:, :h2_len]
    v_sub = base_valid_mat[:, :h2_len]
    comp = v_sub & np.isfinite(z_aligned) & np.isfinite(b_sub)
    stats["comparable_points"] = int(np.sum(comp))
    stats["comparable_cycles"] = int(np.sum(np.any(comp, axis=1)))
    stats["fallback_points"] = int(np.sum(v_sub & (~comp)))
    if np.any(comp):
        b_v = b_sub[comp]
        z_v = z_aligned[comp]
        out_sub = out_sc[:, :h2_len]
        out_sub[comp] = np.maximum(np.minimum(b_v, z_v), b_v / override_ratio)
    return out_sc, base_valid_mat.copy(), stats


def fit_h3_full_cycle(
    fit_sig: MachineV5Signals,
    h0_fit_sc_mat: np.ndarray,
    h0_fit_val_mat: np.ndarray,
    cfg: Mapping[str, Any],
) -> FittedH3State:
    """Fit all enabled H3 stage branches strictly on fit normal cycles."""
    _, late_lo, late_hi = validate_v5_timing_config(cfg)
    h3_cfg = cfg["h3_full_cycle"]
    enabled = [str(b) for b in h3_cfg["enabled_branches"]]
    min_fit_n = int(h3_cfg["min_branch_fit_n"])
    u_len = int(h3_cfg["unload_post_end_s"]) + 1
    bw = float(h3_cfg["pprog_bin_width"])
    min_bin = int(h3_cfg["min_bin_cycles"])
    late_min_cnt = int(h3_cfg["late_ref_min_count"])
    req_ct = bool(h3_cfg.get("require_current_fresh_temp", True))
    req_cp = bool(h3_cfg.get("require_current_fresh_press", True))
    mad_f = float(cfg["calibration"]["mad_scale_factor"])
    upper_q = float(cfg["calibration"]["scale_upper_quantile"])
    s_floor = float(h3_cfg["scale_floor"])
    p_floor = float(h3_cfg["press_scale_floor_bar"])
    d_floor = float(h3_cfg["dur_scale_floor_s"])
    sl_floor = float(h3_cfg["slope_scale_floor"])

    h0_max = _h0_matrix_max(h0_fit_sc_mat, h0_fit_val_mat)
    h0_c, h0_s, h0_n = _robust_center_scale(h0_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)

    n_bins = max(1, int(round(1.0 / bw)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    branches: dict[str, FittedH3Branch] = {}

    def _fit_1d_abs_dev(bid: str, arr: np.ndarray, floor: float) -> FittedH3Branch:
        fin = arr[np.isfinite(arr)]
        if fin.size < min_fit_n:
            return FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, f"fit_n={fin.size}<{min_fit_n}", int(fin.size), float("nan"), float("nan"))
        ref_med = float(np.median(fin))
        dev = np.abs(fin - ref_med)
        c, s, cnt = _robust_center_scale(dev, upper_q=upper_q, mad_factor=mad_f, scale_floor=floor)
        return FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], True, "ok", cnt, c, s, {"ref_med": ref_med})

    for bid in enabled:
        if bid == "h3_p2b_press_dev":
            branches[bid] = _fit_1d_abs_dev(bid, fit_sig.p2b_hold_press_bar, p_floor)
        elif bid == "h3_p3a_dur_dev":
            branches[bid] = _fit_1d_abs_dev(bid, fit_sig.p3a_dur_s, d_floor)
        elif bid == "h3_p3b_press_dev":
            branches[bid] = _fit_1d_abs_dev(bid, fit_sig.p3b_hold_press_bar, p_floor)
        elif bid == "h3_p4a_late_time":
            seg = fit_sig.temp_rise[:, late_lo : late_hi + 1]
            tf_ok = fit_sig.temp_fresh[:, late_lo : late_hi + 1] if req_ct else np.ones_like(seg, dtype=bool)
            span = seg.shape[1]
            mu_t = np.full(span, np.nan, dtype=np.float64)
            sc_t = np.full(span, np.nan, dtype=np.float64)
            for j in range(span):
                col = seg[fit_sig.anchor_valid & tf_ok[:, j], j]
                col = col[np.isfinite(col)]
                if col.size >= late_min_cnt:
                    mu_t[j], sc_t[j], _ = _robust_center_scale(col, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
            if not np.any(np.isfinite(mu_t)):
                branches[bid] = FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, "no_late_time_support", 0, float("nan"), float("nan"))
            else:
                z = np.where(tf_ok, (seg - mu_t[None, :]) / sc_t[None, :], np.nan)
                z_max = _h0_matrix_max(z, np.isfinite(z))
                c, s, cnt = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
                ok = cnt >= min_fit_n
                branches[bid] = FittedH3Branch(
                    bid, H3_BRANCH_STAGE_MAP[bid], ok, "ok" if ok else f"fit_n={cnt}<{min_fit_n}", cnt, c, s,
                    {"mu_t": mu_t, "sc_t": sc_t, "late_lo": late_lo, "late_hi": late_hi, "req_ct": req_ct},
                )
        elif bid == "h3_p4a_late_pprog":
            phi = fit_sig.press_progress[:, late_lo : late_hi + 1]
            tr = fit_sig.temp_rise[:, late_lo : late_hi + 1]
            tf_ok = fit_sig.temp_fresh[:, late_lo : late_hi + 1] if req_ct else np.ones_like(tr, dtype=bool)
            pf_ok = fit_sig.press_fresh[:, late_lo : late_hi + 1] if req_cp else (fit_sig.cum_press_fresh[:, late_lo : late_hi + 1] >= 1)
            ok_m = fit_sig.anchor_valid[:, None] & tf_ok & pf_ok & np.isfinite(phi) & np.isfinite(tr)
            b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
            mu_b = np.full(n_bins, np.nan, dtype=np.float64)
            sc_b = np.full(n_bins, np.nan, dtype=np.float64)
            for b in range(n_bins):
                mb = ok_m & (b_idx == b)
                if int(np.sum(np.any(mb, axis=1))) >= min_bin:
                    mu_b[b], sc_b[b], _ = _robust_center_scale(tr[mb], upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
            if not np.any(np.isfinite(mu_b)):
                branches[bid] = FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, "no_late_pprog_support", 0, float("nan"), float("nan"))
            else:
                z = np.where(ok_m & np.isfinite(mu_b[b_idx]), (tr - mu_b[b_idx]) / np.where(np.isfinite(sc_b[b_idx]), sc_b[b_idx], 1.0), np.nan)
                z_max = _h0_matrix_max(z, np.isfinite(z))
                c, s, cnt = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
                ok = cnt >= min_fit_n
                branches[bid] = FittedH3Branch(
                    bid, H3_BRANCH_STAGE_MAP[bid], ok, "ok" if ok else f"fit_n={cnt}<{min_fit_n}", cnt, c, s,
                    {"edges": edges, "mu_b": mu_b, "sc_b": sc_b, "late_lo": late_lo, "late_hi": late_hi, "req_ct": req_ct, "req_cp": req_cp},
                )
        elif bid == "h3_unload_temp_resid":
            det_m = fit_sig.unload_detected
            seg = fit_sig.unload_temp_rise
            tf_ok = fit_sig.unload_temp_fresh if req_ct else np.ones_like(seg, dtype=bool)
            mu_u = np.full(u_len, np.nan, dtype=np.float64)
            sc_u = np.full(u_len, np.nan, dtype=np.float64)
            for j in range(u_len):
                col = seg[det_m & tf_ok[:, j], j]
                col = col[np.isfinite(col)]
                if col.size >= late_min_cnt:
                    mu_u[j], sc_u[j], _ = _robust_center_scale(col, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
            if not np.any(np.isfinite(mu_u)):
                branches[bid] = FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, "no_unload_temp_support", 0, float("nan"), float("nan"))
            else:
                z = np.where(det_m[:, None] & tf_ok, (seg - mu_u[None, :]) / sc_u[None, :], np.nan)
                z_max = _h0_matrix_max(z, np.isfinite(z))
                c, s, cnt = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
                ok = cnt >= min_fit_n
                branches[bid] = FittedH3Branch(
                    bid, H3_BRANCH_STAGE_MAP[bid], ok, "ok" if ok else f"fit_n={cnt}<{min_fit_n}", cnt, c, s,
                    {"mu_u": mu_u, "sc_u": sc_u, "req_ct": req_ct},
                )
        elif bid == "h3_unload_press_resid":
            det_m = fit_sig.unload_detected
            seg = fit_sig.unload_press_bar
            pf_ok = fit_sig.unload_press_fresh if req_cp else np.ones_like(seg, dtype=bool)
            mu_u = np.full(u_len, np.nan, dtype=np.float64)
            sc_u = np.full(u_len, np.nan, dtype=np.float64)
            for j in range(u_len):
                col = seg[det_m & pf_ok[:, j], j]
                col = col[np.isfinite(col)]
                if col.size >= late_min_cnt:
                    med_j = float(np.median(col))
                    _, s_j, _ = _robust_center_scale(np.abs(col - med_j), upper_q=upper_q, mad_factor=mad_f, scale_floor=p_floor)
                    mu_u[j] = med_j
                    sc_u[j] = s_j
            if not np.any(np.isfinite(mu_u)):
                branches[bid] = FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, "no_unload_press_support", 0, float("nan"), float("nan"))
            else:
                z = np.where(det_m[:, None] & pf_ok, np.abs(seg - mu_u[None, :]) / sc_u[None, :], np.nan)
                z_max = _h0_matrix_max(z, np.isfinite(z))
                c, s, cnt = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
                ok = cnt >= min_fit_n
                branches[bid] = FittedH3Branch(
                    bid, H3_BRANCH_STAGE_MAP[bid], ok, "ok" if ok else f"fit_n={cnt}<{min_fit_n}", cnt, c, s,
                    {"mu_u": mu_u, "sc_u": sc_u, "req_cp": req_cp},
                )
        elif bid == "h3_tp_resp_slope":
            phi = fit_sig.press_progress
            slp = fit_sig.tp_resp_slope
            tf_ok = fit_sig.temp_fresh if req_ct else np.ones_like(slp, dtype=bool)
            pf_ok = fit_sig.press_fresh if req_cp else np.ones_like(slp, dtype=bool)
            ok_m = fit_sig.anchor_valid[:, None] & tf_ok & pf_ok & np.isfinite(phi) & np.isfinite(slp)
            b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
            mu_b = np.full(n_bins, np.nan, dtype=np.float64)
            sc_b = np.full(n_bins, np.nan, dtype=np.float64)
            for b in range(n_bins):
                mb = ok_m & (b_idx == b)
                if int(np.sum(np.any(mb, axis=1))) >= min_bin:
                    mu_b[b], sc_b[b], _ = _robust_center_scale(slp[mb], upper_q=upper_q, mad_factor=mad_f, scale_floor=sl_floor)
            if not np.any(np.isfinite(mu_b)):
                branches[bid] = FittedH3Branch(bid, H3_BRANCH_STAGE_MAP[bid], False, "no_tp_slope_bin_support", 0, float("nan"), float("nan"))
            else:
                z = np.where(ok_m & np.isfinite(mu_b[b_idx]), (slp - mu_b[b_idx]) / np.where(np.isfinite(sc_b[b_idx]), sc_b[b_idx], 1.0), np.nan)
                z_max = _h0_matrix_max(z, np.isfinite(z))
                c, s, cnt = _robust_center_scale(z_max, upper_q=upper_q, mad_factor=mad_f, scale_floor=s_floor)
                ok = cnt >= min_fit_n
                branches[bid] = FittedH3Branch(
                    bid, H3_BRANCH_STAGE_MAP[bid], ok, "ok" if ok else f"fit_n={cnt}<{min_fit_n}", cnt, c, s,
                    {"edges": edges, "mu_b": mu_b, "sc_b": sc_b, "req_ct": req_ct, "req_cp": req_cp},
                )
    return FittedH3State(branches=branches, h0_center=h0_c, h0_scale=h0_s, h0_fit_n=h0_n)


def score_h3_branches(
    sig: MachineV5Signals,
    h3_fit: FittedH3State,
) -> dict[str, dict[str, np.ndarray]]:
    """Score every H3 branch identically across all cycles (normal and leak alike)."""
    n = len(sig.cycle_idx)
    out: dict[str, dict[str, np.ndarray]] = {}
    for bid, br in h3_fit.branches.items():
        if not br.applicable or n == 0:
            out[bid] = {
                "score": np.full((n, 1), np.nan, dtype=np.float64),
                "ev_time": np.full((n, 1), np.nan, dtype=np.float64),
                "rel_t0": np.full((n, 1), np.nan, dtype=np.float64),
            }
            continue
        if bid in ("h3_p2b_press_dev", "h3_p3a_dur_dev", "h3_p3b_press_dev"):
            if bid == "h3_p2b_press_dev":
                raw = sig.p2b_hold_press_bar
                conf = sig.p2b_confirm_abs_s
            elif bid == "h3_p3a_dur_dev":
                raw = sig.p3a_dur_s
                conf = sig.p3a_confirm_abs_s
            else:
                raw = sig.p3b_hold_press_bar
                conf = sig.p3b_confirm_abs_s
            ref_med = float(br.params["ref_med"])
            ok = np.isfinite(raw) & np.isfinite(conf)
            z = np.where(ok, (np.abs(raw - ref_med) - br.center) / br.scale, np.nan)
            rel = np.where(ok & np.isfinite(sig.anchor_sec), conf - sig.anchor_sec, np.nan)
            out[bid] = {
                "score": z[:, None],
                "ev_time": np.where(ok, conf, np.nan)[:, None],
                "rel_t0": rel[:, None],
            }
        elif bid == "h3_p4a_late_time":
            lo = int(br.params["late_lo"])
            hi = int(br.params["late_hi"])
            req_ct = bool(br.params.get("req_ct", True))
            mu_t = br.params["mu_t"]
            sc_t = br.params["sc_t"]
            seg = sig.temp_rise[:, lo : hi + 1]
            tf_ok = sig.temp_fresh[:, lo : hi + 1] if req_ct else np.ones_like(seg, dtype=bool)
            raw_z = (seg - mu_t[None, :]) / sc_t[None, :]
            ok = sig.anchor_valid[:, None] & tf_ok & np.isfinite(raw_z)
            z = np.where(ok, (raw_z - br.center) / br.scale, np.nan)
            taus = np.arange(lo, hi + 1, dtype=np.float64)[None, :]
            out[bid] = {
                "score": z,
                "ev_time": np.where(ok, sig.anchor_sec[:, None] + taus, np.nan),
                "rel_t0": np.where(ok, taus, np.nan),
            }
        elif bid == "h3_p4a_late_pprog":
            lo = int(br.params["late_lo"])
            hi = int(br.params["late_hi"])
            req_ct = bool(br.params.get("req_ct", True))
            req_cp = bool(br.params.get("req_cp", True))
            edges = br.params["edges"]
            mu_b = br.params["mu_b"]
            sc_b = br.params["sc_b"]
            n_bins = len(mu_b)
            phi = sig.press_progress[:, lo : hi + 1]
            tr = sig.temp_rise[:, lo : hi + 1]
            tf_ok = sig.temp_fresh[:, lo : hi + 1] if req_ct else np.ones_like(tr, dtype=bool)
            pf_ok = sig.press_fresh[:, lo : hi + 1] if req_cp else (sig.cum_press_fresh[:, lo : hi + 1] >= 1)
            b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
            ok = (
                sig.anchor_valid[:, None] & tf_ok & pf_ok & np.isfinite(phi) & np.isfinite(tr)
                & np.isfinite(mu_b[b_idx]) & np.isfinite(sc_b[b_idx]) & (sc_b[b_idx] > 0.0)
            )
            raw_z = np.where(ok, (tr - mu_b[b_idx]) / np.where(ok, sc_b[b_idx], 1.0), np.nan)
            z = np.where(ok, (raw_z - br.center) / br.scale, np.nan)
            taus = np.arange(lo, hi + 1, dtype=np.float64)[None, :]
            out[bid] = {
                "score": z,
                "ev_time": np.where(ok, sig.anchor_sec[:, None] + taus, np.nan),
                "rel_t0": np.where(ok, taus, np.nan),
            }
        elif bid in ("h3_unload_temp_resid", "h3_unload_press_resid"):
            mu_u = br.params["mu_u"]
            sc_u = br.params["sc_u"]
            u_len = len(mu_u)
            if bid == "h3_unload_temp_resid":
                req_ct = bool(br.params.get("req_ct", True))
                seg = sig.unload_temp_rise[:, :u_len]
                fr_ok = sig.unload_temp_fresh[:, :u_len] if req_ct else np.ones_like(seg, dtype=bool)
                raw_z = (seg - mu_u[None, :]) / sc_u[None, :]
            else:
                req_cp = bool(br.params.get("req_cp", True))
                seg = sig.unload_press_bar[:, :u_len]
                fr_ok = sig.unload_press_fresh[:, :u_len] if req_cp else np.ones_like(seg, dtype=bool)
                raw_z = np.abs(seg - mu_u[None, :]) / sc_u[None, :]
            ok = sig.unload_detected[:, None] & fr_ok & np.isfinite(raw_z)
            z = np.where(ok, (raw_z - br.center) / br.scale, np.nan)
            u_off = np.arange(u_len, dtype=np.float64)[None, :]
            ev_t = np.where(ok, sig.unload_abs_s[:, None] + u_off, np.nan)
            rel_t = np.where(ok & np.isfinite(sig.anchor_sec[:, None]), ev_t - sig.anchor_sec[:, None], np.nan)
            out[bid] = {"score": z, "ev_time": ev_t, "rel_t0": rel_t}
        elif bid == "h3_tp_resp_slope":
            req_ct = bool(br.params.get("req_ct", True))
            req_cp = bool(br.params.get("req_cp", True))
            edges = br.params["edges"]
            mu_b = br.params["mu_b"]
            sc_b = br.params["sc_b"]
            n_bins = len(mu_b)
            phi = sig.press_progress
            slp = sig.tp_resp_slope
            tf_ok = sig.temp_fresh if req_ct else np.ones_like(slp, dtype=bool)
            pf_ok = sig.press_fresh if req_cp else np.ones_like(slp, dtype=bool)
            b_idx = np.clip(np.digitize(np.where(np.isfinite(phi), phi, 0.0), edges) - 1, 0, n_bins - 1)
            ok = (
                sig.anchor_valid[:, None] & tf_ok & pf_ok & np.isfinite(phi) & np.isfinite(slp)
                & np.isfinite(mu_b[b_idx]) & np.isfinite(sc_b[b_idx]) & (sc_b[b_idx] > 0.0)
            )
            raw_z = np.where(ok, (slp - mu_b[b_idx]) / np.where(ok, sc_b[b_idx], 1.0), np.nan)
            z = np.where(ok, (raw_z - br.center) / br.scale, np.nan)
            taus = np.arange(slp.shape[1], dtype=np.float64)[None, :]
            out[bid] = {
                "score": z,
                "ev_time": np.where(ok, sig.anchor_sec[:, None] + taus, np.nan),
                "rel_t0": np.where(ok, taus, np.nan),
            }
    return out


# ---------------------------------------------------------------------------
# Joint Whole-Cycle Calibration & Exact Real G1_local_T2 Rolling Replay
# ---------------------------------------------------------------------------


@dataclass
class ArmDecisionTable:
    """Frozen label-free per-cycle decisions for one (machine, arm, mode)."""

    machine: str
    anon_machine_key: str
    arm_id: str
    mode: str  # "frozen_diag" | "recal_replay"
    cycle_idx: np.ndarray
    start_sec: np.ndarray
    day: np.ndarray
    early_scorable: np.ndarray
    h3_scorable: np.ndarray
    scorable: np.ndarray
    scorable_status: np.ndarray
    alarm: np.ndarray
    max_score: np.ndarray
    threshold: np.ndarray
    trigger_score: np.ndarray
    trigger_margin: np.ndarray
    raw_evidence_time_s: np.ndarray
    first_alarm_ev_time_s: np.ndarray
    first_alarm_arr_time_s: np.ndarray
    first_alarm_rel_t0_s: np.ndarray
    first_alarm_stage: np.ndarray
    first_alarm_branch: np.ndarray
    in_orig_window: np.ndarray
    orig_window_independent_hit: np.ndarray
    h3_backfill_wait_applied: np.ndarray
    active_h3_branch_count: int
    h3_actually_enabled: bool
    cal_n_scorable: int
    cal_rank_sufficient: bool
    meta: dict[str, Any] = field(default_factory=dict)


def _resolve_cycle_first_crossing(
    early_sc: np.ndarray,
    early_val: np.ndarray,
    early_br: np.ndarray,
    early_ev: np.ndarray,
    thresholds: np.ndarray,
    *,
    h3_scores: Mapping[str, dict[str, np.ndarray]] | None,
    active_h3_ids: Sequence[str],
    h3_thresholds: np.ndarray | None,
    h3_only_if_no_early_alarm: bool = False,
    anchor_sec: np.ndarray | None = None,
    start_sec: np.ndarray | None = None,
    orig_max_tau_s: int = 30,
    arrival_delay_s: float = 0.0,
) -> tuple[np.ndarray, ...]:
    """Resolve earliest strict crossing across active branches & times.

    When ``h3_only_if_no_early_alarm`` is True (deferred post-window backfill),
    an H3 alarm cannot be backdated earlier than the end-of-early-window review
    time ``review_time_s = anchor_sec + orig_max_tau_s``.
    Also returns ``orig_window_independent_hit`` separate from joint first alarm.
    """
    n, t_len = early_sc.shape
    early_scorable = np.any(early_val & np.isfinite(early_sc), axis=1)
    h3_scorable = np.zeros(n, dtype=bool)
    max_score = np.full(n, np.nan, dtype=np.float64)
    alarm = np.zeros(n, dtype=bool)
    trig_score = np.full(n, np.nan, dtype=np.float64)
    trig_margin = np.full(n, np.nan, dtype=np.float64)
    raw_ev_out = np.full(n, np.nan, dtype=np.float64)
    first_emit = np.full(n, np.nan, dtype=np.float64)
    first_arr = np.full(n, np.nan, dtype=np.float64)
    first_rel = np.full(n, np.nan, dtype=np.float64)
    first_stage = np.full(n, "none", dtype=object)
    first_branch = np.full(n, "none", dtype=object)
    in_orig = np.zeros(n, dtype=bool)
    orig_indep_hit = np.zeros(n, dtype=bool)
    backfill_wait = np.zeros(n, dtype=bool)

    if np.any(early_scorable):
        masked = np.where(early_val & np.isfinite(early_sc), early_sc, -np.inf)
        max_score[early_scorable] = np.max(masked[early_scorable], axis=1)

    if h3_scores is not None and active_h3_ids:
        for bid in active_h3_ids:
            mat = h3_scores[bid]["score"]
            fin_r = np.any(np.isfinite(mat), axis=1)
            h3_scorable |= fin_r
            if np.any(fin_r):
                rm = np.max(np.where(np.isfinite(mat), mat, -np.inf), axis=1)
                cur = np.where(np.isfinite(max_score), max_score, -np.inf)
                upd = fin_r & (rm > cur)
                max_score[upd] = rm[upd]

    eff_scorable = early_scorable | h3_scorable
    for i in range(n):
        thr_e = float(thresholds[i])
        thr_h = float(h3_thresholds[i]) if h3_thresholds is not None else thr_e
        best_key: tuple[float, str] | None = None
        best_info: tuple[float, float, float, float, float, str, str, bool, bool] | None = None

        if math.isfinite(thr_e):
            for tau in range(t_len):
                if early_val[i, tau] and math.isfinite(early_sc[i, tau]) and float(early_sc[i, tau]) > thr_e:
                    ev_t = float(early_ev[i, tau]) if math.isfinite(early_ev[i, tau]) else float(tau)
                    br = str(early_br[i, tau])
                    is_w = tau <= orig_max_tau_s
                    if is_w:
                        orig_indep_hit[i] = True
                    key = (ev_t, br)
                    if best_key is None or key < best_key:
                        best_key = key
                        s_v = float(early_sc[i, tau])
                        best_info = (s_v, s_v - thr_e, ev_t, ev_t, float(tau), "P4A", br, is_w, False)
                    break

        if (
            h3_scores is not None
            and active_h3_ids
            and math.isfinite(thr_h)
            and (not h3_only_if_no_early_alarm or best_info is None)
        ):
            review_t = float("nan")
            if h3_only_if_no_early_alarm:
                if anchor_sec is not None and math.isfinite(float(anchor_sec[i])):
                    review_t = float(anchor_sec[i]) + float(orig_max_tau_s)
                else:
                    fin_e = early_ev[i][early_val[i] & np.isfinite(early_ev[i])]
                    if fin_e.size > 0:
                        review_t = float(np.max(fin_e))
                    elif start_sec is not None:
                        review_t = float(start_sec[i])

            for bid in active_h3_ids:
                sc_row = h3_scores[bid]["score"][i]
                ev_row = h3_scores[bid]["ev_time"][i]
                rel_row = h3_scores[bid]["rel_t0"][i]
                hits = np.flatnonzero(np.isfinite(sc_row) & (sc_row > thr_h) & np.isfinite(ev_row))
                if hits.size:
                    j0 = int(hits[np.argmin(ev_row[hits])])
                    raw_ev_t = float(ev_row[j0])
                    if h3_only_if_no_early_alarm and math.isfinite(review_t):
                        emit_t = max(raw_ev_t, review_t)
                        waited = bool(emit_t > raw_ev_t + 1e-9)
                    else:
                        emit_t = raw_ev_t
                        waited = False
                    key = (emit_t, bid)
                    if best_key is None or key < best_key:
                        best_key = key
                        s_v = float(sc_row[j0])
                        if waited and anchor_sec is not None and math.isfinite(float(anchor_sec[i])):
                            rel_v = emit_t - float(anchor_sec[i])
                        else:
                            rel_v = float(rel_row[j0]) if math.isfinite(rel_row[j0]) else float("nan")
                        stg_v = H3_BRANCH_STAGE_MAP.get(bid, "H3")
                        best_info = (s_v, s_v - thr_h, raw_ev_t, emit_t, rel_v, stg_v, bid, False, waited)

        if best_info is not None:
            alarm[i] = True
            (
                trig_score[i],
                trig_margin[i],
                raw_ev_out[i],
                first_emit[i],
                first_rel[i],
                first_stage[i],
                first_branch[i],
                in_orig[i],
                backfill_wait[i],
            ) = best_info
            first_arr[i] = first_emit[i] + float(arrival_delay_s)

    return (
        early_scorable, h3_scorable, eff_scorable, max_score, alarm,
        trig_score, trig_margin, raw_ev_out, first_emit, first_arr,
        first_rel, first_stage, first_branch, in_orig, orig_indep_hit,
        backfill_wait,
    )


def _run_g1_t2_rolling_thresholds(
    cal_cycle_max: np.ndarray,
    eval_cycle_max: np.ndarray,
    eval_scorable: np.ndarray,
    *,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
    rolling_w: int = 200,
    upper_quantile: float = 0.95,
    quantile_method: str = "linear",
    fit_cycle_max: np.ndarray | None = None,
    fit_days: np.ndarray | None = None,
    cal_days: np.ndarray | None = None,
    eval_days: np.ndarray | None = None,
    eval_cycle_idx: np.ndarray | None = None,
    eval_start_sec: np.ndarray | None = None,
    config_id: str = "D_temp_pc3_joint",
    res_floor: float = 0.05,
    state_key: str = "ANON_V5",
    transfer_cfg: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, bool]:
    """Run exact V4 G1_local_T2 rolling policy: ``max(H0, Q + (Q - M))``.

    Delegates directly to ``V4ReferencePolicy`` (models/reference_v4.py) so queue
    seeding (``cal_only`` for ``D_*`` models), score-before-update ordering, and
    alarm/unscorable quarantine match verified_v4 bit-for-bit.
    """
    n = len(eval_cycle_max)
    cal_arr = np.asarray(cal_cycle_max, dtype=np.float64)
    cal_fin_mask = np.isfinite(cal_arr)
    cal_fin = cal_arr[cal_fin_mask]
    n_cal = int(cal_fin.size)

    if fit_cycle_max is not None:
        fit_arr = np.asarray(fit_cycle_max, dtype=np.float64)
        fit_fin_mask = np.isfinite(fit_arr)
        fit_fin = fit_arr[fit_fin_mask]
        f_days = (
            np.asarray(fit_days, dtype=np.int64)[fit_fin_mask]
            if fit_days is not None
            else np.zeros(fit_fin.size, dtype=np.int64)
        )
    else:
        fit_fin = np.empty(0, dtype=np.float64)
        f_days = np.empty(0, dtype=np.int64)

    c_days = (
        np.asarray(cal_days, dtype=np.int64)[cal_fin_mask]
        if cal_days is not None
        else np.full(cal_fin.size, 3, dtype=np.int64)
    )
    e_days = np.asarray(eval_days, dtype=np.int64) if eval_days is not None else np.full(n, 6, dtype=np.int64)
    e_cids = np.asarray(eval_cycle_idx, dtype=np.int64) if eval_cycle_idx is not None else np.arange(n, dtype=np.int64)
    e_starts = np.asarray(eval_start_sec, dtype=np.float64) if eval_start_sec is not None else np.arange(n, dtype=np.float64)

    policy = make_reference_policy_v4(transfer_cfg)
    spec = ReferenceSpecV4(
        policy_id="G1_local_T2",
        family="G1_T2",
        alpha=float(alpha),
        min_cal_rank_n=int(min_cal_rank_n),
        rolling_window_w=int(rolling_w),
        local_fit_complete_days=3,
        params={
            "upper_quantile": float(upper_quantile),
            "quantile_method": str(quantile_method),
            "resolution_min_floor": float(res_floor),
            "h_init_history_mode": "auto",
            "quarantine_alarms": True,
            "quarantine_unscorable": True,
            "quarantine_suspected_switch": True,
        },
        description="V4 G1_local_T2 exact rolling max(H0, Q + (Q - M))",
    )
    t_hist = TargetHistorySeedV3(
        fit_scores=fit_fin,
        cal_scores=cal_fin,
        fit_days=f_days,
        cal_days=c_days,
        fit_resolution_floor=estimate_measurement_resolution(fit_fin, min_floor=res_floor) if fit_fin.size else float(res_floor),
    )
    state = policy.init_target_state(
        str(state_key),
        str(config_id),
        spec,
        prior=None,
        target_history=t_hist,
        scenario="H",
    )
    out = np.full(n, np.nan, dtype=np.float64)
    init_ready = bool(state.ready and state.local_ready)
    if not init_ready:
        return out, n_cal, False

    for i in range(n):
        dec_i = policy.get_decision(state)
        thr_i = float(dec_i.threshold)
        ready_i = bool(dec_i.ready and math.isfinite(thr_i))
        out[i] = thr_i if ready_i else float("nan")
        score_i = float(eval_cycle_max[i])
        qual_ok_i = bool(eval_scorable[i] and math.isfinite(score_i))
        eff_sc_i = bool(ready_i and qual_ok_i)
        alarm_i = bool(eff_sc_i and score_i > thr_i)
        state, _ = policy.update_after_cycle(
            state,
            cycle_idx=int(e_cids[i]),
            day=int(e_days[i]),
            start_sec=float(e_starts[i]),
            cycle_score=score_i,
            scorable=eff_sc_i,
            alarm=alarm_i,
            quality_valid=qual_ok_i,
            suspected_switch=False,
        )
    return out, n_cal, True


def _joint_max_array(
    early_sc: np.ndarray,
    early_val: np.ndarray,
    h3_scores: Mapping[str, dict[str, np.ndarray]] | None,
    active_h3_ids: Sequence[str],
) -> np.ndarray:
    out = _h0_matrix_max(early_sc, early_val)
    if h3_scores is not None and active_h3_ids:
        for bid in active_h3_ids:
            mat = h3_scores[bid]["score"]
            fin_r = np.any(np.isfinite(mat), axis=1)
            if np.any(fin_r):
                rm = np.max(np.where(np.isfinite(mat), mat, -np.inf), axis=1)
                cur = np.where(np.isfinite(out), out, -np.inf)
                out[fin_r & (rm > cur)] = rm[fin_r & (rm > cur)]
    return out


# ---------------------------------------------------------------------------
# Post-Hoc Evaluation & Paired Comparisons (Labels Strictly Offline)
# ---------------------------------------------------------------------------


def _evaluate_arm_against_labels(
    dec: ArmDecisionTable,
    h0_dec: ArmDecisionTable,
    labels: LabelStoreV3,
    next_start_by_cycle: np.ndarray,
    cfg: Mapping[str, Any],
    *,
    mask: np.ndarray | None = None,
    eval_window_name: str = "FULL_ONBOARDING",
) -> dict[str, Any]:
    """Evaluate one frozen ArmDecisionTable strictly offline against LabelStoreV3."""
    idx_map = {int(c): i for i, c in enumerate(labels.cycle_idx.tolist())}
    lpos = np.array([idx_map[int(c)] for c in dec.cycle_idx.tolist()], dtype=np.int64)
    y = labels.y[lpos]
    ev_ids = labels.event_id[lpos]
    is_first = labels.is_first_tire[lpos]

    m = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    z_val = float(cfg["calibration"]["wilson_z"])
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])

    norm_m = m & (y == 0)
    pos_m = m & (y == 1)
    first_m = pos_m & is_first
    o_m = m & (y == -1)

    norm_total = int(np.sum(norm_m))
    norm_sc = int(np.sum(norm_m & dec.scorable))
    norm_unsc = norm_total - norm_sc
    fp = int(np.sum(norm_m & dec.scorable & dec.alarm))
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    ci_lo, ci_hi = wilson_ci(fp, norm_sc, z_val)

    h0_norm_sc = int(np.sum(norm_m & h0_dec.scorable))
    h0_fp = int(np.sum(norm_m & h0_dec.scorable & h0_dec.alarm))
    common_norm = norm_m & dec.scorable & h0_dec.scorable
    common_n = int(np.sum(common_norm))
    common_fp = int(np.sum(common_norm & dec.alarm))
    common_h0_fp = int(np.sum(common_norm & h0_dec.alarm))

    early_cov_n = int(np.sum(norm_m & dec.early_scorable))
    h3_cov_n = int(np.sum(norm_m & dec.h3_scorable))

    uniq_evs = np.unique(ev_ids[pos_m & (ev_ids > 0)])
    events = int(uniq_evs.size)
    events_hit = int(sum(bool(np.any(dec.alarm[pos_m & (ev_ids == e)])) for e in uniq_evs))

    first_tires = int(np.sum(first_m))
    first_any_alarm = int(np.sum(first_m & dec.alarm))
    orig_win_first_hit = int(np.sum(first_m & dec.orig_window_independent_hit))

    in_prod_new = 0
    post_cycle_timely = 0
    late_site = 0
    unknown_site_clk = 0
    off_before_next = 0
    off_late = 0
    off_no_next = 0
    no_alarm_first = 0
    gained_offline_ok = 0

    for i in np.flatnonzero(first_m):
        if not bool(dec.alarm[i]):
            no_alarm_first += 1
            continue
        t_res = classify_timing_opportunity(
            alarm=True,
            alarm_arrival_time_s=float(dec.first_alarm_arr_time_s[i]),
            completion_time_s=float("nan"),
            next_start_time_s=float(next_start_by_cycle[i]),
        )
        ss = t_res["site_status"]
        if ss == "timely_in_production" and not bool(dec.in_orig_window[i]):
            in_prod_new += 1
        elif ss == "timely_post_cycle_backfill":
            post_cycle_timely += 1
        elif ss == "late":
            late_site += 1
        elif ss in ("unknown_site_clock", "unknown_arrival_time"):
            unknown_site_clk += 1
        ops = t_res["offline_proxy_status"]
        if ops == "offline_before_next_start":
            off_before_next += 1
            if not bool(h0_dec.alarm[i]):
                gained_offline_ok += 1
        elif ops == "offline_late":
            off_late += 1
        elif ops == "no_next_cycle":
            off_no_next += 1

    lost_orig: list[str] = []
    gained_first: list[str] = []
    time_deltas_s: list[float] = []
    delayed_hits: list[str] = []
    paired_nonfinite_n = 0
    for i in np.flatnonzero(first_m):
        ev_tok = f"{dec.machine}_E{int(ev_ids[i])}"
        h0_ind = bool(h0_dec.orig_window_independent_hit[i])
        c_ind = bool(dec.orig_window_independent_hit[i])
        if h0_ind and not c_ind:
            lost_orig.append(ev_tok)
        if bool(dec.alarm[i]) and not bool(h0_dec.alarm[i]):
            gained_first.append(ev_tok)
        if bool(h0_dec.alarm[i]) and bool(dec.alarm[i]):
            dt = float(h0_dec.first_alarm_arr_time_s[i]) - float(dec.first_alarm_arr_time_s[i])
            if math.isfinite(dt):
                time_deltas_s.append(dt)
                if dt < -1e-9:
                    delayed_hits.append(ev_tok)
            else:
                paired_nonfinite_n += 1

    fp_removed_scorable = int(np.sum(norm_m & h0_dec.scorable & h0_dec.alarm & dec.scorable & (~dec.alarm)))
    fp_removed_to_unsc = int(np.sum(norm_m & h0_dec.scorable & h0_dec.alarm & (~dec.scorable)))
    fp_removed = fp_removed_scorable + fp_removed_to_unsc
    fp_added = int(np.sum(norm_m & dec.scorable & dec.alarm & (~h0_dec.alarm)))
    became_insuff = int(np.sum(m & h0_dec.scorable & (~dec.scorable)))

    return {
        "machine": dec.machine,
        "anon_machine_key": dec.anon_machine_key,
        "arm_id": dec.arm_id,
        "mode": dec.mode,
        "eval_window": eval_window_name,
        "eval_cycles": int(np.sum(m)),
        "orig_win_first_hit": orig_win_first_hit,
        "first_any_alarm": first_any_alarm,
        "first_tires": first_tires,
        "in_prod_new_verified_hit": in_prod_new,
        "post_cycle_timely_verified_hit": post_cycle_timely,
        "site_late_hit": late_site,
        "site_clock_unknown_hit": unknown_site_clk,
        "offline_before_next_start_hit": off_before_next,
        "offline_late_hit": off_late,
        "offline_no_next_cycle_hit": off_no_next,
        "gained_offline_ok_first_count": gained_offline_ok,
        "no_alarm_first_hit": no_alarm_first,
        "events_hit": events_hit,
        "events": events,
        "fp": fp,
        "norm_scorable": norm_sc,
        "norm_unscorable": norm_unsc,
        "norm_total": norm_total,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_lo_per_1000": round(1000.0 * ci_lo, 4) if math.isfinite(ci_lo) else float("nan"),
        "fp_ci_hi_per_1000": round(1000.0 * ci_hi, 4) if math.isfinite(ci_hi) else float("nan"),
        "meets_5per1000_cap": bool(norm_sc > 0 and math.isfinite(fp_rate) and fp_rate <= target_fp),
        "fp_delta_vs_h0": fp - h0_fp,
        "fp_removed_vs_h0": fp_removed,
        "fp_removed_scorable_vs_h0": fp_removed_scorable,
        "fp_removed_to_unscorable_vs_h0": fp_removed_to_unsc,
        "fp_added_vs_h0": fp_added,
        "scorable_delta_vs_h0": norm_sc - h0_norm_sc,
        "became_insufficient_vs_h0": became_insuff,
        "early_coverage_ratio": round(early_cov_n / float(max(1, norm_total)), 6),
        "h3_late_coverage_ratio": round(h3_cov_n / float(max(1, norm_total)), 6),
        "active_h3_branch_count": int(dec.active_h3_branch_count),
        "h3_actually_enabled": bool(dec.h3_actually_enabled),
        "common_norm_n": common_n,
        "common_fp": common_fp,
        "common_h0_fp": common_h0_fp,
        "o_total": int(np.sum(o_m)),
        "o_hit": int(np.sum(o_m & dec.alarm)),
        "lost_orig_first_count": len(lost_orig),
        "lost_orig_first_ids": ",".join(lost_orig),
        "gained_first_count": len(gained_first),
        "gained_first_ids": ",".join(gained_first),
        "delayed_hit_count": len(delayed_hits),
        "delayed_hit_ids": ",".join(delayed_hits),
        "paired_first_hit_n": len(time_deltas_s),
        "paired_nonfinite_count": paired_nonfinite_n,
        "median_earlier_vs_h0_s": round(float(np.median(time_deltas_s)), 3) if time_deltas_s else float("nan"),
        "worst_regression_vs_h0_s": round(float(np.min(time_deltas_s)), 3) if time_deltas_s else float("nan"),
        "cal_n_scorable": int(dec.cal_n_scorable),
        "cal_rank_sufficient": bool(dec.cal_rank_sufficient),
        "_raw_time_deltas_s": time_deltas_s,
    }


def _pool_arm_rows(
    rows: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    *,
    baseline_parity_ok: bool = True,
) -> dict[str, Any]:
    """Pool machine rows with exact pooled paired-delta median and strict eligibility gates."""
    z_val = float(cfg["calibration"]["wilson_z"])
    target_fp = float(cfg["calibration"]["target_fp_per_1000"])
    first = rows[0]
    mode = str(first["mode"])
    fp = sum(int(r["fp"]) for r in rows)
    norm_sc = sum(int(r["norm_scorable"]) for r in rows)
    norm_tot = sum(int(r["norm_total"]) for r in rows)
    norm_unsc = sum(int(r["norm_unscorable"]) for r in rows)
    fp_rate = (1000.0 * fp / float(norm_sc)) if norm_sc > 0 else float("nan")
    ci_lo, ci_hi = wilson_ci(fp, norm_sc, z_val)

    all_deltas: list[float] = []
    for r in rows:
        for d in r.get("_raw_time_deltas_s", ()):
            fv = _finite_float(d)
            if math.isfinite(fv):
                all_deltas.append(fv)

    every_cap = all(bool(r["meets_5per1000_cap"]) for r in rows)
    all_cal_ok = all(bool(r["cal_rank_sufficient"]) for r in rows)
    no_mc_fp_inc = all(int(r["fp_delta_vs_h0"]) <= 0 for r in rows)
    no_mc_cov_drop = all(int(r["scorable_delta_vs_h0"]) >= 0 for r in rows)
    no_became_insuff = all(int(r["became_insufficient_vs_h0"]) == 0 for r in rows)
    every_common_ok = all(int(r["common_fp"]) <= int(r["common_h0_fp"]) for r in rows)
    lost_orig_n = sum(int(r["lost_orig_first_count"]) for r in rows)
    delayed_n = sum(int(r["delayed_hit_count"]) for r in rows)
    paired_nf = sum(int(r["paired_nonfinite_count"]) for r in rows)
    gained_ok = sum(int(r["gained_offline_ok_first_count"]) for r in rows)
    fp_rem_sc = sum(int(r["fp_removed_scorable_vs_h0"]) for r in rows)
    fp_rem_unsc = sum(int(r["fp_removed_to_unscorable_vs_h0"]) for r in rows)
    fp_delta = sum(int(r["fp_delta_vs_h0"]) for r in rows)
    has_real_gain = bool(gained_ok > 0 or (fp_rem_sc > 0 and fp_delta < 0))

    reasons: list[str] = []
    if mode != "recal_replay":
        reasons.append("mode_not_recal_replay")
    if not baseline_parity_ok:
        reasons.append("h0_baseline_parity_failed")
    if not all_cal_ok:
        reasons.append("cal_rank_insufficient")
    if not every_cap:
        reasons.append("machine_exceeds_5per1000")
    if not no_mc_fp_inc:
        reasons.append("machine_fp_increased")
    if not no_mc_cov_drop:
        reasons.append("machine_coverage_dropped")
    if not no_became_insuff:
        reasons.append("became_insufficient_nonzero")
    if not every_common_ok:
        reasons.append("machine_common_fp_regressed")
    if lost_orig_n > 0:
        reasons.append("lost_orig_first_hit")
    if delayed_n > 0:
        reasons.append("delayed_first_hit")
    if paired_nf > 0:
        reasons.append("paired_timestamp_nonfinite")
    if not has_real_gain:
        reasons.append("no_verified_gain")

    eligible = len(reasons) == 0
    return {
        "machine": "POOLED_DEV",
        "anon_machine_key": "POOLED_DEV",
        "arm_id": str(first["arm_id"]),
        "mode": mode,
        "eval_window": str(first["eval_window"]),
        "eval_cycles": sum(int(r["eval_cycles"]) for r in rows),
        "orig_win_first_hit": sum(int(r["orig_win_first_hit"]) for r in rows),
        "first_any_alarm": sum(int(r["first_any_alarm"]) for r in rows),
        "first_tires": sum(int(r["first_tires"]) for r in rows),
        "in_prod_new_verified_hit": sum(int(r["in_prod_new_verified_hit"]) for r in rows),
        "post_cycle_timely_verified_hit": sum(int(r["post_cycle_timely_verified_hit"]) for r in rows),
        "site_late_hit": sum(int(r["site_late_hit"]) for r in rows),
        "site_clock_unknown_hit": sum(int(r["site_clock_unknown_hit"]) for r in rows),
        "offline_before_next_start_hit": sum(int(r["offline_before_next_start_hit"]) for r in rows),
        "offline_late_hit": sum(int(r["offline_late_hit"]) for r in rows),
        "offline_no_next_cycle_hit": sum(int(r["offline_no_next_cycle_hit"]) for r in rows),
        "gained_offline_ok_first_count": gained_ok,
        "no_alarm_first_hit": sum(int(r["no_alarm_first_hit"]) for r in rows),
        "events_hit": sum(int(r["events_hit"]) for r in rows),
        "events": sum(int(r["events"]) for r in rows),
        "fp": fp,
        "norm_scorable": norm_sc,
        "norm_unscorable": norm_unsc,
        "norm_total": norm_tot,
        "fp_per_1000": round(fp_rate, 4) if math.isfinite(fp_rate) else float("nan"),
        "fp_ci_lo_per_1000": round(1000.0 * ci_lo, 4) if math.isfinite(ci_lo) else float("nan"),
        "fp_ci_hi_per_1000": round(1000.0 * ci_hi, 4) if math.isfinite(ci_hi) else float("nan"),
        "meets_5per1000_cap": bool(every_cap and math.isfinite(fp_rate) and fp_rate <= target_fp),
        "fp_delta_vs_h0": fp_delta,
        "fp_removed_vs_h0": fp_rem_sc + fp_rem_unsc,
        "fp_removed_scorable_vs_h0": fp_rem_sc,
        "fp_removed_to_unscorable_vs_h0": fp_rem_unsc,
        "fp_added_vs_h0": sum(int(r["fp_added_vs_h0"]) for r in rows),
        "scorable_delta_vs_h0": sum(int(r["scorable_delta_vs_h0"]) for r in rows),
        "became_insufficient_vs_h0": sum(int(r["became_insufficient_vs_h0"]) for r in rows),
        "early_coverage_ratio": round(sum(float(r["early_coverage_ratio"]) * int(r["norm_total"]) for r in rows) / float(max(1, norm_tot)), 6),
        "h3_late_coverage_ratio": round(sum(float(r["h3_late_coverage_ratio"]) * int(r["norm_total"]) for r in rows) / float(max(1, norm_tot)), 6),
        "active_h3_branch_count": min(int(r["active_h3_branch_count"]) for r in rows),
        "h3_actually_enabled": any(bool(r["h3_actually_enabled"]) for r in rows),
        "common_norm_n": sum(int(r["common_norm_n"]) for r in rows),
        "common_fp": sum(int(r["common_fp"]) for r in rows),
        "common_h0_fp": sum(int(r["common_h0_fp"]) for r in rows),
        "o_total": sum(int(r["o_total"]) for r in rows),
        "o_hit": sum(int(r["o_hit"]) for r in rows),
        "lost_orig_first_count": lost_orig_n,
        "lost_orig_first_ids": ";".join(str(r["lost_orig_first_ids"]) for r in rows if r["lost_orig_first_ids"]),
        "gained_first_count": sum(int(r["gained_first_count"]) for r in rows),
        "gained_first_ids": ";".join(str(r["gained_first_ids"]) for r in rows if r["gained_first_ids"]),
        "delayed_hit_count": delayed_n,
        "delayed_hit_ids": ";".join(str(r["delayed_hit_ids"]) for r in rows if r["delayed_hit_ids"]),
        "paired_first_hit_n": len(all_deltas),
        "paired_nonfinite_count": paired_nf,
        "median_earlier_vs_h0_s": round(float(np.median(all_deltas)), 3) if all_deltas else float("nan"),
        "worst_regression_vs_h0_s": round(float(np.min(all_deltas)), 3) if all_deltas else float("nan"),
        "cal_n_scorable": min(int(r["cal_n_scorable"]) for r in rows),
        "cal_rank_sufficient": all_cal_ok,
        "replace_candidate_eligible": eligible,
        "eligibility_block_reasons": ";".join(reasons),
        "production_enable_allowed": False,
    }


def _strip_private_keys(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def _first_zero_reason(counts: Sequence[tuple[str, int]]) -> str:
    for name, val in counts:
        if int(val) == 0:
            return name
    return "none_nonzero"


# ---------------------------------------------------------------------------
# End-to-End Pipeline Runner
# ---------------------------------------------------------------------------


def _run_machine_v5(
    mc: str,
    fold_id: int,
    tel: MachineTelemetry,
    frozen_eval_df: pd.DataFrame,
    core_cfg: Mapping[str, Any],
    transfer_cfg: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Run all V5-H arms for one authorized dev machine strictly label-blind."""
    orig_max_tau, _, _ = validate_v5_timing_config(cfg)
    seed = int(cfg["seed"])
    anon_key = f"F{fold_id}_TGT"
    fit_end = int(cfg["splits"]["fit_end_day"])
    cal_end = int(cfg["splits"]["cal_end_day"])
    eval_start = int(cfg["splits"]["eval_start_day"])
    alpha = float(cfg["calibration"]["alpha"])
    min_cal_n = int(cfg["calibration"]["min_cal_rank_n"])
    rolling_w = int(cfg["calibration"]["rolling_window_w"])
    upper_q = float(cfg["calibration"]["scale_upper_quantile"])
    q_method = str(cfg["calibration"].get("quantile_method", "linear"))
    res_floor = float(cfg["calibration"]["resolution_min_floor"])
    arr_delay = float(cfg["timing"]["arrival_delay_s"])
    eps_fresh = float(core_cfg["stages"]["value_change_eps"])
    weekly_windows = cfg["splits"]["weekly_windows"]
    base_config_id = str(cfg["baseline"]["config_id"])
    tp_max_tau = int(cfg["tp_funnel_diag"]["p4a_max_tau_s"])

    blind_tel, labels = split_telemetry_and_labels_v3(tel, anon_key, core_cfg)
    fit_m = blind_tel.days < fit_end
    cal_m = (blind_tel.days >= fit_end) & (blind_tel.days < cal_end)
    eval_m = blind_tel.days >= eval_start

    fref = fit_transfer_reference_v3(blind_tel, fit_m, core_cfg, state_key=anon_key)
    h_fit_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=fit_m, split_role="fit", fold_id=fold_id, include_observations=False)
    )
    h_cal_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=cal_m, split_role="cal", fold_id=fold_id, include_observations=False)
    )
    h_eval_in = upgrade_transfer_input_v3_to_v4(
        build_transfer_input_v3(blind_tel, fref, core_cfg, state_key=anon_key, cycle_mask=eval_m, split_role="eval", fold_id=fold_id, include_observations=False)
    )

    fpca_raw = FPCAR20FallbackScorerV3(core_cfg)
    fpca_cfg = next(c for c in fpca_raw.list_configs() if c.config_id == base_config_id)
    fpca_fit = fpca_raw.fit(_rt_lightweight_input(h_fit_in), fpca_cfg, seed=seed)
    h0_fit_df = fpca_raw.score(_rt_lightweight_input(h_fit_in), fpca_fit)
    h0_cal_df = fpca_raw.score(_rt_lightweight_input(h_cal_in), fpca_fit)
    h0_eval_df = fpca_raw.score(_rt_lightweight_input(h_eval_in), fpca_fit)

    policy_v4 = make_reference_policy_v4(transfer_cfg)
    spec_t2 = next(sp for sp in policy_v4.list_specs() if sp.policy_id == str(cfg["baseline"]["policy_id"]))

    fit_cids = h_fit_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    cal_cids = h_cal_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    ev_cids = h_eval_in.cycles["cycle_idx"].to_numpy(dtype=np.int64)
    fit_days = h_fit_in.cycles["day"].to_numpy(dtype=np.int64)
    cal_days = h_cal_in.cycles["day"].to_numpy(dtype=np.int64)
    ev_days = h_eval_in.cycles["day"].to_numpy(dtype=np.int64)
    ev_starts = h_eval_in.cycles["start_sec"].to_numpy(dtype=np.int64)
    ev_anch = h_eval_in.cycles["anchor_sec"].to_numpy(dtype=np.float64)

    fit_sc_mat, fit_val_mat, _, _, fit_drop = _score_df_to_matrices(
        h0_fit_df, fit_cids, h_fit_in.cycles["anchor_sec"].to_numpy(dtype=np.float64), max_tau=orig_max_tau,
    )
    cal_sc_mat, cal_val_mat, _, _, cal_drop = _score_df_to_matrices(
        h0_cal_df, cal_cids, h_cal_in.cycles["anchor_sec"].to_numpy(dtype=np.float64), max_tau=orig_max_tau,
    )
    ev_sc_mat, ev_val_mat, ev_br_mat, ev_ev_mat, ev_drop = _score_df_to_matrices(
        h0_eval_df, ev_cids, ev_anch, max_tau=orig_max_tau,
    )
    fit_h0_max = _h0_matrix_max(fit_sc_mat, fit_val_mat)
    cal_h0_max = _h0_matrix_max(cal_sc_mat, cal_val_mat)

    t_hist_h0 = TargetHistorySeedV3(
        fit_scores=fit_h0_max[np.isfinite(fit_h0_max)],
        cal_scores=cal_h0_max[np.isfinite(cal_h0_max)],
        fit_days=fit_days[np.isfinite(fit_h0_max)],
        cal_days=cal_days[np.isfinite(cal_h0_max)],
        fit_resolution_floor=estimate_measurement_resolution(fit_h0_max, min_floor=res_floor),
    )
    rep_h0 = run_reference_replay_v4(
        _rt_lightweight_input(h_eval_in), fpca_raw, fpca_cfg, policy_v4, spec_t2,
        target_history=t_hist_h0, scenario="H", fit_result=fpca_fit, seed=seed,
    )
    h0_thr_arr = rep_h0.decisions.thresholds.copy()

    parity_rep_h0 = _compute_parity(
        frozen_eval_df,
        rep_h0.decisions.cycle_idx,
        rep_h0.decisions.start_sec,
        rep_h0.decisions.alarm,
        rep_h0.decisions.scorable,
        h0_thr_arr,
        machine=mc,
        label="rep_h0_vs_frozen",
        dropped_score_rows_n=fit_drop + cal_drop + ev_drop,
    )

    # Extract causal V5 signal tensors (label-free).
    fit_sig = extract_v5_signals(blind_tel, h_fit_in.cycles, cfg, eps_fresh=eps_fresh)
    cal_sig = extract_v5_signals(blind_tel, h_cal_in.cycles, cfg, eps_fresh=eps_fresh)
    eval_sig = extract_v5_signals(blind_tel, h_eval_in.cycles, cfg, eps_fresh=eps_fresh)

    # Fit H1, H2, H3 strictly on fit split.
    h1_fit = fit_h1_pre_recovery(fit_sig, cfg, t_len=orig_max_tau + 1)
    h2_fit = fit_h2_pprog_timing(fit_sig, fit_sc_mat, fit_val_mat, cfg)
    h3_fit = fit_h3_full_cycle(fit_sig, fit_sc_mat, fit_val_mat, cfg)

    # H1, H2, H12 transformations (H12 keeps raw H0 mat as single override ref!).
    h1_fit_sc, h1_fit_val, _ = apply_h1_conflict_gate(fit_sig, h1_fit, fit_sc_mat, fit_val_mat, cfg)
    h1_cal_sc, h1_cal_val, _ = apply_h1_conflict_gate(cal_sig, h1_fit, cal_sc_mat, cal_val_mat, cfg)
    h1_ev_sc, h1_ev_val, h1_ev_stats = apply_h1_conflict_gate(eval_sig, h1_fit, ev_sc_mat, ev_val_mat, cfg)

    h2_fit_sc, h2_fit_val, _ = apply_h2_pprog_alignment(fit_sig, h2_fit, fit_sc_mat, fit_val_mat, cfg)
    h2_cal_sc, h2_cal_val, _ = apply_h2_pprog_alignment(cal_sig, h2_fit, cal_sc_mat, cal_val_mat, cfg)
    h2_ev_sc, h2_ev_val, h2_ev_stats = apply_h2_pprog_alignment(eval_sig, h2_fit, ev_sc_mat, ev_val_mat, cfg)

    h12_fit_sc, h12_fit_val, _ = apply_h1_conflict_gate(fit_sig, h1_fit, h2_fit_sc, h2_fit_val, cfg, override_ref_score_mat=fit_sc_mat)
    h12_cal_sc, h12_cal_val, _ = apply_h1_conflict_gate(cal_sig, h1_fit, h2_cal_sc, h2_cal_val, cfg, override_ref_score_mat=cal_sc_mat)
    h12_ev_sc, h12_ev_val, h12_ev_stats = apply_h1_conflict_gate(eval_sig, h1_fit, h2_ev_sc, h2_ev_val, cfg, override_ref_score_mat=ev_sc_mat)

    h3_fit_scores = score_h3_branches(fit_sig, h3_fit)
    h3_cal_scores = score_h3_branches(cal_sig, h3_fit)
    h3_ev_scores = score_h3_branches(eval_sig, h3_fit)

    active_h3_ids: list[str] = []
    h3_branch_diag_rows: list[dict[str, Any]] = []
    ev_idx_map = {int(c): i for i, c in enumerate(labels.cycle_idx.tolist())}
    ev_lpos = np.array([ev_idx_map[int(c)] for c in eval_sig.cycle_idx.tolist()], dtype=np.int64)
    ev_y = labels.y[ev_lpos]
    ev_fi = labels.is_first_tire[ev_lpos]
    ev_norm = ev_y == 0
    ev_pos = ev_y == 1

    for bid, br in h3_fit.branches.items():
        cal_mat = h3_cal_scores[bid]["score"]
        ev_mat = h3_ev_scores[bid]["score"]
        cal_bmax = _h0_matrix_max(cal_mat, np.isfinite(cal_mat))
        ev_bmax = _h0_matrix_max(ev_mat, np.isfinite(ev_mat))
        b_thr, b_cal_n, _, b_suff = calibrate_order_stat_threshold(cal_bmax, alpha, min_cal_n)
        use_in_joint = bool(br.applicable and b_suff and math.isfinite(b_thr))
        if use_in_joint:
            active_h3_ids.append(bid)

        ev_sc_b = np.isfinite(ev_bmax)
        b_fp: int | None = int(np.sum(ev_norm & ev_sc_b & (ev_bmax > b_thr))) if use_in_joint else None
        b_first_hit: int | None = int(np.sum(ev_pos & ev_fi & ev_sc_b & (ev_bmax > b_thr))) if use_in_joint else None
        b_pos_hit: int | None = int(np.sum(ev_pos & ev_sc_b & (ev_bmax > b_thr))) if use_in_joint else None
        h3_branch_diag_rows.append(
            {
                "machine": mc,
                "anon_machine_key": anon_key,
                "branch_id": bid,
                "stage": br.stage,
                "fit_applicable": bool(br.applicable),
                "fit_n": int(br.fit_n),
                "fit_reason": br.reason,
                "cal_scorable_n": int(b_cal_n),
                "cal_rank_sufficient": bool(b_suff),
                "cal_threshold_z": round(float(b_thr), 4) if math.isfinite(b_thr) else float("nan"),
                "active_in_joint_h3": use_in_joint,
                "eval_scorable_norm_n": int(np.sum(ev_norm & ev_sc_b)),
                "eval_norm_total": int(np.sum(ev_norm)),
                "eval_norm_q95_z": round(_safe_quantile(ev_bmax[ev_norm], 0.95), 4),
                "eval_norm_max_z": round(float(np.nanmax(ev_bmax[ev_norm])), 4) if np.any(ev_norm & ev_sc_b) else float("nan"),
                "eval_pos_max_z": round(float(np.nanmax(ev_bmax[ev_pos])), 4) if np.any(ev_pos & ev_sc_b) else float("nan"),
                "standalone_fp": b_fp,
                "standalone_first_hit": b_first_hit,
                "standalone_pos_hit": b_pos_hit,
            }
        )

    h0_c = h3_fit.h0_center
    h0_s = h3_fit.h0_scale if (math.isfinite(h3_fit.h0_scale) and h3_fit.h0_scale > 0.0) else 1.0

    def _std_h0(mat: np.ndarray) -> np.ndarray:
        return (mat - h0_c) / h0_s if math.isfinite(h0_c) else mat

    h3_only_cal_max = _joint_max_array(
        np.full_like(cal_sc_mat, np.nan), np.zeros_like(cal_val_mat), h3_cal_scores, active_h3_ids
    )
    h3_only_thr, h3_only_cal_n, _, h3_only_suff = calibrate_order_stat_threshold(h3_only_cal_max, alpha, min_cal_n)

    def _build_dec(
        arm_id: str,
        mode: str,
        e_sc: np.ndarray,
        e_val: np.ndarray,
        e_thr: np.ndarray,
        h3_sc: Mapping[str, dict[str, np.ndarray]] | None,
        h3_thr: np.ndarray | None,
        cal_n: int,
        cal_ok: bool,
        meta: dict[str, Any],
        *,
        h3_only_if_no_early_alarm: bool = False,
        act_h3_cnt: int = 0,
    ) -> ArmDecisionTable:
        (
            e_scorable, h3_scorable, scorable, max_sc, alarm,
            trig_sc, trig_mg, raw_ev, f_emit, f_arr, f_rel,
            f_stg, f_br, in_orig, orig_indep, bf_wait,
        ) = _resolve_cycle_first_crossing(
            e_sc, e_val, ev_br_mat, ev_ev_mat, e_thr,
            h3_scores=h3_sc,
            active_h3_ids=active_h3_ids if h3_sc is not None else (),
            h3_thresholds=h3_thr,
            h3_only_if_no_early_alarm=h3_only_if_no_early_alarm,
            anchor_sec=eval_sig.anchor_sec,
            start_sec=eval_sig.start_sec,
            orig_max_tau_s=orig_max_tau,
            arrival_delay_s=arr_delay,
        )
        sc_status = np.where(scorable, "scorable", "insufficient_info").astype(object)
        return ArmDecisionTable(
            machine=mc,
            anon_machine_key=anon_key,
            arm_id=arm_id,
            mode=mode,
            cycle_idx=eval_sig.cycle_idx.copy(),
            start_sec=eval_sig.start_sec.copy(),
            day=eval_sig.day.copy(),
            early_scorable=e_scorable,
            h3_scorable=h3_scorable,
            scorable=scorable,
            scorable_status=sc_status,
            alarm=alarm,
            max_score=max_sc,
            threshold=e_thr.copy(),
            trigger_score=trig_sc,
            trigger_margin=trig_mg,
            raw_evidence_time_s=raw_ev,
            first_alarm_ev_time_s=f_emit,
            first_alarm_arr_time_s=f_arr,
            first_alarm_rel_t0_s=f_rel,
            first_alarm_stage=f_stg,
            first_alarm_branch=f_br,
            in_orig_window=in_orig,
            orig_window_independent_hit=orig_indep,
            h3_backfill_wait_applied=bf_wait,
            active_h3_branch_count=int(act_h3_cnt),
            h3_actually_enabled=bool(act_h3_cnt > 0),
            cal_n_scorable=int(cal_n),
            cal_rank_sufficient=bool(cal_ok),
            meta=meta,
        )

    arm_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, Any]]] = [
        ("H0_orig", fit_sc_mat, fit_val_mat, cal_sc_mat, cal_val_mat, ev_sc_mat, ev_val_mat, False, {}),
        ("H1_pre_recovery", h1_fit_sc, h1_fit_val, h1_cal_sc, h1_cal_val, h1_ev_sc, h1_ev_val, False, {"h1": h1_ev_stats, "h1_applicable": h1_fit.applicable}),
        ("H2_pprog_timing", h2_fit_sc, h2_fit_val, h2_cal_sc, h2_cal_val, h2_ev_sc, h2_ev_val, False, {"h2": h2_ev_stats, "h2_applicable": h2_fit.applicable}),
        ("H3_full_cycle", fit_sc_mat, fit_val_mat, cal_sc_mat, cal_val_mat, ev_sc_mat, ev_val_mat, True, {"active_h3_branches": list(active_h3_ids)}),
        ("H12_pre_plus_pprog", h12_fit_sc, h12_fit_val, h12_cal_sc, h12_cal_val, h12_ev_sc, h12_ev_val, False, {"h12": h12_ev_stats, "h1_applicable": h1_fit.applicable, "h2_applicable": h2_fit.applicable}),
        ("H13_pre_plus_full", h1_fit_sc, h1_fit_val, h1_cal_sc, h1_cal_val, h1_ev_sc, h1_ev_val, True, {"h1": h1_ev_stats, "active_h3_branches": list(active_h3_ids)}),
        ("H23_pprog_plus_full", h2_fit_sc, h2_fit_val, h2_cal_sc, h2_cal_val, h2_ev_sc, h2_ev_val, True, {"h2": h2_ev_stats, "active_h3_branches": list(active_h3_ids)}),
        ("H123_all", h12_fit_sc, h12_fit_val, h12_cal_sc, h12_cal_val, h12_ev_sc, h12_ev_val, True, {"h12": h12_ev_stats, "active_h3_branches": list(active_h3_ids)}),
    ]

    decisions: dict[tuple[str, str], ArmDecisionTable] = {}
    h0_cal_n = int(np.sum(np.isfinite(cal_h0_max)))
    h0_cal_ok = h0_cal_n >= min_cal_n
    for arm_id, f_sc, f_val, c_sc, c_val, e_sc, e_val, use_h3, meta in arm_specs:
        act_cnt_diag = len(active_h3_ids) if (use_h3 and h3_only_suff and math.isfinite(h3_only_thr)) else 0
        h3_thr_diag = (
            np.full(len(eval_sig.cycle_idx), h3_only_thr, dtype=np.float64)
            if act_cnt_diag > 0
            else None
        )
        decisions[(arm_id, "frozen_diag")] = _build_dec(
            arm_id, "frozen_diag", e_sc, e_val, h0_thr_arr,
            h3_ev_scores if use_h3 else None, h3_thr_diag,
            h3_only_cal_n if use_h3 else h0_cal_n,
            h3_only_suff if use_h3 else h0_cal_ok,
            meta,
            h3_only_if_no_early_alarm=True,
            act_h3_cnt=act_cnt_diag,
        )

        if use_h3 and active_h3_ids:
            f_e_in = _std_h0(f_sc)
            c_e_in = _std_h0(c_sc)
            e_e_in = _std_h0(e_sc)
            fit_j = _joint_max_array(f_e_in, f_val, h3_fit_scores, active_h3_ids)
            cal_j = _joint_max_array(c_e_in, c_val, h3_cal_scores, active_h3_ids)
            ev_j = _joint_max_array(e_e_in, e_val, h3_ev_scores, active_h3_ids)
            thr_r, n_cal_r, ok_r = _run_g1_t2_rolling_thresholds(
                cal_j, ev_j, np.isfinite(ev_j),
                alpha=alpha, min_cal_rank_n=min_cal_n, rolling_w=rolling_w,
                upper_quantile=upper_q, quantile_method=q_method,
                fit_cycle_max=fit_j, fit_days=fit_days, cal_days=cal_days,
                eval_days=ev_days, eval_cycle_idx=ev_cids, eval_start_sec=ev_starts,
                config_id=base_config_id, res_floor=res_floor, state_key=anon_key,
                transfer_cfg=transfer_cfg,
            )
            decisions[(arm_id, "recal_replay")] = _build_dec(
                arm_id, "recal_replay", e_e_in, e_val, thr_r,
                h3_ev_scores, thr_r, n_cal_r, ok_r, meta,
                h3_only_if_no_early_alarm=False,
                act_h3_cnt=len(active_h3_ids),
            )
        else:
            fit_j = _h0_matrix_max(f_sc, f_val)
            cal_j = _h0_matrix_max(c_sc, c_val)
            ev_j = _h0_matrix_max(e_sc, e_val)
            thr_r, n_cal_r, ok_r = _run_g1_t2_rolling_thresholds(
                cal_j, ev_j, np.isfinite(ev_j),
                alpha=alpha, min_cal_rank_n=min_cal_n, rolling_w=rolling_w,
                upper_quantile=upper_q, quantile_method=q_method,
                fit_cycle_max=fit_j, fit_days=fit_days, cal_days=cal_days,
                eval_days=ev_days, eval_cycle_idx=ev_cids, eval_start_sec=ev_starts,
                config_id=base_config_id, res_floor=res_floor, state_key=anon_key,
                transfer_cfg=transfer_cfg,
            )
            decisions[(arm_id, "recal_replay")] = _build_dec(
                arm_id, "recal_replay", e_sc, e_val, thr_r,
                None, None, n_cal_r, ok_r, meta,
                h3_only_if_no_early_alarm=False,
                act_h3_cnt=0,
            )

    h0_ref = decisions[("H0_orig", "recal_replay")]
    h0_diag = decisions[("H0_orig", "frozen_diag")]
    parity_h0_recal = _compute_parity(
        frozen_eval_df,
        h0_ref.cycle_idx, h0_ref.start_sec, h0_ref.alarm, h0_ref.scorable, h0_ref.threshold,
        machine=mc, label="H0_orig_recal_replay_vs_frozen",
        dropped_score_rows_n=fit_drop + cal_drop + ev_drop,
    )
    parity_h0_diag = _compute_parity(
        frozen_eval_df,
        h0_diag.cycle_idx, h0_diag.start_sec, h0_diag.alarm, h0_diag.scorable, h0_diag.threshold,
        machine=mc, label="H0_orig_frozen_diag_vs_frozen",
        dropped_score_rows_n=fit_drop + cal_drop + ev_drop,
    )
    machine_parity_ok = bool(parity_rep_h0["passed"] and parity_h0_recal["passed"] and parity_h0_diag["passed"])

    # Post-hoc next-cycle start array (strictly for offline timing evaluation ONLY!).
    next_start_by_cycle = np.full(len(eval_sig.cycle_idx), np.nan, dtype=np.float64)
    full_c_to_pos = {int(c): k for k, c in enumerate(tel.cycle_idx.tolist())}
    for i, cid in enumerate(eval_sig.cycle_idx.tolist()):
        pos = full_c_to_pos[int(cid)]
        if pos + 1 < len(tel.starts):
            next_start_by_cycle[i] = float(tel.starts[pos + 1])

    # Coverage funnel separating cumulative refresh vs current-moment fresh refresh.
    n_ev = int(len(eval_sig.cycle_idx))
    raw_t_n = int(np.sum(eval_sig.has_raw_temp))
    raw_p_n = int(np.sum(eval_sig.has_raw_press))
    raw_v_n = int(np.sum(eval_sig.has_raw_valve))
    anch_n = int(np.sum(eval_sig.anchor_valid))
    tp_span = min(tp_max_tau + 1, eval_sig.temp_fresh.shape[1])
    ft_tp_n = int(np.sum(eval_sig.has_fresh_temp_tpwin))
    fp_tp_n = int(np.sum(eval_sig.has_fresh_press_tpwin))
    jtp_tp_n = int(np.sum(eval_sig.has_joint_fresh_tp_tpwin))
    jntp_tp_n = int(np.sum(eval_sig.has_joint_n_tp_tpwin))
    curr_ft_all = int(np.sum(np.any(eval_sig.temp_fresh[:, :tp_span], axis=1)))
    curr_fp_all = int(np.sum(np.any(eval_sig.press_fresh[:, :tp_span], axis=1)))
    cum_ft_h3 = int(np.sum(np.any(eval_sig.cum_temp_fresh >= 1, axis=1)))
    cum_fp_h3 = int(np.sum(np.any(eval_sig.cum_press_fresh >= 1, axis=1)))
    curr_ft_h3 = int(np.sum(np.any(eval_sig.temp_fresh, axis=1)))
    curr_fp_h3 = int(np.sum(np.any(eval_sig.press_fresh, axis=1)))
    h0_dec_ev = decisions[("H0_orig", "recal_replay")]
    h1_dec_ev = decisions[("H1_pre_recovery", "recal_replay")]
    h2_dec_ev = decisions[("H2_pprog_timing", "recal_replay")]
    h3_dec_ev = decisions[("H3_full_cycle", "recal_replay")]
    h0_fpca_ev = int(np.sum(np.any((ev_br_mat == "fpca_p4a") & ev_val_mat, axis=1)))
    h0_fb_ev = int(np.sum(np.any((ev_br_mat == "fallback_A_r20") & ev_val_mat, axis=1)))

    funnel_rows: list[dict[str, Any]] = [
        {
            "machine": mc, "mechanism": "H0_fpca_p4a", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": ft_tp_n, "fresh_press_n": fp_tp_n,
            "curr_fresh_temp_n": curr_ft_all, "curr_fresh_press_n": curr_fp_all,
            "joint_fresh_tp_n": jtp_tp_n, "computable_n": h0_fpca_ev,
            "cal_scorable_n": h0_dec_ev.cal_n_scorable, "cal_rank_sufficient": h0_dec_ev.cal_rank_sufficient,
            "actually_active_n": h0_fpca_ev,
            "first_zero_reason": _first_zero_reason([("raw_temp", raw_t_n), ("anchor_valid", anch_n), ("computable", h0_fpca_ev), ("cal_rank", int(h0_dec_ev.cal_rank_sufficient))]),
        },
        {
            "machine": mc, "mechanism": "H0_fallback_A_r20", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": ft_tp_n, "fresh_press_n": fp_tp_n,
            "curr_fresh_temp_n": curr_ft_all, "curr_fresh_press_n": curr_fp_all,
            "joint_fresh_tp_n": jtp_tp_n, "computable_n": h0_fb_ev,
            "cal_scorable_n": h0_dec_ev.cal_n_scorable, "cal_rank_sufficient": h0_dec_ev.cal_rank_sufficient,
            "actually_active_n": h0_fb_ev,
            "first_zero_reason": _first_zero_reason([("raw_temp", raw_t_n), ("anchor_valid", anch_n), ("computable", h0_fb_ev)]),
        },
        {
            "machine": mc, "mechanism": "H1_pre_recovery", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": int(np.sum(eval_sig.pre_fresh_n > 0)), "fresh_press_n": fp_tp_n,
            "curr_fresh_temp_n": int(np.sum(eval_sig.pre_fresh_n > 0)), "curr_fresh_press_n": curr_fp_all,
            "joint_fresh_tp_n": jtp_tp_n, "computable_n": int(h1_ev_stats["active_cycles"]),
            "cal_scorable_n": h1_dec_ev.cal_n_scorable, "cal_rank_sufficient": h1_dec_ev.cal_rank_sufficient,
            "actually_active_n": int(h1_ev_stats["conflict_cycles"]),
            "first_zero_reason": _first_zero_reason([("fit_applicable", int(h1_fit.applicable)), ("computable_pre_flag", int(h1_ev_stats["active_cycles"])), ("conflict_triggered", int(h1_ev_stats["conflict_cycles"]))]),
        },
        {
            "machine": mc, "mechanism": "H2_pprog_timing", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": ft_tp_n, "fresh_press_n": fp_tp_n,
            "curr_fresh_temp_n": curr_ft_all, "curr_fresh_press_n": curr_fp_all,
            "joint_fresh_tp_n": jtp_tp_n, "computable_n": int(h2_ev_stats["comparable_cycles"]),
            "cal_scorable_n": h2_dec_ev.cal_n_scorable, "cal_rank_sufficient": h2_dec_ev.cal_rank_sufficient,
            "actually_active_n": int(h2_ev_stats["comparable_cycles"]),
            "first_zero_reason": _first_zero_reason([("fit_applicable", int(h2_fit.applicable)), ("curr_fresh_press", curr_fp_all), ("comparable_cycles", int(h2_ev_stats["comparable_cycles"]))]),
        },
        {
            "machine": mc, "mechanism": "H3_full_cycle_joint", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": cum_ft_h3, "fresh_press_n": cum_fp_h3,
            "curr_fresh_temp_n": curr_ft_h3, "curr_fresh_press_n": curr_fp_h3,
            "joint_fresh_tp_n": int(np.sum(np.any(eval_sig.temp_fresh & eval_sig.press_fresh, axis=1))),
            "computable_n": int(np.sum(h3_dec_ev.h3_scorable)),
            "cal_scorable_n": h3_only_cal_n, "cal_rank_sufficient": bool(h3_only_suff),
            "actually_active_n": int(np.sum(h3_dec_ev.h3_scorable)) if active_h3_ids else 0,
            "first_zero_reason": _first_zero_reason([("active_h3_branches", len(active_h3_ids)), ("computable_h3", int(np.sum(h3_dec_ev.h3_scorable))), ("cal_rank_h3", int(h3_only_suff))]),
        },
        {
            "machine": mc, "mechanism": "V4_TP_link_diag", "eval_cycles": n_ev,
            "raw_temp_n": raw_t_n, "raw_press_n": raw_p_n, "raw_valve_n": raw_v_n,
            "anchor_valid_n": anch_n, "fresh_temp_n": ft_tp_n, "fresh_press_n": fp_tp_n,
            "curr_fresh_temp_n": curr_ft_all, "curr_fresh_press_n": curr_fp_all,
            "joint_fresh_tp_n": jtp_tp_n, "computable_n": jntp_tp_n,
            "cal_scorable_n": int(np.sum(cal_sig.has_joint_n_tp_tpwin)),
            "cal_rank_sufficient": bool(int(np.sum(cal_sig.has_joint_n_tp_tpwin)) >= min_cal_n),
            "actually_active_n": jntp_tp_n if int(np.sum(cal_sig.has_joint_n_tp_tpwin)) >= min_cal_n else 0,
            "first_zero_reason": _first_zero_reason([("raw_temp", raw_t_n), ("raw_press", raw_p_n), ("anchor_valid", anch_n), ("fresh_temp_tpwin", ft_tp_n), ("fresh_press_tpwin", fp_tp_n), ("joint_fresh_tp_tpwin", jtp_tp_n), ("joint_n_tp_tpwin", jntp_tp_n), ("cal_rank_tp", int(int(np.sum(cal_sig.has_joint_n_tp_tpwin)) >= min_cal_n))]),
        },
    ]

    metric_rows: list[dict[str, Any]] = []
    weekly_rows: list[dict[str, Any]] = []
    first_tire_rows: list[dict[str, Any]] = []
    case_change_rows: list[dict[str, Any]] = []
    became_insuff_rows: list[dict[str, Any]] = []

    ev_eids = labels.event_id[ev_lpos]
    ev_weeks = np.array([_week_label(int(d), weekly_windows) for d in eval_sig.day.tolist()], dtype=object)

    for arm_id in ARM_IDS_V5:
        for mode in ("frozen_diag", "recal_replay"):
            dec = decisions[(arm_id, mode)]
            metric_rows.append(_evaluate_arm_against_labels(dec, h0_ref, labels, next_start_by_cycle, cfg))
            for w in weekly_windows:
                w_name = str(w["name"])
                wm = ev_weeks == w_name
                if np.any(wm):
                    weekly_rows.append(
                        _strip_private_keys(_evaluate_arm_against_labels(dec, h0_ref, labels, next_start_by_cycle, cfg, mask=wm, eval_window_name=w_name))
                    )

            for i in np.flatnonzero((ev_y == 1) & ev_fi):
                t_res = classify_timing_opportunity(
                    alarm=bool(dec.alarm[i]),
                    alarm_arrival_time_s=float(dec.first_alarm_arr_time_s[i]),
                    completion_time_s=float("nan"),
                    next_start_time_s=float(next_start_by_cycle[i]),
                )
                first_tire_rows.append(
                    {
                        "machine": mc,
                        "anon_machine_key": anon_key,
                        "event_id_local": int(ev_eids[i]),
                        "cycle_idx": int(dec.cycle_idx[i]),
                        "start_sec": int(dec.start_sec[i]),
                        "eval_day": int(dec.day[i]),
                        "week_window": str(ev_weeks[i]),
                        "arm_id": arm_id,
                        "mode": mode,
                        "alarm": bool(dec.alarm[i]),
                        "in_orig_window": bool(dec.in_orig_window[i]),
                        "orig_window_independent_hit": bool(dec.orig_window_independent_hit[i]),
                        "h3_backfill_wait_applied": bool(dec.h3_backfill_wait_applied[i]),
                        "trigger_stage": str(dec.first_alarm_stage[i]),
                        "trigger_branch": str(dec.first_alarm_branch[i]),
                        "trigger_rel_t0_s": float(dec.first_alarm_rel_t0_s[i]),
                        "raw_evidence_time_s": float(dec.raw_evidence_time_s[i]),
                        "alarm_emit_time_s": float(dec.first_alarm_ev_time_s[i]),
                        "trigger_score": float(dec.trigger_score[i]),
                        "threshold": float(dec.threshold[i]),
                        "trigger_margin": float(dec.trigger_margin[i]),
                        "cycle_max_score": float(dec.max_score[i]),
                        "site_status": t_res["site_status"],
                        "offline_proxy_status": t_res["offline_proxy_status"],
                        "offline_proxy_margin_s": float(t_res["offline_proxy_margin_s"]),
                        "delta_vs_h0_s": (
                            float(h0_ref.first_alarm_arr_time_s[i]) - float(dec.first_alarm_arr_time_s[i])
                            if (bool(h0_ref.alarm[i]) and bool(dec.alarm[i]))
                            else float("nan")
                        ),
                    }
                )

            if arm_id == "H0_orig" and mode == "recal_replay":
                continue

            norm_m = ev_y == 0
            fp_rem_sc = norm_m & h0_ref.scorable & h0_ref.alarm & dec.scorable & (~dec.alarm)
            fp_rem_unsc = norm_m & h0_ref.scorable & h0_ref.alarm & (~dec.scorable)
            fp_add = norm_m & dec.scorable & dec.alarm & (~h0_ref.alarm)
            lost_f = (ev_y == 1) & ev_fi & h0_ref.orig_window_independent_hit & (~dec.orig_window_independent_hit)
            gain_f = (ev_y == 1) & ev_fi & dec.alarm & (~h0_ref.alarm)
            del_f = (
                (ev_y == 1) & ev_fi & h0_ref.alarm & dec.alarm
                & (dec.first_alarm_arr_time_s > h0_ref.first_alarm_arr_time_s + 1e-9)
            )
            for tag, cmask in (
                ("fp_removed_scorable", fp_rem_sc),
                ("fp_removed_to_unscorable", fp_rem_unsc),
                ("fp_added", fp_add),
                ("lost_orig_first", lost_f),
                ("gained_first", gain_f),
                ("delayed_first", del_f),
            ):
                for i in np.flatnonzero(cmask):
                    case_change_rows.append(
                        {
                            "machine": mc,
                            "anon_machine_key": anon_key,
                            "arm_id": arm_id,
                            "mode": mode,
                            "change_type": tag,
                            "cycle_idx": int(dec.cycle_idx[i]),
                            "start_sec": int(dec.start_sec[i]),
                            "eval_day": int(dec.day[i]),
                            "week_window": str(ev_weeks[i]),
                            "truth": "leak_first" if int(ev_y[i]) == 1 else "normal",
                            "h0_branch": str(h0_ref.first_alarm_branch[i]),
                            "h0_rel_t0_s": float(h0_ref.first_alarm_rel_t0_s[i]),
                            "cand_branch": str(dec.first_alarm_branch[i]),
                            "cand_rel_t0_s": float(dec.first_alarm_rel_t0_s[i]),
                            "cand_trigger_score": float(dec.trigger_score[i]),
                            "cand_threshold": float(dec.threshold[i]),
                            "cand_max_score": float(dec.max_score[i]),
                        }
                    )

            for i in np.flatnonzero(h0_ref.scorable & (~dec.scorable)):
                became_insuff_rows.append(
                    {
                        "machine": mc,
                        "anon_machine_key": anon_key,
                        "arm_id": arm_id,
                        "mode": mode,
                        "cycle_idx": int(dec.cycle_idx[i]),
                        "start_sec": int(dec.start_sec[i]),
                        "eval_day": int(dec.day[i]),
                        "truth": "leak" if int(ev_y[i]) == 1 else ("o_class" if int(ev_y[i]) == -1 else "normal"),
                        "h0_alarm": bool(h0_ref.alarm[i]),
                        "cand_status": str(dec.scorable_status[i]),
                    }
                )

    gaps_all = next_start_by_cycle - eval_sig.start_sec.astype(np.float64)
    fin_gaps = gaps_all[np.isfinite(gaps_all)]
    clock_info = {
        "machine": mc,
        "anon_machine_key": anon_key,
        "eval_cycles": n_ev,
        "b_p4b_stop_detected_n": int(np.sum(eval_sig.unload_detected)),
        "b_p4b_is_completion_signal": False,
        "site_completion_clock_available": False,
        "site_deadline_clock_available": False,
        "capsule_id_verified": False,
        "station_id_verified": False,
        "no_next_cycle_records": int(np.sum(~np.isfinite(next_start_by_cycle))),
        "inter_cycle_gap_p50_s": round(float(np.median(fin_gaps)), 1) if fin_gaps.size else float("nan"),
        "inter_cycle_gap_p05_s": round(float(np.quantile(fin_gaps, 0.05)), 1) if fin_gaps.size else float("nan"),
    }

    return {
        "parity_rep_h0": parity_rep_h0,
        "parity_h0_recal": parity_h0_recal,
        "parity_h0_diag": parity_h0_diag,
        "machine_parity_ok": machine_parity_ok,
        "metric_rows": metric_rows,
        "weekly_rows": weekly_rows,
        "funnel_rows": funnel_rows,
        "first_tire_rows": first_tire_rows,
        "case_change_rows": case_change_rows,
        "became_insuff_rows": became_insuff_rows,
        "h3_branch_diag_rows": h3_branch_diag_rows,
        "clock_info": clock_info,
        "h1_fit_applicable": bool(h1_fit.applicable),
        "h2_fit_applicable": bool(h2_fit.applicable),
        "active_h3_branches": list(active_h3_ids),
    }


def run_h_timely_v5(
    root: Path,
    cfg: Mapping[str, Any] | None = None,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete V5-H offline evaluation and write local anonymized deliverables."""
    use_cfg = load_v5_config() if cfg is None else dict(cfg)
    validate_v5_timing_config(use_cfg)
    machines = [str(m) for m in use_cfg["scope"]["dev_machines"]]
    assert_v5_scope_allowed(machines, use_cfg)

    verified_dir = root / str(use_cfg["verified_v4_dir"])
    core_cfg = _read_yaml(verified_dir / "configs/joint_core.yaml")
    transfer_cfg = _read_yaml(verified_dir / "configs/transfer_v4.yaml")
    out_dir = Path(output_dir) if output_dir is not None else (root / str(use_cfg["output_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading authorized dev machine telemetry: %s", ",".join(machines))
    telemetry_by_machine = {mc: load_machine_telemetry(mc, root, core_cfg) for mc in machines}

    LOGGER.info("Reconciling frozen verified_v4 H baseline parquets")
    frozen_eval_by_mc, baseline_recon = reconcile_frozen_v4_baseline(root, use_cfg, telemetry_by_machine)

    all_metrics_raw: list[dict[str, Any]] = []
    all_weekly: list[dict[str, Any]] = []
    all_funnel: list[dict[str, Any]] = []
    all_first_tires: list[dict[str, Any]] = []
    all_changes: list[dict[str, Any]] = []
    all_insuff: list[dict[str, Any]] = []
    all_h3_diag: list[dict[str, Any]] = []
    local_parity: list[dict[str, Any]] = []
    recal_parity: list[dict[str, Any]] = []
    diag_parity: list[dict[str, Any]] = []
    all_parity_ok = True
    clock_by_mc: dict[str, Any] = {}
    support_by_mc: dict[str, Any] = {}

    fold_map = {str(f["target_machine"]): int(f["fold_id"]) for f in transfer_cfg["f1_splits"]["outer_folds"]}
    for mc in machines:
        fid = fold_map[mc]
        LOGGER.info("Running V5-H arms for %s (fold %d)", mc, fid)
        res = _run_machine_v5(mc, fid, telemetry_by_machine[mc], frozen_eval_by_mc[mc], core_cfg, transfer_cfg, use_cfg)
        local_parity.append(res["parity_rep_h0"])
        recal_parity.append(res["parity_h0_recal"])
        diag_parity.append(res["parity_h0_diag"])
        all_parity_ok = bool(all_parity_ok and res["machine_parity_ok"])
        all_metrics_raw.extend(res["metric_rows"])
        all_weekly.extend(res["weekly_rows"])
        all_funnel.extend(res["funnel_rows"])
        all_first_tires.extend(res["first_tire_rows"])
        all_changes.extend(res["case_change_rows"])
        all_insuff.extend(res["became_insuff_rows"])
        all_h3_diag.extend(res["h3_branch_diag_rows"])
        clock_by_mc[mc] = res["clock_info"]
        support_by_mc[mc] = {
            "h1_fit_applicable": res["h1_fit_applicable"],
            "h2_fit_applicable": res["h2_fit_applicable"],
            "active_h3_branches": res["active_h3_branches"],
        }

    pooled_rows: list[dict[str, Any]] = []
    for arm_id in ARM_IDS_V5:
        for mode in ("frozen_diag", "recal_replay"):
            sub = [r for r in all_metrics_raw if r["arm_id"] == arm_id and r["mode"] == mode]
            if sub:
                pooled_rows.append(_pool_arm_rows(sub, use_cfg, baseline_parity_ok=all_parity_ok))

    metrics_df = pd.DataFrame([_strip_private_keys(r) for r in all_metrics_raw] + pooled_rows)
    weekly_df = pd.DataFrame(all_weekly)
    funnel_df = pd.DataFrame(all_funnel)
    first_df = pd.DataFrame(all_first_tires)
    changes_df = pd.DataFrame(all_changes)
    insuff_df = pd.DataFrame(all_insuff)
    h3_diag_df = pd.DataFrame(all_h3_diag)

    baseline_recon["local_h0_replay_parity"] = local_parity
    baseline_recon["h0_recal_replay_parity"] = recal_parity
    baseline_recon["h0_frozen_diag_parity"] = diag_parity
    baseline_recon["baseline_parity_all_passed"] = all_parity_ok

    metrics_df.to_csv(out_dir / "arm_machine_metrics.csv", index=False, encoding="utf-8")
    weekly_df.to_csv(out_dir / "arm_weekly_metrics.csv", index=False, encoding="utf-8")
    funnel_df.to_csv(out_dir / "channel_coverage_funnel.csv", index=False, encoding="utf-8")
    first_df.to_csv(out_dir / "event_first_tire_audit.csv", index=False, encoding="utf-8")
    changes_df.to_csv(out_dir / "case_changes.csv", index=False, encoding="utf-8")
    insuff_df.to_csv(out_dir / "became_insufficient_cases.csv", index=False, encoding="utf-8")
    h3_diag_df.to_csv(out_dir / "h3_stage_branch_diagnostics.csv", index=False, encoding="utf-8")
    (out_dir / "baseline_reconciliation.json").write_text(
        json.dumps(baseline_recon, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    clock_summary = {
        "has_site_completion_clock": False,
        "has_site_deadline_clock": False,
        "arrival_time_is_simulated": True,
        "arrival_delay_s": float(use_cfg["timing"]["arrival_delay_s"]),
        "capsule_id_verified": False,
        "station_id_verified": False,
        "production_enable_allowed": False,
        "by_machine": clock_by_mc,
    }
    (out_dir / "clock_audit_summary.json").write_text(
        json.dumps(clock_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    snap_cfg = {
        "git_head": _read_git_head(root),
        "config_hash": compute_config_hash_v4(dict(use_cfg)),
        "config": dict(use_cfg),
    }
    (out_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snap_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    eligible_arms = [
        f"{r['arm_id']}|{r['mode']}"
        for r in pooled_rows
        if bool(r.get("replace_candidate_eligible", False))
    ]
    summary = {
        "interface_version": str(use_cfg["interface_version"]),
        "git_head": snap_cfg["git_head"],
        "config_hash": snap_cfg["config_hash"],
        "frozen_v4_exact_match": bool(baseline_recon["verified_v4_exact_match"]),
        "baseline_parity_all_passed": all_parity_ok,
        "local_h0_replay_parity": local_parity,
        "h0_recal_replay_parity": recal_parity,
        "h0_frozen_diag_parity": diag_parity,
        "mechanism_support_by_machine": support_by_mc,
        "replace_candidate_eligible_arms": eligible_arms,
        "production_enable_allowed": False,
        "production_block_reason": "site_completion_and_deadline_clocks_unverified",
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    readme_lines = [
        "# V5-H Offline Replay Outputs",
        "",
        "Generated strictly from authorized dev machines (CU109, CU119, CU308) with CU410 sealed and CU412/CUG02 isolated.",
        "No raw business filenames or barcodes are stored in these files.",
        "Site completion/deadline clocks are unverified; `production_enable_allowed` is `False`.",
        "",
        "- `baseline_reconciliation.json`: frozen verified_v4 hash, key, count checks, and exact parity for rep_h0, H0_orig|recal_replay, and H0_orig|frozen_diag.",
        "- `arm_machine_metrics.csv`: per-machine and POOLED_DEV metrics for H0/H1/H2/H3 and combinations across `frozen_diag` and `recal_replay`.",
        "- `arm_weekly_metrics.csv`: paired weekly breakdown (W1-W4) per machine and arm.",
        "- `channel_coverage_funnel.csv`: channel, cumulative vs current-moment freshness, computability, calibration, and active funnel with first zero reason.",
        "- `event_first_tire_audit.csv`: trigger score, threshold, margin, stage, branch, raw evidence vs emit time, and timing classification for all 20 event first tires.",
        "- `case_changes.csv`: anonymized FP removed (scorable vs unscorable), FP added, lost/gained first hits, and delayed hits vs H0.",
        "- `became_insufficient_cases.csv`: cycles scorable under H0 that became insufficient_info in candidate arms.",
        "- `h3_stage_branch_diagnostics.csv`: per-machine standalone diagnostics for every H3 stage branch (NaN when inapplicable).",
        "- `clock_audit_summary.json`: aggregate clock verification status and offline inter-cycle gap percentiles.",
        "- `config_snapshot.yaml` and `summary.json`: config hash, git head, parity gate, and eligibility verdicts.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    return {
        "summary": summary,
        "metrics_df": metrics_df,
        "weekly_df": weekly_df,
        "funnel_df": funnel_df,
        "first_tire_df": first_df,
        "changes_df": changes_df,
        "insuff_df": insuff_df,
        "h3_diag_df": h3_diag_df,
        "output_dir": out_dir,
    }
