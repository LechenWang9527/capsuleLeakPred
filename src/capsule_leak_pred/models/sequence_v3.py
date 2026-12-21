"""Round 3 (v3) Group D cross-cycle stop-loss auxiliary model (W4).

Implements :class:`capsule_leak_pred.evaluation.transfer_v3.CrossCycleSequenceModelV3`
under strict label isolation, verified capsule/recipe identity gating, and causal
segment resets.

Design Contract
---------------
1. Strictly label-free: rejects any column from ``FORBIDDEN_INPUT_LABEL_COLS_V3``.
2. Reuses v2 one-sided CUSUM (``compute_onesided_cusum`` from ``features/residual_v2.py``)
   with frozen tolerance ``k = 0.5`` and compares full-segment CUSUM (``W4_cusum_k05``)
   against a previous-1-cycle control (``W4_prev1_ctrl``) on the same scale.
3. Resets accumulation on state_key change, bladder change, capsule ID change,
   recipe change, long stop / restart gap, non-consecutive cycle_idx, unscorable
   cycle gap, or unverified identity/process metadata.
4. When capsule or process identity cannot be verified, sets
   ``formal_claim_allowed=False`` and retains explicit audit evidence; formal W4
   conclusions are skipped unless verified metadata is present.
5. Auxiliary stop-loss only: never used to rank first-tire detection models.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.evaluation.transfer_v3 import (
    FORBIDDEN_INPUT_LABEL_COLS_V3,
    INTERFACE_VERSION_V3,
    OPTIONAL_SCORE_COLUMNS_V3,
    PER_TIME_SCORE_COLUMNS_V3,
    SEQUENCE_INPUT_COLUMNS_V3,
    SequenceFitResultV3,
    SequenceScoreResultV3,
    TransferInputV3,
)
from capsule_leak_pred.features.residual_v2 import compute_onesided_cusum
from capsule_leak_pred.models.stage_selection import calibrate_order_stat_threshold

LOGGER = logging.getLogger(__name__)

DEFAULT_ONBOARDING_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "onboarding_v3.yaml"

W4_SCORE_COLUMNS_V3: tuple[str, ...] = (
    "state_key",
    "cycle_idx",
    "start_sec",
    "day",
    "evidence_time_s",
    "z_cycle",
    "w4_cusum_k05",
    "w4_prev1_ctrl",
    "segment_id",
    "segment_pos",
    "identity_verified",
    "reset_reason",
    "scorable",
    "formal_claim_allowed",
    "exploratory_only",
)

DEFAULT_W4_CONFIG: dict[str, Any] = {
    "cusum_config_id": "W4_cusum_k05",
    "prev1_config_id": "W4_prev1_ctrl",
    "cusum_tolerance_k": 0.5,
    "scale_floor": 0.25,
    "iqr_to_sigma_divisor": 1.349,
    "min_fit_valid_n": 5,
    "long_stop_gap_s": 1800.0,
    "require_consecutive_cycle_idx": True,
    "require_verified_capsule": True,
    "require_verified_recipe": True,
    "min_verified_rate": 1.0,
    "prev1_mode": "onesided_lag1_cusum",
    "allow_unverified_exploratory_default": False,
    "calibration_alpha": 0.005,
    "min_cal_rank_n": 199,
    "unknown_tokens": ["", "UNKNOWN", "NA", "N/A", "NONE", "NULL", "NAN"],
}


def _merge_w4_config(cfg: Mapping[str, Any] | Path | str | None) -> dict[str, Any]:
    """Resolve W4 configuration from explicit mapping, YAML path, or default config file."""
    merged = dict(DEFAULT_W4_CONFIG)
    raw: Mapping[str, Any] = {}
    if cfg is None:
        if DEFAULT_ONBOARDING_CONFIG_PATH.exists():
            loaded = yaml.safe_load(DEFAULT_ONBOARDING_CONFIG_PATH.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, Mapping):
                raw = loaded
    elif isinstance(cfg, (Path, str)):
        loaded = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg}")
        raw = loaded
    elif isinstance(cfg, Mapping):
        raw = cfg
    else:
        raise TypeError(f"Unsupported cfg type for sequence_v3: {type(cfg).__name__}")

    section = raw.get("w4_sequence", raw)
    if isinstance(section, Mapping):
        for k, v in section.items():
            merged[str(k)] = v
    return merged


def _validate_sequence_df(df: pd.DataFrame, *, role: str) -> None:
    """Enforce strict SEQUENCE_INPUT_COLUMNS_V3 schema, label isolation, and time monotonicity."""
    forbidden = FORBIDDEN_INPUT_LABEL_COLS_V3.intersection(df.columns)
    if forbidden:
        raise ValueError(f"{role} must not contain label columns: {sorted(forbidden)}")
    missing = [c for c in SEQUENCE_INPUT_COLUMNS_V3 if c not in df.columns]
    if missing:
        raise ValueError(f"{role} missing required SEQUENCE_INPUT_COLUMNS_V3 columns: {missing}")
    if len(df) >= 1:
        starts = df["start_sec"].to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(starts)):
            raise ValueError(f"{role} contains non-finite start_sec")
    if len(df) > 1:
        keys = df["state_key"].astype(str).to_numpy(dtype=object)
        same_key = keys[1:] == keys[:-1]
        if np.any(same_key & (starts[1:] < starts[:-1])):
            raise ValueError(f"{role} contains non-monotonic start_sec within state_key")


def _clean_id_array(series: pd.Series) -> np.ndarray:
    """Normalize string identifiers safely without treating NaN/None as concrete IDs."""
    return np.array(
        ["" if pd.isna(v) else str(v).strip() for v in series.tolist()],
        dtype=object,
    )


def _compute_identity_masks(
    df: pd.DataFrame,
    unknown_tokens: frozenset[str],
    *,
    require_capsule: bool,
    require_recipe: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized IDs and per-row capsule, recipe, and joint verification masks."""
    cap_ids = _clean_id_array(df["capsule_id"])
    rec_ids = _clean_id_array(df["recipe_id"])
    cap_flag = df["capsule_id_verified"].to_numpy(dtype=bool)
    rec_flag = df["recipe_verified"].to_numpy(dtype=bool)

    cap_concrete = np.array([str(x).upper() not in unknown_tokens for x in cap_ids.tolist()], dtype=bool)
    rec_concrete = np.array([str(x).upper() not in unknown_tokens for x in rec_ids.tolist()], dtype=bool)

    cap_ok = cap_flag & cap_concrete
    rec_ok = rec_flag & rec_concrete
    joint_ok = (cap_ok if require_capsule else np.ones(len(df), dtype=bool)) & (
        rec_ok if require_recipe else np.ones(len(df), dtype=bool)
    )
    return cap_ids, rec_ids, cap_ok, rec_ok, joint_ok


def _empty_w4_scores_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state_key": pd.Series(dtype=object),
            "cycle_idx": pd.Series(dtype=np.int64),
            "start_sec": pd.Series(dtype=np.int64),
            "day": pd.Series(dtype=np.int64),
            "evidence_time_s": pd.Series(dtype=np.float64),
            "z_cycle": pd.Series(dtype=np.float64),
            "w4_cusum_k05": pd.Series(dtype=np.float64),
            "w4_prev1_ctrl": pd.Series(dtype=np.float64),
            "segment_id": pd.Series(dtype=np.int64),
            "segment_pos": pd.Series(dtype=np.int64),
            "identity_verified": pd.Series(dtype=bool),
            "reset_reason": pd.Series(dtype=object),
            "scorable": pd.Series(dtype=bool),
            "formal_claim_allowed": pd.Series(dtype=bool),
            "exploratory_only": pd.Series(dtype=bool),
        },
        columns=list(W4_SCORE_COLUMNS_V3),
    )


class CrossCycleSequenceModelV3Impl:
    """W4 cross-cycle one-sided CUSUM vs previous-1-cycle stop-loss auxiliary model."""

    def __init__(self, cfg: Mapping[str, Any] | Path | str | None = None) -> None:
        self._cfg: dict[str, Any] = _merge_w4_config(cfg)
        self._unknown_tokens: frozenset[str] = frozenset(
            str(tok).strip().upper() for tok in self._cfg.get("unknown_tokens", DEFAULT_W4_CONFIG["unknown_tokens"])
        )

    @property
    def config(self) -> dict[str, Any]:
        return dict(self._cfg)

    def fit(
        self,
        train_seq_df: pd.DataFrame,
        *,
        seed: int = 42,
    ) -> SequenceFitResultV3:
        """Fit robust center/scale strictly on train_seq_df and audit identity verification."""
        del seed
        _validate_sequence_df(train_seq_df, role="train_seq_df")

        tol_k = float(self._cfg["cusum_tolerance_k"])
        scale_floor = float(self._cfg["scale_floor"])
        iqr_div = float(self._cfg["iqr_to_sigma_divisor"])
        min_fit_n = int(self._cfg["min_fit_valid_n"])
        req_cap = bool(self._cfg["require_verified_capsule"])
        req_rec = bool(self._cfg["require_verified_recipe"])
        min_ver_rate = float(self._cfg["min_verified_rate"])

        n_rows = int(len(train_seq_df))
        if n_rows == 0:
            return SequenceFitResultV3(
                applicable=False,
                formal_claim_allowed=False,
                status="insufficient_fit_samples",
                reason="empty_train_sequence",
                center=float("nan"),
                scale=float("nan"),
                tolerance_k=tol_k,
                fit_valid_n=0,
                capsule_verified_rate=0.0,
                recipe_verified_rate=0.0,
                diagnostics={
                    "n_fit_rows": 0,
                    "identity_failure_evidence": "empty_train_sequence",
                    "not_for_first_tire_ranking": True,
                },
            )

        cap_ids, rec_ids, cap_ok, rec_ok, joint_ok = _compute_identity_masks(
            train_seq_df,
            self._unknown_tokens,
            require_capsule=req_cap,
            require_recipe=req_rec,
        )
        cap_rate = float(np.mean(cap_ok))
        rec_rate = float(np.mean(rec_ok))
        joint_rate = float(np.mean(joint_ok))

        hold_vals = train_seq_df["hold_resid_summary"].to_numpy(dtype=np.float64)
        hold_ok = train_seq_df["hold_scorable"].to_numpy(dtype=bool) & np.isfinite(hold_vals)
        valid_vals = hold_vals[hold_ok]
        fit_valid_n = int(valid_vals.size)

        diag: dict[str, Any] = {
            "n_fit_rows": n_rows,
            "fit_valid_n": fit_valid_n,
            "capsule_verified_n": int(np.sum(cap_ok)),
            "recipe_verified_n": int(np.sum(rec_ok)),
            "joint_verified_n": int(np.sum(joint_ok)),
            "unique_verified_capsules": int(len(set(cap_ids[cap_ok].tolist()))),
            "unique_verified_recipes": int(len(set(rec_ids[rec_ok].tolist()))),
            "prev1_mode": str(self._cfg["prev1_mode"]),
            "long_stop_gap_s": float(self._cfg["long_stop_gap_s"]),
            "not_for_first_tire_ranking": True,
        }

        if fit_valid_n < min_fit_n:
            diag["identity_failure_evidence"] = (
                "insufficient_fit_samples"
                if joint_rate >= min_ver_rate
                else f"insufficient_fit_samples_and_unverified_identity:cap={cap_rate:.3f},rec={rec_rate:.3f}"
            )
            return SequenceFitResultV3(
                applicable=False,
                formal_claim_allowed=False,
                status="insufficient_fit_samples",
                reason=f"insufficient_fit_samples:{fit_valid_n}<{min_fit_n}",
                center=float("nan"),
                scale=float("nan"),
                tolerance_k=tol_k,
                fit_valid_n=fit_valid_n,
                capsule_verified_rate=round(cap_rate, 6),
                recipe_verified_rate=round(rec_rate, 6),
                diagnostics=diag,
            )

        center = float(np.median(valid_vals))
        iqr = float(np.quantile(valid_vals, 0.75) - np.quantile(valid_vals, 0.25)) if fit_valid_n >= 4 else 0.0
        scale = max(iqr / iqr_div, scale_floor)
        diag["fit_iqr"] = round(iqr, 6)
        diag["scale_floor_applied"] = bool((iqr / iqr_div) < scale_floor)

        id_verified_ok = bool(
            (not req_cap or cap_rate >= min_ver_rate)
            and (not req_rec or rec_rate >= min_ver_rate)
            and (joint_rate >= min_ver_rate)
        )
        if not id_verified_ok:
            reasons: list[str] = []
            if req_cap and cap_rate < min_ver_rate:
                reasons.append(f"capsule_unverified_rate={1.0 - cap_rate:.3f}")
            if req_rec and rec_rate < min_ver_rate:
                reasons.append(f"recipe_unverified_rate={1.0 - rec_rate:.3f}")
            reason_str = "|".join(reasons) or "identity_or_process_unverified"
            diag["identity_failure_evidence"] = reason_str
            return SequenceFitResultV3(
                applicable=True,
                formal_claim_allowed=False,
                status="identity_or_process_unverified",
                reason=reason_str,
                center=center,
                scale=scale,
                tolerance_k=tol_k,
                fit_valid_n=fit_valid_n,
                capsule_verified_rate=round(cap_rate, 6),
                recipe_verified_rate=round(rec_rate, 6),
                diagnostics=diag,
            )

        diag["identity_failure_evidence"] = ""
        return SequenceFitResultV3(
            applicable=True,
            formal_claim_allowed=True,
            status="ok",
            reason="ok",
            center=center,
            scale=scale,
            tolerance_k=tol_k,
            fit_valid_n=fit_valid_n,
            capsule_verified_rate=round(cap_rate, 6),
            recipe_verified_rate=round(rec_rate, 6),
            diagnostics=diag,
        )

    def score_stream(
        self,
        eval_seq_df: pd.DataFrame,
        fit_result: SequenceFitResultV3,
        *,
        allow_unverified_exploratory: bool = False,
    ) -> SequenceScoreResultV3:
        """Score W4 one-sided CUSUM (k=0.5) and previous-1-cycle control causally over eval_seq_df."""
        _validate_sequence_df(eval_seq_df, role="eval_seq_df")
        n = int(len(eval_seq_df))
        if n == 0:
            return SequenceScoreResultV3(
                state_key="EMPTY",
                formal_claim_allowed=False,
                exploratory_only=bool(allow_unverified_exploratory and not fit_result.formal_claim_allowed),
                status="empty_eval_stream",
                reason="empty_eval_stream",
                scores_df=_empty_w4_scores_df(),
                segment_breaks_n=0,
                diagnostics={"n_eval_rows": 0, "not_for_first_tire_ranking": True},
            )

        skeys = eval_seq_df["state_key"].astype(str).to_numpy(dtype=object)
        primary_sk = str(skeys[0])
        cids = eval_seq_df["cycle_idx"].to_numpy(dtype=np.int64)
        starts = eval_seq_df["start_sec"].to_numpy(dtype=np.int64)
        days = eval_seq_df["day"].to_numpy(dtype=np.int64)
        ev_t = eval_seq_df["evidence_time_s"].to_numpy(dtype=np.float64)
        hold_vals = eval_seq_df["hold_resid_summary"].to_numpy(dtype=np.float64)
        hold_ok = eval_seq_df["hold_scorable"].to_numpy(dtype=bool) & np.isfinite(hold_vals)
        blad_chg = eval_seq_df["bladder_change_flag"].to_numpy(dtype=bool)
        long_stop = eval_seq_df["long_stop_flag"].to_numpy(dtype=bool)

        req_cap = bool(self._cfg["require_verified_capsule"])
        req_rec = bool(self._cfg["require_verified_recipe"])
        cap_ids, rec_ids, cap_ok, rec_ok, joint_ok = _compute_identity_masks(
            eval_seq_df,
            self._unknown_tokens,
            require_capsule=req_cap,
            require_recipe=req_rec,
        )

        # Handle non-applicable fit cleanly.
        if (
            not fit_result.applicable
            or not math.isfinite(float(fit_result.center))
            or not math.isfinite(float(fit_result.scale))
            or float(fit_result.scale) <= 0.0
        ):
            reason = fit_result.reason or "fit_not_applicable"
            df_na = pd.DataFrame(
                {
                    "state_key": skeys,
                    "cycle_idx": cids,
                    "start_sec": starts,
                    "day": days,
                    "evidence_time_s": ev_t,
                    "z_cycle": np.full(n, np.nan, dtype=np.float64),
                    "w4_cusum_k05": np.full(n, np.nan, dtype=np.float64),
                    "w4_prev1_ctrl": np.full(n, np.nan, dtype=np.float64),
                    "segment_id": np.zeros(n, dtype=np.int64),
                    "segment_pos": np.zeros(n, dtype=np.int64),
                    "identity_verified": joint_ok,
                    "reset_reason": np.full(n, reason, dtype=object),
                    "scorable": np.zeros(n, dtype=bool),
                    "formal_claim_allowed": np.zeros(n, dtype=bool),
                    "exploratory_only": np.zeros(n, dtype=bool),
                },
                columns=list(W4_SCORE_COLUMNS_V3),
            )
            return SequenceScoreResultV3(
                state_key=primary_sk,
                formal_claim_allowed=False,
                exploratory_only=False,
                status=fit_result.status,
                reason=reason,
                scores_df=df_na,
                segment_breaks_n=n,
                diagnostics={
                    "n_eval_rows": n,
                    "scorable_n": 0,
                    "fit_status": fit_result.status,
                    "identity_failure_evidence": reason,
                    "not_for_first_tire_ranking": True,
                },
            )

        eval_cap_rate = float(np.mean(cap_ok))
        eval_rec_rate = float(np.mean(rec_ok))
        eval_joint_n = int(np.sum(joint_ok))
        fit_formal_ok = bool(fit_result.formal_claim_allowed)

        # If fit identity is unverified and exploratory mode is disabled, block formal scoring completely.
        if not fit_formal_ok and not allow_unverified_exploratory:
            block_reason = fit_result.reason or "identity_or_process_unverified"
            df_blk = pd.DataFrame(
                {
                    "state_key": skeys,
                    "cycle_idx": cids,
                    "start_sec": starts,
                    "day": days,
                    "evidence_time_s": ev_t,
                    "z_cycle": np.full(n, np.nan, dtype=np.float64),
                    "w4_cusum_k05": np.full(n, np.nan, dtype=np.float64),
                    "w4_prev1_ctrl": np.full(n, np.nan, dtype=np.float64),
                    "segment_id": np.zeros(n, dtype=np.int64),
                    "segment_pos": np.zeros(n, dtype=np.int64),
                    "identity_verified": joint_ok,
                    "reset_reason": np.full(n, block_reason, dtype=object),
                    "scorable": np.zeros(n, dtype=bool),
                    "formal_claim_allowed": np.zeros(n, dtype=bool),
                    "exploratory_only": np.zeros(n, dtype=bool),
                },
                columns=list(W4_SCORE_COLUMNS_V3),
            )
            return SequenceScoreResultV3(
                state_key=primary_sk,
                formal_claim_allowed=False,
                exploratory_only=False,
                status="identity_or_process_unverified",
                reason=block_reason,
                scores_df=df_blk,
                segment_breaks_n=n,
                diagnostics={
                    "n_eval_rows": n,
                    "scorable_n": 0,
                    "fit_capsule_verified_rate": fit_result.capsule_verified_rate,
                    "fit_recipe_verified_rate": fit_result.recipe_verified_rate,
                    "eval_capsule_verified_rate": round(eval_cap_rate, 6),
                    "eval_recipe_verified_rate": round(eval_rec_rate, 6),
                    "eval_unverified_rows_n": n - eval_joint_n,
                    "identity_failure_evidence": block_reason,
                    "not_for_first_tire_ranking": True,
                },
            )

        exploratory_mode = bool(allow_unverified_exploratory and (not fit_formal_ok or eval_joint_n < n))
        gap_lim = float(self._cfg["long_stop_gap_s"])
        req_consec = bool(self._cfg["require_consecutive_cycle_idx"])
        tol_k = float(fit_result.tolerance_k)
        prev1_mode = str(self._cfg.get("prev1_mode", "onesided_lag1_cusum"))

        z_arr = np.full(n, np.nan, dtype=np.float64)
        prev1_arr = np.full(n, np.nan, dtype=np.float64)
        seg_ids = np.zeros(n, dtype=np.int64)
        seg_pos = np.zeros(n, dtype=np.int64)
        rst_arr = np.full(n, "", dtype=object)
        sc_arr = np.zeros(n, dtype=bool)

        cur_seg = 0
        cur_pos = 0
        breaks_n = 0
        break_counts: dict[str, int] = {}
        prev_sk: str | None = None
        prev_cid: int | None = None
        prev_start: int | None = None
        prev_cap: str = ""
        prev_rec: str = ""
        prev_z = float("nan")
        prev_was_scorable = False

        for i in range(n):
            sk_i = str(skeys[i])
            cid_i = int(cids[i])
            st_i = int(starts[i])
            cap_i = str(cap_ids[i])
            rec_i = str(rec_ids[i])
            id_ok_i = bool(joint_ok[i])

            # 1. Unverified row blocks scoring unless exploratory mode is explicitly enabled.
            if not id_ok_i and not allow_unverified_exploratory:
                if req_cap and not bool(cap_ok[i]) and req_rec and not bool(rec_ok[i]):
                    r_id = "capsule_and_recipe_unverified"
                elif req_cap and not bool(cap_ok[i]):
                    r_id = "capsule_identity_unverified"
                else:
                    r_id = "recipe_unverified"
                breaks_n += 1
                break_counts[r_id] = break_counts.get(r_id, 0) + 1
                rst_arr[i] = r_id
                seg_ids[i] = 0
                seg_pos[i] = 0
                prev_z = float("nan")
                prev_was_scorable = False
                prev_sk, prev_cid, prev_start, prev_cap, prev_rec = sk_i, cid_i, st_i, "", ""
                continue

            # 2. Check continuity / boundary break conditions.
            reasons_i: list[str] = []
            if prev_sk is not None and sk_i != prev_sk:
                reasons_i.append("state_key_changed")
            if bool(blad_chg[i]) or (
                prev_cap
                and cap_i
                and prev_cap.upper() not in self._unknown_tokens
                and cap_i.upper() not in self._unknown_tokens
                and cap_i != prev_cap
            ):
                reasons_i.append("bladder_change")
            if (
                prev_rec
                and rec_i
                and prev_rec.upper() not in self._unknown_tokens
                and rec_i.upper() not in self._unknown_tokens
                and rec_i != prev_rec
            ):
                reasons_i.append("recipe_change")
            if bool(long_stop[i]) or (
                prev_start is not None and prev_sk == sk_i and float(st_i - prev_start) > gap_lim
            ):
                reasons_i.append("long_stop")
            if req_consec and prev_cid is not None and prev_sk == sk_i and cid_i != prev_cid + 1:
                reasons_i.append("non_consecutive_cycle")
            if not bool(hold_ok[i]):
                reasons_i.append("unscorable_gap")

            if not bool(hold_ok[i]):
                reason_str = "|".join(reasons_i) if reasons_i else "unscorable_gap"
                breaks_n += 1
                break_counts[reason_str] = break_counts.get(reason_str, 0) + 1
                rst_arr[i] = reason_str
                seg_ids[i] = 0
                seg_pos[i] = 0
                prev_z = float("nan")
                prev_was_scorable = False
                prev_sk, prev_cid, prev_start, prev_cap, prev_rec = sk_i, cid_i, st_i, "", ""
                continue

            if reasons_i:
                reason_str = "|".join(reasons_i)
                breaks_n += 1
                break_counts[reason_str] = break_counts.get(reason_str, 0) + 1
                rst_arr[i] = reason_str
                cur_seg += 1
                cur_pos = 1
                prev_z = float("nan")
            elif not prev_was_scorable:
                cur_seg += 1
                cur_pos = 1
                prev_z = float("nan")
            else:
                cur_pos += 1

            zi = (float(hold_vals[i]) - float(fit_result.center)) / float(fit_result.scale)
            z_arr[i] = zi
            seg_ids[i] = cur_seg
            seg_pos[i] = cur_pos
            sc_arr[i] = True

            if prev1_mode == "two_cycle_mean":
                prev1_arr[i] = 0.5 * (zi + prev_z) if math.isfinite(prev_z) else zi
            else:
                # Default: 1-cycle-memory one-sided CUSUM on identical scale as W4_cusum_k05.
                prev_contrib = max(0.0, prev_z - tol_k) if math.isfinite(prev_z) else 0.0
                prev1_arr[i] = max(0.0, prev_contrib + zi - tol_k)

            prev_z = zi
            prev_was_scorable = True
            prev_sk, prev_cid, prev_start, prev_cap, prev_rec = sk_i, cid_i, st_i, cap_i, rec_i

        # Reuse v2 compute_onesided_cusum strictly within each contiguous segment_id.
        cusum_arr = compute_onesided_cusum(
            z_arr,
            np.arange(n, dtype=np.float64),
            seg_ids,
            np.zeros(n, dtype=np.int64),
            sc_arr,
            tolerance_k=tol_k,
            max_valid_gap_s=float("inf"),
        )

        scorable_n = int(np.sum(sc_arr))
        all_eval_verified = bool(eval_joint_n == n)
        formal_ok = bool(fit_formal_ok and eval_joint_n > 0 and not exploratory_mode)
        if not fit_formal_ok or eval_joint_n == 0:
            formal_ok = False
            status = "exploratory_unverified_identity" if exploratory_mode else "identity_or_process_unverified"
            reason = (
                f"exploratory_only:fit_cap={fit_result.capsule_verified_rate:.3f},"
                f"eval_cap={eval_cap_rate:.3f},eval_rec={eval_rec_rate:.3f}"
                if exploratory_mode
                else f"identity_or_process_unverified:eval_cap={eval_cap_rate:.3f},eval_rec={eval_rec_rate:.3f}"
            )
        elif not all_eval_verified and not exploratory_mode:
            # Verified rows are scored; unverified rows were strictly disconnected and unscorable.
            status = "ok_partial_identity_breaks"
            reason = f"disconnected_{n - eval_joint_n}_unverified_rows"
        elif exploratory_mode:
            status = "exploratory_unverified_identity"
            reason = f"exploratory_only:eval_unverified_rows={n - eval_joint_n}"
        else:
            status = "ok"
            reason = "ok"

        scores_df = pd.DataFrame(
            {
                "state_key": skeys,
                "cycle_idx": cids,
                "start_sec": starts,
                "day": days,
                "evidence_time_s": ev_t,
                "z_cycle": z_arr,
                "w4_cusum_k05": cusum_arr,
                "w4_prev1_ctrl": prev1_arr,
                "segment_id": seg_ids,
                "segment_pos": seg_pos,
                "identity_verified": joint_ok,
                "reset_reason": rst_arr,
                "scorable": sc_arr,
                "formal_claim_allowed": np.full(n, formal_ok, dtype=bool),
                "exploratory_only": np.full(n, exploratory_mode, dtype=bool),
            },
            columns=list(W4_SCORE_COLUMNS_V3),
        )
        return SequenceScoreResultV3(
            state_key=primary_sk,
            formal_claim_allowed=formal_ok,
            exploratory_only=exploratory_mode,
            status=status,
            reason=reason,
            scores_df=scores_df,
            segment_breaks_n=int(breaks_n),
            diagnostics={
                "n_eval_rows": n,
                "scorable_n": scorable_n,
                "n_segments": int(cur_seg),
                "break_counts": break_counts,
                "eval_capsule_verified_rate": round(eval_cap_rate, 6),
                "eval_recipe_verified_rate": round(eval_rec_rate, 6),
                "eval_unverified_rows_n": int(n - eval_joint_n),
                "cusum_tolerance_k": tol_k,
                "prev1_mode": prev1_mode,
                "identity_failure_evidence": "" if formal_ok else reason,
                "not_for_first_tire_ranking": True,
            },
        )


def make_sequence_model(cfg: Mapping[str, Any] | Path | str | None = None) -> CrossCycleSequenceModelV3Impl:
    """Frozen Group D factory returning a CrossCycleSequenceModelV3 implementation."""
    return CrossCycleSequenceModelV3Impl(cfg=cfg)


def calibrate_sequence_thresholds_v3(
    cal_seq_result: SequenceScoreResultV3,
    *,
    alpha: float = 0.005,
    min_cal_rank_n: int = 199,
) -> dict[str, dict[str, Any]]:
    """Calibrate label-free upper-tail thresholds for W4_cusum_k05 and W4_prev1_ctrl."""
    df = cal_seq_result.scores_df
    sc = df["scorable"].to_numpy(dtype=bool) if not df.empty else np.empty(0, dtype=bool)
    out: dict[str, dict[str, Any]] = {}
    for cfg_id, col in (("W4_cusum_k05", "w4_cusum_k05"), ("W4_prev1_ctrl", "w4_prev1_ctrl")):
        vals = df.loc[sc, col].to_numpy(dtype=np.float64) if sc.size and np.any(sc) else np.empty(0, dtype=np.float64)
        thr, n_cal, rank, suff = calibrate_order_stat_threshold(vals, alpha=float(alpha), min_cal_rank_n=int(min_cal_rank_n))
        out[cfg_id] = {
            "config_id": cfg_id,
            "threshold": float(thr) if suff else float("nan"),
            "cal_n": int(n_cal),
            "rank": int(rank),
            "ready": bool(suff and math.isfinite(thr)),
            "formal_claim_allowed": bool(cal_seq_result.formal_claim_allowed),
            "reason": "ok" if suff else f"insufficient_cal_n:{n_cal}<{min_cal_rank_n}",
        }
    return out


def sequence_result_to_per_time_scores_v3(
    seq_result: SequenceScoreResultV3,
    eval_input: TransferInputV3,
    *,
    variant: str = "W4_cusum_k05",
    threshold: float = float("nan"),
) -> pd.DataFrame:
    """Convert SequenceScoreResultV3 into a canonical PER_TIME_SCORE_COLUMNS_V3 frame for Group A."""
    col_map = {
        "W4_cusum_k05": ("w4_cusum_k05", "w4_cusum_k05"),
        "W4_prev1_ctrl": ("w4_prev1_ctrl", "w4_prev1_ctrl"),
    }
    if variant not in col_map:
        raise ValueError(f"Unsupported W4 variant {variant!r}; expected one of {sorted(col_map)}")
    score_col, branch_name = col_map[variant]

    n = eval_input.n_cycles
    if n == 0:
        return pd.DataFrame(columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3))

    cyc = eval_input.cycles
    cids = cyc["cycle_idx"].to_numpy(dtype=np.int64)
    starts = cyc["start_sec"].to_numpy(dtype=np.float64)
    seq_df = seq_result.scores_df
    if not seq_df.empty and "state_key" in seq_df.columns:
        seq_df = seq_df[seq_df["state_key"].astype(str) == str(eval_input.state_key)]
    lookup = (
        {int(r.cycle_idx): r for r in seq_df.itertuples(index=False)}
        if not seq_df.empty
        else {}
    )

    obs_t = starts.copy()
    ev_t = starts.copy()
    raw = np.full(n, np.nan, dtype=np.float64)
    sc = np.zeros(n, dtype=bool)
    reasons = np.full(n, "", dtype=object)
    stages = np.full(n, "UNSCORABLE", dtype=object)
    fallback_reason = seq_result.reason or "missing_sequence_row"

    for i, cid_val in enumerate(cids.tolist()):
        row = lookup.get(int(cid_val))
        if row is None:
            reasons[i] = fallback_reason
            continue
        et = float(row.evidence_time_s) if math.isfinite(float(row.evidence_time_s)) else float(starts[i])
        obs_t[i] = et
        ev_t[i] = et
        val = float(getattr(row, score_col))
        if bool(row.scorable) and math.isfinite(val):
            raw[i] = val
            sc[i] = True
            stages[i] = "P3B"
            reasons[i] = ""
        else:
            raw[i] = float("nan")
            sc[i] = False
            stages[i] = "UNSCORABLE"
            rr = str(row.reset_reason).strip()
            reasons[i] = rr if rr else fallback_reason

    rv = (
        f"{INTERFACE_VERSION_V3}|{variant}"
        f"|formal={int(seq_result.formal_claim_allowed)}"
        f"|expl={int(seq_result.exploratory_only)}"
    )
    return pd.DataFrame(
        {
            "state_key": np.full(n, eval_input.state_key, dtype=object),
            "cycle_idx": cids,
            "config_id": np.full(n, variant, dtype=object),
            "branch": np.full(n, branch_name, dtype=object),
            "obs_time_s": obs_t,
            "arrival_time_s": obs_t.copy(),
            "evidence_time_s": ev_t,
            "rel_t0_s": np.full(n, np.nan, dtype=np.float64),
            "stage": stages,
            "raw_score": raw,
            "threshold": np.full(n, float(threshold), dtype=np.float64),
            "scorable": sc,
            "reason": reasons,
            "ref_version": np.full(n, rv, dtype=object),
            "machine": np.full(n, eval_input.state_key, dtype=object),
            "abs_time_s": ev_t.copy(),
            "timing_label": np.full(n, "causal_cross_cycle_stop_loss", dtype=object),
            "fallback_used": np.zeros(n, dtype=bool),
            "is_applicable": np.full(n, bool(seq_result.formal_claim_allowed or seq_result.exploratory_only), dtype=bool),
            "ref_mode": np.full(n, "w4_stop_loss_aux", dtype=object),
            "support_n": np.full(n, float(seq_result.diagnostics.get("scorable_n", 0)), dtype=np.float64),
            "action_id": np.full(n, -1, dtype=np.int64),
            "action_time_s": np.full(n, np.nan, dtype=np.float64),
            "quarantine_recommended": ~sc,
        },
        columns=list(PER_TIME_SCORE_COLUMNS_V3) + list(OPTIONAL_SCORE_COLUMNS_V3),
    )


__all__ = [
    "DEFAULT_ONBOARDING_CONFIG_PATH",
    "DEFAULT_W4_CONFIG",
    "W4_SCORE_COLUMNS_V3",
    "CrossCycleSequenceModelV3Impl",
    "calibrate_sequence_thresholds_v3",
    "make_sequence_model",
    "sequence_result_to_per_time_scores_v3",
]
