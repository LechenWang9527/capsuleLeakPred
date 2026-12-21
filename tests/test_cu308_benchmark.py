"""Unit and regression tests for CU308 six-method benchmark and cross-machine transfer."""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.data.raw_io import (  # noqa: E402
    TAG_BARCODE,
    TAG_PRESSURE,
    TAG_PRESSURE_SETPOINT,
    TAG_TEMP,
    TAG_VALVE,
    _publish_channel_cache,
)
from capsule_leak_pred.evaluation.cu308_benchmark import (  # noqa: E402
    run_evaluate_stage,
    run_fit_stage,
)
from capsule_leak_pred.models.cu308_online import (  # noqa: E402
    calibrate_order_stat_threshold,
    confirm_interval_scores,
    extract_cycle_telemetry,
    extract_setpoint_stage_features,
    fit_cu412_transfer_envelope,
    fit_gmm_4d,
    fit_method_c,
    fit_method_e,
    fit_online_envelope,
    group_positive_events,
    replay_method_c,
    score_cycle_e_and_f,
    score_gmm_4d,
    score_method_a,
    score_method_b,
    score_method_t,
    wilson_ci,
)


def _base_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs/cu308_benchmark.yaml").read_text(encoding="utf-8"))


def _make_single_cycle_channels(
    t0: float,
    dur: float = 420.0,
    *,
    temp_step: float = 10.0,
    temp_base: float = 65.0,
    valve_base: float = 15.0,
    sp_high: float = 16.5,
    sp_mid: float = 12.1,
    high_end: float = 250.0,
    rng: np.random.Generator | None = None,
    temp_override: dict[float, float] | None = None,
    include_pre_sample: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct clean single-cycle synthetic channels for deterministic unit tests."""
    noise = rng if rng is not None else np.random.default_rng(0)

    # Temperature every temp_step seconds
    t_temp_list: list[float] = []
    v_temp_list: list[float] = []
    if include_pre_sample:
        t_temp_list.append(t0 - 5.0)
        v_temp_list.append(temp_base)
    cur = 0.0
    while cur <= dur:
        val = temp_base - 0.02 * cur + float(noise.normal(0.0, 0.2))
        if temp_override and cur in temp_override:
            val = float(temp_override[cur])
        t_temp_list.append(t0 + cur)
        v_temp_list.append(val)
        cur += temp_step

    # Valve every 2 seconds
    t_valve = t0 + np.arange(-10.0, dur + 2.0, 2.0)
    v_valve = valve_base + noise.normal(0.0, 0.4, size=len(t_valve))

    # Setpoint with pre-zero, high plateau, mid plateau, and exhaust zero
    sp_rel = np.array([-10.0, 0.0, 5.0, high_end - 1.0, high_end, dur - 1.0, dur], dtype=np.float64)
    sp_val = np.array([0.0, sp_high, sp_high, sp_high, sp_mid, sp_mid, 0.0], dtype=np.float64)
    return {
        TAG_TEMP: (np.asarray(t_temp_list, dtype=np.float64), np.asarray(v_temp_list, dtype=np.float64)),
        TAG_VALVE: (t_valve.astype(np.float64), v_valve.astype(np.float64)),
        TAG_PRESSURE_SETPOINT: (t0 + sp_rel, sp_val),
    }


def _build_synthetic_workspace(
    root: Path,
    *,
    fit_n: int = 24,
    cal_n: int = 12,
    eval_norm_n: int = 16,
    eval_pos_n: int = 2,
    perturb_eval: bool = False,
) -> dict:
    """Create a complete isolated synthetic CU308 + CU412 workspace for end-to-end tests."""
    tz = ZoneInfo("Asia/Singapore")
    cfg = _base_cfg()
    cfg["audit_expectations"].update(
        {
            "checksum_verified_files": 15,
            "retained_cycles": fit_n + cal_n + eval_norm_n + eval_pos_n,
            "normal_cycles": fit_n + cal_n + eval_norm_n,
            "positive_cycles": eval_pos_n,
            "fc60_total_rows": eval_pos_n + 2,
            "fc60_matched_rows": eval_pos_n,
            "fc60_unmatched_rows": 2,
        }
    )
    cfg["split"].update(
        {
            "fit_count": fit_n,
            "cal_count": cal_n,
            "eval_count": eval_norm_n + eval_pos_n,
        }
    )
    cfg["replay"]["horizon_s"] = 400
    cfg["method_a"]["heat_stop_s"] = 400
    cfg["method_t"]["heat_stop_s"] = 400

    # Minimal companion YAML files
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs/data_cu308.yaml").write_text("workcenter: CU308\n", encoding="utf-8")
    (root / "configs/evaluation_step3.yaml").write_text(
        yaml.safe_dump({"split": {"december_cutoff": "2026-12-01"}}),
        encoding="utf-8",
    )

    rng = np.random.default_rng(123)
    dev_start = datetime(2026, 11, 2, 0, 0, 0, tzinfo=tz)
    eval_start = datetime(2026, 11, 10, 0, 0, 0, tzinfo=tz)

    all_temp_t: list[np.ndarray] = []
    all_temp_v: list[np.ndarray] = []
    all_valve_t: list[np.ndarray] = []
    all_valve_v: list[np.ndarray] = []
    all_sp_t: list[np.ndarray] = []
    all_sp_v: list[np.ndarray] = []
    all_bc_t: list[float] = []
    all_bc_v: list[str] = []
    cycle_rows: list[dict] = []

    def append_cycle(
        cycle_idx: int,
        dt_start: datetime,
        dur: float,
        is_pos: bool,
        post_dt: bool,
        post_brk: bool,
        prev_gap: float | None,
        extra_heat: float = 0.0,
    ) -> None:
        t0 = dt_start.timestamp()
        t_end = t0 + dur
        bc = f"990000{cycle_idx:04d}"
        ch = _make_single_cycle_channels(t0, dur=dur, rng=rng, include_pre_sample=(cycle_idx == 0))
        tt, tv = ch[TAG_TEMP]
        if extra_heat != 0.0:
            tv = tv + np.where((tt >= t0 + 30.0) & (tt <= t_end), extra_heat, 0.0)
        if perturb_eval and dt_start >= eval_start:
            tv = tv + 35.0
        vt, vv = ch[TAG_VALVE]
        st, sv = ch[TAG_PRESSURE_SETPOINT]
        all_temp_t.append(tt)
        all_temp_v.append(tv)
        all_valve_t.append(vt)
        all_valve_v.append(vv)
        all_sp_t.append(st)
        all_sp_v.append(sv)
        all_bc_t.append(t0 + 5.0)
        all_bc_v.append(bc)
        cycle_rows.append(
            {
                "meta_workcenter": "CU308",
                "meta_barcode": bc,
                "meta_cycle_idx": cycle_idx,
                "meta_t_cure_start": t0,
                "meta_t_cure_end": t_end,
                "meta_cycle_duration_sec": dur,
                "meta_start_dt": dt_start.strftime("%Y-%m-%d %H:%M:%S"),
                "meta_prev_gap_sec": prev_gap,
                "meta_next_gap_sec": 60.0,
                "meta_is_post_downtime": post_dt,
                "meta_is_post_recording_break": post_brk,
                "meta_has_next_tire": True,
                "temp_samples_in_pulse": int(len(tt)),
                "temp_max_gap_sec": 10.0,
                "valve_samples_in_pulse": int(len(vt)),
                "valve_max_gap_sec": 2.0,
                "cycle_boundary_source": TAG_PRESSURE_SETPOINT,
                "meta_qc_class": "X/" if is_pos else "UNMATCHED_NORMAL",
                "meta_qc_grade": "G1" if is_pos else pd.NA,
                "target_leak": np.int8(1 if is_pos else 0),
            }
        )

    cur_dt = dev_start
    idx = 0
    for i in range(fit_n + cal_n):
        append_cycle(
            idx, cur_dt, 410.0, False,
            post_dt=(i == 0), post_brk=False, prev_gap=None if i == 0 else 60.0,
        )
        cur_dt += timedelta(seconds=470)
        idx += 1

    # Eval period: normals + 2 separated positive events (> 6h apart)
    cur_dt = eval_start
    pos_slots = {3, 12}
    pos_emitted = 0
    for j in range(eval_norm_n + eval_pos_n):
        is_pos = (j in pos_slots) and (pos_emitted < eval_pos_n)
        if is_pos:
            pos_emitted += 1
            if pos_emitted == 2:
                cur_dt += timedelta(hours=8)
        heat_boost = 18.0 if is_pos else 0.0
        post_dt = j == 0 or (is_pos and pos_emitted == 2)
        append_cycle(
            idx, cur_dt, 410.0, is_pos,
            post_dt=post_dt, post_brk=False, prev_gap=3600.0 if post_dt else 60.0,
            extra_heat=heat_boost,
        )
        cur_dt += timedelta(seconds=470)
        idx += 1

    def merge_channel(ts_list: list[np.ndarray], vs_list: list[np.ndarray], is_str: bool = False) -> pd.DataFrame:
        df = pd.DataFrame({"t_sec": np.concatenate(ts_list), "val": np.concatenate(vs_list)})
        df["t_sec"] = df["t_sec"].astype("float64")
        df["val"] = df["val"].astype("string") if is_str else df["val"].astype("float64")
        return df.sort_values("t_sec", kind="mergesort").drop_duplicates("t_sec", keep="last").reset_index(drop=True)

    cu308_ch = {
        TAG_PRESSURE_SETPOINT: merge_channel(all_sp_t, all_sp_v),
        TAG_VALVE: merge_channel(all_valve_t, all_valve_v),
        TAG_TEMP: merge_channel(all_temp_t, all_temp_v),
        TAG_BARCODE: pd.DataFrame(
            {"t_sec": np.asarray(all_bc_t, dtype=np.float64), "val": pd.Series(all_bc_v, dtype="string")}
        ),
    }
    _publish_channel_cache(
        root / cfg["inputs"]["cu308_channels_cache"],
        "synthetic_cu308_key",
        {"CU308": cu308_ch},
        cache_schema_version=2,
        timestamp_policy="naive_plant_zone_explicit_offsets_preserved_v1",
        plant_timezone="Asia/Singapore",
        telemetry_digests=["0" * 64],
        telemetry_rows_scanned=100,
        telemetry_rows_retained=100,
        target_tags=(TAG_PRESSURE_SETPOINT, TAG_VALVE, TAG_TEMP, TAG_BARCODE),
        parquet_engine="pyarrow",
        compression="zstd",
    )

    out_interim = root / "data/interim/cu308"
    out_interim.mkdir(parents=True, exist_ok=True)
    cycles_df = pd.DataFrame(cycle_rows)
    if perturb_eval:
        # Scramble eval labels while preserving total positive count
        eval_idx = cycles_df.index[cycles_df["meta_start_dt"] >= "2026-11-09"].tolist()
        cycles_df.loc[eval_idx, "target_leak"] = np.int8(0)
        cycles_df.loc[eval_idx, "meta_qc_class"] = "UNMATCHED_NORMAL"
        for p_idx in eval_idx[:eval_pos_n]:
            cycles_df.loc[p_idx, "target_leak"] = np.int8(1)
            cycles_df.loc[p_idx, "meta_qc_class"] = "X/"
    cycles_df.to_parquet(out_interim / "cu308_cycle_index.parquet", index=False)

    matched_bcs = cycles_df.loc[cycles_df["target_leak"] == 1, ["meta_barcode", "meta_start_dt"]]
    fc60_rows = [
        {
            "meta_workcenter": "CU308",
            "meta_barcode": str(r.meta_barcode),
            "fc60_class": "X/",
            "fc60_grade": "G1",
            "target_leak": 1,
            "in_raw_barcode_stream": True,
            "in_complete_cycle_index": True,
            "cycle_start_dt": str(r.meta_start_dt),
        }
        for r in matched_bcs.itertuples(index=False)
    ] + [
        {
            "meta_workcenter": "CU308",
            "meta_barcode": f"999999000{k}",
            "fc60_class": "X/",
            "fc60_grade": "G1",
            "target_leak": 1,
            "in_raw_barcode_stream": False,
            "in_complete_cycle_index": False,
            "cycle_start_dt": pd.NA,
        }
        for k in range(2)
    ]
    pd.DataFrame(fc60_rows).to_parquet(out_interim / "cu308_fc60_labels.parquet", index=False)

    inv_audit = {
        "workcenter": "CU308",
        "checksums": {"present": True, "verified_files": 15, "all_matched": True},
        "cycle_detection": {"retained_cycles": len(cycles_df)},
    }
    (out_interim / "cu308_inventory_audit.json").write_text(json.dumps(inv_audit), encoding="utf-8")

    # Minimal synthetic CU412 dataset for Method T
    cu412_rng = np.random.default_rng(77)
    cu412_start = datetime(2026, 11, 5, 0, 0, 0, tzinfo=tz)
    c4_rows = []
    c4_tt, c4_tv, c4_pt, c4_pv, c4_vt, c4_vv = [], [], [], [], [], []
    for i in range(12):
        dt_s = cu412_start + timedelta(seconds=i * 480)
        t0 = dt_s.timestamp()
        ch = _make_single_cycle_channels(t0, dur=420.0, temp_base=66.0, rng=cu412_rng, include_pre_sample=(i == 0))
        c4_tt.append(ch[TAG_TEMP][0])
        c4_tv.append(ch[TAG_TEMP][1])
        c4_pt.append(ch[TAG_PRESSURE_SETPOINT][0])
        c4_pv.append(ch[TAG_PRESSURE_SETPOINT][1])
        c4_vt.append(ch[TAG_VALVE][0])
        c4_vv.append(ch[TAG_VALVE][1])
        c4_rows.append(
            {
                "meta_cycle_idx": i,
                "meta_start_dt": dt_s.strftime("%Y-%m-%d %H:%M:%S"),
                "meta_t_cure_start": t0,
                "meta_t_cure_end": t0 + 420.0,
                "target_leak": 0,
            }
        )
    (root / "data/processed").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(c4_rows).to_parquet(root / cfg["inputs"]["cu412_features_parquet"], index=False)
    cu412_ch = {
        TAG_PRESSURE: merge_channel(c4_pt, c4_pv),
        TAG_VALVE: merge_channel(c4_vt, c4_vv),
        TAG_TEMP: merge_channel(c4_tt, c4_tv),
    }
    _publish_channel_cache(
        root / cfg["inputs"]["cu412_channels_cache"],
        "synthetic_cu412_key",
        {"CU412": cu412_ch},
        cache_schema_version=2,
        timestamp_policy="naive_plant_zone_explicit_offsets_preserved_v1",
        plant_timezone="Asia/Singapore",
        telemetry_digests=["1" * 64],
        telemetry_rows_scanned=50,
        telemetry_rows_retained=50,
        target_tags=(TAG_PRESSURE, TAG_VALVE, TAG_TEMP),
        parquet_engine="pyarrow",
        compression="zstd",
    )
    return cfg


class CU308BenchmarkTests(unittest.TestCase):
    """Verify leakage isolation, prefix causality, confirmation rules, 4D GMM, and frozen eval."""

    def test_fit_and_calibration_invariant_to_eval_perturbation(self) -> None:
        """Scrambling test waveforms and labels must produce identical frozen parameters & thresholds."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1, r2 = Path(tmp1), Path(tmp2)
            cfg1 = _build_synthetic_workspace(r1, perturb_eval=False)
            cfg2 = _build_synthetic_workspace(r2, perturb_eval=True)
            run_fit_stage(cfg1, r1)
            run_fit_stage(cfg2, r2)

            m1 = json.loads((r1 / cfg1["outputs"]["experiments_dir"] / "frozen_model.json").read_text(encoding="utf-8"))
            m2 = json.loads((r2 / cfg2["outputs"]["experiments_dir"] / "frozen_model.json").read_text(encoding="utf-8"))
            self.assertEqual(m1, m2)

    def test_prefix_truncation_invariance_across_online_methods(self) -> None:
        """Truncating raw channels right after first_alarm_sec must keep identical trigger times."""
        cfg = _base_cfg()
        cfg["replay"]["horizon_s"] = 300
        cfg["method_a"]["heat_stop_s"] = 300
        cfg["method_t"]["heat_stop_s"] = 300

        # Build 12 clean fit cycles
        rng = np.random.default_rng(7)
        fit_tels = []
        v_t_parts, v_v_parts = [], []
        for i in range(12):
            t0 = 1000.0 + i * 500.0
            ch = _make_single_cycle_channels(t0, dur=320.0, temp_step=5.0, rng=rng)
            v_t_parts.append(ch[TAG_VALVE][0])
            v_v_parts.append(ch[TAG_VALVE][1])
            fit_tels.append(
                extract_cycle_telemetry(
                    i, t0, t0 + 320.0,
                    ch[TAG_TEMP][0], ch[TAG_TEMP][1],
                    ch[TAG_VALVE][0], ch[TAG_VALVE][1],
                    ch[TAG_PRESSURE_SETPOINT][0], ch[TAG_PRESSURE_SETPOINT][1],
                    horizon_s=300, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
                )
            )
        fit_vt = np.concatenate(v_t_parts)
        fit_vv = np.concatenate(v_v_parts)
        env = fit_online_envelope(fit_tels, cfg)
        mc = fit_method_c(fit_tels, [i == 0 for i in range(12)], [False] * 12, env, cfg, window_k=5)
        me = fit_method_e(fit_tels, fit_vt, fit_vv, env, 16.5, 12.1 / 16.5, cfg)
        mt = fit_cu412_transfer_envelope(
            np.array([c.t_start for c in fit_tels]),
            np.concatenate([np.arange(c.t_start - 5.0, c.t_end + 1.0, 5.0) for c in fit_tels]),
            np.full(sum(len(np.arange(c.t_start - 5.0, c.t_end + 1.0, 5.0)) for c in fit_tels), 65.0),
            horizon_s=300, quantile=0.999, heat_buffer_c=2.0,
        )

        # Build a leaking test cycle with sustained +15 C excursion from t=40s onward
        t0_test = 1000.0 + 12 * 500.0
        ch_test = _make_single_cycle_channels(t0_test, dur=320.0, temp_step=5.0, rng=rng)
        tt, tv = ch_test[TAG_TEMP]
        tv = tv + np.where(tt >= t0_test + 40.0, 15.0, 0.0)
        vt, vv = ch_test[TAG_VALVE]
        st, sv = ch_test[TAG_PRESSURE_SETPOINT]

        def score_truncated(cut_rel_s: float) -> dict[str, int | None]:
            t_cut = t0_test + cut_rel_s
            m_t = tt <= t_cut
            m_v = vt <= t_cut
            m_s = st <= t_cut
            cyc = extract_cycle_telemetry(
                99, t0_test, t_cut,
                tt[m_t], tv[m_t], vt[m_v], vv[m_v], st[m_s], sv[m_s],
                horizon_s=300, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
            )
            da = score_method_a(cyc, env, cfg)
            db = score_method_b(cyc, env, cfg)
            dc = replay_method_c(
                [cyc], [False], [False], mc, cfg,
                threshold=3.0, initial_history=mc["fit_tail_history"], initial_last_t_end=mc["fit_last_t_end"],
            )[0][0]
            de, df = score_cycle_e_and_f(
                cyc, vt[m_v], vv[m_v], env["fit_temp_median"], me, cfg,
                threshold_e=3.0, threshold_f=5.0,
            )
            dt = score_method_t(cyc, mt, cfg)
            return {
                "A": da.first_alarm_sec,
                "B": db.first_alarm_sec,
                "C5": dc.first_alarm_sec,
                "E": de.first_alarm_sec,
                "F": df.first_alarm_sec,
                "T": dt.first_alarm_sec,
            }

        full = score_truncated(320.0)
        for name, hit in full.items():
            self.assertIsNotNone(hit, f"Expected full-trace trigger for {name}")
            self.assertEqual(score_truncated(float(hit))[name], hit, f"Prefix at t={hit} failed for {name}")
            if hit > 0:
                self.assertIsNone(score_truncated(float(hit - 1))[name], f"Premature trigger at t={hit-1} for {name}")

    def test_single_sample_no_repeat_confirm_or_cusum(self) -> None:
        """One reading cannot confirm B/C/E or accumulate CUSUM on held ticks; pre-cycle reading cannot start B."""
        cfg = _base_cfg()
        t0 = 1000.0
        # 1. Pre-cycle hot sample at t0-2s + ONE in-cycle hot sample at t0+20s (no 2nd in-cycle sample)
        temp_t = np.array([t0 - 2.0, t0 + 20.0], dtype=np.float64)
        temp_v = np.array([120.0, 120.0], dtype=np.float64)
        valve_t = t0 + np.arange(-5.0, 120.0, 5.0)
        valve_v = np.full(len(valve_t), 10.0)
        sp_t = np.array([t0 - 5.0, t0, t0 + 115.0])
        sp_v = np.array([0.0, 16.5, 16.5])
        cyc = extract_cycle_telemetry(
            1, t0, t0 + 115.0, temp_t, temp_v, valve_t, valve_v, sp_t, sp_v,
            horizon_s=115, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        env = {
            "heat_limit": np.full(120, 80.0),
            "valve_limit": np.full(120, 50.0),
            "fit_temp_median": np.full(120, 65.0),
        }
        # Method B MUST NOT confirm with only 1 pre-cycle + 1 in-cycle sample
        db = score_method_b(cyc, env, cfg)
        self.assertFalse(db.alarm)

        # Shared confirm_interval_scores MUST NOT confirm on 1 in-cycle sample
        _, sc, hit, scorable, _ = confirm_interval_scores(
            cyc, {1: 10.0}, min_span_s=9, min_distinct_samples=2, threshold=1.0
        )
        self.assertFalse(scorable)
        self.assertIsNone(hit)
        self.assertTrue(math.isnan(sc))

        # Method F CUSUM MUST update ONLY ONCE for the 1 in-cycle sample (not on 50 held seconds!)
        model_e = {
            "x_mean": np.zeros(13),
            "x_std": np.ones(13),
            "intercept": 65.0,
            "coef": np.zeros(13),
            "sp_high_nom": 16.5,
            "sp_mid_ratio_nom": 0.73,
            "stage_res_median": {s: 0.0 for s in ("P1", "P2A", "P2B", "P3A", "P3B")},
            "stage_res_scale": {s: 10.0 for s in ("P1", "P2A", "P2B", "P3A", "P3B")},
        }
        _, dec_f = score_cycle_e_and_f(
            cyc, valve_t, valve_v, env["fit_temp_median"], model_e, cfg,
            threshold_e=1.0, threshold_f=10.0,
        )
        # Single sample residual = 120 - 65 = 55 -> z = 5.5 -> S = max(0, 5.5 - 0.5) = 5.0 (NOT 5.0 * 60!)
        self.assertAlmostEqual(dec_f.cycle_score, 5.0, places=6)
        self.assertFalse(dec_f.alarm)

        # Adding a second distinct in-cycle breaching sample at t0 + 35s (>= 9s span) MUST confirm at 35s
        temp_t2 = np.array([t0 - 2.0, t0 + 20.0, t0 + 34.4], dtype=np.float64)
        temp_v2 = np.array([120.0, 120.0, 120.0], dtype=np.float64)
        cyc2 = extract_cycle_telemetry(
            2, t0, t0 + 115.0, temp_t2, temp_v2, valve_t, valve_v, sp_t, sp_v,
            horizon_s=115, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        db2 = score_method_b(cyc2, env, cfg)
        self.assertTrue(db2.alarm)
        self.assertEqual(db2.first_alarm_sec, 35)

    def test_no_actual_pressure_no_pressure_drop_logic(self) -> None:
        """Setpoint drops must never trigger a pressure-drop alarm in A, B, T, or D."""
        cfg = _base_cfg()
        t0 = 2000.0
        temp_t = t0 + np.arange(-5.0, 350.0, 5.0)
        temp_v = np.full(len(temp_t), 60.0)
        valve_t = t0 + np.arange(-5.0, 350.0, 2.0)
        valve_v = np.full(len(valve_t), 12.0)
        # Severe Setpoint drop during 140-250s (would fire pressure drop if wrongly aliased)
        sp_t = t0 + np.array([-5.0, 0.0, 145.0, 150.0, 220.0, 340.0])
        sp_v = np.array([0.0, 16.5, 16.5, 2.0, 2.0, 0.0])
        cyc = extract_cycle_telemetry(
            1, t0, t0 + 340.0, temp_t, temp_v, valve_t, valve_v, sp_t, sp_v,
            horizon_s=340, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        env = {
            "heat_limit": np.full(350, 80.0),
            "valve_limit": np.full(350, 50.0),
            "fit_temp_median": np.full(350, 60.0),
        }
        da = score_method_a(cyc, env, cfg)
        db = score_method_b(cyc, env, cfg)
        dt = score_method_t(cyc, {"heat_limit": np.full(350, 80.0)}, cfg)
        self.assertFalse(da.alarm)
        self.assertFalse(db.alarm)
        self.assertFalse(dt.alarm)

    def test_cold_start_and_staleness_reset(self) -> None:
        """Staleness > 60s resets A/B/C/E/F; downtime resets C history to cold-start; stale valve triggers E fallback."""
        cfg = _base_cfg()
        t0 = 3000.0
        # Gap of 75s between t=10s and t=85s (> 60s TTL!) causes staleness at s=71..84
        temp_t = np.array([t0 + 10.0, t0 + 85.0, t0 + 92.0], dtype=np.float64)
        temp_v = np.array([120.0, 120.0, 120.0], dtype=np.float64)
        # Valve goes stale before t=85s (last valve sample at t=5s)
        valve_t = np.array([t0 + 5.0], dtype=np.float64)
        valve_v = np.array([12.0], dtype=np.float64)
        sp_t = np.array([t0 - 5.0, t0, t0 + 110.0])
        sp_v = np.array([0.0, 16.5, 16.5])
        cyc = extract_cycle_telemetry(
            1, t0, t0 + 110.0, temp_t, temp_v, valve_t, valve_v, sp_t, sp_v,
            horizon_s=110, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        self.assertGreater(cyc.temp_sparse_stale_sec + cyc.temp_break_stale_sec, 0)
        env = {"heat_limit": np.full(120, 80.0), "valve_limit": np.full(120, 50.0), "fit_temp_median": np.full(120, 65.0)}
        # At s=85, t=10s was cleared by staleness at s=71; s=92 has span 92-85=7 < 9 -> does NOT confirm at 92,
        # confirms at s=94 (94-85=9 with 2 samples at 85 and 92)!
        db = score_method_b(cyc, env, cfg)
        self.assertEqual(db.first_alarm_sec, 94)

        # In Method F, CUSUM after t=10s (S=5.0) MUST reset to 0 during staleness at s=71,
        # so at t=85 (S=5.0) and t=92 (S=10.0) max S = 10.0 (NOT 15.0!).
        model_e = {
            "x_mean": np.zeros(13),
            "x_std": np.ones(13),
            "intercept": 65.0,
            "coef": np.zeros(13),
            "sp_high_nom": 16.5,
            "sp_mid_ratio_nom": 0.73,
            "stage_res_median": {s: 0.0 for s in ("P1", "P2A", "P2B", "P3A", "P3B")},
            "stage_res_scale": {s: 10.0 for s in ("P1", "P2A", "P2B", "P3A", "P3B")},
        }
        de, df = score_cycle_e_and_f(
            cyc, valve_t, valve_v, env["fit_temp_median"], model_e, cfg,
            threshold_e=100.0, threshold_f=100.0,
        )
        self.assertAlmostEqual(df.cycle_score, 10.0, places=6)
        self.assertGreaterEqual(de.fallback_insufficient_history, 2)

        # Method C downtime reset triggers cold_start=True
        mc = {
            "window_k": 5,
            "min_history_cycles": 3,
            "warm_dev_median": np.zeros(120),
            "warm_dev_scale": np.ones(120),
            "cold_temp_median": np.full(120, 65.0),
            "cold_temp_scale": np.full(120, 2.0),
        }
        init_hist = [{"t_end": t0 - 100.0, "temp_trace": np.full(120, 65.0).tolist()} for _ in range(5)]
        decs_cold, _, _ = replay_method_c(
            [cyc], [True], [False], mc, cfg, threshold=1.0, initial_history=init_hist, initial_last_t_end=t0 - 100.0
        )
        self.assertTrue(decs_cold[0].cold_start)

    def test_rolling_window_uses_completed_past_cycles_only(self) -> None:
        """Future or unfinished overlapping cycles must never enter Method C rolling reference."""
        cfg = _base_cfg()
        cfg["replay"]["horizon_s"] = 120
        t0 = 5000.0
        temp_t = t0 + np.arange(0.0, 121.0, 10.0)
        temp_v = np.full(len(temp_t), 70.0)
        valve_t = t0 + np.arange(0.0, 121.0, 5.0)
        valve_v = np.full(len(valve_t), 10.0)
        sp_t = np.array([t0 - 5.0, t0, t0 + 120.0])
        sp_v = np.array([0.0, 16.5, 16.5])
        cyc0 = extract_cycle_telemetry(
            0, t0, t0 + 120.0, temp_t, temp_v, valve_t, valve_v, sp_t, sp_v,
            horizon_s=120, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        # Second cycle has wildly different temperature; must not affect cyc0!
        cyc1 = extract_cycle_telemetry(
            1, t0 + 150.0, t0 + 270.0, temp_t + 150.0, temp_v + 50.0,
            valve_t + 150.0, valve_v, sp_t + 150.0, sp_v,
            horizon_s=120, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        mc = {
            "window_k": 5,
            "min_history_cycles": 3,
            "warm_dev_median": np.zeros(121),
            "warm_dev_scale": np.ones(121),
            "cold_temp_median": np.full(121, 60.0),
            "cold_temp_scale": np.full(121, 2.0),
        }
        # Include 3 finished past cycles + 1 unfinished cycle (t_end > t0) with extreme 999 C
        init_hist = [
            {"t_end": t0 - 600.0, "temp_trace": np.full(121, 65.0).tolist()},
            {"t_end": t0 - 400.0, "temp_trace": np.full(121, 65.0).tolist()},
            {"t_end": t0 - 200.0, "temp_trace": np.full(121, 65.0).tolist()},
            {"t_end": t0 + 50.0, "temp_trace": np.full(121, 999.0).tolist()},
        ]
        decs_a, _, _ = replay_method_c(
            [cyc0, cyc1], [False, False], [False, False], mc, cfg,
            threshold=1.0, initial_history=init_hist, initial_last_t_end=t0 - 200.0,
        )
        decs_b, _, _ = replay_method_c(
            [cyc0], [False], [False], mc, cfg,
            threshold=1.0, initial_history=init_hist[:3], initial_last_t_end=t0 - 200.0,
        )
        self.assertAlmostEqual(decs_a[0].cycle_score, decs_b[0].cycle_score, places=9)
        self.assertAlmostEqual(decs_a[0].cycle_score, 5.0, places=6)

    def test_four_dim_gmm_grouping_direction_and_stage_extraction(self) -> None:
        """4D GMM must use 2D temp/valve marginal blocks with strict (+,+) gating and zero pressure."""
        rng = np.random.default_rng(42)
        c1 = rng.normal(loc=[65.0, 62.0, 12.0, 1.0], scale=[0.5, 0.5, 0.5, 0.1], size=(60, 4))
        c2 = rng.normal(loc=[72.0, 69.0, 18.0, 1.5], scale=[0.5, 0.5, 0.5, 0.1], size=(60, 4))
        x_fit = np.vstack([c1, c2])
        model = fit_gmm_4d(x_fit, floor=0.01, tol=1e-6, max_iter=500)
        self.assertTrue(model["converged"])
        self.assertAlmostEqual(float(model["weights"].sum()), 1.0, places=9)
        self.assertGreaterEqual(model["min_eigenvalue_full"], 0.01 - 1e-12)
        self.assertGreaterEqual(model["min_eigenvalue_blocks"], 0.01 - 1e-12)
        self.assertEqual(model["covs"].shape, (2, 4, 4))

        # Exact manual block check with identity covariance and zero mean
        unit_model = {
            "mean": np.zeros(4),
            "scale": np.ones(4),
            "means": np.zeros((1, 4)),
            "covs": np.eye(4)[None],
        }
        # Temp (+3, +4) -> d2 = 25; Valve (+5, -1) -> gated to 0 (not both > 0) => max = 25
        sc_both, grp_both = score_gmm_4d(np.array([[3.0, 4.0, 5.0, -1.0]]), unit_model)
        self.assertAlmostEqual(float(sc_both[0]), 25.0, places=9)
        self.assertEqual(grp_both[0], "temp")
        # Temp (+3, -1) -> 0; Valve (+2, +6) -> 40 => max = 40
        sc_v, grp_v = score_gmm_4d(np.array([[3.0, -1.0, 2.0, 6.0]]), unit_model)
        self.assertAlmostEqual(float(sc_v[0]), 40.0, places=9)
        self.assertEqual(grp_v[0], "valve")
        # Both groups have one negative entry => 0
        sc_zero, grp_zero = score_gmm_4d(np.array([[3.0, -1.0, -2.0, 6.0]]), unit_model)
        self.assertAlmostEqual(float(sc_zero[0]), 0.0, places=9)
        self.assertEqual(grp_zero[0], "none")

        # Stage extraction: valid two-stage setpoint succeeds, flat single-stage setpoint marked unscorable
        cfg = _base_cfg()
        ch_ok = _make_single_cycle_channels(1000.0, dur=420.0, rng=rng)
        vec, ok, reason, _ = extract_setpoint_stage_features(
            1000.0, 1420.0,
            ch_ok[TAG_TEMP][0], ch_ok[TAG_TEMP][1],
            ch_ok[TAG_VALVE][0], ch_ok[TAG_VALVE][1],
            ch_ok[TAG_PRESSURE_SETPOINT][0], ch_ok[TAG_PRESSURE_SETPOINT][1],
            cfg,
        )
        self.assertTrue(ok, reason)
        self.assertEqual(vec.shape, (4,))
        self.assertTrue(np.isfinite(vec).all())

        sp_flat_t = np.array([995.0, 1000.0, 1420.0])
        sp_flat_v = np.array([0.0, 16.5, 16.5])
        _, ok_bad, reason_bad, _ = extract_setpoint_stage_features(
            1000.0, 1420.0,
            ch_ok[TAG_TEMP][0], ch_ok[TAG_TEMP][1],
            ch_ok[TAG_VALVE][0], ch_ok[TAG_VALVE][1],
            sp_flat_t, sp_flat_v,
            cfg,
        )
        self.assertFalse(ok_bad)
        self.assertTrue(bool(reason_bad))

    def test_at_most_one_alarm_per_cycle_and_event_grouping(self) -> None:
        """Each cycle emits at most one alarm; 6-hour event grouping merges <=6h and splits >6h."""
        # Event grouping
        ids = group_positive_events([0.0, 3600.0, 21600.0, 43201.0, 50000.0], max_gap_sec=21600.0)
        self.assertEqual(ids, [1, 1, 1, 2, 2])

        # Calibration order statistic for n=253 at q=0.995 MUST be rank 253 (maximum)
        vals = np.arange(1.0, 254.0)
        thr, rank, n = calibrate_order_stat_threshold(vals, 0.995)
        self.assertEqual((thr, rank, n), (253.0, 253, 253))

        # Wilson CI sanity
        lo, hi = wilson_ci(0, 1939)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)

        # Multiple separate breach episodes in one cycle still yield one earliest alarm
        cfg = _base_cfg()
        t0 = 1000.0
        temp_t = t0 + np.arange(0.0, 300.0, 5.0)
        temp_v = np.full(len(temp_t), 60.0)
        temp_v[(temp_t >= t0 + 130.0) & (temp_t <= t0 + 160.0)] = 95.0
        temp_v[(temp_t >= t0 + 210.0) & (temp_t <= t0 + 260.0)] = 105.0
        valve_t = t0 + np.arange(0.0, 300.0, 2.0)
        valve_v = np.full(len(valve_t), 10.0)
        sp_t = np.array([t0 - 5.0, t0, t0 + 295.0])
        sp_v = np.array([0.0, 16.5, 16.5])
        cyc = extract_cycle_telemetry(
            5, t0, t0 + 295.0, temp_t, temp_v, valve_t, valve_v, sp_t, sp_v,
            horizon_s=295, max_hold_sec=60.0, setpoint_max_hold_sec=400.0, recording_break_gap_sec=120.0,
        )
        env = {"heat_limit": np.full(300, 80.0), "valve_limit": np.full(300, 50.0), "fit_temp_median": np.full(300, 60.0)}
        da = score_method_a(cyc, env, cfg)
        self.assertTrue(da.alarm)
        self.assertEqual(da.first_alarm_sec, 139)

    def test_evaluate_readonly_frozen_fingerprint_and_non_overwrite(self) -> None:
        """Evaluate must read frozen artifacts only, enforce config/input fingerprints, and never overwrite."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _build_synthetic_workspace(root)
            fit_res = run_fit_stage(cfg, root)
            run_dir = Path(fit_res["run_dir"])
            frozen_before = (run_dir / "frozen_model.json").read_text(encoding="utf-8")

            # Tampering with config must cause evaluate to fail
            bad_cfg = copy.deepcopy(cfg)
            bad_cfg["method_f"]["cusum_drift_k"] = 0.75
            with self.assertRaises(ValueError):
                run_evaluate_stage(bad_cfg, root)

            # Tampering with input file must cause evaluate to fail
            inv_path = root / cfg["inputs"]["cu308_inventory_audit"]
            orig_inv = inv_path.read_text(encoding="utf-8")
            inv_path.write_text(orig_inv + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_evaluate_stage(cfg, root)
            inv_path.write_text(orig_inv, encoding="utf-8")

            # Clean evaluate succeeds, preserves frozen_model.json byte-for-byte, and outputs unlabeled first
            eval_res = run_evaluate_stage(cfg, root)
            self.assertEqual((run_dir / "frozen_model.json").read_text(encoding="utf-8"), frozen_before)
            self.assertFalse(eval_res["retraining_performed"])
            self.assertTrue(eval_res["b_vs_a_audit"]["b_superset_of_a_fp_verified"])

            unlabeled = pd.read_csv(run_dir / "unlabeled_predictions.csv")
            self.assertNotIn("target_leak", unlabeled.columns)
            self.assertNotIn("meta_barcode", unlabeled.columns)
            for required_csv in ("comparison.csv", "events.csv", "false_alarms.csv", "coverage.csv"):
                self.assertTrue((run_dir / required_csv).is_file())
            self.assertTrue((run_dir / "verify.log").is_file())
            for fig_name in eval_res["figures"]:
                self.assertTrue((root / cfg["outputs"]["figures_dir"] / fig_name).is_file())

            # Second fit allocates a new run directory without overwriting original run_dir
            fit_res_2 = run_fit_stage(cfg, root)
            self.assertNotEqual(Path(fit_res_2["run_dir"]), run_dir)
            self.assertEqual((run_dir / "frozen_model.json").read_text(encoding="utf-8"), frozen_before)


if __name__ == "__main__":
    unittest.main()
