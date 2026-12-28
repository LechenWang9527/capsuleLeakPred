# Plan: Step 1 Data Foundation Repair and Causal Wide Feature Table (v2, 2026-12-12)

## 0. Desk Note to Adjutant

Salvaged every timestamp bug, 394-line stop-without-bump drop, and zero-MAD trap so you do not burn a single token re-scanning 20 spreadsheets—keep your paws clean on `high` orchestration and put `Luna (max)` to work on the details.

## 1. Objective & Pass Criteria

Repair all verified defects in ingestion, cycle detection, 9-phase segmentation, and feature extraction across the 40-day `CU412` dataset, and productize a causal, multi-machine-ready `"1 (Workcenter, Barcode) = 1 row"` wide feature engineering pipeline under `src/capsule_leak_pred/`, `configs/`, and `scripts/`.

Quantitative pass criteria (all mandatory):

1. **Multi-Machine Parallel Cached Ingestion (`raw_io.py` + `configs/data.yaml`)**:
   - Recursively discover `.xlsx` workbooks under `data/raw/`, classify `timeseries` vs `fc60_labels` vs `corrupt` cleanly by zip/header schema, SHA-256 deduplicate files before XML parsing, parse valid files via `ProcessPoolExecutor` (~11-15 s cold vs ~175 s legacy), cache merged per-workcenter channels under `data/interim/channels_cache/` keyed by source manifest hash (warm hit `< 3 s` with exact row/dtype parity), and parse `FC60` (`294` rows across `114` workcenters) without extra packages.
   - **Fix verified 8-hour timestamp timezone bug**: `raw_io.py:95-98` uses `pd.Timestamp(s).timestamp()` (interprets naive ISO strings as UTC) while Historian `MM/DD/YYYY HH:MM:SS:fff` and Excel serial floats use naive local `datetime.timestamp()` (`+8 h` delta verified: `ISO - Hist = +8.0 h`). Unify naive ISO parsing cleanly (`to_pydatetime().timestamp()` when naive, preserving tz-aware timestamps) so `ISO == Historian == ExcelSerial` (`0.0 s` delta).
   - Preserve `load_raw_channels(...)` signature and default top-level scope so `scripts/validate_ratio_segmentation.py` and `scripts/plot_*.py` stay unbroken.
2. **Recording-Break & Stop-Without-Bump Segmentation (`segmentation.py` + `configs/segmentation.yaml`)**:
   - Reject pulses spanning Historian blackouts (`np.diff(p_t) > max_recording_gap_in_pulse_sec`, verified safe `120.0 s` since empirical normal in-pulse max hold is `43.018 s` vs `57,208 s` / `86,405 s` blackouts) and pulses exceeding `max_pulse_duration_sec` (`1800.0 s`).
   - Preserve `has_next_tire` / `next_gap_sec` on cycles immediately preceding a blackout (e.g., `2026-11-08 23:37:21`, `2026-11-30 23:36:39`, whose real next shaping pulse actually began before the blackout) by consulting raw `p_t[up_indices]` before rejecting incomplete pulses, while tagging the post-blackout resumed cycle (`2026-11-10 00:09:16`, `2026-12-01 16:02:45`) with `is_post_recording_break = True` and `is_post_downtime = True`.
   - Fix `segmentation.py:394` (`has_next=False` stop-without-unload-bump cycles at `2026-11-10 04:32:23` and `2026-11-15 03:24:38`, where exhaust pressure decayed cleanly to `<= zero_floor` but `v_max == 0.0%`): add `has_unload_bump: bool = True` on `CycleSegmentationResult`; when `has_next_tire == False` and zero floor is observed without valve lift `>= v_lift`, preserve exact `P0..P4A` (closing `P4A` cleanly at configurable fallback duration or post-zero settle without fabricating fake `Bump`/`P4B`), setting `has_unload_bump = False` so `B_*`/`P4B_*` features become clean `NaN` with `meta_has_unload_bump = False` instead of dropping the cycle (vital safety guard so emergency-stop leak cycles are never dropped). Achieve `>= 99.9%` retention across all `3,501` continuous complete pulses (`0` lost valid cycles).
3. **Causal Feature Engine & `"1 (Workcenter, Barcode) = 1 Row"` Wide Table (`src/capsule_leak_pred/features/` + `configs/features.yaml` + `scripts/build_feature_table.py`)**:
   - Fix intra-cycle lookahead leakage: replace `temp_{phase}_relative_to_cycle_min_mean_c` with `temp_{phase}_rel_to_prior_min_mean_c` (`P0..phase_k` causal min only), add `pressure_P4A_decay_to_zero_floor_s` (scale-invariant relative `<= zero_floor`), replace confounded `cross_compensation_index_pct_c_per_bar` with pure mechanical `cross_steady_valve_to_pressure_std_ratio`, add `P2A` thermal drop/rebound & `P4B` slope/early-rise metrics, and separate operational guardrails under `meta_*`.
   - Implement **label-free causal rolling median/MAD baselines** (`K in [5, 10, 20]`, `min_history: 3`, strictly `.shift(1)` within each continuous run resetting on `meta_is_post_downtime` or `meta_is_post_recording_break`). Fix the nested `.shift(1)` rolling MAD lag & zero-MAD explosion discovered locally (`K=5` produces `188..366` zero/near-zero MAD rows) by computing window-local `median(|w - median(w)|)` directly over each valid shifted window AND applying feature-unit scale floors (`mad_floor_by_group` / `configs/features.yaml`) so small sensor quantization does not trigger spurious z-spikes.
   - Join `FC60` by `(Workcenter, Barcode)` (`X/` -> `target_leak=1`, `O/` & unmatched -> `0`, `S/`/`R/` -> `-1` excluded from training), verify uniqueness on `(meta_workcenter, meta_barcode)`, and export `data/processed/cu412_wide_features.parquet`, `data/processed/feature_schema.json`, and anonymized `data/processed/dataset_build_audit.json`.
4. **Tests & Verification**:
   - Preserve all 4 tests in `tests/test_segmentation_invariance.py` and add comprehensive unit + anti-leakage tests in `tests/test_raw_io_and_features.py` (8-hour ISO/Historian/Serial timestamp parity, corrupt zip skip & multi-workcenter Parquet cache parity, cross-blackout split + pre-blackout `has_next` preservation, no-bump downtime cycle preservation, intra-cycle lookahead truncation check, causal rolling window-local MAD & scale-floor & reset test, `(Workcenter, Barcode)` uniqueness). Run full `unittest` and cold+warm `build_feature_table.py`.

## 2. Verified Pre-Flight Findings (Already Confirmed; Do NOT Re-Scan All 20 Workbooks)

- **Ingestion & `FC60`**: `20` valid distinct SHA-256 telemetry workbooks + `1` corrupt ~1.24 MB zip + `1` `FC60` workbook (`294` rows across `114` machines: `X/: 265`, `O/: 22`, `S/: 5`, `R/: 2`, `CU412`: `1` `X/` at `2026-12-07 01:45`). Parallel `.xlsx` parsing completes in `~11.2 s`.
- **Empirical edge cases (`3,505` numeric barcodes -> `3,503` raw detections)**:
  - `2` unbound numeric barcodes are genuine export boundary clips (`2026-11-01 00:00:44` lacks `45 s` pre-shaping margin per `segmentation.py:190`; `2026-12-09 15:47:20` truncated at end of export).
  - `2` cross-blackout phantom cycles (`2026-11-08 23:50:03` `87,442.8 s`, gap `86,405 s`; `2026-11-30 23:49:24` `58,287.9 s`, gap `57,208 s`). Inside all `3,499` valid pulses, `np.diff(p_t)` has `p50=1.017 s`, `p95=3.989 s`, `p99=7.994 s`, `max=43.018 s`.
  - `2` continuous `SEG_FAIL` cycles (`2026-11-10 04:32:23` `652.0 s`, `2026-11-15 03:24:38` `669.2 s`, both `has_next=False`) both fail at `segmentation.py:394`: exhaust pressure drops to `<= 0.0855 bar` (`<= zero_floor`), and `v_max == 0.0%` throughout `[dur+15, dur+150]`.
- **Patent & statistical grounding**: Patent literature (`US5417900A`, `US4221124A`, `WO2013157284A1`) reinforces retaining dual-mode exhaust/vacuum (`P4A/P4B`) thermal + pressure/valve decay indicators; time-series MAD literature confirms `1.4826 * MAD` (or `0.6745` numerator) requires explicit precision/scale floors (`max(scaled_mad, floor)`) and cold-start `min_periods` suppression.
- **Note on phase-scale causality**: Because `segmentation.py:259-277` computes `p_mid_ratio` over `[dur-50, dur-10]`, full 9-phase boundaries depend on pulse end `dur`. Phase-feature `available_at_phase` metadata is valid under given segmentation and must document `"computed post-pulse for phases <= P_k under offline phase segmentation; true in-cycle early alerts in Step 3 must check runtime boundary dependencies"`.

## 3. Delta from v1

- Replaced speculative Step 0 scan with verified measurements (timestamp 8 h ISO bug, `segmentation.py:394` `v_max=0%` waveform, `804/2836` pre-blackout `has_next` preservation, `43.018 s` max hold, `K=5/10/20` zero-MAD counts, `shift(1)` MAD lag bug).
- Enforced `Astra high` (strict Macro-Controller, `<= 4-6` orchestration turns) + `Luna max` (all codebase inspection, design verification, implementation, tests).

## 4. Allowed Write Scope

Same as v1: `configs/{data,segmentation,features}.yaml`, `src/capsule_leak_pred/{data,features,utils}/`, `scripts/build_feature_table.py`, `tests/{test_segmentation_invariance.py,test_raw_io_and_features.py}`, `data/{interim,processed}/` runtime outputs, `docs/plans/2026-12-12-data-foundation-and-features-v2-{research,enriched,report,verify}.*`. Strictly keep `data/raw/` READ-ONLY and do NOT alter `reports/`, `docs/plans/2026-12-11-*`, `scripts/validate_ratio_segmentation.py`, or `scripts/plot_*.py`.

## 5. Forbidden Zones & Constraints

- Strictly READ-ONLY `data/raw/`. No `git commit`, `git push`, or `pip install`.
- Explicit UTF-8 (`encoding="utf-8"`) everywhere, propagated verbatim to every `Luna (max)` subagent.
- Strict privacy (`AGENTS.md`): ZERO raw `.xlsx` filenames, ZERO numeric barcode strings, ZERO personal filesystem paths in tracked code/configs/tests/reports. ZERO emojis/emoticons.
- Two-stage execution rule:
  - **Round 1 (`-s read-only`)**: `Luna (max)` validates module contracts, pins exact implementation specs (`mad_floor` defaults, `no_unload_bump` `P4A` closing rule, parquet cache key, schema fields), and returns `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-research.md` for Hakimi approval.
  - **Round 2 (`-s workspace-write`, after Hakimi approval)**: `Luna (max)` implements, tests, runs cold+warm builds, and `Astra (high)` verifies diff/outputs and writes `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-report.md`.

## 6. Subagent Dispatch Budget (`Astra high` Macro-Controller + `Luna max` Workers)

- `gpt-6.3-astra` (`reasoning high`) ONLY orchestrates, checks contracts/anti-leakage, runs minimal `git diff --stat` / summary checks, and writes reports (`<= 4-6` coordinator turns).
- ALL codebase reading, edge verification, coding, test writing, and verification runs MUST go to disjoint `gpt-6-luna` workers (`reasoning_effort="max"`, `fork_turns="none"`), single writer per file:
  - **Round 1**: 1–2 `Luna (max)` workers verify exact code touchpoints in `raw_io.py`, `segmentation.py`, `features.py`, and finalize the concrete spec (`mad_floor`, `has_unload_bump=False` behavior, cache contract, test cases) without touching repo files.
  - **Round 2**: Disjoint `Luna (max)` writers for (1) `data/` + `configs/{data,segmentation}.yaml`, (2) `features/` + `configs/features.yaml` + `scripts/build_feature_table.py`, (3) `tests/` + full test & end-to-end build runs (`-verify.log`).

## 7. Verification Commands (Round 2)

- `E:\apps\Python\python.exe -m unittest discover -s tests -v`
- `E:\apps\Python\python.exe scripts/build_feature_table.py --force-rebuild-cache` (cold timing + build)
- `E:\apps\Python\python.exe scripts/build_feature_table.py` (warm cache timing + byte-exact row/col parity)
- Import & syntax compatibility check on `scripts/validate_ratio_segmentation.py` and `scripts/plot_leak_case_comparison.py` (`py_compile` + verify `load_raw_channels(Path("data/raw"))` backward compat)
- Programmatic Parquet/JSON verification on `data/processed/cu412_wide_features.parquet`, `feature_schema.json`, and `dataset_build_audit.json`
- `git --no-optional-locks status --short --untracked-files=all` & `git --no-optional-locks diff --stat`

## 8. Report Requirement

- **Round 1 (`-v2-research.md`)**: Concise technical English concrete spec ready for Hakimi review & approval (exact per-file API/contract decisions, `no_unload_bump` rule, `mad_floor` numeric table/rule, schema column breakdown, remaining questions/options if any, Subagent Log, `<=2` sentence Break-Room Note).
- **Round 2 (`-v2-report.md`)**: Standard `report-template.md` dense technical English execution & verification report (`-verify.log` for full unittest/build logs).
