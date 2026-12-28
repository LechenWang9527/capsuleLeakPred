# Plan: Multi-Machine Telemetry Standardization and Canonical Wide Feature Tables

> Note for LingShuang: XiaoWang just dropped 5.3 GB of 1-second CSVs across five presses (including CU308 actual pressure and valve-less CUG02). Please audit our pre-flight findings on CU119 silent unload valves and CUG02 post-11/25 thermocouple faults before editing, then build all standardized caches and 1,043-column wide tables cleanly without touching frozen CU412/CU308 baselines.

## 0. Core Purpose and End-State Deliverable
- **Goal**: Standardize raw multi-machine telemetry (`CU109`, `CU119`, `CU308` Nov actual-pressure merge, `CU410`, `CUG02`) into clean per-machine interim Parquet channel caches and generate canonical **1,043-column wide feature tables** schema-identical to `data/processed/cu412_wide_features.parquet`, plus a combined 6-machine wide table (`CU412` + 5 new/upgraded presses), comprehensive audit JSON, and unit/regression tests.
- **Non-goals**: Do NOT train or tune any leak detection model, do NOT inspect or cherry-pick leak waveforms for threshold tuning on new machines, do NOT modify `data/raw/`, do NOT overwrite `data/processed/cu412_wide_features.parquet`, `data/interim/channels_cache/`, `data/interim/cu308/`, or `experiments/`, and do NOT run `git commit` or `git push`.

## 1. Ground-Truth Data Inventory and Pre-Flight Findings
Verified via read-only PyArrow inspection (`data/interim/batch_20261215_inventory_audit.json` and 1s waveform probes):
1. **New CSV batch (`data/raw/batch_20261215/`)**:
   - Format: row 1 title (`Hefei HH1`), row 2 header (`Workcenter,Tag,TimeStamp,QualityState,Value,Aggregate`), `MM/DD/YYYY HH:MM:SS:fff` in `Asia/Singapore` (UTC+8), fixed 1-second grid (`3,283,199` rows/tag spanning `2026-11-01 00:00:00.001` to `2026-12-08 23:59:58.001`, 0 bad timestamps, 0 out-of-order, 0 duplicates).
   - **Performance & Pandas-3 constraint**: Must parse CSVs via `pyarrow.csv` + `pyarrow.compute.strptime(..., unit="s")` (never Python row loops; avoid pandas 3.x `datetime64[us]` integer-division bugs).
   - **Duplicate file**: `CU109/CU109_TemperatureLeakyBladder_Actual_20261101-20261201.csv` is 100% identical to the prefix of `CU109/CU109_4tags_20261101-20261208.csv` (`2,678,399` rows verified); explicitly exclude in config.
   - **Extra tags**: `CU119_5tags` and `CU410_5tags` include `PercentageControlValveOpen_Actual` (non-target valve tag); ingest ONLY canonical 4 channels (`PressureInBladder_Actual`, `PercentageControlValveOpenPressureInBladder_Actual`, `TemperatureLeakyBladder_Actual`, `Barcode_Actual`).
   - **1s ZOH barcode trap**: Each barcode is ZOH-held across ~724–823 consecutive 1s rows, whereas `detect_complete_cycles` requires `hi - lo == 1` in `[t_start - 90, t_start + 60]`. Must compress non-empty `Good` barcode runs to transition-start timestamps (first timestamp of each consecutive identical barcode run).
   - **1s ZOH temperature cadence**: On `CU109`/`CU119`/`CU410`, ~92% of 1s temp rows repeat the previous value (`change_dt` median 10s); on `CUG02`, ~57% repeat (`change_dt` median 1s). Compressing consecutive identical `Good` temperature values within contiguous 1s runs (while preserving run starts and post-gap boundary points so `Bad` gaps remain explicit) preserves exact 1s ZOH wide-table equivalence and prevents downstream online detectors from counting fake 1s ZOH repeats. Keep `Pressure` and `Valve` `Good` rows (or gap-preserving transitions) so `Bad - Uncertain` outages remain detectable as recording breaks.
2. **Per-machine physical & quality specifics**:
   - **`CU109`**: 4 canonical tags, `3,584` unique barcodes, `8/8` FC60 `X/` matched. `466–476` `Bad - Uncertain` rows; 10 temp rows at `0.0 C` (`12/06`). Standard valve-lift unload bump (~27%).
   - **`CU119`**: 4 canonical tags (+1 extra valve tag to ignore), 100% `Good`, `3,372` unique barcodes, `9/9` `X/` + `2/2` `O/` matched. **Critical finding**: Across 100/100 checked cycles on `11/02`, `PercentageControlValveOpenPressureInBladder_Actual` stays `0.0%` throughout blowdown/unload (`0/100` lifts `>= 3%`), while `PressureInBladder_Actual` drops to `~0.04–0.05 bar` by `+13..19s`, hits `0.000 bar` around `+35..40s`, and shows a distinct pressure mini-bump (`0.052–0.158 bar`, p50 `0.100 bar`) around `+40..50s` before returning to `0.0 bar`. Unmodified `segmentation.py` fails on `CU119` because it aborts when `has_next_tire=True` and valve never lifts.
   - **`CU308` (Nov actual-pressure upgrade)**: Merge new `CU308_CU_CU_PressureInBladder_Actual_20261101-20261208.csv` (sliced to overlap `2026-11-01..2026-11-30`) with existing `data/raw/CU308/` XLSX channels (`Valve`, `Temp`, `Barcode`; keep `Setpoint` out of the canonical `Pressure` channel). `6/6` Nov `X/` events align cleanly with actual blowdown and unload bump. One contiguous `Bad - Uncertain` outage (`11/16 13:48` to `11/17 17:39`, 100,238 rows) does not overlap any `X/` event; must be treated cleanly as recording gap/break.
   - **`CU410`**: 4 canonical tags (+1 extra valve tag to ignore), `3,773` unique barcodes, `6/6` Nov–Dec `X/` matched (3 FC60 `O/` entries are `2026-10-23`, outside window). `400–421` `Bad - Uncertain` rows; 173 temp rows at `0.0 C` (`12/03`). Standard valve-lift unload bump (~10%).
   - **`CUG02`**: 3 tags (`Pressure`, `Temp`, `Barcode`; **no valve channel**, expected per domain owner), 100% `Good`, `3,360` unique barcodes, `13/13` `X/` matched (`2026-11-10` 13-tire chain). Pressure includes negative vacuum values down to `-1.0 bar` and clear shaping ramp + blowdown + unload pressure bump (`~0.17 bar`). **Temperature fault finding**: `11/01–11/24` is 100% clean, while `11/25–12/08` contains `3,118` rows `<= 0 C` (`-999.9` and `0.0`) and `30,149+` rows `> 200 C` (up to `999.9 C`), whereas `150–200 C` exhibits smooth continuous drift (`~0.1 C/s`) that may be real hot readings or thermocouple drift. Must audit the exact temp distribution/jump boundary during pre-flight and sanitize only clear physical sentinel faults (e.g., `<= 0 C` or `>= 220 C` / `250 C`, finalized after pre-flight distribution check) via config, never silently dropping cycles without recording fault counts in audit JSON.

## 2. Scope of Implementation
### A. New/Updated Modules & Configs
1. **Fast PyArrow CSV & Multi-Source Channel Ingestion (`src/capsule_leak_pred/data/multi_machine_io.py`, exported from `data/__init__.py`)**:
   - Read 1s `Hefei HH1` CSVs via `pyarrow.csv` + `pyarrow.compute` in `Asia/Singapore` (UTC+8).
   - Filter to `QualityState == "Good"` and canonical tag map (`Pressure`, `Valve`, `Temp`, `Barcode`), ignoring extra non-target tags and excluded duplicate files.
   - Compress `Barcode` ZOH runs to transition-start timestamps; compress `Temp` ZOH repeats within contiguous `Good` runs while preserving run starts and post-gap boundary samples; store `Pressure` and `Valve` `Good` rows cleanly in zstd Parquet under `data/interim/machines/<WC>/channels/`.
   - Apply configurable temperature sentinel sanitization (`temp_valid_min_c`, `temp_valid_max_c`), converting sentinel values to dropped/missing samples and recording exact per-machine, per-day removed counts in the machine inventory audit JSON.
   - Support `CU308` hybrid assembly: read `Pressure` from `batch_20261215/CU308` CSV (clipped to overlap with existing Nov XLSX span) and read `Valve`, `Temp`, `Barcode` from existing `data/raw/CU308/` XLSX (reusing existing `raw_io.py` parsing logic without mutating `data/interim/cu308/`).
   - Store standardized per-machine channel caches + `inventory_audit.json` under `data/interim/machines/<WC>/`.
2. **Backward-Compatible Segmentation & Feature Extraction Upgrades**:
   - **`src/capsule_leak_pred/data/segmentation.py`**:
     - Preserve **bit-for-bit identical** outputs for existing `CU412` (when valve channel is present and lifts normally).
     - Support **valve-absent mode (`has_valve=False`, e.g., `CUG02`)**: do not reject when `v_1s` is all-NaN (`v_shape = np.nan`); handle negative vacuum pressure cleanly (`p_norm <= zero_floor`); detect `P0_Shaping`, `P3B->P4A`, `Bump_Unload` (via pressure mini-bump after zero floor), and `P4B` boundary using normalized pressure.
     - Support **silent-unload-valve fallback (`CU119`)**: when valve is present (`v_1s` finite) yet stays `<= 0.5%` without any `>= 3%` unload lift in `[search_bump_lo, p4a_hi]`, fall back cleanly to the pressure mini-bump detector; if a cycle genuinely has no detectable unload bump, degrade cleanly (`has_unload_bump=False`, empty `Bump_Unload`, continuous `P4A`/`P4B` boundary) instead of returning `None` and dropping valid curing cycles. Record bump-detection mode (`valve_lift`, `pressure_fallback`, `none`) in diagnostics/audit (without adding extra columns to the 1,043-column wide parquet).
     - Fix timezone consistency in `segmentation.py` (`ZoneInfo(plant_timezone)` instead of OS-local `datetime.fromtimestamp` where applicable, preserving exact `CU412` strings since machine OS is UTC+8).
   - **`src/capsule_leak_pred/features/phase_sensor.py`**:
     - When `v_1s` is completely absent (all-NaN across the cycle/phase), emit `np.nan` for `valve_{phase}_switch_count` and `valve_{phase}_frequent_switch` (instead of false `0`s), so `CUG02`'s 228 valve columns are uniformly missing (`NaN`/`<NA>`).
   - **`src/capsule_leak_pred/features/table.py`**:
     - Guard the `CU412`-specific `2026-12-07 01:45` FC60 positive assertion in `join_fc60_labels` so it executes only when `CU412` rows are present in `merged` (`(merged["meta_workcenter"] == "CU412").any()`), while still validating zero-drop FC60 matching for every target workcenter in the current build.
     - Ensure nullable `Int32`/`Int8` casting for valve switch columns handles `<NA>` cleanly across `CUG02` and multi-machine concatenation while keeping identical Parquet physical types and exact **1,043-column** order matching `data/processed/cu412_wide_features.parquet`.
3. **Config, CLI Builder, Outputs & Tests**:
   - `configs/multi_machine.yaml`: declarative per-machine sources (`CU109`, `CU119`, `CU308`, `CU410`, `CUG02`, plus `CU412` reference parquet path), canonical tag suffixes, excluded duplicate files, temperature sentinel bounds, segmentation fallback parameters, and output paths.
   - `scripts/build_multi_machine_tables.py`: thin CLI orchestrating per-machine ingestion -> cycle detection & segmentation -> 1,043-col wide feature build -> FC60 join -> combined 6-machine wide table (`all_machines_wide_features.parquet`) -> `multi_machine_feature_schema.json` & `multi_machine_build_audit.json`. Supports `--machines` filter and `--force-rebuild` flag.
   - `tests/test_multi_machine_wide_tables.py`: comprehensive unit & regression tests covering:
     1. 1s `Hefei HH1` CSV ingestion, `Good`-only filtering, extra-tag exclusion, barcode ZOH run-start compression, temp ZOH compression with gap preservation, and sentinel sanitization.
     2. `CU308` hybrid actual-pressure merge (no leakage of `Setpoint` into `Pressure`, Nov overlap slicing).
     3. `CUG02` valve-absent segmentation with negative vacuum pressure and all 228 `valve_*` columns cleanly `NaN`/`<NA>` (never false `0` on switch counts).
     4. `CU119` silent-unload-valve pressure-bump fallback and graceful `has_unload_bump=False` handling.
     5. `CU412` zero-regression check (exact parity on synthetic/real fixtures and unchanged existing tests).
     6. Schema lock (exact 1,043 column names & order identical to `cu412_wide_features.parquet`) and privacy guard (no raw barcodes or raw `.xlsx` filenames in audit JSONs).

## 3. Pre-Flight Checks Required Before Editing Code
Before modifying `segmentation.py` or fixing sentinel thresholds, Codex must run quick read-only checks on the actual data and log results in `-enriched.md`:
1. Inspect `CU119` full 38-day release/bump amplitude & timing distribution (confirm pressure-bump fallback threshold and verify no false triggers on `CU109`/`CU410`/`CU308`/`CU412`).
2. Inspect `CUG02` temperature distribution in `[120, 1000] C` and `[-1000, 30] C` (histograms + step jumps) to justify exact `temp_valid_min_c` and `temp_valid_max_c` sentinel bounds.
3. Inspect `CUG02` pressure-only `P0_Shaping` and `Bump_Unload` timing across `11/01–12/08` (including the `11/10` 13-tire `X/` chain) to ensure `>= 98%` clean segmentation with zero dropped `X/` cycles.
4. Inspect `CU308` Nov `data/raw/CU308/` XLSX exact date range & channel alignment with `CU308_CU_CU_PressureInBladder_Actual_20261101-20261208.csv`, verifying `6/6` `X/` cycles are cleanly preserved and the `11/16–11/17` `Bad - Uncertain` outage does not corrupt adjacent cycles.

## 4. Acceptance Criteria (PASS / FAIL Gates)
Every gate must PASS on real output (verified in `-report.md`):
1. **Zero Regression**: All existing unit tests (`86/86`) + all new tests in `tests/test_multi_machine_wide_tables.py` pass (`0` failures, `0` skips). Existing `data/processed/cu412_wide_features.parquet`, `data/interim/channels_cache/`, `data/interim/cu308/`, and `data/raw/` remain untouched. Re-running segmentation/feature extraction on existing `CU412` yields exact match with frozen `cu412_wide_features.parquet`.
2. **Exact Schema Parity**: All 5 new/upgraded per-machine wide tables (`cu109`, `cu119`, `cu308`, `cu410`, `cug02`) and `all_machines_wide_features.parquet` have **exact 1,043 columns** in identical order to `cu412_wide_features.parquet`, `0` duplicate `(meta_workcenter, meta_barcode)` keys, and `0` `+/-inf` values in any predictor column.
3. **Complete FC60 Label Preservation**: Every in-window FC60 labeled tire is retained and correctly labeled in its wide table:
   - `CU109`: `8/8` `X/` (`target_leak == 1`)
   - `CU119`: `9/9` `X/`, `2/2` `O/`
   - `CU308`: `6/6` Nov `X/`
   - `CU410`: `6/6` Nov–Dec `X/`
   - `CUG02`: `13/13` `X/`
   - `CU412` (in combined table): `1/1` `X/`
   - Total in `all_machines_wide_features.parquet`: **`43` `target_leak == 1`** across 6 machines.
4. **High Segmentation Yield & Full Auditability**: `multi_machine_build_audit.json` reports per-machine raw rows, `Good` rows, sentinel-sanitized temp rows, unique barcodes, detected complete cycles, segmented cycles (and exact breakdown of `valve_lift` vs `pressure_fallback` vs `no_unload_bump` vs rejected reasons), date coverage, and missingness summary (confirming `CUG02` valve columns are 100% NaN/`<NA>`). Any cycle rejection rate `> 3%` on any machine must be root-caused and explained before sign-off.
5. **Repo Style & Privacy Compliance**: Zero emojis/kaomoji/decorative Unicode anywhere in code, configs, docs, logs, or reports; zero raw barcodes or sensitive raw `.xlsx` business filenames in JSON audits or `-report.md`.

## 5. Forbidden Zones and Constraints
- NEVER modify or overwrite anything in `data/raw/`, `data/interim/channels_cache/`, `data/interim/cu308/`, `data/processed/cu412_wide_features.parquet`, `data/processed/dataset_build_audit.json`, `data/processed/feature_schema.json`, or `experiments/`.
- NEVER touch `models/online_p4a.py`, `models/dual_p4.py`, `models/p4a_md.py`, `evaluation/`, or unrelated untracked files (`link.txt`, etc.).
- NEVER tune thresholds using leak labels or leak waveforms; segmentation and sentinel rules must be physically derived from normal-operation sensor mechanics.
- NEVER run `git commit` or `git push`.

## 6. Deliverables & Reporting
1. Write enriched plan to `docs/plans/2026-12-15-multi-machine-wide-tables-v1-enriched.md` before modifying source code (if pre-flight uncovers any blocker or major contradiction, STOP before editing and report).
2. Implement code, config, tests, run full build for all 5 machines + combined 6-machine table, and run full `pytest`.
3. Write detailed technical English report to `docs/plans/2026-12-15-multi-machine-wide-tables-v1-report.md` following `codex-dispatch` report template, including per-machine summary tables (rows, dates, cycle yield, bump mode breakdown, sentinel counts, FC60 label counts, file sizes, runtime, test counts, and exact pass/fail table against Section 4).
