# Plan: Step 1 Data Foundation Repair and Causal Wide Feature Table (v1, 2026-12-12)

## 0. Desk Note to Adjutant

Left you a fresh bowl of warm broth by the GPU rack—now tighten up `raw_io`, stop stitching across 24-hour Historian blackouts, and build a leak-free wide table that survives multi-machine rollout without flinching.

## 1. Objective

Repair all data-ingestion and pulse-segmentation defects identified across the 40-day `CU412` dataset and productize a causal, multi-machine-ready `"1 (Workcenter, Barcode) = 1 row"` wide feature engineering pipeline under `src/capsule_leak_pred/`, `configs/`, and `scripts/`.

Success criteria (all mandatory):

1. **Unified, Parallel, Multi-Machine Ingestion (`raw_io.py`)**: Recursively discover Historian `.xlsx` telemetry workbooks under `data/raw/`, identify timeseries vs `FC60` label workbooks by header schema, deduplicate identical workbooks by SHA-256, safely skip corrupt/truncated `.xlsx` zips with structured warnings (never crashing), support parallel parsing (`ProcessPoolExecutor`) plus SHA-256-keyed Parquet caching under `data/interim/`, group cleanly by `Workcenter`, and preserve backward-compatible `load_raw_channels(...)` behavior for existing EDA scripts.
2. **Recording-Break-Safe Segmentation (`segmentation.py`)**: Fix `detect_complete_cycles` so it never pairs a rising edge before a multi-hour Historian recording break with a falling edge after the break (`~87,442.8 s` and `~58,287.9 s` phantom cycles), propagate explicit `is_post_recording_break` metadata, audit the remaining 4 edge cases (2 continuous `SEG_FAIL` cycles at `~652.0 s` and `~669.2 s`, plus 2 numeric barcodes without a complete cycle), and implement a general physical fix if warranted.
3. **Causal `"1 (Workcenter, Barcode) = 1 Row"` Wide Feature Table (`src/capsule_leak_pred/features/` + `scripts/build_feature_table.py`)**: Output `data/processed/cu412_wide_features.parquet`, `data/processed/feature_schema.json`, and `data/processed/dataset_build_audit.json` with:
   - Strictly causal intra-cycle features (fix `cycle_min` lookahead leakage so every `available_at_phase = P_k` feature uses history only up to `P_k` end, and remove confounded composite `cross_compensation_index` in favor of clean mechanical coupling `cross_steady_valve_to_pressure_std_ratio`);
   - Explicit separation between physical sensor features, strictly causal rolling normal baselines (`K in [5, 10, 20]`, label-free median/MAD, resetting on downtime/recording break), `FC60` quality targets/classes, and non-sensor guardrail/metadata (`meta_*`) columns;
   - Exact row uniqueness on `(meta_workcenter, meta_barcode)` and verified join of the confirmed `CU412` `FC60 X/` leak (`2026-12-07 01:45`).
4. **Full Automated Verification (`tests/`)**: Preserve all 4 existing tests in `tests/test_segmentation_invariance.py`, add unit and anti-leakage regression tests covering ingestion, gap splitting, lookahead truncation, rolling baseline reset, and row uniqueness, pass all tests cleanly, and run `scripts/build_feature_table.py` end-to-end.

## 2. Verified Context & Constraints

- **Runtime environment**: `E:\apps\Python\python.exe` (Python 3.12.10). Installed core libraries: `numpy`, `pandas`, `pyarrow`, `PyYAML`, `lxml`, `pymupdf`. Note: `openpyxl`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn` are NOT installed; parse `.xlsx` via stdlib `zipfile` + `xml.etree.ElementTree` (or `lxml`) and keep dependencies within installed packages + stdlib.
- **Repository & style (`AGENTS.md`)**:
  - Strictly NO emojis, emoticons, decorative Unicode symbols, ASCII art banners, or ANSI color in code, logs, docs, reports, or test output.
  - Standard library `logging` with timestamp, level, module name, and concise message.
  - All hyperparameters, thresholds, paths, and feature switches externalized to `configs/` YAML files.
  - Explicit UTF-8 (`encoding="utf-8"`) for all text file I/O on Windows.
- **Data security & privacy (`AGENTS.md` Sections 3 & 5)**:
  - `data/raw/` is strictly READ-ONLY. Do NOT move, rename, delete, or overwrite any file under `data/raw/`. (There are duplicated workbooks across top-level vs subdirectory, 1 truncated ~1.24 MB zip file, and 1 `FC60` workbook; code must handle all of them safely in-place.)
  - Never write raw business `.xlsx` filenames, specific tire barcode strings, or personal filesystem paths into Git-tracked files (`src/`, `configs/`, `scripts/`, `tests/`, or `docs/plans/*-report.md`). Reference edge cases by cycle timestamp, sequence index, anonymized hash, or aggregate counts in tracked reports.
- **Known prior bugs to inspect & resolve**:
  - `src/capsule_leak_pred/data/raw_io.py`: Non-recursive `glob("*.xlsx")`, crashes on corrupt zip, does not extract `Workcenter` dynamically or strip `<Workcenter>_CU_<...>_` prefix robustly, single-threaded (~175 s per full parse).
  - `src/capsule_leak_pred/data/segmentation.py`: `detect_complete_cycles` pairs `up_indices` / `down_indices` across Historian recording breaks (`2026-11-08 23:50:03` ~87,442.8 s; `2026-11-30 23:49:24` ~58,287.9 s). Two continuous cycles (`2026-11-10 04:32:23` ~652.0 s, `has_next=False`; `2026-11-15 03:24:38` ~669.2 s, `has_next=False`) fail `segment_cycle_phases`, and 2 numeric barcode observations have no complete cycle.
  - `docs/archive/stage1_3_foundation/2026-12-11-feature-importance-evaluation-v1-artifacts/features.py`: Reference prototype extracted 257 features, but `temp_{phase}_relative_to_cycle_min_mean_c` leaked the full-cycle minimum (through `P4B`) backward into early phases `P0..P4A`, lacked causal multi-cycle rolling baselines, lacked guardrail `meta_*` columns and `Workcenter`/`Barcode` keys, and depended on monkey-patching `raw_io.Path`. Keep `2026-12-11-*` plan artifacts untouched.

## 3. Revision Delta

None (`v1`).

## 4. Allowed Modification Scope

Create or edit ONLY:

- `configs/data.yaml` (new)
- `configs/segmentation.yaml` (minimal additive params for recording-break guardrails and any validated segmentation edge-case refinement)
- `configs/features.yaml` (new)
- `src/capsule_leak_pred/data/__init__.py`
- `src/capsule_leak_pred/data/raw_io.py`
- `src/capsule_leak_pred/data/segmentation.py`
- `src/capsule_leak_pred/features/__init__.py`
- `src/capsule_leak_pred/features/phase_features.py` (new)
- `src/capsule_leak_pred/features/causal_baseline.py` (new)
- `src/capsule_leak_pred/features/label_joiner.py` (new)
- `src/capsule_leak_pred/features/wide_table.py` (new)
- `src/capsule_leak_pred/utils/__init__.py` (optional logging/config helpers if reused across modules)
- `scripts/build_feature_table.py` (new)
- `tests/test_segmentation_invariance.py` (additive tests only; keep existing 4 tests untouched and passing)
- `tests/test_raw_io_and_features.py` (new)
- `data/interim/` and `data/processed/` caches and build outputs (`.gitignored` at runtime)
- `docs/plans/2026-12-12-data-foundation-and-features-v1-enriched.md` (optional Step 0 enrichment output)
- `docs/plans/2026-12-12-data-foundation-and-features-v1-report.md` (mandatory final engineering report)

## 5. Forbidden Zones & Guardrails

- Strictly DO NOT modify, move, rename, or delete anything under `data/raw/`.
- Strictly DO NOT edit or delete `reports/`, `docs/plans/2026-12-11-*`, `docs/archive/handoffs/HANDOFF_TO_GPT.md`, or existing EDA scripts under `scripts/` (`validate_ratio_segmentation.py`, `plot_*.py`).
- Verify backward compatibility of existing EDA scripts' imports from `capsule_leak_pred.data` (`py_compile` / dry import check, and regression invariance on existing test suite).
- Strictly DO NOT run `git commit`, `git push`, or `pip install`.
- Do NOT apply one-off hardcodes (e.g., timestamp overrides or magic per-cycle branches) to force edge cases to pass.
- Do NOT write raw filenames or raw barcode strings into any tracked `.md` report or code comment.

## 6. Subagent Dispatch Budget (`Astra high` Macro-Controller + `Luna max` Workers)

`gpt-6.3-astra` (`reasoning high`) MUST act strictly as the high-level Commander/Reviewer (minimal coordination turns: plan splitting, cross-checking, final reporting) and MUST NOT run multi-turn Python diagnostics, sequential web searches, or bulk file reads/edits directly. Delegate ALL codebase scans, empirical checks, `web_search`, implementation edits, test authoring, and verification runs to disjoint `gpt-6-luna` workers with `reasoning_effort="max"` MANDATORY (`fork_turns="none"`), keeping a single writer per file.

## 7. Phased Execution Steps

### Step 0: Implementation Research, Pre-Flight Audit & Clarification Gate (MANDATORY STOP BEFORE CODE EDITS)

Do NOT rush directly into writing implementation code. Complete a concrete **Implementation Research & Technical Grounding** pass first:
1. Inspect `raw_io.py`, `segmentation.py`, `scripts/validate_ratio_segmentation.py`, `scripts/plot_leak_case_comparison.py`, and `docs/archive/stage1_3_foundation/2026-12-11-feature-importance-evaluation-v1-artifacts/features.py`, and run targeted diagnostics on `data/raw/` to verify:
   - Empirical distribution of `np.diff(p_t)` (Historian deadband hold intervals) INSIDE valid normal cycles (`3,498` cycles) vs true recording breaks (`11/08->11/10`, `11/30->12/01`), so the recording-break threshold in `configs/segmentation.yaml` never splits legitimate flat-hold cycles.
   - Exact root cause of the two `SEG_FAIL` cycles (`2026-11-10 04:32:23` ~652.0 s, `2026-11-15 03:24:38` ~669.2 s; both `has_next=False`) and the two unmatched numeric barcodes.
   - Exact `FC60` workbook header/value types (`Anom.c.`, `Cls.`, `Cav.`, `BC`, `Curing Time`, `Timest.`) and how multi-machine `<Workcenter>_CU_<...>_` tag prefixes map cleanly to `Workcenter`.
2. Research exact implementation methods (using codebase evidence plus `web_search` where enabled for best practices on streaming XML `.xlsx` parsing with `ProcessPoolExecutor` on Windows, Parquet schema/manifest caching, industrial time-series causal MAD baselines, and phase-boundary fallback design). Pin down concrete formulas, threshold choices, edge-case behavior, and rejected alternatives.
3. **Mandatory Escalation / Stop Gate**:
   - If you run in **Research-First Gate mode** (or if ANY plan assumption fails, OR ANY concrete implementation mechanism, parameter choice, or edge-case resolution remains uncertain, ambiguous, or insufficiently grounded without further domain/web research by Hakimi and XiaoWang): **DO NOT edit any source/config/test files**. Write all verified diagnostics, researched implementation options (with pros/cons), and exact open questions needing Hakimi's research/decision into `docs/plans/2026-12-12-data-foundation-and-features-v1-report.md` (status: `NEEDS_DESIGN_CLARIFICATION` or `HALTED_ON_MAJOR_ISSUES`) and return immediately.
   - Proceed into Steps 1-4 ONLY when explicitly operating in execution mode AND every implementation tactic is concrete, verified, and zero-ambiguity (documented in `docs/plans/2026-12-12-data-foundation-and-features-v1-enriched.md`).

### Step 1: Milestone 1 — Multi-Machine, Parallel, Cache-Backed Raw Ingestion (`raw_io.py` + `configs/data.yaml`)

1. Create `configs/data.yaml` defining raw discovery rules (`recursive: true`, `include_glob: "*.xlsx"`, exclude patterns / schema sniffing, `corrupt_file_policy: "warn_and_skip"`, `cache_dir: "data/interim/channels_cache"`, `max_workers`, canonical tag suffixes, `fc60` column mapping & status codes).
2. Enhance `src/capsule_leak_pred/data/raw_io.py`:
   - Inspect each `.xlsx` safely (`zipfile.is_zipfile`, check worksheet existence and row-1 header columns):
     - Classify cleanly into `timeseries`, `fc60_labels`, or `corrupt_or_unknown` (never treat corrupt truncated zip as fatal when `warn_and_skip` is active; return/log structured ingestion audit with file count, SHA-256 prefix, byte size, classification, and exception type).
   - Compute content SHA-256 of valid `timeseries` `.xlsx` files and deduplicate identical files BEFORE XML parsing.
   - Parse unique valid `timeseries` `.xlsx` files in parallel (`ProcessPoolExecutor`, configurable worker count) via streaming XML (`zipfile` + `xml.etree.ElementTree` / `lxml`).
   - Support arbitrary `Workcenter` values dynamically (extract `Workcenter` column and strip `<Workcenter>_CU_<...>_` prefix or match suffix against canonical channel names: `PressureInBladder_Actual`, `PercentageControlValveOpenPressureInBladder_Actual`, `TemperatureLeakyBladder_Actual`, `Barcode_Actual`).
   - Group timeseries channels by `Workcenter`, concatenate cleanly, deduplicate identical `(tag, TimeStamp)` observations deterministically, and sort monotonically by `t_sec`.
   - Save and load Parquet cache under `data/interim/channels_cache/` keyed by SHA-256 manifest of active valid source files + relevant parsing config hash; verify cache hit matches cold parse row counts and dtypes.
   - Add `load_workcenter_channels(...) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], Dict[str, Any]]` (returning workcenter-keyed channel dicts + anonymized ingestion audit) and `load_fc60_labels(...) -> pd.DataFrame`.
   - **Preserve `load_raw_channels(raw_dir, target_tags=..., good_quality_tokens=..., ...)` signature and return type (`Dict[str, pd.DataFrame]`)** so `scripts/validate_ratio_segmentation.py`, `scripts/plot_*.py`, and existing callers remain unbroken. (Document exact default scope clearly, e.g., `workcenter="CU412"` or recursive SHA-deduped default verified against existing script expectations.)

### Step 2: Milestone 2 — Recording-Break-Safe Segmentation & Edge-Case Resolution (`segmentation.py` + `configs/segmentation.yaml`)

1. Add explicit configurable thresholds to `configs/segmentation.yaml`:
   - `max_recording_gap_in_pulse_sec`: threshold informed by Step 0 audit (strictly above legitimate Historian flat-hold deadband intervals inside cycles, strictly below multi-minute/multi-hour export blackouts).
   - `max_pulse_duration_sec`: sanity upper bound on continuous curing pulse duration (e.g., `1800.0` s) so broken tails never pass.
2. Update `CompleteCycle` and `detect_complete_cycles` in `src/capsule_leak_pred/data/segmentation.py`:
   - Add `is_post_recording_break: bool = False` (defaulted for backward compatibility with existing callers/tests!).
   - Reject any candidate `[t_start, t_end]` pair whose underlying pressure timestamps contain a step `diff(p_t) > max_recording_gap_in_pulse_sec` OR exceed `max_pulse_duration_sec`. Advance cleanly without cross-gap stitching, log/record reason in an optional audit structure (`detect_complete_cycles_with_audit` or attached stats), and mark the next valid cycle after the break with `is_post_recording_break = True` (and `is_post_downtime = True`).
3. Resolve (if general and physically principled) the two continuous `SEG_FAIL` edge cases found in Step 0 (`has_next=False` ~652 s / ~669 s cycles): e.g., if failure stems from trailing `has_next=False` boundary/plateau fallback edge conditions, handle via config-driven boundary logic and verify all 4 existing tests in `test_segmentation_invariance.py` + all prior valid cycles still preserve expected phase boundaries. If a case is genuinely unsegmentable malformed PLC behavior, document why cleanly in audit rather than loosening criteria artificially.

### Step 3: Milestone 3 — Causal Feature Engine & `"1 (Workcenter, Barcode) = 1 Row"` Wide Table Builder

1. Create `configs/features.yaml` controlling:
   - Input/output paths (`data/processed/cu412_wide_features.parquet`, `data/processed/feature_schema.json`, `data/processed/dataset_build_audit.json`);
   - Phase feature extraction parameters (temperature/pressure/valve/cross features, causality phase mapping);
   - Rolling normal baseline parameters (`windows: [5, 10, 20]`, `min_history: 3`, `mad_eps: 1e-3`, `reset_on_downtime: true`, `reset_on_recording_break: true`, list of target high-signal physical features to compute causal deltas and robust causal z-scores for);
   - `FC60` label mapping (`positive_cls: ["X/"]`, `hard_negative_cls: ["O/"]`, `gray_cls: ["S/", "R/"]`, `target_anom_code: "60"`).
2. Implement `src/capsule_leak_pred/features/phase_features.py`:
   - Extract clean, deduplicated per-phase statistics across `P0, P1, P2A, P2B, P3A, P3B, P4A, B (Bump), P4B` plus `steady` (`P2B`) stability and `cross_*` couplings, anchored on `docs/archive/stage1_3_foundation/2026-12-11-feature-importance-evaluation-v1-artifacts/features.py` semantics.
   - **Fix intra-cycle lookahead & spurious coupling**: replace `temp_{phase}_relative_to_cycle_min_mean_c` with `temp_{phase}_rel_to_prior_min_mean_c` using ONLY minimum temperature observed from `P0` start up to the end of that phase (`<= phase_end`); replace confounded `cross_compensation_index_pct_c_per_bar` (which multiplied `|temp_P4A_rise|` into valve/pressure variance) with clean purely mechanical `cross_steady_valve_to_pressure_std_ratio` (`valve_steady_std_pct / max(pressure_steady_std_bar, eps)` plus `_defined` flag); and record explicit `available_at_phase` metadata for every feature column (`P0`, ..., `P4B`, or `post_cycle` for metadata).
   - Separate non-sensor/operational attributes under explicit `meta_*` columns (`meta_workcenter`, `meta_barcode`, `meta_cycle_seq`, `meta_t_cure_start`, `meta_t_cure_end`, `meta_start_dt`, `meta_cycle_duration_sec`, `meta_prev_gap_sec`, `meta_next_gap_sec`, `meta_has_next_tire`, `meta_is_post_downtime`, `meta_is_post_recording_break`, `meta_vacuum_capped_by_stop`, `meta_phase_dur_*`, `meta_segmentation_ok`). Mark `meta_next_gap_sec` and `meta_has_next_tire` as `post_cycle` (non-causal for in-cycle alarms) in `feature_schema.json`.
3. Implement `src/capsule_leak_pred/features/causal_baseline.py`:
   - Strictly causal, **label-free** rolling normal baseline per `Workcenter` ordered chronologically by `meta_t_cure_start`:
     - Uses ONLY strictly preceding cycles (`< i`, `.shift(1)`) within the current continuous run since the latest `meta_is_post_downtime` or `meta_is_post_recording_break` reset.
     - Computes `meta_cycles_since_downtime` and per-window `roll_median_K_<feat>`, `roll_mad_K_<feat>`, `delta_rollK_<feat>`, and `rz_rollK_<feat>` using robust median and scaled MAD (`1.4826 * median(|x - median|)`) so single outliers do not distort normal reference and ZERO `FC60` inspection labels peek into production features. When fewer than `min_history` prior cycles exist in the continuous run, set rolling derivatives cleanly to `NaN` with `meta_roll_count_K` explicit.
4. Implement `src/capsule_leak_pred/features/label_joiner.py` and `wide_table.py`:
   - Join `FC60` records on `(meta_workcenter, meta_barcode)` (normalized stripped uppercase workcenter + digit-only string barcode).
   - Assign `target_leak` (`1` for `X/`, `0` for `O/` or unmatched normal, `-1` for `S/`/`R/` gray zone), `meta_qc_class` (`"X/"`, `"O/"`, `"S/"`, `"R/"`, `"UNMATCHED_NORMAL"`), plus `meta_qc_anom_code`, `meta_qc_curing_time`, `meta_qc_vi_timest`, `meta_qc_grade`.
   - Enforce `"1 (Workcenter, Barcode) = 1 row"` uniqueness (log and resolve or assert per policy if any duplicate barcode exists, and verify zero duplicate `(meta_workcenter, meta_barcode)` rows in final parquet).
   - Export `data/processed/cu412_wide_features.parquet`, `data/processed/feature_schema.json`, and anonymized `data/processed/dataset_build_audit.json`.
5. Implement thin CLI `scripts/build_feature_table.py` tying Steps 1-3 together via config files and stdlib `logging`.

### Step 4: Tests & Full End-to-End Verification

1. Keep all 4 existing tests in `tests/test_segmentation_invariance.py` intact and passing.
2. Add comprehensive test suite `tests/test_raw_io_and_features.py`:
   - Multi-workcenter + nested subdirectory `.xlsx` ingestion, SHA-256 file dedup, corrupt `.xlsx` warning & graceful skip, Parquet cache round-trip parity, and `FC60` XML parsing.
   - Cross-gap pulse rejection test (`detect_complete_cycles` refuses to stitch across Historian blackout and flags `is_post_recording_break`).
   - Anti-leakage intra-cycle truncation test: perturb future phases (`P4B`) by `-30 C` and assert all features flagged `available_at_phase <= P4A` match bit-for-bit.
   - Anti-leakage cross-cycle baseline test: perturb cycle `i+1` or insert downtime reset and verify cycle `i`'s rolling features remain unchanged while post-downtime cycle resets `meta_cycles_since_downtime == 0`.
   - Label join & `"1 (Workcenter, Barcode) = 1 row"` uniqueness test covering `X/`, `O/`, `S/`, `UNMATCHED_NORMAL`.
3. Execute verification commands cleanly after final edits:
   - `E:\apps\Python\python.exe -m unittest discover -s tests -v`
   - `E:\apps\Python\python.exe scripts/build_feature_table.py` (cold build & verify warm cache run speed and identical output)
   - Import/syntax check on existing `scripts/validate_ratio_segmentation.py` and `scripts/plot_leak_case_comparison.py` (and confirm `load_raw_channels` compatibility).
   - Programmatic check on `data/processed/cu412_wide_features.parquet`: row count, unique `(meta_workcenter, meta_barcode)` count, label counts (`1` leak row matched on `2026-12-07 01:45`), zero `inf`, finite physical sensor features, expected `NaN` count ONLY on initial post-downtime `roll` warm-up rows, and `feature_schema.json` completeness.

## 8. Final Report Requirements

Write a dense, strictly factual engineering report (and <= 2-line closing reply to Chief Engineer at the bottom) to `docs/plans/2026-12-12-data-foundation-and-features-v1-report.md` using UTF-8 with ZERO emojis/emoticons and ZERO raw `.xlsx` filenames or tire barcode strings:

1. **Pre-Flight Audit Summary**: Empirical `np.diff(p_t)` distribution inside normal cycles vs breaks, root cause of the 6 prior edge-case anomalies, and chosen thresholds.
2. **Implemented Architecture & Files Modified**: Exact module paths, functions, and config keys added/updated.
3. **Dataset Build & Ingestion Verification**: Cold vs warm cache runtime, files discovered/deduped/skipped, workcenter counts, cycle detection & segmentation pass rate (continuous vs boundary-truncated), `(Workcenter, Barcode)` row count, and `FC60` label join breakdown (`1` vs `0` vs `-1`).
4. **Anti-Leakage & Causality Checks**: Verification results for intra-cycle truncation test, causal rolling baseline reset/label-blindness check, and feature schema count breakdown (`phase_sensor`, `causal_delta`, `meta`, `label`).
5. **Command & Test Results**: Exact commands run after final edit, pass/fail status, and test count.
6. **Backward Compatibility & Residual Risks**: Impact on existing `scripts/*.py` and remaining limitations / Step 2 handoff notes.
