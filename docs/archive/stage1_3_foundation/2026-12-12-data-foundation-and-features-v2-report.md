# Execution Report: Data Foundation and Causal Wide Features (Plan v2)

## 1. Verdict

**PARTIAL**. All functional acceptance checks passed. The measured forced cold ingest took 22.512 s against the approximate 11-15 s target. This is the sole outstanding performance gate. The restart verification used a warm cache.

The delivered table has 3,501 unique cycle keys, 1,022 predictors, 20 excluded metadata fields and one target. Both stopped cycles were recovered. All 16 tests passed.

Enriched plan: `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-enriched.md`.

## 2. Pre-flight Audit, Implementation Research & Plan Enrichment

**CLEAN_AND_GROUNDED** for implementation. The approved v2 research sections 3-9 and the three approval additions govern this build. Round 2 used the existing research, with no new external queries. Its method references cover [local and offset-aware timestamps](https://docs.python.org/3/library/datetime.html#datetime.datetime.timestamp), [process pools](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ProcessPoolExecutor), [atomic replacement](https://docs.python.org/3/library/os.html#os.replace), [median absolute deviation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html) and [join validation](https://pandas.pydata.org/docs/reference/api/pandas.merge.html). No SciPy runtime dependency was introduced.

| Pre-flight proposition | Evidence and resolution |
| --- | --- |
| Naive ISO used a different epoch interpretation from Historian and serial time | Confirmed in the original parser. Repaired at `data/raw_io.py:108`. Naive and offset-aware equivalence tests pass. |
| The two long pulses crossed recording gaps | Confirmed by overlapping rejection counters at `data/segmentation.py:139` and production predecessor and resumption checks. |
| No lift after observed zero caused two valid stops to be lost | Confirmed by production recovery at `data/segmentation.py:303`. Missing late phases have empty markers and masked measurements. |
| FC60 joins on normalized Cav. and text BC | Confirmed by the sole CU412 positive at local 2026-12-07 01:45 and a cardinality-preserving join at `features/table.py:84`. |
| Prior full-cycle minimum and nested centering could contaminate scores | Replaced with prefix minima and a single historical center per window. Mutation and direct-window comparison tests passed. |

The enriched contract froze the shared loader, phase order, absent-phase representation, 16-base delta whitelist, 20-field metadata block and build checks. Package paths below are relative to `src/capsule_leak_pred/` unless repository-relative.

## 3. Step-by-Step Execution & Implementation Details

### Overview

| Step | Status | Target files | Outcome |
| --- | --- | --- | --- |
| 1 | DONE, timing gap | `data/{__init__,raw_io}.py`, `configs/data.yaml` | Deterministic recursive and legacy ingestion, independent FC60 refresh, atomic cache publication |
| 2 | DONE | `data/segmentation.py`, `configs/segmentation.yaml` | Break-aware detection, raw neighbor preservation and stopped-cycle recovery |
| 3 | DONE | `features/{__init__,phase_sensor,rolling,table}.py`, `configs/features.yaml`, `scripts/build_feature_table.py` | Causal extraction, label join, ordered export and audit |
| 4 | DONE | `tests/test_raw_io_and_features.py`, v2 verification log | Synthetic regression tests, real legacy path, whole-table checks and parity |

### Step 1. Ingestion and cache

- `data/raw_io.py:41-42,108,191-219,253-335,375-444,494,560` implements host-local conversion of naive timestamps, explicit offset preservation, relationship-based discovery, shared and inline strings, and schema-based classification. SHA-256 deduplication precedes XML parsing. The final worker uses a 1 MiB standard-library Expat stream, caches tag resolution and retains numeric values as floats. The effective offset was +28,800 s.
- `data/raw_io.py:595,634,671,795-866` orders sources by digest, performs stable timestamp sorting and keeps the last duplicate. The key covers unique telemetry content, parser/schema versions, timezone, tag and quality policy, merge and encoding settings. Per-tag Parquet generations receive a complete manifest before atomic CURRENT replacement. Classification and FC60 refresh use separate digest identities. Worker completion order cannot select a tie winner.
- `data/raw_io.py:961,1005,1016,1073` and `data/__init__.py:10-13,41-45` expose the top-level loader, recursive workcenter loader, label loader and shared `load_dataset_inputs` handoff. The latter returns channels, labels and aggregate provenance. Workcenter comes from worksheet fields. Barcode text remains local to keyed data.

### Step 2. Pulse context and stopped-cycle semantics

- `data/segmentation.py:34,72,109,139` and `configs/segmentation.yaml:23-26,97` append defaulted flags while preserving positional consumers. A gap strictly above 120 s through the down-crossing or duration strictly above 1,800 s rejects a pulse. The next raw up-crossing determines next-tire context. The previous retained end determines prior gap, with recording breaks forcing a run reset.
- `data/segmentation.py:303` permits recovery only after observed normalized zero, absent qualifying lift and no next tire. P4A ends at the earliest of zero plus 5 s, the search limit and observed support. ZOH extension cannot supply evidence beyond support. B and P4B receive finite, coincident endpoints, zero duration and nine missing statistics each. Earlier boundaries survive. Ordinary lift and unresolved zero cases retain their prior behavior.
- Both predecessors at 2026-11-08 23:37:21 and 2026-11-30 23:36:39 retained next-tire context. Both resumed cycles at 2026-11-10 00:09:16 and 2026-12-01 16:02:45 carry both reset flags. The stops at 2026-11-10 04:32:23 and 2026-11-15 03:24:38 retain P4A. Each lacks 52 B/P4B fields, two early P4B metrics and the complete release range.

### Step 3. Causal feature table and publication

- `features/phase_sensor.py:91-106,167-217,399,528-533` defines 117 temperature, 63 valve, 54 pressure and 29 special fields. The one-second half-open slices use prefix temperature minima through the current phase. P2A drop and rebound reference its minimum. Early P4B uses 30 s and requires distinct times for a slope. Relative decay uses the first P4A maximum and normalized zero floor with right censoring. The mechanical ratio divides steady valve spread by positive pressure spread over P2B and P3B. Undefined ratios remain missing.
- `features/rolling.py:17,34,116-119` and `configs/features.yaml:13-45` sort by machine, start and cycle index. Either reset flag starts a run at index zero. For K in 5, 10, 20 take finite values among the previous K rows of that run. Require three valid predecessors and a finite current value. With historical median m, use delta = x - m and z = delta / max(1.4826 median(abs(history - m)), floor). The history excludes the current row exactly once. The 237 continuous bases yield 711 z-scores and the 16 approved indicators yield 48 physical-unit deltas. Counts, flags, metadata and labels never enter rolling expansion.
- The ten floors in schema order are 0.03 C, 0.0001 C per step, 0.0001 C/s, 0.02 percentage points, 0.002 percentage points/s, 0.0005 bar, 0.00001 bar/s, 0.001 correlation, 1 s and 0.1 percentage points/bar. These fixed engineering values require no deploy-time fitting.
- `features/table.py:76-84,208-265,307-430,431-560` checks CU412 X/ count before extraction and matches the approved minute after the one-to-one left join. Duplicate or missing composite keys fail. Labels enter after rolling. X/ maps to 1, O/ and unmatched to 0, S/ and R/ to -1. The latter remain valid sensor history and are excluded during supervised training. The four added metadata fields contain local second-resolution start, int32 run index, QC class and nullable uppercase grade.
- `features/__init__.py` exports the feature API. `scripts/build_feature_table.py:38-94` coordinates the loaders, timings and publication. JSON review corrected the start availability to post_pulse, limited QC to five actual categories, expanded prefix source phases and clarified missingness for release, slope, ratio and censored duration. All 759 rolling definitions inherit base availability and phase lineage. The final schema has 1,043 distinct names and 237 eligible bases.

### Step 4. Verification

`tests/test_raw_io_and_features.py:364` onward covers timestamp parity, ZIP/schema discrimination, deduplication, cache generations and invalidation, machine isolation, boundary equality, marker behavior, prefix causality, pressure scaling, floor application, reset semantics, key integrity, label independence and schema consistency. The historical oracle [1, 2, 3, 100, 101] with current 4 gives m = 3, MAD = 2 and z = 1 / 2.9652. The four tests in `tests/test_segmentation_invariance.py` remain unchanged.

## 4. Verification Results

All Python commands used the designated Python 3.12.10 installation. The evidence below distinguishes fresh restart checks from earlier forced-ingestion measurements. The fresh log is `docs/archive/stage1_3_foundation/_logs/2026-12-12-data-foundation-and-features-v2-verify.log`.

| Check / command | Scope | Exit | Key output or assertion | Verdict |
| --- | --- | ---: | --- | --- |
| `python -m unittest tests.test_raw_io_and_features -v` | Focused | 0 | 12/12, 2.880 s | PASS |
| `python -m unittest discover -s tests -v` | Full | 0 | 16/16 including all four original invariance tests | PASS |
| `python -m py_compile scripts/validate_ratio_segmentation.py scripts/plot_leak_case_comparison.py` and import harness | Both consumers | 0 | Both compiled and imported without executing their plotting entry points | PASS |
| `load_raw_channels(Path("data/raw"))` and segmentation | Real top-level scope | 0 | 4 workbooks, 4 channels, 665/665 segmented, 0 failures, 34.160 s total | PASS |
| `python scripts/build_feature_table.py --force-rebuild-cache` | Pre-restart Expat production run | 0 | 3,501 x 1,043, 22.512 s ingestion | Functional PASS, timing MISS |
| `python scripts/build_feature_table.py` | Fresh recursive warm | 0 | cache_hit=True, 0.258 s ingestion, 90.715 s feature assembly, 91.539 s before audit write, 92.254 s wall | PASS |
| Parquet, schema and audit comparison | All rows and columns | 0 | Exact frame, order, dtypes and null masks. Identical Parquet and schema bytes. Audit equal excluding timings and cache-hit fields | PASS |
| Privacy scan | In-scope text and verification evidence | 0 | Zero sensitive matches in the pre-restart scan. Fresh scan recorded in the verification log | PASS |
| `git --no-optional-locks status --short --untracked-files=all` and `git --no-optional-locks diff --stat` | Workspace | 0 | Two tracked package initializers, 68 insertions and 2 deletions | PASS |

The first restart import probe omitted module registration before dynamic execution. Registering the module before executing its dataclass declarations resolved the harness error without a source edit. The first schema probe expected only five physical groups. Its corrected check also verifies the three aggregate counts. Git status before report publication had 54 entries, two tracked modifications and 52 untracked paths. The latter include implementation, configuration, tests, plans, older reports and legacy assets. The tracked diff statistic covers only the initializers. It omits the untracked implementation. No staging, commit or push occurred.

## 5. Quantitative Results & Artifacts

| Metric | Target or reference | Observed | Reconciliation |
| --- | --- | --- | --- |
| Workbook contents | 20 telemetry, 1 FC60, 1 corrupt | 22 distinct, 0 unsupported | 0 duplicate contents |
| Channel rows | Audit accounting | 4,260,812 scanned, 4,260,397 retained | 1,818,137 pressure, 2,199,789 valve, 238,966 temperature, 3,505 barcode |
| Pulse accounting | 3,501 continuous cycles | 3,504 paired, 3 unique rejects | One pre-margin rejection and two pulses each failing both duration and gap limits |
| Segmentation | At least 99.9% | 3,501/3,501, 100% | 0 segmentation failures, 2 no-lift recoveries |
| Recording context | Both named predecessor and resumption pairs | 2 preserved neighbors, both resumption pairs verified | 141 pressure discontinuities, 101 flagged retained cycles across the export |
| FC60 inputs | 294 rows across 114 workcenters | 294 unique pairs, 265 X/, 22 O/, 5 S/, 2 R/ | 1 CU412 positive joined |
| Composite key | Unique workcenter and barcode | 3,501 distinct pairs | 0 duplicates |
| Output labels | Matched positive retained | 1 positive, 3,500 unmatched zeros, 0 excluded | No matched O/ rows |
| Column budget | 1,043 | 263 + 711 + 48 + 20 + 1 | 1,022 predictors, 0 infinite values, 208,997 predictor nulls |
| Warm ingest | Below 3 s | 0.258 s | Cache hit |
| Cold ingest | Approximately 11-15 s | 22.512 s | 7.512 s above upper target |

### Publication evidence

The reported 13:25:04 snapshot could not be identified independently. At first post-restart inspection the surviving files showed 13:27:05 Singapore time. The pre-replay copy was captured at 13:30:51. Its audit recorded a warm hit, 0.259 s ingestion, 91.390 s feature assembly and 92.196 s before audit write. The Parquet hash matches the independently recorded pre-restart digest. Exact file identity at 13:25:04 remains unverified.

| Artifact | SHA-256 or content |
| --- | --- |
| `data/processed/cu412_wide_features.parquet` | `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03` |
| `data/processed/feature_schema.json` | `0e5d159ac15634376e548c8aafd2324ba771b079a6a1242936ec98a31e2e16b4` |
| `data/processed/dataset_build_audit.json` | `96f549b94e1afbef691530e9c7ea04dc5a55558a0658a886caa0ba3eca6fef76` (fresh warm run) |
| Configuration fingerprint | `79938ba369c0f562303eb59fab72a2cb7ba10ca47ec4276aa89947bf57e776dd` |
| `data/interim/channels_cache/` | Generation-based channel Parquet, classification catalogue, independent label cache |

## 6. Subagent Dispatch Log

| Role and ID | Model, effort, fork | Ownership and result |
| --- | --- | --- |
| Luna A, `/root/luna_a` | `gpt-6-luna`, max, none | Data package and data/segmentation YAML. Repaired parser, cache, continuity and stop handling. Returned for measured cold-path optimization. |
| Luna B, `/root/luna_b` | `gpt-6-luna`, max, none | Feature package, feature YAML and CLI. Fixed missing import, consolidated rolling assembly and corrected schema semantics after audit. |
| Luna C, `/root/luna_c` | `gpt-6-luna`, max, none | New test module and original integration runs. Isolated parser timing and verified exact old/new channel parity. |
| Luna C resumed, `/root/luna_c_resume` | `gpt-6-luna`, max, none | Fresh verification after host restart, artifact snapshot, Git and privacy checks, replacement verification log. No implementation changes. |

The prior C identifier remained reserved after restart. Its replacement had exclusive verification ownership. The commander froze the contract, reviewed handoffs, returned defects to their original owners and reconciled Git and JSON evidence.

## 7. Deviations from Plan / Enriched Plan

- Parser optimization stayed within the approved standard library. The Expat implementation changed cache identity to prevent accidental replay of a prior generation. The earlier cache served as the independent comparison oracle.
- The restart verification used a fresh warm run and the surviving output snapshot. Forced-cold evidence below comes from the completed pre-restart Expat run. The replacement log documents the restart checks. No new cold timing is attributed to that log.
- Initial Windows shell setup failed with error 1223. Workspace file access and child-process execution allowed the designated interpreter to run. No dependencies were installed, no Git writes were performed and no legacy renderer was invoked to regenerate reports.

## 8. Issues, Root Causes & Options

### Open performance gate

Initial full ingestion took 28.993 s. Avoiding per-row header recreation, repeated tag matching and numeric text round trips reduced it to 26.084 s. A temporary-cache probe measured 24.361 s inside parallel parsing out of 26.165 s total. The 22 populated jobs comprised 20 telemetry sources, one label workbook and one corrupt archive. A second invocation had zero jobs. There was no second telemetry pass.

The Expat probe reduced parser time to 20.943 s out of 22.757 s total. The comparison covered all 4,260,397 rows of four channels and 294 labels with exact values, ordering and dtypes. The production forced run took 22.512 s for ingestion, 59.186 s for feature assembly and 81.982 s before audit write. Ingestion exceeded the upper target by 7.512 s. The two isolated probes localize the cost to parsing and worker result handling. They do not separate those two components.

[HYPOTHESIS] Python tuple serialization may contribute materially to worker return time. First instrument worker decode and parent transfer separately. A compact typed-array return could reduce object traffic but would require renewed exact ordering and dtype checks. Retaining the existing representation preserves the verified semantics and leaves the cold target open.

### Resolved during implementation

- The first focused run exposed an unresolved `extract_phase_features` reference. B added the import at `features/table.py:29`. A single rolling block concatenation removed repeated frame insertion warnings.
- C corrected fixture expectations for a rejected pulse and the observed zero time. The content-invalidation fixture originally left a distinct old copy competing for the same timestamp. Both copies now receive identical replacement bytes, isolating invalidation from digest tie-breaking.
- The initial schema treated an availability marker as a QC category and omitted earlier phases from cumulative provenance. The revised definitions and regression checks preserve the Parquet digest. The schema digest changed intentionally.

## 9. Open Risks & Unknowns

- Only one telemetry key matched FC60. The 3,500 unmatched rows use the approved default target of zero. None carries an explicit O/ clearance. This table alone cannot establish out-of-sample discrimination.
- The offline segmenter estimates mid-pressure using a pulse-end-relative interval. Early phase attribution assumes completed segmentation. Online availability requires separate boundary validation. Next-tire metadata and QC fields remain outside the predictor set.
- The mechanical ratio floor is provisional. Sensitivity analysis must use training partitions only. The legacy zoom plot may visually extend an absent vacuum band. Use the unload-bump flag and empty markers for interpretation.

## 10. Recommended Next Actions

1. Profile worker decode and transfer separately on the same manifest. Require identical channels, labels, table digest and the existing test suite before adopting another optimization.
2. Preserve the 1,022-column predictor allowlist. Keep excluded targets out of supervised fitting, validate by time and workcenter, and collect additional matched outcomes before estimating predictive performance.

## 11. Break-Room Note

Hakimi, both stopped cycles are back in the table. The valve stayed shut, and the missing phases stayed empty.
