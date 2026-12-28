## 1. Audit Verdict

**ISSUES_FOUND**

The published Step 1 dataset is reproducible. Independent ingestion, segmentation, feature assembly and numerical verification reproduced the saved channel data, all 3,501 accepted cycles, the complete 1,043-column DataFrame and its schema. No evidence of label leakage or incorrect rolling statistics was found in the published dataset.

Three issues prevent unconditional acceptance.

1. The ingestion worker can silently classify internal programming errors as corrupt workbooks, discarding their records.
2. The unload-bump detection predicate does not enforce its documented preceding-valve condition. This affects 48 observed boundary candidates.
3. The mandatory cold-ingestion performance target remains unmet. Independent eight-worker execution reproduced the reported slowdown.

Two additional causality defects were demonstrated using synthetic inputs. Neither affected the current export.

The independent unittest execution passed 14 of 16 tests. Two fixture-dependent tests encountered filesystem restrictions before reaching their assertions. The historical verification log supports the builder's previous 16/16 result.

**Recommendation:** retain the published dataset as the reproducible Step 1 baseline. Correct the ingestion error handling and resolve unload-boundary semantics before freezing the implementation. Defer performance optimization to a separately measured change.

## 2. Severity-Ranked Findings

### MAJOR-01. Internal parser failures can silently discard complete workbooks

**Location:** `src/capsule_leak_pred/data/raw_io.py:L388-L473`

The telemetry worker catches several exceptions across the workbook parsing operation and converts them into an empty result classified as `corrupt`.

Independent exception-injection results:

| Injected exception | Actual classification | Returned records |
|---|---|---:|
| `KeyError` | `corrupt` | 0 |
| `IndexError` | `corrupt` | 0 |
| `RuntimeError` | `corrupt` | 0 |

Malformed archive exceptions such as `BadZipFile`, XML parsing failures and premature EOF are legitimate corruption signals. The broader exception types can also originate from programming defects.

A parser regression affecting a particular workbook structure could therefore silently reduce training coverage while allowing the remaining pipeline to finish successfully.

The current recursive execution discovered one corrupt workbook and reproduced the published counts. There is no evidence that a valid workbook was discarded in this particular execution.

**Required fix:** restrict corruption handling to explicit archive and XML failures. Translate malformed relationships or invalid shared-string references into narrowly scoped data-format exceptions at their actual access sites. Propagate unexpected worker exceptions through `ProcessPoolExecutor`.

Add regression tests requiring unexpected internal exceptions to propagate.

### MAJOR-02. Unload-bump predecessor condition is logically redundant

**Location:** `src/capsule_leak_pred/data/segmentation.py:L449-L475`

The comment requires a valve lift preceded by closure. The implemented condition is equivalent to:

```python
prev_closed = (
    k == 0
    or v_1s[k - 1] <= v_closed_p4a
    or v_1s[k] >= v_lift
)

if prev_closed and v_1s[k] >= v_lift:
    ...
```

The current-sample lift condition makes `prev_closed` automatically true whenever the final condition succeeds. The combined predicate reduces to:

```python
v_1s[k] >= v_lift
```

Independent examination of all 3,499 normal-bump cycles produced:

| Valve observation immediately before detected lift | Cycles |
|---|---:|
| At or below closed threshold | 3,451 |
| Between closed and lift thresholds | 48 |
| Already at or above lift threshold | 0 |
| Total | 3,499 |

The 48 cases represent intermediate valve ramps. Their existence does not independently establish that all 48 boundaries are physically incorrect. It establishes that the documented condition is unenforced on real data.

**Required fix:** define the intended physical event as the first qualifying lift following an established closed state. Preserve legitimate multi-sample ramps. Add separate fixtures for direct lift, gradual lift, already-open valve and stopped-without-lift behavior.

Simply removing the redundant disjunct without validating ramp handling could introduce a new segmentation regression.

### MAJOR-03. Supervised exclusion is encoded but unenforced

**Locations:**

- `src/capsule_leak_pred/features/table.py:L93-L124`
- `src/capsule_leak_pred/features/table.py:L381-L390`
- `src/capsule_leak_pred/features/table.py:L547-L553`
- `tests/test_raw_io_and_features.py:L702-L724`

The label mapping itself is correct. Independent synthetic execution returned:

```text
label_classes ['X/', 'O/', 'S/', 'R/', 'UNMATCHED_NORMAL']
label_targets [1, 0, -1, -1, 0]
```

The implementation retains excluded rows in the wide table, preserving their legitimate contribution to subsequent sensor history. However, the schema's exclusion declaration and audit count do not enforce selection of supervised rows.

No supervised selection API was found that jointly guarantees:

- `target_leak` belongs to `{0, 1}`.
- Exactly the approved 1,022 predictors enter the training matrix.
- All metadata and the target remain excluded from predictors.

The existing join tests exercise matched positive and cleared-negative behavior without explicit `S/` and `R/` coverage.

The current dataset contains zero matched excluded rows. Consequently, the present export cannot reveal a downstream filtering mistake.

**Required fix:** establish a single supervised-data selection entry point before Step 2 fitting. Filter excluded targets after rolling and label joining. Select predictors from the schema allowlist. Test all five QC outcomes.

### MINOR-01. Fractional phase boundaries violate half-open interval membership

**Location:** `src/capsule_leak_pred/features/phase_sensor.py:L377-L396`

`_phase_rows` rounds phase endpoints to the nearest grid index and can force a sample into an otherwise empty interval.

Independent counterexample:

```text
phase interval       [2.4, 5.2)
expected grid        [3, 4, 5]
actual grid          [2, 3, 4]
expected mean step   0.0
actual mean step     5.0
```

The implementation admitted a sample preceding the phase and excluded a valid final sample.

All 3,501 current segmentations, including both stopped cycles, produced integer grid boundaries. No current-export discrepancy was observed.

**Fix:** resolve both bounds using left-sided `searchsorted` against the sampling grid. Preserve empty intervals.

### MINOR-02. Zero-order hold can backfill from a future observation

**Locations:** `src/capsule_leak_pred/data/segmentation.py:L99-L120,L224-L225,L361-L374`

The zero-order-hold implementation clips negative lookup indices to zero. Queries preceding the channel's first observation consequently receive its first future value.

Independent counterexample:

```text
first observation time   101
first observation value  9.0
query times              [99, 100]
actual values            [9.0, 9.0]
expected values          [NaN, NaN]
```

The detector permits a 45-second pre-margin, whereas the segmentation grid extends 90 seconds before the pulse and the P0 search begins 80 seconds before it.

The earliest accepted production cycle had the following available prehistory:

| Channel | Prehistory, seconds |
|---|---:|
| Pressure | 800.394 |
| Valve | 805.415 |
| Temperature | 803.271 |

The defect was not activated in the current dataset.

**Fix:** mask queries preceding the first observation. Add a synthetic first-cycle regression checking that unavailable prehistory cannot be supplied by later samples.

### MINOR-03. Timezone cache identity does not uniquely identify conversion rules

**Location:** `src/capsule_leak_pred/data/raw_io.py:L522-L525,L841-L855`

The effective timezone fingerprint uses the current timezone name and current UTC offset.

An independent timezone-rule probe demonstrated a collision:

| Zone | Winter abbreviation | Winter UTC offset | Summer timestamp difference |
|---|---|---:|---:|
| America/Denver | MST | -25,200 s | 3,600 s |
| America/Phoenix | MST | -25,200 s | Reference |

The two zones can share the cache identity while assigning different epochs to identical summer wall-clock timestamps.

The current host uses UTC+28,800 seconds. All tested local timestamp representations agree on this host.

**Fix:** include a stable timezone identity and its conversion-policy version in cache provenance. An explicit configured plant timezone would also remove dependence on the executing machine's current timezone.

### MINOR-04. Classification catalogue invalidation is weaker than channel-cache invalidation

**Locations:** `src/capsule_leak_pred/data/raw_io.py:L533-L547,L814-L855`

The channel generation incorporates parser and schema versions. The classification catalogue uses a fixed schema version and content digest without equivalent parser-version identity.

A workbook previously classified as unsupported or corrupt can remain skipped after a parser improvement, even when the telemetry generation key changes.

Concurrent catalogue writers can also overwrite one another's newly discovered classification entries. The expected consequence is redundant future parsing.

The channel publication mechanism itself is sound under the inspected interleavings:

- Unique immutable generation directories.
- Complete generation manifest before pointer publication.
- Atomic `CURRENT` replacement.
- Reader-side content-key validation.
- No removal of generations during ordinary publication.

References: `raw_io.py:L595-L631,L671-L733`.

**Fix:** version classification behavior independently and invalidate stale catalogue entries when parsing rules change. Serialize catalogue updates or merge the latest catalogue before replacement.

### MINOR-05. Legacy loader can merge multiple workcenters

**Location:** `src/capsule_leak_pred/data/raw_io.py:L961-L1000`

The recursive loader preserves workcenter identity. The compatibility loader returns channels without a workcenter dimension.

If multiple workcenters are placed directly in the legacy input directory, timestamp collision handling can combine their observations.

Independent inspection confirmed that all four current top-level telemetry workbooks belong to one workcenter.

**Fix:** preserve the legacy return signature and explicitly reject multiple workcenters in the compatibility path.

### MINOR-06. Schema omits pressure normalization provenance

**Locations:**

- `src/capsule_leak_pred/features/phase_sensor.py:L197-L200,L553-L563`
- `src/capsule_leak_pred/data/segmentation.py:L337-L353`

The P4A pressure-decay features divide pressure by `result.p_high`. That reference is estimated over a pulse-start-to-40%-duration interval, while the feature source list names only P4A.

Availability remains conservatively `post_cycle`. The numerical implementation is consistent with relative pressure decay.

**Fix:** record the pressure reference window in schema provenance, including its dependence on completed pulse duration.

### MINOR-07. Standalone rolling API silently accepts incomplete feature frames

**Location:** `src/capsule_leak_pred/features/rolling.py:L41-L43`

An independent probe supplied a single base feature. The rolling API returned six derived columns while the canonical rolling schema declared 759.

Full table assembly subsequently selects the canonical columns, preventing publication of an incomplete production table. The standalone API remains permissive.

**Fix:** distinguish intentionally partial exploratory calculation from canonical production calculation, or require the complete base input contract.

### INFO-01. Existing lookahead regression has a narrower scope than its name suggests

**Location:** `tests/test_raw_io_and_features.py:L572-L624`

The test mutates later sensor values while reusing precomputed segmentation boundaries. It verifies extraction causality conditional on fixed boundaries.

It does not demonstrate that the end-to-end segmenter can discover those boundaries online without future observations.

The implementation and report acknowledge the offline dependency.

### INFO-02. Historical immutability cannot be established solely from Git

Several forbidden-zone files lack tracked historical versions. Current cleanliness, preexisting modification timestamps and successful compatibility execution support preservation. They cannot establish byte-for-byte historical identity without baseline hashes.

## 3. Report & Contract Reconciliation Table

Reference abbreviations:

- **Plan:** `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2.md`
- **Approval:** `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-approval.md`
- **Report:** `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-report.md`
- **Log:** `docs/archive/stage1_3_foundation/_logs/2026-12-12-data-foundation-and-features-v2-verify.log`

| Claim or contract | Reference | Assessment | Independent evidence |
|---|---|---|---|
| Recursive workbook discovery and SHA-256 deduplication | Plan:L13-L16, Report:L38-L40 | CONFIRMED | 22 discovered, 22 distinct contents, zero duplicates |
| Classification by workbook contents | Report:L38,L82 | CONFIRMED | 20 telemetry, one FC60, one corrupt, zero unsupported |
| Corrupt archive skipping without masking internal bugs | `raw_io.py:L388-L473` | DISCREPANCY | Three injected programming exception types silently became empty corrupt results |
| Naive ISO, Historian and Excel timestamp parity | Plan:L15, Report:L38 | CONFIRMED | Observed spread 0.0 seconds |
| Explicit timezone preservation | `raw_io.py:L191-L219` | CONFIRMED | Same-wall naive-local versus explicit UTC difference of -28,800 seconds |
| Legacy loader compatibility | Approval:L38, Report:L69 | CONFIRMED | Four workbooks, four channels, 665/665 segmented |
| Parallel Windows execution | Report:L38-L40 | CONFIRMED | Eight-process Windows spawn completed successfully |
| Deterministic channel merge | Report:L39 | CONFIRMED | Fresh parallel and serial results matched saved channels exactly |
| Atomic channel cache publication | Report:L39 | CONFIRMED | Complete immutable generation preceding atomic pointer replacement |
| Comprehensive cache invalidation | Report:L39,L119 | DISCREPANCY | Timezone collision and unversioned classification behavior remain |
| FC60 population | Report:L87 | CONFIRMED | 294 unique keys across 114 workcenters |
| Recording-break rejection | Plan:L18-L19, Report:L44,L84 | CONFIRMED | Three unique rejections, including two overlapping duration/gap failures |
| Pre-blackout neighbor preservation | Report:L46 | CONFIRMED | Both specified predecessor rows retain `has_next=True` |
| Post-blackout reset semantics | Report:L46 | CONFIRMED | Both specified resumed rows have both reset flags |
| Stopped-cycle retention | Plan:L20, Report:L45-L46 | CONFIRMED | Two recovered stops, zero failed segmentations |
| Closed-predecessor unload condition | `segmentation.py:L449-L475` | DISCREPANCY | Redundant predicate, 48 intermediate-ramp candidates |
| Temperature prefix minimum and sign | Report:L50 | CONFIRMED | Current phase included, subtraction direction verified |
| Half-open phase sampling | Report:L50 | DISCREPANCY | Fractional-boundary counterexample, no current integer-grid impact |
| Relative pressure-decay implementation | Report:L50 | CONFIRMED | Relative normalization and censoring present |
| Mechanical ratio replaces confounded index | Report:L50 | CONFIRMED | Steady valve spread divided by positive pressure spread |
| Causal rolling exclusion of current row | Plan:L23, Report:L51 | CONFIRMED | Prior positions consumed before current position is appended |
| Window-local MAD and engineering floors | Report:L51-L52 | CONFIRMED | 105,030 independently recomputed cells, zero mismatches |
| Downtime and recording-break resets | Report:L51 | CONFIRMED | Both flags initiate a new run |
| Workcenter isolation | Report:L51 | CONFIRMED | Recursive production and rolling paths preserve machine identity |
| Rolling precedes FC60 join | Report:L53 | CONFIRMED | `features/table.py:L498-L500` |
| QC target assignments | Report:L53 | CONFIRMED | Synthetic five-class verification returned `[1,0,-1,-1,0]` |
| Enforced supervised exclusion | Report:L53 | DISCREPANCY | Sentinel and audit count exist, supervised selector absent |
| Twenty excluded metadata columns | Approval:L7-L13 | CONFIRMED | All 20 excluded from predictor and rolling sets |
| Approved physical deltas | Approval:L15-L34 | CONFIRMED | 16 approved bases across three windows |
| Deterministic output column budget | Report:L90 | CONFIRMED | 263 + 711 + 48 + 20 + 1 |
| CU412 positive mapping guard | Approval:L36-L38 | CONFIRMED | Exactly one confirmed matching positive at the approved minute |
| Published artifact identity | Report:L100-L103 | CONFIRMED | All three SHA-256 values and configuration fingerprint match |
| Historical 16/16 unittest result | Report:L66-L67 | CONFIRMED | Existing Log:L21-L23,L74-L78 |
| Fresh independent 16/16 execution | Audit requirement | DISCREPANCY | 14 passed, two blocked by TEMP filesystem permissions |
| Legacy syntax and import compatibility | Report:L68 | CONFIRMED | All 18 Python files compiled in memory, four legacy modules imported |
| Requested privacy scan | Report:L73 | CONFIRMED | Zero findings across 29 required files |
| Complete repository-wide privacy cleanliness | Plan:L49-L51 | DISCREPANCY | Older material and supplementary run logs contain personal paths or emojis |
| Cold ingestion within 11–15 seconds | Plan:L14, Report:L92 | DISCREPANCY | Independent pre-publication result 22.464 seconds |
| Warm ingestion below three seconds | Report:L91 | CONFIRMED | Independent warm API result 0.318 seconds |
| Git tracked diff | Report:L74-L76 | CONFIRMED | Two tracked initializer modifications, extensive untracked inventory separately acknowledged |
| Byte-level preservation of all forbidden zones | Plan:L45-L51 | DISCREPANCY | No complete historical baseline exists for untracked assets |

### 3.1 Causality and rolling implementation review

**Intra-cycle prefix calculations**

`src/capsule_leak_pred/features/phase_sensor.py:L443-L448` updates the running minimum with the current phase before calculating the relative temperature mean.

For phase \(k\):

\[
r_k = \overline{T}_k -
\min_{0\leq j\leq k}\left(\min T_j\right)
\]

Independent numerical check:

```text
P3B_mean                    6.0
P3B_rel_to_prior_min_mean   2.0
expected                    2.0
```

No later-phase temperature minimum enters the calculation.

The phase-specific extraction path did not expose a later-phase signal dependency beyond the documented segmentation assumptions for the current production configuration.

**Segmentation availability**

`data/segmentation.py:L337-L353` estimates normalization references using completed pulse information. The mid-pressure estimate uses a pulse-end-relative interval.

`features/table.py:L415-L418` explicitly records the offline boundary limitation.

P4A recovery also examines subsequent valve behavior and observed support at `segmentation.py:L465-L489`. Its `post_cycle` availability classification at `phase_sensor.py:L217-L223` is appropriate.

**Rolling statistics**

`features/rolling.py:L79-L113` implements the semantics of one causal shift through explicit history positions.

For workcenter \(w\), continuous run \(r\), current row \(i\) and window \(K\):

\[
H_{i,K} =
\{x_j \mid j \in [\max(0,i-K),i),\
j \text{ belongs to } (w,r),\
x_j \text{ finite}\}
\]

After requiring at least three finite observations:

\[
m_{i,K}=\operatorname{median}(H_{i,K})
\]

\[
d_{i,K}=x_i-m_{i,K}
\]

\[
z_{i,K}=
\frac{d_{i,K}}
{\max\left(
1.4826\operatorname{median}_{h\in H_{i,K}}
|h-m_{i,K}|,\ f_g
\right)}
\]

The implementation consumes `run_positions[-window:]` and appends the current position afterward. This is mathematically equivalent to exactly one within-run shift. There is no nested lag.

The current window is restricted to the previous \(K\) row positions before nonfinite values are removed. It does not search arbitrarily far backward to obtain \(K\) finite observations.

Verified configuration in `configs/features.yaml:L13-L45`:

| Feature family | Scale floor |
|---|---:|
| Temperature | 0.03 |
| Temperature step | 0.0001 |
| Temperature slope | 0.0001 |
| Valve | 0.02 |
| Valve slope | 0.002 |
| Pressure | 0.0005 |
| Pressure slope | 0.00001 |
| Correlation | 0.001 |
| Duration | 1 |
| Mechanical ratio | 0.1 |

Independent recalculation across five base indicators, all three window sizes and both rolling transformations produced:

```text
checked_cells           105030
mismatches              0
maximum_absolute_error  0.0
```

No rolling sign inversion, current-row contamination, extra lag or missing floor was observed.

## 4. Independent Live Verification & Leak-Case Sanity Check

### 4.1 Execution conditions

All live Python checks used `E:\apps\Python\python.exe`.

Repository writes were prohibited. Python bytecode persistence was disabled. The managed sandbox also prohibited creation of ordinary temporary directories. Requests for TEMP-only execution outside the sandbox were rejected before execution with:

```text
Rejected("approval request failed")
```

Independent cold parsing, cache comparison and feature assembly therefore used in-memory execution without publishing new cache generations or processed files.

### 4.2 Unit tests

Executed:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\apps\Python\python.exe' -m unittest discover -s tests -v
```

Observed summary:

```text
Ran 16 tests in 1.062s

FAILED (errors=2)
```

| Test group | Passed | Errors |
|---|---:|---:|
| Existing segmentation invariance | 4 | 0 |
| New ingestion and feature tests | 10 | 2 |
| Total | 14 | 2 |

Both errors occurred while entering `TemporaryDirectory()`.

| Blocked test | Location | Unexecuted assertions |
|---|---|---|
| `test_legacy_loader_keeps_top_level_scope_and_channel_contract` | `tests/test_raw_io_and_features.py:L380-L392` | Channel schema, fixture counts and barcode normalization |
| `test_recursive_workbooks_cache_and_worker_parity` | `tests/test_raw_io_and_features.py:L394-L481` | Synthetic machine isolation, cache refresh, deduplication and invalidation |

The failure was:

```text
FileNotFoundError: no usable temporary directory
```

Neither blocked test reached its assertions.

All original invariance tests passed:

| Location | Coverage |
|---|---|
| `tests/test_segmentation_invariance.py:L143` | Pressure-scale invariance |
| `tests/test_segmentation_invariance.py:L186` | Zero unload bump |
| `tests/test_segmentation_invariance.py:L211` | Pre-downtime vacuum fallback |
| `tests/test_segmentation_invariance.py:L228` | 755-second warmup |

Inspection of all 12 new test methods found:

```text
skip_or_expected_failure_decorators  0
mock_or_patch_calls                  0
```

Numerical assertions use timestamp tolerance of `1e-6`, phase-end tolerance of `0.1` seconds or rolling comparisons to 12 decimal places. No evidence of deliberately relaxed production acceptance criteria or mocked-over test assertions was found.

The builder's earlier successful 16-test execution is supported by `v2-verify.log:L21-L23,L74-L78`.

### 4.3 Compilation and legacy compatibility

Independent `py_compile.compile` execution covered 18 Python files.

Filesystem-only bytecode output was captured in memory by intercepting `_write_atomic` and directory creation. The compiler itself executed normally.

```text
python_files_checked  18
compile_failures      0
```

All four legacy modules loaded successfully using non-entry-point execution:

- `scripts/validate_ratio_segmentation.py`
- `scripts/plot_leak_case_comparison.py`
- `scripts/plot_release_phase_zoom.py`
- `scripts/plot_single_tire_phases.py`

The CLI also resolved its project root when invoked outside the repository working directory. The worker and job objects survived pickle round-trips. Actual Windows multiprocessing execution succeeded.

### 4.4 Top-level backward-compatible ingestion

The live execution used:

```python
channels = load_raw_channels(Path("data/raw"))
```

It then called `detect_complete_cycles` and `segment_cycle_phases` on every accepted cycle using the repository configuration.

| Metric | Observed |
|---|---:|
| Top-level workbooks | 4 |
| Workcenters | 1 |
| Channels | 4 |
| Pressure rows | 356,233 |
| Valve rows | 420,840 |
| Temperature rows | 50,876 |
| Barcode rows | 666 |
| Paired cycles | 665 |
| Accepted cycles | 665 |
| Segmentation successes | 665 |
| Segmentation failures | 0 |
| Recording gaps | 32 |
| Post-recording-break cycles | 19 |
| Loader time | 30.505 s |
| Segmentation time | 1.093 s |

**Result: 665/665, 100% compatibility pass.**

Timestamp equivalence:

```text
ISO/Historian/serial spread                 0.0 s
local UTC offset                            28800 s
naive local ISO minus explicit UTC ISO     -28800 s
```

The original eight-hour naive timestamp discrepancy is resolved on the current host.

### 4.5 Independent recursive ingestion and segmentation

The recursive cold check parsed the complete input population without publishing cache files. A second execution used eight Windows worker processes.

| Metric | Independent result | Report |
|---|---:|---:|
| Discovered workbooks | 22 | 22 |
| Unique contents | 22 | 22 |
| Duplicate contents | 0 | 0 |
| Telemetry workbooks | 20 | 20 |
| FC60 workbooks | 1 | 1 |
| Corrupt workbooks | 1 | 1 |
| Unsupported workbooks | 0 | 0 |
| Scanned rows | 4,260,812 | 4,260,812 |
| Retained rows | 4,260,397 | 4,260,397 |
| Pressure | 1,818,137 | 1,818,137 |
| Valve | 2,199,789 | 2,199,789 |
| Temperature | 238,966 | 238,966 |
| Barcode | 3,505 | 3,505 |
| FC60 unique keys | 294 | 294 |
| FC60 workcenters | 114 | 114 |

FC60 classes:

| Class | Rows |
|---|---:|
| `X/` | 265 |
| `O/` | 22 |
| `S/` | 5 |
| `R/` | 2 |

Freshly parsed channels and labels matched their cached counterparts exactly, including values, ordering, dtypes and null masks.

Full accepted-cycle resegmentation:

| Metric | Result |
|---|---:|
| Paired pulses | 3,504 |
| Distinct rejected pulses | 3 |
| Pre-margin rejection | 1 |
| Excess-duration failures | 2 |
| Recording-gap failures | 2 |
| Accepted cycles | 3,501 |
| Successfully segmented | 3,501 |
| Failed segmentation | 0 |
| Retention | 100% |
| Pressure discontinuities | 141 |
| Post-recording-break cycles | 101 |
| No-bump recoveries | 2 |
| Nonintegral phase boundaries | 0 |

The two excess-duration failures and two recording-gap failures refer to the same two rejected pulses. There is no double counting in the distinct rejection total.

### 4.6 Published artifact identity and reconstruction

The existing artifacts were opened independently and compared with the reported hashes.

| Artifact | SHA-256 |
|---|---|
| `data/processed/cu412_wide_features.parquet` | `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03` |
| `data/processed/feature_schema.json` | `0e5d159ac15634376e548c8aafd2324ba771b079a6a1242936ec98a31e2e16b4` |
| `data/processed/dataset_build_audit.json` | `96f549b94e1afbef691530e9c7ea04dc5a55558a0658a886caa0ba3eca6fef76` |
| Recorded configuration fingerprint | `79938ba369c0f562303eb59fab72a2cb7ba10ca47ec4276aa89947bf57e776dd` |

All four identities match Report:L100-L103.

Independent feature assembly from the read-only channel and label cache generations produced:

```text
in_memory_assembly_exact True
shape (3501, 1043)
schema_exact True
label_cache_copies_equal True
```

The DataFrame comparison used exact equality with dtype checking.

This confirms reproducibility of the population, feature values, ordering, missingness and schema. A fresh on-disk publication was not performed.

### 4.7 Column contract and numerical integrity

| Column group | Expected | Observed |
|---|---:|---:|
| Phase sensor | 263 | 263 |
| Rolling robust z | 711 | 711 |
| Rolling physical delta | 48 | 48 |
| Metadata | 20 | 20 |
| Target | 1 | 1 |
| Total | 1,043 | 1,043 |
| Predictors | 1,022 | 1,022 |

The 263 base features comprise 117 temperature, 63 valve, 54 pressure and 29 special indicators.

```text
shape                         (3501, 1043)
unique_composite_keys         3501
duplicate_composite_keys      0
predictor_inf_count           0
predictor_null_count          208997
phase_sensor_null_count       110
rolling_null_count            208887
metadata_in_predictors        0
target_in_predictors          0
```

Metadata conforms to the approved string, `int32`, boolean and floating-point contracts. The only metadata missingness observed was:

| Metadata column | Missing |
|---|---:|
| `meta_prev_gap_sec` | 1 |
| `meta_qc_grade` | 3,500 |

Target distribution:

| `target_leak` | Rows |
|---|---:|
| 1 | 1 |
| 0 | 3,500 |
| -1 | 0 |

QC distribution:

| `meta_qc_class` | Rows |
|---|---:|
| `X/` | 1 |
| `UNMATCHED_NORMAL` | 3,500 |
| `O/` | 0 |
| `S/` | 0 |
| `R/` | 0 |

The 3,500 negative targets are unmatched records under the approved labeling policy. None is an explicitly cleared `O/` observation.

### 4.8 No-bump recovery verification

Both expected stopped cycles survive.

| Cycle start | `meta_has_unload_bump` | Missing B/P4B fields | Missing release aggregate | Valid P0–P4A fields |
|---|---|---:|---:|---:|
| 2026-11-10 04:32:23 | False | 54 | 1 | 200 |
| 2026-11-15 03:24:38 | False | 54 | 1 | 200 |

The exact missingness decomposition per row is:

- 52 ordinary B/P4B feature columns.
- Two additional early-P4B metrics.
- One `temp_release_range_c` aggregate.

Therefore, the 54 requested phase-specific fields are all missing, and the full release aggregate contributes a further missing field.

\[
2 \times (52 + 2 + 1) = 110
\]

This matches the complete phase-sensor missingness count. All remaining 208 base indicators per stopped cycle are valid.

The report's description at Report:L46 and the regression assertions at `tests/test_raw_io_and_features.py:L551-L560` agree with the observed result.

### 4.9 Blackout boundary verification

| Cycle start | `meta_has_next_tire` | `meta_is_post_downtime` | `meta_is_post_recording_break` |
|---|---|---|---|
| 2026-11-08 23:37:21 | True | False | False |
| 2026-11-10 00:09:16 | True | True | True |
| 2026-11-30 23:36:39 | True | False | False |
| 2026-12-01 16:02:45 | True | True | True |

Both predecessor cycles retain next-tire context despite rejection of the following blackout-spanning pulse. Both resumed cycles initiate new rolling runs.

No incorrect loss of predecessor context was observed.

### 4.10 Confirmed leak-case sanity check

The approved `2026-12-07 01:45` cycle was uniquely matched to `X/` and `target_leak=1`.

The reference population comprises all 3,500 target-zero rows. The two rolling indicators have 3,225 finite reference values each.

#### Exact leak-row values

| Feature | Confirmed X/ value |
|---|---:|
| `temp_P4A_rise_c` | 45.0 |
| `temp_P2B_mean_c` | 84.71538461538464 |
| `temp_P2B_mean_c__delta_k10` | 26.576871837839604 |
| `temp_P4A_rise_c__robust_z_k10` | 92.51764917487385 |
| `cross_steady_valve_to_pressure_std_ratio` | 1.8239521926046436 |

#### Normal reference quantiles

| Quantile | P4A rise | P2B mean | P2B delta K10 | P4A robust z K10 | Mechanical ratio |
|---|---:|---:|---:|---:|---:|
| P01 | -1.100000 | 54.927180 | -2.092869 | -4.721435 | 1.408785 |
| P05 | -0.500000 | 55.734826 | -1.330476 | -2.023472 | 1.498394 |
| P25 | 0.000000 | 56.869615 | -0.529138 | -0.674491 | 1.607633 |
| P50 | 0.300000 | 57.813456 | -0.118133 | 0.000000 | 1.691133 |
| P75 | 0.800000 | 58.841441 | 0.379222 | 1.011736 | 1.783254 |
| P95 | 2.405000 | 60.921621 | 1.214713 | 3.372454 | 1.951900 |
| P99 | 3.500000 | 64.107183 | 2.295880 | 7.338459 | 2.151308 |
| **X/** | **45.000000** | **84.715385** | **26.576872** | **92.517649** | **1.823952** |

The leak's four thermal indicators exceed their respective normal P99 values substantially.

- P4A temperature rise exceeds normal P99 by 41.5 C.
- P2B mean temperature exceeds normal P99 by approximately 20.6082 C.
- P2B physical delta exceeds normal P99 by approximately 24.2810 C.
- P4A robust z exceeds normal P99 by approximately 85.1792.

The mechanical ratio lies between normal P75 and P95. This particular leak exhibits a much stronger thermal anomaly than mechanical spread-ratio anomaly.

The single confirmed positive supports this physical consistency check. It cannot establish sensitivity, false-negative rate, threshold generalization or out-of-sample discrimination.

### 4.11 Privacy and forbidden-zone audit

The required live Python scan covered 29 source, script, configuration, test, processed JSON and v2 Markdown files.

The match corpus included all 22 local workbook basenames, 3,505 channel identifiers and 294 FC60 identifiers, yielding 3,798 distinct numeric identifiers after deduplication.

| Required scan category | Matches |
|---|---:|
| Raw workbook basenames | 0 |
| Known numeric tire identifiers | 0 |
| Personal-profile paths | 0 |
| Emoji code points | 0 |

The three absolute interpreter references at Plan:L65-L67 identify the designated application installation. They contain no personal-profile path.

The v2 verification log also passed the privacy check.

An additional scan covering older plans, research logs, run logs and handoff material identified inherited privacy issues outside the required 29-file scope.

| Extended scan category | Matches |
|---|---:|
| Personal-profile path occurrences | 19 |
| Emoji code points | 30 |
| Raw workbook basenames | 0 |
| Known numeric tire identifiers | 0 |

Sanitized locations include:

- `docs/archive/stage1_3_foundation/_logs/2026-12-11-codex-smoke-test-v1-run.log:L2,L132,L346-L377`
- `docs/archive/stage1_3_foundation/_logs/2026-12-11-feature-importance-evaluation-v1-run.log:L3,L37,L181-L183,L632,L871-L902,L3957`
- `docs/archive/stage1_3_foundation/2026-12-11-feature-importance-evaluation-v1.md:L141-L143`
- `docs/archive/stage1_3_foundation/_logs/2026-12-12-data-foundation-and-features-v1-research.log:L63-L676`
- `docs/archive/stage1_3_foundation/_logs/2026-12-12-data-foundation-and-features-v2-research.log:L237`
- `docs/archive/stage1_3_foundation/_logs/2026-12-12-data-foundation-and-features-v2-run.log:L61,L272`

These logs remain outside the staged publication set. The older Markdown plan is untracked.

Git verification used:

```powershell
git --no-optional-locks status --short --untracked-files=all
git --no-optional-locks diff --stat
```

| Scope | Result |
|---|---|
| Current status entries | 56 |
| Staged entries | 0 |
| Modified tracked initializers | 2 |
| Raw-data status entries | 0 |
| Untracked report entries | 9 |
| Untracked 2026-12-11 plan entries | 18 |
| Untracked legacy scripts | 4 |
| Untracked invariance test | 1 |
| Audit-created repository files | 0 |

The current 56 entries differ from the report's historical pre-publication inventory of 54. Report:L76 explicitly distinguishes tracked modifications from untracked implementation and legacy assets.

The local raw checksum manifest contains four records:

```text
checksum_records  4
verified          4
missing           0
mismatched        0
malformed         0
```

Only four raw inputs have this historical checksum coverage. The other recursive inputs were hashed during independent discovery and verified against the current cache, without an independent historical immutability baseline.

Forbidden-zone modification timestamps predate the v2 implementation for the inspected reports, legacy scripts and previous-day plans. Existing compatibility tests and module imports pass.

**Conclusion:** no evidence of forbidden-zone modification was identified. Complete historical byte preservation cannot be certified for the untracked assets.

## 5. Cold Ingestion Performance Diagnosis

### 5.1 Independent measurements

The independent parallel execution used the configured eight Windows workers and the complete 22-content manifest. Cache publication was disabled to maintain read-only execution.

| Stage | Elapsed |
|---|---:|
| Discovery and SHA-256 hashing | 0.130 s |
| Parallel worker parsing and result return | 21.052 s |
| Channel merging and label assembly | 1.282 s |
| **Total before publication** | **22.464 s** |
| Read-only channel-cache load | 0.165 s |
| Full warm ingestion API | 0.318 s |
| Single-worker cold execution | 145.234 s |

Comparison with the builder's measurements:

| Measurement | Builder | Independent |
|---|---:|---:|
| Cold ingestion | 22.512 s | 22.464 s before publication |
| Warm ingestion | 0.258 s | 0.318 s |
| Upper cold target | 15.000 s | 15.000 s |
| Excess over upper cold target | 7.512 s | 7.464 s |

The independent cold result differs from the reported production timing by only 0.048 seconds, despite excluding publication.

The independently measured worker stage consumes approximately 93.7% of pre-publication runtime.

### 5.2 Bottleneck attribution

Relevant implementation:

- `src/capsule_leak_pred/data/raw_io.py:L78-L82`
- `src/capsule_leak_pred/data/raw_io.py:L375-L473`
- `src/capsule_leak_pred/data/raw_io.py:L560-L582`
- `src/capsule_leak_pred/data/raw_io.py:L634-L668`

The worker uses streaming Expat parsing and returns Python records through process-pool result serialization.

The measured worker interval includes:

1. Archive decompression.
2. XML parsing and callback execution.
3. Cell interpretation and tag resolution.
4. Timestamp and numeric conversion.
5. Python tuple and list allocation.
6. Worker serialization, process communication and parent deserialization.

The measurement localizes the bottleneck to this combined path. It does not independently separate Expat execution from IPC.

The single-worker measurement provides additional context. Even an idealized eightfold reduction of the measured 145.234-second serial execution yields approximately 18.154 seconds. This is a diagnostic estimate, since the serial measurement also includes nonparallel work and execution conditions differ.

It would be unjustified to attribute the entire seven-second excess to tuple serialization.

The independent evidence excludes several alternative explanations:

- Duplicate telemetry parsing was not observed.
- Workbook discovery and hashing consumed only 0.130 seconds.
- Merge and label construction consumed 1.282 seconds.
- Windows worker creation and pickling succeeded.
- The warm loader did not reparse telemetry.
- Fresh and cached values matched exactly.

### 5.3 Performance disposition

**Verdict: accept the current implementation for routine cached research execution and keep the cold-performance gate formally open. Do not attempt an unprofiled quick fix.**

The 22.512-second cold measurement exceeds the 15-second upper target by 50.08%. The miss is real and independently reproducible.

Warm ingestion remains comfortably below the three-second requirement. Once the cache is populated, feature assembly dominates routine rebuilding.

The next optimization should be an isolated performance experiment:

1. Instrument worker-local parsing duration separately from parent result availability.
2. Compare full-record return against worker-side scalar-summary return using the identical manifest and worker count.
3. Measure typed-array or column-oriented return only if serialization accounts for a material fraction of elapsed time.
4. Preserve exact channel values, dtypes, timestamp ordering, duplicate resolution, label mapping and full feature-table equality.
5. Re-run the complete unittest suite and cold/warm publication checks.

No ingestion representation change is warranted before those measurements.

## 6. Subagent / Tool Log & Cold-Audit Sign-off

### 6.1 Independent execution record

Three isolated `gpt-6-luna` workers were dispatched with maximum reasoning effort and no inherited conversation history.

| Worker | Scope | Result |
|---|---|---|
| `ingest` | Raw ingestion, timestamps, segmentation, caching, Windows multiprocessing, performance | Four-workbook compatibility passed, fresh recursive parity passed, three ingestion/cache defects identified |
| `features` | Phase extraction, rolling, schema, label joining, causality, independent rebuilding | Exact reconstruction passed, 105,030 rolling cells matched, boundary and supervised-contract defects identified |
| `evidence` | Tests, Git, privacy, checksum verification, artifact queries, leak-case values | Required privacy scan passed, artifact hashes matched, 14 tests passed and two encountered TEMP restrictions |

The audit covered all requested implementation files:

```text
src/capsule_leak_pred/data/__init__.py
src/capsule_leak_pred/data/raw_io.py
src/capsule_leak_pred/data/segmentation.py
src/capsule_leak_pred/features/__init__.py
src/capsule_leak_pred/features/phase_sensor.py
src/capsule_leak_pred/features/rolling.py
src/capsule_leak_pred/features/table.py
configs/data.yaml
configs/segmentation.yaml
configs/features.yaml
scripts/build_feature_table.py
tests/test_raw_io_and_features.py
```

All source inspection used explicit UTF-8 handling. No repository files were modified. No dependencies were installed. No Git staging, commit or push occurred.

### 6.2 Acceptance decisions

| Gate | Decision |
|---|---|
| Published dataset reproducibility | PASS |
| 665-cycle legacy compatibility | PASS |
| 3,501-cycle retention | PASS |
| Timestamp parity on current host | PASS |
| Published predictor and metadata separation | PASS |
| Rolling numerical correctness | PASS |
| Published label mapping | PASS |
| Enforced supervised exclusion | OPEN |
| Unload-bump transition semantics | OPEN |
| Unexpected parser exception propagation | FAIL |
| General fractional-boundary and prehistory causality | OPEN |
| Required privacy scope | PASS |
| Complete historical forbidden-zone identity | UNVERIFIED |
| Independent full unittest execution | BLOCKED, 14/16 passed |
| Warm-cache performance | PASS |
| Cold-ingestion performance | FAIL |

### 6.3 Final disposition

**ISSUES_FOUND.** The published dataset is internally consistent and independently reproducible. Preserve its existing artifact hashes as the comparison baseline.

Prioritize parser exception narrowing, unload-transition specification and supervised selection enforcement. Resolve the synthetic causality edge cases before reuse on new machine populations. Keep cold-ingestion optimization separate from correctness repairs.

The remaining environment-dependent verification is a complete TEMP-writable unittest run and fresh on-disk cache-publication parity check. The current sandbox rejected the required TEMP access before those operations could execute.

**Cold-audit sign-off:** independent numerical reconstruction completed. Unconditional Step 1 acceptance withheld.