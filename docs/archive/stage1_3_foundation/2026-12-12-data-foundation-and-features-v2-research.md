# Round 1 Research Report — Data Foundation and Causal Features v2

**Verdict: READY_FOR_ROUND2**

The four milestones have concrete implementation contracts. Two compatibility decisions resolve the principal ambiguities in v2: preserve absent phases as finite, zero-duration markers with `NaN` sensor statistics, and export rolling robust z-scores for all 237 continuous features.

Round 1 remained read-only. No repository files were created, modified, or deleted. No telemetry workbook was re-parsed. FC60 verification used its single 294-row table in memory.

## 1. Executive Findings

| Item | Confirmed or recommended decision |
|---|---|
| Timestamp repair | Preserve existing Historian and Excel serial epochs. Convert naive ISO timestamps through local Python `datetime`. |
| Ingestion | Recursive, workcenter-aware, SHA-256 deduplicated, process-parallel, Parquet-cached ingestion behind a new API. |
| FC60 mapping | `Cav.` → workcenter, `BC` → barcode, `Cls.` → classification. |
| Blackout rejection | Reject internal recording gaps exceeding 120 s or pulse durations exceeding 1,800 s. Preserve next-start context independently. |
| Missing unload bump | Close P4A after 5 s of observed post-zero settling. Retain empty B/P4B markers and suppress their features. |
| Base features | 263 `phase_sensor` columns, comprising 237 continuous, 9 counts and 17 flags. |
| Rolling features | 711 prior-window robust z-scores across K = 5, 10, 20. |
| Final schema | 974 predictor columns, 16 metadata columns and one target, totaling 991 columns. |
| Retention | Require 3,501/3,501 valid complete pulses to survive segmentation. |

All new numerical defaults below are proposed Round 2 configuration decisions. Historical measurements are distinguished from acceptance targets throughout.

## 2. Evidence and Scope

### 2.1 Inspected implementation

| Source | Relevant lines | Finding |
|---|---:|---|
| `src/capsule_leak_pred/data/raw_io.py` | 60–100 | Three timestamp parsing paths with inconsistent naive ISO interpretation. |
| `raw_io.py` | 103–118, 129–260 | Generic column detection, top-level serial ingestion and channel merging. |
| `src/capsule_leak_pred/data/segmentation.py` | 19–81 | Nine phase identifiers and existing dataclass contracts. |
| `segmentation.py` | 172–220 | Cycle filtering precedes neighbor-context calculation. |
| `segmentation.py` | 254–277 | Grid indexing and pulse-end-dependent pressure normalization. |
| `segmentation.py` | 373–428 | Zero-floor detection, valve-lift requirement and vacuum fallback. |
| `segmentation.py` | 450–503 | Positive-interval validation and phase reductions. |
| `scripts/validate_ratio_segmentation.py` | 408–409, 502, 531–536 | Requires finite vacuum endpoint and both late-phase keys. |
| `scripts/plot_leak_case_comparison.py` | 149, 323–342, 870–899 | Assumes nine phase keys and finite boundaries. |
| `tests/test_segmentation_invariance.py` | 143–249 | Four existing invariance cases must remain unchanged. |
| `docs/archive/stage1_3_foundation/2026-12-11-feature-importance-evaluation-v1-artifacts/features.py` | 27–125, 128–288, 295–471 | Canonical 257-feature prototype and numerical conventions. |

The existing `normal_features.csv` contains 3,498 rows and 257 columns. It is suitable for aggregate scale inspection. Its row count is not the new pipeline's retention denominator.

### 2.2 Reconciled dataset accounting

| Stage | Expected count | Evidence |
|---|---:|---|
| Numeric barcode observations | 3,505 | v2 Section 2 |
| Export boundary exclusions | 2 | v2 Section 2 |
| Raw cycle detections | 3,503 | v2 Section 2 |
| Cross-blackout exclusions | 2 | v2 Section 2 |
| Continuous complete pulses | 3,501 | Derived |
| Previously successful segmentations | 3,499 | v2 Section 2 |
| Recoverable no-bump stops | 2 | v2 Section 2 |
| Required retained segmentations | 3,501 | Round 2 acceptance |

The target is zero lost valid cycles. The stated 99.9% threshold alone would permit three losses and is insufficient as the sole acceptance assertion.

## 3. Milestone 1 — Ingestion and Cache

### 3.1 Public API

Implement in `src/capsule_leak_pred/data/raw_io.py` and export through `data/__init__.py`.

```python
def load_raw_channels(
    raw_dir: Path,
    target_tags: tuple[str, ...] = DEFAULT_TARGET_TAGS,
    good_quality_tokens: tuple[str, ...] = DEFAULT_GOOD_QUALITY_TOKENS,
) -> dict[str, pd.DataFrame]:
    ...
```

Preserve existing positional arguments, default values, immediate-directory discovery and the `{tag: DataFrame[t_sec, val]}` return contract. Retain the original annotation types where they differ from this illustrative signature.

```python
def load_workcenter_channels(
    raw_dir: Path,
    *,
    cfg: Mapping[str, Any],
    force_rebuild_cache: bool = False,
) -> dict[str, dict[str, pd.DataFrame]]:
    ...
```

```python
def load_fc60_labels(
    raw_dir: Path,
    *,
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    ...
```

The recursive loader returns `{workcenter: {tag: channel}}`. The label loader returns `meta_workcenter`, `meta_barcode`, `fc60_class` and `target_leak`.

Share discovery and parsing internally. The build entry point should construct one source manifest and reuse it across telemetry and label ingestion.

### 3.2 Workbook classification and normalization

The inspected telemetry header is:

```text
Workcenter, Tag, TimeStamp, QualityState, Value, Aggregate
```

Use the worksheet's `Workcenter` field. Never infer machine identity from source filenames.

| Classification | Required evidence |
|---|---|
| `timeseries` | Valid XLSX archive and recognized telemetry fields, including workcenter for recursive ingestion. |
| `fc60_labels` | Valid table containing `Cav.`, `BC`, `Cls.`. |
| `corrupt` | Invalid ZIP or structurally unreadable workbook. |
| `unsupported` | Readable workbook with neither recognized schema. |

Use the existing standard-library ZIP/XML approach, including shared strings and inline strings. Resolve worksheet/table relationships through workbook metadata. Normalize workcenters with `strip().upper()` and preserve barcode identifiers as text.

Deduplicate identical file contents before XML parsing. Handle known archive/XML corruption explicitly and record counts. Propagate unexpected implementation errors.

Retain existing quality filtering and tag matching. Merge deterministically using source order independent of process completion, stable timestamp ordering and the existing duplicate-time policy.

### 3.3 Timestamp contract

At `raw_io.py:60–100`, preserve Historian parsing and Excel serial conversion. Change only the ISO conversion branch.

```python
ts = pd.Timestamp(value)
if ts.tzinfo is None:
    return ts.to_pydatetime().timestamp()
return ts.timestamp()
```

This preserves the current host-local interpretation of naive source timestamps and respects explicit offsets. Python documents this distinction in [datetime.timestamp](https://docs.python.org/3/library/datetime.html#datetime.datetime.timestamp).

Use millisecond-resolution equivalence tests with absolute tolerance `1e-6 s` and zero relative tolerance. Include explicit-offset ISO and UTC representations of the same instant.

The existing deployment assumes UTC+08:00 local time. Record the effective timezone policy in the cache manifest and build audit. A host timezone change must invalidate cached timestamps.

### 3.4 Cache identity and atomic publication

Proposed `configs/data.yaml` settings:

```yaml
raw_dir: data/raw
cache_dir: data/interim/channels_cache
recursive: true
max_workers: 8
hash_chunk_bytes: 1048576
cache_schema_version: 2
timestamp_policy: naive_host_local_v2
parquet_engine: pyarrow
compression: zstd
```

Carry current tag and quality defaults into configuration without changing their meaning.

Compute the content-addressed key as:

```text
SHA256(canonical_json({
    unique_telemetry_sha256s: sorted(...),
    cache_schema_version,
    parser_version,
    timestamp_policy,
    effective_timezone,
    target_tags,
    good_quality_tokens,
    merge_policy,
    dtype_contract
}))
```

Canonical JSON uses UTF-8, sorted keys and stable separators.

- Stream file hashes before parsing. Persist a digest-indexed classification catalogue so warm loads avoid XML parsing.
- Separate FC60 identity from the telemetry cache key. A label-only replacement must refresh labels without reparsing channels.
- Store per-workcenter, per-tag Parquet files under a generation directory. Preserve `t_sec` as `float64`, numerical sensor values as `float64`, and barcode values as strings.
- Record row counts, column order and logical dtypes in the cache manifest.
- Publish closed temporary files through same-directory `os.replace`. Publish the completed manifest last. Readers accept only complete matching generations.
- A forced rebuild bypasses reads and republishes a complete generation. Never expose partially replaced generation contents.
- Added, removed or changed distinct telemetry content, parser changes, schema changes and configuration changes invalidate the relevant cache. Identical duplicate copies and filename changes do not.

Use staging-generation directories with an atomically replaced manifest pointer for concurrent-reader safety. [Python `os.replace`](https://docs.python.org/3/library/os.html#os.replace) and [pandas Parquet I/O](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_parquet.html) support this design.

### 3.5 Windows execution boundary

Use a module-level worker:

```python
def _parse_telemetry_worker(
    job: TelemetryParseJob,
) -> TelemetryParseResult:
    ...
```

Pass only picklable paths, digests, tuples and primitive configuration values. Open ZIP/XML resources inside workers. Return compact channel arrays and aggregate diagnostics.

The parent owns discovery, deduplication, deterministic merging and cache publication. Workers never publish shared cache files.

Guard CLI execution with `if __name__ == "__main__":`. Avoid closures, lambdas and inherited file handles. See [ProcessPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor) and [multiprocessing start methods](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods).

The inspected environment provides Python 3.12.10, pandas, NumPy, PyYAML and PyArrow. Neither `openpyxl` nor `fastparquet` is required.

## 4. Milestone 2 — Cycle Detection and Segmentation

### 4.1 Configuration and dataclasses

Add the following settings to the corresponding existing sections of `configs/segmentation.yaml`:

```yaml
max_recording_gap_in_pulse_sec: 120.0
max_pulse_duration_sec: 1800.0
no_unload_bump_post_zero_settle_sec: 5.0
```

Append defaulted fields without changing positional compatibility.

```python
# CompleteCycle
is_post_recording_break: bool = False

# CycleSegmentationResult, after phases
has_unload_bump: bool = True
```

Keep `segment_cycle_phases`' existing seven-argument interface. Preserve the ordinary segmentation path, including the existing zero-pressure bump and vacuum fallback rules.

### 4.2 Break rejection and neighbor semantics

At `segmentation.py:172–220`, compute pressure discontinuities once:

```python
break_after = np.flatnonzero(
    np.diff(p_t) > max_recording_gap_in_pulse_sec
)
raw_up_times = p_t[up_indices]
```

For each paired pressure up-crossing `u` and down-crossing `d`:

1. Preserve existing minimum-duration, export-margin and barcode-binding requirements.
2. Reject when `p_t[d] - p_t[u] > 1800.0`.
3. Reject when any discontinuity index satisfies `u <= i < d`.
4. Count rejection reasons independently, with a separate unique rejected-pulse total.

Use sorted-index `searchsorted` for discontinuity membership. Include the down-crossing sample in the internal-gap test.

For every accepted pulse:

```python
j = np.searchsorted(raw_up_times, t_end, side="right")
next_gap = (
    raw_up_times[j] - t_end
    if j < len(raw_up_times)
    else None
)
has_next = next_gap is not None and next_gap <= downtime_gap_sec
```

The raw crossing vector remains intact throughout filtering. This preserves `has_next_tire=True` for the verified predecessor cycles 804 and 2836.

Calculate `prev_gap_sec` against the previous retained complete pulse. For the current cycle, set `is_post_recording_break=True` when a pressure discontinuity exists between the previous retained end and the current start. Include discontinuities inside rejected intervening pulses. For the first retained cycle, inspect the available preceding recording interval.

```python
is_post_downtime = (
    is_post_recording_break
    or (prev_gap is not None and prev_gap > downtime_gap_sec)
)
```

A rejected long pulse without a recording discontinuity must not automatically produce a recording-break flag.

### 4.3 Exact no-bump closure

At `segmentation.py:373–394`, retain existing normalized pressure and valve thresholds, search origin and search horizon.

| Condition | Action |
|---|---|
| Zero floor absent | Preserve existing segmentation failure. |
| Zero floor followed by qualifying valve lift | Preserve existing bump/vacuum algorithm. |
| Zero floor observed, no lift, `has_next_tire=True` | Preserve existing failure. |
| Zero floor observed, no lift, `has_next_tire=False` | Apply the new no-bump closure. |

For the recoverable branch:

```text
zero_s = first observed normalized pressure <= zero_floor
end_s = min(zero_s + 5.0, existing_search_end_s, observed_support_end_s)
```

`observed_support_end_s` must exclude any ZOH extension beyond available pressure/valve observations. Preserve half-open grid semantics and include the first zero-floor observation.

The five-second settling interval is an explicit engineering default. It is distinct from the existing `no_bump_fallback_offset_sec=3.0`, which applies after valve closure.

Retain P0 through P3B unchanged. Close `P4A_Exhaust` at `end_s`.

| Result field | Value |
|---|---|
| `has_unload_bump` | `False` |
| `vacuum_capped_by_stop` | `False` |
| `Bump_Unload.start_s`, `.end_s` | `end_s`, `end_s` |
| `P4B_Vacuum.start_s`, `.end_s` | `end_s`, `end_s` |
| Both marker durations | `0.0` |
| All nine sensor statistics on each marker | `NaN` |

Construct the two markers explicitly. Bypass the positive-duration assertion and one-sample expansion at `segmentation.py:450–503` only for these recognized missing phases.

Do not construct fake sensor observations or execute empty-slice reductions.

### 4.4 Legacy compatibility

The finite marker convention is necessary because validation executes `int(round(t_end_vac))`, and both legacy scripts directly index all nine phases.

Existing four invariance tests retain their positive-duration requirements for ordinary cycles. Add a separate test for the explicitly absent-phase contract.

One residual presentation limitation remains. The unchanged legacy plot renderer extends its vacuum band to the zoom limit and can visually imply an absent vacuum phase. The new feature table must use `has_unload_bump` as the authoritative availability indicator. The prohibited plotting-script changes remain outside Round 2.

## 5. Milestone 3 — Canonical Feature Contract

### 5.1 Package ownership

| File | Responsibility |
|---|---|
| `features/__init__.py` | Public extraction, rolling and assembly exports. |
| `features/phase_sensor.py` | Phase slicing, physical features and cross-phase features. |
| `features/rolling.py` | Run construction, historical median/MAD and robust scores. |
| `features/table.py` | Metadata, unique keys, FC60 join, schema and audit assembly. |
| `configs/features.yaml` | Thresholds, early window, rolling windows, scale floors and output locations. |
| `scripts/build_feature_table.py` | Thin CLI, orchestration, timing and output publication. |

Preserve the v1 artifact as immutable reference material.

### 5.2 Exact base feature list

Use phase codes:

```text
P0, P1, P2A, P2B, P3A, P3B, P4A, B, P4B
```

Expand each group over all nine phases in the listed order.

**Temperature — 117 columns**

```text
temp_{phase}_{
    mean_c,
    median_c,
    std_c,
    min_c,
    max_c,
    p25_c,
    p75_c,
    p90_c,
    p95_c,
    rise_slope_c_per_s,
    fall_slope_c_per_s,
    mean_abs_step_c,
    rel_to_prior_min_mean_c
}
```

**Valve — 63 columns**

```text
valve_{phase}_{
    mean_pct,
    max_pct,
    min_pct,
    std_pct,
    mean_abs_rate_pct_per_s,
    switch_count,
    frequent_switch
}
```

**Pressure — 54 columns**

```text
pressure_{phase}_{
    mean_bar,
    max_bar,
    min_bar,
    std_bar,
    mean_abs_rate_bar_per_s,
    trend_bar_per_s
}
```

**Special and cross-phase — 29 columns**

```text
temp_P2A_drop_c
temp_P2A_rebound_c
temp_P4A_rise_c
temp_P4A_rise_defined
temp_P4A_peak_c
temp_P4A_time_to_peak_s
temp_P4B_early_rise_c
temp_P4B_early_rise_slope_c_per_s
temp_steady_mean_c
temp_steady_peak_c
temp_steady_std_c
temp_release_range_c

valve_steady_std_pct
valve_steady_stable_lt_2_pct
valve_P4A_open_to_zero_rate_pct_per_s
valve_P4A_open_to_zero_observed

pressure_P4A_decay_to_zero_s
pressure_P4A_decay_to_zero_observed
pressure_P4A_decay_to_zero_floor_s
pressure_P4A_decay_to_zero_floor_observed
pressure_steady_std_bar

cross_steady_temp_pressure_corr
cross_steady_temp_pressure_corr_defined
cross_steady_temp_valve_corr
cross_steady_temp_valve_corr_defined
cross_P4A_rise_valve_mean_pct
cross_P4A_rise_pressure_std_bar
cross_steady_valve_to_pressure_std_ratio
cross_steady_valve_to_pressure_std_ratio_defined
```

| Group | Continuous | Count | Flag | Total |
|---|---:|---:|---:|---:|
| Temperature phase | 117 | 0 | 0 | 117 |
| Valve phase | 45 | 9 | 9 | 63 |
| Pressure phase | 54 | 0 | 0 | 54 |
| Special and cross-phase | 21 | 0 | 8 | 29 |
| **Total** | **237** | **9** | **17** | **263** |

Remove both original compensation-index columns and all nine cycle-wide temperature-minimum features.

### 5.3 Numerical definitions

Preserve the v1 half-open, one-second ZOH phase slices, finite-sample summaries, population standard deviations, percentiles, directional OLS clipping and switch definitions.

| Feature | Exact calculation |
|---|---|
| `rel_to_prior_min_mean_c` | Current phase temperature mean minus the minimum finite temperature sample observed from P0 through the current phase, inclusive. |
| `temp_P2A_drop_c` | First finite P2A temperature minus its minimum. |
| `temp_P2A_rebound_c` | Last finite P2A temperature minus its minimum. |
| `temp_P4B_early_rise_c` | Last minus first finite temperature in `[P4B.start, min(P4B.start + 30 s, P4B.end))`. |
| `temp_P4B_early_rise_slope_c_per_s` | Signed OLS temperature slope over the same early interval, requiring two distinct observation times. |
| `pressure_P4A_decay_to_zero_floor_s` | Elapsed time from the first P4A pressure maximum to the first subsequent sample satisfying `p / p_high <= zero_floor`. |
| `pressure_P4A_decay_to_zero_floor_observed` | 1 when the relative floor is reached, otherwise 0. |
| `cross_steady_valve_to_pressure_std_ratio` | `valve_steady_std_pct / pressure_steady_std_bar`, requiring finite inputs and strictly positive denominator. |
| `cross_steady_valve_to_pressure_std_ratio_defined` | 1 when that ratio is defined, otherwise 0. |

Retain the original absolute-zero pressure decay pair for comparison. Apply its existing right-censoring convention to the new relative-floor duration. Use the segmentation result's `p_high` and configured `zero_floor` directly.

An undefined mechanical ratio returns `NaN` with its defined flag set to zero. Do not divide by an arbitrary epsilon.

Maintain original steady-state semantics using P2B and P3B. Preserve v1 correlation and censoring conventions. Remove temperature dependence from the replacement mechanical ratio.

For `has_unload_bump=False`:

- All 52 B/P4B phase features are `NaN`, including counts and flags.
- Both P4B early metrics are `NaN`.
- `temp_release_range_c` is `NaN` because the full release interval is incomplete.
- P4A and earlier features remain available.
- Rolling scores for absent current measurements remain `NaN`.

### 5.4 Metadata and availability

Export exactly 16 metadata fields:

```text
meta_workcenter
meta_barcode
meta_cycle_idx
meta_t_cure_start
meta_t_cure_end
meta_cycle_duration_sec
meta_prev_gap_sec
meta_next_gap_sec
meta_is_post_downtime
meta_is_post_recording_break
meta_has_next_tire
meta_has_unload_bump
meta_vacuum_capped_by_stop
meta_p_high
meta_p_mid_ratio
meta_v_shape
```

Keep all metadata out of the predictor selection and rolling feature expansion.

`feature_schema.json` records each column's name, group, numerical type, unit, source phases, availability, missingness semantics and rolling eligibility.

| Feature dependency | Availability |
|---|---|
| P0 through P3B phase-local and cumulative features | `post_pulse_for_phase_k` |
| P2A thermal features | `post_pulse_for_phase_k`, phase P2A |
| Steady features | `post_pulse_for_phase_k`, phase P3B |
| P4A, B, P4B and release features | `post_cycle` |
| Rolling scores | Same availability as their current base feature |
| Next-gap and stop-dependent metadata | `post_cycle` |
| FC60 outcome | `label_only` |

`segmentation.py:272–277` derives `p_mid_ratio` from a pulse-end-relative window. Consequently, early-phase availability is conditional on completed-pulse segmentation. Step 3 must independently validate online boundary availability.

## 6. Causal Rolling Median and MAD

### 6.1 Window definition

```yaml
rolling:
  windows: [5, 10, 20]
  min_history: 3
  normal_scale: 1.4826
  export: robust_z_only

p4b_early_window_sec: 30.0
```

Sort each workcenter by `meta_t_cure_start`, breaking ties with `meta_cycle_idx`. Define a new run whenever either reset flag is true. Include the reset row as the first observation of the new run.

For each continuous feature \(x\), row \(i\) and window \(K\):

\[
W_{i,K}=\{x_j:\max(r,i-K)\leq j<i,\ x_j\text{ finite}\}
\]

Here \(r\) is the current run's first row.

\[
m_{i,K}=\operatorname{median}(W_{i,K})
\]

\[
d_{i,K}=\operatorname{median}_{x\in W_{i,K}}|x-m_{i,K}|
\]

\[
z_{i,K}=
\frac{x_i-m_{i,K}}
{\max(1.4826d_{i,K},f_x)}
\]

Return `NaN` for missing current observations or fewer than three finite historical observations.

Reference implementation:

```python
history = series.shift(1)
window = history.rolling(K, min_periods=3)
median = window.median()

def window_mad(values: np.ndarray) -> float:
    center = np.nanmedian(values)
    return float(np.nanmedian(np.abs(values - center)))

mad = window.apply(window_mad, raw=True)
scale = (1.4826 * mad).clip(lower=mad_floor)
robust_z = (series - median) / scale
```

Execute inside each workcenter/run group. Do not shift a second time or calculate deviations from different historical medians.

Use a vectorized NumPy window implementation if necessary for performance, with exact equivalence tests against the reference above. The mathematical conventions agree with [SciPy MAD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html), [pandas rolling](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html) and [pandas shift](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.shift.html).

### 6.2 Scale floors

Aggregate inspection of the existing reference CSV found zero between-cycle MAD in 9/18 temperature slopes, 14/37 valve-level features, 4/10 valve-rate features and 4/37 pressure-level features.

The following defaults use rounded aggregate scale estimates. They are engineering priors pending training-only sensitivity evaluation.

| Feature family | Aggregate diagnostic | Proposed floor |
|---|---:|---:|
| Temperature levels, rises, drops and ranges | 0.0311 | 0.03 C |
| Temperature mean absolute steps | 0.000104 | 0.0001 C |
| Temperature slopes | 0.0000722 | 0.0001 C/s |
| Valve levels and standard deviations | 0.0181 | 0.02 percentage points |
| Valve rates | 0.00148 | 0.002 percentage points/s |
| Pressure levels and standard deviations | 0.000372 | 0.0005 bar |
| Pressure rates and trends | 0.00000801 | 0.00001 bar/s |
| Correlations | 0.00116 | 0.001 |
| Durations and peak times | 1 s grid | 1.0 s |
| Mechanical standard-deviation ratio | New feature | 0.1 percentage points/bar |

The diagnostic equals one tenth of the tenth percentile of positive per-feature MADs within the inspected family. The ratio floor is provisional because the replacement feature does not exist in the reference CSV.

Store the explicit mapping in `configs/features.yaml`. Apply floors to scaled MAD. Do not recompute configuration constants from the production dataset, validation set or labels.

### 6.3 Export

Use:

```text
{base_feature}__robust_z_k5
{base_feature}__robust_z_k10
{base_feature}__robust_z_k20
```

Export only the standardized scores. Median and MAD remain intermediate quantities.

| Column group | Count |
|---|---:|
| `phase_sensor` | 263 |
| `rolling_robust_z` | 711 |
| `metadata` | 16 |
| `target` | 1 |
| **Total** | **991** |

## 7. FC60 Join and Dataset Publication

### 7.1 Verified label schema

The sole FC60 table spans `A1:T295`.

| Source | Interpretation | Verified aggregate |
|---|---|---:|
| `Cav.` | Workcenter | 114 distinct, zero nulls |
| `BC` | Barcode text | 294 distinct, zero nulls |
| `Cls.` | Classification | 294 recognized values |
| `(Cav., BC)` | Composite key | 294 unique pairs |

The competing workcenter candidates produced distinct counts of 123, 29 and 6. `Cav.` matches the plan's machine cardinality.

| Classification | Rows | `target_leak` |
|---|---:|---:|
| `X/` | 265 | 1 |
| `O/` | 22 | 0 |
| `S/` | 5 | -1 |
| `R/` | 2 | -1 |
| Unmatched telemetry | Build-dependent | 0 |

The initial build must confirm actual cross-source CU412 key matching. Header and label-table inspection cannot establish telemetry overlap independently.

### 7.2 Join contract

1. Normalize both workcenter columns identically.
2. Preserve both barcode columns as trimmed text.
3. Reject null or duplicated composite keys on either side.
4. Complete all rolling calculations before joining labels.
5. Perform a left join with `validate="one_to_one"` and a temporary merge indicator.
6. Assign unmatched rows zero and preserve excluded rows as `-1`.
7. Assert unchanged telemetry row count and unique output keys.

Use `int8` for `target_leak`. Exclude `-1` only during downstream supervised training. Such rows remain valid historical sensor observations.

The join cardinality assertion follows [pandas merge validation](https://pandas.pydata.org/docs/reference/api/pandas.merge.html).

### 7.3 Deliverables

| Output | Required contents |
|---|---|
| `data/processed/cu412_wide_features.parquet` | Deterministically ordered 991-column table. |
| `data/processed/feature_schema.json` | Ordered column definitions, units, availability, feature groups, rolling parameters and exclusions. |
| `data/processed/dataset_build_audit.json` | Aggregate source counts, rejections, recovery counts, uniqueness, label coverage, feature counts, missingness, timing and configuration fingerprints. |

Use strict JSON serialization with `allow_nan=False`. Convert unavailable JSON statistics to `null`. Keep actual missing numerical feature values as Parquet nulls/NaNs.

The audit contains no raw filenames, individual barcode values or personal filesystem paths.

## 8. Milestone 4 — Tests and Acceptance

Preserve all four existing tests. Place new coverage in `tests/test_raw_io_and_features.py`.

| Test group | Required assertions |
|---|---|
| Timestamp parity | Historian, serial and naive ISO agree. Explicit timezone offsets preserve the same instant. |
| Workbook discovery | Nested telemetry, FC60, duplicate content and corrupt archives classified correctly. |
| Cache | Cold/warm exact DataFrame equality, dtype equality, invalidation on content/config changes and incomplete-generation rejection. |
| Windows workers | Spawn-compatible parsing of synthetic fixtures with multiple workcenters. |
| Blackout rejection | Internal gaps at 120 s accepted, above 120 s rejected. Durations at 1,800 s accepted, above 1,800 s rejected. |
| Neighbor context | Pre-break cycle retains its raw next start. First resumed cycle receives both reset flags. |
| No-bump recovery | No-next plus confirmed zero and absent lift produces positive P4A, two empty markers and `NaN` late features. |
| Existing bump behavior | Zero pressure with a valid valve lift remains a normal bump. |
| Temperature causality | Mutating later phase temperatures leaves earlier prior-minimum features unchanged. |
| Pressure invariance | Uniform pressure scaling preserves relative-floor crossing duration. |
| Window-local MAD | Compare direct historical-window recomputation with implementation for every K. |
| Cold start and reset | First three rows after each reset lack rolling scores. Fourth row becomes eligible with three finite predecessors. |
| Zero MAD | Constant history produces a finite floor-scaled score and no infinity. |
| Machine isolation | Interleaved machines cannot influence each other's histories. |
| Label independence | Permuting outcomes leaves all 974 predictor columns unchanged. |
| Composite key | Duplicate telemetry or FC60 keys fail. Equal barcode text across distinct machines remains valid. |
| Schema | Exact ordered 263/711/16/1 breakdown, complete floor mapping and no removed feature names. |

Use synthetic identifiers without numeric barcode literals in tracked tests.

### 8.1 Numerical MAD regression oracle

For history `[1, 2, 3, 100, 101]` and current value `4`:

```text
historical median = 3
absolute deviations = [2, 1, 0, 97, 98]
historical MAD = 2
scaled MAD = 2.9652
robust z = 1 / 2.9652
```

This directly detects nested historical-centering errors.

### 8.2 Round 2 commands

Run the focused new tests first, then execute the complete acceptance sequence using the plan's designated Python interpreter.

```powershell
python -m unittest tests.test_raw_io_and_features -v
python -m unittest discover -s tests -v
python -m py_compile scripts/validate_ratio_segmentation.py scripts/plot_leak_case_comparison.py
python scripts/build_feature_table.py --force-rebuild-cache
python scripts/build_feature_table.py
git --no-optional-locks status --short --untracked-files=all
git --no-optional-locks diff --stat
```

Capture cold outputs before the warm build. Compare ordered column names, dtypes, row order, null masks and exact values. Record Parquet byte digests separately and investigate any difference. Compare audit JSON excluding volatile timing and cache-hit fields.

Verify the existing `load_raw_channels(Path("data/raw"))` call independently.

| Acceptance gate | Required result |
|---|---|
| Existing invariance tests | 4/4 pass |
| Complete valid segmentation | 3,501/3,501 |
| Blackout phantom removal | 2 |
| Recovered no-bump cycles | 2 |
| Pre-blackout neighbor preservation | Both verified predecessors |
| Composite-key duplicates | 0 |
| FC60 mapping | Verified CU412 positive retained |
| Predictor infinities | 0 |
| Cold/warm data mismatch | 0 |
| Warm ingestion | Under 3 s |
| Cold parallel ingestion | Target approximately 11–15 s |

Measure ingestion separately from segmentation, rolling computation and total build time. The v2 timing evidence concerns workbook ingestion.

No Round 2 test or timing result is claimed in this report.

## 9. Round 2 Disjoint Writer Assignment

All workers must use `gpt-6-luna`, `reasoning_effort="max"` and `fork_turns="none"`.

| Worker | Exclusive write ownership | Deliverable |
|---|---|---|
| Luna A — Data | `src/capsule_leak_pred/data/`, `configs/data.yaml`, `configs/segmentation.yaml` | Ingestion, timestamp repair, cache, FC60 parsing, cycle detection and missing-phase recovery. |
| Luna B — Features | `src/capsule_leak_pred/features/`, `configs/features.yaml`, `scripts/build_feature_table.py` | Feature extraction, rolling baselines, metadata, join, schema, audit and CLI. |
| Luna C — Verification | `tests/test_raw_io_and_features.py`, verification log, runtime execution | Synthetic regression fixtures, integration checks, full tests and cold/warm builds. |
| Commander | Approved enriched plan and final report | Contract review, leakage review, acceptance reconciliation and final verdict. |

Freeze the public API, phase identifiers, marker convention and column list before dispatch.

Luna A and B can implement concurrently. Luna C can prepare fixtures concurrently, then execute integrated verification after both implementations are available. Return failures to the original file owner.

Only Luna C executes production builds and owns verification logs. No `git commit`, `git push`, dependency installation or forbidden-script modification.

## 10. Subagent Log and Approval Decisions

### 10.1 Subagent log

| Agent | Model | Effort | Fork | Result |
|---|---|---|---|---|
| `data_spec` | `gpt-6-luna` | `max` | `none` | Verified ingestion signatures, segmentation branches, legacy consumers, FC60 schema and aggregate key uniqueness. |
| `feature_spec` | `gpt-6-luna` | `max` | `none` | Verified all 257 prototype features, exact numerical definitions, type counts and aggregate feature scales. |

The initial data review identified two implementation ambiguities. Targeted follow-up established the FC60 source mapping and confirmed the finite empty-marker compatibility strategy.

The repository did not contain a discoverable `report-template.md`. This report follows the v2 reporting requirements using eleven structured sections.

### 10.2 Decisions submitted for Hakimi approval

| Decision | Recommendation | Residual consideration |
|---|---|---|
| No-bump P4A closure | 5 s post-zero settle, bounded by observed support | New configurable engineering default. |
| Missing B/P4B representation | Finite zero-duration markers, `NaN` sensor features | Legacy zoom drawing remains semantically imperfect. |
| P4B early thermal window | 30 s | Freeze before downstream model evaluation. |
| Rolling scope | All 237 continuous features, z-scores only | 711 derived columns increase downstream feature-selection requirements. |
| MAD floors | Adopt Section 6.2 | Mechanical ratio floor is provisional. |
| Duplicate keys | Fail immediately on either input | No implicit aggregation or label precedence. |
| FC60 mapping | `Cav.` and `BC` | Confirm actual telemetry overlap during Round 2. |

**No unresolved implementation blocker remains.** These decisions complete the Round 1 design contract and require Hakimi's normal Round 2 approval before repository writes.

## 11. Break-Room Note

Hakimi, the two missing tires were hiding behind a valve that never opened. Give me the green light and Luna can bring them back without making up a bump.