# Step 1 v3 implementation contract

The ten numbered findings in the v2 audit govern the delta. Preserve the v2 3,501 x 1,043 publication, offline boundaries, configured thresholds, rolling history, row order and dtypes. Accept the measured eight-worker cold baseline. No tuning or fitting.

## Shared contract frozen before dispatch

- Keep `zoh_resample_single(t_anchor: float, t_arr: np.ndarray, v_arr: np.ndarray, grid: np.ndarray) -> np.ndarray`. For sorted nonempty sources, return aligned float64 on the unchanged grid. At q = t_anchor + grid, use the last source at or before q, including equality. Both q < first and q > last yield NaN. No fill, clipping to a future value, trimming or reindexing.
- Keep `segment_cycle_phases(p_1s, v_1s, t_1s, grid, cycle_dur_s, has_next_tire, cfg) -> Optional[CycleSegmentationResult]`. Prefix gaps are channel-specific. Use observed support for P0 and reference windows, preserve valid partial prehistory, reject insufficient required support with None, and never infer a pre-observation transition. Preserve existing trailing support and recovery rules. B passes arrays unchanged and skips None as before. No new positional or keyword arguments across modules.
- Use [NumPy insertion semantics](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html) for both right-minus-one ZOH and left/left half-open slicing. Preserve empty slices.

## A. Ingestion and segmentation

- MAJOR-01, raw_io.py L388-L473. Catch explicit archive, XML, encoding and format faults only. Translate malformed relationships and string references locally. Preserve [worker exceptions through result retrieval](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.Future.result).
- MAJOR-02, segmentation.py L449-L475. Require observed closure after exhaust onset before the first qualifying lift at or beyond the pressure floor. Preserve intermediate ramps. An already-open valve cannot count as a lift. Retain stopped recovery only under the existing no-bump criteria. Verify 3,451 direct, 48 ramp and 2 recovery cases.
- MINOR-02, segmentation.py L99-L120, L361-L374. Apply the shared contract.
- MINOR-03/04, raw_io.py L522-L547, L814-L855 and data.yaml. Use explicit plant_timezone with a stable [ZoneInfo key](https://docs.python.org/3/library/zoneinfo.html#zoneinfo.ZoneInfo.key) and conversion-policy version consistent with observed UTC+08 wall time. Preserve explicit offsets. Include parser_version in classification validity, merge current compatible entries and publish sorted content by atomic replacement.
- MINOR-05, raw_io.py L961-L1000. Reject mixed workcenters with ValueError before merging legacy channels. Keep the four-workbook return contract.

## B. Feature interfaces

- MAJOR-03, table.py L93-L124, L381-L390, L547-L553. Export `select_supervised_dataset(frame, schema) -> tuple[pd.DataFrame, pd.Series]` from table and features. After rolling and joining, use target_leak membership in {0, 1}. Return aligned X and y with original indices and dtypes. Select exactly the schema's ordered 1,022 predictors, excluding every metadata and target field. Fail on incomplete or invalid allowlists. Retain excluded rows in history.
- MINOR-01, phase_sensor.py L377-L396. Slice the original grid as specified above. MINOR-06, L197-L200, L553-L563. Document p_high over [0, 0.40 * dur] using completed duration for relative P4A decay, retaining post_cycle availability and actual discrete endpoint semantics.
- MINOR-07, rolling.py L41-L43. Append strict_schema: bool = False, validate all expected base inputs when True and enable it in production assembly.

## C. Evidence gate

Start after A and B. Before writing tests or rebuilding, copy the existing Parquet under TEMP and assert SHA-256 `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03`. Remove only that backup on exit. Add tests for all ten findings including the five QC classes, real worker exceptions, both timezone probes, catalogue invalidation, fractional and empty slices, prefix gaps and four valve cases. Run v3 section 7 in order, checking each build against the retained baseline for exact values, axes and dtypes, plus schema, transition counts, legacy 665/665, script compilation and privacy. Record sanitized command results, failures and retries in the verification log. The controller checks status and diff once after C, reconciles evidence and writes the report.

## Boundaries

Apply v3 sections 4-6 literally. A and B own only their assigned production files. C owns additive tests, regenerated interim and processed data and the verification log. Keep raw inputs read-only, use explicit UTF-8, omit source filenames, barcode values, personal paths and decorative symbols. No changes to protected files, package installation, commit or push.
