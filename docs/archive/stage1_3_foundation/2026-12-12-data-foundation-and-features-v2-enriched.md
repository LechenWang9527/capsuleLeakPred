# Data foundation and causal features v2 | Round 2 implementation contract

## 1. Authority and handoff

The v2 plan, Round 1 research sections 3 through 9 and approval addendum are normative. The addendum supersedes the 16-metadata, z-only, 974-predictor and 991-column references. Freeze these interfaces before implementation.

- A owns src/capsule_leak_pred/data/ and configs/{data,segmentation}.yaml. Preserve load_raw_channels positional defaults, top-level-only scope and tag frames, and the existing seven-argument segmenter. Export research section 3.1 loaders plus load_dataset_inputs(raw_dir, *, cfg, force_rebuild_cache=False) returning (workcenter_channels, labels, ingestion_audit) from one discovery pass. cfg is the parsed data.yaml mapping. Label columns in order are meta_workcenter, meta_barcode, fc60_class, fc60_grade, target_leak. Send B and C the aggregate audit keys and detection diagnostics interface immediately.
- B owns src/capsule_leak_pred/features/, configs/features.yaml and scripts/build_feature_table.py. Expose phase extraction, rolling, joining and table/schema assembly through features/__init__.py. Send C exact call signatures before test integration. Use the A handoff. CLI accepts --force-rebuild-cache and defaults to warm reuse.
- C owns tests/test_raw_io_and_features.py, the v2 verification log and all test/build execution. Prepare fixtures concurrently. Execute integrated checks only after both owners deliver. Return failures to their owner and rerun after fixes. Commander owns this file and the report.

## 2. Data and segmentation

Apply research sections 3-4 verbatim for parsing, normalization, timestamp interpretation, loader compatibility, manifest key, generation pointer and multiprocessing. Hash before XML, preserve deterministic source order and string identifiers, separate label refresh, reject incomplete cache generations. Grade comes from Grd. trimmed and uppercased, missing is null. Do not infer machine keys from paths.

Reject gaps >120 s including the down-crossing interval and durations >1800 s. Count reasons independently and rejected pulses once. Use raw next up-crossings, previous retained ends and break-aware reset flags. Preserve CompleteCycle.is_post_recording_break=False and CycleSegmentationResult.has_unload_bump=True defaults. For a stop with observed normalized zero and absent lift only, close P4A at the earliest of first zero plus 5 s, search end and observed support end. Include first zero. Preserve earlier phases. Emit finite coincident zero-duration Bump_Unload and P4B_Vacuum markers with nine NaN statistics each and vacuum_capped_by_stop=False.

## 3. Column and causality contract

Use research sections 5.2-5.4 names, order within groups and numerical definitions. Phase identifiers are P0, P1, P2A, P2B, P3A, P3B, P4A, B, P4B. Absent B/P4B masks all 52 phase fields, both early metrics, release range and dependent rolling outputs. Temperature references the finite prefix minimum. Use the 30 s early window, relative-floor and absolute-zero censored durations, positive-denominator mechanical ratio and P2B/P3B steady union. Preserve the pulse-end-dependent offline availability caveat and inherit source availability for derivatives.

Order groups as 263 phase_sensor (237 continuous, 9 counts, 17 flags), 711 robust_z, 48 delta, 20 metadata and int8 target_leak. Within rolling blocks use base-major order and K=5,10,20. Use the approval addition 2 whitelist in its exact order. Schema and audit must reconcile 759 rolling, 1,022 predictors and 1,043 total. Append meta_start_dt (host-local second precision), meta_cycles_in_run (zero-based int32), meta_qc_class and meta_qc_grade to the 16 research fields. QC fields and target are label_only. Exclude all metadata and outcome from X and rolling.

Within workcenter sort by cure start then index, restarting on either reset flag including that row. Use finite values in the previous K rows of this run, minimum three. Compute one median m and median absolute deviation about m per window. Output current minus m in physical units for the whitelist and divide that difference by max(1.4826 MAD, family floor) for all continuous bases. Freeze all ten floors from section 6.2. Missing current or insufficient history gives NaN. No label conditioning.

Require unique non-null normalized (Cav., BC) and telemetry pairs. Validate CU412 X/ count equals one when present before building. Join one-to-one left after rolling. Preserve X/=1, O/=0, S/ and R/=-1, unmatched=0 with UNMATCHED_NORMAL and null grade. Assert the CU412 positive at local 2026-12-07 01:45. Publish the three section 7.3 artifacts with strict anonymized JSON.

## 4. Acceptance and write boundaries

C executes section 8 including all test groups updated to 1,022 predictors, both new QC fields, deltas, both CU412 guards, actual top-level load with four workbooks and 665 segmented cycles, syntax/import compatibility without writing reports, and forced cold then warm production builds. Preserve cold artifacts for exact parity checks including byte hashes, nonvolatile JSON and dtypes. Record actual ingestion and overall times separately. Target cold about 11-15 s and warm below 3 s. Reconcile 3,501 retained, two distinct phantom rejections, both predecessors and resets, two recovered stops, one matched positive, zero duplicates and zero infinite predictors. Log sanitized commands, status, assertions and timings. Commander checks Git summaries and both JSON outputs.

Explicit UTF-8 for text. Raw data, existing reports, prior plans, legacy scripts and invariance tests are immutable. No installation, commits or pushes. No private paths, workbook names, barcode literals or decorative symbols in deliverables. Use only the designated interpreter and approved dependencies.
