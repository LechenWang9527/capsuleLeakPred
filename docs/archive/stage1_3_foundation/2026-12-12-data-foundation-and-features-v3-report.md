# Step 1 cold-audit remediation and hardening, v3

## 1. Verdict

**PASS for the v3 remediation and verification run.** All ten numbered findings have regression coverage. Both builds reproduced the original Parquet byte for byte. All 25 discovered tests passed. A separate independent cold re-audit has yet to issue a verdict.

## 2. Pre-flight Audit, Implementation Research & Plan Enrichment

The v2 audit sections 2 and 5.3 and the v2 report supplied the failure cases, reference cohort and baseline digest. The adjacent `-v3-enriched.md` froze signatures, causal support, selection order and ownership before implementation. It links the NumPy insertion rules and Python worker and timezone contracts. All line citations below refer to current files or the adjacent `-v3-verify.log`.

## 3. Step-by-Step Execution & Implementation Details

Source paths below are relative to `src/capsule_leak_pred/`. Test anchors refer to `tests/test_raw_io_and_features.py`.

| Finding | Implementation and invariant |
|---|---|
| MAJOR-01 | `data/raw_io.py:423` restricts corruption handling to archive, XML, encoding and localized format failures. Real process-pool tests inject RuntimeError and KeyError and require propagation. |
| MAJOR-02 | `data/segmentation.py:497-503` requires observed closure after exhaust onset before a qualifying lift at the pressure floor or later. Intermediate ramp samples retain the closed-state evidence. Stopped recovery retains the existing criteria. |
| MAJOR-03 | `features/table.py:147` and `features/__init__.py` expose `select_supervised_dataset(frame, schema)`. After rolling and joining, return aligned X and y for targets in {0, 1}. Enforce 1,022 ordered unique predictors. X/, O/, S/, R/ and UNMATCHED_NORMAL map to 1, 0, -1, -1 and 0. Excluded rows remain in sensor history. |
| MINOR-01 | `features/phase_sensor.py:377` uses left insertion at both endpoints. Fractional and empty intervals obey [start, end). |
| MINOR-02 | `data/segmentation.py:109,304` masks both sides of observed support. Reference and shaping windows use finite observations on the original grid. |
| MINOR-03 | `configs/data.yaml`, `data/raw_io.py:587,883` and `features/table.py:207-209` use the configured plant zone for naive timestamps and local display. Cache identity includes the zone key and conversion policy. Explicit offsets survive conversion. Tests distinguish MST and Denver from Phoenix. |
| MINOR-04 | `data/raw_io.py:609,634` checks parser version, merges compatible catalogue entries and publishes sorted content by atomic replacement. |
| MINOR-05 | `data/raw_io.py:1038` rejects multiple workcenters before a legacy channel merge. |
| MINOR-06 | `features/table.py:389` documents both relative P4A decay inputs. The p_high reference uses the front 40% of completed duration with the existing rounded, exclusive upper grid index and 10 s minimum. Availability remains post_cycle. |
| MINOR-07 | `features/rolling.py:34,49` defaults strict_schema to False. `features/table.py:560` enables validation of continuous and delta bases for assembly. |

Regression anchors include lines 400, 419, 453, 490, 640, 684, 730, 741, 751, 918, 963 and 1109. No existing assertion was relaxed.

## 4. Verification Results

All commands used the requested Python interpreter. Times in the first two rows are unittest times. Build times in parentheses are wrapper elapsed times.

| Command or probe | Observed result | Log lines |
|---|---|---|
| `python -m unittest tests.test_raw_io_and_features -v` | 21 passed in 6.699 s | 4-31 |
| `python -m unittest discover -s tests -v` | 25 passed in 9.051 s | 32-68 |
| `python scripts/build_feature_table.py --force-rebuild-cache` | Cache miss, ingestion 42.671 s, features 194.177 s, total 237.131 s (238.445 s) | 70-73 |
| `python scripts/build_feature_table.py` | Cache hit, ingestion 0.432 s, features 108.900 s, total 109.617 s (110.737 s) | 89-92 |
| Cold and warm parity | Exact values, dtypes, column order and Parquet bytes against the same verified pre-v3 copy | 82-87, 94-100 |
| Transition replay | 3,501 segmented, 0 failures, 3,451 direct, 48 gradual, 0 already-open, 3,499 observed closures, 2 no-bump recoveries | 108-111 |
| Legacy loader and script compilation | 665/665 segmented, 5 scripts compiled | 113-119 |
| Scoped privacy and temporary copy | 31 UTF-8 files, zero hits in each of four categories. Backup removal confirmed | 140-146 |

## 5. Quantitative Results & Artifacts

The wide table has 3,501 rows and 1,043 columns. The 263 phase-sensor, 711 robust-z and 48 delta columns supply all 1,022 predictors. The remaining 20 metadata fields and one target stay outside X.

| Artifact | SHA-256 |
|---|---|
| Pre-v3 copy and both builds of `data/processed/cu412_wide_features.parquet` | `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03` |
| Both v3 builds of `data/processed/feature_schema.json` | `9ce63aaf5b186f65272b6400128cd92f1d1635e31bf9f6551dd5998bcd35e66c` |

The schema digest changed with pressure provenance and plant-local timestamp documentation. The ordered data columns remained identical.

## 6. Subagent Dispatch Log

All three workers used gpt-6-luna, max reasoning and fresh contexts. A owned ingestion, configuration and segmentation. B owned the four feature modules and confirmed the shared timezone import. C started after both finished, copied and hash-checked the baseline before any other work, added tests, ran builds and verification, then removed the copy. A independently confirmed the historical inventory boundary read-only.

## 7. Deviations from Plan / Enriched Plan

The report follows the v2 eleven-section structure because the named template was absent from the tracked tree. The implementation uses Asia/Singapore to preserve the observed UTC+08 convention. B also routed local metadata rendering through the same zone, with the default for partial audits. No segmentation parameters or performance tuning changed.

The controller ran `git --no-optional-locks status --short --untracked-files=all` and `git --no-optional-locks diff --stat` once before writing this report. Status listed 58 untracked files and two modified package initializers. Tracked diff totaled 73 insertions and two deletions across those initializers. The data initializer was outside worker assignments. Most edited production files were already untracked, so those statistics cannot measure the v3 delta. No staging, commit, push or installation occurred.

## 8. Issues, Root Causes & Options

Two verification probes initially failed. Inline command quoting broke the cold parity probe (lines 75-80), and the first cohort probe lacked the package import path (102-106). Corrected probes succeeded against the existing outputs (82-87, 108-111).

The broad privacy scans (121-138) identified a historical ignored local inventory and the external launcher transcript. The inventory predates both builds. The transcript yielded 21 overlapping path detections across three checks (6 workspace, 8 profile, 7 pattern). Both files remain unchanged by the workers and must stay local. The passing scan covers source, tests, configuration, the available plan and verification text, and generated shareable schema and audit text. It excludes confidential data payloads. This report was written after that scan.

## 9. Open Risks & Unknowns

Cold ingestion exceeded the historical 21-22.5 s range. Warm ingestion exceeded the historical 0.4 s reference by 0.032 s. These single-run measurements do not isolate a cause. The v3 plan accepts the historical performance disposition and defers optimization. The plant zone is a configuration choice based on the observed offset. The offline phase contract still depends on completed-cycle information.

## 10. Recommended Next Actions

Run the independent cold re-audit against the ten numbered findings and retained evidence. Profile ingestion under matched conditions before changing worker count or parsing logic.

## 11. Break-Room Note

XiaoWang and Hakimi, the audit team's ramp cases earned their place in the regression suite. All 48 survived the stricter transition check.
