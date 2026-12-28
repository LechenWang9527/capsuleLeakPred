# Execution Report: CU412 Step 3 shadow alarms and early detection (v1)

## 1. Verdict

**PASS, 7/7 gates.** The online heat alarm fired at 129 s in P2B, 524.22 s before pulse end. Cumulative normal false alarms were 3/3,500. The offline hybrid met both budgets at K = 5, 10, 20. Track B exceeded the operational false-alarm target at every K.

## 2. Adopted Methodology & Plan Deepening Summary

- Fit only on normal starts before 2026-12-01. Reject positives at fit entry. Keep all three K values. December is calibration-free temporal evaluation on CU412, previously explored in Step 2. It provides no independent cross-machine validation.
- Track A uses prior-run-history median deltas within each uninterrupted run. The single reference tests P2B against its q99.5. Temp-AND requires P2B and P3B mean deltas each above max(q99.9, 4 C). With fewer than three predecessors or missing deltas, use absolute stage means above Cal-Nov q99.9 + 2 C. The single reference uses only P2B. No division by a local MAD, no index exceptions.
- Hybrid fires on Temp-AND OR pressure OR valve. Orient excursions from Cal-Nov medians toward low P2B pressure, faster decay, higher P2B valve mean and higher pooled steady valve SD. Require both pressure terms or both valve terms above their respective max(q99.9, floor), with floors 0.5 bar, 0.002 bar/s, 4 pp and 1 pp. A drop over 1 bar independently fires. AND uses minimum normalized score, OR maximum, strict cutoff 1.
- Track B uses the same six inputs. Fit separate sample means, SDs and correlations for absolute (217) and delta (2,619) rows. Use fixed identity shrinkage C = 0.9 R + 0.1 I and squared distance z' inv(C) z. Threshold at pooled Cal-Nov q99.5. This uses the [linear shrinkage principle](https://www.ledoit.net/ole1a.pdf) with a fixed weight and the [multivariate quadratic statistic](https://www.jmp.com/en/statistics-knowledge-portal/quality-and-reliability-methods/control-charts/multivariate-control-chart). Rank = 1 + count of strictly higher scores over all cycles. Margin = leak score minus highest normal score.
- Schema tags are post-pulse. Offline segmentation uses duration-scaled high pressure, an end-relative mid-pressure reference and forward confirmation (`data/segmentation.py:344-465`, `features/phase_sensor.py:217`). Online replay starts at the supplied cure-start event. At each integer second 0-600, hold only samples already received. Declare the [first stopping time](https://www.ssp.ece.upatras.gr/moustakides/downloads/slides/2002-leman.pdf) with ten consecutive breaches on one channel. Heat uses elapsed-time q99.9 + 2 C from 120 s. At 140-250 s pressure uses q0.1 minus 0.5 bar and valve uses q99.9 + 3 pp. Phase labels advance at 16 bar, after 85 s cooling, then below 16.4 and at or below 12.1 bar. End times enter only retrospective support and lead checks.
- Stress uses all 282 post-shift normals with at least ten predecessors. Freeze each history. Add s times the leak's K-specific two-stage excess, or dp to pressure and dp/150 to slope, or dv to valve mean, dv/2 to SD and -0.3 bar to pressure. Separate waveform tests start at 140 s. Use positive leak excess above November median, pressure offset dp(1 + elapsed/150), or valve mean/SD expansion with sag. Mechanical perturbations end at 250 s. Synthetic recalls measure these injections only.

## 3. Changes Made & Key Technical Notes

| File or location | Implementation |
|---|---|
| `configs/evaluation_step3.yaml:1` | Inputs, timing, limits, stress grid and rendering |
| `src/capsule_leak_pred/models/__init__.py:1`, `track_a.py:16`, `track_b.py:11` | Calibration contract, thermal and mechanical logic, two regularized reference distributions |
| `src/capsule_leak_pred/evaluation/step3_benchmark.py:31,98,150,186,220,298,333` | Read-only generation loader, fit isolation, comparison, replay, stress, snapshot and SVG rendering |
| `scripts/run_step3_benchmark.py:17`, `tests/test_step3_shadow_alarm.py:25` | CLI and nine regression tests |

## 3. Verification Results

| Gate | Verdict | Measurements |
|---|---|---|
| 1 | PASS | Cal-Nov 2,836, Dec pre-shift 260, post-shift 404, warmup 275, post-warmup 3,225 normals. 60 rows = 3 K x 4 methods x 5 strata. Positive fit raised ValueError. Replacing all 665 December rows and waveforms gave max_abs_diff = 0.0. |
| 2 | PASS | Each K gave 3,501/3,501 finite decisions, including 275 warmups. Cycles 3 and 1955 both 0. Cycle 3262 at 2026-12-07 01:45:57 hit 1/1. Hybrid FP 1/2,836 (0.353 per 1,000), 0/260 and 0/404. Sole hybrid FP was cycle 33, 2026-11-01 08:32:30, valve. |
| 3 | PASS | All covariance and precision matrices symmetric positive definite. Smallest eigenvalues across fits 0.149902 and 0.360836 respectively. Every method ranked the leak 1/3,501. Track B diagnostics below. |
| 4 | PASS | 3,500/3,500 normals replayed, 0 excluded. Heat at 129 s, P2B, lead 524.22 s against 653.22 s pulse. Retrospective segmentation independently located P2B at [112,268) s and P4A at 645 s. Three online FP (0.857 per 1,000), cycles 1472, 1620, 3151. Synthetic raw full/truncated first hits both P2B at 174 s, no hit through 173 s. Real truncated prefix reproduced 129 s. |
| 5 | PASS | 42 rows, 282 paired cycles per level. Minimum tested s with hybrid recall at least 95% was 0.35 for all K. At -2 bar, thermal 0/282, pressure, hybrid, Track B and online each 282/282. Median online alert 149 s. Mechanical Cal-Nov FP 1/2,836 (0.353 per 1,000). |
| 6 | PASS | Python 3.12.10. Compilation, targeted 9/9, full 40/40 and CLI all exited 0. No skips, errors or failures. |
| 7 | PASS | Five nonempty data files, three visually inspected PNGs. Zero workbook names, standalone numeric identifiers, known barcodes, personal paths or emoji. Protected inventory unchanged across 130 files by path, size and modification time. |

Track B at its q99.5 operating threshold. Rates are per 1,000 normals. Both matrix condition numbers agree within rounding. Warmup condition 18.488 for every K. Full precision in `track_comparison.csv` and `step3_summary.json`.

| K | q99 | q99.5 | Post-warmup condition | Cal-Nov FP rate | Post04 FP rate | B margin | Hybrid margin |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 23.849143 | 31.016933 | 8.315 | 5.289 | 14.851 | 1516.791 | 5.247 |
| 10 | 23.007945 | 27.107597 | 9.477 | 5.289 | 19.802 | 1111.464 | 5.130 |
| 20 | 21.559478 | 26.897565 | 11.348 | 5.289 | 17.327 | 757.126 | 5.214 |

- Thermal s = 0.10/0.20 gave hybrid recall 2.13/93.62%, 3.19/92.55%, 4.26/91.49% in K order. All larger levels gave 100%. Online recall at 0.35 was 30.14%, reaching 100% at 0.50. Track B first reached 95% at 0.20/0.20/0.35.
- Pressure at -0.5/-1/-2/-3 bar gave hybrid recall 46.81/100/100/100%. Valve at +3/+6/+10/+15 pp gave 0/70.92/100/100% via valve alone. Track B reached 100% on both mechanical grids. Thermal-only recall was zero throughout both.
- `experiments/cu412_step3_v1/` contains the JSON config, fit, HEAD and metric snapshot, 60 comparisons, 601 timeline rows, 42 stress rows and 149 audit records (146 offline method/window flags plus three online). `reports/figures/cu412_step3_v1_fig{1,2,3}_*.png` measure 2250 x 1230, 2250 x 1188 and 2250 x 1042 pixels.

| Verification command | Exit | Result |
|---|---:|---|
| `python -m py_compile` on expanded model glob, benchmark, CLI and tests | 0 | 6 files |
| `python -m unittest tests.test_step3_shadow_alarm -v` | 0 | 9 passed |
| `python -m unittest discover -s tests -v` | 0 | 31 prior + 9 new passed |
| `python scripts/run_step3_benchmark.py --config configs/evaluation_step3.yaml` | 0 | End-to-end export |
| Artifact and privacy scan, PNG decode, `git status --short` | 0 | 8 artifacts, zero hits |

Log at `docs/archive/stage1_3_foundation/_logs/2026-12-12-step3-shadow-alarm-and-early-detection-v1-verify.log`. Existing Step 2 and dispatch files retained. New work limited to Step 3 and the model package initializer. No commit or push.

## 4. Execution & Worker Notes

Solo execution, zero subagents. Keep the hybrid for cycle review and the separate prefix detector for shadow timing. Only one real positive exists. Replay assumes a supplied start event and covers 0-600 s. The lead is relative to cure end, with no independent mold-opening timestamp.

## 6. Break-Room Note to Hakimi

Both MAD spikes stayed quiet. The valve branch earned its keep.
