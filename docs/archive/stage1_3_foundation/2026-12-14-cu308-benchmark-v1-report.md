# Execution Report: CU308 Six-Method Benchmark and Cross-Machine Transfer (v1)

## 1. Executive Summary and Answers to Research Questions

**Experimental verdict: 0/6 candidate positive events were detected by any evaluated method (online, offline 4D GMM, or CU412 transfer), despite 100.0% scorable coverage (1,945/1,945) and low false-alarm rates for all local methods.** Per protocol Section 5, this is a genuine negative experimental finding under the available CU308 telemetry (no `PressureInBladder_Actual`), not a pipeline failure. No parameters were retuned on the 6 evaluation events.

Answers to the three protocol questions (retrospective out-of-time evaluation, 2026-11-09 to 2026-11-30, `N = 1,945` cycles = `1,939` unmatched normal + `6` `X/` cycles / `6` distinct events):

1. **Early real-sample confirmation (B vs A)**: On CU308, `B` detected **0/6** events before 120 s (and **0/6** overall; lead relative to `A` is `NA`), adding **0** new normal false alarms relative to `A` (`3/1,939 = 1.55/1,000` for both `A` and `B`, `B` strictly superset of `A` verified). All 3 shared `post_recording_break` false alarms (`#1436`, `#1655`, `#2110`) triggered 86 to 93 s earlier in `B` (`36 s`, `43 s`, `36 s` vs `129 s` in `A`). Thus the two-sample + 9 s rule avoided extra false alarms on normal production, but CU308's 6 `X/` events lacked early thermal excursions.
2. **Recent trajectory (C10) vs prediction residual (E) vs cumulative CUSUM (F)**: All three met the online false-alarm budget (`<= 9/1,939`), with `C10` at `2/1,939` (`1.03/1,000`), `E` at `4/1,939` (`2.06/1,000`), and `F` at `4/1,939` (`2.06/1,000`), compared with `A` / `A_temp` at `3/1,939` (`1.55/1,000`). However, **all detected 0/6 events** (95% Wilson CI `[0.000, 0.390]`). Across the 6 `X/` events, `TemperatureLeakyBladder_Actual` remained near or below the fit-period median throughout `0-600 s` (Event 1 was markedly cooler than normal median; Events 2, 3, 5, 6 tracked the normal median within ~1-2 deg C; Event 4 was a mild cold-start cycle still 6.71 deg C below local `A_temp` limit).
3. **Cross-machine direct transfer (T) and offline 4D GMM (D)**:
   - **Direct transfer `T` failed severely**: Reconstructed CU412 Step 3 temperature bounds applied unchanged to CU308 produced **0/6** hits and **180/1,939** false alarms (`92.83/1,000`, 95% Wilson CI `[80.71, 106.57]`; plus `14/253 = 55.34/1,000` on calibration), compared with `3/1,939` (`1.55/1,000`) for local `A_temp`. Pre-evaluation comparability auditing showed CU308 normal median temperature runs **+5.4 to +6.9 deg C hotter** than CU412 at every elapsed second (`0-600 s`), making direct absolute-temperature transfer invalid without machine-specific baseline normalization.
   - **Offline 4D GMM `D` did not complement online misses**: With 100.0% scorable coverage (`1,945/1,945`) and well-conditioned converged EM, `D` yielded **0/6** hits (scores `0.000` to `1.088` vs threshold `20.555`) and `2/1,939` false alarms (`1.03/1,000`, both `post_recording_break` cycles shared with `A` and `C10`).

---

## 2. Data Integrity, Split Freeze, Causality, and Comparability Audits

All audits were executed programmatically in `--stage fit` and re-verified via SHA-256 config/input fingerprints in `--stage evaluate` (zero retraining, zero barcode leakage verified).

- **Source & label integrity** (`experiments/cu308_benchmark_v1/fit_manifest.json`):
  - Raw checksums: `15/15` verified (`all_matched = true`).
  - Retained cycles: `2,698` (`2,692` label `0` [unmatched known scrap], `6` label `1` / `X/`).
  - FC60 labels: `8` total (`X/`), `6` matched one-to-one with `cu308_cycle_index.parquet`, `2` unmatched (`0` present in November raw barcode stream, outside November coverage).
  - Positive event grouping (`> 6 h` = `21,600 s` rule): the 6 positive cycles are separated by `46.19 h`, `82.17 h`, `34.51 h`, `83.17 h`, and `205.07 h`, forming **6 distinct events** (cycle count = event count = 6).
  - Channel integrity: `TemperatureLeakyBladder_Actual` (`205,052` rows, median dt `10.01 s`, p95 `20.06 s`, `567` gaps `> 60 s`, `111` gaps `> 120 s`), `PercentageControlValveOpenPressureInBladder_Actual` (`1,662,266` rows, median dt `1.02 s`, `1,884` gaps `> 60 s`, `311` gaps `> 120 s`), and `PressureInBladder_Setpoint` (`829,217` rows, `6,604` gaps `> 60 s`, `3,067` gaps `> 120 s` due to flat PLC setpoint holds). All strictly ascending, `0` duplicate timestamps, `0` non-finite values, and `PressureInBladder_Actual` confirmed absent (pressure-drop rules disabled throughout).
- **Chronological split (`Asia/Singapore`, left-closed right-open `[2026-11-01, 2026-12-01)`)**:
  - `fit`: first `500` normal cycles (`2026-11-01 00:13:57` to `2026-11-06 07:05:08`), `0` positives; last fit cycle ended `118.049 s` before `cal[0]` started.
  - `cal`: remaining `253` normal cycles before `2026-11-09` (`2026-11-06 07:17:51` to `2026-11-08 23:50:56`), `0` positives; note that the 753rd cycle (`cal[-1]`, starting `2026-11-08 23:50:56`) ended ~100 s after midnight (`2026-11-09 00:01:40`), still `117.014 s` before `eval[0]` started (`2026-11-09 00:03:37`). Zero unfinished cycles entered `fit`, and dev channels were sliced strictly to `<= cal_max_end` during `--stage fit`.
  - `eval`: `1,945` cycles (`2026-11-09 00:03:37` to `2026-11-30 23:37:38`), consisting of `1,939` normal labels (`1,789` continuous, `100` cold-start, `50` post-recording-break) and `6` positive cycles / `6` events (`5` continuous, `1` cold-start).
- **Cycle-start observability & replay scope**:
  - CU308 `meta_t_cure_start` is defined by `PressureInBladder_Setpoint` upward crossing of `p_anchor` (fit median `1.65 bar` immediately before start -> `2.20 bar` at start), whereas CU412 used `PressureInBladder_Actual`.
  - Across all 500 fit cycles, `Barcode_Actual` arrived before `t_cure_start` (min `-55.00 s`, median `-40.03 s`, max `-38.91 s`, `0.0%` after start). However, `detect_complete_cycles` validates full pulse duration and tail margin post-pulse, so online results represent **conditional replay given cure start** and do not prove end-to-end field latency.
- **Missingness policy difference vs CU412 Step 3**:
  - CU412 Step 3 held ZOH readings indefinitely (`sample_curves`), whereas this CU308 benchmark enforces a 60 s staleness TTL on measured temperature and valve channels (and 400 s hold on PLC `PressureInBladder_Setpoint` for stage timing).
  - Across all 1,945 evaluation cycles, temperature incurred `191` sparse-sampling stale seconds across `17` cycles (`0` in-pulse recording-break stale seconds), and valve incurred `5,454` sparse-sampling stale seconds (`0` in-pulse recording-break stale seconds). All 14 methods achieved `1,945/1,945` (`100.0%`) scorable coverage.
- **CU412 vs CU308 comparability (pre-evaluation, dev data only)**:
  - CU308 fit normal median temperature vs CU412 Nov normal (`N = 2,836`): `s=0`: `100.5` vs `93.6 C` (`+6.9 C`); `s=60`: `76.2` vs `70.3 C` (`+5.9 C`); `s=120`: `66.6` vs `61.1 C` (`+5.5 C`, CU412 limit `73.6 C`); `s=300`: `61.0` vs `55.5 C` (`+5.5 C`, CU412 limit `66.3 C`); `s=600`: `59.0` vs `53.6 C` (`+5.4 C`, CU412 limit `62.8 C`).
  - Cycle duration median: CU308 `644.3 s` vs CU412 `652.1 s`.
  - Calendar overlap: CU412 Nov fit (`2026-11-01` to `2026-11-30`) overlaps CU308 eval (`2026-11-09` to `2026-11-30`); Method `T` is strictly a cross-machine retrospective transfer, not contemporaneous deployment.
- **Frozen calibration & model diagnostics (`N = 253` calibration cycles)**:
  - Score methods `C5/C10/C20`, `D`, `E`, `F` were calibrated at ascending order statistic `ceil((253+1)*0.995) = 253` (maximum, strict `>` triggers, giving `cal_fp = 0`). Calibration sample size is small and temporally autocorrelated; this does not guarantee field false-alarm rates, and rule-based methods (`A`, `B`, `T`) are not matched at identical calibration FP.
  - `C5`, `C10`, and `C20` shared threshold `10.853169` because the extreme upper tail of the 253 calibration cycles consisted of cold-start cycles (`cycles_in_run < 3`), which fall back identically to the fit-period fixed per-second median and MAD across all `K`.
  - **Method D (4D GMM)**: 500/500 fit and 253/253 cal scorable; EM converged in `90` iterations (`loglik = -2006.7623`), component weights `[0.8524, 0.1476]`, `min_eigenvalue_full = 0.02084`, `min_eigenvalue_blocks = 0.02090` (floor `0.01`), threshold `20.555266`.
  - **Method E (Ridge, `alpha = 1.0`) & F (one-sided CUSUM, `k = 0.5`)**: `22,681` fit training rows across all 5 causal stages (`P1: 1146, P2A: 4256, P2B: 10006, P3A: 5958, P3B: 2581`), nominal `sp_high_nom = 16.5 bar`, `sp_mid_ratio_nom = 0.7273`. Stage residual scales: `P1 = 2.520 C`, `P2A/P2B/P3A/P3B = 1.000 C` (floor). Fallback counts on eval (`100,517` temp samples): `3,925` insufficient history (~2 initial samples/cycle), `286` stale valve, `0` missing reference. Thresholds: `E = 4.840463`, `F = 11.707211`. Method `F` is one-sided CUSUM (not an E-detector) with no theoretical false-alarm bound.

---

## 3. Main Comparison Table (Evaluation Set: 2026-11-09 to 2026-11-30)

All methods had `1,945/1,945` (`100.0%`) scorable coverage, `0/6` cycle/event hits (95% Wilson CI `[0.000, 0.390]`), `6` misses, `0` hits `< 120 s`, `0` common hits with `A`, and `NA` median first-alarm / remaining seconds. Online qualification budget is `eval_fp <= 9` (`4.64/1,000`).

| Method | Role | Coverage | Event Hits (95% CI) | Eval FP / 1,939 | Eval FA / 1,000 (95% Wilson CI) | Cal FP / 253 | Threshold | Budget `<=9` | FP vs A (+ / - / shared / earlier) | FP Strata (Cold / Break / Cont) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `A` | primary_online | 1.000 | 0/6 [0.00, 0.39] | 3 | 1.55 [0.53, 4.54] | 1 | rule | PASS | 0 / 0 / 3 / 0 | 0 / 3 / 0 |
| `B` | primary_online | 1.000 | 0/6 [0.00, 0.39] | 3 | 1.55 [0.53, 4.54] | 1 | rule | PASS | 0 / 0 / 3 / 3 | 0 / 3 / 0 |
| `C10` | primary_online | 1.000 | 0/6 [0.00, 0.39] | 2 | 1.03 [0.28, 3.75] | 0 | 10.8532 | PASS | 0 / 1 / 2 / 2 | 0 / 2 / 0 |
| `E` | primary_online | 1.000 | 0/6 [0.00, 0.39] | 4 | 2.06 [0.80, 5.29] | 0 | 4.8405 | PASS | 1 / 0 / 3 / 3 | 0 / 3 / 1 |
| `F` | primary_online | 1.000 | 0/6 [0.00, 0.39] | 4 | 2.06 [0.80, 5.29] | 0 | 11.7072 | PASS | 1 / 0 / 3 / 3 | 0 / 3 / 1 |
| `A_temp` | temp_baseline | 1.000 | 0/6 [0.00, 0.39] | 3 | 1.55 [0.53, 4.54] | 1 | rule | PASS | 0 / 0 / 3 / 0 | 0 / 3 / 0 |
| `B_temp` | temp_baseline | 1.000 | 0/6 [0.00, 0.39] | 3 | 1.55 [0.53, 4.54] | 1 | rule | PASS | 0 / 0 / 3 / 3 | 0 / 3 / 0 |
| `C5` | sensitivity | 1.000 | 0/6 [0.00, 0.39] | 2 | 1.03 [0.28, 3.75] | 0 | 10.8532 | PASS | 0 / 1 / 2 / 2 | 0 / 2 / 0 |
| `C20` | sensitivity | 1.000 | 0/6 [0.00, 0.39] | 2 | 1.03 [0.28, 3.75] | 0 | 10.8532 | PASS | 0 / 1 / 2 / 2 | 0 / 2 / 0 |
| `D` | offline | 1.000 | 0/6 [0.00, 0.39] | 2 | 1.03 [0.28, 3.75] | 0 | 20.5553 | N/A | 0 / 1 / 2 / NA | 0 / 2 / 0 |
| `T` | transfer | 1.000 | 0/6 [0.00, 0.39] | 180 | 92.83 [80.71, 106.57] | 14 | rule (CU412) | FAIL | 177 / 0 / 3 / 0 | 10 / 20 / 150 |

### Pre-Defined Appendix: Temperature Methods Combined with A Valve Branch

Method `A`'s valve branch (`140-250 s`, 10 s consecutive above `q99.9 + 3 pp`) triggered **0 times** across all 1,945 evaluation cycles, so appending it did not alter hits or false alarms:

| Appendix Method | Event Hits | Eval FP / 1,939 | Eval FA / 1,000 | Difference vs Temp-Only Main |
|---|---:|---:|---:|---|
| `C10_plus_A_valve` | 0/6 | 2 | 1.03 | Identical to `C10` |
| `E_plus_A_valve` | 0/6 | 4 | 2.06 | Identical to `E` |
| `F_plus_A_valve` | 0/6 | 4 | 2.06 | Identical to `F` |

---

## 4. Per-Event Breakdown (All 6 Candidate Positive Events)

All 6 events were scorable (`100%`) with `44` to `57` real in-cycle temperature samples in `0-600 s` (`12` real samples in `0-119 s` for every event). Every method produced `hit = 0`, `first_alarm_sec = NA`, `remaining_sec = NA`, `trigger_signal = none`. Table reports maximum scores / margins (`max_excess` for rule methods `A`, `A_temp`, `B`, `T`; confirmed cycle score for `C10`, `E`, `F`, `D`):

| Event | Anon Cycle | Start Time (SGT) | Dur (s) | Stratum (Run) | Real Temp Samples (0-600 / 0-119) | A / B Max Excess | A_temp Max Excess | C10 Score (`<=10.85`) | E Score (`<=4.84`) | F Score (`<=11.71`) | D Score (`<=20.56`) | T Max Excess | Miss Root Cause |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 783 | 2026-11-09 06:54:00 | 643.20 | continuous (13) | 51 / 12 | -3.268 | -17.056 | 0.000 | 0.000 | 0.000 | 0.000 | -12.600 | Temp far below fit median; no positive excursion in temp or valve |
| 2 | 916 | 2026-11-11 05:05:09 | 650.42 | continuous (20) | 57 / 12 | -8.308 | -8.308 | 0.000 | 0.754 | 1.619 | 0.000 | -3.316 | Temp near normal median throughout 0-600 s; all scores well below threshold |
| 3 | 1245 | 2026-11-14 15:15:19 | 644.41 | continuous (20) | 54 / 12 | -7.256 | -7.256 | 0.000 | 1.289 | 1.976 | 0.462 | -2.617 | Mild +1-2 C offset near median; well below all limits and thresholds |
| 4 | 1377 | 2026-11-16 01:45:37 | 644.46 | cold_start (2) | 46 / 12 | -5.910 | -6.710 | 3.066 | 0.754 | 1.233 | 0.000 | -1.517 | Cold-start warm curve still 6.71 C below A_temp limit and 1.52 C below T |
| 5 | 1507 | 2026-11-19 12:55:42 | 644.37 | continuous (24) | 50 / 12 | -4.826 | -9.710 | 0.050 | 0.710 | 0.577 | 1.088 | -4.933 | Temp tracks fit median; no sustained positive thermal or valve anomaly |
| 6 | 2400 | 2026-11-28 02:00:07 | 644.05 | continuous (119) | 44 / 12 | -9.110 | -9.110 | 0.000 | 0.030 | 0.000 | 0.000 | -4.700 | Temp tracks fit median; all scores near zero |

Window sensitivity scores on the 6 events confirmed `C5`, `C10`, and `C20` differed slightly on warm continuous cycles while remaining far below threshold: Event 2 (`C5=0.300`, `C10=0.000`, `C20=0.000`), Event 5 (`C5=0.000`, `C10=0.050`, `C20=0.000`), Event 6 (`C5=0.000`, `C10=0.000`, `C20=0.164`), and Event 4 (`cold_start`, identical `3.066`).

---

## 5. False Alarm Attribution and Stratification

- **Shared `post_recording_break` cluster (`#1436` at `2026-11-18 20:58:48`, `#1655` at `2026-11-21 00:05:40`, `#2110` at `2026-11-25 10:21:27`)**:
  - `A` and `A_temp` flagged all three at `129 s` (`temp` branch, `cycles_in_run = 0`).
  - `B` and `B_temp` flagged the exact same three cycles earlier (`36 s`, `43 s`, `36 s`, `temp_early`) with **0** added false alarms elsewhere.
  - `C5`, `C10`, `C20` (`temp_cold` at `76 s`) and offline `D` (`temp` block) eliminated `#1655` and shared `#1436` and `#2110` (`2/1,939`).
  - `E` (`16 s`, `13 s`, `16 s`) and `F` (`36 s`, `33 s`, `36 s`) flagged all three plus `1` continuous-run false alarm each (`E`: `#2668` at `525 s`; `F`: `#2353` at `524 s`).
- **CU412 Transfer `T`**:
  - Flagged `180/1,939` (`92.83/1,000`), comprising `150` continuous, `20` `post_recording_break` (including all 3 `A` FPs), and `10` `cold_start` cycles, driven directly by the +5.4 to +6.9 deg C inter-machine thermal baseline shift.

---

## 6. Verification Commands, Artifacts, and Unverified Items

### Executed Verification Commands

| Command | Exit | Result |
|---|---:|---|
| `git status --short` | 0 | Existing uncommitted files preserved read-only; only authorized files added |
| `python -m unittest discover -s tests -p test_cu308_benchmark.py` | 0 | 9/9 targeted tests passed (`4.218 s`) |
| `python -m unittest discover -s tests` | 0 | 65/65 repository tests passed (`15.568 s`) |
| `python scripts/run_cu308_benchmark.py --config configs/cu308_benchmark.yaml --stage fit` | 0 | Frozen fit/cal artifacts written (`experiments/cu308_benchmark_v1`) |
| `python scripts/run_cu308_benchmark.py --config configs/cu308_benchmark.yaml --stage evaluate` | 0 | Fingerprints verified, 0 retraining, unlabeled predictions saved first, tables & PNGs exported |

### Delivered Configuration, Code, Artifacts, and Figures

- Configuration: `configs/cu308_benchmark.yaml`
- Models (incl. 4D GMM): `src/capsule_leak_pred/models/cu308_online.py`
- Benchmark & figures: `src/capsule_leak_pred/evaluation/cu308_benchmark.py`
- CLI entry point: `scripts/run_cu308_benchmark.py`
- Unit tests: `tests/test_cu308_benchmark.py`
- Frozen run outputs (`experiments/cu308_benchmark_v1/`): `config_snapshot.yaml`, `fit_manifest.json`, `frozen_model.json`, `calibration_summary.json`, `unlabeled_predictions.csv`, `comparison.csv`, `events.csv`, `false_alarms.csv`, `coverage.csv`, `evaluation_summary.json`, `verify.log`
- Figures (visually inspected, white-background Okabe-Ito):
  - `reports/figures/cu308_benchmark_v1_fig1_method_comparison.png` (`2875 x 1375` px)
  - `reports/figures/cu308_benchmark_v1_fig2_event_timelines.png` (`3000 x 1792` px)

### Unverified Items and Limitations

1. **Missing `PressureInBladder_Actual` on CU308**: Whether the 6 `X/` scrap events exhibit bladder-pressure drop anomalies cannot be evaluated from this export because `PressureInBladder_Actual` is absent.
2. **Post-600 s release / exhaust phases (P4A/B/P4B)**: Online replay stops at `min(600 s, cycle_end)` per protocol; potential thermal signatures occurring strictly after 600 s (during exhaust/unload/vacuum, median cycle end `644.3 s`) were not included in online scoring.
3. **Physical root cause of the 6 CU308 `X/` labels**: Available telemetry confirms `[verified]` that none of the 6 events showed upward thermal or valve excursions during curing; whether these 6 `X/` records reflect non-thermal defects, post-curing damage, sensor placement differences, or micro-leaks undetectable without actual pressure remains `[unverified]` without plant maintenance logs and actual bladder pressure records.
4. **End-to-end field latency and online FP guarantee**: Replay is conditional on setpoint-detected cure start (cohort acceptance uses post-pulse confirmation), calibration `N = 253` is small and autocorrelated, and `n_events = 6` yields wide Wilson recall intervals `[0.000, 0.390]`.
