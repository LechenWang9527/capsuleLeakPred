# Plan & Methodology: Step 2 False-Alarm Phenotyping, Causal Baseline Verification, and P4B Analysis (v1, 2026-12-12)

## 0. Context & Empirical Pre-Flight Findings (CU412 Read-Only Audit)

Exploratory profiling of the frozen Step 1 causal table (`data/processed/cu412_wide_features.parquet`, `3,501 x 1,043`, SHA-256 `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03`) established five key empirical facts that directly govern our Step 2 methodology:

1. **Temporal split counts**:
   - Pre-December Calibration (`Cal-Nov`, `meta_start_dt < 2026-12-01`, `target_leak == 0`): `2,836` cycles (`2026-11-01 00:13:33 .. 2026-11-30`).
   - December Pre-Shift (`Eval-Dec-Pre04`, `12/01 .. 12/03`, `target_leak == 0`): `260` cycles.
   - December Post-Shift (`Eval-Dec-Post04`, `>= 2026-12-04`, `target_leak == 0`): `404` cycles.
   - Confirmed Leak (`Eval-Leak`, `target_leak == 1`): `1` cycle (`2026-12-07 01:45:57`, `meta_cycle_idx == 3262`).
2. **Operational edge strata**:
   - Cold-start / post-break blind zone (`meta_cycles_in_run < 3`, where rolling `K >= 3` predictors are `NaN`): `275` cycles (`7.85%`; valid rolling coverage `3,226 / 3,501 = 92.15%` identically for `K in {5, 10, 20}`).
   - `meta_is_post_downtime`: `103` cycles; `meta_is_post_recording_break`: `101` cycles; `meta_has_unload_bump == False`: `2` cycles; `meta_vacuum_capped_by_stop`: `158` cycles.
3. **`12/04` process regime shift is massive on absolute release/vacuum levels**:
   - `temp_P4A_rise_c`: `Cal-Nov` median `0.20 °C`, `q99 = 1.70 °C` -> `Eval-Dec-Post04` median jumps to `2.20 °C`, causing **`68.32%`** false exceedance above `Cal-Nov q99`.
   - `temp_P4B_mean_c`: `Cal-Nov` median `67.15 °C`, `q99 = 85.18 °C` -> `Eval-Dec-Post04` median jumps to `90.86 °C`, causing **`72.77%`** false exceedance above `Cal-Nov q99`.
   - Causal rolling centering (`__robust_z_k10`) suppresses both `Eval-Dec-Post04` exceedance rates down to **`0.56%`**.
4. **Critical `MAD`-floor collapse artifact uncovered in `robust_z`**:
   - When recent history (`meta_cycles_in_run` in `3..9` or tied quantized 10 s temperature readings) has zero/near-zero `MAD`, `max(1.4826 * MAD, mad_floor)` locks at `0.03 °C`. Small harmless warmups (`+2.80 °C` on cycle `3`, `+0.50 °C` on cycles `817/1955`) inflate into huge z-scores (`temp_P2B_mean_c__robust_z_k10 = 93.31`, higher than the real leak `39.79`; `temp_P4B_mean_c__robust_z_k10 = 225.27`, higher than the real leak `40.48`).
   - By contrast, physical-unit causal differences (`__delta_k10`) show **complete separation across all 40 days (`Rank #1` out of `3,501`)**: e.g., `temp_P2B_mean_c__delta_k10` normal max `4.22 °C` vs leak `+26.58 °C`; `temp_steady_mean_c__delta_k10` normal max `3.44 °C` vs leak `+25.65 °C`; `temp_P4A_rise_c__delta_k10` normal max `5.45 °C` vs leak `+41.15 °C`; `temp_P4A_peak_c__delta_k10` normal max `5.30 °C` vs leak `+66.05 °C`.
   - **Implication for methodology**: Step 2 MUST test a **Dual-Gated Causal Alert (`delta > tau_delta AND robust_z > tau_z`)** alongside pure `ABS`, `ROBUST_Z(K)`, and `DELTA(K)`, explicitly auditing whether MAD-floor collapse explains top normal `robust_z` spikes!
5. **`P4B` (Vacuum) regime & direction inversion**:
   - `temp_B_min_c` (`108.6 °C` vs normal `Dec04+` max `62.9 °C`, `delta_k10 = +52.10 °C`) carries strong pre-vacuum thermal anomaly from `P4A`, whereas `temp_P4B_mean_c` (`delta_k10` normal max `27.22 °C` > leak `+15.10 °C`) suffers natural suction noise and `temp_P4B_early_rise_c` inverts downward on the leak (`+0.2 °C` vs normal `12.3–23.1 °C`) due to pre-existing saturation.

---

## 1. Objective & Pass Criteria

Execute Step 2 cleanly using `data/processed/cu412_wide_features.parquet` (read-only) and deliver reusable diagnostic code, statistical tables, unit tests, and publication-grade figures answering:
1. Why nominal-normal cycles trigger false alarms, partitioned quantitatively by deterministic physical phenotype.
2. How `ABS` vs `ROBUST_Z(K)` vs `DELTA(K)` vs `DUAL_GATE(K)` (`K in {5, 10, 20}`) perform on `Cal-Nov` vs `Eval-Dec-Pre04` vs `Eval-Dec-Post04` false-alarm suppression, `Warmup` blind-zone coverage, and `Eval-Leak` separation rank/margin—selecting the best evidence-backed default `K` and gating structure for Step 3.
3. Full `P4B` / `B` phase evaluation (completing `docs/archive/stage1_3_foundation/2026-12-11-p4b-feature-analysis-v1.md`) across all 54 `P4B/B` predictors with `no-bump`/`vac_capped` missingness control, defining `P4B`'s exact role (primary vs confirmatory/redundant).

Pass criteria:
- Zero data leakage: ALL thresholds/quantiles/scales calibrated ONLY inside `Cal-Nov` (`meta_start_dt < 2026-12-01`, `target_leak == 0`).
- Reusable code under `src/capsule_leak_pred/evaluation/`, config under `configs/evaluation_step2.yaml`, CLI under `scripts/run_step2_analysis.py`, unit tests under `tests/test_step2_evaluation.py`.
- Full `unittest discover -s tests -v` passes (`>= 25` prior + new Step 2 tests).
- Outputs under `experiments/cu412_step2_v1/` (CSV/JSON, strictly zero raw barcodes) and 3 clean white-background Okabe-Ito SVG->PNG figures (`pymupdf`) under `reports/figures/cu412_step2_v1_*.png`.

---

## 2. Adopted Statistical & Engineering Methodology

### 2.1 Strict Non-Leaking Temporal & Operational Stratification
- Partition function `split_temporal_regimes(df, cutoff_post04="2026-12-04", dec_cutoff="2026-12-01")`:
  - Calibration mask strictly checks `(dt < dec_cutoff) & (target_leak == 0)` (`2,836` rows). Raises `ValueError` if empty or if any `target_leak == 1` enters calibration.
  - Holdout masks: `Eval-Dec-Pre04` (`260`), `Eval-Dec-Post04` (`404`), `Eval-Leak` (`1`).
  - Operational sub-strata: `warmup_blind` (`meta_cycles_in_run < 3`, `275`), `early_run` (`3 <= meta_cycles_in_run < 10`), `steady_run` (`meta_cycles_in_run >= 10`), `no_bump_or_capped` (`~meta_has_unload_bump | meta_vacuum_capped_by_stop`).

### 2.2 Calibration & 4-Family Comparison Formula
For each aligned feature `f` in the `14` core predictors (covering `P2B`, `P3A`, `P3B`, `steady`, `P4A`, `B`, `P4B`, `valve`, `pressure`, `cross` — note `2` base features among the 14 (`temp_P4B_early_rise_slope_c_per_s` and `valve_steady_std_pct`? Wait: check exact `delta_features` list of `16`: `temp_P4B_early_rise_slope_c_per_s` and `temp_P4A_rise` vs `B_min` — for features in `rolling.delta_features` use existing `__delta_k{5,10,20}`; verify exact schema membership cleanly before computing!):
- **Calibration statistics computed strictly on `Cal-Nov` finite values**:
  - Upper-tail thresholds `q99_nov`, `q995_nov`, and two-sided `[q005_nov, q995_nov]` (needed for `temp_P4B_early_rise_c` where leaks can invert downward!).
  - Robust center/scale `med_nov = median(x_nov)`, `mad_nov = median(|x_nov - med_nov|)`.
- **Four compared alert modes** (evaluated cleanly on `Cal-Nov`, `Eval-Dec-Pre04`, `Eval-Dec-Post04`, and `Eval-Leak`):
  1. `ABS`: `x > q99_nov` (and two-sided variant for inversion-capable `P4B` signals).
  2. `ROBUST_Z(K)`: `x__robust_z_k{K} > q99_nov(x__robust_z_k{K})`.
  3. `DELTA(K)`: `x__delta_k{K} > q99_nov(x__delta_k{K})` (across the 16 physical-delta bases defined in `configs/features.yaml`).
  4. `DUAL_GATE(K)`: `(x__robust_z_k{K} > q99_nov_rz) & (x__delta_k{K} > tau_min_delta)`, where `tau_min_delta = max(q99_nov_delta_or_q95, practical_min_delta)` (calibrated strictly on `Cal-Nov`, e.g., `1.0 °C` or `Cal-Nov` `q95` physical delta floor, testing whether gating small physical deltas kills `z = 93.31` / `225.27` MAD-floor collapse spikes completely!).
- **Evaluation metrics per `(feature, mode, K)`**:
  - `valid_coverage_pct` (honest accounting of `275` warmup `NaN` rows!)
  - `fa_nov_pct`, `fa_dec_pre04_pct`, `fa_dec_post04_pct`, `fa_steady_dec04_pct`, `fa_early_run_pct`
  - `leak_rank_of_3501` (exact descending rank of the `12/07` `X/` cycle among all valid rows; **Rank 1 = best possible separation, 0 normal cycles exceed it!**)
  - `leak_margin_vs_norm_max` (`leak_val - max_normal_all_nov_dec`) and `leak_margin_ratio` (`(leak_val - nov_med) / max(norm_max - nov_med, eps)`).

### 2.3 Deterministic False-Alarm Phenotyping Taxonomy
Identify top nominal-normal outlier cycles across two diagnostic lenses (top `30` by `robust_z_k10` max-score + top `30` by `delta_k10` max-score + top `30` by `ABS` composite exceedance, deduplicated by `meta_cycle_idx`):
Each flagged normal cycle receives an explicit deterministic primary phenotype label (`assign_outlier_phenotype`):
1. `MAD_FLOOR_COLLAPSE`: flagged by `robust_z` while `max_temp_delta <= 1.5 °C` (or scale collapsed to `mad_floor`) AND `abs_val` below `Cal-Nov q99`.
2. `COLD_START_WARMUP`: `meta_cycles_in_run < 10` or `meta_is_post_downtime` or `meta_is_post_recording_break`.
3. `POST_1204_REGIME_SHIFT`: `meta_start_dt >= 2026-12-04` and flagged by `ABS` (> `Cal-Nov q99`) while `delta_k10 <= Cal-Nov q99`.
4. `QUANTIZATION_STEP_NOISE`: single-step/rate spike (`P3A_mean_abs_step` or `valve_std`) without multi-phase level elevation (`temp_P2B_mean_c__delta_k10 <= 1.5 °C` and `temp_P4A_rise_c__delta_k10 <= 1.5 °C`).
5. `STOP_OR_NO_BUMP_BOUNDARY`: `~meta_has_unload_bump` or `meta_vacuum_capped_by_stop`.
6. `SUSTAINED_CANDIDATE_DRIFT`: passes none of 1-5 (genuine sustained multi-degree or multi-feature excursion during steady run -> prioritized for visual waveform inspection).
Quantify exact count and `%` share of each phenotype across all flagged normal cycles in `Cal-Nov` and `Eval-Dec`.

### 2.4 `P4B` (Vacuum) & `B` Phase Protocol
- Evaluate all `54` `P4B` & `B` base predictors + available rolling `robust_z`/`delta` versions:
  - Exclude `meta_has_unload_bump == False` (`2` rows) cleanly from `B/P4B` non-missing stats while reporting `missing_rate` explicitly, and verify whether `meta_vacuum_capped_by_stop == True` (`158` rows) distorts `P4B` means/slopes relative to un-capped runs.
  - Compare `Eval-Leak` (`2026-12-07 01:45`) against: (a) immediate predecessors `t-3, t-2, t-1` (`meta_cycle_idx` `3259, 3260, 3261`), (b) `Cal-Nov` quantiles, and (c) `Eval-Dec-Post04` normal distribution (both absolute and `__delta_k10` / `__robust_z_k10`).
  - Rank features by `leak_rank_of_valid`, `abs_z_nov`, and `dec_post04_fa_pct`, classifying each into `Primary`, `Confirmatory (Carryover)`, `Inversion-Sensitive`, or `Unreliable / Drift-Prone`.

---

## 3. Scope, Architecture & File Layout

- `configs/evaluation_step2.yaml`: temporal split cutoffs, target feature groups, dual-gate physical floors, outlier audit top-N & figure parameters.
- `src/capsule_leak_pred/evaluation/step2_diagnostics.py` + `src/capsule_leak_pred/evaluation/__init__.py`: reusable, typed, config-driven analysis functions (zero hardcoded paths/seeds).
- `scripts/run_step2_analysis.py`: thin CLI reading parquet + schema + config, writing `experiments/cu412_step2_v1/*` CSV/JSON and rendering 3 publication-grade white-background SVG->PNG charts (`pymupdf`, Okabe-Ito palette) to `reports/figures/`:
  1. `cu412_step2_v1_fig1_shift_and_causal_comparison.png`: `Cal-Nov` vs `Eval-Dec-Post04` false-alarm rate collapse (`ABS` vs `ROBUST_Z(10)` vs `DELTA(10)` vs `DUAL_GATE(10)`) + `K in {5, 10, 20}` trade-off.
  2. `cu412_step2_v1_fig2_normal_outlier_phenotypes.png`: Phenotype breakdown of normal outlier cycles + time series scatter highlighting `MAD`-floor collapse spikes vs cold-start vs `12/04` shift vs `12/07` `X/` leak (`delta_k10` vs `robust_z_k10` 2D view).
  3. `cu412_step2_v1_fig3_p4b_vacuum_and_delta_separation.png`: `P4B` / `B` distribution shift (`Nov` vs `Dec-Post04` vs `t-3..t-1` vs `Leak`) & Leak Rank comparison across `P2B/P4A/B/P4B`.
- `tests/test_step2_evaluation.py`: regression tests for temporal non-leakage, `MAD`-floor collapse phenotyping, dual-gate suppression, `no-bump` NaN safety, and schema/output contracts.
- `docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1-report.md`: concise technical findings report (after Hakimi runs everything).

## 4. Forbidden Zones & Constraints
- Strictly read-only: `data/raw/`, `data/processed/*`, `data/interim/*`, `src/capsule_leak_pred/data/`, `src/capsule_leak_pred/features/`, `tests/test_raw_io_and_features.py`, `tests/test_segmentation_invariance.py`, `reports/cu412_eda_v1/`, `docs/plans/2026-12-11-*`.
- Zero raw `.xlsx` filenames, zero numeric barcodes, zero personal paths, zero emojis anywhere.
- No `git commit / push` or `pip install` unless approved by XiaoWang.

## 5. Verification Commands
- `E:\apps\Python\python.exe -m unittest tests.test_step2_evaluation -v`
- `E:\apps\Python\python.exe -m unittest discover -s tests -v`
- `E:\apps\Python\python.exe scripts/run_step2_analysis.py --config configs/evaluation_step2.yaml`
- Inspect generated PNGs visually via `read_file`, check JSON/CSV & zero-privacy leak scan.
