# Stage Feature Selection Study Report (Groups A-E, v1)

Date: 2026-12-16
Plan: [2026-12-16-stage-feature-selection-v1.md](2026-12-16-stage-feature-selection-v1.md)
Config: [stage_selection.yaml](../../../configs/stage_selection.yaml)
Artifacts: `experiments/stage_feature_selection_v1/`

## 1. Executive Verdict and Frozen Primary Policy

- **Frozen primary policy**: Retain baseline `A_r20` (1D early exhaust max temperature rise over `[0, 20]` s relative to the `>= 6 bar -> < 6 bar` pressure zero-point `t0` with pre-exhaust `[-30, -10)` plateau `> 8 bar` and `[-30, 0)` fallback `[-60, 0)` baseline temperature).
- **Development summary (`A_r20`, fixed split / `frozen_baseline_fit`)**:
  - `CU109`: `8/8` positives, `8/8` first tires, `6/2914` FP (`2.06/1000`), `1` unscorable, worst day `4` FP, median trigger `+6.5 s` after `t0` (`23.5 s` lead before 30 s cap), `0` `O/` hits.
  - `CU119`: `6/9` positives, `5/6` first tires (`6/6` events hit at least once), `2/2787` FP (`0.72/1000`), `2` unscorable, worst day `1` FP, median trigger `+12.0 s` (`18.0 s` lead), `0` `O/` hits.
  - `CU308`: `6/6` positives, `6/6` first tires, `4/1941` FP (`2.06/1000`), `184` unscorable (early `[0, 20]` missing fresh temp), worst day `3` FP, median trigger `+11.5 s` (`14.5 s` lead), `0` `O/` hits.
  - Pooled across all 3 dev machines: `20/23` positives, `19/20` first tires, `12/7642` FP (all machines `<= 5/1000` with calibration rank resolution `n_cal = 323, 297, 285 >= 199`).
- **Why no extended variant was promoted**:
  1. **Early rise answers Question 1**: One single feature (`p4a_r20_max_c`) captures all 20 detectable leaks across the three machines at `0.72-2.06/1000` FP and `6.5-12.0 s` median trigger latency.
  2. **Overlap zone answers Question 2 (negative result for CU119 cluster)**: Adding late `[21, 30]` trajectory residuals, B/P4B unload gating, pressure-progress alignment, temp-pressure timing offset, valve compensation, residual pressure, P2/P3 pre-exhaust features, or 2D/3D one-sided shrinkage Mahalanobis distance (`cone_md`) catches **0** of CU119's 3 missed Nov 14 tires at `<= 5/1000` FP. Those 3 tires sit squarely at the median of the 729 similar normal tires on every sensor channel and alignment.
  3. **Shared-cutoff audit eliminates threshold-shift and coverage-only illusions**: Every multi-branch variant meeting `<= 5/1000` on the fixed split (`A_split`, `A_split_trend`, `B_split_r20_r30traj`, `B_r20_late_cov_fallback`, `D_plus_valve_comp`, `D_plus_press_resid`, `E_3d_scaled_max`) produced zero additional positive hits and zero timing gain when disabling the added branch(es) at the extended detector's exact scale and threshold.
- **Scope compliance**: Loaded strictly `CU109` (3584 cycles), `CU119` (3372 cycles), `CU308` (2698 cycles), and `CU412` (3501 cycles). `CU410` and `CUG02`/`G02` were strictly excluded and guarded in code. Every input cycle identity `(machine, cycle_idx, start_sec)` is preserved 1:1 in `experiments/stage_feature_selection_v1/cycle_level_audit.parquet` (total 13,155 rows, zero dropped cycles).

## 2. Group A Baseline Verification

All 14 documented baseline and diagnostic checks from `docs/archive/stage4_h0_history/phase_coldstart_screen_v1.md` and `docs/archive/stage4_h0_history/2026-12-16-stage-feature-selection-v1.md` matched **exactly** (`0` deviations):

| Machine | Baseline / Check | Detected / Pos | FP / Scorable (Normal) | Threshold | Status |
|---|---|---:|---:|---:|---|
| CU109 | `A_r20` | 8 / 8 | 6 / 2914 (2915) | 3.7000 C | EXACT_MATCH |
| CU109 | `A_r30` | 8 / 8 | 266 / 2914 (2915) | 7.3000 C | EXACT_MATCH |
| CU109 | `A_split` | 8 / 8 | 6 / 2914 (2915) | 7.2000 | EXACT_MATCH |
| CU109 | `A_split_trend` | 8 / 8 | 2 / 2914 (2915) | 8.0000 | EXACT_MATCH |
| CU119 | `A_r20` | 6 / 9 | 2 / 2787 (2789) | 6.7000 C | EXACT_MATCH |
| CU119 | `A_r30` | 2 / 9 | 2 / 2787 (2789) | 16.9000 C | EXACT_MATCH |
| CU119 | `A_split` | 6 / 9 | 2 / 2787 (2789) | 9.7143 | EXACT_MATCH |
| CU119 | `A_split_trend` | 6 / 9 | 2 / 2787 (2789) | 9.7143 | EXACT_MATCH |
| CU308 | `A_r20` | 6 / 6 | 4 / 1941 (2125) | 1.3500 C | EXACT_MATCH |
| CU308 | `A_r30` | 6 / 6 | 0 / 2086 (2125) | 4.4000 C | EXACT_MATCH |
| CU308 | `A_split` | 6 / 6 | 0 / 2086 (2125) | 5.2857 | EXACT_MATCH |
| CU308 | `A_split_trend` | 6 / 6 | 0 / 2100 (2125) | 5.2857 | EXACT_MATCH |
| CU109 | `r30` FP anatomy | valve>=3%: 90/266 | sec 25..30: 4,28,45,51,59,79 | - | EXACT_MATCH |
| CU119 | Cluster 5 C anatomy | cluster: [24,23,22] s | sim normals: 729; valve>=3%: 0/2798 | - | EXACT_MATCH |

## 3. Feature Availability, Held-Value Sensitivity, and Fit-Only Redundancy

- **Stage coverage (eval split)**: `P0`, `P1`, `P2A`, `P2B`, `P3B_online` achieve `99.93-100.0%` coverage on all 4 machines; `P3A` (`p3a_temp_dev_at_p_c`) achieves `99.93%` (CU109), `99.96%` (CU119), `95.59%` (CU308), `87.36%` (CU412). `p4a_r20_max_c` covers `99.97%` (CU109), `99.93%` (CU119), `91.37%` (CU308), `85.12%` (CU412).
- **Valve activity gate (fit fold)**: `valve_active_p4a = True` on `CU109`, `CU308`, `CU412`; `False` on `CU119` (`0` eval cycles with valve `>= 3%` in `[0, 30]` s), so `p4a_valve_comp_resid_30_c` is automatically disabled (`0%` forced usage) on CU119.
- **Held-value & decimation sensitivity (CU109 / CU119)**:
  - Filtering CU109 `p4a_r20_max_c` to `value_change_only` drops scorable normals from `2914` to `2490` (424 flat-temp cycles lack a value change in `[0, 20]`), recall drops `8/8 -> 7/8`, FP `6 -> 7` (`2.81/1000`). On CU119, `value_change_only` preserves `6/9` recall and `2/2702` FP (`0.74/1000`).
  - Subsampling 1 Hz exports to `2 s` / `3 s` / `5 s` degrades calibration stability sharply at `5 s`: CU109 `r20` FP rises to `38/2914` (`13.04/1000`); CU119 `r20` FP jumps to `105/2787` (`37.67/1000`) and `2 s / 3 s` lose 1 CU119 hit (`5/9`).
- **Fit-only Spearman redundancy (`|rho_s| >= 0.92`, preferring earlier -> lower missing -> day-stable)**:
  - `CU109`: 16 kept, 13 dropped redundant, 2 degenerate (`p2a_rebound_from_min_c`, `p4a_late_cov_only_traj_c`). Early `p4a_r20_max_c` absorbs `p4a_r20_traj_dev_max_c` (`0.942`) and `p4a_pprog_dev_max_20_c` (`0.985`); `p4a_r30_gated_max_c` absorbs `p4a_pprog_dev_max_gated_c` (`0.999`), `p4a_r30_gated_traj_dev_max_c` (`0.949`), and `p4a_press_weighted_rise_30_c` (`0.941`); `p2a_temp_dev_med_c` absorbs `p2b_temp_resid_med_c` (`0.983`) and `p3a_temp_dev_at_p_c` (`0.956`).
  - `CU119`: 15 kept, 13 redundant, 3 degenerate (including inactive `p4a_valve_comp_resid_30_c`).
  - `CU308`: 20 kept, 10 redundant, 1 degenerate (`p2a_rebound_from_min_c`).

## 4. Sequential Group Comparisons (Groups B-E)

### 4.1 Fixed Split Summary Across Development Machines

| Group | Variant | CU109 Det/FP (FP/1k) | CU119 Det/First/FP (FP/1k) | CU308 Det/FP/Scor (FP/1k) | Median Trigger `rel_t0` (109/119/308) | Timing Label | Shared-Cutoff Evidence |
|---|---|---:|---:|---:|---:|---|---|
| A | `A_r10` | 8/8, 64 (21.96) | 6/5, 1 (0.36) | 0/0/1362 (cal<199) | 5.0 / 6.5 / NaN s | `causal_online_p4a` | Base |
| A | **`A_r20` (Primary)** | **8/8, 6 (2.06)** | **6/5, 2 (0.72)** | **6/4/1941 (2.06)** | **6.5 / 12.0 / 11.5 s** | `causal_online_p4a` | Base |
| A | `A_r30` | 8/8, 266 (91.28) | 2/1, 2 (0.72) | 6/0/2086 (0.00) | 6.5 / 29.0 / 11.5 s | `causal_online_p4a` | Single |
| A | `A_mean20` | 8/8, 38 (13.04) | 6/5, 1 (0.36) | 6/2/1941 (1.03) | 20.0 / 20.0 / 20.0 s | `causal_online_p4a` | Single |
| A | `A_split` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/0/2086 (0.00) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Identical alarms (+145 CU308 cov only) |
| A | `A_split_trend` | 8/8, 2 (0.69) | 6/5, 2 (0.72) | 6/0/2100 (0.00) | 5.5 / 12.0 / 11.5 s | `causal_online_p4a` / `retrospective_at_t0` | Threshold-shift artifact (+14 non-P4A cov) |
| B | `B_r30_traj` | 8/8, 306 (105.01) | 2/1, 1 (0.36) | 6/0/2086 (0.00) | 6.5 / 29.0 / 11.5 s | `causal_online_p4a` | Single |
| B | `B_r30_gated_max` | 8/8, 176 (60.40) | 2/1, 2 (0.72) | 6/1/2068 (0.48) | 6.5 / 29.0 / 11.5 s | `causal_online_p4a` | Cuts 90/266 CU109 valve FPs |
| B | `B_r30_gated_traj` | 8/8, 199 (68.29) | 2/1, 1 (0.36) | 6/1/2068 (0.48) | 6.5 / 29.0 / 11.5 s | `causal_online_p4a` | Single |
| B | `B_r20_late_cov_fallback` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/4/2068 (1.93) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Coverage-only (+127 CU308, 0 added FP) |
| B | `B_local_peak_delayed` | 0/0 (`n_cal=4`) | 0/0 (`n_cal=10`) | 0/0 (`n_cal=3`) | NaN | `delayed_peak_confirm` | Fails cal rank resolution (`n_cal<<199`) |
| C | `C_p2_only` | 0/8, 0 (0.00) | 1/1, 9 (3.23; 5 restart) | 0/0/2125 (0.00) | NaN / -352.0 / NaN s | `causal_online_pre_t0` | Early warning on 1 CU119 leak, high restart FP |
| C | `C_p3a_only` | 0/8, 2 (0.69) | 2/2, 8 (2.87; 5 restart) | 0/0/2032 (0.00) | NaN / -2.0 / NaN s | `causal_online_pre_t0` | Hits 2 CU119 early leaks, 5/8 restart FPs |
| C | `C_p3_online_only` | 1/8, 0 (0.00) | 1/1, 1 (0.36) | 0/0/2125 (0.00) | -4.0 / -108.0 / NaN s | `causal_online_pre_t0` | Sparse recall |
| C | `C_p3_at_t0_ref_only` | 1/8, 0 (0.00) | 2/2, 6 (2.15) | 0/0/2024 (0.00) | 0.0 / 0.0 / NaN s | `retrospective_at_t0_anchor` | Not pre-`t0`; labeled honestly at `t0` |
| C | `C_B_plus_p2` | 8/8, 0 (0.00) | 1/1, 9 (3.23) | 6/0/2125 (0.00) | 8.5 / -352.0 / 11.5 s | Mixed | Destroys CU119 recall (`6 -> 1`) via cal tail |
| C | `C_B_plus_p3_online` | 8/8, 0 (0.00) | 1/1, 1 (0.36) | 6/1/2125 (0.47) | 5.5 / -108.0 / 11.5 s | Mixed | Destroys CU119 recall (`6 -> 1`) via cal tail |
| D | `D_pprog_20` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/7/1941 (3.61) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Worse CU308 FP (`7 vs 4`) |
| D | `D_pprog_gated` | 8/8, 176 (60.40) | 2/1, 2 (0.72) | 6/1/2068 (0.48) | 6.5 / 29.0 / 11.5 s | `causal_online_p4a` | Fails CU109 FP and CU119 recall |
| D | `D_split_r20_pprog_gated` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/1/2068 (0.48) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | No shared-cutoff hit gain (`+1` CU308 FP vs base at cut) |
| D | `D_plus_tp_weighted` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/4/2068 (1.93) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Identical alarms (+127 CU308 cov only) |
| D | `D_plus_valve_comp` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/0/2086 (0.00) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Identical alarms (inactive on CU119) |
| D | `D_plus_press_resid` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/1/2125 (0.47) | 6.5 / 12.0 / 11.5 s | `causal_online_p4a` | Identical alarms (+57 non-temp CU308 cov) |
| E | `E_2d_cone_md` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/1/2068 (0.48) | 30.0 / 30.0 / 27.0 s | `causal_online_p4a` | Delays alarms `+15.5-23.5 s`, 0 extra hits |
| E | `E_3d_cone_md` | 8/8, 6 (2.06) | 6/5, 2 (0.72) | 6/0/2068 (0.00) | 30.0 / 30.0 / 27.0 s | `causal_online_p4a` | Delays alarms `+15.5-23.5 s`, only 1/4 fold gain |

### 4.2 Rolling Walk-Forward Validation (`frozen_baseline_fit` vs `ideal_historical_labels`)

Rolling folds evaluated unique cycles across `[Nov 7, 14)`, `[Nov 14, 21)`, `[Nov 21, 28)`, and `[Nov 28, end]` with 3-day pre-fold calibration and intact event assignment (`0` cross-boundary leak events occurred in the three dev machines; `min cal_n_scorable >= 245 >= 199` across all 4 folds for `A_r20` and multi-branch variants).

- **`A_r20` stability across label modes**:
  - `frozen_baseline_fit`: CU109 `8/8, 6/2914 (2.06/1k)`, CU119 `6/9, 2/2787 (0.72/1k)`, CU308 `6/6, 4/1941 (2.06/1k)`.
  - `ideal_historical_labels`: CU109 `8/8, 7/2914 (2.40/1k)`, CU119 `5/9, 5/2787 (1.79/1k)` (Fold 2 rolling cal raised threshold and lost 1 CU119 hit), CU308 `6/6, 20/1941 (10.30/1k)` (Fold 2/3 short 3-day rolling cal windows under-covered late-month tail drift).
- **Why rolling recalibration exposes late-window & P2/P3 fragility**:
  - Under `ideal_historical_labels`, `A_split` blows up to `117/2914` FP (`40.15/1k`) on CU109 and `40/2086` (`19.18/1k`) on CU308; `B_r30_gated_traj` hits `469/2914` (`160.95/1k`) on CU109; `C_B_plus_p2` hits `220/2914` (`75.50/1k`) on CU109; `E_2d_cone_md` hits `38/2068` (`18.38/1k`) on CU308.
  - Only `B_r20_late_cov_fallback` (`CU109 2.40/1k`, `CU119 1.79/1k`, `CU308 9.67/1k`) and `E_3d_cone_md` (`CU109 3.09/1k`, `CU119 2.15/1k`, `CU308 0.97/1k`, but with `+15.5-23.5 s` alarm delay) avoided rolling-fold FP blowups.
- **Out-of-sample rolling historical selection**: Fold 1 (prefixed `A_r20`) and Fold 2 (retained `A_r20` from Fold 1) stayed stable; when Fold 3/4 switched away from `A_r20` to `A_split` or `E_3d_scaled_max` based on 1-2 prior folds under `ideal_historical_labels`, out-of-sample FPs jumped to `40/717 (55.79/1k)` on CU308 Fold 3 and `126/960 (131.25/1k)` on CU109 Fold 4, reinforcing retention of `A_r20`.

## 5. Key Case Diagnostics

1. **CU109 `r30` 266-FP anatomy**: All `266/266` FPs cross `7.3 C` in seconds `25-30` (`4, 28, 45, 51, 59, 79`), concentrated in Fold 4 (Nov 28+). Causal valve-lift gating (`valve >= 3%`) removes exactly `90/266` (`33.8%`), leaving `176/266` (`66.2%`) FPs with no observed valve lift or pressure rebound. Subtracting the fit-only time trajectory (`B_r30_traj`) worsens FPs (`306/2914`) because late warming shifts across dates. Cutting off scoring at `20 s` (`A_r20`) eliminates `261/266` FPs while keeping `8/8` positives.
2. **CU119 Nov 14 4-tire cluster vs 729 similar normal tires**:
   - The 729 normal cycles that first reach `>= 5 C` in seconds `22-24` have medians `r20 = 0.2 C`, `r30 = 7.4 C`, `pprog_30_dev = 7.6 C` (`p95 = 9.7 C`), `tp_lead = -18.0 s` (`p95 = -17.0 s`), `press_at_onset_ratio = 0.0041`, `press_weighted = 1.549 C`, `p2b_resid_med = -4.20 C`, `p3b_online_slope = -0.6 C`.
   - The 3 missed Nov 14 tires (`pos_seq 2, 3, 4`, including Event 2's first tire) measure `r20 = 0.0, -0.1, 0.0 C`; `r30 = 7.4, 7.0, 6.2 C`; `pprog_30_dev = 7.6, 7.2, 6.4 C`; `tp_lead = -19, -18, -17 s`; `press_at_onset_ratio = 0.0036, 0.0036, 0.0048`; `press_weighted = 1.527, 1.466, 1.312 C`; `p2b_resid_med = -2.45, -2.50, -3.30 C`; `p3b_online_slope = -0.8, -1.0, -0.9 C`; valve `>= 3%` in `[0, 30]` is `0/2798`.
   - All 3 missed tires are indistinguishable from normal post-exhaust warming on current telemetry; Tire 4 (`pos_seq 5`, `r20 = 12.9 C`) and the two early-anomaly events (`pos_seq 1` `p2b = +12.3 C`, `pos_seq 7` `p2b = +6.1 C`) are already detected by `A_r20`.
3. **CU308 early vs late temperature coverage split**: Of `2125` eval normal cycles, `1941` have fresh temperature in `[0, 20]` (`A_r20`: `4` FP, `6/6` positives), `145` receive their first fresh temperature in `[21, 30]` (`0` positives; `B_r20_late_cov_fallback` rescues `127/145` with `0` FP, `A_split` rescues `145/145` with `0` FP), and `39` have no temperature in `[0, 30]` or no valid anchor (`0` positives). `A_split_trend` marks `14/39` additional cycles scorable using pre-exhaust slope without exhaust temperature evidence.

## 6. CU412 Distribution-Shift Stress Test (Pre/Post Dec 4)

| Variant | Pre-Dec-4 FP / Scor (FP/1k) | Post-Dec-4 Det / Pos | Post-Dec-4 FP / Scor (FP/1k) | Notes |
|---|---:|---:|---:|---|
| **`A_r20` (Frozen Primary)** | 27 / 2103 (12.84) | 1 / 1 | 137 / 368 (372.28) | Severe post-shift FP spike under frozen threshold (`0.95 C`) |
| `A_split` | 5 / 2436 (2.05) | 1 / 1 | 206 / 402 (512.44) | Matches `phase_coldstart_screen_v1` |
| `B_r20_late_cov_fallback` | 11 / 2429 (4.53) | 1 / 1 | 121 / 399 (303.26) | Best pre-shift FP + coverage among `r20`-safe variants |
| `D_pprog_gated` | 10 / 2429 (4.12) | 1 / 1 | 213 / 399 (533.83) | Unusable on CU109/CU119 |
| `E_2d_cone_md` | 29 / 2429 (11.94) | 1 / 1 | 258 / 399 (646.62) | Higher post-shift drift sensitivity |

- **Post-Dec-4 short-window pilot & contamination stress (`A_r20`, frozen primary)**:
  - Common post-100 tail (`268` normal, `1` positive): `N=0` frozen `100/268` FP (`1/1` hit), `N=20` `149/268` FP (`1/1` hit), `N=50` `11/268` FP (`1/1` hit), `N=100` `0/268` FP (`1/1` hit, threshold `7.75 C`).
  - Contamination stress on common post-200 tail (`168` normal): `frozen` `63/168` FP (`0.95 C`); `first_200_unchecked` `0/168` FP but threshold inflates to `40.90 C` (contaminated by the leak inside the first 200 cycles, hiding future leaks `<= 40.90 C`); `first_200_tag_negative` `0/168` FP at clean `7.75 C`. Confirms unchecked online threshold updates must remain forbidden.

## 7. Candidates Retained for Future Validation and Unresolved Gaps

- **Frozen primary for next-stage holdout (`CU410` and new dates)**: `A_r20` (re-fitted and calibrated per machine; `n_cal >= 199` required before claiming `<= 5/1000` rank resolution).
- **Retained non-primary candidates (not promoted)**:
  - `B_r20_late_cov_fallback`: cleanest candidate for rescuing sparse-sampling cycles missing `[0, 20]` temperature without destabilizing CU109/CU119; needs new data with actual positive leaks in the `(20, 30]`-first-sample cohort to prove recall benefit.
  - `C_p2_only` / `C_p3a_only`: diagnostic pre-exhaust monitors (2-6 min early warning on CU119 early-anomaly leaks), blocked from alarm promotion until restart-tire (`p0_restart_flag`) conditioning reduces restart FPs (`5/8` on CU119).
  - `E_3d_cone_md`: lowest rolling-fold FP (`<= 3.09/1000` across all 3 dev machines under `ideal_historical_labels`), but rejected as primary due to `+15.5-23.5 s` alarm confirmation delay and zero additional positive hits.
- **Unresolved events & open gaps**:
  1. CU119 Nov 14 Event 2 first three tires (`pos_seq 2, 3, 4`) remain undetectable on current temperature/pressure/valve sensors before `t0 + 30 s`.
  2. All development findings are on previously inspected Nov-Dec data; final validation requires untouched `CU410` post-freeze holdout and prospective new calendar periods.
  3. Continuous weak-change monitoring (`CUG02`) remains intentionally separate and untouched.
