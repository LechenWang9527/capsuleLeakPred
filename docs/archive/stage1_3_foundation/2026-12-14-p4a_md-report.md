# P4A-Only Temperature-Rise Feature Selection and Shrinkage Mahalanobis Distance Study (CU308 and CU412)

Study positioning: **retrospective exploratory evaluation** reusing the fixed chronological splits, read-only local channel caches, causal depressurization localization, and fresh temperature extraction from `dual_p4`. Pre-depressurization telemetry is restricted strictly to the 30-second pre-depressurization median baseline `T_pre` and the original `dual_p4` `early_only` alarm (reported strictly in an independent OR appendix).

---

## 1. Executive Summary

1. **Strict P4A isolation and fresh-sample cadence constraint**: Restricting analysis strictly to `[t_depress_start, t_depress_start + t_bump_tau)` yields `0` `B_unload`/`P4B` intrusions and `0` next-tire intrusions across all splits on both machines (`min_margin_before_next_cure = 77.3 to 85.0 s`). Because P4A lasts `32-34 s` (median) while temperature is change-logged at ~`10 s` cadence, `11.9-15.5%` of cycles contain only `n_p4a = 1` fresh temperature sample (`scorable >= 1` coverage `97.4-99.1%`, versus `scorable >= 2` coverage `82.2-91.6%`). Requiring `n_p4a >= 2` for real-timestamp temporal features (without fabricating held values) imposes a `7.5-15.5` percentage-point coverage penalty.
2. **Frozen fit-only feature and dimensionality selection (`0.0` cal/eval perturbation diff)**: Under 4-fold expanding-window walk-forward CV on each machine's `fit` split using pre-fixed generic linear and delayed-linear weak warming ramps (`2-5 C`, zero leak templates):
   - `2/13` candidates fail screening on both machines: `t_pre_temp_c` (`0.000` net weak-ramp lift) and `persist_pos_step_frac` (`0.000` lift due to ceiling saturation at `1.0` on `65-71%` of normal cycles).
   - High-dimensional subsets (`d >= 3`) degrade coverage (`96.7-97.7% -> 82.2-86.7%`), conditioning (`cond = 7.78 -> 12.61 -> 26.54 -> 148.63`), and CV utility (`0.729 -> 0.689 -> 0.520 -> 0.240`).
   - Frozen parsimony selects `d = 1` (`mean_rise_c`, CV utility `0.7286`) as the primary compact model and `d = 2` (`mean_rise_c; traj_abs_dev_max_c`, CV utility `0.7226`, `max_pair_abs_corr = 0.074`, `max_cond = 2.82`, zero coverage loss) as the best constrained multivariate shrinkage MD model.
3. **Frozen evaluation contrast (`CU308` vs `CU412`)**:
   - **CU308 (`eval`: `1,939` normal + `6` `X/` events)**: Every P4A method hits **`6/6` events (100% recall)**, including `c783` (`+8.90 C` P4A rise, missed by `dual_p4_tail_only` at `5/6`), reported honestly at `P4A_end` (`+33 to +34 s` post-depressurization). On false alarms, 1D baselines fail the `<= 5/1,000` target (`max_rise_c`: `13/1,939 = 6.83/1,000` scorable; `mean_rise_c`: `18/1,939 = 9.45/1,000` scorable), 2D two-sided MD improves to `7/1,939` (`3.68/1,000`, of which `6/7` are pure cooling FPs), and **2D positive-heating constrained MD (`p4a_md_selected_pos_rise`) achieves `6/6` hits with `2/1,939` FPs (`1.05/1,000` scorable, 95% CI `[0.29, 3.82]`)**, cutting FPs by `71.4%` vs two-sided MD. In the independent OR appendix, `p4a_md_selected_pos_rise_or_early` achieves `6/6` hits at `5/1,939` FPs (`2.58/1,000`, `100%` coverage), matching `dual_p4_combined`'s FP count while raising recall from `5/6` to `6/6`.
   - **CU412 (`eval`: `664` normal [`260` pre-Dec-04 + `404` post-Dec-04] + `1` `X/` event)**: Every P4A method hits **`1/1` event (`c3262`, `+45.0 C` rise, `16.3-18.2x` threshold)** and achieves **`0/258` FPs (`0.00/1,000`) pre-Dec-04**. However, after the Dec-04 process shift, normal CU412 cycles themselves exhibit `+3.15 to +7.75 C` P4A rises (vs fit `p99 = +1.74 C`), causing **every static fit-centered P4A detector (1D through 11D) to suffer severe post-shift FP inflation** (`49/400` post-shift FPs = `74.47/1,000` scorable for 2D MD; `77/400` = `117.02/1,000` for 1D `max_rise_c`), whereas `dual_p4_tail_only` holds post-shift FPs to `3/404` (`4.52/1,000`) via its causal rolling `K = 5` recent-normal reference.

---

## 2. P4A Window Definition, Fresh-Sampling Audit, and Missingness Policy

- **Boundary isolation**: Causal depressurization onset `t_dep` and unload bump onset `t_bump_tau` are reused from `dual_p4.extract_causal_cycle_trace` (fitted strictly on each machine's `fit` split). P4A is restricted strictly to `[t_dep, t_dep + t_bump_tau)` (`rel_s < t_bump_tau`). If `t_bump_tau` is absent, the cycle is marked `unscorable` (`p4a_bump_not_detected`) rather than risking `B_unload`/`P4B` contamination.
- **Timing honesty**: Whole-P4A features depend on all samples up to unload onset; alarms are reported strictly at the end-of-P4A confirmation timestamp `t_p4a_confirm = t_dep + t_bump_tau` (`confirm_phase = P4A_end`), never backdated to an earlier mid-P4A sample.
- **Missingness policy**: Missing `t_bump_tau`, missing `T_pre` (`> 60 s` old), `n_p4a == 0`, or `n_p4a == 1` for `min_samples = 2` features yields `scorable = False`, `alarm = False`, `cycle_score = NaN`. Unscorable cycles are never treated as true negatives: both `fa_per_1000_all` and `fa_per_1000_scorable` (denominator = scorable normals only) are reported alongside `unscorable_n` and `coverage`.

### Table 1. P4A Fresh-Sampling, Missingness, and Duration Audit (`experiments/p4a_md_v1/p4a_data_quality.csv`)

| Machine | Split | Total | Bump Miss | `pre30=0` (`60s` FB / Miss) | `n_p4a`: `0 / 1 / 2 / 3 / 4+` | Scorable `>=1` (`%`) | Scorable `>=2` (`%`) | P4A Dur `p05/p50/p95` (s) | Max Gap `p50/p95` (s) | `B/P4B` / Next Intrusions |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| CU308 | `fit` | 500 | 0 | 77 (`66` / `11`) | `2 / 64 / 218 / 192 / 24` | 487 (`97.40%`) | 424 (`84.80%`) | `33 / 33 / 34` | `16.2 / 27.1` | `0 / 0` |
| CU308 | `cal` | 253 | 0 | 14 (`12` / `2`) | `2 / 33 / 86 / 110 / 22` | 249 (`98.42%`) | 217 (`85.77%`) | `33 / 33 / 34` | `14.0 / 28.0` | `0 / 0` |
| CU308 | `eval` | 1,945 | 0 | 166 (`143` / `23`) | `12 / 231 / 777 / 750 / 175` | 1,910 (`98.20%`) | 1,687 (`86.74%`) | `33 / 33 / 34` | `16.1 / 28.3` | `0 / 0` |
| CU412 | `fit` | 1,763 | 2 | 253 (`240` / `13`) | `26 / 274 / 870 / 528 / 63` | 1,722 (`97.67%`) | 1,449 (`82.19%`) | `31 / 32 / 33` | `17.7 / 29.0` | `0 / 0` |
| CU412 | `cal` | 1,073 | 0 | 157 (`144` / `13`) | `14 / 162 / 452 / 396 / 49` | 1,046 (`97.48%`) | 886 (`82.57%`) | `31 / 32 / 33` | `15.5 / 28.0` | `0 / 0` |
| CU412 | `eval` | 665 | 0 | 59 (`55` / `4`) | `2 / 50 / 274 / 307 / 32` | 659 (`99.10%`) | 609 (`91.58%`) | `30 / 32 / 33` | `12.5 / 22.5` | `0 / 0` |

---

## 3. Candidate Feature Screening, Collinearity, and Fit-Only Dimension Selection

### 3.1 Frozen Fit-Only Selection Protocol

Before inspecting `cal` or `eval`, feature selection was frozen on each machine's `fit` split (`500` CU308 cycles; `1,763` CU412 cycles) using 4 expanding-window chronological folds (initial prefix `40%`, remaining `60%` split into 4 contiguous validation blocks). Inside every fold, `inner_fit` (`70%` of training prefix) fits P4A normal median trajectories (`tau +/- 3 s` window strictly over fresh P4A samples), standardization (`mean`, `std`), and Ledoit-Wolf shrinkage covariance (`min_shrinkage = 0.05`); `inner_cal` (`30%` of training prefix) calibrates the `q = 0.99` order-statistic threshold; and `val` measures out-of-sample normal FA and effective sensitivity (`hits / total_val`, counting unscorable cycles as misses) across 5 pre-fixed generic linear/delayed-linear weak ramps (`linear_2c`, `linear_3c`, `linear_5c`, `delayed_3c`, `delayed_5c` at `delay_frac = 0.35`, superimposed directly on real fresh P4A samples without using any real leak waveform). All 13 candidates handle timestamp deduplication, real-time `dt >= 0.5 s` slope guards, and constant-feature rejection.

### 3.2 Candidate Audit (`experiments/p4a_md_v1/candidate_audit.csv`)

| Feature | Category (`min_n`) | CU308 Fit `p05 / p50 / p99` (SD) | CU412 Fit `p05 / p50 / p99` (SD) | Dual CV Cov (Min) | CU308 / CU412 CV FA (`/1000`) | CU308 / CU412 Weak Eff Sens (Lift) | Screen |
|---|---|---:|---:|---:|---:|---:|---|
| `max_rise_c` | max rise (`1`) | `-0.10 / 0.80 / 1.91` (`0.44`) | `-0.20 / 0.30 / 1.74` (`0.49`) | `0.967` | `55.2 / 6.8` | `0.939 (0.885) / 0.863 (0.856)` | PASS |
| `net_rise_c` | net rise (`1`) | `-0.20 / 0.75 / 1.91` (`0.47`) | `-0.60 / 0.25 / 1.74` (`0.60`) | `0.967` | `55.2 / 6.8` | `0.939 (0.885) / 0.863 (0.856)` | PASS |
| `mean_rise_c` | mean rise (`1`) | `-0.15 / 0.40 / 1.20` (`0.34`) | `-0.35 / 0.10 / 1.00` (`0.34`) | `0.967` | `6.9 / 5.8` | `0.824 (0.817) / 0.845 (0.840)` | PASS |
| `p4a_internal_delta_c` | internal delta (`2`) | `-0.10 / 0.70 / 2.08` (`0.48`) | `-0.50 / 0.30 / 1.90` (`0.59`) | `0.822` | `69.2 / 6.9` | `0.771 (0.711) / 0.521 (0.515)` | PASS |
| `robust_slope_c_per_s` | Theil-Sen slope (`2`) | `-0.010 / 0.040 / 0.120` (`0.031`) | `-0.040 / 0.020 / 0.120` (`0.037`) | `0.822` | `19.2 / 4.6` | `0.649 (0.633) / 0.529 (0.526)` | PASS |
| `max_adj_rise_rate_c_per_s` | max adj rate (`2`) | `-0.010 / 0.060 / 0.140` (`0.037`) | `-0.030 / 0.030 / 0.170` (`0.047`) | `0.822` | `26.9 / 10.3` | `0.705 (0.681) / 0.377 (0.368)` | PASS |
| `pos_excess_area_cs` | pos area (`2`) | `0.00 / 5.55 / 19.52` (`4.60`) | `0.00 / 1.57 / 14.38` (`3.36`) | `0.822` | `30.8 / 3.4` | `0.721 (0.694) / 0.713 (0.710)` | PASS |
| `pos_excess_dur_s` | pos dur `>0.5C` (`2`) | `0.00 / 5.03 / 18.01` (`5.01`) | `0.00 / 0.00 / 12.32` (`3.23`) | `0.822` | `7.7 / 4.6` | `0.286 (0.279) / 0.461 (0.457)` | PASS |
| `persist_second_rise_c` | 2nd-max rise (`2`) | `-0.20 / 0.20 / 1.00` (`0.38`) | `-0.45 / -0.10 / 0.60` (`0.28`) | `0.822` | `0.0 / 6.9` | `0.617 (0.617) / 0.614 (0.608)` | PASS |
| `persist_pos_step_frac` | pos step frac (`2`) | `0.00 / 1.00 / 1.00` (`0.31`) | `0.00 / 1.00 / 1.00` (`0.40`) | `0.822` | `0.0 / 0.0` | `0.000 (0.000) / 0.000 (0.000)` | FAIL (ceiling sat.) |
| `traj_delta_dev_max_c` | delta traj dev (`1`) | `-0.34 / 0.10 / 1.12` (`0.34`) | `-0.22 / 0.06 / 1.32` (`0.38`) | `0.967` | `41.4 / 7.7` | `0.932 (0.892) / 0.918 (0.910)` | PASS |
| `traj_abs_dev_max_c` | abs traj dev (`1`) | `-2.50 / 0.15 / 5.20` (`1.90`) | `-1.86 / 0.20 / 5.10` (`1.55`) | `0.967` | `44.8 / 36.8` | `0.330 (0.287) / 0.447 (0.411)` | PASS |
| `t_pre_temp_c` | baseline temp (`1`) | `56.15 / 58.75 / 63.96` (`1.90`) | `51.35 / 53.50 / 58.64` (`1.57`) | `0.967` | `20.7 / 46.4` | `0.020 (0.000) / 0.045 (0.000)` | FAIL (zero lift) |

Redundancy audit (`experiments/p4a_md_v1/candidate_correlation.csv`) flagged four pairs exceeding the `|r| > 0.92` collinearity gate: `max_rise_c` vs `net_rise_c` (`r = 0.985 / 0.919`), `traj_abs_dev_max_c` vs `t_pre_temp_c` (`r = 0.985 / 0.973`), `net_rise_c` vs `p4a_internal_delta_c` (`r = 0.792 / 0.972`), and `pos_excess_area_cs` vs `pos_excess_dur_s` (`r = 0.930 / 0.928`).

### 3.3 Fit-Only Dimension Sweep and Tradeoff Rationale (`experiments/p4a_md_v1/dimension_selection.csv`)

| Dim | Selected Common Features | Status | Max `|r|` | Max Cond | Min Cov | Pos Worst / Mean CV FA (`/1000`) | Pos Worst / Mean Weak Sens | Pos Utility | Two-Sided Worst FA / Utility |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `mean_rise_c` | `SELECTED_PRIMARY_1D` | `0.000` | `1.00` | `0.967` | `6.90 / 6.35` | `0.824 / 0.835` | **`0.7286`** | `8.70 / 0.6914` |
| `2` | `mean_rise_c; traj_abs_dev_max_c` | `SELECTED_BEST_MULTIVARIATE` | `0.074` | `2.82` | `0.967` | `7.74 / 7.32` | `0.832 / 0.841` | `0.7226` | `7.74 / 0.6697` |
| `3` | `mean_rise_c; persist_second_rise_c; traj_abs_dev_max_c` | `CONSTRAINED_DIM_SWEEP` | `0.800` | `7.78` | `0.822` | `4.60 / 4.22` | `0.755 / 0.756` | `0.6888` | `14.94 / 0.5230` |
| `4` | `mean_rise_c; pos_excess_dur_s; persist_second_rise_c; traj_abs_dev_max_c` | `CONSTRAINED_DIM_SWEEP` | `0.814` | `12.61` | `0.822` | `7.69 / 6.72` | `0.748 / 0.754` | `0.6408` | `10.34 / 0.5638` |
| `5` | `mean_rise_c; robust_slope_c_per_s; pos_excess_dur_s; persist_second_rise_c; traj_abs_dev_max_c` | `CONSTRAINED_DIM_SWEEP` | `0.876` | `26.54` | `0.822` | `19.23 / 12.49` | `0.759 / 0.790` | `0.5195` | `15.38 / 0.5084` |
| `11` | All 11 screened features (unconstrained) | `UNCONSTRAINED_ALL_SURVIVING_REF` | `0.985` | `148.63` | `0.822` | `42.31 / 25.75` | `0.773 / 0.811` | `0.2402` | `30.77 / 0.3694` |

**Takeaway on dimensionality**: In P4A, `d = 1-2` is clearly optimal under sparse `~10 s` fresh sampling. `mean_rise_c` outperformed `max_rise_c` in fit CV due to substantially lower CU308 CV FA (`6.9` vs `55.2/1,000`). Adding orthogonal `traj_abs_dev_max_c` at `d = 2` (`|r| = 0.074`) preserved full `m >= 1` coverage (`96.7%/97.7%`) and raised weak-ramp sensitivity on both machines (`0.824 -> 0.832` CU308; `0.845 -> 0.850` CU412). Expanding to `d >= 3` forced `m >= 2` features, dropping coverage by `10-15` points and escalating condition numbers up to `148.6` with rising CV FA.

---

## 4. Empirical Distribution, Anomaly Direction, and Positive-Heating Constraint

Normal P4A is **not strictly zero-centered**: normal cycles show a mild upward drift during depressurization (`max_rise_c` fit `p50 = +0.80 C` on CU308 and `+0.30 C` on CU412; `fit_pos_frac = 90.8%` and `71.1%`), with tight normal upper tails (`p99 = +1.91 C` CU308, `+1.74 C` CU412). By contrast, all 7 real positive events move strongly in the **positive warming direction** (`max_rise_c = +8.90 to +45.00 C`, `mean_rise_c = +4.57 to +34.70 C`, `robust_slope = +0.44 to +2.71 C/s`; `6/7` are `all_warming` in 2D and `CU308 E1 c783` is `mixed_net_warming` due to its cold `T_pre = 49.9 C` combined with `z_mean_rise = +12.16`).

Empirical effect of the exact cone-projected positive-heating constraint (`D_pos(z) = min_{u<=0} sqrt((z-u)^T Sigma^{-1} (z-u))`, monotone and free of `1/(1-rho^2)` anti-correlated blowup):

- **CU308 eval normal tails are cooling-dominated**: `19/20` (`95%`) of the top-1% two-sided 2D normal scores and `6/7` (`85.7%`) of two-sided 2D FPs are `cooling_or_flat` (`z_traj_abs = -4.29 to -4.71`, `max_rise_c = -0.30 to +0.40 C`). Enforcing `pos_rise` removes all 6 cooling FPs (`7 -> 2` FPs, `3.68 -> 1.05/1,000` scorable, `-71.4%`), lowers the calibrated threshold (`4.571 -> 3.751`), and increases `c783`'s margin (`2.66x -> 3.24x`). Across `d = 2, 3, 4, 5`, `pos_rise` reduces CU308 FPs by `67-75%` relative to `two_sided`.
- **CU412 eval post-Dec-04 tails are warming-dominated**: After Dec 4, normal P4A rises shifted upward into the positive warming cone (`7/7` top-1% normal cycles and `47/49` FPs are `all_warming`; `2/49` are `mixed_net_warming`). Consequently, `pos_rise` and `two_sided` yield identical `49` FPs at `d = 2`, while `pos_rise` still lowers FPs at `d = 3` (`91 -> 72`) and `d = 4` (`82 -> 74`).

---

## 5. Frozen Evaluation Results and Independent Early OR Appendix

All thresholds were calibrated strictly on each machine's `cal` split (`q = 0.9975` ascending order statistic over scorable calibration cycles; zero evaluation tuning).

### Table 2. Main Method & Dimensionality Comparison (`experiments/p4a_md_v1/comparison.csv`)

| Machine | Method (Dim; Direction) | Cal FP (`/1000` sc) | Eval Cov (`Unsc`) | Eval FP / Norm (`Sc`) | Eval FA (`/1000` All / Sc; 95% CI Sc) | CU412 Pre / Post Dec-04 FP | Event Hits | Thr (`lambda`; `cond`) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| CU308 | `single_dim_pos_rise` (`1`; `pos`) | 0 (`0.00`) | `0.9820` (`35`) | `13 / 1,939` (`1,904`) | `6.70 / 6.83` `[3.99, 11.65]` | N/A | **6 / 6** | `2.669` (`0.00`; `1.00`) |
| CU308 | `p4a_primary_1d_pos_rise` (`1`; `pos`*) | 0 (`0.00`) | `0.9820` (`35`) | `18 / 1,939` (`1,904`) | `9.28 / 9.45` `[5.99, 14.89]` | N/A | **6 / 6** | `2.199` (`0.00`; `1.00`) |
| CU308 | `p4a_md_selected_two_sided` (`2`; `two`) | 0 (`0.00`) | `0.9820` (`35`) | `7 / 1,939` (`1,904`) | `3.61 / 3.68` `[1.78, 7.57]` | N/A | **6 / 6** | `4.571` (`1.00`; `1.00`) |
| CU308 | **`p4a_md_selected_pos_rise` (`2`; `pos`)** | 0 (`0.00`) | `0.9820` (`35`) | **`2 / 1,939`** (`1,904`) | **`1.03 / 1.05`** `[0.29, 3.82]` | N/A | **6 / 6** | `3.751` (`1.00`; `1.00`) |
| CU308 | `p4a_md_d3_pos_rise` / `two_sided` (`3`) | 0 (`0.00`) | `0.8674` (`258`) | `2` / `8` (`1,681`) | `1.19` / `4.76` (sc) | N/A | 6 / 6 | `3.850` / `4.673` (`0.05`; `7.44`) |
| CU308 | `p4a_md_d4_pos_rise` / `two_sided` (`4`) | 0 (`0.00`) | `0.8674` (`258`) | `2` / `7` (`1,681`) | `1.19` / `4.16` (sc) | N/A | 6 / 6 | `3.850` / `4.820` (`0.05`; `11.66`) |
| CU308 | `p4a_md_d5_pos_rise` / `two_sided` (`5`) | 0 (`0.00`) | `0.8674` (`258`) | `4` / `12` (`1,681`) | `2.38` / `7.14` (sc) | N/A | 6 / 6 | `3.926` / `4.850` (`0.05`; `16.41`) |
| CU308 | `p4a_md_d11_pos_rise` / `two_sided` (`11`) | 0 (`0.00`) | `0.8674` (`258`) | `9` / `6` (`1,681`) | `5.35` / `3.57` (sc) | N/A | 6 / 6 | `3.926` / `7.562` (`0.05`; `119.8`) |
| CU308 | `dual_p4_tail_only` (baseline) | 0 (`0.00`) | `1.0000` (`0`) | `2 / 1,939` (`1,939`) | `1.03 / 1.03` `[0.28, 3.75]` | N/A | 5 / 6 | `1.542` |
| CU412 | `single_dim_pos_rise` (`1`; `pos`) | 1 (`0.96`) | `0.9910` (`6`) | `77 / 664` (`658`) | `115.96 / 117.02` `[94.65, 143.83]` | `0/258` / `77/400` | 1 / 1 | `5.631` (`0.00`; `1.00`) |
| CU412 | `p4a_primary_1d_pos_rise` (`1`; `pos`*) | 1 (`0.96`) | `0.9910` (`6`) | `52 / 664` (`658`) | `78.31 / 79.03` `[60.77, 102.17]` | `0/258` / `52/400` | 1 / 1 | `5.917` (`0.00`; `1.00`) |
| CU412 | `p4a_md_selected_two_sided` (`2`; `two`) | 1 (`0.96`) | `0.9910` (`6`) | `49 / 664` (`658`) | `73.80 / 74.47` `[56.79, 97.09]` | `0/258` / `49/400` | 1 / 1 | `6.227` (`0.64`; `1.06`) |
| CU412 | `p4a_md_selected_pos_rise` (`2`; `pos`) | 1 (`0.96`) | `0.9910` (`6`) | `49 / 664` (`658`) | `73.80 / 74.47` `[56.79, 97.09]` | `0/258` / `49/400` | 1 / 1 | `6.227` (`0.64`; `1.06`) |
| CU412 | `p4a_md_d3_pos_rise` / `two_sided` (`3`) | 1 (`1.13`) | `0.9158` (`56`) | `72` / `91` (`608`) | `118.42` / `149.67` (sc) | `0/242` / `72,91/366` | 1 / 1 | `7.103` / `7.103` (`0.05`; `7.65`) |
| CU412 | `p4a_md_d4_pos_rise` / `two_sided` (`4`) | 1 (`1.13`) | `0.9158` (`56`) | `74` / `82` (`608`) | `121.71` / `134.87` (sc) | `0/242` / `74,82/366` | 1 / 1 | `7.103` / `7.954` (`0.05`; `12.81`) |
| CU412 | `p4a_md_d5_pos_rise` / `two_sided` (`5`) | 1 (`1.13`) | `0.9158` (`56`) | `90` / `48` (`608`) | `148.03` / `78.95` (sc) | `0/242` / `90,48/366` | 1 / 1 | `7.103` / `10.395` (`0.05`; `26.63`) |
| CU412 | `p4a_md_d11_pos_rise` / `two_sided` (`11`) | 1 (`1.13`) | `0.9158` (`56`) | `102` / `109` (`608`) | `167.76` / `179.28` (sc) | `0/242` / `102,109/366` | 1 / 1 | `8.400` / `12.704` (`0.05`; `146.6`) |
| CU412 | **`dual_p4_tail_only` (baseline)** | 1 (`0.93`) | `1.0000` (`0`) | **`3 / 664`** (`664`) | **`4.52 / 4.52`** `[1.54, 13.20]` | `0/260` / `3/404` | **1 / 1** | `1.540` |

\*`p4a_primary_1d_pos_rise` (`mean_rise_c`) is the fit-only parsimony primary (`d = 1`); `p4a_md_selected_*` (`mean_rise_c; traj_abs_dev_max_c`) is the frozen best multivariate MD (`d = 2`).

### Table 3. Independent Early OR Appendix (`experiments/p4a_md_v1/early_or_comparison.csv`)

| Machine | Method (`OR dual_p4_early_only`) | Eval Cov | Eval FP / Norm | Eval FA (`/1000`, 95% CI) | CU412 Pre / Post FP | Event Hits | Earliest Trigger Phase |
|---|---|---:|---:|---:|---|---:|---|
| CU308 | `dual_p4_early_only` | `1.0000` | `3 / 1,939` | `1.55` `[0.53, 4.54]` | N/A | `0 / 6` | `none` |
| CU308 | `dual_p4_combined` (baseline) | `1.0000` | `5 / 1,939` | `2.58` `[1.10, 6.02]` | N/A | `5 / 6` | `P4A` (online) |
| CU308 | `single_dim_pos_rise_or_early` | `1.0000` | `16 / 1,939` | `8.25` `[5.09, 13.36]` | N/A | `6 / 6` | `P4A_end` |
| CU308 | `p4a_primary_1d_pos_rise_or_early` | `1.0000` | `21 / 1,939` | `10.83` `[7.09, 16.50]` | N/A | `6 / 6` | `P4A_end` |
| CU308 | `p4a_md_selected_two_sided_or_early` | `1.0000` | `10 / 1,939` | `5.16` `[2.80, 9.47]` | N/A | `6 / 6` | `P4A_end` |
| CU308 | **`p4a_md_selected_pos_rise_or_early`** | `1.0000` | **`5 / 1,939`** | **`2.58`** `[1.10, 6.02]` | N/A | **`6 / 6`** | `P4A_end` |
| CU412 | `dual_p4_early_only` | `1.0000` | `0 / 664` | `0.00` `[0.00, 5.75]` | `0/260` / `0/404` | `1 / 1` | `P2A` (`42.8 s`) |
| CU412 | **`dual_p4_combined` (baseline)** | `1.0000` | **`3 / 664`** | **`4.52`** `[1.54, 13.20]` | `0/260` / `3/404` | **`1 / 1`** | `P2A` (`42.8 s`) |
| CU412 | `single_dim_pos_rise_or_early` | `1.0000` | `77 / 664` | `115.96` `[93.79, 142.56]` | `0/260` / `77/404` | `1 / 1` | `P2A` (`42.8 s`) |
| CU412 | `p4a_primary_1d_pos_rise_or_early` | `1.0000` | `52 / 664` | `78.31` `[60.22, 101.26]` | `0/260` / `52/404` | `1 / 1` | `P2A` (`42.8 s`) |
| CU412 | `p4a_md_selected_pos_rise_or_early` (`= two_sided`) | `1.0000` | `49 / 664` | `73.80` `[56.27, 96.23]` | `0/260` / `49/404` | `1 / 1` | `P2A` (`42.8 s`) |

---

## 6. Per-Event Breakdown and False-Alarm Attribution

### Table 4. All 7 Positive Events (`experiments/p4a_md_v1/events.csv`)

All 7 positive events were `100%` scorable (`n_p4a = 2-4`, `pre30_fresh_n = 1-3`). P4A methods confirmed every event strictly at `P4A_end` (`+32 to +34 s` after depressurization onset).

| Event (Cycle) | `n_p4a` (`dur`) | `T_pre` (`C`) | `max_rise` / `mean_rise` (`C`) | `slope` (`C/s`) | 1D `max_rise` (`sc/thr`) | 2D `two_sided` (`sc/thr`) | 2D `pos_rise` (`sc/thr`; `z`) | `dual_p4` `tail` (`sc/thr`; `t_dep_rel`) | Outcome / Miss Reason |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| CU308 E1 (`c783`) | `3` (`34 s`) | `49.9` | `+8.90` / `+4.57` | `0.440` | **1** (`18.56 / 2.67`) | **1** (`12.18 / 4.57`) | **1** (`12.16 / 3.75`; `+12.16, -0.60`) | **0** (`1.14 / 1.54`; miss) | All P4A hit (`3.24-6.96x`); `dual_p4` missed due to full-tail `P4B` calibration scale |
| CU308 E2 (`c916`) | `4` (`33 s`) | `58.35` | `+43.35` / `+28.18` | `1.185` | **1** (`96.79 / 2.67`) | **1** (`83.95 / 4.57`) | **1** (`83.95 / 3.75`; `+80.99, +22.09`) | **1** (`5.93 / 1.54`; `+22.2 s`) | All P4A hit at `P4A_end` (`+33 s`, `18-36x`) |
| CU308 E3 (`c1245`) | `2` (`33 s`) | `59.65` | `+33.65` / `+25.55` | `1.610` | **1** (`74.77 / 2.67`) | **1** (`75.41 / 4.57`) | **1** (`75.41 / 3.75`; `+73.34, +17.56`) | **1** (`3.53 / 1.54`; `+29.9 s`) | All P4A hit at `P4A_end` (`+33 s`, `16-28x`) |
| CU308 E4 (`c1377`) | `3` (`33 s`) | `60.25` | `+40.25` / `+23.95` | `2.015` | **1** (`89.75 / 2.67`) | **1** (`71.92 / 4.57`) | **1** (`71.92 / 3.75`; `+68.67, +21.35`) | **1** (`5.48 / 1.54`; `+29.0 s`) | All P4A hit at `P4A_end` (`+33 s`, `16-34x`) |
| CU308 E5 (`c1507`) | `2` (`34 s`) | `57.1` | `+37.80` / `+24.30` | `2.714` | **1** (`84.19 / 2.67`) | **1** (`72.09 / 4.57`) | **1** (`72.09 / 3.75`; `+69.69, +18.43`) | **1** (`5.11 / 1.54`; `+26.0 s`) | All P4A hit at `P4A_end` (`+34 s`, `16-32x`) |
| CU308 E6 (`c2400`) | `3` (`34 s`) | `57.9` | `+43.70` / `+26.27` | `2.181` | **1** (`97.59 / 2.67`) | **1** (`78.55 / 4.57`) | **1** (`78.55 / 3.75`; `+75.43, +21.93`) | **1** (`5.85 / 1.54`; `+30.7 s`) | All P4A hit at `P4A_end` (`+34 s`, `17-37x`) |
| CU412 E1 (`c3262`) | `3` (`32 s`) | `77.6` | `+45.00` / `+34.70` | `1.340` | **1** (`91.86 / 5.63`) | **1** (`113.03 / 6.23`) | **1** (`113.03 / 6.23`; `+102.82, +44.17`) | **1** (`10.15 / 1.54`; `+16.7 s`) | All P4A hit at `P4A_end` (`+32 s`, `16-18x`); OR hits in `P2A` (`42.8 s`) |

**False-alarm root causes (`experiments/p4a_md_v1/false_alarms.csv`)**:
- **CU308**: `p4a_primary_1d_pos_rise` (`18` FPs) over-triggers on mild normal rises (`+1.15 to +2.50 C`, `9/18` having `n_p4a = 1`) because CU308 `cal` (`N = 249`) yielded a tight threshold (`z = 2.20`). 2D `pos_rise` raises the calibrated 2D threshold to `3.75`, leaving only 2 mild normal warming FPs (`#2273`, `+2.5 C`, score `3.81`; `#2346`, `+2.0 C`, score `4.59`).
- **CU412**: `100%` of all static P4A FPs (`77/77` 1D `max_rise`, `52/52` 1D `mean_rise`, `49/49` 2D MD) occur strictly **after `2026-12-04 14:20`** (`0/258` pre-shift). Post-shift normal CU412 cycles reach `max_rise_c = +3.15 to +7.75 C` (`#3162 = +7.75 C`, `#3163 = +6.55 C`, `#3164 = +6.45 C`, `#3363 = +5.80 C`), revealing that the Dec-04 process shift raised normal `P4A` warming as well as `P4B`. Without rolling recent-normal adaptation, static fit-centered shrinkage MD cannot maintain `<= 5/1,000` FA across that shift.

---

## 7. Verification, Anti-Leakage Checks, Artifacts, and Limitations

| Command | Exit | Result |
|---|---:|---|
| `python -m unittest discover -s tests -p test_p4a_md.py` | 0 | `6/6` tests passed (`21.854 s`): P4A cutoff isolation, real-time slopes/duplicates/constants, cone MD invariants, missingness/honest `P4A_end`, synthetic end-to-end, real-cache chronological subset |
| `python -m unittest discover -s tests` | 0 | `78/78` repository tests passed (`50.655 s`) |
| `python scripts/run_p4a_md.py` | 0 | Full CU308 + CU412 frozen run completed (`2m27s`); all CSV/YAML/JSON/log artifacts exported |
| `git status --short` | 0 | Only authorized new files and `experiments/p4a_md_v1/` added; existing uncommitted files untouched |

- **Anti-leakage & privacy checks (`experiments/p4a_md_v1/run_metadata.json`)**: `fit_positive_count = 0`, `cal_positive_count = 0`, `fit_only_selection_invariance_max_abs_diff = 0.0` (under `+55 C` perturbation to `cal` and `eval`), `eval_perturbation_max_abs_diff = 0.0` on both machines, `b_p4b_intrusions = 0`, `next_tire_intrusions = 0`, `barcode_file_hits = 0`, `xlsx_filename_file_hits = 0`.
- **Key limitations**: (1) Static fit-centered shrinkage MD fails on CU412 after the Dec-04 process shift (`74.5/1,000` scorable FPs), demonstrating that P4A-only MD requires causal rolling recent-normal centering (as in `dual_p4`) before any multi-regime deployment. (2) Small real-event sample sizes (`6` on CU308, `1` on CU412) and retrospective exploratory scope prohibit claiming prospective field recall or `< 5/1,000` upper CI guarantees. (3) Whole-P4A confirmation occurs `3-15 s` later than `dual_p4_tail_only`'s mid-P4A 2-sample online trigger on the 5 severe CU308 surges and CU412 `c3262`. (4) CU308 relies on `PressureInBladder_Setpoint` as timing proxy; physical exhaust lag remains unverified without `PressureInBladder_Actual`.
