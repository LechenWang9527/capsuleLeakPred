# Online P4A Leak Detection and Operating-Regime Evaluation Report

## 1. Scope, Feature Difference, and Verification

Offline retrospective replay only; no production connection. Candidate scrap labels (`target_leak`) are retrospective evaluation proxies, not physical leak confirmations. Temperature alone cannot uniquely identify physical root causes. All model fitting, GMM cluster selection, progress/dimension normalization, and diagnostic thresholds used `fit` splits strictly per machine; all P4A-only and separate Joint (P4A + Early) decision thresholds used independent `cal` splits strictly per machine; zero tuning was performed on `eval`.

**Feature difference between Group A and Groups B-F**:
- **Group A (`A_p4a_end_2d`)** reproduces the original frozen `p4a_md` `selected_pos_rise` baseline using `["mean_rise_c", "traj_abs_dev_max_c"]` (absolute temperature trajectory deviation `temp - fit_temp_median_curve(tau)`), verified with `group_a_p4a_md_parity_max_abs_diff = 0.0` against direct `fit_and_calibrate_p4a_detector` + `score_p4a_detector` on both CU308 and CU412.
- **Groups B-F (online detectors)** follow the online specification using `["mean_rise_c", "traj_delta_dev_max_c"]` (signed relative trajectory deviation `(temp - t_pre) - fit_delta_median_curve(tau)` computed from current-cycle pre-depressurization baseline `t_pre`), plus `robust_slope_c_per_s` in Group C when `m >= 2` and `span >= 5 s`. Because `traj_delta_dev_max_c` has a much tighter `fit` upper tail on CU412 (`p99 = 1.32 C`) than `traj_abs_dev_max_c` (`p99 = 5.10 C`), Groups B-E react more strongly than Group A to CU412's post-Dec-4 in-P4A relative warming shift.

Verification status:
- `python -m unittest discover -s tests -p test_online_p4a.py`: `8 / 8` passed (`53.33 s`).
- `python scripts/run_online_p4a.py`: exit code `0` (`3m55s`), exported all artifacts under `experiments/online_p4a_v1/`.
- `python -m unittest discover -s tests`: `86 / 86` passed (`84.99 s`).
- Anti-leakage and privacy checks: `eval_perturbation_max_abs_diff = 0.0`, `future_truncation_spotcheck_max_abs_diff = 0.0`, `group_a_p4a_md_parity_max_abs_diff = 0.0`, `b_p4b_intrusions = 0`, `next_tire_intrusions = 0` (min margin before next cure `82.045 s` CU308, `85.002 s` CU412; `bump_missing_n = 0` on eval), `privacy_scan = {barcode_file_hits: 0, xlsx_filename_file_hits: 0}`.

## 2. Diagnosis of Old 2D False Alarms (`A_p4a_end_2d`: `mean_rise_c` + `traj_abs_dev_max_c`)

Diagnostic axes used `fit` normal distributions only (`pre_level_deviated`: `t_pre < fit_p01` or `t_pre > fit_p99`; `p4a_rel_rise_abnormal`: `mean_rise_c > fit_p99` or `traj_delta_dev_max_c > fit_p99`). Date `2026-12-04` was used for reporting only.

- CU308 `fit` bounds: `t_pre` p01/p50/p99 = `55.09 / 58.75 / 63.96 C`; `mean_rise_c` p50/p99 = `0.40 / 1.20 C`; `traj_delta_dev_max_c` p50/p99 = `0.10 / 1.12 C`; `traj_abs_dev_max_c` p50/p99 = `0.15 / 5.20 C`.
- CU412 `fit` bounds: `t_pre` p01/p50/p99 = `50.20 / 53.50 / 58.64 C`; `mean_rise_c` p50/p99 = `0.10 / 1.00 C`; `traj_delta_dev_max_c` p50/p99 = `0.06 / 1.32 C`; `traj_abs_dev_max_c` p50/p99 = `0.20 / 5.10 C`.

| Machine | Subset | Total | Scorable | Unscorable | PreNorm / RiseNorm | PreNorm / RiseAbn | PreDev / RiseNorm | PreDev / RiseAbn | n=0 / 1 / 2 / 3 / 4+ | Med `t_pre` (C) | Med `mean_rise` (C) | Med `traj_delta` (C) | Med `traj_abs` (C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| CU308 | eval_normal_all | 1939 | 1904 | 35 | 1780 | 24 | 100 | 0 | 12 / 231 / 775 / 747 / 174 | 58.65 | 0.200 | 0.000 | -0.038 |
| CU308 | old_fp_all | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 0 / 0 / 2 / 0 / 0 | 59.55 | 1.775 | 1.500 | 2.241 |
| CU308 | candidate_events | 6 | 6 | 0 | 0 | 5 | 0 | 1 | 0 / 0 / 2 / 3 / 1 | 58.13 | 24.925 | 38.226 | 38.126 |
| CU412 | eval_normal_pre_dec04 | 260 | 258 | 2 | 225 | 33 | 0 | 0 | 0 / 16 / 109 / 122 / 13 | 52.50 | 0.417 | 0.595 | -0.200 |
| CU412 | eval_normal_post_dec04 | 404 | 400 | 4 | 90 | 310 | 0 | 0 | 2 / 34 / 165 / 184 / 19 | 52.40 | 1.133 | 2.125 | 1.010 |
| CU412 | old_fp_pre_dec04 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 / 0 | n/a | n/a | n/a | n/a |
| CU412 | old_fp_post_dec04 | 49 | 49 | 0 | 0 | 49 | 0 | 0 | 0 / 15 / 32 / 2 / 0 | 52.65 | 2.600 | 3.254 | 2.500 |
| CU412 | candidate_events | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 / 0 / 0 / 1 / 0 | 77.60 | 34.700 | 44.764 | 68.829 |

Key findings:
1. All `49 / 49` CU412 old Group A false alarms occurred on or after `2026-12-04` (`0 / 258` pre-Dec 4) and `49 / 49` fell in `pre_normal__rise_abnormal`: entry `t_pre` stayed inside the `fit` `[p01, p99]` band (`0 / 400` outside, median `52.40 C` post-Dec 4 vs `52.50 C` pre-Dec 4), while in-P4A relative warming increased across `310 / 400` normal cycles (median `mean_rise_c` `0.417 -> 1.133 C`, `traj_delta_dev_max_c` `0.595 -> 2.125 C`, `traj_abs_dev_max_c` `-0.200 -> +1.010 C`). Notably, `47 / 49` (`95.9%`) CU412 old FPs had `n=1` (`15`) or `n=2` (`32`) samples (`n=3` only `2`), where late-P4A sampling elevates `mean_rise_c` (`scores 6.24..23.72` vs `thr = 6.227`).
2. CU308 old Group A FPs totaled `2 / 1904` (`cyc 2273`, `cyc 2346`, both `n=2`, `pre_normal__rise_abnormal`, scores `3.81` and `4.59` vs `thr = 3.751`), well separated from CU308 candidate events (event 1 score `12.16`, `t_pre = 49.9 C < p01`; events 2-6 scores `71.92..83.95`). CU412 candidate event 1 (`cyc 3262`) was `pre_deviated__rise_abnormal` (`t_pre = 77.60 C > p99`, `mean_rise_c = 34.70 C`, score `113.03`).
3. No process-change log or independent leak verification exists for CU412 after Dec 4; physical cause is not inferred.

## 3. Six-Group Replay Comparison

GMM fit selection: CU308 `K = 4` (`4` active context features + `2` constant setpoint guards `pre_pressure_mid_bar`, `pre_pressure_high_bar`; `cap_tau = 34.0 s`); CU412 `K = 3` (all `6` context features active; `cap_tau = 33.0 s`).

### 3.1 P4A-Only Results (`comparison_p4a.csv`)

| Machine | Group | Method | Cov | Cal FP / Sc | Eval FP / NormSc | FA/1000 (All) | FA/1000 (Sc) | Pre / Post FP (CU412) | Target <=5/1000 | Event Hits | Med 1st `rel_dep_s` | Med Lead vs `P4A_end` | Review (`unk/wk/al+unk`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| CU308 | A | `A_p4a_end_2d` | 0.9820 | 0 / 249 | 2 / 1904 | 1.03 | 1.05 | n/a | YES | 6/6 | 33.50 | 0.00 | 0 (0/0/0) |
| CU308 | B | `B_online_2d` | 0.9815 | 0 / 249 | 1 / 1903 | 0.52 | 0.53 | n/a | YES | 6/6 | 19.00 | 14.50 | 0 (0/0/0) |
| CU308 | C | `C_online_adaptive_dim` | 0.9815 | 0 / 249 | 0 / 1903 | 0.00 | 0.00 | n/a | YES | 6/6 | 19.00 | 14.50 | 0 (0/0/0) |
| CU308 | D | `D_online_gmm_2d` | 0.9815 | 0 / 249 | 10 / 1903 | 5.16 | 5.25 | n/a | NO | 6/6 | 19.00 | 14.50 | 112 (112/0/1) |
| CU308 | E | `E_online_recent_2d` | 0.9815 | 0 / 249 | 2 / 1903 | 1.03 | 1.05 | n/a | YES | 6/6 | 19.00 | 14.50 | 0 (0/0/0) |
| CU308 | F | `F_online_full` | 0.9815 | 0 / 249 | 6 / 1903 | 3.09 | 3.15 | n/a | YES | 6/6 | 19.00 | 14.50 | 122 (112/10/1) |
| CU412 | A | `A_p4a_end_2d` | 0.9910 | 1 / 1046 | 49 / 658 | 73.80 | 74.47 | 0/258 ; 49/400 | NO | 1/1 | 32.00 | 0.00 | 0 (0/0/0) |
| CU412 | B | `B_online_2d` | 0.9910 | 1 / 1046 | 155 / 658 | 233.43 | 235.56 | 0/258 ; 155/400 | NO | 1/1 | 6.72 | 25.28 | 0 (0/0/0) |
| CU412 | C | `C_online_adaptive_dim` | 0.9910 | 1 / 1046 | 149 / 658 | 224.40 | 226.44 | 0/258 ; 149/400 | NO | 1/1 | 6.72 | 25.28 | 0 (0/0/0) |
| CU412 | D | `D_online_gmm_2d` | 0.9910 | 1 / 1046 | 118 / 658 | 177.71 | 179.33 | 0/258 ; 118/400 | NO | 1/1 | 6.72 | 25.28 | 15 (15/0/3) |
| CU412 | E | `E_online_recent_2d` | 0.9910 | 1 / 1046 | 160 / 658 | 240.96 | 243.16 | 0/258 ; 160/400 | NO | 1/1 | 6.72 | 25.28 | 0 (0/0/0) |
| CU412 | F | `F_online_full` | 0.9910 | 1 / 1046 | 33 / 658 | 49.70 | 50.15 | 0/258 ; 33/400 | NO | 1/1 | 6.72 | 25.28 | 114 (15/99/1) |

### 3.2 Joint (P4A + Early, Separately Calibrated on `cal`) Results (`comparison_joint.csv`)

| Machine | Group | Method | Cov | Cal FP / Sc | Eval FP / NormSc | FA/1000 (All = Sc) | Pre / Post FP (CU412) | Target <=5/1000 | Event Hits | Med Lead vs `P4A_end` (s) | Review |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| CU308 | EARLY | `dual_p4_early_only` | 1.0000 | 0 / 253 | 3 / 1939 | 1.55 | n/a | YES | 0/6 | n/a | 0 |
| CU308 | A | `A_p4a_end_2d_joint_early` | 1.0000 | 0 / 253 | 3 / 1939 | 1.55 | n/a | YES | 6/6 | 0.00 | 0 |
| CU308 | B | `B_online_2d_joint_early` | 1.0000 | 0 / 253 | 3 / 1939 | 1.55 | n/a | YES | 6/6 | 14.50 | 0 |
| CU308 | C | `C_online_adaptive_dim_joint_early` | 1.0000 | 0 / 253 | 3 / 1939 | 1.55 | n/a | YES | 6/6 | 14.50 | 0 |
| CU308 | D | `D_online_gmm_2d_joint_early` | 1.0000 | 0 / 253 | 7 / 1939 | 3.61 | n/a | YES | 6/6 | 14.50 | 112 |
| CU308 | E | `E_online_recent_2d_joint_early` | 1.0000 | 0 / 253 | 3 / 1939 | 1.55 | n/a | YES | 6/6 | 14.50 | 0 |
| CU308 | F | `F_online_full_joint_early` | 1.0000 | 0 / 253 | 4 / 1939 | 2.06 | n/a | YES | 6/6 | 14.50 | 119 |
| CU412 | EARLY | `dual_p4_early_only` | 1.0000 | 1 / 1073 | 0 / 664 | 0.00 | 0/260 ; 0/404 | YES | 1/1 | 635.24 | 0 |
| CU412 | A | `A_p4a_end_2d_joint_early` | 1.0000 | 1 / 1073 | 49 / 664 | 73.80 | 0/260 ; 49/404 | NO | 1/1 | 635.24 | 0 |
| CU412 | B | `B_online_2d_joint_early` | 1.0000 | 1 / 1073 | 155 / 664 | 233.43 | 0/260 ; 155/404 | NO | 1/1 | 635.24 | 0 |
| CU412 | C | `C_online_adaptive_dim_joint_early` | 1.0000 | 1 / 1073 | 149 / 664 | 224.40 | 0/260 ; 149/404 | NO | 1/1 | 635.24 | 0 |
| CU412 | D | `D_online_gmm_2d_joint_early` | 1.0000 | 1 / 1073 | 118 / 664 | 177.71 | 0/260 ; 118/404 | NO | 1/1 | 625.21 | 15 |
| CU412 | E | `E_online_recent_2d_joint_early` | 1.0000 | 1 / 1073 | 160 / 664 | 240.96 | 0/260 ; 160/404 | NO | 1/1 | 625.21 | 0 |
| CU412 | F | `F_online_full_joint_early` | 1.0000 | 1 / 1073 | 33 / 664 | 49.70 | 0/260 ; 33/404 | NO | 1/1 | 615.20 | 114 |

### 3.3 Per-Event Timing

- **CU308 (`6/6` hits for A-F; `0/6` for `early_only`)**: `ev 1` (`19.03 s`, lead `14.97 s`, D/F co-flag `regime_unknown=1` + `local_strong` alarm), `ev 2` (`12.19 s`, lead `20.81 s`), `ev 3` (`19.83 s`, lead `13.17 s`), `ev 4` (`18.97 s`, lead `14.04 s`), `ev 5` (`16.01 s`, lead `17.99 s`), `ev 6` (`20.65 s`, lead `13.35 s`); Group A alarms at `P4A_end` (`33-34 s`, lead `0.0 s`).
- **CU412 (`1/1` hit across all groups)**: P4A-only alarms at `6.72 s` (`25.28 s` before `P4A_end` `32.0 s`; D/F co-flag `regime_unknown=1`, F fires via `global_strong` on sample #1). Joint triggers during `P2A` (`42.76-62.80 s` into cure, `615.20-635.24 s` before `P4A_end`).

## 4. Target Assessment, Simplifications, and Unverified Items

- **Target assessment**: CU308 meets `<= 5/1000` scorable normal FPs on A, B, C, E, F (P4A-only) and A-F (Joint) with `6/6` hits and `13.17-20.81 s` lead time over `P4A_end`. CU412 achieves `0 / 258` pre-Dec 4 across A-F, but **fails `<= 5/1000` after Dec 4 across all groups** (`F = 50.15/1000` scorable, `A = 74.47/1000`, `B-E = 179.33-243.16/1000`). Group F lowered post-Dec-4 FPs relative to Group A (`33` vs `49`) and Group B (`33` vs `155`) while refusing auto-promotion (`pending_regimes.csv` streaks up to `103` cycles, all `auto_promoted = False`), but shifted `99` post-Dec-4 normal cycles into `unconfirmed_weak_signal` (post-Dec-4 review rate `112 / 405 = 27.65%`); this does not satisfy the target without external process-change and leak-inspection verification.
- **Simplifications**: Fixed 3-bin causal progress grid (`[0,12)`, `[12,24)`, `[24,60]` s); frozen `fit` p99 P4A cap (`34 s` CU308, `33 s` CU412); CU308 constant setpoint pressure guarded via shift tolerances rather than GMM dimensions; Group C 4D (`persist_second_rise_c`) failed fit-only conditioning/redundancy/support gates and fell back to 3D/2D; cosmetic duplicate tokens in `pending_regimes.csv` `trigger_reason` (no metric impact).
- **Unverified items**: Physical cause of CU412 post-Dec-4 shift (no process-change or physical leak-inspection logs); rare-event recall uncertainty (`1` CU412 event, `6` CU308 events).
