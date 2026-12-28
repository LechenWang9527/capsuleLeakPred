# Dual-Machine (CU308 and CU412) Depressurization-Aligned Tail and Early Leak Detection Report

## 1. Executive Summary

A single, strictly causal, machine-agnostic leak detection algorithm combining early curing temperature exceedance (`early_only`) and depressurization-aligned complete-tail monitoring (`tail_only`) was designed, frozen on each machine's normal development history without post-hoc retuning, and evaluated on both CU308 and CU412 under fixed chronological splits.

Key findings:

1. **Verification of CU308's 6 `X/` events vs CU412's single `X/` event**:
   - **5 of 6 CU308 `X/` events (`c916`, `c1245`, `c1377`, `c1507`, `c2400`) exhibit severe thermal surges specifically inside `P4A` depressurization** (`T_max = 93.3 to 101.7 C`, rising `+33.65 to +43.70 C` above pre-depressurization baseline `T_pre`, vs fit normal `P4A` rise `p99 = +1.91 C`), while remaining thermally indistinguishable from normal throughout early curing (`0..t_depress`). All 5 carry elevated temperatures into `B_unload` and `P4B`, where normal opening/vacuum heating narrows absolute separation.
   - **1 of 6 CU308 `X/` events (`c783`) displays a distinct non-surging phenotype**: abnormally cool throughout curing and `pre_P4A` (`T_pre = 49.9 C`, `6.2 C` below fit normal `p05 = 56.1 C` and `8.85 C` below `p50 = 58.75 C`), followed by a moderate `+8.90 C` temperature rise inside `P4A` (`50.0 -> 58.8 C`, still `4.65x` above fit normal `P4A` rise `p99 = +1.91 C`, though absolute peak `58.8 C` stays below normal `p50 = 59.6 C`).
   - **CU412's single `X/` event (`c3262`) exhibits both strong early curing heating and a severe `P4A` depressurization surge**: early curing mean reaches `83.42 C` (fit `p99 = 65.47 C`), entering `P4A` already elevated at `T_pre = 77.6 C` (fit `p99 = 58.7 C`), then surging another `+45.00 C` inside `P4A` to `122.6 C` (fit `p99 = +1.74 C`) and saturating near `108.1 to 110.6 C` across `B_unload` and `P4B`.
2. **Unified algorithm performance (locked primary scheme, zero eval retuning, `100.0%` scorable coverage on all branches)**:
   - **CU308 eval (`2026-11-09` to `2026-11-30`, `N = 1,945` = `1,939` normal + `6` `X/` events)**:
     - `early_only`: `0/6` events hit, `3/1,939` FP (`1.55 / 1,000`, 95% Wilson CI `[0.53, 4.54]`), `cal_fp = 0/253`.
     - `tail_only`: **`5/6` events hit** (`c916, c1245, c1377, c1507, c2400`, all triggering inside `P4A` at `+22.2 to +30.7 s` after depressurization onset; `c783` missed at score `1.143 <= 1.542`), `2/1,939` FP (`1.03 / 1,000`, 95% CI `[0.28, 3.75]`), `cal_fp = 0/253`.
     - `combined`: **`5/6` events hit**, **`5/1,939` FP (`2.58 / 1,000`, 95% CI `[1.10, 6.02]`)** -- meets the `<= 5/1,000` target.
   - **CU412 eval (`2026-12-01` to `2026-12-09`, `N = 665` = `664` normal [`260` pre-Dec-04 + `404` post-Dec-04] + `1` `X/` event)**:
     - `early_only`: **`1/1` event hit** (in `P2A` at `42.8 s` from cure start), `0/664` FP (`0.00 / 1,000`, 95% CI `[0.00, 5.75]`), `cal_fp = 1/1,073`.
     - `tail_only`: **`1/1` event hit** (independently in `P4A` at `+16.7 s` after depressurization onset), `3/664` FP (`4.52 / 1,000`, 95% CI `[1.54, 13.20]`; `0/260` pre-shift, `3/404` post-shift), `cal_fp = 1/1,073`.
     - `combined`: **`1/1` event hit** (earliest alert in `P2A` at `42.8 s`), **`3/664` FP (`4.52 / 1,000`, 95% CI `[1.54, 13.20]`)** -- meets the `<= 5/1,000` target despite CU412's `+24 C` post-Dec-04 `P4B` regime shift.
3. **Zero next-tire intrusions and zero leakage**: Causal tail termination prevented bleeding into the next tire across every calibration and evaluation cycle (`0` intrusions; minimum margin `36.3 s` on CU308 and `43.1 s` on CU412). All anti-leakage checks passed (`eval_perturbation_max_abs_diff = 0.0` on both machines; `0` positives in fit/cal; `0` barcode or `.xlsx` leaks).

---

## 2. Existing Segmentation Definitions and Cross-Machine Pressure Proxy Audit

Existing offline 9-phase segmentation (`configs/segmentation.yaml` and `src/capsule_leak_pred/data/segmentation.py`) defines:

- **Coarse cycle boundaries (`detect_complete_cycles`)**: upward/downward crossings of `p_anchor = 0.12 * P90(p >= 0.5 * max_p)` (~`1.98 bar` on CU308, ~`2.01 bar` on CU412).
- **Offline `P4A_Exhaust` start (`t_exhaust_start`)**: first second in `[dur - 60, dur + 10]` with `valve <= 0.5%` and `p_norm < 0.92 * p_mid_ratio` (fallback `dur - 5 s`).
- **Offline `Bump_Unload` (`B`)**: after `p_norm <= 0.010` in `[t_exhaust + 15, t_exhaust + 70]`, first valve lift `>= 3.0%` preceded by `valve <= 0.5%`; ends when valve closes `<= 0.5%` and bump pressure returns `<= 0.002 * p_high` (or `+3 s` fallback when no pressure bump exists).
- **Offline `P4B_Vacuum`**: runs from `t_vacuum_start` until `1 s` before next-tire shaping (`valve >= 0.50 * v_shape` in `[t_vac + 10, t_vac + 80]`), or `t_vac + 37 s` when followed by downtime.

### Physical Proxy Asymmetry and Boundary Error Quantification

CU308 exports `PressureInBladder_Setpoint` (PLC target command) and **lacks `PressureInBladder_Actual`** (confirmed absent programmatically). CU412 exports physical `PressureInBladder_Actual`. Using `Setpoint` strictly as a timing proxy (never as a pressure-drop feature) exposes an important cross-machine boundary offset when compared with `meta_t_cure_end`:

| Machine | Timing Proxy | Fit Offline Seg OK | `causal_dep - offline_exh` (p05 / p50 / p95, s) | `cure_end - causal_dep` (p05 / p50 / p95, s) | `causal_bump - offline_bump` (p05 / p50 / p95, s) | Causal Tail Length (p05 / p50 / p95, s) | Next-Tire Intrusions (Cal / Eval; Min Margin) |
|---|---|---:|---:|---:|---:|---:|---|
| CU308 | `PressureInBladder_Setpoint` (proxy only) | 500 / 500 | 0.0 / 0.0 / 0.0 | -0.84 / -0.67 / -0.49 | 0.0 / 0.0 / 0.0 | 74.0 / 75.0 / 78.0 | 0 / 0 (`36.3 s` / `39.1 s`) |
| CU412 | `PressureInBladder_Actual` (measured) | 1,763 / 1,763 | +1.0 / +1.0 / +1.0 | +5.08 / +5.37 / +6.38 | 0.0 / 0.0 / 0.0 | 69.0 / 70.0 / 76.0 | 0 / 0 (`44.0 s` / `43.1 s`) |

Key boundary implications:

- **Why aligning to `meta_t_cure_end` is misaligned across machines**: On CU308, PLC `Setpoint` drops abruptly from `12.0` to `0.0 bar` at exhaust command, so `meta_t_cure_end` (`SP < 1.98 bar`) coincides with `P4A` start (sub-second quantization `-0.67 s`). On CU412, `PressureInBladder_Actual` takes ~`5.4 s` (median; `+7.22 s` on leak `c3262`, `+8.22 s` vs offline `645.0 s`) to blow down from `11.0` to `2.01 bar`. Aligning both machines to causal depressurization onset (`mid_break_valve_closed` with 2 s confirmation, or `proxy_below_anchor`) matches offline `P4A` onset within `0.0 s` (CU308) and `+1.0 s` (CU412), and matches offline `B_unload` onset to `0.0 s` on both machines.
- **Unverifiable physical lag on CU308**: Because `PressureInBladder_Actual` is absent on CU308, any mechanical delay between the PLC setpoint drop and actual bladder exhaust opening, actual pressure blowdown time, and bump mini-pressure cannot be verified from CU308 telemetry.
- **Channel cadence and historian gaps**:
  - CU308 `TemperatureLeakyBladder_Actual`: `205,052` rows, median `dt = 10.011 s`, `p95 = 20.057 s`, `567` gaps `> 60 s`, `111` gaps `> 120 s`.
  - CU412 `TemperatureLeakyBladder_Actual`: `238,966` rows, median `dt = 10.014 s`, `p95 = 29.992 s`, `1,365` gaps `> 60 s`, `443` gaps `> 120 s`.
  - Valve channel is change-logged (`median dt = 1.017 s` when active); flat `0%` holds during `P4B` emit zero fresh valve updates (`fresh_valve_samples = 0` in `P4B`), and sub-second integer-grid boundary rounding can place the `10%` unload-bump lift timestamp `< 1 s` before integer `t_bump_rel_s`.

---

## 3. Per-Event Multi-Window Telemetry Audit (All 7 Positive Events)

To avoid assuming anomalies occur exclusively in `P4A`, all 7 positive events (`6` CU308 + `1` CU412) were audited retrospectively across 6 adjacent windows (`early_cure`, `pre_P4A [-30, 0) s`, `P4A`, `B_unload`, `P4B`, and `full_tail`) using fresh real samples and compared against each machine's `fit`-split normal quantiles (`experiments/dual_p4_v1/event_window_diagnostics.csv`).

### 3.1 Fit-Period Normal Reference Quantiles (No Eval Data)

| Machine | Window | Fresh Temp `p50` | `T_min` (`p05 / p50`) | `T_max` (`p50 / p95 / p99`) | Rise vs `T_pre` (`p50 / p95 / p99`) | Drop vs `T_pre` (`p05`) | Valve Max `p95` (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| CU308 | `early_cure` | 50 | 56.1 / 58.8 C | 99.6 / 104.0 / 108.8 C | +40.65 / +44.87 / +47.55 C | -0.10 C | 100.0 |
| CU308 | `pre_P4A` | 1 | 56.1 / 58.7 C | 58.8 / 62.8 / 64.0 C | 0.00 / +0.10 / +0.10 C | -0.10 C | 13.4 |
| CU308 | `P4A` | 2 | 56.0 / 58.9 C | 59.6 / 63.3 / 64.6 C | +0.80 / +1.34 / +1.91 C | -0.25 C | 10.0 |
| CU308 | `B_unload` | 1 | 57.3 / 60.3 C | 60.3 / 65.2 / 67.7 C | +1.10 / +5.80 / +7.27 C | -0.05 C | 9.4 |
| CU308 | `P4B` | 3 | 59.7 / 66.5 C | 87.2 / 93.5 / 98.0 C | +28.45 / +33.50 / +39.30 C | +1.47 C | 9.8 |
| CU308 | `full_tail` | 7 | 56.0 / 58.9 C | 87.2 / 93.5 / 98.0 C | +28.45 / +33.50 / +39.30 C | -0.30 C | 10.0 |
| CU412 | `early_cure` | 49 | 51.3 / 53.5 C | 92.5 / 97.2 / 102.2 C | +39.00 / +43.03 / +44.90 C | -0.10 C | 87.8 |
| CU412 | `pre_P4A` | 1 | 51.3 / 53.4 C | 53.4 / 56.2 / 58.7 C | 0.00 / +0.10 / +0.10 C | -0.10 C | 11.3 |
| CU412 | `P4A` | 2 | 51.3 / 53.4 C | 53.8 / 56.8 / 58.5 C | +0.25 / +1.20 / +1.74 C | -0.60 C | 30.0 |
| CU412 | `B_unload` | 1 | 52.5 / 55.1 C | 55.1 / 60.7 / 64.1 C | +1.25 / +7.12 / +9.47 C | +0.05 C | 30.0 |
| CU412 | `P4B` | 3 | 55.0 / 62.1 C | 79.5 / 85.8 / 92.3 C | +26.10 / +31.69 / +37.26 C | +1.70 C | 100.0 |
| CU412 | `full_tail` | 6 | 51.3 / 53.4 C | 79.5 / 85.8 / 92.3 C | +26.10 / +31.69 / +37.25 C | -0.70 C | 30.0 |

### 3.2 Event-by-Event Window Breakdown (All 7 Positive Events)

All 7 positive cycles were followed by extended maintenance downtime (`margin_before_next_cure_s = 1,680.9 to 4,752.4 s`, ~28 to 79 min), so causal tail replay terminated cleanly at `p4b_duration_cap` (`+37 s` after `P4B` start). No event suffered a recording break (`> 60 s`) in the tail (`tail_max_gap_s = 10.0 to 19.8 s`); `c1507` and `c2400` had `49.9 s` and `50.0 s` deadband intervals during mid-curing (still `< 60 s`).

| Event (Cycle, Local Start) | Boundary Diffs (`causal-off` / `end-causal`, s) | `early_cure` (`n`, `min..max`, `mean`) | `pre_P4A` (`n`, `T_pre`, `v_max`) | `P4A` (`n`, `min..max`, `rise`, `max_gap`) | `B_unload` (`n`, `min..max`, `rise`) | `P4B` (`n`, `min..max`, `rise`) | Physical Pattern |
|---|---|---:|---:|---:|---:|---:|---|
| CU308 E1 (`c783`, `11-09 06:54:00`) | `0.0 / -0.80` | `53`, `49.9..96.2`, `57.4 C` | `1`, `49.9 C`, `14.7%` | `3`, `50.0..58.8`, **`+8.90 C`**, `10.1 s` | `1`, `60.6`, `+10.70 C` | `3`, `69.0..85.0`, `+35.10 C` | **Cold curing offset (`-8.9 C`) + moderate P4A rise (`+8.9 C > p99`)**; no absolute hot spike |
| CU308 E2 (`c916`, `11-11 05:05:09`) | `0.0 / -0.58` | `61`, `58.3..104.1`, `66.0 C` | `2`, `58.35 C`, `1.5%` | `4`, `58.2..101.7`, **`+43.35 C`**, `10.0 s` | `0`, `NA` (`7 s` win) | `4`, `92.6..99.9`, `+41.55 C` | **Severe P4A exhaust surge** (`101.7 C`); normal early cure; sustained hot P4B |
| CU308 E3 (`c1245`, `11-14 15:15:19`) | `0.0 / -0.59` | `57`, `59.6..103.6`, `66.7 C` | `2`, `59.65 C`, `5.4%` | `2`, `77.1..93.3`, **`+33.65 C`**, `19.8 s` | `1`, `83.3`, `+23.65 C` | `3`, `81.1..91.1`, `+31.45 C` | **Severe P4A exhaust surge** (`93.3 C`); `19.8 s` gap entering P4A; normal early cure |
| CU308 E4 (`c1377`, `11-16 01:45:37`) | `0.0 / -0.54` | `49`, `60.2..102.5`, `68.6 C` | `2`, `60.25 C`, `6.5%` | `3`, `60.1..100.5`, **`+40.25 C`**, `10.0 s` | `1`, `96.8`, `+36.55 C` | `3`, `96.5..101.7`, `+41.45 C` | **Severe P4A exhaust surge** (`100.5 C`); cold-start normal early cure; hot B/P4B |
| CU308 E5 (`c1507`, `11-19 12:55:42`) | `0.0 / -0.63` | `52`, `57.1..97.5`, `65.0 C` | `1`, `57.1 C`, `5.2%` | `2`, `67.9..94.9`, **`+37.80 C`**, `16.0 s` | `1`, `89.7`, `+32.60 C` | `4`, `86.8..96.6`, `+39.50 C` | **Severe P4A exhaust surge** (`94.9 C`); `16.0 s` P4A gap; normal early cure |
| CU308 E6 (`c2400`, `11-28 02:00:07`) | `0.0 / -0.95` | `47`, `57.8..96.5`, `64.5 C` | `3`, `57.9 C`, `1.6%` | `3`, `57.9..101.6`, **`+43.70 C`**, `10.7 s` | `0`, `NA` (`6 s` win) | `4`, `95.1..99.1`, `+41.20 C` | **Severe P4A exhaust surge** (`101.6 C`); normal early cure; sustained hot P4B |
| CU412 E1 (`c3262`, `12-07 01:45:57`) | `+1.0 / +7.22` | `62`, `75.5..103.0`, **`83.4 C`** | `3`, **`77.6 C`**, `10.2%` | `3`, `95.8..122.6`, **`+45.00 C`**, `10.0 s` | `3`, `108.6..110.6`, `+33.00 C` | `3`, `108.1..109.2`, `+31.60 C` | **Dual-stage leak**: hot from `P2A` onward + massive `P4A` surge (`122.6 C`); saturated B/P4B |

---

## 4. Unified Methodology and Online vs Offline Availability

### 4.1 Identical Architecture Across Both Machines

Both machines run the exact same code (`src/capsule_leak_pred/models/dual_p4.py`), config schema (`configs/dual_p4.yaml`), feature definitions, fresh-sample confirmation rules, and order-statistic calibration without any machine-ID conditional logic or positive-label tuning:

1. **Causal Timing & Complete Tail Boundary State Machine**:
   - Fit-only nominal scales (`p_high_nom`, `p_mid_nom`, `p_anchor_nom = 0.12 * p_high_nom`, `v_shape_nom`, `min_depress_elapsed_s = round(0.65 * median_fit_dur)`) are learned exclusively from each machine's `fit` split.
   - Online replay scans from `t_cure_start` without reading `meta_t_cure_end` or `next_cycle_start`. Depressurization onset `t_depress_start` triggers causally at the first second `s >= min_depress_elapsed_s` where either `(seen_mid and p_proxy < 0.92 * p_mid_nom and valve <= 0.5% for 2 consecutive seconds)` or `p_proxy < p_anchor_nom`.
   - From `t_depress_start` (`tau = 0`), causal tail tracking advances `P4A -> B -> P4B` and terminates **before** entering the next tire via: (i) next shaping valve burst (`valve >= 0.50 * v_shape_nom` at `tau >= t_vac + 10` or `tau >= 55`), (ii) next curing pressure rise (`p_proxy >= p_anchor_nom` after low pressure), (iii) `P4B` downtime cap (`37 s` after `t_vac`), (iv) no-bump cap (`70 s`), or (v) hard cap (`100 s`).
2. **Branch 1 (`early_only`) -- Early Curing Upper Temperature Exceedance**:
   - Active on `[t_cure_start, t_depress_start)` (full curing up to depressurization onset, not stopped at 600 s).
   - Fit-only per-second reference `med_fit(s)` and right-tail scale `scale_fit(s) = max(q95_fit(s) - med_fit(s), 1.4826 * MAD_fit(s), 1.0 C)` (built via bounded linear interpolation on completed fit cycles across gaps `<= 60 s`, avoiding ZOH slope lag).
   - Each fresh real temperature sample `t_j` yields `z_early(j) = max(0, (T(t_j) - med_fit(s_j)) / scale_fit(s_j))`.
3. **Branch 2 (`tail_only`) -- Depressurization-Aligned Two-Sided Trajectory Deviation + Pre-Depressurization Change**:
   - Active on `[t_depress_start, t_tail_end]` over offsets `tau` supported by `>= 50%` of fit cycles (`0..75 s` on CU308, `0..70 s` on CU412).
   - Causal pre-depressurization baseline `T_pre`: median of real temperature samples in `[t_dep - 30 s, t_dep]` (fallback: latest valid sample within `60 s`).
   - Causal rolling recent-normal reference (`mu_T_recent(tau)`, `mu_Delta_recent(tau)`): median of the `K = 5` most recent strictly completed prior cycles (`prev.t_tail_end <= current.t_cure_start`, searched over a 30-cycle unlabeled ring buffer, falling back to `fit` median only if `< 3` prior valid cycles exist). This tracks both slow thermal drift and CU412's post-Dec-04 `+24 C` `P4B` shift while preventing MAD collapse because residual scales `sigma_T(tau)`, `sigma_Delta(tau)` (`floor = 1.0 C`) are fixed on `fit`.
   - Two-sided standardized residuals `z_T(j)` (trajectory deviation) and `z_Delta(j)` (change `T(t_j) - T_pre` relative to normal tail change) are split into positive (abnormal heating) and negative (abnormal cooling) directional channels (`tail_traj_heat`, `tail_traj_cool`, `tail_delta_heat`, `tail_delta_cool`), each equalized by its fit-only `q99` confirmed score (`norm_temp_q`, `norm_delta_q`), then combined by per-sample maximum.
4. **Fresh-Sample Confirmation (`No Repeat-Sample Voting`) & Calibration**:
   - Both `early_only` and `tail_only` evaluate strictly at distinct real temperature timestamps (`t_j`), requiring **`>= 2` contiguous fresh samples** spanning **`>= 5.0 s`** with no gap `> 60.0 s` (`confirmed(j) = max_{i < j, t_j - t_i >= 5s} min_{k in [i, j]} raw_score(k)`). A single ZOH-held sample can never self-confirm.
   - Equal Bonferroni calibration on `cal` (`q = 0.9975` ascending order statistic per branch, strict `>` trigger; target combined `<= 5/1,000`): rank `253/253` on CU308 (`thr_early = 4.2483`, `thr_tail = 1.5424`), rank `1072/1073` on CU412 (`thr_early = 3.2114`, `thr_tail = 1.5402`).
   - `combined`: causal OR (`alarm_early OR alarm_tail`), taking earliest actual observable timestamp `min(t_early, t_tail)`.

### 4.2 Offline Localization vs Online Availability

- **Offline localization** (Section 3 tables) uses post-cycle `segment_cycle_phases` (which consults cycle duration and pulse-end windows) strictly to audit which physical phase contained each event's thermal signature. It is never passed to the online detector.
- **Online availability** (Section 5 results): All alarms fire strictly at the raw wall-clock arrival timestamp `actual_observable_dt` of the confirming fresh temperature sample (`>= 2` distinct samples, zero lookahead, zero backdating). As in prior benchmarks, cycle replay is **conditional on cure-start detection** because retrospective cohort construction validates full pulse completeness and unique barcode binding post-start; end-to-end field latency also depends on PLC/Historian ingestion latency.

---

## 5. Evaluation Results, 7-Event Trigger Summary, and False Alarm Attribution

### 5.1 Main Comparison Table (`experiments/dual_p4_v1/comparison.csv`)

| Machine | Branch | Fit / Cal / Eval N | Coverage | Cal FP (/1,000) | Eval Normal N | Eval FP | Eval FA / 1,000 (95% Wilson CI) | CU412 Pre / Post Dec-04 FP | Event Hits | Event Recall | Threshold (Early / Tail) | Target `<= 5/1,000` | Next-Tire Intrusions |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|---:|
| CU308 | `early_only` | 500 / 253 / 1,945 | 1.0000 | 0 (0.00) | 1,939 | 3 | 1.55 `[0.53, 4.54]` | N/A | 0 / 6 | 0.000 | `4.2483` / -- | PASS | 0 |
| CU308 | `tail_only` | 500 / 253 / 1,945 | 1.0000 | 0 (0.00) | 1,939 | 2 | 1.03 `[0.28, 3.75]` | N/A | 5 / 6 | 0.833 | -- / `1.5424` | PASS | 0 |
| CU308 | `combined` | 500 / 253 / 1,945 | 1.0000 | 0 (0.00) | 1,939 | 5 | **2.58** `[1.10, 6.02]` | N/A | **5 / 6** | **0.833** | `4.2483` / `1.5424` | **PASS** | 0 |
| CU412 | `early_only` | 1,763 / 1,073 / 665 | 1.0000 | 1 (0.93) | 664 | 0 | 0.00 `[0.00, 5.75]` | `0/260` / `0/404` | 1 / 1 | 1.000 | `3.2114` / -- | PASS | 0 |
| CU412 | `tail_only` | 1,763 / 1,073 / 665 | 1.0000 | 1 (0.93) | 664 | 3 | 4.52 `[1.54, 13.20]` | `0/260` / `3/404` | 1 / 1 | 1.000 | -- / `1.5402` | PASS | 0 |
| CU412 | `combined` | 1,763 / 1,073 / 665 | 1.0000 | 2 (1.86) | 664 | 3 | **4.52** `[1.54, 13.20]` | `0/260` / `3/404` | **1 / 1** | **1.000** | `3.2114` / `1.5402` | **PASS** | 0 |

### 5.2 Per-Event Trigger Breakdown (`experiments/dual_p4_v1/events.csv`)

All 7 positive events had `100%` scorable coverage on `early_only`, `tail_only`, and `combined` (`47 to 62` fresh early samples; `6 to 8` fresh tail samples).

| Machine | Event (Cycle) | Start Time (SGT) | `early_only` Hit (Score / Thr; Phase, `t_cure_rel`) | `tail_only` Hit (Score / Thr; Phase, Signal, `t_dep_rel`, Samples) | `combined` Trigger Phase & Signal | `combined` Actual Observable Time (SGT) | Outcome / Miss Reason |
|---|---|---|---:|---|---|---|---|
| CU308 | E1 (`c783`) | `2026-11-09 06:54:00` | 0 (`0.000 / 4.248`) | 0 (`1.143 / 1.542`; none) | `none` | `NA` | **MISSED**: cold curing offset (`49.9 C`) + moderate `+8.9 C` P4A rise; 2-sample tail score `1.143 <= 1.542` |
| CU308 | E2 (`c916`) | `2026-11-11 05:05:09` | 0 (`0.846 / 4.248`) | **1** (`5.934 / 1.542`; `P4A`, `tail_delta_heat`, `+22.18 s`, 3rd) | `P4A` / `tail_delta_heat` | `2026-11-11 05:16:22.236` (`673.18 s`) | **HIT** (`3.85x` threshold) |
| CU308 | E3 (`c1245`) | `2026-11-14 15:15:19` | 0 (`0.977 / 4.248`) | **1** (`3.535 / 1.542`; `P4A`, `tail_delta_heat`, `+29.89 s`, 2nd) | `P4A` / `tail_delta_heat` | `2026-11-14 15:26:34.566` (`674.89 s`) | **HIT** (`2.29x` threshold) |
| CU308 | E4 (`c1377`) | `2026-11-16 01:45:37` | 0 (`1.333 / 4.248`) | **1** (`5.484 / 1.542`; `P4A`, `tail_traj_heat`, `+29.01 s`, 3rd) | `P4A` / `tail_traj_heat` | `2026-11-16 01:56:51.910` (`674.01 s`) | **HIT** (`3.56x` threshold) |
| CU308 | E5 (`c1507`) | `2026-11-19 12:55:42` | 0 (`0.418 / 4.248`) | **1** (`5.112 / 1.542`; `P4A`, `tail_delta_heat`, `+25.96 s`, 2nd) | `P4A` / `tail_delta_heat` | `2026-11-19 13:06:53.604` (`670.96 s`) | **HIT** (`3.31x` threshold) |
| CU308 | E6 (`c2400`) | `2026-11-28 02:00:07` | 0 (`0.000 / 4.248`) | **1** (`5.847 / 1.542`; `P4A`, `tail_delta_heat`, `+30.71 s`, 3rd) | `P4A` / `tail_delta_heat` | `2026-11-28 02:11:23.449` (`675.71 s`) | **HIT** (`3.79x` threshold) |
| CU412 | E1 (`c3262`) | `2026-12-07 01:45:57` | **1** (`11.857 / 3.211`; `P2A`, `42.76 s`) | **1** (`10.152 / 1.540`; `P4A`, `tail_traj_heat`, `+16.73 s`, 2nd) | `P2A` / `early_temp_heat` | `2026-12-07 01:46:40.573` (`42.76 s`) | **HIT** by both branches (`610.5 s` before pulse end) |

### 5.3 False Alarm Attribution (`experiments/dual_p4_v1/false_alarms.csv`)

Notably, **zero normal false alarms occurred in `P4A` or `B_unload` on either machine**. Every tail false alarm on both machines occurred in `P4B` (vacuum/open hold):

- **CU308 (`5` combined eval FPs / `1,939` normals = `2.58 / 1,000`)**:
  - `early_only` (`3` FPs): cycles `#1436` (`55.2 s`), `#1655` (`62.9 s`), and `#2110` (`75.8 s`), all `P2A` (`early_temp_heat`), and all `post_downtime = True` and `post_recording_break = True` (the exact same post-recording-break cluster observed in `cu308_benchmark_v1`).
  - `tail_only` (`2` FPs): consecutive cycles `#1887` (`11-23 06:17:54`, `post_downtime & post_recording_break`, `P4B`, `tau = +56.6 s`, score `1.641`) and `#1888` (`11-23 06:30:54`, `P4B`, `tau = +62.4 s`, score `1.660`), both `tail_traj_heat` slightly above `1.542`.
- **CU412 (`3` combined eval FPs / `664` normals = `4.52 / 1,000`)**:
  - `early_only` (`0` FPs): zero December false alarms (`0/260` pre-shift, `0/404` post-shift).
  - `tail_only` (`3` FPs, all post-Dec-04 in `P4B`): `#3156` (`12-04 17:47:10`, `tau = +48.5 s`, `tail_delta_heat`, score `1.548 vs 1.540` -- single transition cycle at the Dec-04 shift), `#3415` (`12-08 17:35:08`, `tau = +51.5 s`, `tail_traj_heat`, score `1.573`), and `#3425` (`12-08 20:04:10`, `post_downtime & post_recording_break`, `tau = +39.6 s`, `tail_traj_heat`, score `1.784`).

---

## 6. Anti-Leakage Verification, Executed Commands, and Limitations

### 6.1 Programmatic Anti-Leakage and Privacy Checks

- **Zero positive labels in fit/cal**: Verified `fit_positive_count = 0` and `cal_positive_count = 0` on both CU308 and CU412; injecting any positive raises `ValueError` (unit-tested).
- **Strict temporal channel slicing & perturbation invariance**: `fit_channels` and `dev_channels` are sliced strictly to `t_sec < next_split_first_cure_start`. Perturbing all evaluation waveforms (`+55 C`) and labels yielded `eval_perturbation_max_abs_diff = 0.0` across every fitted parameter and threshold on both CU308 and CU412.
- **Prefix causality & zero repeat-sample voting**: Verified via synthetic unit tests (`test_prefix_truncation_invariance_early_and_tail`, `test_no_repeat_sample_voting_early_and_tail`, `test_causal_depress_onset_and_no_next_tire_intrusion`, `test_two_sided_tail_detects_heating_and_cooling`, `test_regime_shift_adaptation_without_mad_collapse`).
- **Privacy scan**: Automated scan across all artifacts in `experiments/dual_p4_v1/` confirmed `barcode_file_hits = 0` and `xlsx_filename_file_hits = 0`.

### 6.2 Executed Verification Commands and Artifacts

| Command | Exit | Result |
|---|---:|---|
| `python -m unittest discover -s tests -p test_dual_p4.py` | 0 | 7/7 targeted synthetic tests passed (`2.608 s`, zero raw Excel reads) |
| `python -m unittest discover -s tests` | 0 | 72/72 repository tests passed (`13.343 s`) |
| `python scripts/run_dual_p4.py` | 0 | Full CU308 + CU412 frozen run completed (`45 s`), all outputs written and privacy-verified |
| `git status --short` | 0 | Only authorized new files and `experiments/dual_p4_v1/` added; existing uncommitted changes untouched |

Delivered files:
- `configs/dual_p4.yaml`
- `src/capsule_leak_pred/models/dual_p4.py`
- `src/capsule_leak_pred/evaluation/dual_p4.py`
- `scripts/run_dual_p4.py`
- `tests/test_dual_p4.py`
- `docs/archive/stage1_3_foundation/2026-12-14-dual_p4-report.md`
- `experiments/dual_p4_v1/`: `comparison.csv`, `events.csv`, `event_window_diagnostics.csv`, `false_alarms.csv`, `config_snapshot.yaml`, `run_metadata.json`, `verify.log`

### 6.3 Limitations and Unverified Items

1. **CU308 Event 1 (`c783`) miss**: `c783` reached `1.143` vs threshold `1.542` because its cooling deviation shrunk as its moderate `+8.9 C` P4A rise progressed, and full-tail calibration includes noisier `P4B` cycles (`norm_temp_q = 6.20`, `norm_delta_q = 6.33`). No post-hoc retuning or `P4A`-only restriction was introduced to chase `c783`.
2. **Statistical uncertainty on small counts**: CU412 has only `n = 1` real positive event and `N_eval_normal = 664` (combined FA 95% Wilson CI `[1.54, 13.20] / 1,000`), and CU308 calibration has `N_cal = 253` temporally autocorrelated cycles (`eval` CI `[1.10, 6.02] / 1,000`). Meeting `<= 5/1,000` retrospectively does not guarantee a `< 5/1,000` field upper confidence bound.
3. **Setpoint proxy on CU308**: Without `PressureInBladder_Actual`, mechanical pressure-drop anomalies and physical exhaust lag relative to PLC setpoint command remain unverified on CU308.
4. **Conditional cure-start replay**: Online replay assumes `t_cure_start` is supplied causally on rising pressure/setpoint; full field latency still depends on live Historian polling and start-trigger debounce.
