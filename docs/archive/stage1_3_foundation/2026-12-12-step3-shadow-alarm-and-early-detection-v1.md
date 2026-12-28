# Plan: Step 3 Shadow-Alarm Comparison, Online Early-Detection Latency, and Multi-Fault Stress Benchmark (v1, 2026-12-12)

## 0. Desk Note to Adjutant
- Fresh quota, crisp single-pass mission: every gate in Section 1 is hard-quantified—derive the clean statistical & online-prefix methodology first, deepen the plan cleanly, then crush all seven gates in one pass.

## 1. Core Purpose & Detailed Acceptance Criteria (Strict PASS/FAIL Gates)

- **Single Clear Purpose**:
  Establish and quantitatively benchmark a strictly pre-December-calibrated shadow leak-monitoring system—comparing **Track A (interpretable multi-stage white-box rule engine with warmup fallback and pressure/valve `OR` safety net)** against **Track B (pure-NumPy unsupervised normal-boundary baseline)**—to prove whether real thermal leaks (`12/07`) and simulated non-thermal ruptures can be caught **mid-cycle before mold opening** while keeping false alarms `<= 5 / 1,000` across `12/04` regime shifts and completely blocking Step 2's MAD-collapse counterexamples (`Cycle 3`, `Cycle 1955`).

- **Numbered Quantitative Pass Gates (ALL 7 mandatory for `PASS`)**:
  1. **Gate 1 — Zero-Leakage Temporal Calibration & Honest Multi-Window Coverage (`M2` Audit Compliance)**:
     - All fitted bounds, quantiles, MAD/IQR scales, covariance/shrinkage estimators, PCA projections, and anomaly thresholds MUST fit exclusively inside `Cal-Nov` (`meta_start_dt < "2026-12-01"` AND `target_leak == 0`, exact `N = 2,836`). Passing `target_leak == 1` into calibration MUST raise `ValueError`.
     - **Invariance check**: Overwriting ALL rows with `meta_start_dt >= "2026-12-01"` MUST produce `max_abs_diff == 0.0` across all calibrated model/rule parameters.
     - Export full benchmark rows across **all three windows `K in {5, 10, 20}`** (zero cherry-picking of `K=5`), broken out across 5 exact evaluation strata: `Cal-Nov` (`2,836`), `Eval-Dec-Pre04` (`260`), `Eval-Dec-Post04` (`404`), `Warmup-Blind (meta_cycles_in_run < 3)` (`275`), and `Post-Warmup (k >= 3)` (`3,225`). Clearly disclose that `CU412` Dec evaluation is calibration-free temporal evaluation rather than an untouched cross-machine blind set.
  2. **Gate 2 — Track A Rule Engine Defense, Full Warmup Coverage & `<= 5 / 1,000` False-Alarm Target**:
     - Implement `Track A` family (`single_feature_ref`, `multi_stage_and_causal`, `hybrid_guarded_and_or`) in `src/capsule_leak_pred/models/` (`configs/evaluation_step3.yaml` parameters only, zero magic constants).
     - `hybrid_guarded_and_or` MUST return a valid finite decision (`0` or `1`, ZERO `NaN` predictions) on `100%` (`3,501 / 3,501`) of cycles, covering the `275` `k < 3` warmup cycles via explicit conservative `Cal-Nov` extreme absolute guardrails.
     - **Counterexample elimination**: Both Step 2 survivors (`meta_cycle_idx == 3` and `meta_cycle_idx == 1955`) MUST evaluate to **`0` (NOT triggered)** under `hybrid_guarded_and_or` across ALL `K in {5, 10, 20}`.
     - **Hard Quantitative Performance Bar**: Under `hybrid_guarded_and_or`, detect the `2026-12-07 01:45` `X/` leak (`meta_cycle_idx == 3262`, `TPR = 1 / 1`) while holding normal false-alarm rate **`<= 5.0 per 1,000`** on `Cal-Nov` (`<= 14 / 2,836`) AND **`<= 5.0 per 1,000`** on `Eval-Dec-Post04` (`<= 2 / 404` normal cycles). Log exact `meta_cycle_idx`, `meta_start_dt`, and triggering channel for EVERY flagged normal cycle (no barcodes).
  3. **Gate 3 — Track B Pure-NumPy Unsupervised Normal-Boundary Scorer Parity**:
     - Implement pure-NumPy multivariate normal-boundary model(s) (`scipy`/`scikit-learn` forbidden!) fit strictly on `Cal-Nov` (e.g., shrinkage-regularized Mahalanobis or PCA-$T^2$ + SPE $Q$-statistic, explicitly handling `k < 3` warmup `NaN` rows via a clean dedicated warmup/hybrid scorer without silent `fillna(0)` bias).
     - Verify numerical health: covariance / precision matrix MUST be symmetric positive-definite (`min_eigenvalue > 0`; report condition number).
     - Report exact `Cal-Nov` tail thresholds (`q99`, `q99.5`), `Cal-Nov` & `Eval-Dec-Post04` false-alarm rates per `1,000` normal cycles, normal-to-leak score margin, and exact rank of `meta_cycle_idx == 3262` (`target_leak == 1`) side-by-side against `Track A` in `experiments/cu412_step3_v1/track_comparison.csv`.
  4. **Gate 4 — True Online Mid-Cycle Early-Detection Timing (Zero End-of-Cycle Lookahead)**:
     - Audit `src/capsule_leak_pred/data/segmentation.py` and `data/processed/feature_schema.json` to ensure mid-cycle features evaluated at elapsed seconds `t_rel` after `t_cure_start` NEVER depend on `t_cure_end`, total cycle duration `dur`, `p_mid_ratio`, `P4A`, `B`, or `P4B`.
     - Replay `1 s` causal prefix curves from `data/interim/channels_cache/` on `meta_cycle_idx == 3262` (`X/` leak) and normal cycles (`>= 3,499` cycles, reporting exact excluded/total count):
       * Quantify exact **trigger phase** (`P0/P1/P2A/P2B/P3A/P3B` vs `P4A`), exact **elapsed trigger time `t_detect_rel_sec`**, **seconds saved before `t_cure_end`**, AND **online cumulative normal false-alarm rate per `1,000` cycles**!
       * **Mandatory Truncation Equivalence Unit Test**: Truncating synthetic raw curves strictly at `t_detect_rel_sec + 1.0 s` MUST produce the exact same mid-cycle alert trigger and trigger second as the untruncated curve (`0` lookahead proof).
  5. **Gate 5 — Synthetic Multi-Morphology Stress Benchmark (`3` Distinct Failure Modes)**:
     - Apply controlled in-memory perturbations onto steady `Eval-Dec-Post04` cycles (`N >= 200`, never modifying disk Parquet):
       1. **Attenuated Thermal Micro-Leak**: fractional injection `s in {0.10, 0.20, 0.35, 0.50, 0.75, 1.00}` of `12/07` thermal excess -> quantify recall curve & smallest `s` achieving **`>= 95%` detection**.
       2. **Pressure-Loss / Blowout Rupture (Zero Extra Heat)**: steady pressure drop `dp in {-0.5, -1.0, -2.0, -3.0}` bar + accelerated decay without temperature rise -> verify thermal-only branch scores `0%` while **`hybrid_guarded_and_or` (`Press/Valve-OR` safety net) AND/OR `Track B` achieves `>= 95%` recall at `-2.0 bar`** while holding `Cal-Nov` non-thermal false alarms **`<= 5.0 / 1,000`**.
       3. **Valve-Compensation Mid-Leak**: steady valve mean/std surge (`dv in {+3, +6, +10, +15}` pp + mild `-0.3 bar` sag) -> quantify recall curve and active branch attribution (`Temp-AND`, `Press/Valve-OR`, `Track B`).
  6. **Gate 6 — Reusable Engineering Code & `0`-Failure Verification Suite**:
     - Deliverables cleanly placed: `configs/evaluation_step3.yaml`, `src/capsule_leak_pred/models/` (`__init__.py` + Track A / Track B modules), `src/capsule_leak_pred/evaluation/step3_benchmark.py` (benchmark + replay + stress + SVG figures), `scripts/run_step3_benchmark.py`, and `tests/test_step3_shadow_alarm.py`.
     - `E:\apps\Python\python.exe -m py_compile` passes on all new `.py` files (`exit 0`).
     - `E:\apps\Python\python.exe -m unittest discover -s tests -v` runs ALL prior `31` + new Step 3 tests with **`0` failures and `0` skips** (`exit 0`).
     - `E:\apps\Python\python.exe scripts/run_step3_benchmark.py --config configs/evaluation_step3.yaml` completes end-to-end with `exit 0`.
  7. **Gate 7 — Publication Figures, Sanitized CSV/JSON & Strict Privacy**:
     - Export sanitized artifacts (`experiments/cu412_step3_v1/{step3_summary.json,track_comparison.csv,online_early_detection_trace.csv,stress_test_curves.csv,flagged_normal_audit.csv}`) + **3 Okabe-Ito white-background PNG figures via SVG + `pymupdf`** (`reports/figures/cu412_step3_v1_fig1_track_a_vs_b_benchmark.png`, `cu412_step3_v1_fig2_online_early_detection_timeline.png`, `cu412_step3_v1_fig3_multi_fault_stress_curves.png`), verified non-empty and legible.
     - Automated privacy check reports **`0` hits** for raw `.xlsx` filenames, numeric barcode strings, personal paths, and emojis across all Step 3 deliverables; all Step 1/2 protected files & caches remain strictly unmodified.

## 2. Context & References
- Data & Schema: `data/processed/cu412_wide_features.parquet`, `data/processed/feature_schema.json`
- Warm Historian Cache (for causal 1 s online replay): `data/interim/channels_cache/` (via `src/capsule_leak_pred/data/raw_io.py` read-only loader)
- Step 2 Lessons & Baseline Code: `docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1-report.md`, `-audit.md`, `src/capsule_leak_pred/evaluation/step2_diagnostics.py`
- Environment: `E:\apps\Python\python.exe` (Python 3.12.10; `numpy`, `pandas`, `pyarrow`, `pymupdf`, `PyYAML`; NO `scipy`, `scikit-learn`, `matplotlib`).

## 3. Scope & Strategy (Methodology Research -> Plan Deepening -> Execution)
- Execution mode: `SOLO_ASTRA` (`gpt-6.3-astra`, `high` — fast single-pass research, deepen, implement, verify; zero subagent bloat).
- **Mandatory Two-Phase Single-Pass Flow**:
  1. **Research Methodology & Deepen Plan FIRST (before coding)**:
     - Inspect `feature_schema.json` (`availability` tags), `src/capsule_leak_pred/data/segmentation.py` (exact online phase boundary vs `dur`), `src/capsule_leak_pred/features/phase_sensor.py`, and `step2_diagnostics.py`.
     - Use `--search` selectively for clean pure-NumPy covariance shrinkage (Ledoit-Wolf / diagonal shrinkage) & PCA-$T^2$/$Q$ statistical process monitoring bounds + causal prefix phase estimation when cycle end is unseen.
     - Derive exact Track A boolean & cold-start math, Track B covariance/missingness math, causal online prefix boundary algorithm (zero lookahead!), and synthetic rupture perturbations; write clean methodology summary in `docs/archive/stage1_3_foundation/2026-12-12-step3-shadow-alarm-and-early-detection-v1-report.md` (`## 2`).
     - HALT before coding ONLY on genuine fatal blockers (`HALTED_ON_MAJOR_ISSUES`) or truly unresolvable user forks (`NEEDS_DESIGN_CLARIFICATION`).
  2. **Execute & Verify End-to-End**:
     - Immediately implement `configs/evaluation_step3.yaml`, `models/`, `evaluation/step3_benchmark.py`, `scripts/run_step3_benchmark.py`, and `tests/test_step3_shadow_alarm.py`; run all verification gates cleanly; confirm every quantitative threshold in Gate 1–7 passes; write `-report.md`.

## 4. Forbidden Zones & Constraints
- Read-only: `data/raw/`, `data/processed/*`, `data/interim/*`, `src/capsule_leak_pred/data/`, `src/capsule_leak_pred/features/`, `tests/test_raw_io_and_features.py`, `tests/test_segmentation_invariance.py`, `tests/test_step2_evaluation.py`, `reports/cu412_eda_v1/`, `docs/plans/2026-12-11-*`, `docs/plans/2026-12-12-data-foundation-*`, `docs/plans/2026-12-12-step2-*`.
- Do NOT run `--force-rebuild-cache`, `git commit`, `git push`, or `pip install`.
- Follow `AGENTS.md`: explicit UTF-8, Okabe-Ito white-background figures, zero raw `.xlsx` filenames, zero numeric barcodes, zero personal paths, zero emojis anywhere.

## 5. Verification Commands (Fast & Targeted First)
- `E:\apps\Python\python.exe -m py_compile src/capsule_leak_pred/models/*.py src/capsule_leak_pred/evaluation/step3_benchmark.py scripts/run_step3_benchmark.py`
- `E:\apps\Python\python.exe -m unittest tests.test_step3_shadow_alarm -v`
- `E:\apps\Python\python.exe -m unittest discover -s tests -v`
- `E:\apps\Python\python.exe scripts/run_step3_benchmark.py --config configs/evaluation_step3.yaml`
- Privacy scan + verify all 3 PNGs and 5 CSV/JSON files non-empty + `git status --short`.

## 6. Report Requirement
Write concise, high-density technical English to `docs/archive/stage1_3_foundation/2026-12-12-step3-shadow-alarm-and-early-detection-v1-report.md` following `~/.gemini/config/skills/codex-dispatch/references/report-template.md`, explicitly grading **Gate 1 through Gate 7 (`PASS` / `FAIL` with exact measured numbers)** and keeping final output to `<= 3` lines.
