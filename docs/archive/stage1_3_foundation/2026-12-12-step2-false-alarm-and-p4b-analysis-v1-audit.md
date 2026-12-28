AUDIT_VERDICT: ISSUES_FOUND

**8 MAJOR findings. No BLOCKER.** November calibration isolation passes. The main failures concern the implemented gate, statistical interpretation, phenotype attribution, and report accuracy.

## 1. MAJOR findings

### M1. DUAL_GATE bypasses its calibrated physical threshold

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:296-304`  
`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1.md:60`

The plan specifies `delta > max(Nov_q95, practical_floor)`. The implementation selects the configured floor whenever positive and uses `>=`. All 16 configured floors are positive, rendering calibrated q95 ineffective.

Independent recomputation on the frozen Parquet produced:

| K | Features with q95 above floor | Implemented post-shift FA | Planned post-shift FA |
|---|---:|---:|---:|
| 5 | 6 | 0.6338% | 0.5458% |
| 10 | 6 | 0.9331% | 0.8627% |
| 20 | 9 | 1.2324% | 0.8627% |

The strict planned gate removes 44, 39 and 74 normal feature-level alerts respectively. K=5 remains the lowest-FA candidate.

### M2. December holdout is consumed by window selection

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:697-718`  
`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1-report.md:36,90`

`recommend_best_window` maximizes rank-1 counts on the sole December leak, then minimizes December post-shift FA. It also restricts candidates to DUAL_GATE before ranking.

The resulting K=5 recommendation is exploratory model selection. Reusing December as the proposed Step 3 “pure blind test” constitutes selection leakage. Threshold fitting itself remains clean.

### M3. Claimed elimination of MAD-floor spikes is demonstrably false

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:715-718`  
`experiments/cu412_step2_v1/step2_summary.json:27`  
`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1-report.md:8`

Actual normal cycles surviving DUAL_GATE at K=5:

| Cycle | Feature | Delta | Robust z | Gate floor |
|---|---|---:|---:|---:|
| 3 | P2B mean | 2.7992 | 93.3078 | 1.0 |
| 1955 | P4B mean | 6.7581 | 225.2688 | 5.0 |

Both have reconstructed scale `delta / z = 0.03`. Cycle 3 also survives K=10, retaining its score above the genuine leak. The gate suppresses some small-delta spikes but leaves the headline counterexamples intact.

### M4. Phenotype attribution materially violates the planned taxonomy

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:380-398,494-533`  
`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1.md:68-76`

- STOP and COLD precede MAD, reversing the planned priority. Thirty-three flagged cycles satisfy both implemented MAD and cold-start conditions.
- MAD requires absence of delta exceedance instead of absence of absolute exceedance. Nine of 67 MAD-labelled cycles exceed an absolute threshold. Only 10 of 67 have a verified floor-bound triggering probe.
- QUANTIZATION requires no actual step/rate spike. Of 110 assigned cycles, 97 exceed neither P3A step nor valve standard-deviation q99 under any of the three audited lenses.
- The three top-30 lists produce 76 unique cycles. The export truncates these to 50, dropping 12 top-z and 14 top-ABS candidates.
- The reported 692 cycles cover eight probes. All 16 comparison features at K=10 yield 934 flagged normals.

The published root-cause percentages reproduce the implemented rules but cannot support the stated physical attribution.

### M5. P4B constant handling fabricates ranks and extreme z-scores

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:543-548,595,658-665`  
`experiments/cu412_step2_v1/p4b_feature_ranking.csv:36,47,50`

Zero November IQR plus leak equality to the median does not establish constancy. Six of 12 `Constant_Zero_Floor` features vary across valid observations.

`valve_P4B_max_pct` has three distinct values and an empirical descending leak rank of 3. The exported rank is forcibly overwritten to 3,499.

Separately, zero MAD divided through an arbitrary `1e-6` scale produces `valve_B_max_pct` z = -20,000,000. Its leak value equals the post-shift median and occurs in 362/404 post-shift normals. The resulting inversion classification is statistically misleading.

### M6. Two-sided separation metrics use incompatible score spaces

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:169-184,244-252,295-315`  
`experiments/cu412_step2_v1/abs_vs_causal_comparison.csv:112`

`temp_P4B_early_rise_c` correctly receives two-sided ABS rank 1. Its exported margin is -33.5 and margin ratio is -2.1604 because both use the signed upper-tail maximum.

Using the same absolute deviation employed for ranking yields leak deviation 22.9, maximum normal deviation 18.5 and positive separation margin 4.4.

These inconsistent ratios enter window aggregation and recommendation tie-breaking. Threshold descriptions also advertise one-sided q99 comparisons for two-sided tests.

### M7. P4B capped-run control and missing-value ranking are incomplete

`src/capsule_leak_pred/evaluation/step2_diagnostics.py:587-609,619-639,663-665`  
`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1.md:79-82`

The implementation exports a pooled capped median without an uncapped comparator or temporal stratification. The confirmed leak is itself capped.

Independent P4B mean-temperature medians:

| Regime | Capped | Uncapped |
|---|---:|---:|
| November | 70.3662 | 67.0555 |
| December post-shift | 91.5324 | 90.8521 |

Pooled statistics confound capping with regime composition.

An in-memory missing-leak mutation also reproduced a ranking defect. Missing P4B mean receives rank `-1`, sorts first, and loses its otherwise computable normal robust-z FA rate.

### M8. Report and figures contain contradictory empirical claims

`docs/archive/stage1_3_foundation/2026-12-12-step2-false-alarm-and-p4b-analysis-v1-report.md:8-9,68-69`  
`src/capsule_leak_pred/evaluation/step2_figures.py:110,145,324`

- Reported `Secondary_Weak = 16` contradicts JSON lines 219-222, which contain four secondary and 12 constant-floor features.
- Reported P4B mean causal ranks `#46-#59` omit K=10 ROBUST_Z and DUAL_GATE rank `#12` in comparison CSV lines 106-108.
- Reported normal early-rise range `12.3-23.1 C` comprises two regime medians. The actual normal range is `4.6-33.7 C`.
- Figures 1 and 3 advertise ranks among 3,501 cycles. Rolling comparisons contain only 3,225 or 3,226 finite observations. Mean rolling coverage is 92.1397%.
- Figure 2 clamps three negative z-scores below -12, including the observed minimum of -19.9747.

## 2. Independent verification

| Check | Result |
|---|---|
| Frozen Parquet | 3,501 x 1,043, SHA-256 matches plan |
| Calibration | 2,836 November normals, zero December/positive contamination |
| Holdout | 260 pre-shift normals, 404 post-shift normals, one leak |
| Mutation audit | 826 columns overwritten outside November, calibration statistics unchanged |
| Comparison CSV | All 160 rows reproduce implemented formulas and finite FA denominators |
| P4B | All 54 features have two missing observations and zero finite no-bump observations |
| Phenotype CSV | All six counts and November/December partitions reproduced |
| JSON | Window, phenotype, role, predecessor and top-feature summaries match CSV |
| Figures | All three 3,400 x 1,550 PNGs pixel-identical to fresh in-memory SVG renders |
| Privacy | 15 text deliverables plus three rendered figures checked. Zero raw workbook filenames, actual barcodes, personal paths or emojis |
| Step 1 integrity | Protected tracked files unchanged. Frozen Parquet hash preserved |

## 3. Test execution

`E:\apps\Python\python.exe -m unittest tests.test_step2_evaluation -v`

Four passed. One `TemporaryDirectory` test blocked by the Windows read-only sandbox at `tests/test_step2_evaluation.py:233`.

`E:\apps\Python\python.exe -m unittest discover -s tests -v`

30 executed, 24 passed, six temporary-directory errors. All 20 non-temporary Step 1 tests passed. No assertion failures.

## 4. INFO

No files modified, no CLI artifact overwrite, no installation, no commit or push. The sandbox prevents independent confirmation of the reported unrestricted 30/30 test result.

## 5. Disposition

Return Step 2 for correction before accepting PASS. Preserve K=5 as an exploratory candidate and reserve genuinely unseen observations for confirmatory evaluation.

## 6. Break-Room Note

Hakimi, the November fence held. Cycle 3, however, walked straight through both gates.