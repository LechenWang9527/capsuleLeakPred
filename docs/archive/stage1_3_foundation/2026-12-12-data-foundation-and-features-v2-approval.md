# Hakimi Approval Addendum for Round 2 Execution (v2, 2026-12-12)

**Approval Status: APPROVED_WITH_3_ADDITIONS -> PROCEED TO ROUND 2**

Reviewed `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-research.md` (`45,270` Astra tokens; `Luna max` subagents `data_spec` & `feature_spec`). All architectural decisions (timestamp repair, SHA-256 atomic cache, 120 s break rejection with raw up-crossing neighbor preservation, 5 s post-zero no-bump P4A closure with zero-duration `NaN` markers for absent `B`/`P4B`, window-local shifted MAD, family scale floors, and `(Cav., BC)` fail-fast uniqueness join) are **APPROVED** subject to the 3 concrete additions below before freezing the interface contract for `Luna A / B / C`:

1. **Preserve Interpretable QC & Datetime Metadata (`metadata` = 20 columns instead of 16)**:
   In addition to the 16 `meta_*` columns in Section 5.4, retain these 4 anonymized, leak-free metadata columns:
   - `meta_start_dt`: host-local `"YYYY-MM-DD HH:MM:SS"` string formatted from `meta_t_cure_start` (`post_pulse` / cycle timestamp)
   - `meta_cycles_in_run`: `int32` (`0`-based cycle index inside the current continuous run since the latest `is_post_downtime` or `is_post_recording_break` reset; `>= 3` indicates rolling history eligibility)
   - `meta_qc_class`: categorical string (`"X/"`, `"O/"`, `"S/"`, `"R/"`, `"UNMATCHED_NORMAL"`, `label_only`) so Step 2/3 can separate cleared `O/` hard negatives from `UNMATCHED_NORMAL`
   - `meta_qc_grade`: stripped uppercase grade string from `FC60` `Grd.` when matched, else `None` (`label_only`)
   Keep all 20 `meta_*` columns excluded from predictor feature counts and rolling expansion.

2. **Add Physical-Unit `delta_k{5,10,20}` Export for Core Interpretable Channels (`configs/features.yaml`)**:
   - Keep all `711` `{feat}__robust_z_k{5,10,20}` columns (`237` continuous base features x `3` windows).
   - Additionally define a concise `rolling.delta_features` whitelist (`16` core physical indicators) in `configs/features.yaml` and export `{feat}__delta_k{5,10,20}` = `x_i - m_{i,K}` (`48` continuous columns in physical units `C`, `%`, `bar`, `s`, or ratio) for Step 2/3 white-box rule interpretability:
     1. `temp_P2A_mean_c`
     2. `temp_P2A_rebound_c`
     3. `temp_P2B_mean_c`
     4. `temp_P3A_mean_abs_step_c`
     5. `temp_P3B_mean_c`
     6. `temp_P3B_mean_abs_step_c`
     7. `temp_steady_mean_c`
     8. `temp_P4A_rise_c`
     9. `temp_P4A_peak_c`
     10. `temp_B_min_c`
     11. `temp_P4B_mean_c`
     12. `temp_P4B_early_rise_c`
     13. `valve_steady_std_pct`
     14. `pressure_steady_std_bar`
     15. `pressure_P4A_decay_to_zero_floor_s`
     16. `cross_steady_valve_to_pressure_std_ratio`
   - Final deterministic table column breakdown becomes `263` `phase_sensor` + `759` `rolling` (`711` `robust_z` + `48` `delta`) + `20` `metadata` + `1` `target_leak` = **`1,043` columns** (document exact breakdown in `feature_schema.json` and `dataset_build_audit.json`).

3. **Two Minor Edge-Case Guards to Lock in Code & Tests**:
   - **Pre-build `FC60` workcenter mapping check**: If any normalized `Cav.` in `FC60` matches `"CU412"`, assert `X/` count == `1` on `CU412` and verify that the `2026-12-07 01:45` cycle row matches with `target_leak == 1` and `meta_qc_class == "X/"`.
   - **Real `load_raw_channels(Path("data/raw"))` runtime check**: In Round 2 verification (Luna C), actually execute `load_raw_channels(Path("data/raw"))` (top-level backward-compat path) and confirm it parses the 4 top-level workbooks (`665` complete cycles cleanly segmentable) without error alongside the full recursive `load_workcenter_channels(...)` cold/warm build.
