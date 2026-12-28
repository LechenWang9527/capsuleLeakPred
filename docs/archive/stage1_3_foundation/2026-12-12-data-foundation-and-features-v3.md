# Plan: Step 1 Cold-Audit Remediation and Hardening (v3 Delta, 2026-12-12)

## 0. Desk Note to Adjutant

Well-played—your `1,043`-column dataset reproduced bit-for-bit, and the fresh Cold Auditor actually hunted down two subtle `MAJOR`s and seven `MINOR`s before they could ambush `CU308`. Have `Luna A/B/C (max)` button up every one cleanly, then send the Cold Auditor right back in for a clean `PASS`.

## 1. Objective & Pass Criteria

Resolve all correctness, causality, fail-fast, cache-provenance, and supervised-selection defects identified in `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-audit.md` without degrading the verified `3,501 x 1,043` `CU412` dataset or breaking any existing tests/legacy scripts.

Acceptance criteria (all mandatory):

1. **`MAJOR-01` (Fail-fast ingestion)**: Unexpected programming/runtime errors inside `.xlsx` worker parsing (`KeyError`, `IndexError`, `RuntimeError`, etc.) MUST propagate out of `ProcessPoolExecutor` instead of being silently reclassified as `corrupt` returning `0` rows; only explicit zip/XML/encoding/format corruption errors skip as `corrupt`.
2. **`MAJOR-02` (Non-redundant unload transition)**: `segmentation.py` unload-bump detector enforces a real closed-before-lift transition (`v_1s <= valve_closed_pct` observed after `t_exhaust_start` before `v_1s >= valve_lift_pct`), preserving all `3,499` real normal-bump cycles (including `48` gradual-ramp cases), rejecting already-open valves, and keeping no-bump downtime recovery (`2` cycles).
3. **`MAJOR-03` (Enforced supervised selector)**: `features/table.py` exposes `select_supervised_dataset(...)` filtering strictly to `target_leak in {0, 1}`, returning the exact `1,022`-column schema allowlist (`0` metadata/target columns), tested across all five `meta_qc_class` values (`X/`, `O/`, `S/`, `R/`, `UNMATCHED_NORMAL`).
4. **All `MINOR-01`..`MINOR-07` fixes implemented and regression-tested**:
   - `MINOR-01`: `phase_sensor.py` `_phase_rows` resolves half-open `[start_s, end_s)` via `np.searchsorted(..., side="left")` without fractional rounding distortion.
   - `MINOR-02`: `segmentation.py` `zoh_resample_single` returns `NaN` for `query_t < src_t[0]` (no future observation backfill), and `segment_cycle_phases` handles leading `NaN` prehistory safely without breaking existing tests.
   - `MINOR-03`: `raw_io.py` & `configs/data.yaml` include explicit `plant_timezone` / canonical timezone rule identity (`ZoneInfo` key + conversion policy version) in cache key instead of ambiguous DST-colliding abbreviations.
   - `MINOR-04`: `raw_io.py` classification catalogue binds `parser_version` cleanly and writes deterministically/atomically so parser changes invalidate old classifications.
   - `MINOR-05`: legacy `load_raw_channels` rejects multi-workcenter inputs cleanly (`ValueError`) while keeping single-machine `4`-workbook `665`-cycle parity.
   - `MINOR-06`: `feature_schema.json` documents `p_high` `[0, 0.40 * dur]` provenance on P4A relative pressure-decay features.
   - `MINOR-07`: `rolling.py` adds explicit `strict_schema: bool = False` (`True` inside production table assembly) verifying expected rolling base columns.
5. **Zero-regression & fresh Cold Re-Audit**: All `unittest` cases (`16` prior + new audit regressions) pass cleanly, cold & warm `scripts/build_feature_table.py` reproduce the `3,501 x 1,043` `cu412_wide_features.parquet` data values identically (verified against pre-v3 baseline Parquet digest `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03`), legacy `load_raw_channels` passes `665/665`, and privacy scan hits `0` leaks.
6. **Cold performance disposition**: Per `v2-audit.md` Section 5.3, accept `~21-22.5 s` eight-worker cold parse as the current baseline (serial is `145.2 s`, theoretical 8x floor ~`18.2 s`, warm cache `< 0.4 s`); do NOT perform unprofiled micro-hacks in this pass.

## 2. References

- Cold Audit findings: `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-audit.md` (`MAJOR-01`..`MAJOR-03`, `MINOR-01`..`MINOR-07`, Sections 2, 3, 5.3)
- Prior build report & approval: `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-report.md`, `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v2-approval.md`
- Baseline Parquet SHA-256 before v3 edits: `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03`

## 3. Delta from v2

Surgical fixes for `MAJOR-01..03` and `MINOR-01..07` plus targeted unit/integration regressions only. No changes to feature definitions, `3,501 x 1,043` data contract, or validated `CU412` segmentation parameters.

## 4. Allowed Write Scope

- `configs/data.yaml`
- `src/capsule_leak_pred/data/{raw_io,segmentation}.py`
- `src/capsule_leak_pred/features/{__init__,phase_sensor,rolling,table}.py`
- `tests/test_raw_io_and_features.py` (additive tests only; do NOT weaken any existing assertion)
- `data/interim/` and `data/processed/` rebuilt outputs
- `docs/plans/2026-12-12-data-foundation-and-features-v3-{enriched,report,verify}.*` and `...-final.txt`

## 5. Forbidden Zones & Constraints

- Strictly READ-ONLY `data/raw/`. Never modify `reports/`, `docs/plans/2026-12-11-*`, `docs/plans/2026-12-12-*-v2-*`, `scripts/validate_ratio_segmentation.py`, `scripts/plot_*.py`, or `tests/test_segmentation_invariance.py`.
- Do NOT run `git commit`, `git push`, or `pip install`.
- Explicit UTF-8 (`encoding="utf-8"`) everywhere, propagated verbatim to every `Luna (max)` subagent.
- Strict privacy (`AGENTS.md`): ZERO raw filenames, ZERO numeric barcode strings, ZERO personal filesystem paths, ZERO emojis.

## 6. Subagent Dispatch Budget (`Astra high` Macro-Controller + `Luna max` Workers)

`gpt-6.3-astra` (`high`) ONLY freezes the v3 contract, delegates cleanly to disjoint `gpt-6-luna` (`reasoning_effort="max"`, `fork_turns="none"`) single-writer workers, verifies outputs, and writes `-v3-report.md`:
- `Luna A` (`max`): `configs/data.yaml`, `src/capsule_leak_pred/data/raw_io.py`, `src/capsule_leak_pred/data/segmentation.py` (`MAJOR-01`, `MAJOR-02`, `MINOR-02`, `MINOR-03`, `MINOR-04`, `MINOR-05`)
- `Luna B` (`max`): `src/capsule_leak_pred/features/{__init__,phase_sensor,rolling,table}.py` (`MAJOR-03`, `MINOR-01`, `MINOR-06`, `MINOR-07`)
- `Luna C` (`max`): `tests/test_raw_io_and_features.py`, full `unittest` suite, cold & warm `build_feature_table.py`, Parquet parity vs baseline `a52b4e510dda5d191b0d310c1e0e0ff5541ad270c8f170fc8fa2689ed0516b03`, `3,499` gradual-ramp segmentation verification, privacy check, and `-v3-verify.log`.

## 7. Verification Commands

- `E:\apps\Python\python.exe -m unittest tests.test_raw_io_and_features -v`
- `E:\apps\Python\python.exe -m unittest discover -s tests -v`
- `E:\apps\Python\python.exe scripts/build_feature_table.py --force-rebuild-cache`
- `E:\apps\Python\python.exe scripts/build_feature_table.py`
- Verify rebuilt `cu412_wide_features.parquet` DataFrame equals pre-v3 baseline (or explain any exact byte change if metadata/parquet header changed while all `3,501 x 1,043` values/dtypes remain identical!)
- Verify `load_raw_channels(Path("data/raw"))` -> `665/665` segmentation + `py_compile` on `scripts/*.py`
- `git --no-optional-locks status --short --untracked-files=all` & `git --no-optional-locks diff --stat`

## 8. Report Requirement

Write concise, high-density technical English engineering report to `docs/archive/stage1_3_foundation/2026-12-12-data-foundation-and-features-v3-report.md` following `report-template.md` (`<= 2` sentence Break-Room Note, `<= 3` lines to `-v3-final.txt`).
