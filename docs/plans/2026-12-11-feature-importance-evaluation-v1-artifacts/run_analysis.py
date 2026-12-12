"""Run the plan's read-only CU412 cycle audit and feature analysis."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import logging
from pathlib import Path
import platform
from unittest.mock import patch
import xml.etree.ElementTree as ET
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd
import yaml

from capsule_leak_pred.data import raw_io
from capsule_leak_pred.data.segmentation import (
    PHASE_METADATA,
    build_dynamic_grid,
    detect_complete_cycles,
    load_segmentation_config,
    segment_cycle_phases,
    zoh_resample_single,
)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RAW = ROOT / "data/raw"
INVENTORY = ROOT / "data/interim/raw_inventory_audit.json"
CONFIG = ROOT / "configs/segmentation.yaml"
MACHINE = "CU412"
LEAK_START = "2026-12-07 01:45:57"
LOGGER = logging.getLogger("cu412_feature_evaluation")


class SelectedWorkbooks:
    """Give the existing reader one read-only view across both raw directories."""

    def __init__(self, files: list[Path]) -> None:
        self.files = files

    def glob(self, pattern: str) -> list[Path]:
        if pattern != "*.xlsx":
            raise ValueError("Unexpected workbook selector.")
        return self.files

    def __str__(self) -> str:
        return "verified CU412 workbook selection"


def select_workbooks() -> tuple[list[Path], Path, int]:
    """Identify inventoried CU412 workbooks and the separate QC workbook."""
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8-sig"))["ts_files"]
    all_files = list(RAW.rglob("*.xlsx"))
    by_name = {path.name: path for path in all_files}
    if len(by_name) != len(all_files):
        raise ValueError("Duplicate workbook basenames.")
    selected = []
    bad_count = 0
    inventory_names = set()
    for entry in inventory:
        name = Path(entry["path"]).name
        inventory_names.add(name)
        workbook = by_name.get(name)
        if workbook is None:
            raise ValueError("An inventoried workbook is missing.")
        with workbook.open("rb") as source:
            digest = sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if not digest.hexdigest().startswith(entry["sha12"]):
            raise ValueError("An inventoried workbook no longer matches its fingerprint.")
        if not is_zipfile(workbook):
            bad_count += 1
        elif not entry["error"] and set(entry["wcs"]) == {MACHINE}:
            selected.append(workbook)
    labels, = [path for path in all_files if path.name not in inventory_names]
    if len(selected) != 20:
        raise ValueError("Expected 20 inventoried CU412 channel workbooks.")
    return selected, labels, bad_count


def read_qc_rows(workbook: Path) -> list[dict[str, str]]:
    """Read only the ID used for the private join and the needed QC fields."""
    fields = {"BC", "Anom.c.", "Cls.", "Cav."}
    with ZipFile(workbook) as archive:
        strings = raw_io.parse_shared_strings(archive)
        sheet, = [n for n in archive.namelist()
                  if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
        result = []
        with archive.open(sheet) as stream:
            columns = {}
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                values = {}
                for cell in row:
                    match = raw_io.CELL_REF_RE.fullmatch(cell.get("r", ""))
                    if match is None:
                        continue
                    value = cell.findtext("{*}v", "")
                    if cell.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(node.text or "" for node in cell.iter("{*}t"))
                    values[match[1]] = value.strip()
                row.clear()
                if not columns:
                    columns = {col: value for col, value in values.items() if value in fields}
                    if set(columns.values()) != fields:
                        raise ValueError("QC workbook header does not contain required fields.")
                else:
                    result.append({key: values.get(col, "") for col, key in columns.items()})
    return result


def source_arrays(channels: dict[str, pd.DataFrame]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return temperature, valve and pressure as ordered numeric source arrays."""
    return [
        (channels[tag]["t_sec"].to_numpy(dtype=float), channels[tag]["val"].to_numpy(dtype=float))
        for tag in (raw_io.TAG_TEMP, raw_io.TAG_VALVE, raw_io.TAG_PRESSURE)
    ]


def phase_data(cycle, sources: list[tuple[np.ndarray, np.ndarray]], config: dict):
    """Segment every cycle first, then select the aligned grid in each phase."""
    grid = build_dynamic_grid(cycle.cycle_duration_sec, config)
    temp, valve, pressure = [
        zoh_resample_single(cycle.t_cure_start, times, values, grid) for times, values in sources
    ]
    result = segment_cycle_phases(
        pressure, valve, temp, grid, cycle.cycle_duration_sec, cycle.has_next_tire, config
    )
    if result is None:
        return None
    expected = tuple(short for _, _, short in PHASE_METADATA)
    assert tuple(phase.short_code for phase in result.phases) == expected
    matrix = np.column_stack((grid, temp, valve, pressure))
    phases = {}
    for i, phase in enumerate(result.phases):
        if i:
            assert phase.start_s == result.phases[i - 1].end_s
        sl = slice(*np.searchsorted(grid, [phase.start_s, phase.end_s]))
        values = matrix[sl]
        assert values.size and np.isfinite(values).all()
        phases[phase.short_code] = values.copy()
    t0 = cycle.t_cure_start + result.phases[0].start_s
    t1 = cycle.t_cure_start + phases[expected[-1]][-1, 0]
    outside = any(t0 < times[0] or t1 > times[-1] for times, _ in sources)
    return phases, outside, result.vacuum_capped_by_stop


def load_cohort() -> tuple[list[dict], dict, dict, list[bool]]:
    """Find the private label match and return phase data without business IDs."""
    files, label_workbook, bad_count = select_workbooks()
    config = load_segmentation_config(CONFIG)
    tags = tuple(config["channels"][key] for key in ("pressure", "valve", "temp", "barcode"))
    with patch.object(raw_io, "Path", return_value=SelectedWorkbooks(files)):
        channels = raw_io.load_raw_channels(RAW, tags, config["channels"]["good_quality_tokens"])
    barcodes = channels[raw_io.TAG_BARCODE]["val"]
    digital = barcodes[barcodes.str.fullmatch(r"\d+")]
    digital_ids = set(digital)
    fc60 = [
        row for row in read_qc_rows(label_workbook)
        if row["Anom.c."] in {"60", "60.0"} and row["BC"] in digital_ids
    ]
    machine_fc60 = [row for row in fc60 if row["Cav."].upper() == MACHINE]
    cycles = detect_complete_cycles(channels, config)
    leak, = [cycle for cycle in cycles if cycle.start_dt_str == LEAK_START]
    qc_row, = machine_fc60
    assert qc_row["Cls."] == "X/" and qc_row["BC"] == leak.barcode
    assert sum(cycle.barcode == leak.barcode for cycle in cycles) == 1
    assert len(cycles) == len({cycle.barcode for cycle in cycles})

    sources = source_arrays(channels)
    normals = []
    groups = []
    pos = None
    dropped = Counter()
    control_segments = Counter()
    excluded_details = []
    valid_normal_durations = []
    press_times = sources[2][0]
    downtime_gap = config["cycle_detection"]["downtime_gap_sec"]
    pressure_breaks = np.flatnonzero(np.diff(press_times) > downtime_gap)
    pressure_break_starts = press_times[pressure_breaks]
    pressure_break_ends = press_times[pressure_breaks + 1]
    cutoff = datetime.fromisoformat("2026-12-04 12:38:00").timestamp()
    for cycle in cycles:
        crosses_recording_break = bool(((pressure_break_starts >= cycle.t_cure_start) &
                                        (pressure_break_ends <= cycle.t_cure_end)).any())
        segmented = None if crosses_recording_break else phase_data(cycle, sources, config)
        if segmented is None:
            if cycle is leak:
                raise ValueError("The confirmed leak did not segment into nine phases.")
            reason = "main_pulse_crosses_pressure_recording_break" if crosses_recording_break else "phase_segmentation_failed"
            dropped[reason] += 1
            excluded_details.append({"reason": reason, "duration_sec": round(cycle.cycle_duration_sec, 3)})
            continue
        phases, outside, capped = segmented
        if outside:
            if cycle is leak:
                raise ValueError("The confirmed leak extends outside numeric source support.")
            dropped["outside_numeric_source_support"] += 1
            continue
        if cycle is leak:
            pos = phases
        else:
            normals.append(phases)
            valid_normal_durations.append(cycle.cycle_duration_sec)
            after_change = cycle.t_cure_start >= cutoff
            groups.append(after_change)
            control_segments["normal_post_process_change"] += int(after_change)
            control_segments["normal_vacuum_capped"] += int(capped)

    assert pos is not None
    bounds = {
        phase: {"start_s": int(arr[0, 0]), "last_sample_s": int(arr[-1, 0]), "n_samples": len(arr)}
        for phase, arr in pos.items()
    }
    counts = {
        "valid_timeseries_workbooks": len(files),
        "invalid_timeseries_workbooks": bad_count,
        "label_workbooks": 1,
        "numeric_barcode_observations": len(digital),
        "unique_numeric_barcodes": int(digital.nunique()),
        "complete_cycles_detected": len(cycles),
        "unique_barcodes_without_detected_cycle": len(digital_ids - {c.barcode for c in cycles}),
        "normal_reference_cycles": len(normals),
        "confirmed_leaks": 1,
        "fc60_barcode_matches_all_machine_rows": len(fc60),
        "fc60_barcode_matches_same_machine_rows": len(machine_fc60),
        "excluded_after_detection": dict(dropped),
        "normal_vacuum_capped": control_segments["normal_vacuum_capped"],
        "normal_post_process_change": control_segments["normal_post_process_change"],
        "excluded_cycle_details": excluded_details,
        "pressure_recording_break_cutoff_sec": downtime_gap,
        "normal_min_main_duration_sec": round(min(valid_normal_durations), 3),
        "normal_max_main_duration_sec": round(max(valid_normal_durations), 3),
        "leak_start": LEAK_START,
        "leak_qc_class": qc_row["Cls."],
        "leak_duration_sec": round(leak.cycle_duration_sec, 3),
        "leak_phase_bounds": bounds,
        "phase_grid_step_sec": config["resampling"]["dt_sec"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyyaml": yaml.__version__,
    }
    LOGGER.info("Cycle audit completed: %s", {k: v for k, v in counts.items() if k != "leak_phase_bounds"})
    return normals, pos, counts, groups


def main() -> None:
    """Execute the data audit, or the complete plan with the same audited cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    normals, pos, counts, groups = load_cohort()
    (OUT / "cycle_audit.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    if args.audit_only:
        return
    from feature_statistics import evaluate
    from features import FEATURES, extract_features
    from sensitivity import scan_sensitivity

    normal = pd.DataFrame(extract_features(cycle) for cycle in normals)
    leak = pd.Series(extract_features(pos), dtype=float)
    assert list(normal) == list(leak.index) == list(FEATURES)
    assert np.isfinite(normal.to_numpy(dtype=float)).all()
    assert np.isfinite(leak.to_numpy()).all()
    normal.to_csv(OUT / "normal_features.csv", index=False, encoding="utf-8")
    ranking = evaluate(normal, leak, FEATURES, OUT)
    scan_sensitivity(pos, extract_features, normal, ranking, FEATURES, OUT)
    post_change = np.array(groups, dtype=bool)
    counts["top3_false_alarms_by_workflow_period"] = {}
    for row in ranking.head(3).itertuples(index=False):
        alarms = normal[row.feature_id].to_numpy() > row.recommended_threshold
        counts["top3_false_alarms_by_workflow_period"][row.feature_id] = {
            "before_change": int((alarms & ~post_change).sum()),
            "after_change": int((alarms & post_change).sum()),
        }
    # Record data-driven examples and overlap on the same reference set.
    rise = normal["temp_P4A_rise_c"]
    counts["p4a_rise_gt_20_n"] = int((rise > 20).sum())
    counts["p4a_rise_gt_20_rate"] = float((rise > 20).mean())
    counts["p4a_observed_rise_c"] = float(leak["temp_P4A_rise_c"])
    counts["normal_feature_matrix_nonfinite"] = int((~np.isfinite(normal.to_numpy())).sum())
    counts["leak_feature_vector_nonfinite"] = int((~np.isfinite(leak.to_numpy())).sum())
    counts["candidate_features"] = len(FEATURES)
    counts["features_by_channel"] = dict(Counter(key.split("_", 1)[0] for key in FEATURES))
    (OUT / "cycle_audit.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    LOGGER.info("Full analysis completed: %d normal cycles, %d features.", len(normal), len(FEATURES))


if __name__ == "__main__":
    main()
