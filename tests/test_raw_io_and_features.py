"""Regression tests for ingestion, segmentation, causal features, and joins."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from capsule_leak_pred.data import load_dataset_inputs  # noqa: E402
from capsule_leak_pred.data.raw_io import (  # noqa: E402
    DEFAULT_TARGET_TAGS,
    EXCEL_EPOCH,
    PARSER_VERSION,
    SourceEntry,
    TAG_BARCODE,
    TAG_PRESSURE,
    TAG_TEMP,
    TAG_VALVE,
    TelemetryParseJob,
    _parse_entries,
    _read_catalogue,
    _write_catalogue,
    load_raw_channels,
    parse_excel_timestamp,
)
from capsule_leak_pred.data.segmentation import (  # noqa: E402
    PHASE_METADATA,
    CycleSegmentationResult,
    PhaseSegment,
    build_dynamic_grid,
    detect_complete_cycles,
    load_segmentation_config,
    segment_cycle_phases,
    zoh_resample_single,
)
from capsule_leak_pred.features import (  # noqa: E402
    add_rolling_features,
    assemble_feature_table,
    continuous_feature_columns,
    extract_phase_features,
    feature_columns,
    join_fc60_labels,
    phase_feature_columns,
    rolling_column_names,
    select_supervised_dataset,
)
from capsule_leak_pred.features.phase_sensor import _phase_rows  # noqa: E402


def _raise_worker_runtime_error(job: TelemetryParseJob) -> None:
    """Raise an injected parser failure inside a process-pool worker."""
    raise RuntimeError("injected worker runtime failure")


def _raise_worker_key_error(job: TelemetryParseJob) -> None:
    """Raise an injected parser failure inside a process-pool worker."""
    raise KeyError("injected worker key failure")

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"


def _column_letters(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _write_xlsx(path: Path, rows: Sequence[Sequence[str]], *, inline_strings: bool = False) -> None:
    """Write a minimal standards-shaped XLSX fixture without optional packages."""
    unique: list[str] = []
    lookup: dict[str, int] = {}
    for row in rows:
        for value in row:
            value = str(value)
            if value not in lookup:
                lookup[value] = len(unique)
                unique.append(value)

    workbook = ET.Element(f"{{{MAIN_NS}}}workbook")
    sheets = ET.SubElement(workbook, f"{{{MAIN_NS}}}sheets")
    ET.SubElement(
        sheets,
        f"{{{MAIN_NS}}}sheet",
        {"name": "Data", "sheetId": "1", f"{{{REL_NS}}}id": "rId1"},
    )
    rels = ET.Element(f"{{{PKG_REL_NS}}}Relationships")
    ET.SubElement(
        rels,
        f"{{{PKG_REL_NS}}}Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "Target": "worksheets/sheet1.xml",
        },
    )
    content_types = ET.Element(f"{{{CONTENT_NS}}}Types")
    ET.SubElement(
        content_types,
        f"{{{CONTENT_NS}}}Default",
        {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_NS}}}Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_NS}}}Override",
        {
            "PartName": "/xl/workbook.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        },
    )
    ET.SubElement(
        content_types,
        f"{{{CONTENT_NS}}}Override",
        {
            "PartName": "/xl/worksheets/sheet1.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
        },
    )

    shared = ET.Element(f"{{{MAIN_NS}}}sst", {"count": str(sum(map(len, rows))), "uniqueCount": str(len(unique))})
    for value in unique:
        si = ET.SubElement(shared, f"{{{MAIN_NS}}}si")
        ET.SubElement(si, f"{{{MAIN_NS}}}t").text = value

    sheet = ET.Element(f"{{{MAIN_NS}}}worksheet")
    sheet_data = ET.SubElement(sheet, f"{{{MAIN_NS}}}sheetData")
    for row_index, row_values in enumerate(rows, start=1):
        row = ET.SubElement(sheet_data, f"{{{MAIN_NS}}}row", {"r": str(row_index)})
        for col_index, value in enumerate(row_values, start=1):
            cell_type = "inlineStr" if inline_strings else "s"
            cell = ET.SubElement(
                row,
                f"{{{MAIN_NS}}}c",
                {"r": f"{_column_letters(col_index)}{row_index}", "t": cell_type},
            )
            if inline_strings:
                inline = ET.SubElement(cell, f"{{{MAIN_NS}}}is")
                ET.SubElement(inline, f"{{{MAIN_NS}}}t").text = str(value)
            else:
                ET.SubElement(cell, f"{{{MAIN_NS}}}v").text = str(lookup[str(value)])

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", ET.tostring(content_types, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/workbook.xml", ET.tostring(workbook, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/_rels/workbook.xml.rels", ET.tostring(rels, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/sharedStrings.xml", ET.tostring(shared, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet, encoding="utf-8", xml_declaration=True))


def _telemetry_rows(workcenter: str, barcode: str, base: datetime) -> list[list[str]]:
    rows = [["Workcenter", "Tag", "TimeStamp", "QualityState", "Value", "Aggregate"]]
    for tag_index, tag in enumerate(DEFAULT_TARGET_TAGS):
        for sample_index, value in enumerate(("1.25", "2.50")):
            timestamp = base + timedelta(seconds=tag_index * 10 + sample_index)
            rows.append(
                [
                    workcenter,
                    tag,
                    timestamp.isoformat(timespec="milliseconds"),
                    "Good",
                    barcode if tag == TAG_BARCODE else value,
                    "",
                ]
            )
    return rows


def _label_rows() -> list[list[str]]:
    return [
        ["Cav.", "BC", "Cls.", "Grd."],
        ["MC-A", "BC-A", "O/", "A"],
        ["MC-B", "BC-B", "X/", "B"],
    ]


def _empty_labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "meta_workcenter": pd.Series(dtype="string"),
            "meta_barcode": pd.Series(dtype="string"),
            "fc60_class": pd.Series(dtype="string"),
            "fc60_grade": pd.Series(dtype="string"),
            "target_leak": pd.Series(dtype="int8"),
        }
    )


def _synthetic_cycle(
    cfg: dict[str, Any],
    *,
    cycle_dur_s: float = 655.0,
    p_scale: float = 1.0,
    with_bump: bool = True,
    include_next_tire: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a one-second cycle curve with configurable unload behavior."""
    grid = build_dynamic_grid(cycle_dur_s, cfg)
    pressure = np.zeros(len(grid), dtype=np.float64)
    valve = np.zeros(len(grid), dtype=np.float64)
    temperature = np.full(len(grid), 102.0, dtype=np.float64)
    ramp_start = 256 if cycle_dur_s <= 680.0 else 310
    mid_start = ramp_start + 60
    exhaust_start = int(round(cycle_dur_s)) - 5
    bump_start = exhaust_start + 34
    next_start = bump_start + 45
    bump_pressure = [0.06, 0.16, 0.14, 0.09, 0.04, 0.015, 0.0]

    for index, grid_time in enumerate(grid):
        second = int(grid_time)
        if -45 <= second < 0:
            pressure[index] = 0.55
            valve[index] = 75.0
            temperature[index] = 101.0 + 0.04 * (second + 45)
        elif 0 <= second < 12:
            fraction = second / 12.0
            pressure[index] = 0.55 + (16.6 - 0.55) * fraction
            valve[index] = 85.0
            temperature[index] = 103.0 + 1.2 * fraction
        elif 12 <= second < ramp_start:
            elapsed = second - 12
            pressure[index] = 16.6 - 0.04 * (min(elapsed, 85) / 85.0)
            valve[index] = 28.0
            temperature[index] = 104.2 + 0.015 * min(elapsed, 200)
        elif ramp_start <= second < mid_start:
            fraction = (second - ramp_start) / float(mid_start - ramp_start)
            pressure[index] = 16.56 - (16.56 - 11.95) * fraction
            valve[index] = 14.0
            temperature[index] = 107.2 - 0.01 * (second - ramp_start)
        elif mid_start <= second < exhaust_start:
            pressure[index] = 11.95
            valve[index] = 22.0
            temperature[index] = 106.6 + 0.003 * (second - mid_start)
        elif exhaust_start <= second < bump_start:
            elapsed = second - exhaust_start
            valve[index] = 0.0
            if elapsed < 5:
                pressure[index] = 11.95 * (1.0 - (elapsed + 1) / 5.0)
                if elapsed == 4:
                    pressure[index] = 0.65
            elif elapsed < 22:
                pressure[index] = max(0.0, 0.65 * (1.0 - (elapsed - 4) / 18.0))
            else:
                pressure[index] = 0.0
            temperature[index] = 107.5 - 0.05 * elapsed
        elif bump_start <= second < bump_start + 7:
            elapsed = second - bump_start
            if with_bump:
                valve[index] = 30.0 if elapsed < 3 else 0.0
                pressure[index] = bump_pressure[elapsed]
            temperature[index] = 105.8
        elif include_next_tire and second >= next_start:
            pressure[index] = 0.50
            valve[index] = 75.0
            temperature[index] = 104.0
        else:
            pressure[index] = 0.0
            valve[index] = 0.0
            temperature[index] = 105.8 + 0.18 * (second - (bump_start + 7))

    return pressure * p_scale, valve, temperature, grid


def _manual_result(*, has_unload_bump: bool = True, pressure_scale: float = 1.0) -> CycleSegmentationResult:
    boundaries = [
        (-45.0, 0.0),
        (0.0, 12.0),
        (12.0, 97.0),
        (97.0, 256.0),
        (256.0, 316.0),
        (316.0, 650.0),
        (650.0, 684.0),
        (684.0, 691.0),
        (691.0, 728.0),
    ]
    if not has_unload_bump:
        boundaries[-2] = (677.0, 677.0)
        boundaries[-1] = (677.0, 677.0)
    phases: list[PhaseSegment] = []
    for (code, name, short_code), (start, end) in zip(PHASE_METADATA, boundaries):
        empty = start == end
        phases.append(
            PhaseSegment(
                code=code,
                name=name,
                short_code=short_code,
                start_s=start,
                end_s=end,
                duration_s=end - start,
                press_mean=float("nan") if empty else pressure_scale,
                press_max=float("nan") if empty else pressure_scale,
                press_norm_mean=float("nan") if empty else 1.0,
                press_norm_max=float("nan") if empty else 1.0,
                valve_mean=float("nan") if empty else 0.0,
                valve_max=float("nan") if empty else 0.0,
                temp_start=float("nan") if empty else 100.0,
                temp_end=float("nan") if empty else 101.0,
                temp_mean=float("nan") if empty else 100.5,
            )
        )
    return CycleSegmentationResult(
        p_high=16.6 * pressure_scale,
        p_mid_ratio=11.95 / 16.6,
        v_shape=75.0,
        vacuum_capped_by_stop=False,
        phases=phases,
        has_unload_bump=has_unload_bump,
    )


def _feature_arrays(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pressure = np.zeros(len(grid), dtype=np.float64)
    valve = np.zeros(len(grid), dtype=np.float64)
    temperature = np.full(len(grid), 100.0, dtype=np.float64)
    pressure[(grid >= 0) & (grid < 12)] = np.linspace(0.55, 16.6, int(np.sum((grid >= 0) & (grid < 12))))
    pressure[(grid >= 12) & (grid < 256)] = 16.6
    pressure[(grid >= 256) & (grid < 316)] = np.linspace(16.6, 11.95, int(np.sum((grid >= 256) & (grid < 316))))
    pressure[(grid >= 316) & (grid < 650)] = 11.95
    p4a = (grid >= 650) & (grid < 684)
    pressure[p4a] = np.linspace(16.6, 0.0, int(np.sum(p4a)))
    temperature[(grid >= 12) & (grid < 97)] = np.linspace(105.0, 100.0, int(np.sum((grid >= 12) & (grid < 97))))
    temperature[(grid >= 97) & (grid < 256)] = 101.0
    temperature[(grid >= 256) & (grid < 316)] = np.linspace(104.0, 99.0, int(np.sum((grid >= 256) & (grid < 316))))
    temperature[(grid >= 316) & (grid < 650)] = 100.0
    temperature[(grid >= 650) & (grid < 684)] = np.linspace(103.0, 98.0, int(np.sum(p4a)))
    temperature[grid >= 691] = np.linspace(99.0, 104.0, int(np.sum(grid >= 691)))
    valve[(grid >= -45) & (grid < 0)] = 75.0
    valve[(grid >= 0) & (grid < 12)] = 85.0
    valve[(grid >= 12) & (grid < 256)] = 28.0
    valve[(grid >= 256) & (grid < 316)] = 14.0
    valve[(grid >= 316) & (grid < 650)] = 22.0
    return pressure, valve, temperature


def _rolling_frame(values: Sequence[float], *, workcenters: Sequence[str] | None = None) -> pd.DataFrame:
    n_rows = len(values)
    if workcenters is None:
        workcenters = ["MC-A"] * n_rows
    return pd.DataFrame(
        {
            "meta_workcenter": pd.Series(list(workcenters), dtype="string"),
            "meta_t_cure_start": np.arange(n_rows, dtype=np.float64),
            "meta_cycle_idx": np.arange(n_rows, dtype=np.int32),
            "meta_is_post_downtime": np.zeros(n_rows, dtype=bool),
            "meta_is_post_recording_break": np.zeros(n_rows, dtype=bool),
            "temp_P2A_mean_c": np.asarray(values, dtype=np.float64),
        }
    )


class TestRawIOAndFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
        cls.segmentation_cfg = load_segmentation_config(PROJECT_ROOT / "configs" / "segmentation.yaml")
        cls.feature_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "features.yaml").read_text(encoding="utf-8"))

    def test_timestamp_paths_agree_and_offsets_preserve_instants(self) -> None:
        local = datetime(2026, 12, 1, 8, 9, 10, 123000)
        historian = "12/01/2026 08:09:10:123"
        iso_naive = "2026-12-01T08:09:10.123"
        serial = (local - EXCEL_EPOCH).total_seconds() / 86400.0
        values = [
            parse_excel_timestamp(historian),
            parse_excel_timestamp(iso_naive),
            parse_excel_timestamp(f"{serial:.12f}"),
        ]
        self.assertTrue(all(value is not None for value in values))
        np.testing.assert_allclose(values, np.repeat(values[0], 3), rtol=0.0, atol=1e-6)
        offset = parse_excel_timestamp("2026-12-01T08:09:10.123+08:00")
        utc = parse_excel_timestamp("2026-12-01T00:09:10.123Z")
        self.assertAlmostEqual(float(offset), float(utc), delta=1e-6)

    def test_process_pool_propagates_unexpected_worker_errors(self) -> None:
        entries = [
            SourceEntry("worker-a.xlsx", "digest-a"),
            SourceEntry("worker-b.xlsx", "digest-b"),
        ]
        for worker, exception in (
            (_raise_worker_runtime_error, RuntimeError),
            (_raise_worker_key_error, KeyError),
        ):
            with self.subTest(exception=exception.__name__):
                with patch("capsule_leak_pred.data.raw_io._parse_telemetry_worker", worker):
                    with self.assertRaises(exception):
                        _parse_entries(
                            entries,
                            target_tags=DEFAULT_TARGET_TAGS,
                            good_quality_tokens=("good",),
                            max_workers=2,
                        )

    def test_catalogue_parser_version_invalidation_and_deterministic_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache_root = Path(temporary)
            catalogue_path = cache_root / "catalogue.json"
            catalogue_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "parser_version": "previous-parser",
                        "classifications": {"stale-digest": "timeseries"},
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            self.assertEqual(_read_catalogue(cache_root), {})

            first = _write_catalogue(
                cache_root,
                {"z-digest": "unsupported", "a-digest": "timeseries"},
            )
            first_bytes = catalogue_path.read_bytes()
            second = _write_catalogue(
                cache_root,
                {"a-digest": "timeseries", "z-digest": "unsupported"},
            )
            payload = json.loads(catalogue_path.read_text(encoding="utf-8"))

            self.assertEqual(first, second)
            self.assertEqual(list(payload["classifications"]), ["a-digest", "z-digest"])
            self.assertEqual(payload["parser_version"], PARSER_VERSION)
            self.assertEqual(catalogue_path.read_bytes(), first_bytes)
            self.assertEqual(list(cache_root.glob("catalogue.json.*.tmp")), [])

    def test_timezone_cache_identity_distinguishes_aliases_and_dst_rules(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_dir = root / "raw"
            _write_xlsx(
                raw_dir / "telemetry.xlsx",
                _telemetry_rows("MC-A", "BC-A", datetime(2026, 7, 1, 12, 0, 0)),
            )
            cfg = copy.deepcopy(self.data_cfg)
            cfg["cache_dir"] = str(root / "cache")
            cfg["max_workers"] = 1

            def ingest(plant_timezone: str) -> tuple[dict[str, Any], dict[str, Any]]:
                current_cfg = copy.deepcopy(cfg)
                current_cfg["plant_timezone"] = plant_timezone
                channels, _, audit = load_dataset_inputs(raw_dir, cfg=current_cfg)
                return channels, audit

            mst_channels, mst_audit = ingest("MST")
            phoenix_channels, phoenix_audit = ingest("America/Phoenix")
            denver_channels, denver_audit = ingest("America/Denver")

            self.assertEqual(mst_audit["plant_timezone"], "MST")
            self.assertEqual(phoenix_audit["plant_timezone"], "America/Phoenix")
            self.assertNotEqual(mst_audit["cache_key_sha256"], phoenix_audit["cache_key_sha256"])
            self.assertEqual(
                float(mst_channels["MC-A"][TAG_PRESSURE]["t_sec"].iloc[0]),
                float(phoenix_channels["MC-A"][TAG_PRESSURE]["t_sec"].iloc[0]),
            )
            self.assertNotEqual(
                denver_audit["cache_key_sha256"],
                phoenix_audit["cache_key_sha256"],
            )
            phoenix_time = float(phoenix_channels["MC-A"][TAG_PRESSURE]["t_sec"].iloc[0])
            denver_time = float(denver_channels["MC-A"][TAG_PRESSURE]["t_sec"].iloc[0])
            self.assertEqual(phoenix_time - denver_time, 3600.0)

    def test_legacy_loader_rejects_multiple_workcenters(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary)
            base = datetime(2026, 12, 1, 8, 0, 0)
            _write_xlsx(raw_dir / "first.xlsx", _telemetry_rows("MC-A", "BC-A", base))
            _write_xlsx(
                raw_dir / "second.xlsx",
                _telemetry_rows("MC-B", "BC-B", base + timedelta(hours=1)),
            )
            with self.assertRaisesRegex(ValueError, "single workcenter"):
                load_raw_channels(raw_dir)

    def test_legacy_loader_keeps_top_level_scope_and_channel_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary)
            base = datetime(2026, 12, 1, 8, 0, 0)
            _write_xlsx(raw_dir / "telemetry.xlsx", _telemetry_rows("MC-A", "BC-A", base))
            nested = raw_dir / "nested"
            _write_xlsx(nested / "ignored.xlsx", _telemetry_rows("MC-B", "BC-B", base))
            channels = load_raw_channels(raw_dir)
            self.assertEqual(set(channels), set(DEFAULT_TARGET_TAGS))
            for tag in DEFAULT_TARGET_TAGS:
                self.assertEqual(list(channels[tag].columns), ["t_sec", "val"])
                self.assertEqual(len(channels[tag]), 2)
            self.assertEqual(set(channels[TAG_BARCODE]["val"].astype(str)), {"BC-A"})

    def test_recursive_workbooks_cache_and_worker_parity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_dir = root / "raw"
            base = datetime(2026, 12, 1, 8, 0, 0)
            first = raw_dir / "line_a" / "telemetry_a.xlsx"
            second = raw_dir / "line_b" / "telemetry_b.xlsx"
            _write_xlsx(first, _telemetry_rows("MC-A", "BC-A", base))
            _write_xlsx(second, _telemetry_rows("MC-B", "BC-B", base + timedelta(hours=1)), inline_strings=True)
            (raw_dir / "line_a" / "duplicate.xlsx").parent.mkdir(parents=True, exist_ok=True)
            (raw_dir / "line_a" / "duplicate.xlsx").write_bytes(first.read_bytes())
            _write_xlsx(raw_dir / "labels.xlsx", _label_rows())
            corrupt = raw_dir / "bad.xlsx"
            corrupt.parent.mkdir(parents=True, exist_ok=True)
            corrupt.write_bytes(b"invalid archive")
            _write_xlsx(raw_dir / "unsupported.xlsx", [["Unknown", "Data"], ["opaque", "value"]])

            cfg = copy.deepcopy(self.data_cfg)
            cfg["cache_dir"] = str(root / "cache")
            cfg["recursive"] = True
            cfg["max_workers"] = 2
            cold_channels, cold_labels, cold_audit = load_dataset_inputs(raw_dir, cfg=cfg, force_rebuild_cache=True)
            warm_channels, warm_labels, warm_audit = load_dataset_inputs(raw_dir, cfg=cfg)

            self.assertEqual(set(cold_channels), {"MC-A", "MC-B"})
            self.assertEqual(list(cold_labels.columns), ["meta_workcenter", "meta_barcode", "fc60_class", "fc60_grade", "target_leak"])
            self.assertEqual(str(cold_labels["target_leak"].dtype), "int8")
            self.assertTrue(all(str(cold_labels[name].dtype) == "string" for name in cold_labels.columns[:-1]))
            self.assertFalse(cold_audit["cache_hit"])
            self.assertTrue(warm_audit["cache_hit"])
            self.assertEqual(cold_audit["source_workbooks_discovered"], 6)
            self.assertEqual(cold_audit["unique_workbook_contents"], 5)
            self.assertEqual(cold_audit["duplicate_workbook_contents"], 1)
            self.assertEqual(cold_audit["workbook_classification_counts"], {
                "timeseries": 2, "fc60_labels": 1, "corrupt": 1, "unsupported": 1
            })
            self.assertEqual(cold_audit["telemetry_workbooks_parsed"], 2)
            self.assertEqual(cold_audit["workcenter_count"], 2)
            self.assertEqual(cold_audit["fc60_rows"], 2)
            for workcenter in cold_channels:
                for tag in DEFAULT_TARGET_TAGS:
                    pd.testing.assert_frame_equal(cold_channels[workcenter][tag], warm_channels[workcenter][tag], check_dtype=True)
                    self.assertEqual(str(cold_channels[workcenter][tag]["t_sec"].dtype), "float64")
                    if tag == TAG_BARCODE:
                        self.assertEqual(str(cold_channels[workcenter][tag]["val"].dtype), "string")
                    else:
                        self.assertEqual(str(cold_channels[workcenter][tag]["val"].dtype), "float64")
            pd.testing.assert_frame_equal(cold_labels, warm_labels, check_dtype=True)

            changed_labels = [
                ["Cav.", "BC", "Cls.", "Grd."],
                ["MC-A", "BC-A", "X/", "A"],
                ["MC-B", "BC-B", "X/", "B"],
            ]
            _write_xlsx(raw_dir / "labels.xlsx", changed_labels)
            label_refresh_channels, refreshed_labels, label_refresh_audit = load_dataset_inputs(raw_dir, cfg=cfg)
            self.assertTrue(label_refresh_audit["cache_hit"])
            self.assertEqual(label_refresh_audit["telemetry_workbooks_parsed"], 0)
            self.assertEqual(refreshed_labels.loc[refreshed_labels["meta_workcenter"] == "MC-A", "target_leak"].iloc[0], 1)
            self.assertEqual(label_refresh_audit["cache_generation_id"], warm_audit["cache_generation_id"])
            pd.testing.assert_frame_equal(
                cold_channels["MC-A"][TAG_PRESSURE],
                label_refresh_channels["MC-A"][TAG_PRESSURE],
                check_dtype=True,
            )

            manifest_path = Path(cfg["cache_dir"]) / label_refresh_audit["cache_generation_id"] / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["complete"] = False
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            incomplete_audit = load_dataset_inputs(raw_dir, cfg=cfg)[2]
            self.assertFalse(incomplete_audit["cache_hit"])
            self.assertNotEqual(incomplete_audit["cache_generation_id"], label_refresh_audit["cache_generation_id"])

            changed_rows = _telemetry_rows("MC-A", "BC-A", base)
            changed_rows[1][4] = "9.0"
            _write_xlsx(first, changed_rows)
            _write_xlsx(raw_dir / "line_a" / "duplicate.xlsx", changed_rows)
            changed_channels, _, content_audit = load_dataset_inputs(raw_dir, cfg=cfg)
            self.assertFalse(content_audit["cache_hit"])
            self.assertNotEqual(content_audit["cache_key_sha256"], incomplete_audit["cache_key_sha256"])
            self.assertEqual(float(changed_channels["MC-A"][TAG_PRESSURE]["val"].iloc[0]), 9.0)

            changed_cfg = copy.deepcopy(cfg)
            changed_cfg["good_quality_tokens"] = list(changed_cfg["good_quality_tokens"]) + ["accepted"]
            config_audit = load_dataset_inputs(raw_dir, cfg=changed_cfg)[2]
            self.assertFalse(config_audit["cache_hit"])
            self.assertNotEqual(config_audit["cache_key_sha256"], content_audit["cache_key_sha256"])
            
    def test_detection_rejects_blackouts_and_long_pulses_but_preserves_raw_neighbors(self) -> None:
        cfg = copy.deepcopy(self.segmentation_cfg)
        cfg["cycle_detection"]["barcode_pattern"] = r"BC-[A-Z]+"
        cfg["cycle_detection"]["max_recording_gap_in_pulse_sec"] = 120.0
        cfg["cycle_detection"]["max_pulse_duration_sec"] = 1800.0
        pulses = [(100, 400), (600, 1000), (1200, 1500), (1700, 2000), (2200, 4000), (4200, 6001), (6200, 6500)]
        times = np.arange(0.0, 6801.0, 1.0)
        keep = ~(((times > 200.0) & (times < 320.0)) | ((times > 1299.0) & (times < 1420.0)))
        times = times[keep]
        pressure = np.zeros(len(times), dtype=np.float64)
        for start, end in pulses:
            pressure[(times >= start) & (times < end)] = 10.0
        barcode_times = np.asarray([start - 10.0 for start, _ in pulses], dtype=np.float64)
        barcode_values = pd.Series(["BC-A", "BC-B", "BC-C", "BC-D", "BC-E", "BC-F", "BC-G"], dtype="string")
        channels = {
            TAG_PRESSURE: pd.DataFrame({"t_sec": times, "val": pressure}),
            TAG_BARCODE: pd.DataFrame({"t_sec": barcode_times, "val": barcode_values}),
        }
        diagnostics: dict[str, int] = {}
        cycles = detect_complete_cycles(channels, cfg, diagnostics=diagnostics)
        by_barcode = {cycle.barcode: cycle for cycle in cycles}
        self.assertEqual(diagnostics["accepted_pulses"], 5)
        self.assertEqual(diagnostics["rejected_recording_gap"], 1)
        self.assertEqual(diagnostics["rejected_long_duration"], 1)
        self.assertEqual(diagnostics["rejected_unique"], 2)
        self.assertEqual(diagnostics["preserved_pre_break_neighbors"], 1)
        self.assertIn("BC-A", by_barcode)
        self.assertNotIn("BC-C", by_barcode)
        self.assertNotIn("BC-F", by_barcode)
        self.assertEqual(by_barcode["BC-B"].next_gap_sec, 200.0)
        self.assertTrue(by_barcode["BC-B"].has_next_tire)
        self.assertTrue(by_barcode["BC-D"].is_post_recording_break)
        self.assertTrue(by_barcode["BC-D"].is_post_downtime)
        self.assertEqual(by_barcode["BC-E"].cycle_duration_sec, 1800.0)

    def test_no_bump_stop_retains_cycle_with_empty_late_markers(self) -> None:
        p, v, temp, grid = _synthetic_cycle(self.segmentation_cfg, with_bump=False)
        result = segment_cycle_phases(p, v, temp, grid, 655.0, False, self.segmentation_cfg)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertFalse(result.has_unload_bump)
        phases = result.phase_map()
        p4a = phases["P4A_Exhaust"]
        self.assertGreater(p4a.duration_s, 0.0)
        p4a_cfg = self.segmentation_cfg["phases"]["p4a_exhaust"]
        search = (
            (grid >= p4a.start_s + float(p4a_cfg["min_offset_from_exh_sec"]))
            & (grid <= p4a.start_s + float(p4a_cfg["max_offset_from_exh_sec"]))
            & (p / result.p_high <= float(p4a_cfg["zero_floor_ratio"]))
        )
        zero_s = float(grid[np.flatnonzero(search)[0]])
        expected_end = zero_s + float(p4a_cfg["no_unload_bump_post_zero_settle_sec"])
        self.assertAlmostEqual(p4a.end_s, expected_end, delta=0.1)
        self.assertEqual(phases["Bump_Unload"].duration_s, 0.0)
        self.assertEqual(phases["P4B_Vacuum"].duration_s, 0.0)
        self.assertFalse(result.vacuum_capped_by_stop)
        for phase_code in ("Bump_Unload", "P4B_Vacuum"):
            phase = phases[phase_code]
            for name in (
                "press_mean", "press_max", "press_norm_mean", "press_norm_max",
                "valve_mean", "valve_max", "temp_start", "temp_end", "temp_mean",
            ):
                self.assertTrue(math.isnan(getattr(phase, name)))

        features = extract_phase_features(
            p, v, temp, grid, result, cfg=self.feature_cfg,
            zero_floor_ratio=float(self.segmentation_cfg["phases"]["p4a_exhaust"]["zero_floor_ratio"]),
        )
        absent = [
            name for name in phase_feature_columns()
            if name.startswith(("temp_B_", "valve_B_", "pressure_B_", "temp_P4B_", "valve_P4B_", "pressure_P4B_"))
            and name not in {"temp_P4B_early_rise_c", "temp_P4B_early_rise_slope_c_per_s"}
        ]
        self.assertEqual(len(absent), 52)
        self.assertTrue(all(math.isnan(float(features[name])) for name in absent))
        self.assertTrue(math.isnan(float(features["temp_P4B_early_rise_c"])))
        self.assertTrue(math.isnan(float(features["temp_P4B_early_rise_slope_c_per_s"])))
        self.assertTrue(math.isnan(float(features["temp_release_range_c"])))

    def test_zoh_and_segmentation_handle_channel_specific_leading_gaps(self) -> None:
        values = zoh_resample_single(
            0.0,
            np.asarray([2.0, 4.0], dtype=np.float64),
            np.asarray([20.0, 40.0], dtype=np.float64),
            np.asarray([-1, 0, 1, 2, 3, 4, 5], dtype=np.int32),
        )
        np.testing.assert_allclose(
            values,
            np.asarray([np.nan, np.nan, np.nan, 20.0, 20.0, 40.0, np.nan]),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

        pressure, valve, temperature, grid = _synthetic_cycle(self.segmentation_cfg, with_bump=True)
        pressure[grid < -30] = np.nan
        valve[grid < -25] = np.nan
        temperature[grid < -20] = np.nan
        result = segment_cycle_phases(
            pressure,
            valve,
            temperature,
            grid,
            655.0,
            False,
            self.segmentation_cfg,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.phase_map()["P0_Shaping"].start_s, -25.0)

        insufficient_reference = pressure.copy()
        insufficient_reference[(grid >= 0) & (grid < 262)] = np.nan
        self.assertIsNone(
            segment_cycle_phases(
                insufficient_reference,
                valve,
                temperature,
                grid,
                655.0,
                False,
                self.segmentation_cfg,
            )
        )

    def test_fractional_phase_bounds_preserve_half_open_and_empty_slices(self) -> None:
        grid = np.arange(5, dtype=np.int32)
        pressure = grid.astype(np.float64) + 10.0
        valve = grid.astype(np.float64) + 20.0
        temperature = grid.astype(np.float64) + 30.0

        fractional = _phase_rows(pressure, valve, temperature, grid, 1.2, 4.0)
        np.testing.assert_array_equal(fractional[:, 0], np.asarray([2.0, 3.0]))
        empty = _phase_rows(pressure, valve, temperature, grid, 1.1, 1.9)
        self.assertEqual(empty.shape, (0, 4))

    def test_valid_valve_lift_keeps_normal_unload_phases(self) -> None:
        p, v, temp, grid = _synthetic_cycle(self.segmentation_cfg, with_bump=True)
        result = segment_cycle_phases(p, v, temp, grid, 655.0, False, self.segmentation_cfg)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.has_unload_bump)
        phases = result.phase_map()
        self.assertGreater(phases["Bump_Unload"].duration_s, 0.0)
        self.assertGreater(phases["P4B_Vacuum"].duration_s, 0.0)

    def test_unload_transition_accepts_ramps_and_rejects_already_open_valve(self) -> None:
        pressure, valve, temperature, grid = _synthetic_cycle(self.segmentation_cfg, with_bump=True)
        gradual_valve = valve.copy()
        gradual_valve[grid == 684] = 1.0
        gradual_valve[grid == 685] = 2.0
        gradual_valve[grid == 686] = 3.0
        gradual = segment_cycle_phases(
            pressure,
            gradual_valve,
            temperature,
            grid,
            655.0,
            False,
            self.segmentation_cfg,
        )
        self.assertIsNotNone(gradual)
        assert gradual is not None
        self.assertTrue(gradual.has_unload_bump)
        self.assertEqual(gradual.phase_map()["P4A_Exhaust"].end_s, 686.0)

        already_open_valve = valve.copy()
        already_open_valve[(grid > 650) & (grid < 687)] = 30.0
        already_open = segment_cycle_phases(
            pressure,
            already_open_valve,
            temperature,
            grid,
            655.0,
            True,
            self.segmentation_cfg,
        )
        self.assertIsNone(already_open)

        stopped_pressure, stopped_valve, stopped_temperature, stopped_grid = _synthetic_cycle(
            self.segmentation_cfg,
            with_bump=False,
        )
        stopped = segment_cycle_phases(
            stopped_pressure,
            stopped_valve,
            stopped_temperature,
            stopped_grid,
            655.0,
            False,
            self.segmentation_cfg,
        )
        self.assertIsNotNone(stopped)
        assert stopped is not None
        self.assertFalse(stopped.has_unload_bump)

    def test_phase_temperature_reference_does_not_look_ahead(self) -> None:
        grid = np.arange(-90, 806, dtype=np.int32)
        pressure, valve, temperature = _feature_arrays(grid)
        result = _manual_result()
        baseline = extract_phase_features(
            pressure, valve, temperature, grid, result, cfg=self.feature_cfg, zero_floor_ratio=0.01
        )
        changed_pressure = pressure.copy()
        changed_valve = valve.copy()
        changed_temperature = temperature.copy()
        changed_pressure[grid >= 650] += 50.0
        changed_valve[grid >= 650] += 20.0
        changed_temperature[grid >= 650] += 500.0
        after = extract_phase_features(
            changed_pressure,
            changed_valve,
            changed_temperature,
            grid,
            result,
            cfg=self.feature_cfg,
            zero_floor_ratio=0.01,
        )
        prefix_phases = ("P0", "P1", "P2A", "P2B", "P3A", "P3B")
        prefix_specials = {
            "temp_P2A_drop_c", "temp_P2A_rebound_c",
            "temp_steady_mean_c", "temp_steady_peak_c", "temp_steady_std_c",
            "valve_steady_std_pct", "valve_steady_stable_lt_2_pct",
            "pressure_steady_std_bar",
            "cross_steady_temp_pressure_corr", "cross_steady_temp_pressure_corr_defined",
            "cross_steady_temp_valve_corr", "cross_steady_temp_valve_corr_defined",
            "cross_steady_valve_to_pressure_std_ratio",
            "cross_steady_valve_to_pressure_std_ratio_defined",
        }
        prefix_columns = [
            name for name in phase_feature_columns()
            if (
                name.startswith(("temp_", "valve_", "pressure_"))
                and any(f"_{phase}_" in name for phase in prefix_phases)
            )
            or name in prefix_specials
        ]
        np.testing.assert_allclose(
            [baseline[name] for name in prefix_columns],
            [after[name] for name in prefix_columns],
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
        self.assertEqual(
            baseline["temp_P3B_rel_to_prior_min_mean_c"],
            after["temp_P3B_rel_to_prior_min_mean_c"],
        )
        self.assertNotEqual(baseline["temp_P4B_mean_c"], after["temp_P4B_mean_c"])

    def test_relative_pressure_decay_is_invariant_to_uniform_scale(self) -> None:
        grid = np.arange(-90, 806, dtype=np.int32)
        pressure, valve, temperature = _feature_arrays(grid)
        base_result = _manual_result()
        base = extract_phase_features(
            pressure, valve, temperature, grid, base_result, cfg=self.feature_cfg, zero_floor_ratio=0.01
        )
        factor = 7.0
        scaled = extract_phase_features(
            pressure * factor,
            valve,
            temperature,
            grid,
            _manual_result(pressure_scale=factor),
            cfg=self.feature_cfg,
            zero_floor_ratio=0.01,
        )
        self.assertEqual(base["pressure_P4A_decay_to_zero_floor_s"], scaled["pressure_P4A_decay_to_zero_floor_s"])
        self.assertEqual(base["pressure_P4A_decay_to_zero_floor_observed"], scaled["pressure_P4A_decay_to_zero_floor_observed"])

    def test_rolling_window_local_mad_matches_reference_for_all_windows(self) -> None:
        values = [1.0, 2.0, 3.0, 100.0, 101.0, 4.0]
        output = add_rolling_features(_rolling_frame(values), cfg=self.feature_cfg)
        for window in (5, 10, 20):
            column = f"temp_P2A_mean_c__robust_z_k{window}"
            delta_column = f"temp_P2A_mean_c__delta_k{window}"
            historical = np.asarray(values[max(0, len(values) - 1 - window) : len(values) - 1], dtype=np.float64)
            median = float(np.median(historical))
            mad = float(np.median(np.abs(historical - median)))
            floor = float(self.feature_cfg["rolling"]["mad_floor_by_group"]["temperature_levels"])
            expected = (values[-1] - median) / max(1.4826 * mad, floor)
            self.assertAlmostEqual(float(output.loc[len(values) - 1, column]), expected, places=12)
            self.assertAlmostEqual(float(output.loc[len(values) - 1, delta_column]), values[-1] - median, places=12)
        self.assertAlmostEqual(
            float(output.loc[5, "temp_P2A_mean_c__robust_z_k5"]),
            1.0 / 2.9652,
            places=12,
        )

    def test_rolling_cold_start_reset_zero_mad_and_machine_isolation(self) -> None:
        values = [2.0] * 9 + [3.0]
        frame = _rolling_frame(values)
        frame.loc[5, "meta_is_post_downtime"] = True
        frame.loc[9, "meta_is_post_recording_break"] = True
        reset_output = add_rolling_features(frame, cfg=self.feature_cfg)
        z5 = reset_output["temp_P2A_mean_c__robust_z_k5"]
        self.assertTrue(z5.iloc[:3].isna().all())
        self.assertTrue(np.isfinite(z5.iloc[3]))
        self.assertTrue(z5.iloc[5:8].isna().all())
        self.assertTrue(np.isfinite(z5.iloc[8]))
        self.assertTrue(z5.iloc[9:].isna().all())
        self.assertFalse(np.isinf(reset_output.filter(like="__robust_z_").to_numpy(dtype=np.float64)).any())

        interleaved = _rolling_frame(
            [1.0, 100.0, 2.0, 200.0, 3.0, 300.0, 4.0, 400.0],
            workcenters=["MC-A", "MC-B"] * 4,
        )
        isolated = add_rolling_features(interleaved, cfg=self.feature_cfg)
        a_score = float(isolated.loc[6, "temp_P2A_mean_c__robust_z_k5"])
        b_score = float(isolated.loc[7, "temp_P2A_mean_c__robust_z_k5"])
        self.assertAlmostEqual(a_score, 2.0 / 1.4826, places=12)
        self.assertAlmostEqual(b_score, 200.0 / 148.26, places=12)

    def test_rolling_strict_schema_rejects_partial_canonical_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing canonical base features"):
            add_rolling_features(
                _rolling_frame([1.0]),
                cfg=self.feature_cfg,
                strict_schema=True,
            )

    def test_fc60_join_is_one_to_one_and_label_changes_do_not_touch_predictors(self) -> None:
        base_columns = feature_columns()
        rolling_columns = rolling_column_names(self.feature_cfg)
        self.assertEqual(len(base_columns), 263)
        self.assertEqual(len(rolling_columns), 759)
        predictor_columns = base_columns + rolling_columns
        frame = pd.DataFrame(
            {
                "meta_workcenter": pd.Series(["MC-A", "MC-B"], dtype="string"),
                "meta_barcode": pd.Series(["BC-SHARED", "BC-SHARED"], dtype="string"),
                **{name: np.asarray([index + 0.25, index + 1.25], dtype=np.float64) for index, name in enumerate(predictor_columns)},
            }
        )
        labels = pd.DataFrame(
            {
                "meta_workcenter": pd.Series(["MC-A", "MC-B"], dtype="string"),
                "meta_barcode": pd.Series(["BC-SHARED", "BC-SHARED"], dtype="string"),
                "fc60_class": pd.Series(["X/", "O/"], dtype="string"),
                "fc60_grade": pd.Series(["A", "B"], dtype="string"),
                "target_leak": pd.Series([1, 0], dtype="int8"),
            }
        )
        joined = join_fc60_labels(frame, labels, cfg=self.feature_cfg)
        reversed_labels = labels.iloc[::-1].reset_index(drop=True)
        relabeled = join_fc60_labels(frame, reversed_labels, cfg=self.feature_cfg)
        self.assertEqual(joined["target_leak"].tolist(), [1, 0])
        pd.testing.assert_frame_equal(joined[predictor_columns], relabeled[predictor_columns], check_dtype=True)
        self.assertEqual(joined["meta_barcode"].tolist(), ["BC-SHARED", "BC-SHARED"])
        self.assertEqual(joined["meta_qc_class"].tolist(), ["X/", "O/"])

        duplicate_frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            join_fc60_labels(duplicate_frame, labels, cfg=self.feature_cfg)
        duplicate_labels = pd.concat([labels, labels.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            join_fc60_labels(frame, duplicate_labels, cfg=self.feature_cfg)

    def test_supervised_selector_filters_all_qc_classes_to_ordered_predictors(self) -> None:
        base_predictors = feature_columns()
        rolling_predictors = rolling_column_names(self.feature_cfg)
        predictor_columns = base_predictors + rolling_predictors
        self.assertEqual(len(predictor_columns), 1022)

        schema_columns = [
            {"name": name, "group": "phase_sensor"}
            for name in base_predictors
        ]
        schema_columns.extend(
            {
                "name": name,
                "group": "rolling_robust_z" if "__robust_z_k" in name else "rolling_delta",
            }
            for name in rolling_predictors
        )
        schema_columns.extend(
            [
                {"name": "meta_workcenter", "group": "metadata"},
                {"name": "meta_barcode", "group": "metadata"},
                {"name": "meta_qc_class", "group": "metadata"},
                {"name": "target_leak", "group": "target"},
            ]
        )
        original_index = pd.Index([11, 17, 23, 31, 47], name="cycle")
        frame = pd.DataFrame(
            {
                **{
                    name: np.arange(5, dtype=np.float64) + index
                    for index, name in enumerate(predictor_columns)
                },
                "meta_workcenter": pd.Series(["MC-A"] * 5, index=original_index, dtype="string"),
                "meta_barcode": pd.Series(
                    [f"BC-{index}" for index in range(5)],
                    index=original_index,
                    dtype="string",
                ),
                "meta_qc_class": pd.Series(
                    ["X/", "O/", "S/", "R/", "UNMATCHED_NORMAL"],
                    index=original_index,
                    dtype="string",
                ),
                "target_leak": pd.Series([1, 0, -1, -1, 0], index=original_index, dtype="int8"),
            },
            index=original_index,
        )
        schema = {"columns": schema_columns, "column_groups": {"predictors": 1022}}

        predictors, target = select_supervised_dataset(frame, schema)

        self.assertEqual(list(predictors.columns), predictor_columns)
        self.assertEqual(predictors.shape, (3, 1022))
        self.assertEqual(list(predictors.index), [11, 17, 47])
        self.assertEqual(list(target.index), [11, 17, 47])
        self.assertEqual(target.tolist(), [1, 0, 0])
        self.assertEqual(target.dtype, np.dtype("int8"))
        self.assertTrue(all(dtype == np.dtype("float64") for dtype in predictors.dtypes))
        self.assertFalse(any(name.startswith("meta_") or name == "target_leak" for name in predictors.columns))

    def test_assembled_table_and_schema_match_approved_breakdown(self) -> None:
        cfg = copy.deepcopy(self.segmentation_cfg)
        cfg["cycle_detection"]["barcode_pattern"] = r"BC-[A-Z]+"
        p, v, temp, grid = _synthetic_cycle(cfg, with_bump=True)
        anchor = 1_000_000.0
        actual_times = anchor + grid.astype(np.float64)
        channels = {
            "MC-A": {
                TAG_PRESSURE: pd.DataFrame({"t_sec": actual_times, "val": p.astype(np.float64)}),
                TAG_VALVE: pd.DataFrame({"t_sec": actual_times, "val": v.astype(np.float64)}),
                TAG_TEMP: pd.DataFrame({"t_sec": actual_times, "val": temp.astype(np.float64)}),
                TAG_BARCODE: pd.DataFrame(
                    {"t_sec": np.asarray([anchor - 5.0]), "val": pd.Series(["BC-A"], dtype="string")}
                ),
            }
        }
        labels = pd.DataFrame(
            {
                "meta_workcenter": pd.Series(["MC-A"], dtype="string"),
                "meta_barcode": pd.Series(["BC-A"], dtype="string"),
                "fc60_class": pd.Series(["X/"], dtype="string"),
                "fc60_grade": pd.Series(["A"], dtype="string"),
                "target_leak": pd.Series([1], dtype="int8"),
            }
        )
        table, schema, audit = assemble_feature_table(
            channels,
            labels,
            segmentation_cfg=cfg,
            feature_cfg=self.feature_cfg,
            ingestion_audit={},
        )
        self.assertEqual(table.shape, (1, 1043))
        self.assertEqual(len(feature_columns()), 263)
        self.assertEqual(len(continuous_feature_columns()), 237)
        self.assertEqual(len(rolling_column_names(self.feature_cfg)), 759)
        expected_delta_features = [
            "temp_P2A_mean_c", "temp_P2A_rebound_c", "temp_P2B_mean_c",
            "temp_P3A_mean_abs_step_c", "temp_P3B_mean_c", "temp_P3B_mean_abs_step_c",
            "temp_steady_mean_c", "temp_P4A_rise_c", "temp_P4A_peak_c", "temp_B_min_c",
            "temp_P4B_mean_c", "temp_P4B_early_rise_c", "valve_steady_std_pct",
            "pressure_steady_std_bar", "pressure_P4A_decay_to_zero_floor_s",
            "cross_steady_valve_to_pressure_std_ratio",
        ]
        self.assertEqual(self.feature_cfg["rolling"]["delta_features"], expected_delta_features)
        self.assertEqual(
            self.feature_cfg["rolling"]["mad_floor_by_group"],
            {
                "temperature_levels": 0.03,
                "temperature_mean_abs_steps": 0.0001,
                "temperature_slopes": 0.0001,
                "valve_levels_and_std": 0.02,
                "valve_rates": 0.002,
                "pressure_levels_and_std": 0.0005,
                "pressure_rates_and_trends": 0.00001,
                "correlations": 0.001,
                "durations_and_peak_times": 1.0,
                "mechanical_ratio": 0.1,
            },
        )
        expected_rolling = [
            f"{name}__robust_z_k{window}"
            for name in continuous_feature_columns()
            for window in (5, 10, 20)
        ] + [
            f"{name}__delta_k{window}"
            for name in expected_delta_features
            for window in (5, 10, 20)
        ]
        self.assertEqual(rolling_column_names(self.feature_cfg), expected_rolling)
        self.assertEqual(table["target_leak"].dtype, np.dtype("int8"))
        self.assertEqual(table["meta_cycles_in_run"].dtype, np.dtype("int32"))
        self.assertEqual(table["target_leak"].iloc[0], 1)
        self.assertEqual(table["meta_qc_class"].iloc[0], "X/")
        self.assertEqual(table["meta_qc_grade"].iloc[0], "A")
        self.assertEqual(table["meta_start_dt"].iloc[0], table["meta_start_dt"].iloc[0].strip())
        self.assertEqual([column["name"] for column in schema["columns"]], list(table.columns))
        self.assertEqual(schema["column_groups"]["phase_sensor"], 263)
        self.assertEqual(schema["column_groups"]["rolling"], 759)
        self.assertEqual(schema["column_groups"]["metadata"], 20)
        self.assertEqual(schema["column_groups"]["target"], 1)
        schema_by_name = {column["name"]: column for column in schema["columns"]}
        for name in (
            "pressure_P4A_decay_to_zero_floor_s",
            "pressure_P4A_decay_to_zero_floor_observed",
        ):
            provenance = schema_by_name[name]["normalization_provenance"]
            self.assertIn("p_high", provenance)
            self.assertIn("[0, max(10, round(0.40", provenance)
            self.assertIn("exclusive on the one-second grid", provenance)
        self.assertEqual(schema_by_name["meta_t_cure_start"]["availability"], "post_pulse")
        self.assertEqual(schema_by_name["meta_start_dt"]["availability"], "post_pulse")
        qc_class = schema_by_name["meta_qc_class"]
        self.assertEqual(qc_class["availability"], "label_only")
        self.assertEqual(
            qc_class["allowed_values"],
            ["X/", "O/", "S/", "R/", "UNMATCHED_NORMAL"],
        )

        phase_codes = [short_code for _, _, short_code in PHASE_METADATA]
        for phase_index, phase in enumerate(phase_codes):
            base_name = f"temp_{phase}_rel_to_prior_min_mean_c"
            base_schema = schema_by_name[base_name]
            expected_sources = phase_codes[: phase_index + 1]
            expected_availability = (
                "post_cycle" if phase in {"P4A", "B", "P4B"} else f"post_pulse_for_phase_{phase}"
            )
            self.assertEqual(base_schema["source_phases"], expected_sources)
            self.assertEqual(base_schema["availability"], expected_availability)
            derivatives = [
                column for column in schema["columns"] if column.get("base_feature") == base_name
            ]
            self.assertEqual(
                {column["name"] for column in derivatives},
                {f"{base_name}__robust_z_k{window}" for window in (5, 10, 20)},
            )
            for derivative in derivatives:
                self.assertEqual(derivative["source_phases"], expected_sources)
                self.assertEqual(derivative["availability"], expected_availability)
                self.assertTrue(
                    derivative["missingness_semantics"].startswith(
                        f"Inherits base semantics: {base_schema['missingness_semantics']} "
                    )
                )

        self.assertEqual(schema_by_name["temp_release_range_c"]["source_phases"], ["P4A", "P4B"])
        self.assertEqual(
            schema_by_name["temp_release_range_c"]["missingness_semantics"],
            "NaN when no unload bump is observed or no finite P4A/P4B temperatures exist; "
            "otherwise range over available finite P4A and P4B temperatures.",
        )
        self.assertEqual(
            schema_by_name["temp_P4B_early_rise_slope_c_per_s"]["missingness_semantics"],
            "NaN unless the early P4B window has at least two finite temperatures at distinct "
            "times and the phase is available.",
        )
        self.assertEqual(
            schema_by_name["cross_steady_valve_to_pressure_std_ratio"]["missingness_semantics"],
            "NaN when either standard deviation is missing or pressure standard deviation is not positive.",
        )
        self.assertEqual(
            schema_by_name["cross_steady_valve_to_pressure_std_ratio_defined"]["missingness_semantics"],
            "Zero when either standard deviation is missing or pressure standard deviation is not positive.",
        )
        self.assertIn(
            "finite right-censored lower bound",
            schema_by_name["pressure_P4A_decay_to_zero_s"]["missingness_semantics"],
        )
        self.assertIn(
            "finite right-censored lower bound",
            schema_by_name["pressure_P4A_decay_to_zero_floor_s"]["missingness_semantics"],
        )
        for name in feature_columns():
            if name.endswith(("_defined", "_observed")):
                self.assertEqual(schema_by_name[name]["unit"], "0/1")
                self.assertIn("Zero", schema_by_name[name]["missingness_semantics"])
        self.assertEqual(
            audit["missingness_by_column"],
            {name: int(table[name].isna().sum()) for name in table.columns},
        )
        predictors = [name for name in table.columns if name not in {
            "meta_workcenter", "meta_barcode", "meta_cycle_idx", "meta_t_cure_start", "meta_t_cure_end",
            "meta_cycle_duration_sec", "meta_prev_gap_sec", "meta_next_gap_sec", "meta_is_post_downtime",
            "meta_is_post_recording_break", "meta_has_next_tire", "meta_has_unload_bump",
            "meta_vacuum_capped_by_stop", "meta_p_high", "meta_p_mid_ratio", "meta_v_shape",
            "meta_start_dt", "meta_cycles_in_run", "meta_qc_class", "meta_qc_grade", "target_leak",
        }]
        self.assertEqual(len(predictors), 1022)
        self.assertEqual(audit["feature_counts"]["predictors"], 1022)
        self.assertEqual(len(set(predictors)), 1022)
        self.assertFalse(np.isinf(table[predictors].to_numpy(dtype=np.float64, na_value=np.nan)).any())
        self.assertEqual(table[["meta_workcenter", "meta_barcode"]].drop_duplicates().shape[0], 1)

        relabeled = labels.copy()
        relabeled["fc60_class"] = pd.Series(["O/"], dtype="string")
        relabeled["target_leak"] = pd.Series([0], dtype="int8")
        relabeled_table, _, _ = assemble_feature_table(
            channels,
            relabeled,
            segmentation_cfg=cfg,
            feature_cfg=self.feature_cfg,
            ingestion_audit={},
        )
        pd.testing.assert_frame_equal(table[predictors], relabeled_table[predictors], check_dtype=True)


if __name__ == "__main__":
    unittest.main()
