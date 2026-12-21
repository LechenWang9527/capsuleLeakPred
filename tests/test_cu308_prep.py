"""Unit tests for CU308 isolation, checksum verification, and interim standardization."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import zipfile
from xml.sax.saxutils import escape

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capsule_leak_pred.data.cu308_prep import prepare_cu308_interim  # noqa: E402
from capsule_leak_pred.data.raw_io import TAG_PRESSURE_SETPOINT, _discover_workbooks  # noqa: E402


def _write_xlsx(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet_rows = []
    for r_idx, row in enumerate(rows, start=1):
        cells = []
        for c_idx, val in enumerate(row):
            col = chr(ord("A") + c_idx)
            ref = f"{col}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                text = escape(str(val))
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
        sheet_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _synthetic_cu308_rows(base: datetime, barcode: str, dur_s: int = 360) -> list[list[object]]:
    rows: list[list[object]] = [["Workcenter", "Tag", "TimeStamp", "QualityState", "Value"]]
    pre_ts = (base - timedelta(seconds=60)).strftime("%m/%d/%Y %H:%M:%S:000")
    rows.append(["CU308", "CU308_CU_CU_PressureInBladder_Setpoint", pre_ts, "Good", 0.0])
    rows.append(["CU308", "CU308_CU_INF_Barcode_Actual", base.strftime("%m/%d/%Y %H:%M:%S:000"), "Good", barcode])
    for s in range(0, dur_s + 20, 5):
        ts = (base + timedelta(seconds=s)).strftime("%m/%d/%Y %H:%M:%S:000")
        sp = 16.5 if s <= dur_s - 60 else (12.1 if s < dur_s else 0.0)
        rows.append(["CU308", "CU308_CU_CU_PressureInBladder_Setpoint", ts, "Good", sp])
        rows.append(["CU308", "CU308_CU_CU_PercentageControlValveOpenPressureInBladder_Actual", ts, "Good", 12.0])
        rows.append(["CU308", "CU308_CU_INF_TemperatureLeakyBladder_Actual", ts, "Good", 62.0])
    tail_ts = (base + timedelta(seconds=dur_s + 100)).strftime("%m/%d/%Y %H:%M:%S:000")
    rows.append(["CU308", "CU308_CU_CU_PressureInBladder_Setpoint", tail_ts, "Good", 0.0])
    return rows


class CU308PrepTests(unittest.TestCase):
    def test_exclude_subdirs_isolates_cu308_from_cu412_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_xlsx(root / "cu412_a.xlsx", [["a"]])
            _write_xlsx(root / "batch_20261210" / "cu412_b.xlsx", [["b"]])
            _write_xlsx(root / "CU308" / "cu308_a.xlsx", [["c"]])

            included, _ = _discover_workbooks(root, 65536, recursive=True, exclude_subdirs=("CU308",))
            names = {Path(item.path).name for item in included}
            self.assertEqual(names, {"cu412_a.xlsx", "cu412_b.xlsx"})

    def test_prepare_cu308_standardizes_parquet_and_tracks_missing_actual_pressure(self) -> None:
        base_cfg = yaml.safe_load((ROOT / "configs/data_cu308.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir(parents=True, exist_ok=True)
            (root / "configs/segmentation.yaml").write_text(
                (ROOT / "configs/segmentation.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            labels_cfg = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
            labels_cfg["cache_dir"] = str(root / "data/interim/channels_cache")
            (root / "configs/data.yaml").write_text(yaml.safe_dump(labels_cfg), encoding="utf-8")

            t0 = datetime(2026, 11, 9, 6, 50, 0)
            rows = _synthetic_cu308_rows(t0, "100001") + _synthetic_cu308_rows(
                t0 + timedelta(minutes=12), "100002"
            )[1:]
            wb_path = root / "data/raw/CU308/Hefei_CU308_test.xlsx"
            _write_xlsx(wb_path, rows)
            sha = hashlib.sha256(wb_path.read_bytes()).hexdigest()
            (root / "data/raw/CU308/CHECKSUMS.sha256").write_text(
                f"{sha}  Hefei_CU308_test.xlsx\n", encoding="utf-8"
            )
            _write_xlsx(
                root / "data/raw/batch_20261210/FC60.xlsx",
                [
                    ["BC", "Cls.", "Cav.", "Grd."],
                    ["100001", "X/", "CU308", "UIH87081"],
                    ["100099", "X/", "CU308", "UIH85541"],
                ],
            )

            cfg = copy.deepcopy(base_cfg)
            cfg["max_workers"] = 1
            audit = prepare_cu308_interim(root, cfg=cfg, force_rebuild_cache=True)

            self.assertEqual(audit["workcenter"], "CU308")
            self.assertTrue(audit["checksums"]["all_matched"])
            self.assertEqual(audit["schema_gap"]["missing_required_tags"], ["PressureInBladder_Actual"])
            self.assertEqual(audit["schema_gap"]["cycle_boundary_substitute"], TAG_PRESSURE_SETPOINT)
            self.assertEqual(audit["cycle_detection"]["retained_cycles"], 2)
            self.assertEqual(audit["labels"]["fc60_total_rows"], 2)
            self.assertEqual(audit["labels"]["matched_in_complete_cycles"], 1)

            sp_df = pd.read_parquet(root / "data/interim/cu308/channels/PressureInBladder_Setpoint.parquet")
            self.assertEqual(list(sp_df.columns), ["t_sec", "dt_local", "val"])
            self.assertFalse((root / "data/interim/cu308/channels/PressureInBladder_Actual.parquet").exists())
            idx_df = pd.read_parquet(root / "data/interim/cu308/cu308_cycle_index.parquet")
            self.assertEqual(int(idx_df["target_leak"].sum()), 1)
            audit_text = (root / "data/interim/cu308/cu308_inventory_audit.json").read_text(encoding="utf-8")
            self.assertNotIn("100001", audit_text)

            (root / "data/raw/CU308/CHECKSUMS.sha256").write_text("0" * 64 + "  Hefei_CU308_test.xlsx\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_cu308_interim(root, cfg=cfg)


if __name__ == "__main__":
    unittest.main()
