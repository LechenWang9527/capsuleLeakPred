"""Read-only Historian workbook ingestion and content-addressed channel caching."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import posixpath
import re
import uuid
import zlib
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from xml.parsers import expat
from zoneinfo import ZoneInfo

import pandas as pd

LOGGER = logging.getLogger(__name__)

TAG_PRESSURE = "PressureInBladder_Actual"
TAG_PRESSURE_SETPOINT = "PressureInBladder_Setpoint"
TAG_VALVE = "PercentageControlValveOpenPressureInBladder_Actual"
TAG_TEMP = "TemperatureLeakyBladder_Actual"
TAG_BARCODE = "Barcode_Actual"

DEFAULT_TARGET_TAGS: Tuple[str, ...] = (
    TAG_PRESSURE,
    TAG_VALVE,
    TAG_TEMP,
    TAG_BARCODE,
)
DEFAULT_GOOD_QUALITY_TOKENS: Tuple[str, ...] = ("good", "192", "ok", "true", "1")

CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
EXCEL_EPOCH = datetime(1899, 12, 30)
PARSER_VERSION = "raw_io_v4_expat_rows_plant_timezone"
CATALOGUE_SCHEMA_VERSION = 2
DEFAULT_PLANT_TIMEZONE = "Asia/Singapore"
DEFAULT_TIMESTAMP_POLICY = "naive_plant_zone_explicit_offsets_preserved_v1"
MERGE_POLICY = "stable_timestamp_keep_last_source_order_v1"
XML_READ_CHUNK_BYTES = 1_048_576
LABEL_COLUMNS = (
    "meta_workcenter",
    "meta_barcode",
    "fc60_class",
    "fc60_grade",
    "target_leak",
)


class WorkbookFormatError(Exception):
    """Expected malformed workbook structure detected at its source."""


@dataclass(frozen=True)
class SourceEntry:
    """One distinct workbook content and its in-memory source path."""

    path: str
    digest: str


@dataclass(frozen=True)
class TelemetryParseJob:
    """Picklable worker input for one source workbook."""

    path: str
    digest: str
    target_tags: Tuple[str, ...]
    good_quality_tokens: Tuple[str, ...]
    require_workcenter: bool = True
    plant_timezone: str = DEFAULT_PLANT_TIMEZONE


@dataclass
class TelemetryParseResult:
    """Workbook classification and compact channel and FC60 records."""

    digest: str
    classification: str
    records: Dict[Tuple[str, str], List[Tuple[float, float | str]]]
    labels: List[Tuple[str, str, str, Optional[str], int]]
    telemetry_rows_scanned: int
    telemetry_rows_retained: int


def col_letters_to_index(col_letters: str) -> int:
    """Convert Excel column letters to a zero-based index."""
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def parse_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    """Stream-parse shared strings from an open workbook archive."""
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: List[str] = []
    try:
        stream = zf.open("xl/sharedStrings.xml")
    except KeyError as exc:
        raise WorkbookFormatError("Workbook shared-string part is missing") from exc
    with stream:
        for _, elem in ET.iterparse(stream, events=("end",)):
            if elem.tag.endswith("}si") or elem.tag == "si":
                parts = [
                    node.text
                    for node in elem.iter()
                    if (node.tag.endswith("}t") or node.tag == "t") and node.text
                ]
                strings.append("".join(parts))
                elem.clear()
    return strings


@lru_cache(maxsize=None)
def _zone_info(key: str) -> ZoneInfo:
    """Return a cached IANA zone used to interpret naive plant wall times."""
    return ZoneInfo(key)


def parse_excel_timestamp(
    raw_val: Optional[str],
    plant_timezone: str = DEFAULT_PLANT_TIMEZONE,
) -> Optional[float]:
    """Parse Historian, Excel serial, and ISO values as plant-local POSIX seconds."""
    if raw_val is None:
        return None
    value = str(raw_val).strip()
    if not value:
        return None
    plant_zone = _zone_info(plant_timezone)

    if (
        len(value) >= 19
        and value[2] == "/"
        and value[5] == "/"
        and value[10] == " "
        and value[13] == ":"
        and value[16] == ":"
    ):
        try:
            parsed = datetime(
                int(value[6:10]),
                int(value[0:2]),
                int(value[3:5]),
                int(value[11:13]),
                int(value[14:16]),
                int(value[17:19]),
                tzinfo=plant_zone,
            )
            millis = (
                int(value[20:23])
                if len(value) >= 23 and value[19] in (":", ".") and value[20:23].isdigit()
                else 0
            )
            return parsed.timestamp() + millis / 1000.0
        except ValueError:
            pass

    try:
        serial = float(value)
    except ValueError:
        serial = math.nan
    if 20000.0 < serial < 100000.0:
        return (EXCEL_EPOCH + timedelta(days=serial)).replace(tzinfo=plant_zone).timestamp()

    iso_value = value
    if len(iso_value) >= 23 and iso_value[-4] == ":" and iso_value[-3:].isdigit():
        iso_value = iso_value[:-4] + "." + iso_value[-3:]
    try:
        timestamp = pd.Timestamp(iso_value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        return float(timestamp.to_pydatetime().replace(tzinfo=plant_zone).timestamp())
    return float(timestamp.timestamp())


def detect_columns(header: Sequence[str]) -> Dict[str, int]:
    """Map telemetry header fields to worksheet column indices."""
    col_map: Dict[str, int] = {}
    for idx, raw_name in enumerate(header):
        name = raw_name.strip().lower()
        if not name:
            continue
        if "tag" in name and "tag" not in col_map:
            col_map["tag"] = idx
        elif any(token in name for token in ("time", "date", "stamp")) and "time" not in col_map:
            col_map["time"] = idx
        elif "quality" in name and "quality" not in col_map:
            col_map["quality"] = idx
        elif any(token in name for token in ("value", "val")) and "value" not in col_map:
            col_map["value"] = idx
        elif "workcenter" in name and "workcenter" not in col_map:
            col_map["workcenter"] = idx
    return col_map


def match_target_tag(raw_tag: str, target_tags: Iterable[str]) -> Optional[str]:
    """Match an OPC/Historian tag string against canonical target tag suffixes."""
    for target in target_tags:
        if raw_tag == target or raw_tag.endswith("_" + target) or raw_tag.endswith("." + target):
            return target
    return None


def _workbook_sheet_paths(zf: zipfile.ZipFile) -> List[str]:
    """Resolve worksheet part names through workbook relationships."""
    workbook_path = "xl/workbook.xml"
    relationship_path = "xl/_rels/workbook.xml.rels"
    workbook = ET.fromstring(_read_archive_part(zf, workbook_path))
    relationships = ET.fromstring(_read_archive_part(zf, relationship_path))
    targets: Dict[str, str] = {}
    for relationship in relationships:
        rel_id = relationship.attrib.get("Id")
        target = relationship.attrib.get("Target")
        if rel_id and target:
            if target.startswith("/"):
                targets[rel_id] = posixpath.normpath(target.lstrip("/"))
            else:
                targets[rel_id] = posixpath.normpath(posixpath.join("xl", target))

    rel_key = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    sheets = []
    for sheet in workbook.iter():
        if sheet.tag.endswith("}sheet") or sheet.tag == "sheet":
            target = targets.get(sheet.attrib.get(rel_key, ""))
            if target is None:
                raise WorkbookFormatError("Workbook sheet relationship is unresolved")
            sheets.append(target)
    if not sheets:
        raise WorkbookFormatError("Workbook metadata does not resolve any worksheets")
    return sheets


def _read_archive_part(zf: zipfile.ZipFile, part_path: str) -> bytes:
    """Read a required archive part and translate only a missing-part format fault."""
    try:
        return zf.read(part_path)
    except KeyError as exc:
        raise WorkbookFormatError("Workbook references a missing archive part") from exc


def _table_headers_for_sheet(zf: zipfile.ZipFile, sheet_path: str) -> List[Tuple[int, List[str]]]:
    """Resolve related table header metadata and its worksheet row."""
    sheet_dir, sheet_name = posixpath.split(sheet_path)
    rels_path = posixpath.join(sheet_dir, "_rels", sheet_name + ".rels")
    if rels_path not in zf.namelist():
        return []
    relationships = ET.fromstring(_read_archive_part(zf, rels_path))
    headers: List[Tuple[int, List[str]]] = []
    for relationship in relationships:
        if not relationship.attrib.get("Type", "").endswith("/table"):
            continue
        target = relationship.attrib.get("Target")
        if not target:
            raise WorkbookFormatError("Worksheet table relationship is unresolved")
        if target.startswith("/"):
            table_path = posixpath.normpath(target.lstrip("/"))
        else:
            table_path = posixpath.normpath(posixpath.join(sheet_dir, target))
        table = ET.fromstring(_read_archive_part(zf, table_path))
        table_ref = table.attrib.get("ref", "A1")
        first_cell = table_ref.split(":", 1)[0]
        match = CELL_REF_RE.match(first_cell)
        header_row = int(match.group(2)) if match else 1
        columns = [
            node.attrib.get("name", "")
            for node in table.iter()
            if node.tag.endswith("}tableColumn") or node.tag == "tableColumn"
        ]
        headers.append((header_row, columns))
    return headers


def _iter_worksheet_rows(
    zf: zipfile.ZipFile,
    sheet_path: str,
    shared_strings: Sequence[str],
) -> Iterable[Tuple[int, Dict[int, str]]]:
    """Decode worksheet rows from Expat events without constructing per-cell XML trees."""
    try:
        stream = zf.open(sheet_path)
    except KeyError as exc:
        raise WorkbookFormatError("Workbook references a missing worksheet part") from exc
    with stream:
        parser = expat.ParserCreate()
        parser.buffer_text = True
        row_queue: List[Tuple[int, Dict[int, str]]] = []
        fallback_row = 0
        row_number: Optional[int] = None
        row_values: Dict[int, str] = {}
        max_col = -1
        cell_ref = ""
        cell_type = ""
        cell_text_parts: List[str] = []
        capture_kind = ""

        def on_start(name: str, attributes: Dict[str, str]) -> None:
            nonlocal fallback_row, row_number, row_values, max_col
            nonlocal cell_ref, cell_type, capture_kind
            tag = name[name.rfind(":") + 1 :]
            if tag == "row" and row_number is None:
                fallback_row += 1
                try:
                    row_number = int(attributes.get("r", fallback_row))
                except ValueError as exc:
                    raise WorkbookFormatError("Worksheet row index is malformed") from exc
                row_values = {}
                max_col = -1
            elif tag == "c" and row_number is not None:
                cell_ref = attributes.get("r", "")
                cell_type = attributes.get("t", "")
                cell_text_parts.clear()
                capture_kind = ""
            elif row_number is not None and cell_type == "inlineStr" and tag == "t":
                capture_kind = "inline"
            elif row_number is not None and cell_type != "inlineStr" and tag == "v":
                capture_kind = "value"

        def on_text(value: str) -> None:
            if capture_kind:
                cell_text_parts.append(value)

        def on_end(name: str) -> None:
            nonlocal row_number, row_values, max_col
            nonlocal cell_ref, cell_type, capture_kind
            tag = name[name.rfind(":") + 1 :]
            if tag in {"t", "v"}:
                capture_kind = ""
            elif tag == "c" and row_number is not None:
                position = 0
                column = 0
                while position < len(cell_ref) and "A" <= cell_ref[position] <= "Z":
                    column = column * 26 + ord(cell_ref[position]) - ord("A") + 1
                    position += 1
                if position == 0 or position == len(cell_ref) or not cell_ref[position:].isdigit():
                    col_idx = max_col + 1
                else:
                    col_idx = column - 1
                max_col = max(max_col, col_idx)
                value = "".join(cell_text_parts)
                if cell_type == "s" and value:
                    try:
                        shared_index = int(value)
                    except ValueError as exc:
                        raise WorkbookFormatError("Worksheet shared-string reference is invalid") from exc
                    if shared_index < 0 or shared_index >= len(shared_strings):
                        raise WorkbookFormatError("Worksheet shared-string reference is invalid")
                    value = shared_strings[shared_index]
                row_values[col_idx] = value
                cell_ref = ""
                cell_type = ""
                cell_text_parts.clear()
                capture_kind = ""
            elif tag == "row" and row_number is not None:
                if row_values:
                    row_queue.append((row_number, row_values))
                row_number = None

        parser.StartElementHandler = on_start
        parser.CharacterDataHandler = on_text
        parser.EndElementHandler = on_end
        while chunk := stream.read(XML_READ_CHUNK_BYTES):
            parser.Parse(chunk, False)
            for row in row_queue:
                yield row
            row_queue.clear()
        parser.Parse(b"", True)
        for row in row_queue:
            yield row


def _telemetry_schema(header: Sequence[str], require_workcenter: bool) -> Optional[Dict[str, int]]:
    mapping = detect_columns(header)
    required = {"tag", "time", "value"}
    if require_workcenter:
        required.add("workcenter")
    return mapping if required.issubset(mapping) else None


def _label_schema(header: Sequence[str]) -> Optional[Dict[str, int]]:
    names = [name.strip().casefold() for name in header]
    mapping: Dict[str, int] = {}
    for idx, name in enumerate(names):
        if name == "cav.":
            mapping["workcenter"] = idx
        elif name == "bc":
            mapping["barcode"] = idx
        elif name == "cls.":
            mapping["class"] = idx
        elif name == "grd.":
            mapping["grade"] = idx
    return mapping if {"workcenter", "barcode", "class"}.issubset(mapping) else None


def _cell(values: Mapping[int, str], column: Optional[int]) -> str:
    return values.get(column, "") if column is not None else ""


def _target_for_classification(value: str) -> int:
    if value == "X/":
        return 1
    if value == "O/":
        return 0
    if value in {"S/", "R/"}:
        return -1
    raise ValueError(f"Unsupported FC60 classification: {value!r}")


def _parse_telemetry_worker(job: TelemetryParseJob) -> TelemetryParseResult:
    """Classify and parse one workbook in a spawn-safe worker."""
    empty = TelemetryParseResult(job.digest, "corrupt", {}, [], 0, 0)
    if not zipfile.is_zipfile(job.path):
        return empty

    records: Dict[Tuple[str, str], List[Tuple[float, float | str]]] = {}
    labels: List[Tuple[str, str, str, Optional[str], int]] = []
    telemetry_header_found = False
    label_header_found = False
    rows_scanned = 0
    rows_retained = 0
    quality_set = {token.strip().casefold() for token in job.good_quality_tokens}
    try:
        with zipfile.ZipFile(job.path, "r") as zf:
            shared_strings = parse_shared_strings(zf)
            for sheet_path in _workbook_sheet_paths(zf):
                table_headers = _table_headers_for_sheet(zf, sheet_path)
                table_by_row = {row: header for row, header in table_headers}
                telemetry_map: Optional[Dict[str, int]] = None
                label_map: Optional[Dict[str, int]] = None
                tag_cache: Dict[str, Optional[str]] = {}
                for row_number, row_values in _iter_worksheet_rows(zf, sheet_path, shared_strings):
                    if telemetry_map is None and label_map is None:
                        max_col = max(row_values, default=-1)
                        header = [row_values.get(idx, "") for idx in range(max_col + 1)]
                        table_header = table_by_row.get(row_number)
                        candidates = [header]
                        if table_header:
                            candidates.append(table_header)
                        for candidate in candidates:
                            telemetry_map = _telemetry_schema(candidate, job.require_workcenter)
                            label_map = _label_schema(candidate)
                            if telemetry_map or label_map:
                                break
                        if telemetry_map:
                            telemetry_header_found = True
                            continue
                        if label_map:
                            label_header_found = True
                            continue
                        continue

                    if telemetry_map:
                        rows_scanned += 1
                        raw_tag = _cell(row_values, telemetry_map.get("tag")).strip()
                        if raw_tag not in tag_cache:
                            tag_cache[raw_tag] = match_target_tag(raw_tag, job.target_tags)
                        tag = tag_cache[raw_tag]
                        if tag is None:
                            continue
                        quality_col = telemetry_map.get("quality")
                        if quality_col is not None:
                            quality = _cell(row_values, quality_col).strip().casefold()
                            if quality not in quality_set:
                                continue
                        timestamp = parse_excel_timestamp(
                            _cell(row_values, telemetry_map.get("time")),
                            job.plant_timezone,
                        )
                        if timestamp is None:
                            continue
                        raw_value = _cell(row_values, telemetry_map.get("value")).strip()
                        if tag == TAG_BARCODE:
                            parsed_value = raw_value
                        else:
                            try:
                                numeric_value = float(raw_value)
                            except ValueError:
                                continue
                            if not math.isfinite(numeric_value):
                                continue
                            parsed_value = numeric_value
                        workcenter = (
                            _cell(row_values, telemetry_map.get("workcenter")).strip().upper()
                            if "workcenter" in telemetry_map
                            else "__LEGACY__"
                        )
                        if job.require_workcenter and not workcenter:
                            continue
                        if tag == TAG_BARCODE and not parsed_value:
                            continue
                        records.setdefault((workcenter, tag), []).append((timestamp, parsed_value))
                        rows_retained += 1
                    elif label_map:
                        workcenter = _cell(row_values, label_map.get("workcenter")).strip().upper()
                        barcode = _cell(row_values, label_map.get("barcode")).strip()
                        classification = _cell(row_values, label_map.get("class")).strip().upper()
                        grade_text = _cell(row_values, label_map.get("grade")).strip().upper()
                        if not workcenter or not barcode or not classification:
                            continue
                        labels.append(
                            (
                                workcenter,
                                barcode,
                                classification,
                                grade_text or None,
                                _target_for_classification(classification),
                            )
                        )
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        ET.ParseError,
        expat.ExpatError,
        EOFError,
        UnicodeError,
        zlib.error,
        WorkbookFormatError,
    ):
        return empty

    classification = "timeseries" if telemetry_header_found else "fc60_labels" if label_header_found else "unsupported"
    return TelemetryParseResult(
        digest=job.digest,
        classification=classification,
        records=records,
        labels=labels,
        telemetry_rows_scanned=rows_scanned,
        telemetry_rows_retained=rows_retained,
    )


def _sha256_file(path: Path, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _discover_workbooks(
    raw_dir: Path | str,
    chunk_bytes: int,
    recursive: bool = True,
    exclude_subdirs: Sequence[str] = (),
) -> Tuple[List[SourceEntry], int]:
    root = Path(raw_dir)
    excluded = {str(item).strip().casefold() for item in exclude_subdirs if str(item).strip()}
    candidates = root.rglob("*.xlsx") if recursive else root.glob("*.xlsx")
    paths = sorted(
        (
            path
            for path in candidates
            if not (excluded & {part.casefold() for part in path.relative_to(root).parts[:-1]})
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    if not paths:
        raise FileNotFoundError("No .xlsx workbooks found under the configured raw data directory")
    entries: List[SourceEntry] = []
    seen: set[str] = set()
    duplicates = 0
    for path in paths:
        digest = _sha256_file(path, chunk_bytes)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        entries.append(SourceEntry(str(path), digest))
    entries.sort(key=lambda entry: entry.digest)
    return entries, duplicates


def _cache_root(cfg: Mapping[str, Any]) -> Path:
    return Path(cfg.get("cache_dir", "data/interim/channels_cache"))


def _canonical_digest(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_catalogue(cache_root: Path) -> Dict[str, str]:
    path = cache_root / "catalogue.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != CATALOGUE_SCHEMA_VERSION
        or payload.get("parser_version") != PARSER_VERSION
        or not isinstance(payload.get("classifications"), dict)
    ):
        return {}
    return {
        digest: classification
        for digest, classification in payload["classifications"].items()
        if classification in {"timeseries", "fc60_labels", "corrupt", "unsupported"}
    }


def _write_catalogue(cache_root: Path, classifications: Mapping[str, str]) -> Dict[str, str]:
    """Merge compatible classifications and atomically publish sorted JSON."""
    merged = _read_catalogue(cache_root)
    merged.update(classifications)
    _write_json_atomic(
        cache_root / "catalogue.json",
        {
            "schema_version": CATALOGUE_SCHEMA_VERSION,
            "parser_version": PARSER_VERSION,
            "classifications": dict(sorted(merged.items())),
        },
    )
    return merged


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _parse_entries(
    entries: Sequence[SourceEntry],
    *,
    target_tags: Sequence[str],
    good_quality_tokens: Sequence[str],
    max_workers: int,
    plant_timezone: str = DEFAULT_PLANT_TIMEZONE,
) -> List[TelemetryParseResult]:
    jobs = [
        TelemetryParseJob(
            path=entry.path,
            digest=entry.digest,
            target_tags=tuple(target_tags),
            good_quality_tokens=tuple(good_quality_tokens),
            plant_timezone=plant_timezone,
        )
        for entry in entries
    ]
    if not jobs:
        return []
    worker_count = min(max(1, int(max_workers)), len(jobs))
    if worker_count == 1:
        return [_parse_telemetry_worker(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_parse_telemetry_worker, jobs))


def _read_channel_frame(path: Path, tag: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["t_sec"] = pd.to_numeric(frame["t_sec"], errors="raise").astype("float64")
    if tag == TAG_BARCODE:
        frame["val"] = frame["val"].astype("string")
    else:
        frame["val"] = pd.to_numeric(frame["val"], errors="raise").astype("float64")
    return frame[["t_sec", "val"]]


def _read_channel_cache(cache_root: Path, cache_key: str) -> Optional[Tuple[Dict[str, Dict[str, pd.DataFrame]], Dict[str, Any]]]:
    pointer = cache_root / "CURRENT"
    if not pointer.exists():
        return None
    generation_id = pointer.read_text(encoding="utf-8").strip()
    if not generation_id:
        return None
    generation = cache_root / generation_id
    manifest_path = generation / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("channels"), list)
        or not manifest["channels"]
        or manifest.get("complete") is not True
        or manifest.get("cache_key_sha256") != cache_key
        or manifest.get("generation_id") != generation_id
    ):
        return None
    channels: Dict[str, Dict[str, pd.DataFrame]] = {}
    for entry in manifest["channels"]:
        relative = entry["file"]
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            return None
        channel_path = generation / relative
        if not channel_path.is_file():
            return None
        frame = _read_channel_frame(channel_path, entry["tag"])
        if len(frame) != entry["rows"] or list(frame.columns) != entry["columns"]:
            return None
        channels.setdefault(entry["workcenter"], {})[entry["tag"]] = frame
    return channels, manifest


def _merge_channel_records(
    parse_results: Sequence[TelemetryParseResult],
    target_tags: Sequence[str],
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], int, int]:
    collected: Dict[Tuple[str, str], List[Tuple[float, float | str]]] = {}
    rows_scanned = 0
    rows_retained = 0
    for result in parse_results:
        if result.classification != "timeseries":
            continue
        rows_scanned += result.telemetry_rows_scanned
        rows_retained += result.telemetry_rows_retained
        for key, rows in result.records.items():
            collected.setdefault(key, []).extend(rows)

    channels: Dict[str, Dict[str, pd.DataFrame]] = {}
    for (workcenter, tag), rows in sorted(collected.items()):
        frame = pd.DataFrame(rows, columns=["t_sec", "raw_val"])
        frame["t_sec"] = frame["t_sec"].astype("float64")
        if tag == TAG_BARCODE:
            frame["val"] = frame["raw_val"].astype("string").str.strip()
        else:
            frame["val"] = frame["raw_val"].astype("float64")
        frame = (
            frame.sort_values("t_sec", kind="mergesort")
            .drop_duplicates(subset=["t_sec"], keep="last")
            .reset_index(drop=True)
        )
        channels.setdefault(workcenter, {})[tag] = frame[["t_sec", "val"]]

    for workcenter, workcenter_channels in channels.items():
        missing = set(target_tags) - set(workcenter_channels)
        if missing:
            LOGGER.debug("Workcenter channel set incomplete; absent channel count=%d", len(missing))
    return channels, rows_scanned, rows_retained


def _publish_channel_cache(
    cache_root: Path,
    cache_key: str,
    channels: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    cache_schema_version: int,
    timestamp_policy: str,
    plant_timezone: str,
    telemetry_digests: Sequence[str],
    telemetry_rows_scanned: int,
    telemetry_rows_retained: int,
    target_tags: Sequence[str],
    parquet_engine: str,
    compression: str,
) -> Tuple[str, Dict[str, Any]]:
    cache_root.mkdir(parents=True, exist_ok=True)
    generation_id = f"generation-{uuid.uuid4().hex}"
    staging = cache_root / f"staging-{uuid.uuid4().hex}"
    staging.mkdir()
    (staging / "channels").mkdir()
    manifest_channels: List[Dict[str, Any]] = []
    channel_idx = 0
    for workcenter in sorted(channels):
        for tag in target_tags:
            if tag not in channels[workcenter]:
                continue
            frame = channels[workcenter][tag]
            relative = f"channels/channel-{channel_idx:04d}.parquet"
            frame.to_parquet(staging / relative, index=False, engine=parquet_engine, compression=compression)
            manifest_channels.append(
                {
                    "workcenter": workcenter,
                    "tag": tag,
                    "file": relative,
                    "rows": len(frame),
                    "columns": list(frame.columns),
                    "logical_dtypes": ["float64", "string" if tag == TAG_BARCODE else "float64"],
                }
            )
            channel_idx += 1
    manifest = {
        "complete": True,
        "cache_schema_version": cache_schema_version,
        "cache_key_sha256": cache_key,
        "generation_id": generation_id,
        "parser_version": PARSER_VERSION,
        "timestamp_policy": timestamp_policy,
        "plant_timezone": plant_timezone,
        "telemetry_sha256s": sorted(telemetry_digests),
        "telemetry_rows_scanned": telemetry_rows_scanned,
        "telemetry_rows_retained": telemetry_rows_retained,
        "channels": manifest_channels,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    generation = cache_root / generation_id
    os.replace(staging, generation)
    pointer_tmp = cache_root / f"CURRENT.{uuid.uuid4().hex}.tmp"
    pointer_tmp.write_text(generation_id, encoding="utf-8")
    os.replace(pointer_tmp, cache_root / "CURRENT")
    return generation_id, manifest


def _empty_labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "meta_workcenter": pd.Series(dtype="string"),
            "meta_barcode": pd.Series(dtype="string"),
            "fc60_class": pd.Series(dtype="string"),
            "fc60_grade": pd.Series(dtype="string"),
            "target_leak": pd.Series(dtype="int8"),
        },
        columns=LABEL_COLUMNS,
    )


def _labels_from_results(results: Sequence[TelemetryParseResult]) -> pd.DataFrame:
    records = [record for result in results if result.classification == "fc60_labels" for record in result.labels]
    if not records:
        return _empty_labels()
    frame = pd.DataFrame(records, columns=LABEL_COLUMNS)
    for column in LABEL_COLUMNS[:-1]:
        frame[column] = frame[column].astype("string")
    frame["target_leak"] = frame["target_leak"].astype("int8")
    duplicate = frame.duplicated(subset=["meta_workcenter", "meta_barcode"], keep=False)
    if duplicate.any():
        raise ValueError("FC60 composite keys must be unique")
    if (frame["meta_workcenter"] == "CU412").any():
        positive_count = int(
            ((frame["meta_workcenter"] == "CU412") & (frame["fc60_class"] == "X/")).sum()
        )
        if positive_count != 1:
            raise ValueError("CU412 FC60 labels must contain exactly one X/ row")
    return frame.sort_values(["meta_workcenter", "meta_barcode"], kind="mergesort").reset_index(drop=True)


def _read_or_publish_label_cache(
    cache_root: Path,
    label_key: str,
    parse_results: Sequence[TelemetryParseResult],
    *,
    parquet_engine: str,
    compression: str,
) -> pd.DataFrame:
    if not label_key:
        return _empty_labels()
    labels_dir = cache_root / "labels"
    labels_path = labels_dir / f"{label_key}.parquet"
    if labels_path.is_file():
        labels = pd.read_parquet(labels_path, engine=parquet_engine)
        for column in LABEL_COLUMNS[:-1]:
            labels[column] = labels[column].astype("string")
        labels["target_leak"] = labels["target_leak"].astype("int8")
        return labels[list(LABEL_COLUMNS)]
    labels = _labels_from_results(parse_results)
    labels_dir.mkdir(parents=True, exist_ok=True)
    temporary = labels_dir / f"{label_key}.{uuid.uuid4().hex}.tmp.parquet"
    labels.to_parquet(temporary, index=False, engine=parquet_engine, compression=compression)
    os.replace(temporary, labels_path)
    return labels


def _prepare_inputs(
    raw_dir: Path | str,
    *,
    cfg: Mapping[str, Any],
    force_rebuild_cache: bool,
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame, Dict[str, Any]]:
    raw_cfg = cfg
    target_tags = tuple(raw_cfg.get("target_tags", DEFAULT_TARGET_TAGS))
    good_quality_tokens = tuple(raw_cfg.get("good_quality_tokens", DEFAULT_GOOD_QUALITY_TOKENS))
    chunk_bytes = int(raw_cfg.get("hash_chunk_bytes", 1_048_576))
    max_workers = int(raw_cfg.get("max_workers", 8))
    cache_schema_version = int(raw_cfg.get("cache_schema_version", 2))
    plant_timezone = _zone_info(str(raw_cfg.get("plant_timezone", DEFAULT_PLANT_TIMEZONE))).key
    timestamp_policy = str(raw_cfg.get("timestamp_policy", DEFAULT_TIMESTAMP_POLICY))
    parquet_engine = str(raw_cfg.get("parquet_engine", "pyarrow"))
    compression = str(raw_cfg.get("compression", "zstd"))
    cache_root = _cache_root(raw_cfg)

    recursive = bool(raw_cfg.get("recursive", True))
    exclude_subdirs = tuple(str(item) for item in raw_cfg.get("exclude_subdirs", ()))
    entries, duplicate_count = _discover_workbooks(
        raw_dir,
        chunk_bytes,
        recursive,
        exclude_subdirs=exclude_subdirs,
    )
    catalogue = _read_catalogue(cache_root)
    unknown_entries = [entry for entry in entries if entry.digest not in catalogue]
    parsed_unknown = _parse_entries(
        unknown_entries,
        target_tags=target_tags,
        good_quality_tokens=good_quality_tokens,
        max_workers=max_workers,
        plant_timezone=plant_timezone,
    )
    parsed_by_digest = {result.digest: result for result in parsed_unknown}
    if unknown_entries:
        catalogue = _write_catalogue(
            cache_root,
            {result.digest: result.classification for result in parsed_unknown},
        )

    classification_counts = {name: 0 for name in ("timeseries", "fc60_labels", "corrupt", "unsupported")}
    for entry in entries:
        classification_counts[catalogue[entry.digest]] += 1
    telemetry_entries = [entry for entry in entries if catalogue[entry.digest] == "timeseries"]
    label_entries = [entry for entry in entries if catalogue[entry.digest] == "fc60_labels"]
    if not telemetry_entries:
        raise FileNotFoundError("No recognized telemetry workbooks were found under the configured raw data directory")

    telemetry_digests = sorted(entry.digest for entry in telemetry_entries)
    cache_key = _canonical_digest(
        {
            "unique_telemetry_sha256s": telemetry_digests,
            "cache_schema_version": cache_schema_version,
            "parser_version": PARSER_VERSION,
            "timestamp_policy": timestamp_policy,
            "plant_timezone": plant_timezone,
            "target_tags": list(target_tags),
            "good_quality_tokens": list(good_quality_tokens),
            "merge_policy": MERGE_POLICY,
            "recursive": recursive,
            "parquet_engine": parquet_engine,
            "compression": compression,
            "dtype_contract": {"t_sec": "float64", "numeric_val": "float64", "barcode_val": "string"},
        }
    )

    cached = None if force_rebuild_cache else _read_channel_cache(cache_root, cache_key)
    if cached is not None:
        channels, channel_manifest = cached
        channel_cache_hit = True
        generation_id = channel_manifest["generation_id"]
        telemetry_rows_scanned = int(channel_manifest["telemetry_rows_scanned"])
        telemetry_rows_retained = int(channel_manifest["telemetry_rows_retained"])
    else:
        telemetry_to_parse = [entry for entry in telemetry_entries if entry.digest not in parsed_by_digest]
        parsed_telemetry = _parse_entries(
            telemetry_to_parse,
            target_tags=target_tags,
            good_quality_tokens=good_quality_tokens,
            max_workers=max_workers,
            plant_timezone=plant_timezone,
        )
        parsed_by_digest.update({result.digest: result for result in parsed_telemetry})
        parse_results = [parsed_by_digest[entry.digest] for entry in telemetry_entries]
        channels, telemetry_rows_scanned, telemetry_rows_retained = _merge_channel_records(
            parse_results,
            target_tags,
        )
        if not channels:
            raise ValueError("Recognized telemetry workbooks contain no retained target channel samples")
        generation_id, _ = _publish_channel_cache(
            cache_root,
            cache_key,
            channels,
            cache_schema_version=cache_schema_version,
            timestamp_policy=timestamp_policy,
            plant_timezone=plant_timezone,
            telemetry_digests=telemetry_digests,
            telemetry_rows_scanned=telemetry_rows_scanned,
            telemetry_rows_retained=telemetry_rows_retained,
            target_tags=target_tags,
            parquet_engine=parquet_engine,
            compression=compression,
        )
        channel_cache_hit = False

    label_digests = sorted(entry.digest for entry in label_entries)
    label_key = (
        _canonical_digest(
            {
                "fc60_sha256s": label_digests,
                "parser_version": PARSER_VERSION,
                "parquet_engine": parquet_engine,
                "compression": compression,
            }
        )
        if label_digests
        else ""
    )
    label_parse_results = [parsed_by_digest[digest] for digest in label_digests if digest in parsed_by_digest]
    label_cache_path = cache_root / "labels" / f"{label_key}.parquet" if label_key else None
    if label_key and not label_cache_path.is_file() and len(label_parse_results) < len(label_digests):
        known_label_entries = [entry for entry in label_entries if entry.digest not in parsed_by_digest]
        label_parse_results.extend(
            _parse_entries(
                known_label_entries,
                target_tags=target_tags,
                good_quality_tokens=good_quality_tokens,
                max_workers=max_workers,
                plant_timezone=plant_timezone,
            )
        )
    labels = _read_or_publish_label_cache(
        cache_root,
        label_key,
        label_parse_results,
        parquet_engine=parquet_engine,
        compression=compression,
    )

    channel_rows_by_tag = {
        tag: sum(len(workcenter_channels[tag]) for workcenter_channels in channels.values() if tag in workcenter_channels)
        for tag in target_tags
    }
    label_class_counts = {
        str(classification): int(count)
        for classification, count in labels["fc60_class"].value_counts(dropna=False).sort_index().items()
    }
    ingestion_audit = {
        "source_workbooks_discovered": len(entries) + duplicate_count,
        "unique_workbook_contents": len(entries),
        "duplicate_workbook_contents": duplicate_count,
        "workbook_classification_counts": classification_counts,
        "telemetry_workbooks_parsed": 0 if channel_cache_hit else len(telemetry_entries),
        "telemetry_rows_scanned": telemetry_rows_scanned,
        "telemetry_rows_retained": telemetry_rows_retained,
        "channel_rows_by_tag": channel_rows_by_tag,
        "workcenter_count": len(channels),
        "cache_hit": channel_cache_hit,
        "cache_key_sha256": cache_key,
        "cache_generation_id": generation_id,
        "cache_schema_version": cache_schema_version,
        "timestamp_policy": timestamp_policy,
        "plant_timezone": plant_timezone,
        "fc60_rows": len(labels),
        "fc60_class_counts": label_class_counts,
        "fc60_unique_key_count": int(labels[["meta_workcenter", "meta_barcode"]].drop_duplicates().shape[0]),
    }
    return channels, labels, ingestion_audit


def load_raw_channels(
    raw_dir: Path | str,
    target_tags: Sequence[str] = DEFAULT_TARGET_TAGS,
    good_quality_tokens: Sequence[str] = DEFAULT_GOOD_QUALITY_TOKENS,
) -> Dict[str, pd.DataFrame]:
    """Load the legacy immediate-directory channel mapping used by existing scripts."""
    raw_path = Path(raw_dir)
    xlsx_files = sorted(raw_path.glob("*.xlsx"), key=lambda path: path.as_posix().casefold())
    if not xlsx_files:
        raise FileNotFoundError("No .xlsx workbooks found in the configured raw data directory")
    records: Dict[str, List[Tuple[float, float | str]]] = {tag: [] for tag in target_tags}
    parsed_results: List[TelemetryParseResult] = []
    for xlsx_path in xlsx_files:
        result = _parse_telemetry_worker(
            TelemetryParseJob(
                path=str(xlsx_path),
                digest="",
                target_tags=tuple(target_tags),
                good_quality_tokens=tuple(good_quality_tokens),
                require_workcenter=False,
            )
        )
        parsed_results.append(result)
    workcenters = {workcenter for result in parsed_results for workcenter, _ in result.records}
    if len(workcenters) > 1:
        raise ValueError("Legacy channel loader requires a single workcenter.")
    for result in parsed_results:
        for (_, tag), rows in result.records.items():
            records[tag].extend(rows)

    channels: Dict[str, pd.DataFrame] = {}
    for tag, rows in records.items():
        if not rows:
            raise ValueError(f"No Good records found for channel {tag}")
        frame = pd.DataFrame(rows, columns=["t_sec", "raw_val"])
        frame["t_sec"] = frame["t_sec"].astype("float64")
        if tag == TAG_BARCODE:
            frame["val"] = frame["raw_val"].astype("string").str.strip()
        else:
            frame["val"] = frame["raw_val"].astype("float64")
        frame = (
            frame.sort_values("t_sec", kind="mergesort")
            .drop_duplicates(subset=["t_sec"], keep="last")
            .reset_index(drop=True)
        )
        channels[tag] = frame[["t_sec", "val"]]
    LOGGER.info("Loaded legacy top-level channel set: workbooks=%d channels=%d", len(xlsx_files), len(channels))
    return channels


def load_workcenter_channels(
    raw_dir: Path | str,
    *,
    cfg: Mapping[str, Any],
    force_rebuild_cache: bool = False,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Load recursively discovered telemetry grouped by normalized workcenter."""
    channels, _, _ = _prepare_inputs(raw_dir, cfg=cfg, force_rebuild_cache=force_rebuild_cache)
    return channels


def load_fc60_labels(raw_dir: Path | str, *, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Load normalized FC60 labels with composite-key uniqueness enforced."""
    chunk_bytes = int(cfg.get("hash_chunk_bytes", 1_048_576))
    max_workers = int(cfg.get("max_workers", 8))
    target_tags = tuple(cfg.get("target_tags", DEFAULT_TARGET_TAGS))
    good_quality_tokens = tuple(cfg.get("good_quality_tokens", DEFAULT_GOOD_QUALITY_TOKENS))
    plant_timezone = _zone_info(str(cfg.get("plant_timezone", DEFAULT_PLANT_TIMEZONE))).key
    cache_root = _cache_root(cfg)
    exclude_subdirs = tuple(str(item) for item in cfg.get("exclude_subdirs", ()))
    entries, _ = _discover_workbooks(
        raw_dir,
        chunk_bytes,
        bool(cfg.get("recursive", True)),
        exclude_subdirs=exclude_subdirs,
    )
    catalogue = _read_catalogue(cache_root)
    unknown_entries = [entry for entry in entries if entry.digest not in catalogue]
    parsed_unknown = _parse_entries(
        unknown_entries,
        target_tags=target_tags,
        good_quality_tokens=good_quality_tokens,
        max_workers=max_workers,
        plant_timezone=plant_timezone,
    )
    parsed_by_digest = {result.digest: result for result in parsed_unknown}
    if unknown_entries:
        catalogue = _write_catalogue(
            cache_root,
            {result.digest: result.classification for result in parsed_unknown},
        )
    label_entries = [entry for entry in entries if catalogue[entry.digest] == "fc60_labels"]
    if not label_entries:
        return _empty_labels()
    label_digests = sorted(entry.digest for entry in label_entries)
    label_key = _canonical_digest(
        {
            "fc60_sha256s": label_digests,
            "parser_version": PARSER_VERSION,
            "parquet_engine": str(cfg.get("parquet_engine", "pyarrow")),
            "compression": str(cfg.get("compression", "zstd")),
        }
    )
    label_cache_path = cache_root / "labels" / f"{label_key}.parquet"
    parsed_labels = [parsed_by_digest[digest] for digest in label_digests if digest in parsed_by_digest]
    if not label_cache_path.is_file() and len(parsed_labels) < len(label_digests):
        missing_results = [entry for entry in label_entries if entry.digest not in parsed_by_digest]
        parsed_labels.extend(
            _parse_entries(
                missing_results,
                target_tags=target_tags,
                good_quality_tokens=good_quality_tokens,
                max_workers=max_workers,
                plant_timezone=plant_timezone,
            )
        )
    return _read_or_publish_label_cache(
        cache_root,
        label_key,
        parsed_labels,
        parquet_engine=str(cfg.get("parquet_engine", "pyarrow")),
        compression=str(cfg.get("compression", "zstd")),
    )


def load_dataset_inputs(
    raw_dir: Path | str,
    *,
    cfg: Mapping[str, Any],
    force_rebuild_cache: bool = False,
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame, Dict[str, Any]]:
    """Load recursive telemetry, FC60 labels, and an anonymized aggregate audit."""
    return _prepare_inputs(raw_dir, cfg=cfg, force_rebuild_cache=force_rebuild_cache)
