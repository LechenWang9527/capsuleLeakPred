"""Reconcile second-batch FC60 labels with synthetic-safe, explicit evidence rules."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
from capsule_leak_pred.data import raw_io as io

MACHINES = ("CU215", "CU107")
OUTPUT_COLUMNS = [
    "machine", "barcode", "curing", "cls", "category", "event",
    "factory_alarm", "time_diff_s", "reason",
]
EXCEL_EPOCH = pd.Timestamp("1899-12-30")


def sources(root: Path) -> list[Path]:
    """Return all second-batch FC60 and cause-ledger workbooks in stable order."""
    root = Path(root)
    specifications = [
        (root / "data/raw/labels_20261225", "*FC60 Mainhall*.xlsx"),
        (root / "data/interim/b04_intake_20261228_02/03_FC60/CU215", "*FC60*.xlsx"),
        (root / "data/interim/b04_intake_20261228_02/03_FC60/CU107", "*FC60*.xlsx"),
        (root / "data/raw/batch_20261225_b03_recipe_cases", "*FC60*.xlsx"),
        (root / "data/raw/labels_20261221", "*FC60*.xlsx"),
        (root / "data/raw/labels_20261225", "FC60_X means Scrap*.xlsx"),
        (root / "data/raw/batch_20261225_cu914_cu920", "*FC60*.xlsx"),
    ]
    result: list[Path] = []
    for folder, pattern in specifications:
        found = sorted(folder.glob(pattern))
        if not found:
            raise FileNotFoundError(f"Required label source missing: {folder / pattern}")
        result.extend(found)
    result.extend([
        root / "data/raw/labels_20261218/Bladder Performance Daily record.xlsx",
        root / "data/raw/labels_20261225/Y2026 Small Hole Data.xlsx",
    ])
    missing = [path for path in result if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required label source missing: {missing[0]}")
    return result


def _text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _header_key(value: object) -> str:
    return re.sub(r"\s+", "", _text(value)).casefold()


def _records(path: Path, required: set[str]):
    """Yield complete header-keyed rows from the first matching worksheet."""
    with zipfile.ZipFile(path) as archive:
        strings = io.parse_shared_strings(archive)
        for sheet in io._workbook_sheet_paths(archive):
            iterator = iter(io._iter_worksheet_rows(archive, sheet, strings))
            headers: list[str] | None = None
            header_indexes: dict[str, int] = {}
            for _, values in iterator:
                if headers is not None:
                    yield {
                        header: _text(values.get(index, ""))
                        for header, index in header_indexes.items()
                    }
                    continue
                if not values:
                    continue
                current = [""] * (max(values) + 1)
                for index, value in values.items():
                    current[index] = _text(value)
                current_keys = [_header_key(value) for value in current]
                if required.issubset(set(current_keys)):
                    headers = current
                    header_indexes = {
                        header: current_keys.index(header)
                        for header in current_keys if header
                    }
                    break
            if headers is not None:
                for _, values in iterator:
                    yield {
                        header: _text(values.get(index, ""))
                        for header, index in header_indexes.items()
                    }
                return
    raise ValueError(f"Required table header not found in {path.name}")


def _field(row: dict[str, str], *names: str) -> str:
    for name in names:
        value = row.get(_header_key(name), "")
        if value:
            return value
    return ""


def _machine(row: dict[str, str]) -> str:
    values = [_field(row, "Cav.", "机台"), _field(row, "Cavity2")]
    matched = [value.strip().upper() for value in values if value.strip().upper() in MACHINES]
    if len(set(matched)) > 1:
        return "AMBIGUOUS"
    return matched[0] if matched else ""


def _barcode(value: object) -> str:
    text = _text(value)
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text or not text.isdigit() or len(text) > 10:
        return ""
    return text.zfill(10)


def _timestamp(value: object) -> pd.Timestamp:
    text = _text(value)
    if not text:
        return pd.NaT
    try:
        serial = float(text)
    except ValueError:
        serial = np.nan
    if np.isfinite(serial) and 1 <= serial < 100000:
        return EXCEL_EPOCH + pd.to_timedelta(serial, unit="D")
    stamp = pd.Timestamp(text)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp


def _number(value: object) -> float:
    try:
        number = float(_text(value))
    except ValueError:
        return np.nan
    return number if np.isfinite(number) else np.nan


def _alarm(value: object) -> float:
    text = _text(value).casefold()
    if not text:
        return np.nan
    if text in {"1", "true", "yes", "y", "on", "有", "是", "报警", "已报警"}:
        return 1.0
    if text in {"0", "false", "no", "n", "off", "无", "否", "未报警", "未触发"}:
        return 0.0
    number = _number(text)
    return float(number != 0) if np.isfinite(number) else np.nan


def _leaky(value: object) -> bool | None:
    text = _text(value).casefold()
    if text in {"1", "true", "yes", "y", "有", "是", "leaky", "leak"}:
        return True
    if text in {"0", "false", "no", "n", "无", "否", "not leaky", "no leak"}:
        return False
    number = _number(text)
    if np.isfinite(number):
        return number > 0
    return None


def _reason(*values: object) -> str:
    parts: list[str] = []
    for value in values:
        text = _text(value)
        if text and text not in parts:
            parts.append(text)
    return " | ".join(parts)


def _is_pinhole(text: str) -> bool:
    lowered = text.casefold()
    return any(token in lowered for token in ("沙眼", "小孔", "pinhole", "small hole"))


def _read_fc60(paths: list[Path]) -> pd.DataFrame:
    required = {_header_key(name) for name in (
        "BC", "Art.No.", "Cls.", "Cav.", "Anom.c.", "Curing Time"
    )}
    rows: list[dict[str, object]] = []
    for path in paths:
        if "fc60" not in path.name.casefold():
            continue
        for row in _records(path, required):
            machine = _machine(row)
            if machine not in MACHINES:
                continue
            barcode = _barcode(_field(row, "BC"))
            curing = _timestamp(_field(row, "Curing Time"))
            cls = _field(row, "Cls.")
            art = _field(row, "Art.No.")
            window_start, window_stop = (
                (pd.Timestamp("2026-08-13"), pd.Timestamp("2026-09-28"))
                if machine == "CU215" else
                (pd.Timestamp("2026-10-20"), pd.Timestamp("2026-12-14"))
            )
            if pd.notna(curing) and not (window_start <= curing < window_stop):
                continue
            if not barcode or pd.isna(curing):
                rows.append({
                    "machine": machine, "barcode": barcode, "curing": curing,
                    "cls": cls, "art": art, "invalid_source": True,
                })
                continue
            rows.append({
                "machine": machine, "barcode": barcode, "curing": curing,
                "cls": cls, "art": art, "invalid_source": False,
            })
    frame = pd.DataFrame(rows, columns=["machine", "barcode", "curing", "cls", "art", "invalid_source"])
    if frame.empty:
        return frame
    # Exact repeated exports count once; conflicting rows stay visible and are marked pending.
    frame = frame.drop_duplicates(subset=["machine", "barcode", "curing", "cls", "art"])
    conflicts = frame.groupby(["machine", "barcode"], dropna=False).size().gt(1)
    conflict_keys = set(conflicts[conflicts].index.tolist())
    frame["source_conflict"] = [
        (row.machine, row.barcode) in conflict_keys for row in frame.itertuples()
    ]
    return frame.sort_values(["machine", "curing", "barcode"], na_position="last").reset_index(drop=True)


def _read_daily(path: Path) -> list[dict[str, object]]:
    required = {_header_key(name) for name in ("Date", "数量", "Phonomenon", "Alarm", "Art.")}
    rows: list[dict[str, object]] = []
    for row in _records(path, required):
        machine = _machine(row)
        if machine not in MACHINES:
            continue
        date = _timestamp(_field(row, "Date"))
        if pd.isna(date):
            continue
        rows.append({
            "machine": machine,
            "date": date.normalize(),
            "quantity": _number(_field(row, "数量")),
            "leaky_count": _number(_field(row, "leaky")),
            "art": _field(row, "Art."),
            "leaky": _leaky(_field(row, "leaky")),
            "alarm": _alarm(_field(row, "Alarm")),
            "reason": _reason(_field(row, "Phonomenon"), _field(row, "不良代码"), _field(row, "原因及措施")),
        })
    return rows


def _read_pinholes(path: Path) -> list[dict[str, object]]:
    required = {_header_key(name) for name in ("Date", "Phonomenon")}
    rows: list[dict[str, object]] = []
    for row in _records(path, required):
        machine = _machine(row)
        if machine not in MACHINES:
            continue
        date = _timestamp(_field(row, "Date"))
        if pd.isna(date):
            continue
        rows.append({
            "machine": machine,
            "date": date.normalize(),
            "art": _field(row, "Art.", "Art.No."),
            "quantity": _number(_field(row, "数量", "Quantity")),
            "reason": _field(row, "Phonomenon"),
        })
    return rows


def _event_rows(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["event"] = ""
    for machine in MACHINES:
        selected = frame.index[
            frame.machine.eq(machine) & frame.curing.notna() & frame.cls.str.strip().str.upper().eq("X/")
        ].tolist()
        selected.sort(key=lambda i: (frame.at[i, "curing"], frame.at[i, "barcode"]))
        event_number = 0
        previous: pd.Timestamp | None = None
        for position in selected:
            curing = frame.at[position, "curing"]
            if previous is None or curing - previous > pd.Timedelta(hours=6):
                event_number += 1
            frame.at[position, "event"] = f"{machine}-{event_number:04d}"
            previous = curing
    return frame


def _same_art(left: object, right: object) -> bool:
    a = re.sub(r"\s+", "", _text(left)).casefold()
    b = re.sub(r"\s+", "", _text(right)).casefold()
    return bool(a and b and a == b)


def _evidence_for_event(
    machine: str,
    first_date: pd.Timestamp,
    art: str,
    count: int,
    daily: list[dict[str, object]],
    pinholes: list[dict[str, object]],
) -> tuple[str, float, str]:
    candidates = [row for row in daily if row["machine"] == machine and row["date"] == first_date]
    exact = [
        row for row in candidates
        if _same_art(row["art"], art)
        and np.isfinite(row["leaky_count"])
        and int(row["leaky_count"]) == count
    ]
    hole_candidates = [
        row for row in pinholes
        if row["machine"] == machine and row["date"] == first_date
        and (not row["art"] or _same_art(row["art"], art))
        and (not np.isfinite(row["quantity"]) or int(row["quantity"]) == count)
    ]
    if len(hole_candidates) > 1:
        return "pending", np.nan, "ambiguous small-hole ledger match"
    if len(hole_candidates) == 1:
        row = hole_candidates[0]
        return "pinhole", np.nan, _reason("small-hole ledger", row["reason"])
    if len(exact) > 1:
        return "pending", np.nan, "ambiguous daily-ledger match"
    if len(exact) == 1:
        row = exact[0]
        reason = _reason(row["reason"])
        if _is_pinhole(reason):
            return "pinhole", row["alarm"], reason
        if row["leaky"] is True and _has_confirmed_non_pinhole_cause(reason):
            return "target", row["alarm"], reason
        if row["leaky"] is False:
            return "other", row["alarm"], reason or "daily ledger says not leaky"
        return "pending", row["alarm"], reason or "daily ledger has no decisive leak field"
    if candidates:
        return "pending", np.nan, "daily ledger date matched but spec/count did not"
    return "pending", np.nan, "no exact daily-ledger match"


def _has_confirmed_non_pinhole_cause(reason: str) -> bool:
    lowered = reason.casefold()
    causes = (
        "bottom crack", "side crack", "tread crack", "bead crack", "bladder crack",
        "bladder leak", "capsule leak", "capsule damage", "crack", "裂", "泄漏", "漏气",
    )
    return any(token in lowered for token in causes) and not _is_pinhole(lowered)


def _reconcile_tables(
    fc60: pd.DataFrame,
    daily: list[dict[str, object]],
    pinholes: list[dict[str, object]],
    index: pd.DataFrame,
) -> pd.DataFrame:
    if fc60.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    fc60 = fc60[fc60.machine.isin(MACHINES)].copy()
    if fc60.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    required = {"machine", "barcode", "start_time"}
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"index is missing required columns: {sorted(missing)}")
    index_rows: dict[tuple[str, str], list[pd.Timestamp]] = defaultdict(list)
    for row in index.itertuples(index=False):
        machine = str(getattr(row, "machine")).strip().upper()
        if machine not in MACHINES:
            continue
        barcode = _barcode(getattr(row, "barcode"))
        if not barcode:
            continue
        start = pd.Timestamp(getattr(row, "start_time"))
        if start.tzinfo is not None:
            raise ValueError("index.start_time must be local and timezone-naive")
        index_rows[(machine, barcode)].append(start)

    frame = _event_rows(fc60.copy())
    frame["time_diff_s"] = np.nan
    frame["index_ambiguous"] = False
    for position, row in frame.iterrows():
        starts = index_rows.get((row.machine, row.barcode), [])
        if len(starts) == 1 and pd.notna(row.curing):
            frame.at[position, "time_diff_s"] = (row.curing - starts[0]).total_seconds()
        elif len(starts) > 1:
            frame.at[position, "index_ambiguous"] = True

    event_evidence: dict[str, tuple[str, float, str]] = {}
    for event, group in frame[frame.event.ne("")].groupby("event", sort=False):
        first = group.sort_values("curing").iloc[0]
        first_date = first.curing.normalize()
        art_values = group.art.astype(str).map(str.strip).unique()
        art = art_values[0] if len(art_values) == 1 else ""
        event_evidence[event] = _evidence_for_event(
            first.machine, first_date, art, len(group), daily, pinholes
        )

    results: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        if row.cls.strip().upper() != "X/":
            category, alarm, reason = "other", np.nan, f"FC60 class {row.cls.strip()}"
        elif not row.event:
            category, alarm, reason = "pending", np.nan, "invalid curing time; event unresolved"
        else:
            category, alarm, reason = event_evidence[row.event]
        if pd.notna(row.curing) and row.curing.floor("min") == pd.Timestamp("2026-09-16 01:44"):
            category = "pending"
            reason = _reason(reason, "2026-09-16 01:44 record held pending")
        if row.source_conflict:
            category = "pending"
            reason = _reason(reason, "conflicting FC60 source rows for machine/barcode")
        if row.invalid_source:
            category = "pending"
            reason = _reason(reason, "invalid FC60 barcode or curing time")
        if row.index_ambiguous:
            category = "pending"
            reason = _reason(reason, "ambiguous machine/barcode match in cycle index")
            time_diff_s = np.nan
        else:
            time_diff_s = row.time_diff_s
            if pd.isna(time_diff_s):
                reason = _reason(reason, "no cycle-index match", reason)
        results.append({
            "machine": row.machine,
            "barcode": row.barcode,
            "curing": row.curing,
            "cls": row.cls,
            "category": category,
            "event": row.event,
            "factory_alarm": alarm,
            "time_diff_s": time_diff_s,
            "reason": reason,
        })
    result = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    result["barcode"] = result["barcode"].astype("string")
    result["curing"] = pd.to_datetime(result["curing"])
    return result.sort_values(["machine", "curing", "barcode"], na_position="last").reset_index(drop=True)


def reconcile(root: Path, index: pd.DataFrame) -> pd.DataFrame:
    """Return CU215/CU107 FC60 rows with conservative cause, event, and cycle reconciliation."""
    files = sources(Path(root))
    fc_files = [path for path in files if "fc60" in path.name.casefold()]
    daily_path = next(path for path in files if path.name == "Bladder Performance Daily record.xlsx")
    pinhole_path = next(path for path in files if path.name == "Y2026 Small Hole Data.xlsx")
    return _reconcile_tables(
        _read_fc60(fc_files),
        _read_daily(daily_path),
        _read_pinholes(pinhole_path),
        index,
    )
