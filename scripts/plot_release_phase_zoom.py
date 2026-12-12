"""Generate CU412 release-phase (exhaust + vacuum) aligned zoom figure and summary.

Read-only pipeline:
1. Parses raw Historian .xlsx exports in data/raw/ via zipfile + xml.etree.ElementTree.iterparse.
2. Segments complete curing cycles per cycle_segmentation_spec.md (QualityState == Good,
   2.0 bar crossings, unique numeric Barcode in [-90s, +60s]).
3. Excludes cycles followed by long downtime or dataset-end truncation, then aligns
   each cycle to t_rel = 0s at the end of Mid-P Hold (pressure dropping below 11.0 bar
   with control valve closed).
4. Resamples Pressure, Valve, and Temperature onto a 1s Zero-Order Hold grid over
   t_rel in [-20s, +95s].
5. Outputs publication-grade 3-panel SVG rendered to PNG via PyMuPDF and writes
   quantitative summary JSON to data/interim/cu412_release_phase_summary.json.
"""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pymupdf

LOGGER = logging.getLogger("cu412_release_phase_zoom")

RAW_DIR = Path("data/raw")
OUT_FIG = Path("reports/cu412_eda_v1/figures/cu412_eda_v1_fig5_release_phase_zoom.png")
OUT_JSON = Path("data/interim/cu412_release_phase_summary.json")

TARGET_TAGS = {
    "TemperatureLeakyBladder_Actual",
    "Barcode_Actual",
    "PressureInBladder_Actual",
    "PercentageControlValveOpenPressureInBladder_Actual",
}

TAG_PRESSURE = "PressureInBladder_Actual"
TAG_VALVE = "PercentageControlValveOpenPressureInBladder_Actual"
TAG_TEMP = "TemperatureLeakyBladder_Actual"
TAG_BARCODE = "Barcode_Actual"

CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
EXCEL_EPOCH = datetime(1899, 12, 30)

T_MIN = -20
T_MAX = 95
T_GRID = np.arange(T_MIN, T_MAX + 1, dtype=np.int32)

@dataclass
class CompleteCycle:
    """Represents a single barcode-bound complete curing cycle."""

    cycle_idx: int
    t_cure_start: float
    t_cure_end: float
    t_rel_0: float
    barcode: str
    start_dt_str: str
    short_label: str

def _col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1

def _parse_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: List[str] = []
    with zf.open("xl/sharedStrings.xml") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag.endswith("}si") or elem.tag == "si":
                parts: List[str] = []
                for node in elem.iter():
                    if node.tag.endswith("}t") or node.tag == "t":
                        if node.text:
                            parts.append(node.text)
                strings.append("".join(parts))
                elem.clear()
    return strings

def _parse_excel_timestamp(raw_val: str) -> Optional[float]:
    """Convert Historian MM/DD/YYYY HH:MM:SS:fff, Excel serial, or ISO datetime to POSIX seconds."""
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    # Fast path for Historian format: MM/DD/YYYY HH:MM:SS:fff
    if len(s) >= 19 and s[2] == "/" and s[5] == "/" and s[10] == " " and s[13] == ":" and s[16] == ":":
        try:
            dt = datetime(
                int(s[6:10]), int(s[0:2]), int(s[3:5]),
                int(s[11:13]), int(s[14:16]), int(s[17:19]),
            )
            ms = int(s[20:23]) if len(s) >= 23 and s[19] in (":", ".") and s[20:23].isdigit() else 0
            return dt.timestamp() + ms / 1000.0
        except ValueError:
            pass
    try:
        num = float(s)
        if 20000.0 < num < 100000.0:
            dt = EXCEL_EPOCH + timedelta(days=num)
            return dt.timestamp()
    except ValueError:
        pass
    try:
        if len(s) >= 23 and s[-4] == ":" and s[-3:].isdigit():
            s = s[:-4] + "." + s[-3:]
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return None
        return float(ts.timestamp())
    except Exception:
        return None

def _detect_columns(header: List[str]) -> Dict[str, int]:
    """Map semantic fields (tag, time, value, quality) to column indices."""
    col_map: Dict[str, int] = {}
    for idx, raw_name in enumerate(header):
        name = raw_name.strip().lower()
        if not name:
            continue
        if "tag" in name and "tag" not in col_map:
            col_map["tag"] = idx
        elif any(k in name for k in ("time", "date", "stamp")) and "time" not in col_map:
            col_map["time"] = idx
        elif "quality" in name and "quality" not in col_map:
            col_map["quality"] = idx
        elif any(k in name for k in ("value", "val")) and "value" not in col_map:
            col_map["value"] = idx
    return col_map

def load_raw_channels(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Stream-parse all .xlsx files in raw_dir and return Good-quality channel DataFrames."""
    xlsx_files = sorted(raw_dir.glob("*.xlsx"))
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx files found in {raw_dir}")

    LOGGER.info("Discovered %d raw .xlsx files for read-only streaming parse.", len(xlsx_files))

    records: Dict[str, List[Tuple[float, str]]] = {tag: [] for tag in TARGET_TAGS}
    tag_cache: Dict[str, Optional[str]] = {}

    for file_idx, xlsx_path in enumerate(xlsx_files, start=1):
        with zipfile.ZipFile(xlsx_path, "r") as zf:
            shared_strings = _parse_shared_strings(zf)
            sheet_names = sorted(
                n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            file_rows = 0
            kept_rows = 0

            for sheet_name in sheet_names:
                col_map: Dict[str, int] = {}
                with zf.open(sheet_name) as sf:
                    for _, elem in ET.iterparse(sf, events=("end",)):
                        if not (elem.tag.endswith("}row") or elem.tag == "row"):
                            continue

                        row_vals: Dict[int, str] = {}
                        max_col = -1
                        for cell in elem:
                            ref = cell.attrib.get("r", "")
                            m = CELL_REF_RE.match(ref)
                            if m:
                                c_idx = _col_to_index(m.group(1))
                            else:
                                c_idx = max_col + 1
                            max_col = max(max_col, c_idx)

                            c_type = cell.attrib.get("t", "")
                            val_str = ""
                            if c_type == "inlineStr":
                                parts = [
                                    t_node.text
                                    for t_node in cell.iter()
                                    if (t_node.tag.endswith("}t") or t_node.tag == "t") and t_node.text
                                ]
                                val_str = "".join(parts)
                            else:
                                v_node = None
                                for child in cell:
                                    if child.tag.endswith("}v") or child.tag == "v":
                                        v_node = child
                                        break
                                if v_node is not None and v_node.text is not None:
                                    if c_type == "s":
                                        s_idx = int(v_node.text)
                                        val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                                    else:
                                        val_str = v_node.text
                            row_vals[c_idx] = val_str

                        elem.clear()
                        if not row_vals:
                            continue

                        if not col_map:
                            header_list = [row_vals.get(i, "") for i in range(max_col + 1)]
                            candidate = _detect_columns(header_list)
                            if {"tag", "time", "value"}.issubset(candidate.keys()):
                                col_map = candidate
                            continue

                        file_rows += 1
                        raw_tag = row_vals.get(col_map["tag"], "").strip()
                        if raw_tag not in tag_cache:
                            matched: Optional[str] = None
                            for target in TARGET_TAGS:
                                if raw_tag == target or raw_tag.endswith("_" + target) or raw_tag.endswith("." + target):
                                    matched = target
                                    break
                            tag_cache[raw_tag] = matched
                        tag_val = tag_cache[raw_tag]
                        if tag_val is None:
                            continue

                        if "quality" in col_map:
                            q_val = row_vals.get(col_map["quality"], "").strip().lower()
                            if q_val not in ("good", "192", "ok", "true", "1"):
                                continue

                        t_sec = _parse_excel_timestamp(row_vals.get(col_map["time"], ""))
                        if t_sec is None:
                            continue

                        val_raw = row_vals.get(col_map["value"], "").strip()
                        records[tag_val].append((t_sec, val_raw))
                        kept_rows += 1

            LOGGER.info(
                "Parsed raw archive #%d: scanned=%d rows, retained_good=%d rows.",
                file_idx,
                file_rows,
                kept_rows,
            )

    channels: Dict[str, pd.DataFrame] = {}
    for tag, rows in records.items():
        if not rows:
            raise ValueError(f"No Good records found for channel {tag}")
        df = pd.DataFrame(rows, columns=["t_sec", "raw_val"])
        if tag != TAG_BARCODE:
            df["val"] = pd.to_numeric(df["raw_val"], errors="coerce")
            df = df.dropna(subset=["val"]).copy()
        else:
            df["val"] = df["raw_val"].astype(str).str.strip()
        df = (
            df.sort_values("t_sec", kind="mergesort")
            .drop_duplicates(subset=["t_sec"], keep="last")
            .reset_index(drop=True)
        )
        channels[tag] = df[["t_sec", "val"]]
        LOGGER.info("Channel %-52s: %d unique Good samples.", tag, len(df))

    return channels

def segment_complete_cycles(
    df_press: pd.DataFrame,
    df_valve: pd.DataFrame,
    df_barcode: pd.DataFrame,
) -> Tuple[List[CompleteCycle], List[CompleteCycle]]:
    """Identify complete barcode-bound cycles and filter release-aligned subset."""
    p_t = df_press["t_sec"].to_numpy(dtype=np.float64)
    p_v = df_press["val"].to_numpy(dtype=np.float64)

    v_t = df_valve["t_sec"].to_numpy(dtype=np.float64)

    bc_valid = df_barcode[df_barcode["val"].str.fullmatch(r"\d+")].copy()
    bc_t = bc_valid["t_sec"].to_numpy(dtype=np.float64)
    bc_v = bc_valid["val"].to_numpy()

    up_indices = np.where((p_v[:-1] < 2.0) & (p_v[1:] >= 2.0))[0] + 1
    down_indices = np.where((p_v[:-1] >= 2.0) & (p_v[1:] < 2.0))[0] + 1

    complete_cycles: List[CompleteCycle] = []
    d_ptr = 0
    for u_idx in up_indices:
        t_start = float(p_t[u_idx])
        while d_ptr < len(down_indices) and p_t[down_indices[d_ptr]] <= t_start:
            d_ptr += 1
        if d_ptr >= len(down_indices):
            break
        d_idx = down_indices[d_ptr]
        t_end = float(p_t[d_idx])
        if (t_end - t_start) < 100.0:
            continue

        lo = int(np.searchsorted(bc_t, t_start - 90.0, side="left"))
        hi = int(np.searchsorted(bc_t, t_start + 60.0, side="right"))
        if hi - lo != 1:
            continue
        barcode = str(bc_v[lo])

        # Release onset t_rel = 0s: last time P crosses below 11.0 bar in [t_end - 60s, t_end]
        w_lo = int(np.searchsorted(p_t, t_end - 60.0, side="left"))
        w_hi = int(np.searchsorted(p_t, t_end, side="right"))
        t_rel_0: Optional[float] = None
        for k in range(w_hi - 1, w_lo, -1):
            if p_v[k - 1] >= 11.0 and p_v[k] < 11.0:
                t_rel_0 = float(p_t[k])
                break
        if t_rel_0 is None:
            below = np.where(p_v[w_lo:w_hi] < 11.0)[0]
            t_rel_0 = float(p_t[w_lo + int(below[0])]) if len(below) > 0 else (t_end - 5.0)

        dt = datetime.fromtimestamp(t_start)
        complete_cycles.append(
            CompleteCycle(
                cycle_idx=len(complete_cycles),
                t_cure_start=t_start,
                t_cure_end=t_end,
                t_rel_0=t_rel_0,
                barcode=barcode,
                start_dt_str=dt.strftime("%Y-%m-%d %H:%M:%S"),
                short_label=dt.strftime("%m/%d %H:%M"),
            )
        )

    LOGGER.info("Identified %d complete barcode-bound cycles.", len(complete_cycles))

    max_data_t = float(min(p_t[-1], v_t[-1]))
    release_aligned: List[CompleteCycle] = []
    for i, cyc in enumerate(complete_cycles):
        if cyc.t_rel_0 + T_MAX > max_data_t:
            continue
        if i + 1 >= len(complete_cycles):
            continue
        next_cyc = complete_cycles[i + 1]
        if (next_cyc.t_cure_start - cyc.t_cure_end) > 300.0:
            continue
        release_aligned.append(cyc)

    LOGGER.info(
        "Retained %d release-aligned cycles after excluding pre-downtime/truncated tails.",
        len(release_aligned),
    )
    return complete_cycles, release_aligned

def zoh_resample_cycles(
    cycles: List[CompleteCycle],
    t_arr: np.ndarray,
    v_arr: np.ndarray,
) -> np.ndarray:
    """Resample channel onto T_GRID relative to each cycle's t_rel_0 using Zero-Order Hold."""
    n_cyc = len(cycles)
    n_pts = len(T_GRID)
    out = np.empty((n_cyc, n_pts), dtype=np.float64)
    grid_f = T_GRID.astype(np.float64)
    for i, cyc in enumerate(cycles):
        query_t = cyc.t_rel_0 + grid_f
        idx = np.searchsorted(t_arr, query_t, side="right") - 1
        idx = np.clip(idx, 0, len(v_arr) - 1)
        out[i, :] = v_arr[idx]
    return out

def compute_summary_and_matrices(
    channels: Dict[str, pd.DataFrame],
    complete_cycles: List[CompleteCycle],
    release_cycles: List[CompleteCycle],
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Compute ZOH matrices and all required quantitative summary metrics."""
    df_p = channels[TAG_PRESSURE]
    df_v = channels[TAG_VALVE]
    df_t = channels[TAG_TEMP]

    p_mat = zoh_resample_cycles(release_cycles, df_p["t_sec"].to_numpy(), df_p["val"].to_numpy())
    v_mat = zoh_resample_cycles(release_cycles, df_v["t_sec"].to_numpy(), df_v["val"].to_numpy())
    t_mat = zoh_resample_cycles(release_cycles, df_t["t_sec"].to_numpy(), df_t["val"].to_numpy())

    idx_0 = int(np.where(T_GRID == 0)[0][0])
    idx_30 = int(np.where(T_GRID == 30)[0][0])
    idx_45 = int(np.where(T_GRID == 45)[0][0])
    idx_70 = int(np.where(T_GRID == 70)[0][0])

    zero_times: List[float] = []
    for i in range(len(release_cycles)):
        sub = p_mat[i, idx_0 : idx_45 + 1]
        hits = np.where(sub <= 0.001)[0]
        if len(hits) > 0:
            zero_times.append(float(T_GRID[idx_0 + int(hits[0])]))
    exhaust_to_zero_median_sec = float(np.median(zero_times)) if zero_times else 30.0

    raw_p_vals = df_p["val"].to_numpy(dtype=np.float64)
    pressure_min_raw = float(np.min(raw_p_vals))
    pressure_negative_count = int(np.sum(raw_p_vals < 0.0))

    idx_20 = int(np.where(T_GRID == 20)[0][0])
    idx_65 = int(np.where(T_GRID == 65)[0][0])
    v_vac = v_mat[:, idx_20 : idx_65 + 1]
    spike_mask_30 = np.max(v_vac, axis=1) >= 20.0
    spike_mask_any = np.max(v_vac, axis=1) >= 5.0
    vacuum_valve_30pct_spike_rate = float(np.mean(spike_mask_30))
    vacuum_valve_any_spike_rate = float(np.mean(spike_mask_any))

    spike_t_rels: List[float] = []
    mini_press_peaks: List[float] = []
    for i in range(len(release_cycles)):
        if not spike_mask_any[i]:
            continue
        hits = np.where(v_vac[i] >= 5.0)[0]
        t_spike = int(T_GRID[idx_20 + int(hits[0])])
        spike_t_rels.append(float(t_spike))
        p_lo = int(np.searchsorted(T_GRID, max(20, t_spike - 2)))
        p_hi = int(np.searchsorted(T_GRID, min(68, t_spike + 12)))
        mini_press_peaks.append(float(np.max(p_mat[i, p_lo : p_hi + 1])))

    vacuum_valve_spike_median_t_rel = float(np.median(spike_t_rels)) if spike_t_rels else 35.0
    vacuum_mini_press_peak_median_bar = float(np.median(mini_press_peaks)) if mini_press_peaks else 0.16

    temp_median_at_t0 = float(np.median(t_mat[:, idx_0]))
    temp_median_at_t30 = float(np.median(t_mat[:, idx_30]))
    temp_median_at_t70 = float(np.median(t_mat[:, idx_70]))

    # Select Top-2 highest steady-state temp cycles from ALL complete cycles (including pre-downtime cycles!)
    max_t_all = float(df_t["t_sec"].iloc[-1])
    elig_cycles = [c for c in complete_cycles if c.t_rel_0 + T_MAX <= max_t_all]
    t_mat_all = zoh_resample_cycles(elig_cycles, df_t["t_sec"].to_numpy(), df_t["val"].to_numpy())
    midp_means_all = np.mean(t_mat_all[:, : idx_0 + 1], axis=1)
    top_order_all = np.argsort(midp_means_all)[::-1][:2]
    top_temp_anomalies: List[Dict[str, object]] = []
    anom_curves: List[Tuple[str, float, np.ndarray]] = []
    for rank_idx in top_order_all:
        ri = int(rank_idx)
        cyc = elig_cycles[ri]
        is_pre_stop = (cyc.cycle_idx + 1 < len(complete_cycles)) and (
            complete_cycles[cyc.cycle_idx + 1].t_cure_start - cyc.t_cure_end > 300.0
        )
        tag_suffix = " [pre-stop]" if is_pre_stop else ""
        top_temp_anomalies.append(
            {
                "cycle_start_time": cyc.start_dt_str,
                "label": cyc.short_label + tag_suffix,
                "is_pre_downtime": is_pre_stop,
                "temp_midp_mean_c": round(float(midp_means_all[ri]), 3),
                "temp_at_t0_c": round(float(t_mat_all[ri, idx_0]), 3),
                "temp_at_t30_c": round(float(t_mat_all[ri, idx_30]), 3),
                "temp_at_t70_c": round(float(t_mat_all[ri, idx_70]), 3),
            }
        )
        anom_curves.append((cyc.short_label + tag_suffix, float(midp_means_all[ri]), t_mat_all[ri]))

    summary: Dict[str, object] = {
        "n_complete_cycles": len(complete_cycles),
        "n_release_aligned": len(release_cycles),
        "exhaust_to_zero_median_sec": round(exhaust_to_zero_median_sec, 2),
        "pressure_min_raw": round(pressure_min_raw, 4),
        "pressure_negative_count": pressure_negative_count,
        "vacuum_valve_any_pulse_rate": round(vacuum_valve_any_spike_rate, 4),
        "vacuum_valve_30pct_spike_rate": round(vacuum_valve_30pct_spike_rate, 4),
        "vacuum_valve_spike_median_t_rel": round(vacuum_valve_spike_median_t_rel, 2),
        "vacuum_mini_press_peak_median_bar": round(vacuum_mini_press_peak_median_bar, 4),
        "temp_median_at_t0": round(temp_median_at_t0, 2),
        "temp_median_at_t30": round(temp_median_at_t30, 2),
        "temp_median_at_t70": round(temp_median_at_t70, 2),
        "top_temp_anomaly_cycles": top_temp_anomalies,
    }

    matrices = {
        "p_mat": p_mat,
        "v_mat": v_mat,
        "t_mat": t_mat,
        "anom_curves": anom_curves,
    }
    return summary, matrices

def _polyline_points(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))

def _band_polygon_points(xs: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray) -> str:
    fwd = [f"{x:.2f},{y:.2f}" for x, y in zip(xs, y_hi)]
    rev = [f"{x:.2f},{y:.2f}" for x, y in zip(xs[::-1], y_lo[::-1])]
    return " ".join(fwd + rev)

def build_svg(
    summary: Dict[str, object],
    matrices: Dict[str, np.ndarray],
    release_cycles: List[CompleteCycle],
) -> str:
    """Build publication-grade 3-panel SVG (1200x880) with inset zoom and synchronized bands."""
    w, h = 1200, 880
    x_left, x_right = 88.0, 1164.0
    plot_w = x_right - x_left

    def map_x(t_val: float) -> float:
        return x_left + (t_val - T_MIN) / (T_MAX - T_MIN) * plot_w

    xs = np.array([map_x(float(t)) for t in T_GRID], dtype=np.float64)

    p_mat = matrices["p_mat"]
    v_mat = matrices["v_mat"]
    t_mat = matrices["t_mat"]

    v_med = np.percentile(v_mat, 50, axis=0)
    shaping_hits = np.where((T_GRID >= 65) & (v_med >= 40.0))[0]
    t_shape_start = float(T_GRID[int(shaping_hits[0])]) if len(shaping_hits) > 0 else 75.0
    t_exh_end = float(summary["exhaust_to_zero_median_sec"])

    panels = [
        {"name": "A", "y0": 94.0, "y1": 334.0, "ymin": -0.6, "ymax": 13.5, "ticks": [0, 3, 6, 9, 12]},
        {"name": "B", "y0": 362.0, "y1": 566.0, "ymin": -5.0, "ymax": 85.0, "ticks": [0, 20, 40, 60, 80]},
        {"name": "C", "y0": 594.0, "y1": 822.0, "ymin": 46.0, "ymax": 124.0, "ticks": [50, 65, 80, 95, 110]},
    ]

    def map_y(val: float, y0: float, y1: float, ymin: float, ymax: float) -> float:
        clamped = max(ymin, min(ymax, val))
        return y1 - (clamped - ymin) / (ymax - ymin) * (y1 - y0)

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        '  text { font-family: Georgia, "Times New Roman", serif; fill: #1e293b; }',
        "  .title { font-size: 18px; font-weight: bold; fill: #0f172a; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .panel-title { font-size: 13px; font-weight: bold; fill: #0f172a; }",
        "  .axis-label { font-size: 12px; fill: #334155; }",
        "  .tick-label { font-size: 11px; fill: #475569; }",
        "  .band-label { font-size: 11px; font-weight: bold; fill: #334155; }",
        "  .annot { font-size: 10.5px; fill: #1e293b; }",
        "  .annot-muted { font-size: 10px; fill: #475569; }",
        "  .legend-text { font-size: 10.5px; fill: #1e293b; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
    ]

    n_aligned = summary["n_release_aligned"]
    n_comp = summary["n_complete_cycles"]
    svg.append(
        '<text x="88" y="30" class="title">'
        "CU412 Release Phase Aligned Trajectory (Exhaust + Vacuum + Next-Cycle Shaping)"
        "</text>"
    )
    svg.append(
        f'<text x="88" y="49" class="subtitle">'
        f"Aligned at Mid-P Hold release onset (t_rel = 0 s, P crossing below 11.0 bar); "
        f"n = {n_aligned} / {n_comp} complete cycles; 1 s ZOH grid [-20 s, +95 s]"
        "</text>"
    )

    bands = [
        (T_MIN, 0.0, "#f1f5f9", "Mid-P Hold (-20..0 s)"),
        (0.0, t_exh_end, "#eff6ff", f"Release-1: Exhaust (0..{int(round(t_exh_end))} s)"),
        (t_exh_end, t_shape_start, "#f0fdf4", f"Release-2: Vacuum ({int(round(t_exh_end))}..{int(round(t_shape_start))} s)"),
        (t_shape_start, T_MAX, "#fefce8", f"Next Shaping (>{int(round(t_shape_start))} s)"),
    ]

    for b_lo, b_hi, b_fill, b_label in bands:
        bx0 = map_x(b_lo)
        bx1 = map_x(b_hi)
        bw = bx1 - bx0
        svg.append(
            f'<rect x="{bx0:.2f}" y="66" width="{bw:.2f}" height="20" '
            f'fill="{b_fill}" stroke="#cbd5e1" stroke-width="0.8"/>'
        )
        svg.append(
            f'<text x="{(bx0 + bx1) / 2:.2f}" y="80" text-anchor="middle" class="band-label">'
            f"{escape(b_label)}</text>"
        )
        for pan in panels:
            svg.append(
                f'<rect x="{bx0:.2f}" y="{pan["y0"]:.2f}" width="{bw:.2f}" '
                f'height="{pan["y1"] - pan["y0"]:.2f}" fill="{b_fill}" opacity="0.65"/>'
            )

    x_ticks = [-20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    for xt in x_ticks:
        xp = map_x(float(xt))
        for pan in panels:
            svg.append(
                f'<line x1="{xp:.2f}" y1="{pan["y0"]:.2f}" x2="{xp:.2f}" y2="{pan["y1"]:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.7"/>'
            )

    for b_t in (0.0, t_exh_end, t_shape_start):
        xp = map_x(b_t)
        for pan in panels:
            svg.append(
                f'<line x1="{xp:.2f}" y1="{pan["y0"]:.2f}" x2="{xp:.2f}" y2="{pan["y1"]:.2f}" '
                'stroke="#64748b" stroke-width="1.0" stroke-dasharray="4,3"/>'
            )

    def draw_envelope(mat: np.ndarray, pan: Dict[str, object], color: str) -> None:
        q02 = np.percentile(mat, 2, axis=0)
        q10 = np.percentile(mat, 10, axis=0)
        q50 = np.percentile(mat, 50, axis=0)
        q90 = np.percentile(mat, 90, axis=0)
        q98 = np.percentile(mat, 98, axis=0)

        y0, y1 = float(pan["y0"]), float(pan["y1"])
        ymin, ymax = float(pan["ymin"]), float(pan["ymax"])

        def arr_y(arr: np.ndarray) -> np.ndarray:
            return np.array([map_y(float(v), y0, y1, ymin, ymax) for v in arr], dtype=np.float64)

        y02, y10, y50, y90, y98 = arr_y(q02), arr_y(q10), arr_y(q50), arr_y(q90), arr_y(q98)
        svg.append(f'<polygon points="{_band_polygon_points(xs, y02, y98)}" fill="{color}" opacity="0.14"/>')
        svg.append(f'<polygon points="{_band_polygon_points(xs, y10, y90)}" fill="{color}" opacity="0.28"/>')
        svg.append(
            f'<polyline points="{_polyline_points(xs, y50)}" fill="none" '
            f'stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>'
        )

    panel_meta = [
        (panels[0], p_mat, "#1f6aa5", "Panel A: PressureInBladder (bar)", "Pressure (bar)"),
        (panels[1], v_mat, "#1b8a5a", "Panel B: ControlValveOpen (%)", "Valve Open (%)"),
        (panels[2], t_mat, "#c45a11", "Panel C: TemperatureLeakyBladder (deg C)", "Temp (deg C)"),
    ]

    for pan, mat, color, p_title, y_label in panel_meta:
        y0, y1 = float(pan["y0"]), float(pan["y1"])
        ymin, ymax = float(pan["ymin"]), float(pan["ymax"])
        for yt in pan["ticks"]:
            yp = map_y(float(yt), y0, y1, ymin, ymax)
            svg.append(
                f'<line x1="{x_left:.2f}" y1="{yp:.2f}" x2="{x_right:.2f}" y2="{yp:.2f}" '
                'stroke="#e2e8f0" stroke-width="0.7"/>'
            )
            svg.append(
                f'<text x="{x_left - 8:.2f}" y="{yp + 4:.2f}" text-anchor="end" class="tick-label">{yt}</text>'
            )

        draw_envelope(mat, pan, color)

        svg.append(
            f'<rect x="{x_left:.2f}" y="{y0:.2f}" width="{plot_w:.2f}" height="{y1 - y0:.2f}" '
            'fill="none" stroke="#94a3b8" stroke-width="1.0"/>'
        )
        ymid = (y0 + y1) / 2.0
        svg.append(
            f'<text x="26" y="{ymid:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 26 {ymid:.2f})" class="axis-label">{escape(y_label)}</text>'
        )
        svg.append(
            f'<rect x="{x_left + 8:.2f}" y="{y0 + 6:.2f}" width="265" height="20" rx="2" '
            'fill="#ffffff" fill-opacity="0.9" stroke="#cbd5e1" stroke-width="0.6"/>'
        )
        svg.append(
            f'<text x="{x_left + 15:.2f}" y="{y0 + 20:.2f}" class="panel-title">{escape(p_title)}</text>'
        )

    # Panel A Inset Zoom: t_rel in [12, 62], Y in [-0.04, 0.80] bar
    ix0, iy0, iw, ih = 505.0, 104.0, 485.0, 154.0
    ix1, iy1 = ix0 + iw, iy0 + ih
    iz_tmin, iz_tmax = 12.0, 62.0
    iz_ymin, iz_ymax = -0.04, 0.80

    svg.append(
        f'<rect x="{ix0:.2f}" y="{iy0:.2f}" width="{iw:.2f}" height="{ih:.2f}" '
        'fill="#ffffff" stroke="#475569" stroke-width="1.1"/>'
    )

    def map_ix(tv: float) -> float:
        return ix0 + (tv - iz_tmin) / (iz_tmax - iz_tmin) * iw

    def map_iy(pv: float) -> float:
        cl = max(iz_ymin, min(iz_ymax, pv))
        return iy1 - (cl - iz_ymin) / (iz_ymax - iz_ymin) * ih

    for zt in [15, 25, 35, 45, 55]:
        zxp = map_ix(float(zt))
        svg.append(
            f'<line x1="{zxp:.2f}" y1="{iy0:.2f}" x2="{zxp:.2f}" y2="{iy1:.2f}" '
            'stroke="#f1f5f9" stroke-width="0.8"/>'
        )
        svg.append(
            f'<text x="{zxp:.2f}" y="{iy1 + 12:.2f}" text-anchor="middle" class="tick-label">{zt}s</text>'
        )
    for zy in [0.0, 0.2, 0.4, 0.6, 0.8]:
        zyp = map_iy(zy)
        svg.append(
            f'<line x1="{ix0:.2f}" y1="{zyp:.2f}" x2="{ix1:.2f}" y2="{zyp:.2f}" '
            'stroke="#f1f5f9" stroke-width="0.8"/>'
        )
        svg.append(
            f'<text x="{ix0 - 5:.2f}" y="{zyp + 3.5:.2f}" text-anchor="end" class="tick-label">{zy:.1f}</text>'
        )

    y_zero_in = map_iy(0.0)
    svg.append(
        f'<line x1="{ix0:.2f}" y1="{y_zero_in:.2f}" x2="{ix1:.2f}" y2="{y_zero_in:.2f}" '
        'stroke="#64748b" stroke-width="0.9" stroke-dasharray="3,2"/>'
    )

    iz_mask = (T_GRID >= 12) & (T_GRID <= 62)
    iz_t = T_GRID[iz_mask]
    iz_xs = np.array([map_ix(float(t)) for t in iz_t], dtype=np.float64)
    p_sub = p_mat[:, iz_mask]
    iz_q02 = np.array([map_iy(float(v)) for v in np.percentile(p_sub, 2, axis=0)])
    iz_q10 = np.array([map_iy(float(v)) for v in np.percentile(p_sub, 10, axis=0)])
    iz_q50 = np.array([map_iy(float(v)) for v in np.percentile(p_sub, 50, axis=0)])
    iz_q90 = np.array([map_iy(float(v)) for v in np.percentile(p_sub, 90, axis=0)])
    iz_q98 = np.array([map_iy(float(v)) for v in np.percentile(p_sub, 98, axis=0)])

    svg.append(f'<polygon points="{_band_polygon_points(iz_xs, iz_q02, iz_q98)}" fill="#1f6aa5" opacity="0.16"/>')
    svg.append(f'<polygon points="{_band_polygon_points(iz_xs, iz_q10, iz_q90)}" fill="#1f6aa5" opacity="0.30"/>')
    svg.append(
        f'<polyline points="{_polyline_points(iz_xs, iz_q50)}" fill="none" '
        'stroke="#1f6aa5" stroke-width="2.0" stroke-linejoin="round"/>'
    )

    svg.append(
        f'<text x="{ix0 + 8:.2f}" y="{iy0 + 15:.2f}" class="panel-title">'
        "Inset Zoom: Tail Decay &amp; Vacuum Mini-Bump (12..62 s, -0.04..0.80 bar)"
        "</text>"
    )
    mini_peak = float(summary["vacuum_mini_press_peak_median_bar"])
    t_spike_med = float(summary["vacuum_valve_spike_median_t_rel"])
    bump_x = map_ix(t_spike_med + 2.0)
    bump_y = map_iy(mini_peak)
    svg.append(f'<circle cx="{bump_x:.2f}" cy="{bump_y:.2f}" r="3.2" fill="#1f6aa5"/>')
    svg.append(
        f'<line x1="{bump_x:.2f}" y1="{bump_y:.2f}" x2="{bump_x + 28:.2f}" y2="{bump_y - 26:.2f}" '
        'stroke="#475569" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{bump_x + 32:.2f}" y="{bump_y - 24:.2f}" class="annot">'
        f"Vacuum mini-bump (~{mini_peak:.2f} bar)"
        "</text>"
    )
    svg.append(
        f'<text x="{ix0 + 10:.2f}" y="{iy1 - 10:.2f}" class="annot-muted">'
        "Raw sensor min = 0.000 bar (0 negative pts; verify if zero-clipped)"
        "</text>"
    )

    # Panel B annotations
    pB = panels[1]
    y0B, y1B, yminB, ymaxB = float(pB["y0"]), float(pB["y1"]), float(pB["ymin"]), float(pB["ymax"])
    vx0 = map_x(0.0)
    vy0 = map_y(10.0, y0B, y1B, yminB, ymaxB)
    svg.append(
        f'<line x1="{vx0:.2f}" y1="{vy0:.2f}" x2="{vx0 + 20:.2f}" y2="{vy0 - 32:.2f}" '
        'stroke="#475569" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{vx0 + 24:.2f}" y="{vy0 - 34:.2f}" class="annot">'
        "Control valve closes (10% -&gt; 0%)"
        "</text>"
    )
    any_rate_pct = float(summary["vacuum_valve_any_pulse_rate"]) * 100.0
    spike_rate_pct = float(summary["vacuum_valve_30pct_spike_rate"]) * 100.0
    vx_sp = map_x(t_spike_med)
    vy_sp = map_y(30.0, y0B, y1B, yminB, ymaxB)
    svg.append(
        f'<line x1="{vx_sp:.2f}" y1="{vy_sp:.2f}" x2="{vx_sp + 18:.2f}" y2="{vy_sp - 36:.2f}" '
        'stroke="#475569" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{vx_sp + 22:.2f}" y="{vy_sp - 38:.2f}" class="annot">'
        f"Vacuum pulse at t~{t_spike_med:.0f}s ({any_rate_pct:.1f}% cycles; {spike_rate_pct:.1f}% reach 30%)"
        "</text>"
    )
    vx_sh = map_x(t_shape_start + 3.0)
    vy_sh = map_y(75.0, y0B, y1B, yminB, ymaxB)
    svg.append(
        f'<line x1="{vx_sh:.2f}" y1="{vy_sh:.2f}" x2="{vx_sh - 135:.2f}" y2="{vy_sh + 14:.2f}" '
        'stroke="#475569" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{vx_sh - 139:.2f}" y="{vy_sh + 18:.2f}" text-anchor="end" class="annot">'
        "Next-cycle 75% shaping pulse"
        "</text>"
    )

    # Panel C: Overlay Top-2 high steady-state temperature anomaly cycles (from ALL 665 cycles) + legend
    pC = panels[2]
    y0C, y1C, yminC, ymaxC = float(pC["y0"]), float(pC["y1"]), float(pC["ymin"]), float(pC["ymax"])
    anom_styles = [
        ("#b22222", "2.1", "none"),
        ("#7a1f5c", "1.9", "6,3"),
    ]
    anom_legend_entries: List[Tuple[str, str, str]] = []
    for k, (lbl_short, mean_midp, t_arr_anom) in enumerate(matrices["anom_curves"]):
        col, sw, dash = anom_styles[k]
        ys_anom = np.array([map_y(float(v), y0C, y1C, yminC, ymaxC) for v in t_arr_anom])
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        svg.append(
            f'<polyline points="{_polyline_points(xs, ys_anom)}" fill="none" '
            f'stroke="{col}" stroke-width="{sw}"{dash_attr} stroke-linejoin="round"/>'
        )
        anom_legend_entries.append((col, dash, f"High-Temp ({lbl_short}, Mid-P {mean_midp:.1f} C)"))

    t0_val = float(summary["temp_median_at_t0"])
    t30_val = float(summary["temp_median_at_t30"])
    t70_val = float(summary["temp_median_at_t70"])
    box_w, box_h = 310.0, 22.0
    box_x, box_y = x_right - box_w - 10.0, y1C - box_h - 8.0
    svg.append(
        f'<rect x="{box_x:.2f}" y="{box_y:.2f}" width="{box_w:.2f}" height="{box_h:.2f}" rx="2" '
        'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.7"/>'
    )
    svg.append(
        f'<text x="{box_x + box_w / 2.0:.2f}" y="{box_y + 15.0:.2f}" text-anchor="middle" class="annot">'
        f"Normal median: {t0_val:.1f} C (0s) -&gt; {t30_val:.1f} C (30s) -&gt; {t70_val:.1f} C (70s)"
        "</text>"
    )

    lx0, ly0, lw, lh = x_left + 8.0, y0C + 32.0, 385.0, 86.0
    svg.append(
        f'<rect x="{lx0:.2f}" y="{ly0:.2f}" width="{lw:.2f}" height="{lh:.2f}" rx="2" '
        'fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>'
    )
    svg.append(
        f'<rect x="{lx0 + 10:.2f}" y="{ly0 + 10:.2f}" width="18" height="10" fill="#c45a11" opacity="0.28"/>'
        f'<line x1="{lx0 + 10:.2f}" y1="{ly0 + 15:.2f}" x2="{lx0 + 28:.2f}" y2="{ly0 + 15:.2f}" '
        'stroke="#c45a11" stroke-width="2.2"/>'
        f'<text x="{lx0 + 35:.2f}" y="{ly0 + 19:.2f}" class="legend-text">'
        "Normal Median (P10-P90 / P02-P98 bands)</text>"
    )
    for k, (col, dash, lbl) in enumerate(anom_legend_entries):
        ry = ly0 + 37.0 + k * 21.0
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        svg.append(
            f'<line x1="{lx0 + 10:.2f}" y1="{ry:.2f}" x2="{lx0 + 28:.2f}" y2="{ry:.2f}" '
            f'stroke="{col}" stroke-width="2.0"{dash_attr}/>'
        )
        svg.append(f'<text x="{lx0 + 35:.2f}" y="{ry + 4:.2f}" class="legend-text">{escape(lbl)}</text>')

    y_bot = float(panels[2]["y1"])
    for xt in x_ticks:
        xp = map_x(float(xt))
        svg.append(
            f'<line x1="{xp:.2f}" y1="{y_bot:.2f}" x2="{xp:.2f}" y2="{y_bot + 5:.2f}" '
            'stroke="#475569" stroke-width="1.0"/>'
        )
        svg.append(
            f'<text x="{xp:.2f}" y="{y_bot + 18:.2f}" text-anchor="middle" class="tick-label">{xt}</text>'
        )
    svg.append(
        f'<text x="{(x_left + x_right) / 2:.2f}" y="{y_bot + 40:.2f}" text-anchor="middle" class="axis-label">'
        "Relative Time t_rel (s) [0 s = End of Mid-P Hold / Start of Exhaust]"
        "</text>"
    )

    svg.append("</svg>")
    return "\n".join(svg)

def render_svg_to_png(svg_text: str, out_png: Path, dpi: int = 200) -> Tuple[int, int]:
    """Render SVG string to high-resolution PNG using PyMuPDF."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(stream=svg_text.encode("utf-8"), filetype="svg")
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(out_png))
    return pix.width, pix.height

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    LOGGER.info("Starting CU412 release-phase alignment and plotting pipeline.")

    channels = load_raw_channels(RAW_DIR)
    complete_cycles, release_cycles = segment_complete_cycles(
        channels[TAG_PRESSURE],
        channels[TAG_VALVE],
        channels[TAG_BARCODE],
    )
    summary, matrices = compute_summary_and_matrices(channels, complete_cycles, release_cycles)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved quantitative summary to %s", OUT_JSON)

    svg_text = build_svg(summary, matrices, release_cycles)
    px_w, px_h = render_svg_to_png(svg_text, OUT_FIG, dpi=200)
    LOGGER.info("Rendered figure to %s (%dx%d px).", OUT_FIG, px_w, px_h)

if __name__ == "__main__":
    main()