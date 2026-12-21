"""Local retrospective alignment of audited one-second telemetry."""
import logging
import zipfile
from pathlib import Path

import numpy as np
import pymupdf as pdf
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from capsule_leak_pred.data import raw_io

LOG = logging.getLogger(__name__)


def labels(folder: Path) -> dict:
    """Read FC60 class by cavity and barcode."""
    with zipfile.ZipFile(next(folder.glob("FC60*.xlsx"))) as book:
        sheet = raw_io._workbook_sheet_paths(book)[0]
        strings = raw_io.parse_shared_strings(book)
        rows = raw_io._iter_worksheet_rows(book, sheet, strings)
        return {(r[8], int(r[0])): 1 if r.get(6) == "X/" else -1
                for n, r in rows if r.get(0, "").isdigit() and 8 in r}


def read_channels(path: Path, machine: str, cfg: dict) -> dict:
    """Read raw values by tag. Audit guarantees contiguous 1 s rows per tag."""
    tags = {f"{machine}_CU_{suffix}": k for k, suffix in cfg["tags"].items()}
    pieces = {k: [] for k in tags.values()}
    reader = csv.open_csv(
        path, read_options=csv.ReadOptions(skip_rows=1, block_size=8 << 20),
        convert_options=csv.ConvertOptions(
            include_columns=["Tag", "QualityState", "Value"],
            column_types={k: pa.string() for k in ["Tag", "QualityState", "Value"]}),
    )
    for block in reader:
        for tag in block[0].unique().to_pylist():
            if tag not in tags:
                continue
            key = tags[tag]
            part = block.filter(pc.equal(block[0], tag))
            valid = pc.and_(pc.equal(part[1], "Good"), pc.not_equal(part[2], ""))
            vals = pc.if_else(valid, part[2], None)
            typ = pa.float64() if key == "barcode" else pa.float32()
            pieces[key].append(pc.cast(vals, typ).to_numpy(zero_copy_only=False))
    channels = {k: np.concatenate(v) for k, v in pieces.items() if v}
    assert all(len(v) == cfg["seconds"] for v in channels.values())
    return channels


def align(d: np.lib.npyio.NpzFile, cfg: dict) -> dict:
    """Match a sustained pressure release to the preceding barcode start."""
    p, ids, y = d["pressure"], d["starts"], d["y"]
    cut = cfg["pressure_threshold_bar"]
    crossings = np.flatnonzero((p[:-1] >= cut) & (p[1:] < cut)) + 1
    crosses = crossings[(crossings > cfg["before"] + cfg["onset_search"]) &
                        (crossings < len(p) - cfg["after"])]
    refs = np.median(p[crosses[:, None] + np.arange(*cfg["baseline_offsets"])], axis=1)
    ramp = np.arange(-cfg["onset_search"], 1)
    onset = crosses + ramp[(p[crosses[:, None] + ramp] <=
                            refs[:, None] - cfg["exhaust_drop_bar"]).argmax(axis=1)]
    idx = ids.searchsorted(onset, side="right") - 1
    low, high = cfg["cross_seconds"]
    delay = onset - ids[idx]
    valid = ((idx >= 0) & (delay >= low) & (delay <= high) &
             (refs >= cfg["plateau_bar"]) & (p[crosses + 10] < cut))
    idx, take = np.unique(idx[valid], return_index=True)
    anchors = onset[valid][take]
    t = np.arange(-cfg["before"], cfg["after"] + 1)
    rows = anchors[:, None] + t
    result = {k: d[k][rows] if k in d else np.full(rows.shape, np.nan, dtype="f4")
              for k in ("temp", "pressure", "valve")}
    result.update(t=t, label=y[idx], start=ids[idx] - anchors,
                  date=(np.datetime64(cfg["origin"]) + anchors.astype("timedelta64[s]")).astype(str))
    return result


def rgb(hex_color: str) -> tuple:
    """Map a six-digit color to PDF fill components."""
    return tuple(v / 255 for v in bytes.fromhex(hex_color))


def draw_page(folder: Path, mc: str, seq: int, rec: dict, i: int, cfg: dict) -> None:
    """Render an aligned cycle with retrospective neighboring control envelopes."""
    ink, grey, blue, rust, shade, grid = map(rgb, (
        "14344B", "506578", "28648D", "BB471A", "DCEAF2", "D2DBE2"))
    doc = pdf.open()
    page = doc.new_page(width=1600, height=1040)
    fonts = [pdf.Font(fontfile=str(Path(cfg["font_dir"]) / name)) for name in cfg["font_names"]]
    for j, font in enumerate(fonts):
        page.insert_font(fontname=f"yh{j}", fontbuffer=font.buffer)

    def text(x: float, y: float, s: str, size: int = 20, color: tuple = ink,
             bold: int = 0, anchor: float = 0) -> None:
        """Place baseline-aligned Chinese text."""
        x -= anchor * fonts[bold].text_length(s, fontsize=size)
        page.insert_text((x, y), s, fontname=f"yh{bold}", fontsize=size, color=color)

    t, start = rec["t"], rec["start"]
    ref = np.flatnonzero((rec["label"] == 0) &
                         (np.abs(start-start[i]) <= cfg["max_delay_difference"]) &
                         np.isfinite(rec["temp"]).all(axis=1) &
                         np.isfinite(rec["pressure"]).all(axis=1))
    dt = rec["date"].astype("datetime64[s]").astype(int)
    ref = ref[np.argsort(np.abs(dt[ref] - dt[i]))[:cfg["neighbors"]]]
    assert len(ref) > 0
    stamp = rec["date"][i].replace("T", " ")
    text(68, 70, f"{mc}   /   异常候选胎 {seq:02d}", 38, ink, 1)
    text(1532, 66, f"排气起点估计时间   {stamp}", 24, grey, 0, 1)
    text(68, 126, "硫化全周期", 29, ink, 1)
    text(880, 126, "排气阶段局部放大", 29, ink, 1)
    for x, c, label in [(70, rust, "候选胎"), (282, blue, "参考中位数"), (542, shade, "参考范围（第 10 至 90 百分位）")]:
        page.draw_line((x, 172), (x+44, 172), color=c, width=13 if c==shade else 4)
        text(x+57, 179, label)
    text(1532, 179, f"同机台相近周期参考胎   {len(ref)} 条", 21, grey, 0, 1)
    channels = [("temp", "检漏温度（℃）"), ("pressure", "胶囊实测压力（bar）")]
    if np.isfinite(rec["valve"][i]).any():
        channels.append(("valve", "进气阀开度（%）"))
    for row, (key, title) in enumerate(channels):
        y = 243 + row * (660 / len(channels))
        h = 660 / len(channels) - 73
        vals = rec[key]
        band = np.nanpercentile(vals[ref], cfg["reference_percentiles"], axis=0)
        for col, (lo, hi) in enumerate([(int(start[i]), cfg["zoom"][1]), cfg["zoom"]]):
            x, w = (130, 654) if not col else (944, 583)
            use = (t >= lo) & (t <= hi)
            obs = np.vstack((band[:, use], vals[i, use]))
            unit = 5 if key == "temp" else (2 if key == "pressure" else 10)
            ymin = np.floor(np.nanmin(obs)/unit)*unit
            ymax = max(ymin+unit, np.ceil(np.nanmax(obs)/unit)*unit)
            if key == "temp" and ymax-ymin < 10:
                ymax += 5
            xx = x+w*(t[use]-lo)/(hi-lo)
            yy = y+h*(ymax-obs)/(ymax-ymin)
            zero = x-w*lo/(hi-lo)
            text(x, y-12, title, 19, grey)
            for u in [0, .5, 1]:
                page.draw_line((x, y+u*h), (x+w, y+u*h), color=grid, width=1)
                text(x-12, y+u*h+6, f"{ymax-u*(ymax-ymin):g}", 17, grey, 0, 1)
            for n in ([lo, -400, -200, 0, hi] if not col else range(lo, hi+1, 20)):
                text(x+w*(n-lo)/(hi-lo), y+h+24, str(n), 17, grey, 0, .5)
            assert np.isfinite(yy).all(), (mc, seq, key)
            poly = list(zip(xx, yy[0])) + list(zip(xx[::-1], yy[2, ::-1]))
            page.draw_polyline(poly, fill=shade, color=None, closePath=True)
            page.draw_line((zero, y), (zero, y+h), color=grey, width=1.5, dashes="[5 4]")
            for z, c in [(1, blue), (3, rust)]:
                page.draw_polyline(list(zip(xx, yy[z])), color=c, width=2.7, lineJoin=1)
    text(800, 914, "相对排气起点的时间（秒）    虚线为根据实测压力主降沿估计的起点，左图从条码切换时刻开始。", 21, ink, 0, .5)
    text(68, 962, "参考胎取自同机台时间最邻近、周期长度相近且未见 FC60 标签的记录。候选胎由 X/ 报废记录匹配，尚未逐胎确认泄漏。", 20, grey)
    note = "本机未提供进气阀记录。" if len(channels) == 2 else ""
    text(68, 1003, note+"右图包括排气前后过程，未标定排气结束时刻。导出间隔为 1 秒，连续相同读数可能来自保持值。", 20, grey)
    page.get_pixmap(matrix=pdf.Matrix(1.4, 1.4)).save(folder / f"{mc}_{seq:02d}.png")
    doc.close()


def run(root: Path, cfg: dict) -> None:
    """Prepare one machine at a time."""
    dest = root / cfg["interim"]
    dest.mkdir(exist_ok=True, parents=True)
    codes = labels(root / cfg["label_dir"])
    bundle = {}
    for mc in cfg["expected"]:
        path = dest / f"{mc}.npz"
        if not path.exists():
            data = read_channels(next((root / cfg["batch"] / mc).glob("*tags*.csv")), mc, cfg)
            bc = np.nan_to_num(data.pop("barcode"), nan=0).astype(np.int64)
            _, ids = np.unique(bc, return_index=True)
            ids = np.sort(ids[bc[ids] > 0])
            y = np.array([codes.get((mc, v), 0) for v in bc[ids]])
            np.savez(path, starts=ids, y=y, **data)
        with np.load(path) as d:
            result = align(d, cfg)
            y = result["label"]
            LOG.info("%s aligned %d/%d X %d O %d delays %s", mc, len(y), len(d["y"]),
                     sum(y == 1), sum(y == -1), -result["start"][y == 1])
            assert sum(y == 1) == cfg["expected"][mc]
            bundle.update({mc+"_"+k:v for k,v in result.items()})
    np.savez(dest / "traces.npz", **bundle)
    folder = root / cfg["reports"]
    folder.mkdir(exist_ok=True, parents=True)
    for mc in cfg["expected"]:
        rec = {k[len(mc)+1:]:v for k,v in bundle.items() if k.startswith(mc+"_")}
        for seq, i in enumerate(np.flatnonzero(rec["label"] == 1), 1):
            draw_page(folder, mc, seq, rec, i, cfg)
        LOG.info("%s exported %d pages", mc, seq)
