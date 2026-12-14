"""Chronological CU412 shadow benchmark, prefix replay and paired fault injections."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.raw_io import TAG_PRESSURE, TAG_TEMP, TAG_VALVE, _read_channel_cache
from ..models.track_a import (
    HYBRID, MECHANICAL, MULTI, SINGLE, THERMAL, check_calibration,
    fit_rules, predictors, rule_scores,
)
from ..models.track_b import BOUNDARY, distances, fit_boundary, matrix_health
from .step2_diagnostics import split_temporal_regimes
from .step2_figures import _render_svg_to_png, _svg_header

METHODS = (SINGLE, MULTI, HYBRID, BOUNDARY)
STRATA = ("Cal-Nov", "Eval-Dec-Pre04", "Eval-Dec-Post04",
          "Warmup-Blind", "Post-Warmup")


def strata(frame: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    """Return three disjoint time bins and two overlapping operating strata."""
    s = split_temporal_regimes(frame, **cfg["split"])
    masks = [s["cal_nov"], s["eval_dec_pre04"], s["eval_dec_post04"],
             s["norm_all"] & s["warmup_blind"], s["norm_all"] & ~s["warmup_blind"]]
    return {key: mask.to_numpy() for key, mask in zip(STRATA, masks, strict=True)}


def sample_curves(starts: np.ndarray, channels: dict, horizon: int) -> np.ndarray:
    """Hold the latest arrived value at or before each integer-second tick."""
    ticks = starts[:, None] + np.arange(horizon + 1)
    curves = []
    for tag in (TAG_TEMP, TAG_PRESSURE, TAG_VALVE):
        data = channels[tag]
        ix = np.searchsorted(data.t_sec.to_numpy(), ticks, side="right") - 1
        if ix.min() < 0:
            raise ValueError("Missing initial historian observation")
        curves.append(data.val.to_numpy()[ix])
    return np.asarray_chkfinite(np.stack(curves, axis=1))


def load_curves(frame: pd.DataFrame, cfg: dict, root: Path) -> np.ndarray:
    """Read the active complete generation directly, with no cache publication."""
    cache = root / cfg["inputs"]["cache"]
    generation = (cache / "CURRENT").read_text(encoding="utf-8").strip()
    manifest = json.loads((cache / generation / "manifest.json").read_text(encoding="utf-8"))
    channels, _ = _read_channel_cache(cache, manifest["cache_key_sha256"])
    return sample_curves(frame.meta_t_cure_start.to_numpy(),
                         channels[cfg["inputs"]["workcenter"]], cfg["online"]["horizon_s"])


def fit_online(frame: pd.DataFrame, curves: np.ndarray, cfg: dict) -> dict:
    """Estimate fixed elapsed-time envelopes using Cal-Nov only."""
    check_calibration(frame, cfg)
    q, o = cfg["rules"]["extreme"], cfg["online"]
    return dict(heat=np.quantile(curves[:, 0], q, axis=0) + o["heat_buffer_c"],
                pressure=np.quantile(curves[:, 1], 1 - q, axis=0) - o["pressure_buffer_bar"],
                valve=np.quantile(curves[:, 2], q, axis=0) + o["valve_buffer_pp"],
                typical=np.median(curves[:, 0], axis=0))


def first_hits(curves: np.ndarray, bounds: dict, o: dict) -> np.ndarray:
    """Return first trailing-run confirmation second per channel, or -1 if absent."""
    t = np.arange(curves.shape[-1])
    mechanical = (t >= o["mechanical_start_s"]) & (t <= o["mechanical_stop_s"])
    tests = [
        (curves[:, 0] > bounds["heat"][t]) & (t >= o["heat_start_s"]),
        (curves[:, 1] < bounds["pressure"][t]) & mechanical,
        (curves[:, 2] > bounds["valve"][t]) & mechanical,
    ]
    hits = []
    for test in tests:
        last_clear = np.maximum.accumulate(np.where(test, -1, t), axis=1)
        sustained = t - last_clear >= o["persistence_s"]
        hits.append(np.where(sustained.any(axis=1), sustained.argmax(axis=1), -1))
    return np.stack(hits, axis=1)


def phase_labels(pressure: np.ndarray, o: dict) -> np.ndarray:
    """Advance proxy phases on observed pressure crossings, without backdating."""
    t = np.arange(len(pressure))
    high = np.minimum.accumulate(np.where(pressure >= o["high_bar"], t, len(t)))
    steady = t >= high + o["cool_s"]
    ramp = np.logical_or.accumulate(steady & (pressure < o["ramp_bar"]))
    hold = np.logical_or.accumulate(ramp & (pressure <= o["mid_bar"]))
    return np.select([hold, ramp, steady, t >= high], ["P3B", "P3A", "P2B", "P2A"], "P1")


def all_scores(x: np.ndarray, cold: np.ndarray, model: dict) -> dict:
    """Score common inputs on both tracks."""
    scores = rule_scores(x, cold, model["rules"])
    scores[BOUNDARY] = distances(x, cold, model["boundary"])
    return scores


def calibrate(frame: pd.DataFrame, curves: np.ndarray, cfg: dict) -> dict:
    """Select by time before any estimation, including online reference curves."""
    mask = pd.to_datetime(frame.meta_start_dt).lt(cfg["split"]["december_cutoff"]).to_numpy()
    cal = frame.loc[mask]
    models = {"online": fit_online(cal, curves[mask], cfg)}
    for k in cfg["windows"]:
        model = dict(rules=fit_rules(cal, k, cfg), boundary=fit_boundary(cal, k, cfg))
        scores = all_scores(*predictors(cal, k, cfg), model)
        model["tails"] = {m: np.quantile(scores[m], cfg["tails"]) for m in METHODS}
        model["threshold"] = {m: model["tails"][m][-1] if m == BOUNDARY else 1.0
                              for m in METHODS}
        models[k] = model
    return models


def max_diff(a: object, b: object) -> float:
    """Compare every nested numeric fit parameter, including per-second bounds."""
    if isinstance(a, dict):
        return max(max_diff(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return max(max_diff(i, j) for i, j in zip(a, b, strict=True))
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def invariance(frame: pd.DataFrame, curves: np.ndarray, cfg: dict, fitted: dict) -> float:
    """Replace every December input row and trace, keeping dates on the holdout side."""
    dec = pd.to_datetime(frame.meta_start_dt).ge(cfg["split"]["december_cutoff"]).to_numpy()
    changed = frame.copy()
    changed.loc[dec] = frame.iloc[np.zeros(dec.sum(), dtype=int)].set_axis(frame.index[dec])
    changed.loc[dec, "meta_start_dt"] = pd.Timestamp(cfg["split"]["post_shift_cutoff"])
    changed.loc[dec, "target_leak"] = 1
    altered = curves.copy()
    altered[dec] = -curves[dec]
    return max_diff(fitted, calibrate(changed, altered, cfg))


def audit_flags(frame: pd.DataFrame, flags: np.ndarray, method: str, k: int,
                channels: np.ndarray, seconds: np.ndarray | None = None) -> pd.DataFrame:
    """Keep all normal triggers with public time and index identifiers only."""
    mask = flags & frame.target_leak.eq(0).to_numpy()
    rows = frame.loc[mask, ["meta_cycle_idx", "meta_start_dt"]].copy()
    rows["method"], rows["K"], rows["channel"] = method, k, channels[mask]
    rows["t_detect_rel_sec"] = pd.NA if seconds is None else seconds[mask]
    return rows


def channel_names(active: np.ndarray, labels: tuple[str, ...]) -> np.ndarray:
    """Preserve simultaneous branch attribution."""
    return np.array(["+".join(name for name, hit in zip(labels, row, strict=True) if hit)
                     for row in active])


def compare(frame: pd.DataFrame, masks: dict, k: int, model: dict, cfg: dict,
            audits: list) -> tuple[list, dict]:
    """Compute per-stratum rates, full-cohort rank and worst-normal margins."""
    x, cold = predictors(frame, k, cfg)
    scores = all_scores(x, cold, model)
    leak = frame.target_leak.eq(1).to_numpy()
    mechanical = (scores["pressure"] > 1) | (scores["valve"] > 1)
    channels = channel_names(np.column_stack([scores[m] > 1 for m in
                                               (MULTI, "pressure", "valve")]),
                             ("Temp-AND", "pressure", "valve"))
    rows = []
    labels = {SINGLE: "P2B", MULTI: "Temp-AND", BOUNDARY: "D2"}
    for name in METHODS:
        score = np.asarray_chkfinite(scores[name])
        threshold = model["threshold"][name]
        alarm = score > threshold
        source = channels if name == HYBRID else np.full(len(x), labels[name])
        audits.append(audit_flags(frame, alarm, name, k, source))
        value = score[leak].item()
        for group, mask in masks.items():
            rows.append(dict(K=k, method=name, stratum=group, n=int(mask.sum()),
                             fp=int(alarm[mask].sum()), fa_per_1000=1000 * alarm[mask].mean(),
                             q99=model["tails"][name][0], q995=model["tails"][name][1],
                             threshold=threshold, leak_score=value, leak_hit=int(value > threshold),
                             leak_rank=1 + int((score > value).sum()),
                             margin_vs_max_normal=value - score[~leak].max(),
                             margin_vs_stratum=value - score[mask].max()))
    fired = scores[HYBRID] > 1
    counters = frame.meta_cycle_idx.isin(cfg["audit_cycles"]).to_numpy()
    return rows, dict(coverage=len(x), cold=int(cold.sum()),
                      counterexamples=dict(zip(frame.meta_cycle_idx[counters].astype(str),
                                               fired[counters].astype(int).tolist(), strict=True)),
                      mechanical_cal_fp=int(mechanical[masks["Cal-Nov"]].sum()),
                      health=matrix_health(model["boundary"]))


def replay(frame: pd.DataFrame, curves: np.ndarray, fit: dict, cfg: dict,
           audits: list) -> tuple[pd.DataFrame, dict]:
    """Replay fixed windows, consulting end timestamps only for retrospective lead."""
    o = cfg["online"]
    hits = first_hits(curves, fit, o)
    t = np.arange(curves.shape[-1])
    first = np.where(hits < 0, len(t), hits).min(axis=1)
    fired = first < len(t)
    sources = channel_names(hits == first[:, None], ("heat", "pressure", "valve"))
    audits.append(audit_flags(frame, fired, "online", 0, sources, first))
    i = np.flatnonzero(frame.target_leak.to_numpy()).item()
    normal = frame.target_leak.eq(0).to_numpy()
    phases = phase_labels(curves[i, 1], o)
    count = np.bincount(first[normal], minlength=len(t)+1)[:-1].cumsum()
    trace = pd.DataFrame(dict(t_rel_sec=t, phase=phases, temp_c=curves[i, 0],
                              heat_limit_c=fit["heat"], pressure_bar=curves[i, 1],
                              pressure_limit_bar=fit["pressure"], valve_pct=curves[i, 2],
                              valve_limit_pct=fit["valve"], heat_active=t >= o["heat_start_s"],
                              mechanical_active=(t >= o["mechanical_start_s"]) &
                                                (t <= o["mechanical_stop_s"]),
                              leak_latched=t >= first[i], cumulative_fp=count,
                              fa_per_1000=1000 * count / normal.sum()))
    end = frame.meta_t_cure_end - frame.meta_t_cure_start
    if end.min() <= t[-1]:
        raise ValueError("Fixed online horizon exceeds observed pulse support")
    summary = dict(normal_n=int(normal.sum()), excluded=0, fp=int(count[-1]),
                   fa_per_1000=float(trace.fa_per_1000.iloc[-1]),
                   t_detect_rel_sec=int(first[i]) if fired[i] else None,
                   phase=str(phases[first[i]]) if fired[i] else None, channel=str(sources[i]),
                   lead_s=float(end.iloc[i] - first[i]) if fired[i] else None,
                   duration_s=float(end.iloc[i]))
    return trace, summary


def stress(frame: pd.DataFrame, mask: np.ndarray, curves: np.ndarray, models: dict,
           cfg: dict) -> pd.DataFrame:
    """Inject paired faults into isolated cycle summaries and 1 s raw prefixes."""
    steady = mask & (frame.meta_cycles_in_run.to_numpy() >= cfg["split"]["early_run_max_cycles"])
    leak = frame.target_leak.eq(1).to_numpy()
    raw = curves[steady]
    s, o = cfg["stress"], cfg["online"]
    start, stop = o["mechanical_start_s"], o["mechanical_stop_s"]
    segment = slice(start, stop + 1)
    dt = np.arange(stop - start + 1)
    heat = np.maximum(curves[leak, 0] - models["online"]["typical"], 0)
    rows = []
    for mode in ("thermal", "pressure", "valve"):
        for level in s[mode]:
            changed = raw.copy()
            if mode == "thermal":
                changed[:, 0, start:] += level * heat[:, start:]
            elif mode == "pressure":
                changed[:, 1, segment] += level * (1 + dt / s["decay_interval_s"])
            else:
                changed[:, 1, segment] += s["valve_sag_bar"]
                valve = changed[:, 2, segment]
                noise = (valve - valve.mean(axis=1, keepdims=True)) / valve.std(axis=1, keepdims=True)
                valve += level * (1 + s["valve_std_fraction"] * noise)
            hits = first_hits(changed, models["online"], o)
            online = (hits >= 0).any(axis=1)
            first = np.where(hits < 0, np.inf, hits).min(axis=1)
            for k in cfg["windows"]:
                x, cold = predictors(frame.loc[steady], k, cfg)
                if mode == "thermal":
                    excess, _ = predictors(frame.loc[leak], k, cfg)
                    x[:, :2] += level * excess[0, :2]
                elif mode == "pressure":
                    x[:, 2] += level
                    x[:, 3] += level / s["decay_interval_s"]
                else:
                    x[:, 2] += s["valve_sag_bar"]
                    x[:, 4] += level
                    x[:, 5] += level * s["valve_std_fraction"]
                scores = all_scores(x, cold, models[k])
                pressure = scores["pressure"] > 1
                valve_alarm = scores["valve"] > 1
                rows.append(dict(K=k, mode=mode, level=level, n=len(x),
                                 temp_and=(scores[MULTI] > 1).mean(),
                                 pressure=pressure.mean(), valve=valve_alarm.mean(),
                                 press_valve_or=(pressure | valve_alarm).mean(),
                                 hybrid=(scores[HYBRID] > 1).mean(),
                                 track_b=(scores[BOUNDARY] > models[k]["threshold"][BOUNDARY]).mean(),
                                 online=online.mean(), online_heat=(hits[:, 0] >= 0).mean(),
                                 online_pressure=(hits[:, 1] >= 0).mean(),
                                 online_valve=(hits[:, 2] >= 0).mean(),
                                 online_median_s=np.median(first[online]) if online.any() else None))
    return pd.DataFrame(rows)


def read_features(cfg: dict, root: Path) -> pd.DataFrame:
    """Load only the required model columns, split flags and timing fields."""
    schema = json.loads((root / cfg["inputs"]["schema"]).read_text(encoding="utf-8"))
    availability = {c["name"]: c["availability"] for c in schema["columns"]}
    if any(not availability[c].startswith("post_pulse") for c in THERMAL + MECHANICAL):
        raise ValueError("Unexpected availability for cycle benchmark inputs")
    cols = ["meta_cycle_idx", "meta_start_dt", "meta_cycles_in_run", "meta_t_cure_start",
            "meta_t_cure_end", "target_leak", "meta_is_post_downtime",
            "meta_is_post_recording_break", "meta_has_unload_bump", "meta_vacuum_capped_by_stop"]
    deltas = [f"{c}__delta_k{k}" for k in cfg["windows"] for c in THERMAL]
    frame = pd.read_parquet(root / cfg["inputs"]["parquet"],
                            columns=cols + THERMAL + MECHANICAL + deltas)
    frame["meta_start_dt"] = pd.to_datetime(frame.meta_start_dt)
    return frame


def numeric(value: object) -> object:
    """Convert NumPy parameters for the reproducibility snapshot."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item()


def run_benchmark(cfg: dict, root: Path, commit: str) -> dict:
    """Fit once by time, check isolation and export the complete benchmark."""
    frame = read_features(cfg, root)
    masks = strata(frame, cfg)
    curves = load_curves(frame, cfg, root)
    models = calibrate(frame, curves, cfg)
    diff = invariance(frame, curves, cfg, models)
    audits, rows, by_window = [], [], {}
    trace, online = replay(frame, curves, models["online"], cfg, audits)
    injected = stress(frame, masks["Eval-Dec-Post04"], curves, models, cfg)
    for k in cfg["windows"]:
        comparison, stats = compare(frame, masks, k, models[k], cfg, audits)
        rows.extend(comparison)
        thermal = injected[(injected.K == k) & (injected["mode"] == "thermal")]
        passing = thermal.loc[thermal.hybrid >= cfg["stress"]["recall_target"], "level"]
        stats["min_thermal_fraction"] = float(passing.min()) if len(passing) else None
        by_window[k] = stats
    comparison = pd.DataFrame(rows)
    leak = frame.loc[frame.target_leak == 1].iloc[0]
    summary = dict(config=cfg, git_head=commit, max_abs_diff=diff,
                   evaluation="CU412 temporal evaluation; December previously explored in Step 2",
                   leak_cycle=int(leak.meta_cycle_idx), leak_time=str(leak.meta_start_dt),
                   counts={key: int(mask.sum()) for key, mask in masks.items()},
                   online=online, windows=by_window, fitted=models)
    out = root / cfg["outputs"]["experiments"]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("track_comparison", comparison), ("online_early_detection_trace", trace),
                        ("stress_test_curves", injected), ("flagged_normal_audit", pd.concat(audits))):
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    summary["figures"] = render_figures(comparison, trace, injected, online, cfg, root)
    (out / "step3_summary.json").write_text(
        json.dumps(summary, indent=2, default=numeric, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def render_figures(table: pd.DataFrame, trace: pd.DataFrame, stress_data: pd.DataFrame,
                   online: dict, cfg: dict, root: Path) -> dict:
    """Render all K, a latched online timeline, and paired recall curves as SVG."""
    plot, out = cfg["plot"], cfg["outputs"]
    colors, ink, grid = plot["colors"], plot["text"], plot["grid"]
    sizes = {}

    def label(x: float, y: float, value: str, size: int = 14,
              color: str = ink, anchor: str = "start") -> None:
        """Place one text label in SVG coordinates."""
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}">{value}</text>')

    def line(x: float, y: float, end: float, bottom: float,
             color: str = grid, width: float = 1) -> None:
        """Draw a rule or bar."""
        svg.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    def save(name: str) -> None:
        """Rasterize this figure and retain its pixel dimensions."""
        path = root / out["figures"] / f'{out["prefix"]}_{name}.png'
        sizes[path.name] = _render_svg_to_png("".join(svg) + "</svg>", path, plot["dpi"])

    windows = cfg["windows"]
    svg = _svg_header(1080, 590, plot["bg"])
    label(30, 38, "CU412    /    Normal false alarms per 1,000 cycles", 24)
    target = plot["target_per_1000"]
    label(30, 68, f"Bars share one scale. Vertical ticks mark the {target} per 1,000 target. "
          "Leak ranks use all cycles.", 15)
    label(32, 111, "Method")
    label(165, 111, "K")
    label(955, 111, "Leak rank")
    scale = 165 / max(target, table[table.stratum.isin(STRATA[:3])].fa_per_1000.max())
    for j, group in enumerate(STRATA[:3]):
        left = 215 + j * 245
        label(left, 111, group, 15)
        line(left + scale * target, 120, left + scale * target, 555, ink)
    for i, method in enumerate(METHODS):
        y = 142 + i * 111
        name = ["Single", "Temp AND", "Hybrid", "Track B"][i]
        label(32, y + 33, name, 17, colors[i])
        line(30, y - 20, 1040, y - 20)
        for k in windows:
            group_rows = table[(table.method == method) & (table.K == k)].set_index("stratum")
            label(165, y + 4, str(k))
            for j, group in enumerate(STRATA[:3]):
                left = 215 + j * 245
                val = group_rows.loc[group, "fa_per_1000"]
                line(left, y, left + val * scale, y, colors[i], 11)
                label(left + 178, y + 4, f"{val:.2f}")
            label(985, y + 4, str(group_rows.leak_rank.iloc[0]))
            y += 32
    save("fig1_track_a_vs_b_benchmark")

    svg = _svg_header(1080, 570, plot["bg"])
    label(30, 36, "CU412    /    Thermal leak and cumulative normal alarms", 23)
    label(30, 67, "Leak temperature", 16, colors[0])
    label(205, 67, "Cal-Nov upper limit", 16, colors[1])
    detect = online["t_detect_rel_sec"]
    if detect is not None:
        label(485, 67, f'{online["phase"]} alert at {detect} s     /     '
              f'{online["lead_s"]:.2f} s before pulse end', 16, ink)
    seconds = trace.t_rel_sec.to_numpy()
    xpos = 85 + seconds * 950 / seconds[-1]
    line(85, 89, 85, 500)
    for i in np.linspace(0, len(seconds)-1, 7, dtype=int):
        label(xpos[i], 523, str(i), anchor="middle")
    label(410, 551, "Elapsed time from cure start (s)", 16)
    label(30, 100, "deg C", 15)
    label(30, 365, "Normal cycles flagged per 1,000", 15)
    for top, bottom, names, unit, palette in [
        (108, 325, ["temp_c", "heat_limit_c"], 10, colors[:2]),
        (383, 500, ["fa_per_1000"], 1, colors[2:3]),
    ]:
        values = trace[names].to_numpy()
        low = np.floor(values.min() / unit) * unit
        high = max(low + unit, np.ceil(values.max() / unit) * unit)
        for tick in np.linspace(low, high, 5):
            yy = bottom - (tick-low) * (bottom-top) / (high-low)
            label(72, yy+4, f"{tick:g}", anchor="end")
            line(85, yy, 1035, yy)
        for j, series in enumerate(values.T):
            yvals = bottom - (series-low) * (bottom-top) / (high-low)
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xpos, yvals, strict=True))
            svg.append(f'<polyline points="{points}" stroke="{palette[j]}" '
                       'stroke-width="2.5" fill="none"/>')
        if detect is not None:
            line(xpos[detect], top, xpos[detect], bottom, ink, 1.5)
    save("fig2_online_early_detection_timeline")

    svg = _svg_header(1080, 500, plot["bg"])
    label(30, 38, "CU412    /    Recall on paired synthetic faults (%)", 23)
    label(30, 68, f"All {stress_data.n.iloc[0]} steady normal cycles after the shift. "
          "Each cluster shows the same injection level.", 15)
    series_names = [f"Hybrid K={k}" for k in windows] + ["Track B (min K recall)", "Online"]
    palette = colors + [ink]
    for j, name in enumerate(series_names):
        left = 65 + 196*j
        line(left, 102, left+15, 102, palette[j], 9)
        label(left+21, 107, name, 14)
    for j, (mode, title) in enumerate([("thermal", "Thermal excess (%)"),
                                       ("pressure", "Pressure drop (bar)"),
                                       ("valve", "Valve increase (pp)")]):
        left = 62 + j * 348
        levels = cfg["stress"][mode]
        for tick in range(0, 101, 25):
            y = 401 - 2.5 * tick
            line(left, y, left + 300, y)
            label(left - 9, y + 4, str(tick), anchor="end")
        for i, level in enumerate(levels):
            group = stress_data[(stress_data["mode"] == mode) & (stress_data.level == level)]
            x = left + (i + 0.5) * 300 / len(levels)
            values = list(group.hybrid) + [group.track_b.min(), group.online.iloc[0]]
            for v, value in enumerate(values):
                xx = x + (v - 2) * 8
                line(xx, 401, xx, 401 - 250 * value, palette[v], 6)
            label(x, 426, f"{level*100 if mode == 'thermal' else level:g}", anchor="middle")
        label(left + 150, 465, title, 16, anchor="middle")
    save("fig3_multi_fault_stress_curves")
    return sizes
