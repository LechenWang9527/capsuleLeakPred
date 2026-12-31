"""T02-B07-R01b Scientific Comparison: 10s-Digital-Trained vs Pure-1s-Lettered-Trained C1 on 16 B-H Presses.

Directly answers whether training `c1.model` on 10s legacy digital presses hurts
1s B-H lettered presses due to cadence/waveform mismatch:
  1. Measures exact feature-distribution shift (10s digital vs 1s B-H) across all
     15 features on both normal and leak checkpoints (e.g., z_max_step_jump, temp_press_lag_s).
  2. Strict 16-fold Leave-One-Machine-Out (LOMO-CV) comparison on ALL 16 B-H 1s presses
     (zero target-machine leakage; same online U2c conformal calibration at alpha=0.005):
       - S1_10s_Digital_Frozen   : Current frozen c1.model (12 digital 10s presses only)
       - S2a_Pure1s_ZeroModel    : Zero training labels (score = z_loc_max, original phys gate)
       - S2b_Pure1s_ZeroDimless  : Zero training labels (score = z_loc_max, 1s gate rise>=2C & z>=3)
       - S3a_Pure1s_LOMO_LGB     : Pure 1s B-H 15-press LOMO LightGBM (0 digital 10s presses!)
       - S3b_Pure1s_LOMO_Dimless : S3a with 1s physical gate (rise>=2C & z_loc>=3.0)
       - S4_Mixed_10s_1s_LOMO    : 12 digital 10s + 15 B-H 1s LOMO LightGBM
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
T02_DIR = ROOT / "experiments/t02_fleet_learning"
B04_DIR = T02_DIR / "b04_high_recall_10pm"
B06_B1_DIR = T02_DIR / "b06_new_press_batch1"
B06_U_DIR = T02_DIR / "b06_universal_calibration"
for p in (str(THIS_DIR), str(T02_DIR), str(B04_DIR), str(B06_B1_DIR), str(B06_U_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_t02_b02_feature_study as study
from evaluate_batch1 import group_events
from prepare_case_replay import rich_lake
from read_case_curves import RUN
from run_b06_r03_batch2_blind import load_fc60_for_batch2, load_small_hole_table
from run_b07_r01_bh16_ablation import BH_16, CACHE_DIR, get_bh16_specs, poisson_ci95_pm
from universal_calibrator import run_online_c1_calibration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOG = logging.getLogger("t02_b07_r01b")

OUT_DIR = ROOT / "experiments/t02_fleet_learning/results/b07_full_cycle_fpam/r01b_10s_vs_1s"
FEAT_NAMES = list(RUN["feature_names"])
ALL_COLS = list(RUN["all_columns"])
FEAT_IDXS_IN_ALL = [ALL_COLS.index(f) for f in FEAT_NAMES]


def load_bh16_cached_with_labels() -> dict[str, dict[str, Any]]:
    """Load blind cached 15-feature checkpoints for all 16 B-H presses and attach post-lock ground truth."""
    specs = get_bh16_specs()
    fc60 = load_fc60_for_batch2(BH_16)
    sh_map = load_small_hole_table(BH_16)
    tgt_pt = pd.read_csv(
        ROOT / "experiments/t02_fleet_learning/results/first_tire_cooling/20261230_111408_screening/targets.csv"
    )[["machine", "cycle_idx", "order"]].drop_duplicates()

    data: dict[str, dict[str, Any]] = {}
    for m in BH_16:
        with np.load(CACHE_DIR / f"{m}_blind_c1_features.npz", allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        n_cyc = len(d["cycle_starts"])
        ep = pd.Timestamp(specs[m]["epoch"])
        dates = (ep + pd.to_timedelta(d["cycle_starts"], unit="s")).strftime("%Y-%m-%d").to_numpy()
        bcs = np.array([str(x).strip() for x in d["cycle_barcode"]], dtype=object)
        roles = np.array([str(x) for x in d["cycle_role"]], dtype=object)

        is_any = np.zeros(n_cyc, dtype=bool)
        is_nonpin = np.zeros(n_cyc, dtype=bool)
        groups: list[list[int]] = []

        if m in ("CUG07", "CUF02", "CUC02"):
            tsub = tgt_pt[tgt_pt["machine"] == m].sort_values("order")
            g = tsub["cycle_idx"].astype(int).tolist()
            for c in g:
                is_any[c] = True
                is_nonpin[c] = True
            groups = [g]
        else:
            m_fc = fc60[fc60["machine"] == m]
            any_bcs = set(m_fc["barcode"])
            x_bcs = set(m_fc.loc[m_fc["cls"] == "X/", "barcode"])
            is_any = np.array([b in any_bcs for b in bcs], dtype=bool)
            # Only evaluate non-pinhole X/ events in eval (and also mark all non-pinhole for training pool!)
            x_cids = np.flatnonzero(np.array([b in x_bcs for b in bcs], dtype=bool))
            all_grps = group_events(x_cids.tolist(), d["cycle_starts"][x_cids].tolist())
            sh_notes = sh_map.get(m, [])
            for g in all_grps:
                d0 = dates[g[0]]
                is_pin = any(x["date"] and abs((pd.Timestamp(d0) - pd.Timestamp(x["date"])).days) <= 1 for x in sh_notes)
                if not is_pin:
                    # Only count eval events in eval groups, and exclude warmup if any
                    ev_g = [c for c in g if roles[c] == "eval"]
                    if ev_g:
                        groups.append(ev_g)
                    for c in g:
                        is_nonpin[c] = True

        d["is_any"] = is_any
        d["is_nonpin"] = is_nonpin
        d["eval_groups"] = groups
        d["split_df"] = pd.DataFrame(dict(
            cycle_idx=np.arange(n_cyc),
            start_s=d["cycle_starts"],
            anchor_s=d["cycle_anchor_s"],
            role=roles,
        ))
        data[m] = d
    return data


def build_1s_train_part(d: dict[str, Any], seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build clean checkpoint training rows (X_15, y, sample_weight) from one 1s B-H press.

    Strictly uses only confirmed non-pinhole leak cycles WITH observable exhaust rise
    (rise >= 2.0C, avoiding labeling 0C zero-signal/pre-charging tires as exhaust positives!)
    plus clean non-leak normal cycles (excluding +-12 cycles buffer around any FC60).
    """
    X = d["X_15"].astype(np.float32)
    rcid = d["row_cycle_idx"].astype(np.int64)
    elig = d["row_eligible"].astype(bool)
    rise = d["row_rise"].astype(np.float32)
    zloc = d["row_z_loc"].astype(np.float32)
    roles = d["cycle_role"].astype(str)
    is_any = d["is_any"]
    is_nonpin = d["is_nonpin"]

    # Exclude +-12 cycles around any FC60 from negatives
    fc_cids = set(np.flatnonzero(is_any).tolist())
    buf = {c + k for c in fc_cids for k in range(-12, 13)}
    in_buf = np.array([int(c) in buf for c in rcid], dtype=bool)
    in_eval_or_cal = np.isin(roles[rcid], ["cal", "eval"])

    # Positives: eligible checkpoints on confirmed non-pinhole leak cycles with real exhaust rise
    pos_mask = is_nonpin[rcid] & elig & (rise >= 2.0) & (zloc >= 2.5)
    # Negatives: eligible checkpoints on clean normal cycles (downsample to keep balanced & fast)
    neg_mask = (~in_buf) & in_eval_or_cal & elig

    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(neg_mask)

    rng = np.random.default_rng(seed)
    # Keep hard negatives (top 2% rise or z_loc) + random sample up to 12,000 negatives per machine
    if len(neg_idx) > 12000:
        hard_thr = float(np.nanpercentile(zloc[neg_idx], 98.0))
        hard = neg_idx[zloc[neg_idx] >= hard_thr]
        easy = neg_idx[zloc[neg_idx] < hard_thr]
        take_easy = rng.choice(easy, size=max(0, 12000 - len(hard)), replace=False) if len(easy) > 0 else np.empty(0, dtype=np.int64)
        neg_idx = np.sort(np.concatenate([hard, take_easy]))

    sel = np.concatenate([pos_idx, neg_idx])
    y = np.concatenate([np.ones(len(pos_idx), dtype=np.int32), np.zeros(len(neg_idx), dtype=np.int32)])
    # Balance positive weight per event so every exhaust-observable event contributes equally
    w = np.ones(len(sel), dtype=np.float32)
    if len(pos_idx) > 0:
        pos_cids = rcid[pos_idx]
        # Give each positive cycle total weight ~20 (balanced against ~12k negs, matching T02 scale)
        for c in np.unique(pos_cids):
            cm = pos_cids == c
            w[: len(pos_idx)][cm] = 25.0 / float(cm.sum())
    return X[sel], y, w


def load_old12_train_parts(seed: int = 2026) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact 15-feature training parts from the 12 legacy 10s digital presses."""
    manifest = json.loads((study.LAKE_DIR / "lake_manifest.json").read_text(encoding="utf-8"))
    base = manifest["feature_names"]
    names = base + list(study.EXTRA_FEATURE_NAMES)
    core = study.b02_run.load_snapshot_configs(study.B02_DIR / "snapshot")[0]["joint_core.yaml"]
    bundles = study.load_all_12_bundles(core)
    parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for _, bundle in bundles:
        m = bundle["machine"]
        with np.load(study.LAKE_DIR / f"{m}_t02_lake.npz", allow_pickle=False) as f:
            lake = rich_lake(bundle["tel"], dict(f), base)
        del lake["W"]
        x, y, w = study.build_fast_training_dataset(
            {m: lake}, [m], names, np.arange(len(names)),
            cliff_free_only=False, enable_cliff_aug=True, seed=seed,
        )
        parts[m] = (x[:, FEAT_IDXS_IN_ALL].astype(np.float32), y, w)
    return parts


def fit_shallow_15feat_lgb(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    min_child_samples: int = 20,
    seed: int = 2026,
) -> lgb.Booster:
    mono = [1 if fn in study.POS_MONO else 0 for fn in FEAT_NAMES]
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=9,
        max_depth=3,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=8.0,
        monotone_constraints=mono,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X, y, sample_weight=w)
    return clf.booster_


def eval_c1_arm_on_press(
    d: dict[str, Any],
    scores: np.ndarray,
    *,
    use_1s_dimless_phys: bool = False,
    u2c_mode: str = "U2c",
) -> dict[str, Any]:
    """Run exact online U2c calibrator on C1-only scores and compute T1/EV/Tire/FA on eval."""
    elig = d["row_eligible"].astype(bool)
    if use_1s_dimless_phys:
        # 1s dimensionless physical gate: rise >= 2.0C AND z_loc >= 3.0 (no 10s excess >= 1.5C floor!)
        phys = (d["row_rise"] >= 2.0) & (d["row_z_loc"] >= 3.0)
    else:
        phys = d["row_physical"].astype(bool)

    cp = pd.DataFrame(dict(
        cycle_idx=d["row_cycle_idx"],
        tau=d["row_checkpoint_s"],
        score=scores.astype(np.float64),
        eligible=elig,
        physical=phys,
        rise=d["row_rise"].astype(np.float64),
        excess=d["row_excess"].astype(np.float64),
        bg_q95=d["row_bg_q95"].astype(np.float64),
    ))
    res = run_online_c1_calibration(
        d["split_df"], cp, d["cycle_recipe"], alpha=0.005, mode=u2c_mode
    )
    ev = d["split_df"]["role"].eq("eval").to_numpy()
    al = res["alarm"][ev]
    sc = res["scorable"][ev]
    cids = d["split_df"].loc[ev, "cycle_idx"].to_numpy()
    is_norm = ~d["is_any"][ev]
    is_nonpin = d["is_nonpin"][ev]

    fa = int((al & is_norm).sum())
    denom = int((sc & is_norm).sum())
    grps = d["eval_groups"]
    t1_h = sum(1 for g in grps if bool(al[cids == g[0]].any()))
    ev_h = sum(1 for g in grps if bool(al[np.isin(cids, g)].any()))
    tire_h = int((al & is_nonpin).sum())
    return dict(
        n_events=len(grps), first_hits=t1_h, event_hits=ev_h,
        leak_tires=int(is_nonpin.sum()), tire_hits=tire_h,
        fa=fa, denom=denom, fa_pm=round(1000.0 * fa / max(1, denom), 2),
        hit_cids=sorted(cids[al & is_nonpin].tolist()),
    )


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bh_data = load_bh16_cached_with_labels()
    old12_parts = load_old12_train_parts()
    bh16_parts = {m: build_1s_train_part(bh_data[m]) for m in BH_16}

    # 1. Measure exact feature-distribution shift (10s digital vs 1s B-H) on positive leak checkpoints!
    X10_pos = np.vstack([v[0][v[1] == 1] for v in old12_parts.values()])
    X10_neg = np.vstack([v[0][v[1] == 0] for v in old12_parts.values()])
    X1_pos = np.vstack([v[0][v[1] == 1] for v in bh16_parts.values() if np.any(v[1] == 1)])
    X1_neg = np.vstack([v[0][v[1] == 0] for v in bh16_parts.values()])

    n_1s_pos_presses = sum(1 for v in bh16_parts.values() if np.any(v[1] == 1))
    n_1s_pos_rows = len(X1_pos)
    n_10s_pos_rows = len(X10_pos)
    LOG.info(
        "Training pools: 10s Digital = 12 presses (%d pos rows) | 1s B-H = %d/%d presses with exhaust pos (%d pos rows)",
        n_10s_pos_rows, n_1s_pos_presses, len(BH_16), n_1s_pos_rows,
    )

    shift_rows = []
    for fi, fn in enumerate(FEAT_NAMES):
        p10 = X10_pos[:, fi]; p10 = p10[np.isfinite(p10)]
        p1 = X1_pos[:, fi]; p1 = p1[np.isfinite(p1)]
        n10 = X10_neg[:, fi]; n10 = n10[np.isfinite(n10)]
        n1 = X1_neg[:, fi]; n1 = n1[np.isfinite(n1)]
        shift_rows.append(dict(
            feature=fn,
            neg_10s_med=round(float(np.median(n10)), 2),
            neg_1s_med=round(float(np.median(n1)), 2),
            pos_10s_med=round(float(np.median(p10)), 2),
            pos_1s_med=round(float(np.median(p1)), 2),
            ratio_pos_1s_vs_10s=round(float(np.median(p1) / np.median(p10)), 2) if abs(np.median(p10)) > 1e-6 else np.nan,
        ))
    sdf = pd.DataFrame(shift_rows)
    sdf.to_csv(OUT_DIR / "feature_shift_10s_vs_1s.csv", index=False, encoding="utf-8-sig")
    print("\n================ 1. FEATURE DISTRIBUTION SHIFT (10s DIGITAL vs 1s B-H) ================")
    print(sdf.to_string(index=False))

    # 2. Strict 16-fold LOMO-CV comparison across the 6 C1-only arms!
    # Also note: for pure-1s ZeroModel, scores are positive z_loc (>0), so U2c's `ms < 0.0` mild guard
    # doesn't apply -> use U1 (pure online rolling conformal) AND shifted z_loc - 3.0 for fair U2c comparison!
    arm_names = [
        "S1_10s_Digital_Frozen",
        "S1b_10s_Frozen_1sPhysGate",
        "S2a_Pure1s_ZeroModel_Zloc",
        "S2b_Pure1s_Zero_1sPhysGate",
        "S3a_Pure1s_LOMO_LGB",
        "S3b_Pure1s_LOMO_1sPhysGate",
        "S4_Mixed_10s_1s_LOMO",
    ]
    rows = []

    X10_all = np.vstack([v[0] for v in old12_parts.values()])
    y10_all = np.concatenate([v[1] for v in old12_parts.values()])
    w10_all = np.concatenate([v[2] for v in old12_parts.values()])

    for hold in BH_16:
        d = bh_data[hold]
        X_te = d["X_15"].astype(np.float32)

        # Pure 1s LOMO (strictly excluding hold!)
        tr1_list = [m for m in BH_16 if m != hold]
        X1_tr = np.vstack([bh16_parts[m][0] for m in tr1_list])
        y1_tr = np.concatenate([bh16_parts[m][1] for m in tr1_list])
        w1_tr = np.concatenate([bh16_parts[m][2] for m in tr1_list])
        m_pure1s = fit_shallow_15feat_lgb(X1_tr, y1_tr, w1_tr, min_child_samples=20, seed=2026)
        sc_pure1s = m_pure1s.predict(X_te, raw_score=True)

        # Mixed 10s + 1s LOMO (strictly excluding hold!)
        Xmix = np.vstack([X10_all, X1_tr])
        ymix = np.concatenate([y10_all, y1_tr])
        # Give 1s B-H data 1.5x sample weight so 1s waveforms are strongly represented alongside 10s
        wmix = np.concatenate([w10_all, w1_tr * 1.5])
        m_mixed = fit_shallow_15feat_lgb(Xmix, ymix, wmix, min_child_samples=30, seed=2026)
        sc_mixed = m_mixed.predict(X_te, raw_score=True)

        sc_10s = d["row_c1_10s_score"].astype(np.float64)
        sc_zloc = d["row_z_loc"].astype(np.float64)

        eval_map = {
            "S1_10s_Digital_Frozen": eval_c1_arm_on_press(d, sc_10s, use_1s_dimless_phys=False, u2c_mode="U2c"),
            "S1b_10s_Frozen_1sPhysGate": eval_c1_arm_on_press(d, sc_10s, use_1s_dimless_phys=True, u2c_mode="U2c"),
            "S2a_Pure1s_ZeroModel_Zloc": eval_c1_arm_on_press(d, sc_zloc, use_1s_dimless_phys=False, u2c_mode="U1"),
            "S2b_Pure1s_Zero_1sPhysGate": eval_c1_arm_on_press(d, sc_zloc, use_1s_dimless_phys=True, u2c_mode="U1"),
            "S3a_Pure1s_LOMO_LGB": eval_c1_arm_on_press(d, sc_pure1s, use_1s_dimless_phys=False, u2c_mode="U2c"),
            "S3b_Pure1s_LOMO_1sPhysGate": eval_c1_arm_on_press(d, sc_pure1s, use_1s_dimless_phys=True, u2c_mode="U2c"),
            "S4_Mixed_10s_1s_LOMO": eval_c1_arm_on_press(d, sc_mixed, use_1s_dimless_phys=False, u2c_mode="U2c"),
        }
        for aname, r in eval_map.items():
            rows.append(dict(machine=hold, arm=aname, **{k: v for k, v in r.items() if k != "hit_cids"},
                             hit_cids=",".join(map(str, r["hit_cids"]))))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "r01b_10s_vs_1s_by_machine.csv", index=False, encoding="utf-8-sig")

    print("\n================ 2. 16 B-H PRESSES C1-ONLY LOMO COMPARISON (10s vs PURE-1s vs MIXED) ================")
    agg = []
    for aname in arm_names:
        sub = res_df[res_df["arm"] == aname]
        fa = int(sub["fa"].sum()); sc = int(sub["denom"].sum())
        lo, hi = poisson_ci95_pm(fa, sc)
        wi = sub["fa_pm"].idxmax()
        # Check CUG15 specifically (did it catch T2 cid=1371?)
        g15 = sub[sub["machine"] == "CUG15"].iloc[0]
        cub22 = sub[sub["machine"] == "CUB22"].iloc[0]
        agg.append(dict(
            arm=aname,
            C1_T1=f"{int(sub['first_hits'].sum())}/{int(sub['n_events'].sum())}",
            C1_EV=f"{int(sub['event_hits'].sum())}/{int(sub['n_events'].sum())}",
            C1_Tire=f"{int(sub['tire_hits'].sum())}/{int(sub['leak_tires'].sum())}",
            C1_FA=fa,
            FA_pm=round(1000.0 * fa / max(1, sc), 2),
            CI95=f"[{lo:.2f},{hi:.2f}]",
            worst=f"{sub.loc[wi, 'machine']}({sub.loc[wi, 'fa_pm']:.2f}‰)",
            CUB22_pm=cub22["fa_pm"],
            CUG15_tires=f"{g15['tire_hits']}/{g15['leak_tires']}",
        ))
    print(pd.DataFrame(agg).to_string(index=False))

    print("\n================ 3. PER-MACHINE C1 FA RATE (‰) COMPARISON ================")
    piv = res_df.pivot(index="machine", columns="arm", values="fa_pm")[arm_names]
    print(piv.to_string())

    LOG.info("Completed R01b 10s-vs-1s study in %.1fs -> %s", time.perf_counter() - t0, OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
