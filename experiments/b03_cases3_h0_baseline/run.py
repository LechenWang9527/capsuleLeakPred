"""Blind frozen H0 baseline replay on CU214, CU421, CU511.

Directly reuses the verified B02 frozen H0 runner & 157-file verified snapshot
without modifying any frozen code or main src/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[1]
B02_DIR = PROJECT_ROOT / "experiments" / "b02_cu914_cu920_h0_v1"
if str(B02_DIR) not in sys.path:
    sys.path.insert(0, str(B02_DIR))

import run as b02_run  # noqa: E402

LOGGER = logging.getLogger("b03_cases3_h0_baseline")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = json.loads((EXP_DIR / "settings.json").read_text(encoding="utf-8"))
    zip_path = PROJECT_ROOT / cfg["raw_zip"]
    snap_dir = PROJECT_ROOT / cfg["snapshot_dir"]
    out_dir = PROJECT_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    got_zip_sha = b02_run._file_sha256(zip_path)
    if got_zip_sha != cfg["raw_zip_sha256"]:
        raise ValueError(f"ZIP SHA-256 mismatch: {got_zip_sha} != {cfg['raw_zip_sha256']}")

    cfgs, cfg_hashes = b02_run.load_snapshot_configs(snap_dir)
    core_cfg = cfgs["joint_core.yaml"]
    transfer_cfg = cfgs["transfer_v4.yaml"]
    v5_cfg = cfgs["h_timely_v5.yaml"]
    tz = str(core_cfg["timing"]["timezone"])

    overall: dict[str, Any] = {
        "study": cfg["study"],
        "raw_zip": cfg["raw_zip"],
        "raw_zip_sha256": got_zip_sha,
        "snapshot_config_sha256": cfg_hashes,
        "machines": {},
    }
    pred_hashes: dict[str, str] = {}

    for fold_id, mcfg in enumerate(cfg["machines"], start=1):
        machine = mcfg["machine"]
        h0_full, diag_full, slice_audit = b02_run.read_machine_channels_from_zip(
            zip_path, machine, mcfg["slices"], int(mcfg["full_stream_seconds"])
        )
        tel, cycle_barcodes, input_meta = b02_run.build_telemetry_from_h0_channels(
            machine, h0_full, core_cfg, epoch_iso=mcfg["epoch_iso"]
        )
        LOGGER.info(
            "%s telemetry built: seconds=%d cycles=%d temp_fin=%.6f press_fin=%.6f valve_fin=%.6f",
            machine, input_meta["seconds"], input_meta["cycles_built"],
            input_meta["temp_clean_finite_ratio"], input_meta["pressure_finite_ratio"], input_meta["valve_finite_ratio"],
        )

        pred_h0, pred_r20, m_sum = b02_run.run_frozen_h0_on_telemetry(
            machine=machine,
            fold_id=fold_id,
            tel=tel,
            fit_end_day=int(mcfg["fit_end_day"]),
            cal_end_day=int(mcfg["cal_end_day"]),
            epoch_iso=mcfg["epoch_iso"],
            core_cfg=core_cfg,
            transfer_cfg=transfer_cfg,
            v5_cfg=v5_cfg,
        )
        m_sum["input_meta"] = input_meta
        m_sum["slice_stitch_audit"] = slice_audit

        p_h0_path = out_dir / f"{machine}_h0_predictions.csv"
        p_r20_path = out_dir / f"{machine}_r20_predictions.csv"
        pred_h0.to_csv(p_h0_path, index=False, encoding="utf-8")
        pred_r20.to_csv(p_r20_path, index=False, encoding="utf-8")
        pred_hashes[p_h0_path.name] = b02_run._file_sha256(p_h0_path)
        pred_hashes[p_r20_path.name] = b02_run._file_sha256(p_r20_path)

        epoch_ts = b02_run._parse_epoch_timestamp(mcfg["epoch_iso"], tz)
        diag_df = b02_run.extract_diagnostic_cycle_context(machine, tel.starts, cycle_barcodes, diag_full, epoch_ts)
        diag_path = out_dir / f"{machine}_cycle_context.csv"
        diag_df.to_csv(diag_path, index=False, encoding="utf-8")
        pred_hashes[diag_path.name] = b02_run._file_sha256(diag_path)

        overall["machines"][machine] = m_sum
        LOGGER.info(
            "%s DONE: eval=%d scorable=%d h0_alarms=%d (%.2f‰) r20_alarms=%d (%.2f‰)",
            machine,
            m_sum["segment_counts"]["eval_cycles"],
            m_sum["h0_eval"]["scorable_n"],
            m_sum["h0_eval"]["alarm_n"],
            m_sum["h0_eval"]["alarm_rate_per_1000_scorable"],
            m_sum["r20_eval"]["alarm_n"],
            m_sum["r20_eval"]["alarm_rate_per_1000_scorable"],
        )

    b02_run._write_json(out_dir / "replay_summary.json", overall)
    b02_run._write_json(out_dir / "prediction_hashes.json", pred_hashes)
    LOGGER.info("All 3-case blind predictions locked and hashed in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
