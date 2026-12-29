"""Build local B04 inputs using the archived B02 stream reader."""
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
CACHE = ROOT / CFG["cache"]
sys.path.insert(0, str(HERE.parent / "b03_recipe_id_v2"))
import run_v2_refined as r

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
LOG = logging.getLogger("b04")
B = r.b02_run
SNAP = r.B02_DIR / "snapshot"
CONFIGS, _ = B.load_snapshot_configs(SNAP)
CORE = CONFIGS["joint_core.yaml"]


def digest(path: Path) -> str:
    """Hash a local artifact without changing its bytes."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare() -> None:
    """Keep unmodified temperature and a verified comparison with explicit missing values."""
    archive = ROOT / CFG["zip"]
    assert digest(archive) == CFG["zip_sha256"]
    for m in CFG["machines"]:
        slices = [f"{m}/{m}_10tags_{part}.csv" for part in CFG["parts"]]
        ch, diag, audit = B.read_machine_channels_from_zip(
            archive, m, slices, CFG["days"] * B.SECONDS_PER_DAY)
        assert audit[0]["start_utc_naive"] == CFG["epoch_iso"]
        raw = ch["temp"]
        bad = raw == CFG["temp_check_c"]
        masked = np.where(bad, np.nan, raw)
        clean = B._clean_temperature(raw, CORE)
        assert np.isnan(clean[bad]).all()
        assert np.array_equal(clean, B._clean_temperature(masked, CORE), equal_nan=True)
        recipe = np.asarray([int(v or 0) for v in diag["recipe"]], dtype=np.int32)
        np.savez(CACHE / f"{m}.npz", **ch, recipe=recipe, faw=diag["faw"])
        LOG.info("%s clean identical, masked seconds %s, other missing %s", m,
                 bad.sum(), np.isnan(clean).sum()-bad.sum())


if __name__ == "__main__":
    prepare()
