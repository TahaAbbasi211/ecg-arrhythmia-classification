"""Lock the peak validator before evaluation outside the development prefixes."""

from pathlib import Path
import numpy as np
from scripts.pv_base import DEV, HOLD, CONTROLS, metadata
from scripts.pv_cache import cache_file
from scripts.pv_fetch import MANIFEST
from scripts.pv_followup import FOLLOW
from scripts.rs_fetch import FILE_NEW
from scripts.sp_fetch import FILE
from scripts.verify_assets import digest
from src.peak_validation import NAMES, masks, MODES
from src.research import CFG, REPORT, save


def protocol():
    inputs = [
        FILE_NEW,
        FILE,
        MANIFEST,
        Path("src/peak_validation.py"),
        Path("scripts/pv_cache.py"),
        Path("scripts/pv_base.py"),
        Path("scripts/pv_followup.py"),
        REPORT / "sp-ltafdb.json",
        *(REPORT / f"dc-{db}.json" for db in (DEV, *CONTROLS)),
    ]
    return dict(
        sources={str(p.as_posix()): digest(p) for p in inputs},
        primary="adaptive",
        modes=list(MODES),
        development=DEV,
        evaluation=[HOLD, FOLLOW, *CONTROLS],
        columns=list(NAMES),
        tolerance=CFG["tolerance"],
        guard="no new missed reference and no N S V F true positive loss per record",
        views=["full", "span"],
    )


if __name__ == "__main__":
    cfg = protocol()
    counts = {k: np.zeros(6, int) for k in MODES}
    for key in metadata(DEV):
        with np.load(cache_file(DEV, key)) as row:
            for k, mask in masks(row["base"], row["x"]).items():
                counts[k] += np.bincount(row["y"][mask], minlength=6)
    if counts[cfg["primary"]][:5].any():
        raise ValueError("Reference loss on development")
    print(counts)
    save(REPORT / "pv-frozen.json", dict(protocol=cfg, removed_development=counts))
