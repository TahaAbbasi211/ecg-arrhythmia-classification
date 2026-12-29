"""Evaluate the one header with bare I and II names outside the original lead selector."""

import wfdb
import numpy as np
from scripts.lsb_mgh import (
    manifest,
    ROOT,
    acquire,
    grid,
    load_signal,
    sanitize_signal,
    references,
    AAMI_MAP,
    store,
    previous_layer,
    ccm_layer,
)
from scripts.lsb_cache import build
from scripts.lsb_report import record, summary
from scripts.verify_assets import digest
from pathlib import Path
from src.research import REPORT, save


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    item = ("mghdb", "mgh070")
    db, key = item
    for ext, h in manifest()[key]["hashes"].items():
        acquire(key + "." + ext, h)
    path = str(ROOT / key)
    header = wfdb.rdheader(path)
    if header.sig_name[:2] != ["I", "II"] or header.fs != 360:
        raise ValueError("Changed lead names")
    channels = [1, 0]
    raw = load_signal(key, channels)
    signal = np.column_stack([sanitize_signal(channel, 360) for channel in raw.T])
    with threadpool_limits(1):
        a = grid(signal, 360, "mghdb-" + key)
    ann = wfdb.rdann(path, "ari")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    previous_layer(item)
    ccm_layer(item)
    build(item)
    _, _, row, _ = record(item)
    stats = {t: summary({db: {key: row}}, [item], t) for t in row}
    save(
        REPORT / "lsb-supplement.json",
        dict(
            source=digest(Path("scripts/lsb_supplement.py")),
            channels=channels,
            key=key,
            record=row,
            stats=stats,
        ),
    )
    print(stats["36"]["before"]["s_as_v"], stats["36"]["full"]["moves"])
