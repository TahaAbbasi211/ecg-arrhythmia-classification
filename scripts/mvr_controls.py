"""Recheck decisions on the previous four single-lead INCART impulse challenges."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import numpy as np
import wfdb
from scripts.mvr_review import review
from scripts.dro_report import read
from scripts.pv_review import LABELS
from scripts.rsn_metrics import measure
from scripts.rsn_controls import SUBJECTS
from scripts.verify_assets import digest
from src.datasets import spec
from src.pipeline import AAMI_MAP
from src.portable import sanitize_signal
from src.research import REPORT, save


def record(key):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    cfg = spec("incartdb")
    path = Path(cfg["path"]) / key
    for ext in (".hea", ".dat", ".atr"):
        file = path.with_suffix(ext)
        if sha256(file.read_bytes()).hexdigest() != cfg["sha256"][file.name]:
            raise ValueError("INCART source mismatch")
    raw = wfdb.rdrecord(str(path), channels=[0])
    x = sanitize_signal(raw.p_signal[:, 0], raw.fs).copy()
    x[np.rint((np.arange(8) + 0.5) * raw.fs).astype(int)] = 400
    with threadpool_limits(1):
        audit = list(review(x, raw.fs, f"incartdb-{SUBJECTS[key]}"))
    ann = wfdb.rdann(str(path), "atr")
    idx = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP])
    times = np.rint(ann.sample[idx] * 360 / raw.fs).astype(int)
    labels = np.array([AAMI_MAP[ann.symbol[i]] for i in idx])
    y = np.array(["NSVFQ".index(v) for v in labels])
    expected = read("arr-controls")["records"][key]
    result = {}
    for t in (36, 54):
        row = {}
        for name, j in (("before", 1), ("after", -1)):
            valid = [r for r in audit if r[j] not in ("", "EXCLUDED")]
            p = np.array([r[0] for r in valid], int)
            pred = np.array([LABELS.index(r[j]) for r in valid], int)
            row[name] = measure(p, times, y, t, pred)["cm"]
        np.testing.assert_array_equal(row["before"], expected[str(t)]["after"])
        np.testing.assert_array_equal(row["before"][:, [0, 3]], row["after"][:, [0, 3]])
        result[str(t)] = row
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = dict(zip(SUBJECTS, pool.map(record, SUBJECTS), strict=True))
    files = [
        Path("scripts/mvr_controls.py"),
        Path("scripts/mvr_review.py"),
        Path("src/mvr_policy.py"),
        Path("src/mvr_consistency.py"),
        REPORT / "arr-controls.json",
        REPORT / "mvr-frozen.json",
    ]
    save(
        REPORT / "mvr-controls.json",
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
