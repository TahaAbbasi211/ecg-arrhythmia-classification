"""Retest the four historical INCART impulse controls with the new offline audit."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import wfdb
from scripts.dro_report import read
from scripts.ace_review import review
from scripts.pv_review import LABELS
from scripts.rsn_controls import SUBJECTS
from scripts.rsn_metrics import measure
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
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in idx])
    expected = read("lrc-controls")["records"][key]
    result = {}
    for t in (36, 54):
        row = {}
        for name, j in (("previous", 1), ("adaptive", -1)):
            valid = [r for r in audit if r[j] not in ("", "EXCLUDED")]
            peaks = np.array([r[0] for r in valid], int)
            pred = np.array([LABELS.index(r[j]) for r in valid], int)
            row[name] = measure(peaks, times, labels, t, pred)["cm"]
        np.testing.assert_array_equal(row["previous"], expected[str(t)]["adaptive"])
        np.testing.assert_array_equal(row["previous"][:, 2:], row["adaptive"][:, 2:])
        result[str(t)] = row
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = dict(zip(SUBJECTS, pool.map(record, SUBJECTS), strict=True))
    files = [
        Path("scripts/ace_controls.py"),
        Path("src/ace.py"),
        Path("src/ace_guard.py"),
        REPORT / "ace-frozen.json",
        Path("src/lrc.py"),
        REPORT / "lrc-frozen.json",
        Path("src/arm.py"),
        REPORT / "arm-frozen.json",
        Path("scripts/ace_review.py"),
        REPORT / "lrc-controls.json",
        REPORT / "pim-bank.json",
        Path("src/msv_policy.py"),
        Path("src/msv_consensus.py"),
        Path("src/msv.py"),
        Path("src/psr.py"),
        Path("src/lpr.py"),
        Path("src/acp.py"),
        Path("src/acp_policy.py"),
        Path("src/lpr_policy.py"),
        Path("src/lpr_isolated.py"),
        Path("src/psr_policy.py"),
    ]
    save(
        REPORT / "ace-controls.json",
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
