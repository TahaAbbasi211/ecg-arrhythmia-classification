"""Re-extract raw features on all changed patients and historical F controls."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wfdb
from scripts.vq_cache import features
from scripts.dro_report import read

from scripts.vq_review import review, LABELS
from scripts.rsn_baseline import load
from scripts.rsn_controls import SUBJECTS
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.datasets import spec
from src.vq import policy
from src.pipeline import AAMI_MAP
from src.portable import sanitize_signal
from src.research import REPORT, save


def targets():
    return [k for rows in read("vq-results")["records"].values() for k, r in rows.items() if r["events"]]


def replay(key):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    if key.startswith("p"):
        x, fs = load(key)
        with threadpool_limits(1):
            rows = list(review(x, fs, "icentia-" + key))
        g, _ = policy(*features(key), read("vq-frozen"))
        for name, j in (("previous", 1), ("adaptive", -1)):
            p, pred = g[name]
            np.testing.assert_equal([r[0] for r in rows], p)
            np.testing.assert_equal([r[j] for r in rows], [LABELS[i] for i in pred])
        records = read("vq-results")["records"]
        expected = next(group[key] for group in records.values() if key in group)
        np.testing.assert_equal(
            [r[0] for r in rows if r[1] != r[-1]], [e[0] for e in expected["events"]]
        )
        return dict(
            peaks=len(rows),
            changes=sum(r[1] != r[-1] for r in rows),
        )
    from hashlib import sha256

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
        rows = list(review(x, raw.fs, f"incartdb-{SUBJECTS[key]}"))
    ann = wfdb.rdann(str(path), "atr")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP])
    times = np.rint(ann.sample[ids] * 360 / raw.fs).astype(int)
    y = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids])
    expected = read("regime-replay")["records"][key]
    out = {}
    for t in (36, 54):
        row = {}
        for name, j in (("previous", 1), ("adaptive", -1)):
            valid = [r for r in rows if r[j] not in ("", "EXCLUDED")]
            p = np.array([r[0] for r in valid], int)
            pred = np.array([LABELS.index(r[j]) for r in valid], int)
            row[name] = measure(p, times, y, t, pred)["cm"]
        np.testing.assert_equal(row["previous"], expected[str(t)]["adaptive"])
        np.testing.assert_equal(row["previous"], row["adaptive"])
        out[str(t)] = row
    return out


def sources():
    paths = [
        Path("scripts/vq_replay.py"),
        Path("scripts/vq_review.py"),
        REPORT / "vq-results.json",
        REPORT / "vq-frozen.json",
        REPORT / "regime-replay.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


if __name__ == "__main__":
    keys = [*targets(), *SUBJECTS]
    with ProcessPoolExecutor(2) as pool:
        rows = dict(zip(keys, pool.map(replay, keys), strict=True))
    save(REPORT / "vq-replay.json", dict(sources=sources(), records=rows))
