"""Historical F-positive single-channel INCART controls with a separate impulse challenge."""

from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wfdb
from scripts.rsn_baseline import classify, settings
from scripts.rsn_candidates import candidates
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.datasets import spec
from src.pipeline import AAMI_MAP
from src.portable import sanitize_signal
from src.research import REPORT, save
from src.rsn import timelines

# Highest F count per historical held subject, minimum ten F references.
SUBJECTS = {"I18": 9, "I74": 32, "I35": 16, "I62": 27}


def evaluate(key):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    cfg = spec("incartdb")
    path = Path(cfg["path"]) / key
    for ext in (".hea", ".dat", ".atr"):
        file = path.with_suffix(ext)
        if sha256(file.read_bytes()).hexdigest() != cfg["sha256"][file.name]:
            raise ValueError("INCART source mismatch")
    patient = SUBJECTS[key]
    person = f"incartdb-{patient}"
    if (
        person not in settings()["protocol"]["held"]
        or f"# patient {patient}" not in path.with_suffix(".hea").read_text().splitlines()
    ):
        raise ValueError("Unexpected participant")
    record = wfdb.rdrecord(str(path), channels=[0])
    fs = record.fs
    x = sanitize_signal(record.p_signal[:, 0], fs)
    noisy = x.copy()
    noisy[np.rint((np.arange(8) + 0.5) * fs).astype(int)] = 400
    grids = {}
    with threadpool_limits(1):
        for label, signal in (("native", x), ("impulses", noisy)):
            p, pred = classify(signal, fs, person)
            a = candidates(signal, fs, person, p)
            grids[label] = bool(a), timelines(dict(p=p, pred=pred, **a))
    ann = wfdb.rdann(str(path), "atr")
    idx = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP])
    times = np.rint(ann.sample[idx] * 360 / fs).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in idx])
    rows = dict(reference=np.bincount(labels, minlength=5), lead=record.sig_name[0])
    for name, (active, grids_for_input) in grids.items():
        rows[name] = dict(active=active)
        for t in (36, 54):
            result = {
                k: measure(grids_for_input[k][0], times, labels, t, grids_for_input[k][1])
                for k in ("original", "targeted", "selective")
            }
            for policy in ("targeted", "selective"):
                np.testing.assert_array_equal(
                    result["original"]["cm"][:, [0, 2, 3]], result[policy]["cm"][:, [0, 2, 3]]
                )
            rows[name][str(t)] = result
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        records = dict(zip(SUBJECTS, pool.map(evaluate, SUBJECTS), strict=True))
    save(
        REPORT / "rsn-controls.json",
        dict(
            records=records,
            sources={
                k: digest(Path(k))
                for k in ("scripts/rsn_controls.py", "configs/incartdb.json", "src/rsn.py")
            },
        ),
    )
