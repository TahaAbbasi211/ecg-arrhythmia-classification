"""Separate synthetic impulse challenge for the non-sparse complement of the screen."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.rsn_baseline import load
from scripts.verify_assets import digest
from scripts.vq_data import selection, download, rank
from scripts.vq_report import compare, log, verify, summarize, sources as reporting, training
from scripts.vq_review import extract_features
from src.research import REPORT, save


def sources():
    return reporting() | {
        p.as_posix(): digest(p) for p in (Path("scripts/vq_stress.py"), Path("scripts/vq_review.py"))
    }


def challenge(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    k = download(item)
    x, fs = load(k)
    signal = x.copy()
    signal[np.rint((np.arange(8) + 0.5) * fs).astype(int)] = 400
    with threadpool_limits(1):
        return compare(k, *extract_features(signal, fs, "icentia-" + k))


def subset(data):
    arms = rank(data["counts"])
    return [
        k
        for arm in ("mixed", "ventricular", "control")
        for k in [p for p, a in arms.items() if a == arm and not data["yield"][p]["sparse"]][:4]
    ]


if __name__ == "__main__":
    data = selection()
    verify(data)
    if read("vq-frozen")["sources"] != training():
        raise ValueError("Changed calibration")
    keys = subset(data)
    records = {}
    with ProcessPoolExecutor(4) as cpu:
        jobs = [(k, data["records"][k]) for k in keys]
        for k, r in zip(keys, cpu.map(challenge, jobs), strict=True):
            records[k] = r
            if len(records) % 2 == 0:
                print(len(records), flush=True)
    save(REPORT / "vq-stress.json", dict(sources=sources(), records=records, group=summarize(records)))
    (REPORT / "vq-stress-events.csv").write_text(
        log(dict(impulses=records)), encoding="utf8", newline=""
    )
