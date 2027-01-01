"""Rebuild selected changed timelines from physical signals without label inputs."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import collections
import numpy as np
from scripts.avd_review import infer
from scripts.avd_cache import REPORT, digest, load, targets, held
from scripts.avd_calibrate import scores
from scripts.avd_confirm_data import confirmation
from src.research import save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits
    from scripts.ibv_followup import waveform

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        (p, q), (out, calls), peaks, types, info = infer(*waveform(r), "icentia-" + k)
    d = load(k)
    for got, expected in ((p, d["p"]), (q, d["q"]), (peaks, d["peaks"]), (types, d["types"])):
        np.testing.assert_equal(got, expected)
    if k in targets():
        np.testing.assert_allclose(
            info["score"], scores(k, digest(REPORT / "avd-trees.json")), rtol=0, atol=1e-10
        )
    np.testing.assert_equal(out[np.searchsorted(out, p)], p)
    mask = info["active"]
    np.testing.assert_equal(calls[np.searchsorted(out, peaks[mask])], np.where(types[mask] == 2, 4, 2))
    return dict(
        previous=len(p),
        final=len(out),
        changes=sorted(peaks[mask].tolist()),
        protected=sorted(peaks[info["protected"]].tolist()),
    )


if __name__ == "__main__":
    first = held()
    second = confirmation()
    sample = targets() | first | second
    with (REPORT / "avd-changes.csv").open() as stream:
        ledger = [e for e in csv.DictReader(stream) if e["patient"] in sample]
    with (REPORT / "avd-confirmation-changes.csv").open() as stream:
        ledger.extend(csv.DictReader(stream))
    # Include every recovery patient, the largest artifact reduction and
    # every independent patient whose original V classification was protected.
    reduced = collections.Counter(
        e["patient"] for e in ledger if e["before"] == "V" and e["after"] == "X"
    )
    keys = {
        e["patient"]
        for e in ledger
        if e["before"] != "V"
        or (int(e["protected"]) and e["patient"] in first)
        or e["patient"] in second
    }
    keys.add(reduced.most_common(1)[0][0])
    rows = {}
    with ProcessPoolExecutor(3) as pool:
        jobs = {pool.submit(replay, (k, sample[k])): k for k in sorted(keys)}
        for job in as_completed(jobs):
            k = jobs[job]
            r = job.result()
            for field, flag in (("protected", 1), ("changes", 0)):
                expected = sorted(
                    int(e["peak_360hz"])
                    for e in ledger
                    if e["patient"] == k and int(e["protected"]) == flag
                )
                np.testing.assert_equal(r[field], expected)
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        Path("scripts/avd_replay.py"),
        REPORT / "avd-results.json",
        REPORT / "avd-confirmation-results.json",
    ]
    save(
        REPORT / "avd-replay.json",
        dict(
            records={k: rows[k] for k in sorted(keys)}, sources={f.as_posix(): digest(f) for f in files}
        ),
    )
