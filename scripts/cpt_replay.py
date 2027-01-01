"""Check raw signal decisions for design cases and every changed native timeline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.apv_native import waveform
from scripts.cpt_cache import TARGETS, development, load
from scripts.cpt_native import FILE
from scripts.cpt_replication import FILE as EXTRA
from scripts.cpt_review import review, LABELS
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, RUN, save

CACHE = RUN / "cpt-replay.json"


def sources():
    files = [Path(f"scripts/{k}.py") for k in ("bcm_review", "cpt_review", "cpt_replay", "ibv_transfer")]
    files.extend(REPORT / f"{k}-frozen.json" for k in ("apv", "bcm", "cpt", "ibv"))
    return {f.as_posix(): digest(f) for f in files}


def replay(k):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    records = (
        development()
        | json.loads(FILE.read_text())["records"]
        | json.loads(EXTRA.read_text())["records"]
    )
    x, fs = waveform(records[k])
    with threadpool_limits(1):
        output = list(review(x, fs, "icentia-" + k))
    row = load(k)
    np.testing.assert_equal([o[0] for o in output], row["p"])
    np.testing.assert_equal([o[1] for o in output], [LABELS[j] for j in row["pred"]])

    def changes(j):
        events = []
        for o in output:
            if o[1] != o[j]:
                if (o[1], o[j]) != ("S", "V"):
                    raise ValueError("Unexpected transition")
                events.append(int(o[0]))
        return events

    return dict(peaks=len(output), changes=changes(-2), strict=changes(-1))


def batch(keys):
    with ProcessPoolExecutor(2) as pool:
        return dict(zip(keys, pool.map(replay, keys), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    if parser.parse_args().development:
        keys = sorted(
            set(TARGETS)
            | {k for g in read("cpt-results")["records"].values() for k, r in g.items() if r["events"]}
        )
        save(CACHE, dict(sources=sources(), records=batch(keys)))
    else:
        data = json.loads(CACHE.read_text())
        if data["sources"] != sources():
            raise ValueError("Stale replay cache")
        rows = data["records"]
        changes = {
            k: [e[0] for e in r["events"]]
            for group in read("cpt-results")["records"].values()
            for k, r in group.items()
            if r["events"] or k in TARGETS
        }
        strict = {
            k: [e[0] for e in r["events"] if e[-2] > e[-1] + 0.025]
            for g in read("cpt-results")["records"].values()
            for k, r in g.items()
            if k in changes
        }
        extra = read("cpt-replication")["records"]
        strict.update({k: [e[0] for e in r["events"]] for k, r in extra.items() if r["events"]})
        missing = sorted(set(strict) - set(rows))
        if missing:
            rows.update(batch(missing))
        for k, events in changes.items():
            np.testing.assert_equal(rows[k]["changes"], events)
        for k, events in strict.items():
            np.testing.assert_equal(rows[k]["strict"], events)
        data["reports"] = {
            name: digest(REPORT / f"{name}.json") for name in ("cpt-results", "cpt-replication")
        }
        save(REPORT / "cpt-replay.json", data)
