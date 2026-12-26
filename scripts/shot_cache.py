"""Cache synchronized features at 128 Hz and reproduce the locked parent matrices."""

import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.dro_data import CACHE, sha, encode
from scripts.mlf_prepare import secondary
from scripts.mlf_freeze import events
from scripts.frec_metrics import update
from src.multilead import inputs, reliable
from src.vfs_policy import route
from src.research import REPORT, RUN, save
from src.datasets import spec


def prepare(db):
    folder = CACHE / db
    folder.mkdir(exist_ok=True, parents=True)
    index = json.loads((RUN / f"vft-{db}-index.json").read_text())
    archive = json.loads((REPORT / f"frec-combo-{db}.json").read_text())
    directory = RUN / "vfa-cache" / db
    old = json.loads((directory / "index.json").read_text())["blocks"]
    ref = update(np.array(archive["reference_cm"]), np.array(archive["models"]["combined"]["by_unit"]))
    total = np.zeros_like(ref)
    cache = Path((RUN / ("r-cache.txt" if db == "ltdb" else "r-replay.txt")).read_text())
    rows = []
    for row, prev in zip(index["blocks"], old, strict=True):
        name = row["file"]
        file = Path(index["root"]) / name
        if (
            prev["file"] != name
            or sha(file) != row["sha256"]
            or sha(directory / name) != prev["decisions"]
        ):
            raise ValueError("Changed cached inputs")
        key = row["group"]
        with np.load(cache / name) as r:
            centers = r["peaks"][r["index"]]
            start, end = int(r["start"]), int(r["end"])
        record = wfdb.rdrecord(
            str(Path(spec(db)["path"]) / key), sampfrom=start, sampto=end, physical=db != "ltdb"
        )
        if record.fs != 128:
            raise ValueError("Unexpected rate")
        signal = record.d_signal.astype(float) / 200.0 if db == "ltdb" else record.p_signal
        with np.load(file) as data, np.load(directory / name) as p:
            b, q, y, missed = [data[k] for k in ("beats", "features", "y", "missed")]
            prior = route(p["previous"], p["hybrid"], record.fs)
        np.testing.assert_array_equal(secondary(signal[:, 0], record.fs, centers), b)
        other = secondary(signal[:, 1], record.fs, centers)
        x = encode(*inputs(b, other, q))
        valid = reliable(b, other)
        cm = events(y, prior, missed)
        total[archive["keys"].index(key)] += cm
        dest = folder / name
        np.savez(dest, x=x, y=y, prior=prior, valid=valid, cm=cm)
        rows.append(dict(file=name, patient=key, arm="full", start=start, sha256=sha(dest)))
        if len(rows) % 10 == 0:
            print(db, len(rows), flush=True)
    np.testing.assert_array_equal(total, ref)
    save(folder / "index.json", rows)
    print("verified", db, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=["svdb", "ltdb"])
    with threadpool_limits(1):
        prepare(parser.parse_args().db)
