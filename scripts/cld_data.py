"""Join prior S calls to their frozen NCV grids at both matching tolerances."""

import numpy as np
from scripts.cld_cache import later, annotated
from scripts.ncv_cache import load
from scripts.ncv_train import split, read
from src.ncv import decide, score
from src.research import RUN


def development():
    old, first = split()
    records = dict.fromkeys(old + list(first))
    records.update(later())
    if len(records) != 715:
        raise ValueError("Unexpected overlap")
    return records


def previous(k):
    d = load(k)
    cfg = read("ncv-frozen")
    info = decide(*score(d["x"], d["ok"]), cfg["limits"]["adaptive"])
    return {key: v[~info["active"]] for key, v in d.items()}


def candidates(k, r):
    if r is None:
        return previous(k)
    d = annotated(k, r)
    peaks = d["p"][d["pred"] == 1]
    return dict(
        patient=np.repeat(k, len(peaks)), peaks=peaks, **{n: d[n] for n in ("x", "ok", "ref36", "ref54")}
    )


def dataset(records):
    rows = [candidates(k, r) for k, r in records.items()]
    return {n: np.concatenate([row[n] for row in rows]) for n in rows[0]}


if __name__ == "__main__":
    d = dataset(development())
    np.savez(RUN / "cld-development.npz", **d)
    print(len(d["x"]), np.bincount(d["ref36"]))
