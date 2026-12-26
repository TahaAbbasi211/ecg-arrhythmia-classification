"""Build the development cache from patient-disjoint parent representations."""

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.cp_study import archive
from scripts.dro_report import read
from src.domain_review import features
from src.research import RUN


def build(args, y, cm, _):
    x, _, p, v, r = args
    ids, a, d = features(x, p, v, r)
    if not len(ids):
        return None
    return a, d, p[ids], y[ids]


def main():
    folds = read("tcp-frozen")["folds"]
    data = []
    for db in ("development", "edb"):
        (rows,) = archive(db, None, build).values()
        for i, (k, row) in enumerate(rows.items()):
            if row is None:
                continue
            a, d, p, y = row
            f = folds[k] if db == "development" else i % 4
            keep = y != 4
            data.append(
                dict(
                    a=a[keep],
                    d=np.tile(d, (keep.sum(), 1)),
                    p=p[keep],
                    y=y[keep],
                    patient=np.repeat(k, keep.sum()),
                    fold=np.repeat(f, keep.sum()),
                )
            )
        print(db, len(rows), flush=True)
    pack = {k: np.concatenate([r[k] for r in data]) for k in data[0]}
    np.savez(RUN / "ha-cache.npz", **pack)
    print(pack["a"].shape, np.bincount(pack["y"]))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
