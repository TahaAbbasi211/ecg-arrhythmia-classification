"""Check prior F calls against verified V morphology using the same annotations."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.bal_study import inputs, protocol, SOURCES, CACHE, digest, read
from scripts.frec_metrics import update
from scripts.vft_metrics import summary
from src.bayesian_review import ventricular_matches
from src.research import REPORT, save


def replay(db):
    if digest(CACHE / db / "index.json") != protocol()["cohorts"][db]:
        raise ValueError("Changed cache")
    primary = read(f"bal-{db}")
    follow = read(f"bal-follow-{db}")
    data = {}
    for meta, args, y, cm in inputs(db):
        arm = meta["arm"]
        units = data.setdefault(arm, [])
        j = len(units)
        log = primary[arm]["models"]["adaptive"]["logs"][j]
        assert meta["patient"] == primary[arm]["keys"][j] == follow[arm]["keys"][j]
        before = update(cm, np.array(follow[arm]["models"]["adaptive"]["by_unit"][j]))
        ids = ventricular_matches(*args, log["path"], log["begin"])
        if len(ventricular_matches(*args, log["path"], log["begin"], strict=True)):
            raise ValueError("Unexpected strict-control changes")
        assert (args[2][ids] == 3).all() and (ids >= log["begin"]).all()
        counts = np.bincount(y[ids], minlength=6)
        assert not counts[4] and (counts <= cm[:, 3]).all()
        after = before.copy()
        after[:, 3] -= counts
        after[:, 2] += counts
        units.append((meta["patient"], before, after, [[int(i), int(y[i])] for i in ids]))
    out = {}
    for arm, units in data.items():
        keys, old, new, changes = zip(*units, strict=True)
        a, b = np.stack(old), np.stack(new)
        out[arm] = dict(keys=keys, before=summary(a.sum(0)), after=summary(b.sum(0)), changes=changes)
        print(db, arm, (a - b).sum(0)[:, 3], sum(bool(c) for c in changes), flush=True)
    save(REPORT / f"bal-v-{db}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("development", *SOURCES))
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            replay(db)
