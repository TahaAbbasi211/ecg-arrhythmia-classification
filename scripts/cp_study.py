"""Freeze the review rule on EDB, then independently evaluate full recordings."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.bal_study import inputs, OUT
from scripts.tcp_study import load
from scripts.verify_assets import digest
from scripts.mlf_freeze import events
from src.conformal_review import proposals, fit
from src.research import REPORT, save

FROZEN = REPORT / "cp-frozen.json"


def record(args, y, cm, model):
    calls = proposals(*args, model)
    return dict(cm=cm.tolist(), calls=[[i, s, int(y[i])] for i, s in calls.items()])


def archive(db, model, build=record):
    groups = {}
    for meta, args, y, cm in inputs(db):
        arm = groups.setdefault(meta["arm"], {})
        key = str(meta["patient"])
        if key in arm:
            raise ValueError("Duplicate patient")
        with np.load(OUT / db / meta["file"]) as a:
            before = cm + a["removed"]
        np.testing.assert_array_equal(events(y, args[2], before[:4, 5]), before)
        arm[key] = build(args, y, before, model)
    return groups


def freeze(model):
    (patients,) = archive("edb", model).values()
    groups = {k: [(s, y) for _, s, y in row["calls"]] for k, row in patients.items()}
    rules = {
        name: fit(groups, a, a) for name, a in (("primary", 0.1), ("strict", 0.05), ("relaxed", 0.2))
    }
    print(len(groups), rules, flush=True)
    save(
        FROZEN,
        dict(parent=digest(REPORT / "tcp-frozen.json"), calibration="edb", groups=groups, rules=rules),
    )


def leipzig(model, build=record):
    import wfdb
    from scripts.cp_cache import SOURCE, FILE, CACHE, sha
    from scripts.s_data import references
    from src.pipeline import AAMI_MAP
    from src.shot_policy import NAMES

    manifest = json.loads(FILE.read_text())
    index = json.loads((CACHE / "index.json").read_text())
    if set(manifest) != set(index) or len(index) != 39:
        raise ValueError("Incomplete Leipzig cache")
    mapping = AAMI_MAP | {"X": "Q", "b": "Q"}
    groups = {"positive": {}, "controls": {}}
    for k, row in manifest.items():
        file = CACHE / (k + ".npz")
        if (
            sha(file) != index[k]["sha256"]
            or row["sha256"] != index[k]["source"]
            or sha(SOURCE / (k + ".atr")) != row["files"]["atr"]
            or sha(SOURCE / (k + ".hea")) != row["files"]["hea"]
        ):
            raise ValueError("Changed evaluation data")
        annotations = wfdb.rdann(str(SOURCE / k), "atr", sampto=row["end"])
        keep = [
            i
            for i, a in enumerate(annotations.symbol)
            if a in mapping and annotations.sample[i] < row["end"]
        ]
        sample = np.rint(annotations.sample[keep] * 360.0 / 977).astype(int)
        labels = np.array(["NSVFQ".index(mapping[annotations.symbol[i]]) for i in keep], int)
        with np.load(file) as a:
            y, missed = references(a["peaks"], sample, labels)
            cm = events(y, a["p"], missed)
            if cm[3].sum() != row["n_f"]:
                raise ValueError("Lost reference F")
            args = (a["x"], {name: a[name] for name in NAMES}, a["p"], a["valid"], a["scores"])
            arm = "positive" if row["n_f"] else "controls"
            groups[arm][k] = dict(build(args, y, cm, model), status=index[k]["status"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("freeze", "mitdb", "svdb", "ltdb", "leipzig"))
    model = load()["models"]["full"]
    for db in parser.parse_args().sources:
        if db == "freeze":
            freeze(model)
            continue
        cfg = json.loads(FROZEN.read_text())
        if cfg["parent"] != digest(REPORT / "tcp-frozen.json"):
            raise ValueError("Changed temporal model")
        groups = leipzig(model) if db == "leipzig" else archive(db, model)
        result = dict(frozen=digest(FROZEN), groups=groups)
        if db == "leipzig":
            from scripts.cp_fetch import FILE

            result["manifest"] = digest(FILE)
        path = REPORT / f"cp-{db}.json"
        path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
        print(db, {k: len(v) for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
