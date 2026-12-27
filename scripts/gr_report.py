"""Replay each patient graph from a verified archive and compare paired review counts."""

import argparse
from hashlib import sha256
import numpy as np
from scripts.dc_report import COHORTS, frozen as prior
from scripts.dro_report import read
from scripts.gr_freeze import path
from scripts.mt_report import assess
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.graph_review import MODES, CAP, EXPLORATORY
from src.research import REPORT, save


def frozen():
    prior()
    cfg = read("gr-frozen")
    study = read("gr-study")
    if (
        cfg["parent"] != digest(REPORT / "dc-frozen.json")
        or cfg["prior"] != digest(REPORT / "dc-summary.json")
        or study["frozen"] != digest(REPORT / "gr-frozen.json")
        or set(study["cohorts"]) != set(COHORTS)
    ):
        raise ValueError("Changed graph inputs")
    return cfg, study["cohorts"]


def load_patient(archive, k, ref):
    prefix = k + "_"
    graph = {key[len(prefix) :]: archive[key] for key in archive.files if key.startswith(prefix)}
    y = graph.pop("answers")
    ids = graph["ids"]
    seed = graph["seed"]
    if (
        (np.diff(ids) <= 0).any()
        or (ids < 0).any()
        or (ids >= ref["events"]).any()
        or not np.isin(y, range(6)).all()
        or not np.isin(graph["base"], [0, 2, 4, 6]).all()
        or seed.dtype != np.bool_
        or graph["scores"].shape != (len(ids), 4)
        or not np.isfinite(graph["scores"]).all()
    ):
        raise ValueError("Invalid patient graph")
    np.testing.assert_array_equal(ids[seed], ref["pool"]["ids"])
    np.testing.assert_array_equal(y[seed], ref["answers"])
    np.testing.assert_array_equal(graph["base"][seed], ref["pool"]["base"])
    return graph, y


def report(db, cfg, cohorts):
    meta = cohorts[db]
    file = REPORT / f"gr-{db}.npz"
    if meta["sha256"] != sha256(file.read_bytes()).hexdigest() or meta["parent"] != digest(
        REPORT / f"dc-{db}.json"
    ):
        raise ValueError("Archive drift")
    records = read("dc-" + db)["records"]
    with np.load(file) as archive:
        patients = {k: load_patient(archive, k, r) for k, r in records.items()}
    comparator = read("dc-summary")[db]
    before = np.array([r["cm"] for r in records.values()], int)
    if summary(before.sum(0)) != comparator["automatic"]:
        raise ValueError("Changed baseline")
    methods = {}
    for mode in (*MODES, *EXPLORATORY):
        selected = []
        hits = {}
        added = 0
        for key, (graph, y) in patients.items():
            ids = path(graph, y, cfg, mode)
            if len(set(ids)) != len(ids) or len(ids) > CAP:
                raise ValueError("Invalid review trace")
            selected.append([(int(graph["base"][i]), int(y[i])) for i in ids])
            positive = [i for i in ids if y[i] == 3]
            added += sum(not graph["seed"][i] for i in positive)
            if positive:
                hits[key] = graph["ids"][positive].tolist()
        result = assess(before, selected, True)
        result["hits"] = hits
        result["new_nodes"] = added
        result["budgets"] = np.bincount([len(q) for q in selected], minlength=CAP + 1).tolist()
        result["by_request"] = [sum(len(q) > j and q[j][1] == 3 for q in selected) for j in range(CAP)]
        result["paired"] = {}
        for name in ("active", "sensitive", "lean", "extended"):
            old = comparator["perfect_confirmation"][name]
            delta = [len(hits.get(k, [])) - len(old["hits"].get(k, [])) for k in records]
            result["paired"][name] = dict(
                saved=old["selected"] - result["selected"],
                difference=sum(delta),
                gained=sum(d > 0 for d in delta),
                lost=sum(d < 0 for d in delta),
                outside_largest=result["outside_largest"] - old["outside_largest"],
            )
        methods[mode] = result
    return dict(patients=len(records), automatic=comparator["automatic"], perfect_confirmation=methods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    inputs = frozen()
    result = {db: report(db, *inputs) for db in COHORTS}
    if args.write:
        save(REPORT / "gr-summary.json", result)
    if result != read("gr-summary"):
        raise ValueError("Summary drift")
    for db, r in result.items():
        print(db)
        for k, m in r["perfect_confirmation"].items():
            print(k, m["selected"], m["correct"], m["patients"], m["outside_largest"], m["new_nodes"])
