"""Replay all queries with paired patient-level estimates and two external cohorts."""

import argparse
from hashlib import sha256
import numpy as np
from scripts.dro_report import read
from scripts.ds_freeze import FILES, path
from scripts.gr_freeze import path as graph_path
from scripts.gr_report import frozen as graph_frozen, load_patient, COHORTS
from scripts.mt_report import assess
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.diverse_review import CAP, MODES, EXPLORATORY, CONTROLS
from src.research import CFG, REPORT, save


def frozen():
    cfg = read("ds-frozen")
    if (
        cfg["parent"] != digest(REPORT / "gr-frozen.json")
        or cfg["prior"] != digest(REPORT / "gr-summary.json")
        or cfg["sources"] != {db: digest(file) for db, file in FILES.items()}
    ):
        raise ValueError("Changed inputs")
    return cfg, *graph_frozen()


def inputs(db, sources):
    if db in FILES:
        meta = read("ds-" + db)
        if meta["source"] != digest(FILES[db]):
            raise ValueError("Changed external source")
        records = meta["records"]
        file = REPORT / f"ds-{db}.npz"
        if len(records) != {"edb": 14, "leipzig": 10}[db] or any(
            sum(r["cm"][3]) == 0 for r in records.values()
        ):
            raise ValueError("Expected complete F-positive cohort")
    else:
        meta = sources[db]
        if meta["parent"] != digest(REPORT / f"dc-{db}.json"):
            raise ValueError("Changed comparator")
        records = read("dc-" + db)["records"]
        file = REPORT / f"gr-{db}.npz"
    if meta["sha256"] != sha256(file.read_bytes()).hexdigest():
        raise ValueError("Graph archive drift")
    train = read("rs-frozen")["patients"]
    if any(db + "-" + k in train or (db == "mitdb" and k == "202") for k in records):
        raise ValueError("Training patient in evaluation")
    with np.load(file) as f:
        graphs = {k: load_patient(f, k, r) for k, r in records.items()}
    return graphs, np.array([r["cm"] for r in records.values()], int)


def paired(old, new):
    delta = np.array(new) - np.array(old)
    draws = np.random.default_rng(CFG["seed"]).integers(0, len(delta), (CFG["bootstrap"], len(delta)))
    return dict(
        delta=delta.sum(0).tolist(),
        interval=np.percentile(delta[draws].sum(1), [2.5, 97.5], axis=0).tolist(),
        gained=int(((delta[:, 2]) > 0).sum()),
        lost=int(((delta[:, 2]) < 0).sum()),
    )


def equal_prefix(graphs, previous, current):
    """Truncate both traces at their shorter patient-specific length for a paired diagnostic."""
    costs = []
    hits = []
    for k, (g, y) in graphs.items():
        old, new = previous[k], current[k]
        n = min(len(old), len(new))
        costs.append(n)
        row = []
        for trace in (old, new):
            ids = np.searchsorted(g["ids"], trace[:n])
            np.testing.assert_array_equal(g["ids"][ids], trace[:n])
            row.append(int((y[ids] == 3).sum()))
        hits.append(row)
    paired_hits = np.asarray(hits)
    return dict(
        requests_each=sum(costs),
        correct=paired_hits.sum(0).tolist(),
        patients=(paired_hits > 0).sum(0).tolist(),
    )


def aggregate(cohorts, names):
    """Paired bootstrap within each database, preserving cohort sizes."""
    rng = np.random.default_rng(CFG["seed"])
    metrics = {}
    for db in names:
        c = cohorts[db]
        draws = rng.integers(0, c["patients"], (CFG["bootstrap"], c["patients"]))
        for mode, r in c["perfect_confirmation"].items():
            counts = np.array(
                [[len(q), r["hits"].get(k, 0), int(k in r["hits"])] for k, q in r["requests"].items()]
            )
            metrics.setdefault(mode, []).append((counts.sum(0), counts[draws].sum(1)))
    totals = {k: (sum(a for a, _ in v), sum(b for _, b in v)) for k, v in metrics.items()}
    return {
        k: dict(
            requests=int(a[0]),
            correct=int(a[1]),
            patients=int(a[2]),
            vs_coverage=(a - totals["coverage"][0]).tolist(),
            interval=np.percentile(b - totals["coverage"][1], [2.5, 97.5], axis=0).tolist(),
        )
        for k, (a, b) in totals.items()
    }


def report(db, cfg, graph_cfg, sources):
    graphs, before = inputs(db, sources)
    result = {}
    stats = {}
    for mode in ("coverage", "graph", *MODES, *EXPLORATORY, *CONTROLS):
        queues = []
        trace = {}
        patient = []
        for k, (g, y) in graphs.items():
            if mode in ("coverage", "graph"):
                ids = graph_path(g, y, graph_cfg, mode)
            else:
                ids = path(g, y, cfg, mode)
            if len(set(ids)) != len(ids) or len(ids) > CAP:
                raise ValueError("Repeated request or invalid budget")
            queues.append([(int(g["base"][i]), int(y[i])) for i in ids])
            trace[k] = g["ids"][ids].tolist()
            hits = int((y[ids] == 3).sum())
            patient.append([len(ids), hits, int(hits > 0)])
        r = assess(before, queues, True)
        if not (r["protected"] and r["precision_preserved"] and r["added_fp"] == 0):
            raise ValueError("Invalid verified decisions")
        r["requests"] = trace
        r["hits"] = {k: n[1] for k, n in zip(graphs, patient, strict=True) if n[1]}
        r["outside_first_two"] = r["correct"] - sum(sorted(r["hits"].values(), reverse=True)[:2])
        stats[mode] = patient
        result[mode] = r
    if db in COHORTS:
        parent = read("gr-summary")[db]
        if summary(before.sum(0)) != parent["automatic"]:
            raise ValueError("Changed automatic comparator")
        for mode in ("coverage", "graph"):
            old = parent["perfect_confirmation"][mode]
            if any(
                result[mode][k] != old[k] for k in ("selected", "correct", "patients", "after")
            ) or result[mode]["hits"] != {k: len(v) for k, v in old["hits"].items()}:
                raise ValueError("Comparator drift")
    for mode in (*MODES, *EXPLORATORY, *CONTROLS):
        result[mode]["vs_coverage"] = paired(stats["coverage"], stats[mode])
        result[mode]["equal_prefix"] = equal_prefix(
            graphs, result["coverage"]["requests"], result[mode]["requests"]
        )
    return dict(patients=len(graphs), automatic=summary(before.sum(0)), perfect_confirmation=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    settings = frozen()
    result = {db: report(db, *settings) for db in (*COHORTS, *FILES)}
    totals = {"previous": aggregate(result, COHORTS), "external": aggregate(result, FILES)}
    if args.write:
        save(REPORT / "ds-totals.json", totals)
        save(REPORT / "ds-summary.json", result)
    expected = read("ds-summary")
    for db, cohort in result.items():
        for k, r in cohort["perfect_confirmation"].items():
            print(db, k, r["selected"], r["correct"], r["patients"], r["outside_largest"])
    if result != expected or totals != read("ds-totals"):
        raise ValueError("Summary drift")
