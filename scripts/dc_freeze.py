"""Choose a change and disagreement policy on patient-held-out development scores."""

from itertools import product
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.verify_assets import digest
from scripts.dc_fetch import SOURCE
from scripts.dro_report import read
from src.change_review import MODES, change, pool, priority, ask
from src.residual_policy import COLUMNS
from src.research import REPORT, RUN, save


def simulate(data, labels, rule, mode):
    initial = priority(data, rule, mode)
    history = []
    while True:
        j = ask(data, initial, history, mode)
        if j is None:
            return history
        history.append((j, int(labels[j])))


def development():
    data = dict(np.load(RUN / "mt-development.npz"))
    g, seg, v, y = [data[k] for k in ("patients", "segment", "values", "y")]
    if np.any(np.diff(seg) < 0):
        raise ValueError("Mixed segments")
    with np.load(RUN / "p-development.npz") as p:
        np.testing.assert_array_equal(p["subjects"][p["rec"]], g)
        np.testing.assert_array_equal(p["y"], y)
        base = p["scores"].argmax(1)
    with np.load(RUN / "rs-oof.npz") as scores:
        s = np.column_stack([scores[k] for k in COLUMNS])
        np.testing.assert_array_equal(scores["normal"], base == 0)
    w = v[:, :32]
    shift = np.concatenate([change(w[seg == i]) for i in np.unique(seg)])
    out = {}
    for patient in np.unique(g):
        mask = g == patient
        d = pool(base[mask], s[mask], w[mask], shift[mask])
        out[patient] = (d, y[mask][d["ids"]])
    if set(out) != set(read("rs-frozen")["patients"]):
        raise ValueError("Changed development cohort")
    return out


def evaluate(groups, rule, mode):
    hits = {}
    cost = 0
    for patient, (d, y) in groups.items():
        history = simulate(d, y, rule, mode)
        hits[patient] = sum(c == 3 for j, c in history)
        cost += len(history)
    return dict(
        patients=sum(v > 0 for v in hits.values()),
        hits=sum(hits.values()),
        outside208=sum(hits.values()) - hits["mitdb-208"],
        cost=cost,
    )


def main():
    groups = development()
    options = []
    for rule in product(
        (0.12, 0.18, 0.24, 0.30, 0.4), (0.2, 0.35, 0.5, 0.65, 0.8), (0.2, 0.4, 0.7), (0.2, 0.5, 0.8)
    ):
        row = evaluate(groups, rule, "active")
        if row["cost"] <= 4 * len(groups):
            options.append((row["patients"], row["outside208"], row["hits"], -row["cost"], rule))
    rule = max(options)[-1]
    results = {name: evaluate(groups, rule, name) for name in MODES}
    print(rule, results, flush=True)
    save(
        REPORT / "dc-frozen.json",
        dict(
            parent=digest(REPORT / "rs-frozen.json"),
            rule=rule,
            slpdb=digest(SOURCE),
            primary="active",
            low_confidence="sensitive",
            feasible=len(options),
            development=results,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
