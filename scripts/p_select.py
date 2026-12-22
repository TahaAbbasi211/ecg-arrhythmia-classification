"""DS1 and INCART are development sources. Rank only on patient-grouped OOF."""

import numpy as np
from sklearn.metrics import average_precision_score
from scripts.p_train import development
from scripts.s_guard import aggregate
from scripts.s_select import counts
from src.p_decision import decide, screen, protected_score
from src.research import REPORT, RUN, save


def assess(data, prob):
    domains = np.char.startswith(data["subjects"], "incartdb-")
    sources = []
    for which in (False, True):
        records = domains == which
        ids = records[data["rec"]]
        sources.append((data["scores"][ids], prob[ids], data["y"][ids], data["missed"][records].sum(0)))
    return screen(sources)


def evaluate(data, prob, setting):
    base = data["scores"].argmax(1)
    new = decide(data["scores"], prob, setting)
    np.testing.assert_array_equal(base == 2, new == 2)
    rows = {}
    for key in np.unique(data["subjects"]):
        records = data["subjects"] == key
        ids = records[data["rec"]]
        rows[key] = {
            k: counts(data["y"][ids], pred[ids], data["missed"][records].sum(0))
            for k, pred in (("reference", base), ("candidate", new))
        }
    return aggregate(rows)


def rank(report):
    return bool(report["eligible"]), report["best"]["min_gain"], report["best"]["mean_gain"]


def select():
    d = development()
    with np.load(RUN / "p-context.npz") as ctx:
        features = ctx["f"]
    results = {}
    raw = {}
    for name in ("hybrid", "cnn_rr", "blend", "hybrid42", "cnn", "ds1_only", "rr_tree", "p_tree"):
        if name == "blend":
            prob = (2 * raw["hybrid"] + raw["cnn_rr"]) / 3
        else:
            filename = "hybrid" if name == "hybrid42" else name
            scores = np.load(RUN / f"p-{filename}.npy")
            if scores.shape[1] != len(d["y"]) or not np.isfinite(scores).all():
                raise ValueError(name)
            prob = scores[0] if name == "hybrid42" else scores.mean(0)
        raw[name] = prob
        reports = []
        for floor in (None, 0.75, 0.9, 0.95):
            report = assess(d, protected_score(d["scores"], prob, features, floor))
            report["qrs_floor"] = floor
            reports.append(report)
        best = max(reports, key=rank)
        results[name] = dict(
            best,
            grid_summary=[
                dict(floor=v["qrs_floor"], eligible=v["eligible"], gain=v["best"]["min_gain"])
                for v in reports
            ],
        )
        # Average precision on all matched N/S rows, before any guard or weighting.
        ap = []
        for incart in (False, True):
            subset = (np.char.startswith(d["subjects"][d["rec"]], "incartdb-") == incart) & (d["y"] < 2)
            ap.append(average_precision_score(d["y"][subset], prob[subset]))
        results[name]["average_precision"] = ap
        print(name, best["qrs_floor"], best["eligible"], best["best"]["min_gain"], ap, flush=True)
    options = [n for n in ("hybrid", "cnn_rr", "blend") if results[n]["eligible"]]
    chosen = max(options, key=lambda k: rank(results[k])) if options else None
    save(
        REPORT / "p-selection.json",
        dict(sources=["mitdb DS1", "incartdb"], models=results, chosen=chosen),
    )
    if chosen:
        point = results[chosen]["best"]["setting"]
        pred = protected_score(d["scores"], raw[chosen], features, results[chosen]["qrs_floor"])
        save(REPORT / "p-oof.json", evaluate(d, pred, point))


if __name__ == "__main__":
    select()
