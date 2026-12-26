"""Check patient separation, annotation costs and paired event metrics without raw data."""

import numpy as np
from scripts.dro_report import read, audit
from scripts.frec_metrics import paired
from scripts.shot_report import SOURCES, folds as shot_folds, reference
from scripts.verify_assets import digest
from src.active_review import BUDGETS, STRATEGIES
from src.research import REPORT


def folds():
    shot_folds()
    cfg = read("al-frozen")
    assert cfg["parent"] == digest(REPORT / "shot-frozen.json")
    assert cfg["training"] == digest(REPORT / "al-training.json")
    assert read("al-exemplar")["parent"] == digest(REPORT / "al-frozen.json")
    assert cfg["primary"] == "active_15" and set(cfg["cohorts"]) == set(SOURCES)
    for name, model in read("al-training")["models"].items():
        drop = {"mitdb-208"} if name == "exclude" else set()
        for row, ref in zip(model["folds"], read("dro-full")["folds"], strict=True):
            train = set(row["train"])
            assert train == set(ref["train"]) - drop and not train.intersection(row["test"])
            assert set(row["test"]) == set(ref["test"])
            assert set(row["positive"]) <= train and row["counts"][4] == 0
    return cfg


def check_trace(trace, stop):
    assert set(trace) == set(STRATEGIES)
    for path in trace.values():
        assert len({i for i, _ in path}) == len(path) <= min(15, stop)
        assert all(0 <= i < stop and y in range(6) for i, y in path)
    assert len({len(v) for v in trace.values()}) == 1


def check(data, base, traces):
    assert data["keys"] == base["keys"]
    models = data["models"]
    before = np.array(base["reference_cm"])
    costs = {}
    for name, m in models.items():
        strategy, budget = name.split("_")
        budget = int(budget)
        assert budget in BUDGETS
        if strategy not in STRATEGIES:
            strategy = "active"
        paths = [t[strategy][:budget] for t in traces]
        eligible = 0
        for seq, changes, ps, detail in zip(
            paths, m["by_unit"], m["pseudo"], base["details"], strict=True
        ):
            supported = {0, 3} <= {y for i, y in seq}
            eligible += supported
            assert not (sum(changes) or sum(ps)) or supported
            assert len(ps) == 2 and 0 <= min(ps) <= max(ps) <= 16
            assert sum(ps) + len(seq) <= detail["stop"]
            if name.startswith("verified"):
                assert not sum(ps)
            if name != "uncapped_15":
                assert sum(changes) <= 3
        assert m["ignored"] == 0
        costs[name] = [sum(map(len, paths)), eligible]
    primary = next(iter(models))
    for name, m in models.items():
        if "paired" in m:
            np.testing.assert_equal(paired(before, np.array(m["by_unit"])), m["paired"])
    audit(
        dict(
            reference=base["reference"],
            reference_cm=before,
            keys=data["keys"],
            paired=models[primary]["paired"],
            models={
                k: dict(m, harmed_N=int((np.array(m["by_unit"])[:, 0] > 0).sum()))
                for k, m in models.items()
            },
        ),
        primary,
    )
    return costs


def verify(db, cfg):
    prior = read("shot-" + db)
    if db == "development":
        prior = {"full": prior}
    groups = [read(prefix + db) for prefix in ("al-", "al-follow-", "al-guard-", "al-controls-")]
    assert all(set(g) == set(prior) for g in groups)
    for arm, base in prior.items():
        ref = reference(db, arm)
        d = groups[0][arm]
        assert sorted(ref) == base["keys"] and list(d["models"]) == cfg["variants"]
        for g, modes in zip(
            groups[1:3], (("active", "verified"), ("shot", "centroid", "intermediate")), strict=True
        ):
            assert list(g[arm]["models"]) == [f"{k}_{b}" for b in BUDGETS for k in modes]
        assert set(groups[3][arm]["models"]) == {
            f"{k}_{b}" for b in BUDGETS for k in ("verified", "semi", "greedy", "uncertain", "uniform")
        }
        for key, row, cm, trace in zip(
            base["keys"], base["details"], base["reference_cm"], d["traces"], strict=True
        ):
            assert row["stop"] == row["n"] // 5 and row["begin"] == min(row["n"], row["stop"] + 3)
            np.testing.assert_array_equal(ref[key], np.array(cm) + row["removed"])
            check_trace(trace, row["stop"])
        costs = [check(g[arm], base, d["traces"]) for g in groups]
        for b in BUDGETS:
            assert costs[0][f"active_{b}"][0] == b * len(base["keys"])
        print(db, arm, [costs[0][f"active_{b}"] for b in BUDGETS])
        for group in groups:
            print(
                " ".join(
                    f"{k}={m['recovered']}/{m['extra_false_F']}/{m['lost_N']}"
                    for k, m in group[arm]["models"].items()
                    if sum(m["by_truth"])
                )
            )


if __name__ == "__main__":
    cfg = folds()
    for db in SOURCES:
        verify(db, cfg)
