"""Check folds, unseen manifests, label budgets, paired results and protected classes offline."""

import json
import numpy as np
from scripts.al_report import folds
from scripts.tcp_fetch import FILE, EXTRA, DATABASES, CONFIRMATION
from scripts.tcp_study import OLD, load, read, report, apply, summary
from src.bayesian_review import horizon
from src.datasets import spec
from src.temporal_review import CAP


def check_inputs(cfg):
    folds()
    trained = read("al-training")["models"]["primary"]["folds"]
    patients = {k: i for i, row in enumerate(trained[:-1]) for k in row["test"]}
    assert len(patients) == 54 and cfg["folds"] == patients
    sets = json.loads(FILE.read_text())
    extra = json.loads(EXTRA.read_text())["ltafdb"]
    assert set(sets) == set(DATABASES)
    assert len(sets["stdb"]) == 28 and len(sets["ltafdb"]) == 12 and len(extra) == 16
    assert not set(extra).intersection(sets["ltafdb"])
    assert not (set(extra) | set(sets["ltafdb"])).intersection(spec("ltafdb")["records"])
    sets[CONFIRMATION] = extra
    for db, g in sets.items():
        name = "ltafdb" if db == CONFIRMATION else db
        assert not {f"{name}-{k}" for k in g}.intersection(trained[-1]["train"])
    assert len({r["dat"] for g in sets.values() for r in g.values()}) == 56
    return sets


def validate_path(row):
    trace = row["reviews"]
    n = row["n"]
    ids = [t[0] for t in trace]
    assert len(set(ids)) == len(ids) <= 15
    step = 0
    known = set()
    for j, (i, c, w, u) in enumerate(trace):
        assert c in range(6) and 0 <= i < horizon(n, w) and 0 <= w <= 10
        if w:
            assert step < w and i >= horizon(n, w - 1)
            assert not {0, 3} <= known and u >= 0.16 - 1e-7
        else:
            assert step == 0 and j < 5
        known.add(c)
        step = w
    assert row["begin"] == min(n, horizon(n, step) + 3)


def protected(old, new):
    for a, b in zip(old, new, strict=True):
        assert a[3, 3] == b[3, 3]
        for c in "NSV":
            u, v = summary(a)[c], summary(b)[c]
            for k in ("recall", "precision", "f1"):
                if u[k] is not None and (v[k] is None or v[k] < u[k]):
                    return False
    return True


def verify(db, arm, d, cohorts):
    before = np.array(d["reference_cm"])
    assert before.shape == (len(d["keys"]), 6, 7)
    assert (before >= 0).all() and summary(before.sum(0)) == d["reference"]
    if db in cohorts:
        assert d["keys"] == list(cohorts[db])
    else:
        prev = read("bal-v-" + db)[arm]
        assert prev["keys"] == d["keys"] and prev["after"] == d["reference"]
        assert [x["reviews"] for x in d["details"]] == [
            item["path"] for item in read("bal-" + db)[arm]["models"]["adaptive"]["logs"]
        ]
    for row in d["details"]:
        validate_path(row)
    for name, m in d["models"].items():
        changes = m["changes"]
        for log, group in zip(d["details"], changes, strict=True):
            assert (
                len({i for i, y, c in group}) == len(group) <= (CAP if name.startswith("final_") else 10)
            )
            assert all(log["begin"] <= i < log["n"] for i, y, c in group)
            if name.startswith("final_"):
                assert {c for i, y, c in group} <= {r[1] for r in log["reviews"]}
        for k, v in report(before, changes).items():
            np.testing.assert_equal(v, m[k])
    for key in ("final_full", "final_risk"):
        result = d["models"][key]
        after = apply(before, result["changes"])
        ok = not result["lost_F"] and protected(before, after)
        print(
            db,
            arm,
            key,
            result["removed"],
            result["incorrect"],
            result["benefit"],
            result["outside_largest"],
            "protected",
            ok,
        )
        if key == "final_risk" and not ok:
            raise ValueError(f"Regression on {db} {arm}")


if __name__ == "__main__":
    cohorts = check_inputs(load())
    for db in ("development", *OLD, *cohorts):
        for arm, d in read("tcp-" + db).items():
            verify(db, arm, d, cohorts)
