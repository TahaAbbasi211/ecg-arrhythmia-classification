"""Check the frozen grid, sequential review costs and patient-level event accounting."""

import numpy as np
from scripts.al_report import folds
from scripts.dro_report import audit, read
from scripts.frec_metrics import paired, update
from scripts.vft_metrics import summary
from scripts.shot_report import SOURCES, reference
from scripts.verify_assets import digest
from src.bayesian_review import INTERMEDIATE, LATE_RULE, horizon
from src.research import REPORT


def check_path(log, n, policy, seed):
    path = log["path"]
    mode = policy.get("mode", "adaptive")
    moving = mode not in ("fixed", "prefix")
    limit = policy.get("limit", 15)
    assert 5 <= len(path) <= limit <= 15
    assert len({r[0] for r in path}) == len(path)
    assert [r[:2] for r in path[:5]] == seed[:5]
    seen = set()
    last = 0
    for j, (i, y, step, u) in enumerate(path):
        assert y in range(6) and 0 <= step <= 10 and 0 <= i < horizon(n, step)
        assert np.isfinite(u) and u >= 0
        if j < 5:
            assert step == 0 and u == 0
        else:
            assert mode == "fixed" or not {0, 3} <= seen
            assert mode == "fixed" or u + 1e-7 >= policy["cost"]
            if moving:
                assert step > last and i >= horizon(n, step - 1)
            else:
                assert step == 0
        seen.add(y)
        last = step
    supported = {0, 3} <= seen
    reason = (
        "supported" if supported and mode != "fixed" else "limit" if len(path) == limit else "exhausted"
    )
    assert reason == log["reason"]
    assert log["begin"] == min(n, horizon(n, last) + 3)
    return int(supported)


def check_changes(log, begin, n, supported, counts):
    rows = log["changes"]
    assert len({i for i, y in rows}) == len(rows) <= 3
    assert not rows or supported
    assert all(begin <= i < n and y in range(6) for i, y in rows)
    c = np.bincount([y for _, y in rows], minlength=6)
    assert not c[4]
    np.testing.assert_array_equal(c, counts)


def check_arm(base, seeds, primary, follow, cfg):
    assert base["keys"] == primary["keys"] == follow["keys"] == seeds["keys"]
    assert set(primary["models"]) == set(cfg["policies"])
    assert set(follow["models"]) == {"adaptive", "no_bayes", "no_shape", "exhaustive"}
    for result in (primary, follow):
        models = result["models"]
        audit(
            dict(
                reference=base["reference"],
                reference_cm=base["reference_cm"],
                keys=base["keys"],
                models=models,
                paired=models["adaptive"]["paired"],
            ),
            "adaptive",
        )
        for name, m in models.items():
            logs = primary["models"][name]["logs"]
            costs = sum(len(entry["path"]) for entry in logs)
            assert m["labels"] == costs and m["ignored"] == 0
            supported = 0
            for row, seed, log, dec, counts in zip(
                base["details"], seeds["traces"], logs, m["logs"], m["by_unit"], strict=True
            ):
                ok = check_path(log, row["n"], cfg["policies"][name], seed["active"])
                check_changes(dec, log["begin"], row["n"], ok, counts)
                supported += ok
            assert m["supported"] == supported
            np.testing.assert_equal(
                paired(np.array(base["reference_cm"]), np.array(m["by_unit"])), m["paired"]
            )
    return follow["models"]["adaptive"]


def check_ventricular(base, primary, follow, result):
    assert result["keys"] == base["keys"]
    before = update(np.array(base["reference_cm"]), np.array(follow["by_unit"]))
    after = before.copy()
    logs = primary["models"]["adaptive"]["logs"]
    for i, (log, detail, changes, f) in enumerate(
        zip(logs, base["details"], result["changes"], follow["logs"], strict=True)
    ):
        ids = {j for j, y in changes}
        assert len(ids) == len(changes) <= 10 and not ids.intersection(j for j, _ in f["changes"])
        if ids:
            assert {0, 2} <= {r[1] for r in log["path"]}
        assert all(log["begin"] <= j < detail["n"] and y == 2 for j, y in changes)
        after[i, 2, 3] -= len(ids)
        after[i, 2, 2] += len(ids)
    assert (after >= 0).all()
    np.testing.assert_array_equal(before.sum(2), after.sum(2))
    assert summary(before.sum(0)) == result["before"]
    assert summary(after.sum(0)) == result["after"]
    return int((before - after)[:, 2, 3].sum())


def verify(db, cfg):
    base = read(f"shot-{db}")
    if db == "development":
        base = {"full": base}
    seeds, primary, follow, old = [read(k + db) for k in ("al-", "bal-", "bal-follow-", "al-guard-")]
    ventricular = read("bal-v-" + db)
    assert set(base) == set(primary) == set(follow) == set(old) == set(ventricular)
    for arm, data in base.items():
        ref = reference(db, arm)
        for key, row, cm in zip(data["keys"], data["details"], data["reference_cm"], strict=True):
            np.testing.assert_array_equal(ref[key], np.array(cm) + row["removed"])
        p = primary[arm]
        np.testing.assert_array_equal(
            p["models"]["fixed5"]["by_unit"], old[arm]["models"]["intermediate_5"]["by_unit"]
        )
        m = check_arm(data, seeds[arm], p, follow[arm], cfg)
        fixed = check_ventricular(data, p, m, ventricular[arm])
        if db == "development":
            for k, v in cfg["grid"][str(cfg["cost"])].items():
                np.testing.assert_equal(v, p["models"]["adaptive"][k])
        print(
            db,
            arm,
            m["labels"],
            m["by_truth"],
            m["benefit"],
            m["paired"]["F"]["recall"],
            "corrected V",
            fixed,
        )


def main():
    folds()
    cfg = read("bal-frozen")
    assert cfg["parent"] == digest(REPORT / "al-frozen.json")
    assert tuple(cfg["rule"]) == INTERMEDIATE and tuple(cfg["late_rule"]) == LATE_RULE
    assert set(cfg["cohorts"]) == set(SOURCES)
    assert cfg["policies"]["adaptive"] == dict(cost=cfg["cost"])
    for db in SOURCES:
        verify(db, cfg)


if __name__ == "__main__":
    main()
