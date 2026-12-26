"""Audit changes against the full-timeline conformal parent, including deferred beats."""

import argparse
import numpy as np
from scripts.cp_report import DATABASES, patient, frozen, read
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.domain_review import VARIANTS, changes
from src.conformal_review import decide
from src.research import CFG, REPORT, save


def audit(row, parent, policy):
    calls = {i: (score, y) for i, score, y in parent["calls"]}
    seen = set()
    for i, p, src, y, *_ in row["items"]:
        if i in seen or y not in range(6) or i < 0:
            raise ValueError("Invalid detection")
        if p == 3:
            if (
                i not in calls
                or y != calls[i][1]
                or calls[i][0] is None
                or src != (3 if decide(calls[i][0], policy)[1] == "F" else 6)
            ):
                raise ValueError("Changed proposal")
        elif i in calls or p != src:
            raise ValueError("Changed source")
        seen.add(i)
    if len(seen) > row["n"] or any(i not in seen and s is not None for i, (s, _) in calls.items()):
        raise ValueError("Incomplete proposals")


def replay(row, base, cfg, variant):
    after = base.copy()
    actions = changes([r[:3] + r[4:] for r in row["items"]], cfg, variant)
    unknown = 0
    for i, _, src, y, *_ in row["items"]:
        if i not in actions:
            continue
        if y == 4:
            unknown += 1
            continue
        after[y, src] -= 1
        after[y, actions[i]] += 1
    np.testing.assert_array_equal(base.sum(1), after.sum(1))
    np.testing.assert_array_equal(base[:, [0, 1, 5]], after[:, [0, 1, 5]])
    if (after < 0).any():
        raise ValueError("Inconsistent transition")
    return after, unknown


def metrics(before, after, unknown):
    a = summary(before.sum(0))
    b = summary(after.sum(0))
    delta = after - before
    gained = delta[:, 3, 3]
    reduced = -(delta[:, 2, 3] + delta[:, 3, 2])
    sample = np.random.default_rng(CFG["seed"]).integers(
        len(gained), size=(CFG["bootstrap"], len(gained))
    )

    def interval(v):
        return np.quantile(v[sample].sum(1), [0.025, 0.975]).tolist()

    def safe(c, metric):
        return a[c][metric] is None or b[c][metric] is not None and b[c][metric] >= a[c][metric]

    protected = all(safe(c, m) for c in "NSV" for m in ("precision", "recall", "f1"))
    precision = safe("F", "precision")
    return dict(
        after=b,
        protected=protected,
        precision=precision,
        unknown=unknown,
        correct_V_lost=int((-delta[:, 2, 2]).sum()),
        recall_gain=int(gained.sum()),
        beneficiaries=int((gained > 0).sum()),
        hurt=int((gained < 0).sum()),
        outside_largest=int(gained.sum() - gained.max(initial=0)),
        gain_interval=interval(gained),
        fewer_errors=int(reduced.sum()),
        error_interval=interval(reduced),
        review_delta=int(delta[:, :, 6].sum()),
        fp_delta=int(delta[:, :, 3].sum() - gained.sum()),
        success=bool(protected and precision and gained.sum() > 0 and reduced.sum() > 0),
    )


def report(db):
    cfg = read("ha-frozen")
    data = read("ha-" + db)
    if (
        data["frozen"] != digest(REPORT / "ha-frozen.json")
        or data["parent"] != digest(REPORT / f"cp-{db}.json")
        or cfg["parent"] != digest(REPORT / "cp-frozen.json")
    ):
        raise ValueError("Changed replay inputs")
    reference = read("cp-" + db)
    if reference["frozen"] != cfg["parent"]:
        raise ValueError("Changed comparator")
    parent = reference["groups"]
    policy = frozen()["primary"]
    if data["groups"].keys() != parent.keys():
        raise ValueError("Different arms")
    results = {}
    for arm, rows in data["groups"].items():
        old = parent[arm]
        if rows.keys() != old.keys():
            raise ValueError("Different cohort")
        for key, row in rows.items():
            audit(row, old[key], policy)
        base = np.stack([patient(old[k], policy, "combined")[0] for k in rows])
        methods = {}
        for variant in VARIANTS:
            pairs = [replay(row, base[i], cfg, variant) for i, row in enumerate(rows.values())]
            methods[variant] = metrics(base, np.stack([a for a, _ in pairs]), sum(n for _, n in pairs))
        results[arm] = dict(patients=len(rows), before=summary(base.sum(0)), methods=methods)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    out = {db: report(db) for db in (*DATABASES, "ltstdb")}
    if args.write:
        save(REPORT / "ha-summary.json", out)
    if out != read("ha-summary"):
        raise ValueError("Report drift")
    for db, g in out.items():
        for arm, r in g.items():
            for name, m in r["methods"].items():
                print(
                    db,
                    arm,
                    name,
                    *[
                        m[k]
                        for k in (
                            "recall_gain",
                            "fp_delta",
                            "fewer_errors",
                            "correct_V_lost",
                            "beneficiaries",
                            "success",
                        )
                    ],
                )
