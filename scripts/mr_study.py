"""Frozen metric assessment on matched candidate beats and complete patient timelines."""

import argparse
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.cp_study import archive, leipzig
from scripts.cp_report import DATABASES, frozen, read
from scripts.ha_study import load as domain
from scripts.verify_assets import digest
from src.domain_review import inference, changes
from src.conformal_review import select
from src.replay_metric import score, load, MODES
from src.research import REPORT


def extract(args, y, cm, bundle):
    x, _, p, valid, ranks = args
    models, cfg, trees = bundle
    ids, ev, prob = score(x, p, valid, ranks, p, models)
    all_ids, previous, _ = inference(x, p, valid, ranks, trees, cfg)
    old = previous[np.searchsorted(all_ids, ids), 3]
    return dict(p=p, y=y, ids=ids, ev=ev, prob=prob, old=old, cm=cm)


def rank_metrics(y, s):
    active = np.isin(y, [2, 3])
    target = y[active] == 3
    result = dict(n=len(target), n_f=int(target.sum()))
    if target.any() and not target.all():
        result["ap"] = [float(average_precision_score(target, v)) for v in s[active].T]
        result["auc"] = [float(roc_auc_score(target, v)) for v in s[active].T]
    return result


def patient(data, cp, ha, cfg, policy):
    p, y = data["p"], data["y"]
    np.testing.assert_array_equal(cp["cm"], data["cm"])
    calls = {i: s for i, s, label in cp["calls"]}
    if list(calls) != np.flatnonzero(p == 3).tolist() or any(
        y[i] != label for i, _, label in cp["calls"]
    ):
        raise ValueError("Mismatched F proposals")
    base = p.copy()
    for i, (_, action) in select(calls, policy).items():
        if action == "REVIEW":
            base[i] = 6
    for i, orig, prior, label, *_ in ha["items"]:
        if p[i] != orig or base[i] != prior or y[i] != label:
            raise ValueError("Mismatched parent")
    for i, c in changes([r[:3] + r[4:] for r in ha["items"]], cfg, "guarded").items():
        base[i] = c
    ids = data["ids"]
    keep = base[ids] == p[ids]
    ids = ids[keep]
    ev = data["ev"][keep]
    probs = data["prob"][keep]
    ranking = rank_metrics(y[ids], np.column_stack([data["old"][keep], probs[:, :2].mean(1), probs]))
    # All tested rules require rank >= .45. Retain the full forward and reverse candidate pool.
    rows = [
        [int(i), int(p[i]), int(y[i]), *r.tolist()] for i, r in zip(ids, ev, strict=True) if r[0] >= 0.45
    ]
    return dict(ranking=ranking, rows=rows)


def run(db, bundle):
    data = leipzig(bundle, extract) if db == "leipzig" else archive(db, bundle, extract)
    cp = read("cp-" + db)["groups"]
    ha = read("ha-" + db)["groups"]
    policy = frozen()["primary"]
    cfg = bundle[1]
    result = {}
    if data.keys() != cp.keys() or data.keys() != ha.keys():
        raise ValueError("Arm drift")
    for arm, group in data.items():
        if group.keys() != cp[arm].keys() or group.keys() != ha[arm].keys():
            raise ValueError("Cohort drift")
        result[arm] = {k: patient(r, cp[arm][k], ha[arm][k], cfg, policy) for k, r in group.items()}
    out = dict(
        parent=digest(REPORT / f"ha-{db}.json"),
        frozen=digest(REPORT / "mr-frozen.json"),
        scores=["domain", "paired", *MODES],
        groups=result,
    )
    (REPORT / f"mr-{db}.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(db, {k: len(v) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=(*DATABASES, "ltstdb"))
    with threadpool_limits(1):
        bundle = (load()[1], *domain())
        for db in parser.parse_args().sources:
            run(db, bundle)
