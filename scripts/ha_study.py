"""Check the exact frozen comparator and score new patient-level interventions."""

import argparse
import json
from threadpoolctl import threadpool_limits

from scripts.cp_study import archive, leipzig
from scripts.cp_report import DATABASES, frozen, read
from scripts.verify_assets import digest
from src.domain_review import inference
from src.conformal_review import select
from src.research import REPORT, RUN


def load():
    cfg = read("ha-frozen")
    file = RUN / "ha-models.json"
    if cfg["models"] != digest(file) or cfg["parent"] != digest(REPORT / "cp-frozen.json"):
        raise ValueError("Changed parent or expert")
    return cfg, json.loads(file.read_text())


def record(args, y, cm, bundle):
    cfg, models, model, policy = bundle
    from scripts.cp_study import record as parent

    reference = parent(args, y, cm, model)
    decisions = select({i: s for i, s, _ in reference["calls"]}, policy)
    x, _, p, valid, ranks = args
    ids, scores, uncertainty = inference(x, p, valid, ranks, models, cfg)
    # All original F calls plus every possible rescue in any ablation.
    use = (p[ids] == 3) | (scores[:, 3:].max(1) >= cfg["floor"])
    items = []
    for i, sc, u in zip(ids[use], scores[use], uncertainty[use], strict=True):
        prior = 6 if i in decisions and decisions[i][1] == "REVIEW" else p[i]
        items.append([int(i), int(p[i]), int(prior), int(y[i]), float(u), *sc.tolist()])
    return dict(reference=reference, items=items, n=len(ids))


def run(db, bundle):
    cfg = bundle[0]
    groups = leipzig(bundle, record) if db == "leipzig" else archive(db, bundle, record)
    if db == "ltstdb":
        # The previous conformal study did not include this archive.
        baseline = {
            arm: {k: row["reference"] for k, row in rows.items()} for arm, rows in groups.items()
        }
        (REPORT / "cp-ltstdb.json").write_text(
            json.dumps(
                dict(groups=baseline, frozen=digest(REPORT / "cp-frozen.json")),
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
    old = read("cp-" + db)["groups"]
    if groups.keys() != old.keys():
        raise ValueError("Unexpected arm")
    for arm, rows in groups.items():
        if rows.keys() != old[arm].keys():
            raise ValueError("Unexpected cohort")
        for key, row in rows.items():
            train_id = "mitdb-" + key if db == "mitdb" else db + "-" + key
            if train_id in cfg["folds"]:
                raise ValueError("Patient overlap")
            ref = row.pop("reference")
            prior = old[arm][key]
            if prior["cm"] != ref["cm"] or prior["calls"] != ref["calls"]:
                raise ValueError(f"Different baseline for {db}/{key}")
    output = dict(
        groups=groups, frozen=digest(REPORT / "ha-frozen.json"), parent=digest(REPORT / f"cp-{db}.json")
    )
    (REPORT / f"ha-{db}.json").write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(db, {k: len(v) for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    from scripts.tcp_study import load as temporal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=(*DATABASES, "ltstdb"))
    with threadpool_limits(1):
        bundle = (*load(), temporal()["models"]["full"], frozen()["primary"])
        for db in parser.parse_args().sources:
            run(db, bundle)
