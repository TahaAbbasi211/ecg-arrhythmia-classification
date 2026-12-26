"""Choose thresholds on development folds, then replay on patient-disjoint sets."""

import argparse
from itertools import product
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_data import CACHE, sha
from scripts.shot_data import OUT, SOURCES
from scripts.mlf_freeze import report
from scripts.verify_assets import digest
from src.research import REPORT, RUN, save
from src.shot_encoder import restore, embed
from src.shot_policy import NAMES, evidence, variants, select, review_ids, exploratory

GRID = (
    (0.4, 0.6, 0.75, 0.85, 0.9),
    (0.0, 0.1, 0.2, 0.3, 0.5),
    (0.6, 0.75, 0.85, 0.9, 0.95),
    (-0.05, 0.0, 0.01, 0.03, 0.05),
)
PRIMARY = "shot_5"


def load():
    cfg = json.loads((REPORT / "shot-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "dro-frozen.json") or set(cfg["weights"]) != set(NAMES):
        raise ValueError("Invalid parent")
    models = {}
    for name, value in cfg["weights"].items():
        file = RUN / f"shot-{name}.pt"
        if sha(file) != value:
            raise ValueError("Checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        models[name] = restore(state), state
    return cfg, models


def infer(x, prior, valid, labels, begin, models, index=None, followup=False):
    if index is None:
        z = {k: embed(*model, x) for k, model in models.items()}
    else:
        z = {k: model[index] for k, model in models.items()}

    if followup == "active":
        from src.shot_policy import active_ids

        stop = len(labels)
        ids = active_ids(prior[:stop], valid[:stop], {k: v[:stop] for k, v in z.items()})
        sparse = np.full(stop, -1, int)
        sparse[ids] = labels[ids]
        return dict(active=evidence(x, z, prior, valid, sparse, begin), requested=len(ids))
    values = {k: evidence(x, z, prior, valid, labels, begin, k) for k in (1, 3, 5)}
    if followup:
        stop = len(labels)
        ids = review_ids(prior[:stop], valid[:stop])
        sparse = np.full(stop, -1, int)
        sparse[ids] = labels[ids]
        values["budget"] = evidence(x, z, prior, valid, sparse, begin)
        values["pseudo"] = evidence(x, z, prior, valid, prior[:stop], begin)
        values["requested"] = len(ids)
    return values


def collect(db, models, followup=False):
    directory = OUT / db
    arms = {}
    for row in json.loads((directory / "index.json").read_text()):
        file = directory / row["file"]
        if sha(file) != row["sha256"]:
            raise ValueError("Changed inputs")
        with np.load(file) as b:
            y = b["y"]
            stop, begin = row["stop"], row["begin"]
            if stop != len(y) // 5 or begin != min(len(y), stop + 3):
                raise ValueError("Split changed")
            p = b["prior"]
            evidence_by_k = infer(
                b["x"],
                p,
                b["valid"],
                y[:stop],
                begin,
                models,
                b["index"] if db == "development" else None,
                followup,
            )
            meta = dict(
                n=len(y),
                stop=stop,
                begin=begin,
                shots=evidence_by_k["active" if followup == "active" else 5]["nshots"],
                removed=b["removed"],
            )
            if followup == "active":
                meta["requested"] = evidence_by_k["requested"]
            elif followup:
                meta.update(
                    requested=evidence_by_k["requested"],
                    budget_shots=evidence_by_k["budget"]["nshots"],
                    pseudo_shots=evidence_by_k["pseudo"]["nshots"],
                )
            arms.setdefault(row["arm"], []).append((row["patient"], b["cm"], meta, evidence_by_k, y, p))
    return arms


def choose(rows):
    # Prefer broad patient benefit, then gains beyond the largest contributor.
    options = []
    for rule in product(*GRID):
        sizes = []
        for key, _, _, values, y, _ in rows:
            ids = select(values[5], rule)
            if (y[ids] != 3).any():
                break
            if len(ids):
                sizes.append(len(ids))
        else:
            if sizes:
                options.append((len(sizes), sum(sizes) - max(sizes), sum(sizes), rule))
    if not options:
        raise ValueError("No pure operating point")
    return max(options)[-1], len(options)


def evaluate(rows, rule, followup=False):
    switches = {}
    ignored = {}
    units = []
    details = []
    for key, _, meta, values, y, p in rows:
        units.append(key)
        details.append(meta)
        if followup == "active":
            changes = dict(
                budget=select(values["active"], rule),
                independent=select(values["active"], rule, "independent"),
            )
        else:
            changes = (exploratory if followup else variants)(values, rule)
        for k, ids in changes.items():
            if len(np.unique(ids)) != len(ids) or (ids < meta["begin"]).any() or p[ids].any():
                raise ValueError("Invalid intervention")
            counts = np.bincount(y[ids], minlength=6)
            ignored[k] = ignored.get(k, 0) + int(counts[4])
            counts[4] = 0
            switches.setdefault(k, []).append(counts)
    cm = np.stack([r[1] for r in rows])
    out = report(
        units,
        cm,
        {k: np.stack(v) for k, v in switches.items()},
        primary="budget" if followup else PRIMARY,
    )
    out.update(details=details, ignored=ignored)
    return out


def freeze():
    models = {}
    weights = {}
    for k in NAMES:
        log = json.loads((REPORT / f"shot-{k}.json").read_text())
        weights[k] = sha(RUN / f"shot-{k}.pt")
        if weights[k] != log["folds"][-1]["sha256"]:
            raise ValueError("Checkpoint mismatch")
        models[k] = np.load(CACHE / f"shot-{k}.npy", mmap_mode="r")
    rows = collect("development", models)["full"]
    rule, n = choose(rows)
    print(rule, n, flush=True)
    data = evaluate(rows, rule)
    data["without_208"] = evaluate([r for r in rows if r[0] != "mitdb-208"], rule)
    for k, v in data["models"].items():
        print(k, v["by_truth"], v["benefit"])
    save(REPORT / "shot-development.json", data)
    save(
        REPORT / "shot-frozen.json",
        dict(
            rule=rule,
            grid=GRID,
            eligible=n,
            primary=PRIMARY,
            variants=list(data["models"]),
            parent=digest(REPORT / "dro-frozen.json"),
            weights=weights,
            cohorts={db: digest(OUT / db / "index.json") for db in ("development", *SOURCES)},
        ),
    )


def follow(db, active=False):
    cfg, models = load()
    if digest(OUT / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Invalid source")
    if db == "development":
        models = {k: np.load(CACHE / f"shot-{k}.npy", mmap_mode="r") for k in NAMES}
    out = {}
    mode = "active" if active else True
    for arm, rows in collect(db, models, mode).items():
        result = evaluate(rows, cfg["rule"], mode)
        print(db, arm, result["models"]["budget"]["by_truth"], flush=True)
        out[arm] = result
    prefix = "shot-active" if active else "shot-follow"
    save(REPORT / f"{prefix}-{db}.json", out)


def replay(db):
    cfg, models = load()
    if db not in SOURCES or cfg["cohorts"][db] != digest(OUT / db / "index.json"):
        raise ValueError("Invalid cohort")
    output = {}
    for arm, rows in collect(db, models).items():
        result = evaluate(rows, cfg["rule"])
        if list(result["models"]) != cfg["variants"]:
            raise ValueError("Variant mismatch")
        print(db, arm, result["reference"]["F"], result["models"][PRIMARY]["by_truth"], flush=True)
        output[arm] = result
    save(REPORT / f"shot-{db}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("freeze", "development", *SOURCES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--followup", action="store_true")
    mode.add_argument("--active", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.followup |= args.active
    with threadpool_limits(1):
        for db in args.sources:
            if db == "freeze" and not args.followup:
                freeze()
            elif args.followup and db != "freeze":
                follow(db, args.active)
            elif db in SOURCES:
                replay(db)
            else:
                parser.error("Use --followup for development, or freeze for primary development")
