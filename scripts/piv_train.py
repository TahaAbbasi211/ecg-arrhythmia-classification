"""Fit patient-invariant metrics and split domain-specific score and risk patients."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.cpr_cache import links
from scripts.dro_report import read
from scripts.piv_cache import cache, person, tasks
from scripts.verify_assets import digest
from src.piv import ALPHA, MODES, learn, project, votes, eligible, features, cutoff, recalibrate
from src.research import REPORT, save


def ordered(names):
    return sorted(names, key=lambda s: sha256(("piv-1/" + s).encode()).hexdigest())


def partitions(ids, previous):
    fit = previous["bank"]
    sv = [p for p in previous["score"] if p.startswith("svdb-")]
    score = sorted((set(previous["score"]) - set(sv)) | set(previous["risk"]))
    edb = ordered([p for p in ids if p.startswith("edb-") and p not in score])[:20]
    lt = ordered([p for p in ids if p.startswith("ltstdb-")])
    if len(lt) != 80 or len(sv) != 19 or len(edb) != 20:
        raise ValueError("Unexpected calibration partitions")
    plans = {"svdb": dict(score=[], risk=sv), "edb": dict(score=[], risk=edb)}
    for j in range(4):
        test = lt[j::4]
        risk = lt[(j + 1) % 4 :: 4]
        plans[f"fold{j}"] = dict(test=test, risk=risk, score=sorted(set(lt) - set(test) - set(risk)))
    for plan in plans.values():
        members = fit + score + plan["score"] + plan["risk"] + plan.get("test", []) + ["svdb-852"]
        if len(set(members)) != len(members) or not set(members) <= set(ids):
            raise ValueError("Overlapping or missing patients")
    return dict(fit=fit, score=score, plans=plans, alpha=ALPHA)


@lru_cache(None)
def population():
    mapping = links()
    people = {}
    for item in tasks():
        people.setdefault(person(item, mapping), []).append(item)
    return people


def protocol():
    groups = partitions(population(), read("mar-frozen")["protocol"])
    paths = [
        Path("src/piv.py"),
        Path("scripts/piv_cache.py"),
        Path("scripts/piv_train.py"),
        Path("src/mar_guard.py"),
        Path("src/mar.py"),
        Path("scripts/mar_freeze.py"),
        REPORT / "mar-frozen.json",
        REPORT / "mar-records.json",
        REPORT / "mar-summary.json",
    ]
    return dict(**groups, sources={p.as_posix(): digest(p) for p in paths})


def collect(names):
    rows = []
    for name in names:
        for item in population()[name]:
            with np.load(cache(*item)) as a:
                idx = a["idx"]
                if not len(idx):
                    continue
                v = votes(a["p"], a["prior"], a["keep"], idx)
                rows.append((a["x"], a["prob"], a["m"], v, a["y"][idx], np.repeat(name, len(idx))))
    if not rows:
        return None
    return tuple(np.concatenate(a) for a in zip(*rows, strict=True))


def transform(data, metric, mode):
    x, prev, m, v, y, u = data
    h = project(x, metric)
    return features(prev, h, v, mode), h


def train():
    info = protocol()
    fit = collect(info["fit"])
    score = collect(info["score"])
    metrics = {
        name: learn(fit[0], fit[-2], fit[-1], weight)
        for name, weight in (("full", 3.0), ("ordinary", 0.0))
    }
    heads = {}
    print("training", len(fit[0]), len(set(fit[-1])), len(score[0]), len(set(score[-1])), flush=True)
    for mode in MODES:
        metric = metrics["ordinary" if mode == "ordinary" else "full"]
        a, _ = transform(score, metric, mode)
        heads[mode] = dict(weights=recalibrate(a, *score[-2:]), domains={})
    for key, plan in info["plans"].items():
        local = collect(plan["score"])
        risk = collect(plan["risk"])
        for mode, head in heads.items():
            metric = metrics["ordinary" if mode == "ordinary" else "full"]
            b = head["weights"]
            if local is not None:
                a, _ = transform(local, metric, mode)
                b = recalibrate(a, *local[-2:], base=b)
            if risk is None:
                head["domains"][key] = dict(weights=b, maxima={}, limit=1.0)
                continue
            x, prev, m, v, y, u = risk
            a, h = transform(risk, metric, mode)
            q = expit(a @ b)
            r = eligible(x, m, v, h, q, mode)
            head["domains"][key] = dict(weights=b, **cutoff(plan["risk"], u, y, q, r))
    return dict(protocol=info, metrics=metrics, heads=heads)


def domain(person, cfg):
    if person.startswith("ltstdb-"):
        return next(
            (k for k, v in cfg["protocol"]["plans"].items() if person in v.get("test", [])), None
        )
    group = person.split("-")[0]
    return group if group in ("svdb", "edb") else None


def infer(a, person, cfg, mode="full"):
    key = domain(person, cfg)
    head = cfg["heads"][mode]
    layer = head["domains"].get(key, head)
    idx, x = a["idx"], a["x"]
    metric = cfg["metrics"]["ordinary" if mode == "ordinary" else "full"]
    h = project(x, metric)
    v = votes(a["p"], a["prior"], a["keep"], idx)
    score = expit(features(a["prob"], h, v, mode) @ layer["weights"])
    r = eligible(x, a["m"], v, h, score, mode)
    return score, r, layer.get("limit", 1.0), h, v


if __name__ == "__main__":
    save(REPORT / "piv-frozen.json", train())
