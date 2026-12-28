"""Separate patient splits for score recalibration, risk and evaluation."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.special import expit
from scripts.cpr_cache import cache, cohorts, links, patient
from scripts.cpr_freeze import protocol as previous
from scripts.dro_report import read
from scripts.mar_more import cache as later
from scripts.verify_assets import digest
from src.mar import MODES, ALPHA, conformal, design, fit, gate, parent, retrieve
from src.research import REPORT, save


@lru_cache(None)
def settings():
    cfg = read("cpr-frozen")
    if previous() != cfg["protocol"]:
        raise ValueError("Changed retrieval protocol")
    return cfg, links()


def unit(d, k, mapping):
    return patient(d.removeprefix("later-"), k, mapping)


def inputs(d, k):
    cfg, mapping = settings()
    person = unit(d, k, mapping)
    file = later(d[6:], k) if d.startswith("later-") else cache(d, k)
    with np.load(file) as a:
        row = {key: a[key] for key in ("p", "base", "times", "labels", "y")}
        prior, keep, idx, x, p = [a[key] for key in ("prior", "keep", "idx", "x", "prob")]
    before, i, x, p, old, retr, h = parent(prior, keep, idx, x, p, person, cfg)
    m = retrieve(x, person, cfg["bank"])
    return person, row, keep, before, i, x, p, old, retr, h, m


def split():
    mapping = links()
    parts = cohorts()
    rows = read("cpr-records")
    pool = parts["test"] + parts["long"] + parts["additional"]
    eligible = {
        unit(d, k, mapping) for d, k in pool if d != "svdb" and rows[d][k]["36"]["candidates"] > 0
    }
    order = sorted(eligible, key=lambda v: sha256(("mar-1/" + v).encode()).hexdigest())
    risk = set(order[:20])
    if len(risk) != 20:
        raise ValueError("Missing risk patients")
    return sorted(risk), [item for item in pool if unit(*item, mapping) in risk]


def protocol():
    groups = settings()[0]["protocol"]["groups"]
    risk, _ = split()
    if set(risk) & set(groups["fit"] + groups["calibrate"] + groups["target"] + groups["ltstdb"]):
        raise ValueError("Risk cohort overlap")
    files = [REPORT / (n + ".json") for n in ("cpr-frozen", "cpr-records", "cpr-summary")]
    files += [
        Path(p)
        for p in ("src/mar.py", "scripts/mar_freeze.py", "src/cpr_guard.py", "scripts/mar_more.py")
    ]
    return dict(
        risk=risk,
        score=groups["calibrate"],
        bank=groups["fit"],
        alpha=ALPHA,
        sources={p.as_posix(): digest(p) for p in files},
    )


def collect(items):
    values = []
    for d, k in items:
        person, row, keep, before, i, x, p, old, retr, h, m = inputs(d, k)
        if len(i):
            values.append((x, p, old, retr, h, m, row["y"][i], np.repeat(person, len(i))))
    return [np.concatenate(v) for v in zip(*values, strict=True)]


def train():
    info = protocol()
    data = collect(cohorts()["calibrate"])
    x, p, old, retr, h, m, y, u = data
    coeff = {mode: fit(design(p, retr, m, mode), y, u) for mode in MODES}
    print("score", len(y), len(set(u)), coeff, flush=True)
    people, items = split()
    x, p, old, retr, h, m, y, u = collect(items)
    if set(u) != set(people):
        raise ValueError("Changed risk sample")
    models = {}
    for mode, b in coeff.items():
        q = expit(design(p, retr, m, mode) @ b)
        route = gate(x, h, m, q)
        maxima = {v: float(q[(u == v) & (y != 1) & (route > 0)].max(initial=0)) for v in people}
        limit = conformal(list(maxima.values()))
        models[mode] = dict(weights=b, maxima=maxima, limit=limit)
        print(mode, len(y), limit, np.bincount(y[route > 0], minlength=6), flush=True)
    return dict(protocol=info, models=models)


if __name__ == "__main__":
    save(REPORT / "mar-frozen.json", train())
