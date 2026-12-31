"""Verify low-amplitude and atypical S calls on a single physical lead, with no labels at inference."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mvr_data import raw_grid
from scripts.pim_model import settings
from scripts.pv_review import LABELS
from scripts.rsn_baseline import settings as baseline
from src.mvr import prepare
from src.msv import evidence
from src.psr import extract
from src.lpr import extract as local
from src.acp import extract as cluster
from scripts.vq_cache import previous as guarded
from src.vq_features import baseline as timeline, extract as verify
from src.vq import policy as prior
from src.lav import policy, FIELDS, ROUTES
from src.lav_features import extract as local_qrs
from src.lav_retrieval import retrieve
from src.rsn import normalize

HEADER = ("peak_360hz", "previous", *FIELDS, "eligible", "route", "limit", "adaptive")


def extract_features(signal, fs, person):
    db, sep, key = person.partition("-")
    if not sep or not db or not key or person != person.strip().lower():
        raise ValueError("Invalid patient ID")
    cfg = settings()
    roles = cfg["model"]["roles"]
    training = baseline()["protocol"]
    if (
        person == "mghdb-mgh229"
        or person in training["fit"] + training["calibration"] + training["risk"]
        or (db == "icentia" and key in roles["train"] + roles["calibration"])
    ):
        raise ValueError("Development participant")
    normalize(signal, fs)
    raw = raw_grid(signal, fs, person)
    base = prepare(signal, fs, raw, read("arr-frozen"))
    a = evidence(signal, fs, raw, base, cfg)
    features = local(signal, fs, extract(signal, fs, a), a)
    grouped = cluster(signal, fs, features, a)
    grid, data = timeline(grouped, guarded())
    p, pred = grid
    data.update(verify(signal, fs, a, p[pred == 1]))
    previous = prior(grid, data, read("vq-frozen"))[0]["adaptive"]
    keep = previous[1][pred == 1] == 1
    data = {k: v[keep] for k, v in data.items()}
    data.update(local_qrs(signal, fs, a, p[previous[1] == 1]))
    data.update(retrieve(data, key if db == "icentia" else person, read("lav-bank")))
    return previous, data, bool(grouped["dense"])


def review(signal, fs, person):
    frozen = read("lav-frozen")
    grid, data, _ = extract_features(signal, fs, person)
    grids, d = policy(grid, data, frozen)
    previous = grids["previous"][1]
    by_index = {j: i for i, j in enumerate(np.flatnonzero(previous == 1))}
    for j, (peak, label) in enumerate(zip(*grids["adaptive"], strict=True)):
        i = by_index.get(j)
        if i is None:
            detail = [""] * (len(FIELDS) + 3)
        else:
            route = d["route"][i]
            eligible = d["eligible"][i]
            detail = [
                *[d[k][i] for k in FIELDS],
                eligible,
                ROUTES[route] if eligible else "",
                frozen["limits"][route] if eligible else "",
            ]
        yield peak, LABELS[previous[j]], *detail, LABELS[label]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
