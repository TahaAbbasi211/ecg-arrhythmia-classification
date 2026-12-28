"""Leave one patient out of the residual classifier, mining and calibration."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from scripts.dig_cache import parts, MANIFESTS
from scripts.dro_report import read
from scripts.encoder_cache import cache
from scripts.pv_cache import cache_file
from scripts.pt_report import subject
from scripts.verify_assets import digest
from src.encoder_features import BASE, COLUMNS
from src.encoder_rank import calibrate, gates
from src.research import REPORT, RUN, save

MODES = ("full", "unmined", "base")
SEED = 181
INNER = 3


def groups():
    links = read("svc-summary")["links"]
    people = {}
    lt = {d: json.loads(path.read_text()) for d, path in MANIFESTS.items()}
    for rows in parts().values():
        for d, k in rows:
            person = "ltstdb-" + lt[d][k]["patient"] if d in lt else subject(d, k, links)
            people.setdefault(person, []).append((d, k))
    return people


def protocol():
    paths = [
        REPORT / "dig-records.json",
        REPORT / "dig-frozen.json",
        REPORT / "dig-summary.json",
        REPORT / "encoder-ssl.json",
        Path("src/domain_guard.py"),
        Path("src/ecg_encoder.py"),
        Path("src/encoder_features.py"),
        Path("src/encoder_rank.py"),
        Path("scripts/encoder_cache.py"),
        Path("scripts/encoder_lopo.py"),
        *MANIFESTS.values(),
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in paths},
        seed=SEED,
        inner=INNER,
        modes=list(MODES),
        groups={u: [list(i) for i in rows] for u, rows in groups().items()},
        budgets=[1, 5, 10, 15],
        comparison="dig full",
    )


def mine(x, y):
    # Each call sees one training patient only. Mine by two-lead waveform
    # similarity to known S, with predicted S neighbors for S-free groups.
    negative = np.flatnonzero(y != 1)
    hard = np.zeros(len(y), bool)
    if not len(negative):
        return hard
    z = x[:, len(COLUMNS) :]
    positives = z[y == 1]
    distance = x[negative, COLUMNS.index("s_ssl_nearest")].copy()
    if len(positives):
        distance += np.maximum(0, 1 - (z[negative] @ positives.T).max(1) / 4)
    order = negative[np.argsort(distance, kind="stable")]
    hard[order[: max(1, len(order) // 4)]] = True
    return hard


def collect(rows):
    xs, ys = [], []
    for d, k in rows:
        with np.load(cache(d, k)) as a, np.load(cache_file(d, k)) as r:
            np.testing.assert_array_equal(a["p"], r["p"])
            xs.append(a["x"])
            ys.append(r["y"][a["idx"]])
    return np.concatenate(xs), np.concatenate(ys)


def prepare():
    rows = []
    for person, items in groups().items():
        x, y = collect(items)
        if len(y):
            rows.append((x, y, np.repeat(person, len(y))))
    x, y, u = [np.concatenate(v) for v in zip(*rows, strict=True)]
    np.savez(RUN / "encoder-bank.npz", x=x, y=y, u=u)
    return np.unique(u).tolist()


def inner_split(people, held):
    other = sorted(set(people) - {held})
    rng = np.random.default_rng(SEED)
    rng.shuffle(other)
    for j in range(INNER):
        val = set(other[j::INNER])
        yield sorted(set(other) - val), sorted(val)


@lru_cache(None)
def bank():
    with np.load(RUN / "encoder-bank.npz") as a:
        x, y, u = a["x"], a["y"], a["u"]
    ids = {person: np.flatnonzero(u == person) for person in np.unique(u)}
    return x, y, ids


def train_ids(ids, people, hard, y, seed):
    rng = np.random.default_rng(seed)
    use = []
    for person in people:
        a = ids[person]
        for cls in (1, 2, 0):
            b = a[y[a] == cls] if cls else a[~np.isin(y[a], [1, 2])]
            if len(b):
                p = 1 + 3.0 * hard[b]
                use.extend(rng.choice(b, min(80, len(b)), replace=False, p=p / p.sum()))
    return np.asarray(use, int)


def fit(x, y, ids, people, mode, seed):
    # Held and validation patients are absent from this loop, including mining.
    hard = np.zeros(len(y), bool)
    if mode == "full":
        for name in people:
            ii = ids[name]
            hard[ii] = mine(x[ii], y[ii])
    ii = train_ids(ids, people, hard, y, seed)
    width = len(BASE) if mode == "base" else len(COLUMNS)
    clf = ExtraTreesClassifier(
        n_estimators=20,
        min_samples_leaf=3,
        max_depth=14,
        max_features=10,
        random_state=seed,
        n_jobs=1,
        class_weight="balanced",
    )
    clf.fit(x[ii, :width], y[ii] == 1, sample_weight=1.0 + 1.5 * hard[ii])
    return clf, width, int(hard[ii].sum())


def fold(held):
    x, y, ids = bank()
    target = ids[held]
    profile = gates(x[target])
    result = {}
    for mode in MODES:
        estimates = []
        margins = []
        rules = []
        for j, (train, val) in enumerate(inner_split(ids, held)):
            clf, width, n = fit(x, y, ids, train, mode, SEED + j)
            vi = np.concatenate([ids[k] for k in val])
            score = clf.predict_proba(x[target, :width])[:, 1]
            vs = clf.predict_proba(x[vi, :width])[:, 1]
            limits = calibrate(vs, y[vi], gates(x[vi]))
            estimates.append(score)
            margins.append(score - limits[profile])
            rules.append(dict(limits=limits, mined=n))
        result[mode] = dict(score=np.mean(estimates, 0), margin=np.min(margins, 0), rules=rules)
    np.savez(
        RUN / f"encoder-fold-{held}.npz",
        **{k: np.stack([v["score"], v["margin"]]) for k, v in result.items()},
    )
    return held, {k: v["rules"] for k, v in result.items()}


if __name__ == "__main__":
    cfg = protocol()
    people = prepare()
    print(len(people), "nonempty patient folds", flush=True)
    with ProcessPoolExecutor(4) as pool:
        folds = {}
        for name, rules in pool.map(fold, people):
            folds[name] = rules
            print(name, flush=True)
    save(REPORT / "encoder-folds.json", dict(protocol=cfg, folds=folds))
