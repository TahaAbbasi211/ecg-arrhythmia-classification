"""Reconstruct the archived comparator and score disjoint new-record suffixes."""

import json
import numpy as np
import wfdb
from scripts.bal_study import inputs, protocol, read
from scripts.dro_data import sha
from scripts.frec_metrics import update
from scripts.mlf_data import ROOT
from scripts.mlf_freeze import events
from scripts.s_data import match_peaks_1to1
from scripts.tcp_external import CACHE, DURATION, source
from scripts.vft_metrics import summary
from src.bayesian_review import schedule, decide, ventricular_matches
from src.pipeline import AAMI_MAP
from src.research import CFG
from src.shot_policy import NAMES
from src.temporal_review import evidence, verified


def record(key, args, y, cm, begin, exclude, status="ok", reviews=None):
    data = evidence(*args, begin, exclude)
    static = evidence(*args, begin, exclude, static=True)
    ids = data["ids"]
    data["verified"] = verified(args[0], args[1], args[3], ids, reviews, begin)
    assert np.array_equal(ids, static["ids"])
    return dict(
        key=key,
        data=data,
        static=static,
        y=y[ids],
        cm=cm,
        status=status,
        begin=begin,
        n=len(y),
        reviews=reviews,
    )


def archive(db):
    logs = read(f"bal-{db}")
    follow = read(f"bal-follow-{db}")
    checked = read(f"bal-v-{db}")
    groups = {}
    for meta, args, y, cm in inputs(db):
        arm = meta["arm"]
        units = groups.setdefault(arm, [])
        i = len(units)
        key = meta["patient"]
        assert key == checked[arm]["keys"][i] == logs[arm]["keys"][i] == follow[arm]["keys"][i]
        path = logs[arm]["models"]["adaptive"]["logs"][i]
        changes = checked[arm]["changes"][i]
        before = update(cm, np.array(follow[arm]["models"]["adaptive"]["by_unit"][i]))
        for j, c in changes:
            assert y[j] == c == 2 and args[2][j] == 3
            before[c, 3] -= 1
            before[c, 2] += 1
        units.append(
            record(key, args, y, before, path["begin"], [j for j, _ in changes], reviews=path["path"])
        )
    for arm, units in groups.items():
        assert summary(sum(u["cm"] for u in units)) == checked[arm]["after"]
    return groups


def align(peaks, sample, labels):
    """Match once on the full timeline, then count missed beats on the scored side only."""
    y = np.full(len(peaks), 5, int)
    matched = np.zeros(len(sample), bool)
    for detection, reference in match_peaks_1to1(sample, peaks, CFG["tolerance"]):
        y[detection] = labels[reference]
        matched[reference] = True
    start = min(len(peaks), len(peaks) // 5 + 3)
    boundary = (
        0
        if not len(peaks)
        else np.inf
        if start == len(peaks)
        else (int(peaks[start - 1]) + int(peaks[start])) / 2
    )
    missed = np.bincount(labels[(~matched) & (sample >= boundary)], minlength=5)[:4]
    return y, start, missed


def external_signals(db):
    original, manifest = source(db)
    folder = CACHE / db
    index = json.loads((folder / "index.json").read_text())
    if list(index) != list(manifest):
        raise ValueError("Incomplete external cache")
    for key, meta in index.items():
        file = folder / f"{key}.npz"
        path = ROOT / original / key
        if sha(file) != meta["sha256"] or sha(path.with_suffix(".atr")) != manifest[key]["atr"]:
            raise ValueError("External inputs changed")
        h = wfdb.rdheader(str(path))
        assert meta["end"] == min(h.sig_len, DURATION[original] * h.fs)
        ann = wfdb.rdann(str(path), "atr", sampto=meta["end"])
        keep = [i for i, c in enumerate(ann.symbol) if c in AAMI_MAP]
        labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in keep], int)
        sample = np.rint(ann.sample[keep] * 360.0 / h.fs).astype(int)
        with np.load(file) as a:
            args = a["x"], {k: a[k] for k in NAMES}, a["p"], a["valid"], a["scores"]
            yield key, meta, args, a["peaks"], sample, labels


def external(db):
    cfg = protocol()
    rows = []
    for key, meta, args, peaks, sample, labels in external_signals(db):
        y, start, missed = align(peaks, sample, labels)
        p = args[2]
        trace, _, pending = schedule(*args, y.__getitem__, **cfg["policies"]["adaptive"])
        assert pending is None
        add, begin = decide(*args, trace, corroborate=True)
        remove = ventricular_matches(*args, trace, begin)
        new = p.copy()
        new[add] = 3
        new[remove] = 2
        cm = events(y[start:], new[start:], missed)
        rows.append(record(key, args, y, cm, begin, remove, meta["status"], trace))
    return {"full": rows}
