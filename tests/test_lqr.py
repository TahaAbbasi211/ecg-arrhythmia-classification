"""Candidate boundaries, donor exclusion, patient separation and end-to-end outcomes."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.lqr_cache import groups, independent, REPORT, digest
from scripts.lqr_train import pair
from scripts.lqr_review import bundle
from src.lqr_features import shapes, search
from src.lqr import retrieve, NAMES
from src.lqr_policy import ROUTES, recover, decide


def test_gain_and_polarity():
    fs = 250
    time = np.arange(80 * fs) / fs
    signal = np.exp(-(((time - np.rint(time)) / 0.024) ** 2))
    signal[20 * fs : 22 * fs] *= 0.12
    p = np.delete(np.arange(1, 79) * 360, 20)
    template = shapes(signal, fs, np.array([21 * 360]))[0]
    for gain in (0.2, -1.0, 3.0):
        t = search(signal * gain, fs, p)
        assert np.min(abs(t - 21 * 360)) < 36
        assert np.min(abs(t[:, None] - p)) > 108
        desc = shapes(signal * gain, fs, np.array([21 * 360]))[0]
        np.testing.assert_allclose(desc, np.sign(gain) * template, atol=1e-6)
    assert not len(search(signal * 0, fs, p))


def test_unique_donor_and_self_exclusion():
    desc = np.eye(67, dtype=np.float32)[:4]
    group = dict(patients=list("abcd"), vectors=[pair(np.stack([v, -v])) for v in desc])
    bank = dict(ventricular=group, negative=group)
    np.testing.assert_equal(retrieve(desc[:1], "icentia-a", bank), np.zeros((1, 4)))
    np.testing.assert_equal(retrieve(-desc[:1], "new", bank), [[1, 0, 1, 0]])
    group["patients"][-1] = "c"
    with pytest.raises(ValueError):
        retrieve(desc, "new", bank)


def test_timeline_preserves_labels():
    p = np.arange(1, 8) * 360
    q = np.array([0, 2, 1, 3, 4, 0, 6])
    x = np.zeros((1, len(NAMES)))
    for k, v in dict(
        type=5,
        logit=5,
        early=0.6,
        late=1.4,
        cycle=2,
        focus=0.98,
        gain=0.45,
        width=100,
        local_v=0.97,
        local_n=0.3,
    ).items():
        x[0, NAMES.index(k)] = v
    cfg = dict(routes=ROUTES, weights=[0.5] * len(ROUTES), limits=[4] * len(ROUTES))
    (out, calls), info = recover((p, q), np.array([540]), x, cfg)
    assert info["active"].all()
    np.testing.assert_equal(calls[np.searchsorted(out, p)], q)
    assert calls[1] == 2
    with pytest.raises(ValueError):
        recover((p, q), np.array([400]), x, cfg)
    for t in (1, 2, 3, np.nan):
        x[0, 0] = t
        with pytest.raises(ValueError):
            decide(x, cfg)


def test_isolation():
    old = groups()
    new = independent()
    assert [len(g) for g in old.values()] == [60, 79, 715]
    keys = set().union(*old.values(), new)
    assert len(new) == 48 and len(keys) == 902 and "p04558" not in keys
    hashes = {r["hashes"]["dat"] for r in new.values()}
    assert len(hashes) == 48
    for p in Path("configs").glob("*.json"):
        if p.name != "lqr.json":
            text = p.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), p
    modes, bank = bundle()
    for group in bank.values():
        assert set(group["patients"]) <= old["training"].keys()
    assert all(v == 0 for v in modes["local"]["weights"])


def ledger(tag):
    with (REPORT / f"lqr-{tag}.csv").open() as stream:
        return list(csv.DictReader(stream))


def verified(tag):
    d = json.loads((REPORT / f"lqr-{tag}.json").read_text())
    for name, h in d["sources"].items():
        assert digest(Path(name)) == h
    return d
