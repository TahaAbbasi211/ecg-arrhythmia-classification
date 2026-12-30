"""Disjoint selection, event accounting and pooling of the second early-N screen."""

import json
import numpy as np
import pytest
from scripts.acp_repeat import selection, previous, rank
from scripts.acp_replication import sources, groups
from scripts.acp_report import events, table
from scripts.dro_report import read
from src.research import REPORT


def test_fresh_early_n_sample():
    data = selection()
    old = previous()
    assert rank(data["counts"]) == data["arms"]
    assert set(data["arms"]) == set(data["records"]) == set(data["yield"])
    assert not set(old) & set(data["counts"])
    hashes = [v["dat"] for v in [*old.values(), *data["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    for k, r in data["yield"].items():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])
        assert (data["arms"][k] == "negative") == (data["counts"][k]["S"] == 0)


def test_no_duplicate_pooling():
    with pytest.raises(ValueError, match="Overlapping"):
        groups({"a": {}}, {"a": {}})


def test_replication():
    data = read("acp-replication")
    rows = data["records"]
    assert set(rows) == {k for k, r in selection()["yield"].items() if r["sparse"]}
    assert data["sources"] == sources()
    assert events(dict(replication=rows)) == (REPORT / "acp-replication-events.csv").read_text()
    assert table(dict(replication=rows)) == (REPORT / "acp-replication.csv").read_text()
    first = read("acp-results")["records"]["held"]
    assert json.loads(json.dumps(groups(first, rows), default=lambda v: v.tolist())) == data["groups"]
    assert set(data["stability"]) == {k for k, r in rows.items() if r["abstentions"]}
    for r in rows.values():
        assert len(r["events"]) == r["abstentions"]
        for col, t in enumerate(("36", "54"), 2):
            a, b = [np.array(r[t][s]["cm"]) for s in ("previous", "adaptive")]
            np.testing.assert_equal(a[:, [0, 2, 3, 5, 6]], b[:, [0, 2, 3, 5, 6]])
            np.testing.assert_equal(a.sum(1), b.sum(1))
            delta = np.bincount(["NSVFQU".index(e[col]) for e in r["events"]], minlength=6)
            delta[4] = 0
            np.testing.assert_equal(a[:, 1] - b[:, 1], delta)
            assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == r["abstentions"]
