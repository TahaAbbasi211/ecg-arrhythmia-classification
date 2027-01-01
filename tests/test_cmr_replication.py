"""Audit supplementary comparisons, patient isolation and the strict margin."""

from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import pytest
from scripts.cmr_extension import groups, sources
from scripts.cmr_report import summary, read
from scripts.verify_assets import digest
from src.cmr import FIELDS
from src.cmr_extension import extend
from src.cmr_strict import BUFFER
from src.research import REPORT


def test_frozen_sources_and_split():
    past, new = groups()
    assert len(past) == 438 and len(new) == 36 and past.keys().isdisjoint(new)
    assert set(new) == set(read("cmr-replication")["records"])
    assert read("cmr-extension")["sources"] == sources()
    for name in ("strict", "replication", "compare-replay"):
        for path, h in read("cmr-" + name)["sources"].items():
            assert digest(Path(path)) == h


def test_extension_rejects_nonfinite_inputs():
    cfg = read("cmr-extension")
    p = np.arange(4)
    pred = np.array([1, 0, 2, 3])
    args = ((p, pred), p[:1], np.full((1, len(FIELDS)), np.nan), np.ones(1, bool), read("cmr-frozen"))
    (_, after), info = extend(*args, cfg)
    assert not info["active"].any()
    np.testing.assert_equal(after, pred)
    with pytest.raises(ValueError):
        extend(*args, dict(cfg, values=[np.nan]))


def test_strict_arm_is_subset():
    result = read("cmr-strict")
    assert result["buffer"] == BUFFER
    observed = defaultdict(list)
    with (REPORT / "cmr-events.csv").open(newline="") as stream:
        for e in csv.DictReader(stream):
            if int(e["changed"]) and float(e["margin"]) > BUFFER:
                observed[e["patient"]].append(int(e["peak_360hz"]))
    assert result["retained"] == observed


def test_extension_ledger_matches_paired_outcomes():
    base = read("cmr-results")
    extra = read("cmr-replication")
    replay = read("cmr-compare-replay")["records"]
    added = defaultdict(list)
    with (REPORT / "cmr-added.csv").open(newline="") as stream:
        for e in csv.DictReader(stream):
            assert float(e["margin"]) > 0 and float(e["confidence"]) >= 0.90
            added[e["patient"]].append(e)
    expected = set(added) | {
        k for k, r in extra["records"].items() if r["changes"] or r["audit36"]["missed"]
    }
    assert expected == set(replay)
    for k, r in replay.items():
        assert r["added"] == [int(e["peak_360hz"]) for e in added[k]]
        if k in extra["records"]:
            assert r["changes"] == extra["records"][k]["changes"]
    observed, expected = summary(extra["records"]), extra["groups"]["replication"].copy()
    assert observed.pop("brier") == pytest.approx(expected.pop("brier"), abs=1e-14)
    np.testing.assert_equal(observed, expected)
    for role, g in extra["groups"].items():
        for t, ms in (("36", 100), ("54", 150)):
            prior = extra["original"] if role == "replication" else base["groups"][role]
            refs = [
                "NSVFQU".index(e[f"reference_{ms}ms"])
                for events in added.values()
                for e in events
                if e["sample"] == role
            ]
            delta = np.bincount(refs, minlength=6)
            np.testing.assert_equal(
                np.array(prior[t]["coverage"]["accepted"]) + delta, g[t]["coverage"]["accepted"]
            )
