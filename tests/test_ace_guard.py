"""Test the locked guard independently of the first failed screen."""

import json
import numpy as np
import pytest
from scripts.ace_guard_report import corrections, events, groups, sources, table
from scripts.ace_repeat import FILE, selection, history, rank
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.ace_guard import supported
from src.research import REPORT


@pytest.mark.parametrize(
    "n,nearby,recent,expected",
    [
        (7, 3, 0.71, False),
        (8, 2, 0.68, True),
        (40, 1, 0.79, False),
        (40, 5, 0.67, False),
        (20, 3, 0.72, True),
        (0, 2, 0.75, False),
    ],
)
def test_patient_support(n, nearby, recent, expected):
    d = dict(peaks=np.arange(n), nearby=np.full(n, nearby), recent=np.full(n, recent))
    assert supported(d) is expected


def test_replication_separated():
    d = selection()
    past = history()
    assert not set(d["counts"]) & set(past)
    assert rank(d["counts"]) == d["arms"]
    assert set(d["arms"]) == set(d["yield"]) == set(d["records"])
    hashes = [r["dat"] for r in [*past.values(), *d["records"].values()]]
    assert len(hashes) == len(set(hashes))
    for k, v in d["yield"].items():
        assert v["sparse"] == (v["raw"] * 60 * v["fs"] < v["samples"] * 10)
        assert d["counts"][k]["N"] >= 100
        assert (d["arms"][k] == "negative") == (d["counts"][k]["S"] == 0)
    with pytest.raises(ValueError):
        rank({})


def test_guard_results():
    d = selection()
    report = read("ace-guard")
    rows = report["records"]
    first = read("ace-results")["records"]
    assert report["sources"] == sources() | {FILE.as_posix(): digest(FILE)}
    assert set(rows["development"]) == set(first["development"])
    assert set(rows["replay"]) == set(first["held"])
    assert set(rows["fresh"]) == {k for k, r in d["yield"].items() if r["sparse"]}
    assert report["groups"] == json.loads(
        json.dumps(groups(rows, d["arms"]), default=lambda x: x.tolist())
    )
    for name, render in (("events", events), ("corrections", corrections), ("patients", table)):
        assert render(rows) == (REPORT / f"ace-guard-{name}.csv").read_text()
    for role, records in rows.items():
        for k, r in records.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"]) <= r["expanded"]
            if r["events"]:
                assert r["supported"]
            for index, t in enumerate(("36", "54"), 2):
                base, after = [np.asarray(r[t][v]["cm"]) for v in ("previous", "adaptive")]
                np.testing.assert_equal(base.sum(1), after.sum(1))
                np.testing.assert_equal(base[:, 2:], after[:, 2:])
                assert (after[:, 1] >= np.asarray(r[t]["unguarded"]["cm"])[:, 1]).all()
                if role == "fresh":
                    assert base[1].sum() == d["counts"][k]["S"]
                else:
                    old = first["held" if role == "replay" else "development"][k]
                    assert r[t]["unguarded"] == old[t]["adaptive"]
                    assert r[t]["previous"] == old[t]["previous"]
                delta = np.bincount(["NSVFQU".index(e[index]) for e in r["events"]], minlength=6)
                delta[4] = 0
                np.testing.assert_equal(base[:, 1] - after[:, 1], delta)
                np.testing.assert_equal(after[:, 0] - base[:, 0], delta)
                assert after[1, 1] == base[1, 1]
    for t in ("36", "54"):
        failed = rows["replay"]["p09770"][t]
        assert failed["unguarded"]["cm"][1][1] == 225
        assert failed["adaptive"] == failed["previous"]
        assert failed["adaptive"]["cm"][1][1] == 233
        for k, n in (("p02571", 3), ("p08330", 24), ("p09392", 58)):
            r = rows["development"][k][t]
            assert r["adaptive"]["cm"][0][0] - r["previous"]["cm"][0][0] == n


def test_guard_coverage_and_abstention():
    rows = read("ace-guard")["records"]
    changes = {k: r["events"] for k, r in rows["development"].items() if r["events"]}
    assert {k: len(v) for k, v in changes.items()} == {"p02571": 3, "p08330": 24, "p09392": 58}
    assert all(e[2:4] == ["N", "N"] for events in changes.values() for e in events)
    assert not any(r["events"] for r in rows["replay"].values())
    fresh = rows["fresh"]
    assert len(fresh) == 14
    assert sum(r["candidates"] for r in fresh.values()) == 383
    assert not any(r["expanded"] for r in fresh.values())
    for t in ("36", "54"):
        assert all(r[t]["previous"] == r[t]["adaptive"] for r in fresh.values())
        cm = np.sum([r[t]["adaptive"]["cm"] for r in fresh.values()], axis=0)
        assert (cm[1, 1], cm[1].sum(), cm[:, 1].sum()) == (10, 1901, 341)


def test_guard_fusion_controls():
    controls = read("ace-controls")
    for path, checksum in controls["sources"].items():
        assert digest(REPORT.parents[2] / path) == checksum
    for t in ("36", "54"):
        records = controls["records"].values()
        for r in records:
            np.testing.assert_equal(
                np.asarray(r[t]["previous"])[:, 2:], np.asarray(r[t]["adaptive"])[:, 2:]
            )
        fusion = np.sum([r[t]["adaptive"][3] for r in records], axis=0)
        np.testing.assert_equal(fusion, [0, 0, 0, 0, 19, 115, 0])
