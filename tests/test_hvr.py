"""Regression tests for high variability correction, safety and independent validation."""

import json
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.dro_report import read
from scripts.hvr_audit import sources as audit_sources, table as audit_table
from scripts.hvr_calibrate import TARGETS, calibrate, development, sources as calibration_sources
from scripts.hvr_data import FILE, burden, history, rank, selection
from scripts.hvr_report import groups, log, sources, table, verify
from scripts.hvr_replay import sources as replay_sources
from scripts.hvr_review import review
from scripts.verify_assets import digest
from src.hvr import cutoff, decide, evidence, windows
from src.research import REPORT


def sequence(n=24):
    rng = np.random.default_rng(12)
    p = np.cumsum(rng.integers(125, 410, size=1500))
    ix = np.arange(200, 200 + 30 * n, 30)
    d = {
        k: np.full(n, v)
        for k, v in dict(
            scatter=0.17,
            similarity=0.5,
            recent=0.62,
            valid=True,
            segment=1,
            protected=False,
            corr=0.99,
            ms=0.1,
            rr=0.4,
            agreement=0.7,
        ).items()
    }
    return p, ix, d


def test_aperiodic_rhythm():
    p, ix, _ = sequence()
    irregular, width, lag = windows(p, ix, 192)
    regular = windows(np.cumsum(np.tile([160, 350], 750)), ix, 192)
    assert (regular[1] == 0).all() and (regular[2] > 0.95).all()
    assert (irregular > 0).all() and (lag < 0.35).all() and (width > 0).all()
    np.testing.assert_allclose(windows(2 * p + 42, ix, 192), [irregular, width, lag])
    with pytest.raises(ValueError):
        windows(p[::-1], ix, 192)
    with pytest.raises(ValueError):
        windows(p[:310], ix, 192)


@pytest.mark.parametrize("n", [0, 1, 11])
def test_sparse_calls(n):
    p, ix, d = sequence(n)
    assert not evidence(p, ix, d)["eligible"].any()


def test_local_gates_and_adversarial_context():
    p, ix, d = sequence()
    d["similarity"][:12] = 0.9
    r = evidence(p, ix, d)
    assert r["eligible"].all()
    assert (r["upper"] > r["score"]).all() and (r["score"] > r["lower"]).all()
    d["segment"][0] = -1
    d["valid"][1] = False
    d["protected"][2] = True
    d["corr"][3] = 0.95
    d["rr"][4] = 0.31
    d["rr"][5] = 0.34
    d["agreement"][5] = 0
    d["scatter"][6] = 0.09
    d["recent"][7] = 0.81
    d["ms"][8] = 0.5
    mask = evidence(p, ix, d)["eligible"]
    assert not mask[:9].any() and mask[9:].all()
    d["scatter"][:] = 0.099
    assert not evidence(p, ix, d)["eligible"].any()


def test_change_only_remaining_s():
    p = np.arange(9) * 200
    base = np.array([0, 1, 1, 2, 3, 4, 5, 6, 1])
    d = dict(
        eligible=np.array([True, True, False]),
        score=np.array([0.091, 0.092, 0.13]),
        lower=np.array([0.07, 0.079, 0.1]),
    )
    rows = decide((p, base), d, 0.07)
    np.testing.assert_equal(rows["adaptive"][1], [0, 1, 0, 2, 3, 4, 5, 6, 1])
    np.testing.assert_equal(rows["conservative"][1], base)
    np.testing.assert_equal(rows["nominal"][1], [0, 0, 0, 2, 3, 4, 5, 6, 1])
    with pytest.raises(ValueError):
        decide((p, base), d, np.nan)


@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf], [[0.07]]])
def test_cutoff_validation(bad):
    with pytest.raises(ValueError):
        cutoff(bad)


def test_worst_patient_and_tolerance():
    d = dict(upper=np.array([0.061, 0.081, 0.124, 0.40]), eligible=np.array([True, True, True, False]))
    rows = {
        "a": (d, np.array([[0, 0, 4, 1], [1, 0, 4, 1]])),
        "b": (d, np.array([[1, 2, 0, 2], [0, 0, 0, 2]])),
    }
    c = calibrate(rows)
    assert c["limit"] == pytest.approx(0.084)
    assert c["pessimistic"] == pytest.approx(0.127)
    assert c["omitted"]["b"] == pytest.approx(0.064)
    rows.update({str(j): rows["a"] for j in range(40)})
    assert calibrate(rows)["limit"] == c["limit"]


def test_irregular_selection():
    ann = SimpleNamespace(symbol=["N"] * 31, sample=np.cumsum([0] + [60, 100, 140] * 10))
    assert burden(ann) == dict(N=31, S=0, irregular=10)
    ann.symbol[1] = "S"
    assert burden(ann)["irregular"] == 9
    with pytest.raises(ValueError):
        rank({})


@pytest.mark.parametrize("key", ["bad", "icentia-", " INCART-x", "mghdb-mgh229"])
def test_invalid_id(key):
    with pytest.raises(ValueError):
        list(review([], 250, key))


def test_frozen_calibration():
    f = read("hvr-frozen")
    assert f["sources"] == calibration_sources()
    assert not set(TARGETS) & set(f["patients"])
    assert f["previous"] == read("ace-frozen")
    assert f["limit"] == cutoff(list(f["maxima"].values()))
    assert f["pessimistic"] == cutoff([*f["maxima"].values(), *f["unknown"].values()])
    for k, v in f["omitted"].items():
        assert v == cutoff([x for j, x in f["maxima"].items() if j != k])


def test_split_and_reports():
    d = selection()
    prior = history()
    verify(d, prior)
    with pytest.raises(ValueError):
        verify(d, prior | d["records"])
    for k, r in d["yield"].items():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < r["samples"] * 10)
        assert (d["counts"][k]["S"] == 0) == (d["arms"][k] == "negative")
    report = read("hvr-results")
    assert report["sources"] == sources() | {FILE.as_posix(): digest(FILE)}
    rows = report["records"]
    assert set(rows["fresh"]) == {k for k, r in d["yield"].items() if r["sparse"]}
    assert report["groups"] == json.loads(
        json.dumps(groups(rows, d["arms"]), default=lambda x: x.tolist())
    )
    assert log(rows) == (REPORT / "hvr-events.csv").read_text()
    assert table(rows) == (REPORT / "hvr-patients.csv").read_text()


def test_matrices_and_event_accounting():
    rows = read("hvr-results")["records"]
    prev = development()
    assert set(rows["development"]) == set(prev)
    counts = selection()["counts"]
    for role, records in rows.items():
        for k, r in records.items():
            assert (
                len({e[0] for e in r["events"]}) == len(r["events"]) <= r["eligible"] <= r["candidates"]
            )
            for j, t in enumerate(("36", "54"), 1):
                a = r[t]
                if role == "development":
                    assert a["previous"] == prev[k][t]["adaptive"]
                before, after = [np.asarray(a[n]["cm"]) for n in ("previous", "adaptive")]
                if role == "fresh":
                    assert before[1].sum() == counts[k]["S"]
                for v in a.values():
                    cm = np.asarray(v["cm"])
                    np.testing.assert_equal(before.sum(1), cm.sum(1))
                    np.testing.assert_equal(before[:, 2:], cm[:, 2:])
                    assert (cm[:, 1] <= before[:, 1]).all()
                diff = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                assert len(r["events"]) == a["previous"]["calls"][0] - a["adaptive"]["calls"][0]
                diff[4] = 0
                np.testing.assert_equal(before[:, 1] - after[:, 1], diff)
                np.testing.assert_equal(after[:, 0] - before[:, 0], diff)
                if role == "development":
                    assert not diff[1:].any()
                assert (
                    a["nominal"]["calls"][0]
                    <= a["adaptive"]["calls"][0]
                    <= a["conservative"]["calls"][0]
                )
    for t in ("36", "54"):
        for k, n, m in (("p10915", 151, 23), ("p10602", 160, 31)):
            r = rows["development"][k][t]
            assert r["previous"]["cm"][0][1] == n
            assert r["adaptive"]["cm"][0][1] == m
            assert r["previous"]["cm"][2][1] == r["adaptive"]["cm"][2][1] == 1


def test_independent_coverage_and_recall():
    data = read("hvr-results")
    rows = data["records"]["fresh"]
    assert len(rows) == 34
    assert {k: len(r["events"]) for k, r in rows.items() if r["events"]} == {
        "p03991": 280,
        "p00963": 51,
        "p04618": 33,
    }
    for t in ("36", "54"):
        for r in rows.values():
            old, new = [np.asarray(r[t][key]["cm"]) for key in ("previous", "adaptive")]
            np.testing.assert_equal(old[1:], new[1:])
            if old[1].sum():
                assert not r["events"]
        result = data["groups"]["fresh"][t]["adaptive"]["S"]
        assert (result["correct"], result["support"], result["predicted"]) == (137, 1065, 224)
        assert (result["fp_reduced"], result["fp_without_largest"]) == (360, 82)
        assert result["harmed"] == 0


def test_raw_replay():
    data = read("hvr-replay")
    assert data["sources"] == replay_sources()
    old = read("ace-controls")["records"]
    for k, r in data["records"].items():
        if k in TARGETS:
            assert r["changes"] == len(read("hvr-results")["records"]["development"][k]["events"])
            assert r["peaks"] > r["changes"]
        else:
            for t in ("36", "54"):
                assert r[t]["previous"] == old[k][t]["adaptive"]
                assert r[t]["adaptive"] == r[t]["previous"]


def test_rematching():
    audit = read("hvr-audit")
    assert audit["sources"] == audit_sources()
    assert audit_table(audit["records"]) == (REPORT / "hvr-audit.csv").read_text()
    rows = read("hvr-results")["records"]
    for group, records in rows.items():
        checked = audit["records"][group]
        assert set(checked) == {k for k, r in records.items() if group == "fresh" or r["eligible"]}
        for k, r in checked.items():
            for j, t in enumerate(("36", "54"), 1):
                v = r[t]
                assert sum(v["all"]) == records[k]["candidates"]
                assert sum(v["eligible"]) == records[k]["eligible"]
                counts = np.bincount(["NSVFQU".index(e[j]) for e in records[k]["events"]], minlength=6)
                np.testing.assert_equal(counts, v["switched"])
                assert np.all(counts <= v["no_context_guard"])
                assert np.all(counts >= v["strict_unknown"])
                assert np.all(counts + v["unstable"] <= v["eligible"])
