"""Verify adaptive fusion, donor isolation and complete accounting of S-to-V changes."""

import json
import numpy as np
import pytest
from scripts.arf_cache import TARGETS, development
from scripts.arf_data import selection, verify, initial
from scripts.arf_report import calibration, sources, table, log, summarize
from scripts.arf_train import limits
from scripts.arf_replay import targets, sources as replay_sources
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from src.arf import ROUTES, FIELDS, evidence, policy, retrieval_weight
from src.research import REPORT


def example():
    return {
        k: np.array([v])
        for k, v in dict(
            safe=True,
            snr=18.0,
            displacement=0.01,
            band1=8.0,
            anchors=200,
            l=0.68,
            r=1.32,
            jitter=0.01,
            scatter=0.03,
            seeds=65,
            coupling=28,
            fraction=0.81,
            consensus=0.995,
            v_match=0.99,
            v_support=60,
            local_fit=0.86,
            width=1.1,
            seed_fit=0.99,
            relative=0.9,
            derivative=0.8,
            pcorr=0.1,
            call=1,
            v_distance=1.5,
            contrast=-0.95,
        ).items()
    }


def test_weight_and_candidate_pressure():
    d = example()
    weight = retrieval_weight(d)
    assert 0 < weight[0] < 1
    assert weight < retrieval_weight(dict(d, v_distance=np.array([0.3])))
    assert weight < retrieval_weight(dict(d, v_support=np.array([0])))
    score, _, local, _, penalty = evidence(d, 2)
    np.testing.assert_allclose(score, local + weight * d["contrast"] - penalty)
    assert np.all(evidence(d, 40)[0] < score)
    np.testing.assert_equal(evidence(d, 2)[0], evidence(dict(d, ref36=np.array([1])), 2)[0])


def test_decision_only_changes_s():
    frozen = read("arf-frozen")
    grid = np.arange(6), np.arange(6)
    d = example()
    grids, e = policy(grid, d, frozen)
    np.testing.assert_equal(grids["adaptive"][1], [0, 2, 2, 3, 4, 5])
    np.testing.assert_equal(grids["fixed"][1], grid[1])
    np.testing.assert_equal(grid[1], np.arange(6))
    assert e["tail"][0] == pytest.approx(1 / (1 + len(frozen["maxima"]["repeated"])))
    exact = dict(frozen, limits=[e["score"][0], 10, 10])
    np.testing.assert_equal(policy(grid, d, exact)[0]["adaptive"][1], grid[1])
    for key, val in (
        ("safe", False),
        ("snr", 4),
        ("anchors", 24),
        ("v_support", 0),
        ("contrast", np.nan),
    ):
        out = policy(grid, dict(d, **{key: np.array([val])}), frozen)[0]
        np.testing.assert_equal(out["adaptive"][1], grid[1])
    with pytest.raises(ValueError):
        policy(grid, d, dict(frozen, routes=ROUTES[::-1]))
    with pytest.raises(ValueError):
        policy(grid, d, dict(frozen, limits=[1, 1, np.nan]))
    with pytest.raises(ValueError):
        limits(np.full((2, 3), -np.inf))


def test_long_pause_requires_repeated_abnormal_qrs():
    d = example()
    d.update(
        r=np.array([1.8]),
        l=np.array([0.85]),
        width=np.array([1.7]),
        relative=np.array([2.5]),
        call=np.array([2]),
        scatter=np.array([0.35]),
    )
    np.testing.assert_equal(evidence(d, 3)[1], [[False, False, True]])
    for key, val in (("relative", 1.2), ("width", 1.0), ("local_fit", 0.99), ("v_support", 2)):
        assert not evidence(dict(d, **{key: np.array([val])}), 3)[1].any()


def test_patient_calibration_and_screen():
    frozen = read("arf-frozen")
    assert frozen["sources"] == calibration()
    assert tuple(frozen["excluded"]) == TARGETS
    assert len(frozen["donor_omission"]["always_retained"]) == 7
    assert frozen["donor_omission"]["ever_unsafe"] == frozen["threshold_omission"]["unsafe"] == 0
    np.testing.assert_equal(
        frozen["limits"], limits(np.array([[max(frozen["maxima"][k]) for k in ROUTES]]))
    )
    data = selection()
    verify(data)
    assert len(data["records"]) == 160
    with pytest.raises(ValueError):
        verify(dict(data, **{"yield": {}}))
    assert not (set(TARGETS) | set(data["records"])) & set(read("lav-bank")["patient"])


def test_event_reconciliation():
    report = read("arf-results")
    assert report["sources"] == sources()
    rows = report["records"]
    prior = development()
    counts = initial()["counts"]
    assert set(rows["development"]) == set(prior)
    assert set(rows["fresh"]) == {k for k, r in selection()["yield"].items() if r["sparse"]}
    for split, group in rows.items():
        assert report["groups"][split] == json.loads(
            json.dumps(summarize(group), default=lambda x: x.tolist())
        )
        for k, r in group.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            for e in r["events"]:
                f = dict(zip(FIELDS, e[4:], strict=True))
                assert f["score"] == pytest.approx(
                    f["local"] + f["weight"] * f["contrast"] - f["penalty"]
                )
                assert f["score"] > f["limit"]
            for j, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                if split == "development":
                    assert before == prior[k][t]["adaptive"]
                else:
                    for i, c in enumerate("NSV"):
                        assert sum(before["cm"][i]) == counts[k][c]
                cm = np.array(before["cm"])
                assert sum(e[j] == "V" for e in r["opportunities"]) == cm[2, 1]
                changes = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                changes[4] = 0
                cm[:, 1] -= changes
                cm[:, 2] += changes
                np.testing.assert_equal(cm, after["cm"])
                n = len(r["events"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    assert [len(rows["development"][k]["events"]) for k in TARGETS] == [2, 1, 1]
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"arf-{name}.csv").read_text()


def test_raw_replay_and_controls():
    replay = read("arf-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS)
    rows = read("arf-results")["records"]
    for k in targets():
        r = next(group[k] for group in rows.values() if k in group)
        assert [e[0] for e in r["events"]] == replay["records"][k]["changes"]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("lav-replay")["records"][k][t]["adaptive"]


def test_safety_and_new_opportunities():
    rows = read("arf-results")["records"]
    changes = [e for r in rows["development"].values() for e in r["events"]]
    assert len(changes) == 7 and all(e[2:4] == ["V", "V"] for e in changes)
    assert len(rows["fresh"]) == 14
    assert all(not r["events"] for r in rows["fresh"].values())
    missed = rows["fresh"]["p09482"]["opportunities"]
    assert len(missed) == 7 and all(e[1:4] == ["blocked", "V", "V"] for e in missed)
    for group in rows.values():
        for r in group.values():
            for tol in ("36", "54"):
                prev = np.asarray(r[tol]["previous"]["cm"])
                curr = np.asarray(r[tol]["adaptive"]["cm"])
                np.testing.assert_equal(prev[[0, 1, 3]], curr[[0, 1, 3]])
                assert curr[2, 2] >= prev[2, 2]
