"""Regression checks for QRS verification, donor isolation and patient-level accounting."""

from collections import Counter
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.lav_cache import TARGETS, development
from scripts.lav_data import selection, verify, initial
from scripts.lav_disagreement import render, sources as review_sources
from scripts.lav_report import sources, calibration, table, log
from scripts.lav_replay import targets, sources as replay_sources
from scripts.lav_train import limits
from scripts.rsn_controls import SUBJECTS
from src.lav import policy, evidence, ROUTES
from src.lav_features import detector, expand, extract
from src.lav_retrieval import descriptor, retrieve
from src.research import REPORT


def example():
    return {
        k: np.asarray([v])
        for k, v in dict(
            safe=True,
            l=0.63,
            r=1.35,
            relative=0.45,
            amplitude=0.5,
            width=1.0,
            normal_fit=0.88,
            local_fit=0.86,
            derivative=0.9,
            pcorr=0.42,
            seeds=50,
            coupling=30,
            fraction=0.82,
            snr=13.0,
            displacement=0.024,
            jitter=0.04,
            scatter=0.01,
            anchors=200,
            expanded=8,
            proto=0.98,
            consensus=0.99,
            contrast=-0.08,
            v_support=12,
            shape=np.zeros(32),
        ).items()
    }


def test_energy_location_and_scaling():
    t = np.arange(101)
    wave = np.exp(-0.5 * ((t - 53) / 2.0) ** 2) + 0.001 * np.cos(t)
    snr, offset = detector(np.stack([wave, 0.1 * wave, np.zeros(101)]))
    np.testing.assert_allclose(snr[0], snr[1], rtol=1e-5)
    assert snr[0] > 3 and snr[2] == 0
    assert offset[0] == offset[1] and offset[0] < 0.02
    empty = extract(None, 250, dict(q=np.array([], int)), np.array([20]))
    assert empty["shape"].shape == (1, 32)
    assert not empty["snr"].any()


def test_local_alignment_excludes_self_and_bounds_expansion():
    a = np.exp(-(((np.arange(64) - 32) / 3) ** 2))
    x = np.stack([np.roll(a, i % 3) for i in range(10)])
    early = np.ones(len(x), bool)
    seeds = np.arange(10) < 3
    result = expand(x, early, seeds, early * 0.65, early * 1.3, 0)
    assert result[0] == 2 and result[1] == 2 and result[5] == 2
    assert result[-1] > 0.99
    seeds[2] = False
    assert expand(x, early, seeds, early * 0.65, early * 1.3, 0)[-1] == 0


def test_retrieval_excludes_self_and_duplicate_votes():
    d = example()
    x = descriptor(d)[0]
    rows = []
    for c in range(3):
        for i, owner in enumerate(["a", "b", "c", "d"]):
            point = x.copy()
            point[0] += i
            rows.extend([(owner, c, point)] * (10 if i == 1 else 1))
    bank = dict(zip(("patient", "label", "x"), zip(*rows, strict=True), strict=True))
    result = retrieve(d, "a", bank)
    np.testing.assert_allclose(result["v_distance"], 2)
    np.testing.assert_allclose(result["contrast"], 0)
    assert retrieve(d, "e", bank)["v_distance"][0] == pytest.approx(1)


def test_gates_and_fixed_peaks():
    frozen = read("lav-frozen")
    grid = np.arange(6), np.array([0, 1, 2, 3, 4, 5])
    d = example()
    grids, _ = policy(grid, d, frozen)
    np.testing.assert_equal(grids["adaptive"][1], [0, 2, 2, 3, 4, 5])
    np.testing.assert_equal(grid[1], np.arange(6))
    for name, value in (("safe", False), ("snr", 3), ("expanded", 0), ("seeds", 7), ("contrast", -1)):
        grids, _ = policy(grid, dict(d, **{name: np.array([value])}), frozen)
        np.testing.assert_equal(grids["adaptive"][1], grid[1])
    score, _ = evidence(d)
    grids, _ = policy(grid, d, dict(frozen, limits=score[0]))
    np.testing.assert_equal(grids["adaptive"][1], grid[1])
    with pytest.raises(ValueError):
        policy(grid, d, dict(frozen, routes=ROUTES[::-1]))
    with pytest.raises(ValueError):
        limits(np.zeros((2, 3)), np.zeros((2, 3), bool), np.ones(2, bool))


def test_archive_and_patient_screen():
    data = selection()
    verify(data)
    with pytest.raises(ValueError):
        verify(dict(data, **{"yield": {}}))
    frozen = read("lav-frozen")
    assert frozen["sources"] == calibration()
    assert tuple(frozen["excluded"]) == TARGETS
    assert frozen["threshold_omission"]["unsafe"] == 4
    assert frozen["donor_omission"]["ever_unsafe"] == 0
    archive = read("lav-bank")
    assert not set(archive["patient"]) & (set(data["records"]) | set(TARGETS))
    assert len(set(archive["patient"])) == 272
    assert max(Counter(zip(archive["patient"], archive["label"], strict=True)).values()) <= 12
    assert np.shape(archive["x"]) == (len(archive["patient"]), 41)
    assert len(data["records"]) == 160


def test_baseline_and_full_event_ledger():
    report = read("lav-results")
    assert report["sources"] == sources()
    rows = report["records"]
    old = development()
    counts = initial()["counts"]
    assert set(rows["development"]) == set(old)
    assert set(rows["fresh"]) == {k for k, r in selection()["yield"].items() if r["sparse"]}
    for split, group in rows.items():
        for k, r in group.items():
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            assert all(e[2:4] == ["V", "V"] for e in r["events"])
            for j, t in enumerate(("36", "54"), 2):
                before, after = r[t]["previous"], r[t]["adaptive"]
                if split == "development":
                    assert before == old[k][t]["adaptive"]
                else:
                    for i, c in enumerate("NSV"):
                        assert sum(before["cm"][i]) == counts[k][c]
                cm = np.array(before["cm"])
                assert cm[2, 1] == sum(e[j] == "V" for e in r["opportunities"])
                n = len(r["events"])
                cm[2, 1] -= n
                cm[2, 2] += n
                np.testing.assert_equal(cm, after["cm"])
                np.testing.assert_equal(np.array(before["calls"]) + [-n, n], after["calls"])
    assert [len(rows["development"][k]["events"]) for k in TARGETS] == [2, 1, 1]
    assert sum(len(r["events"]) for r in rows["development"].values()) == 8
    assert sum(len(r["opportunities"]) for r in rows["fresh"].values()) == 4
    assert not any(r["events"] for r in rows["fresh"].values())
    for name, render_rows in (("patients", table), ("events", log)):
        assert render_rows(rows) == (REPORT / f"lav-{name}.csv").read_text()


def test_disagreement_and_replay():
    review = read("lav-disagreement")
    assert review["sources"] == review_sources()
    assert render(review["groups"]) == (REPORT / "lav-disagreement.csv").read_text()
    assert len(review["groups"]["fresh"]) == 2
    assert all(e[3] > e[5] >= e[4] for rows in review["groups"].values() for e in rows)
    replay = read("lav-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS)
    rows = read("lav-results")["records"]
    for k in targets():
        r = next(group[k] for group in rows.values() if k in group)
        assert replay["records"][k]["changes"] == [e[0] for e in r["events"]]
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"] == read("vq-replay")["records"][k][t]["adaptive"]
