"""Regression tests for single-lead S-to-V verification and its risk ledger."""

import csv
import json
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.rsn_controls import SUBJECTS
from scripts.vq_cache import development
from scripts.vq_data import selection
from scripts.vq_development import TARGET
from scripts.vq_report import verify, sources, log, table, training
from scripts.vq_replay import sources as replay_sources, targets
from scripts.vq_stress import sources as stress_sources, subset
from scripts.vq_repeat import FILE, sources as replication_sources, verify as verify_repeat
from scripts.vq_train import fit
from src.research import REPORT
from src.vq import evidence, policy
from src.vq_features import comparisons, extract, MEASURES


def example():
    return dict(
        safe=np.ones(2, bool),
        anchors=np.array([50, 50]),
        l=np.array([0.7, 0.7]),
        r=np.array([1.3, 1.3]),
        amplitude=np.array([1.85, 0.9]),
        local_amp=np.array([1.78, 0.95]),
        height=np.array([1.8, 0.8]),
        band1=np.array([8.0, 8.0]),
        jitter=np.array([0.01, 0.02]),
        scatter=np.array([0.05, 0.04]),
        normal_fit=np.array([0.95, 0.6]),
        support=np.array([24, 0]),
        ms=np.array([0.1, 0.9]),
        ratio_z=np.array([7.0, 0]),
        match=np.array([0.97, 0]),
        v_match=np.array([0.96, 0.99]),
        v_support=np.array([5, 35]),
        width=np.array([0.8, 2.0]),
    )


def test_templates_and_leave_self_out():
    fs = 250
    q = np.arange(1, 41) * 360
    x = np.zeros(42 * fs)
    x[q * fs // 360] = 1
    x[q[-2:] * fs // 360] = 2
    regular = np.arange(40) < 38
    other = ~regular

    def test_signal(signal, mask):
        values = comparisons(signal, fs, q, regular, mask, mask, np.array([39]))
        return dict(zip(MEASURES, values[0], strict=True))

    a = test_signal(x, other)
    b = test_signal(3 * x, other)
    np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-6)
    assert a["support"] == a["v_support"] == 1
    assert a["amplitude"] == pytest.approx(2, abs=0.01)
    assert a["local_amp"] == pytest.approx(2, abs=0.01)
    assert test_signal(x, np.arange(40) == 39)["v_match"] == 0
    assert not extract(x, fs, dict(q=np.array([], int)), q)["safe"].any()


def test_routes_and_strict_cutoff():
    d = example()
    score, valid, _ = evidence(d)
    np.testing.assert_equal(valid, np.eye(2, dtype=bool))
    grid = np.arange(7), np.array([0, 1, 2, 3, 1, 4, 5])
    frozen = read("vq-frozen")
    g, _ = policy(grid, d, frozen)
    np.testing.assert_equal(g["adaptive"][1], [0, 2, 2, 3, 2, 4, 5])
    np.testing.assert_equal(grid[1], [0, 1, 2, 3, 1, 4, 5])
    equal, _ = policy(grid, d, dict(limits=np.diag(score)))
    np.testing.assert_equal(equal["adaptive"][1], grid[1])
    for key, value in (
        ("safe", False),
        ("anchors", 29),
        ("v_support", 1),
        ("v_match", 0.92),
        ("r", 1.0),
    ):
        g, _ = policy(grid, dict(d, **{key: np.full(2, value)}), frozen)
        np.testing.assert_equal(g["adaptive"][1], grid[1])
    with pytest.raises(ValueError):
        policy((grid[0], np.zeros(7)), d, frozen)
    with pytest.raises(ValueError):
        policy(grid, d, dict(limits=[2, np.nan]))


def test_frozen_and_screen():
    frozen = read("vq-frozen")
    assert frozen["sources"] == training()
    assert frozen["excluded"] == TARGET
    assert frozen["calibration_patients"] == 272
    assert frozen["omitted_patient_check"]["unsafe"] == 4
    data = selection()
    verify(data)
    assert len(data["records"]) == 160
    with pytest.raises(ValueError):
        verify(dict(data, **{"yield": {}}))
    report = read("vq-results")
    assert report["sources"] == sources()
    rows = report["records"]
    assert set(rows["fresh"]) == {k for k, r in data["yield"].items() if r["sparse"]}
    old = development()
    assert set(old) == set(rows["development"])
    for k, r in old.items():
        for t in ("36", "54"):
            assert rows["development"][k][t]["previous"] == r[t]["adaptive"]
    for name, render in (("patients", table), ("events", log)):
        assert render(rows) == (REPORT / f"vq-{name}.csv").read_text()


def check_ledger(rows):
    for r in rows.values():
        assert len({e[0] for e in r["events"]}) == len(r["events"])
        for j, t in enumerate(("36", "54"), 2):
            ref = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            ref[4] = 0
            old, new = r[t]["previous"], r[t]["adaptive"]
            expected = np.array(old["cm"])
            expected[:, 1] -= ref
            expected[:, 2] += ref
            np.testing.assert_equal(expected, new["cm"])
            np.testing.assert_equal(
                np.array(new["calls"]) - old["calls"], np.array([-1, 1]) * len(r["events"])
            )


def test_target_and_native_safety():
    rows = read("vq-results")["records"]
    target = rows["development"][TARGET]
    assert len(target["events"]) == 10
    assert target["36"]["adaptive"]["cm"][1][1] == 1
    for group in rows.values():
        check_ledger(group)
        for r in group.values():
            assert all(e[2:4] == ["V", "V"] for e in r["events"])


def test_calibration_uses_both_tolerances_and_excludes_target():
    d = {k: np.tile(v, 4) for k, v in example().items()}
    d["patient"] = np.repeat([TARGET, "a", "b", "c"], 2)
    d["ref36"] = np.array([0, 0, 2, 2, 0, 0, 1, 1])
    d["ref54"] = np.array([0, 0, 4, 4, 0, 0, 1, 1])
    d["support"][:2] = 60
    d["v_support"][:2] = 80
    d["support"][4:] = 6
    d["v_support"][4:] = 8
    cutoff = fit(d)
    expected = np.ceil(np.diag(evidence(d)[0][2:4]) * 100) / 100 + 0.05
    np.testing.assert_allclose(cutoff["limits"], expected)
    assert cutoff["calibration_patients"] == 3


def test_mixed_replication():
    data = selection()
    repeat = json.loads(FILE.read_text())
    verify_repeat(data, repeat)
    report = read("vq-repeat")
    assert report["sources"] == replication_sources()
    rows = report["records"]
    assert set(rows) == {k for k, r in repeat["yield"].items() if r["sparse"]}
    check_ledger(rows)
    for k, r in rows.items():
        for t in ("36", "54"):
            for i, c in enumerate("NSV"):
                assert sum(r[t]["previous"]["cm"][i]) == data["counts"][k][c]
    for name, render in (("patients", table), ("events", log)):
        assert render(dict(replication=rows)) == (REPORT / f"vq-repeat-{name}.csv").read_text()


def test_impulses_and_replay():
    stress = read("vq-stress")
    assert stress["sources"] == stress_sources()
    assert set(stress["records"]) == set(subset(selection()))
    check_ledger(stress["records"])
    assert log(dict(impulses=stress["records"])) == (REPORT / "vq-stress-events.csv").read_text()
    replay = read("vq-replay")
    assert replay["sources"] == replay_sources()
    assert set(replay["records"]) == set(targets()) | set(SUBJECTS)
    assert replay["records"][TARGET]["changes"] == 10
    for k in SUBJECTS:
        for t in ("36", "54"):
            r = replay["records"][k][t]
            assert r["previous"] == r["adaptive"]


def test_all_ventricular_opportunities():
    groups = dict(read("vq-results")["records"], replication=read("vq-repeat")["records"])
    with (REPORT / "vq-opportunities.csv").open(newline="") as f:
        lines = list(csv.DictReader(f))
    keys = {(r["sample"], r["patient"], r["peak_360hz"]) for r in lines}
    assert len(keys) == len(lines)
    assert all(name in groups and k in groups[name] for name, k, _ in keys)
    for name, rows in groups.items():
        for k, r in rows.items():
            cases = [line for line in lines if (line["sample"], line["patient"]) == (name, k)]
            for t, col in (("36", "V_100ms"), ("54", "V_150ms")):
                confirmed = [line for line in cases if int(line[col])]
                assert len(confirmed) == r[t]["previous"]["cm"][2][1]
                assert (
                    sum(line["decision"] != "recovered" for line in confirmed)
                    == r[t]["adaptive"]["cm"][2][1]
                )
