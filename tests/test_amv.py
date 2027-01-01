"""Audit adaptive candidates, deterministic abstention and patient-disjoint outcomes."""

import csv
from pathlib import Path
import numpy as np
import pytest
from scripts.amv_freeze import sources, split, calibrate
from scripts.amv_cache import TARGETS
from scripts.amv_report import summary, table
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.amv import policy, evidence, ROUTES
from src.nqr_features import FIELDS
from src.research import REPORT


def beat(**changes):
    values = dict(
        regular=4000,
        coupling=0.58,
        pause=1.42,
        qrs=0.98,
        width=40,
        amp=1,
        energy_rel=1.15,
        echo=90,
        noise=0.004,
        prev_shape=0.99,
        next_shape=0.99,
        v_rate=0.01,
        variability=0.02,
        pre_error=0.03,
        post_error=0.04,
        near_n=0.75,
        near_v=0.99,
        matched_v=3,
    )
    values.update(changes)
    return [values.get(name, 0.0) for name in FIELDS]


def run(rows, ok=None, limits=None):
    peaks = np.arange(1, len(rows) + 1) * 360
    p = np.r_[0, peaks, peaks[-1] + 360, peaks[-1] + 720]
    pred = np.r_[0, np.ones(len(rows), int), 2, 3]
    if ok is None:
        ok = np.ones(len(rows), bool)
    config = dict(routes=ROUTES, limits=np.zeros(4) if limits is None else limits)
    result, info = policy((p, pred), peaks, np.array(rows), ok, config)
    np.testing.assert_array_equal(result[0], p)
    assert (pred[1:-2] == 1).all()
    np.testing.assert_array_equal(result[1][[0, -2, -1]], [0, 2, 3])
    return result[1][1:-2], info


def test_four_routes_and_overlap():
    out, d = run(
        [
            beat(),
            beat(amp=2, energy_rel=0.76, echo=12),
            beat(qrs=0.7, echo=10),
            beat(qrs=0.85, echo=1, matched_v=1),
        ]
    )
    assert (out == 2).all()
    assert d["candidate"][-1].sum() == 2
    assert [ROUTES[i] for i in d["route"]] == list(ROUTES)


def test_timing_and_density_adapt_without_labels():
    _, d = run(
        [
            beat(echo=8, regular=1000),
            beat(echo=8),
            beat(coupling=0.8),
            beat(coupling=0.8, variability=0.10),
        ]
    )
    assert d["candidate"][:, 0].tolist() == [True, False, True, False]


def test_uncertainty_can_veto_positive_view_margins():
    out, d = run([beat(coupling=0.628), beat(coupling=0.58)])
    assert d["views"][0, 0].min() > 0 and d["margin"][0, 0] < 0
    assert out.tolist() == [1, 2]
    tied, _ = run([beat()], limits=[d["margin"][1, 0], 0, 0, 0])
    assert tied[0] == 1


def test_invalid_or_unstable_beats_are_unchanged():
    out, _ = run(
        [beat(), beat(amp=np.nan), beat(noise=0.06), beat(coupling=0.28), beat(qrs=0.8, matched_n=3)],
        ok=np.array([False, True, True, True, True]),
    )
    assert (out == 1).all()
    with pytest.raises(ValueError):
        evidence(np.ones((1, 2)), np.array([True]))
    with pytest.raises(ValueError):
        run([beat()], limits=[0, 0, 0, np.inf])


def test_empty_timeline_and_misaligned_queries():
    p = np.array([1, 2])
    cfg = read("amv-frozen")
    empty = np.empty((0, len(FIELDS)))
    (_, pred), info = policy((p, p * 0), p[:0], empty, np.zeros(0, bool), cfg)
    assert not pred.any() and not info["active"].any()
    with pytest.raises(ValueError):
        policy((p, p), p[1:], np.array([beat()]), np.ones(1, bool), cfg)


def test_missing_controls_fail_closed():
    with pytest.raises(ValueError, match="controls"):
        calibrate(
            dict(x=np.array([beat()]), ok=np.ones(1, bool), ref36=np.array([2]), ref54=np.array([2]))
        )


@pytest.fixture(scope="module")
def panels():
    return read("amv-results"), read("amv-final")


def test_freeze_and_disjoint_native_cohorts(panels):
    from scripts.amv_final import groups

    assert read("amv-frozen")["sources"] == sources()
    old, held = split()
    cohort, cfg = groups()
    assert [len(g) for g in cohort.values()] == [282, 60, 32]
    assert set(TARGETS) <= old.keys()
    assert not old.keys() & held.keys()
    assert cfg == {"routes": list(ROUTES), "limits": [0, 0, 0.15, 0]}
    donors = set(read("nqr-frozen")["model"]["patients"])
    assert not donors & set().union(*cohort.values())
    for name, g in cohort.items():
        assert panels[1]["records"][name].keys() == g.keys()


@pytest.mark.parametrize("index,prefix", [(0, "amv"), (1, "amv-final")])
def test_native_matrices_and_signed_decisions(panels, index, prefix):
    from collections import defaultdict

    data = panels[index]
    for path, expected in data["sources"].items():
        assert digest(Path(path)) == expected
    rows = data["records"]
    with (REPORT / f"{prefix}-events.csv").open(newline="") as stream:
        ledger = defaultdict(list)
        for event in csv.DictReader(stream):
            ledger[event["patient"]].append(event)
            assert event["patient"] in rows[event["sample"]]
            assert bool(int(event["changed"])) == (bool(event["route"]) and float(event["margin"]) > 0)
            if event["changed"] == "1":
                assert event["without_uncertainty"] == "1"
    for role, patients in rows.items():
        np.testing.assert_equal(summary(patients), data["groups"][role])
        for k, r in patients.items():
            events = ledger[k]
            assert len(events) == r["candidates"]
            assert sum(int(e["candidate"]) for e in events) == r["eligible"]
            retained = [e for e in events if int(e["changed"])]
            assert [int(e["peak_360hz"]) for e in retained] == r["changes"]
            for t, ms in [("36", 100), ("54", 150)]:
                ref = f"reference_{ms}ms"
                before = np.array(r[t]["previous"]["cm"])
                after = np.array(r[t]["adaptive"]["cm"])
                assert before[2, 1] == r[t]["coverage"]["missed"]
                assert (
                    sum(e[ref] == "V" and int(e["candidate"]) for e in events)
                    == r[t]["coverage"]["proposed"]
                )
                changes = np.bincount(["NSVFQU".index(e[ref]) for e in retained], minlength=6)
                np.testing.assert_equal(changes, r[t]["coverage"]["accepted"])
                changes[4] = 0
                before[:, 1] -= changes
                before[:, 2] += changes
                np.testing.assert_array_equal(before, after)
    assert table(rows) == (REPORT / f"{prefix}-patients.csv").read_text()


def test_original_failure_and_revised_threshold(panels):
    first, last = panels
    for t in ("36", "54"):
        assert first["groups"]["held"][t]["coverage"]["accepted"] == [1, 0, 19, 0, 0, 0]
        for role, group in first["records"].items():
            for k, old in group.items():
                new = last["records"][role][k]
                assert old[t]["previous"] == new[t]["previous"]
                assert set(new["changes"]) <= set(old["changes"])
                assert new[t]["coverage"]["accepted"][2] == len(new["changes"])
        assert [len(last["records"]["development"][k]["changes"]) for k in TARGETS] == [52, 15]


def test_paired_metrics_and_independent_abstention(panels):
    final = panels[1]
    for t in ("36", "54"):
        confirmation = final["groups"]["confirmation"][t]
        assert confirmation["patients_with_opportunities"] == dict(missed=5, prior=1, proposed=3)
        assert confirmation["coverage"]["missed"] == 91
        assert confirmation["coverage"]["proposed"] == 5
        assert sum(confirmation["coverage"]["accepted"]) == 0
        for group in final["records"].values():
            for record in group.values():
                a, b = [np.asarray(record[t][key]["cm"]) for key in ("previous", "adaptive")]
                np.testing.assert_array_equal(a.sum(1), b.sum(1))
                assert (a.diagonal()[:3] <= b.diagonal()[:3]).all()
                assert (a.diagonal()[:3] * b.sum(0)[:3] <= b.diagonal()[:3] * a.sum(0)[:3]).all()


def test_exclusion_audit_covers_every_independent_miss(panels):
    report = read("amv-misses")
    rows = panels[1]["records"]["confirmation"]
    assert set(report) == set(TARGETS) | {k for k, r in rows.items() if r["36"]["coverage"]["missed"]}
    assert sum(r["excluded"] for k, r in report.items() if k in rows) == 86
    for k, entry in report.items():
        row = rows[k] if k in rows else panels[1]["records"]["development"][k]
        coverage = row["36"]["coverage"]
        assert entry["excluded"] == coverage["missed"] - coverage["proposed"]
        for field in ("weak_v", "weak_flank", "between_shape_limits"):
            assert 0 <= entry.get(field, 0) <= entry["valid"] <= entry["excluded"]


def test_exclusion_summary_separates_invalid_features(monkeypatch):
    from scripts import amv_misses

    data = dict(
        ref36=np.array([2, 2, 2, 1]),
        ok=np.array([True, False, True, True]),
        x=np.array([beat(qrs=0.91, near_v=0.6), beat(), beat(), beat(qrs=0.91)]),
    )
    monkeypatch.setattr(amv_misses, "load", lambda k: data)
    row = {"36": {"coverage": dict(missed=3, proposed=1)}}
    entry = amv_misses.describe("example", row)
    assert entry["excluded"] == 2
    assert entry["valid"] == entry["weak_v"] == entry["between_shape_limits"] == 1


def test_raw_signal_replay(panels):
    first, final = panels
    for name in ("amv-replay", "amv-final-replay"):
        audit = read(name)
        for path, expected in audit["sources"].items():
            assert digest(Path(path)) == expected
        groups = (
            first["records"]
            if name == "amv-replay"
            else {"confirmation": final["records"]["confirmation"]}
        )
        assert set(audit["records"]) == {
            k
            for g in groups.values()
            for k, r in g.items()
            if r["changes"] or k in TARGETS or (name == "amv-final-replay" and r["eligible"])
        }
        for role, g in groups.items():
            for k, r in g.items():
                if k in audit["records"]:
                    checked = audit["records"][k]
                    assert checked["changes"] == final["records"][role][k]["changes"]
                    if role != "confirmation":
                        assert checked["initial"] == r["changes"]
