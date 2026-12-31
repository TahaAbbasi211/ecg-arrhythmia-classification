"""Verify the stress failure, frozen veto, mixed replication and review accounting."""

import json
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.regime_train import EXCLUDED
from scripts.regime_guard import sources as guard_sources
from scripts.regime_stress import sources as stress_sources
from scripts.regime_repeat import initial, selection
from scripts.regime_replication import verify, sources, groups, table, log, audit_table
from scripts.regime_guard_report import build, groups as guarded_groups, sources as guarded_sources
from src.research import REPORT


def plain(data):
    return json.loads(json.dumps(data, default=lambda x: x.tolist()))


def test_folds_and_guard():
    r = read("regime-stress")
    f = read("regime-frozen")
    a = read("regime-guard")
    assert r["sources"] == stress_sources() and a["sources"] == guard_sources()
    patients = set(f["fit"] + f["validation"])
    assert EXCLUDED not in patients
    assert len(r["folds"]) == 5
    seen = set()
    initial_counts = []
    for fold in r["folds"]:
        test = set(fold["test"])
        assert not seen & test
        assert patients - test == set(fold["threshold_patients"])
        assert set(fold["fit"]) <= patients - test
        seen |= test
        for k, v in fold["test"].items():
            initial_counts.append(v["adaptive"])
            assert (np.asarray(a["replay"][k]) <= v["adaptive"]).all()
    assert seen == patients == set(a["maxima"]) == set(a["replay"])
    np.testing.assert_equal(np.sum(initial_counts, axis=0), [[25, 13, 0, 0, 3, 0]] * 2)
    np.testing.assert_equal(np.sum(list(a["replay"].values()), axis=0), [[15, 0, 0, 0, 2, 0]] * 2)
    expected = np.maximum(
        f["limits"], np.ceil(np.max(list(a["maxima"].values()), axis=0) * 100) / 100 + 0.02
    )
    np.testing.assert_equal(expected, a["limits"])


def test_second_screen():
    first, repeat = initial(), selection()
    verify(first, repeat)
    with pytest.raises(ValueError):
        verify(first, dict(repeat, records=first["records"]))
    assert len(repeat["records"]) == 120
    report = read("regime-repeat")
    assert report["sources"] == sources()
    rows = report["records"]
    assert set(rows) == set(report["audit"]) == {k for k, r in repeat["yield"].items() if r["sparse"]}
    assert report["groups"] == plain(groups(read("regime-results")["records"]["fresh"], rows))
    for k, r in rows.items():
        assert 0 < first["counts"][k]["S"] <= 12
        for j, t in enumerate(("36", "54"), 1):
            for i, c in enumerate("NS"):
                assert sum(r[t]["previous"]["cm"][i]) == first["counts"][k][c]
            counts = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            np.testing.assert_equal(counts, report["audit"][k][t]["switched"])
    for name, render, data in (
        ("patients", table, rows),
        ("events", log, rows),
        ("audit", audit_table, report["audit"]),
    ):
        assert render(dict(replication=data)) == (REPORT / f"regime-repeat-{name}.csv").read_text()


def test_guarded_reports():
    report = read("regime-guard-results")
    assert report["sources"] == guarded_sources()
    rows = report["records"]
    assert plain(build()) == rows
    assert report["groups"] == plain(guarded_groups(rows))
    assert table(rows) == (REPORT / "regime-guard-patients.csv").read_text()
    assert log(rows) == (REPORT / "regime-guard-events.csv").read_text()
    assert not rows["development"][EXCLUDED]["events"]
    for name, group in rows.items():
        for r in group.values():
            assert len({e[0] for e in r["events"] + r["review"]}) == len(r["events"]) + len(r["review"])
            assert all(e[-3] > e[-1] for e in r["events"])
            assert all(e[-3] <= e[-1] for e in r["review"])
            for j, t in enumerate(("36", "54"), 1):
                cm = np.array(r[t]["previous"]["cm"])
                after = np.array(r[t]["adaptive"]["cm"])
                np.testing.assert_equal(cm[:, 2:], after[:, 2:])
                np.testing.assert_equal(cm.sum(1), after.sum(1))
                assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == len(r["events"])
                assert r[t]["adaptive"]["calls"][0] - r[t]["unguarded"]["calls"][0] == len(r["review"])
                counts = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
                counts[4] = 0
                np.testing.assert_equal(cm[:, 1] - after[:, 1], counts)
                if name == "development":
                    assert not counts[1:].any()
    for t in ("36", "54"):
        assert report["groups"]["mixed_development"][t]["adaptive"]["S"]["fp_reduced"] == 29
        assert report["groups"]["without_p03991"][t]["adaptive"]["S"]["fp_reduced"] == 47


def test_replication_safety_and_coverage():
    data = read("regime-guard-results")
    records = data["records"]
    assert len(records["first"]) == 18 and len(records["replication"]) == 21
    patients = records["first"] | records["replication"]
    assert {k for k, r in patients.items() if r["events"]} == {"p02741"}
    assert {k for k, r in patients.items() if r["review"]} == {"p08896"}
    for t in ("36", "54"):
        for r in patients.values():
            old, new = [np.array(r[t][name]["cm"]) for name in ("previous", "adaptive")]
            np.testing.assert_equal(old[1:], new[1:])
            assert new[0, 0] >= old[0, 0]
        s = data["groups"]["replication"][t]["adaptive"]["S"]
        assert (s["correct"], s["support"], s["predicted"], s["fp_reduced"]) == (18, 98, 34, 1)
        assert s["harmed"] == 0 and s["fp_without_largest"] == 0
