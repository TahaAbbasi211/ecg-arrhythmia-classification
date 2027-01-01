"""Audit cycle coordinates, patient-excluded transfer, margins and reference ledgers."""

import csv
from pathlib import Path
import numpy as np
import pytest
from scripts.cld_train import TARGETS, learn, limits, digest, sources
from scripts.cld_report import read, REPORT
from scripts.cld_held import split
from scripts.cld_second import cohort
from src.cld import FIELDS, MODES, ROUTES, embedding, retrieve, components, decide, policy


def bank():
    centers = np.zeros((5, 8))
    centers[:, 0] = [0, 0.1, 1, 2, 3]
    b = dict(centers=centers, owners=["a", "a", "b", "c", "d"])
    return dict(control=b, ventricular=b)


def features(n):
    x = np.zeros((n, len(FIELDS)))
    for field, v in dict(
        rate=1.0,
        coupling=0.5,
        pause=0.6,
        amp=1.0,
        span=1.0,
        width=56,
        pre=0.025,
        post=0.035,
        noise=0.003,
    ).items():
        x[:, FIELDS.index(field)] = v
    return x


def test_cycle_invariance_of_morphology():
    x = features(3)
    x[1, FIELDS.index("pause")] = 1.5
    x[2, FIELDS.index("coupling")] = 0.75
    x[2, FIELDS.index("pause")] = 0.9
    d = components(x, np.ones(3, bool), np.repeat("new", 3), bank())
    np.testing.assert_allclose(d["cycle"], [1.1, 2, 1.65])
    np.testing.assert_allclose(d["share"], [5 / 11, 0.25, 5 / 11])
    np.testing.assert_equal(embedding(x), np.repeat(embedding(x[:1]), 3, axis=0))
    np.testing.assert_equal(d["distance"], np.repeat(d["distance"][:1], 3, axis=0))
    assert d["raw"][0, 2] > d["raw"][1, 2]


def test_three_distinct_donors_and_no_self_matching():
    z = np.zeros((2, 8))
    result = retrieve(z, np.array(["a", "new"]), bank())
    np.testing.assert_allclose(result, [[2, 2], [1, 1]])
    bad = bank()
    bad["control"]["centers"][0, 0] = np.nan
    with pytest.raises(ValueError):
        retrieve(z, np.array(["a", "new"]), bad)


def test_reference_agreement_and_target_exclusion():
    y = np.array([0, 1, 2, 4, 5, 2, 2])
    data = dict(
        patient=np.array(["a", "b", "c", "d", "e", "f", TARGETS[0]]),
        x=features(7),
        ref36=y,
        ref54=np.array([0, 1, 2, 4, 5, 1, 2]),
    )
    b = learn(data)
    assert b["control"]["owners"] == ["a", "b"]
    assert b["ventricular"]["owners"] == ["c"]


def test_threshold_and_uncertainty():
    d = dict(
        raw=np.array([[1, 0.5, 0.5, 0.5], [1.2, 0.5, 0.5, 0.5], [1.2, 0.5, 0.5, 0.5]]),
        valid=np.ones((3, 4), bool),
        transfer=np.zeros(3),
        penalty=np.array([0.0, 0.0, 0.2]),
    )
    thresholds = limits(d, np.array([True, False, False]), "adaptive")
    np.testing.assert_allclose(thresholds, [1.05, 0.85, 0.85, 0.85])
    np.testing.assert_equal(decide(d, thresholds)["active"], [False, True, False])
    assert not decide(d, [1.2] * 4)["active"].any()
    with pytest.raises(ValueError):
        decide(d, [np.nan] * 4)


def test_grid_and_invalid_features():
    grid = np.arange(6) * 280, np.array([0, 1, 2, 1, 1, 3])
    peaks = grid[0][grid[1] == 1]
    x = features(3)
    x[1, 0] = np.nan
    cfg = dict(bank=bank(), limits=dict(adaptive=[-100] * 4), routes=ROUTES)
    ok = np.array([True, True, False])
    (p, out), info, _ = policy(grid, peaks, x, ok, "icentia-a", cfg)
    np.testing.assert_equal(p, grid[0])
    np.testing.assert_equal(out, [0, 2, 2, 1, 1, 3])
    np.testing.assert_equal(grid[1], [0, 1, 2, 1, 1, 3])
    np.testing.assert_equal(info["eligible"], [True, False, False])
    with pytest.raises(ValueError):
        policy(grid, peaks[::-1], x, ok, "a", cfg)
    with pytest.raises(ValueError):
        policy(grid, peaks, x, ok[:2], "a", cfg)


def test_empty_grid():
    p = np.arange(2) * 360
    cfg = read("cld-frozen")
    (_, out), info, _ = policy((p, np.array([0, 2])), p[:0], features(0), np.zeros(0, bool), "new", cfg)
    np.testing.assert_equal(out, [0, 2])
    assert len(info["active"]) == 0


def test_freeze_and_separation():
    cfg = read("cld-frozen")
    assert sources() == cfg["sources"]
    dev, first = split()
    second = cohort()
    assert (len(dev), len(first), len(second)) == (715, 36, 24)
    assert set(TARGETS) <= dev.keys()
    for b in cfg["bank"].values():
        assert set(b["owners"]) <= set(dev) - set(TARGETS)
    assert not (first.keys() & second.keys())
    hashes = {r["hashes"]["dat"] for r in (first | second).values()}
    assert len(hashes) == 60
    for p in Path("configs").glob("*.json"):
        if p.name not in ("cld.json", "cld-second.json"):
            text = p.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), p
    assert cfg["arms"]["adaptive"] == cfg["without_targets"] == cfg["leave_one_out"]
    assert cfg["arms"]["adaptive"]["targets"] == dict(zip(TARGETS, [14, 8, 6], strict=True))
    assert cfg["arms"]["adaptive"]["errors"] == 0


def ledger(prefix, role, kind):
    with (REPORT / f"{prefix}-{kind}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["sample"] == role]


@pytest.mark.parametrize("role", ["development", "held", "second"])
def test_audit(role):
    prefix = "cld-second" if role == "second" else "cld"
    result = read("cld-second" if role == "second" else "cld-results")
    replay = read("cld-replay")
    for artifact in (result, replay):
        for path, h in artifact["sources"].items():
            assert digest(Path(path)) == h
    g = result["groups"][role]
    rows = ledger(prefix, role, "events")
    patients = ledger(prefix, role, "patients")
    assert len(rows) == g["candidates"]
    assert len(patients) == 4 * g["patients"]
    assert sum(int(e["eligible"]) for e in rows) == g["eligible"]
    for row in patients:
        assert int(row["adaptive_tp"]) >= int(row["previous_tp"])
        assert int(row["adaptive_fp"]) <= int(row["previous_fp"])
        assert int(row["change_unscored"]) == 0
    for e in rows:
        active = bool(int(e["changed"]))
        assert active == (bool(int(e["eligible"])) and float(e["margin"]) > 0)
        if active:
            assert e["ref100"] == e["ref150"] == "V"
            assert int(e["peak_360hz"]) in result["cases"][e["patient"]]["changes"]
        if role != "second" and (active or (role == "held" and "V" in (e["ref100"], e["ref150"]))):
            assert result["cases"][e["patient"]]["changes"] == replay["records"][e["patient"]]["changes"]
    for t, ref in (("36", "ref100"), ("54", "ref150")):
        old = g[t]["previous"]
        new = g[t]["adaptive"]
        coverage = g[t]["coverage"]
        assert old["N"] == new["N"] and new["F"]["support"] == 0
        assert old["S"]["correct"] == new["S"]["correct"]
        assert coverage["errors"] == sum(e[ref] == "V" for e in rows)
        assert coverage["eligible"] == sum(e[ref] == "V" and int(e["eligible"]) for e in rows)
        for arm in MODES:
            field = "changed" if arm == "adaptive" else arm
            assert g[t][arm]["V"]["correct"] - old["V"]["correct"] == sum(
                int(e[field]) for e in rows if e[ref] == "V"
            )
        assert coverage["accepted"] == [0, 0, sum(int(e["changed"]) for e in rows), 0, 0, 0]


def test_target_and_reference_audit():
    r = read("cld-results")
    for k, n in zip(TARGETS, [14, 10, 6], strict=True):
        assert r["cases"][k]["at100"]["errors"] == r["cases"][k]["at150"]["errors"] == n
    events = [e for c in r["cases"].values() for e in c["timing"]]
    assert len(events) == 35 and all(e["verified"] for e in events)
    held = [e for e in ledger("cld", "held", "events") if e["eligible"] == "1"]
    for ref in ("ref100", "ref150"):
        first = max(float(e["margin"]) for e in held if e[ref] == "V")
        assert sorted(e[ref] for e in held if float(e["margin"]) > first) == ["N", "N", "S"]


def test_independent_coverage_and_precision():
    first = read("cld-results")["groups"]["held"]
    second = read("cld-second")["groups"]["second"]
    for tol in ("36", "54"):
        assert first[tol]["coverage"]["errors"] == 15
        assert first[tol]["coverage"]["eligible"] == 14
        assert second[tol]["coverage"]["errors"] == 0
        for sample in (first, second):
            assert sum(sample[tol]["coverage"]["accepted"]) == 0
            for name in "NSV":
                for metric in ("precision", "recall", "predicted", "support"):
                    baseline = sample[tol]["previous"][name][metric]
                    assert all(sample[tol][arm][name][metric] == baseline for arm in MODES)
    stats = [g["36"]["adaptive"]["V"] for g in (first, second)]
    assert [sum(a[n] for a in stats) for n in ("correct", "predicted", "support")] == [1997, 8621, 2139]
