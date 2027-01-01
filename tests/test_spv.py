"""Short-pause regression, waveform alignment and patient split checks."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.spv_train import read, sources, digest, split, calibrate, maxima, TARGETS
from scripts.spv_confirmation import confirmation
from scripts.spv_timing import intervals
from src.spv import MODES, ROUTES, decide, policy, score
from src.spv_features import FIELDS, windows, extract
from src.research import REPORT


def synthetic():
    p = np.arange(1, 111) * 360
    t = np.arange(112 * 250)
    pred = np.zeros(len(p), int)
    pred[24:30] = 1
    x = np.zeros(len(t))
    for j, c in zip(p, pred, strict=True):
        x += np.exp(-(((t - j * 250 / 360 - (9 if c else 0)) / (6 if c else 4)) ** 2))
    return p, pred, x


def test_recenter_windows_without_moving_peaks():
    p, pred, x = synthetic()
    original = p.copy()
    _, safe, offset = windows(x, 250, p)
    assert safe.all() and (abs(offset) <= 16).all()
    assert (offset[pred == 1] > 0).all()
    views = extract(x, 250, p, pred, True)
    np.testing.assert_equal(views["unaligned"][0][:, FIELDS.index("offset")], 0)
    assert views["adaptive"][1].all()
    assert np.all(views["adaptive"][0][:, FIELDS.index("run")] == 6)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_allclose(views["adaptive"][0], extract(-x, 250, p, pred)["adaptive"][0], atol=1e-8)


def test_empty_insufficient_or_nonfinite_signal_abstains():
    p, pred, x = synthetic()
    for a in (x * np.nan, x * 0, x[:50]):
        assert not extract(a, 250, p, pred)["adaptive"][1].any()
    assert not extract(x, 250, p, np.ones_like(pred))["adaptive"][1].any()
    assert extract(x, 250, p, np.zeros_like(pred))["adaptive"][0].shape == (0, len(FIELDS))
    with pytest.raises(ValueError):
        extract(x, 250, p[::-1], pred)
    with pytest.raises(ValueError):
        extract(x, 80, p, pred)


def test_original_window_requires_support_on_the_same_route():
    limits = {n: np.ones(len(ROUTES)) for n in MODES}
    valid = np.ones(5, bool)
    a = np.zeros((5, len(ROUTES)))
    b = a.copy()
    a[:, 0] = [1.1, 0.5, 0.5, 0.25, 0.5]
    b[1:, 0] = 2.0
    b[2, 0] = 0
    b[2, 1] = 2.0
    held = valid.copy()
    held[-1] = False
    d = decide({"adaptive": (a, valid), "unaligned": (b, held)}, limits, "adaptive")
    np.testing.assert_equal(d["active"], [True, True, False, False, False])
    np.testing.assert_equal(d["aligned_only"], [True, False, False, False, False])


def test_invalid_features_fail_closed():
    x = np.zeros((2, len(FIELDS)))
    x[:, FIELDS.index("rate")] = 1.0
    x[:, FIELDS.index("coupling")] = 0.5
    x[:, FIELDS.index("pause")] = 0.48
    x[1, 0] = np.nan
    pred = np.array([0, 1, 1, 2, 3])
    p = np.arange(5) * 300
    cfg = dict(routes=ROUTES, limits={n: [-50] * len(ROUTES) for n in MODES})
    views = {n: (x, np.ones(2, bool)) for n in MODES}
    (q, out), _ = policy((p, pred), p[1:3], views, cfg)
    np.testing.assert_equal(p, q)
    np.testing.assert_equal(out, [0, 2, 1, 2, 3])
    np.testing.assert_equal(pred, [0, 1, 1, 2, 3])
    with pytest.raises(ValueError):
        policy((p, pred), p[:2], views, cfg)
    cfg["limits"]["adaptive"][1] = np.inf
    with pytest.raises(ValueError):
        policy((p, pred), p[1:3], views, cfg)
    with pytest.raises(ValueError):
        score(x[:, :-1], np.ones(2, bool))


def test_control_maxima_ignore_case_volume():
    k = np.repeat(np.arange(32), 3)
    raw = np.zeros((len(k), len(ROUTES)))
    raw[:3, 1] = [2.5, 2.5, 9]
    confirmed = np.zeros(len(k), bool)
    confirmed[2] = True
    keys, controls = maxima({"adaptive": (raw, np.ones(len(k), bool))}, k, confirmed)
    assert controls["adaptive"][0, 1] == 2.5
    assert calibrate(controls, keys >= 0)["adaptive"][1] == pytest.approx(2.56)
    with pytest.raises(ValueError):
        calibrate(controls, keys < 29)


def test_development_calibration():
    model = read("spv-frozen")
    assert sources() == model["sources"]
    a = model["sensitivity"]
    assert a["full"]["adaptive"] == a["leave_one_out"]["adaptive"] == a["without_targets"]["adaptive"]
    assert a["changed"]["adaptive"] == 0
    assert a["full"]["adaptive"]["targets"] == dict(zip(TARGETS, [19, 4, 8], strict=True))
    for name, total in (("adaptive", 38), ("aligned", 34), ("unaligned", 32), ("global", 13)):
        arm = a["full"][name]
        assert arm["at100"] == arm["at150"] == [0, 0, total, 0, 0, 0]


def test_cohort_hashes_and_exclusions():
    old, first = split()
    assert len(first) == 38 and len(old) == 588 and not set(first) & set(old)
    paths = [Path("configs/spv.json"), Path("configs/spv-confirmation.json")]
    hashes = [r["hashes"]["dat"] for p in paths for r in json.loads(p.read_text())["records"].values()]
    assert len(hashes) == len(set(hashes)) == 64
    for p in Path("configs").glob("*.json"):
        if p not in paths:
            text = p.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), p
    assert not (set(first) | set(old)) & confirmation().keys()


@pytest.mark.parametrize("role", ["development", "held", "confirmation"])
def test_audit(role):
    second = role == "confirmation"
    prefix = "spv-confirmation" if second else "spv"
    report = read(prefix if second else "spv-results")
    replay = report["replay"] if second else read("spv-replay")["records"]
    for path, h in report["sources"].items():
        assert digest(Path(path)) == h
    g = report["groups"][role]
    with (REPORT / f"{prefix}-events.csv").open() as stream:
        rows = [e for e in csv.DictReader(stream) if e["sample"] == role]
    assert len(rows) == g["candidates"]
    assert sum(int(e["eligible"]) for e in rows) == g["eligible"]
    for e in rows:
        active = bool(int(e["changed"]))
        assert active == (bool(int(e["eligible"])) and float(e["margin"]) > 0)
        if active:
            assert int(e["aligned"]) or int(e["unaligned"])
            assert int(e["peak_360hz"]) in replay[e["patient"]]["changes"]
        if role != "development" and (e["ref100"] == "V" or e["ref150"] == "V"):
            assert e["patient"] in replay
    with (REPORT / f"{prefix}-patients.csv").open() as stream:
        patients = [r for r in csv.DictReader(stream) if r["sample"] == role]
    assert len(patients) == 4 * g["patients"]
    for patient in patients:
        assert int(patient["adaptive_tp"]) >= int(patient["previous_tp"])
        assert int(patient["adaptive_fp"]) <= int(patient["previous_fp"])
        assert int(patient["change_unscored"]) == 0
    for t, ref in (("36", "ref100"), ("54", "ref150")):
        old = g[t]["previous"]
        new = g[t]["adaptive"]
        coverage = g[t]["coverage"]
        assert old["N"] == new["N"] and new["F"]["support"] == 0
        assert coverage["errors"] == sum(e[ref] == "V" for e in rows)
        changed = [e for e in rows if int(e["changed"])]
        counts = np.bincount(["NSVFQU".index(e[ref]) for e in changed], minlength=6)
        np.testing.assert_equal(counts, coverage["accepted"])
        assert counts[2] == len(changed)
        assert coverage["short_recovered"] == sum(
            e[ref] == "V" and float(e["following"]) <= 0.85 for e in changed
        )
        for arm, field in (
            ("adaptive", "changed"),
            ("aligned", "aligned"),
            ("unaligned", "unaligned"),
            ("global", "global"),
        ):
            assert g[t][arm]["V"]["correct"] - old["V"]["correct"] == sum(
                int(e[field]) for e in rows if e[ref] == "V"
            )


def test_first_independent_recovery():
    r = read("spv-results")
    for t in ("36", "54"):
        assert r["groups"]["held"][t]["coverage"]["accepted"] == [0, 0, 1, 0, 0, 0]
        assert r["groups"]["development"][t]["coverage"]["accepted"] == [0, 0, 38, 0, 0, 0]
    assert r["cases"]["p10672"]["changes"] == [138459]
    for path, h in read("spv-replay")["sources"].items():
        assert digest(Path(path)) == h


def test_reference_audit_rejects_missing_neighbors_and_gaps():
    t = np.arange(20) * 360
    y = np.zeros(20, int)
    y[10] = 2
    t[10:] -= 180
    t[11:] -= 90
    a = intervals(t, y, 10)
    assert a["short"] and a["cycle"] == 1.25
    y[9] = 4
    assert intervals(t, y, 10) is None
    y[9] = 0
    t[11:] += 720
    assert intervals(t, y, 10) is None


def test_reference_timing_is_independent_of_peak_offsets():
    report = read("spv-timing")
    for path, h in report["sources"].items():
        assert digest(Path(path)) == h
    dev = report["groups"]["development"]
    assert dev["confirmed"] == 38 and dev["assessed"] == 19
    assert all(e["timing"] is None for e in dev["events"] if e["patient"] == "p00980")
    first = report["groups"]["held"]
    assert first["confirmed"] == first["short"] == 1
    assert first["events"][0]["timing"]["following"] == pytest.approx(0.6898263)


def test_independent_comparison_is_reported_separately():
    replication = read("spv-confirmation")
    first = read("spv-results")["groups"]["held"]
    second = replication["groups"]["confirmation"]
    combined = replication["groups"]["combined"]
    assert first["patients"] == 38 and second["patients"] == 24 and combined["patients"] == 62
    for t in ("36", "54"):
        assert second[t]["coverage"]["errors"] == 14
        assert second[t]["coverage"]["accepted"] == [0] * 6
        assert combined[t]["coverage"]["errors"] == 25
        assert combined[t]["coverage"]["accepted"] == [0, 0, 1, 0, 0, 0]
        for cls in "NSV":
            for name in ("previous", "adaptive"):
                for field in ("support", "predicted"):
                    assert (
                        combined[t][name][cls][field]
                        == first[t][name][cls][field] + second[t][name][cls][field]
                    )
