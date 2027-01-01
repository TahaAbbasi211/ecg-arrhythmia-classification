"""Audit NCV exclusions, local morphology, blinded decisions and comparator parity."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.ncv_train import split, read, sources, digest, TARGETS, calibrate, controls_by_patient
from scripts.ncv_report import summary, table
from src.ncv import FIELDS, MODES, ROUTES, score, policy
from src.ncv_features import track, BASE, best_match
from src.research import REPORT


def test_patient_and_signal_separation():
    dev, held = split()
    assert len(dev) == 650 and set(TARGETS) <= set(dev)
    assert len(held) == 41 and not set(dev) & set(held)
    path = Path("configs/ncv.json")
    records = json.loads(path.read_text())["records"]
    hashes = {r["hashes"]["dat"] for r in records.values()}
    assert len(records) == len(hashes) == 48
    for p in Path("configs").glob("*.json"):
        if p != path:
            text = p.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), p


def test_template_lag_and_sign():
    t = np.arange(177) - 76
    w = np.exp(-((t / 4.0) ** 2))
    query = np.stack([np.roll(w, 4), np.roll(w, 22)])
    corr = best_match(query, w)
    assert corr[0] > 0.999 and corr[1] < 0.5
    np.testing.assert_allclose(corr, best_match(-query, -w))


def synthetic():
    p = np.arange(1, 151) * 360
    t = np.arange(152 * 250)
    pred = np.zeros(len(p), int)
    pred[[60, 100]] = 1
    pred[25] = 2
    p[pred != 0] -= 144
    x = np.zeros(len(t))
    for j, c in zip(p, pred, strict=True):
        x += np.exp(-(((t - j * 250 / 360) / (7 if c else 4)) ** 2))
    return p, pred, x


def test_multibeat_matching_and_no_self_vote():
    p, pred, x = synthetic()
    args = 250, p, pred, np.zeros((2, len(BASE))), np.ones(2, bool)
    h, valid = track(x, *args)
    assert valid.all()
    np.testing.assert_allclose(h, track(-x, *args)[0], atol=1e-8)
    f = dict(zip(FIELDS, h.T, strict=True))
    np.testing.assert_equal(f["matches"], [2, 2])
    np.testing.assert_equal(f["v_count"], [1, 1])
    np.testing.assert_allclose(f["rr"], 1.0)
    np.testing.assert_allclose(f["rr_scale"], 0.025)
    assert (f["one_before"] > f["query"]).all()


def test_bad_input_and_no_normal_anchors():
    p, pred, x = synthetic()
    base = np.zeros((2, len(BASE)))
    ok = np.ones(2, bool)
    assert not track(x * np.nan, 250, p, pred, base, ok)[1].any()
    assert not track(x, 250, p, np.where(pred == 0, 2, pred), base, ok)[1].any()
    with pytest.raises(ValueError):
        track(x, 250, p[::-1], pred, base, ok)
    with pytest.raises(ValueError):
        track(x, 60, p, pred, base, ok)
    with pytest.raises(ValueError):
        track(x, 250, p, pred, base[:1], ok)


def test_timeline_preserved_and_invalid_rows_abstain():
    p = np.arange(5) * 300
    pred = np.array([0, 1, 1, 2, 3])
    x = np.zeros((2, len(FIELDS)))
    for n, value in (("rr", 1.0), ("early", 0.5), ("following", 0.6), ("rr_scale", 0.04)):
        x[:, FIELDS.index(n)] = value
    x[1, 0] = np.inf
    ok = np.ones(2, bool)
    cfg = dict(routes=ROUTES, limits={"adaptive": [-50] * len(ROUTES)})
    (q, out), info = policy((p, pred), p[1:3], x, ok, cfg)
    np.testing.assert_equal(q, p)
    np.testing.assert_equal(out, [0, 2, 1, 2, 3])
    np.testing.assert_equal(pred, [0, 1, 1, 2, 3])
    assert not info["eligible"][1]
    with pytest.raises(ValueError):
        policy((p, pred), p[:2], x, ok, cfg)
    cfg["limits"]["adaptive"][1] = np.inf
    with pytest.raises(ValueError):
        policy((p, pred), p[1:3], x, ok, cfg)
    with pytest.raises(ValueError):
        score(x[:, :-1], ok)


def test_calibration_excludes_verified_beats_and_requires_independent_controls():
    k = np.repeat(np.arange(32), 3)
    raw = np.zeros((len(k), len(ROUTES)))
    raw[:3, 1] = [2.5, 2.5, 9]
    confirmed = np.zeros(len(k), bool)
    confirmed[2] = True
    keys, controls = controls_by_patient({"adaptive": (raw, np.ones(len(k), bool))}, k, confirmed)
    assert controls["adaptive"][0, 1] == 2.5
    assert calibrate(controls, keys >= 0)["adaptive"][1] == pytest.approx(2.55)
    with pytest.raises(ValueError):
        calibrate(controls, keys < 29)


def test_frozen_calibration():
    model = read("ncv-frozen")
    assert sources() == model["sources"]
    a = model["sensitivity"]
    assert a["full"]["adaptive"] == a["without_targets"]["adaptive"]
    assert a["changed"]["adaptive"] == 1
    assert a["full"]["adaptive"]["targets"] == dict(zip(TARGETS, [8, 5, 4], strict=True))
    assert a["leave_one_out"]["adaptive"]["at100"] == [0, 0, 24, 0, 0, 0]
    for name, total in (("adaptive", 23), ("fixed_scale", 16), ("single_beat", 18)):
        arm = a["full"][name]
        assert arm["at100"] == arm["at150"] == [0, 0, total, 0, 0, 0]


@pytest.mark.parametrize("role", ["development", "held"])
def test_audit(role):
    report = read("ncv-results")
    replay = read("ncv-replay")
    for result in (report, replay):
        for path, h in result["sources"].items():
            assert digest(Path(path)) == h
    g = report["groups"][role]
    with (REPORT / "ncv-events.csv").open() as stream:
        rows = [e for e in csv.DictReader(stream) if e["sample"] == role]
    assert len(rows) == g["candidates"]
    assert sum(int(e["eligible"]) for e in rows) == g["eligible"]
    for e in rows:
        active = bool(int(e["changed"]))
        assert active == (bool(int(e["eligible"])) and float(e["margin"]) > 0)
        if active:
            assert int(e["peak_360hz"]) in replay["records"][e["patient"]]["changes"]
        if role == "held" and (e["ref100"] == "V" or e["ref150"] == "V"):
            assert e["patient"] in replay["records"]
    with (REPORT / "ncv-patients.csv").open() as stream:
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
        if role == "held":
            assert coverage["errors"] == coverage["eligible"] == 7
            assert g[t]["patients_with_errors"] == 5
            assert not changed
            for name in "SV":
                for metric in ("correct", "predicted", "support", "precision", "recall"):
                    assert old[name][metric] == new[name][metric]
        assert coverage["short_recovered"] == sum(
            e[ref] == "V" and float(e["following"]) <= 0.85 for e in changed
        )
        for arm in MODES:
            field = "changed" if arm == "adaptive" else arm
            assert g[t][arm]["V"]["correct"] - old["V"]["correct"] == sum(
                int(e[field]) for e in rows if e[ref] == "V"
            )


def test_target_reference_timing():
    results = read("ncv-results")
    target = [e for e in results["timing"]["development"]["events"] if e["patient"] in TARGETS]
    assert len(target) == 17 and all(e["verified"] for e in target)
    assert sum(e["timing"]["short"] for e in target) == 14
    assert sum(e["timing"]["short_cycle"] for e in target) == 14
    for k in TARGETS:
        case = results["cases"][k]
        assert case["at100"]["errors"] == case["at150"]["errors"] == len(case["changes"])


def test_uniform_relaxation_cost():
    with (REPORT / "ncv-events.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["sample"] == "held" and int(r["eligible"])]
    for ref in ("ref100", "ref150"):
        first = max(float(r["margin"]) for r in rows if r[ref] == "V")
        higher = [r[ref] for r in rows if float(r["margin"]) > first]
        assert sorted(higher) == list("NNNNNNSSU")


def test_confirmation():
    confirmation = read("ncv-confirmation")
    for path, h in confirmation["sources"].items():
        assert digest(Path(path)) == h
    data = json.loads(Path("configs/ncv-confirmation.json").read_text())
    dev, _ = split()
    reserved = json.loads(Path("configs/ncv.json").read_text())["records"]
    keys = set(confirmation["records"])
    assert keys == set(data["records"])
    assert len(keys) == 24 and not keys.intersection(set(dev) | set(reserved))
    hashes = {r["hashes"]["dat"] for r in data["records"].values()}
    assert len(hashes) == 24
    for path in Path("configs").glob("*.json"):
        if path.name != "ncv-confirmation.json":
            text = path.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), path
    assert len(data["counts"]) == 384
    assert all(not data["screen"][k]["sparse"] for k in keys)
    rows = confirmation["records"]
    np.testing.assert_equal(summary(rows), confirmation["group"])
    assert table({"confirmation": rows}) == (REPORT / "ncv-confirmation-patients.csv").read_text()
    for key in ("36", "54"):
        result = confirmation["group"][key]
        assert result["coverage"]["errors"] == 39 and result["coverage"]["eligible"] == 35
        assert result["patients_with_errors"] == 8
        assert result["previous"]["V"]["support"] == 818
        assert result["previous"]["F"]["support"] == 0
        for k, r in confirmation["records"].items():
            counts = data["counts"][data["records"][k]["segment"]]
            old, new = (np.array(r[key][arm]["cm"]) for arm in ("previous", "adaptive"))
            np.testing.assert_equal(old.sum(1)[:3], [counts[n] for n in "NSV"])
            events = r["events"]
            ref_index = int(key == "54")
            num = sum(e["reference"][ref_index] == 2 for e in events)
            assert r["audit" + key]["errors"] == num
            changed = [e for e in events if e["changed"]]
            assert not changed
            assert all(not e["eligible"] or e["margin"] <= 0 for e in events)
            accepted = np.bincount([e["reference"][ref_index] for e in changed], minlength=6)
            np.testing.assert_equal(accepted, r["audit" + key]["accepted"])
            expected = old.copy()
            accepted[4] = 0
            expected[:, 1] -= accepted
            expected[:, 2] += accepted
            np.testing.assert_equal(new, expected)
