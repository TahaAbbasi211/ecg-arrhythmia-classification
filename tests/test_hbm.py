"""Audit patient isolation, prototype matching and all frozen changes."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.hbm_train import split, sources, read, digest, TARGETS
from src.hbm import policy, GROUPS
from src.hbm_calibration import statistics, calibrate, apply, CUTS
from src.hbm_features import centers, match, VIEWS
from src.cmr_features import FIELDS
from src.research import REPORT


def test_reservation():
    old, held = split()
    assert len(held) == 54 and not set(old) & set(held)
    reserved = json.loads(Path("configs/hbm.json").read_text())
    assert len(reserved["records"]) == 60
    hashes = {r["hashes"]["dat"] for r in reserved["records"].values()}
    for path in Path("configs").glob("*.json"):
        if path.name != "hbm.json":
            text = path.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), path


def test_centers_preserve_distinct_modes():
    z = np.repeat([[-2.0, 0.0], [2.0, 0.0]], 12, axis=0)
    np.testing.assert_equal(centers(z, 1), [[0.0, 0.0]])
    np.testing.assert_equal(centers(z, 12), [[-2.0, 0.0], [2.0, 0.0]])


def test_prototypes_depend_on_lead_and_predictions_only():
    p = np.arange(1, 111) * 360
    t = np.arange(112 * 250)
    pred = np.zeros(len(p), int)
    pred[::9] = 2
    pred[42] = 1
    x = np.zeros(len(t))
    for j, c in zip(p, pred, strict=True):
        x += np.exp(-(((t - j * 250 / 360) / (4 if c == 0 else 8)) ** 2))
    x += np.random.default_rng(42).normal(0, 0.0001, len(t))
    a, valid = match(x, 250, p, pred)
    b, second = match(-x, 250, p, pred)
    assert valid.all() and second.all() and a[0, 0] < a[0, 1]
    np.testing.assert_allclose(a, b, atol=1e-8)
    assert not match(x, 250, p, np.where(pred == 2, 0, pred))[1].any()
    assert not match(x * np.nan, 250, p, pred)[1].any()
    with pytest.raises(ValueError):
        match(x, 250, p[::-1], pred)


def test_one_trial_per_patient_and_no_reward_for_repeated_errors():
    raw = np.array([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    y = np.array([True, False, False, True])
    keys, _, trials, errors = statistics(raw, np.ones(len(y), bool), y, np.array(["a", "a", "a", "b"]))
    assert len(keys) == 2
    j = np.where(CUTS == 1.5)[0][0]
    np.testing.assert_equal(trials.sum(0)[:, j], [2, 1, 1])
    np.testing.assert_equal(errors.sum(0)[:, j], [1, 1, 0])


def test_trim_and_partial_pooling():
    control = np.arange(40.0)[:, None]
    n = np.full((2, len(CUTS)), 10)
    e = np.zeros_like(n)
    cfg = calibrate(control, n, e, [0.5])
    control[-1] = 1e6
    e[0] = 5
    changed = calibrate(control, n, e, [0.5])
    np.testing.assert_equal(cfg["tail"], changed["tail"])
    assert (cfg["upper"] < changed["upper"]).all()
    assert (cfg["upper"] > cfg["mean"]).all()
    with pytest.raises(ValueError):
        calibrate(control[:29], n, e, [0.5])


def test_uncertainty_can_veto_and_invalid_limits_fail_closed():
    raw = np.ones((1, 1))
    ok = np.ones(1, bool)
    cfg = dict(upper=np.zeros((1, len(CUTS))), thresholds=[0.9])
    assert apply(raw, ok, cfg)["active"][0]
    cfg["upper"][:] = 0.8
    assert not apply(raw, ok, cfg)["active"][0]
    cfg["upper"][0, 0] = np.nan
    with pytest.raises(ValueError):
        apply(raw, ok, cfg)


def test_only_remaining_s_can_change():
    p = np.arange(6) * 300
    pred = np.array([0, 1, 2, 3, 1, 4])
    x = np.ones((2, len(FIELDS)))
    x[:, FIELDS.index("noise")] = 0.01
    x[:, FIELDS.index("coupling")] = 0.7
    x[1, 0] = np.nan
    cfg = dict(groups=GROUPS, upper=np.zeros((4, len(CUTS))), thresholds=[-50] * 4)
    args = x, np.ones(2, bool), np.ones((2, len(VIEWS))), cfg
    (q, out), _ = policy((p, pred), p[pred == 1], *args)
    np.testing.assert_equal(q, p)
    np.testing.assert_equal(out, [0, 2, 2, 3, 1, 4])
    np.testing.assert_equal(pred, [0, 1, 2, 3, 1, 4])
    with pytest.raises(ValueError):
        policy((p, pred), p[:2], *args)


def test_frozen_calibration_and_sensitivity():
    cfg = read("hbm-frozen")
    assert sources() == cfg["sources"]
    a = cfg["multi"]["sensitivity"]
    assert (
        a["changed"] == 0
        and a["primary"] == a["loo"] == a["always"] == a["ever"] == a["without_targets"]
    )
    assert a["primary"]["targets"] == dict(zip(TARGETS, [16, 4, 3], strict=True))
    assert max(a["max_threshold_shift"]) < 0.02
    assert a["primary"]["at100"] == a["primary"]["at150"] == [0, 0, 30, 0, 0, 0]
    assert cfg["single"]["sensitivity"]["primary"]["at100"] == [0, 0, 16, 0, 0, 0]


def test_patient_exclusion_matches_refitting_from_scratch():
    rng = np.random.default_rng(42)
    patient = np.repeat(np.arange(45), 6)
    raw = rng.normal(size=(len(patient), 4))
    valid = rng.random(len(patient)) > 0.1
    valid[patient == 4] = False
    confirmed = rng.random(len(patient)) < 0.25
    _, controls, n, e = statistics(raw, valid, confirmed, patient)
    for k in (0, 4, 43):
        keep = patient != k
        _, c2, n2, e2 = statistics(raw[keep], valid[keep], confirmed[keep], patient[keep])
        a = calibrate(np.delete(controls, k, axis=0), n.sum(0) - n[k], e.sum(0) - e[k], np.ones(4))
        b = calibrate(c2, n2.sum(0), e2.sum(0), np.ones(4))
        for field in a:
            np.testing.assert_equal(a[field], b[field])


def test_ledgers_and_raw_replay():
    report = read("hbm-results")
    replay = read("hbm-replay")
    for record in (report, replay):
        for name, h in record["sources"].items():
            assert digest(Path(name)) == h
    with (REPORT / "hbm-events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    for role in ("development", "held"):
        rows = [e for e in events if e["sample"] == role]
        g = report["groups"][role]
        assert len(rows) == g["candidates"]
        assert sum(int(e["eligible"]) for e in rows) == g["eligible"]
        for e in rows:
            assert int(e["changed"]) == (int(e["eligible"]) and float(e["margin"]) > 0)
        for t, ref in (("36", "ref100"), ("54", "ref150")):
            block = g[t]
            for arm, field in (("single", "single"), ("accepted", "changed")):
                counts = np.bincount(
                    ["NSVFQU".index(e[ref]) for e in rows if int(e[field])], minlength=6
                )
                np.testing.assert_equal(counts, block["coverage"][arm])
            assert block["coverage"]["errors"] == sum(e[ref] == "V" for e in rows)
    for k, r in report["cases"].items():
        assert r["changes"] == [
            int(e["peak_360hz"]) for e in events if e["patient"] == k and int(e["changed"])
        ]
        if r["changes"] or k in replay["records"]:
            assert replay["records"][k]["changes"] == r["changes"]
    _, held = split()
    required = {
        k for k, r in report["cases"].items() if r["changes"] or (k in held and r["at100"]["errors"])
    }
    assert len(required) == 16 and replay["records"].keys() == required


def test_held_abstentions_and_unpenalized_changes():
    d = read("hbm-diagnostics")
    for path, h in d["sources"].items():
        assert digest(Path(path)) == h
    for role in ("development", "held"):
        totals = d[role]["totals"]
        assert totals["errors"] == sum(v for k, v in totals.items() if k != "errors")
    assert d["held"]["totals"] == dict(
        errors=56,
        unavailable=1,
        short_pause=32,
        coupling_only=2,
        other_gate=0,
        below=21,
        veto=0,
        accepted=0,
    )
    assert d["held"]["unpenalized"]["at100"] == [1, 0, 0, 0, 2, 0]
    assert d["development"]["unpenalized"]["at100"] == [2, 3, 55, 0, 0, 0]


def test_patient_safety_at_both_tolerances():
    d = read("hbm-results")
    with (REPORT / "hbm-patients.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * (534 + 54)
    for row in rows:
        assert int(row["adaptive_tp"]) >= int(row["previous_tp"])
        assert int(row["adaptive_fp"]) <= int(row["previous_fp"])
        assert int(row["change_unscored"]) == 0
    for t in ("36", "54"):
        for role in ("development", "held"):
            group = d["groups"][role][t]
            assert group["previous"]["N"] == group["adaptive"]["N"]
            assert group["adaptive"]["F"]["support"] == 0
            assert group["coverage"]["accepted"] == [0, 0, 30 if role == "development" else 0, 0, 0, 0]
        assert d["groups"]["held"][t]["coverage"]["errors"] == 56
