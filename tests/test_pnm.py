"""Cross-patient isolation, protected V, label accounting and physical lead replay."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.pnm_cache import split, held, REPORT, digest
from scripts.pnm_confirm_data import confirmation
from scripts.pnm_review import restrict, bundle
from scripts.pnm_report import ARMS
from src.pnm import apply, decide, evidence, ROUTES
from src.pnm_features import FIELDS, describe


def test_separation_and_freeze():
    parts = split() | dict(held=held(), confirmation=confirmation())
    assert [len(g) for g in parts.values()] == [1, 210, 715, 40, 24]
    assert len(set().union(*parts.values())) == 990
    new = parts["held"] | parts["confirmation"]
    hashes = {r["hashes"]["dat"] for r in new.values()}
    assert len(hashes) == 64
    for p in Path("configs").glob("*.json"):
        if p.name not in ("pnm.json", "pnm-confirmation.json"):
            content = p.read_text(encoding="utf-8")
            assert not any(h in content for h in hashes), p
    model, cfg = bundle()
    assert model["patients"] == 715
    assert tuple(cfg["routes"]) == ROUTES


def test_features_and_prior_recoveries():
    p = np.arange(1, 74) * 360
    t = np.arange(75 * 250) / 250
    signal = np.exp(-(((t - np.rint(t)) / 0.025) ** 2))
    q = np.zeros(len(p), int)
    q[[6, 40]] = 2
    pos, x = describe(signal, 250, (p, q), p[[6]])
    np.testing.assert_equal(pos, p[[6]])
    assert x.shape == (1, len(FIELDS)) and np.isfinite(x).all()
    assert x[0, FIELDS.index("n_fit")] > 0.99
    with pytest.raises(ValueError):
        describe(signal, 250, (p[::-1], q), p)
    assert not len(describe(signal, 250, (p, q), np.empty(0, int))[0])


def test_grouped_and_single_record_scoring():
    x = np.zeros((200, len(FIELDS)), np.float32)
    for name, value in dict(
        pre=0.75,
        early=1,
        relative_before=1,
        relative_after=1,
        width=100,
        focus=0.98,
        slope=1,
        v_third=0.97,
        n_fit=0.97,
        short_post=0.2,
    ).items():
        x[:, FIELDS.index(name)] = value
    x[:55, FIELDS.index("v_support")] = 0.8
    x[1, FIELDS.index("early")] = 0.6
    z = np.tile([-4.0, 5.0, -4.0], (len(x), 1))
    owners = np.repeat(["a", "b"], 100)
    grouped = evidence(x, z, owners)
    assert grouped["route"][0] == ROUTES.index("repetitive")
    assert grouped["route"][100] == ROUTES.index("regular")
    for owner in ("a", "b"):
        ix = owners == owner
        one = evidence(x[ix], z[ix])
        for k, r in one.items():
            np.testing.assert_equal(r, grouped[k][ix])
    cfg = dict(routes=ROUTES, normal=[1] * len(ROUTES), reject=[1] * len(ROUTES))
    info = restrict(decide(x, z, cfg, owners))
    assert info["protected"][1] and not info["active"][1]
    assert info["restore"][0] and info["initial"][100] and not info["restore"][100]
    with pytest.raises(ValueError):
        evidence(x, z * np.nan)
    with pytest.raises(ValueError):
        decide(x, z, dict(cfg, reject=[np.inf] * len(ROUTES)))


def test_timeline_unchanged():
    p = np.arange(1, 8) * 360
    q = np.array([0, 2, 2, 1, 3, 4, 6])
    info = dict(active=np.array([True, True]), restore=np.array([True, False]))
    out, calls = apply((p, q), p[1:3], info)
    np.testing.assert_equal(out, p)
    np.testing.assert_equal(calls, [0, 0, 4, 1, 3, 4, 6])
    np.testing.assert_equal(q, [0, 2, 2, 1, 3, 4, 6])
    for peaks in (p[:2], p[1:3] + 1, p[1:3][::-1]):
        with pytest.raises(ValueError):
            apply((p, q), peaks, info)


def read(name):
    data = json.loads((REPORT / f"{name}.json").read_text())
    for path, h in data["sources"].items():
        assert digest(Path(path)) == h
    return data


def ledger(name):
    with (REPORT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("tag", ["pnm", "pnm-confirmation"])
def test_accounting(tag):
    result = read(tag + "-results")
    patients = ledger(tag + "-patients")
    rows = ledger(tag + "-changes")
    assert all(float(e["reject_margin"]) > 0 for e in rows)
    assert all(e["after"] == "X" or (e["route"] == "repetitive" and e["initial"] == "N") for e in rows)
    for role, g in result["groups"].items():
        events = [e for e in rows if e["sample"] == role]
        for ms in ("100", "150"):
            arms = g[ms]
            ref = "ref" + ms
            old, new = arms["previous"], arms["restored"]
            assert old["S"] == new["S"] and old["F"] == new["F"]
            assert old["F"]["support"] == 0
            assert new["removed"] == sum(e[ref] not in ("V", "Q", "outside") for e in events)
            assert new["lost"] == sum(e[ref] == "V" for e in events)
            assert new["gained_n"] == sum(e[ref] == "N" and e["after"] == "N" for e in events)
            assert new["new_n_fp"] == sum(
                e[ref] not in ("N", "Q", "outside") and e["after"] == "N" for e in events
            )
            assert new["V"] == arms["screened"]["V"] == arms["initial"]["V"]
            assert old["N"] == arms["screened"]["N"]
            table = {
                (r["patient"], r["arm"], r["class"]): tuple(
                    int(r[n]) for n in ("tp", "fp", "references")
                )
                for r in patients
                if r["sample"] == role and r["tolerance_ms"] == ms
            }
            assert len(table) == g["patients"] * len(ARMS) * 4
            for (patient, arm, c), (tp, fp, total) in table.items():
                if arm == "restored":
                    a, b, n = table[patient, "previous", c]
                    assert tp >= a and fp <= b and n == total, (patient, ms, c)
    if tag == "pnm":
        case = result["groups"]["target"]["100"]
        assert case["previous"]["false_positive"] == 1519
        assert case["restored"]["false_positive"] == 138 and case["restored"]["correct"] == 3
        assert case["restored"]["gained_n"] == 1085
        assert result["groups"]["held"]["100"]["initial"]["new_n_fp"] == 1


@pytest.mark.parametrize("tag", ["pnm", "pnm-confirmation"])
def test_replay(tag):
    records = read(tag + "-replay")["records"]
    changes = ledger(tag + "-changes")
    assert {
        e["patient"] for e in changes if e["sample"] in ("held", "confirmation") and e["initial"] == "N"
    } <= records.keys()
    for k, item in records.items():
        events = [e for e in changes if e["patient"] == k]
        for field, column in (("changed", None), ("restored", "after"), ("initial", "initial")):
            assert item[field] == sorted(
                int(e["peak_360hz"]) for e in events if column is None or e[column] == "N"
            )


def test_suppression_across_independent_patients():
    counts = read("pnm-sensitivity")["groups"]
    first = read("pnm-results")["groups"]["held"]
    second = read("pnm-confirmation-results")["groups"]["confirmation"]
    for ms in ("100", "150"):
        pooled = counts["pooled"][ms]
        assert pooled["patients"] == 64 and pooled["support"] == 1212
        assert pooled["before_tp"] == pooled["after_tp"] == 1113
        assert pooled["patients_losing_v"] == 0
        assert pooled["fewer_fp"] == sum(g[ms]["restored"]["helped"] for g in (first, second))
        assert pooled["before_fp"] - pooled["after_fp"] == sum(
            g[ms]["restored"]["removed"] for g in (first, second)
        )
        for g in (first, second):
            assert g[ms]["previous"]["N"] == g[ms]["restored"]["N"]
            assert g[ms]["restored"]["cm"] == g[ms]["screened"]["cm"]
    assert counts["pooled"]["100"]["without_largest"] == 20
