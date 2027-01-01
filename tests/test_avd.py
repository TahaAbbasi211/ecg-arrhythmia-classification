"""Audit stage-level accounting, patient isolation, gap proposals and signal replay."""

from collections import Counter
import csv
from pathlib import Path
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scripts.avd_review import FIELDS, models, preserve, verify
from scripts.avd_cache import REPORT, targets, development, digest, read
from scripts.avd_reserve import held
from scripts.avd_confirm_data import confirmation
from scripts.avd_train import export
from scripts.avd_calibrate import inputs
from src.avd import logits
from src.avd_features import candidates
from src.avd_guard import apply, decisions, ROUTES


def test_separation_and_freeze():
    training = set(development())
    target = set(targets())
    first = held()
    second = confirmation()
    assert len(training) == 715 and len(target) == 60
    assert len(first) == 48 and len(second) == 32
    assert len(training | target | set(first) | set(second)) == 855
    hashes = {r["hashes"]["dat"] for r in (first | second).values()}
    assert len(hashes) == 80
    for p in Path("configs").glob("*.json"):
        if p.name not in ("avd.json", "avd-confirmation.json"):
            content = p.read_text(encoding="utf-8")
            assert not any(h in content for h in hashes), p
    cfg = read("avd-frozen")
    assert cfg["sources"] == inputs()
    assert cfg["full"] == cfg["leave_one_out"] == cfg["omit_targets"]
    assert cfg["full"]["unsafe"] == 0


def test_tree_export_matches_sklearn():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(250, len(FIELDS))).astype(np.float32)
    with threadpool_limits(1):
        clf = HistGradientBoostingClassifier(max_iter=7, max_leaf_nodes=6, random_state=42).fit(
            x, x[:, 0] > x[:, 1]
        )
        tree = export(clf)
        np.testing.assert_allclose(logits(x, tree), clf.decision_function(x), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        logits(x[:, :-1], tree)


def test_expand_and_reject():
    p = np.arange(1, 8) * 360
    q = np.array([0, 2, 1, 4, 6, 3, 2])
    peaks = np.r_[p[[1, 3, 4]], 540]
    types = np.array([2, 4, 6, 5])
    active = np.ones(4, bool)
    grid = apply((p, q), peaks, types, active)
    np.testing.assert_equal(grid[0], np.insert(p, 1, 540))
    np.testing.assert_equal(grid[1], [0, 2, 4, 1, 2, 2, 3, 2])
    np.testing.assert_equal(q, [0, 2, 1, 4, 6, 3, 2])
    for invalid in (360, 468, 10, 4000):
        with pytest.raises(ValueError):
            apply((p, q), np.r_[peaks[:3], invalid], types, active)
    with pytest.raises(ValueError):
        apply((p, q), peaks, np.array([1, 4, 6, 5]), active)


def test_signal_gap_and_gain():
    t = np.arange(65 * 250) / 250
    p = np.arange(1, 64) * 360
    x = np.exp(-(((t - np.rint(t)) / 0.024) ** 2))
    original = np.delete(p, 20)
    pred = np.zeros(len(original), int)
    for gain in (1.0, -2.0, 0.1):
        pos, typ, features = candidates(x * gain, 250, original, pred)
        assert np.min(np.abs(pos[typ == 5] - p[20])) < 36
        assert np.min(abs(pos[typ == 5, None] - original)) > 108
        assert features.shape == (len(pos), len(FIELDS))
        assert np.isfinite(features).all()
    for signal in (x * 0, x * np.nan):
        assert len(candidates(signal, 250, original, pred)[0]) == 0
    with pytest.raises(ValueError):
        candidates(x, 250, original[::-1], pred)


def test_protected_beat_and_immutable_labels():
    x = np.zeros((2, len(FIELDS)))
    for n, v in dict(
        type=2, width=104, pre_rel=0.7, post_rel=1.3, cycle=2, v_fit=0.86, advantage=0.35
    ).items():
        x[:, FIELDS.index(n)] = v
    x[1, FIELDS.index("width")] = 52
    np.testing.assert_equal(preserve(x), [True, False])
    p = np.arange(1, 6) * 360
    q = np.array([0, 2, 2, 1, 3])
    grid, info = verify((p, q), p[1:3], q[1:3], x, models(), np.full(2, -10.0))
    np.testing.assert_equal(grid[1], [0, 2, 4, 1, 3])
    np.testing.assert_equal(info["protected"], [True, False])
    with pytest.raises(ValueError):
        decisions(x, np.zeros(2), [np.nan] * len(ROUTES))
    with pytest.raises(ValueError):
        verify((p, q), p[1:3], np.array([2, 4]), x, models())


def ledger(role, name):
    prefix = "avd-confirmation" if role == "confirmation" else "avd"
    with (REPORT / f"{prefix}-{name}.csv").open() as stream:
        return [r for r in csv.DictReader(stream) if r["sample"] == role]


@pytest.mark.parametrize("role", ["training", "target", "held", "confirmation"])
def test_accounting(role):
    result = read("avd-confirmation-results" if role == "confirmation" else "avd-results")
    for path, h in result["sources"].items():
        assert digest(Path(path)) == h
    g = result["groups"][role]
    changes = ledger(role, "changes")
    patients = ledger(role, "patients")
    missed = ledger(role, "misses")
    assert len(changes) == g["changes"] + g["protected"]
    assert len(patients) == g["patients"] * 5 * 4 * 2
    assert all(float(r["margin"]) > 0 for r in changes)
    assert all((r["before"] == r["after"] == "V") == bool(int(r["protected"])) for r in changes)
    for ms, t in (("100", "36"), ("150", "54")):
        old = g[t]["previous"]
        new = g[t]["expanded"]
        assert old["F"]["support"] == new["F"]["support"] == 0
        assert old["S"] == new["S"]
        for name in ("initial", "screened", "verified", "expanded"):
            current = g[t][name]
            assert current["correct"] - old["correct"] == current["recovered"] - current["lost"]
            assert current["false_positive"] == current["V"]["predicted"] - current["correct"]
        table = {
            (r["patient"], r["class"], r["arm"]): (int(r["tp"]), int(r["fp"]))
            for r in patients
            if r["tolerance_ms"] == ms
        }
        for (k, c, arm), (tp, fp) in table.items():
            if arm != "expanded":
                continue
            prior = table[k, c, "previous"]
            assert tp >= prior[0] and fp <= prior[1], (k, c)
        y = "ref" + ms
        assert new["lost"] == sum(r["after"] == "X" and r[y] == "V" for r in changes)
        assert new["recovered"] == sum(
            r["after"] == "V" and r["before"] != "V" and r[y] == "V" for r in changes
        )
        if role != "training":
            errors = [r for r in missed if r["tolerance_ms"] == ms]
            assert old["V"]["support"] - old["correct"] == sum(e["previous"] != "V" for e in errors)
            assert new["V"]["support"] - new["correct"] == sum(e["final"] != "V" for e in errors)
    if role == "held":
        assert g["36"]["initial"]["lost"] == 1 and g["36"]["expanded"]["lost"] == 0


def test_target_breakdown():
    miss = [e for e in ledger("target", "misses") if e["tolerance_ms"] == "100" and e["previous"] != "S"]
    assert Counter(e["previous"] for e in miss) == dict(N=56, X=34, REVIEW=8, MISSED=29)
    assert Counter(e["previous"] for e in miss if e["final"] == "V") == dict(
        N=3, X=1, REVIEW=2, MISSED=4
    )
    assert sum(int(e["candidate"]) for e in miss if e["previous"] == "MISSED") == 16


def test_confirmation_outcomes():
    group = read("avd-confirmation-results")["groups"]["confirmation"]
    for tol, fp in (("36", 491), ("54", 462)):
        base, final = group[tol]["previous"], group[tol]["expanded"]
        assert base["V"]["support"] == 312
        assert (base["correct"], base["false_positive"]) == (254, fp)
        assert (final["correct"], final["false_positive"]) == (257, fp - 3)
        assert (final["recovered"], final["lost"], final["helped"], final["fewer_fp"]) == (3, 0, 1, 3)
        assert base["N"] == final["N"]
    rows = ledger("confirmation", "changes")
    assert Counter((r["patient"], r["route"]) for r in rows if r["after"] == "V") == {
        ("p04558", "gap"): 3
    }


def test_replay():
    result = read("avd-replay")
    for path, h in result["sources"].items():
        assert digest(Path(path)) == h
    rows = ledger("held", "changes") + ledger("target", "changes")
    confirmed = ledger("confirmation", "changes")
    assert {e["patient"] for e in confirmed} <= result["records"].keys()
    rows.extend(confirmed)
    recovered = {e["patient"] for e in rows if e["after"] == "V" and e["before"] != "V"}
    assert recovered <= result["records"].keys()
    for k, r in result["records"].items():
        assert r["protected"] == sorted(
            int(e["peak_360hz"]) for e in rows if e["patient"] == k and int(e["protected"])
        )
        assert r["changes"] == sorted(
            int(e["peak_360hz"]) for e in rows if e["patient"] == k and not int(e["protected"])
        )
        assert r["final"] - r["previous"] == sum(
            e["patient"] == k and e["before"] == "MISSED" for e in rows
        )
