"""Cross-patient verification on an unchanged, protected beat grid."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest

from scripts.npr_cache import REPORT, digest, groups
from scripts.npr_reserve import independent
from scripts.npr_review import bundle
from src.npr import FIELDS, features, predict
from src.npr_features import extract, LOCAL
from src.npr_policy import ROUTES, decide, apply


def artifact(name):
    data = json.loads((REPORT / f"npr-{name}.json").read_text())
    for path, sha in data["sources"].items():
        assert digest(Path(path)) == sha, path
    return data


def ledger(name):
    with (REPORT / f"npr-{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_donors_and_external_split():
    parts = groups()
    test = independent()
    assert [len(g) for g in parts.values()] == [1, 274, 715]
    assert len(set().union(*parts.values(), test)) == 1030
    bank, models, limits = bundle()
    assert set(limits) == set(ROUTES)
    assert len(models) == 3
    for name, count in (("normal", 714), ("ventricular", 617)):
        row = bank[name]
        assert len(set(row["patients"])) == count
        assert set(row["patients"]) <= set(parts["training"])
        assert row["vectors"].shape == (count, 2, 67)


def test_one_vote_per_other_donor():
    vectors = np.zeros((4, 2, 67), np.float32)
    vectors[:, :, 0] = np.array([1, -0.8, 0.7, 0.5])[:, None]
    row = dict(vectors=vectors, patients=list("abcd"))
    d = np.zeros((1, 67))
    d[:, 0] = 1
    x = features(np.zeros((1, len(LOCAL))), d, "icentia-a", dict(ventricular=row, normal=row))
    np.testing.assert_allclose(x[0, -4:], [0.8, 0.5, 0.8, 0.5])
    row["patients"][-1] = "c"
    with pytest.raises(ValueError):
        features(np.zeros((1, len(LOCAL))), d, "a", dict(ventricular=row, normal=row))


def test_p_wave_proxy_and_protected_recoveries():
    t = np.arange(75 * 250) / 250
    p = np.arange(1, 74) * 360
    dt = t - np.rint(t)
    signal = np.exp(-((dt / 0.025) ** 2)) + 0.18 * np.exp(-(((dt + 0.16) / 0.03) ** 2))
    q = np.zeros(len(p), int)
    q[[6, 40]] = 2
    q[31] = 4
    pos, x, d, anchors = extract(signal, 250, (p, q), p[[6]], q)
    np.testing.assert_equal(pos, p[[6, 31]])
    assert len(d) == len(anchors) + 2
    assert (x[:, LOCAL.index("p_fit")] > 0.99).all()
    assert (x[:, LOCAL.index("p_visible")] == 1).all()
    with pytest.raises(ValueError):
        extract(signal, 250, (p[::-1], q), p, q)


def test_dispersion_protects_ambiguous_beats():
    x = np.zeros((2, len(FIELDS)))
    for n, val in dict(
        kind=4, clean_pre=0.65, clean_post=1, n_fit=0.98, p_fit=0.95, third_n=0.95
    ).items():
        x[:, FIELDS.index(n)] = val
    z = np.tile([4.0, 0.0, 4.0, -4.0], (3, 2, 1))
    z[:, 1, 2] = [-3, 4, 11]
    limits = dict.fromkeys(ROUTES, 0.0)
    info = decide(x, z, limits)
    np.testing.assert_equal(info["after"], [1, 4])
    p, q = np.arange(7), np.array([0, 4, 2, 3, 1, 4, 6])
    a, b = apply((p, q), p[[1, 5]], info)
    np.testing.assert_equal(a, p)
    np.testing.assert_equal(b, [0, 1, 2, 3, 1, 4, 6])
    assert q[1] == 4
    with pytest.raises(ValueError):
        apply((p, q), p[[2, 5]], info)
    with pytest.raises(ValueError):
        decide(x, z, dict(limits, early_s=np.nan))
    with pytest.raises(ValueError):
        decide(x, z * np.nan, limits)


def test_empty_and_batched_export():
    _, models, limits = bundle()
    x = np.zeros((3, len(FIELDS)))
    x[:, 0] = [2, 4, 2]
    z = predict(x, models)
    np.testing.assert_allclose(z[:, 1:2], predict(x[1:2], models))
    assert decide(x[:0], predict(x[:0], models), limits)["after"].size == 0


def test_replay():
    replay = artifact("replay")["records"]
    events = ledger("changes")
    assert "p03890" in replay and set(replay) & set(independent())
    for k, data in replay.items():
        changes = [r for r in events if r["patient"] == k]
        assert data["changed"] == [int(r["peak_360hz"]) for r in changes]
        assert data["labels"] == ["NSVFX".index(r["after"]) for r in changes]


@pytest.mark.parametrize("ms", ["100", "150"])
def test_accounting(ms):
    groups = artifact("results")["groups"]
    events = ledger("changes")
    patients = ledger("patients")
    for role, g in groups.items():
        rows = [e for e in events if e["sample"] == role and e["ref" + ms] not in ("Q", "outside")]
        m = g[ms]["verified"]
        assert m["lost"] == sum(e["ref" + ms] == "V" and e["before"] == "V" for e in rows) == 0
        assert m["removed"] == sum(e["before"] == "V" for e in rows)
        for label in "NS":
            gain = sum(e["after"] == label and e["ref" + ms] == label for e in rows)
            assert m["gained_" + label.lower()] == gain
            assert m["new_" + label.lower() + "_fp"] == sum(e["after"] == label for e in rows) - gain
        table = {
            (p["patient"], p["arm"], p["class"]): tuple(int(p[n]) for n in ("tp", "fp", "references"))
            for p in patients
            if p["sample"] == role and p["tolerance_ms"] == ms
        }
        assert len(table) == g["patients"] * 8
        for (patient, arm, c), (tp, fp, total) in table.items():
            if arm == "verified":
                a, b, n = table[patient, "previous", c]
                assert tp >= a and n == total
                assert fp <= b
                if c in "VF":
                    assert tp == a
    if ms == "100":
        case = groups["target"][ms]
        assert case["previous"]["false_positive"] == 138 and case["verified"]["false_positive"] == 18
        assert case["verified"]["correct"] == 3


def test_independent_coverage():
    sensitivity = artifact("sensitivity")["groups"]
    held = artifact("results")["groups"]["held"]
    for ms, row in sensitivity.items():
        assert row["patients"] == row["patients_with_tp"] == 40
        assert row["support"] == 245 and row["before_tp"] == row["after_tp"] == 215
        assert row["without_largest"] > 0 and row["patients_losing_v"] == 0
        assert row["x_to_n"]["patients"] == 6 and row["x_to_n"]["correct"] == 14
        assert row["x_to_s"]["correct"] == 0
        assert held[ms]["previous"]["S"] == held[ms]["verified"]["S"]
    assert held["100"]["verified"]["removed"] == 68
    assert held["full"]["x_to_n"] > max(held[k]["x_to_n"] for k in ("no_transfer", "no_atrial"))
