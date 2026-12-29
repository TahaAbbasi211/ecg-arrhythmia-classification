"""Cross-patient prototype integrity and frozen paired S/V audit."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.verify_assets import digest
from scripts.rbf_train import protocol
from scripts.rbf_review import audit, decide_record
from scripts.rbf_external import group, manifest
from scripts.rbf_report import report
from src.rbf import features, learn, distances, evidence, evaluate


def test_independent_features_and_distinct_donors():
    x = np.zeros((12, 65))
    y = np.tile(np.arange(3), 4)
    u = np.repeat(["a", "b", "c", "d"], 3)
    x[:, 0] = np.repeat([0.0, 1.0, 2.0, 3.0], 3)
    model = learn(x, y, u)
    original = features(x)
    x[:, 6:12] = 1
    x[:, 29:38] = 2
    x[:, 63:] = 1
    np.testing.assert_array_equal(features(x), original)
    test = x[:1]
    d = distances(test, np.array(["a"]), model)
    for bank in model["banks"]:
        bank["a"] = np.ones((3, 21)) * 10
        bank["b"] = np.repeat(bank["b"], 3, axis=0)
    np.testing.assert_allclose(distances(test, np.array(["a"]), model), d)
    with pytest.raises(ValueError):
        learn(x[:-3], y[:-3], u[:-3])


def signals(n):
    v = np.zeros((n, 8))
    v[:, 6:] = [80, 15]
    x = np.zeros((n, 65))
    x[:, :3] = [0.62, 1.3, 1.92]
    prob = np.tile([0.03, 0.12, 0.8, 0.01, 0.01, 0.03], (n, 1))
    return dict(
        prob=prob,
        previous=prob,
        shifted=prob.copy(),
        v=v,
        x=x,
        bank=np.ones((n, 12)),
        support=np.full(n, 0.7),
        mixture=np.full(n, 0.6),
        keep=np.ones(n, bool),
        prior=np.full(n, 2),
        idx=np.arange(n),
    )


def test_cost_and_prototype_vetoes():
    a = signals(4)
    d = np.full((4, 3), 0.6)
    d[1, 1] = 1.4
    a["support"][2] = 0
    a["bank"][3, 7] = 0
    cfg = read("rbf-frozen")
    s = evidence(a, d, cfg)
    assert s["eligible"].tolist() == [True, True, True, False]
    assert s["verified"].tolist() == [True, False, True, False]
    assert s["benefit"][0] > cfg["floor"] + s["penalty"][0]
    assert s["benefit"][2] < 0
    assert s["penalty"][2] > s["penalty"][0]
    p = s["probabilities"]
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p[:, [0, 3, 4, 5]], a["prob"][:, [0, 3, 4, 5]])
    d[0, 1] = np.nan
    with pytest.raises(ValueError):
        evidence(a, d, cfg)


def test_no_query_label_or_identifier_override():
    cfg = read("rbf-frozen")
    a = signals(3)
    a["p"] = np.arange(3)
    a["y"] = np.zeros(3)
    before = list(decide_record(a, "svdb-852", cfg))
    a["y"][:] = 1
    a["conflict"] = np.ones(3, bool)
    assert list(decide_record(a, "other-unseen", cfg)) == before
    assert all(len(r) == 20 for r in before)
    assert evaluate(signals(0), "other-unseen", cfg)[0]["full"].size == 0
    a["prior"][0] = 1
    with pytest.raises(ValueError):
        evaluate(a, "other-unseen", cfg)


def test_patient_and_window_separation():
    cfg = read("rbf-frozen")
    split = protocol()
    assert cfg["protocol"] == split
    for bank in cfg["donors"]["banks"]:
        assert set(bank) <= set(split["fit"])
    assert group(("sddb", "31")) == "sddb-31"
    for role in ("fit", "calibration", "risk"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[role][0]))
    first, more = [
        json.loads(Path("configs/" + name + ".json").read_text())
        for name in ("mlf-sddb", "mlf-more-sddb")
    ]
    assert set(first) == set(manifest())
    for k, r in manifest().items():
        assert r["start"] not in {v["start"] for v in first[k]["blocks"].values()}
        assert str(r["start"]) not in more.get(k, {})


def test_paired_results_and_no_class_loss():
    saved = read("rbf-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("rbf-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for rows in groups.values():
        for r in rows.values():
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
            assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
    for t in ("36", "54"):
        assert groups["target"][t]["full"]["s_as_v"] == 33
        assert groups["target"][t]["no_repeat"]["s_as_v"] == 36


def test_archived_conflicts_match_original_audit():
    rows = read("rbf-summary")["decisions"]["svdb/852"]
    cases = [r for r in rows if r["route"] == 2]
    assert [r["peak"] for r in cases] == [r["peak_360hz"] for r in read("lsb-852")["records"]]
    for r in cases:
        assert r["benefit"] > r["limit"] and r["verified"] and r["reference"] == 1


def test_agreement_rule_is_separate_and_preserves_original_calls():
    from src.rbf_followup import followup

    cfg = read("rbf-frozen")
    a = signals(3)
    a["x"][:, 1] = 1.2
    a["bank"][:] = 0
    a["v"][:, 6:] = [15, 30]
    a["mixture"][:] = 0.9
    a["prob"] = np.tile([0.01, 0.98, 0.01, 0, 0, 0], (3, 1))
    a["shifted"] = a["prob"].copy()
    a["previous"] = a["prob"].copy()
    a["previous"][1] = [0, 0.6, 0.4, 0, 0, 0]
    a["x"][2, 1] = 1.5
    from src.rbf import features

    target = features(a["x"][:1])[0]
    cfg["donors"] = dict(
        center=target,
        scale=np.ones(21),
        banks=[{str(i): np.full((1, 21), value) for i in range(4)} for value in (1.0, 0.1, 0.5)],
    )
    primary, calls, s = followup(a, "unseen-patient", cfg)
    assert primary.tolist() == [2, 2, 2] and calls.tolist() == [1, 2, 2]
    assert s["extra"].tolist() == [True, False, False]
    assert s["route"][0] == 4


def test_followup_replays_all_groups():
    from scripts.rbf_single import items
    from scripts.rbf_followup import aggregate

    out = read("rbf-followup")
    original = read("rbf-summary")["groups"]
    for path, sha in out["sources"].items():
        assert digest(Path(path)) == sha
    assert len(items()) == 10
    for k, tables in out["groups"].items():
        for t, r in tables.items():
            if k in original:
                assert r["primary"]["moves"] == original[k][t]["full"]["moves"]
            primary, new = r["primary"], r["extended"]
            assert new["correct"] >= primary["correct"]
            assert new["lost_v"] == new["wrong"] == new["regressions"] == 0
            assert new["V"]["recall"] == primary["V"]["recall"]
            for name in ("N", "F"):
                assert new[name] == primary[name]
    assert out["extras"]["mghdb/mgh237"]["reference"] == [1, 1]
    for t, stats in out["groups"]["single_control"].items():
        rows = {("stdb", k): row for k, row in out["controls"].items()}
        assert json.loads(json.dumps(aggregate(rows, items(), t), default=lambda v: v.tolist())) == stats
