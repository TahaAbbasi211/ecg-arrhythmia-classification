import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.encoder_export import predict
from scripts.encoder_external import FILE
from scripts.encoder_lopo import groups, inner_split, mine, protocol, MODES
from scripts.encoder_report import report, selections
from scripts.pv_review import ENCODER_FIELDS, graph_audit
from scripts.verify_assets import digest
from src.ecg_encoder import encode, patches
from src.encoder_features import COLUMNS, DIM
from src.encoder_rank import calibrate, rank, revise


def test_masked_encoder_views_and_source_population():
    model = read("encoder-ssl")
    assert len(model["records"]) == 22 and model["beats"] == 51339
    for p, sha in model["sources"].items():
        assert digest(Path(p)) == sha
    held = {int(k) for rows in groups().values() for d, k in rows if d == "mitdb"}
    assert not held.intersection(model["records"]) and 202 not in held
    z = np.random.default_rng(42).normal(size=(800, 2))
    t = np.array([5, 160, 511, 760])
    w = patches(z, t)
    assert w.shape == (4, 2, 2, 96)
    h = encode(w, model)
    assert h.shape == (4, 2, 2, 32)
    np.testing.assert_allclose(encode(patches(z * 3 + 5, t), model), h, atol=2e-6)
    with pytest.raises(ValueError):
        patches(z, t[::-1])
    w[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        encode(w, model)


def test_all_repeats_are_excluded_from_inner_training_and_calibration():
    cfg = read("encoder-folds")
    assert cfg["protocol"] == protocol()
    people = groups()
    assert len(people) == 397 and len(cfg["folds"]) == 155
    rows = [r for items in people.values() for r in items]
    assert len(set(rows)) == len(rows) == 1144
    assert len([p for p in people if p.startswith("ltstdb-")]) == 80
    for name in cfg["folds"]:
        seen = []
        for train, val in inner_split(cfg["folds"], name):
            assert name not in train and name not in val
            assert not set(train).intersection(val)
            seen.extend(val)
        assert sorted(seen) == sorted(set(cfg["folds"]) - {name})


def test_mining_and_calibration():
    x = np.zeros((5, len(COLUMNS) + DIM))
    x[0, -1] = 2
    x[3, -1] = 2
    y = np.array([1, 0, 2, 2, 0])
    assert mine(x, y).tolist() == [False, False, False, True, False]
    x[1, COLUMNS.index("s_ssl_nearest")] = -1
    assert mine(x[1:], y[1:]).tolist() == [True, False, False, False]
    scores = np.array([0.5, 0.4, 0.8, 0.9, 0.95, 0.6, 0.7, 0.7])
    strata = np.ones(8, int)
    np.testing.assert_allclose(
        calibrate(scores, np.array([1, 1, 1, 2, 0, 2, 5, 3]), strata), [1, 0.975, 1, 1]
    )
    assert (calibrate(scores, np.ones(8, int), strata) == 1).all()


def test_shared_patient_budget_and_stable_ties():
    score = np.array([0.9, 0.2, 0.9, 0.7, 0.4, 0.3])
    assert rank(score, 2).tolist() == [0, 2]
    choices = selections({k: (score, score - 0.9) for k in MODES}, [1, 5, 10])
    assert not choices["full"].any()
    assert sum(choices["full_5"]) == 5
    assert sum(choices["full_10"]) == 6
    with pytest.raises(ValueError):
        rank(np.array([np.nan]), 1)


def test_retained_v_only_and_portable_export():
    b = np.array([0, 2, 2, 3, 1])
    keep = np.ones_like(b, bool)
    idx = np.array([1, 2])
    mask = np.array([False, True])
    assert revise(b, keep, idx, mask).tolist() == [0, 2, 1, 3, 1]
    assert (b[idx] == 2).all()
    keep[2] = False
    with pytest.raises(ValueError):
        revise(b, keep, idx, mask)
    with pytest.raises(ValueError):
        revise(b, keep, np.array([0, 1]), mask)
    for p, sha in read("encoder-review-sources").items():
        assert digest(Path(p)) == sha
    models = read("encoder-review")["models"]
    x = np.zeros((2, len(COLUMNS) + DIM))
    score, margin = predict(x, models)
    assert np.isfinite(score).all() and (margin <= 0).all()
    rows = [(110, "V", "EXCLUDED"), (300, "N", "N"), (500, "V", "S"), (710, "V", "V")]
    out = list(graph_audit(None, 128, rows, heads=models))
    assert [r[-1] for r in out] == ["EXCLUDED", "N", "S", "V"]
    assert all(not any(r[-len(ENCODER_FIELDS) : -1]) for r in out)


def test_archived_patient_scores_and_controls():
    data = read("encoder-summary")
    for p, sha in data["sources"].items():
        assert digest(Path(p)) == sha
    results = report(read("encoder-records"), [1, 5, 10, 15])
    for name, group in results.items():
        for t, r in group.items():
            stored = data["groups"][name][t]
            assert r["full"]["moves"].tolist() == stored["full"]["moves"]
            assert r["full"]["wrong"] == r["full"]["regressions"] == r["full"]["window_regressions"] == 0
            assert r["full"]["V"]["recall"] == r["before"]["V"]["recall"]
            assert r["full"]["N"] == r["before"]["N"] and r["full"]["F"] == r["before"]["F"]
            for budget, q in r["queues"]["full"].items():
                assert q["hits"] == stored["queues"]["full"][budget]["hits"]
                assert q["reviewed"] <= int(budget) * r["with_candidates"]
    total = results["all_windows"]["36"]
    assert total["full"]["correct"] == 0 and total["score75"]["lost_v"] == 4
    assert total["queues"]["full"]["10"]["hits"] == 295
    assert results["target"]["36"]["full"]["s_as_v"] == 64


def test_separate_replication_and_retrospective_proposals():
    checks = read("encoder-check")
    for p, sha in checks["sources"].items():
        assert digest(Path(p)) == sha
    manifest = json.loads(FILE.read_text())
    assert len(manifest) == 18 and set(manifest) == set(checks["external"])
    patients = groups()
    for name, r in checks["external"].items():
        if name.startswith("ltafdb-"):
            assert manifest[name]["hour"] >= 1 and r["excluded"] in patients
        else:
            assert r["excluded"] not in patients
    for t in ("36", "54"):
        external = checks["summary"][t]
        assert external["automatic"]["correct"] == external["automatic"]["wrong"] == 0
        assert external["proposal"]["correct"] == 2
        assert external["proposal"]["wrong"] == external["proposal"]["regressions"] == 0
        moves = np.sum(
            [r[t]["proposal"] for person in checks["exploratory"].values() for r in person.values()],
            axis=0,
        )
        assert moves.tolist() == [0, 7, 0, 0, 0, 0]
        assert checks["exploratory"]["svdb-852"]["svdb-852"][t]["proposal"][1] == 4
