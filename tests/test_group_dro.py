import numpy as np
import pytest
from scripts.dro_report import audit, comparator, external, folds, read
from src.dro_policy import decisions, neighbors, supported, morphology, NAMES


def test_patient_group_normalization_and_adversary():
    pytest.importorskip("torch")
    from src.group_dro import groups, adversary, MASS

    y = np.array([0, 1, 2, 3, 3, 3, 3, 4])
    ids = np.array([1, 1, 1, 1, 2, 2, 2, 1])
    g, classes, base, n = groups(y, ids)
    before = adversary(base, classes, np.zeros(len(base)))
    logits = np.zeros(len(base))
    logits[g[3]] = 1
    after = adversary(base, classes, logits)
    assert after[g[3]] > before[g[3]] and after[g[4]] < before[g[4]]
    np.testing.assert_allclose(np.bincount(y, weights=after[g] / n[g]), MASS)
    with pytest.raises(ValueError):
        groups(y[:-1], ids[:-1])


def test_clustered_optimization_roundtrip_and_missing_classes():
    torch = pytest.importorskip("torch")
    from src.group_dro import train, restore, predict

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 278)).astype(np.float32)
        y = np.tile([0, 1, 2, 3, 5], 20)
        p = np.repeat(np.arange(5), 20)
        state = train(x, y, p, epochs=1)
        assert sum(state["sizes"]) == 20 and state["centers"].shape == (8, 128)
        prob = predict(restore(state), state, x)
        assert np.all((prob >= 0) & (prob <= 1))
        with pytest.raises(ValueError):
            train(x, np.zeros_like(y), p, epochs=1)
    finally:
        torch.set_num_threads(threads)


def test_support_keeps_protected_labels_and_rejects_bad_scores():
    rule = read("dro-frozen")["rule"]
    p = np.array([0, 0, 0, 0, 1, 2, 3, 4, 6])
    one = np.ones(len(p))
    valid = one.astype(bool)
    valid[0] = False
    scores = {name: one.copy() for name in NAMES}
    scores["exclude"][1] = 0

    def run(fs):
        return decisions(p, valid, one, one, scores, rule, fs)

    masks, worst = run(250)
    assert np.flatnonzero(masks["robust"]).tolist() == [2, 3]
    assert not any(v.any() for v in run(128)[0].values())
    features = np.zeros((len(p), 278))
    checks = supported(p, features, worst, masks)
    checks.update(morphology(p, features, valid, worst, masks))
    for mask in (*checks.values(), *masks.values()):
        assert not p[mask].any() and not mask[0] and mask.sum() <= 3
    scores["full"][2] = np.nan
    with pytest.raises(ValueError):
        run(360)


def test_two_lead_neighbor_requires_one_shared_template():
    p = np.array([0, 0, 3, 3])
    x = np.zeros((4, 278))
    x[0, [150, 214]] = 1
    x[1, [151, 215]] = 1
    x[2, [150, 215]] = 1
    x[3, [151, 214]] = 1
    valid = np.ones(4, bool)
    score = np.array([1.0, 0.0, 0.0, 0.0])
    q = score > 0
    assert not neighbors(p, x, valid, score, q).any()
    x[2] = x[0]
    assert neighbors(p, x, valid, score, q)[0]
    x[1] = x[0]
    assert not neighbors(p, x, valid, score, q).any()


def test_training_population_and_archived_development():
    patients = folds()
    units, cm = comparator("development", None)
    assert patients == set(units)
    for name, key in (("dro-development", "robust"), ("dro-followup-development", "dual_support")):
        data = read(name)
        assert units == data["keys"]
        np.testing.assert_array_equal(cm, data["reference_cm"])
        stats = audit(data, key)
        if key == "dual_support":
            assert stats["confirmed"]["lost_N"] == 0 and stats["confirmed"]["gain"] == 6
            assert stats[key]["lost_N"] == 3
        subset = data["without_208"]
        keep = np.array(units) != "mitdb-208"
        np.testing.assert_array_equal(cm[keep], subset["reference_cm"])
        audit(subset, key)


@pytest.mark.parametrize("db", ["edb", "ltstdb", "mitdb"])
def test_full_event_audit_and_concentration(db):
    result = external(db)
    for arm, values in result.items():
        assert values["confirmed"]["lost_N"] == 0 and values["confirmed"]["gain"] == int(db == "mitdb")
        assert values["dual_support"]["lost_N"] == 0
        assert values["dual_support"]["gain"] == (3 if db == "mitdb" else 0)
        assert values["dual_support"]["other"] == 0
        assert (
            values["robust"]["lost_N"]
            == {"edb": 10, "ltstdb": 0 if arm == "enriched" else 2, "mitdb": 0}[db]
        )
