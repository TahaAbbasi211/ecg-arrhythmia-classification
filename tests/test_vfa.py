import numpy as np
import pytest
from src.vf_adapt import learn, nearest, evidence, infer, variants

RULE = (0.1, 0.4, 0.3)


def test_weight_each_patient_equally_in_each_class():
    x = np.arange(4.0)[:, None]
    y = np.array([2, 2, 3, 3])
    patients = np.arange(4)
    j = [0, 0, 0, 1, 2, 3]
    assert learn(x, y, patients) == learn(x[j], y[j], patients[j])
    with pytest.raises(ValueError):
        learn(x, y * 0, patients)


def test_leave_self_out_with_duplicates():
    z = np.array([[0.0], [0.0], [1.0], [5.0]])
    dist = nearest(z, np.array([True, True, True, False]), 2)
    np.testing.assert_allclose(dist, [0.5, 0.5, 1, 4.5])
    with pytest.raises(ValueError):
        nearest(z, np.ones(4, bool), 4)


def test_local_support_resets_and_never_uses_labels():
    x = np.zeros((13, 32))
    x[6:] = 1
    labels = np.array([2] * 6 + [3] * 6 + [2])
    vf = np.eye(5)[labels]
    vf[-1, 2:4] = [0.8, 0.2]
    neural = np.r_[np.zeros(6), np.ones(7)]
    model = learn(x[:12], labels[:12], np.arange(12))
    stats = evidence(x, labels, labels, vf, neural, model)
    assert stats["ready"] and stats["local"][-1] == 1
    assert variants(labels, labels, labels, vf, neural, stats, 360, RULE)["adapt"][-1] == 3
    assert variants(labels, labels, labels, vf, neural, stats, 128, RULE)["adapt"][-1] == 2
    sparse = evidence(x[1:], labels[1:], labels[1:], vf[1:], neural[1:], model)
    assert not sparse["ready"] and not sparse["local"].any()
    assert (
        variants(labels[1:], labels[1:], labels[1:], vf[1:], neural[1:], sparse, 360, RULE)["adapt"][-1]
        == 2
    )


def test_protected_predictions_and_invalid_scores():
    labels = np.array([0, 1, 4] + [2] * 6 + [3] * 6)
    vf = np.eye(5)[labels]
    cfg = dict(k=5, rule=RULE)
    model = dict(metric=np.ones(32), centers=np.zeros((2, 32)))
    args = (np.zeros((15, 200)), np.zeros((15, 114)), vf, labels, labels, labels)
    result, ids, stats = infer(*args, (labels[3:] - 2).astype(float), 360, (cfg, model))
    assert stats["ready"] and len(ids) == 12
    for p in result.values():
        np.testing.assert_array_equal(p[:3], labels[:3])
    with pytest.raises(ValueError):
        infer(*args, np.full(12, np.nan), 360, (cfg, model))


def test_exploratory_routing_requires_opposing_evidence():
    from src.vf_adapt import arbitrate

    base = np.array([0, 1, 2, 2, 3, 3, 4])
    hybrid = np.array([0, 1, 3, 3, 2, 2, 4])
    ids = np.arange(2, 6)
    stats = dict(local=np.array([-0.31, 0.4, 0.31, -0.5]), ready=True)
    route, out = arbitrate(base, hybrid, ids, stats, 360, 0.3)
    np.testing.assert_array_equal(route, hybrid)
    np.testing.assert_array_equal(out, [0, 1, 2, 3, 3, 2, 4])
    for result in arbitrate(base, hybrid, ids, stats, 128, 0.3):
        np.testing.assert_array_equal(result, base)


def test_replay_archives_and_lower_rate_fallback():
    import json
    from scripts.vfa_report import summarize
    from scripts.vft_report import NAMES
    from src.research import REPORT

    cfg = json.loads((REPORT / "vfa-frozen.json").read_text())
    summary = json.loads((REPORT / "vfa-summary.json").read_text())
    for db in NAMES:
        row = summarize(db, cfg)
        assert row["ready"] <= row["blocks"]
        for name, result in row["models"].items():
            assert summary[db]["models"][name]["delta"] == result["delta"]
            if db in {"svdb", "ltdb", "ltafdb"} and name != "all_rates":
                assert not result["switches"].any()
