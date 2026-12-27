"""Check graph separation, sequential evidence, budgets and paired outcomes."""

import numpy as np
import pytest
from scripts.dro_report import read
from scripts.gr_report import frozen, report, load_patient
from src.graph_review import build, adapt, diffuse, transition, sequence, review, CAP
from src.research import REPORT


def example():
    base = np.array([0, 2, 1, 3, 6, 0])
    w = np.eye(32)[: len(base)].copy()
    w[1] = w[0]
    seeds = dict(
        ids=np.array([0]), base=base[:1], teacher=[0.95], evidence=[0.9], disagreement=[0.4], shift=[0.7]
    )
    return build(base, w, seeds)


def test_adaptation_depends_on_this_patient_and_handles_constant_beats():
    w = np.zeros((20, 32))
    w[:, 0] = 1
    a = adapt(w)
    w[5:, 0] = 0
    b = adapt(w)
    assert a.shape == b.shape == (20, 64)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert not np.allclose(a[0], b[0])
    graph = example()
    assert not np.isin(graph["base"], [1, 3]).any()
    edges, weights = transition(graph)
    assert (weights.sum(1) <= 1.00001).all()
    assert not (edges == np.arange(len(edges))[:, None]).any()


def test_clamped_multihop_and_negative_evidence():
    # A two-edge path and a disconnected node.
    e = np.array([[1], [0], [1], [2]])
    w = np.array([[1.0], [1.0], [1.0], [0.0]])
    assert diffuse(e, w, [(0, 3)], 1)[2, 0] == 0
    z = diffuse(e, w, [(0, 3)])
    assert z[0, 0] == 1 and z[2, 0] == pytest.approx(0.92**2)
    assert not z[3].any()
    assert not diffuse(e, w, [(0, 4)]).any()
    n = diffuse(e, w, [(0, 3), (1, 0)])
    assert n[2, 1] > 0 and n[2, 0] == 0


def test_new_node_needs_its_own_answer_and_ineligible_labels_are_rejected():
    cfg = read("gr-frozen")
    g = example()
    peaks = np.arange(6) * 240
    assert review(g, cfg, "graph", peaks, []) == (set(), 0)
    assert review(g, cfg, "graph", peaks, [(0, "N")]) == (set(), None)
    assert review(g, cfg, "graph", peaks, [(0, "F")]) == ({0}, 1)
    assert review(g, cfg, "graph", peaks, [(0, "F"), (240, "V")]) == ({0}, None)
    assert review(g, cfg, "no_graph", peaks, [(0, "F")]) == ({0}, None)
    for answers in ([(240, "F")], [(0, "F"), (0, "F")], [(0, "FF")]):
        with pytest.raises(ValueError):
            review(g, cfg, "graph", peaks, answers)


def test_bayesian_stopping_changes_eligibility():
    g = example()
    cfg = dict(read("gr-frozen"), rates=[0.001] * 4)
    assert next(sequence(g, cfg), None) is None
    assert next(sequence(g, cfg, "no_stop")) == 0
    g["edges"][0, 0] = -1
    with pytest.raises(ValueError):
        transition(g)


def test_answers_are_separate_from_graph_and_no_prefix_leakage():
    r = read("dc-svdb")["records"]["873"]
    with np.load(REPORT / "gr-svdb.npz") as archive:
        g, y = load_patient(archive, "873", r)
    assert "answers" not in g
    cfg = read("gr-frozen")
    a = sequence(g, cfg)
    b = sequence(g, cfg)
    i = next(a)
    assert next(b) == i
    answer = int(y[i])
    y[:] = 3
    assert a.send(answer) == b.send(answer)


@pytest.mark.parametrize(
    "db,primary,coverage,cost",
    [
        ("svdb", 10, 9, 253),
        ("mitdb", 11, 10, 75),
        ("ltdb", 11, 9, 29),
        ("ltafdb", 0, 0, 50),
        ("nsrdb_trim", 3, 3, 9),
        ("slpdb", 0, 2, 5),
    ],
)
def test_review_graph_replay(db, primary, coverage, cost):
    r = report(db, *frozen())
    assert r == read("gr-summary")[db]
    q = r["perfect_confirmation"]
    assert q["graph"]["correct"] == primary
    assert q["coverage"]["correct"] == coverage
    assert q["coverage"]["selected"] == cost
    assert max(map(len, q["coverage"]["hits"].values()), default=0) <= 5
    for m in q.values():
        assert m["protected"] and m["precision_preserved"] and m["added_fp"] == 0
        assert sum(m["by_request"]) == m["correct"]
        assert sum(m["budgets"]) == r["patients"] and len(m["budgets"]) == CAP + 1
        assert m["from_class"][1] == m["from_class"][3] == 0
    if db == "svdb":
        assert q["graph"]["outside_largest"] == 3
        assert q["coverage"]["outside_largest"] == 4
        assert q["coverage"]["paired"]["extended"]["saved"] == 86
