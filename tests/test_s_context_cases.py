"""Reproduce the N-to-S case audit and exercise priority comparisons."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts import s_context_cases as cases
from src.s_review import FIELDS
from src.s_review_context import defer


def test_density_budget_includes_boundary_and_excludes_outside_calls():
    x = np.zeros((5, len(FIELDS)))
    x[:, FIELDS.index("nearby")] = [23, 24, 25, 24, 0]
    queue = np.array([True, True, True, False, True])
    scores = np.array([-2, -1, -1, -10, 0])
    result = cases.density_masks(x, queue, scores)
    np.testing.assert_array_equal(result["dense_queue"], [False, True, True, False, False])
    np.testing.assert_array_equal(result["score_only"], [True, True, False, False, False])
    np.testing.assert_array_equal(result["dense_outside"], [False, False, False, True, False])
    x[:] = 0
    assert not any(mask.any() for mask in cases.density_masks(x, queue, scores).values())


def test_trace_counts_each_gate_and_checks_peak_identity():
    rule = dict(neighbors=6, coupling=0.7, spread=0.05, distance=0.5)
    x = np.ones((6, len(FIELDS)))
    x[:, FIELDS.index("nearby")] = [5, 6, 6, 6, 6, 6]
    x[:, FIELDS.index("median_coupling")] = [0.7, 0, 0.71, 0.7, 0.7, 0.7]
    x[:, FIELDS.index("pause_mad")] = [0.05, 0.05, 0.05, 0.04, 0.05, 0.05]
    x[:, FIELDS.index("median_control")] = [0.5, 0.5, 0.5, 0.5, 0.51, 0.5]
    queue = np.ones(6, bool)
    moved = defer(x, queue, rule)
    assert cases.trace(x, queue, moved, rule) == dict(
        queued=6, neighbors=5, coupling=3, spread=2, distance=1
    )
    assert queue.all()
    with pytest.raises(ValueError, match="disagrees"):
        cases.trace(x, queue, moved[::-1], rule)


def test_tolerance_changes_and_unknowns():
    refs = np.array([["U", "Q"], ["Q", "Q"], ["S", "S"], ["N", "N"]])
    owners = np.array(["a", "a", "b", "b"])
    result = cases.compare(refs, owners, dict(all=np.ones(4, bool)))
    assert result["100"]["all"]["flagged_fp"] == 2
    assert result["150"]["all"]["flagged_fp"] == 1
    assert result["150"]["all"]["flagged_by_reference"] == {"N": 1, "Q": 2, "S": 1}


def test_complete_case_replay(tmp_path, monkeypatch):
    expected = json.loads(cases.OUTPUT.read_text())
    monkeypatch.setattr(cases, "OUTPUT", tmp_path / "cases.json")
    with threadpool_limits(1):
        cases.run()
    result = json.loads(cases.OUTPUT.read_text())
    assert result == expected
    for ms in ("100", "150"):
        for patient, total, unknown in (("p03288", 684, 3), ("p02862", 418, 1)):
            case = result["targets"][patient]
            assert case["calls"][ms]["deferred"]["flagged_by_reference"] == {"N": total, "Q": unknown}
            assert case["stable_n_trace"]["distance"] == total
        for group in [result["other_development"], *result["historical"].values()]:
            assert group[ms]["dense_queue"]["flagged"] == group[ms]["score_only"]["flagged"]
        assert result["historical"]["held"][ms]["dense_queue"]["flagged_by_reference"]["S"] == 1
        assert result["historical"]["second"][ms]["dense_queue"]["flagged"] == 0
