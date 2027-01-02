"""Patient isolation, conservative cutoffs and reproducibility of the RR/QRS study."""

import csv
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts import s_rr_qrs as study


def test_patient_roles_never_overlap():
    dev, held, *_ = study.load()
    tested = []
    for train, cal, test in study.partitions(dev, held):
        assert (len(train), len(cal), len(test)) == (390, 130, 130)
        assert sorted(train + cal + test) == dev
        assert set(held).isdisjoint(train + cal + test)
        tested.extend(test)
    assert sorted(tested) == dev
    with pytest.raises(ValueError, match="Overlapping"):
        list(study.partitions(dev, held + dev[:1]))


def test_boundary_ties_and_disagreeing_tolerances():
    scores = np.arange(102, dtype=float)
    scores[2] = 1
    refs = np.full((102, 2), "S")
    refs[:3, 0] = "N"
    # At 100 ms no loss is allowed among 99 S. At 150 ms protect the tie at 1.
    assert study.cutoff(scores, refs) == 1
    assert (scores < study.cutoff(scores, refs)).sum() == 1
    assert study.cutoff(scores, refs[:, ::-1]) == 1
    refs[:, 0] = "Q"
    with pytest.raises(ValueError, match="Missing"):
        study.cutoff(scores, refs)
    scores[5] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        study.cutoff(scores, refs)


def test_matched_review_keeps_fold_budgets_and_skips_missing_features():
    fold = np.array([0, 0, 0, 1, 1, -1, -1, -1])
    valid = np.ones(8, bool)
    valid[2] = False
    margins = dict(
        combined=np.array([-2, 0, -1, 1, 1, -1, -2, 2]), rr=np.array([1, 0, -5, -4, -1, 1, 1, 0])
    )
    matched = study.equal_workload(margins, valid, fold)
    np.testing.assert_array_equal(matched["combined"], valid & (margins["combined"] < 0))
    np.testing.assert_array_equal(np.flatnonzero(matched["rr"]), [1, 5, 7])


def test_historical_majority_and_missing_calls(monkeypatch):
    # Synthetic decision functions give two and three votes, with a final invalid row.
    dev = [f"p{i}" for i in range(10)]
    held = ["h"]
    owner = np.array(dev + held * 3)
    refs = np.array([["S", "S"]] * 10 + [["N", "N"]] * 3)
    x = np.ones((len(owner), len(study.FIELDS)))
    x[-3:] = np.array([2, 3, 0])[:, None]
    calls = []

    class Stub:
        def __init__(self, index):
            self.index = index

        def decision_function(self, z):
            return -((z[:, 0] > self.index) & (z[:, 0] > 1)).astype(float)

    def fit(z, labels, people):
        assert "h" not in people
        calls.append(set(people))
        return Stub((len(calls) - 1) // len(study.ARMS))

    monkeypatch.setattr(study, "fit", fit)
    masks, matched, _ = study.evaluate(dev, held, owner, refs, x)
    for name in study.ARMS:
        np.testing.assert_array_equal(np.flatnonzero(masks[name]), [11])
        np.testing.assert_array_equal(matched[name], masks[name])


def test_patient_ledger_reconciles_at_both_tolerances():
    report = json.loads(study.OUTPUT.read_text())
    for fold in report["calibration"]:
        for arm in fold.values():
            assert all(100 * flagged <= total for total, flagged in arm["calibration_s"])
    with study.LEDGER.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({(r["patient"], r["ms"]) for r in rows}) == 1382
    for role, group in report["groups"].items():
        for ms in study.TOLERANCES:
            subset = [r for r in rows if r["ms"] == ms and (r["fold"] == "held") == (role == "held")]
            assert len(subset) == group["patients"]
            for name, m in group[ms]["metrics"].items():
                assert sum(int(r[name + "_tp"]) for r in subset) == m["flagged_tp"]
                assert sum(int(r[name + "_fp"]) for r in subset) == m["flagged_fp"]
                assert m["flagged_tp"] + m["flagged_fp"] + m["unscored"] == m["flagged"]
                assert (
                    group[ms]["equal_workload"][name]["flagged"]
                    == group[ms]["metrics"]["combined"]["flagged"]
                )


def test_rebuild_study(tmp_path, monkeypatch):
    expected = json.loads(study.OUTPUT.read_text())
    original = study.LEDGER
    monkeypatch.setattr(study, "OUTPUT", tmp_path / "report.json")
    monkeypatch.setattr(study, "LEDGER", tmp_path / "patients.csv")
    with threadpool_limits(1):
        study.run()
    assert study.LEDGER.read_text() == original.read_text()
    actual = json.loads(study.OUTPUT.read_text())
    actual["sources"][original.as_posix()] = actual["sources"].pop(study.LEDGER.as_posix())
    assert actual == expected
