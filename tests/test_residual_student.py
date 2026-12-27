"""Check residual features, patient-specific budgets and full cohort replay."""

import numpy as np
import pytest
from scripts.dro_report import read
from scripts.rs_report import frozen, replay, report
from src.residual_policy import queues, fallback


def test_residuals_omit_target_and_stay_finite():
    pytest.importorskip("torch")
    from src.residual_student import design, RAW, WIDTH

    a = np.zeros((20, 58), np.float32)
    a[:, 35] = 1
    a[6, 0] = 1
    x = design(a)
    assert x.shape == (len(a), WIDTH)
    assert x[6, RAW] == 1
    assert x[6, RAW + 32] == pytest.approx(0.5)
    assert np.isfinite(design(a[:1])).all()
    a[4, 0] = np.inf
    with pytest.raises(ValueError):
        design(a)


def test_adaptive_n_only_with_stable_ties():
    cfg = frozen()
    base = np.array([0, 2, 1, 6, 3, 4, 0, 0, 0])
    s = np.ones((len(base), 4), np.float32)
    s[base == 0] = 0.8
    s[-2:] = 0.4
    q = queues(base, s, cfg)
    assert q["ensemble"].tolist() == [0, 6]
    assert q["ensemble_fixed"].tolist() == [0, 6, 7]
    assert not len(q["automatic"])
    assert all((base[v] == 0).all() for v in q.values())
    assert not len(queues(base, s * 0, cfg)["combined"])
    assert not len(fallback(queues(base, s * 0, cfg), s * 0)[0])
    assert not len(fallback(queues(base[1:6], s[1:6], cfg), s[1:6])[0])
    s[0, 1] = np.nan
    with pytest.raises(ValueError):
        queues(base, s, cfg)


def test_fallback_is_bounded_and_only_for_empty_student_queue():
    cfg = frozen()
    base = np.zeros(4, int)
    s = np.full((4, 4), 0.01)
    s[:, 0] = [0.44, 0.24, 0.21, 0.23]
    ids, source = fallback(queues(base, s, cfg), s)
    assert source == "teacher" and ids.tolist() == [0, 1, 3]
    s[2] = 0.88
    ids, source = fallback(queues(base, s, cfg), s)
    assert source == "combined" and ids.tolist() == [2]


def test_checkpoint_inference():
    pytest.importorskip("torch")
    from scripts.rs_study import load, infer

    _, models = load()
    x = np.zeros((13, 84), np.float32)
    b = np.random.default_rng(42).normal(size=(13, 200)).astype("f")
    s = infer(b, x, models)
    assert s.shape == (len(x), 4) and ((s >= 0) & (s <= 1)).all()


def test_replay_is_blind_to_labels_and_rejects_non_n():
    cfg = frozen()
    r = read("rs-nsrdb")["records"]["16265"]
    a = replay(r, cfg)
    for row in r["rows"]:
        row[2] = 0
    b = replay(r, cfg)
    assert all(len(a[k]) == len(b[k]) for k in a)
    r["rows"][0][1] = 2
    with pytest.raises(ValueError):
        replay(r, cfg)


@pytest.mark.parametrize(
    "db,hidden,cost,hits",
    [
        ("svdb", 18, 122, 2),
        ("mitdb", 188, 37, 4),
        ("ltdb", 1491, 16, 6),
        ("ltafdb", 0, 29, 0),
        ("nsrdb", 5, 2, 1),
    ],
)
def test_residual_results_and_safeguards(db, hidden, cost, hits):
    r = report(db, frozen())
    assert r == read("rs-summary")[db]
    assert r["hidden"] == hidden
    assert r["automatic"]["automatic"]["after"] == r["before"]
    q = r["perfect_confirmation"]
    assert q["fallback"]["selected"] == cost < q["teacher_fixed"]["selected"]
    assert q["fallback"]["correct"] == hits
    for name, row in q.items():
        assert row["protected"] and row["precision_preserved"] and row["added_fp"] == 0
        assert row["correct"] == row["from_class"][0] <= hidden
        assert sum(row["budgets"]) == r["patients"]
        if name != "fixed5":
            assert not sum(row["budgets"][4:])


def test_new_records_and_annotation_end_sensitivity():
    cfg = frozen()
    full = report("nsrdb", cfg)
    trimmed = report("nsrdb_trim", cfg)
    controls = report("ltafdb", cfg)
    assert trimmed == read("rs-summary")["nsrdb_trim"]
    assert full["events"] > trimmed["events"]
    assert full["before"]["F"]["support"] == trimmed["before"]["F"]["support"] == 8
    for arm in (full, trimmed):
        q = arm["perfect_confirmation"]
        assert q["compact"]["correct"] == q["teacher_fixed"]["correct"] == 1
        assert q["compact"]["selected"] == 1
        assert q["ensemble"]["correct"] == 0
    assert controls["before"]["F"]["support"] == 0
    assert controls["perfect_confirmation"]["compact"]["selected"] == 25
    assert controls["automatic"]["confidence_only"]["added_fp"] == 1
