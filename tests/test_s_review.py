"""Regression tests for label-free S review and historical workload."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest

from scripts import s_review_replay as replay
from scripts.s_review_report import RESULT, bundle, flagged, npr_targets, queue_limit
from scripts.s_review_train import cohort, dataset, split
from scripts.verify_assets import digest
from src.s_review import FIELDS, features, review, shadow


def test_context_is_bounded_and_input_errors_fail_closed():
    p = np.array([360, 121 * 360, 241 * 360 + 1])
    v = np.array([[2, 0.4, 0.5, 0.8, 0.1], [1, 0.4, 0.5, 0.8, 0.1], [1, 0.5, 0.5, 0.8, 0.1]])
    x = features(p, v)
    np.testing.assert_array_equal(x[:, FIELDS.index("nearby")], [1, 1, 0])
    np.testing.assert_allclose(x[:, FIELDS.index("median_coupling")], [0.6, 0.6, 0.5])
    assert features(p[:0], v[:0]).shape == (0, len(FIELDS))
    for bad in (p[::-1], p[:-1], np.zeros_like(p)):
        with pytest.raises(ValueError):
            features(bad, v)
    for value in (1.1, -0.1, np.nan):
        v[0, 1] = value
        with pytest.raises(ValueError):
            features(p, v)


def test_only_retained_s_can_be_flagged():
    p = np.arange(8) * 360
    q = np.array([0, 1, 2, 3, 4, 6, 1, 1])
    a, b = shadow((p, q), p[:-1], np.ones(7, bool))
    np.testing.assert_equal(a, p)
    np.testing.assert_equal(b, [0, 4, 2, 3, 4, 6, 4, 1])
    np.testing.assert_equal(q, [0, 1, 2, 3, 4, 6, 1, 1])
    with pytest.raises(ValueError):
        shadow((p, q), p + 1, np.ones(8, bool))
    with pytest.raises(ValueError):
        shadow((p, q), p, np.ones(8, int))


def test_patient_split_and_frozen_cutoffs():
    model = bundle()
    keys, _, rows = cohort("development")
    train, cal = split(keys)
    assert train == model["fit"] and cal == model["calibration"]
    assert not set(train).intersection(cal)
    x, ref, _, _ = dataset(cal, rows)
    scores, strict = review(x, model)
    protected = (ref == "S").any(1) & (x[:, 0] > 0)
    assert protected.sum() == model["calibration_s"] == 572
    assert not strict[protected].any()
    assert model["limit"] == pytest.approx(scores[protected].min() - 0.1)
    report = json.loads(RESULT.read_text())
    assert queue_limit(x, ref, scores) == pytest.approx(report["queue_limit"])
    for path, sha in report["sources"].items():
        assert digest(Path(path)) == sha
    assert npr_targets() == report["npr_baseline"]
    assert npr_targets()["100"]["targets"] == {"p08500": 187, "p09882": 78}


def test_archived_review_reproduces_ledger_without_reference_inputs():
    model = bundle()
    seen = set(model["fit"] + model["calibration"])
    report = json.loads(RESULT.read_text())
    with (RESULT.parent / "s-review-queue.csv").open() as stream:
        ledger = list(csv.DictReader(stream))
    actual = set()
    for role in ("held", "second"):
        keys, _, rows = cohort(role)
        assert not seen.intersection(keys)
        seen.update(keys)
        x, refs, owners, peaks = dataset(keys, rows)
        scores, strict, queue = flagged(x, model, report["queue_limit"])
        assert not strict.any()
        actual.update((owners[i], str(peaks[i]), *refs[i]) for i in np.flatnonzero(queue))
        for j, ms in enumerate(("100", "150")):
            r = report["groups"][role][ms]["queue"]
            assert r["flagged_tp"] == (queue & (refs[:, j] == "S")).sum()
            assert r["flagged_fp"] == (queue & ~np.isin(refs[:, j], ["S", "Q"])).sum()
    assert len(ledger) == len(actual) == 171
    assert actual == {(r["patient"], r["peak_360hz"], r["ref100"], r["ref150"]) for r in ledger}
    assert report["groups"]["pooled"]["100"]["queue"]["flagged_fp"] == 142


def test_replay_maps_expanded_grid_and_checks_both_tolerances():
    p = np.arange(1, 10) * 360
    q = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0])
    out = q.copy()
    out[4] = 2
    data = dict(
        cycle=np.array([1.5, 1.8, 1.9]),
        share=np.full(3, 0.4),
        distance=np.ones((3, 2)),
        penalty=np.full(3, 0.1),
    )
    first = (p, q, out, dict(active=np.array([False, True, False])), data)
    # An additional S at another timestamp has no corresponding CLD evidence.
    final = (np.insert(p, 3, 1260), np.insert(out, 3, 1))
    t, y = final
    inputs = first, final, t, y
    expected = {
        ("demo", ms, label): (int((y == i).sum()), int((y == i).sum()), 0)
        for ms in (100, 150)
        for i, label in enumerate("NSVF")
    }
    raw = np.sin(np.arange(2500) / 10), 250
    rows = list(replay.audit("demo", inputs, bundle(), 100, expected, raw))
    assert [r[1] for r in rows] == [1080, 1260, 2520]
    assert [r[6] for r in rows] == [1, 0, 1]
    assert rows[1][4] == ""
    assert all(np.isfinite(r[13:16]).all() for r in rows)
    expected["demo", 150, "S"] = (0, 0, 0)
    with pytest.raises(AssertionError):
        list(replay.audit("demo", inputs, bundle(), 100, expected))


def test_cached_replay_with_frozen_models(tmp_path, monkeypatch):
    from src.cld import FIELDS as CLD_FIELDS
    from src.npr_features import LOCAL

    monkeypatch.setattr(replay, "RUN", tmp_path)
    monkeypatch.setattr(replay.npr_cache, "CACHE", tmp_path)
    record = {"hashes": {"dat": "demo", "atr": "demo"}}
    p = np.arange(1, 11) * 360
    q = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    np.savez(
        tmp_path / "cld-demo.npz",
        p=p,
        pred=q,
        x=np.zeros((2, len(CLD_FIELDS))),
        ok=np.zeros(2, bool),
        stamp=replay.cld_cache.stamp(record),
    )
    np.savez(
        tmp_path / "demo.npz",
        p=p,
        q=q,
        t=p,
        y=q,
        peaks=p[:0],
        x=np.empty((0, len(LOCAL))),
        d=np.empty((0, 67)),
        stamp=replay.npr_cache.stamp(),
    )
    first, final, _, _ = replay.cached("demo", record)
    np.testing.assert_equal(final, (p, q))
    evidence, masks = replay.assess(first, final, bundle(), 100)
    assert set(evidence) == {720, 1440}
    assert not np.any(masks)  # Missing timing information must not create flags.
    monkeypatch.setattr(replay, "RUN", tmp_path / "absent")
    monkeypatch.setattr(replay.npr_cache, "CACHE", tmp_path / "absent")
    moved = replay.cached("demo", record, cache_dir=tmp_path)
    np.testing.assert_equal(moved[1], final)
    np.savez(tmp_path / "demo.npz", stamp="old")
    with pytest.raises(ValueError, match="Stale NPR"):
        replay.cached("demo", record, cache_dir=tmp_path)
    record["hashes"]["dat"] = "different"
    with pytest.raises(ValueError, match="Stale CLD"):
        replay.cached("demo", record, cache_dir=tmp_path)


def test_sensitivity_includes_records_with_no_s_calls():
    from scripts.s_review_sensitivity import capture

    result = json.loads((RESULT.parent / "s-review-sensitivity.json").read_text())
    for path, sha in result["sources"].items():
        assert digest(Path(path)) == sha
    group = result["groups"]["100"]
    absent = group["no_reference_s"]
    assert (absent["patients"], absent["fp"], absent["flagged_fp"]) == (35, 249, 55)
    assert group["pooled"]["excluding_largest"] == dict(fp=317, flagged_fp=61)
    assert group["pooled"]["flagged_fp"] == absent["flagged_fp"] + group["reference_s"]["flagged_fp"]
    sample = capture(["a", "b"], dict(a=0, b=2), dict(a=0, b=1))
    assert 0 < sample["usable"] < 20000
    np.testing.assert_equal(sample["percentiles"], [0.5, 0.5])
    with pytest.raises(ValueError):
        capture(["a"], dict(a=1), dict(a=2))
