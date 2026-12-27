import numpy as np
import pytest
from pathlib import Path
from scripts.dro_report import read
from scripts.qv_freeze import annotated, protocol
from scripts.qv_report import report
from scripts.qv_temporal import CONFIRM, TEMPORAL, FINAL
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.peak_validation import extract, NAMES
from src.qrs_validation import COLUMNS, exclude, features, offset, unit
from src.qrs_protection import protect, revised
from src.research import REPORT


def test_bracket_coverage_does_not_span_a_gap():
    t = np.array([100, 820, 1541, 1700])
    p = np.array([1, 100, 150, 820, 830, 1540, 1580, 1800])
    assert annotated(p, t).tolist() == [False, True, True, True, False, False, True, False]
    assert not annotated(p, t[:1]).any()


def test_signed_delay_ties_and_normalization():
    p = np.array([100, 200, 300, 400])
    np.testing.assert_array_equal(offset(p, np.array([110, 190, 210, 390])), [10, -10, -90, -10])
    np.testing.assert_array_equal(offset(p, np.array([], int)), 360)
    w = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(unit(w), unit(w * 5 + 10))
    assert not unit(w)[1].any()


def test_adaptive_bank_reproduces_known_delay_and_excludes_focal_beat():
    t = np.arange(360 * 28)
    a = np.exp(-((((t % 360) - 170) / 8) ** 2))
    s = np.column_stack([a, np.roll(a, 5)])
    p, x = extract(s, 360, fast_filtfilt_sos)
    assert len(p) > 15
    base = np.zeros(len(p), int)
    j = len(p) // 2
    base[j] = 2
    q = features(s, 360, p, base, x, fast_filtfilt_sos)
    assert q[j, COLUMNS.index("delay")] == pytest.approx(5, abs=1)
    assert q[j, COLUMNS.index("jitter")] <= 1
    assert q[j, COLUMNS.index("paired_shape")] > 0.98
    assert not q[base != 2].any()
    # With exactly six possible anchors including the candidate, its own
    # vote cannot supply the sixth other beat.
    x[:, NAMES.index("agreement")] = 0
    x[j - 3 : j + 3, NAMES.index("agreement")] = 1
    assert not features(s, 360, p, base, x, fast_filtfilt_sos).any()
    with pytest.raises(ValueError):
        features(s, 360, p[::-1], base, x, fast_filtfilt_sos)


def test_timing_and_shape_ablation_and_protection():
    e = dict(
        eligible=np.ones(5, bool),
        risk=np.ones(5),
        timing=np.array([1, 0, 1, 1, 1], bool),
        support=np.array([0.1, 0.2, 0.96, 0.2, 0.1]),
        energy=np.full(5, 0.25),
        weak=np.zeros(5, bool),
    )
    q = np.zeros((5, len(COLUMNS)))
    q[:, COLUMNS.index("residual")] = 100
    q[3, COLUMNS.index("shape_a")] = 0.95
    q[3, COLUMNS.index("energy_a")] = 1
    q[4, COLUMNS.index("residual")] = 55
    q[4, COLUMNS.index("jitter")] = 2
    rule = (0.90, 0.90, 0.60)
    assert exclude(e, rule).tolist() == [True, False, False, True, True]
    assert exclude(e, rule, "no_template")[2]
    assert exclude(e, rule, "no_timing")[1]
    assert protect(q).tolist() == [False, False, False, True, True]
    assert revised(e, q, rule).tolist() == [True, False, False, False, False]
    with pytest.raises(ValueError):
        exclude(e, rule, "unknown")


def test_archive_and_disjoint_time_windows():
    result = read("qv-summary")
    assert result["records"] == digest(REPORT / "qv-records.json")
    assert result["frozen"] == digest(REPORT / "qv-frozen.json")
    assert result["followup"]["rule"] == digest(Path("src/qrs_protection.py"))
    assert result["followup"]["manifest"] == digest(FINAL.manifest)
    assert read("qv-frozen")["protocol"] == protocol()
    archive = read("qv-records")
    assert set(archive[TEMPORAL]) == set(archive[CONFIRM]) == set(protocol()["test_keys"])
    assert len(archive[CONFIRM]) == 56
    for db, rows in archive.items():
        stats = report(rows, "annotated")
        for mode, values in stats.items():
            summary = result["cohorts"][db]["annotated"][mode]
            for f in ("false_v", "unmatched_v", "benefit", "outside_largest", "guard"):
                assert summary[f] == values[f]
            assert values["protected_nsf"]
        assert stats["protected"]["guard"]
        assert stats["protected"]["V"]["recall"] == stats["adaptive"]["V"]["recall"]
        assert stats["protected"]["total_exclusions_by_truth"][:5].sum() == 0
        for row in rows.values():
            a = row["results"]["adaptive"]
            b = row["results"]["protected"]
            for view in ("annotated", "near", "full"):
                before, after = np.asarray(a[view]), np.asarray(b[view])
                np.testing.assert_array_equal(before[:4].sum(1), after[:4].sum(1))
                np.testing.assert_array_equal(before[:, [0, 1, 3]], after[:, [0, 1, 3]])
                assert after[5, 2] <= before[5, 2]
                np.testing.assert_array_equal(before[:5], after[:5])
            assert b["annotated"][5][2] <= b["near"][5][2] <= b["full"][5][2]
    assert not result["cohorts"][TEMPORAL]["full"]["combined"]["guard"]
    assert result["cohorts"][CONFIRM]["annotated"]["protected"]["outside_largest"] > 0
