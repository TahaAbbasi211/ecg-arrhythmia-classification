import numpy as np
import pytest
from scripts.dro_report import read
from scripts.pv_base import DEV, HOLD
from scripts.pv_freeze import protocol
from scripts.pv_followup import FOLLOW
from scripts.pv_replication import MANIFEST, REPEAT
from scripts.pv_report import aggregate, measure, score
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.peak_validation import NAMES, masks, extract, validate, distance, square_fit
from src.peak_risk import predict
from src.peak_burst import sustained
from src.research import REPORT


def test_square_fit_all_phases_and_amplitudes():
    t = np.arange(360 * 10)
    p = np.array([1, 50, 720, 918, 1100, 3000, 3500])
    x = np.where((t + 137) % 360 < 180, -4.0, 2.0)
    np.testing.assert_allclose(square_fit(x, p), 1)
    np.testing.assert_allclose(square_fit(x * -3 + 6, p), 1)
    assert not square_fit(np.zeros_like(x), p).any()
    assert not square_fit(x[:360], p[:1]).any()


def test_nearest_lead_boundaries_and_empty():
    p = np.array([3, 5, 11, 45])
    np.testing.assert_array_equal(distance(p, np.array([6, 14])), [3, 1, 3, 31])
    np.testing.assert_array_equal(distance(p, np.array([], int)), 360)


def example(base):
    x = np.zeros((len(base), len(NAMES)))
    x[:, :3] = 180
    x[:, -2:] = 1
    return x


def test_adaptive_only_isolated_v():
    base = np.array([2, 0, 1, 2, 3, 4, 6, 2])
    x = example(base)
    x[3, 1] = 72
    x[7, -1] = 0
    assert np.flatnonzero(masks(base, x)["adaptive"]).tolist() == [0]
    with pytest.raises(ValueError):
        masks(base, x[:-1])
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        masks(base, x)


def test_timing_and_quality_change_threshold():
    base = np.array([2, 2, 2])
    x = example(base)
    x[:, -2:] = 0.73
    x[1, 2] = 300
    x[2, NAMES.index("b_quality")] = 0.8
    x[2, NAMES.index("agreement")] = 1
    assert masks(base, x)["adaptive"].tolist() == [True, False, False]


def test_detection_with_missing_corroboration():
    t = np.arange(12 * 360)
    qrs = np.exp(-((((t % 360) - 180) / 9) ** 2))
    wave = np.column_stack([qrs, np.zeros_like(qrs)])
    p, x = extract(wave, 360, fast_filtfilt_sos)
    assert len(p) > 5 and not x[:, NAMES.index("b_quality")].any()
    assert not masks(np.full(len(p), 2), x)["adaptive"].any()
    with pytest.raises(ValueError, match="grid"):
        validate(wave, 360, p + 1, np.full(len(p), 2), fast_filtfilt_sos)
    with pytest.raises(ValueError):
        extract(qrs, 360)


def test_public_api_on_dual_periodic_input():
    t = np.arange(128 * 12)
    wave = np.where(t % 128 < 64, -0.5, 0.5)
    signal = np.column_stack((wave, -wave))
    p, x = extract(signal, 128, fast_filtfilt_sos)
    assert len(p) > 8
    base = np.full(len(p), 2)
    base[::3] = 1
    keep = validate(signal, 128, p, base)
    np.testing.assert_array_equal(keep, base == 1)
    assert np.all(x[:, -2:] > 0.9)


def test_exclusion_rematches_and_counts_misses():
    p = np.array([100, 300, 500, 700, 1100, 1700])
    base = np.array([0, 2, 2, 3, 2, 2])
    times = np.array([100, 300, 700])
    labels = np.array([0, 2, 3])
    cm, y = score(p, base, times, labels)
    r = measure(
        dict(p=p, x=example(base), base=base, times=times, labels=labels, cm=cm, y=y),
        read("pv-risk")["model"],
    )
    after = r["rows"]["adaptive"]["full"]
    assert after[2, 5] == 1 and after[2, 2] == 0 and after[5, 2] == 0
    assert r["rows"]["before"]["span"][5, 2] == 1
    assert r["rows"]["before"]["near"][5, 2] == 2
    assert not aggregate({"sample": r}, "full")["adaptive"]["guard"]


def test_sustained_disagreement_never_creates_proposals():
    p = np.array([100, 3000, 3100, 3300, 3500, 3700, 3900, 6000])
    proposal = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    np.testing.assert_array_equal(sustained(p, proposal), [0, 1, 1, 0, 1, 1, 1, 0])
    assert not sustained(p, ~proposal).any()
    with pytest.raises(ValueError):
        sustained(p[::-1], proposal)


def test_exported_tree_score():
    tree = [[1, -1, -1], [2, -1, -1], [0, -2, -2], [0.5, -2, -2], [0, -1.0, 1.0]]
    model = dict(bias=0.0, depth=1, trees=[tree])
    pred = predict(np.array([[0.5], [1.0]]), model)
    assert pred[0] < 0.5 < pred[1] and pred.sum() == pytest.approx(1.0)


def test_results_and_protocol():
    report = read("pv-summary")
    assert report["frozen"] == digest(REPORT / "pv-frozen.json")
    assert read("pv-frozen")["protocol"] == protocol()
    assert report["records"] == digest(REPORT / "pv-records.json")
    assert report["risk"] == digest(REPORT / "pv-risk.json")
    assert report["replication"] == digest(MANIFEST)
    archive = read("pv-records")
    assert set(archive[HOLD]) == set(archive[FOLLOW])
    assert len(set(archive[HOLD]) | set(archive[DEV]) | set(archive[REPEAT])) == 72
    for db, records in archive.items():
        cohort = report["cohorts"][db]
        assert len(records) == cohort["n"]
        for view in ("full", "span", "near"):
            derived = aggregate(records, view)
            for k, stats in derived.items():
                for f in ("false_v", "unmatched_v", "guard", "lost_v", "benefit", "additional_misses"):
                    assert stats[f] == cohort[view][k][f]
            assert derived["before"]["false_v"] >= derived["adaptive"]["false_v"]
            assert derived["adaptive"]["guard"]
            assert derived["adaptive"]["missed"] == derived["before"]["missed"]
            assert derived["adaptive"]["V"]["recall"] == derived["before"]["V"]["recall"]
            for k in "NSF":
                assert derived["before"][k] == derived["adaptive"][k]
    assert report["cohorts"][HOLD]["full"]["before"]["unmatched_v"] == 5894
