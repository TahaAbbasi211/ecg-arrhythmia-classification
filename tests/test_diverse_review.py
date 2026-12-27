"""Check submodularity, cross-tier learning, query isolation and held-out comparisons."""

import numpy as np
import pytest
from scripts.dro_report import read
from scripts.ds_report import frozen, inputs, report, aggregate, COHORTS, FILES
from src.diverse_review import CAP, facilities, fit, gains, predictive, sequence
from src.graph_review import verify_requests


@pytest.fixture(scope="module")
def settings():
    return frozen()


@pytest.fixture(scope="module")
def long_record(settings):
    return inputs("ltdb", settings[2])[0]["14157"]


def test_facility_location_is_monotone_with_diminishing_returns(long_record):
    g, _ = long_record
    m = facilities(g)
    a = np.zeros(m.shape[1])
    b = m[0]
    c = np.maximum(b, m[2])
    for small, large in [(a, b), (b, c)]:
        assert np.all(gains(m, small) >= gains(m, large))
        for i in [0, 2, 6]:
            assert gains(m, large)[i] == pytest.approx(np.maximum(m[i], large).sum() - large.sum())
    assert gains(m, c)[0] == gains(m, c)[2] == 0


def test_cross_tier_update_and_independent_control(settings):
    params = settings[0]["model"]
    z = np.zeros(4)
    one = np.array([1, 0, 0, 0])
    prior = predictive(params, z, z)
    np.testing.assert_allclose(prior, predictive(params, z, z, True))
    assert np.all(predictive(params, one, z) > prior)
    assert np.all(predictive(params, z, one) < prior)
    np.testing.assert_allclose(prior[1:], predictive(params, one, z, True)[1:])
    for broken in [dict(weights=[1]), dict(rates=[0] * 4)]:
        with pytest.raises(ValueError):
            predictive(params | broken, z, z)


def test_excluded_q_is_missing_evidence(long_record):
    g, y = long_record
    params = fit([(g, np.full_like(y, 4))])
    np.testing.assert_allclose(params["weights"], 0.2)
    np.testing.assert_allclose(params["rates"], 0.25)


def test_review_does_not_consume_unasked_answers(settings, long_record):
    g, y = long_record
    cfg = settings[0]
    assert "answers" not in g
    trial = sequence(g, cfg, "outreach")
    first = next(trial)
    second = trial.send(int(y[first]))
    third = trial.send(int(y[second]))
    assert y[first] == y[second] == 0 and g["base"][third] == 2 and y[third] == 3
    assert len({first, second, third}) == 3
    ids = g["ids"]
    peaks = np.arange(int(ids[-1]) + 1) * 10
    replies = [(peaks[ids[i]], "N") for i in (first, second)]

    def accept(replies):
        return verify_requests(sequence(g, cfg, "outreach"), ids, peaks, replies)

    assert accept(replies) == (set(), ids[third])
    valid = (*replies, (peaks[ids[third]], "F"))
    assert accept(valid)[0] == {ids[third]}
    for bad in [replies[::-1], replies + replies, (*replies, (peaks[ids[third]], "f"))]:
        with pytest.raises(ValueError):
            accept(bad)
    with pytest.raises(ValueError):
        trial.send(6)


def test_empty_and_invalid_modes(settings):
    cfg = settings[0]
    assert list(sequence({"ids": []}, cfg, "outreach")) == []
    with pytest.raises(ValueError):
        next(sequence({}, cfg, "oracle"))


@pytest.mark.parametrize("db", [*COHORTS, *FILES])
def test_paired_replay(db, settings):
    row = report(db, *settings)
    assert row == read("ds-summary")[db]
    q = row["perfect_confirmation"]
    previous = q["coverage"]
    for mode, r in q.items():
        assert r["protected"] and r["precision_preserved"] and not r["added_fp"]
        assert sum(r["hits"].values()) == r["correct"]
        assert len(r["hits"]) == r["patients"]
        for trace in r["requests"].values():
            assert len(set(trace)) == len(trace) <= (6 if mode in ("capped", "diverse") else CAP)
        if "vs_coverage" in r:
            matched = r["equal_prefix"]
            assert matched["requests_each"] <= min(previous["selected"], r["selected"])
            assert 0 <= matched["correct"][0] <= previous["correct"]
            assert 0 <= matched["correct"][1] <= r["correct"]
            assert r["vs_coverage"]["delta"] == [
                r[k] - previous[k] for k in ("selected", "correct", "patients")
            ]
    if db == "ltdb":
        assert q["outreach"]["hits"] == {"14134": 11, "14157": 9, "15814": 6}
        assert q["capped"]["correct"] == 11
        assert q["outreach"]["outside_first_two"] == 6
    if db in FILES:
        assert row["patients"] == {"edb": 14, "leipzig": 10}[db]
        assert row["automatic"]["F"]["support"] == {"edb": 354, "leipzig": 160}[db]


def test_stratified_patient_bootstrap():
    data = read("ds-summary")
    totals = read("ds-totals")
    assert aggregate(data, COHORTS) == totals["previous"]
    assert aggregate(data, FILES) == totals["external"]
    assert totals["previous"]["outreach"]["vs_coverage"] == [-30, 18, 1]
    assert totals["previous"]["capped"]["vs_coverage"] == [-48, 3, 1]
