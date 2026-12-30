"""Pre-QRS proxy, selective reclassification and frozen study checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.msv_report import table
from scripts.psr_cache import development, held
from scripts.psr_data import previous, rank, selection
from scripts.psr_report import groups, sources
from scripts.psr_review import review
from scripts.verify_assets import digest
from src.psr import context, pre_qrs, extract
from src.psr_policy import policy
from src.research import REPORT


def example():
    pred = np.array([0, 1, 1, 1, 2, 3, 4, 6])
    values = dict(
        left=0.7,
        right=1.15,
        prior=1.0,
        following=1.0,
        noise=0.03,
        interval=0.50,
        l=0.7,
        r=1.15,
        prev=1.0,
        after=1.0,
        mad=0.14,
        rr=0.5,
        high=True,
        valid=True,
        call=1,
        height=1.0,
        steep=1.0,
        corr=0.99,
        pcorr=0.18,
        amp=1.5,
        ms=0.8,
        mv=0.004,
        pv=0.01,
    )
    return dict(
        p=360 * np.arange(len(pred)),
        pred=pred,
        dense=False,
        anchors=100,
        coherence=0.85,
        scatter=0.16,
        **{k: np.full(len(pred), v) for k, v in values.items()},
    )


def test_scatter_alone_cannot_cancel_s():
    a = example()
    grids, d = policy(a)
    assert d["unstable"] and not d["weak"]
    np.testing.assert_equal(grids["adaptive"][1], [0, 1, 1, 1, 2, 3, 1, 6])
    assert not (grids["rhythm_only"][1][:4] == 1).any()


def test_only_s_calls_abstain_without_moving_peaks():
    a = dict(example(), coherence=0.4)
    grids, d = policy(a)
    assert d["suppress"].sum() == 3 and not d["recover"].any()
    np.testing.assert_equal(grids["adaptive"][0], a["p"])
    np.testing.assert_equal(grids["adaptive"][1], [0, 4, 4, 4, 2, 3, 4, 6])
    np.testing.assert_equal(a["pred"], [0, 1, 1, 1, 2, 3, 4, 6])


@pytest.mark.parametrize(
    "change",
    [
        dict(anchors=29),
        dict(scatter=0.10),
        dict(dense=True),
        dict(mad=np.zeros(8)),
        dict(rr=np.zeros(8)),
        dict(valid=np.zeros(8, bool)),
    ],
)
def test_insufficient_evidence(change):
    a = dict(example(), coherence=0.35, **change)
    np.testing.assert_equal(policy(a)[0]["adaptive"][1], a["pred"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("pcorr", 0.91),
        ("amp", 0.1),
        ("valid", False),
        ("high", False),
        ("corr", 0.98),
        ("ms", 0.75),
        ("mv", 0.02),
        ("pv", 0.06),
        ("left", 0.95),
    ],
)
def test_recovery_requires_all_views(key, value):
    a = example()
    a[key][-2] = value
    np.testing.assert_equal(policy(a)[0]["adaptive"][1], a["pred"])


def test_repaired_timing_can_confirm_recovery():
    a = example()
    a["left"][:] = 1.0
    a["mad"][:] = 0.02
    assert policy(a)[1]["recover"][-2]
    a["after"][:] = 1.3
    assert not policy(a)[1]["recover"][-2]
    a["ms"][:] = 0.92
    assert policy(a)[1]["recover"][-2]


def test_empty_and_duplicate_timelines():
    a = example()
    a["p"][1] = 0
    with pytest.raises(ValueError):
        policy(a)
    x = np.zeros(3000)
    empty = np.empty(0, int)
    out = extract(x, 250, dict(p=empty, q=empty, pred=empty))
    assert not len(policy(out)[0]["adaptive"][0])


def test_rr_context_is_relative():
    p = 360 * np.arange(60)
    p[30] -= 90
    np.testing.assert_allclose(context(p)[:5], context(p * 2)[:5])
    assert context(p)[0, 30] == 0.75


def test_pre_qrs_template_and_impulse_mask():
    fs = 250
    p = np.arange(1, 51) * 360
    t = np.arange(52 * fs) / fs
    x = np.sin(2 * np.pi * 5 * t)
    x[10 * fs - 30] = 1e3
    a = pre_qrs(x, fs, p, np.ones(len(p), bool))
    assert a["coherence"] > 0.99 and not a["valid"][9]
    assert a["pcorr"][9] == 0
    assert not pre_qrs(x, fs, p, p < 360 * 27)["valid"].any()


def test_invalid_participant():
    with pytest.raises(ValueError, match="Invalid patient"):
        list(review(np.zeros(3000), 250, "bad"))


def test_disjoint_selection():
    data = selection()
    assert rank(data["counts"]) == data["arms"]
    assert set(data["arms"]) == set(data["records"]) == set(data["yield"])
    old = previous()
    assert not set(old) & set(data["counts"])
    hashes = [v["dat"] for v in [*old.values(), *data["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    for r in data["yield"].values():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])


def test_archive():
    data = read("psr-results")
    assert sources() == data["sources"]
    rows = data["records"]
    assert table(rows) == (REPORT / "psr-patients.csv").read_text()
    assert json.loads(json.dumps(groups(rows), default=lambda v: v.tolist())) == data["groups"]
    old = development()
    assert set(rows["development"]) == set(old)
    assert set(rows["held"]) == set(held())
    for cohort in rows.values():
        for k, r in cohort.items():
            for t in ("36", "54"):
                before, after = [np.array(r[t][name]["cm"]) for name in ("previous", "adaptive")]
                if k in old:
                    np.testing.assert_equal(before, old[k][t]["adaptive"]["cm"])
                np.testing.assert_equal(before[:, [0, 2, 3, 5, 6]], after[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(before.sum(1), after.sum(1))
                assert (
                    r[t]["adaptive"]["calls"][0] - r[t]["previous"]["calls"][0]
                    == r["recoveries"] - r["abstentions"]
                )
    target = rows["development"]["p03956"]["36"]
    assert np.array(target["previous"]["cm"])[:, 1].sum() == 162
    assert np.array(target["adaptive"]["cm"])[:, 1].sum() == 0
    assert rows["development"]["p02833"]["36"]["adaptive"]["cm"][2][2] == 1450


def test_controls():
    data = read("psr-controls")
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    assert len(data["records"]) == 4
    for t in ("36", "54"):
        assert sum(sum(r[t]["previous"][3]) for r in data["records"].values()) == 134
        for r in data["records"].values():
            before, after = [np.array(r[t][name]) for name in ("previous", "adaptive")]
            np.testing.assert_equal(before[:, [0, 2, 3, 5, 6]], after[:, [0, 2, 3, 5, 6]])


def test_challenge():
    from scripts.psr_challenge import cohort, rank as choose, sources as provenance, report

    data = cohort()
    initial = selection()
    assert choose(initial, data["scatter"]) == data["arms"]
    assert set(data["records"]) == set(data["yield"]) == set(data["arms"])
    hashes = [
        v["dat"] for v in [*previous().values(), *initial["records"].values(), *data["records"].values()]
    ]
    assert len(set(hashes)) == len(hashes)
    for r in data["yield"].values():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])
    archive = read("psr-challenge")
    assert archive["sources"] == provenance()
    rows = archive["records"]
    assert set(rows) == {k for k, r in data["yield"].items() if r["sparse"]}
    assert table(dict(challenge=rows)) == (REPORT / "psr-challenge.csv").read_text()
    assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == archive["group"]
    for r in rows.values():
        for t in ("36", "54"):
            before, after = [np.array(r[t][name]["cm"]) for name in ("previous", "adaptive")]
            np.testing.assert_equal(before[:, [0, 2, 3, 5, 6]], after[:, [0, 2, 3, 5, 6]])
            np.testing.assert_equal(before.sum(1), after.sum(1))


def test_paired_precision():
    from scripts.psr_intervals import calculate, precision

    assert json.loads(json.dumps(calculate(), default=lambda v: v.tolist())) == read("psr-intervals")
    zero = dict(cm=np.zeros((6, 7), int))
    empty = precision({"patient": {"36": dict(previous=zero, adaptive=zero)}}, "36", draws=10)
    assert empty["interval"] is None and empty["valid"] == 0


def test_stability_includes_every_eligible_patient():
    rows = read("psr-results")["records"]
    rows["challenge"] = read("psr-challenge")["records"]
    audit = read("psr-stability")
    for role, records in rows.items():
        expected = {k for k, r in records.items() if r["unstable"] and r["anchors"] >= 60}
        assert expected == set(audit[role])
        for k, v in audit[role].items():
            assert v["even"]["n"] + v["odd"]["n"] == v["all"]["n"] == records[k]["anchors"]
            assert v["all"]["coherence"] == pytest.approx(records[k]["coherence"], abs=1e-6)
            assert all(-1.000001 <= entry["coherence"] <= 1.000001 for entry in v.values())
    assert all(v["coherence"] < 0.6 for v in audit["development"]["p03956"].values())
    near = audit["held"]["p05267"]
    assert near["all"]["coherence"] < 0.6 < min(near["odd"]["coherence"], near["even"]["coherence"])
