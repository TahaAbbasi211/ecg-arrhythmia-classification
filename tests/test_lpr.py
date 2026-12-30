"""Local RR, adaptive templates, isolated S and exact archive checks."""

from pathlib import Path
import json
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.lpr_cache import development, held
from scripts.lpr_data import previous, selection, rank
from scripts.lpr_repeat import cohort, remaining
from scripts.lpr_report import groups, sources, table
from scripts.lpr_followup import sources as follow_sources
from scripts.lpr_review import review
from scripts.verify_assets import digest
from src.lpr import local_templates, rhythm, waves
from src.lpr_isolated import policy
from src.research import REPORT


def example():
    old = np.array([0, 1, 2, 3, 4, 6])
    fields = dict(
        recent=0.77,
        future=0.76,
        rr=0.6,
        ratio=0.64,
        repeats=0.0,
        support=30,
        agreement=0.97,
        stability=0.96,
        minimum=-0.4,
        maximum=-0.25,
        gain=1.6,
        l=0.75,
        r=1.15,
        after=1.0,
        prev=1.0,
        mad=0.02,
        valid=True,
        high=True,
        call=1,
        ms=0.85,
        mv=0.003,
        pv=0.01,
        height=1.0,
        steep=1.0,
        corr=0.99,
    )
    return dict(
        p=360 * np.arange(len(old)),
        baseline=old,
        pred=old.copy(),
        dense=False,
        **{k: np.full(len(old), v) for k, v in fields.items()},
    )


def test_independent_templates_leave_query_out():
    p = 360 * np.arange(41)
    w = np.tile([1.0, 0.0], (41, 1))
    w[20] = [0.0, 1.0]
    a = local_templates(p, w, np.ones(len(p)), p >= 0, p == p[20])
    np.testing.assert_allclose(a[:, 20], [1, 1, 0, 0, 1, 32])
    w[21:] = [0.0, 1.0]
    a = local_templates(p, w, np.ones(len(p)), p >= 0, p == p[20])
    np.testing.assert_allclose(a[:, 20], [0, 1, 0, 1, 1, 32])


def test_one_sided_or_remote_anchors_are_insufficient():
    p = 360 * np.arange(41)
    w = np.tile([1.0, 0.0], (41, 1))
    assert not local_templates(p, w, np.ones(len(p)), p >= 0, p == p[5]).any()
    p[21:] += 360 * 100
    assert not local_templates(p, w, np.ones(len(p)), p >= 0, p == p[20]).any()
    assert not local_templates(p, w, np.zeros(len(p)), p >= 0, p >= 0).any()


def test_pre_qrs_flat_and_invalid_inputs():
    p = np.array([360, 720])
    w, norm = waves(np.zeros(3000), 250, p)
    assert not w.any() and not norm.any()
    with pytest.raises(ValueError):
        waves(np.full(3000, np.nan), 250, p)


def test_rr_excludes_artifact_and_has_no_wrap():
    p = 360 * np.arange(70)
    q = np.sort(np.r_[p, p[30] + 72])
    b = dict(q=q, safe=np.isin(q, p), height=np.ones(len(q)), band1=np.full(len(q), 4.0))
    before, after, count, _, ratio = rhythm(q, b)
    assert before[0] == after[-1] == 0
    assert before[30] == after[30] == ratio[30] == 1
    assert before[31] == after[31] == ratio[31] == 0
    assert not count.any()
    assert not rhythm(p, dict(q=np.empty(0, int))).any()


def test_local_repetition():
    p = np.cumsum(np.tile([360, 240, 420], 30))
    b = dict(q=p, safe=p > 0, height=np.ones(len(p)), band1=np.full(len(p), 4.0))
    before, after, count, triplet, ratio = rhythm(p, b)
    assert before[40] < 0.8 and after[40] < 0.8
    assert count[40] == 8 and triplet[40] and ratio[40] == pytest.approx(240 / 420)


def test_isolated_recovery_protects_events_and_original_arrays():
    a = example()
    grids, d = policy(a)
    np.testing.assert_equal(grids["adaptive"][0], a["p"])
    np.testing.assert_equal(grids["initial"][1], [0, 1, 2, 3, 4, 6])
    np.testing.assert_equal(grids["adaptive"][1], [0, 1, 2, 3, 1, 6])
    np.testing.assert_equal(a["baseline"], [0, 1, 2, 3, 4, 6])
    assert d["extra"].sum() == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("repeats", 1),
        ("valid", False),
        ("support", 11),
        ("agreement", 0.92),
        ("stability", 0.85),
        ("maximum", 0.76),
        ("gain", 3),
        ("future", 0.0),
        ("prev", 0.8),
        ("mad", 0.04),
        ("ms", 0.8),
        ("pv", 0.06),
        ("mv", 0.02),
        ("pred", 1),
    ],
)
def test_uncertain_or_previously_suppressed_events_not_recovered(key, value):
    a = example()
    a[key][4] = value
    np.testing.assert_equal(policy(a)[0]["adaptive"][1], a["baseline"])


def test_initial_route_is_not_counted_twice():
    a = example()
    a["minimum"][4] = 0.15
    a["maximum"][4] = 0.25
    a["gain"][4] = 1.0
    grids, d = policy(a)
    assert grids["adaptive"][1][4] == grids["initial"][1][4] == 1
    assert d["recover"].sum() == 1 and not d["extra"].any()


def test_repaired_regular_beat_only_suppressed_when_stable():
    a = example()
    for name in ("recent", "future", "l", "minimum", "maximum"):
        a[name][1] = 0.97
    assert policy(a)[0]["adaptive"][1][1] == 4
    a["stability"][1] = 0.79
    assert policy(a)[0]["adaptive"][1][1] == 1
    a["dense"] = True
    np.testing.assert_equal(policy(a)[0]["adaptive"][1], a["baseline"])


def test_borderline_short_long_recurrence():
    a = example()
    for k, v in a.items():
        if isinstance(v, np.ndarray):
            a[k] = np.repeat(v[1], 16)
    a["p"] = 360 * np.arange(16)
    for k, v in dict(ratio=0.69, repeats=4, minimum=0.7, maximum=0.8).items():
        a[k][:] = v
    a["recent"][0] = 0.69
    a["minimum"][1] = 0.1
    grids, d = policy(a)
    assert d["repeated"] and d["suppress"].sum() == 14
    assert (grids["adaptive"][1][:2] == 1).all()
    a["ratio"][:] = 0.6
    assert not policy(a)[1]["suppress"].any()


def test_invalid_inputs():
    a = example()
    a["p"][2] = a["p"][1]
    with pytest.raises(ValueError, match="Invalid timeline"):
        policy(a)
    with pytest.raises(ValueError, match="Invalid patient"):
        list(review(np.zeros(3000), 250, "invalid"))


def test_independent_screens():
    data = selection()
    repeat = cohort()
    assert rank(data["counts"]) == data["arms"]
    assert set(data["arms"]) == set(data["records"])
    assert list(repeat["records"]) == remaining()
    all_ids = set(previous())
    hashes = [r["dat"] for r in previous().values()]
    for manifest in (data, repeat):
        assert not all_ids & set(manifest["records"])
        all_ids.update(manifest["records"])
        hashes.extend(r["dat"] for r in manifest["records"].values())
        assert set(manifest["records"]) == set(manifest["yield"])
        for r in manifest["yield"].values():
            assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])
    assert len(set(hashes)) == len(hashes)


@pytest.mark.parametrize("follow", [False, True])
def test_archives(follow):
    data = read("lpr-followup" if follow else "lpr-results")
    rows = data["records"]
    assert data["sources"] == (follow_sources() if follow else sources())
    name = "lpr-followup.csv" if follow else "lpr-patients.csv"
    assert table(rows) == (REPORT / name).read_text()
    assert json.loads(json.dumps(groups(rows), default=lambda v: v.tolist())) == data["groups"]
    dev = development()
    assert set(rows["development"]) == set(dev)
    assert set(rows["revision" if follow else "held"]) == set(held())
    if follow:
        assert set(rows["held"]) == {k for k, r in cohort()["yield"].items() if r["sparse"]}
        first = read("lpr-results")["records"]
    for role, records in rows.items():
        for k, r in records.items():
            for t in ("36", "54"):
                old, new = [np.array(r[t][n]["cm"]) for n in ("previous", "adaptive")]
                if k in dev:
                    np.testing.assert_equal(old, dev[k][t]["adaptive"]["cm"])
                if follow and role != "held":
                    original = first["held" if role == "revision" else role][k]
                    assert r[t]["initial"] == original[t]["adaptive"]
                np.testing.assert_equal(old[:, [0, 2, 3, 5, 6]], new[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(old.sum(1), new.sum(1))
                assert (
                    r[t]["adaptive"]["calls"][0] - r[t]["previous"]["calls"][0]
                    == r["recoveries"] - r["abstentions"]
                )
    for t in ("36", "54"):
        target = rows["development"]["p02571"][t]
        assert target["previous"]["cm"][0][1] == 118 and target["adaptive"]["cm"][0][1] == 81
        assert target["previous"]["cm"][1][1] == target["adaptive"]["cm"][1][1] == 91
        assert rows["development"]["p02833"][t]["adaptive"]["cm"][2][2] == 1450
        assert np.array(rows["development"]["p03956"][t]["adaptive"]["cm"])[:, 1].sum() == 0


def test_incart_replay():
    data = read("lpr-controls")
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    assert len(data["records"]) == 4
    for t in ("36", "54"):
        assert sum(sum(r[t]["previous"][3]) for r in data["records"].values()) == 134
        for r in data["records"].values():
            old, new = [np.array(r[t][n]) for n in ("previous", "adaptive")]
            np.testing.assert_equal(old[:, [0, 2, 3, 5, 6]], new[:, [0, 2, 3, 5, 6]])


def test_event_audit_matches_each_confusion_column():
    import csv
    from collections import defaultdict

    records = read("lpr-followup")["records"]
    events = defaultdict(list)
    with (REPORT / "lpr-events.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            role, k = row["sample"], row["patient"]
            assert k in records[role]
            assert (row["before"], row["after"]) in {("X", "S"), ("S", "X")}
            assert row["route"] in {"regular", "borderline", "isolated", "changed"}
            events[role, k].append(row)
    for role, rows in records.items():
        for k, r in rows.items():
            changes = events[role, k]
            assert len({v["peak_360hz"] for v in changes}) == len(changes)
            assert sum(v["after"] == "X" for v in changes) == r["abstentions"]
            assert sum(v["after"] == "S" for v in changes) == r["recoveries"]
            assert sum(v["route"] == "isolated" for v in changes) == r["extra"]
            for t, ms in (("36", 100), ("54", 150)):
                delta = np.zeros(6, int)
                for v in changes:
                    j = "NSVFQU".index(v[f"reference_{ms}ms"])
                    if j != 4:
                        delta[j] += 1 if v["after"] == "S" else -1
                old, new = [np.array(r[t][n]["cm"])[:, 1] for n in ("previous", "adaptive")]
                np.testing.assert_equal(delta, new - old)
    for role, rows in read("lpr-stability").items():
        assert set(rows) == {k for k in records[role] if events[role, k]}
        for k, r in rows.items():
            peaks = {int(v["peak_360hz"]) for v in events[role, k]}
            assert r["changed"] == len(peaks)
            assert set(r["reverted"]) <= peaks
            assert r["insufficient"] <= len(r["reverted"])
