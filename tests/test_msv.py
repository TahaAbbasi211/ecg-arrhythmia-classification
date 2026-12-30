"""Multiscale timing, uncertainty gating and per-patient replay checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.msv_cache import development, held
from scripts.msv_data import selection, previous, rank
from scripts.msv_report import report, table, sources
from scripts.msv_review import review
from scripts.pim_model import settings
from scripts.verify_assets import digest
from src.msv import scales
from src.msv_policy import repaired, merge, decide, evaluate
from src.research import REPORT


def signal_grid(n=120):
    a = {
        k: np.full(n, v)
        for k, v in dict(
            safe=True,
            band0=6.0,
            band1=8.0,
            band2=7.0,
            jitter=0.008,
            pre=0.45,
            post=1.0,
            ratio=0.31,
            corr=-0.6,
            support=35,
            neighbors=6,
            call=2,
            height=0.68,
            steep=0.80,
            existing=-1,
            available=True,
            mv=0.84,
            pv=0.76,
            ms=0.01,
        ).items()
    }
    a.update(q=np.arange(1, n + 1) * 360, seeds=110, center=0.46, mad=0.02)
    return a


def test_scale_position_and_gain_invariance():
    fs = 250
    x = np.arange(fs * 20) / fs
    clean = np.exp(-(((x - np.rint(x)) / 0.018) ** 2))
    q = np.arange(1, 20) * 360
    a, shape = scales(clean, fs, q)
    b, doubled = scales(2 * clean, fs, q)
    np.testing.assert_allclose(shape, doubled, atol=1e-10)
    np.testing.assert_allclose(b["height"], 2 * a["height"])
    assert all((a[f"band{i}"] > 2).all() for i in range(3))
    assert np.max(a["jitter"]) < 0.05


def test_remove_weak_boundaries_without_deleting_events():
    a = signal_grid()
    a["q"][1::2] = a["q"][::2] + 90
    a["height"][1::2] = 0.1
    original = a["q"].copy()
    ratios = repaired(a, 0.42, 21)
    assert (ratios[0, 6:-6:2] == 1).all()
    assert not ratios[:, 1::2].any()
    np.testing.assert_equal(a["q"], original)


def test_rr_vote_and_artifact_mask():
    a = signal_grid()
    a.update(seeds=0, center=0, mad=0)
    a["q"][50] -= 145
    a["q"][51:] -= 72
    for k, v in dict(corr=0.99, call=0, height=1.0, steep=1.0).items():
        a[k][:] = v
    result = decide(a)
    assert result["s"][50] and result["votes"][50] == 3
    a["safe"][50] = False
    assert not decide(a)["s"].any()


def test_override_needs_sustained_alternation_and_local_support():
    a = signal_grid()
    a["existing"][0] = 1
    a["available"][0] = False
    assert decide(a)["override"][0]
    a["neighbors"][0] = 1
    assert not decide(a)["v"][0]
    a["neighbors"][:] = 1
    assert not decide(a)["dense"]
    assert not decide(a)["v"][0]


def test_short_pair_needs_both_verified_complexes():
    a = signal_grid()
    a["post"][45] = 0.32
    a["pre"][46] = 0.32
    a["ratio"][45] = 0.58
    a["ratio"][46] = 0.24
    assert decide(a)["pairs"].sum() == 2
    a["band0"][46] = 0.1
    assert not decide(a)["pairs"].any()


def test_disagreement_and_jitter_force_abstention():
    a = signal_grid()
    a["neighbors"][:] = 0
    a["pv"][0] = 0.51
    a["jitter"][1] = 0.08
    a["support"][2] = 2
    a["safe"][3] = False
    result = decide(a)
    assert result["raw_v"][0] and not result["v"][:4].any()
    assert result["v"][4:].all()


def test_no_change_to_previous_n_f_or_competing_peaks():
    a = dict(
        q=np.array([100, 300, 500, 700, 780]), p=np.array([100, 300, 500]), pred=np.array([0, 3, 4])
    )
    m = np.zeros(5, bool)
    for i in (0, 1):
        with pytest.raises(ValueError):
            merge(a, m, np.arange(5) == i)
    with pytest.raises(ValueError):
        merge(a, m, np.arange(5) >= 3)
    with pytest.raises(ValueError):
        merge(a, ~m, ~m)
    peaks, pred = merge(a, np.arange(5) == 2, np.arange(5) == 3)
    np.testing.assert_equal(peaks, [100, 300, 500, 700])
    np.testing.assert_equal(pred, [0, 3, 1, 2])


def test_fallback_and_development_exclusion():
    a = dict(p=np.array([100]), pred=np.array([3]), q=np.empty(0, int))
    grids, decision = evaluate(a)
    assert not decision
    for p, pred in grids.values():
        np.testing.assert_equal(p, a["p"])
        np.testing.assert_equal(pred, a["pred"])
    for role in ("train", "calibration"):
        who = settings()["model"]["roles"][role][0]
        with pytest.raises(ValueError, match="Development participant"):
            list(review(np.zeros(50), 250, "icentia-" + who))


def test_independent_selection_and_complete_yields():
    m = selection()
    assert rank(m["counts"]) == m["arms"]
    assert list(m["records"]) == list(m["arms"])
    assert not set(previous()) & set(m["counts"])
    hashes = [v["dat"] for v in [*previous().values(), *m["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    assert set(m["yield"]) == set(m["records"])
    for r in m["yield"].values():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])


def test_target_breakdown():
    r = read("msv-results")["records"]["development"]["p02833"]
    assert r["grid_truth"][2] == 1450 and r["dense"]
    m = r["36"]
    assert m["previous"]["cm"][2] == [0, 70, 0, 0, 282, 1098, 0]
    assert m["preserve_s"]["cm"][2][2] == 1380
    assert m["adaptive"]["cm"][2][2] == 1450
    assert m["adaptive"]["cm"][0][2] == 1


def test_reproduce_all_patient_counts():
    d = read("msv-results")
    assert sources() == d["sources"]
    assert table(d["records"]) == (REPORT / "msv-patients.csv").read_text()
    old = {k: r for group in read("pim-followup")["records"].values() for k, r in group.items()}
    for role, keys in (("held", held()), ("development", development())):
        records = d["records"][role]
        assert list(records) == keys
        for k, r in records.items():
            for t in ("36", "54"):
                m = r[t]
                if k in old:
                    assert m["previous"]["cm"] == old[k][t]["adaptive"]["cm"]
                a = np.array(m["previous"]["cm"])
                for key in ("proposals", "preserve_s", "adaptive"):
                    b = np.array(m[key]["cm"])
                    np.testing.assert_equal(a[:, [0, 3, 6]], b[:, [0, 3, 6]])
                    np.testing.assert_equal(a[:4].sum(1), b[:4].sum(1))
                    assert (b[:, 2] >= a[:, 2]).all()
                    if key == "preserve_s" or not r["dense"]:
                        assert (b[:, 1] >= a[:, 1]).all()
    groups = dict(
        d["records"],
        other_development={k: r for k, r in d["records"]["development"].items() if k != "p02833"},
    )
    for key, rows in groups.items():
        assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == d["groups"][key]


def test_f_positive_controls():
    data = read("msv-controls")
    assert all(digest(Path(k)) == v for k, v in data["sources"].items())
    assert len(data["records"]) == 4
    for t in ("36", "54"):
        before, after = [
            sum(np.array(r[t][k]) for r in data["records"].values()) for k in ("previous", "adaptive")
        ]
        assert before[3].sum() == 134
        np.testing.assert_equal(before[:, [0, 3]], after[:, [0, 3]])


def test_secondary_peak_can_mask_a_tall_ventricular_proposal():
    from src.msv_consensus import expansion

    a = signal_grid()
    a["q"][50] = a["q"][49] + 162
    a["q"][51] = a["q"][50] + 90
    a["height"][51] = 0.22
    a["height"][50] = 2.15
    a["steep"][50] = 0.62
    a["post"][50] = 0.25
    a["pv"][50] = 0.41
    assert expansion(a)[50]
    a["height"][51] = 0.8
    assert not expansion(a)[50]


def test_all_votes_needed_for_new_s():
    from src.msv_consensus import consensus

    a = signal_grid()
    a.update(p=np.empty(0, int), pred=np.empty(0, int), seeds=0, center=0, mad=0)
    a["q"][50] -= 145
    a["q"][51:] -= 72
    for k, v in dict(corr=0.99, call=0, height=1.0, steep=1.0).items():
        a[k][:] = v
    assert consensus(a)[1]["s"][50]
    a["height"][50] = 1.20
    assert decide(a)["s"][50] and not consensus(a)[1]["s"][50]


def test_confirmation_is_disjoint_and_ranked():
    from scripts.msv_repeat import cohort, rank as repeat_rank

    data = cohort()
    assert repeat_rank(selection()) == data["arms"]
    assert list(data["arms"]) == list(data["records"])
    assert set(data["records"]) == set(data["yield"])
    seen = {**previous(), **selection()["records"]}
    assert not set(seen) & set(data["records"])
    hashes = [v["dat"] for v in [*seen.values(), *data["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    for r in data["yield"].values():
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])


def test_confirmed_coverage_archive():
    from scripts.msv_repeat import cohort
    from scripts.msv_followup import sources as follow_sources

    d = read("msv-followup")
    assert d["sources"] == follow_sources()
    assert table(d["records"]) == (REPORT / "msv-followup.csv").read_text()
    first = read("msv-results")["records"]
    assert set(d["records"]["confirmation"]) == {k for k, r in cohort()["yield"].items() if r["sparse"]}
    for role, rows in d["records"].items():
        assert json.loads(json.dumps(report(rows), default=lambda v: v.tolist())) == d["groups"][role]
        for k, r in rows.items():
            for t in ("36", "54"):
                if role in first:
                    assert first[role][k][t]["adaptive"] == r[t]["initial"]
                old, initial, current = [
                    np.array(r[t][name]["cm"]) for name in ("previous", "initial", "adaptive")
                ]
                np.testing.assert_equal(old[:, [0, 3, 6]], current[:, [0, 3, 6]])
                np.testing.assert_equal(old[:4].sum(1), current[:4].sum(1))
                assert (current[:, 2] >= initial[:, 2]).all()
                if not r["dense"]:
                    assert (current[:, 1] >= old[:, 1]).all()
    assert d["records"]["development"]["p02833"]["36"]["adaptive"]["cm"][2][2] == 1450


def test_joint_screen_separation():
    from scripts.msv_joint import joint, prior, rank as joint_rank

    data = joint()
    assert not (set(selection()["counts"]) | set(prior())) & set(data["counts"])
    assert list(data["records"]) == joint_rank(data["counts"])
    available = sum(min(v.values()) > 0 for v in data["counts"].values())
    assert len(data["records"]) == min(80, available)
    hashes = [v["dat"] for v in [*prior().values(), *data["records"].values()]]
    assert len(hashes) == len(set(hashes))
    assert set(data["records"]) == set(data["yield"])
    for k, r in data["yield"].items():
        assert min(data["counts"][k].values()) > 0
        assert r["sparse"] == (r["raw"] * 60 * r["fs"] < 10 * r["samples"])


def test_joint_results():
    from scripts.msv_joint import joint, sources as joint_sources

    data = read("msv-joint")
    assert data["sources"] == joint_sources()
    records = data["records"]
    assert table(dict(joint=records)) == (REPORT / "msv-joint.csv").read_text()
    assert set(records) == {k for k, r in joint()["yield"].items() if r["sparse"]}
    assert json.loads(json.dumps(report(records), default=lambda v: v.tolist())) == data["group"]
    for r in records.values():
        for t in ("36", "54"):
            old, new = [np.array(r[t][key]["cm"]) for key in ("previous", "adaptive")]
            np.testing.assert_equal(old[:, [0, 3, 6]], new[:, [0, 3, 6]])
            np.testing.assert_equal(old[:4].sum(1), new[:4].sum(1))
            assert (new[:, 2] >= old[:, 2]).all()
            if not r["dense"]:
                assert (new[:, 1] >= old[:, 1]).all()
