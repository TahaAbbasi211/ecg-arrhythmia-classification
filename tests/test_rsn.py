"""Research-only single-lead rescue and independent patient replay."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.cpa_quality import centers
from scripts.rsn_metrics import measure
from scripts.rsn_report import groups, summarize, sources
from scripts.verify_assets import digest
from src.research import REPORT
from src.rsn import normalize, eligible, verify, isolated, artifact_clusters, timelines


def test_review_rejects_reused_subjects_and_invalid_inputs():
    from scripts.rsn_review import review

    for patient in ("mitdb-100", "UNKNOWN", "mghdb-mgh229", "mitdb-"):
        with pytest.raises(ValueError):
            list(review(signal(), 250, patient))
    with pytest.raises(ValueError):
        list(review(signal(), 250, "other-new", "unknown"))
    with pytest.raises(ValueError):
        list(review(np.ones((3000, 2)), 250, "other-new"))


def test_incart_controls():
    data = json.loads((REPORT / "rsn-controls.json").read_text())
    assert all(digest(Path(k)) == h for k, h in data["sources"].items())
    assert len(data["records"]) == 4
    for r in data["records"].values():
        assert r["reference"][3] >= 10
        assert not r["native"]["active"] and r["impulses"]["active"]
        for condition in ("native", "impulses"):
            for t in ("36", "54"):
                grids = r[condition][t]
                for name in ("targeted", "selective"):
                    a, b = [np.array(grids[k]["cm"]) for k in ("original", name)]
                    np.testing.assert_array_equal(a[:, [0, 2, 3]], b[:, [0, 2, 3]])
                    np.testing.assert_array_equal(b[:4].sum(1), r["reference"][:4])


def signal():
    t = np.arange(250 * 60) / 250
    x = 0.02 * np.sin(2 * np.pi * t / 3) + np.exp(-0.5 * ((t % 1 - 0.5) / 0.018) ** 2)
    x[125:2125:250] = 400
    return x


def test_recover_after_impulses():
    x = signal()
    clean, veto = normalize(x, 250)
    p = centers(x, 250)
    q = centers(clean, 250)
    assert len(q) > 40 and len(q) > len(p)
    assert veto[125] and not veto[3000]
    a = verify(clean, veto, 250, q)
    assert (a["safe"] & (a["contrast"] > 3) & (a["votes"] >= 5)).sum() > 35
    assert not verify(clean, veto, 250, np.array([180]))["safe"][0]
    shifted, mask = normalize(3 * x - 7, 250)
    np.testing.assert_allclose(shifted, clean, atol=1e-10)
    np.testing.assert_array_equal(mask, veto)


def test_validation_and_sparse_gate():
    for x, fs in [
        (signal(), 80),
        (np.ones(100), 250),
        (np.zeros((3000, 2)), 250),
        (np.full(5000, np.nan), 250),
    ]:
        with pytest.raises(ValueError):
            normalize(x, fs)
    flat, veto = normalize(np.zeros(3000), 250)
    assert not flat.any() and not eligible(0, len(flat), 250, veto)
    _, veto = normalize(signal(), 250)
    assert eligible(9, 15000, 250, veto)
    assert not eligible(10, 15000, 250, veto)
    assert not eligible(0, 15000, 250, np.zeros(15000, bool))
    assert not len(verify(flat, veto, 250, np.array([], int))["votes"])


def test_protect_entire_competition_component():
    p = np.array([100, 208, 300, 600, 700, 1100])
    pred = np.array([4, 4, 2, 4, 4, 4])
    veto = np.array([1, 1, 1, 1, 1, 0], bool)
    assert artifact_clusters(p, pred, veto).tolist() == [False, False, False, True, True, False]
    assert isolated(np.array([408, 409, 491, 492]), p).tolist() == [False, True, True, False]
    assert isolated(p, np.empty(0, int)).all()


def test_selective_calls_require_shape_timing_and_separation():
    q = np.arange(1, 32) * 360
    q[15] -= 144
    pred = np.zeros(len(q), int)
    pred[[15, 20]] = 1
    a = dict(
        p=np.empty(0, int),
        pred=np.empty(0, int),
        old_veto=np.empty(0, bool),
        q=q,
        calls=pred,
        safe=np.ones(len(q), bool),
        contrast=np.full(len(q), 6.0),
        concentration=np.ones(len(q)),
        votes=np.full(len(q), 12),
        amplitude=np.ones(len(q)),
    )
    out = timelines(a)
    assert out["targeted"][0].tolist() == [q[15]]
    assert out["targeted"][1].tolist() == [1]
    assert np.sum(out["selective"][1] == 4) == len(q) - 1
    a["safe"][15] = False
    assert not len(timelines(a)["targeted"][0])
    a.update(p=np.array([q[15] + 108]), pred=np.array([2]), old_veto=np.array([True]))
    a["safe"][15] = True
    assert timelines(a)["targeted"][1].tolist() == [2]


def test_missing_unknown_and_uncovered_extras():
    p = np.array([10, 100, 150, 300, 1500])
    times = np.array([100, 300, 550])
    m = measure(p, times, np.array([0, 4, 1]), 36, np.array([0, 0, 1, 2, 1]))
    assert m["matches"].tolist() == [1, 0, 0, 0, 1]
    assert m["outside"] == 2 and m["unmatched"] == 3
    assert m["cm"][5, 1] == 1 and m["cm"][1, 5] == 1 and m["cm"][:, 2].sum() == 0
    with pytest.raises(ValueError):
        measure(p[::-1], times, np.array([0, 4, 1]), 36)


def test_disjoint_raw_files_and_strata():
    cohorts = groups()
    assert [len(g) for g in cohorts.values()] == [92, 80, 32]
    assert set(cohorts["consecutive"]) == {f"p{i:05}" for i in range(480, 560)}
    from scripts.rsn_stress import FILE

    counts = json.loads(FILE.read_text())["screened"]
    assert sorted(counts, key=lambda k: (-counts[k], k))[:32] == list(cohorts["enriched"])
    ids = [k for g in cohorts.values() for k in g]
    hashes = [r.get("hashes", r)["dat"] for g in cohorts.values() for r in g.values()]
    assert len(set(ids)) == len(set(hashes)) == 204


def test_archived_patient_scores():
    file = REPORT / "rsn-records.json"
    archived = json.loads((REPORT / "rsn-summary.json").read_text())
    assert archived["records"] == digest(file)
    assert sources() == archived["sources"]
    rows = json.loads(file.read_text())
    assert set(rows) == set().union(*groups().values())
    rebuilt = summarize(rows)
    assert json.loads(json.dumps(rebuilt, default=lambda v: v.tolist())) == archived["groups"]
    for row in rows.values():
        for t in ("36", "54"):
            data = row[t]
            for name in ("targeted", "selective"):
                new = data.get(name, data["original"])
                assert new["cm"][1][1] >= data["original"]["cm"][1][1]
                for i in range(4):
                    assert sum(new["cm"][i]) == row["reference"][i]
