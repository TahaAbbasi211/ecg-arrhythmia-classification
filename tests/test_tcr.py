"""Audit temporal masking, calibration roles, selective errors and recording tails."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.pbd_extra import FILE as HOURS, FIRST, SECOND, THIRD
from scripts.tcr_report import report
from scripts.tcr_sensitivity import compare
from scripts.tcr_review import audit
from scripts.tcr_tail import FILE
from scripts.tcr_train import protocol, encoder
from scripts.verify_assets import digest
from src.tcr_context import sequence, support
from src.tcr import neighbours, embed, cutoff, design
from src.tcr_guard import consensus


def test_temporal_features_ignore_center_code_and_removed_peaks():
    p = np.arange(80) * 300
    keep = np.ones(len(p), bool)
    prior = np.zeros(len(p), int)
    before = sequence(p, keep, prior)
    prior[20] = 2
    after = sequence(p, keep, prior)
    np.testing.assert_array_equal(before[20], after[20])
    assert not np.array_equal(before[19], after[19])
    keep[20] = False
    after = sequence(p, keep, prior)
    p[20] += 10
    np.testing.assert_array_equal(after, sequence(p, keep, prior))
    with pytest.raises(ValueError):
        sequence(p[::-1], keep, prior)


def test_reference_neighbours_exclude_anchor_in_both_directions():
    p = np.arange(30) * 300
    codes = np.zeros(30, int)
    codes[10] = 1
    seq = sequence(p, np.ones(len(p), bool), codes)
    pos = np.array([10])
    v = support(p, codes, seq, pos)
    assert v[0, 1] == v[0, 4] == v[0, 6] == 0
    z, h = embed(seq, encoder())
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1)
    np.testing.assert_allclose(h.sum(1), 1)
    assert neighbours(z, codes, pos)[0, 1] == 0
    codes[12] = 1
    v = support(p, codes, seq, pos)
    assert v[0, 1] == 0 and v[0, 4] > 0 and v[0, 6] == 1


def test_patient_maximum_and_abstention():
    people = [str(i) for i in range(41)]
    u = np.array(["1", "1", "2"])
    y = np.array([2, 0, 1])
    s = np.array([0.78, 0.82, 0.96])
    data = cutoff(people, u, y, s)
    assert data["limit"] == 0.82 and data["rank"] == 41 and data["maxima"]["2"] == 0
    assert cutoff(people[:20], u, y, s)["limit"] == 1
    with pytest.raises(ValueError):
        cutoff(people[2:], u, y, s)


def test_calibration_and_veto():
    a = dict(x=np.zeros((3, 65)), votes=np.zeros((3, 8)), prob=np.full(3, 0.8))
    h = np.tile([0, 0.9, 0.1, 0, 0.9, 0.1], (3, 1))
    score = np.full(3, 0.85)
    no_support = design(a, h)
    a["x"][:, 63] = 0.1
    assert not np.allclose(no_support, design(a, h))
    a["prob"][0] = 0.1
    assert consensus(a, h, score, score, False).tolist() == [0, 1, 1]
    h[2, 4] = np.nan
    with pytest.raises(ValueError):
        consensus(a, h, score, score, True)


def test_splits_and_untouched_tail_intervals():
    cfg = read("tcr-frozen")
    split = protocol()
    assert cfg["protocol"] == split
    assert [len(split[k]) for k in ("fit", "calibration", "risk", "held", "target")] == [
        95,
        42,
        41,
        222,
        1,
    ]
    assert set(cfg["risk"]["maxima"]) == set(split["risk"])
    assert cfg["risk"]["limit"] == max(cfg["risk"]["maxima"].values())
    for key in ("fit", "calibration", "risk"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[key][0]))
    rows = json.loads(FILE.read_text())
    assert len(rows) == 6 and set(rows) <= set(split["held"])
    assert sum((r["end"] - r["start"]) / r["fs"] for r in rows.values()) == 188 * 60
    for name, row in rows.items():
        hour = row["fs"] * 3600
        assert row["start"] % hour == 0 and 0 < row["end"] - row["start"] < hour
        prior = [v for v in json.loads(HOURS.read_text()).values() if v["person"] == name]
        for path in (FIRST, SECOND, THIRD):
            prior.append(json.loads(path.read_text())[row["db"] + "-" + row["key"]])
        assert all(r["start"] + r["size"] <= row["start"] for r in prior)


def test_paired_archive_and_calibration_results():
    saved = read("tcr-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("tcr-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for cohort in groups.values():
        for row in cohort.values():
            new = row["full"]
            assert new["wrong"] == new["lost_v"] == new["window_regressions"] == new["regressions"] == 0
            assert row["before"]["V"]["recall"] == new["V"]["recall"]
            for key in ("N", "F"):
                assert row["before"][key] == new[key]
    for t in ("36", "54"):
        assert groups["target"][t]["full"]["s_as_v"] == 40
        assert groups["held"][t]["full"]["correct"] == 10
        assert groups["held"][t]["full"]["helped"] == 4
    assert groups["held"]["36"]["locked"]["wrong"] == 1
    assert groups["target"]["36"]["recurrent"]["wrong"] == 2
    assert groups["tail"]["36"]["candidate_s"] == 0
    for k, data in saved["reliability"].items():
        assert sum(data["counts"]) == groups[k]["36"]["candidates"]
        for mode, metrics in data["patient_metrics"].items():
            summary = data["scores"][mode]
            brier, bias, ece = np.asarray(metrics).T
            assert np.mean(brier) == pytest.approx(summary["brier"])
            assert np.mean(np.abs(bias)) == pytest.approx(summary["mean_abs_bias"])
            assert np.mean(ece) == pytest.approx(summary["mean_patient_ece"])


def test_coverage_counts_unique_people_and_sparse_groups():
    saved = read("tcr-sensitivity")
    for path, sha in saved.pop("sources").items():
        assert digest(Path(path)) == sha
    result = compare(read("mve-summary"), read("tcr-summary"))
    assert json.loads(json.dumps(result, default=lambda v: v.tolist())) == saved
    assert len(result["coverage"]) == 6
    np.testing.assert_array_equal(np.sum(list(result["coverage"].values()), axis=0), [9, 10])
    groups = result["groups"]["held"]["mixed"]
    assert groups["1"]["groups"] == 176
    assert groups["10"]["groups"] == 117
    assert groups["10"]["mean"][0] > 0
