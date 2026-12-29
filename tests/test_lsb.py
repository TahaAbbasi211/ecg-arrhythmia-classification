"""Cross-fitted prevalence, prototype vetoes and paired archive integrity."""

import json
from pathlib import Path
import numpy as np
import pytest
from src.lsb import shift, update, verify, evaluate
from scripts.lsb_report import report, summary
from scripts.lsb_train import protocol
from scripts.lsb_review import audit
from scripts.dro_report import read
from scripts.verify_assets import digest


def test_prevalence_excludes_entire_query_fold():
    p = np.full((7, 6), 1 / 6)
    source = p[0].copy()
    p[3] = np.eye(6)[1]
    result = shift(p, source, 32)
    np.testing.assert_allclose(result[0], source)
    assert result[1, 1] > source[1]
    np.testing.assert_allclose(shift(p[:1], source, 32), p[:1])
    assert shift(p[:0], source, 32).shape == (0, 6)
    with pytest.raises(ValueError):
        shift(p, np.zeros(6), 32)


def test_rr_pseudo_counts_preserve_other_classes_and_saturate():
    p = np.full((4, 6), 1 / 6)
    v = np.zeros((4, 8))
    v[:, 6] = [0, 12, 120, 0]
    v[3, 7] = 120
    q = update(p, v, 16)
    np.testing.assert_allclose(q[:, [0, 3, 4, 5]], p[:, [0, 3, 4, 5]])
    np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_allclose(q[1], q[2])
    assert q[1, 1] > q[0, 1] > q[3, 1]
    v[0, 6] = np.nan
    with pytest.raises(ValueError):
        update(p, v, 16)


def test_robust_prototypes_and_anchor_veto_ignore_outcomes():
    n = 4
    x = np.full((n, 65), 0.5)
    x[:, [19, 32, 45, 54]] = 0.1
    x[1, 19] = 1
    x[2, [19, 32]] = 1
    bank = np.ones((n, 12))
    bank[3, 7] = 0
    assert (verify(x) > 0).tolist() == [True, True, False, True]
    a = dict(
        prob=np.eye(6)[[1] * n],
        v=np.zeros((n, 8)),
        x=x,
        bank=bank,
        conflict=np.zeros(n, bool),
        idx=np.arange(n),
        keep=np.ones(n, bool),
        prior=np.full(n, 2),
    )
    cfg = dict(source=np.full(6, 1 / 6), strength=32, beta=16, limit=0)
    for label in (0, 1, 2):
        a["y"] = np.full(n, label)
        policies, stats = evaluate(a, cfg)
        assert policies["full"].tolist() == [1, 1, 2, 2]
        assert stats["route"].tolist() == [1, 1, 3, 3]
        assert (a["prior"] == 2).all()
    a["prior"][0] = 0
    with pytest.raises(ValueError):
        evaluate(a, cfg)


def test_frozen_inputs_and_rejection_of_fit_patients():
    split = protocol()
    assert split == read("lsb-frozen")["protocol"]
    for k in ("fit", "risk", "calibration"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[k][0]))
    assert len(split["fresh"]) == 33 and len(split["controls"]) == 18


def test_source_annotation_audit():
    a = read("lsb-852")
    assert a["source"] == digest(Path("scripts/lsb_verify.py"))
    assert [r["reference"] for r in a["records"]] == [18690, 46321, 80344]
    for row in a["records"]:
        assert row["symbol"] == "S" and abs(row["offset_ms"]) < 8
        for key in ("qrs", "wide"):
            assert np.all(np.asarray(row[key]["V"]) > row[key]["S"])


def test_paired_results():
    saved = read("lsb-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("lsb-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for k, rows in groups.items():
        for r in rows.values():
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
            assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
            assert new["expected_saving"] >= 0
        if k in saved["reliability"]:
            assert saved["reliability"][k]["candidates"] == rows["36"]["candidates"]
    assert groups["held"]["36"]["beneficiaries"] == {"ltstdb-s3073": 1, "ltstdb-s3077": 4}
    for k in ("fresh", "controls", "target"):
        assert groups[k]["36"]["full"]["correct"] == 0


def test_remaining_conflicts_and_supplement():
    diag = read("lsb-diagnostics")
    for path, sha in diag["sources"].items():
        assert digest(Path(path)) == sha
    groups = diag["groups"]
    for replay in diag["reference_assisted_852"].values():
        assert replay["s_as_v"] == 33 and replay["moves"] == [0, 3, 0, 0, 0, 0]
    assert groups["fresh"]["blocked"][:2] == [6, 6]
    assert groups["controls"]["blocked"][:2] == [30, 31]
    cases = groups["target"]["conflicts"]
    assert [r["peak_360hz"] for r in cases] == [52562, 130276, 225967]
    for r in cases:
        assert r["decision"] == 2 and r["margin"] < 0
        assert r["old_saving"] < r["saving"] < 0
        assert r["previous"][1] < r["updated"][1]
    extra = read("lsb-supplement")
    assert extra["source"] == digest(Path("scripts/lsb_supplement.py"))
    assert read("lsb-summary")["excluded"] == [extra["key"]]
    for t, saved in extra["stats"].items():
        row = {k: np.asarray(v) if isinstance(v, list) else v for k, v in extra["record"][t].items()}
        key = extra["key"]
        replay = summary({"mghdb": {key: {t: row}}}, [("mghdb", key)], t)
        assert json.loads(json.dumps(replay, default=lambda v: v.tolist())) == saved
        assert not any(saved["full"]["moves"]) and saved["full"]["outside"] == 0
