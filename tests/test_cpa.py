"""Protocol, alignment and outlier tests for residual ECG fusion."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.verify_assets import digest
from scripts.cpa_train import protocol
from scripts.cpa_data import manifest
from scripts.cpa_review import audit, decide_record
from scripts.cpa_report import report
from src.cpa import morphology, align, aligned, combine, evaluate, COLS


def signals(n):
    v = np.zeros((n, 8))
    v[:, 6:] = [72, 12]
    x = np.zeros((n, 65))
    x[:, :3] = [0.62, 1.3, 1.92]
    prob = np.tile([0.03, 0.22, 0.69, 0.01, 0.01, 0.04], (n, 1))
    q = np.tile([0.03, 0.45, 0.46, 0.01, 0.01, 0.04], (n, 1))
    return dict(
        prob=prob,
        previous=q,
        shifted=prob.copy(),
        score=prob.copy(),
        v=v,
        x=x,
        bank=np.ones((n, 12)),
        support=np.full(n, 0.75),
        mixture=np.full(n, 0.6),
        keep=np.ones(n, bool),
        prior=np.full(n, 2),
        idx=np.arange(n),
        p=np.arange(n),
    )


def test_alignment_resets_and_keeps_intervals():
    x = np.random.default_rng(42).normal(size=(30, 65))
    cfg = dict(location=np.zeros(len(COLS)), spread=np.ones(len(COLS)))
    original = x.copy()
    result = align(x, cfg)
    np.testing.assert_equal(x, original)
    np.testing.assert_equal(result[:, :5], x[:, :5])
    np.testing.assert_equal(result[:, 12], result[:, 13])
    assert not np.allclose(result[:, 12], morphology(x)[:, 12])
    windows = np.repeat([0, 1], 15)
    np.testing.assert_equal(aligned(x, windows, cfg)[:15], align(x[:15], cfg))
    np.testing.assert_equal(align(x[:1], cfg), morphology(x[:1]))
    with pytest.raises(ValueError):
        align(x, dict(cfg, spread=-np.ones(len(COLS))))


def test_outlier_abstains_even_with_strong_votes():
    a = signals(3)
    d = np.full((3, 3), 0.4)
    raw = d.copy()
    raw[1] = 1.4
    raw[2, 0] = 1.4
    cfg = dict(bounds=np.array([1.0, 1.0, 0.5]), radius=0.9, ratio=1.5)
    masks, s = combine(a, d, raw, cfg)
    assert masks["full"].tolist() == [True, False, False]
    assert masks["no_ood"].all()
    assert s["route"].tolist() == [2, 3, 3]
    assert not masks["no_fusion"].any()
    np.testing.assert_allclose(s["probabilities"].sum(1), 1)
    np.testing.assert_allclose(s["probabilities"][:, [0, 3, 4, 5]], a["prob"][:, [0, 3, 4, 5]])
    with pytest.raises(ValueError):
        combine(a, d, raw, dict(cfg, bounds=[0, 1, 1]))
    a["support"][1] = np.nan
    with pytest.raises(ValueError):
        combine(a, d, raw, cfg)


def test_no_labels_or_special_patient_route():
    cfg = read("cpa-frozen")
    a = signals(4)
    a["y"] = np.zeros(4)
    before = list(decide_record(a, "svdb-852", cfg))
    a["y"][:] = 1
    assert list(decide_record(a, "unseen-subject", cfg)) == before
    assert len(before[0]) == 20
    assert evaluate(signals(0), "new-subject", cfg)[0]["full"].size == 0
    a["prior"][0] = 0
    with pytest.raises(ValueError):
        evaluate(a, "new-subject", cfg)


def test_locked_groups_and_inputs():
    cfg = read("cpa-frozen")
    split = protocol()
    assert cfg["protocol"] == split
    for name in ("aligned", "raw"):
        for bank in cfg["bank"][name]["banks"]:
            assert set(bank) <= set(split["fit"])
    for k in ("fit", "calibration", "risk"):
        with pytest.raises(ValueError, match="Patient used"):
            list(audit(None, None, split[k][0]))
    assert len(manifest()) == 52
    for arm in ("first", "second"):
        assert len(split[arm]) == 26
        assert sum(r["stratum"] == "S" and r["arm"] == arm for r in manifest().values()) == 20
    assert not set(split["first"]) & set(split["second"])


def test_paired_replay_and_reference_safety():
    saved = read("cpa-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("cpa-records"))
    assert json.loads(json.dumps(groups, default=lambda v: v.tolist())) == saved["groups"]
    for rows in groups.values():
        for r in rows.values():
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
            assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
        a = rows["36"]
        assert a["ood_s"] <= a["ood"] <= a["candidates"]
    for t in ("36", "54"):
        assert groups["target"][t]["before"]["s_as_v"] == 33
        assert groups["target"][t]["full"]["s_as_v"] == 31
        assert groups["single"][t]["before"]["s_as_v"] == 281
        assert groups["single"][t]["full"]["s_as_v"] == 280


def test_optional_route_uses_only_moderate_support():
    from src.cpa_followup import extend

    a = signals(4)
    a["x"][:, :3] = [0.55, 1.0, 1.55]
    a["prob"][:] = [0.04, 0.91, 0.01, 0.01, 0.01, 0.02]
    a["shifted"][:] = a["prob"]
    a["previous"][:] = a["prob"]
    a["mixture"][:] = 0.8
    a["v"][:, 6:] = [[8, 5], [8, 0], [8, 15], [8, 5]]
    d = np.tile([0.7, 0.6, 0.7], (4, 1))
    raw = d.copy()
    raw[-1] = 2
    cfg = dict(bounds=np.array([1.0, 1.0, 0.5]), radius=0.9, ratio=1.5)
    masks, s = extend(a, d, raw, cfg)
    assert not masks["original"].any()
    assert masks["full"].tolist() == [True, False, False, False]
    assert s["route"].tolist() == [5, 0, 0, 3]


def test_confirmation_split_and_replay():
    from scripts.cpa_repeat import items
    from scripts.cpa_followup import aggregate, subsets

    saved = read("cpa-followup")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    data = subsets()
    assert len(items()) == 40
    assert not set(data["icentia"]) & set(items())
    assert len(saved["coverage"]) == 92
    rows = {("icentia", k): r for k, r in saved["confirmation"].items()}
    for k in ("confirmation", "confirmation_S", "confirmation_V"):
        for t, r in saved["groups"][k].items():
            reproduced = aggregate(rows, data[k], t)
            assert json.loads(json.dumps(reproduced, default=lambda v: v.tolist())) == r
    prior = read("cpa-summary")["groups"]
    for k, tables in saved["groups"].items():
        for t, r in tables.items():
            if k in prior:
                assert r["original"]["moves"] == prior[k][t]["full"]["moves"]
            assert r["full"]["correct"] >= r["original"]["correct"]
            for name in ("original", "full"):
                new = r[name]
                assert (
                    new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
                )
                assert new["V"]["recall"] == r["before"]["V"]["recall"]
                assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
    for r in saved["groups"]["confirmation"].values():
        assert r["original"]["correct"] == r["full"]["correct"] == 3
        assert r["full"]["helped"] == 2


def test_native_matches_and_sparse_audit():
    saved = read("cpa-quality")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    assert [r["peak"] for r in saved["native"]["svdb/852"]] == [352779, 541448]
    for rows in saved["native"].values():
        for r in rows:
            assert abs(r["offset_ms"]) < 10 and r["symbol"] == "S"
    coverage = read("cpa-followup")["coverage"]
    for k, r in saved["sparse"].items():
        assert sum(r["raw"]) == coverage[k]["detections"]
        assert sum(r["reference"]) == coverage[k]["references"]
