import numpy as np
import pytest
from scripts.br_report import apply_moves
from scripts.dro_report import read
from scripts.pr_freeze import ceiling, protocol, unit
from scripts.pr_report import aggregate, patient_results, MODES
from scripts.qv_temporal import RHYTHM, REPLICATION, CHECK
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.p_rhythm import FIELDS, features, neighbors, pre_region, revise, rhythm, uncertainty
from src.peak_validation import NAMES
from src.research import REPORT


def test_pre_qrs_and_temporal_context():
    t = np.arange(64)
    bump = np.exp(-(((t - 26) / 7) ** 2))
    a = pre_region(bump[None, :])
    assert np.argmax(a) == 26
    np.testing.assert_allclose(a, pre_region(3 + bump[None, :]), atol=1e-12)
    p = np.cumsum([200, 320, 350, 240, 480, 330, 300, 450])
    np.testing.assert_allclose(np.exp(rhythm(p)[3]), [320, 350, 240, 480, 330, 300])
    assert neighbors(3, np.arange(8), p).tolist() == [0, 1, 2, 4, 5, 6, 7]
    assert neighbors(1, np.arange(3), np.array([100, 100000, 100200])).tolist() == [2]


def test_two_lead_atrial_disturbance_and_anchor_exclusion():
    p = 200 + np.arange(40) * 340
    phase = np.arange(p[-1] + 160) % 340

    def wave(c):
        return np.exp(-(((phase - c) / 8) ** 2))

    s = np.column_stack([wave(200) + 0.12 * wave(145), wave(203) - 0.11 * wave(146)])
    b = np.zeros(len(p), int)
    b[19] = 2
    keep = np.ones(len(b), bool)
    z = np.zeros((len(p), 10))
    z[19, 0] = 20
    x = np.zeros((len(p), len(NAMES)))
    x[:, :2] = 340
    x[:, NAMES.index("agreement")] = 1

    def extract():
        return features(s, 360, p, x, b, keep, z, b, fast_filtfilt_sos)

    clean = extract()
    assert clean[19, 0, 0] >= 6
    assert not clean[19, 1].any()
    assert not clean[b != 2].any()
    s[p[19] - 68 : p[19] - 42] *= -1
    changed = extract()
    assert changed[19, 0, 2] > clean[19, 0, 2] + 0.5
    keep[19] = False
    assert not extract().any()
    with pytest.raises(ValueError):
        features(s, 360, p[::-1], x, b, keep, z, b, fast_filtfilt_sos)


def test_uncertainty_abstains_and_keeps_all_prior_labels():
    prior = np.array([2] * 8 + [0, 1, 3, 4, 6])
    saved = prior.copy()
    keep = np.ones(len(prior), bool)
    keep[6] = False
    z = np.tile([22, 0.2, 0.2, 0.1, 1.0, 1.0, 0.04, 0, 0, 0.9], (len(prior), 1))
    f = np.tile([30, 0.1, 0.2, 0.04, 0.05, 0.01, 1.3, 1.2, 0.3, 0.2], (len(prior), 2, 1))
    assert f.shape[-1] == len(FIELDS)
    z[1, 4] = 0.65
    f[2, 0, 7] = 0.12
    f[3, 0, 9] = 0.9
    f[4, 0, 2] = 1.01
    f[5, 0, 4] = 0.4
    f[7] = 0
    idx = np.arange(len(prior))
    limits = read("pr-frozen")["limits"]
    out = revise(prior, keep, idx, f, z, limits)
    assert out.tolist() == [0, 1, 2, 2, 2, 2, 2, 2, 0, 1, 3, 4, 6]
    for i, mode in enumerate(("no_rank", "no_pre_gate", "no_context_gate"), 3):
        assert revise(prior, keep, idx, f, z, limits, mode)[i] == 0
    np.testing.assert_array_equal(prior, saved)
    with pytest.raises(ValueError):
        revise(prior, keep, idx[::-1], f, z, limits)
    f[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        uncertainty(f, z, 0)


def test_patient_error_envelope_and_empty_support():
    risk = np.array([0.22, 0.31, 0.7, 0.56, 0.67, np.inf])
    truth = np.array([0, 2, 2, 1, 0, 2])
    ids = np.array(["a", "a", "a", "b", "b", "c"])
    result = ceiling(risk, truth, ids, 0, 1.1)
    assert result["minimum_errors"] == [0.31, 0.56]
    assert result["limit"] < 0.31 and result["wrong"] == 0 and result["correct"] == 1
    assert ceiling(risk[:0], truth[:0], ids[:0], 0, 1.1)["correct"] == 0


def test_coverage_counts_unique_patients_and_preserves_earlier_benefits():
    def row(old, current):
        before = np.zeros((6, 7), int)
        before[0, 2] = 3
        before[2, 2] = 2
        before[0, 0] = old

        def moves(count):
            values = np.zeros((6, 2), int)
            values[0, 0] = count
            return values

        data = dict(before=before, prior=moves(old), **{mode: moves(current) for mode in MODES})
        return {"36": data, "54": data}

    archive = {"a": {"1": row(0, 1), "2": row(1, 0)}, "b": {"1": row(0, 2), "2": row(0, 1)}}
    stats = patient_results(archive, {"a": ["1", "2"], "b": ["1", "2"]}, {})["36"]
    assert stats["units"] == 2 and stats["baseline_coverage"] == 1
    assert stats["full"]["additional"] == 1 and stats["full"]["coverage"] == 2
    assert stats["full"]["corrected"] == 4


def test_new_layer_split_and_digests():
    frozen = read("pr-frozen")
    assert frozen["protocol"] == protocol()
    seen = set()
    for cohort in frozen["protocol"]["groups"].values():
        ids = {unit(d, k) for d, keys in cohort.items() for k in keys}
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert CHECK.end == RHYTHM.start and RHYTHM.end == REPLICATION.start
    assert len(set(frozen["protocol"]["ids"])) == 56
    assert set(frozen["protocol"]["ids"]) == set(read("pr-records")[RHYTHM.name])


def test_published_replay_uses_the_protected_baseline():
    summary = read("pr-summary")
    assert summary["records"] == digest(REPORT / "pr-records.json")
    assert summary["frozen"] == digest(REPORT / "pr-frozen.json")
    assert summary["replication"] == digest(REPLICATION.manifest)
    archive = read("pr-records")
    parent = read("br-records")
    assert set(archive) == set(parent) | {RHYTHM.name, REPLICATION.name}
    for t in ("36", "54"):
        rows = {}
        for db, records in archive.items():
            for k, entry in records.items():
                r = entry[t]
                if db in parent:
                    old = parent[db][k][t]
                    expected = apply_moves(np.asarray(old["before"]), np.asarray(old["protected"]))
                    np.testing.assert_array_equal(expected, r["before"])
                rows[db, k] = r
        stats = aggregate(rows)
        assert stats["full"]["wrong"] == 0
        assert stats["full"]["regressions"] == stats["full"]["lost_v"] == 0
        assert stats["full"]["moves"].tolist() == summary["windows"][t]["full"]["moves"]
        assert stats["full"]["F"] == stats["before"]["F"]
        for cohort in ("temporal", "external"):
            result = summary["patients"][cohort][t]
            assert result["full"]["coverage"] > result["baseline_coverage"]
            assert result["before"]["false_v"] > result["full"]["false_v"]
            assert result["n_as_v"] > result["full"]["n_as_v"]
            assert result["s_as_v"] > result["full"]["s_as_v"]
            assert result["full"]["regressions"] == 0
        temporal = patient_results(
            archive, {db: list(archive[db]) for db in (RHYTHM.name, REPLICATION.name)}, {}
        )[t]
        assert temporal["units"] == 56
        for field in ("coverage", "additional", "corrected", "largest"):
            assert temporal["full"][field] == summary["patients"]["temporal"][t]["full"][field]
