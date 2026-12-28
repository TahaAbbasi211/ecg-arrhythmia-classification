from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.svc_folds import fold
from scripts.svc_train import weights, loss, protocol
from scripts.svc_report import report, rotations
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.peak_validation import NAMES
from src.sv_clusters import FIELDS, cluster, features
from src.sv_boundary import margin, select, predict
from src.sv_safety import supported


def test_spherical_clusters_and_scale_invariance():
    a = np.repeat([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], 12, axis=0)
    labels = cluster(a)
    np.testing.assert_array_equal(labels, cluster(a * np.arange(1, len(a) + 1)[:, None]))
    assert len(set(labels)) == 3
    assert all(len(set(g)) == 1 for g in np.split(labels, 3))
    assert len(np.unique(cluster(np.ones((15, 4))))) == 1
    with pytest.raises(ValueError):
        cluster(a[:2])


def test_anchor_shortage_and_pre_region_change():
    p = 200 + np.arange(72) * 330
    phase = np.arange(p[-1] + 160) % 330

    def wave(c):
        return np.exp(-(((phase - c) / 8) ** 2))

    s = np.column_stack([wave(200) + 0.12 * wave(145), wave(203) - 0.11 * wave(146)])
    b = np.zeros(len(p), int)
    b[5::4] = 1
    b[30] = 2
    keep = np.ones(len(b), bool)
    x = np.zeros((len(p), len(NAMES)))
    x[:, :2] = 330

    def extract():
        return features(s, 360, p, x, b, b, keep, fast_filtfilt_sos)

    idx, f = extract()
    assert idx.tolist() == [30] and f.shape == (1, len(FIELDS))
    s[p[30] - 70 : p[30] - 40] *= -1
    _, alt = extract()
    assert alt[0, FIELDS.index("S_pre")] > f[0, FIELDS.index("S_pre")] + 0.5
    keep[30] = False
    assert not len(extract()[0])
    keep[:] = True
    b[b == 1] = 0
    assert not len(extract()[0])
    with pytest.raises(ValueError):
        features(s, 360, p[::-1], x, b, b, keep, fast_filtfilt_sos)


def test_balanced_subject_weights_and_hardest_negative():
    y = np.array([1] * 6 + [2, 2, 0, 3, 5])
    group = np.array([1] * 5 + [2, 3, 4, 5, 6, 6])
    w = weights(y, group)
    assert w[:5].sum() == pytest.approx(w[5])
    assert [w[y == c].sum() for c in (1, 2)] == pytest.approx([0.5, 0.3])
    assert w.sum() == pytest.approx(1.0)


def test_triplet_mines_cross_patient_pairs():
    torch = pytest.importorskip("torch")
    embedding = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.9, 0.1]], requires_grad=True)
    truth = torch.tensor([True, True, False, False])
    ids = torch.arange(4)
    objective = loss(embedding, truth, ids)
    assert objective.item() == pytest.approx(0.2)
    objective.backward()
    assert not embedding.grad[2].any() and embedding.grad[3].any()
    assert loss(embedding, truth, ids * 0).item() == 0


def test_patient_boundary_and_grid_integrity():
    x = np.zeros((4, len(FIELDS)))
    for k, value in dict(
        coupling=0.65,
        pause=1.0,
        energy=0.2,
        n_coupling=1.0,
        s_coupling=0.65,
        v_qrs=0.3,
        S_joint=0.4,
        N_joint=0.9,
        sum_rr=1.65,
    ).items():
        x[:, FIELDS.index(k)] = value
    x[1, FIELDS.index("S_width")] = 0.6
    x[2, FIELDS.index("coupling")] = 0.4
    x[3, FIELDS.index("sum_rr")] = 1.98
    x[3, FIELDS.index("v_rate")] = 0.1
    s = margin(x, np.ones(4))
    assert s[0] > s[1]
    assert supported(x).tolist() == [True, True, False, False]
    assert select(np.array([0.5, 0.8, 0.8, 0.4]), 0.4, 2).tolist() == [1, 2]
    base = np.array([2, 2, 2, 0])
    with pytest.raises(ValueError):
        predict(base, np.ones(4, bool), np.arange(4), x, read("svc-frozen")["contrast"])


def test_four_fold_disjointness_and_frozen_policy():
    cfg = read("svc-frozen")
    assert cfg["protocol"] == protocol()
    seen = set()
    for i, stored in enumerate(read("svc-rotations")):
        groups = fold(i)
        fit, cal, test = (set(groups[k]["svdb"]) for k in ("fit", "calibrate", "external"))
        assert not fit & cal and not (fit | cal) & test
        assert test == set(stored["moves"]) and seen.isdisjoint(test)
        seen.update(test)
    assert len(seen) == 78
    assert fold(3) == cfg["protocol"]["groups"]


def test_archived_patient_scores():
    cfg = read("svc-frozen")
    result = read("svc-summary")
    for path, sha in result["sources"].items():
        assert digest(Path(path)) == sha
    archive = read("svc-records")
    stats = report(archive, cfg["protocol"]["groups"], result["links"])
    for mode in ("moves", "plain", "fixed"):
        expected = result["rotations"] if mode == "moves" else result["rotation_controls"][mode]
        replay = rotations(archive, mode)
        assert replay["moves"].tolist() == expected["moves"]
        assert replay["wrong"] == replay["regressions"] == 0
        assert replay["relative_reduction_pct_interval"] == pytest.approx(
            expected["relative_reduction_pct_interval"]
        )
    assert result["rotations"]["helped"] > result["rotation_controls"]["plain"]["helped"]
    assert result["rotations"]["remaining"] > 0
    for t in ("36", "54"):
        audit = stats["windows"][t]
        assert audit["guarded"]["moves"].tolist() == result["windows"][t]["guarded"]["moves"]
        assert audit["guarded"]["regressions"] == audit["guarded"]["lost_v"] == 0
        assert audit["guarded"]["N"] == audit["before"]["N"]
        assert audit["guarded"]["F"] == audit["before"]["F"]
        assert audit["initial"]["lost_v"] > 0
        sv = stats["patients"]["svdb_held"][t]
        assert sv["guarded"]["s_as_v"] < sv["before"]["s_as_v"]
        assert sv["guarded"]["remaining"] > 0
