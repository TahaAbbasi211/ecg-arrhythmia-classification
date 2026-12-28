import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dig_cache import MANIFESTS
from scripts.dig_freeze import protocol
from scripts.dig_train import partners
from scripts.dig_report import report
from scripts.dro_report import read
from scripts.pv_review import graph_audit, DOMAIN_FIELDS, GRAPH_FIELDS, ATTENTION_FIELDS
from scripts.tg_ltstdb import PREVIOUS, MORE
from scripts.verify_assets import digest
from src.domain_graph import FIELDS, refine, logits, attach, PROTOTYPES, COLUMNS
from src.domain_guard import guarded


def test_query_is_excluded_and_inconsistent_neighbors_downweighted():
    eye = np.eye(2)
    timing = np.ones((2, 2))
    assert refine(eye, eye, timing)[0] == pytest.approx(1)
    assert refine(eye[:1], eye[:1], timing[:1])[3] == 0
    q = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.8, 0.6]])
    rr = np.ones((4, 2))
    assert refine(q, q, rr)[0] < refine(q, q, rr, 0)[0]


def test_pairs_preserve_class_and_change_domain():
    y = np.array([1, 1, 1, 0, 2, 2])
    d = np.array(["x", "x", "y", "x", "y", "z"])
    pools = partners(y, d, np.arange(1, 7))
    assert (0, "x") not in pools
    for (c, db), (ids, w) in pools.items():
        assert (y[ids] == c).all() and (d[ids] != db).all()
        assert w.sum() == pytest.approx(1)
    np.testing.assert_allclose(pools[1, "y"][1], [1 / 3, 2 / 3])


def test_prototype_control_and_graph_conditioning():
    cfg = read("dig-frozen")
    rng = np.random.default_rng(42)
    x = rng.random((3, 5, 5, len(COLUMNS)))
    z = rng.random((3, len(PROTOTYPES)))
    a, b = attach(x, z), attach(x, z * 0)
    for mode in ("graph", "full"):
        model = cfg["models"][mode][0]
        assert np.allclose(logits(a, model), logits(b, model)) == (mode == "graph")
    with pytest.raises(ValueError):
        attach(x, z[:-1])


def test_agreement_required_and_only_retained_v_can_change():
    x = np.zeros((3, 5, 5, len(FIELDS)))
    for k, v in dict(
        v_rate=0.01,
        s_rate=0.20,
        s_support=3,
        s_nearest_proto=0.1,
        n_nearest_proto=0.3,
        v_nearest_proto=0.8,
        width_rank=0.5,
    ).items():
        x[:, 0, 0, FIELDS.index(k)] = v
    b = np.array([0, 2, 2, 2, 3, 1])
    keep = np.ones_like(b, bool)
    idx = np.arange(1, 4)
    stats = (np.ones(3), np.ones(3), np.array([0.1, 0.0, -0.1]))
    args = b, keep, idx, x, stats, 0.0
    assert guarded(*args)[0].tolist() == [0, 1, 2, 2, 3, 1]
    assert (b[idx] == 2).all()
    x[0, 0, 0, FIELDS.index("width_rank")] = 0.05
    x[0, 0, 0, FIELDS.index("width")] = 0.8
    x[0, 0, 0, FIELDS.index("cluster_v")] = 0.4
    x[0, 0, 0, FIELDS.index("v_nearest_proto")] = 0.12
    assert guarded(*args, stress_veto=False)[0][1] == 1
    assert guarded(*args)[0][1] == 2
    x[0, 0, 0, FIELDS.index("n_early")] = 0.01
    assert guarded(*args)[0][1] == 1
    x[0, 0, 0, FIELDS.index("v_support")] = 4
    assert guarded(*args)[0][1] == 2
    keep[1] = False
    with pytest.raises(ValueError):
        guarded(*args)
    keep[1] = True
    stats[0][0] = np.nan
    with pytest.raises(ValueError):
        guarded(*args)
    stats[0][0] = 1
    idx[0] = 0
    with pytest.raises(ValueError):
        guarded(*args)


def test_empty_domain_csv():
    rows = [(110, "V", "EXCLUDED"), (300, "N", "N"), (500, "V", "S"), (710, "V", "V")]
    out = list(graph_audit(None, 128, rows, domain=True))
    assert [r[-1] for r in out] == ["EXCLUDED", "N", "S", "V"]
    for row in out:
        assert len(row) == 3 + len(ATTENTION_FIELDS) + len(GRAPH_FIELDS) + len(DOMAIN_FIELDS)
        assert not any(row[-len(DOMAIN_FIELDS) : -1])


def test_distinct_ltstdb_blocks():
    old, more = [json.loads(path.read_text()) for path in (PREVIOUS, MORE)]
    samples = [json.loads(path.read_text()) for path in MANIFESTS.values()]
    assert len(samples) == 3 and len(samples[0]) == 86
    for k in samples[0]:
        assert {a[k]["patient"] for a in samples} == {old[k]["patient"]}
        starts = {a[k]["start"] for a in samples}
        assert len(starts) == 3
        assert not starts.intersection(r["start"] for r in old[k]["blocks"].values())
        assert not starts.intersection(map(int, more.get(k, {})))


def test_archived_gates_and_paired_replay():
    cfg = read("dig-frozen")
    assert cfg["protocol"] == protocol()
    data = read("dig-summary")
    for p, sha in data["sources"].items():
        assert digest(Path(p)) == sha
    replay = report(read("dig-records"))
    for name, group in replay.items():
        for t, row in group.items():
            current = row["full"]
            assert current["moves"].tolist() == data["groups"][name][t]["full"]["moves"]
            assert (
                current["wrong"]
                == current["lost_v"]
                == current["regressions"]
                == current["window_regressions"]
                == 0
            )
            assert current["V"]["recall"] == row["before"]["V"]["recall"]
            for key in ("N", "F"):
                assert current[key] == row["before"][key]
    for t in ("36", "54"):
        total = replay["all_windows"][t]
        assert (total["windows"], total["subjects"]) == (1144, 397)
        assert total["full"]["correct"] == 51 and total["initial"]["lost_v"] == 6
        assert replay["target"][t]["full"]["s_as_v"] == 64
        assert replay["svdb_test"][t]["full"]["helped"] == 2
        assert replay["ltstdb_all"][t]["full"]["helped"] == 3
        assert replay["ltstdb_third"][t]["full"]["correct"] == 0


def test_transfer_excludes_every_scored_subject_from_fitting():
    data = read("dig-transfer")
    for p, sha in data["sources"].items():
        assert digest(Path(p)) == sha
    covered = []
    for fold in data["folds"]:
        assert not set(fold["training"]).intersection("svdb-" + k for k in fold["tested"])
        assert set(fold["records"]) == set(fold["tested"])
        covered.extend(fold["tested"])
    assert sorted(covered) == data["source"]["tested"] and len(set(covered)) == 78
    assert all(not u.startswith("svdb-") for u in data["source"]["training"])
    for t in ("36", "54"):
        cross = data["summary"]["crossfit"][t]
        assert cross["replay"]["lost_v"] == 29
        assert cross["full"]["wrong"] == 0
        assert data["summary"]["no_svdb"][t]["full"]["wrong"] == 0
