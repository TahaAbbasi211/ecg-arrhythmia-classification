import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.gat_freeze import protocol
from scripts.gat_replication import FILE
from scripts.gat_report import report
from scripts.pv_review import graph_audit, ATTENTION_FIELDS, GRAPH_FIELDS
from scripts.tg_ltstdb import FILE as FIRST, PREVIOUS, MORE
from scripts.verify_assets import digest
from src.gat_gate import ensembles
from src.gat_guard import guarded
from src.percentile_gat import percentile, attention, COLUMNS, logits


def test_percentiles_are_tie_aware_and_scale_invariant():
    a = np.array([5, 2, 2, 1])
    q = np.array([0, 2, 4, 5, 6])
    ranks = percentile(a, q)
    np.testing.assert_array_equal(ranks, [0, 0.5, 0.75, 0.875, 1])
    np.testing.assert_array_equal(ranks, percentile(2 * a + 4, 2 * q + 4))
    for bad in ([], [np.nan], [[2]]):
        with pytest.raises(ValueError):
            percentile(bad, q)


def test_learned_attention_and_uniform_control():
    model = read("gat-frozen")["models"]["standard"][0]
    x = np.random.default_rng(1).normal(size=(3, 5, 5, len(COLUMNS)))
    layer = model["layers"][0]
    h = attention(x, layer, True)
    q = x[:, :, 0] @ np.asarray(layer["q"]).T
    k = x @ np.asarray(layer["k"]).T + layer["relation"]
    np.testing.assert_allclose(h, np.tanh(q + k.mean(2) + layer["bias"]), atol=1e-12)
    assert not np.allclose(h, attention(x, layer))
    assert logits(x[:0], model).shape == (0, 3)
    with pytest.raises(ValueError):
        logits(x[:, :4], model)


def test_uncertainty_rank_and_cluster_vetoes():
    x = np.zeros((6, 5, 5, len(COLUMNS)))
    for k, v in dict(
        s_local=0.1,
        n_pause=0.96,
        s_pause=0.8,
        width_rank=0.3,
        s_early=0.3,
        width=1,
        coupling=0.6,
        sum_rr=1.8,
    ).items():
        x[:, 0, 0, COLUMNS.index(k)] = v
    x[3, 0, 0, COLUMNS.index("width_rank")] = 0.95
    x[4, 0, 0, COLUMNS.index("cluster_v")] = 0.25
    x[5, 0, 0, COLUMNS.index("n_pause")] = 0.8
    stats = (np.full(6, 2.0), np.zeros(6), np.ones(6))
    stats[1][1] = 1.0
    stats[2][2] = -0.1
    b = np.array([0, 1, 2, 2, 2, 2, 2, 2, 3])
    keep = np.ones_like(b, bool)
    idx = np.arange(2, 8)
    args = b, keep, idx, x, (stats, stats), 1.0
    assert guarded(*args)[0].tolist() == [0, 1, 1, 2, 2, 2, 2, 2, 3]
    assert guarded(*args, "mean")[0].tolist() == [0, 1, 1, 1, 1, 2, 2, 2, 3]
    assert np.all(b[idx] == 2)
    keep[2] = False
    with pytest.raises(ValueError):
        guarded(*args)
    keep[2] = True
    idx[0] = 0
    with pytest.raises(ValueError):
        guarded(*args)


def test_empty_attention_csv_preserves_exclusions():
    rows = [(110, "V", "EXCLUDED"), (300, "N", "N"), (500, "V", "S"), (710, "V", "V")]
    out = list(graph_audit(None, 128, rows, True))
    assert [r[-1] for r in out] == ["EXCLUDED", "N", "S", "V"]
    for row in out:
        assert len(row) == 3 + len(ATTENTION_FIELDS) + len(GRAPH_FIELDS)
        assert not any(row[-len(ATTENTION_FIELDS) : -1])


def test_replication_uses_distinct_blocks_for_the_same_people():
    first, follow, old, more = [json.loads(p.read_text()) for p in (FIRST, FILE, PREVIOUS, MORE)]
    assert first.keys() == follow.keys()
    assert len({r["patient"] for r in follow.values()}) == 80
    for k, r in follow.items():
        assert r["patient"] == first[k]["patient"]
        assert r["start"] != first[k]["start"]
        assert r["start"] not in [v["start"] for v in old[k]["blocks"].values()]
        assert str(r["start"]) not in more.get(k, {})


def test_frozen_models_and_transfer():
    cfg = read("gat-frozen")
    assert cfg["protocol"] == protocol()
    for family in cfg["models"].values():
        assert [m["seed"] for m in family] == cfg["protocol"]["seeds"]
    assert len(ensembles(np.empty((0, 5, 5, len(COLUMNS))), cfg["models"])) == 2
    transfer = read("gat-transfer")
    assert all(not u.startswith("svdb-") for u in transfer["train_subjects"])
    for p, sha in transfer["sources"].items():
        assert digest(Path(p)) == sha
    assert transfer["groups"]["all"]["36"]["lost_v"] == 14


def test_paired_results_at_both_tolerances():
    saved = read("gat-summary")
    for p, sha in saved["sources"].items():
        assert digest(Path(p)) == sha
    replay = report(read("gat-records"))
    for name, group in replay.items():
        for tolerance, row in group.items():
            current = row["full"]
            assert current["moves"].tolist() == saved["groups"][name][tolerance]["full"]["moves"]
            assert (
                current["wrong"]
                == current["lost_v"]
                == current["regressions"]
                == current["window_regressions"]
                == 0
            )
            for key in ("N", "F"):
                assert current[key] == row["before"][key]
            assert current["V"]["recall"] == row["before"]["V"]["recall"]
    for t in ("36", "54"):
        total = replay["all_windows"][t]
        assert (total["windows"], total["subjects"]) == (1058, 397)
        assert total["full"]["correct"] == 77 and total["initial"]["wrong"] == 5
        assert replay["target"][t]["full"]["s_as_v"] == 72
        assert replay["svdb_test"][t]["full"]["helped"] == 1
        assert replay["ltstdb_both"][t]["full"]["helped"] == 1
        assert replay["ltstdb_next"][t]["full"]["correct"] == 0
