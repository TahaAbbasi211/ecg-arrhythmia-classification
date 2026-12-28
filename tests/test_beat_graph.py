import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.pv_review import GRAPH_FIELDS, graph_audit
from scripts.tg_cache import split
from scripts.tg_freeze import protocol
from scripts.tg_ltstdb import choose, FILE, PREVIOUS, MORE, SIZE
from scripts.tg_report import report, groups
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.beat_graph import FIELDS, edges, eligible, graph
from src.graph_guard import guarded
from src.graph_scores import scores, revise, design


def test_recurrence_edges_and_temporal_direction():
    a = edges(np.array([2, 0, 1, 2, 0]))
    assert a.tolist() == [
        [0, 0, 1, 0, 3],
        [1, 0, 2, 1, 4],
        [2, 1, 3, 2, 2],
        [3, 2, 4, 0, 3],
        [4, 3, 4, 1, 4],
    ]
    np.testing.assert_array_equal(edges(np.array([1, 1, 1]))[:, 1:3], edges(np.array([1, 1, 1]))[:, 3:])


def test_two_lead_tracking_and_grid():
    p = np.arange(128) * 250 + 180
    b = np.zeros(128, int)
    b[5:100:6] = 1
    b[75] = 2
    p[b > 0] -= 95
    keep = np.ones(len(b), bool)
    t = np.arange(p[-1] + 130)
    signal = np.zeros((len(t), 2))
    for k, i in enumerate(p):
        signal[:, 0] += np.exp(-(((t - i) / 5) ** 2))
        signal[:, 1] -= np.exp(-(((t - i - 2) / 6) ** 2))
    idx, x, _ = graph(signal, 360, p, b, b, keep, fast_filtfilt_sos)
    assert idx.tolist() == [75] and x.shape == (1, 5, 5, len(FIELDS))
    np.testing.assert_array_equal(x[0, 0, 1], x[0, 1, 0])
    signal[p[75] - 30 : p[75] + 37] *= -1
    _, alt, _ = graph(signal, 360, p, b, b, keep, fast_filtfilt_sos)
    assert alt[0, 0, 0, FIELDS.index("previous_error")] > x[0, 0, 0, FIELDS.index("previous_error")] + 1
    keep[75] = False
    assert not len(eligible(p, b, b, keep))
    with pytest.raises(ValueError):
        eligible(p[::-1], b, b, keep)


def test_messages_and_ablation_inputs():
    cfg = read("tg-frozen")
    x = np.random.default_rng(39).normal(size=(3, 5, 5, len(FIELDS)))
    base = scores(x, cfg["models"])
    x[:, 3, 4] = 0
    other = scores(x, cfg["models"])
    assert not np.allclose(base["graph"], other["graph"])
    for mode in ("temporal", "node"):
        np.testing.assert_allclose(base[mode], other[mode])
    x[:, 2, 1] = 0
    changed = scores(x, cfg["models"])
    assert not np.allclose(base["temporal"], changed["temporal"])
    np.testing.assert_allclose(base["node"], changed["node"])
    with pytest.raises(ValueError):
        design(x[:, 1:], "graph")


def test_irregular_rhythm_and_retained_v_only():
    x = np.zeros((3, 5, 5, len(FIELDS)))
    for k, v in dict(
        s_local=0.07,
        width=1,
        coupling=0.60,
        pause=1.3,
        rr_seconds=0.42,
        sum_rr=1.90,
        s_rate=0.05,
        cluster_s=0.06,
        local_rr=1,
    ).items():
        x[:, 0, 0, FIELDS.index(k)] = v
    x[1:, 0, 0, FIELDS.index("irregularity")] = 0.3
    x[1, 0, 0, FIELDS.index("local_rr")] = 0.8
    b = np.array([0, 2, 2, 2, 3, 1])
    keep = np.ones_like(b, bool)
    idx = np.arange(1, 4)
    args = b, keep, idx, x, dict(full=np.ones(3), graph=np.ones(3)), dict(full=[0.4, 2.5])
    assert revise(*args).tolist() == [0, 1, 1, 1, 3, 1]
    assert guarded(*args).tolist() == [0, 1, 2, 1, 3, 1]
    assert b.tolist() == [0, 2, 2, 2, 3, 1]
    keep[2] = False
    with pytest.raises(ValueError):
        guarded(*args)
    keep[2] = True
    idx[0] = 0
    with pytest.raises(ValueError):
        guarded(*args)


def test_csv_empty_graph():
    rows = [(110, "V", "EXCLUDED"), (300, "N", "N"), (480, "V", "S"), (680, "V", "V")]
    out = list(graph_audit(None, 128, rows))
    assert [r[-1] for r in out] == ["EXCLUDED", "N", "S", "V"]
    assert all(r[-len(GRAPH_FIELDS) : -1] == ("",) * 6 for r in out)


def test_external_selection():
    samples = np.array([1, 2, SIZE + 1, SIZE + 2, 2 * SIZE + 1, 2 * SIZE + 2, 3 * SIZE + 1])
    assert choose(samples, list("SSSVSNV"), 3 * SIZE + 5, {0}) == SIZE
    assert choose(samples, list("SSSVSNV"), 3 * SIZE + 5, {0, SIZE}) == 2 * SIZE
    records = json.loads(FILE.read_text())
    old = json.loads(PREVIOUS.read_text())
    more = json.loads(MORE.read_text())
    assert len(records) == 86 and len({r["patient"] for r in records.values()}) == 80
    for k, r in records.items():
        assert r["patient"] == old[k]["patient"]
        assert r["start"] not in [v["start"] for v in old[k]["blocks"].values()]
        assert str(r["start"]) not in more.get(k, {})


def test_frozen_patients_and_results():
    cfg = read("tg-frozen")
    assert cfg["protocol"] == protocol()
    a = split()
    assert a["target"] == [("svdb", "852")]
    groups({}, read("svc-summary")["links"])
    data = read("tg-summary")
    for path, sha in data["sources"].items():
        assert digest(Path(path)) == sha
    replay = report(read("tg-records"))
    for name, row in replay.items():
        for t, stats in row.items():
            stored = data["groups"][name][t]
            assert stats["full"]["moves"].tolist() == stored["full"]["moves"]
            if t == "36":
                assert stats["candidate_s"] == stored["candidate_s"]
                assert stats["eligible_s"] == stored["eligible_s"]
            assert stats["full"]["lost_v"] == stats["full"]["wrong"] == 0
            assert stats["full"]["window_regressions"] == stats["full"]["regressions"] == 0
            for label in "NF":
                assert stats["full"][label] == stats["before"][label]
    case = replay["target"]["36"]
    assert case["before"]["s_as_v"] == 96
    assert case["full"]["correct"] > case["graph"]["correct"] > 0
    assert replay["held"]["36"]["initial"]["wrong"] > 0
    for group in ("svdb_test", "ltstdb"):
        assert replay[group]["36"]["candidate_s"] > 0
        assert replay[group]["36"]["eligible_s"] == 0
    assert replay["all_windows"]["36"]["windows"] == 972
