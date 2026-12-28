from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.pt_nsr import choose, HOUR
from scripts.pt_report import cohorts, report
from scripts.pv_review import timing_audit, PT_FIELDS
from scripts.verify_assets import digest
from src.pt_timing import PRE, FIELDS, separate, morphology, candidates, routes, revise


def test_recover_p_timing_under_previous_tail():
    shape = np.exp(-(((PRE + 46) / 5) ** 2))
    wave = shape[:, None] * [0.04, -0.05]
    tail = np.exp(-(((PRE + 62) / 7) ** 2))[:, None] * [0.24, 0.15]
    lag, _, amp, *_ = separate((wave + tail)[None], tail[None])
    assert abs(lag.item() - 46) <= 1 and amp.item() > 0.03
    assert separate((wave + tail)[None], np.zeros_like(tail)[None])[0].item() > 56
    assert separate(tail[None], tail[None])[2].item() == 0


def test_qrs_width_and_lead_sign():
    t = np.arange(-28, 33)
    narrow = np.exp(-((t / 3) ** 2))
    broad = np.exp(-((t / 9) ** 2))
    shapes, widths = morphology(np.stack([narrow, broad, -narrow])[:, :, None] * [1, -0.5])
    assert widths[1] > widths[0] and widths[0] == widths[2]
    assert shapes[0] @ shapes[2] == pytest.approx(-1)


def test_support_and_exclusion():
    b = np.zeros(200, int)
    b[5:95:5] = 1
    b[105] = 2
    p = np.arange(200) * 250 + 120
    p[b > 0] -= 100
    keep = np.ones(len(b), bool)
    assert candidates(p, b, b, keep)[-1].tolist() == [105]
    keep[105] = False
    assert candidates(p, b, b, keep) is None
    keep[:] = True
    b[:80] = 0
    assert candidates(p, b, b, keep) is None
    with pytest.raises(ValueError):
        candidates(p[::-1], b, b, keep)


def evidence(n=6):
    x = np.zeros((n, len(FIELDS)))
    for key, v in dict(
        s_fraction=0.04,
        local_s=9,
        coupling=0.6,
        pause=1.3,
        rr_distance=0.01,
        interval=150,
        width_ratio=1,
        p_support=8,
        p_delta=2,
        p_similarity=0.9,
        residual=0.05,
        p_to_r=52,
        q_change=0.1,
        q_to_s=0.03,
    ).items():
        x[:, FIELDS.index(key)] = v
    return x


def test_routes_and_safety_constraints():
    x = evidence()
    x[1:3, FIELDS.index("q_change")] = 1.2
    x[1:3, FIELDS.index("aberrant")] = 1
    x[2, FIELDS.index("residual")] = 0.025
    x[3, FIELDS.index("interval")] = 180
    x[4, FIELDS.index("pause")] = 1.6
    x[5, FIELDS.index("p_delta")] = 9
    normal, altered = routes(x)
    assert np.flatnonzero(normal).tolist() == [0]
    assert np.flatnonzero(altered).tolist() == [1]
    assert routes(x, "pause_guard")[0][3]
    assert routes(x, "initial")[0][4]
    assert routes(x, "without_p")[0][5]
    x[1, 0] = np.inf
    with pytest.raises(ValueError):
        routes(x)


def test_no_peak_changes_or_repeated_overrides():
    b = np.array([0, 2, 2, 3])
    keep = np.array([True, True, False, True])
    x = evidence(1)
    assert revise(b, keep, np.array([1]), x).tolist() == [0, 1, 2, 3]
    assert b.tolist() == [0, 2, 2, 3]
    for ids in ([0], [2], [3], [1, 1], [-1], [4]):
        with pytest.raises(ValueError):
            revise(b, keep, np.array(ids), evidence(len(ids)))
    rows = [(110, "V", "EXCLUDED"), (360, "V", "S"), (610, "V", "V")]
    out = list(timing_audit(None, 128, rows))
    assert [r[-1] for r in out] == ["EXCLUDED", "S", "V"]
    assert all(r[-len(PT_FIELDS) : -1] == ("",) * (len(PT_FIELDS) - 1) for r in out)


def test_validation_selection_and_subject_groups():
    t = np.array([1, 2, HOUR + 3, HOUR + 4, 2 * HOUR + 1, 2 * HOUR + 2])
    assert choose(t, list("SNSVSS"), 2 * HOUR + 10) == 1
    assert choose(t, list("SNSNSS"), 3 * HOUR) == 2
    assert choose(t, list("NNNNNN"), 3 * HOUR) == 0
    g = cohorts(read("svc-summary")["links"])
    assert ("svdb", "852") in g["develop"]
    assert ("svdb", "852") not in g["svdb_replay"]
    assert len(g["svdb_replay"]) == 18
    assert len(g["external"]) == 114 and len(g["nsrdb"]) == 16
    assert len(set(g["all_windows"])) == 886


def test_archived_report_and_non_regression():
    data = read("pt-summary")
    for path, sha in data["sources"].items():
        assert digest(Path(path)) == sha
    replay = report(read("pt-records"))
    for t in ("36", "54"):
        for key, summary in replay.items():
            a = summary[t]
            assert a["full"]["moves"].tolist() == data["groups"][key][t]["full"]["moves"]
            assert a["full"]["wrong"] == a["full"]["window_regressions"] == 0
            assert a["full"]["N"] == a["before"]["N"]
            assert a["full"]["F"] == a["before"]["F"]
            assert a["full"]["V"]["recall"] == a["before"]["V"]["recall"]
        assert replay["archived"][t]["initial"]["lost_v"] > 0
        assert replay["external"][t]["pause_guard"]["lost_v"] > 0
        study = replay["target"][t]
        assert study["full"]["correct"] > study["normal_only"]["correct"]
        assert study["full"]["correct"] > study["without_t"]["correct"]
        assert study["without_p"]["wrong"] > 0
