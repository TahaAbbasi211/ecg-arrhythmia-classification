from pathlib import Path
import numpy as np
import pytest

from scripts.dro_report import read
from scripts.gs_freeze import select, protocol
from scripts.gs_report import metrics, compare, replay
from scripts.gs_trace import sessions
from scripts.rc_review import safeguards
from scripts.rd_report import cohort
from scripts.verify_assets import digest
from src.group_safety import assess, stratum, GROUPS
from src.research import REPORT
from src.reviewer_weighting import WeightedCase


def fixture():
    g = dict(base=np.array([2, 2, 0, 2]), seed=np.zeros(4), scores=np.zeros((4, 4)))
    for prefix in ("", "raw_"):
        g[prefix + "edges"] = np.empty((4, 0), int)
        g[prefix + "weights"] = np.empty((4, 0))
    cold = dict(cutoffs=dict.fromkeys(GROUPS, 0.8), pooled=0.8)
    model = dict(
        coef=[0.0] * 18,
        intercept=3.0,
        strength=1,
        cold=cold,
        cutoffs=dict.fromkeys(GROUPS, 0.4),
        pooled=0.4,
    )
    return g, model


@pytest.mark.parametrize(
    "n,group", [(0, "sparse"), (19, "sparse"), (20, "typical"), (44, "typical"), (45, "dense")]
)
def test_density(n, group):
    assert stratum({"base": np.full(n, 2)}) == group


def test_identical_replays_and_patient_isolation():
    g, model = fixture()
    nodes = np.tile([0, 1], 4)
    first = [3, 2, 3, 3, 3, 0, 3, 4]
    check = assess(g, nodes, first, [-1] * 8, [True] * 8, model, np.repeat(np.arange(4), 2))
    assert check["hold"].tolist() == [True, False, False, False, False, False, True, False]
    for i in range(0, 8, 2):
        one = assess(g, nodes[i : i + 2], first[i : i + 2], [-1] * 2, [True] * 2, model)
        for k in check:
            np.testing.assert_array_equal(one[k], check[k][i : i + 2])


def test_only_isolated_unconfirmed_accepted_v_can_be_retained(monkeypatch):
    g, model = fixture()
    for node, second, accepted in [(0, 3, True), (2, -1, True), (0, -1, False)]:
        assert not assess(g, [node], [3], [second], [accepted], model)["hold"][0]
    case = WeightedCase("key", 0, 0.5, "A", first=3, accepted=True)
    monkeypatch.setattr(
        "scripts.rc_review.read", lambda k: {"model": model} if k == "gs-frozen" else read(k)
    )
    assert safeguards({"key": g}, [case])[0][-1] == 1 and not case.accepted
    model["intercept"] = 0
    model["cold"]["cutoffs"]["sparse"] = 0.5
    assert not assess(g, [0], [3], [-1], [True], model)["hold"][0]


def test_worst_control_and_patient_macro():
    score = np.array([0.1, 0.8, 0.8, 0.9, 0.95])
    r = select(
        score, np.repeat("dense", 5), np.array(["a", "b", "a", "a", "c"]), np.array([3, 1, 2, 2, 2])
    )
    assert r["cutoffs"] == dict(sparse=1.0, typical=1.0, dense=0.8)
    assert r["groups"]["dense"]["patient_mean"] == 0.75 and r["worst"] == 0


def test_undefined_metrics_and_retaining_false_v():
    cm = np.zeros((6, 7), int)
    counts = np.zeros(7, int)
    assert np.isnan(metrics(cm, counts)).all()
    cm[2, 2] = cm[3, 2] = 1
    old = counts.copy()
    old[[2, 4, 6]] = 1
    c = compare(cm, old, counts)
    assert c["precision"]["down"] == c["f1"]["down"] == c["lost_f"] == 1
    assert c["recall"]["down"] == 0


def test_trace_chunk_reproducibility():
    t = sessions("ltdb", 17, 0, 2)
    np.testing.assert_array_equal(t[:, :, 1:], sessions("ltdb", 17, 1, 2))
    cfg = read("gs-frozen")
    rows = replay(cohort("ltdb")[2], t, cfg["model"], [*cfg["protocol"]["modes"], "contextual"])
    assert np.array_equal(rows["symmetric"][..., :2], rows["group_safe"][..., :2])


def test_archived_patient_safety():
    report = read("gs-summary")
    assert report["frozen"] == digest(REPORT / "gs-frozen.json")
    assert report["details"] == digest(REPORT / "gs-records.json")
    assert report["rule"] == digest(Path("src/group_safety.py"))
    assert read("gs-frozen")["protocol"] == protocol()
    archive = read("gs-records")
    for seed in ("17", "18", "19"):
        checks = report[seed]["comparisons"]["symmetric"]["group_safe"]
        for level in ("cohort_draw", "draw", "record", "cohort"):
            for name in ("precision", "recall", "f1"):
                assert checks[level][name]["down"] == checks[level][name]["undefined_after"] == 0
            assert checks[level]["lost_f"] == checks[level]["lost_coverage"] == 0
        assert checks["draw"]["f1"]["up"] > 0
        for db in archive[seed].values():
            sums = db["sums"]
            diff = np.array(sums["symmetric"]) - np.array(sums["group_safe"])
            assert (diff[..., [0, 1, 2, 4]] == 0).all()
            assert (diff[..., 5] >= 0).all() and (diff[..., [3, 6]] == diff[..., [5]]).all()
