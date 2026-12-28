from pathlib import Path
import numpy as np
import pytest
from scripts.br_freeze import choose, protocol
from scripts.br_report import apply_moves, regressions, summarize
from scripts.dro_report import read
from scripts.qv_temporal import CHECK, FINAL, LATER
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.beat_protection import protected
from src.beat_reclassification import features, routes, reclassify
from src.peak_validation import NAMES, extract
from src.research import REPORT


def test_template_requires_both_leads_and_independent_normal_anchors():
    t = np.arange(360 * 30)
    a = np.exp(-((((t % 360) - 170) / 8) ** 2))
    s = np.column_stack([a, np.roll(a, 5)])
    p, x = extract(s, 360, fast_filtfilt_sos)
    b = np.zeros(len(p), int)
    j = len(b) // 2
    b[j] = 2
    keep = np.ones(len(p), bool)

    def evidence():
        return features(s, 360, p, b, x, keep, fast_filtfilt_sos)

    z = evidence()
    assert z[j, 0] == len(b) - 1
    assert z[j, 1] < 0.02
    assert not z[b != 2].any()
    s[p[j] - 40 : p[j] + 40, 1] *= -1
    assert evidence()[j, 1] > 0.8
    keep[:] = False
    keep[j - 6 : j + 6] = True
    assert not evidence().any()
    with pytest.raises(ValueError):
        features(s, 360, p[::-1], b, x, keep, fast_filtfilt_sos)


def test_separate_rhythm_constraints_and_keep_mask():
    b = np.array([2] * 8 + [0, 1, 3, 4, 6])
    keep = np.ones(len(b), bool)
    keep[6] = False
    x = np.zeros((len(b), len(NAMES)))
    x[:, 0] = 240
    z = np.tile([25, 0.15, 0.1, 0.18, 1.0, 1.0, 0.1, 4, 0, 0.9], (len(b), 1))
    z[1:4, 4] = 0.7
    z[1:4, 7:9] = [0, 2]
    z[2:4, 5] = 1.45
    z[3, 8] = 3
    x[4:6, 0] = 140
    z[5, 6:8] = [0.03, 20]
    z[7, 1] = 0.9
    limits = read("br-frozen")["limits"]
    original = b.copy()
    assert reclassify(b, keep, z, limits)[:8].tolist() == [0, 1, 1, 1, 0, 0, 2, 2]
    out = protected(b, keep, x, z, limits)
    assert out.tolist() == [0, 1, 2, 1, 2, 0, 2, 2, 0, 1, 3, 4, 6]
    np.testing.assert_array_equal(original, b)
    with pytest.raises(ValueError):
        protected(b, keep, x[:-1], z, limits)
    with pytest.raises(ValueError):
        reclassify(b, keep, z, dict(limits, normal=1.0))
    z[0, 1] = np.nan
    with pytest.raises(ValueError):
        routes(z)


def test_margin_rejects_one_true_v_and_disables_unsupported_paths():
    z = np.tile([20, 0.24, 0.1, 0.1, 1.0, 1.0, 0.1, 4, 0, 0.9], (2, 1))
    z[1, 1] = 0.27
    result = choose(z, np.array([0, 2]), np.array(["a", "b"]), 1.1)
    assert set(result["limits"].values()) == {0}
    assert choose(z, np.array([0, 2]), np.array(["a", "b"]), 1.0)["limits"]["normal"] == 0.30


def test_record_constraints_are_not_offset_by_other_records():
    a = np.zeros((3, 6, 7), int)
    a[:, 0, 0] = 90
    a[:, 0, 2] = 10
    a[:, 2, 2] = 5
    a[:, 1, 2] = 1
    moves = np.zeros((3, 6, 2), int)
    moves[0, 0, 0] = 10
    moves[1, 2, 0] = 1
    moves[2, 1, 0] = 1
    b = apply_moves(a, moves)
    np.testing.assert_array_equal(a.sum(-1), b.sum(-1))
    assert regressions(a, b).tolist() == [False, True, True]
    moves[0, 0, 0] += 1
    with pytest.raises(ValueError):
        apply_moves(a, moves)


def test_frozen_selection_and_repeat_blocks():
    cfg = read("br-frozen")
    assert cfg["protocol"] == protocol()
    assert FINAL.end == LATER.start and LATER.end == CHECK.start
    groups = cfg["protocol"]["groups"]
    # MIT-BIH and Long-Term AF can reuse the same numeric record name.
    train = {i for db, ids in groups["calibration"].items() if db not in ("mitdb", "svdb") for i in ids}
    held = {i for ids in groups["separate"].values() for i in ids}
    assert len(held) == 28 and held.isdisjoint(train)
    for route, s in cfg["stats"].items():
        assert s["selected"]["limit"] == cfg["limits"][route]
        assert s["selected"]["wrong_wider"] == 0


def test_archived_confusions_and_class_guard():
    report = read("br-summary")
    assert report["european"] == digest(Path("configs/edb.json"))
    assert report["patients"]["edb"]["36"]["records"] == 79
    assert report["patients"]["separate"]["36"]["records"] == 28
    assert report["patients"]["edb"]["36"]["before"]["F"]["support"] > 0
    for field, path in (
        ("records", REPORT / "br-records.json"),
        ("frozen", REPORT / "br-frozen.json"),
        ("safeguard", Path("src/beat_protection.py")),
        ("confirmation", CHECK.manifest),
    ):
        assert report[field] == digest(path)
    for db, rows in read("br-records").items():
        for tolerance in ("36", "54"):
            stats = summarize({k: r[tolerance] for k, r in rows.items()})
            saved = report["cohorts"][db][tolerance]
            after = stats["protected"]
            assert after["regressions"] == after["lost_v"] == 0
            assert after["V"]["recall"] == stats["before"]["V"]["recall"]
            assert after["F"] == stats["before"]["F"]
            assert after["moves"].tolist() == saved["protected"]["moves"]
            moves = after["moves"].copy()
            moves[0, 0] = moves[1, 1] = 0
            assert not moves.any() and not after["outside"]
            assert after["false_v"] == saved["protected"]["false_v"]
    final = report["cohorts"][CHECK.name]["36"]
    assert final["protected"]["false_v"] < final["before"]["false_v"]
    assert final["timing_only"]["lost_v"] > 0
    assert report["cohorts"]["af120"]["36"]["initial"]["regressions"] > 0
