import json
import numpy as np
import pytest

from src.vf_moe import inputs, route
from src.research import REPORT


def gate():
    return dict(
        weights=[[v, 0] for v in [-2.0, -1.0, -1.0, 2.0, 3.0]],
        target_hz=360,
        quantiles=[0.25, 0.5, 0.75],
        cut=0.45,
        floor=0.1,
    )


def example():
    return dict(
        base=np.array([2, 2, 2, 3, 2, 2]),
        t=np.array([3, 3, 3, 3, 3, 2]),
        c=np.array([2, 2, 3, 2, 3, 3]),
        hybrid=np.array([3, 3, 2, 3, 3, 2]),
        features=np.zeros((6, 1)),
        average=np.full(6, 2),
        parent_f=np.array([0.2, 0.03, 0.2, 0.6, 0.2, 0.2]),
    )


def test_gate_quantiles_floor_and_label_orientation():
    out, info = route(example(), 360, gate())
    np.testing.assert_array_equal(info["disputed"], [0, 1, 3, 5])
    assert np.all(info["low"] <= info["median"]) and np.all(info["median"] <= info["high"])
    assert info["high"][-1] == pytest.approx(1 - info["low"][0])
    assert out["moe"][0] == 3 and out["point"][0] == 2
    assert out["moe"][1] == 2 and out["no_floor"][1] == 3
    assert out["moe"][2] == out["moe"][4] == 3


def test_guard_uses_original_transformer_cutoff_and_preserves_corrections_to_v():
    data = example()
    out, detail = route(data, 128, gate())
    np.testing.assert_array_equal(out["moe"], [2, 2, 2, 2, 3, 2])
    np.testing.assert_array_equal(out["rate_only"], data["c"])
    assert detail["source"][2] == "guard_V"
    assert out["no_guard"][0] == 3
    assert route(data, 180, gate())[0]["moe"][0] == 3


def test_no_disagreement_and_invalid_inputs():
    data = example()
    data["c"] = data["t"]
    out, detail = route(data, 250, gate())
    assert len(detail["median"]) == 0
    np.testing.assert_array_equal(out["moe"], data["t"])
    with pytest.raises(ValueError):
        route(data, np.nan, gate())
    with pytest.raises(ValueError):
        route(data, 360, {**gate(), "weights": []})
    rules = [[0.2, 0.8, 1], [0.025, 0.85, 1]]
    with pytest.raises(ValueError):
        inputs(np.eye(5)[[0, 1, 4]], *([np.zeros(3)] * 4), rules)
    empty = inputs(np.empty((0, 5)), *([np.empty(0)] * 4), rules)
    frozen = json.loads((REPORT / "vfm-frozen.json").read_text())
    assert len(route(empty, 128, frozen)[0]["moe"]) == 0


def test_router_fit_uses_only_labeled_pair_disagreements():
    dev = json.loads((REPORT / "vfm-development.json").read_text())
    frozen = json.loads((REPORT / "vfm-frozen.json").read_text())
    assert sum(row["pairs"] for row in dev["by_patient"].values()) == dev["training_pairs"]
    assert dev["training_pairs"] < dev["disagreements"]
    assert np.asarray(frozen["weights"]).shape == (256, 7)
    for k in ("pooled", "excluding_208"):
        for row in dev[k]["models"].values():
            for cls in "NS":
                assert row[cls] == dev[k]["reference"][cls]


def test_frozen_mixture_matches_archives_and_preserves_every_unit():
    from scripts.vfm_report import summarize

    frozen = json.loads((REPORT / "vfm-frozen.json").read_text())
    report = json.loads((REPORT / "vfm-summary.json").read_text())
    assert set(frozen["cohorts"]) == set(report)
    for db in frozen["cohorts"]:
        assert summarize(db, frozen) == report[db]
