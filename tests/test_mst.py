"""Patient isolation, waveform alignment and exact paired decision checks."""

import json
from pathlib import Path
import numpy as np
import pytest
from scripts.dro_report import read
from scripts.mst_additional import records, FILE
from scripts.mst_freeze import protocol
from scripts.mst_report import report
from scripts.verify_assets import digest
from src.ecg_encoder import patches
from src.encoder_features import COLUMNS
from src.mst_features import windows
from src.mst_guard import guarded
from src.mst_policy import margins, calibrate, patient_weights


def test_two_leads_three_scales_and_edges():
    signal = np.random.default_rng(42).normal(size=(1200, 2))
    t = np.array([0, 210, 896, 1199])
    ids = np.arange(len(t))

    def identity(sos, z):
        return z

    x = windows(signal, 360, t, ids, identity)
    assert x.shape == (4, 3, 2, 96) and np.isfinite(x).all()
    from src.ecg_encoder import filtered

    z = filtered(signal, 360, identity)
    np.testing.assert_allclose(x[:, :2], patches(z, t).transpose(0, 2, 1, 3))
    assert windows(None, None, t, ids[:0], None).shape == (0, 3, 2, 96)
    with pytest.raises(ValueError):
        windows(signal, 360, t, ids[::-1], identity)


def test_calibration_gives_each_patient_equal_weight():
    u = np.array(["a", "b", "b", "b", "c"])
    np.testing.assert_allclose(patient_weights(u), np.array([3, 1, 1, 1, 3]) / 9)
    z = np.random.default_rng(3).normal(size=(3, 5, 3))
    y = np.array([1, 2, 1, 0, 2])
    cfg = calibrate(z, y, u)
    assert cfg["nll"] <= cfg["nll_raw"] and cfg["limit"] >= 0.70
    with pytest.raises(ValueError):
        calibrate(z, y, np.ones(5))
    with pytest.raises(ValueError):
        calibrate(z, np.ones(5), u)
    z[0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        margins(z)


def test_guard_keeps_uncorroborated_and_excluded_calls():
    prior = np.array([0, 2, 3, 2, 2, 1])
    keep = np.array([True, True, True, True, False, True])
    x = np.zeros((2, len(COLUMNS)))
    x[:, COLUMNS.index("s_ssl_nearest")] = [0.2, 0.05]
    logits = np.zeros((3, 2, 3))
    logits[:, :, 1] = 4
    cfg = dict(slope=1, intercept=0, limit=0.7, prevalence=0.2)
    result, _, _, route = guarded(prior, keep, np.array([1, 3]), x, logits, cfg)
    assert route.tolist() == [0, 3]
    assert result.tolist() == [0, 2, 3, 1, 2, 1]
    assert prior[3] == 2
    for invalid in ([0, 1], [1, 4], [3, 1]):
        with pytest.raises(ValueError):
            guarded(prior, keep, np.array(invalid), x, logits, cfg)
    empty = guarded(prior, keep, np.array([], int), x[:0], logits[:, :0], cfg)
    np.testing.assert_array_equal(empty[0], prior)


def test_contrastive_pairs_and_frozen_transformers():
    torch = pytest.importorskip("torch")
    from src.mst_model import predict, restore, supervised_contrastive

    h = torch.eye(3, requires_grad=True)
    y = torch.tensor([1, 1, 2])
    assert supervised_contrastive(h, y, torch.tensor([0, 0, 1])).item() == 0
    loss = supervised_contrastive(h, y, torch.arange(3))
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert torch.isfinite(h.grad).all()
    for model in read("mst-frozen")["models"].values():
        nets = [restore(r) for r in model["family"]]
        w, x = np.zeros((2, 3, 2, 96)), np.zeros((2, len(COLUMNS)))
        args = nets, model["center"], model["scale"]
        z = predict(w, x, *args)
        assert z.shape == (3, 2, 3) and np.isfinite(z).all()
        assert predict(w[:0], x[:0], *args).shape == (3, 0, 3)
        w[0, 0, 0, 0] = np.nan
        with pytest.raises(ValueError):
            predict(w, x, *args)


def test_training_calibration_and_target_are_separate():
    cfg = read("mst-frozen")
    assert cfg["protocol"] == protocol()
    groups = cfg["protocol"]["patients"]
    assert sum(map(len, groups.values())) == len(set().union(*groups.values())) == 397
    assert (len(groups["fit"]), len(groups["calibrate"])) == (95, 43)
    assert groups["target"] == ["svdb-852"]
    for mode, model in cfg["models"].items():
        assert [(r["mode"], r["seed"]) for r in model["family"]] == [(mode, s) for s in (31, 61, 97)]
    sample = json.loads(FILE.read_text())
    assert len(sample) == 100 and set(sample) == {d + "-" + k for d, k in records()}
    for key, r in sample.items():
        european = key.startswith("edb-")
        assert r["size"] == r["fs"] * (1800 if european else 3600)
        assert r["start"] % r["size"] == 0
        assert r["start"] >= r["size"] * (1 if european else 6)


def test_recompute_patient_and_window_counts_at_both_tolerances():
    saved = read("mst-summary")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    groups = report(read("mst-records"))
    for name, cohort in groups.items():
        for t, r in cohort.items():
            stored = saved["groups"][name][t]
            assert json.loads(json.dumps(r, default=lambda a: a.tolist())) == stored
            new = r["full"]
            assert new["wrong"] == new["lost_v"] == new["regressions"] == new["window_regressions"] == 0
            assert new["N"] == r["before"]["N"] and new["F"] == r["before"]["F"]
            assert new["V"]["recall"] == r["before"]["V"]["recall"]
    for t in ("36", "54"):
        target = groups["target"][t]
        assert target["before"]["s_as_v"] == 64 and target["full"]["s_as_v"] == 60
        assert target["distinct"]["correct"] == 4 and target["initial"]["wrong"] == 1
        independent = groups["independent"][t]
        assert independent["subjects"] == 258 and independent["initial"]["lost_v"] == 2
        assert independent["full"]["correct"] == independent["full"]["helped"] == 3
        assert groups["all_windows"][t]["windows"] == 1244
        assert groups["unseen_windows"][t]["full"]["correct"] == 0
        assert groups["additional"][t]["windows"] == 100
    perf = groups["independent"]["36"]["patient_mean"]
    assert perf["nll"] < perf["raw_nll"] and perf["brier"] < perf["raw_brier"]


def test_paired_bootstrap_pools_repeated_windows_before_sampling():
    from scripts.mst_uncertainty import evaluate

    saved = read("mst-uncertainty")
    for path, sha in saved["sources"].items():
        assert digest(Path(path)) == sha
    results = evaluate(read("mst-records"))
    counts = read("mst-summary")["groups"]
    for group, r in results.items():
        baseline = counts[group]["36"]
        assert r["patients"] == baseline["with_candidates"]
        for metric in ("nll", "brier"):
            loss = baseline["patient_mean"]
            assert r[metric]["delta"] == pytest.approx(loss[metric] - loss["raw_" + metric])
            assert r[metric]["interval"] == pytest.approx(saved["groups"][group][metric]["interval"])
