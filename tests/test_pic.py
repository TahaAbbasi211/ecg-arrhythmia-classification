"""Audit invariant transfer, patient separation and all reported label changes."""

from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import pytest
from scripts.pic_report import summary, table, read, verify
from scripts.pic_train import calibrate, split, sources
from scripts.pic_replication import cohort
from scripts.pic_confirmation_replay import cases_for_replay
from scripts.verify_assets import digest
from src.cmr_features import FIELDS, retrieve as local
from src.nqr_features import extract
from src.pic_model import ABS, RES, train, retrieve
from src.pic import GROUPS, policy
from src.research import REPORT


@pytest.fixture(scope="module")
def cfg():
    return read("pic-frozen")


def test_lead_polarity_at_fixed_peaks(cfg):
    p = np.arange(1, 111) * 360
    t = np.arange(112 * 250)
    pred = np.zeros(len(p), int)
    pred[::9] = 2
    pred[[42, 52]] = 1
    p[42] -= 84
    p[52] -= 72
    x = np.zeros(len(t))
    for j, c in zip(p, pred, strict=True):
        x += np.exp(-(((t - j * 250 / 360) / (4 if c == 0 else 8)) ** 2))
    x += 0.0002 * np.random.default_rng(42).normal(size=len(t))

    def run(a):
        base, valid = extract(a, 250, p, pred, p[pred == 1])
        extra, ok = local(a, 250, p, pred)
        return policy(
            (p, pred),
            p[pred == 1],
            np.column_stack([base, extra]),
            valid & ok,
            np.repeat("query", 2),
            cfg,
        )

    (q, before), one = run(x)
    (_, after), two = run(-x)
    np.testing.assert_equal(p, q)
    np.testing.assert_equal(before, after)
    assert one["eligible"].any()
    for name in one:
        np.testing.assert_allclose(one[name], two[name], atol=1e-8)


def test_abs_descriptor_and_single_vote_per_patient(cfg):
    x = np.random.default_rng(7).normal(size=(3, len(FIELDS)))
    keys = np.repeat("test", len(x))
    base = retrieve(x, keys, cfg["model"])
    x[:, ABS] *= -1
    x[:, RES:] *= -1
    np.testing.assert_allclose(base, retrieve(x, keys, cfg["model"]))
    for bank in cfg["model"]["banks"]:
        assert len(set(bank["patient"])) == len(bank["centers"])
        with pytest.raises(ValueError, match="metric training"):
            retrieve(x, np.repeat(bank["patient"][0], 3), cfg["model"])


def test_metric_training_is_polarity_invariant():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 45))
    d = dict(x=x, y=np.tile(np.arange(3), 30), patient=np.repeat(np.arange(15), 6))
    model = train(d)
    x[:, ABS] *= -1
    x[:, RES:] *= -1
    for a, b in zip(model["banks"], train(d)["banks"], strict=True):
        np.testing.assert_allclose(a["centers"], b["centers"])


def test_group_control_maxima_ignore_duplicate_controls():
    g = np.repeat(np.arange(4), 31)
    z = np.arange(len(g), dtype=float)
    k = np.tile(np.arange(31), 4)
    y = k == 30
    limits, stats = calibrate(g, z, k, y)
    np.testing.assert_allclose(limits, np.arange(4) * 31 + 29.02)
    assert all(r["patients"] == 30 for r in stats)
    duplicate = np.r_[np.arange(len(g)), 0, 29]
    np.testing.assert_equal(calibrate(g[duplicate], z[duplicate], k[duplicate], y[duplicate])[0], limits)
    with pytest.raises(ValueError, match="control patients"):
        calibrate(g, z, k % 10, y)


def test_invalid_or_empty_input(cfg):
    p = np.arange(4)
    pred = np.array([0, 2, 3, 6])
    x = np.empty((0, len(FIELDS)))
    (_, out), _ = policy((p, pred), p[:0], x, np.zeros(0, bool), np.array([], str), cfg)
    np.testing.assert_equal(out, pred)
    pred[0] = 1
    x = np.full((1, len(FIELDS)), np.nan)
    args = ((p, pred), p[:1], x, np.ones(1, bool), np.array(["query"]))
    (_, out), info = policy(*args, cfg)
    assert not info["eligible"].any()
    np.testing.assert_equal(out, pred)
    with pytest.raises(ValueError, match="calibration"):
        policy(*args, dict(cfg, limits=[1, 2, 3, np.inf]))
    with pytest.raises(ValueError, match="timeline"):
        policy((p, pred), p[1:2], *args[2:], cfg)


def test_model_freeze_and_donor_fold_isolation(cfg):
    assert cfg["sources"] == sources()
    old, held = split(cfg["model"])
    new = cohort()
    assert [len(g) for g in (old, held, new)] == [474, 40, 20]
    owners = set().union(*(b["patient"] for b in cfg["model"]["banks"]))
    assert len(owners) == 309 and not owners.intersection(set(old) | set(held) | set(new))
    folds = read("pic-diagnostics")["donor_folds"]
    ids = [k for f in folds for k in f["patients"]]
    assert len(ids) == len(owners) and set(ids) == owners


@pytest.mark.parametrize(
    "name", ["results", "replication", "diagnostics", "comparison", "replay", "confirmation-replay"]
)
def test_sources(name):
    for path, h in read("pic-" + name)["sources"].items():
        assert digest(Path(path)) == h


@pytest.mark.parametrize("replicated", [False, True])
def test_native_scores_and_ledger(replicated):
    prefix = "pic-replication" if replicated else "pic"
    report = read("pic-replication" if replicated else "pic-results")
    groups = {"replication": report["records"]} if replicated else report["records"]
    with (REPORT / f"{prefix}-events.csv").open(newline="") as stream:
        calls = defaultdict(list)
        for e in csv.DictReader(stream):
            calls[e["patient"]].append(e)
            assert e["patient"] in groups[e["sample"]]
            assert e["group"] in GROUPS
            for name, cut in (("changed", 0), ("strict", 0.08)):
                assert bool(int(e[name])) == (bool(int(e["eligible"])) and float(e["margin"]) > cut)
    raw = read("pic-confirmation-replay" if replicated else "pic-replay")["records"]
    cases = set(cases_for_replay(report["records"])) if replicated else set()
    for name, rows in groups.items():
        stats = report["summary"] if replicated else report["groups"][name]
        np.testing.assert_equal(summary(rows), stats)
        for k, r in rows.items():
            ledger = calls[k]
            assert len(ledger) == r["candidates"]
            assert sum(int(e["eligible"]) for e in ledger) == r["eligible"]
            if k in cases or r["changes"] or (name != "development" and r["audit36"]["missed"]):
                cases.add(k)
                assert raw[k]["changes"] == r["changes"]
                assert raw[k]["strict"] == [int(e["peak_360hz"]) for e in ledger if int(e["strict"])]
            for t, ms in (("36", 100), ("54", 150)):
                for arm, key in (("adaptive", "changed"), ("strict", "strict")):
                    old = np.array(r[t]["previous"]["cm"])
                    new = np.array(r[t][arm]["cm"])
                    np.testing.assert_equal(old.sum(1), new.sum(1))
                    assert (old.diagonal()[:3] <= new.diagonal()[:3]).all()
                    assert (
                        old.diagonal()[:3] * new.sum(0)[:3] <= new.diagonal()[:3] * old.sum(0)[:3]
                    ).all()
                    delta = np.bincount(
                        ["NSVFQU".index(e[f"reference_{ms}ms"]) for e in ledger if int(e[key])],
                        minlength=6,
                    )
                    np.testing.assert_equal(
                        delta, r["audit" + t]["accepted" if key == "changed" else key]
                    )
                    delta[4] = 0
                    old[:, 1] -= delta
                    old[:, 2] += delta
                    np.testing.assert_equal(old, new)
    assert cases == raw.keys()
    assert table(groups) == (REPORT / f"{prefix}-patients.csv").read_text()


def test_baseline_and_combined_intervals():
    first = read("pic-results")["records"]
    verify(
        {
            k: {t: {"previous": {"cm": np.array(r[t]["previous"]["cm"])}} for t in ("36", "54")}
            for k, r in first["development"].items()
        }
    )
    extra = read("pic-replication")
    np.testing.assert_equal(summary(first["held"] | extra["records"]), extra["combined"])
