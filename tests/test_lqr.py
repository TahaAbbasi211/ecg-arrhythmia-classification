"""Candidate boundaries, donor exclusion, patient separation and end-to-end outcomes."""

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.lqr_cache import groups, independent, REPORT, digest
from scripts.lqr_train import pair
from scripts.lqr_review import bundle
from src.lqr_features import shapes, search
from src.lqr import retrieve, NAMES
from src.lqr_policy import ROUTES, recover, decide


def test_gain_and_polarity():
    fs = 250
    time = np.arange(80 * fs) / fs
    signal = np.exp(-(((time - np.rint(time)) / 0.024) ** 2))
    signal[20 * fs : 22 * fs] *= 0.12
    p = np.delete(np.arange(1, 79) * 360, 20)
    template = shapes(signal, fs, np.array([21 * 360]))[0]
    for gain in (0.2, -1.0, 3.0):
        t = search(signal * gain, fs, p)
        assert np.min(abs(t - 21 * 360)) < 36
        assert np.min(abs(t[:, None] - p)) > 108
        desc = shapes(signal * gain, fs, np.array([21 * 360]))[0]
        np.testing.assert_allclose(desc, np.sign(gain) * template, atol=1e-6)
    assert not len(search(signal * 0, fs, p))


def test_unique_donor_and_self_exclusion():
    desc = np.eye(67, dtype=np.float32)[:4]
    group = dict(patients=list("abcd"), vectors=[pair(np.stack([v, -v])) for v in desc])
    bank = dict(ventricular=group, negative=group)
    np.testing.assert_equal(retrieve(desc[:1], "icentia-a", bank), np.zeros((1, 4)))
    np.testing.assert_equal(retrieve(-desc[:1], "new", bank), [[1, 0, 1, 0]])
    group["patients"][-1] = "c"
    with pytest.raises(ValueError):
        retrieve(desc, "new", bank)


def test_timeline_preserves_labels():
    p = np.arange(1, 8) * 360
    q = np.array([0, 2, 1, 3, 4, 0, 6])
    x = np.zeros((1, len(NAMES)))
    for k, v in dict(
        type=5,
        logit=5,
        early=0.6,
        late=1.4,
        cycle=2,
        focus=0.98,
        gain=0.45,
        width=100,
        local_v=0.97,
        local_n=0.3,
    ).items():
        x[0, NAMES.index(k)] = v
    cfg = dict(routes=ROUTES, weights=[0.5] * len(ROUTES), limits=[4] * len(ROUTES))
    (out, calls), info = recover((p, q), np.array([540]), x, cfg)
    assert info["active"].all()
    np.testing.assert_equal(calls[np.searchsorted(out, p)], q)
    assert calls[1] == 2
    with pytest.raises(ValueError):
        recover((p, q), np.array([400]), x, cfg)
    for t in (1, 2, 3, np.nan):
        x[0, 0] = t
        with pytest.raises(ValueError):
            decide(x, cfg)


def test_isolation():
    old = groups()
    new = independent()
    assert [len(g) for g in old.values()] == [60, 79, 715]
    keys = set().union(*old.values(), new)
    assert len(new) == 48 and len(keys) == 902 and "p04558" not in keys
    hashes = {r["hashes"]["dat"] for r in new.values()}
    assert len(hashes) == 48
    for p in Path("configs").glob("*.json"):
        if p.name != "lqr.json":
            text = p.read_text(encoding="utf-8")
            assert not any(h in text for h in hashes), p
    modes, bank = bundle()
    for group in bank.values():
        assert set(group["patients"]) <= old["training"].keys()
    assert all(v == 0 for v in modes["local"]["weights"])


def ledger(tag):
    with (REPORT / f"lqr-{tag}.csv").open() as stream:
        return list(csv.DictReader(stream))


def verified(tag):
    d = json.loads((REPORT / f"lqr-{tag}.json").read_text())
    for name, h in d["sources"].items():
        assert digest(Path(name)) == h
    return d


def test_patient_and_event_accounting():
    groups = verified("results")["groups"]
    changes = ledger("changes")
    misses = ledger("misses")
    patients = ledger("patients")
    assert len(patients) == 902 * 4 * 4 * 2
    assert all(
        float(r["margin"]) > 0 and r["previous"] in ("N", "X", "MISSED", "REVIEW") for r in changes
    )
    for role, result in groups.items():
        events = [r for r in changes if r["sample"] == role]

        def ids(arm):
            return {(r["patient"], r["peak_360hz"]) for r in events if r["arm"] == arm}

        assert ids("combined") == ids("local") | ids("transfer")
        for ms in ("100", "150"):
            arms = result[ms]
            old = arms["previous"]
            errors = [r for r in misses if r["sample"] == role and r["tolerance_ms"] == ms]
            table = {
                (r["patient"], r["arm"], r["class"]): (int(r["tp"]), int(r["fp"]), int(r["references"]))
                for r in patients
                if r["sample"] == role and r["tolerance_ms"] == ms
            }
            for arm, metrics in arms.items():
                assert metrics["S"] == old["S"] and metrics["F"] == old["F"]
                assert metrics["gain"] == metrics["correct"] - old["correct"]
                assert metrics["gain"] == sum(r["arm"] == arm and r["ref" + ms] == "V" for r in events)
                if role != "training":
                    assert len(errors) == old["V"]["support"] - old["correct"]
                    assert sum(r[arm] == "V" for r in errors) == metrics["gain"]
                counts = [v for (_, mode, c), v in table.items() if mode == arm and c == "V"]
                assert len(counts) == result["patients"]
                np.testing.assert_equal(
                    np.sum(counts, axis=0),
                    [metrics["correct"], metrics["false_positive"], metrics["V"]["support"]],
                )
            for (patient, arm, c), (tp, fp, ref) in table.items():
                if arm == "combined":
                    a, b, n = table[patient, "previous", c]
                    assert tp >= a and fp <= b and n == ref, (role, patient, c, ms)


def test_target_breakdown():
    from collections import Counter

    target = [r for r in ledger("misses") if r["sample"] == "target" and r["tolerance_ms"] == "100"]
    assert Counter(r["previous"] for r in target) == dict(N=53, X=33, MISSED=25, REVIEW=6, S=15)
    assert Counter(r["patient"] for r in target if r["combined"] == "V") == dict(p09191=3, p02294=1)


def test_raw_replay():
    rows = [r for r in ledger("changes") if r["sample"] != "training" and r["arm"] == "combined"]
    records = verified("replay")["records"]
    assert {r["patient"] for r in rows} <= records.keys()
    for k, item in records.items():
        calls = [r for r in rows if r["patient"] == k]
        assert item["changes"] == sorted(int(r["peak_360hz"]) for r in calls)
        assert item["final"] - item["previous"] == sum(r["previous"] == "MISSED" for r in calls)


def test_stages_and_sensitivity():
    rows = ledger("stages")

    def key(r):
        return r["patient"], r["tolerance_ms"], r["reference_360hz"]

    calls = {key(r): r["combined"] == "V" for r in ledger("misses")}
    assert len(rows) == len(calls)
    assert all(calls[key(r)] == (r["status"] == "recovered") for r in rows)
    study = verified("sensitivity")["independent"]
    for ms, s in study.items():
        assert s["helped"] == 2 and s["added_fp"] == 0 and s["without_largest_gain"] == 1
        assert s["patients_with_misses"] == 16
        assert s["paired_percentiles"][0] == [0, 0]
        changed = [
            r
            for r in rows
            if r["sample"] == "independent" and r["tolerance_ms"] == ms and r["status"] == "recovered"
        ]
        assert len(changed) == 7 and all(float(r["gain_ratio"]) < 0.4 for r in changed)
        assert {r["patient"] for r in changed} == {"p01313", "p06728"}


def test_replication():
    from scripts.lqr_replication import replication
    from scripts.lqr_report import stats

    sample = replication()
    result = verified("replication")
    assert len(sample) == 24 and set(sample) == set(result["records"])
    assert not set(sample).intersection(set().union(*groups().values(), independent(), {"p04558"}))
    hashes = {r["hashes"]["dat"] for r in sample.values()}
    assert len(hashes) == 24
    for path in Path("configs").glob("*.json"):
        if path.name != "lqr-replication.json":
            content = path.read_text(encoding="utf-8")
            assert not any(h in content for h in hashes), path
    records = {
        k: {ms: {arm: np.array(cm) for arm, cm in arms.items()} for ms, arms in row.items()}
        for k, row in result["records"].items()
    }
    actual = stats(records)
    for ms in ("100", "150"):
        for arm, metrics in actual[ms].items():
            saved = result["summary"][ms][arm]
            np.testing.assert_equal(metrics["cm"], saved["cm"])
            assert metrics["V"] == saved["V"] and metrics["V"]["support"] == 109
            assert metrics["gain"] == saved["gain"] and metrics["more_fp"] == saved["more_fp"]
    for k, row in records.items():
        events = result["changes"][k]
        changed = sorted(e[3] for e in events if e[2] == "combined")
        assert changed == sorted({e[3] for e in events if e[2] != "combined"})
        if changed:
            assert result["replayed"][k]["changes"] == changed
        for ms, arms in row.items():
            before, after = arms["previous"], arms["combined"]
            np.testing.assert_equal(before.sum(1)[:4], after.sum(1)[:4])
            assert (after.diagonal()[:4] >= before.diagonal()[:4]).all()
            np.testing.assert_equal(before[:, [1, 3]], after[:, [1, 3]])


def test_pooled_sensitivity():
    first = verified("results")["groups"]["independent"]
    second = verified("replication")["summary"]
    for ms, row in verified("pooled")["pooled"].items():
        assert row["sensitivity"]["patients"] == 72
        assert (
            row["sensitivity"]["helped"]
            == first[ms]["combined"]["helped"] + second[ms]["combined"]["helped"]
        )
        for arm, c in row["all"].items():
            assert c["support"] == 531
            for name in ("correct", "false_positive"):
                assert c[name] == first[ms][arm][name] + second[ms][arm][name]
        reduced = row["without_largest"]
        assert (
            reduced["combined"]["correct"] - reduced["previous"]["correct"]
            == row["sensitivity"]["without_largest_gain"]
        )
