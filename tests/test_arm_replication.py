"""Check separation, cycle counting, sensitivity and complete paired outcomes."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.arm_data import manifest, used
from scripts.arm_repeat import count_cycles, selection, rank
from scripts.arm_replication import groups, sources
from scripts.arm_report import table, events
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT


def test_cycle_count_uses_beats_only():
    rr = np.full(30, 250)
    rr[12:14] = [160, 280]
    ann = SimpleNamespace(sample=np.r_[0, rr.cumsum()], symbol=["N"] * 30 + ["S"])
    assert count_cycles(ann) == dict(N=30, S=1, cycles=1)
    ann.symbol[13] = "S"
    assert count_cycles(ann)["cycles"] == 0
    ann.symbol = ["+"] * 31
    assert count_cycles(ann) == dict(N=0, S=0, cycles=0)
    with pytest.raises(ValueError):
        rank({})
    with pytest.raises(ValueError):
        groups({"a": {}}, {"a": {}})


def test_independent_waveforms():
    d = selection()
    history = used() | manifest()["records"]
    assert not set(history) & set(d["counts"])
    assert rank(d["counts"]) == list(d["records"])
    hashes = [v["dat"] for v in [*history.values(), *d["records"].values()]]
    assert len(set(hashes)) == len(hashes)
    assert set(d["records"]) == set(d["yield"])
    for k, v in d["yield"].items():
        assert d["counts"][k]["N"] >= 100 and d["counts"][k]["S"] > 0
        assert v["sparse"] == (v["raw"] * 60 * v["fs"] < 10 * v["samples"])


def test_replication_results():
    result = read("arm-replication")
    first = read("arm-results")["records"]["held"]
    d = selection()
    rows = result["records"]
    assert set(rows) == {k for k, v in d["yield"].items() if v["sparse"]}
    assert result["sources"] == sources()
    assert json.loads(json.dumps(groups(first, rows), default=lambda v: v.tolist())) == result["groups"]
    assert table(dict(replication=rows)) == (REPORT / "arm-replication.csv").read_text()
    assert events(dict(replication=rows)) == (REPORT / "arm-replication-events.csv").read_text()
    for j, t in enumerate(("36", "54"), 2):
        omitted = result["omitted"]["p02571"]
        assert omitted["threshold"] == 0.84 and omitted[t]["cm"][1][1] == 84
        for k, r in rows.items():
            base = np.array(r[t]["previous"]["cm"])
            assert base[1].sum() == d["counts"][k]["S"]
            for variant in r[t].values():
                cm = np.array(variant["cm"])
                np.testing.assert_equal(base[:, [0, 2, 3, 5, 6]], cm[:, [0, 2, 3, 5, 6]])
                np.testing.assert_equal(cm.sum(1), base.sum(1))
            cm = np.array(r[t]["adaptive"]["cm"])
            change = np.bincount(["NSVFQU".index(e[j]) for e in r["events"]], minlength=6)
            change[4] = 0
            np.testing.assert_equal(base[:, 1] - cm[:, 1], change)
            assert len({e[0] for e in r["events"]}) == len(r["events"])
            assert r[t]["previous"]["calls"][0] - r[t]["adaptive"]["calls"][0] == len(r["events"])
            assert base[1, 1] == cm[1, 1]


def test_remaining_errors_are_accounted_for():
    audit = read("arm-audit")
    assert all(digest(Path(k)) == h for k, h in audit["sources"].items())
    rows = read("arm-results")["records"]
    changed = {k: r for k, r in rows["development"].items() if r["events"]}
    held = rows["held"] | read("arm-replication")["records"]
    records = changed | held
    assert set(records) == set(audit["remaining"])
    for k, r in records.items():
        for t in ("36", "54"):
            cm = np.array(r[t]["adaptive"]["cm"])
            assert cm[:, 1].sum() - cm[1, 1] == sum(audit["remaining"][k][t].values())
            if k in held:
                np.testing.assert_equal(cm, r[t]["previous"]["cm"])
    assert audit["remaining"]["p08330"]["36"] == {"rhythm": 120}
    assert audit["remaining"]["p02571"]["36"]["below_threshold"] == 46
