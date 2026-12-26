"""Audit disjoint supports, matched comparators and patient concentration without ECG or Torch."""

import numpy as np
from scripts.dro_report import read, audit, comparator
from scripts.frec_metrics import update
from scripts.verify_assets import digest
from src.shot_policy import NAMES
from src.research import REPORT

SOURCES = ("development", "mitdb", "edb", "ltstdb", "svdb", "ltdb")


def folds():
    cfg = read("shot-frozen")
    assert cfg["parent"] == digest(REPORT / "dro-frozen.json")
    assert cfg["primary"] == "shot_5" and set(cfg["weights"]) == set(NAMES)
    base = read("dro-full")["folds"]
    patients = set(read("shot-development")["keys"])
    for name in NAMES:
        rows = read(f"shot-{name}")["folds"]
        assert rows[-1]["sha256"] == cfg["weights"][name]
        seen = []
        for row, ref in zip(rows, base, strict=True):
            excluded = {"mitdb-208"} if name.startswith("exclude") else set()
            assert set(row["train"]) == set(ref["train"]) - excluded
            assert set(row["tasks"]) <= set(row["train"])
            assert set(row["test"]) == set(ref["test"])
            assert not set(row["train"]) & set(row["test"])
            assert sum(row["episodes"]) == 3200 and min(row["episodes"]) > 0
            seen.extend(row["test"])
        assert sorted(seen) == sorted(patients)
    return cfg


def reference(db, arm):
    if db in ("ltdb", "svdb"):
        r = read(f"frec-combo-{db}")
        key = "combined"
    else:
        r = read("dro-followup-development") if db == "development" else read(f"dro-support-{db}")[arm]
        key = "confirmed"
        units, baseline = comparator(db, arm)
        assert units == r["keys"]
        np.testing.assert_array_equal(baseline, r["reference_cm"])
    cm = update(np.array(r["reference_cm"]), np.array(r["models"][key]["by_unit"]))
    return dict(zip(r["keys"], cm, strict=True))


def check(data, ref, primary, field="shots"):
    units = data["keys"]
    assert sorted(ref) == units and len(units) == len(data["details"])
    before = np.array(data["reference_cm"])
    stats = audit(data, primary)[primary]
    eligible = []
    for i, (key, row) in enumerate(zip(units, data["details"], strict=True)):
        n, stop, begin = row["n"], row["stop"], row["begin"]
        assert stop == n // 5 and begin == min(n, stop + 3)
        np.testing.assert_array_equal(ref[key], before[i] + np.array(row["removed"]))
        shots = row[field]
        assert len(shots) == 3 and min(shots) >= 0 and max(shots) <= 5
        assert sum(shots) <= row.get("requested", stop)
        if "requested" in row:
            assert 0 <= row["requested"] <= min(15, stop)
        eligible.append(shots[0] > 0 and shots[2] > 0)
        changed = sum(data["models"][primary]["by_unit"][i])
        assert changed <= 3 and (not changed or eligible[-1])
    assert not data["ignored"][primary]
    f = before[:, 3].sum(1)
    return dict(
        **stats,
        units=len(units),
        supported=sum(eligible),
        positive=int((f > 0).sum()),
        supported_F=int(f[eligible].sum()),
        total_F=int(f.sum()),
        TP=int(before[:, 3, 3].sum()),
    )


def verify(db):
    cfg = read("shot-frozen")
    base = read(f"shot-{db}")
    if db == "development":
        base = {"full": base}
    follow = read(f"shot-follow-{db}")
    active = read(f"shot-active-{db}")
    assert (
        set(base)
        == set(follow)
        == set(active)
        == ({"first", "enriched", "remaining"} if db == "ltstdb" else {"full"})
    )
    results = {}
    for arm, data in base.items():
        ref = reference(db, arm)
        assert list(data["models"]) == cfg["variants"]
        scores = check(data, ref, cfg["primary"])
        for x in (follow[arm], active[arm]):
            assert x["keys"] == data["keys"]
            np.testing.assert_array_equal(x["reference_cm"], data["reference_cm"])
        budget = check(follow[arm], ref, "budget", "budget_shots")
        diverse = check(active[arm], ref, "budget")
        results[arm] = dict(primary=scores, budget=budget, active=diverse)
        if db == "development":
            ref.pop("mitdb-208")
            check(data["without_208"], ref, cfg["primary"])
    return results


if __name__ == "__main__":
    folds()
    for db in SOURCES:
        for arm, result in verify(db).items():
            print(db, arm, result["primary"])
            for name in ("budget", "active"):
                d = result[name]
                print(name, d["supported"], d["gain"], d["lost_N"], d["benefit"])
