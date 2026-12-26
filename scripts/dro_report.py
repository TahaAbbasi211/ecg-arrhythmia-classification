"""Recheck the training splits, archived comparators, per-patient switches and paired intervals."""

import json
import numpy as np
from scripts.frec_metrics import update, paired, measure
from scripts.vft_metrics import summary
from scripts.verify_assets import digest
from src.dro_policy import NAMES
from src.research import REPORT


def read(name):
    return json.loads((REPORT / f"{name}.json").read_text())


def folds():
    cfg = read("dro-frozen")
    assert cfg["parent"] == digest(REPORT / "mlf-frozen.json")
    part = read("mlf-cross")["folds"]
    patients = set(part[-1]["train"])
    assert len(patients) == 54
    extra = set(read("dro-full")["folds"][-1]["train"]) - patients
    assert len(extra) == 11 and all(p.startswith("sddb-") for p in extra)
    for name in NAMES:
        rows = read(f"dro-{name}")["folds"]
        assert len(rows) == 5 and rows[-1]["sha256"] == cfg["weights"][name]
        drop = {"mitdb-208"} if name.startswith("exclude") else set()
        for row, ref in zip(rows, part, strict=True):
            held = set(ref["test"]) - drop
            train = (patients - held - drop) | (extra if name != "original" else set())
            assert set(row["train"]) == train and set(row["test"]) == held and not train & held
            assert set(row["F_patients"]) <= train
            assert row["counts"][4] == 0
            if name not in ("unclustered", "exclude_plain"):
                assert len(row["clusters"]) == 8 and sum(row["clusters"]) == row["counts"][3]
            else:
                assert not row["clusters"]
    return patients


def comparator(db, arm):
    if db in ("mitdb", "edb"):
        source = read(f"frec-combo-{db}")
        key = "combined"
    else:
        if db == "development":
            source = read("mlf-development")
        else:
            prefix = "mlf-more" if arm == "remaining" else "mlf"
            source = read(f"{prefix}-{db}")["arms"][arm]
        key = "fusion"
    return source["keys"], update(
        np.asarray(source["reference_cm"]), np.asarray(source["models"][key]["by_unit"])
    )


def audit(data, primary):
    a = np.asarray(data["reference_cm"])
    assert a.shape == (len(data["keys"]), 6, 7)
    assert (a >= 0).all() and summary(a.sum(0)) == data["reference"]
    f = a[:, 3].sum(1)
    result = {}
    for name, row in data["models"].items():
        s = np.asarray(row["by_unit"])
        b = update(a, s)
        expected = measure(a.sum(0), s.sum(0))
        for key, value in expected.items():
            np.testing.assert_equal(value, row[key])
        gain = s[:, 3]
        assert int(gain.sum() - gain.max()) == row["outside_largest"]
        assert int((gain > 0).sum()) == row["benefit"]
        assert int((s[:, 0] > 0).sum()) == row["harmed_N"]
        if name == primary:
            np.testing.assert_equal(paired(a, s), data["paired"])
        for i in np.flatnonzero(s.sum(1)):
            before, after = summary(a[i]), summary(b[i])
            assert all(before[k] == after[k] for k in "SV")
            if not s[i, 0]:
                for metric in ("recall", "precision", "f1"):
                    old, new = before["N"][metric], after["N"][metric]
                    assert old is None or (new is not None and new >= old)
        result[name] = dict(
            gain=int(gain.sum()),
            lost_N=int(s[:, 0].sum()),
            other=int(gain.sum() - gain.max()),
            benefit=row["benefit"],
            macro_delta=float((gain[f > 0] / f[f > 0]).mean()),
            changes={u: v.tolist() for u, v in zip(data["keys"], s, strict=True) if v.any()},
        )
    return result


def external(db):
    cfg = read("dro-frozen")
    out = {}
    for prefix, primary in (
        ("dro", "robust"),
        ("dro-support", "confirmed"),
        ("dro-shape", "paired_shape"),
    ):
        results = read(f"{prefix}-{db}")
        assert set(results) == ({"first", "enriched", "remaining"} if db == "ltstdb" else {"full"})
        for arm, data in results.items():
            units, cm = comparator(db, arm)
            assert data["keys"] == units
            np.testing.assert_array_equal(data["reference_cm"], cm)
            if primary == "robust":
                assert list(data["models"]) == cfg["variants"]
            out.setdefault(arm, {}).update(audit(data, primary))
    return out


if __name__ == "__main__":
    folds()
    data = read("dro-development")
    units, cm = comparator("development", None)
    assert units == data["keys"]
    np.testing.assert_array_equal(cm, data["reference_cm"])
    for row in (data, data["without_208"]):
        print(len(row["keys"]), audit(row, "robust")["robust"])
    follow = read("dro-followup-development")
    np.testing.assert_array_equal(cm, follow["reference_cm"])
    print("Development follow-up", audit(follow, "dual_support")["confirmed"])
    for db in ("mitdb", "edb", "ltstdb"):
        for arm, values in external(db).items():
            for k in ("robust", "confirmed", "dual_support", "paired_shape"):
                print(db, arm, k, values[k])
