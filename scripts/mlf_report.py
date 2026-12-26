"""Recompute paired outcomes and concentration from committed event counts without model weights."""

import json
from pathlib import Path
import numpy as np
from scripts.frec_metrics import update, paired, measure
from scripts.vft_metrics import summary
from scripts.verify_assets import digest
from src.research import REPORT


def read(name):
    return json.loads((REPORT / f"mlf-{name}.json").read_text())


def audit(data):
    before = np.asarray(data["reference_cm"])
    units = data["keys"]
    assert before.shape == (len(units), 6, 7) and len(units) == len(set(units))
    assert (before >= 0).all() and summary(before.sum(0)) == data["reference"]
    f = before[:, 3].sum(1)
    positive = f > 0
    results = {}
    for name, row in data["models"].items():
        changes = np.asarray(row["by_unit"])
        after = update(before, changes)
        expected = measure(before.sum(0), changes.sum(0))
        for key, value in expected.items():
            np.testing.assert_equal(value, row[key])
        gain = changes[:, 3]
        assert int((gain > 0).sum()) == row["benefit"]
        assert int((changes[:, 0] > 0).sum()) == row["harmed_N"]
        assert int(gain.sum() - gain.max()) == row["outside_largest"]
        if name == "fusion":
            np.testing.assert_equal(paired(before, changes), data["paired"])
            for left, right in zip(before, after, strict=True):
                a, b = summary(left), summary(right)
                assert a["S"] == b["S"] and a["V"] == b["V"]
        results[name] = dict(
            macro_delta=float(np.mean(gain[positive] / f[positive])) if positive.any() else None,
            largest_share=float(gain.max() / gain.sum()) if gain.sum() else None,
            other_gains=row["outside_largest"],
            lost_N=row["lost_N"],
            gained_F=int(gain.sum()),
            affected={u: v.tolist() for u, v in zip(units, changes, strict=True) if v.any()},
        )
    results["cross"]["paired_F_recall"] = paired(before, np.asarray(data["models"]["cross"]["by_unit"]))[
        "F"
    ]["recall"]
    return dict(units=len(units), positive=int(positive.sum()), largest_F=int(f.max()), models=results)


def external(db, remaining=False):
    cfg = read("frozen")
    data = read(("more-" if remaining else "") + db)
    if db == "mitdb":
        old = json.loads((REPORT / "frec-combo-mitdb.json").read_text())
        full = data["arms"]["full"]
        assert full["keys"] == old["keys"]
        np.testing.assert_array_equal(
            full["reference_cm"],
            update(np.array(old["reference_cm"]), np.array(old["models"]["combined"]["by_unit"])),
        )
    else:
        path = Path(f"configs/mlf-{db}.json")
        assert digest(path) == cfg["manifests"][db]
        inventory = json.loads(path.read_text())
        expected = {(key, b["start"]) for key, r in inventory.items() for b in r["blocks"].values()}
        if remaining:
            more = json.loads(Path(f"configs/mlf-more-{db}.json").read_text())
            extra = {(key, int(s)) for key, r in more.items() for s in r}
            assert not expected & extra
            expected = extra
        observed = {
            (r["key"], r["start"] if remaining else inventory[r["key"]]["blocks"][r["arm"]]["start"])
            for r in data["audit"]
        }
        assert expected == observed and len(expected) == len(data["audit"])
        for arm, result in data["arms"].items():
            subset = [r for r in data["audit"] if r["arm"] == arm and r["references"]]
            assert sorted({inventory[r["key"]]["patient"] for r in subset}) == result["keys"]
            assert set(result["models"]) == set(cfg["variants"]) | {"ranking_only"}
    return {arm: audit(row) for arm, row in data["arms"].items()}


if __name__ == "__main__":
    print("Development", audit(read("development"))["models"]["fusion"])
    print("Sensitivity", audit(read("sensitivity")["result"])["models"]["fusion"])
    print("Equal F", audit(read("equal")["result"])["models"]["fusion"])
    for db in ("mitdb", "ltstdb", "sddb"):
        for remaining in [False] if db == "mitdb" else [False, True]:
            for arm, values in external(db, remaining).items():
                print(
                    db,
                    arm,
                    values["units"],
                    values["positive"],
                    values["models"]["fusion"],
                    values["models"]["cross"],
                )
