"""Replay all F decisions, patient risks and coverage from compact evaluation logs."""

import argparse
import json
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.metrics import ratio
from src.conformal_review import fit, select
from src.research import CFG, REPORT, save

MANIFEST = Path("configs/conformal-leipzig.json")
DATABASES = ("leipzig", "mitdb", "svdb", "ltdb")


def frozen():
    cfg = read("cp-frozen")
    if (
        cfg["parent"] != digest(REPORT / "tcp-frozen.json")
        or cfg["calibration"] != "edb"
        or len(cfg["groups"]) != 79
    ):
        raise ValueError("Changed calibration inputs")
    rules = {
        name: fit(cfg["groups"], a, a)
        for name, a in (("primary", 0.1), ("strict", 0.05), ("relaxed", 0.2))
    }
    if rules != cfg["rules"]:
        raise ValueError("Changed selection rule")
    return rules


def patient(row, policy, mode):
    before = np.array(row["cm"])
    calls = row["calls"]
    if before.shape != (6, 7) or len({i for i, _, _ in calls}) != len(calls):
        raise ValueError("Invalid patient log")
    counted = np.bincount([y for _, _, y in calls if y != 4], minlength=6)
    np.testing.assert_array_equal(before[:, 3], counted)
    after = before.copy()
    scored, covered, referred, unknown = 0, True, 0, 0
    decisions = select({i: s for i, s, _ in calls}, policy, mode)
    for i, score, y in calls:
        labels, action = decisions[i]
        if score is not None and y != 4:
            scored += 1
            covered &= ("F" if y == 3 else "other") in labels.split("|")
        if action == "REVIEW":
            referred += 1
            if y == 4:
                unknown += 1
            else:
                after[y, 3] -= 1
                after[y, 6] += 1
    np.testing.assert_array_equal(after.sum(1), before.sum(1))
    np.testing.assert_array_equal(after[:, [0, 1, 2, 4, 5]], before[:, [0, 1, 2, 4, 5]])
    if (after < 0).any():
        raise ValueError("Unaccounted change")
    tp = int(after[3, 3])
    fp = int(after[:, 3].sum()) - tp
    lost = int(before[3, 3]) - tp
    removed = int(before[:, 3].sum()) - fp - tp - lost
    return after, dict(
        tp=tp,
        fp=fp,
        referred=referred,
        unknown=unknown,
        unknown_kept=len(calls) - referred - tp - fp,
        deferred_tp=lost,
        deferred_fp=removed,
        scored=scored,
        risk=ratio(fp, scored),
        covered=bool(covered) if scored else None,
    )


def evaluate(rows, policy, mode="combined"):
    after = np.zeros((6, 7), int)
    units = {}
    for k, row in rows.items():
        cm, units[k] = patient(row, policy, mode)
        after += cm
    eligible = [u for u in units.values() if u["scored"]]
    risks = [u["risk"] for u in eligible]
    removed = np.array([u["deferred_fp"] for u in units.values()])
    sample = np.random.default_rng(CFG["seed"]).choice(removed, size=(CFG["bootstrap"], len(rows)))

    def total(key):
        return sum(u[key] for u in units.values())

    return dict(
        auto=summary(after)["F"],
        tp=total("tp"),
        fp=total("fp"),
        deferred_tp=total("deferred_tp"),
        deferred_fp=total("deferred_fp"),
        referred=total("referred"),
        unknown_referred=total("unknown"),
        unknown_kept=total("unknown_kept"),
        outside_largest=int(removed.sum() - removed.max()),
        deferred_fp_interval=np.quantile(sample.sum(1), [0.025, 0.975]).tolist(),
        eligible=len(eligible),
        coverage=ratio(sum(u["covered"] for u in eligible), len(eligible)),
        risk=ratio(sum(risks), len(eligible)),
        worst=max(risks, default=None),
        above_budget=sum(v > policy["budget"] for v in risks),
    )


def report(db):
    rules = frozen()
    log = read("cp-" + db)
    if log["frozen"] != digest(REPORT / "cp-frozen.json"):
        raise ValueError("Stale calibration")
    groups = log["groups"]
    if db == "leipzig":
        manifest = json.loads(MANIFEST.read_text())
        if log["manifest"] != digest(MANIFEST) or set(groups) != {"positive", "controls"}:
            raise ValueError("Manifest drift")
        for arm, rows in groups.items():
            if set(rows) != {k for k, r in manifest.items() if bool(r["n_f"]) == (arm == "positive")}:
                raise ValueError("Patient split drift")
            for k, row in rows.items():
                if sum(row["cm"][3]) != manifest[k]["n_f"] or row["status"] != "ok":
                    raise ValueError("Missing signal or missed reference")
    out = {}
    for arm, rows in groups.items():
        cm = np.sum([r["cm"] for r in rows.values()], axis=0)
        methods = {k: evaluate(rows, policy) for k, policy in rules.items()}
        for mode in ("sets", "risk", "capped"):
            methods[mode] = evaluate(rows, rules["primary"], mode)
        out[arm] = dict(
            patients=len(rows),
            before=summary(cm),
            cm=cm.tolist(),
            proposed=sum(len(r["calls"]) for r in rows.values()),
            methods=methods,
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    result = {db: report(db) for db in DATABASES}
    if parser.parse_args().write:
        save(REPORT / "cp-summary.json", result)
    if result != read("cp-summary"):
        raise ValueError("Summary drift")
    for db, groups in result.items():
        for arm, r in groups.items():
            print(db, arm, r["patients"], r["before"]["F"], r["methods"]["primary"])
