"""Reproduce the paired F/V assessment using committed, label-blind decision inputs."""

import argparse
import numpy as np
from scripts.cp_report import DATABASES, frozen, read, patient
from scripts.ha_report import replay, audit
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.replay_metric import decide, load, VARIANTS, MODES
from src.research import CFG, REPORT, save


def assess(before, group, cfg, variant):
    after = before.copy()
    lost = np.zeros(4, int)
    unknown = 0
    corrected = 0
    for j, row in enumerate(group.values()):
        rows = row["rows"]
        if not rows:
            continue
        ids, p, y = [np.array([r[i] for r in rows], int) for i in range(3)]
        if (ids < 0).any() or not np.isin(y, range(6)).all():
            raise ValueError("Invalid event")
        switches = decide(ids, p, np.array([r[3:] for r in rows]), cfg, variant)
        for i, c, label in zip(ids, p, y, strict=True):
            if i not in switches:
                continue
            if label == 4:
                unknown += 1
                continue
            new = switches[i]
            if new == label:
                corrected += 1
            if c == label:
                lost[c] += 1
            after[j, label, c] -= 1
            after[j, label, new] += 1
    if (after < 0).any():
        raise ValueError("Broken event accounting")
    np.testing.assert_array_equal(before.sum(2), after.sum(2))
    stable = [0, 1, 4, 5] if variant in ("triage", "sparse") else [0, 1, 4, 5, 6]
    np.testing.assert_array_equal(before[:, :, stable], after[:, :, stable])
    a, b = summary(before.sum(0)), summary(after.sum(0))

    def maintained(c, m):
        x, z = a[c][m], b[c][m]
        if x is None:
            return z is None or z > 0
        return z is not None and z >= x

    safe = all(maintained(c, m) for c in "NSV" for m in ("precision", "recall", "f1"))
    precision = maintained("F", "precision")
    gain = before[:, 2, 3] + before[:, 3, 2] - after[:, 2, 3] - after[:, 3, 2]
    sample = np.random.default_rng(CFG["seed"]).choice(gain, (CFG["bootstrap"], len(gain)))
    return dict(
        after=b,
        corrected=corrected,
        referred=int((after[:, :, 6] - before[:, :, 6]).sum()),
        referred_V=int((after[:, 2, 6] - before[:, 2, 6]).sum()),
        lost_V=int(lost[2]),
        lost_F=int(lost[3]),
        unknown=unknown,
        fewer_errors=int(gain.sum()),
        beneficiaries=int((gain > 0).sum()),
        hurt=int((gain < 0).sum()),
        outside_largest=int(gain.sum() - gain.max(initial=0)),
        interval=np.quantile(sample.sum(1), [0.025, 0.975]).tolist(),
        protected=safe,
        precision=precision,
        success=bool(safe and precision and corrected > 0 and gain.sum() > 0 and not lost[2:].any()),
    )


def ranking(group, names):
    rows = [r["ranking"] for r in group.values()]
    metrics = dict(
        patients=sum("ap" in r for r in rows),
        n=sum(r["n"] for r in rows),
        n_f=sum(r["n_f"] for r in rows),
    )
    for key in ["ap", "auc"]:
        eligible = [r[key] for r in rows if key in r]
        metrics[key] = dict(zip(names, np.mean(eligible, 0).tolist(), strict=True)) if eligible else None
    return metrics


def report(db):
    cfg, _ = load()
    ha = read("ha-" + db)
    cp = read("cp-" + db)
    parent = read("ha-frozen")
    data = read("mr-" + db)
    policy = frozen()["primary"]
    for entry, key, name in [
        (data, "parent", "ha-" + db),
        (data, "frozen", "mr-frozen"),
        (ha, "parent", "cp-" + db),
        (ha, "frozen", "ha-frozen"),
        (cp, "frozen", "cp-frozen"),
    ]:
        if entry[key] != digest(REPORT / (name + ".json")):
            raise ValueError("Changed inputs")
    if data["scores"] != ["domain", "paired", *MODES]:
        raise ValueError("Inconsistent rankings")
    if not data["groups"].keys() == ha["groups"].keys() == cp["groups"].keys():
        raise ValueError("Different arms")
    result = {}
    for arm, group in data["groups"].items():
        old, ref = ha["groups"][arm], cp["groups"][arm]
        if not group.keys() == old.keys() == ref.keys():
            raise ValueError("Different patients")
        cms = []
        for k in group:
            if db + "-" + k in parent["folds"] or (db == "mitdb" and k == "202"):
                raise ValueError("Patient overlap")
            audit(old[k], ref[k], policy)
            baseline = patient(ref[k], policy, "combined")[0]
            cms.append(replay(old[k], baseline, parent, "guarded")[0])
        base = np.stack(cms)
        before = summary(base.sum(0))
        if before != read("ha-summary")[db][arm]["methods"]["guarded"]["after"]:
            raise ValueError("Mismatched guarded parent")
        result[arm] = dict(
            patients=len(group),
            before=before,
            ranking=ranking(group, data["scores"]),
            methods={name: assess(base, group, cfg, name) for name in VARIANTS},
        )
    return result


def controls():
    data = read("mr-controls")
    if data["frozen"] != digest(REPORT / "mr-frozen.json"):
        raise ValueError("Stale negative controls")
    groups = data["groups"]
    if {k: len(v) for k, v in groups.items()} != {"stdb": 28, "ltafdb": 12, "ltafdb2": 16} or set(
        groups["ltafdb"]
    ) & set(groups["ltafdb2"]):
        raise ValueError("Control cohort changed")
    cfg, _ = load()
    parent = read("ha-frozen")
    policy = frozen()["primary"]
    results = {}
    for db, rows in groups.items():
        base = []
        for r in rows.values():
            audit(r["ha"], r["cp"], policy)
            cm = patient(r["cp"], policy, "combined")[0]
            base.append(replay(r["ha"], cm, parent, "guarded")[0])
        base = np.stack(base)
        group = {k: r["metric"] for k, r in rows.items()}
        results[db] = dict(
            patients=len(rows),
            before=summary(base.sum(0)),
            methods={"sparse": assess(base, group, cfg, "sparse")},
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    out = {db: report(db) for db in (*DATABASES, "ltstdb")}
    out["controls"] = controls()
    if args.write:
        save(REPORT / "mr-summary.json", out)
    if out != read("mr-summary"):
        raise ValueError("Summary drift")
    for db, groups in out.items():
        for arm, r in groups.items():
            m = r["methods"]["sparse"]
            print(
                db,
                arm,
                r["patients"],
                m["fewer_errors"],
                m["lost_V"],
                m["lost_F"],
                m["referred"],
                m["success"],
            )
