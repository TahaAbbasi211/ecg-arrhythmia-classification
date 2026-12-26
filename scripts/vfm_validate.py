"""Check the parent F score floor with separate expert, gate and evaluation patients."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.vfm_train import development_inputs, fit
from scripts.vft_metrics import matrix, summary, verify
from src.research import CFG, REPORT, save
from src.vf_moe import route


def separate(subject, ids, fold, eligible):
    test = ids == subject
    parts = np.unique(fold[test])
    if len(parts) != 1:
        raise ValueError("Missing or split patient")
    # Restrict gate training to patients scored by the exact same base models.
    tr = eligible & (fold == parts[0]) & ~test
    return tr, test


def validate(d, vf, use, block, gate):
    y = d["y"][use]
    ids = d["id"][use]
    fold = d["fold"][use]
    conflict = block["t"] != block["c"]
    valid = conflict & np.isin(y, [2, 3])
    target = block["t"] == y
    keys = np.unique(d["id"])
    by_patient = {}
    predictions = {
        name: vf.argmax(1) for name in ("reference", "hybrid", "contrastive", "floor", "removed")
    }
    predictions["hybrid"][use] = block["hybrid"]
    predictions["contrastive"][use] = block["c"]
    decisions = np.zeros(len(y), bool)
    for subject in np.unique(ids):
        tr, test = separate(subject, ids, fold, valid)
        train_ids = np.unique(ids[tr])
        ix = np.flatnonzero(use)[test]
        n = int(conflict[test].sum())
        if not n:
            mode = "agree"
            full = removed = block["t"][test]
        elif len(train_ids) < 2 or len(np.unique(target[tr])) < 2:
            mode = "fallback"
            full = removed = block["hybrid"][test]
        else:
            mode = "fit"
            weights = fit(block["features"][tr], target[tr], ids[tr])
            sub = {k: v[test] for k, v in block.items()}
            out, _ = route(sub, CFG["fs"], dict(gate, weights=weights))
            full, removed = out["moe"], out["no_floor"]
            decisions[test] = True
        predictions["floor"][ix] = full
        predictions["removed"][ix] = removed
        by_patient[subject] = dict(
            fold=int(fold[test][0]),
            mode=mode,
            gate_patients=train_ids.tolist() if mode == "fit" else [],
            disputes=n,
            pairs=int(valid[test].sum()),
            changes=int((full != removed).sum()),
        )
    # Include patients with no eligible calls in all metrics.
    mats = {name: [] for name in predictions}
    for subject in keys:
        m = d["id"] == subject
        missed = d["missed"][d["subjects"] == subject].sum(0)
        for name, p in predictions.items():
            cm = matrix(d["y"][m], p[m], missed)
            verify(mats["reference"][-1] if name != "reference" else cm, cm)
            mats[name].append(cm)
        if subject not in by_patient:
            by_patient[subject] = dict(
                fold=int(d["fold"][m][0]), mode="none", gate_patients=[], disputes=0, pairs=0, changes=0
            )
        for name in ("floor", "removed"):
            by_patient[subject][name] = summary(mats[name][-1])["confusions"]
    pooled = {k: summary(np.sum(v, axis=0)) for k, v in mats.items()}
    for name, p in predictions.items():
        np.testing.assert_array_equal(p[~use], predictions["reference"][~use])
        if not np.isin(p[use], [2, 3]).all():
            raise ValueError("Protected class changed")
        print(
            name,
            pooled[name]["V_to_F"],
            pooled[name]["F_to_V"],
            pooled[name]["confusions"],
            pooled[name]["F"]["f1"],
            flush=True,
        )
    tested = valid & decisions
    changes = predictions["floor"] != predictions["removed"]
    if (
        (changes & ~use).any()
        or not (predictions["floor"][changes] == 2).all()
        or not (predictions["removed"][changes] == 3).all()
    ):
        raise ValueError("Unexpected floor effect")
    return dict(
        pooled=pooled,
        by_patient=by_patient,
        gate_pairs=int(tested.sum()),
        fallback_pairs=int((valid & ~decisions).sum()),
        added_F_by_truth=np.bincount(d["y"][changes], minlength=6),
        gate_errors={k: int((predictions[k][use][tested] != y[tested]).sum()) for k in predictions},
    )


def archived_sensitivity(gate):
    # This counterfactual is exactly reconstructible because each cohort has one native rate.
    out = {}
    for db in gate["cohorts"]:
        r = json.loads((REPORT / f"vfm-{db}.json").read_text())
        name = "moe" if 2 * r["fs"] < gate["target_hz"] else "no_floor"
        current, candidate = [r["models"][k] for k in ("moe", name)]
        before, after = [np.array(row["cm"]) for row in (current, candidate)]
        verify(before, after)
        delta = np.asarray(candidate["delta_V_by_unit"]) - np.asarray(current["delta_V_by_unit"])
        if (delta > 0).any():
            raise ValueError("Floor removal cannot add V")
        np.testing.assert_array_equal(delta.sum(0), after[:, 2] - before[:, 2])
        changes = delta[:, 3] - delta[:, 2]
        out[db] = dict(
            source=name,
            original=summary(before),
            removed=summary(after),
            added_F_by_truth=(-delta.sum(0)).tolist(),
            delta_by_unit=dict(zip(r["keys"], changes.tolist(), strict=True)),
        )
    return out


if __name__ == "__main__":
    with threadpool_limits(1):
        d, vf, use, block, rules, _ = development_inputs()
        gate = json.loads((REPORT / "vfm-frozen.json").read_text())
        if gate["rules"] != rules:
            raise ValueError("Expert thresholds changed")
        result = validate(d, vf, use, block, gate)
        result["retrospective"] = archived_sensitivity(gate)
        save(REPORT / "vfm-floor-study.json", result)
