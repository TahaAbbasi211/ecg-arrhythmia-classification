"""Replay frozen temporal confidence models and matched controls, with full event accounting."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.dro_report import read
from scripts.tcp_fetch import DATABASES, FILE, CONFIRMATION
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.research import CFG, REPORT, save
from src.temporal_review import design, predict, select, CONFIRM, CAP, fusion_risk

OLD = ("mitdb", "edb", "svdb", "ltdb", "ltstdb")
GUARDS = {"conservative": (0.55, 0.25, 0.95, 0.85, 0.05), "strict": (0.65, 0.20, 0.98, 0.90, 0.10)}


def calibration(y, probs):
    mask = y != 4
    truth = (y[mask] == 3).astype(float)
    score = probs[mask, 2]
    if not len(score):
        return dict(n=0, brier=None, ece=None)
    bins = np.minimum(9, (score * 10).astype(int))
    return dict(
        n=len(score),
        brier=float(np.mean((truth - score) ** 2)),
        ece=float(np.abs(np.bincount(bins, weights=truth - score)).sum() / len(score)),
    )


def apply(before, changes):
    after = before.copy()
    for i, updates in enumerate(changes):
        for _, c, k in updates:
            if k not in (0, 2) or c not in (0, 1, 2, 3, 5):
                raise ValueError("Invalid change")
            after[i, c, 3] -= 1
            after[i, c, k] += 1
    assert (after >= 0).all()
    np.testing.assert_array_equal(before.sum(2), after.sum(2))
    np.testing.assert_array_equal(before[:, :, 1], after[:, :, 1])
    return after


def report(before, changes):
    after = apply(before, changes)
    lost = (before - after)[:, 3, 3]
    saved = (before - after)[:, :, 3].sum(1) - lost
    wrong = sum(c != target for group in changes for _, c, target in group)
    sample = np.random.default_rng(CFG["seed"]).integers(
        len(before), size=(CFG["bootstrap"], len(before))
    )
    return dict(
        after=summary(after.sum(0)),
        changes=changes,
        removed=int(saved.sum()),
        lost_F=int(lost.sum()),
        incorrect=int(wrong),
        benefit=int((saved > 0).sum()),
        outside_largest=int(saved.sum() - saved.max()),
        interval=np.quantile(saved[sample].sum(1), [0.025, 0.975]),
    )


CHECKS = {
    "verified": (0.90, 0.5, 0.0, 0.5),
    "tight": (0.95, 0.75, 0.03, 0.35),
    "relaxed": CONFIRM,
    "shape": (0.9, 0.5, 0.0, 1.0),
}


def evaluate(rows, cfg, outputs=None):
    before = np.stack([r["cm"] for r in rows])
    out = dict(
        keys=[r["key"] for r in rows],
        reference_cm=before,
        reference=summary(before.sum(0)),
        details=[
            dict(n=r["n"], begin=r["begin"], reviews=r["reviews"], status=r["status"]) for r in rows
        ],
        models={},
    )
    y = np.concatenate([r["y"] for r in rows])
    controls = ("full", "no_context", "no_proto", "static", "raw", "drop_largest", "unweighted", "risk")
    for name in (*cfg["models"], "raw", *GUARDS, *CHECKS, *("final_" + k for k in controls)):
        base = name.removeprefix("final_")
        mode = "full" if base in GUARDS or base in ("raw", "risk") or base in CHECKS else base
        rule = GUARDS.get(name, cfg["rule"])
        changes = []
        probabilities = []
        for i, r in enumerate(rows):
            ev = r["static" if mode == "static" else "data"]
            if outputs is None:
                proba = predict(cfg["models"][mode], design(ev, mode), base != "raw")
            else:
                proba = outputs["raw" if base == "raw" else mode][i]
            if base == "risk":
                raw = (
                    predict(cfg["models"]["full"], design(ev, "full"), False)
                    if outputs is None
                    else outputs["raw"][i]
                )
                proba = fusion_risk(raw, proba)
            probabilities.append(proba)
            if name.startswith("final_"):
                picks = select(dict(ev, verified=r["data"]["verified"]), proba, rule, CAP, CONFIRM)
            else:
                picks = select(ev, proba, rule, guard=CHECKS.get(name))
            changes.append(
                [[j, int(r["y"][np.searchsorted(ev["ids"], j)]), c] for j, c in picks.items()]
            )
        m = report(before, changes)
        m["calibration"] = calibration(y, np.vstack(probabilities))
        out["models"][name] = m
        print(
            name,
            m["removed"],
            m["incorrect"],
            m["lost_F"],
            m["benefit"],
            m["outside_largest"],
            m["calibration"],
            flush=True,
        )
    return out


def load():
    cfg = read("tcp-frozen")
    if cfg["parent"] != digest(REPORT / "bal-frozen.json") or cfg["external"] != digest(FILE):
        raise ValueError("Parent or cohort changed")
    return cfg


def run(db):
    from scripts.tcp_data import archive, external

    cfg = load()
    groups = external(db) if db in (*DATABASES, CONFIRMATION) else archive(db)
    out = {}
    for arm, rows in groups.items():
        print(db, arm, flush=True)
        out[arm] = evaluate(rows, cfg)
    save(REPORT / f"tcp-{db}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=(*OLD, *DATABASES, CONFIRMATION))
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            run(db)
