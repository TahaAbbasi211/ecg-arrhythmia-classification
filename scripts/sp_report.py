"""Audit paired counterfactual actions and simultaneous patient-level non-inferiority."""

import json
from hashlib import sha256
import numpy as np
from scipy.stats import beta
from scripts.dro_report import read
from scripts.gs_report import FIELDS, compare, metrics, replay, summary
from scripts.sp_freeze import protocol
from scripts.sp_trace import NEW, STREAM, records_for, traces
from scripts.verify_assets import digest
from src.safe_improvement import improve
from src.research import REPORT, save

MODES = ("screened", "symmetric", "group_safe", "unconstrained", "safe")
FAMILY = 177 * 2


def upper(losses, n, alpha):
    if n < 1 or np.any((losses < 0) | (losses > n)) or not 0 < alpha < 1:
        raise ValueError("Invalid loss counts")
    return np.where(losses == n, 1.0, beta.isf(alpha, losses + 1, np.maximum(1, n - losses)))


def patient_test(cm, ref, candidate, cfg):
    # A draw is a cluster of nine dependent scenarios. Count it only once.
    a, b = metrics(cm, ref), metrics(cm, candidate)
    valid = np.isfinite(a) & np.isfinite(b)
    v_loss = np.any(((b - a) < -1e-12) | (np.isfinite(a) & ~np.isfinite(b)), axis=(0, 3))
    f_loss = np.any((candidate[..., 2] < ref[..., 2]) | (candidate[..., 3] > ref[..., 3]), axis=0)
    joint = np.sum(v_loss | f_loss, axis=0)
    bound = upper(joint, ref.shape[1], cfg["alpha"] / FAMILY)
    supported = valid.all(axis=(0, 1, 3))
    passed = supported & (bound < cfg["loss_probability_margin"])
    return dict(
        v_losses=v_loss.sum(0),
        f_losses=f_loss.sum(0),
        joint=joint,
        upper=bound,
        supported=supported,
        passes=passed,
        strict=passed & (joint == 0),
    )


def comparison(cm, ref, candidate, cfg):
    test = patient_test(cm, ref, candidate, cfg)
    return dict(
        draw=compare(cm, ref, candidate),
        record=compare(cm, ref.mean(1), candidate.mean(1)),
        cohort=compare(cm.sum(0), ref.sum(2).mean(1), candidate.sum(2).mean(1)),
        ni={k: int(test[k].sum()) for k in ("supported", "passes", "strict")},
        any_v=int((test["v_losses"] > 0).sum()),
        any_f=int((test["f_losses"] > 0).sum()),
    )


def evaluate(records, history, model, parent):
    def extension(g, nodes, first, second, flags, ep):
        checks = improve(g, nodes, first, second, flags, parent, model, ep)
        baseline = flags & ~(checks["hold"] & ~checks["additional"])
        return dict(
            symmetric=flags,
            group_safe=baseline,
            unconstrained=baseline & ~(checks["eligible"] & (checks["gain"] > 0)),
            safe=flags & ~checks["hold"],
        )

    return replay(records, history, parent, MODES, extension=extension)


def ceiling(cm, anchor, ref):
    """Best attainable V counts for any veto-only rule, using truth AFTER replay."""
    best = anchor.copy()
    # Undo exactly the losses of correct V, retain every removal of a false V.
    best[..., 6] -= anchor[..., 5]
    best[..., 3] -= anchor[..., 5]
    best[..., 5] = 0
    counts = compare(cm, ref.mean(1), best.mean(1))
    return dict(
        unavoidable_record_f1=counts["f1"]["down"],
        unavoidable_draw_f1=compare(cm, ref, best)["f1"]["down"],
        unreachable_true_f=counts["lost_f"],
    )


def analyze(cm, rows, cfg):
    n = len(cm)
    checks = {ref: patient_test(cm, rows[ref], rows["safe"], cfg) for ref in cfg["references"]}
    eligible = checks["screened"]["strict"] & checks["symmetric"]["strict"]
    totals = {k: r.sum(2).mean(1) for k, r in rows.items()}
    comp = {
        ref: {m: comparison(cm, rows[ref], rows[m], cfg) for m in ("group_safe", "safe", "reverse")}
        for ref in cfg["references"]
    }
    return (
        dict(
            records=n,
            with_v=int((cm[:, 2].sum(-1) > 0).sum()),
            reference_f=int(cm[:, 3].sum()),
            strict_both=int(eligible.sum()),
            accepted=bool(eligible.all()),
            bounds={
                k: ceiling(cm, rows[k], rows[r])
                for k, r in (("symmetric", "screened"), ("screened", "symmetric"))
            },
            average={k: summary(cm.sum(0), v.mean(0)) for k, v in totals.items()},
            comparisons=comp,
        ),
        checks,
        totals,
    )


def main():
    frozen = read("sp-frozen")
    cfg = frozen["protocol"]
    if cfg != protocol():
        raise ValueError("Changed inputs")
    parent = read("gs-frozen")["model"]
    report = dict(frozen=digest(REPORT / "sp-frozen.json"), cohorts={})
    archive = dict(scenarios=cfg["scenarios"], fields=FIELDS, draws=cfg["draws"], cohorts={})
    matrices = []
    results = []
    for db, budget in cfg["budgets"].items():
        records, cm = records_for(db)
        history = traces(db, STREAM)
        if history.shape[2:] != (cfg["draws"], budget, 5):
            raise ValueError("Invalid budget")
        rows = evaluate(records, history, frozen["model"], parent)
        # Exploratory transfer to the other routing policy on its own observed votes.
        rows["reverse"] = evaluate(records, history[::-1], frozen["model"], parent)["safe"]
        result, checks, totals = analyze(cm, rows, cfg)
        report["cohorts"][db] = dict(result, trace=sha256(history.tobytes()).hexdigest())
        archive["cohorts"][db] = dict(
            ids=list(records),
            v_counts=[[int(m[2, 2]), int(m[:, 2].sum()), int(m[2].sum())] for m in cm],
            sums={k: v.sum(1).tolist() for k, v in rows.items() if k != "unconstrained"},
            tests=checks,
        )
        if db != NEW:
            matrices.append(cm)
            results.append(rows)
        print(db, result["strict_both"], result["with_v"], flush=True)
    total = {k: np.concatenate([r[k] for r in results], axis=2) for k in (*MODES, "reverse")}
    cm = np.concatenate(matrices)
    if 2 * (len(cm) + report["cohorts"][NEW]["records"]) != FAMILY:
        raise ValueError("Changed family size")
    previous, _, totals = analyze(cm, total, cfg)
    report["historical"] = dict(
        previous,
        scenarios={
            s: {k: summary(cm.sum(0), v[i]) for k, v in totals.items()}
            for i, s in enumerate(cfg["scenarios"])
        },
    )
    path = REPORT / "sp-records.json"
    path.write_text(
        json.dumps(archive, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
    save(REPORT / "sp-summary.json", dict(report, details=digest(path)))
    print(previous["average"])


if __name__ == "__main__":
    main()
