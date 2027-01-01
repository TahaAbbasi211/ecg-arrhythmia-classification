"""Diagnose abstentions and compare the fixed verifier with no risk penalty."""

from pathlib import Path
from scripts.hbm_train import split, read, sources, dataset, digest, counts
from src.hbm import scores, apply, GROUPS
from src.cmr_features import FIELDS
from src.research import REPORT, save


def audit(keys, cfg):
    d = dataset(keys)
    x, ok = d["x"], d["ok"] & d["multi_ok"]
    z, eligible = scores(x, ok, d["multi"])
    info = apply(z, eligible, cfg)
    margin = info["margin"]
    active = info["active"]
    unpenalized = eligible & (z > cfg["thresholds"]).any(axis=1)
    both = (d["ref36"] == 2) & (d["ref54"] == 2)
    if (active & ~unpenalized).any():
        raise ValueError("Inconsistent risk penalty")
    cases = {}
    pause = x[:, FIELDS.index("pause")]
    coupling = x[:, FIELDS.index("coupling")]
    late = pause <= 0.85
    mistimed = (coupling <= 0.36) | (coupling >= 0.95)
    for k in sorted(set(d["patient"][both])):
        ix = (k == d["patient"]) & both
        judged = ix & eligible
        cases[k] = dict(
            errors=ix.sum(),
            unavailable=(ix & ~ok).sum(),
            short_pause=(ix & ok & ~eligible & late).sum(),
            coupling_only=(ix & ok & ~eligible & ~late & mistimed).sum(),
            other_gate=(ix & ok & ~eligible & ~late & ~mistimed).sum(),
            below=(judged & ~unpenalized).sum(),
            veto=(judged & unpenalized & ~active).sum(),
            accepted=(ix & active).sum(),
            highest_margin=margin[judged].max() if judged.any() else None,
        )
    routes = {}
    for j, g in enumerate(GROUPS):
        ix = eligible & (info["group"] == j)
        routes[g] = dict(
            confirmed=(ix & both).sum(),
            accepted=(ix & active).sum(),
            best_confirmed=margin[ix & both].max() if (ix & both).any() else None,
            best_control=margin[ix & ~both].max() if (ix & ~both).any() else None,
        )
    return dict(
        patients=cases,
        groups=routes,
        unpenalized=counts(d, unpenalized),
        primary=counts(d, active),
        totals={
            n: sum(r[n] for r in cases.values())
            for n in (
                "errors",
                "unavailable",
                "short_pause",
                "coupling_only",
                "other_gate",
                "below",
                "veto",
                "accepted",
            )
        },
    )


if __name__ == "__main__":
    cfg = read("hbm-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Different model")
    files = [Path("scripts/hbm_diagnostics.py"), REPORT / "hbm-frozen.json"]
    dev, held = split()
    save(
        REPORT / "hbm-diagnostics.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            development=audit(dev, cfg["multi"]),
            held=audit(held, cfg["multi"]),
        ),
    )
