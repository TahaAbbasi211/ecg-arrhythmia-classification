"""Rematch full timelines and audit contrast sensitivity to individual training patients."""

from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.lrc_train import fit, examples
from scripts.rsn_metrics import measure, reference
from scripts.verify_assets import digest
from src.lrc import policy, scores
from src.research import REPORT, save


def replay(k, row, frozen):
    with np.load(cache(k)) as data:
        grids, d = policy(dict(data), frozen)
    p, pred = grids["adaptive"]
    ix = np.flatnonzero(grids["previous"][1] == 1)
    t, y = reference(k)
    result = {}
    for tol in (36, 54):
        for name in ("previous", "adaptive"):
            q, calls = grids[name]
            np.testing.assert_equal(measure(q, t, y, tol, calls)["cm"], row[str(tol)][name]["cm"])
        truth = labels(p, t, y, tol)[ix]
        false = (truth != 4) & (truth != 1) & (pred[ix] == 1)
        result[str(tol)] = dict(
            remaining=int(false.sum()),
            eligible_false=int((false & d["eligible"]).sum()),
            eligible_true=int(((truth == 1) & d["eligible"]).sum()),
            short_segments=int((false & (d["size"] < 4)).sum()),
        )
    return result


def refits(rows, frozen):
    """Keep the two operating thresholds fixed. Only change the contrast fit."""
    keep = {k: rows[k] for k in frozen["model"]["triplets"]}
    eligible = {k: d for k, d in rows.items() if scores(d, frozen["model"])["eligible"].any()}
    thresholds = np.asarray(frozen["limits"]["adaptive"])
    out = {}
    stable = {}
    for j, d in eligible.items():
        s = scores(d, frozen["model"])
        stable[j] = s["eligible"] & (s["adaptive"] > thresholds[s["frequent"].astype(int)])
    for k in keep:
        model = fit({j: r for j, r in keep.items() if j != k})
        result = {}
        for j, d in eligible.items():
            s = scores(d, model)
            boundary = thresholds[s["frequent"].astype(int)]
            suppress = s["eligible"] & (s["adaptive"] > boundary)
            stable[j] &= suppress
            strict = s["eligible"] & (s["adaptive"] > boundary + 0.005)
            truth = d["truth"][:, suppress]
            lost = (truth == 1).sum(1)
            reduced = ((truth != 1) & (truth != 4)).sum(1)
            if lost.any() or reduced.any():
                result[j] = dict(
                    lost=lost, reduced=reduced, strict_lost=(d["truth"][:, strict] == 1).sum(1)
                )
        out[k] = result
    retained = {}
    for k, mask in stable.items():
        truth = eligible[k]["truth"][:, mask]
        retained[k] = ((truth != 4) & (truth != 1)).sum(1)
    return dict(refits=out, retained=retained)


if __name__ == "__main__":
    rows = read("lrc-results")["records"]
    changed = {k: r for k, r in rows["development"].items() if r["events"]}
    frozen = read("lrc-frozen")
    paths = [Path("scripts/lrc_audit.py"), REPORT / "lrc-results.json", REPORT / "lrc-frozen.json"]
    save(
        REPORT / "lrc-audit.json",
        dict(
            sources={p.as_posix(): digest(p) for p in paths},
            replay={k: replay(k, r, frozen) for k, r in (changed | rows["held"]).items()},
            **refits(examples(), frozen),
        ),
    )
