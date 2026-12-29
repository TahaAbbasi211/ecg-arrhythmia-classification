"""Identify overlapping reasons for abstention after freezing all decisions."""

from pathlib import Path
import numpy as np
from scripts.lsb_report import cohorts, settings, cache
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.ccm import risks
from src.lsb import evaluate
from src.research import REPORT, save
from scripts.br_report import measure, apply_moves
from scripts.svc_report import summarize, TOLERANCES


def reviewed_replay(item, verified, cfg):
    """Apply confirmed references only in a separate retrospective comparison."""
    with np.load(cache(*item)) as f:
        a = dict(f)
    decisions, stats = evaluate(a, cfg)
    automated = decisions["full"]
    reviewed = automated.copy()
    peaks = {r["peak_360hz"] for r in verified if r["symbol"] == "S"}
    idx = a["idx"][stats["route"] == 2]
    chosen = idx[np.isin(a["p"][idx], list(peaks))]
    if len(chosen) != len(peaks) or (automated[chosen] != 2).any():
        raise ValueError("Invalid review match")
    reviewed[chosen] = 1
    result = {}
    for t in TOLERANCES:
        data = measure(a, a["keep"], dict(auto=automated, reviewed=reviewed), int(t))
        before = apply_moves(data["before"], data["auto"])
        moves = data["reviewed"] - data["auto"]
        if moves[1, 1] != len(chosen) or moves.sum() != len(chosen):
            raise ValueError("Disagreement with matched reference grid")
        result[t] = summarize({item: dict(before=before, reviewed=moves[:, 1])}, "reviewed")
    return result


def audit(rows, cfg):
    rejected = []
    cases = []
    for item in rows:
        with np.load(cache(*item)) as f:
            a = dict(f)
        decisions, s = evaluate(a, cfg)
        idx = a["idx"]
        check = np.column_stack(
            [
                s["benefit"] <= cfg["limit"],
                s["margin"] <= 0,
                a["x"][:, 0] >= 0.8,
                a["x"][:, 2] >= 2,
                a["bank"][:, 2] <= 0.2,
                a["bank"][:, 7] < 0.25,
            ]
        )
        if not np.array_equal(~check.any(1), decisions["full"][idx] == 1):
            raise ValueError("Inconsistent gate replay")
        rejected.append(check[a["y"][idx] == 1])
        for j in np.flatnonzero(a["conflict"]):
            keep, change = risks(a["prob"])
            cases.append(
                dict(
                    peak_360hz=int(a["p"][idx[j]]),
                    previous=a["prob"][j],
                    shift=s["adapted"][j],
                    updated=s["probabilities"][j],
                    margin=s["margin"][j],
                    old_saving=keep[j] - change[j],
                    saving=s["benefit"][j],
                    decision=int(decisions["full"][idx[j]]),
                )
            )
    v = np.concatenate(rejected)
    return dict(
        candidate_s=len(v), blocked=v.sum(0), sole_blocker=v[v.sum(1) == 1].sum(0), conflicts=cases
    )


if __name__ == "__main__":
    cfg, _ = settings()
    sets = cohorts()
    out = {k: audit(sets[k], cfg) for k in ("target", "fresh", "controls")}
    verified = read("lsb-852")["records"]
    cases = out["target"]["conflicts"]
    if {r["peak_360hz"] for r in cases} != {r["peak_360hz"] for r in verified}:
        raise ValueError("Conflict peaks changed")
    for k, r in out.items():
        print(k, r["candidate_s"], r["blocked"], r["sole_blocker"])
    save(
        REPORT / "lsb-diagnostics.json",
        dict(
            groups=out,
            reference_assisted_852=reviewed_replay(sets["target"][0], verified, cfg),
            order=["cost", "prototype", "coupling", "sum_rr", "density", "anchor"],
            sources={
                str(path.as_posix()): digest(path)
                for path in (
                    Path("scripts/lsb_diagnostics.py"),
                    REPORT / "lsb-852.json",
                    REPORT / "lsb-summary.json",
                )
            },
        ),
    )
