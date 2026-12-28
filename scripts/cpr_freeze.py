"""Lock donor bank and source calibrators before evaluating residual S recovery."""

from pathlib import Path
import numpy as np
from scripts.cpr_cache import collect, cohorts, links, patient
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpr import make_bank, evidence, calibrate, MODES, probability, decisions
from src.research import REPORT
from scripts.tg_report import write


def protocol():
    groups = cohorts()
    mapping = links()
    people = {key: sorted({patient(*item, mapping) for item in items}) for key, items in groups.items()}
    saved = read("mst-frozen")["protocol"]["patients"]
    for k, v in saved.items():
        if people[k] != v:
            raise ValueError("Changed patient partition")
    train = set(people["fit"])
    cal = set(people["calibrate"])
    other = set().union(*(v for k, v in people.items() if k not in ("fit", "calibrate")))
    if train & cal or (train | cal) & other or people["target"] != ["svdb-852"]:
        raise ValueError("Patient overlap")
    files = [REPORT / (v + ".json") for v in ("mst-frozen", "mst-records", "mst-summary")]
    files += [
        Path(p)
        for p in (
            "src/cpr.py",
            "scripts/cpr_freeze.py",
            "scripts/cpr_cache.py",
            "src/mst_guard.py",
            "scripts/mst_report.py",
            "src/mst_model.py",
            "src/encoder_rank.py",
        )
    ]
    return dict(groups=people, sources={p.as_posix(): digest(p) for p in files})


def train():
    info = protocol()
    data = {name: collect(cohorts()[name]) for name in ("fit", "calibrate")}
    x, _, _, y, u = data["fit"]
    bank = make_bank(x, y, u)
    x, p, _, y, u = data["calibrate"]
    h = evidence(x, p, u, bank)
    heads = {mode: calibrate(h, y, u, mode) for mode in MODES}
    for name, (x, p, _, y, u) in data.items():
        h = evidence(x, p, u, bank)
        domains = np.array([v.split("-")[0] for v in u])
        q = np.empty(len(y))
        for d in np.unique(domains):
            use = domains == d
            q[use] = probability(h[use], "full", heads["full"], d)
        r = decisions(x, h, q)
        print(name, len(y), len(set(u)), np.bincount(y[r > 0], minlength=6), flush=True)
    return dict(protocol=info, bank=bank, heads=heads)


if __name__ == "__main__":
    write(REPORT / "cpr-frozen.json", train())
