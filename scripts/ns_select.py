"""Choose an operating point on patient-held-out development predictions only."""

from itertools import product
import json
from pathlib import Path
import numpy as np
from scripts.ns_train import data
from scripts.s_select import summary, counts
from scripts.verify_assets import digest
from src.ns_decision import revise, combine, regular_score
from src.ns_rhythm import WIDTHS
from src.r_verify import confirm
from src.research import REPORT, RUN, save

CUTOFFS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4)
RR_FLOORS = (0, 0.7, 0.8, 0.85, 0.9, 0.95, 1)
CORRELATIONS = (-1, 0.5, 0.75, 0.9, 0.95)


def choose(pred, removed, prob, x, y, domain):
    # A correction must have a matched N reference. Suppressed events never enter selection.
    ids = (pred == 1) & ~removed
    prob, x, y, domain = prob[ids], x[ids], y[ids], domain[ids]
    total = np.bincount(domain[y == 0], minlength=2)
    if not total.all():
        raise ValueError("Missing development source")
    options = []
    for setting in product(CUTOFFS, RR_FLOORS, CORRELATIONS):
        cutoff, rr, corr = setting
        change = (prob <= cutoff) & (x[:, 0] >= rr) & (x[:, 108] >= corr)
        if (y[change] != 0).any():
            continue
        corrected = np.bincount(domain[change], minlength=2)
        if not corrected.all():
            continue
        options.append(
            dict(setting=setting, corrected=corrected, minimum_fraction=float((corrected / total).min()))
        )
    if not options:
        return None
    best = max(
        options,
        key=lambda o: (
            o["minimum_fraction"],
            sum(o["corrected"]),
            -o["setting"][0],
            o["setting"][1],
            o["setting"][2],
        ),
    )
    return dict(**best, eligible=len(options), total=total)


def select():
    d = data()
    x = np.load(RUN / "ns-x.npy")
    scores = combine({name: np.load(RUN / f"ns-{name}.npy") for name in WIDTHS})
    scores["regular"] = regular_score(scores["consensus"], x)
    scores["strict"] = scores["consensus"]
    parent = json.loads((REPORT / "r-frozen.json").read_text())
    pred = d["scores"].argmax(1)
    z = np.load(RUN / "r-input.npy")
    removed = confirm(
        pred, np.load(RUN / "r-shape.npy"), np.load(RUN / "r-timing.npy"), z, parent["rules"], "S"
    )
    y = d["y"]
    if (y[removed] != 5).any():
        raise ValueError("Development peak filter changed")
    domain = np.char.startswith(d["id"], "incartdb-").astype(int)
    reference = counts(y[~removed], pred[~removed], d["missed"].sum(0))
    archived = json.loads((REPORT / "r-development.json").read_text())["results"]["pooled"]["base-S"][
        "cm"
    ]
    for mode in reference:
        np.testing.assert_array_equal(reference[mode], archived[mode])
    results = {}
    for name, p in scores.items():
        if name == "strict":
            # Fixed specificity control. No search or requirement to change both sources.
            best = dict(setting=(0.005, 0.9, 0.9))
        else:
            best = choose(pred, removed, p, x, y, domain)
        if best is None:
            continue
        out = revise(pred, removed, p, x, best["setting"])
        if name != "strict" and (y[pred != out] != 0).any():
            raise ValueError("Unexpected false correction")
        best["changed_by_truth"] = np.bincount(y[pred != out], minlength=6)
        cm = counts(y[~removed], out[~removed], d["missed"].sum(0))
        results[name] = dict(**best, metrics=summary(cm), cm=cm)
        print(name, best, summary(cm)["full"]["S_precision"], flush=True)
    # Prefer agreement of all three feature configurations as primary.
    if "consensus" not in results:
        raise ValueError("No consensus operating point")
    save(REPORT / "ns-selection.json", dict(reference=summary(reference), cm=reference, models=results))
    exports = json.loads((REPORT / "ns-exports.json").read_text())
    for name, info in exports.items():
        if digest(RUN / f"ns-{name}.json") != info["sha256"]:
            raise ValueError("Export changed")
    save(
        REPORT / "ns-frozen.json",
        dict(
            primary="consensus",
            models=exports,
            settings={k: v["setting"] for k, v in results.items()},
            peak_filter=parent["models"]["shape"],
            rule=parent["rules"]["S"],
            baseline=digest(Path("export/ecg_model_v3.json")),
            retrospective=["mitdb", "svdb", "edb", "ltdb"],
        ),
    )


if __name__ == "__main__":
    select()
