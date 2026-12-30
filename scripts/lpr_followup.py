"""Score the fixed isolated-beat extension and replay the first experiment."""

from pathlib import Path
from functools import partial
import numpy as np
from scripts.dro_report import read
from scripts.lpr_report import score as measure, groups, sources as original, table
from scripts.lpr_data import previous, selection
from scripts.lpr_cache import development, held
from scripts.lpr_repeat import cohort, FILE
from scripts.verify_assets import digest
from src.lpr_isolated import policy
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        Path("src/lpr_isolated.py"),
        Path("scripts/lpr_repeat.py"),
        Path("scripts/lpr_followup.py"),
        REPORT / "lpr-results.json",
    ]
    return original() | {f.as_posix(): digest(f) for f in files}


score = partial(measure, decide=policy)

if __name__ == "__main__":
    old = read("lpr-results")["records"]
    prior = previous() | selection()["records"]
    fresh = cohort()
    rows = dict(
        development={k: score(k, prior[k], r) for k, r in development().items()},
        revision={k: score(k, prior[k]) for k in held()},
        held={k: score(k, fresh["records"][k]) for k, r in fresh["yield"].items() if r["sparse"]},
    )
    for role, source in (("development", "development"), ("revision", "held")):
        for k, r in rows[role].items():
            for t in ("36", "54"):
                np.testing.assert_array_equal(r[t]["initial"]["cm"], old[source][k][t]["adaptive"]["cm"])
    save(REPORT / "lpr-followup.json", dict(sources=sources(), groups=groups(rows), records=rows))
    (REPORT / "lpr-followup.csv").write_text(table(rows), encoding="utf-8", newline="")
