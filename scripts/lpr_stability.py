"""Test whether each changed decision survives losing its two closest anchors."""

import numpy as np
from scripts.dro_report import read
from scripts.lpr_cache import cache
from scripts.mvr_data import load
from src.lpr import local_templates, waves
from src.lpr_isolated import policy
from src.research import REPORT, save


def audit(k):
    with np.load(cache(k)) as data:
        a = dict(data)
    p, labels = policy(a)[0]["adaptive"]
    changed = labels != a["baseline"]
    x, fs = load(k)
    w, norm = waves(x, fs, p)
    anchors = (
        a["valid"]
        & a["high"]
        & (a["corr"] > 0.95)
        & (abs(a["left"] - 1) < 0.12)
        & (abs(a["right"] - 1) < 0.12)
        & np.isin(a["baseline"], [0, 4])
        & (a["pred"] != 1)
        & (norm > 1e-6)
    )
    names = ("agreement", "stability", "minimum", "maximum", "gain", "support")
    ix = np.flatnonzero(anchors)
    for i in np.flatnonzero(changed):
        use = anchors.copy()
        use[ix[ix < i][-1]] = False
        use[ix[ix > i][0]] = False
        values = local_templates(p, w, norm, use, p == p[i])
        for name, v in zip(names, values, strict=True):
            a[name][i] = v[i]
    replay = policy(a)[0]["adaptive"][1]
    return dict(
        changed=int(changed.sum()),
        insufficient=int((changed & (a["support"] < 12)).sum()),
        reverted=p[changed & (labels != replay)].tolist(),
    )


if __name__ == "__main__":
    records = read("lpr-followup")["records"]
    result = {
        role: {k: audit(k) for k, r in rows.items() if r["abstentions"] + r["recoveries"]}
        for role, rows in records.items()
    }
    save(REPORT / "lpr-stability.json", result)
