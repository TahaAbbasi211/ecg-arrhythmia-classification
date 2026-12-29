"""Fit independent donor prototypes and freeze conservative fusion parameters."""

from pathlib import Path
import numpy as np
from scripts.lsb_cache import LOCAL
from scripts.lsb_report import settings
from scripts.rbf_external import FILE, items, group, SINGLE, single
from scripts.verify_assets import digest
from src.rbf import learn, distances, residual, evidence
from src.research import REPORT, save


def protocol():
    roles = {k: v for k, v in settings()[0]["protocol"].items() if k != "sources"}
    roles["sddb"] = [group(i) for i in items() if i[0] == "sddb"]
    roles["single"] = ["mghdb-" + k for k in SINGLE]
    people = sum(roles.values(), [])
    if len(people) != len(set(people)):
        raise ValueError("Overlapping roles")
    mgh = [single(k[6:])["hashes"]["dat"] for k in people if k.startswith("mghdb-")]
    if len(set(mgh)) != len(mgh):
        raise ValueError("Duplicate signal")
    paths = [
        FILE,
        REPORT / "lsb-frozen.json",
        REPORT / "lsb-records.json",
        REPORT / "lsb-supplement.json",
        *map(
            Path,
            [
                "scripts/rbf_external.py",
                "scripts/rbf_train.py",
                "src/rbf.py",
                "scripts/lsb_report.py",
                "configs/mlf-sddb.json",
                "configs/mlf-more-sddb.json",
            ],
        ),
    ]
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def development(a, split):
    use = np.isin(a["u"], split["fit"] + split["calibration"] + split["risk"])
    index = {}
    for i in np.flatnonzero(use):
        index.setdefault(a["window"][i], []).append(i)
    rows = []
    for ids in index.values():
        n = len(ids)
        r = {k: a[k][ids] for k in ("x", "bank", "prob", "support", "mixture", "v", "conflict")}
        r.update(prior=np.full(n, 2), keep=np.ones(n, bool), idx=np.arange(n))
        out = residual(r, settings()[0])
        idx = np.asarray(ids)[out.pop("idx")]
        rows.append(
            dict(
                u=a["u"][idx],
                y=a["y"][idx],
                **{k: v for k, v in out.items() if k not in ("prior", "keep")},
            )
        )
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def train(data):
    split = protocol()
    a = development(data, split)
    x, u, y = a["x"], a["u"], a["y"]
    fit, cal, risk = [np.isin(u, split[k]) for k in ("fit", "calibration", "risk")]
    donors = learn(x[fit], y[fit], u[fit])
    d = distances(x, u, donors)
    pos = cal & (y == 1)

    def loss(p):
        errors = (p[:, 1] - (y == 1)) ** 2
        return float(np.mean([errors[u == k].mean() for k in np.unique(u[cal])]))

    base, shifted = loss(a["prob"]), loss(a["shifted"])
    cfg = dict(
        protocol=split,
        donors=donors,
        brier=[base, shifted],
        weight=shifted / (base + shifted),
        radius=np.quantile(d[pos, 1], 0.90),
        ratio=np.quantile((d[pos, 1] + 1e-6) / (d[pos][:, [0, 2]].min(1) + 1e-6), 0.975),
        floor=0.4,
        margin=0.05,
    )
    s = evidence(a, d, cfg)
    negatives = risk & (y != 1) & s["eligible"] & ~s["anchor"]
    cfg["margin"] = max(0.05, float(s["margin"][negatives].max(initial=0)))
    s = evidence(a, d, cfg)
    score = s["benefit"] - s["penalty"]
    eligible = s["verified"] & s["eligible"]
    cfg["floor"] = max(0.4, float(score[risk & eligible & (y != 1)].max(initial=0)))
    accept = eligible & (score > cfg["floor"])
    cfg["development"] = {
        k: dict(
            eligible=int((m & s["eligible"]).sum()),
            anchors=int((m & s["anchor"]).sum()),
            moves=np.bincount(y[m & accept], minlength=6),
        )
        for k, m in zip(("fit", "calibration", "risk"), (fit, cal, risk), strict=True)
    }
    if (y[accept] != 1).any():
        raise ValueError("Unsafe development changes")
    return cfg


if __name__ == "__main__":
    with np.load(LOCAL) as f:
        cfg = train(dict(f))
    print(cfg["development"], cfg["weight"], cfg["radius"], cfg["ratio"])
    save(REPORT / "rbf-frozen.json", cfg)
