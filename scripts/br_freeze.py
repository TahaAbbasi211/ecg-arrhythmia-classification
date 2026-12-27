"""Calibrate separate N and S overrides without inspecting evaluation records."""

from pathlib import Path
import numpy as np
from scripts.br_cache import groups, path
from scripts.pv_cache import cache_file
from scripts.qv_temporal import LATER
from scripts.verify_assets import digest
from src.beat_reclassification import routes
from src.research import REPORT, save


def protocol():
    inputs = [REPORT / f"{n}.json" for n in ("qv-frozen", "qv-summary", "pv-risk")]
    inputs += [
        LATER.manifest,
        Path("src/beat_reclassification.py"),
        Path("scripts/br_cache.py"),
        Path("scripts/br_freeze.py"),
    ]
    return dict(
        inputs={p.as_posix(): digest(p) for p in inputs},
        groups=groups(),
        primary="af150",
        tolerances=[36, 54],
        margin=1.10,
        constraint="No wrong override per calibration record even at 110% of each threshold",
        acceptance="No lost true V and no decrease in N/S/F precision, recall or F1 in any record",
    )


def data(db, key):
    with np.load(path(db, key)) as br, np.load(cache_file(db, key)) as pv:
        for name in ("p", "base"):
            np.testing.assert_array_equal(br[name], pv[name])
        return br["z"], br["keep"], dict(pv)


def calibration():
    items = []
    for d, keys in groups()["calibration"].items():
        for key in keys:
            z, keep, r = data(d, key)
            take = keep & (r["base"] == 2) & (z[:, 0] > 0)
            unit = (d if d in ("svdb", "mitdb") else "af") + "-" + key
            items.append((z[take], r["y"][take], np.repeat(unit, take.sum())))
    return [np.concatenate(a) for a in zip(*items, strict=True)]


def choose(z, y, units, margin):
    score, masks = routes(z)
    limits, stats = {}, {}
    for route, eligible in masks.items():
        target = int(route == "early")
        rows = []
        for cutoff in np.arange(0, 91, 5) / 100:
            take = eligible & (score < cutoff)
            wider = eligible & (score < cutoff * margin)
            wrong = wider & (y != target)
            rows.append(
                dict(
                    limit=float(cutoff),
                    correct=int((take & (y == target)).sum()),
                    records=len(np.unique(units[take])),
                    wrong_wider=int(wrong.sum()),
                    lost_v_wider=int((wider & (y == 2)).sum()),
                )
            )
        ok = [r for r in rows if not r["wrong_wider"]]
        selected = max(ok, key=lambda r: (r["records"], r["correct"], -r["limit"]))
        limits[route] = selected["limit"]
        stats[route] = dict(selected=selected, grid=rows)
    return dict(limits=limits, stats=stats)


if __name__ == "__main__":
    cfg = protocol()
    result = choose(*calibration(), cfg["margin"])
    print(result["limits"])
    for route, summary in result["stats"].items():
        print(route, summary["selected"])
    save(REPORT / "br-frozen.json", dict(protocol=cfg, **result))
