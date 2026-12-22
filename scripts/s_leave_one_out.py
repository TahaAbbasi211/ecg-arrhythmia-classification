"""DS1 sensitivity analysis with one patient held out at a time and fixed limits."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.s_guard import aggregate
from scripts.s_select import counts
from scripts.s_study import development_data
from scripts.train_v3 import DS1
from src.research import CFG, REPORT, RUN, fit, save
from src.s_specialist import bounded, context, design, grouped_features, stability, train


def sensitivity(data):
    x, y, g, dx, dy, dg = [data[k] for k in ("x", "y", "g", "dx", "dy", "dg")]
    z = grouped_features(dx, dg, context)
    adjustment = grouped_features(dx, dg, stability)
    f = design("rr_extra", dx, z)
    setting = json.loads((REPORT / "s-nested.json").read_text())["final_setting"]
    runs = {65: {}, 100: {}}
    oof = {key: np.full((len(dy), 3), np.nan) for key in runs}
    for i, k in enumerate(DS1):
        print("Leaving out", k, flush=True)
        test = dg == k
        model = fit(x[g != k], y[g != k])
        q = (
            np.mean(
                [
                    train(name, f[~test], dy[~test]).predict_proba(f[test])[:, 1]
                    for name in ("rr_small", "rr_extra")
                ],
                axis=0,
            )
            * adjustment[test]
        )
        for rounds, proba in enumerate(model.staged_predict_proba(dx[test]), 1):
            if rounds not in runs:
                continue
            p = proba * CFG["weights"][:3]
            base = p.argmax(1)
            oof[rounds][test] = np.column_stack((base, p[:, 1] / (p[:, 0] + p[:, 1]), q))
            new = bounded(oof[rounds][test], setting)
            np.testing.assert_array_equal(base == 2, new == 2)
            runs[rounds][str(k)] = {
                name: counts(dy[test], v, data["missed"][i])
                for name, v in (("reference", base), ("candidate", new))
            }
    for rounds, groups in runs.items():
        if len(groups) != len(DS1):
            raise ValueError("Missing patients")
        np.save(RUN / f"s-lopo-{rounds}.npy", oof[rounds])
        result = aggregate(groups)
        result.update(rounds=rounds, setting=setting)
        save(REPORT / f"s-lopo-{rounds}.json", result)


if __name__ == "__main__":
    with threadpool_limits(2):
        sensitivity(development_data())
