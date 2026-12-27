"""Audit new F and V outcomes at equal cost down to every paired record and draw."""

from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from scripts.cr_report import inputs
from scripts.dro_report import read
from scripts.gs_freeze import protocol
from scripts.gs_trace import CACHE, chunks, STREAMS, FOLLOWUP
from scripts.rd_report import setup
from scripts.rw_report import frozen
from scripts.verify_assets import digest
from src.group_safety import assess, stratum
from src.research import REPORT, save

FIELDS = ["reads", "second", "true_f", "false_f", "patients", "harm_v", "removed_v"]
METRICS = ("precision", "recall", "f1")


def replay(records, t, model, modes, *, extension=None):
    _, scenarios, draws, budget, _ = t.shape
    out = {m: np.zeros((scenarios, draws, len(records), len(FIELDS)), int) for m in modes}
    for b in range(2):
        history = t[b]
        if ((history[..., 0] >= len(records)) | (history[..., 0] < -1)).any():
            raise ValueError("Invalid trace index")
        for j, (g, truth) in enumerate(records.values()):
            s, d, r = np.nonzero(history[..., 0] == j)
            ep = s * draws + d
            _, nodes, first, second, accepted = history[s, d, r].T
            flags = accepted == 1
            base_v = g["base"][nodes] == 2
            if b == 0:
                policies = {"screened": flags}
            elif extension is not None:
                policies = extension(g, nodes, first, second, flags, ep)
                if set(policies) != set(modes) - {"screened"}:
                    raise ValueError("Incomplete policy comparison")
            else:
                checks = assess(g, nodes, first, second, flags, model, ep)
                policies = dict(
                    symmetric=flags, group_safe=flags & ~checks["hold"], lock=flags & ~base_v
                )
                for k in ("static", "pooled", "witness", "contextual"):
                    policies[k] = flags & ~checks[k]
            y = truth[nodes]
            if (flags & ((y == 4) | ((first != 3) & (second != 3)))).any():
                raise ValueError("Invalid F acceptance")

            def count(mask):
                return np.bincount(ep, weights=mask, minlength=scenarios * draws).reshape(
                    scenarios, draws
                )

            reads = count(1 + (second >= 0))
            extra = count(second >= 0)
            for k, change in policies.items():
                tp = count(change & (y == 3))
                out[k][:, :, j] = np.stack(
                    [
                        reads,
                        extra,
                        tp,
                        count(change & (y != 3)),
                        tp > 0,
                        count(change & base_v & (y == 2)),
                        count(change & base_v),
                    ],
                    axis=-1,
                )
    if any((v[..., 0].sum(-1) > budget).any() for v in out.values()):
        raise ValueError("Budget overrun")
    return out


def metrics(before, rows):
    tp = before[..., 2, 2] - rows[..., 5]
    calls = before[..., :, 2].sum(-1) - rows[..., 6]
    support = before[..., 2, :].sum(-1)
    if (tp < 0).any() or (calls < tp).any():
        raise ValueError("Invalid V counts")
    den = np.stack(np.broadcast_arrays(calls, support, calls + support), axis=-1)
    num = np.stack([tp, tp, 2 * tp], axis=-1)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def summary(before, rows):
    result = dict(zip(FIELDS, rows.tolist(), strict=True))
    for k, v in zip(METRICS, metrics(before, rows), strict=True):
        result[k] = float(v) if np.isfinite(v) else None
    return result


def compare(before, ref, new):
    a = metrics(before, ref)
    b = metrics(before, new)
    result = {}
    for i, k in enumerate(METRICS):
        delta = (b - a)[..., i]
        ok = np.isfinite(delta)
        result[k] = dict(
            comparable=int(ok.sum()),
            down=int((delta < -1e-12).sum()),
            up=int((delta > 1e-12).sum()),
            worst_pp=float(delta[ok].min() * 100) if ok.any() else None,
            undefined_after=int((np.isfinite(a[..., i]) & ~np.isfinite(b[..., i])).sum()),
        )
    result["lost_f"] = int((new[..., 2] < ref[..., 2]).sum())
    result["lost_coverage"] = int((new[..., 4] < ref[..., 4]).sum())
    return result


def audit(before, rows, reference, mode):
    a = rows[reference] if reference != "automatic" else np.zeros_like(rows[mode])
    b = rows[mode]
    result = dict(draw=compare(before, a, b), record=compare(before, a.mean(1), b.mean(1)))
    delta = metrics(before, b) - metrics(before, a)
    result["any_record_drop"] = {
        k: int(np.any(delta[..., i] < -1e-12, axis=(0, 1)).sum()) for i, k in enumerate(METRICS)
    }
    return result


def run(stream, cfg, model, modes):
    scenarios = cfg["scenarios"]
    old = read("rw-symmetry")["17"]["cohorts"]
    total, matrices, hashes = {}, [], {}
    details = {}
    for db, budget in cfg["budgets"].items():
        records, before = inputs(db, setup()[2][2])
        traces = []
        for lo, hi in chunks(db):
            with np.load(CACHE / f"{db}-{stream}-{lo}.npz") as f:
                chunk = f["traces"]
            if chunk.shape != (2, len(scenarios), hi - lo, budget, 5):
                raise ValueError("Invalid trace shape")
            traces.append(chunk)
        trace = np.concatenate(traces, axis=2)
        hashes[db] = sha256(trace.tobytes()).hexdigest()
        rows = replay(records, trace, model, modes)
        matrices.append(before)
        for k, r in rows.items():
            total.setdefault(k, []).append(r)
        means = {k: r.mean(1).sum(1) for k, r in rows.items()}
        if stream == 17:
            for i, s in enumerate(scenarios):
                for k in ("screened", "symmetric"):
                    baseline = old[db][s][k]
                    np.testing.assert_array_equal(means[k][i, :6], [baseline[f] for f in FIELDS[:6]])
                    v = metrics(before.sum(0), means[k][i])[-1]
                    if np.isfinite(v):
                        np.testing.assert_allclose(v, baseline["V"], atol=1e-12, rtol=0)
        details[db] = dict(
            ids=list(records),
            groups=[stratum(g) for g, _ in records.values()],
            v_counts=[[int(cm[2, 2]), int(cm[:, 2].sum()), int(cm[2, :].sum())] for cm in before],
            sums={k: rows[k].sum(1).tolist() for k in ("screened", "symmetric", "group_safe")},
        )
    data = {k: np.concatenate(r, axis=2) for k, r in total.items()}
    cm = np.concatenate(matrices)
    by_db = {k: np.stack([r.mean(1).sum(1) for r in total[k]], axis=1) for k in modes}
    db_cm = np.stack([m.sum(0) for m in matrices])
    by_draw = {k: np.stack([r.sum(2) for r in total[k]], axis=2) for k in modes}
    contrasts = {}
    for ref in ("symmetric", "screened", "automatic"):
        contrasts[ref] = {}
        for k in modes:
            if k == ref or (ref != "symmetric" and k not in ("symmetric", "group_safe")):
                continue
            check = audit(cm, data, ref, k)
            check["cohort"] = compare(db_cm, by_db.get(ref, np.zeros_like(by_db[k])), by_db[k])
            check["cohort_draw"] = compare(
                db_cm, by_draw.get(ref, np.zeros_like(by_draw[k])), by_draw[k]
            )
            contrasts[ref][k] = check
    all_rows = {k: r.sum(2).mean(1) for k, r in data.items()}
    return dict(
        hashes=hashes,
        records=len(cm),
        with_v=int((cm[:, 2, :].sum(-1) > 0).sum()),
        all={
            s: {k: summary(cm.sum(0), r[i]) for k, r in all_rows.items()}
            for i, s in enumerate(scenarios)
        },
        average={k: summary(cm.sum(0), r.mean(0)) for k, r in all_rows.items()},
        comparisons=contrasts,
    ), details


def main():
    gs = read("gs-frozen")
    if gs["protocol"] != protocol():
        raise ValueError("Changed safety protocol")
    cfg = frozen()[0]
    detail = dict(fields=FIELDS, scenarios=cfg["scenarios"], draws=cfg["draws"])
    report = dict(
        frozen=digest(REPORT / "gs-frozen.json"),
        original_mode="contextual",
        followup_mode="group_safe",
        followup_stream=FOLLOWUP,
        rule=digest(Path("src/group_safety.py")),
    )
    for stream in (*STREAMS, FOLLOWUP):
        result, records = run(stream, cfg, gs["model"], [*gs["protocol"]["modes"], "contextual"])
        report[str(stream)] = result
        detail[str(stream)] = records
        for k, v in result["average"].items():
            print(stream, k, *[round(v[f], 5) for f in FIELDS[2:6]])
        print(result["comparisons"]["symmetric"]["group_safe"])
    path = REPORT / "gs-records.json"
    path.write_text(json.dumps(detail, separators=(",", ":")) + "\n", encoding="utf8")
    save(REPORT / "gs-summary.json", dict(report, details=digest(path)))


if __name__ == "__main__":
    main()
