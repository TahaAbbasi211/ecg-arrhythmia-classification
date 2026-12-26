"""Offline test-time adaptation with patient-local V and F prototypes."""

import numpy as np
from scipy.spatial import cKDTree

QRS = 24


def encode(beats, features):
    """Use one unlabeled block at a time. Orientation and residuals use the local template."""
    b = np.asarray(beats, float)
    if b.ndim != 2 or b.shape[1] != 200 or not len(b) or features.shape != (len(b), 114):
        raise ValueError("Invalid aligned block")
    if not np.isfinite(b).all() or not np.isfinite(features).all():
        raise ValueError("Nonfinite block")
    q = b[:, 48:144].copy()
    q -= q.mean(1, keepdims=True)
    amplitude = np.ptp(q, axis=1)
    scale = max(1e-6, np.median(amplitude))
    q /= np.maximum(amplitude[:, None], 0.1 * scale)
    ref = np.median(q, axis=0)
    if ref[np.argmax(abs(ref))] < 0:
        q, ref = -q, -ref
    r = q - ref
    shape = r.reshape(len(b), QRS, 4).mean(-1)
    slope = np.diff(q, axis=1)
    return np.column_stack(
        (
            shape,
            features[:, [3, 4, 5, 7]],
            np.log1p(amplitude / scale),
            np.linalg.norm(r, axis=1),
            slope.max(1),
            slope.min(1),
        )
    )


def learn(x, y, patients):
    """Estimate a diagonal metric and class centers with equal weight per patient within class."""
    if len(x) != len(y) or len(patients) != len(y) or not np.isin(y, [2, 3]).all():
        raise ValueError("Expected matched V/F centers")
    centers = []
    scatter = []
    for label in (2, 3):
        m = y == label
        if not m.any():
            raise ValueError("Missing training class")
        _, ix, n = np.unique(patients[m], return_inverse=True, return_counts=True)
        weights = 1 / n[ix]
        center = np.average(x[m], axis=0, weights=weights)
        centers.append(center)
        scatter.append(np.average((x[m] - center) ** 2, axis=0, weights=weights))
    centers = np.array(centers)
    scale = np.sqrt(np.mean(scatter, axis=0)).clip(0.001)
    # Downweight channels with low separation, retaining a morphology floor.
    separation = np.abs(centers[1] - centers[0]) / scale
    metric = np.sqrt(0.25 + separation.clip(0, 2)) / scale
    return dict(centers=centers.tolist(), metric=metric.tolist())


def nearest(z, mask, k):
    """Distance to a local prototype. Remove each query from its own support set."""
    support = np.flatnonzero(mask)
    if k < 1 or len(support) <= k:
        raise ValueError("Insufficient independent neighbors")
    _, idx = cKDTree(z[support]).query(z, k=k + 1)
    candidates = support[idx]
    # The query need not be returned first when some waveforms are identical.
    rank = np.argsort(candidates == np.arange(len(z))[:, None], axis=1, kind="stable")
    peers = np.take_along_axis(candidates, rank[:, :k], axis=1)
    center = z[peers].mean(1)
    return np.linalg.norm(z - center, axis=1)


def evidence(x, previous, hybrid, vf, neural, model, k=5):
    """Rebuild the V/F decision head from current predictions. No state survives the call."""
    if x.shape != (len(previous), QRS + 8) or hybrid.shape != previous.shape or vf.shape != (len(x), 5):
        raise ValueError("Misaligned features")
    if not np.isin(previous, [2, 3]).all() or not np.isin(hybrid, [2, 3]).all():
        raise ValueError("Only V/F decisions can be adapted")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(vf).all()
        or not np.allclose(vf.sum(1), 1)
        or (vf < 0).any()
    ):
        raise ValueError("Invalid model inputs")
    metric = np.asarray(model["metric"])
    z = x * metric
    static = np.asarray(model["centers"]) * metric
    if neural.shape != previous.shape or not ((neural >= 0) & (neural <= 1)).all():
        raise ValueError("Invalid verifier scores")
    v_support = (previous == 2) & (hybrid == 2) & (vf[:, 2] > vf[:, 3]) & (neural < 0.05)
    f_support = (previous == 3) & (hybrid == 3)
    result = dict(nv=int(v_support.sum()), nf=int(f_support.sum()))

    def margin(a, b):
        return (a - b) / np.maximum(a + b, 1e-8)

    result["static"] = margin(*(np.linalg.norm(z - m, axis=1) for m in static))
    result["ready"] = min(result["nv"], result["nf"]) > k
    if not result["ready"]:
        result.update(local=np.zeros(len(z)), uniform=np.zeros(len(z)))
        return result
    for name, values in (("local", z), ("uniform", x)):
        dv = nearest(values, v_support, k)
        df = nearest(values, f_support, k)
        result[name] = margin(dv, df)
    return result


def variants(previous, hybrid, moe, vf, neural, stats, fs, rule):
    """Recover missed fusion calls only. Controls share the same eligibility mask."""
    if not np.isfinite(fs) or fs <= 0 or not np.isin(moe, [2, 3]).all():
        raise ValueError("Invalid source rate or mixture")
    low, score, margin = rule
    ratio = vf[:, 3] / np.maximum(vf[:, 2:4].sum(1), 1e-12)
    uncertain = (ratio >= low) & (ratio < 0.5) & (neural >= score)
    restore = (moe == 3) & (hybrid == 3) & (ratio >= 0.5)
    ready = np.asarray(stats["ready"], bool)

    def recover(dist, guard=True, rescue=True):
        change = ready & ((uncertain & (dist > margin)) | (rescue & restore & (dist > 0)))
        if guard and fs < 180:
            return previous.copy()
        return np.where((previous == 2) & change, 3, previous)

    main = recover(stats["local"])
    symmetric = main.copy()
    if fs >= 180:
        symmetric[ready & (previous == 3) & (neural < 0.2) & (stats["local"] < 0.3)] = 2
    return dict(
        adapt=main,
        uniform=recover(stats["uniform"]),
        static=recover(stats["static"]),
        no_margin=recover(np.ones(len(previous))),
        no_restore=recover(stats["local"], rescue=False),
        all_rates=recover(stats["local"], False),
        symmetric=symmetric,
    )


def infer(beats, features, vf, previous, hybrid, moe, neural, fs, bundle):
    """Score one offline block using only waveform features and frozen model predictions."""
    cfg, model = bundle
    ids = np.flatnonzero(np.isin(previous, [2, 3]))
    for parent in (hybrid, moe, vf.argmax(1)):
        if not np.array_equal(parent[~np.isin(previous, [2, 3])], previous[~np.isin(previous, [2, 3])]):
            raise ValueError("Unexpected change outside V/F")
    x = encode(beats, features)[ids]
    stats = evidence(x, previous[ids], hybrid[ids], vf[ids], neural, model, cfg["k"])
    calls = variants(previous[ids], hybrid[ids], moe[ids], vf[ids], neural, stats, fs, cfg["rule"])
    preds = {}
    for key, p in calls.items():
        labels = previous.copy()
        labels[ids] = p
        preds[key] = labels
    return preds, ids, stats


def arbitrate(previous, hybrid, ids, stats, fs, margin):
    """Exploratory high-rate routing. Override the Transformer only with strong local evidence."""
    if fs < 180:
        return previous.copy(), previous.copy()
    routed = hybrid.copy()
    local = stats["local"]
    prefer_previous = ((previous[ids] == 3) & (local > margin)) | (
        (previous[ids] == 2) & (local < -margin)
    )
    disputed = previous[ids] != hybrid[ids]
    veto = ids[stats["ready"] & disputed & prefer_previous]
    out = routed.copy()
    out[veto] = previous[veto]
    return routed, out
