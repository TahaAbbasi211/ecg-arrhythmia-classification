"""Few-shot F recovery using only early verified examples and unlabeled query features."""

import numpy as np

NAMES = ("meta", "replicate", "supervised", "exclude", "exclude73")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def support(labels, valid, k=5):
    """First k usable examples per class. Labels must belong to the calibration prefix."""
    if k not in (1, 3, 5) or valid.shape != labels.shape or labels.ndim != 1 or valid.dtype != bool:
        raise ValueError("Invalid support")
    return tuple(np.flatnonzero(valid & (labels == c))[:k] for c in (0, 2, 3))


def stats(z, ids, query):
    center = np.stack([unit(z[i].mean(0)) if len(i) else np.zeros(z.shape[1], z.dtype) for i in ids])
    sim = z[query] @ center.T
    if not len(ids[1]):
        sim[:, 1] = -1
    return sim[:, 2], sim[:, 2] - sim[:, :2].max(1)


def evidence(features, embeddings, prior, valid, labels, begin, k=5):
    n = len(prior)
    if not (0 <= len(labels) <= begin <= n) or begin != min(n, len(labels) + 3):
        raise ValueError("Overlapping support and queries")
    if features.shape != (n, 278) or valid.shape != (n,) or not np.isin(prior, [0, 1, 2, 3, 4, 6]).all():
        raise ValueError("Invalid prior or feature alignment")
    if (
        set(embeddings) != set(NAMES)
        or any(t.shape != (n, 32) or not np.isfinite(t).all() for t in embeddings.values())
        or not np.isfinite(features).all()
    ):
        raise ValueError("Invalid representations")
    ids = support(labels, valid[: len(labels)], k)
    query = np.flatnonzero((prior == 0) & valid & (np.arange(n) >= begin))
    if not len(ids[0]) or not len(ids[2]):
        query = query[:0]
    out = dict(index=query, nshots=np.array(list(map(len, ids))))
    for name, z in embeddings.items():
        out[name], out[name + "_margin"] = stats(z, ids, query)
    for name, models in dict(
        pair=("meta", "replicate"),
        independent=("exclude", "exclude73"),
        all=("meta", "replicate", "exclude", "exclude73"),
    ).items():
        for suffix in ("", "_margin"):
            out[name + suffix] = np.minimum.reduce([out[m + suffix] for m in models])
    if not len(query):
        out.update(shape=np.empty(0), contrast=np.empty(0), residual=np.empty(0))
        return out
    # Compare both normalized QRS shapes to the same verified support beat.
    w = unit(features[:, 150:].reshape(n, 2, 64)[:, :, :32])

    def similarity(index):
        return np.einsum("qld,nld->qnl", w[query], w[index]).min(2).max(1)

    out["shape"] = similarity(ids[2])
    out["contrast"] = out["shape"] - similarity(ids[0])
    out["residual"] = features[query, 55]
    return out


def select(values, rule, name="all", cap=3):
    score, margin, shape, contrast = rule
    if not all(-1 <= v <= 1 for v in rule) or cap < 1:
        raise ValueError("Invalid operating point")
    eligible = (
        (values[name] >= score)
        & (values[name + "_margin"] >= margin)
        & (values["shape"] >= shape)
        & (values["contrast"] >= contrast)
    )
    ids = np.flatnonzero(eligible)
    rank = values[name][ids] + values["shape"][ids] + 0.25 * values[name + "_margin"][ids]
    return values["index"][ids[np.argsort(-rank, kind="stable")[:cap]]]


def variants(values, rule):
    five = values[5]
    out = {f"shot_{k}": select(v, rule) for k, v in values.items()}
    for name in ("pair", "independent", "meta", "supervised"):
        out[name] = select(five, rule, name)
    out["uncapped"] = select(five, rule, cap=10**9)
    out["no_shape"] = select(five, (*rule[:2], -1, -1))
    out["shape_only"] = select(five, (-1, -1, *rule[2:]))
    out["ranking_only"] = select(five, (-1, -1, -1, -1))
    return out


def review_ids(prior, valid):
    """Choose at most 15 detections before any annotations are read."""
    if prior.ndim != 1 or valid.shape != prior.shape or valid.dtype != bool:
        raise ValueError("Invalid review candidates")
    chosen = []
    for label, budget in ((3, 8), (2, 3), (0, 4)):
        ix = np.flatnonzero(valid & (prior == label))
        if len(ix):
            chosen.extend(ix[np.linspace(0, len(ix) - 1, min(len(ix), budget), dtype=int)])
    return np.sort(np.array(chosen, int))


def exploratory(values, rule):
    five = values[5]
    mixed = dict(five)
    # Agreement of the supervised projection with at least one episodic encoder.
    votes = []
    for name in ("meta", "replicate", "exclude", "exclude73"):
        votes.append((five[name] >= rule[0]) & (five[name + "_margin"] >= rule[1]))
    mixed["consensus"] = five["supervised"]
    mixed["consensus_margin"] = np.where(np.any(votes, axis=0), five["supervised_margin"], -2.0)
    return dict(
        budget=select(values["budget"], rule),
        budget_no_208=select(values["budget"], rule, "independent"),
        pseudo=select(values["pseudo"], rule),
        agreement=select(mixed, rule, "consensus"),
        cap_10=select(five, rule, cap=10),
        cap_30=select(five, rule, cap=30),
    )


def annotations(peaks, reviewed, valid):
    """Align at most 15 explicit annotations to this recording's early detections."""
    if len(reviewed) > 15 or len(peaks) != len(valid) or np.any(np.diff(peaks) <= 0):
        raise ValueError("Invalid annotation budget or timeline")
    labels = np.full(len(peaks), -1, int)
    for t, label in reviewed:
        i = np.searchsorted(peaks, t)
        if (
            i >= len(peaks)
            or peaks[i] != t
            or not valid[i]
            or labels[i] != -1
            or label not in tuple("NSVFQX")
        ):
            raise ValueError("Invalid, duplicated or out-of-prefix annotation")
        labels[i] = "NSVFQX".index(label)
    return labels
