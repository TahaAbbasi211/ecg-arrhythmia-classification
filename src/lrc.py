"""Offline local rhythm segments and a learned temporal contrast score."""

import numpy as np
from src.arm import policy as baseline

FEATURES = (
    "recent",
    "future",
    "ratio",
    "coupling",
    "l",
    "mad",
    "scatter",
    "repeat",
    "nearby",
    "repeats",
    "pcorr",
    "similarity",
    "minimum",
    "maximum",
    "stability",
    "agreement",
    "corr",
)
LOCAL = ("recent", "ratio", "coupling", "mad", "nearby", "similarity")
COLUMNS = FEATURES + tuple("relative_" + key for key in LOCAL)


def segments(peaks, period):
    """Split bursts at long gaps, a local rate shift or the duration limit."""
    if peaks.shape != period.shape or peaks.ndim != 1 or (np.diff(peaks) <= 0).any():
        raise ValueError("Invalid segment timeline")
    if not np.isfinite(period).all() or (period <= 0).any():
        raise ValueError("Invalid RR period")
    start = 0
    for i in range(1, len(peaks)):
        expired = peaks[i] - peaks[start] > 180 * 360 or peaks[i] - peaks[i - 1] > 60 * 360
        shift = False
        if i - start >= 3 and i + 1 < len(peaks) and peaks[i + 1] - peaks[i] <= 60 * 360:
            typical = np.median(period[max(start, i - 5) : i])
            change = period[i : i + 2] / typical - 1
            shift = (change > 0.12).all() or (change < -0.12).all()
        if expired or shift:
            yield slice(start, i)
            start = i
    if len(peaks):
        yield slice(start, len(peaks))


def observations(a, previous_threshold):
    grids, state = baseline(a, previous_threshold)
    p, pred = grids["adaptive"]
    ix = a["query"]
    active = pred[ix] == 1
    fields = {
        k: a[k][active]
        for k in FEATURES
        + ("rr", "coverage", "valid", "compact", "members", "scale", "before", "after", "ms")
    }
    peaks = p[ix[active]]
    n = len(peaks)
    x = np.zeros((n, len(COLUMNS)))
    x[:, : len(FEATURES)] = np.column_stack([fields[f] for f in FEATURES])
    result = dict(
        peaks=peaks,
        segment=np.full(n, -1, int),
        size=np.zeros(n, int),
        center=np.zeros(n),
        spread=np.zeros(n),
        density=np.zeros(n),
        excursions=np.zeros(n),
        x=x,
        protected=state["protected"][active] | bool(a["dense"]),
        **fields,
    )
    valid = (
        (fields["coverage"] >= 12)
        & (fields["recent"] > 0)
        & (fields["future"] > 0)
        & (fields["l"] > 0)
        & (fields["rr"] > 0)
        & np.isfinite(x).all(axis=1)
    )
    keep = np.flatnonzero(valid)
    period = fields["rr"][keep] / fields["l"][keep]
    for num, part in enumerate(segments(peaks[keep], period)):
        j = keep[part]
        result["segment"][j] = num
        result["size"][j] = len(j)
        recent = fields["recent"][j]
        center = np.median(recent)
        result["center"][j] = center
        result["spread"][j] = np.median(abs(recent - center))
        result["density"][j] = np.median(fields["nearby"][j])
        result["excursions"][j] = np.median(fields["repeat"][j])
        for col, f in enumerate(LOCAL, len(FEATURES)):
            x[j, col] = fields[f][j] - np.median(fields[f][j])
    return (p, pred), result


def project(d, model):
    """Compare to the local projection median, limiting a single score's influence."""
    if model["columns"] != list(COLUMNS):
        raise ValueError("Unexpected feature order")
    center, scale, weight = [np.asarray(model[k], float) for k in ("center", "scale", "weight")]
    for v in (center, scale, weight):
        if v.shape != (len(COLUMNS),) or not np.isfinite(v).all():
            raise ValueError("Invalid projection")
    if (scale <= 0).any():
        raise ValueError("Invalid scale")
    z = np.clip((d["x"] - center) / scale, -3, 3) @ weight
    contrast = np.zeros_like(z)
    for segment in np.unique(d["segment"]):
        if segment >= 0:
            j = d["segment"] == segment
            contrast[j] = np.clip(z[j] - np.median(z[j]), -1, 1)
    return contrast


def scores(d, model):
    contrast = project(d, model)
    recurrent = len(d["peaks"]) >= 12 and np.median(d["repeat"]) >= 0.18
    eligible = (
        recurrent
        & (d["size"] >= 4)
        & (d["excursions"] >= 0.14)
        & (d["excursions"] <= 0.40)
        & (d["center"] > 0.62)
        & (d["rr"] > 0.5)
        & (d["recent"] > 0.50)
        & (d["recent"] < 0.90)
        & d["valid"]
        & (d["corr"] > 0.95)
        & (d["similarity"] > 0.80)
        & (d["pcorr"] > 0.50)
        & (d["compact"] > 0.80)
        & (d["members"] >= 12)
        & (d["scale"] >= 0.45)
        & (d["scale"] <= 2.25)
        & (d["before"] + d["after"] > 0)
        & ~d["protected"]
    )
    # Lower the effective boundary when similar intervals recur, raise it
    # when the segment as a whole has a high incoming-to-recent RR ratio.
    shift = (
        0.01 * np.minimum(d["nearby"], 6)
        - 0.25 * (d["center"] - 0.72)
        + 0.10 * (np.minimum(d["rr"], 0.85) - 0.65)
    )
    rhythm = d["recent"] + shift
    return dict(
        eligible=eligible,
        frequent=d["nearby"] >= 3,
        contrast=contrast,
        shift=shift,
        rhythm=rhythm,
        adaptive=rhythm + 0.04 * contrast,
    )


def policy(a, frozen):
    (p, pred), d = observations(a, frozen["previous"])
    result = scores(d, frozen["model"])
    ix = np.flatnonzero(pred == 1)

    def boundary(name):
        limits = np.asarray(frozen["limits"][name], float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or (limits < 0.80).any():
            raise ValueError("Invalid boundary")
        return limits[result["frequent"].astype(int)]

    limit = boundary("adaptive")

    def withdraw(mask):
        out = pred.copy()
        out[ix[mask]] = 4
        return p, out

    def decide(name, offset=0):
        return result["eligible"] & (result[name] > boundary(name) + offset)

    suppress = decide("adaptive")
    grids = dict(
        previous=(p, pred),
        rhythm=withdraw(decide("rhythm")),
        conservative=withdraw(decide("adaptive", 0.005)),
        adaptive=withdraw(suppress),
    )
    return grids, dict(
        d,
        **result,
        threshold=limit,
        boundary=limit - result["shift"] - 0.04 * result["contrast"],
        suppress=suppress,
    )
