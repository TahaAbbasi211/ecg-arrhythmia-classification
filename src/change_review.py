"""Offline QRS change detection and sequential F review. Only verified F changes a decision."""

import numpy as np

MODES = ("active", "static", "no_change", "no_disagreement", "global", "teacher", "compact", "sensitive")
CAP = 5


def change(wave):
    """Two-sided multiscale CUSUM at each boundary, standardized within a segment."""
    if wave.ndim != 2 or wave.shape[1] != 32 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Invalid morphology")
    n = len(wave)
    sums = np.vstack((np.zeros(32), np.cumsum(wave, axis=0, dtype=float)))
    z = np.zeros(n)
    for width in (1, 4, 12):
        t = np.arange(width, n - width + 1)
        if not len(t):
            continue
        diff = (sums[t + width] + sums[t - width] - 2 * sums[t]) / np.sqrt(2 * width)
        norm = np.linalg.norm(diff, axis=1)
        med = np.median(norm)
        effect = np.maximum(0, (norm - med) / max(0.04, 1.4826 * np.median(np.abs(norm - med))))
        for idx in (t, t - 1):
            z[idx] = np.maximum(z[idx], effect)
    return z / (z + 4)


def pool(base, s, wave, shift):
    """Retain a label-free shortlist and pairwise similarities, never raw ECG."""
    n = len(base)
    if (
        base.shape != (n,)
        or not np.isin(base, [0, 1, 2, 3, 4, 6]).all()
        or s.shape != (n, 4)
        or not ((s >= 0) & (s <= 1)).all()
        or wave.shape != (n, 32)
        or shift.shape != (n,)
        or not np.isfinite(wave).all()
        or not ((shift >= 0) & (shift <= 1)).all()
    ):
        raise ValueError("Invalid review timeline")
    # Keep both N and V candidates even when they have different rank distributions.
    teacher = s[:, 0]
    panel = s[:, 1:].mean(1)
    disagreement = np.abs(teacher - panel)
    evidence = 0.8 * teacher + 0.2 * panel
    parts = []
    for c in (0, 2, 4, 6):
        ids = np.flatnonzero(base == c)
        if not len(ids):
            continue
        if c == 6:
            parts.extend(ids[:5])
        for priority in (teacher, evidence * (1 + 0.4 * shift + 0.5 * disagreement)):
            parts.extend(ids[np.argsort(-priority[ids], kind="stable")[:6]])
    ids = np.unique(np.array(parts, int))
    w = wave[ids].astype(float)
    sim = np.clip(w @ w.T, -1, 1)
    # Robust background floor from this patient's eligible detections.
    bg = evidence[np.isin(base, [0, 2, 4, 6])]
    median = float(np.median(bg)) if len(bg) else 0.0
    mad = float(np.median(np.abs(bg - median))) if len(bg) else 0.0
    return dict(
        ids=ids,
        base=base[ids],
        teacher=teacher[ids],
        evidence=evidence[ids],
        disagreement=disagreement[ids],
        shift=shift[ids],
        similarity=sim,
        background=median + 4 * 1.4826 * mad,
    )


def priority(data, rule, mode):
    if mode not in MODES:
        raise ValueError("Unknown selector")
    floor, relative, morphology, disagreement = rule
    if mode == "no_change":
        morphology = 0
    if mode == "no_disagreement":
        disagreement = 0
    c = data["base"]
    score = data["evidence"] * (1 + morphology * data["shift"] + disagreement * data["disagreement"])
    if mode == "teacher":
        score = data["teacher"].copy()
    keep = np.zeros(len(c), bool)
    for label in (0, 2, 4, 6):
        mask = c == label
        if not mask.any():
            continue
        threshold = floor
        if mode not in ("global", "teacher"):
            threshold = max(floor, min(0.65, data["background"]), relative * score[mask].max())
        keep[mask] = score[mask] >= threshold
    if mode == "sensitive":
        # Rescue moderate teacher-only evidence on N or V missed by the high absolute floor.
        for label in (0, 2):
            mask = c == label
            if mask.any():
                t = data["teacher"]
                keep |= mask & (t >= max(0.2, 0.5 * t[mask].max())) & (data["disagreement"] >= 0.1)
    if mode == "teacher":
        keep[:] = True
    else:
        # Preserve early referrals. Chronological support matters when teacher confidence is low.
        deferred = np.flatnonzero(c == 6)[:3]
        keep[deferred] = True
        score[deferred] += np.linspace(1.6, 1.4, len(deferred))
    return np.where(keep, score, -np.inf)


def ask(data, initial, history, mode):
    """Return one local pool index. Use past answers only."""
    if len(history) >= (3 if mode == "compact" else CAP):
        return None
    utility = initial.copy()
    for i, answer in history:
        if mode not in ("static", "teacher"):
            # Kernel update to local ranking scores. Unscorable answers provide no negative evidence.
            sim = np.maximum(0, (data["similarity"][i] - 0.85) / 0.15) ** 2
            if answer == 3:
                utility *= 1 + 2 * sim
            elif answer != 4:
                utility *= 1 - 0.65 * sim
        utility[i] = -np.inf
    if not np.isfinite(utility).any():
        return None
    return int(np.argmax(utility))


# Exploratory follow-up after the initial replay. A similar beat still requires its own answer.
FOLLOW = ("matched", "extended", "lean")


def neighbours(data, base, wave):
    result = {}
    ids = np.flatnonzero(base == 0)
    for seed in data["ids"]:
        similarities = wave[ids] @ wave[seed]
        use = np.flatnonzero((ids != seed) & (similarities >= 0.995))
        best = use[np.argsort(-similarities[use], kind="stable")[:8]]
        result[str(seed)] = ids[best].tolist()
    return result


def sequence(data, rule, mode, near):
    """Yield global detection indices, updating the next request only after an answer."""
    selector = "sensitive" if mode in FOLLOW else mode
    initial = priority(data, rule, selector)
    history = []
    asked = set()
    confirmed = []
    extra = 0
    limit = 8 if mode == "extended" else CAP
    while len(asked) < limit:
        if mode in FOLLOW and confirmed:
            expand = (
                (mode == "matched" and len(confirmed) >= 2)
                or (mode == "extended" and len(history) >= 5)
                or (mode == "lean" and len(history) >= 3)
            )
            if expand:
                options = (i for seed in confirmed for i in near[str(seed)] if i not in asked)
                candidate = next(options, None)
                if candidate is not None and extra < (3 if mode == "extended" else 2):
                    asked.add(candidate)
                    answer = yield candidate
                    extra += 1
                    if answer != 3:
                        break
                    continue
        if extra:
            return
        if mode == "lean" and len(history) >= 3:
            return
        j = ask(data, initial, history, selector)
        if j is None:
            return
        idx = int(data["ids"][j])
        if idx in asked:
            raise ValueError("Duplicate query")
        asked.add(idx)
        answer = yield idx
        history.append((j, answer))
        if answer == 3:
            confirmed.append(idx)


def review(data, rule, mode, peaks, verified, near=None):
    """Replay a verified prefix. Unrequested or out-of-order labels are rejected."""
    if len(np.unique(peaks)) != len(peaks):
        raise ValueError("Ambiguous peak")
    if mode in FOLLOW and near is None:
        raise ValueError("Missing neighbour lists")
    stream = sequence(data, rule, mode, near)
    pending = next(stream, None)
    accepted = set()
    for peak, label in verified:
        if pending is None or peak != peaks[pending] or label not in set("NSVFQX"):
            raise ValueError("Expected the next requested peak and an NSVFQX label")
        if label == "F":
            accepted.add(pending)
        try:
            pending = stream.send("NSVFQX".index(label))
        except StopIteration:
            pending = None
    return accepted, pending
