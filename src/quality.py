"""Version 1 heuristic. Windows flag acquisition issues without using beat labels."""

import numpy as np
from src.portable import check_sample_rate


def assess(raw, fs):
    fs = check_sample_rate(fs)
    x = np.asarray(raw, float).ravel()
    step = max(1, int(fs * 2 + 0.5))
    bad = ~np.isfinite(x)
    edges = np.flatnonzero(np.diff(np.r_[False, bad, False]))
    gap = max(edges[1::2] - edges[::2], default=0)
    missing = float(bad.mean()) if len(x) else 1.0
    counts = dict(flat=0, clipped=0, rough=0, drift=0)
    flags = []
    extreme = False
    for start in range(0, len(x), step):
        v = x[start : start + step]
        good = v[np.isfinite(v)]
        issues = ["missing"] if len(v) != len(good) else []
        if len(good) and np.max(np.abs(good)) > 1e50:
            extreme = True
            issues.append("range")
        elif len(good) < 2 or np.ptp(good) == 0:
            issues.append("flat")
        else:
            if len(good) >= 20 and np.mean((good == good.min()) | (good == good.max())) > 0.15:
                issues.append("clipped")
            if (
                len(good) > 2
                and np.mean(abs(np.diff(good, n=2))) / np.ptp(good) > 0.05 * (360 / fs) ** 0.5
            ):
                issues.append("rough")
            if len(good) >= step * 0.9 and len(good) >= 20:
                n = len(good) // 10
                if np.ptp(good[: 10 * n].reshape(10, n).mean(1)) / np.ptp(good) > 0.55:
                    issues.append("drift")
        if issues:
            flags.append([start, min(start + step, len(x)), issues])
            for k in counts:
                if k in issues:
                    counts[k] += len(v)
    fractions = {k: n / max(1, len(x)) for k, n in counts.items()}
    risk = (
        2 * fractions["flat"]
        + 0.5 * fractions["clipped"]
        + 0.65 * fractions["rough"]
        + 1.4 * fractions["drift"]
        + 5 * missing
    )
    unusable = extreme or missing > 0.05 or gap / fs > 0.5 or fractions["flat"] >= 0.95 or len(x) < 5
    score = 0 if unusable else max(0, int(100 * (1 - risk) + 0.5))
    category = (
        "unusable"
        if unusable
        else "poor"
        if score < 65
        else "acceptable"
        if score < 95 or flags
        else "excellent"
    )
    return dict(version=1, score=score, category=category, missing=missing, windows=flags, **fractions)
