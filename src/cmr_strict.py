"""Prespecified conservative sensitivity arm after patient-fold calibration losses."""

from src.cmr import policy

BUFFER = 0.08


def strict(grid, peaks, x, ok, cfg):
    (p, _), details = policy(grid, peaks, x, ok, cfg)
    active = details["active"] & (details["margin"] > BUFFER)
    out = grid[1].copy()
    out[out == 1] = 1 + active.astype(int)
    return (p, out), dict(details, active=active)
