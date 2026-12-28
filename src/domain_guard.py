"""Post-replay safeguards for uncertain V morphology, before temporal replication."""

from src.domain_graph import FIELDS
from src.domain_gate import decide


def guarded(prior, keep, idx, x, stats, limit, *, stress_veto=True):
    _, original = decide(prior, keep, idx, x, stats, limit)
    f = dict(zip(FIELDS, x[:, 0, 0].T, strict=True))
    sn = f["s_nearest_proto"]
    nn = f["n_nearest_proto"]
    vn = f["v_nearest_proto"]
    width = f["width_rank"]
    # Require a very early beat with typical width or no local V support.
    isolated = (f["v_support"] == 0) & (f["s_support"] > 2) & (vn > 0.20)
    early = original & (width < 0.95) & (((f["n_early"] < 0.005) & (width < 0.85)) | isolated)
    # Strong prototype evidence can also occur outside the original timing gate.
    rare_v = (
        (f["v_rate"] < 0.02)
        & (f["s_rate"] > 0.05)
        & (f["s_support"] > 2)
        & (sn < 0.5 * nn)
        & (vn > 0.5)
        & (width < 0.85)
    )
    narrow = (
        (width < 0.1)
        & (f["width"] < 0.9)
        & (sn < nn * 0.75)
        & (sn < vn)
        & (f["s_qrs_proto"] < 0.15)
        & (f["s_timing"] < 0.15)
    )
    # For nearly identical N and S shapes require pre-QRS and rhythm agreement.
    recurrent = (
        (f["s_qrs_proto"] < 0.01)
        & (f["n_qrs_proto"] < 0.01)
        & (f["s_pre_proto"] < 0.10)
        & (f["s_timing_proto"] < 0.10)
        & (f["s_support"] > 2)
        & (width < 0.85)
        & (f["s_rate"] > 0.05)
        & (f["s_support"] > f["v_support"])
    )
    ok = early | rare_v | narrow | recurrent
    if stress_veto:
        # Added after refitting on different subjects. With a recurrent V
        # shape, abstain on extreme timing or overlapping S/V rhythms.
        conflict = (f["cluster_v"] > 0.20) & (vn < 0.15)
        tied = (f["s_support"] < f["v_support"]) & (f["s_timing"] < 0.02) & (f["v_timing_proto"] < 0.10)
        ok &= ~(conflict & ((f["n_early"] < 0.001) | tied))
    out = prior.copy()
    out[idx[ok & (stats[2] > limit)]] = 1
    return out, ok
