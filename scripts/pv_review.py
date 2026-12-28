"""Audit the frozen dual-lead peak validator on an offline two-column recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_freeze import protocol
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.peak_burst import sustained
from src.peak_risk import veto
from src.peak_validation import NAMES, extract, masks
from src.research import REPORT


QRS_FIELDS = [
    "qrs_anchors",
    "delay_360hz",
    "lag_error_360hz",
    "template_primary",
    "template_secondary",
    "paired_shape",
    "noise_score",
    "qrs_keep",
    "qrs_decision",
]


BEAT_FIELDS = ["normal_anchors", "shape_error", "slope_error", "n_votes", "s_votes", "beat_decision"]


RHYTHM_FIELDS = [
    f"{label}_{field}"
    for label in ("n", "s")
    for field in ("pre_error", "rr_error", "context_error", "distance_rank", "uncertainty")
] + ["rhythm_decision"]


SV_FIELDS = ["s_cluster_distance", "s_cluster_width", "s_cluster_mass", "sv_margin", "sv_decision"]
PT_FIELDS = [
    "p_to_r_360hz",
    "p_delta_360hz",
    "p_similarity",
    "p_support",
    "residual_to_qrs",
    "qrs_width_ratio",
    "altered_qrs",
    "pt_decision",
]


def timing_audit(signal, fs, rows):
    """Append residual evidence to rows ending with the guarded S/V decision."""
    from src.pt_timing import FIELDS, features, revise

    p = np.array([r[0] for r in rows], int)
    base = np.array([LABELS.index(r[1]) for r in rows], int)
    keep = np.array([r[-1] != "EXCLUDED" for r in rows], bool)
    prior = np.array([LABELS.index(r[-1]) if keep[i] else base[i] for i, r in enumerate(rows)], int)
    idx, x = features(signal, fs, p, base, prior, keep, fast_filtfilt_sos)
    labels = revise(prior, keep, idx, x)
    cols = [
        FIELDS.index(k)
        for k in (
            "p_to_r",
            "p_delta",
            "p_similarity",
            "p_support",
            "residual",
            "width_ratio",
            "aberrant",
        )
    ]
    evidence = dict(zip(idx, x[:, cols], strict=True))
    for i, row in enumerate(rows):
        yield (*row, *evidence.get(i, [""] * len(cols)), LABELS[labels[i]] if keep[i] else "EXCLUDED")


GRAPH_FIELDS = [
    "qrs_cluster",
    "cluster_mass",
    "previous_qrs_distance",
    "next_qrs_distance",
    "graph_margin",
    "ensemble_margin",
    "graph_decision",
]


ATTENTION_FIELDS = [
    "n_coupling_percentile",
    "s_coupling_percentile",
    "width_percentile",
    "gat_mean",
    "gat_std",
    "gat_regularized_mean",
    "gat_regularized_std",
    "gat_gate_score",
    "gat_eligible",
    "gat_decision",
]


DOMAIN_FIELDS = [
    "domain_n_distance",
    "domain_s_distance",
    "domain_v_distance",
    "domain_mean",
    "domain_std",
    "domain_min",
    "domain_eligible",
    "domain_decision",
]


ENCODER_FIELDS = [
    "encoder_score",
    "encoder_margin",
    "encoder_rank",
    "exploratory_proposal",
    "encoder_decision",
]


def encoder_audit(signal, fs, p, keep, prior, idx, x, heads):
    from scripts.encoder_export import predict
    from src.encoder_features import features
    from src.encoder_exploratory import propose
    from src.encoder_rank import revise, rank

    valid = prior[idx] == 2
    idx = idx[valid]
    h = features(signal, fs, p, keep, prior, idx, x[valid, 0, 0], read("encoder-ssl"), fast_filtfilt_sos)
    score, margin = predict(h, heads)
    result = revise(prior, keep, idx, margin > 0)
    proposed = propose(h, score)
    order = rank(score, len(idx))
    details = {idx[j]: [score[j], margin[j], r + 1, int(proposed[j])] for r, j in enumerate(order)}
    for i, c in enumerate(result):
        yield [*details.get(i, [""] * (len(ENCODER_FIELDS) - 1)), LABELS[c] if keep[i] else "EXCLUDED"]


def domain_audit(signal, fs, p, keep, prior, idx, x, heads=None):
    from scripts.dig_freeze import protocol as domain_protocol
    from src.domain_graph import prototypes, attach, scores, PROTOTYPES
    from src.domain_guard import guarded

    cfg = read("dig-frozen")
    if cfg["protocol"] != domain_protocol():
        raise ValueError("Changed domain graph inputs")
    valid = prior[idx] == 2
    idx = idx[valid]
    proto = prototypes(signal, fs, p, prior, keep, idx, fast_filtfilt_sos)
    nodes = attach(x[valid], proto)
    stats = scores(nodes, cfg["models"]["full"])
    result, ok = guarded(prior, keep, idx, nodes, stats, cfg["limit"])
    extra = encoder_audit(signal, fs, p, keep, result, idx, nodes, heads) if heads is not None else None
    cols = [PROTOTYPES.index(f"{c}_nearest_proto") for c in "nsv"]
    details = {i: [*proto[j, cols], *(v[j] for v in stats), int(ok[j])] for j, i in enumerate(idx)}
    for i, r in enumerate(result):
        yield [
            *details.get(i, [""] * (len(DOMAIN_FIELDS) - 1)),
            LABELS[r] if keep[i] else "EXCLUDED",
            *(next(extra) if extra else ()),
        ]


def attention_audit(p, base, keep, prior, idx, x, domain_input=None, heads=None):
    from scripts.gat_freeze import protocol as attention_protocol
    from src.percentile_gat import augment, COLUMNS as names
    from src.gat_gate import ensembles
    from src.gat_guard import guarded

    cfg = read("gat-frozen")
    if cfg["protocol"] != attention_protocol():
        raise ValueError("Changed attention inputs")
    valid = prior[idx] == 2
    nodes = augment(p, base, keep, x)[valid]
    idx = idx[valid]
    stats = ensembles(nodes, cfg["models"])
    result, score, eligible = guarded(prior, keep, idx, nodes, stats, cfg["limit"])
    extra = (
        domain_audit(*domain_input, p, keep, result, idx, nodes, heads)
        if domain_input is not None
        else None
    )
    cols = [names.index(k) for k in ("n_early", "s_early", "width_rank")]
    details = {
        i: [
            *(100 * nodes[j, 0, 0, cols]),
            stats[0][0][j],
            stats[0][1][j],
            stats[1][0][j],
            stats[1][1][j],
            score[j] if np.isfinite(score[j]) else "",
            int(eligible[j]),
        ]
        for j, i in enumerate(idx)
    }
    for i, r in enumerate(result):
        yield [
            *details.get(i, [""] * (len(ATTENTION_FIELDS) - 1)),
            LABELS[r] if keep[i] else "EXCLUDED",
            *(next(extra) if extra else ()),
        ]


def graph_audit(signal, fs, rows, attention=False, domain=False, heads=None):
    """Append temporal graph evidence after all earlier decisions."""
    from scripts.tg_freeze import protocol as graph_protocol
    from src.beat_graph import FIELDS, graph
    from src.graph_guard import guarded
    from src.graph_scores import scores

    cfg = read("tg-frozen")
    if cfg["protocol"] != graph_protocol():
        raise ValueError("Changed temporal graph inputs")
    p = np.array([r[0] for r in rows], int)
    base = np.array([LABELS.index(r[1]) for r in rows], int)
    keep = np.array([r[-1] != "EXCLUDED" for r in rows], bool)
    prior = np.array([LABELS.index(r[-1]) if keep[i] else base[i] for i, r in enumerate(rows)], int)
    idx, x, groups = graph(signal, fs, p, base, prior, keep, fast_filtfilt_sos)
    values = scores(x, cfg["models"])
    result = guarded(prior, keep, idx, x, values, cfg["limits"])
    domain = domain or heads is not None
    extra = (
        attention_audit(p, base, keep, result, idx, x, (signal, fs) if domain else None, heads)
        if attention or domain
        else None
    )
    cols = [FIELDS.index(k) for k in ("mass", "previous_error", "next_error")]
    details = {
        i: [groups[j], *x[j, 0, 0, cols], values["graph"][j], values["full"][j]]
        for j, i in enumerate(idx)
    }
    for i, r in enumerate(rows):
        yield (
            *r,
            *details.get(i, [""] * 6),
            LABELS[result[i]] if keep[i] else "EXCLUDED",
            *(next(extra) if extra else ()),
        )


def sv_audit(signal, fs, peaks, x, base, prior, keep):
    from scripts.svc_train import protocol as sv_protocol
    from src.sv_clusters import FIELDS, features
    from src.sv_safety import guarded

    cfg = read("svc-frozen")
    if cfg["protocol"] != sv_protocol():
        raise ValueError("Changed S/V policy inputs")
    idx, candidates = features(signal, fs, peaks, x, base, prior, keep, fast_filtfilt_sos)
    labels, scores = guarded(prior, keep, idx, candidates, cfg["contrast"])
    where = {i: j for j, i in enumerate(idx)}
    fields = [FIELDS.index(k) for k in ("S_pre", "S_width", "S_mass")]
    for i, label in enumerate(labels):
        details = [""] * 4
        if i in where:
            j = where[i]
            details = [*candidates[j, fields], scores[j] if np.isfinite(scores[j]) else ""]
        yield [*details, LABELS[label] if keep[i] else "EXCLUDED"]


def rhythm_audit(signal, fs, peaks, base, x, keep, z, prior, sv=False):
    from scripts.pr_freeze import protocol as rhythm_protocol
    from src.p_rhythm import features, revise, uncertainty

    cfg = read("pr-frozen")
    if cfg["protocol"] != rhythm_protocol():
        raise ValueError("Changed rhythm protocol")
    f = features(signal, fs, peaks, x, base, keep, z, prior, fast_filtfilt_sos)
    labels = revise(prior, keep, np.arange(len(peaks)), f, z, cfg["limits"])
    extra = sv_audit(signal, fs, peaks, x, base, labels, keep) if sv else None
    risks = [uncertainty(f, z, j) for j in (0, 1)]
    for i, label in enumerate(labels):
        values = []
        for j, risk in enumerate(risks):
            values.extend(f[i, j, [2, 3, 4, 9]].tolist() if f[i, j, 0] else [""] * 4)
            values.append(risk[i] if np.isfinite(risk[i]) else "")
        yield [*values, LABELS[label] if keep[i] else "EXCLUDED", *(next(extra) if extra else ())]


def beat_audit(signal, fs, peaks, base, x, keep, rhythm=False, sv=False):
    from scripts.br_freeze import protocol as beat_protocol
    from src.beat_reclassification import FIELDS, features
    from src.beat_protection import protected

    cfg = read("br-frozen")
    report = read("br-summary")
    if (
        cfg["protocol"] != beat_protocol()
        or report["frozen"] != digest(REPORT / "br-frozen.json")
        or report["safeguard"] != digest(Path("src/beat_protection.py"))
    ):
        raise ValueError("Changed beat reclassification protocol")
    z = features(signal, fs, peaks, base, x, keep, fast_filtfilt_sos)
    labels = protected(base, keep, x, z, cfg["limits"])
    extra = rhythm_audit(signal, fs, peaks, base, x, keep, z, labels, sv) if rhythm or sv else None
    cols = [FIELDS.index(k) for k in ("anchors", "error", "slope_error", "normal_votes", "s_votes")]
    for i, label in enumerate(labels):
        values = z[i, cols].tolist() if z[i, 0] else [""] * len(cols)
        yield [*values, LABELS[label] if keep[i] else "EXCLUDED", *(next(extra) if extra else ())]


def template_audit(signal, fs, peaks, base, x, beats=False, rhythm=False, sv=False):
    from scripts.qv_freeze import protocol as template_protocol
    from src.qrs_validation import COLUMNS as fields, features, evidence
    from src.qrs_protection import revised

    cfg = read("qv-frozen")
    report = read("qv-summary")
    if (
        cfg["protocol"] != template_protocol()
        or report["frozen"] != digest(REPORT / "qv-frozen.json")
        or report["followup"]["rule"] != digest(Path("src/qrs_protection.py"))
    ):
        raise ValueError("Changed QRS validation rule")
    q = features(signal, fs, peaks, base, x, fast_filtfilt_sos)
    e = evidence(peaks, base, x, q, read("pv-risk")["model"])
    mask = e["baseline"] | revised(e, q, cfg["best"]["rule"])
    columns = [
        fields.index(k)
        for k in ("anchors", "delay", "residual", "template_a", "template_b", "paired_shape")
    ]
    result = []
    for i, removed in enumerate(mask):
        values = q[i, columns].tolist() if q[i, 0] else [""] * len(columns)
        result.append(
            [
                *values,
                e["risk"][i] if e["eligible"][i] else "",
                int(not removed),
                "EXCLUDED" if removed else LABELS[base[i]],
            ]
        )
    if beats or rhythm or sv:
        for row, details in zip(
            result, beat_audit(signal, fs, peaks, base, x, ~mask, rhythm, sv), strict=True
        ):
            row.extend(details)
    return result


LABELS = ("N", "S", "V", "F", "X", "MISSED", "REVIEW")


def audit(signal, fs, bundle, exploratory=False, qrs=False, beats=False, rhythm=False, sv=False):
    from scripts.rs_full import segment

    if read("pv-frozen")["protocol"] != protocol():
        raise ValueError("Changed peak validation protocol")
    peaks, x = extract(signal, fs, fast_filtfilt_sos)
    data, original = segment(*signal.T, fs, bundle)
    np.testing.assert_array_equal(peaks, original)
    base = data["base"]
    removed = masks(base, x)["adaptive"]
    extra = np.zeros(len(base), bool)
    if exploratory:
        if digest(REPORT / "pv-risk.json") != read("pv-summary")["risk"]:
            raise ValueError("Changed supplemental noise classifier")
        extra = sustained(peaks, veto(base, x, read("pv-risk")["model"]) & ~removed)
    extra_fields = (
        template_audit(signal, fs, peaks, base, x, beats, rhythm, sv)
        if qrs or beats or rhythm or sv
        else [()] * len(peaks)
    )
    for p, label, rejected, features, flag, details in zip(
        peaks, base, removed, x, extra, extra_fields, strict=True
    ):
        yield (
            int(p),
            LABELS[label],
            int(not rejected),
            "EXCLUDED" if rejected else LABELS[label],
            *[float(features[NAMES.index(k)]) for k in COLUMNS],
            *([int(flag)] if exploratory else []),
            *details,
        )


COLUMNS = ("lag", "agreement", "a_quality", "b_quality", "a_square", "b_square")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--leads", nargs=2, required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--burst-audit",
        action="store_true",
        help="Flag additional exploratory exclusions without changing the primary decision",
    )
    parser.add_argument(
        "--qrs-audit",
        action="store_true",
        help="Append morphology and timing evidence and the protected QRS decision",
    )
    parser.add_argument(
        "--beat-audit",
        action="store_true",
        help="Include QRS validation and append the offline N/S override and its template evidence",
    )
    parser.add_argument(
        "--rhythm-audit",
        action="store_true",
        help="Include both prior audits and the patient-relative rhythm decision",
    )
    parser.add_argument(
        "--sv-audit",
        action="store_true",
        help="Include all earlier decisions and the guarded S/V cluster score",
    )
    parser.add_argument(
        "--pt-audit",
        action="store_true",
        help="Append P-region timing, altered QRS evidence and the guarded offline decision",
    )
    parser.add_argument(
        "--graph-audit",
        action="store_true",
        help="Append QRS tracking, temporal graph scores and the protected decision",
    )
    parser.add_argument(
        "--attention-audit",
        action="store_true",
        help="Append recording percentiles, attention uncertainty and the final research decision",
    )
    parser.add_argument(
        "--domain-audit",
        action="store_true",
        help="Append patient prototype distances and domain-aligned graph decisions",
    )
    parser.add_argument(
        "--encoder-audit",
        action="store_true",
        help="Append SSL review ranks using the ensemble fitted without SVDB 852",
    )
    args = parser.parse_args()
    heads = None
    if args.encoder_audit:
        from scripts.encoder_lopo import protocol as encoder_protocol

        if read("encoder-folds")["protocol"] != encoder_protocol() or any(
            digest(Path(p)) != sha for p, sha in read("encoder-review-sources").items()
        ):
            raise ValueError("Changed encoder inputs")
        heads = read("encoder-review")["models"]
    domain = args.domain_audit or args.encoder_audit
    attention = args.attention_audit or domain
    graph_mode = args.graph_audit or attention
    timing = args.pt_audit or graph_mode
    sv = args.sv_audit or timing
    rhythm = args.rhythm_audit or sv
    beats = args.beat_audit or rhythm
    qrs = args.qrs_audit or beats
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(set(args.leads)) != 2 or any((reader.fieldnames or []).count(k) != 1 for k in args.leads):
            parser.error("Provide two distinct ECG columns")
        signal = np.asarray([[float(r[k]) for k in args.leads] for r in reader], float)
    from scripts.tcp_external import models

    rows = list(audit(signal, args.fs, models(), args.burst_audit, qrs, beats, rhythm, sv))
    if timing:
        rows = list(timing_audit(signal, args.fs, rows))
    if graph_mode:
        rows = list(graph_audit(signal, args.fs, rows, attention, domain, heads))
    header = (
        ["peak_360hz", "original", "keep", "validated", *COLUMNS]
        + (["burst_flag"] if args.burst_audit else [])
        + (QRS_FIELDS if qrs else [])
        + (BEAT_FIELDS if beats else [])
        + (RHYTHM_FIELDS if rhythm else [])
        + (SV_FIELDS if sv else [])
        + (PT_FIELDS if timing else [])
        + (GRAPH_FIELDS if graph_mode else [])
        + (ATTENTION_FIELDS if attention else [])
        + (DOMAIN_FIELDS if domain else [])
        + (ENCODER_FIELDS if args.encoder_audit else [])
    )
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    print(len(rows), "detections,", sum(r[2] == 0 for r in rows), "excluded. Research only.")
    if qrs:
        print(
            sum(r[header.index("qrs_keep")] == 0 for r in rows), "total exclusions with QRS validation."
        )
    if beats:
        print(sum(r[header.index("qrs_decision")] != r[-1] for r in rows), "reclassified V calls.")


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
