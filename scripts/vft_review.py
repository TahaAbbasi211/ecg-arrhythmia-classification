"""Compare V/F research labels offline on one ECG column in mV."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from app.signal_io import decode_uploaded, read_signal_frame
from scripts.vf_policy import load as load_parent
from scripts.vft_evaluate import infer, load
from src import batch
from src.fusion import qrs_features
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence
from src.vf_guard import design
from src.vft_decision import blend


def compare(
    signal,
    fs,
    bundle,
    tree,
    contrastive=None,
    gate=None,
    multirate=None,
    adapt=None,
    ssl=None,
    recovery=None,
    multilead=None,
    group_dro=None,
    few_shot=None,
    active_budget=None,
    active_consensus=False,
    adaptive_budget=False,
    export_inputs=False,
    temporal_review=False,
    conformal_review=False,
    conformal_cap=False,
    domain_review=False,
    metric_review=False,
    temporal_fusion=None,
    fusion_verified=(),
    detections=None,
):
    metric_review = metric_review or temporal_fusion is not None
    if fusion_verified and temporal_fusion is None:
        raise ValueError("A temporal queue is required for verification")
    domain_review = domain_review or metric_review
    if domain_review and conformal_cap:
        raise ValueError("Domain review requires the uncapped comparator")
    conformal_review = conformal_review or conformal_cap or domain_review
    if conformal_review and (group_dro is None or few_shot is not None or export_inputs):
        raise ValueError("Conformal review requires the standalone two-lead comparator")
    if temporal_review:
        adaptive_budget = True
    if export_inputs and group_dro is None:
        raise ValueError("Two-lead inputs require the complete research comparator")
    if adaptive_budget and (few_shot is None or active_budget is not None or active_consensus):
        raise ValueError("Adaptive review requires encoders and a separate review sequence")
    if active_consensus and active_budget is None:
        raise ValueError("Consensus requires an active review budget")
    if active_budget is not None and few_shot is None:
        raise ValueError("Active review requires the few-shot encoders")
    if few_shot is not None and group_dro is None:
        raise ValueError("Few-shot review requires Group DRO")
    if group_dro is not None and multilead is None:
        raise ValueError("Group DRO requires two synchronized channels")
    if multilead is not None and recovery is None:
        raise ValueError("Two-lead comparison requires the recovery model")
    if recovery is not None and ssl is None:
        raise ValueError("Recovery requires the previous F review")
    if ssl is not None and adapt is None:
        raise ValueError("SSL verification requires routed labels")
    if adapt is not None and multirate is None:
        raise ValueError("Adaptation requires multi-resolution review")
    if multirate is not None and gate is None:
        raise ValueError("Multi-resolution review requires the mixture")
    if gate is not None and contrastive is None:
        raise ValueError("Both experts are required")
    if detections is None:
        out = analyze_portable(signal, fs, load_model())
        peaks = out["peaks"]
    else:
        x, peaks, b = detections
    if not len(peaks):
        if fusion_verified:
            raise ValueError("No matching peaks")
        return []
    if detections is None:
        b = out["signal"][peaks[:, None] + np.arange(-90, 110)]
        x = out["features"]
        production = out["pred"]
    else:
        model = load_model()["model"]
        production = (batch.predict(model, x) * model["decision_weights"]).argmax(1)
    b = b.astype("float32")
    x = x.astype("float32")
    f, _ = recording(x, b)
    z = evidence(x, b)
    vf = batch.predict(tree, design(f, z))[:, :5]
    qrs = qrs_features(b, z)
    pred, ids, scores = infer(vf, b, qrs, bundle)
    primary = bundle[0]["primary"]
    alpha = bundle[0]["rules"][primary][2]
    combined = dict(zip(ids, blend(scores[primary], vf[ids], alpha), strict=True))
    rows = [
        (
            int(t),
            "NSV"[production[i]],
            "NSVFX"[pred["reference"][i]],
            "NSVFX"[pred["cnn"][i]],
            "NSVFX"[pred[primary][i]],
            combined.get(i),
        )
        for i, t in enumerate(peaks)
    ]
    if contrastive is None:
        return rows
    from scripts.vfc_evaluate import infer as contrast_infer

    labels, eligible, pair = contrast_infer(vf, b, qrs, contrastive)
    np.testing.assert_array_equal(eligible, ids)
    np.testing.assert_array_equal(labels["reference"], pred["reference"])
    decision = labels[contrastive[0]["primary"]]
    weight = contrastive[0]["rule"][2]
    a, c = [dict(zip(ids, blend(pair[k], vf[ids], weight), strict=True)) for k in ("full", "replicate")]
    rows = [row + ("NSVFX"[decision[i]], a.get(i), c.get(i)) for i, row in enumerate(rows)]
    if gate is None:
        return rows
    from src.vf_moe import inputs, route

    block = inputs(
        vf[ids], scores["sequence"], scores["replicate"], pair["full"], pair["replicate"], gate["rules"]
    )
    np.testing.assert_array_equal(block["hybrid"], pred[primary][ids])
    np.testing.assert_array_equal(block["c"], decision[ids])
    variants, details = route(block, fs, gate)
    labels = pred["reference"].copy()
    labels[ids] = variants["moe"]
    sources = dict(zip(ids, details["source"], strict=True))
    quartiles = dict(
        zip(
            ids[details["disputed"]],
            zip(details["low"], details["median"], details["high"], strict=True),
            strict=True,
        )
    )
    rows = [
        row + ("NSVFX"[labels[i]], sources.get(i, "fixed"), *quartiles.get(i, (None, None, None)))
        for i, row in enumerate(rows)
    ]
    if multirate is None:
        return rows
    from scripts.vfr_evaluate import infer as review_multirate

    revised, eligible, raw = review_multirate(vf, labels, b, qrs, multirate)
    np.testing.assert_array_equal(eligible, ids)
    cfg = multirate[0]
    limits = [blend(raw[k], vf[ids], cfg["rule"][2]) for k in ("full", "replicate")]
    combined = dict(zip(ids, zip(*limits, strict=True), strict=True))
    rows = [
        row + ("NSVFX"[revised[cfg["primary"]][i]], *combined.get(i, (None, None)))
        for i, row in enumerate(rows)
    ]

    if adapt is None:
        return rows
    from src.vf_adapt import arbitrate, infer as review_adapt

    previous = revised[cfg["primary"]]
    neural = (raw["full"] + raw["replicate"]) * 0.5
    decisions, selected, stats = review_adapt(
        b, qrs, vf, previous, pred[primary], labels, neural, fs, adapt
    )
    np.testing.assert_array_equal(selected, ids)
    margins = dict(zip(ids, stats["local"], strict=True)) if stats["ready"] else {}
    routed, arbitration = arbitrate(previous, pred[primary], ids, stats, fs, adapt[0]["rule"][2])
    rows = [
        row
        + ("NSVFX"[decisions["adapt"][i]], margins.get(i), "NSVFX"[routed[i]], "NSVFX"[arbitration[i]])
        for i, row in enumerate(rows)
    ]

    if ssl is None:
        return rows
    from scripts.vfs_evaluate import infer as review_ssl
    from src.vfs_policy import revise

    selected, flags, scores = review_ssl(b, qrs, routed, fs, ssl)
    outcome = revise(routed, flags["review"])
    values = dict(
        zip(
            selected,
            zip(
                scores["full"],
                scores["replicate"],
                scores["tri_align"][:, 2],
                scores["tri_align73"][:, 2],
                strict=True,
            ),
            strict=True,
        )
    )
    rows = [
        row + ("REVIEW" if outcome[i] == 6 else "NSVFX"[outcome[i]], *values.get(i, (None,) * 4))
        for i, row in enumerate(rows)
    ]

    if recovery is None:
        return rows
    from scripts.frec_evaluate import infer as recover
    from src.frec_policy import combine

    masks, data = recover(b, qrs, outcome, fs, recovery)
    followup = combine(outcome, masks)
    rows = [
        row
        + tuple(
            "F" if m[i] else row[21]
            for m in (
                masks["recovery"],
                masks["strict"],
                masks["single"],
                followup["combined"],
                followup["corroborated"],
            )
        )
        + (float(data["consensus"][i]) if outcome[i] == 0 else None,)
        for i, row in enumerate(rows)
    ]

    if multilead is None:
        return rows
    from scripts.mlf_prepare import secondary
    from scripts.mlf_evaluate import infer as dual
    from src.frec_policy import revise as recovered
    from src.portable import SignalError

    other, models = multilead
    if np.shape(other) != np.shape(signal) and not (export_inputs and other is None):
        raise ValueError("Provide two synchronized ECG channels")
    prior = recovered(outcome, followup["combined"])
    try:
        second = secondary(other, fs, peaks) if other is not None else None
    except SignalError:
        second = None
    changes, low, valid = dual(b, second, qrs, prior, fs, models)
    rows = [
        row
        + (
            "F" if changes["fusion"][i] else row[29],
            float(low[i]) if valid[i] else None,
            "F" if changes["cross"][i] else row[29],
        )
        for i, row in enumerate(rows)
    ]

    if group_dro is None:
        return rows
    from scripts.dro_data import encode
    from scripts.dro_evaluate import infer as score_groups
    from src.multilead import inputs, reliable
    from src.dro_policy import supported, morphology

    previous = recovered(prior, changes["fusion"])
    features = np.zeros((len(previous), 278), np.float32)
    usable = np.zeros(len(previous), bool)
    if second is not None and (fs >= 180 or few_shot is not None or export_inputs or conformal_review):
        features = encode(*inputs(b, second, qrs))
        usable = reliable(b, second)
    m, score, eligible = score_groups(features, previous, usable, low, fs, group_dro)
    local = supported(previous, features, score, m)
    if export_inputs:
        return peaks, features, recovered(previous, local["confirmed"]), usable
    paired = morphology(previous, features, usable, score, m)
    rows = [
        r
        + tuple(
            "F" if mask[i] else r[32]
            for mask in (m["robust"], local["confirmed"], local["dual_support"], paired["paired_shape"])
        )
        + (float(score[i]) if eligible[i] else None,)
        for i, r in enumerate(rows)
    ]

    if conformal_review:
        from scripts.al_study import rank, rankers
        from scripts.shot_study import load as load_shots
        from scripts.tcp_study import load as load_temporal
        from scripts.cp_report import frozen
        from src.shot_encoder import embed
        from src.conformal_review import proposals, select as select_calls

        parent = recovered(previous, local["confirmed"])
        policy = frozen()["primary"]
        z = {k: embed(*model, features) for k, model in load_shots()[1].items()}
        ranks = rank(features, rankers())
        calls = proposals(features, z, parent, usable, ranks, load_temporal()["models"]["full"])
        decisions = select_calls(calls, policy, "capped" if conformal_cap else "combined")
        output = []
        for i, row in enumerate(rows):
            labels, action = decisions.get(i, ("", row[36]))
            output.append(row + (calls.get(i), labels, int(i in calls and action == "REVIEW"), action))
        if domain_review:
            from scripts.ha_study import load as load_domain
            from src.domain_review import inference, candidates, changes as domain_changes

            domain, models = load_domain()
            ids, scores, uncertainty = inference(features, parent, usable, ranks, models, domain)
            items = candidates(parent, decisions, ids, scores, uncertainty, domain)
            updates = domain_changes(items, domain, "guarded")
            details = {
                i: (float(s[3]), float(u)) for i, s, u in zip(ids, scores, uncertainty, strict=True)
            }
            labels_by_id = {3: "F", 6: "REVIEW"}
            domain_rows = [
                r + details.get(i, (None, None)) + (labels_by_id[updates[i]] if i in updates else r[-1],)
                for i, r in enumerate(output)
            ]
            if not metric_review:
                return domain_rows
            from src.replay_metric import (
                score as metric_score,
                load as load_metric,
                decide as metric_decide,
            )

            cfg, encoders = load_metric()
            base = parent.copy()
            for i, (_, action) in decisions.items():
                if action == "REVIEW":
                    base[i] = 6
            for i, label in updates.items():
                base[i] = label
            selected, ev, relative = metric_score(features, parent, usable, ranks, base, encoders)
            delta = metric_decide(selected, base[selected], ev, cfg, "sparse")
            confidence = dict(zip(selected, relative[:, :2].mean(1).tolist(), strict=True))
            names = {2: "V", 3: "F", 6: "REVIEW"}
            metric_rows = [
                r + (confidence.get(i), int(delta.get(i) == 6), names[delta[i]] if i in delta else r[-1])
                for i, r in enumerate(domain_rows)
            ]
            if temporal_fusion is None:
                return metric_rows
            from src.mt_policy import confirmed

            for i, label in delta.items():
                base[i] = label
            if temporal_fusion in ("residual", "residual-compact", "residual-fallback"):
                from scripts.rs_study import load as load_students, infer as infer_students
                from src.residual_policy import queues as student_queues, rankings, fallback

                cfg, bundle = load_students()
                raw = infer_students(b, x, bundle)
                chosen = student_queues(base, raw, cfg)
                if temporal_fusion == "residual-fallback":
                    queue, key = fallback(chosen, raw)
                elif temporal_fusion == "residual-compact":
                    queue, key = chosen["compact"], "combined"
                else:
                    key = cfg["primary"]
                    queue = chosen[key]
                ranking = rankings(raw)[key]
            else:
                from scripts.mt_study import load as load_mt, infer as infer_mt
                from src.mt_policy import MODES, backlog, choose, scores as mt_scores

                mt_cfg, models = load_mt()
                raw, proto = infer_mt(b, x, models)
                queues = choose(base, raw, proto, mt_cfg)
                if temporal_fusion in ("backlog", "backlog-single"):
                    mode = "single" if temporal_fusion == "backlog-single" else "full"
                    queue, ranking = backlog(queues, mode), raw[:, MODES.index(mode)]
                elif temporal_fusion == "mixed":
                    queue, ranking = queues["mixed"], mt_scores(raw)[:, 0]
                else:
                    raise ValueError("Unknown temporal queue")
            order = {i: rank for rank, i in enumerate(queue, 1)}
            accepted = confirmed(peaks, queue, fusion_verified)
            return [
                r + (float(ranking[i]), order.get(i), "F" if i in accepted else r[-1])
                for i, r in enumerate(metric_rows)
            ]
        return output
    if few_shot is None:
        return rows
    from scripts.shot_study import infer as score_shots
    from src.shot_policy import annotations, review_ids, select

    reviewed, (cfg, encoders) = few_shot
    parent = recovered(previous, local["confirmed"])
    stop = len(peaks) // 5
    begin = min(len(peaks), stop + 3)
    cutoff = begin
    pending = None
    if adaptive_budget:
        from scripts.al_study import load as load_rankers, rank
        from scripts.bal_study import protocol as load_budget
        from src.bayesian_review import replay
        from src.shot_encoder import embed

        _, models = load_rankers()
        z = {k: embed(*model, features) for k, model in encoders.items()}
        ranks = rank(features, models)
        pending, changed, cutoff = replay(
            features,
            z,
            parent,
            usable,
            ranks,
            peaks,
            reviewed,
            corroborate=True,
            **load_budget()["policies"]["adaptive"],
        )
        if temporal_review and pending is None:
            from scripts.tcp_study import load as load_temporal
            from src.temporal_review import refine

            path = [(int(np.searchsorted(peaks, t)), "NSVFQX".index(label)) for t, label in reviewed]
            changed.update(
                refine(features, z, parent, usable, ranks, cutoff, changed, path, load_temporal())
            )
        requested = set() if pending is None else {pending}

    elif active_budget is not None:
        from scripts.al_study import init_review, load, rank
        from src.active_review import (
            INTERMEDIATE,
            choose,
            consensus,
            features as score_active,
            review_sequence,
        )
        from src.shot_encoder import embed

        protocol, models = load()
        z = {k: embed(*model, features) for k, model in encoders.items()}
        pool = init_review(features, z, parent, usable, rank(features[:stop], models))
        pending = review_sequence(pool, peaks[:stop], reviewed, active_budget)
        requested = set() if pending is None else {pending}
        changed = {}
        if pending is None:
            inputs = pool, features, z, parent, usable, begin
            values = score_active(*inputs, exemplar=active_consensus)
            rule = protocol["rule"]
            if active_consensus:
                values = consensus(values, score_active(*inputs, semi=False, exemplar=True))
                rule = INTERMEDIATE
            changed = dict.fromkeys(choose(values, rule), "F")
    else:
        labels = annotations(peaks[:stop], reviewed, usable[:stop])
        requested = set(review_ids(parent[:stop], usable[:stop]))
        values = score_shots(features, parent, usable, labels, begin, encoders)[5]
        changed = dict.fromkeys(select(values, cfg["rule"]), "F")

    def partition(i):
        if i < stop:
            return "support"
        if i < begin:
            return "gap"
        if cutoff is None:
            return "pending"
        return "unchanged" if i < cutoff else "query"

    return [
        row
        + (
            partition(i),
            int(i in requested),
            changed.get(i, row[36]) if i >= begin and pending is None else None,
        )
        for i, row in enumerate(rows)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--contrastive", action="store_true", help="Append agreement label and both F scores"
    )
    parser.add_argument(
        "--moe", action="store_true", help="Include both experts, routing and F support quartiles"
    )
    parser.add_argument(
        "--multirate", action="store_true", help="Include the mixture and multi-resolution review"
    )
    parser.add_argument(
        "--adapt",
        action="store_true",
        help="Include V/F prototype recovery, margin and exploratory routing",
    )
    parser.add_argument(
        "--ssl", action="store_true", help="Include selective F review and the four encoder scores"
    )
    parser.add_argument(
        "--recover-f", action="store_true", help="Include N-to-F recovery and exploratory controls"
    )
    parser.add_argument(
        "--second-column", help="Synchronized auxiliary ECG in mV for dual-lead F review"
    )
    parser.add_argument(
        "--group-dro",
        action="store_true",
        help="Include frozen and exploratory two-lead Group DRO results",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Flag up to 15 early review candidates and show query labels",
    )
    parser.add_argument(
        "--support", type=Path, help="CSV of verified early peak_360hz,label pairs for one recording"
    )
    parser.add_argument(
        "--active-budget",
        type=int,
        choices=(5, 10, 15),
        help="Request one early peak at a time and replay --support in review order",
    )
    parser.add_argument(
        "--active-consensus",
        action="store_true",
        help="Use exploratory matched F templates with verified-only agreement",
    )
    parser.add_argument(
        "--adaptive-budget",
        action="store_true",
        help="Exploratory Bayesian review with ranker confirmation and up to 15 requests",
    )
    parser.add_argument(
        "--temporal-review",
        action="store_true",
        help="Add calibrated temporal checks to adaptive two-lead review",
    )
    parser.add_argument(
        "--conformal-review",
        action="store_true",
        help="Apply frozen patient-level selective F review without support labels",
    )
    parser.add_argument(
        "--conformal-cap",
        action="store_true",
        help="Also cap automated F calls at 10 percent of scorable proposals",
    )
    parser.add_argument(
        "--domain-review",
        action="store_true",
        help="Append exploratory domain-calibrated hierarchical F review",
    )
    parser.add_argument(
        "--metric-review",
        action="store_true",
        help="Append experimental contrastive F/V decisions for sparse F calls",
    )
    parser.add_argument(
        "--temporal-fusion",
        choices=(
            "mixed",
            "backlog",
            "backlog-single",
            "residual",
            "residual-compact",
            "residual-fallback",
        ),
        nargs="?",
        const="mixed",
        help="Append a review queue. Residual modes select up to three N peaks. Backlog is exploratory.",
    )
    parser.add_argument(
        "--fusion-verified", type=Path, help="CSV with peak_360hz,label for queried beats"
    )
    args = parser.parse_args()
    fusion_verified = []
    if args.fusion_verified:
        if not args.temporal_fusion:
            parser.error("--fusion-verified requires --temporal-fusion")
        with args.fusion_verified.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["peak_360hz", "label"]:
                parser.error("Expected peak_360hz,label columns")
            fusion_verified = [(int(r["peak_360hz"]), r["label"]) for r in reader]
    args.metric_review = args.metric_review or args.temporal_fusion is not None
    args.domain_review = args.domain_review or args.metric_review
    if args.domain_review and args.conformal_cap:
        parser.error("--domain-review cannot be combined with --conformal-cap")
    args.conformal_review = args.conformal_review or args.conformal_cap or args.domain_review
    if args.temporal_review:
        args.adaptive_budget = True
    if args.adaptive_budget and (args.active_budget is not None or args.active_consensus):
        parser.error("--adaptive-budget cannot be combined with fixed active review")
    if args.active_consensus and args.active_budget is None:
        parser.error("--active-consensus requires --active-budget")
    if args.support is not None or args.active_budget is not None or args.adaptive_budget:
        args.few_shot = True
    if args.conformal_review and args.few_shot:
        parser.error("--conformal-review cannot be combined with support or active review")
    if args.few_shot or args.conformal_review:
        args.group_dro = True
    if args.group_dro and args.second_column is None:
        parser.error("--group-dro requires --second-column")
    if args.second_column is not None:
        args.recover_f = True
    if args.recover_f:
        args.ssl = True
    if args.ssl:
        args.adapt = True
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    torch.set_num_threads(1)
    headers = ["peak_360hz", "production", "five_class", "cnn", "hybrid", "hybrid_F_score"]
    contrastive = None
    gate = None
    multirate = None
    if args.contrastive or args.moe or args.multirate or args.adapt:
        from scripts.vfc_evaluate import load as contrast_load

        contrastive = contrast_load()
        headers.extend(["contrastive", "F_score_42", "F_score_73"])
    if args.moe or args.multirate or args.adapt:
        from scripts.vfm_evaluate import load_gate

        gate = load_gate()
        headers.extend(["moe", "route", "gate_F_q25", "gate_F_q50", "gate_F_q75"])
    if args.multirate or args.adapt:
        from scripts.vfr_evaluate import load as load_multirate

        multirate = load_multirate()
        headers.extend(["multirate", "multirate_F_42", "multirate_F_73"])
    adapt = None
    if args.adapt:
        from scripts.vfa_evaluate import load as load_adapt

        adapt = load_adapt()
        headers.extend(["adapt", "local_F_margin", "exploratory_route", "exploratory_arbitration"])
    ssl = None
    if args.ssl:
        from scripts.vfs_evaluate import load as load_ssl

        ssl = load_ssl()
        headers.extend(["ssl_decision", "binary_F_42", "binary_F_73", "background_42", "background_73"])
    recovery = None
    if args.recover_f:
        from scripts.frec_evaluate import load as load_recovery

        recovery = load_recovery()
        headers.extend(
            [
                "recovery",
                "strict_recovery",
                "single_task",
                "exploratory_combined",
                "exploratory_corroborated",
                "recovery_score",
            ]
        )
    multilead = None
    if args.second_column is not None:
        from scripts.mlf_evaluate import load as load_dual

        if args.second_column not in frame or args.second_column == args.column:
            parser.error("Choose a distinct synchronized second ECG column")
        multilead = frame[args.second_column].to_numpy(dtype=float), load_dual()
        headers.extend(["multilead", "cross_lead_F_score", "exploratory_cross_42"])
    group_dro = None
    if args.group_dro:
        from scripts.dro_evaluate import load as load_groups

        group_dro = load_groups()
        headers.extend(
            [
                "group_dro",
                "exploratory_confirmed",
                "exploratory_dual_support",
                "exploratory_paired_shape",
                "group_dro_F_score",
            ]
        )
    if args.conformal_review:
        headers.extend(["conformal_F_score", "conformal_set", "refer_F", "conformal_decision"])
    if args.domain_review:
        headers.extend(["domain_F_score", "expert_F_std", "domain_decision"])
    if args.metric_review:
        headers.extend(["metric_F_rank", "metric_refer", "metric_decision"])
    if args.temporal_fusion:
        headers.extend(["fusion_F_score", "fusion_queue_position", "fusion_decision"])
    few_shot = None
    if args.few_shot:
        from scripts.shot_study import load as load_shots

        verified = []
        if args.support is not None:
            with args.support.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ["peak_360hz", "label"]:
                    parser.error("Expected peak_360hz,label columns")
                verified = [(int(r["peak_360hz"]), r["label"]) for r in reader]
        few_shot = verified, load_shots()
        decision = "active_decision" if args.active_budget is not None else "few_shot"
        if args.active_consensus:
            decision = "active_consensus"
        if args.adaptive_budget:
            decision = "adaptive_decision"
        if args.temporal_review:
            decision = "temporal_decision"
        headers.extend(["shot_partition", "request_review", decision])
    rows = compare(
        frame[args.column].to_numpy(dtype=float),
        args.fs,
        load(),
        load_parent()[1],
        contrastive,
        gate,
        multirate,
        adapt,
        ssl,
        recovery,
        multilead,
        group_dro,
        few_shot,
        args.active_budget,
        args.active_consensus,
        args.adaptive_budget,
        temporal_review=args.temporal_review,
        conformal_review=args.conformal_review,
        conformal_cap=args.conformal_cap,
        domain_review=args.domain_review,
        metric_review=args.metric_review,
        temporal_fusion=args.temporal_fusion,
        fusion_verified=fusion_verified,
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    print(
        len(rows),
        "classified events.",
        sum(r[2] != r[4] for r in rows),
        "hybrid changes. Research only.",
    )
    if contrastive is not None:
        print(sum(r[2] != r[6] for r in rows), "contrastive changes from five-class labels.")
    if gate is not None:
        print(sum(r[2] != r[9] for r in rows), "mixture changes from five-class labels.")
    if multirate is not None:
        print(sum(r[9] != r[14] for r in rows), "multi-resolution changes from mixture labels.")
    if adapt is not None:
        print(sum(r[14] != r[17] for r in rows), "prototype changes from multi-resolution labels.")
    if ssl is not None:
        print(sum(r[21] == "REVIEW" for r in rows), "routed F calls referred for review.")
    if recovery is not None:
        print(sum(r[21] != r[26] for r in rows), "N-to-F changes by the frozen model.")
    if args.conformal_review:
        print(
            sum(r[headers.index("refer_F")] for r in rows),
            "additional F calls referred by conformal review.",
        )
    if args.domain_review:
        prev, dom = headers.index("conformal_decision"), headers.index("domain_decision")
        print(sum(r[dom] != r[prev] for r in rows), "changes from conformal review. Exploratory only.")
    if args.metric_review:
        print(
            sum(r[headers.index("metric_decision")] != r[dom] for r in rows),
            "metric changes including",
            sum(r[headers.index("metric_refer")] for r in rows),
            "referrals.",
        )
