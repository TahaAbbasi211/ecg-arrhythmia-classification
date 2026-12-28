"""Reproduce the fixed residual grid from a two-lead recording for blind inference."""

from functools import lru_cache
import numpy as np
from scripts.dro_report import read
from scripts.pv_review import audit, timing_audit, LABELS
from scripts.train_v3 import fast_filtfilt_sos
from src.beat_graph import graph
from src.graph_guard import guarded as temporal
from src.graph_scores import scores as temporal_scores
from src.percentile_gat import augment
from src.gat_guard import guarded as attention
from src.gat_gate import ensembles
from src.domain_graph import prototypes, attach, scores
from src.domain_guard import guarded
from src.encoder_features import features
from src.mst_features import windows


@lru_cache(None)
def settings():
    from scripts.tcp_external import models

    return models(), read("tg-frozen"), read("gat-frozen"), read("dig-frozen"), read("encoder-ssl")


def prepare(signal, fs):
    bundle, tg, gat, dig, encoder = settings()
    rows = list(timing_audit(signal, fs, list(audit(signal, fs, bundle, sv=True))))
    p = np.array([v[0] for v in rows], int)
    base = np.array([LABELS.index(v[1]) for v in rows], int)
    keep = np.array([v[-1] != "EXCLUDED" for v in rows], bool)
    prior = np.array([LABELS.index(v[-1]) if keep[i] else base[i] for i, v in enumerate(rows)], int)
    idx, x, _ = graph(signal, fs, p, base, prior, keep, fast_filtfilt_sos)
    prior = temporal(prior, keep, idx, x, temporal_scores(x, tg["models"]), tg["limits"])
    valid = prior[idx] == 2
    idx, x = idx[valid], augment(p, base, keep, x)[valid]
    prior = attention(prior, keep, idx, x, ensembles(x, gat["models"]), gat["limit"])[0]
    valid = prior[idx] == 2
    idx, x = idx[valid], x[valid]
    proto = prototypes(signal, fs, p, prior, keep, idx, fast_filtfilt_sos)
    nodes = attach(x, proto)
    prior = guarded(prior, keep, idx, nodes, scores(nodes, dig["models"]["full"]), dig["limit"])[0]
    valid = prior[idx] == 2
    idx = idx[valid]
    h = features(signal, fs, p, keep, prior, idx, nodes[valid, 0, 0], encoder, fast_filtfilt_sos)
    w = windows(signal, fs, p, idx, fast_filtfilt_sos)
    return dict(p=p, base=base, keep=keep, prior=prior, idx=idx, x=h, w=w)
