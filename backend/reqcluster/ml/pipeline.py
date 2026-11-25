import time

import numpy as np

from ..embeddings import calibration
from ..domain import ClusteringParams, ClusteringResult
from ..errors import Invalid
from . import cluster, labels as L, graph, keywords, reduce


# Small uploads: one UMAP seed decides too much (bit_control ARI .13-.24 over 20 seeds). Consensus
# of 5 seeds + rescue, 8 labelled sets x 10 seeds (findings/exp/small_accuracy.py): mean ARI
# MiniLM .311 -> .374, gte .348 -> .383, worst seed MiniLM .036 -> .047, gte -.102 -> .066, noise
# ~12% -> ~4%; 14/16 model x set pairs improve (dependency_gold drops: finer clusters). At
# 1.2-2k: multidomain gte .726 -> .759, uav_fms_2k MiniLM .992 -> .982. The cap bounds the n^2
# co-association matrix and the extra UMAP runs (about 4 x 5 s at 2k rows on CPU).
# UMAP is chaotic under float noise (1e-7 input noise gives an unrelated layout), so 5 runs could
# all land in one of two modes (app embeddings of data/sample: ARI .29 vs ~.48). 9 sets x 20 draws
# (findings/exp/consensus_variance.py): 20 runs, extras on the 10-D layout only at 100 epochs: mean
# ARI .469 -> .473, p10 .439 -> .458, pairwise agreement .792 -> .846; granularity-limited sets lose ~.02.
CONSENSUS_MIN, CONSENSUS_MAX, CONSENSUS_RUNS = 20, 2000, 20
CONSENSUS_EPOCHS = 100


def _cluster(X, x10, params: ClusteringParams, mcs: int, seed: int):
    hdb, probs = cluster.hdbscan(x10, mcs, params.min_samples)
    if params.clusterer != "ward" and CONSENSUS_MIN <= len(x10) <= CONSENSUS_MAX:
        g = reduce.knn(X)
        runs = [hdb] + [cluster.hdbscan(reduce.layout10(X, (seed + i) % 2**32, CONSENSUS_EPOCHS, g),
                                        mcs, params.min_samples)[0] for i in range(1, CONSENSUS_RUNS)]
        return cluster.consensus(runs, mcs, params.min_samples, X)
    if params.clusterer != "ward" or (hdb == -1).all():
        return hdb, probs
    # ward draws the groups (ARI uav10k .963 -> .999, multidomain .688 -> .722), HDBSCAN keeps
    # flagging outliers (adversarial .413 vs .346 for pure ward): findings/exp/hybrid_noise.py
    w, _ = cluster.ward(x10, seed)
    noise = hdb == -1
    labels = L.relabel_contiguous(np.where(noise, -1, w))
    return labels, cluster.membership(x10, labels)


def run(embeddings, texts, params: ClusteringParams, *, seed: int, threads: int = 1,
        progress=None, relabel=None) -> ClusteringResult:
    X = np.asarray(embeddings, dtype=np.float32)
    if X.ndim != 2 or len(X) == 0:
        raise Invalid("embeddings must be a non-empty 2-D array")
    n = len(X)
    if len(texts) != n:
        raise Invalid(f"embeddings ({n}) and texts ({len(texts)}) length mismatch")

    durations: dict[str, float] = {}
    warnings: list[str] = []

    def step(name, frac, fn):
        if progress:
            progress(frac, name)
        t = time.perf_counter()
        out = fn()
        durations[name] = time.perf_counter() - t
        return out

    # Exact duplicates distort HDBSCAN density (uav_fms_stress_600): cluster unique rows, broadcast.
    _, first, inv = np.unique(np.round(X, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)  # keep first-occurrence order so unique data is unchanged
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.reshape(-1)]
    U = X[first[order]]
    x10u, xyu = step("reduce", 0.0, lambda: reduce.reduce(U, seed))
    mcs = params.min_cluster_size or cluster.auto_min_cluster_size(len(U))
    labels_u, probs_u = step("cluster", 0.4, lambda: _cluster(U, x10u, params, mcs, seed))
    new_u = cluster.duplicate_groups(U, labels_u, np.bincount(inv, minlength=len(U)), mcs)
    grown = np.flatnonzero((new_u != labels_u) & (labels_u == -1))
    if len(grown):
        probs_u = probs_u.copy()
        probs_u[grown] = cluster.membership(x10u, new_u)[grown]
    labels_u = new_u
    labels, probs, x10, xy = labels_u[inv], probs_u[inv], x10u[inv], xyu[inv]
    names: dict[int, str] = {}
    out = relabel(labels, x10) if relabel else None
    if out is not None:
        raw, raw_names = out
        labels = L.relabel_contiguous(np.asarray(raw))
        names = {int(labels[i]): raw_names[int(raw[i])] for i in np.flatnonzero(labels >= 0)
                 if int(raw[i]) in raw_names}
        probs = cluster.membership(x10, labels)
    clusters = step("keywords", 0.7, lambda: keywords.label_clusters(texts, labels))
    edges = step("graph", 0.85, lambda: graph.build(
        X, labels, params.sim_threshold if params.sim_threshold is not None
        else calibration().graph, params.top_k, seed, threads))
    for c in clusters:
        c.label = names.get(c.cluster_id, c.label)
    if progress:
        progress(1.0, "done")

    if n < 5:
        warnings.append("fewer than 5 requirements: clustering skipped")
    if not clusters:
        warnings.append("all requirements were classified as noise")
    elif len(clusters) == 1:
        warnings.append("only one cluster found")
    return ClusteringResult(labels, probs, x10, xy, clusters, edges, warnings, durations)
