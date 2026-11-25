"""Run-to-run variance of the small-set consensus path, and candidate fixes.

Finding that motivates it: UMAP is chaotic. A 1e-7 change in the embeddings (batching noise)
moves the 10-D layout by up to ~5 and a seeded run becomes an independent random draw. The
5-run consensus then lands in different modes (sample: ARI .29 k7 vs .50 k11).

Each job = (dataset, draw). A draw uses seeds draw*1000 + i, so draws never share UMAP runs.
Per draw: 20 standard UMAP+HDBSCAN runs (prefixes give R=5/10/20), 5 runs with 500 epochs,
5 runs with spectral init. Finals on the co-association matrix:
  hdb   HDBSCAN(precomputed 1-co)  (production)
  eac5  average linkage, cut at 0.5 (majority co-membership; Fred & Jain 2005)
  eacL  average linkage, cut in the largest gap between merge heights (max lifetime)
All finals: clusters < mcs become noise, then production `rescue`.

Output: var/cache/gate/consensus_variance.jsonl + summary (mean / sd / p10 / pairwise agreement).
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import itertools
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "var" / "cache" / "gate"
EMB = GATE / "consensus_variance_emb"
MEDOID = "--medoid" in sys.argv  # medoid partition (max mean ARI to the other runs) + rescue
EP100 = "--ep100" in sys.argv or MEDOID  # runs 1..R-1 at 100 epochs (run 0 stays 200: it is the shown layout)
OUT = GATE / ("consensus_variance_medoid.jsonl" if MEDOID else
              "consensus_variance_ep100.jsonl" if EP100 else "consensus_variance.jsonl")
DSS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
       "adversarial", "uav_fms_stress_600", "promise", "multidomain", "uav_fms_2k"]
DRAWS = int(os.environ.get("DRAWS", 20))


def load(ds):
    df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
    return df.text.astype(str).tolist(), df.module.astype(str).values


def embed_all():
    """Embeddings exactly as the app builds them (build_texts base + embeddings.embed, CPU)."""
    os.environ.setdefault("REQCLUSTER_EMBEDDING_DEVICE", "cpu")
    import tempfile
    os.environ.setdefault("REQCLUSTER_HOME", tempfile.mkdtemp())
    from reqcluster import embeddings
    from reqcluster.texts import build_texts
    EMB.mkdir(parents=True, exist_ok=True)
    for ds in DSS:
        p = EMB / f"{ds}.npy"
        if not p.exists():
            np.save(p, np.asarray(embeddings.embed(build_texts(load(ds)[0], "base")[0]), np.float32))


def _umap(X, seed, epochs=200, init="random"):
    import umap
    from reqcluster.ml import reduce
    n = len(X)
    nn = min(80, max(15, n // 100), n - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return umap.UMAP(
            n_components=10, metric="cosine", n_neighbors=nn, min_dist=0.0, n_epochs=epochs,
            init=init, random_state=seed, n_jobs=1, compatibility_layout=True,
            precomputed_knn=(reduce._exact_knn(X, nn) if reduce.EXACT_KNN_MIN <= n
                             else (None, None, None)),
        ).fit_transform(X)


def _co(runs):
    co = np.zeros((len(runs[0]),) * 2)
    for lab in runs:
        co += (lab[:, None] == lab[None, :]) & (lab[:, None] >= 0)
    return co / len(runs)


def _finish(raw, X, mcs):
    from reqcluster.ml import cluster, labels as L
    raw = np.asarray(raw).copy()
    ids, cnt = np.unique(raw[raw >= 0], return_counts=True)
    raw[np.isin(raw, ids[cnt < mcs])] = -1
    return cluster.rescue(X, L.relabel_contiguous(raw))


def finals(runs, X, mcs):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from reqcluster.ml import cluster
    co = _co(runs)
    out = {"hdb": cluster.consensus(runs, mcs, 3, X)[0]}
    D = 1.0 - co
    np.fill_diagonal(D, 0.0)
    try:
        Z = linkage(squareform(D, checks=False), "average")
        fcluster(Z, 0.5, "distance")
    except ValueError:  # scipy rejects some tie-heavy linkages ("uses the same cluster more than once")
        return out
    out["eac5"] = _finish(fcluster(Z, 0.5, "distance") - 1, X, mcs)
    h = Z[:, 2]
    gaps = np.diff(h)
    t = (h[gaps.argmax()] + h[gaps.argmax() + 1]) / 2 if len(gaps) else 0.5
    out["eacL"] = _finish(fcluster(Z, t, "distance") - 1, X, mcs)
    return out


def work(job):
    ds, d = job
    from reqcluster.ml import cluster
    X = np.load(EMB / f"{ds}.npy")
    gold = load(ds)[1]
    # production dedup: cluster unique rows, broadcast back
    _, first, inv = np.unique(np.round(X, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.reshape(-1)]
    U = X[first[order]]
    mcs = cluster.auto_min_cluster_size(len(U))
    base = d * 1000

    def hdb(x):
        return cluster.hdbscan(x, mcs, 3)[0]

    if EP100:
        std = [hdb(_umap(U, base + i, epochs=200 if i == 0 else 100)) for i in range(20)]
        rows = []
        if MEDOID:
            A = np.array([[ari(a, b) for b in std] for a in std])
            outs = {"medoid20": cluster.rescue(U, std[int(A.mean(axis=1).argmax())]),
                    "ep100_r20_hdb": finals(std, U, mcs)["hdb"]}
            for v, lab in outs.items():
                full = np.asarray(lab)[inv]
                rows.append(dict(ds=ds, draw=d, v=v, ari=float(ari(gold, full)), k=int(full.max() + 1),
                                 noise=float((full == -1).mean()), labels=full.tolist()))
            return rows
        for r in (5, 10, 20):
            full = np.asarray(finals(std[:r], U, mcs)["hdb"])[inv]
            rows.append(dict(ds=ds, draw=d, v=f"ep100_r{r}_hdb", ari=float(ari(gold, full)),
                             k=int(full.max() + 1), noise=float((full == -1).mean()),
                             labels=full.tolist()))
        return rows
    std = [hdb(_umap(U, base + i)) for i in range(20)]
    ep = [hdb(_umap(U, base + i, epochs=500)) for i in range(5)]
    sp = [hdb(_umap(U, base + i, init="spectral")) for i in range(5)]
    res = {"single": std[0]}
    for r in (5, 10, 20):
        for f, lab in finals(std[:r], U, mcs).items():
            res[f"r{r}_{f}"] = lab
    res["ep500_r5_hdb"] = finals(ep, U, mcs)["hdb"]
    res["spec_r5_hdb"] = finals(sp, U, mcs)["hdb"]
    rows = []
    for v, lab in res.items():
        full = np.asarray(lab)[inv]
        rows.append(dict(ds=ds, draw=d, v=v, ari=float(ari(gold, full)),
                         k=int(full.max() + 1), noise=float((full == -1).mean()),
                         labels=full.tolist()))
    return rows


def summarize(rows):
    df = pd.DataFrame(rows)
    out = []
    for (ds, v), g in df.groupby(["ds", "v"]):
        labs = g.labels.tolist()
        agree = np.mean([ari(a, b) for a, b in itertools.combinations(labs, 2)]) if len(labs) > 1 else 1
        out.append(dict(ds=ds, v=v, mean=g.ari.mean(), sd=g.ari.std(), p10=g.ari.quantile(.1),
                        min=g.ari.min(), agree=agree, k=g.k.mean(), noise=g.noise.mean()))
    return pd.DataFrame(out)


def main():
    if "--summary" not in sys.argv:
        embed_all()
        done = {(r["ds"], r["draw"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
        jobs = [(ds, d) for d in range(DRAWS) for ds in reversed(DSS) if (ds, d) not in done]
        with Pool(int(os.environ.get("WORKERS", 10))) as pool, open(OUT, "a") as f:
            for rows in pool.imap_unordered(work, jobs):
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(rows[0]["ds"], rows[0]["draw"], flush=True)
    rows = [json.loads(line) for line in open(OUT)]
    s = summarize(rows)
    pd.set_option("display.width", 200)
    for col in ("mean", "sd", "p10", "agree"):
        print(f"\n== {col}")
        print(s.pivot(index="v", columns="ds", values=col).assign(ALL=lambda t: t.mean(axis=1))
              .round(3).to_string())


if __name__ == "__main__":
    main()
