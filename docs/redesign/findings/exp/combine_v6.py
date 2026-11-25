"""V6 (LLM-guided UMAP) re-measured against the 20-run consensus, with the safeguard. Offline.

Uses cached LLM labels (combine_llm.load_full, production propagate), MiniLM prod embeddings.
Each guided variant mirrors production consensus: run 0 at 200 epochs, runs 1..19 at
CONSENSUS_EPOCHS on one shared kNN graph; UMAP fit with y = LLM labels, target_weight tw.
  V0        production pipeline (no LLM)
  V1        LLM labels alone (L_prod)
  V6        guided, all labels
  V6k       guided, all labels; skip guidance when ARI(L, V0) < SKIP
  V6s       guided, safeguard: keep a label only where >= half of its 10 cosine neighbours share
            it (else y=-1); skip guidance entirely when ARI(L, V0) < SKIP
Robustness: the same with labels permuted at random (`rnd`): guidance must not hurt.

  uv run python docs/redesign/findings/exp/combine_v6.py   -> var/cache/gate/combine_v6.jsonl
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from glob import glob  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score as ari  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).parent))
from combine_llm import DSS, GATE, load_full  # noqa: E402
from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.llm import topics  # noqa: E402
from reqcluster.ml import cluster, pipeline, reduce  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

HOLDOUT = "--holdout" in sys.argv  # 4 unseen sets, labels from combine_holdout.make_labels (real LLM)
HDSS = ["multidomain", "promise", "dependency_gold", "uav_fms_2k"]
OUT = GATE / ("combine_v6_holdout.jsonl" if HOLDOUT else "combine_v6.jsonl")
SEEDS = range(5)
TWS = (0.2, 0.5)
SKIP = 0.1
MS = 3


def guided(U, y, seed, tw, g):
    import umap
    n = len(U)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [umap.UMAP(n_components=10, metric="cosine", n_neighbors=reduce._nn(n), min_dist=0.0,
                          n_epochs=200 if i == 0 else pipeline.CONSENSUS_EPOCHS, init="random",
                          random_state=(seed + i) % 2**32, n_jobs=1, compatibility_layout=True,
                          target_weight=tw, precomputed_knn=g).fit_transform(U, y=y)
                for i in range(pipeline.CONSENSUS_RUNS)]


def safeguard(Uu, L, k=10):
    S = Uu @ Uu.T
    np.fill_diagonal(S, -np.inf)
    nb = np.argsort(-S, axis=1)[:, :k]
    keep = (L[nb] == L[:, None]).mean(axis=1) >= 0.5
    return np.where(keep & (L >= 0), L, -1)


def task(args):
    ds, s = args
    df = pd.read_csv(ROOT / f"data/{ds}_requirements.csv", keep_default_na=False)
    gold = df.module.to_numpy()
    texts = build_texts(list(df.text), "base")[0]
    E = np.load(sorted(glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0]).astype(np.float32)
    if HOLDOUT:
        Lp = np.load(GATE / f"holdout_L_{ds}.npy")
    else:
        Lf = load_full(ds, len(df))
        idx = topics.spread_sample(E, 200)
        Lp = topics.propagate(E, idx, Lf[idx])
    P = pipeline.run(E, texts, ClusteringParams(), seed=s).labels

    _, first, inv = np.unique(np.round(E, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.reshape(-1)]
    sel = first[order]
    U = E[sel]
    Uu = U / np.linalg.norm(U, axis=1, keepdims=True)
    mcs = cluster.auto_min_cluster_size(len(U))
    g = reduce.knn(U)
    rows = []

    def emit(name, lab, **kw):
        lab = np.asarray(lab)
        rows.append(dict(ds=ds, seed=s, v=name, ari=float(ari(gold, lab)),
                         k=int(len(set(lab[lab >= 0].tolist()))), noise=float((lab < 0).mean()), **kw))

    emit("V0", P)
    emit("V1", Lp)
    for src, L in (("llm", Lp), ("rnd", np.random.default_rng(s).permutation(Lp))):
        Lu = L[sel]
        agree = float(ari(L, P))
        ys = safeguard(Uu, Lu)
        for tw in TWS:
            for name, y in (("V6", Lu), ("V6k", Lu), ("V6s", ys)):
                if name in ("V6k", "V6s") and agree < SKIP:
                    lab = P
                else:
                    runs = [cluster.hdbscan(x, mcs, MS)[0] for x in guided(U, y, s, tw, g)]
                    lab = cluster.consensus(runs, mcs, MS, U)[0][inv]
                emit(f"{name}_tw{tw}", lab, src=src, agree=agree, kept=float((ys >= 0).mean()))
    return rows


def main():
    if "--combined" in sys.argv:
        return combined()
    if "--report" not in sys.argv:
        jobs = [(ds, s) for ds in (HDSS if HOLDOUT else DSS) for s in SEEDS]
        with Pool(int(os.environ.get("WORKERS", 10))) as p:
            rows = [r for rs in p.map(task, jobs, chunksize=1) for r in rs]
        OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    df = pd.DataFrame([json.loads(x) for x in open(OUT)])
    df["src"] = df["src"].fillna("-")
    t = df.pivot_table(index=["src", "v"], columns="ds", values="ari", aggfunc="mean")
    t["ALL"] = t.mean(axis=1)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string())
    print(df.groupby(["src"]).agg(agree=("agree", "mean"), kept=("kept", "mean")).round(3))


def combined():
    """Adoption rule over all 10 sets: mean >= V0 + .02 and no set below V0 - .03."""
    rows = [json.loads(x) for f in ("combine_v6.jsonl", "combine_v6_holdout.jsonl") for x in open(GATE / f)]
    df = pd.DataFrame(rows)
    df = df[df.get("src", pd.Series("-", index=df.index)).fillna("-").isin(["-", "llm"])]
    piv = df.groupby(["v", "ds"]).ari.mean().unstack()
    v0 = piv.loc["V0"]
    for v in piv.index:
        d = piv.loc[v] - v0
        ok = piv.loc[v].mean() >= v0.mean() + .02 and d.min() >= -.03
        print(f"{v:10s} mean {piv.loc[v].mean():.3f} worst {d.min():+.3f} ({d.idxmin()}) "
              f"{'ADOPT' if ok and v != 'V0' else ''}")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
