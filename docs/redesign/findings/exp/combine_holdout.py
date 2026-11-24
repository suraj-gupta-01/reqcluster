"""Holdout check for the L_prod combine variants on 4 unseen sets. Real LLM (Ollama) for L_prod.

uv run python docs/redesign/findings/exp/combine_holdout.py  -> var/cache/gate/combine_holdout.jsonl
Rule: over all 10 sets (these 4 + combine_llm.jsonl's 6), mean >= V0 + .02 and no set < V0 - .03.
"""
import os
import time

os.environ["REQCLUSTER_LLM_PROVIDER"] = "local"
os.environ["REQCLUSTER_HOME"] = str(
    __import__("pathlib").Path(__file__).resolve().parents[4] / "var/cache/gate/holdout_home")

import json  # noqa: E402
from glob import glob  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from combine_llm import GATE, MS, ROOT, SEEDS, sup_reduce  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.llm import topics  # noqa: E402
from reqcluster.llm.gateway import get_gateway  # noqa: E402
from reqcluster.ml import cluster, pipeline  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

OUT = GATE / "combine_holdout.jsonl"
DSS = ["multidomain", "promise", "dependency_gold", "uav_fms_2k"]
VARS = ["V0", "V1", "V6_tw0.2", "V6_tw0.5"]


def load(ds):
    df = pd.read_csv(ROOT / f"data/{ds}_requirements.csv", keep_default_na=False)
    E = np.load(sorted(glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0])
    return df, build_texts(list(df.text), "base")[0], E


def make_labels(ds):
    df, texts, E = load(ds)
    path = GATE / f"holdout_L_{ds}.npy"
    gw = get_gateway()
    t0 = time.time()
    tp = topics.discover(gw, texts, seed=0)
    t1 = time.time()
    if tp is None:
        print(f"{ds}: discover failed", flush=True)
        return
    idx = topics.spread_sample(E, 200)
    lab = topics.classify(gw, [texts[i] for i in idx], tp)
    np.save(path, topics.propagate(E, idx, lab))
    print(f"{ds}: n_topics={len(tp)} discover={t1 - t0:.0f}s classify={time.time() - t1:.0f}s",
          flush=True)


def task(args):
    import warnings
    warnings.filterwarnings("ignore")
    ds, s = args
    df, texts, E = load(ds)
    gold = df.module.to_numpy()
    Lp = np.load(GATE / f"holdout_L_{ds}.npy")
    P = pipeline.run(E, texts, ClusteringParams(), seed=s).labels
    X = np.asarray(E, dtype=np.float32)
    _, first, inv = np.unique(np.round(X, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.reshape(-1)]
    U = X[first[order]]
    Lu = Lp[first[order]]
    mcs = ClusteringParams().min_cluster_size or cluster.auto_min_cluster_size(len(U))
    rows = []

    def emit(name, lab):
        lab = np.asarray(lab)
        rows.append({"ds": ds, "seed": s, "variant": name,
                     "ari": float(adjusted_rand_score(gold, lab)),
                     "noise_frac": float((lab == -1).mean())})

    emit("V0", P)
    emit("V1", Lp)
    for tw in (.2, .5):
        rs = [cluster.hdbscan(sup_reduce(U, Lu, (s + i) % 2**32, tw), mcs, MS)[0]
              for i in range(5)]
        emit(f"V6_tw{tw}", cluster.consensus(rs, mcs, MS, U)[0][inv])
    return rows


def report(rows):
    df = pd.DataFrame(rows)
    m = df.groupby(["variant", "ds"]).agg(ari=("ari", "mean"), noise=("noise_frac", "mean"))
    print("\nholdout ds x variant: ARI (noise)")
    for ds in df.ds.unique():
        print(ds, "  ".join(f"{v} {m.loc[(v, ds), 'ari']:.3f} ({m.loc[(v, ds), 'noise']:.2f})"
                            for v in VARS))
    old = pd.DataFrame([json.loads(x) for x in (GATE / "combine_llm.jsonl").open()])
    old = old[(old.labels_src == "L_prod") & (old.judge == "none") & old.variant.isin(VARS)]
    both = pd.concat([old[["ds", "variant", "ari"]], df[["ds", "variant", "ari"]]])
    piv = both.groupby(["variant", "ds"]).ari.mean().unstack()
    v0 = piv.loc["V0"]
    print(f"\ncombined {piv.shape[1]} sets: variant mean worst_dV0 (set) adopt")
    for v in VARS:
        d = piv.loc[v] - v0
        ok = piv.loc[v].mean() >= v0.mean() + .02 and d.min() >= -.03
        print(f"{v:9s} {piv.loc[v].mean():.3f} {d.min():+.3f} ({d.idxmin()}) "
              f"{'PASS' if ok and v != 'V0' else 'fail' if v != 'V0' else '-'}")


def main():
    for ds in DSS:
        if not (GATE / f"holdout_L_{ds}.npy").exists():
            make_labels(ds)
    dss = [d for d in DSS if (GATE / f"holdout_L_{d}.npy").exists()]
    rows = []
    with Pool(6) as p, OUT.open("w") as f:
        for r in p.imap_unordered(task, [(d, s) for d in dss for s in SEEDS]):
            for x in r:
                f.write(json.dumps(x) + "\n")
            f.flush()
            rows += r
    report(rows)


if __name__ == "__main__":
    main()
