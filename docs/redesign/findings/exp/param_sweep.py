"""One-factor-at-a-time UMAP/HDBSCAN sweep of the pure pipeline over all labelled sets, CPU only.

Re-implements pipeline.run's clustering path with parameters (asserted identical to pipeline.run at
defaults). Adopt a config only if overall mean ARI >= +.01 AND no set drops > .03, for BOTH models.
Run: uv run python docs/redesign/findings/exp/param_sweep.py
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import glob  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import HDBSCAN  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.ml import cluster, labels as L, pipeline, reduce  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / "var" / "cache" / "gate"
OUT = CACHE / "param_sweep.jsonl"
DS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
      "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]
SEEDS = (0, 1, 2)
D = dict(nn=None, nc=10, mcs="auto", ms=3, sel="eom", eps=0.0)
CFGS = {
    "default": {},
    "nn5": dict(nn=5), "nn30": dict(nn=30), "nc5": dict(nc=5), "nc20": dict(nc=20),
    "mcs_n100": dict(mcs="n100"), "mcs_n30": dict(mcs="n30"),
    "ms1": dict(ms=1), "ms5": dict(ms=5), "leaf": dict(sel="leaf"), "eps0.1": dict(eps=0.1),
}
CFGS = {k: {**D, **v} for k, v in CFGS.items()}
UKEY = ("nn", "nc")


def load(model, ds):
    f = glob.glob(str(CACHE / f"emb_{model}_prod_{ds}_*.npy"))
    assert len(f) == 1, (model, ds, f)
    df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
    return np.load(f[0]).astype(np.float32), df["module"].astype(str).tolist(), df


def umap10(X, seed, nn_over, nc):
    n = len(X)
    if n < 20 or (nn_over is None and nc == 10):
        return reduce.reduce(X, seed)[0]
    import umap
    nn = min(80, max(15, n // 100), n - 1) if nn_over is None else min(nn_over, n - 1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"precomputed_knn\[2\]", category=UserWarning)
        return umap.UMAP(
            n_components=nc, metric="cosine", n_neighbors=nn, min_dist=0.0, n_epochs=200,
            init="random", random_state=seed, n_jobs=1, compatibility_layout=True,
            precomputed_knn=(reduce._exact_knn(X, nn) if reduce.EXACT_KNN_MIN <= n <= reduce.EXACT_KNN_MAX
                             else (None, None, None)),
        ).fit_transform(X).astype(np.float32)


def hdb(x, mcs, c, metric="euclidean"):
    n = len(x)
    if n < 5 or mcs > n:
        return np.full(n, -1, np.int64)
    ms = min(max(1, c["ms"]), max(1, n - 1))
    raw = HDBSCAN(min_cluster_size=max(2, mcs), min_samples=ms, cluster_selection_method=c["sel"],
                  cluster_selection_epsilon=c["eps"], metric=metric, copy=True
                  ).fit_predict(np.asarray(x, np.float64))
    return L.relabel_contiguous(raw)


def run_cfg(U, x10s, c):
    n = len(U)
    mcs = {"auto": cluster.auto_min_cluster_size(n), "n100": max(3, n // 100),
           "n30": max(8, n // 30)}[c["mcs"]]
    runs = [hdb(x10s[0], mcs, c)]
    if not (pipeline.CONSENSUS_MIN <= n <= pipeline.CONSENSUS_MAX):
        return runs[0]
    runs += [hdb(x, mcs, c) for x in x10s[1:]]
    co = sum((r[:, None] == r[None, :]) & (r[:, None] >= 0) for r in runs) / len(runs)
    return cluster.rescue(U, hdb(1.0 - co, mcs, c, "precomputed"))


def unique(X):
    _, first, inv = np.unique(np.round(X, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return X[first[order]], rank[inv.reshape(-1)]


def job(a):
    model, ds, seed, ukey = a
    X, gold, _ = load(model, ds)
    U, inv = unique(X)
    k = pipeline.CONSENSUS_RUNS if pipeline.CONSENSUS_MIN <= len(U) <= pipeline.CONSENSUS_MAX else 1
    cfgs = {n: c for n, c in CFGS.items() if (c["nn"], c["nc"]) == ukey}
    if ukey == (None, 10):
        pass
    elif not cfgs:
        return []
    x10s = [umap10(U, (seed + i) % 2**32, *ukey) for i in range(k)]
    recs = []
    for name, c in cfgs.items():
        lab = run_cfg(U, x10s, c)[inv]
        recs.append(dict(model=model, cfg=name, ds=ds, seed=seed,
                         ari=float(adjusted_rand_score(gold, lab)), noise=float((lab == -1).mean())))
    return recs


def sweep(model, names, f):
    ukeys = {(CFGS[n]["nn"], CFGS[n]["nc"]) for n in names}
    old = [json.loads(ln) for ln in OUT.read_text().splitlines()] if OUT.exists() else []
    recs = [x for x in old if x["model"] == model and x["cfg"] in names]
    have = {(x["cfg"], x["ds"], x["seed"]) for x in recs}  # resume: skip finished jobs

    def todo(ds, s, u):
        return any((n, ds, s) not in have for n in names if (CFGS[n]["nn"], CFGS[n]["nc"]) == u)
    jobs = [(model, ds, s, u) for ds in reversed(DS) for s in SEEDS for u in ukeys if todo(ds, s, u)]
    with Pool(6) as p:
        for r in p.imap_unordered(job, jobs):
            for x in r:
                if x["cfg"] in names and (x["cfg"], x["ds"], x["seed"]) not in have:
                    f.write(json.dumps(x) + "\n")
                    recs.append(x)
            f.flush()
    return pd.DataFrame(recs)


def report(df, model):
    t = df.groupby(["cfg", "ds"]).ari.mean().unstack()[DS]
    t["overall"] = t.mean(axis=1)
    t["worst_drop"] = (t[DS] - t.loc["default", DS]).min(axis=1)
    t["noise"] = df.groupby("cfg").noise.mean()
    print(f"\n== {model} mean ARI ==")
    print(t.round(3).to_string())
    return t


def check_default():
    for ds in ("bit_control", "aerospace"):
        X, gold, df = load("minilm", ds)
        texts = df["text"].astype(str).tolist() if "text" in df else df.iloc[:, 1].astype(str).tolist()
        ref = pipeline.run(X, texts, ClusteringParams(), seed=0).labels
        mine = job(("minilm", ds, 0, (None, 10)))
        U, inv = unique(X)
        x10s = [umap10(U, i, None, 10) for i in range(5)]
        assert np.array_equal(run_cfg(U, x10s, CFGS["default"])[inv], np.asarray(ref)), ds
        assert mine
    print("default reproduces pipeline.run labels")


def main():
    check_default()
    with OUT.open("a") as f:
        t = report(sweep("minilm", list(CFGS), f), "minilm")
        top = t.drop("default").sort_values("overall", ascending=False).index[:3].tolist()
        tg = report(sweep("gte", ["default", *top], f), "gte")
    print("\nadoption (>=+.01 overall, worst drop >= -.03, both models):")
    for n in top:
        ok = [(x.loc[n, "overall"] - x.loc["default", "overall"] >= .01 and x.loc[n, "worst_drop"] >= -.03)
              for x in (t, tg)]
        print(n, "minilm", ok[0], "gte", ok[1], "QUALIFIES" if all(ok) else "no")


if __name__ == "__main__":
    main()
