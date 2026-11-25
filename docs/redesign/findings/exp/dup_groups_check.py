"""Accuracy gate for cluster.duplicate_groups: ARI with/without the post-pass, 2 models x 10 sets x 3 seeds."""
import os

for k in ("OMP", "MKL", "OPENBLAS", "NUMBA"):
    os.environ[f"{k}_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

from reqcluster.domain import ClusteringParams
from reqcluster.ml import cluster, pipeline

SETS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
        "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]
orig = cluster.duplicate_groups


def job(a):
    m, ds, s = a
    E = np.load(sorted(glob.glob(f"var/cache/gate/emb_{m}_prod_{ds}_*.npy"))[0])
    df = pd.read_csv(f"data/{ds}_requirements.csv", keep_default_na=False)
    texts, gold = df["text"].tolist(), df["module"].tolist()
    res = []
    for fn in (lambda U, l, c, mcs: l.copy(), orig):
        cluster.duplicate_groups = fn
        res.append(np.asarray(pipeline.run(E, texts, ClusteringParams(), seed=s).labels))
    return m, ds, ari(gold, res[0]), ari(gold, res[1]), int((res[0] != res[1]).sum())


if __name__ == "__main__":
    with Pool(8) as p:
        rows = p.map(job, [(m, d, s) for m in ("minilm", "gte") for d in SETS for s in range(3)], chunksize=1)
    df = pd.DataFrame(rows, columns=["model", "set", "old", "new", "changed"])
    g = df.groupby(["model", "set"], sort=False).agg(old=("old", "mean"), new=("new", "mean"), changed=("changed", "mean"))
    g["d"] = g.new - g.old
    print(g.round(3).to_string())
    print("mean old/new", df.old.mean().round(4), df.new.mean().round(4), "min delta", g.d.min().round(4))
