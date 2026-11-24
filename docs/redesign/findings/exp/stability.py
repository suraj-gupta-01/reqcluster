# ruff: noqa: E402  (thread env vars must be set before numpy import)
"""Reproducibility of pipeline.run under 1e-7 embedding noise, with rounding / more consensus runs.

Output: var/cache/gate/stability.jsonl (one row per ds, variant, trial) + summary table on stdout.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import glob
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "var" / "cache" / "gate"
DSS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "adversarial", "multidomain"]
# variant -> (round embeddings, consensus runs)
VARIANTS = {"A": (False, 5), "B": (True, 5), "C": (False, 10), "D": (True, 10), "E": (False, 20)}
TRIALS = 10


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def embeddings(ds, t, rnd):
    E = np.load(sorted(glob.glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0]).astype(np.float32)
    if t:
        E = _unit(E + np.random.default_rng(t).normal(0, 1e-7, E.shape)).astype(np.float32)
    return _unit(np.round(E, 4)).astype(np.float32) if rnd else E


def work(job):
    ds, v, t = job
    from reqcluster.domain import ClusteringParams
    from reqcluster.ml import pipeline
    rnd, runs = VARIANTS[v]
    pipeline.CONSENSUS_RUNS = runs
    df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
    texts, gold = df.text.astype(str).tolist(), df.module.astype(str).values
    E = embeddings(ds, t, rnd)
    t0 = time.perf_counter()
    lab = pipeline.run(E, texts, ClusteringParams(), seed=0).labels
    sec = time.perf_counter() - t0
    same = bool(np.array_equal(E, embeddings(ds, 0, rnd)))
    return dict(ds=ds, v=v, t=t, ari=float(ari(gold, lab)), k=int(len(set(lab)) - (-1 in lab)),
                sec=sec, same_as_t0=same, labels=lab.tolist())


def go(pool, vs):
    jobs = [(d, v, t) for d in DSS for v in vs for t in range(TRIALS)
            if not (v in "CDE" and len(pd.read_csv(ROOT / "data" / f"{d}_requirements.csv")) > 2000)]
    return pool.map(work, jobs, chunksize=1)


def summarize(rows):
    out = {}
    for (ds, v), g in itertools.groupby(sorted(rows, key=lambda r: (r["ds"], r["v"], r["t"])),
                                        key=lambda r: (r["ds"], r["v"])):
        g = list(g)
        a = np.array([r["ari"] for r in g])
        agree = np.mean([ari(x["labels"], y["labels"]) for x, y in itertools.combinations(g, 2)])
        out[ds, v] = dict(mean=a.mean(), sd=a.std(), min=a.min(), max=a.max(), agree=agree,
                          sec=np.mean([r["sec"] for r in g]), ident=np.mean([r["same_as_t0"] for r in g]))
    return out


def main():
    with Pool(6) as pool:
        rows = go(pool, "ABCD")
        s = summarize(rows)
        c_helps = np.mean([s[d, "C"]["agree"] - s[d, "A"]["agree"] for d in DSS if (d, "C") in s]) > 0
        if c_helps:
            rows += go(pool, "E")
    GATE.mkdir(parents=True, exist_ok=True)
    with open(GATE / "stability.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = summarize(rows)
    vs = [v for v in VARIANTS if any(k[1] == v for k in s)]
    print("ds | variant: mean/sd/agree/sec/bitident")
    for d in DSS:
        print(d, *[f"{v}:{s[d, v]['mean']:.3f}/{s[d, v]['sd']:.3f}/{s[d, v]['agree']:.3f}/"
                   f"{s[d, v]['sec']:.1f}/{s[d, v]['ident']:.1f}" for v in vs if (d, v) in s])
    for v in vs:
        m = [x for k, x in s.items() if k[1] == v]
        print("overall", v, f"n_ds={len(m)} mean={np.mean([x['mean'] for x in m]):.3f} "
              f"sd={np.mean([x['sd'] for x in m]):.3f} agree={np.mean([x['agree'] for x in m]):.3f} "
              f"bitident={np.mean([x['ident'] for x in m]):.2f}")


if __name__ == "__main__":
    main()
