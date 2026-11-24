"""Offline: combine LLM topic labels with the HDBSCAN pipeline. No LLM calls, CPU only.

uv run python docs/redesign/findings/exp/combine_llm.py  -> var/cache/gate/combine_llm.jsonl
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from glob import glob  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import linkage  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))
from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.llm import topics  # noqa: E402
from reqcluster.ml import cluster, pipeline, reduce  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

GATE = ROOT / "var/cache/gate"
OUT = GATE / "combine_llm.jsonl"
DSS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "adversarial",
       "uav_fms_stress_600"]
SEEDS = range(5)
SRCS = ["L_full", "L_prod"]
MS = 3


def _parse(raw, key):  # same as llm_topics.parse
    try:
        v = json.loads(raw)[key]
        return v if isinstance(v, list) else []
    except Exception:  # noqa: BLE001
        return []


def load_full(ds, n):
    """Rebuild llm_topics.classify's label vector from the cached raw responses."""
    tax = json.loads((GATE / f"llm_topics/{ds}_0_tax.json").read_text())["raw"]
    nt = 0
    for tag in ("tax", "tax_retry"):
        nt = len([t for t in _parse(tax.get(tag, ""), "topics") if isinstance(t, dict) and t.get("name")])
        if nt:
            break
    raw = json.loads((GATE / f"llm_topics/{ds}_0_cls.json").read_text())["raw"]
    lab = np.full(n, -1)
    for b in range(0, n, 20):
        for attempt in range(2):
            tag = f"b{b}_a{attempt}"
            if tag not in raw:
                break
            for a in _parse(raw[tag], "assignments"):
                try:
                    i, t = int(a["id"]) - 1, int(a["topic"]) - 1
                except Exception:  # noqa: BLE001
                    continue
                if b <= i < b + 20 and i < n and 0 <= t < nt:
                    lab[i] = t
            if (lab[b:b + 20] >= 0).all():
                break
    return lab


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def majority(lab, L):
    out = {}
    for c in set(lab[lab >= 0].tolist()):
        v = L[(lab == c) & (L >= 0)]
        out[c] = Counter(v.tolist()).most_common(1)[0][0] if len(v) else -1
    return out


def centroids(Xu, lab, ids):
    C = np.stack([Xu[lab == c].mean(0) for c in ids])
    return unit(C)


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def gated_merge(P, L, Xu, t):
    lab = P.copy()
    while True:
        ids = sorted(set(lab[lab >= 0].tolist()))
        if len(ids) < 2:
            return lab
        maj, C = majority(lab, L), None
        C = centroids(Xu, lab, ids)
        S = C @ C.T
        parent = {c: c for c in ids}

        changed = False
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if maj[ids[a]] >= 0 and maj[ids[a]] == maj[ids[b]] and S[a, b] >= t:
                    ra, rb = find(parent, ids[a]), find(parent, ids[b])
                    if ra != rb:
                        parent[rb] = ra
                        changed = True
        if not changed:
            return lab
        lab = np.array([find(parent, int(x)) if x >= 0 else -1 for x in lab])


def noise_fill(P, L, Xu):
    lab = P.copy()
    ids = sorted(set(P[P >= 0].tolist()))
    noise = np.flatnonzero((P == -1) & (L >= 0))
    if not ids or not len(noise):
        return lab
    maj = majority(P, L)
    best = (Xu[noise] @ centroids(Xu, P, ids).T).argmax(1)
    for r, j in zip(noise, best, strict=True):
        if maj[ids[j]] == L[r]:
            lab[r] = ids[j]
    return lab


def meet(P, L, mcs):
    lab = P.copy()
    nxt = int(P.max()) + 1 if (P >= 0).any() else 0
    for c in set(P[P >= 0].tolist()):
        inc = np.equal(P, c)
        for t in set(L[inc].tolist()):
            m = inc & np.equal(L, t)
            if m.sum() >= mcs and t >= 0 and (L[inc] != t).any():
                lab[m] = nxt
                nxt += 1
    return lab


def _members(Pl, c):
    return np.flatnonzero(Pl == c)


def cut_merge(P, Uu, J, s):
    """V7: average-linkage tree on P's centroids; merge bottom-up while sampled pairs say 'same'."""
    ids = sorted(set(P[P >= 0].tolist()))
    if len(ids) < 2:
        return P.copy(), 0
    Z = linkage(centroids(Uu, P, ids), "average", metric="cosine")
    k = len(ids)
    rows = {i: _members(P, c) for i, c in enumerate(ids)}
    node = dict(enumerate(ids))  # tree node -> representative cluster id
    parent = {c: c for c in ids}
    rng, used = np.random.default_rng(s), 0
    for step, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b)
        take = min(10, 60 - used)
        if take <= 0:
            break
        pairs = [(rng.choice(rows[a]), rng.choice(rows[b])) for _ in range(take)]
        used += take
        if np.mean([J(i, j) for i, j in pairs]) < .5:
            break
        rows[k + step] = np.concatenate([rows[a], rows[b]])
        ra, rb = find(parent, node[a]), find(parent, node[b])
        parent[rb] = ra
        node[k + step] = ra
    return np.array([find(parent, int(x)) if x >= 0 else -1 for x in P]), used


def boundary(P, probs, Uu, J, proxy):
    """V8: weak rows move to the runner-up cluster if the judge agrees with its 3 nearest members."""
    ids = sorted(set(P[P >= 0].tolist()))
    lab = P.copy()
    if len(ids) < 2:
        return lab, 0
    C = centroids(Uu, P, ids)
    thr = np.percentile(probs[P >= 0], 20)
    used = 0
    for r in np.flatnonzero((P == -1) | (probs < thr)):
        sim = C @ Uu[r]
        if P[r] >= 0:
            sim[ids.index(P[r])] = -9
        j = int(sim.argmax())
        mem = _members(P, ids[j])
        near = mem[np.argsort(-(Uu[mem] @ C[j]))[:3]]
        used += len(near)
        if sum(J(r, m) for m in near) * 2 <= len(near):
            continue
        if proxy and P[r] >= 0:
            own = _members(P, P[r])
            own = own[own != r]
            own = own[np.argsort(-(Uu[own] @ Uu[r]))[:3]]
            used += len(own)
            if len(own) and sum(J(r, m) for m in own) * 2 > len(own):
                continue
        lab[r] = ids[j]
    return lab, used


def sup_reduce(U, y, seed, tw):
    import umap
    n = len(U)
    if n < 20:
        return reduce.reduce(U, seed)[0]
    nn = min(80, max(15, n // 100), n - 1)
    knn = reduce._exact_knn(U, nn) if reduce.EXACT_KNN_MIN <= n <= reduce.EXACT_KNN_MAX \
        else (None, None, None)
    return umap.UMAP(n_components=10, metric="cosine", n_neighbors=nn, min_dist=0.0, n_epochs=200,
                     init="random", random_state=seed, n_jobs=1, compatibility_layout=True,
                     target_weight=tw, precomputed_knn=knn).fit_transform(U, y=y)


def task(args):
    import warnings
    warnings.filterwarnings("ignore")
    ds, s = args
    df = pd.read_csv(ROOT / f"data/{ds}_requirements.csv", keep_default_na=False)
    raw = list(df.text)
    gold = df.module.to_numpy()
    texts = build_texts(raw, "base")[0]
    E = np.load(sorted(glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0])
    Lf = load_full(ds, len(df))
    idx = topics.spread_sample(E, 200)
    Lp = topics.propagate(E, idx, Lf[idx])
    P = pipeline.run(E, texts, ClusteringParams(), seed=s).labels

    X = np.asarray(E, dtype=np.float32)
    _, first, inv = np.unique(np.round(X, 4), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    inv = rank[inv.reshape(-1)]
    U = X[first[order]]
    Uu = unit(U)
    mcs = ClusteringParams().min_cluster_size or cluster.auto_min_cluster_size(len(U))
    runs = [cluster.hdbscan(reduce.reduce(U, (s + i) % 2**32)[0], mcs, MS)[0] for i in range(5)]
    Pu, probs_u = cluster.consensus(runs, mcs, MS, U)
    if s == 0 and ds in DSS[:2]:
        assert (Pu[inv] == P).all(), f"consensus rebuild != pipeline on {ds}"
    sel = first[order]

    rows = []

    def emit(src, name, lab, judge="none", used=0):
        lab = np.asarray(lab)
        rows.append({"ds": ds, "seed": s, "variant": name, "labels_src": src,
                     "judge": judge, "judgements_used": used,
                     "ari": float(adjusted_rand_score(gold, lab)),
                     "k_found": int(len(set(lab[lab >= 0].tolist()))),
                     "noise_frac": float((lab == -1).mean())})

    for src, L in (("L_full", Lf), ("L_prod", Lp)):
        Lu = L[sel]
        emit(src, "V0", P)
        emit(src, "V1", L)
        for w in (1, 2, 3):
            c = cluster.consensus(runs + [Lu] * w, mcs, MS, U)[0]
            emit(src, f"V2_w{w}", c[inv])
            emit(src, f"V2_w{w}+V5", noise_fill(c, Lu, Uu)[inv])
        for t in (.5, .6, .7):
            g = gated_merge(Pu, Lu, Uu, t)
            emit(src, f"V3_t{t}", g[inv])
            emit(src, f"V3_t{t}+V5", noise_fill(g, Lu, Uu)[inv])
        emit(src, "V5", noise_fill(Pu, Lu, Uu)[inv])
        for tw in (.2, .5):
            rs = [cluster.hdbscan(sup_reduce(U, Lu, (s + i) % 2**32, tw), mcs, MS)[0]
                  for i in range(5)]
            emit(src, f"V6_tw{tw}", cluster.consensus(rs, mcs, MS, U)[0][inv])
        emit(src, "V4", meet(Pu, Lu, mcs)[inv])
        c3 = cluster.consensus(runs + [Lu] * 3, mcs, MS, U)
        for judge in ("proxy", "oracle"):
            ref = Lu if judge == "proxy" else gold[sel]

            def J(i, j, ref=ref):
                return bool(ref[i] == ref[j])
            v7, u7 = cut_merge(Pu, Uu, J, s)
            emit(src, "V7", v7[inv], judge, u7)
            v8, u8 = boundary(Pu, probs_u, Uu, J, judge == "proxy")
            emit(src, "V8", v8[inv], judge, u8)
            w8, uw = boundary(c3[0], c3[1], Uu, J, judge == "proxy")
            emit(src, "V2_w3+V8", w8[inv], judge, uw)
            b8, ub = boundary(v7, probs_u, Uu, J, judge == "proxy")
            emit(src, "V7+V8", b8[inv], judge, u7 + ub)
    return rows


def report(rows):
    df = pd.DataFrame(rows)
    df["variant"] = np.where(df.judge == "none", df.variant, df.variant + "@" + df.judge)
    m = df.groupby(["labels_src", "variant", "ds"]).ari.mean().reset_index()
    print("\nsanity (mean over seeds): V0 aero/sample/adv; V1(L_full) aero/sample/adv")
    for v, s in (("V0", "L_prod"), ("V1", "L_full")):
        q = m[(m.variant == v) & (m.labels_src == s)].set_index("ds").ari
        print(v, s, {d: round(q[d], 3) for d in ("aerospace", "sample", "adversarial")})
    print("\nvariant labels_src meanARI worstdV0 meandV1 adopt(L_prod)")
    for s in SRCS:
        piv = m[m.labels_src == s].pivot(index="variant", columns="ds", values="ari")
        v0 = m[(m.labels_src == s) & (m.variant == "V0")].set_index("ds").ari
        v1 = piv.loc["V1"]
        for v in piv.index:
            r = piv.loc[v]
            ok = ""
            if s == "L_prod" and v not in ("V0", "V1"):
                ok = "oracle" if v.endswith("@oracle") else "PASS" if (r.mean() >= v0.mean() + .02 and (r - v0).min() >= -.03
                                and r.mean() >= v1.mean() + .02) else "no"
            print(f"{v:16s} {s} {r.mean():.3f} {(r - v0).min():+.3f} {(r - v1).mean():+.3f} {ok}")
    ju = df[df.judge != "none"].groupby(["variant", "labels_src"]).judgements_used.mean()
    print("\nmean judgements_used per (ds,seed)\n" + ju.round(0).to_string())
    piv = m[m.labels_src == "L_prod"].pivot(index="variant", columns="ds", values="ari")
    print("\nds x variant, L_prod (ARI)")
    print(piv[DSS].round(3).to_string())


def main():
    jobs = [(d, s) for d in reversed(DSS) for s in SEEDS]
    rows = []
    with Pool(6) as p, OUT.open("w") as f:
        for r in p.imap_unordered(task, jobs):
            for x in r:
                f.write(json.dumps(x) + "\n")
            f.flush()
            rows += r
    report(rows)


if __name__ == "__main__":
    main()
