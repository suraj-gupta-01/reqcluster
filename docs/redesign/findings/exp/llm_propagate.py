"""Can an embedding classifier propagate LLM labels from a sample of m rows? Cached LLM output only."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob
import json
import random
from collections import defaultdict

import numpy as np
from ceiling_features import CACHE, ari, l2, load
from llm_topics import DIR, parse
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

DSS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "adversarial", "uav_fms_stress_600"]
OUT = CACHE / "llm_propagate.jsonl"


def full_labels(ds, S, n):
    """Mirror of llm_topics.classify, reading the cache only (no LLM)."""
    raw = json.loads((DIR / f"{ds}_{S}_cls.json").read_text())["raw"]
    tax = json.loads((DIR / f"{ds}_{S}_tax.json").read_text())["raw"]
    k = 0
    for tag in ("tax", "tax_retry"):
        k = len([t for t in parse(tax.get(tag, ""), "topics") if isinstance(t, dict) and t.get("name")])
        if k:
            break
    lab = np.full(n, -1)
    for b in range(0, n, 20):
        for a_ in range(2):
            for a in parse(raw.get(f"b{b}_a{a_}", ""), "assignments"):
                try:
                    i, t = int(a["id"]) - 1, int(a["topic"]) - 1
                except Exception:  # noqa: BLE001
                    continue
                if b <= i < b + 20 and i < n and 0 <= t < k:
                    lab[i] = t
            if (lab[b:b + 20] >= 0).all():
                break
    return lab


def emb(feat, ds):
    g = sorted(glob.glob(str(CACHE / f"emb_{feat}_prod_{ds}_*.npy")))
    return l2(np.load(g[0] if g else CACHE / f"emb_{feat}_{ds}.npy").astype(np.float32))


def spread(E, m):
    sel, d = [0], 1 - E @ E[0]
    while len(sel) < m:
        i = int(d.argmax())
        sel.append(i)
        d = np.minimum(d, 1 - E @ E[i])
    return np.array(sel)


def clfs():
    return {"lr": LogisticRegression(C=10, max_iter=2000),
            "knn": KNeighborsClassifier(5, metric="cosine", weights="distance")}


def fit_pred(name, E, lab, idx, target):
    ok = idx[lab[idx] >= 0]
    if len(set(lab[ok])) < 2:  # one class: nothing to learn, constant prediction
        return np.full(len(target), lab[ok][0] if len(ok) else -1)
    c = clfs()[name]
    if name == "knn":
        c.set_params(n_neighbors=min(5, len(ok)))
    return c.fit(E[ok], lab[ok]).predict(E[target])


def main():
    rows = []
    for ds in DSS:
        y = load(ds)[1]
        for S in (0, 1, 2):
            if not (DIR / f"{ds}_{S}_cls.json").exists():
                continue
            full = full_labels(ds, S, len(y))
            fa = ari(y, full)
            for feat in ("minilm", "gte"):
                E = emb(feat, ds)
                if len(E) != len(y):
                    print("skip n mismatch", ds, feat, len(E), len(y))
                    continue
                n = len(y)
                miss = np.where(full < 0)[0]
                for cn in clfs():
                    p = full.copy()
                    if len(miss):
                        p[miss] = fit_pred(cn, E, full, np.arange(n), miss)
                    rows.append({"ds": ds, "S": S, "m": 0, "sampler": "fill", "clf": cn, "feat": feat,
                                 "ari": ari(y, p), "full": fa, "agree": None, "unassigned": len(miss) / n})
                for m in (50, 100, 200):
                    if m >= n:
                        continue
                    for sn in ("random", "spread"):
                        s = np.array(sorted(random.Random(S).sample(range(n), m))) if sn == "random" else spread(E, m)
                        rest = np.setdiff1d(np.arange(n), s)
                        for cn in clfs():
                            p = full.copy()
                            p[rest] = fit_pred(cn, E, full, s, rest)
                            rows.append({"ds": ds, "S": S, "m": m, "sampler": sn, "clf": cn, "feat": feat,
                                         "ari": ari(y, p), "full": fa,
                                         "agree": float((p[rest] == full[rest]).mean()), "unassigned": None})
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    g = defaultdict(list)
    for r in rows:
        g[(r["m"], r["sampler"], r["clf"], r["feat"])].append(r)
    fullds = defaultdict(list)
    for r in rows:
        if r["sampler"] == "fill" and r["feat"] == "minilm" and r["clf"] == "lr":
            fullds[r["ds"]].append(r["full"])
    print("full ARI per ds:", {d: round(float(np.mean(v)), 3) for d, v in fullds.items()})
    print("\nds x config mean ARI (S-mean)")
    for k, v in sorted(g.items()):
        per = defaultdict(list)
        for r in v:
            per[r["ds"]].append(r["ari"])
        print(k, " ".join(f"{d[:5]}={np.mean(a):.3f}" for d, a in per.items()))
    print("\noverall (ARI, full, loss, agree)")
    best = None
    for k, v in sorted(g.items()):
        a, f = np.mean([r["ari"] for r in v]), np.mean([r["full"] for r in v])
        ag = [r["agree"] for r in v if r["agree"] is not None]
        print(k, f"{a:.3f} {f:.3f} {f - a:+.3f}", f"agree={np.mean(ag):.3f}" if ag else "")
        if k[0] and (best is None or a > best[1]):
            best = (k, a, f)
    print("BEST", best[0], f"ari={best[1]:.3f} full={best[2]:.3f} loss={best[2] - best[1]:+.3f}")


if __name__ == "__main__":
    main()
