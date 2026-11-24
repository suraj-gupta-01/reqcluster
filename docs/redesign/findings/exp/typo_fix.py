"""Corpus-only typo correction before build_texts; compare prod ARI before/after (CPU)."""
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.embeddings import SbertEmbedder  # noqa: E402
from reqcluster.ml import pipeline  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / "var" / "cache" / "gate"
DS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
      "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]
MODELS = {"minilm": "all-MiniLM-L6-v2", "gte": "Alibaba-NLP/gte-modernbert-base"}
WORD = re.compile(r"[A-Za-z]+")


def osa(a, b):
    """Optimal string alignment (restricted Damerau-Levenshtein) distance."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


assert osa("message", "messaage") == 1
assert osa("thermal", "thermmal") == 1
assert osa("form", "from") == 1 and osa("abc", "xyz") == 3


def fix_corpus(raw):
    cnt = Counter(w.lower() for t in raw for w in WORD.findall(t))
    common = [w for w, c in cnt.items() if c >= 3]
    mapping = {}
    for w, c in cnt.items():
        if c != 1 or len(w) < 5:
            continue
        lim = 2 if len(w) >= 9 else 1
        cand = [v for v in common if abs(len(v) - len(w)) <= lim and osa(w, v) <= lim]
        if len(cand) == 1:
            mapping[w] = cand[0]

    def sub(m):
        w = m.group(0)
        v = mapping.get(w.lower())
        if v is None:
            return w
        return v.upper() if w.isupper() else v.capitalize() if w[0].isupper() else v

    fixed, reps = [], []
    for t in raw:
        n = WORD.sub(sub, t)
        fixed.append(n)
    reps = list(mapping.items())
    return fixed, reps


def score(E, raw, gold):
    a, n = [], []
    for s in (0, 1, 2):
        lab = np.asarray(pipeline.run(E, raw, ClusteringParams(), seed=s).labels)
        a.append(adjusted_rand_score(gold, lab))
        n.append(float((lab < 0).mean()))
    return float(np.mean(a))


def main():
    base = {}
    for line in (CACHE / "prod_check.jsonl").read_text().splitlines():
        r = json.loads(line)
        base[(r["ds"], r["model"])] = r["ari"]
    embs = {}
    print(f"{'ds':24s} {'reps':>5s} {'minilm b/a':>13s} {'gte b/a':>13s}")
    for ds in DS:
        df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
        raw = df["text"].astype(str).tolist() if "text" in df else df.iloc[:, 1].astype(str).tolist()
        gold = df["module"].astype(str).tolist()
        fixed, reps = fix_corpus(raw)
        nrep = sum(a != b for a, b in zip(raw, fixed, strict=True))
        if ds == "adversarial":
            print("examples:", reps[:5], flush=True)
        out = []
        for m, name in MODELS.items():
            before = base[(ds, m)]
            if fixed == raw:
                out.append(f"{before:.3f}/{before:.3f}")
                continue
            texts = build_texts(fixed, "base")[0]
            h = hashlib.sha1("\n".join(texts).encode()).hexdigest()[:10]
            f = CACHE / f"emb_{m}_typo_{ds}_{h}.npy"
            if f.exists():
                E = np.load(f)
            else:
                embs[m] = embs.get(m) or SbertEmbedder(name, "main", "cpu")
                E = np.asarray(embs[m].encode(texts, 32), dtype=np.float32)
                np.save(f, E)
            out.append(f"{before:.3f}/{score(E, fixed, gold):.3f}")
        print(f"{ds:24s} {len(reps):>3d}w/{nrep:>4d}r {out[0]:>13s} {out[1]:>13s}", flush=True)


if __name__ == "__main__":
    main()
