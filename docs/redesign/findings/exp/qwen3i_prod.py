"""qwen3i through the production path (build_texts base + pipeline.run), CPU. Compare to prod_check.jsonl."""
import hashlib
import json
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.ml import pipeline  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

ROOT = __import__("pathlib").Path(__file__).resolve().parents[4]
CACHE = ROOT / "var" / "cache" / "gate"
DS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
      "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]
PROMPT = "Instruct: Identify the subsystem or functional area this system requirement belongs to\nQuery: "
_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu")
    return _model


def embed(texts):
    return np.asarray(model().encode(texts, prompt=PROMPT, normalize_embeddings=True,
                                     batch_size=32), dtype=np.float32)


def main():
    base = {}
    for line in (CACHE / "prod_check.jsonl").read_text().splitlines():
        r = json.loads(line)
        base[(r["ds"], r["model"])] = r
    res = {}
    for ds in DS:
        df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
        raw = df["text"].astype(str).tolist() if "text" in df else df.iloc[:, 1].astype(str).tolist()
        gold = df["module"].astype(str).tolist()
        texts = build_texts(raw, "base")[0]
        old = CACHE / f"emb_qwen3i_{ds}.npy"
        h = hashlib.sha1("\n".join(texts).encode()).hexdigest()[:10]
        f = CACHE / f"emb_qwen3i_prod_{ds}_{h}.npy"
        if f.exists():
            E = np.load(f)
        elif texts == raw and old.exists() and np.load(old).shape[0] == len(raw):
            E = np.load(old)
        else:
            E = embed(texts)
            np.save(f, E)
        a, n = [], []
        for s in (0, 1, 2):
            lab = np.asarray(pipeline.run(E, raw, ClusteringParams(), seed=s).labels)
            a.append(adjusted_rand_score(gold, lab))
            n.append(float((lab < 0).mean()))
        res[ds] = (float(np.mean(a)), float(np.mean(n)))
        print(ds, res[ds], flush=True)
    print(f"{'ds':24s} {'minilm':>12s} {'gte':>12s} {'qwen3i':>12s}  (ARI/noise)")
    wins = 0
    for ds in DS:
        m, g = base[(ds, "minilm")], base[(ds, "gte")]
        q = res[ds]
        wins += q[0] > max(m["ari"], g["ari"])
        print(f"{ds:24s} {m['ari']:.3f}/{m['noise']:.3f} {g['ari']:.3f}/{g['noise']:.3f} "
              f"{q[0]:.3f}/{q[1]:.3f}")
    print("mean", *(f"{np.mean(x):.3f}" for x in (
        [base[(d, 'minilm')]['ari'] for d in DS], [base[(d, 'gte')]['ari'] for d in DS],
        [res[d][0] for d in DS])))
    print("qwen3i beats best(minilm,gte) on", wins, "of", len(DS))
    sample = raw[:64]
    t0 = time.time()
    embed(sample)
    print(f"qwen3i speed: {len(sample) / (time.time() - t0):.1f} texts/s (CPU, 64 texts)")


if __name__ == "__main__":
    main()
