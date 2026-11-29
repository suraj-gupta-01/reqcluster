"""Automatic LLM-topic variants vs gold (gold only used for scoring).

Orchestrate: uv run python docs/redesign/findings/exp/llm_variants.py
One job:     ... llm_variants.py job <ds> <variant> <r>   (prints one JSON line)
Report:      ... llm_variants.py report
Each job runs in a subprocess with a 20 min timeout; rows append to var/cache/gate/llm_variants.jsonl.
"""
import glob
import json
import re
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "var" / "cache" / "gate"
OUT = GATE / "llm_variants.jsonl"
DATASETS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "adversarial",
            "multidomain"]
VARIANTS = ["base", "khint", "consol", "q2b", "nocap"]
RUNS = [0]  # gateway is temperature 0 and its cache key ignores seed: r=1 == r=0
TIMEOUT = 20 * 60
OLLAMA = "http://127.0.0.1:11434"


def _env(model, seed):
    os.environ["REQCLUSTER_LLM_PROVIDER"] = "local"
    # seed is not in the gateway cache key: one cache dir per seed so runs are distinct
    os.environ["REQCLUSTER_HOME"] = str(GATE / "llm_variants_home" / f"s{seed}")
    os.environ["REQCLUSTER_LOCAL_LLM_MODEL"] = model
    os.environ["REQCLUSTER_SEED"] = str(seed)
    from reqcluster.config import get_settings
    from reqcluster.llm.gateway import get_gateway, reset_gateway
    get_settings.cache_clear()
    reset_gateway()
    return get_gateway()


CONSOL_SYSTEM = (
    "You receive several numbered candidate topic lists, each proposed for the same set of system "
    "requirements. Merge these candidate topic lists into one final list of non-overlapping topics "
    "that best partition the requirements; keep topics proposed by several lists, drop or merge "
    "rare or overlapping ones. Reply with JSON only: "
    '{"topics":[{"name": "...", "description": "one sentence"}]}')


def _discover(tm, gw, texts, system, seed, idx=None):
    from reqcluster.llm.prompts import Prompt
    if idx is None:
        idx = list(range(len(texts)))
        if len(idx) > 200:
            idx = sorted(random.Random(seed).sample(idx, 200))
    p = Prompt("topics_taxonomy", "1", system,
               {"requirements": [f"{j + 1}. {texts[i]}" for j, i in enumerate(idx)]},
               output_model=tm.Taxonomy)
    return _dedupe(tm, gw.complete(p, lambda: tm.Taxonomy.model_construct(topics=[]), None))


def _dedupe(tm, res):
    if res.source == "fallback":
        return None
    seen, out = set(), []
    for t in res.output.topics:
        k = t.name.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out if len(out) >= 2 else None


def _fps(X, m, start):
    """Farthest-point sample of m rows from a given start row."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    picked = [start]
    d = ((Xn - Xn[start]) ** 2).sum(1)
    for _ in range(m - 1):
        i = int(d.argmax())
        picked.append(i)
        d = np.minimum(d, ((Xn - Xn[i]) ** 2).sum(1))
    return picked


def _consolidate(tm, gw, lists):
    from reqcluster.llm.prompts import Prompt
    data = [f"List {i + 1}: " + "; ".join(f"{j + 1}. {t.name}: {t.description}"
                                          for j, t in enumerate(ls))
            for i, ls in enumerate(lists)]
    p = Prompt("topics_consolidate", "1", CONSOL_SYSTEM, {"lists": data}, output_model=tm.Taxonomy)
    return _dedupe(tm, gw.complete(p, lambda: tm.Taxonomy.model_construct(topics=[]), None))


def job(ds, variant, r):
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    from reqcluster.domain import ClusteringParams
    from reqcluster.llm import topics as tm
    from reqcluster.ml import pipeline

    model = "qwen3.5:2b" if variant == "q2b" else "qwen3.5:4b"
    warns = []

    class H(logging.Handler):
        def emit(self, rec):
            warns.append(rec.getMessage())
    h = H(level=logging.WARNING)
    logging.getLogger().addHandler(h)

    df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
    texts, gold = df["text"].tolist(), df["module"].to_numpy()
    E = np.load(sorted(glob.glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0])
    params = ClusteringParams()
    ref = None
    if variant == "base" and r == 0:
        ref = adjusted_rand_score(gold, pipeline.run(E, texts, params, seed=0, threads=4).labels)

    def hook(labels, _x10):
        gw = _env(model, r)
        if variant == "consol":
            lists = []
            for i in range(3):  # runs differ by input (sample start + order), not seed
                idx = _fps(E, 200, i * 7 % len(texts)) if len(texts) > 200 else list(range(len(texts)))
                random.Random(i).shuffle(idx)
                lists.append(_discover(tm, gw, texts, tm.TAXONOMY_SYSTEM, r, idx))
            lists = [x for x in lists if x]
            topics = (_consolidate(tm, gw, lists) if lists else None)
        elif variant == "khint":
            k = max(4, len({int(x) for x in labels if x >= 0}))
            hinted = re.sub(r"\b4 to \d+\b", f"about {k}", tm.TAXONOMY_SYSTEM, count=1)
            assert hinted != tm.TAXONOMY_SYSTEM  # the hint must replace the range, not vanish
            topics = _discover(tm, gw, texts, hinted, r)
        elif variant == "nocap":
            topics = _discover(tm, gw, texts, tm.TAXONOMY_SYSTEM.replace(
                "Identify 4 to 20 non-overlapping", "Identify as many non-overlapping"), r)
        else:
            topics = _discover(tm, gw, texts, tm.TAXONOMY_SYSTEM, r)
        if topics is None:
            warns.append("topics unavailable: hdbscan fallback")
            return None
        idx = tm.spread_sample(E, 200)
        lab_s = tm.classify(gw, [texts[i] for i in idx], topics)
        if not (lab_s >= 0).any():
            warns.append("classification failed: hdbscan fallback")
            return None
        lab = tm.propagate(E, idx, lab_s)
        used = sorted(set(lab[lab >= 0].tolist()))
        return lab, {i: topics[i].name for i in used}

    _env(model, r)
    t0 = time.time()
    res = pipeline.run(E, texts, params, seed=0, threads=4, relabel=hook)
    wall = time.time() - t0
    lab = np.asarray(res.labels)
    row = dict(ds=ds, variant=variant, r=r, ari=float(adjusted_rand_score(gold, lab)),
               n_topics=len({int(x) for x in lab if x >= 0}), wall=round(wall, 1),
               warnings=len(warns) + len(res.warnings), warn_msgs=(warns + list(res.warnings))[:5],
               ref_ari=ref)
    print("ROW " + json.dumps(row))


def ollama_up():
    import urllib.request
    try:
        urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3)
        return True
    except OSError:
        return False


def orchestrate():
    if not ollama_up():
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while not ollama_up():
            time.sleep(2)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NUMBA_CACHE_DIR": "/tmp/numba_exp"}
    done = set()
    if OUT.exists():
        for ln in OUT.read_text().splitlines():
            d = json.loads(ln)
            if d.get("status", "ok") == "ok":
                done.add((d["ds"], d["variant"], d["r"]))
    for v in VARIANTS:
        for ds in DATASETS:
            for r in RUNS:
                if (ds, v, r) in done:
                    continue
                t0 = time.time()
                try:
                    p = subprocess.run([sys.executable, __file__, "job", ds, v, str(r)], env=env,
                                       capture_output=True, text=True, timeout=TIMEOUT)
                    rows = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
                    row = json.loads(rows[-1]) if rows else dict(
                        ds=ds, variant=v, r=r, status="error", err=p.stderr[-400:])
                except subprocess.TimeoutExpired:
                    row = dict(ds=ds, variant=v, r=r, status="timeout", wall=time.time() - t0)
                with OUT.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                print(row, flush=True)


def report():
    import pandas as pd
    df = pd.DataFrame([json.loads(ln) for ln in OUT.read_text().splitlines()])
    df = df[df.r == 0]
    df = df[df["status"].fillna("ok") == "ok"] if "status" in df else df
    print(df.pivot_table(index="ds", columns="variant", values="ari").round(3).assign(
        ref=df.groupby("ds").ref_ari.max().round(3)).to_string())
    g = df.groupby("variant")
    print(pd.DataFrame(dict(mean_ari=df.groupby(["variant", "ds"]).ari.mean().groupby("variant")
                            .mean(), n_topics=g.n_topics.mean(), wall=g.wall.mean(),
                            warnings=g.warnings.sum())).round(3).to_string())
    print(df.pivot_table(index="ds", columns="variant", values="wall").round(0).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["job"]:
        job(a[1], a[2], int(a[3]))
    elif a[:1] == ["report"]:
        report()
    else:
        orchestrate()
