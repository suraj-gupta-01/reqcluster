"""Local LLM speed/quality on a 4 GB GPU: model x Ollama server flags, production LLM-topics path.

Starts its own `ollama serve` on 127.0.0.1:11435 per server config (the user's service on 11434 is
not touched), runs discover + spread_sample(200) + classify + propagate exactly like
services.clustering._llm_relabel, and records per-call latency, GPU offload and ARI.

  uv run python docs/redesign/findings/exp/llm_speed.py speed     # aerospace only, all configs
  uv run python docs/redesign/findings/exp/llm_speed.py quality <model> <cfg>   # 6 sets
Output: var/cache/gate/llm_speed.jsonl (one row per model, cfg, ds).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "var" / "cache" / "gate"
OUT = GATE / "llm_speed.jsonl"
PORT = 11435
URL = f"http://127.0.0.1:{PORT}"
CONFIGS = {"default": {}, "fa_q8": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}
MODELS = os.environ.get("MODELS", "qwen3.5:4b,qwen3.5:2b").split(",")
SETS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "adversarial",
        "uav_fms_stress_600"]

os.environ.update(REQCLUSTER_LLM_PROVIDER="local", REQCLUSTER_LOCAL_LLM_URL=URL,
                  REQCLUSTER_HOME=tempfile.mkdtemp(), CUDA_VISIBLE_DEVICES="")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score as ari  # noqa: E402


def _get(path):
    with urllib.request.urlopen(URL + path, timeout=2) as r:
        return json.load(r)


def serve(cfg):
    env = {**os.environ, **CONFIGS[cfg], "OLLAMA_HOST": f"127.0.0.1:{PORT}"}
    env.pop("CUDA_VISIBLE_DEVICES", None)  # the server needs the GPU; only this process hides it
    log = open(GATE / f"llm_speed_server_{cfg}.log", "w")
    p = subprocess.Popen([shutil.which("ollama"), "serve"], env=env, stdout=log, stderr=log)
    for _ in range(60):
        try:
            _get("/api/tags")
            return p
        except Exception:
            time.sleep(0.5)
    p.terminate()
    raise RuntimeError("bench ollama did not start")


def offload(model):
    """(bytes on GPU, total bytes) of the loaded model."""
    for m in _get("/api/ps").get("models", []):
        if m["name"] == model:
            return m.get("size_vram", 0), m.get("size", 0)
    return 0, 0


def run_set(model, cfg, ds):
    os.environ["REQCLUSTER_LOCAL_LLM_MODEL"] = model
    os.environ["REQCLUSTER_HOME"] = tempfile.mkdtemp()  # empty LLM response cache: time real calls
    from reqcluster.config import get_settings
    from reqcluster.llm import gateway as G
    from reqcluster.llm import topics
    from reqcluster.texts import build_texts
    get_settings.cache_clear()
    G.reset_gateway()
    gw = G.get_gateway()
    df = pd.read_csv(ROOT / "data" / f"{ds}_requirements.csv", keep_default_na=False)
    texts = build_texts(list(df.text.astype(str)), "base")[0]
    E = np.load(sorted(glob(str(GATE / f"emb_minilm_prod_{ds}_*.npy")))[0]).astype(np.float32)
    calls = []
    real = gw.complete

    def timed(*a, **k):
        t = time.perf_counter()
        r = real(*a, **k)
        calls.append((a[0].task, time.perf_counter() - t, r.source))
        return r
    gw.complete = timed
    t0 = time.perf_counter()
    tp = topics.discover(gw, texts, seed=0)
    row = dict(model=model, cfg=cfg, ds=ds, n=len(texts))
    if tp is None:
        return {**row, "error": "discover failed", "calls": calls}
    idx = topics.spread_sample(E, 200)
    lab_s = topics.classify(gw, [texts[i] for i in idx], tp)
    lab = topics.propagate(E, idx, lab_s)
    vram, size = offload(model)
    return {**row, "ari": float(ari(df.module.astype(str), lab)), "k": len(tp),
            "unassigned": int((lab_s < 0).sum()), "sec": time.perf_counter() - t0,
            "gpu_share": vram / size if size else None,
            "calls": [(t, round(s, 1), src) for t, s, src in calls]}


def main():
    mode = sys.argv[1]
    cfgs = sys.argv[2].split(",") if mode == "speed" and len(sys.argv) > 2 else list(CONFIGS)
    plan = ([(c, m, ["aerospace"]) for c in cfgs for m in MODELS] if mode == "speed"
            else [(sys.argv[3], sys.argv[2], SETS)])
    for cfg, model, sets in plan:
        p = serve(cfg)
        try:
            for ds in sets:
                r = run_set(model, cfg, ds)
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
                cl = [s for t, s, _ in r.get("calls", []) if t == "topics_classify"]
                print(f"{model:11s} {cfg:8s} {ds:22s} ARI {r.get('ari', float('nan')):.3f} "
                      f"k {r.get('k')} unassigned {r.get('unassigned')} total {r.get('sec', 0):.0f}s "
                      f"gpu {r.get('gpu_share') or 0:.0%} discover "
                      f"{[s for t, s, _ in r.get('calls', []) if t == 'topics_taxonomy']} "
                      f"classify mean {np.mean(cl) if cl else 0:.1f}s x{len(cl)} {r.get('error', '')}",
                      flush=True)
        finally:
            p.terminate()
            p.wait(timeout=30)


if __name__ == "__main__":
    main()
