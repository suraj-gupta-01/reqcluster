"""Accuracy before/after the dedup (#2) and rescue-radius (#3) audit fixes. CPU only.

uv run python docs/redesign/findings/exp/audit_check.py run <tag>        -> var/cache/gate/audit_<tag>.jsonl
uv run python docs/redesign/findings/exp/audit_check.py report <before> <after>
Adopt unless mean ARI drops > .01 or any set drops > .03 for either model.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
from glob import glob  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.ml import pipeline  # noqa: E402
from reqcluster.texts import build_texts  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "var/cache/gate"
DSS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
       "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]
MODELS = ["minilm", "gte"]


def job(a):
    ds, model, s = a
    df = pd.read_csv(ROOT / f"data/{ds}_requirements.csv", keep_default_na=False)
    raw = list(df.text)
    E = np.load(sorted(glob(str(GATE / f"emb_{model}_prod_{ds}_*.npy")))[0])
    lab = np.asarray(pipeline.run(E, build_texts(raw, "base")[0], ClusteringParams(), seed=s).labels)
    return {"ds": ds, "model": model, "seed": s, "ari": float(adjusted_rand_score(df.module, lab)),
            "noise": float((lab == -1).mean())}


def load(tag):
    return pd.DataFrame(json.loads(x) for x in (GATE / f"audit_{tag}.jsonl").read_text().splitlines())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with Pool(4) as p:
            rows = p.map(job, [(d, m, s) for d in DSS for m in MODELS for s in range(3)], chunksize=1)
        (GATE / f"audit_{sys.argv[2]}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    else:
        t = pd.concat([load(sys.argv[2]).assign(v="before"), load(sys.argv[3]).assign(v="after")])
        m = t.groupby(["ds", "model", "v"])[["ari", "noise"]].mean().unstack("v").round(3)
        print(m.to_string())
        for mod in MODELS:
            a = t[t.model == mod].groupby(["v", "ds"]).ari.mean().unstack("v")
            d = a.after - a.before
            print(f"{mod}: mean dARI {d.mean():+.3f}  worst {d.min():+.3f} ({d.idxmin()})")
