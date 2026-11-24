"""Error analysis of the default clustering vs gold modules -> findings/error_analysis.md."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from collections import Counter  # noqa: E402
from glob import glob  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from reqcluster.domain import ClusteringParams  # noqa: E402
from reqcluster.ml import pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "docs/redesign/findings/error_analysis.md"
SETS = ["aerospace", "bit_control", "sample", "uav_fms_phase2_audit", "dependency_gold",
        "uav_fms_stress_600", "adversarial", "promise", "multidomain", "uav_fms_2k"]


def analyse(ds):
    df = pd.read_csv(ROOT / f"data/{ds}_requirements.csv", keep_default_na=False)
    gold = df["module"].astype(str).to_numpy()
    raw = df["text"].astype(str).tolist()
    E = np.load(sorted(glob(str(ROOT / f"var/cache/gate/emb_minilm_prod_{ds}_*.npy")))[0])
    res = pipeline.run(E, raw, ClusteringParams(), seed=0)
    lab, prob = res.labels, res.probabilities
    n = len(gold)
    gs = sorted(set(gold))
    cs = sorted(set(lab) - {-1})
    noise = float((lab == -1).mean())
    ari = adjusted_rand_score(gold, lab)
    L = [f"## {ds}", "",
         f"n={n} ARI={ari:.3f} k_gold={len(gs)} k_pred={len(cs)} noise={noise:.1%}", ""]

    # 2. contingency
    L += ["Gold groups (size, main cluster:purity share, #clusters >=10%, noise%)", "",
          "| gold | n | main | share | split | noise |", "|---|---|---|---|---|---|"]
    split_rows = 0
    for g in gs:
        m = gold == g
        c = Counter(lab[m])
        cl = Counter({k: v for k, v in c.items() if k != -1})
        main, mv = cl.most_common(1)[0] if cl else (-1, 0)
        sp = sum(1 for v in cl.values() if v >= 0.1 * m.sum())
        split_rows += m.sum() if sp > 1 else 0
        L.append(f"| {g[:28]} | {m.sum()} | {main} | {mv / m.sum():.0%} | {sp} | {c[-1] / m.sum():.0%} |")
    L += ["" ]
    merged, maj = [], {}
    merged_rows = 0
    for c in cs:
        m = lab == c
        cnt = Counter(gold[m])
        g, v = cnt.most_common(1)[0]
        maj[c] = g
        if v / m.sum() < 0.6:
            merged.append((c, m.sum(), cnt.most_common(3)))
            merged_rows += m.sum()
    L.append(f"Predicted clusters: {len(cs)}; merged (majority <60%): {len(merged)}")
    for c, s, top in merged[:8]:
        L.append(f"- cluster {c} (n={s}): " + ", ".join(f"{g[:22]} {v / s:.0%}" for g, v in top))
    L.append("")

    # 3. separability
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    cen = np.stack([En[gold == g].mean(0) for g in gs])
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    cc = cen @ cen.T
    np.fill_diagonal(cc, -1)
    L += ["Separability (own = mean cos to own centroid, other = to nearest other centroid)", "",
          "| gold | own | other | nearest |", "|---|---|---|---|"]
    indist_groups = set()
    for i, g in enumerate(gs):
        own = float((En[gold == g] @ cen[i]).mean())
        j = int(cc[i].argmax()) if len(gs) > 1 else i
        oth = float((En[gold == g] @ cen[j]).mean())
        L.append(f"| {g[:28]} | {own:.2f} | {oth:.2f} | {gs[j][:24]} |")
    pairs = [(gs[i], gs[j], cc[i, j]) for i in range(len(gs)) for j in range(i + 1, len(gs))
             if cc[i, j] > 0.85]
    for a, b, _v in pairs:
        indist_groups |= {a, b}
    L += ["", "Indistinguishable pairs (centroid cos>0.85): "
          + ("; ".join(f"{a[:20]}~{b[:20]} {v:.2f}" for a, b, v in pairs[:6]) or "none"), ""]

    # 4. confidently wrong
    wrong = [i for i in range(n) if lab[i] != -1 and maj[lab[i]] != gold[i]]
    wrong.sort(key=lambda i: -prob[i])
    L += ["Confidently wrong rows", "", "| text | gold | cluster majority | p |", "|---|---|---|---|"]
    for i in wrong[:5]:
        t = raw[i][:110].replace("|", "/")
        L.append(f"| {t} | {gold[i][:20]} | {maj[lab[i]][:20]} | {prob[i]:.2f} |")
    L.append("")

    # 5. verdict
    ind_rows = sum((gold == g).sum() for g in indist_groups)
    scores = {"noise": noise, "over-splitting": split_rows / n, "over-merging": merged_rows / n,
              "gold groups indistinguishable in embedding space": ind_rows / n,
              "label ambiguity": len(wrong) / n}
    dom = max(scores, key=scores.get)
    if scores[dom] < 0.05:
        dom = "none (clean)"
    L += [f"Verdict: {dom} (" + ", ".join(f"{k.split()[0]} {v:.0%}" for k, v in scores.items()) + ")", ""]
    return L, (ds, ari, len(gs), len(cs), noise, dom)


def main():
    body, rows = [], []
    for ds in SETS:
        print(ds, flush=True)
        L, r = analyse(ds)
        body += L
        rows.append(r)
    head = ["# Error analysis (default params, seed 0, minilm)", "", "## Summary", "",
            "| ds | ARI | k_gold | k_pred | noise | dominant error |", "|---|---|---|---|---|---|"]
    head += [f"| {d} | {a:.3f} | {g} | {p} | {nz:.0%} | {e} |" for d, a, g, p, nz, e in rows]
    OUT.write_text("\n".join(head + [""] + body), encoding="utf-8")
    print("\n".join(head[4:]))


if __name__ == "__main__":
    main()
