"""LLM topic discovery + classification: an LLM proposes topics, then assigns every requirement."""
import random

import numpy as np
from pydantic import BaseModel, Field

from .prompts import Prompt

TAXONOMY_SYSTEM = (
    "You receive numbered system requirements. Identify 4 to 20 non-overlapping subsystems or "
    "functional areas that partition these requirements, so that every requirement fits exactly "
    'one. Reply with JSON only: {"topics":[{"name": "...", "description": "one sentence"}]} '
    "Keep each description to one short sentence.")
CLASSIFY_SYSTEM = (
    "You receive numbered topics and numbered requirements. Assign each requirement to exactly "
    'one topic. Reply with JSON only: {"assignments":[{"id": <requirement number>, '
    '"topic": <topic number>}]}')


class Topic(BaseModel):
    name: str = Field(max_length=80)
    description: str = Field(default="", max_length=240)


class Taxonomy(BaseModel):
    topics: list[Topic] = Field(min_length=2, max_length=40)


class Assignment(BaseModel):
    id: int
    topic: int


class Assignments(BaseModel):
    assignments: list[Assignment]


TAXONOMY_PROMPT_VERSION = "3"
CLASSIFY_PROMPT_VERSION = "1"


def discover(gateway, texts, provider=None, sample=200, seed=0) -> list[Topic] | None:
    idx = list(range(len(texts)))
    if len(idx) > sample:
        idx = sorted(random.Random(seed).sample(idx, sample))
    prompt = Prompt("topics_taxonomy", TAXONOMY_PROMPT_VERSION, TAXONOMY_SYSTEM,
                    {"requirements": [f"{j + 1}. {texts[i]}" for j, i in enumerate(idx)]},
                    output_model=Taxonomy)
    res = gateway.complete(prompt, lambda: Taxonomy.model_construct(topics=[]), provider)
    if res.source == "fallback":
        return None
    seen, topics = set(), []
    for t in res.output.topics:
        key = t.name.strip().lower()
        if key and key not in seen:
            seen.add(key)
            topics.append(t)
    return topics if len(topics) >= 2 else None


def classify(gateway, texts, topics, provider=None, batch=20, progress=None) -> np.ndarray:
    tl = [f"{j + 1}. {t.name}: {t.description}" for j, t in enumerate(topics)]
    starts = list(range(0, len(texts), batch))
    prompts = [Prompt("topics_classify", CLASSIFY_PROMPT_VERSION, CLASSIFY_SYSTEM,
                      {"topics": tl, "requirements": [f"{k + 1}. {t}" for k, t in
                                                      enumerate(texts[b:b + batch])]},
                      output_model=Assignments) for b in starts]
    results = gateway.map(prompts, lambda p: Assignments(assignments=[]), provider)
    lab = np.full(len(texts), -1, dtype=np.int64)
    for b, res in zip(starts, results, strict=True):
        size = len(texts[b:b + batch])
        for a in getattr(res.output, "assignments", []):
            if 1 <= a.id <= size and 1 <= a.topic <= len(topics):
                lab[b + a.id - 1] = a.topic - 1
        if progress:
            progress(min(b + batch, len(texts)), len(texts))
    return lab


def spread_sample(X, m) -> np.ndarray:
    """Farthest-point sample of m rows (L2-normalised, start at row 0); sorted indices."""
    n = len(X)
    if n <= m:
        return np.arange(n)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    picked = [0]
    d = ((Xn - Xn[0]) ** 2).sum(1)
    for _ in range(m - 1):
        i = int(d.argmax())
        picked.append(i)
        d = np.minimum(d, ((Xn - Xn[i]) ** 2).sum(1))
    return np.sort(np.array(picked))


def propagate(X, idx, lab_idx) -> np.ndarray:
    """Label every row: classifier trained on LLM-labelled sampled rows; LLM labels kept."""
    from sklearn.linear_model import LogisticRegression
    idx, lab_idx = np.asarray(idx), np.asarray(lab_idx)
    ok = lab_idx >= 0
    labels = set(lab_idx[ok].tolist())
    if len(labels) < 2:
        # a single topic used by the LLM: every row belongs to it; none: nothing to assign
        out = np.full(len(X), labels.pop() if labels else -1, dtype=np.int64)
    else:
        clf = LogisticRegression(C=10, max_iter=2000).fit(X[idx][ok], lab_idx[ok])
        out = clf.predict(X).astype(np.int64)
    out[idx[ok]] = lab_idx[ok]
    return out
