import numpy as np
import pytest

from reqcluster import errors
from reqcluster.domain import ClusteringParams, RequirementIn
from reqcluster.ingest import IngestResult
from reqcluster.models import ClusterRow, RunRow
from reqcluster.db import init_db, session_scope
from reqcluster.services import clustering, sessions
from sqlalchemy import func, select

TOPICS = ["brake pedal caliper hydraulic", "battery cell charger voltage",
          "display screen pixel backlight"]


def make(n=30, texts=None):
    init_db()
    texts = texts or [f"The {TOPICS[i % 3]} subsystem shall report status code {i} quickly"
                      for i in range(n)]
    reqs = [RequirementIn(req_id=f"R{i}", text=t, ordinal=i) for i, t in enumerate(texts)]
    return sessions.create(IngestResult(reqs, {}), "t").id


def test_two_runs():
    sid = make()
    job = clustering.start(sid, ClusteringParams())
    assert job.status == "succeeded"
    s = sessions.get(sid)
    assert s.status == "done" and s.revision == 1 and s.total_clusters >= 1
    clustering.start(sid, ClusteringParams(seed=7))
    s = sessions.get(sid)
    assert s.revision == 2
    with session_scope() as db:
        assert db.scalar(select(func.count()).select_from(RunRow)) == 2
    items, total = sessions.requirements(sid)
    assert total == 30 and all(i.cluster_id is not None for i in items)


def test_small_n_all_noise():
    sid = make(3)
    clustering.start(sid, ClusteringParams())
    s = sessions.get(sid)
    assert s.status == "done" and s.noise_count == 3 and s.total_clusters == 0


def test_not_found_and_conflict():
    init_db()
    with pytest.raises(errors.NotFound):
        clustering.start(99, ClusteringParams())
    sid = make(5)
    with pytest.raises(errors.Conflict):
        sessions.clusters(sid)
    items, total = sessions.requirements(sid)
    assert total == 5 and items[0].cluster_id is None and items[0].is_noise is None
    with pytest.raises(errors.Conflict):  # enriched mode needs a finished enrichment first
        clustering.start(sid, ClusteringParams(embedding_mode="enriched"))


def test_search_escaping():
    sid = make(texts=["50% of the time", "a_b value here", "plain text here", r"back\slash path"])
    for q, n in [("%", 1), ("_", 1), ("\\", 1), ("PLAIN", 1)]:
        assert sessions.requirements(sid, search=q)[1] == n


def test_prune_keeps_5():
    sid = make(10)
    for _ in range(7):
        clustering.start(sid, ClusteringParams())
    with session_scope() as db:
        revs = sorted(db.scalars(select(RunRow.revision)))
    assert revs == [3, 4, 5, 6, 7]
    from reqcluster.config import get_settings
    assert len(list(get_settings().runs_dir.glob("*.npz"))) == 5


def test_hybrid_mode_needs_enrichment_then_embeds_enriched_text(monkeypatch):
    from reqcluster import embeddings
    from reqcluster.services import enrichment

    sid = make(12)
    with pytest.raises(errors.Conflict):
        clustering.start(sid, ClusteringParams(embedding_mode="hybrid"))
    assert enrichment.start(sid, "mock").status == "succeeded"
    seen = []
    real = embeddings.embed
    monkeypatch.setattr(embeddings, "embed", lambda t, progress=None: seen.extend(t) or real(t))
    assert clustering.start(sid, ClusteringParams(embedding_mode="hybrid")).status == "succeeded"
    assert seen and all("Domain-Aware Context" in t for t in seen)
    labels = [c.label for c in sessions.clusters(sid)]
    assert not any("Domain-Aware" in lab or "Original" in lab for lab in labels)


def test_failed_persist_leaves_no_orphan_npz(monkeypatch):
    from reqcluster.config import get_settings

    sid = make()
    clustering.start(sid, ClusteringParams())  # run 1 succeeds
    before = sorted(p.name for p in get_settings().runs_dir.glob("*.npz"))
    monkeypatch.setattr(clustering, "KEEP_RUNS", "boom")  # prune step fails after the npz write
    assert clustering.start(sid, ClusteringParams(seed=7)).status == "failed"
    assert sorted(p.name for p in get_settings().runs_dir.glob("*.npz")) == before


def test_search_matches_req_id_too():
    sid = make(texts=["The pump shall start", "The valve shall close", "The fan shall spin"])
    items, total = sessions.requirements(sid, search="R1")
    assert total == 1 and items[0].req_id == "R1"


def test_run_records_embedding_model_and_ward_is_capped(monkeypatch):
    sid = make()
    clustering.start(sid, ClusteringParams())
    with session_scope() as s:
        assert s.scalar(select(RunRow.params)
                        .where(RunRow.session_id == sid))["embedding_model"] == "mock"
    monkeypatch.setattr(clustering, "WARD_MAX", 10)
    with pytest.raises(errors.Invalid):
        clustering.start(sid, ClusteringParams(clusterer="ward"))
    clustering.start(sid, ClusteringParams())  # hdbscan is not capped


def test_run_embeddings_warns_on_model_change():
    sid = make()
    clustering.start(sid, ClusteringParams())
    with session_scope() as s:
        run = s.scalar(select(RunRow).where(RunRow.session_id == sid))
        run.params = {**run.params, "embedding_model": "other-model"}
        w: list[str] = []
        clustering.run_embeddings(sid, run, w)
    assert any("other-model" in m for m in w)


@pytest.mark.parametrize("seed", [-1, 2**40])
def test_seed_out_of_range_rejected(seed):
    with pytest.raises(ValueError):
        ClusteringParams(seed=seed)


def test_run_records_effective_seed():
    # a null request seed was stored as null, so the run could not be reproduced later
    from reqcluster.config import get_settings

    sid = make()
    clustering.start(sid, ClusteringParams())
    with session_scope() as s:
        assert s.scalar(select(RunRow.params).where(RunRow.session_id == sid))["seed"] == get_settings().seed


class _LLMSettings:
    def __init__(self, base):
        self._b = base
        self.llm_provider = "local"

    def __getattr__(self, k):
        return getattr(self._b, k)


def test_llm_clusterer(monkeypatch):
    from reqcluster.llm import topics as T
    sid = make()
    with pytest.raises(errors.Invalid):  # mock provider
        clustering.start(sid, ClusteringParams(clusterer="llm"))
    base = clustering.get_settings()
    monkeypatch.setattr(clustering, "get_settings", lambda: _LLMSettings(base))
    monkeypatch.setattr(clustering, "get_gateway", lambda: None)
    monkeypatch.setattr(T, "discover", lambda *a, **k: [T.Topic(name="Odd"), T.Topic(name="Even"),
                                                         T.Topic(name="Unused")])
    monkeypatch.setattr(T, "classify", lambda gw, texts, topics, **k:
                        np.array([i % 2 for i in range(len(texts))]))
    clustering.start(sid, ClusteringParams(clusterer="llm"))
    with session_scope() as s:
        run = s.scalars(select(RunRow)).one()
        assert run.params["clusterer"] == "llm"
        assert {c.label for c in s.scalars(select(ClusterRow))} == {"Odd", "Even"}
    monkeypatch.setattr(T, "discover", lambda *a, **k: None)
    clustering.start(sid, ClusteringParams(clusterer="llm"))
    with session_scope() as s:
        run = s.scalars(select(RunRow).order_by(RunRow.revision.desc())).first()
        assert "LLM topics unavailable: used hdbscan clusters" in run.warnings


def test_llm_clusterer_samples_and_survives_failed_batches(monkeypatch):
    from reqcluster.llm import topics as T
    sid = make(60)
    base = clustering.get_settings()
    monkeypatch.setattr(clustering, "get_settings", lambda: _LLMSettings(base))
    monkeypatch.setattr(clustering, "get_gateway", lambda: None)
    monkeypatch.setattr(clustering, "CLASSIFY_SAMPLE", 12)
    monkeypatch.setattr(T, "discover", lambda *a, **k: [T.Topic(name=n) for n in TOPICS])
    seen = []

    def ok(gw, texts, topics, **k):
        seen.append(texts)
        return np.array([TOPICS.index(next(t for t in TOPICS if t in x)) for x in texts])

    monkeypatch.setattr(T, "classify", ok)
    clustering.start(sid, ClusteringParams(clusterer="llm"))
    assert len(seen[0]) == 12
    with session_scope() as s:
        assert {c.label for c in s.scalars(select(ClusterRow))} == set(TOPICS)
        assert s.scalar(select(func.count()).select_from(ClusterRow).where(ClusterRow.label == "noise")) in (0, None)
    monkeypatch.setattr(T, "classify", lambda gw, texts, topics, **k: np.full(len(texts), -1))
    clustering.start(sid, ClusteringParams(clusterer="llm"))
    with session_scope() as s:
        run = s.scalars(select(RunRow).order_by(RunRow.revision.desc())).first()
        assert "LLM topics: classification failed: used hdbscan clusters" in run.warnings


def test_run_and_run_embeddings_embed_same_text(monkeypatch):
    boiler = "This document is confidential and proprietary to Acme Corporation."
    texts = [f"{boiler} The {TOPICS[i % 3]} subsystem shall report {'x' * i} quickly"
             for i in range(30)]
    sid = make(texts=texts)
    seen = []
    real = clustering.embeddings.embed

    def rec(t, *a, **k):
        seen.append(list(t))
        return real(t, *a, **k)
    monkeypatch.setattr(clustering.embeddings, "embed", rec)
    clustering.start(sid, ClusteringParams())
    with session_scope() as db:
        run = db.scalar(select(RunRow))
    clustering.run_embeddings(sid, run)
    assert seen[0] == seen[-1] and seen[0] != texts


def test_metrics_ignore_duplicate_rows():
    uniq = [f"The {TOPICS[i % 3]} subsystem shall report status code {i} quickly" for i in range(30)]
    a = make(texts=uniq)
    b = make(texts=uniq + uniq)
    ma = clustering.start(a, ClusteringParams()).result["metrics"]
    mb = clustering.start(b, ClusteringParams()).result["metrics"]
    assert ma["silhouette"] == pytest.approx(mb["silhouette"], abs=1e-6)


def test_run_records_provenance_and_warns_on_text_version_change(monkeypatch):
    sid = make()
    clustering.start(sid, ClusteringParams())
    with session_scope() as s:
        run = s.scalar(select(RunRow).where(RunRow.session_id == sid))
        assert run.provenance["text_version"] == clustering.TEXT_VERSION
        assert run.provenance["embedding"]["model"]
        w: list[str] = []
        clustering.run_embeddings(sid, run, w)
        assert not w
        monkeypatch.setattr(clustering, "TEXT_VERSION", "2")
        clustering.run_embeddings(sid, run, w)
    assert any("text preparation" in m for m in w)
