import pytest

from reqcluster import errors
from reqcluster.db import init_db
from reqcluster.domain import ClusteringParams, RequirementIn
from reqcluster.export.bundle import build as build_bundle
from reqcluster.ingest import IngestResult
from reqcluster.services import clustering, dependencies, sessions

TOPICS = ["brake pedal caliper hydraulic", "battery cell charger voltage",
          "display screen pixel backlight"]


def make(n=30):
    init_db()
    reqs = [RequirementIn(req_id=f"R{i}", ordinal=i,
                          text=f"The {TOPICS[i % 3]} subsystem shall report status code {i} quickly"
                               + (f", as defined in R{i - 1}" if i else ""))
            for i in range(n)]
    sid = sessions.create(IngestResult(reqs, {}), "t").id
    clustering.start(sid, ClusteringParams())
    return sid


def tree(sid):
    job = dependencies.start(sid, dependencies.DependencyRequest(sim_threshold=0.0))
    assert job.status == "succeeded", job.error
    return job.result


def test_requires_clustering():
    init_db()
    sid = sessions.create(IngestResult([RequirementIn(req_id="R", text="x", ordinal=0)], {}),
                          "t").id
    with pytest.raises(errors.Conflict):
        dependencies.start(sid, dependencies.DependencyRequest())


def test_tree_tied_to_run_and_explain_cache():
    sid = make()
    res = tree(sid)
    assert res["edges"], "expected edges at threshold 0"
    assert dependencies.get(sid).run_id == res["run_id"]
    e = res["edges"][0]
    req = dependencies.ExplainRequest(source=e["source"], target=e["target"])
    assert dependencies.explain(sid, req).cached is False
    assert dependencies.explain(sid, req).cached is True
    forced = dependencies.explain(sid, req.model_copy(update={"force": True}))
    assert forced.cached is False
    assert dependencies.explain(sid, req).cached is True
    with pytest.raises(errors.NotFound):
        dependencies.explain(sid, dependencies.ExplainRequest(source=999999, target=999998))
    b = build_bundle(sid)
    assert len(b.edges) == len(res["edges"]) and b.edges[0][0].startswith("R")
    clustering.start(sid, ClusteringParams(seed=7))
    with pytest.raises(errors.Conflict):
        dependencies.get(sid)
    with pytest.raises(errors.NotFound):
        dependencies.explain(sid, req)
    assert build_bundle(sid).edges == []


def test_fallback_explanation_is_not_cached(monkeypatch):
    from reqcluster.llm.gateway import LLMResult
    from reqcluster.services import dependencies as D
    sid = make()
    e = tree(sid)["edges"][0]
    req = D.ExplainRequest(source=e["source"], target=e["target"])
    monkeypatch.setattr(D, "explain_edge",
                        lambda *a, **k: LLMResult("stand-in", "fallback", "openai", "down"))
    D.explain(sid, req)
    assert D.explain(sid, req).cached is False


def test_explanation_cache_respects_requested_provider(monkeypatch):
    from reqcluster.llm.gateway import LLMResult

    sid = make()
    e = tree(sid)["edges"][0]
    req = dependencies.ExplainRequest(source=e["source"], target=e["target"], provider="mock")
    assert dependencies.explain(sid, req).provider == "mock"
    monkeypatch.setattr(
        dependencies, "explain_edge",
        lambda *args, **kwargs: LLMResult("openai explanation", "llm", "openai"),
    )
    result = dependencies.explain(sid, req.model_copy(update={"provider": "openai"}))
    assert result.provider == "openai"
    assert result.explanation == "openai explanation"
    assert result.cached is False
    assert dependencies.explain(sid, req.model_copy(update={"provider": "openai"})).cached is True


def test_regenerating_tree_invalidates_explanation_cache():
    sid = make()
    edge = tree(sid)["edges"][0]
    req = dependencies.ExplainRequest(source=edge["source"], target=edge["target"])
    assert dependencies.explain(sid, req).cached is False
    assert dependencies.explain(sid, req).cached is True
    regenerated = tree(sid)
    assert any(e["source"] == req.source and e["target"] == req.target for e in regenerated["edges"])
    assert dependencies.explain(sid, req).cached is False


def test_export_drops_stale_dependency_edges():
    from reqcluster.services import feedback

    sid = make()
    tree(sid)
    assert build_bundle(sid).edges
    items, _ = sessions.requirements(sid)
    a = items[0]
    other = next(i.cluster_id for i in items if i.cluster_id not in (a.cluster_id, -1))
    feedback.submit(sid, a.id, other, "", "me")
    assert dependencies.get(sid).stale
    assert build_bundle(sid).edges == []  # exported edges must match the exported clusters


def test_explanation_cache_not_reused_after_model_switch(monkeypatch):
    from reqcluster.config import get_settings
    from reqcluster.llm.gateway import LLMResult
    from reqcluster.services import dependencies as D
    sid = make()
    e = tree(sid)["edges"][0]
    req = D.ExplainRequest(source=e["source"], target=e["target"], provider="local")
    monkeypatch.setattr(D, "explain_edge", lambda *a, **k: LLMResult("why", "llm", "local", None))
    monkeypatch.setenv("REQCLUSTER_LOCAL_LLM_MODEL", "model-a")
    get_settings.cache_clear()
    assert D.explain(sid, req).cached is False
    assert D.explain(sid, req).cached is True
    monkeypatch.setenv("REQCLUSTER_LOCAL_LLM_MODEL", "model-b")  # a different LLM
    get_settings.cache_clear()
    assert D.explain(sid, req).cached is False
