from reqcluster.llm import gateway as gw


def test_llm_endpoint(client, monkeypatch):
    monkeypatch.setattr(gw, "_local_has_model", lambda s: True)
    monkeypatch.setenv("REQCLUSTER_LLM_PROVIDER", "auto")
    from reqcluster.config import get_settings
    get_settings.cache_clear()
    assert client.get("/api/llm").json() == {"llm_provider": "local", "llm_available": True}
