import io
import json
import urllib.error
from dataclasses import replace

import pytest

from reqcluster.config import get_settings
from reqcluster.llm import gateway as gw


def settings(provider="auto"):
    return replace(get_settings(), llm_provider=provider, local_llm_model="qwen3.5:4b")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(gw, "_probe", None)


def stub_tags(monkeypatch, models, calls=None):
    def fake(req, timeout=None):
        if calls is not None:
            calls.append(req)
        if models is None:
            raise urllib.error.URLError("down")
        return io.BytesIO(json.dumps({"models": [{"name": m} for m in models]}).encode())
    monkeypatch.setattr(gw.urllib.request, "urlopen", fake)


def test_auto_local_when_model_listed(monkeypatch):
    stub_tags(monkeypatch, ["qwen3.5:4b"])
    assert gw.effective_provider(settings()) == "local"


def test_auto_latest_suffix_matches(monkeypatch):
    s = replace(settings(), local_llm_model="foo")
    stub_tags(monkeypatch, ["foo:latest"])
    assert gw.effective_provider(s) == "local"


@pytest.mark.parametrize("models", [None, ["other:1b"]])
def test_auto_mock_when_down_or_missing(monkeypatch, models):
    stub_tags(monkeypatch, models)
    assert gw.effective_provider(settings()) == "mock"


def test_auto_cached_30s(monkeypatch):
    calls, now = [], [100.0]
    stub_tags(monkeypatch, ["qwen3.5:4b"], calls)
    monkeypatch.setattr(gw.time, "monotonic", lambda: now[0])
    gw.effective_provider(settings())
    now[0] += 29
    gw.effective_provider(settings())
    assert len(calls) == 1
    now[0] += 2
    gw.effective_provider(settings())
    assert len(calls) == 2


def test_non_auto_passthrough(monkeypatch):
    stub_tags(monkeypatch, None, calls := [])
    assert gw.effective_provider(settings("openai")) == "openai"
    assert calls == []
