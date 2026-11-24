import numpy as np

from reqcluster.llm import topics as T
from reqcluster.llm.gateway import LLMResult


class Gw:
    def __init__(self, tax=None, asg=None, source="llm"):
        self.tax, self.asg, self.source = tax, asg or [], source

    def complete(self, prompt, fallback, provider=None):
        assert prompt.task == "topics_taxonomy" and len(prompt.data["requirements"]) == 3
        return LLMResult(self.tax or fallback(), self.source, "x")

    def map(self, prompts, fallback_for, provider=None):
        return [LLMResult(a, "llm", "x") for a in self.asg]


def test_discover_dedupes_and_falls_back():
    tops = [T.Topic(name="Brakes"), T.Topic(name=" brakes "), T.Topic(name="Display")]
    got = T.discover(Gw(T.Taxonomy(topics=tops)), ["a", "b", "c"])
    assert [t.name for t in got] == ["Brakes", "Display"]
    assert T.discover(Gw(source="fallback"), ["a", "b", "c"]) is None
    assert T.discover(Gw(T.Taxonomy(topics=tops[:2])), ["a", "b", "c"]) is None  # 1 unique


def test_classify_batches_and_invalid_ids():
    A = T.Assignment
    asg = [T.Assignments(assignments=[A(id=1, topic=2), A(id=2, topic=9), A(id=7, topic=1)]),
           T.Assignments(assignments=[A(id=1, topic=1)])]
    tops = [T.Topic(name="a"), T.Topic(name="b")]
    out = T.classify(Gw(asg=asg), ["r"] * 4, tops, batch=3, progress=lambda *_: None)
    assert out.tolist() == [1, -1, -1, 0]


def _groups():
    rng = np.random.default_rng(0)
    c = np.eye(3)
    return np.vstack([c[g] + rng.normal(0, .01, (20, 3)) for g in range(3)])


def test_spread_sample_one_per_group_and_all_when_small():
    X = _groups()
    assert sorted(i // 20 for i in T.spread_sample(X, 3)) == [0, 1, 2]
    assert T.spread_sample(X[:5], 5).tolist() == [0, 1, 2, 3, 4]


def test_propagate_labels_rest_and_keeps_llm_labels():
    X = _groups()
    idx = np.array([0, 1, 2, 20, 21, 40, 41])
    lab = np.array([0, 0, 1, 1, 1, 2, -1])  # row 2 deliberately off-group: LLM label must win
    out = T.propagate(X, idx, lab)
    assert out[2] == 1 and out[41] == 2 and out[5] == 0 and out[30] == 1 and out[50] == 2
    one = T.propagate(X, idx, np.array([0, 0, -1, -1, -1, -1, -1]))
    assert (one == 0).all()
    assert (T.propagate(X, idx, np.full(7, -1)) == -1).all()


def test_taxonomy_schema_bounds():
    import pytest
    from pydantic import ValidationError
    t = {"name": "a", "description": ""}
    with pytest.raises(ValidationError):
        T.Taxonomy(topics=[t] * 41)
    with pytest.raises(ValidationError):
        T.Taxonomy(topics=[t, {"name": "b", "description": "x" * 300}])
    assert T.Taxonomy.model_json_schema()["properties"]["topics"]["maxItems"] == 40
    assert "4 to 20" in T.TAXONOMY_SYSTEM
