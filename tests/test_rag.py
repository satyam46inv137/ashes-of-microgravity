"""Unit tests for the RAG helpers that do not need chromadb or an LLM key."""

from ai import rag


class FakeCollection:
    def __init__(self, docs, metas, dists):
        self.docs = docs
        self.metas = metas
        self.dists = dists
        self.calls = 0

    def query(self, query_texts, n_results):
        self.calls += 1
        return {
            "documents": [self.docs],
            "metadatas": [self.metas],
            "distances": [self.dists],
        }


def make_kb(docs, metas, dists):
    kb = rag.NASAKnowledgeBase.__new__(rag.NASAKnowledgeBase)
    kb.collection = FakeCollection(docs, metas, dists)
    kb.llm_client = None
    kb._cache = {}
    kb._cache_max = 4
    from collections import OrderedDict
    kb._cache = OrderedDict()
    return kb


def test_fallback_answer_picks_relevant_sentence():
    context = (
        "Buoyancy drives fresh oxygen to the flame at one gravity. "
        "In microgravity the limiting oxygen index is lower because convective cooling is absent. "
        "The Saffire experiments measured spread over large fabric panels."
    )
    out = rag._synthesize_fallback("Why is LOI lower in microgravity?", context, ["saffire"])
    assert "NASA microgravity combustion literature" in out
    assert "limiting oxygen index" in out.lower()
    assert "saffire" in out


def test_fallback_handles_empty_question():
    out = rag._synthesize_fallback("the and of", "some text", ["doc1"])
    assert "ask a more specific question" in out.lower()


def test_fallback_no_match_message():
    context = "Completely unrelated sentence about spacecraft thermal control radiators and pumps."
    out = rag._synthesize_fallback("cyanide antidote dosing", context, ["doc1"])
    assert "No direct match" in out


def test_query_cache_avoids_repeat_collection_calls():
    docs = ["In microgravity the limiting oxygen index drops because buoyant cooling is gone."]
    metas = [{"source": "docA"}]
    dists = [0.4]
    kb = make_kb(docs, metas, dists)

    first = kb.query("Why is LOI lower in microgravity?", n_results=1)
    second = kb.query("  why is loi lower   in microgravity? ", n_results=1)
    assert kb.collection.calls == 1
    assert first["sources"] == ["docA"]
    assert second["answer"] == first["answer"]

    kb.query("Why is LOI lower in microgravity?", n_results=2)
    assert kb.collection.calls == 2


def test_query_filters_by_distance():
    docs = ["far away chunk", "close chunk"]
    metas = [{"source": "far"}, {"source": "near"}]
    dists = [2.5, 0.3]
    kb = make_kb(docs, metas, dists)
    out = kb.query("question about flame spread", n_results=5)
    assert out["sources"] == ["near"]


def test_query_returns_no_answer_when_all_far():
    kb = make_kb(["far"], [{"source": "x"}], [3.0])
    out = kb.query("question", n_results=3)
    assert out["answer"] == rag.NO_ANSWER_MSG
    assert out["sources"] == []
