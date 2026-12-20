from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.agents.retrieval_agent import MIN_RELEVANCE_SCORE
from app.generation import generator
from app.memory.conversation_memory import ConversationMemory

DOC = Document(page_content="text", metadata={"source": "s", "chunk_index": 0})


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def with_structured_output(self, schema):
        rewritten = SimpleNamespace(queries=["sub query"])
        return SimpleNamespace(invoke=lambda prompt: rewritten)

    def invoke(self, prompt):
        self.calls += 1
        return SimpleNamespace(content="Answer [1].")


def run(monkeypatch, docs, score):
    retriever = SimpleNamespace(retrieve=lambda query: docs)
    reranker = SimpleNamespace(rerank=lambda queries, found: [(d, score) for d in found])
    monkeypatch.setattr(generator, "HybridRetriever", lambda: retriever)
    monkeypatch.setattr(generator, "Reranker", lambda: reranker)
    llm = FakeLLM()
    result = generator.ResponseGenerator(llm, ConversationMemory()).generate_response("question")
    return result, llm


@pytest.mark.parametrize(
    "docs, score, answer",
    [
        ([], 0.0, generator.EMPTY_KB_ANSWER),
        ([DOC], MIN_RELEVANCE_SCORE - 0.1, generator.LOW_CONFIDENCE_ANSWER),
    ],
)
def test_guardrail_refuses_without_calling_the_llm(monkeypatch, docs, score, answer):
    result, llm = run(monkeypatch, docs, score)

    assert result["answer"] == answer
    assert result["sources"] == []
    assert result["timings"]["generate_ms"] == 0.0
    assert llm.calls == 0


def test_score_at_threshold_is_answered(monkeypatch):
    result, llm = run(monkeypatch, [DOC], MIN_RELEVANCE_SCORE)

    assert result["answer"] == "Answer [1]."
    assert result["sources"] == ["s"]
    assert llm.calls == 1
