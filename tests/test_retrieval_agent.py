"""Exact-query-first retrieval and the rewriter prompt. Fakes only: no models, Groq or Qdrant."""
import pytest
from langchain_core.documents import Document

from app.agents import retrieval_agent as agent_module
from app.agents.retrieval_agent import RetrievalAgent, looks_like_follow_up
from app.query_transform.query_rewriter import QueryRewriter

@pytest.fixture(autouse=True)
def fixed_thresholds(monkeypatch):
    """The tests pick scores around fixed thresholds, so they must not follow the tuned live config."""
    monkeypatch.setattr(agent_module, "MIN_RELEVANCE_SCORE", 5.0)
    monkeypatch.setattr(agent_module, "REWRITE_SKIP_SCORE", 5.0)


HISTORY = "User: what is recall?\nAssistant: Recall is the share of relevant documents found.\n"


def doc(index, text="body text"):
    return Document(page_content=f"Document: book.pdf, page 1\n\n{text}",
                    metadata={"source": "book.pdf", "chunk_index": index, "page": 1})


class FakeRetriever:
    def __init__(self, by_query, default=()):
        self.by_query, self.default, self.queries = by_query, list(default), []

    def retrieve(self, query):
        self.queries.append(query)
        return list(self.by_query.get(query, self.default))


class FakeReranker:
    """Score of a chunk = best of score_by_chunk over the queries (like the real max-over-queries logic)."""

    def __init__(self, score_by_chunk):
        self.score_by_chunk, self.calls = score_by_chunk, []

    def rerank(self, queries, documents):
        self.calls.append((list(queries), [d.metadata["chunk_index"] for d in documents]))
        scored = [(d, self.score_by_chunk(q, d.metadata["chunk_index"])) for d in documents for q in queries]
        best = {}
        for d, s in scored:
            key = d.metadata["chunk_index"]
            if key not in best or s > best[key][1]:
                best[key] = (d, s)
        return sorted(best.values(), key=lambda x: x[1], reverse=True)[:10]


class FakeRewriter:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result or [], error, []

    def rewrite(self, query, chat_history, hints=None):
        self.calls.append({"query": query, "history": chat_history, "hints": hints})
        if self.error:
            raise self.error
        return list(self.result)


# ---- follow-up detector ---------------------------------------------------------------------------------

@pytest.mark.parametrize("query", ["what about its cost?", "how do they compare", "and the second one", "tell me more",
                                   "cost?", "Explain that again please"])
def test_follow_ups_are_detected_when_there_is_history(query):
    assert looks_like_follow_up(query, HISTORY)


@pytest.mark.parametrize("query", ["What is the difference between precision and recall in evaluation?",
                                   "Explain how skip pointers speed up postings list intersection"])
def test_standalone_questions_are_not_follow_ups(query):
    assert not looks_like_follow_up(query, HISTORY)


def test_nothing_is_a_follow_up_without_history():
    assert not looks_like_follow_up("what about its cost?", "")
    assert not looks_like_follow_up("cost?", "   \n")


# ---- skipping the rewriter ----------------------------------------------------------------------------------

def make_agent(retriever, reranker, rewriter):
    return RetrievalAgent(retriever, reranker, rewriter)


def test_confident_first_search_never_calls_the_rewriter():
    retriever = FakeRetriever({"what is recall?": [doc(1), doc(2)]})
    rewriter = FakeRewriter(["unused"])
    result = make_agent(retriever, FakeReranker(lambda q, c: 7.0 if c == 1 else 1.0), rewriter).run_agentic_retrieval("what is recall?", "")
    assert rewriter.calls == [] and retriever.queries == ["what is recall?"]
    assert result["status"] == "ok" and result["rewrote"] is False
    assert result["queries"] == ["what is recall?"] and result["timings"]["rewrite_ms"] == 0
    assert set(result["timings"]) == {"rewrite_ms", "retrieve_ms", "rerank_ms"}
    assert [d.metadata["chunk_index"] for d, _ in result["docs"]] == [1, 2]


def test_weak_first_search_calls_the_rewriter_with_snippets_and_merges_results():
    retriever = FakeRetriever({"vague": [doc(1, "alpha  beta\n gamma")], "inverted index": [doc(2), doc(3)]})
    rewriter = FakeRewriter(["inverted index"])
    score = lambda q, c: {1: 2.0, 2: 8.0, 3: 3.0}[c] if q == "inverted index" else 2.0  # noqa: E731
    reranker = FakeReranker(score)
    result = make_agent(retriever, reranker, rewriter).run_agentic_retrieval("vague", "")
    assert rewriter.calls[0]["hints"] == ["alpha beta gamma"]  # header removed, whitespace collapsed
    assert retriever.queries == ["vague", "inverted index"]
    assert reranker.calls[0] == (["vague"], [1])
    assert reranker.calls[1] == (["vague", "inverted index"], [1, 2, 3])  # first results kept and re-scored
    assert result["rewrote"] is True and result["queries"] == ["vague", "inverted index"]
    assert result["status"] == "ok" and result["docs"][0][0].metadata["chunk_index"] == 2


def test_at_most_three_snippets_each_cut_to_200_characters():
    docs = [doc(i, "word " * 100) for i in range(5)]
    rewriter = FakeRewriter([])
    make_agent(FakeRetriever({}, docs), FakeReranker(lambda q, c: 1.0), rewriter).run_agentic_retrieval("q", "")
    hints = rewriter.calls[0]["hints"]
    assert len(hints) == 3 and all(len(h) <= 200 for h in hints) and "Document:" not in hints[0]


def test_follow_up_is_rewritten_even_when_the_first_search_scores_well():
    retriever = FakeRetriever({"what about its cost?": [doc(1)], "cost of recall": [doc(2)]})
    rewriter = FakeRewriter(["cost of recall"])
    result = make_agent(retriever, FakeReranker(lambda q, c: 9.0), rewriter).run_agentic_retrieval("what about its cost?", HISTORY)
    assert rewriter.calls and rewriter.calls[0]["history"] == HISTORY and result["rewrote"] is True


def test_new_topic_in_an_ongoing_chat_skips_the_rewriter_when_the_search_is_confident():
    q = "Explain how skip pointers speed up postings list intersection"
    rewriter = FakeRewriter(["unused"])
    result = make_agent(FakeRetriever({q: [doc(1)]}), FakeReranker(lambda qq, c: 8.0), rewriter).run_agentic_retrieval(q, HISTORY)
    assert rewriter.calls == [] and result["rewrote"] is False


def test_rewriter_returning_only_the_original_query_keeps_the_first_results():
    retriever = FakeRetriever({"q": [doc(1)]})
    reranker = FakeReranker(lambda q, c: 2.0)
    result = make_agent(retriever, reranker, FakeRewriter(["  Q  ", "q"])).run_agentic_retrieval("q", "")
    assert retriever.queries == ["q"] and len(reranker.calls) == 1
    assert result["rewrote"] is True and result["queries"] == ["q"] and result["status"] == "low_confidence"


def test_rewriter_exception_keeps_the_first_results():
    result = make_agent(FakeRetriever({"q": [doc(1)]}), FakeReranker(lambda q, c: 2.0),
                        FakeRewriter(error=RuntimeError("boom"))).run_agentic_retrieval("q", "")
    assert result["status"] == "low_confidence" and [d.metadata["chunk_index"] for d, _ in result["docs"]] == [1]


def test_quota_stop_style_exceptions_are_not_swallowed():
    class Stop(BaseException):
        pass

    with pytest.raises(Stop):
        make_agent(FakeRetriever({"q": [doc(1)]}), FakeReranker(lambda q, c: 2.0),
                   FakeRewriter(error=Stop())).run_agentic_retrieval("q", "")


def test_empty_collection_returns_empty_kb_without_reranking_or_rewriting():
    reranker, rewriter = FakeReranker(lambda q, c: 0), FakeRewriter(["x"])
    result = make_agent(FakeRetriever({}), reranker, rewriter).run_agentic_retrieval("q", "")
    assert result["status"] == "empty_kb" and result["docs"] == [] and reranker.calls == [] and rewriter.calls == []


def test_final_status_uses_the_min_relevance_threshold(monkeypatch):
    monkeypatch.setattr(agent_module, "MIN_RELEVANCE_SCORE", 1.0)
    monkeypatch.setattr(agent_module, "REWRITE_SKIP_SCORE", 3.0)
    weak = make_agent(FakeRetriever({"q": [doc(1)]}), FakeReranker(lambda q, c: 2.0), FakeRewriter([])).run_agentic_retrieval("q", "")
    assert weak["rewrote"] is True and weak["status"] == "ok"  # below skip score (rewrote) but above the refusal line
    none = make_agent(FakeRetriever({"q": [doc(1)]}), FakeReranker(lambda q, c: 0.5), FakeRewriter([])).run_agentic_retrieval("q", "")
    assert none["status"] == "low_confidence"


def test_duplicate_chunks_across_queries_are_merged():
    retriever = FakeRetriever({"q": [doc(1)], "a": [doc(1), doc(2)], "b": [doc(2)]})
    reranker = FakeReranker(lambda q, c: 2.0)
    make_agent(retriever, reranker, FakeRewriter(["a", "b"])).run_agentic_retrieval("q", "")
    assert reranker.calls[1][1] == [1, 2]


# ---- the rewriter prompt ----------------------------------------------------------------------------------

class CapturingLLM:
    def __init__(self, queries=None, error=None):
        self.prompts, self.queries, self.error = [], queries or ["a b c"], error

    def with_structured_output(self, schema, **kwargs):
        self.method = kwargs.get("method")
        outer = self

        class View:
            def invoke(self, prompt):
                outer.prompts.append(prompt)
                if outer.error:
                    raise outer.error
                return schema(queries=outer.queries)
        return View()


def test_prompt_forbids_filler_and_contains_snippets_and_history():
    llm = CapturingLLM()
    QueryRewriter(llm).rewrite("what about recall?", "User: hi\n", hints=["recall is a ratio", "second snippet"])
    prompt = llm.prompts[0]
    assert "Do NOT add filler" in prompt and "best practices" in prompt
    assert "1. recall is a ratio" in prompt and "2. second snippet" in prompt
    assert "User: hi" in prompt and "what about recall?" in prompt


def test_prompt_without_hints_has_no_snippet_section():
    llm = CapturingLLM()
    QueryRewriter(llm).rewrite("q", "")
    assert "Snippets of the best results" not in llm.prompts[0]


def test_rewriter_dedupes_limits_and_falls_back():
    assert QueryRewriter(CapturingLLM(["a", "a", " ", "b", "c", "d"])).rewrite("q", "") == ["a", "b", "c"]
    assert QueryRewriter(CapturingLLM([" "])).rewrite("q", "") == ["q"]
    assert QueryRewriter(CapturingLLM(error=ValueError("x"))).rewrite("q", "") == ["q"]


def test_rewriter_asks_for_json_schema_output_by_default_and_can_be_changed():
    llm = CapturingLLM()
    QueryRewriter(llm)
    assert llm.method == "json_schema"
    other = CapturingLLM()
    QueryRewriter(other, structured_method="function_calling")
    assert other.method == "function_calling"
    plain = CapturingLLM()
    QueryRewriter(plain, structured_method="")
    assert plain.method is None
