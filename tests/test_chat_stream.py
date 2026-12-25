"""Streaming chat: the generator's stream_response and the /chat/stream endpoint. Fakes only, no network or models."""
import importlib
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.generation import generator as generator_module
from app.generation.generator import (
    EMPTY_KB_ANSWER,
    LOW_CONFIDENCE_ANSWER,
    ResponseGenerator,
)


class FakeMemory:
    def __init__(self):
        self.messages = []

    def get_history(self, session_id):
        return ""

    def add_message(self, session_id, role, text):
        self.messages.append((role, text))


class FakeLLM:
    def __init__(self, pieces, answer=None):
        self.pieces = pieces
        self.answer = answer if answer is not None else "".join(p for p in pieces if isinstance(p, str))
        self.prompts = []

    def stream(self, prompt):
        self.prompts.append(prompt)
        for piece in self.pieces:
            yield SimpleNamespace(content=piece)

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.answer)


class FakeAgent:
    def __init__(self, status="ok", docs=None):
        self.status = status
        self.docs = docs or []

    def run_agentic_retrieval(self, query, chat_history):
        return {"status": self.status, "docs": self.docs, "queries": [query], "timings": {"rewrite_ms": 0.0}}


def doc(source, text, page=None):
    metadata = {"source": source}
    if page is not None:
        metadata.update({"source_type": "pdf", "page": page})
    return SimpleNamespace(metadata=metadata, page_content=text)


def make_generator(llm, agent, memory=None):
    gen = ResponseGenerator.__new__(ResponseGenerator)  # skip __init__: it would load models
    gen.llm = llm
    gen.memory = memory or FakeMemory()
    gen.retrieval_agent = agent
    return gen


def test_tokens_stream_then_done_with_citations_and_memory():
    llm = FakeLLM(["Skip pointers ", "jump ahead ", "[1]", ".", ""])
    memory = FakeMemory()
    agent = FakeAgent(docs=[(doc("book.pdf", "skip pointer text", page=12), 7.0)])
    events = list(make_generator(llm, agent, memory).stream_response("what are skip pointers?"))

    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert tokens == ["Skip pointers ", "jump ahead ", "[1]", "."]  # empty pieces are not sent
    assert events[-1]["type"] == "done"
    assert events[-1]["answer"] == "Skip pointers jump ahead [1]."
    assert events[-1]["sources"] == ["book.pdf"]
    assert events[-1]["citations"] == [{"n": 1, "source": "book.pdf", "page": 12}]
    assert events[-1]["timings"]["generate_ms"] >= 0
    assert memory.messages == [("User", "what are skip pointers?"), ("Assistant", "Skip pointers jump ahead [1].")]


def test_non_text_pieces_are_skipped():
    llm = FakeLLM(["Hello", ["reasoning", "parts"], " there"], answer="Hello there")
    agent = FakeAgent(docs=[(doc("a", "x"), 7.0)])
    events = list(make_generator(llm, agent).stream_response("q"))
    assert [e["text"] for e in events if e["type"] == "token"] == ["Hello", " there"]
    assert events[-1]["answer"] == "Hello there"


@pytest.mark.parametrize("status,answer", [("empty_kb", EMPTY_KB_ANSWER), ("low_confidence", LOW_CONFIDENCE_ANSWER)])
def test_guardrail_answers_arrive_as_one_token_without_calling_the_model(status, answer):
    llm = FakeLLM(["never used"])
    memory = FakeMemory()
    events = list(make_generator(llm, FakeAgent(status=status), memory).stream_response("q"))
    assert events[0] == {"type": "token", "text": answer}
    assert events[1]["type"] == "done" and events[1]["answer"] == answer
    assert events[1]["sources"] == [] and events[1]["citations"] == []
    assert llm.prompts == []
    assert memory.messages == [("User", "q"), ("Assistant", answer)]


def test_memory_is_not_updated_if_the_stream_breaks_midway():
    class BrokenLLM(FakeLLM):
        def stream(self, prompt):
            yield SimpleNamespace(content="partial ")
            raise RuntimeError("connection lost")

    memory = FakeMemory()
    gen = make_generator(BrokenLLM([]), FakeAgent(docs=[(doc("a", "x"), 7.0)]), memory)
    with pytest.raises(RuntimeError):
        list(gen.stream_response("q"))
    assert memory.messages == []


def test_normal_and_streaming_paths_give_the_same_result():
    pieces = ["Answer ", "text ", "[1]."]
    docs = [(doc("book.pdf", "skip pointer text", page=3), 7.0)]
    normal = make_generator(FakeLLM(pieces), FakeAgent(docs=docs)).generate_response("q")
    streamed = list(make_generator(FakeLLM(pieces), FakeAgent(docs=docs)).stream_response("q"))[-1]
    for key in ("answer", "sources", "citations"):
        assert normal[key] == streamed[key]


# ---------- endpoint ----------

@pytest.fixture
def api(monkeypatch):
    for name, attr in {
        "app.llm.llm_provider": "get_llm",
        "app.generation.generator": "ResponseGenerator",
        "app.memory.conversation_memory": "ConversationMemory",
    }.items():
        module = types.ModuleType(name)
        setattr(module, attr, MagicMock())
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)
    module = importlib.import_module("api.main_api")
    yield module
    module._executor.shutdown(wait=True, cancel_futures=True)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)
    # the stub replaced the real generator module in sys.modules; put it back for the other tests
    sys.modules["app.generation.generator"] = generator_module


def post_stream(api, monkeypatch, fake_stream):
    monkeypatch.setattr(api, "rag_chat_stream", fake_stream)
    client = TestClient(api.app, raise_server_exceptions=False)
    return client.post("/chat/stream", json={"session_id": "s1", "query": "hello"})


def lines(response):
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_endpoint_sends_one_json_event_per_line(api, monkeypatch):
    def fake(query, session_id):
        assert (query, session_id) == ("hello", "s1")
        yield {"type": "token", "text": "Hi"}
        yield {"type": "done", "answer": "Hi", "sources": [], "citations": [], "timings": {}}

    response = post_stream(api, monkeypatch, fake)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = lines(response)
    assert [e["type"] for e in events] == ["token", "done"]


def test_endpoint_reports_a_midstream_failure_as_a_generic_error_event(api, monkeypatch):
    def fake(query, session_id):
        yield {"type": "token", "text": "Hi"}
        raise RuntimeError("secret internal detail")

    events = lines(post_stream(api, monkeypatch, fake))
    assert events[-1] == {"type": "error", "message": "Chat failed due to an internal error."}
    assert "secret" not in json.dumps(events)


def test_endpoint_value_error_message_is_passed_on(api, monkeypatch):
    def fake(query, session_id):
        raise ValueError("Query must not be empty.")
        yield  # makes this a generator

    events = lines(post_stream(api, monkeypatch, fake))
    assert events == [{"type": "error", "message": "Query must not be empty."}]


def test_chat_stream_is_allowed_by_cors(api):
    client = TestClient(api.app)
    response = client.options(
        "/chat/stream",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
