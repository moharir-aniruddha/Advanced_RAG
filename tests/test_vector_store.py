import threading
import types
from typing import ClassVar

import numpy as np
import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from app.config import QDRANT_COLLECTION
from app.vectordb import vector_store
from app.vectordb.vector_store import VectorStoreManager as V


class FakeDense:
    def __init__(self):
        self.calls = 0

    def embed_query(self, text):
        return [0.1] * 4

    def embed_documents(self, texts):
        self.calls += 1
        return [[0.1] * 4 for _ in texts]


class FakeSparse:
    def embed(self, texts):
        return [
            types.SimpleNamespace(indices=np.array([1, 2]), values=np.array([1.0, 1.0]))
            for _ in texts
        ]


class FlakyClient:
    """Delegates to a real in-memory client but fails the nth upsert call."""

    def __init__(self, inner, fail_on_upsert):
        self._inner = inner
        self._fail_on = fail_on_upsert
        self.upsert_calls = 0

    def upsert(self, **kwargs):
        self.upsert_calls += 1
        if self.upsert_calls == self._fail_on:
            raise RuntimeError("connection reset")
        return self._inner.upsert(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture
def store(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(V, "_client", client)
    monkeypatch.setattr(V, "_dense_model", FakeDense())
    monkeypatch.setattr(V, "_sparse_model", FakeSparse())
    return client


def chunks(source, texts, **extra):
    return [Document(page_content=t, metadata={"source": source, **extra}) for t in texts]


def stored(client, source=None):
    points, _ = client.scroll(QDRANT_COLLECTION, limit=1000, with_payload=True, with_vectors=False)
    rows = [p.payload for p in points if source is None or p.payload["source"] == source]
    return sorted(rows, key=lambda r: (r["source"], r["chunk_index"]))


def test_payload_keeps_metadata_and_adds_index_and_token(store):
    docs = chunks("a.pdf", ["one", "two"], source_type="pdf", page=3, doc_id="abc")

    assert V.upsert_chunks(docs) == 2

    rows = stored(store)
    assert [r["chunk_index"] for r in rows] == [0, 1]
    assert {r["source_type"] for r in rows} == {"pdf"}
    assert {r["page"] for r in rows} == {3}
    assert {r["doc_id"] for r in rows} == {"abc"}
    assert len({r["ingest_token"] for r in rows}) == 1


def test_reupload_replaces_old_version_completely(store):
    V.upsert_chunks(chunks("a.pdf", ["old 1", "old 2", "old 3"]))
    V.upsert_chunks(chunks("a.pdf", ["new 1", "new 2"]))

    assert [r["text"] for r in stored(store)] == ["new 1", "new 2"]


def test_other_sources_untouched_by_a_replace(store):
    V.upsert_chunks(chunks("keep.pdf", ["keep me"]))
    V.upsert_chunks(chunks("a.pdf", ["old"]))
    V.upsert_chunks(chunks("a.pdf", ["new"]))

    assert [r["text"] for r in stored(store, "keep.pdf")] == ["keep me"]
    assert [r["text"] for r in stored(store, "a.pdf")] == ["new"]


def test_points_from_before_ingest_tokens_are_replaced_too(store):
    # A collection written by the previous version: stable ids, no ingest_token.
    V.ensure_collection()
    V.upsert_chunks(chunks("a.pdf", ["x"]))
    legacy = store.scroll(QDRANT_COLLECTION, limit=10, with_vectors=True, with_payload=True)[0][0]
    payload = {k: v for k, v in legacy.payload.items() if k != "ingest_token"}
    store.delete_collection(QDRANT_COLLECTION)
    V.ensure_collection()
    store.upsert(QDRANT_COLLECTION, points=[
        vector_store.models.PointStruct(
            id="00000000-0000-0000-0000-000000000001", vector=legacy.vector, payload=payload)
    ])

    V.upsert_chunks(chunks("a.pdf", ["fresh"]))

    assert [r["text"] for r in stored(store)] == ["fresh"]


def test_upsert_failure_midway_keeps_old_document_intact(store, monkeypatch):
    old = [f"old {i}" for i in range(70)]
    V.upsert_chunks(chunks("a.pdf", old, doc_id="old"))
    before = stored(store)

    flaky = FlakyClient(store, fail_on_upsert=2)
    monkeypatch.setattr(V, "_client", flaky)

    new = [f"new {i}" for i in range(70)]
    with pytest.raises(RuntimeError, match="connection reset"):
        V.upsert_chunks(chunks("a.pdf", new, doc_id="new"))

    after = stored(store)
    assert flaky.upsert_calls == 2           # batch 1 landed, batch 2 failed
    assert after == before                    # old doc fully intact, nothing half-written
    assert {r["doc_id"] for r in after} == {"old"}


def test_failure_on_first_ingest_leaves_nothing_behind(store, monkeypatch):
    monkeypatch.setattr(V, "_client", FlakyClient(store, fail_on_upsert=2))

    with pytest.raises(RuntimeError):
        V.upsert_chunks(chunks("a.pdf", [f"t{i}" for i in range(70)]))

    assert stored(store) == []


def test_embedding_failure_touches_nothing(store, monkeypatch):
    V.upsert_chunks(chunks("a.pdf", ["old"]))
    before = stored(store)

    def boom(texts):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(V._dense_model, "embed_documents", boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        V.upsert_chunks(chunks("a.pdf", ["new"]))

    assert stored(store) == before


def test_upserts_use_batches_of_32(store, monkeypatch):
    flaky = FlakyClient(store, fail_on_upsert=0)
    monkeypatch.setattr(V, "_client", flaky)

    V.upsert_chunks(chunks("a.pdf", [f"t{i}" for i in range(70)]))

    assert vector_store.UPSERT_BATCH_SIZE == 32
    assert flaky.upsert_calls == 3            # 32 + 32 + 6


def test_client_is_created_with_configured_timeout(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(V, "_client", None)
    monkeypatch.setattr(vector_store, "QDRANT_URL", "https://example.invalid")
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "k")
    monkeypatch.setattr(vector_store, "QDRANT_TIMEOUT", 60)
    monkeypatch.setattr(vector_store, "QdrantClient", Recorder)

    V.client()

    assert seen["timeout"] == 60
    monkeypatch.setattr(V, "_client", None)


# --- Task 2: overlapped pipeline, progress, gRPC -----------------------------


class RecordingDense(FakeDense):
    def __init__(self):
        super().__init__()
        self.group_sizes = []

    def embed_documents(self, texts):
        self.group_sizes.append(len(texts))
        return super().embed_documents(texts)


def test_embeds_in_groups_of_256(store, monkeypatch):
    dense = RecordingDense()
    monkeypatch.setattr(V, "_dense_model", dense)

    V.upsert_chunks(chunks("a.pdf", [f"t{i}" for i in range(600)]))

    assert dense.group_sizes == [256, 256, 88]
    assert len(stored(store)) == 600


def test_chunk_indexes_are_global_across_groups(store):
    V.upsert_chunks(chunks("a.pdf", [f"t{i}" for i in range(600)]))

    rows = stored(store)
    assert [r["chunk_index"] for r in rows] == list(range(600))
    assert rows[300]["text"] == "t300"


def test_upload_of_one_group_overlaps_embedding_of_the_next(store, monkeypatch):
    first_upload_seen = threading.Event()
    result = {}

    class OverlapDense(FakeDense):
        def embed_documents(self, texts):
            self.calls += 1
            if self.calls == 2:
                # Sequential code would reach here before any upsert and time out.
                result["upload_started_before_group_2_finished"] = first_upload_seen.wait(timeout=5)
            return [[0.1] * 4 for _ in texts]

    class SignalClient(FlakyClient):
        def upsert(self, **kwargs):
            first_upload_seen.set()
            return super().upsert(**kwargs)

    monkeypatch.setattr(V, "_dense_model", OverlapDense())
    monkeypatch.setattr(V, "_client", SignalClient(store, fail_on_upsert=0))

    V.upsert_chunks(chunks("a.pdf", [f"t{i}" for i in range(600)]))

    assert result["upload_started_before_group_2_finished"] is True


def test_upload_failure_in_a_later_group_stops_and_keeps_old_document(store, monkeypatch):
    V.upsert_chunks(chunks("a.pdf", [f"old {i}" for i in range(40)], doc_id="old"))
    before = stored(store)
    threads_before = threading.active_count()

    # 8 batches per 256-chunk group; fail well inside group 2.
    flaky = FlakyClient(store, fail_on_upsert=10)
    monkeypatch.setattr(V, "_client", flaky)

    with pytest.raises(RuntimeError, match="connection reset"):
        V.upsert_chunks(chunks("a.pdf", [f"new {i}" for i in range(900)], doc_id="new"))

    assert stored(store) == before
    assert threading.active_count() == threads_before     # upload thread did not leak


def test_embedding_failure_in_a_later_group_stops_and_keeps_old_document(store, monkeypatch):
    V.upsert_chunks(chunks("a.pdf", [f"old {i}" for i in range(40)], doc_id="old"))
    before = stored(store)
    threads_before = threading.active_count()

    class FailingDense(FakeDense):
        def embed_documents(self, texts):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("out of memory")
            return super().embed_documents(texts)

    monkeypatch.setattr(V, "_dense_model", FailingDense())

    with pytest.raises(RuntimeError, match="out of memory"):
        V.upsert_chunks(chunks("a.pdf", [f"new {i}" for i in range(900)], doc_id="new"))

    assert stored(store) == before
    assert threading.active_count() == threads_before


def test_progress_reports_storing_then_finalizing(store):
    events = []

    V.upsert_chunks(
        chunks("a.pdf", [f"t{i}" for i in range(100)]),
        progress=lambda stage, done, total: events.append((stage, done, total)),
    )

    storing = [e for e in events if e[0] == "storing"]
    assert [e[1] for e in storing] == [32, 64, 96, 100]       # one per batch of 32
    assert {e[2] for e in events} == {100}
    assert events[-1] == ("finalizing", 100, 100)


def test_progress_is_cumulative_across_sources(store):
    events = []
    docs = chunks("a.pdf", ["a1", "a2"]) + chunks("b.pdf", ["b1", "b2", "b3"])

    V.upsert_chunks(docs, progress=lambda s, d, t: events.append((s, d, t)))

    assert [e for e in events if e[0] == "storing"][-1] == ("storing", 5, 5)


def test_a_failing_progress_callback_does_not_break_the_ingest(store):
    def broken(stage, done, total):
        raise RuntimeError("ui exploded")

    assert V.upsert_chunks(chunks("a.pdf", ["x", "y"]), progress=broken) == 2
    assert len(stored(store)) == 2


class FakeQdrantClient:
    """Records constructor kwargs; the gRPC variant can be made to fail."""
    instances: ClassVar[list] = []
    grpc_works = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeQdrantClient.instances.append(self)

    def get_collections(self):
        if self.kwargs.get("prefer_grpc") and not FakeQdrantClient.grpc_works:
            raise ConnectionError("StatusCode.UNAVAILABLE")
        return []


@pytest.fixture
def fake_qdrant(monkeypatch):
    FakeQdrantClient.instances = []
    FakeQdrantClient.grpc_works = True
    monkeypatch.setattr(V, "_client", None)
    monkeypatch.setattr(vector_store, "QDRANT_URL", "https://example.invalid")
    monkeypatch.setattr(vector_store, "QDRANT_API_KEY", "k")
    monkeypatch.setattr(vector_store, "QdrantClient", FakeQdrantClient)
    yield FakeQdrantClient
    V._client = None


def test_grpc_is_used_when_enabled_and_reachable(fake_qdrant, monkeypatch):
    monkeypatch.setattr(vector_store, "QDRANT_PREFER_GRPC", True)

    client = V.client()

    assert client.kwargs["prefer_grpc"] is True
    assert len(fake_qdrant.instances) == 1


def test_falls_back_to_rest_with_a_warning_when_grpc_fails(fake_qdrant, monkeypatch):
    monkeypatch.setattr(vector_store, "QDRANT_PREFER_GRPC", True)
    fake_qdrant.grpc_works = False
    warnings = []
    monkeypatch.setattr(vector_store.logger, "warning", warnings.append)

    client = V.client()

    assert not client.kwargs.get("prefer_grpc")
    assert client.kwargs["timeout"] == vector_store.QDRANT_TIMEOUT
    assert len(warnings) == 1 and "6334" in warnings[0] and "REST" in warnings[0]


def test_rest_only_when_grpc_disabled(fake_qdrant, monkeypatch):
    monkeypatch.setattr(vector_store, "QDRANT_PREFER_GRPC", False)

    client = V.client()

    assert not client.kwargs.get("prefer_grpc")
    assert len(fake_qdrant.instances) == 1


@pytest.mark.parametrize("raw, expected", [
    (None, True), ("true", True), ("1", True), ("false", False), ("0", False), ("no", False),
])
def test_prefer_grpc_env_parsing(monkeypatch, raw, expected):
    import importlib

    from app import config

    if raw is None:
        monkeypatch.delenv("QDRANT_PREFER_GRPC", raising=False)
    else:
        monkeypatch.setenv("QDRANT_PREFER_GRPC", raw)
    try:
        assert importlib.reload(config).QDRANT_PREFER_GRPC is expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)
