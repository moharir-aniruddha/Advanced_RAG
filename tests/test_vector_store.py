import types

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
