import numpy as np
import pytest

from app.embeddings.cache import CachedEmbeddings, EmbeddingCache, make_key
from app.vectordb import vector_store
from app.vectordb.vector_store import VectorStoreManager as V


class CountingModel:
    """Deterministic fake: a vector derived from the text; records calls."""

    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return self._vec(text)

    @staticmethod
    def _vec(text):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.random(8)
        return (v / np.linalg.norm(v)).tolist()


@pytest.fixture
def cache(tmp_path):
    c = EmbeddingCache(tmp_path / "cache" / "emb.sqlite")
    yield c
    c.close()


def cached(inner, cache, backend="onnx", model="m"):
    return CachedEmbeddings(inner, model, backend, cache)


def test_miss_then_hit(cache):
    inner = CountingModel()
    model = cached(inner, cache)

    first = model.embed_documents(["a", "b"])
    second = model.embed_documents(["a", "b"])

    assert inner.document_calls == [["a", "b"]]          # second call embedded nothing
    assert first == second
    assert (model.hits, model.misses) == (2, 2)


def test_mixed_batch_embeds_only_misses_and_keeps_order(cache):
    inner = CountingModel()
    model = cached(inner, cache)
    model.embed_documents(["b"])

    vectors = model.embed_documents(["a", "b", "c"])

    assert inner.document_calls[1] == ["a", "c"]
    assert vectors[1] == model.embed_documents(["b"])[0]
    assert vectors[0] != vectors[2]


def test_duplicate_texts_in_one_call_are_embedded_once(cache):
    inner = CountingModel()

    vectors = cached(inner, cache).embed_documents(["x", "y", "x", "x"])

    assert inner.document_calls == [["x", "y"]]
    assert vectors[0] == vectors[2] == vectors[3]
    assert len(vectors) == 4


def test_cached_vectors_equal_fresh_vectors_exactly(cache):
    model = cached(CountingModel(), cache)

    fresh = model.embed_documents(["text"])
    from_cache = model.embed_documents(["text"])

    assert fresh == from_cache        # both are the float32-rounded values


def test_vectors_are_stored_as_float32(cache):
    cached(CountingModel(), cache).embed_documents(["t"])

    key = make_key("m", "onnx", "t")
    blob = cache._db.execute("SELECT vec FROM vectors WHERE key=?", (key,)).fetchone()[0]

    assert len(blob) == 8 * 4


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "emb.sqlite"
    first = EmbeddingCache(path)
    cached(CountingModel(), first).embed_documents(["persisted"])
    first.close()

    inner = CountingModel()
    second = EmbeddingCache(path)
    cached(inner, second).embed_documents(["persisted"])
    second.close()

    assert inner.document_calls == []


def test_key_depends_on_model_backend_and_exact_text():
    base = make_key("m", "onnx", "text")

    assert make_key("m", "onnx", "text") == base
    assert make_key("other", "onnx", "text") != base
    assert make_key("m", "torch", "text") != base
    assert make_key("m", "onnx", "text ") != base
    assert make_key("m", "onnx", "Document: a.pdf, page 1\n\ntext") != base     # header is part of the key
    assert make_key("ab", "c", "t") != make_key("a", "bc", "t")                # no field-boundary collisions


def test_a_different_backend_does_not_hit_the_cache(cache):
    inner = CountingModel()
    cached(inner, cache, backend="torch").embed_documents(["t"])

    cached(inner, cache, backend="onnx").embed_documents(["t"])

    assert len(inner.document_calls) == 2


def test_queries_pass_through_and_are_not_cached(cache):
    inner = CountingModel()
    model = cached(inner, cache)

    model.embed_query("q")
    model.embed_query("q")

    assert inner.query_calls == ["q", "q"]


def test_large_batches_work_past_the_sqlite_variable_limit(cache):
    inner = CountingModel()
    texts = [f"text {i}" for i in range(1300)]

    model = cached(inner, cache)
    model.embed_documents(texts)
    model.embed_documents(texts)

    assert len(inner.document_calls) == 1


def test_upsert_chunks_second_ingest_embeds_nothing(monkeypatch, cache):
    """The cache is used inside the embedding step of upsert_chunks."""
    from qdrant_client import QdrantClient

    from tests.test_vector_store import FakeSparse, chunks

    inner = CountingModel()
    monkeypatch.setattr(V, "_client", QdrantClient(":memory:"))
    monkeypatch.setattr(V, "_dense_model", cached(inner, cache))
    monkeypatch.setattr(V, "_sparse_model", FakeSparse())
    docs = chunks("a.pdf", [f"chunk {i}" for i in range(300)])

    V.upsert_chunks(docs)
    first_pass_texts = sum(len(c) for c in inner.document_calls)
    V.upsert_chunks(docs)

    assert first_pass_texts == 300
    assert sum(len(c) for c in inner.document_calls) == 300     # nothing embedded the second time


def test_dense_model_is_wrapped_when_enabled_and_not_when_disabled(monkeypatch, tmp_path):
    inner = CountingModel()
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: inner)
    monkeypatch.setattr(vector_store, "EMBEDDING_CACHE_PATH", str(tmp_path / "e.sqlite"))

    monkeypatch.setattr(V, "_dense_model", None)
    monkeypatch.setattr(vector_store, "EMBEDDING_CACHE_ENABLED", True)
    assert isinstance(V._dense(), CachedEmbeddings)

    monkeypatch.setattr(V, "_dense_model", None)
    monkeypatch.setattr(vector_store, "EMBEDDING_CACHE_ENABLED", False)
    assert V._dense() is inner
    V._dense_model = None
