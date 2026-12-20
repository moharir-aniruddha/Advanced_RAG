from types import SimpleNamespace

import pytest
from qdrant_client import models

from app.vectordb.vector_store import VectorStoreManager


class Array(list):
    def tolist(self):
        return list(self)


class FakeClient:
    def __init__(self):
        self.request = None

    def collection_exists(self, name):
        return True

    def query_points(self, **request):
        self.request = request
        point = SimpleNamespace(payload={"text": "hello", "source": "s", "chunk_index": 0})
        return SimpleNamespace(points=[point])


class FakeDense:
    def embed_query(self, query):
        return [0.1, 0.2]


class FakeSparse:
    def query_embed(self, query):
        yield SimpleNamespace(indices=Array([1]), values=Array([1.0]))


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(VectorStoreManager, "_client", fake)
    monkeypatch.setattr(VectorStoreManager, "_dense_model", FakeDense())
    monkeypatch.setattr(VectorStoreManager, "_sparse_model", FakeSparse())
    return fake


def test_default_is_hybrid_rrf(client):
    docs = VectorStoreManager.search("q")

    assert [p.using for p in client.request["prefetch"]] == ["dense", "bm25"]
    assert client.request["query"].fusion == models.Fusion.RRF
    assert docs[0].page_content == "hello"
    assert docs[0].metadata == {"source": "s", "chunk_index": 0}


@pytest.mark.parametrize("mode", ["dense", "bm25"])
def test_single_modes_use_one_vector_and_no_fusion(client, mode):
    VectorStoreManager.search("q", limit=7, mode=mode)

    assert client.request["using"] == mode
    assert client.request["limit"] == 7
    assert "prefetch" not in client.request


def test_unknown_mode_is_rejected(client):
    with pytest.raises(ValueError, match="Unknown search mode"):
        VectorStoreManager.search("q", mode="sparse")
