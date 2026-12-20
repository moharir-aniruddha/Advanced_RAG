"""Shared fakes. No test may reach Groq or Qdrant, or load a model."""
import logging
import os

# Set before any app import: load_dotenv() never overrides existing variables,
# so real credentials in a local .env are not picked up.
os.environ.update(
    QDRANT_URL="http://qdrant.invalid",
    QDRANT_API_KEY="test",
    GROQ_API_KEY="test",
    QDRANT_COLLECTION="test_collection",
    HF_HUB_OFFLINE="1",
)
# Keeps app.observability.logger from writing test noise into logs/.
logging.getLogger().addHandler(logging.NullHandler())

import pytest  # noqa: E402

from app.embeddings import embedding_model  # noqa: E402
from app.reranking import reranker  # noqa: E402
from app.vectordb import vector_store  # noqa: E402


def _no_models(*args, **kwargs):
    raise AssertionError("A test tried to load a real model; use a fake instead.")


@pytest.fixture(autouse=True)
def block_external_services(monkeypatch):
    monkeypatch.setattr(reranker, "CrossEncoder", _no_models)
    monkeypatch.setattr(embedding_model, "HuggingFaceEmbeddings", _no_models)
    monkeypatch.setattr(vector_store, "SparseTextEmbedding", _no_models)
    monkeypatch.setattr(vector_store, "QdrantClient", _no_models)
    for name in ("_client", "_dense_model", "_sparse_model"):
        monkeypatch.setattr(vector_store.VectorStoreManager, name, None)
