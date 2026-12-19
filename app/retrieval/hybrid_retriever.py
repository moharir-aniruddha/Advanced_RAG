from app.vectordb.vector_store import VectorStoreManager


class HybridRetriever:
    """Thin wrapper around VectorStoreManager's Qdrant-side fusion of dense
    (semantic) and sparse (BM25) search, kept so the agentic retrieval loop
    can depend on a stable retrieve() interface."""

    def retrieve(self, query):
        return VectorStoreManager.search(query)
