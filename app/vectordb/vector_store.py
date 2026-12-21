import uuid
from typing import List, Optional

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding

from app.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    VECTOR_TOP_K,
    BM25_TOP_K,
    FUSION_TOP_K,
)
from app.embeddings.embedding_model import get_embedding_model
from app.observability.logger import logger

SPARSE_MODEL_NAME = "Qdrant/bm25"
UPSERT_BATCH_SIZE = 64
SCROLL_BATCH_SIZE = 256


class VectorStoreManager:
    """Qdrant-backed vector store: dense (semantic) + sparse (BM25) vectors,
    fused at query time with Reciprocal Rank Fusion. Client and models are
    cached as class-level singletons so they are only ever loaded once."""

    _client: Optional[QdrantClient] = None
    _dense_model = None
    _sparse_model = None

    @classmethod
    def client(cls) -> QdrantClient:
        if cls._client is None:
            if not QDRANT_URL or not QDRANT_API_KEY:
                raise ValueError(
                    "QDRANT_URL and QDRANT_API_KEY are not set. Add them to your "
                    ".env file (see .env.example) before using the vector store."
                )
            cls._client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        return cls._client

    @classmethod
    def _dense(cls):
        if cls._dense_model is None:
            cls._dense_model = get_embedding_model()
        return cls._dense_model

    @classmethod
    def _sparse(cls):
        if cls._sparse_model is None:
            cls._sparse_model = SparseTextEmbedding(SPARSE_MODEL_NAME)
        return cls._sparse_model

    @staticmethod
    def _to_sparse_vector(embedding) -> models.SparseVector:
        return models.SparseVector(
            indices=embedding.indices.tolist(),
            values=embedding.values.tolist(),
        )

    @classmethod
    def ensure_collection(cls):
        client = cls.client()
        if client.collection_exists(QDRANT_COLLECTION):
            return

        dim = len(cls._dense().embed_query("dimension probe"))

        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        try:
            client.create_payload_index(
                collection_name=QDRANT_COLLECTION,
                field_name="source",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception as e:
            logger.warning(f"VectorStoreManager: could not create payload index on 'source': {e}")

    @classmethod
    def upsert_chunks(cls, chunks) -> int:
        """Embeds and stores chunks, grouped by source. Each source's old
        chunks are deleted first, so re-ingesting a URL replaces rather than
        duplicates its content."""
        if not chunks:
            return 0

        cls.ensure_collection()
        client = cls.client()

        by_source = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "Unknown")
            by_source.setdefault(source, []).append(chunk)

        total_upserted = 0
        for source, source_chunks in by_source.items():
            cls.delete_source(source)

            texts = [chunk.page_content for chunk in source_chunks]
            dense_vectors = cls._dense().embed_documents(texts)
            sparse_embeddings = list(cls._sparse().embed(texts))

            points = []
            for chunk_index, (chunk, dense_vec, sparse_emb) in enumerate(
                zip(source_chunks, dense_vectors, sparse_embeddings)
            ):
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{chunk_index}"))
                payload = {
                    **chunk.metadata,
                    "source": source,
                    "chunk_index": chunk_index,
                    "text": chunk.page_content,
                }
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": dense_vec,
                            "bm25": cls._to_sparse_vector(sparse_emb),
                        },
                        payload=payload,
                    )
                )

            for batch_start in range(0, len(points), UPSERT_BATCH_SIZE):
                batch = points[batch_start:batch_start + UPSERT_BATCH_SIZE]
                client.upsert(collection_name=QDRANT_COLLECTION, points=batch, wait=True)

            total_upserted += len(points)

        return total_upserted

    @classmethod
    def delete_source(cls, source):
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                )
            ),
            wait=True,
        )

    @classmethod
    def get_source_doc_id(cls, source):
        """doc_id stored for a source's chunks, or None if the source is not
        stored (or its chunks carry no doc_id, e.g. URLs)."""
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return None
        points, _ = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            ),
            with_payload=["doc_id"],
            with_vectors=False,
            limit=1,
        )
        if not points:
            return None
        return (points[0].payload or {}).get("doc_id")

    @classmethod
    def clear_database(cls):
        client = cls.client()
        if client.collection_exists(QDRANT_COLLECTION):
            client.delete_collection(QDRANT_COLLECTION)
        cls.ensure_collection()

    @classmethod
    def search(cls, query, limit=None) -> List[Document]:
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return []

        dense_vec = cls._dense().embed_query(query)
        sparse_vec = cls._to_sparse_vector(next(cls._sparse().query_embed(query)))

        results = client.query_points(
            collection_name=QDRANT_COLLECTION,
            prefetch=[
                models.Prefetch(query=dense_vec, using="dense", limit=VECTOR_TOP_K),
                models.Prefetch(query=sparse_vec, using="bm25", limit=BM25_TOP_K),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit or FUSION_TOP_K,
            with_payload=True,
        )

        documents = []
        for point in results.points:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            documents.append(Document(page_content=text, metadata=payload))

        return documents

    @classmethod
    def count(cls) -> int:
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return 0
        return client.count(QDRANT_COLLECTION, exact=True).count

    @classmethod
    def list_sources(cls) -> List[str]:
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return []

        sources = set()
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                with_payload=["source"],
                with_vectors=False,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
            )
            for point in points:
                source = (point.payload or {}).get("source")
                if source:
                    sources.add(source)
            if offset is None:
                break

        return sorted(sources)

    @classmethod
    def list_documents(cls) -> List[dict]:
        """Every stored source with its source_type, sorted by source. Chunks
        without a source_type (URLs) are reported as "url"."""
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return []

        documents = {}
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                with_payload=["source", "source_type"],
                with_vectors=False,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                source = payload.get("source")
                if source:
                    documents[source] = payload.get("source_type") or "url"
            if offset is None:
                break

        return [{"source": s, "source_type": documents[s]} for s in sorted(documents)]
