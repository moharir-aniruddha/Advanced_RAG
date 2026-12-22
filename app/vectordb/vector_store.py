import queue
import threading
import uuid
from typing import List, Optional

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding

from app.config import (
    EMBEDDING_BACKEND,
    EMBEDDING_CACHE_ENABLED,
    EMBEDDING_CACHE_PATH,
    EMBEDDING_MODEL,
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_PREFER_GRPC,
    QDRANT_TIMEOUT,
    VECTOR_TOP_K,
    BM25_TOP_K,
    FUSION_TOP_K,
)
from app.embeddings.cache import CachedEmbeddings, EmbeddingCache
from app.embeddings.embedding_model import get_embedding_model
from app.observability.logger import logger

SPARSE_MODEL_NAME = "Qdrant/bm25"
UPSERT_BATCH_SIZE = 32
# Chunks embedded per group; each group is uploaded on a second thread while
# the next one is embedded. At most PIPELINE_QUEUE_GROUPS embedded groups wait
# for upload, which bounds memory.
EMBED_GROUP_SIZE = 256
PIPELINE_QUEUE_GROUPS = 2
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
            cls._client = cls._connect()
        return cls._client

    @classmethod
    def _connect(cls) -> QdrantClient:
        """gRPC first (if enabled), probing the connection so a blocked port
        6334 shows up now rather than in the middle of an upload; REST is the
        fallback."""
        if QDRANT_PREFER_GRPC:
            try:
                client = QdrantClient(
                    url=QDRANT_URL, api_key=QDRANT_API_KEY,
                    timeout=QDRANT_TIMEOUT, prefer_grpc=True,
                )
                client.get_collections()
                return client
            except Exception as e:  # noqa: BLE001 - any gRPC failure means fall back to REST
                logger.warning(
                    f"VectorStoreManager: gRPC connection to Qdrant failed ({type(e).__name__}); "
                    "falling back to REST. Is port 6334 reachable? Set QDRANT_PREFER_GRPC=false "
                    "to silence this."
                )
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)

    @classmethod
    def _dense(cls):
        if cls._dense_model is None:
            model = get_embedding_model()
            if EMBEDDING_CACHE_ENABLED:
                model = CachedEmbeddings(model, EMBEDDING_MODEL, EMBEDDING_BACKEND, EmbeddingCache(EMBEDDING_CACHE_PATH))
            cls._dense_model = model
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

        for field in ("source", "ingest_token"):
            try:
                client.create_payload_index(
                    collection_name=QDRANT_COLLECTION,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception as e:
                logger.warning(f"VectorStoreManager: could not create payload index on '{field}': {e}")

    @classmethod
    def upsert_chunks(cls, chunks, progress=None) -> int:
        """Embeds and stores chunks, grouped by source, replacing each source's
        previous version without ever leaving it deleted or half-replaced:

        1. embed in groups of EMBED_GROUP_SIZE, uploading each group on a
           second thread while the next one is embedded;
        2. new points get fresh ids tagged with an ingest_token;
        3. only after everything is stored, delete that source's points from
           earlier ingests.

        If embedding or uploading fails, the pipeline stops, the partial new
        points are removed, the error is raised, and the old version is intact.

        progress, if given, is called as progress(stage, chunks_done,
        chunks_total) with stage "storing" after each uploaded batch and
        "finalizing" before the old version is removed."""
        if not chunks:
            return 0

        cls.ensure_collection()
        client = cls.client()

        by_source = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "Unknown")
            by_source.setdefault(source, []).append(chunk)

        grand_total = len(chunks)
        done_before = 0
        for source, source_chunks in by_source.items():
            cls._replace_source(client, source, source_chunks, progress, done_before, grand_total)
            done_before += len(source_chunks)

        return grand_total

    @staticmethod
    def _report(progress, stage, done, total):
        if progress is None:
            return
        try:
            progress(stage, done, total)
        except Exception as e:  # noqa: BLE001 - a broken callback must not abort the ingest
            logger.warning(f"VectorStoreManager: progress callback failed: {e}")

    @classmethod
    def _embed_group(cls, source, ingest_token, first_index, group):
        texts = [chunk.page_content for chunk in group]
        dense_vectors = cls._dense().embed_documents(texts)
        sparse_embeddings = list(cls._sparse().embed(texts))

        points = []
        for offset, (chunk, dense_vec, sparse_emb) in enumerate(
            zip(group, dense_vectors, sparse_embeddings)
        ):
            chunk_index = first_index + offset
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{ingest_token}#{chunk_index}"))
            payload = {
                **chunk.metadata,
                "source": source,
                "chunk_index": chunk_index,
                "ingest_token": ingest_token,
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
        return points

    @classmethod
    def _replace_source(cls, client, source, source_chunks, progress=None, done_before=0, grand_total=None):
        ingest_token = uuid.uuid4().hex
        total = len(source_chunks)
        grand_total = grand_total or total

        pending = queue.Queue(maxsize=PIPELINE_QUEUE_GROUPS)
        errors = []
        stop = threading.Event()
        uploaded = [0]
        end_of_groups = object()

        def uploader():
            try:
                while True:
                    points = pending.get()
                    if points is end_of_groups:
                        return
                    if stop.is_set():
                        continue  # a failure elsewhere: drain without uploading
                    for start in range(0, len(points), UPSERT_BATCH_SIZE):
                        batch = points[start:start + UPSERT_BATCH_SIZE]
                        client.upsert(collection_name=QDRANT_COLLECTION, points=batch, wait=True)
                        uploaded[0] += len(batch)
                        cls._report(progress, "storing", done_before + uploaded[0], grand_total)
                        if stop.is_set():
                            break
            except BaseException as e:  # noqa: BLE001 - carry any failure across threads, then re-raise
                errors.append(e)
                stop.set()

        upload_thread = threading.Thread(target=uploader, name="qdrant-upload", daemon=True)

        def hand_over(item):
            """Blocks while the queue is full, but gives up if the uploader died."""
            while True:
                try:
                    pending.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    if not upload_thread.is_alive():
                        return False

        upload_thread.start()
        try:
            for first_index in range(0, total, EMBED_GROUP_SIZE):
                if stop.is_set():
                    break
                group = source_chunks[first_index:first_index + EMBED_GROUP_SIZE]
                points = cls._embed_group(source, ingest_token, first_index, group)
                if not hand_over(points):
                    break
        except BaseException as e:  # noqa: BLE001 - carry any failure across threads, then re-raise
            errors.append(e)
            stop.set()
        finally:
            hand_over(end_of_groups)
            upload_thread.join()

        if errors:
            cls._remove_points(client, source, ingest_token=ingest_token, rollback=True)
            raise errors[0]

        # Commit: the new version is fully stored, so the old one can go. Not
        # rolled back on failure -- the delete may have been applied server-side.
        cls._report(progress, "finalizing", done_before + total, grand_total)
        cls._remove_points(client, source, ingest_token=ingest_token, rollback=False)

    @classmethod
    def _remove_points(cls, client, source, ingest_token, rollback):
        """rollback=True removes this ingest's partial points (best effort, so
        the original error is the one that surfaces); rollback=False removes
        the source's points from every other ingest."""
        source_match = models.FieldCondition(key="source", match=models.MatchValue(value=source))
        token_match = models.FieldCondition(key="ingest_token", match=models.MatchValue(value=ingest_token))
        flt = models.Filter(must=[source_match, token_match]) if rollback else \
            models.Filter(must=[source_match], must_not=[token_match])
        try:
            client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=models.FilterSelector(filter=flt),
                wait=True,
            )
        except Exception as e:
            if not rollback:
                raise
            logger.error(f"VectorStoreManager: could not roll back partial ingest of '{source}': {e}")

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

    @staticmethod
    def _source_filter(source):
        return models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )

    @classmethod
    def get_source_ingest_info(cls, source):
        """{"doc_id", "ingest_config_hash"} stored on one of the source's
        chunks, or None if the source is not stored. Either value is None for
        chunks that don't carry it (URLs, or PDFs ingested before the skip rule)."""
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return None
        points, _ = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=cls._source_filter(source),
            with_payload=["doc_id", "ingest_config_hash"],
            with_vectors=False,
            limit=1,
        )
        if not points:
            return None
        payload = points[0].payload or {}
        return {"doc_id": payload.get("doc_id"), "ingest_config_hash": payload.get("ingest_config_hash")}

    @classmethod
    def count_source(cls, source) -> int:
        client = cls.client()
        if not client.collection_exists(QDRANT_COLLECTION):
            return 0
        return client.count(QDRANT_COLLECTION, count_filter=cls._source_filter(source), exact=True).count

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
