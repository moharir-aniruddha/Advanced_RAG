from app.config import (
    FINAL_TOP_K,
    RERANKER_BACKEND,
    RERANKER_MODEL,
    RERANKER_ONNX_MODEL,
)
from app.observability.logger import logger

BACKENDS = ("torch", "onnx")


class OnnxCrossEncoder:
    """The same cross-encoder as sentence_transformers.CrossEncoder, run by fastembed's ONNX runtime.
    It has the same predict() as CrossEncoder: a list of (query, text) pairs in, one raw score per
    pair out (no sigmoid), so the rest of the app, and the relevance gate, are unchanged."""

    def __init__(self, model_name, threads=None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name, threads=threads)

    def predict(self, pairs):
        return [float(score) for score in self._model.rerank_pairs(list(pairs))]


def get_cross_encoder(backend=None):
    backend = (backend or RERANKER_BACKEND).lower()

    if backend == "torch":
        # Imported only here: importing sentence-transformers loads torch, which costs a lot of memory.
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "RERANKER_BACKEND=torch needs sentence-transformers. Install it with "
                "'pip install -r requirements-torch.txt', or use RERANKER_BACKEND=onnx."
            ) from error

        return CrossEncoder(RERANKER_MODEL)
    if backend == "onnx":
        return OnnxCrossEncoder(RERANKER_ONNX_MODEL)

    raise ValueError(f"Unknown RERANKER_BACKEND '{backend}'. Use one of: {', '.join(BACKENDS)}.")


class Reranker:

    def __init__(self, backend=None):

        self.model = get_cross_encoder(backend)

    def rerank(self, queries, documents):
        """
        Scores every document against every query in `queries` (the original
        query plus each sub-query). A chunk fetched by one sub-query can
        score poorly against the broader original query text even when it's
        exactly the right chunk, so each document's final score is the BEST
        (max) score it gets across all queries -- it only needs to match one
        of them well.

        Returns a list of (doc, best_score) tuples, sorted by best_score
        descending, truncated to FINAL_TOP_K.
        """
        if not documents:
            return []

        pairs = []
        pair_queries = []
        for doc in documents:
            for q in queries:
                pairs.append((q, doc.page_content))
                pair_queries.append(q)

        scores = self.model.predict(pairs)

        best_score = [float("-inf")] * len(documents)
        best_query = [None] * len(documents)

        for i, score in enumerate(scores):
            doc_idx = i // len(queries)
            if score > best_score[doc_idx]:
                best_score[doc_idx] = score
                best_query[doc_idx] = pair_queries[i]

        scored = list(zip(documents, best_score, best_query))

        scored.sort(
            key=lambda x: x[1],
            reverse=True
        )

        top_preview = ", ".join(
            f"{float(score):.4f} (query: '{q}')"
            for _, score, q in scored[:3]
        )
        logger.info(f"Reranker top scores: {top_preview}")

        top_k = scored[:FINAL_TOP_K]
        return [(doc, score) for doc, score, _ in top_k]
