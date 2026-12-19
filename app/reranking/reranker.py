from sentence_transformers import CrossEncoder

from app.config import (
    RERANKER_MODEL,
    FINAL_TOP_K
)

from app.observability.logger import (
    logger
)


class Reranker:

    def __init__(self):

        self.model = CrossEncoder(
            RERANKER_MODEL
        )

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
