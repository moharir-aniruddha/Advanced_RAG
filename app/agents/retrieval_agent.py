import time

from app.config import (
    MIN_RELEVANCE_SCORE
)
from app.observability.logger import (
    logger
)

class RetrievalAgent:

    def __init__(
            self,
            retriever,
            reranker,
            query_rewriter
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.query_rewriter = query_rewriter

    def run_agentic_retrieval(
            self,
            query,
            chat_history
    ):
        """
        Returns a dict:
        {
            "status": "ok" | "empty_kb" | "low_confidence",
            "docs": [(doc, score)],
            "queries": [...],
            "timings": {"rewrite_ms", "retrieve_ms", "rerank_ms"}
        }
        """
        timings = {"rewrite_ms": 0.0, "retrieve_ms": 0.0, "rerank_ms": 0.0}

        t0 = time.time()
        rewritten_queries = self.query_rewriter.rewrite(
            query,
            chat_history
        )
        timings["rewrite_ms"] = round((time.time() - t0) * 1000, 2)

        logger.info(f"Agent Sub-Queries: {rewritten_queries}")

        # Search with the original query AND every sub-query -- the original
        # phrasing can retrieve chunks a narrower sub-query misses, and vice
        # versa.
        all_queries = list(dict.fromkeys([query, *rewritten_queries]))

        t0 = time.time()
        all_retrieved_docs = []
        for q in all_queries:
            all_retrieved_docs.extend(self.retriever.retrieve(q))
        timings["retrieve_ms"] = round((time.time() - t0) * 1000, 2)

        # Dedupe by (source, chunk_index) -- a chunk's stable identity in
        # Qdrant -- instead of raw text, which could coincidentally repeat.
        unique_docs = []
        seen = set()
        for doc in all_retrieved_docs:
            key = (doc.metadata.get("source"), doc.metadata.get("chunk_index"))
            if key not in seen:
                unique_docs.append(doc)
                seen.add(key)

        if not unique_docs:
            logger.info("No documents found in database.")
            return {
                "status": "empty_kb",
                "docs": [],
                "queries": all_queries,
                "timings": timings,
            }

        t0 = time.time()
        scored_docs = self.reranker.rerank(all_queries, unique_docs)
        timings["rerank_ms"] = round((time.time() - t0) * 1000, 2)

        best_score = scored_docs[0][1]
        status = "ok" if best_score >= MIN_RELEVANCE_SCORE else "low_confidence"

        logger.info(f"Retrieval status: {status} (best score: {best_score})")

        return {
            "status": status,
            "docs": scored_docs,
            "queries": all_queries,
            "timings": timings,
        }
