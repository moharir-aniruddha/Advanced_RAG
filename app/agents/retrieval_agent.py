import re
import time

from app.config import (
    MIN_RELEVANCE_SCORE,
    REWRITE_SKIP_SCORE,
)
from app.observability.logger import (
    logger
)

# How many of the best first-search chunks the rewriter gets to see, and how much of each.
HINT_CHUNKS = 3
HINT_CHARS = 200

# A question in a chat with history is treated as a follow-up (always rewritten, whatever the
# search score) if it is very short or points back with a reference word or phrase.
FOLLOW_UP_MAX_WORDS = 3
FOLLOW_UP_WORDS = frozenset({
    "it", "its", "they", "them", "their", "theirs", "this", "that", "these", "those",
    "he", "she", "him", "her", "his", "above", "earlier", "previous", "former", "latter",
    "another", "other", "second", "third", "next",
})
FOLLOW_UP_PHRASES = ("what about", "how about", "the same", "and also", "go on", "tell me more")


def looks_like_follow_up(query, chat_history):
    """True if the question probably depends on the earlier chat. No LLM call.

    Only applies when there is chat history; the first question of a chat is never a follow-up.
    A false positive just costs one extra rewrite, so the rule is deliberately simple."""
    if not chat_history or not chat_history.strip():
        return False
    text = query.lower()
    words = re.findall(r"[a-z']+", text)
    if len(words) <= FOLLOW_UP_MAX_WORDS:
        return True
    if any(w in FOLLOW_UP_WORDS for w in words):
        return True
    return any(p in text for p in FOLLOW_UP_PHRASES)


def _snippet(doc):
    """Chunk text without the 'Document: ...' header, on one line, cut to HINT_CHARS."""
    text = doc.page_content
    if text.startswith("Document:") and "\n\n" in text:
        text = text.split("\n\n", 1)[1]
    text = " ".join(text.split())
    return text[:HINT_CHARS]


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

    @staticmethod
    def _unique(docs):
        """Dedupe by (source, chunk_index) -- a chunk's stable identity in
        Qdrant -- instead of raw text, which could coincidentally repeat."""
        unique, seen = [], set()
        for doc in docs:
            key = (doc.metadata.get("source"), doc.metadata.get("chunk_index"))
            if key not in seen:
                unique.append(doc)
                seen.add(key)
        return unique

    def run_agentic_retrieval(
            self,
            query,
            chat_history
    ):
        """
        1. Search with the user's exact query and rerank.
        2. If the best score is at least REWRITE_SKIP_SCORE (and the question is not
           a follow-up that needs the chat), use those results: no rewriter call.
        3. Otherwise the rewriter writes better queries (it sees the best snippets so
           far), those are searched too, and everything is reranked against the
           original query and the new ones together.

        Returns a dict:
        {
            "status": "ok" | "empty_kb" | "low_confidence",
            "docs": [(doc, score)],
            "queries": [...],
            "rewrote": bool,   # whether the query rewriter was called
            "timings": {"rewrite_ms", "retrieve_ms", "rerank_ms"}
        }
        """
        timings = {"rewrite_ms": 0.0, "retrieve_ms": 0.0, "rerank_ms": 0.0}

        t0 = time.time()
        docs = self._unique(self.retriever.retrieve(query))
        timings["retrieve_ms"] += (time.time() - t0) * 1000

        if not docs:
            logger.info("No documents found in database.")
            return self._result("empty_kb", [], [query], False, timings)

        t0 = time.time()
        scored_docs = self.reranker.rerank([query], docs)
        timings["rerank_ms"] += (time.time() - t0) * 1000

        all_queries = [query]
        rewrote = False
        first_best = scored_docs[0][1]
        follow_up = looks_like_follow_up(query, chat_history)

        if first_best >= REWRITE_SKIP_SCORE and not follow_up:
            logger.info(f"Exact query is confident (best score {first_best:.2f}); rewriter skipped.")
        else:
            reason = "follow-up question" if follow_up else f"weak first search (best score {first_best:.2f})"
            logger.info(f"Calling the query rewriter: {reason}.")
            rewrote = True
            hints = [_snippet(doc) for doc, _score in scored_docs[:HINT_CHUNKS]]

            t0 = time.time()
            try:
                suggested = self.query_rewriter.rewrite(query, chat_history, hints=hints)
            except Exception as e:  # keep the first search's results rather than fail the request
                logger.warning(f"Query rewriter failed ({e}); keeping the first search's results.")
                suggested = []
            timings["rewrite_ms"] += (time.time() - t0) * 1000

            original = query.strip().lower()
            new_queries = [q for q in dict.fromkeys(suggested) if q.strip().lower() != original]
            logger.info(f"Agent Sub-Queries: {new_queries}")

            if new_queries:
                t0 = time.time()
                extra_docs = []
                for q in new_queries:
                    extra_docs.extend(self.retriever.retrieve(q))
                timings["retrieve_ms"] += (time.time() - t0) * 1000

                merged = self._unique(docs + extra_docs)
                all_queries = [query, *new_queries]

                t0 = time.time()
                scored_docs = self.reranker.rerank(all_queries, merged)
                timings["rerank_ms"] += (time.time() - t0) * 1000

        best_score = scored_docs[0][1]
        status = "ok" if best_score >= MIN_RELEVANCE_SCORE else "low_confidence"

        logger.info(f"Retrieval status: {status} (best score: {best_score})")

        return self._result(status, scored_docs, all_queries, rewrote, timings)

    @staticmethod
    def _result(status, docs, queries, rewrote, timings):
        return {
            "status": status,
            "docs": docs,
            "queries": queries,
            "rewrote": rewrote,
            "timings": {k: round(v, 2) for k, v in timings.items()},
        }
