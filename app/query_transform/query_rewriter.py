import re
from typing import List

from pydantic import BaseModel, Field

from app.observability.logger import logger

MAX_SUB_QUERIES = 3
MAX_HISTORY_MESSAGES = 4

# ConversationMemory formats each message as "<role>: <content>\n"; a
# message's own content can contain newlines, so split on message
# boundaries (a line starting with a known role) rather than on every "\n".
_MESSAGE_BOUNDARY = re.compile(r"\n(?=(?:User|Assistant): )")


class SubQueries(BaseModel):
    queries: List[str] = Field(
        description="Optimized retrieval sub-queries derived from the user's question, at most 3."
    )


class QueryRewriter:

    def __init__(self, llm):
        self.llm = llm
        self.structured_llm = llm.with_structured_output(SubQueries)

    def rewrite(self, query: str, chat_history: str) -> List[str]:
        """
        Decomposes a user query into up to MAX_SUB_QUERIES sub-queries to
        ensure diverse retrieval across multiple documents. Falls back to
        the original query on any error or empty result.
        """
        recent_history = self._last_messages(chat_history, MAX_HISTORY_MESSAGES)

        prompt = f"""
You are a retrieval query optimizer for a Multi-Document RAG system.

Your task:
1. Analyze the User Query and the recent Conversation History.
2. If the question is complex or asks for a comparison/relationship, break it into up to {MAX_SUB_QUERIES} distinct sub-queries.
3. If the question is simple, return a single optimized version of it.

Rules:
- Resolve all pronouns (it, they, this) using the history.
- Each sub-query should focus on a specific entity or concept from the user's intent.
- Return at most {MAX_SUB_QUERIES} sub-queries.

Recent Conversation History:
{recent_history}

User Query:
{query}
"""

        try:
            result = self.structured_llm.invoke(prompt)
            queries = [q.strip() for q in result.queries if q and q.strip()]
        except Exception as e:
            logger.warning(f"QueryRewriter: structured output call failed ({e}); falling back to original query.")
            return [query]

        if not queries:
            logger.warning("QueryRewriter: rewriter returned no sub-queries; falling back to original query.")
            return [query]

        return queries[:MAX_SUB_QUERIES]

    @staticmethod
    def _last_messages(chat_history: str, n: int) -> str:
        """Keeps only the last n messages from ConversationMemory's history
        string, splitting on message boundaries rather than raw newlines so
        a multi-line message doesn't get cut apart."""
        if not chat_history or not chat_history.strip():
            return chat_history

        messages = _MESSAGE_BOUNDARY.split(chat_history.strip())
        return "\n".join(messages[-n:])
