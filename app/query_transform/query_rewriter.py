import re
from typing import List

from pydantic import BaseModel, Field

from app.config import REWRITER_STRUCTURED_METHOD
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

    def __init__(self, llm, structured_method=None):
        self.llm = llm
        method = REWRITER_STRUCTURED_METHOD if structured_method is None else structured_method
        kwargs = {"method": method} if method else {}
        self.structured_llm = llm.with_structured_output(SubQueries, **kwargs)

    def rewrite(self, query: str, chat_history: str, hints=None) -> List[str]:
        """
        Called only when a search with the user's exact words was weak (or the
        question is a follow-up that needs the chat history). Writes up to
        MAX_SUB_QUERIES alternative queries that use the documents' own words.
        hints: short snippets from the best results of the first search, so the
        model can copy real vocabulary instead of guessing it.
        Falls back to the original query on any error or empty result.
        """
        recent_history = self._last_messages(chat_history, MAX_HISTORY_MESSAGES)
        prompt = self.build_prompt(query, recent_history, hints)

        try:
            result = self.structured_llm.invoke(prompt)
            queries = [q.strip() for q in result.queries if q and q.strip()]
        except Exception as e:
            logger.warning(f"QueryRewriter: structured output call failed ({e}); falling back to original query.")
            return [query]

        queries = list(dict.fromkeys(queries))
        if not queries:
            logger.warning("QueryRewriter: rewriter returned no sub-queries; falling back to original query.")
            return [query]

        return queries[:MAX_SUB_QUERIES]

    @staticmethod
    def build_prompt(query: str, recent_history: str, hints=None) -> str:
        snippets = ""
        if hints:
            numbered = "\n".join(f"{i}. {h}" for i, h in enumerate(hints, start=1))
            snippets = f"""
Snippets of the best results so far (they may be off-topic; use them only as a guide to the documents' wording):
{numbered}
"""
        return f"""
You help a search engine find passages in a document collection. A search with the user's exact
question was weak. Write up to {MAX_SUB_QUERIES} alternative search queries that use the exact words and technical terms the
documents probably use.

Rules:
- Keep the key terms of the question unchanged. Do not replace them with synonyms.
- Do NOT add filler words such as "best practices", "guidelines", "overview", "examples" or "how to" unless the question already has them.
- Prefer words that appear in the snippets below when they fit the question.
- If the question refers to the earlier chat (it, they, this, that, "what about..."), replace the reference with the real topic from the history.
- If the question is broad, split it into up to {MAX_SUB_QUERIES} specific queries, each about one concrete concept.
- Do not answer the question. Each query is 3 to 10 words and different from the question.

Recent Conversation History:
{recent_history}
{snippets}
User Question:
{query}
"""

    @staticmethod
    def _last_messages(chat_history: str, n: int) -> str:
        """Keeps only the last n messages from ConversationMemory's history
        string, splitting on message boundaries rather than raw newlines so
        a multi-line message doesn't get cut apart."""
        if not chat_history or not chat_history.strip():
            return chat_history

        messages = _MESSAGE_BOUNDARY.split(chat_history.strip())
        return "\n".join(messages[-n:])
