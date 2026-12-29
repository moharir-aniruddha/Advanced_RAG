from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en"
# "onnx":  the model through fastembed's ONNX runtime (default; passed
#          scripts/check_embedding_parity.py: min cosine 0.999999 vs torch,
#          identical top-5 for 20/20 queries).
# "torch": sentence-transformers via langchain-huggingface, the original path.
#          Set EMBEDDING_BACKEND=torch to roll back.
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "onnx").strip().lower()

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
# "onnx":  the same model through fastembed's ONNX runtime (default). It needs no torch, so the server
#          uses far less memory; scores are the same as the torch path.
# "torch": sentence-transformers CrossEncoder, the original path. Set RERANKER_BACKEND=torch to roll back.
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "onnx").strip().lower()
# The ONNX export of the same model (what fastembed downloads).
RERANKER_ONNX_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "advanced_rag")

# Web addresses (origins) of frontends that may call this API from a browser, comma-separated.
# The default is the local Vite dev server; add the deployed frontend's address when you deploy.
CORS_ALLOW_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]

def _int_env(name, default):
    """An integer setting from the environment; falls back to the default if missing or not a number."""
    try:
        return int(os.getenv(name, "").strip())
    except ValueError:
        return default


# The port the API listens on. Hosting services choose it and pass it in PORT; on your computer it is 8000.
PORT = _int_env("PORT", 8000)

# "development" (your laptop) or "production" (a server). Only the exact word "development" turns the
# safety checks off: if this is missing or misspelled, the app behaves as production. In production the
# server refuses to start without a proper ACCESS_KEY (see api/security.py, check_startup).
APP_ENV = os.getenv("APP_ENV", "production").strip().lower()
MIN_ACCESS_KEY_LENGTH = 12

# --- Access control (see api/security.py) ---
# The secret that unlocks the protected actions (upload, add URL, delete, clear) and removes the
# chat limits. Leave it empty ONLY for local development: with no key set, everything is open.
ACCESS_KEY = os.getenv("ACCESS_KEY", "").strip()
# How many reverse proxies sit in front of the API (hosting platforms usually add one). With 0 the
# visitor address is the direct connection; with 1 it is read from the X-Forwarded-For header.
TRUSTED_PROXY_COUNT = _int_env("TRUSTED_PROXY_COUNT", 0)
# Limits on chat for visitors WITHOUT the key (0 = no limit). Groq allows 10 requests per minute and
# 100 per day for the whole organisation, and one question can use up to 2 requests, so the app-wide
# numbers stay below that.
CHAT_LIMIT_IP_PER_MINUTE = _int_env("CHAT_LIMIT_IP_PER_MINUTE", 3)
CHAT_LIMIT_IP_PER_DAY = _int_env("CHAT_LIMIT_IP_PER_DAY", 15)
CHAT_LIMIT_GLOBAL_PER_MINUTE = _int_env("CHAT_LIMIT_GLOBAL_PER_MINUTE", 5)
CHAT_LIMIT_GLOBAL_PER_DAY = _int_env("CHAT_LIMIT_GLOBAL_PER_DAY", 40)
# Wrong-key attempts allowed per visitor address in 10 minutes before they are blocked for a while.
AUTH_FAILURES_PER_10_MIN = _int_env("AUTH_FAILURES_PER_10_MIN", 10)
# Guest codes (made with `python -m scripts.make_guest_code`) are signed with ACCESS_KEY and expire.
# A guest may upload / add web pages, but not delete or clear. Requests per guest per day (0 = no limit).
GUEST_UPLOADS_PER_DAY = _int_env("GUEST_UPLOADS_PER_DAY", 5)
# Chat limits per guest (0 = no limit). The owner key is never limited.
GUEST_CHAT_PER_MINUTE = _int_env("GUEST_CHAT_PER_MINUTE", 4)
GUEST_CHAT_PER_DAY = _int_env("GUEST_CHAT_PER_DAY", 40)
# Names (comma separated) whose guest codes are refused at once, even before they expire.
BLOCKED_GUESTS = {
    name.strip().lower() for name in os.getenv("BLOCKED_GUESTS", "").split(",") if name.strip()
}

# Seconds per Qdrant request. The client's own default is far too short for
# upserting embedded batches over a slow link.
QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))
# gRPC (port 6334) is faster than REST for bulk upserts. If it cannot connect,
# the client falls back to REST (port 6333) with a warning.
QDRANT_PREFER_GRPC = os.getenv("QDRANT_PREFER_GRPC", "true").strip().lower() in ("1", "true", "yes", "on")

BM25_TOP_K = 10
VECTOR_TOP_K = 15

FUSION_TOP_K = 20

FINAL_TOP_K = 10

# Best rerank score below this => refuse without calling the generator. PROVISIONAL: tuned on the
# 48-question PDF eval (answerable best scores start at 0.09, most unanswerable are below -1.15, but two
# near-topic unanswerable ones score 3.3 and 4.6, so the generator's "I don't know" is the second line
# of defence). Re-tune if the reranker, chunking or PDF text cleaning changes.
MIN_RELEVANCE_SCORE = -0.5
# The first search uses the user's exact words. If its best rerank score is at least this, the
# results are trusted and the query rewriter is NOT called. Below it (or for a follow-up that
# depends on the chat), the rewriter writes better queries. Keep it >= MIN_RELEVANCE_SCORE.
REWRITE_SKIP_SCORE = 5.0
# How the query rewriter asks the model for structured output. gpt-oss on Groq does not
# reliably call a tool ("Tool choice is required, but model did not call a tool"), so the
# default is JSON-schema mode. Set to an empty string to use the library default.
REWRITER_STRUCTURED_METHOD = os.getenv("REWRITER_STRUCTURED_METHOD", "json_schema").strip()

MAX_URLS_PER_REQUEST = 10
MAX_PAGE_BYTES = 5_000_000

SESSION_TTL_SECONDS = 7200
MAX_SESSIONS = 500

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# Dense-vector cache keyed by (model, backend, exact text). Lives under .cache/
# (git-ignored). Re-ingesting text that was embedded before costs no embedding.
EMBEDDING_CACHE_ENABLED = os.getenv("EMBEDDING_CACHE_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
EMBEDDING_CACHE_PATH = os.getenv("EMBEDDING_CACHE_PATH", str(PROJECT_ROOT / ".cache" / "embeddings.sqlite"))

# Part of the ingest config hash (see app/main.py). The chunker always prepends
# the "Document: <source>[, page N]" header; bump this string if that header's
# format ever changes, so already-ingested documents are not wrongly skipped.
CONTEXT_HEADER_VERSION = "source-page-v1"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 600

# Background PDF ingestion: how many uploads may be queued or running at once,
# and how long finished job records are kept for status polling.
MAX_PENDING_UPLOADS = 5
UPLOAD_JOB_TTL_SECONDS = 3600
MAX_UPLOAD_JOBS_KEPT = 200
