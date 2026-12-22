from dotenv import load_dotenv
import os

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

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "advanced_rag")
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

MIN_RELEVANCE_SCORE = 5.0

MAX_URLS_PER_REQUEST = 10
MAX_PAGE_BYTES = 5_000_000

SESSION_TTL_SECONDS = 7200
MAX_SESSIONS = 500

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 600

# Background PDF ingestion: how many uploads may be queued or running at once,
# and how long finished job records are kept for status polling.
MAX_PENDING_UPLOADS = 5
UPLOAD_JOB_TTL_SECONDS = 3600
MAX_UPLOAD_JOBS_KEPT = 200
