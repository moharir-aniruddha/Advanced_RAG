from dotenv import load_dotenv
import os

load_dotenv()

EMBEDDING_MODEL = "BAAI/bge-small-en"

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "advanced_rag")

BM25_TOP_K = 10
VECTOR_TOP_K = 15

FUSION_TOP_K = 20

FINAL_TOP_K = 10

MIN_RELEVANCE_SCORE = 3.0

MAX_URLS_PER_REQUEST = 10
MAX_PAGE_BYTES = 5_000_000

SESSION_TTL_SECONDS = 7200
MAX_SESSIONS = 500

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")