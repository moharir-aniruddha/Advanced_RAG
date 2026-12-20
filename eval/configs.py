"""Settings for the evaluation harness. Model names can be overridden by environment."""
import os
from pathlib import Path

from app.config import GROQ_MODEL

EVAL_DIR = Path(__file__).resolve().parent
CACHE_DIR = EVAL_DIR / "cache"
DRAFT_PATH = EVAL_DIR / "questions_draft.json"
QUESTIONS_PATH = EVAL_DIR / "questions.json"
HOLDOUT_PATH = EVAL_DIR / "questions_holdout.json"

GENERATOR_MODEL = os.getenv("EVAL_GENERATOR_MODEL", GROQ_MODEL)
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "qwen/qwen3.6-27b")

# Kept under Groq's limits (10 requests/min, 100/day, 8k tokens/min, 200k/day)
# so the app still has some quota left.
MAX_REQUESTS_PER_DAY = 90
MAX_TOKENS_PER_DAY = 190_000
MAX_REQUESTS_PER_MINUTE = 9
MAX_TOKENS_PER_MINUTE = 7_500

PAGES = {
    "shivaji": "https://en.wikipedia.org/wiki/Shivaji",
    "maratha": "https://en.wikipedia.org/wiki/Maratha_Empire",
    "llm": "https://en.wikipedia.org/wiki/Large_language_model",
    "ibm_ai": "https://www.ibm.com/topics/artificial-intelligence",
    "py_intro": "https://docs.python.org/3/tutorial/introduction.html",
    "py_data": "https://docs.python.org/3/tutorial/datastructures.html",
    "py_faq": "https://docs.python.org/3/faq/general.html",
}

# category -> (questions in the tuning set, questions in the locked hold-out)
QUESTION_COUNTS = {
    "simple": (9, 3),
    "multi_part": (12, 4),
    "vague": (11, 3),
    "not_in_docs": (15, 5),
    "injection": (5, 1),
}
HOLDOUT_SEED = 13

REWRITES_PATH = EVAL_DIR / "rewrites.json"
RESULTS_DIR = EVAL_DIR / "results"
QDRANT_PATH = CACHE_DIR / "qdrant"

HIT_COVERAGE = 0.8  # share of an evidence span that retrieved text must cover
POOL_FACTOR = 4  # candidates fetched per search, as a multiple of top_k
SIZES = (300, 500, 800, 1200, 1800)

# What the app does today. top_k is derived from the character budget, which is
# what this config sends: 10 chunks.
BASELINE = {"size": 500, "overlap": 100, "header": True, "mode": "hybrid",
            "reranker": True, "rewriter": True, "neighbours": False}
BASELINE_TOP_K = 10
