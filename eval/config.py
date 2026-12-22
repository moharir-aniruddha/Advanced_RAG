"""Evaluation settings. Model names and daily limits are config values (env overridable).

Deliberately free of app imports and dotenv so tests stay light; the real judge
client (eval.judge.make_groq_judge_client) is the only place that touches the app config.
"""
import os

# Judge: must be a different model family from the generator (checked in eval.judge).
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "qwen/qwen3.8-27b")
JUDGE_TEMPERATURE = 0.0
# Optional langchain structured-output method ("json_schema", "function_calling", ...); empty = library default.
JUDGE_STRUCTURED_METHOD = os.getenv("EVAL_JUDGE_STRUCTURED_METHOD", "")
GENERATOR_MODEL_DEFAULT = "openai/gpt-oss-120b"

# Daily Groq quotas the eval must fit in. The generator numbers are the free-tier limits
# noted for openai/gpt-oss-120b (shared with the app); the judge numbers are conservative
# placeholders: set them to the real limits of EVAL_JUDGE_MODEL.
DAILY_APP_REQUESTS = int(os.getenv("EVAL_DAILY_APP_REQUESTS", "100"))
DAILY_APP_TOKENS = int(os.getenv("EVAL_DAILY_APP_TOKENS", "200000"))
DAILY_JUDGE_REQUESTS = int(os.getenv("EVAL_DAILY_JUDGE_REQUESTS", "100"))
# Fraction of each daily limit the eval may use; the rest is headroom for retries and normal app use.
QUOTA_SAFETY = float(os.getenv("EVAL_QUOTA_SAFETY", "0.8"))

# Per-question cost of the real pipeline: query rewriter + generation.
APP_CALLS_PER_QUESTION = 2
APP_TOKENS_PER_QUESTION = 3500  # 10 chunks of context plus prompt and answer, rounded up
# Per answerable question: one context-precision call + one answer-judging call.
JUDGE_CALLS_PER_ANSWERABLE = 2

SUBSET_SEED = 20260102
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 7

# Per-minute limits the LLM gateway keeps under (both Groq models; free tier).
RPM_LIMIT = int(os.getenv("EVAL_RPM_LIMIT", "10"))
TPM_LIMIT = int(os.getenv("EVAL_TPM_LIMIT", "8000"))
# Hard daily stop of the ledger: this fraction of the daily limit (the planned subset stays below it).
LEDGER_HARD_CAP = float(os.getenv("EVAL_LEDGER_HARD_CAP", "0.9"))
MAX_ATTEMPTS = 5  # per LLM call, counting rate-limit retries
