"""Builds everything a run or a verification needs (collection, gateways, pipeline, judge)."""
from dataclasses import dataclass
from pathlib import Path

from eval import config, runtime
from eval.dataset import GOLDEN_PATH, META_PATH, load_json
from eval.pdf_text import load_frozen

EVAL_DIR = Path(__file__).resolve().parent
CACHE_DIR = EVAL_DIR / "cache"
RESULTS_DIR = EVAL_DIR / "results" / "pdf"


@dataclass
class Session:
    cfg: object
    collection: str
    frozen: object
    golden: list
    app_gateway: object
    judge_gateway: object
    pipeline: object
    judge: object
    generator_model: str
    judge_model: str


def open_session(cfg=None):
    """Activates the eval collection FIRST, then imports and builds the app pieces."""
    cfg = cfg or runtime.EvalConfig()
    collection = runtime.activate(cfg)
    runtime.apply_query_time(cfg)

    from app.config import GROQ_MODEL
    from eval import llm
    from eval.harness import build_pipeline
    from eval.judge import Judge, check_different_family

    judge_model = config.JUDGE_MODEL
    check_different_family(GROQ_MODEL, judge_model)

    frozen = load_frozen()
    meta = load_json(META_PATH)
    if meta["text_hash"] != frozen.text_hash:
        raise RuntimeError("frozen page text does not match the dataset meta hash; re-freeze or fix the dataset")

    ledger_dir, cache_dir = CACHE_DIR / "ledger", CACHE_DIR / "llm"
    app_gateway = llm.build_gateway(GROQ_MODEL, ledger_dir, cache_dir)
    judge_gateway = llm.build_gateway(
        judge_model, ledger_dir, cache_dir, structured_method=config.JUDGE_STRUCTURED_METHOD or None)
    pipeline = build_pipeline(llm.CachedLLM(app_gateway, llm.rewriter_cacheable))
    judge = Judge(llm.GatewayJudgeClient(judge_gateway), judge_model)
    return Session(cfg, collection, frozen, load_json(GOLDEN_PATH), app_gateway, judge_gateway,
                   pipeline, judge, GROQ_MODEL, judge_model)
