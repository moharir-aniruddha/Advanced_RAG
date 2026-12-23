"""Run-time configuration: which Qdrant collection the evaluation may touch, and the eval config.

The app reads QDRANT_COLLECTION once, at import. activate() sets it BEFORE any app module is
imported and then checks that the app really picked it up, so an evaluation can never write to
(or read from) the live collection by accident. Collection names must start with "eval_".
"""
import os
import sys
from dataclasses import asdict, dataclass

COLLECTION_PREFIX = "eval_"
LIVE_COLLECTION = "advanced_rag"


class ConfigNotSupported(ValueError):
    pass


@dataclass(frozen=True)
class EvalConfig:
    """Everything a run depends on. Query-time fields can be changed per run; ingest-time ones
    need a matching collection (the run refuses a config that differs from the live app's)."""
    chunk_size: int = 500
    chunk_overlap: int = 100
    header: bool = True
    top_k: int = 10
    threshold: float = -0.5  # same as app.config.MIN_RELEVANCE_SCORE; the baseline run used 5.0 (pass --threshold 5.0)
    rewrite_skip_score: float = 5.0
    retrieval_mode: str = "hybrid"
    embedding_backend: str = "onnx"
    loader_version: str = "2"  # app.ingestion.pdf_loader.PDF_LOADER_VERSION: what text the PDF loader produces

    def as_dict(self):
        return asdict(self)

    @property
    def collection(self):
        return collection_name(self)


def collection_name(cfg):
    """eval_pdf_<ingest settings>: only ingest-time settings decide the collection's contents."""
    header = "hdr" if cfg.header else "nohdr"
    name = f"eval_pdf_c{cfg.chunk_size}_o{cfg.chunk_overlap}_{header}_{cfg.embedding_backend}"
    # Loader version 1 (the baseline's text) has no suffix, so its collection keeps its name.
    return name if cfg.loader_version == "1" else f"{name}_ldr{cfg.loader_version}"


def check_collection_name(name):
    if not name.startswith(COLLECTION_PREFIX) or name == LIVE_COLLECTION:
        raise ValueError(f"evaluation may only use collections starting with {COLLECTION_PREFIX!r}, got {name!r}")


def activate(cfg):
    """Points the app at the eval collection for cfg. Must run before the app is used.

    Returns the collection name. Raises if the app was already imported with another collection.
    """
    name = collection_name(cfg)
    check_collection_name(name)
    already = sys.modules.get("app.config")
    if already is not None and already.QDRANT_COLLECTION != name:
        raise RuntimeError(
            f"app.config was already imported with collection {already.QDRANT_COLLECTION!r}; "
            "start a fresh process so the eval collection can be selected first"
        )
    os.environ["QDRANT_COLLECTION"] = name
    import app.config as app_config
    from app.vectordb import vector_store

    for label, value in (("app.config", app_config.QDRANT_COLLECTION), ("vector_store", vector_store.QDRANT_COLLECTION)):
        if value != name:
            raise RuntimeError(f"{label} points at {value!r}, expected {name!r}")
    return name


# Settings that decide what is stored in the collection; the others only change how it is queried.
INGEST_FIELDS = ("chunk_size", "chunk_overlap", "header", "retrieval_mode", "embedding_backend", "loader_version")


def live_config():
    """The live app's current settings, as an EvalConfig (imports app.config)."""
    import app.config as app_config
    from app.ingestion.pdf_loader import PDF_LOADER_VERSION

    return EvalConfig(
        chunk_size=app_config.CHUNK_SIZE,
        chunk_overlap=app_config.CHUNK_OVERLAP,
        header=True,  # the chunker always prepends the header (CONTEXT_HEADER_VERSION)
        top_k=app_config.FINAL_TOP_K,
        threshold=app_config.MIN_RELEVANCE_SCORE,
        rewrite_skip_score=app_config.REWRITE_SKIP_SCORE,
        retrieval_mode="hybrid",
        embedding_backend=app_config.EMBEDDING_BACKEND,
        loader_version=PDF_LOADER_VERSION,
    )


def apply_query_time(cfg):
    """Applies top_k, threshold and rewrite_skip_score to the app's modules; other fields must equal the live app's."""
    live = live_config()
    for field in INGEST_FIELDS:
        if getattr(cfg, field) != getattr(live, field):
            raise ConfigNotSupported(
                f"{field}={getattr(cfg, field)!r} differs from the live app ({getattr(live, field)!r}); "
                "only top_k and threshold can be changed without re-ingesting with other app settings"
            )
    import app.agents.retrieval_agent as retrieval_agent
    import app.reranking.reranker as reranker

    if cfg.rewrite_skip_score < cfg.threshold:
        raise ConfigNotSupported(
            f"rewrite_skip_score ({cfg.rewrite_skip_score}) must be >= threshold ({cfg.threshold}); "
            "otherwise a search that is trusted would still be refused without ever trying the rewriter"
        )
    reranker.FINAL_TOP_K = cfg.top_k
    retrieval_agent.MIN_RELEVANCE_SCORE = cfg.threshold
    retrieval_agent.REWRITE_SKIP_SCORE = cfg.rewrite_skip_score
